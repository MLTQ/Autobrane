#include "mapper_reeb.h"

#include "autobrane_flight.h"
#include "xenobrane_studio.h"

#include <QFont>
#include <QFontMetricsF>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QRadialGradient>
#include <QUrl>
#include <QWheelEvent>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float dotVec(const float *a, const float *b, int k) {
    float s = 0.f;
    for (int i = 0; i < k; ++i) s += a[i] * b[i];
    return s;
}

inline float normVec(const float *a, int k) {
    return std::sqrt(std::max(1e-12f, dotVec(a, a, k)));
}

inline void normalizeVec(std::vector<float> &v) {
    const float n = normVec(v.data(), static_cast<int>(v.size()));
    if (n > 1e-8f) {
        const float inv = 1.f / n;
        for (float &x : v) x *= inv;
    }
}

inline QColor lerpRgb(const QColor &a, const QColor &b, float t) {
    t = std::clamp(t, 0.f, 1.f);
    return QColor::fromRgbF(
        a.redF() + (b.redF() - a.redF()) * t,
        a.greenF() + (b.greenF() - a.greenF()) * t,
        a.blueF() + (b.blueF() - a.blueF()) * t);
}

// Scientific blue -> cyan -> green -> yellow -> red ramp (Nielson et al. TDA style)
QColor rampScientific(float v) {
    static const QColor stops[5] = {
        QColor(59, 82, 189),
        QColor(56, 189, 248),
        QColor(74, 222, 128),
        QColor(250, 204, 21),
        QColor(239, 68, 68)
    };
    const float t = std::clamp(v, 0.f, 1.f) * 4.f;
    const int i = std::min(3, static_cast<int>(t));
    return lerpRgb(stops[i], stops[i + 1], t - float(i));
}

// Ultraviolet dark-matter hidden ξ⊥ ramp: slate -> indigo -> vivid magenta -> hot pink -> white-hot
QColor rampHiddenXi(float v) {
    static const QColor stops[5] = {
        QColor(51, 65, 85),
        QColor(99, 102, 241),
        QColor(192, 38, 211),
        QColor(244, 114, 182),
        QColor(253, 244, 255)
    };
    const float t = std::clamp(v, 0.f, 1.f) * 4.f;
    const int i = std::min(3, static_cast<int>(t));
    return lerpRgb(stops[i], stops[i + 1], t - float(i));
}

// Signed tension ramp: indigo (-0.25) -> emerald (0) -> coral (+0.25)
QColor rampTension(float d) {
    const float t = std::clamp((d + 0.25f) / 0.50f, 0.f, 1.f);
    if (t < 0.5f) return lerpRgb(QColor(99, 102, 241), QColor(16, 185, 129), t * 2.f);
    return lerpRgb(QColor(16, 185, 129), QColor(244, 63, 94), (t - 0.5f) * 2.f);
}

// Fast power-iteration top-3 principal directions of centered [C x K] matrix (stride-subsampled if C > 4096)
void computeTop3PrincipalAxes(const std::vector<float> &u, int C, int K,
                              std::vector<float> &meanOut,
                              std::array<std::vector<float>, 3> &axesOut) {
    meanOut.assign(static_cast<std::size_t>(K), 0.f);
    const int stride = (C > 4096) ? std::max(1, C / 3000) : 1;
    int count = 0;
    for (int i = 0; i < C; i += stride) {
        const float *row = u.data() + static_cast<std::size_t>(i) * K;
        for (int k = 0; k < K; ++k) meanOut[static_cast<std::size_t>(k)] += row[k];
        ++count;
    }
    if (count > 0) {
        const float inv = 1.f / float(count);
        for (float &m : meanOut) m *= inv;
    }

    for (int a = 0; a < 3; ++a) {
        std::vector<float> v(static_cast<std::size_t>(K), 0.f);
        for (int k = 0; k < K; ++k) {
            v[static_cast<std::size_t>(k)] = std::sin(float((k + 1) * (a + 2) * 1.37f)) +
                                             0.3f * std::cos(float((k + 3) * (a + 1) * 0.71f));
        }
        // Deflate against prior axes
        for (int p = 0; p < a; ++p) {
            const float d = dotVec(v.data(), axesOut[p].data(), K);
            for (int k = 0; k < K; ++k) v[static_cast<std::size_t>(k)] -= d * axesOut[p][static_cast<std::size_t>(k)];
        }
        normalizeVec(v);

        std::vector<float> nextV(static_cast<std::size_t>(K), 0.f);
        for (int iter = 0; iter < 7; ++iter) {
            std::fill(nextV.begin(), nextV.end(), 0.f);
            for (int i = 0; i < C; i += stride) {
                const float *row = u.data() + static_cast<std::size_t>(i) * K;
                float proj = 0.f;
                for (int k = 0; k < K; ++k) {
                    proj += (row[k] - meanOut[static_cast<std::size_t>(k)]) * v[static_cast<std::size_t>(k)];
                }
                for (int k = 0; k < K; ++k) {
                    nextV[static_cast<std::size_t>(k)] += proj * (row[k] - meanOut[static_cast<std::size_t>(k)]);
                }
            }
            for (int p = 0; p < a; ++p) {
                const float d = dotVec(nextV.data(), axesOut[p].data(), K);
                for (int k = 0; k < K; ++k) {
                    nextV[static_cast<std::size_t>(k)] -= d * axesOut[p][static_cast<std::size_t>(k)];
                }
            }
            normalizeVec(nextV);
            v.swap(nextV);
        }
        axesOut[a] = std::move(v);
    }
}

struct UnionFind {
    std::vector<int> p;
    explicit UnionFind(int n) : p(static_cast<std::size_t>(n)) {
        std::iota(p.begin(), p.end(), 0);
    }
    int find(int x) {
        while (p[static_cast<std::size_t>(x)] != x) {
            p[static_cast<std::size_t>(x)] = p[static_cast<std::size_t>(p[static_cast<std::size_t>(x)])];
            x = p[static_cast<std::size_t>(x)];
        }
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) p[static_cast<std::size_t>(b)] = a;
    }
};

} // namespace

// ── MapperReebItem Implementation ────────────────────────────────────────────────────────────────

MapperReebItem::MapperReebItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);
    setRenderTarget(QQuickPaintedItem::FramebufferObject);
    m_liveUiTimer.start();
    m_simdThrottleTimer.start();
    ensureAnimTimer();
}

MapperReebItem::~MapperReebItem() {
    if (m_simdReply) {
        m_simdReply->abort();
        m_simdReply->deleteLater();
    }
}

void MapperReebItem::ensureAnimTimer() {
    if (m_animTimer) return;
    m_animTimer = new QTimer(this);
    m_animTimer->setInterval(33); // ~30-60 FPS light pulse / orbit tick
    connect(m_animTimer, &QTimer::timeout, this, [this]() {
        if (!isVisible() || m_dragging) return;
        bool needPaint = false;
        if (m_autoSpin) {
            m_cam.ry += 0.0085f;
            needPaint = true;
        }
        if (!m_emergent.empty() || !m_trail.empty()) {
            // Only animate while nodes are actively cooling or live tokens arrived recently (zero idle CPU!)
            bool anyCooling = false;
            for (auto &n : m_nodes) {
                if (n.liveAct > 0.012f) {
                    n.liveAct *= 0.94f;
                    anyCooling = true;
                } else if (n.liveAct > 0.f) {
                    n.liveAct = 0.f;
                }
            }
            for (auto &e : m_emergent) {
                if (e.liveAct > 0.19f) {
                    e.liveAct = 0.18f + (e.liveAct - 0.18f) * 0.95f;
                    anyCooling = true;
                }
            }
            const bool recentLive = m_liveUiTimer.isValid() && m_liveUiTimer.elapsed() < 2200;
            if (anyCooling || recentLive) {
                m_animPhase += 0.055f;
                if (m_animPhase > 1000.f) m_animPhase -= 1000.f;
                needPaint = true;
            }
        }
        if (needPaint) update();
    });
    m_animTimer->start();
}

void MapperReebItem::setSource(QObject *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(src)) {
        connect(ab, &AutobraneFlightItem::packChanged, this, [this]() {
            if (isVisible()) {
                refreshFromSource();
            } else {
                m_nodes.clear();
                m_edges.clear();
            }
        });
        connect(ab, &AutobraneFlightItem::liveMapperStepArrived, this,
                [this](int /*stepIdx*/, bool /*isReset*/) {
                    if (isVisible()) syncLiveFromSource();
                });
        connect(ab, &AutobraneFlightItem::flightChanged, this, [this]() {
            if (isVisible()) syncLiveFromSource();
        });
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(src)) {
        connect(xb, &XenobraneStudioItem::bundleChanged, this, [this]() {
            if (isVisible()) {
                refreshFromSource();
            } else {
                m_nodes.clear();
                m_edges.clear();
            }
        });
        connect(xb, &XenobraneStudioItem::flightChanged, this, [this]() {
            if (isVisible()) refreshFromSource();
        });
    }
    emit sourceChanged();
    refreshFromSource();
}

void MapperReebItem::setApiBaseUrl(const QString &url) {
    if (m_apiBaseUrl == url) return;
    m_apiBaseUrl = url;
    emit apiChanged();
}

void MapperReebItem::setModelKey(const QString &key) {
    if (m_modelKey == key) return;
    m_modelKey = key;
    emit apiChanged();
}

void MapperReebItem::setModelLoaded(bool loaded) {
    if (m_modelLoaded == loaded) return;
    m_modelLoaded = loaded;
    emit apiChanged();
}

void MapperReebItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit styleChanged();
    update();
}

void MapperReebItem::setBgColor(const QColor &c) {
    if (m_bg == c) return;
    m_bg = c;
    emit styleChanged();
    update();
}

void MapperReebItem::setViewMode(const QString &mode) {
    if (mode != QStringLiteral("single3d") && mode != QStringLiteral("quad")) return;
    if (m_viewMode == mode) return;
    m_viewMode = mode;
    emit viewChanged();
    update();
}

void MapperReebItem::setColorMode(const QString &mode) {
    if (mode != QStringLiteral("live") && mode != QStringLiteral("xi") &&
        mode != QStringLiteral("weight") && mode != QStringLiteral("delta") &&
        mode != QStringLiteral("domain")) {
        return;
    }
    if (m_colorMode == mode) return;
    m_colorMode = mode;
    emit viewChanged();
    update();
}

void MapperReebItem::setCoverBins(int bins) {
    bins = std::clamp(bins, 8, 32);
    if (m_coverBins == bins) return;
    m_coverBins = bins;
    emit coverChanged();
    rebuildMapperBackbone();
    syncLiveFromSource();
}

void MapperReebItem::setCoverOverlap(int pct) {
    pct = std::clamp(pct, 25, 55);
    if (m_coverOverlap == pct) return;
    m_coverOverlap = pct;
    emit coverChanged();
    rebuildMapperBackbone();
    syncLiveFromSource();
}

void MapperReebItem::setShowEmergentBridges(bool v) {
    if (m_showEmergentBridges == v) return;
    m_showEmergentBridges = v;
    emit viewChanged();
    update();
}

void MapperReebItem::setShowThoughtComet(bool v) {
    if (m_showThoughtComet == v) return;
    m_showThoughtComet = v;
    emit viewChanged();
    update();
}

void MapperReebItem::setShowLabels(bool v) {
    if (m_showLabels == v) return;
    m_showLabels = v;
    emit viewChanged();
    update();
}

void MapperReebItem::setAutoSpin(bool v) {
    if (m_autoSpin == v) return;
    m_autoSpin = v;
    emit viewChanged();
}

void MapperReebItem::setAutoLabelEmergent(bool v) {
    if (m_autoLabelEmergent == v) return;
    m_autoLabelEmergent = v;
    emit viewChanged();
}

int MapperReebItem::hiddenXiNodeCount() const {
    int cnt = 0;
    for (const auto &e : m_emergent) {
        if (e.isHiddenXi) ++cnt;
    }
    return cnt;
}

void MapperReebItem::setSnapshotDirect(const ConceptSpaceSnapshot &snap) {
    m_snapshot = snap;
    if (!snap.modelKey.isEmpty() && m_modelKey.isEmpty()) m_modelKey = snap.modelKey;
    rebuildMapperBackbone();
}

void MapperReebItem::refreshFromSource() {
    if (!m_source) return;
    ConceptSpaceSnapshot snap;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        snap = ab->buildConceptSnapshot();
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        snap = xb->buildConceptSnapshot();
    }
    if (!snap.valid) return;
    m_snapshot = std::move(snap);
    rebuildMapperBackbone();
    syncLiveFromSource();
}

void MapperReebItem::resetLiveOverlay() {
    for (auto &n : m_nodes) {
        n.liveAct = 0.f;
        n.peakLiveAct = 0.f;
        n.hiddenXi = 0.f;
    }
    m_emergent.clear();
    m_emergentChain.clear();
    m_trail.clear();
    m_prevLiveZ.clear();
    m_emergentHandles = 0;
    m_liveTokenCount = 0;
    m_liveHiddenXi = 0.0;
    m_livePersistence = 0.0;
    m_lastUpdateUs = 0.0;
    m_lastTokenText.clear();
    if (m_selectedEmergent) {
        m_selectedEmergent = false;
        m_selectedIdx = m_nodes.empty() ? -1 : 0;
    }
}

void MapperReebItem::clearEmergentState() {
    resetLiveOverlay();
    m_lastSyncedStepCount = 0;
    emit liveChanged();
    emit graphChanged();
    emit selectionChanged();
    update();
}

void MapperReebItem::syncLiveFromSource() {
    if (m_nodes.empty() || !m_source) return;
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab) return;

    const auto traj = ab->extractLiveMapperTrajectory(-1, 256);
    if (traj.empty()) {
        if (m_liveTokenCount > 0) clearEmergentState();
        return;
    }

    const int nSteps = static_cast<int>(traj.size());
    // Fast incremental path when exactly 1..4 new tokens arrived at the tail!
    if (m_lastSyncedStepCount > 0 && nSteps > m_lastSyncedStepCount &&
        (nSteps - m_lastSyncedStepCount) <= 8 &&
        traj[static_cast<std::size_t>(m_lastSyncedStepCount - 1)].tokText == m_lastTokenText) {
        for (int i = m_lastSyncedStepCount; i < nSteps; ++i) {
            ingestLiveToken(traj[static_cast<std::size_t>(i)], false);
        }
        m_lastSyncedStepCount = nSteps;
        return;
    }

    // Full fast replay (e.g. after layer scrub, generation reset, or opening Mapper mid-conversation)
    // 256 tokens * 30 us = ~7 ms total.
    resetLiveOverlay();
    for (int i = 0; i < nSteps; ++i) {
        ingestLiveToken(traj[static_cast<std::size_t>(i)], i == 0);
    }
    m_lastSyncedStepCount = nSteps;
    emitLiveThrottled(true);
    update();
}

// ── Genuine 3D Simplicial Mapper-Reeb Construction ───────────────────────────────────────────────

void MapperReebItem::rebuildMapperBackbone() {
    m_nodes.clear();
    m_edges.clear();
    m_adj.clear();
    m_betti0 = 0;
    m_betti1 = 0;
    resetLiveOverlay();
    m_lastSyncedStepCount = -1;

    if (!m_snapshot.valid || m_snapshot.conceptCount <= 0 || m_snapshot.kDim <= 0 ||
        static_cast<int>(m_snapshot.uCanonical.size()) < m_snapshot.conceptCount * m_snapshot.kDim) {
        m_statusText = QStringLiteral("Waiting for model concept atlas");
        emit graphChanged();
        update();
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int C = m_snapshot.conceptCount;
    const int K = m_snapshot.kDim;
    const auto &U = m_snapshot.uCanonical;

    // 1. Compute top-3 principal lens axes over all C real concept vectors in R^K
    std::vector<float> meanZ;
    std::array<std::vector<float>, 3> axes;
    computeTop3PrincipalAxes(U, C, K, meanZ, axes);

    std::vector<float> f1(static_cast<std::size_t>(C), 0.f);
    std::vector<float> f2(static_cast<std::size_t>(C), 0.f);
    std::vector<float> f3(static_cast<std::size_t>(C), 0.f);
    float min1 = 1e9f, max1 = -1e9f, min2 = 1e9f, max2 = -1e9f, min3 = 1e9f, max3 = -1e9f;
    for (int i = 0; i < C; ++i) {
        const float *row = U.data() + static_cast<std::size_t>(i) * K;
        float v1 = 0.f, v2 = 0.f, v3 = 0.f;
        for (int k = 0; k < K; ++k) {
            const float d = row[k] - meanZ[static_cast<std::size_t>(k)];
            v1 += d * axes[0][static_cast<std::size_t>(k)];
            v2 += d * axes[1][static_cast<std::size_t>(k)];
            v3 += d * axes[2][static_cast<std::size_t>(k)];
        }
        f1[static_cast<std::size_t>(i)] = v1;
        f2[static_cast<std::size_t>(i)] = v2;
        f3[static_cast<std::size_t>(i)] = v3;
        min1 = std::min(min1, v1); max1 = std::max(max1, v1);
        min2 = std::min(min2, v2); max2 = std::max(max2, v2);
        min3 = std::min(min3, v3); max3 = std::max(max3, v3);
    }
    const float span1 = std::max(1e-5f, max1 - min1);
    const float span2 = std::max(1e-5f, max2 - min2);
    const float span3 = std::max(1e-5f, max3 - min3);

    // Optional Xenobrane cross-model disagreement per concept (real Blueprint Fit delta!)
    std::vector<float> conceptDelta(static_cast<std::size_t>(C), 0.f);
    const bool hasXenoMembers = (m_snapshot.isXenobrane && m_snapshot.members.size() >= 2 &&
                                 static_cast<int>(m_snapshot.members[0].uAligned.size()) == C * K);
    if (hasXenoMembers) {
        const auto &m0 = m_snapshot.members[0].uAligned;
        for (int i = 0; i < C; ++i) {
            const float *uc = U.data() + static_cast<std::size_t>(i) * K;
            const float *um = m0.data() + static_cast<std::size_t>(i) * K;
            const float agree = dotVec(uc, um, K);
            conceptDelta[static_cast<std::size_t>(i)] = std::clamp(0.85f - agree, -0.25f, 0.25f);
        }
    }

    // 2. True 3D Overlapping Lens Cover: R x R x Rz hypercubes across top-3 principal axes
    //    (expands 10,000 concepts into ~1,500-3,500+ genuine 3D simplicial nodes & filaments!)
    const int R = m_coverBins;
    const int Rz = std::max(4, R / 2);
    const float g = float(m_coverOverlap) / 100.f;
    const float step1 = span1 / float(R);
    const float step2 = span2 / float(R);
    const float step3 = span3 / float(Rz);
    const float pad1 = step1 * g * 0.55f;
    const float pad2 = step2 * g * 0.55f;
    const float pad3 = step3 * g * 0.55f;

    const int totalBins = R * R * Rz;
    std::vector<std::vector<int>> binPts(static_cast<std::size_t>(totalBins));
    for (int i = 0; i < C; ++i) {
        const float u1 = f1[static_cast<std::size_t>(i)] - min1;
        const float u2 = f2[static_cast<std::size_t>(i)] - min2;
        const float u3 = f3[static_cast<std::size_t>(i)] - min3;
        const int b1Lo = std::max(0, static_cast<int>(std::floor((u1 - pad1) / step1)));
        const int b1Hi = std::min(R - 1, static_cast<int>(std::floor((u1 + pad1) / step1)));
        const int b2Lo = std::max(0, static_cast<int>(std::floor((u2 - pad2) / step2)));
        const int b2Hi = std::min(R - 1, static_cast<int>(std::floor((u2 + pad2) / step2)));
        const int b3Lo = std::max(0, static_cast<int>(std::floor((u3 - pad3) / step3)));
        const int b3Hi = std::min(Rz - 1, static_cast<int>(std::floor((u3 + pad3) / step3)));
        for (int b1 = b1Lo; b1 <= b1Hi; ++b1) {
            for (int b2 = b2Lo; b2 <= b2Hi; ++b2) {
                const int base = (b1 * R + b2) * Rz;
                for (int b3 = b3Lo; b3 <= b3Hi; ++b3) {
                    binPts[static_cast<std::size_t>(base + b3)].push_back(i);
                }
            }
        }
    }

    // 3. Inside each overlapping 3D cube, split distinct K-D sheets via cosine medoid clustering
    const float cosMergeThresh = (C >= 4000) ? 0.54f : 0.42f;
    constexpr int kMaxSubClustersPerBin = 8;
    constexpr int kMaxTotalNodes = 4200;
    std::vector<std::vector<int>> conceptToNodes(static_cast<std::size_t>(C));

    for (int b = 0; b < totalBins && static_cast<int>(m_nodes.size()) < kMaxTotalNodes; ++b) {
        const auto &pts = binPts[static_cast<std::size_t>(b)];
        if (pts.empty()) continue;

        struct SubCluster {
            std::vector<float> center; // running unit-normalized centroid
            float count = 0.f;
            std::vector<int> members;
        };
        std::vector<SubCluster> subs;
        subs.reserve(kMaxSubClustersPerBin);

        for (int cid : pts) {
            const float *row = U.data() + static_cast<std::size_t>(cid) * K;
            int bestSub = -1;
            float bestSim = -2.f;
            for (int s = 0; s < static_cast<int>(subs.size()); ++s) {
                const float sim = dotVec(row, subs[static_cast<std::size_t>(s)].center.data(), K);
                if (sim > bestSim) {
                    bestSim = sim;
                    bestSub = s;
                }
            }
            if (bestSub >= 0 && (bestSim >= cosMergeThresh || static_cast<int>(subs.size()) >= kMaxSubClustersPerBin)) {
                auto &sc = subs[static_cast<std::size_t>(bestSub)];
                sc.members.push_back(cid);
                sc.count += 1.f;
                const float eta = 1.f / sc.count;
                for (int k = 0; k < K; ++k) {
                    sc.center[static_cast<std::size_t>(k)] =
                        (1.f - eta) * sc.center[static_cast<std::size_t>(k)] + eta * row[k];
                }
                normalizeVec(sc.center);
            } else {
                SubCluster sc;
                sc.center.assign(row, row + K);
                sc.count = 1.f;
                sc.members.push_back(cid);
                subs.push_back(std::move(sc));
            }
        }

        const int minClusterPop = (C >= 4000) ? 2 : 1;
        for (auto &sc : subs) {
            if (static_cast<int>(sc.members.size()) < minClusterPop) continue;
            if (static_cast<int>(m_nodes.size()) >= kMaxTotalNodes) break;

            MapperNode node;
            node.id = static_cast<int>(m_nodes.size());
            node.centroidZ = std::move(sc.center);
            node.memberIds = std::move(sc.members);

            // Compute 3D initial coordinates, representative concept, dominant domain, and dispersion/delta
            float sx = 0.f, sy = 0.f, sz = 0.f;
            float bestRepCos = -2.f;
            int bestRepId = node.memberIds[0];
            float sumDisp = 0.f;
            float sumDelta = 0.f;

            for (int cid : node.memberIds) {
                sx += ((f1[static_cast<std::size_t>(cid)] - min1) / span1) * 2.f - 1.f;
                sz += ((f2[static_cast<std::size_t>(cid)] - min2) / span2) * 2.f - 1.f;
                sy += (((f3[static_cast<std::size_t>(cid)] - min3) / span3) * 2.f - 1.f) * 0.65f;
                const float *row = U.data() + static_cast<std::size_t>(cid) * K;
                const float csim = dotVec(row, node.centroidZ.data(), K);
                if (csim > bestRepCos) {
                    bestRepCos = csim;
                    bestRepId = cid;
                }
                sumDisp += (1.f - csim);
                sumDelta += conceptDelta[static_cast<std::size_t>(cid)];
                conceptToNodes[static_cast<std::size_t>(cid)].push_back(node.id);
            }
            const float invM = 1.f / float(node.memberIds.size());
            node.pos = {sx * invM * 1.38f, sy * invM * 0.85f, sz * invM * 1.38f};
            node.representativeConceptId = bestRepId;
            if (bestRepId >= 0 && bestRepId < static_cast<int>(m_snapshot.concepts.size())) {
                const auto &ci = m_snapshot.concepts[static_cast<std::size_t>(bestRepId)];
                node.label = ci.name;
                node.domainName = ci.domainName;
                node.domainColor = ci.domainColor.isValid() ? ci.domainColor : m_accent;
            } else {
                node.label = QStringLiteral("Cluster #%1").arg(node.id);
                node.domainName = QStringLiteral("Manifold");
                node.domainColor = m_accent;
            }
            node.tensionDelta = hasXenoMembers
                                    ? std::clamp(sumDelta * invM, -0.25f, 0.25f)
                                    : std::clamp((sumDisp * invM - 0.36f) * 0.85f, -0.25f, 0.25f);
            m_nodes.push_back(std::move(node));
        }
    }

    // Normalize weightDensity & adaptive cluster radius + build cache-hot m_fastCentroids!
    const int V = static_cast<int>(m_nodes.size());
    int maxPop = 1;
    for (const auto &n : m_nodes) maxPop = std::max(maxPop, static_cast<int>(n.memberIds.size()));
    const float logMax = std::log(1.f + float(maxPop));
    const float densityScale = (V > 1200) ? 0.56f : (V > 400 ? 0.72f : 1.0f);
    m_fastK = std::min(K, 64);
    m_fastCentroids.resize(static_cast<std::size_t>(V) * static_cast<std::size_t>(m_fastK));
    for (int i = 0; i < V; ++i) {
        auto &n = m_nodes[static_cast<std::size_t>(i)];
        n.weightDensity = std::clamp(std::log(1.f + float(n.memberIds.size())) / std::max(0.1f, logMax), 0.08f, 1.0f);
        n.radius = (2.6f + 4.4f * n.weightDensity) * densityScale;
        std::copy(n.centroidZ.begin(), n.centroidZ.begin() + m_fastK,
                  m_fastCentroids.begin() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m_fastK));
    }

    // 4. Build simplicial nerve edges from concepts shared across overlapping 3D cover cubes
    //    Prune to top-8 strongest shared neighbors per node to keep a crisp filamentary web!
    std::unordered_map<std::uint64_t, int> sharedMap;
    sharedMap.reserve(static_cast<std::size_t>(V) * 10);
    for (int cid = 0; cid < C; ++cid) {
        const auto &nlist = conceptToNodes[static_cast<std::size_t>(cid)];
        const int sz = std::min(12, static_cast<int>(nlist.size()));
        for (int i = 0; i < sz; ++i) {
            for (int j = i + 1; j < sz; ++j) {
                int a = nlist[static_cast<std::size_t>(i)];
                int b = nlist[static_cast<std::size_t>(j)];
                if (a == b) continue;
                if (a > b) std::swap(a, b);
                const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint32_t>(b);
                sharedMap[key] += 1;
            }
        }
    }

    std::vector<std::vector<std::pair<float, int>>> perNodeCand(static_cast<std::size_t>(V));
    for (const auto &kv : sharedMap) {
        const int a = static_cast<int>(kv.first >> 32);
        const int b = static_cast<int>(kv.first & 0xFFFFFFFFu);
        const int sh = kv.second;
        const float denom = float(m_nodes[static_cast<std::size_t>(a)].memberIds.size() +
                                  m_nodes[static_cast<std::size_t>(b)].memberIds.size() - sh);
        const float w = std::clamp(float(sh) / std::max(1.f, denom), 0.08f, 1.0f);
        perNodeCand[static_cast<std::size_t>(a)].push_back({w, b});
        perNodeCand[static_cast<std::size_t>(b)].push_back({w, a});
    }

    constexpr int kMaxDeg = 7;
    std::unordered_set<std::uint64_t> keptKeys;
    keptKeys.reserve(static_cast<std::size_t>(V) * kMaxDeg);
    for (int i = 0; i < V; ++i) {
        auto &cand = perNodeCand[static_cast<std::size_t>(i)];
        if (static_cast<int>(cand.size()) > kMaxDeg) {
            std::partial_sort(cand.begin(), cand.begin() + kMaxDeg, cand.end(),
                              [](const auto &u, const auto &v) { return u.first > v.first; });
            cand.resize(kMaxDeg);
        }
        for (const auto &pr : cand) {
            int a = i, b = pr.second;
            if (a > b) std::swap(a, b);
            keptKeys.insert((static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint32_t>(b));
        }
    }

    m_adj.assign(static_cast<std::size_t>(V), {});
    m_edges.reserve(keptKeys.size());
    for (const std::uint64_t key : keptKeys) {
        const int a = static_cast<int>(key >> 32);
        const int b = static_cast<int>(key & 0xFFFFFFFFu);
        const int sh = sharedMap[key];
        const float denom = float(m_nodes[static_cast<std::size_t>(a)].memberIds.size() +
                                  m_nodes[static_cast<std::size_t>(b)].memberIds.size() - sh);
        MapperEdge e;
        e.a = a;
        e.b = b;
        e.sharedCount = sh;
        e.weight = std::clamp(float(sh) / std::max(1.f, denom), 0.08f, 1.0f);
        e.crossDomain = (m_nodes[static_cast<std::size_t>(a)].domainName !=
                         m_nodes[static_cast<std::size_t>(b)].domainName);
        m_edges.push_back(e);
        m_adj[static_cast<std::size_t>(a)].push_back(b);
        m_adj[static_cast<std::size_t>(b)].push_back(a);
    }

    // 5. Fast O(V) 3D Spatial-Hash Force Relaxation (20 passes)
    //    Spreads 1,500-3,500+ nodes into crisp 3D branching filaments in < 60 ms!
    std::vector<std::array<float, 3>> home(static_cast<std::size_t>(V));
    for (int i = 0; i < V; ++i) home[static_cast<std::size_t>(i)] = m_nodes[static_cast<std::size_t>(i)].pos;

    std::vector<std::array<float, 3>> disp(static_cast<std::size_t>(V));
    const float restLen = (V > 1000) ? 0.13f : 0.20f;
    const float cellSz = 0.24f;
    const float invCell = 1.f / cellSz;
    const float repRadius2 = 0.055f;

    auto hashCell = [](int cx, int cy, int cz) -> std::uint64_t {
        const std::uint64_t x = static_cast<std::uint64_t>(cx + 1024) & 0xFFFFFu;
        const std::uint64_t y = static_cast<std::uint64_t>(cy + 1024) & 0xFFFFFu;
        const std::uint64_t z = static_cast<std::uint64_t>(cz + 1024) & 0xFFFFFu;
        return (x << 40) | (y << 20) | z;
    };

    std::unordered_map<std::uint64_t, std::vector<int>> grid;
    grid.reserve(static_cast<std::size_t>(V));

    for (int it = 0; it < 20; ++it) {
        for (auto &d : disp) d = {0.f, 0.f, 0.f};

        // Spring attraction along nerve edges
        for (const auto &e : m_edges) {
            const auto &pa = m_nodes[static_cast<std::size_t>(e.a)].pos;
            const auto &pb = m_nodes[static_cast<std::size_t>(e.b)].pos;
            const float dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz + 1e-5f);
            const float f = (dist - restLen) * (0.12f + 0.10f * e.weight) / dist;
            disp[static_cast<std::size_t>(e.a)][0] += dx * f;
            disp[static_cast<std::size_t>(e.a)][1] += dy * f;
            disp[static_cast<std::size_t>(e.a)][2] += dz * f;
            disp[static_cast<std::size_t>(e.b)][0] -= dx * f;
            disp[static_cast<std::size_t>(e.b)][1] -= dy * f;
            disp[static_cast<std::size_t>(e.b)][2] -= dz * f;
        }

        // Spatial-hash local 3D repulsion (O(V) average)
        grid.clear();
        for (int i = 0; i < V; ++i) {
            const auto &p = m_nodes[static_cast<std::size_t>(i)].pos;
            const int cx = static_cast<int>(std::floor(p[0] * invCell));
            const int cy = static_cast<int>(std::floor(p[1] * invCell));
            const int cz = static_cast<int>(std::floor(p[2] * invCell));
            grid[hashCell(cx, cy, cz)].push_back(i);
        }

        for (int i = 0; i < V; ++i) {
            const auto &pi = m_nodes[static_cast<std::size_t>(i)].pos;
            const int cx = static_cast<int>(std::floor(pi[0] * invCell));
            const int cy = static_cast<int>(std::floor(pi[1] * invCell));
            const int cz = static_cast<int>(std::floor(pi[2] * invCell));
            for (int ox = -1; ox <= 1; ++ox) {
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int oz = -1; oz <= 1; ++oz) {
                        const auto hit = grid.find(hashCell(cx + ox, cy + oy, cz + oz));
                        if (hit == grid.end()) continue;
                        for (int j : hit->second) {
                            if (j <= i) continue;
                            const auto &pj = m_nodes[static_cast<std::size_t>(j)].pos;
                            const float dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
                            const float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > repRadius2 || d2 < 1e-6f) continue;
                            const float inv = 0.0016f / (d2 + 0.005f);
                            disp[static_cast<std::size_t>(i)][0] += dx * inv;
                            disp[static_cast<std::size_t>(i)][1] += dy * inv;
                            disp[static_cast<std::size_t>(i)][2] += dz * inv;
                            disp[static_cast<std::size_t>(j)][0] -= dx * inv;
                            disp[static_cast<std::size_t>(j)][1] -= dy * inv;
                            disp[static_cast<std::size_t>(j)][2] -= dz * inv;
                        }
                    }
                }
            }
            // Soft tether back to 3D principal lens home
            disp[static_cast<std::size_t>(i)][0] += (home[static_cast<std::size_t>(i)][0] - pi[0]) * 0.14f;
            disp[static_cast<std::size_t>(i)][1] += (home[static_cast<std::size_t>(i)][1] - pi[1]) * 0.12f;
            disp[static_cast<std::size_t>(i)][2] += (home[static_cast<std::size_t>(i)][2] - pi[2]) * 0.14f;
        }

        for (int i = 0; i < V; ++i) {
            auto &p = m_nodes[static_cast<std::size_t>(i)].pos;
            p[0] += std::clamp(disp[static_cast<std::size_t>(i)][0], -0.07f, 0.07f);
            p[1] += std::clamp(disp[static_cast<std::size_t>(i)][1], -0.07f, 0.07f);
            p[2] += std::clamp(disp[static_cast<std::size_t>(i)][2], -0.07f, 0.07f);
        }
    }

    // Center and isotropically normalize the 3D constellation (zero hard box/ceiling clipping!)
    if (V > 0) {
        float cx = 0.f, cy = 0.f, cz = 0.f;
        for (const auto &n : m_nodes) {
            cx += n.pos[0]; cy += n.pos[1]; cz += n.pos[2];
        }
        const float invV = 1.f / float(V);
        cx *= invV; cy *= invV; cz *= invV;
        float maxR = 0.001f;
        for (auto &n : m_nodes) {
            n.pos[0] -= cx;
            n.pos[1] -= cy;
            n.pos[2] -= cz;
            maxR = std::max(maxR, std::sqrt(n.pos[0] * n.pos[0] + n.pos[1] * n.pos[1] + n.pos[2] * n.pos[2]));
        }
        const float normScale = 1.42f / maxR;
        for (auto &n : m_nodes) {
            n.pos[0] *= normScale;
            n.pos[1] *= normScale;
            n.pos[2] *= normScale;
        }
    }

    computeTopologyMetrics();
    if (!m_nodes.empty()) {
        m_selectedIdx = 0;
        m_selectedEmergent = false;
    }

    const double buildMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    m_statusText = tr("%1 concepts → %2 3D clusters · %3 nerve edges · β₀=%4 β₁=%5 · built in %6 ms")
                       .arg(C).arg(V).arg(m_edges.size()).arg(m_betti0).arg(m_betti1)
                       .arg(buildMs, 0, 'f', 1);
    emit graphChanged();
    emit selectionChanged();
    update();
}

void MapperReebItem::computeTopologyMetrics() {
    const int V = static_cast<int>(m_nodes.size());
    if (V == 0) {
        m_betti0 = 0;
        m_betti1 = 0;
        return;
    }
    UnionFind uf(V);
    for (const auto &e : m_edges) uf.unite(e.a, e.b);
    std::unordered_set<int> roots;
    for (int i = 0; i < V; ++i) roots.insert(uf.find(i));
    m_betti0 = static_cast<int>(roots.size());
    m_betti1 = std::max(0, static_cast<int>(m_edges.size()) - V + m_betti0);
}

// ── Real-Time Per-Token Update (< 50 us/token, Zero Hit to Decode Rate!) ─────────────────────────

void MapperReebItem::ingestLiveToken(const LiveMapperToken &tok, bool isReset) {
    if (m_nodes.empty()) return;
    const int K = m_snapshot.kDim;
    if (static_cast<int>(tok.z.size()) != K) return;

    const auto t0 = std::chrono::steady_clock::now();
    if (isReset) resetLiveOverlay();

    // 1. Unit-normalize incoming live residual projection z_t in R^K
    std::vector<float> zUnit = tok.z;
    normalizeVec(zUnit);

    // 2. Temporal persistence cos(z_t, z_{t-1}) — distinguishes genuine emergent attractors from noise!
    float persistence = 0.f;
    if (static_cast<int>(m_prevLiveZ.size()) == K) {
        persistence = std::max(0.f, dotVec(zUnit.data(), m_prevLiveZ.data(), K));
    }
    m_prevLiveZ = zUnit;
    m_livePersistence = 0.65 * m_livePersistence + 0.35 * double(persistence);

    // 3. Score all pretrained 3D Mapper clusters via cache-hot m_fastCentroids (< 80 us even at V=3000!)
    const int V = static_cast<int>(m_nodes.size());
    std::array<int, 4> topIdx{-1, -1, -1, -1};
    std::array<float, 4> topSim{-2.f, -2.f, -2.f, -2.f};
    const int fK = (m_fastK > 0 && static_cast<int>(m_fastCentroids.size()) == V * m_fastK) ? m_fastK : K;

    for (int i = 0; i < V; ++i) {
        auto &n = m_nodes[static_cast<std::size_t>(i)];
        const float *cptr = (fK == m_fastK)
                                ? (m_fastCentroids.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(fK))
                                : n.centroidZ.data();
        const float sim = dotVec(zUnit.data(), cptr, fK);
        const float act = std::clamp((sim - 0.14f) / 0.50f, 0.f, 1.f);
        n.liveAct = std::max(n.liveAct * 0.86f, act);
        n.peakLiveAct = std::max(n.peakLiveAct * 0.992f, act);

        // Insert into top-4 activated clusters
        for (int r = 0; r < 4; ++r) {
            if (sim > topSim[static_cast<std::size_t>(r)]) {
                for (int s = 3; s > r; --s) {
                    topSim[static_cast<std::size_t>(s)] = topSim[static_cast<std::size_t>(s - 1)];
                    topIdx[static_cast<std::size_t>(s)] = topIdx[static_cast<std::size_t>(s - 1)];
                }
                topSim[static_cast<std::size_t>(r)] = sim;
                topIdx[static_cast<std::size_t>(r)] = i;
                break;
            }
        }
    }
    // Refine top-4 similarities with exact full-K dot product
    if (fK < K) {
        for (int r = 0; r < 4; ++r) {
            const int idx = topIdx[static_cast<std::size_t>(r)];
            if (idx >= 0) topSim[static_cast<std::size_t>(r)] = dotVec(zUnit.data(), m_nodes[static_cast<std::size_t>(idx)].centroidZ.data(), K);
        }
    }

    // 4. Compute Out-of-Backbone Residual ||z_perp|| + Multi-Flare Bridge Span
    //    Gram-Schmidt orthogonalize top-3 activated centroids against zUnit
    std::vector<float> rem = zUnit;
    std::vector<std::vector<float>> basis;
    for (int r = 0; r < 3; ++r) {
        const int idx = topIdx[static_cast<std::size_t>(r)];
        if (idx < 0) continue;
        std::vector<float> b = m_nodes[static_cast<std::size_t>(idx)].centroidZ;
        for (const auto &prev : basis) {
            const float d = dotVec(b.data(), prev.data(), K);
            for (int k = 0; k < K; ++k) b[static_cast<std::size_t>(k)] -= d * prev[static_cast<std::size_t>(k)];
        }
        const float bn = normVec(b.data(), K);
        if (bn > 0.15f) {
            const float inv = 1.f / bn;
            for (float &x : b) x *= inv;
            const float proj = dotVec(rem.data(), b.data(), K);
            for (int k = 0; k < K; ++k) rem[static_cast<std::size_t>(k)] -= proj * b[static_cast<std::size_t>(k)];
            basis.push_back(std::move(b));
        }
    }
    const float backboneOob = std::clamp(normVec(rem.data(), K), 0.f, 1.f);
    const float serverOob = (tok.oob > 0.001f) ? std::clamp(tok.oob, 0.f, 1.f) : backboneOob;

    // Check if top-2 activated clusters bridge distant flares (not directly adjacent on the Mapper nerve!)
    bool distantBridge = false;
    float flareSpan3D = 0.f;
    if (topIdx[0] >= 0 && topIdx[1] >= 0 && topSim[1] > 0.22f) {
        const int a = topIdx[0], b = topIdx[1];
        const auto &pa = m_nodes[static_cast<std::size_t>(a)].pos;
        const auto &pb = m_nodes[static_cast<std::size_t>(b)].pos;
        flareSpan3D = std::sqrt((pa[0] - pb[0]) * (pa[0] - pb[0]) +
                                (pa[1] - pb[1]) * (pa[1] - pb[1]) +
                                (pa[2] - pb[2]) * (pa[2] - pb[2]));
        const auto &na = m_adj[static_cast<std::size_t>(a)];
        const bool directEdge = (std::find(na.begin(), na.end(), b) != na.end());
        distantBridge = (!directEdge && flareSpan3D > 0.42f);
    }

    // Combined Hidden Sub-Lexical Emergence Score E_xi(t) in [0..1]
    const float rawOob = std::clamp(0.55f * serverOob + 0.45f * backboneOob, 0.f, 1.f);
    const float hiddenXiScore = std::clamp(
        rawOob * (0.55f + 0.45f * persistence) + (distantBridge ? 0.22f : 0.f),
        0.f, 1.f);
    m_liveHiddenXi = 0.55 * m_liveHiddenXi + 0.45 * double(hiddenXiScore);

    // Paint local hidden ξ⊥ energy onto activated backbone nodes
    for (int r = 0; r < 3; ++r) {
        const int idx = topIdx[static_cast<std::size_t>(r)];
        if (idx >= 0 && topSim[static_cast<std::size_t>(r)] > 0.18f) {
            auto &n = m_nodes[static_cast<std::size_t>(idx)];
            n.hiddenXi = std::max(n.hiddenXi * 0.96f, hiddenXiScore * (1.f - 0.22f * float(r)));
        }
    }

    // 5. Compute live thought 3D position (barycenter of top-3 activated pretrained flares)
    std::array<float, 3> livePos{0.f, 0.f, 0.f};
    float wSum = 0.f;
    std::vector<int> anchors;
    for (int r = 0; r < 3; ++r) {
        const int idx = topIdx[static_cast<std::size_t>(r)];
        if (idx < 0 || topSim[static_cast<std::size_t>(r)] < 0.14f) continue;
        const float w = std::max(0.05f, topSim[static_cast<std::size_t>(r)]);
        const auto &p = m_nodes[static_cast<std::size_t>(idx)].pos;
        livePos[0] += p[0] * w;
        livePos[1] += p[1] * w;
        livePos[2] += p[2] * w;
        wSum += w;
        anchors.push_back(idx);
    }
    if (wSum > 1e-5f) {
        livePos[0] /= wSum;
        livePos[1] /= wSum;
        livePos[2] /= wSum;
    }

    // 6. Live 3D Emergent Bridge / Handle Spawning!
    //    Triggered when residual is genuinely emergent: either high out-of-backbone/hidden ξ energy
    //    OR simultaneously bridging distant pretrained flares with temporal persistence.
    const bool qualifiesEmergent =
        !anchors.empty() &&
        ((hiddenXiScore >= 0.48f && (persistence >= 0.35f || m_liveTokenCount >= 2)) ||
         (distantBridge && rawOob >= 0.36f));

    int activeEmergentIdx = -1;
    if (qualifiesEmergent) {
        // Check if this matches an existing emergent 3D bridge cluster
        int bestE = -1;
        float bestESim = -2.f;
        for (int e = 0; e < static_cast<int>(m_emergent.size()); ++e) {
            const float sim = dotVec(zUnit.data(), m_emergent[static_cast<std::size_t>(e)].centroidZ.data(), K);
            if (sim > bestESim) {
                bestESim = sim;
                bestE = e;
            }
        }

        const QString cleanTok = tok.tokText.trimmed();
        constexpr int kMaxEmergent = 36;
        if (bestE >= 0 && (bestESim >= 0.74f || static_cast<int>(m_emergent.size()) >= kMaxEmergent)) {
            auto &en = m_emergent[static_cast<std::size_t>(bestE)];
            const float eta = 1.f / float(std::min(24, en.hitCount + 1));
            for (int k = 0; k < K; ++k) {
                en.centroidZ[static_cast<std::size_t>(k)] =
                    (1.f - eta) * en.centroidZ[static_cast<std::size_t>(k)] + eta * zUnit[static_cast<std::size_t>(k)];
            }
            normalizeVec(en.centroidZ);
            en.hitCount += 1;
            en.liveAct = 1.0f;
            en.hiddenXi = std::max(en.hiddenXi * 0.85f + 0.15f * hiddenXiScore, hiddenXiScore);
            en.persistence = std::max(en.persistence, persistence);
            en.isHiddenXi = en.simdLabeled ? (en.vocabMatch < 0.32f) : (en.hiddenXi >= 0.56f);
            // Smoothly pull 3D bridge radially outward & upward above the organic constellation
            const float rLive = std::sqrt(livePos[0] * livePos[0] + livePos[1] * livePos[1] + livePos[2] * livePos[2] + 1e-4f);
            const float lift = 0.34f + 0.48f * en.hiddenXi;
            const float tx = livePos[0] + (livePos[0] / rLive) * (lift * 0.45f);
            const float ty = std::max(livePos[1] + lift, 0.65f + 0.45f * en.hiddenXi);
            const float tz = livePos[2] + (livePos[2] / rLive) * (lift * 0.45f);
            en.pos[0] = 0.85f * en.pos[0] + 0.15f * tx;
            en.pos[1] = 0.85f * en.pos[1] + 0.15f * ty;
            en.pos[2] = 0.85f * en.pos[2] + 0.15f * tz;
            if (!cleanTok.isEmpty() && !en.recentTokens.contains(cleanTok)) {
                en.recentTokens.push_back(cleanTok);
                if (en.recentTokens.size() > 6) en.recentTokens.pop_front();
            }
            // Merge any newly bridged anchor flare
            for (int anc : anchors) {
                if (static_cast<int>(en.anchorClusters.size()) < 4 &&
                    std::find(en.anchorClusters.begin(), en.anchorClusters.end(), anc) == en.anchorClusters.end()) {
                    en.anchorClusters.push_back(anc);
                    ++m_emergentHandles;
                }
            }
            activeEmergentIdx = bestE;
        } else {
            // Spawn brand-new 3D Emergent Bridge arching ABOVE the pretrained constellation!
            EmergentNode en;
            en.id = static_cast<int>(m_emergent.size());
            en.centroidZ = zUnit;
            en.anchorClusters = anchors;
            en.hitCount = 1;
            en.birthTokenIdx = m_liveTokenCount;
            en.liveAct = 1.0f;
            en.hiddenXi = hiddenXiScore;
            en.persistence = persistence;
            en.vocabMatch = std::clamp(1.f - rawOob, 0.05f, 0.90f);
            en.isHiddenXi = (hiddenXiScore >= 0.56f);
            const float rLive = std::sqrt(livePos[0] * livePos[0] + livePos[1] * livePos[1] + livePos[2] * livePos[2] + 1e-4f);
            const float lift = 0.38f + 0.48f * hiddenXiScore;
            const float jitterAng = float(en.id) * 2.39996f;
            en.pos = {
                livePos[0] + (livePos[0] / rLive) * (lift * 0.45f) + 0.08f * std::cos(jitterAng),
                std::max(livePos[1] + lift, 0.65f + 0.45f * hiddenXiScore),
                livePos[2] + (livePos[2] / rLive) * (lift * 0.45f) + 0.08f * std::sin(jitterAng)
            };
            if (!cleanTok.isEmpty()) en.recentTokens.push_back(cleanTok);
            const QString a0 = m_nodes[static_cast<std::size_t>(anchors[0])].label;
            const QString a1 = (anchors.size() >= 2) ? m_nodes[static_cast<std::size_t>(anchors[1])].label : QString();
            en.label = en.isHiddenXi
                           ? (a1.isEmpty() ? QStringLiteral("ξ%1 · Hidden (%2)").arg(en.id + 1).arg(a0)
                                           : QStringLiteral("ξ%1 · %2 ↔ %3").arg(en.id + 1).arg(a0, a1))
                           : (cleanTok.isEmpty() ? QStringLiteral("Emergent #%1").arg(en.id + 1)
                                                 : QStringLiteral("%1 (bridge)").arg(cleanTok));
            m_emergentHandles += std::max(1, static_cast<int>(anchors.size()) - 1);
            activeEmergentIdx = en.id;
            m_emergent.push_back(std::move(en));
        }

        // Link sequential emergent transitions into an emergent thought skeleton
        if (activeEmergentIdx >= 0 && !m_trail.empty()) {
            // Pull live comet point up onto the emergent 3D arch!
            livePos = m_emergent[static_cast<std::size_t>(activeEmergentIdx)].pos;
        }
        if (m_emergent.size() >= 2 && activeEmergentIdx >= 0) {
            const int prevE = static_cast<int>(m_emergent.size()) - 2;
            if (prevE != activeEmergentIdx) {
                const std::pair<int, int> edge{std::min(prevE, activeEmergentIdx),
                                               std::max(prevE, activeEmergentIdx)};
                if (std::find(m_emergentChain.begin(), m_emergentChain.end(), edge) == m_emergentChain.end()) {
                    m_emergentChain.push_back(edge);
                }
            }
        }
    }

    // 7. Append to live 3D thought comet trail
    m_trail.push_back({livePos, hiddenXiScore, tok.tokText});
    if (m_trail.size() > 72) m_trail.pop_front();

    ++m_liveTokenCount;
    m_lastTokenText = tok.tokText;
    m_lastUpdateUs = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();

    maybeScheduleAutoSimdLabel();
    emitLiveThrottled(false);
    update();
}

void MapperReebItem::emitLiveThrottled(bool force) {
    if (force || !m_liveUiTimer.isValid() || m_liveUiTimer.elapsed() >= 90) {
        m_liveUiTimer.restart();
        emit liveChanged();
        emit graphChanged();
        if (m_selectedEmergent) emit selectionChanged();
    }
}

// ── Async Background SIMD Super-SelfIE Labeling of Emergent 3D Bridges ──────────────────────────

void MapperReebItem::maybeScheduleAutoSimdLabel() {
    if (!m_autoLabelEmergent || !m_modelLoaded || m_simdReply) return;
    if (m_simdThrottleTimer.isValid() && m_simdThrottleTimer.elapsed() < 2600) return;

    bool hasUnlabeledPersistent = false;
    for (const auto &e : m_emergent) {
        if (!e.simdLabeled && e.hitCount >= 2) {
            hasUnlabeledPersistent = true;
            break;
        }
    }
    if (hasUnlabeledPersistent) labelEmergentViaSimd();
}

void MapperReebItem::labelEmergentViaSimd() {
    if (m_simdReply) return;
    if (!m_modelLoaded || m_apiBaseUrl.isEmpty() || m_emergent.empty()) {
        m_simdStatus = m_emergent.empty()
                           ? tr("No emergent 3D bridges yet — generate tokens to spawn live bridges.")
                           : tr("Load this model on the engine to run live SIMD Super-SelfIE labeling.");
        emit simdChanged();
        return;
    }

    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab) {
        m_simdStatus = tr("SIMD Super-SelfIE bridge labeling requires a live Autobrane source.");
        emit simdChanged();
        return;
    }

    std::vector<int> targetIds;
    std::vector<float> zBatch;
    for (int i = 0; i < static_cast<int>(m_emergent.size()) && static_cast<int>(targetIds.size()) < 16; ++i) {
        if (!m_emergent[static_cast<std::size_t>(i)].simdLabeled) {
            targetIds.push_back(i);
            const auto &z = m_emergent[static_cast<std::size_t>(i)].centroidZ;
            zBatch.insert(zBatch.end(), z.begin(), z.end());
        }
    }
    // If all are already labeled, re-label the top-12 most active emergent nodes
    if (targetIds.empty()) {
        for (int i = 0; i < std::min(12, static_cast<int>(m_emergent.size())); ++i) {
            targetIds.push_back(i);
            const auto &z = m_emergent[static_cast<std::size_t>(i)].centroidZ;
            zBatch.insert(zBatch.end(), z.begin(), z.end());
        }
    }

    int hDim = 0;
    const auto lifted = ab->liftKBatchToResiduals(zBatch, static_cast<int>(targetIds.size()), -1, &hDim);
    if (lifted.empty() || hDim <= 0) {
        m_simdStatus = tr("Pack has no pseudoinverse lift matrix for SIMD Super-SelfIE.");
        emit simdChanged();
        return;
    }

    const int M = static_cast<int>(targetIds.size());
    QByteArray rawBytes(reinterpret_cast<const char *>(lifted.data()),
                        static_cast<int>(lifted.size() * sizeof(float)));
    QJsonObject payload;
    const QString mKey = m_modelKey.isEmpty() ? m_snapshot.modelKey : m_modelKey;
    if (!mKey.isEmpty()) payload.insert(QStringLiteral("model"), mKey);
    payload.insert(QStringLiteral("count"), M);
    payload.insert(QStringLiteral("hidden_dim"), hDim);
    payload.insert(QStringLiteral("residuals_b64"), QString::fromLatin1(rawBytes.toBase64()));
    payload.insert(QStringLiteral("mode"), QStringLiteral("simd"));
    payload.insert(QStringLiteral("top_k"), 4);
    payload.insert(QStringLiteral("dedup_cos_thresh"), 0.98);
    payload.insert(QStringLiteral("subtract_batch_mean"), M >= 3);
    payload.insert(QStringLiteral("mean_peel_weight"), 0.45);
    payload.insert(QStringLiteral("wait"), false);

    m_pendingSimdEmergentIds = targetIds;
    m_simdThrottleTimer.restart();
    m_simdStatus = tr("SIMD labeling %1 emergent 3D bridges...").arg(M);
    emit simdChanged();

    QNetworkRequest req(QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/super_selfie")));
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    m_simdReply = m_nam.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));

    connect(m_simdReply, &QNetworkReply::finished, this, [this]() {
        QPointer<QNetworkReply> rep = m_simdReply;
        m_simdReply = nullptr;
        if (!rep) return;
        const QByteArray raw = rep->readAll();
        const auto err = rep->error();
        const QString errStr = rep->errorString();
        rep->deleteLater();

        const QJsonObject root = QJsonDocument::fromJson(raw).object();
        if (err != QNetworkReply::NoError || raw.isEmpty()) {
            const QString srvErr = root.value(QStringLiteral("error")).toString();
            m_simdStatus = tr("Concept Scan error: %1").arg(srvErr.isEmpty() ? errStr : srvErr);
            emit simdChanged();
            return;
        }
        if (!root.value(QStringLiteral("ok")).toBool(false)) {
            m_simdStatus = root.value(QStringLiteral("error")).toString(tr("Concept Scan unavailable"));
            emit simdChanged();
            return;
        }
        const QJsonArray posArr = root.value(QStringLiteral("positions")).toArray();
        int labeledCount = 0;
        int hiddenCount = 0;
        const int n = std::min(static_cast<int>(posArr.size()), static_cast<int>(m_pendingSimdEmergentIds.size()));
        for (int i = 0; i < n; ++i) {
            const QJsonObject po = posArr[i].toObject();
            const int eId = m_pendingSimdEmergentIds[static_cast<std::size_t>(i)];
            if (eId < 0 || eId >= static_cast<int>(m_emergent.size())) continue;

            auto &en = m_emergent[static_cast<std::size_t>(eId)];
            en.simdLabeled = true;
            en.simdTokens.clear();
            const QJsonArray toks = po.value(QStringLiteral("tokens")).toArray();
            float topProb = 0.f;
            for (const auto &tv : toks) {
                const QJsonObject to = tv.toObject();
                const float prob = float(to.value(QStringLiteral("prob")).toDouble(0.0));
                if (en.simdTokens.isEmpty()) topProb = prob;
                QVariantMap tm;
                tm.insert(QStringLiteral("text"), to.value(QStringLiteral("text")).toString());
                tm.insert(QStringLiteral("prob"), double(prob));
                en.simdTokens.push_back(tm);
            }
            const QString readout = po.value(QStringLiteral("label")).toString().trimmed();
            const float conf = float(po.value(QStringLiteral("confidence")).toDouble(double(topProb)));
            // Low vocab confidence => confirmed ZERO-TOKEN HIDDEN ξ!
            en.vocabMatch = std::clamp(std::max(topProb, conf), 0.04f, 0.98f);
            en.isHiddenXi = (en.vocabMatch < 0.34f || readout.isEmpty());
            if (en.isHiddenXi) {
                en.label = readout.isEmpty()
                               ? QStringLiteral("ξ%1 (0% Token · Hidden)").arg(en.id + 1)
                               : QStringLiteral("ξ%1 · [%2]").arg(en.id + 1).arg(readout);
                ++hiddenCount;
            } else {
                en.label = QStringLiteral("SIMD · %1").arg(readout);
            }
            ++labeledCount;
        }
        const double ms = root.value(QStringLiteral("latency_ms")).toDouble(0.0);
        m_simdStatus = tr("SIMD labeled %1 bridges (%2 Hidden ξ) in %3 ms")
                           .arg(labeledCount).arg(hiddenCount).arg(ms, 0, 'f', 1);
        emit simdChanged();
        emit liveChanged();
        emit selectionChanged();
        update();
    });
}

// ── Selection, Inspector Data & Camera Controls ──────────────────────────────────────────────────

QVariantMap MapperReebItem::selectedCluster() const {
    QVariantMap m;
    if (m_selectedEmergent && m_selectedIdx >= 0 && m_selectedIdx < static_cast<int>(m_emergent.size())) {
        const auto &en = m_emergent[static_cast<std::size_t>(m_selectedIdx)];
        m.insert(QStringLiteral("valid"), true);
        m.insert(QStringLiteral("isEmergent"), true);
        m.insert(QStringLiteral("isHiddenXi"), en.isHiddenXi);
        m.insert(QStringLiteral("id"), en.id);
        m.insert(QStringLiteral("label"), en.label);
        m.insert(QStringLiteral("domain"), en.isHiddenXi ? tr("Hidden Sub-Lexical ξ⊥") : tr("Emergent KV Bridge"));
        m.insert(QStringLiteral("color"), en.isHiddenXi ? QStringLiteral("#E879F9") : QStringLiteral("#10B981"));
        m.insert(QStringLiteral("population"), en.hitCount);
        m.insert(QStringLiteral("weightDensity"), 0.0);
        m.insert(QStringLiteral("liveAct"), double(en.liveAct));
        m.insert(QStringLiteral("hiddenXi"), double(en.hiddenXi));
        m.insert(QStringLiteral("vocabMatch"), double(en.vocabMatch));
        m.insert(QStringLiteral("persistence"), double(en.persistence));
        m.insert(QStringLiteral("birthToken"), en.birthTokenIdx);
        m.insert(QStringLiteral("recentTokens"), en.recentTokens);
        m.insert(QStringLiteral("simdTokens"), en.simdTokens);
        QStringList bridged;
        int repConceptId = -1;
        for (int anc : en.anchorClusters) {
            if (anc >= 0 && anc < static_cast<int>(m_nodes.size())) {
                const auto &an = m_nodes[static_cast<std::size_t>(anc)];
                bridged.push_back(an.label + QStringLiteral(" (") + an.domainName + QStringLiteral(")"));
                if (repConceptId < 0) repConceptId = an.representativeConceptId;
            }
        }
        m.insert(QStringLiteral("bridgedFlares"), bridged);
        m.insert(QStringLiteral("representativeConceptId"), repConceptId);
        return m;
    }

    if (!m_selectedEmergent && m_selectedIdx >= 0 && m_selectedIdx < static_cast<int>(m_nodes.size())) {
        const auto &n = m_nodes[static_cast<std::size_t>(m_selectedIdx)];
        m.insert(QStringLiteral("valid"), true);
        m.insert(QStringLiteral("isEmergent"), false);
        m.insert(QStringLiteral("isHiddenXi"), false);
        m.insert(QStringLiteral("id"), n.id);
        m.insert(QStringLiteral("label"), n.label);
        m.insert(QStringLiteral("domain"), n.domainName);
        m.insert(QStringLiteral("color"), n.domainColor.name());
        m.insert(QStringLiteral("population"), static_cast<int>(n.memberIds.size()));
        m.insert(QStringLiteral("weightDensity"), double(n.weightDensity));
        m.insert(QStringLiteral("liveAct"), double(std::max(n.liveAct, n.peakLiveAct)));
        m.insert(QStringLiteral("hiddenXi"), double(n.hiddenXi));
        m.insert(QStringLiteral("vocabMatch"), double(1.f - 0.5f * n.hiddenXi));
        m.insert(QStringLiteral("tensionDelta"), double(n.tensionDelta));
        m.insert(QStringLiteral("representativeConceptId"), n.representativeConceptId);
        QStringList members;
        for (int i = 0; i < std::min(8, static_cast<int>(n.memberIds.size())); ++i) {
            const int cid = n.memberIds[static_cast<std::size_t>(i)];
            if (cid >= 0 && cid < static_cast<int>(m_snapshot.concepts.size())) {
                members.push_back(m_snapshot.concepts[static_cast<std::size_t>(cid)].name);
            }
        }
        m.insert(QStringLiteral("memberNames"), members);
        return m;
    }

    m.insert(QStringLiteral("valid"), false);
    return m;
}

QVariantList MapperReebItem::emergentBridges() const {
    QVariantList out;
    // Sort most recently active / highest hit count first
    std::vector<int> order(m_emergent.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [this](int a, int b) {
        const auto &ea = m_emergent[static_cast<std::size_t>(a)];
        const auto &eb = m_emergent[static_cast<std::size_t>(b)];
        return (ea.hitCount + ea.hiddenXi * 4.f) > (eb.hitCount + eb.hiddenXi * 4.f);
    });
    for (int i = 0; i < std::min(12, static_cast<int>(order.size())); ++i) {
        const auto &en = m_emergent[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
        QVariantMap item;
        item.insert(QStringLiteral("id"), en.id);
        item.insert(QStringLiteral("label"), en.label);
        item.insert(QStringLiteral("isHiddenXi"), en.isHiddenXi);
        item.insert(QStringLiteral("hits"), en.hitCount);
        item.insert(QStringLiteral("hiddenXi"), double(en.hiddenXi));
        item.insert(QStringLiteral("vocabMatch"), double(en.vocabMatch));
        item.insert(QStringLiteral("anchors"), static_cast<int>(en.anchorClusters.size()));
        out.push_back(item);
    }
    return out;
}

void MapperReebItem::selectCluster(int index, bool isEmergent) {
    if (isEmergent) {
        if (index < 0 || index >= static_cast<int>(m_emergent.size())) return;
        m_selectedEmergent = true;
        m_selectedIdx = index;
    } else {
        if (index < 0 || index >= static_cast<int>(m_nodes.size())) return;
        m_selectedEmergent = false;
        m_selectedIdx = index;
    }
    emit selectionChanged();
    update();
}

void MapperReebItem::setCameraPreset(const QString &preset) {
    if (preset == QStringLiteral("top")) {
        m_cam.rx = 1.48f; m_cam.ry = 0.0f; m_cam.zoom = 1.08f;
    } else if (preset == QStringLiteral("side_emergence")) {
        m_cam.rx = 0.14f; m_cam.ry = 0.25f; m_cam.zoom = 1.15f;
    } else {
        m_cam.rx = 0.42f; m_cam.ry = 0.52f; m_cam.zoom = 1.05f;
    }
    m_cam.panX = 0.f;
    m_cam.panY = 0.f;
    update();
}

void MapperReebItem::resetCamera() {
    setCameraPreset(QStringLiteral("isometric"));
}

// ── 3D Perspective Projection & 60 FPS Rendering ─────────────────────────────────────────────────

bool MapperReebItem::project3D(const std::array<float, 3> &p, const QRectF &vp,
                               QPointF &outScr, float &outDepth, float &outScale) const {
    const float cy = std::cos(m_cam.ry), sy = std::sin(m_cam.ry);
    const float cx = std::cos(m_cam.rx), sx = std::sin(m_cam.rx);

    const float x1 = p[0] * cy - p[2] * sy;
    const float z1 = p[0] * sy + p[2] * cy;
    const float y2 = p[1] * cx - z1 * sx;
    const float z2 = p[1] * sx + z1 * cx;

    const float camDist = 3.25f / std::max(0.35f, m_cam.zoom);
    const float dz = camDist + z2;
    if (dz < 0.25f) return false;

    const float fov = float(std::min(vp.width(), vp.height())) * 0.92f;
    outScale = fov / dz;
    outScr = QPointF(
        vp.center().x() + double(m_cam.panX) + double(x1 * outScale),
        vp.center().y() + double(m_cam.panY) - double(y2 * outScale));
    outDepth = z2;
    return true;
}

QColor MapperReebItem::colorForPretrained(const MapperNode &n, const QString &mode) const {
    if (mode == QStringLiteral("weight")) return rampScientific(n.weightDensity);
    if (mode == QStringLiteral("live")) {
        const float heat = std::clamp(std::max(n.liveAct, n.peakLiveAct * 0.72f), 0.f, 1.f);
        return rampScientific(heat);
    }
    if (mode == QStringLiteral("xi")) return rampHiddenXi(n.hiddenXi);
    if (mode == QStringLiteral("delta")) return rampTension(n.tensionDelta);
    return n.domainColor;
}

void MapperReebItem::paintPanel(QPainter *p, const QRectF &rect, const QString &mode,
                                const QString &letter, const QString &title,
                                const QString &minLbl, const QString &maxLbl,
                                const QColor &badgeCol, bool isQuad,
                                std::vector<ScreenHit> &outHits) const {
    const bool light = (m_bg.lightnessF() > 0.5);
    const QColor ink = light ? QColor(20, 20, 24) : QColor(238, 241, 248);
    const QColor muted = light ? QColor(92, 92, 98) : QColor(148, 163, 184);
    const QColor border = light ? QColor(20, 20, 24, 42) : QColor(148, 163, 184, 42);

    p->save();
    p->setClipRect(rect);

    // Panel background & subtle architectural grid
    p->fillRect(rect, light ? QColor(246, 244, 238, 220) : QColor(11, 14, 22, 235));
    p->setPen(QPen(border, 1.0));
    p->drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5));

    // Panel header
    QFont hf = p->font();
    hf.setFamily(QStringLiteral("monospace"));
    hf.setPixelSize(isQuad ? 10 : 11);
    hf.setWeight(QFont::Bold);
    p->setFont(hf);
    if (!letter.isEmpty()) {
        p->setPen(badgeCol);
        p->drawText(QRectF(rect.left() + 8, rect.top() + 5, 16, 16), Qt::AlignLeft | Qt::AlignVCenter, letter);
        p->setPen(ink);
        p->drawText(QRectF(rect.left() + 24, rect.top() + 5, rect.width() - 32, 16),
                    Qt::AlignLeft | Qt::AlignVCenter, title);
    } else {
        p->setPen(ink);
        p->drawText(QRectF(rect.left() + 10, rect.top() + 6, rect.width() - 20, 16),
                    Qt::AlignLeft | Qt::AlignVCenter, title);
    }

    // Vertical colorbar on left (matching Nielson et al. small-multiples!)
    if (mode != QStringLiteral("domain")) {
        const double cbX = rect.left() + 9;
        const double cbY = rect.top() + 28;
        const double cbW = isQuad ? 7 : 9;
        const double cbH = std::max(44.0, rect.height() - 48.0);
        QLinearGradient grad(cbX, cbY + cbH, cbX, cbY);
        for (int s = 0; s <= 16; ++s) {
            const float f = float(s) / 16.f;
            QColor c = (mode == QStringLiteral("xi"))
                           ? rampHiddenXi(f)
                           : (mode == QStringLiteral("delta") ? rampTension((f - 0.5f) * 0.5f)
                                                              : rampScientific(f));
            grad.setColorAt(double(f), c);
        }
        p->fillRect(QRectF(cbX, cbY, cbW, cbH), grad);
        p->setPen(QPen(border, 1.0));
        p->drawRect(QRectF(cbX, cbY, cbW, cbH));

        QFont sf = hf;
        sf.setPixelSize(isQuad ? 8 : 9);
        sf.setWeight(QFont::Normal);
        p->setFont(sf);
        p->setPen(muted);
        p->drawText(QRectF(cbX + cbW + 4, cbY - 2, 42, 12), Qt::AlignLeft | Qt::AlignTop, maxLbl);
        p->drawText(QRectF(cbX + cbW + 4, cbY + cbH - 10, 42, 12), Qt::AlignLeft | Qt::AlignBottom, minLbl);
    }

    const QRectF vp = rect.adjusted(mode == QStringLiteral("domain") ? 12 : 48, 22, -12, -10);
    if (m_nodes.empty()) {
        p->setPen(muted);
        p->drawText(vp, Qt::AlignCenter, m_statusText);
        p->restore();
        return;
    }

    // Subtle 3D reference ground plane ring at y = 0 so 3D emergent elevation reads instantly!
    {
        QPainterPath ring;
        bool started = false;
        for (int s = 0; s <= 48; ++s) {
            const float ang = float(s) / 48.f * 2.f * kPi;
            QPointF pt; float dp = 0.f, sc = 1.f;
            if (project3D({1.22f * std::cos(ang), 0.f, 1.22f * std::sin(ang)}, vp, pt, dp, sc)) {
                if (!started) { ring.moveTo(pt); started = true; }
                else ring.lineTo(pt);
            }
        }
        p->setPen(QPen(light ? QColor(20, 20, 24, 24) : QColor(148, 163, 184, 26), 1.0, Qt::DashLine));
        p->setBrush(Qt::NoBrush);
        p->drawPath(ring);
    }

    // Project all pretrained nodes once for this panel
    const int V = static_cast<int>(m_nodes.size());
    std::vector<QPointF> scr(static_cast<std::size_t>(V));
    std::vector<float> depth(static_cast<std::size_t>(V), 0.f);
    std::vector<float> scale(static_cast<std::size_t>(V), 1.f);
    std::vector<bool> vis(static_cast<std::size_t>(V), false);
    for (int i = 0; i < V; ++i) {
        vis[static_cast<std::size_t>(i)] = project3D(
            m_nodes[static_cast<std::size_t>(i)].pos, vp,
            scr[static_cast<std::size_t>(i)], depth[static_cast<std::size_t>(i)], scale[static_cast<std::size_t>(i)]);
    }

    // 1. Batched pretrained simplicial Mapper nerve edges (4 drawLines() calls instead of 20,000 setPen/drawLine!)
    const bool denseGraph = (V > 600);
    const double edgeWidthBase = isQuad ? 0.65 : (denseGraph ? 0.85 : 1.05);
    const float edgeMinW = (m_dragging && V > 1000)
                               ? 0.36f
                               : ((V > 2400) ? 0.28f : ((V > 1400) ? 0.22f : (denseGraph ? 0.16f : 0.f)));
    const int edgeStride = (m_dragging && V > 2200) ? 2 : 1;

    QVector<QLineF> linesDim;
    QVector<QLineF> linesNear;
    QVector<QLineF> linesCross;
    QVector<QLineF> linesHot;
    linesDim.reserve(std::min<int>(static_cast<int>(m_edges.size()), 4096));
    linesNear.reserve(std::min<int>(static_cast<int>(m_edges.size()), 4096));
    linesCross.reserve(std::min<int>(static_cast<int>(m_edges.size()), 2048));

    const int nEdges = static_cast<int>(m_edges.size());
    for (int ei = 0; ei < nEdges; ei += edgeStride) {
        const auto &e = m_edges[static_cast<std::size_t>(ei)];
        if (!vis[static_cast<std::size_t>(e.a)] || !vis[static_cast<std::size_t>(e.b)]) continue;
        const auto &na = m_nodes[static_cast<std::size_t>(e.a)];
        const auto &nb = m_nodes[static_cast<std::size_t>(e.b)];
        const float liveBoost = std::max(na.liveAct, nb.liveAct);
        if (denseGraph && liveBoost < 0.22f && e.weight < edgeMinW && !e.crossDomain) continue;
        const QLineF seg(scr[static_cast<std::size_t>(e.a)], scr[static_cast<std::size_t>(e.b)]);
        if (mode == QStringLiteral("live") && liveBoost > 0.25f) {
            linesHot.append(seg);
        } else if (e.crossDomain) {
            linesCross.append(seg);
        } else {
            const float avgD = 0.5f * (depth[static_cast<std::size_t>(e.a)] + depth[static_cast<std::size_t>(e.b)]);
            if (avgD > 0.15f) linesDim.append(seg);
            else linesNear.append(seg);
        }
    }

    if (denseGraph || m_dragging) p->setRenderHint(QPainter::Antialiasing, false);
    if (!linesDim.isEmpty()) {
        p->setPen(QPen(light ? QColor(30, 41, 59, 24) : QColor(148, 163, 184, 24), edgeWidthBase));
        p->drawLines(linesDim);
    }
    if (!linesNear.isEmpty()) {
        p->setPen(QPen(light ? QColor(30, 41, 59, 52) : QColor(148, 163, 184, 54), edgeWidthBase));
        p->drawLines(linesNear);
    }
    if (!linesCross.isEmpty()) {
        p->setPen(QPen(light ? QColor(124, 58, 237, denseGraph ? 38 : 62)
                             : QColor(168, 85, 247, denseGraph ? 48 : 80), edgeWidthBase));
        p->drawLines(linesCross);
    }
    if (denseGraph || m_dragging) p->setRenderHint(QPainter::Antialiasing, true);
    if (!linesHot.isEmpty()) {
        p->setPen(QPen(QColor(245, 158, 11, 185), edgeWidthBase + 0.55));
        p->drawLines(linesHot);
    }

    // 2. Project emergent 3D bridge nodes + draw luminous curved 3D bridge arches!
    const int E = static_cast<int>(m_emergent.size());
    std::vector<QPointF> eScr(static_cast<std::size_t>(E));
    std::vector<float> eDepth(static_cast<std::size_t>(E), 0.f);
    std::vector<float> eScale(static_cast<std::size_t>(E), 1.f);
    std::vector<bool> eVis(static_cast<std::size_t>(E), false);
    if (m_showEmergentBridges && E > 0) {
        for (int i = 0; i < E; ++i) {
            eVis[static_cast<std::size_t>(i)] = project3D(
                m_emergent[static_cast<std::size_t>(i)].pos, vp,
                eScr[static_cast<std::size_t>(i)], eDepth[static_cast<std::size_t>(i)], eScale[static_cast<std::size_t>(i)]);
        }

        // Draw curved 3D topological bridge arches from each emergent node down to its anchor flares
        for (int i = 0; i < E; ++i) {
            if (!eVis[static_cast<std::size_t>(i)]) continue;
            const auto &en = m_emergent[static_cast<std::size_t>(i)];
            const bool isWeightPanel = (mode == QStringLiteral("weight"));
            QColor archCol = en.isHiddenXi ? QColor(232, 121, 249) : QColor(16, 185, 129);
            archCol.setAlpha(isWeightPanel ? 42 : int(std::clamp(0.45f + 0.50f * en.liveAct, 0.35f, 0.95f) * 255));

            for (int anc : en.anchorClusters) {
                if (anc < 0 || anc >= V || !vis[static_cast<std::size_t>(anc)]) continue;
                const auto &ap = m_nodes[static_cast<std::size_t>(anc)].pos;
                std::array<float, 3> ctrl{
                    0.5f * (ap[0] + en.pos[0]),
                    std::max(ap[1], en.pos[1]) + 0.16f,
                    0.5f * (ap[2] + en.pos[2])
                };
                QPointF cScr; float cd = 0.f, cs = 1.f;
                if (!project3D(ctrl, vp, cScr, cd, cs)) continue;

                QPainterPath arch(scr[static_cast<std::size_t>(anc)]);
                arch.quadTo(cScr, eScr[static_cast<std::size_t>(i)]);
                p->setBrush(Qt::NoBrush);
                p->setPen(QPen(archCol, isQuad ? 1.15 : 1.85,
                               en.isHiddenXi ? Qt::DashLine : Qt::SolidLine));
                p->drawPath(arch);

                // Animated energy pulse climbing the emergent handle!
                if (!isWeightPanel && !isQuad) {
                    const float t = std::fmod(m_animPhase * 0.22f + float(i * 13 + anc) * 0.19f, 1.0f);
                    const float omt = 1.f - t;
                    const QPointF bp = omt * omt * scr[static_cast<std::size_t>(anc)] +
                                       2.f * omt * t * cScr +
                                       t * t * eScr[static_cast<std::size_t>(i)];
                    p->setPen(Qt::NoPen);
                    p->setBrush(en.isHiddenXi ? QColor(250, 210, 255, 220) : QColor(167, 243, 208, 220));
                    p->drawEllipse(bp, 2.3, 2.3);
                }
            }
        }

        // Emergent-to-emergent sequential thought bridges
        if (mode != QStringLiteral("weight")) {
            for (const auto &pr : m_emergentChain) {
                if (pr.first >= E || pr.second >= E) continue;
                if (!eVis[static_cast<std::size_t>(pr.first)] || !eVis[static_cast<std::size_t>(pr.second)]) continue;
                p->setPen(QPen(QColor(232, 121, 249, 130), isQuad ? 1.0 : 1.4));
                p->drawLine(eScr[static_cast<std::size_t>(pr.first)], eScr[static_cast<std::size_t>(pr.second)]);
            }
        }
    }

    // 3. Draw Live 3D Thought Comet Ribbon streaking through the Mapper web
    if (m_showThoughtComet && m_trail.size() >= 2 && mode != QStringLiteral("weight")) {
        QPointF prevPt;
        bool hasPrev = false;
        const int T = static_cast<int>(m_trail.size());
        for (int i = 0; i < T; ++i) {
            QPointF pt; float dp = 0.f, sc = 1.f;
            if (!project3D(m_trail[static_cast<std::size_t>(i)].pos, vp, pt, dp, sc)) {
                hasPrev = false;
                continue;
            }
            if (hasPrev) {
                const float frac = float(i) / float(std::max(1, T - 1));
                QColor tc = (m_trail[static_cast<std::size_t>(i)].hiddenXi > 0.55f)
                                ? QColor(232, 121, 249)
                                : QColor(245, 158, 11);
                tc.setAlpha(int((0.15f + 0.85f * frac * frac) * 255));
                p->setPen(QPen(tc, (isQuad ? 1.4 : 2.6) * (0.4 + 0.8 * frac)));
                p->drawLine(prevPt, pt);
            }
            prevPt = pt;
            hasPrev = true;
        }
        // Glowing leading comet head
        if (hasPrev) {
            QRadialGradient rg(prevPt, isQuad ? 9.0 : 14.0);
            rg.setColorAt(0.0, QColor(255, 255, 255, 245));
            rg.setColorAt(0.4, QColor(245, 158, 11, 200));
            rg.setColorAt(1.0, QColor(245, 158, 11, 0));
            p->setPen(Qt::NoPen);
            p->setBrush(rg);
            p->drawEllipse(prevPt, isQuad ? 9.0 : 14.0, isQuad ? 9.0 : 14.0);
        }
    }

    // 4. Depth-sort ALL nodes (pretrained + emergent) back-to-front for true 3D occlusion!
    struct DrawItem {
        int idx;
        bool emergent;
        float depth;
    };
    std::vector<DrawItem> order;
    order.reserve(static_cast<std::size_t>(V + E));
    for (int i = 0; i < V; ++i) {
        if (vis[static_cast<std::size_t>(i)]) order.push_back({i, false, depth[static_cast<std::size_t>(i)]});
    }
    if (m_showEmergentBridges) {
        for (int i = 0; i < E; ++i) {
            if (eVis[static_cast<std::size_t>(i)]) order.push_back({i, true, eDepth[static_cast<std::size_t>(i)]});
        }
    }
    std::sort(order.begin(), order.end(), [](const DrawItem &a, const DrawItem &b) {
        return a.depth > b.depth; // far -> near
    });

    const float radScale = isQuad ? 0.58f : 0.96f;
    const bool fastNodes = denseGraph && (m_dragging || V > 1800);
    bool aaOn = true;
    for (const auto &it : order) {
        if (!it.emergent) {
            const auto &n = m_nodes[static_cast<std::size_t>(it.idx)];
            const QPointF pt = scr[static_cast<std::size_t>(it.idx)];
            const float persp = std::clamp(scale[static_cast<std::size_t>(it.idx)] / 220.f, 0.58f, 1.48f);
            const float r = std::max(2.0f, n.radius * radScale * persp * (1.f + 0.25f * n.liveAct));
            QColor fill = colorForPretrained(n, mode);
            const float fog = std::clamp(1.f - (it.depth + 1.2f) * 0.24f, 0.35f, 1.0f);
            fill.setAlpha(int((0.68f + 0.32f * fog) * 255));

            if (fastNodes && n.liveAct < 0.25f && (m_dragging || r <= 3.0f)) {
                if (aaOn) { p->setRenderHint(QPainter::Antialiasing, false); aaOn = false; }
                p->fillRect(QRectF(pt.x() - double(r), pt.y() - double(r), double(r) * 2.0, double(r) * 2.0), fill);
            } else {
                if (!aaOn) { p->setRenderHint(QPainter::Antialiasing, true); aaOn = true; }
                if (mode == QStringLiteral("live") && n.liveAct > 0.35f) {
                    QColor halo = fill;
                    halo.setAlpha(int(n.liveAct * 110));
                    p->setPen(Qt::NoPen);
                    p->setBrush(halo);
                    p->drawEllipse(pt, double(r + 4.5f), double(r + 4.5f));
                }
                p->setBrush(fill);
                if (denseGraph && n.liveAct < 0.28f) {
                    p->setPen(Qt::NoPen);
                } else {
                    p->setPen(QPen(light ? QColor(15, 23, 42, 130) : QColor(255, 255, 255, 95), 0.7));
                }
                p->drawEllipse(pt, double(r), double(r));
            }
            if (!m_dragging) {
                outHits.push_back({pt, std::max(4.5f, r + 3.f), it.idx, false});
            }
        } else {
            if (!aaOn) { p->setRenderHint(QPainter::Antialiasing, true); aaOn = true; }
            const auto &en = m_emergent[static_cast<std::size_t>(it.idx)];
            const QPointF pt = eScr[static_cast<std::size_t>(it.idx)];
            const float persp = std::clamp(eScale[static_cast<std::size_t>(it.idx)] / 220.f, 0.65f, 1.55f);
            const float r = std::max(3.8f, (4.8f + std::min(5.5f, std::sqrt(float(en.hitCount)) * 1.6f)) * radScale * persp);
            const bool isWeightPanel = (mode == QStringLiteral("weight"));

            QColor fill = en.isHiddenXi ? QColor(232, 121, 249) : QColor(16, 185, 129);
            if (isWeightPanel) fill = QColor(71, 85, 105, 105);

            // Pulsing dark-matter ultraviolet aura on Hidden Non-Token ξ bridges!
            if (!isWeightPanel && en.isHiddenXi) {
                const double pulseR = double(r + 5.5f + 2.2f * std::sin(m_animPhase + float(it.idx)));
                QRadialGradient rg(pt, pulseR + 4.0);
                rg.setColorAt(0.0, QColor(232, 121, 249, 130));
                rg.setColorAt(1.0, QColor(232, 121, 249, 0));
                p->setPen(Qt::NoPen);
                p->setBrush(rg);
                p->drawEllipse(pt, pulseR + 4.0, pulseR + 4.0);
                p->setBrush(Qt::NoBrush);
                p->setPen(QPen(QColor(232, 121, 249, 195), 1.1, Qt::DashLine));
                p->drawEllipse(pt, pulseR, pulseR);
            }

            // Crisp diamond geometry for Hidden ξ nodes; double-ring sphere for KV-bound emergent bridges
            p->setBrush(fill);
            p->setPen(QPen(QColor(255, 255, 255, isWeightPanel ? 80 : 220), 1.1));
            if (en.isHiddenXi) {
                const double dr = double(r) * 1.22;
                QPolygonF dia;
                dia << QPointF(pt.x(), pt.y() - dr) << QPointF(pt.x() + dr, pt.y())
                    << QPointF(pt.x(), pt.y() + dr) << QPointF(pt.x() - dr, pt.y());
                p->drawPolygon(dia);
            } else {
                p->drawEllipse(pt, double(r), double(r));
            }
            if (!m_dragging) outHits.push_back({pt, r + 6.f, it.idx, true});
        }
    }
    if (!aaOn) p->setRenderHint(QPainter::Antialiasing, true);

    // 5. Synchronized Selected & Hovered Reticles across every panel!
    auto drawReticle = [&](int idx, bool emerg, const QColor &col, bool dashed) {
        if (idx < 0) return;
        QPointF pt;
        if (emerg) {
            if (!m_showEmergentBridges || idx >= E || !eVis[static_cast<std::size_t>(idx)]) return;
            pt = eScr[static_cast<std::size_t>(idx)];
        } else {
            if (idx >= V || !vis[static_cast<std::size_t>(idx)]) return;
            pt = scr[static_cast<std::size_t>(idx)];
        }
        p->setBrush(Qt::NoBrush);
        p->setPen(QPen(col, 2.0, dashed ? Qt::DashLine : Qt::SolidLine));
        p->drawEllipse(pt, isQuad ? 9.0 : 12.5, isQuad ? 9.0 : 12.5);
    };
    drawReticle(m_selectedIdx, m_selectedEmergent, QColor(245, 158, 11), false);
    if (m_hoveredIdx >= 0 && (m_hoveredIdx != m_selectedIdx || m_hoveredEmergent != m_selectedEmergent)) {
        drawReticle(m_hoveredIdx, m_hoveredEmergent, QColor(255, 255, 255, 220), true);
    }

    // 6. Crisp non-cluttered labels in Single 3D view (top emergent bridges + hottest flares)
    if (m_showLabels && !isQuad) {
        QFont lf = hf;
        lf.setPixelSize(10);
        p->setFont(lf);
        std::vector<QRectF> placed;
        auto tryDrawPill = [&](const QPointF &pt, const QString &txt, const QColor &col, bool bold) {
            if (txt.isEmpty()) return;
            const QString clipped = (txt.size() > 26) ? (txt.left(25) + QStringLiteral("…")) : txt;
            const double tw = QFontMetricsF(lf).horizontalAdvance(clipped) + 10.0;
            const QRectF box(pt.x() - tw * 0.5, pt.y() - 23.0, tw, 16.0);
            if (!vp.contains(box.center())) return;
            for (const auto &pb : placed) {
                if (pb.intersects(box.adjusted(-3, -2, 3, 2))) return;
            }
            placed.push_back(box);
            p->fillRect(box, light ? QColor(250, 248, 243, 225) : QColor(12, 15, 24, 220));
            p->setPen(QPen(col, bold ? 1.4 : 0.9));
            p->drawRect(box);
            p->setPen(bold ? col : ink);
            p->drawText(box, Qt::AlignCenter, clipped);
        };

        // Always prioritize selected / hovered node first
        if (m_hoveredIdx >= 0) {
            if (m_hoveredEmergent && m_hoveredIdx < E && eVis[static_cast<std::size_t>(m_hoveredIdx)]) {
                const auto &en = m_emergent[static_cast<std::size_t>(m_hoveredIdx)];
                tryDrawPill(eScr[static_cast<std::size_t>(m_hoveredIdx)], en.label,
                            en.isHiddenXi ? QColor(232, 121, 249) : QColor(16, 185, 129), true);
            } else if (!m_hoveredEmergent && m_hoveredIdx < V && vis[static_cast<std::size_t>(m_hoveredIdx)]) {
                const auto &n = m_nodes[static_cast<std::size_t>(m_hoveredIdx)];
                tryDrawPill(scr[static_cast<std::size_t>(m_hoveredIdx)], n.label, QColor(245, 158, 11), true);
            }
        }
        // Top 5 emergent bridges
        if (m_showEmergentBridges) {
            for (int i = E - 1; i >= std::max(0, E - 6); --i) {
                if (!eVis[static_cast<std::size_t>(i)]) continue;
                const auto &en = m_emergent[static_cast<std::size_t>(i)];
                tryDrawPill(eScr[static_cast<std::size_t>(i)], en.label,
                            en.isHiddenXi ? QColor(232, 121, 249) : QColor(16, 185, 129), true);
            }
        }
        // Top 8 landmark pretrained flares (highest live activation or largest population)
        std::vector<int> topPre(static_cast<std::size_t>(V));
        std::iota(topPre.begin(), topPre.end(), 0);
        std::partial_sort(topPre.begin(), topPre.begin() + std::min(10, V), topPre.end(),
                          [this](int a, int b) {
                              const auto &na = m_nodes[static_cast<std::size_t>(a)];
                              const auto &nb = m_nodes[static_cast<std::size_t>(b)];
                              return (na.liveAct * 2.5f + na.weightDensity) > (nb.liveAct * 2.5f + nb.weightDensity);
                          });
        for (int i = 0; i < std::min(10, V); ++i) {
            const int idx = topPre[static_cast<std::size_t>(i)];
            if (!vis[static_cast<std::size_t>(idx)]) continue;
            const auto &n = m_nodes[static_cast<std::size_t>(idx)];
            tryDrawPill(scr[static_cast<std::size_t>(idx)], n.label, n.domainColor, false);
        }
    }

    p->restore();
}

void MapperReebItem::paint(QPainter *painter) {
    if (!painter) return;
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->fillRect(boundingRect(), m_bg);
    m_lastHits.clear();

    const QRectF bounds = boundingRect().adjusted(6, 6, -6, -6);
    if (bounds.width() < 40 || bounds.height() < 40) return;

    if (m_viewMode == QStringLiteral("quad")) {
        const double gap = 6.0;
        const double pw = (bounds.width() - gap) * 0.5;
        const double ph = (bounds.height() - gap) * 0.5;
        paintPanel(painter, QRectF(bounds.left(), bounds.top(), pw, ph),
                   QStringLiteral("weight"), QStringLiteral("a"),
                   tr("Pretrained Weight Density (Static)"), QStringLiteral("0%"), QStringLiteral("100%"),
                   QColor(56, 189, 248), true, m_lastHits);
        paintPanel(painter, QRectF(bounds.left() + pw + gap, bounds.top(), pw, ph),
                   QStringLiteral("live"), QStringLiteral("b"),
                   tr("Live Token Activation (%1 tok)").arg(m_liveTokenCount), QStringLiteral("0%"), QStringLiteral("100%"),
                   QColor(245, 158, 11), true, m_lastHits);
        paintPanel(painter, QRectF(bounds.left(), bounds.top() + ph + gap, pw, ph),
                   QStringLiteral("xi"), QStringLiteral("c"),
                   tr("Hidden Non-Token Mass ||ξ⊥||"), QStringLiteral("0%"), QStringLiteral("95%"),
                   QColor(232, 121, 249), true, m_lastHits);
        paintPanel(painter, QRectF(bounds.left() + pw + gap, bounds.top() + ph + gap, pw, ph),
                   QStringLiteral("delta"), QStringLiteral("d"),
                   m_snapshot.isXenobrane ? tr("Cross-Model Tension Δ") : tr("Local Curvature / Dispersion Δ"),
                   QStringLiteral("-0.25"), QStringLiteral("+0.25"),
                   QColor(16, 185, 129), true, m_lastHits);
    } else {
        QString title;
        QString minL = QStringLiteral("0%"), maxL = QStringLiteral("100%");
        QColor bCol = m_accent;
        if (m_colorMode == QStringLiteral("weight")) {
            title = tr("3D MAPPER-REEB · PRETRAINED WEIGHT DENSITY");
            bCol = QColor(56, 189, 248);
        } else if (m_colorMode == QStringLiteral("xi")) {
            title = tr("3D MAPPER-REEB · HIDDEN NON-TOKEN MASS ||ξ⊥||");
            maxL = QStringLiteral("95%");
            bCol = QColor(232, 121, 249);
        } else if (m_colorMode == QStringLiteral("delta")) {
            title = m_snapshot.isXenobrane ? tr("3D MAPPER-REEB · CROSS-MODEL TENSION Δ")
                                           : tr("3D MAPPER-REEB · CURVATURE / DISPERSION Δ");
            minL = QStringLiteral("-0.25");
            maxL = QStringLiteral("+0.25");
            bCol = QColor(16, 185, 129);
        } else if (m_colorMode == QStringLiteral("domain")) {
            title = tr("3D MAPPER-REEB · DOMAIN FLARES + LIVE EMERGENT BRIDGES");
        } else {
            title = tr("3D MAPPER-REEB · LIVE TOKEN ACTIVATION (%1 tok · %2 µs/tok)")
                        .arg(m_liveTokenCount).arg(m_lastUpdateUs, 0, 'f', 0);
            bCol = QColor(245, 158, 11);
        }
        paintPanel(painter, bounds, m_colorMode, QString(), title, minL, maxL, bCol, false, m_lastHits);
    }
}

// ── Mouse & Orbit Interaction ────────────────────────────────────────────────────────────────────

void MapperReebItem::updateHoverAt(const QPointF &pt) {
    int bestIdx = -1;
    bool bestEmerg = false;
    double bestDist = 1e9;
    // Search in reverse (front-most depth-sorted hits first; prefer emergent bridges slightly)
    for (auto it = m_lastHits.rbegin(); it != m_lastHits.rend(); ++it) {
        const double d = std::hypot(pt.x() - it->scr.x(), pt.y() - it->scr.y());
        if (d <= double(it->rad)) {
            const double eff = it->emergent ? (d * 0.72) : d;
            if (eff < bestDist) {
                bestDist = eff;
                bestIdx = it->idx;
                bestEmerg = it->emergent;
            }
        }
    }
    if (bestIdx != m_hoveredIdx || bestEmerg != m_hoveredEmergent) {
        m_hoveredIdx = bestIdx;
        m_hoveredEmergent = bestEmerg;
        update();
    }
}

void MapperReebItem::hoverMoveEvent(QHoverEvent *event) {
    updateHoverAt(event->position());
}

void MapperReebItem::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoveredIdx >= 0) {
        m_hoveredIdx = -1;
        m_hoveredEmergent = false;
        update();
    }
}

void MapperReebItem::mousePressEvent(QMouseEvent *event) {
    m_pressMouse = event->position();
    m_lastMouse = m_pressMouse;
    m_dragging = true;
    m_panning = (event->button() == Qt::RightButton || (event->modifiers() & Qt::ShiftModifier));
    updateHoverAt(m_pressMouse);
    event->accept();
}

void MapperReebItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) {
        updateHoverAt(event->position());
        return;
    }
    const QPointF delta = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    if (m_panning) {
        m_cam.panX += float(delta.x());
        m_cam.panY += float(delta.y());
    } else {
        m_cam.ry += float(delta.x()) * 0.0085f;
        m_cam.rx = std::clamp(m_cam.rx + float(delta.y()) * 0.0085f, -1.52f, 1.52f);
    }
    update();
    event->accept();
}

void MapperReebItem::mouseReleaseEvent(QMouseEvent *event) {
    const double moved = std::hypot(event->position().x() - m_pressMouse.x(),
                                    event->position().y() - m_pressMouse.y());
    m_dragging = false;
    m_panning = false;
    if (moved < 5.0) {
        updateHoverAt(event->position());
        if (m_hoveredIdx >= 0) {
            selectCluster(m_hoveredIdx, m_hoveredEmergent);
        }
    } else {
        update(); // Snap immediately to full antialiased graph & repopulate hover hit targets
    }
    event->accept();
}

void MapperReebItem::mouseDoubleClickEvent(QMouseEvent *event) {
    updateHoverAt(event->position());
    if (m_hoveredIdx >= 0) {
        selectCluster(m_hoveredIdx, m_hoveredEmergent);
        const QVariantMap sel = selectedCluster();
        const int cid = sel.value(QStringLiteral("representativeConceptId"), -1).toInt();
        if (cid >= 0) emit conceptFocusRequested(cid);
    }
    event->accept();
}

void MapperReebItem::wheelEvent(QWheelEvent *event) {
    const float dy = float(event->angleDelta().y()) / 120.f;
    m_cam.zoom = std::clamp(m_cam.zoom * std::pow(1.12f, dy), 0.45f, 3.2f);
    update();
    event->accept();
}

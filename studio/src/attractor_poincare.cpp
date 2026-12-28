#include "attractor_poincare.h"
#include "autobrane_flight.h"
#include "xenobrane_studio.h"

#include <QByteArray>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QTransform>
#include <QUrl>
#include <QVariantMap>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace {
constexpr double kPi = 3.14159265358979323846;

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline double clampd(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

inline float dotK(const float *a, const float *b, int K) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    const int k4 = K & ~3;
    int i = 0;
    for (; i < k4; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < K; ++i) s += a[i] * b[i];
    return s;
}

inline void normalizeVec(std::vector<float> &v) {
    double sq = 0.0;
    for (float x : v) sq += double(x) * double(x);
    const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
    for (float &x : v) x *= inv;
}

inline std::vector<float> slerpUnit(const std::vector<float> &a, const std::vector<float> &b, float t) {
    const int K = static_cast<int>(a.size());
    std::vector<float> out(static_cast<std::size_t>(K));
    const float cosOm = clampf(dotK(a.data(), b.data(), K), -0.9999f, 0.9999f);
    const float om = std::acos(cosOm);
    if (om < 1e-4f) {
        for (int k = 0; k < K; ++k) {
            out[static_cast<std::size_t>(k)] = a[static_cast<std::size_t>(k)] * (1.f - t) +
                                               b[static_cast<std::size_t>(k)] * t;
        }
        normalizeVec(out);
        return out;
    }
    const float sinOm = std::sin(om);
    const float w0 = std::sin((1.f - t) * om) / sinOm;
    const float w1 = std::sin(t * om) / sinOm;
    for (int k = 0; k < K; ++k) {
        out[static_cast<std::size_t>(k)] = w0 * a[static_cast<std::size_t>(k)] +
                                           w1 * b[static_cast<std::size_t>(k)];
    }
    normalizeVec(out);
    return out;
}

inline QColor lerpCol(const QColor &a, const QColor &b, double t) {
    t = clampd(t, 0.0, 1.0);
    return QColor::fromRgbF(
        a.redF() + (b.redF() - a.redF()) * t,
        a.greenF() + (b.greenF() - a.greenF()) * t,
        a.blueF() + (b.blueF() - a.blueF()) * t,
        a.alphaF() + (b.alphaF() - a.alphaF()) * t);
}

inline QString truncLabel(const QString &s, int maxLen = 22) {
    if (s.size() <= maxLen) return s;
    return s.left(maxLen - 1) + QStringLiteral("…");
}
}  // namespace

AttractorPoincareItem::AttractorPoincareItem(QQuickItem *parent)
    : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setRenderTarget(QQuickPaintedItem::FramebufferObject);
    setAntialiasing(true);

    m_animTimer.setInterval(16);
    connect(&m_animTimer, &QTimer::timeout, this, &AttractorPoincareItem::stepSwimAnimation);

    m_gpuProbeDebounce.setSingleShot(true);
    m_gpuProbeDebounce.setInterval(200);
    connect(&m_gpuProbeDebounce, &QTimer::timeout, this, &AttractorPoincareItem::runRealGpuFlowProbe);
}

AttractorPoincareItem::~AttractorPoincareItem() {
    abortGpuProbe();
}

void AttractorPoincareItem::setApiBaseUrl(const QString &url) {
    QString clean = url.trimmed();
    while (clean.endsWith(QLatin1Char('/'))) clean.chop(1);
    if (m_apiBaseUrl == clean) return;
    m_apiBaseUrl = clean;
    emit apiChanged();
}

void AttractorPoincareItem::setModelKey(const QString &key) {
    if (m_modelKey == key) return;
    m_modelKey = key;
    abortGpuProbe();
    if (m_gpuField.valid) {
        m_gpuField = RealGpuField{};
        m_gpuFlowSummary.clear();
        emit gpuFlowChanged();
    }
    emit apiChanged();
}

void AttractorPoincareItem::setModelLoaded(bool loaded) {
    if (m_modelLoaded == loaded) return;
    m_modelLoaded = loaded;
    emit apiChanged();
    if (m_modelLoaded && m_built && isVisible() && !m_swimAnimating && !m_autoSwim) {
        scheduleAutoGpuProbe();
    } else if (!m_modelLoaded) {
        abortGpuProbe();
    }
}

void AttractorPoincareItem::ensureAnimTimerState() {
    const bool needAnim = isVisible() && m_built && (m_swimAnimating || m_autoSwim);
    if (needAnim) {
        if (!m_animTimer.isActive()) m_animTimer.start();
    } else {
        if (m_animTimer.isActive()) m_animTimer.stop();
    }
}

void AttractorPoincareItem::setSource(QObject *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        connect(ab, &AutobraneFlightItem::packChanged, this, [this]() {
            abortGpuProbe();
            m_gpuField = RealGpuField{};
            m_gpuFlowSummary.clear();
            m_history.clear();
            m_recentSwimIds.clear();
            m_focalId = -1;
            m_hasFrame = false;
            m_emaMaxConv = m_emaMaxFtle = m_emaMaxXi = m_emaMaxSpd = 0.f;
            m_swimAnimating = false;
            emit gpuFlowChanged();
            ensureAnimTimerState();
            if (isVisible()) refreshFromSource();
            else m_built = false;
        });
        connect(ab, &AutobraneFlightItem::flightChanged, this, [this]() {
            if (isVisible()) syncLiveFromSource();
        });
        connect(ab, &AutobraneFlightItem::frameChanged, this, [this]() {
            if (isVisible()) syncLiveFromSource();
        });
        connect(ab, &AutobraneFlightItem::viewChanged, this, [this]() {
            if (isVisible()) syncLiveFromSource();
        });
    } else if (auto *xs = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        connect(xs, &XenobraneStudioItem::bundleChanged, this, [this]() {
            m_history.clear();
            m_recentSwimIds.clear();
            m_focalId = -1;
            m_hasFrame = false;
            m_emaMaxConv = m_emaMaxFtle = m_emaMaxXi = m_emaMaxSpd = 0.f;
            m_swimAnimating = false;
            ensureAnimTimerState();
            if (isVisible()) refreshFromSource();
            else m_built = false;
        });
    }
    emit sourceChanged();
    if (isVisible()) refreshFromSource();
}

void AttractorPoincareItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit styleChanged();
    update();
}

void AttractorPoincareItem::setBgColor(const QColor &c) {
    if (m_bg == c) return;
    m_bg = c;
    if (m_built) rebuildHeatmapImage();
    emit styleChanged();
    update();
}

void AttractorPoincareItem::setFieldMode(const QString &mode) {
    if (m_fieldMode == mode ||
        (mode != QStringLiteral("xi") && mode != QStringLiteral("ftle") && mode != QStringLiteral("flux"))) {
        return;
    }
    m_fieldMode = mode;
    rebuildHeatmapImage();
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setView3D(bool v) {
    if (m_view3D == v) return;
    m_view3D = v;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setAutoSwim(bool v) {
    if (m_autoSwim == v) return;
    m_autoSwim = v;
    m_autoSwimPause = 0.0;
    if (m_autoSwim) {
        abortGpuProbe();
        if (m_followLive) m_followLive = false;
    }
    emit viewChanged();
    if (m_autoSwim && m_built && !m_swimAnimating) {
        pickNextAutoSwimTarget();
    } else if (!m_autoSwim && m_built && !m_swimAnimating) {
        scheduleAutoGpuProbe();
    }
    ensureAnimTimerState();
}

void AttractorPoincareItem::setUseLiveContext(bool v) {
    if (m_useLiveContext == v) return;
    m_useLiveContext = v;
    abortGpuProbe();
    if (m_gpuField.valid) {
        m_gpuField = RealGpuField{};
        emit gpuFlowChanged();
    }
    if (m_built) {
        recomputeCoupledField(m_hasFrame, -1);
        scheduleAutoGpuProbe();
    }
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setFollowLive(bool v) {
    if (m_followLive == v) return;
    m_followLive = v;
    if (m_followLive && m_autoSwim) {
        m_autoSwim = false;
        ensureAnimTimerState();
    }
    emit viewChanged();
    if (m_followLive && m_built) syncLiveFromSource();
}

void AttractorPoincareItem::setShowArrows(bool v) {
    if (m_showArrows == v) return;
    m_showArrows = v;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setShowStreamlines(bool v) {
    if (m_showStreamlines == v) return;
    m_showStreamlines = v;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setShowLabels(bool v) {
    if (m_showLabels == v) return;
    m_showLabels = v;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setShowDiskGeodesics(bool v) {
    if (m_showDiskGeodesics == v) return;
    m_showDiskGeodesics = v;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setSplitRatio(double r) {
    r = clampd(r, 0.30, 0.72);
    if (std::abs(m_splitRatio - r) < 1e-4) return;
    m_splitRatio = r;
    emit viewChanged();
    update();
}

void AttractorPoincareItem::setFieldZoom(double z) {
    z = clampd(z, 0.55, 4.0);
    if (std::abs(m_fieldZoom - z) < 1e-4) return;
    m_fieldZoom = z;
    if (m_built) {
        updateFrameGeometryOnly();
        scheduleAutoGpuProbe();
    }
    emit viewChanged();
    update();
}

void AttractorPoincareItem::resetCamera() {
    m_camYaw = -0.24;
    m_camPitch = 0.22;
    m_swimBankYaw = 0.0;
    m_swimBankPitch = 0.0;
    m_swimZoom = 0.0;
    update();
}

void AttractorPoincareItem::setSearchQuery(const QString &q) {
    if (m_searchQuery == q) return;
    m_searchQuery = q;
    m_searchResults.clear();
    const QString needle = q.trimmed().toLower();
    if (m_snap.valid && !needle.isEmpty()) {
        struct Hit { int score; int id; };
        std::vector<Hit> hits;
        hits.reserve(64);
        for (const auto &c : m_snap.concepts) {
            const QString nm = c.name.toLower();
            const QString dm = c.domainName.toLower();
            int sc = 0;
            if (nm == needle) sc = 100;
            else if (nm.startsWith(needle)) sc = 70;
            else if (nm.contains(needle)) sc = 45;
            else if (dm.contains(needle)) sc = 20;
            if (sc > 0) hits.push_back({sc, c.id});
        }
        std::partial_sort(hits.begin(), hits.begin() + std::min<std::size_t>(18, hits.size()), hits.end(),
                          [](const Hit &a, const Hit &b) {
                              return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
                          });
        const int keep = std::min<int>(18, static_cast<int>(hits.size()));
        for (int i = 0; i < keep; ++i) {
            const auto &c = m_snap.concepts[static_cast<std::size_t>(hits[static_cast<std::size_t>(i)].id)];
            QVariantMap m;
            m[QStringLiteral("id")] = c.id;
            m[QStringLiteral("name")] = c.name;
            m[QStringLiteral("domain")] = c.domainName;
            m[QStringLiteral("color")] = c.domainColor.name();
            m_searchResults.push_back(m);
        }
    }
    emit searchChanged();
}

void AttractorPoincareItem::clearSearch() {
    setSearchQuery(QString());
}

void AttractorPoincareItem::refreshFromSource() {
    if (!m_source) return;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        m_snap = ab->buildConceptSnapshot();
        m_flow = ab->extractAttractorFlowData(-1);
    } else if (auto *xs = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        m_snap = xs->buildConceptSnapshot();
        m_flow = AttractorFlowData{};
    } else {
        return;
    }

    if (!m_snap.valid || m_snap.conceptCount <= 1 || m_snap.kDim <= 2) {
        m_built = false;
        m_statusText = QStringLiteral("Load a fitted SAE or Wiki pack to compute attractor flux.");
        ensureAnimTimerState();
        emit dataChanged();
        update();
        return;
    }

    if (m_focalId < 0 || m_focalId >= m_snap.conceptCount) {
        if (m_flow.activePeakConceptId >= 0 && m_flow.activePeakConceptId < m_snap.conceptCount) {
            m_focalId = m_flow.activePeakConceptId;
        } else {
            m_focalId = std::clamp(m_snap.defaultFocalId, 0, m_snap.conceptCount - 1);
        }
    }
    m_built = true;
    abortGpuProbe();
    if (m_gpuField.valid) {
        m_gpuField = RealGpuField{};
        emit gpuFlowChanged();
    }
    recomputeCoupledField(false, -1);
    emit focalChanged();
    ensureAnimTimerState();
    scheduleAutoGpuProbe();
    update();
}

void AttractorPoincareItem::syncLiveFromSource() {
    if (!m_source) return;
    if (!m_built) {
        refreshFromSource();
        return;
    }
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab) return;

    const int prevTap = m_flow.tapIdx;
    const int prevStep = m_flow.activeStepIdx;
    const std::size_t prevTransCount = m_flow.transitions.size();
    m_flow = ab->extractAttractorFlowData(-1);

    const bool dataChangedNow = (m_flow.tapIdx != prevTap) ||
                                (m_flow.activeStepIdx != prevStep) ||
                                (m_flow.transitions.size() != prevTransCount);

    if (m_followLive && m_flow.activePeakConceptId >= 0 &&
        m_flow.activePeakConceptId < m_snap.conceptCount &&
        m_flow.activePeakConceptId != m_focalId &&
        m_flow.activePeakConceptId != m_pendingFocalId) {
        focusConcept(m_flow.activePeakConceptId, true);
        if (!m_followLive) {
            m_followLive = true;
            emit viewChanged();
        }
        return;
    }

    if (dataChangedNow && !m_swimAnimating) {
        recomputeCoupledField(m_hasFrame, -1);
        scheduleAutoGpuProbe();
        update();
    } else if (!m_gpuField.valid && !m_flowReply && !m_swimAnimating && !m_autoSwim) {
        scheduleAutoGpuProbe();
    }
}

void AttractorPoincareItem::parallelTransportFrame(const std::vector<float> &uOld,
                                                   const std::vector<float> &uNew) {
    const int K = static_cast<int>(uOld.size());
    if (K <= 0 || static_cast<int>(uNew.size()) != K ||
        static_cast<int>(m_e1.size()) != K ||
        static_cast<int>(m_e2.size()) != K ||
        static_cast<int>(m_e3.size()) != K) {
        return;
    }
    const float denom = 1.f + dotK(uOld.data(), uNew.data(), K);
    auto transportOne = [&](std::vector<float> &e) {
        if (denom > 1e-4f) {
            const float coeff = dotK(e.data(), uNew.data(), K) / denom;
            for (int k = 0; k < K; ++k) {
                e[static_cast<std::size_t>(k)] -= coeff * (uOld[static_cast<std::size_t>(k)] +
                                                           uNew[static_cast<std::size_t>(k)]);
            }
        }
        const float d0 = dotK(e.data(), uNew.data(), K);
        for (int k = 0; k < K; ++k) e[static_cast<std::size_t>(k)] -= d0 * uNew[static_cast<std::size_t>(k)];
    };

    transportOne(m_e1);
    normalizeVec(m_e1);

    transportOne(m_e2);
    const float d21 = dotK(m_e2.data(), m_e1.data(), K);
    for (int k = 0; k < K; ++k) m_e2[static_cast<std::size_t>(k)] -= d21 * m_e1[static_cast<std::size_t>(k)];
    normalizeVec(m_e2);

    transportOne(m_e3);
    const float d31 = dotK(m_e3.data(), m_e1.data(), K);
    const float d32 = dotK(m_e3.data(), m_e2.data(), K);
    for (int k = 0; k < K; ++k) {
        m_e3[static_cast<std::size_t>(k)] -= d31 * m_e1[static_cast<std::size_t>(k)] +
                                             d32 * m_e2[static_cast<std::size_t>(k)];
    }
    normalizeVec(m_e3);
}

std::complex<double> AttractorPoincareItem::projectToDiskLive(float px, float py, float cosSim) const {
    const double dGeo = std::sqrt(std::max(0.0, 2.0 * (1.0 - double(clampf(cosSim, -1.f, 1.f)))));
    if (dGeo < 1e-4) return {0.0, 0.0};
    const double ang = std::atan2(double(py), double(px));
    const double rHyp = clampd(std::tanh(dGeo * m_diskDistScale), 0.0, 0.945);
    return std::polar(rHyp, ang);
}

void AttractorPoincareItem::focusConcept(int conceptId, bool animate) {
    if (!m_snap.valid || conceptId < 0 || conceptId >= m_snap.conceptCount) return;
    if (conceptId == m_focalId && !m_swimAnimating) return;

    if (m_followLive) {
        m_followLive = false;
        emit viewChanged();
    }

    abortGpuProbe();
    if (m_gpuField.valid) {
        m_gpuField = RealGpuField{};
        emit gpuFlowChanged();
    }

    const int K = m_snap.kDim;
    if (animate && m_hasFrame && static_cast<int>(m_u0.size()) == K) {
        // If already mid-swim, seamlessly redirect from our CURRENT continuous position m_u0!
        m_uStart = m_u0;
        m_uTarget.assign(m_snap.uCanonical.data() + static_cast<std::size_t>(conceptId) * K,
                         m_snap.uCanonical.data() + static_cast<std::size_t>(conceptId + 1) * K);
        normalizeVec(m_uTarget);

        // Compute target direction in current 3D frame for gentle hydrodynamic banking
        const float tx = dotK(m_uTarget.data(), m_e1.data(), K);
        const float ty = dotK(m_uTarget.data(), m_e2.data(), K);
        const double ang = std::atan2(double(ty), double(tx));
        m_mobiusTargetW = std::polar(0.75, ang);

        // Build C1-continuous dual-hub union neighborhood (current A + target B):
        //   * A-only nodes: presence ramps 1.0 -> 0.0
        //   * B-only nodes: presence ramps 0.0 -> 1.0 (starts at 0.0 => ZERO pop at t=0!)
        //   * Shared nodes: presence stays 1.0 throughout!
        //   * Both Hub A fluxes AND Hub B fluxes are precomputed so edges crossfade smoothly!
        m_pendingFocalId = conceptId;
        m_swimFromBack = false;
        recomputeCoupledField(true, conceptId);
        m_swimT = 0.0;
        m_swimAnimating = true;
        ensureAnimTimerState();
        update();
        return;
    }

    if (m_focalId >= 0 && m_focalId != conceptId) {
        m_history.push_back(m_focalId);
        if (m_history.size() > 64) m_history.erase(m_history.begin());
    }
    m_focalId = conceptId;
    m_pendingFocalId = -1;
    m_swimAnimating = false;
    recomputeCoupledField(m_hasFrame, -1);
    emit focalChanged();
    ensureAnimTimerState();
    scheduleAutoGpuProbe();
    update();
}

void AttractorPoincareItem::goBack() {
    if (m_history.empty()) return;
    const int prev = m_history.back();
    m_history.pop_back();
    if (prev >= 0 && prev < m_snap.conceptCount) {
        if (isVisible()) {
            focusConcept(prev, true);
            m_swimFromBack = true;
        } else {
            m_focalId = prev;
            m_pendingFocalId = -1;
            m_swimAnimating = false;
            recomputeCoupledField(m_hasFrame, -1);
            emit focalChanged();
            update();
        }
    }
}

void AttractorPoincareItem::focusLiveThought() {
    m_autoSwim = false;
    m_followLive = true;
    emit viewChanged();
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        m_flow = ab->extractAttractorFlowData(-1);
        if (m_flow.activePeakConceptId >= 0 && m_flow.activePeakConceptId < m_snap.conceptCount) {
            focusConcept(m_flow.activePeakConceptId, true);
            m_followLive = true;
            emit viewChanged();
        }
    }
}

void AttractorPoincareItem::pickNextAutoSwimTarget() {
    if (!m_built || m_nodes.size() <= 1) return;
    std::vector<int> cands;
    cands.reserve(m_nodes.size());
    for (int i = 1; i < static_cast<int>(m_nodes.size()); ++i) cands.push_back(i);
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        return m_nodes[static_cast<std::size_t>(a)].outFlux > m_nodes[static_cast<std::size_t>(b)].outFlux;
    });

    int chosenId = -1;
    for (int idx : cands) {
        const int cid = m_nodes[static_cast<std::size_t>(idx)].conceptId;
        if (cid == m_focalId) continue;
        if (std::find(m_recentSwimIds.begin(), m_recentSwimIds.end(), cid) == m_recentSwimIds.end()) {
            chosenId = cid;
            break;
        }
    }
    if (chosenId < 0 && !cands.empty()) {
        chosenId = m_nodes[static_cast<std::size_t>(cands.front())].conceptId;
    }
    if (chosenId >= 0) {
        m_recentSwimIds.push_back(m_focalId);
        if (m_recentSwimIds.size() > 8) m_recentSwimIds.erase(m_recentSwimIds.begin());
        focusConcept(chosenId, true);
    }
}

void AttractorPoincareItem::stepSwimAnimation() {
    if (!isVisible() || !m_built) {
        m_animTimer.stop();
        return;
    }

    m_flowPhase += m_swimAnimating ? 0.020 : 0.011;
    if (m_flowPhase >= 1.0) m_flowPhase -= 1.0;

    if (m_swimAnimating) {
        m_swimT += 0.022;  // ~720 ms silky smooth continuous geodesic swim!
        const double tClamped = clampd(m_swimT, 0.0, 1.0);
        // C2 quintic smootherstep (zero velocity AND zero acceleration at both ends!)
        const double s = tClamped * tClamped * tClamped * (tClamped * (tClamped * 6.0 - 15.0) + 10.0);

        if (static_cast<int>(m_uStart.size()) == m_snap.kDim &&
            static_cast<int>(m_uTarget.size()) == m_snap.kDim) {
            const std::vector<float> uNext = slerpUnit(m_uStart, m_uTarget, float(s));
            parallelTransportFrame(m_u0, uNext);
            m_u0 = uNext;

            // Smoothly update every node's presence weight (departing 1->0, arriving 0->1)
            for (auto &nd : m_nodes) {
                nd.presence = nd.startPresence * float(1.0 - s) + nd.endPresence * float(s);
            }

            // Gentle hydrodynamic banking (zero at t=0 and t=1!)
            const double bankEnv = std::sin(kPi * tClamped);
            m_swimBankYaw = clampd(m_mobiusTargetW.real() * 0.14 * bankEnv, -0.15, 0.15);
            m_swimBankPitch = clampd(-m_mobiusTargetW.imag() * 0.10 * bankEnv, -0.12, 0.12);
            m_swimZoom = 0.075 * bankEnv;

            updateFrameGeometryOnly();
        }

        if (m_swimT >= 1.0) {
            // ZERO-JOLT ARRIVAL:
            // At t=1.0, m_u0 == m_uTarget, departing nodes already have presence == 0.0,
            // arriving nodes already have presence == 1.0, Hub A edges already have alpha == 0.0,
            // and Hub B edges already have alpha == 1.0!
            // So pruning presence==0 nodes & promoting targetFlux -> primaryFlux changes ZERO pixels!!
            m_swimT = 0.0;
            m_swimAnimating = false;
            m_swimBankYaw = 0.0;
            m_swimBankPitch = 0.0;
            m_swimZoom = 0.0;
            m_mobiusTargetW = {0.0, 0.0};

            const int nextId = m_pendingFocalId;
            const bool fromBack = m_swimFromBack;
            m_pendingFocalId = -1;
            m_swimFromBack = false;

            if (nextId >= 0 && nextId < m_snap.conceptCount) {
                if (!fromBack && m_focalId >= 0 && m_focalId != nextId) {
                    m_history.push_back(m_focalId);
                    if (m_history.size() > 64) m_history.erase(m_history.begin());
                }
                m_focalId = nextId;
                const auto &fm = m_snap.concepts[static_cast<std::size_t>(m_focalId)];
                m_focalName = fm.name;
                m_focalDomain = fm.domainName;
                m_focalColor = fm.domainColor.isValid() ? fm.domainColor : m_accent;

                // Promote surviving Target-B nodes cleanly in place (ZERO geometry/field recompute jump!)
                std::vector<LocalNode> arrived;
                arrived.reserve(m_nodes.size());
                int newCenterIdx = -1;
                for (auto &nd : m_nodes) {
                    if (nd.endPresence <= 0.01f) continue;  // already invisible (presence==0)
                    nd.presence = 1.f;
                    nd.startPresence = 1.f;
                    nd.endPresence = 1.f;
                    nd.outFlux = nd.targetOutFlux;
                    nd.inFlux = nd.targetInFlux;
                    nd.totalFlux = nd.targetTotalFlux;
                    nd.isWell = nd.isTargetWell;
                    nd.isCenter = (nd.conceptId == m_focalId);
                    nd.isTargetCenter = false;
                    if (nd.isCenter) newCenterIdx = static_cast<int>(arrived.size());
                    arrived.push_back(std::move(nd));
                }
                if (newCenterIdx > 0) std::swap(arrived[0], arrived[static_cast<std::size_t>(newCenterIdx)]);
                m_nodes = std::move(arrived);

                // Rebuild cross-geodesics and inspector lists cleanly for the arrived hub
                const int K = m_snap.kDim;
                const float *uBase = m_snap.uCanonical.data();
                double sumOut = 0.0, sumIn = 0.0;
                float maxNodeFlux = 1e-4f;
                for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
                    sumOut += double(m_nodes[static_cast<std::size_t>(ni)].outFlux);
                    sumIn += double(m_nodes[static_cast<std::size_t>(ni)].inFlux);
                    maxNodeFlux = std::max(maxNodeFlux, m_nodes[static_cast<std::size_t>(ni)].totalFlux);
                }
                m_totalOutFlux = sumOut;
                m_totalInFlux = sumIn;

                std::vector<int> order(m_nodes.size() > 1 ? m_nodes.size() - 1 : 0);
                std::iota(order.begin(), order.end(), 1);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return m_nodes[static_cast<std::size_t>(a)].totalFlux > m_nodes[static_cast<std::size_t>(b)].totalFlux;
                });

                m_crossEdges.clear();
                const int nWeb = std::min<int>(44, static_cast<int>(order.size()));
                for (int a = 0; a < nWeb; ++a) {
                    const int ia = order[static_cast<std::size_t>(a)];
                    const float *ua = uBase + static_cast<std::size_t>(m_nodes[static_cast<std::size_t>(ia)].conceptId) * K;
                    int bestB = -1;
                    float bestS = 0.24f;
                    for (int b = a + 1; b < nWeb; ++b) {
                        const int ib = order[static_cast<std::size_t>(b)];
                        const float *ub = uBase + static_cast<std::size_t>(m_nodes[static_cast<std::size_t>(ib)].conceptId) * K;
                        const float sDot = dotK(ua, ub, K);
                        if (sDot > bestS) { bestS = sDot; bestB = ib; }
                    }
                    if (bestB >= 0) {
                        const float w = clampf(
                            (m_nodes[static_cast<std::size_t>(ia)].totalFlux +
                             m_nodes[static_cast<std::size_t>(bestB)].totalFlux) / (2.f * maxNodeFlux),
                            0.1f, 1.f);
                        m_crossEdges.push_back(CrossGeodesic{ia, bestB, w, bestS});
                    }
                }

                // Update inspector ranked lists
                m_outgoingLinks.clear();
                m_incomingLinks.clear();
                std::vector<int> outOrd = order;
                std::sort(outOrd.begin(), outOrd.end(), [&](int a, int b) {
                    return m_nodes[static_cast<std::size_t>(a)].outFlux > m_nodes[static_cast<std::size_t>(b)].outFlux;
                });
                for (int i = 0; i < std::min<int>(10, static_cast<int>(outOrd.size())); ++i) {
                    const auto &nd = m_nodes[static_cast<std::size_t>(outOrd[static_cast<std::size_t>(i)])];
                    if (nd.outFlux <= 1e-4f) continue;
                    QVariantMap m;
                    m[QStringLiteral("id")] = nd.conceptId;
                    m[QStringLiteral("name")] = nd.name;
                    m[QStringLiteral("domain")] = nd.domain;
                    m[QStringLiteral("color")] = nd.color.name();
                    m[QStringLiteral("flux")] = double(nd.outFlux);
                    m[QStringLiteral("share")] = (sumOut > 1e-6) ? (double(nd.outFlux) / sumOut) : 0.0;
                    m[QStringLiteral("cos")] = double(nd.cosSim);
                    m_outgoingLinks.push_back(m);
                }
                std::vector<int> inOrd = order;
                std::sort(inOrd.begin(), inOrd.end(), [&](int a, int b) {
                    return m_nodes[static_cast<std::size_t>(a)].inFlux > m_nodes[static_cast<std::size_t>(b)].inFlux;
                });
                for (int i = 0; i < std::min<int>(10, static_cast<int>(inOrd.size())); ++i) {
                    const auto &nd = m_nodes[static_cast<std::size_t>(inOrd[static_cast<std::size_t>(i)])];
                    if (nd.inFlux <= 1e-4f) continue;
                    QVariantMap m;
                    m[QStringLiteral("id")] = nd.conceptId;
                    m[QStringLiteral("name")] = nd.name;
                    m[QStringLiteral("domain")] = nd.domain;
                    m[QStringLiteral("color")] = nd.color.name();
                    m[QStringLiteral("flux")] = double(nd.inFlux);
                    m[QStringLiteral("share")] = (sumIn > 1e-6) ? (double(nd.inFlux) / sumIn) : 0.0;
                    m[QStringLiteral("cos")] = double(nd.cosSim);
                    m_incomingLinks.push_back(m);
                }

                // Update axis labels & status cleanly
                m_statusText = QStringLiteral("%1 · %2 concepts · %3 · %4%5")
                                   .arg(m_focalName)
                                   .arg(m_nodes.size())
                                   .arg(m_layerFlowLabel)
                                   .arg(m_useLiveContext && !m_flow.transitions.empty()
                                            ? QStringLiteral("Live Ctx (%1 steps)").arg(m_flow.transitions.size())
                                            : QStringLiteral("Weight-Only Flow"))
                                   .arg(m_view3D ? QStringLiteral(" · Drag to orbit 3D") : QStringLiteral(" · 2D Flat"));

                emit focalChanged();
                emit dataChanged();
            }
            m_autoSwimPause = 0.0;
            ensureAnimTimerState();
            if (!m_autoSwim) scheduleAutoGpuProbe();
        }
        update();
        return;
    }

    if (m_autoSwim) {
        m_autoSwimPause += 0.016;
        if (m_autoSwimPause >= 0.25) {
            m_autoSwimPause = 0.0;
            pickNextAutoSwimTarget();
        }
        update();
        return;
    }

    m_animTimer.stop();
}

void AttractorPoincareItem::buildFastFlow3D() {
    m_fast3D = FastFlow3D{};
    const int K = m_snap.kDim;
    if (K <= 0 || static_cast<int>(m_u0.size()) != K ||
        static_cast<int>(m_e1.size()) != K ||
        static_cast<int>(m_e2.size()) != K ||
        static_cast<int>(m_e3.size()) != K) {
        return;
    }

    if (m_flow.hasLayerFlow && static_cast<int>(m_flow.layerFlowM.size()) == K * K &&
        static_cast<int>(m_flow.layerFlowB.size()) == K) {
        const float *M = m_flow.layerFlowM.data();
        const float *B = m_flow.layerFlowB.data();

        auto matvec = [&](const std::vector<float> &v, bool addBias) {
            std::vector<float> r(static_cast<std::size_t>(K), 0.f);
            if (addBias) {
                for (int j = 0; j < K; ++j) r[static_cast<std::size_t>(j)] = B[j];
            }
            for (int i = 0; i < K; ++i) {
                const float vi = v[static_cast<std::size_t>(i)];
                if (std::abs(vi) < 1e-9f) continue;
                const float *mRow = M + static_cast<std::size_t>(i) * K;
                for (int j = 0; j < K; ++j) r[static_cast<std::size_t>(j)] += vi * mRow[j];
            }
            return r;
        };

        const std::vector<float> a[4] = {
            matvec(m_u0, true),
            matvec(m_e1, false),
            matvec(m_e2, false),
            matvec(m_e3, false)
        };
        for (int bi = 0; bi < 4; ++bi) {
            m_fast3D.projA[bi][0] = dotK(a[bi].data(), m_e1.data(), K);
            m_fast3D.projA[bi][1] = dotK(a[bi].data(), m_e2.data(), K);
            m_fast3D.projA[bi][2] = dotK(a[bi].data(), m_e3.data(), K);
            m_fast3D.projA[bi][3] = dotK(a[bi].data(), m_u0.data(), K);
        }
        // Compute exact 2D RMS scale ratio gamma2D across cardinal tangent points so the linear
        // preview undoes uniform radial contraction (eliminating the concentric "eye" artifact!)
        {
            const auto &P = m_fast3D.projA;
            const float s = std::max(0.20f, m_planeScale);
            const float n0x = P[0][0], n0y = P[0][1], n0z = P[0][2], n0u = P[0][3];
            const float invN0 = 1.f / std::max(1e-5f, std::sqrt(n0x * n0x + n0y * n0y + n0z * n0z + n0u * n0u));
            const float l0x = n0x * invN0, l0y = n0y * invN0;
            const float pts[4][2] = {{1.f, 0.f}, {-1.f, 0.f}, {0.f, 1.f}, {0.f, -1.f}};
            double sumOutSq = 0.0, sumInSq = 0.0;
            for (const auto &pt : pts) {
                const float sx = pt[0] * s, sy = pt[1] * s;
                const float invNorm = 1.f / std::sqrt(1.f + sx * sx + sy * sy);
                const float nx = (P[0][0] + sx * P[1][0] + sy * P[2][0]) * invNorm;
                const float ny = (P[0][1] + sx * P[1][1] + sy * P[2][1]) * invNorm;
                const float nz = (P[0][2] + sx * P[1][2] + sy * P[2][2]) * invNorm;
                const float nu = (P[0][3] + sx * P[1][3] + sy * P[2][3]) * invNorm;
                const float invN = 1.f / std::max(1e-5f, std::sqrt(nx * nx + ny * ny + nz * nz + nu * nu));
                const float ox = nx * invN - l0x;
                const float oy = ny * invN - l0y;
                sumOutSq += double(ox) * double(ox) + double(oy) * double(oy);
                const float ix = sx * invNorm, iy = sy * invNorm;
                sumInSq += double(ix) * double(ix) + double(iy) * double(iy);
            }
            m_fast3D.gamma2D = clampf(float(std::sqrt(sumOutSq / std::max(1e-8, sumInSq))), 0.12f, 2.5f);
        }
        m_fast3D.valid = true;
    }

    if (m_useLiveContext && !m_flow.transitions.empty()) {
        m_fast3D.ctx3.reserve(m_flow.transitions.size());
        const float invS = 1.f / std::max(0.15f, m_planeScale);
        for (const auto &tr : m_flow.transitions) {
            if (static_cast<int>(tr.zFrom.size()) != K || static_cast<int>(tr.zTo.size()) != K) continue;
            const float cosU = dotK(m_u0.data(), tr.zFrom.data(), K);
            if (cosU < 0.05f) continue;
            FastFlow3D::CtxSample3D cs;
            cs.fx = dotK(tr.zFrom.data(), m_e1.data(), K) * invS;
            cs.fy = dotK(tr.zFrom.data(), m_e2.data(), K) * invS;
            cs.fz = dotK(tr.zFrom.data(), m_e3.data(), K) * invS;
            cs.cosU = cosU;
            float dx = 0.f, dy = 0.f, dz = 0.f;
            for (int k = 0; k < K; ++k) {
                const float d = tr.zTo[static_cast<std::size_t>(k)] - tr.zFrom[static_cast<std::size_t>(k)];
                dx += d * m_e1[static_cast<std::size_t>(k)];
                dy += d * m_e2[static_cast<std::size_t>(k)];
                dz += d * m_e3[static_cast<std::size_t>(k)];
            }
            cs.dx = dx; cs.dy = dy; cs.dz = dz;
            m_fast3D.ctx3.push_back(cs);
        }
    }
}

void AttractorPoincareItem::evalVelocity3D(float px, float py, float pz,
                                           float &outVx, float &outVy, float &outVz,
                                           float &outMaxVocabCos) const {
    // 1. REAL GPU NONLINEAR TRANSFORMER FLOW FIELD (/v1/autobrane/flow_field):
    //    Bilinear interpolation of the actual GPU-measured scale-matched pullback flow
    //    through the real transformer blocks — ZERO synthetic gravity wells, ZERO LARP!
    if (m_gpuField.valid && m_gpuField.G >= 2 && !m_swimAnimating) {
        const int G = m_gpuField.G;
        const float halfSpan = std::max(0.15f, m_gpuField.effMax);
        const float u = clampf((px / halfSpan + 1.f) * 0.5f * float(G - 1), 0.f, float(G - 1));
        const float v = clampf((py / halfSpan + 1.f) * 0.5f * float(G - 1), 0.f, float(G - 1));
        const int x0 = std::min(G - 2, int(u));
        const int y0 = std::min(G - 2, int(v));
        const float fx = u - float(x0);
        const float fy = v - float(y0);
        const int i00 = y0 * G + x0;
        const int i10 = i00 + 1;
        const int i01 = i00 + G;
        const int i11 = i01 + 1;
        auto bilerp = [&](const std::vector<float> &arr) {
            const float a = arr[static_cast<std::size_t>(i00)] * (1.f - fx) +
                            arr[static_cast<std::size_t>(i10)] * fx;
            const float b = arr[static_cast<std::size_t>(i01)] * (1.f - fx) +
                            arr[static_cast<std::size_t>(i11)] * fx;
            return a * (1.f - fy) + b * fy;
        };
        outVx = bilerp(m_gpuField.vx);
        outVy = bilerp(m_gpuField.vy);
        outVz = bilerp(m_gpuField.vz);
        outMaxVocabCos = bilerp(m_gpuField.maxCos);
        return;
    }

    // 2. HONEST LINEAR CROSS-LAYER PREVIEW (used ONLY during 60 FPS geodesic swimming or before
    //    GPU probe completes): scale-matched pullback flow (undoes uniform scalar contraction
    //    gamma2D so zero artificial concentric "eye"!) + real empirical live token transitions.
    //    ZERO synthetic Gaussian gravity wells!
    const float s = m_planeScale;
    const float sx = px * s;
    const float sy = py * s;
    const float sz = pz * s;
    const float invNorm = 1.f / std::sqrt(1.f + sx * sx + sy * sy + sz * sz);

    float vx = 0.f, vy = 0.f, vz = 0.f;

    if (m_fast3D.valid) {
        const auto &P = m_fast3D.projA;
        const float n0x = P[0][0], n0y = P[0][1], n0z = P[0][2], n0u = P[0][3];
        const float invN0 = 1.f / std::max(1e-5f, std::sqrt(n0x * n0x + n0y * n0y + n0z * n0z + n0u * n0u));
        const float l0x = n0x * invN0;
        const float l0y = n0y * invN0;
        const float l0z = n0z * invN0;

        const float nx = (P[0][0] + sx * P[1][0] + sy * P[2][0] + sz * P[3][0]) * invNorm;
        const float ny = (P[0][1] + sx * P[1][1] + sy * P[2][1] + sz * P[3][1]) * invNorm;
        const float nz = (P[0][2] + sx * P[1][2] + sy * P[2][2] + sz * P[3][2]) * invNorm;
        const float nu = (P[0][3] + sx * P[1][3] + sy * P[2][3] + sz * P[3][3]) * invNorm;
        const float invN = 1.f / std::max(1e-5f, std::sqrt(nx * nx + ny * ny + nz * nz + nu * nu));

        const float invGamma = 1.f / std::max(0.12f, m_fast3D.gamma2D);
        vx += (nx * invN - l0x) * invGamma - sx * invNorm + 0.30f * l0x;
        vy += (ny * invN - l0y) * invGamma - sy * invNorm + 0.30f * l0y;
        vz += (nz * invN - l0z) * invGamma - sz * invNorm + 0.30f * l0z;
    }

    // Real empirical live token-to-token transitions (z_t -> z_{t+1}) from active flight
    if (m_useLiveContext && !m_fast3D.ctx3.empty()) {
        float wSum = 0.f, cx = 0.f, cy = 0.f, cz = 0.f;
        const float ctxInvSig2 = 3.8f / float(std::max(0.6, m_fieldZoom));
        for (const auto &cs : m_fast3D.ctx3) {
            const float d2 = (px - cs.fx) * (px - cs.fx) +
                             (py - cs.fy) * (py - cs.fy) +
                             (pz - cs.fz) * (pz - cs.fz);
            const float w = std::exp(-d2 * ctxInvSig2) * cs.cosU;
            if (w < 1e-3f) continue;
            cx += w * cs.dx; cy += w * cs.dy; cz += w * cs.dz;
            wSum += w;
        }
        if (wSum > 1e-4f) {
            const float g = std::min(1.5f, 0.55f + 0.32f * std::log1p(wSum));
            vx += g * (cx / wSum);
            vy += g * (cy / wSum);
            vz += g * (cz / wSum);
        }
    }

    // Honest dictionary cosine estimate ONLY (zero artificial attraction!)
    float maxCos = 0.f;
    for (const auto &nd : m_nodes) {
        if (nd.presence <= 1e-3f) continue;
        const float dx = nd.px - px;
        const float dy = nd.py - py;
        const float dz = nd.pz - pz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float estCos = clampf(std::max(0.f, nd.cosSim) * std::exp(-d2 * 0.45f) * nd.presence, 0.f, 1.f);
        if (estCos > maxCos) maxCos = estCos;
    }

    outVx = vx;
    outVy = vy;
    outVz = vz;
    outMaxVocabCos = maxCos;
}

void AttractorPoincareItem::updateFrameGeometryOnly() {
    const int K = m_snap.kDim;
    const float *uBase = m_snap.uCanonical.data();
    const float invScale = 0.94f / std::max(0.22f, m_planeScale);
    const float effMax = kPlaneMax * float(m_fieldZoom);

    // 1. Continuously re-project ALL nodes in BOTH 3D tangent space AND Poincare Disk directly from uCam!
    for (auto &nd : m_nodes) {
        const float *ui = uBase + static_cast<std::size_t>(nd.conceptId) * K;
        nd.cosSim = clampf(dotK(m_u0.data(), ui, K), -1.f, 1.f);
        nd.px = clampf(dotK(ui, m_e1.data(), K) * invScale, -5.0f, 5.0f);
        nd.py = clampf(dotK(ui, m_e2.data(), K) * invScale, -5.0f, 5.0f);
        nd.pz = clampf(dotK(ui, m_e3.data(), K) * invScale, -3.5f, 3.5f);
        nd.diskW = projectToDiskLive(nd.px, nd.py, nd.cosSim);
    }

    // 2. Rebuild pre-projected 4-vector FastFlow3D + per-node local intrinsic cross-layer drift
    buildFastFlow3D();
    if (m_fast3D.valid) {
        const auto &P = m_fast3D.projA;
        const float s = m_planeScale;
        const float n0x = P[0][0], n0y = P[0][1], n0z = P[0][2], n0u = P[0][3];
        const float invN0 = 1.f / std::max(1e-5f, std::sqrt(n0x * n0x + n0y * n0y + n0z * n0z + n0u * n0u));
        const float l0x = n0x * invN0, l0y = n0y * invN0, l0z = n0z * invN0;
        for (auto &nd : m_nodes) {
            const float sx = nd.px * s, sy = nd.py * s, sz = nd.pz * s;
            const float invNorm = 1.f / std::sqrt(1.f + sx * sx + sy * sy + sz * sz);
            const float nx = (P[0][0] + sx * P[1][0] + sy * P[2][0] + sz * P[3][0]) * invNorm;
            const float ny = (P[0][1] + sx * P[1][1] + sy * P[2][1] + sz * P[3][1]) * invNorm;
            const float nz = (P[0][2] + sx * P[1][2] + sy * P[2][2] + sz * P[3][2]) * invNorm;
            const float nu = (P[0][3] + sx * P[1][3] + sy * P[2][3] + sz * P[3][3]) * invNorm;
            const float invN = 1.f / std::max(1e-5f, std::sqrt(nx * nx + ny * ny + nz * nz + nu * nu));
            nd.driftX = (nx * invN - sx * invNorm) - 0.85f * l0x;
            nd.driftY = (ny * invN - sy * invNorm) - 0.85f * l0y;
            nd.driftZ = (nz * invN - sz * invNorm) - 0.85f * l0z;
        }
    }

    // 3. Re-evaluate 24x24 midplane vector field across the FULL zoomed extent [-effMax, +effMax]
    std::array<float, kGrid * kGrid> maxVocab{};
    const float cellStep = (2.f * effMax) / float(kGrid - 1);
    float rawMaxSpd = 1e-4f;
    for (int gy = 0; gy < kGrid; ++gy) {
        const float py = -effMax + float(gy) * cellStep;
        for (int gx = 0; gx < kGrid; ++gx) {
            const float px = -effMax + float(gx) * cellStep;
            float vx = 0.f, vy = 0.f, vz = 0.f, mc = 0.f;
            evalVelocity3D(px, py, 0.f, vx, vy, vz, mc);
            const int idx = gy * kGrid + gx;
            m_vx[static_cast<std::size_t>(idx)] = vx;
            m_vy[static_cast<std::size_t>(idx)] = vy;
            m_vz[static_cast<std::size_t>(idx)] = vz;
            maxVocab[static_cast<std::size_t>(idx)] = mc;
            const float spd = std::sqrt(vx * vx + vy * vy + vz * vz);
            m_speed[static_cast<std::size_t>(idx)] = spd;
            rawMaxSpd = std::max(rawMaxSpd, spd);
        }
    }

    const bool useRealGpu = (m_gpuField.valid && m_gpuField.G >= 2 && !m_swimAnimating);
    float rawMinDiv = 1e9f, rawMaxDiv = -1e9f;
    float rawMaxConv = 1e-4f, rawMaxFtle = 1e-4f, rawMaxXi = 1e-4f;
    for (int gy = 0; gy < kGrid; ++gy) {
        const int ym = std::max(0, gy - 1), yp = std::min(kGrid - 1, gy + 1);
        for (int gx = 0; gx < kGrid; ++gx) {
            const int xm = std::max(0, gx - 1), xp = std::min(kGrid - 1, gx + 1);
            const int idx = gy * kGrid + gx;
            const float dvxDx = (m_vx[static_cast<std::size_t>(gy * kGrid + xp)] -
                                 m_vx[static_cast<std::size_t>(gy * kGrid + xm)]) / (float(xp - xm) * cellStep);
            const float dvyDy = (m_vy[static_cast<std::size_t>(yp * kGrid + gx)] -
                                 m_vy[static_cast<std::size_t>(ym * kGrid + gx)]) / (float(yp - ym) * cellStep);
            const float dvxDy = (m_vx[static_cast<std::size_t>(yp * kGrid + gx)] -
                                 m_vx[static_cast<std::size_t>(ym * kGrid + gx)]) / (float(yp - ym) * cellStep);
            const float dvyDx = (m_vy[static_cast<std::size_t>(gy * kGrid + xp)] -
                                 m_vy[static_cast<std::size_t>(gy * kGrid + xm)]) / (float(xp - xm) * cellStep);
            const float div = dvxDx + dvyDy;
            rawMinDiv = std::min(rawMinDiv, div);
            rawMaxDiv = std::max(rawMaxDiv, div);
            const float conv = -div;
            m_conv[static_cast<std::size_t>(idx)] = conv;
            rawMaxConv = std::max(rawMaxConv, std::abs(conv));

            if (!useRealGpu) {
                const float a = 1.f + 0.35f * dvxDx, b = 0.35f * dvxDy;
                const float c = 0.35f * dvyDx, d = 1.f + 0.35f * dvyDy;
                const float tr = a * a + b * b + c * c + d * d;
                const float det = a * d - b * c;
                const float disc = std::sqrt(std::max(0.f, tr * tr - 4.f * det * det));
                const float ftle = std::log(std::sqrt(std::max(1.f, 0.5f * (tr + disc))));
                m_ftle[static_cast<std::size_t>(idx)] = ftle;
                rawMaxFtle = std::max(rawMaxFtle, ftle);
            }
        }
    }
    m_minDiv = (rawMinDiv < 1e8f) ? double(rawMinDiv) : 0.0;
    m_maxDiv = (rawMaxDiv > -1e8f) ? double(rawMaxDiv) : 0.0;

    if (useRealGpu) {
        // Bilinearly upsample EXACT full-H-dimensional Cauchy-Green FTLE from the real GPU pass!
        const int G = m_gpuField.G;
        const float halfSpan = std::max(0.15f, m_gpuField.effMax);
        float fMin = 1e9f, fMax = -1e9f;
        for (float f : m_gpuField.ftleFull) {
            fMin = std::min(fMin, f);
            fMax = std::max(fMax, f);
        }
        const float fSpread = std::max(1e-4f, fMax - fMin);
        m_maxFtleRidge = double(fMax - fMin);
        for (int gy = 0; gy < kGrid; ++gy) {
            const float py = -effMax + float(gy) * cellStep;
            const float v = clampf((py / halfSpan + 1.f) * 0.5f * float(G - 1), 0.f, float(G - 1));
            const int y0 = std::min(G - 2, int(v));
            const float fy = v - float(y0);
            for (int gx = 0; gx < kGrid; ++gx) {
                const float px = -effMax + float(gx) * cellStep;
                const float u = clampf((px / halfSpan + 1.f) * 0.5f * float(G - 1), 0.f, float(G - 1));
                const int x0 = std::min(G - 2, int(u));
                const float fx = u - float(x0);
                const int i00 = y0 * G + x0;
                const float a = m_gpuField.ftleFull[static_cast<std::size_t>(i00)] * (1.f - fx) +
                                m_gpuField.ftleFull[static_cast<std::size_t>(i00 + 1)] * fx;
                const float b = m_gpuField.ftleFull[static_cast<std::size_t>(i00 + G)] * (1.f - fx) +
                                m_gpuField.ftleFull[static_cast<std::size_t>(i00 + G + 1)] * fx;
                const float fVal = a * (1.f - fy) + b * fy;
                m_ftle[static_cast<std::size_t>(gy * kGrid + gx)] = clampf((fVal - fMin) / fSpread, 0.f, 1.f);
            }
        }
        m_emaMaxConv = rawMaxConv;
        m_emaMaxSpd = rawMaxSpd;
        const float normConv = std::max(1e-4f, rawMaxConv);
        for (int i = 0; i < kGrid * kGrid; ++i) {
            const float cNorm = clampf(m_conv[static_cast<std::size_t>(i)] / normConv, -1.f, 1.f);
            m_conv[static_cast<std::size_t>(i)] = cNorm;
            const float vocabGap = clampf(1.f - maxVocab[static_cast<std::size_t>(i)], 0.f, 1.f);
            const float xi = std::max(0.f, cNorm) * vocabGap;
            m_xiField[static_cast<std::size_t>(i)] = xi;
            rawMaxXi = std::max(rawMaxXi, xi);
        }
        m_emaMaxXi = std::max(0.15f, rawMaxXi);
        for (int i = 0; i < kGrid * kGrid; ++i) {
            m_xiField[static_cast<std::size_t>(i)] = clampf(m_xiField[static_cast<std::size_t>(i)] / m_emaMaxXi, 0.f, 1.f);
        }
    } else {
        m_maxFtleRidge = double(rawMaxFtle);
        auto smoothEma = [](float &ema, float raw) {
            if (ema <= 1e-5f) ema = raw;
            else ema = 0.88f * ema + 0.12f * raw;
            return std::max(1e-4f, ema);
        };
        const float normConv = smoothEma(m_emaMaxConv, rawMaxConv);
        const float normFtle = smoothEma(m_emaMaxFtle, rawMaxFtle);
        smoothEma(m_emaMaxSpd, rawMaxSpd);

        const float oobBoost = 1.f + 0.75f * clampf(m_flow.activeOob, 0.f, 1.f);
        for (int i = 0; i < kGrid * kGrid; ++i) {
            const float cNorm = clampf(m_conv[static_cast<std::size_t>(i)] / normConv, -1.f, 1.f);
            m_conv[static_cast<std::size_t>(i)] = cNorm;
            m_ftle[static_cast<std::size_t>(i)] = clampf(m_ftle[static_cast<std::size_t>(i)] / normFtle, 0.f, 1.f);
            const float vocabGap = clampf(1.f - maxVocab[static_cast<std::size_t>(i)], 0.f, 1.f);
            const float xi = std::max(0.f, cNorm) * vocabGap * oobBoost;
            m_xiField[static_cast<std::size_t>(i)] = xi;
            rawMaxXi = std::max(rawMaxXi, xi);
        }
        const float normXi = smoothEma(m_emaMaxXi, std::max(0.15f, rawMaxXi));
        for (int i = 0; i < kGrid * kGrid; ++i) {
            m_xiField[static_cast<std::size_t>(i)] = clampf(m_xiField[static_cast<std::size_t>(i)] / normXi, 0.f, 1.f);
        }
    }
    const float normSpd = std::max(1e-4f, m_emaMaxSpd);

    const int centerIdx = (kGrid / 2) * kGrid + (kGrid / 2);
    m_centerConv = double(m_conv[static_cast<std::size_t>(centerIdx)]);
    m_peakHiddenXi = double(clampf(rawMaxXi, 0.f, 1.f));

    // 4. Re-integrate BOTH focal-hub 3D streamlines AND full-landscape ambient flow rivers!
    m_streamlines.clear();
    m_streamlines.reserve(76);
    const float dt = (0.068f * float(std::max(0.75, m_fieldZoom * 0.72))) / std::max(0.25f, normSpd);
    auto integrate3D = [&](float x0, float y0, float z0, bool forward, bool ambient, float phase) {
        Streamline sl;
        sl.forward = forward;
        sl.ambient = ambient;
        sl.phaseOffset = phase;
        sl.pts3.reserve(30);
        float x = x0, y = y0, z = z0;
        sl.pts3.push_back({x, y, z});
        const float dir = forward ? 1.f : -1.f;
        for (int step = 0; step < 28; ++step) {
            float vx1, vy1, vz1, vx2, vy2, vz2, mc;
            evalVelocity3D(x, y, z, vx1, vy1, vz1, mc);
            vx1 *= dir; vy1 *= dir; vz1 *= dir;
            if (vx1 * vx1 + vy1 * vy1 + vz1 * vz1 < 1e-7f) break;
            evalVelocity3D(x + 0.5f * dt * vx1, y + 0.5f * dt * vy1, z + 0.5f * dt * vz1, vx2, vy2, vz2, mc);
            vx2 *= dir; vy2 *= dir; vz2 *= dir;
            x += dt * vx2;
            y += dt * vy2;
            z += dt * vz2;
            if (std::abs(x) > effMax * 1.12f || std::abs(y) > effMax * 1.12f || std::abs(z) > effMax * 0.95f) break;
            sl.pts3.push_back({x, y, z});
        }
        if (sl.pts3.size() >= 4) {
            const auto &ep = sl.pts3.back();
            int bestN = -1;
            float bestD = 0.65f * float(std::max(1.0, m_fieldZoom * 0.7));
            for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
                const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
                if (nd.presence < 0.2f) continue;
                const float rCam = std::hypot(nd.px, nd.py);
                if (rCam < 0.08f) continue;
                const float d = std::sqrt((nd.px - ep[0]) * (nd.px - ep[0]) +
                                          (nd.py - ep[1]) * (nd.py - ep[1]) +
                                          (nd.pz - ep[2]) * (nd.pz - ep[2]));
                if (d < bestD) { bestD = d; bestN = ni; }
            }
            sl.targetNodeIdx = bestN;
        }
        return sl;
    };

    // Focal hub outgoing (emerald) & incoming (amber) streamlines
    const float rInner = 0.11f * float(std::max(0.8, m_fieldZoom * 0.65));
    for (int i = 0; i < 16; ++i) {
        const double ang = (2.0 * kPi * i) / 16.0;
        const float z0 = 0.14f * std::sin(float(ang * 2.0));
        m_streamlines.push_back(integrate3D(float(rInner * std::cos(ang)), float(rInner * std::sin(ang)), z0, true, false, float(i) / 16.f));
    }
    for (int i = 0; i < 12; ++i) {
        const double ang = (2.0 * kPi * i) / 12.0;
        const float z0 = -0.14f * std::sin(float(ang * 2.0));
        m_streamlines.push_back(integrate3D(float(rInner * 1.35f * std::cos(ang)), float(rInner * 1.35f * std::sin(ang)), z0, false, false, float(i) / 12.f));
    }
    // Global landscape 5x5 ambient flow rivers spanning the ENTIRE zoomed-out canvas!
    for (int gy = 0; gy < 5; ++gy) {
        for (int gx = 0; gx < 5; ++gx) {
            if (gx == 2 && gy == 2) continue;  // skip origin (already seeded by focal rings)
            const float fx = -0.82f + 0.41f * float(gx);
            const float fy = -0.82f + 0.41f * float(gy);
            const float sx0 = fx * effMax;
            const float sy0 = fy * effMax;
            const float sz0 = 0.18f * std::sin(float(gx * 1.7 + gy * 2.3));
            const float ph = std::fmod(float(gx * 0.19 + gy * 0.27), 1.f);
            m_streamlines.push_back(integrate3D(sx0, sy0, sz0, true, true, ph));
        }
    }

    rebuildHeatmapImage();
}

void AttractorPoincareItem::computeHubFluxesForCenter(int centerConceptId, bool writeToTargetFields) {
    if (!m_snap.valid || centerConceptId < 0 || centerConceptId >= m_snap.conceptCount) return;
    const int K = m_snap.kDim;
    const float *uBase = m_snap.uCanonical.data();
    std::vector<float> uC(uBase + static_cast<std::size_t>(centerConceptId) * K,
                          uBase + static_cast<std::size_t>(centerConceptId + 1) * K);
    normalizeVec(uC);

    std::vector<float> zNextC = uC;
    if (m_flow.hasLayerFlow && static_cast<int>(m_flow.layerFlowM.size()) == K * K) {
        zNextC.assign(static_cast<std::size_t>(K), 0.f);
        for (int j = 0; j < K; ++j) zNextC[static_cast<std::size_t>(j)] = m_flow.layerFlowB[static_cast<std::size_t>(j)];
        for (int i = 0; i < K; ++i) {
            const float zi = uC[static_cast<std::size_t>(i)];
            const float *mRow = m_flow.layerFlowM.data() + static_cast<std::size_t>(i) * K;
            for (int j = 0; j < K; ++j) zNextC[static_cast<std::size_t>(j)] += zi * mRow[j];
        }
        normalizeVec(zNextC);
    }

    std::vector<float> ctxOutDir(static_cast<std::size_t>(K), 0.f);
    std::vector<float> ctxInDir(static_cast<std::size_t>(K), 0.f);
    float ctxOutW = 0.f, ctxInW = 0.f;
    if (m_useLiveContext && !m_flow.transitions.empty()) {
        for (const auto &tr : m_flow.transitions) {
            if (static_cast<int>(tr.zFrom.size()) != K || static_cast<int>(tr.zTo.size()) != K) continue;
            const float wf = std::exp(-std::max(0.f, 2.f - 2.f * dotK(uC.data(), tr.zFrom.data(), K)) * 3.5f);
            const float wt = std::exp(-std::max(0.f, 2.f - 2.f * dotK(uC.data(), tr.zTo.data(), K)) * 3.5f);
            if (wf > 0.02f) {
                for (int k = 0; k < K; ++k) ctxOutDir[static_cast<std::size_t>(k)] += wf * tr.zTo[static_cast<std::size_t>(k)];
                ctxOutW += wf;
            }
            if (wt > 0.02f) {
                for (int k = 0; k < K; ++k) ctxInDir[static_cast<std::size_t>(k)] += wt * tr.zFrom[static_cast<std::size_t>(k)];
                ctxInW += wt;
            }
        }
        if (ctxOutW > 1e-4f) normalizeVec(ctxOutDir);
        if (ctxInW > 1e-4f) normalizeVec(ctxInDir);
    }

    std::vector<int> order;
    order.reserve(m_nodes.size());
    for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
        auto &nd = m_nodes[static_cast<std::size_t>(ni)];
        const bool isHub = (nd.conceptId == centerConceptId);
        if (writeToTargetFields) {
            nd.isTargetCenter = isHub;
            nd.targetOutFlux = nd.targetInFlux = nd.targetTotalFlux = 0.f;
            nd.isTargetWell = false;
        } else {
            nd.isCenter = isHub;
            nd.outFlux = nd.inFlux = nd.totalFlux = 0.f;
            nd.isWell = false;
        }
        if (isHub) continue;
        // Skip nodes that don't belong to this hub's neighborhood so zero spurious edges attach
        if (writeToTargetFields && nd.endPresence <= 0.01f) continue;
        if (!writeToTargetFields && nd.startPresence <= 0.01f) continue;

        const float *ui = uBase + static_cast<std::size_t>(nd.conceptId) * K;
        const float simC = clampf(dotK(uC.data(), ui, K), -1.f, 1.f);
        float outF = 0.f, inF = 0.f;
        if (m_flow.hasLayerFlow) {
            outF += 3.6f * std::max(0.f, dotK(zNextC.data(), ui, K) - simC);
            std::vector<float> zni(static_cast<std::size_t>(K));
            for (int j = 0; j < K; ++j) zni[static_cast<std::size_t>(j)] = m_flow.layerFlowB[static_cast<std::size_t>(j)];
            for (int r = 0; r < K; ++r) {
                const float ur = ui[r];
                const float *mRow = m_flow.layerFlowM.data() + static_cast<std::size_t>(r) * K;
                for (int j = 0; j < K; ++j) zni[static_cast<std::size_t>(j)] += ur * mRow[j];
            }
            normalizeVec(zni);
            inF += 3.2f * std::max(0.f, dotK(zni.data(), uC.data(), K) - simC);
        } else {
            // Fallback when pack has single tap (no cross-layer map): similarity-driven coupling
            outF = std::max(0.f, simC - 0.10f);
            inF = std::max(0.f, simC - 0.15f);
        }
        if (ctxOutW > 1e-4f) outF += 1.8f * std::max(0.f, dotK(ctxOutDir.data(), ui, K) - 0.15f);
        if (ctxInW > 1e-4f) inF += 1.8f * std::max(0.f, dotK(ctxInDir.data(), ui, K) - 0.15f);

        // Add streamline contribution when computing primary hub
        if (!writeToTargetFields) {
            for (const auto &sl : m_streamlines) {
                if (sl.targetNodeIdx != ni || sl.pts3.size() < 4) continue;
                const float fUnit = 0.45f;
                if (sl.forward) outF += fUnit;
                else inF += fUnit;
            }
        }

        if (writeToTargetFields) {
            nd.targetOutFlux = outF;
            nd.targetInFlux = inF;
            nd.targetTotalFlux = outF + inF;
        } else {
            nd.outFlux = outF;
            nd.inFlux = inF;
            nd.totalFlux = outF + inF;
        }
        order.push_back(ni);
    }

    // Mark top 14 spatially separated attractor basin wells (spanning both local & macro zoomed canvas!)
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto &na = m_nodes[static_cast<std::size_t>(a)];
        const auto &nb = m_nodes[static_cast<std::size_t>(b)];
        const float sa = (writeToTargetFields ? na.targetTotalFlux : na.totalFlux) + (na.isMacroLandmark ? 0.35f : 0.f);
        const float sb = (writeToTargetFields ? nb.targetTotalFlux : nb.totalFlux) + (nb.isMacroLandmark ? 0.35f : 0.f);
        return sa > sb;
    });
    const float minWellSep = 0.26f * float(std::max(0.85, m_fieldZoom * 0.72));
    int marked = 0;
    for (int idx : order) {
        if (marked >= 14) break;
        const auto &cand = m_nodes[static_cast<std::size_t>(idx)];
        bool crowded = false;
        for (int j = 0; j < static_cast<int>(m_nodes.size()); ++j) {
            const bool jWell = writeToTargetFields ? m_nodes[static_cast<std::size_t>(j)].isTargetWell
                                                   : m_nodes[static_cast<std::size_t>(j)].isWell;
            if (!jWell) continue;
            if (std::hypot(m_nodes[static_cast<std::size_t>(j)].px - cand.px,
                           m_nodes[static_cast<std::size_t>(j)].py - cand.py) < minWellSep) {
                crowded = true;
                break;
            }
        }
        if (crowded) continue;
        if (writeToTargetFields) m_nodes[static_cast<std::size_t>(idx)].isTargetWell = true;
        else m_nodes[static_cast<std::size_t>(idx)].isWell = true;
        ++marked;
    }
}

void AttractorPoincareItem::recomputeCoupledField(bool preserveFrame, int blendTargetId) {
    m_nodes.clear();
    m_crossEdges.clear();
    m_streamlines.clear();
    m_xiWells.clear();
    m_liveComet3D.clear();
    m_liveCometDisk.clear();
    m_outgoingLinks.clear();
    m_incomingLinks.clear();
    m_attractorWells.clear();
    m_hoverNodeIdx = -1;
    m_hoverXiIdx = -1;

    if (!m_snap.valid || m_focalId < 0 || m_focalId >= m_snap.conceptCount) return;

    const int C = m_snap.conceptCount;
    const int K = m_snap.kDim;
    const float *uBase = m_snap.uCanonical.data();
    const auto &focalMeta = m_snap.concepts[static_cast<std::size_t>(m_focalId)];
    m_focalName = focalMeta.name;
    m_focalDomain = focalMeta.domainName;
    m_focalColor = focalMeta.domainColor.isValid() ? focalMeta.domainColor : m_accent;

    // When starting a redirect swim mid-flight, keep current camera point m_u0!
    if (!preserveFrame || !m_hasFrame || static_cast<int>(m_u0.size()) != K) {
        m_u0.assign(uBase + static_cast<std::size_t>(m_focalId) * K,
                    uBase + static_cast<std::size_t>(m_focalId + 1) * K);
        normalizeVec(m_u0);
    } else if (blendTargetId < 0) {
        std::vector<float> uNew(uBase + static_cast<std::size_t>(m_focalId) * K,
                                uBase + static_cast<std::size_t>(m_focalId + 1) * K);
        normalizeVec(uNew);
        parallelTransportFrame(m_u0, uNew);
        m_u0 = uNew;
    }

    if (m_flow.hasLayerFlow) {
        m_layerFlowLabel = QStringLiteral("%1 → %2").arg(m_flow.tapLabel, m_flow.nextTapLabel);
    } else if (!m_flow.tapLabel.isEmpty()) {
        m_layerFlowLabel = m_flow.tapLabel;
    } else {
        m_layerFlowLabel = QStringLiteral("Manifold");
    }

    // Helper: gather top ~100 neighborhood concepts around a given center concept
    auto gatherNeighborhood = [&](int centerId) -> std::vector<int> {
        std::vector<float> uC(uBase + static_cast<std::size_t>(centerId) * K,
                              uBase + static_cast<std::size_t>(centerId + 1) * K);
        normalizeVec(uC);
        std::vector<float> zNextC = uC;
        if (m_flow.hasLayerFlow && static_cast<int>(m_flow.layerFlowM.size()) == K * K) {
            zNextC.assign(static_cast<std::size_t>(K), 0.f);
            for (int j = 0; j < K; ++j) zNextC[static_cast<std::size_t>(j)] = m_flow.layerFlowB[static_cast<std::size_t>(j)];
            for (int i = 0; i < K; ++i) {
                const float zi = uC[static_cast<std::size_t>(i)];
                const float *mRow = m_flow.layerFlowM.data() + static_cast<std::size_t>(i) * K;
                for (int j = 0; j < K; ++j) zNextC[static_cast<std::size_t>(j)] += zi * mRow[j];
            }
            normalizeVec(zNextC);
        }
        std::vector<std::pair<float, int>> bySim, byOut;
        bySim.reserve(static_cast<std::size_t>(C));
        byOut.reserve(static_cast<std::size_t>(C));
        for (int i = 0; i < C; ++i) {
            if (i == centerId) continue;
            const float *ui = uBase + static_cast<std::size_t>(i) * K;
            const float s0 = dotK(uC.data(), ui, K);
            bySim.emplace_back(s0, i);
            byOut.emplace_back(dotK(zNextC.data(), ui, K) - 0.65f * s0, i);
        }
        const int nSim = std::min<int>(78, static_cast<int>(bySim.size()));
        std::partial_sort(bySim.begin(), bySim.begin() + nSim, bySim.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        const int nOut = std::min<int>(28, static_cast<int>(byOut.size()));
        std::partial_sort(byOut.begin(), byOut.begin() + nOut, byOut.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        std::unordered_set<int> seen;
        std::vector<int> ids;
        ids.reserve(112);
        seen.insert(centerId);
        ids.push_back(centerId);
        for (int i = 0; i < nSim; ++i) {
            if (seen.insert(bySim[static_cast<std::size_t>(i)].second).second)
                ids.push_back(bySim[static_cast<std::size_t>(i)].second);
        }
        for (int i = 0; i < nOut; ++i) {
            if (seen.insert(byOut[static_cast<std::size_t>(i)].second).second)
                ids.push_back(byOut[static_cast<std::size_t>(i)].second);
        }
        return ids;
    };

    const std::vector<int> idsA = gatherNeighborhood(m_focalId);
    std::unordered_set<int> setA(idsA.begin(), idsA.end());
    std::unordered_set<int> setB;
    std::vector<int> unionIds = idsA;

    const bool hasTarget = (blendTargetId >= 0 && blendTargetId < C && blendTargetId != m_focalId);
    if (hasTarget) {
        const std::vector<int> idsB = gatherNeighborhood(blendTargetId);
        setB.insert(idsB.begin(), idsB.end());
        setB.insert(blendTargetId);
        // Always keep focalId & blendTargetId visible throughout the flight!
        setA.insert(blendTargetId);
        setB.insert(m_focalId);
        std::unordered_set<int> seenUnion(unionIds.begin(), unionIds.end());
        for (int cid : idsB) {
            if (seenUnion.insert(cid).second) unionIds.push_back(cid);
        }
        if (seenUnion.insert(blendTargetId).second) unionIds.push_back(blendTargetId);
    }

    // Initialize 3D frame (e1, e2, e3) + pack-constant planeScale & diskDistScale ONCE per pack!
    if (!preserveFrame || !m_hasFrame || static_cast<int>(m_e1.size()) != K) {
        std::vector<std::vector<float>> tangents;
        tangents.reserve(idsA.size());
        for (int cid : idsA) {
            if (cid == m_focalId) continue;
            const float *ui = uBase + static_cast<std::size_t>(cid) * K;
            const float s = dotK(m_u0.data(), ui, K);
            std::vector<float> r(static_cast<std::size_t>(K));
            for (int k = 0; k < K; ++k) r[static_cast<std::size_t>(k)] = ui[k] - s * m_u0[static_cast<std::size_t>(k)];
            tangents.push_back(std::move(r));
        }

        auto orthAgainst = [&](std::vector<float> &v, const std::vector<float> &ref) {
            const float d = dotK(v.data(), ref.data(), K);
            for (int k = 0; k < K; ++k) v[static_cast<std::size_t>(k)] -= d * ref[static_cast<std::size_t>(k)];
        };

        auto powerIter = [&](const std::vector<float> *d1, const std::vector<float> *d2, float seed) {
            std::vector<float> v(static_cast<std::size_t>(K), 0.f);
            for (int k = 0; k < K; ++k) v[static_cast<std::size_t>(k)] = std::sin(float((k + 1) * seed));
            orthAgainst(v, m_u0);
            if (d1) orthAgainst(v, *d1);
            if (d2) orthAgainst(v, *d2);
            normalizeVec(v);
            for (int iter = 0; iter < 10; ++iter) {
                std::vector<float> acc(static_cast<std::size_t>(K), 0.f);
                for (const auto &r : tangents) {
                    const float proj = dotK(r.data(), v.data(), K);
                    for (int k = 0; k < K; ++k) acc[static_cast<std::size_t>(k)] += proj * r[static_cast<std::size_t>(k)];
                }
                orthAgainst(acc, m_u0);
                if (d1) orthAgainst(acc, *d1);
                if (d2) orthAgainst(acc, *d2);
                double sq = 0.0;
                for (float x : acc) sq += double(x) * double(x);
                if (sq < 1e-10) break;
                normalizeVec(acc);
                v = std::move(acc);
            }
            return v;
        };

        std::vector<float> zNext0 = m_u0;
        if (m_flow.hasLayerFlow && static_cast<int>(m_flow.layerFlowM.size()) == K * K) {
            zNext0.assign(static_cast<std::size_t>(K), 0.f);
            for (int j = 0; j < K; ++j) zNext0[static_cast<std::size_t>(j)] = m_flow.layerFlowB[static_cast<std::size_t>(j)];
            for (int i = 0; i < K; ++i) {
                const float zi = m_u0[static_cast<std::size_t>(i)];
                const float *mRow = m_flow.layerFlowM.data() + static_cast<std::size_t>(i) * K;
                for (int j = 0; j < K; ++j) zNext0[static_cast<std::size_t>(j)] += zi * mRow[j];
            }
            normalizeVec(zNext0);
        }
        m_e1.assign(static_cast<std::size_t>(K), 0.f);
        for (int k = 0; k < K; ++k) m_e1[static_cast<std::size_t>(k)] = zNext0[static_cast<std::size_t>(k)] - m_u0[static_cast<std::size_t>(k)];
        orthAgainst(m_e1, m_u0);
        double e1Sq = 0.0;
        for (float x : m_e1) e1Sq += double(x) * double(x);
        if (e1Sq > 1e-4) normalizeVec(m_e1);
        else m_e1 = powerIter(nullptr, nullptr, 1.6180339f);

        m_e2 = powerIter(&m_e1, nullptr, 2.7182818f);
        m_e3 = powerIter(&m_e1, &m_e2, 3.1415926f);

        // Calibrate fixed pack-level m_planeScale and m_diskDistScale ONCE so nothing ever rescales/jolts!
        float maxCoord = 0.25f;
        std::vector<double> dGeos;
        dGeos.reserve(idsA.size());
        for (int cid : idsA) {
            if (cid == m_focalId) continue;
            const float *ui = uBase + static_cast<std::size_t>(cid) * K;
            const float px = dotK(ui, m_e1.data(), K);
            const float py = dotK(ui, m_e2.data(), K);
            maxCoord = std::max(maxCoord, std::hypot(px, py));
            const float c = clampf(dotK(m_u0.data(), ui, K), -1.f, 1.f);
            dGeos.push_back(std::sqrt(std::max(0.0, 2.0 * (1.0 - double(c)))));
        }
        m_planeScale = clampf(maxCoord * 1.08f, 0.35f, 1.10f);
        if (!dGeos.empty()) {
            std::sort(dGeos.begin(), dGeos.end());
            const double dMed = dGeos[dGeos.size() / 2];
            m_diskDistScale = clampd(0.92 / std::max(0.25, dMed), 0.55, 2.40);
        } else {
            m_diskDistScale = 1.0;
        }
        m_hasFrame = true;
    }

    // Build union LocalNode list with exact C1 startPresence / endPresence
    std::unordered_set<int> unionSet(unionIds.begin(), unionIds.end());
    m_nodes.resize(unionIds.size());
    for (std::size_t i = 0; i < unionIds.size(); ++i) {
        const int cid = unionIds[i];
        const auto &cm = m_snap.concepts[static_cast<std::size_t>(cid)];
        auto &nd = m_nodes[i];
        nd.conceptId = cid;
        nd.name = cm.name;
        nd.fullName = cm.fullName;
        nd.domain = cm.domainName;
        nd.color = cm.domainColor.isValid() ? cm.domainColor : m_accent;
        if (hasTarget) {
            nd.startPresence = setA.count(cid) ? 1.f : 0.f;
            nd.endPresence = setB.count(cid) ? 1.f : 0.f;
            nd.presence = nd.startPresence;
        } else {
            nd.startPresence = nd.endPresence = nd.presence = 1.f;
        }
    }

    // Add stratified outer macro-attractor landmarks (12 angular wedges x 3 radial rings across the full
    // concept manifold) so zooming out reveals real competing basins, saddles & rivers across the whole space!
    {
        constexpr int kWedges = 12;
        constexpr int kRings = 3;
        std::array<int, kWedges * kRings> bestCid;
        std::array<float, kWedges * kRings> bestScore;
        bestCid.fill(-1);
        bestScore.fill(-1e9f);

        const float invScale = 0.94f / std::max(0.22f, m_planeScale);
        const int stride = std::max(1, C / 2600);
        for (int cid = 0; cid < C; cid += stride) {
            if (unionSet.count(cid)) continue;
            const float *ui = uBase + static_cast<std::size_t>(cid) * K;
            const float px = dotK(ui, m_e1.data(), K) * invScale;
            const float py = dotK(ui, m_e2.data(), K) * invScale;
            const float r = std::hypot(px, py);
            if (r < 0.62f || r > 4.2f) continue;
            const int ring = (r < 1.25f) ? 0 : ((r < 2.25f) ? 1 : 2);
            double ang = std::atan2(double(py), double(px));
            if (ang < 0.0) ang += 2.0 * kPi;
            const int wedge = std::clamp(int(ang / (2.0 * kPi) * kWedges), 0, kWedges - 1);
            const int bin = ring * kWedges + wedge;
            // Prefer concepts lying cleanly near the tangent plane (high 2D projection, modest |pz|)
            const float c0 = dotK(m_u0.data(), ui, K);
            const float sc = r * 0.45f + c0 * 1.15f;
            if (sc > bestScore[static_cast<std::size_t>(bin)]) {
                bestScore[static_cast<std::size_t>(bin)] = sc;
                bestCid[static_cast<std::size_t>(bin)] = cid;
            }
        }
        for (int cid : bestCid) {
            if (cid < 0 || !unionSet.insert(cid).second) continue;
            const auto &cm = m_snap.concepts[static_cast<std::size_t>(cid)];
            LocalNode nd;
            nd.conceptId = cid;
            nd.name = cm.name;
            nd.fullName = cm.fullName;
            nd.domain = cm.domainName;
            nd.color = cm.domainColor.isValid() ? cm.domainColor : m_accent;
            nd.isMacroLandmark = true;
            nd.startPresence = nd.endPresence = nd.presence = 1.f;
            m_nodes.push_back(std::move(nd));
        }
    }

    // Project geometry, build FastFlow3D, heatmap & streamlines
    updateFrameGeometryOnly();

    // Compute primary Hub A fluxes (and Target Hub B fluxes if preparing a dual-hub swim!)
    computeHubFluxesForCenter(m_focalId, false);
    if (hasTarget) {
        computeHubFluxesForCenter(blendTargetId, true);
    }

    // Name axes
    int posE1 = -1, negE1 = -1, posE2 = -1, negE2 = -1;
    float bestPE1 = -9.f, bestNE1 = 9.f, bestPE2 = -9.f, bestNE2 = 9.f;
    for (int i = 1; i < static_cast<int>(m_nodes.size()); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(i)];
        if (nd.presence < 0.5f) continue;
        if (nd.px > bestPE1) { bestPE1 = nd.px; posE1 = i; }
        if (nd.px < bestNE1) { bestNE1 = nd.px; negE1 = i; }
        if (nd.py > bestPE2) { bestPE2 = nd.py; posE2 = i; }
        if (nd.py < bestNE2) { bestNE2 = nd.py; negE2 = i; }
    }
    m_axis1Label = (negE1 >= 0 && posE1 >= 0)
                       ? QStringLiteral("v1: %1 ↔ %2").arg(truncLabel(m_nodes[static_cast<std::size_t>(negE1)].name, 14),
                                                           truncLabel(m_nodes[static_cast<std::size_t>(posE1)].name, 14))
                       : QStringLiteral("v1: Primary Flow Axis");
    m_axis2Label = (negE2 >= 0 && posE2 >= 0)
                       ? QStringLiteral("v2: %1 ↔ %2").arg(truncLabel(m_nodes[static_cast<std::size_t>(negE2)].name, 14),
                                                           truncLabel(m_nodes[static_cast<std::size_t>(posE2)].name, 14))
                       : QStringLiteral("v2: Orthogonal Tangent Axis");

    // Detect Hidden-xi wells cleanly when stationary (faded gently out during swims)
    if (!hasTarget) {
        const float effMax = kPlaneMax * float(m_fieldZoom);
        const float cellStep = (2.f * effMax) / float(kGrid - 1);
        for (int gy = 2; gy < kGrid - 2; ++gy) {
            for (int gx = 2; gx < kGrid - 2; ++gx) {
                const int idx = gy * kGrid + gx;
                const float v = m_xiField[static_cast<std::size_t>(idx)];
                if (v < 0.65f || m_conv[static_cast<std::size_t>(idx)] < 0.22f) continue;
                bool isPeak = true;
                for (int dy = -2; dy <= 2 && isPeak; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        if (m_xiField[static_cast<std::size_t>((gy + dy) * kGrid + (gx + dx))] > v) {
                            isPeak = false;
                            break;
                        }
                    }
                }
                if (!isPeak) continue;
                const float px = -effMax + float(gx) * cellStep;
                const float py = -effMax + float(gy) * cellStep;
                if (std::hypot(px, py) < 0.20f * float(m_fieldZoom)) continue;
                bool tooClose = false;
                for (const auto &w : m_xiWells) {
                    if (std::hypot(w.px - px, w.py - py) < 0.44f * float(m_fieldZoom)) { tooClose = true; break; }
                }
                if (tooClose) continue;
                HiddenXiWell xw;
                xw.px = px;
                xw.py = py;
                xw.pz = clampf(0.26f * m_vz[static_cast<std::size_t>(idx)], -0.35f, 0.35f);
                const double ang = std::atan2(double(py), double(px));
                const double rHyp = clampd(std::tanh(0.95 * double(std::hypot(px, py))), 0.28, 0.84);
                xw.diskW = std::polar(rHyp, ang);
                xw.xiScore = v;
                xw.stability = m_conv[static_cast<std::size_t>(idx)];
                xw.vocabGap = clampf(v / std::max(0.25f, xw.stability), 0.1f, 1.f);
                m_xiWells.push_back(xw);
            }
        }
        std::sort(m_xiWells.begin(), m_xiWells.end(),
                  [](const HiddenXiWell &a, const HiddenXiWell &b) { return a.xiScore > b.xiScore; });
        if (m_xiWells.size() > 2) m_xiWells.resize(2);
        for (std::size_t wi = 0; wi < m_xiWells.size(); ++wi) {
            int b1 = -1, b2 = -1;
            float d1 = 1e9f, d2 = 1e9f;
            for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
                const float d = std::hypot(m_nodes[static_cast<std::size_t>(ni)].px - m_xiWells[wi].px,
                                           m_nodes[static_cast<std::size_t>(ni)].py - m_xiWells[wi].py);
                if (d < d1) { d2 = d1; b2 = b1; d1 = d; b1 = ni; }
                else if (d < d2) { d2 = d; b2 = ni; }
            }
            m_xiWells[wi].label = (b1 >= 0 && b2 >= 0)
                                      ? QStringLiteral("ξ%1: %2 ∩ %3")
                                            .arg(wi + 1)
                                            .arg(truncLabel(m_nodes[static_cast<std::size_t>(b1)].name, 11),
                                                 truncLabel(m_nodes[static_cast<std::size_t>(b2)].name, 11))
                                      : QStringLiteral("ξ%1: Hidden Basin").arg(wi + 1);
        }
    }

    // Cross-concept orthogonal hyperbolic geodesics & inspector totals
    double sumOut = 0.0, sumIn = 0.0;
    float maxNodeFlux = 1e-4f;
    std::vector<int> order;
    for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
        const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
        sumOut += double(nd.outFlux);
        sumIn += double(nd.inFlux);
        maxNodeFlux = std::max(maxNodeFlux, std::max(nd.totalFlux, nd.targetTotalFlux));
        order.push_back(ni);
    }
    m_totalOutFlux = sumOut;
    m_totalInFlux = sumIn;

    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::max(m_nodes[static_cast<std::size_t>(a)].totalFlux, m_nodes[static_cast<std::size_t>(a)].targetTotalFlux) >
               std::max(m_nodes[static_cast<std::size_t>(b)].totalFlux, m_nodes[static_cast<std::size_t>(b)].targetTotalFlux);
    });
    const int nWeb = std::min<int>(48, static_cast<int>(order.size()));
    for (int a = 0; a < nWeb; ++a) {
        const int ia = order[static_cast<std::size_t>(a)];
        const float *ua = uBase + static_cast<std::size_t>(m_nodes[static_cast<std::size_t>(ia)].conceptId) * K;
        int bestB = -1;
        float bestS = 0.24f;
        for (int b = a + 1; b < nWeb; ++b) {
            const int ib = order[static_cast<std::size_t>(b)];
            const float *ub = uBase + static_cast<std::size_t>(m_nodes[static_cast<std::size_t>(ib)].conceptId) * K;
            const float sDot = dotK(ua, ub, K);
            if (sDot > bestS) { bestS = sDot; bestB = ib; }
        }
        if (bestB >= 0) {
            const float w = clampf(
                (m_nodes[static_cast<std::size_t>(ia)].totalFlux +
                 m_nodes[static_cast<std::size_t>(bestB)].totalFlux) / (2.f * maxNodeFlux),
                0.1f, 1.f);
            m_crossEdges.push_back(CrossGeodesic{ia, bestB, w, bestS});
        }
    }

    // Live thought comet
    if (m_useLiveContext && !m_flow.transitions.empty()) {
        const float invMax = 0.94f / std::max(0.22f, m_planeScale);
        const int startT = std::max(0, static_cast<int>(m_flow.transitions.size()) - 28);
        for (int t = startT; t < static_cast<int>(m_flow.transitions.size()); ++t) {
            const auto &zv = m_flow.transitions[static_cast<std::size_t>(t)].zTo;
            if (static_cast<int>(zv.size()) != K) continue;
            const float s0 = clampf(dotK(m_u0.data(), zv.data(), K), -1.f, 1.f);
            const float x = clampf(dotK(zv.data(), m_e1.data(), K) * invMax, -1.15f, 1.15f);
            const float y = clampf(dotK(zv.data(), m_e2.data(), K) * invMax, -1.15f, 1.15f);
            const float z = clampf(dotK(zv.data(), m_e3.data(), K) * invMax, -0.85f, 0.85f);
            m_liveComet3D.push_back({x, y, z});
            m_liveCometDisk.push_back(projectToDiskLive(x, y, s0));
        }
    }

    // Inspector lists
    std::vector<int> outOrd = order;
    std::sort(outOrd.begin(), outOrd.end(), [&](int a, int b) {
        return m_nodes[static_cast<std::size_t>(a)].outFlux > m_nodes[static_cast<std::size_t>(b)].outFlux;
    });
    for (int i = 0; i < std::min<int>(10, static_cast<int>(outOrd.size())); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(outOrd[static_cast<std::size_t>(i)])];
        if (nd.outFlux <= 1e-4f) continue;
        QVariantMap m;
        m[QStringLiteral("id")] = nd.conceptId;
        m[QStringLiteral("name")] = nd.name;
        m[QStringLiteral("domain")] = nd.domain;
        m[QStringLiteral("color")] = nd.color.name();
        m[QStringLiteral("flux")] = double(nd.outFlux);
        m[QStringLiteral("share")] = (sumOut > 1e-6) ? (double(nd.outFlux) / sumOut) : 0.0;
        m[QStringLiteral("cos")] = double(nd.cosSim);
        m_outgoingLinks.push_back(m);
    }

    std::vector<int> inOrd = order;
    std::sort(inOrd.begin(), inOrd.end(), [&](int a, int b) {
        return m_nodes[static_cast<std::size_t>(a)].inFlux > m_nodes[static_cast<std::size_t>(b)].inFlux;
    });
    for (int i = 0; i < std::min<int>(10, static_cast<int>(inOrd.size())); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(inOrd[static_cast<std::size_t>(i)])];
        if (nd.inFlux <= 1e-4f) continue;
        QVariantMap m;
        m[QStringLiteral("id")] = nd.conceptId;
        m[QStringLiteral("name")] = nd.name;
        m[QStringLiteral("domain")] = nd.domain;
        m[QStringLiteral("color")] = nd.color.name();
        m[QStringLiteral("flux")] = double(nd.inFlux);
        m[QStringLiteral("share")] = (sumIn > 1e-6) ? (double(nd.inFlux) / sumIn) : 0.0;
        m[QStringLiteral("cos")] = double(nd.cosSim);
        m_incomingLinks.push_back(m);
    }

    m_statusText = QStringLiteral("%1 · %2 concepts · %3 · %4%5")
                       .arg(m_focalName)
                       .arg(m_nodes.size())
                       .arg(m_layerFlowLabel)
                       .arg(m_useLiveContext && !m_flow.transitions.empty()
                                ? QStringLiteral("Live Ctx (%1 steps)").arg(m_flow.transitions.size())
                                : QStringLiteral("Weight-Only Flow"))
                       .arg(m_view3D ? QStringLiteral(" · Drag to orbit 3D") : QStringLiteral(" · 2D Flat"));

    emit dataChanged();
}

void AttractorPoincareItem::abortGpuProbe() {
    m_gpuProbeDebounce.stop();
    if (m_flowReply) {
        QNetworkReply *r = m_flowReply;
        m_flowReply = nullptr;
        r->disconnect(this);
        r->abort();
        r->deleteLater();
        emit gpuFlowChanged();
    }
}

void AttractorPoincareItem::scheduleAutoGpuProbe() {
    if (!m_built || !isVisible() || !m_modelLoaded || m_swimAnimating || m_autoSwim) return;
    if (!qobject_cast<AutobraneFlightItem *>(m_source.data())) return;
    if (m_apiBaseUrl.isEmpty()) return;
    m_gpuProbeDebounce.start();
}

void AttractorPoincareItem::runRealGpuFlowProbe() {
    if (!m_built || !m_source || m_apiBaseUrl.isEmpty()) return;
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab || !m_snap.valid || m_focalId < 0 || m_focalId >= m_snap.conceptCount) return;

    const int K = m_snap.kDim;
    if (K <= 0 || !m_hasFrame || static_cast<int>(m_u0.size()) != K ||
        static_cast<int>(m_e1.size()) != K || static_cast<int>(m_e2.size()) != K ||
        static_cast<int>(m_e3.size()) != K) {
        return;
    }

    abortGpuProbe();

    // 1. Lift focal origin (exact SAE W_dec[focalId] when available, else tap pinv lift)
    //    and centered tangent directions e1, e2, e3 = unit(lift(u0 + d*e) - lift(u0 - d*e))
    //    so affine bias cancels identically and (origin_h, e1_h, e2_h, e3_h) lie in exact R^H!
    std::vector<float> originH = ab->exactSaeDecoderVec(m_focalId);
    const bool needOriginLift = originH.empty();
    const int nLift = needOriginLift ? 7 : 6;
    std::vector<float> zBatch(static_cast<std::size_t>(nLift) * static_cast<std::size_t>(K));

    auto writePerturbed = [&](int row, const std::vector<float> &e, float sign) {
        std::vector<float> v(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) {
            v[static_cast<std::size_t>(k)] = m_u0[static_cast<std::size_t>(k)] +
                                             sign * 0.35f * e[static_cast<std::size_t>(k)];
        }
        normalizeVec(v);
        std::memcpy(zBatch.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(K),
                    v.data(), static_cast<std::size_t>(K) * sizeof(float));
    };
    writePerturbed(0, m_e1, +1.f);
    writePerturbed(1, m_e1, -1.f);
    writePerturbed(2, m_e2, +1.f);
    writePerturbed(3, m_e2, -1.f);
    writePerturbed(4, m_e3, +1.f);
    writePerturbed(5, m_e3, -1.f);
    if (needOriginLift) {
        std::memcpy(zBatch.data() + static_cast<std::size_t>(6) * static_cast<std::size_t>(K),
                    m_u0.data(), static_cast<std::size_t>(K) * sizeof(float));
    }

    int H = 0;
    const std::vector<float> lifted = ab->liftKBatchToResiduals(zBatch, nLift, -1, &H);
    if (H <= 0 || static_cast<int>(lifted.size()) != nLift * H) {
        m_gpuFlowSummary = QStringLiteral("GPU probe unavailable (pack has no residual lift)");
        emit gpuFlowChanged();
        return;
    }
    if (needOriginLift || static_cast<int>(originH.size()) != H) {
        originH.assign(lifted.data() + static_cast<std::size_t>(6) * static_cast<std::size_t>(H),
                       lifted.data() + static_cast<std::size_t>(7) * static_cast<std::size_t>(H));
    }
    normalizeVec(originH);

    auto diffDir = [&](int rPlus, int rMinus) {
        std::vector<float> d(static_cast<std::size_t>(H));
        const float *hp = lifted.data() + static_cast<std::size_t>(rPlus) * static_cast<std::size_t>(H);
        const float *hm = lifted.data() + static_cast<std::size_t>(rMinus) * static_cast<std::size_t>(H);
        for (int i = 0; i < H; ++i) d[static_cast<std::size_t>(i)] = hp[i] - hm[i];
        normalizeVec(d);
        return d;
    };
    std::vector<float> e1H = diffDir(0, 1);
    std::vector<float> e2H = diffDir(2, 3);
    std::vector<float> e3H = diffDir(4, 5);

    auto toB64 = [](const std::vector<float> &v) {
        return QString::fromLatin1(
            QByteArray::fromRawData(reinterpret_cast<const char *>(v.data()),
                                    static_cast<int>(v.size() * sizeof(float)))
                .toBase64());
    };

    const bool hasCtx = (m_useLiveContext && !m_flow.liveContextText.isEmpty());
    const float reqSpan = clampf(1.05f * float(m_fieldZoom), 0.70f, 3.20f);
    const float reqEffMax = kPlaneMax * float(m_fieldZoom);
    const int reqFocalId = m_focalId;
    const int captureTapIdx = std::max(0, m_flow.numTaps - 1);

    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload[QStringLiteral("model")] = m_modelKey;
    payload[QStringLiteral("grid_size")] = 7;
    payload[QStringLiteral("span")] = double(reqSpan);
    payload[QStringLiteral("center_blend")] = hasCtx ? 0.35 : 0.75;
    if (hasCtx) payload[QStringLiteral("prompt")] = m_flow.liveContextText;
    if (m_flow.patchModelLayer >= 0) payload[QStringLiteral("patch_layer")] = m_flow.patchModelLayer;
    if (m_flow.captureModelLayer >= 0) payload[QStringLiteral("capture_layer")] = m_flow.captureModelLayer;
    payload[QStringLiteral("wait")] = false;
    payload[QStringLiteral("origin_h_b64")] = toB64(originH);
    payload[QStringLiteral("e1_h_b64")] = toB64(e1H);
    payload[QStringLiteral("e2_h_b64")] = toB64(e2H);
    payload[QStringLiteral("e3_h_b64")] = toB64(e3H);

    QNetworkRequest req(QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/flow_field")));
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(15000);

    m_gpuFlowSummary = QStringLiteral("PROBING REAL GPU FLOW…");
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_flowReply = reply;
    emit gpuFlowChanged();
    update();

    connect(reply, &QNetworkReply::finished, this, [this, reply, reqFocalId, reqEffMax, hasCtx, captureTapIdx]() {
        if (m_flowReply != reply) {
            reply->deleteLater();
            return;
        }
        m_flowReply = nullptr;
        const QByteArray raw = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        if (netErr != QNetworkReply::NoError) {
            m_gpuFlowSummary = QStringLiteral("GPU probe error: %1").arg(errStr);
            emit gpuFlowChanged();
            update();
            return;
        }

        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (!obj.value(QStringLiteral("ok")).toBool()) {
            const bool busy = obj.value(QStringLiteral("busy")).toBool();
            const bool unloaded = obj.value(QStringLiteral("unloaded")).toBool();
            if (busy) m_gpuFlowSummary = QStringLiteral("GPU busy generating — click Probe GPU");
            else if (unloaded) m_gpuFlowSummary = QStringLiteral("Model unloaded — load model to probe GPU");
            else m_gpuFlowSummary = QStringLiteral("GPU probe: %1").arg(obj.value(QStringLiteral("error")).toString());
            emit gpuFlowChanged();
            update();
            return;
        }

        // Discard cleanly if user already swam away to another concept
        if (!m_built || reqFocalId != m_focalId || m_swimAnimating) {
            emit gpuFlowChanged();
            return;
        }

        const int G = obj.value(QStringLiteral("grid_size")).toInt();
        const int Hdim = obj.value(QStringLiteral("hidden_dim")).toInt();
        const int totalPts = G * G;
        const QJsonArray aPhi1 = obj.value(QStringLiteral("phi1")).toArray();
        const QJsonArray aPhi2 = obj.value(QStringLiteral("phi2")).toArray();
        const QJsonArray aPhi3 = obj.value(QStringLiteral("phi3")).toArray();
        if (G < 3 || Hdim <= 0 || aPhi1.size() != totalPts || aPhi2.size() != totalPts || aPhi3.size() != totalPts) {
            m_gpuFlowSummary = QStringLiteral("GPU probe returned malformed grid");
            emit gpuFlowChanged();
            update();
            return;
        }

        // Decode BF16 output residuals [G * G * H] -> FP32 for exact full-H FTLE + exact concept attribution
        const QByteArray bfBytes = QByteArray::fromBase64(obj.value(QStringLiteral("out_bf16_b64")).toString().toLatin1());
        const bool hasOutH = (bfBytes.size() == totalPts * Hdim * int(sizeof(std::uint16_t)));
        std::vector<float> hout;
        if (hasOutH) {
            hout.resize(static_cast<std::size_t>(totalPts) * static_cast<std::size_t>(Hdim));
            const auto *src16 = reinterpret_cast<const std::uint16_t *>(bfBytes.constData());
            for (std::size_t i = 0; i < hout.size(); ++i) {
                const std::uint32_t u = static_cast<std::uint32_t>(src16[i]) << 16;
                float f = 0.f;
                std::memcpy(&f, &u, sizeof(float));
                hout[i] = f;
            }
        }

        RealGpuField fld;
        fld.valid = true;
        fld.G = G;
        fld.focalId = reqFocalId;
        fld.patchLayer = obj.value(QStringLiteral("patch_layer")).toInt();
        fld.captureLayer = obj.value(QStringLiteral("capture_layer")).toInt();
        fld.span = float(obj.value(QStringLiteral("span")).toDouble(1.8));
        fld.effMax = reqEffMax;
        fld.latencyMs = obj.value(QStringLiteral("latency_ms")).toDouble(0.0);
        fld.usedContext = hasCtx;
        fld.vx.resize(static_cast<std::size_t>(totalPts));
        fld.vy.resize(static_cast<std::size_t>(totalPts));
        fld.vz.resize(static_cast<std::size_t>(totalPts));
        fld.ftleFull.assign(static_cast<std::size_t>(totalPts), 0.f);
        fld.maxCos.assign(static_cast<std::size_t>(totalPts), 0.5f);
        fld.destConceptId.assign(static_cast<std::size_t>(totalPts), -1);

        // 1. Exact parameter-free scale-matched pullback flow:
        //    Undo ONLY the single global RMSNorm/rotation scalar gamma = rms(phi - mean) / rms(X, Y).
        std::vector<float> p1(static_cast<std::size_t>(totalPts));
        std::vector<float> p2(static_cast<std::size_t>(totalPts));
        std::vector<float> p3(static_cast<std::size_t>(totalPts));
        double m1 = 0.0, m2 = 0.0, m3 = 0.0;
        for (int i = 0; i < totalPts; ++i) {
            p1[static_cast<std::size_t>(i)] = float(aPhi1[i].toDouble());
            p2[static_cast<std::size_t>(i)] = float(aPhi2[i].toDouble());
            p3[static_cast<std::size_t>(i)] = float(aPhi3[i].toDouble());
            m1 += double(p1[static_cast<std::size_t>(i)]);
            m2 += double(p2[static_cast<std::size_t>(i)]);
            m3 += double(p3[static_cast<std::size_t>(i)]);
        }
        m1 /= double(totalPts);
        m2 /= double(totalPts);
        m3 /= double(totalPts);

        const float gStep = 2.f / float(G - 1);
        double outSq = 0.0, inSq = 0.0;
        for (int gy = 0; gy < G; ++gy) {
            const float y = -1.f + float(gy) * gStep;
            for (int gx = 0; gx < G; ++gx) {
                const float x = -1.f + float(gx) * gStep;
                const std::size_t idx = static_cast<std::size_t>(gy * G + gx);
                const double c1 = double(p1[idx]) - m1;
                const double c2 = double(p2[idx]) - m2;
                outSq += c1 * c1 + c2 * c2;
                inSq += double(x) * double(x) + double(y) * double(y);
            }
        }
        const float gamma = std::max(1e-4f, float(std::sqrt(outSq / std::max(1e-8, inSq))));
        const float invGamma = 1.f / gamma;
        for (int gy = 0; gy < G; ++gy) {
            const float y = -1.f + float(gy) * gStep;
            for (int gx = 0; gx < G; ++gx) {
                const float x = -1.f + float(gx) * gStep;
                const std::size_t idx = static_cast<std::size_t>(gy * G + gx);
                fld.vx[idx] = (p1[idx] - float(m1)) * invGamma - x;
                fld.vy[idx] = (p2[idx] - float(m2)) * invGamma - y;
                fld.vz[idx] = (p3[idx] - float(m3)) * invGamma;
            }
        }

        // 2. Exact full-H-dimensional Cauchy-Green FTLE directly on Hgrid[G][G][H]
        if (hasOutH) {
            for (int gy = 0; gy < G; ++gy) {
                const int ym = std::max(0, gy - 1), yp = std::min(G - 1, gy + 1);
                const float invDy = 1.f / (float(yp - ym) * gStep);
                for (int gx = 0; gx < G; ++gx) {
                    const int xm = std::max(0, gx - 1), xp = std::min(G - 1, gx + 1);
                    const float invDx = 1.f / (float(xp - xm) * gStep);
                    const float *hXm = hout.data() + static_cast<std::size_t>(gy * G + xm) * static_cast<std::size_t>(Hdim);
                    const float *hXp = hout.data() + static_cast<std::size_t>(gy * G + xp) * static_cast<std::size_t>(Hdim);
                    const float *hYm = hout.data() + static_cast<std::size_t>(ym * G + gx) * static_cast<std::size_t>(Hdim);
                    const float *hYp = hout.data() + static_cast<std::size_t>(yp * G + gx) * static_cast<std::size_t>(Hdim);
                    double gxx = 0.0, gyy = 0.0, gxy = 0.0;
                    for (int h = 0; h < Hdim; ++h) {
                        const double dhx = double(hXp[h] - hXm[h]) * double(invDx);
                        const double dhy = double(hYp[h] - hYm[h]) * double(invDy);
                        gxx += dhx * dhx;
                        gyy += dhy * dhy;
                        gxy += dhx * dhy;
                    }
                    const double diff = gxx - gyy;
                    const double lamMax = 0.5 * ((gxx + gyy) + std::sqrt(diff * diff + 4.0 * gxy * gxy));
                    fld.ftleFull[static_cast<std::size_t>(gy * G + gx)] =
                        0.5f * float(std::log(std::max(1e-8, lamMax)));
                }
            }

            // 3. Exact output concept attribution & Hidden-xi vocabulary gap across full atlas
            if (auto *abNow = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
                const int C = m_snap.conceptCount;
                const int Kdim = m_snap.kDim;
                const float *uBase = m_snap.uCanonical.data();
                for (int idx = 0; idx < totalPts; ++idx) {
                    const float *hPtr = hout.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(Hdim);
                    const std::vector<float> zOut = abNow->projectResidualToK(hPtr, Hdim, captureTapIdx);
                    if (static_cast<int>(zOut.size()) != Kdim) continue;
                    int bestC = -1;
                    float bestS = -2.f;
                    for (int c = 0; c < C; ++c) {
                        const float s = dotK(zOut.data(), uBase + static_cast<std::size_t>(c) * Kdim, Kdim);
                        if (s > bestS) {
                            bestS = s;
                            bestC = c;
                        }
                    }
                    fld.destConceptId[static_cast<std::size_t>(idx)] = bestC;
                    fld.maxCos[static_cast<std::size_t>(idx)] = clampf(bestS, 0.f, 1.f);
                }
            }
        }

        m_gpuField = std::move(fld);
        applyRealGpuFieldToGrid();
    });
}

void AttractorPoincareItem::applyRealGpuFieldToGrid() {
    if (!m_gpuField.valid || !m_built || m_swimAnimating) return;

    // 1. Upsample real GPU pullback flow, exact full-H FTLE, exact divergence & 3D streamlines
    updateFrameGeometryOnly();

    // 2. Re-detect Hidden-xi peaks strictly from real GPU convergence * (1 - exactMaxCos)
    m_xiWells.clear();
    const float effMax = kPlaneMax * float(m_fieldZoom);
    const float cellStep = (2.f * effMax) / float(kGrid - 1);
    for (int gy = 2; gy < kGrid - 2; ++gy) {
        for (int gx = 2; gx < kGrid - 2; ++gx) {
            const int idx = gy * kGrid + gx;
            const float v = m_xiField[static_cast<std::size_t>(idx)];
            if (v < 0.65f || m_conv[static_cast<std::size_t>(idx)] < 0.22f) continue;
            bool isPeak = true;
            for (int dy = -2; dy <= 2 && isPeak; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (m_xiField[static_cast<std::size_t>((gy + dy) * kGrid + (gx + dx))] > v) {
                        isPeak = false;
                        break;
                    }
                }
            }
            if (!isPeak) continue;
            const float px = -effMax + float(gx) * cellStep;
            const float py = -effMax + float(gy) * cellStep;
            if (std::hypot(px, py) < 0.18f * float(m_fieldZoom)) continue;
            bool tooClose = false;
            for (const auto &w : m_xiWells) {
                if (std::hypot(w.px - px, w.py - py) < 0.44f * float(m_fieldZoom)) {
                    tooClose = true;
                    break;
                }
            }
            if (tooClose) continue;
            HiddenXiWell xw;
            xw.px = px;
            xw.py = py;
            xw.pz = clampf(0.26f * m_vz[static_cast<std::size_t>(idx)], -0.35f, 0.35f);
            const double ang = std::atan2(double(py), double(px));
            const double rHyp = clampd(std::tanh(0.95 * double(std::hypot(px, py) / std::max(0.5f, float(m_fieldZoom)))), 0.28, 0.84);
            xw.diskW = std::polar(rHyp, ang);
            xw.xiScore = v;
            xw.stability = m_conv[static_cast<std::size_t>(idx)];
            xw.vocabGap = clampf(v / std::max(0.25f, xw.stability), 0.1f, 1.f);
            m_xiWells.push_back(xw);
        }
    }
    std::sort(m_xiWells.begin(), m_xiWells.end(),
              [](const HiddenXiWell &a, const HiddenXiWell &b) { return a.xiScore > b.xiScore; });
    if (m_xiWells.size() > 2) m_xiWells.resize(2);
    for (std::size_t wi = 0; wi < m_xiWells.size(); ++wi) {
        int b1 = -1, b2 = -1;
        float d1 = 1e9f, d2 = 1e9f;
        for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
            const float d = std::hypot(m_nodes[static_cast<std::size_t>(ni)].px - m_xiWells[wi].px,
                                       m_nodes[static_cast<std::size_t>(ni)].py - m_xiWells[wi].py);
            if (d < d1) { d2 = d1; b2 = b1; d1 = d; b1 = ni; }
            else if (d < d2) { d2 = d; b2 = ni; }
        }
        m_xiWells[wi].label = (b1 >= 0 && b2 >= 0)
                                  ? QStringLiteral("ξ%1: %2 ∩ %3")
                                        .arg(wi + 1)
                                        .arg(truncLabel(m_nodes[static_cast<std::size_t>(b1)].name, 11),
                                             truncLabel(m_nodes[static_cast<std::size_t>(b2)].name, 11))
                                  : QStringLiteral("ξ%1: Hidden Basin").arg(wi + 1);
    }

    // 3. Drive Poincare Disk outgoing flux directly from REAL GPU output concept destinations + streamlines!
    std::unordered_map<int, float> gpuDestFlux;
    const int G = m_gpuField.G;
    const float gStep = (G > 1) ? (2.f / float(G - 1)) : 0.f;
    for (int gy = 0; gy < G; ++gy) {
        const float y = -1.f + float(gy) * gStep;
        for (int gx = 0; gx < G; ++gx) {
            const float x = -1.f + float(gx) * gStep;
            const int idx = gy * G + gx;
            const int cid = m_gpuField.destConceptId[static_cast<std::size_t>(idx)];
            if (cid < 0 || cid >= m_snap.conceptCount || cid == m_focalId) continue;
            const float w = 0.35f + 0.85f * std::exp(-0.55f * (x * x + y * y));
            gpuDestFlux[cid] += w;
        }
    }

    // Ensure top GPU-discovered destination concepts exist in m_nodes so they appear on the Disk & Phase Portrait!
    std::unordered_map<int, int> cidToNode;
    for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
        cidToNode[m_nodes[static_cast<std::size_t>(ni)].conceptId] = ni;
    }
    std::vector<std::pair<float, int>> rankedDest;
    rankedDest.reserve(gpuDestFlux.size());
    for (const auto &kv : gpuDestFlux) rankedDest.emplace_back(kv.second, kv.first);
    std::sort(rankedDest.begin(), rankedDest.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });

    const int K = m_snap.kDim;
    const float *uBase = m_snap.uCanonical.data();
    const float invScale = 0.94f / std::max(0.22f, m_planeScale);
    int added = 0;
    for (const auto &pr : rankedDest) {
        if (added >= 8) break;
        const int cid = pr.second;
        if (cidToNode.count(cid)) continue;
        const auto &cm = m_snap.concepts[static_cast<std::size_t>(cid)];
        const float *ui = uBase + static_cast<std::size_t>(cid) * K;
        LocalNode nd;
        nd.conceptId = cid;
        nd.name = cm.name;
        nd.fullName = cm.fullName;
        nd.domain = cm.domainName;
        nd.color = cm.domainColor.isValid() ? cm.domainColor : m_accent;
        nd.cosSim = clampf(dotK(m_u0.data(), ui, K), -1.f, 1.f);
        nd.px = clampf(dotK(ui, m_e1.data(), K) * invScale, -5.0f, 5.0f);
        nd.py = clampf(dotK(ui, m_e2.data(), K) * invScale, -5.0f, 5.0f);
        nd.pz = clampf(dotK(ui, m_e3.data(), K) * invScale, -3.5f, 3.5f);
        nd.diskW = projectToDiskLive(nd.px, nd.py, nd.cosSim);
        nd.startPresence = nd.endPresence = nd.presence = 1.f;
        nd.isWell = true;
        cidToNode[cid] = static_cast<int>(m_nodes.size());
        m_nodes.push_back(std::move(nd));
        ++added;
    }

    // Reweight outgoing flux from real GPU destinations + real GPU forward streamlines
    for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
        auto &nd = m_nodes[static_cast<std::size_t>(ni)];
        const auto it = gpuDestFlux.find(nd.conceptId);
        const float gpuF = (it != gpuDestFlux.end()) ? it->second : 0.f;
        float slOut = 0.f, slIn = 0.f;
        for (const auto &sl : m_streamlines) {
            if (sl.targetNodeIdx != ni || sl.pts3.size() < 4) continue;
            if (sl.forward) slOut += 0.55f;
            else slIn += 0.45f;
        }
        nd.outFlux = gpuF + slOut + 0.15f * nd.outFlux;
        nd.inFlux = slIn + 0.65f * nd.inFlux;
        nd.totalFlux = nd.outFlux + nd.inFlux;
    }

    double sumOut = 0.0, sumIn = 0.0;
    std::vector<int> order;
    for (int ni = 1; ni < static_cast<int>(m_nodes.size()); ++ni) {
        sumOut += double(m_nodes[static_cast<std::size_t>(ni)].outFlux);
        sumIn += double(m_nodes[static_cast<std::size_t>(ni)].inFlux);
        order.push_back(ni);
    }
    m_totalOutFlux = sumOut;
    m_totalInFlux = sumIn;

    m_outgoingLinks.clear();
    m_incomingLinks.clear();
    std::vector<int> outOrd = order;
    std::sort(outOrd.begin(), outOrd.end(), [&](int a, int b) {
        return m_nodes[static_cast<std::size_t>(a)].outFlux > m_nodes[static_cast<std::size_t>(b)].outFlux;
    });
    for (int i = 0; i < std::min<int>(10, static_cast<int>(outOrd.size())); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(outOrd[static_cast<std::size_t>(i)])];
        if (nd.outFlux <= 1e-4f) continue;
        QVariantMap m;
        m[QStringLiteral("id")] = nd.conceptId;
        m[QStringLiteral("name")] = nd.name;
        m[QStringLiteral("domain")] = nd.domain;
        m[QStringLiteral("color")] = nd.color.name();
        m[QStringLiteral("flux")] = double(nd.outFlux);
        m[QStringLiteral("share")] = (sumOut > 1e-6) ? (double(nd.outFlux) / sumOut) : 0.0;
        m[QStringLiteral("cos")] = double(nd.cosSim);
        m_outgoingLinks.push_back(m);
    }
    std::vector<int> inOrd = order;
    std::sort(inOrd.begin(), inOrd.end(), [&](int a, int b) {
        return m_nodes[static_cast<std::size_t>(a)].inFlux > m_nodes[static_cast<std::size_t>(b)].inFlux;
    });
    for (int i = 0; i < std::min<int>(10, static_cast<int>(inOrd.size())); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(inOrd[static_cast<std::size_t>(i)])];
        if (nd.inFlux <= 1e-4f) continue;
        QVariantMap m;
        m[QStringLiteral("id")] = nd.conceptId;
        m[QStringLiteral("name")] = nd.name;
        m[QStringLiteral("domain")] = nd.domain;
        m[QStringLiteral("color")] = nd.color.name();
        m[QStringLiteral("flux")] = double(nd.inFlux);
        m[QStringLiteral("share")] = (sumIn > 1e-6) ? (double(nd.inFlux) / sumIn) : 0.0;
        m[QStringLiteral("cos")] = double(nd.cosSim);
        m_incomingLinks.push_back(m);
    }

    m_layerFlowLabel = QStringLiteral("L%1 → L%2 (GPU)").arg(m_gpuField.patchLayer).arg(m_gpuField.captureLayer);
    m_gpuFlowSummary = QStringLiteral("REAL GPU · L%1→L%2 · %3×%3 · %4 ms · div[%5..%6]")
                           .arg(m_gpuField.patchLayer)
                           .arg(m_gpuField.captureLayer)
                           .arg(m_gpuField.G)
                           .arg(std::lround(m_gpuField.latencyMs))
                           .arg(m_minDiv, 0, 'f', 2)
                           .arg(m_maxDiv, 0, 'f', 2);
    m_statusText = QStringLiteral("%1 · %2 · FTLE Δ%3 · %4")
                       .arg(m_focalName, m_gpuFlowSummary)
                       .arg(m_maxFtleRidge, 0, 'f', 2)
                       .arg(m_gpuField.usedContext ? QStringLiteral("Live Ctx") : QStringLiteral("Neutral Ctx"));

    emit gpuFlowChanged();
    emit dataChanged();
    update();
}

void AttractorPoincareItem::rebuildHeatmapImage() {
    m_heatmapImg = QImage(kGrid, kGrid, QImage::Format_ARGB32_Premultiplied);
    const bool lightTheme = m_bg.isValid() && m_bg.lightness() > 140;
    const QColor baseBg = lightTheme ? QColor("#0F172A") : (m_bg.isValid() ? m_bg : QColor("#0B0D14"));

    for (int gy = 0; gy < kGrid; ++gy) {
        const int imgY = (kGrid - 1) - gy;
        for (int gx = 0; gx < kGrid; ++gx) {
            const int idx = gy * kGrid + gx;
            QColor col = baseBg;
            if (m_fieldMode == QStringLiteral("xi")) {
                const double xi = clampd(double(m_xiField[static_cast<std::size_t>(idx)]), 0.0, 1.0);
                const double conv = clampd(double(m_conv[static_cast<std::size_t>(idx)]), 0.0, 1.0);
                const double glow = clampd(0.65 * xi + 0.35 * conv, 0.0, 1.0);
                const QColor cLow = lerpCol(baseBg, QColor("#2D1248"), 0.60);
                const QColor cMid("#7E22CE");
                const QColor cHigh("#E879F9");
                if (glow < 0.5) col = lerpCol(baseBg, cLow, glow * 2.0);
                else if (glow < 0.82) col = lerpCol(cLow, cMid, (glow - 0.5) / 0.32);
                else col = lerpCol(cMid, cHigh, (glow - 0.82) / 0.18);
            } else if (m_fieldMode == QStringLiteral("ftle")) {
                const double ftle = clampd(double(m_ftle[static_cast<std::size_t>(idx)]), 0.0, 1.0);
                const double conv = clampd(double(m_conv[static_cast<std::size_t>(idx)]), 0.0, 1.0);
                col = lerpCol(baseBg, QColor("#065F46"), conv * 0.72);
                if (ftle > 0.25) {
                    col = lerpCol(col, QColor("#F59E0B"), clampd((ftle - 0.25) / 0.75, 0.0, 0.85));
                }
            } else {
                const double spd = clampd(double(m_speed[static_cast<std::size_t>(idx)]) * 1.45, 0.0, 1.0);
                col = lerpCol(baseBg, QColor("#0E7490"), spd * 0.78);
            }
            m_heatmapImg.setPixelColor(gx, imgY, col);
        }
    }
}

void AttractorPoincareItem::computePaneRects(QRectF &leftRect, QRectF &rightRect, QRectF &divRect) const {
    const double W = std::max(1.0, width());
    const double H = std::max(1.0, height());
    const double pad = 10.0;
    const double topPad = 46.0;
    const double botPad = 24.0;
    const double divW = 8.0;
    const double availW = std::max(20.0, W - 2.0 * pad - divW);
    const double leftW = availW * m_splitRatio;
    const double rightW = availW - leftW;
    const double paneH = std::max(20.0, H - topPad - botPad);

    leftRect = QRectF(pad, topPad, leftW, paneH);
    divRect = QRectF(leftRect.right(), topPad, divW, paneH);
    rightRect = QRectF(divRect.right(), topPad, rightW, paneH);
}

QPointF AttractorPoincareItem::project3DToScreen(float px, float py, float pz,
                                                 const QRectF &leftRect,
                                                 double *outScale, double *outDepth) const {
    const QRectF inner = leftRect.adjusted(22.0, 20.0, -22.0, -20.0);
    const double effMax = double(kPlaneMax) * m_fieldZoom;
    if (!m_view3D) {
        const double u = (double(px) + effMax) / (2.0 * effMax);
        const double v = (effMax - double(py)) / (2.0 * effMax);
        if (outScale) *outScale = 1.0;
        if (outDepth) *outDepth = 0.0;
        return QPointF(inner.left() + u * inner.width(), inner.top() + v * inner.height());
    }

    // Normalize coordinates by m_fieldZoom so perspective angle stays natural at any zoom level!
    const double nx = double(px) / m_fieldZoom;
    const double ny = double(py) / m_fieldZoom;
    const double nz = double(pz) / std::max(1.0, std::sqrt(m_fieldZoom));

    const double yaw = m_camYaw + m_swimBankYaw;
    const double pitch = clampd(m_camPitch + m_swimBankPitch, -0.85, 0.85);
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cp = std::cos(pitch), sp = std::sin(pitch);

    const double x1 = nx * cy + nz * sy;
    const double z1 = -nx * sy + nz * cy;
    const double y2 = ny * cp - z1 * sp;
    const double z2 = ny * sp + z1 * cp;

    const double camDist = 2.65 - m_swimZoom;
    const double persp = camDist / std::max(0.55, camDist - z2);
    const double halfW = 0.44 * inner.width();
    const double halfH = 0.44 * inner.height();
    const double scaleXY = std::min(halfW, halfH) / double(kPlaneMax) * 1.12;

    if (outScale) *outScale = persp;
    if (outDepth) *outDepth = z2;
    return QPointF(inner.center().x() + x1 * scaleXY * persp,
                   inner.center().y() - y2 * scaleXY * persp);
}

QPointF AttractorPoincareItem::diskToScreen(const std::complex<double> &w,
                                            const QRectF &rightRect,
                                            double &outRadius) const {
    const double cx = rightRect.center().x();
    const double cy = rightRect.center().y() + 4.0;
    outRadius = std::max(20.0, 0.44 * std::min(rightRect.width(), rightRect.height()));
    return QPointF(cx + w.real() * outRadius, cy - w.imag() * outRadius);
}

void AttractorPoincareItem::drawHyperbolicGeodesic(QPainter *p,
                                                   const std::complex<double> &w1,
                                                   const std::complex<double> &w2,
                                                   const QPointF &center, double R,
                                                   const QColor &col, double width,
                                                   int dirSign, double arrowPhase) const {
    const double x1 = w1.real(), y1 = w1.imag();
    const double x2 = w2.real(), y2 = w2.imag();
    const double det = x1 * y2 - x2 * y1;

    p->setPen(QPen(col, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p->setBrush(Qt::NoBrush);

    auto toScr = [&](double wx, double wy) {
        return QPointF(center.x() + wx * R, center.y() - wy * R);
    };

    QPointF arrowPos, arrowDir;
    bool hasArrow = false;

    if (std::abs(det) < 1e-4) {
        const QPointF p1 = toScr(x1, y1);
        const QPointF p2 = toScr(x2, y2);
        p->drawLine(p1, p2);
        if (dirSign != 0) {
            const double t = clampd(arrowPhase, 0.22, 0.80);
            arrowPos = p1 + (p2 - p1) * t;
            QPointF d = (dirSign > 0) ? (p2 - p1) : (p1 - p2);
            const double len = std::hypot(d.x(), d.y());
            if (len > 14.0) { arrowDir = d / len; hasArrow = true; }
        }
    } else {
        const double r1Sq = x1 * x1 + y1 * y1;
        const double r2Sq = x2 * x2 + y2 * y2;
        const double ox = (y2 * (1.0 + r1Sq) - y1 * (1.0 + r2Sq)) / (2.0 * det);
        const double oy = (x1 * (1.0 + r2Sq) - x2 * (1.0 + r1Sq)) / (2.0 * det);
        const double rArc = std::hypot(x1 - ox, y1 - oy);

        double a1 = std::atan2(y1 - oy, x1 - ox);
        double a2 = std::atan2(y2 - oy, x2 - ox);
        double da = a2 - a1;
        while (da > kPi) da -= 2.0 * kPi;
        while (da < -kPi) da += 2.0 * kPi;

        constexpr int kSegs = 18;
        QPainterPath path;
        for (int s = 0; s <= kSegs; ++s) {
            const double t = double(s) / double(kSegs);
            const double a = a1 + da * t;
            const QPointF pt = toScr(ox + rArc * std::cos(a), oy + rArc * std::sin(a));
            if (s == 0) path.moveTo(pt);
            else path.lineTo(pt);
        }
        p->drawPath(path);

        if (dirSign != 0) {
            const double a = a1 + da * clampd(arrowPhase, 0.25, 0.80);
            const double aNext = a + (dirSign > 0 ? 0.02 : -0.02) * (da >= 0.0 ? 1.0 : -1.0);
            const QPointF ptA = toScr(ox + rArc * std::cos(a), oy + rArc * std::sin(a));
            const QPointF ptB = toScr(ox + rArc * std::cos(aNext), oy + rArc * std::sin(aNext));
            const QPointF d = ptB - ptA;
            const double len = std::hypot(d.x(), d.y());
            if (len > 1e-4) { arrowPos = ptA; arrowDir = d / len; hasArrow = true; }
        }
    }

    if (hasArrow) {
        const double sz = std::max(4.5, width * 2.0);
        const QPointF perp(-arrowDir.y(), arrowDir.x());
        const QPointF tip = arrowPos + arrowDir * (sz * 0.55);
        const QPointF b1 = arrowPos - arrowDir * (sz * 0.55) + perp * (sz * 0.45);
        const QPointF b2 = arrowPos - arrowDir * (sz * 0.55) - perp * (sz * 0.45);
        p->setPen(QPen(col.lighter(120), std::max(1.2, width * 0.65), Qt::SolidLine, Qt::RoundCap));
        p->drawLine(b1, tip);
        p->drawLine(b2, tip);
    }
}

void AttractorPoincareItem::paintPhasePortrait(QPainter *p, const QRectF &rect) {
    const bool lightTheme = m_bg.isValid() && m_bg.lightness() > 140;
    const QColor spaceBg = lightTheme ? QColor("#0E1422") : m_bg;
    const QColor hdrCol = lightTheme ? QColor("#334155") : QColor("#94A3B8");

    p->fillRect(rect, m_bg);
    p->setPen(QPen(lightTheme ? QColor(15, 23, 42, 42) : QColor(255, 255, 255, 26), 1.0));
    p->drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5));

    const QRectF inner = rect.adjusted(22.0, 20.0, -22.0, -20.0);
    if (inner.width() < 20.0 || inner.height() < 20.0) return;

    p->save();
    p->setClipRect(inner);
    p->fillRect(inner, spaceBg);

    const float effMax = kPlaneMax * float(m_fieldZoom);

    // 1. Perspective 3D Stability Heatmap across full zoomed extent [-effMax, +effMax]
    if (!m_heatmapImg.isNull()) {
        p->setRenderHint(QPainter::SmoothPixmapTransform, true);
        if (!m_view3D) {
            p->drawImage(inner, m_heatmapImg);
        } else {
            const QPointF tl = project3DToScreen(-effMax, +effMax, 0.f, rect);
            const QPointF tr = project3DToScreen(+effMax, +effMax, 0.f, rect);
            const QPointF br = project3DToScreen(+effMax, -effMax, 0.f, rect);
            const QPointF bl = project3DToScreen(-effMax, -effMax, 0.f, rect);
            QPolygonF srcPoly, dstPoly;
            srcPoly << QPointF(0, 0) << QPointF(m_heatmapImg.width(), 0)
                    << QPointF(m_heatmapImg.width(), m_heatmapImg.height()) << QPointF(0, m_heatmapImg.height());
            dstPoly << tl << tr << br << bl;
            QTransform xf;
            if (QTransform::quadToQuad(srcPoly, dstPoly, xf)) {
                p->save();
                p->setOpacity(0.92);
                p->setTransform(xf, true);
                p->drawImage(QPointF(0, 0), m_heatmapImg);
                p->restore();
            }
        }
    }

    // Midplane grid & axes
    p->setPen(QPen(QColor(255, 255, 255, 18), 1.0));
    for (int i = 0; i <= 10; ++i) {
        const float u = -effMax + (2.f * effMax) * float(i) / 10.f;
        p->drawLine(project3DToScreen(u, -effMax, 0.f, rect), project3DToScreen(u, +effMax, 0.f, rect));
        p->drawLine(project3DToScreen(-effMax, u, 0.f, rect), project3DToScreen(+effMax, u, 0.f, rect));
    }
    p->setPen(QPen(QColor(255, 255, 255, 45), 1.0, Qt::DashLine));
    p->drawLine(project3DToScreen(-effMax, 0.f, 0.f, rect), project3DToScreen(+effMax, 0.f, 0.f, rect));
    p->drawLine(project3DToScreen(0.f, -effMax, 0.f, rect), project3DToScreen(0.f, +effMax, 0.f, rect));
    if (m_view3D) {
        p->setPen(QPen(QColor(56, 189, 248, 55), 1.0, Qt::DotLine));
        p->drawLine(project3DToScreen(0.f, 0.f, -0.75f * float(std::sqrt(m_fieldZoom)), rect),
                    project3DToScreen(0.f, 0.f, +0.75f * float(std::sqrt(m_fieldZoom)), rect));
    }

    // 2. 3D Quiver Arrows across full zoomed landscape
    if (m_showArrows) {
        const float cellStep = (2.f * effMax) / float(kGrid - 1);
        const float maxS = std::max(0.15f, m_emaMaxSpd);
        for (int gy = 1; gy < kGrid; gy += 2) {
            const float py = -effMax + float(gy) * cellStep;
            for (int gx = 1; gx < kGrid; gx += 2) {
                const float px = -effMax + float(gx) * cellStep;
                const int idx = gy * kGrid + gx;
                const float vx = m_vx[static_cast<std::size_t>(idx)];
                const float vy = m_vy[static_cast<std::size_t>(idx)];
                const float vz = m_vz[static_cast<std::size_t>(idx)];
                const float spd = m_speed[static_cast<std::size_t>(idx)];
                if (spd < 1e-4f) continue;
                const double norm = clampd(double(spd / maxS), 0.12, 1.0);
                const float len3 = 0.088f * float(m_fieldZoom) * float(0.4 + 0.6 * norm);
                const QPointF a = project3DToScreen(px, py, 0.f, rect);
                const QPointF b = project3DToScreen(px + (vx / spd) * len3,
                                                    py + (vy / spd) * len3,
                                                    (vz / spd) * len3 * 0.65f, rect);
                const QPointF d = b - a;
                const double dl = std::hypot(d.x(), d.y());
                if (dl < 2.0) continue;
                const QColor col = lerpCol(QColor(180, 195, 225, 48), QColor(232, 121, 249, 175), norm);
                p->setPen(QPen(col, 1.0));
                p->drawLine(a, b);
                const QPointF u = d / dl;
                const QPointF perp(-u.y(), u.x());
                p->drawLine(b, b - u * 3.0 + perp * 1.7);
                p->drawLine(b, b - u * 3.0 - perp * 1.7);
            }
        }
    }

    // 3. Contiguous 3D RK2 Flow Ribbons (Focal Hub + Global Ambient Multi-Basin Rivers!)
    if (m_showStreamlines) {
        for (const auto &sl : m_streamlines) {
            if (sl.pts3.size() < 2) continue;
            const bool hi = (!sl.landedXi && sl.targetNodeIdx >= 0 && sl.targetNodeIdx == m_hoverNodeIdx) ||
                            (sl.landedXi && sl.targetNodeIdx >= 0 && sl.targetNodeIdx == m_hoverXiIdx);
            QColor baseCol;
            if (sl.landedXi) baseCol = hi ? QColor("#F0ABFC") : QColor(216, 121, 249, 180);
            else if (sl.ambient) baseCol = hi ? QColor("#7DD3FC") : QColor(125, 211, 252, 108);
            else if (sl.forward) baseCol = hi ? QColor("#34D399") : QColor(52, 211, 153, 155);
            else baseCol = hi ? QColor("#FBBF24") : QColor(245, 158, 11, 118);

            QPointF prevPt;
            double prevScale = 1.0;
            for (std::size_t i = 0; i < sl.pts3.size(); ++i) {
                double sc = 1.0, dep = 0.0;
                const QPointF curPt = project3DToScreen(sl.pts3[i][0], sl.pts3[i][1], sl.pts3[i][2], rect, &sc, &dep);
                if (i > 0) {
                    const double tFrac = double(i) / double(sl.pts3.size() - 1);
                    const double taper = std::sin(kPi * clampd(tFrac, 0.05, 0.95));
                    const double depthAlpha = clampd(0.45 + 0.55 * (0.5 * (sc + prevScale) - 0.65) / 0.65, 0.25, 1.0);
                    QColor segCol = baseCol;
                    segCol.setAlphaF(clampd(baseCol.alphaF() * (0.40 + 0.60 * taper) * depthAlpha, 0.08, 1.0));
                    const double lw = (hi ? 2.5 : (sl.forward ? 1.55 : 1.15)) * (0.65 + 0.55 * taper) * sc;
                    p->setPen(QPen(segCol, lw, Qt::SolidLine, Qt::RoundCap));
                    p->drawLine(prevPt, curPt);
                }
                prevPt = curPt;
                prevScale = sc;
            }

            if (sl.pts3.size() >= 6) {
                double ph = std::fmod(m_flowPhase + double(sl.phaseOffset), 1.0);
                if (!sl.forward) ph = 1.0 - ph;
                const double fIdx = ph * double(sl.pts3.size() - 1);
                const std::size_t i0 = std::min(sl.pts3.size() - 2, static_cast<std::size_t>(fIdx));
                const float frac = float(fIdx - double(i0));
                const float px = sl.pts3[i0][0] * (1.f - frac) + sl.pts3[i0 + 1][0] * frac;
                const float py = sl.pts3[i0][1] * (1.f - frac) + sl.pts3[i0 + 1][1] * frac;
                const float pz = sl.pts3[i0][2] * (1.f - frac) + sl.pts3[i0 + 1][2] * frac;
                double sc = 1.0;
                const QPointF pp = project3DToScreen(px, py, pz, rect, &sc);
                p->setPen(Qt::NoPen);
                p->setBrush(QColor(255, 255, 255, hi ? 245 : 175));
                const double pr = (hi ? 2.8 : 1.8) * sc;
                p->drawEllipse(pp, pr, pr);
            }
        }
    }

    // 4. 3D Live Flight Trajectory Comet
    if (m_liveComet3D.size() >= 2) {
        for (std::size_t i = 1; i < m_liveComet3D.size(); ++i) {
            const double alpha = 0.20 + 0.78 * (double(i) / double(m_liveComet3D.size()));
            const QPointF p0 = project3DToScreen(m_liveComet3D[i - 1][0], m_liveComet3D[i - 1][1], m_liveComet3D[i - 1][2], rect);
            const QPointF p1 = project3DToScreen(m_liveComet3D[i][0], m_liveComet3D[i][1], m_liveComet3D[i][2], rect);
            p->setPen(QPen(QColor(251, 191, 36, int(alpha * 255)), 1.6 + alpha * 1.5, Qt::SolidLine, Qt::RoundCap));
            p->drawLine(p0, p1);
        }
        const auto &bk = m_liveComet3D.back();
        const QPointF tip = project3DToScreen(bk[0], bk[1], bk[2], rect);
        p->setPen(QPen(QColor("#FEF08A"), 1.5));
        p->setBrush(QColor("#F59E0B"));
        p->drawEllipse(tip, 4.2, 4.2);
    }

    // 5. Depth-Sorted 3D Concept Nodes & Smoothly Crossfaded Wells
    QFont mono(QStringLiteral("monospace"), 8);
    mono.setBold(true);
    p->setFont(mono);
    const QFontMetrics fm(mono);
    std::vector<QRectF> placedLabels;

    auto drawTag = [&](const QPointF &pt, const QString &text, const QColor &borderCol, bool priority, double opacity = 1.0) {
        if (opacity < 0.08) return;
        const int tw = fm.horizontalAdvance(text) + 10;
        const int th = fm.height() + 4;
        QRectF box(pt.x() - tw * 0.5, pt.y() - th - 9.0, tw, th);
        if (box.left() < inner.left() + 4) box.moveLeft(inner.left() + 4);
        if (box.right() > inner.right() - 4) box.moveRight(inner.right() - 4);
        if (box.top() < inner.top() + 4) box.moveTop(pt.y() + 10.0);
        if (!priority) {
            for (const auto &ex : placedLabels) {
                if (ex.adjusted(-3, -2, 3, 2).intersects(box)) return;
            }
        }
        placedLabels.push_back(box);
        p->save();
        p->setOpacity(opacity);
        p->fillRect(box, QColor(11, 13, 20, 232));
        p->setBrush(Qt::NoBrush);
        p->setPen(QPen(borderCol, 1.1));
        p->drawRect(box);
        p->setPen(QColor("#F1F5F9"));
        p->drawText(box, Qt::AlignCenter, text);
        p->restore();
    };

    const double swimS = m_swimAnimating
                             ? (m_swimT * m_swimT * m_swimT * (m_swimT * (m_swimT * 6.0 - 15.0) + 10.0))
                             : 0.0;

    struct DrawNode {
        int idx;
        double depth;
        double scale;
        QPointF pt;
        QPointF basePt;
    };
    std::vector<DrawNode> sortedNodes;
    sortedNodes.reserve(m_nodes.size());
    for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
        const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
        if (nd.presence <= 0.01f) continue;
        double sc = 1.0, dep = 0.0;
        const QPointF pt = project3DToScreen(nd.px, nd.py, nd.pz, rect, &sc, &dep);
        const QPointF basePt = project3DToScreen(nd.px, nd.py, 0.f, rect);
        sortedNodes.push_back({ni, dep, sc, pt, basePt});
    }
    std::sort(sortedNodes.begin(), sortedNodes.end(),
              [](const DrawNode &a, const DrawNode &b) { return a.depth < b.depth; });

    // Non-well background stars
    for (const auto &dn : sortedNodes) {
        const auto &nd = m_nodes[static_cast<std::size_t>(dn.idx)];
        const bool anyWell = nd.isWell || nd.isTargetWell || nd.isCenter || nd.isTargetCenter;
        if (anyWell || dn.idx == m_hoverNodeIdx) continue;
        const double alpha = clampd((0.25 + 0.55 * (dn.scale - 0.65) / 0.65) * double(nd.presence), 0.02, 0.80);
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(nd.color.red(), nd.color.green(), nd.color.blue(), int(alpha * 255)));
        p->drawEllipse(dn.pt, 1.9 * dn.scale, 1.9 * dn.scale);
    }

    // Hidden-xi emergent diamond wells (fade cleanly during swim)
    const double xiFade = m_swimAnimating ? clampd(1.0 - swimS * 1.4, 0.0, 1.0) : 1.0;
    if (xiFade > 0.02) {
        for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
            const auto &xw = m_xiWells[static_cast<std::size_t>(wi)];
            double sc = 1.0;
            const QPointF pt = project3DToScreen(xw.px, xw.py, xw.pz, rect, &sc);
            const QPointF bpt = project3DToScreen(xw.px, xw.py, 0.f, rect);
            const bool hov = (wi == m_hoverXiIdx);
            p->save();
            p->setOpacity(xiFade);
            if (m_view3D) {
                p->setPen(QPen(QColor(232, 121, 249, 100), 1.0, Qt::DotLine));
                p->drawLine(bpt, pt);
            }
            p->setPen(QPen(QColor("#E879F9"), hov ? 2.0 : 1.3, Qt::DashLine));
            p->setBrush(QColor(192, 132, 252, 42));
            p->drawEllipse(pt, (hov ? 14.0 : 10.5) * sc, (hov ? 14.0 : 10.5) * sc);
            QPolygonF dia;
            const double d = 5.2 * sc;
            dia << QPointF(pt.x(), pt.y() - d) << QPointF(pt.x() + d, pt.y())
                << QPointF(pt.x(), pt.y() + d) << QPointF(pt.x() - d, pt.y());
            p->setPen(QPen(QColor("#FAE8FF"), 1.4));
            p->setBrush(QColor("#C084FC"));
            p->drawPolygon(dia);
            p->restore();
            if (m_showLabels || hov) drawTag(pt, xw.label, QColor("#E879F9"), true, xiFade);
        }
    }

    // Labeled 3D Attractor Wells + smoothly crossfading departing/arriving centers
    for (const auto &dn : sortedNodes) {
        const auto &nd = m_nodes[static_cast<std::size_t>(dn.idx)];
        const bool hov = (dn.idx == m_hoverNodeIdx);
        // Compute continuous well prominence across swim (0->1 for target wells, 1->0 for departing wells!)
        double wellVis = 0.0;
        if (m_swimAnimating) {
            const double visA = (nd.isWell || nd.isCenter) ? (1.0 - swimS) : 0.0;
            const double visB = (nd.isTargetWell || nd.isTargetCenter) ? swimS : 0.0;
            wellVis = clampd((visA + visB) * double(nd.presence), 0.0, 1.0);
            if (nd.isCenter || nd.isTargetCenter) wellVis = std::max(wellVis, 0.85);
        } else {
            wellVis = (nd.isWell || nd.isCenter) ? double(nd.presence) : 0.0;
        }
        if (hov) wellVis = 1.0;
        if (wellVis < 0.04) continue;

        const double effOut = m_swimAnimating
                                  ? (double(nd.outFlux) * (1.0 - swimS) + double(nd.targetOutFlux) * swimS)
                                  : double(nd.outFlux);
        const double effIn = m_swimAnimating
                                 ? (double(nd.inFlux) * (1.0 - swimS) + double(nd.targetInFlux) * swimS)
                                 : double(nd.inFlux);
        const bool isHubHighlight = (nd.isCenter && (!m_swimAnimating || swimS < 0.5)) ||
                                    (nd.isTargetCenter && m_swimAnimating && swimS >= 0.5);
        const QColor ringCol = hov ? QColor("#FFFFFF")
                                   : (isHubHighlight ? QColor("#38BDF8")
                                                     : ((effOut >= effIn * 0.85) ? QColor("#34D399") : QColor("#F59E0B")));
        p->save();
        p->setOpacity(wellVis);
        if (m_view3D && std::abs(nd.pz) > 0.04f) {
            p->setPen(QPen(QColor(ringCol.red(), ringCol.green(), ringCol.blue(), 95), 1.0, Qt::DotLine));
            p->drawLine(dn.basePt, dn.pt);
            p->setPen(Qt::NoPen);
            p->setBrush(QColor(ringCol.red(), ringCol.green(), ringCol.blue(), 110));
            p->drawEllipse(dn.basePt, 2.0, 2.0);
        }
        p->setPen(QPen(ringCol, (hov || isHubHighlight) ? 2.0 : 1.3));
        p->setBrush(QColor(ringCol.red(), ringCol.green(), ringCol.blue(), 42));
        p->drawEllipse(dn.pt, (isHubHighlight ? 9.0 : (hov ? 9.5 : 7.0)) * dn.scale,
                       (isHubHighlight ? 9.0 : (hov ? 9.5 : 7.0)) * dn.scale);
        p->setPen(Qt::NoPen);
        p->setBrush(isHubHighlight ? QColor("#FFFFFF") : ringCol);
        p->drawEllipse(dn.pt, (isHubHighlight ? 3.4 : 2.8) * dn.scale, (isHubHighlight ? 3.4 : 2.8) * dn.scale);
        p->restore();

        if (m_showLabels || hov || isHubHighlight) {
            const QString tagTxt = isHubHighlight ? (QStringLiteral("★ ") + truncLabel(nd.name, 22))
                                                  : truncLabel(nd.name, 20);
            drawTag(dn.pt, tagTxt, ringCol, hov || isHubHighlight || nd.isTargetCenter, wellVis);
        }
    }

    // Subtle camera reticle at 3D origin (0,0,0) fades smoothly in & out with sin(pi*s)
    if (m_swimAnimating) {
        const int rAlpha = int(140.0 * std::sin(kPi * clampd(swimS, 0.0, 1.0)));
        if (rAlpha > 3) {
            const QPointF camOrg = project3DToScreen(0.f, 0.f, 0.f, rect);
            p->setPen(QPen(QColor(56, 189, 248, rAlpha), 1.2));
            p->setBrush(Qt::NoBrush);
            p->drawEllipse(camOrg, 6.0, 6.0);
        }
    }

    p->restore();

    QFont tiny(QStringLiteral("monospace"), 7);
    p->setFont(tiny);
    const bool showGpuBanner = (m_gpuField.valid && !m_swimAnimating);
    const bool probingNow = (m_flowReply != nullptr);
    QColor bannerCol = hdrCol;
    QString bannerTxt;
    if (showGpuBanner) {
        bannerCol = QColor("#34D399");
        bannerTxt = QStringLiteral("REAL GPU NONLINEAR FLOW · L%1→L%2 · %3 ms · div[%4..%5] · FTLE Δ%6 · %7×")
                        .arg(m_gpuField.patchLayer)
                        .arg(m_gpuField.captureLayer)
                        .arg(std::lround(m_gpuField.latencyMs))
                        .arg(m_minDiv, 0, 'f', 2)
                        .arg(m_maxDiv, 0, 'f', 2)
                        .arg(m_maxFtleRidge, 0, 'f', 2)
                        .arg(m_fieldZoom, 0, 'f', 1);
    } else if (probingNow) {
        bannerCol = QColor("#F59E0B");
        bannerTxt = QStringLiteral("PROBING REAL GPU FLOW · %1× · %2…")
                        .arg(m_fieldZoom, 0, 'f', 1)
                        .arg(m_layerFlowLabel);
    } else {
        bannerTxt = QStringLiteral("CROSS-LAYER LINEAR PREVIEW · %1× · %2 · CLICK PROBE GPU")
                        .arg(m_fieldZoom, 0, 'f', 1)
                        .arg(m_layerFlowLabel);
    }
    p->setPen(bannerCol);
    p->drawText(QRectF(rect.left() + 8, rect.top() + 3, rect.width() - 16, 14),
                Qt::AlignLeft | Qt::AlignVCenter, bannerTxt);
    p->setPen(hdrCol);
    p->drawText(QRectF(rect.left() + 8, rect.bottom() - 16, rect.width() - 16, 14),
                Qt::AlignCenter, m_axis1Label);

    p->save();
    p->translate(rect.left() + 12, rect.center().y());
    p->rotate(-90.0);
    p->drawText(QRectF(-120, -7, 240, 14), Qt::AlignCenter, m_axis2Label);
    p->restore();
}

void AttractorPoincareItem::paintPoincareDisk(QPainter *p, const QRectF &rect) {
    const bool lightTheme = m_bg.isValid() && m_bg.lightness() > 140;
    const QColor hdrCol = lightTheme ? QColor("#334155") : QColor("#94A3B8");

    p->fillRect(rect, m_bg);
    p->setPen(QPen(lightTheme ? QColor(15, 23, 42, 42) : QColor(255, 255, 255, 26), 1.0));
    p->drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5));

    double R = 100.0;
    const QPointF ctr = diskToScreen({0.0, 0.0}, rect, R);

    p->save();
    p->setClipRect(rect.adjusted(1, 1, -1, -1));

    QRadialGradient diskGrad(ctr, R);
    diskGrad.setColorAt(0.0, QColor("#121726"));
    diskGrad.setColorAt(0.70, QColor("#0D101B"));
    diskGrad.setColorAt(1.0, QColor("#090B12"));
    p->setPen(QPen(lightTheme ? QColor(51, 65, 85, 165) : QColor(148, 163, 184, 115), 1.4));
    p->setBrush(diskGrad);
    p->drawEllipse(ctr, R, R);

    QPainterPath diskClip;
    diskClip.addEllipse(ctr, R - 0.5, R - 0.5);
    p->setClipPath(diskClip, Qt::IntersectClip);

    p->setBrush(Qt::NoBrush);
    for (double dHyp : {0.5, 1.0, 1.5, 2.0}) {
        const double rr = std::tanh(dHyp * 0.72) * R;
        p->setPen(QPen(QColor(255, 255, 255, 18), 1.0, Qt::DashLine));
        p->drawEllipse(ctr, rr, rr);
    }
    p->setPen(QPen(QColor(255, 255, 255, 16), 1.0));
    p->drawLine(QPointF(ctr.x() - R, ctr.y()), QPointF(ctr.x() + R, ctr.y()));
    p->drawLine(QPointF(ctr.x(), ctr.y() - R), QPointF(ctr.x(), ctr.y() + R));

    if (m_nodes.empty()) {
        p->restore();
        return;
    }

    const double swimS = m_swimAnimating
                             ? (m_swimT * m_swimT * m_swimT * (m_swimT * (m_swimT * 6.0 - 15.0) + 10.0))
                             : 0.0;
    const double hubAWeight = m_swimAnimating ? ((1.0 - swimS) * (1.0 - swimS)) : 1.0;
    const double hubBWeight = m_swimAnimating ? (swimS * swimS) : 0.0;

    int hubAIdx = -1, hubBIdx = -1;
    float maxOutA = 1e-4f, maxInA = 1e-4f, maxTotA = 1e-4f;
    float maxOutB = 1e-4f, maxInB = 1e-4f, maxTotB = 1e-4f;
    for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
        const auto &nd = m_nodes[static_cast<std::size_t>(i)];
        if (nd.isCenter) hubAIdx = i;
        if (nd.isTargetCenter) hubBIdx = i;
        maxOutA = std::max(maxOutA, nd.outFlux);
        maxInA = std::max(maxInA, nd.inFlux);
        maxTotA = std::max(maxTotA, nd.totalFlux);
        maxOutB = std::max(maxOutB, nd.targetOutFlux);
        maxInB = std::max(maxInB, nd.targetInFlux);
        maxTotB = std::max(maxTotB, nd.targetTotalFlux);
    }

    // 2. Background cross-concept hyperbolic geodesics (modulated smoothly by endpoint presence!)
    if (m_showDiskGeodesics) {
        for (const auto &ce : m_crossEdges) {
            if (ce.a >= static_cast<int>(m_nodes.size()) || ce.b >= static_cast<int>(m_nodes.size())) continue;
            const auto &na = m_nodes[static_cast<std::size_t>(ce.a)];
            const auto &nb = m_nodes[static_cast<std::size_t>(ce.b)];
            const double vis = double(std::min(na.presence, nb.presence));
            if (vis < 0.05) continue;
            const bool hi = (ce.a == m_hoverNodeIdx || ce.b == m_hoverNodeIdx);
            const int alpha = int((hi ? 185.0 : (45.0 + 70.0 * ce.weight)) * vis);
            const QColor col = hi ? QColor(148, 163, 184, alpha) : QColor(100, 116, 139, alpha);
            drawHyperbolicGeodesic(p, na.diskW, nb.diskW, ctr, R, col, hi ? 1.5 : 0.95, 0);
        }
    }

    // 3. Dual-Hub C1-Continuous Flux-Weighted Hyperbolic Geodesics!
    //    Hub A geodesics smoothly fade out with (1-s)^2 while Hub B geodesics smoothly fade in with s^2!
    const double pulseOutPhase = 0.28 + 0.50 * m_flowPhase;
    const double pulseInPhase = 0.78 - 0.50 * m_flowPhase;

    auto drawHubEdges = [&](int hubIdx, bool isTargetHub, double hubW, float maxO, float maxI) {
        if (hubIdx < 0 || hubW < 0.015) return;
        const std::complex<double> wHub = m_nodes[static_cast<std::size_t>(hubIdx)].diskW;
        for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
            if (ni == hubIdx) continue;
            const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
            if (nd.presence < 0.02f || nd.isMacroLandmark) continue;
            const bool hov = (ni == m_hoverNodeIdx);
            const float outF = isTargetHub ? nd.targetOutFlux : nd.outFlux;
            const float inF = isTargetHub ? nd.targetInFlux : nd.inFlux;
            const double outN = clampd(double(outF / maxO), 0.0, 1.0);
            const double inN = clampd(double(inF / maxI), 0.0, 1.0);
            const double bestN = std::max(outN, inN);
            if (!hov && bestN < 0.14) continue;

            const bool outDom = (outN >= inN * 0.92);
            const double lw = hov ? 4.2 : (0.95 + 3.8 * std::pow(bestN, 0.85));
            const double baseAlpha = hov ? 245.0 : (55.0 + 185.0 * std::pow(bestN, 0.75));
            const int alpha = std::clamp(int(baseAlpha * hubW * double(nd.presence)), 0, 255);
            if (alpha < 5) continue;
            QColor edgeCol = outDom ? QColor(52, 211, 153, alpha) : QColor(245, 158, 11, alpha);
            if (hov) edgeCol = outDom ? QColor(110, 231, 183, alpha) : QColor(252, 211, 77, alpha);
            drawHyperbolicGeodesic(p, wHub, nd.diskW, ctr, R, edgeCol, lw,
                                   outDom ? +1 : -1,
                                   (m_swimAnimating || m_autoSwim)
                                       ? (outDom ? pulseOutPhase : pulseInPhase)
                                       : (outDom ? 0.58 : 0.44));
        }
    };

    drawHubEdges(hubAIdx, false, hubAWeight, maxOutA, maxInA);
    drawHubEdges(hubBIdx, true, hubBWeight, maxOutB, maxInB);

    // Connecting bridge geodesic A -> B fades smoothly in & out with sin(pi*s) so zero line pops on arrival!
    if (m_swimAnimating && hubAIdx >= 0 && hubBIdx >= 0) {
        const int bAlpha = int(225.0 * std::sin(kPi * clampd(swimS, 0.0, 1.0)));
        if (bAlpha > 4) {
            drawHyperbolicGeodesic(p, m_nodes[static_cast<std::size_t>(hubAIdx)].diskW,
                                   m_nodes[static_cast<std::size_t>(hubBIdx)].diskW,
                                   ctr, R, QColor(56, 189, 248, bAlpha), 2.8, +1, 0.35 + 0.35 * swimS);
        }
    }

    // Hidden-xi emergent geodesics (fade out cleanly during swim)
    const double xiFade = m_swimAnimating ? clampd(1.0 - swimS * 1.4, 0.0, 1.0) : 1.0;
    if (xiFade > 0.02 && hubAIdx >= 0) {
        const std::complex<double> wA = m_nodes[static_cast<std::size_t>(hubAIdx)].diskW;
        for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
            const auto &xw = m_xiWells[static_cast<std::size_t>(wi)];
            const bool hov = (wi == m_hoverXiIdx);
            const double lw = hov ? 3.8 : (1.6 + 2.0 * clampd(double(xw.xiScore), 0.0, 1.0));
            drawHyperbolicGeodesic(p, wA, xw.diskW, ctr, R,
                                   QColor(192, 132, 252, int((hov ? 245 : 195) * xiFade)),
                                   lw, +1, (m_swimAnimating || m_autoSwim) ? pulseOutPhase : 0.56);
        }
    }

    // 4. Live Thought Comet on Poincare Disk
    if (m_liveCometDisk.size() >= 2) {
        for (std::size_t i = 1; i < m_liveCometDisk.size(); ++i) {
            const double alpha = 0.22 + 0.75 * (double(i) / double(m_liveCometDisk.size()));
            drawHyperbolicGeodesic(p, m_liveCometDisk[i - 1], m_liveCometDisk[i], ctr, R,
                                   QColor(251, 191, 36, int(alpha * 255)), 1.5 + alpha * 1.4, 0);
        }
    }

    // 5. Concept Nodes (continuous live positions & presence-faded alpha)
    QFont mono(QStringLiteral("monospace"), 8);
    mono.setBold(true);
    p->setFont(mono);
    const QFontMetrics fm(mono);
    std::vector<QRectF> placed;

    auto drawDiskTag = [&](const QPointF &pt, const QString &text, const QColor &bCol, bool priority, double opacity = 1.0) {
        if (opacity < 0.08) return;
        const int tw = fm.horizontalAdvance(text) + 10;
        const int th = fm.height() + 4;
        QRectF box(pt.x() - tw * 0.5, pt.y() - th - 8.0, tw, th);
        if (box.left() < rect.left() + 6) box.moveLeft(rect.left() + 6);
        if (box.right() > rect.right() - 6) box.moveRight(rect.right() - 6);
        if (box.top() < rect.top() + 18) box.moveTop(pt.y() + 10.0);
        if (!priority) {
            for (const auto &ex : placed) {
                if (ex.adjusted(-2, -2, 2, 2).intersects(box)) return;
            }
        }
        placed.push_back(box);
        p->save();
        p->setOpacity(opacity);
        p->fillRect(box, QColor(11, 13, 20, 235));
        p->setBrush(Qt::NoBrush);
        p->setPen(QPen(bCol, 1.1));
        p->drawRect(box);
        p->setPen(QColor("#F1F5F9"));
        p->drawText(box, Qt::AlignCenter, text);
        p->restore();
    };

    for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
        const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
        if (nd.presence < 0.02f) continue;
        const double rNorm = std::abs(nd.diskW);
        if (rNorm >= 0.995) continue;
        const QPointF pt(ctr.x() + nd.diskW.real() * R, ctr.y() - nd.diskW.imag() * R);
        const double conformal = std::max(0.22, 1.0 - rNorm * rNorm);
        const double outN = clampd((double(nd.outFlux / maxOutA) * hubAWeight +
                                    double(nd.targetOutFlux / maxOutB) * hubBWeight), 0.0, 1.0);
        const double inN = clampd((double(nd.inFlux / maxInA) * hubAWeight +
                                   double(nd.targetInFlux / maxInB) * hubBWeight), 0.0, 1.0);
        const double fluxN = clampd((double(nd.totalFlux / maxTotA) * hubAWeight +
                                     double(nd.targetTotalFlux / maxTotB) * hubBWeight), 0.0, 1.0);
        const bool hov = (ni == m_hoverNodeIdx);
        const bool isPrimaryCenter = (ni == hubAIdx && (!m_swimAnimating || swimS < 0.5)) ||
                                     (ni == hubBIdx && m_swimAnimating && swimS >= 0.5);
        p->save();
        p->setOpacity(double(nd.presence));
        if (isPrimaryCenter || ni == hubAIdx || ni == hubBIdx) {
            const double cRad = isPrimaryCenter ? 8.2 : 6.2;
            p->setPen(QPen(QColor("#38BDF8"), isPrimaryCenter ? 2.0 : 1.4));
            p->setBrush(QColor("#0F172A"));
            p->drawEllipse(pt, cRad, cRad);
            p->setPen(Qt::NoPen);
            p->setBrush(QColor("#38BDF8"));
            p->drawEllipse(pt, cRad * 0.5, cRad * 0.5);
        } else {
            const double rad = hov ? 6.8 : (2.2 + 4.2 * conformal * (0.45 + 0.55 * fluxN));
            const bool outDom = (outN >= inN * 0.92);
            const QColor fillCol = (std::max(outN, inN) > 0.16)
                                       ? (outDom ? QColor("#34D399") : QColor("#F59E0B"))
                                       : nd.color;
            p->setPen(hov ? QPen(Qt::white, 1.8) : QPen(QColor(11, 13, 20, 200), 1.0));
            p->setBrush(fillCol);
            p->drawEllipse(pt, rad, rad);
        }
        p->restore();
    }

    if (xiFade > 0.02) {
        p->save();
        p->setOpacity(xiFade);
        for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
            const auto &xw = m_xiWells[static_cast<std::size_t>(wi)];
            const QPointF pt(ctr.x() + xw.diskW.real() * R, ctr.y() - xw.diskW.imag() * R);
            const bool hov = (wi == m_hoverXiIdx);
            QPolygonF dia;
            const double d = hov ? 6.5 : 5.0;
            dia << QPointF(pt.x(), pt.y() - d) << QPointF(pt.x() + d, pt.y())
                << QPointF(pt.x(), pt.y() + d) << QPointF(pt.x() - d, pt.y());
            p->setPen(QPen(QColor("#FAE8FF"), 1.4));
            p->setBrush(QColor("#C084FC"));
            p->drawPolygon(dia);
        }
        p->restore();
    }

    p->setClipRect(rect.adjusted(2, 16, -2, -16));
    if (m_showLabels) {
        // Priority label Hub A and Hub B (arriving center)
        if (hubBIdx >= 0) {
            const auto &nb = m_nodes[static_cast<std::size_t>(hubBIdx)];
            const QPointF pt(ctr.x() + nb.diskW.real() * R, ctr.y() - nb.diskW.imag() * R);
            drawDiskTag(pt, truncLabel(nb.name, 20), QColor("#38BDF8"), true, std::max(0.55, swimS));
        }
        if (hubAIdx >= 0) {
            const auto &na = m_nodes[static_cast<std::size_t>(hubAIdx)];
            const QPointF pt(ctr.x() + na.diskW.real() * R, ctr.y() - na.diskW.imag() * R);
            drawDiskTag(pt, truncLabel(na.name, 20), QColor("#38BDF8"), true, m_swimAnimating ? (1.0 - swimS) : 1.0);
        }
        if (m_hoverNodeIdx >= 0 && m_hoverNodeIdx < static_cast<int>(m_nodes.size())) {
            const auto &nd = m_nodes[static_cast<std::size_t>(m_hoverNodeIdx)];
            const QPointF pt(ctr.x() + nd.diskW.real() * R, ctr.y() - nd.diskW.imag() * R);
            drawDiskTag(pt, truncLabel(nd.name, 22), Qt::white, true, double(nd.presence));
        }
        if (xiFade > 0.12) {
            for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
                const QPointF pt(ctr.x() + m_xiWells[static_cast<std::size_t>(wi)].diskW.real() * R,
                                 ctr.y() - m_xiWells[static_cast<std::size_t>(wi)].diskW.imag() * R);
                drawDiskTag(pt, m_xiWells[static_cast<std::size_t>(wi)].label, QColor("#E879F9"), true, xiFade);
            }
        }

        // Smoothly crossfaded top flux hub labels
        std::vector<std::pair<double, int>> scoredHubs;
        scoredHubs.reserve(m_nodes.size());
        for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
            if (ni == hubAIdx || ni == hubBIdx) continue;
            const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
            if (nd.presence < 0.12f) continue;
            const double sc = (double(nd.totalFlux / maxTotA) * hubAWeight +
                               double(nd.targetTotalFlux / maxTotB) * hubBWeight) * double(nd.presence);
            if (sc > 0.08) scoredHubs.emplace_back(sc, ni);
        }
        std::sort(scoredHubs.begin(), scoredHubs.end(),
                  [](const auto &a, const auto &b) { return a.first > b.first; });
        const int nHubLbl = std::min<int>(14, static_cast<int>(scoredHubs.size()));
        for (int i = 0; i < nHubLbl; ++i) {
            const int ni = scoredHubs[static_cast<std::size_t>(i)].second;
            const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
            const QPointF pt(ctr.x() + nd.diskW.real() * R, ctr.y() - nd.diskW.imag() * R);
            const double outN = (double(nd.outFlux / maxOutA) * hubAWeight + double(nd.targetOutFlux / maxOutB) * hubBWeight);
            const double inN = (double(nd.inFlux / maxInA) * hubAWeight + double(nd.targetInFlux / maxInB) * hubBWeight);
            const QColor bCol = (outN >= inN * 0.92) ? QColor("#34D399") : QColor("#F59E0B");
            drawDiskTag(pt, truncLabel(nd.name, 18), bCol, false, double(nd.presence));
        }
    }

    p->restore();

    QFont tiny(QStringLiteral("monospace"), 7);
    p->setFont(tiny);
    p->setPen(hdrCol);
    p->drawText(QRectF(rect.left() + 8, rect.top() + 3, rect.width() - 16, 14),
                Qt::AlignLeft | Qt::AlignVCenter,
                QStringLiteral("POINCARÉ HYPERBOLIC DISK · CLICK NODE TO SWIM & MÖBIUS-CENTER"));
    p->drawText(QRectF(rect.left() + 8, rect.bottom() - 16, rect.width() - 16, 14),
                Qt::AlignCenter,
                QStringLiteral("EDGE WEIGHT = ATTRACTOR FLUX  ·  GREEN: OUTGOING (NEXT)  ·  AMBER: INCOMING  ·  VIOLET: HIDDEN ξ"));
}

void AttractorPoincareItem::paint(QPainter *painter) {
    if (!isVisible()) return;
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->fillRect(boundingRect(), m_bg);

    if (!m_built || m_nodes.empty()) {
        const bool lightTheme = m_bg.isValid() && m_bg.lightness() > 140;
        painter->setPen(lightTheme ? QColor("#334155") : QColor("#94A3B8"));
        painter->setFont(QFont(QStringLiteral("monospace"), 10));
        painter->drawText(boundingRect(), Qt::AlignCenter,
                          m_statusText.isEmpty()
                              ? QStringLiteral("Load an SAE or Wiki pack to inspect 3D Attractor Flow + Poincaré Disk.")
                              : m_statusText);
        return;
    }

    QRectF leftRect, rightRect, divRect;
    computePaneRects(leftRect, rightRect, divRect);

    paintPhasePortrait(painter, leftRect);
    paintPoincareDisk(painter, rightRect);

    const bool lightTheme = m_bg.isValid() && m_bg.lightness() > 140;
    const double mx = divRect.center().x();
    painter->setPen(QPen(m_draggingDivider ? m_accent : (lightTheme ? QColor(15, 23, 42, 65) : QColor(255, 255, 255, 42)),
                         m_draggingDivider ? 2.0 : 1.0));
    painter->drawLine(QPointF(mx, divRect.top() + 18), QPointF(mx, divRect.bottom() - 18));
    painter->setPen(Qt::NoPen);
    painter->setBrush(m_draggingDivider ? m_accent : (lightTheme ? QColor(51, 65, 85, 160) : QColor(148, 163, 184, 140)));
    for (int k = -1; k <= 1; ++k) {
        painter->drawEllipse(QPointF(mx, divRect.center().y() + k * 6.0), 1.6, 1.6);
    }
}

void AttractorPoincareItem::updateHoverAt(const QPointF &pos) {
    if (!m_built || m_nodes.empty()) return;
    QRectF leftRect, rightRect, divRect;
    computePaneRects(leftRect, rightRect, divRect);

    int nextNode = -1;
    int nextXi = -1;
    bool inDisk = false;

    if (leftRect.contains(pos)) {
        double bestD = 18.0;
        for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
            const QPointF pt = project3DToScreen(m_xiWells[static_cast<std::size_t>(wi)].px,
                                                 m_xiWells[static_cast<std::size_t>(wi)].py,
                                                 m_xiWells[static_cast<std::size_t>(wi)].pz, leftRect);
            const double d = std::hypot(pt.x() - pos.x(), pt.y() - pos.y());
            if (d < bestD) { bestD = d; nextXi = wi; nextNode = -1; }
        }
        for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
            const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
            if (nd.presence < 0.2f) continue;
            const QPointF pt = project3DToScreen(nd.px, nd.py, nd.pz, leftRect);
            const double d = std::hypot(pt.x() - pos.x(), pt.y() - pos.y());
            if (d < bestD) { bestD = d; nextNode = ni; nextXi = -1; }
        }
    } else if (rightRect.contains(pos)) {
        inDisk = true;
        double R = 100.0;
        const QPointF ctr = diskToScreen({0.0, 0.0}, rightRect, R);
        double bestD = 18.0;
        for (int wi = 0; wi < static_cast<int>(m_xiWells.size()); ++wi) {
            const QPointF pt(ctr.x() + m_xiWells[static_cast<std::size_t>(wi)].diskW.real() * R,
                             ctr.y() - m_xiWells[static_cast<std::size_t>(wi)].diskW.imag() * R);
            const double d = std::hypot(pt.x() - pos.x(), pt.y() - pos.y());
            if (d < bestD) { bestD = d; nextXi = wi; nextNode = -1; }
        }
        for (int ni = 0; ni < static_cast<int>(m_nodes.size()); ++ni) {
            const auto &nd = m_nodes[static_cast<std::size_t>(ni)];
            if (nd.presence < 0.2f) continue;
            const QPointF pt(ctr.x() + nd.diskW.real() * R, ctr.y() - nd.diskW.imag() * R);
            const double d = std::hypot(pt.x() - pos.x(), pt.y() - pos.y());
            if (d < bestD) { bestD = d; nextNode = ni; nextXi = -1; }
        }
    }

    QString nextHover;
    if (nextXi >= 0) {
        const auto &xw = m_xiWells[static_cast<std::size_t>(nextXi)];
        nextHover = QStringLiteral("%1  ·  Hidden ξ %2%  ·  Stability %3  ·  Flux %4")
                        .arg(xw.label)
                        .arg(int(std::round(xw.xiScore * 100.f)))
                        .arg(xw.stability, 0, 'f', 2)
                        .arg(xw.flux, 0, 'f', 2);
    } else if (nextNode >= 0) {
        const auto &nd = m_nodes[static_cast<std::size_t>(nextNode)];
        if (nd.isCenter) {
            nextHover = QStringLiteral("CENTER: %1 (%2)  ·  Out Flux %3  ·  In Flux %4  ·  Double-click to open Concept Brane")
                            .arg(nd.fullName.isEmpty() ? nd.name : nd.fullName, nd.domain)
                            .arg(m_totalOutFlux, 0, 'f', 2)
                            .arg(m_totalInFlux, 0, 'f', 2);
        } else {
            nextHover = QStringLiteral("%1 (%2)  ·  cos %3  ·  Out Flux %4  ·  In Flux %5  ·  %6")
                            .arg(nd.fullName.isEmpty() ? nd.name : nd.fullName, nd.domain)
                            .arg(nd.cosSim, 0, 'f', 3)
                            .arg(nd.outFlux, 0, 'f', 2)
                            .arg(nd.inFlux, 0, 'f', 2)
                            .arg(inDisk ? QStringLiteral("Click to 3D-swim & Möbius-center")
                                        : QStringLiteral("Double-click to 3D-swim here · Drag to orbit"));
        }
    }

    if (nextNode != m_hoverNodeIdx || nextXi != m_hoverXiIdx || nextHover != m_hoverText || inDisk != m_hoverInDisk) {
        m_hoverNodeIdx = nextNode;
        m_hoverXiIdx = nextXi;
        m_hoverInDisk = inDisk;
        m_hoverText = nextHover;
        emit hoverChanged();
        update();
    }
}

void AttractorPoincareItem::hoverMoveEvent(QHoverEvent *event) {
    updateHoverAt(event->position());
    event->accept();
}

void AttractorPoincareItem::hoverLeaveEvent(QHoverEvent *event) {
    if (m_hoverNodeIdx >= 0 || m_hoverXiIdx >= 0 || !m_hoverText.isEmpty()) {
        m_hoverNodeIdx = -1;
        m_hoverXiIdx = -1;
        m_hoverText.clear();
        emit hoverChanged();
        update();
    }
    event->accept();
}

void AttractorPoincareItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::RightButton) {
        goBack();
        event->accept();
        return;
    }
    QRectF leftRect, rightRect, divRect;
    computePaneRects(leftRect, rightRect, divRect);
    if (divRect.adjusted(-4, 0, 4, 0).contains(event->position())) {
        m_draggingDivider = true;
        update();
        event->accept();
        return;
    }
    updateHoverAt(event->position());
    if (m_hoverInDisk && m_hoverNodeIdx >= 0 && m_hoverNodeIdx < static_cast<int>(m_nodes.size())) {
        const int cid = m_nodes[static_cast<std::size_t>(m_hoverNodeIdx)].conceptId;
        if (cid != m_focalId) focusConcept(cid, true);
    } else if (m_view3D && leftRect.contains(event->position())) {
        m_draggingOrbit = true;
        m_dragStartPos = event->position();
        m_dragStartYaw = m_camYaw;
        m_dragStartPitch = m_camPitch;
    }
    event->accept();
}

void AttractorPoincareItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_draggingDivider) {
        const double avail = std::max(40.0, width() - 28.0);
        setSplitRatio((event->position().x() - 10.0) / avail);
        event->accept();
        return;
    }
    if (m_draggingOrbit) {
        const QPointF d = event->position() - m_dragStartPos;
        m_camYaw = m_dragStartYaw + d.x() * 0.0065;
        m_camPitch = clampd(m_dragStartPitch + d.y() * 0.0055, -0.82, 0.82);
        update();
        event->accept();
        return;
    }
    updateHoverAt(event->position());
    event->accept();
}

void AttractorPoincareItem::mouseReleaseEvent(QMouseEvent *event) {
    if (m_draggingDivider) {
        m_draggingDivider = false;
        update();
    }
    if (m_draggingOrbit) {
        m_draggingOrbit = false;
    }
    event->accept();
}

void AttractorPoincareItem::mouseDoubleClickEvent(QMouseEvent *event) {
    QRectF leftRect, rightRect, divRect;
    computePaneRects(leftRect, rightRect, divRect);
    if (divRect.adjusted(-4, 0, 4, 0).contains(event->position())) {
        setSplitRatio(0.52);
        event->accept();
        return;
    }
    updateHoverAt(event->position());
    if (m_hoverNodeIdx >= 0 && m_hoverNodeIdx < static_cast<int>(m_nodes.size())) {
        const int cid = m_nodes[static_cast<std::size_t>(m_hoverNodeIdx)].conceptId;
        if (cid == m_focalId) emit openInConceptBraneRequested(m_focalId);
        else focusConcept(cid, true);
    } else if (m_view3D && leftRect.contains(event->position())) {
        resetCamera();
    }
    event->accept();
}

void AttractorPoincareItem::wheelEvent(QWheelEvent *event) {
    QRectF leftRect, rightRect, divRect;
    computePaneRects(leftRect, rightRect, divRect);
    if (leftRect.contains(event->position())) {
        const double dy = double(event->angleDelta().y());
        if (std::abs(dy) > 0.1) {
            // Scroll down = zoom OUT (wider macro-archipelago); scroll up = zoom IN (tighter focal basin)
            const double factor = (dy < 0.0) ? 1.14 : (1.0 / 1.14);
            setFieldZoom(m_fieldZoom * factor);
        }
        event->accept();
        return;
    }
    event->ignore();
}

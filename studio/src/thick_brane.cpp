#include "thick_brane.h"
#include "autobrane_flight.h"
#include "xenobrane_studio.h"

#include <QCursor>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QUrl>
#include <QUrlQuery>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Autobrane Thick-Brane semantic palette (matches Daylight Stone & Obsidian Dark cleanly)
inline QColor colXeno(bool light)      { return light ? QColor(QStringLiteral("#4D7C0F")) : QColor(QStringLiteral("#84CC16")); }
inline QColor colOpLift(bool light)    { return light ? QColor(QStringLiteral("#B45309")) : QColor(QStringLiteral("#F59E0B")); }
inline QColor colDense(bool light)     { return light ? QColor(QStringLiteral("#0E7490")) : QColor(QStringLiteral("#22D3EE")); }
inline QColor colCrust(bool light)     { return light ? QColor(QStringLiteral("#7C3AED")) : QColor(QStringLiteral("#A855F7")); }
inline QColor colDamped(bool light)    { return light ? QColor(QStringLiteral("#1D4ED8")) : QColor(QStringLiteral("#3B82F6")); }
inline QColor colMachinery(bool light) { return light ? QColor(QStringLiteral("#475569")) : QColor(QStringLiteral("#64748B")); }
inline QColor colSink(bool light)      { return light ? QColor(QStringLiteral("#4338CA")) : QColor(QStringLiteral("#6366F1")); }
inline QColor colPotemkin(bool light)  { return light ? QColor(QStringLiteral("#BE123C")) : QColor(QStringLiteral("#F43F5E")); }

inline QColor colorForKind(const QString &kind, bool light) {
    if (kind == QLatin1String("xeno"))      return colXeno(light);
    if (kind == QLatin1String("opLift"))    return colOpLift(light);
    if (kind == QLatin1String("denseBulk")) return colDense(light);
    if (kind == QLatin1String("damped"))    return colDamped(light);
    if (kind == QLatin1String("machinery")) return colMachinery(light);
    if (kind == QLatin1String("sink"))      return colSink(light);
    if (kind == QLatin1String("ghost"))     return colPotemkin(light);
    return colCrust(light);
}

inline double dotF32(const float *a, const float *b, int n) {
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += double(a[i]) * double(b[i]);
    return acc;
}

inline double normSqF32(const float *a, int n) {
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = std::isfinite(a[i]) ? double(a[i]) : 0.0;
        acc += v * v;
    }
    return acc;
}

// Exact symmetric Jacobi eigendecomposition for an N x N PSD Gram matrix (N <= 64):
// returns spectral entropy eRank and optionally fills normalized 2D intrinsic PCA coordinates [N].
float computeGramERankAndTop2(const std::vector<std::vector<float>> &vecs,
                              std::vector<QPointF> *outTop2 = nullptr) {
    const int n = static_cast<int>(vecs.size());
    if (outTop2) outTop2->assign(static_cast<std::size_t>(n), QPointF(0.0, 0.0));
    if (n <= 1) return float(n);
    const int H = static_cast<int>(vecs[0].size());
    if (H <= 0) return 0.f;

    std::vector<double> G(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    std::vector<double> V(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) V[static_cast<std::size_t>(i) * n + i] = 1.0;

    double tr = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            const double d = dotF32(vecs[static_cast<std::size_t>(i)].data(),
                                    vecs[static_cast<std::size_t>(j)].data(), H);
            G[static_cast<std::size_t>(i) * n + j] = d;
            G[static_cast<std::size_t>(j) * n + i] = d;
        }
        tr += G[static_cast<std::size_t>(i) * n + i];
    }
    if (tr <= 1e-12) return 0.f;

    for (int sweep = 0; sweep < 28; ++sweep) {
        double maxOff = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = G[static_cast<std::size_t>(p) * n + q];
                maxOff = std::max(maxOff, std::abs(apq));
                if (std::abs(apq) < 1e-12 * tr) continue;
                const double app = G[static_cast<std::size_t>(p) * n + p];
                const double aqq = G[static_cast<std::size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                G[static_cast<std::size_t>(p) * n + p] = app - t * apq;
                G[static_cast<std::size_t>(q) * n + q] = aqq + t * apq;
                G[static_cast<std::size_t>(p) * n + q] = 0.0;
                G[static_cast<std::size_t>(q) * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = G[static_cast<std::size_t>(r) * n + p];
                    const double arq = G[static_cast<std::size_t>(r) * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    G[static_cast<std::size_t>(r) * n + p] = nrp;
                    G[static_cast<std::size_t>(p) * n + r] = nrp;
                    G[static_cast<std::size_t>(r) * n + q] = nrq;
                    G[static_cast<std::size_t>(q) * n + r] = nrq;
                }
                if (outTop2) {
                    for (int r = 0; r < n; ++r) {
                        const double vrp = V[static_cast<std::size_t>(r) * n + p];
                        const double vrq = V[static_cast<std::size_t>(r) * n + q];
                        V[static_cast<std::size_t>(r) * n + p] = c * vrp - s * vrq;
                        V[static_cast<std::size_t>(r) * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        if (maxOff < 1e-10 * tr) break;
    }

    double sumPos = 0.0;
    std::vector<std::pair<double, int>> evalIdx;
    evalIdx.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double ev = G[static_cast<std::size_t>(i) * n + i];
        if (ev > 1e-12 * tr) {
            evalIdx.emplace_back(ev, i);
            sumPos += ev;
        }
    }
    if (sumPos <= 1e-12) return 0.f;

    if (outTop2 && !evalIdx.empty()) {
        std::sort(evalIdx.begin(), evalIdx.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });
        const int c0 = evalIdx[0].second;
        const double s0 = std::sqrt(std::max(0.0, evalIdx[0].first));
        const int c1 = (evalIdx.size() > 1) ? evalIdx[1].second : -1;
        const double s1 = (evalIdx.size() > 1) ? std::sqrt(std::max(0.0, evalIdx[1].first)) : 0.0;
        double maxAbsX = 1e-6, maxAbsY = 1e-6;
        for (int i = 0; i < n; ++i) {
            const double px = V[static_cast<std::size_t>(i) * n + c0] * s0;
            const double py = (c1 >= 0) ? (V[static_cast<std::size_t>(i) * n + c1] * s1) : 0.0;
            (*outTop2)[static_cast<std::size_t>(i)] = QPointF(px, py);
            maxAbsX = std::max(maxAbsX, std::abs(px));
            maxAbsY = std::max(maxAbsY, std::abs(py));
        }
        for (int i = 0; i < n; ++i) {
            auto &pt = (*outTop2)[static_cast<std::size_t>(i)];
            pt.setX(std::clamp(pt.x() / maxAbsX, -1.0, 1.0) * 0.86);
            pt.setY(std::clamp(pt.y() / maxAbsY, -1.0, 1.0) * 0.86);
        }
    }

    double ent = 0.0;
    for (const auto &[ev, _] : evalIdx) {
        const double p = ev / sumPos;
        if (p > 1e-15) ent -= p * std::log(p);
    }
    return float(std::exp(ent));
}

// Live privileged sink detector matching NonverbalEngine::detect_privileged_dims:
// E_d > 12 * median(E) AND E_d / sum(E) > 0.015
void detectLivePrivilegedDims(const std::vector<ThickStepRaw> &steps, int H,
                              std::vector<int> &outDims,
                              std::vector<ThickPrivilegedDim> &outInfo) {
    outDims.clear();
    outInfo.clear();
    if (H <= 0) return;

    std::vector<double> coordE(static_cast<std::size_t>(H), 0.0);
    int count = 0;
    for (const auto &st : steps) {
        if (!st.hasRawH || static_cast<int>(st.hPerp.size()) != H) continue;
        for (int i = 0; i < H; ++i) {
            const double v = double(st.hPerp[static_cast<std::size_t>(i)]);
            coordE[static_cast<std::size_t>(i)] += v * v;
        }
        ++count;
    }
    if (count == 0) return;

    double totalE = 0.0;
    for (double &e : coordE) {
        e /= double(count);
        totalE += e;
    }
    if (totalE <= 1e-12) return;

    std::vector<double> sorted = coordE;
    std::nth_element(sorted.begin(), sorted.begin() + H / 2, sorted.end());
    const double medE = std::max(1e-12, sorted[static_cast<std::size_t>(H / 2)]);

    for (int i = 0; i < H; ++i) {
        const double share = coordE[static_cast<std::size_t>(i)] / totalE;
        const double ratio = coordE[static_cast<std::size_t>(i)] / medE;
        if (ratio > 12.0 && share > 0.015) {
            outInfo.push_back(ThickPrivilegedDim{i, float(share), float(ratio)});
        }
    }
    std::sort(outInfo.begin(), outInfo.end(), [](const ThickPrivilegedDim &a, const ThickPrivilegedDim &b) {
        return a.energyShare > b.energyShare;
    });
    if (outInfo.size() > 16) outInfo.resize(16);
    outDims.reserve(outInfo.size());
    for (const auto &p : outInfo) outDims.push_back(p.dim);
    std::sort(outDims.begin(), outDims.end());
}

inline QVariantMap metricRow(const QString &label, const QString &value) {
    QVariantMap m;
    m.insert(QStringLiteral("label"), label);
    m.insert(QStringLiteral("value"), value);
    return m;
}

inline bool isLikelyFunctionToken(const QString &tok) {
    const QString t = tok.trimmed().toLower();
    if (t.isEmpty()) return true;
    if (t.size() == 1 && !t[0].isLetterOrNumber()) return true;
    static const QStringList kFunc = {
        QStringLiteral("the"), QStringLiteral("a"), QStringLiteral("an"),
        QStringLiteral("of"), QStringLiteral("to"), QStringLiteral("in"),
        QStringLiteral("on"), QStringLiteral("for"), QStringLiteral("with"),
        QStringLiteral("and"), QStringLiteral("or"), QStringLiteral("is"),
        QStringLiteral("are"), QStringLiteral("was"), QStringLiteral("be"),
        QStringLiteral("that"), QStringLiteral("this"), QStringLiteral("by"),
        QStringLiteral("as"), QStringLiteral("at"), QStringLiteral("from"),
        QStringLiteral("it"), QStringLiteral("its"), QStringLiteral("like"),
    };
    return kFunc.contains(t);
}

}  // namespace

// ── ThickBraneItem ────────────────────────────────────────────────────────────────────────────────

ThickBraneItem::ThickBraneItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);

    m_animTimer.setInterval(16);
    connect(&m_animTimer, &QTimer::timeout, this, [this]() {
        bool dirty = false;
        const float dt = 0.016f;
        m_pulseT += dt;

        const float diff = m_wrapTarget - m_wrapAmt;
        if (std::abs(diff) > 0.002f) {
            m_wrapAmt += diff * 0.16f;
            dirty = true;
        } else if (m_wrapAmt != m_wrapTarget) {
            m_wrapAmt = m_wrapTarget;
            dirty = true;
        }
        if (m_autoSpin && !m_dragging) {
            m_yaw += 0.007f;
            dirty = true;
        }
        if (m_playingFlight && !m_snap.steps.empty()) {
            m_playAccumSec += dt;
            if (m_playAccumSec >= 1.15f) {
                m_playAccumSec = 0.f;
                const int nextIdx = (m_activeTokenIdx + 1) % static_cast<int>(m_snap.steps.size());
                setActiveTokenIdx(nextIdx);
            }
            dirty = true;
        }
        if (m_dispMorphing && stepDisplayGrids(dt)) {
            dirty = true;
            emit sliceRedrawRequested();
        }
        if (dirty) update();
        else if (!m_playingFlight && !m_autoSpin && !m_dispMorphing) m_animTimer.stop();
    });

    m_syncDebounce.setSingleShot(true);
    m_syncDebounce.setInterval(50);
    connect(&m_syncDebounce, &QTimer::timeout, this, &ThickBraneItem::refreshFromSource);
}

ThickBraneItem::~ThickBraneItem() {
    if (auto *old = m_libReply.data()) {
        m_libReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }
}

void ThickBraneItem::ensureAnimTimer() {
    if (!m_animTimer.isActive()) m_animTimer.start();
}

double ThickBraneItem::effectiveSmoothing() const {
    if (m_source) {
        const QVariant v = m_source->property("temporalSmoothing");
        if (v.isValid()) return std::clamp(v.toDouble(), 0.0, 1.0);
    }
    return 0.45;
}

void ThickBraneItem::syncDisplayGrids(bool snapImmediate) {
    const bool sizeMatch =
        m_dispGridsValid &&
        m_dispCrustGrid.size() == m_snap.crustGrid.size() &&
        m_dispUpperGrid.size() == m_upperGrid.size() &&
        m_dispLowerGrid.size() == m_lowerGrid.size();
    if (snapImmediate || !sizeMatch || effectiveSmoothing() <= 0.001) {
        m_dispCrustGrid = m_snap.crustGrid;
        m_dispUpperGrid = m_upperGrid;
        m_dispLowerGrid = m_lowerGrid;
        m_dispGridsValid = !m_snap.crustGrid.empty() && !m_upperGrid.empty() && !m_lowerGrid.empty();
        m_dispMorphing = false;
        return;
    }
    m_dispMorphing = true;
    stepDisplayGrids(0.016f);
    if (m_dispMorphing) ensureAnimTimer();
}

bool ThickBraneItem::stepDisplayGrids(float dt) {
    if (!m_dispMorphing || !m_dispGridsValid) return false;
    const double s = effectiveSmoothing();
    if (s <= 0.001 ||
        m_dispCrustGrid.size() != m_snap.crustGrid.size() ||
        m_dispUpperGrid.size() != m_upperGrid.size() ||
        m_dispLowerGrid.size() != m_lowerGrid.size()) {
        syncDisplayGrids(true);
        return true;
    }

    const double tau = 0.016 + 0.074 * s * s;
    const float alpha = float(1.0 - std::exp(-std::max(0.001, double(dt)) / tau));
    float maxDiff = 0.f;
    auto blendVec = [&](std::vector<float> &cur, const std::vector<float> &tgt) {
        const std::size_t n = std::min(cur.size(), tgt.size());
        for (std::size_t i = 0; i < n; ++i) {
            const float d = tgt[i] - cur[i];
            maxDiff = std::max(maxDiff, std::abs(d));
            cur[i] += d * alpha;
        }
    };
    blendVec(m_dispCrustGrid, m_snap.crustGrid);
    blendVec(m_dispUpperGrid, m_upperGrid);
    blendVec(m_dispLowerGrid, m_lowerGrid);

    if (maxDiff < 8e-4f) {
        m_dispCrustGrid = m_snap.crustGrid;
        m_dispUpperGrid = m_upperGrid;
        m_dispLowerGrid = m_lowerGrid;
        m_dispMorphing = false;
    }
    return true;
}

bool ThickBraneItem::isLightPalette() const {
    return (0.299 * m_bg.redF() + 0.587 * m_bg.greenF() + 0.114 * m_bg.blueF()) > 0.52;
}

void ThickBraneItem::setSource(QObject *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(src)) {
        connect(ab, &AutobraneFlightItem::packChanged, this, [this]() {
            if (isVisible()) refreshFromSource();
        });
        connect(ab, &AutobraneFlightItem::flightChanged, this, [this]() {
            if (isVisible() && !m_syncDebounce.isActive()) m_syncDebounce.start();
        });
        connect(ab, &AutobraneFlightItem::liveMapperStepArrived, this, [this](int, bool) {
            if (isVisible() && !m_syncDebounce.isActive()) m_syncDebounce.start();
        });
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(src)) {
        connect(xb, &XenobraneStudioItem::bundleChanged, this, [this]() {
            if (isVisible()) refreshFromSource();
        });
        connect(xb, &XenobraneStudioItem::flightChanged, this, [this]() {
            if (isVisible() && !m_syncDebounce.isActive()) m_syncDebounce.start();
        });
    }
    emit sourceChanged();
    if (isVisible()) refreshFromSource();
}

void ThickBraneItem::setApiBaseUrl(const QString &url) {
    if (m_apiBaseUrl == url) return;
    m_apiBaseUrl = url;
    emit apiChanged();
}

void ThickBraneItem::setModelKey(const QString &key) {
    if (m_modelKey == key) return;
    m_modelKey = key;
    m_loadedLibModel.clear();
    emit apiChanged();
    if (isVisible() && m_modelLoaded && !m_modelKey.isEmpty() && !m_apiBaseUrl.isEmpty()) {
        fetchLibraryDirections();
    }
}

void ThickBraneItem::setModelLoaded(bool loaded) {
    if (m_modelLoaded == loaded) return;
    m_modelLoaded = loaded;
    emit apiChanged();
    if (isVisible() && loaded && m_loadedLibModel != m_modelKey && !m_modelKey.isEmpty()) {
        fetchLibraryDirections();
    }
}

void ThickBraneItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit styleChanged();
    update();
}

void ThickBraneItem::setBgColor(const QColor &c) {
    if (m_bg == c) return;
    m_bg = c;
    emit styleChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setWrapGlobe(bool v) {
    const float t = v ? 1.f : 0.f;
    if (std::abs(m_wrapTarget - t) < 1e-4f) return;
    m_wrapTarget = t;
    ensureAnimTimer();
    emit viewChanged();
    update();
}

void ThickBraneItem::toggleWrapGlobe() {
    setWrapGlobe(!wrapGlobe());
}

void ThickBraneItem::setBulkLayout(const QString &mode) {
    const QString norm = (mode == QLatin1String("bulk_pca")) ? QStringLiteral("bulk_pca") : QStringLiteral("crust");
    if (m_bulkLayout == norm) return;
    m_bulkLayout = norm;
    rebuildBulkCoordsAndFields();
    rebuildNodesAndVerdict();
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setShowUpper(bool v) {
    if (m_showUpper == v) return;
    m_showUpper = v;
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setShowCrust(bool v) {
    if (m_showCrust == v) return;
    m_showCrust = v;
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setShowLower(bool v) {
    if (m_showLower == v) return;
    m_showLower = v;
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setShowSlicePlane(bool v) {
    if (m_showSlicePlane == v) return;
    m_showSlicePlane = v;
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setSlicePos(double v) {
    const float clamped = std::clamp(float(v), -0.85f, 0.85f);
    if (std::abs(clamped - m_slicePos) < 1e-4f) return;
    m_slicePos = clamped;
    emit viewChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setAutoSpin(bool v) {
    if (m_autoSpin == v) return;
    m_autoSpin = v;
    if (m_autoSpin) ensureAnimTimer();
    emit viewChanged();
}

void ThickBraneItem::togglePlayFlight() {
    m_playingFlight = !m_playingFlight;
    m_playAccumSec = 0.f;
    if (m_playingFlight) ensureAnimTimer();
    emit viewChanged();
}

void ThickBraneItem::setCameraPreset(const QString &preset) {
    if (preset == QLatin1String("side")) {
        m_yaw = 0.0f;
        m_pitch = 0.05f;
        m_zoom = 1.06f;
    } else if (preset == QLatin1String("top")) {
        m_yaw = 0.0f;
        m_pitch = 1.38f;
        m_zoom = 1.0f;
    } else if (preset == QLatin1String("under")) {
        m_yaw = -0.45f;
        m_pitch = -0.48f;
        m_zoom = 1.02f;
    } else {
        m_yaw = -0.58f;
        m_pitch = 0.42f;
        m_zoom = 1.0f;
    }
    update();
}

void ThickBraneItem::resetCamera() {
    setCameraPreset(QStringLiteral("iso"));
}

QString ThickBraneItem::activeDepthLabel() const {
    if (m_depthIndex >= 0 && m_depthIndex < m_snap.tapLabels.size()) {
        return m_snap.tapLabels[m_depthIndex];
    }
    return m_snap.numTaps > 0 ? QString("Tap %1/%2").arg(m_depthIndex + 1).arg(m_snap.numTaps)
                              : QStringLiteral("Tap —");
}

QString ThickBraneItem::activeTokenLabel() const {
    if (m_activeTokenIdx >= 0 && m_activeTokenIdx < static_cast<int>(m_snap.steps.size())) {
        const auto &st = m_snap.steps[static_cast<std::size_t>(m_activeTokenIdx)];
        const QString clean = st.tokText.simplified();
        return QString("t%1 “%2” · y = %3%4")
            .arg(st.stepIdx)
            .arg(clean.isEmpty() ? QStringLiteral("·") : clean)
            .arg(m_activeSplit.altitudeY >= 0.f ? QStringLiteral("+") : QString())
            .arg(double(m_activeSplit.altitudeY), 0, 'f', 2);
    }
    return QStringLiteral("No active token");
}

const ThickStepRaw *ThickBraneItem::activeRawStep() const {
    if (m_activeTokenIdx >= 0 && m_activeTokenIdx < static_cast<int>(m_snap.steps.size())) {
        return &m_snap.steps[static_cast<std::size_t>(m_activeTokenIdx)];
    }
    return nullptr;
}

void ThickBraneItem::setActiveTokenIdx(int idx) {
    if (m_snap.steps.empty()) return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_snap.steps.size()) - 1);
    if (clamped == m_activeTokenIdx && !m_splits.empty()) return;
    m_activeTokenIdx = clamped;
    if (m_activeTokenIdx < static_cast<int>(m_splits.size())) {
        m_activeSplit = m_splits[static_cast<std::size_t>(m_activeTokenIdx)];
    }
    // Keep the parent Autobrane/Xenobrane bottom token ribbon and 120x60 crust mountains locked in sync.
    if (!m_syncingFromSource && m_source) {
        const int globalStepIdx = m_snap.steps[static_cast<std::size_t>(m_activeTokenIdx)].stepIdx;
        m_syncingFromSource = true;
        if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
            ab->jumpToToken(globalStepIdx);
            const auto fresh = ab->extractThickBraneSnapshot(m_depthIndex, 64);
            if (fresh.valid && fresh.crustGrid.size() == m_snap.crustGrid.size()) {
                m_snap.crustGrid = fresh.crustGrid;
            }
        } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
            xb->jumpToToken(globalStepIdx);
            const auto fresh = xb->extractThickBraneSnapshot(m_depthIndex, 64);
            if (fresh.valid && fresh.crustGrid.size() == m_snap.crustGrid.size()) {
                m_snap.crustGrid = fresh.crustGrid;
            }
        }
        m_syncingFromSource = false;
    }
    rebuildNodesAndVerdict();
    rebuildBulkCoordsAndFields();
    emit telemetryChanged();
    update();
    emit sliceRedrawRequested();
}

void ThickBraneItem::setDepthIndex(int idx) {
    if (m_snap.numTaps <= 0) return;
    const int clamped = std::clamp(idx, 0, m_snap.numTaps - 1);
    if (clamped == m_depthIndex) return;
    m_depthIndex = clamped;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        ab->setDepthT(double(clamped));
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        xb->setDepthT(double(clamped));
    }
    refreshFromSource();
}

void ThickBraneItem::refreshFromSource() {
    if (m_syncingFromSource) return;
    m_syncingFromSource = true;
    ThickBraneSnapshot snap;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        snap = ab->extractThickBraneSnapshot(-1, 64);
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        snap = xb->extractThickBraneSnapshot(-1, 64);
    }
    if (!snap.valid) {
        m_snap = ThickBraneSnapshot{};
        m_splits.clear();
        m_nodes.clear();
        m_sheafTears.clear();
        m_tokenList.clear();
        m_dispCrustGrid.clear();
        m_dispUpperGrid.clear();
        m_dispLowerGrid.clear();
        m_dispGridsValid = false;
        m_dispMorphing = false;
        m_activeSplit = ThickEnergySplit{};
        m_statusText = tr("Load an Autobrane pack or generate tokens to inspect Thick Brane occupancy.");
        m_syncingFromSource = false;
        emit telemetryChanged();
        update();
        emit sliceRedrawRequested();
        return;
    }

    m_snap = std::move(snap);
    m_depthIndex = m_snap.activeTapIdx;
    m_activeTokenIdx = std::clamp(m_snap.activeTokenIdx, 0, std::max(0, static_cast<int>(m_snap.steps.size()) - 1));

    // Refresh Living Concept Library directions if model changed and item is visible
    const QString effectiveModel = m_modelKey.isEmpty() ? m_snap.modelKey : m_modelKey;
    if (isVisible() && m_modelLoaded && !effectiveModel.isEmpty() &&
        effectiveModel != m_loadedLibModel && !m_apiBaseUrl.isEmpty() && !m_snap.isPreview) {
        fetchLibraryDirections();
    }

    recomputeAllSteps();
    m_syncingFromSource = false;
}

void ThickBraneItem::setSnapshotDirect(const ThickBraneSnapshot &snap) {
    if (m_snap.modelKey != snap.modelKey || !snap.valid) {
        m_dispGridsValid = false;
        m_dispMorphing = false;
    }
    m_snap = snap;
    m_depthIndex = m_snap.activeTapIdx;
    m_activeTokenIdx = std::clamp(m_snap.activeTokenIdx, 0, std::max(0, static_cast<int>(m_snap.steps.size()) - 1));
    recomputeAllSteps();
}

void ThickBraneItem::setLibraryDirect(const std::vector<ThickLibraryAtom> &atoms,
                                      const std::vector<ThickPrivilegedDim> &privDims) {
    m_atoms = atoms;
    m_libPrivDims = privDims;
    emit libraryChanged();
    if (m_snap.valid) recomputeAllSteps();
}

void ThickBraneItem::fetchLibraryDirections() {
    const QString targetModel = m_modelKey.isEmpty() ? m_snap.modelKey : m_modelKey;
    if (targetModel.isEmpty() || m_apiBaseUrl.isEmpty()) return;
    if (auto *old = m_libReply.data()) {
        m_libReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    QUrl url(m_apiBaseUrl + QStringLiteral("/v1/concepts/library"));
    QUrlQuery q;
    q.addQueryItem(QStringLiteral("model"), targetModel);
    q.addQueryItem(QStringLiteral("include_directions"), QStringLiteral("1"));
    url.setQuery(q);

    QNetworkRequest req(url);
    req.setTransferTimeout(6000);
    QPointer<QNetworkReply> replyPtr = m_nam.get(req);
    m_libReply = replyPtr;
    emit libraryChanged();

    connect(replyPtr, &QNetworkReply::finished, this, [this, targetModel, replyPtr]() {
        auto *reply = replyPtr.data();
        if (m_libReply == replyPtr) m_libReply = nullptr;
        if (!reply) {
            emit libraryChanged();
            return;
        }
        const bool ok = (reply->error() == QNetworkReply::NoError);
        const QByteArray payload = (ok && reply->isOpen()) ? reply->readAll() : QByteArray();
        reply->deleteLater();
        if (!ok || payload.isEmpty()) {
            emit libraryChanged();
            return;
        }

        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (!doc.isObject()) {
            emit libraryChanged();
            return;
        }
        const QJsonObject obj = doc.object();
        std::vector<ThickPrivilegedDim> privs;
        for (const auto &pv : obj.value(QStringLiteral("privileged_dims")).toArray()) {
            const QJsonObject po = pv.toObject();
            privs.push_back(ThickPrivilegedDim{
                po.value(QStringLiteral("dim")).toInt(),
                float(po.value(QStringLiteral("energy_share")).toDouble()),
                float(po.value(QStringLiteral("median_ratio")).toDouble()),
            });
        }

        std::vector<ThickLibraryAtom> loadedAtoms;
        auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
        for (const auto &av : obj.value(QStringLiteral("atoms")).toArray()) {
            const QJsonObject ao = av.toObject();
            const QJsonArray dirArr = ao.value(QStringLiteral("direction")).toArray();
            if (dirArr.isEmpty()) continue;

            ThickLibraryAtom a;
            a.atomId = ao.value(QStringLiteral("atom_id")).toString();
            a.status = ao.value(QStringLiteral("status")).toString(QStringLiteral("candidate")).toLower();
            a.label = ao.value(QStringLiteral("label")).toString();
            a.peakLayer = ao.value(QStringLiteral("peak_layer")).toInt();
            a.firingCount = ao.value(QStringLiteral("firing_count")).toInt();
            a.firingFreq = float(ao.value(QStringLiteral("firing_freq")).toDouble());
            a.heldoutAuroc = float(ao.value(QStringLiteral("heldout_auroc")).toDouble(-1.0));
            a.shuffledAuroc = float(ao.value(QStringLiteral("shuffled_control_auroc")).toDouble(-1.0));
            a.causalVerified = ao.value(QStringLiteral("causal_verified")).toBool(false);
            a.causalRatio = float(ao.value(QStringLiteral("causal_ratio")).toDouble(0.0));
            a.outOfBraneRatio = float(ao.value(QStringLiteral("out_of_brane_ratio")).toDouble(-1.0));
            const QJsonArray nearArr = ao.value(QStringLiteral("nearest_xeno_concepts")).toArray();
            if (!nearArr.isEmpty()) a.nearestConcept = nearArr.first().toString();

            a.direction.resize(static_cast<std::size_t>(dirArr.size()));
            double n2 = 0.0;
            for (int i = 0; i < dirArr.size(); ++i) {
                const float v = float(dirArr[i].toDouble());
                a.direction[static_cast<std::size_t>(i)] = v;
                n2 += double(v) * double(v);
            }
            if (n2 < 1e-12) continue;
            const float invN = float(1.0 / std::sqrt(n2));
            for (float &v : a.direction) v *= invN;

            if (ab) {
                float lon = 0.f, lat = 0.f, oob = -1.f;
                QString nearC;
                if (ab->projectUnitHToBraneLonLat(a.direction.data(), static_cast<int>(a.direction.size()),
                                                  m_depthIndex, lon, lat, oob, nearC)) {
                    a.fallbackLon = lon;
                    a.fallbackLat = lat;
                    a.hasFallbackLoc = true;
                    if (a.outOfBraneRatio < 0.f && oob >= 0.f) a.outOfBraneRatio = oob;
                    if (a.nearestConcept.isEmpty()) a.nearestConcept = nearC;
                }
            }
            loadedAtoms.push_back(std::move(a));
        }

        m_loadedLibModel = targetModel;
        m_libPrivDims = std::move(privs);
        m_atoms = std::move(loadedAtoms);
        emit libraryChanged();
        if (m_snap.valid) recomputeAllSteps();
    });
}

// ── Exact 7-Way Pythagorean Bipolar OOB Decomposition ─────────────────────────────────────────────

ThickEnergySplit ThickBraneItem::decomposeNativeResidual(
    const ThickStepRaw &step,
    const std::vector<int> &privDims,
    const std::vector<ThickLibraryAtom> &atoms,
    const std::vector<float> &commonModeDir,
    float flightERankPerp,
    std::vector<std::pair<int, float>> *outAtomScores) {
    ThickEnergySplit out;
    if (outAtomScores) outAtomScores->clear();

    const float crustShare = std::clamp(step.crustVarShare, 0.f, 1.f);
    const float oobVar = std::clamp(1.f - crustShare, 0.f, 1.f);
    out.crustShare = crustShare;
    out.outOfBraneAmp = std::sqrt(oobVar);
    out.eRankPerp = flightERankPerp;

    const int H = static_cast<int>(step.hPerp.size());
    if (!step.hasRawH || H <= 0 || oobVar <= 1e-7f) {
        // Honest non-native fallback (preview atlas or K-D-only Xenobrane trace)
        out.exactNativeH = false;
        if (oobVar > 1e-7f) {
            const bool isFunc = isLikelyFunctionToken(step.tokText);
            const float upWeight = step.inThinking ? 0.66f : (isFunc ? 0.24f : 0.48f);
            const float aboveV = oobVar * upWeight;
            const float belowV = oobVar - aboveV;
            out.xenoShare = aboveV * (step.inThinking ? 0.28f : 0.18f);
            out.opLiftShare = aboveV * 0.38f;
            out.denseBulkShare = std::max(0.f, aboveV - out.xenoShare - out.opLiftShare);
            out.dampedShare = belowV * (isFunc ? 0.44f : 0.34f);
            out.machineryShare = belowV * 0.34f;
            out.sinkShare = std::max(0.f, belowV - out.dampedShare - out.machineryShare);
        }
        const float yRaw = (1.15f * out.xenoShare + 0.95f * out.opLiftShare + 0.72f * out.denseBulkShare
                          - 1.15f * out.sinkShare - 0.95f * out.machineryShare - 0.80f * out.dampedShare) * 1.35f;
        out.altitudeY = std::clamp(yRaw, -0.84f, 0.84f);
        return out;
    }

    out.exactNativeH = true;
    std::vector<float> r = step.hPerp;
    const double perpSq = normSqF32(r.data(), H);
    if (perpSq <= 1e-12) {
        out.crustShare = 1.f;
        out.outOfBraneAmp = 0.f;
        out.altitudeY = 0.f;
        return out;
    }

    double sinkSq = 0.0;
    double machSq = 0.0;
    double dampedSq = 0.0;
    double xenoSq = 0.0;
    double opLiftSq = 0.0;

    // 1. Privileged outlier sink coordinates (-y: exact coordinate projection)
    for (int d : privDims) {
        if (d >= 0 && d < H) {
            const double v = double(r[static_cast<std::size_t>(d)]);
            sinkSq += v * v;
            r[static_cast<std::size_t>(d)] = 0.f;
        }
    }

    // 2. Greedy Modified-Gram-Schmidt OMP over Living Concept Library atoms (exact orthogonal peeling)
    std::vector<std::vector<float>> peeledBasis;
    std::vector<bool> usedAtom(atoms.size(), false);
    constexpr int kMaxActiveAtoms = 8;
    for (int iter = 0; iter < kMaxActiveAtoms; ++iter) {
        const double rSq = normSqF32(r.data(), H);
        if (rSq <= 1e-12) break;
        const double rNorm = std::sqrt(rSq);

        int bestIdx = -1;
        double bestAbsCos = 0.18;  // Minimum alignment threshold
        double bestProj = 0.0;
        std::vector<float> bestOrthDir;

        for (int m = 0; m < static_cast<int>(atoms.size()); ++m) {
            if (usedAtom[static_cast<std::size_t>(m)]) continue;
            const auto &a = atoms[static_cast<std::size_t>(m)];
            if (static_cast<int>(a.direction.size()) != H) continue;

            // Project atom direction orthogonal to sinks and previously peeled atoms
            std::vector<float> u = a.direction;
            for (int d : privDims) {
                if (d >= 0 && d < H) u[static_cast<std::size_t>(d)] = 0.f;
            }
            for (const auto &b : peeledBasis) {
                const double c = dotF32(u.data(), b.data(), H);
                for (int i = 0; i < H; ++i) u[static_cast<std::size_t>(i)] -= float(c) * b[static_cast<std::size_t>(i)];
            }
            const double uSq = normSqF32(u.data(), H);
            if (uSq < 0.04) continue;
            const float invU = float(1.0 / std::sqrt(uSq));
            for (float &v : u) v *= invU;

            const double proj = dotF32(r.data(), u.data(), H);
            const double cAbs = std::abs(proj) / rNorm;
            if (cAbs > bestAbsCos) {
                bestAbsCos = cAbs;
                bestIdx = m;
                bestProj = proj;
                bestOrthDir = std::move(u);
            }
        }
        if (bestIdx < 0) break;

        usedAtom[static_cast<std::size_t>(bestIdx)] = true;
        for (int i = 0; i < H; ++i) {
            r[static_cast<std::size_t>(i)] -= float(bestProj) * bestOrthDir[static_cast<std::size_t>(i)];
        }
        peeledBasis.push_back(std::move(bestOrthDir));

        const double deltaSq = bestProj * bestProj;
        const auto &a = atoms[static_cast<std::size_t>(bestIdx)];
        if (a.status == QLatin1String("machinery")) {
            machSq += deltaSq;
        } else if (a.status == QLatin1String("verified") && a.firingFreq >= 0.12f) {
            dampedSq += deltaSq;
        } else {
            xenoSq += deltaSq;
        }
        if (outAtomScores) outAtomScores->emplace_back(bestIdx, float(std::abs(bestProj)));
    }

    // 3. Live Common-Mode Background Machinery (-y: positive alignment with flight mean h_perp)
    if (static_cast<int>(commonModeDir.size()) == H) {
        std::vector<float> cm = commonModeDir;
        for (int d : privDims) {
            if (d >= 0 && d < H) cm[static_cast<std::size_t>(d)] = 0.f;
        }
        for (const auto &b : peeledBasis) {
            const double c = dotF32(cm.data(), b.data(), H);
            for (int i = 0; i < H; ++i) cm[static_cast<std::size_t>(i)] -= float(c) * b[static_cast<std::size_t>(i)];
        }
        const double cmSq = normSqF32(cm.data(), H);
        if (cmSq > 0.04) {
            const float invCm = float(1.0 / std::sqrt(cmSq));
            for (float &v : cm) v *= invCm;
            const double proj = dotF32(r.data(), cm.data(), H);
            if (proj > 0.0) {
                for (int i = 0; i < H; ++i) r[static_cast<std::size_t>(i)] -= float(proj) * cm[static_cast<std::size_t>(i)];
                machSq += proj * proj;
                peeledBasis.push_back(std::move(cm));
            }
        }
    }

    // 4. Depth-Persistent Operational Lift (+y) vs. Depth-Inhibited/Vetoed Residual (-y)
    if (static_cast<int>(step.hPerpFinal.size()) == H) {
        std::vector<float> uFin = step.hPerpFinal;
        for (int d : privDims) {
            if (d >= 0 && d < H) uFin[static_cast<std::size_t>(d)] = 0.f;
        }
        for (const auto &b : peeledBasis) {
            const double c = dotF32(uFin.data(), b.data(), H);
            for (int i = 0; i < H; ++i) uFin[static_cast<std::size_t>(i)] -= float(c) * b[static_cast<std::size_t>(i)];
        }
        const double fSq = normSqF32(uFin.data(), H);
        if (fSq > 1e-8) {
            const float invF = float(1.0 / std::sqrt(fSq));
            for (float &v : uFin) v *= invF;
            const double proj = dotF32(r.data(), uFin.data(), H);
            for (int i = 0; i < H; ++i) r[static_cast<std::size_t>(i)] -= float(proj) * uFin[static_cast<std::size_t>(i)];
            if (proj >= 0.0) opLiftSq += proj * proj;
            else dampedSq += proj * proj;
        }
    }

    // 5. Uncharted Dense Bulk (+y: exact remaining norm^2)
    const double denseSq = std::max(0.0, normSqF32(r.data(), H));

    const double sumSq = std::max(1e-12, sinkSq + machSq + dampedSq + xenoSq + opLiftSq + denseSq);
    const double scale = double(oobVar) / sumSq;

    out.sinkShare      = float(sinkSq * scale);
    out.machineryShare = float(machSq * scale);
    out.dampedShare    = float(dampedSq * scale);
    out.xenoShare      = float(xenoSq * scale);
    out.opLiftShare    = float(opLiftSq * scale);
    out.denseBulkShare = float(denseSq * scale);

    const float yRaw = (1.15f * out.xenoShare + 0.95f * out.opLiftShare + 0.72f * out.denseBulkShare
                      - 1.15f * out.sinkShare - 0.95f * out.machineryShare - 0.80f * out.dampedShare) * 1.35f;
    out.altitudeY = std::clamp(yRaw, -0.84f, 0.84f);
    return out;
}

void ThickBraneItem::recomputeAllSteps() {
    const int N = static_cast<int>(m_snap.steps.size());
    const int H = m_snap.hiddenDim;

    // Determine effective privileged sink coordinates (library dims if present, else live detector)
    m_effectivePrivDims.clear();
    m_effectivePrivInfo.clear();
    if (!m_libPrivDims.empty()) {
        m_effectivePrivInfo = m_libPrivDims;
        for (const auto &p : m_libPrivDims) {
            if (p.dim >= 0 && (H <= 0 || p.dim < H)) m_effectivePrivDims.push_back(p.dim);
        }
        std::sort(m_effectivePrivDims.begin(), m_effectivePrivDims.end());
    } else if (H > 0 && N > 0) {
        detectLivePrivilegedDims(m_snap.steps, H, m_effectivePrivDims, m_effectivePrivInfo);
    }

    // Compute live flight common-mode machinery direction ONLY when truly pervasive across tokens:
    // requires >= 5 valid tokens and >= 60% of tokens aligned (cos >= 0.25) with the mean direction,
    // so short-prompt token-specific xeno/op features are never misclassified as machinery.
    m_commonModeDir.clear();
    if (H > 0 && N >= 5) {
        std::vector<double> meanH(static_cast<std::size_t>(H), 0.0);
        int validCount = 0;
        for (const auto &st : m_snap.steps) {
            if (!st.hasRawH || static_cast<int>(st.hPerp.size()) != H) continue;
            for (int i = 0; i < H; ++i) meanH[static_cast<std::size_t>(i)] += double(st.hPerp[static_cast<std::size_t>(i)]);
            ++validCount;
        }
        if (validCount >= 5) {
            for (int d : m_effectivePrivDims) {
                if (d >= 0 && d < H) meanH[static_cast<std::size_t>(d)] = 0.0;
            }
            double n2 = 0.0;
            for (double v : meanH) n2 += v * v;
            if (n2 > 1e-12) {
                const double invN = 1.0 / std::sqrt(n2);
                std::vector<float> cand(static_cast<std::size_t>(H));
                for (int i = 0; i < H; ++i) cand[static_cast<std::size_t>(i)] = float(meanH[static_cast<std::size_t>(i)] * invN);

                int alignedCount = 0;
                for (const auto &st : m_snap.steps) {
                    if (!st.hasRawH || static_cast<int>(st.hPerp.size()) != H) continue;
                    double rSq = 0.0;
                    double dotC = 0.0;
                    for (int i = 0; i < H; ++i) {
                        const double rv = double(st.hPerp[static_cast<std::size_t>(i)]);
                        rSq += rv * rv;
                        dotC += rv * double(cand[static_cast<std::size_t>(i)]);
                    }
                    if (rSq > 1e-12 && (dotC / std::sqrt(rSq)) >= 0.25) ++alignedCount;
                }
                if (double(alignedCount) / double(validCount) >= 0.60) {
                    m_commonModeDir = std::move(cand);
                }
            }
        }
    }

    // Estimate effective rank eRank_perp and intrinsic 2D bulk PCA coordinates of the orthogonal residual cloud
    m_flightERankPerp = 0.f;
    m_bulkPcaCoords.assign(static_cast<std::size_t>(N), QPointF(0.0, 0.0));
    if (H > 0 && N >= 2) {
        std::vector<std::vector<float>> denseCloud;
        std::vector<int> cloudStepIdx;
        denseCloud.reserve(static_cast<std::size_t>(N));
        cloudStepIdx.reserve(static_cast<std::size_t>(N));
        for (int ti = 0; ti < N; ++ti) {
            const auto &st = m_snap.steps[static_cast<std::size_t>(ti)];
            if (!st.hasRawH || static_cast<int>(st.hPerp.size()) != H) continue;
            std::vector<float> r = st.hPerp;
            for (int d : m_effectivePrivDims) {
                if (d >= 0 && d < H) r[static_cast<std::size_t>(d)] = 0.f;
            }
            if (static_cast<int>(m_commonModeDir.size()) == H) {
                const double c = dotF32(r.data(), m_commonModeDir.data(), H);
                if (c > 0.0) {
                    for (int i = 0; i < H; ++i) r[static_cast<std::size_t>(i)] -= float(c) * m_commonModeDir[static_cast<std::size_t>(i)];
                }
            }
            denseCloud.push_back(std::move(r));
            cloudStepIdx.push_back(ti);
        }
        if (denseCloud.size() >= 2) {
            std::vector<QPointF> pca2;
            m_flightERankPerp = computeGramERankAndTop2(denseCloud, &pca2);
            for (std::size_t j = 0; j < cloudStepIdx.size() && j < pca2.size(); ++j) {
                m_bulkPcaCoords[static_cast<std::size_t>(cloudStepIdx[j])] = pca2[j];
            }
        }
    }

    m_splits.resize(static_cast<std::size_t>(N));
    m_stepAtomScores.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        m_splits[static_cast<std::size_t>(i)] = decomposeNativeResidual(
            m_snap.steps[static_cast<std::size_t>(i)],
            m_effectivePrivDims,
            m_atoms,
            m_commonModeDir,
            m_flightERankPerp,
            &m_stepAtomScores[static_cast<std::size_t>(i)]);
    }

    if (N > 0) {
        m_activeTokenIdx = std::clamp(m_activeTokenIdx, 0, N - 1);
        m_activeSplit = m_splits[static_cast<std::size_t>(m_activeTokenIdx)];
    } else {
        m_activeSplit = ThickEnergySplit{};
    }

    rebuildTokenList();
    rebuildNodesAndVerdict();
    rebuildBulkCoordsAndFields();
    emit telemetryChanged();
    update();
    emit sliceRedrawRequested();
}

QPointF ThickBraneItem::tokenPlaneCoord(int idx) const {
    if (idx < 0 || idx >= static_cast<int>(m_snap.steps.size())) return QPointF(0.0, 0.0);
    if (m_bulkLayout == QLatin1String("bulk_pca") &&
        idx < static_cast<int>(m_bulkPcaCoords.size()) &&
        m_snap.steps[static_cast<std::size_t>(idx)].hasRawH) {
        return m_bulkPcaCoords[static_cast<std::size_t>(idx)];
    }
    const auto &st = m_snap.steps[static_cast<std::size_t>(idx)];
    return QPointF(double(st.crustLon), double(st.crustLat));
}

void ThickBraneItem::rebuildBulkCoordsAndFields() {
    // Build genuine multi-peak empirical upper (+y) and lower (-y) thickness grids across the full
    // flight window + Living Library atoms (replacing the single-Gaussian bell over one token).
    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    m_upperGrid.assign(static_cast<std::size_t>(GX * GZ), 0.05f);
    m_lowerGrid.assign(static_cast<std::size_t>(GX * GZ), 0.05f);

    const int N = static_cast<int>(m_snap.steps.size());
    if (N <= 0 || static_cast<int>(m_splits.size()) != N) return;

    struct FieldSource {
        float u = 0.f;
        float v = 0.f;
        float val = 0.f;
        float sharpness = 18.f;
    };
    std::vector<FieldSource> upSrc, lowSrc;
    upSrc.reserve(static_cast<std::size_t>(N + 16));
    lowSrc.reserve(static_cast<std::size_t>(N + 16));

    for (int i = 0; i < N; ++i) {
        const QPointF pt = tokenPlaneCoord(i);
        const auto &sp = m_splits[static_cast<std::size_t>(i)];
        const float actBoost = (i == m_activeTokenIdx) ? 1.18f : 0.85f;
        upSrc.push_back(FieldSource{float(pt.x()), float(pt.y()), sp.aboveSum() * actBoost, 18.f});
        lowSrc.push_back(FieldSource{float(pt.x()), float(pt.y()), sp.belowSum() * actBoost, 18.f});
    }
    for (const auto &nd : m_nodes) {
        if (nd.zone == QLatin1String("above")) {
            upSrc.push_back(FieldSource{nd.x, nd.z, std::max(0.f, nd.y) * 0.65f, 24.f});
        } else if (nd.zone == QLatin1String("below")) {
            lowSrc.push_back(FieldSource{nd.x, nd.z, std::max(0.f, -nd.y) * 0.65f, 24.f});
        }
    }

    // Smooth max-enveloped splatting so each visited peak creates a crisp ridge without stacking blowup
    for (int iz = 0; iz < GZ; ++iz) {
        const float v = -1.f + 2.f * float(iz) / float(GZ - 1);
        for (int ix = 0; ix < GX; ++ix) {
            const float u = -1.f + 2.f * float(ix) / float(GX - 1);
            float uNum = 0.05f * 0.25f, uDen = 0.25f, uPeak = 0.05f;
            for (const auto &s : upSrc) {
                const float d2 = (u - s.u) * (u - s.u) + (v - s.v) * (v - s.v);
                if (d2 > 0.65f) continue;
                const float w = std::exp(-d2 * s.sharpness);
                uNum += w * s.val;
                uDen += w;
                uPeak = std::max(uPeak, w * s.val);
            }
            const float uAvg = uNum / std::max(0.25f, uDen);
            m_upperGrid[static_cast<std::size_t>(iz * GX + ix)] =
                std::clamp(0.05f + 0.52f * uPeak + 0.34f * uAvg, 0.04f, 0.88f);

            float lNum = 0.05f * 0.25f, lDen = 0.25f, lPeak = 0.05f;
            for (const auto &s : lowSrc) {
                const float d2 = (u - s.u) * (u - s.u) + (v - s.v) * (v - s.v);
                if (d2 > 0.65f) continue;
                const float w = std::exp(-d2 * s.sharpness);
                lNum += w * s.val;
                lDen += w;
                lPeak = std::max(lPeak, w * s.val);
            }
            const float lAvg = lNum / std::max(0.25f, lDen);
            m_lowerGrid[static_cast<std::size_t>(iz * GX + ix)] =
                std::clamp(0.05f + 0.50f * lPeak + 0.34f * lAvg, 0.04f, 0.86f);
        }
    }
    syncDisplayGrids(false);
}

void ThickBraneItem::rebuildTokenList() {
    m_tokenList.clear();
    const int N = static_cast<int>(m_snap.steps.size());
    for (int i = 0; i < N; ++i) {
        const auto &st = m_snap.steps[static_cast<std::size_t>(i)];
        const auto &sp = m_splits[static_cast<std::size_t>(i)];
        QVariantMap m;
        m.insert(QStringLiteral("idx"), i);
        m.insert(QStringLiteral("stepIdx"), st.stepIdx);
        m.insert(QStringLiteral("text"), st.tokText.simplified().isEmpty() ? QStringLiteral("·") : st.tokText.simplified());
        m.insert(QStringLiteral("oobPct"), std::round(double(sp.outOfBraneAmp) * 100.0));
        m.insert(QStringLiteral("altitudeY"), double(sp.altitudeY));
        m.insert(QStringLiteral("abovePct"), double(sp.aboveSum()) * 100.0);
        m.insert(QStringLiteral("belowPct"), double(sp.belowSum()) * 100.0);
        m.insert(QStringLiteral("inThinking"), st.inThinking);
        m_tokenList.append(m);
    }
}

void ThickBraneItem::rebuildNodesAndVerdict() {
    m_nodes.clear();
    m_sheafTears.clear();

    const int N = static_cast<int>(m_snap.steps.size());
    const ThickStepRaw *curStep = activeRawStep();

    // 1. Living Library atoms anchored at their empirical co-firing centroid (no Wikipedia aliasing!)
    std::vector<double> coSumLon(m_atoms.size(), 0.0);
    std::vector<double> coSumLat(m_atoms.size(), 0.0);
    std::vector<double> coSumW(m_atoms.size(), 0.0);
    std::vector<float> curAtomAct(m_atoms.size(), 0.f);
    for (int ti = 0; ti < N; ++ti) {
        const QPointF tp = tokenPlaneCoord(ti);
        for (const auto &[mIdx, act] : m_stepAtomScores[static_cast<std::size_t>(ti)]) {
            if (mIdx < 0 || mIdx >= static_cast<int>(m_atoms.size())) continue;
            coSumLon[static_cast<std::size_t>(mIdx)] += tp.x() * double(act);
            coSumLat[static_cast<std::size_t>(mIdx)] += tp.y() * double(act);
            coSumW[static_cast<std::size_t>(mIdx)] += double(act);
            if (ti == m_activeTokenIdx) curAtomAct[static_cast<std::size_t>(mIdx)] = act;
        }
    }

    std::vector<int> atomOrder(m_atoms.size());
    std::iota(atomOrder.begin(), atomOrder.end(), 0);
    std::sort(atomOrder.begin(), atomOrder.end(), [&](int a, int b) {
        if (curAtomAct[static_cast<std::size_t>(a)] != curAtomAct[static_cast<std::size_t>(b)]) {
            return curAtomAct[static_cast<std::size_t>(a)] > curAtomAct[static_cast<std::size_t>(b)];
        }
        return coSumW[static_cast<std::size_t>(a)] > coSumW[static_cast<std::size_t>(b)];
    });

    int addedAtoms = 0;
    for (int mIdx : atomOrder) {
        if (addedAtoms >= 24) break;
        const auto &a = m_atoms[static_cast<std::size_t>(mIdx)];
        const bool firedInFlight = coSumW[static_cast<std::size_t>(mIdx)] > 1e-6;
        if (!firedInFlight && !a.hasFallbackLoc) continue;

        StateNode nd;
        nd.id = QStringLiteral("atom_") + a.atomId;
        const bool isMach = (a.status == QLatin1String("machinery"));
        const bool isSubSyntax = (a.status == QLatin1String("verified") && a.firingFreq >= 0.12f);
        nd.zone = (isMach || isSubSyntax) ? QStringLiteral("below") : QStringLiteral("above");
        nd.kind = isMach ? QStringLiteral("machinery")
                         : (isSubSyntax ? QStringLiteral("damped") : QStringLiteral("xeno"));
        nd.x = firedInFlight ? float(coSumLon[static_cast<std::size_t>(mIdx)] / coSumW[static_cast<std::size_t>(mIdx)])
                             : a.fallbackLon;
        nd.z = firedInFlight ? float(coSumLat[static_cast<std::size_t>(mIdx)] / coSumW[static_cast<std::size_t>(mIdx)])
                             : a.fallbackLat;
        const float oobMag = (a.outOfBraneRatio >= 0.f) ? std::clamp(a.outOfBraneRatio, 0.25f, 0.95f) : 0.65f;
        nd.y = (nd.zone == QLatin1String("above")) ? (0.28f + 0.56f * oobMag) : -(0.28f + 0.50f * oobMag);
        nd.radius = (curAtomAct[static_cast<std::size_t>(mIdx)] > 0.f) ? 1.20f : 0.92f;
        nd.title = a.label.isEmpty() ? (a.atomId + QStringLiteral(" · Unlabeled ") + a.status.toUpper())
                                     : (a.atomId + QStringLiteral(" · ") + a.label);
        nd.subtitle = (nd.zone == QLatin1String("above"))
                          ? tr("Living Library %1 Atom (+y)").arg(a.status.toUpper())
                          : tr("Sub-Brane %1 Substrate (−y)").arg(a.status.toUpper());
        nd.metrics.append(metricRow(tr("Status"), a.causalVerified ? (a.status + QStringLiteral(" (CAUSAL)")) : a.status));
        nd.metrics.append(metricRow(tr("Elevation y"), QString("%1%2").arg(nd.y >= 0.f ? "+" : "").arg(double(nd.y), 0, 'f', 2)));
        if (a.outOfBraneRatio >= 0.f) {
            nd.metrics.append(metricRow(tr("Atom OOB"), QString("%1%").arg(double(a.outOfBraneRatio) * 100.0, 0, 'f', 1)));
        }
        if (a.heldoutAuroc >= 0.f) {
            nd.metrics.append(metricRow(tr("Held-out AUROC"), QString("%1 (ctrl %2)")
                                                                  .arg(double(a.heldoutAuroc), 0, 'f', 2)
                                                                  .arg(double(std::max(0.f, a.shuffledAuroc)), 0, 'f', 2)));
        }
        if (a.causalRatio > 0.01f) {
            nd.metrics.append(metricRow(tr("Causal Ratio"), QString("%1× random ctrl").arg(double(a.causalRatio), 0, 'f', 2)));
        }
        nd.metrics.append(metricRow(tr("Firing Freq"), QString("%1% (n=%2)").arg(double(a.firingFreq) * 100.0, 0, 'f', 1).arg(a.firingCount)));
        nd.metrics.append(metricRow(tr("Anchor"), firedInFlight ? tr("Empirical co-firing centroid") : (a.nearestConcept.isEmpty() ? tr("W_PK projection") : a.nearestConcept)));
        m_nodes.push_back(std::move(nd));
        ++addedAtoms;
    }

    // 2. Top Crust Peaks + Operational Sheaf Tear Ghosts (when pack has Mating Honesty)
    int addedPeaks = 0;
    for (const auto &cp : m_snap.crustPeaks) {
        if (addedPeaks < 12) {
            StateNode nd;
            nd.id = QString("crust_%1").arg(cp.conceptId);
            nd.zone = QStringLiteral("crust");
            nd.kind = QStringLiteral("crust");
            nd.x = cp.lon;
            nd.z = cp.lat;
            nd.y = 0.f;
            nd.radius = 1.0f;
            nd.conceptId = cp.conceptId;
            nd.title = cp.name;
            nd.subtitle = tr("%1D Verbal Crust Anchor (y = 0)").arg(m_snap.kDim);
            nd.metrics.append(metricRow(tr("Domain"), cp.domain.isEmpty() ? tr("General") : cp.domain));
            nd.metrics.append(metricRow(tr("Elevation y"), QStringLiteral("0.00 (in-brane)")));
            if (cp.matingHonesty >= 0.f) {
                nd.metrics.append(metricRow(tr("Mating Honesty"), QString("%1%").arg(double(cp.matingHonesty) * 100.0, 0, 'f', 1)));
            }
            m_nodes.push_back(std::move(nd));
            ++addedPeaks;
        }

        if (cp.hasSheafGhost && cp.matingHonesty >= 0.f && cp.matingHonesty < 0.56f && m_sheafTears.size() < 4) {
            const float tearDist = std::hypot(cp.lon - cp.sheafGhostLon, cp.lat - cp.sheafGhostLat);
            if (tearDist > 0.08f) {
                SheafTearArc arc;
                arc.conceptId = cp.conceptId;
                arc.name = cp.name;
                arc.ancLon = cp.lon;
                arc.ancLat = cp.lat;
                arc.ghostLon = cp.sheafGhostLon;
                arc.ghostLat = cp.sheafGhostLat;
                arc.honesty = cp.matingHonesty;
                arc.yLift = 0.42f + 0.30f * (1.f - cp.matingHonesty);
                m_sheafTears.push_back(arc);

                StateNode gnd;
                gnd.id = QString("ghost_%1").arg(cp.conceptId);
                gnd.zone = QStringLiteral("above");
                gnd.kind = QStringLiteral("ghost");
                gnd.x = cp.sheafGhostLon;
                gnd.z = cp.sheafGhostLat;
                gnd.y = arc.yLift;
                gnd.radius = 1.05f;
                gnd.conceptId = cp.conceptId;
                gnd.title = tr("Sheaf Ghost · %1").arg(cp.name);
                gnd.subtitle = tr("Potemkin Operational Tear (+y)");
                gnd.metrics.append(metricRow(tr("Mating Honesty"), QString("%1% (TORN)").arg(double(cp.matingHonesty) * 100.0, 0, 'f', 1)));
                gnd.metrics.append(metricRow(tr("Tear Distance"), QString::number(double(tearDist), 'f', 2)));
                gnd.metrics.append(metricRow(tr("Diagnosis"), tr("Operational bulk sheared away from crust")));
                m_nodes.push_back(std::move(gnd));
            }
        }
    }

    // 3. Live Detected Privileged Sinks (-y) & Common-Mode Machinery (-y) & Dense Bulk (+y)
    if (curStep) {
        const QPointF curP = tokenPlaneCoord(m_activeTokenIdx);
        const float curU = float(curP.x());
        const float curV = float(curP.y());
        const int nSinksShow = std::min(4, static_cast<int>(m_effectivePrivInfo.size()));
        for (int si = 0; si < nSinksShow; ++si) {
            const auto &p0 = m_effectivePrivInfo[static_cast<std::size_t>(si)];
            StateNode sn;
            sn.id = QString("sink_d%1").arg(p0.dim);
            sn.zone = QStringLiteral("below");
            sn.kind = QStringLiteral("sink");
            const float ang = float(si) * 1.45f;
            sn.x = std::clamp(curU - 0.18f * std::cos(ang), -0.88f, 0.88f);
            sn.z = std::clamp(curV - 0.20f * std::sin(ang), -0.88f, 0.88f);
            sn.y = -std::clamp(0.42f + p0.energyShare * 1.1f + 0.06f * float(si), 0.36f, 0.82f);
            sn.radius = (si == 0) ? 1.08f : 0.90f;
            sn.title = QString("d%1 · Privileged Outlier Sink").arg(p0.dim);
            sn.subtitle = m_libPrivDims.empty() ? tr("Live-Detected Outlier Coordinate (−y)")
                                                : tr("Library Privileged Sink (−y)");
            sn.metrics.append(metricRow(tr("Coordinate"), QString("dim %1 (%2 total)").arg(p0.dim).arg(m_effectivePrivInfo.size())));
            sn.metrics.append(metricRow(tr("Energy Share"), QString("%1%").arg(double(p0.energyShare) * 100.0, 0, 'f', 1)));
            sn.metrics.append(metricRow(tr("Median Ratio"), QString("%1×").arg(double(p0.medianRatio), 0, 'f', 1)));
            sn.metrics.append(metricRow(tr("Role"), tr("Norm / attention sink ballast")));
            m_nodes.push_back(std::move(sn));
        }

        if (m_activeSplit.machineryShare > 0.04f) {
            StateNode mn;
            mn.id = QStringLiteral("live_common_machinery");
            mn.zone = QStringLiteral("below");
            mn.kind = QStringLiteral("machinery");
            mn.x = std::clamp(curU + 0.20f, -0.88f, 0.88f);
            mn.z = std::clamp(curV - 0.16f, -0.88f, 0.88f);
            mn.y = -std::clamp(0.32f + m_activeSplit.machineryShare * 0.85f, 0.30f, 0.72f);
            mn.radius = 0.96f;
            mn.title = tr("Common-Mode Machinery Bus");
            mn.subtitle = tr("Always-On Sub-Brane Substrate (−y)");
            mn.metrics.append(metricRow(tr("Machinery Share"), QString("%1%").arg(double(m_activeSplit.machineryShare) * 100.0, 0, 'f', 1)));
            mn.metrics.append(metricRow(tr("Source"), m_atoms.empty() ? tr("Mean h⊥ across flight tokens") : tr("Machinery atoms + flight DC bus")));
            mn.metrics.append(metricRow(tr("Role"), tr("Shared stream transport (low specificity)")));
            m_nodes.push_back(std::move(mn));
        }

        if (m_activeSplit.denseBulkShare > 0.08f) {
            StateNode dn;
            dn.id = QStringLiteral("live_dense_bulk");
            dn.zone = QStringLiteral("above");
            dn.kind = QStringLiteral("denseBulk");
            dn.x = curU;
            dn.z = curV;
            dn.y = std::clamp(0.34f + m_activeSplit.denseBulkShare * 0.80f, 0.32f, 0.76f);
            dn.radius = 1.05f;
            dn.title = tr("Uncharted Dense Bulk");
            dn.subtitle = tr("Distributed Non-Verbal Remainder (+y)");
            dn.metrics.append(metricRow(tr("Dense Bulk Share"), QString("%1%").arg(double(m_activeSplit.denseBulkShare) * 100.0, 0, 'f', 1)));
            dn.metrics.append(metricRow(tr("Local eRank⊥"), m_activeSplit.eRankPerp > 0.5f
                                                                ? QString("%1 dims").arg(double(m_activeSplit.eRankPerp), 0, 'f', 1)
                                                                : tr("Need ≥2 live tokens")));
            dn.metrics.append(metricRow(tr("Op Lift (+y)"), QString("%1%").arg(double(m_activeSplit.opLiftShare) * 100.0, 0, 'f', 1)));
            dn.metrics.append(metricRow(tr("Action"), tr("Harvest via Atoms tab to extract ξ directions")));
            m_nodes.push_back(std::move(dn));
        }
    }

    // 4. Plain-language Epistemic Verdict explaining the active token's OOB ratio
    const double oobAmp = double(m_activeSplit.outOfBraneAmp) * 100.0;
    const double abv = double(m_activeSplit.aboveSum()) * 100.0;
    const double cr = double(m_activeSplit.crustShare) * 100.0;
    const double blw = double(m_activeSplit.belowSum()) * 100.0;

    if (!m_sheafTears.empty() && blw > abv + 8.0) {
        m_verdictTone = QStringLiteral("potemkin");
        m_verdictTitle = tr("Potemkin Tear Risk — Heavy −y Sag, Torn +y Sheaf");
        m_verdictText = tr("OOB %1% splits into %2% below (plumbing/echo) vs %3% above, alongside %4 sheared operational ghost(s).")
                            .arg(oobAmp, 0, 'f', 1).arg(blw, 0, 'f', 1).arg(abv, 0, 'f', 1).arg(m_sheafTears.size());
    } else if (cr >= 32.0) {
        m_verdictTone = QStringLiteral("crust");
        m_verdictTitle = tr("Crust-Anchored Token (%1% On-Brane Variance)").arg(cr, 0, 'f', 1);
        m_verdictText = tr("Strong %1D verbal crust occupancy (%2% above / %3% below). Most active semantics sit on the visible atlas.")
                            .arg(m_snap.kDim).arg(abv, 0, 'f', 1).arg(blw, 0, 'f', 1);
    } else if (blw >= abv + 8.0) {
        m_verdictTone = QStringLiteral("below");
        m_verdictTitle = tr("Low Blind Spot — %1% OOB is Mostly Plumbing Below").arg(oobAmp, 0, 'f', 1);
        m_verdictText = tr("%1% of total variance sits BELOW y=0 (sinks %2%, machinery %3%, damped %4%). Only %5% sits above in xeno/operational bulk.")
                            .arg(blw, 0, 'f', 1)
                            .arg(double(m_activeSplit.sinkShare) * 100.0, 0, 'f', 1)
                            .arg(double(m_activeSplit.machineryShare) * 100.0, 0, 'f', 1)
                            .arg(double(m_activeSplit.dampedShare) * 100.0, 0, 'f', 1)
                            .arg(abv, 0, 'f', 1);
    } else {
        m_verdictTone = QStringLiteral("above");
        m_verdictTitle = tr("High Upper-Bulk Occupancy — Active Non-Verbal State (+y)");
        m_verdictText = tr("%1% of variance sits ABOVE the %2D crust (xeno %3%, op lift %4%, dense bulk %5%, eRank⊥ %6). Harvest this prompt in Atoms to map it.")
                            .arg(abv, 0, 'f', 1)
                            .arg(m_snap.kDim)
                            .arg(double(m_activeSplit.xenoShare) * 100.0, 0, 'f', 1)
                            .arg(double(m_activeSplit.opLiftShare) * 100.0, 0, 'f', 1)
                            .arg(double(m_activeSplit.denseBulkShare) * 100.0, 0, 'f', 1)
                            .arg(double(m_activeSplit.eRankPerp), 0, 'f', 1);
    }

    m_statusText = m_activeSplit.exactNativeH
                       ? tr("Exact Native R^%1 Decomposition · %2 atoms · %3 sinks")
                             .arg(m_snap.hiddenDim).arg(m_atoms.size()).arg(m_effectivePrivDims.size())
                       : (m_snap.isPreview
                              ? tr("Preview Atlas · Generate with a loaded model for exact native R^H decomposition")
                              : tr("Xenobrane %1D Estimate · Switch to model tab for exact native R^H decomposition").arg(m_snap.kDim));

    // Build full left-drawer catalog (ordered: +y Xeno/Op -> 0 Conceptual Crust -> -y Mechano/Sinks)
    m_allNodesList.clear();
    auto zoneOrder = [](const QString &z) {
        if (z == QLatin1String("above")) return 0;
        if (z == QLatin1String("crust")) return 1;
        return 2;
    };
    std::vector<int> nodeIdx(m_nodes.size());
    std::iota(nodeIdx.begin(), nodeIdx.end(), 0);
    std::stable_sort(nodeIdx.begin(), nodeIdx.end(), [&](int a, int b) {
        return zoneOrder(m_nodes[static_cast<std::size_t>(a)].zone) <
               zoneOrder(m_nodes[static_cast<std::size_t>(b)].zone);
    });
    for (int idx : nodeIdx) {
        const auto &nd = m_nodes[static_cast<std::size_t>(idx)];
        QVariantMap nm;
        nm.insert(QStringLiteral("id"), nd.id);
        nm.insert(QStringLiteral("zone"), nd.zone);
        nm.insert(QStringLiteral("kind"), nd.kind);
        nm.insert(QStringLiteral("title"), nd.title);
        nm.insert(QStringLiteral("subtitle"), nd.subtitle);
        nm.insert(QStringLiteral("y"), double(nd.y));
        nm.insert(QStringLiteral("conceptId"), nd.conceptId);
        if (!nd.metrics.isEmpty()) {
            const QVariantMap m0 = nd.metrics.first().toMap();
            nm.insert(QStringLiteral("badge"), m0.value(QStringLiteral("value")).toString());
        }
        m_allNodesList.append(nm);
    }

    // Refresh selected node map (preserving user's click if still present)
    const StateNode *chosen = nullptr;
    for (const auto &nd : m_nodes) {
        if (nd.id == m_selectedNodeId) { chosen = &nd; break; }
    }
    if (!chosen && !m_nodes.empty()) {
        chosen = &m_nodes.front();
        m_selectedNodeId = chosen->id;
    }
    m_selectedNodeMap.clear();
    if (chosen) {
        m_selectedNodeMap.insert(QStringLiteral("id"), chosen->id);
        m_selectedNodeMap.insert(QStringLiteral("zone"), chosen->zone);
        m_selectedNodeMap.insert(QStringLiteral("kind"), chosen->kind);
        m_selectedNodeMap.insert(QStringLiteral("title"), chosen->title);
        m_selectedNodeMap.insert(QStringLiteral("subtitle"), chosen->subtitle);
        m_selectedNodeMap.insert(QStringLiteral("conceptId"), chosen->conceptId);
        m_selectedNodeMap.insert(QStringLiteral("metrics"), chosen->metrics);
    }
    emit selectionChanged();
}

void ThickBraneItem::setHoveredNodeId(const QString &id) {
    if (m_hoveredNodeId == id) return;
    m_hoveredNodeId = id;
    emit selectionChanged();
    update();
}

void ThickBraneItem::selectNodeById(const QString &id) {
    if (m_selectedNodeId == id) return;
    m_selectedNodeId = id;
    for (const auto &nd : m_nodes) {
        if (nd.id == id) {
            m_selectedNodeMap.clear();
            m_selectedNodeMap.insert(QStringLiteral("id"), nd.id);
            m_selectedNodeMap.insert(QStringLiteral("zone"), nd.zone);
            m_selectedNodeMap.insert(QStringLiteral("kind"), nd.kind);
            m_selectedNodeMap.insert(QStringLiteral("title"), nd.title);
            m_selectedNodeMap.insert(QStringLiteral("subtitle"), nd.subtitle);
            m_selectedNodeMap.insert(QStringLiteral("conceptId"), nd.conceptId);
            m_selectedNodeMap.insert(QStringLiteral("metrics"), nd.metrics);
            emit selectionChanged();
            update();
            return;
        }
    }
}

// ── Spatial Field Evaluators (shared with 2D Cross-Section) ───────────────────────────────────────

float ThickBraneItem::sampleCrustHeight(float u, float v) const {
    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    const auto &grid = (static_cast<int>(m_dispCrustGrid.size()) == GX * GZ) ? m_dispCrustGrid : m_snap.crustGrid;
    if (static_cast<int>(grid.size()) != GX * GZ) return 0.f;
    const float fx = std::clamp((u + 1.f) * 0.5f * float(GX - 1), 0.f, float(GX - 1));
    const float fz = std::clamp((v + 1.f) * 0.5f * float(GZ - 1), 0.f, float(GZ - 1));
    const int x0 = std::min(GX - 2, int(fx));
    const int z0 = std::min(GZ - 2, int(fz));
    const float tx = fx - float(x0);
    const float tz = fz - float(z0);
    const float c00 = grid[static_cast<std::size_t>(z0 * GX + x0)];
    const float c10 = grid[static_cast<std::size_t>(z0 * GX + x0 + 1)];
    const float c01 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0)];
    const float c11 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0 + 1)];
    const float raw = (c00 * (1.f - tx) + c10 * tx) * (1.f - tz) + (c01 * (1.f - tx) + c11 * tx) * tz;
    // Full mountainous relief matching the main 120x60 Autobrane cortical terrain
    return std::clamp(raw, 0.f, 1.f) * 0.76f;
}

float ThickBraneItem::sampleUpperThickness(float u, float v) const {
    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    const auto &grid = (static_cast<int>(m_dispUpperGrid.size()) == GX * GZ) ? m_dispUpperGrid : m_upperGrid;
    if (static_cast<int>(grid.size()) != GX * GZ) return 0.10f;
    const float fx = std::clamp((u + 1.f) * 0.5f * float(GX - 1), 0.f, float(GX - 1));
    const float fz = std::clamp((v + 1.f) * 0.5f * float(GZ - 1), 0.f, float(GZ - 1));
    const int x0 = std::min(GX - 2, int(fx));
    const int z0 = std::min(GZ - 2, int(fz));
    const float tx = fx - float(x0);
    const float tz = fz - float(z0);
    const float c00 = grid[static_cast<std::size_t>(z0 * GX + x0)];
    const float c10 = grid[static_cast<std::size_t>(z0 * GX + x0 + 1)];
    const float c01 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0)];
    const float c11 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0 + 1)];
    return (c00 * (1.f - tx) + c10 * tx) * (1.f - tz) + (c01 * (1.f - tx) + c11 * tx) * tz;
}

float ThickBraneItem::sampleLowerThickness(float u, float v) const {
    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    const auto &grid = (static_cast<int>(m_dispLowerGrid.size()) == GX * GZ) ? m_dispLowerGrid : m_lowerGrid;
    if (static_cast<int>(grid.size()) != GX * GZ) return 0.10f;
    const float fx = std::clamp((u + 1.f) * 0.5f * float(GX - 1), 0.f, float(GX - 1));
    const float fz = std::clamp((v + 1.f) * 0.5f * float(GZ - 1), 0.f, float(GZ - 1));
    const int x0 = std::min(GX - 2, int(fx));
    const int z0 = std::min(GZ - 2, int(fz));
    const float tx = fx - float(x0);
    const float tz = fz - float(z0);
    const float c00 = grid[static_cast<std::size_t>(z0 * GX + x0)];
    const float c10 = grid[static_cast<std::size_t>(z0 * GX + x0 + 1)];
    const float c01 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0)];
    const float c11 = grid[static_cast<std::size_t>((z0 + 1) * GX + x0 + 1)];
    return (c00 * (1.f - tx) + c10 * tx) * (1.f - tz) + (c01 * (1.f - tx) + c11 * tx) * tz;
}

// ── 3D Geometry & Projection ──────────────────────────────────────────────────────────────────────

void ThickBraneItem::mapPoint3D(float u, float v, float yOff, float wAmt,
                                float &ox, float &oy, float &oz) const {
    const float fx = u * 1.48f;
    const float fy = yOff * 0.92f;
    const float fz = v * 1.04f;

    const float lon = u * kPi;
    const float lat = v * (kPi * 0.44f);
    const float R = std::max(0.18f, 0.96f + yOff * 0.44f);
    const float cl = std::cos(lat);
    const float sx = R * cl * std::sin(lon);
    const float sy = R * std::sin(lat);
    const float sz = R * cl * std::cos(lon);

    ox = fx + (sx - fx) * wAmt;
    oy = fy + (sy - fy) * wAmt;
    oz = fz + (sz - fz) * wAmt;
}

bool ThickBraneItem::project3D(float wx, float wy, float wz, float W, float H,
                               float &sx, float &sy, float &depth, float &scale) const {
    const float cy = std::cos(m_yaw), syaw = std::sin(m_yaw);
    const float cp = std::cos(m_pitch), sp = std::sin(m_pitch);

    const float x1 = wx * cy - wz * syaw;
    const float z1 = wx * syaw + wz * cy;
    const float y2 = wy * cp + z1 * sp;
    const float z2 = -wy * sp + z1 * cp;

    const float camDist = 4.25f / std::max(0.5f, m_zoom);
    if (camDist + z2 <= 0.45f) return false;
    const float persp = camDist / (camDist + z2);
    const float sc = std::min(W, H) * 0.43f * m_zoom;

    sx = W * 0.50f + x1 * persp * sc;
    sy = H * 0.53f - y2 * persp * sc;
    depth = z2;
    scale = persp;
    return true;
}

bool ThickBraneItem::isCutawayPlanet(float u, float v) const {
    if (m_wrapAmt < 0.35f || !m_showSlicePlane) return false;
    return (u > m_slicePos && v > -0.15f);
}

// ── 3D Paint Pipeline ─────────────────────────────────────────────────────────────────────────────

void ThickBraneItem::paint(QPainter *painter) {
    const float W = float(width());
    const float H = float(height());
    if (W < 4.f || H < 4.f) return;

    const bool light = isLightPalette();
    const QColor bgCol = m_bg.isValid() ? m_bg : (light ? QColor(QStringLiteral("#F5F4EF")) : QColor(QStringLiteral("#090B10")));
    const QColor inkHi = light ? QColor(QStringLiteral("#0F172A")) : QColor(QStringLiteral("#F1F5F9"));
    const QColor inkMid = light ? QColor(QStringLiteral("#475569")) : QColor(QStringLiteral("#94A3B8"));
    const QColor gridLine = light ? QColor(30, 41, 59, 28) : QColor(148, 163, 184, 28);

    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->fillRect(QRectF(0, 0, W, H), bgCol);

    // Subtle horizon datum line
    painter->setPen(QPen(gridLine, 1.0));
    painter->drawLine(QPointF(0, H * 0.53), QPointF(W, H * 0.53));

    if (!m_snap.valid) {
        painter->setPen(inkMid);
        painter->setFont(QFont(QStringLiteral("monospace"), 11));
        painter->drawText(QRectF(24, 24, W - 48, H - 48), Qt::AlignCenter | Qt::TextWordWrap, m_statusText);
        return;
    }

    const QColor cUpper = colXeno(light);
    const QColor cCrust = colCrust(light);
    const QColor cLower = colSink(light);

    struct Quad {
        QPointF pts[4];
        float depth = 0.f;
        float hot = 0.f;
    };

    auto drawMesh = [&](int mode) {
        // Precompute (NX+1)x(NZ+1) projected vertex grid once per stratum (4x fewer projections)
        // and use crisp interactive drag LOD while dragging for 60 FPS orbiting!
        const int NX = m_dragging ? ((mode == 1) ? 38 : 22) : ((mode == 1) ? 64 : 28);
        const int NZ = m_dragging ? ((mode == 1) ? 19 : 11) : ((mode == 1) ? 32 : 16);
        const int GX = NX + 1;
        const int GZ = NZ + 1;

        struct GridVtx {
            QPointF pt;
            float zd = 0.f;
            float val = 0.f;
            bool ok = false;
        };
        std::vector<GridVtx> gv(static_cast<std::size_t>(GX * GZ));
        for (int ix = 0; ix < GX; ++ix) {
            const float u = -1.f + 2.f * float(ix) / float(NX);
            for (int iz = 0; iz < GZ; ++iz) {
                const float v = -1.f + 2.f * float(iz) / float(NZ);
                const float hc = sampleCrustHeight(u, v);
                float y = hc;
                float val = hc / 0.76f;
                if (mode == 2) {
                    const float up = sampleUpperThickness(u, v);
                    y = hc + up;
                    val = up / 0.72f;
                } else if (mode == 0) {
                    const float lo = sampleLowerThickness(u, v);
                    y = -lo;
                    val = lo / 0.72f;
                }
                float wx, wy, wz, sx, sy, zd, sc;
                mapPoint3D(u, v, y, m_wrapAmt, wx, wy, wz);
                auto &cell = gv[static_cast<std::size_t>(ix * GZ + iz)];
                cell.ok = project3D(wx, wy, wz, W, H, sx, sy, zd, sc);
                cell.pt = QPointF(sx, sy);
                cell.zd = zd;
                cell.val = std::clamp(val, 0.f, 1.f);
            }
        }

        std::vector<Quad> quads;
        quads.reserve(static_cast<std::size_t>(NX * NZ));
        for (int ix = 0; ix < NX; ++ix) {
            const float um = -1.f + 2.f * (float(ix) + 0.5f) / float(NX);
            for (int iz = 0; iz < NZ; ++iz) {
                const float vm = -1.f + 2.f * (float(iz) + 0.5f) / float(NZ);
                if (isCutawayPlanet(um, vm)) continue;
                const auto &v00 = gv[static_cast<std::size_t>(ix * GZ + iz)];
                const auto &v10 = gv[static_cast<std::size_t>((ix + 1) * GZ + iz)];
                const auto &v11 = gv[static_cast<std::size_t>((ix + 1) * GZ + iz + 1)];
                const auto &v01 = gv[static_cast<std::size_t>(ix * GZ + iz + 1)];
                if (!v00.ok || !v10.ok || !v11.ok || !v01.ok) continue;
                Quad q;
                q.pts[0] = v00.pt; q.pts[1] = v10.pt; q.pts[2] = v11.pt; q.pts[3] = v01.pt;
                q.depth = 0.25f * (v00.zd + v10.zd + v11.zd + v01.zd);
                q.hot = 0.25f * (v00.val + v10.val + v11.val + v01.val);
                quads.push_back(q);
            }
        }

        std::sort(quads.begin(), quads.end(), [](const Quad &a, const Quad &b) {
            return a.depth > b.depth;
        });

        // Disable AA on dense translucent quad fills during drag for ~6x faster software raster
        if (m_dragging) painter->setRenderHint(QPainter::Antialiasing, false);
        for (const auto &q : quads) {
            QColor fill = (mode == 1) ? cCrust : (mode == 2 ? cUpper : cLower);
            if (mode == 1 && q.hot > 0.28f) {
                fill = fill.lighter(100 + int((q.hot - 0.28f) * 75.f));
            }
            QColor wire = fill;
            const int fillA = (mode == 1)
                                  ? std::clamp(int((light ? 34.f : 40.f) + q.hot * 145.f), 24, 210)
                                  : std::clamp(int((light ? 16.f : 14.f) + q.hot * 64.f), 12, 108);
            fill.setAlpha(fillA);
            wire.setAlpha(mode == 1 ? std::clamp(int(36.f + q.hot * 110.f), 32, 165)
                                    : std::clamp(int(48.f + q.hot * 85.f), 45, 145));
            painter->setBrush(fill);
            painter->setPen(QPen(wire, mode == 1 ? 0.55 : 0.65));
            painter->drawPolygon(q.pts, 4);
        }
        if (m_dragging) painter->setRenderHint(QPainter::Antialiasing, true);
    };

    // Vertical normal-bundle axis rod on left edge of Flat Slab
    if (m_wrapAmt < 0.45f) {
        float x0, y0, z0, sxB, syB, dB, sB;
        float x1, y1, z1, sxM, syM, dM, sM;
        float x2, y2, z2, sxT, syT, dT, sT;
        mapPoint3D(-1.08f, -1.02f, -0.82f, m_wrapAmt, x0, y0, z0);
        mapPoint3D(-1.08f, -1.02f,  0.00f, m_wrapAmt, x1, y1, z1);
        mapPoint3D(-1.08f, -1.02f,  0.86f, m_wrapAmt, x2, y2, z2);
        if (project3D(x0, y0, z0, W, H, sxB, syB, dB, sB) &&
            project3D(x1, y1, z1, W, H, sxM, syM, dM, sM) &&
            project3D(x2, y2, z2, W, H, sxT, syT, dT, sT)) {
            painter->setPen(QPen(cLower, 2.0));
            painter->drawLine(QPointF(sxB, syB), QPointF(sxM, syM));
            painter->setPen(QPen(cUpper, 2.0));
            painter->drawLine(QPointF(sxM, syM), QPointF(sxT, syT));
            QFont axF(QStringLiteral("monospace"), 8, QFont::Bold);
            painter->setFont(axF);
            painter->setPen(cUpper);
            painter->drawText(QPointF(sxT - 26, syT - 6), QStringLiteral("+y XENO"));
            painter->setPen(cCrust);
            painter->drawText(QPointF(sxM - 26, syM + 4), QStringLiteral("0 CRUST"));
            painter->setPen(cLower);
            painter->drawText(QPointF(sxB - 26, syB + 12), QStringLiteral("−y MACH"));
        }
    }

    // Painter-ordered 3-strata surfaces (auto-flips when orbiting below the slab!)
    const bool fromAbove = (m_pitch >= 0.f);
    const int order[3] = {fromAbove ? 0 : 2, 1, fromAbove ? 2 : 0};
    for (int mode : order) {
        if (mode == 0 && m_showLower) drawMesh(0);
        if (mode == 1 && m_showCrust) drawMesh(1);
        if (mode == 2 && m_showUpper) drawMesh(2);
    }

    // Translucent 3D Slice Plane (Flat Slab mode)
    if (m_showSlicePlane && m_wrapAmt < 0.45f) {
        const float vS = m_slicePos;
        const float cu[4] = {-1.f, 1.f, 1.f, -1.f};
        const float cy[4] = {-0.84f, -0.84f, 0.86f, 0.86f};
        QPointF poly[4];
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
            float wx, wy, wz, sx, sy, zd, sc;
            mapPoint3D(cu[k], vS, cy[k], m_wrapAmt, wx, wy, wz);
            if (!project3D(wx, wy, wz, W, H, sx, sy, zd, sc)) { ok = false; break; }
            poly[k] = QPointF(sx, sy);
        }
        if (ok) {
            QColor sf = colOpLift(light);
            sf.setAlpha(light ? 18 : 16);
            QColor sl = colOpLift(light);
            sl.setAlpha(185);
            painter->setBrush(sf);
            painter->setPen(QPen(sl, 1.2, Qt::DashLine));
            painter->drawPolygon(poly, 4);

            auto drawSliceCurve = [&](int mode, const QColor &col) {
                QPainterPath path;
                bool started = false;
                for (int i = 0; i <= 32; ++i) {
                    const float u = -1.f + 2.f * float(i) / 32.f;
                    const float hc = sampleCrustHeight(u, vS);
                    const float y = (mode == 1) ? hc : (mode == 2 ? hc + sampleUpperThickness(u, vS) : -sampleLowerThickness(u, vS));
                    float wx, wy, wz, sx, sy, zd, sc;
                    mapPoint3D(u, vS, y, m_wrapAmt, wx, wy, wz);
                    if (!project3D(wx, wy, wz, W, H, sx, sy, zd, sc)) continue;
                    if (!started) { path.moveTo(sx, sy); started = true; }
                    else path.lineTo(sx, sy);
                }
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(col, 2.0));
                painter->drawPath(path);
            };
            if (m_showUpper) drawSliceCurve(2, cUpper);
            if (m_showCrust) drawSliceCurve(1, cCrust);
            if (m_showLower) drawSliceCurve(0, cLower);
        }
    }

    // Live 3D Token Flight Trajectory (diving below / touching crust / soaring above)
    m_hitTargets.clear();
    const int N = static_cast<int>(m_snap.steps.size());
    if (N > 0 && static_cast<int>(m_splits.size()) == N) {
        QPainterPath ribbon;
        bool hasRib = false;
        struct TokProj {
            int idx = 0;
            QPointF pt;
            QPointF crustPt;
            float y = 0.f;
            float sc = 1.f;
            QString tok;
        };
        std::vector<TokProj> tps;
        tps.reserve(static_cast<std::size_t>(N));

        for (int i = 0; i < N; ++i) {
            const auto &st = m_snap.steps[static_cast<std::size_t>(i)];
            const auto &sp = m_splits[static_cast<std::size_t>(i)];
            const QPointF pPlane = tokenPlaneCoord(i);
            const float pu = float(pPlane.x());
            const float pv = float(pPlane.y());
            const float hc = sampleCrustHeight(pu, pv);
            const float y3 = hc + sp.altitudeY;
            float wx, wy, wz, sx, sy, zd, sc;
            float cx, cy, cz, csx, csy, czd, csc;
            mapPoint3D(pu, pv, y3, m_wrapAmt, wx, wy, wz);
            mapPoint3D(pu, pv, hc, m_wrapAmt, cx, cy, cz);
            if (!project3D(wx, wy, wz, W, H, sx, sy, zd, sc)) continue;
            if (!project3D(cx, cy, cz, W, H, csx, csy, czd, csc)) continue;

            if (!hasRib) { ribbon.moveTo(sx, sy); hasRib = true; }
            else ribbon.lineTo(sx, sy);
            tps.push_back(TokProj{i, QPointF(sx, sy), QPointF(csx, csy), sp.altitudeY, sc, st.tokText.simplified()});
        }

        // Drop lines
        for (const auto &tp : tps) {
            QColor dc = (tp.y >= 0.f) ? cUpper : cLower;
            dc.setAlpha(tp.idx == m_activeTokenIdx ? 210 : 72);
            painter->setPen(QPen(dc, tp.idx == m_activeTokenIdx ? 2.1 : 0.9,
                                 tp.idx == m_activeTokenIdx ? Qt::SolidLine : Qt::DotLine));
            painter->drawLine(tp.crustPt, tp.pt);
        }

        // Ribbon spine
        QColor ribCol = inkHi;
        ribCol.setAlpha(light ? 120 : 130);
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(ribCol, 1.5));
        painter->drawPath(ribbon);

        // Token orbs + hover/click hit targets
        for (const auto &tp : tps) {
            const auto &st = m_snap.steps[static_cast<std::size_t>(tp.idx)];
            const auto &sp = m_splits[static_cast<std::size_t>(tp.idx)];
            const bool isAct = (tp.idx == m_activeTokenIdx);
            const double rad = double((isAct ? 7.2f : 4.0f) * tp.sc);
            const QColor col = (tp.y > 0.14f) ? cUpper : (tp.y < -0.14f ? cLower : cCrust);
            if (isAct) {
                const double pulse = 1.0 + 0.30 * std::sin(double(m_pulseT) * 4.5);
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(col, 1.6));
                painter->drawEllipse(tp.pt, rad * 1.85 * pulse, rad * 1.85 * pulse);
            }
            painter->setBrush(col);
            painter->setPen(QPen(bgCol, 1.4));
            painter->drawEllipse(tp.pt, rad, rad);

            HitTarget ht;
            ht.id = QString("tok_%1").arg(tp.idx);
            ht.pos = tp.pt;
            ht.radius = float(std::max(11.0, rad + 6.0));
            ht.tokenIdx = tp.idx;
            ht.conceptId = st.topConceptId;
            ht.zone = (tp.y > 0.14f) ? QStringLiteral("above")
                                     : (tp.y < -0.14f ? QStringLiteral("below") : QStringLiteral("crust"));
            ht.accent = col;
            ht.title = QString("t%1 “%2”%3")
                           .arg(st.stepIdx)
                           .arg(tp.tok.isEmpty() ? QStringLiteral("·") : tp.tok)
                           .arg(st.inThinking ? QStringLiteral(" · THINK") : QString());
            ht.subtitle = QString("OOB %1% · y = %2%3")
                              .arg(double(sp.outOfBraneAmp) * 100.0, 0, 'f', 1)
                              .arg(tp.y >= 0.f ? QStringLiteral("+") : QString())
                              .arg(double(tp.y), 0, 'f', 2);
            ht.lines = {
                QString("+y Above: %1% (xeno %2% · op %3% · dense %4%)")
                    .arg(double(sp.aboveSum()) * 100.0, 0, 'f', 1)
                    .arg(double(sp.xenoShare) * 100.0, 0, 'f', 1)
                    .arg(double(sp.opLiftShare) * 100.0, 0, 'f', 1)
                    .arg(double(sp.denseBulkShare) * 100.0, 0, 'f', 1),
                QString(" 0 Crust: %1%%2")
                    .arg(double(sp.crustShare) * 100.0, 0, 'f', 1)
                    .arg(st.topConceptName.isEmpty()
                             ? QString()
                             : QString(" · %1 (%2)").arg(st.topConceptName).arg(double(st.topConceptCos), 0, 'f', 2)),
                QString("−y Below: %1% (sink %2% · mach %3% · damp %4%)")
                    .arg(double(sp.belowSum()) * 100.0, 0, 'f', 1)
                    .arg(double(sp.sinkShare) * 100.0, 0, 'f', 1)
                    .arg(double(sp.machineryShare) * 100.0, 0, 'f', 1)
                    .arg(double(sp.dampedShare) * 100.0, 0, 'f', 1),
            };
            m_hitTargets.push_back(std::move(ht));

            if (isAct) {
                QFont tf(QStringLiteral("monospace"), 9, QFont::Bold);
                painter->setFont(tf);
                const QString lbl = QString("“%1” (%2%3)")
                                        .arg(tp.tok.isEmpty() ? QStringLiteral("·") : tp.tok)
                                        .arg(tp.y >= 0.f ? QStringLiteral("+") : QString())
                                        .arg(double(tp.y), 0, 'f', 2);
                const QFontMetrics fm(tf);
                const QRectF box(tp.pt.x() + 10.0, tp.pt.y() - 18.0, fm.horizontalAdvance(lbl) + 10.0, 18.0);
                QColor boxBg = bgCol;
                boxBg.setAlpha(232);
                painter->setBrush(boxBg);
                painter->setPen(QPen(col, 1.1));
                painter->drawRect(box);
                painter->setPen(inkHi);
                painter->drawText(box, Qt::AlignCenter, lbl);
            }
        }
    }

    // Potemkin Operational Sheaf Tear Arcs (hollow column + coral horizontal shear)
    if (m_showUpper && !m_sheafTears.empty()) {
        const QColor pCol = colPotemkin(light);
        for (const auto &arc : m_sheafTears) {
            const float hAnc = sampleCrustHeight(arc.ancLon, arc.ancLat);
            float xA, yA, zA, sxA, syA, dA, sA;
            float xT, yT, zT, sxT, syT, dT, sT;
            float xG, yG, zG, sxG, syG, dG, sG;
            mapPoint3D(arc.ancLon, arc.ancLat, hAnc, m_wrapAmt, xA, yA, zA);
            mapPoint3D(arc.ancLon, arc.ancLat, arc.yLift, m_wrapAmt, xT, yT, zT);
            mapPoint3D(arc.ghostLon, arc.ghostLat, arc.yLift, m_wrapAmt, xG, yG, zG);
            if (!project3D(xA, yA, zA, W, H, sxA, syA, dA, sA)) continue;
            if (!project3D(xT, yT, zT, W, H, sxT, syT, dT, sT)) continue;
            if (!project3D(xG, yG, zG, W, H, sxG, syG, dG, sG)) continue;

            QColor colDash = pCol;
            colDash.setAlpha(135);
            painter->setPen(QPen(colDash, 1.5, Qt::DashLine));
            painter->drawLine(QPointF(sxA, syA), QPointF(sxT, syT));

            painter->setPen(QPen(pCol, 2.0));
            painter->drawLine(QPointF(sxT, syT), QPointF(sxG, syG));
        }
    }

    // Clickable State-Space Nodes & Vertical Tethers
    struct NodeDraw {
        const StateNode *nd = nullptr;
        QPointF pt;
        QPointF foot;
        float depth = 0.f;
        float sc = 1.f;
    };
    std::vector<NodeDraw> nds;
    nds.reserve(m_nodes.size());

    for (const auto &nd : m_nodes) {
        if (nd.zone == QLatin1String("above") && !m_showUpper) continue;
        if (nd.zone == QLatin1String("crust") && !m_showCrust) continue;
        if (nd.zone == QLatin1String("below") && !m_showLower) continue;

        const float baseY = sampleCrustHeight(nd.x, nd.z);
        const float y3 = (nd.zone == QLatin1String("crust")) ? baseY : (baseY + nd.y);
        float wx, wy, wz, sx, sy, zd, sc;
        float fx, fy, fz, fsx, fsy, fzd, fsc;
        mapPoint3D(nd.x, nd.z, y3, m_wrapAmt, wx, wy, wz);
        mapPoint3D(nd.x, nd.z, baseY, m_wrapAmt, fx, fy, fz);
        if (!project3D(wx, wy, wz, W, H, sx, sy, zd, sc)) continue;
        if (!project3D(fx, fy, fz, W, H, fsx, fsy, fzd, fsc)) continue;
        nds.push_back(NodeDraw{&nd, QPointF(sx, sy), QPointF(fsx, fsy), zd, sc});
    }

    std::sort(nds.begin(), nds.end(), [](const NodeDraw &a, const NodeDraw &b) {
        return a.depth > b.depth;
    });

    QFont nodeFont(QStringLiteral("monospace"), 8);
    QFont nodeFontBold(QStringLiteral("monospace"), 8, QFont::Bold);

    for (const auto &item : nds) {
        const auto &nd = *item.nd;
        const QColor col = colorForKind(nd.kind, light);
        const bool isSel = (nd.id == m_selectedNodeId) || (!m_hoveredNodeId.isEmpty() && nd.id == m_hoveredNodeId);

        if (nd.zone != QLatin1String("crust")) {
            QColor tc = col;
            tc.setAlpha(isSel ? 230 : 120);
            painter->setPen(QPen(tc, isSel ? 2.0 : 1.2, Qt::DashLine));
            painter->drawLine(item.foot, item.pt);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(tc, 1.1));
            painter->drawEllipse(item.foot, 3.0 * double(item.sc), 3.0 * double(item.sc));
        }

        const double rad = double((5.4f * nd.radius + (isSel ? 2.0f : 0.f)) * item.sc);
        QRadialGradient halo(item.pt, rad * 2.4);
        QColor hc = col;
        hc.setAlpha(isSel ? 105 : 58);
        QColor hc0 = col;
        hc0.setAlpha(0);
        halo.setColorAt(0.0, hc);
        halo.setColorAt(1.0, hc0);
        painter->setPen(Qt::NoPen);
        painter->setBrush(halo);
        painter->drawEllipse(item.pt, rad * 2.4, rad * 2.4);

        painter->setBrush(nd.kind == QLatin1String("ghost") ? Qt::NoBrush : QBrush(col));
        painter->setPen(QPen(isSel ? inkHi : (nd.kind == QLatin1String("ghost") ? col : bgCol), isSel ? 2.0 : 1.3));
        if (nd.kind == QLatin1String("xeno")) {
            QPointF dm[4] = {
                QPointF(item.pt.x(), item.pt.y() - rad * 1.25),
                QPointF(item.pt.x() + rad * 1.15, item.pt.y()),
                QPointF(item.pt.x(), item.pt.y() + rad * 1.25),
                QPointF(item.pt.x() - rad * 1.15, item.pt.y()),
            };
            painter->drawPolygon(dm, 4);
        } else {
            painter->drawEllipse(item.pt, rad, rad);
        }

        painter->setFont(isSel ? nodeFontBold : nodeFont);
        painter->setPen(isSel ? inkHi : inkMid);
        const QString shortTag = nd.title.section(QStringLiteral("·"), 0, 0).trimmed();
        painter->drawText(QPointF(item.pt.x() + rad + 5.0, item.pt.y() + 3.5), shortTag);

        HitTarget nht;
        nht.id = nd.id;
        nht.pos = item.pt;
        nht.radius = float(std::max(14.0, rad + 8.0));
        nht.conceptId = nd.conceptId;
        nht.zone = nd.zone;
        nht.accent = col;
        nht.title = nd.title;
        nht.subtitle = nd.subtitle;
        for (int mi = 0; mi < nd.metrics.size() && mi < 4; ++mi) {
            const QVariantMap mm = nd.metrics[mi].toMap();
            nht.lines.append(mm.value(QStringLiteral("label")).toString() + QStringLiteral(": ") +
                             mm.value(QStringLiteral("value")).toString());
        }
        m_hitTargets.push_back(std::move(nht));
    }

    // Live Hover Highlight & Native Tooltip Card (works on all +y, 0, and -y points)
    if (m_hasHover && !m_dragging) {
        int bestIdx = -1;
        double bestD = 1e9;
        for (int i = 0; i < static_cast<int>(m_hitTargets.size()); ++i) {
            const auto &ht = m_hitTargets[static_cast<std::size_t>(i)];
            const double d = std::hypot(m_hoverPos.x() - ht.pos.x(), m_hoverPos.y() - ht.pos.y());
            if (d <= double(ht.radius) && d < bestD) {
                bestD = d;
                bestIdx = i;
            }
        }
        m_hoveredHitIdx = bestIdx;
        if (bestIdx >= 0) {
            const auto &ht = m_hitTargets[static_cast<std::size_t>(bestIdx)];
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(inkHi, 1.8));
            painter->drawEllipse(ht.pos, 9.5, 9.5);
            painter->setPen(QPen(ht.accent, 1.2));
            painter->drawEllipse(ht.pos, 12.5, 12.5);

            QFont fTitle(QStringLiteral("monospace"), 9, QFont::Bold);
            QFont fBody(QStringLiteral("monospace"), 8);
            QFontMetrics fmT(fTitle), fmB(fBody);

            const QString zoneTag = (ht.zone == QLatin1String("above"))
                                        ? QStringLiteral("[+y ABOVE]")
                                        : (ht.zone == QLatin1String("below") ? QStringLiteral("[−y BELOW]")
                                                                             : QStringLiteral("[0 CRUST]"));
            double cardW = std::max(double(fmT.horizontalAdvance(ht.title + QStringLiteral("  ") + zoneTag)),
                                    double(fmB.horizontalAdvance(ht.subtitle)));
            for (const QString &ln : ht.lines) cardW = std::max(cardW, double(fmB.horizontalAdvance(ln)));
            cardW = std::min(cardW + 22.0, double(W) - 24.0);
            const double lineH = 14.0;
            const double cardH = 14.0 + 16.0 + 14.0 + double(ht.lines.size()) * lineH + 6.0;

            double bx = ht.pos.x() + 16.0;
            double by = ht.pos.y() - cardH * 0.5;
            if (bx + cardW > double(W) - 10.0) bx = ht.pos.x() - cardW - 16.0;
            bx = std::clamp(bx, 10.0, std::max(10.0, double(W) - cardW - 10.0));
            by = std::clamp(by, 56.0, std::max(56.0, double(H) - cardH - 10.0));

            const QRectF card(bx, by, cardW, cardH);
            QColor cardBg = light ? QColor(248, 247, 242, 244) : QColor(12, 15, 22, 244);
            painter->setBrush(cardBg);
            painter->setPen(QPen(ht.accent, 1.2));
            painter->drawRect(card);
            painter->fillRect(QRectF(bx, by, 3.0, cardH), ht.accent);

            double cy = by + 16.0;
            painter->setFont(fTitle);
            painter->setPen(inkHi);
            painter->drawText(QPointF(bx + 10.0, cy), ht.title);
            painter->setPen(ht.accent);
            painter->drawText(QRectF(bx + 10.0, by + 4.0, cardW - 16.0, 16.0), Qt::AlignRight | Qt::AlignVCenter, zoneTag);

            cy += 14.0;
            painter->setFont(fBody);
            painter->setPen(inkMid);
            painter->drawText(QPointF(bx + 10.0, cy), ht.subtitle);

            painter->setPen(inkHi);
            for (const QString &ln : ht.lines) {
                cy += lineH;
                painter->drawText(QPointF(bx + 10.0, cy), ln);
            }
        }
    }
}

// ── Mouse / Hover / Wheel Interaction ─────────────────────────────────────────────────────────────

void ThickBraneItem::updateHoverAt(const QPointF &pos) {
    m_hasHover = true;
    m_hoverPos = pos;
    int nextIdx = -1;
    double bestD = 1e9;
    for (int i = 0; i < static_cast<int>(m_hitTargets.size()); ++i) {
        const auto &ht = m_hitTargets[static_cast<std::size_t>(i)];
        const double d = std::hypot(pos.x() - ht.pos.x(), pos.y() - ht.pos.y());
        if (d <= double(ht.radius) && d < bestD) {
            bestD = d;
            nextIdx = i;
        }
    }
    if (nextIdx != m_hoveredHitIdx) {
        m_hoveredHitIdx = nextIdx;
        setCursor(QCursor(nextIdx >= 0 ? Qt::PointingHandCursor : Qt::OpenHandCursor));
        update();
    }
}

void ThickBraneItem::hoverMoveEvent(QHoverEvent *event) {
    if (!m_dragging) updateHoverAt(event->position());
    event->accept();
}

void ThickBraneItem::hoverLeaveEvent(QHoverEvent *event) {
    m_hasHover = false;
    if (m_hoveredHitIdx >= 0) {
        m_hoveredHitIdx = -1;
        update();
    }
    unsetCursor();
    event->accept();
}

void ThickBraneItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        m_dragging = true;
        m_lastMouse = event->position();
        m_dragDist = 0.0;
        event->accept();
    }
}

void ThickBraneItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) return;
    const QPointF p = event->position();
    const double dx = p.x() - m_lastMouse.x();
    const double dy = p.y() - m_lastMouse.y();
    m_dragDist += std::hypot(dx, dy);
    m_lastMouse = p;
    m_yaw += float(dx) * 0.008f;
    m_pitch = std::clamp(m_pitch + float(dy) * 0.008f, -1.42f, 1.42f);
    update();
    event->accept();
}

void ThickBraneItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        const bool wasDragged = m_dragDist >= 6.0;
        m_dragging = false;
        if (wasDragged) update(); // Snap immediately to full antialiased mesh resolution
        if (m_dragDist < 6.0) {
            const QPointF mp = event->position();
            const HitTarget *best = nullptr;
            double bestD = 1e9;
            for (const auto &ht : m_hitTargets) {
                const double d = std::hypot(mp.x() - ht.pos.x(), mp.y() - ht.pos.y());
                if (d <= double(ht.radius) && d < bestD) {
                    bestD = d;
                    best = &ht;
                }
            }
            if (best) {
                if (best->tokenIdx >= 0) setActiveTokenIdx(best->tokenIdx);
                else selectNodeById(best->id);
            }
        }
        event->accept();
    }
}

void ThickBraneItem::mouseDoubleClickEvent(QMouseEvent *event) {
    const QPointF mp = event->position();
    for (const auto &ht : m_hitTargets) {
        if (ht.conceptId >= 0 && std::hypot(mp.x() - ht.pos.x(), mp.y() - ht.pos.y()) <= double(ht.radius)) {
            emit conceptFocusRequested(ht.conceptId);
            event->accept();
            return;
        }
    }
    resetCamera();
    event->accept();
}

void ThickBraneItem::wheelEvent(QWheelEvent *event) {
    const double dy = event->angleDelta().y();
    if (std::abs(dy) > 0.1) {
        m_zoom = std::clamp(m_zoom * (dy > 0.0 ? 1.08f : 0.92f), 0.62f, 1.90f);
        update();
    }
    event->accept();
}

// ── ThickBraneSliceItem (Synchronized 2D Geological Cross-Section) ────────────────────────────────

ThickBraneSliceItem::ThickBraneSliceItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
}

void ThickBraneSliceItem::setThickBrane(ThickBraneItem *item) {
    if (m_thick == item) return;
    if (m_thick) disconnect(m_thick, nullptr, this, nullptr);
    m_thick = item;
    if (m_thick) {
        connect(m_thick, &ThickBraneItem::sliceRedrawRequested, this, [this]() { update(); });
        connect(m_thick, &ThickBraneItem::telemetryChanged, this, [this]() { update(); });
        connect(m_thick, &ThickBraneItem::viewChanged, this, [this]() { update(); });
    }
    emit thickBraneChanged();
    update();
}

void ThickBraneSliceItem::setBgColor(const QColor &c) {
    if (m_bg == c) return;
    m_bg = c;
    emit bgColorChanged();
    update();
}

void ThickBraneSliceItem::paint(QPainter *painter) {
    const double W = width();
    const double H = height();
    if (W < 4.0 || H < 4.0) return;

    const bool light = (0.299 * m_bg.redF() + 0.587 * m_bg.greenF() + 0.114 * m_bg.blueF()) > 0.52;
    const QColor bgCol = m_bg.isValid() ? m_bg : (light ? QColor(QStringLiteral("#F5F4EF")) : QColor(QStringLiteral("#090B10")));
    const QColor inkHi = light ? QColor(QStringLiteral("#0F172A")) : QColor(QStringLiteral("#F1F5F9"));
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->fillRect(QRectF(0, 0, W, H), bgCol);

    if (!m_thick || !m_thick->valid()) return;

    const float vSlice = float(m_thick->slicePos());
    const double midY = H * 0.52;
    const double scaleY = H * 0.44;
    const auto xOf = [&](float u) { return ((double(u) + 1.0) * 0.5) * (W - 20.0) + 10.0; };
    const auto yOf = [&](float y) { return midY - double(y) * scaleY; };

    const QColor cUpper = colXeno(light);
    const QColor cCrust = colCrust(light);
    const QColor cLower = colSink(light);
    constexpr int kSteps = 119;

    if (m_thick->showUpper()) {
        QPainterPath fillP, strokeP;
        for (int i = 0; i <= kSteps; ++i) {
            const float u = -1.f + 2.f * float(i) / float(kSteps);
            const float yt = m_thick->sampleCrustHeight(u, vSlice) + m_thick->sampleUpperThickness(u, vSlice);
            if (i == 0) { fillP.moveTo(xOf(u), yOf(yt)); strokeP.moveTo(xOf(u), yOf(yt)); }
            else { fillP.lineTo(xOf(u), yOf(yt)); strokeP.lineTo(xOf(u), yOf(yt)); }
        }
        for (int i = kSteps; i >= 0; --i) {
            const float u = -1.f + 2.f * float(i) / float(kSteps);
            fillP.lineTo(xOf(u), yOf(m_thick->sampleCrustHeight(u, vSlice)));
        }
        fillP.closeSubpath();
        QColor fc = cUpper;
        fc.setAlpha(46);
        painter->fillPath(fillP, fc);
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(cUpper, 1.8));
        painter->drawPath(strokeP);
    }

    if (m_thick->showLower()) {
        QPainterPath fillP, strokeP;
        for (int i = 0; i <= kSteps; ++i) {
            const float u = -1.f + 2.f * float(i) / float(kSteps);
            const float yb = -m_thick->sampleLowerThickness(u, vSlice);
            if (i == 0) { fillP.moveTo(xOf(u), yOf(yb)); strokeP.moveTo(xOf(u), yOf(yb)); }
            else { fillP.lineTo(xOf(u), yOf(yb)); strokeP.lineTo(xOf(u), yOf(yb)); }
        }
        for (int i = kSteps; i >= 0; --i) {
            const float u = -1.f + 2.f * float(i) / float(kSteps);
            fillP.lineTo(xOf(u), yOf(m_thick->sampleCrustHeight(u, vSlice)));
        }
        fillP.closeSubpath();
        QColor fc = cLower;
        fc.setAlpha(46);
        painter->fillPath(fillP, fc);
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(cLower, 1.8));
        painter->drawPath(strokeP);
    }

    // Crust datum curve
    if (m_thick->showCrust()) {
        QPainterPath crustP;
        for (int i = 0; i <= kSteps; ++i) {
            const float u = -1.f + 2.f * float(i) / float(kSteps);
            const float yc = m_thick->sampleCrustHeight(u, vSlice);
            if (i == 0) crustP.moveTo(xOf(u), yOf(yc));
            else crustP.lineTo(xOf(u), yOf(yc));
        }
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(cCrust, 2.0));
        painter->drawPath(crustP);
    }

    // Nearby nodes projected onto slice
    for (const auto &nd : m_thick->stateNodes()) {
        const float dz = std::abs(nd.z - vSlice);
        if (dz > 0.55f) continue;
        QColor nc = colorForKind(nd.kind, light);
        nc.setAlpha(int(std::clamp(1.f - dz / 0.55f, 0.25f, 1.f) * 255.f));
        const float ny = (nd.zone == QLatin1String("crust"))
                             ? m_thick->sampleCrustHeight(nd.x, vSlice)
                             : (m_thick->sampleCrustHeight(nd.x, vSlice) + nd.y);
        painter->setPen(Qt::NoPen);
        painter->setBrush(nc);
        painter->drawEllipse(QPointF(xOf(nd.x), yOf(ny)), 3.8, 3.8);
    }

    // Active token drop-line & marker
    if (m_thick->activeRawStep()) {
        const QPointF pt = m_thick->tokenPlaneCoord(m_thick->activeTokenIdx());
        const float tu = float(pt.x());
        const float hc = m_thick->sampleCrustHeight(tu, vSlice);
        const float ty = hc + m_thick->activeSplit().altitudeY;
        painter->setPen(QPen(inkHi, 1.3, Qt::DotLine));
        painter->drawLine(QPointF(xOf(tu), yOf(hc)), QPointF(xOf(tu), yOf(ty)));
        const QColor tc = (m_thick->activeSplit().altitudeY > 0.14f)
                              ? cUpper
                              : (m_thick->activeSplit().altitudeY < -0.14f ? cLower : cCrust);
        painter->setBrush(tc);
        painter->setPen(QPen(inkHi, 1.3));
        painter->drawEllipse(QPointF(xOf(tu), yOf(ty)), 4.8, 4.8);
    }

    QFont f(QStringLiteral("monospace"), 8, QFont::Bold);
    painter->setFont(f);
    painter->setPen(cUpper);
    painter->drawText(QPointF(7, 13), QStringLiteral("+τ₊(x) Xeno/Op"));
    painter->setPen(cCrust);
    painter->drawText(QPointF(W - 64, midY - 5), QStringLiteral("y=0 Crust"));
    painter->setPen(cLower);
    painter->drawText(QPointF(7, H - 6), QStringLiteral("−τ₋(x) Machinery/Sinks"));
}

#include "concept_brane.h"
#include "autobrane_flight.h"
#include "brane_palette.h"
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
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLatScale = 0.46f * kPi;
constexpr float kFlatSX = 1.72f;
constexpr float kFlatSZ = 0.94f;
constexpr float kBraneHScale = 0.78f;

struct V3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline V3 operator-(const V3 &a, const V3 &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 vcross(const V3 &a, const V3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double vdot(const V3 &a, const V3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double vnorm(const V3 &a) { return std::sqrt(vdot(a, a)); }

// Exact symmetric Jacobi eigensolver for M x M Gram matrix (M <= 128) -> top 3 eigenvectors
void jacobiTop3Eigen(std::vector<double> &A, int n, std::vector<double> &outVecs3) {
    std::vector<double> V(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) V[static_cast<std::size_t>(i) * n + i] = 1.0;

    for (int sweep = 0; sweep < 36; ++sweep) {
        double maxOff = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[static_cast<std::size_t>(p) * n + q];
                maxOff = std::max(maxOff, std::abs(apq));
                if (std::abs(apq) < 1e-12) continue;
                const double app = A[static_cast<std::size_t>(p) * n + p];
                const double aqq = A[static_cast<std::size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[static_cast<std::size_t>(p) * n + p] = app - t * apq;
                A[static_cast<std::size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<std::size_t>(p) * n + q] = 0.0;
                A[static_cast<std::size_t>(q) * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<std::size_t>(r) * n + p];
                    const double arq = A[static_cast<std::size_t>(r) * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[static_cast<std::size_t>(r) * n + p] = nrp;
                    A[static_cast<std::size_t>(p) * n + r] = nrp;
                    A[static_cast<std::size_t>(r) * n + q] = nrq;
                    A[static_cast<std::size_t>(q) * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    const double vrp = V[static_cast<std::size_t>(r) * n + p];
                    const double vrq = V[static_cast<std::size_t>(r) * n + q];
                    V[static_cast<std::size_t>(r) * n + p] = c * vrp - s * vrq;
                    V[static_cast<std::size_t>(r) * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (maxOff < 1e-10) break;
    }

    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return A[static_cast<std::size_t>(i) * n + i] > A[static_cast<std::size_t>(j) * n + j];
    });

    outVecs3.assign(static_cast<std::size_t>(n) * 3, 0.0);
    for (int k = 0; k < 3 && k < n; ++k) {
        const int col = order[static_cast<std::size_t>(k)];
        for (int r = 0; r < n; ++r) {
            outVecs3[static_cast<std::size_t>(r) * 3 + k] = V[static_cast<std::size_t>(r) * n + col];
        }
    }
}

// Blueprint Fit signed residual color: Indigo Valley (< 0) -> Emerald Locked (~ 0) -> Coral Overshoot (> 0)
BranePalette::RGB sampleResidualRgb(float delta, float hAct, bool light) {
    // delta in [-1, 1] scaled for crisp visual contrast
    const float d = std::clamp(delta * 3.8f, -1.f, 1.f);
    const BranePalette::RGB indigo = light ? BranePalette::hex(0x4338CA) : BranePalette::hex(0x6366F1);
    const BranePalette::RGB emerald = light ? BranePalette::hex(0x059669) : BranePalette::hex(0x10B981);
    const BranePalette::RGB coral = light ? BranePalette::hex(0xE11D48) : BranePalette::hex(0xF43F5E);
    const BranePalette::RGB floorC = light ? BranePalette::hex(0xD8D7CE) : BranePalette::hex(0x101829);

    BranePalette::RGB c = (d >= 0.f) ? BranePalette::lerpRgb(emerald, coral, d)
                                     : BranePalette::lerpRgb(emerald, indigo, -d);
    // Blend low-elevation neutral plains gently toward floor tone so mountains & craters pop
    const float signal = std::clamp(std::max(hAct * 1.15f, std::abs(d) * 0.95f), 0.f, 1.f);
    return BranePalette::lerpRgb(floorC, c, 0.25f + 0.75f * signal);
}

QColor shadeLitRgb(const BranePalette::RGB &base, const V3 &nView, bool light, float alphaF = 1.f) {
    V3 n = nView;
    if (n.z < 0.0) { n.x = -n.x; n.y = -n.y; n.z = -n.z; }
    const double len = std::max(1e-8, vnorm(n));
    n.x /= len; n.y /= len; n.z /= len;
    const double key = std::max(0.0, n.x * -0.42 + n.y * 0.72 + n.z * 0.55);
    const double fill = std::max(0.0, n.x * 0.58 + n.y * 0.28 + n.z * 0.76);
    const double halfV = std::max(0.0, n.x * -0.22 + n.y * 0.44 + n.z * 0.87);
    const double spec = std::pow(halfV, 18.0) * (light ? 0.12 : 0.20);
    const double shade = light ? (0.68 + 0.28 * key + 0.10 * fill)
                               : (0.48 + 0.44 * key + 0.16 * fill);
    return QColor(int(std::clamp(base.r * shade + spec, 0.0, 1.0) * 255.0),
                  int(std::clamp(base.g * shade + spec, 0.0, 1.0) * 255.0),
                  int(std::clamp(base.b * shade + spec, 0.0, 1.0) * 255.0),
                  int(std::clamp(alphaF, 0.f, 1.f) * 255.f));
}

}  // namespace

// ── ConceptBraneItem Implementation ───────────────────────────────────────────────────────────────

ConceptBraneItem::ConceptBraneItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);

    m_animTimer.setInterval(16);
    connect(&m_animTimer, &QTimer::timeout, this, [this]() {
        bool dirty = false;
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
        if (dirty) update();
        else m_animTimer.stop();
    });
}

ConceptBraneItem::~ConceptBraneItem() {
    if (m_extractReply) m_extractReply->abort();
    if (m_simdReply) m_simdReply->abort();
}

void ConceptBraneItem::ensureAnimTimer() {
    if (!m_animTimer.isActive()) m_animTimer.start();
}

void ConceptBraneItem::setSource(QObject *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(src)) {
        connect(ab, &AutobraneFlightItem::packChanged, this, [this]() {
            if (isVisible()) refreshFromSource();
        });
        connect(ab, &AutobraneFlightItem::flightChanged, this, [this]() {
            if (isVisible() && m_usingCustomFocal && m_customDepthZ.empty()) focusLiveFlightState();
        });
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(src)) {
        connect(xb, &XenobraneStudioItem::bundleChanged, this, [this]() {
            if (isVisible()) refreshFromSource();
        });
        connect(xb, &XenobraneStudioItem::flightChanged, this, [this]() {
            if (isVisible() && m_usingCustomFocal && m_customDepthZ.empty()) focusLiveFlightState();
        });
    }
    emit sourceChanged();
    refreshFromSource();
}

void ConceptBraneItem::setApiBaseUrl(const QString &url) {
    if (m_apiBaseUrl == url) return;
    m_apiBaseUrl = url;
    emit apiChanged();
}

void ConceptBraneItem::setModelKey(const QString &key) {
    if (m_modelKey == key) return;
    m_modelKey = key;
    emit apiChanged();
}

void ConceptBraneItem::setModelLoaded(bool loaded) {
    if (m_modelLoaded == loaded) return;
    m_modelLoaded = loaded;
    emit apiChanged();
}

void ConceptBraneItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit styleChanged();
    update();
}

void ConceptBraneItem::setBgColor(const QColor &c) {
    if (m_bgColor == c) return;
    m_bgColor = c;
    emit styleChanged();
    update();
}

void ConceptBraneItem::setConceptId(int id) {
    focusConcept(id);
}

void ConceptBraneItem::setWrapGlobe(bool v) {
    const float tgt = v ? 1.f : 0.f;
    if (std::abs(m_wrapTarget - tgt) < 1e-4f) return;
    m_wrapTarget = tgt;
    emit modeChanged();
    ensureAnimTimer();
}

void ConceptBraneItem::toggleWrapGlobe() {
    setWrapGlobe(!wrapGlobe());
}

void ConceptBraneItem::setColorMode(const QString &mode) {
    const QString m = mode.trimmed().toLower();
    if (m != QLatin1String("height") && m != QLatin1String("residual")) return;
    if (m_colorMode == m) return;
    m_colorMode = m;
    emit modeChanged();
    update();
}

void ConceptBraneItem::setBinSizeDeg(double deg) {
    const float clamped = std::clamp(float(deg), 4.f, 26.f);
    if (std::abs(m_binSizeDeg - clamped) < 0.05f) return;
    m_binSizeDeg = clamped;
    emit modeChanged();
    splatFieldsToGrid();
    update();
}

void ConceptBraneItem::setShowRefWire(bool v) {
    if (m_showRefWire == v) return;
    m_showRefWire = v;
    emit modeChanged();
    update();
}

void ConceptBraneItem::setShowWire(bool v) {
    if (m_showWire == v) return;
    m_showWire = v;
    emit modeChanged();
    update();
}

void ConceptBraneItem::setShowLabels(bool v) {
    if (m_showLabels == v) return;
    m_showLabels = v;
    emit modeChanged();
    update();
}

void ConceptBraneItem::setAutoSpin(bool v) {
    if (m_autoSpin == v) return;
    m_autoSpin = v;
    if (m_autoSpin) ensureAnimTimer();
    emit modeChanged();
}

void ConceptBraneItem::setCompareModelId(const QString &id) {
    if (m_compareModelId == id) return;
    m_compareModelId = id;
    if (!m_compareModelId.isEmpty()) m_colorMode = QStringLiteral("residual");
    else m_colorMode = QStringLiteral("height");
    emit modeChanged();
    rebuildFocalBrane();
}

void ConceptBraneItem::setShowSimdPins(bool v) {
    if (m_showSimdPins == v) return;
    m_showSimdPins = v;
    emit simdScanChanged();
    update();
}

void ConceptBraneItem::setClickToMine(bool v) {
    if (m_clickToMine == v) return;
    m_clickToMine = v;
    setCursor(v ? Qt::CrossCursor : Qt::ArrowCursor);
    emit modeChanged();
    update();
}

void ConceptBraneItem::setClickMineMode(const QString &mode) {
    if (mode != QStringLiteral("simd") && mode != QStringLiteral("hybrid")) return;
    if (m_clickMineMode == mode) return;
    m_clickMineMode = mode;
    emit modeChanged();
}

std::vector<float> ConceptBraneItem::lonLatToFocalZ(float lon, float lat) const {
    const int K = m_snap.kDim;
    if (K <= 0 || static_cast<int>(m_activeFocalZ.size()) != K ||
        m_basisQ.size() != static_cast<std::size_t>(K) * 3) {
        return {};
    }
    const float th = lon * kPi;
    const float ph = lat * kLatScale;
    const float cp = std::cos(ph);
    const float dx = cp * std::cos(th) * m_sdP[0];
    const float dy = cp * std::sin(th) * m_sdP[1];
    const float dz = std::sin(ph) * m_sdP[2];

    std::vector<float> tanDir(static_cast<std::size_t>(K));
    double tanSq = 0.0;
    for (int k = 0; k < K; ++k) {
        const float tv = dx * m_basisQ[static_cast<std::size_t>(k) * 3 + 0] +
                         dy * m_basisQ[static_cast<std::size_t>(k) * 3 + 1] +
                         dz * m_basisQ[static_cast<std::size_t>(k) * 3 + 2];
        tanDir[static_cast<std::size_t>(k)] = tv;
        tanSq += double(tv) * double(tv);
    }
    const float invT = 1.f / std::max(1e-8f, float(std::sqrt(tanSq)));
    constexpr float radiusStep = 0.76f;
    std::vector<float> out(static_cast<std::size_t>(K));
    double zSq = 0.0;
    for (int k = 0; k < K; ++k) {
        const float v = m_activeFocalZ[static_cast<std::size_t>(k)] + radiusStep * tanDir[static_cast<std::size_t>(k)] * invT;
        out[static_cast<std::size_t>(k)] = v;
        zSq += double(v) * double(v);
    }
    const float invZ = 1.f / std::max(1e-8f, float(std::sqrt(zSq)));
    for (int k = 0; k < K; ++k) out[static_cast<std::size_t>(k)] *= invZ;
    return out;
}

bool ConceptBraneItem::pickSurfaceLonLat(const QPointF &pt, float &outLon, float &outLat) const {
    if (static_cast<int>(m_surfScr.size()) != kGridSize ||
        static_cast<int>(m_surfDepth.size()) != kGridSize) {
        return false;
    }
    int bestGi = -1;
    double bestD2 = 34.0 * 34.0;
    float bestDepth = -1e9f;
    for (int gi = 0; gi < kGridSize; ++gi) {
        if (!m_surfValid[static_cast<std::size_t>(gi)]) continue;
        const double dx = m_surfScr[static_cast<std::size_t>(gi)].x() - pt.x();
        const double dy = m_surfScr[static_cast<std::size_t>(gi)].y() - pt.y();
        const double d2 = dx * dx + dy * dy;
        if (d2 < bestD2 && (bestGi < 0 || m_surfDepth[static_cast<std::size_t>(gi)] > bestDepth - 0.15f)) {
            bestD2 = d2;
            bestDepth = m_surfDepth[static_cast<std::size_t>(gi)];
            bestGi = gi;
        }
    }
    if (bestGi < 0) return false;
    const int iy = bestGi / kGridLon;
    const int ix = bestGi % kGridLon;
    outLon = -1.f + 2.f * (float(ix) / float(kGridLon - 1));
    outLat = -1.f + 2.f * (float(iy) / float(kGridLat - 1));
    return true;
}

void ConceptBraneItem::rebuildSimdPinsList() {
    m_simdPinsList.clear();
    std::set<QString> seen;
    // Show user-clicked mined pins first, then peaks, then others
    std::vector<int> order(m_simdPins.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [this](int a, int b) {
        const auto &pa = m_simdPins[static_cast<std::size_t>(a)];
        const auto &pb = m_simdPins[static_cast<std::size_t>(b)];
        if (pa.isUserMined != pb.isUserMined) return pa.isUserMined;
        if (pa.isPeak != pb.isPeak) return pa.isPeak;
        return pa.height > pb.height;
    });
    for (int idx : order) {
        const auto &pin = m_simdPins[static_cast<std::size_t>(idx)];
        if (pin.label.isEmpty() || !seen.insert(pin.label).second) continue;
        QVariantMap m;
        m["label"] = pin.label;
        m["simdLabel"] = pin.simdLabel;
        m["patchscopeLabel"] = pin.patchscopeLabel;
        m["confidence"] = double(pin.confidence);
        m["basinId"] = pin.basinId;
        m["isPeak"] = pin.isPeak;
        m["isUserMined"] = pin.isUserMined;
        m_simdPinsList.append(m);
    }
}

void ConceptBraneItem::mineAtLonLat(float lon, float lat, const QString &mode) {
    if (!m_snap.valid || m_activeFocalZ.empty()) return;
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab || m_apiBaseUrl.isEmpty()) {
        m_simdScanStatus = tr("Connect to an active Autobrane model to Click-to-Mine");
        emit simdScanChanged();
        return;
    }

    const std::vector<float> z = lonLatToFocalZ(lon, lat);
    if (z.empty()) return;
    int hiddenDim = 0;
    const std::vector<float> liftedH = ab->liftKBatchToResiduals(z, 1, -1, &hiddenDim);
    if (hiddenDim <= 0 || static_cast<int>(liftedH.size()) != hiddenDim) {
        m_simdScanStatus = tr("Fitted Autobrane pack (W_PK^+) required for Click-to-Mine");
        emit simdScanChanged();
        return;
    }

    const float hAt = sampleField(m_gridHeight, lon, lat);
    QByteArray rawBytes(reinterpret_cast<const char *>(liftedH.data()),
                        static_cast<int>(liftedH.size() * sizeof(float)));
    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["count"] = 1;
    payload["hidden_dim"] = hiddenDim;
    payload["residuals_b64"] = QString::fromLatin1(rawBytes.toBase64());
    payload["mode"] = mode;
    payload["top_k"] = 5;
    payload["patchscope_limit"] = 1;
    payload["contrastive_alpha"] = 0.72;
    payload["dedup_cos_thresh"] = 0.99;
    payload["subtract_batch_mean"] = false;
    payload["wait"] = false;

    m_simdScanStatus = tr("Mining clicked coordinate (%1°, %2°)…")
                           .arg(lon * 180.f, 0, 'f', 0).arg(lat * 90.f, 0, 'f', 0);
    emit simdScanChanged();

    QNetworkRequest req{QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/super_selfie"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(20000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, lon, lat, hAt, z]() {
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        if (netErr != QNetworkReply::NoError || body.isEmpty() || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString srvErr = obj.value(QStringLiteral("error")).toString();
            m_simdScanStatus = tr("Click-to-Mine failed: %1").arg(srvErr.isEmpty() ? errStr : srvErr);
            emit simdScanChanged();
            return;
        }
        const QJsonArray posArr = obj.value(QStringLiteral("positions")).toArray();
        if (posArr.isEmpty()) return;
        const QJsonObject po = posArr[0].toObject();
        SimdBranePin pin;
        pin.lon = lon;
        pin.lat = lat;
        pin.height = hAt;
        pin.label = po.value(QStringLiteral("label")).toString();
        pin.simdLabel = po.value(QStringLiteral("simd_label")).toString();
        pin.patchscopeLabel = po.value(QStringLiteral("patchscope_label")).toString();
        pin.confidence = float(po.value(QStringLiteral("confidence")).toDouble(0.0));
        pin.saliency = float(po.value(QStringLiteral("saliency")).toDouble(0.0));
        pin.basinId = static_cast<int>(m_simdPins.size());
        pin.isPeak = true;
        pin.isUserMined = true;
        pin.zVec = z;
        m_simdPins.push_back(std::move(pin));
        rebuildSimdPinsList();
        m_showSimdPins = true;
        const double latMs = obj.value(QStringLiteral("latency_ms")).toDouble(0.0);
        m_simdScanStatus = tr("Mined \"%1\" at (%2°, %3°) in %4 ms · Double-click pin to enter")
                               .arg(m_simdPins.back().label)
                               .arg(lon * 180.f, 0, 'f', 0)
                               .arg(lat * 90.f, 0, 'f', 0)
                               .arg(latMs, 0, 'f', 1);
        emit simdScanChanged();
        update();
    });
}

void ConceptBraneItem::setDepthIndex(int idx) {
    if (m_customDepthZ.empty()) return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_customDepthZ.size()) - 1);
    if (m_depthIndex == clamped) return;
    m_depthIndex = clamped;
    m_customFocalZ = m_customDepthZ[static_cast<std::size_t>(m_depthIndex)];
    emit trajectoryChanged();
    rebuildFocalBrane();
}

QString ConceptBraneItem::activeDepthLabel() const {
    if (m_depthIndex >= 0 && m_depthIndex < m_customDepthLabels.size()) {
        return m_customDepthLabels[m_depthIndex];
    }
    return QStringLiteral("L%1").arg(m_depthIndex);
}

void ConceptBraneItem::setSnapshotDirect(const ConceptSpaceSnapshot &snap) {
    m_snap = snap;
    m_compareModels.clear();
    for (const auto &mem : m_snap.members) {
        QVariantMap mm;
        mm["id"] = mem.modelId;
        mm["name"] = mem.displayName;
        mm["color"] = mem.themeColor.name();
        m_compareModels.append(mm);
    }
    if (!m_snap.members.empty() && m_compareModelId.isEmpty()) {
        m_compareModelId = m_snap.members[0].modelId;
        m_colorMode = QStringLiteral("residual");
    }
    if (!m_usingCustomFocal) {
        if (m_conceptId < 0 || m_conceptId >= m_snap.conceptCount) {
            m_conceptId = std::clamp(m_snap.defaultFocalId, 0, std::max(0, m_snap.conceptCount - 1));
        }
    }
    emit snapshotChanged();
    rebuildFocalBrane();
}

void ConceptBraneItem::refreshFromSource() {
    ConceptSpaceSnapshot snap;
    if (auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data())) {
        snap = ab->buildConceptSnapshot();
        if (m_modelKey.isEmpty()) setModelKey(ab->modelKey());
    } else if (auto *xb = qobject_cast<XenobraneStudioItem *>(m_source.data())) {
        snap = xb->buildConceptSnapshot();
    }
    if (!snap.valid) return;
    setSnapshotDirect(snap);
}

void ConceptBraneItem::focusConcept(int id) {
    if (!m_snap.valid || m_snap.conceptCount <= 0) return;
    const int target = std::clamp(id, 0, m_snap.conceptCount - 1);
    if (!m_usingCustomFocal && m_conceptId == target && !m_conceptName.isEmpty()) return;
    if (!m_usingCustomFocal && m_conceptId >= 0 && m_conceptId != target) {
        m_history.push_back(m_conceptId);
        if (m_history.size() > 32) m_history.erase(m_history.begin());
    }
    m_usingCustomFocal = false;
    m_customFocalZ.clear();
    m_customDepthZ.clear();
    m_customDepthLabels.clear();
    m_depthIndex = 0;
    m_conceptId = target;
    clearSimdScan();
    emit trajectoryChanged();
    emit conceptChanged();
    emit conceptSelected(target);
    rebuildFocalBrane();
}

void ConceptBraneItem::goBack() {
    if (m_history.empty()) return;
    const int prev = m_history.back();
    m_history.pop_back();
    m_usingCustomFocal = false;
    m_customFocalZ.clear();
    m_customDepthZ.clear();
    m_customDepthLabels.clear();
    m_conceptId = std::clamp(prev, 0, std::max(0, m_snap.conceptCount - 1));
    clearSimdScan();
    emit trajectoryChanged();
    emit conceptChanged();
    rebuildFocalBrane();
}

void ConceptBraneItem::setCameraPreset(const QString &preset) {
    const QString p = preset.trimmed().toLower();
    if (p == QLatin1String("top")) {
        m_yaw = 0.0f;
        m_pitch = 1.44f;
        m_zoom = 1.04f;
    } else if (p == QLatin1String("horizon")) {
        m_yaw = 0.0f;
        m_pitch = 0.14f;
        m_zoom = 1.02f;
    } else {
        m_yaw = -0.22f;
        m_pitch = 0.44f;
        m_zoom = 0.96f;
    }
    update();
}

void ConceptBraneItem::resetCamera() {
    setCameraPreset(QStringLiteral("panoramic"));
}

void ConceptBraneItem::focusLiveFlightState() {
    refreshFromSource();
    if (!m_snap.valid || !m_snap.hasLiveFocal || static_cast<int>(m_snap.liveFocalZ.size()) != m_snap.kDim) {
        return;
    }
    if (!m_usingCustomFocal && m_conceptId >= 0) m_history.push_back(m_conceptId);
    m_usingCustomFocal = true;
    m_customFocalZ = m_snap.liveFocalZ;
    m_customDepthZ.clear();
    m_customDepthLabels.clear();
    m_depthIndex = 0;
    m_conceptName = m_snap.liveFocalLabel.isEmpty() ? tr("Live Thought State") : m_snap.liveFocalLabel;
    m_conceptDomain = tr("Live Flight Focal Autobrane");
    m_conceptDomainColor = m_accent;
    clearSimdScan();
    emit trajectoryChanged();
    emit conceptChanged();
    rebuildFocalBrane();
}

void ConceptBraneItem::probeCustomConcept(const QString &text) {
    const QString trimmed = text.trimmed();
    if (trimmed.isEmpty() || m_apiBaseUrl.isEmpty()) return;
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab || !m_snap.valid) return;

    if (m_extractReply) {
        m_extractReply->abort();
        m_extractReply->deleteLater();
        m_extractReply = nullptr;
    }

    QJsonObject body;
    if (!m_modelKey.isEmpty()) body["model"] = m_modelKey;
    QJsonArray prompts;
    prompts.append(trimmed);
    body["prompts"] = prompts;
    body["pool"] = QStringLiteral("mean");

    QNetworkRequest req{QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/extract"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(30000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    m_extractReply = reply;
    emit trajectoryChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, trimmed]() {
        if (m_extractReply == reply) m_extractReply = nullptr;
        const QByteArray raw = reply->readAll();
        const auto err = reply->error();
        reply->deleteLater();

        if (err != QNetworkReply::NoError || raw.isEmpty()) {
            emit trajectoryChanged();
            return;
        }
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (!obj.value(QStringLiteral("ok")).toBool(false)) {
            emit trajectoryChanged();
            return;
        }
        const int nLayers = obj.value(QStringLiteral("num_layers")).toInt(0);
        const int H = obj.value(QStringLiteral("hidden_dim")).toInt(0);
        const QByteArray f32Bytes = QByteArray::fromBase64(obj.value(QStringLiteral("data_b64")).toString().toLatin1());
        if (nLayers <= 0 || H <= 0 || f32Bytes.size() < nLayers * H * int(sizeof(float))) {
            emit trajectoryChanged();
            return;
        }
        const float *hData = reinterpret_cast<const float *>(f32Bytes.constData());
        auto *abPtr = qobject_cast<AutobraneFlightItem *>(m_source.data());
        if (!abPtr) {
            emit trajectoryChanged();
            return;
        }

        const QJsonArray lblArr = obj.value(QStringLiteral("layer_labels")).toArray();
        std::vector<std::vector<float>> depthZ;
        QStringList depthLbls;
        for (int d = 0; d < nLayers; ++d) {
            std::vector<float> z = abPtr->projectResidualToK(hData + static_cast<std::size_t>(d) * H, H, d);
            if (static_cast<int>(z.size()) == m_snap.kDim) {
                depthZ.push_back(std::move(z));
                depthLbls.append((d < lblArr.size()) ? lblArr[d].toString() : QStringLiteral("D%1").arg(d));
            }
        }
        if (depthZ.empty()) {
            emit trajectoryChanged();
            return;
        }

        if (!m_usingCustomFocal && m_conceptId >= 0) m_history.push_back(m_conceptId);
        m_usingCustomFocal = true;
        m_customDepthZ = std::move(depthZ);
        m_customDepthLabels = std::move(depthLbls);
        m_depthIndex = std::clamp(static_cast<int>(m_customDepthZ.size()) / 2, 0,
                                  static_cast<int>(m_customDepthZ.size()) - 1);
        m_customFocalZ = m_customDepthZ[static_cast<std::size_t>(m_depthIndex)];
        m_conceptName = trimmed;
        m_conceptDomain = tr("Custom Focal Autobrane (%1 layers)").arg(m_customDepthZ.size());
        m_conceptDomainColor = m_accent;
        clearSimdScan();
        emit trajectoryChanged();
        emit conceptChanged();
        rebuildFocalBrane();
    });
}

void ConceptBraneItem::clearSimdScan() {
    if (m_simdReply) {
        m_simdReply->abort();
        m_simdReply->deleteLater();
        m_simdReply = nullptr;
    }
    m_simdPins.clear();
    m_simdPinsList.clear();
    m_simdScanStatus.clear();
    emit simdScanChanged();
    update();
}

void ConceptBraneItem::runSimdBraneScan(const QString &mode, int numPoints) {
    if (!m_snap.valid || m_activeFocalZ.empty() ||
        m_basisQ.size() != static_cast<std::size_t>(m_snap.kDim) * 3) {
        m_simdScanStatus = tr("Focal brane not ready");
        emit simdScanChanged();
        return;
    }
    auto *ab = qobject_cast<AutobraneFlightItem *>(m_source.data());
    if (!ab || m_apiBaseUrl.isEmpty()) {
        m_simdScanStatus = tr("Connect to an active Autobrane model to run Concept Scan");
        emit simdScanChanged();
        return;
    }

    if (m_simdReply) {
        m_simdReply->abort();
        m_simdReply->deleteLater();
        m_simdReply = nullptr;
    }

    // 1. Guaranteed Every-Peak 5x5 Local-Maxima Detector across the 360° focal brane!
    //    Ensures EVERY true mountain peak on the surface is mined and labeled first!
    const int N = std::clamp(numPoints, 12, 96);
    struct SampleLoc { float lon; float lat; float h; bool isPeak; };
    std::vector<SampleLoc> locs;
    locs.reserve(static_cast<std::size_t>(N));

    if (m_gridHeight.size() == static_cast<std::size_t>(kGridSize)) {
        float minH = 1e9f, maxH = -1e9f;
        for (float v : m_gridHeight) { minH = std::min(minH, v); maxH = std::max(maxH, v); }
        const float promFloor = minH + 0.16f * std::max(0.05f, maxH - minH);

        std::vector<SampleLoc> peaks;
        for (int iy = 1; iy < kGridLat - 1; ++iy) {
            for (int ix = 0; ix < kGridLon; ++ix) {
                const float h = m_gridHeight[static_cast<std::size_t>(iy) * kGridLon + ix];
                if (h < promFloor) continue;
                bool isMax = true;
                for (int dy = -2; dy <= 2 && isMax; ++dy) {
                    const int ny = iy + dy;
                    if (ny < 0 || ny >= kGridLat) continue;
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = (ix + dx + kGridLon) % kGridLon;
                        const float nh = m_gridHeight[static_cast<std::size_t>(ny) * kGridLon + nx];
                        if (nh > h + 1e-5f || (std::abs(nh - h) <= 1e-5f && (ny < iy || (ny == iy && nx < ix)))) {
                            isMax = false;
                            break;
                        }
                    }
                }
                if (isMax) {
                    const float lon = -1.f + 2.f * (float(ix) / float(kGridLon - 1));
                    const float lat = -1.f + 2.f * (float(iy) / float(kGridLat - 1));
                    peaks.push_back({lon, lat, h, true});
                }
            }
        }
        std::sort(peaks.begin(), peaks.end(), [](const SampleLoc &a, const SampleLoc &b) { return a.h > b.h; });
        for (const auto &c : peaks) {
            if (static_cast<int>(locs.size()) >= N) break;
            bool close = false;
            for (const auto &ex : locs) {
                float dLon = std::abs(c.lon - ex.lon);
                if (dLon > 1.f) dLon = 2.f - dLon;
                if (std::hypot(dLon, c.lat - ex.lat) < 0.12f) { close = true; break; }
            }
            if (!close) locs.push_back(c);
        }
    }

    // 2. Fill remaining budget (if any) with a uniform spatial lattice over valleys/ridges
    const int rem = N - static_cast<int>(locs.size());
    if (rem > 0) {
        const int cols = std::max(3, int(std::ceil(std::sqrt(double(rem) * 1.6))));
        const int rows = std::max(2, (rem + cols - 1) / cols);
        for (int r = 0; r < rows && static_cast<int>(locs.size()) < N; ++r) {
            for (int c = 0; c < cols && static_cast<int>(locs.size()) < N; ++c) {
                const float lon = -0.86f + 1.72f * (float(c) + 0.5f) / float(cols);
                const float lat = -0.78f + 1.56f * (float(r) + 0.5f) / float(rows);
                bool close = false;
                for (const auto &ex : locs) {
                    if (std::hypot(lon - ex.lon, lat - ex.lat) < 0.14f) { close = true; break; }
                }
                if (close) continue;
                locs.push_back({lon, lat, sampleField(m_gridHeight, lon, lat), false});
            }
        }
    }

    const int M = static_cast<int>(locs.size());
    const int K = m_snap.kDim;
    std::vector<float> zBatch(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), 0.f);
    for (int i = 0; i < M; ++i) {
        const auto zi = lonLatToFocalZ(locs[static_cast<std::size_t>(i)].lon,
                                       locs[static_cast<std::size_t>(i)].lat);
        if (static_cast<int>(zi.size()) == K) {
            std::memcpy(zBatch.data() + static_cast<std::size_t>(i) * K, zi.data(),
                        static_cast<std::size_t>(K) * sizeof(float));
        }
    }

    int hiddenDim = 0;
    const std::vector<float> liftedH = ab->liftKBatchToResiduals(zBatch, M, -1, &hiddenDim);
    if (hiddenDim <= 0 || static_cast<int>(liftedH.size()) != M * hiddenDim) {
        m_simdScanStatus = tr("Fitted Autobrane pack (W_PK^+) required for coordinate lift");
        emit simdScanChanged();
        return;
    }

    QByteArray rawBytes(reinterpret_cast<const char *>(liftedH.data()),
                        static_cast<int>(liftedH.size() * sizeof(float)));
    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["count"] = M;
    payload["hidden_dim"] = hiddenDim;
    payload["residuals_b64"] = QString::fromLatin1(rawBytes.toBase64());
    payload["mode"] = mode;
    payload["top_k"] = 5;
    payload["patchscope_limit"] = (mode == QStringLiteral("hybrid")) ? 16 : 6;
    payload["contrastive_alpha"] = 0.78;
    payload["dedup_cos_thresh"] = 0.94;
    payload["subtract_batch_mean"] = true;
    payload["mean_peel_weight"] = 0.55;
    payload["wait"] = false;

    m_simdScanStatus = tr("Scanning %1 focal brane positions…").arg(M);
    emit simdScanChanged();

    QNetworkRequest req{QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/super_selfie"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(25000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_simdReply = reply;
    emit simdScanChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, locs, zBatch, K]() {
        if (m_simdReply == reply) m_simdReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        if (netErr != QNetworkReply::NoError || body.isEmpty()) {
            const QString srvErr = obj.value(QStringLiteral("error")).toString();
            m_simdScanStatus = tr("Concept Scan failed: %1").arg(srvErr.isEmpty() ? errStr : srvErr);
            emit simdScanChanged();
            return;
        }
        if (!obj.value(QStringLiteral("ok")).toBool(false)) {
            m_simdScanStatus = obj.value(QStringLiteral("error")).toString(tr("Concept Scan unavailable"));
            emit simdScanChanged();
            return;
        }

        // Preserve any user-clicked mined pins while refreshing scanned peak/field pins!
        std::vector<SimdBranePin> preservedUser;
        for (auto &p : m_simdPins) {
            if (p.isUserMined) preservedUser.push_back(std::move(p));
        }
        m_simdPins = std::move(preservedUser);

        const QJsonArray posArr = obj.value(QStringLiteral("positions")).toArray();
        const int n = std::min(static_cast<int>(posArr.size()), static_cast<int>(locs.size()));
        int peakCount = 0;
        for (int i = 0; i < n; ++i) {
            const QJsonObject po = posArr[i].toObject();
            SimdBranePin pin;
            pin.lon = locs[static_cast<std::size_t>(i)].lon;
            pin.lat = locs[static_cast<std::size_t>(i)].lat;
            pin.height = locs[static_cast<std::size_t>(i)].h;
            pin.isPeak = locs[static_cast<std::size_t>(i)].isPeak;
            if (pin.isPeak) ++peakCount;
            pin.label = po.value(QStringLiteral("label")).toString();
            pin.simdLabel = po.value(QStringLiteral("simd_label")).toString();
            pin.patchscopeLabel = po.value(QStringLiteral("patchscope_label")).toString();
            pin.confidence = float(po.value(QStringLiteral("confidence")).toDouble(0.0));
            pin.saliency = float(po.value(QStringLiteral("saliency")).toDouble(0.0));
            pin.basinId = po.value(QStringLiteral("basin_id")).toInt(i);
            pin.zVec.assign(zBatch.begin() + static_cast<std::size_t>(i) * K,
                            zBatch.begin() + static_cast<std::size_t>(i + 1) * K);
            m_simdPins.push_back(std::move(pin));
        }
        rebuildSimdPinsList();
        const double latMs = obj.value(QStringLiteral("latency_ms")).toDouble(0.0);
        const double pps = obj.value(QStringLiteral("positions_per_sec")).toDouble(0.0);
        const int basins = obj.value(QStringLiteral("unique_basins")).toInt(n);
        m_simdScanStatus = tr("%1 peaks + %2 field → %3 basins · %4 ms · %5 pos/s")
                               .arg(peakCount).arg(std::max(0, n - peakCount)).arg(basins)
                               .arg(latMs, 0, 'f', 1).arg(int(std::round(pps)));
        m_showSimdPins = true;
        emit simdScanChanged();
        update();
    });
}

// ── Single-Concept Focal Autobrane Construction (Tangent-Plane Isotropic Whitening) ──────────────

void ConceptBraneItem::rebuildFocalBrane() {
    m_points.clear();
    m_topPinIdx.clear();
    m_gridHeight.assign(static_cast<std::size_t>(kGridSize), 0.f);
    m_gridRefHeight.assign(static_cast<std::size_t>(kGridSize), 0.f);
    m_gridResidual.assign(static_cast<std::size_t>(kGridSize), 0.f);
    m_hasRefField = false;
    m_metrics.clear();
    m_topNeighbors.clear();
    m_topOvershoots.clear();
    m_topValleys.clear();

    if (!m_snap.valid || m_snap.conceptCount < 5 || m_snap.kDim < 3) {
        emit geometryChanged();
        update();
        return;
    }

    const int C = m_snap.conceptCount;
    const int K = m_snap.kDim;

    // Choose active space (member model aligned space in Xenobrane compare mode, else canonical)
    const std::vector<float> *activeSpace = &m_snap.uCanonical;
    const std::vector<float> *refSpace = nullptr;
    if (m_snap.isXenobrane && !m_compareModelId.isEmpty()) {
        for (const auto &mem : m_snap.members) {
            if (mem.modelId == m_compareModelId && static_cast<int>(mem.uAligned.size()) == C * K) {
                activeSpace = &mem.uAligned;
                refSpace = &m_snap.uCanonical;
                break;
            }
        }
    }

    std::vector<float> uFocal(static_cast<std::size_t>(K));
    std::vector<float> uRefFocal(static_cast<std::size_t>(K));
    int excludeId = -1;

    if (m_usingCustomFocal && static_cast<int>(m_customFocalZ.size()) == K) {
        uFocal = m_customFocalZ;
        uRefFocal = m_customFocalZ;
    } else {
        m_conceptId = std::clamp(m_conceptId, 0, C - 1);
        excludeId = m_conceptId;
        const auto &ci = m_snap.concepts[static_cast<std::size_t>(m_conceptId)];
        m_conceptName = ci.name;
        m_conceptDomain = ci.domainName;
        m_conceptDomainColor = ci.domainColor.isValid() ? ci.domainColor : m_accent;
        std::memcpy(uFocal.data(), activeSpace->data() + static_cast<std::size_t>(m_conceptId) * K,
                    static_cast<std::size_t>(K) * sizeof(float));
        if (refSpace) {
            std::memcpy(uRefFocal.data(), refSpace->data() + static_cast<std::size_t>(m_conceptId) * K,
                        static_cast<std::size_t>(K) * sizeof(float));
        } else {
            uRefFocal = uFocal;
        }
        emit conceptChanged();
    }
    m_activeFocalZ = uFocal;

    // Frame space: always build the tangent basis Q_p on the reference space when present so
    // Model Focal Autobrane and Xenobrane Blueprint share identical (lon, lat) coordinates!
    const std::vector<float> &frameSpace = refSpace ? *refSpace : *activeSpace;
    const std::vector<float> &rHat = refSpace ? uRefFocal : uFocal;

    // 1. Score exact cosines across all C concepts (A_{c, j} and optional X_{c, j})
    struct RawItem {
        int id;
        float cosAct;
        float cosRef;
    };
    std::vector<RawItem> items;
    items.reserve(static_cast<std::size_t>(C));
    std::vector<float> actCosList;
    std::vector<float> refCosList;
    actCosList.reserve(static_cast<std::size_t>(C));
    refCosList.reserve(static_cast<std::size_t>(C));

    for (int j = 0; j < C; ++j) {
        if (j == excludeId) continue;
        const float *ua = activeSpace->data() + static_cast<std::size_t>(j) * K;
        float ca = 0.f;
        for (int k = 0; k < K; ++k) ca += ua[k] * uFocal[k];
        float cr = ca;
        if (refSpace) {
            const float *ur = refSpace->data() + static_cast<std::size_t>(j) * K;
            cr = 0.f;
            for (int k = 0; k < K; ++k) cr += ur[k] * uRefFocal[k];
        }
        items.push_back({j, ca, cr});
        actCosList.push_back(ca);
        refCosList.push_back(cr);
    }
    if (items.size() < 4) {
        emit geometryChanged();
        update();
        return;
    }

    auto medianOf = [](std::vector<float> &v) -> float {
        const std::size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
    };
    const float medAct = medianOf(actCosList);
    const float medRef = refSpace ? medianOf(refCosList) : medAct;

    // 2. Select top-96 locally weighted concepts around the focal pole to fit the exact 3D tangent basis Q_p
    std::vector<int> basisOrder(items.size());
    std::iota(basisOrder.begin(), basisOrder.end(), 0);
    const int M = std::min(96, static_cast<int>(items.size()));
    std::partial_sort(basisOrder.begin(), basisOrder.begin() + M, basisOrder.end(),
                      [&](int a, int b) { return items[a].cosRef > items[b].cosRef; });

    // Compute tangent vectors tan_j = (u_j - rHat) - ((u_j - rHat) . rHat) * rHat for the M basis samples
    std::vector<double> tanMat(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), 0.0);
    m_muTan.assign(static_cast<std::size_t>(K), 0.f);
    for (int i = 0; i < M; ++i) {
        const auto &it = items[basisOrder[i]];
        const float *uf = frameSpace.data() + static_cast<std::size_t>(it.id) * K;
        double radDot = 0.0;
        for (int k = 0; k < K; ++k) radDot += (double(uf[k]) - double(rHat[k])) * double(rHat[k]);
        for (int k = 0; k < K; ++k) {
            const double tv = (double(uf[k]) - double(rHat[k])) - radDot * double(rHat[k]);
            tanMat[static_cast<std::size_t>(i) * K + k] = tv;
            m_muTan[k] += float(tv);
        }
    }
    const float invM = 1.f / float(M);
    for (int k = 0; k < K; ++k) m_muTan[k] *= invM;

    // Center & locally weight (w_loc = sqrt(0.30 + 0.70 * max(0, cos))) matching platos_key_unwrapped_map.py
    for (int i = 0; i < M; ++i) {
        const double wLoc = std::sqrt(0.30 + 0.70 * std::max(0.0, double(items[basisOrder[i]].cosRef)));
        for (int k = 0; k < K; ++k) {
            tanMat[static_cast<std::size_t>(i) * K + k] =
                (tanMat[static_cast<std::size_t>(i) * K + k] - double(m_muTan[k])) * wLoc;
        }
    }

    // M x M Gram matrix G = tanMat @ tanMat^T -> top-3 eigenvectors via Jacobi
    std::vector<double> G(static_cast<std::size_t>(M) * static_cast<std::size_t>(M), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = i; j < M; ++j) {
            double s = 0.0;
            const double *ti = tanMat.data() + static_cast<std::size_t>(i) * K;
            const double *tj = tanMat.data() + static_cast<std::size_t>(j) * K;
            for (int k = 0; k < K; ++k) s += ti[k] * tj[k];
            G[static_cast<std::size_t>(i) * M + j] = s;
            G[static_cast<std::size_t>(j) * M + i] = s;
        }
    }
    std::vector<double> eigVecs;
    jacobiTop3Eigen(G, M, eigVecs);

    // Map back Q_p [K x 3] + Gram-Schmidt orthonormalization
    m_basisQ.assign(static_cast<std::size_t>(K) * 3, 0.f);
    std::vector<double> qCol[3];
    for (int c = 0; c < 3; ++c) {
        qCol[c].assign(static_cast<std::size_t>(K), 0.0);
        for (int i = 0; i < M; ++i) {
            const double w = eigVecs[static_cast<std::size_t>(i) * 3 + c];
            const double *ti = tanMat.data() + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) qCol[c][k] += w * ti[k];
        }
        for (int prev = 0; prev < c; ++prev) {
            double proj = 0.0;
            for (int k = 0; k < K; ++k) proj += qCol[c][k] * qCol[prev][k];
            for (int k = 0; k < K; ++k) qCol[c][k] -= proj * qCol[prev][k];
        }
        double sq = 0.0;
        for (int k = 0; k < K; ++k) sq += qCol[c][k] * qCol[c][k];
        if (sq < 1e-12) { qCol[c][static_cast<std::size_t>(c % K)] = 1.0; sq = 1.0; }
        const double inv = 1.0 / std::sqrt(sq);
        double signDot = 0.0;
        for (int k = 0; k < K; ++k) signDot += qCol[c][k] * tanMat[k];
        const double sgn = (signDot < 0.0) ? -1.0 : 1.0;
        for (int k = 0; k < K; ++k) {
            qCol[c][k] *= (inv * sgn);
            m_basisQ[static_cast<std::size_t>(k) * 3 + c] = float(qCol[c][k]);
        }
    }

    // 3. Project up to 1,200 most relevant concepts (top 900 closest + 300 evenly sampled horizon)
    //    into tangent 3D space, isotropically whiten, and unwrap to 360° (lon, lat)
    std::vector<int> keepIdx;
    const int nAll = static_cast<int>(items.size());
    if (nAll <= 1200) {
        keepIdx.resize(static_cast<std::size_t>(nAll));
        std::iota(keepIdx.begin(), keepIdx.end(), 0);
    } else {
        std::vector<int> ord(static_cast<std::size_t>(nAll));
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + 900, ord.end(), [&](int a, int b) {
            return std::max(items[a].cosAct, items[a].cosRef) > std::max(items[b].cosAct, items[b].cosRef);
        });
        keepIdx.assign(ord.begin(), ord.begin() + 900);
        const int stride = std::max(1, (nAll - 900) / 300);
        for (int i = 900; i < nAll && static_cast<int>(keepIdx.size()) < 1200; i += stride) {
            keepIdx.push_back(ord[i]);
        }
    }

    const int nPts = static_cast<int>(keepIdx.size());
    std::vector<std::array<float, 3>> rawP(static_cast<std::size_t>(nPts));
    double meanP[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < nPts; ++i) {
        const auto &it = items[keepIdx[i]];
        const float *uf = frameSpace.data() + static_cast<std::size_t>(it.id) * K;
        float radDot = 0.f;
        for (int k = 0; k < K; ++k) radDot += (uf[k] - rHat[k]) * rHat[k];
        float px = 0.f, py = 0.f, pz = 0.f;
        for (int k = 0; k < K; ++k) {
            const float tc = (uf[k] - rHat[k]) - radDot * rHat[k] - m_muTan[k];
            px += tc * m_basisQ[static_cast<std::size_t>(k) * 3 + 0];
            py += tc * m_basisQ[static_cast<std::size_t>(k) * 3 + 1];
            pz += tc * m_basisQ[static_cast<std::size_t>(k) * 3 + 2];
        }
        rawP[i] = {px, py, pz};
        meanP[0] += px; meanP[1] += py; meanP[2] += pz;
    }
    for (int c = 0; c < 3; ++c) meanP[c] /= double(nPts);

    double varP[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < nPts; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double d = rawP[i][c] - meanP[c];
            varP[c] += d * d;
        }
    }
    for (int c = 0; c < 3; ++c) m_sdP[c] = float(std::max(1e-5, std::sqrt(varP[c] / double(nPts))));

    m_points.resize(static_cast<std::size_t>(nPts));
    double sqResErr = 0.0;
    for (int i = 0; i < nPts; ++i) {
        const auto &it = items[keepIdx[i]];
        const auto &ci = m_snap.concepts[static_cast<std::size_t>(it.id)];
        float ux = (rawP[i][0] - float(meanP[0])) / m_sdP[0];
        float uy = (rawP[i][1] - float(meanP[1])) / m_sdP[1];
        float uz = (rawP[i][2] - float(meanP[2])) / m_sdP[2];
        const float invU = 1.f / std::max(1e-8f, std::sqrt(ux * ux + uy * uy + uz * uz));
        ux *= invU; uy *= invU; uz *= invU;

        FocalPoint fp;
        fp.conceptId = it.id;
        fp.name = ci.name;
        fp.domain = ci.domainName;
        fp.color = ci.domainColor.isValid() ? ci.domainColor : m_accent;
        fp.u3[0] = ux; fp.u3[1] = uy; fp.u3[2] = uz;
        fp.lon = std::atan2(uy, ux) / kPi;
        fp.lat = std::clamp(std::asin(std::clamp(uz, -1.f, 1.f)) / kLatScale, -1.f, 1.f);
        fp.cosSim = it.cosAct;
        fp.excess = std::max(0.f, it.cosAct - medAct);
        fp.refCos = it.cosRef;
        fp.refExcess = std::max(0.f, it.cosRef - medRef);
        fp.delta = it.cosAct - it.cosRef;
        sqResErr += double(fp.delta) * double(fp.delta);
        m_points[static_cast<std::size_t>(i)] = std::move(fp);
    }

    m_hasRefField = (refSpace != nullptr);
    splatFieldsToGrid();

    // 4. Rank top focal neighbors, top Coral Overshoots (+Delta), and top Indigo Valleys (-Delta)
    std::vector<int> ordAct(static_cast<std::size_t>(nPts));
    std::iota(ordAct.begin(), ordAct.end(), 0);
    std::sort(ordAct.begin(), ordAct.end(), [&](int a, int b) { return m_points[a].cosSim > m_points[b].cosSim; });

    m_topPinIdx.clear();
    for (int i = 0; i < std::min(14, nPts); ++i) m_topPinIdx.push_back(ordAct[i]);

    for (int i = 0; i < std::min(12, nPts); ++i) {
        const auto &fp = m_points[ordAct[i]];
        QVariantMap row;
        row["id"] = fp.conceptId;
        row["name"] = fp.name;
        row["domain"] = fp.domain;
        row["color"] = fp.color.name();
        row["cos"] = double(fp.cosSim);
        row["delta"] = double(fp.delta);
        m_topNeighbors.append(row);
    }

    int mutual25 = 0;
    if (m_hasRefField) {
        std::vector<int> ordRef(static_cast<std::size_t>(nPts));
        std::iota(ordRef.begin(), ordRef.end(), 0);
        std::sort(ordRef.begin(), ordRef.end(), [&](int a, int b) { return m_points[a].refCos > m_points[b].refCos; });
        std::set<int> refTop25;
        for (int i = 0; i < std::min(25, nPts); ++i) refTop25.insert(m_points[ordRef[i]].conceptId);
        for (int i = 0; i < std::min(25, nPts); ++i) {
            if (refTop25.contains(m_points[ordAct[i]].conceptId)) ++mutual25;
        }

        std::vector<int> ordDelta(static_cast<std::size_t>(nPts));
        std::iota(ordDelta.begin(), ordDelta.end(), 0);
        std::sort(ordDelta.begin(), ordDelta.end(), [&](int a, int b) { return m_points[a].delta > m_points[b].delta; });
        for (int i = 0; i < std::min(5, nPts); ++i) {
            const auto &fp = m_points[ordDelta[i]];
            if (fp.delta <= 0.005f) break;
            QVariantMap row;
            row["id"] = fp.conceptId;
            row["name"] = fp.name;
            row["delta"] = double(fp.delta);
            m_topOvershoots.append(row);
        }
        for (int i = 0; i < std::min(5, nPts); ++i) {
            const auto &fp = m_points[ordDelta[nPts - 1 - i]];
            if (fp.delta >= -0.005f) break;
            QVariantMap row;
            row["id"] = fp.conceptId;
            row["name"] = fp.name;
            row["delta"] = double(fp.delta);
            m_topValleys.append(row);
        }
    }

    const float maxCos = m_points[ordAct[0]].cosSim;
    m_metrics["topCos"] = std::round(double(maxCos) * 1000.0) / 1000.0;
    m_metrics["medianCos"] = std::round(double(medAct) * 1000.0) / 1000.0;
    m_metrics["peakRelief"] = std::round(double(maxCos - medAct) * 1000.0) / 1000.0;
    m_metrics["mappedConcepts"] = nPts;
    if (m_hasRefField) {
        const double rmse = std::sqrt(sqResErr / double(nPts));
        m_metrics["residualRmse"] = std::round(rmse * 1000.0) / 1000.0;
        m_metrics["mnn25Pct"] = std::round(1000.0 * double(mutual25) / double(std::min(25, nPts))) / 10.0;
    }

    emit geometryChanged();
    update();
}

void ConceptBraneItem::splatFieldsToGrid() {
    m_gridHeight.assign(static_cast<std::size_t>(kGridSize), 0.f);
    m_gridRefHeight.assign(static_cast<std::size_t>(kGridSize), 0.f);
    m_gridResidual.assign(static_cast<std::size_t>(kGridSize), 0.f);
    if (m_points.empty()) return;

    const float sigRad = m_binSizeDeg * (kPi / 180.f);
    const float invTwoSig2 = 1.f / std::max(1e-4f, 2.f * sigRad * sigRad);
    const float cosCut = std::cos(std::min(kPi * 0.9f, sigRad * 3.1f));

    // Precompute unit sphere coordinates of the 72x36 grid
    std::vector<float> actNum(kGridSize, 0.f), refNum(kGridSize, 0.f), resNum(kGridSize, 0.f), den(kGridSize, 1e-6f);
    std::vector<std::array<float, 3>> gU(kGridSize);
    for (int iy = 0; iy < kGridLat; ++iy) {
        const float lat = -1.f + 2.f * (float(iy) / float(kGridLat - 1));
        const float ph = lat * kLatScale;
        const float cp = std::cos(ph), sp = std::sin(ph);
        for (int ix = 0; ix < kGridLon; ++ix) {
            const float lon = -1.f + 2.f * (float(ix) / float(kGridLon - 1));
            const float th = lon * kPi;
            gU[static_cast<std::size_t>(iy) * kGridLon + ix] = {cp * std::cos(th), cp * std::sin(th), sp};
        }
    }

    for (const auto &fp : m_points) {
        const float ex = fp.excess;
        const float rex = fp.refExcess;
        const float del = fp.delta;
        const float px = fp.u3[0], py = fp.u3[1], pz = fp.u3[2];
        for (int gi = 0; gi < kGridSize; ++gi) {
            const float dot = px * gU[gi][0] + py * gU[gi][1] + pz * gU[gi][2];
            if (dot < cosCut) continue;
            const float d2 = std::max(0.f, 2.f * (1.f - dot));
            const float w = std::exp(-d2 * invTwoSig2);
            actNum[gi] += w * ex;
            if (m_hasRefField) {
                refNum[gi] += w * rex;
                resNum[gi] += w * del;
            }
            den[gi] += w;
        }
    }

    float maxH = 1e-4f;
    for (int gi = 0; gi < kGridSize; ++gi) {
        const float h = actNum[gi] / den[gi];
        m_gridHeight[gi] = h;
        maxH = std::max(maxH, h);
        if (m_hasRefField) {
            const float rh = refNum[gi] / den[gi];
            m_gridRefHeight[gi] = rh;
            maxH = std::max(maxH, rh);
            m_gridResidual[gi] = resNum[gi] / den[gi];
        }
    }
    const float invMax = 1.f / maxH;
    for (int gi = 0; gi < kGridSize; ++gi) {
        m_gridHeight[gi] = std::pow(std::clamp(m_gridHeight[gi] * invMax, 0.f, 1.f), 0.90f);
        if (m_hasRefField) {
            m_gridRefHeight[gi] = std::pow(std::clamp(m_gridRefHeight[gi] * invMax, 0.f, 1.f), 0.90f);
        }
    }
}

float ConceptBraneItem::sampleField(const std::vector<float> &grid, float lon, float lat) const {
    if (grid.size() != static_cast<std::size_t>(kGridSize)) return 0.f;
    const float fx = std::clamp((lon + 1.f) * 0.5f * float(kGridLon - 1), 0.f, float(kGridLon - 1));
    const float fy = std::clamp((lat + 1.f) * 0.5f * float(kGridLat - 1), 0.f, float(kGridLat - 1));
    const int x0 = int(fx), y0 = int(fy);
    const int x1 = std::min(kGridLon - 1, x0 + 1), y1 = std::min(kGridLat - 1, y0 + 1);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const float v00 = grid[static_cast<std::size_t>(y0) * kGridLon + x0];
    const float v10 = grid[static_cast<std::size_t>(y0) * kGridLon + x1];
    const float v01 = grid[static_cast<std::size_t>(y1) * kGridLon + x0];
    const float v11 = grid[static_cast<std::size_t>(y1) * kGridLon + x1];
    return (v00 * (1.f - tx) + v10 * tx) * (1.f - ty) + (v01 * (1.f - tx) + v11 * tx) * ty;
}

void ConceptBraneItem::mapBranePos(float lon, float lat, float h, float wAmt,
                                   float &wx, float &wy, float &wz) const {
    // Flat equirectangular cortical brane sheet
    const float fx = lon * kFlatSX;
    const float fy = -0.22f + h * kBraneHScale;
    const float fz = -lat * kFlatSZ;

    if (wAmt < 0.001f) {
        wx = fx; wy = fy; wz = fz;
        return;
    }

    // 3D Concept Globe (smooth wrap around unit sphere with radial mountain elevation)
    const float th = lon * kPi;
    const float ph = lat * kLatScale;
    const float r = 0.88f + h * 0.42f;
    const float cp = std::cos(ph);
    const float gx = r * cp * std::sin(th);
    const float gy = r * std::sin(ph);
    const float gz = r * cp * std::cos(th);

    const float ease = wAmt * wAmt * (3.f - 2.f * wAmt);
    wx = fx + (gx - fx) * ease;
    wy = fy + (gy - fy) * ease;
    wz = fz + (gz - fz) * ease;
}

// ── 3D Flat-Map <-> 3D-Globe Single-Concept Focal Brane Renderer ──────────────────────────────────

void ConceptBraneItem::paint(QPainter *painter) {
    const QRectF r = boundingRect();
    if (r.width() < 4.0 || r.height() < 4.0) return;

    const bool light = (m_bgColor.lightnessF() > 0.5);
    painter->fillRect(r, m_bgColor);
    painter->setRenderHint(QPainter::Antialiasing, true);
    m_pickTargets.clear();

    if (!m_snap.valid || m_gridHeight.size() != static_cast<std::size_t>(kGridSize)) {
        painter->setPen(light ? QColor(QStringLiteral("#52525B")) : QColor(QStringLiteral("#94A3B8")));
        painter->setFont(QFont(QStringLiteral("monospace"), 11));
        painter->drawText(r, Qt::AlignCenter,
                          tr("Load an Autobrane pack or Xenobrane bundle to inspect a single-concept focal brane."));
        return;
    }

    const double cx = r.width() * 0.5;
    const double cy = r.height() * 0.53;
    const double scale = std::min(r.width() * 0.34, r.height() * 0.46) * double(m_zoom);
    const double camDist = 4.25;

    const double cyaw = std::cos(double(m_yaw)), syaw = std::sin(double(m_yaw));
    const double cp = std::cos(double(m_pitch)), sp = std::sin(double(m_pitch));

    auto toView = [&](float wx, float wy, float wz) -> V3 {
        const double x1 = wx * cyaw + wz * syaw;
        const double z1 = -wx * syaw + wz * cyaw;
        const double y2 = wy * cp - z1 * sp;
        const double z2 = wy * sp + z1 * cp;
        return {x1, y2, z2};
    };
    auto project = [&](const V3 &v) -> QPointF {
        const double persp = camDist / std::max(0.55, camDist - v.z);
        return {cx + v.x * scale * persp, cy - v.y * scale * persp};
    };

    const QString palKey = !m_compareModelId.isEmpty() ? m_compareModelId
                                                       : (m_snap.isXenobrane ? QStringLiteral("xenobrane") : m_modelKey);
    const auto prof = BranePalette::profileFor(palKey, light);
    const bool useResidual = (m_hasRefField && m_colorMode == QLatin1String("residual"));

    // Precompute all 72x36 brane vertices in view & screen space
    std::vector<V3> vView(kGridSize);
    std::vector<QPointF> vScr(kGridSize);
    m_surfScr.resize(kGridSize);
    m_surfDepth.resize(kGridSize);
    m_surfValid.assign(kGridSize, 0);
    for (int iy = 0; iy < kGridLat; ++iy) {
        const float lat = -1.f + 2.f * (float(iy) / float(kGridLat - 1));
        for (int ix = 0; ix < kGridLon; ++ix) {
            const float lon = -1.f + 2.f * (float(ix) / float(kGridLon - 1));
            const int gi = iy * kGridLon + ix;
            float wx, wy, wz;
            mapBranePos(lon, lat, m_gridHeight[gi], m_wrapAmt, wx, wy, wz);
            vView[gi] = toView(wx, wy, wz);
            vScr[gi] = project(vView[gi]);
            m_surfScr[gi] = vScr[gi];
            m_surfDepth[gi] = float(vView[gi].z);
            m_surfValid[gi] = (m_wrapAmt <= 0.45f || vView[gi].z > -0.05) ? 1 : 0;
        }
    }

    // Build Z-sorted shaded terrain quads
    struct QuadDraw {
        double zDepth;
        QPolygonF poly;
        QColor fill;
    };
    std::vector<QuadDraw> quads;
    quads.reserve(static_cast<std::size_t>((kGridLon - 1) * (kGridLat - 1)));

    for (int iy = 0; iy < kGridLat - 1; ++iy) {
        for (int ix = 0; ix < kGridLon - 1; ++ix) {
            const int i00 = iy * kGridLon + ix;
            const int i10 = i00 + 1;
            const int i01 = i00 + kGridLon;
            const int i11 = i01 + 1;

            const V3 &a = vView[i00], &b = vView[i10], &c = vView[i11], &d = vView[i01];
            const V3 nrm = vcross(b - a, d - a);
            if (m_wrapAmt > 0.45f && nrm.z < -0.02) continue;

            const float hAvg = 0.25f * (m_gridHeight[i00] + m_gridHeight[i10] + m_gridHeight[i01] + m_gridHeight[i11]);
            BranePalette::RGB base;
            if (useResidual) {
                const float delAvg = 0.25f * (m_gridResidual[i00] + m_gridResidual[i10] +
                                              m_gridResidual[i01] + m_gridResidual[i11]);
                base = sampleResidualRgb(delAvg, hAvg, light);
            } else {
                base = BranePalette::sampleRamp(prof, hAvg);
            }

            QPolygonF pg;
            pg << vScr[i00] << vScr[i10] << vScr[i11] << vScr[i01];
            quads.push_back({0.25 * (a.z + b.z + c.z + d.z), std::move(pg),
                             shadeLitRgb(base, nrm, light, 0.96f)});
        }
    }

    std::sort(quads.begin(), quads.end(),
              [](const QuadDraw &a, const QuadDraw &b) { return a.zDepth < b.zDepth; });

    const QColor wireCol = m_showWire
                               ? BranePalette::toQColor(prof.wire, light ? 34 : 38)
                               : Qt::transparent;
    for (const auto &q : quads) {
        painter->setPen(m_showWire ? QPen(wireCol, 0.55) : Qt::NoPen);
        painter->setBrush(q.fill);
        painter->drawPolygon(q.poly);
    }

    // Optional Cyan Xenobrane Blueprint Reference Wireframe Overlay (strided 36x18 for crisp readability)
    if (m_hasRefField && m_showRefWire) {
        const QColor refCol = light ? QColor(2, 132, 199, 130) : QColor(56, 189, 248, 125);
        painter->setPen(QPen(refCol, 0.95));
        painter->setBrush(Qt::NoBrush);
        auto refPt = [&](int ix, int iy, V3 &vOut) -> QPointF {
            const float lon = -1.f + 2.f * (float(ix) / float(kGridLon - 1));
            const float lat = -1.f + 2.f * (float(iy) / float(kGridLat - 1));
            const int gi = iy * kGridLon + ix;
            float wx, wy, wz;
            mapBranePos(lon, lat, m_gridRefHeight[gi] + 0.012f, m_wrapAmt, wx, wy, wz);
            vOut = toView(wx, wy, wz);
            return project(vOut);
        };
        for (int iy = 0; iy < kGridLat; iy += 3) {
            QPainterPath line;
            bool penDown = false;
            for (int ix = 0; ix < kGridLon; ix += 2) {
                V3 v;
                const QPointF s = refPt(ix, iy, v);
                if (m_wrapAmt > 0.5f && v.z < -0.05) { penDown = false; continue; }
                if (!penDown) { line.moveTo(s); penDown = true; } else line.lineTo(s);
            }
            painter->drawPath(line);
        }
        for (int ix = 0; ix < kGridLon; ix += 4) {
            QPainterPath line;
            bool penDown = false;
            for (int iy = 0; iy < kGridLat; iy += 2) {
                V3 v;
                const QPointF s = refPt(ix, iy, v);
                if (m_wrapAmt > 0.5f && v.z < -0.05) { penDown = false; continue; }
                if (!penDown) { line.moveTo(s); penDown = true; } else line.lineTo(s);
            }
            painter->drawPath(line);
        }
    }

    // Collision-avoided label placer for SIMD Super-SelfIE pins & Top Focal Mountain pins
    std::vector<QRectF> placedBoxes;
    QFont lblFont(QStringLiteral("monospace"), 9, QFont::Bold);
    painter->setFont(lblFont);
    const QFontMetrics fm(lblFont);

    auto drawPinBadge = [&](const QPointF &basePt, const QPointF & /*tipPt*/, const QString &text,
                            const QColor &accent, bool isSimd, bool forceStagger = false) {
        const QString shortTxt = text.left(24);
        const int tw = fm.horizontalAdvance(shortTxt) + 10;
        const int th = fm.height() + 4;

        // Try 8 staggered leader-line offsets so EVERY mountain peak and user-mined point gets labeled!
        static constexpr double kOffs[8][2] = {
            {0.0, -20.0}, {0.0, -36.0}, {36.0, -24.0}, {-36.0, -24.0},
            {0.0, -52.0}, {46.0, -40.0}, {-46.0, -40.0}, {0.0, 24.0}
        };
        const int maxTries = forceStagger ? 8 : 3;
        QRectF chosenBox;
        QPointF chosenTip;
        bool placed = false;
        for (int t = 0; t < maxTries; ++t) {
            const QPointF tip(basePt.x() + kOffs[t][0], basePt.y() + kOffs[t][1]);
            QRectF box(tip.x() - tw * 0.5, tip.y() - (kOffs[t][1] < 0 ? th : 0), tw, th);
            if (box.left() < 6.0) box.moveLeft(6.0);
            if (box.right() > r.width() - 6.0) box.moveRight(r.width() - 6.0);
            if (box.top() < 6.0) box.moveTop(6.0);
            if (box.bottom() > r.height() - 6.0) box.moveBottom(r.height() - 6.0);
            bool hit = false;
            for (const auto &prev : placedBoxes) {
                if (prev.adjusted(-3, -2, 3, 2).intersects(box)) { hit = true; break; }
            }
            if (!hit) {
                chosenBox = box;
                chosenTip = QPointF(std::clamp(tip.x(), box.left() + 4.0, box.right() - 4.0),
                                    (kOffs[t][1] < 0) ? box.bottom() : box.top());
                placed = true;
                break;
            }
        }
        if (!placed) {
            if (!forceStagger) return;
            QRectF box(basePt.x() - tw * 0.5, basePt.y() - 20.0 - th, tw, th);
            if (box.left() < 6.0) box.moveLeft(6.0);
            if (box.right() > r.width() - 6.0) box.moveRight(r.width() - 6.0);
            if (box.top() < 6.0) box.moveTop(6.0);
            if (box.bottom() > r.height() - 6.0) box.moveBottom(r.height() - 6.0);
            chosenBox = box;
            chosenTip = QPointF(std::clamp(basePt.x(), box.left() + 4.0, box.right() - 4.0), box.bottom());
        }
        placedBoxes.push_back(chosenBox);

        painter->setPen(QPen(accent, isSimd ? 1.4 : 1.1));
        painter->drawLine(basePt, chosenTip);
        painter->setBrush(accent);
        painter->drawRect(QRectF(basePt.x() - 2.4, basePt.y() - 2.4, 4.8, 4.8));
        QColor bg = light ? QColor(255, 255, 255, 234) : QColor(12, 16, 26, 228);
        painter->setBrush(bg);
        painter->setPen(QPen(accent, isSimd ? 1.4 : 1.0));
        painter->drawRect(chosenBox);
        painter->setPen(light ? QColor(QStringLiteral("#0F172A")) : QColor(QStringLiteral("#F8FAFC")));
        painter->drawText(chosenBox.adjusted(5, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, shortTxt);
    };

    // 1. Atlas-Free Concept Scan & Click-to-Mine Pins (user-mined & true mountain peaks FIRST!)
    std::set<QString> placedLabelKeys;
    if (m_showSimdPins && !m_simdPins.empty()) {
        const QColor simdGold(QStringLiteral("#F59E0B"));
        const QColor minedCyan(QStringLiteral("#22D3EE"));
        std::vector<int> pinOrder(m_simdPins.size());
        std::iota(pinOrder.begin(), pinOrder.end(), 0);
        std::stable_sort(pinOrder.begin(), pinOrder.end(), [this](int a, int b) {
            const auto &pa = m_simdPins[static_cast<std::size_t>(a)];
            const auto &pb = m_simdPins[static_cast<std::size_t>(b)];
            if (pa.isUserMined != pb.isUserMined) return pa.isUserMined;
            if (pa.isPeak != pb.isPeak) return pa.isPeak;
            return pa.height > pb.height;
        });

        for (int pidx : pinOrder) {
            const auto &pin = m_simdPins[static_cast<std::size_t>(pidx)];
            const float h = sampleField(m_gridHeight, pin.lon, pin.lat);
            float wx, wy, wz;
            mapBranePos(pin.lon, pin.lat, h + 0.015f, m_wrapAmt, wx, wy, wz);
            const V3 v = toView(wx, wy, wz);
            if (m_wrapAmt > 0.55f && v.z < -0.05) continue;
            const QPointF basePt = project(v);
            const QPointF tipPt(basePt.x(), basePt.y() - 20.0);
            const QColor col = pin.isUserMined ? minedCyan : simdGold;
            m_pickTargets.push_back({basePt, float(v.z), -1, pidx, pin.label,
                                     tr("%1 · conf %2% · Double-click to enter")
                                         .arg(pin.isUserMined ? tr("Clicked Mine") : (pin.isPeak ? tr("Peak Scan") : tr("Field Scan")))
                                         .arg(pin.confidence * 100.f, 0, 'f', 1),
                                     col, true});
            if (m_showLabels && !pin.label.isEmpty()) {
                const QString key = pin.label.trimmed().toLower();
                if (!pin.isUserMined && placedLabelKeys.count(key) > 0) continue;
                placedLabelKeys.insert(key);
                drawPinBadge(basePt, tipPt, pin.label, col, true, pin.isPeak || pin.isUserMined);
            }
        }
    }

    // 2. Top Focal Neighbor Mountain Pins (only when scan pins aren't already covering every peak!)
    for (int idx : m_topPinIdx) {
        const auto &fp = m_points[static_cast<std::size_t>(idx)];
        const float h = sampleField(m_gridHeight, fp.lon, fp.lat);
        float wx, wy, wz;
        mapBranePos(fp.lon, fp.lat, h + 0.01f, m_wrapAmt, wx, wy, wz);
        const V3 v = toView(wx, wy, wz);
        if (m_wrapAmt > 0.55f && v.z < -0.05) continue;
        const QPointF basePt = project(v);
        const QPointF tipPt(basePt.x(), basePt.y() - 18.0);
        const QString sub = m_hasRefField
                                ? tr("%1 · cos %2 · Δ %3%4 · Double-click to enter")
                                      .arg(fp.domain)
                                      .arg(fp.cosSim, 0, 'f', 3)
                                      .arg(fp.delta >= 0.f ? "+" : "")
                                      .arg(fp.delta, 0, 'f', 3)
                                : tr("%1 · cos %2 · Double-click to enter")
                                      .arg(fp.domain)
                                      .arg(fp.cosSim, 0, 'f', 3);
        m_pickTargets.push_back({basePt, float(v.z), fp.conceptId, -1, fp.name, sub, fp.color, false});
        if (m_showLabels) {
            drawPinBadge(basePt, tipPt, fp.name, fp.color, false, false);
        }
    }

    // 3. Hovered target ring
    if (m_hoverInside && m_hoveredPickIdx >= 0 && m_hoveredPickIdx < static_cast<int>(m_pickTargets.size())) {
        const auto &ht = m_pickTargets[static_cast<std::size_t>(m_hoveredPickIdx)];
        painter->setPen(QPen(ht.color, 2.0));
        painter->setBrush(Qt::NoBrush);
        painter->drawEllipse(ht.pos, 7.0, 7.0);
    }
}

// ── Mouse / Hover / Orbit / Double-Click Hop ──────────────────────────────────────────────────────

void ConceptBraneItem::updateHoverAt(const QPointF &pt) {
    m_hoverPos = pt;
    int best = -1;
    double bestDist2 = 24.0 * 24.0;
    float bestDepth = -1e9f;
    for (int i = 0; i < static_cast<int>(m_pickTargets.size()); ++i) {
        const auto &t = m_pickTargets[static_cast<std::size_t>(i)];
        const double dx = t.pos.x() - pt.x();
        const double dy = t.pos.y() - pt.y();
        const double d2 = dx * dx + dy * dy;
        if (d2 < bestDist2 && (best < 0 || t.depth > bestDepth - 0.25f)) {
            bestDist2 = d2;
            bestDepth = t.depth;
            best = i;
        }
    }
    if (best != m_hoveredPickIdx) {
        m_hoveredPickIdx = best;
        if (best >= 0) {
            const auto &t = m_pickTargets[static_cast<std::size_t>(best)];
            m_hoverText = QStringLiteral("%1  ·  %2").arg(t.title, t.subtitle);
        } else {
            m_hoverText.clear();
        }
        emit hoverChanged();
        update();
    }
}

void ConceptBraneItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverInside = true;
    updateHoverAt(event->position());
}

void ConceptBraneItem::hoverLeaveEvent(QHoverEvent *) {
    m_hoverInside = false;
    if (m_hoveredPickIdx >= 0 || !m_hoverText.isEmpty()) {
        m_hoveredPickIdx = -1;
        m_hoverText.clear();
        emit hoverChanged();
        update();
    }
}

void ConceptBraneItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        m_dragging = true;
        m_dragStart = event->position();
        m_dragLast = m_dragStart;
        event->accept();
    }
}

void ConceptBraneItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_dragging) {
        const QPointF delta = event->position() - m_dragLast;
        m_dragLast = event->position();
        m_yaw += float(delta.x()) * 0.0085f;
        m_pitch = std::clamp(m_pitch + float(delta.y()) * 0.0085f, -1.45f, 1.48f);
        update();
        event->accept();
    }
}

void ConceptBraneItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && m_dragging) {
        m_dragging = false;
        const double moved = std::hypot(event->position().x() - m_dragStart.x(),
                                        event->position().y() - m_dragStart.y());
        updateHoverAt(event->position());
        if (moved < 5.0 && (m_clickToMine || (event->modifiers() & Qt::ShiftModifier))) {
            float lon = 0.f, lat = 0.f;
            if (pickSurfaceLonLat(event->position(), lon, lat)) {
                mineAtLonLat(lon, lat, m_clickMineMode);
            }
        }
        event->accept();
    }
}

void ConceptBraneItem::mouseDoubleClickEvent(QMouseEvent *event) {
    updateHoverAt(event->position());
    if (m_hoveredPickIdx >= 0 && m_hoveredPickIdx < static_cast<int>(m_pickTargets.size())) {
        const auto &ht = m_pickTargets[static_cast<std::size_t>(m_hoveredPickIdx)];
        if (ht.conceptId >= 0) {
            focusConcept(ht.conceptId);
            event->accept();
            return;
        }
        // Double-clicking a mined pin flies straight into THAT newly mined concept's own focal brane!
        if (ht.simdPinIdx >= 0 && ht.simdPinIdx < static_cast<int>(m_simdPins.size())) {
            const auto &pin = m_simdPins[static_cast<std::size_t>(ht.simdPinIdx)];
            if (static_cast<int>(pin.zVec.size()) == m_snap.kDim && m_snap.kDim > 0) {
                if (!m_usingCustomFocal && m_conceptId >= 0) m_history.push_back(m_conceptId);
                m_usingCustomFocal = true;
                m_activeFocalZ = pin.zVec;
                m_conceptName = pin.label;
                m_conceptDomain = pin.isUserMined ? tr("Clicked Mine") : tr("Scanned Concept");
                m_conceptDomainColor = QColor(QStringLiteral("#22D3EE"));
                m_customDepthZ.clear();
                m_customDepthLabels.clear();
                m_simdPins.clear();
                m_simdPinsList.clear();
                rebuildFocalBrane();
                emit conceptChanged();
                emit trajectoryChanged();
                emit simdScanChanged();
                event->accept();
                return;
            }
        }
    }
    resetCamera();
    event->accept();
}

void ConceptBraneItem::wheelEvent(QWheelEvent *event) {
    const double dy = event->angleDelta().y();
    if (std::abs(dy) > 0.0) {
        m_zoom = std::clamp(m_zoom * float(std::pow(1.0014, dy)), 0.48f, 2.6f);
        update();
        event->accept();
    }
}

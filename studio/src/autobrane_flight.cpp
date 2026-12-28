#include "autobrane_flight.h"
#include "attractor_poincare.h"
#include "brane_palette.h"
#include "concept_brane.h"
#include "mapper_reeb.h"
#include "thick_brane.h"
#ifndef DIRECT_XENOBRANE_SOURCE
#include "tap_scope.h"
#endif

#include <QCursor>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QSet>
#include <QUrl>
#include <QVariantMap>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLatScale = 0.46f * kPi;
constexpr float kSX = 1.68f;
constexpr float kSZ = 0.94f;
constexpr float kYBase = -0.30f;
constexpr float kActiveHScale = 0.86f;
constexpr float kGhostHScale = 0.68f;
constexpr float kCanopyYOff = 0.12f;
constexpr float kCanopyHScale = 0.44f;

// Cohesive Meta Blue & Pure/Ice White gradation palette for the 20 knowledge continents
constexpr const char *kDomainPalette[20] = {
    "#FFFFFF", "#7CC4FF", "#38A3FF", "#0866FF", "#D6EBFF",
    "#5BB2FF", "#9AD2FF", "#1D7BFF", "#EAF4FF", "#479EFF",
    "#B5DCFF", "#0081FB", "#6CBEFF", "#CCE5FF", "#2B87FF",
    "#8ECBFF", "#E0F0FF", "#54A9FF", "#A8D6FF", "#1472FF",
};

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float smoothstepf(float e0, float e1, float x) {
    const float t = clampf((x - e0) / std::max(1e-5f, e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

inline float catmullRom(float p0, float p1, float p2, float p3, float t) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return 0.5f * ((2.f * p1) + (-p0 + p2) * t +
                   (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t2 +
                   (-p0 + 3.f * p1 - 3.f * p2 + p3) * t3);
}

void upsampleBicubic(const std::vector<float> &src, int sLon, int sLat,
                     std::vector<float> &dst, int dLon, int dLat) {
    std::vector<float> tmp(static_cast<std::size_t>(dLon * sLat), 0.f);
    const float sx = float(sLon - 1) / float(dLon - 1);
    const float sy = float(sLat - 1) / float(dLat - 1);
    for (int j = 0; j < sLat; ++j) {
        const int row = j * sLon;
        const int outRow = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            const float fx = i * sx;
            const int x1 = std::min(sLon - 2, int(fx));
            const float t = fx - float(x1);
            const int x0 = std::max(0, x1 - 1);
            const int x2 = std::min(sLon - 1, x1 + 1);
            const int x3 = std::min(sLon - 1, x1 + 2);
            tmp[outRow + i] = catmullRom(src[row + x0], src[row + x1], src[row + x2], src[row + x3], t);
        }
    }
    dst.resize(static_cast<std::size_t>(dLon * dLat));
    for (int j = 0; j < dLat; ++j) {
        const float fy = j * sy;
        const int y1 = std::min(sLat - 2, int(fy));
        const float t = fy - float(y1);
        const int y0 = std::max(0, y1 - 1);
        const int y2 = std::min(sLat - 1, y1 + 1);
        const int y3 = std::min(sLat - 1, y1 + 2);
        const int r0 = y0 * dLon, r1 = y1 * dLon, r2 = y2 * dLon, r3 = y3 * dLon;
        const int ro = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            dst[ro + i] = std::max(0.f, catmullRom(tmp[r0 + i], tmp[r1 + i], tmp[r2 + i], tmp[r3 + i], t));
        }
    }
}

inline void unitToLonLat(float ux, float uy, float uz, float &lonN, float &latN) {
    lonN = std::atan2(uy, ux) / kPi;
    latN = clampf(std::asin(clampf(uz, -1.f, 1.f)) / kLatScale, -1.f, 1.f);
}

// Theme-adaptive fMRI terrain palette (Deep Ground -> Mid Accent -> Bright Accent -> Secondary -> Luminous Summit)
inline void fmriColorThemed(float z, const QColor &bg, const QColor &acc, const QColor &sec,
                            float &r, float &g, float &b) {
    const float t = clampf(z, 0.f, 1.f);
    const float bR = bg.redF(), bG = bg.greenF(), bB = bg.blueF();
    const float aR = acc.redF(), aG = acc.greenF(), aB = acc.blueF();
    const float sR = sec.redF(), sG = sec.greenF(), sB = sec.blueF();
    if (t < 0.25f) {
        const float u = t / 0.25f;
        r = bR + (bR * 0.55f + aR * 0.45f - bR) * u;
        g = bG + (bG * 0.55f + aG * 0.45f - bG) * u;
        b = bB + (bB * 0.55f + aB * 0.45f - bB) * u;
    } else if (t < 0.55f) {
        const float u = (t - 0.25f) / 0.30f;
        const float r0 = bR * 0.55f + aR * 0.45f;
        const float g0 = bG * 0.55f + aG * 0.45f;
        const float b0 = bB * 0.55f + aB * 0.45f;
        r = r0 + (aR - r0) * u;
        g = g0 + (aG - g0) * u;
        b = b0 + (aB - b0) * u;
    } else if (t < 0.80f) {
        const float u = (t - 0.55f) / 0.25f;
        r = aR + (sR - aR) * u;
        g = aG + (sG - aG) * u;
        b = aB + (sB - aB) * u;
    } else {
        const float u = (t - 0.80f) / 0.20f;
        r = sR + (0.99f - sR) * u;
        g = sG + (0.99f - sG) * u;
        b = sB + (1.00f - sB) * u;
    }
}

// Per-point 15-NN Layout Fidelity colormap: crimson (<0.10 distorted) -> amber (0.10..0.30) -> emerald (>=0.30 faithful)
inline void fidelityColor(float fid, float &r, float &g, float &b) {
    const float f = clampf(fid, 0.f, 1.f);
    if (f < 0.10f) {
        const float u = f / 0.10f;
        r = 0.76f + (0.94f - 0.76f) * u;
        g = 0.12f + (0.24f - 0.12f) * u;
        b = 0.20f + (0.24f - 0.20f) * u;
    } else if (f < 0.30f) {
        const float u = (f - 0.10f) / 0.20f;
        if (u < 0.55f) {
            const float v = u / 0.55f;
            r = 0.94f + (0.96f - 0.94f) * v;
            g = 0.24f + (0.62f - 0.24f) * v;
            b = 0.24f + (0.06f - 0.24f) * v;
        } else {
            const float v = (u - 0.55f) / 0.45f;
            r = 0.96f + (0.20f - 0.96f) * v;
            g = 0.62f + (0.78f - 0.62f) * v;
            b = 0.06f + (0.46f - 0.06f) * v;
        }
    } else {
        const float u = clampf((f - 0.30f) / 0.35f, 0.f, 1.f);
        r = 0.20f + (0.10f - 0.20f) * u;
        g = 0.78f + (0.89f - 0.78f) * u;
        b = 0.46f + (0.58f - 0.46f) * u;
    }
}

inline QColor fidelityQColor(float fid) {
    float r = 0.f, g = 0.f, b = 0.f;
    fidelityColor(fid, r, g, b);
    return QColor::fromRgbF(r, g, b);
}

inline void shadeFidelityVertex(float hAct, float fid, float nx, float ny, float nz,
                                float &outR, float &outG, float &outB) {
    if (nz < 0.f) {
        nx = -nx; ny = -ny; nz = -nz;
    }
    const float invN = 1.f / std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
    nx *= invN; ny *= invN; nz *= invN;

    const float d1 = std::max(0.f, nx * -0.4259f + ny * 0.7382f + nz * 0.5205f);
    const float nh = std::max(0.f, nx * -0.2512f + ny * 0.4354f + nz * 0.8652f);
    const float spec = std::pow(nh, 20.f) * 0.20f;

    float br = 0.f, bg = 0.f, bb = 0.f;
    fidelityColor(fid, br, bg, bb);
    const float lit = 0.36f + 0.68f * d1 + smoothstepf(0.45f, 1.0f, hAct) * 0.20f;
    outR = clampf(br * lit + spec * 0.90f, 0.f, 1.f);
    outG = clampf(bg * lit + spec * 0.92f, 0.f, 1.f);
    outB = clampf(bb * lit + spec * 0.92f, 0.f, 1.f);
}

// Operational Sheafbrane Mating Honesty color scale:
// < 0.38 = crimson Potemkin fracture, ~0.52 = amber shear zone, >= 0.70 = coherent emerald mating.
inline void matingHonestyColor(float h, float &r, float &g, float &b) {
    const float v = clampf(h, 0.f, 1.f);
    if (v < 0.52f) {
        const float t = clampf((v - 0.30f) / 0.22f, 0.f, 1.f);
        r = 0.88f + (0.96f - 0.88f) * t;
        g = 0.11f + (0.62f - 0.11f) * t;
        b = 0.28f + (0.04f - 0.28f) * t;
    } else {
        const float t = clampf((v - 0.52f) / 0.20f, 0.f, 1.f);
        r = 0.96f + (0.06f - 0.96f) * t;
        g = 0.62f + (0.76f - 0.62f) * t;
        b = 0.04f + (0.52f - 0.04f) * t;
    }
}

inline QColor matingHonestyQColor(float h) {
    float r = 0.f, g = 0.f, b = 0.f;
    matingHonestyColor(h, r, g, b);
    return QColor::fromRgbF(r, g, b);
}

inline void shadeMatingVertex(float hAct, float h, float nx, float ny, float nz,
                              float &outR, float &outG, float &outB) {
    if (nz < 0.f) {
        nx = -nx; ny = -ny; nz = -nz;
    }
    const float invN = 1.f / std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
    nx *= invN; ny *= invN; nz *= invN;

    const float d1 = std::max(0.f, nx * -0.4259f + ny * 0.7382f + nz * 0.5205f);
    const float nh = std::max(0.f, nx * -0.2512f + ny * 0.4354f + nz * 0.8652f);
    const float spec = std::pow(nh, 20.f) * 0.18f;

    float br = 0.f, bg = 0.f, bb = 0.f;
    matingHonestyColor(h, br, bg, bb);
    const float lit = 0.36f + 0.68f * d1 + smoothstepf(0.45f, 1.0f, hAct) * 0.22f;
    outR = clampf(br * lit + spec * 0.90f, 0.f, 1.f);
    outG = clampf(bg * lit + spec * 0.92f, 0.f, 1.f);
    outB = clampf(bb * lit + spec * 0.92f, 0.f, 1.f);
}

void computeExactKnnFidelity(const float *uXeno, const float *cU3, int C, int K,
                             std::vector<float> &outFid, float &outMean) {
    outFid.assign(static_cast<std::size_t>(std::max(0, C)), 0.f);
    outMean = -1.f;
    if (C < 2 || K <= 0 || !uXeno || !cU3) return;
    const int kNN = std::min(15, C - 1);
    std::vector<std::pair<float, int>> hd(static_cast<std::size_t>(C - 1));
    std::vector<std::pair<float, int>> ld(static_cast<std::size_t>(C - 1));
    std::vector<int> hdTop(static_cast<std::size_t>(kNN));
    double sumFid = 0.0;
    for (int i = 0; i < C; ++i) {
        const float *ui = uXeno + static_cast<std::size_t>(i) * K;
        const float *pi = cU3 + static_cast<std::size_t>(i) * 3;
        int w = 0;
        for (int j = 0; j < C; ++j) {
            if (j == i) continue;
            const float *uj = uXeno + static_cast<std::size_t>(j) * K;
            float dotH = 0.f;
            for (int k = 0; k < K; ++k) dotH += ui[k] * uj[k];
            const float *pj = cU3 + static_cast<std::size_t>(j) * 3;
            const float dotL = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            hd[static_cast<std::size_t>(w)] = {dotH, j};
            ld[static_cast<std::size_t>(w)] = {dotL, j};
            ++w;
        }
        auto cmp = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
            return a.first > b.first;
        };
        std::nth_element(hd.begin(), hd.begin() + kNN, hd.end(), cmp);
        std::nth_element(ld.begin(), ld.begin() + kNN, ld.end(), cmp);
        for (int r = 0; r < kNN; ++r) hdTop[static_cast<std::size_t>(r)] = hd[static_cast<std::size_t>(r)].second;
        int overlap = 0;
        for (int r = 0; r < kNN; ++r) {
            const int idL = ld[static_cast<std::size_t>(r)].second;
            for (int m = 0; m < kNN; ++m) {
                if (hdTop[static_cast<std::size_t>(m)] == idL) {
                    ++overlap;
                    break;
                }
            }
        }
        const float f = float(overlap) / float(kNN);
        outFid[static_cast<std::size_t>(i)] = f;
        sumFid += double(f);
    }
    outMean = float(sumFid / double(C));
}

inline void blendPixel(std::uint32_t *dst, int r, int g, int b, int a) {
    if (a <= 0) return;
    if (a >= 254) {
        *dst = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
        return;
    }
    const std::uint32_t bg = *dst;
    const int br = int((bg >> 16) & 0xFFu);
    const int bgc = int((bg >> 8) & 0xFFu);
    const int bb = int(bg & 0xFFu);
    const int inv = 255 - a;
    const int nr = (r * a + br * inv) >> 8;
    const int ng = (g * a + bgc * inv) >> 8;
    const int nb = (b * a + bb * inv) >> 8;
    *dst = 0xFF000000u | (std::uint32_t(nr) << 16) | (std::uint32_t(ng) << 8) | std::uint32_t(nb);
}

QString cleanTokChip(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    if (out.trimmed().isEmpty()) return QString::fromUtf8("␣");
    return out;
}

QString shortDomainName(const QString &d) {
    const int amp = d.indexOf('&');
    QString out = (amp > 0) ? d.left(amp).trimmed() : d.trimmed();
    if (out.size() > 18) out = out.left(18);
    return out;
}

inline std::uint16_t f32ToF16Bits(float v) {
    if (!std::isfinite(v)) return 0u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(float));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = int((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const std::uint32_t sub = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<std::uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
    }
    std::uint32_t halfMant = (mant + 0x1000u) >> 13;
    if (halfMant == 0x400u) {
        halfMant = 0u;
        ++exp;
        if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exp) << 10) | halfMant);
}

inline float f16BitsToF32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float f = std::ldexp(float(mant), -24);
            return (sign != 0u) ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

}  // namespace

AutobraneFlightItem::AutobraneFlightItem(QQuickItem *parent)
    : FlightCanvas(parent) {
    connect(this, &FlightCanvas::presentationChanged, this, [this] { m_fbDirty = true; });
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setRenderTarget(QQuickPaintedItem::Image);
    setAntialiasing(true);

    initUnitGrids();
    m_kernDen.assign(kCoarseGrid, 0.f);
    m_coarseCan.assign(kCoarseGrid, 0.f);
    m_coarseAct.assign(kCoarseGrid, 0.f);
    m_targetCoarseAct.assign(kCoarseGrid, 0.f);
    m_coarseFid.assign(kCoarseGrid, 0.f);
    m_coarseMating.assign(kCoarseGrid, 0.f);
    m_curZCan.assign(kNGrid, 0.f);
    m_curZAct.assign(kNGrid, 0.f);
    m_curZFid.assign(kNGrid, 0.f);
    m_curZMating.assign(kNGrid, 0.f);

    m_peakDwellTimer.setSingleShot(true);
    connect(&m_peakDwellTimer, &QTimer::timeout, this, &AutobraneFlightItem::firePeakDecodeNow);

    m_timer.setInterval(16);  // ~60 FPS smooth morph, stack sweep, beacon pulse, and live flight
    connect(&m_timer, &QTimer::timeout, this, &AutobraneFlightItem::tickAnimation);
    m_timer.start();

    buildPreviewAtlas();
}

AutobraneFlightItem::~AutobraneFlightItem() {
    clearPeakDecodeState();
    auto abortReply = [](QPointer<QNetworkReply> &r) {
        if (r) {
            r->disconnect();
            r->abort();
            r->deleteLater();
            r = nullptr;
        }
    };
    abortReply(m_extractReply);
    abortReply(m_lockReply);
    abortReply(m_branchReply);
    abortReply(m_superSelfieReply);
}

void AutobraneFlightItem::initUnitGrids() {
    m_vGridCoarse.resize(static_cast<std::size_t>(kCoarseGrid * 3));
    for (int j = 0; j < kCoarseLat; ++j) {
        const float lat = (-0.46f + (0.92f * float(j)) / float(kCoarseLat - 1)) * kPi;
        const float cl = std::cos(lat), sl = std::sin(lat);
        for (int i = 0; i < kCoarseLon; ++i) {
            const float lon = (-1.f + (2.f * float(i)) / float(kCoarseLon - 1)) * kPi;
            const int g = (j * kCoarseLon + i) * 3;
            m_vGridCoarse[g] = cl * std::cos(lon);
            m_vGridCoarse[g + 1] = cl * std::sin(lon);
            m_vGridCoarse[g + 2] = sl;
        }
    }
}

#ifndef DIRECT_XENOBRANE_SOURCE
void AutobraneFlightItem::setSource(TapScopeItem *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (m_source) {
        connect(m_source, &TapScopeItem::xenobraneTapReady, this,
                [this](const std::vector<float> &taps, int nTaps, int hDim, int tokId,
                       const QString &tokText, int pos, bool inThinking, bool isPrefill) {
                    ingestLiveTap(taps, nTaps, hDim, tokId, tokText, pos, inThinking, isPrefill);
                });
    }
    emit sourceChanged();
}
#endif

void AutobraneFlightItem::setPackPath(const QString &path) {
    if (m_packPath == path) return;
    m_packPath = path;
    emit packPathChanged();
    loadPackFile();
}

void AutobraneFlightItem::setAcceptLiveTaps(bool v) {
    if (m_acceptLiveTaps == v) return;
    m_acceptLiveTaps = v;
    emit viewChanged();
}

void AutobraneFlightItem::setFallbackTapLabels(const QStringList &labels) {
    if (m_fallbackTapLabels == labels) return;
    m_fallbackTapLabels = labels;
    if (m_isPreviewAtlas && m_pack && m_fallbackTapLabels.size() == m_pack->numTaps) {
        auto pk = std::make_shared<XenoPack>(*m_pack);
        pk->tapLabels = m_fallbackTapLabels;
        m_pack = pk;
        emit packChanged();
        syncFrame(true);
        update();
    }
}

void AutobraneFlightItem::setApiBaseUrl(const QString &url) {
    QString trimmed = url.trimmed();
    while (trimmed.endsWith('/')) trimmed.chop(1);
    if (m_apiBaseUrl == trimmed) return;
    m_apiBaseUrl = trimmed;
    emit apiBaseUrlChanged();
    if (!m_apiBaseUrl.isEmpty() && lockedPinCount() > 0) {
        syncSculptLocksToServer();
    }
}

QString AutobraneFlightItem::resolvedApiBaseUrl() const {
    if (!m_apiBaseUrl.isEmpty()) return m_apiBaseUrl;
    QString ep = m_decodeEndpoint.trimmed();
    const int idx = ep.indexOf(QStringLiteral("/v1/"));
    if (idx > 0) return ep.left(idx);
    while (ep.endsWith('/')) ep.chop(1);
    return ep;
}

void AutobraneFlightItem::setDecodeEndpoint(const QString &url) {
    const QString trimmed = url.trimmed();
    if (m_decodeEndpoint == trimmed) return;
    m_decodeEndpoint = trimmed;
    if (m_decodeEndpoint.isEmpty()) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
    }
    emit decodeEndpointChanged();
    if (m_hoverActive && m_hoverSurfaceValid && !m_decodeEndpoint.isEmpty()) {
        updateSurfaceHover();
    }
}

void AutobraneFlightItem::setSelfIeEnabled(bool v) {
    if (m_selfIeEnabled == v) return;
    m_selfIeEnabled = v;
    if (!m_selfIeEnabled) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
    }
    emit viewChanged();
    if (m_hoverActive && m_hoverSurfaceValid) {
        updateSurfaceHover();
    } else {
        update();
    }
}

void AutobraneFlightItem::setModelLoaded(bool v) {
    if (m_modelLoaded == v) return;
    m_modelLoaded = v;
    if (!m_modelLoaded) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
    } else {
        for (auto it = m_peakDecodeCache.begin(); it != m_peakDecodeCache.end(); ) {
            if (it->unloaded || it->failed) {
                it = m_peakDecodeCache.erase(it);
            } else {
                ++it;
            }
        }
    }
    emit viewChanged();
    if (m_hoverActive && m_hoverSurfaceValid) {
        updateSurfaceHover();
    } else {
        update();
    }
}

void AutobraneFlightItem::setGenerationBusy(bool v) {
    if (m_generationBusy == v) return;
    m_generationBusy = v;
    emit viewChanged();
    if (!m_generationBusy) {
        for (auto it = m_peakDecodeCache.begin(); it != m_peakDecodeCache.end(); ) {
            if (it->busy) {
                it = m_peakDecodeCache.erase(it);
            } else {
                ++it;
            }
        }
        // Generation just completed: flush any throttled ribbon/frame updates immediately
        if (m_tokenListDirty) {
            m_tokenListDirty = false;
            rebuildTokenList();
        }
        if ((m_liveFrameDirty || m_liveWindowActive || (m_fullStack && numTaps() > 4)) && m_liveFollow && !m_playingFlight) {
            m_liveFrameDirty = false;
            m_liveBurstCount = 1;
            m_liveWindowActive = false;
            m_smoothProfile = SmoothProfile::Live;
            if (!m_steps.empty()) m_lastLiveRenderedSeq = m_steps.back().seq;
            syncFrame(true);
            update();
        }
        // If user is currently hovering an active peak, kick off SelfIE decode right away now that GPU is idle!
        if (m_hoverActive && m_hoverSurfaceValid && m_selfIeEnabled && m_modelLoaded && !m_decodeEndpoint.isEmpty()) {
            updateSurfaceHover();
        }
    } else {
        // Pause pending dwell timer while GPU is busy generating so we don't spam busy HTTP probes
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
    }
}

void AutobraneFlightItem::setModelKey(const QString &key) {
    const QString k = key.trimmed();
    if (m_modelKey == k) return;
    probes()->reset();
    m_modelKey = k;
    discoverSiblingPacks();
    m_fbDirty = true;
    emit modelKeyChanged();
    emit packChanged();
    update();
}

void AutobraneFlightItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    m_backdrop.clear();
    m_fbDirty = true;
    emit accentColorChanged();
    update();
}

void AutobraneFlightItem::setSecondaryColor(const QColor &c) {
    if (m_secondary == c) return;
    m_secondary = c;
    m_fbDirty = true;
    emit accentColorChanged();
    update();
}

void AutobraneFlightItem::setBgColor(const QColor &c) {
    if (m_bgColor == c) return;
    m_bgColor = c;
    m_backdrop.clear();
    m_fbDirty = true;
    emit accentColorChanged();
    update();
}

bool AutobraneFlightItem::isLiveFit() const {
    return m_pack && m_pack->isLiveFit;
}

int AutobraneFlightItem::numTaps() const {
    return m_pack ? m_pack->numTaps : 8;
}

int AutobraneFlightItem::conceptCount() const {
    return m_pack ? m_pack->numConcepts : 0;
}

int AutobraneFlightItem::packKDim() const {
    return m_pack ? m_pack->kDim : 64;
}

double AutobraneFlightItem::meanLayoutFidelity() const {
    return (m_pack && m_pack->hasLayoutFidelity) ? double(m_pack->meanLayoutFidelity) : -1.0;
}

double AutobraneFlightItem::meanMatingHonesty() const {
    return (m_pack && m_pack->hasMatingHonesty) ? double(m_pack->meanMatingHonesty) : -1.0;
}

bool AutobraneFlightItem::hasMatingHonesty() const {
    return m_pack && m_pack->hasMatingHonesty;
}

QString AutobraneFlightItem::braneKind() const {
    return m_pack ? m_pack->braneKind : QStringLiteral("static_anchor");
}

void AutobraneFlightItem::setShowFidelityOverlay(bool v) {
    if (m_showFidelityOverlay == v) return;
    m_showFidelityOverlay = v;
    if (m_showFidelityOverlay) m_showMatingOverlay = false;
    if (m_showFidelityOverlay && m_fidelityDirty) rebuildFidelityGrid();
    m_fbDirty = true;
    emit displayChanged();
    update();
}

void AutobraneFlightItem::setShowMatingOverlay(bool v) {
    if (m_showMatingOverlay == v) return;
    m_showMatingOverlay = v;
    if (m_showMatingOverlay) m_showFidelityOverlay = false;
    if (m_showMatingOverlay && m_matingDirty) rebuildMatingGrid();
    m_fbDirty = true;
    emit displayChanged();
    update();
}

QStringList AutobraneFlightItem::tapLabels() const {
    if (m_pack) return m_pack->tapLabels;
    return {"L5/52", "L12/52", "L18/52", "L25/52", "L31/52", "L38/52", "L44/52", "L51/52"};
}

QString AutobraneFlightItem::famTag() const {
    return m_pack ? m_pack->famTag : QStringLiteral("Autobrane Cortical Stack");
}

QString AutobraneFlightItem::modeText() const {
    if (m_isPreviewAtlas) return QStringLiteral("Preview Atlas");
    return m_pack ? m_pack->modeText : QStringLiteral("Unloaded");
}

QString AutobraneFlightItem::probeCosSummary() const {
    if (!m_pack || m_pack->probeCos.empty()) return "";
    const int nt = m_pack->numTaps;
    if (nt <= 4) {
        QStringList parts;
        parts.reserve(nt);
        for (int d = 0; d < nt; ++d) {
            parts.push_back(QString("D%1:%2").arg(d).arg(m_pack->probeCos[d], 0, 'f', 2));
        }
        return parts.join(" · ");
    }
    int bestD = 0;
    float bestCos = m_pack->probeCos[0];
    for (int d = 1; d < nt; ++d) {
        if (m_pack->probeCos[d] > bestCos) {
            bestCos = m_pack->probeCos[d];
            bestD = d;
        }
    }
    const QString lbl = (bestD < m_pack->tapLabels.size())
                            ? m_pack->tapLabels[bestD]
                            : QString("L%1").arg(bestD);
    return QString("%1L · peak %2 (%3)").arg(nt).arg(bestCos, 0, 'f', 2).arg(lbl);
}

void AutobraneFlightItem::buildPreviewAtlas() {
    auto pk = std::make_shared<XenoPack>();
    constexpr int C = 64;
    constexpr int T = 4;
    constexpr int H = 64;
    pk->numConcepts = C;
    pk->kDim = 64;
    pk->numTaps = T;
    pk->hiddenDim = H;
    pk->isLiveFit = false;
    pk->famTag = QStringLiteral("FHK · Preview Cortical Stack");
    pk->modeText = QStringLiteral("Preview Atlas");
    pk->tapBlocks = {9, 19, 29, 39};
    pk->probeCos = {0.94f, 0.91f, 0.87f, 0.82f};
    pk->tapLabels = {QStringLiteral("D0·L9"), QStringLiteral("D1·L19"),
                     QStringLiteral("D2·L29"), QStringLiteral("D3·L39")};

    pk->domains = {
        {QStringLiteral("Mathematics & Logic"), QColor(QStringLiteral("#38BDF8")), -0.70f, 0.42f},
        {QStringLiteral("Physics & Cosmology"), QColor(QStringLiteral("#A855F7")), -0.20f, 0.54f},
        {QStringLiteral("Systems & Code"), QColor(QStringLiteral("#76B900")), 0.34f, 0.44f},
        {QStringLiteral("Biology & Mind"), QColor(QStringLiteral("#34D399")), 0.76f, 0.22f},
        {QStringLiteral("Philosophy & Ethics"), QColor(QStringLiteral("#F59E0B")), -0.66f, -0.28f},
        {QStringLiteral("Language & Poetics"), QColor(QStringLiteral("#F472B6")), -0.14f, -0.44f},
        {QStringLiteral("History & Society"), QColor(QStringLiteral("#E4B267")), 0.36f, -0.34f},
        {QStringLiteral("Art & Music"), QColor(QStringLiteral("#60A5FA")), 0.78f, -0.44f},
    };

    static const char *kSeeds[8][8] = {
        {"Topology", "Linear Algebra", "Category Theory", "Proof Systems", "Differential Geometry", "Entropy", "Optimization", "Probability"},
        {"Quantum Field", "Relativity", "Thermodynamics", "Wave Mechanics", "Symmetry Breaking", "Attractor Flow", "Optics", "Chaos"},
        {"CUDA Kernels", "Compilers", "Distributed Consensus", "Memory Hierarchy", "Graph Algorithms", "Type Theory", "Cryptography", "Networking"},
        {"Cortical Maps", "Synaptic Plasticity", "Attention", "Metacognition", "Evolution", "Genomics", "Perception", "Homeostasis"},
        {"Epistemology", "Causality", "Phenomenology", "Agency", "Virtue Ethics", "Logic", "Intentionality", "Truth"},
        {"Metaphor", "Syntax", "Pragmatics", "Translation", "Narrative Arc", "Semantics", "Rhetoric", "Prosody"},
        {"Economics", "Governance", "Trade Networks", "Scientific Revolutions", "Diplomacy", "Architecture", "Law", "Ecology"},
        {"Counterpoint", "Color Theory", "Sculpture", "Polyphony", "Perspective", "Cinema", "Typography", "Acoustics"},
    };

    pk->concepts.reserve(C);
    pk->lon.resize(C);
    pk->lat.resize(C);
    pk->canopyH.resize(C);
    pk->cU3.resize(static_cast<std::size_t>(C) * 3);
    pk->uXeno.assign(static_cast<std::size_t>(C) * 64, 0.f);

    for (int d = 0; d < 8; ++d) {
        const auto &dom = pk->domains[static_cast<std::size_t>(d)];
        for (int j = 0; j < 8; ++j) {
            const int id = d * 8 + j;
            const float ang = float(j) * (2.f * kPi / 8.f) + float(d) * 0.37f;
            const float rad = 0.13f + 0.08f * float(j % 3);
            const float ln = std::fmod(dom.lon + std::cos(ang) * rad + 3.f, 2.f) - 1.f;
            const float lt = clampf(dom.lat + std::sin(ang) * rad * 0.85f, -0.90f, 0.90f);

            ConceptMeta cm;
            cm.name = QString::fromUtf8(kSeeds[d][j]);
            cm.fullName = QStringLiteral("%1 · %2").arg(dom.name, cm.name);
            cm.domain = dom.name;
            cm.domainIdx = d;
            pk->concepts.push_back(std::move(cm));

            pk->lon[static_cast<std::size_t>(id)] = ln;
            pk->lat[static_cast<std::size_t>(id)] = lt;
            pk->canopyH[static_cast<std::size_t>(id)] = 0.28f + 0.28f * float((id * 7) % 5) / 4.f;

            const float lonR = ln * kPi;
            const float latR = lt * kLatScale;
            const float cl = std::cos(latR);
            pk->cU3[static_cast<std::size_t>(id) * 3 + 0] = cl * std::cos(lonR);
            pk->cU3[static_cast<std::size_t>(id) * 3 + 1] = cl * std::sin(lonR);
            pk->cU3[static_cast<std::size_t>(id) * 3 + 2] = std::sin(latR);

            float *u = pk->uXeno.data() + static_cast<std::size_t>(id) * 64;
            double sq = 0.0;
            for (int k = 0; k < 64; ++k) {
                const float v = std::cos(float(k + 1) * ln * kPi * 0.5f + float(d) * 0.85f) * 0.62f +
                                std::sin(float(k + 1) * lt * kPi * 0.5f + float(j) * 0.60f) * 0.38f;
                u[k] = v;
                sq += double(v) * double(v);
            }
            const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
            for (int k = 0; k < 64; ++k) u[k] *= inv;
        }
    }

    pk->muX.assign(static_cast<std::size_t>(T) * H, 0.f);
    pk->muT.assign(static_cast<std::size_t>(T) * pk->kDim, 0.f);
    pk->wPk.assign(static_cast<std::size_t>(T) * H * pk->kDim, 0.f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < pk->kDim; ++k) {
            pk->wPk[(static_cast<std::size_t>(t) * H + k) * pk->kDim + k] = 1.f;
        }
    }
    computeExactKnnFidelity(pk->uXeno.data(), pk->cU3.data(), C, pk->kDim,
                            pk->layoutFidelity, pk->meanLayoutFidelity);
    pk->hasLayoutFidelity = (pk->meanLayoutFidelity >= 0.f);

    m_pack = pk;
    m_isPreviewAtlas = true;
    m_hasPreviewSteps = true;
    m_lastIngestedPos = -1;
    m_liveOutOfBrane = -1.0;
    m_tapPinv.assign(T, {});
    m_attrLandmarks.resize(C);
    std::iota(m_attrLandmarks.begin(), m_attrLandmarks.end(), 0);
    m_curRes.assign(C, 0.f);
    m_rawSims.assign(C, 0.f);
    m_tmpSims.assign(C, 0.f);
    m_depthT = 2.0;
    m_kernSig = -1.f;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    m_fbDirty = true;
    m_statusText = QStringLiteral("Preview Cortical Atlas · Open or fit an Autobrane pack to project live taps");
    rebuildCanopyGrid();
    rebuildFidelityGrid();

    // Seed a rich 16-token preview cortical trajectory so solid terrain, L±1 ghosts, full stack, pillar & mind reader are live!
    probes()->reset();
    m_deferredTaps.clear();
    m_steps.clear();
    static const char *kPreviewToks[16] = {
        "[THINK]", "Consider", "orthogonal", "Procrustes", "manifolds", "across",
        "[/THINK]", "Symmetry", "preserves", "geometric", "curvature", "through",
        "cortical", "layers", "and", "attractors."
    };
    static const int kPathConcepts[16] = {0, 4, 1, 12, 13, 24, 25, 12, 0, 4, 13, 24, 27, 15, 32, 0};
    const int K = pk->kDim;
    for (int t = 0; t < 16; ++t) {
        FlightStep st;
        st.seq = m_nextStepSeq++;
        st.tokenId = 1000 + t;
        st.tokText = QString::fromUtf8(kPreviewToks[t]);
        st.pos = t;
        st.inThinking = (t < 6);
        st.isPrefill = (t == 0);
        st.rawZ.assign(static_cast<std::size_t>(T), std::vector<float>(static_cast<std::size_t>(K), 0.f));
        st.emaZ.assign(static_cast<std::size_t>(T), std::vector<float>(static_cast<std::size_t>(K), 0.f));
        st.outOfBrane.assign(static_cast<std::size_t>(T), -1.f);
        st.pos3.resize(T);
        st.rawH16.resize(T);
        const int cMain = kPathConcepts[t];
        const int cAux = (cMain + 7) % C;
        for (int d = 0; d < T; ++d) {
            const float mix = float(d) / float(T - 1);
            const float *uA = pk->uXeno.data() + static_cast<std::size_t>(cMain) * K;
            const float *uB = pk->uXeno.data() + static_cast<std::size_t>(cAux) * K;
            float sq = 0.f;
            for (int k = 0; k < K; ++k) {
                const float v = (0.85f - 0.30f * mix) * uA[k] + (0.25f + 0.35f * mix) * uB[k];
                st.rawZ[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)] = v;
                sq += v * v;
            }
            const float inv = 1.f / std::max(1e-6f, std::sqrt(sq));
            for (int k = 0; k < K; ++k) {
                st.rawZ[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)] *= inv;
            }
        }
        m_steps.push_back(std::move(st));
    }
    rebuildAllEma();
    m_playT = double(m_steps.size() - 1);
    resetMembraneSmoothing();
    rebuildTokenList();
    refreshSearchResults();
    syncFrame(true, true);
    emit packChanged();
    emit viewChanged();
    update();
}

void AutobraneFlightItem::reloadPack() { loadPackFile(); }

void AutobraneFlightItem::loadPackFile() {
    if (m_packPath.isEmpty() || !QFileInfo::exists(m_packPath)) {
        if (!m_pack || !m_isPreviewAtlas) {
            buildPreviewAtlas();
        }
        return;
    }

    QFile f(m_packPath);
    if (!f.open(QIODevice::ReadOnly)) {
        m_statusText = "Failed to open Xenobrane pack: " + m_packPath;
        emit packChanged();
        return;
    }
    const QByteArray raw = f.readAll();
    if (raw.size() < 32) {
        m_statusText = "Invalid Xenobrane pack (too small)";
        emit packChanged();
        return;
    }

    const auto *p = reinterpret_cast<const std::uint8_t *>(raw.constData());
    const auto *end = p + raw.size();
    if (std::memcmp(p, "XBRN", 4) != 0) {
        m_statusText = "Invalid Xenobrane magic (expected XBRN)";
        emit packChanged();
        return;
    }

    auto readU32 = [&](std::uint32_t &v) -> bool {
        if (p + 4 > end) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    p += 4;
    std::uint32_t ver = 0, nConcepts = 0, kDim = 0, nTaps = 0, hDim = 0, flags = 0, metaBytes = 0;
    if (!readU32(ver) || !readU32(nConcepts) || !readU32(kDim) || !readU32(nTaps) ||
        !readU32(hDim) || !readU32(flags) || !readU32(metaBytes) || ver != 1 ||
        nConcepts == 0 || kDim < 8 || kDim > 1024 || nTaps == 0 || nTaps > kMaxTaps || hDim == 0) {
        m_statusText = "Unsupported XBRN header version or dimensions";
        emit packChanged();
        return;
    }

    auto pk = std::make_shared<XenoPack>();
    pk->numConcepts = int(nConcepts);
    pk->kDim = int(kDim);
    pk->numTaps = int(nTaps);
    pk->hiddenDim = int(hDim);
    pk->isLiveFit = (flags & 1u) != 0u;

    auto readBytes = [&](void *dst, std::size_t nBytes) -> bool {
        if (p + nBytes > end) return false;
        std::memcpy(dst, p, nBytes);
        p += nBytes;
        return true;
    };

    const std::size_t C = nConcepts;
    const std::size_t K = kDim;
    const std::size_t T = nTaps;
    const std::size_t H = hDim;
    pk->tapBlocks.resize(T);
    pk->probeCos.resize(T);
    pk->lon.resize(C);
    pk->lat.resize(C);
    pk->canopyH.resize(C);
    pk->uXeno.resize(C * K);
    pk->muX.resize(T * H);
    pk->wPk.resize(T * H * K);
    pk->muT.resize(T * K);

    if (!readBytes(pk->tapBlocks.data(), T * sizeof(int)) ||
        !readBytes(pk->probeCos.data(), T * sizeof(float)) ||
        !readBytes(pk->lon.data(), C * sizeof(float)) ||
        !readBytes(pk->lat.data(), C * sizeof(float)) ||
        !readBytes(pk->canopyH.data(), C * sizeof(float)) ||
        !readBytes(pk->uXeno.data(), C * K * sizeof(float)) ||
        !readBytes(pk->muX.data(), T * H * sizeof(float)) ||
        !readBytes(pk->wPk.data(), T * H * K * sizeof(float)) ||
        !readBytes(pk->muT.data(), T * K * sizeof(float)) ||
        p + metaBytes > end) {
        m_statusText = "Truncated XBRN pack";
        emit packChanged();
        return;
    }

    const QJsonObject meta =
        QJsonDocument::fromJson(QByteArray(reinterpret_cast<const char *>(p), int(metaBytes))).object();
    pk->famTag = meta.value("fam_tag").toString("Xenobrane Consensus");
    pk->modeText = meta.value("mode").toString(pk->isLiveFit ? "Live Plato's Key" : "Bootstrap");

    // Optional per-point 15-NN layout fidelity metadata (uint8 base64 / 255.0f)
    if (meta.contains("layout_fidelity_u8_b64") && meta.value("layout_fidelity_u8_b64").isString()) {
        const QByteArray fidRaw =
            QByteArray::fromBase64(meta.value("layout_fidelity_u8_b64").toString().toLatin1());
        if (static_cast<std::size_t>(fidRaw.size()) >= C) {
            pk->layoutFidelity.resize(C);
            double sumF = 0.0;
            for (std::size_t i = 0; i < C; ++i) {
                const float fv = float(static_cast<std::uint8_t>(fidRaw[int(i)])) / 255.0f;
                pk->layoutFidelity[i] = fv;
                sumF += double(fv);
            }
            pk->hasLayoutFidelity = true;
            pk->meanLayoutFidelity = float(sumF / double(C));
        }
    } else if (meta.contains("layout_fidelity") && meta.value("layout_fidelity").isArray()) {
        const QJsonArray farr = meta.value("layout_fidelity").toArray();
        if (static_cast<std::size_t>(farr.size()) >= C) {
            pk->layoutFidelity.resize(C);
            double sumF = 0.0;
            for (std::size_t i = 0; i < C; ++i) {
                const float fv = clampf(float(farr[int(i)].toDouble(0.0)), 0.f, 1.f);
                pk->layoutFidelity[i] = fv;
                sumF += double(fv);
            }
            pk->hasLayoutFidelity = true;
            pk->meanLayoutFidelity = float(sumF / double(C));
        }
    }
    if (meta.contains("mean_layout_fidelity") && meta.value("mean_layout_fidelity").isDouble()) {
        const double mf = meta.value("mean_layout_fidelity").toDouble(-1.0);
        if (mf >= 0.0) {
            pk->meanLayoutFidelity = clampf(float(mf), 0.f, 1.f);
            if (!pk->hasLayoutFidelity && !pk->layoutFidelity.empty()) pk->hasLayoutFidelity = true;
        }
    }

    // Optional Operational Sheafbrane Mating Honesty & Sheaf Ghost metadata
    pk->braneKind = meta.value("brane_kind").toString(QStringLiteral("static_anchor"));
    auto decodeU8Range = [&](const QString &key, float lo, float hi) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < C) return out;
        out.resize(C);
        const float span = hi - lo;
        for (std::size_t i = 0; i < C; ++i) {
            out[i] = lo + (float(static_cast<std::uint8_t>(raw[int(i)])) / 255.0f) * span;
        }
        return out;
    };
    auto decodeI16Unit = [&](const QString &key) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < C * 2) return out;
        out.resize(C);
        for (std::size_t i = 0; i < C; ++i) {
            const std::uint16_t u =
                static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i)])) |
                (static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i + 1)])) << 8);
            out[i] = clampf(float(static_cast<std::int16_t>(u)) / 32767.0f, -1.f, 1.f);
        }
        return out;
    };
    pk->matingHonesty = decodeU8Range(QStringLiteral("mating_honesty_u8_b64"), 0.f, 1.f);
    pk->antiEchoLift = decodeU8Range(QStringLiteral("anti_echo_u8_b64"), 0.f, 2.f);
    pk->sheafGluing = decodeU8Range(QStringLiteral("sheaf_gluing_u8_b64"), -1.f, 1.f);
    pk->opXenoAlignment = decodeU8Range(QStringLiteral("op_xeno_u8_b64"), -1.f, 1.f);
    pk->sheafGhostLon = decodeI16Unit(QStringLiteral("sheaf_ghost_lon_i16_b64"));
    pk->sheafGhostLat = decodeI16Unit(QStringLiteral("sheaf_ghost_lat_i16_b64"));
    pk->hasSheafGhosts = (pk->sheafGhostLon.size() == C && pk->sheafGhostLat.size() == C);
    if (pk->matingHonesty.size() == C) {
        pk->hasMatingHonesty = true;
        double sumH = 0.0;
        for (float v : pk->matingHonesty) sumH += double(v);
        pk->meanMatingHonesty = float(sumH / double(C));
    }
    if (meta.contains("mean_mating_honesty") && meta.value("mean_mating_honesty").isDouble()) {
        const double mh = meta.value("mean_mating_honesty").toDouble(-1.0);
        if (mh >= 0.0) pk->meanMatingHonesty = clampf(float(mh), 0.f, 1.f);
    }

    // Optional tap_labels array (backward-compatible fallback to "D{d}·L{tapBlocks[d]}")
    const QJsonArray lblArr = meta.value("tap_labels").toArray();
    pk->tapLabels.reserve(int(T));
    for (std::size_t d = 0; d < T; ++d) {
        QString lbl;
        if (int(d) < lblArr.size()) lbl = lblArr[int(d)].toString().trimmed();
        if (lbl.isEmpty()) lbl = QString("D%1·L%2").arg(d).arg(pk->tapBlocks[d]);
        pk->tapLabels.push_back(lbl);
    }

    // Optional domains array: [{"n","c","lon","lat"}]
    std::unordered_map<std::string, int> domMap;
    const QJsonArray domArr = meta.value("domains").toArray();
    const bool hasExplicitDomains = !domArr.isEmpty();
    if (hasExplicitDomains) {
        pk->domains.reserve(static_cast<std::size_t>(domArr.size()));
        for (int i = 0; i < domArr.size(); ++i) {
            const auto dobj = domArr[i].toObject();
            DomainMeta dm;
            dm.name = dobj.value("n").toString(QString("Domain %1").arg(i));
            // Enforce cohesive Meta Blue & Ice White gradation palette across all loaded packs
            dm.color = QColor(kDomainPalette[i % 20]);
            dm.lon = float(dobj.value("lon").toDouble(0.0));
            dm.lat = float(dobj.value("lat").toDouble(0.0));
            domMap[dm.name.toStdString()] = int(pk->domains.size());
            pk->domains.push_back(dm);
        }
    }

    const QJsonArray carr = meta.value("concepts").toArray();
    pk->concepts.resize(C);
    const bool isNativeSaePack = (pk->braneKind == QStringLiteral("native_sae"));
    for (std::size_t i = 0; i < C; ++i) {
        const auto obj = (int(i) < carr.size()) ? carr[int(i)].toObject() : QJsonObject{};
        QString rawName = obj.value("n").toString(QString("Concept %1").arg(i));
        pk->concepts[i].fullName = obj.value("fn").toString(rawName);
        pk->concepts[i].prompt = obj.value("p").toString();
        // Clean legacy "in → out" dual arrow labels into crisp single-concept badges on canvas
        // while keeping the complete "in → out (SAE L.. F#..)" + corpus snippet in fullName & prompt!
        if (isNativeSaePack && !rawName.startsWith(QStringLiteral("ξ["))) {
            const int arrowIdx = rawName.indexOf(QStringLiteral(" → "));
            if (arrowIdx > 0) {
                const QString rhs = rawName.mid(arrowIdx + 3).trimmed();
                const QString lhs = rawName.left(arrowIdx).trimmed();
                rawName = (rhs.size() >= 3) ? rhs : ((lhs.size() >= 3) ? lhs : rhs);
            }
        }
        pk->concepts[i].name = rawName;
        const QJsonValue dVal = obj.value("d");
        if (dVal.isDouble()) {
            const int di = dVal.toInt(-1);
            if (di >= 0 && di < int(pk->domains.size())) {
                pk->concepts[i].domain = pk->domains[std::size_t(di)].name;
            } else {
                pk->concepts[i].domain = QStringLiteral("General");
            }
        } else {
            pk->concepts[i].domain = dVal.toString(QStringLiteral("General"));
        }
        const QJsonValue xVal = obj.value("x");
        pk->concepts[i].isXeno = xVal.isBool() ? xVal.toBool(false) : (xVal.toInt(0) != 0);

        const std::string dKey = pk->concepts[i].domain.toStdString();
        auto it = domMap.find(dKey);
        if (it == domMap.end()) {
            const int idx = int(pk->domains.size());
            DomainMeta dm;
            dm.name = pk->concepts[i].domain;
            dm.color = QColor(kDomainPalette[idx % 20]);
            domMap[dKey] = idx;
            pk->domains.push_back(dm);
            pk->concepts[i].domainIdx = idx;
        } else {
            pk->concepts[i].domainIdx = it->second;
        }
    }

    // Build 3D unit-sphere coordinates
    pk->cU3.resize(C * 3);
    for (std::size_t i = 0; i < C; ++i) {
        const float lon = pk->lon[i] * kPi;
        const float lat = pk->lat[i] * kLatScale;
        const float cl = std::cos(lat);
        pk->cU3[i * 3 + 0] = cl * std::cos(lon);
        pk->cU3[i * 3 + 1] = cl * std::sin(lon);
        pk->cU3[i * 3 + 2] = std::sin(lat);
    }

    // Synthesize spherical mean centroids for domains if pack metadata omitted explicit domains
    if (!hasExplicitDomains && !pk->domains.empty()) {
        const std::size_t nD = pk->domains.size();
        std::vector<double> sx(nD, 0.0), sy(nD, 0.0), sz(nD, 0.0);
        std::vector<int> cnt(nD, 0);
        for (std::size_t i = 0; i < C; ++i) {
            const int di = pk->concepts[i].domainIdx;
            if (di >= 0 && std::size_t(di) < nD) {
                sx[di] += pk->cU3[i * 3 + 0];
                sy[di] += pk->cU3[i * 3 + 1];
                sz[di] += pk->cU3[i * 3 + 2];
                cnt[di]++;
            }
        }
        for (std::size_t di = 0; di < nD; ++di) {
            if (cnt[di] > 0) {
                const double norm = std::max(1e-8, std::sqrt(sx[di] * sx[di] + sy[di] * sy[di] + sz[di] * sz[di]));
                unitToLonLat(float(sx[di] / norm), float(sy[di] / norm), float(sz[di] / norm),
                             pk->domains[di].lon, pk->domains[di].lat);
            }
        }
    }

    // Reset flight steps, sculpt handles, ghost fork & hover state when switching packs
    clearPeakDecodeState();
    m_tapPinv.assign(T, {});
    m_liveFrameDirty = false;
    m_tokenListDirty = false;
    probes()->reset();
    m_deferredTaps.clear();
    m_steps.clear();
    m_flightTokens.clear();
    m_lastIngestedPos = -1;
    m_playingFlight = false;
    m_playingOrbit = false;
    m_playT = 0.0;
    resetMembraneSmoothing();
    m_pinnedConceptId = -1;
    m_sidebarHoverId = -1;
    m_hoverSurfaceValid = false;
    m_hoverSpikes.clear();
    m_hoverConcepts.clear();
    m_hoverText.clear();
    m_sculptPins.clear();
    m_extractedMatches.clear();
    m_hasLastExtracted = false;
    m_lastExtractedZ.clear();
    m_liveOutOfBrane = -1.0;
    m_sculptPreviewActive = false;
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    m_sculptStatus.clear();

    // Precompute <=512 stratified landmark concept indices for fast O(512) token-ribbon attractor updates
    m_attrLandmarks.clear();
    if (C <= 512) {
        m_attrLandmarks.resize(C);
        std::iota(m_attrLandmarks.begin(), m_attrLandmarks.end(), 0);
    } else {
        m_attrLandmarks.reserve(512);
        const double step = double(C) / 512.0;
        for (int m = 0; m < 512; ++m) {
            m_attrLandmarks.push_back(std::min(int(C) - 1, int(std::floor(m * step))));
        }
    }

    m_pack = pk;
    m_isPreviewAtlas = false;
    m_hasPreviewSteps = false;
    m_curRes.assign(C, 0.f);
    m_rawSims.assign(C, 0.f);
    m_tmpSims.assign(C, 0.f);
    m_layerFlowCacheTap = -1;
    m_layerFlowCacheM.clear();
    m_layerFlowCacheB.clear();
    discoverSiblingPacks();
    loadSaeEncoderForPack();
    // Start right at the SAE's trained apex layer (or mid-depth semantic apex)
    if (m_sae) {
        m_depthT = std::clamp(double(m_sae->apexTapIdx), 0.0, double(std::max(0, pk->numTaps - 1)));
    } else {
        m_depthT = std::clamp(double(semanticAnchorTap()), 0.0, double(std::max(0, pk->numTaps - 1)));
    }
    m_kernSig = -1.f;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    m_matingDirty = true;
    m_fbDirty = true;

    m_statusText = QString("%1 · %2 concepts · %3D · %4L · %5")
                       .arg(QFileInfo(m_packPath).fileName())
                       .arg(C)
                       .arg(K)
                       .arg(T)
                       .arg(pk->isLiveFit ? "LIVE CORTICAL FIT" : "BOOTSTRAP");
    rebuildCanopyGrid();
    rebuildFidelityGrid();
    rebuildMatingGrid();
    // Auto-activate Sheaf Mating Honesty & Tear-Vector overlay whenever an Operational Sheafbrane pack is opened
    if (pk->hasMatingHonesty) {
        m_showMatingOverlay = true;
        m_showFidelityOverlay = false;
    } else {
        m_showMatingOverlay = false;
    }
    refreshSearchResults();
    syncFrame(true, true);
    emit flightTokensChanged();
    emit packChanged();
    emit displayChanged();
    emit viewChanged();
    emit hoverChanged();
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::ensureKernel(float deg) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    if (std::abs(m_kernSig - deg) < 1e-4f && static_cast<int>(m_kernOff.size()) == C + 1) {
        return;
    }
    m_kernSig = deg;

    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::min(0.65f, rad * 2.65f);
    const float dCut = std::cos(thetaCut);
    const int rLat = std::min(kCoarseLat >> 1, int(std::ceil(thetaCut / (0.92f * kPi / float(kCoarseLat - 1)))) + 1);

    m_kernDen.assign(kCoarseGrid, 0.f);
    m_kernOff.resize(static_cast<std::size_t>(C + 1));
    m_kernCell.clear();
    m_kernW.clear();
    m_kernCell.reserve(static_cast<std::size_t>(C) * 28);
    m_kernW.reserve(static_cast<std::size_t>(C) * 28);

    const float dLonStep = (2.f * kPi) / float(kCoarseLon - 1);
    for (int p = 0; p < C; ++p) {
        m_kernOff[static_cast<std::size_t>(p)] = static_cast<int>(m_kernCell.size());
        const float ux = pk.cU3[static_cast<std::size_t>(p) * 3 + 0];
        const float uy = pk.cU3[static_cast<std::size_t>(p) * 3 + 1];
        const float uz = pk.cU3[static_cast<std::size_t>(p) * 3 + 2];
        const int j0 = std::clamp(int(std::round((pk.lat[p] + 1.f) * 0.5f * float(kCoarseLat - 1))), 0, kCoarseLat - 1);
        const int i0 = std::clamp(int(std::round((pk.lon[p] + 1.f) * 0.5f * float(kCoarseLon - 1))), 0, kCoarseLon - 1);
        const float cosL = std::max(0.18f, std::cos(pk.lat[p] * kLatScale));
        const int rLon = int(std::ceil(thetaCut / (dLonStep * cosL))) + 1;
        const bool fullWrap = (rLon * 2 + 1 >= kCoarseLon);
        const int jMin = std::max(0, j0 - rLat);
        const int jMax = std::min(kCoarseLat - 1, j0 + rLat);

        for (int j = jMin; j <= jMax; ++j) {
            const int row = j * kCoarseLon;
            if (fullWrap) {
                for (int i = 0; i < kCoarseLon; ++i) {
                    const int g = row + i;
                    const float d = ux * m_vGridCoarse[g * 3] + uy * m_vGridCoarse[g * 3 + 1] + uz * m_vGridCoarse[g * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            m_kernCell.push_back(g);
                            m_kernW.push_back(w);
                            m_kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            } else {
                for (int di = -rLon; di <= rLon; ++di) {
                    const int i = (i0 + di + kCoarseLon) % kCoarseLon;
                    const int g = row + i;
                    const float d = ux * m_vGridCoarse[g * 3] + uy * m_vGridCoarse[g * 3 + 1] + uz * m_vGridCoarse[g * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            m_kernCell.push_back(g);
                            m_kernW.push_back(w);
                            m_kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            }
        }
    }
    m_kernOff[static_cast<std::size_t>(C)] = static_cast<int>(m_kernCell.size());
}

void AutobraneFlightItem::evalCoarseField(const std::vector<float> &weights,
                                          std::vector<float> &outCoarse) const {
    if (!m_pack) return;
    const int C = m_pack->numConcepts;
    outCoarse.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(m_kernOff.size()) != C + 1) return;

    const int *off = m_kernOff.data();
    const int *cells = m_kernCell.data();
    const float *kw = m_kernW.data();
    float *out = outCoarse.data();

    for (int p = 0; p < C; ++p) {
        const float wp = weights[static_cast<std::size_t>(p)];
        if (wp <= 1e-4f) continue;
        const int a = off[p];
        const int b = off[p + 1];
        for (int m = a; m < b; ++m) {
            out[cells[m]] += kw[m] * wp;
        }
    }

    float mx = 1e-5f;
    for (int g = 0; g < kCoarseGrid; ++g) {
        const float v = out[g] / (m_kernDen[static_cast<std::size_t>(g)] + 0.08f);
        out[g] = v;
        if (v > mx) mx = v;
    }
    const float inv = 1.f / std::max(0.22f, mx);
    for (int g = 0; g < kCoarseGrid; ++g) {
        out[g] = std::min(1.08f, out[g] * inv);
    }
}

void AutobraneFlightItem::sampleZ(double tVal, double lVal, std::vector<float> &outZ) const {
    if (!m_pack || m_steps.empty()) {
        const int K = m_pack ? m_pack->kDim : 64;
        outZ.assign(static_cast<std::size_t>(K), 0.f);
        return;
    }
    const int K = m_pack->kDim;
    outZ.assign(static_cast<std::size_t>(K), 0.f);
    const int nT = static_cast<int>(m_steps.size());
    const int nL = m_pack->numTaps;
    const double ct = std::clamp(tVal, 0.0, double(nT - 1));
    const double cl = std::clamp(lVal, 0.0, double(std::max(0, nL - 1)));

    const int t0 = std::clamp(int(std::floor(ct)), 0, nT - 1);
    const int t1 = std::min(nT - 1, t0 + 1);
    const float ut = float(ct - double(t0));

    const int l0 = std::clamp(int(std::floor(cl)), 0, nL - 1);
    const int l1 = std::min(nL - 1, l0 + 1);
    const float ul = float(cl - double(l0));

    const auto &z00 = m_steps[static_cast<std::size_t>(t0)].emaZ[static_cast<std::size_t>(l0)];
    const auto &z10 = m_steps[static_cast<std::size_t>(t1)].emaZ[static_cast<std::size_t>(l0)];
    const auto &z01 = m_steps[static_cast<std::size_t>(t0)].emaZ[static_cast<std::size_t>(l1)];
    const auto &z11 = m_steps[static_cast<std::size_t>(t1)].emaZ[static_cast<std::size_t>(l1)];
    if (static_cast<int>(z00.size()) < K || static_cast<int>(z10.size()) < K ||
        static_cast<int>(z01.size()) < K || static_cast<int>(z11.size()) < K) {
        return;
    }

    // Smooth C^1 Catmull-Rom spherical spline across tokens when temporal smoothing is active.
    // Passes identically through every integer token (ut == 0 / ut == 1) and reduces to exact linear at 0.0.
    const float smoothBlend = float(std::clamp(m_temporalSmoothing, 0.0, 1.0));
    const bool useCubic = (smoothBlend > 0.01f && nT >= 3 && t0 != t1 && ut > 1e-4f && ut < 0.9999f);
    if (useCubic) {
        const int tm1 = std::max(0, t0 - 1);
        const int tp1 = std::min(nT - 1, t1 + 1);
        const auto &zm0 = m_steps[static_cast<std::size_t>(tm1)].emaZ[static_cast<std::size_t>(l0)];
        const auto &zm1 = m_steps[static_cast<std::size_t>(tm1)].emaZ[static_cast<std::size_t>(l1)];
        const auto &zp0 = m_steps[static_cast<std::size_t>(tp1)].emaZ[static_cast<std::size_t>(l0)];
        const auto &zp1 = m_steps[static_cast<std::size_t>(tp1)].emaZ[static_cast<std::size_t>(l1)];
        if (static_cast<int>(zm0.size()) >= K && static_cast<int>(zm1.size()) >= K &&
            static_cast<int>(zp0.size()) >= K && static_cast<int>(zp1.size()) >= K) {
            const float u = ut;
            const float u2 = u * u;
            const float u3 = u2 * u;
            const float h00 = 2.f * u3 - 3.f * u2 + 1.f;
            const float h10 = u3 - 2.f * u2 + u;
            const float h01 = -2.f * u3 + 3.f * u2;
            const float h11 = u3 - u2;
            const float oneMinusUl = 1.f - ul;
            const float oneMinusU = 1.f - u;
            const float oneMinusS = 1.f - smoothBlend;
            float sq = 0.f;
            for (int k = 0; k < K; ++k) {
                const std::size_t ki = static_cast<std::size_t>(k);
                const float p0 = zm0[ki] * oneMinusUl + zm1[ki] * ul;
                const float p1 = z00[ki] * oneMinusUl + z01[ki] * ul;
                const float p2 = z10[ki] * oneMinusUl + z11[ki] * ul;
                const float p3 = zp0[ki] * oneMinusUl + zp1[ki] * ul;
                const float m1 = 0.5f * (p2 - p0);
                const float m2 = 0.5f * (p3 - p1);
                const float vCubic = h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
                const float vLin = p1 * oneMinusU + p2 * u;
                const float v = vLin * oneMinusS + vCubic * smoothBlend;
                outZ[ki] = v;
                sq += v * v;
            }
            const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
            for (int k = 0; k < K; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
            return;
        }
    }

    float sq = 0.f;
    for (int k = 0; k < K; ++k) {
        const std::size_t ki = static_cast<std::size_t>(k);
        const float v0 = z00[ki] * (1.f - ut) + z10[ki] * ut;
        const float v1 = z01[ki] * (1.f - ut) + z11[ki] * ut;
        const float v = v0 * (1.f - ul) + v1 * ul;
        outZ[ki] = v;
        sq += v * v;
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < K; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
}

void AutobraneFlightItem::sampleLiveBurstZ(int tStart, int tEnd, double lVal,
                                           std::vector<float> &outZ) const {
    if (!m_pack || m_steps.empty()) {
        const int K = m_pack ? m_pack->kDim : 64;
        outZ.assign(static_cast<std::size_t>(K), 0.f);
        return;
    }
    const int nT = static_cast<int>(m_steps.size());
    tStart = std::clamp(tStart, 0, nT - 1);
    tEnd = std::clamp(tEnd, tStart, nT - 1);
    if (tStart == tEnd) {
        sampleZ(double(tEnd), lVal, outZ);
        return;
    }

    const int K = m_pack->kDim;
    const int nL = m_pack->numTaps;
    const double cl = std::clamp(lVal, 0.0, double(std::max(0, nL - 1)));
    const int l0 = std::clamp(int(std::floor(cl)), 0, nL - 1);
    const int l1 = std::min(nL - 1, l0 + 1);
    const float ul = float(cl - double(l0));
    const float oneMinusUl = 1.f - ul;

    // 1-frame anti-aliasing integration across tokens arrived within the current 16 ms monitor frame
    // (recency-weighted so newer tokens dominate while preventing 200 tok/s Nyquist aliasing strobes).
    outZ.assign(static_cast<std::size_t>(K), 0.f);
    for (int ti = tStart; ti <= tEnd; ++ti) {
        const float w = std::exp(-0.40f * float(tEnd - ti));
        const auto &z0 = m_steps[static_cast<std::size_t>(ti)].emaZ[static_cast<std::size_t>(l0)];
        const auto &z1 = m_steps[static_cast<std::size_t>(ti)].emaZ[static_cast<std::size_t>(l1)];
        if (static_cast<int>(z0.size()) < K || static_cast<int>(z1.size()) < K) continue;
        for (int k = 0; k < K; ++k) {
            const std::size_t ki = static_cast<std::size_t>(k);
            outZ[ki] += w * (z0[ki] * oneMinusUl + z1[ki] * ul);
        }
    }
    float sq = 0.f;
    for (int k = 0; k < K; ++k) sq += outZ[static_cast<std::size_t>(k)] * outZ[static_cast<std::size_t>(k)];
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < K; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
}

void AutobraneFlightItem::evalZToCoarse(const float *z, int kDim, std::vector<float> &outCoarse,
                                        bool captureTop10) {
    if (!m_pack || !z || kDim <= 0) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int KPack = pk.kDim;
    const int K = std::min(kDim, KPack);
    const float *uBase = pk.uXeno.data();
    float *sims = captureTop10 ? m_rawSims.data() : m_tmpSims.data();

    float meanR = 0.f;
    const int k4 = K & ~3;
    for (int i = 0; i < C; ++i) {
        const float *u = uBase + static_cast<std::size_t>(i) * static_cast<std::size_t>(KPack);
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        int k = 0;
        for (; k < k4; k += 4) {
            s0 += u[k + 0] * z[k + 0];
            s1 += u[k + 1] * z[k + 1];
            s2 += u[k + 2] * z[k + 2];
            s3 += u[k + 3] * z[k + 3];
        }
        float dot = (s0 + s1) + (s2 + s3);
        for (; k < K; ++k) dot += u[k] * z[k];
        sims[i] = dot;
        meanR += dot;
    }
    meanR /= float(C);

    // Keep m_curRes storing the active layer's spike weights when captureTop10 is true;
    // for ghost layers use a scratch buffer so hover-to-focus always sees active layer weights!
    std::vector<float> ghostRes;
    std::vector<float> &resBuf = captureTop10 ? m_curRes : ghostRes;
    if (!captureTop10) resBuf.resize(static_cast<std::size_t>(C));

    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, sims[i] - meanR);
        resBuf[static_cast<std::size_t>(i)] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    const float invE = 1.f / maxEx;
    for (int i = 0; i < C; ++i) {
        const float v = resBuf[static_cast<std::size_t>(i)];
        if (v > 1e-5f) {
            const float u = v * invE;
            resBuf[static_cast<std::size_t>(i)] = u * std::sqrt(u);
        } else {
            resBuf[static_cast<std::size_t>(i)] = 0.f;
        }
    }

    evalCoarseField(resBuf, outCoarse);

    if (captureTop10) {
        const int nTop = std::min(10, C);
        int topIdx[10]{};
        float topVal[10];
        for (int r = 0; r < nTop; ++r) topVal[r] = -9.f;
        for (int i = 0; i < C; ++i) {
            const float v = sims[i];
            if (v > topVal[nTop - 1]) {
                int pos = nTop - 1;
                while (pos > 0 && v > topVal[pos - 1]) {
                    topVal[pos] = topVal[pos - 1];
                    topIdx[pos] = topIdx[pos - 1];
                    --pos;
                }
                topVal[pos] = v;
                topIdx[pos] = i;
            }
        }
        m_top10.assign(topIdx, topIdx + nTop);
    }
}

void AutobraneFlightItem::rebuildCanopyGrid() {
    if (!m_pack) return;
    ensureKernel(float(m_fmriSharpness));
    evalCoarseField(m_pack->canopyH, m_coarseCan);
    float mx = 1e-6f;
    for (float v : m_coarseCan) mx = std::max(mx, v);
    const float inv = 1.f / (mx + 1e-8f);
    for (float &v : m_coarseCan) v *= inv;
    upsampleBicubic(m_coarseCan, kCoarseLon, kCoarseLat, m_curZCan, kNLon, kNLat);
    m_canopyDirty = false;
}

void AutobraneFlightItem::rebuildFidelityGrid() {
    if (!m_pack || !m_pack->hasLayoutFidelity ||
        static_cast<int>(m_pack->layoutFidelity.size()) != m_pack->numConcepts) {
        m_coarseFid.assign(kCoarseGrid, 0.f);
        m_curZFid.assign(kNGrid, 0.f);
        m_fidelityDirty = false;
        return;
    }
    ensureKernel(float(m_fmriSharpness));
    const int C = m_pack->numConcepts;
    m_coarseFid.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(m_kernOff.size()) == C + 1) {
        const int *off = m_kernOff.data();
        const int *cells = m_kernCell.data();
        const float *kw = m_kernW.data();
        const float *fid = m_pack->layoutFidelity.data();
        for (int p = 0; p < C; ++p) {
            const float fv = clampf(fid[p], 0.f, 1.f);
            const int a = off[p];
            const int b = off[p + 1];
            for (int m = a; m < b; ++m) {
                m_coarseFid[static_cast<std::size_t>(cells[m])] += kw[m] * fv;
            }
        }
        const float fallback = std::max(0.f, m_pack->meanLayoutFidelity);
        for (int g = 0; g < kCoarseGrid; ++g) {
            const float den = m_kernDen[static_cast<std::size_t>(g)];
            m_coarseFid[static_cast<std::size_t>(g)] =
                (den > 1e-4f) ? clampf(m_coarseFid[static_cast<std::size_t>(g)] / den, 0.f, 1.f) : fallback;
        }
    }
    upsampleBicubic(m_coarseFid, kCoarseLon, kCoarseLat, m_curZFid, kNLon, kNLat);
    for (float &v : m_curZFid) v = clampf(v, 0.f, 1.f);
    m_fidelityDirty = false;
}

void AutobraneFlightItem::rebuildMatingGrid() {
    if (!m_pack || !m_pack->hasMatingHonesty ||
        static_cast<int>(m_pack->matingHonesty.size()) != m_pack->numConcepts) {
        m_coarseMating.assign(kCoarseGrid, 0.f);
        m_curZMating.assign(kNGrid, 0.f);
        m_matingDirty = false;
        return;
    }
    ensureKernel(float(m_fmriSharpness));
    const int C = m_pack->numConcepts;
    m_coarseMating.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(m_kernOff.size()) == C + 1) {
        const int *off = m_kernOff.data();
        const int *cells = m_kernCell.data();
        const float *kw = m_kernW.data();
        const float *hon = m_pack->matingHonesty.data();
        for (int p = 0; p < C; ++p) {
            const float mv = clampf(hon[p], 0.f, 1.f);
            const int a = off[p];
            const int b = off[p + 1];
            for (int m = a; m < b; ++m) {
                m_coarseMating[static_cast<std::size_t>(cells[m])] += kw[m] * mv;
            }
        }
        const float fallback = clampf(m_pack->meanMatingHonesty >= 0.f ? m_pack->meanMatingHonesty : 0.5f, 0.f, 1.f);
        for (int g = 0; g < kCoarseGrid; ++g) {
            const float den = m_kernDen[static_cast<std::size_t>(g)];
            m_coarseMating[static_cast<std::size_t>(g)] =
                (den > 1e-4f) ? clampf(m_coarseMating[static_cast<std::size_t>(g)] / den, 0.f, 1.f) : fallback;
        }
    }
    upsampleBicubic(m_coarseMating, kCoarseLon, kCoarseLat, m_curZMating, kNLon, kNLat);
    for (float &v : m_curZMating) v = clampf(v, 0.f, 1.f);
    m_matingDirty = false;
}

float AutobraneFlightItem::sampleGrid(const std::vector<float> &grid, float lonN, float latN) const {
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kNLon - 1), 0.f, float(kNLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kNLat - 1), 0.f, float(kNLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kNLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[i00] + tx * grid[i00 + 1]) +
           ty * ((1.f - tx) * grid[i00 + kNLon] + tx * grid[i00 + kNLon + 1]);
}

float AutobraneFlightItem::sampleCoarseGrid(const std::vector<float> &grid, float lonN, float latN) const {
    if (static_cast<int>(grid.size()) < kCoarseGrid) return 0.f;
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kCoarseLon - 1), 0.f, float(kCoarseLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kCoarseLat - 1), 0.f, float(kCoarseLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kCoarseLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[i00] + tx * grid[i00 + 1]) +
           ty * ((1.f - tx) * grid[i00 + kCoarseLon] + tx * grid[i00 + kCoarseLon + 1]);
}

void AutobraneFlightItem::computeAttractorFromZ(const float *z, int kDim, float out3[3]) const {
    if (!m_pack || !z || kDim <= 0) {
        out3[0] = 1.f; out3[1] = 0.f; out3[2] = 0.f;
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int KPack = pk.kDim;
    const int K = std::min(kDim, KPack);
    const int nScan = m_attrLandmarks.empty() ? C : static_cast<int>(m_attrLandmarks.size());
    const int nTop = std::min(12, nScan);
    int topIdx[12]{};
    float topVal[12];
    for (int m = 0; m < nTop; ++m) topVal[m] = -9.f;

    for (int j = 0; j < nScan; ++j) {
        const int i = m_attrLandmarks.empty() ? j : m_attrLandmarks[static_cast<std::size_t>(j)];
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(KPack);
        float dot = 0.f;
        for (int k = 0; k < K; ++k) dot += u[k] * z[k];
        if (dot > topVal[nTop - 1]) {
            int pos = nTop - 1;
            while (pos > 0 && dot > topVal[pos - 1]) {
                topVal[pos] = topVal[pos - 1];
                topIdx[pos] = topIdx[pos - 1];
                --pos;
            }
            topVal[pos] = dot;
            topIdx[pos] = i;
        }
    }

    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int m = 0; m < nTop; ++m) {
        const float w = std::exp((topVal[m] - topVal[0]) * 10.f);
        const int id = topIdx[m];
        sx += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 0];
        sy += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 1];
        sz += w * pk.cU3[static_cast<std::size_t>(id) * 3 + 2];
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sx * sx + sy * sy + sz * sz));
    out3[0] = sx * inv;
    out3[1] = sy * inv;
    out3[2] = sz * inv;
}

void AutobraneFlightItem::adaptPreviewPackForLive(int numTapsIn, int hiddenDim) {
    if (!m_pack) buildPreviewAtlas();
    auto pk = std::make_shared<XenoPack>(*m_pack);
    const int T = std::clamp(numTapsIn, 1, kMaxTaps);
    const int H = std::max(1, hiddenDim);
    pk->numTaps = T;
    pk->hiddenDim = H;
    pk->tapBlocks.resize(static_cast<std::size_t>(T));
    pk->probeCos.assign(static_cast<std::size_t>(T), 0.f);
    pk->tapLabels.clear();
    pk->tapLabels.reserve(T);
    for (int d = 0; d < T; ++d) {
        pk->tapBlocks[static_cast<std::size_t>(d)] = d;
        if (d < m_fallbackTapLabels.size() && !m_fallbackTapLabels[d].isEmpty()) {
            pk->tapLabels.push_back(m_fallbackTapLabels[d]);
        } else {
            pk->tapLabels.push_back(QString("D%1").arg(d));
        }
    }

    const int K = pk->kDim;
    pk->muX.assign(static_cast<std::size_t>(T) * H, 0.f);
    pk->muT.assign(static_cast<std::size_t>(T) * K, 0.f);
    pk->wPk.resize(static_cast<std::size_t>(T) * H * K);

    // Deterministic quasi-orthogonal Johnson-Lindenstrauss projection W_pk[T, H, K]
    // so models without a fitted XBRN v1 pack still stream smooth live cortical trajectories!
    const float scale = std::sqrt(2.f / std::max(1.f, float(H)));
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < H; ++i) {
            float *row = pk->wPk.data() + (static_cast<std::size_t>(t) * H + i) * K;
            const float phase0 = float(i) * 0.6180339887f + float(t) * 0.137f;
            for (int k = 0; k < K; ++k) {
                row[k] = scale * std::cos(phase0 * float(k + 1) + float(k * k) * 0.173f);
            }
        }
    }

    pk->famTag = QString("Live Cortical Projection · H=%1 · %2L").arg(H).arg(T);
    pk->modeText = QStringLiteral("Live Uncalibrated");
    m_pack = pk;
    m_tapPinv.assign(static_cast<std::size_t>(T), {});
    m_depthT = std::clamp(m_depthT, 0.0, double(std::max(0, T - 1)));
    m_statusText = QString("Live projection (H=%1 · %2L) · Click BUILD PACK for semantic Plato's Key")
                       .arg(H)
                       .arg(T);
    emit packChanged();
}

void AutobraneFlightItem::projectTapsIntoStep(const float *tapsNxH, int numTapsIn, int hiddenDim,
                                              FlightStep &step) {
    if (!m_pack || !tapsNxH || numTapsIn < 1 || hiddenDim != m_pack->hiddenDim) return;
    const auto &pk = *m_pack;
    const int T = pk.numTaps;
    const int H = pk.hiddenDim;
    const int K = pk.kDim;
    const float beta = float(m_emaBeta);

    step.rawZ.assign(static_cast<std::size_t>(T), std::vector<float>(static_cast<std::size_t>(K), 0.f));
    step.emaZ.assign(static_cast<std::size_t>(T), std::vector<float>(static_cast<std::size_t>(K), 0.f));
    step.outOfBrane.assign(static_cast<std::size_t>(T), -1.f);
    step.pos3.resize(static_cast<std::size_t>(T));
    step.rawH16.resize(static_cast<std::size_t>(T));
    step.rawHNorm.assign(static_cast<std::size_t>(T), 1.f);

    // Project all T depth taps through closed-form Plato's Key W_PK[d]:
    //   x = unit(h) - mu_x[d]
    //   z_proj = x @ W_pk[d]   (exact out-of-brane energy ratio = sqrt(1 - ||z_proj||^2 / ||x||^2))
    //   z_raw  = unit( z_proj + mu_t[d] )
    std::vector<float> hUnit(static_cast<std::size_t>(H));
    std::vector<float> zBuf(static_cast<std::size_t>(K));
    for (int d = 0; d < T; ++d) {
        int srcD = d;
        if (numTapsIn != T) {
            // Exact quartile alignment when e.g. an 8-tap server [4,9,14,19,24,29,34,39] feeds a 4-tap [9,19,29,39] pack
            if (T == 4 && (numTapsIn % 4) == 0) {
                srcD = std::clamp(((d + 1) * numTapsIn) / 4 - 1, 0, numTapsIn - 1);
            } else {
                srcD = std::clamp((T == 1) ? (numTapsIn - 1)
                                           : int(std::round(double(d) * double(numTapsIn - 1) / double(T - 1))),
                                  0, numTapsIn - 1);
            }
        }
        const float *h = tapsNxH + static_cast<std::size_t>(srcD) * H;
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) {
            const float hv = std::isfinite(h[i]) ? h[i] : 0.f;
            hUnit[static_cast<std::size_t>(i)] = hv;
            n2 += double(hv) * double(hv);
        }
        const float rawNorm = std::max(1e-8f, float(std::sqrt(n2)));
        step.rawHNorm[static_cast<std::size_t>(d)] = rawNorm;
        const float invN = 1.f / rawNorm;
        auto &h16 = step.rawH16[static_cast<std::size_t>(d)];
        h16.resize(static_cast<std::size_t>(H));
        const float *muX = pk.muX.data() + static_cast<std::size_t>(d) * H;
        double totalSq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float hu = hUnit[static_cast<std::size_t>(i)] * invN;
            h16[static_cast<std::size_t>(i)] = f32ToF16Bits(hu);
            const float x = hu - muX[i];
            hUnit[static_cast<std::size_t>(i)] = x;
            totalSq += double(x) * double(x);
        }

        const float *wPk = pk.wPk.data() + static_cast<std::size_t>(d) * H * K;
        const float *muT = pk.muT.data() + static_cast<std::size_t>(d) * K;
        std::fill(zBuf.begin(), zBuf.end(), 0.f);
        for (int i = 0; i < H; ++i) {
            const float x = hUnit[static_cast<std::size_t>(i)];
            const float *wRow = wPk + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) zBuf[static_cast<std::size_t>(k)] += x * wRow[k];
        }
        // Compute Out-of-Brane Energy Ratio BEFORE adding muT!
        double projSq = 0.0;
        for (int k = 0; k < K; ++k) {
            const double pv = double(zBuf[static_cast<std::size_t>(k)]);
            projSq += pv * pv;
        }
        const float explained = clampf(float(projSq / std::max(totalSq, 1e-12)), 0.f, 1.f);
        step.outOfBrane[static_cast<std::size_t>(d)] = std::sqrt(std::max(0.f, 1.f - explained));

        float zSq = 0.f;
        for (int k = 0; k < K; ++k) {
            const float v = zBuf[static_cast<std::size_t>(k)] + muT[k];
            zBuf[static_cast<std::size_t>(k)] = v;
            zSq += v * v;
        }
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        auto &rawD = step.rawZ[static_cast<std::size_t>(d)];
        for (int k = 0; k < K; ++k) rawD[static_cast<std::size_t>(k)] = zBuf[static_cast<std::size_t>(k)] * invZ;

        auto &emaD = step.emaZ[static_cast<std::size_t>(d)];
        if (m_steps.empty() || beta < 0.01f || static_cast<int>(m_steps.back().emaZ.size()) != T ||
            static_cast<int>(m_steps.back().emaZ[static_cast<std::size_t>(d)].size()) != K) {
            emaD = rawD;
        } else {
            const auto &prev = m_steps.back().emaZ[static_cast<std::size_t>(d)];
            float eSq = 0.f;
            for (int k = 0; k < K; ++k) {
                const std::size_t ki = static_cast<std::size_t>(k);
                const float v = beta * prev[ki] + (1.f - beta) * rawD[ki];
                emaD[ki] = v;
                eSq += v * v;
            }
            const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
            for (int k = 0; k < K; ++k) emaD[static_cast<std::size_t>(k)] *= invE;
        }
        computeAttractorFromZ(emaD.data(), K, step.pos3[static_cast<std::size_t>(d)].data());
    }
}

void AutobraneFlightItem::ingestLiveTap(const std::vector<float> &tapsNxH, int numTapsIn,
                                        int hiddenDim, int tokenId, const QString &tokText,
                                        int pos, bool inThinking, bool isPrefill) {
    if (!m_acceptLiveTaps) return;
    if (numTapsIn < 1 || hiddenDim < 1 ||
        static_cast<int>(tapsNxH.size()) < numTapsIn * hiddenDim) {
        return;
    }

    // When the Autobrane tab is hidden (e.g. user is chatting in Telemetry / Loader or steering
    // in Affect Lab), NEVER run the multi-million-FLOP W_PK matrix projection synchronously on the
    // GUI thread at 180+ tok/s! Queue the raw tap cheaply and time-slice project it on tab focus.
    if (m_suspendRender || !isVisible()) {
        if (!m_deferredTaps.empty()) {
            const auto &prev = m_deferredTaps.back();
            if (pos <= prev.pos || (isPrefill && !prev.isPrefill)) {
                m_deferredTaps.clear();
            }
        }
        DeferredTap dt;
        dt.tapsNxH.assign(tapsNxH.begin(),
                          tapsNxH.begin() + static_cast<std::size_t>(numTapsIn) * hiddenDim);
        dt.numTapsIn = numTapsIn;
        dt.hiddenDim = hiddenDim;
        dt.tokenId = tokenId;
        dt.tokText = tokText;
        dt.pos = pos;
        dt.inThinking = inThinking;
        dt.isPrefill = isPrefill;
        m_deferredTaps.push_back(std::move(dt));
        constexpr std::size_t kMaxDeferred = 512;
        if (m_deferredTaps.size() > kMaxDeferred) {
            m_deferredTaps.pop_front();
        }
        return;
    }

    if (!m_pack) {
        buildPreviewAtlas();
    }
    if (m_isPreviewAtlas && (m_pack->hiddenDim != hiddenDim || m_pack->numTaps != numTapsIn)) {
        adaptPreviewPackForLive(numTapsIn, hiddenDim);
    }
    if (!m_pack || hiddenDim != m_pack->hiddenDim) {
        return;
    }

    // Drop synthetic preview trajectory the instant the first genuine live tap arrives!
    if (m_hasPreviewSteps) {
        clearPeakDecodeState();
        probes()->reset();
        m_steps.clear();
        m_hasPreviewSteps = false;
        m_lastIngestedPos = -1;
        m_playT = 0.0;
        resetMembraneSmoothing();
        m_playingFlight = false;
        m_liveFollow = true;
        if (!m_ghostRibbon.empty() || m_branchStepIdx >= 0) {
            m_ghostRibbon.clear();
            m_branchStepIdx = -1;
            m_branchSummary.clear();
            emit sculptChanged();
        }
    }

    // Start a fresh thought-flight automatically when a new generation resets sequence pos
    // or begins a fresh prefill after a previous decode phase (even if the new prompt is longer!).
    const bool newGenReset =
        !m_steps.empty() &&
        (pos <= m_lastIngestedPos || (isPrefill && !m_steps.back().isPrefill));
    if (newGenReset) {
        clearPeakDecodeState();
        probes()->reset();
        m_steps.clear();
        m_playT = 0.0;
        resetMembraneSmoothing();
        if (!m_loomChainSegments.isEmpty()) {
            m_loomSessionId.clear();
            m_loomNodeId.clear();
            m_loomChainSummary.clear();
            m_loomChainSegments.clear();
            emit loomChainChanged();
        }
        if (!m_ghostRibbon.empty() || m_branchStepIdx >= 0) {
            m_ghostRibbon.clear();
            m_branchStepIdx = -1;
            m_branchSummary.clear();
            emit sculptChanged();
        }
    }
    m_lastIngestedPos = pos;

    FlightStep step;
    step.seq = m_nextStepSeq++;
    step.tokenId = tokenId;
    step.tokText = tokText.isEmpty() ? QString("#%1").arg(tokenId) : tokText;
    step.pos = pos;
    step.inThinking = inThinking;
    step.isPrefill = isPrefill;
    projectTapsIntoStep(tapsNxH.data(), numTapsIn, hiddenDim, step);

    m_steps.push_back(std::move(step));
    if (static_cast<int>(m_steps.size()) > kMaxSteps) {
        m_steps.pop_front();
        m_playT = std::max(0.0, m_playT - 1.0);
        if (m_branchStepIdx > 0) --m_branchStepIdx;
        else if (m_branchStepIdx == 0) {
            m_ghostRibbon.clear();
            m_branchStepIdx = -1;
        }
    }

    // Coalesce 120-item QML token ribbon rebuilds (~4.5 Hz during fast streaming).
    // When reviewing an earlier token (!m_liveFollow), NEVER re-rasterize the 3D terrain on background token arrivals.
    const bool firstStep = (m_steps.size() == 1);
    if (firstStep || !m_lastTokenListTimer.isValid() || m_lastTokenListTimer.elapsed() >= 220) {
        m_tokenListDirty = false;
        rebuildTokenList();
    } else {
        m_tokenListDirty = true;
    }

    if (m_liveFollow && !m_playingFlight) {
        // Stay locked right on the live token head (zero chase lag behind live text!).
        m_playT = double(m_steps.size() - 1);
        if (displayMode() == QStringLiteral("mapper")) {
            // Fast path for live 3D Mapper-Reeb: skip 10K-concept terrain rasterization completely!
            emit liveMapperStepArrived(static_cast<int>(m_steps.size()) - 1, newGenReset || firstStep);
            return;
        }
        if (firstStep) {
            m_lastLiveRenderedSeq = m_steps.back().seq;
            m_liveBurstCount = 1;
            m_liveWindowActive = false;
            m_smoothProfile = SmoothProfile::Live;
            m_liveFrameDirty = false;
            syncFrame(true, true);
            update();
        } else {
            // Hand off to the 60 FPS (16 ms) tickAnimation() loop so high-speed 150-200 tok/s
            // bursts render at full monitor refresh with 1-frame anti-aliasing and fast micro-flow.
            m_liveFrameDirty = true;
        }
    } else if (firstStep) {
        syncFrame(true, true);
        update();
    }
    emit liveMapperStepArrived(static_cast<int>(m_steps.size()) - 1, newGenReset || firstStep);
}

int AutobraneFlightItem::activeLoomSegmentIdx() const {
    if (m_loomChainSegments.isEmpty() || m_steps.empty()) return -1;
    const int idx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
    return m_steps[static_cast<std::size_t>(idx)].segmentIdx;
}

void AutobraneFlightItem::clearLoomChain() {
    if (m_loomChainSegments.isEmpty() && m_loomSessionId.isEmpty() && m_loomNodeId.isEmpty()) return;
    m_loomSessionId.clear();
    m_loomNodeId.clear();
    m_loomChainSummary.clear();
    m_loomChainSegments.clear();
    for (auto &st : m_steps) {
        st.segmentIdx = -1;
        st.segmentNodeId.clear();
        st.segmentOp.clear();
        st.segmentLabel.clear();
        st.isSegmentStart = false;
    }
    rebuildTokenList();
    emit loomChainChanged();
    syncFrame(true);
    update();
}

bool AutobraneFlightItem::ingestLoomChainFlight(const QVariantMap &meta, const QByteArray &bf16Taps) {
    const int numTokens = meta.value(QStringLiteral("num_tokens")).toInt();
    const int numTapsIn = meta.value(QStringLiteral("num_taps")).toInt();
    const int hiddenDim = meta.value(QStringLiteral("hidden_dim")).toInt();
    if (numTokens < 1 || numTapsIn < 1 || hiddenDim < 1) return false;

    const std::size_t strideVals = static_cast<std::size_t>(numTapsIn) * static_cast<std::size_t>(hiddenDim);
    const std::size_t needBytes = static_cast<std::size_t>(numTokens) * strideVals * sizeof(std::uint16_t);
    if (static_cast<std::size_t>(bf16Taps.size()) < needBytes) return false;

    if (!m_pack) {
        buildPreviewAtlas();
    }
    if (m_isPreviewAtlas && (m_pack->hiddenDim != hiddenDim || m_pack->numTaps != numTapsIn)) {
        adaptPreviewPackForLive(numTapsIn, hiddenDim);
    }
    if (!m_pack || hiddenDim != m_pack->hiddenDim) {
        return false;
    }

    clearPeakDecodeState();
    m_liveFrameDirty = false;
    m_tokenListDirty = false;
    m_hasPreviewSteps = false;
    probes()->reset();
    m_deferredTaps.clear();
    m_steps.clear();
    m_lastIngestedPos = -1;
    m_liveFollow = false;
    m_playingOrbit = false;
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();

    const QVariantList tokIds = meta.value(QStringLiteral("token_ids")).toList();
    const QVariantList tokTexts = meta.value(QStringLiteral("token_texts")).toList();
    const QVariantList inThinkList = meta.value(QStringLiteral("in_thinking")).toList();
    const QVariantList rawSegs = meta.value(QStringLiteral("segments")).toList();

    // Map each token index [0..numTokens-1] to its owning lineage segment.
    struct SegInfo {
        int idx = -1;
        QString nodeId;
        QString op;
        QString label;
        int startPos = 0;
        int endPos = -1;
    };
    std::vector<SegInfo> segInfos;
    segInfos.reserve(static_cast<std::size_t>(rawSegs.size()));
    for (int i = 0; i < rawSegs.size(); ++i) {
        const QVariantMap sm = rawSegs[i].toMap();
        SegInfo si;
        si.idx = i;
        si.nodeId = sm.value(QStringLiteral("node_id")).toString();
        si.op = sm.value(QStringLiteral("op")).toString();
        si.label = sm.value(QStringLiteral("label")).toString();
        si.startPos = std::clamp(sm.value(QStringLiteral("start_pos")).toInt(), 0, numTokens - 1);
        si.endPos = sm.value(QStringLiteral("end_pos")).toInt();
        segInfos.push_back(std::move(si));
    }

    const int nKeep = std::min(numTokens, kMaxSteps);
    const int offset = numTokens - nKeep;
    const auto *bf16Ptr = reinterpret_cast<const std::uint16_t *>(bf16Taps.constData());
    std::vector<float> stepF32(strideVals);

    auto bf16ToF32 = [](std::uint16_t bits) noexcept -> float {
        const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float f = 0.f;
        std::memcpy(&f, &u, sizeof(float));
        return std::isfinite(f) ? f : 0.f;
    };

    for (int t = offset; t < numTokens; ++t) {
        const std::uint16_t *srcRow = bf16Ptr + static_cast<std::size_t>(t) * strideVals;
        for (std::size_t j = 0; j < strideVals; ++j) {
            stepF32[j] = bf16ToF32(srcRow[j]);
        }

        FlightStep step;
        step.seq = m_nextStepSeq++;
        step.tokenId = (t < tokIds.size()) ? tokIds[t].toInt() : -1;
        const QString tx = (t < tokTexts.size()) ? tokTexts[t].toString() : QString();
        step.tokText = tx.isEmpty() ? QString("#%1").arg(step.tokenId) : tx;
        step.pos = t - offset;
        step.inThinking = (t < inThinkList.size()) ? inThinkList[t].toBool() : false;
        step.isPrefill = false;

        // Assign owning lineage segment (last segment whose [startPos..endPos] covers `t`).
        for (const auto &si : segInfos) {
            if (si.endPos >= si.startPos && t >= si.startPos && t <= si.endPos) {
                step.segmentIdx = si.idx;
                step.segmentNodeId = si.nodeId;
                step.segmentOp = si.op;
                step.segmentLabel = si.label;
                step.isSegmentStart = (t == si.startPos);
            }
        }
        if (step.segmentIdx < 0 && !segInfos.empty()) {
            const auto &lastS = segInfos.back();
            step.segmentIdx = lastS.idx;
            step.segmentNodeId = lastS.nodeId;
            step.segmentOp = lastS.op;
            step.segmentLabel = lastS.label;
        }

        projectTapsIntoStep(stepF32.data(), numTapsIn, hiddenDim, step);
        m_steps.push_back(std::move(step));
    }
    m_lastIngestedPos = static_cast<int>(m_steps.size()) - 1;

    // Persist adjusted segment list for QML breadcrumb pills & jump-to-branch controls.
    QVariantList adjSegs;
    for (int i = 0; i < rawSegs.size(); ++i) {
        QVariantMap sm = rawSegs[i].toMap();
        const int sPos = std::clamp(sm.value(QStringLiteral("start_pos")).toInt() - offset,
                                    0, std::max(0, static_cast<int>(m_steps.size()) - 1));
        const int eRaw = sm.value(QStringLiteral("end_pos")).toInt() - offset;
        const int ePos = (eRaw < sPos) ? (sPos - 1)
                                       : std::clamp(eRaw, sPos, std::max(0, static_cast<int>(m_steps.size()) - 1));
        sm.insert(QStringLiteral("start_pos"), sPos);
        sm.insert(QStringLiteral("end_pos"), ePos);
        sm.insert(QStringLiteral("token_count"), std::max(0, ePos - sPos + 1));
        adjSegs.push_back(sm);
    }

    m_loomSessionId = meta.value(QStringLiteral("session_id")).toString();
    m_loomNodeId = meta.value(QStringLiteral("node_id")).toString();
    m_loomChainSummary = meta.value(QStringLiteral("chain_summary")).toString();
    m_loomChainSegments = adjSegs;

    // Begin at token 0 and play through the chain so the user immediately sees it evolve!
    m_playT = 0.0;
    resetMembraneSmoothing();
    m_playingFlight = (m_steps.size() > 1);
    rebuildTokenList();
    emit sculptChanged();
    emit loomChainChanged();
    syncFrame(true, true);
    update();
    return true;
}

void AutobraneFlightItem::setThoughtChainOverlay(const QVariantMap &chainResult) {
    m_causalNodes.clear();
    m_causalEdges.clear();
    m_causalOverlaySummary.clear();

    const QVariantList rawNodes = chainResult.value(QStringLiteral("nodes")).toList();
    QHash<QString, int> idToIdx;
    idToIdx.reserve(rawNodes.size());
    int positionedCount = 0;

    for (const QVariant &nv : rawNodes) {
        const QVariantMap nm = nv.toMap();
        const QString id = nm.value(QStringLiteral("id")).toString().trimmed();
        if (id.isEmpty()) continue;

        CausalNode node;
        node.id = id;
        node.label = nm.value(QStringLiteral("label"), id).toString().trimmed();
        if (node.label.isEmpty()) node.label = id;
        node.kind = nm.value(QStringLiteral("kind"), QStringLiteral("verbal")).toString().trimmed().toLower();
        node.pos = nm.value(QStringLiteral("pos"), 0).toInt();
        node.peakLayer = nm.value(QStringLiteral("peak_layer"), 0).toInt();
        node.hasBranePos = nm.value(QStringLiteral("has_brane_pos"), false).toBool();
        node.braneLon = clampf(float(nm.value(QStringLiteral("brane_lon"), 0.0).toDouble()), -1.f, 1.f);
        node.braneLat = clampf(float(nm.value(QStringLiteral("brane_lat"), 0.0).toDouble()), -1.f, 1.f);
        node.braneTopConcept = nm.value(QStringLiteral("brane_top_concept")).toString().trimmed();
        node.outputDeltaLogp = float(nm.value(QStringLiteral("output_delta_logp"), 0.0).toDouble());
        if (node.hasBranePos) ++positionedCount;

        idToIdx.insert(node.id, static_cast<int>(m_causalNodes.size()));
        m_causalNodes.push_back(std::move(node));
    }

    const QVariantList rawEdges = chainResult.value(QStringLiteral("edges")).toList();
    int verifiedCount = 0;
    for (const QVariant &ev : rawEdges) {
        const QVariantMap em = ev.toMap();
        const QString srcId = em.value(QStringLiteral("src_id")).toString().trimmed();
        const QString dstId = em.value(QStringLiteral("dst_id")).toString().trimmed();
        if (srcId.isEmpty() || dstId.isEmpty()) continue;

        CausalEdge edge;
        edge.srcId = srcId;
        edge.dstId = dstId;
        edge.srcIdx = idToIdx.value(srcId, -1);
        edge.dstIdx = idToIdx.value(dstId, -1);
        edge.causalEffect = float(em.value(QStringLiteral("causal_effect"), 0.0).toDouble());
        edge.controlEffect = float(em.value(QStringLiteral("control_effect"), 0.0).toDouble());
        edge.clearsControl = em.value(QStringLiteral("clears_control"), false).toBool();
        if (edge.clearsControl) ++verifiedCount;
        m_causalEdges.push_back(std::move(edge));
    }

    if (!m_causalNodes.empty()) {
        QStringList parts;
        const QString rawTarget = chainResult.value(QStringLiteral("target_token_text")).toString().trimmed();
        if (!rawTarget.isEmpty()) {
            parts << QStringLiteral("\"%1\"").arg(cleanTokChip(rawTarget).left(18));
        }
        parts << QStringLiteral("%1 nodes").arg(positionedCount > 0 ? positionedCount : static_cast<int>(m_causalNodes.size()));
        if (verifiedCount > 0) {
            parts << QStringLiteral("%1 verified").arg(verifiedCount);
        }
        m_causalOverlaySummary = parts.join(QStringLiteral(" · "));
    }

    emit causalOverlayChanged();
    update();
}

void AutobraneFlightItem::clearThoughtChainOverlay() {
    if (m_causalNodes.empty() && m_causalEdges.empty() && m_causalOverlaySummary.isEmpty()) return;
    m_causalNodes.clear();
    m_causalEdges.clear();
    m_causalOverlaySummary.clear();
    emit causalOverlayChanged();
    update();
}

void AutobraneFlightItem::jumpToModelLayer(int modelLayer) {
    if (!m_pack || m_pack->numTaps <= 1) {
        setDepthT(0.0);
        return;
    }
    const auto &blocks = m_pack->tapBlocks;
    const int nT = m_pack->numTaps;
    bool monotonic = (static_cast<int>(blocks.size()) == nT && blocks.back() > blocks.front());
    for (int i = 0; monotonic && i + 1 < nT; ++i) {
        if (blocks[static_cast<std::size_t>(i + 1)] < blocks[static_cast<std::size_t>(i)]) {
            monotonic = false;
        }
    }

    double targetDepth = 0.0;
    if (monotonic) {
        if (modelLayer <= blocks.front()) {
            targetDepth = 0.0;
        } else if (modelLayer >= blocks.back()) {
            targetDepth = double(nT - 1);
        } else {
            targetDepth = double(nT - 1);
            for (int i = 0; i + 1 < nT; ++i) {
                const int b0 = blocks[static_cast<std::size_t>(i)];
                const int b1 = blocks[static_cast<std::size_t>(i + 1)];
                if (modelLayer >= b0 && modelLayer <= b1) {
                    const double frac = (b1 > b0)
                                            ? double(modelLayer - b0) / double(b1 - b0)
                                            : 0.0;
                    targetDepth = double(i) + frac;
                    break;
                }
            }
        }
    } else if (!blocks.empty()) {
        int bestIdx = 0;
        int bestDiff = std::abs(blocks[0] - modelLayer);
        for (int i = 1; i < static_cast<int>(blocks.size()); ++i) {
            const int d = std::abs(blocks[static_cast<std::size_t>(i)] - modelLayer);
            if (d < bestDiff) {
                bestDiff = d;
                bestIdx = i;
            }
        }
        targetDepth = double(bestIdx);
    } else {
        targetDepth = std::clamp(double(modelLayer), 0.0, double(nT - 1));
    }
    setDepthT(targetDepth);
}

void AutobraneFlightItem::rebuildAllEma() {
    if (!m_pack || m_steps.empty()) return;
    const int T = m_pack->numTaps;
    const int K = m_pack->kDim;
    const float beta = float(m_emaBeta);
    for (std::size_t t = 0; t < m_steps.size(); ++t) {
        if (static_cast<int>(m_steps[t].rawZ.size()) != T) continue;
        for (int d = 0; d < T; ++d) {
            const std::size_t di = static_cast<std::size_t>(d);
            if (static_cast<int>(m_steps[t].rawZ[di].size()) != K) continue;
            if (t == 0 || beta < 0.01f || static_cast<int>(m_steps[t - 1].emaZ[di].size()) != K) {
                m_steps[t].emaZ[di] = m_steps[t].rawZ[di];
            } else {
                const auto &prev = m_steps[t - 1].emaZ[di];
                auto &dst = m_steps[t].emaZ[di];
                dst.resize(static_cast<std::size_t>(K));
                float eSq = 0.f;
                for (int k = 0; k < K; ++k) {
                    const std::size_t ki = static_cast<std::size_t>(k);
                    const float v = beta * prev[ki] + (1.f - beta) * m_steps[t].rawZ[di][ki];
                    dst[ki] = v;
                    eSq += v * v;
                }
                const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
                for (int k = 0; k < K; ++k) dst[static_cast<std::size_t>(k)] *= invE;
            }
            computeAttractorFromZ(m_steps[t].emaZ[di].data(), K, m_steps[t].pos3[di].data());
        }
    }
}

void AutobraneFlightItem::rebuildTokenList() {
    QVariantList list;
    const int n = static_cast<int>(m_steps.size());
    const int start = hasLoomChain() ? 0 : std::max(0, n - 120);
    list.reserve(n - start);
    for (int i = start; i < n; ++i) {
        const auto &st = m_steps[static_cast<std::size_t>(i)];
        QVariantMap m;
        m["idx"] = i;
        m["tok"] = cleanTokChip(st.tokText);
        m["thinking"] = st.inThinking;
        m["prefill"] = st.isPrefill;
        m["segIdx"] = st.segmentIdx;
        m["segNodeId"] = st.segmentNodeId;
        m["segOp"] = st.segmentOp;
        m["segLabel"] = st.segmentLabel;
        m["segStart"] = st.isSegmentStart;
        list.push_back(m);
    }
    m_flightTokens = list;
    m_lastTokenListTimer.restart();
    emit flightTokensChanged();
}

void AutobraneFlightItem::refreshSearchResults() {
    m_searchResults.clear();
    const QString q = m_searchQuery.trimmed().toLower();
    if (!m_pack || q.size() < 2) {
        if (m_pinnedConceptId >= 0) {
            m_pinnedConceptId = -1;
            emit viewChanged();
        }
        emit searchChanged();
        update();
        return;
    }

    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    std::vector<int> prefixHits;
    std::vector<int> nameHits;
    std::vector<int> domainHits;
    prefixHits.reserve(16);
    nameHits.reserve(16);
    domainHits.reserve(16);

    for (int i = 0; i < C; ++i) {
        const QString nm = pk.concepts[i].name.toLower();
        const QString fn = pk.concepts[i].fullName.toLower();
        if (nm.startsWith(q) || fn.startsWith(q)) {
            if (prefixHits.size() < 16) prefixHits.push_back(i);
        } else if (nm.contains(q) || fn.contains(q)) {
            if (nameHits.size() < 16) nameHits.push_back(i);
        } else if (domainHits.size() < 16 && pk.concepts[i].domain.toLower().contains(q)) {
            domainHits.push_back(i);
        }
        if (prefixHits.size() >= 16) break;
    }

    std::vector<int> merged;
    merged.reserve(16);
    auto appendFrom = [&](const std::vector<int> &src) {
        for (int id : src) {
            if (merged.size() >= 16) break;
            merged.push_back(id);
        }
    };
    appendFrom(prefixHits);
    appendFrom(nameHits);
    appendFrom(domainHits);

    const bool hasLive = !m_steps.empty();
    for (int id : merged) {
        const auto &c = pk.concepts[id];
        QString colHex = "#38bdf8";
        if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
            colHex = pk.domains[static_cast<std::size_t>(c.domainIdx)].color.name();
        }
        QVariantMap item;
        item["id"] = id;
        item["name"] = c.name;
        item["fullName"] = c.fullName;
        item["domain"] = shortDomainName(c.domain);
        item["color"] = colHex;
        item["cos"] = hasLive ? double(m_rawSims[static_cast<std::size_t>(id)]) : 0.0;
        m_searchResults.push_back(item);
    }

    const int nextPin = merged.empty() ? -1 : merged[0];
    if (m_pinnedConceptId != nextPin) {
        m_pinnedConceptId = nextPin;
        emit viewChanged();
    }
    emit searchChanged();
    update();
}

void AutobraneFlightItem::resetMembraneSmoothing() {
    m_smoothValid = false;
    m_membraneMorphing = false;
    m_lastLiveRenderedSeq = -1;
    m_liveBurstCount = 1;
    m_liveWindowActive = false;
    m_targetGhosts.clear();
}

void AutobraneFlightItem::snapMembraneToTarget() {
    if (m_targetCoarseAct.size() == kCoarseGrid) {
        m_coarseAct = m_targetCoarseAct;
        upsampleBicubic(m_coarseAct, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat);
    }
    m_activeGhosts = m_targetGhosts;
    m_curBeaconU3 = m_targetBeaconU3;
    m_smoothValid = (m_coarseAct.size() == kCoarseGrid);
    m_membraneMorphing = false;
    m_fbDirty = true;
}

bool AutobraneFlightItem::stepMembraneSmoothing(double dt) {
    if (!m_membraneMorphing || !m_smoothValid) return false;
    if (m_targetCoarseAct.size() != kCoarseGrid) {
        m_membraneMorphing = false;
        return false;
    }
    if (m_coarseAct.size() != kCoarseGrid || m_temporalSmoothing <= 0.001) {
        snapMembraneToTarget();
        return true;
    }

    const double s = std::clamp(m_temporalSmoothing, 0.0, 1.0);
    // Crisp, profile-aware viscous relaxation (no soupy lag!):
    //   Live:     10..46 ms  (~26 ms at default s=0.45 -> ~85% settled in 3 frames / 48 ms)
    //   Playback: 16..90 ms  (~31 ms at default s=0.45, complementary to Catmull-Rom + SAE cross-fade)
    //   Jump:     20..108 ms (~38 ms at default s=0.45 -> quick tactile deformation on token click)
    double tau = 0.016 + 0.074 * s * s;
    if (m_smoothProfile == SmoothProfile::Live) {
        tau = 0.010 + 0.036 * s;
    } else if (m_smoothProfile == SmoothProfile::Jump) {
        tau = 0.020 + 0.088 * s * s;
    }
    const float alpha = float(1.0 - std::exp(-std::max(0.001, dt) / tau));

    float maxDiff = 0.f;
    for (int g = 0; g < kCoarseGrid; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const float d = m_targetCoarseAct[gi] - m_coarseAct[gi];
        maxDiff = std::max(maxDiff, std::abs(d));
        m_coarseAct[gi] += d * alpha;
    }

    const std::size_t nG = std::min(m_activeGhosts.size(), m_targetGhosts.size());
    for (std::size_t i = 0; i < nG; ++i) {
        auto &curG = m_activeGhosts[i];
        const auto &tgtG = m_targetGhosts[i];
        if (curG.coarse.size() == kCoarseGrid && tgtG.coarse.size() == kCoarseGrid) {
            for (int g = 0; g < kCoarseGrid; ++g) {
                const std::size_t gi = static_cast<std::size_t>(g);
                const float d = tgtG.coarse[gi] - curG.coarse[gi];
                maxDiff = std::max(maxDiff, std::abs(d));
                curG.coarse[gi] += d * alpha;
            }
        }
    }

    float bx = 0.f, by = 0.f, bz = 0.f;
    for (int a = 0; a < 3; ++a) {
        const float d = m_targetBeaconU3[a] - m_curBeaconU3[a];
        maxDiff = std::max(maxDiff, std::abs(d));
        const float nv = m_curBeaconU3[a] + d * alpha;
        if (a == 0) bx = nv; else if (a == 1) by = nv; else bz = nv;
    }
    const float bLen = std::sqrt(bx * bx + by * by + bz * bz);
    if (bLen > 1e-6f) {
        const float invB = 1.f / bLen;
        m_curBeaconU3 = {bx * invB, by * invB, bz * invB};
    } else {
        m_curBeaconU3 = m_targetBeaconU3;
    }

    if (maxDiff < 8e-4f) {
        snapMembraneToTarget();
    } else {
        upsampleBicubic(m_coarseAct, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat);
        m_fbDirty = true;
    }
    return true;
}

void AutobraneFlightItem::syncFrame(bool forceUi, bool snapImmediate) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int nL = pk.numTaps;
    const double maxD = double(std::max(0, nL - 1));
    const double clampedD = std::clamp(m_depthT, 0.0, maxD);
    const int dRnd = std::clamp(int(std::round(clampedD)), 0, std::max(0, nL - 1));
    const QString curLayerLbl = (dRnd < pk.tapLabels.size()) ? pk.tapLabels[dRnd] : QString("D%1").arg(dRnd);
    const float rawGap = float(m_stackGap);
    const float effGap = (m_fullStack && nL > 8) ? (rawGap * (8.f / float(nL))) : rawGap;

    ensureKernel(float(m_fmriSharpness));
    if (m_canopyDirty) rebuildCanopyGrid();
    if (m_fidelityDirty) rebuildFidelityGrid();
    if (m_matingDirty) rebuildMatingGrid();

    // Preserve previous display ghosts keyed by layerIdx so each cortical sheet morphs smoothly
    std::vector<GhostLayer> prevGhosts = std::move(m_activeGhosts);
    m_activeGhosts.clear();
    m_targetGhosts.clear();

    // Helper: choose which layers to show in Full Stack (all layers for <=12, or nearest +/-4 + strided overview up to 12)
    auto shouldDrawFullLayer = [&](int li) -> bool {
        const float diff = std::abs(float(li) - float(clampedD));
        if (diff < 0.22f) return false;
        if (nL <= 12) return true;
        if (diff <= 4.1f) return true;
        const int stride = std::max(2, nL / 6);
        return (li == 0 || li == nL - 1 || (li % stride) == 0);
    };

    if (m_steps.empty()) {
        // Ambient idle state: showcase the frozen continent topography + full-model cortical stack preview
        m_coarseAct.resize(kCoarseGrid);
        for (int g = 0; g < kCoarseGrid; ++g) {
            m_coarseAct[static_cast<std::size_t>(g)] = m_coarseCan[static_cast<std::size_t>(g)] * 0.46f;
        }
        m_targetCoarseAct = m_coarseAct;
        m_smoothValid = false;
        m_membraneMorphing = false;
        for (int g = 0; g < kNGrid; ++g) {
            m_curZAct[g] = m_curZCan[g] * 0.46f;
        }
        // Live 0 ms terrain sculpt preview even while idle (for setting up global LOCK excitations/ablations!)
        if (m_sculptPreviewActive && !m_sculptPins.empty()) {
            const float invSig2 = 1.f / (2.f * 0.14f * 0.14f);
            for (const auto &pin : m_sculptPins) {
                if (std::abs(pin.strength) < 0.03f) continue;
                const float s = clampf(pin.strength, float(kSculptMinStrength), float(kSculptMaxStrength));
                const float amp = (s > 0.f) ? (0.24f * s) : (0.18f * s);
                for (int j = 0; j < kNLat; ++j) {
                    const float latN = -1.f + (2.f * float(j)) / float(kNLat - 1);
                    const float dLat = latN - pin.lat;
                    const float dLat2 = dLat * dLat;
                    if (dLat2 > 0.25f) continue;
                    const int row = j * kNLon;
                    for (int i = 0; i < kNLon; ++i) {
                        const float lonN = -1.f + (2.f * float(i)) / float(kNLon - 1);
                        float dLon = std::abs(lonN - pin.lon);
                        if (dLon > 1.f) dLon = 2.f - dLon;
                        const float d2 = dLon * dLon + dLat2;
                        if (d2 > 0.25f) continue;
                        const float bump = amp * std::exp(-d2 * invSig2);
                        m_curZAct[static_cast<std::size_t>(row + i)] =
                            clampf(m_curZAct[static_cast<std::size_t>(row + i)] + bump, 0.f, 1.08f);
                    }
                }
            }
        }
        if (nL > 1) {
            std::vector<float> idleCoarse(kCoarseGrid);
            for (int g = 0; g < kCoarseGrid; ++g) idleCoarse[g] = m_coarseCan[g] * 0.52f;
            if (m_fullStack) {
                for (int li = 0; li < nL; ++li) {
                    if (!shouldDrawFullLayer(li)) continue;
                    const float diff = float(li) - float(clampedD);
                    const bool isUp = diff > 0.f;
                    const float fade = std::max(0.24f, 0.62f - std::abs(diff) * 0.055f);
                    GhostLayer gl;
                    gl.layerIdx = li;
                    gl.yOff = diff * effGap;
                    gl.hScale = kGhostHScale;
                    gl.r = isUp ? 56 : 250;
                    gl.g = isUp ? 189 : 122;
                    gl.b = isUp ? 248 : 107;
                    gl.alpha = int(fade * 255.f);
                    gl.label = pk.tapLabels[li];
                    gl.coarse = idleCoarse;
                    m_activeGhosts.push_back(std::move(gl));
                }
            } else if (m_showAdjGhosts) {
                if (clampedD > 0.05) {
                    const double lDn = std::max(0.0, clampedD - 1.0);
                    const float fadeDn = float(std::min(1.0, clampedD)) * 0.46f;
                    GhostLayer gl;
                    gl.layerIdx = std::clamp(int(std::round(lDn)), 0, nL - 1);
                    gl.yOff = -rawGap;
                    gl.hScale = kGhostHScale;
                    gl.r = 250; gl.g = 122; gl.b = 107;
                    gl.alpha = int(fadeDn * 255.f);
                    gl.label = pk.tapLabels[gl.layerIdx];
                    gl.coarse = idleCoarse;
                    m_activeGhosts.push_back(std::move(gl));
                }
                if (clampedD < maxD - 0.05) {
                    const double lUp = std::min(maxD, clampedD + 1.0);
                    const float fadeUp = float(std::min(1.0, maxD - clampedD)) * 0.50f;
                    GhostLayer gl;
                    gl.layerIdx = std::clamp(int(std::round(lUp)), 0, nL - 1);
                    gl.yOff = +rawGap;
                    gl.hScale = kGhostHScale;
                    gl.r = 56; gl.g = 189; gl.b = 248;
                    gl.alpha = int(fadeUp * 255.f);
                    gl.label = pk.tapLabels[gl.layerIdx];
                    gl.coarse = idleCoarse;
                    m_activeGhosts.push_back(std::move(gl));
                }
            }
        }

        m_top10.clear();
        m_topConcepts.clear();
        m_hudTitle = QString("Autobrane Cortical Stack · %1 · %2 (%3/%4) · Hover brane to inspect %5 concepts")
                         .arg(pk.isLiveFit ? "Live Plato's Key" : (m_isPreviewAtlas ? "Preview Atlas" : "Bootstrap"))
                         .arg(curLayerLbl)
                         .arg(dRnd + 1)
                         .arg(nL)
                         .arg(pk.numConcepts);
        m_stepLabel = QString("Idle · %1 (%2/%3)").arg(curLayerLbl).arg(dRnd + 1).arg(nL);
        const bool oobChanged = (m_liveOutOfBrane >= 0.0);
        m_liveOutOfBrane = -1.0;
        m_fbDirty = true;
        if (forceUi || oobChanged) emit frameChanged();
        if (forceUi) emit flightChanged();
        return;
    }

    const int nT = static_cast<int>(m_steps.size());
    const double clampedT = std::clamp(m_playT, 0.0, double(nT - 1));
    const int t0 = std::clamp(int(std::floor(clampedT)), 0, nT - 1);
    const int t1 = std::min(nT - 1, t0 + 1);
    const float ut = float(clampedT - double(t0));

    const int d0 = std::clamp(int(std::floor(clampedD)), 0, std::max(0, nL - 1));
    const int d1 = std::min(std::max(0, nL - 1), d0 + 1);
    const float ud = float(clampedD - double(d0));

    // When live generation exceeds monitor refresh (e.g. 150-200 tok/s -> 2-6 tokens per 16 ms frame),
    // anti-alias integrate across the tokens generated during this single monitor frame so rapid
    // punctuation/function tokens never cause Nyquist aliasing strobing while staying at 0 lag.
    const bool useLiveBurst =
        m_liveFollow && !m_playingFlight && m_liveBurstCount >= 2 &&
        m_temporalSmoothing > 0.001 && !m_sculptPreviewActive &&
        t0 == nT - 1 && t1 == nT - 1;
    const int burstEnd = nT - 1;
    const int burstStart = useLiveBurst ? std::max(0, burstEnd - std::min(m_liveBurstCount, 6) + 1) : burstEnd;

    // 1. Active scrubbed layer L(d) -> coarse 64x32 + bicubic 120x60 solid 3D brane + Top-10
    const int K = pk.kDim;
    std::vector<float> curZ(static_cast<std::size_t>(K), 0.f);
    if (useLiveBurst) {
        sampleLiveBurstZ(burstStart, burstEnd, clampedD, curZ);
    } else {
        sampleZ(clampedT, clampedD, curZ);
    }
    if (m_sculptPreviewActive && !m_sculptPins.empty()) {
        for (const auto &pin : m_sculptPins) {
            if (std::abs(pin.strength) < 0.03f || static_cast<int>(pin.zVec.size()) < K) continue;
            const float s = clampf(pin.strength, float(kSculptMinStrength), float(kSculptMaxStrength));
            if (s > 0.f) {
                const float w = 0.25f * s;
                for (int k = 0; k < K; ++k) {
                    const std::size_t ki = static_cast<std::size_t>(k);
                    curZ[ki] += w * pin.zVec[ki];
                }
            } else {
                float dot = 0.f;
                for (int k = 0; k < K; ++k) {
                    const std::size_t ki = static_cast<std::size_t>(k);
                    dot += curZ[ki] * pin.zVec[ki];
                }
                const float beta = clampf(-s, 0.f, 1.85f);
                const float proj = std::max(0.f, dot) * beta + 0.14f * (-s);
                for (int k = 0; k < K; ++k) {
                    const std::size_t ki = static_cast<std::size_t>(k);
                    curZ[ki] -= proj * pin.zVec[ki];
                }
            }
        }
        float zSq = 0.f;
        for (int k = 0; k < K; ++k) zSq += curZ[static_cast<std::size_t>(k)] * curZ[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < K; ++k) curZ[static_cast<std::size_t>(k)] *= invZ;
    }
    const bool usedLiveSae =
        m_useLiveSae && m_sae && !m_sculptPreviewActive &&
        std::abs(clampedD - double(m_sae->apexTapIdx)) <= 0.55 &&
        (useLiveBurst
             ? evalSaeBurstToCoarse(burstStart, burstEnd, m_sae->apexTapIdx, m_targetCoarseAct)
             : evalSaeSparseToCoarse(t0, t1, ut, m_sae->apexTapIdx, m_targetCoarseAct));
    if (!usedLiveSae) {
        evalZToCoarse(curZ.data(), K, m_targetCoarseAct, true);
    }

    // 2. Adjacent moving Higher (L+1) & Lower (L-1) Ghost Branes — OR Full Exploded Cortical Stack!
    if (nL > 1) {
        std::vector<float> ghostZ(static_cast<std::size_t>(K), 0.f);
        if (m_fullStack) {
            const bool fastLive = (m_generationBusy || m_playingFlight || useLiveBurst) && nL > 4;
            for (int li = 0; li < nL; ++li) {
                if (!shouldDrawFullLayer(li)) continue;
                const float diff = float(li) - float(clampedD);
                if (fastLive && std::abs(diff) > 1.35f) continue;
                GhostLayer gl;
                gl.layerIdx = li;
                gl.yOff = diff * effGap;
                gl.hScale = kGhostHScale;
                const bool isUp = diff > 0.f;
                const float fade = std::max(0.28f, 0.72f - std::abs(diff) * 0.06f);
                gl.r = isUp ? 56 : 250;
                gl.g = isUp ? 189 : 122;
                gl.b = isUp ? 248 : 107;
                gl.alpha = int(fade * 255.f);
                gl.label = pk.tapLabels[li];
                if (useLiveBurst) sampleLiveBurstZ(burstStart, burstEnd, double(li), ghostZ);
                else sampleZ(clampedT, double(li), ghostZ);
                evalZToCoarse(ghostZ.data(), K, gl.coarse, false);
                m_targetGhosts.push_back(std::move(gl));
            }
        } else if (m_showAdjGhosts) {
            if (clampedD > 0.05) {
                const double lDn = std::max(0.0, clampedD - 1.0);
                const float fadeDn = float(std::min(1.0, clampedD)) * 0.62f;
                GhostLayer gl;
                gl.layerIdx = std::clamp(int(std::round(lDn)), 0, nL - 1);
                gl.yOff = -rawGap;
                gl.hScale = kGhostHScale;
                gl.r = 250; gl.g = 122; gl.b = 107;
                gl.alpha = int(fadeDn * 255.f);
                gl.label = pk.tapLabels[gl.layerIdx];
                if (useLiveBurst) sampleLiveBurstZ(burstStart, burstEnd, lDn, ghostZ);
                else sampleZ(clampedT, lDn, ghostZ);
                evalZToCoarse(ghostZ.data(), K, gl.coarse, false);
                m_targetGhosts.push_back(std::move(gl));
            }
            if (clampedD < maxD - 0.05) {
                const double lUp = std::min(maxD, clampedD + 1.0);
                const float fadeUp = float(std::min(1.0, maxD - clampedD)) * 0.66f;
                GhostLayer gl;
                gl.layerIdx = std::clamp(int(std::round(lUp)), 0, nL - 1);
                gl.yOff = +rawGap;
                gl.hScale = kGhostHScale;
                gl.r = 56; gl.g = 189; gl.b = 248;
                gl.alpha = int(fadeUp * 255.f);
                gl.label = pk.tapLabels[gl.layerIdx];
                if (useLiveBurst) sampleLiveBurstZ(burstStart, burstEnd, lUp, ghostZ);
                else sampleZ(clampedT, lUp, ghostZ);
                evalZToCoarse(ghostZ.data(), K, gl.coarse, false);
                m_targetGhosts.push_back(std::move(gl));
            }
        }
    }

    // Interpolate live Out-of-Brane Energy Ratio across (t0..t1, d0..d1)
    double nextOob = -1.0;
    const auto &s0 = m_steps[static_cast<std::size_t>(t0)];
    const auto &s1 = m_steps[static_cast<std::size_t>(t1)];
    if (d1 < static_cast<int>(s0.outOfBrane.size()) && d1 < static_cast<int>(s1.outOfBrane.size())) {
        const float o00 = s0.outOfBrane[static_cast<std::size_t>(d0)];
        const float o10 = s1.outOfBrane[static_cast<std::size_t>(d0)];
        const float o01 = s0.outOfBrane[static_cast<std::size_t>(d1)];
        const float o11 = s1.outOfBrane[static_cast<std::size_t>(d1)];
        if (o00 >= 0.f && o10 >= 0.f && o01 >= 0.f && o11 >= 0.f) {
            const float v0 = o00 * (1.f - ut) + o10 * ut;
            const float v1 = o01 * (1.f - ut) + o11 * ut;
            nextOob = double(clampf(v0 * (1.f - ud) + v1 * ud, 0.f, 1.f));
        }
    }
    const bool oobChanged = (std::abs(nextOob - m_liveOutOfBrane) > 1e-4);
    m_liveOutOfBrane = nextOob;

    // Target beacon position (anti-aliased across burst window when streaming > 60 tok/s)
    float bx = 0.f, by = 0.f, bz = 0.f;
    if (useLiveBurst) {
        for (int ti = burstStart; ti <= burstEnd; ++ti) {
            const float w = std::exp(-0.40f * float(burstEnd - ti));
            for (int a = 0; a < 3; ++a) {
                const float v = m_steps[static_cast<std::size_t>(ti)].pos3[d0][a] * (1.f - ud) +
                                m_steps[static_cast<std::size_t>(ti)].pos3[d1][a] * ud;
                if (a == 0) bx += w * v; else if (a == 1) by += w * v; else bz += w * v;
            }
        }
    } else {
        for (int a = 0; a < 3; ++a) {
            const float v0 = m_steps[t0].pos3[d0][a] * (1.f - ut) + m_steps[t1].pos3[d0][a] * ut;
            const float v1 = m_steps[t0].pos3[d1][a] * (1.f - ut) + m_steps[t1].pos3[d1][a] * ut;
            const float v = v0 * (1.f - ud) + v1 * ud;
            if (a == 0) bx = v; else if (a == 1) by = v; else bz = v;
        }
    }
    const float bInv = 1.f / std::max(1e-8f, std::sqrt(bx * bx + by * by + bz * bz));
    m_targetBeaconU3 = {bx * bInv, by * bInv, bz * bInv};

    // Continuous 60 FPS membrane relaxation: snap immediately on first frame / smoothing=0 / pin drag,
    // otherwise smoothly deform m_coarseAct, ghost sheets, and beacon toward target fields.
    const bool shouldSnap = snapImmediate || !m_smoothValid || m_temporalSmoothing <= 0.001 ||
                            m_draggingPinIdx >= 0 ||
                            m_coarseAct.size() != kCoarseGrid ||
                            m_targetCoarseAct.size() != kCoarseGrid;
    if (shouldSnap) {
        snapMembraneToTarget();
    } else {
        m_activeGhosts.reserve(m_targetGhosts.size());
        for (const auto &tg : m_targetGhosts) {
            GhostLayer dg = tg;
            for (const auto &pg : prevGhosts) {
                if (pg.layerIdx == tg.layerIdx && pg.coarse.size() == kCoarseGrid) {
                    dg.coarse = pg.coarse;
                    break;
                }
            }
            m_activeGhosts.push_back(std::move(dg));
        }
        m_membraneMorphing = true;
        stepMembraneSmoothing(0.016);
    }

    // Top-10 Live Neuralese Mind Reader
    QVariantList topList;
    if (!m_top10.empty()) {
        const float denom = std::max(0.25f, m_rawSims[m_top10[0]]);
        for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
            const int id = m_top10[rank];
            const float v = m_rawSims[id];
            const auto &c = pk.concepts[id];
            QString barCol = (rank < 3 ? "#FFFFFF" : (rank < 6 ? "#60B8FF" : "#0866FF"));
            if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
                barCol = pk.domains[static_cast<std::size_t>(c.domainIdx)].color.name();
            }
            QVariantMap m;
            m["id"] = id;
            m["rank"] = rank + 1;
            m["name"] = c.name;
            m["domain"] = shortDomainName(c.domain);
            m["cos"] = double(v);
            m["pct"] = double(clampf(v / denom, 0.04f, 1.0f));
            m["color"] = barCol;
            topList.push_back(m);
        }
    }
    m_topConcepts = topList;

    const QString tokClean = cleanTokChip(m_steps[t0].tokText);
    const QString phaseTag =
        (hasLoomChain() && !m_steps[t0].segmentNodeId.isEmpty())
            ? QString("LOOM %1").arg(m_steps[t0].segmentNodeId)
            : (m_steps[t0].isPrefill ? "PREFILL" : (m_steps[t0].inThinking ? "THINK" : "ANS"));
    m_stepLabel = QString("Tok %1/%2 \"%3\" · %4 · %5")
                      .arg(t0 + 1).arg(nT).arg(tokClean).arg(curLayerLbl).arg(phaseTag);
    if (!m_top10.empty()) {
        if (usedLiveSae && m_sae) {
            m_hudTitle = QString("[%1 SAE k=%2 %3] \"%4\" → %5 (act=%6)")
                             .arg(curLayerLbl)
                             .arg(m_sae->topK)
                             .arg(phaseTag, tokClean, pk.concepts[m_top10[0]].name)
                             .arg(m_rawSims[m_top10[0]], 0, 'f', 2);
        } else {
            m_hudTitle = QString("[%1 %2] \"%3\" → Peak: %4 (cos=%5)")
                             .arg(curLayerLbl, phaseTag, tokClean, pk.concepts[m_top10[0]].name)
                             .arg(m_rawSims[m_top10[0]], 0, 'f', 2);
        }
    }

    m_fbDirty = true;
    m_liveFrameDirty = false;
    m_lastFrameSyncTimer.restart();
    if (forceUi || oobChanged) emit frameChanged();
    if (forceUi) emit flightChanged();
}

void AutobraneFlightItem::setWrapGlobe(bool v) {
    const double tgt = v ? 1.0 : 0.0;
    if (std::abs(m_wrapTarget - tgt) < 0.01) return;
    m_wrapTarget = tgt;
    if (v) {
        m_pitch = 0.25;
        m_zoom = 1.16;
    } else {
        m_yaw = -0.20;
        m_pitch = m_fullStack ? 0.30 : 0.44;
        m_zoom = m_fullStack ? (numTaps() >= 6 ? 0.82 : 0.90) : 0.98;
    }
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void AutobraneFlightItem::toggleWrapGlobe() { setWrapGlobe(!wrapGlobe()); }

void AutobraneFlightItem::setCameraPreset(const QString &preset) {
    if (preset == "side_stack") {
        m_yaw = -0.20;
        m_pitch = 0.28;
        m_zoom = (m_fullStack && numTaps() >= 6) ? 0.82 : 0.94;
    } else if (preset == "panoramic" || preset == "iso") {
        m_yaw = -0.22; m_pitch = 0.72; m_zoom = 1.02;
    } else if (preset == "top") {
        m_yaw = 0.0; m_pitch = 1.48; m_zoom = 1.04;
    } else {
        m_yaw = 0.0; m_pitch = 0.16; m_zoom = 1.10;
    }
    m_fbDirty = true;
    update();
}

void AutobraneFlightItem::setDepthT(double v) {
    const double maxD = double(std::max(0, numTaps() - 1));
    v = std::clamp(v, 0.0, maxD);
    const bool stoppedMotion = m_sweepingLayers || m_playingOrbit;
    if (stoppedMotion) {
        m_sweepingLayers = false;
        m_playingOrbit = false;
    }
    if (std::abs(m_depthT - v) < 1e-4 && !stoppedMotion) return;
    m_depthT = v;
    m_liveBurstCount = 1;
    m_liveWindowActive = false;
    m_smoothProfile = SmoothProfile::Jump;
    syncFrame(true);
    update();
}

void AutobraneFlightItem::stepDepth(double delta) {
    if (numTaps() <= 1) return;
    setDepthT(m_depthT + delta);
}

void AutobraneFlightItem::setEmaBeta(double v) {
    v = std::clamp(v, 0.0, 0.85);
    if (std::abs(m_emaBeta - v) < 1e-4) return;
    m_emaBeta = v;
    rebuildAllEma();
    syncFrame(true);
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setTemporalSmoothing(double v) {
    v = std::clamp(v, 0.0, 1.0);
    if (std::abs(m_temporalSmoothing - v) < 1e-4) return;
    m_temporalSmoothing = v;
    if (m_temporalSmoothing <= 0.001) {
        m_liveBurstCount = 1;
        m_liveWindowActive = false;
        if (m_liveFollow && !m_playingFlight && !m_steps.empty()) {
            m_playT = double(m_steps.size() - 1);
            m_lastLiveRenderedSeq = m_steps.back().seq;
            syncFrame(true, true);
        } else if (m_membraneMorphing) {
            snapMembraneToTarget();
        }
        update();
    }
    emit viewChanged();
}

void AutobraneFlightItem::setFmriSharpness(double v) {
    v = std::clamp(v, 3.0, 24.0);
    if (std::abs(m_fmriSharpness - v) < 1e-4) return;
    m_fmriSharpness = v;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    m_matingDirty = true;
    syncFrame(false, true);
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setFlightSpeed(double v) {
    v = std::clamp(v, 0.2, 3.5);
    if (std::abs(m_flightSpeed - v) < 1e-4) return;
    m_flightSpeed = v;
    emit viewChanged();
}

void AutobraneFlightItem::setWireBoldness(double v) {
    v = std::clamp(v, 0.3, 3.5);
    if (std::abs(m_wireBoldness - v) < 1e-4) return;
    m_wireBoldness = v;
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setShowAdjGhosts(bool v) {
    if (m_showAdjGhosts == v) return;
    m_showAdjGhosts = v;
    syncFrame(false, true);
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setFullStack(bool v) {
    if (m_fullStack == v) return;
    m_fullStack = v;
    if (m_fullStack) {
        // Fan out dramatically like the Cortical Stack reference view so all wireframes are legible
        if (m_stackGap < 0.44) {
            m_stackGap = 0.48;
        }
        if (!wrapGlobe()) {
            if (m_pitch > 0.40 || m_pitch < 0.14) m_pitch = 0.28;
            if (std::abs(m_yaw) < 0.05) m_yaw = -0.20;
            const double idealZoom = (numTaps() >= 6) ? 0.82 : 0.92;
            if (m_zoom > idealZoom + 0.04) m_zoom = idealZoom;
        }
    }
    syncFrame(false, true);
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setStackGap(double v) {
    v = std::clamp(v, 0.08, 0.72);
    if (std::abs(m_stackGap - v) < 1e-4) return;
    m_stackGap = v;
    syncFrame(false, true);
    emit viewChanged();
    update();
}

void AutobraneFlightItem::setShowRibbon(bool v) {
    if (m_showRibbon != v) { m_showRibbon = v; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setShowOrbit(bool v) {
    if (m_showOrbit != v) { m_showOrbit = v; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setShowWire(bool v) {
    if (m_showWire != v) { m_showWire = v; m_fbDirty = true; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setShowDomainLabels(bool v) {
    if (m_showDomainLabels != v) { m_showDomainLabels = v; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setShowPeakLabels(bool v) {
    if (m_showPeakLabels != v) { m_showPeakLabels = v; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setShowControlFlow(bool v) {
    if (m_showControlFlow == v) return;
    m_showControlFlow = v;
    if (m_showControlFlow && m_controlFlowArrows.empty() && !m_controlFlowLayers.empty()) {
        rebuildControlFlowField();
    }
    emit displayChanged();
    update();
}
void AutobraneFlightItem::setControlFlowScale(double v) {
    v = std::clamp(v, 0.0, 2.0);
    if (std::abs(m_controlFlowScale - v) < 1e-4) return;
    m_controlFlowScale = v;
    emit displayChanged();
    update();
}
void AutobraneFlightItem::clearControlBraneFlow() {
    m_controlFlowLayers.clear();
    m_controlFlowArrows.clear();
    m_controlBraneName.clear();
    m_showControlFlow = false;
    m_controlFlowTapIdx = -1;
    emit displayChanged();
    update();
}

bool AutobraneFlightItem::loadControlBraneFlowFile(const QString &path) {
    if (!m_pack || path.trimmed().isEmpty()) return false;
    QFile f(path.trimmed());
    if (!f.open(QIODevice::ReadOnly)) return false;
    QJsonParseError perr{};
    const auto doc = QJsonDocument::fromJson(f.readAll(), &perr);
    if (perr.error != QJsonParseError::NoError || !doc.isObject()) return false;

    const QJsonObject rootObj = doc.object();
    const auto layersArr = rootObj.value(QStringLiteral("layers")).toArray();
    if (layersArr.isEmpty()) return false;

    auto decodeF32 = [](const QJsonObject &obj, const QString &key) -> std::vector<float> {
        const QString b64 = obj.value(key).toString();
        if (b64.isEmpty()) return {};
        const QByteArray raw = QByteArray::fromBase64(b64.toLatin1());
        if (raw.isEmpty() || (raw.size() % int(sizeof(float))) != 0) return {};
        std::vector<float> out(static_cast<std::size_t>(raw.size()) / sizeof(float));
        std::memcpy(out.data(), raw.constData(), static_cast<std::size_t>(raw.size()));
        return out;
    };

    const auto &pk = *m_pack;
    const int K = pk.kDim;
    const int H = pk.hiddenDim;
    const int nTaps = pk.numTaps;
    const bool isPortable = (rootObj.value(QStringLiteral("format")).toString() ==
                             QLatin1String("xenobrane_control_brane_v1"));

    // Parse layer index from tap labels (e.g. "L19" -> 19) for exact tap matching
    std::vector<int> tapModelLayers(static_cast<std::size_t>(nTaps), 0);
    for (int ti = 0; ti < nTaps; ++ti) {
        int parsed = (ti < static_cast<int>(pk.tapBlocks.size())) ? pk.tapBlocks[static_cast<std::size_t>(ti)] : ti;
        if (ti < pk.tapLabels.size()) {
            const QString &lbl = pk.tapLabels[ti];
            const int lpos = lbl.indexOf(QLatin1Char('L'));
            if (lpos >= 0) {
                int num = 0;
                bool any = false;
                for (int j = lpos + 1; j < lbl.size() && lbl[j].isDigit(); ++j) {
                    num = num * 10 + (lbl[j].unicode() - '0');
                    any = true;
                }
                if (any) parsed = num;
            }
        }
        tapModelLayers[static_cast<std::size_t>(ti)] = parsed;
    }

    std::vector<ControlFlowLayerData> parsedLayers;
    for (const QJsonValue &lv : layersArr) {
        const QJsonObject lo = lv.toObject();
        ControlFlowLayerData ld;
        ld.layer = lo.value(isPortable ? QStringLiteral("source_layer") : QStringLiteral("layer")).toInt(-1);
        ld.rank = std::clamp(lo.value(QStringLiteral("rank")).toInt(0), 0, 64);
        ld.nonlinear = lo.value(QStringLiteral("nonlinear")).toBool(false);
        ld.hasGate = lo.value(QStringLiteral("has_gate")).toBool(isPortable);
        ld.gateB = float(lo.value(QStringLiteral("gate_b")).toDouble(0.0));

        if (isPortable) {
            if (lo.value(QStringLiteral("k_dim")).toInt(K) != K) continue;
            ld.M1k = decodeF32(lo, QStringLiteral("M1_b64"));
            ld.M2k = decodeF32(lo, QStringLiteral("M2_b64"));
            ld.dk = decodeF32(lo, QStringLiteral("d_ot_b64"));
            ld.wgk = decodeF32(lo, QStringLiteral("w_g_b64"));
            if (static_cast<int>(ld.dk.size()) != K) ld.dk.assign(static_cast<std::size_t>(K), 0.f);
            if (static_cast<int>(ld.wgk.size()) != K) { ld.wgk.clear(); ld.hasGate = false; }
            parsedLayers.push_back(std::move(ld));
            continue;
        }

        // Model-specific .cbrane.json: project (A, B_T, bias, gate_w) back into 256D Plato's Key space
        int bestTi = 0;
        int bestDist = 1000000;
        for (int ti = 0; ti < nTaps; ++ti) {
            const int d = std::abs(tapModelLayers[static_cast<std::size_t>(ti)] - ld.layer);
            if (d < bestDist) { bestDist = d; bestTi = ti; }
        }
        ensureTapPinv(bestTi);
        if (bestTi >= static_cast<int>(m_tapPinv.size()) ||
            static_cast<int>(m_tapPinv[static_cast<std::size_t>(bestTi)].size()) != K * H ||
            static_cast<int>(pk.wPk.size()) < (bestTi + 1) * H * K) {
            continue;
        }
        const float *W = pk.wPk.data() + static_cast<std::size_t>(bestTi) * static_cast<std::size_t>(H) * K;
        const float *Pinv = m_tapPinv[static_cast<std::size_t>(bestTi)].data();  // [K, H]

        const auto A = decodeF32(lo, QStringLiteral("A_b64"));       // [R, H]
        const auto BT = decodeF32(lo, QStringLiteral("B_T_b64"));    // [R, H]
        const auto bias = decodeF32(lo, QStringLiteral("bias_b64")); // [H]
        const auto cvec = decodeF32(lo, QStringLiteral("c_b64"));    // [R]
        const auto gw = decodeF32(lo, QStringLiteral("gate_w_b64")); // [H]

        const int R = (static_cast<int>(A.size()) == ld.rank * H &&
                       static_cast<int>(BT.size()) == ld.rank * H) ? ld.rank : 0;
        ld.rank = R;
        if (R > 0) {
            ld.M1k.assign(static_cast<std::size_t>(R) * K, 0.f);
            ld.M2k.assign(static_cast<std::size_t>(K) * R, 0.f);
            for (int r = 0; r < R; ++r) {
                const float *ar = A.data() + static_cast<std::size_t>(r) * H;
                const float *br = BT.data() + static_cast<std::size_t>(r) * H;
                for (int k = 0; k < K; ++k) {
                    const float *pkRow = Pinv + static_cast<std::size_t>(k) * H;
                    float s1 = 0.f;
                    float s2 = 0.f;
                    for (int h = 0; h < H; ++h) {
                        s1 += ar[h] * pkRow[h];
                        s2 += br[h] * W[static_cast<std::size_t>(h) * K + k];
                    }
                    ld.M1k[static_cast<std::size_t>(r) * K + k] = s1;
                    ld.M2k[static_cast<std::size_t>(k) * R + r] = s2;
                }
            }
            if (static_cast<int>(cvec.size()) == R) ld.ck = cvec;
        }
        ld.dk.assign(static_cast<std::size_t>(K), 0.f);
        if (static_cast<int>(bias.size()) == H) {
            for (int k = 0; k < K; ++k) {
                float s = 0.f;
                for (int h = 0; h < H; ++h) s += bias[static_cast<std::size_t>(h)] * W[static_cast<std::size_t>(h) * K + k];
                ld.dk[static_cast<std::size_t>(k)] = s;
            }
        }
        if (ld.hasGate && static_cast<int>(gw.size()) == H) {
            ld.wgk.assign(static_cast<std::size_t>(K), 0.f);
            for (int k = 0; k < K; ++k) {
                const float *pkRow = Pinv + static_cast<std::size_t>(k) * H;
                float s = 0.f;
                for (int h = 0; h < H; ++h) s += gw[static_cast<std::size_t>(h)] * pkRow[h];
                ld.wgk[static_cast<std::size_t>(k)] = s;
            }
        } else {
            ld.hasGate = false;
        }
        parsedLayers.push_back(std::move(ld));
    }

    if (parsedLayers.empty()) return false;
    m_controlFlowLayers = std::move(parsedLayers);
    m_controlBraneName = rootObj.value(QStringLiteral("name")).toString(QFileInfo(path).baseName());
    if (rootObj.contains(QStringLiteral("scale"))) {
        m_controlFlowScale = std::clamp(rootObj.value(QStringLiteral("scale")).toDouble(0.45), 0.0, 2.0);
    }
    m_showControlFlow = true;
    m_controlFlowTapIdx = -1;
    rebuildControlFlowField();
    emit displayChanged();
    update();
    return true;
}

void AutobraneFlightItem::rebuildControlFlowField() {
    m_controlFlowArrows.clear();
    if (!m_pack || m_controlFlowLayers.empty()) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int K = pk.kDim;
    if (C <= 0 || K <= 0 || static_cast<int>(pk.uXeno.size()) < C * K) return;

    const int nL = std::max(1, pk.numTaps);
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, nL - 1);
    m_controlFlowTapIdx = dIdx;

    // Select Control-Brane layer closest to active depth tap
    const int li = std::clamp(
        int(std::lround(double(dIdx) * double(m_controlFlowLayers.size() - 1) / double(std::max(1, nL - 1)))),
        0, static_cast<int>(m_controlFlowLayers.size()) - 1);
    const auto &ld = m_controlFlowLayers[static_cast<std::size_t>(li)];

    // Stratified landmark grid (~120 concepts evenly spread across the 2.5D brane)
    const int nLm = std::min<int>(128, static_cast<int>(m_attrLandmarks.size()));
    if (nLm <= 4) return;
    std::vector<int> gridIds;
    gridIds.reserve(static_cast<std::size_t>(nLm));
    const int lmStep = std::max(1, static_cast<int>(m_attrLandmarks.size()) / nLm);
    for (int idx = 0; idx < static_cast<int>(m_attrLandmarks.size()) && static_cast<int>(gridIds.size()) < nLm;
         idx += lmStep) {
        gridIds.push_back(m_attrLandmarks[static_cast<std::size_t>(idx)]);
    }

    std::vector<float> u(static_cast<std::size_t>(std::max(1, ld.rank)), 0.f);
    std::vector<float> dz(static_cast<std::size_t>(K), 0.f);
    float maxMag = 1e-6f;

    for (int cid : gridIds) {
        const float *z = pk.uXeno.data() + static_cast<std::size_t>(cid) * K;
        for (int r = 0; r < ld.rank; ++r) {
            const float *m1r = ld.M1k.data() + static_cast<std::size_t>(r) * K;
            float acc = (r < static_cast<int>(ld.ck.size())) ? ld.ck[static_cast<std::size_t>(r)] : 0.f;
            for (int k = 0; k < K; ++k) acc += m1r[k] * z[k];
            if (ld.nonlinear) acc = acc / (1.f + std::exp(-acc));
            u[static_cast<std::size_t>(r)] = acc;
        }
        float gate = 1.f;
        if (ld.hasGate && static_cast<int>(ld.wgk.size()) == K) {
            float gLogit = ld.gateB;
            for (int k = 0; k < K; ++k) gLogit += ld.wgk[static_cast<std::size_t>(k)] * z[k];
            gate = 1.f / (1.f + std::exp(-std::clamp(gLogit, -12.f, 12.f)));
        }
        float norm2 = 0.f;
        for (int k = 0; k < K; ++k) {
            float v = (k < static_cast<int>(ld.dk.size())) ? ld.dk[static_cast<std::size_t>(k)] : 0.f;
            for (int r = 0; r < ld.rank; ++r) {
                v += ld.M2k[static_cast<std::size_t>(k) * ld.rank + r] * u[static_cast<std::size_t>(r)];
            }
            v *= gate;
            dz[static_cast<std::size_t>(k)] = v;
            norm2 += v * v;
        }
        const float mag = std::sqrt(norm2);
        if (mag < 1e-6f) continue;
        maxMag = std::max(maxMag, mag);

        // Project 256D displacement dz into local tangent flow on the 2.5D concept atlas
        const float lon0 = pk.lon[static_cast<std::size_t>(cid)];
        const float lat0 = pk.lat[static_cast<std::size_t>(cid)];
        float sumDLon = 0.f, sumDLat = 0.f, sumW = 0.f;
        for (int oid : gridIds) {
            if (oid == cid) continue;
            const float *zo = pk.uXeno.data() + static_cast<std::size_t>(oid) * K;
            float gain = 0.f;
            for (int k = 0; k < K; ++k) gain += zo[k] * dz[static_cast<std::size_t>(k)];
            if (gain <= 0.f) continue;
            float dl = pk.lon[static_cast<std::size_t>(oid)] - lon0;
            if (dl > 1.f) dl -= 2.f;
            if (dl < -1.f) dl += 2.f;
            const float da = pk.lat[static_cast<std::size_t>(oid)] - lat0;
            const float dist2 = dl * dl + da * da;
            const float w = gain * gain * std::exp(-dist2 * 1.6f);
            sumDLon += w * dl;
            sumDLat += w * da;
            sumW += w;
        }
        if (sumW < 1e-8f) continue;
        float vx = sumDLon / sumW;
        float vy = sumDLat / sumW;
        const float vlen = std::hypot(vx, vy);
        if (vlen < 1e-5f) continue;
        vx /= vlen;
        vy /= vlen;
        m_controlFlowArrows.push_back(ControlFlowArrow{lon0, lat0, vx, vy, mag, gate});
    }
    for (auto &a : m_controlFlowArrows) {
        a.mag = std::clamp(a.mag / maxMag, 0.15f, 1.0f);
    }
}
void AutobraneFlightItem::setAutoSpin(bool v) {
    if (m_autoSpin != v) { m_autoSpin = v; emit viewChanged(); update(); }
}
void AutobraneFlightItem::setLoopPlayback(bool v) {
    if (m_loopPlayback != v) { m_loopPlayback = v; emit viewChanged(); }
}

void AutobraneFlightItem::setHoveredConceptId(int conceptId) {
    const int C = conceptCount();
    const int next = (conceptId >= 0 && conceptId < C) ? conceptId : -1;
    if (m_sidebarHoverId == next) return;
    m_sidebarHoverId = next;
    emit hoverChanged();
    update();
}

void AutobraneFlightItem::setLiveFollow(bool v) {
    if (m_liveFollow == v) return;
    m_liveFollow = v;
    if (m_liveFollow && !m_steps.empty()) {
        m_playingFlight = false;
        m_playT = double(m_steps.size() - 1);
        m_lastLiveRenderedSeq = m_steps.back().seq;
        m_liveBurstCount = 1;
        m_liveWindowActive = false;
        m_smoothProfile = SmoothProfile::Jump;
        syncFrame(true);
    } else {
        emit flightChanged();
    }
    update();
}

void AutobraneFlightItem::setPlayT(double v) {
    if (m_steps.empty()) return;
    v = std::clamp(v, 0.0, double(m_steps.size() - 1));
    if (std::abs(m_playT - v) < 1e-4) return;
    m_playT = v;
    m_liveFollow = (v >= double(m_steps.size()) - 1.05);
    m_liveBurstCount = 1;
    m_liveWindowActive = false;
    m_smoothProfile = SmoothProfile::Live;  // Tight, responsive tracking while dragging scrubber
    syncFrame(true);
    update();
}

void AutobraneFlightItem::setSearchQuery(const QString &query) {
    if (m_searchQuery == query) return;
    m_searchQuery = query;
    refreshSearchResults();
}

void AutobraneFlightItem::setPinnedConceptId(int conceptId) {
    const int C = conceptCount();
    const int next = (conceptId >= 0 && conceptId < C) ? conceptId : -1;
    if (m_pinnedConceptId == next) return;
    m_pinnedConceptId = next;
    emit viewChanged();
    update();
}

void AutobraneFlightItem::clearSearch() {
    m_searchQuery.clear();
    m_searchResults.clear();
    if (!m_extractedMatches.isEmpty()) {
        m_extractedMatches.clear();
        m_hasLastExtracted = false;
        emit sculptChanged();
    }
    if (m_pinnedConceptId != -1) {
        m_pinnedConceptId = -1;
        emit viewChanged();
    }
    emit searchChanged();
    update();
}

void AutobraneFlightItem::togglePlayFlight() {
    if (m_steps.size() < 2) return;
    m_playingFlight = !m_playingFlight;
    if (m_playingFlight) {
        m_playingOrbit = false;
        m_sweepingLayers = false;
        m_liveFollow = false;
        if (m_playT >= double(m_steps.size()) - 1.05) m_playT = 0.0;
    }
    emit flightChanged();
    update();
}

void AutobraneFlightItem::togglePlayOrbit() {
    if (m_steps.empty() || numTaps() < 2) return;
    m_playingOrbit = !m_playingOrbit;
    if (m_playingOrbit) {
        m_playingFlight = false;
        m_sweepingLayers = false;
        if (m_depthT >= double(numTaps() - 1) - 0.05) m_depthT = 0.0;
    }
    emit flightChanged();
    update();
}

void AutobraneFlightItem::toggleSweepLayers() {
    if (numTaps() < 2) return;
    m_sweepingLayers = !m_sweepingLayers;
    if (m_sweepingLayers) {
        m_playingOrbit = false;
    }
    emit flightChanged();
    update();
}

void AutobraneFlightItem::jumpToToken(int idx) {
    if (m_steps.empty()) return;
    m_playingFlight = false;
    m_playT = std::clamp(double(idx), 0.0, double(m_steps.size() - 1));
    m_liveFollow = (idx >= static_cast<int>(m_steps.size()) - 1);
    if (m_liveFollow) m_lastLiveRenderedSeq = m_steps.back().seq;
    m_liveBurstCount = 1;
    m_liveWindowActive = false;
    m_smoothProfile = SmoothProfile::Jump;
    syncFrame(true);
    update();
}

void AutobraneFlightItem::clearFlight() {
    clearPeakDecodeState();
    m_liveFrameDirty = false;
    m_tokenListDirty = false;
    m_hasPreviewSteps = false;
    probes()->reset();
    m_deferredTaps.clear();
    m_steps.clear();
    m_lastIngestedPos = -1;
    m_playingFlight = false;
    m_playingOrbit = false;
    m_playT = 0.0;
    resetMembraneSmoothing();
    m_flightTokens.clear();
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    const bool hadLoom = !m_loomChainSegments.isEmpty() || !m_loomSessionId.isEmpty();
    m_loomSessionId.clear();
    m_loomNodeId.clear();
    m_loomChainSummary.clear();
    m_loomChainSegments.clear();
    const bool hadCausal = !m_causalNodes.empty() || !m_causalEdges.empty() || !m_causalOverlaySummary.isEmpty();
    m_causalNodes.clear();
    m_causalEdges.clear();
    m_causalOverlaySummary.clear();
    emit flightTokensChanged();
    emit sculptChanged();
    if (hadLoom) emit loomChainChanged();
    if (hadCausal) emit causalOverlayChanged();
    syncFrame(true, true);
    update();
}

void AutobraneFlightItem::tickAnimation() {
    if (!isVisible() || m_suspendRender) return;
    constexpr double dt = 0.016;
    m_animSec += dt;
    bool needUpdate = false;
    bool dirtyFrame = false;

    if (!m_deferredTaps.empty()) {
        flushDeferredTaps(10);
        needUpdate = true;
    }

    const double maxD = double(std::max(0, numTaps() - 1));

    // Coalesce background token ribbon updates (~4.5 Hz during streaming)
    if (m_tokenListDirty && (!m_lastTokenListTimer.isValid() || m_lastTokenListTimer.elapsed() >= 220)) {
        m_tokenListDirty = false;
        rebuildTokenList();
    }

    // Live-follow at full 60 FPS (16 ms monitor cadence, zero chase lag!):
    //   - Tracks latest token N-1 immediately.
    //   - When >=2 tokens arrive within a single 16 ms frame (e.g. 150-200 tok/s), anti-alias
    //     integrates across that frame's token window + applies ultra-fast live micro-smoothing (~26 ms).
    //   - The moment streaming pauses, resolves immediately onto the exact single final token.
    if (m_liveFollow && !m_playingFlight && !m_steps.empty()) {
        const int latestSeq = m_steps.back().seq;
        const int newToks = (m_lastLiveRenderedSeq >= 0) ? std::max(0, latestSeq - m_lastLiveRenderedSeq) : 1;
        if (newToks > 0) {
            m_playT = double(m_steps.size() - 1);
            m_lastLiveRenderedSeq = latestSeq;
            if (newToks >= 2 && m_temporalSmoothing > 0.001) {
                m_liveBurstCount = std::min(newToks, 6);
                m_liveWindowActive = true;
            } else {
                m_liveBurstCount = 1;
                m_liveWindowActive = false;
            }
            m_smoothProfile = SmoothProfile::Live;
            m_liveFrameDirty = false;
            dirtyFrame = true;
        } else if (m_liveWindowActive) {
            m_playT = double(m_steps.size() - 1);
            m_liveBurstCount = 1;
            m_liveWindowActive = false;
            m_smoothProfile = SmoothProfile::Live;
            m_liveFrameDirty = false;
            dirtyFrame = true;
        } else if (m_liveFrameDirty) {
            m_playT = double(m_steps.size() - 1);
            m_liveBurstCount = 1;
            m_smoothProfile = SmoothProfile::Live;
            m_liveFrameDirty = false;
            dirtyFrame = true;
        }
    }

    if (m_playingFlight && m_steps.size() > 1) {
        m_liveBurstCount = 1;
        m_liveWindowActive = false;
        m_smoothProfile = SmoothProfile::Playback;
        m_playT += dt * 2.4 * m_flightSpeed;
        if (m_playT >= double(m_steps.size() - 1)) {
            if (m_loopPlayback) m_playT = 0.0;
            else {
                m_playT = double(m_steps.size() - 1);
                m_playingFlight = false;
            }
        }
        dirtyFrame = true;
    }
    if (m_playingOrbit && !m_steps.empty() && maxD > 0.0) {
        m_liveBurstCount = 1;
        m_liveWindowActive = false;
        m_smoothProfile = SmoothProfile::Playback;
        m_depthT += dt * 1.1 * m_flightSpeed;
        if (m_depthT >= maxD) {
            if (m_loopPlayback) m_depthT = 0.0;
            else {
                m_depthT = maxD;
                m_playingOrbit = false;
            }
        }
        dirtyFrame = true;
    }
    if (m_sweepingLayers && maxD > 0.0) {
        m_liveBurstCount = 1;
        m_liveWindowActive = false;
        m_smoothProfile = SmoothProfile::Playback;
        m_depthT += dt * 1.15 * m_flightSpeed * m_sweepDir;
        if (m_depthT >= maxD) {
            m_depthT = maxD;
            m_sweepDir = -1.0;
        } else if (m_depthT <= 0.0) {
            m_depthT = 0.0;
            m_sweepDir = 1.0;
        }
        dirtyFrame = true;
    }
    if (dirtyFrame) {
        syncFrame(true);
        needUpdate = true;
    } else if (m_membraneMorphing) {
        if (stepMembraneSmoothing(dt)) {
            needUpdate = true;
        }
    }
    if (std::abs(m_wrapAmt - m_wrapTarget) > 0.001) {
        const double s = m_wrapTarget > m_wrapAmt ? 1.0 : -1.0;
        m_wrapAmt = std::clamp(m_wrapAmt + s * dt * 2.6, 0.0, 1.0);
        m_fbDirty = true;
        needUpdate = true;
    }
    if (m_autoSpin && !m_dragging) {
        m_yaw += dt * 0.24;
        m_fbDirty = true;
        needUpdate = true;
    }
    if (!needUpdate && !m_dragging && !m_rightDragging) {
        const bool hasPulse = (m_pinnedConceptId >= 0 || m_sidebarHoverId >= 0 ||
                               !m_sculptPins.empty() ||
                               (m_generationBusy && m_showRibbon && !m_steps.empty()));
        // Keep pulsing rings smooth without burning idle CPU after generation finishes!
        if (hasPulse) {
            const int tickPhase = int(std::round(m_animSec / dt));
            const int stride = m_generationBusy ? 4 : 6;
            if ((tickPhase % stride) == 0) needUpdate = true;
        }
    }
    if (needUpdate) update();
}

void AutobraneFlightItem::mapWorldPos(float lonN, float latN, float h, float yOff, float hScale,
                                      float wAmt, float &wx, float &wy, float &wz) const {
    const float fx = lonN * kSX;
    const float fy = kYBase + yOff + h * hScale;
    const float fz = latN * kSZ;
    if (wAmt < 1e-4f) {
        wx = fx; wy = fy; wz = fz;
        return;
    }
    const float lon = lonN * kPi;
    const float lat = latN * kLatScale;
    const float cl = std::cos(lat);
    const float rad = std::max(0.16f, 0.72f + yOff * 0.42f + h * (hScale * 0.62f));
    const float sx = rad * cl * std::cos(lon);
    const float sy = rad * std::sin(lat);
    const float sz = rad * cl * std::sin(lon);
    if (wAmt > 0.9999f) {
        wx = sx; wy = sy; wz = sz;
        return;
    }
    wx = fx + (sx - fx) * wAmt;
    wy = fy + (sy - fy) * wAmt;
    wz = fz + (sz - fz) * wAmt;
}

void AutobraneFlightItem::rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const {
    const float cy = std::cos(float(m_yaw)), sy = std::sin(float(m_yaw));
    const float cp = std::cos(float(m_pitch)), sp = std::sin(float(m_pitch));
    const float x1 = wx * cy - wz * sy;
    const float z1 = wx * sy + wz * cy;
    rx = x1;
    ry = wy * cp - z1 * sp;
    rz = wy * sp + z1 * cp;
}

bool AutobraneFlightItem::projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                                    float &sx, float &sy, float &zDepth) const {
    if (rz > 4.9f) return false;
    const float persp = 5.4f / (5.4f - rz);
    const float sc = std::min(W, H) * 0.305f * float(m_zoom) * persp;
    const float cyOff = 0.53f + (0.50f - 0.53f) * wAmt;
    sx = W * 0.5f + rx * sc;
    sy = H * cyOff - ry * sc;
    zDepth = rz;  // Larger rz = closer to viewer
    return true;
}

void AutobraneFlightItem::rasterizeTerrain(int W, int H, float wEase) {
    // Blit cached matte architectural backdrop (recomputed only on resize or theme change)
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    const bool light = (m_bgColor.lightnessF() > 0.5);
    if (m_backdrop.size() != nPix) {
        m_backdrop.resize(nPix);
        const float cx = W * 0.5f, cy = H * 0.48f;
        const float invR = 1.f / std::max(1.f, std::min(W, H) * 0.85f);
        const float er = float(m_bgColor.red());
        const float eg = float(m_bgColor.green());
        const float eb = float(m_bgColor.blue());
        const float lift = 4.f;
        const float cr = std::min(255.f, er + lift);
        const float cg = std::min(255.f, eg + lift);
        const float cb = std::min(255.f, eb + lift);
        for (int y = 0; y < H; ++y) {
            std::uint32_t *row = m_backdrop.data() + static_cast<std::size_t>(y) * W;
            const float dy = (y - cy) * invR;
            for (int x = 0; x < W; ++x) {
                const float dx = (x - cx) * invR;
                const float d = std::min(1.f, std::sqrt(dx * dx + dy * dy));
                const int r = int(cr + (er - cr) * d);
                const int g = int(cg + (eg - cg) * d);
                const int b = int(cb + (eb - cb) * d);
                row[x] = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
            }
        }
    }
    const bool interactiveDrag = (m_dragging || m_rightDragging);
    std::memcpy(bits, m_backdrop.data(), nPix * sizeof(std::uint32_t));
    std::fill(m_zbuf.begin(), m_zbuf.end(), -1e9f);
    if (!interactiveDrag) {
        std::fill(m_pickValid.begin(), m_pickValid.end(), std::uint8_t(0));
    }
    if (!m_pack) return;

    struct Vtx {
        float sx, sy, rz;
        float r, g, b, h;
        float lonN, latN;
        bool ok;
    };
    std::vector<Vtx> verts(kNGrid);

    const float dx = 2.f / float(kNLon - 1);
    const float dy = 2.f / float(kNLat - 1);
    const float cyaw = std::cos(float(m_yaw)), syaw = std::sin(float(m_yaw));
    const float cpitch = std::cos(float(m_pitch)), spitch = std::sin(float(m_pitch));
    constexpr float kSphH = kActiveHScale * 0.62f;
    const bool useMatingShade = m_showMatingOverlay && m_pack->hasMatingHonesty &&
                                static_cast<int>(m_curZMating.size()) == kNGrid;
    const bool useFidShade = !useMatingShade && m_showFidelityOverlay && m_pack->hasLayoutFidelity &&
                             static_cast<int>(m_curZFid.size()) == kNGrid;
    const auto braneProf = BranePalette::profileFor(m_modelKey, light);

    for (int j = 0; j < kNLat; ++j) {
        const float latN = -1.f + 2.f * float(j) / float(kNLat - 1);
        const int jm = std::max(0, j - 1), jp = std::min(kNLat - 1, j + 1);
        const float lat = latN * kLatScale;
        const float cl = std::cos(lat), sl = std::sin(lat);

        for (int i = 0; i < kNLon; ++i) {
            const float lonN = -1.f + 2.f * float(i) / float(kNLon - 1);
            const int im = std::max(0, i - 1), ip = std::min(kNLon - 1, i + 1);
            const int g = j * kNLon + i;
            const float zb = m_curZAct[g];
            const float dLon = (m_curZAct[j * kNLon + ip] - m_curZAct[j * kNLon + im]) / (float(ip - im) * dx);
            const float dLat = (m_curZAct[jp * kNLon + i] - m_curZAct[jm * kNLon + i]) / (float(jp - jm) * dy);

            float wx, wy, wz;
            mapWorldPos(lonN, latN, zb, 0.f, kActiveHScale, wEase, wx, wy, wz);

            const float nFx = -(dLon * kActiveHScale / kSX), nFy = 1.f, nFz = -(dLat * kActiveHScale / kSZ);
            const float invNF = 1.f / std::sqrt(nFx * nFx + nFy * nFy + nFz * nFz);
            float nX = nFx * invNF, nY = nFy * invNF, nZ = nFz * invNF;

            if (wEase > 1e-4f) {
                const float lon = lonN * kPi;
                const float co = std::cos(lon), so = std::sin(lon);
                const float eRx = cl * co, eRy = sl, eRz = cl * so;
                const float eLonX = -so, eLonZ = co;
                const float eLatX = -sl * co, eLatY = cl, eLatZ = -sl * so;
                const float rad = 0.72f + zb * kSphH;
                const float kLon = dLon * (kSphH / kPi) / std::max(0.16f, rad * cl);
                const float kLat = dLat * (kSphH / kLatScale) / rad;
                float nSx = eRx - kLon * eLonX - kLat * eLatX;
                float nSy = eRy - kLat * eLatY;
                float nSz = eRz - kLon * eLonZ - kLat * eLatZ;
                const float invNS = 1.f / std::max(1e-6f, std::sqrt(nSx * nSx + nSy * nSy + nSz * nSz));
                nSx *= invNS; nSy *= invNS; nSz *= invNS;
                nX = nX + (nSx - nX) * wEase;
                nY = nY + (nSy - nY) * wEase;
                nZ = nZ + (nSz - nZ) * wEase;
            }

            const float x1 = wx * cyaw - wz * syaw;
            const float z1 = wx * syaw + wz * cyaw;
            const float ry = wy * cpitch - z1 * spitch;
            const float rz = wy * spitch + z1 * cpitch;

            const float nx1 = nX * cyaw - nZ * syaw;
            const float nz1 = nX * syaw + nZ * cyaw;
            const float nry = nY * cpitch - nz1 * spitch;
            const float nrz = nY * spitch + nz1 * cpitch;

            Vtx &v = verts[g];
            v.ok = projectPt(x1, ry, rz, float(W), float(H), wEase, v.sx, v.sy, v.rz);
            v.h = zb;
            v.lonN = lonN;
            v.latN = latN;
            if (useMatingShade) {
                shadeMatingVertex(zb, m_curZMating[static_cast<std::size_t>(g)], nx1, nry, nrz, v.r, v.g, v.b);
            } else if (useFidShade) {
                shadeFidelityVertex(zb, m_curZFid[static_cast<std::size_t>(g)], nx1, nry, nrz, v.r, v.g, v.b);
            } else {
                BranePalette::shadeVertex3D(braneProf, zb, nx1, nry, nrz, light, v.r, v.g, v.b);
            }
        }
    }

    auto drawTri = [&](const Vtx &a, const Vtx &b, const Vtx &c) {
        if (!a.ok || !b.ok || !c.ok) return;
        const float minX = std::min({a.sx, b.sx, c.sx});
        const float maxX = std::max({a.sx, b.sx, c.sx});
        const float minY = std::min({a.sy, b.sy, c.sy});
        const float maxY = std::max({a.sy, b.sy, c.sy});
        const int x0 = std::max(0, int(std::floor(minX)));
        const int x1 = std::min(W - 1, int(std::ceil(maxX)));
        const int y0 = std::max(0, int(std::floor(minY)));
        const int y1 = std::min(H - 1, int(std::ceil(maxY)));
        if (x0 > x1 || y0 > y1) return;

        const float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
        if (std::abs(area) < 1e-4f) return;
        const float invArea = 1.f / area;

        const float dw0dx = (b.sy - c.sy) * invArea;
        const float dw0dy = (c.sx - b.sx) * invArea;
        const float dw1dx = (c.sy - a.sy) * invArea;
        const float dw1dy = (a.sx - c.sx) * invArea;
        const float dhdx = dw0dx * (a.h - c.h) + dw1dx * (b.h - c.h);
        const float dhdy = dw0dy * (a.h - c.h) + dw1dy * (b.h - c.h);
        const float gradH = std::hypot(dhdx, dhdy);

        const float px0 = float(x0) + 0.5f;
        const float py0 = float(y0) + 0.5f;
        float w0Row = ((b.sx - px0) * (c.sy - py0) - (b.sy - py0) * (c.sx - px0)) * invArea;
        float w1Row = ((c.sx - px0) * (a.sy - py0) - (c.sy - py0) * (a.sx - px0)) * invArea;

        for (int y = y0; y <= y1; ++y) {
            const std::size_t rowOff = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
            std::uint32_t *row = bits + rowOff;
            float *zrow = m_zbuf.data() + rowOff;
            float *plonRow = m_pickLon.data() + rowOff;
            float *platRow = m_pickLat.data() + rowOff;
            std::uint8_t *pvalRow = m_pickValid.data() + rowOff;
            float w0 = w0Row;
            float w1 = w1Row;
            for (int x = x0; x <= x1; ++x, w0 += dw0dx, w1 += dw1dx) {
                if (w0 < -1e-4f || w1 < -1e-4f) continue;
                const float w2 = 1.f - w0 - w1;
                if (w2 < -1e-4f) continue;

                const float z = w0 * a.rz + w1 * b.rz + w2 * c.rz;
                if (z <= zrow[x]) continue;
                zrow[x] = z;
                if (!interactiveDrag) {
                    plonRow[x] = w0 * a.lonN + w1 * b.lonN + w2 * c.lonN;
                    platRow[x] = w0 * a.latN + w1 * b.latN + w2 * c.latN;
                    pvalRow[x] = 1;
                }

                const float ph = w0 * a.h + w1 * b.h + w2 * c.h;
                float fr = w0 * a.r + w1 * b.r + w2 * c.r;
                float fg = w0 * a.g + w1 * b.g + w2 * c.g;
                float fb = w0 * a.b + w1 * b.b + w2 * c.b;
                BranePalette::applyFineContour3D(braneProf, ph, gradH, fr, fg, fb);
                const int cr = int(clampf(fr, 0.f, 1.f) * 255.f);
                const int cg = int(clampf(fg, 0.f, 1.f) * 255.f);
                const int cb = int(clampf(fb, 0.f, 1.f) * 255.f);
                row[x] = 0xFF000000u | (std::uint32_t(cr) << 16) | (std::uint32_t(cg) << 8) | std::uint32_t(cb);
            }
            w0Row += dw0dy;
            w1Row += dw1dy;
        }
    };

    const int step = (interactiveDrag && nPix > 320000) ? 2 : 1;
    for (int j = 0; j < kNLat - 1; j += step) {
        const int j1 = std::min(kNLat - 1, j + step);
        for (int i = 0; i < kNLon - 1; i += step) {
            const int i1 = std::min(kNLon - 1, i + step);
            const int a = j * kNLon + i;
            const int b = j * kNLon + i1;
            const int c = j1 * kNLon + i;
            const int d = j1 * kNLon + i1;
            drawTri(verts[a], verts[c], verts[b]);
            drawTri(verts[b], verts[c], verts[d]);
        }
    }
}

void AutobraneFlightItem::rasterizeWireMesh(const std::vector<float> &coarseGrid, float yOff,
                                            float hScale, int cr, int cg, int cb, int baseAlpha,
                                            float widthScale, bool xRayWhenOccluded, float zBias,
                                            int W, int H, float wEase) {
    if (!m_pack || static_cast<int>(coarseGrid.size()) < kCoarseGrid || baseAlpha <= 2) return;
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const float boldFactor = float(std::clamp(0.45 + 0.45 * m_wireBoldness * double(widthScale), 0.25, 2.2));
    const bool dense = detailedMesh();
    const float crowding = std::min(1.f, 8.f / float(std::max<std::size_t>(1, m_activeGhosts.size())));
    const float opacity = dense ? 1.f : .56f * crowding;
    const int alpha = std::clamp(int(float(baseAlpha) * boldFactor * opacity), dense ? 14 : 6, 225);
    const bool thick = (m_wireBoldness * double(widthScale)) >= 1.85;
    const int xRayAlpha = xRayWhenOccluded
                              ? std::clamp(int(float(alpha) * (0.12f + 0.28f * wEase)), 0, 110)
                              : 0;

    struct WVtx {
        float sx, sy, zd;
        bool ok;
    };
    std::array<WVtx, kWLon * kWLat> wv{};

    for (int jw = 0; jw < kWLat; ++jw) {
        const int j = int(std::round(double(jw) * (kCoarseLat - 1) / (kWLat - 1)));
        const float latN = -1.f + 2.f * float(j) / float(kCoarseLat - 1);
        for (int iw = 0; iw < kWLon; ++iw) {
            const int i = int(std::round(double(iw) * (kCoarseLon - 1) / (kWLon - 1)));
            const float lonN = -1.f + 2.f * float(i) / float(kCoarseLon - 1);
            const float h = coarseGrid[static_cast<std::size_t>(j * kCoarseLon + i)];
            float wx, wy, wz, rx, ry, rz;
            mapWorldPos(lonN, latN, h, yOff, hScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            WVtx &v = wv[static_cast<std::size_t>(jw * kWLon + iw)];
            v.ok = projectPt(rx, ry, rz, float(W), float(H), wEase, v.sx, v.sy, v.zd);
        }
    }

    auto drawEdge = [&](const WVtx &v0, const WVtx &v1) {
        if (!v0.ok || !v1.ok) return;
        const float dx = v1.sx - v0.sx;
        const float dy = v1.sy - v0.sy;
        const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        if (steps > W + H) return;
        const float inv = 1.f / float(steps);
        for (int s = 0; s <= steps; ++s) {
            const float t = float(s) * inv;
            const int x = int(v0.sx + dx * t + 0.5f);
            const int y = int(v0.sy + dy * t + 0.5f);
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            const float z = v0.zd + (v1.zd - v0.zd) * t + zBias;
            const int idx = y * W + x;
            if (z >= m_zbuf[static_cast<std::size_t>(idx)]) {
                blendPixel(&bits[idx], cr, cg, cb, alpha);
                if (thick && x + 1 < W) {
                    blendPixel(&bits[idx + 1], cr, cg, cb, alpha / 2);
                }
            } else if (xRayAlpha > 4 && (wEase < 0.08f || z > -0.05f)) {
                blendPixel(&bits[idx], cr, cg, cb, xRayAlpha);
            }
        }
    };

    for (int jw = 0; jw < kWLat; ++jw) {
        if (!dense && jw % 2 && jw != kWLat - 1) continue;
        const int row = jw * kWLon;
        for (int iw = 0; iw < kWLon - 1; ++iw) {
            drawEdge(wv[static_cast<std::size_t>(row + iw)],
                     wv[static_cast<std::size_t>(row + iw + 1)]);
        }
    }
    for (int iw = 0; iw < kWLon; ++iw) {
        if (!dense && iw % 2 && iw != kWLon - 1) continue;
        for (int jw = 0; jw < kWLat - 1; ++jw) {
            drawEdge(wv[static_cast<std::size_t>(jw * kWLon + iw)],
                     wv[static_cast<std::size_t>((jw + 1) * kWLon + iw)]);
        }
    }
}

void AutobraneFlightItem::clearPeakDecodeState() {
    ++m_flightGen;
    m_peakDwellTimer.stop();
    if (m_peakReply) {
        QNetworkReply *r = m_peakReply.data();
        m_peakReply = nullptr;
        r->disconnect(this);
        r->abort();
        r->deleteLater();
    }
    m_peakDecodeCache.clear();
    m_activePeakKey.clear();
    m_dwellTargetKey.clear();
    m_inFlightPeakKey.clear();
    m_pendingPeakStep = -1;
    m_pendingPeakPrimaryId = -1;
    m_pendingPeakCluster.clear();
}

void AutobraneFlightItem::ensureTapPinv(int tapIdx) {
    if (!m_pack || tapIdx < 0 || tapIdx >= m_pack->numTaps) return;
    if (static_cast<int>(m_tapPinv.size()) != m_pack->numTaps) {
        m_tapPinv.assign(static_cast<std::size_t>(m_pack->numTaps), {});
    }
    const int H = m_pack->hiddenDim;
    const int K = m_pack->kDim;
    if (H <= 0 || K <= 0) return;
    auto &pinv = m_tapPinv[static_cast<std::size_t>(tapIdx)];
    if (pinv.size() == static_cast<std::size_t>(K) * static_cast<std::size_t>(H)) return;

    const float *wPk = m_pack->wPk.data() + static_cast<std::size_t>(tapIdx) * H * K;
    // Build regularized Gram G = W^T W + lambda I (K x K SPD) in double precision
    std::vector<double> G(static_cast<std::size_t>(K) * K, 0.0);
    for (int i = 0; i < H; ++i) {
        const float *row = wPk + static_cast<std::size_t>(i) * K;
        for (int a = 0; a < K; ++a) {
            const double ra = double(row[a]);
            double *gRow = G.data() + static_cast<std::size_t>(a) * K;
            for (int b = a; b < K; ++b) {
                gRow[b] += ra * double(row[b]);
            }
        }
    }
    for (int a = 0; a < K; ++a) {
        G[static_cast<std::size_t>(a) * K + a] += 1e-3;
        for (int b = 0; b < a; ++b) {
            G[static_cast<std::size_t>(a) * K + b] = G[static_cast<std::size_t>(b) * K + a];
        }
    }

    // Gauss-Jordan inversion with partial pivoting -> invG = G^{-1}
    std::vector<double> invG(static_cast<std::size_t>(K) * K, 0.0);
    for (int a = 0; a < K; ++a) invG[static_cast<std::size_t>(a) * K + a] = 1.0;

    for (int col = 0; col < K; ++col) {
        int piv = col;
        double bestAbs = std::abs(G[static_cast<std::size_t>(col) * K + col]);
        for (int r = col + 1; r < K; ++r) {
            const double a = std::abs(G[static_cast<std::size_t>(r) * K + col]);
            if (a > bestAbs) {
                bestAbs = a;
                piv = r;
            }
        }
        if (piv != col) {
            double *gCol = G.data() + static_cast<std::size_t>(col) * K;
            double *gPiv = G.data() + static_cast<std::size_t>(piv) * K;
            double *iCol = invG.data() + static_cast<std::size_t>(col) * K;
            double *iPiv = invG.data() + static_cast<std::size_t>(piv) * K;
            for (int c = 0; c < K; ++c) {
                std::swap(gCol[c], gPiv[c]);
                std::swap(iCol[c], iPiv[c]);
            }
        }
        const double diag = G[static_cast<std::size_t>(col) * K + col];
        const double invDiag = 1.0 / std::max(1e-12, std::abs(diag)) * (diag >= 0.0 ? 1.0 : -1.0);
        double *gCol = G.data() + static_cast<std::size_t>(col) * K;
        double *iCol = invG.data() + static_cast<std::size_t>(col) * K;
        for (int c = 0; c < K; ++c) {
            gCol[c] *= invDiag;
            iCol[c] *= invDiag;
        }
        for (int r = 0; r < K; ++r) {
            if (r == col) continue;
            double *gRow = G.data() + static_cast<std::size_t>(r) * K;
            const double f = gRow[col];
            if (std::abs(f) < 1e-15) continue;
            double *iRow = invG.data() + static_cast<std::size_t>(r) * K;
            for (int c = 0; c < K; ++c) {
                gRow[c] -= f * gCol[c];
                iRow[c] -= f * iCol[c];
            }
        }
    }

    // P = invG @ W^T  [K x H], row-major [k][i]
    pinv.resize(static_cast<std::size_t>(K) * static_cast<std::size_t>(H));
    for (int k = 0; k < K; ++k) {
        float *dst = pinv.data() + static_cast<std::size_t>(k) * H;
        const double *invRow = invG.data() + static_cast<std::size_t>(k) * K;
        for (int i = 0; i < H; ++i) {
            const float *wRow = wPk + static_cast<std::size_t>(i) * K;
            double s = 0.0;
            for (int j = 0; j < K; ++j) s += invRow[j] * double(wRow[j]);
            dst[i] = float(s);
        }
    }
}

int AutobraneFlightItem::semanticAnchorTap() const {
    if (!m_pack || m_pack->tapBlocks.empty()) return 0;
    // Choose the tap closest to layer 25 (the model's mid-layer semantic apex)
    // so late unembedding layers (L31..L51) and sub-peaks land squarely in inject_block=10's semantic basis.
    int best = 0;
    int bestDist = 9999;
    for (int d = 0; d < static_cast<int>(m_pack->tapBlocks.size()); ++d) {
        const int b = m_pack->tapBlocks[static_cast<std::size_t>(d)];
        const int dist = (b <= 28) ? std::abs(b - 25) : (1000 + std::abs(b - 25));
        if (dist < bestDist) {
            bestDist = dist;
            best = d;
        }
    }
    return best;
}

bool AutobraneFlightItem::isHoverSubPeak(int primaryId, const std::vector<LocalSpikeHit> &cluster,
                                         float localSpikeH) const {
    (void)localSpikeH;
    // Uncalibrated live projection (no fitted Plato's Key pack yet) must decode the authentic live residual
    // directly rather than lifting sub-peaks through random preview projection weights.
    if (!m_pack || m_isPreviewAtlas || m_top10.empty()) return false;
    const int top0 = m_top10[0];
    if (primaryId == top0) return false;
    const int nCheck = std::min(3, static_cast<int>(cluster.size()));
    for (int k = 0; k < nCheck; ++k) {
        if (cluster[static_cast<std::size_t>(k)].conceptId == top0) return false;
    }
    // Only points on the immediate global #1 summit cone (~12 deg) decode the global residual;
    // every other tall mountain across the map (even 74% or 90% tall) is decoded as its own localized sub-peak!
    if (primaryId >= 0 && primaryId < m_pack->numConcepts && top0 >= 0 && top0 < m_pack->numConcepts) {
        const float *u3 = m_pack->cU3.data();
        const float dot = u3[static_cast<std::size_t>(primaryId) * 3 + 0] * u3[static_cast<std::size_t>(top0) * 3 + 0] +
                          u3[static_cast<std::size_t>(primaryId) * 3 + 1] * u3[static_cast<std::size_t>(top0) * 3 + 1] +
                          u3[static_cast<std::size_t>(primaryId) * 3 + 2] * u3[static_cast<std::size_t>(top0) * 3 + 2];
        if (dot >= 0.978f) return false;
    }
    return true;
}

QString AutobraneFlightItem::makePeakDecodeKey(int stepIdx, int dIdx, int primaryId, bool isSubPeak) const {
    const int seq = (stepIdx >= 0 && stepIdx < static_cast<int>(m_steps.size()))
                        ? m_steps[static_cast<std::size_t>(stepIdx)].seq
                        : -1;
    const int emaBucket = int(std::round(m_emaBeta * 20.0));
    return QString("%1:%2:%3:%4:%5")
        .arg(seq)
        .arg(dIdx)
        .arg(isSubPeak ? primaryId : -1)
        .arg(isSubPeak ? 1 : 0)
        .arg(emaBucket);
}

std::vector<float> AutobraneFlightItem::buildPeakResidualVector(
    int stepIdx, int dIdx, bool isSubPeak, const std::vector<LocalSpikeHit> &cluster, bool *outBridged) {
    if (outBridged) *outBridged = false;
    if (!m_pack || m_steps.empty()) return {};
    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    stepIdx = std::clamp(stepIdx, 0, static_cast<int>(m_steps.size()) - 1);
    dIdx = std::clamp(dIdx, 0, std::max(0, pk.numTaps - 1));

    auto computeTapEma = [&](int tapD) -> std::vector<float> {
        const float beta = float(m_emaBeta);
        const int tStart = (beta < 0.01f) ? stepIdx : std::max(0, stepIdx - 24);
        std::vector<float> hEma(static_cast<std::size_t>(H), 0.f);
        bool hasEma = false;
        for (int t = tStart; t <= stepIdx; ++t) {
            const auto &st = m_steps[static_cast<std::size_t>(t)];
            if (tapD >= static_cast<int>(st.rawH16.size()) ||
                static_cast<int>(st.rawH16[static_cast<std::size_t>(tapD)].size()) != H) {
                continue;
            }
            const auto &h16 = st.rawH16[static_cast<std::size_t>(tapD)];
            if (!hasEma || beta < 0.01f) {
                for (int i = 0; i < H; ++i) {
                    hEma[static_cast<std::size_t>(i)] = f16BitsToF32(h16[static_cast<std::size_t>(i)]);
                }
                hasEma = true;
            } else {
                double sq = 0.0;
                for (int i = 0; i < H; ++i) {
                    const float v = beta * hEma[static_cast<std::size_t>(i)] +
                                    (1.f - beta) * f16BitsToF32(h16[static_cast<std::size_t>(i)]);
                    hEma[static_cast<std::size_t>(i)] = v;
                    sq += double(v) * double(v);
                }
                const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
                for (int i = 0; i < H; ++i) hEma[static_cast<std::size_t>(i)] *= inv;
            }
        }
        return hasEma ? hEma : std::vector<float>{};
    };

    const int K = pk.kDim;
    auto liftZToTap = [&](const float *zVec, int targetTap) -> std::vector<float> {
        ensureTapPinv(targetTap);
        if (targetTap >= static_cast<int>(m_tapPinv.size()) ||
            m_tapPinv[static_cast<std::size_t>(targetTap)].size() !=
                static_cast<std::size_t>(K) * static_cast<std::size_t>(H)) {
            return {};
        }
        const float *muX = pk.muX.data() + static_cast<std::size_t>(targetTap) * H;
        const float *muT = pk.muT.data() + static_cast<std::size_t>(targetTap) * K;
        const float *pinv = m_tapPinv[static_cast<std::size_t>(targetTap)].data();
        std::vector<float> zc(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) zc[static_cast<std::size_t>(k)] = zVec[k] - muT[k];
        std::vector<float> hLift(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] = muX[i];
        for (int k = 0; k < K; ++k) {
            const float zk = zc[static_cast<std::size_t>(k)];
            const float *pRow = pinv + static_cast<std::size_t>(k) * H;
            for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] += zk * pRow[i];
        }
        double liftSq = 0.0;
        for (int i = 0; i < H; ++i) {
            liftSq += double(hLift[static_cast<std::size_t>(i)]) * double(hLift[static_cast<std::size_t>(i)]);
        }
        const float invL = 1.f / std::max(1e-8f, float(std::sqrt(liftSq)));
        for (int i = 0; i < H; ++i) hLift[static_cast<std::size_t>(i)] *= invL;
        return hLift;
    };

    std::vector<float> hEma = computeTapEma(dIdx);

    const int dAnchor = semanticAnchorTap();
    const int srcBlock = (dIdx < static_cast<int>(pk.tapBlocks.size()))
                             ? pk.tapBlocks[static_cast<std::size_t>(dIdx)]
                             : dIdx;

    // Primary peak on early/mid semantic layers (L <= 28): exact full H-D native residual!
    if (!isSubPeak || cluster.empty()) {
        if (static_cast<int>(hEma.size()) != H) return {};
        if (srcBlock <= 28 || dIdx == dAnchor) {
            return hEma;
        }
        // Late unembedding layers: bridge through Plato's Key into semantic anchor
        const float *muXSrc = pk.muX.data() + static_cast<std::size_t>(dIdx) * H;
        const float *wPkSrc = pk.wPk.data() + static_cast<std::size_t>(dIdx) * H * K;
        const float *muTSrc = pk.muT.data() + static_cast<std::size_t>(dIdx) * K;
        std::vector<float> zVec(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] = muTSrc[k];
        for (int i = 0; i < H; ++i) {
            const float x = hEma[static_cast<std::size_t>(i)] - muXSrc[i];
            const float *wRow = wPkSrc + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < K; ++k) zSq += zVec[static_cast<std::size_t>(k)] * zVec[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] *= invZ;

        std::vector<float> hBridge = liftZToTap(zVec.data(), dAnchor);
        if (static_cast<int>(hBridge.size()) == H) {
            if (outBridged) *outBridged = true;
            return hBridge;
        }
        return hEma;
    }

    // Secondary sub-peak / arbitrary brane coordinate: lift local cluster's K-D direction via W_PK^+
    std::vector<float> zLoc(static_cast<std::size_t>(K), 0.f);
    float wSum = 0.f;
    const int nUse = std::min(6, static_cast<int>(cluster.size()));
    for (int m = 0; m < nUse; ++m) {
        const int cid = cluster[static_cast<std::size_t>(m)].conceptId;
        if (cid < 0 || cid >= pk.numConcepts) continue;
        const float w = std::max(1e-4f, cluster[static_cast<std::size_t>(m)].score);
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(cid) * K;
        for (int k = 0; k < K; ++k) zLoc[static_cast<std::size_t>(k)] += w * u[k];
        wSum += w;
    }
    if (wSum <= 1e-6f) return hEma;

    float zSq = 0.f;
    for (int k = 0; k < K; ++k) zSq += zLoc[static_cast<std::size_t>(k)] * zLoc[static_cast<std::size_t>(k)];
    const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
    for (int k = 0; k < K; ++k) zLoc[static_cast<std::size_t>(k)] *= invZ;

    const int liftTap = (srcBlock <= 28) ? dIdx : dAnchor;
    std::vector<float> hLift = liftZToTap(zLoc.data(), liftTap);
    if (static_cast<int>(hLift.size()) != H) return hEma;

    std::vector<float> hCtx = (liftTap == dIdx) ? hEma : computeTapEma(liftTap);
    if (static_cast<int>(hCtx.size()) != H) {
        if (outBridged && liftTap != dIdx) *outBridged = true;
        return hLift;
    }

    // Blend lifted sub-peak residual with semantic-basis live context so distinct mountains decode distinct concepts
    std::vector<float> out(static_cast<std::size_t>(H));
    double outSq = 0.0;
    for (int i = 0; i < H; ++i) {
        const float v = 0.85f * hLift[static_cast<std::size_t>(i)] + 0.15f * hCtx[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i)] = v;
        outSq += double(v) * double(v);
    }
    const float invO = 1.f / std::max(1e-8f, float(std::sqrt(outSq)));
    for (int i = 0; i < H; ++i) out[static_cast<std::size_t>(i)] *= invO;
    if (outBridged && liftTap != dIdx) *outBridged = true;
    return out;
}

void AutobraneFlightItem::schedulePeakDecode(int stepIdx, int dIdx, int primaryId, float localSpikeH,
                                             const std::vector<LocalSpikeHit> &cluster, bool immediate) {
    if (!m_pack || !m_selfIeEnabled || m_decodeEndpoint.isEmpty() || m_steps.empty() ||
        m_hasPreviewSteps || localSpikeH < kSelfIeSpikeThreshold || cluster.empty() ||
        m_playingFlight || m_playingOrbit || m_sweepingLayers) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        return;
    }

    const int safeStep = std::clamp(stepIdx, 0, static_cast<int>(m_steps.size()) - 1);
    const int safeDepth = std::clamp(dIdx, 0, std::max(0, m_pack->numTaps - 1));
    const auto &st = m_steps[static_cast<std::size_t>(safeStep)];
    const bool hasRawResidual =
        (safeDepth < static_cast<int>(st.rawH16.size()) &&
         static_cast<int>(st.rawH16[static_cast<std::size_t>(safeDepth)].size()) == m_pack->hiddenDim);
    if (!hasRawResidual) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        return;
    }

    const bool isSub = isHoverSubPeak(primaryId, cluster, localSpikeH);
    const QString key = makePeakDecodeKey(safeStep, safeDepth, primaryId, isSub);
    m_activePeakKey = key;
    m_pendingPeakStep = safeStep;
    m_pendingPeakDepth = safeDepth;
    m_pendingPeakPrimaryId = primaryId;
    m_pendingPeakSub = isSub;
    m_pendingPeakCluster = cluster;

    if (!m_modelLoaded) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        return;
    }

    const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
    const auto it = m_peakDecodeCache.constFind(key);
    if (it != m_peakDecodeCache.constEnd()) {
        if (!it->conceptText.isEmpty() || it->pending) {
            m_peakDwellTimer.stop();
            m_dwellTargetKey.clear();
            return;
        }
        // Cooldown prevents 140 ms dwell-timer blinking on 1px hover jitter after busy/failed responses!
        // Clicking the peak (`immediate == true`) always retries right away.
        if (!immediate && (nowMs - it->attemptMs) < 4000) {
            m_peakDwellTimer.stop();
            m_dwellTargetKey.clear();
            return;
        }
        if (!immediate && m_dwellTargetKey == key && m_peakDwellTimer.isActive()) {
            return;
        }
    }

    // Do not spam HTTP SelfIE probes while the model is actively generating; auto-fires when generation finishes!
    if (m_generationBusy) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        return;
    }

    if (m_inFlightPeakKey == key && m_peakReply) {
        m_peakDwellTimer.stop();
        return;
    }

    if (immediate) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey = key;
        firePeakDecodeNow();
        return;
    }

    // Keep countdown intact when hovering within the same peak key (avoid jitter starvation!)
    if (m_dwellTargetKey != key || !m_peakDwellTimer.isActive()) {
        m_dwellTargetKey = key;
        m_peakDwellTimer.start(140);
    }
}

void AutobraneFlightItem::firePeakDecodeNow() {
    if (!m_pack || !m_selfIeEnabled || !m_modelLoaded || m_hasPreviewSteps ||
        m_decodeEndpoint.isEmpty() || m_steps.empty() ||
        m_pendingPeakStep < 0 || m_pendingPeakStep >= static_cast<int>(m_steps.size()) ||
        m_activePeakKey.isEmpty()) {
        return;
    }

    const QString key = m_activePeakKey;
    const int stepIdx = m_pendingPeakStep;
    const int dIdx = std::clamp(m_pendingPeakDepth, 0, std::max(0, m_pack->numTaps - 1));
    const bool isSub = m_pendingPeakSub;

    if (m_inFlightPeakKey == key && m_peakReply) return;

    const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
    bool isBridged = false;
    const std::vector<float> vec = buildPeakResidualVector(stepIdx, dIdx, isSub, m_pendingPeakCluster, &isBridged);
    if (static_cast<int>(vec.size()) != m_pack->hiddenDim) {
        PeakDecodeEntry miss;
        miss.isSubPeak = isSub;
        miss.failed = true;
        miss.attemptMs = nowMs;
        miss.errorMsg = QStringLiteral("residual unavailable");
        m_peakDecodeCache.insert(key, miss);
        emit hoverChanged();
        update();
        return;
    }

    // Encode [H] FP32 Base64 for Autobrane /v1/autobrane/decode_peak
    QByteArray rawBytes(reinterpret_cast<const char *>(vec.data()),
                        static_cast<int>(vec.size() * sizeof(float)));

    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["residual_b64"] = QString::fromLatin1(rawBytes.toBase64());
    payload["inject_block"] = -1;
    payload["max_tokens"] = 8;
    payload["wait"] = false;
    if (dIdx < static_cast<int>(m_pack->tapBlocks.size())) {
        payload["source_block"] = m_pack->tapBlocks[static_cast<std::size_t>(dIdx)];
    }

    if (m_peakReply) {
        if (!m_inFlightPeakKey.isEmpty()) {
            auto prevIt = m_peakDecodeCache.find(m_inFlightPeakKey);
            if (prevIt != m_peakDecodeCache.end() && prevIt->pending && prevIt->conceptText.isEmpty()) {
                m_peakDecodeCache.erase(prevIt);
            }
            m_inFlightPeakKey.clear();
        }
        QNetworkReply *old = m_peakReply.data();
        m_peakReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    PeakDecodeEntry entry;
    entry.isSubPeak = isSub;
    entry.isBridged = isBridged;
    entry.pending = true;
    entry.attemptMs = nowMs;
    m_peakDecodeCache.insert(key, entry);
    m_inFlightPeakKey = key;

    QNetworkRequest req{QUrl(m_decodeEndpoint)};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(20000);

    const std::uint64_t reqGen = m_flightGen;
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_peakReply = reply;

    connect(reply, &QNetworkReply::finished, this, [this, reply, key, isSub, isBridged, reqGen]() {
        const bool isCurrentReply = (m_peakReply == reply);
        if (isCurrentReply) {
            m_peakReply = nullptr;
            m_inFlightPeakKey.clear();
        }
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        if (reqGen != m_flightGen) {
            emit hoverChanged();
            return;
        }

        PeakDecodeEntry res;
        res.isSubPeak = isSub;
        res.isBridged = isBridged;
        res.pending = false;
        res.attemptMs = QDateTime::currentMSecsSinceEpoch();

        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                res.conceptText = obj.value("text").toString(obj.value("concept").toString()).trimmed();
                res.raw = obj.value("raw").toString(res.conceptText).trimmed();
                res.latencyMs = obj.value("latency_ms")
                                    .toDouble(obj.value("prefill_ms").toDouble(0.0) +
                                              obj.value("decode_ms").toDouble(0.0));
                if (res.conceptText.isEmpty()) {
                    res.failed = true;
                    res.errorMsg = QStringLiteral("empty decode");
                }
            } else if (obj.value("unloaded").toBool(false)) {
                res.unloaded = true;
                res.errorMsg = obj.value("error").toString(QStringLiteral("model not loaded"));
            } else if (obj.value("busy").toBool(false)) {
                res.busy = true;
                res.errorMsg = obj.value("error").toString(QStringLiteral("GPU busy"));
            } else {
                res.failed = true;
                res.errorMsg = obj.value("error").toString(QStringLiteral("decode failed"));
            }
        } else {
            res.failed = true;
            if (!body.isEmpty()) {
                const QJsonObject obj = QJsonDocument::fromJson(body).object();
                const QString srvErr = obj.value("error").toString();
                if (!srvErr.isEmpty()) res.errorMsg = srvErr;
            }
            if (res.errorMsg.isEmpty()) {
                res.errorMsg = (netErr == QNetworkReply::TimeoutError ||
                                netErr == QNetworkReply::OperationCanceledError)
                                   ? QStringLiteral("timed out")
                                   : errStr;
            }
        }

        m_peakDecodeCache.insert(key, res);
        if (key == m_activePeakKey) {
            refreshHoverTextFromPeakCache();
        }
        emit hoverChanged();
        update();
    });

    emit hoverChanged();
    update();
}

void AutobraneFlightItem::refreshHoverTextFromPeakCache() {
    if (!m_pack || !m_hoverSurfaceValid || m_hoverSpikes.empty() || m_steps.empty()) return;
    if (m_activePeakKey.isEmpty()) return;
    const auto it = m_peakDecodeCache.constFind(m_activePeakKey);
    if (it == m_peakDecodeCache.constEnd() || it->conceptText.isEmpty()) return;

    const auto &pk = *m_pack;
    const auto &top = m_hoverSpikes[0];
    const auto &c = pk.concepts[static_cast<std::size_t>(top.conceptId)];
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    const QString layerLbl = (dIdx < pk.tapLabels.size()) ? pk.tapLabels[dIdx] : QString("D%1").arg(dIdx);
    const int spikePct = int(std::round(clampf(std::max(m_hoverH, top.height), 0.f, 1.f) * 100.f));
    m_hoverText = QString("SelfIE: %1  ·  %2  ·  spike %3%  (near: %4)")
                      .arg(it->conceptText, layerLbl)
                      .arg(spikePct)
                      .arg(c.name);
}

// ── Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer ───

QVariantList AutobraneFlightItem::sculptPins() const {
    QVariantList out;
    out.reserve(static_cast<int>(m_sculptPins.size()));
    for (const auto &p : m_sculptPins) {
        QVariantMap m;
        m["id"] = p.id;
        m["label"] = p.label;
        m["origin"] = p.origin.isEmpty() ? QStringLiteral("local") : p.origin;
        m["conceptId"] = p.conceptId;
        m["strength"] = double(p.strength);
        m["locked"] = p.locked;
        m["directionalAblate"] = p.directionalAblate || (p.strength < 0.f);
        m["layerStart"] = p.layerStart;
        m["layerEnd"] = p.layerEnd;
        m["native"] = p.hasNativeVec;
        m["color"] = p.color.name();
        out.push_back(m);
    }
    return out;
}

int AutobraneFlightItem::lockedPinCount() const {
    int n = 0;
    for (const auto &p : m_sculptPins) {
        if (p.locked && std::abs(p.strength) >= 0.05f) ++n;
    }
    return n;
}

void AutobraneFlightItem::setSculptMode(const QString &mode) {
    const QString norm = (mode.trimmed().toLower() == QStringLiteral("impulse"))
                             ? QStringLiteral("impulse")
                             : QStringLiteral("sustained");
    if (m_sculptMode == norm) return;
    m_sculptMode = norm;
    emit sculptChanged();
}

std::vector<float> AutobraneFlightItem::buildContrastiveVecFromZ(const float *z, int kDim) {
    if (!m_pack || !z || kDim <= 0) return {};
    const auto &pk = *m_pack;
    const int dAnchor = semanticAnchorTap();
    ensureTapPinv(dAnchor);
    const int H = pk.hiddenDim;
    const int K = pk.kDim;
    if (kDim < K || dAnchor < 0 || dAnchor >= static_cast<int>(m_tapPinv.size()) ||
        m_tapPinv[static_cast<std::size_t>(dAnchor)].size() !=
            static_cast<std::size_t>(K) * static_cast<std::size_t>(H)) {
        return {};
    }
    const float *muT = pk.muT.data() + static_cast<std::size_t>(dAnchor) * K;
    const float *pinv = m_tapPinv[static_cast<std::size_t>(dAnchor)].data();
    std::vector<float> zc(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) zc[static_cast<std::size_t>(k)] = z[k] - muT[k];

    // Pure zero-centered contrastive direction: delta_h = (z - mu_T) @ W_PK^+
    std::vector<float> out(static_cast<std::size_t>(H), 0.f);
    for (int k = 0; k < K; ++k) {
        const float zk = zc[static_cast<std::size_t>(k)];
        const float *pRow = pinv + static_cast<std::size_t>(k) * H;
        for (int i = 0; i < H; ++i) {
            out[static_cast<std::size_t>(i)] += zk * pRow[i];
        }
    }
    double sq = 0.0;
    for (int i = 0; i < H; ++i) {
        sq += double(out[static_cast<std::size_t>(i)]) * double(out[static_cast<std::size_t>(i)]);
    }
    const double rms = std::sqrt(sq / double(H) + 1e-12);
    if (rms < 1e-7) return {};
    const float invRms = float(1.0 / rms);
    for (float &v : out) v *= invRms;
    return out;
}

QJsonObject AutobraneFlightItem::serializeSculptPinJson(const SculptPin &pin) const {
    QJsonObject obj;
    obj["id"] = pin.id;
    obj["label"] = pin.label;
    obj["concept_id"] = pin.conceptId;
    obj["strength"] = double(std::abs(pin.strength));
    obj["directional_ablate"] = pin.directionalAblate || (pin.strength < 0.f);
    obj["layer_start"] = pin.layerStart;
    obj["layer_end"] = pin.layerEnd;
    obj["origin"] = pin.origin.isEmpty() ? QStringLiteral("local") : pin.origin;
    if (!pin.steerVec.empty()) {
        QByteArray raw(reinterpret_cast<const char *>(pin.steerVec.data()),
                       static_cast<int>(pin.steerVec.size() * sizeof(float)));
        obj["vector_b64"] = QString::fromLatin1(raw.toBase64());
    }
    return obj;
}

void AutobraneFlightItem::extractConceptQuery(const QString &queryText) {
    const QString q = queryText.trimmed();
    if (!m_pack || q.isEmpty()) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) {
        m_sculptStatus = QStringLiteral("Server offline — click + on any search result for instant W_PK^+ sculpt");
        emit sculptChanged();
        return;
    }

    if (m_extractReply) {
        QNetworkReply *old = m_extractReply.data();
        m_extractReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    const auto &pk = *m_pack;
    const int dAnchor = semanticAnchorTap();
    const int anchorBlock = (dAnchor >= 0 && dAnchor < static_cast<int>(pk.tapBlocks.size()))
                                ? pk.tapBlocks[static_cast<std::size_t>(dAnchor)]
                                : 16;

    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["prompts"] = QJsonArray{q};
    payload["layers"] = QJsonArray{anchorBlock};
    payload["pool"] = QStringLiteral("mean");
    payload["readout"] = QStringLiteral("final");

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/extract"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(15000);

    m_sculptStatus = QString("Extracting \"%1\" at L%2…").arg(q.left(28)).arg(anchorBlock);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_extractReply = reply;
    emit sculptChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, q, dAnchor]() {
        if (m_extractReply == reply) m_extractReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (!m_pack || netErr != QNetworkReply::NoError || body.isEmpty()) {
            m_sculptStatus = QString("Extract failed (%1)").arg(
                netErr == QNetworkReply::NoError ? QStringLiteral("empty response") : QStringLiteral("server busy/offline"));
            emit sculptChanged();
            return;
        }

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        const int H = m_pack->hiddenDim;
        std::vector<float> h(static_cast<std::size_t>(H), 0.f);
        double n2 = 0.0;
        if (obj.contains("data_b64")) {
            const QByteArray raw = QByteArray::fromBase64(obj.value("data_b64").toString().toLatin1());
            if (raw.size() < static_cast<int>(sizeof(float)) * H) {
                m_sculptStatus = QStringLiteral("Extract payload dimension mismatch");
                emit sculptChanged();
                return;
            }
            const auto *src32 = reinterpret_cast<const float *>(raw.constData());
            for (int i = 0; i < H; ++i) {
                const float fv = std::isfinite(src32[i]) ? src32[i] : 0.f;
                h[static_cast<std::size_t>(i)] = fv;
                n2 += double(fv) * double(fv);
            }
        } else {
            const QByteArray raw = QByteArray::fromBase64(obj.value("taps_f16_b64").toString().toLatin1());
            if (raw.size() < static_cast<int>(sizeof(std::uint16_t)) * H) {
                m_sculptStatus = QStringLiteral("Extract payload dimension mismatch");
                emit sculptChanged();
                return;
            }
            const auto *src16 = reinterpret_cast<const std::uint16_t *>(raw.constData());
            for (int i = 0; i < H; ++i) {
                const float v = f16BitsToF32(src16[i]);
                const float fv = std::isfinite(v) ? v : 0.f;
                h[static_cast<std::size_t>(i)] = fv;
                n2 += double(fv) * double(fv);
            }
        }
        const float invN = 1.f / std::max(1e-8f, float(std::sqrt(n2)));

        const auto &pk = *m_pack;
        if (dAnchor < 0 || dAnchor >= pk.numTaps) {
            m_sculptStatus = QStringLiteral("Pack changed during extract — retry");
            emit sculptChanged();
            return;
        }
        const float *muX = pk.muX.data() + static_cast<std::size_t>(dAnchor) * H;
        std::vector<float> hCentered(static_cast<std::size_t>(H));
        double cSq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float d = h[static_cast<std::size_t>(i)] * invN - muX[i];
            hCentered[static_cast<std::size_t>(i)] = d;
            cSq += double(d) * double(d);
        }

        // 2. Project into K-D Xenobrane via Plato's Key W_PK[dAnchor]
        const int K = pk.kDim;
        const float *wPk = pk.wPk.data() + static_cast<std::size_t>(dAnchor) * H * K;
        const float *muT = pk.muT.data() + static_cast<std::size_t>(dAnchor) * K;
        std::vector<float> zVec(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] = muT[k];
        for (int i = 0; i < H; ++i) {
            const float x = hCentered[static_cast<std::size_t>(i)];
            const float *wRow = wPk + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < K; ++k) zSq += zVec[static_cast<std::size_t>(k)] * zVec[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < K; ++k) zVec[static_cast<std::size_t>(k)] *= invZ;

        // Normalize contrastive steering direction to exact unit-RMS
        const double rms = std::sqrt(cSq / double(H) + 1e-12);
        const float invRms = float(1.0 / std::max(1e-7, rms));
        for (float &v : hCentered) v *= invRms;

        // 3. Find Top-7 nearest concepts in the atlas + exact 3D brane coordinates
        const int C = pk.numConcepts;
        const int nTop = std::min(7, C);
        int topIdx[7]{};
        float topVal[7];
        for (int r = 0; r < nTop; ++r) topVal[r] = -9.f;
        for (int i = 0; i < C; ++i) {
            const float *u = pk.uXeno.data() + static_cast<std::size_t>(i) * K;
            float dot = 0.f;
            for (int k = 0; k < K; ++k) dot += u[k] * zVec[static_cast<std::size_t>(k)];
            if (dot > topVal[nTop - 1]) {
                int pos = nTop - 1;
                while (pos > 0 && dot > topVal[pos - 1]) {
                    topVal[pos] = topVal[pos - 1];
                    topIdx[pos] = topIdx[pos - 1];
                    --pos;
                }
                topVal[pos] = dot;
                topIdx[pos] = i;
            }
        }

        float u3[3];
        computeAttractorFromZ(zVec.data(), K, u3);
        float lon = 0.f, lat = 0.f;
        unitToLonLat(u3[0], u3[1], u3[2], lon, lat);

        m_hasLastExtracted = true;
        m_lastExtractedLabel = q.left(34);
        m_lastExtractedLon = lon;
        m_lastExtractedLat = lat;
        m_lastExtractedZ = std::move(zVec);
        m_lastExtractedVec = std::move(hCentered);

        m_extractedMatches.clear();
        {
            QVariantMap exact;
            exact["id"] = -1;
            exact["isExtracted"] = true;
            exact["name"] = m_lastExtractedLabel;
            exact["domain"] = QStringLiteral("Exact %1-D").arg(H);
            exact["color"] = QStringLiteral("#38a3ff");
            exact["cos"] = 1.0;
            m_extractedMatches.push_back(exact);
        }
        for (int r = 0; r < nTop; ++r) {
            const int cid = topIdx[r];
            const auto &c = pk.concepts[static_cast<std::size_t>(cid)];
            QString colHex = QStringLiteral("#38bdf8");
            if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
                colHex = pk.domains[static_cast<std::size_t>(c.domainIdx)].color.name();
            }
            QVariantMap m;
            m["id"] = cid;
            m["isExtracted"] = false;
            m["name"] = c.name;
            m["domain"] = shortDomainName(c.domain);
            m["color"] = colHex;
            m["cos"] = double(topVal[r]);
            m_extractedMatches.push_back(m);
        }

        // Automatically drop/highlight a draggable 3D sculpt handle right at this extracted concept!
        addSculptPinFromExtracted(1.0);
        if (nTop > 0) {
            m_sculptStatus = QString("Mapped \"%1\" (near: %2 %3%4) · drag 3D orb ↑/↓")
                                 .arg(m_lastExtractedLabel, pk.concepts[static_cast<std::size_t>(topIdx[0])].name,
                                      topVal[0] >= 0.f ? "+" : "")
                                 .arg(topVal[0], 0, 'f', 2);
        } else {
            m_sculptStatus = QString("Mapped \"%1\" · drag 3D orb ↑/↓").arg(m_lastExtractedLabel);
        }
        emit sculptChanged();
        update();
    });
}

void AutobraneFlightItem::addSculptPinFromExtracted(double initialStrength) {
    if (!m_pack || !m_hasLastExtracted || static_cast<int>(m_lastExtractedVec.size()) != m_pack->hiddenDim) return;
    const float str = float(std::clamp(initialStrength, kSculptMinStrength, kSculptMaxStrength));

    for (auto &p : m_sculptPins) {
        if (p.conceptId == -1 && p.label.compare(m_lastExtractedLabel, Qt::CaseInsensitive) == 0) {
            p.lon = m_lastExtractedLon;
            p.lat = m_lastExtractedLat;
            p.zVec = m_lastExtractedZ;
            p.steerVec = m_lastExtractedVec;
            p.strength = str;
            p.hasNativeVec = true;
            m_sculptPreviewActive = true;
            syncFrame(true);
            if (p.locked) syncSculptLocksToServer();
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }

    SculptPin pin;
    pin.id = QString("q_%1").arg(m_nextSculptId++);
    pin.label = m_lastExtractedLabel;
    pin.conceptId = -1;
    pin.lon = m_lastExtractedLon;
    pin.lat = m_lastExtractedLat;
    pin.color = QColor("#38a3ff");
    pin.strength = str;
    pin.locked = false;
    pin.hasNativeVec = true;
    pin.zVec = m_lastExtractedZ;
    pin.steerVec = m_lastExtractedVec;
    m_sculptPins.push_back(std::move(pin));
    m_sculptPreviewActive = true;
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::addSculptPinFromConcept(int conceptId, double initialStrength) {
    if (!m_pack || conceptId < 0 || conceptId >= m_pack->numConcepts) return;
    const auto &pk = *m_pack;
    const float str = float(std::clamp(initialStrength, kSculptMinStrength, kSculptMaxStrength));

    for (auto &p : m_sculptPins) {
        if (p.conceptId == conceptId) {
            p.strength = str;
            m_sculptPreviewActive = true;
            syncFrame(true);
            if (p.locked) syncSculptLocksToServer();
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }

    const int K = pk.kDim;
    std::vector<float> zVec(static_cast<std::size_t>(K), 0.f);
    const float *u = pk.uXeno.data() + static_cast<std::size_t>(conceptId) * K;
    std::memcpy(zVec.data(), u, static_cast<std::size_t>(K) * sizeof(float));

    std::vector<float> steerVec;
    bool usedExactSaeDec = false;
    if (m_sae && conceptId >= 0 && conceptId < m_sae->M && m_sae->H == pk.hiddenDim &&
        m_sae->wDecBf16.size() == static_cast<std::size_t>(m_sae->M) * static_cast<std::size_t>(m_sae->H)) {
        steerVec.resize(static_cast<std::size_t>(pk.hiddenDim));
        const std::uint16_t *row = m_sae->wDecBf16.data() + static_cast<std::size_t>(conceptId) * pk.hiddenDim;
        double sq = 0.0;
        for (int i = 0; i < pk.hiddenDim; ++i) {
            std::uint32_t u = static_cast<std::uint32_t>(row[i]) << 16;
            float f = 0.f;
            std::memcpy(&f, &u, sizeof(float));
            steerVec[static_cast<std::size_t>(i)] = f;
            sq += double(f) * double(f);
        }
        const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
        for (float &v : steerVec) v *= inv;
        usedExactSaeDec = true;
    } else {
        steerVec = buildContrastiveVecFromZ(zVec.data(), K);
    }
    if (static_cast<int>(steerVec.size()) != pk.hiddenDim) return;

    const auto &c = pk.concepts[static_cast<std::size_t>(conceptId)];
    QColor col("#38a3ff");
    if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
        col = pk.domains[static_cast<std::size_t>(c.domainIdx)].color;
    }

    SculptPin pin;
    pin.id = QString("c_%1").arg(conceptId);
    pin.label = c.name.left(30);
    pin.conceptId = conceptId;
    pin.lon = pk.lon[static_cast<std::size_t>(conceptId)];
    pin.lat = pk.lat[static_cast<std::size_t>(conceptId)];
    pin.color = col;
    pin.strength = str;
    pin.locked = false;
    pin.hasNativeVec = usedExactSaeDec;
    pin.zVec = std::move(zVec);
    pin.steerVec = std::move(steerVec);
    m_sculptPins.push_back(std::move(pin));
    m_sculptPreviewActive = true;
    m_sculptStatus = usedExactSaeDec
                         ? QString("Exact SAE decoder pin on \"%1\" · drag 3D orb ↑/↓ to steer/ablate").arg(c.name.left(28))
                         : QString("Sculpt handle on \"%1\" (W_PK^+) · drag 3D orb ↑/↓").arg(c.name.left(28));
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::setSculptPinStrength(const QString &pinId, double strength, bool commitLock) {
    const float next = float(std::clamp(strength, kSculptMinStrength, kSculptMaxStrength));
    for (auto &p : m_sculptPins) {
        if (p.id == pinId) {
            const bool changed = std::abs(p.strength - next) >= 1e-4f;
            if (changed) {
                p.strength = next;
                m_sculptPreviewActive = true;
                syncFrame(false);
                emit sculptPinStrengthChanged(p.id, double(p.strength));
                update();
            }
            if (commitLock && p.locked) {
                syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
                emit sculptChanged();
            }
            return;
        }
    }
}

void AutobraneFlightItem::toggleSculptPinLock(const QString &pinId) {
    for (auto &p : m_sculptPins) {
        if (p.id == pinId) {
            p.locked = !p.locked;
            if (p.locked && std::abs(p.strength) < 0.08f) {
                p.strength = 1.0f;
                m_sculptPreviewActive = true;
                syncFrame(false);
            }
            syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
            emit sculptPinsChanged();
            emit sculptChanged();
            update();
            return;
        }
    }
}

void AutobraneFlightItem::locateSculptPin(const QString &pinId) {
    for (const auto &p : m_sculptPins) {
        if (p.id == pinId) {
            if (p.conceptId >= 0 && p.conceptId < conceptCount()) {
                setPinnedConceptId(p.conceptId);
            }
            if (wrapGlobe()) {
                m_yaw = -double(p.lon) * kPi;
                m_pitch = std::clamp(double(p.lat) * 0.65, -0.85, 0.85);
            } else {
                m_yaw = std::clamp(-double(p.lon) * 0.45, -0.55, 0.55);
                m_pitch = m_fullStack ? 0.30 : 0.42;
            }
            m_sculptStatus = QStringLiteral("Located \"%1\" (lon %2, lat %3)")
                                 .arg(p.label)
                                 .arg(p.lon, 0, 'f', 2)
                                 .arg(p.lat, 0, 'f', 2);
            m_fbDirty = true;
            emit sculptChanged();
            update();
            return;
        }
    }
}

void AutobraneFlightItem::removeSculptPin(const QString &pinId) {
    bool removedLocked = false;
    for (auto it = m_sculptPins.begin(); it != m_sculptPins.end(); ++it) {
        if (it->id == pinId) {
            removedLocked = it->locked;
            m_sculptPins.erase(it);
            break;
        }
    }
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_sculptPreviewActive = !m_sculptPins.empty();
    if (removedLocked) {
        syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
    }
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::clearSculptPins() {
    const bool hadLocks = (lockedPinCount() > 0);
    m_sculptPins.clear();
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_sculptPreviewActive = false;
    m_sculptStatus.clear();
    if (hadLocks) {
        syncSculptLocksToServer(/*forceClear=*/true);
    }
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::clearGhostFork() {
    if (m_ghostRibbon.empty() && m_branchStepIdx < 0) return;
    m_ghostRibbon.clear();
    m_branchStepIdx = -1;
    m_branchSummary.clear();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::syncSculptLocksToServer(bool forceClear) {
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) return;

    if (m_lockReply) {
        QNetworkReply *old = m_lockReply.data();
        m_lockReply = nullptr;
        old->disconnect(this);
        old->abort();
        old->deleteLater();
    }

    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    QJsonArray pinsArr;
    for (const auto &p : m_sculptPins) {
        if (p.locked && std::abs(p.strength) >= 0.05f) {
            pinsArr.push_back(serializeSculptPinJson(p));
        }
    }
    if (forceClear || pinsArr.isEmpty()) {
        payload["clear"] = true;
    } else {
        payload["locks"] = pinsArr;
    }

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/sculpt_locks"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(10000);

    const int nLocked = pinsArr.size();
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_lockReply = reply;

    connect(reply, &QNetworkReply::finished, this, [this, reply, nLocked]() {
        if (m_lockReply == reply) m_lockReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();
        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                m_sculptStatus = (nLocked == 0)
                                     ? QStringLiteral("All global concept locks cleared")
                                     : QString("LOCKED %1 concept%2 globally (live on GPU)")
                                           .arg(nLocked)
                                           .arg(nLocked == 1 ? "" : "s");
            }
        } else {
            m_sculptStatus = QStringLiteral("Failed to sync global locks to server");
        }
        emit sculptChanged();
    });
}

void AutobraneFlightItem::ingestServerSculptLocks(const QVariantList &locks) {
    // Preserve existing local steerVec/zVec by ID so server syncs never wipe GPU steering directions.
    std::unordered_map<QString, std::vector<float>> prevSteerById;
    std::unordered_map<QString, std::vector<float>> prevZById;
    std::vector<SculptPin> kept;
    for (const auto &p : m_sculptPins) {
        if (!p.id.isEmpty()) {
            if (!p.steerVec.empty()) prevSteerById[p.id] = p.steerVec;
            if (!p.zVec.empty()) prevZById[p.id] = p.zVec;
        }
        if (!p.locked && p.origin == QLatin1String("local")) {
            kept.push_back(p);
        }
    }
    for (const QVariant &v : locks) {
        const QVariantMap lm = v.toMap();
        SculptPin sp;
        sp.id = lm.value(QStringLiteral("id")).toString();
        if (sp.id.isEmpty()) sp.id = QString("srv_%1").arg(m_nextSculptId++);
        sp.label = lm.value(QStringLiteral("label"), sp.id).toString();
        sp.origin = lm.value(QStringLiteral("origin"), QStringLiteral("local")).toString();
        sp.conceptId = lm.value(QStringLiteral("concept_id"), -1).toInt();
        sp.directionalAblate = lm.value(QStringLiteral("directional_ablate"), false).toBool();
        const float mag = float(lm.value(QStringLiteral("strength"), 1.0).toDouble());
        sp.strength = sp.directionalAblate ? -std::abs(mag) : mag;
        sp.layerStart = lm.value(QStringLiteral("layer_start"), 0).toInt();
        sp.layerEnd = lm.value(QStringLiteral("layer_end"), -1).toInt();
        sp.locked = true;
        sp.color = sp.origin.startsWith(QStringLiteral("xenobrane:"))
                       ? QColor(QStringLiteral("#F59E0B"))
                       : m_accent;
        // Restore exact GPU steering vector from server payload or previous in-memory pin.
        const QString vecB64 = lm.value(QStringLiteral("vector_b64")).toString();
        if (!vecB64.isEmpty()) {
            const QByteArray raw = QByteArray::fromBase64(vecB64.toLatin1());
            const std::size_t nF = static_cast<std::size_t>(raw.size()) / sizeof(float);
            if (nF > 0) {
                sp.steerVec.resize(nF);
                std::memcpy(sp.steerVec.data(), raw.constData(), nF * sizeof(float));
            }
        } else if (auto it = prevSteerById.find(sp.id); it != prevSteerById.end()) {
            sp.steerVec = it->second;
        }
        if (auto zit = prevZById.find(sp.id); zit != prevZById.end()) {
            sp.zVec = zit->second;
        }
        if (m_pack) {
            int matchedId = (sp.conceptId >= 0 && sp.conceptId < m_pack->numConcepts) ? sp.conceptId : -1;
            if (matchedId < 0) {
                for (int ci = 0; ci < m_pack->numConcepts; ++ci) {
                    if (m_pack->concepts[static_cast<std::size_t>(ci)].name.compare(sp.label, Qt::CaseInsensitive) == 0) {
                        matchedId = ci;
                        break;
                    }
                }
            }
            const int K = m_pack->kDim;
            if (matchedId >= 0) {
                sp.conceptId = matchedId;
                sp.lon = m_pack->lon[static_cast<std::size_t>(matchedId)];
                sp.lat = m_pack->lat[static_cast<std::size_t>(matchedId)];
                if (sp.zVec.empty()) {
                    const float *u = m_pack->uXeno.data() + static_cast<std::size_t>(matchedId) * K;
                    sp.zVec.assign(u, u + K);
                }
            } else {
                const std::uint32_t h = qHash(sp.label);
                const int fallbackIdx = int(h % std::uint32_t(std::max(1, m_pack->numConcepts)));
                sp.lon = m_pack->lon[static_cast<std::size_t>(fallbackIdx)];
                sp.lat = m_pack->lat[static_cast<std::size_t>(fallbackIdx)];
                if (sp.zVec.empty()) {
                    const float *u = m_pack->uXeno.data() + static_cast<std::size_t>(fallbackIdx) * K;
                    sp.zVec.assign(u, u + K);
                }
            }
            if (sp.steerVec.empty() && static_cast<int>(sp.zVec.size()) >= K) {
                sp.steerVec = buildContrastiveVecFromZ(sp.zVec.data(), K);
            }
        }
        kept.push_back(std::move(sp));
    }
    m_sculptPins = std::move(kept);
    m_sculptPreviewActive = !m_sculptPins.empty();
    syncFrame(true);
    emit sculptPinsChanged();
    emit sculptChanged();
    update();
}

void AutobraneFlightItem::refreshSculptLocksFromServer() {
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) return;
    QString url = base + QStringLiteral("/v1/autobrane/sculpt_locks");
    if (!m_modelKey.isEmpty()) url += QStringLiteral("?model=") + m_modelKey;
    QNetworkRequest req{QUrl(url)};
    req.setTransferTimeout(6000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject() && doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestServerSculptLocks(
                doc.object().value(QStringLiteral("locks")).toArray().toVariantList());
        }
    });
}

void AutobraneFlightItem::runBranchFromCurrentToken() {
    if (!m_pack || m_steps.empty() || m_branchReply) return;
    const QString base = resolvedApiBaseUrl();
    if (base.isEmpty()) {
        m_sculptStatus = QStringLiteral("Cannot branch: server is offline or model unloaded");
        emit sculptChanged();
        return;
    }

    const int nT = static_cast<int>(m_steps.size());
    const int curIdx = std::clamp(int(std::round(m_playT)), 0, nT - 1);
    const int branchPos = m_steps[static_cast<std::size_t>(curIdx)].pos;

    // 1. Snapshot original trajectory into translucent Ghost Fork Ribbon before truncating
    m_ghostRibbon.clear();
    m_ghostRibbon.reserve(static_cast<std::size_t>(nT));
    for (int i = 0; i < nT; ++i) {
        m_ghostRibbon.push_back(m_steps[static_cast<std::size_t>(i)].pos3);
    }
    m_branchStepIdx = curIdx;

    // 2. Truncate flight to [0..curIdx] and prepare for seamless ITAP continuation at pos = branchPos + 1
    clearPeakDecodeState();
    while (static_cast<int>(m_steps.size()) > curIdx + 1) {
        m_steps.pop_back();
    }
    m_lastIngestedPos = branchPos;
    m_playT = double(curIdx);
    m_liveFollow = true;
    m_playingFlight = false;
    m_sculptPreviewActive = false;  // Let real post-branch activations paint the terrain!
    rebuildTokenList();
    syncFrame(true);

    // 3. Serialize ONLY unlocked non-zero pins (locked pins are already active in server base_specs!)
    QJsonArray pinsArr;
    QStringList descParts;
    for (const auto &p : m_sculptPins) {
        if (std::abs(p.strength) < 0.05f || p.steerVec.empty()) continue;
        if (!p.locked) {
            pinsArr.push_back(serializeSculptPinJson(p));
        }
        descParts.push_back(QString("%1%2 %3%4")
                                .arg(p.strength >= 0.f ? "+" : "")
                                .arg(p.strength, 0, 'f', 1)
                                .arg(p.label.left(18))
                                .arg(p.locked ? " [LOCK]" : ""));
    }
    m_branchSummary = descParts.isEmpty() ? QStringLiteral("resample") : descParts.join(", ");

    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["branch_at_pos"] = branchPos;
    payload["mode"] = m_sculptMode;
    payload["max_tokens"] = 512;
    payload["suppress_prefill_taps"] = true;
    payload["pins"] = pinsArr;

    QNetworkRequest req{QUrl(base + QStringLiteral("/v1/autobrane/branch_steer"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(180000);

    m_sculptStatus = QString("Branching from tok %1 (pos %2) · %3…")
                         .arg(curIdx + 1)
                         .arg(branchPos)
                         .arg(m_branchSummary.left(42));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_branchReply = reply;
    emit sculptChanged();
    update();

    connect(reply, &QNetworkReply::finished, this, [this, reply, curIdx]() {
        if (m_branchReply == reply) m_branchReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        reply->deleteLater();

        if (netErr == QNetworkReply::NoError && !body.isEmpty()) {
            const QJsonObject obj = QJsonDocument::fromJson(body).object();
            if (obj.value("ok").toBool(false)) {
                const int genN = obj.value("generated_tokens").toInt(0);
                const double tps = obj.value("decode_tps").toDouble(0.0);
                m_sculptStatus = QString("Forked +%1 tok from tok %2 (%3 tok/s) · %4")
                                     .arg(genN)
                                     .arg(curIdx + 1)
                                     .arg(tps, 0, 'f', 1)
                                     .arg(m_branchSummary.left(34));
            } else {
                m_sculptStatus = QString("Branch error: %1").arg(obj.value("error").toString("unknown"));
            }
        } else {
            m_sculptStatus = QString("Branch request failed (HTTP/network error)");
        }
        emit sculptChanged();
        update();
    });
}

int AutobraneFlightItem::hitTestSculptHandle(const QPointF &pos) const {
    int best = -1;
    double bestDist = 18.0;
    for (int i = 0; i < static_cast<int>(m_sculptPins.size()); ++i) {
        const auto &p = m_sculptPins[static_cast<std::size_t>(i)];
        if (!p.handleVisible) continue;
        const double d = std::hypot(pos.x() - p.handleScr.x(), pos.y() - p.handleScr.y());
        if (d < bestDist) {
            bestDist = d;
            best = i;
        } else if (p.pillRect.adjusted(-3, -2, 3, 2).contains(pos) && best < 0) {
            best = i;
        }
    }
    return best;
}

void AutobraneFlightItem::drawSculptHandles(QPainter *painter, int W, int H, float wEase) {
    if (!m_pack || m_sculptPins.empty()) return;
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor cardBg = light ? QColor(236, 235, 230, 244) : QColor(9, 9, 12, 244);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    QFont pf("monospace", 8, QFont::Bold);
    QFontMetrics pfm(pf);

    for (int i = 0; i < static_cast<int>(m_sculptPins.size()); ++i) {
        auto &pin = m_sculptPins[static_cast<std::size_t>(i)];
        pin.handleVisible = false;

        const float hSurf = sampleGrid(m_curZAct, pin.lon, pin.lat);
        const float hOrb = hSurf + 0.20f + 0.12f * clampf(pin.strength, -1.2f, 2.5f);

        float bwx, bwy, bwz, brx, bry, brz, bsx, bsy, bzd;
        mapWorldPos(pin.lon, pin.lat, hSurf + 0.015f, 0.f, kActiveHScale, wEase, bwx, bwy, bwz);
        rotWorld(bwx, bwy, bwz, brx, bry, brz);
        if (wEase > 0.55f && brz < -0.10f) continue;
        if (!projectPt(brx, bry, brz, float(W), float(H), wEase, bsx, bsy, bzd)) continue;

        float hwx, hwy, hwz, hrx, hry, hrz, hsx, hsy, hzd;
        mapWorldPos(pin.lon, pin.lat, hOrb, 0.f, kActiveHScale, wEase, hwx, hwy, hwz);
        rotWorld(hwx, hwy, hwz, hrx, hry, hrz);
        if (!projectPt(hrx, hry, hrz, float(W), float(H), wEase, hsx, hsy, hzd)) continue;

        const QPointF basePt(bsx, bsy);
        const QPointF orbPt(hsx, hsy);
        const bool isPos = (pin.strength > 0.04f);
        const bool isNeg = (pin.strength < -0.04f);
        const bool isActive = (m_draggingPinIdx == i || m_hoveredPinIdx == i);

        const QColor col = isPos ? (light ? QColor("#B4690E") : QColor("#F59E0B"))
                                 : (isNeg ? (light ? QColor("#0369A1") : QColor("#38BDF8"))
                                          : (light ? QColor("#52514A") : QColor("#A1A1AA")));

        const double baseR = isNeg ? 10.0 : 8.0;
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(col, isActive ? 2.0 : 1.4, isNeg ? Qt::DashLine : Qt::SolidLine));
        painter->drawEllipse(basePt, baseR, baseR * 0.62);

        const double beamW = 1.6 + 1.0 * std::min(2.0, double(std::abs(pin.strength)));
        painter->setPen(QPen(col, beamW, Qt::SolidLine, Qt::FlatCap));
        painter->drawLine(basePt, orbPt);

        const double orbR = isActive ? 8.5 : 7.0;
        if (pin.locked || isActive) {
            const double pulse = orbR + 3.0 + 1.5 * std::sin(m_animSec * 7.0 + i);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(col, 1.3));
            painter->drawRect(QRectF(orbPt.x() - pulse, orbPt.y() - pulse, pulse * 2.0, pulse * 2.0));
        }
        painter->setBrush(cardBg);
        painter->setPen(QPen(col, isActive ? 2.2 : 1.6));
        painter->drawRect(QRectF(orbPt.x() - orbR, orbPt.y() - orbR, orbR * 2.0, orbR * 2.0));

        painter->setFont(pf);
        painter->setPen(col);
        const QString glyph = isPos ? QString::fromUtf8("▲")
                                    : (isNeg ? QString::fromUtf8("▼") : QString::fromUtf8("≡"));
        painter->drawText(QRectF(orbPt.x() - orbR, orbPt.y() - orbR, orbR * 2.0, orbR * 2.0),
                          Qt::AlignCenter, glyph);

        const QString strTxt = QString("%1%2")
                                   .arg(pin.strength >= 0.f ? "+" : "")
                                   .arg(pin.strength, 0, 'f', 1);
        const QString tag = QString("%1 %2%3%4")
                                .arg(isNeg ? QString::fromUtf8("⊘") : (isPos ? QString::fromUtf8("▲") : QStringLiteral("·")))
                                .arg(strTxt)
                                .arg(QStringLiteral(" ") + pin.label.left(20))
                                .arg(pin.locked ? QStringLiteral(" [L]") : QString());
        const double tw = pfm.horizontalAdvance(tag) + 12.0;
        const double th = 18.0;
        double px = orbPt.x() + 13.0;
        if (px + tw > W - 10.0) px = orbPt.x() - tw - 13.0;
        const QRectF pill(std::clamp(px, 8.0, std::max(8.0, double(W) - tw - 8.0)),
                          std::clamp(orbPt.y() - th * 0.5, 48.0, std::max(48.0, double(H) - th - 10.0)),
                          tw, th);
        painter->setBrush(cardBg);
        painter->setPen(QPen(col, (pin.locked || isActive) ? 1.6 : 1.1));
        painter->drawRect(pill);
        painter->setPen(isActive ? inkHi : col);
        painter->drawText(pill, Qt::AlignCenter, tag);

        pin.baseScr = basePt;
        pin.handleScr = orbPt;
        pin.pillRect = pill;
        pin.handleVisible = true;
    }
}

void AutobraneFlightItem::drawCausalOverlay(QPainter *painter, int W, int H, float wEase) const {
    if (!m_pack || m_causalNodes.empty() || static_cast<int>(m_curZAct.size()) != kNGrid) return;

    struct ProjNode {
        bool valid = false;
        bool front = false;
        bool surfValid = false;
        float lon = 0.f;
        float lat = 0.f;
        float hSurf = 0.f;
        float hNode = 0.f;
        float wx = 0.f, wy = 0.f, wz = 0.f;
        float rz = 0.f;
        QPointF surfScr;
        QPointF scr;
    };

    const int nNodes = static_cast<int>(m_causalNodes.size());
    std::vector<ProjNode> proj(static_cast<std::size_t>(nNodes));
    int anyValid = 0;

    for (int i = 0; i < nNodes; ++i) {
        const auto &node = m_causalNodes[static_cast<std::size_t>(i)];
        if (!node.hasBranePos) continue;
        auto &pn = proj[static_cast<std::size_t>(i)];
        pn.lon = node.braneLon;
        pn.lat = node.braneLat;
        pn.hSurf = sampleGrid(m_curZAct, pn.lon, pn.lat);
        pn.hNode = pn.hSurf + 0.06f;

        mapWorldPos(pn.lon, pn.lat, pn.hNode, 0.f, kActiveHScale, wEase, pn.wx, pn.wy, pn.wz);
        float rx = 0.f, ry = 0.f, rz = 0.f, sx = 0.f, sy = 0.f, zd = 0.f;
        rotWorld(pn.wx, pn.wy, pn.wz, rx, ry, rz);
        pn.rz = rz;
        pn.front = (wEase < 0.55f || rz > -0.12f);
        if (projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            pn.valid = true;
            pn.scr = QPointF(sx, sy);
            ++anyValid;
        }

        float swx = 0.f, swy = 0.f, swz = 0.f, srx = 0.f, sry = 0.f, srz = 0.f, ssx = 0.f, ssy = 0.f, szd = 0.f;
        mapWorldPos(pn.lon, pn.lat, pn.hSurf + 0.01f, 0.f, kActiveHScale, wEase, swx, swy, swz);
        rotWorld(swx, swy, swz, srx, sry, srz);
        if (projectPt(srx, sry, srz, float(W), float(H), wEase, ssx, ssy, szd)) {
            pn.surfValid = true;
            pn.surfScr = QPointF(ssx, ssy);
        }
    }
    if (anyValid == 0) return;

    std::vector<QRectF> placedPills;
    placedPills.reserve(static_cast<std::size_t>(nNodes + m_causalEdges.size()));

    // 1. Draw 3D quadratic Bezier causal highway arcs (sub-control dashed underneath, verified glowing on top)
    std::vector<int> edgeOrder(m_causalEdges.size());
    std::iota(edgeOrder.begin(), edgeOrder.end(), 0);
    std::sort(edgeOrder.begin(), edgeOrder.end(), [&](int a, int b) {
        const auto &ea = m_causalEdges[static_cast<std::size_t>(a)];
        const auto &eb = m_causalEdges[static_cast<std::size_t>(b)];
        if (ea.clearsControl != eb.clearsControl) return !ea.clearsControl;
        return std::abs(ea.causalEffect) < std::abs(eb.causalEffect);
    });

    QFont edgeFont(QStringLiteral("monospace"), 7, QFont::Bold);
    QFontMetrics efm(edgeFont);

    for (int ei : edgeOrder) {
        const auto &e = m_causalEdges[static_cast<std::size_t>(ei)];
        if (e.srcIdx < 0 || e.dstIdx < 0 || e.srcIdx >= nNodes || e.dstIdx >= nNodes || e.srcIdx == e.dstIdx) {
            continue;
        }
        const auto &pSrc = proj[static_cast<std::size_t>(e.srcIdx)];
        const auto &pDst = proj[static_cast<std::size_t>(e.dstIdx)];
        if (!pSrc.valid || !pDst.valid || (!pSrc.front && !pDst.front)) continue;

        const float dx = pDst.wx - pSrc.wx;
        const float dy = pDst.wy - pSrc.wy;
        const float dz = pDst.wz - pSrc.wz;
        const float dist3 = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist3 < 1e-4f) continue;

        const float mx = 0.5f * (pSrc.wx + pDst.wx);
        const float my = 0.5f * (pSrc.wy + pDst.wy);
        const float mz = 0.5f * (pSrc.wz + pDst.wz);
        const float hMid = sampleGrid(m_curZAct, 0.5f * (pSrc.lon + pDst.lon), 0.5f * (pSrc.lat + pDst.lat));

        // Flat Brane control point lifted proportionally above terrain peaks
        const float flatLift = clampf(0.24f + dist3 * 0.28f, 0.26f, 0.96f);
        const float fcx = mx;
        const float fcy = std::max(my, kYBase + (hMid + 0.08f) * kActiveHScale) + flatLift;
        const float fcz = mz;

        // 3D Planet control point lifted radially outward above spherical shell
        float gcx = fcx, gcy = fcy, gcz = fcz;
        if (wEase > 1e-4f) {
            const float mLen = std::sqrt(mx * mx + my * my + mz * mz);
            float nx = 0.f, ny = 1.f, nz = 0.f;
            if (mLen > 1e-4f) {
                nx = mx / mLen;
                ny = my / mLen;
                nz = mz / mLen;
            } else {
                // Antipodal fallback orthogonal to segment direction
                nx = -dz;
                ny = 0.f;
                nz = dx;
                const float nLen = std::sqrt(nx * nx + nz * nz);
                if (nLen > 1e-4f) {
                    nx /= nLen;
                    nz /= nLen;
                } else {
                    nx = 0.f;
                    ny = 1.f;
                    nz = 0.f;
                }
            }
            const float surfR = 0.72f + (hMid + 0.06f) * (kActiveHScale * 0.62f);
            const float apexR = std::max(mLen, surfR) + clampf(0.18f + dist3 * 0.22f, 0.20f, 0.68f);
            const float ctrlR = std::max(apexR, 2.0f * apexR - mLen);
            gcx = nx * ctrlR;
            gcy = ny * ctrlR;
            gcz = nz * ctrlR;
        }

        const float cx = fcx + (gcx - fcx) * wEase;
        const float cy = fcy + (gcy - fcy) * wEase;
        const float cz = fcz + (gcz - fcz) * wEase;

        constexpr int kSegs = 20;
        QPainterPath path;
        bool penDown = false;
        bool hasMid = false;
        QPointF midPt;
        bool hasTailPrev = false;
        bool hasTailEnd = false;
        QPointF tailPrev;
        QPointF tailEnd;
        int validPts = 0;

        for (int s = 0; s <= kSegs; ++s) {
            const float u = float(s) / float(kSegs);
            const float om = 1.f - u;
            const float wx = om * om * pSrc.wx + 2.f * om * u * cx + u * u * pDst.wx;
            const float wy = om * om * pSrc.wy + 2.f * om * u * cy + u * u * pDst.wy;
            const float wz = om * om * pSrc.wz + 2.f * om * u * cz + u * u * pDst.wz;

            float rx = 0.f, ry = 0.f, rz = 0.f, sx = 0.f, sy = 0.f, zd = 0.f;
            rotWorld(wx, wy, wz, rx, ry, rz);
            if ((wEase > 0.55f && rz < -0.22f) ||
                !projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
                penDown = false;
                continue;
            }
            const QPointF sp(sx, sy);
            if (!penDown) {
                path.moveTo(sp);
                penDown = true;
            } else {
                path.lineTo(sp);
            }
            ++validPts;
            if (s == kSegs / 2) {
                midPt = sp;
                hasMid = true;
            }
            if (s == kSegs - 2) {
                tailPrev = sp;
                hasTailPrev = true;
            }
            if (s == kSegs) {
                tailEnd = sp;
                hasTailEnd = true;
            }
        }
        if (validPts < 2) continue;

        const bool light = (m_bgColor.lightnessF() > 0.5);
        const bool isPos = (e.causalEffect >= 0.f);
        const QColor baseCol = isPos ? (light ? QColor(QStringLiteral("#C97A00")) : QColor(QStringLiteral("#F59E0B")))
                                     : (light ? QColor(QStringLiteral("#0284C7")) : QColor(QStringLiteral("#38BDF8")));

        painter->setBrush(Qt::NoBrush);
        if (e.clearsControl) {
            const float mag = clampf(std::abs(e.causalEffect), 0.f, 1.f);
            const double coreW = 2.0 + 1.4 * double(mag);
            if (!light) {
                QColor glowCol = baseCol;
                glowCol.setAlpha(60);
                painter->setPen(QPen(glowCol, coreW + 3.6, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
                painter->drawPath(path);
            }
            QColor coreCol = baseCol;
            coreCol.setAlpha(245);
            painter->setPen(QPen(coreCol, coreW, Qt::SolidLine, Qt::FlatCap, Qt::MiterJoin));
            painter->drawPath(path);
        } else {
            QColor subCol = baseCol;
            subCol.setAlpha(light ? 145 : 128);
            QPen dashPen(subCol, 1.1, Qt::CustomDashLine, Qt::FlatCap, Qt::MiterJoin);
            dashPen.setDashPattern({4.0, 3.5});
            painter->setPen(dashPen);
            painter->drawPath(path);
        }

        // Crisp directional arrowhead near destination
        if (pDst.front && hasTailPrev && hasTailEnd) {
            const double vx = tailEnd.x() - tailPrev.x();
            const double vy = tailEnd.y() - tailPrev.y();
            const double vlen = std::hypot(vx, vy);
            if (vlen > 1.5) {
                const double ux = vx / vlen;
                const double uy = vy / vlen;
                const double px = -uy;
                const double py = ux;
                const double backoff = 8.0;
                const double aLen = e.clearsControl ? 9.5 : 6.5;
                const double aHalf = e.clearsControl ? 4.3 : 2.9;
                const QPointF tip(tailEnd.x() - ux * backoff, tailEnd.y() - uy * backoff);
                const QPolygonF arrow = {
                    tip,
                    QPointF(tip.x() - ux * aLen + px * aHalf, tip.y() - uy * aLen + py * aHalf),
                    QPointF(tip.x() - ux * aLen - px * aHalf, tip.y() - uy * aLen - py * aHalf),
                };
                QColor arrowCol = baseCol;
                arrowCol.setAlpha(e.clearsControl ? 248 : 145);
                painter->setPen(Qt::NoPen);
                painter->setBrush(arrowCol);
                painter->drawPolygon(arrow);
            }
        }

        // Compact sharp 0px causal percentage label at midpoint for verified edges
        if (e.clearsControl && hasMid &&
            midPt.x() > 16.0 && midPt.x() < W - 16.0 && midPt.y() > 50.0 && midPt.y() < H - 18.0) {
            const int pct = int(std::round(e.causalEffect * 100.f));
            const QString pctLbl = QStringLiteral("%1%2%")
                                       .arg(pct >= 0 ? QStringLiteral("+") : QString())
                                       .arg(pct);
            const double tw = efm.horizontalAdvance(pctLbl) + 8.0;
            const double th = 14.0;
            const QRectF pRect(midPt.x() - tw * 0.5, midPt.y() - th * 0.5, tw, th);
            bool overlaps = false;
            for (const auto &ex : placedPills) {
                if (pRect.adjusted(-2, -2, 2, 2).intersects(ex)) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                placedPills.push_back(pRect);
                painter->setFont(edgeFont);
                painter->setBrush(light ? QColor(236, 235, 230, 242) : QColor(9, 9, 12, 238));
                painter->setPen(QPen(baseCol, 1.0));
                painter->drawRect(pRect);
                painter->setPen(baseCol);
                painter->drawText(pRect, Qt::AlignCenter, pctLbl);
            }
        }
    }

    // 2. Draw Thought Chain node markers & sharp 0px monospace labels on top
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor nodeBg = light ? QColor(236, 235, 230, 244) : QColor(9, 9, 12, 240);
    const QColor nodeStroke = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    QFont nodeFont(QStringLiteral("monospace"), 8, QFont::Bold);
    QFontMetrics nfm(nodeFont);

    for (int i = 0; i < nNodes; ++i) {
        const auto &node = m_causalNodes[static_cast<std::size_t>(i)];
        const auto &pn = proj[static_cast<std::size_t>(i)];
        if (!pn.valid || !pn.front) continue;

        const bool isXi = (node.kind == QLatin1String("xi_atom"));
        const bool isOutput = (node.kind == QLatin1String("output"));
        const QColor col = isXi ? (light ? QColor(QStringLiteral("#047857")) : QColor(QStringLiteral("#34D399")))
                                : (isOutput ? (light ? QColor(QStringLiteral("#B4690E")) : QColor(QStringLiteral("#FBBF24")))
                                            : (light ? QColor(QStringLiteral("#6D28D9")) : QColor(QStringLiteral("#C084FC"))));

        if (pn.surfValid) {
            QColor stemCol = col;
            stemCol.setAlpha(150);
            painter->setPen(QPen(stemCol, 1.2, Qt::SolidLine, Qt::FlatCap));
            painter->drawLine(pn.surfScr, pn.scr);
            painter->setPen(Qt::NoPen);
            painter->setBrush(stemCol);
            painter->drawRect(QRectF(pn.surfScr.x() - 2.0, pn.surfScr.y() - 2.0, 4.0, 4.0));
        }

        const QPointF pt = pn.scr;
        if (isXi) {
            const QPolygonF dia = {
                QPointF(pt.x(), pt.y() - 7.0),
                QPointF(pt.x() + 6.0, pt.y()),
                QPointF(pt.x(), pt.y() + 7.0),
                QPointF(pt.x() - 6.0, pt.y())
            };
            painter->setBrush(col);
            painter->setPen(QPen(nodeStroke, 1.2));
            painter->drawPolygon(dia);
        } else if (isOutput) {
            const double ringR = 10.5 + 1.8 * std::sin(m_animSec * 6.5);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(col, 1.5));
            painter->drawRect(QRectF(pt.x() - ringR, pt.y() - ringR, ringR * 2.0, ringR * 2.0));
            painter->setBrush(col);
            painter->setPen(QPen(nodeStroke, 1.2));
            painter->drawRect(QRectF(pt.x() - 5.0, pt.y() - 5.0, 10.0, 10.0));
        } else {
            painter->setBrush(col);
            painter->setPen(QPen(nodeStroke, 1.2));
            painter->drawRect(QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0));
        }

        const QString lbl = node.label.left(24);
        if (lbl.isEmpty()) continue;
        const double tw = nfm.horizontalAdvance(lbl) + 10.0;
        const double th = 16.0;
        const QPointF candOffsets[4] = {
            QPointF(10.0, -th * 0.5),
            QPointF(-tw - 10.0, -th * 0.5),
            QPointF(-tw * 0.5, -th - 10.0),
            QPointF(-tw * 0.5, 11.0)
        };
        QRectF chosen;
        bool okPlace = false;
        for (const QPointF &off : candOffsets) {
            const double px = std::clamp(pt.x() + off.x(), 8.0, std::max(8.0, double(W) - tw - 8.0));
            const double py = std::clamp(pt.y() + off.y(), 48.0, std::max(48.0, double(H) - th - 10.0));
            const QRectF cand(px, py, tw, th);
            bool overlaps = false;
            for (const auto &ex : placedPills) {
                if (cand.adjusted(-2, -2, 2, 2).intersects(ex)) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                chosen = cand;
                okPlace = true;
                break;
            }
        }
        if (!okPlace) {
            const double px = std::clamp(pt.x() + 10.0, 8.0, std::max(8.0, double(W) - tw - 8.0));
            const double py = std::clamp(pt.y() - th * 0.5, 48.0, std::max(48.0, double(H) - th - 10.0));
            chosen = QRectF(px, py, tw, th);
        }
        placedPills.push_back(chosen);

        painter->setFont(nodeFont);
        painter->setBrush(nodeBg);
        painter->setPen(QPen(col, isOutput ? 1.4 : 1.0));
        painter->drawRect(chosen);
        painter->setPen(light ? nodeStroke : col.lighter(135));
        painter->drawText(chosen, Qt::AlignCenter, lbl);
    }
}

void AutobraneFlightItem::updateSurfaceHover(bool triggerRepaint) {
    const bool prevValid = m_hoverSurfaceValid;
    const QString prevText = m_hoverText;
    const int prevLayerTag = m_hoveredLayerTag;
    const int prevPinIdx = m_hoveredPinIdx;

    m_hoveredPinIdx = -1;
    if (m_hoverActive && !m_dragging && !m_rightDragging && m_draggingPinIdx < 0) {
        m_hoveredPinIdx = hitTestSculptHandle(m_hoverPos);
    }
    if (m_hoveredPinIdx >= 0 && m_hoveredPinIdx < static_cast<int>(m_sculptPins.size())) {
        const auto &pin = m_sculptPins[static_cast<std::size_t>(m_hoveredPinIdx)];
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoveredLayerTag = -1;
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverConcepts.clear();
        m_hoverText = QString("Drag ↑ excite / ↓ ablate: %1 (%2%3)%4")
                          .arg(pin.label, pin.strength >= 0.f ? "+" : "")
                          .arg(pin.strength, 0, 'f', 1)
                          .arg(pin.locked ? QStringLiteral(" [LOCKED]") : QString());
        setCursor(Qt::SizeVerCursor);
        if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText ||
            prevLayerTag != m_hoveredLayerTag || prevPinIdx != m_hoveredPinIdx) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    m_hoveredLayerTag = -1;
    if (m_hoverActive && !m_dragging && !m_rightDragging && m_draggingPinIdx < 0) {
        for (const auto &lt : m_layerTagHits) {
            if (lt.rect.adjusted(-3, -2, 3, 2).contains(m_hoverPos)) {
                m_hoveredLayerTag = lt.layerIdx;
                break;
            }
        }
    }

    if (m_hoveredLayerTag >= 0) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverConcepts.clear();
        if (m_pack && m_hoveredLayerTag < m_pack->tapLabels.size()) {
            m_hoverText = QString("Click to focus layer %1").arg(m_pack->tapLabels[m_hoveredLayerTag]);
        }
        setCursor(Qt::PointingHandCursor);
        if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText || prevLayerTag != m_hoveredLayerTag) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    const int W = m_fb.width();
    const int H = m_fb.height();
    if (!m_pack || !m_hoverActive || m_dragging || m_rightDragging || W <= 0 || H <= 0 ||
        static_cast<int>(m_pickValid.size()) != W * H) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverConcepts.clear();
        m_hoverText.clear();
        if (m_hoverActive && !m_dragging) setCursor(Qt::ArrowCursor);
        if (prevValid || !prevText.isEmpty() || prevLayerTag >= 0) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    const int mx = std::clamp(int(std::round(m_hoverPos.x())), 0, W - 1);
    const int my = std::clamp(int(std::round(m_hoverPos.y())), 0, H - 1);

    int hitIdx = -1;
    if (m_pickValid[static_cast<std::size_t>(my * W + mx)]) {
        hitIdx = my * W + mx;
    } else {
        // Gentle 6px spiral search so hovering the sharp needle tip of a spike snaps cleanly
        for (int r = 1; r <= 6 && hitIdx < 0; ++r) {
            for (int dy = -r; dy <= r && hitIdx < 0; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::abs(dx) != r && std::abs(dy) != r) continue;
                    const int nx = mx + dx, ny = my + dy;
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    const int idx = ny * W + nx;
                    if (m_pickValid[static_cast<std::size_t>(idx)]) {
                        hitIdx = idx;
                        break;
                    }
                }
            }
        }
    }

    if (hitIdx < 0) {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverConcepts.clear();
        m_hoverText.clear();
        setCursor(Qt::ArrowCursor);
        if (prevValid || !prevText.isEmpty() || prevLayerTag >= 0) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const bool hasLive = !m_steps.empty();

    m_hoverLon = m_pickLon[static_cast<std::size_t>(hitIdx)];
    m_hoverLat = m_pickLat[static_cast<std::size_t>(hitIdx)];
    m_hoverH = sampleGrid(m_curZAct, m_hoverLon, m_hoverLat);

    const float lonR = m_hoverLon * kPi;
    const float latR = m_hoverLat * kLatScale;
    const float cl = std::cos(latR);
    const float hx = cl * std::cos(lonR);
    const float hy = cl * std::sin(lonR);
    const float hz = std::sin(latR);

    const float rad = float(m_fmriSharpness) * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    // On an elevated spike, soften spatial falloff slightly so the hottest concept driving that peak wins #1!
    const float spikeBias = (hasLive && m_hoverH > 0.20f) ? 0.50f : 1.0f;
    const float effKappa = kappa * spikeBias;
    const float thetaCut = std::clamp(rad * 1.65f, 0.13f, 0.55f);
    const float dCut = std::cos(thetaCut);

    constexpr int kLocalMax = 5;
    LocalSpikeHit best[kLocalMax];
    int nFound = 0;
    int closestId = 0;
    float closestDot = -2.f;

    const float *u3 = pk.cU3.data();
    for (int i = 0; i < C; ++i) {
        const float d = hx * u3[i * 3 + 0] + hy * u3[i * 3 + 1] + hz * u3[i * 3 + 2];
        if (d > closestDot) {
            closestDot = d;
            closestId = i;
        }
        if (d < dCut) continue;

        const float wGeo = std::exp(effKappa * (d - 1.f));
        float score = 0.f;
        float cVal = 0.f;
        if (hasLive) {
            cVal = m_rawSims[static_cast<std::size_t>(i)];
            const float act = m_curRes[static_cast<std::size_t>(i)];
            // Spike-contribution weighting: peaks lock onto highest-resonance concepts driving the spike; valleys pick nearest neighbors
            score = wGeo * (act + 0.015f * std::max(0.02f, cVal + 0.30f));
        } else {
            cVal = pk.canopyH[static_cast<std::size_t>(i)];
            score = wGeo * (0.20f + cVal);
        }

        if (nFound < kLocalMax || score > best[nFound - 1].score) {
            int pos = std::min(nFound, kLocalMax - 1);
            if (nFound < kLocalMax) ++nFound;
            while (pos > 0 && score > best[pos - 1].score) {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = LocalSpikeHit{i, cVal, score, sampleGrid(m_curZAct, pk.lon[i], pk.lat[i])};
        }
    }

    if (nFound == 0 && C > 0) {
        const float cVal = hasLive ? m_rawSims[static_cast<std::size_t>(closestId)]
                                   : pk.canopyH[static_cast<std::size_t>(closestId)];
        best[0] = LocalSpikeHit{closestId, cVal, 1.f, sampleGrid(m_curZAct, pk.lon[closestId], pk.lat[closestId])};
        nFound = 1;
    }

    m_hoverSpikes.assign(best, best + nFound);
    m_hoverSurfaceValid = !m_hoverSpikes.empty();
    setCursor(m_hoverSurfaceValid ? Qt::CrossCursor : Qt::ArrowCursor);

    m_hoverConcepts.clear();
    for (const auto &sh : m_hoverSpikes) {
        const auto &c = pk.concepts[static_cast<std::size_t>(sh.conceptId)];
        QString colHex = "#38bdf8";
        if (c.domainIdx >= 0 && std::size_t(c.domainIdx) < pk.domains.size()) {
            colHex = pk.domains[static_cast<std::size_t>(c.domainIdx)].color.name();
        }
        QVariantMap item;
        item["id"] = sh.conceptId;
        item["name"] = c.name;
        item["fullName"] = c.fullName;
        item["domain"] = shortDomainName(c.domain);
        item["color"] = colHex;
        item["cos"] = double(sh.cosVal);
        if (pk.hasLayoutFidelity && sh.conceptId >= 0 &&
            sh.conceptId < static_cast<int>(pk.layoutFidelity.size())) {
            item["fidelity"] = double(pk.layoutFidelity[static_cast<std::size_t>(sh.conceptId)]);
        }
        m_hoverConcepts.push_back(item);
    }

    if (m_hoverSurfaceValid) {
        const auto &top = m_hoverSpikes[0];
        const auto &c = pk.concepts[static_cast<std::size_t>(top.conceptId)];
        const float localPeakH = std::max(m_hoverH, top.height);
        QString fidSuffix;
        if (pk.hasLayoutFidelity && top.conceptId >= 0 &&
            top.conceptId < static_cast<int>(pk.layoutFidelity.size())) {
            const float fv = pk.layoutFidelity[static_cast<std::size_t>(top.conceptId)];
            fidSuffix = QString("  ·  15-NN fid %1%").arg(int(std::round(clampf(fv, 0.f, 1.f) * 100.f)));
        }
        if (m_clickToMine) {
            m_hoverText = tr("Click-to-Mine (%1, %2)  ·  h %3%  ·  Click to extract & pin concept")
                              .arg(m_hoverLon, 0, 'f', 2)
                              .arg(m_hoverLat, 0, 'f', 2)
                              .arg(int(std::round(clampf(localPeakH, 0.f, 1.f) * 100.f)));
        } else if (probing()) {
            m_hoverText = tr("SelfIE probe (%1, %2)  ·  near %3  ·  Click to sample point")
                              .arg(m_hoverLon, 0, 'f', 2)
                              .arg(m_hoverLat, 0, 'f', 2)
                              .arg(c.name);
        } else if (hasLive) {
            const QString ctxBit = (!c.prompt.isEmpty() && pk.braneKind == QStringLiteral("native_sae"))
                                       ? QString("  ·  %1").arg(c.prompt.left(72))
                                       : QString();
            m_hoverText = QString("%1  ·  %2  ·  %3 %4%5  ·  spike %6%%7%8  ·  Shift+Click: Steer")
                              .arg(c.fullName, c.domain,
                                   useLiveSae() ? QStringLiteral("act") : QStringLiteral("cos"),
                                   top.cosVal >= 0.f ? "+" : "")
                              .arg(top.cosVal, 0, 'f', 3)
                              .arg(int(std::round(clampf(localPeakH, 0.f, 1.f) * 100.f)))
                              .arg(fidSuffix, ctxBit);
            const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
            const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
            schedulePeakDecode(stepIdx, dIdx, top.conceptId, localPeakH, m_hoverSpikes, /*immediate=*/false);
            refreshHoverTextFromPeakCache();
        } else {
            m_peakDwellTimer.stop();
            m_dwellTargetKey.clear();
            m_activePeakKey.clear();
            const QString ctxBit = (!c.prompt.isEmpty() && pk.braneKind == QStringLiteral("native_sae"))
                                       ? QString("  ·  %1").arg(c.prompt.left(72))
                                       : QString();
            m_hoverText = QString("%1  ·  %2  ·  density %3%%4%5")
                              .arg(c.fullName, c.domain)
                              .arg(int(std::round(clampf(top.cosVal, 0.f, 1.f) * 100.f)))
                              .arg(fidSuffix, ctxBit);
        }
    } else {
        m_peakDwellTimer.stop();
        m_dwellTargetKey.clear();
        m_activePeakKey.clear();
        m_hoverText.clear();
    }

    if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText || prevLayerTag != m_hoveredLayerTag) {
        emit hoverChanged();
    }
    if (triggerRepaint) {
        update();
    }
}

void AutobraneFlightItem::drawFocusInspectorCard(QPainter *painter, int W, int H,
                                                 const QPointF &anchorPt, int primaryId,
                                                 const std::vector<LocalSpikeHit> &cluster,
                                                 float localSpikeH, bool fromCanvas) {
    if (!m_pack || primaryId < 0 || primaryId >= m_pack->numConcepts) return;
    const auto &pk = *m_pack;
    const auto &c0 = pk.concepts[static_cast<std::size_t>(primaryId)];
    const bool hasLive = !m_steps.empty();
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    const QString layerLbl = (dIdx < pk.tapLabels.size()) ? pk.tapLabels[dIdx] : QString("D%1").arg(dIdx);

    QColor domCol("#60B8FF");
    if (c0.domainIdx >= 0 && std::size_t(c0.domainIdx) < pk.domains.size()) {
        domCol = pk.domains[static_cast<std::size_t>(c0.domainIdx)].color;
    }

    // Check Localized Patchscopes / SelfIE state when hovering an active peak (>= 35%) on the live canvas
    const bool isSelfIePeak =
        fromCanvas && hasLive && m_selfIeEnabled && !m_decodeEndpoint.isEmpty() &&
        localSpikeH >= kSelfIeSpikeThreshold && !cluster.empty();
    const PeakDecodeEntry *selfIe = nullptr;
    bool selfIePending = false;
    bool selfIeBusy = false;
    bool selfIeUnloaded = false;
    bool selfIeFailed = false;
    bool selfIeSubPeak = false;
    if (isSelfIePeak) {
        const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
        selfIeSubPeak = isHoverSubPeak(primaryId, cluster, localSpikeH);
        const QString pKey = makePeakDecodeKey(stepIdx, dIdx, primaryId, selfIeSubPeak);
        const auto it = m_peakDecodeCache.constFind(pKey);
        if (it != m_peakDecodeCache.constEnd()) {
            selfIe = &(*it);
            selfIePending = it->pending;
            selfIeBusy = it->busy || (m_generationBusy && it->conceptText.isEmpty());
            selfIeUnloaded = it->unloaded || (!m_modelLoaded && it->conceptText.isEmpty());
            selfIeFailed = it->failed && it->conceptText.isEmpty() && !selfIeBusy && !selfIeUnloaded;
        } else if (m_hasPreviewSteps) {
            // Preview prompt has no native residual vectors — show calm notice instead of blinking!
        } else if (!m_modelLoaded) {
            selfIeUnloaded = true;
        } else if (m_generationBusy) {
            selfIeBusy = true;
        } else if (m_peakDwellTimer.isActive() && m_dwellTargetKey == pKey) {
            selfIePending = true;
        }
    }

    QFont titleFont("monospace", 9, QFont::Bold);
    QFont heroFont("monospace", 10, QFont::Bold);
    QFont subFont("monospace", 8, QFont::Normal);
    QFont tinyFont("monospace", 7, QFont::DemiBold);
    QFontMetrics tfm(titleFont);
    QFontMetrics hfm(heroFont);
    QFontMetrics sfm(subFont);
    QFontMetrics tinyFm(tinyFont);

    const bool hasConceptFid = pk.hasLayoutFidelity &&
                               primaryId >= 0 &&
                               primaryId < static_cast<int>(pk.layoutFidelity.size());
    const float conceptFid = hasConceptFid ? pk.layoutFidelity[static_cast<std::size_t>(primaryId)] : -1.f;
    const QString fidTag = hasConceptFid
                               ? QString("  ·  15-NN fid %1%").arg(int(std::round(clampf(conceptFid, 0.f, 1.f) * 100.f)))
                               : QString();

    const bool hasDecodedConcept = (selfIe && !selfIe->conceptText.isEmpty());
    if (hasDecodedConcept) {
        const QColor accentCol = selfIe->isSubPeak ? QColor("#60B8FF") : QColor("#FFFFFF");
        const QString eyebrow = selfIe->isSubPeak ? QString("SUB-PEAK · SelfIE") : QString("MODEL PEAK · SelfIE");
        const QString latTxt = selfIe->latencyMs > 0.5
                                   ? QString("%1 ms").arg(int(std::round(selfIe->latencyMs)))
                                   : QString("cached");
        const QString conceptRaw = selfIe->conceptText.left(68);
        const QString modeTag = selfIe->isSubPeak
                                    ? QString("lifted sub-peak")
                                    : (selfIe->isBridged ? QString("bridged via semantic anchor")
                                                         : QString("full %1-D").arg(pk.hiddenDim));
        const QString metaTxt = QString("%1  ·  spike %2%  ·  %3%4")
                                    .arg(layerLbl)
                                    .arg(int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f)))
                                    .arg(modeTag, fidTag);

        const double maxCardW = 340.0;
        double cardW = std::max({tinyFm.horizontalAdvance(eyebrow) + tinyFm.horizontalAdvance(latTxt) + 34.0,
                                 sfm.horizontalAdvance(metaTxt) + 26.0,
                                 std::min(maxCardW, double(hfm.horizontalAdvance(conceptRaw)) + 26.0)});
        cardW = std::clamp(cardW, 240.0, maxCardW);

        // Compute wrapped headline height (up to 2 crisp lines)
        const QRectF textBound =
            hfm.boundingRect(QRect(0, 0, int(cardW - 22.0), 40), Qt::TextWordWrap | Qt::AlignLeft, conceptRaw);
        const double heroH = std::clamp(double(textBound.height()) + 2.0, 17.0, 34.0);
        const int nAtlas = std::min(3, static_cast<int>(cluster.size()));
        const double cardH = 14.0 + 6.0 + heroH + 16.0 + 10.0 +
                             (nAtlas > 0 ? (20.0 + nAtlas * 15.0) : 0.0) + 16.0;

        double bx = anchorPt.x() + 18.0;
        double by = anchorPt.y() - cardH * 0.45;
        if (bx + cardW > W - 12.0) bx = anchorPt.x() - cardW - 18.0;
        bx = std::clamp(bx, 12.0, std::max(12.0, double(W) - cardW - 12.0));
        by = std::clamp(by, 56.0, std::max(56.0, double(H) - cardH - 18.0));

        const QRectF card(bx, by, cardW, cardH);
        painter->setPen(QPen(QColor("#3C3C46"), 1.0));
        painter->setBrush(QColor(20, 20, 22, 246));
        painter->drawRect(card);
        painter->fillRect(QRectF(bx, by, cardW, 2.0), accentCol);

        // Row 0: Eyebrow + decode latency
        double y = by + 6.0;
        painter->setFont(tinyFont);
        painter->setPen(accentCol);
        painter->drawText(QRectF(bx + 10.0, y, cardW - 72.0, 12.0), Qt::AlignVCenter | Qt::AlignLeft, eyebrow);
        painter->setPen(QColor("#A8A79F"));
        painter->drawText(QRectF(bx + cardW - 60.0, y, 50.0, 12.0), Qt::AlignVCenter | Qt::AlignRight, latTxt);

        // Row 1: Exact Model-Decoded Concept Headline
        y += 14.0;
        painter->setFont(heroFont);
        painter->setPen(QColor("#F2F1EC"));
        painter->drawText(QRectF(bx + 10.0, y, cardW - 20.0, heroH),
                          Qt::AlignVCenter | Qt::AlignLeft | Qt::TextWordWrap, conceptRaw);

        // Row 2: Layer · Spike % · Residual mode
        y += heroH + 3.0;
        painter->setFont(subFont);
        painter->setPen(QColor("#A8A79F"));
        painter->drawText(QRectF(bx + 10.0, y, cardW - 18.0, 13.0), Qt::AlignVCenter | Qt::AlignLeft, metaTxt);

        // Spike intensity micro-bar (sharp 0px)
        y += 15.0;
        painter->setPen(Qt::NoPen);
        painter->setBrush(QColor("#2A2A32"));
        painter->drawRect(QRectF(bx + 10.0, y, cardW - 20.0, 2.0));
        painter->setBrush(accentCol);
        painter->drawRect(QRectF(bx + 10.0, y, std::max(4.0, (cardW - 20.0) * clampf(localSpikeH, 0.f, 1.f)), 2.0));

        // Nearby 10K Atlas context section
        if (nAtlas > 0) {
            y += 8.0;
            painter->setPen(QPen(QColor("#2C2C34"), 1.0));
            painter->drawLine(QPointF(bx + 10.0, y), QPointF(bx + cardW - 10.0, y));
            y += 3.0;
            painter->setFont(tinyFont);
            painter->setPen(QColor("#8E8D85"));
            painter->drawText(QRectF(bx + 10.0, y, cardW - 20.0, 11.0), Qt::AlignVCenter | Qt::AlignLeft,
                              "NEARBY ATLAS");
            y += 12.0;
            painter->setFont(subFont);
            for (int k = 0; k < nAtlas; ++k) {
                const auto &sh = cluster[static_cast<std::size_t>(k)];
                const auto &ck = pk.concepts[static_cast<std::size_t>(sh.conceptId)];
                QColor subCol("#F2F1EC");
                if (ck.domainIdx >= 0 && std::size_t(ck.domainIdx) < pk.domains.size()) {
                    subCol = pk.domains[static_cast<std::size_t>(ck.domainIdx)].color;
                }
                const QString sScore = QString("%1%2").arg(sh.cosVal >= 0.f ? "+" : "").arg(sh.cosVal, 0, 'f', 3);
                painter->setPen(QColor("#E3E2DC"));
                painter->drawText(QRectF(bx + 10.0, y, cardW - 64.0, 14.0), Qt::AlignVCenter | Qt::AlignLeft,
                                  sfm.elidedText(ck.name, Qt::ElideRight, int(cardW - 64.0)));
                painter->setPen(subCol);
                painter->drawText(QRectF(bx + cardW - 54.0, y, 46.0, 14.0), Qt::AlignVCenter | Qt::AlignRight, sScore);
                y += 15.0;
            }
        }

        painter->setFont(tinyFont);
        painter->setPen(QColor("#8E8D85"));
        const QString hint = (m_pinnedConceptId == primaryId)
                                 ? QString::fromUtf8("★ Pinned · Shift+Click: sculpt")
                                 : QString::fromUtf8("Click: pin ★ · Shift+Click: sculpt");
        painter->drawText(QRectF(bx + 10.0, by + cardH - 14.0, cardW - 20.0, 12.0),
                          Qt::AlignVCenter | Qt::AlignLeft, hint);
        return;
    }

    // Standard 0 ms Atlas Card (used on quiet terrain < 35%, sidebar hover, or while SelfIE is decoding/busy/unloaded)
    const float primaryVal = hasLive ? m_rawSims[static_cast<std::size_t>(primaryId)]
                                     : pk.canopyH[static_cast<std::size_t>(primaryId)];
    const int nSub = fromCanvas ? std::min(3, std::max(0, static_cast<int>(cluster.size()) - 1)) : 0;
    const bool showSelfIeStrip = isSelfIePeak && (selfIePending || selfIeBusy || selfIeUnloaded || selfIeFailed || m_hasPreviewSteps);

    const QString titleTxt = c0.fullName.left(34);
    const QString scoreTxt = hasLive
                                 ? QString("%1%2").arg(primaryVal >= 0.f ? "+" : "").arg(primaryVal, 0, 'f', 3)
                                 : QString("%1%").arg(int(std::round(clampf(primaryVal, 0.f, 1.f) * 100.f)));
    const bool hasConceptMating = pk.hasMatingHonesty &&
                                  primaryId < static_cast<int>(pk.matingHonesty.size());
    const float conceptHon = hasConceptMating ? pk.matingHonesty[static_cast<std::size_t>(primaryId)] : -1.f;
    const QString sheafTxt =
        hasConceptMating
            ? QString("Sheaf %1% · Lift %2 · Glue %3 · OpX %4")
                  .arg(int(std::round(clampf(conceptHon, 0.f, 1.f) * 100.f)))
                  .arg(primaryId < static_cast<int>(pk.antiEchoLift.size()) ? pk.antiEchoLift[static_cast<std::size_t>(primaryId)] : 0.f, 0, 'f', 2)
                  .arg(primaryId < static_cast<int>(pk.sheafGluing.size()) ? pk.sheafGluing[static_cast<std::size_t>(primaryId)] : 0.f, 0, 'f', 2)
                  .arg(primaryId < static_cast<int>(pk.opXenoAlignment.size()) ? pk.opXenoAlignment[static_cast<std::size_t>(primaryId)] : 0.f, 0, 'f', 2)
            : QString();
    const QString metaTxt = QString("%1  ·  %2  ·  spike %3%%4")
                                .arg(shortDomainName(c0.domain), layerLbl)
                                .arg(int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f)))
                                .arg(fidTag);
    if (m_showMatingOverlay && hasConceptMating) {
        domCol = matingHonestyQColor(conceptHon);
    } else if (m_showFidelityOverlay && hasConceptFid) {
        domCol = fidelityQColor(conceptFid);
    }

    double cardW = std::max({tfm.horizontalAdvance(titleTxt) + tfm.horizontalAdvance(scoreTxt) + 28.0,
                             double(sfm.horizontalAdvance(metaTxt)) + 24.0,
                             double(sfm.horizontalAdvance(sheafTxt)) + 24.0});
    cardW = std::clamp(cardW, 215.0, 345.0);
    const double stripH = showSelfIeStrip ? 15.0 : 0.0;
    const double sheafH = hasConceptMating ? 15.0 : 0.0;
    const double cardH = stripH + 44.0 + sheafH + (nSub > 0 ? (10.0 + nSub * 15.0) : 0.0) + (fromCanvas ? 15.0 : 4.0);

    // Position smartly beside cursor/peak without clipping outside viewport
    double bx = anchorPt.x() + 18.0;
    double by = anchorPt.y() - cardH * 0.45;
    if (bx + cardW > W - 12.0) bx = anchorPt.x() - cardW - 18.0;
    bx = std::clamp(bx, 12.0, std::max(12.0, double(W) - cardW - 12.0));
    by = std::clamp(by, 56.0, std::max(56.0, double(H) - cardH - 18.0));

    const QRectF card(bx, by, cardW, cardH);

    // Matte carbon inspector card (matches StudioTip in both Daylight and Obsidian)
    painter->setPen(QPen(QColor("#3C3C46"), 1.0));
    painter->setBrush(QColor(20, 20, 22, 246));
    painter->drawRect(card);
    painter->fillRect(QRectF(bx, by, cardW, 2.0), domCol);

    double y = by + 7.0;
    if (showSelfIeStrip) {
        QColor stCol = QColor("#F2F1EC");
        QString stTxt;
        if (m_hasPreviewSteps) {
            stCol = QColor("#F59E0B");
            stTxt = QStringLiteral("SELFIE · send prompt for live decode");
        } else if (selfIeUnloaded) {
            stCol = QColor("#A8A79F");
            stTxt = QStringLiteral("SELFIE · load model to decode");
        } else if (selfIeBusy) {
            stCol = QColor("#38BDF8");
            stTxt = QStringLiteral("SELFIE · GPU busy (click to retry)");
        } else if (selfIeFailed) {
            stCol = QColor("#F87171");
            const QString reason = (selfIe && !selfIe->errorMsg.isEmpty())
                                       ? selfIe->errorMsg.left(24)
                                       : QStringLiteral("unavailable");
            stTxt = QString("SELFIE · %1 (click to retry)").arg(reason);
        } else {
            stTxt = selfIeSubPeak ? QStringLiteral("SELFIE · decoding sub-peak…")
                                  : QStringLiteral("SELFIE · decoding active peak…");
        }
        painter->setFont(tinyFont);
        painter->setPen(stCol);
        painter->drawText(QRectF(bx + 10.0, y - 1.0, cardW - 20.0, 12.0), Qt::AlignVCenter | Qt::AlignLeft, stTxt);
        y += stripH;
    }

    // Row 1: Primary concept name + live cosine / density score
    painter->setFont(titleFont);
    painter->setPen(QColor("#F2F1EC"));
    painter->drawText(QRectF(bx + 10.0, y, cardW - 66.0, 15.0), Qt::AlignVCenter | Qt::AlignLeft,
                      tfm.elidedText(titleTxt, Qt::ElideRight, int(cardW - 66.0)));
    painter->setPen(domCol.lighter(115));
    painter->drawText(QRectF(bx + cardW - 56.0, y, 48.0, 15.0), Qt::AlignVCenter | Qt::AlignRight, scoreTxt);

    // Row 2: Domain · Active Layer · Spike %
    y += 16.0;
    painter->setFont(subFont);
    painter->setPen(QColor("#A8A79F"));
    painter->drawText(QRectF(bx + 10.0, y, cardW - 18.0, 14.0), Qt::AlignVCenter | Qt::AlignLeft, metaTxt);
    if (hasConceptMating) {
        y += 15.0;
        painter->setPen(matingHonestyQColor(conceptHon).lighter(115));
        painter->drawText(QRectF(bx + 10.0, y, cardW - 18.0, 14.0), Qt::AlignVCenter | Qt::AlignLeft, sheafTxt);
    }

    // Spike intensity micro-bar (sharp 0px)
    y += 15.0;
    painter->setPen(Qt::NoPen);
    painter->setBrush(QColor("#2A2A32"));
    painter->drawRect(QRectF(bx + 10.0, y, cardW - 20.0, 2.0));
    painter->setBrush(domCol);
    painter->drawRect(QRectF(bx + 10.0, y, std::max(4.0, (cardW - 20.0) * clampf(localSpikeH, 0.f, 1.f)), 2.0));

    // Runner-up concepts sharing this spike
    if (nSub > 0) {
        y += 8.0;
        painter->setPen(QPen(QColor("#2C2C34"), 1.0));
        painter->drawLine(QPointF(bx + 10.0, y), QPointF(bx + cardW - 10.0, y));
        y += 4.0;
        painter->setFont(subFont);
        for (int k = 1; k <= nSub; ++k) {
            const auto &sh = cluster[static_cast<std::size_t>(k)];
            const auto &ck = pk.concepts[static_cast<std::size_t>(sh.conceptId)];
            QColor subCol("#A8A79F");
            if (ck.domainIdx >= 0 && std::size_t(ck.domainIdx) < pk.domains.size()) {
                subCol = pk.domains[static_cast<std::size_t>(ck.domainIdx)].color;
            }
            const QString sScore = hasLive
                                       ? QString("%1%2").arg(sh.cosVal >= 0.f ? "+" : "").arg(sh.cosVal, 0, 'f', 3)
                                       : QString("%1%").arg(int(std::round(clampf(sh.cosVal, 0.f, 1.f) * 100.f)));
            painter->setPen(QColor("#E3E2DC"));
            painter->drawText(QRectF(bx + 10.0, y, cardW - 64.0, 14.0), Qt::AlignVCenter | Qt::AlignLeft,
                              sfm.elidedText(ck.name, Qt::ElideRight, int(cardW - 64.0)));
            painter->setPen(subCol);
            painter->drawText(QRectF(bx + cardW - 54.0, y, 46.0, 14.0), Qt::AlignVCenter | Qt::AlignRight, sScore);
            y += 15.0;
        }
    }

    if (fromCanvas) {
        painter->setFont(tinyFont);
        painter->setPen(QColor("#8E8D85"));
        const QString hint = (m_pinnedConceptId == primaryId)
                                 ? QString::fromUtf8("★ Pinned · Shift+Click: sculpt")
                                 : QString::fromUtf8("Click: pin ★ · Shift+Click: sculpt");
        painter->drawText(QRectF(bx + 10.0, by + cardH - 14.0, cardW - 20.0, 12.0),
                          Qt::AlignVCenter | Qt::AlignLeft, hint);
    }
}

void AutobraneFlightItem::flushDeferredTaps(int budgetMs) {
    if (m_deferredTaps.empty() || m_suspendRender || !isVisible()) return;
    QElapsedTimer timer;
    timer.start();
    while (!m_deferredTaps.empty()) {
        DeferredTap dt = std::move(m_deferredTaps.front());
        m_deferredTaps.pop_front();
        ingestLiveTap(dt.tapsNxH, dt.numTapsIn, dt.hiddenDim, dt.tokenId,
                      dt.tokText, dt.pos, dt.inThinking, dt.isPrefill);
        if (budgetMs > 0 && timer.elapsed() >= budgetMs) break;
    }
}

void AutobraneFlightItem::setSuspendRender(bool v) {
    if (m_suspendRender == v) return;
    m_suspendRender = v;
    m_fbDirty = true;
    if (!m_suspendRender) {
        if (!m_deferredTaps.empty()) {
            flushDeferredTaps(12);
        }
        if (m_pack) {
            syncFrame(true);
        }
    }
    emit viewChanged();
    update();
}

AutobraneFlightItem::TapTile AutobraneFlightItem::buildTapTile(int tapIdx, int nTop) const {
    TapTile t;
    if (!m_pack) return t;
    const auto &pk = *m_pack;
    if (tapIdx < 0 || tapIdx >= pk.numTaps) return t;
    t.label = (tapIdx < pk.tapLabels.size()) ? pk.tapLabels[tapIdx] : QStringLiteral("D%1").arg(tapIdx);
    const int C = pk.numConcepts;
    if (C <= 0 || static_cast<int>(m_kernOff.size()) != C + 1) return t;

    if (m_steps.empty()) {
        t.coarse.assign(kCoarseGrid, 0.f);
        if (static_cast<int>(m_coarseCan.size()) == kCoarseGrid) {
            for (int g = 0; g < kCoarseGrid; ++g) t.coarse[static_cast<std::size_t>(g)] = m_coarseCan[static_cast<std::size_t>(g)] * 0.52f;
        }
        t.valid = true;
        return t;
    }

    const double tSel = std::clamp(m_playT, 0.0, double(m_steps.size() - 1));
    std::vector<float> z;
    sampleZ(tSel, double(tapIdx), z);
    const int KPack = pk.kDim;
    const int K = std::min<int>(KPack, static_cast<int>(z.size()));
    if (K <= 0) return t;

    std::vector<float> sims(static_cast<std::size_t>(C));
    std::vector<float> res(static_cast<std::size_t>(C));
    const float *uBase = pk.uXeno.data();
    float meanR = 0.f;
    for (int i = 0; i < C; ++i) {
        const float *u = uBase + static_cast<std::size_t>(i) * static_cast<std::size_t>(KPack);
        float dot = 0.f;
        for (int k = 0; k < K; ++k) dot += u[k] * z[static_cast<std::size_t>(k)];
        sims[static_cast<std::size_t>(i)] = dot;
        meanR += dot;
    }
    meanR /= float(C);
    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, sims[static_cast<std::size_t>(i)] - meanR);
        res[static_cast<std::size_t>(i)] = ex;
        maxEx = std::max(maxEx, ex);
    }
    const float invE = 1.f / maxEx;
    for (auto &v : res) {
        if (v > 1e-5f) {
            const float u = v * invE;
            v = u * std::sqrt(u);
        } else {
            v = 0.f;
        }
    }
    evalCoarseField(res, t.coarse);

    const int nKeep = std::clamp(nTop, 0, std::min(16, C));
    std::vector<int> idx;
    idx.reserve(static_cast<std::size_t>(nKeep) + 1);
    for (int i = 0; i < C; ++i) {
        const float v = sims[static_cast<std::size_t>(i)];
        if (static_cast<int>(idx.size()) < nKeep || v > sims[static_cast<std::size_t>(idx.back())]) {
            auto it = std::upper_bound(idx.begin(), idx.end(), v,
                                       [&](float val, int j) { return val > sims[static_cast<std::size_t>(j)]; });
            idx.insert(it, i);
            if (static_cast<int>(idx.size()) > nKeep) idx.pop_back();
        }
    }
    for (int cid : idx) {
        t.topIds.push_back(cid);
        t.topSims.push_back(sims[static_cast<std::size_t>(cid)]);
        const float lo = (cid < static_cast<int>(pk.lon.size())) ? pk.lon[static_cast<std::size_t>(cid)] : 0.f;
        const float la = (cid < static_cast<int>(pk.lat.size())) ? pk.lat[static_cast<std::size_t>(cid)] : 0.f;
        t.topLoc.push_back(QPointF(lo, la));
        t.topNames << ((cid < static_cast<int>(pk.concepts.size())) ? pk.concepts[static_cast<std::size_t>(cid)].name
                                                                    : QStringLiteral("#%1").arg(cid));
    }

    const int sIdx = std::clamp(int(std::round(tSel)), 0, static_cast<int>(m_steps.size()) - 1);
    const auto &st = m_steps[static_cast<std::size_t>(sIdx)];
    if (tapIdx < static_cast<int>(st.outOfBrane.size())) t.outOfBrane = st.outOfBrane[static_cast<std::size_t>(tapIdx)];
    t.tokenText = st.tokText;
    t.valid = true;
    t.live = true;
    return t;
}

void AutobraneFlightItem::paint(QPainter *painter) {
    if (m_liveFrameDirty && m_liveFollow && !m_playingFlight && m_temporalSmoothing <= 0.001) {
        m_liveFrameDirty = false;
        syncFrame(false, true);
    }
    if (m_suspendRender || displayMode() == QStringLiteral("mapper") ||
        displayMode() == QStringLiteral("concept") || displayMode() == QStringLiteral("thick") ||
        displayMode() == QStringLiteral("attractor")) {
        painter->fillRect(boundingRect(), m_bgColor);
        return;
    }
    if (displayMode() != "stack") {
        paintReadout(painter, readoutFrame());
        return;
    }
    const int W = std::max(1, int(std::round(width())));
    const int H = std::max(1, int(std::round(height())));
    if (m_fb.width() != W || m_fb.height() != H) {
        m_fb = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        m_zbuf.resize(nPix);
        m_pickLon.resize(nPix);
        m_pickLat.resize(nPix);
        m_pickValid.resize(nPix);
        m_fbDirty = true;
    }

    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor tagBg = light ? QColor(236, 235, 230, 236) : QColor(9, 9, 12, 234);
    const QColor activeBg = light ? QColor(20, 20, 22, 245) : QColor(242, 242, 245, 245);
    const QColor activeFg = light ? QColor(QStringLiteral("#F2F1EC")) : QColor(QStringLiteral("#050507"));
    const QColor amberCol = light ? QColor(QStringLiteral("#B4690E")) : QColor(QStringLiteral("#F59E0B"));
    const QColor cyanCol = light ? QColor(QStringLiteral("#0369A1")) : QColor(QStringLiteral("#38BDF8"));
    QColor modelInk = m_accent;
    if (light && modelInk.lightnessF() > 0.54) modelInk = modelInk.darker(140);

    if (m_fbDirty) {
        // PASS 1 (writes Z-buffer + Active-Brane Pick Buffer): Matte architectural surface
        rasterizeTerrain(W, H, wEase);

        if (m_pack) {
            const auto braneProf = BranePalette::profileFor(m_modelKey, light);
            const QColor wCol = BranePalette::toQColor(braneProf.wire);
            const QColor glCol = BranePalette::toQColor(braneProf.ghostLower);
            const QColor guCol = BranePalette::toQColor(braneProf.ghostUpper);

            // PASS 1B: Crisp fine hidden-line wireframe hugging the active on-theme cortical surface
            const auto &activeWire = m_steps.empty() ? m_coarseCan : m_coarseAct;
            if (activeWire.size() == kCoarseGrid) {
                const int wireAlpha = braneProf.darkFloor
                                          ? (detailedMesh() ? 132 : 92)
                                          : (detailedMesh() ? 148 : 104);
                rasterizeWireMesh(activeWire, 0.002f, kActiveHScale,
                                  wCol.red(), wCol.green(), wCol.blue(),
                                  wireAlpha, 0.92f, false, 0.025f, W, H, wEase);
            }

            // PASS 2: Lower & Upper Ghost Branes (cap distant background ghosts while dragging for 60 FPS!)
            const bool dragMode = (m_dragging || m_rightDragging);
            std::vector<const GhostLayer *> lowerGhosts;
            std::vector<const GhostLayer *> upperGhosts;
            for (const auto &g : m_activeGhosts) {
                if (g.yOff < 0.f) lowerGhosts.push_back(&g);
                else if (g.yOff > 0.f) upperGhosts.push_back(&g);
            }
            std::sort(lowerGhosts.begin(), lowerGhosts.end(),
                      [](const GhostLayer *a, const GhostLayer *b) { return a->yOff < b->yOff; });
            std::sort(upperGhosts.begin(), upperGhosts.end(),
                      [](const GhostLayer *a, const GhostLayer *b) { return a->yOff < b->yOff; });
            if (dragMode && lowerGhosts.size() > 2) {
                lowerGhosts.erase(lowerGhosts.begin(), lowerGhosts.end() - 2);
            }
            if (dragMode && upperGhosts.size() > 2) {
                upperGhosts.resize(2);
            }

            for (const auto *g : lowerGhosts) {
                const int ga = std::clamp(int(g->alpha * (light ? 0.68f : 0.66f)), 22, 114);
                rasterizeWireMesh(g->coarse, g->yOff, g->hScale,
                                  glCol.red(), glCol.green(), glCol.blue(), ga,
                                  0.92f, true, 0.015f, W, H, wEase);
            }

            // PASS 3: Frozen Continent Canopy Wireframe
            if (m_showWire) {
                rasterizeWireMesh(m_coarseCan, kCanopyYOff, kCanopyHScale,
                                  guCol.red(), guCol.green(), guCol.blue(),
                                  light ? 64 : 56, 0.85f, false, 0.03f, W, H, wEase);
            }

            // PASS 4: Higher Ghost Branes
            for (const auto *g : upperGhosts) {
                const int ga = std::clamp(int(g->alpha * (light ? 0.66f : 0.64f)), 22, 114);
                rasterizeWireMesh(g->coarse, g->yOff, g->hScale,
                                  guCol.red(), guCol.green(), guCol.blue(), ga,
                                  0.92f, false, 0.02f, W, H, wEase);
            }
        }
        m_fbDirty = false;
        if (m_hoverActive && !m_dragging && !m_rightDragging) {
            updateSurfaceHover(/*triggerRepaint=*/false);
        }
    }

    painter->drawImage(0, 0, m_fb);

    // Subtle 10px architectural `+` registration crosshairs in the 4 drafting corners
    {
        painter->setPen(QPen(light ? QColor(20, 20, 22, 48) : QColor(242, 242, 245, 42), 1.0));
        const double m = 12.0, arm = 4.0;
        const QPointF corners[4] = {{m, m}, {W - m, m}, {m, H - m}, {W - m, H - m}};
        for (const QPointF &c : corners) {
            painter->drawLine(QPointF(c.x() - arm, c.y()), QPointF(c.x() + arm, c.y()));
            painter->drawLine(QPointF(c.x(), c.y() - arm), QPointF(c.x(), c.y() + arm));
        }
    }

    if (!m_pack) {
        painter->setPen(inkMuted);
        painter->setFont(QFont("monospace", 11));
        painter->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, m_statusText);
        return;
    }

    painter->setRenderHint(QPainter::Antialiasing, true);
    const auto &pk = *m_pack;
    const int nT = static_cast<int>(m_steps.size());
    const int nL = pk.numTaps;
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, nL - 1));
    const int tCur = nT > 0 ? std::clamp(int(std::floor(m_playT)), 0, nT - 1) : -1;
    const float rawGap = float(m_stackGap);
    const float effGap = (m_fullStack && nL > 8) ? (rawGap * (8.f / float(nL))) : rawGap;

    // PASS 5.0: Clickable Left-Edge Layer Tags on Floating Cortical Wireframe Stack
    m_layerTagHits.clear();
    if (wEase < 0.35f && !m_activeGhosts.empty()) {
        QFont tagFont("monospace", 8, QFont::Bold);
        painter->setFont(tagFont);
        QFontMetrics tfm(tagFont);

        auto drawLayerEdgeTag = [&](int lIdx, float yOff, float hScale, bool isActive, bool isUp, const QString &overrideLbl = {}) {
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(-1.05f, 0.0f, 0.18f, yOff, hScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) return;
            if (sx < 8 || sx > W - 52 || sy < 50 || sy > H - 24) return;

            const QString lbl = !overrideLbl.isEmpty()
                                    ? overrideLbl
                                    : ((lIdx >= 0 && lIdx < pk.tapLabels.size())
                                           ? pk.tapLabels[lIdx]
                                           : QString("L%1").arg(lIdx));
            const double tw = tfm.horizontalAdvance(lbl) + 10.0;
            const QRectF r(std::max(4.0, sx - tw - 4.0), sy - 8.0, tw, 16.0);
            const bool isHov = (!isActive && m_hoveredLayerTag == lIdx);
            const QColor col = isActive ? inkHi
                                        : (isUp ? (light ? QColor("#3B424D") : QColor("#9CA3AF"))
                                                : (light ? QColor("#6E655D") : QColor("#7A7A86")));
            painter->setBrush(isActive ? activeBg : (isHov ? (light ? QColor(218, 217, 210, 245) : QColor(24, 24, 30, 245)) : tagBg));
            painter->setPen(QPen(isActive ? inkHi : (isHov ? inkHi : col), (isActive || isHov) ? 1.2 : 0.9));
            painter->drawRect(r);
            painter->setPen(isActive ? activeFg : (isHov ? inkHi : col));
            painter->drawText(r, Qt::AlignCenter, lbl);
            if (!isActive) m_layerTagHits.push_back(LayerTagHit{r, lIdx});
        };

        for (const auto &g : m_activeGhosts) {
            drawLayerEdgeTag(g.layerIdx, g.yOff, g.hScale, false, g.yOff > 0.f);
        }
        const bool isFractional = std::abs(m_depthT - std::round(m_depthT)) > 0.15;
        const QString activeTag = isFractional ? QString("L%1").arg(m_depthT, 0, 'f', 1) : QString();
        drawLayerEdgeTag(dIdx, 0.f, kActiveHScale, true, false, activeTag);
    }

    // PASS 5A: Optional 20-Domain Continent Labels
    if (m_showDomainLabels && !pk.domains.empty()) {
        QFont domFont("monospace", 8, QFont::Bold);
        painter->setFont(domFont);
        QFontMetrics dfm(domFont);
        std::vector<QRectF> domPlaced;
        domPlaced.reserve(pk.domains.size());
        for (const auto &dm : pk.domains) {
            const float hC = sampleGrid(m_curZCan, dm.lon, dm.lat);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(dm.lon, dm.lat, hC, kCanopyYOff + 0.02f, kCanopyHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.10f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 16 || sx > W - 16 || sy < 56 || sy > H - 48) continue;

            const QString lbl = shortDomainName(dm.name);
            const double tw = dfm.horizontalAdvance(lbl) + 8.0;
            const double th = 13.0;
            const QRectF box(sx - tw * 0.5, sy - th * 0.5, tw, th);
            bool overlaps = false;
            for (const auto &ex : domPlaced) {
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) continue;
            domPlaced.push_back(box);

            painter->setPen(QPen(light ? QColor(20, 20, 22, 60) : QColor(242, 242, 245, 50), 0.8));
            painter->setBrush(tagBg);
            painter->drawRect(box);
            painter->setPen(light ? dm.color.darker(145) : dm.color);
            painter->drawText(box, Qt::AlignCenter, lbl);
        }
    }

    // PASS 5A-bis: Per-Concept 15-NN Layout Fidelity Markers
    if (m_showFidelityOverlay && pk.hasLayoutFidelity &&
        static_cast<int>(pk.layoutFidelity.size()) == pk.numConcepts) {
        const int C = pk.numConcepts;
        const int stride = std::max(1, C / 240);
        for (int i = 0; i < C; i += stride) {
            const float hS = sampleGrid(m_curZAct, pk.lon[i], pk.lat[i]);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(pk.lon[i], pk.lat[i], hS + 0.018f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 8 || sx > W - 8 || sy < 44 || sy > H - 16) continue;
            const QColor fc = fidelityQColor(pk.layoutFidelity[static_cast<std::size_t>(i)]);
            painter->setPen(QPen(inkHi, 0.8));
            painter->setBrush(fc);
            painter->drawRect(QRectF(sx - 2.2, sy - 2.2, 4.4, 4.4));
        }
    }

    // PASS 5A-ter: Operational Sheafbrane Mating Honesty Markers & 3D Sheaf Tear-Vector Quivers
    if (m_showMatingOverlay && pk.hasMatingHonesty &&
        static_cast<int>(pk.matingHonesty.size()) == pk.numConcepts) {
        const int C = pk.numConcepts;
        const int stride = std::max(1, C / 240);
        const int focusHoverId = (m_sidebarHoverId >= 0)
                                     ? m_sidebarHoverId
                                     : (!m_hoverSpikes.empty() ? m_hoverSpikes[0].conceptId : -1);
        for (int i = 0; i < C; i += stride) {
            const float hon = pk.matingHonesty[static_cast<std::size_t>(i)];
            const bool isFocused = (i == focusHoverId);
            const float hS = sampleGrid(m_curZAct, pk.lon[i], pk.lat[i]);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(pk.lon[i], pk.lat[i], hS + 0.024f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 8 || sx > W - 8 || sy < 44 || sy > H - 16) continue;

            const QColor mc = matingHonestyQColor(hon);
            const float tearSeverity = clampf(1.0f - hon, 0.f, 1.f);

            if (pk.hasSheafGhosts && (isFocused || tearSeverity > 0.34f)) {
                const float gLon = pk.sheafGhostLon[static_cast<std::size_t>(i)];
                const float gLat = pk.sheafGhostLat[static_cast<std::size_t>(i)];
                const float hG = sampleGrid(m_curZAct, gLon, gLat);
                float gx, gy, gz, grx, gry, grz, gsx, gsy, gzd;
                mapWorldPos(gLon, gLat, hG + 0.040f, 0.f, kActiveHScale, wEase, gx, gy, gz);
                rotWorld(gx, gy, gz, grx, gry, grz);
                if (!(wEase > 0.55f && grz < -0.05f) &&
                    projectPt(grx, gry, grz, float(W), float(H), wEase, gsx, gsy, gzd)) {
                    const double dx = double(sx - gsx);
                    const double dy = double(sy - gsy);
                    const double slen = std::hypot(dx, dy);
                    if (slen >= 4.5 && slen <= 280.0 && (wEase > 0.5f || std::abs(pk.lon[i] - gLon) < 1.05f)) {
                        QColor arrowCol = isFocused ? QColor(QStringLiteral("#F43F5E")) : mc;
                        arrowCol.setAlpha(isFocused ? 245 : std::clamp(int(105.f + 135.f * tearSeverity), 95, 235));
                        painter->setBrush(Qt::NoBrush);
                        painter->setPen(QPen(arrowCol, isFocused ? 1.5 : 1.0, Qt::DashLine));
                        painter->drawEllipse(QPointF(gsx, gsy), isFocused ? 4.2 : 2.8, isFocused ? 4.2 : 2.8);
                        painter->setPen(QPen(arrowCol, isFocused ? 2.0 : (1.0 + 0.9 * double(tearSeverity)),
                                             Qt::SolidLine, Qt::FlatCap));
                        painter->drawLine(QPointF(gsx, gsy), QPointF(sx, sy));
                        const double ux = dx / slen;
                        const double uy = dy / slen;
                        const double hLen = std::clamp(slen * 0.28, 4.5, 9.0);
                        const double hW = hLen * 0.50;
                        const QPointF tip(sx, sy);
                        painter->drawLine(tip, QPointF(sx - ux * hLen - uy * hW, sy - uy * hLen + ux * hW));
                        painter->drawLine(tip, QPointF(sx - ux * hLen + uy * hW, sy - uy * hLen - ux * hW));
                    }
                }
            }

            const double rad = isFocused ? 4.2 : (C <= 80 ? 3.2 : 2.4);
            painter->setPen(QPen(inkHi, isFocused ? 1.3 : 0.8));
            painter->setBrush(mc);
            painter->drawRect(QRectF(sx - rad, sy - rad, rad * 2.0, rad * 2.0));
        }
    }

    // PASS 5A-CB: 3D Optimal-Transport Control-Brane Flow-Field Quiver Overlay
    if (m_showControlFlow && !m_controlFlowLayers.empty() && m_pack) {
        if (m_controlFlowTapIdx != dIdx || m_controlFlowArrows.empty()) {
            rebuildControlFlowField();
        }
        const float gScale = float(std::clamp(m_controlFlowScale, 0.08, 1.8));
        for (const auto &ar : m_controlFlowArrows) {
            const float len = (0.065f + 0.115f * ar.mag) * std::min(1.35f, 0.55f + gScale);
            const float lon1 = clampf(ar.lon + ar.dLon * len, -0.98f, 0.98f);
            const float lat1 = clampf(ar.lat + ar.dLat * len, -0.96f, 0.96f);
            const float h0 = sampleGrid(m_curZAct, ar.lon, ar.lat) + 0.048f;
            const float h1 = sampleGrid(m_curZAct, lon1, lat1) + 0.048f;
            float wx0, wy0, wz0, rx0, ry0, rz0, sx0, sy0, zd0;
            float wx1, wy1, wz1, rx1, ry1, rz1, sx1, sy1, zd1;
            mapWorldPos(ar.lon, ar.lat, h0, 0.f, kActiveHScale, wEase, wx0, wy0, wz0);
            rotWorld(wx0, wy0, wz0, rx0, ry0, rz0);
            mapWorldPos(lon1, lat1, h1, 0.f, kActiveHScale, wEase, wx1, wy1, wz1);
            rotWorld(wx1, wy1, wz1, rx1, ry1, rz1);
            if (wEase > 0.55f && (rz0 < -0.04f || rz1 < -0.04f)) continue;
            if (!projectPt(rx0, ry0, rz0, float(W), float(H), wEase, sx0, sy0, zd0)) continue;
            if (!projectPt(rx1, ry1, rz1, float(W), float(H), wEase, sx1, sy1, zd1)) continue;
            const double dx = double(sx1 - sx0);
            const double dy = double(sy1 - sy0);
            const double slen = std::hypot(dx, dy);
            if (slen < 5.0 || slen > 140.0) continue;

            // Color encodes drift-gate activation: high-gate correction basins = amber, gentle flow = cyan
            QColor col = (ar.gate > 0.52f) ? amberCol : cyanCol;
            col.setAlpha(std::clamp(int(120.f + 130.f * ar.mag), 90, 245));
            painter->setPen(QPen(col, 1.15 + 0.65 * double(ar.mag), Qt::SolidLine, Qt::FlatCap));
            painter->drawLine(QPointF(sx0, sy0), QPointF(sx1, sy1));

            // Sharp geometric V-arrowhead
            const double ux = dx / slen;
            const double uy = dy / slen;
            const double headLen = std::clamp(slen * 0.34, 4.0, 8.5);
            const double headW = headLen * 0.52;
            const QPointF tip(sx1, sy1);
            const QPointF left(sx1 - ux * headLen - uy * headW, sy1 - uy * headLen + ux * headW);
            const QPointF right(sx1 - ux * headLen + uy * headW, sy1 - uy * headLen - ux * headW);
            painter->drawLine(tip, left);
            painter->drawLine(tip, right);
        }
    }

    // PASS 5B: Model-Ink Token Flight Ribbon + Counterfactual Ghost Fork Ribbon + Beacon
    if (m_showRibbon && nT > 0) {
        if (!m_ghostRibbon.empty() && m_branchStepIdx >= 0 &&
            m_branchStepIdx < static_cast<int>(m_ghostRibbon.size())) {
            bool hasPrevG = false;
            QPointF prevG;
            float prevLonG = 0.f;
            QPointF lastGhostPt;
            bool hasLastG = false;
            QPen ghostPen(light ? QColor(92, 91, 84, 150) : QColor(160, 175, 196, 132), 1.4, Qt::CustomDashLine, Qt::FlatCap);
            ghostPen.setDashPattern({4.0, 3.0});
            for (int gt = m_branchStepIdx; gt < static_cast<int>(m_ghostRibbon.size()); ++gt) {
                const auto &gLayers = m_ghostRibbon[static_cast<std::size_t>(gt)];
                if (dIdx >= static_cast<int>(gLayers.size())) continue;
                const auto &u3 = gLayers[static_cast<std::size_t>(dIdx)];
                float ln, lt;
                unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
                const float hS = sampleGrid(m_curZAct, ln, lt);
                float wx, wy, wz, rx, ry, rz, sx, sy, zd;
                mapWorldPos(ln, lt, hS + 0.035f, 0.f, kActiveHScale, wEase, wx, wy, wz);
                rotWorld(wx, wy, wz, rx, ry, rz);
                if (wEase > 0.55f && rz < -0.05f) { hasPrevG = false; continue; }
                if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrevG = false; continue; }
                const QPointF gp(sx, sy);
                if (hasPrevG && (wEase > 0.5f || std::abs(ln - prevLonG) < 0.95f)) {
                    painter->setPen(ghostPen);
                    painter->drawLine(prevG, gp);
                }
                painter->setPen(Qt::NoPen);
                painter->setBrush(light ? QColor(92, 91, 84, 135) : QColor(160, 175, 196, 120));
                painter->drawRect(QRectF(gp.x() - 1.5, gp.y() - 1.5, 3.0, 3.0));
                prevG = gp;
                prevLonG = ln;
                hasPrevG = true;
                lastGhostPt = gp;
                hasLastG = true;
            }
            if (hasLastG && lastGhostPt.x() > 16 && lastGhostPt.x() < W - 76 &&
                lastGhostPt.y() > 54 && lastGhostPt.y() < H - 30) {
                QFont gf("monospace", 7, QFont::Bold);
                painter->setFont(gf);
                QFontMetrics gfm(gf);
                const QString gLbl = QStringLiteral("ORIG");
                const QRectF gRect(lastGhostPt.x() + 6.0, lastGhostPt.y() - 7.0,
                                   gfm.horizontalAdvance(gLbl) + 8.0, 14.0);
                painter->setBrush(tagBg);
                painter->setPen(QPen(inkMuted, 0.9));
                painter->drawRect(gRect);
                painter->setPen(inkMuted);
                painter->drawText(gRect, Qt::AlignCenter, gLbl);
            }
        }

        const bool hasFork = (!m_ghostRibbon.empty() && m_branchStepIdx >= 0);
        bool hasPrev = false;
        QPointF prevP;
        float prevLon = 0.f;
        for (int t = 0; t <= tCur; ++t) {
            const auto &u3 = m_steps[t].pos3[dIdx];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float hS = sampleGrid(m_curZAct, ln, lt);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hS + 0.04f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) { hasPrev = false; continue; }
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrev = false; continue; }

            const QPointF pp(sx, sy);
            const bool isBranchedSeg = (hasFork && t > m_branchStepIdx);
            if (hasPrev && (wEase > 0.5f || std::abs(ln - prevLon) < 0.95f)) {
                const float age = float(t + 1) / float(tCur + 1);
                QColor col = isBranchedSeg ? cyanCol : modelInk;
                col.setAlpha(int((0.38f + 0.62f * age) * 255.f));
                painter->setPen(QPen(col, (isBranchedSeg ? 1.8 : 1.4) + 1.6 * age, Qt::SolidLine, Qt::FlatCap));
                painter->drawLine(prevP, pp);
            }
            painter->setPen(Qt::NoPen);
            painter->setBrush(isBranchedSeg ? cyanCol : modelInk);
            const double pr = isBranchedSeg ? 2.4 : 1.9;
            painter->drawRect(QRectF(pp.x() - pr, pp.y() - pr, pr * 2.0, pr * 2.0));

            if (hasFork && t == m_branchStepIdx) {
                const QPolygonF dia = {
                    QPointF(pp.x(), pp.y() - 6.0),
                    QPointF(pp.x() + 6.0, pp.y()),
                    QPointF(pp.x(), pp.y() + 6.0),
                    QPointF(pp.x() - 6.0, pp.y())
                };
                painter->setBrush(cyanCol);
                painter->setPen(QPen(inkHi, 1.2));
                painter->drawPolygon(dia);

                QFont ff("monospace", 7, QFont::Bold);
                painter->setFont(ff);
                QFontMetrics ffm(ff);
                const QString fLbl = QString::fromUtf8("⑂ FORK");
                const QRectF fRect(pp.x() + 8.0, pp.y() - 8.0, ffm.horizontalAdvance(fLbl) + 8.0, 15.0);
                painter->setBrush(activeBg);
                painter->setPen(QPen(cyanCol, 1.1));
                painter->drawRect(fRect);
                painter->setPen(activeFg);
                painter->drawText(fRect, Qt::AlignCenter, fLbl);
            }
            prevP = pp;
            prevLon = ln;
            hasPrev = true;
        }

        // Connect to fractional continuous beacon
        float bln, blt;
        unitToLonLat(m_curBeaconU3[0], m_curBeaconU3[1], m_curBeaconU3[2], bln, blt);
        const float bhS = sampleGrid(m_curZAct, bln, blt);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(bln, blt, bhS + 0.06f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF bp(sx, sy);
            const bool beaconBranched = (hasFork && tCur > m_branchStepIdx);
            const QColor bCol = beaconBranched ? cyanCol : modelInk;
            if (hasPrev && (wEase > 0.5f || std::abs(bln - prevLon) < 0.95f)) {
                painter->setPen(QPen(bCol, 2.2, Qt::SolidLine, Qt::FlatCap));
                painter->drawLine(prevP, bp);
            }
            const double pulse = 7.0 + 2.0 * std::sin(m_animSec * 8.0);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(bCol.red(), bCol.green(), bCol.blue(), 190), 1.4));
            painter->drawRect(QRectF(bp.x() - pulse, bp.y() - pulse, pulse * 2.0, pulse * 2.0));
            painter->setBrush(light ? QColor("#ECEBE6") : QColor("#050507"));
            painter->setPen(QPen(bCol, 2.0));
            painter->drawRect(QRectF(bp.x() - 4.0, bp.y() - 4.0, 8.0, 8.0));
        }
    }

    // PASS 5C: 3D Vertical Depth-Evolution Pillar connecting ALL layers
    if (m_showOrbit && tCur >= 0 && nL > 0) {
        struct PillarNode {
            QPointF pt;
            int layer = 0;
            float diff = 0.f;
            float lon = 0.f;
            bool ok = false;
        };
        std::vector<PillarNode> nodes(static_cast<std::size_t>(nL));

        for (int l = 0; l < nL; ++l) {
            const auto &u3 = m_steps[tCur].pos3[static_cast<std::size_t>(l)];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float diff = float(l) - float(m_depthT);
            const float dy = diff * (m_fullStack ? effGap : (std::abs(diff) <= 1.05f ? rawGap : rawGap * 0.72f));
            float hUse = 0.48f;
            float hsUse = kGhostHScale;
            if (l == dIdx) {
                hUse = sampleGrid(m_curZAct, ln, lt) + 0.05f;
                hsUse = kActiveHScale;
            } else {
                for (const auto &g : m_activeGhosts) {
                    if (g.layerIdx == l) {
                        hUse = sampleCoarseGrid(g.coarse, ln, lt) + 0.04f;
                        break;
                    }
                }
            }
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hUse, dy, hsUse, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if ((wEase > 0.55f && rz < -0.10f) ||
                !projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
                continue;
            }
            nodes[static_cast<std::size_t>(l)] = PillarNode{QPointF(sx, sy), l, diff, ln, true};
        }

        const QColor spineCol = light ? QColor("#9D174D") : QColor("#F472B6");
        QPen dashPen(spineCol, 1.8, Qt::CustomDashLine, Qt::FlatCap);
        dashPen.setDashPattern({4.0, 3.0});
        for (int l = 1; l < nL; ++l) {
            const auto &a = nodes[static_cast<std::size_t>(l - 1)];
            const auto &b = nodes[static_cast<std::size_t>(l)];
            if (!a.ok || !b.ok) continue;
            if (wEase <= 0.5f && std::abs(a.lon - b.lon) >= 0.95f) continue;
            painter->setPen(dashPen);
            painter->drawLine(a.pt, b.pt);
        }

        for (const auto &nd : nodes) {
            if (!nd.ok) continue;
            const bool isCur = (nd.layer == dIdx);
            const bool isUp = (float(nd.layer) > float(m_depthT));
            if (isCur) {
                painter->setBrush(amberCol);
                painter->setPen(QPen(inkHi, 1.4));
                painter->drawRect(QRectF(nd.pt.x() - 4.0, nd.pt.y() - 4.0, 8.0, 8.0));
            } else {
                painter->setPen(Qt::NoPen);
                painter->setBrush(isUp ? cyanCol : spineCol);
                painter->drawRect(QRectF(nd.pt.x() - 2.6, nd.pt.y() - 2.6, 5.2, 5.2));
            }

            if (isCur || (!m_fullStack && std::abs(nd.diff) <= 1.05f) || (m_fullStack && (nd.layer == 0 || nd.layer == nL - 1))) {
                QFont nf("monospace", isCur ? 9 : 8, isCur ? QFont::Bold : QFont::DemiBold);
                painter->setFont(nf);
                const QString lbl = (nd.layer < pk.tapLabels.size())
                                        ? pk.tapLabels[nd.layer]
                                        : QString("L%1").arg(nd.layer);
                const QColor badgeCol = isCur ? activeFg : (isUp ? cyanCol : spineCol);
                QFontMetrics nfm(nf);
                const QRectF bRect(nd.pt.x() + 7.0, nd.pt.y() - 7.0, nfm.horizontalAdvance(lbl) + 8.0, 14.0);
                painter->setPen(QPen(isCur ? inkHi : badgeCol, 0.9));
                painter->setBrush(isCur ? activeBg : tagBg);
                painter->drawRect(bRect);
                painter->setPen(badgeCol);
                painter->drawText(bRect, Qt::AlignCenter, lbl);
            }
        }
    }

    // PASS 5D: Optional Static Top-5 Peak Callout Badges
    std::vector<QRectF> placed;
    bool hasPinnedProj = false;
    QPointF pinnedPt;
    QRectF pinnedBox;
    QString pinnedTag;
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < pk.numConcepts) {
        const int pid = m_pinnedConceptId;
        const float hA = sampleGrid(m_curZAct, pk.lon[pid], pk.lat[pid]);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(pk.lon[pid], pk.lat[pid], hA + 0.06f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) &&
            projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            pinnedPt = QPointF(sx, sy);
            QFont pf("monospace", 9, QFont::Bold);
            QFontMetrics pfm(pf);
            pinnedTag = QString::fromUtf8("★ ") + pk.concepts[pid].name.left(28);
            pinnedBox = QRectF(sx + 13.0, sy - 9.0, pfm.horizontalAdvance(pinnedTag) + 12.0, 18.0);
            placed.push_back(pinnedBox);
            hasPinnedProj = true;
        }
    }

    const bool spotlight = !detailedMesh() && !m_showPeakLabels && m_pinnedConceptId < 0 &&
                           !m_hoverSurfaceValid && m_sidebarHoverId < 0 && m_sculptPins.empty() &&
                           m_causalNodes.empty();
    const bool suppressAtlasPeaks = (m_showSuperSelfieLabels && !m_superSelfiePins.empty());
    if (!suppressAtlasPeaks && (m_showPeakLabels || spotlight) && !m_top10.empty()) {
        QFont lblFont("monospace", 8, QFont::DemiBold);
        painter->setFont(lblFont);
        QFontMetrics fm(lblFont);

        for (int rank = 0; rank < std::min(spotlight ? 1 : 5, static_cast<int>(m_top10.size())); ++rank) {
            const int id = m_top10[rank];
            const float hS = sampleGrid(m_curZAct, pk.lon[id], pk.lat[id]);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(pk.lon[id], pk.lat[id], hS + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < 0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (spotlight) {
                drawPeakCallout(painter, {sx, sy}, pk.concepts[id].name, m_rawSims[id], modelInk);
                break;
            }

            QColor pinCol = rank == 0 ? modelInk : inkHi;
            const int di = pk.concepts[id].domainIdx;
            if (di >= 0 && std::size_t(di) < pk.domains.size()) {
                pinCol = pk.domains[static_cast<std::size_t>(di)].color;
                if (light && pinCol.lightnessF() > 0.52) pinCol = pinCol.darker(145);
            }
            painter->setPen(QPen(pinCol, 1.4));
            painter->setBrush(tagBg);
            const double sr = rank == 0 ? 3.8 : 2.8;
            painter->drawRect(QRectF(sx - sr, sy - sr, sr * 2.0, sr * 2.0));

            if (sx < 14 || sx > W - 150 || sy < 54 || sy > H - 46) continue;
            const QString txt = pk.concepts[id].name.left(24);
            const double tw = fm.horizontalAdvance(txt) + 10.0;
            const double th = 16.0;
            const double yOffsets[3] = {-8.0, -26.0, 10.0};
            QRectF chosen;
            bool okPlace = false;
            for (double yo : yOffsets) {
                const QRectF cand(sx + 8.0, sy + yo, tw, th);
                bool overlaps = false;
                for (const auto &ex : placed) {
                    if (cand.adjusted(-4, -3, 4, 3).intersects(ex)) {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps) {
                    chosen = cand;
                    okPlace = true;
                    break;
                }
            }
            if (!okPlace) continue;
            placed.push_back(chosen);

            painter->setBrush(tagBg);
            painter->setPen(QPen(rank == 0 ? inkHi : pinCol, rank == 0 ? 1.2 : 0.9));
            painter->drawRect(chosen);
            painter->setPen(inkHi);
            painter->drawText(chosen.adjusted(5, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, txt);
        }
    }

    // PASS 5E: Search-Pinned ★ Concept Beacon
    if (hasPinnedProj) {
        const double ringR = 8.5 + 1.8 * std::sin(m_animSec * 6.5);
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(modelInk, 1.6));
        painter->drawRect(QRectF(pinnedPt.x() - ringR, pinnedPt.y() - ringR, ringR * 2.0, ringR * 2.0));
        painter->setBrush(modelInk);
        painter->setPen(Qt::NoPen);
        painter->drawRect(QRectF(pinnedPt.x() - 3.2, pinnedPt.y() - 3.2, 6.4, 6.4));

        QFont pf("monospace", 9, QFont::Bold);
        painter->setFont(pf);
        painter->setBrush(activeBg);
        painter->setPen(QPen(modelInk, 1.2));
        painter->drawRect(pinnedBox);
        painter->setPen(activeFg);
        painter->drawText(pinnedBox, Qt::AlignCenter, pinnedTag);
    }

    // PASS 5E-bis: Interactive 3D Concept Sculpt & Lock Drag Handles
    drawSculptHandles(painter, W, H, wEase);

    // PASS 5E-ter: 3D Thought Chain Causal Arc Overlay
    drawCausalOverlay(painter, W, H, wEase);

    // PASS 5F: Hover-to-Focus Active Brane Spike Inspector
    if (m_sidebarHoverId >= 0 && m_sidebarHoverId < pk.numConcepts) {
        const int sid = m_sidebarHoverId;
        const float hPeak = sampleGrid(m_curZAct, pk.lon[sid], pk.lat[sid]);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(pk.lon[sid], pk.lat[sid], hPeak + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.10f) &&
            projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            const double pulseR = 9.0 + 2.0 * std::sin(m_animSec * 7.5);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(cyanCol, 1.6));
            painter->drawRect(QRectF(pt.x() - pulseR, pt.y() - pulseR, pulseR * 2.0, pulseR * 2.0));
            painter->setBrush(tagBg);
            painter->setPen(QPen(cyanCol, 1.8));
            painter->drawRect(QRectF(pt.x() - 4.0, pt.y() - 4.0, 8.0, 8.0));

            drawFocusInspectorCard(painter, W, H, pt, sid, {}, hPeak, false);
        }
    } else if (m_hoverSurfaceValid && !m_hoverSpikes.empty()) {
        float wx, wy, wz, rx, ry, rz, hxScr, hyScr, hzd;
        mapWorldPos(m_hoverLon, m_hoverLat, m_hoverH + 0.015f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        const bool hasHitScr = projectPt(rx, ry, rz, float(W), float(H), wEase, hxScr, hyScr, hzd);
        const QPointF hitPt = hasHitScr ? QPointF(hxScr, hyScr) : m_hoverPos;

        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(inkHi, 1.1));
        painter->drawRect(QRectF(hitPt.x() - 5.5, hitPt.y() - 5.5, 11.0, 11.0));
        painter->setPen(Qt::NoPen);
        painter->setBrush(inkHi);
        painter->drawRect(QRectF(hitPt.x() - 1.5, hitPt.y() - 1.5, 3.0, 3.0));

        QPointF peak0Pt = hitPt;
        const int cid0 = m_hoverSpikes[0].conceptId;
        for (int k = static_cast<int>(m_hoverSpikes.size()) - 1; k >= 0; --k) {
            const int cid = m_hoverSpikes[static_cast<std::size_t>(k)].conceptId;
            const float hC = sampleGrid(m_curZAct, pk.lon[cid], pk.lat[cid]);
            float cwx, cwy, cwz, crx, cry, crz, csx, csy, czd;
            mapWorldPos(pk.lon[cid], pk.lat[cid], hC + 0.025f, 0.f, kActiveHScale, wEase, cwx, cwy, cwz);
            rotWorld(cwx, cwy, cwz, crx, cry, crz);
            if (!projectPt(crx, cry, crz, float(W), float(H), wEase, csx, csy, czd)) continue;

            const QPointF cpt(csx, csy);
            if (k == 0) {
                peak0Pt = cpt;
                const double dist = std::hypot(cpt.x() - hitPt.x(), cpt.y() - hitPt.y());
                if (dist > 6.0 && dist < 160.0) {
                    QPen leadPen(inkHi, 1.1, Qt::DashLine);
                    painter->setPen(leadPen);
                    painter->drawLine(hitPt, cpt);
                }
                const double ringR = 8.5 + 1.8 * std::sin(m_animSec * 7.5);
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(modelInk, 1.6));
                painter->drawRect(QRectF(cpt.x() - ringR, cpt.y() - ringR, ringR * 2.0, ringR * 2.0));
                painter->setBrush(tagBg);
                painter->setPen(QPen(modelInk, 1.8));
                painter->drawRect(QRectF(cpt.x() - 3.8, cpt.y() - 3.8, 7.6, 7.6));
            } else {
                painter->setPen(QPen(inkMuted, 0.9));
                painter->setBrush(tagBg);
                painter->drawRect(QRectF(cpt.x() - 2.2, cpt.y() - 2.2, 4.4, 4.4));
            }
        }

        drawFocusInspectorCard(painter, W, H, peak0Pt, cid0, m_hoverSpikes,
                               std::max(m_hoverH, m_hoverSpikes[0].height), true);
    }

    // PASS 7: 3D Numbered SelfIE Probe Pins anchored on the active brane surface
    if (!probes()->markers().empty()) {
        int probeNum = 0;
        QFont pf(QStringLiteral("monospace"), 9, QFont::Bold);
        painter->setFont(pf);
        for (const auto &mark : probes()->markers()) {
            ++probeNum;
            const float plon = float(mark.location.x());
            const float plat = float(mark.location.y());
            const float hS = sampleGrid(m_curZAct, plon, plat);
            float wx0, wy0, wz0, rx0, ry0, rz0, sx0, sy0, zd0;
            mapWorldPos(plon, plat, hS + 0.01f, 0.f, kActiveHScale, wEase, wx0, wy0, wz0);
            rotWorld(wx0, wy0, wz0, rx0, ry0, rz0);
            if ((wEase > 0.55f && rz0 < -0.05f) ||
                !projectPt(rx0, ry0, rz0, float(W), float(H), wEase, sx0, sy0, zd0))
                continue;
            const QPointF basePt(sx0, sy0);
            const QPointF headPt(sx0, sy0 - 26.0);
            painter->setPen(QPen(inkHi, 2.8, Qt::SolidLine, Qt::FlatCap));
            painter->drawLine(basePt, headPt);
            painter->setPen(QPen(modelInk, 1.5, Qt::SolidLine, Qt::FlatCap));
            painter->drawLine(basePt, headPt);
            painter->setBrush(modelInk);
            painter->setPen(QPen(inkHi, 1.0));
            painter->drawRect(QRectF(basePt.x() - 2.6, basePt.y() - 2.6, 5.2, 5.2));
            const QRectF badge(headPt.x() - 10.0, headPt.y() - 10.0, 20.0, 20.0);
            painter->setBrush(modelInk);
            painter->setPen(QPen(inkHi, 1.2));
            painter->drawRect(badge);
            painter->setPen(QColor(light ? QStringLiteral("#F2F1EC") : QStringLiteral("#050507")));
            painter->drawText(badge, Qt::AlignCenter, QString::number(probeNum));
        }
    }

    // PASS 8: Atlas-Free Concept Scan & Click-to-Mine labels (guarantees every peak & mined pin is labeled)
    if (m_showSuperSelfieLabels && !m_superSelfiePins.empty()) {
        QFont sf(QStringLiteral("monospace"), 9, QFont::Bold);
        painter->setFont(sf);
        const QFontMetrics sfm(sf);
        const QColor simdAccent(QStringLiteral("#F59E0B"));
        const QColor simdBg = light ? QColor(255, 251, 235, 232) : QColor(14, 17, 26, 224);
        const QColor simdInk = light ? QColor(QStringLiteral("#18181B")) : QColor(QStringLiteral("#FEF3C7"));
        const QColor minedAccent(QStringLiteral("#22D3EE"));
        const QColor minedBg = light ? QColor(236, 254, 255, 238) : QColor(8, 22, 32, 234);
        const QColor minedInk = light ? QColor(QStringLiteral("#0E7490")) : QColor(QStringLiteral("#ECFEFF"));

        std::vector<QRectF> placed;
        QSet<QString> placedLabels;
        std::vector<std::pair<float, int>> order;
        order.reserve(m_superSelfiePins.size());
        for (int i = 0; i < static_cast<int>(m_superSelfiePins.size()); ++i) {
            const auto &p = m_superSelfiePins[static_cast<std::size_t>(i)];
            const float prio = (p.isUserMined ? 100.f : 0.f) +
                               (p.isPeak ? 20.f : 0.f) +
                               p.height + p.confidence * 0.5f;
            order.push_back({prio, i});
        }
        std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) { return a.first > b.first; });

        for (const auto &[prio, idx] : order) {
            (void)prio;
            const auto &pin = m_superSelfiePins[static_cast<std::size_t>(idx)];
            if (pin.label.isEmpty()) continue;
            const QString lblKey = pin.label.trimmed().toLower();
            if (!pin.isUserMined && placedLabels.contains(lblKey)) continue;
            const float hS = sampleGrid(m_curZAct, pin.lon, pin.lat);
            float wx0, wy0, wz0, rx0, ry0, rz0, sx0, sy0, zd0;
            mapWorldPos(pin.lon, pin.lat, hS + 0.015f, 0.f, kActiveHScale, wEase, wx0, wy0, wz0);
            rotWorld(wx0, wy0, wz0, rx0, ry0, rz0);
            if ((wEase > 0.55f && rz0 < -0.05f) ||
                !projectPt(rx0, ry0, rz0, float(W), float(H), wEase, sx0, sy0, zd0)) {
                continue;
            }
            const QPointF basePt(sx0, sy0);
            const QString txt = pin.label.left(24);
            const int tw = sfm.horizontalAdvance(txt) + 10;
            const int th = sfm.height() + 4;

            // 8 staggered leader-line candidate positions so clustered peaks all receive crisp labels
            struct OffsetCand { double dx; double dy; };
            const OffsetCand offsets[] = {
                {0.0, -18.0},
                {double(tw) * 0.42 + 8.0, -24.0},
                {-double(tw) * 0.42 - 8.0, -24.0},
                {0.0, -38.0},
                {double(tw) * 0.50 + 12.0, -40.0},
                {-double(tw) * 0.50 - 12.0, -40.0},
                {0.0, 20.0},
                {double(tw) * 0.55 + 10.0, 0.0},
                {0.0, -56.0},
                {-double(tw) * 0.55 - 10.0, 0.0}
            };
            const int maxCands = (pin.isPeak || pin.isUserMined) ? 10 : 6;
            QRectF bestBox;
            QPointF bestTip(sx0, sy0 - 18.0);
            bool foundSlot = false;
            for (int oi = 0; oi < maxCands; ++oi) {
                const QPointF tip(sx0 + offsets[oi].dx, sy0 + offsets[oi].dy);
                const double by = (offsets[oi].dy >= 0.0) ? tip.y() : (tip.y() - th);
                QRectF cand(tip.x() - tw * 0.5, by, tw, th);
                if (cand.left() < 8.0) cand.moveLeft(8.0);
                if (cand.right() > W - 8.0) cand.moveRight(W - 8.0);
                if (cand.top() < 8.0) cand.moveTop(8.0);
                if (cand.bottom() > H - 8.0) cand.moveBottom(H - 8.0);
                bool collides = false;
                for (const auto &pb : placed) {
                    if (pb.adjusted(-3, -2, 3, 2).intersects(cand)) { collides = true; break; }
                }
                if (!collides) {
                    bestBox = cand;
                    bestTip = QPointF(std::clamp(tip.x(), cand.left() + 4.0, cand.right() - 4.0),
                                      (offsets[oi].dy >= 0.0) ? cand.top() : cand.bottom());
                    foundSlot = true;
                    break;
                }
            }
            if (!foundSlot) {
                // Guarantee every user-mined pin and prominent peak still shows a badge even in dense clusters
                if (!pin.isUserMined && !pin.isPeak) continue;
                QRectF cand(sx0 - tw * 0.5, sy0 - 20.0 - th, tw, th);
                if (cand.left() < 8.0) cand.moveLeft(8.0);
                if (cand.right() > W - 8.0) cand.moveRight(W - 8.0);
                if (cand.top() < 8.0) cand.moveTop(8.0);
                if (cand.bottom() > H - 8.0) cand.moveBottom(H - 8.0);
                bestBox = cand;
                bestTip = QPointF(std::clamp(double(sx0), cand.left() + 4.0, cand.right() - 4.0), cand.bottom());
            }
            placed.push_back(bestBox);
            placedLabels.insert(lblKey);

            const QColor &accent = pin.isUserMined ? minedAccent : simdAccent;
            const QColor &bg = pin.isUserMined ? minedBg : simdBg;
            const QColor &ink = pin.isUserMined ? minedInk : simdInk;

            painter->setPen(QPen(accent, pin.isUserMined ? 1.6 : 1.3));
            painter->drawLine(basePt, bestTip);
            painter->setBrush(accent);
            painter->drawRect(QRectF(basePt.x() - 2.4, basePt.y() - 2.4, 4.8, 4.8));
            if (pin.isUserMined) {
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(accent, 1.0));
                painter->drawRect(QRectF(basePt.x() - 4.5, basePt.y() - 4.5, 9.0, 9.0));
            }
            painter->setBrush(bg);
            painter->setPen(QPen(accent, pin.isUserMined ? 1.4 : 1.2));
            painter->drawRect(bestBox);
            painter->setPen(ink);
            painter->drawText(bestBox.adjusted(5, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, txt);
        }
    }
}

void AutobraneFlightItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverActive = true;
    m_hoverPos = event->position();
    updateSurfaceHover();
}

void AutobraneFlightItem::hoverLeaveEvent(QHoverEvent *) {
    m_hoverActive = false;
    m_peakDwellTimer.stop();
    m_dwellTargetKey.clear();
    m_activePeakKey.clear();
    m_hoveredLayerTag = -1;
    m_hoveredPinIdx = -1;
    m_hoverSurfaceValid = false;
    m_hoverSpikes.clear();
    m_hoverConcepts.clear();
    if (m_draggingPinIdx < 0) setCursor(Qt::ArrowCursor);
    if (!m_hoverText.isEmpty()) {
        m_hoverText.clear();
    }
    emit hoverChanged();
    update();
}

void AutobraneFlightItem::mousePressEvent(QMouseEvent *event) {
    m_pressPos = event->position();
    m_lastMouse = event->position();
    m_dragMoved = false;
    if (event->button() == Qt::LeftButton) {
        const int hitPin = hitTestSculptHandle(event->position());
        if (hitPin >= 0 && hitPin < static_cast<int>(m_sculptPins.size())) {
            m_draggingPinIdx = hitPin;
            m_hoveredPinIdx = hitPin;
            m_dragPinStartStrength = double(m_sculptPins[static_cast<std::size_t>(hitPin)].strength);
            m_sculptPreviewActive = true;
            setCursor(Qt::SizeVerCursor);
            update();
            return;
        }
        m_dragging = true;
    } else if (event->button() == Qt::RightButton) {
        m_rightDragging = true;
    }
}

void AutobraneFlightItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_draggingPinIdx >= 0 && m_draggingPinIdx < static_cast<int>(m_sculptPins.size())) {
        const QPointF cur = event->position();
        m_lastMouse = cur;
        if ((cur - m_pressPos).manhattanLength() > 3.0) {
            m_dragMoved = true;
        }
        // Drag UP -> stronger excitation (+); drag DOWN -> stronger directional ablation (-)
        const double dy = m_pressPos.y() - cur.y();
        double nextStr = std::clamp(m_dragPinStartStrength + dy * 0.015, kSculptMinStrength, kSculptMaxStrength);
        if (std::abs(nextStr) < 0.06) nextStr = 0.0;
        auto &pin = m_sculptPins[static_cast<std::size_t>(m_draggingPinIdx)];
        if (std::abs(double(pin.strength) - nextStr) > 1e-3) {
            pin.strength = float(nextStr);
            m_sculptPreviewActive = true;
            m_hoverText = QString("Sculpting %1: %2%3%4")
                              .arg(pin.label, pin.strength >= 0.f ? "+" : "")
                              .arg(pin.strength, 0, 'f', 1)
                              .arg(pin.strength < -0.04f ? QStringLiteral(" (ablate ⊘)")
                                                         : (pin.strength > 0.04f ? QStringLiteral(" (excite ▲)")
                                                                                 : QStringLiteral(" (neutral)")));
            syncFrame(false);
            emit hoverChanged();
            emit sculptPinStrengthChanged(pin.id, double(pin.strength));
            update();
        }
        return;
    }

    if (!m_dragging && !m_rightDragging) return;
    const QPointF cur = event->position();
    const QPointF delta = cur - m_lastMouse;
    m_lastMouse = cur;
    if ((cur - m_pressPos).manhattanLength() > 4.0) {
        m_dragMoved = true;
    }
    if (m_dragging) {
        m_yaw -= delta.x() * 0.007;
        const double minP = m_wrapAmt > 0.3 ? -1.45 : -0.35;
        m_pitch = std::clamp(m_pitch + delta.y() * 0.007, minP, 1.53);
    } else if (m_rightDragging) {
        const double factor = std::exp(-delta.y() * 0.006);
        m_zoom = std::clamp(m_zoom * factor, 0.45, 2.8);
    }
    m_fbDirty = true;
    update();
}

void AutobraneFlightItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        if (m_draggingPinIdx >= 0) {
            const int pinIdx = m_draggingPinIdx;
            m_draggingPinIdx = -1;
            const bool wasLocked = (pinIdx < static_cast<int>(m_sculptPins.size()) &&
                                    m_sculptPins[static_cast<std::size_t>(pinIdx)].locked);
            if (wasLocked) {
                syncSculptLocksToServer(/*forceClear=*/lockedPinCount() == 0);
            }
            if (m_hoverActive) {
                m_hoverPos = event->position();
                updateSurfaceHover();
            } else {
                setCursor(Qt::ArrowCursor);
                update();
            }
            return;
        }
        const bool wasDragged = m_dragging && m_dragMoved;
        const bool wasClick = m_dragging && !m_dragMoved;
        m_dragging = false;
        if (wasDragged) {
            m_fbDirty = true;
            update(); // Restore full 120x60 surface, full ghost stack & pixel-exact pick buffer
        }
        if (wasClick) {
            // 1. Click on a floating Full Stack layer tag -> jump smoothly to that layer
            for (const auto &lt : m_layerTagHits) {
                if (lt.rect.adjusted(-3, -2, 3, 2).contains(event->position())) {
                    setDepthT(double(lt.layerIdx));
                    return;
                }
            }
            // 1b. Interactive Click-to-Mine: click anywhere on the 3D brane to lift & pin a new native concept
            if (m_hoverSurfaceValid && m_clickToMine) {
                mineAtLonLat(m_hoverLon, m_hoverLat, m_clickMineMode);
                return;
            }
            // 2. SelfIE probe drop: active SelfIE mode OR Alt+Click anywhere on the 3D brane
            if (m_hoverSurfaceValid && (probing() || (event->modifiers() & Qt::AltModifier))) {
                if (!probing()) setProbing(true);
                captureProbe(-1, QPointF(m_hoverLon, m_hoverLat));
                return;
            }
            // 3. Click on a hovered active-brane spike -> Shift+Click drops 3D sculpt handle; plain click pins ★ beacon
            if (m_hoverSurfaceValid && !m_hoverSpikes.empty()) {
                const int cid = m_hoverSpikes[0].conceptId;
                if (event->modifiers() & Qt::ShiftModifier) {
                    addSculptPinFromConcept(cid, 1.0);
                    return;
                }
                const float localPeakH = std::max(m_hoverH, m_hoverSpikes[0].height);
                if (m_pack && !m_steps.empty() && m_selfIeEnabled && !m_decodeEndpoint.isEmpty() &&
                    localPeakH >= kSelfIeSpikeThreshold) {
                    const int stepIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
                    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, m_pack->numTaps - 1));
                    schedulePeakDecode(stepIdx, dIdx, cid, localPeakH, m_hoverSpikes, /*immediate=*/true);
                }
                setPinnedConceptId(m_pinnedConceptId == cid ? -1 : cid);
                return;
            }
        }
        if (m_hoverActive) updateSurfaceHover();
    } else if (event->button() == Qt::RightButton) {
        const bool wasDragged = m_rightDragging && m_dragMoved;
        m_rightDragging = false;
        if (wasDragged) {
            m_fbDirty = true;
            update();
        }
        if (m_hoverActive) updateSurfaceHover();
    }
}

void AutobraneFlightItem::wheelEvent(QWheelEvent *event) {
    const double dy = double(event->angleDelta().y());
    if (std::abs(dy) < 1e-3) return;
    const bool ctrl = (event->modifiers() & Qt::ControlModifier) != 0;
    const bool shift = (event->modifiers() & Qt::ShiftModifier) != 0;

    // In Full Stack mode (or with Shift held), mouse wheel scrolls smoothly through the cortical layers!
    if (((m_fullStack && !ctrl) || shift) && numTaps() > 1) {
        const double notches = dy / 120.0;
        stepDepth(notches * 0.35);
        event->accept();
        return;
    }

    const double factor = dy > 0 ? 1.09 : 0.92;
    m_zoom = std::clamp(m_zoom * factor, 0.45, 2.8);
    m_fbDirty = true;
    update();
    event->accept();
}

FlightCanvas::Frame AutobraneFlightItem::readoutFrame() const {
    Frame f;
    f.accent = m_accent;
    f.ground = m_bgColor;
    f.modelKey = m_modelKey;
    f.context = (m_hasPreviewSteps ? tr("Preview  ·  ") : QString()) + m_stepLabel;
    if (!m_pack || m_steps.empty() || m_top10.empty()) return f;
    f.selected = m_sidebarHoverId >= 0 ? m_sidebarHoverId : m_pinnedConceptId;
    f.nx = kNLon;
    f.ny = kNLat;
    f.terrain = m_curZAct;
    const auto &pk = *m_pack;
    auto add = [&](int id, QColor color) {
        f.rows.push_back({id, pk.concepts[id].name, {pk.lon[id], pk.lat[id]}, color, m_rawSims[id], {}});
    };
    for (const auto &v : m_topConcepts) {
        const auto m = v.toMap();
        add(m["id"].toInt(), QColor(m["color"].toString()));
    }
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < pk.numConcepts &&
        std::find(m_top10.begin(), m_top10.end(), m_pinnedConceptId) == m_top10.end())
        add(m_pinnedConceptId, f.accent);

    if (displayMode() == "map") {
        if (m_sculptPreviewActive) f.context += tr("  ·  Sculpt preview");
        return f;
    }
    if (m_sculptPreviewActive && !m_sculptPins.empty()) f.context += tr("  ·  Scores before sculpting");
    f.activeColumn = m_depthT;
    const auto labels = tapLabels();
    for (int d = 0; d < numTaps(); ++d) {
        std::vector<float> z;
        sampleZ(m_playT, d, z);
        f.addColumn({labels.value(d, QString("D%1").arg(d)), {}, {}, {}}, z, pk.uXeno, pk.kDim);
    }
    return f;
}

void AutobraneFlightItem::captureProbe(int id, QPointF location) {
    if (!m_pack || m_pack->numConcepts <= 0) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int K = pk.kDim;
    auto at = [&](int i) { return QPointF(pk.lon[static_cast<std::size_t>(i)], pk.lat[static_cast<std::size_t>(i)]); };

    std::vector<LocalSpikeHit> cluster;
    std::vector<float> zTarget(static_cast<std::size_t>(K), 0.f);
    QString pointName;
    QPointF pointLoc = location;
    QString keyTag;
    int primaryId = id;

    if (id >= 0 && id < C) {
        pointLoc = at(id);
        pointName = pk.concepts[static_cast<std::size_t>(id)].name;
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(id) * K;
        std::copy_n(u, K, zTarget.data());
        cluster.push_back(LocalSpikeHit{id, 1.f, 1.f, 1.f});
        keyTag = QString::number(id);
    } else {
        // True continuous arbitrary-point interpolation on the atlas sphere (no forced snapping!)
        const float lonR = float(location.x()) * kPi;
        const float latR = float(location.y()) * kLatScale;
        const float cl = std::cos(latR);
        const float hx = cl * std::cos(lonR);
        const float hy = cl * std::sin(lonR);
        const float hz = std::sin(latR);

        constexpr int kInterpN = 6;
        int bestIds[kInterpN];
        float bestDots[kInterpN];
        int nBest = 0;
        const float *u3 = pk.cU3.data();
        for (int i = 0; i < C; ++i) {
            const float d = hx * u3[i * 3 + 0] + hy * u3[i * 3 + 1] + hz * u3[i * 3 + 2];
            if (nBest < kInterpN || d > bestDots[nBest - 1]) {
                int pos = std::min(nBest, kInterpN - 1);
                if (nBest < kInterpN) ++nBest;
                while (pos > 0 && d > bestDots[pos - 1]) {
                    bestDots[pos] = bestDots[pos - 1];
                    bestIds[pos] = bestIds[pos - 1];
                    --pos;
                }
                bestDots[pos] = d;
                bestIds[pos] = i;
            }
        }
        if (nBest == 0) return;
        primaryId = bestIds[0];
        const float closestAng = std::acos(clampf(bestDots[0], -1.f, 1.f));
        const float sigma = std::max(0.06f, closestAng * 1.6f);
        const float invTwoSig2 = 1.f / std::max(1e-5f, sigma * sigma);
        for (int m = 0; m < nBest; ++m) {
            const int cid = bestIds[m];
            const float w = std::exp((bestDots[m] - 1.f) * invTwoSig2);
            cluster.push_back(LocalSpikeHit{cid, bestDots[m], w, 1.f});
            const float *u = pk.uXeno.data() + static_cast<std::size_t>(cid) * K;
            for (int k = 0; k < K; ++k) zTarget[static_cast<std::size_t>(k)] += w * u[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < K; ++k) zSq += zTarget[static_cast<std::size_t>(k)] * zTarget[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < K; ++k) zTarget[static_cast<std::size_t>(k)] *= invZ;

        if (closestAng < 0.018f) {
            pointName = pk.concepts[static_cast<std::size_t>(primaryId)].name;
        } else {
            pointName = tr("Point (%1, %2) · near %3")
                            .arg(location.x(), 0, 'f', 2)
                            .arg(location.y(), 0, 'f', 2)
                            .arg(pk.concepts[static_cast<std::size_t>(primaryId)].name);
        }
        keyTag = QString("pt:%1:%2").arg(qRound(location.x() * 200.0)).arg(qRound(location.y() * 200.0));
    }

    const bool hasLiveSteps = !m_steps.empty() && !m_hasPreviewSteps;
    const int step = m_steps.empty() ? 0 : std::clamp(qRound(m_playT), 0, int(m_steps.size()) - 1);
    const int depth = std::clamp(qRound(m_depthT), 0, std::max(0, pk.numTaps - 1));
    SelfieComparison::Point p;
    p.id = primaryId;
    p.location = pointLoc;
    p.name = pointName;
    p.context = hasLiveSteps ? m_stepLabel : tr("Atlas coordinate · %1").arg(tapLabels().value(depth));
    p.key = QString("%1/%2/%3").arg(keyTag).arg(hasLiveSteps ? m_steps[step].seq : -1).arg(depth);

    SelfieComparison::Reading r;
    r.name = r.model = m_modelKey;
    r.token = hasLiveSteps ? m_steps[step].tokText : tr("Atlas point");
    r.depth = tapLabels().value(depth);
    r.block = depth < int(pk.tapBlocks.size()) ? pk.tapBlocks[depth] : depth;

    if (m_isPreviewAtlas || m_modelKey.isEmpty()) {
        r.error = tr("Open a fitted pack to run SelfIE");
    } else {
        if (hasLiveSteps) {
            std::vector<float> z;
            sampleZ(step, depth, z);
            r.cosine = std::inner_product(z.begin(), z.end(), zTarget.begin(), 0.);
        } else {
            r.conceptOnly = true;
            r.cosine = 1.0;
        }
        bool bridged = false;
        const auto residual = buildPeakResidualVector(step, depth, true, cluster, &bridged);
        if (bridged) r.depth += tr(" · via %1").arg(tapLabels().value(semanticAnchorTap()));
        if (residual.size() != size_t(pk.hiddenDim) ||
            !std::all_of(residual.begin(), residual.end(), [](float v) { return std::isfinite(v); }))
            r.error = tr("No residual at this depth");
        else
            r.residual = QByteArray(reinterpret_cast<const char *>(residual.data()), 4 * pk.hiddenDim);
    }
    p.readings.push_back(std::move(r));
    probes()->add(std::move(p));
}

// ── Individual Concept Viewer & Whole-Field SIMD Super-SelfIE Helpers ────────────────────────────

ConceptSpaceSnapshot AutobraneFlightItem::buildConceptSnapshot() const {
    ConceptSpaceSnapshot snap;
    if (!m_pack || m_pack->numConcepts <= 0 || m_pack->kDim <= 0) return snap;
    const auto &pk = *m_pack;
    snap.valid = true;
    snap.isXenobrane = false;
    snap.modelKey = m_modelKey;
    snap.sourceTitle = pk.famTag.isEmpty() ? m_modelKey : pk.famTag;
    snap.kDim = pk.kDim;
    snap.conceptCount = pk.numConcepts;
    snap.numTaps = pk.numTaps;
    snap.tapLabels = pk.tapLabels;
    snap.activeTapIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));

    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < pk.numConcepts) {
        snap.defaultFocalId = m_pinnedConceptId;
    } else if (!m_top10.empty() && m_top10[0] >= 0 && m_top10[0] < pk.numConcepts) {
        snap.defaultFocalId = m_top10[0];
    } else {
        snap.defaultFocalId = 0;
    }

    snap.concepts.reserve(static_cast<std::size_t>(pk.numConcepts));
    for (int i = 0; i < pk.numConcepts; ++i) {
        const auto &cm = pk.concepts[static_cast<std::size_t>(i)];
        ConceptSpaceSnapshot::ConceptInfo ci;
        ci.id = i;
        ci.name = cm.name;
        ci.fullName = cm.fullName;
        ci.domainName = cm.domain;
        if (cm.domainIdx >= 0 && cm.domainIdx < static_cast<int>(pk.domains.size())) {
            ci.domainColor = pk.domains[static_cast<std::size_t>(cm.domainIdx)].color;
        } else {
            ci.domainColor = m_accent;
        }
        snap.concepts.push_back(std::move(ci));
    }
    snap.uCanonical = pk.uXeno;

    // Also attach current live flight vector so user can inspect the live active thought as a concept!
    if (!m_steps.empty()) {
        const int step = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
        std::vector<float> z;
        sampleZ(step, snap.activeTapIdx, z);
        if (static_cast<int>(z.size()) == pk.kDim) {
            snap.hasLiveFocal = true;
            snap.liveFocalZ = std::move(z);
            const QString tok = m_steps[static_cast<std::size_t>(step)].tokText.trimmed();
            snap.liveFocalLabel = tok.isEmpty()
                                      ? tr("Live State (%1)").arg(tapLabels().value(snap.activeTapIdx))
                                      : tr("“%1” @ %2").arg(tok, tapLabels().value(snap.activeTapIdx));
        }
    }
    return snap;
}

std::vector<LiveMapperToken> AutobraneFlightItem::extractLiveMapperTrajectory(int tapIdx, int maxTokens) const {
    std::vector<LiveMapperToken> out;
    if (!m_pack || m_steps.empty() || m_pack->numTaps <= 0 || m_pack->kDim <= 0) return out;
    const int d = (tapIdx >= 0)
                      ? std::clamp(tapIdx, 0, m_pack->numTaps - 1)
                      : std::clamp(int(std::round(m_depthT)), 0, m_pack->numTaps - 1);
    const int endIdx = std::clamp(int(std::round(m_playT)), 0, static_cast<int>(m_steps.size()) - 1);
    const int startIdx = std::max(0, endIdx - std::max(1, maxTokens) + 1);
    out.reserve(static_cast<std::size_t>(endIdx - startIdx + 1));

    for (int i = startIdx; i <= endIdx; ++i) {
        const auto &st = m_steps[static_cast<std::size_t>(i)];
        if (d >= static_cast<int>(st.rawZ.size()) || static_cast<int>(st.rawZ[static_cast<std::size_t>(d)].size()) != m_pack->kDim) {
            continue;
        }
        LiveMapperToken tok;
        tok.z = st.rawZ[static_cast<std::size_t>(d)];
        tok.oob = (d < static_cast<int>(st.outOfBrane.size()) && st.outOfBrane[static_cast<std::size_t>(d)] >= 0.f)
                      ? st.outOfBrane[static_cast<std::size_t>(d)]
                      : 0.f;
        tok.tokText = st.tokText;
        tok.pos = st.pos;
        tok.tapIdx = d;
        tok.inThinking = st.inThinking;
        out.push_back(std::move(tok));
    }
    return out;
}

bool AutobraneFlightItem::projectUnitHToBraneLonLat(const float *dirH, int hDim, int tapIdx,
                                                    float &outLon, float &outLat, float &outOob,
                                                    QString &outNearestConcept) const {
    outLon = 0.f;
    outLat = 0.f;
    outOob = -1.f;
    outNearestConcept.clear();
    if (!m_pack || !dirH || hDim != m_pack->hiddenDim || m_pack->numTaps <= 0 || m_pack->kDim <= 0) {
        return false;
    }
    const auto &pk = *m_pack;
    const int d = std::clamp(tapIdx >= 0 ? tapIdx : int(std::round(m_depthT)), 0, pk.numTaps - 1);
    const int H = pk.hiddenDim;
    const int K = pk.kDim;
    if (pk.wPk.size() < static_cast<std::size_t>(d + 1) * H * K ||
        pk.uXeno.size() < static_cast<std::size_t>(pk.numConcepts) * K) {
        return false;
    }

    double n2 = 0.0;
    for (int i = 0; i < H; ++i) {
        const double v = std::isfinite(dirH[i]) ? double(dirH[i]) : 0.0;
        n2 += v * v;
    }
    if (n2 < 1e-12) return false;
    const float invN = float(1.0 / std::sqrt(n2));

    const float *wPk = pk.wPk.data() + static_cast<std::size_t>(d) * H * K;
    std::vector<float> zBuf(static_cast<std::size_t>(K), 0.f);
    for (int i = 0; i < H; ++i) {
        const float hu = dirH[i] * invN;
        const float *wRow = wPk + static_cast<std::size_t>(i) * K;
        for (int k = 0; k < K; ++k) zBuf[static_cast<std::size_t>(k)] += hu * wRow[k];
    }

    // Reconstruct x_par = W_PK * zBuf and scale optimally so h_perp is strictly orthogonal to x_par
    double xParSq = 0.0;
    double dotXPar = 0.0;
    for (int i = 0; i < H; ++i) {
        const float *wRow = wPk + static_cast<std::size_t>(i) * K;
        double xp = 0.0;
        for (int k = 0; k < K; ++k) xp += double(wRow[k]) * double(zBuf[static_cast<std::size_t>(k)]);
        xParSq += xp * xp;
        dotXPar += double(dirH[i] * invN) * xp;
    }
    const double explained = (xParSq > 1e-12) ? std::clamp((dotXPar * dotXPar) / xParSq, 0.0, 1.0) : 0.0;
    outOob = float(std::sqrt(std::max(0.0, 1.0 - explained)));

    double zSq = 0.0;
    for (int k = 0; k < K; ++k) zSq += double(zBuf[static_cast<std::size_t>(k)]) * double(zBuf[static_cast<std::size_t>(k)]);
    if (zSq > 1e-12) {
        const float invZ = float(1.0 / std::sqrt(zSq));
        for (int k = 0; k < K; ++k) zBuf[static_cast<std::size_t>(k)] *= invZ;
        float u3[3] = {1.f, 0.f, 0.f};
        computeAttractorFromZ(zBuf.data(), K, u3);
        unitToLonLat(u3[0], u3[1], u3[2], outLon, outLat);

        int bestC = -1;
        float bestSim = -2.f;
        const int C = pk.numConcepts;
        for (int c = 0; c < C; ++c) {
            const float *uc = pk.uXeno.data() + static_cast<std::size_t>(c) * K;
            float sim = 0.f;
            for (int k = 0; k < K; ++k) sim += zBuf[static_cast<std::size_t>(k)] * uc[k];
            if (sim > bestSim) {
                bestSim = sim;
                bestC = c;
            }
        }
        if (bestC >= 0 && bestC < static_cast<int>(pk.concepts.size())) {
            outNearestConcept = pk.concepts[static_cast<std::size_t>(bestC)].name;
        }
    }
    return true;
}

ThickBraneSnapshot AutobraneFlightItem::extractThickBraneSnapshot(int tapIdx, int maxTokens) const {
    ThickBraneSnapshot snap;
    if (!m_pack || m_pack->numConcepts <= 0 || m_pack->kDim <= 0 || m_pack->numTaps <= 0) return snap;
    const auto &pk = *m_pack;
    const int T = pk.numTaps;
    const int H = pk.hiddenDim;
    const int K = pk.kDim;
    const int C = pk.numConcepts;
    const int d = (tapIdx >= 0) ? std::clamp(tapIdx, 0, T - 1)
                                : std::clamp(int(std::round(m_depthT)), 0, T - 1);
    const int dFinal = T - 1;

    snap.valid = true;
    snap.isPreview = m_isPreviewAtlas || m_hasPreviewSteps;
    snap.isXenobrane = false;
    snap.modelKey = m_modelKey;
    snap.sourceTitle = pk.famTag.isEmpty() ? m_modelKey : pk.famTag;
    snap.hiddenDim = H;
    snap.kDim = K;
    snap.numTaps = T;
    snap.activeTapIdx = d;
    snap.tapLabels = pk.tapLabels;
    snap.hasMatingHonesty = pk.hasMatingHonesty;
    snap.hasSheafGhosts = pk.hasSheafGhosts;

    // Copy full native 120x60 bicubic crust relief grid verbatim (zero downsampling).
    // When mid-morph, export the exact target crust so ThickBraneItem smoothly deforms on its own clock.
    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    if (m_membraneMorphing && static_cast<int>(m_targetCoarseAct.size()) == kCoarseGrid) {
        upsampleBicubic(m_targetCoarseAct, kCoarseLon, kCoarseLat, snap.crustGrid, GX, GZ);
    } else {
        const auto &srcGrid = (!m_curZAct.empty() && static_cast<int>(m_curZAct.size()) == kNGrid)
                                  ? m_curZAct
                                  : m_curZCan;
        if (static_cast<int>(srcGrid.size()) == GX * GZ) {
            snap.crustGrid = srcGrid;
        } else {
            snap.crustGrid.assign(static_cast<std::size_t>(GX * GZ), 0.f);
        }
    }

    // Collect representative crust peaks (top active concepts + worst Sheaf-tear Potemkin anchors)
    std::vector<int> chosenIds;
    auto pushUniqueId = [&](int cid) {
        if (cid < 0 || cid >= C) return;
        for (int existing : chosenIds) {
            if (existing == cid) return;
        }
        chosenIds.push_back(cid);
    };
    for (int id : m_top10) pushUniqueId(id);
    if (pk.hasMatingHonesty && static_cast<int>(pk.matingHonesty.size()) == C) {
        std::vector<int> byTear(static_cast<std::size_t>(C));
        std::iota(byTear.begin(), byTear.end(), 0);
        std::partial_sort(byTear.begin(), byTear.begin() + std::min(C, 8), byTear.end(),
                          [&](int a, int b) {
                              return pk.matingHonesty[static_cast<std::size_t>(a)] <
                                     pk.matingHonesty[static_cast<std::size_t>(b)];
                          });
        for (int i = 0; i < std::min(C, 8); ++i) pushUniqueId(byTear[static_cast<std::size_t>(i)]);
    }
    if (chosenIds.size() < 12) {
        const int stride = std::max(1, C / 12);
        for (int c = 0; c < C && chosenIds.size() < 16; c += stride) pushUniqueId(c);
    }

    snap.crustPeaks.reserve(chosenIds.size());
    for (int cid : chosenIds) {
        ThickConceptPeak cp;
        cp.conceptId = cid;
        const auto &c = pk.concepts[static_cast<std::size_t>(cid)];
        cp.name = c.name;
        if (c.domainIdx >= 0 && c.domainIdx < static_cast<int>(pk.domains.size())) {
            cp.domain = pk.domains[static_cast<std::size_t>(c.domainIdx)].name;
            cp.color = pk.domains[static_cast<std::size_t>(c.domainIdx)].color;
        } else {
            cp.color = m_accent;
        }
        cp.lon = pk.lon[static_cast<std::size_t>(cid)];
        cp.lat = pk.lat[static_cast<std::size_t>(cid)];
        cp.canopyH = (cid < static_cast<int>(pk.canopyH.size())) ? pk.canopyH[static_cast<std::size_t>(cid)] : 0.3f;
        if (pk.hasMatingHonesty && cid < static_cast<int>(pk.matingHonesty.size())) {
            cp.matingHonesty = pk.matingHonesty[static_cast<std::size_t>(cid)];
        }
        if (pk.hasSheafGhosts && cid < static_cast<int>(pk.sheafGhostLon.size()) &&
            cid < static_cast<int>(pk.sheafGhostLat.size())) {
            cp.sheafGhostLon = pk.sheafGhostLon[static_cast<std::size_t>(cid)];
            cp.sheafGhostLat = pk.sheafGhostLat[static_cast<std::size_t>(cid)];
            cp.hasSheafGhost = true;
        }
        snap.crustPeaks.push_back(std::move(cp));
    }

    // Helper: compute exact orthogonal residual h_perp = x - beta * (W_PK * (x @ W_PK))
    auto computeExactHPerp = [&](const std::vector<std::uint16_t> &h16, int tapD,
                                 std::vector<float> &outHPerp, float &outTotalSq,
                                 float &outCrustVar, float &outOobAmp) -> bool {
        if (H <= 0 || static_cast<int>(h16.size()) != H ||
            pk.muX.size() < static_cast<std::size_t>(tapD + 1) * H ||
            pk.wPk.size() < static_cast<std::size_t>(tapD + 1) * H * K) {
            return false;
        }
        const float *muX = pk.muX.data() + static_cast<std::size_t>(tapD) * H;
        const float *wPk = pk.wPk.data() + static_cast<std::size_t>(tapD) * H * K;

        std::vector<float> x(static_cast<std::size_t>(H));
        double totSq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float xv = f16BitsToF32(h16[static_cast<std::size_t>(i)]) - muX[i];
            x[static_cast<std::size_t>(i)] = xv;
            totSq += double(xv) * double(xv);
        }
        if (totSq < 1e-12) return false;

        std::vector<float> zProj(static_cast<std::size_t>(K), 0.f);
        for (int i = 0; i < H; ++i) {
            const float xv = x[static_cast<std::size_t>(i)];
            const float *wRow = wPk + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) zProj[static_cast<std::size_t>(k)] += xv * wRow[k];
        }

        std::vector<float> xPar(static_cast<std::size_t>(H), 0.f);
        double parSq = 0.0;
        double dotXP = 0.0;
        for (int i = 0; i < H; ++i) {
            const float *wRow = wPk + static_cast<std::size_t>(i) * K;
            double xp = 0.0;
            for (int k = 0; k < K; ++k) xp += double(wRow[k]) * double(zProj[static_cast<std::size_t>(k)]);
            xPar[static_cast<std::size_t>(i)] = float(xp);
            parSq += xp * xp;
            dotXP += double(x[static_cast<std::size_t>(i)]) * xp;
        }

        const float beta = (parSq > 1e-12) ? float(dotXP / parSq) : 0.f;
        outHPerp.resize(static_cast<std::size_t>(H));
        double perpSq = 0.0;
        for (int i = 0; i < H; ++i) {
            const float hp = x[static_cast<std::size_t>(i)] - beta * xPar[static_cast<std::size_t>(i)];
            outHPerp[static_cast<std::size_t>(i)] = hp;
            perpSq += double(hp) * double(hp);
        }
        const float perpFrac = clampf(float(perpSq / totSq), 0.f, 1.f);
        outTotalSq = float(totSq);
        outCrustVar = clampf(1.f - perpFrac, 0.f, 1.f);
        outOobAmp = std::sqrt(perpFrac);
        return true;
    };

    const int nSteps = static_cast<int>(m_steps.size());
    if (nSteps <= 0) return snap;

    const int curIdx = std::clamp(int(std::round(m_playT)), 0, nSteps - 1);
    const int winLen = std::max(1, maxTokens);
    const int maxStart = std::max(0, nSteps - winLen);
    // Keep live tail pinned to newest winLen tokens when at/near the end, and smoothly
    // center around curIdx whenever the user scrubs backward along the bottom token ribbon.
    int startIdx = (curIdx >= maxStart)
                       ? maxStart
                       : std::clamp(curIdx - winLen / 2, 0, maxStart);
    const int endIdx = std::min(nSteps - 1, startIdx + winLen - 1);
    snap.activeTokenIdx = std::clamp(curIdx - startIdx, 0, std::max(0, endIdx - startIdx));
    snap.steps.reserve(static_cast<std::size_t>(endIdx - startIdx + 1));

    for (int i = startIdx; i <= endIdx; ++i) {
        const auto &st = m_steps[static_cast<std::size_t>(i)];
        ThickStepRaw row;
        row.stepIdx = i;
        row.pos = st.pos;
        row.tokText = st.tokText;
        row.inThinking = st.inThinking;
        row.isPrefill = st.isPrefill;

        if (d < static_cast<int>(st.pos3.size())) {
            const auto &u3 = st.pos3[static_cast<std::size_t>(d)];
            unitToLonLat(u3[0], u3[1], u3[2], row.crustLon, row.crustLat);
        }
        if (d < static_cast<int>(st.outOfBrane.size()) && st.outOfBrane[static_cast<std::size_t>(d)] >= 0.f) {
            row.outOfBraneAmp = clampf(st.outOfBrane[static_cast<std::size_t>(d)], 0.f, 1.f);
            row.crustVarShare = clampf(1.f - row.outOfBraneAmp * row.outOfBraneAmp, 0.f, 1.f);
        }
        if (d < static_cast<int>(st.rawZ.size()) && static_cast<int>(st.rawZ[static_cast<std::size_t>(d)].size()) == K) {
            const float *zv = st.rawZ[static_cast<std::size_t>(d)].data();
            int bestC = -1;
            float bestSim = -2.f;
            for (int c = 0; c < C; ++c) {
                const float *uc = pk.uXeno.data() + static_cast<std::size_t>(c) * K;
                float sim = 0.f;
                for (int k = 0; k < K; ++k) sim += zv[k] * uc[k];
                if (sim > bestSim) {
                    bestSim = sim;
                    bestC = c;
                }
            }
            if (bestC >= 0) {
                row.topConceptId = bestC;
                row.topConceptName = pk.concepts[static_cast<std::size_t>(bestC)].name;
                row.topConceptCos = bestSim;
                // Anchor on the token's instantaneous raw winning crust peak (not sluggish EMA centroid)
                // so tokens spread across their actual visited mountains instead of stacking into a single needle.
                row.crustLon = pk.lon[static_cast<std::size_t>(bestC)];
                row.crustLat = pk.lat[static_cast<std::size_t>(bestC)];
            }
        }

        if (!m_isPreviewAtlas && d < static_cast<int>(st.rawH16.size()) &&
            static_cast<int>(st.rawH16[static_cast<std::size_t>(d)].size()) == H) {
            float totSq = 0.f, crustV = 0.f, oobA = 0.f;
            if (computeExactHPerp(st.rawH16[static_cast<std::size_t>(d)], d,
                                  row.hPerp, totSq, crustV, oobA)) {
                row.hasRawH = true;
                row.totalCenteredSq = totSq;
                row.crustVarShare = crustV;
                row.outOfBraneAmp = oobA;
                if (d < dFinal && dFinal < static_cast<int>(st.rawH16.size()) &&
                    static_cast<int>(st.rawH16[static_cast<std::size_t>(dFinal)].size()) == H) {
                    float fTot = 0.f, fCr = 0.f, fOob = 0.f;
                    computeExactHPerp(st.rawH16[static_cast<std::size_t>(dFinal)], dFinal,
                                      row.hPerpFinal, fTot, fCr, fOob);
                }
            }
        }
        snap.steps.push_back(std::move(row));
    }
    return snap;
}

std::vector<float> AutobraneFlightItem::exactSaeDecoderVec(int conceptId) const {
    if (!m_sae || conceptId < 0 || conceptId >= m_sae->M || m_sae->H <= 0) return {};
    const int H = m_sae->H;
    std::vector<float> out(static_cast<std::size_t>(H));
    const std::uint16_t *row = m_sae->wDecBf16.data() + static_cast<std::size_t>(conceptId) * static_cast<std::size_t>(H);
    for (int i = 0; i < H; ++i) {
        const std::uint32_t u = static_cast<std::uint32_t>(row[i]) << 16;
        float f = 0.f;
        std::memcpy(&f, &u, sizeof(float));
        out[static_cast<std::size_t>(i)] = f;
    }
    return out;
}

AttractorFlowData AutobraneFlightItem::extractAttractorFlowData(int tapIdx) {
    AttractorFlowData out;
    if (!m_pack) return out;
    const auto &pk = *m_pack;
    const int K = pk.kDim;
    const int H = pk.hiddenDim;
    const int T = pk.numTaps;
    if (K <= 0 || T <= 0) return out;

    const int d = (tapIdx >= 0)
                      ? std::clamp(tapIdx, 0, T - 1)
                      : std::clamp(int(std::round(m_depthT)), 0, T - 1);
    out.valid = true;
    out.kDim = K;
    out.tapIdx = d;
    out.numTaps = T;
    out.tapLabel = (d < pk.tapLabels.size()) ? pk.tapLabels[d] : QString("D%1").arg(d);
    if (!pk.tapBlocks.empty()) {
        const int capBlk = pk.tapBlocks.back();
        int patchBlk = pk.tapBlocks[static_cast<std::size_t>(std::clamp(semanticAnchorTap(), 0, int(pk.tapBlocks.size()) - 1))];
        if (m_sae && m_sae->apexLayer >= 0 && m_sae->apexLayer < capBlk) {
            patchBlk = m_sae->apexLayer;
        }
        if (patchBlk >= capBlk && pk.tapBlocks.size() >= 2) {
            patchBlk = pk.tapBlocks[pk.tapBlocks.size() - 2];
        }
        out.patchModelLayer = patchBlk;
        out.captureModelLayer = capBlk;
    }

    // 1. Exact cross-layer cortical transition operator T_{dSrc -> dDst}:
    //    h = (z - mu_t[dSrc]) @ Pinv[dSrc] + mu_x[dSrc]
    //    z_next = (h - mu_x[dDst]) @ W_pk[dDst] + mu_t[dDst]
    if (!m_isPreviewAtlas && T >= 2 && H > 0 &&
        pk.wPk.size() >= static_cast<std::size_t>(T) * H * K &&
        pk.muX.size() >= static_cast<std::size_t>(T) * H &&
        pk.muT.size() >= static_cast<std::size_t>(T) * K) {
        const int dSrc = (d < T - 1) ? d : (T - 2);
        const int dDst = dSrc + 1;
        out.tapLabel = (dSrc < pk.tapLabels.size()) ? pk.tapLabels[dSrc] : QString("D%1").arg(dSrc);
        out.nextTapLabel = (dDst < pk.tapLabels.size()) ? pk.tapLabels[dDst] : QString("D%1").arg(dDst);

        if (m_layerFlowCacheTap != dSrc ||
            static_cast<int>(m_layerFlowCacheM.size()) != K * K ||
            static_cast<int>(m_layerFlowCacheB.size()) != K) {
            ensureTapPinv(dSrc);
            if (dSrc < static_cast<int>(m_tapPinv.size()) &&
                static_cast<int>(m_tapPinv[static_cast<std::size_t>(dSrc)].size()) == K * H) {
                const float *Pinv = m_tapPinv[static_cast<std::size_t>(dSrc)].data();  // [K, H]
                const float *Wdst = pk.wPk.data() + static_cast<std::size_t>(dDst) * H * K;  // [H, K]
                const float *muXsrc = pk.muX.data() + static_cast<std::size_t>(dSrc) * H;
                const float *muXdst = pk.muX.data() + static_cast<std::size_t>(dDst) * H;
                const float *muTsrc = pk.muT.data() + static_cast<std::size_t>(dSrc) * K;
                const float *muTdst = pk.muT.data() + static_cast<std::size_t>(dDst) * K;

                m_layerFlowCacheM.assign(static_cast<std::size_t>(K) * K, 0.f);
                m_layerFlowCacheB.assign(static_cast<std::size_t>(K), 0.f);

                // Compute M = Pinv[K, H] @ Wdst[H, K] (cache-friendly i-h-j loop)
                for (int i = 0; i < K; ++i) {
                    const float *pRow = Pinv + static_cast<std::size_t>(i) * H;
                    float *mRow = m_layerFlowCacheM.data() + static_cast<std::size_t>(i) * K;
                    for (int h = 0; h < H; ++h) {
                        const float pih = pRow[h];
                        if (std::abs(pih) < 1e-9f) continue;
                        const float *wRow = Wdst + static_cast<std::size_t>(h) * K;
                        for (int j = 0; j < K; ++j) {
                            mRow[j] += pih * wRow[j];
                        }
                    }
                }
                // Compute b = muTdst + (muXsrc - muXdst) @ Wdst - muTsrc @ M
                for (int j = 0; j < K; ++j) m_layerFlowCacheB[static_cast<std::size_t>(j)] = muTdst[j];
                for (int h = 0; h < H; ++h) {
                    const float dx = muXsrc[h] - muXdst[h];
                    const float *wRow = Wdst + static_cast<std::size_t>(h) * K;
                    for (int j = 0; j < K; ++j) m_layerFlowCacheB[static_cast<std::size_t>(j)] += dx * wRow[j];
                }
                for (int i = 0; i < K; ++i) {
                    const float mt = muTsrc[i];
                    const float *mRow = m_layerFlowCacheM.data() + static_cast<std::size_t>(i) * K;
                    for (int j = 0; j < K; ++j) m_layerFlowCacheB[static_cast<std::size_t>(j)] -= mt * mRow[j];
                }
                m_layerFlowCacheTap = dSrc;
            }
        }
        if (m_layerFlowCacheTap == dSrc && static_cast<int>(m_layerFlowCacheM.size()) == K * K) {
            out.hasLayerFlow = true;
            out.layerFlowM = m_layerFlowCacheM;
            out.layerFlowB = m_layerFlowCacheB;
        }
    }

    // 2. Empirical live token-to-token transitions (z_t -> z_{t+1}) at tap d
    const int nSteps = static_cast<int>(m_steps.size());
    if (nSteps >= 1) {
        const int curStep = std::clamp(int(std::round(m_playT)), 0, nSteps - 1);
        out.activeStepIdx = curStep;
        const auto &curSt = m_steps[static_cast<std::size_t>(curStep)];
        out.activeTokText = curSt.tokText;
        {
            const int ctxStart = std::max(0, curStep - 48);
            QString ctx;
            for (int ti = ctxStart; ti <= curStep; ++ti) {
                ctx += m_steps[static_cast<std::size_t>(ti)].tokText;
            }
            out.liveContextText = ctx.trimmed();
        }
        if (d < static_cast<int>(curSt.rawZ.size()) &&
            static_cast<int>(curSt.rawZ[static_cast<std::size_t>(d)].size()) == K) {
            out.activeZ = curSt.rawZ[static_cast<std::size_t>(d)];
        }
        if (d < static_cast<int>(curSt.outOfBrane.size())) {
            out.activeOob = std::max(0.f, curSt.outOfBrane[static_cast<std::size_t>(d)]);
        }
        if (!m_top10.empty() && m_top10[0] >= 0 && m_top10[0] < pk.numConcepts) {
            out.activePeakConceptId = m_top10[0];
        } else if (!out.activeZ.empty()) {
            int bestC = -1;
            float bestSim = -2.f;
            for (int c = 0; c < pk.numConcepts; ++c) {
                const float *uc = pk.uXeno.data() + static_cast<std::size_t>(c) * K;
                float s = 0.f;
                for (int k = 0; k < K; ++k) s += uc[k] * out.activeZ[static_cast<std::size_t>(k)];
                if (s > bestSim) { bestSim = s; bestC = c; }
            }
            out.activePeakConceptId = bestC;
        }

        const int maxTrans = 220;
        const int startIdx = std::max(0, nSteps - 1 - maxTrans);
        out.transitions.reserve(static_cast<std::size_t>(std::max(0, nSteps - 1 - startIdx)));
        for (int t = startIdx; t + 1 < nSteps; ++t) {
            const auto &s0 = m_steps[static_cast<std::size_t>(t)];
            const auto &s1 = m_steps[static_cast<std::size_t>(t + 1)];
            if (d >= static_cast<int>(s0.rawZ.size()) || d >= static_cast<int>(s1.rawZ.size())) continue;
            if (static_cast<int>(s0.rawZ[static_cast<std::size_t>(d)].size()) != K ||
                static_cast<int>(s1.rawZ[static_cast<std::size_t>(d)].size()) != K) continue;
            AttractorFlowData::LiveTransition tr;
            tr.zFrom = s0.rawZ[static_cast<std::size_t>(d)];
            tr.zTo = s1.rawZ[static_cast<std::size_t>(d)];
            tr.oob = (d < static_cast<int>(s1.outOfBrane.size()))
                         ? std::max(0.f, s1.outOfBrane[static_cast<std::size_t>(d)])
                         : 0.f;
            tr.tokFrom = s0.tokText;
            tr.tokTo = s1.tokText;
            tr.stepIdx = t;
            out.transitions.push_back(std::move(tr));
        }
    }
    return out;
}

std::vector<float> AutobraneFlightItem::projectResidualToK(const float *hF32, int hDim, int tapIdx) const {
    if (!m_pack || !hF32 || hDim != m_pack->hiddenDim || m_pack->numTaps <= 0) return {};
    const auto &pk = *m_pack;
    const int d = std::clamp(tapIdx, 0, pk.numTaps - 1);
    const int H = pk.hiddenDim;
    const int K = pk.kDim;
    if (pk.muX.size() < static_cast<std::size_t>(d + 1) * H ||
        pk.wPk.size() < static_cast<std::size_t>(d + 1) * H * K ||
        pk.muT.size() < static_cast<std::size_t>(d + 1) * K) {
        return {};
    }
    double sq = 0.0;
    for (int i = 0; i < H; ++i) sq += double(hF32[i]) * double(hF32[i]);
    const float invH = 1.f / std::max(1e-8f, float(std::sqrt(sq)));

    const float *muX = pk.muX.data() + static_cast<std::size_t>(d) * H;
    const float *wPk = pk.wPk.data() + static_cast<std::size_t>(d) * H * K;
    const float *muT = pk.muT.data() + static_cast<std::size_t>(d) * K;

    std::vector<float> z(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) z[static_cast<std::size_t>(k)] = muT[k];
    for (int i = 0; i < H; ++i) {
        const float xc = hF32[i] * invH - muX[i];
        const float *wRow = wPk + static_cast<std::size_t>(i) * K;
        for (int k = 0; k < K; ++k) z[static_cast<std::size_t>(k)] += xc * wRow[k];
    }
    double zSq = 0.0;
    for (int k = 0; k < K; ++k) zSq += double(z[static_cast<std::size_t>(k)]) * double(z[static_cast<std::size_t>(k)]);
    const float invZ = 1.f / std::max(1e-8f, float(std::sqrt(zSq)));
    for (int k = 0; k < K; ++k) z[static_cast<std::size_t>(k)] *= invZ;
    return z;
}

std::vector<float> AutobraneFlightItem::liftKBatchToResiduals(
    const std::vector<float> &zBatch, int count, int tapIdx, int *outHiddenDim) {
    if (outHiddenDim) *outHiddenDim = 0;
    if (!m_pack || m_isPreviewAtlas || count <= 0) return {};
    const auto &pk = *m_pack;
    const int K = pk.kDim;
    const int H = pk.hiddenDim;
    if (K <= 0 || H <= 0 || static_cast<int>(zBatch.size()) != count * K) return {};

    int d = (tapIdx >= 0) ? std::clamp(tapIdx, 0, std::max(0, pk.numTaps - 1)) : semanticAnchorTap();
    if (d < static_cast<int>(pk.tapBlocks.size()) && pk.tapBlocks[static_cast<std::size_t>(d)] > 28) {
        d = semanticAnchorTap();
    }
    ensureTapPinv(d);
    if (d >= static_cast<int>(m_tapPinv.size()) ||
        m_tapPinv[static_cast<std::size_t>(d)].size() != static_cast<std::size_t>(K) * static_cast<std::size_t>(H)) {
        return {};
    }

    const float *muX = pk.muX.data() + static_cast<std::size_t>(d) * H;
    const float *muT = pk.muT.data() + static_cast<std::size_t>(d) * K;
    const float *pinv = m_tapPinv[static_cast<std::size_t>(d)].data();

    std::vector<float> out(static_cast<std::size_t>(count) * static_cast<std::size_t>(H));
    std::vector<float> zc(static_cast<std::size_t>(K));
    for (int n = 0; n < count; ++n) {
        const float *zn = zBatch.data() + static_cast<std::size_t>(n) * K;
        for (int k = 0; k < K; ++k) zc[static_cast<std::size_t>(k)] = zn[k] - muT[k];
        float *hn = out.data() + static_cast<std::size_t>(n) * H;
        std::memcpy(hn, muX, static_cast<std::size_t>(H) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            const float zk = zc[static_cast<std::size_t>(k)];
            const float *pRow = pinv + static_cast<std::size_t>(k) * H;
            for (int i = 0; i < H; ++i) hn[i] += zk * pRow[i];
        }
        double sq = 0.0;
        for (int i = 0; i < H; ++i) sq += double(hn[i]) * double(hn[i]);
        const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
        for (int i = 0; i < H; ++i) hn[i] *= inv;
    }
    if (outHiddenDim) *outHiddenDim = H;
    return out;
}

void AutobraneFlightItem::setShowSuperSelfieLabels(bool v) {
    if (m_showSuperSelfieLabels == v) return;
    m_showSuperSelfieLabels = v;
    emit superSelfieChanged();
    update();
}

void AutobraneFlightItem::setClickToMine(bool v) {
    if (m_clickToMine == v) return;
    m_clickToMine = v;
    emit superSelfieChanged();
    if (m_hoverActive) updateSurfaceHover();
    update();
}

void AutobraneFlightItem::setClickMineMode(const QString &mode) {
    const QString m = (mode == QStringLiteral("hybrid")) ? QStringLiteral("hybrid") : QStringLiteral("simd");
    if (m_clickMineMode == m) return;
    m_clickMineMode = m;
    emit superSelfieChanged();
}

std::vector<float> AutobraneFlightItem::interpolateLonLatToK(float lon, float lat) const {
    if (!m_pack || m_pack->numConcepts <= 0 || m_pack->kDim <= 0) return {};
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int K = pk.kDim;
    const float th = lon * kPi;
    const float ph = lat * kLatScale;
    const float cp = std::cos(ph);
    // Must match pk.cU3 spherical convention: (cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat))
    const float sx = cp * std::cos(th), sy = cp * std::sin(th), sz = std::sin(ph);

    int bestIds[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float bestDots[8] = {-2.f, -2.f, -2.f, -2.f, -2.f, -2.f, -2.f, -2.f};
    for (int i = 0; i < C; ++i) {
        const float *u3 = pk.cU3.data() + static_cast<std::size_t>(i) * 3;
        const float d = sx * u3[0] + sy * u3[1] + sz * u3[2];
        if (d > bestDots[7]) {
            int pos = 7;
            while (pos > 0 && d > bestDots[pos - 1]) {
                bestDots[pos] = bestDots[pos - 1];
                bestIds[pos] = bestIds[pos - 1];
                --pos;
            }
            bestDots[pos] = d;
            bestIds[pos] = i;
        }
    }
    std::vector<float> z(static_cast<std::size_t>(K), 0.f);
    const float invTwoSig2 = 1.f / (2.f * 0.12f * 0.12f);
    for (int j = 0; j < 8; ++j) {
        if (bestIds[j] < 0) continue;
        const float w = std::exp((bestDots[j] - 1.f) * invTwoSig2);
        const float *u = pk.uXeno.data() + static_cast<std::size_t>(bestIds[j]) * K;
        for (int k = 0; k < K; ++k) z[k] += w * u[k];
    }
    double sq = 0.0;
    for (int k = 0; k < K; ++k) sq += double(z[k]) * double(z[k]);
    const float inv = 1.f / std::max(1e-8f, float(std::sqrt(sq)));
    for (int k = 0; k < K; ++k) z[k] *= inv;
    return z;
}

void AutobraneFlightItem::rebuildSuperSelfieResults() {
    m_superSelfieResults.clear();
    for (int i = 0; i < static_cast<int>(m_superSelfiePins.size()); ++i) {
        const auto &pin = m_superSelfiePins[static_cast<std::size_t>(i)];
        QVariantMap row;
        row["index"] = i;
        row["lon"] = double(pin.lon);
        row["lat"] = double(pin.lat);
        row["label"] = pin.label;
        row["simdLabel"] = pin.simdLabel;
        row["patchscopeLabel"] = pin.patchscopeLabel;
        row["confidence"] = double(pin.confidence);
        row["basinId"] = pin.basinId;
        row["isPeak"] = pin.isPeak;
        row["isUserMined"] = pin.isUserMined;
        m_superSelfieResults.append(row);
    }
}

void AutobraneFlightItem::clearSuperSelfieField() {
    if (m_superSelfieReply) {
        m_superSelfieReply->abort();
        m_superSelfieReply->deleteLater();
        m_superSelfieReply = nullptr;
    }
    m_superSelfiePins.clear();
    m_superSelfieResults.clear();
    m_superSelfieStatus.clear();
    emit superSelfieChanged();
    update();
}

void AutobraneFlightItem::mineAtLonLat(float lon, float lat, const QString &mode) {
    if (!m_pack || m_isPreviewAtlas || m_apiBaseUrl.isEmpty()) {
        m_superSelfieStatus = tr("Load a fitted Autobrane pack and connect to server");
        emit superSelfieChanged();
        return;
    }
    const auto &pk = *m_pack;
    const std::vector<float> z = interpolateLonLatToK(lon, lat);
    if (z.empty()) return;

    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    int hiddenDim = 0;
    const std::vector<float> liftedH = liftKBatchToResiduals(z, 1, dIdx, &hiddenDim);
    if (hiddenDim <= 0 || static_cast<int>(liftedH.size()) != hiddenDim) {
        m_superSelfieStatus = tr("Failed to lift clicked coordinate via W_PK^+");
        emit superSelfieChanged();
        return;
    }

    const float h = m_curZAct.empty() ? 0.25f : sampleGrid(m_curZAct, lon, lat);
    const QString useMode = mode.isEmpty() ? m_clickMineMode : mode;

    QByteArray rawBytes(reinterpret_cast<const char *>(liftedH.data()),
                        static_cast<int>(liftedH.size() * sizeof(float)));
    QJsonObject payload;
    if (!m_modelKey.isEmpty()) payload["model"] = m_modelKey;
    payload["count"] = 1;
    payload["hidden_dim"] = hiddenDim;
    payload["residuals_b64"] = QString::fromLatin1(rawBytes.toBase64());
    payload["mode"] = useMode;
    payload["top_k"] = 5;
    payload["patchscope_limit"] = 1;
    payload["contrastive_alpha"] = 0.78;
    payload["subtract_batch_mean"] = false;
    payload["wait"] = false;

    m_superSelfieStatus = tr("Mining (%1, %2)…").arg(lon, 0, 'f', 2).arg(lat, 0, 'f', 2);
    emit superSelfieChanged();

    QNetworkRequest req{QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/super_selfie"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(20000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, lon, lat, h]() {
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        if (netErr != QNetworkReply::NoError || body.isEmpty()) {
            const QString srvErr = obj.value(QStringLiteral("error")).toString();
            m_superSelfieStatus = tr("Click-to-Mine error: %1").arg(srvErr.isEmpty() ? errStr : srvErr);
            emit superSelfieChanged();
            return;
        }
        if (!obj.value(QStringLiteral("ok")).toBool(false)) {
            m_superSelfieStatus = obj.value(QStringLiteral("error")).toString(tr("Click-to-Mine unavailable"));
            emit superSelfieChanged();
            return;
        }

        const QJsonArray posArr = obj.value(QStringLiteral("positions")).toArray();
        if (posArr.isEmpty()) return;
        const QJsonObject po = posArr[0].toObject();
        SuperSelfieFieldPin pin;
        pin.lon = lon;
        pin.lat = lat;
        pin.height = h;
        pin.label = po.value(QStringLiteral("label")).toString();
        pin.simdLabel = po.value(QStringLiteral("simd_label")).toString();
        pin.patchscopeLabel = po.value(QStringLiteral("patchscope_label")).toString();
        pin.confidence = float(po.value(QStringLiteral("confidence")).toDouble(0.0));
        pin.basinId = -1;
        pin.isPeak = true;
        pin.isUserMined = true;
        if (pin.label.isEmpty()) pin.label = pin.simdLabel;
        if (pin.label.isEmpty()) pin.label = QStringLiteral("mined");

        // Replace an existing user-mined pin if clicked on almost the exact same spot
        bool replaced = false;
        for (auto &ex : m_superSelfiePins) {
            if (ex.isUserMined && std::hypot(ex.lon - lon, ex.lat - lat) < 0.035f) {
                ex = pin;
                replaced = true;
                break;
            }
        }
        if (!replaced) m_superSelfiePins.push_back(pin);

        const double latMs = obj.value(QStringLiteral("latency_ms")).toDouble(0.0);
        m_superSelfieStatus = tr("Mined \"%1\" (%2, %3) · %4 ms")
                                  .arg(pin.label)
                                  .arg(lon, 0, 'f', 2)
                                  .arg(lat, 0, 'f', 2)
                                  .arg(latMs, 0, 'f', 1);
        m_showSuperSelfieLabels = true;
        rebuildSuperSelfieResults();
        emit superSelfieChanged();
        update();
    });
}

void AutobraneFlightItem::runSuperSelfieFieldScan(const QString &mode, int numPoints, bool activePeakOnly) {
    if (!m_pack || m_isPreviewAtlas || m_apiBaseUrl.isEmpty()) {
        m_superSelfieStatus = tr("Load a fitted Autobrane pack and connect to server");
        emit superSelfieChanged();
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const int K = pk.kDim;
    if (C <= 0 || K <= 0) return;

    if (m_superSelfieReply) {
        m_superSelfieReply->abort();
        m_superSelfieReply->deleteLater();
        m_superSelfieReply = nullptr;
    }

    const int N = std::clamp(numPoints, 8, 192);
    struct SampleLoc { float lon; float lat; float h; bool isPeak; };
    std::vector<SampleLoc> locs;
    locs.reserve(static_cast<std::size_t>(N));

    // 1. Guaranteed Every-Peak Detection: true 5x5 periodic local maxima across the terrain grid
    if (!m_curZAct.empty() && m_curZAct.size() == static_cast<std::size_t>(kNGrid)) {
        float peakMax = 0.f;
        for (float v : m_curZAct) peakMax = std::max(peakMax, v);
        const float peakFloor = std::max(0.07f, peakMax * (activePeakOnly ? 0.14f : 0.16f));

        struct PeakCand { float h; float lon; float lat; bool isLocalMax; };
        std::vector<PeakCand> maxima;
        for (int iy = 2; iy < kNLat - 2; ++iy) {
            for (int ix = 0; ix < kNLon; ++ix) {
                const float h = m_curZAct[static_cast<std::size_t>(iy) * kNLon + ix];
                if (h < peakFloor) continue;
                bool isMax = true;
                float minNb = h;
                for (int dy = -2; dy <= 2 && isMax; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = (ix + dx + kNLon) % kNLon;
                        const int ny = iy + dy;
                        const float nh = m_curZAct[static_cast<std::size_t>(ny) * kNLon + nx];
                        if (nh > h + 1e-5f || (nh == h && (ny < iy || (ny == iy && nx < ix)))) {
                            isMax = false;
                            break;
                        }
                        minNb = std::min(minNb, nh);
                    }
                }
                if (isMax && (h - minNb) > 0.015f) {
                    const float lon = -1.f + 2.f * (float(ix) / float(kNLon - 1));
                    const float lat = -1.f + 2.f * (float(iy) / float(kNLat - 1));
                    maxima.push_back({h, lon, lat, true});
                }
            }
        }
        std::sort(maxima.begin(), maxima.end(), [](const PeakCand &a, const PeakCand &b) { return a.h > b.h; });
        const float peakMinSep = activePeakOnly ? 0.060f : 0.075f;
        for (const auto &c : maxima) {
            if (static_cast<int>(locs.size()) >= N) break;
            bool tooClose = false;
            for (const auto &ex : locs) {
                if (std::hypot(c.lon - ex.lon, c.lat - ex.lat) < peakMinSep) { tooClose = true; break; }
            }
            if (!tooClose) locs.push_back({c.lon, c.lat, c.h, true});
        }

        // 1b. Secondary elevated ridge samples around active peaks
        std::vector<PeakCand> ridges;
        const int step = activePeakOnly ? 2 : 3;
        const float minH = activePeakOnly ? 0.10f : 0.22f;
        for (int iy = 1; iy < kNLat - 1; iy += step) {
            for (int ix = 1; ix < kNLon - 1; ix += step) {
                const float h = m_curZAct[static_cast<std::size_t>(iy) * kNLon + ix];
                if (h < minH) continue;
                const float lon = -1.f + 2.f * (float(ix) / float(kNLon - 1));
                const float lat = -1.f + 2.f * (float(iy) / float(kNLat - 1));
                ridges.push_back({h, lon, lat, false});
            }
        }
        std::sort(ridges.begin(), ridges.end(), [](const PeakCand &a, const PeakCand &b) { return a.h > b.h; });
        const int maxRidgeTotal = activePeakOnly ? N : std::max(static_cast<int>(locs.size()), std::min(N * 2 / 3, 72));
        const float ridgeSep = activePeakOnly ? 0.085f : 0.13f;
        for (const auto &c : ridges) {
            if (static_cast<int>(locs.size()) >= maxRidgeTotal) break;
            bool tooClose = false;
            for (const auto &ex : locs) {
                if (std::hypot(c.lon - ex.lon, c.lat - ex.lat) < ridgeSep) { tooClose = true; break; }
            }
            if (!tooClose) locs.push_back({c.lon, c.lat, c.h, false});
        }
    }

    // 2. Fill remaining slots with an even spatial lattice spanning the brane surface (whole-map or fallback)
    const int rem = N - static_cast<int>(locs.size());
    if (rem > 0 && (!activePeakOnly || locs.size() < 8)) {
        const int cols = std::max(4, int(std::ceil(std::sqrt(double(rem) * 1.6))));
        const int rows = std::max(3, (rem + cols - 1) / cols);
        for (int r = 0; r < rows && static_cast<int>(locs.size()) < N; ++r) {
            for (int c = 0; c < cols && static_cast<int>(locs.size()) < N; ++c) {
                const float lon = -0.88f + 1.76f * (float(c) + 0.5f) / float(cols);
                const float lat = -0.80f + 1.60f * (float(r) + 0.5f) / float(rows);
                bool tooClose = false;
                for (const auto &ex : locs) {
                    if (std::hypot(lon - ex.lon, lat - ex.lat) < 0.10f) { tooClose = true; break; }
                }
                if (tooClose) continue;
                const float h = m_curZAct.empty() ? 0.2f : sampleGrid(m_curZAct, lon, lat);
                locs.push_back({lon, lat, h, false});
            }
        }
    }

    const int M = static_cast<int>(locs.size());
    if (M <= 0) return;

    // 3. Interpolate each continuous (lon, lat) coordinate into K-D via Gaussian RBF on the sphere
    std::vector<float> zBatch(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), 0.f);
    for (int m = 0; m < M; ++m) {
        const std::vector<float> zm = interpolateLonLatToK(locs[m].lon, locs[m].lat);
        if (static_cast<int>(zm.size()) == K) {
            std::copy(zm.begin(), zm.end(), zBatch.data() + static_cast<std::size_t>(m) * K);
        }
    }

    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, pk.numTaps - 1));
    int hiddenDim = 0;
    const std::vector<float> liftedH = liftKBatchToResiduals(zBatch, M, dIdx, &hiddenDim);
    if (hiddenDim <= 0 || static_cast<int>(liftedH.size()) != M * hiddenDim) {
        m_superSelfieStatus = tr("Failed to lift brane coordinates via W_PK^+");
        emit superSelfieChanged();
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
    payload["patchscope_limit"] = (mode == QStringLiteral("hybrid")) ? 16 : 8;
    payload["contrastive_alpha"] = 0.78;
    payload["dedup_cos_thresh"] = 0.94;
    payload["subtract_batch_mean"] = true;
    payload["mean_peel_weight"] = 0.50;
    payload["wait"] = false;

    m_superSelfieStatus = tr("Scanning %1 brane positions…").arg(M);
    emit superSelfieChanged();

    QNetworkRequest req{QUrl(m_apiBaseUrl + QStringLiteral("/v1/autobrane/super_selfie"))};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(25000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    m_superSelfieReply = reply;
    emit superSelfieChanged();

    connect(reply, &QNetworkReply::finished, this, [this, reply, locs]() {
        if (m_superSelfieReply == reply) m_superSelfieReply = nullptr;
        const QByteArray body = reply->readAll();
        const auto netErr = reply->error();
        const QString errStr = reply->errorString();
        reply->deleteLater();

        const QJsonObject obj = QJsonDocument::fromJson(body).object();
        if (netErr != QNetworkReply::NoError || body.isEmpty()) {
            const QString srvErr = obj.value(QStringLiteral("error")).toString();
            m_superSelfieStatus = tr("Concept Scan error: %1").arg(srvErr.isEmpty() ? errStr : srvErr);
            emit superSelfieChanged();
            return;
        }
        if (!obj.value(QStringLiteral("ok")).toBool(false)) {
            m_superSelfieStatus = obj.value(QStringLiteral("error")).toString(tr("Concept Scan unavailable"));
            emit superSelfieChanged();
            return;
        }

        // Preserve any user Click-to-Mine pins across subsequent Concept Scans
        std::vector<SuperSelfieFieldPin> preservedMined;
        for (const auto &p : m_superSelfiePins) {
            if (p.isUserMined) preservedMined.push_back(p);
        }

        const QJsonArray posArr = obj.value(QStringLiteral("positions")).toArray();
        m_superSelfiePins.clear();
        m_superSelfiePins.reserve(preservedMined.size() + static_cast<std::size_t>(posArr.size()));
        int peakCount = 0;
        const int n = std::min(static_cast<int>(posArr.size()), static_cast<int>(locs.size()));
        for (int i = 0; i < n; ++i) {
            const QJsonObject po = posArr[i].toObject();
            SuperSelfieFieldPin pin;
            pin.lon = locs[static_cast<std::size_t>(i)].lon;
            pin.lat = locs[static_cast<std::size_t>(i)].lat;
            pin.height = locs[static_cast<std::size_t>(i)].h;
            pin.isPeak = locs[static_cast<std::size_t>(i)].isPeak;
            pin.isUserMined = false;
            pin.label = po.value(QStringLiteral("label")).toString();
            pin.simdLabel = po.value(QStringLiteral("simd_label")).toString();
            pin.patchscopeLabel = po.value(QStringLiteral("patchscope_label")).toString();
            pin.confidence = float(po.value(QStringLiteral("confidence")).toDouble(0.0));
            pin.basinId = po.value(QStringLiteral("basin_id")).toInt(i);
            if (pin.isPeak) ++peakCount;
            m_superSelfiePins.push_back(pin);
        }
        for (auto &mp : preservedMined) m_superSelfiePins.push_back(std::move(mp));
        rebuildSuperSelfieResults();

        const double latMs = obj.value(QStringLiteral("latency_ms")).toDouble(0.0);
        const double pps = obj.value(QStringLiteral("positions_per_sec")).toDouble(0.0);
        const int basins = obj.value(QStringLiteral("unique_basins")).toInt(n);
        m_superSelfieStatus = tr("%1 peaks · %2 pts → %3 basins · %4 ms · %5 pos/s")
                                  .arg(peakCount)
                                  .arg(n)
                                  .arg(basins)
                                  .arg(latMs, 0, 'f', 1)
                                  .arg(int(std::round(pps)));
        m_showSuperSelfieLabels = true;
        emit superSelfieChanged();
        update();
    });
}

int AutobraneFlightItem::saeTopK() const {
    return m_sae ? m_sae->topK : 0;
}

int AutobraneFlightItem::saeApexLayer() const {
    return m_sae ? m_sae->apexLayer : -1;
}

void AutobraneFlightItem::setUseLiveSae(bool v) {
    if (m_useLiveSae == v) return;
    m_useLiveSae = v;
    if (m_useLiveSae && m_sae && m_pack) {
        m_depthT = std::clamp(double(m_sae->apexTapIdx), 0.0,
                              double(std::max(0, m_pack->numTaps - 1)));
    }
    m_liveBurstCount = 1;
    m_liveWindowActive = false;
    m_smoothProfile = SmoothProfile::Jump;
    syncFrame(true);
    emit viewChanged();
    emit frameChanged();
    update();
}

bool AutobraneFlightItem::isNativeSaePack() const {
    if (!m_pack || m_isPreviewAtlas) return false;
    if (m_pack->braneKind == QStringLiteral("native_sae")) return true;
    return QFileInfo(m_packPath).fileName().contains(QStringLiteral("-native-sae-"), Qt::CaseInsensitive);
}

void AutobraneFlightItem::discoverSiblingPacks() {
    m_saePackPath.clear();
    m_wikiPackPath.clear();

    const QString home = QDir::homePath();
    const QString autobraneDir = home + QStringLiteral("/.local/share/autobrane/autobrane");
    const QString xenoPacksDir = home + QStringLiteral("/.local/share/autobrane/xenobrane/autobrane_packs");

    QString key = m_modelKey.trimmed().toLower();
    if (key.isEmpty() && !m_packPath.isEmpty()) {
        const QString fn = QFileInfo(m_packPath).fileName().toLower();
        const int dash = fn.indexOf(QLatin1Char('-'));
        if (dash > 0) key = fn.left(dash);
    }

    // Preserve currently loaded pack in its matching slot if it exists
    if (!m_packPath.isEmpty() && QFileInfo::exists(m_packPath)) {
        const QString fn = QFileInfo(m_packPath).fileName().toLower();
        if (fn.contains(QStringLiteral("-native-sae-")) ||
            (m_pack && m_pack->braneKind == QStringLiteral("native_sae"))) {
            m_saePackPath = m_packPath;
        } else if (!m_isPreviewAtlas &&
                   !fn.contains(QStringLiteral("-native-weights-")) &&
                   !fn.contains(QStringLiteral("operational_potemkin"))) {
            m_wikiPackPath = m_packPath;
        }
    }

    if (key.isEmpty()) return;

    // 1. Discover Native SAE pack (<key>-native-sae-*.bin, prefer largest/newest)
    if (m_saePackPath.isEmpty()) {
        QDir dir(autobraneDir);
        const QFileInfoList saeFiles = dir.entryInfoList(
            QStringList{key + QStringLiteral("-native-sae-*.bin")},
            QDir::Files, QDir::Size | QDir::Time);
        if (!saeFiles.isEmpty()) {
            m_saePackPath = saeFiles.first().absoluteFilePath();
        }
    }

    // 2. Discover 10k Wiki / FHK pack across standard managed and legacy locations
    if (m_wikiPackPath.isEmpty()) {
        QStringList candidates{
            autobraneDir + QLatin1Char('/') + key + QStringLiteral("-fhk-10000-autobrane.bin"),
            xenoPacksDir + QLatin1Char('/') + key + QStringLiteral("-frontier_xenobrane_10k_256d-autobrane.bin"),
            xenoPacksDir + QLatin1Char('/') + key + QStringLiteral("-frontier_xenobrane_10k-autobrane.bin"),
            autobraneDir + QLatin1Char('/') + key + QStringLiteral("-fhk-1000-autobrane.bin"),
        };
        if (key == QStringLiteral("inkling")) {
            candidates << (home + QStringLiteral("/Code/Squidling/results/xenobrane/inkling-2-mini-fhk-1k-xenobrane.bin"));
        } else if (key == QStringLiteral("choir")) {
            candidates << (home + QStringLiteral("/Code/Choir/results/xenobrane/choir-1.15b-strand-11sheet-fhk-10k-256d-autobrane.bin"));
        }
        for (const QString &cand : candidates) {
            if (QFileInfo::exists(cand)) {
                m_wikiPackPath = cand;
                break;
            }
        }
        if (m_wikiPackPath.isEmpty()) {
            QDir dir(autobraneDir);
            const QFileInfoList fhkFiles = dir.entryInfoList(
                QStringList{key + QStringLiteral("-fhk-*.bin")},
                QDir::Files, QDir::Size | QDir::Time);
            if (!fhkFiles.isEmpty()) {
                m_wikiPackPath = fhkFiles.first().absoluteFilePath();
            }
        }
    }
}

void AutobraneFlightItem::loadSaeEncoderForPack() {
    m_sae.reset();
    ++m_saeGen;
    m_saeStatus.clear();
    if (!m_pack || m_isPreviewAtlas || !isNativeSaePack()) return;
    const auto &pk = *m_pack;
    if (pk.numConcepts <= 0 || pk.hiddenDim <= 0) return;

    const QString saeDir = QDir::homePath() + QStringLiteral("/.local/share/autobrane/sae");
    QStringList candidateKeys;
    if (!m_modelKey.trimmed().isEmpty()) {
        candidateKeys << m_modelKey.trimmed().toLower();
    }
    const QString baseName = QFileInfo(m_packPath).fileName();
    const int nIdx = baseName.indexOf(QStringLiteral("-native-sae-"));
    if (nIdx > 0) {
        const QString prefix = baseName.left(nIdx).toLower();
        if (!candidateKeys.contains(prefix)) candidateKeys << prefix;
    }

    QString encPath;
    for (const QString &key : candidateKeys) {
        const QString p = saeDir + QLatin1Char('/') + key + QStringLiteral("-sae-enc.bin");
        if (QFileInfo::exists(p)) {
            encPath = p;
            break;
        }
    }
    if (encPath.isEmpty()) return;

    QFile f(encPath);
    if (!f.open(QIODevice::ReadOnly)) return;

    struct Header {
        char magic[4];
        std::uint32_t version;
        std::uint32_t M;
        std::uint32_t H;
        std::uint32_t k;
        std::uint32_t apexLayer;
        float rmsScale;
    };
    static_assert(sizeof(Header) == 28, "SAEE header must be 28 bytes");
    Header hdr{};
    if (f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) != sizeof(hdr)) return;
    if (std::memcmp(hdr.magic, "SAEE", 4) != 0 || hdr.version != 1) return;
    if (static_cast<int>(hdr.M) != pk.numConcepts || static_cast<int>(hdr.H) != pk.hiddenDim) {
        qWarning() << "SAE encoder dimension mismatch for" << encPath
                   << "got" << hdr.M << "x" << hdr.H
                   << "expected" << pk.numConcepts << "x" << pk.hiddenDim;
        return;
    }

    const std::size_t M = hdr.M;
    const std::size_t H = hdr.H;
    auto sae = std::make_shared<SaeEncoderData>();
    sae->M = static_cast<int>(M);
    sae->H = static_cast<int>(H);
    sae->topK = std::clamp(static_cast<int>(hdr.k), 1, static_cast<int>(M));
    sae->apexLayer = static_cast<int>(hdr.apexLayer);
    sae->rmsScale = (std::isfinite(hdr.rmsScale) && hdr.rmsScale > 1e-6f) ? hdr.rmsScale : 1.f;
    sae->mean.resize(H);
    sae->bPre.resize(H);
    sae->bEnc.resize(M);
    sae->wEncBf16.resize(M * H);
    sae->wDecBf16.resize(M * H);

    auto readExact = [&](void *dst, std::size_t bytes) -> bool {
        const qint64 want = static_cast<qint64>(bytes);
        return f.read(reinterpret_cast<char *>(dst), want) == want;
    };
    if (!readExact(sae->mean.data(), H * sizeof(float)) ||
        !readExact(sae->bPre.data(), H * sizeof(float)) ||
        !readExact(sae->bEnc.data(), M * sizeof(float)) ||
        !readExact(sae->wEncBf16.data(), M * H * sizeof(std::uint16_t)) ||
        !readExact(sae->wDecBf16.data(), M * H * sizeof(std::uint16_t))) {
        qWarning() << "Truncated SAE encoder file:" << encPath;
        return;
    }

    // Match apexLayer to nearest tap index in the loaded XBRN pack
    int bestTap = semanticAnchorTap();
    int bestDist = 1000000;
    for (int ti = 0; ti < static_cast<int>(pk.tapBlocks.size()); ++ti) {
        const int dist = std::abs(pk.tapBlocks[static_cast<std::size_t>(ti)] - sae->apexLayer);
        if (dist < bestDist) {
            bestDist = dist;
            bestTap = ti;
        }
    }
    sae->apexTapIdx = std::clamp(bestTap, 0, std::max(0, pk.numTaps - 1));
    m_sae = std::move(sae);
    ++m_saeGen;
    m_saeStatus = QStringLiteral("Native Top-K SAE · L%1 · %2 features · k=%3")
                      .arg(m_sae->apexLayer)
                      .arg(m_sae->M)
                      .arg(m_sae->topK);
}

void AutobraneFlightItem::encodeSaeResidualTopK(const float *hRaw,
                                                std::vector<std::pair<int, float>> &outTop) const {
    outTop.clear();
    if (!m_sae || !hRaw) return;
    const auto &sae = *m_sae;
    const int M = sae.M;
    const int H = sae.H;
    if (M <= 0 || H <= 0) return;

    // Apply dataset mean + RMS normalization + 6.0 outlier cap, subtract b_pre
    std::vector<float> xn(static_cast<std::size_t>(H));
    const float invRms = 1.f / sae.rmsScale;
    double normSq = 0.0;
    for (int i = 0; i < H; ++i) {
        const float v = (hRaw[i] - sae.mean[static_cast<std::size_t>(i)]) * invRms;
        xn[static_cast<std::size_t>(i)] = v;
        normSq += double(v) * double(v);
    }
    const float xNorm = float(std::sqrt(normSq));
    if (xNorm > 6.0f) {
        const float capScale = 6.0f / xNorm;
        for (int i = 0; i < H; ++i) xn[static_cast<std::size_t>(i)] *= capScale;
    }
    for (int i = 0; i < H; ++i) {
        xn[static_cast<std::size_t>(i)] -= sae.bPre[static_cast<std::size_t>(i)];
    }

    // Parallel BF16 encoder matvec: pre[j] = dot(W_enc[j], xn) + b_enc[j]
    std::vector<float> pre(static_cast<std::size_t>(M), 0.f);
    const unsigned hwThreads = std::max(1u, std::thread::hardware_concurrency());
    const int nThreads = std::min<int>(6, std::max<int>(1, static_cast<int>(hwThreads / 2)));
    const int rowsPerThread = (M + nThreads - 1) / nThreads;

    auto bf16ToF32 = [](std::uint16_t bits) noexcept -> float {
        const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float f = 0.f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };

    const float *xPtr = xn.data();
    const std::uint16_t *wBase = sae.wEncBf16.data();
    const float *bPtr = sae.bEnc.data();
    const int h4 = H & ~3;

    auto worker = [&](int rStart, int rEnd) {
        for (int j = rStart; j < rEnd; ++j) {
            const std::uint16_t *wRow = wBase + static_cast<std::size_t>(j) * static_cast<std::size_t>(H);
            float s0Acc = 0.f, s1Acc = 0.f, s2Acc = 0.f, s3Acc = 0.f;
            int i = 0;
            for (; i < h4; i += 4) {
                s0Acc += bf16ToF32(wRow[i + 0]) * xPtr[i + 0];
                s1Acc += bf16ToF32(wRow[i + 1]) * xPtr[i + 1];
                s2Acc += bf16ToF32(wRow[i + 2]) * xPtr[i + 2];
                s3Acc += bf16ToF32(wRow[i + 3]) * xPtr[i + 3];
            }
            float acc = (s0Acc + s1Acc) + (s2Acc + s3Acc);
            for (; i < H; ++i) acc += bf16ToF32(wRow[i]) * xPtr[i];
            pre[static_cast<std::size_t>(j)] = acc + bPtr[j];
        }
    };

    if (nThreads <= 1 || M < 1024) {
        worker(0, M);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(nThreads - 1));
        for (int t = 1; t < nThreads; ++t) {
            const int r0 = t * rowsPerThread;
            const int r1 = std::min(M, r0 + rowsPerThread);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        worker(0, std::min(M, rowsPerThread));
        for (auto &th : pool) th.join();
    }

    const int K = std::min(sae.topK, M);
    std::vector<std::pair<float, int>> activeTop;
    activeTop.reserve(static_cast<std::size_t>(K * 2));
    for (int j = 0; j < M; ++j) {
        const float v = pre[static_cast<std::size_t>(j)];
        if (v > 0.f) activeTop.emplace_back(v, j);
    }
    const int keep = std::min(K, static_cast<int>(activeTop.size()));
    if (keep > 0) {
        std::partial_sort(activeTop.begin(), activeTop.begin() + keep, activeTop.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        activeTop.resize(static_cast<std::size_t>(keep));
    }

    outTop.reserve(static_cast<std::size_t>(keep));
    for (const auto &kv : activeTop) {
        outTop.emplace_back(kv.second, kv.first);  // (featIdx, rawAct)
    }
}

const std::vector<std::pair<int, float>> &AutobraneFlightItem::ensureStepSaeTop(int stepIdx, int tapIdx) {
    static const std::vector<std::pair<int, float>> kEmpty;
    if (!m_sae || !m_pack) return kEmpty;
    if (stepIdx < 0 || stepIdx >= static_cast<int>(m_steps.size()) || tapIdx < 0) return kEmpty;
    auto &st = m_steps[static_cast<std::size_t>(stepIdx)];
    if (st.saeCacheReady && st.saeCacheTap == tapIdx && st.saeCacheGen == m_saeGen) {
        return st.saeTopCache;
    }

    const int H = m_sae->H;
    if (m_sae->M <= 0 || H <= 0 ||
        tapIdx >= static_cast<int>(st.rawH16.size()) ||
        static_cast<int>(st.rawH16[static_cast<std::size_t>(tapIdx)].size()) != H) {
        return kEmpty;
    }

    const float rawN = (tapIdx < static_cast<int>(st.rawHNorm.size()))
                           ? st.rawHNorm[static_cast<std::size_t>(tapIdx)]
                           : 1.f;
    const auto *h16 = st.rawH16[static_cast<std::size_t>(tapIdx)].data();
    std::vector<float> hRaw(static_cast<std::size_t>(H));
    for (int i = 0; i < H; ++i) hRaw[static_cast<std::size_t>(i)] = f16BitsToF32(h16[i]) * rawN;

    encodeSaeResidualTopK(hRaw.data(), st.saeTopCache);
    st.saeCacheTap = tapIdx;
    st.saeCacheGen = m_saeGen;
    st.saeCacheReady = true;
    return st.saeTopCache;
}

bool AutobraneFlightItem::evalSaeBurstToCoarse(int tStart, int tEnd, int tapIdx,
                                               std::vector<float> &outCoarse) {
    if (!m_sae || !m_pack) return false;
    const auto &sae = *m_sae;
    const auto &pk = *m_pack;
    const int M = sae.M;
    const int H = sae.H;
    const int C = pk.numConcepts;
    if (M != C || H != pk.hiddenDim || M <= 0 || H <= 0 || tapIdx < 0) return false;
    const int nT = static_cast<int>(m_steps.size());
    tStart = std::clamp(tStart, 0, nT - 1);
    tEnd = std::clamp(tEnd, tStart, nT - 1);
    if (tStart == tEnd) {
        return evalSaeSparseToCoarse(tEnd, tEnd, 0.f, tapIdx, outCoarse);
    }

    // Recency-weighted residual average across tokens arrived within the current 16 ms monitor frame.
    // Because W_enc is linear, encoding the frame-window residual uses a single matvec while
    // eliminating 200 tok/s Nyquist aliasing strobes!
    std::vector<float> hAvg(static_cast<std::size_t>(H), 0.f);
    float wSum = 0.f;
    for (int ti = tStart; ti <= tEnd; ++ti) {
        const auto &st = m_steps[static_cast<std::size_t>(ti)];
        if (tapIdx >= static_cast<int>(st.rawH16.size()) ||
            static_cast<int>(st.rawH16[static_cast<std::size_t>(tapIdx)].size()) != H) {
            continue;
        }
        const float rawN = (tapIdx < static_cast<int>(st.rawHNorm.size()))
                               ? st.rawHNorm[static_cast<std::size_t>(tapIdx)]
                               : 1.f;
        const float w = std::exp(-0.40f * float(tEnd - ti));
        const float scale = w * rawN;
        const auto *h16 = st.rawH16[static_cast<std::size_t>(tapIdx)].data();
        for (int i = 0; i < H; ++i) {
            hAvg[static_cast<std::size_t>(i)] += f16BitsToF32(h16[i]) * scale;
        }
        wSum += w;
    }
    if (wSum <= 1e-6f) return false;
    const float invW = 1.f / wSum;
    for (int i = 0; i < H; ++i) hAvg[static_cast<std::size_t>(i)] *= invW;

    std::vector<std::pair<int, float>> top;
    encodeSaeResidualTopK(hAvg.data(), top);
    if (top.empty()) return false;

    const float maxAct = std::max(1e-5f, top.front().second);
    m_rawSims.assign(static_cast<std::size_t>(C), 0.f);
    m_curRes.assign(static_cast<std::size_t>(C), 0.f);
    for (const auto &kv : top) {
        const int idx = kv.first;
        const float val = kv.second;
        m_rawSims[static_cast<std::size_t>(idx)] = val;
        m_curRes[static_cast<std::size_t>(idx)] = std::pow(val / maxAct, 0.85f);
    }
    const int nTop = std::min(10, static_cast<int>(top.size()));
    m_top10.resize(static_cast<std::size_t>(nTop));
    for (int r = 0; r < nTop; ++r) m_top10[static_cast<std::size_t>(r)] = top[static_cast<std::size_t>(r)].first;

    outCoarse.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(m_kernOff.size()) == C + 1) {
        const int *off = m_kernOff.data();
        const int *cells = m_kernCell.data();
        const float *kw = m_kernW.data();
        float *out = outCoarse.data();
        for (const auto &kv : top) {
            const int p = kv.first;
            const float wp = m_curRes[static_cast<std::size_t>(p)];
            if (wp <= 1e-4f || p < 0 || p >= C) continue;
            const int a = off[p];
            const int b = off[p + 1];
            for (int m = a; m < b; ++m) out[cells[m]] += kw[m] * wp;
        }
        float mx = 1e-5f;
        for (int g = 0; g < kCoarseGrid; ++g) mx = std::max(mx, out[g]);
        const float inv = 1.f / std::max(0.25f, mx);
        for (int g = 0; g < kCoarseGrid; ++g) out[g] = std::min(1.08f, out[g] * inv);
    }
    return true;
}

bool AutobraneFlightItem::evalSaeSparseToCoarse(int t0, int t1, float ut, int tapIdx,
                                                std::vector<float> &outCoarse) {
    if (!m_sae || !m_pack) return false;
    const auto &sae = *m_sae;
    const auto &pk = *m_pack;
    const int M = sae.M;
    const int H = sae.H;
    const int C = pk.numConcepts;
    if (M != C || H != pk.hiddenDim || M <= 0 || H <= 0) return false;
    if (t0 < 0 || t1 < 0 || t0 >= static_cast<int>(m_steps.size()) ||
        t1 >= static_cast<int>(m_steps.size()) || tapIdx < 0) {
        return false;
    }

    auto splatSingleTop = [&](const std::vector<std::pair<int, float>> &top,
                              std::vector<float> &dst) {
        dst.assign(kCoarseGrid, 0.f);
        if (top.empty() || static_cast<int>(m_kernOff.size()) != C + 1) return;
        const float maxAct = std::max(1e-5f, top.front().second);
        const int *off = m_kernOff.data();
        const int *cells = m_kernCell.data();
        const float *kw = m_kernW.data();
        float *out = dst.data();
        for (const auto &kv : top) {
            const int p = kv.first;
            const float wp = std::pow(std::max(0.f, kv.second) / maxAct, 0.85f);
            if (wp <= 1e-4f || p < 0 || p >= C) continue;
            const int a = off[p];
            const int b = off[p + 1];
            for (int m = a; m < b; ++m) {
                out[cells[m]] += kw[m] * wp;
            }
        }
        float mx = 1e-5f;
        for (int g = 0; g < kCoarseGrid; ++g) mx = std::max(mx, out[g]);
        const float inv = 1.f / std::max(0.25f, mx);
        for (int g = 0; g < kCoarseGrid; ++g) {
            out[g] = std::min(1.08f, out[g] * inv);
        }
    };

    // Exact integer-token path (O(K) cached, zero redundant 16K x H matvec!)
    if (t0 == t1 || ut <= 1e-4f || ut >= 0.9999f) {
        const int tUse = (ut >= 0.9999f) ? t1 : t0;
        const auto &top = ensureStepSaeTop(tUse, tapIdx);
        if (top.empty()) return false;

        const float maxAct = std::max(1e-5f, top.front().second);
        m_rawSims.assign(static_cast<std::size_t>(C), 0.f);
        m_curRes.assign(static_cast<std::size_t>(C), 0.f);
        for (const auto &kv : top) {
            const int idx = kv.first;
            const float val = kv.second;
            m_rawSims[static_cast<std::size_t>(idx)] = val;
            m_curRes[static_cast<std::size_t>(idx)] = std::pow(val / maxAct, 0.85f);
        }
        const int nTop = std::min(10, static_cast<int>(top.size()));
        m_top10.resize(static_cast<std::size_t>(nTop));
        for (int r = 0; r < nTop; ++r) {
            m_top10[static_cast<std::size_t>(r)] = top[static_cast<std::size_t>(r)].first;
        }
        splatSingleTop(top, outCoarse);
        return true;
    }

    // Pop-free inter-token cross-fade over the cached union of t0 and t1 Top-K features.
    // Eliminates mid-token Top-K rank-swap mountain popping AND mid-token renormalization bulge!
    const auto &top0 = ensureStepSaeTop(t0, tapIdx);
    const auto &top1 = ensureStepSaeTop(t1, tapIdx);
    if (top0.empty() && top1.empty()) return false;

    const float w0 = 1.f - ut;
    const float w1 = ut;

    m_rawSims.assign(static_cast<std::size_t>(C), 0.f);
    m_curRes.assign(static_cast<std::size_t>(C), 0.f);
    std::vector<int> unionIds;
    unionIds.reserve(top0.size() + top1.size());

    if (!top0.empty()) {
        const float max0 = std::max(1e-5f, top0.front().second);
        for (const auto &kv : top0) {
            const int idx = kv.first;
            if (idx < 0 || idx >= C) continue;
            if (m_rawSims[static_cast<std::size_t>(idx)] == 0.f) unionIds.push_back(idx);
            m_rawSims[static_cast<std::size_t>(idx)] += w0 * kv.second;
            m_curRes[static_cast<std::size_t>(idx)] += w0 * std::pow(kv.second / max0, 0.85f);
        }
    }
    if (!top1.empty()) {
        const float max1 = std::max(1e-5f, top1.front().second);
        for (const auto &kv : top1) {
            const int idx = kv.first;
            if (idx < 0 || idx >= C) continue;
            if (m_rawSims[static_cast<std::size_t>(idx)] == 0.f) unionIds.push_back(idx);
            m_rawSims[static_cast<std::size_t>(idx)] += w1 * kv.second;
            m_curRes[static_cast<std::size_t>(idx)] += w1 * std::pow(kv.second / max1, 0.85f);
        }
    }

    const int nTop = std::min(10, static_cast<int>(unionIds.size()));
    std::partial_sort(unionIds.begin(), unionIds.begin() + nTop, unionIds.end(),
                      [&](int a, int b) {
                          return m_rawSims[static_cast<std::size_t>(a)] >
                                 m_rawSims[static_cast<std::size_t>(b)];
                      });
    m_top10.assign(unionIds.begin(), unionIds.begin() + nTop);

    std::vector<float> c0, c1;
    splatSingleTop(top0, c0);
    splatSingleTop(top1, c1);
    outCoarse.resize(kCoarseGrid);
    for (int g = 0; g < kCoarseGrid; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        outCoarse[gi] = c0[gi] * w0 + c1[gi] * w1;
    }
    return true;
}

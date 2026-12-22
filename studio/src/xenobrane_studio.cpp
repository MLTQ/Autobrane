#include "xenobrane_studio.h"

#include <QByteArray>
#include <QCursor>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QRegularExpression>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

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
                     std::vector<float> &dst, int dLon, int dLat, bool allowNegative) {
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
            tmp[static_cast<std::size_t>(outRow + i)] =
                catmullRom(src[row + x0], src[row + x1], src[row + x2], src[row + x3], t);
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
            const float v = catmullRom(tmp[r0 + i], tmp[r1 + i], tmp[r2 + i], tmp[r3 + i], t);
            dst[static_cast<std::size_t>(ro + i)] = allowNegative ? v : std::max(0.f, v);
        }
    }
}

// Luminous Cosmic Xenobrane fMRI terrain palette (Deep Indigo-Slate -> Crimson-Amber -> Molten Gold Summit)
inline void shadeConsensusVertex(float z, float nx, float ny, float nz,
                                 float &r, float &g, float &b) {
    const float t = clampf(z, 0.f, 1.f);
    float br, bg, bb;
    if (t < 0.24f) {
        const float u = t / 0.24f;
        br = 0.09f + (0.28f - 0.09f) * u;
        bg = 0.11f + (0.14f - 0.11f) * u;
        bb = 0.22f + (0.28f - 0.22f) * u;
    } else if (t < 0.56f) {
        const float u = (t - 0.24f) / 0.32f;
        br = 0.28f + (0.76f - 0.28f) * u;
        bg = 0.14f + (0.22f - 0.14f) * u;
        bb = 0.28f + (0.26f - 0.28f) * u;
    } else if (t < 0.82f) {
        const float u = (t - 0.56f) / 0.26f;
        br = 0.76f + (0.96f - 0.76f) * u;
        bg = 0.22f + (0.60f - 0.22f) * u;
        bb = 0.26f + (0.18f - 0.26f) * u;
    } else {
        const float u = (t - 0.82f) / 0.18f;
        br = 0.96f + (1.00f - 0.96f) * u;
        bg = 0.60f + (0.92f - 0.60f) * u;
        bb = 0.18f + (0.64f - 0.18f) * u;
    }
    const float l1 = std::max(0.f, nx * 0.42f + ny * 0.74f + nz * 0.52f);
    const float l2 = std::max(0.f, nx * -0.58f + ny * 0.38f + nz * 0.72f);
    const float spec = std::pow(std::max(0.f, ny * 0.62f + nz * 0.78f), 14.f) * (0.20f + 0.50f * t);
    const float shade = 0.38f + 0.62f * l1 + 0.24f * l2 + 0.28f * t;
    r = clampf(br * shade + spec * 0.95f, 0.f, 1.f);
    g = clampf(bg * shade + spec * 0.85f, 0.f, 1.f);
    b = clampf(bb * shade + spec * 0.65f, 0.f, 1.f);
}

inline void shadeDivergingVertex(float z, float nx, float ny, float nz,
                                 const QColor &posCol, const QColor &negCol,
                                 float &r, float &g, float &b) {
    const float mag = clampf(std::abs(z), 0.f, 1.f);
    const QColor &c = (z >= 0.f) ? posCol : negCol;
    const float br = 0.10f + (float(c.redF()) - 0.10f) * std::pow(mag, 0.72f);
    const float bg = 0.12f + (float(c.greenF()) - 0.12f) * std::pow(mag, 0.72f);
    const float bb = 0.20f + (float(c.blueF()) - 0.20f) * std::pow(mag, 0.72f);
    const float l1 = std::max(0.f, nx * 0.42f + ny * 0.74f + nz * 0.52f);
    const float l2 = std::max(0.f, nx * -0.55f + ny * 0.35f + nz * 0.75f);
    const float spec = std::pow(std::max(0.f, ny * 0.60f + nz * 0.80f), 12.f) * (0.16f + 0.42f * mag);
    const float shade = 0.42f + 0.58f * l1 + 0.22f * l2 + 0.24f * mag;
    r = clampf(br * shade + spec, 0.f, 1.f);
    g = clampf(bg * shade + spec, 0.f, 1.f);
    b = clampf(bb * shade + spec, 0.f, 1.f);
}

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

inline void shadeFidelityVertex(float z, float fid, float nx, float ny, float nz,
                                float &r, float &g, float &b) {
    const float mag = clampf(std::abs(z), 0.f, 1.f);
    float br = 0.f, bg = 0.f, bb = 0.f;
    fidelityColor(fid, br, bg, bb);
    const float l1 = std::max(0.f, nx * 0.42f + ny * 0.74f + nz * 0.52f);
    const float l2 = std::max(0.f, nx * -0.55f + ny * 0.35f + nz * 0.75f);
    const float spec = std::pow(std::max(0.f, ny * 0.60f + nz * 0.80f), 14.f) * (0.16f + 0.30f * mag);
    const float shade = 0.38f + 0.62f * l1 + 0.18f * l2 + 0.20f * mag;
    r = clampf(br * shade + spec * 0.90f, 0.f, 1.f);
    g = clampf(bg * shade + spec * 0.92f, 0.f, 1.f);
    b = clampf(bb * shade + spec * 0.92f, 0.f, 1.f);
}

inline std::uint32_t blendPixel(std::uint32_t dst, int sr, int sg, int sb, int alpha) {
    const int dr = int((dst >> 16) & 0xFFu);
    const int dg = int((dst >> 8) & 0xFFu);
    const int db = int(dst & 0xFFu);
    const int ia = 255 - alpha;
    const int r = (sr * alpha + dr * ia) >> 8;
    const int g = (sg * alpha + dg * ia) >> 8;
    const int b = (sb * alpha + db * ia) >> 8;
    return 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
}

QString shortDomainLabel(const QString &name) {
    const int idx = name.indexOf(QLatin1String(" & "));
    if (idx > 0 && name.size() > 16) return name.left(idx);
    return name.left(18);
}

}  // namespace

XenobraneStudioItem::XenobraneStudioItem(QQuickItem *parent) : FlightCanvas(parent) {
    connect(this, &FlightCanvas::presentationChanged, this, [this] { m_fbDirty = true; });
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);

    initUnitGrids();
    m_kernDen.assign(kCoarseGrid, 0.f);
    m_coarseCan.assign(kCoarseGrid, 0.f);
    m_coarseFid.assign(kCoarseGrid, 0.f);
    m_coarseAct.assign(kCoarseGrid, 0.f);
    m_curZCan.assign(kNGrid, 0.f);
    m_curZFid.assign(kNGrid, 0.f);
    m_curZAct.assign(kNGrid, 0.f);

    buildDefaultAtlas();
    loadPreviewFlight(QStringLiteral("Explain how geometric symmetry unifies neural representations across architectures"),
                      {QStringLiteral("qwen4"), QStringLiteral("nemochonk"),
                       QStringLiteral("deepseek"), QStringLiteral("muse")});

    m_timer.setInterval(16);  // Smooth 60 FPS morph, playback, sweep, beacon pulse
    connect(&m_timer, &QTimer::timeout, this, &XenobraneStudioItem::tickAnimation);
    m_timer.start();
}

void XenobraneStudioItem::initUnitGrids() {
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

QColor XenobraneStudioItem::colorForModelId(const QString &modelId) {
    const QString k = modelId.toLower();
    if (k == QLatin1String("qwen4")) return QColor(QStringLiteral("#A855F7"));
    if (k == QLatin1String("nemochonk")) return QColor(QStringLiteral("#CF3C4E"));
    if (k == QLatin1String("deepseek")) return QColor(QStringLiteral("#38BDF8"));
    if (k == QLatin1String("muse")) return QColor(QStringLiteral("#0866FF"));
    if (k == QLatin1String("inkling")) return QColor(QStringLiteral("#F472B6"));
    if (k == QLatin1String("braid")) return QColor(QStringLiteral("#A78BFA"));
    if (k == QLatin1String("cascade")) return QColor(QStringLiteral("#76B900"));
    return QColor(QStringLiteral("#F59E0B"));
}

QString XenobraneStudioItem::displayNameForModelId(const QString &modelId) {
    const QString k = modelId.toLower();
    if (k == QLatin1String("qwen4")) return QStringLiteral("Qwen 4");
    if (k == QLatin1String("nemochonk")) return QStringLiteral("Mistral NemoChonk");
    if (k == QLatin1String("deepseek")) return QStringLiteral("DeepSeek-V4.1");
    if (k == QLatin1String("muse")) return QStringLiteral("Meta Muse Glimmer 1.5");
    if (k == QLatin1String("inkling")) return QStringLiteral("Inkling-2");
    if (k == QLatin1String("braid")) return QStringLiteral("Braid Toroid");
    if (k == QLatin1String("cascade")) return QStringLiteral("NVIDIA Nemotron Cascade 3");
    return modelId;
}

int XenobraneStudioItem::numTaps() const {
    if (!m_traces.empty() && m_traces[0].numTaps > 0) return m_traces[0].numTaps;
    return 8;
}

QStringList XenobraneStudioItem::tapLabels() const {
    if (!m_traces.empty() && !m_traces[0].tapLabels.isEmpty()) return m_traces[0].tapLabels;
    QStringList out;
    for (int d = 0; d < 8; ++d)
        out.append(QStringLiteral("D%1·%2%").arg(d).arg(int(std::round(100.0 * d / 7.0))));
    return out;
}

int XenobraneStudioItem::tokenCount() const {
    if (!m_traces.empty()) return m_traces[0].numTokens;
    return 0;
}

void XenobraneStudioItem::ensureKernel(float deg) {
    const int C = static_cast<int>(m_concepts.size());
    if (C == 0) return;
    if (std::abs(m_kernSig - deg) < 1e-4f && static_cast<int>(m_kernOff.size()) == C + 1) return;
    m_kernSig = deg;

    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::min(0.68f, rad * 2.65f);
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
        const auto &c = m_concepts[static_cast<std::size_t>(p)];
        const float ux = c.u3[0], uy = c.u3[1], uz = c.u3[2];
        const int j0 = std::clamp(int(std::round((c.lat + 1.f) * 0.5f * float(kCoarseLat - 1))), 0, kCoarseLat - 1);
        const int i0 = std::clamp(int(std::round((c.lon + 1.f) * 0.5f * float(kCoarseLon - 1))), 0, kCoarseLon - 1);
        const float cosL = std::max(0.18f, std::cos(c.lat * kLatScale));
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

void XenobraneStudioItem::evalCoarseField(const std::vector<float> &weights,
                                          std::vector<float> &outCoarse) const {
    const int C = static_cast<int>(m_concepts.size());
    outCoarse.assign(kCoarseGrid, 0.f);
    if (C == 0 || static_cast<int>(m_kernOff.size()) != C + 1) return;

    const int *off = m_kernOff.data();
    const int *cells = m_kernCell.data();
    const float *ws = m_kernW.data();
    for (int p = 0; p < C; ++p) {
        const float v = weights[static_cast<std::size_t>(p)];
        if (v <= 1e-5f) continue;
        const int a = off[p], b = off[p + 1];
        for (int idx = a; idx < b; ++idx) {
            outCoarse[static_cast<std::size_t>(cells[idx])] += ws[idx] * v;
        }
    }
    for (int g = 0; g < kCoarseGrid; ++g) {
        const float den = m_kernDen[static_cast<std::size_t>(g)];
        if (den > 1e-5f) {
            outCoarse[static_cast<std::size_t>(g)] /= (den + 0.20f);
        }
    }
}

void XenobraneStudioItem::buildDefaultAtlas() {
    m_kDim = 64;
    m_domains = {
        {QStringLiteral("Mathematics & Logic"), QColor(QStringLiteral("#38BDF8")), -0.72f, 0.42f},
        {QStringLiteral("Physics & Cosmology"), QColor(QStringLiteral("#A855F7")), -0.22f, 0.56f},
        {QStringLiteral("Systems & Code"), QColor(QStringLiteral("#76B900")), 0.34f, 0.46f},
        {QStringLiteral("Biology & Mind"), QColor(QStringLiteral("#34D399")), 0.78f, 0.22f},
        {QStringLiteral("Philosophy & Ethics"), QColor(QStringLiteral("#F59E0B")), -0.68f, -0.28f},
        {QStringLiteral("Language & Poetics"), QColor(QStringLiteral("#F472B6")), -0.14f, -0.44f},
        {QStringLiteral("History & Society"), QColor(QStringLiteral("#E4B267")), 0.38f, -0.36f},
        {QStringLiteral("Art & Music"), QColor(QStringLiteral("#60A5FA")), 0.80f, -0.46f},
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

    m_concepts.clear();
    m_uXeno.clear();
    const int C = 64;
    m_uXeno.assign(static_cast<std::size_t>(C) * m_kDim, 0.f);
    for (int d = 0; d < 8; ++d) {
        const auto &dom = m_domains[static_cast<std::size_t>(d)];
        for (int j = 0; j < 8; ++j) {
            const int id = d * 8 + j;
            const float ang = float(j) * (2.f * kPi / 8.f) + d * 0.37f;
            const float rad = 0.13f + 0.08f * float(j % 3);
            Concept c;
            c.id = id;
            c.name = QString::fromUtf8(kSeeds[d][j]);
            c.fullName = QStringLiteral("%1 · %2").arg(dom.name, c.name);
            c.domainId = d;
            c.lon = std::fmod(dom.lon + std::cos(ang) * rad + 3.f, 2.f) - 1.f;
            c.lat = clampf(dom.lat + std::sin(ang) * rad * 0.85f, -0.92f, 0.92f);
            c.canopyH = 0.28f + 0.26f * float((id * 7) % 5) / 4.f;
            const float lonR = c.lon * kPi;
            const float latR = c.lat * kLatScale;
            const float cl = std::cos(latR);
            c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
            m_concepts.push_back(c);

            float *u = m_uXeno.data() + static_cast<std::size_t>(id) * m_kDim;
            double sq = 0.0;
            for (int k = 0; k < m_kDim; ++k) {
                const float v = std::cos((k + 1) * c.lon * kPi * 0.5f + d * 0.9f) * 0.62f +
                                std::sin((k + 1) * c.lat * kPi * 0.5f + j * 0.6f) * 0.38f;
                u[k] = v;
                sq += double(v) * v;
            }
            const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
            for (int k = 0; k < m_kDim; ++k) u[k] *= inv;
        }
    }
    // Compute exact 15-NN layout fidelity on the 64-concept preview atlas
    {
        const int kNN = std::min(15, C - 1);
        std::vector<std::pair<float, int>> hd(static_cast<std::size_t>(C - 1));
        std::vector<std::pair<float, int>> ld(static_cast<std::size_t>(C - 1));
        std::vector<int> hdTop(static_cast<std::size_t>(kNN));
        double sumFid = 0.0;
        for (int i = 0; i < C; ++i) {
            const float *ui = m_uXeno.data() + static_cast<std::size_t>(i) * m_kDim;
            const auto &pi = m_concepts[static_cast<std::size_t>(i)].u3;
            int w = 0;
            for (int j = 0; j < C; ++j) {
                if (j == i) continue;
                const float *uj = m_uXeno.data() + static_cast<std::size_t>(j) * m_kDim;
                float dH = 0.f;
                for (int k = 0; k < m_kDim; ++k) dH += ui[k] * uj[k];
                const auto &pj = m_concepts[static_cast<std::size_t>(j)].u3;
                const float dL = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
                hd[static_cast<std::size_t>(w)] = {dH, j};
                ld[static_cast<std::size_t>(w)] = {dL, j};
                ++w;
            }
            auto cmp = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
                return a.first > b.first;
            };
            std::nth_element(hd.begin(), hd.begin() + kNN, hd.end(), cmp);
            std::nth_element(ld.begin(), ld.begin() + kNN, ld.end(), cmp);
            for (int r = 0; r < kNN; ++r) hdTop[static_cast<std::size_t>(r)] = hd[static_cast<std::size_t>(r)].second;
            int ov = 0;
            for (int r = 0; r < kNN; ++r) {
                const int idL = ld[static_cast<std::size_t>(r)].second;
                for (int m = 0; m < kNN; ++m) {
                    if (hdTop[static_cast<std::size_t>(m)] == idL) { ++ov; break; }
                }
            }
            const float f = float(ov) / float(kNN);
            m_concepts[static_cast<std::size_t>(i)].layoutFidelity = f;
            sumFid += double(f);
        }
        m_meanLayoutFidelity = float(sumFid / double(C));
        m_hasLayoutFidelity = true;
    }
    m_rawSims.assign(C, 0.f);
    m_curRes.assign(C, 0.f);
    m_kernSig = -1.f;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    rebuildCanopyField();
    rebuildFidelityField();
    refreshSearchResults();
}

void XenobraneStudioItem::rebuildCanopyField() {
    if (m_concepts.empty()) return;
    ensureKernel(float(m_fmriSharpness));
    std::vector<float> canW(m_concepts.size());
    for (std::size_t i = 0; i < m_concepts.size(); ++i) canW[i] = m_concepts[i].canopyH;
    evalCoarseField(canW, m_coarseCan);
    float mx = 1e-6f;
    for (float v : m_coarseCan) mx = std::max(mx, v);
    const float inv = 1.f / (mx + 1e-8f);
    for (float &v : m_coarseCan) v *= inv;
    upsampleBicubic(m_coarseCan, kCoarseLon, kCoarseLat, m_curZCan, kNLon, kNLat, false);
    m_canopyDirty = false;
}

void XenobraneStudioItem::rebuildFidelityField() {
    if (m_concepts.empty() || !m_hasLayoutFidelity) {
        m_coarseFid.assign(kCoarseGrid, 0.f);
        m_curZFid.assign(kNGrid, 0.f);
        m_fidelityDirty = false;
        return;
    }
    ensureKernel(float(m_fmriSharpness));
    const int C = static_cast<int>(m_concepts.size());
    m_coarseFid.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(m_kernOff.size()) == C + 1) {
        const int *off = m_kernOff.data();
        const int *cells = m_kernCell.data();
        const float *kw = m_kernW.data();
        for (int p = 0; p < C; ++p) {
            const float fv = clampf(m_concepts[static_cast<std::size_t>(p)].layoutFidelity, 0.f, 1.f);
            const int a = off[p], b = off[p + 1];
            for (int idx = a; idx < b; ++idx) {
                m_coarseFid[static_cast<std::size_t>(cells[idx])] += kw[idx] * fv;
            }
        }
        const float fallback = std::max(0.f, m_meanLayoutFidelity);
        for (int g = 0; g < kCoarseGrid; ++g) {
            const float den = m_kernDen[static_cast<std::size_t>(g)];
            m_coarseFid[static_cast<std::size_t>(g)] =
                (den > 1e-4f) ? clampf(m_coarseFid[static_cast<std::size_t>(g)] / den, 0.f, 1.f) : fallback;
        }
    }
    upsampleBicubic(m_coarseFid, kCoarseLon, kCoarseLat, m_curZFid, kNLon, kNLat, false);
    for (float &v : m_curZFid) v = clampf(v, 0.f, 1.f);
    m_fidelityDirty = false;
}

void XenobraneStudioItem::setBundlePath(const QString &path) {
    if (path == m_bundlePath) return;
    m_bundlePath = path;
    if (!path.isEmpty()) loadBundleFile(path);
}

bool XenobraneStudioItem::loadBundleFile(const QString &path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        m_statusText = tr("Could not open Xenobrane bundle: %1").arg(QFileInfo(path).fileName());
        emit bundleChanged();
        return false;
    }

    char magic[4] = {};
    if (f.read(magic, 4) != 4 || std::memcmp(magic, "XBRN", 4) != 0) {
        m_statusText = tr("Invalid XBRN header in %1").arg(QFileInfo(path).fileName());
        emit bundleChanged();
        return false;
    }

    std::uint32_t hdr[5] = {};  // ver, C, K, M, meta_bytes
    if (f.read(reinterpret_cast<char *>(hdr), sizeof(hdr)) != sizeof(hdr)) {
        m_statusText = tr("Truncated XBRN v2 header");
        emit bundleChanged();
        return false;
    }
    const std::uint32_t ver = hdr[0];
    const std::uint32_t C = hdr[1];
    const std::uint32_t K = hdr[2];
    const std::uint32_t M = hdr[3];
    const std::uint32_t metaBytes = hdr[4];
    if (ver != 2 || C == 0 || K == 0 || K > 1024) {
        m_statusText = tr("Expected XBRN v2 bundle with 1..1024D (found v%1, %2D)").arg(ver).arg(K);
        emit bundleChanged();
        return false;
    }

    const QByteArray metaRaw = f.read(metaBytes);
    const QJsonObject meta = QJsonDocument::fromJson(metaRaw).object();

    std::vector<float> lon(C), lat(C), can(C), uXeno(static_cast<std::size_t>(C) * K);
    const auto readFloats = [&](std::vector<float> &dst) -> bool {
        const qint64 bytes = static_cast<qint64>(dst.size() * sizeof(float));
        return f.read(reinterpret_cast<char *>(dst.data()), bytes) == bytes;
    };
    if (!readFloats(lon) || !readFloats(lat) || !readFloats(can) || !readFloats(uXeno)) {
        m_statusText = tr("Unexpected EOF reading Xenobrane consensus arrays");
        emit bundleChanged();
        return false;
    }

    // XBRN v2 stores the two alignment matrices directly after the consensus
    // vectors, before the per-model projections. Match the server summary
    // format so a file opened offline never inherits another bundle's scores.
    const auto members = meta.value(QStringLiteral("members")).toArray();
    const auto remaining = f.bytesAvailable();
    if (members.size() != M || (M && M > remaining / (2 * sizeof(float)) / M)) {
        m_statusText = tr("Invalid Xenobrane member count or truncated alignment matrices");
        emit bundleChanged();
        return false;
    }
    const auto cells = static_cast<std::size_t>(M) * M;
    std::vector<float> mnn(cells), cka(cells);
    if (cells && (!readFloats(mnn) || !readFloats(cka))) {
        m_statusText = tr("Could not read Xenobrane alignment matrices");
        emit bundleChanged();
        return false;
    }
    QStringList displayNames;
    for (const auto &member : members) {
        const auto entry = member.toObject();
        const auto id = entry.value(QStringLiteral("model_id")).toString();
        displayNames.append(entry.value(QStringLiteral("display_name")).toString(id));
    }
    const auto asList = [](const std::vector<float> &scores) {
        QVariantList result;
        result.reserve(scores.size());
        for (float score : scores)
            result.append(score);
        return result;
    };

    probes()->reset();
    m_projectionStart = f.pos();
    m_projectionFile = path;
    m_projectionTime = QFileInfo(f).lastModified().toMSecsSinceEpoch();
    m_previewTrace = true;
    m_bundlePath = path;
    m_bundleId = meta.value(QStringLiteral("bundle_id")).toString(QFileInfo(path).baseName());
    m_bundleName = meta.value(QStringLiteral("name")).toString(m_bundleId);
    m_bundleSummary = {
        {QStringLiteral("bundle_id"), m_bundleId},
        {QStringLiteral("name"), m_bundleName},
        {QStringLiteral("concept_count"), C},
        {QStringLiteral("k_dim"), K},
        {QStringLiteral("member_names"), displayNames},
        {QStringLiteral("mnn25_matrix"), asList(mnn)},
        {QStringLiteral("cka_matrix"), asList(cka)}
    };
    m_famTag = QStringLiteral("XBRN-v2 · %1C · %2D · %3M").arg(C).arg(K).arg(M);
    m_kDim = static_cast<int>(K);
    m_uXeno = std::move(uXeno);

    // Optional per-concept 15-NN layout fidelity metadata
    std::vector<float> fidVals;
    m_hasLayoutFidelity = false;
    m_meanLayoutFidelity = -1.f;
    if (meta.contains(QStringLiteral("layout_fidelity_u8_b64")) &&
        meta.value(QStringLiteral("layout_fidelity_u8_b64")).isString()) {
        const QByteArray fidRaw =
            QByteArray::fromBase64(meta.value(QStringLiteral("layout_fidelity_u8_b64")).toString().toLatin1());
        if (static_cast<std::size_t>(fidRaw.size()) >= C) {
            fidVals.resize(C);
            double sumF = 0.0;
            for (std::uint32_t i = 0; i < C; ++i) {
                const float fv = float(static_cast<std::uint8_t>(fidRaw[int(i)])) / 255.0f;
                fidVals[i] = fv;
                sumF += double(fv);
            }
            m_hasLayoutFidelity = true;
            m_meanLayoutFidelity = float(sumF / double(C));
        }
    } else if (meta.contains(QStringLiteral("layout_fidelity")) &&
               meta.value(QStringLiteral("layout_fidelity")).isArray()) {
        const QJsonArray farr = meta.value(QStringLiteral("layout_fidelity")).toArray();
        if (static_cast<std::size_t>(farr.size()) >= C) {
            fidVals.resize(C);
            double sumF = 0.0;
            for (std::uint32_t i = 0; i < C; ++i) {
                const float fv = clampf(float(farr[int(i)].toDouble(0.0)), 0.f, 1.f);
                fidVals[i] = fv;
                sumF += double(fv);
            }
            m_hasLayoutFidelity = true;
            m_meanLayoutFidelity = float(sumF / double(C));
        }
    }
    if (meta.contains(QStringLiteral("mean_layout_fidelity")) &&
        meta.value(QStringLiteral("mean_layout_fidelity")).isDouble()) {
        const double mf = meta.value(QStringLiteral("mean_layout_fidelity")).toDouble(-1.0);
        if (mf >= 0.0) {
            m_meanLayoutFidelity = clampf(float(mf), 0.f, 1.f);
            if (!m_hasLayoutFidelity && !fidVals.empty()) m_hasLayoutFidelity = true;
        }
    }

    // Parse per-member spectral diagnostics (effective_rank, variance_captured, etc.)
    m_memberStats.clear();
    for (const auto &mv : meta.value(QStringLiteral("members")).toArray()) {
        if (!mv.isObject()) continue;
        const QJsonObject jm = mv.toObject();
        QVariantMap sm;
        const QString mid = jm.value(QStringLiteral("model_id")).toString();
        sm.insert(QStringLiteral("model_id"), mid);
        sm.insert(QStringLiteral("display_name"),
                  jm.value(QStringLiteral("display_name")).toString(displayNameForModelId(mid)));
        sm.insert(QStringLiteral("theme_hex"),
                  jm.value(QStringLiteral("theme_hex")).toString(colorForModelId(mid).name()));
        sm.insert(QStringLiteral("hidden_dim"), jm.value(QStringLiteral("hidden_dim")).toInt(0));
        sm.insert(QStringLiteral("num_taps"), jm.value(QStringLiteral("num_taps")).toInt(0));
        sm.insert(QStringLiteral("lofo_mnn25"), jm.value(QStringLiteral("lofo_mnn25")).toDouble(0.0));
        sm.insert(QStringLiteral("consensus_cka"), jm.value(QStringLiteral("consensus_cka")).toDouble(0.0));
        sm.insert(QStringLiteral("variance_captured"), jm.value(QStringLiteral("variance_captured")).toDouble(-1.0));
        sm.insert(QStringLiteral("effective_rank"), jm.value(QStringLiteral("effective_rank")).toDouble(-1.0));
        sm.insert(QStringLiteral("participation_ratio"), jm.value(QStringLiteral("participation_ratio")).toDouble(-1.0));
        sm.insert(QStringLiteral("tap_labels"), jm["tap_labels"].toVariant());
        m_memberStats.append(sm);
    }

    m_domains.clear();
    for (const auto &dv : meta.value(QStringLiteral("domains")).toArray()) {
        const QJsonObject d = dv.toObject();
        m_domains.push_back({d.value(QStringLiteral("n")).toString(),
                             QColor(d.value(QStringLiteral("c")).toString(QStringLiteral("#94A3B8"))),
                             float(d.value(QStringLiteral("lon")).toDouble()),
                             float(d.value(QStringLiteral("lat")).toDouble())});
    }

    m_concepts.clear();
    m_concepts.reserve(C);
    const QJsonArray cArr = meta.value(QStringLiteral("concepts")).toArray();
    for (std::uint32_t i = 0; i < C; ++i) {
        const QJsonObject cj = (i < static_cast<std::uint32_t>(cArr.size())) ? cArr[int(i)].toObject() : QJsonObject{};
        Concept c;
        c.id = static_cast<int>(i);
        c.name = cj.value(QStringLiteral("n")).toString(QStringLiteral("Concept %1").arg(i));
        c.fullName = cj.value(QStringLiteral("fn")).toString(c.name);
        c.domainId = cj.value(QStringLiteral("d")).toInt(0);
        c.lon = lon[i];
        c.lat = lat[i];
        c.canopyH = can[i];
        c.layoutFidelity = (i < fidVals.size()) ? fidVals[i] : -1.f;
        const float lonR = c.lon * kPi;
        const float latR = c.lat * kLatScale;
        const float cl = std::cos(latR);
        c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
        m_concepts.push_back(std::move(c));
    }

    m_rawSims.assign(C, 0.f);
    m_curRes.assign(C, 0.f);
    m_kernSig = -1.f;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    m_bundleLoaded = true;
    m_statusText = tr("%1 · %2 concepts · %3 models · %4D consensus")
                       .arg(m_bundleName)
                       .arg(C)
                       .arg(M)
                       .arg(K);
    rebuildCanopyField();
    rebuildFidelityField();
    refreshSearchResults();
    recomputeActiveFields(true);
    emit bundleChanged();
    update();
    return true;
}

void XenobraneStudioItem::rebuildAllEma() {
    const float beta = float(m_emaBeta);
    for (auto &tr : m_traces) {
        tr.zEma = tr.zProj;
        if (beta < 0.01f || tr.numTokens <= 1 || tr.numTaps <= 0 || tr.kDim <= 0) continue;
        for (int t = 1; t < tr.numTokens; ++t) {
            for (int d = 0; d < tr.numTaps; ++d) {
                const std::size_t prevOff = (static_cast<std::size_t>(t - 1) * tr.numTaps + d) * tr.kDim;
                const std::size_t curOff = (static_cast<std::size_t>(t) * tr.numTaps + d) * tr.kDim;
                if (curOff + tr.kDim > tr.zEma.size()) continue;
                float sq = 0.f;
                for (int k = 0; k < tr.kDim; ++k) {
                    const float v = beta * tr.zEma[prevOff + k] + (1.f - beta) * tr.zProj[curOff + k];
                    tr.zEma[curOff + k] = v;
                    sq += v * v;
                }
                const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
                for (int k = 0; k < tr.kDim; ++k) tr.zEma[curOff + k] *= inv;
            }
        }
    }
}

void XenobraneStudioItem::rebuildTokenList() {
    m_flightTokens.clear();
    if (m_traces.empty()) {
        emit flightTokensChanged();
        return;
    }
    const auto &ref = m_traces[0];
    const int n = ref.numTokens;
    for (int i = 0; i < n; ++i) {
        const QString tok = (i < ref.tokenTexts.size()) ? ref.tokenTexts[i] : QStringLiteral("#%1").arg(i);
        QVariantMap m;
        m.insert(QStringLiteral("idx"), i);
        m.insert(QStringLiteral("tok"), tok);
        m.insert(QStringLiteral("thinking"), tok.startsWith(QLatin1String("[THINK")));
        m_flightTokens.append(m);
    }
    emit flightTokensChanged();
}

void XenobraneStudioItem::sampleTraceZ(const ModelTrace &tr, double tFrac, double dFrac,
                                       std::vector<float> &outZ) const {
    const int K = tr.kDim;
    outZ.assign(static_cast<std::size_t>(K), 0.f);
    if (tr.numTokens <= 0 || tr.numTaps <= 0 || K <= 0 || tr.zEma.empty()) return;

    const double tf = std::clamp(tFrac, 0.0, 1.0) * double(std::max(0, tr.numTokens - 1));
    const double df = std::clamp(dFrac, 0.0, 1.0) * double(std::max(0, tr.numTaps - 1));
    const int t0 = std::clamp(int(std::floor(tf)), 0, tr.numTokens - 1);
    const int t1 = std::min(tr.numTokens - 1, t0 + 1);
    const float ut = float(tf - double(t0));
    const int d0 = std::clamp(int(std::floor(df)), 0, tr.numTaps - 1);
    const int d1 = std::min(tr.numTaps - 1, d0 + 1);
    const float ud = float(df - double(d0));

    const auto ptr = [&](int t, int d) -> const float * {
        const std::size_t off = (static_cast<std::size_t>(t) * tr.numTaps + d) * K;
        return (off + K <= tr.zEma.size()) ? (tr.zEma.data() + off) : nullptr;
    };
    const float *z00 = ptr(t0, d0);
    const float *z10 = ptr(t1, d0);
    const float *z01 = ptr(t0, d1);
    const float *z11 = ptr(t1, d1);
    if (!z00 || !z10 || !z01 || !z11) return;

    float sq = 0.f;
    for (int k = 0; k < K; ++k) {
        const float v0 = z00[k] * (1.f - ut) + z10[k] * ut;
        const float v1 = z01[k] * (1.f - ut) + z11[k] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        outZ[static_cast<std::size_t>(k)] = v;
        sq += v * v;
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < K; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
}

void XenobraneStudioItem::evalZToCoarse(const float *z, int kDim, std::vector<float> &outCoarse,
                                        bool captureActiveSims, QString *topConceptOut,
                                        float *peakOut) {
    outCoarse.assign(kCoarseGrid, 0.f);
    const int C = static_cast<int>(m_concepts.size());
    if (C == 0 || kDim <= 0 || static_cast<int>(m_uXeno.size()) < C * m_kDim) return;

    ensureKernel(float(m_fmriSharpness));
    const int K = std::min(kDim, m_kDim);
    std::vector<float> sims(static_cast<std::size_t>(C), 0.f);
    float meanR = 0.f;
    float bestScore = -1e9f;
    int bestId = -1;
    for (int i = 0; i < C; ++i) {
        const float *u = m_uXeno.data() + static_cast<std::size_t>(i) * m_kDim;
        float dot = 0.f;
        for (int k = 0; k < K; ++k) dot += u[k] * z[k];
        sims[static_cast<std::size_t>(i)] = dot;
        meanR += dot;
        if (dot > bestScore) {
            bestScore = dot;
            bestId = i;
        }
    }
    meanR /= float(C);

    if (topConceptOut && bestId >= 0) *topConceptOut = m_concepts[static_cast<std::size_t>(bestId)].name;
    if (peakOut) *peakOut = std::max(0.f, bestScore);

    std::vector<float> res(static_cast<std::size_t>(C), 0.f);
    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, sims[static_cast<std::size_t>(i)] - meanR);
        res[static_cast<std::size_t>(i)] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    const float invE = 1.f / maxEx;
    for (int i = 0; i < C; ++i) {
        const float v = res[static_cast<std::size_t>(i)];
        if (v > 1e-5f) {
            const float u = v * invE;
            res[static_cast<std::size_t>(i)] = u * std::sqrt(u);
        }
    }

    evalCoarseField(res, outCoarse);
    float maxG = 0.05f;
    for (float v : outCoarse) maxG = std::max(maxG, v);
    const float invG = 1.f / maxG;
    for (float &v : outCoarse) v = clampf(v * invG, 0.f, 1.f);

    if (captureActiveSims) {
        m_rawSims = std::move(sims);
        m_curRes = std::move(res);
        const int nTop = std::min(10, C);
        int topIdx[10]{};
        float topVal[10];
        for (int r = 0; r < nTop; ++r) topVal[r] = -9.f;
        for (int i = 0; i < C; ++i) {
            const float v = m_rawSims[static_cast<std::size_t>(i)];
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

void XenobraneStudioItem::ingestFlightResult(const QVariantMap &result) {
    probes()->reset();
    m_flightBundleId = result.value("bundle_id").toString();
    m_previewTrace = false;
    m_traces.clear();
    m_visibleModels.clear();
    const int kDim = result.value(QStringLiteral("k_dim"), m_kDim > 0 ? m_kDim : 64).toInt();
    const double topMeanOob = result.value(QStringLiteral("mean_out_of_brane"), -1.0).toDouble();

    for (const QVariant &tv : result.value(QStringLiteral("traces")).toList()) {
        const QVariantMap tm = tv.toMap();
        ModelTrace tr;
        tr.modelId = tm.value(QStringLiteral("model_id")).toString();
        tr.displayName = tm.value(QStringLiteral("display_name"), displayNameForModelId(tr.modelId)).toString();
        const QString hex = tm.value(QStringLiteral("theme_hex")).toString();
        tr.color = hex.isEmpty() ? colorForModelId(tr.modelId) : QColor(hex);
        tr.numTokens = tm.value(QStringLiteral("num_tokens")).toInt();
        tr.numTaps = tm.value(QStringLiteral("num_taps")).toInt();
        tr.kDim = tm.value(QStringLiteral("k_dim"), kDim).toInt();
        for (const QVariant &tl : tm.value(QStringLiteral("tap_labels")).toList())
            tr.tapLabels.append(tl.toString());
        for (const QVariant &tt : tm.value(QStringLiteral("token_texts")).toList())
            tr.tokenTexts.append(tt.toString());

        const QByteArray raw = QByteArray::fromBase64(tm.value(QStringLiteral("z_proj_b64")).toString().toLatin1());
        const std::size_t nFloats = static_cast<std::size_t>(raw.size()) / sizeof(float);
        tr.zProj.resize(nFloats);
        if (nFloats > 0) std::memcpy(tr.zProj.data(), raw.constData(), nFloats * sizeof(float));

        // Optional per-token/tap Out-of-Brane Energy Ratio (||h_perp|| / ||h_c||)
        const QString oobB64 = tm.value(QStringLiteral("out_of_brane_b64")).toString();
        if (!oobB64.isEmpty()) {
            const QByteArray oRaw = QByteArray::fromBase64(oobB64.toLatin1());
            const std::size_t nOob = static_cast<std::size_t>(oRaw.size()) / sizeof(float);
            tr.outOfBrane.resize(nOob);
            if (nOob > 0) {
                std::memcpy(tr.outOfBrane.data(), oRaw.constData(), nOob * sizeof(float));
                double sumO = 0.0;
                int cntO = 0;
                for (float v : tr.outOfBrane) {
                    if (std::isfinite(v) && v >= 0.f) {
                        sumO += double(clampf(v, 0.f, 1.f));
                        ++cntO;
                    }
                }
                if (cntO > 0) tr.meanOutOfBrane = float(sumO / double(cntO));
            }
        } else if (tm.contains(QStringLiteral("out_of_brane"))) {
            const QVariantList oList = tm.value(QStringLiteral("out_of_brane")).toList();
            tr.outOfBrane.reserve(static_cast<std::size_t>(oList.size()));
            double sumO = 0.0;
            int cntO = 0;
            for (const QVariant &ov : oList) {
                bool ok = false;
                const double dv = ov.toDouble(&ok);
                const float fv = ok ? clampf(float(dv), 0.f, 1.f) : -1.f;
                tr.outOfBrane.push_back(fv);
                if (fv >= 0.f) { sumO += double(fv); ++cntO; }
            }
            if (cntO > 0) tr.meanOutOfBrane = float(sumO / double(cntO));
        }
        if (tm.contains(QStringLiteral("mean_out_of_brane"))) {
            const double mo = tm.value(QStringLiteral("mean_out_of_brane"), -1.0).toDouble();
            if (mo >= 0.0) tr.meanOutOfBrane = clampf(float(mo), 0.f, 1.f);
        } else if (tr.meanOutOfBrane < 0.f && topMeanOob >= 0.0) {
            tr.meanOutOfBrane = clampf(float(topMeanOob), 0.f, 1.f);
        }

        m_visibleModels.append(tr.modelId);
        m_traces.push_back(std::move(tr));
    }

    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;
    m_focusModel.clear();

    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    rebuildAllEma();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::loadPreviewFlight(const QString &prompt, const QStringList &modelIds) {
    probes()->reset();
    m_previewTrace = true;
    m_traces.clear();
    m_visibleModels.clear();
    QStringList words = prompt.split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (words.size() < 6) {
        words = {QStringLiteral("[THINK]"), QStringLiteral("How"), QStringLiteral("geometric"),
                 QStringLiteral("symmetry"), QStringLiteral("unifies"), QStringLiteral("[/THINK]"),
                 QStringLiteral("neural"), QStringLiteral("manifolds"), QStringLiteral("across"),
                 QStringLiteral("cortical"), QStringLiteral("depths"), QStringLiteral("and"),
                 QStringLiteral("attractors.")};
    }
    const int nTok = std::clamp(static_cast<int>(words.size()), 6, 20);
    const int nTaps = 6;

    for (int mi = 0; mi < modelIds.size(); ++mi) {
        const QString mid = modelIds[mi];
        ModelTrace tr;
        tr.modelId = mid;
        tr.displayName = displayNameForModelId(mid);
        tr.color = colorForModelId(mid);
        tr.numTokens = nTok;
        tr.numTaps = nTaps;
        tr.kDim = m_kDim;
        for (int d = 0; d < nTaps; ++d)
            tr.tapLabels.append(QStringLiteral("D%1·%2%").arg(d).arg(int(std::round(100.0 * d / (nTaps - 1)))));
        for (int t = 0; t < nTok; ++t)
            tr.tokenTexts.append(t < words.size() ? words[t] : QStringLiteral("tok%1").arg(t));

        tr.zProj.resize(static_cast<std::size_t>(nTok) * nTaps * m_kDim, 0.f);
        const int C = static_cast<int>(m_concepts.size());
        for (int t = 0; t < nTok; ++t) {
            // Shared consensus peak + slight per-model divergence so overlay & diff modes look rich and authentic!
            const int cShared = (t * 5 + 12) % std::max(1, C);
            const int cModel = (cShared + mi * 3 + 7) % std::max(1, C);
            for (int d = 0; d < nTaps; ++d) {
                const float alpha = float(d) / float(std::max(1, nTaps - 1));
                float *dst = tr.zProj.data() + (static_cast<std::size_t>(t) * nTaps + d) * m_kDim;
                const float *uS = m_uXeno.data() + static_cast<std::size_t>(cShared) * m_kDim;
                const float *uM = m_uXeno.data() + static_cast<std::size_t>(cModel) * m_kDim;
                double sq = 0.0;
                for (int k = 0; k < m_kDim; ++k) {
                    const float v = (0.72f - 0.18f * alpha) * uS[k] + (0.32f + 0.28f * alpha) * uM[k];
                    dst[k] = v;
                    sq += double(v) * v;
                }
                const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
                for (int k = 0; k < m_kDim; ++k) dst[k] *= inv;
            }
        }
        m_visibleModels.append(mid);
        m_traces.push_back(std::move(tr));
    }
    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;
    m_focusModel.clear();

    m_depthFrac = 0.60;
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_tokenFrac = 1.0;
    m_playT = double(std::max(0, tokenCount() - 1));

    rebuildAllEma();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::recomputeActiveFields(bool emitSignals) {
    if (m_canopyDirty) rebuildCanopyField();
    if (m_fidelityDirty) rebuildFidelityField();

    m_traceSummaries.clear();
    m_activeGhosts.clear();
    const int C = static_cast<int>(m_concepts.size());
    const int nL = numTaps();
    const double maxD = double(std::max(0, nL - 1));
    const double clampedD = std::clamp(m_depthT, 0.0, maxD);
    const int dRnd = std::clamp(int(std::round(clampedD)), 0, std::max(0, nL - 1));

    // Helper: pick top concept lon/lat for a vector z
    auto peakLonLatOfZ = [&](const float *z, int kDim) -> QPointF {
        if (C == 0 || static_cast<int>(m_uXeno.size()) < C * m_kDim) return QPointF(0, 0);
        const int stride = std::max(1, C / 192);
        const int K = std::min(kDim, m_kDim);
        float bestS = -1e9f;
        int bestC = 0;
        for (int ci = 0; ci < C; ci += stride) {
            const float *u = m_uXeno.data() + static_cast<std::size_t>(ci) * m_kDim;
            float dot = 0.f;
            for (int k = 0; k < K; ++k) dot += u[k] * z[k];
            if (dot > bestS) {
                bestS = dot;
                bestC = ci;
            }
        }
        return QPointF(m_concepts[static_cast<std::size_t>(bestC)].lon,
                       m_concepts[static_cast<std::size_t>(bestC)].lat);
    };

    // 1. Evaluate each model trace at active (tokenFrac, depthFrac) + build ribbons & depth pillar
    std::vector<float> consensusZ(static_cast<std::size_t>(m_kDim), 0.f);
    int nVisTraces = 0;
    const ModelTrace *focusTr = nullptr;
    const ModelTrace *traceA = nullptr;
    const ModelTrace *traceB = nullptr;

    std::vector<float> tmpZ;
    for (auto &tr : m_traces) {
        if (tr.numTokens <= 0 || tr.numTaps <= 0 || tr.kDim <= 0) continue;
        sampleTraceZ(tr, m_tokenFrac, m_depthFrac, tmpZ);

        evalZToCoarse(tmpZ.data(), tr.kDim, tr.activeCoarse, false, &tr.topConceptName, &tr.peakResonance);

        const int tIdx = std::clamp(int(std::round(m_tokenFrac * (tr.numTokens - 1))), 0, tr.numTokens - 1);
        const int dIdx = std::clamp(int(std::round(m_depthFrac * (tr.numTaps - 1))), 0, tr.numTaps - 1);
        tr.activeDepthLabel = (dIdx < tr.tapLabels.size()) ? tr.tapLabels[dIdx] : QStringLiteral("D%1").arg(dIdx);
        tr.activeTokenText = (tIdx < tr.tokenTexts.size()) ? tr.tokenTexts[tIdx] : QStringLiteral("#%1").arg(tIdx);

        // Ribbon up to active token at current depth
        tr.ribbonLonLat.clear();
        for (int t = 0; t <= tIdx; ++t) {
            const std::size_t off = (static_cast<std::size_t>(t) * tr.numTaps + dIdx) * tr.kDim;
            if (off + tr.kDim > tr.zEma.size()) break;
            tr.ribbonLonLat.push_back(peakLonLatOfZ(tr.zEma.data() + off, tr.kDim));
        }
        // Depth pillar at active token across all depths
        tr.pillarLonLat.clear();
        for (int d = 0; d < tr.numTaps; ++d) {
            const std::size_t off = (static_cast<std::size_t>(tIdx) * tr.numTaps + d) * tr.kDim;
            if (off + tr.kDim > tr.zEma.size()) break;
            tr.pillarLonLat.push_back(peakLonLatOfZ(tr.zEma.data() + off, tr.kDim));
        }

        const bool vis = m_visibleModels.contains(tr.modelId);
        if (vis) {
            const int K = std::min(tr.kDim, m_kDim);
            for (int k = 0; k < K; ++k) consensusZ[static_cast<std::size_t>(k)] += tmpZ[static_cast<std::size_t>(k)];
            ++nVisTraces;
        }
        if (tr.modelId == m_modelA) traceA = &tr;
        if (tr.modelId == m_modelB) traceB = &tr;
        if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) focusTr = &tr;

        // Sample active Out-of-Brane energy ratio at (tIdx, dIdx)
        tr.activeOutOfBrane = tr.meanOutOfBrane;
        const std::size_t oobIdx = static_cast<std::size_t>(tIdx) * static_cast<std::size_t>(tr.numTaps) +
                                   static_cast<std::size_t>(dIdx);
        if (oobIdx < tr.outOfBrane.size() && tr.outOfBrane[oobIdx] >= 0.f) {
            tr.activeOutOfBrane = clampf(tr.outOfBrane[oobIdx], 0.f, 1.f);
        }

        QVariantMap sum;
        sum.insert(QStringLiteral("model_id"), tr.modelId);
        sum.insert(QStringLiteral("display_name"), tr.displayName);
        sum.insert(QStringLiteral("color"), tr.color.name());
        sum.insert(QStringLiteral("visible"), vis);
        sum.insert(QStringLiteral("depth_label"), tr.activeDepthLabel);
        sum.insert(QStringLiteral("token_text"), tr.activeTokenText);
        sum.insert(QStringLiteral("top_concept"), tr.topConceptName);
        sum.insert(QStringLiteral("peak"), double(tr.peakResonance));
        sum.insert(QStringLiteral("out_of_brane"), double(tr.activeOutOfBrane));
        sum.insert(QStringLiteral("mean_out_of_brane"), double(tr.meanOutOfBrane));
        m_traceSummaries.append(sum);
    }
    if (!traceA && !m_traces.empty()) traceA = &m_traces[0];
    if (!traceB && m_traces.size() >= 2) traceB = &m_traces[1];

    // Aggregate live Out-of-Brane ratio for focus model or visible consensus
    if (focusTr) {
        m_liveOutOfBrane = double(focusTr->activeOutOfBrane);
    } else {
        double sumO = 0.0;
        int cntO = 0;
        for (const auto &tr : m_traces) {
            if (!m_visibleModels.contains(tr.modelId)) continue;
            if (tr.activeOutOfBrane >= 0.f) {
                sumO += double(tr.activeOutOfBrane);
                ++cntO;
            }
        }
        m_liveOutOfBrane = (cntO > 0) ? (sumO / double(cntO)) : -1.0;
    }

    // 2. Build active consensus / focus z vector (with 0ms sculpt preview perturbation!)
    std::vector<float> activeZ(static_cast<std::size_t>(m_kDim), 0.f);
    if (focusTr) {
        sampleTraceZ(*focusTr, m_tokenFrac, m_depthFrac, activeZ);
    } else if (nVisTraces > 0) {
        float sq = 0.f;
        for (int k = 0; k < m_kDim; ++k) sq += consensusZ[k] * consensusZ[k];
        const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
        for (int k = 0; k < m_kDim; ++k) activeZ[k] = consensusZ[k] * inv;
    }

    if (!m_pins.empty() && !activeZ.empty()) {
        for (const auto &pin : m_pins) {
            if (std::abs(pin.deltaBeta) < 0.03 || static_cast<int>(pin.zVec.size()) < m_kDim) continue;
            const float s = clampf(float(pin.deltaBeta), -2.0f, 2.0f);
            if (s > 0.f) {
                const float w = 0.26f * s;
                for (int k = 0; k < m_kDim; ++k) activeZ[k] += w * pin.zVec[k];
            } else {
                float dot = 0.f;
                for (int k = 0; k < m_kDim; ++k) dot += activeZ[k] * pin.zVec[k];
                const float proj = std::max(0.f, dot) * clampf(-s, 0.f, 1.85f) + 0.14f * (-s);
                for (int k = 0; k < m_kDim; ++k) activeZ[k] -= proj * pin.zVec[k];
            }
        }
        float sq = 0.f;
        for (int k = 0; k < m_kDim; ++k) sq += activeZ[k] * activeZ[k];
        const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
        for (int k = 0; k < m_kDim; ++k) activeZ[k] *= inv;
    }

    // 3. Evaluate active terrain + Top-10 Live Neuralese Mind Reader
    m_curTerrainDiverging = false;
    if (m_compareMode == QLatin1String("diff") && traceA && traceB &&
        traceA->activeCoarse.size() == kCoarseGrid && traceB->activeCoarse.size() == kCoarseGrid) {
        evalZToCoarse(activeZ.data(), m_kDim, m_coarseAct, true);
        std::vector<float> diffCoarse(kCoarseGrid, 0.f);
        for (int g = 0; g < kCoarseGrid; ++g) {
            diffCoarse[g] = clampf((traceA->activeCoarse[g] - traceB->activeCoarse[g]) * 1.45f, -1.f, 1.f);
        }
        upsampleBicubic(diffCoarse, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat, true);
        m_curTerrainDiverging = true;
        m_divPosCol = traceA->color;
        m_divNegCol = traceB->color;
    } else if (m_compareMode == QLatin1String("consensus_delta") && traceA &&
               traceA->activeCoarse.size() == kCoarseGrid) {
        evalZToCoarse(activeZ.data(), m_kDim, m_coarseAct, true);
        std::vector<float> deltaCoarse(kCoarseGrid, 0.f);
        for (int g = 0; g < kCoarseGrid; ++g) {
            deltaCoarse[g] = clampf((traceA->activeCoarse[g] - m_coarseAct[g]) * 1.55f, -1.f, 1.f);
        }
        upsampleBicubic(deltaCoarse, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat, true);
        m_curTerrainDiverging = true;
        m_divPosCol = traceA->color;
        m_divNegCol = QColor(QStringLiteral("#F59E0B"));
    } else if (nVisTraces > 0 || focusTr) {
        evalZToCoarse(activeZ.data(), m_kDim, m_coarseAct, true);
        upsampleBicubic(m_coarseAct, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat, false);
    } else {
        m_coarseAct = m_coarseCan;
        for (float &v : m_coarseAct) v *= 0.55f;
        upsampleBicubic(m_coarseAct, kCoarseLon, kCoarseLat, m_curZAct, kNLon, kNLat, false);
    }

    // 4. Build Full Cortical Stack / L±1 Ghost Layers (upper cyan L+1, lower coral L-1)
    if (nL > 1 && !m_traces.empty()) {
        const float rawGap = float(m_stackGap);
        const float effGap = (m_fullStack && nL > 8) ? (rawGap * (8.f / float(nL))) : rawGap;
        const QStringList labels = tapLabels();

        auto buildLayerGhost = [&](int li, float yOff, float fade) {
            std::vector<float> layerZ(static_cast<std::size_t>(m_kDim), 0.f);
            const double lf = double(li) / double(std::max(1, nL - 1));
            int cnt = 0;
            for (const auto &tr : m_traces) {
                if (focusTr && &tr != focusTr) continue;
                if (!focusTr && !m_visibleModels.contains(tr.modelId)) continue;
                sampleTraceZ(tr, m_tokenFrac, lf, tmpZ);
                const int K = std::min(tr.kDim, m_kDim);
                for (int k = 0; k < K; ++k) layerZ[k] += tmpZ[k];
                ++cnt;
            }
            if (cnt > 0) {
                float sq = 0.f;
                for (int k = 0; k < m_kDim; ++k) sq += layerZ[k] * layerZ[k];
                const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
                for (int k = 0; k < m_kDim; ++k) layerZ[k] *= inv;
            }
            GhostLayer gl;
            gl.layerIdx = li;
            gl.yOff = yOff;
            gl.hScale = kGhostHScale;
            const bool isUp = (yOff > 0.f);
            gl.r = isUp ? 56 : 250;
            gl.g = isUp ? 189 : 122;
            gl.b = isUp ? 248 : 107;
            gl.alpha = int(fade * 255.f);
            gl.label = (li < labels.size()) ? labels[li] : QStringLiteral("D%1").arg(li);
            evalZToCoarse(layerZ.data(), m_kDim, gl.coarse, false);
            m_activeGhosts.push_back(std::move(gl));
        };

        if (m_fullStack) {
            for (int li = 0; li < nL; ++li) {
                const float diff = float(li) - float(clampedD);
                if (std::abs(diff) < 0.25f) continue;
                const float fade = std::max(0.28f, 0.72f - std::abs(diff) * 0.06f);
                buildLayerGhost(li, diff * effGap, fade);
            }
        } else if (m_showAdjGhosts) {
            if (clampedD > 0.05) {
                const int lDn = std::clamp(int(std::round(std::max(0.0, clampedD - 1.0))), 0, nL - 1);
                buildLayerGhost(lDn, -rawGap, float(std::min(1.0, clampedD)) * 0.62f);
            }
            if (clampedD < maxD - 0.05) {
                const int lUp = std::clamp(int(std::round(std::min(maxD, clampedD + 1.0))), 0, nL - 1);
                buildLayerGhost(lUp, +rawGap, float(std::min(1.0, maxD - clampedD)) * 0.66f);
            }
        }
    }

    // 5. Populate Top-10 Live Neuralese Mind Reader
    m_topConcepts.clear();
    if (!m_top10.empty() && static_cast<int>(m_rawSims.size()) == C) {
        const float denom = std::max(0.25f, m_rawSims[static_cast<std::size_t>(m_top10[0])]);
        for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
            const int id = m_top10[static_cast<std::size_t>(rank)];
            const float v = m_rawSims[static_cast<std::size_t>(id)];
            const auto &c = m_concepts[static_cast<std::size_t>(id)];
            QString barCol = (rank < 3 ? QStringLiteral("#F59E0B")
                                       : (rank < 6 ? QStringLiteral("#38BDF8") : QStringLiteral("#A855F7")));
            if (c.domainId >= 0 && std::size_t(c.domainId) < m_domains.size()) {
                barCol = m_domains[static_cast<std::size_t>(c.domainId)].color.name();
            }
            QVariantMap m;
            m.insert(QStringLiteral("id"), id);
            m.insert(QStringLiteral("rank"), rank + 1);
            m.insert(QStringLiteral("name"), c.name);
            m.insert(QStringLiteral("domain"),
                     (c.domainId >= 0 && std::size_t(c.domainId) < m_domains.size())
                         ? shortDomainLabel(m_domains[static_cast<std::size_t>(c.domainId)].name)
                         : QString());
            m.insert(QStringLiteral("cos"), double(v));
            m.insert(QStringLiteral("pct"), double(clampf(v / denom, 0.05f, 1.0f)));
            m.insert(QStringLiteral("color"), barCol);
            m_topConcepts.append(m);
        }
    }

    // 6. Update HUD Title & Step Label
    const QStringList labels = tapLabels();
    const QString dLbl = (dRnd < labels.size()) ? labels[dRnd] : QStringLiteral("D%1").arg(dRnd);
    const int nTok = tokenCount();
    const int tCur = nTok > 0 ? std::clamp(int(std::round(m_playT)), 0, nTok - 1) : 0;
    const QString tokTxt = (!m_traces.empty() && tCur < m_traces[0].tokenTexts.size())
                               ? m_traces[0].tokenTexts[tCur]
                               : QStringLiteral("idle");
    const QString scopeTag = focusTr ? focusTr->displayName
                                     : QStringLiteral("Consensus (%1M)").arg(nVisTraces);

    m_stepLabel = QStringLiteral("Tok %1/%2 \"%3\" · %4 · %5")
                      .arg(tCur + 1)
                      .arg(std::max(1, nTok))
                      .arg(tokTxt, dLbl, scopeTag);

    const QString oobTag = (m_liveOutOfBrane >= 0.0)
                               ? QStringLiteral(" · OOB %1%").arg(m_liveOutOfBrane * 100.0, 0, 'f', 1)
                               : QString();
    if (!m_top10.empty()) {
        const int bestId = m_top10[0];
        m_hudTitle = QStringLiteral("[%1 · %2 #%3] \"%4\" → Peak: %5 (cos=%6)%7")
                         .arg(dLbl, scopeTag)
                         .arg(tCur + 1)
                         .arg(tokTxt, m_concepts[static_cast<std::size_t>(bestId)].name)
                         .arg(m_rawSims[static_cast<std::size_t>(bestId)], 0, 'f', 2)
                         .arg(oobTag);
    } else {
        m_hudTitle = QStringLiteral("%1 · %2 · Hover brane to inspect %3 concepts")
                         .arg(m_bundleName, dLbl)
                         .arg(C);
    }

    m_fbDirty = true;
    if (emitSignals) emit flightChanged();
}

void XenobraneStudioItem::tickAnimation() {
    if (!isVisible()) return;
    constexpr double dt = 0.016;
    m_animSec += dt;
    bool needUpdate = false;
    bool dirtyField = false;

    const double maxD = double(std::max(0, numTaps() - 1));
    const int nTok = tokenCount();

    if (m_playingFlight && nTok > 1) {
        m_playT += dt * 2.2 * m_flightSpeed;
        if (m_playT >= double(nTok - 1)) {
            if (m_loopPlayback) m_playT = 0.0;
            else {
                m_playT = double(nTok - 1);
                m_playingFlight = false;
            }
        }
        m_tokenFrac = m_playT / double(nTok - 1);
        dirtyField = true;
    }
    if (m_playingOrbit && maxD > 0.0) {
        m_depthT += dt * 1.05 * m_flightSpeed;
        if (m_depthT >= maxD) {
            if (m_loopPlayback) m_depthT = 0.0;
            else {
                m_depthT = maxD;
                m_playingOrbit = false;
            }
        }
        m_depthFrac = m_depthT / maxD;
        dirtyField = true;
    }
    if (m_sweepingLayers && maxD > 0.0) {
        m_depthT += dt * 1.15 * m_flightSpeed * m_sweepDir;
        if (m_depthT >= maxD) {
            m_depthT = maxD;
            m_sweepDir = -1.0;
        } else if (m_depthT <= 0.0) {
            m_depthT = 0.0;
            m_sweepDir = 1.0;
        }
        m_depthFrac = m_depthT / maxD;
        dirtyField = true;
    }
    if (dirtyField) {
        recomputeActiveFields(true);
        needUpdate = true;
    }
    if (std::abs(m_wrapAmt - m_wrapTarget) > 0.001) {
        const double s = m_wrapTarget > m_wrapAmt ? 1.0 : -1.0;
        m_wrapAmt = std::clamp(m_wrapAmt + s * dt * 2.6, 0.0, 1.0);
        m_fbDirty = true;
        needUpdate = true;
    }
    if (m_autoSpin && !m_dragging && m_draggingPinIdx < 0) {
        m_yaw += dt * 0.24;
        m_fbDirty = true;
        needUpdate = true;
    }
    if (!needUpdate) {
        const bool hasPulse = (m_pinnedConceptId >= 0 || m_hoverSurfaceValid || m_sidebarHoverId >= 0 ||
                               !m_pins.empty());
        if (hasPulse && (int(std::round(m_animSec / dt)) % 2) == 0) {
            needUpdate = true;
        }
    }
    if (needUpdate) update();
}

void XenobraneStudioItem::setWrapGlobe(bool v) {
    const double target = v ? 1.0 : 0.0;
    if (std::abs(m_wrapTarget - target) < 0.01) return;
    m_wrapTarget = target;
    if (v) {
        m_pitch = 0.25;
        m_zoom = 1.14;
    } else {
        m_yaw = -0.20;
        m_pitch = m_fullStack ? 0.30 : 0.44;
        m_zoom = m_fullStack ? 0.90 : 0.98;
    }
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::toggleWrapGlobe() { setWrapGlobe(!wrapGlobe()); }

void XenobraneStudioItem::setCameraPreset(const QString &preset) {
    if (preset == QLatin1String("side_stack")) {
        m_yaw = -0.20;
        m_pitch = 0.24;
        m_zoom = 0.90;
    } else if (preset == QLatin1String("panoramic") || preset == QLatin1String("iso")) {
        m_yaw = -0.22;
        m_pitch = 0.68;
        m_zoom = 0.98;
    } else if (preset == QLatin1String("top")) {
        m_yaw = 0.0;
        m_pitch = 1.46;
        m_zoom = 1.02;
    } else {  // horizon
        m_yaw = 0.0;
        m_pitch = 0.14;
        m_zoom = 1.06;
    }
    m_fbDirty = true;
    update();
}

void XenobraneStudioItem::resetCamera() { setCameraPreset(QStringLiteral("side_stack")); }

void XenobraneStudioItem::setCompareMode(const QString &mode) {
    if (m_compareMode == mode) return;
    m_compareMode = mode;
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setModelA(const QString &id) {
    if (m_modelA == id) return;
    m_modelA = id;
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setModelB(const QString &id) {
    if (m_modelB == id) return;
    m_modelB = id;
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setFocusModel(const QString &id) {
    if (m_focusModel == id) return;
    m_focusModel = id;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::setDepthFrac(double f) {
    f = std::clamp(f, 0.0, 1.0);
    const double maxD = double(std::max(1, numTaps() - 1));
    if (std::abs(f - m_depthFrac) < 1e-4 && !m_sweepingLayers && !m_playingOrbit) return;
    m_sweepingLayers = false;
    m_playingOrbit = false;
    m_depthFrac = f;
    m_depthT = f * maxD;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::setDepthT(double v) {
    const double maxD = double(std::max(1, numTaps() - 1));
    v = std::clamp(v, 0.0, maxD);
    if (std::abs(v - m_depthT) < 1e-4 && !m_sweepingLayers && !m_playingOrbit) return;
    m_sweepingLayers = false;
    m_playingOrbit = false;
    m_depthT = v;
    m_depthFrac = v / maxD;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::stepDepth(double delta) {
    if (numTaps() <= 1) return;
    setDepthT(m_depthT + delta);
}

void XenobraneStudioItem::setTokenFrac(double f) {
    f = std::clamp(f, 0.0, 1.0);
    const double maxT = double(std::max(1, tokenCount() - 1));
    if (std::abs(f - m_tokenFrac) < 1e-4) return;
    m_playingFlight = false;
    m_tokenFrac = f;
    m_playT = f * maxT;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::setPlayT(double v) {
    const int nTok = tokenCount();
    if (nTok <= 1) return;
    v = std::clamp(v, 0.0, double(nTok - 1));
    if (std::abs(v - m_playT) < 1e-4) return;
    m_playingFlight = false;
    m_playT = v;
    m_tokenFrac = v / double(nTok - 1);
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::jumpToToken(int idx) {
    const int nTok = tokenCount();
    if (nTok <= 0) return;
    m_playingFlight = false;
    m_playT = std::clamp(double(idx), 0.0, double(std::max(0, nTok - 1)));
    m_tokenFrac = (nTok > 1) ? (m_playT / double(nTok - 1)) : 1.0;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::toggleSweepLayers() {
    if (numTaps() < 2) return;
    m_sweepingLayers = !m_sweepingLayers;
    if (m_sweepingLayers) m_playingOrbit = false;
    emit flightChanged();
    update();
}

void XenobraneStudioItem::togglePlayFlight() {
    const int nTok = tokenCount();
    if (nTok < 2) return;
    m_playingFlight = !m_playingFlight;
    if (m_playingFlight) {
        m_playingOrbit = false;
        m_sweepingLayers = false;
        if (m_playT >= double(nTok - 1) - 0.05) {
            m_playT = 0.0;
            m_tokenFrac = 0.0;
        }
    }
    emit flightChanged();
    update();
}

void XenobraneStudioItem::togglePlayOrbit() {
    if (numTaps() < 2) return;
    m_playingOrbit = !m_playingOrbit;
    if (m_playingOrbit) {
        m_playingFlight = false;
        m_sweepingLayers = false;
        if (m_depthT >= double(numTaps() - 1) - 0.05) {
            m_depthT = 0.0;
            m_depthFrac = 0.0;
        }
    }
    emit flightChanged();
    update();
}

void XenobraneStudioItem::clearFlight() {
    probes()->reset();
    m_playingFlight = false;
    m_playingOrbit = false;
    m_sweepingLayers = false;
    m_playT = 0.0;
    m_tokenFrac = 0.0;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::setStackGap(double v) {
    v = std::clamp(v, 0.08, 0.72);
    if (std::abs(m_stackGap - v) < 1e-4) return;
    m_stackGap = v;
    recomputeActiveFields(false);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setEmaBeta(double v) {
    v = std::clamp(v, 0.0, 0.85);
    if (std::abs(m_emaBeta - v) < 1e-4) return;
    m_emaBeta = v;
    rebuildAllEma();
    recomputeActiveFields(true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setFlightSpeed(double v) {
    v = std::clamp(v, 0.2, 3.5);
    if (std::abs(m_flightSpeed - v) < 1e-4) return;
    m_flightSpeed = v;
    emit viewChanged();
}

void XenobraneStudioItem::setFmriSharpness(double v) {
    v = std::clamp(v, 3.0, 24.0);
    if (std::abs(m_fmriSharpness - v) < 1e-4) return;
    m_fmriSharpness = v;
    m_canopyDirty = true;
    m_fidelityDirty = true;
    recomputeActiveFields(false);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowFidelityOverlay(bool v) {
    if (m_showFidelityOverlay == v) return;
    m_showFidelityOverlay = v;
    if (m_showFidelityOverlay && m_fidelityDirty) rebuildFidelityField();
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setWireBoldness(double v) {
    v = std::clamp(v, 0.3, 3.5);
    if (std::abs(m_wireBoldness - v) < 1e-4) return;
    m_wireBoldness = v;
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setFullStack(bool v) {
    if (m_fullStack == v) return;
    m_fullStack = v;
    if (m_fullStack && !wrapGlobe()) {
        if (m_stackGap < 0.44) m_stackGap = 0.48;
        if (m_pitch > 0.42 || m_pitch < 0.14) m_pitch = 0.30;
    }
    recomputeActiveFields(false);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowAdjGhosts(bool v) {
    if (m_showAdjGhosts == v) return;
    m_showAdjGhosts = v;
    recomputeActiveFields(false);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowWire(bool v) {
    if (m_showWire == v) return;
    m_showWire = v;
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowRibbons(bool v) {
    if (m_showRibbons == v) return;
    m_showRibbons = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowPillar(bool v) {
    if (m_showPillar == v) return;
    m_showPillar = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowPeakLabels(bool v) {
    if (m_showPeakLabels == v) return;
    m_showPeakLabels = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowDomainLabels(bool v) {
    if (m_showDomainLabels == v) return;
    m_showDomainLabels = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setAutoSpin(bool v) {
    if (m_autoSpin == v) return;
    m_autoSpin = v;
    emit viewChanged();
}

void XenobraneStudioItem::setLoopPlayback(bool v) {
    if (m_loopPlayback == v) return;
    m_loopPlayback = v;
    emit viewChanged();
}

void XenobraneStudioItem::setVisibleModels(const QStringList &models) {
    m_visibleModels = models;
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::toggleModelVisibility(const QString &modelId) {
    if (m_visibleModels.contains(modelId)) {
        if (m_visibleModels.size() > 1) m_visibleModels.removeAll(modelId);
    } else {
        m_visibleModels.append(modelId);
    }
    recomputeActiveFields(true);
    update();
}

void XenobraneStudioItem::setHoveredConceptId(int conceptId) {
    const int C = conceptCount();
    const int next = (conceptId >= 0 && conceptId < C) ? conceptId : -1;
    if (m_sidebarHoverId == next) return;
    m_sidebarHoverId = next;
    emit hoverChanged();
    update();
}

void XenobraneStudioItem::setPinnedConceptId(int conceptId) {
    const int C = conceptCount();
    const int next = (conceptId >= 0 && conceptId < C) ? conceptId : -1;
    if (m_pinnedConceptId == next) return;
    m_pinnedConceptId = next;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setSearchQuery(const QString &q) {
    if (m_searchQuery == q) return;
    m_searchQuery = q;
    refreshSearchResults();
    emit searchChanged();
}

void XenobraneStudioItem::clearSearch() {
    m_searchQuery.clear();
    m_extractedMatches.clear();
    if (m_pinnedConceptId != -1) {
        m_pinnedConceptId = -1;
        emit viewChanged();
    }
    refreshSearchResults();
    emit searchChanged();
    update();
}

void XenobraneStudioItem::refreshSearchResults() {
    m_searchResults.clear();
    const QString q = m_searchQuery.trimmed().toLower();
    int added = 0;
    for (const auto &c : m_concepts) {
        if (!q.isEmpty() && !c.name.toLower().contains(q) && !c.fullName.toLower().contains(q))
            continue;
        QVariantMap m;
        m.insert(QStringLiteral("id"), c.id);
        m.insert(QStringLiteral("name"), c.name);
        m.insert(QStringLiteral("fullName"), c.fullName);
        m.insert(QStringLiteral("domain"),
                 (c.domainId >= 0 && c.domainId < static_cast<int>(m_domains.size()))
                     ? shortDomainLabel(m_domains[static_cast<std::size_t>(c.domainId)].name)
                     : QString());
        m.insert(QStringLiteral("color"),
                 (c.domainId >= 0 && c.domainId < static_cast<int>(m_domains.size()))
                     ? m_domains[static_cast<std::size_t>(c.domainId)].color.name()
                     : QStringLiteral("#F59E0B"));
        const float cosV = (c.id < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(c.id)] : 0.f;
        m.insert(QStringLiteral("cos"), double(cosV));
        m_searchResults.append(m);
        if (++added >= 24) break;
    }
}

void XenobraneStudioItem::extractConceptQuery(const QString &queryText) {
    const QString q = queryText.trimmed();
    if (q.isEmpty() || m_concepts.empty()) return;
    m_searchQuery = q;
    refreshSearchResults();
    m_extractedMatches.clear();

    // Rank best matching concept(s) in the shared Xenobrane consensus atlas
    const QString ql = q.toLower();
    int bestId = -1;
    for (const auto &c : m_concepts) {
        if (c.name.toLower() == ql) {
            bestId = c.id;
            break;
        }
    }
    if (bestId < 0) {
        for (const auto &c : m_concepts) {
            if (c.name.toLower().contains(ql) || c.fullName.toLower().contains(ql)) {
                bestId = c.id;
                break;
            }
        }
    }
    if (bestId < 0) {
        bestId = int(qHash(ql) % std::uint32_t(m_concepts.size()));
    }

    // Compute cosine neighborhood in shared K-space around bestId
    const int C = static_cast<int>(m_concepts.size());
    const float *uRef = m_uXeno.data() + static_cast<std::size_t>(bestId) * m_kDim;
    std::vector<std::pair<int, float>> ranked;
    ranked.reserve(static_cast<std::size_t>(C));
    for (int i = 0; i < C; ++i) {
        const float *u = m_uXeno.data() + static_cast<std::size_t>(i) * m_kDim;
        float dot = 0.f;
        for (int k = 0; k < m_kDim; ++k) dot += uRef[k] * u[k];
        ranked.emplace_back(i, dot);
    }
    const int nShow = std::min(6, C);
    std::partial_sort(ranked.begin(), ranked.begin() + nShow, ranked.end(),
                      [](const auto &a, const auto &b) { return a.second > b.second; });
    for (int i = 0; i < nShow; ++i) {
        const int cid = ranked[static_cast<std::size_t>(i)].first;
        const auto &c = m_concepts[static_cast<std::size_t>(cid)];
        QVariantMap em;
        em.insert(QStringLiteral("id"), cid);
        em.insert(QStringLiteral("name"), c.name);
        em.insert(QStringLiteral("cos"), double(ranked[static_cast<std::size_t>(i)].second));
        em.insert(QStringLiteral("isExtracted"), i == 0);
        em.insert(QStringLiteral("color"),
                  (c.domainId >= 0 && std::size_t(c.domainId) < m_domains.size())
                      ? m_domains[static_cast<std::size_t>(c.domainId)].color.name()
                      : QStringLiteral("#34D399"));
        m_extractedMatches.append(em);
    }

    addPinForConcept(bestId, 1.0);
    setPinnedConceptId(bestId);
    m_sculptStatus = tr("Extracted \"%1\" → shared %2D concept \"%3\"")
                         .arg(q.left(24))
                         .arg(m_kDim)
                         .arg(m_concepts[static_cast<std::size_t>(bestId)].name);
    emit searchChanged();
    emit pinsChanged();
}

QVariantList XenobraneStudioItem::pins() const {
    QVariantList out;
    for (const auto &p : m_pins) {
        QVariantMap m;
        m.insert(QStringLiteral("id"), p.id);
        m.insert(QStringLiteral("concept_id"), p.conceptId);
        m.insert(QStringLiteral("label"), p.label);
        m.insert(QStringLiteral("delta_beta"), p.deltaBeta);
        m.insert(QStringLiteral("strength"), p.deltaBeta);
        m.insert(QStringLiteral("locked"), p.locked);
        m.insert(QStringLiteral("ablate"), p.deltaBeta < 0.0);
        out.append(m);
    }
    return out;
}

int XenobraneStudioItem::lockedPinCount() const {
    int n = 0;
    for (const auto &p : m_pins)
        if (p.locked) ++n;
    return n;
}

void XenobraneStudioItem::addPinForConcept(int conceptId, double deltaBeta) {
    if (conceptId < 0 || conceptId >= static_cast<int>(m_concepts.size())) return;
    for (auto &p : m_pins) {
        if (p.conceptId == conceptId) {
            p.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
            recomputeActiveFields(false);
            emit pinsChanged();
            update();
            return;
        }
    }
    const auto &c = m_concepts[static_cast<std::size_t>(conceptId)];
    SharedPin sp;
    sp.id = QStringLiteral("xpin_%1").arg(m_nextPinId++);
    sp.conceptId = c.id;
    sp.label = c.name;
    sp.lon = c.lon;
    sp.lat = c.lat;
    sp.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
    sp.locked = true;
    if (static_cast<int>(m_uXeno.size()) >= (conceptId + 1) * m_kDim) {
        sp.zVec.assign(m_uXeno.begin() + static_cast<std::ptrdiff_t>(conceptId * m_kDim),
                       m_uXeno.begin() + static_cast<std::ptrdiff_t>((conceptId + 1) * m_kDim));
    }
    m_pins.push_back(std::move(sp));
    m_sculptStatus = tr("Pinned \"%1\" (%2%3) — drag 3D orb ↑/↓ or PORT to model tabs")
                         .arg(c.name, deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                         .arg(deltaBeta, 0, 'f', 1);
    recomputeActiveFields(false);
    emit pinsChanged();
    update();
}

void XenobraneStudioItem::setPinBeta(const QString &pinId, double deltaBeta) {
    for (auto &p : m_pins) {
        if (p.id == pinId) {
            p.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
            recomputeActiveFields(false);
            emit pinBetaChanged(p.id, p.deltaBeta);
            emit pinsChanged();
            update();
            return;
        }
    }
}

void XenobraneStudioItem::togglePinLock(const QString &pinId) {
    for (auto &p : m_pins) {
        if (p.id == pinId) {
            p.locked = !p.locked;
            emit pinsChanged();
            update();
            return;
        }
    }
}

void XenobraneStudioItem::locatePin(const QString &pinId) {
    for (const auto &p : m_pins) {
        if (p.id == pinId) {
            setPinnedConceptId(p.conceptId);
            if (wrapGlobe()) {
                m_yaw = -double(p.lon) * kPi;
                m_pitch = std::clamp(double(p.lat) * 0.65, -0.85, 0.85);
            } else {
                m_yaw = std::clamp(-double(p.lon) * 0.45, -0.55, 0.55);
                m_pitch = m_fullStack ? 0.30 : 0.42;
            }
            m_sculptStatus = tr("Located \"%1\" on Xenobrane stack").arg(p.label);
            m_fbDirty = true;
            emit pinsChanged();
            update();
            return;
        }
    }
}

void XenobraneStudioItem::removePin(const QString &pinId) {
    auto it = std::remove_if(m_pins.begin(), m_pins.end(),
                             [&](const SharedPin &p) { return p.id == pinId; });
    if (it != m_pins.end()) {
        m_pins.erase(it, m_pins.end());
        m_draggingPinIdx = -1;
        m_hoveredPinIdx = -1;
        recomputeActiveFields(false);
        emit pinsChanged();
        update();
    }
}

void XenobraneStudioItem::clearPins() {
    if (m_pins.empty()) return;
    m_pins.clear();
    m_draggingPinIdx = -1;
    m_hoveredPinIdx = -1;
    m_sculptStatus = tr("Cleared all shared Xenobrane pins");
    recomputeActiveFields(false);
    emit pinsChanged();
    update();
}

QVariantList XenobraneStudioItem::exportPinsPayload() const {
    QVariantList out;
    for (const auto &p : m_pins) {
        QVariantMap m;
        m.insert(QStringLiteral("concept_id"), p.conceptId);
        m.insert(QStringLiteral("label"), p.label);
        m.insert(QStringLiteral("delta_beta"), p.deltaBeta);
        if (p.conceptId < 0 && !p.zVec.empty()) {
            QVariantList zv;
            zv.reserve(static_cast<int>(p.zVec.size()));
            for (float v : p.zVec) zv.append(double(v));
            m.insert(QStringLiteral("custom_z"), zv);
        }
        out.append(m);
    }
    return out;
}

float XenobraneStudioItem::sampleGrid(const std::vector<float> &grid, float lonN, float latN) const {
    if (static_cast<int>(grid.size()) < kNGrid) return 0.f;
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kNLon - 1), 0.f, float(kNLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kNLat - 1), 0.f, float(kNLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kNLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[i00] + tx * grid[i00 + 1]) +
           ty * ((1.f - tx) * grid[i00 + kNLon] + tx * grid[i00 + kNLon + 1]);
}

float XenobraneStudioItem::sampleCoarseGrid(const std::vector<float> &grid, float lonN, float latN) const {
    if (static_cast<int>(grid.size()) < kCoarseGrid) return 0.f;
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kCoarseLon - 1), 0.f, float(kCoarseLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kCoarseLat - 1), 0.f, float(kCoarseLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kCoarseLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[i00] + tx * grid[i00 + 1]) +
           ty * ((1.f - tx) * grid[i00 + kCoarseLon] + tx * grid[i00 + kCoarseLon + 1]);
}

void XenobraneStudioItem::mapWorldPos(float lonN, float latN, float h, float yOff, float hScale,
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

void XenobraneStudioItem::rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const {
    const float cy = std::cos(float(m_yaw)), sy = std::sin(float(m_yaw));
    const float cp = std::cos(float(m_pitch)), sp = std::sin(float(m_pitch));
    const float x1 = wx * cy - wz * sy;
    const float z1 = wx * sy + wz * cy;
    rx = x1;
    ry = wy * cp - z1 * sp;
    rz = wy * sp + z1 * cp;
}

bool XenobraneStudioItem::projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                                    float &sx, float &sy, float &zDepth) const {
    if (rz > 4.9f) return false;
    const float persp = 5.4f / (5.4f - rz);
    const float sc = std::min(W, H) * 0.305f * float(m_zoom) * persp;
    const float cyOff = 0.53f + (0.50f - 0.53f) * wAmt;
    sx = W * 0.5f + rx * sc;
    sy = H * cyOff - ry * sc;
    zDepth = rz;
    return true;
}

void XenobraneStudioItem::rasterizeTerrain(int W, int H, float wEase) {
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    if (m_backdrop.size() != nPix) {
        m_backdrop.resize(nPix);
        const float cx = W * 0.5f, cy = H * 0.46f;
        const float invR = 1.f / std::max(1.f, std::min(W, H) * 0.72f);
        for (int y = 0; y < H; ++y) {
            std::uint32_t *row = m_backdrop.data() + static_cast<std::size_t>(y) * W;
            const float dy = (y - cy) * invR;
            for (int x = 0; x < W; ++x) {
                const float dx = (x - cx) * invR;
                const float d = std::min(1.f, std::sqrt(dx * dx + dy * dy));
                const int r = int(20.f + (7.f - 20.f) * d);
                const int g = int(26.f + (9.f - 26.f) * d);
                const int b = int(48.f + (18.f - 48.f) * d);
                row[x] = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
            }
        }
    }
    std::memcpy(bits, m_backdrop.data(), nPix * sizeof(std::uint32_t));
    std::fill(m_zbuf.begin(), m_zbuf.end(), -1e9f);
    std::fill(m_pickValid.begin(), m_pickValid.end(), std::uint8_t(0));
    if (static_cast<int>(m_curZAct.size()) < kNGrid) return;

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
    const bool useFidShade = m_showFidelityOverlay && m_hasLayoutFidelity &&
                             static_cast<int>(m_curZFid.size()) == kNGrid;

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
                const float rad = std::max(0.20f, 0.72f + zb * kSphH);
                const float kLon = dLon * (kSphH / kPi) / std::max(0.16f, rad * cl);
                const float kLat = dLat * (kSphH / kLatScale) / rad;
                float nSx = eRx - kLon * eLonX - kLat * eLatX;
                float nSy = eRy - kLat * eLatY;
                float nSz = eRz - kLon * eLonZ - kLat * eLatZ;
                const float invNS = 1.f / std::max(1e-6f, std::sqrt(nSx * nSx + nSy * nSy + nSz * nSz));
                nSx *= invNS; nSy *= invNS; nSz *= invNS;
                nX += (nSx - nX) * wEase;
                nY += (nSy - nY) * wEase;
                nZ += (nSz - nZ) * wEase;
            }

            const float x1 = wx * cyaw - wz * syaw;
            const float z1 = wx * syaw + wz * cyaw;
            const float ry = wy * cpitch - z1 * spitch;
            const float rz = wy * spitch + z1 * cpitch;

            const float nx1 = nX * cyaw - nZ * syaw;
            const float nz1 = nX * syaw + nZ * cyaw;
            const float nry = nY * cpitch - nz1 * spitch;
            const float nrz = nY * spitch + nz1 * cpitch;

            Vtx &v = verts[static_cast<std::size_t>(g)];
            v.ok = projectPt(x1, ry, rz, float(W), float(H), wEase, v.sx, v.sy, v.rz);
            v.h = zb;
            v.lonN = lonN;
            v.latN = latN;
            if (useFidShade) {
                shadeFidelityVertex(zb, m_curZFid[static_cast<std::size_t>(g)], nx1, nry, nrz, v.r, v.g, v.b);
            } else if (m_curTerrainDiverging) {
                shadeDivergingVertex(zb, nx1, nry, nrz, m_divPosCol, m_divNegCol, v.r, v.g, v.b);
            } else {
                shadeConsensusVertex(zb, nx1, nry, nrz, v.r, v.g, v.b);
            }
        }
    }

    auto drawTri = [&](const Vtx &a, const Vtx &b, const Vtx &c) {
        if (!a.ok || !b.ok || !c.ok) return;
        const int x0 = std::max(0, int(std::floor(std::min({a.sx, b.sx, c.sx}))));
        const int x1 = std::min(W - 1, int(std::ceil(std::max({a.sx, b.sx, c.sx}))));
        const int y0 = std::max(0, int(std::floor(std::min({a.sy, b.sy, c.sy}))));
        const int y1 = std::min(H - 1, int(std::ceil(std::max({a.sy, b.sy, c.sy}))));
        if (x0 > x1 || y0 > y1) return;

        const float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
        if (std::abs(area) < 1e-4f) return;
        const float invArea = 1.f / area;

        const float dw0dx = (b.sy - c.sy) * invArea;
        const float dw0dy = (c.sx - b.sx) * invArea;
        const float dw1dx = (c.sy - a.sy) * invArea;
        const float dw1dy = (a.sx - c.sx) * invArea;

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
                plonRow[x] = w0 * a.lonN + w1 * b.lonN + w2 * c.lonN;
                platRow[x] = w0 * a.latN + w1 * b.latN + w2 * c.latN;
                pvalRow[x] = 1;

                const float ph = std::abs(w0 * a.h + w1 * b.h + w2 * c.h);
                const float sPh = ph * 10.f + 0.5f;
                const float frac = sPh - float(int(sPh));
                const float cl = 1.f - smoothstepf(0.f, 0.055f, std::abs(frac - 0.5f));
                const float dark = 1.f - 0.24f * cl;
                const int cr = int(clampf((w0 * a.r + w1 * b.r + w2 * c.r) * dark, 0.f, 1.f) * 255.f);
                const int cg = int(clampf((w0 * a.g + w1 * b.g + w2 * c.g) * dark, 0.f, 1.f) * 255.f);
                const int cb = int(clampf((w0 * a.b + w1 * b.b + w2 * c.b) * dark, 0.f, 1.f) * 255.f);
                row[x] = 0xFF000000u | (std::uint32_t(cr) << 16) | (std::uint32_t(cg) << 8) | std::uint32_t(cb);
            }
            w0Row += dw0dy;
            w1Row += dw1dy;
        }
    };

    for (int j = 0; j < kNLat - 1; ++j) {
        for (int i = 0; i < kNLon - 1; ++i) {
            const int a = j * kNLon + i;
            const int b = a + 1;
            const int c = a + kNLon;
            const int d = c + 1;
            drawTri(verts[a], verts[c], verts[b]);
            drawTri(verts[b], verts[c], verts[d]);
        }
    }
}

void XenobraneStudioItem::rasterizeWireMesh(const std::vector<float> &coarseGrid, float yOff,
                                            float hScale, int cr, int cg, int cb, int baseAlpha,
                                            float widthScale, bool xRayWhenOccluded, float zBias,
                                            int W, int H, float wEase) {
    if (static_cast<int>(coarseGrid.size()) < kCoarseGrid || baseAlpha <= 2) return;
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const float boldFactor = float(std::clamp(0.45 + 0.45 * m_wireBoldness * double(widthScale), 0.25, 2.2));
    const bool dense = detailedMesh();
    const float crowding = std::min(1.f, 8.f / float(std::max<std::size_t>(1, m_activeGhosts.size())));
    const float opacity = dense ? 1.f : .56f * crowding;
    const int alpha = std::clamp(int(float(baseAlpha) * boldFactor * opacity), dense ? 14 : 6, 225);
    const bool thick = (m_wireBoldness * double(widthScale)) >= 1.85;
    const int xRayAlpha = xRayWhenOccluded
                              ? std::clamp(int(float(alpha) * (0.14f + 0.26f * wEase)), 0, 110)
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
            const int aUse = (z >= m_zbuf[static_cast<std::size_t>(idx)]) ? alpha : xRayAlpha;
            if (aUse > 4) {
                bits[idx] = blendPixel(bits[idx], cr, cg, cb, aUse);
                if (thick && x + 1 < W) {
                    bits[idx + 1] = blendPixel(bits[idx + 1], cr, cg, cb, aUse >> 1);
                }
            }
        }
    };

    for (int jw = 0; jw < kWLat; ++jw) {
        for (int iw = 0; iw < kWLon; ++iw) {
            const int idx = jw * kWLon + iw;
            if (iw + 1 < kWLon && (dense || jw % 2 == 0 || jw == kWLat - 1)) drawEdge(wv[idx], wv[idx + 1]);
            if (jw + 1 < kWLat && (dense || iw % 2 == 0 || iw == kWLon - 1)) drawEdge(wv[idx], wv[idx + kWLon]);
        }
    }
}

int XenobraneStudioItem::hitTestPin(const QPointF &pos) const {
    int best = -1;
    double bestDist = 18.0;
    for (int i = 0; i < static_cast<int>(m_pins.size()); ++i) {
        const auto &p = m_pins[static_cast<std::size_t>(i)];
        if (!p.visible) continue;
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

void XenobraneStudioItem::updateSurfaceHover(bool triggerRepaint) {
    const bool prevValid = m_hoverSurfaceValid;
    const QString prevText = m_hoverText;
    const int prevLayer = m_hoveredLayerTag;
    const int prevPin = m_hoveredPinIdx;

    m_hoveredPinIdx = -1;
    if (m_hoverActive && !m_dragging && !m_rightDragging && m_draggingPinIdx < 0) {
        m_hoveredPinIdx = hitTestPin(m_hoverPos);
    }
    if (m_hoveredPinIdx >= 0 && m_hoveredPinIdx < static_cast<int>(m_pins.size())) {
        const auto &pin = m_pins[static_cast<std::size_t>(m_hoveredPinIdx)];
        m_hoveredLayerTag = -1;
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverText = tr("Drag ↑ excite / ↓ ablate: %1 (%2%3)%4")
                          .arg(pin.label, pin.deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                          .arg(pin.deltaBeta, 0, 'f', 1)
                          .arg(pin.locked ? QStringLiteral(" [LOCK]") : QString());
        setCursor(Qt::SizeVerCursor);
        if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText ||
            prevLayer != m_hoveredLayerTag || prevPin != m_hoveredPinIdx) {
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
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        const QStringList lbls = tapLabels();
        const QString lName = (m_hoveredLayerTag < lbls.size()) ? lbls[m_hoveredLayerTag]
                                                                : QStringLiteral("D%1").arg(m_hoveredLayerTag);
        m_hoverText = tr("Click to focus cortical layer %1").arg(lName);
        setCursor(Qt::PointingHandCursor);
        if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText || prevLayer != m_hoveredLayerTag) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    const int W = m_fb.width();
    const int H = m_fb.height();
    if (!m_hoverActive || m_dragging || m_rightDragging || W <= 0 || H <= 0 ||
        static_cast<int>(m_pickValid.size()) != W * H || m_concepts.empty()) {
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverText.clear();
        if (m_hoverActive && !m_dragging) setCursor(Qt::ArrowCursor);
        if (prevValid || !prevText.isEmpty() || prevLayer >= 0) {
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
        for (int r = 1; r <= 6 && hitIdx < 0; ++r) {
            for (int dy = -r; dy <= r && hitIdx < 0; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::abs(dx) != r && std::abs(dy) != r) continue;
                    const int nx = mx + dx, ny = my + dy;
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    if (m_pickValid[static_cast<std::size_t>(ny * W + nx)]) {
                        hitIdx = ny * W + nx;
                        break;
                    }
                }
            }
        }
    }

    if (hitIdx < 0) {
        m_hoverSurfaceValid = false;
        m_hoverSpikes.clear();
        m_hoverText.clear();
        setCursor(Qt::ArrowCursor);
        if (prevValid || !prevText.isEmpty() || prevLayer >= 0) {
            emit hoverChanged();
            if (triggerRepaint) update();
        }
        return;
    }

    m_hoverLon = m_pickLon[static_cast<std::size_t>(hitIdx)];
    m_hoverLat = m_pickLat[static_cast<std::size_t>(hitIdx)];
    m_hoverH = std::abs(sampleGrid(m_curZAct, m_hoverLon, m_hoverLat));

    const float lonR = m_hoverLon * kPi;
    const float latR = m_hoverLat * kLatScale;
    const float cl = std::cos(latR);
    const float hx = cl * std::cos(lonR), hy = cl * std::sin(lonR), hz = std::sin(latR);

    const float rad = float(m_fmriSharpness) * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::clamp(rad * 1.75f, 0.14f, 0.58f);
    const float dCut = std::cos(thetaCut);

    constexpr int kLocalMax = 5;
    LocalSpikeHit best[kLocalMax];
    int nFound = 0;
    int closestId = 0;
    float closestDot = -2.f;

    const int C = static_cast<int>(m_concepts.size());
    for (int i = 0; i < C; ++i) {
        const auto &c = m_concepts[static_cast<std::size_t>(i)];
        const float d = hx * c.u3[0] + hy * c.u3[1] + hz * c.u3[2];
        if (d > closestDot) {
            closestDot = d;
            closestId = i;
        }
        if (d < dCut) continue;
        const float wGeo = std::exp(kappa * 0.65f * (d - 1.f));
        const float cVal = (i < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(i)] : c.canopyH;
        const float act = (i < static_cast<int>(m_curRes.size())) ? m_curRes[static_cast<std::size_t>(i)] : 0.f;
        const float score = wGeo * (act + 0.02f * std::max(0.02f, cVal + 0.30f));
        if (nFound < kLocalMax || score > best[nFound - 1].score) {
            int pos = std::min(nFound, kLocalMax - 1);
            if (nFound < kLocalMax) ++nFound;
            while (pos > 0 && score > best[pos - 1].score) {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = LocalSpikeHit{i, cVal, score, std::abs(sampleGrid(m_curZAct, c.lon, c.lat))};
        }
    }
    if (nFound == 0 && C > 0) {
        const auto &c = m_concepts[static_cast<std::size_t>(closestId)];
        const float cVal = (closestId < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(closestId)] : c.canopyH;
        best[0] = LocalSpikeHit{closestId, cVal, 1.f, std::abs(sampleGrid(m_curZAct, c.lon, c.lat))};
        nFound = 1;
    }

    m_hoverSpikes.assign(best, best + nFound);
    m_hoverSurfaceValid = !m_hoverSpikes.empty();
    setCursor(m_hoverSurfaceValid ? Qt::CrossCursor : Qt::ArrowCursor);

    if (m_hoverSurfaceValid) {
        const auto &top = m_hoverSpikes[0];
        const auto &c = m_concepts[static_cast<std::size_t>(top.conceptId)];
        const float peakPct = clampf(std::max(m_hoverH, top.height), 0.f, 1.f) * 100.f;
        const QString fidTxt = (m_hasLayoutFidelity && c.layoutFidelity >= 0.f)
                                   ? QStringLiteral("  ·  15-NN fid %1%").arg(int(std::round(clampf(c.layoutFidelity, 0.f, 1.f) * 100.f)))
                                   : QString();
        m_hoverText = QStringLiteral("%1  ·  cos %2%3  ·  spike %4%%5  ·  Shift+Click to drop 3D pin")
                          .arg(c.fullName, top.cosVal >= 0.f ? QStringLiteral("+") : QString())
                          .arg(top.cosVal, 0, 'f', 3)
                          .arg(int(std::round(peakPct)))
                          .arg(fidTxt);
    } else {
        m_hoverText.clear();
    }

    if (prevValid != m_hoverSurfaceValid || prevText != m_hoverText || prevLayer != m_hoveredLayerTag) {
        emit hoverChanged();
    }
    if (triggerRepaint) update();
}

void XenobraneStudioItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverActive = true;
    m_hoverPos = event->position();
    updateSurfaceHover(true);
}

void XenobraneStudioItem::hoverLeaveEvent(QHoverEvent *) {
    m_hoverActive = false;
    m_hoveredPinIdx = -1;
    m_hoveredLayerTag = -1;
    m_hoverSurfaceValid = false;
    m_hoverSpikes.clear();
    if (m_draggingPinIdx < 0) setCursor(Qt::ArrowCursor);
    if (!m_hoverText.isEmpty()) {
        m_hoverText.clear();
        emit hoverChanged();
    }
    update();
}

void XenobraneStudioItem::mousePressEvent(QMouseEvent *event) {
    m_pressPos = event->position();
    m_lastMouse = event->position();
    m_moved = false;

    if (event->button() == Qt::LeftButton) {
        const int pidx = hitTestPin(event->position());
        if (pidx >= 0 && pidx < static_cast<int>(m_pins.size())) {
            m_draggingPinIdx = pidx;
            m_hoveredPinIdx = pidx;
            m_dragPinStartBeta = m_pins[static_cast<std::size_t>(pidx)].deltaBeta;
            setCursor(Qt::SizeVerCursor);
            update();
            return;
        }
        m_dragging = true;
    } else if (event->button() == Qt::RightButton) {
        m_rightDragging = true;
    }
}

void XenobraneStudioItem::mouseMoveEvent(QMouseEvent *event) {
    const QPointF cur = event->position();
    const QPointF d = cur - m_lastMouse;
    m_lastMouse = cur;
    if ((cur - m_pressPos).manhattanLength() > 4.0) m_moved = true;

    if (m_draggingPinIdx >= 0 && m_draggingPinIdx < static_cast<int>(m_pins.size())) {
        const double dy = m_pressPos.y() - cur.y();
        double nextB = std::clamp(m_dragPinStartBeta + dy * 0.015, -2.0, 2.0);
        if (std::abs(nextB) < 0.06) nextB = 0.0;
        auto &pin = m_pins[static_cast<std::size_t>(m_draggingPinIdx)];
        if (std::abs(pin.deltaBeta - nextB) > 1e-3) {
            pin.deltaBeta = nextB;
            m_hoverText = tr("Sculpting %1: %2%3%4")
                              .arg(pin.label, pin.deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                              .arg(pin.deltaBeta, 0, 'f', 1)
                              .arg(pin.deltaBeta < -0.04 ? tr(" (ablate ⊘)")
                                                         : (pin.deltaBeta > 0.04 ? tr(" (excite ▲)") : tr(" (neutral)")));
            recomputeActiveFields(false);
            emit hoverChanged();
            emit pinBetaChanged(pin.id, pin.deltaBeta);
            emit pinsChanged();
            update();
        }
        return;
    }

    if (m_dragging) {
        m_yaw += d.x() * 0.007;
        const double minP = m_wrapAmt > 0.3 ? -1.45 : -0.35;
        m_pitch = std::clamp(m_pitch + d.y() * 0.007, minP, 1.53);
        m_fbDirty = true;
        update();
    } else if (m_rightDragging) {
        const double factor = std::exp(-d.y() * 0.006);
        m_zoom = std::clamp(m_zoom * factor, 0.45, 2.6);
        m_fbDirty = true;
        update();
    }
}

void XenobraneStudioItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        if (m_draggingPinIdx >= 0) {
            m_draggingPinIdx = -1;
            if (m_hoverActive) {
                m_hoverPos = event->position();
                updateSurfaceHover(true);
            } else {
                setCursor(Qt::ArrowCursor);
                update();
            }
            return;
        }
        const bool wasClick = m_dragging && !m_moved;
        m_dragging = false;
        if (wasClick) {
            // 1. Click on floating Full Stack layer tag -> jump smoothly to layer
            for (const auto &lt : m_layerTagHits) {
                if (lt.rect.adjusted(-3, -2, 3, 2).contains(event->position())) {
                    setDepthT(double(lt.layerIdx));
                    return;
                }
            }
            // 2. Click on hovered spike -> Shift+Click drops 3D sculpt pin; plain click pins ★ beacon
            if (m_hoverSurfaceValid && !m_hoverSpikes.empty()) {
                const int cid = m_hoverSpikes[0].conceptId;
                if (event->modifiers() & Qt::ShiftModifier) {
                    addPinForConcept(cid, 1.0);
                    return;
                }
                setPinnedConceptId(m_pinnedConceptId == cid ? -1 : cid);
                return;
            }
        }
    } else if (event->button() == Qt::RightButton) {
        const bool wasClick = m_rightDragging && !m_moved;
        m_rightDragging = false;
        if (wasClick && m_hoverSurfaceValid && !m_hoverSpikes.empty()) {
            addPinForConcept(m_hoverSpikes[0].conceptId, -1.0);
        }
    }
}

void XenobraneStudioItem::wheelEvent(QWheelEvent *event) {
    const double dy = double(event->angleDelta().y());
    if (std::abs(dy) < 1e-3) return;
    const bool ctrl = (event->modifiers() & Qt::ControlModifier) != 0;
    const bool shift = (event->modifiers() & Qt::ShiftModifier) != 0;
    if (((m_fullStack && !ctrl) || shift) && numTaps() > 1) {
        stepDepth((dy / 120.0) * 0.35);
        event->accept();
        return;
    }
    const double factor = dy > 0 ? 1.09 : 0.92;
    m_zoom = std::clamp(m_zoom * factor, 0.45, 2.6);
    m_fbDirty = true;
    update();
    event->accept();
}

void XenobraneStudioItem::drawSculptHandles(QPainter *painter, int W, int H, float wEase) {
    if (m_pins.empty()) return;
    QFont pf(QStringLiteral("monospace"), 8, QFont::Bold);
    QFontMetrics pfm(pf);

    for (int i = 0; i < static_cast<int>(m_pins.size()); ++i) {
        auto &pin = m_pins[static_cast<std::size_t>(i)];
        pin.visible = false;

        const float hSurf = std::max(0.f, sampleGrid(m_curZAct, pin.lon, pin.lat));
        const float hOrb = hSurf + 0.20f + 0.12f * clampf(float(pin.deltaBeta), -1.2f, 2.2f);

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
        const bool isPos = (pin.deltaBeta > 0.04);
        const bool isNeg = (pin.deltaBeta < -0.04);
        const bool isActive = (m_draggingPinIdx == i || m_hoveredPinIdx == i);

        const QColor col = isPos ? (pin.locked ? QColor(QStringLiteral("#FBBF24")) : QColor(QStringLiteral("#34D399")))
                                 : (isNeg ? (pin.locked ? QColor(QStringLiteral("#C084FC")) : QColor(QStringLiteral("#818CF8")))
                                          : QColor(QStringLiteral("#CBD5E1")));

        const double baseR = isNeg ? 10.5 : 8.5;
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(col, isActive ? 2.2 : 1.5, isNeg ? Qt::DashLine : Qt::SolidLine));
        painter->drawEllipse(basePt, baseR, baseR * 0.62);

        const double beamW = 2.0 + 1.4 * std::min(2.0, std::abs(pin.deltaBeta));
        QColor glowCol = col;
        glowCol.setAlpha(95);
        painter->setPen(QPen(glowCol, beamW + 4.0, Qt::SolidLine, Qt::RoundCap));
        painter->drawLine(basePt, orbPt);
        painter->setPen(QPen(col, beamW, Qt::SolidLine, Qt::RoundCap));
        painter->drawLine(basePt, orbPt);

        const double orbR = isActive ? 8.8 : 7.4;
        if (pin.locked || isActive) {
            const double pulse = orbR + 3.2 + 1.8 * std::sin(m_animSec * 7.0 + i);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(col, pin.locked ? 2.0 : 1.5));
            painter->drawEllipse(orbPt, pulse, pulse);
        }
        painter->setBrush(QColor(11, 15, 28, 245));
        painter->setPen(QPen(col, isActive ? 2.6 : 2.0));
        painter->drawEllipse(orbPt, orbR, orbR);

        painter->setFont(pf);
        painter->setPen(col);
        const QString glyph = isPos ? QString::fromUtf8("▲")
                                    : (isNeg ? QString::fromUtf8("▼") : QString::fromUtf8("≡"));
        painter->drawText(QRectF(orbPt.x() - orbR, orbPt.y() - orbR, orbR * 2.0, orbR * 2.0),
                          Qt::AlignCenter, glyph);

        const QString strTxt = QStringLiteral("%1%2")
                                   .arg(pin.deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                                   .arg(pin.deltaBeta, 0, 'f', 1);
        const QString tag = QStringLiteral("%1 %2 %3%4")
                                .arg(isNeg ? QString::fromUtf8("⊘") : (isPos ? QString::fromUtf8("▲") : QStringLiteral("·")))
                                .arg(strTxt, pin.label.left(20))
                                .arg(pin.locked ? QStringLiteral(" [LOCK]") : QString());
        const double tw = pfm.horizontalAdvance(tag) + 12.0;
        const double th = 18.0;
        double px = orbPt.x() + 13.0;
        if (px + tw > W - 10.0) px = orbPt.x() - tw - 13.0;
        const QRectF pill(std::clamp(px, 8.0, std::max(8.0, double(W) - tw - 8.0)),
                          std::clamp(orbPt.y() - th * 0.5, 48.0, std::max(48.0, double(H) - th - 10.0)),
                          tw, th);
        painter->setBrush(QColor(11, 15, 28, 242));
        painter->setPen(QPen(col, (pin.locked || isActive) ? 1.8 : 1.2));
        painter->drawRoundedRect(pill, 4.0, 4.0);
        painter->setPen(isActive ? QColor(QStringLiteral("#FFFFFF")) : col);
        painter->drawText(pill, Qt::AlignCenter, tag);

        pin.baseScr = basePt;
        pin.handleScr = orbPt;
        pin.pillRect = pill;
        pin.visible = true;
    }
}

void XenobraneStudioItem::drawFocusInspectorCard(QPainter *painter, int W, int H,
                                                 const QPointF &anchorPt, int primaryId,
                                                 const std::vector<LocalSpikeHit> &cluster,
                                                 float localSpikeH, bool fromCanvas) {
    Q_UNUSED(fromCanvas);
    if (primaryId < 0 || primaryId >= static_cast<int>(m_concepts.size())) return;
    const auto &c0 = m_concepts[static_cast<std::size_t>(primaryId)];
    QColor domCol(QStringLiteral("#F59E0B"));
    QString domName;
    if (c0.domainId >= 0 && std::size_t(c0.domainId) < m_domains.size()) {
        domCol = m_domains[static_cast<std::size_t>(c0.domainId)].color;
        domName = m_domains[static_cast<std::size_t>(c0.domainId)].name;
    }

    QFont titleFont(QStringLiteral("monospace"), 9, QFont::Bold);
    QFont subFont(QStringLiteral("monospace"), 8);
    QFontMetrics tfm(titleFont);
    QFontMetrics sfm(subFont);

    const float cos0 = !cluster.empty() ? cluster[0].cosVal
                                        : ((primaryId < static_cast<int>(m_rawSims.size())) ? m_rawSims[primaryId] : 0.f);
    const bool hasFid = m_hasLayoutFidelity && c0.layoutFidelity >= 0.f;
    const QString fidPart = hasFid
                                ? QStringLiteral(" · 15-NN fid %1%").arg(int(std::round(clampf(c0.layoutFidelity, 0.f, 1.f) * 100.f)))
                                : QString();
    if (m_showFidelityOverlay && hasFid) {
        domCol = fidelityQColor(c0.layoutFidelity);
    }
    const QString title = c0.name.left(30);
    const QString meta = QStringLiteral("%1 · cos %2%3 · spike %4%%5")
                             .arg(shortDomainLabel(domName), cos0 >= 0.f ? QStringLiteral("+") : QString())
                             .arg(cos0, 0, 'f', 3)
                             .arg(int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f)))
                             .arg(fidPart);
    const int nSub = std::min(3, std::max(0, static_cast<int>(cluster.size()) - 1));
    const double cardW = std::clamp(std::max(double(tfm.horizontalAdvance(title)),
                                             double(sfm.horizontalAdvance(meta))) + 24.0,
                                    210.0, 310.0);
    const double cardH = 44.0 + (nSub > 0 ? (nSub * 14.0 + 8.0) : 0.0);

    double cx = anchorPt.x() + 18.0;
    if (cx + cardW > W - 12.0) cx = anchorPt.x() - cardW - 18.0;
    const double cy = std::clamp(anchorPt.y() - cardH * 0.5, 52.0, std::max(52.0, double(H) - cardH - 36.0));
    const QRectF card(std::clamp(cx, 12.0, std::max(12.0, double(W) - cardW - 12.0)), cy, cardW, cardH);

    painter->setPen(QPen(domCol, 1.2, Qt::DashLine));
    painter->drawLine(anchorPt, QPointF(card.left() < anchorPt.x() ? card.right() : card.left(),
                                        card.center().y()));

    painter->setBrush(QColor(11, 15, 28, 240));
    painter->setPen(QPen(domCol, 1.4));
    painter->drawRoundedRect(card, 5.0, 5.0);

    painter->setFont(titleFont);
    painter->setPen(QColor(QStringLiteral("#FFFFFF")));
    painter->drawText(QRectF(card.left() + 10.0, card.top() + 6.0, cardW - 20.0, 16.0),
                      Qt::AlignLeft | Qt::AlignVCenter, title);

    painter->setFont(subFont);
    painter->setPen(domCol);
    painter->drawText(QRectF(card.left() + 10.0, card.top() + 23.0, cardW - 20.0, 14.0),
                      Qt::AlignLeft | Qt::AlignVCenter, meta);

    for (int i = 0; i < nSub; ++i) {
        const auto &sh = cluster[static_cast<std::size_t>(i + 1)];
        const auto &cs = m_concepts[static_cast<std::size_t>(sh.conceptId)];
        const QString line = QStringLiteral("· %1 (%2%3)")
                                 .arg(cs.name.left(22), sh.cosVal >= 0.f ? QStringLiteral("+") : QString())
                                 .arg(sh.cosVal, 0, 'f', 2);
        painter->setPen(QColor(QStringLiteral("#CBD5E1")));
        painter->drawText(QRectF(card.left() + 10.0, card.top() + 42.0 + i * 14.0, cardW - 20.0, 14.0),
                          Qt::AlignLeft | Qt::AlignVCenter, line);
    }
}

void XenobraneStudioItem::paint(QPainter *painter) {
    if (displayMode() != "stack") {
        paintReadout(painter, readoutFrame());
        return;
    }
    const int W = std::max(1, int(std::round(width())));
    const int H = std::max(1, int(std::round(height())));
    if (W < 32 || H < 32) return;

    if (m_fb.width() != W || m_fb.height() != H) {
        m_fb = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        m_zbuf.resize(nPix);
        m_pickLon.resize(nPix);
        m_pickLat.resize(nPix);
        m_pickValid.resize(nPix);
        m_backdrop.clear();
        m_fbDirty = true;
    }

    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));

    if (m_fbDirty) {
        // PASS 1: Solid shaded 3D active terrain (writes Z-buffer & pixel-exact surface pick buffer)
        rasterizeTerrain(W, H, wEase);

        // PASS 2: Lower Ghost Branes (coral/rose wireframes with X-ray blend)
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

        for (const auto *g : lowerGhosts) {
            rasterizeWireMesh(g->coarse, g->yOff, g->hScale, g->r, g->g, g->b, g->alpha,
                              1.05f, true, 0.015f, W, H, wEase);
        }

        // PASS 3: Multi-model colored activation overlay wireframes right above the active terrain!
        if (m_compareMode == QLatin1String("overlay")) {
            int mi = 0;
            for (const auto &tr : m_traces) {
                if (!m_visibleModels.contains(tr.modelId) || tr.activeCoarse.size() != kCoarseGrid) continue;
                rasterizeWireMesh(tr.activeCoarse, 0.025f + mi * 0.022f, kActiveHScale * 0.94f,
                                  tr.color.red(), tr.color.green(), tr.color.blue(), detailedMesh() ? 128 : 92,
                                  1.0f, false, 0.035f, W, H, wEase);
                ++mi;
            }
        }

        // PASS 4: Frozen Golden Continent Canopy Wireframe
        if (m_showWire) {
            rasterizeWireMesh(m_coarseCan, kCanopyYOff, kCanopyHScale, 253, 224, 71, 68,
                              0.92f, false, 0.03f, W, H, wEase);
        }

        // PASS 5: Upper Ghost Branes (crisp cyan wireframes)
        for (const auto *g : upperGhosts) {
            rasterizeWireMesh(g->coarse, g->yOff, g->hScale, g->r, g->g, g->b, g->alpha,
                              1.05f, false, 0.02f, W, H, wEase);
        }

        m_fbDirty = false;
        if (m_hoverActive && !m_dragging && !m_rightDragging) {
            updateSurfaceHover(false);
        }
    }

    painter->drawImage(0, 0, m_fb);
    painter->setRenderHint(QPainter::Antialiasing, true);

    const int nL = numTaps();
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, nL - 1));
    const QStringList labels = tapLabels();
    const float rawGap = float(m_stackGap);
    const float effGap = (m_fullStack && nL > 8) ? (rawGap * (8.f / float(nL))) : rawGap;

    // PASS 6: Clickable Left-Edge Layer Tags on Flat Cortical Stack
    m_layerTagHits.clear();
    if (wEase < 0.35f && !m_activeGhosts.empty()) {
        QFont tagFont(QStringLiteral("monospace"), 8, QFont::Bold);
        painter->setFont(tagFont);
        QFontMetrics tfm(tagFont);

        auto drawEdgeTag = [&](int lIdx, float yOff, float hScale, bool isActive, bool isUp, const QString &ov = {}) {
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(-1.05f, 0.0f, 0.18f, yOff, hScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) return;
            if (sx < 8 || sx > W - 52 || sy < 52 || sy > H - 28) return;

            const QString lbl = !ov.isEmpty() ? ov
                                              : ((lIdx >= 0 && lIdx < labels.size()) ? labels[lIdx]
                                                                                     : QStringLiteral("D%1").arg(lIdx));
            const double tw = tfm.horizontalAdvance(lbl) + 10.0;
            const QRectF r(std::max(4.0, sx - tw - 4.0), sy - 8.0, tw, 16.0);
            const bool isHov = (!isActive && m_hoveredLayerTag == lIdx);
            const QColor col = isActive ? QColor(QStringLiteral("#FDE047"))
                                        : (isUp ? QColor(QStringLiteral("#38BDF8"))
                                                : QColor(QStringLiteral("#FA7A6B")));
            painter->setBrush(isActive ? QColor(34, 24, 10, 232)
                                       : (isHov ? QColor(28, 22, 36, 235) : QColor(11, 15, 28, 212)));
            painter->setPen(QPen(col, (isActive || isHov) ? 1.5 : 0.9));
            painter->drawRoundedRect(r, 3.0, 3.0);
            painter->setPen(isActive ? QColor(QStringLiteral("#FEF08A")) : col);
            painter->drawText(r, Qt::AlignCenter, lbl);
            if (!isActive) m_layerTagHits.push_back(LayerTagHit{r, lIdx});
        };

        for (const auto &g : m_activeGhosts) {
            drawEdgeTag(g.layerIdx, g.yOff, g.hScale, false, g.yOff > 0.f);
        }
        drawEdgeTag(dIdx, 0.f, kActiveHScale, true, false,
                    QStringLiteral("ACTIVE · %1").arg(dIdx < labels.size() ? labels[dIdx] : QStringLiteral("D%1").arg(dIdx)));
    }

    // PASS 7: Optional Domain Continent Labels
    if (m_showDomainLabels && !m_domains.empty()) {
        QFont domFont(QStringLiteral("monospace"), 8, QFont::Bold);
        painter->setFont(domFont);
        QFontMetrics dfm(domFont);
        std::vector<QRectF> placedDom;
        for (const auto &dm : m_domains) {
            const float hC = sampleGrid(m_curZCan, dm.lon, dm.lat);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(dm.lon, dm.lat, hC, kCanopyYOff + 0.02f, kCanopyHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.10f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 16 || sx > W - 16 || sy < 56 || sy > H - 48) continue;

            const QString lbl = shortDomainLabel(dm.name);
            const double tw = dfm.horizontalAdvance(lbl) + 8.0;
            const QRectF box(sx - tw * 0.5, sy - 6.5, tw, 13.0);
            bool ov = false;
            for (const auto &ex : placedDom) {
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) { ov = true; break; }
            }
            if (ov) continue;
            placedDom.push_back(box);
            painter->setPen(Qt::NoPen);
            painter->setBrush(QColor(11, 15, 28, 198));
            painter->drawRoundedRect(box, 2.5, 2.5);
            painter->setPen(dm.color);
            painter->drawText(box, Qt::AlignCenter, lbl);
        }
    }

    // PASS 7-bis: Per-Concept 15-NN Layout Fidelity Markers when FIDELITY overlay is active
    if (m_showFidelityOverlay && m_hasLayoutFidelity && !m_concepts.empty()) {
        const int C = static_cast<int>(m_concepts.size());
        const int stride = std::max(1, C / 240);
        for (int i = 0; i < C; i += stride) {
            const auto &c = m_concepts[static_cast<std::size_t>(i)];
            if (c.layoutFidelity < 0.f) continue;
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.018f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 8 || sx > W - 8 || sy < 44 || sy > H - 16) continue;
            painter->setPen(QPen(QColor(8, 12, 22, 200), 1.0));
            painter->setBrush(fidelityQColor(c.layoutFidelity));
            painter->drawEllipse(QPointF(sx, sy), 2.8, 2.8);
        }
    }

    // PASS 8: Multi-Model Thought-Flight Ribbons + Glowing Per-Model Beacons
    if (m_showRibbons) {
        for (const auto &tr : m_traces) {
            if (!m_visibleModels.contains(tr.modelId) || tr.ribbonLonLat.empty()) continue;
            bool hasPrev = false;
            QPointF prevP;
            float prevLon = 0.f;
            QPointF lastPt;
            bool hasLast = false;
            const int nPts = static_cast<int>(tr.ribbonLonLat.size());
            for (int t = 0; t < nPts; ++t) {
                const float ln = float(tr.ribbonLonLat[static_cast<std::size_t>(t)].x());
                const float lt = float(tr.ribbonLonLat[static_cast<std::size_t>(t)].y());
                const float hS = std::max(0.f, sampleGrid(m_curZAct, ln, lt));
                float wx, wy, wz, rx, ry, rz, sx, sy, zd;
                mapWorldPos(ln, lt, hS + 0.045f, 0.f, kActiveHScale, wEase, wx, wy, wz);
                rotWorld(wx, wy, wz, rx, ry, rz);
                if (wEase > 0.55f && rz < -0.05f) { hasPrev = false; continue; }
                if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrev = false; continue; }
                const QPointF pp(sx, sy);
                if (hasPrev && (wEase > 0.5f || std::abs(ln - prevLon) < 0.95f)) {
                    const float age = float(t + 1) / float(nPts);
                    QColor c = tr.color;
                    c.setAlpha(int((0.35f + 0.65f * age) * 255.f));
                    painter->setPen(QPen(c, 1.5 + 1.8 * age, Qt::SolidLine, Qt::RoundCap));
                    painter->drawLine(prevP, pp);
                }
                painter->setPen(Qt::NoPen);
                painter->setBrush(tr.color);
                painter->drawEllipse(pp, 2.2, 2.2);
                prevP = pp;
                prevLon = ln;
                hasPrev = true;
                lastPt = pp;
                hasLast = true;
            }
            if (hasLast) {
                const double pulse = 7.0 + 2.0 * std::sin(m_animSec * 6.5);
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(QColor(tr.color.red(), tr.color.green(), tr.color.blue(), 175), 1.6));
                painter->drawEllipse(lastPt, pulse, pulse);
                painter->setBrush(Qt::white);
                painter->setPen(QPen(tr.color, 2.2));
                painter->drawEllipse(lastPt, 4.2, 4.2);
            }
        }
    }

    // PASS 9: 3D Vertical Depth-Evolution Pillar piercing ALL cortical layers
    if (m_showPillar && nL > 1 && !m_traces.empty()) {
        const ModelTrace *pillarTr = &m_traces[0];
        for (const auto &tr : m_traces) {
            if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) {
                pillarTr = &tr;
                break;
            }
            if (m_visibleModels.contains(tr.modelId)) {
                pillarTr = &tr;
                if (m_focusModel.isEmpty()) break;
            }
        }
        struct PillarNode {
            QPointF pt;
            int layer = 0;
            float diff = 0.f;
            float lon = 0.f;
            bool ok = false;
        };
        std::vector<PillarNode> nodes(static_cast<std::size_t>(nL));
        for (int l = 0; l < nL; ++l) {
            if (l >= static_cast<int>(pillarTr->pillarLonLat.size())) continue;
            const float ln = float(pillarTr->pillarLonLat[static_cast<std::size_t>(l)].x());
            const float lt = float(pillarTr->pillarLonLat[static_cast<std::size_t>(l)].y());
            const float diff = float(l) - float(m_depthT);
            const float dy = diff * (m_fullStack ? effGap : (std::abs(diff) <= 1.05f ? rawGap : rawGap * 0.72f));
            float hUse = 0.45f;
            float hsUse = kGhostHScale;
            if (l == dIdx) {
                hUse = std::max(0.f, sampleGrid(m_curZAct, ln, lt)) + 0.05f;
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

        QPen glowPen(QColor(244, 114, 182, 92), 5.2, Qt::SolidLine, Qt::RoundCap);
        QPen dashPen(QColor(244, 114, 182, 238), 2.4, Qt::CustomDashLine, Qt::RoundCap);
        dashPen.setDashPattern({5.0, 3.5});
        for (int l = 1; l < nL; ++l) {
            const auto &a = nodes[static_cast<std::size_t>(l - 1)];
            const auto &b = nodes[static_cast<std::size_t>(l)];
            if (!a.ok || !b.ok) continue;
            if (wEase <= 0.5f && std::abs(a.lon - b.lon) >= 0.95f) continue;
            painter->setPen(glowPen);
            painter->drawLine(a.pt, b.pt);
            painter->setPen(dashPen);
            painter->drawLine(a.pt, b.pt);
        }

        for (const auto &nd : nodes) {
            if (!nd.ok) continue;
            const bool isCur = (nd.layer == dIdx);
            const bool isUp = (float(nd.layer) > float(m_depthT));
            if (isCur) {
                painter->setBrush(QColor(QStringLiteral("#FDE047")));
                painter->setPen(QPen(QColor(QStringLiteral("#FFFFFF")), 1.8));
                painter->drawEllipse(nd.pt, 5.2, 5.2);
            } else {
                painter->setPen(Qt::NoPen);
                painter->setBrush(isUp ? QColor(QStringLiteral("#38BDF8")) : QColor(QStringLiteral("#FA7A6B")));
                painter->drawEllipse(nd.pt, 3.6, 3.6);
            }
            if (isCur || nd.layer == 0 || nd.layer == nL - 1) {
                QFont nf(QStringLiteral("monospace"), isCur ? 9 : 8, isCur ? QFont::Bold : QFont::DemiBold);
                painter->setFont(nf);
                const QString lbl = (nd.layer < labels.size()) ? labels[nd.layer] : QStringLiteral("D%1").arg(nd.layer);
                const QColor bCol = isCur ? QColor(QStringLiteral("#FDE047"))
                                          : (isUp ? QColor(QStringLiteral("#7DD3FC"))
                                                  : QColor(QStringLiteral("#FDA4AF")));
                QFontMetrics nfm(nf);
                const QRectF bRect(nd.pt.x() + 7.0, nd.pt.y() - 7.0, nfm.horizontalAdvance(lbl) + 8.0, 14.0);
                painter->setPen(Qt::NoPen);
                painter->setBrush(QColor(11, 15, 28, 224));
                painter->drawRoundedRect(bRect, 2.5, 2.5);
                painter->setPen(bCol);
                painter->drawText(bRect, Qt::AlignCenter, lbl);
            }
        }
    }

    // PASS 10: Optional Top-5 Static Peak Labels + ★ Pinned Concept Beacon
    const bool spotlight = !detailedMesh() && !m_showPeakLabels && m_pinnedConceptId < 0 &&
                           !m_hoverSurfaceValid && m_sidebarHoverId < 0 && m_pins.empty() && !m_curTerrainDiverging;
    if ((m_showPeakLabels || spotlight) && !m_top10.empty()) {
        QFont lblFont(QStringLiteral("monospace"), 8, QFont::DemiBold);
        painter->setFont(lblFont);
        QFontMetrics fm(lblFont);
        std::vector<QRectF> placed;
        for (int rank = 0; rank < std::min(spotlight ? 1 : 5, static_cast<int>(m_top10.size())); ++rank) {
            const int id = m_top10[static_cast<std::size_t>(rank)];
            const auto &c = m_concepts[static_cast<std::size_t>(id)];
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < 0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (spotlight) {
                drawPeakCallout(painter, {sx, sy}, c.name, m_rawSims[id], QColor("#f4b75b"));
                break;
            }
            if (sx < 14 || sx > W - 150 || sy < 56 || sy > H - 46) continue;

            const QColor col = (c.domainId >= 0 && std::size_t(c.domainId) < m_domains.size())
                                   ? m_domains[static_cast<std::size_t>(c.domainId)].color
                                   : QColor(QStringLiteral("#F59E0B"));
            painter->setPen(QPen(col, 1.4));
            painter->setBrush(Qt::white);
            painter->drawEllipse(QPointF(sx, sy), rank == 0 ? 4.2 : 3.2, rank == 0 ? 4.2 : 3.2);

            const QString txt = QStringLiteral("%1. %2").arg(rank + 1).arg(c.name.left(24));
            const QRectF box(sx + 8.0, sy - 8.0, fm.horizontalAdvance(txt) + 10.0, 16.0);
            bool ov = false;
            for (const auto &ex : placed)
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) { ov = true; break; }
            if (ov) continue;
            placed.push_back(box);
            painter->setBrush(QColor(11, 15, 28, 236));
            painter->setPen(QPen(col, rank == 0 ? 1.4 : 1.0));
            painter->drawRoundedRect(box, 3.0, 3.0);
            painter->setPen(QColor(QStringLiteral("#FFFFFF")));
            painter->drawText(box, Qt::AlignCenter, txt);
        }
    }

    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < static_cast<int>(m_concepts.size())) {
        const auto &c = m_concepts[static_cast<std::size_t>(m_pinnedConceptId)];
        const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(c.lon, c.lat, hS + 0.06f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            const double pulse = 7.5 + 2.5 * std::sin(m_animSec * 6.0);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(QStringLiteral("#FDE047")), 2.0));
            painter->drawEllipse(pt, pulse, pulse);
            painter->setBrush(QColor(QStringLiteral("#FDE047")));
            painter->drawEllipse(pt, 4.2, 4.2);

            QFont pf(QStringLiteral("monospace"), 9, QFont::Bold);
            painter->setFont(pf);
            QFontMetrics pfm(pf);
            const QString tag = QString::fromUtf8("★ ") + c.name.left(26);
            const QRectF box(sx + 12.0, sy - 9.0, pfm.horizontalAdvance(tag) + 12.0, 18.0);
            painter->setBrush(QColor(11, 15, 28, 240));
            painter->setPen(QPen(QColor(QStringLiteral("#FDE047")), 1.4));
            painter->drawRoundedRect(box, 4.0, 4.0);
            painter->setPen(QColor(QStringLiteral("#FEF08A")));
            painter->drawText(box, Qt::AlignCenter, tag);
        }
    }

    // PASS 11: Interactive 3D Draggable Sculpt Pin Orbs
    drawSculptHandles(painter, W, H, wEase);

    // PASS 12: Hover-to-Focus Spike Inspector (either sidebar-hovered concept or live canvas hover!)
    if (m_sidebarHoverId >= 0 && m_sidebarHoverId < static_cast<int>(m_concepts.size())) {
        const auto &c = m_concepts[static_cast<std::size_t>(m_sidebarHoverId)];
        const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(c.lon, c.lat, hS + 0.04f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(QStringLiteral("#38BDF8")), 2.0));
            painter->drawEllipse(pt, 9.0, 9.0);
            drawFocusInspectorCard(painter, W, H, pt, m_sidebarHoverId, {}, hS, false);
        }
    } else if (m_hoverSurfaceValid && !m_hoverSpikes.empty() && !m_dragging && !m_rightDragging) {
        const auto &top = m_hoverSpikes[0];
        const auto &c = m_concepts[static_cast<std::size_t>(top.conceptId)];
        const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(c.lon, c.lat, hS + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if (projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(QStringLiteral("#FDE047")), 1.8));
            painter->drawEllipse(pt, 8.0, 8.0);
            drawFocusInspectorCard(painter, W, H, pt, top.conceptId, m_hoverSpikes,
                                   std::max(m_hoverH, top.height), true);
        }
    }
}

FlightCanvas::Frame XenobraneStudioItem::readoutFrame() const {
    Frame f;
    f.accent = QColor("#ffc36c");
    f.ground = QColor("#0b101d");
    f.context = (m_previewTrace ? tr("Preview  ·  ") : QString()) + m_stepLabel;
    if (m_traces.empty() || m_topConcepts.isEmpty() || (m_visibleModels.empty() && m_focusModel.isEmpty()))
        return f;
    f.selected = m_sidebarHoverId >= 0 ? m_sidebarHoverId : m_pinnedConceptId;
    f.nx = kNLon;
    f.ny = kNLat;
    f.terrain = m_curZAct;
    auto add = [&](int id, QColor color) {
        auto &c = m_concepts[id];
        f.rows.push_back({id, c.name, {c.lon, c.lat}, color, m_rawSims[id], {}});
    };
    for (const auto &v : m_topConcepts) {
        const auto m = v.toMap();
        add(m["id"].toInt(), QColor(m["color"].toString()));
    }
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < conceptCount() &&
        std::find(m_top10.begin(), m_top10.end(), m_pinnedConceptId) == m_top10.end())
        add(m_pinnedConceptId, f.accent);

    if (displayMode() == "map") {
        f.diverging = m_curTerrainDiverging;
        f.positive = m_divPosCol;
        f.negative = m_divNegCol;
        f.difference = m_modelA + " − " + (m_compareMode == "diff" ? m_modelB :
                       (m_focusModel.isEmpty() ? tr("Consensus") : m_focusModel));
        if (!m_pins.empty()) f.context += tr("  ·  Sculpt preview");
        return f;
    }

    if (!m_pins.empty()) f.context += tr("  ·  Scores before sculpting");
    std::vector<float> z;
    if (displayMode() == "models") {
        for (const auto &trace : m_traces) {
            if (!m_visibleModels.contains(trace.modelId)) continue;
            if (trace.modelId == m_focusModel) f.activeColumn = double(f.columns.size());
            sampleTraceZ(trace, m_tokenFrac, m_depthFrac, z);
            const QString detail = trace.displayName + "  ·  " + trace.activeDepthLabel +
                                   "  ·  " + trace.activeTokenText;
            f.addColumn({trace.displayName, trace.modelId, detail, trace.color}, z, m_uXeno, m_kDim);
        }
    } else {
        f.activeColumn = m_depthT;
        // Each model has its own tap count. Reuse the stack's relative-depth
        // interpolation and normalize the sum before computing cosine.
        for (int d = 0; d < numTaps(); ++d) {
            const double frac = double(d) / std::max(1, numTaps() - 1);
            std::vector<float> sum(m_kDim);
            for (const auto &trace : m_traces) {
                if (m_focusModel.isEmpty() ? !m_visibleModels.contains(trace.modelId)
                                           : m_focusModel != trace.modelId) continue;
                sampleTraceZ(trace, m_tokenFrac, frac, z);
                for (int k = 0; k < std::min(int(z.size()), m_kDim); ++k) sum[k] += z[k];
            }
            const float norm = std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.f));
            for (auto &v : sum) v /= std::max(1.e-8f, norm);
            const QString lbl = QString::number(qRound(100 * frac)) + "%";
            f.addColumn({lbl, {}, tr("Relative depth %1").arg(lbl), {}}, sum, m_uXeno, m_kDim);
        }
    }
    return f;
}

// XBRN v2 stores per-member tensors after the consensus and alignment matrices.
// Seek to a single tap, keeping the full multi-GB bundle off the UI heap.
void XenobraneStudioItem::prepareProbe(SelfieComparison::Reading &reading, int tap, int id,
                                        const std::vector<float> &context) const {
    QFile file(m_projectionFile);
    if (!file.open(QIODevice::ReadOnly) ||
        QFileInfo(file).lastModified().toMSecsSinceEpoch() != m_projectionTime) {
        reading.error = tr("Bundle changed or missing. Reopen it and run a flight.");
        return;
    }
    qint64 offset = m_projectionStart;
    const qint64 dims = m_kDim;
    reading.error = tr("No fitted projection for this model and depth");
    if (dims < 1 || dims > 4096 || int(context.size()) != dims) return;
    for (const auto &v : m_memberStats) {
        const auto member = v.toMap();
        const qint64 h = member["hidden_dim"].toInt(), taps = member["num_taps"].toInt();
        if (h <= 0 || h > 131072 || taps <= 0 || taps > 4096) return;
        const qint64 size = 4 * (taps * (2 + h + 2*h*dims + dims) + conceptCount()*dims);
        if (offset > file.size() || size > file.size() - offset) return;
        if (member["model_id"].toString() != reading.model) {
            offset += size;
            continue;
        }
        if (tap < 0 || tap >= taps || h*dims > 32*1024*1024) return;
        const qint64 muX = offset + 8*taps;
        const qint64 pinv = muX + 4*taps*h*(1+dims);
        const qint64 muT = pinv + 4*taps*dims*h;
        std::vector<float> x(h), inverse(dims*h), target(dims);
        auto read = [&](qint64 at, std::vector<float> &vec) {
            const qint64 bytes = 4 * qint64(vec.size());
            return file.seek(at) && file.read(reinterpret_cast<char *>(vec.data()), bytes) == bytes;
        };
        qint32 block = -1;
        if (!file.seek(offset + 4*tap) || file.read(reinterpret_cast<char *>(&block), 4) != 4 ||
            !read(muX + 4*tap*h, x) || !read(pinv + 4*tap*dims*h, inverse) ||
            !read(muT + 4*tap*dims, target)) return;
        // Old NPZ builds stored ordinal tap numbers in place of block IDs.
        // In that case the server may have sampled a different layer from
        // the one used to fit this tap. Never mix that trace into the probe.
        const auto labels = member["tap_labels"].toStringList();
        std::vector<qint32> blocks(taps);
        if (!file.seek(offset) || file.read(reinterpret_cast<char *>(blocks.data()), 4*taps) != 4*taps) return;
        static const QRegularExpression explicitLayer(QStringLiteral(R"(^[LB](\d+)\b)"));
        for (int i = 0; i < std::min(taps, qint64(labels.size())); ++i) {
            const auto match = explicitLayer.match(labels[i]);
            if (match.hasMatch() && match.captured(1).toInt() != blocks[i]) {
                reading.conceptOnly = true;
                break;
            }
        }
        reading.block = reading.conceptOnly ? -1 : block;
        const float *u = m_uXeno.data() + id*dims;
        auto lift = [&](const float *z) {
            auto result = x;
            for (int k = 0; k < dims; ++k) {
                const float value = z[k] - target[k];
                for (int i = 0; i < h; ++i) result[i] += value * inverse[k*h + i];
            }
            return result;
        };
        auto normalize = [](std::vector<float> &vec) {
            const double norm = std::sqrt(std::inner_product(vec.begin(), vec.end(), vec.begin(), 0.));
            if (!std::isfinite(norm) || norm < 1.e-8) return false;
            for (float &x : vec) x /= norm;
            return true;
        };
        // Match the sub-peak decoder's 85/15 mix, reconstructing the context
        // from this trace because XBRN flights carry Z, not raw residuals.
        auto value = lift(u);
        if (!normalize(value)) return;
        if (!reading.conceptOnly) {
            auto local = lift(context.data());
            if (!normalize(local)) return;
            for (int i = 0; i < h; ++i) value[i] = .85f * value[i] + .15f * local[i];
            if (!normalize(value)) return;
        }
        reading.residual = QByteArray(reinterpret_cast<const char *>(value.data()), h * 4);
        reading.error.clear();
        return;
    }
}

void XenobraneStudioItem::captureProbe(int id, QPointF location) {
    auto at = [&](int i) { return QPointF(m_concepts[i].lon, m_concepts[i].lat); };
    if (id < 0) id = nearestConcept(location, conceptCount(), at);
    if (id < 0 || id >= conceptCount()) return;
    SelfieComparison::Point p;
    p.id = id;
    p.location = at(id);
    p.name = m_concepts[id].name;
    p.context = m_stepLabel;
    p.key = QString("%1/%2/%3/%4").arg(id).arg(m_tokenFrac, 0, 'g', 12).arg(m_depthFrac, 0, 'g', 12)
            .arg(m_visibleModels.join(','));
    for (const auto &trace : m_traces) {
        if (!m_visibleModels.contains(trace.modelId) || trace.numTaps <= 0 || trace.numTokens <= 0) continue;
        SelfieComparison::Reading reading;
        reading.model = trace.modelId;
        reading.name = trace.displayName;
        reading.depth = trace.activeDepthLabel;
        reading.token = trace.activeTokenText;
        const int tap = qRound(m_depthFrac * (trace.numTaps - 1));
        if (m_previewTrace || !m_bundleLoaded || m_flightBundleId != m_bundleId) {
            reading.error = tr("Open the matching bundle and run a flight");
        } else if (trace.kDim != m_kDim || trace.zEma.size() !=
                   size_t(trace.numTokens) * trace.numTaps * m_kDim) {
            reading.error = tr("Trace dimensions do not match this bundle");
        } else {
            std::vector<float> z;
            sampleTraceZ(trace, m_tokenFrac, double(tap)/std::max(1,trace.numTaps-1), z);
            reading.cosine = std::inner_product(z.begin(), z.end(), m_uXeno.data() + size_t(id)*m_kDim, 0.);
            prepareProbe(reading, tap, id, z);
        }
        p.readings.push_back(std::move(reading));
    }
    probes()->add(std::move(p));
}

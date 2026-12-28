#include "xenobrane_studio.h"
#include "brane_palette.h"
#include "concept_brane.h"
#include "thick_brane.h"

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

void rebuildEmaForBuffer(const std::vector<float> &src, std::vector<float> &dst,
                         int numTokens, int numTaps, int kDim, float beta) {
    dst = src;
    if (beta < 0.01f || numTokens <= 1 || numTaps <= 0 || kDim <= 0) return;
    for (int t = 1; t < numTokens; ++t) {
        for (int d = 0; d < numTaps; ++d) {
            const std::size_t prevOff = (static_cast<std::size_t>(t - 1) * numTaps + d) * kDim;
            const std::size_t curOff = (static_cast<std::size_t>(t) * numTaps + d) * kDim;
            if (curOff + kDim > dst.size() || curOff + kDim > src.size()) continue;
            float sq = 0.f;
            for (int k = 0; k < kDim; ++k) {
                const float v = beta * dst[prevOff + k] + (1.f - beta) * src[curOff + k];
                dst[curOff + k] = v;
                sq += v * v;
            }
            const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
            for (int k = 0; k < kDim; ++k) dst[curOff + k] *= inv;
        }
    }
}

void decodeOobField(const QVariantMap &tm, const QString &b64Key, const QString &listKey,
                    const QString &meanKey, double fallbackMean, std::vector<float> &outVec,
                    float &outMean) {
    outVec.clear();
    outMean = -1.f;
    const QString oobB64 = tm.value(b64Key).toString();
    if (!oobB64.isEmpty()) {
        const QByteArray oRaw = QByteArray::fromBase64(oobB64.toLatin1());
        const std::size_t nOob = static_cast<std::size_t>(oRaw.size()) / sizeof(float);
        outVec.resize(nOob);
        if (nOob > 0) {
            std::memcpy(outVec.data(), oRaw.constData(), nOob * sizeof(float));
            double sumO = 0.0;
            int cntO = 0;
            for (float v : outVec) {
                if (std::isfinite(v) && v >= 0.f) {
                    sumO += double(clampf(v, 0.f, 1.f));
                    ++cntO;
                }
            }
            if (cntO > 0) outMean = float(sumO / double(cntO));
        }
    } else if (!listKey.isEmpty() && tm.contains(listKey)) {
        const QVariantList oList = tm.value(listKey).toList();
        outVec.reserve(static_cast<std::size_t>(oList.size()));
        double sumO = 0.0;
        int cntO = 0;
        for (const QVariant &ov : oList) {
            bool ok = false;
            const double dv = ov.toDouble(&ok);
            const float fv = ok ? clampf(float(dv), 0.f, 1.f) : -1.f;
            outVec.push_back(fv);
            if (fv >= 0.f) {
                sumO += double(fv);
                ++cntO;
            }
        }
        if (cntO > 0) outMean = float(sumO / double(cntO));
    }
    if (!meanKey.isEmpty() && tm.contains(meanKey)) {
        const double mo = tm.value(meanKey, -1.0).toDouble();
        if (mo >= 0.0) outMean = clampf(float(mo), 0.f, 1.f);
    } else if (outMean < 0.f && fallbackMean >= 0.0) {
        outMean = clampf(float(fallbackMean), 0.f, 1.f);
    }
}

inline void shadeDivergingVertex(float z, float nx, float ny, float nz, bool light,
                                 const QColor &posCol, const QColor &negCol,
                                 float &r, float &g, float &b) {
    const float mag = clampf(std::abs(z), 0.f, 1.f);
    const QColor &c = (z >= 0.f) ? posCol : negCol;
    const float l1 = std::max(0.f, nx * 0.42f + ny * 0.74f + nz * 0.52f);
    const float l2 = std::max(0.f, nx * -0.55f + ny * 0.35f + nz * 0.75f);
    const float mix = std::pow(mag, 0.72f);
    if (light) {
        const float baseR = 0.855f, baseG = 0.852f, baseB = 0.824f;
        const float shade = 0.92f + 0.08f * l1 + 0.03f * l2;
        r = clampf((baseR + (float(c.redF()) - baseR) * mix * 0.72f) * shade, 0.f, 1.f);
        g = clampf((baseG + (float(c.greenF()) - baseG) * mix * 0.72f) * shade, 0.f, 1.f);
        b = clampf((baseB + (float(c.blueF()) - baseB) * mix * 0.72f) * shade, 0.f, 1.f);
    } else {
        const float baseR = 0.04f, baseG = 0.04f, baseB = 0.06f;
        const float shade = 0.48f + 0.52f * l1 + 0.20f * l2 + 0.20f * mag;
        r = clampf((baseR + (float(c.redF()) - baseR) * mix) * shade, 0.f, 1.f);
        g = clampf((baseG + (float(c.greenF()) - baseG) * mix) * shade, 0.f, 1.f);
        b = clampf((baseB + (float(c.blueF()) - baseB) * mix) * shade, 0.f, 1.f);
    }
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

inline void shadeMatingVertex(float z, float h, float nx, float ny, float nz,
                              float &r, float &g, float &b) {
    const float mag = clampf(std::abs(z), 0.f, 1.f);
    float br = 0.f, bg = 0.f, bb = 0.f;
    matingHonestyColor(h, br, bg, bb);
    const float l1 = std::max(0.f, nx * 0.42f + ny * 0.74f + nz * 0.52f);
    const float l2 = std::max(0.f, nx * -0.55f + ny * 0.35f + nz * 0.75f);
    const float spec = std::pow(std::max(0.f, ny * 0.60f + nz * 0.80f), 14.f) * (0.14f + 0.28f * mag);
    const float shade = 0.36f + 0.62f * l1 + 0.18f * l2 + 0.22f * mag;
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

    m_coarseAct.assign(kCoarseGrid, 0.f);
    m_targetCoarseAct.assign(kCoarseGrid, 0.f);
    m_renderCoarseAct.assign(kCoarseGrid, 0.f);
    m_targetRenderCoarseAct.assign(kCoarseGrid, 0.f);
    m_curZAct.assign(kNGrid, 0.f);

    buildDefaultAtlas();
    loadPreviewFlight(QStringLiteral("Explain how geometric symmetry unifies neural representations across architectures"),
                      {QStringLiteral("qwen4"), QStringLiteral("nemochonk"),
                       QStringLiteral("deepseek"), QStringLiteral("muse")});

    m_timer.setInterval(16);  // Smooth 60 FPS morph, playback, sweep, beacon pulse
    connect(&m_timer, &QTimer::timeout, this, &XenobraneStudioItem::tickAnimation);
    m_timer.start();
}

QColor XenobraneStudioItem::colorForModelId(const QString &modelId) {
    const QString k = modelId.toLower();
    if (k == QLatin1String("qwen4")) return QColor(QStringLiteral("#A855F7"));
    if (k == QLatin1String("nemochonk")) return QColor(QStringLiteral("#CF3C4E"));
    if (k == QLatin1String("deepseek")) return QColor(QStringLiteral("#38BDF8"));
    if (k == QLatin1String("muse")) return QColor(QStringLiteral("#0866FF"));
    if (k == QLatin1String("inkling")) return QColor(QStringLiteral("#F472B6"));
    if (k == QLatin1String("choir")) return QColor(QStringLiteral("#A78BFA"));
    if (k == QLatin1String("cascade")) return QColor(QStringLiteral("#76B900"));
    if (k == QLatin1String("daughter")) return QColor(QStringLiteral("#2DD4BF"));
    return QColor(QStringLiteral("#F59E0B"));
}

QString XenobraneStudioItem::displayNameForModelId(const QString &modelId) {
    const QString k = modelId.toLower();
    if (k == QLatin1String("qwen4")) return QStringLiteral("Qwen 4");
    if (k == QLatin1String("nemochonk")) return QStringLiteral("Mistral NemoChonk");
    if (k == QLatin1String("deepseek")) return QStringLiteral("DeepSeek-V4.1");
    if (k == QLatin1String("muse")) return QStringLiteral("Meta Muse Glimmer 1.5");
    if (k == QLatin1String("inkling")) return QStringLiteral("Inkling-2");
    if (k == QLatin1String("choir")) return QStringLiteral("Choir Toroid");
    if (k == QLatin1String("cascade")) return QStringLiteral("NVIDIA Nemotron Cascade 3");
    if (k == QLatin1String("daughter")) return QStringLiteral("Daughter (EIM-1)");
    return modelId;
}

const XenobraneStudioItem::ModelTrace *XenobraneStudioItem::activeAutobraneTrace() const {
    if (!m_focusModel.isEmpty()) {
        for (const auto &tr : m_traces) {
            if (tr.modelId == m_focusModel) return &tr;
        }
    }
    for (const auto &tr : m_traces) {
        if (m_visibleModels.contains(tr.modelId) && tr.hasAutobrane) return &tr;
    }
    for (const auto &tr : m_traces) {
        if (m_visibleModels.contains(tr.modelId)) return &tr;
    }
    return m_traces.empty() ? nullptr : &m_traces[0];
}

const XenobraneStudioItem::ModelTrace *XenobraneStudioItem::tokenReferenceTrace() const {
    if (m_braneSpace == QLatin1String("autobrane")) {
        return activeAutobraneTrace();
    }
    if (!m_focusModel.isEmpty()) {
        for (const auto &tr : m_traces) {
            if (tr.modelId == m_focusModel && tr.numTokens > 0) return &tr;
        }
    }
    for (const auto &tr : m_traces) {
        if (m_visibleModels.contains(tr.modelId) && tr.hasXenobrane && tr.numTokens > 0) return &tr;
    }
    for (const auto &tr : m_traces) {
        if (tr.numTokens > 0) return &tr;
    }
    return m_traces.empty() ? nullptr : &m_traces[0];
}

void XenobraneStudioItem::syncActiveAtlas() {
    if (m_braneSpace == QLatin1String("autobrane")) {
        if (const auto *ab = activeAutobraneTrace()) {
            if (ab->autobraneAtlas) {
                m_activeAtlas = ab->autobraneAtlas;
                m_famTag = QStringLiteral("%1 · Autobrane · %2C · %3D · %4L")
                               .arg(ab->displayName)
                               .arg(m_activeAtlas->conceptCount())
                               .arg(m_activeAtlas->kDim)
                               .arg(std::max(1, ab->autobraneNumTaps));
                return;
            }
        }
    }
    m_activeAtlas = m_xenoAtlas;
    if (m_activeAtlas) {
        m_famTag = m_activeAtlas->famTag.isEmpty()
                       ? QStringLiteral("XBRN-v2 · Shared Consensus")
                       : m_activeAtlas->famTag;
    }
}

int XenobraneStudioItem::numTaps() const {
    if (m_braneSpace == QLatin1String("autobrane")) {
        if (const auto *ab = activeAutobraneTrace()) {
            if (ab->hasAutobrane && ab->autobraneNumTaps > 0) return ab->autobraneNumTaps;
            if (ab->numTaps > 0) return ab->numTaps;
        }
    }
    if (const auto *ref = tokenReferenceTrace()) {
        if (ref->numTaps > 0) return ref->numTaps;
    }
    return 8;
}

QStringList XenobraneStudioItem::tapLabels() const {
    if (m_braneSpace == QLatin1String("autobrane")) {
        if (const auto *ab = activeAutobraneTrace()) {
            if (ab->hasAutobrane && !ab->autobraneTapLabels.isEmpty()) return ab->autobraneTapLabels;
            if (!ab->tapLabels.isEmpty()) return ab->tapLabels;
        }
    }
    if (const auto *ref = tokenReferenceTrace()) {
        if (!ref->tapLabels.isEmpty()) return ref->tapLabels;
    }
    QStringList out;
    const int n = std::max(1, numTaps());
    for (int d = 0; d < n; ++d) {
        out.append(QStringLiteral("D%1·%2%").arg(d).arg(int(std::round(100.0 * d / std::max(1, n - 1)))));
    }
    return out;
}

int XenobraneStudioItem::tokenCount() const {
    if (const auto *ref = tokenReferenceTrace()) return ref->numTokens;
    return 0;
}

void XenobraneStudioItem::buildDefaultAtlas() {
    m_xenoAtlas = BraneAtlas::buildDefaultPreviewAtlas();
    m_activeAtlas = m_xenoAtlas;
    m_famTag = m_xenoAtlas->famTag;
    m_top10.clear();
    m_rawSims.assign(static_cast<std::size_t>(m_activeAtlas->conceptCount()), 0.f);
    m_curRes.assign(static_cast<std::size_t>(m_activeAtlas->conceptCount()), 0.f);
    refreshSearchResults();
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
    QStringList memberIds;
    for (const auto &member : members) {
        const auto entry = member.toObject();
        const auto id = entry.value(QStringLiteral("model_id")).toString();
        if (!id.isEmpty()) memberIds.append(id);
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
        {QStringLiteral("member_ids"), memberIds},
        {QStringLiteral("member_names"), displayNames},
        {QStringLiteral("mnn25_matrix"), asList(mnn)},
        {QStringLiteral("cka_matrix"), asList(cka)}
    };
    auto xAtlas = QSharedPointer<BraneAtlas>::create();
    xAtlas->packPath = path;
    xAtlas->famTag = QStringLiteral("XBRN-v2 · %1C · %2D · %3M").arg(C).arg(K).arg(M);
    xAtlas->mode = m_bundleName;
    xAtlas->kDim = static_cast<int>(K);
    xAtlas->isXenobrane = true;
    xAtlas->uXeno = std::move(uXeno);

    // Optional per-concept 15-NN layout fidelity metadata
    std::vector<float> fidVals;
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
            xAtlas->hasLayoutFidelity = true;
            xAtlas->meanLayoutFidelity = float(sumF / double(C));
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
            xAtlas->hasLayoutFidelity = true;
            xAtlas->meanLayoutFidelity = float(sumF / double(C));
        }
    }
    if (meta.contains(QStringLiteral("mean_layout_fidelity")) &&
        meta.value(QStringLiteral("mean_layout_fidelity")).isDouble()) {
        const double mf = meta.value(QStringLiteral("mean_layout_fidelity")).toDouble(-1.0);
        if (mf >= 0.0) {
            xAtlas->meanLayoutFidelity = clampf(float(mf), 0.f, 1.f);
            if (!xAtlas->hasLayoutFidelity && !fidVals.empty()) xAtlas->hasLayoutFidelity = true;
        }
    }

    // Optional Operational Sheafbrane Mating Honesty & Sheaf Ghost metadata
    xAtlas->braneKind = meta.value(QStringLiteral("brane_kind")).toString(QStringLiteral("static_anchor"));
    auto decodeU8Range = [&](const QString &key, float lo, float hi) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < C) return out;
        out.resize(C);
        const float span = hi - lo;
        for (std::uint32_t i = 0; i < C; ++i) {
            out[i] = lo + (float(static_cast<std::uint8_t>(raw[int(i)])) / 255.0f) * span;
        }
        return out;
    };
    auto decodeI16Unit = [&](const QString &key) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < static_cast<std::size_t>(C) * 2) return out;
        out.resize(C);
        for (std::uint32_t i = 0; i < C; ++i) {
            const std::uint16_t u =
                static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i)])) |
                (static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i + 1)])) << 8);
            out[i] = clampf(float(static_cast<std::int16_t>(u)) / 32767.0f, -1.f, 1.f);
        }
        return out;
    };
    const auto honVals = decodeU8Range(QStringLiteral("mating_honesty_u8_b64"), 0.f, 1.f);
    const auto aeVals = decodeU8Range(QStringLiteral("anti_echo_u8_b64"), 0.f, 2.f);
    const auto sgVals = decodeU8Range(QStringLiteral("sheaf_gluing_u8_b64"), -1.f, 1.f);
    const auto oxVals = decodeU8Range(QStringLiteral("op_xeno_u8_b64"), -1.f, 1.f);
    const auto gLonVals = decodeI16Unit(QStringLiteral("sheaf_ghost_lon_i16_b64"));
    const auto gLatVals = decodeI16Unit(QStringLiteral("sheaf_ghost_lat_i16_b64"));
    if (honVals.size() == C) {
        xAtlas->hasMatingHonesty = true;
        double sumH = 0.0;
        for (float v : honVals) sumH += double(v);
        xAtlas->meanMatingHonesty = float(sumH / double(C));
    }
    if (meta.contains(QStringLiteral("mean_mating_honesty")) &&
        meta.value(QStringLiteral("mean_mating_honesty")).isDouble()) {
        const double mh = meta.value(QStringLiteral("mean_mating_honesty")).toDouble(-1.0);
        if (mh >= 0.0) xAtlas->meanMatingHonesty = clampf(float(mh), 0.f, 1.f);
    }
    xAtlas->meanAntiEchoLift = float(meta.value(QStringLiteral("mean_anti_echo_lift")).toDouble(0.0));
    xAtlas->meanSheafGluing = float(meta.value(QStringLiteral("mean_sheaf_gluing")).toDouble(0.0));
    xAtlas->meanOpXenoAlignment = float(meta.value(QStringLiteral("mean_op_xeno_alignment")).toDouble(0.0));
    m_bundleSummary.insert(QStringLiteral("brane_kind"), xAtlas->braneKind);
    m_bundleSummary.insert(QStringLiteral("mean_mating_honesty"), double(xAtlas->meanMatingHonesty));

    // Parse per-member spectral diagnostics (effective_rank, variance_captured, mating_honesty, etc.)
    m_memberStats.clear();
    QStringList bundleMemberIds;
    for (const auto &mv : meta.value(QStringLiteral("members")).toArray()) {
        if (!mv.isObject()) continue;
        const QJsonObject jm = mv.toObject();
        QVariantMap sm;
        const QString mid = jm.value(QStringLiteral("model_id")).toString();
        if (!mid.isEmpty()) bundleMemberIds.append(mid);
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
        sm.insert(QStringLiteral("mean_mating_honesty"), jm.value(QStringLiteral("mean_mating_honesty")).toDouble(-1.0));
        sm.insert(QStringLiteral("tap_labels"), jm["tap_labels"].toVariant());
        m_memberStats.append(sm);
    }

    for (const auto &dv : meta.value(QStringLiteral("domains")).toArray()) {
        const QJsonObject d = dv.toObject();
        xAtlas->domains.push_back({d.value(QStringLiteral("n")).toString(),
                                   QColor(d.value(QStringLiteral("c")).toString(QStringLiteral("#94A3B8"))),
                                   float(d.value(QStringLiteral("lon")).toDouble()),
                                   float(d.value(QStringLiteral("lat")).toDouble())});
    }

    xAtlas->concepts.reserve(C);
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
        if (i < honVals.size()) c.matingHonesty = honVals[i];
        if (i < aeVals.size()) c.antiEchoLift = aeVals[i];
        if (i < sgVals.size()) c.sheafGluing = sgVals[i];
        if (i < oxVals.size()) c.opXenoAlignment = oxVals[i];
        if (i < gLonVals.size() && i < gLatVals.size()) {
            c.sheafGhostLon = gLonVals[i];
            c.sheafGhostLat = gLatVals[i];
            c.hasSheafGhost = true;
        }
        const float lonR = c.lon * kPi;
        const float latR = c.lat * kLatScale;
        const float cl = std::cos(latR);
        c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
        xAtlas->concepts.push_back(std::move(c));
    }

    xAtlas->rebuildCanopyField(float(m_fmriSharpness));
    xAtlas->rebuildFidelityField(float(m_fmriSharpness));
    xAtlas->rebuildMatingField(float(m_fmriSharpness));
    // Auto-activate Sheaf Mating Honesty & Tear-Vector overlay whenever an Operational Sheafbrane is opened
    if (xAtlas->hasMatingHonesty) {
        m_showMatingOverlay = true;
        m_showFidelityOverlay = false;
    } else {
        m_showMatingOverlay = false;
    }
    m_xenoAtlas = xAtlas;
    syncActiveAtlas();

    m_top10.clear();
    m_rawSims.assign(static_cast<std::size_t>(activeAtlas().conceptCount()), 0.f);
    m_curRes.assign(static_cast<std::size_t>(activeAtlas().conceptCount()), 0.f);
    m_bundleLoaded = true;
    m_statusText = tr("%1 · %2 concepts · %3 models · %4D consensus")
                       .arg(m_bundleName)
                       .arg(C)
                       .arg(M)
                       .arg(K);
    if (!bundleMemberIds.isEmpty()) {
        loadPreviewFlight(m_activePrompt.isEmpty() ? tr("Why does gravity bend spacetime?") : m_activePrompt,
                          bundleMemberIds);
    } else {
        recomputeActiveFields(true);
    }
    refreshSearchResults();
    emit bundleChanged();
    update();
    return true;
}

void XenobraneStudioItem::rebuildAllEma() {
    const float beta = float(m_emaBeta);
    for (auto &tr : m_traces) {
        rebuildEmaForBuffer(tr.zProj, tr.zEma, tr.numTokens, tr.numTaps, tr.kDim, beta);
        rebuildEmaForBuffer(tr.autobraneZProj, tr.autobraneZEma, tr.numTokens,
                            tr.autobraneNumTaps, tr.autobraneKDim, beta);
    }
}

void XenobraneStudioItem::rebuildTokenList() {
    m_flightTokens.clear();
    const auto *ref = tokenReferenceTrace();
    if (!ref || ref->numTokens <= 0) {
        emit flightTokensChanged();
        return;
    }
    const int n = ref->numTokens;
    bool inThink = false;
    for (int i = 0; i < n; ++i) {
        const QString tok = (i < ref->tokenTexts.size()) ? ref->tokenTexts[i] : QStringLiteral("#%1").arg(i);
        const bool isPrompt = (ref->tracePromptTokens > 0 && i < ref->tracePromptTokens);
        if (tok.contains(QLatin1String("[THINK]")) || tok.contains(QLatin1String("<think>"))) inThink = true;
        const bool thinking = inThink || tok.startsWith(QLatin1String("[THINK"));
        if (tok.contains(QLatin1String("[/THINK]")) || tok.contains(QLatin1String("</think>"))) inThink = false;
        QVariantMap m;
        m.insert(QStringLiteral("idx"), i);
        m.insert(QStringLiteral("tok"), tok);
        m.insert(QStringLiteral("thinking"), thinking);
        m.insert(QStringLiteral("isPrompt"), isPrompt);
        m_flightTokens.append(m);
    }
    emit flightTokensChanged();
}

void XenobraneStudioItem::rebuildModelOutputs() {
    m_modelOutputs.clear();
    int maxGen = 0;
    for (const auto &tr : m_traces) {
        maxGen = std::max(maxGen, tr.generatedTokens);
    }
    m_maxOutputTokens = maxGen;
    for (const auto &tr : m_traces) {
        QVariantMap m;
        m.insert(QStringLiteral("model_id"), tr.modelId);
        m.insert(QStringLiteral("display_name"), tr.displayName);
        m.insert(QStringLiteral("color"), tr.color.name());
        m.insert(QStringLiteral("visible"), m_visibleModels.contains(tr.modelId));
        m.insert(QStringLiteral("state"), tr.state);
        m.insert(QStringLiteral("output_text"), tr.outputText);
        m.insert(QStringLiteral("reasoning_text"), tr.reasoningText);
        m.insert(QStringLiteral("finish_reason"), tr.finishReason);
        m.insert(QStringLiteral("prompt_tokens"), tr.promptTokens);
        m.insert(QStringLiteral("generated_tokens"), tr.generatedTokens);
        m.insert(QStringLiteral("rel_length_ratio"),
                 maxGen > 0 ? double(tr.generatedTokens) / double(maxGen) : 0.0);
        m.insert(QStringLiteral("prefill_tps"), tr.prefillTps);
        m.insert(QStringLiteral("decode_tps"), tr.decodeTps);
        m.insert(QStringLiteral("elapsed_ms"), tr.elapsedMs);
        m.insert(QStringLiteral("error"), tr.error);
        m.insert(QStringLiteral("has_xenobrane"), tr.hasXenobrane);
        m.insert(QStringLiteral("has_autobrane"), tr.hasAutobrane);
        m.insert(QStringLiteral("autobrane_pack_path"), tr.autobranePackPath);
        m.insert(QStringLiteral("autobrane_fam_tag"), tr.autobraneFamTag);
        m.insert(QStringLiteral("autobrane_mode"), tr.autobraneMode);
        m.insert(QStringLiteral("autobrane_concept_count"), tr.autobraneConceptCount);
        m.insert(QStringLiteral("autobrane_k_dim"), tr.autobraneKDim);
        m.insert(QStringLiteral("autobrane_num_taps"), tr.autobraneNumTaps);
        m.insert(QStringLiteral("top_concept"),
                 tr.hasAutobrane && !tr.autobraneTopConcept.isEmpty() ? tr.autobraneTopConcept
                                                                       : tr.topConceptName);
        m.insert(QStringLiteral("xeno_top_concept"), tr.topConceptName);
        m.insert(QStringLiteral("autobrane_top_concept"), tr.autobraneTopConcept);
        m.insert(QStringLiteral("peak"), double(tr.hasAutobrane ? tr.autobranePeak : tr.peakResonance));
        m.insert(QStringLiteral("out_of_brane"),
                 double(tr.hasAutobrane && tr.autobraneActiveOob >= 0.f ? tr.autobraneActiveOob
                                                                         : tr.activeOutOfBrane));
        m.insert(QStringLiteral("xeno_oob"), double(tr.activeOutOfBrane));
        m.insert(QStringLiteral("autobrane_oob"), double(tr.autobraneActiveOob));
        m.insert(QStringLiteral("active_token_text"), tr.activeTokenText);
        m.insert(QStringLiteral("active_depth_label"),
                 tr.hasAutobrane && !tr.autobraneActiveDepthLabel.isEmpty()
                     ? tr.autobraneActiveDepthLabel
                     : tr.activeDepthLabel);
        m_modelOutputs.append(m);
    }
    emit flightOutputsChanged();
}

void XenobraneStudioItem::sampleVecZ(const std::vector<float> &zBuf, int numTokens, int numTaps,
                                     int kDim, double tFrac, double dFrac,
                                     std::vector<float> &outZ, double smoothAmt) {
    outZ.assign(static_cast<std::size_t>(std::max(0, kDim)), 0.f);
    if (numTokens <= 0 || numTaps <= 0 || kDim <= 0 || zBuf.empty()) return;

    const double tf = std::clamp(tFrac, 0.0, 1.0) * double(std::max(0, numTokens - 1));
    const double df = std::clamp(dFrac, 0.0, 1.0) * double(std::max(0, numTaps - 1));
    const int t0 = std::clamp(int(std::floor(tf)), 0, numTokens - 1);
    const int t1 = std::min(numTokens - 1, t0 + 1);
    const float ut = float(tf - double(t0));
    const int d0 = std::clamp(int(std::floor(df)), 0, numTaps - 1);
    const int d1 = std::min(numTaps - 1, d0 + 1);
    const float ud = float(df - double(d0));

    const auto ptr = [&](int t, int d) -> const float * {
        const std::size_t off = (static_cast<std::size_t>(t) * numTaps + d) * kDim;
        return (off + kDim <= zBuf.size()) ? (zBuf.data() + off) : nullptr;
    };
    const float *z00 = ptr(t0, d0);
    const float *z10 = ptr(t1, d0);
    const float *z01 = ptr(t0, d1);
    const float *z11 = ptr(t1, d1);
    if (!z00 || !z10 || !z01 || !z11) return;

    const float smoothBlend = float(std::clamp(smoothAmt, 0.0, 1.0));
    if (smoothBlend > 0.01f && numTokens >= 3 && t0 != t1 && ut > 1e-4f && ut < 0.9999f) {
        const int tm1 = std::max(0, t0 - 1);
        const int tp1 = std::min(numTokens - 1, t1 + 1);
        const float *zm0 = ptr(tm1, d0);
        const float *zm1 = ptr(tm1, d1);
        const float *zp0 = ptr(tp1, d0);
        const float *zp1 = ptr(tp1, d1);
        if (zm0 && zm1 && zp0 && zp1) {
            const float u = ut;
            const float u2 = u * u;
            const float u3 = u2 * u;
            const float h00 = 2.f * u3 - 3.f * u2 + 1.f;
            const float h10 = u3 - 2.f * u2 + u;
            const float h01 = -2.f * u3 + 3.f * u2;
            const float h11 = u3 - u2;
            const float oneMinusUd = 1.f - ud;
            const float oneMinusU = 1.f - u;
            const float oneMinusS = 1.f - smoothBlend;
            float sq = 0.f;
            for (int k = 0; k < kDim; ++k) {
                const float p0 = zm0[k] * oneMinusUd + zm1[k] * ud;
                const float p1 = z00[k] * oneMinusUd + z01[k] * ud;
                const float p2 = z10[k] * oneMinusUd + z11[k] * ud;
                const float p3 = zp0[k] * oneMinusUd + zp1[k] * ud;
                const float m1 = 0.5f * (p2 - p0);
                const float m2 = 0.5f * (p3 - p1);
                const float vCubic = h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
                const float vLin = p1 * oneMinusU + p2 * u;
                const float v = vLin * oneMinusS + vCubic * smoothBlend;
                outZ[static_cast<std::size_t>(k)] = v;
                sq += v * v;
            }
            const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
            for (int k = 0; k < kDim; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
            return;
        }
    }

    float sq = 0.f;
    for (int k = 0; k < kDim; ++k) {
        const float v0 = z00[k] * (1.f - ut) + z10[k] * ut;
        const float v1 = z01[k] * (1.f - ut) + z11[k] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        outZ[static_cast<std::size_t>(k)] = v;
        sq += v * v;
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < kDim; ++k) outZ[static_cast<std::size_t>(k)] *= inv;
}

void XenobraneStudioItem::sampleTraceZ(const ModelTrace &tr, double tFrac, double dFrac,
                                       std::vector<float> &outZ) const {
    sampleVecZ(tr.zEma, tr.numTokens, tr.numTaps, tr.kDim, tFrac, dFrac, outZ, m_temporalSmoothing);
}

void XenobraneStudioItem::evalZToCoarse(const float *z, int zDim, std::vector<float> &outCoarse,
                                        bool captureActiveSims, QString *topConceptOut,
                                        float *peakOut) {
    if (!m_activeAtlas) {
        outCoarse.assign(kCoarseGrid, 0.f);
        return;
    }
    m_activeAtlas->evalZToCoarse(z, zDim, float(m_fmriSharpness), outCoarse,
                                 captureActiveSims ? &m_rawSims : nullptr,
                                 captureActiveSims ? &m_curRes : nullptr,
                                 captureActiveSims ? &m_top10 : nullptr,
                                 topConceptOut, peakOut);
}

XenobraneStudioItem::ModelTrace XenobraneStudioItem::parseTraceMap(const QVariantMap &tm,
                                                                   int defaultKDim) const {
    ModelTrace tr;
    tr.modelId = tm.value(QStringLiteral("model_id")).toString();
    tr.displayName = tm.value(QStringLiteral("display_name"), displayNameForModelId(tr.modelId)).toString();
    const QString hex = tm.value(QStringLiteral("theme_hex")).toString();
    tr.color = hex.isEmpty() ? colorForModelId(tr.modelId) : QColor(hex);
    tr.numTokens = tm.value(QStringLiteral("num_tokens")).toInt();
    tr.numTaps = tm.value(QStringLiteral("num_taps")).toInt();
    tr.kDim = tm.value(QStringLiteral("k_dim"), defaultKDim).toInt();
    if (tr.kDim <= 0) tr.kDim = m_xenoAtlas ? m_xenoAtlas->kDim : 64;
    for (const QVariant &tl : tm.value(QStringLiteral("tap_labels")).toList())
        tr.tapLabels.append(tl.toString());
    for (const QVariant &tt : tm.value(QStringLiteral("token_texts")).toList())
        tr.tokenTexts.append(tt.toString());

    const QByteArray raw = QByteArray::fromBase64(tm.value(QStringLiteral("z_proj_b64")).toString().toLatin1());
    const std::size_t nFloats = static_cast<std::size_t>(raw.size()) / sizeof(float);
    tr.zProj.resize(nFloats);
    if (nFloats > 0) std::memcpy(tr.zProj.data(), raw.constData(), nFloats * sizeof(float));
    tr.hasXenobrane = tm.contains(QStringLiteral("has_xenobrane"))
                          ? tm.value(QStringLiteral("has_xenobrane")).toBool()
                          : (!tr.zProj.empty() && tr.numTokens > 0 && tr.numTaps > 0);
    decodeOobField(tm, QStringLiteral("out_of_brane_b64"), QStringLiteral("out_of_brane"),
                   QStringLiteral("mean_out_of_brane"), -1.0, tr.outOfBrane, tr.meanOutOfBrane);

    // Output & telemetry fields
    tr.error = tm.value(QStringLiteral("error")).toString();
    tr.state = tm.value(QStringLiteral("state"),
                        tr.error.isEmpty() ? QStringLiteral("done") : QStringLiteral("error"))
                   .toString();
    tr.outputText = tm.value(QStringLiteral("output_text")).toString();
    tr.reasoningText = tm.value(QStringLiteral("reasoning_text")).toString();
    tr.finishReason = tm.value(QStringLiteral("finish_reason")).toString();
    tr.promptTokens = tm.value(QStringLiteral("prompt_tokens")).toInt();
    tr.tracePromptTokens = tm.value(QStringLiteral("trace_prompt_tokens")).toInt();
    tr.generatedTokens = tm.value(QStringLiteral("generated_tokens")).toInt();
    tr.prefillTps = tm.value(QStringLiteral("prefill_tps")).toDouble();
    tr.decodeTps = tm.value(QStringLiteral("decode_tps")).toDouble();
    tr.elapsedMs = tm.value(QStringLiteral("elapsed_ms")).toDouble();

    // Distinct per-model Autobrane projection fields
    tr.autobranePackPath = tm.value(QStringLiteral("autobrane_pack_path")).toString();
    tr.autobraneFamTag = tm.value(QStringLiteral("autobrane_fam_tag")).toString();
    tr.autobraneMode = tm.value(QStringLiteral("autobrane_mode")).toString();
    tr.autobraneConceptCount = tm.value(QStringLiteral("autobrane_concept_count")).toInt();
    tr.autobraneKDim = tm.value(QStringLiteral("autobrane_k_dim")).toInt();
    tr.autobraneNumTaps = tm.value(QStringLiteral("autobrane_num_taps")).toInt();
    for (const QVariant &tl : tm.value(QStringLiteral("autobrane_tap_labels")).toList())
        tr.autobraneTapLabels.append(tl.toString());

    const QByteArray abRaw =
        QByteArray::fromBase64(tm.value(QStringLiteral("autobrane_z_proj_b64")).toString().toLatin1());
    const std::size_t nAbFloats = static_cast<std::size_t>(abRaw.size()) / sizeof(float);
    tr.autobraneZProj.resize(nAbFloats);
    if (nAbFloats > 0) std::memcpy(tr.autobraneZProj.data(), abRaw.constData(), nAbFloats * sizeof(float));
    decodeOobField(tm, QStringLiteral("autobrane_out_of_brane_b64"), QString(),
                   QStringLiteral("autobrane_mean_oob"), -1.0, tr.autobraneOutOfBrane,
                   tr.autobraneMeanOob);

    tr.hasAutobrane = tm.contains(QStringLiteral("has_autobrane"))
                          ? tm.value(QStringLiteral("has_autobrane")).toBool()
                          : (!tr.autobraneZProj.empty() && tr.autobraneNumTaps > 0 && tr.autobraneKDim > 0);
    if (tr.hasAutobrane && !tr.autobranePackPath.isEmpty()) {
        tr.autobraneAtlas = BraneAtlas::loadV1Pack(tr.autobranePackPath);
        if (tr.autobraneAtlas && tr.autobraneConceptCount <= 0) {
            tr.autobraneConceptCount = tr.autobraneAtlas->conceptCount();
        }
    }
    return tr;
}

void XenobraneStudioItem::ingestFlightResult(const QVariantMap &result) {
    probes()->reset();
    m_flightBundleId = result.value(QStringLiteral("bundle_id")).toString();
    m_activePrompt = result.value(QStringLiteral("prompt")).toString();
    m_previewTrace = false;
    m_traces.clear();
    m_visibleModels.clear();
    const int kDim = result.value(QStringLiteral("k_dim"), m_xenoAtlas ? m_xenoAtlas->kDim : 64).toInt();
    const double topMeanOob = result.value(QStringLiteral("mean_out_of_brane"), -1.0).toDouble();
    bool anyOutputs = false;

    for (const QVariant &tv : result.value(QStringLiteral("traces")).toList()) {
        ModelTrace tr = parseTraceMap(tv.toMap(), kDim);
        if (tr.meanOutOfBrane < 0.f && topMeanOob >= 0.0 && tr.hasXenobrane) {
            tr.meanOutOfBrane = clampf(float(topMeanOob), 0.f, 1.f);
        }
        if (!tr.outputText.isEmpty() || !tr.reasoningText.isEmpty() || !tr.error.isEmpty() ||
            tr.generatedTokens > 0) {
            anyOutputs = true;
        }
        m_visibleModels.append(tr.modelId);
        m_traces.push_back(std::move(tr));
    }
    m_hasRealOutputs = anyOutputs;

    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;
    if (m_braneSpace != QLatin1String("autobrane")) {
        m_focusModel.clear();
    } else if (m_focusModel.isEmpty() && !m_traces.empty()) {
        m_focusModel = m_traces[0].modelId;
    }

    syncActiveAtlas();
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    rebuildAllEma();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit bundleChanged();
    emit viewChanged();
    update();
}

void XenobraneStudioItem::syncFlightJobStatus(const QVariantMap &job) {
    const QString jid = job.value(QStringLiteral("job_id")).toString();
    const QString prompt = job.value(QStringLiteral("prompt")).toString();
    const QString bundleId = job.value(QStringLiteral("bundle_id")).toString();
    const QVariantList models = job.value(QStringLiteral("models")).toList();
    if (models.isEmpty()) return;

    const bool isNewJob = (m_previewTrace || (!jid.isEmpty() && jid != m_activeJobId) ||
                           (jid.isEmpty() && prompt != m_activePrompt));
    if (isNewJob) {
        probes()->reset();
        m_previewTrace = false;
        m_activeJobId = jid;
        m_flightBundleId = bundleId;
        m_activePrompt = prompt;
        m_hasRealOutputs = true;
        m_traces.clear();
        m_visibleModels.clear();
        for (const QVariant &mv : models) {
            const QVariantMap mm = mv.toMap();
            ModelTrace tr;
            tr.modelId = mm.value(QStringLiteral("model_id")).toString();
            tr.displayName = mm.value(QStringLiteral("display_name"), displayNameForModelId(tr.modelId)).toString();
            const QString hex = mm.value(QStringLiteral("theme_hex")).toString();
            tr.color = hex.isEmpty() ? colorForModelId(tr.modelId) : QColor(hex);
            tr.state = mm.value(QStringLiteral("state"), QStringLiteral("queued")).toString();
            tr.outputText = mm.value(QStringLiteral("output_text")).toString();
            tr.reasoningText = mm.value(QStringLiteral("reasoning_text")).toString();
            tr.finishReason = mm.value(QStringLiteral("finish_reason")).toString();
            tr.promptTokens = mm.value(QStringLiteral("prompt_tokens")).toInt();
            tr.generatedTokens = mm.value(QStringLiteral("generated_tokens")).toInt();
            tr.prefillTps = mm.value(QStringLiteral("prefill_tps")).toDouble();
            tr.decodeTps = mm.value(QStringLiteral("decode_tps")).toDouble();
            tr.elapsedMs = mm.value(QStringLiteral("elapsed_ms")).toDouble();
            tr.error = mm.value(QStringLiteral("error")).toString();
            tr.hasXenobrane = false;
            tr.hasAutobrane = false;
            m_visibleModels.append(tr.modelId);
            m_traces.push_back(std::move(tr));
        }
        if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
        if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;
        if (m_braneSpace == QLatin1String("autobrane") && !m_traces.empty()) {
            m_focusModel = m_traces[0].modelId;
        } else {
            m_focusModel.clear();
        }
        syncActiveAtlas();
        rebuildTokenList();
        recomputeActiveFields(true);
        emit viewChanged();
        update();
        return;
    }

    if (!jid.isEmpty() && m_activeJobId.isEmpty()) m_activeJobId = jid;
    m_hasRealOutputs = true;
    for (const QVariant &mv : models) {
        const QVariantMap mm = mv.toMap();
        const QString mid = mm.value(QStringLiteral("model_id")).toString();
        for (auto &tr : m_traces) {
            if (tr.modelId != mid) continue;
            tr.state = mm.value(QStringLiteral("state"), tr.state).toString();
            const QString out = mm.value(QStringLiteral("output_text")).toString();
            if (!out.isEmpty() || tr.outputText.isEmpty()) tr.outputText = out;
            const QString reas = mm.value(QStringLiteral("reasoning_text")).toString();
            if (!reas.isEmpty() || tr.reasoningText.isEmpty()) tr.reasoningText = reas;
            const QString fin = mm.value(QStringLiteral("finish_reason")).toString();
            if (!fin.isEmpty()) tr.finishReason = fin;
            const int pt = mm.value(QStringLiteral("prompt_tokens")).toInt();
            if (pt > 0) tr.promptTokens = pt;
            const int gt = mm.value(QStringLiteral("generated_tokens")).toInt();
            if (gt >= tr.generatedTokens) tr.generatedTokens = gt;
            const double dtps = mm.value(QStringLiteral("decode_tps")).toDouble();
            if (dtps > 0.0) tr.decodeTps = dtps;
            const double ptps = mm.value(QStringLiteral("prefill_tps")).toDouble();
            if (ptps > 0.0) tr.prefillTps = ptps;
            const double ems = mm.value(QStringLiteral("elapsed_ms")).toDouble();
            if (ems > 0.0) tr.elapsedMs = ems;
            const QString err = mm.value(QStringLiteral("error")).toString();
            if (!err.isEmpty()) tr.error = err;
            break;
        }
    }
    rebuildModelOutputs();
}

void XenobraneStudioItem::ingestModelTrace(const QString &bundleId, const QString &prompt,
                                           int kDim, const QVariantMap &traceMap) {
    if (!bundleId.isEmpty()) m_flightBundleId = bundleId;
    if (!prompt.isEmpty()) m_activePrompt = prompt;
    m_previewTrace = false;
    m_hasRealOutputs = true;

    ModelTrace parsed = parseTraceMap(traceMap, kDim > 0 ? kDim : (m_xenoAtlas ? m_xenoAtlas->kDim : 64));
    rebuildEmaForBuffer(parsed.zProj, parsed.zEma, parsed.numTokens, parsed.numTaps,
                        parsed.kDim, float(m_emaBeta));
    rebuildEmaForBuffer(parsed.autobraneZProj, parsed.autobraneZEma, parsed.numTokens,
                        parsed.autobraneNumTaps, parsed.autobraneKDim, float(m_emaBeta));

    bool replaced = false;
    for (auto &existing : m_traces) {
        if (existing.modelId == parsed.modelId) {
            existing = std::move(parsed);
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        if (!m_visibleModels.contains(parsed.modelId)) m_visibleModels.append(parsed.modelId);
        m_traces.push_back(std::move(parsed));
    }

    syncActiveAtlas();
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    rebuildTokenList();
    recomputeActiveFields(true);
    emit bundleChanged();
    emit viewChanged();
    update();
}

void XenobraneStudioItem::loadPreviewFlight(const QString &prompt, const QStringList &modelIds) {
    probes()->reset();
    m_previewTrace = true;
    m_hasRealOutputs = false;
    m_activeJobId.clear();
    m_activePrompt = prompt;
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
    const auto &xAtlas = *m_xenoAtlas;
    const int xK = xAtlas.kDim;
    const int xC = xAtlas.conceptCount();

    for (int mi = 0; mi < modelIds.size(); ++mi) {
        const QString mid = modelIds[mi];
        ModelTrace tr;
        tr.modelId = mid;
        tr.displayName = displayNameForModelId(mid);
        tr.color = colorForModelId(mid);
        tr.state = QStringLiteral("preview");
        tr.numTokens = nTok;
        tr.numTaps = nTaps;
        tr.kDim = xK;
        tr.hasXenobrane = true;
        tr.tracePromptTokens = nTok;
        for (int d = 0; d < nTaps; ++d)
            tr.tapLabels.append(QStringLiteral("D%1·%2%").arg(d).arg(int(std::round(100.0 * d / (nTaps - 1)))));
        for (int t = 0; t < nTok; ++t)
            tr.tokenTexts.append(t < words.size() ? words[t] : QStringLiteral("tok%1").arg(t));

        const int xStrideTok = std::max(5, int(std::round(double(xC) * 0.193)));
        const int xStrideMod = std::max(3, int(std::round(double(xC) * 0.0731)));
        const int xBaseOff = (xC > 1000) ? (1000 + (xC - 1000) / 7) : 12;

        tr.zProj.resize(static_cast<std::size_t>(nTok) * nTaps * xK, 0.f);
        for (int t = 0; t < nTok; ++t) {
            const int cShared = (xBaseOff + t * xStrideTok) % std::max(1, xC);
            const int cModel = (cShared + (mi + 1) * xStrideMod) % std::max(1, xC);
            for (int d = 0; d < nTaps; ++d) {
                const float alpha = float(d) / float(std::max(1, nTaps - 1));
                float *dst = tr.zProj.data() + (static_cast<std::size_t>(t) * nTaps + d) * xK;
                const float *uS = xAtlas.uXeno.data() + static_cast<std::size_t>(cShared) * xK;
                const float *uM = xAtlas.uXeno.data() + static_cast<std::size_t>(cModel) * xK;
                double sq = 0.0;
                for (int k = 0; k < xK; ++k) {
                    const float v = (0.72f - 0.18f * alpha) * uS[k] + (0.32f + 0.28f * alpha) * uM[k];
                    dst[k] = v;
                    sq += double(v) * v;
                }
                const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
                for (int k = 0; k < xK; ++k) dst[k] *= inv;
            }
        }

        // Load real companion per-model Autobrane pack next to the loaded .xbrn2 bundle when available;
        // only synthesize the 64-concept offline preview atlas when no real bundle is loaded.
        QSharedPointer<BraneAtlas> loadedAb;
        QString loadedAbPath;
        if (m_bundleLoaded && !m_bundlePath.isEmpty()) {
            const QFileInfo bfi(m_bundlePath);
            const QString xenoDir = bfi.absolutePath();
            const QString stem = bfi.completeBaseName();
            const QStringList candidates = {
                xenoDir + QStringLiteral("/autobrane_packs/") + mid + QLatin1Char('-') + m_bundleId + QStringLiteral("-autobrane.bin"),
                xenoDir + QStringLiteral("/autobrane_packs/") + mid + QLatin1Char('-') + stem + QStringLiteral("-autobrane.bin"),
            };
            for (const QString &cand : candidates) {
                if (QFileInfo::exists(cand)) {
                    loadedAb = BraneAtlas::loadV1Pack(cand);
                    if (loadedAb) {
                        loadedAbPath = cand;
                        break;
                    }
                }
            }
        }

        if (loadedAb || !m_bundleLoaded) {
            tr.autobraneAtlas = loadedAb ? loadedAb : BraneAtlas::buildModelPreviewAtlas(mid, tr.displayName);
            const auto &abAtlas = *tr.autobraneAtlas;
            tr.hasAutobrane = true;
            tr.autobranePackPath = loadedAbPath;
            tr.autobraneFamTag = abAtlas.famTag;
            tr.autobraneMode = loadedAb ? abAtlas.mode : QStringLiteral("Autobrane Preview");
            tr.autobraneConceptCount = abAtlas.conceptCount();
            tr.autobraneKDim = abAtlas.kDim;
            const int abTaps = (loadedAb && abAtlas.numTaps > 0) ? abAtlas.numTaps : nTaps;
            tr.autobraneNumTaps = abTaps;
            if (loadedAb && abAtlas.tapLabels.size() >= abTaps) {
                tr.autobraneTapLabels = abAtlas.tapLabels.mid(0, abTaps);
            } else {
                for (int d = 0; d < abTaps; ++d) {
                    tr.autobraneTapLabels.append(QStringLiteral("L%1").arg((d + 1) * (5 + (mi % 3))));
                }
            }
            const int abC = abAtlas.conceptCount();
            const int abK = abAtlas.kDim;
            const int abStrideTok = std::max(7, int(std::round(double(abC) * 0.193)));
            const int abStrideMod = std::max(5, int(std::round(double(abC) * 0.0893)));
            const int abBaseOff = (abC > 1000) ? (1000 + (abC - 1000) / 5) : 3;
            tr.autobraneZProj.resize(static_cast<std::size_t>(nTok) * abTaps * abK, 0.f);
            for (int t = 0; t < nTok; ++t) {
                const int cA = (abBaseOff + t * abStrideTok + mi * abStrideMod) % std::max(1, abC);
                const int cB = (cA + abStrideMod + 5) % std::max(1, abC);
                for (int d = 0; d < abTaps; ++d) {
                    const float alpha = float(d) / float(std::max(1, abTaps - 1));
                    float *dst = tr.autobraneZProj.data() + (static_cast<std::size_t>(t) * abTaps + d) * abK;
                    const float *uA = abAtlas.uXeno.data() + static_cast<std::size_t>(cA) * abK;
                    const float *uB = abAtlas.uXeno.data() + static_cast<std::size_t>(cB) * abK;
                    double sq = 0.0;
                    for (int k = 0; k < abK; ++k) {
                        const float v = (0.78f - 0.25f * alpha) * uA[k] + (0.28f + 0.35f * alpha) * uB[k];
                        dst[k] = v;
                        sq += double(v) * v;
                    }
                    const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
                    for (int k = 0; k < abK; ++k) dst[k] *= inv;
                }
            }
        } else {
            // Real bundle loaded without standalone companion .bin packs: let Autobrane tiles fall back
            // cleanly to the real loaded Xenobrane atlas rather than a synthetic 64-concept preview.
            tr.hasAutobrane = false;
        }

        m_visibleModels.append(mid);
        m_traces.push_back(std::move(tr));
    }
    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;
    if (m_braneSpace != QLatin1String("autobrane")) {
        m_focusModel.clear();
    } else if (!m_traces.empty()) {
        m_focusModel = m_traces[0].modelId;
    }

    syncActiveAtlas();
    m_depthFrac = 0.60;
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_tokenFrac = 1.0;
    m_playT = double(std::max(0, tokenCount() - 1));

    rebuildAllEma();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit bundleChanged();
    emit viewChanged();
    update();
}

XenobraneStudioItem::TileSnapshot XenobraneStudioItem::buildAutobraneTile(const QString &modelId) const {
    TileSnapshot snap;
    snap.modelId = modelId;
    snap.displayName = displayNameForModelId(modelId);
    snap.color = colorForModelId(modelId);
    snap.state = QStringLiteral("idle");

    const ModelTrace *tr = nullptr;
    for (const auto &t : m_traces) {
        if (t.modelId == modelId) {
            tr = &t;
            break;
        }
    }
    if (!tr) return snap;

    snap.displayName = tr->displayName;
    snap.color = tr->color;
    snap.state = tr->state;
    snap.error = tr->error;
    snap.generatedTokens = tr->generatedTokens;
    snap.decodeTps = tr->decodeTps;

    const bool useDistinct = tr->hasAutobrane && tr->autobraneAtlas && !tr->autobraneZEma.empty() &&
                             tr->numTokens > 0 && tr->autobraneNumTaps > 0 && tr->autobraneKDim > 0;
    const bool useXenoFallback = !useDistinct && tr->hasXenobrane && m_xenoAtlas && !tr->zEma.empty() &&
                                 tr->numTokens > 0 && tr->numTaps > 0 && tr->kDim > 0;
    if (!useDistinct && !useXenoFallback) return snap;

    snap.hasDistinctAutobrane = useDistinct;
    snap.atlas = useDistinct ? tr->autobraneAtlas : m_xenoAtlas;
    const int nTaps = useDistinct ? tr->autobraneNumTaps : tr->numTaps;
    const int kDim = useDistinct ? tr->autobraneKDim : tr->kDim;
    const auto &zBuf = useDistinct ? tr->autobraneZEma : tr->zEma;
    const auto &tLabels = useDistinct ? tr->autobraneTapLabels : tr->tapLabels;
    const auto &oobBuf = useDistinct ? tr->autobraneOutOfBrane : tr->outOfBrane;
    const float meanOob = useDistinct ? tr->autobraneMeanOob : tr->meanOutOfBrane;

    const int tIdx = std::clamp(int(std::round(m_tokenFrac * (tr->numTokens - 1))), 0, tr->numTokens - 1);
    const int dIdx = std::clamp(int(std::round(m_depthFrac * (nTaps - 1))), 0, nTaps - 1);
    snap.depthLabel = (dIdx < tLabels.size()) ? tLabels[dIdx] : QStringLiteral("D%1").arg(dIdx);
    snap.tokenText = (tIdx < tr->tokenTexts.size()) ? tr->tokenTexts[tIdx] : QStringLiteral("#%1").arg(tIdx);

    const std::size_t oobIdx = static_cast<std::size_t>(tIdx) * static_cast<std::size_t>(nTaps) +
                               static_cast<std::size_t>(dIdx);
    snap.outOfBrane = (oobIdx < oobBuf.size() && oobBuf[oobIdx] >= 0.f)
                          ? clampf(oobBuf[oobIdx], 0.f, 1.f)
                          : meanOob;

    const int C = snap.atlas->conceptCount();
    const QString cStr = (C >= 1000 && (C % 1000) == 0) ? QStringLiteral("%1K").arg(C / 1000)
                                                        : QString::number(C);
    snap.braneTag = useDistinct
                        ? QStringLiteral("Autobrane · %1 · %2D · %3L").arg(cStr).arg(kDim).arg(nTaps)
                        : QStringLiteral("Xenobrane · %1 · %2D · %3L").arg(cStr).arg(kDim).arg(nTaps);

    std::vector<float> z;
    sampleVecZ(zBuf, tr->numTokens, nTaps, kDim, m_tokenFrac, m_depthFrac, z);
    std::vector<float> coarse, sims;
    snap.atlas->evalZToCoarse(z.data(), kDim, float(m_fmriSharpness), coarse, &sims, nullptr,
                              &snap.topIds, &snap.topConcept, &snap.peakCosine);
    snap.topSims.reserve(snap.topIds.size());
    for (int id : snap.topIds) {
        snap.topSims.push_back((id >= 0 && id < int(sims.size())) ? sims[size_t(id)] : 0.f);
    }
    BraneAtlas::upsampleBicubic(coarse, kCoarseLon, kCoarseLat, snap.terrain, kNLon, kNLat, false);
    snap.valid = true;
    return snap;
}

void XenobraneStudioItem::resetMembraneSmoothing() {
    m_smoothValid = false;
    m_membraneMorphing = false;
    m_targetGhosts.clear();
}

void XenobraneStudioItem::snapMembraneToTarget() {
    if (m_targetCoarseAct.size() == kCoarseGrid) {
        m_coarseAct = m_targetCoarseAct;
    }
    if (m_targetRenderCoarseAct.size() == kCoarseGrid) {
        m_renderCoarseAct = m_targetRenderCoarseAct;
        BraneAtlas::upsampleBicubic(m_renderCoarseAct, kCoarseLon, kCoarseLat,
                                    m_curZAct, kNLon, kNLat, m_curTerrainDiverging);
    }
    m_activeGhosts = m_targetGhosts;
    m_smoothDiverging = m_curTerrainDiverging;
    m_smoothValid = (m_coarseAct.size() == kCoarseGrid && m_renderCoarseAct.size() == kCoarseGrid);
    m_membraneMorphing = false;
    m_fbDirty = true;
}

bool XenobraneStudioItem::stepMembraneSmoothing(double dt) {
    if (!m_membraneMorphing || !m_smoothValid) return false;
    if (m_targetCoarseAct.size() != kCoarseGrid || m_targetRenderCoarseAct.size() != kCoarseGrid) {
        m_membraneMorphing = false;
        return false;
    }
    if (m_coarseAct.size() != kCoarseGrid || m_renderCoarseAct.size() != kCoarseGrid ||
        m_temporalSmoothing <= 0.001 || m_smoothDiverging != m_curTerrainDiverging) {
        snapMembraneToTarget();
        return true;
    }

    const double s = std::clamp(m_temporalSmoothing, 0.0, 1.0);
    const double tau = 0.016 + 0.074 * s * s;
    const float alpha = float(1.0 - std::exp(-std::max(0.001, dt) / tau));

    float maxDiff = 0.f;
    for (int g = 0; g < kCoarseGrid; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const float dc = m_targetCoarseAct[gi] - m_coarseAct[gi];
        maxDiff = std::max(maxDiff, std::abs(dc));
        m_coarseAct[gi] += dc * alpha;

        const float dr = m_targetRenderCoarseAct[gi] - m_renderCoarseAct[gi];
        maxDiff = std::max(maxDiff, std::abs(dr));
        m_renderCoarseAct[gi] += dr * alpha;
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

    if (maxDiff < 8e-4f) {
        snapMembraneToTarget();
    } else {
        BraneAtlas::upsampleBicubic(m_renderCoarseAct, kCoarseLon, kCoarseLat,
                                    m_curZAct, kNLon, kNLat, m_curTerrainDiverging);
        m_fbDirty = true;
    }
    return true;
}

void XenobraneStudioItem::recomputeActiveFields(bool emitSignals, bool snapImmediate) {
    syncActiveAtlas();
    auto &atlas = activeAtlas();
    if (atlas.canopyDirty) atlas.rebuildCanopyField(float(m_fmriSharpness));
    if (atlas.fidelityDirty) atlas.rebuildFidelityField(float(m_fmriSharpness));

    m_traceSummaries.clear();
    std::vector<GhostLayer> prevGhosts = std::move(m_activeGhosts);
    m_activeGhosts.clear();
    m_targetGhosts.clear();
    const bool inAutobraneSpace = (m_braneSpace == QLatin1String("autobrane"));
    const int C = atlas.conceptCount();
    const int KAct = atlas.kDim;
    const int nL = numTaps();
    const double maxD = double(std::max(0, nL - 1));
    const double clampedD = std::clamp(m_depthT, 0.0, maxD);
    const int dRnd = std::clamp(int(std::round(clampedD)), 0, std::max(0, nL - 1));

    // Helper: pick top concept lon/lat for a vector z on any BraneAtlas
    auto peakLonLatOnAtlas = [](const BraneAtlas &at, const float *z, int zDim) -> QPointF {
        const int aC = at.conceptCount();
        if (aC == 0 || static_cast<int>(at.uXeno.size()) < aC * at.kDim) return QPointF(0, 0);
        const int stride = std::max(1, aC / 192);
        const int K = std::min(zDim, at.kDim);
        float bestS = -1e9f;
        int bestC = 0;
        for (int ci = 0; ci < aC; ci += stride) {
            const float *u = at.uXeno.data() + static_cast<std::size_t>(ci) * at.kDim;
            float dot = 0.f;
            for (int k = 0; k < K; ++k) dot += u[k] * z[k];
            if (dot > bestS) {
                bestS = dot;
                bestC = ci;
            }
        }
        return QPointF(at.concepts[static_cast<std::size_t>(bestC)].lon,
                       at.concepts[static_cast<std::size_t>(bestC)].lat);
    };

    // 1. Evaluate every trace's Xenobrane AND distinct Autobrane stats at (tokenFrac, depthFrac)
    const int xenoK = m_xenoAtlas ? m_xenoAtlas->kDim : KAct;
    std::vector<float> consensusZ(static_cast<std::size_t>(xenoK), 0.f);
    int nVisXeno = 0;
    const ModelTrace *focusTr = nullptr;
    const ModelTrace *traceA = nullptr;
    const ModelTrace *traceB = nullptr;
    std::vector<float> tmpZ;
    std::vector<float> tmpCoarse;

    for (auto &tr : m_traces) {
        const bool vis = m_visibleModels.contains(tr.modelId);
        if (tr.numTokens > 0) {
            const int tIdx = std::clamp(int(std::round(m_tokenFrac * (tr.numTokens - 1))), 0, tr.numTokens - 1);
            tr.activeTokenText = (tIdx < tr.tokenTexts.size()) ? tr.tokenTexts[tIdx] : QStringLiteral("#%1").arg(tIdx);

            // Evaluate Xenobrane trace if present
            if (tr.hasXenobrane && tr.numTaps > 0 && tr.kDim > 0 && m_xenoAtlas) {
                sampleVecZ(tr.zEma, tr.numTokens, tr.numTaps, tr.kDim, m_tokenFrac, m_depthFrac, tmpZ, m_temporalSmoothing);
                m_xenoAtlas->evalZToCoarse(tmpZ.data(), tr.kDim, float(m_fmriSharpness), tr.activeCoarse,
                                           nullptr, nullptr, nullptr, &tr.topConceptName, &tr.peakResonance);
                const int dIdx = std::clamp(int(std::round(m_depthFrac * (tr.numTaps - 1))), 0, tr.numTaps - 1);
                tr.activeDepthLabel = (dIdx < tr.tapLabels.size()) ? tr.tapLabels[dIdx] : QStringLiteral("D%1").arg(dIdx);

                tr.activeOutOfBrane = tr.meanOutOfBrane;
                const std::size_t oobIdx = static_cast<std::size_t>(tIdx) * static_cast<std::size_t>(tr.numTaps) +
                                           static_cast<std::size_t>(dIdx);
                if (oobIdx < tr.outOfBrane.size() && tr.outOfBrane[oobIdx] >= 0.f) {
                    tr.activeOutOfBrane = clampf(tr.outOfBrane[oobIdx], 0.f, 1.f);
                }

                if (!inAutobraneSpace) {
                    tr.ribbonLonLat.clear();
                    for (int t = 0; t <= tIdx; ++t) {
                        const std::size_t off = (static_cast<std::size_t>(t) * tr.numTaps + dIdx) * tr.kDim;
                        if (off + tr.kDim > tr.zEma.size()) break;
                        tr.ribbonLonLat.push_back(peakLonLatOnAtlas(*m_xenoAtlas, tr.zEma.data() + off, tr.kDim));
                    }
                    tr.pillarLonLat.clear();
                    for (int d = 0; d < tr.numTaps; ++d) {
                        const std::size_t off = (static_cast<std::size_t>(tIdx) * tr.numTaps + d) * tr.kDim;
                        if (off + tr.kDim > tr.zEma.size()) break;
                        tr.pillarLonLat.push_back(peakLonLatOnAtlas(*m_xenoAtlas, tr.zEma.data() + off, tr.kDim));
                    }
                }

                if (vis) {
                    const int K = std::min(tr.kDim, xenoK);
                    for (int k = 0; k < K; ++k) consensusZ[static_cast<std::size_t>(k)] += tmpZ[static_cast<std::size_t>(k)];
                    ++nVisXeno;
                }
                if (tr.modelId == m_modelA) traceA = &tr;
                if (tr.modelId == m_modelB) traceB = &tr;
                if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) focusTr = &tr;
            }

            // Evaluate distinct per-model Autobrane stats if present
            if (tr.hasAutobrane && tr.autobraneAtlas && tr.autobraneNumTaps > 0 && tr.autobraneKDim > 0 &&
                !tr.autobraneZEma.empty()) {
                sampleVecZ(tr.autobraneZEma, tr.numTokens, tr.autobraneNumTaps, tr.autobraneKDim,
                           m_tokenFrac, m_depthFrac, tmpZ, m_temporalSmoothing);
                tr.autobraneAtlas->evalZToCoarse(tmpZ.data(), tr.autobraneKDim, float(m_fmriSharpness),
                                                 tmpCoarse, nullptr, nullptr, nullptr,
                                                 &tr.autobraneTopConcept, &tr.autobranePeak);
                const int adIdx = std::clamp(int(std::round(m_depthFrac * (tr.autobraneNumTaps - 1))),
                                             0, tr.autobraneNumTaps - 1);
                tr.autobraneActiveDepthLabel = (adIdx < tr.autobraneTapLabels.size())
                                                   ? tr.autobraneTapLabels[adIdx]
                                                   : QStringLiteral("D%1").arg(adIdx);
                tr.autobraneActiveOob = tr.autobraneMeanOob;
                const std::size_t aoobIdx =
                    static_cast<std::size_t>(tIdx) * static_cast<std::size_t>(tr.autobraneNumTaps) +
                    static_cast<std::size_t>(adIdx);
                if (aoobIdx < tr.autobraneOutOfBrane.size() && tr.autobraneOutOfBrane[aoobIdx] >= 0.f) {
                    tr.autobraneActiveOob = clampf(tr.autobraneOutOfBrane[aoobIdx], 0.f, 1.f);
                }
            }
        }

        QVariantMap sum;
        sum.insert(QStringLiteral("model_id"), tr.modelId);
        sum.insert(QStringLiteral("display_name"), tr.displayName);
        sum.insert(QStringLiteral("color"), tr.color.name());
        sum.insert(QStringLiteral("visible"), vis);
        sum.insert(QStringLiteral("has_xenobrane"), tr.hasXenobrane);
        sum.insert(QStringLiteral("has_autobrane"), tr.hasAutobrane);
        sum.insert(QStringLiteral("state"), tr.state);
        sum.insert(QStringLiteral("depth_label"),
                   (inAutobraneSpace && tr.hasAutobrane) ? tr.autobraneActiveDepthLabel : tr.activeDepthLabel);
        sum.insert(QStringLiteral("token_text"), tr.activeTokenText);
        sum.insert(QStringLiteral("top_concept"),
                   (inAutobraneSpace && tr.hasAutobrane) ? tr.autobraneTopConcept : tr.topConceptName);
        sum.insert(QStringLiteral("peak"),
                   double((inAutobraneSpace && tr.hasAutobrane) ? tr.autobranePeak : tr.peakResonance));
        sum.insert(QStringLiteral("out_of_brane"),
                   double((inAutobraneSpace && tr.hasAutobrane) ? tr.autobraneActiveOob : tr.activeOutOfBrane));
        sum.insert(QStringLiteral("mean_out_of_brane"),
                   double((inAutobraneSpace && tr.hasAutobrane) ? tr.autobraneMeanOob : tr.meanOutOfBrane));
        m_traceSummaries.append(sum);
    }

    if (!traceA) {
        for (const auto &tr : m_traces) {
            if (tr.hasXenobrane) { traceA = &tr; break; }
        }
    }
    if (!traceB) {
        for (const auto &tr : m_traces) {
            if (tr.hasXenobrane && &tr != traceA) { traceB = &tr; break; }
        }
    }

    // 2. Compute active field (either Distinct Autobrane mode OR Shared Xenobrane mode)
    m_curTerrainDiverging = false;
    QString scopeTag;

    if (inAutobraneSpace) {
        ModelTrace *abTr = nullptr;
        if (!m_focusModel.isEmpty()) {
            for (auto &tr : m_traces) {
                if (tr.modelId == m_focusModel) { abTr = &tr; break; }
            }
        }
        if (!abTr) {
            for (auto &tr : m_traces) {
                if (m_visibleModels.contains(tr.modelId) && tr.hasAutobrane) { abTr = &tr; break; }
            }
        }
        if (!abTr && !m_traces.empty()) abTr = &m_traces[0];

        const bool useDistinct = abTr && abTr->hasAutobrane && abTr->autobraneAtlas &&
                                 !abTr->autobraneZEma.empty() && abTr->numTokens > 0 &&
                                 abTr->autobraneNumTaps > 0;
        const bool useFallback = !useDistinct && abTr && abTr->hasXenobrane && !abTr->zEma.empty() &&
                                 abTr->numTokens > 0 && abTr->numTaps > 0;

        if (useDistinct || useFallback) {
            const int abT = useDistinct ? abTr->autobraneNumTaps : abTr->numTaps;
            const int abK = useDistinct ? abTr->autobraneKDim : abTr->kDim;
            const auto &zBuf = useDistinct ? abTr->autobraneZEma : abTr->zEma;
            const auto &lbls = useDistinct ? abTr->autobraneTapLabels : abTr->tapLabels;

            std::vector<float> activeZ;
            sampleVecZ(zBuf, abTr->numTokens, abT, abK, m_tokenFrac, m_depthFrac, activeZ, m_temporalSmoothing);
            evalZToCoarse(activeZ.data(), abK, m_targetCoarseAct, true);
            m_targetRenderCoarseAct = m_targetCoarseAct;

            const int tIdx = std::clamp(int(std::round(m_tokenFrac * (abTr->numTokens - 1))), 0, abTr->numTokens - 1);
            const int dIdx = std::clamp(int(std::round(m_depthFrac * (abT - 1))), 0, abT - 1);
            abTr->ribbonLonLat.clear();
            for (int t = 0; t <= tIdx; ++t) {
                const std::size_t off = (static_cast<std::size_t>(t) * abT + dIdx) * abK;
                if (off + abK > zBuf.size()) break;
                abTr->ribbonLonLat.push_back(peakLonLatOnAtlas(atlas, zBuf.data() + off, abK));
            }
            abTr->pillarLonLat.clear();
            for (int d = 0; d < abT; ++d) {
                const std::size_t off = (static_cast<std::size_t>(tIdx) * abT + d) * abK;
                if (off + abK > zBuf.size()) break;
                abTr->pillarLonLat.push_back(peakLonLatOnAtlas(atlas, zBuf.data() + off, abK));
            }

            m_liveOutOfBrane = double(useDistinct ? abTr->autobraneActiveOob : abTr->activeOutOfBrane);
            scopeTag = useDistinct
                           ? QStringLiteral("Autobrane · %1").arg(abTr->displayName)
                           : QStringLiteral("Xenobrane · %1").arg(abTr->displayName);
            m_activeBraneKind = useDistinct
                                    ? QStringLiteral("Autobrane · %1 (%2D · %3L)")
                                          .arg(abTr->displayName)
                                          .arg(abK)
                                          .arg(abT)
                                    : QStringLiteral("Xenobrane · %1 (no standalone pack)")
                                          .arg(abTr->displayName);

            // Build cortical stack ghost layers across THIS model's distinct Autobrane tap stack
            if (abT > 1) {
                const float rawGap = float(m_stackGap);
                const float effGap = (m_fullStack && abT > 8) ? (rawGap * (8.f / float(abT))) : rawGap;
                auto buildAbGhost = [&](int li, float yOff, float fade) {
                    std::vector<float> layerZ;
                    const double lf = double(li) / double(std::max(1, abT - 1));
                    sampleVecZ(zBuf, abTr->numTokens, abT, abK, m_tokenFrac, lf, layerZ, m_temporalSmoothing);
                    GhostLayer gl;
                    gl.layerIdx = li;
                    gl.yOff = yOff;
                    gl.hScale = kGhostHScale;
                    const bool isUp = (yOff > 0.f);
                    gl.r = isUp ? 56 : 250;
                    gl.g = isUp ? 189 : 122;
                    gl.b = isUp ? 248 : 107;
                    gl.alpha = int(fade * 255.f);
                    gl.label = (li < lbls.size()) ? lbls[li] : QStringLiteral("D%1").arg(li);
                    evalZToCoarse(layerZ.data(), abK, gl.coarse, false);
                    m_targetGhosts.push_back(std::move(gl));
                };
                if (m_fullStack) {
                    for (int li = 0; li < abT; ++li) {
                        const float diff = float(li) - float(clampedD);
                        if (std::abs(diff) < 0.25f) continue;
                        const float fade = std::max(0.28f, 0.72f - std::abs(diff) * 0.06f);
                        buildAbGhost(li, diff * effGap, fade);
                    }
                } else if (m_showAdjGhosts) {
                    if (clampedD > 0.05) {
                        const int lDn = std::clamp(int(std::round(std::max(0.0, clampedD - 1.0))), 0, abT - 1);
                        buildAbGhost(lDn, -rawGap, float(std::min(1.0, clampedD)) * 0.62f);
                    }
                    if (clampedD < maxD - 0.05) {
                        const int lUp = std::clamp(int(std::round(std::min(maxD, clampedD + 1.0))), 0, abT - 1);
                        buildAbGhost(lUp, +rawGap, float(std::min(1.0, maxD - clampedD)) * 0.66f);
                    }
                }
            }
        } else {
            m_top10.clear();
            m_targetCoarseAct = atlas.coarseCan;
            for (float &v : m_targetCoarseAct) v *= 0.55f;
            m_targetRenderCoarseAct = m_targetCoarseAct;
            m_liveOutOfBrane = -1.0;
            scopeTag = abTr ? QStringLiteral("Autobrane · %1").arg(abTr->displayName)
                            : QStringLiteral("Autobrane");
            m_activeBraneKind = scopeTag;
        }
    } else {
        // Shared Xenobrane Consensus Mode
        if (focusTr) {
            m_liveOutOfBrane = double(focusTr->activeOutOfBrane);
        } else {
            double sumO = 0.0;
            int cntO = 0;
            for (const auto &tr : m_traces) {
                if (!tr.hasXenobrane || !m_visibleModels.contains(tr.modelId)) continue;
                if (tr.activeOutOfBrane >= 0.f) {
                    sumO += double(tr.activeOutOfBrane);
                    ++cntO;
                }
            }
            m_liveOutOfBrane = (cntO > 0) ? (sumO / double(cntO)) : -1.0;
        }

        std::vector<float> activeZ(static_cast<std::size_t>(KAct), 0.f);
        if (focusTr) {
            sampleTraceZ(*focusTr, m_tokenFrac, m_depthFrac, activeZ);
        } else if (nVisXeno > 0) {
            float sq = 0.f;
            for (int k = 0; k < KAct; ++k) sq += consensusZ[k] * consensusZ[k];
            const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
            for (int k = 0; k < KAct; ++k) activeZ[k] = consensusZ[k] * inv;
        }

        if (!m_pins.empty() && !activeZ.empty()) {
            for (const auto &pin : m_pins) {
                if (std::abs(pin.deltaBeta) < 0.03 || static_cast<int>(pin.zVec.size()) < KAct) continue;
                const float s = clampf(float(pin.deltaBeta), -2.0f, 2.0f);
                if (s > 0.f) {
                    const float w = 0.26f * s;
                    for (int k = 0; k < KAct; ++k) activeZ[k] += w * pin.zVec[k];
                } else {
                    float dot = 0.f;
                    for (int k = 0; k < KAct; ++k) dot += activeZ[k] * pin.zVec[k];
                    const float proj = std::max(0.f, dot) * clampf(-s, 0.f, 1.85f) + 0.14f * (-s);
                    for (int k = 0; k < KAct; ++k) activeZ[k] -= proj * pin.zVec[k];
                }
            }
            float sq = 0.f;
            for (int k = 0; k < KAct; ++k) sq += activeZ[k] * activeZ[k];
            const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
            for (int k = 0; k < KAct; ++k) activeZ[k] *= inv;
        }

        if (m_compareMode == QLatin1String("diff") && traceA && traceB &&
            traceA->activeCoarse.size() == kCoarseGrid && traceB->activeCoarse.size() == kCoarseGrid) {
            evalZToCoarse(activeZ.data(), KAct, m_targetCoarseAct, true);
            m_targetRenderCoarseAct.assign(kCoarseGrid, 0.f);
            for (int g = 0; g < kCoarseGrid; ++g) {
                m_targetRenderCoarseAct[g] = clampf((traceA->activeCoarse[g] - traceB->activeCoarse[g]) * 1.45f, -1.f, 1.f);
            }
            m_curTerrainDiverging = true;
            m_divPosCol = traceA->color;
            m_divNegCol = traceB->color;
        } else if (m_compareMode == QLatin1String("consensus_delta") && traceA &&
                   traceA->activeCoarse.size() == kCoarseGrid) {
            evalZToCoarse(activeZ.data(), KAct, m_targetCoarseAct, true);
            m_targetRenderCoarseAct.assign(kCoarseGrid, 0.f);
            for (int g = 0; g < kCoarseGrid; ++g) {
                m_targetRenderCoarseAct[g] = clampf((traceA->activeCoarse[g] - m_targetCoarseAct[g]) * 1.55f, -1.f, 1.f);
            }
            m_curTerrainDiverging = true;
            m_divPosCol = traceA->color;
            m_divNegCol = QColor(QStringLiteral("#F59E0B"));
        } else if (nVisXeno > 0 || focusTr) {
            evalZToCoarse(activeZ.data(), KAct, m_targetCoarseAct, true);
            m_targetRenderCoarseAct = m_targetCoarseAct;
        } else {
            m_top10.clear();
            m_targetCoarseAct = atlas.coarseCan;
            for (float &v : m_targetCoarseAct) v *= 0.55f;
            m_targetRenderCoarseAct = m_targetCoarseAct;
        }

        if (nL > 1 && (nVisXeno > 0 || focusTr)) {
            const float rawGap = float(m_stackGap);
            const float effGap = (m_fullStack && nL > 8) ? (rawGap * (8.f / float(nL))) : rawGap;
            const QStringList labels = tapLabels();

            auto buildLayerGhost = [&](int li, float yOff, float fade) {
                std::vector<float> layerZ(static_cast<std::size_t>(KAct), 0.f);
                const double lf = double(li) / double(std::max(1, nL - 1));
                int cnt = 0;
                for (const auto &tr : m_traces) {
                    if (!tr.hasXenobrane) continue;
                    if (focusTr && &tr != focusTr) continue;
                    if (!focusTr && !m_visibleModels.contains(tr.modelId)) continue;
                    sampleTraceZ(tr, m_tokenFrac, lf, tmpZ);
                    const int K = std::min(tr.kDim, KAct);
                    for (int k = 0; k < K; ++k) layerZ[k] += tmpZ[k];
                    ++cnt;
                }
                if (cnt > 0) {
                    float sq = 0.f;
                    for (int k = 0; k < KAct; ++k) sq += layerZ[k] * layerZ[k];
                    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
                    for (int k = 0; k < KAct; ++k) layerZ[k] *= inv;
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
                evalZToCoarse(layerZ.data(), KAct, gl.coarse, false);
                m_targetGhosts.push_back(std::move(gl));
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

        scopeTag = focusTr ? QStringLiteral("Xenobrane · %1").arg(focusTr->displayName)
                           : QStringLiteral("Xenobrane Consensus (%1M)").arg(nVisXeno);
        m_activeBraneKind = focusTr ? QStringLiteral("Xenobrane · %1").arg(focusTr->displayName)
                                    : QStringLiteral("Xenobrane · Consensus (%1M)").arg(nVisXeno);
    }

    const bool shouldSnap = snapImmediate || !m_smoothValid || m_temporalSmoothing <= 0.001 ||
                            m_draggingPinIdx >= 0 || m_smoothDiverging != m_curTerrainDiverging ||
                            m_coarseAct.size() != kCoarseGrid ||
                            m_renderCoarseAct.size() != kCoarseGrid ||
                            m_targetCoarseAct.size() != kCoarseGrid ||
                            m_targetRenderCoarseAct.size() != kCoarseGrid;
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

    // 5. Populate Top-10 Live Neuralese Mind Reader
    m_topConcepts.clear();
    if (!m_top10.empty() && static_cast<int>(m_rawSims.size()) == C &&
        m_top10[0] >= 0 && m_top10[0] < C) {
        const float denom = std::max(0.25f, m_rawSims[static_cast<std::size_t>(m_top10[0])]);
        for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
            const int id = m_top10[static_cast<std::size_t>(rank)];
            if (id < 0 || id >= C) continue;
            const float v = m_rawSims[static_cast<std::size_t>(id)];
            const auto &c = atlas.concepts[static_cast<std::size_t>(id)];
            QString barCol = (rank < 3 ? QStringLiteral("#F59E0B")
                                       : (rank < 6 ? QStringLiteral("#38BDF8") : QStringLiteral("#A855F7")));
            if (c.domainId >= 0 && std::size_t(c.domainId) < atlas.domains.size()) {
                barCol = atlas.domains[static_cast<std::size_t>(c.domainId)].color.name();
            }
            QVariantMap m;
            m.insert(QStringLiteral("id"), id);
            m.insert(QStringLiteral("rank"), rank + 1);
            m.insert(QStringLiteral("name"), c.name);
            m.insert(QStringLiteral("domain"),
                     (c.domainId >= 0 && std::size_t(c.domainId) < atlas.domains.size())
                         ? shortDomainLabel(atlas.domains[static_cast<std::size_t>(c.domainId)].name)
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
    const auto *tokRef = tokenReferenceTrace();
    const int nTok = tokRef ? tokRef->numTokens : 0;
    const int tCur = nTok > 0 ? std::clamp(int(std::round(m_playT)), 0, nTok - 1) : 0;
    const QString tokTxt = (tokRef && tCur < tokRef->tokenTexts.size())
                               ? tokRef->tokenTexts[tCur]
                               : QStringLiteral("idle");

    m_stepLabel = QStringLiteral("Tok %1/%2 \"%3\" · %4 · %5")
                      .arg(tCur + 1)
                      .arg(std::max(1, nTok))
                      .arg(tokTxt, dLbl, scopeTag);

    const QString oobTag = (m_liveOutOfBrane >= 0.0)
                               ? QStringLiteral(" · OOB %1%").arg(m_liveOutOfBrane * 100.0, 0, 'f', 1)
                               : QString();
    if (!m_top10.empty() && m_top10[0] >= 0 && m_top10[0] < C &&
        static_cast<int>(m_rawSims.size()) == C) {
        const int bestId = m_top10[0];
        m_hudTitle = QStringLiteral("[%1 · %2 #%3] \"%4\" → Peak: %5 (cos=%6)%7")
                         .arg(dLbl, scopeTag)
                         .arg(tCur + 1)
                         .arg(tokTxt, atlas.concepts[static_cast<std::size_t>(bestId)].name)
                         .arg(m_rawSims[static_cast<std::size_t>(bestId)], 0, 'f', 2)
                         .arg(oobTag);
    } else {
        m_hudTitle = QStringLiteral("%1 · %2 · Hover brane to inspect %3 concepts")
                         .arg(scopeTag, dLbl)
                         .arg(C);
    }

    rebuildModelOutputs();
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

void XenobraneStudioItem::setBraneSpace(const QString &space) {
    const QString norm = (space == QLatin1String("autobrane")) ? QStringLiteral("autobrane")
                                                               : QStringLiteral("xenobrane");
    if (m_braneSpace == norm) return;
    m_braneSpace = norm;
    if (m_braneSpace == QLatin1String("autobrane")) {
        setProbing(false);
        if (m_focusModel.isEmpty()) {
            if (const auto *ab = activeAutobraneTrace()) m_focusModel = ab->modelId;
        }
        if (displayMode() == QLatin1String("models")) {
            setDisplayMode(QStringLiteral("map"));
        }
    }
    m_pinnedConceptId = -1;
    m_sidebarHoverId = -1;
    syncActiveAtlas();
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    refreshSearchResults();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit bundleChanged();
    emit viewChanged();
    update();
}

void XenobraneStudioItem::openModelAutobrane(const QString &modelId) {
    if (modelId.isEmpty()) return;
    m_focusModel = modelId;
    if (!m_visibleModels.contains(modelId)) m_visibleModels.append(modelId);
    m_braneSpace = QStringLiteral("autobrane");
    setProbing(false);
    if (displayMode() == QLatin1String("models")) {
        setDisplayMode(QStringLiteral("map"));
    }
    m_pinnedConceptId = -1;
    m_sidebarHoverId = -1;
    syncActiveAtlas();
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    refreshSearchResults();
    rebuildTokenList();
    recomputeActiveFields(true);
    emit bundleChanged();
    emit viewChanged();
    update();
}

void XenobraneStudioItem::openXenobraneView() {
    setBraneSpace(QStringLiteral("xenobrane"));
}

void XenobraneStudioItem::setFocusModel(const QString &id) {
    if (m_focusModel == id) return;
    m_focusModel = id;
    if (m_braneSpace == QLatin1String("autobrane")) {
        m_pinnedConceptId = -1;
        m_sidebarHoverId = -1;
        syncActiveAtlas();
        refreshSearchResults();
        emit bundleChanged();
    }
    m_depthT = m_depthFrac * double(std::max(1, numTaps() - 1));
    m_playT = m_tokenFrac * double(std::max(0, tokenCount() - 1));
    rebuildTokenList();
    recomputeActiveFields(true);
    emit viewChanged();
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
    resetMembraneSmoothing();
    recomputeActiveFields(true, true);
    update();
}

void XenobraneStudioItem::setStackGap(double v) {
    v = std::clamp(v, 0.08, 0.72);
    if (std::abs(m_stackGap - v) < 1e-4) return;
    m_stackGap = v;
    recomputeActiveFields(false, true);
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

void XenobraneStudioItem::setTemporalSmoothing(double v) {
    v = std::clamp(v, 0.0, 1.0);
    if (std::abs(m_temporalSmoothing - v) < 1e-4) return;
    m_temporalSmoothing = v;
    if (m_temporalSmoothing <= 0.001 && m_membraneMorphing) {
        snapMembraneToTarget();
        update();
    }
    emit viewChanged();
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
    if (m_xenoAtlas) {
        m_xenoAtlas->canopyDirty = true;
        m_xenoAtlas->fidelityDirty = true;
    }
    if (m_activeAtlas && m_activeAtlas != m_xenoAtlas) {
        m_activeAtlas->canopyDirty = true;
        m_activeAtlas->fidelityDirty = true;
        m_activeAtlas->matingDirty = true;
    }
    recomputeActiveFields(false, true);
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowFidelityOverlay(bool v) {
    if (m_showFidelityOverlay == v) return;
    m_showFidelityOverlay = v;
    if (m_showFidelityOverlay) m_showMatingOverlay = false;
    if (m_showFidelityOverlay && m_activeAtlas && m_activeAtlas->fidelityDirty) {
        m_activeAtlas->rebuildFidelityField(float(m_fmriSharpness));
    }
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowMatingOverlay(bool v) {
    if (m_showMatingOverlay == v) return;
    m_showMatingOverlay = v;
    if (m_showMatingOverlay) m_showFidelityOverlay = false;
    if (m_showMatingOverlay && m_activeAtlas && m_activeAtlas->matingDirty) {
        m_activeAtlas->rebuildMatingField(float(m_fmriSharpness));
    }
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
    const auto &atlas = activeAtlas();
    const QString q = m_searchQuery.trimmed().toLower();
    int added = 0;
    for (const auto &c : atlas.concepts) {
        if (!q.isEmpty() && !c.name.toLower().contains(q) && !c.fullName.toLower().contains(q))
            continue;
        QVariantMap m;
        m.insert(QStringLiteral("id"), c.id);
        m.insert(QStringLiteral("name"), c.name);
        m.insert(QStringLiteral("fullName"), c.fullName);
        m.insert(QStringLiteral("domain"),
                 (c.domainId >= 0 && c.domainId < static_cast<int>(atlas.domains.size()))
                     ? shortDomainLabel(atlas.domains[static_cast<std::size_t>(c.domainId)].name)
                     : QString());
        m.insert(QStringLiteral("color"),
                 (c.domainId >= 0 && c.domainId < static_cast<int>(atlas.domains.size()))
                     ? atlas.domains[static_cast<std::size_t>(c.domainId)].color.name()
                     : QStringLiteral("#F59E0B"));
        const float cosV = (c.id < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(c.id)] : 0.f;
        m.insert(QStringLiteral("cos"), double(cosV));
        m_searchResults.append(m);
        if (++added >= 24) break;
    }
}

void XenobraneStudioItem::extractConceptQuery(const QString &queryText) {
    const auto &atlas = activeAtlas();
    const QString q = queryText.trimmed();
    if (q.isEmpty() || atlas.concepts.empty()) return;
    m_searchQuery = q;
    refreshSearchResults();
    m_extractedMatches.clear();

    // Rank best matching concept(s) in the active concept atlas
    const QString ql = q.toLower();
    int bestId = -1;
    for (const auto &c : atlas.concepts) {
        if (c.name.toLower() == ql) {
            bestId = c.id;
            break;
        }
    }
    if (bestId < 0) {
        for (const auto &c : atlas.concepts) {
            if (c.name.toLower().contains(ql) || c.fullName.toLower().contains(ql)) {
                bestId = c.id;
                break;
            }
        }
    }
    if (bestId < 0) {
        bestId = int(qHash(ql) % std::uint32_t(atlas.concepts.size()));
    }

    // Compute cosine neighborhood in K-space around bestId
    const int C = atlas.conceptCount();
    const int K = atlas.kDim;
    const float *uRef = atlas.uXeno.data() + static_cast<std::size_t>(bestId) * K;
    std::vector<std::pair<int, float>> ranked;
    ranked.reserve(static_cast<std::size_t>(C));
    for (int i = 0; i < C; ++i) {
        const float *u = atlas.uXeno.data() + static_cast<std::size_t>(i) * K;
        float dot = 0.f;
        for (int k = 0; k < K; ++k) dot += uRef[k] * u[k];
        ranked.emplace_back(i, dot);
    }
    const int nShow = std::min(6, C);
    std::partial_sort(ranked.begin(), ranked.begin() + nShow, ranked.end(),
                      [](const auto &a, const auto &b) { return a.second > b.second; });
    for (int i = 0; i < nShow; ++i) {
        const int cid = ranked[static_cast<std::size_t>(i)].first;
        const auto &c = atlas.concepts[static_cast<std::size_t>(cid)];
        QVariantMap em;
        em.insert(QStringLiteral("id"), cid);
        em.insert(QStringLiteral("name"), c.name);
        em.insert(QStringLiteral("cos"), double(ranked[static_cast<std::size_t>(i)].second));
        em.insert(QStringLiteral("isExtracted"), i == 0);
        em.insert(QStringLiteral("color"),
                  (c.domainId >= 0 && std::size_t(c.domainId) < atlas.domains.size())
                      ? atlas.domains[static_cast<std::size_t>(c.domainId)].color.name()
                      : QStringLiteral("#34D399"));
        m_extractedMatches.append(em);
    }

    addPinForConcept(bestId, 1.0);
    setPinnedConceptId(bestId);
    m_sculptStatus = tr("Extracted \"%1\" → %2D concept \"%3\"")
                         .arg(q.left(24))
                         .arg(K)
                         .arg(atlas.concepts[static_cast<std::size_t>(bestId)].name);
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
    const auto &atlas = activeAtlas();
    if (conceptId < 0 || conceptId >= atlas.conceptCount()) return;
    for (auto &p : m_pins) {
        if (p.conceptId == conceptId) {
            p.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
            recomputeActiveFields(false);
            emit pinsChanged();
            update();
            return;
        }
    }
    const auto &c = atlas.concepts[static_cast<std::size_t>(conceptId)];
    SharedPin sp;
    sp.id = QStringLiteral("xpin_%1").arg(m_nextPinId++);
    sp.conceptId = c.id;
    sp.label = c.name;
    sp.lon = c.lon;
    sp.lat = c.lat;
    sp.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
    sp.locked = true;
    const int K = atlas.kDim;
    if (static_cast<int>(atlas.uXeno.size()) >= (conceptId + 1) * K) {
        sp.zVec.assign(atlas.uXeno.begin() + static_cast<std::ptrdiff_t>(conceptId * K),
                       atlas.uXeno.begin() + static_cast<std::ptrdiff_t>((conceptId + 1) * K));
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

void XenobraneStudioItem::setBgColor(const QColor &c) {
    if (!c.isValid() || m_bgColor == c) return;
    m_bgColor = c;
    m_backdrop.clear();
    m_fbDirty = true;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::rasterizeTerrain(int W, int H, float wEase) {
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
        const float lift = light ? 4.f : 4.f;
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
    const auto &atlas = activeAtlas();
    const bool useMatingShade = m_showMatingOverlay && atlas.hasMatingHonesty &&
                                static_cast<int>(atlas.curZMating.size()) == kNGrid;
    const bool useFidShade = !useMatingShade && m_showFidelityOverlay && atlas.hasLayoutFidelity &&
                             static_cast<int>(atlas.curZFid.size()) == kNGrid;
    const bool isAutobrane = (m_braneSpace == QLatin1String("autobrane"));
    const ModelTrace *autoTr = isAutobrane ? activeAutobraneTrace() : nullptr;
    const QString paletteKey = isAutobrane
                                   ? (autoTr ? autoTr->modelId : m_focusModel)
                                   : (!m_focusModel.isEmpty() ? m_focusModel : QStringLiteral("xenobrane"));
    const auto braneProf = BranePalette::profileFor(paletteKey, light);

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
            if (useMatingShade) {
                shadeMatingVertex(zb, atlas.curZMating[static_cast<std::size_t>(g)], nx1, nry, nrz, v.r, v.g, v.b);
            } else if (useFidShade) {
                shadeFidelityVertex(zb, atlas.curZFid[static_cast<std::size_t>(g)], nx1, nry, nrz, v.r, v.g, v.b);
            } else if (m_curTerrainDiverging) {
                shadeDivergingVertex(zb, nx1, nry, nrz, light, m_divPosCol, m_divNegCol, v.r, v.g, v.b);
            } else {
                BranePalette::shadeVertex3D(braneProf, zb, nx1, nry, nrz, light, v.r, v.g, v.b);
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
                plonRow[x] = w0 * a.lonN + w1 * b.lonN + w2 * c.lonN;
                platRow[x] = w0 * a.latN + w1 * b.latN + w2 * c.latN;
                pvalRow[x] = 1;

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
    const auto &atlas = activeAtlas();
    if (!m_hoverActive || m_dragging || m_rightDragging || W <= 0 || H <= 0 ||
        static_cast<int>(m_pickValid.size()) != W * H || atlas.concepts.empty()) {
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

    const int C = static_cast<int>(atlas.concepts.size());
    for (int i = 0; i < C; ++i) {
        const auto &c = atlas.concepts[static_cast<std::size_t>(i)];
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
        const auto &c = atlas.concepts[static_cast<std::size_t>(closestId)];
        const float cVal = (closestId < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(closestId)] : c.canopyH;
        best[0] = LocalSpikeHit{closestId, cVal, 1.f, std::abs(sampleGrid(m_curZAct, c.lon, c.lat))};
        nFound = 1;
    }

    m_hoverSpikes.assign(best, best + nFound);
    m_hoverSurfaceValid = !m_hoverSpikes.empty();
    setCursor(m_hoverSurfaceValid ? Qt::CrossCursor : Qt::ArrowCursor);

    if (m_hoverSurfaceValid) {
        const auto &top = m_hoverSpikes[0];
        const auto &c = atlas.concepts[static_cast<std::size_t>(top.conceptId)];
        if (probing() && m_braneSpace != QLatin1String("autobrane")) {
            m_hoverText = tr("Group SelfIE probe (%1, %2)  ·  near %3  ·  Click to sample across visible models")
                              .arg(m_hoverLon, 0, 'f', 2)
                              .arg(m_hoverLat, 0, 'f', 2)
                              .arg(c.name);
        } else {
            const float peakPct = clampf(std::max(m_hoverH, top.height), 0.f, 1.f) * 100.f;
            const QString fidTxt = (atlas.hasLayoutFidelity && c.layoutFidelity >= 0.f)
                                       ? QStringLiteral("  ·  15-NN fid %1%").arg(int(std::round(clampf(c.layoutFidelity, 0.f, 1.f) * 100.f)))
                                       : QString();
            m_hoverText = QStringLiteral("%1  ·  cos %2%3  ·  spike %4%%5  ·  Shift+Click: 3D pin  ·  Alt+Click: Group SelfIE")
                              .arg(c.fullName, top.cosVal >= 0.f ? QStringLiteral("+") : QString())
                              .arg(top.cosVal, 0, 'f', 3)
                              .arg(int(std::round(peakPct)))
                              .arg(fidTxt);
        }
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
        m_yaw -= d.x() * 0.007;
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
            // 2. Group SelfIE probe drop: active Group SelfIE mode OR Alt+Click anywhere on the 3D Xenobrane
            if (m_hoverSurfaceValid && m_braneSpace != QLatin1String("autobrane") &&
                (probing() || (event->modifiers() & Qt::AltModifier))) {
                if (!probing()) setProbing(true);
                captureProbe(-1, QPointF(m_hoverLon, m_hoverLat));
                return;
            }
            // 3. Click on hovered spike -> Shift+Click drops 3D sculpt pin; plain click pins ★ beacon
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
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor cardBg = light ? QColor(236, 235, 230, 244) : QColor(9, 9, 12, 244);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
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

        const QColor col = isPos ? (light ? QColor(QStringLiteral("#B4690E")) : QColor(QStringLiteral("#F59E0B")))
                                 : (isNeg ? (light ? QColor(QStringLiteral("#0369A1")) : QColor(QStringLiteral("#38BDF8")))
                                          : (light ? QColor(QStringLiteral("#52514A")) : QColor(QStringLiteral("#A1A1AA"))));

        const double baseR = isNeg ? 10.0 : 8.0;
        painter->setBrush(Qt::NoBrush);
        painter->setPen(QPen(col, isActive ? 2.0 : 1.4, isNeg ? Qt::DashLine : Qt::SolidLine));
        painter->drawEllipse(basePt, baseR, baseR * 0.62);

        const double beamW = 1.6 + 1.0 * std::min(2.0, std::abs(pin.deltaBeta));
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

        const QString strTxt = QStringLiteral("%1%2")
                                   .arg(pin.deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                                   .arg(pin.deltaBeta, 0, 'f', 1);
        const QString tag = QStringLiteral("%1 %2 %3%4")
                                .arg(isNeg ? QString::fromUtf8("⊘") : (isPos ? QString::fromUtf8("▲") : QStringLiteral("·")))
                                .arg(strTxt, pin.label.left(20))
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
        pin.visible = true;
    }
}

void XenobraneStudioItem::drawFocusInspectorCard(QPainter *painter, int W, int H,
                                                 const QPointF &anchorPt, int primaryId,
                                                 const std::vector<LocalSpikeHit> &cluster,
                                                 float localSpikeH, bool fromCanvas) {
    Q_UNUSED(fromCanvas);
    const auto &atlas = activeAtlas();
    if (primaryId < 0 || primaryId >= static_cast<int>(atlas.concepts.size())) return;
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const auto &c0 = atlas.concepts[static_cast<std::size_t>(primaryId)];
    QColor domCol(light ? QStringLiteral("#B4690E") : QStringLiteral("#F59E0B"));
    QString domName;
    if (c0.domainId >= 0 && std::size_t(c0.domainId) < atlas.domains.size()) {
        domCol = atlas.domains[static_cast<std::size_t>(c0.domainId)].color;
        domName = atlas.domains[static_cast<std::size_t>(c0.domainId)].name;
    }

    QFont titleFont(QStringLiteral("monospace"), 9, QFont::Bold);
    QFont subFont(QStringLiteral("monospace"), 8);
    QFontMetrics tfm(titleFont);
    QFontMetrics sfm(subFont);

    const float cos0 = !cluster.empty() ? cluster[0].cosVal
                                        : ((primaryId < static_cast<int>(m_rawSims.size())) ? m_rawSims[primaryId] : 0.f);
    const bool hasFid = atlas.hasLayoutFidelity && c0.layoutFidelity >= 0.f;
    const bool hasMating = atlas.hasMatingHonesty && c0.matingHonesty >= 0.f;
    const QString fidPart = hasFid
                                ? QStringLiteral(" · 15-NN fid %1%").arg(int(std::round(clampf(c0.layoutFidelity, 0.f, 1.f) * 100.f)))
                                : QString();
    if (m_showMatingOverlay && hasMating) {
        domCol = matingHonestyQColor(c0.matingHonesty);
    } else if (m_showFidelityOverlay && hasFid) {
        domCol = fidelityQColor(c0.layoutFidelity);
    }
    const QString title = c0.name.left(30);
    const QString meta = QStringLiteral("%1 · cos %2%3 · spike %4%%5")
                             .arg(shortDomainLabel(domName), cos0 >= 0.f ? QStringLiteral("+") : QString())
                             .arg(cos0, 0, 'f', 3)
                             .arg(int(std::round(clampf(localSpikeH, 0.f, 1.f) * 100.f)))
                             .arg(fidPart);
    const QString sheafLine =
        hasMating ? QStringLiteral("Sheaf %1% · Lift %2 · Glue %3 · OpX %4")
                        .arg(int(std::round(clampf(c0.matingHonesty, 0.f, 1.f) * 100.f)))
                        .arg(c0.antiEchoLift, 0, 'f', 2)
                        .arg(c0.sheafGluing, 0, 'f', 2)
                        .arg(c0.opXenoAlignment, 0, 'f', 2)
                  : QString();
    const int nSub = std::min(3, std::max(0, static_cast<int>(cluster.size()) - 1));
    const double cardW = std::clamp(std::max({double(tfm.horizontalAdvance(title)),
                                              double(sfm.horizontalAdvance(meta)),
                                              double(sfm.horizontalAdvance(sheafLine))}) + 24.0,
                                    210.0, 340.0);
    const double sheafExtra = hasMating ? 15.0 : 0.0;
    const double cardH = 44.0 + sheafExtra + (nSub > 0 ? (nSub * 14.0 + 8.0) : 0.0);

    double cx = anchorPt.x() + 18.0;
    if (cx + cardW > W - 12.0) cx = anchorPt.x() - cardW - 18.0;
    const double cy = std::clamp(anchorPt.y() - cardH * 0.5, 52.0, std::max(52.0, double(H) - cardH - 36.0));
    const QRectF card(std::clamp(cx, 12.0, std::max(12.0, double(W) - cardW - 12.0)), cy, cardW, cardH);

    // Matte carbon inspector card (high contrast in both Daylight and Obsidian, matching StudioTip)
    painter->setPen(QPen(light ? QColor(QStringLiteral("#141416")) : domCol, 1.0, Qt::DashLine));
    painter->drawLine(anchorPt, QPointF(card.left() < anchorPt.x() ? card.right() : card.left(),
                                        card.center().y()));

    painter->setBrush(QColor(20, 20, 22, 246));
    painter->setPen(QPen(QColor(QStringLiteral("#3C3C46")), 1.0));
    painter->drawRect(card);
    painter->fillRect(QRectF(card.left(), card.top(), cardW, 2.0), domCol);

    painter->setFont(titleFont);
    painter->setPen(QColor(QStringLiteral("#F2F1EC")));
    painter->drawText(QRectF(card.left() + 10.0, card.top() + 7.0, cardW - 20.0, 16.0),
                      Qt::AlignLeft | Qt::AlignVCenter, title);

    painter->setFont(subFont);
    painter->setPen(domCol.lighter(115));
    painter->drawText(QRectF(card.left() + 10.0, card.top() + 24.0, cardW - 20.0, 14.0),
                      Qt::AlignLeft | Qt::AlignVCenter, meta);
    if (hasMating) {
        painter->setPen(matingHonestyQColor(c0.matingHonesty).lighter(115));
        painter->drawText(QRectF(card.left() + 10.0, card.top() + 39.0, cardW - 20.0, 14.0),
                          Qt::AlignLeft | Qt::AlignVCenter, sheafLine);
    }

    for (int i = 0; i < nSub; ++i) {
        const auto &sh = cluster[static_cast<std::size_t>(i + 1)];
        if (sh.conceptId < 0 || sh.conceptId >= static_cast<int>(atlas.concepts.size())) continue;
        const auto &cs = atlas.concepts[static_cast<std::size_t>(sh.conceptId)];
        const QString line = QStringLiteral("· %1 (%2%3)")
                                 .arg(cs.name.left(22), sh.cosVal >= 0.f ? QStringLiteral("+") : QString())
                                 .arg(sh.cosVal, 0, 'f', 2);
        painter->setPen(QColor(QStringLiteral("#A8A79F")));
        painter->drawText(QRectF(card.left() + 10.0, card.top() + 42.0 + sheafExtra + i * 14.0, cardW - 20.0, 14.0),
                          Qt::AlignLeft | Qt::AlignVCenter, line);
    }
}

void XenobraneStudioItem::paint(QPainter *painter) {
    if (displayMode() == QStringLiteral("thick")) {
        painter->fillRect(boundingRect(), m_bgColor);
        return;
    }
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
    const auto &atlas = activeAtlas();
    const bool isAutobrane = (m_braneSpace == QLatin1String("autobrane"));
    const ModelTrace *autoTr = isAutobrane ? activeAutobraneTrace() : nullptr;
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor tagBg = light ? QColor(236, 235, 230, 236) : QColor(9, 9, 12, 234);
    const QColor activeBg = light ? QColor(20, 20, 22, 245) : QColor(242, 242, 245, 245);
    const QColor activeFg = light ? QColor(QStringLiteral("#F2F1EC")) : QColor(QStringLiteral("#050507"));
    const QColor amberCol = light ? QColor(QStringLiteral("#B4690E")) : QColor(QStringLiteral("#F59E0B"));
    const QColor cyanCol = light ? QColor(QStringLiteral("#0369A1")) : QColor(QStringLiteral("#38BDF8"));

    if (m_fbDirty) {
        const QString paletteKey = isAutobrane
                                       ? (autoTr ? autoTr->modelId : m_focusModel)
                                       : (!m_focusModel.isEmpty() ? m_focusModel : QStringLiteral("xenobrane"));
        const auto braneProf = BranePalette::profileFor(paletteKey, light);
        const QColor wCol = BranePalette::toQColor(braneProf.wire);
        const QColor glCol = BranePalette::toQColor(braneProf.ghostLower);
        const QColor guCol = BranePalette::toQColor(braneProf.ghostUpper);

        // PASS 1: On-theme Z-buffered elevation gradient + fine contours
        rasterizeTerrain(W, H, wEase);

        // PASS 1B: Crisp fine hidden-line wireframe mesh hugging the active cortical surface
        if (m_coarseAct.size() == kCoarseGrid) {
            const int wireAlpha = braneProf.darkFloor
                                      ? (detailedMesh() ? 132 : 92)
                                      : (detailedMesh() ? 148 : 104);
            rasterizeWireMesh(m_coarseAct, 0.002f, kActiveHScale,
                              wCol.red(), wCol.green(), wCol.blue(),
                              wireAlpha, 0.92f, false, 0.025f, W, H, wEase);
        }

        // PASS 2: Lower Ghost Branes (architectural stacked planes)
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
            const int ga = std::clamp(int(g->alpha * (light ? 0.68f : 0.66f)), 22, 114);
            rasterizeWireMesh(g->coarse, g->yOff, g->hScale,
                              glCol.red(), glCol.green(), glCol.blue(), ga,
                              0.92f, true, 0.015f, W, H, wEase);
        }

        // PASS 3: Multi-model colored activation overlay wireframes right above the active terrain!
        if (!isAutobrane && m_compareMode == QLatin1String("overlay")) {
            int mi = 0;
            for (const auto &tr : m_traces) {
                if (!tr.hasXenobrane || !m_visibleModels.contains(tr.modelId) ||
                    tr.activeCoarse.size() != kCoarseGrid) continue;
                QColor mc = tr.color;
                if (light && mc.lightnessF() > 0.56) mc = mc.darker(135);
                rasterizeWireMesh(tr.activeCoarse, 0.025f + mi * 0.022f, kActiveHScale * 0.94f,
                                  mc.red(), mc.green(), mc.blue(), detailedMesh() ? 155 : 118,
                                  1.0f, false, 0.035f, W, H, wEase);
                ++mi;
            }
        }

        // PASS 4: Frozen Continent Canopy Wireframe
        if (m_showWire) {
            rasterizeWireMesh(atlas.coarseCan, kCanopyYOff, kCanopyHScale,
                              guCol.red(), guCol.green(), guCol.blue(),
                              light ? 64 : 56, 0.85f, false, 0.03f, W, H, wEase);
        }

        // PASS 5: Upper Ghost Branes
        for (const auto *g : upperGhosts) {
            const int ga = std::clamp(int(g->alpha * (light ? 0.66f : 0.64f)), 22, 114);
            rasterizeWireMesh(g->coarse, g->yOff, g->hScale,
                              guCol.red(), guCol.green(), guCol.blue(), ga,
                              0.92f, false, 0.02f, W, H, wEase);
        }

        m_fbDirty = false;
        if (m_hoverActive && !m_dragging && !m_rightDragging) {
            updateSurfaceHover(false);
        }
    }

    painter->drawImage(0, 0, m_fb);
    painter->setRenderHint(QPainter::Antialiasing, true);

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
            const QColor col = isActive ? inkHi
                                        : (isUp ? (light ? QColor(QStringLiteral("#3B424D")) : QColor(QStringLiteral("#9CA3AF")))
                                                : (light ? QColor(QStringLiteral("#6E655D")) : QColor(QStringLiteral("#7A7A86"))));
            painter->setBrush(isActive ? activeBg : (isHov ? (light ? QColor(218, 217, 210, 245) : QColor(24, 24, 30, 245)) : tagBg));
            painter->setPen(QPen(isActive ? inkHi : (isHov ? inkHi : col), (isActive || isHov) ? 1.2 : 0.9));
            painter->drawRect(r);
            painter->setPen(isActive ? activeFg : (isHov ? inkHi : col));
            painter->drawText(r, Qt::AlignCenter, lbl);
            if (!isActive) m_layerTagHits.push_back(LayerTagHit{r, lIdx});
        };

        for (const auto &g : m_activeGhosts) {
            drawEdgeTag(g.layerIdx, g.yOff, g.hScale, false, g.yOff > 0.f);
        }
        drawEdgeTag(dIdx, 0.f, kActiveHScale, true, false,
                    dIdx < labels.size() ? labels[dIdx] : QStringLiteral("D%1").arg(dIdx));
    }

    // PASS 7: Optional Domain Continent Labels
    if (m_showDomainLabels && !atlas.domains.empty()) {
        QFont domFont(QStringLiteral("monospace"), 8, QFont::Bold);
        painter->setFont(domFont);
        QFontMetrics dfm(domFont);
        std::vector<QRectF> placedDom;
        for (const auto &dm : atlas.domains) {
            const float hC = sampleGrid(atlas.curZCan, dm.lon, dm.lat);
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
            painter->setPen(QPen(light ? QColor(20, 20, 22, 60) : QColor(242, 242, 245, 50), 0.8));
            painter->setBrush(tagBg);
            painter->drawRect(box);
            painter->setPen(light ? dm.color.darker(145) : dm.color);
            painter->drawText(box, Qt::AlignCenter, lbl);
        }
    }

    // PASS 7-bis: Per-Concept 15-NN Layout Fidelity Markers when FIDELITY overlay is active
    if (m_showFidelityOverlay && atlas.hasLayoutFidelity && !atlas.concepts.empty()) {
        const int C = static_cast<int>(atlas.concepts.size());
        const int stride = std::max(1, C / 240);
        for (int i = 0; i < C; i += stride) {
            const auto &c = atlas.concepts[static_cast<std::size_t>(i)];
            if (c.layoutFidelity < 0.f) continue;
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.018f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 8 || sx > W - 8 || sy < 44 || sy > H - 16) continue;
            painter->setPen(QPen(inkHi, 0.8));
            painter->setBrush(fidelityQColor(c.layoutFidelity));
            painter->drawRect(QRectF(sx - 2.2, sy - 2.2, 4.4, 4.4));
        }
    }

    // PASS 7-ter: Operational Sheafbrane Mating Honesty Markers & 3D Sheaf Tear-Vector Quivers
    // Draws each concept's shear arrow from its Sheaf-Predicted Ghost -> Actual Operational Position:
    // coherent concepts stay calm/emerald, fractured Potemkins show sharp crimson/amber tear vectors!
    if (m_showMatingOverlay && atlas.hasMatingHonesty && !atlas.concepts.empty()) {
        const int C = static_cast<int>(atlas.concepts.size());
        const int stride = std::max(1, C / 240);
        const int focusHoverId = (m_sidebarHoverId >= 0)
                                     ? m_sidebarHoverId
                                     : (!m_hoverSpikes.empty() ? m_hoverSpikes[0].conceptId : -1);
        for (int i = 0; i < C; i += stride) {
            const auto &c = atlas.concepts[static_cast<std::size_t>(i)];
            if (c.matingHonesty < 0.f) continue;
            const bool isFocused = (i == focusHoverId);
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.024f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (sx < 8 || sx > W - 8 || sy < 44 || sy > H - 16) continue;

            const QColor mc = matingHonestyQColor(c.matingHonesty);
            const float tearSeverity = clampf(1.0f - c.matingHonesty, 0.f, 1.f);

            // Draw Sheaf Tear Vector: Ghost (where declarative neighborhood predicts) -> Actual Node
            if (c.hasSheafGhost && (isFocused || tearSeverity > 0.34f)) {
                const float hG = std::max(0.f, sampleGrid(m_curZAct, c.sheafGhostLon, c.sheafGhostLat));
                float gx, gy, gz, grx, gry, grz, gsx, gsy, gzd;
                mapWorldPos(c.sheafGhostLon, c.sheafGhostLat, hG + 0.040f, 0.f, kActiveHScale, wEase, gx, gy, gz);
                rotWorld(gx, gy, gz, grx, gry, grz);
                if (!(wEase > 0.55f && grz < -0.05f) &&
                    projectPt(grx, gry, grz, float(W), float(H), wEase, gsx, gsy, gzd)) {
                    const double dx = double(sx - gsx);
                    const double dy = double(sy - gsy);
                    const double slen = std::hypot(dx, dy);
                    if (slen >= 4.5 && slen <= 280.0 && (wEase > 0.5f || std::abs(c.lon - c.sheafGhostLon) < 1.05f)) {
                        QColor arrowCol = isFocused ? QColor(QStringLiteral("#F43F5E")) : mc;
                        arrowCol.setAlpha(isFocused ? 245 : std::clamp(int(105.f + 135.f * tearSeverity), 95, 235));
                        // Hollow ghost anchor ring (declarative expectation)
                        painter->setBrush(Qt::NoBrush);
                        painter->setPen(QPen(arrowCol, isFocused ? 1.5 : 1.0, Qt::DashLine));
                        painter->drawEllipse(QPointF(gsx, gsy), isFocused ? 4.2 : 2.8, isFocused ? 4.2 : 2.8);
                        // Shear line from Ghost -> Actual Operational Node
                        painter->setPen(QPen(arrowCol, isFocused ? 2.0 : (1.0 + 0.9 * double(tearSeverity)),
                                             Qt::SolidLine, Qt::FlatCap));
                        painter->drawLine(QPointF(gsx, gsy), QPointF(sx, sy));
                        // Crisp V-arrowhead pointing into the actual node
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

            // Concept honesty node marker
            const double rad = isFocused ? 4.2 : (C <= 80 ? 3.2 : 2.4);
            painter->setPen(QPen(inkHi, isFocused ? 1.3 : 0.8));
            painter->setBrush(mc);
            painter->drawRect(QRectF(sx - rad, sy - rad, rad * 2.0, rad * 2.0));
        }
    }

    // PASS 8: Multi-Model Thought-Flight Ribbons + Model-Coded Beacons
    if (m_showRibbons) {
        for (const auto &tr : m_traces) {
            if (isAutobrane) {
                if (&tr != autoTr || tr.ribbonLonLat.empty()) continue;
            } else {
                if (!tr.hasXenobrane || !m_visibleModels.contains(tr.modelId) || tr.ribbonLonLat.empty()) continue;
            }
            QColor mCol = tr.color;
            if (light && mCol.lightnessF() > 0.54) mCol = mCol.darker(140);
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
                    QColor c = mCol;
                    c.setAlpha(int((0.40f + 0.60f * age) * 255.f));
                    painter->setPen(QPen(c, 1.4 + 1.6 * age, Qt::SolidLine, Qt::FlatCap));
                    painter->drawLine(prevP, pp);
                }
                painter->setPen(Qt::NoPen);
                painter->setBrush(mCol);
                painter->drawRect(QRectF(pp.x() - 1.8, pp.y() - 1.8, 3.6, 3.6));
                prevP = pp;
                prevLon = ln;
                hasPrev = true;
                lastPt = pp;
                hasLast = true;
            }
            if (hasLast) {
                const double pulse = 6.5 + 1.8 * std::sin(m_animSec * 6.5);
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(QColor(mCol.red(), mCol.green(), mCol.blue(), 175), 1.3));
                painter->drawRect(QRectF(lastPt.x() - pulse, lastPt.y() - pulse, pulse * 2.0, pulse * 2.0));
                painter->setBrush(light ? QColor(QStringLiteral("#ECEBE6")) : QColor(QStringLiteral("#050507")));
                painter->setPen(QPen(mCol, 2.0));
                painter->drawRect(QRectF(lastPt.x() - 3.8, lastPt.y() - 3.8, 7.6, 7.6));
            }
        }
    }

    // PASS 9: 3D Vertical Depth-Evolution Pillar piercing ALL cortical layers
    if (m_showPillar && nL > 1 && !m_traces.empty()) {
        const ModelTrace *pillarTr = nullptr;
        if (isAutobrane) {
            pillarTr = autoTr;
        } else {
            for (const auto &tr : m_traces) {
                if (!tr.hasXenobrane) continue;
                if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) {
                    pillarTr = &tr;
                    break;
                }
                if (m_visibleModels.contains(tr.modelId)) {
                    pillarTr = &tr;
                    if (m_focusModel.isEmpty()) break;
                }
            }
            if (!pillarTr) {
                for (const auto &tr : m_traces) {
                    if (tr.hasXenobrane) { pillarTr = &tr; break; }
                }
            }
        }
        if (pillarTr && !pillarTr->pillarLonLat.empty()) {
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

        const QColor spineCol = light ? QColor(QStringLiteral("#9D174D")) : QColor(QStringLiteral("#F472B6"));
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
            if (isCur || nd.layer == 0 || nd.layer == nL - 1) {
                QFont nf(QStringLiteral("monospace"), isCur ? 9 : 8, isCur ? QFont::Bold : QFont::DemiBold);
                painter->setFont(nf);
                const QString lbl = (nd.layer < labels.size()) ? labels[nd.layer] : QStringLiteral("D%1").arg(nd.layer);
                const QColor bCol = isCur ? activeFg : (isUp ? cyanCol : spineCol);
                QFontMetrics nfm(nf);
                const QRectF bRect(nd.pt.x() + 7.0, nd.pt.y() - 7.0, nfm.horizontalAdvance(lbl) + 8.0, 14.0);
                painter->setPen(QPen(isCur ? inkHi : bCol, 0.9));
                painter->setBrush(isCur ? activeBg : tagBg);
                painter->drawRect(bRect);
                painter->setPen(bCol);
                painter->drawText(bRect, Qt::AlignCenter, lbl);
            }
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
            if (id < 0 || id >= static_cast<int>(atlas.concepts.size())) continue;
            const auto &c = atlas.concepts[static_cast<std::size_t>(id)];
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < 0.05f) continue;
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;
            if (spotlight) {
                const float sim = (id < static_cast<int>(m_rawSims.size())) ? m_rawSims[static_cast<std::size_t>(id)] : 0.f;
                drawPeakCallout(painter, {sx, sy}, c.name, sim, amberCol);
                break;
            }
            if (sx < 14 || sx > W - 150 || sy < 56 || sy > H - 46) continue;

            QColor col = (c.domainId >= 0 && std::size_t(c.domainId) < atlas.domains.size())
                             ? atlas.domains[static_cast<std::size_t>(c.domainId)].color
                             : amberCol;
            if (light && col.lightnessF() > 0.52) col = col.darker(145);
            painter->setPen(QPen(col, 1.4));
            painter->setBrush(tagBg);
            const double sr = rank == 0 ? 3.8 : 2.8;
            painter->drawRect(QRectF(sx - sr, sy - sr, sr * 2.0, sr * 2.0));

            const QString txt = c.name.left(24);
            const QRectF box(sx + 8.0, sy - 8.0, fm.horizontalAdvance(txt) + 10.0, 16.0);
            bool ov = false;
            for (const auto &ex : placed)
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) { ov = true; break; }
            if (ov) continue;
            placed.push_back(box);
            painter->setBrush(tagBg);
            painter->setPen(QPen(rank == 0 ? inkHi : col, rank == 0 ? 1.2 : 0.9));
            painter->drawRect(box);
            painter->setPen(inkHi);
            painter->drawText(box, Qt::AlignCenter, txt);
        }
    }

    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < static_cast<int>(atlas.concepts.size())) {
        const auto &c = atlas.concepts[static_cast<std::size_t>(m_pinnedConceptId)];
        const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(c.lon, c.lat, hS + 0.06f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            const double pulse = 7.0 + 2.2 * std::sin(m_animSec * 6.0);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(amberCol, 1.6));
            painter->drawRect(QRectF(pt.x() - pulse, pt.y() - pulse, pulse * 2.0, pulse * 2.0));
            painter->setBrush(amberCol);
            painter->drawRect(QRectF(pt.x() - 3.5, pt.y() - 3.5, 7.0, 7.0));

            QFont pf(QStringLiteral("monospace"), 9, QFont::Bold);
            painter->setFont(pf);
            QFontMetrics pfm(pf);
            const QString tag = QString::fromUtf8("★ ") + c.name.left(26);
            const QRectF box(sx + 12.0, sy - 9.0, pfm.horizontalAdvance(tag) + 12.0, 18.0);
            painter->setBrush(activeBg);
            painter->setPen(QPen(amberCol, 1.2));
            painter->drawRect(box);
            painter->setPen(activeFg);
            painter->drawText(box, Qt::AlignCenter, tag);
        }
    }

    // PASS 11: Interactive 3D Draggable Sculpt Pin Orbs
    drawSculptHandles(painter, W, H, wEase);

    // PASS 11B: 3D Numbered Group SelfIE Probe Pins anchored on the Xenobrane surface
    if (!isAutobrane && !probes()->markers().empty()) {
        int probeNum = 0;
        QFont pf(QStringLiteral("monospace"), 9, QFont::Bold);
        painter->setFont(pf);
        const QColor probeCol = amberCol;
        for (const auto &mark : probes()->markers()) {
            ++probeNum;
            const float plon = float(mark.location.x());
            const float plat = float(mark.location.y());
            const float hS = std::max(0.f, sampleGrid(m_curZAct, plon, plat));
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
            painter->setPen(QPen(probeCol, 1.5, Qt::SolidLine, Qt::FlatCap));
            painter->drawLine(basePt, headPt);
            painter->setBrush(probeCol);
            painter->setPen(QPen(inkHi, 1.0));
            painter->drawRect(QRectF(basePt.x() - 2.8, basePt.y() - 2.8, 5.6, 5.6));
            const QRectF badge(headPt.x() - 10.0, headPt.y() - 10.0, 20.0, 20.0);
            painter->setBrush(probeCol);
            painter->setPen(QPen(inkHi, 1.2));
            painter->drawRect(badge);
            painter->setPen(QColor(light ? QStringLiteral("#F2F1EC") : QStringLiteral("#050507")));
            painter->drawText(badge, Qt::AlignCenter, QString::number(probeNum));
        }
    }

    // PASS 12: Hover-to-Focus Spike Inspector (either sidebar-hovered concept or live canvas hover!)
    if (m_sidebarHoverId >= 0 && m_sidebarHoverId < static_cast<int>(atlas.concepts.size())) {
        const auto &c = atlas.concepts[static_cast<std::size_t>(m_sidebarHoverId)];
        const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(c.lon, c.lat, hS + 0.04f, 0.f, kActiveHScale, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF pt(sx, sy);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(cyanCol, 1.8));
            painter->drawRect(QRectF(pt.x() - 8.0, pt.y() - 8.0, 16.0, 16.0));
            drawFocusInspectorCard(painter, W, H, pt, m_sidebarHoverId, {}, hS, false);
        }
    } else if (m_hoverSurfaceValid && !m_hoverSpikes.empty() && !m_dragging && !m_rightDragging) {
        const auto &top = m_hoverSpikes[0];
        if (top.conceptId >= 0 && top.conceptId < static_cast<int>(atlas.concepts.size())) {
            const auto &c = atlas.concepts[static_cast<std::size_t>(top.conceptId)];
            const float hS = std::max(0.f, sampleGrid(m_curZAct, c.lon, c.lat));
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(c.lon, c.lat, hS + 0.03f, 0.f, kActiveHScale, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
                const QPointF pt(sx, sy);
                painter->setBrush(Qt::NoBrush);
                painter->setPen(QPen(inkHi, 1.6));
                painter->drawRect(QRectF(pt.x() - 7.0, pt.y() - 7.0, 14.0, 14.0));
                drawFocusInspectorCard(painter, W, H, pt, top.conceptId, m_hoverSpikes,
                                       std::max(m_hoverH, top.height), true);
            }
        }
    }
    Q_UNUSED(inkMuted);
}

FlightCanvas::Frame XenobraneStudioItem::readoutFrame() const {
    Frame f;
    f.ground = m_bgColor;
    f.accent = (m_bgColor.lightnessF() > 0.5) ? QColor("#B4690E") : QColor("#F59E0B");
    f.context = (m_previewTrace ? tr("Preview  ·  ") : QString()) + m_stepLabel;
    const auto &atlas = activeAtlas();
    const bool isAutobrane = (m_braneSpace == QLatin1String("autobrane"));
    const ModelTrace *autoTr = isAutobrane ? activeAutobraneTrace() : nullptr;
    if (isAutobrane) {
        if (!autoTr || m_topConcepts.isEmpty() || atlas.concepts.empty()) return f;
        f.accent = autoTr->color;
        f.modelKey = autoTr->modelId;
    } else {
        if (m_traces.empty() || m_topConcepts.isEmpty() || atlas.concepts.empty() ||
            (m_visibleModels.empty() && m_focusModel.isEmpty()))
            return f;
        f.modelKey = !m_focusModel.isEmpty() ? m_focusModel : QStringLiteral("xenobrane");
    }
    f.selected = m_sidebarHoverId >= 0 ? m_sidebarHoverId : m_pinnedConceptId;
    f.nx = kNLon;
    f.ny = kNLat;
    f.terrain = m_curZAct;
    auto add = [&](int id, QColor color) {
        if (id < 0 || id >= atlas.conceptCount() || id >= static_cast<int>(m_rawSims.size())) return;
        const auto &c = atlas.concepts[static_cast<std::size_t>(id)];
        f.rows.push_back({id, c.name, {c.lon, c.lat}, color, m_rawSims[static_cast<std::size_t>(id)], {}});
    };
    for (const auto &v : m_topConcepts) {
        const auto m = v.toMap();
        add(m["id"].toInt(), QColor(m["color"].toString()));
    }
    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < atlas.conceptCount() &&
        std::find(m_top10.begin(), m_top10.end(), m_pinnedConceptId) == m_top10.end())
        add(m_pinnedConceptId, f.accent);

    if (displayMode() == "map") {
        f.diverging = !isAutobrane && m_curTerrainDiverging;
        f.positive = m_divPosCol;
        f.negative = m_divNegCol;
        f.difference = m_modelA + " − " + (m_compareMode == "diff" ? m_modelB :
                       (m_focusModel.isEmpty() ? tr("Consensus") : m_focusModel));
        if (!m_pins.empty()) f.context += tr("  ·  Sculpt preview");
        return f;
    }

    if (!m_pins.empty()) f.context += tr("  ·  Scores before sculpting");
    std::vector<float> z;
    if (displayMode() == "models" && !isAutobrane) {
        for (const auto &trace : m_traces) {
            if (!trace.hasXenobrane || !m_visibleModels.contains(trace.modelId)) continue;
            if (trace.modelId == m_focusModel) f.activeColumn = double(f.columns.size());
            sampleTraceZ(trace, m_tokenFrac, m_depthFrac, z);
            const QString detail = trace.displayName + "  ·  " + trace.activeDepthLabel +
                                   "  ·  " + trace.activeTokenText;
            f.addColumn({trace.displayName, trace.modelId, detail, trace.color}, z, atlas.uXeno, atlas.kDim);
        }
    } else if (isAutobrane && autoTr) {
        f.activeColumn = m_depthT;
        const bool useDistinct = autoTr->hasAutobrane && !autoTr->autobraneZEma.empty() &&
                                 autoTr->autobraneNumTaps > 0 && autoTr->autobraneKDim == atlas.kDim;
        const int nL = useDistinct ? autoTr->autobraneNumTaps : autoTr->numTaps;
        const QStringList &lbls = useDistinct ? autoTr->autobraneTapLabels : autoTr->tapLabels;
        for (int d = 0; d < nL; ++d) {
            const double frac = double(d) / std::max(1, nL - 1);
            if (useDistinct) {
                sampleVecZ(autoTr->autobraneZEma, autoTr->numTokens, autoTr->autobraneNumTaps,
                           autoTr->autobraneKDim, m_tokenFrac, frac, z);
            } else {
                sampleTraceZ(*autoTr, m_tokenFrac, frac, z);
            }
            const QString lbl = (d < lbls.size()) ? lbls[d] : QStringLiteral("L%1").arg(d);
            f.addColumn({lbl, {}, tr("%1 · %2").arg(autoTr->displayName, lbl), autoTr->color},
                        z, atlas.uXeno, atlas.kDim);
        }
    } else {
        f.activeColumn = m_depthT;
        // Each model has its own tap count. Reuse the stack's relative-depth
        // interpolation and normalize the sum before computing cosine.
        for (int d = 0; d < numTaps(); ++d) {
            const double frac = double(d) / std::max(1, numTaps() - 1);
            std::vector<float> sum(static_cast<std::size_t>(atlas.kDim), 0.f);
            for (const auto &trace : m_traces) {
                if (!trace.hasXenobrane) continue;
                if (m_focusModel.isEmpty() ? !m_visibleModels.contains(trace.modelId)
                                           : m_focusModel != trace.modelId) continue;
                sampleTraceZ(trace, m_tokenFrac, frac, z);
                for (int k = 0; k < std::min(int(z.size()), atlas.kDim); ++k) sum[static_cast<std::size_t>(k)] += z[static_cast<std::size_t>(k)];
            }
            const float norm = std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.f));
            for (auto &v : sum) v /= std::max(1.e-8f, norm);
            const QString lbl = QString::number(qRound(100 * frac)) + "%";
            f.addColumn({lbl, {}, tr("Relative depth %1").arg(lbl), {}}, sum, atlas.uXeno, atlas.kDim);
        }
    }
    return f;
}

// XBRN v2 stores per-member tensors after the consensus and alignment matrices.
// Seek to a single tap, keeping the full multi-GB bundle off the UI heap.
void XenobraneStudioItem::prepareProbe(SelfieComparison::Reading &reading, int tap,
                                        const std::vector<float> &targetZ,
                                        const std::vector<float> &context) const {
    QFile file(m_projectionFile);
    if (!file.open(QIODevice::ReadOnly) ||
        QFileInfo(file).lastModified().toMSecsSinceEpoch() != m_projectionTime) {
        reading.error = tr("Bundle changed or missing. Reopen it and run a flight.");
        return;
    }
    const auto &xAtlas = *m_xenoAtlas;
    qint64 offset = m_projectionStart;
    const qint64 dims = xAtlas.kDim;
    reading.error = tr("No fitted projection for this model and depth");
    if (dims < 1 || dims > 4096 || int(targetZ.size()) != dims) return;
    if (!reading.conceptOnly && int(context.size()) != dims) return;
    for (const auto &v : m_memberStats) {
        const auto member = v.toMap();
        const qint64 h = member["hidden_dim"].toInt(), taps = member["num_taps"].toInt();
        if (h <= 0 || h > 131072 || taps <= 0 || taps > 4096) return;
        const qint64 size = 4 * (taps * (2 + h + 2*h*dims + dims) + qint64(xAtlas.conceptCount())*dims);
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
        bool layerMismatch = false;
        for (int i = 0; i < std::min(taps, qint64(labels.size())); ++i) {
            const auto match = explicitLayer.match(labels[i]);
            if (match.hasMatch() && match.captured(1).toInt() != blocks[i]) {
                layerMismatch = true;
                reading.conceptOnly = true;
                break;
            }
        }
        reading.block = layerMismatch ? -1 : block;
        const float *u = targetZ.data();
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
        if (!reading.conceptOnly && int(context.size()) == dims) {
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
    if (m_braneSpace == QLatin1String("autobrane")) return;
    const auto &xAtlas = *m_xenoAtlas;
    const int C = xAtlas.conceptCount();
    const int K = xAtlas.kDim;
    if (C <= 0 || K <= 0) return;
    auto at = [&](int i) { return QPointF(xAtlas.concepts[static_cast<std::size_t>(i)].lon,
                                          xAtlas.concepts[static_cast<std::size_t>(i)].lat); };

    std::vector<float> targetZ(static_cast<std::size_t>(K), 0.f);
    QString pointName;
    QPointF pointLoc = location;
    QString keyTag;
    int primaryId = id;

    if (id >= 0 && id < C) {
        pointLoc = at(id);
        pointName = xAtlas.concepts[static_cast<std::size_t>(id)].name;
        const float *u = xAtlas.uXeno.data() + static_cast<std::size_t>(id) * K;
        std::copy_n(u, K, targetZ.data());
        keyTag = QString::number(id);
    } else {
        // True continuous arbitrary-point interpolation on the Xenobrane sphere (no forced snapping!)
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
        for (int i = 0; i < C; ++i) {
            const auto &c = xAtlas.concepts[static_cast<std::size_t>(i)];
            const float d = hx * c.u3[0] + hy * c.u3[1] + hz * c.u3[2];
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
            const float *u = xAtlas.uXeno.data() + static_cast<std::size_t>(cid) * K;
            for (int k = 0; k < K; ++k) targetZ[static_cast<std::size_t>(k)] += w * u[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < K; ++k) zSq += targetZ[static_cast<std::size_t>(k)] * targetZ[static_cast<std::size_t>(k)];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < K; ++k) targetZ[static_cast<std::size_t>(k)] *= invZ;

        if (closestAng < 0.018f) {
            pointName = xAtlas.concepts[static_cast<std::size_t>(primaryId)].name;
        } else {
            pointName = tr("Point (%1, %2) · near %3")
                            .arg(location.x(), 0, 'f', 2)
                            .arg(location.y(), 0, 'f', 2)
                            .arg(xAtlas.concepts[static_cast<std::size_t>(primaryId)].name);
        }
        keyTag = QString("pt:%1:%2").arg(qRound(location.x() * 200.0)).arg(qRound(location.y() * 200.0));
    }

    const bool hasLiveFlight = !m_previewTrace && m_bundleLoaded && m_flightBundleId == m_bundleId;
    SelfieComparison::Point p;
    p.id = primaryId;
    p.location = pointLoc;
    p.name = pointName;
    p.context = hasLiveFlight ? m_stepLabel : tr("Xenobrane coordinate · %1% depth").arg(qRound(m_depthFrac * 100.0));
    p.key = QString("%1/%2/%3/%4").arg(keyTag)
                .arg(hasLiveFlight ? m_tokenFrac : -1.0, 0, 'g', 12)
                .arg(m_depthFrac, 0, 'g', 12)
                .arg(m_visibleModels.join(','));

    if (!m_bundleLoaded) {
        // Synthetic preview atlas (offline): populate non-ready readings for UI preview & tests
        for (const auto &trace : m_traces) {
            if (!trace.hasXenobrane || !m_visibleModels.contains(trace.modelId) ||
                trace.numTaps <= 0 || trace.numTokens <= 0) continue;
            SelfieComparison::Reading reading;
            reading.model = trace.modelId;
            reading.name = trace.displayName;
            reading.depth = trace.activeDepthLabel;
            reading.token = trace.activeTokenText;
            reading.error = tr("Open a Xenobrane bundle to run Group SelfIE");
            p.readings.push_back(std::move(reading));
        }
    } else if (hasLiveFlight) {
        for (const auto &trace : m_traces) {
            if (!trace.hasXenobrane || !m_visibleModels.contains(trace.modelId) ||
                trace.numTaps <= 0 || trace.numTokens <= 0) continue;
            SelfieComparison::Reading reading;
            reading.model = trace.modelId;
            reading.name = trace.displayName;
            reading.depth = trace.activeDepthLabel;
            reading.token = trace.activeTokenText;
            const int tap = qRound(m_depthFrac * (trace.numTaps - 1));
            if (trace.kDim != xAtlas.kDim || trace.zEma.size() !=
                       size_t(trace.numTokens) * trace.numTaps * xAtlas.kDim) {
                reading.error = tr("Trace dimensions do not match this bundle");
            } else {
                std::vector<float> z;
                sampleTraceZ(trace, m_tokenFrac, double(tap) / std::max(1, trace.numTaps - 1), z);
                reading.cosine = std::inner_product(z.begin(), z.end(), targetZ.begin(), 0.);
                prepareProbe(reading, tap, targetZ, z);
            }
            p.readings.push_back(std::move(reading));
        }
    } else {
        // Real bundle loaded, no live flight yet: direct Group SelfIE across all visible bundle members!
        bool anyVisibleMember = false;
        for (const auto &v : m_memberStats) {
            const QString mid = v.toMap()["model_id"].toString();
            if (!mid.isEmpty() && m_visibleModels.contains(mid)) {
                anyVisibleMember = true;
                break;
            }
        }
        for (const auto &v : m_memberStats) {
            const auto member = v.toMap();
            const QString mid = member["model_id"].toString();
            if (mid.isEmpty()) continue;
            if (anyVisibleMember && !m_visibleModels.contains(mid)) continue;
            const int taps = member["num_taps"].toInt();
            if (taps <= 0) continue;
            const auto labels = member["tap_labels"].toStringList();
            const int tap = std::clamp(qRound(m_depthFrac * (taps - 1)), 0, taps - 1);
            SelfieComparison::Reading reading;
            reading.model = mid;
            const QString disp = member["display_name"].toString();
            reading.name = disp.isEmpty() ? mid : disp;
            reading.depth = (tap < labels.size()) ? labels[tap] : QStringLiteral("D%1").arg(tap);
            reading.token = tr("Atlas point");
            reading.conceptOnly = true;
            reading.cosine = 1.0;
            prepareProbe(reading, tap, targetZ, {});
            p.readings.push_back(std::move(reading));
        }
    }
    probes()->add(std::move(p));
}

ConceptSpaceSnapshot XenobraneStudioItem::buildConceptSnapshot() const {
    ConceptSpaceSnapshot snap;
    if (!m_xenoAtlas || m_xenoAtlas->conceptCount() <= 0 || m_xenoAtlas->kDim <= 0) return snap;
    const auto &xAtlas = *m_xenoAtlas;
    const int C = xAtlas.conceptCount();
    const int K = xAtlas.kDim;

    snap.valid = true;
    snap.isXenobrane = true;
    snap.modelKey = m_focusModel;
    snap.sourceTitle = m_bundleName.isEmpty() ? m_bundleId : m_bundleName;
    snap.kDim = K;
    snap.conceptCount = C;
    snap.numTaps = numTaps();
    snap.tapLabels = tapLabels();
    snap.activeTapIdx = std::clamp(int(std::round(m_depthT)), 0, std::max(0, snap.numTaps - 1));

    if (m_pinnedConceptId >= 0 && m_pinnedConceptId < C) {
        snap.defaultFocalId = m_pinnedConceptId;
    } else if (!m_top10.empty() && m_top10[0] >= 0 && m_top10[0] < C) {
        snap.defaultFocalId = m_top10[0];
    } else {
        snap.defaultFocalId = 0;
    }

    snap.concepts.reserve(static_cast<std::size_t>(C));
    for (int i = 0; i < C; ++i) {
        const auto &c = xAtlas.concepts[static_cast<std::size_t>(i)];
        ConceptSpaceSnapshot::ConceptInfo ci;
        ci.id = i;
        ci.name = c.name;
        ci.fullName = c.fullName;
        if (c.domainId >= 0 && c.domainId < static_cast<int>(xAtlas.domains.size())) {
            ci.domainName = xAtlas.domains[static_cast<std::size_t>(c.domainId)].name;
            ci.domainColor = xAtlas.domains[static_cast<std::size_t>(c.domainId)].color;
        } else {
            ci.domainColor = QColor(QStringLiteral("#F59E0B"));
        }
        snap.concepts.push_back(std::move(ci));
    }
    snap.uCanonical = xAtlas.uXeno;

    // Read each member's aligned concept coordinates u_aligned [C * K] directly from the .xbrn2 bundle
    // to power Ghost-vs-Solid (Consensus Wireframe vs Model Solid Hull) PRH comparison!
    if (m_bundleLoaded && !m_projectionFile.isEmpty() && !m_memberStats.isEmpty()) {
        QFile file(m_projectionFile);
        if (file.open(QIODevice::ReadOnly) &&
            QFileInfo(file).lastModified().toMSecsSinceEpoch() == m_projectionTime) {
            qint64 offset = m_projectionStart;
            const qint64 uBytes = 4 * qint64(C) * qint64(K);
            for (const auto &v : m_memberStats) {
                const auto member = v.toMap();
                const qint64 h = member["hidden_dim"].toInt();
                const qint64 taps = member["num_taps"].toInt();
                if (h <= 0 || h > 131072 || taps <= 0 || taps > 4096) break;
                const qint64 recSize = 4 * (taps * (2 + h + 2 * h * K + K) + qint64(C) * K);
                if (offset > file.size() || recSize > file.size() - offset) break;
                const qint64 uOff = offset + recSize - uBytes;
                ConceptSpaceSnapshot::MemberSpace ms;
                ms.modelId = member["model_id"].toString();
                const QString disp = member["display_name"].toString();
                ms.displayName = disp.isEmpty() ? ms.modelId : disp;
                const QString th = member["theme_hex"].toString();
                ms.themeColor = th.isEmpty() ? colorForModelId(ms.modelId) : QColor(th);
                ms.uAligned.resize(static_cast<std::size_t>(C) * static_cast<std::size_t>(K));
                if (file.seek(uOff) &&
                    file.read(reinterpret_cast<char *>(ms.uAligned.data()), uBytes) == uBytes) {
                    snap.members.push_back(std::move(ms));
                }
                offset += recSize;
            }
        }
    }

    // Attach active live Xenobrane flight focal vector if available
    if (!m_traces.empty()) {
        const ModelTrace *chosen = nullptr;
        for (const auto &tr : m_traces) {
            if (!tr.hasXenobrane || tr.numTokens <= 0 || tr.numTaps <= 0) continue;
            if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) { chosen = &tr; break; }
            if (!chosen && m_visibleModels.contains(tr.modelId)) chosen = &tr;
        }
        if (chosen && chosen->kDim == K) {
            std::vector<float> z;
            sampleTraceZ(*chosen, m_tokenFrac, m_depthFrac, z);
            if (static_cast<int>(z.size()) == K) {
                snap.hasLiveFocal = true;
                snap.liveFocalZ = std::move(z);
                snap.liveFocalLabel = chosen->activeTokenText.trimmed().isEmpty()
                                          ? tr("%1 @ %2").arg(chosen->displayName, chosen->activeDepthLabel)
                                          : tr("“%1” (%2)").arg(chosen->activeTokenText.trimmed(), chosen->displayName);
            }
        }
    }
    return snap;
}

ThickBraneSnapshot XenobraneStudioItem::extractThickBraneSnapshot(int tapIdx, int maxTokens) const {
    ThickBraneSnapshot snap;
    if (!m_xenoAtlas || m_xenoAtlas->conceptCount() <= 0 || m_xenoAtlas->kDim <= 0) return snap;
    const auto &xAtlas = *m_xenoAtlas;
    const int C = xAtlas.conceptCount();
    const int K = xAtlas.kDim;

    snap.valid = true;
    snap.isPreview = m_previewTrace;
    snap.isXenobrane = true;
    snap.modelKey = m_focusModel;
    snap.sourceTitle = m_bundleName.isEmpty() ? m_bundleId : m_bundleName;
    snap.kDim = K;
    snap.numTaps = std::max(1, numTaps());
    snap.tapLabels = tapLabels();
    snap.activeTapIdx = std::clamp(tapIdx >= 0 ? tapIdx : int(std::round(m_depthT)), 0, snap.numTaps - 1);
    snap.hasMatingHonesty = xAtlas.hasMatingHonesty;
    snap.hasSheafGhosts = false;
    for (const auto &c : xAtlas.concepts) {
        if (c.hasSheafGhost) { snap.hasSheafGhosts = true; break; }
    }

    constexpr int GX = ThickBraneSnapshot::kGridX;
    constexpr int GZ = ThickBraneSnapshot::kGridZ;
    snap.crustGrid.assign(static_cast<std::size_t>(GX * GZ), 0.f);
    if (m_membraneMorphing && static_cast<int>(m_targetRenderCoarseAct.size()) == kCoarseGrid) {
        std::vector<float> tgtGrid;
        BraneAtlas::upsampleBicubic(m_targetRenderCoarseAct, kCoarseLon, kCoarseLat,
                                    tgtGrid, GX, GZ, m_curTerrainDiverging);
        if (static_cast<int>(tgtGrid.size()) == GX * GZ) {
            for (std::size_t i = 0; i < tgtGrid.size(); ++i) snap.crustGrid[i] = std::max(0.f, tgtGrid[i]);
        }
    } else {
        const auto &srcGrid = (static_cast<int>(m_curZAct.size()) == kNGrid) ? m_curZAct : xAtlas.curZCan;
        if (static_cast<int>(srcGrid.size()) == GX * GZ) {
            for (std::size_t i = 0; i < srcGrid.size(); ++i) snap.crustGrid[i] = std::max(0.f, srcGrid[i]);
        }
    }

    std::vector<int> chosenIds;
    auto pushUniqueId = [&](int cid) {
        if (cid < 0 || cid >= C) return;
        for (int ex : chosenIds) if (ex == cid) return;
        chosenIds.push_back(cid);
    };
    for (int id : m_top10) pushUniqueId(id);
    if (xAtlas.hasMatingHonesty) {
        std::vector<int> byTear(static_cast<std::size_t>(C));
        std::iota(byTear.begin(), byTear.end(), 0);
        std::partial_sort(byTear.begin(), byTear.begin() + std::min(C, 8), byTear.end(),
                          [&](int a, int b) {
                              return xAtlas.concepts[static_cast<std::size_t>(a)].matingHonesty <
                                     xAtlas.concepts[static_cast<std::size_t>(b)].matingHonesty;
                          });
        for (int i = 0; i < std::min(C, 8); ++i) pushUniqueId(byTear[static_cast<std::size_t>(i)]);
    }
    if (chosenIds.size() < 12) {
        const int stride = std::max(1, C / 12);
        for (int c = 0; c < C && chosenIds.size() < 16; c += stride) pushUniqueId(c);
    }
    for (int cid : chosenIds) {
        const auto &c = xAtlas.concepts[static_cast<std::size_t>(cid)];
        ThickConceptPeak cp;
        cp.conceptId = cid;
        cp.name = c.name;
        if (c.domainId >= 0 && c.domainId < static_cast<int>(xAtlas.domains.size())) {
            cp.domain = xAtlas.domains[static_cast<std::size_t>(c.domainId)].name;
            cp.color = xAtlas.domains[static_cast<std::size_t>(c.domainId)].color;
        } else {
            cp.color = QColor(QStringLiteral("#F59E0B"));
        }
        cp.lon = c.lon;
        cp.lat = c.lat;
        cp.canopyH = c.canopyH;
        cp.matingHonesty = c.matingHonesty;
        cp.sheafGhostLon = c.sheafGhostLon;
        cp.sheafGhostLat = c.sheafGhostLat;
        cp.hasSheafGhost = c.hasSheafGhost && c.matingHonesty >= 0.f;
        snap.crustPeaks.push_back(std::move(cp));
    }

    const ModelTrace *chosen = nullptr;
    for (const auto &tr : m_traces) {
        if (!tr.hasXenobrane || tr.numTokens <= 0 || tr.numTaps <= 0) continue;
        if (!m_focusModel.isEmpty() && tr.modelId == m_focusModel) { chosen = &tr; break; }
        if (!chosen && m_visibleModels.contains(tr.modelId)) chosen = &tr;
    }
    if (!chosen) return snap;

    snap.modelKey = chosen->modelId;
    snap.numTaps = chosen->numTaps;
    if (!chosen->tapLabels.isEmpty()) snap.tapLabels = chosen->tapLabels;
    const int d = std::clamp(tapIdx >= 0 ? tapIdx : int(std::round(m_depthFrac * double(std::max(1, chosen->numTaps - 1)))),
                             0, std::max(0, chosen->numTaps - 1));
    snap.activeTapIdx = d;

    const int nTok = chosen->numTokens;
    const int curIdx = std::clamp(int(std::round(m_tokenFrac * double(std::max(1, nTok - 1)))), 0, nTok - 1);
    const int winLen = std::max(1, maxTokens);
    int startIdx = std::max(0, nTok - winLen);
    if (curIdx < startIdx) startIdx = curIdx;
    const int endIdx = std::min(nTok - 1, startIdx + winLen - 1);
    snap.activeTokenIdx = std::clamp(curIdx - startIdx, 0, std::max(0, endIdx - startIdx));

    for (int t = startIdx; t <= endIdx; ++t) {
        ThickStepRaw row;
        row.stepIdx = t;
        row.pos = t;
        row.tokText = (t < chosen->tokenTexts.size()) ? chosen->tokenTexts[t] : QString("#%1").arg(t);
        const std::size_t ptIdx = static_cast<std::size_t>(t) * static_cast<std::size_t>(chosen->numTaps) +
                                  static_cast<std::size_t>(d);
        if (ptIdx < chosen->outOfBrane.size() && chosen->outOfBrane[ptIdx] >= 0.f) {
            row.outOfBraneAmp = std::clamp(chosen->outOfBrane[ptIdx], 0.f, 1.f);
            row.crustVarShare = std::clamp(1.f - row.outOfBraneAmp * row.outOfBraneAmp, 0.f, 1.f);
        } else if (chosen->meanOutOfBrane >= 0.f) {
            row.outOfBraneAmp = std::clamp(chosen->meanOutOfBrane, 0.f, 1.f);
            row.crustVarShare = std::clamp(1.f - row.outOfBraneAmp * row.outOfBraneAmp, 0.f, 1.f);
        }
        const std::size_t zOff = ptIdx * static_cast<std::size_t>(chosen->kDim);
        if (chosen->kDim == K && zOff + static_cast<std::size_t>(K) <= chosen->zProj.size()) {
            const float *zv = chosen->zProj.data() + zOff;
            int bestC = -1;
            float bestSim = -2.f;
            for (int c = 0; c < C; ++c) {
                const float *uc = xAtlas.uXeno.data() + static_cast<std::size_t>(c) * K;
                float sim = 0.f;
                for (int k = 0; k < K; ++k) sim += zv[k] * uc[k];
                if (sim > bestSim) { bestSim = sim; bestC = c; }
            }
            if (bestC >= 0) {
                row.topConceptId = bestC;
                row.topConceptName = xAtlas.concepts[static_cast<std::size_t>(bestC)].name;
                row.topConceptCos = bestSim;
                row.crustLon = xAtlas.concepts[static_cast<std::size_t>(bestC)].lon;
                row.crustLat = xAtlas.concepts[static_cast<std::size_t>(bestC)].lat;
            }
        }
        snap.steps.push_back(std::move(row));
    }
    return snap;
}

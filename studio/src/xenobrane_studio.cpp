#include "xenobrane_studio.h"

#include <QByteArray>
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
#include <QRadialGradient>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline QColor lerpColor(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t,
                            a.alphaF() + (b.alphaF() - a.alphaF()) * t);
}

}  // namespace

XenobraneStudioItem::XenobraneStudioItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);

    buildDefaultAtlas();
    loadPreviewFlight(QStringLiteral("Explain how emergent geometry unifies neural representations"),
                      {QStringLiteral("qwen4"), QStringLiteral("nemochonk"),
                       QStringLiteral("deepseek"), QStringLiteral("muse")});

    m_timer.setInterval(33);
    connect(&m_timer, &QTimer::timeout, this, [this] {
        bool dirty = false;
        if (std::abs(m_wrapAmt - m_wrapTarget) > 0.004) {
            m_wrapAmt += (m_wrapTarget - m_wrapAmt) * 0.16;
            if (std::abs(m_wrapAmt - m_wrapTarget) <= 0.004)
                m_wrapAmt = m_wrapTarget;
            dirty = true;
        }
        if (m_autoSpin && !m_dragging && m_draggingPinIdx < 0) {
            m_yaw += 0.0055;
            dirty = true;
        }
        if (dirty)
            update();
    });
    m_timer.start();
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
        {QStringLiteral("Art & Music"), QColor(QStringLiteral("#0866FF")), 0.80f, -0.46f},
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
            const float rad = 0.12f + 0.08f * float(j % 3);
            Concept c;
            c.id = id;
            c.name = QString::fromUtf8(kSeeds[d][j]);
            c.fullName = QStringLiteral("%1 · %2").arg(dom.name, c.name);
            c.domainId = d;
            c.lon = std::fmod(dom.lon + std::cos(ang) * rad + 3.f, 2.f) - 1.f;
            c.lat = clampf(dom.lat + std::sin(ang) * rad * 0.85f, -0.92f, 0.92f);
            c.canopyH = 0.24f + 0.20f * float((id * 7) % 5) / 4.f;
            m_concepts.push_back(c);

            float *u = m_uXeno.data() + static_cast<std::size_t>(id) * m_kDim;
            double sq = 0.0;
            for (int k = 0; k < m_kDim; ++k) {
                const float v = std::cos((k + 1) * c.lon * kPi * 0.5f + d * 0.9f) * 0.6f +
                                std::sin((k + 1) * c.lat * kPi * 0.5f + j * 0.6f) * 0.4f;
                u[k] = v;
                sq += double(v) * v;
            }
            const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
            for (int k = 0; k < m_kDim; ++k)
                u[k] *= inv;
        }
    }
    rebuildCanopyField();
    refreshSearchResults();
}

void XenobraneStudioItem::rebuildCanopyField() {
    m_canopyGrid.assign(kGridSize, 0.f);
    for (int gy = 0; gy < kGridLat; ++gy) {
        const float lat = (float(gy) / float(kGridLat - 1)) * 2.f - 1.f;
        for (int gx = 0; gx < kGridLon; ++gx) {
            const float lon = (float(gx) / float(kGridLon - 1)) * 2.f - 1.f;
            float num = 0.f, den = 0.05f;
            for (const auto &c : m_concepts) {
                float dl = std::abs(lon - c.lon);
                if (dl > 1.f) dl = 2.f - dl;
                const float dy = lat - c.lat;
                const float d2 = dl * dl + dy * dy;
                if (d2 > 0.16f) continue;
                const float w = std::exp(-d2 * 22.f);
                num += w * c.canopyH;
                den += w;
            }
            m_canopyGrid[static_cast<std::size_t>(gy * kGridLon + gx)] = clampf(num / den, 0.f, 0.8f);
        }
    }
}

void XenobraneStudioItem::setBundlePath(const QString &path) {
    if (path == m_bundlePath)
        return;
    m_bundlePath = path;
    if (!path.isEmpty())
        loadBundleFile(path);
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
    if (ver != 2 || C == 0 || K == 0) {
        m_statusText = tr("Expected XBRN v2 bundle (found v%1)").arg(ver);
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

    m_bundlePath = path;
    m_bundleId = meta.value(QStringLiteral("bundle_id")).toString(QFileInfo(path).baseName());
    m_bundleName = meta.value(QStringLiteral("name")).toString(m_bundleId);
    m_kDim = static_cast<int>(K);
    m_uXeno = std::move(uXeno);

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
        m_concepts.push_back(std::move(c));
    }

    m_bundleLoaded = true;
    m_statusText = tr("%1 · %2 concepts · %3 models · %4D consensus")
                       .arg(m_bundleName)
                       .arg(C)
                       .arg(M)
                       .arg(K);
    rebuildCanopyField();
    refreshSearchResults();
    recomputeActiveFields();
    emit bundleChanged();
    update();
    return true;
}

void XenobraneStudioItem::evalZToGrid(const float *z, int kDim, std::vector<float> &outGrid,
                                      QString *topConceptOut, float *peakOut) const {
    outGrid.assign(kGridSize, 0.f);
    const int C = static_cast<int>(m_concepts.size());
    if (C == 0 || kDim <= 0 || static_cast<int>(m_uXeno.size()) < C * m_kDim)
        return;

    const int K = std::min(kDim, m_kDim);
    // Stride if C is very large (> 1200) so multi-model interactive scrubbing stays 60 FPS.
    const int stride = std::max(1, C / 600);
    std::vector<std::pair<int, float>> hits;
    hits.reserve(static_cast<std::size_t>(C / stride + 2));

    float bestScore = -1e9f;
    int bestId = -1;
    for (int i = 0; i < C; i += stride) {
        const float *u = m_uXeno.data() + static_cast<std::size_t>(i) * m_kDim;
        float dot = 0.f;
        for (int k = 0; k < K; ++k)
            dot += u[k] * z[k];
        if (dot > bestScore) {
            bestScore = dot;
            bestId = i;
        }
        if (dot > 0.05f)
            hits.emplace_back(i, dot);
    }

    if (topConceptOut && bestId >= 0)
        *topConceptOut = m_concepts[static_cast<std::size_t>(bestId)].name;
    if (peakOut)
        *peakOut = std::max(0.f, bestScore);

    // Keep top 48 peaks for crisp Gaussian field synthesis.
    if (hits.size() > 48) {
        std::partial_sort(hits.begin(), hits.begin() + 48, hits.end(),
                          [](const auto &a, const auto &b) { return a.second > b.second; });
        hits.resize(48);
    }

    float maxVal = 0.05f;
    for (int gy = 0; gy < kGridLat; ++gy) {
        const float lat = (float(gy) / float(kGridLat - 1)) * 2.f - 1.f;
        for (int gx = 0; gx < kGridLon; ++gx) {
            const float lon = (float(gx) / float(kGridLon - 1)) * 2.f - 1.f;
            float val = 0.f;
            for (const auto &[cid, sc] : hits) {
                const auto &c = m_concepts[static_cast<std::size_t>(cid)];
                float dl = std::abs(lon - c.lon);
                if (dl > 1.f) dl = 2.f - dl;
                const float dy = lat - c.lat;
                const float d2 = dl * dl + dy * dy;
                if (d2 > 0.20f) continue;
                val += sc * std::exp(-d2 * 24.f);
            }
            outGrid[static_cast<std::size_t>(gy * kGridLon + gx)] = val;
            maxVal = std::max(maxVal, val);
        }
    }
    const float inv = 1.f / maxVal;
    for (float &v : outGrid)
        v = clampf(v * inv, 0.f, 1.f);
}

void XenobraneStudioItem::ingestFlightResult(const QVariantMap &result) {
    m_traces.clear();
    m_visibleModels.clear();
    const int kDim = result.value(QStringLiteral("k_dim"), 64).toInt();

    for (const QVariant &tv : result.value(QStringLiteral("traces")).toList()) {
        const QVariantMap tm = tv.toMap();
        ModelTrace tr;
        tr.modelId = tm.value(QStringLiteral("model_id")).toString();
        tr.displayName = tm.value(QStringLiteral("display_name"), displayNameForModelId(tr.modelId)).toString();
        const QString hex = tm.value(QStringLiteral("theme_hex")).toString();
        tr.color = hex.isEmpty() ? colorForModelId(tr.modelId) : QColor(hex);
        tr.numTokens = tm.value(QStringLiteral("num_tokens")).toInt();
        tr.numTaps = tm.value(QStringLiteral("num_taps")).toInt();
        tr.kDim = kDim;
        for (const QVariant &tl : tm.value(QStringLiteral("tap_labels")).toList())
            tr.tapLabels.append(tl.toString());
        for (const QVariant &tt : tm.value(QStringLiteral("token_texts")).toList())
            tr.tokenTexts.append(tt.toString());

        const QByteArray raw = QByteArray::fromBase64(tm.value(QStringLiteral("z_proj_b64")).toString().toLatin1());
        const std::size_t nFloats = static_cast<std::size_t>(raw.size()) / sizeof(float);
        tr.zProj.resize(nFloats);
        if (nFloats > 0)
            std::memcpy(tr.zProj.data(), raw.constData(), nFloats * sizeof(float));

        m_visibleModels.append(tr.modelId);
        m_traces.push_back(std::move(tr));
    }

    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;

    recomputeActiveFields();
    emit viewChanged();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::loadPreviewFlight(const QString &prompt, const QStringList &modelIds) {
    m_traces.clear();
    m_visibleModels.clear();
    const QStringList words = prompt.split(QLatin1Char(' '), Qt::SkipEmptyParts);
    const int nTok = std::clamp(static_cast<int>(words.size()), 4, 14);
    const int nTaps = 8;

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
            tr.tapLabels.append(QStringLiteral("%1%").arg(int(std::round(100.0 * d / (nTaps - 1)))));
        for (int t = 0; t < nTok; ++t)
            tr.tokenTexts.append(t < words.size() ? words[t] : QStringLiteral("tok%1").arg(t));

        tr.zProj.resize(static_cast<std::size_t>(nTok) * nTaps * m_kDim, 0.f);
        const int C = static_cast<int>(m_concepts.size());
        for (int t = 0; t < nTok; ++t) {
            const int cA = (t * 5 + mi * 7) % std::max(1, C);
            const int cB = (t * 5 + mi * 11 + 13) % std::max(1, C);
            for (int d = 0; d < nTaps; ++d) {
                const float alpha = float(d) / float(std::max(1, nTaps - 1));
                float *dst = tr.zProj.data() + (static_cast<std::size_t>(t) * nTaps + d) * m_kDim;
                const float *uA = m_uXeno.data() + static_cast<std::size_t>(cA) * m_kDim;
                const float *uB = m_uXeno.data() + static_cast<std::size_t>(cB) * m_kDim;
                double sq = 0.0;
                for (int k = 0; k < m_kDim; ++k) {
                    const float v = (1.f - alpha) * uA[k] + alpha * uB[k];
                    dst[k] = v;
                    sq += double(v) * v;
                }
                const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
                for (int k = 0; k < m_kDim; ++k)
                    dst[k] *= inv;
            }
        }
        m_visibleModels.append(mid);
        m_traces.push_back(std::move(tr));
    }
    if (m_traces.size() >= 1) m_modelA = m_traces[0].modelId;
    if (m_traces.size() >= 2) m_modelB = m_traces[1].modelId;

    recomputeActiveFields();
    emit viewChanged();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::recomputeActiveFields() {
    m_traceSummaries.clear();
    const int C = static_cast<int>(m_concepts.size());
    for (auto &tr : m_traces) {
        if (tr.numTokens <= 0 || tr.numTaps <= 0 || tr.kDim <= 0)
            continue;
        const int tIdx = std::clamp(int(std::round(m_tokenFrac * (tr.numTokens - 1))), 0, tr.numTokens - 1);
        const int dIdx = std::clamp(int(std::round(m_depthFrac * (tr.numTaps - 1))), 0, tr.numTaps - 1);
        const std::size_t off = (static_cast<std::size_t>(tIdx) * tr.numTaps + dIdx) * tr.kDim;
        if (off + tr.kDim <= tr.zProj.size()) {
            evalZToGrid(tr.zProj.data() + off, tr.kDim, tr.activeGrid, &tr.topConceptName, &tr.peakResonance);
        }
        tr.activeDepthLabel = (dIdx < tr.tapLabels.size()) ? tr.tapLabels[dIdx] : QStringLiteral("D%1").arg(dIdx);
        tr.activeTokenText = (tIdx < tr.tokenTexts.size()) ? tr.tokenTexts[tIdx] : QStringLiteral("#%1").arg(tIdx);

        // Compute compact 3D ribbon trail up to current token at synchronized depthFrac
        tr.ribbonLonLat.clear();
        if (C > 0 && static_cast<int>(m_uXeno.size()) >= C * m_kDim) {
            const int stride = std::max(1, C / 128);
            for (int t = 0; t <= tIdx; ++t) {
                const std::size_t toff = (static_cast<std::size_t>(t) * tr.numTaps + dIdx) * tr.kDim;
                if (toff + tr.kDim > tr.zProj.size())
                    break;
                const float *z = tr.zProj.data() + toff;
                float bestS = -1e9f;
                int bestC = 0;
                const int K = std::min(tr.kDim, m_kDim);
                for (int ci = 0; ci < C; ci += stride) {
                    const float *u = m_uXeno.data() + static_cast<std::size_t>(ci) * m_kDim;
                    float dot = 0.f;
                    for (int k = 0; k < K; ++k) dot += u[k] * z[k];
                    if (dot > bestS) {
                        bestS = dot;
                        bestC = ci;
                    }
                }
                const auto &c = m_concepts[static_cast<std::size_t>(bestC)];
                tr.ribbonLonLat.emplace_back(c.lon, c.lat);
            }
        }

        QVariantMap sum;
        sum.insert(QStringLiteral("model_id"), tr.modelId);
        sum.insert(QStringLiteral("display_name"), tr.displayName);
        sum.insert(QStringLiteral("color"), tr.color.name());
        sum.insert(QStringLiteral("visible"), m_visibleModels.contains(tr.modelId));
        sum.insert(QStringLiteral("depth_label"), tr.activeDepthLabel);
        sum.insert(QStringLiteral("token_text"), tr.activeTokenText);
        sum.insert(QStringLiteral("top_concept"), tr.topConceptName);
        sum.insert(QStringLiteral("peak"), double(tr.peakResonance));
        m_traceSummaries.append(sum);
    }
}

void XenobraneStudioItem::setWrapGlobe(bool v) {
    const double target = v ? 1.0 : 0.0;
    if (std::abs(m_wrapTarget - target) < 0.01)
        return;
    m_wrapTarget = target;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::toggleWrapGlobe() {
    setWrapGlobe(!wrapGlobe());
}

void XenobraneStudioItem::resetCamera() {
    m_yaw = -0.35;
    m_pitch = 0.34;
    m_zoom = 1.0;
    update();
}

void XenobraneStudioItem::setCompareMode(const QString &mode) {
    if (m_compareMode == mode)
        return;
    m_compareMode = mode;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setModelA(const QString &id) {
    if (m_modelA == id)
        return;
    m_modelA = id;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setModelB(const QString &id) {
    if (m_modelB == id)
        return;
    m_modelB = id;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setDepthFrac(double f) {
    f = std::clamp(f, 0.0, 1.0);
    if (std::abs(f - m_depthFrac) < 1e-4)
        return;
    m_depthFrac = f;
    recomputeActiveFields();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::setTokenFrac(double f) {
    f = std::clamp(f, 0.0, 1.0);
    if (std::abs(f - m_tokenFrac) < 1e-4)
        return;
    m_tokenFrac = f;
    recomputeActiveFields();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::setAutoSpin(bool v) {
    if (m_autoSpin == v) return;
    m_autoSpin = v;
    emit viewChanged();
}

void XenobraneStudioItem::setShowWire(bool v) {
    if (m_showWire == v) return;
    m_showWire = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowDomainLabels(bool v) {
    if (m_showDomainLabels == v) return;
    m_showDomainLabels = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setShowRibbons(bool v) {
    if (m_showRibbons == v) return;
    m_showRibbons = v;
    emit viewChanged();
    update();
}

void XenobraneStudioItem::setVisibleModels(const QStringList &models) {
    m_visibleModels = models;
    recomputeActiveFields();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::toggleModelVisibility(const QString &modelId) {
    if (m_visibleModels.contains(modelId))
        m_visibleModels.removeAll(modelId);
    else
        m_visibleModels.append(modelId);
    recomputeActiveFields();
    emit flightChanged();
    update();
}

void XenobraneStudioItem::setSearchQuery(const QString &q) {
    if (m_searchQuery == q) return;
    m_searchQuery = q;
    refreshSearchResults();
    emit searchChanged();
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
                     ? m_domains[static_cast<std::size_t>(c.domainId)].name
                     : QString());
        m.insert(QStringLiteral("color"),
                 (c.domainId >= 0 && c.domainId < static_cast<int>(m_domains.size()))
                     ? m_domains[static_cast<std::size_t>(c.domainId)].color.name()
                     : QStringLiteral("#F59E0B"));
        m_searchResults.append(m);
        if (++added >= 24)
            break;
    }
}

QVariantList XenobraneStudioItem::pins() const {
    QVariantList out;
    for (const auto &p : m_pins) {
        QVariantMap m;
        m.insert(QStringLiteral("id"), p.id);
        m.insert(QStringLiteral("concept_id"), p.conceptId);
        m.insert(QStringLiteral("label"), p.label);
        m.insert(QStringLiteral("delta_beta"), p.deltaBeta);
        m.insert(QStringLiteral("ablate"), p.deltaBeta < 0.0);
        out.append(m);
    }
    return out;
}

void XenobraneStudioItem::addPinForConcept(int conceptId, double deltaBeta) {
    if (conceptId < 0 || conceptId >= static_cast<int>(m_concepts.size()))
        return;
    for (auto &p : m_pins) {
        if (p.conceptId == conceptId) {
            p.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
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
    m_pins.push_back(std::move(sp));
    emit pinsChanged();
    update();
}

void XenobraneStudioItem::setPinBeta(const QString &pinId, double deltaBeta) {
    for (auto &p : m_pins) {
        if (p.id == pinId) {
            p.deltaBeta = std::clamp(deltaBeta, -2.0, 2.0);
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
        emit pinsChanged();
        update();
    }
}

void XenobraneStudioItem::clearPins() {
    if (m_pins.empty()) return;
    m_pins.clear();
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
        out.append(m);
    }
    return out;
}

void XenobraneStudioItem::mapPos3D(float lonN, float latN, float h, float wAmt,
                                   float &wx, float &wy, float &wz) const {
    // Flat brane coordinates
    const float fx = lonN * 1.55f;
    const float fz = latN * 0.92f;
    const float fy = -0.18f + h * 0.56f;

    // 3D Globe coordinates
    const float theta = lonN * kPi;
    const float phi = latN * (0.45f * kPi);
    const float r = 0.96f + h * 0.28f;
    const float cphi = std::cos(phi);
    const float sx = r * cphi * std::sin(theta);
    const float sy = r * std::sin(phi);
    const float sz = r * cphi * std::cos(theta);

    wx = fx + (sx - fx) * wAmt;
    wy = fy + (sy - fy) * wAmt;
    wz = fz + (sz - fz) * wAmt;
}

bool XenobraneStudioItem::project3D(float wx, float wy, float wz, double W, double H, float wAmt,
                                    QPointF &scr, float &depthOut) const {
    Q_UNUSED(wAmt);
    const float cy = std::cos(float(m_yaw)), sy = std::sin(float(m_yaw));
    const float rx = wx * cy - wz * sy;
    const float rz0 = wx * sy + wz * cy;

    const float cp = std::cos(float(m_pitch)), sp = std::sin(float(m_pitch));
    const float ry = wy * cp - rz0 * sp;
    const float rz = wy * sp + rz0 * cp;

    const float camZ = 3.15f - rz;
    if (camZ < 0.35f)
        return false;
    const float fov = float(std::min(W, H)) * 0.88f * float(m_zoom);
    scr = QPointF(W * 0.5 + (rx * fov) / camZ, H * 0.52 - (ry * fov) / camZ);
    depthOut = rz;
    return true;
}

int XenobraneStudioItem::pickNearestConcept(const QPointF &pos, double W, double H, float wAmt) const {
    int best = -1;
    double bestDist2 = 28.0 * 28.0;
    for (const auto &c : m_concepts) {
        float wx, wy, wz, depth;
        mapPos3D(c.lon, c.lat, c.canopyH, wAmt, wx, wy, wz);
        QPointF s;
        if (!project3D(wx, wy, wz, W, H, wAmt, s, depth))
            continue;
        if (wAmt > 0.5f && depth < -0.15f)
            continue;
        const double dx = s.x() - pos.x();
        const double dy = s.y() - pos.y();
        const double d2 = dx * dx + dy * dy;
        if (d2 < bestDist2) {
            bestDist2 = d2;
            best = c.id;
        }
    }
    return best;
}

int XenobraneStudioItem::hitTestPin(const QPointF &pos) const {
    for (int i = 0; i < static_cast<int>(m_pins.size()); ++i) {
        if (!m_pins[static_cast<std::size_t>(i)].visible)
            continue;
        const QPointF d = m_pins[static_cast<std::size_t>(i)].handleScr - pos;
        if (d.x() * d.x() + d.y() * d.y() <= 16.0 * 16.0)
            return i;
    }
    return -1;
}

void XenobraneStudioItem::hoverMoveEvent(QHoverEvent *event) {
    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));
    const int cid = pickNearestConcept(event->position(), width(), height(), wEase);
    if (cid != m_hoverConceptId) {
        m_hoverConceptId = cid;
        if (cid >= 0 && cid < static_cast<int>(m_concepts.size())) {
            const auto &c = m_concepts[static_cast<std::size_t>(cid)];
            m_hoverText = tr("%1 · Click to drop +β pin, Right-Click for -β ablation").arg(c.fullName);
        } else {
            m_hoverText.clear();
        }
        emit hoverChanged();
        update();
    }
}

void XenobraneStudioItem::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoverConceptId != -1) {
        m_hoverConceptId = -1;
        m_hoverText.clear();
        emit hoverChanged();
        update();
    }
}

void XenobraneStudioItem::mousePressEvent(QMouseEvent *event) {
    m_pressPos = event->position();
    m_lastMouse = event->position();
    m_moved = false;

    if (event->button() == Qt::LeftButton) {
        const int pidx = hitTestPin(event->position());
        if (pidx >= 0) {
            m_draggingPinIdx = pidx;
            m_dragPinStartBeta = m_pins[static_cast<std::size_t>(pidx)].deltaBeta;
            return;
        }
        m_dragging = true;
    } else if (event->button() == Qt::RightButton) {
        const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));
        const int cid = pickNearestConcept(event->position(), width(), height(), wEase);
        if (cid >= 0)
            addPinForConcept(cid, -1.0);
    }
}

void XenobraneStudioItem::mouseMoveEvent(QMouseEvent *event) {
    const QPointF d = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    if ((event->position() - m_pressPos).manhattanLength() > 5.0)
        m_moved = true;

    if (m_draggingPinIdx >= 0 && m_draggingPinIdx < static_cast<int>(m_pins.size())) {
        const double dy = m_pressPos.y() - event->position().y();
        m_pins[static_cast<std::size_t>(m_draggingPinIdx)].deltaBeta =
            std::clamp(m_dragPinStartBeta + dy * 0.025, -2.0, 2.0);
        emit pinsChanged();
        update();
        return;
    }
    if (m_dragging) {
        m_yaw += d.x() * 0.011;
        m_pitch = std::clamp(m_pitch + d.y() * 0.010, -1.15, 1.25);
        update();
    }
}

void XenobraneStudioItem::mouseReleaseEvent(QMouseEvent *event) {
    const bool wasClick = !m_moved && m_draggingPinIdx < 0 && event->button() == Qt::LeftButton;
    m_dragging = false;
    m_draggingPinIdx = -1;

    if (wasClick) {
        const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));
        const int cid = pickNearestConcept(event->position(), width(), height(), wEase);
        if (cid >= 0) {
            const double beta = (event->modifiers() & Qt::ShiftModifier) ? -1.0 : 1.0;
            addPinForConcept(cid, beta);
        }
    }
}

void XenobraneStudioItem::wheelEvent(QWheelEvent *event) {
    const double f = event->angleDelta().y() > 0 ? 1.09 : 0.92;
    m_zoom = std::clamp(m_zoom * f, 0.55, 2.25);
    update();
}

void XenobraneStudioItem::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40)
        return;

    p->setRenderHint(QPainter::Antialiasing, true);

    // Cosmic Xenobrane backdrop gradient
    QRadialGradient bg(QPointF(W * 0.5, H * 0.48), std::max(W, H) * 0.68);
    bg.setColorAt(0.0, QColor(QStringLiteral("#131B36")));
    bg.setColorAt(0.55, QColor(QStringLiteral("#0B1022")));
    bg.setColorAt(1.0, QColor(QStringLiteral("#070912")));
    p->fillRect(QRectF(0, 0, W, H), bg);

    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));

    // Find Model A & Model B traces for diff / consensus modes
    const ModelTrace *traceA = nullptr;
    const ModelTrace *traceB = nullptr;
    for (const auto &tr : m_traces) {
        if (tr.modelId == m_modelA) traceA = &tr;
        if (tr.modelId == m_modelB) traceB = &tr;
    }
    if (!traceA && !m_traces.empty()) traceA = &m_traces[0];
    if (!traceB && m_traces.size() >= 2) traceB = &m_traces[1];

    // Helper to draw a projected 3D wireframe mesh surface
    auto drawMesh = [&](const std::vector<float> &grid, const QColor &col, float yLift,
                        int baseAlpha, bool diverging, const QColor &negCol) {
        if (static_cast<int>(grid.size()) != kGridSize)
            return;
        std::vector<QPointF> pts(kGridSize);
        std::vector<float> dep(kGridSize, -10.f);
        std::vector<uint8_t> ok(kGridSize, 0);
        for (int gy = 0; gy < kGridLat; ++gy) {
            const float lat = (float(gy) / float(kGridLat - 1)) * 2.f - 1.f;
            for (int gx = 0; gx < kGridLon; ++gx) {
                const float lon = (float(gx) / float(kGridLon - 1)) * 2.f - 1.f;
                const int idx = gy * kGridLon + gx;
                const float val = grid[static_cast<std::size_t>(idx)];
                float wx, wy, wz;
                mapPos3D(lon, lat, val + yLift, wEase, wx, wy, wz);
                if (project3D(wx, wy, wz, W, H, wEase, pts[static_cast<std::size_t>(idx)],
                              dep[static_cast<std::size_t>(idx)])) {
                    ok[static_cast<std::size_t>(idx)] = 1;
                }
            }
        }

        // Draw latitudinal & longitudinal contours with height-based luminescence
        for (int gy = 0; gy < kGridLat; gy += 2) {
            for (int gx = 0; gx < kGridLon - 1; ++gx) {
                const int i0 = gy * kGridLon + gx;
                const int i1 = i0 + 1;
                if (!ok[static_cast<std::size_t>(i0)] || !ok[static_cast<std::size_t>(i1)])
                    continue;
                if (wEase > 0.55f && dep[static_cast<std::size_t>(i0)] < -0.25f)
                    continue;
                const float h = 0.5f * (grid[static_cast<std::size_t>(i0)] + grid[static_cast<std::size_t>(i1)]);
                QColor lc = col;
                int a = baseAlpha;
                if (diverging) {
                    lc = h >= 0.f ? col : negCol;
                    a = std::clamp(int(36 + std::abs(h) * 210), 26, 240);
                } else {
                    a = std::clamp(int(baseAlpha * (0.35f + h * 1.45f)), 24, 245);
                    if (h > 0.58f)
                        lc = lerpColor(col, QColor(QStringLiteral("#FFFFFF")), (h - 0.58f) * 1.5);
                }
                p->setPen(QPen(QColor(lc.red(), lc.green(), lc.blue(), a), h > 0.45f ? 1.5 : 0.95));
                p->drawLine(pts[static_cast<std::size_t>(i0)], pts[static_cast<std::size_t>(i1)]);
            }
        }
        for (int gx = 0; gx < kGridLon; gx += 3) {
            for (int gy = 0; gy < kGridLat - 1; ++gy) {
                const int i0 = gy * kGridLon + gx;
                const int i1 = (gy + 1) * kGridLon + gx;
                if (!ok[static_cast<std::size_t>(i0)] || !ok[static_cast<std::size_t>(i1)])
                    continue;
                if (wEase > 0.55f && dep[static_cast<std::size_t>(i0)] < -0.25f)
                    continue;
                const float h = 0.5f * (grid[static_cast<std::size_t>(i0)] + grid[static_cast<std::size_t>(i1)]);
                QColor lc = diverging ? (h >= 0.f ? col : negCol) : col;
                const int a = diverging ? std::clamp(int(28 + std::abs(h) * 180), 20, 220)
                                        : std::clamp(int(baseAlpha * (0.28f + h * 1.25f)), 20, 210);
                p->setPen(QPen(QColor(lc.red(), lc.green(), lc.blue(), a), 0.9));
                p->drawLine(pts[static_cast<std::size_t>(i0)], pts[static_cast<std::size_t>(i1)]);
            }
        }
    };

    // 1. Canonical Xenobrane consensus base sheet / globe
    if (m_showWire) {
        drawMesh(m_canopyGrid, QColor(QStringLiteral("#475569")), 0.0f, 76, false, QColor());
    }

    // 2. Mode-dependent multi-model surfaces
    if (m_compareMode == QLatin1String("diff") && traceA && traceB &&
        traceA->activeGrid.size() == kGridSize && traceB->activeGrid.size() == kGridSize) {
        std::vector<float> diffGrid(kGridSize, 0.f);
        for (int i = 0; i < kGridSize; ++i) {
            diffGrid[static_cast<std::size_t>(i)] =
                (traceA->activeGrid[static_cast<std::size_t>(i)] -
                 traceB->activeGrid[static_cast<std::size_t>(i)]) * 1.35f;
        }
        drawMesh(diffGrid, traceA->color, 0.04f, 165, true, traceB->color);
    } else if (m_compareMode == QLatin1String("consensus_delta") && traceA &&
               traceA->activeGrid.size() == kGridSize) {
        std::vector<float> deltaGrid(kGridSize, 0.f);
        for (int i = 0; i < kGridSize; ++i) {
            deltaGrid[static_cast<std::size_t>(i)] =
                (traceA->activeGrid[static_cast<std::size_t>(i)] -
                 m_canopyGrid[static_cast<std::size_t>(i)]) * 1.35f;
        }
        drawMesh(deltaGrid, traceA->color, 0.04f, 165, true, QColor(QStringLiteral("#F59E0B")));
    } else {
        // Overlay All visible models simultaneously, each in its signature tab accent color!
        int layerIdx = 0;
        for (const auto &tr : m_traces) {
            if (!m_visibleModels.contains(tr.modelId))
                continue;
            drawMesh(tr.activeGrid, tr.color, 0.03f + layerIdx * 0.025f, 145, false, QColor());
            ++layerIdx;
        }
    }

    // 3. Multi-model 3D thought-flight ribbons + synchronized cursor beacons (smooth geodesic arcs)
    if (m_showRibbons) {
        for (const auto &tr : m_traces) {
            if (!m_visibleModels.contains(tr.modelId) || tr.ribbonLonLat.empty())
                continue;
            QPainterPath ribbon;
            QPointF lastPt;
            bool hasAny = false;
            bool segOpen = false;
            const std::size_t nPts = tr.ribbonLonLat.size();
            auto pushSample = [&](float lon, float lat, float elev) {
                float wx, wy, wz, depth;
                mapPos3D(lon, lat, elev, wEase, wx, wy, wz);
                QPointF s;
                if (!project3D(wx, wy, wz, W, H, wEase, s, depth) ||
                    (wEase > 0.55f && depth < -0.15f)) {
                    segOpen = false;
                    return;
                }
                if (!segOpen) {
                    ribbon.moveTo(s);
                    segOpen = true;
                } else {
                    ribbon.lineTo(s);
                }
                lastPt = s;
                hasAny = true;
            };

            if (nPts == 1) {
                pushSample(float(tr.ribbonLonLat[0].x()), float(tr.ribbonLonLat[0].y()), 0.52f);
            } else {
                constexpr int kSub = 12;
                for (std::size_t i = 0; i + 1 < nPts; ++i) {
                    const float lon0 = float(tr.ribbonLonLat[i].x());
                    const float lat0 = float(tr.ribbonLonLat[i].y());
                    const float lon1 = float(tr.ribbonLonLat[i + 1].x());
                    const float lat1 = float(tr.ribbonLonLat[i + 1].y());
                    float dlon = lon1 - lon0;
                    if (wEase > 0.45f) {
                        if (dlon > 1.0f) dlon -= 2.0f;
                        if (dlon < -1.0f) dlon += 2.0f;
                    }
                    const int s0 = (i == 0) ? 0 : 1;
                    for (int s = s0; s <= kSub; ++s) {
                        const float u = float(s) / float(kSub);
                        float lon = lon0 + dlon * u;
                        if (lon > 1.0f) lon -= 2.0f;
                        if (lon < -1.0f) lon += 2.0f;
                        const float lat = lat0 + (lat1 - lat0) * u;
                        const float arcLift = 0.52f + 0.14f * std::sin(u * 3.14159265f);
                        pushSample(lon, lat, arcLift);
                    }
                }
            }
            if (hasAny) {
                p->setBrush(Qt::NoBrush);
                p->setPen(QPen(QColor(tr.color.red(), tr.color.green(), tr.color.blue(), 195), 2.2));
                p->drawPath(ribbon);
                // Beacon orb at synchronized cursor
                p->setPen(QPen(QColor(QStringLiteral("#FFFFFF")), 1.4));
                p->setBrush(tr.color);
                p->drawEllipse(lastPt, 5.2, 5.2);
            }
        }
    }

    // 4. Domain anchors & hovered concept star
    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(9);
    p->setFont(mono);

    if (m_showDomainLabels) {
        for (const auto &dom : m_domains) {
            float wx, wy, wz, depth;
            mapPos3D(dom.lon, dom.lat, 0.34f, wEase, wx, wy, wz);
            QPointF s;
            if (!project3D(wx, wy, wz, W, H, wEase, s, depth))
                continue;
            if (wEase > 0.55f && depth < -0.05f)
                continue;
            p->setPen(QColor(dom.color.red(), dom.color.green(), dom.color.blue(), 195));
            p->drawText(QRectF(s.x() - 64, s.y() - 8, 128, 16), Qt::AlignCenter, dom.name);
        }
    }

    if (m_hoverConceptId >= 0 && m_hoverConceptId < static_cast<int>(m_concepts.size())) {
        const auto &c = m_concepts[static_cast<std::size_t>(m_hoverConceptId)];
        float wx, wy, wz, depth;
        mapPos3D(c.lon, c.lat, c.canopyH + 0.08f, wEase, wx, wy, wz);
        QPointF s;
        if (project3D(wx, wy, wz, W, H, wEase, s, depth)) {
            p->setPen(QPen(QColor(QStringLiteral("#FDE68A")), 1.6));
            p->setBrush(QColor(245, 158, 11, 140));
            p->drawEllipse(s, 6.5, 6.5);
            p->setPen(QColor(QStringLiteral("#FFFFFF")));
            p->drawText(QRectF(s.x() + 10, s.y() - 9, 180, 18), Qt::AlignLeft | Qt::AlignVCenter, c.name);
        }
    }

    // 5. Interactive Shared Xenobrane Sculpt Pins (+beta gold excitation / -beta rose ablation)
    for (auto &pin : m_pins) {
        pin.visible = false;
        float bwx, bwy, bwz, bdepth;
        float hwx, hwy, hwz, hdepth;
        mapPos3D(pin.lon, pin.lat, 0.25f, wEase, bwx, bwy, bwz);
        mapPos3D(pin.lon, pin.lat, 0.25f + float(pin.deltaBeta) * 0.34f, wEase, hwx, hwy, hwz);
        QPointF baseScr, topScr;
        if (!project3D(bwx, bwy, bwz, W, H, wEase, baseScr, bdepth) ||
            !project3D(hwx, hwy, hwz, W, H, wEase, topScr, hdepth)) {
            continue;
        }
        if (wEase > 0.55f && bdepth < -0.2f)
            continue;

        pin.handleScr = topScr;
        pin.visible = true;
        const QColor pCol = pin.deltaBeta >= 0.0 ? QColor(QStringLiteral("#F59E0B"))
                                                 : QColor(QStringLiteral("#F43F5E"));
        p->setPen(QPen(pCol, 2.2));
        p->drawLine(baseScr, topScr);
        p->setPen(QPen(QColor(QStringLiteral("#FFFFFF")), 1.4));
        p->setBrush(pCol);
        p->drawEllipse(topScr, 6.0, 6.0);

        const QString lbl = QStringLiteral("%1 (%2%3)")
                                .arg(pin.label)
                                .arg(pin.deltaBeta >= 0.0 ? QStringLiteral("+") : QString())
                                .arg(pin.deltaBeta, 0, 'f', 1);
        const int tw = p->fontMetrics().horizontalAdvance(lbl) + 10;
        const QRectF pill(topScr.x() + 9, topScr.y() - 9, tw, 18);
        p->setPen(QPen(pCol, 1.0));
        p->setBrush(QColor(9, 13, 24, 215));
        p->drawRoundedRect(pill, 4, 4);
        p->setPen(QColor(QStringLiteral("#FFFFFF")));
        p->drawText(pill, Qt::AlignCenter, lbl);
    }

    // 6. Top HUD status line
    QFont hudFont(QStringLiteral("monospace"));
    hudFont.setPixelSize(10);
    hudFont.setBold(true);
    p->setFont(hudFont);
    QString modeTag = tr("OVERLAY ALL");
    if (m_compareMode == QLatin1String("diff"))
        modeTag = tr("DUAL-BRANE DIFF: %1 − %2").arg(displayNameForModelId(m_modelA),
                                                     displayNameForModelId(m_modelB));
    else if (m_compareMode == QLatin1String("consensus_delta"))
        modeTag = tr("CONSENSUS DELTA: %1 − XENOBRANE").arg(displayNameForModelId(m_modelA));

    p->setPen(QColor(QStringLiteral("#FDE68A")));
    p->drawText(QRectF(12, 8, W - 24, 18), Qt::AlignLeft | Qt::AlignVCenter,
                QStringLiteral("%1 · %2 · DEPTH %3%")
                    .arg(m_bundleName, modeTag)
                    .arg(int(std::round(m_depthFrac * 100.0))));

    if (!m_hoverText.isEmpty()) {
        p->setFont(mono);
        p->setPen(QColor(QStringLiteral("#CBD5E1")));
        p->drawText(QRectF(12, H - 22, W - 24, 16), Qt::AlignLeft | Qt::AlignVCenter, m_hoverText);
    }
}

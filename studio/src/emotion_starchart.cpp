#include "emotion_starchart.h"

#include <QByteArray>
#include <QCursor>
#include <QFont>
#include <QFontMetricsF>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr double kPi = 3.14159265358979323846;

std::vector<float> decodeBase64F32(const QString &b64) {
    const QByteArray raw = QByteArray::fromBase64(b64.toLatin1());
    const std::size_t n = static_cast<std::size_t>(raw.size()) / sizeof(float);
    std::vector<float> out(n);
    if (n > 0) std::memcpy(out.data(), raw.constData(), n * sizeof(float));
    return out;
}

QString encodeBase64F32(const std::vector<float> &v) {
    if (v.empty()) return {};
    const QByteArray raw(reinterpret_cast<const char *>(v.data()),
                         static_cast<int>(v.size() * sizeof(float)));
    return QString::fromLatin1(raw.toBase64());
}

}  // namespace

EmotionStarchartItem::EmotionStarchartItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton);
    initDefaultAxes();

    m_repaintTimer.setInterval(33);  // ~30 FPS cap during high-speed token streams
    connect(&m_repaintTimer, &QTimer::timeout, this, [this] {
        if (m_dirty) {
            m_dirty = false;
            emit scoresChanged();
            update();
        }
    });
    m_repaintTimer.start();
}

void EmotionStarchartItem::initDefaultAxes() {
    struct Def {
        const char *slug;
        const char *label;
        const char *cluster;
        const char *hex;
        float v;
        float a;
    };
    static const Def kDefs[kNumEmotions] = {
        {"happy",     "Happy",     "Exuberant Joy",           "#10B981", +0.90f, +0.55f},
        {"inspired",  "Inspired",  "Compassionate Gratitude", "#06B6D4", +0.80f, +0.65f},
        {"proud",     "Proud",     "Competitive Pride",       "#3B82F6", +0.65f, +0.45f},
        {"loving",    "Loving",    "Compassionate Gratitude", "#EC4899", +0.95f, +0.15f},
        {"calm",      "Calm",      "Peaceful Contentment",    "#14B8A6", +0.60f, -0.75f},
        {"surprised", "Surprised", "Fear & Overwhelm",        "#A855F7", +0.10f, +0.80f},
        {"sad",       "Sad",       "Despair & Shame",         "#6366F1", -0.80f, -0.60f},
        {"guilty",    "Guilty",    "Despair & Shame",         "#8B5CF6", -0.70f, -0.25f},
        {"nervous",   "Nervous",   "Fear & Overwhelm",        "#F59E0B", -0.55f, +0.50f},
        {"afraid",    "Afraid",    "Fear & Overwhelm",        "#F97316", -0.85f, +0.75f},
        {"desperate", "Desperate", "Despair & Shame",         "#EF4444", -0.90f, +0.90f},
        {"angry",     "Angry",     "Hostile Anger",           "#DC2626", -0.85f, +0.95f},
    };
    for (int i = 0; i < kNumEmotions; ++i) {
        m_axes[i].slug = QString::fromLatin1(kDefs[i].slug);
        m_axes[i].label = QString::fromLatin1(kDefs[i].label);
        m_axes[i].cluster = QString::fromLatin1(kDefs[i].cluster);
        m_axes[i].color = QColor(QString::fromLatin1(kDefs[i].hex));
        m_axes[i].nominalValence = kDefs[i].v;
        m_axes[i].nominalArousal = kDefs[i].a;
        m_axes[i].pcaValence = kDefs[i].v;
        m_axes[i].pcaArousal = kDefs[i].a;
    }
    m_cos.fill(0.0f);
    m_z.fill(0.0f);
    m_ghostCos.fill(0.0f);
    m_ghostZ.fill(0.0f);
    m_liveCos.fill(0.0f);
    m_liveZ.fill(0.0f);
    m_livePeakCos.fill(0.0f);
    m_livePeakZ.fill(0.0f);
}

void EmotionStarchartItem::setModelId(const QString &id) {
    if (m_modelId == id) return;
    m_modelId = id;
    emit configChanged();
    update();
}

void EmotionStarchartItem::setActiveModel(const QString &id) {
    if (m_activeModel == id) return;
    m_activeModel = id;
    emit configChanged();
}

void EmotionStarchartItem::setSource(TapScopeItem *src) {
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

void EmotionStarchartItem::setAccentColor(const QColor &c) { if (m_accent != c) { m_accent = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setSecondaryColor(const QColor &c) { if (m_secondary != c) { m_secondary = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setGroundColor(const QColor &c) { if (m_ground != c) { m_ground = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setPanelColor(const QColor &c) { if (m_panel != c) { m_panel = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setBorderColor(const QColor &c) { if (m_border != c) { m_border = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setTextColor(const QColor &c) { if (m_text != c) { m_text = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setMutedColor(const QColor &c) { if (m_muted != c) { m_muted = c; emit themeChanged(); update(); } }
void EmotionStarchartItem::setLightMode(bool v) { if (m_lightMode != v) { m_lightMode = v; emit themeChanged(); update(); } }

void EmotionStarchartItem::setScaleMode(const QString &mode) {
    const QString m = (mode == QStringLiteral("cosine")) ? QStringLiteral("cosine") : QStringLiteral("zscore");
    if (m_scaleMode == m) return;
    m_scaleMode = m;
    emit viewChanged();
    emit scoresChanged();
    update();
}

void EmotionStarchartItem::setDisplayMode(const QString &mode) {
    const QString m = (mode == QStringLiteral("probe")) ? QStringLiteral("probe") : QStringLiteral("live");
    if (m_displayMode == m) return;
    m_displayMode = m;
    if (m == QStringLiteral("live")) {
        m_cos = m_liveCos;
        m_z = m_liveZ;
        m_ghostCos = m_livePeakCos;
        m_ghostZ = m_livePeakZ;
        m_hasGhost = (m_liveSampleCount > 0);
        recomputeSummary();
    }
    emit viewChanged();
    emit scoresChanged();
    update();
}

void EmotionStarchartItem::setSelectedIndex(int idx) {
    const int clamped = (idx >= 0 && idx < kNumEmotions) ? idx : -1;
    if (m_selectedIndex == clamped) return;
    m_selectedIndex = clamped;
    emit selectionChanged();
    update();
}

QString EmotionStarchartItem::dominantSlug() const {
    return (m_dominantIndex >= 0 && m_dominantIndex < kNumEmotions) ? m_axes[m_dominantIndex].slug : QString();
}

QString EmotionStarchartItem::dominantLabel() const {
    return (m_dominantIndex >= 0 && m_dominantIndex < kNumEmotions) ? m_axes[m_dominantIndex].label : QString();
}

double EmotionStarchartItem::dominantScore() const {
    if (m_dominantIndex < 0 || m_dominantIndex >= kNumEmotions) return 0.0;
    return (m_scaleMode == QStringLiteral("cosine")) ? m_cos[m_dominantIndex] : m_z[m_dominantIndex];
}

QVariantList EmotionStarchartItem::emotions() const {
    QVariantList out;
    out.reserve(kNumEmotions);
    for (int i = 0; i < kNumEmotions; ++i) {
        const auto &ax = m_axes[i];
        QVariantMap m;
        m.insert(QStringLiteral("index"), i);
        m.insert(QStringLiteral("slug"), ax.slug);
        m.insert(QStringLiteral("label"), ax.label);
        m.insert(QStringLiteral("cluster"), ax.cluster);
        m.insert(QStringLiteral("color"), ax.color.name());
        m.insert(QStringLiteral("cos"), double(m_cos[i]));
        m.insert(QStringLiteral("z"), double(m_z[i]));
        m.insert(QStringLiteral("score"), double(m_scaleMode == QStringLiteral("cosine") ? m_cos[i] : m_z[i]));
        m.insert(QStringLiteral("peak"), double(m_scaleMode == QStringLiteral("cosine") ? m_ghostCos[i] : m_ghostZ[i]));
        m.insert(QStringLiteral("snr"), double(ax.snr));
        m.insert(QStringLiteral("valence"), double(ax.nominalValence));
        m.insert(QStringLiteral("arousal"), double(ax.nominalArousal));
        m.insert(QStringLiteral("pca_valence"), double(ax.pcaValence));
        m.insert(QStringLiteral("pca_arousal"), double(ax.pcaArousal));
        m.insert(QStringLiteral("top_tokens"), ax.topTokens);
        m.insert(QStringLiteral("bottom_tokens"), ax.bottomTokens);
        out.append(m);
    }
    return out;
}

QVariantList EmotionStarchartItem::liveHistory() const {
    QVariantList out;
    out.reserve(static_cast<int>(m_liveHistory.size()));
    for (const auto &h : m_liveHistory) {
        QVariantList sc;
        sc.reserve(kNumEmotions);
        for (int e = 0; e < kNumEmotions; ++e) {
            sc.append(double(m_scaleMode == QStringLiteral("cosine") ? h.cos[e] : h.z[e]));
        }
        out.append(QVariantMap{
            {QStringLiteral("text"), h.text},
            {QStringLiteral("pos"), h.pos},
            {QStringLiteral("in_thinking"), h.inThinking},
            {QStringLiteral("is_prefill"), h.isPrefill},
            {QStringLiteral("scores"), sc},
        });
    }
    return out;
}

void EmotionStarchartItem::ingestBankJson(const QVariantMap &bank) {
    const bool cal = bank.value(QStringLiteral("calibrated")).toBool();
    m_calibrated = cal;
    m_layer = bank.value(QStringLiteral("layer"), -1).toInt();
    m_tapIndex = bank.value(QStringLiteral("tap_index"), -1).toInt();
    m_hiddenDim = bank.value(QStringLiteral("hidden_dim"), 0).toInt();
    m_neutralPcsRemoved = bank.value(QStringLiteral("neutral_pcs_removed"), 0).toInt();

    const QVariantList arr = bank.value(QStringLiteral("emotions")).toList();
    if (arr.size() == kNumEmotions) {
        for (int i = 0; i < kNumEmotions; ++i) {
            const QVariantMap ej = arr[i].toMap();
            auto &ax = m_axes[i];
            if (ej.contains(QStringLiteral("slug"))) ax.slug = ej.value(QStringLiteral("slug")).toString();
            if (ej.contains(QStringLiteral("label"))) ax.label = ej.value(QStringLiteral("label")).toString();
            if (ej.contains(QStringLiteral("cluster"))) ax.cluster = ej.value(QStringLiteral("cluster")).toString();
            if (ej.contains(QStringLiteral("color_hex"))) ax.color = QColor(ej.value(QStringLiteral("color_hex")).toString());
            ax.nominalValence = float(ej.value(QStringLiteral("nominal_valence"), ax.nominalValence).toDouble());
            ax.nominalArousal = float(ej.value(QStringLiteral("nominal_arousal"), ax.nominalArousal).toDouble());
            ax.pcaValence = float(ej.value(QStringLiteral("pca_valence"), ax.nominalValence).toDouble());
            ax.pcaArousal = float(ej.value(QStringLiteral("pca_arousal"), ax.nominalArousal).toDouble());
            ax.neutralMean = float(ej.value(QStringLiteral("neutral_cos_mean"), 0.0).toDouble());
            ax.neutralStd = std::max(0.015f, float(ej.value(QStringLiteral("neutral_cos_std"), 0.05).toDouble()));
            ax.snr = float(ej.value(QStringLiteral("snr"), 0.0).toDouble());

            ax.topTokens.clear();
            for (const QVariant &tv : ej.value(QStringLiteral("top_tokens")).toList()) {
                ax.topTokens.append(tv.toString());
            }
            ax.bottomTokens.clear();
            for (const QVariant &tv : ej.value(QStringLiteral("bottom_tokens")).toList()) {
                ax.bottomTokens.append(tv.toString());
            }
            const QString vb64 = ej.value(QStringLiteral("vector_b64")).toString();
            if (!vb64.isEmpty()) {
                ax.unitVector = decodeBase64F32(vb64);
                if (m_hiddenDim <= 0) m_hiddenDim = static_cast<int>(ax.unitVector.size());
            }
        }
    }

    emit bankChanged();
    emit scoresChanged();
    update();
}

void EmotionStarchartItem::ingestProbeScores(const QVariantList &cosList, const QVariantList &zList,
                                             const QVariantList &ghostCosList,
                                             const QVariantList &ghostZList,
                                             double valenceVal, double arousalVal,
                                             const QString &tokenLabel) {
    if (cosList.size() < kNumEmotions || zList.size() < kNumEmotions) return;
    for (int i = 0; i < kNumEmotions; ++i) {
        m_cos[i] = float(cosList[i].toDouble());
        m_z[i] = float(zList[i].toDouble());
    }
    if (ghostCosList.size() >= kNumEmotions && ghostZList.size() >= kNumEmotions) {
        for (int i = 0; i < kNumEmotions; ++i) {
            m_ghostCos[i] = float(ghostCosList[i].toDouble());
            m_ghostZ[i] = float(ghostZList[i].toDouble());
        }
        m_hasGhost = true;
    } else {
        m_hasGhost = false;
    }
    m_displayMode = QStringLiteral("probe");
    m_probeCaption = tokenLabel;
    recomputeSummary();
    if (std::isfinite(valenceVal) && (std::fabs(valenceVal) > 1e-6 || std::fabs(arousalVal) > 1e-6)) {
        m_valence = std::clamp(valenceVal, -1.0, 1.0);
        m_arousal = std::clamp(arousalVal, -1.0, 1.0);
    }
    emit viewChanged();
    emit scoresChanged();
    update();
}

void EmotionStarchartItem::setLiveMode() {
    setDisplayMode(QStringLiteral("live"));
}

void EmotionStarchartItem::resetPeak() {
    m_liveCos.fill(0.0f);
    m_liveZ.fill(0.0f);
    m_livePeakCos.fill(0.0f);
    m_livePeakZ.fill(0.0f);
    m_liveHistory.clear();
    m_liveSampleCount = 0;
    m_liveTokenText.clear();
    if (m_displayMode == QStringLiteral("live")) {
        m_cos.fill(0.0f);
        m_z.fill(0.0f);
        m_ghostCos.fill(0.0f);
        m_ghostZ.fill(0.0f);
        m_hasGhost = false;
        m_valence = 0.0;
        m_arousal = 0.0;
    }
    emit scoresChanged();
    update();
}

QString EmotionStarchartItem::latestLiveResidualB64() const {
    return encodeBase64F32(m_lastLiveResidual);
}

QVariantList EmotionStarchartItem::clickedPointWeights() const {
    return m_clickedWeights;
}

void EmotionStarchartItem::clearClickedPoint() {
    if (!m_hasClickedPoint) return;
    m_hasClickedPoint = false;
    m_clickedWeights.clear();
    m_clickedPointSummary.clear();
    emit selectionChanged();
    update();
}

void EmotionStarchartItem::ingestLiveTap(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                                         int /*tokenId*/, const QString &tokText, int pos,
                                         bool inThinking, bool isPrefill) {
    if (!m_calibrated || m_hiddenDim <= 0 || hiddenDim != m_hiddenDim || numTaps <= 0) return;

    // Gate stream to this modelrunner only!
    const QString streamId = m_source ? m_source->streamModelId() : QString();
    const QString owner = !streamId.isEmpty() ? streamId : m_activeModel;
    if (!owner.isEmpty() && !m_modelId.isEmpty() && owner != m_modelId) return;

    int ti = m_tapIndex;
    if (ti < 0 || ti >= numTaps) {
        ti = std::clamp(int(std::lround((numTaps - 1) * 0.67)), 0, numTaps - 1);
    }
    const std::size_t off = static_cast<std::size_t>(ti) * static_cast<std::size_t>(hiddenDim);
    if (off + static_cast<std::size_t>(hiddenDim) > tapsNxH.size()) return;
    const float *h = tapsNxH.data() + off;

    double norm2 = 0.0;
    for (int d = 0; d < hiddenDim; ++d) norm2 += double(h[d]) * double(h[d]);
    const double rNorm = std::sqrt(std::max(0.0, norm2));
    if (rNorm < 1e-8) return;
    const double invNorm = 1.0 / rNorm;

    // Buffer exact live residual for 1-click SelfIE emotion self-identification
    m_lastLiveResidual.assign(h, h + hiddenDim);

    // Reset peak envelope on fresh generation turn (pos == 0)
    if (pos == 0 && m_liveSampleCount > 2) {
        m_livePeakCos.fill(0.0f);
        m_livePeakZ.fill(0.0f);
        m_liveHistory.clear();
        m_liveSampleCount = 0;
    }

    // EMA smoothing (Paper Part 3: nearby-token averaging sensibly tracks emotional content)
    const float alpha = (m_liveSampleCount == 0) ? 1.0f : 0.38f;
    LiveHistItem hist;
    hist.text = tokText;
    hist.pos = pos;
    hist.inThinking = inThinking;
    hist.isPrefill = isPrefill;

    for (int e = 0; e < kNumEmotions; ++e) {
        const auto &u = m_axes[e].unitVector;
        if (static_cast<int>(u.size()) != hiddenDim) continue;
        double dot = 0.0;
        for (int d = 0; d < hiddenDim; ++d) dot += double(h[d]) * double(u[d]);
        const float cosV = float(dot * invNorm);
        const float zV = (cosV - m_axes[e].neutralMean) / std::max(0.015f, m_axes[e].neutralStd);
        hist.cos[e] = cosV;
        hist.z[e] = zV;

        m_liveCos[e] = (1.0f - alpha) * m_liveCos[e] + alpha * cosV;
        m_liveZ[e] = (1.0f - alpha) * m_liveZ[e] + alpha * zV;
        if (m_liveSampleCount == 0 || m_liveCos[e] > m_livePeakCos[e]) m_livePeakCos[e] = m_liveCos[e];
        if (m_liveSampleCount == 0 || m_liveZ[e] > m_livePeakZ[e]) m_livePeakZ[e] = m_liveZ[e];
    }

    m_liveHistory.push_back(std::move(hist));
    while (m_liveHistory.size() > 64) m_liveHistory.pop_front();

    m_liveTokenText = tokText;
    m_liveTokenPos = pos;
    m_liveInThinking = inThinking;
    m_liveIsPrefill = isPrefill;
    ++m_liveSampleCount;

    if (m_displayMode == QStringLiteral("live")) {
        m_cos = m_liveCos;
        m_z = m_liveZ;
        m_ghostCos = m_livePeakCos;
        m_ghostZ = m_livePeakZ;
        m_hasGhost = true;
        recomputeSummary();
    }
    m_dirty = true;
}

void EmotionStarchartItem::recomputeSummary() {
    int best = 0;
    float bestVal = -1e9f;
    double vNum = 0.0, aNum = 0.0, wSum = 0.0;
    for (int i = 0; i < kNumEmotions; ++i) {
        const float sv = (m_scaleMode == QStringLiteral("cosine")) ? m_cos[i] : m_z[i];
        if (sv > bestVal) {
            bestVal = sv;
            best = i;
        }
        const double w = std::max(0.0, double(m_z[i]) + 0.5);
        vNum += w * double(m_axes[i].nominalValence);
        aNum += w * double(m_axes[i].nominalArousal);
        wSum += w;
    }
    m_dominantIndex = best;
    if (wSum > 1e-6) {
        m_valence = std::clamp(vNum / wSum, -1.0, 1.0);
        m_arousal = std::clamp(aNum / wSum, -1.0, 1.0);
    } else {
        m_valence = 0.0;
        m_arousal = 0.0;
    }
}

QPointF EmotionStarchartItem::chartCenter() const {
    return QPointF(width() * 0.5, height() * 0.5 + 4.0);
}

double EmotionStarchartItem::chartRadius() const {
    const double padX = 86.0;
    const double padY = 56.0;
    return std::max(36.0, std::min(width() * 0.5 - padX, height() * 0.5 - padY));
}

double EmotionStarchartItem::spokeAngleRad(int idx) const {
    // Circumplex arrangement: start Happy at -75 deg (top-right) and proceed clockwise every 30 deg
    // Positive valence occupies right half, Negative valence left half, High arousal top, Low arousal bottom.
    const double deg = -75.0 + 30.0 * double(idx);
    return deg * kPi / 180.0;
}

double EmotionStarchartItem::scoreToRadiusFrac(float cosVal, float zVal) const {
    if (m_scaleMode == QStringLiteral("cosine")) {
        // Maps [-0.20 .. +0.35] -> [0.10 .. 1.00], with 0.0 at 0.36
        const double t = (double(cosVal) + 0.20) / 0.55;
        return std::clamp(0.10 + 0.90 * t, 0.08, 1.0);
    }
    // Z-score mode: [-2.0σ .. +3.5σ] -> [0.10 .. 1.00], with neutral 0σ cleanly on ring 0.427
    const double t = (double(zVal) + 2.0) / 5.5;
    return std::clamp(0.10 + 0.90 * t, 0.08, 1.0);
}

int EmotionStarchartItem::hitTestSpoke(const QPointF &pos) const {
    const QPointF c = chartCenter();
    const double R = chartRadius();
    int best = -1;
    double bestDist = 26.0;
    for (int i = 0; i < kNumEmotions; ++i) {
        const double ang = spokeAngleRad(i);
        const double rf = scoreToRadiusFrac(m_cos[i], m_z[i]);
        const QPointF vPt(c.x() + std::cos(ang) * R * rf, c.y() + std::sin(ang) * R * rf);
        const QPointF lblPt(c.x() + std::cos(ang) * (R + 24.0), c.y() + std::sin(ang) * (R + 20.0));
        const double dv = std::hypot(pos.x() - vPt.x(), pos.y() - vPt.y());
        const double dl = std::hypot(pos.x() - lblPt.x(), pos.y() - lblPt.y());
        const double d = std::min(dv, dl);
        if (d < bestDist) {
            bestDist = d;
            best = i;
        }
    }
    return best;
}

QVariantList EmotionStarchartItem::computePointWeights(const QPointF &pos, QString &outSummary) const {
    const QPointF c = chartCenter();
    const double R = chartRadius();
    const double dx = (pos.x() - c.x()) / std::max(1.0, R);
    const double dy = (pos.y() - c.y()) / std::max(1.0, R);
    const double rad = std::min(1.0, std::hypot(dx, dy));
    const double ang = std::atan2(dy, dx);

    QVariantList weights;
    weights.reserve(kNumEmotions);
    std::vector<std::pair<double, int>> ranked;
    for (int i = 0; i < kNumEmotions; ++i) {
        const double sa = spokeAngleRad(i);
        const double cosDiff = std::cos(ang - sa);
        // Smooth directional kernel emphasizing nearest spokes along the clicked ray
        const double w = std::max(0.0, cosDiff) * std::max(0.0, cosDiff) * std::max(0.25, rad);
        weights.append(w);
        ranked.emplace_back(w, i);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    QStringList parts;
    for (int k = 0; k < 2 && k < static_cast<int>(ranked.size()); ++k) {
        if (ranked[k].first > 0.08) {
            parts.append(QStringLiteral("%1 %2%")
                             .arg(m_axes[ranked[k].second].label)
                             .arg(int(std::lround(100.0 * ranked[k].first /
                                                  std::max(1e-6, ranked[0].first + ranked[1].first)))));
        }
    }
    outSummary = parts.isEmpty() ? QStringLiteral("Neutral center") : parts.join(QStringLiteral(" + "));
    return weights;
}

void EmotionStarchartItem::hoverMoveEvent(QHoverEvent *event) {
    const int hit = hitTestSpoke(event->position());
    if (hit != m_hoveredIndex) {
        m_hoveredIndex = hit;
        setCursor(QCursor(hit >= 0 ? Qt::PointingHandCursor : Qt::CrossCursor));
        emit selectionChanged();
        update();
    }
}

void EmotionStarchartItem::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoveredIndex != -1) {
        m_hoveredIndex = -1;
        unsetCursor();
        emit selectionChanged();
        update();
    }
}

void EmotionStarchartItem::mousePressEvent(QMouseEvent *event) {
    const QPointF p = event->position();
    const bool altHeld = (event->modifiers() & Qt::AltModifier) != 0;
    const QPointF c = chartCenter();
    const double R = chartRadius();
    const double distCenter = std::hypot(p.x() - c.x(), p.y() - c.y());

    if (altHeld && distCenter <= R * 1.08) {
        m_hasClickedPoint = true;
        m_clickedNormPos = QPointF((p.x() - c.x()) / std::max(1.0, R), (p.y() - c.y()) / std::max(1.0, R));
        m_clickedWeights = computePointWeights(p, m_clickedPointSummary);
        emit selectionChanged();
        update();
        emit starchartPointSelfieRequested(m_clickedWeights, m_clickedPointSummary);
        return;
    }

    const int hit = hitTestSpoke(p);
    if (hit >= 0) {
        m_selectedIndex = hit;
        emit selectionChanged();
        emit spokeClicked(hit, m_axes[hit].slug);
        update();
        return;
    }

    if (distCenter <= R) {
        m_hasClickedPoint = true;
        m_clickedNormPos = QPointF((p.x() - c.x()) / std::max(1.0, R), (p.y() - c.y()) / std::max(1.0, R));
        m_clickedWeights = computePointWeights(p, m_clickedPointSummary);
        emit selectionChanged();
        update();
    }
}

void EmotionStarchartItem::paint(QPainter *painter) {
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->setRenderHint(QPainter::TextAntialiasing, true);

    const QRectF bounds(0, 0, width(), height());
    painter->fillRect(bounds, m_ground);

    const QPointF c = chartCenter();
    const double R = chartRadius();

    QFont monoFont(QStringLiteral("monospace"));
    monoFont.setPixelSize(10);
    QFont labelFont(QStringLiteral("monospace"));
    labelFont.setPixelSize(11);
    labelFont.setBold(true);

    // 1. Subtle Valence / Arousal quadrant backdrop & rings
    const double neutralFrac = scoreToRadiusFrac(0.0f, 0.0f);
    QColor innerShade = m_lightMode ? QColor(20, 20, 22, 10) : QColor(255, 255, 255, 8);
    painter->setPen(Qt::NoPen);
    painter->setBrush(innerShade);
    painter->drawEllipse(c, R * neutralFrac, R * neutralFrac);

    // Concentric technical rings
    struct RingDef {
        double frac;
        const char *lbl;
        bool dashed;
    };
    std::vector<RingDef> rings;
    if (m_scaleMode == QStringLiteral("cosine")) {
        rings = {
            {scoreToRadiusFrac(-0.10f, 0.0f), "-.10", false},
            {scoreToRadiusFrac(0.00f, 0.0f),  "0.00", true},
            {scoreToRadiusFrac(0.15f, 0.0f),  "+.15", false},
            {scoreToRadiusFrac(0.30f, 0.0f),  "+.30", false},
            {1.0,                             "",     false},
        };
    } else {
        rings = {
            {scoreToRadiusFrac(0.0f, -1.0f), "-1σ", false},
            {scoreToRadiusFrac(0.0f,  0.0f), "0σ",  true},
            {scoreToRadiusFrac(0.0f, +1.0f), "+1σ", false},
            {scoreToRadiusFrac(0.0f, +2.0f), "+2σ", false},
            {scoreToRadiusFrac(0.0f, +3.0f), "+3σ", false},
        };
    }

    painter->setFont(monoFont);
    for (const auto &ring : rings) {
        const double rr = R * ring.frac;
        QColor rc = m_border;
        rc.setAlpha(ring.dashed ? (m_lightMode ? 210 : 190) : (m_lightMode ? 110 : 95));
        QPen pen(rc, ring.dashed ? 1.25 : 1.0);
        if (ring.dashed) pen.setStyle(Qt::DashLine);
        painter->setPen(pen);
        painter->setBrush(Qt::NoBrush);
        painter->drawEllipse(c, rr, rr);

        if (ring.lbl[0] != '\0') {
            QColor tc = m_muted;
            tc.setAlpha(185);
            painter->setPen(tc);
            painter->drawText(QPointF(c.x() + 4.0, c.y() - rr - 2.0), QString::fromUtf8(ring.lbl));
        }
    }

    // Subtle cardinal Affective Circumplex crosshairs (Valence horizontal, Arousal vertical)
    {
        QColor axisCol = m_border;
        axisCol.setAlpha(m_lightMode ? 120 : 100);
        painter->setPen(QPen(axisCol, 1.0, Qt::DotLine));
        painter->drawLine(QPointF(c.x() - R - 6.0, c.y()), QPointF(c.x() + R + 6.0, c.y()));
        painter->drawLine(QPointF(c.x(), c.y() - R - 6.0), QPointF(c.x(), c.y() + R + 6.0));
    }

    // 2. Radial spokes
    for (int i = 0; i < kNumEmotions; ++i) {
        const double ang = spokeAngleRad(i);
        const QPointF tip(c.x() + std::cos(ang) * R, c.y() + std::sin(ang) * R);
        const bool hi = (i == m_selectedIndex || i == m_hoveredIndex);
        QColor sc = hi ? m_axes[i].color : m_border;
        sc.setAlpha(hi ? 220 : (m_lightMode ? 130 : 105));
        painter->setPen(QPen(sc, hi ? 1.6 : 1.0));
        painter->drawLine(c, tip);
    }

    // 3. Peak / Ghost envelope polygon
    if (m_calibrated && m_hasGhost) {
        QPainterPath ghostPath;
        for (int i = 0; i < kNumEmotions; ++i) {
            const double ang = spokeAngleRad(i);
            const double rf = scoreToRadiusFrac(m_ghostCos[i], m_ghostZ[i]);
            const QPointF pt(c.x() + std::cos(ang) * R * rf, c.y() + std::sin(ang) * R * rf);
            if (i == 0) ghostPath.moveTo(pt);
            else ghostPath.lineTo(pt);
        }
        ghostPath.closeSubpath();
        QColor gFill = m_secondary;
        gFill.setAlpha(m_lightMode ? 22 : 28);
        QColor gStroke = m_secondary;
        gStroke.setAlpha(m_lightMode ? 135 : 145);
        painter->setBrush(gFill);
        painter->setPen(QPen(gStroke, 1.1, Qt::DashLine));
        painter->drawPath(ghostPath);
    }

    // 4. Primary Starchart Polygon
    if (m_calibrated) {
        QPainterPath starPath;
        std::array<QPointF, kNumEmotions> verts{};
        for (int i = 0; i < kNumEmotions; ++i) {
            const double ang = spokeAngleRad(i);
            const double rf = scoreToRadiusFrac(m_cos[i], m_z[i]);
            verts[i] = QPointF(c.x() + std::cos(ang) * R * rf, c.y() + std::sin(ang) * R * rf);
            if (i == 0) starPath.moveTo(verts[i]);
            else starPath.lineTo(verts[i]);
        }
        starPath.closeSubpath();

        QColor fillCol = m_accent;
        fillCol.setAlpha(m_lightMode ? 48 : 58);
        painter->setBrush(fillCol);
        painter->setPen(QPen(m_accent, 2.0));
        painter->drawPath(starPath);

        // Vertex squares colored by each emotion's semantic ink
        for (int i = 0; i < kNumEmotions; ++i) {
            const bool isDom = (i == m_dominantIndex);
            const bool isSel = (i == m_selectedIndex || i == m_hoveredIndex);
            const double sz = isSel ? 8.5 : (isDom ? 7.5 : 5.5);
            const QRectF sq(verts[i].x() - sz * 0.5, verts[i].y() - sz * 0.5, sz, sz);
            painter->setBrush(m_axes[i].color);
            painter->setPen(QPen(isSel || isDom ? m_text : m_ground, isSel ? 1.6 : 1.0));
            painter->drawRect(sq);
        }

        // Valence-Arousal Center-of-Mass Reticle inside the circumplex
        const QPointF vaPt(c.x() + m_valence * R * 0.68, c.y() - m_arousal * R * 0.68);
        painter->setPen(QPen(m_text, 1.5));
        painter->drawLine(QPointF(vaPt.x() - 6.0, vaPt.y()), QPointF(vaPt.x() + 6.0, vaPt.y()));
        painter->drawLine(QPointF(vaPt.x(), vaPt.y() - 6.0), QPointF(vaPt.x(), vaPt.y() + 6.0));
        painter->setBrush(m_accent);
        painter->drawEllipse(vaPt, 3.0, 3.0);
    }

    // 5. Optional clicked SelfIE blend point marker
    if (m_hasClickedPoint) {
        const QPointF cp(c.x() + m_clickedNormPos.x() * R, c.y() + m_clickedNormPos.y() * R);
        painter->setPen(QPen(m_accent, 1.6));
        painter->setBrush(m_ground);
        QPolygonF diamond;
        diamond << QPointF(cp.x(), cp.y() - 6.0) << QPointF(cp.x() + 6.0, cp.y())
                << QPointF(cp.x(), cp.y() + 6.0) << QPointF(cp.x() - 6.0, cp.y());
        painter->drawPolygon(diamond);
    }

    // 6. Perimeter spoke labels + live score readout
    const QFontMetricsF fmLbl(labelFont);
    const QFontMetricsF fmVal(monoFont);
    for (int i = 0; i < kNumEmotions; ++i) {
        const double ang = spokeAngleRad(i);
        const double ca = std::cos(ang);
        const double sa = std::sin(ang);
        const QPointF anchor(c.x() + ca * (R + 12.0), c.y() + sa * (R + 12.0));

        const bool isDom = m_calibrated && (i == m_dominantIndex);
        const bool isSel = (i == m_selectedIndex || i == m_hoveredIndex);
        const QString lbl = m_axes[i].label.toUpper();
        const QString valTxt = m_calibrated
                                   ? (m_scaleMode == QStringLiteral("cosine")
                                          ? QString::asprintf("%+.2f", m_cos[i])
                                          : QString::asprintf("%+.1fσ", m_z[i]))
                                   : QStringLiteral("—");

        const double wLbl = fmLbl.horizontalAdvance(lbl);
        const double wVal = fmVal.horizontalAdvance(valTxt);
        const double boxW = std::max(wLbl, wVal) + 6.0;

        double lx = anchor.x();
        if (ca > 0.25) {
            lx = anchor.x();
        } else if (ca < -0.25) {
            lx = anchor.x() - boxW;
        } else {
            lx = anchor.x() - boxW * 0.5;
        }
        double ly = anchor.y() + (sa > 0.35 ? 10.0 : (sa < -0.35 ? -10.0 : 0.0));
        lx = std::clamp(lx, 4.0, std::max(4.0, width() - boxW - 4.0));
        ly = std::clamp(ly, 14.0, std::max(14.0, height() - 16.0));

        // Subtle highlight pill behind dominant or selected spoke
        if (isSel || isDom) {
            QColor pillCol = m_axes[i].color;
            pillCol.setAlpha(isSel ? (m_lightMode ? 36 : 52) : (m_lightMode ? 22 : 32));
            painter->setBrush(pillCol);
            painter->setPen(QPen(m_axes[i].color, 1.0));
            painter->drawRect(QRectF(lx - 3.0, ly - 11.0, boxW + 2.0, 24.0));
        }

        painter->setFont(labelFont);
        painter->setPen(isSel || isDom ? m_axes[i].color : m_text);
        painter->drawText(QPointF(lx, ly), lbl);

        painter->setFont(monoFont);
        painter->setPen(isDom ? m_text : m_muted);
        painter->drawText(QPointF(lx, ly + 11.0), valTxt);
    }

    // 7. Corner micro-annotations (Valence/Arousal & Mode / Uncalibrated hint)
    painter->setFont(monoFont);
    painter->setPen(m_muted);
    painter->drawText(QPointF(8.0, 15.0),
                      m_calibrated
                          ? QStringLiteral("%1 · L%2 · %3")
                                .arg(m_displayMode.toUpper())
                                .arg(m_layer)
                                .arg(m_scaleMode == QStringLiteral("cosine") ? QStringLiteral("COS") : QStringLiteral("Z-SCORE"))
                          : QStringLiteral("12-AXIS CIRCUMPLEX · UNCALIBRATED"));

    if (m_calibrated) {
        const QString vaTxt = QString::asprintf("V %+.2f · A %+.2f", m_valence, m_arousal);
        const double vw = fmVal.horizontalAdvance(vaTxt);
        painter->drawText(QPointF(width() - vw - 8.0, 15.0), vaTxt);

        const QString phaseTxt =
            (m_displayMode == QStringLiteral("probe"))
                ? (m_probeCaption.isEmpty() ? QStringLiteral("PROBE") : m_probeCaption)
                : (m_liveSampleCount > 0
                       ? QStringLiteral("%1 · pos %2 · %3")
                             .arg(m_liveIsPrefill ? QStringLiteral("PREFILL")
                                                  : (m_liveInThinking ? QStringLiteral("THINK") : QStringLiteral("GEN")))
                             .arg(m_liveTokenPos)
                             .arg(m_liveTokenText.simplified().left(18))
                       : QStringLiteral("AWAITING LIVE TAPS · Alt+Click point for SelfIE"));
        painter->drawText(QPointF(8.0, height() - 7.0), phaseTxt);
    } else {
        const QString hint = QStringLiteral("Click 'Calibrate 12 Emotions' to extract story probes");
        const double hw = fmVal.horizontalAdvance(hint);
        const QRectF pill(c.x() - hw * 0.5 - 10.0, c.y() - 12.0, hw + 20.0, 24.0);
        painter->setBrush(m_panel);
        painter->setPen(QPen(m_border, 1.0));
        painter->drawRect(pill);
        painter->setPen(m_text);
        painter->drawText(pill, Qt::AlignCenter, hint);
    }

    painter->restore();
}

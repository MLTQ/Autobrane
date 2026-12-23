#include "space_viewer.h"
#include "tap_scope.h"

#include <QFile>
#include <QFileInfo>
#include <QFontMetrics>
#include <QHash>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocale>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QRadialGradient>
#include <QVariantMap>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Rgb {
    std::uint8_t r, g, b;
};

inline std::uint32_t packRgb(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    return (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
}

inline std::uint32_t parseHexRgb(const char *hex) {
    QColor c(hex);
    return packRgb(std::uint8_t(c.red()), std::uint8_t(c.green()), std::uint8_t(c.blue()));
}

// Perceptually uniform color ramps for category and norm visualizations
inline std::uint32_t lerpStops(double t, const std::vector<Rgb> &stops) {
    t = std::clamp(t, 0.0, 1.0);
    const double scaled = t * double(stops.size() - 1);
    const int i0 = std::clamp(int(scaled), 0, int(stops.size()) - 2);
    const double f = scaled - double(i0);
    const Rgb &a = stops[static_cast<std::size_t>(i0)];
    const Rgb &b = stops[static_cast<std::size_t>(i0 + 1)];
    return packRgb(
        std::uint8_t(std::clamp(int(a.r + (b.r - a.r) * f + 0.5), 0, 255)),
        std::uint8_t(std::clamp(int(a.g + (b.g - a.g) * f + 0.5), 0, 255)),
        std::uint8_t(std::clamp(int(a.b + (b.b - a.b) * f + 0.5), 0, 255)));
}

inline std::uint32_t viridisRgb(double t) {
    static const std::vector<Rgb> s = {
        {68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}
    };
    return lerpStops(t, s);
}

inline std::uint32_t magmaRgb(double t) {
    static const std::vector<Rgb> s = {
        {10, 8, 22}, {81, 18, 124}, {183, 55, 121}, {251, 136, 97}, {252, 253, 191}
    };
    return lerpStops(t, s);
}

inline QColor posColor(double f, const QColor &accent = QColor("#cf3c4e")) {
    const QColor c0 = accent.darker(118);
    const QColor c1 = accent.lighter(115);
    const std::vector<Rgb> s = {
        {std::uint8_t(c0.red()), std::uint8_t(c0.green()), std::uint8_t(c0.blue())},
        {std::uint8_t(c1.red()), std::uint8_t(c1.green()), std::uint8_t(c1.blue())},
        {242, 134, 118},
        {245, 174, 96},
        {255, 226, 142}
    };
    const std::uint32_t rgb = lerpStops(f, s);
    return QColor((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff);
}

inline QColor depthColor(double f, const QColor &accent = QColor("#cf3c4e")) {
    const QColor c0 = accent;
    const std::vector<Rgb> s = {
        {std::uint8_t(c0.red()), std::uint8_t(c0.green()), std::uint8_t(c0.blue())},
        {234, 98, 118},
        {242, 146, 86},
        {250, 212, 126}
    };
    const std::uint32_t rgb = lerpStops(f, s);
    return QColor((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff);
}

inline QString categoryHex(const QString &cat) {
    if (cat == "english/latin") return "#8fa3b8";
    if (cat == "latin (accented)") return "#6fc2c9";
    if (cat == "code/markup") return "#e3c14a";
    if (cat == "digits") return "#ffffff";
    if (cat == "punctuation/symbol") return "#b88ae6";
    if (cat == "whitespace") return "#5a5a5a";
    if (cat == "cjk") return "#e8594f";
    if (cat == "japanese") return "#f28cb1";
    if (cat == "korean") return "#f0a04b";
    if (cat == "cyrillic") return "#5fbf6a";
    if (cat == "arabic") return "#3f8fe0";
    if (cat == "hebrew") return "#2f6fb0";
    if (cat == "greek") return "#a1d99b";
    if (cat == "thai") return "#c77d4a";
    if (cat == "indic") return "#d6a3ff";
    if (cat == "other script") return "#9e9e6e";
    if (cat == "byte fragment") return "#ff3d7f";
    if (cat == "special") return "#ffffff";
    if (cat == "padding") return "#333333";
    return "#999999";
}

inline QString cleanTokDisplay(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    if (out.isEmpty()) return "(empty)";
    return out;
}

inline QColor xiStatusColor(const QString &status) {
    const QString st = status.trimmed().toLower();
    if (st == QLatin1String("xeno")) return QColor(QStringLiteral("#C084FC"));
    if (st == QLatin1String("verified")) return QColor(QStringLiteral("#34D399"));
    return QColor(QStringLiteral("#F59E0B"));
}

inline int xiStatusRank(const QString &status) {
    const QString st = status.trimmed().toLower();
    if (st == QLatin1String("xeno")) return 3;
    if (st == QLatin1String("verified")) return 2;
    if (st == QLatin1String("candidate")) return 1;
    return 0;
}

inline std::string normalizeTokKey(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    std::string low(sv);
    for (char &c : low) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return low;
}

inline float smoothstepf(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Fast integer alpha-over blend onto premultiplied ARGB32 pixel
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

}  // namespace

struct SpaceViewerItem::SpaceBundle {
    std::uint32_t n = 0;
    std::uint32_t kNn = 0;
    std::vector<float> a3;       // [N * 3]
    std::vector<float> a3l;      // [N * 3]
    std::vector<float> a2;       // [N * 2]
    std::vector<std::uint8_t> cat;
    std::vector<float> norm;
    std::vector<float> iso;
    std::vector<std::uint8_t> fidA3;
    std::vector<std::uint8_t> fidA3L;
    std::vector<std::uint8_t> fidA2;
    std::vector<std::uint32_t> nnIds;     // [N * kNn]
    std::vector<std::uint16_t> nnSimU16;  // [N * kNn]
    std::vector<std::uint16_t> regionOf;
    std::vector<std::uint32_t> tokOffs;   // [N + 1]
    std::string tokBlob;

    QString spaceDesc;
    QStringList categories;
    std::vector<std::uint32_t> catRgb;
    std::vector<int> catCounts;
    float lnLo = -1.0f;
    float lnHi = 1.0f;

    struct RegionViewPos {
        float x = 0.f, y = 0.f, z = 0.f, spread = 1.f;
    };
    struct RegionInfo {
        int id = 0;
        int size = 0;
        float coherence = 0.f;
        QString label;
        RegionViewPos posA3, posA3L, posA2;
    };
    std::vector<RegionInfo> regions;

    QString tokenAt(int id) const {
        if (id < 0 || std::uint32_t(id) >= n) return {};
        const std::uint32_t a = tokOffs[static_cast<std::size_t>(id)];
        const std::uint32_t b = tokOffs[static_cast<std::size_t>(id) + 1];
        if (b < a || b > tokBlob.size()) return {};
        return QString::fromUtf8(tokBlob.data() + a, int(b - a));
    }

    std::string_view tokenView(int id) const {
        if (id < 0 || std::uint32_t(id) >= n) return {};
        const std::uint32_t a = tokOffs[static_cast<std::size_t>(id)];
        const std::uint32_t b = tokOffs[static_cast<std::size_t>(id) + 1];
        if (b < a || b > tokBlob.size()) return {};
        return std::string_view(tokBlob.data() + a, b - a);
    }
};

SpaceViewerItem::SpaceViewerItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setOpaquePainting(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);

    m_timer.setInterval(33);  // ~30 FPS when animating; 0% CPU when idle
    connect(&m_timer, &QTimer::timeout, this, &SpaceViewerItem::tickAnimation);
    m_timer.start();
}

SpaceViewerItem::~SpaceViewerItem() = default;

QString SpaceViewerItem::selectedToken() const {
    return (m_bundle && m_focusId >= 0) ? m_bundle->tokenAt(m_focusId) : QString{};
}

int SpaceViewerItem::tokenCount() const {
    return m_bundle ? int(m_bundle->n) : 0;
}

void SpaceViewerItem::setSource(TapScopeItem *src) {
    if (m_source.data() == src) return;
    if (m_source) disconnect(m_source, &TapScopeItem::traceChanged, this, nullptr);
    m_source = src;
    m_lastTraceRev = UINT64_MAX;
    if (m_source) {
        connect(m_source, &TapScopeItem::traceChanged, this, [this]() {
            syncTraceFromSource();
            if (isVisible()) update();
        });
    }
    syncTraceFromSource();
    update();
    emit sourceChanged();
}

void SpaceViewerItem::setSpacePath(const QString &path) {
    if (m_spacePath == path) return;
    m_spacePath = path;
    emit spacePathChanged();
    reloadSpaceAsync();
}

void SpaceViewerItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    m_bgDirty = true;
    update();
    emit accentColorChanged();
}

void SpaceViewerItem::setBgColor(const QColor &c) {
    if (m_bgColor == c) return;
    m_bgColor = c;
    m_bgDirty = true;
    update();
    emit bgColorChanged();
}

void SpaceViewerItem::reload() {
    if (m_spacePath.trimmed().isEmpty()) return;
    reloadSpaceAsync();
}

void SpaceViewerItem::syncExternalLiveTokens(int runId, const QVariantList &tokenPpls) {
    if (!m_bundle || tokenPpls.isEmpty()) return;
    // Don't clobber rich TapScope branch traces when TapScope already populated a trace
    if (m_source && m_source->tapLensActive() && m_source->traceRevision() > 0 && !m_traceSteps.empty()) {
        return;
    }
    if (runId == m_lastExtRunId && tokenPpls.size() == m_lastExtCount) return;
    m_lastExtRunId = runId;
    m_lastExtCount = tokenPpls.size();

    std::vector<TraceStep> steps;
    steps.reserve(static_cast<std::size_t>(std::min<qsizetype>(tokenPpls.size(), 512)));
    const qsizetype startIdx = std::max<qsizetype>(0, tokenPpls.size() - 512);
    for (qsizetype i = startIdx; i < tokenPpls.size(); ++i) {
        const QVariantMap m = tokenPpls[i].toMap();
        const int tid = m.value(QStringLiteral("id"), -1).toInt();
        if (tid < 0 || std::uint32_t(tid) >= m_bundle->n) continue;
        TraceStep st;
        st.pos = int(i);
        st.winId = tid;
        const QString txt = m.value(QStringLiteral("text")).toString();
        st.winTok = txt.isEmpty() ? m_bundle->tokenAt(tid) : txt;
        st.inThinking = m.value(QStringLiteral("is_thinking"), false).toBool();
        const double ppl = m.value(QStringLiteral("ppl"), 1.0).toDouble();
        st.entropy = float(std::log2(std::max(1.0, ppl)));
        steps.push_back(std::move(st));
    }
    if (steps.empty()) return;

    m_traceSteps = std::move(steps);
    m_traceTokensList.clear();
    const int nSteps = int(m_traceSteps.size());
    for (int t = 0; t < nSteps; ++t) {
        const auto &st = m_traceSteps[static_cast<std::size_t>(t)];
        const double f = (nSteps > 1) ? double(t) / double(nSteps - 1) : 0.0;
        QVariantMap item;
        item[QStringLiteral("step")] = t;
        item[QStringLiteral("pos")] = st.pos;
        item[QStringLiteral("id")] = st.winId;
        item[QStringLiteral("tok")] = cleanTokDisplay(st.winTok);
        item[QStringLiteral("color")] = posColor(f, m_accent).name();
        item[QStringLiteral("thinking")] = st.inThinking;
        item[QStringLiteral("branches")] = 0;
        m_traceTokensList.append(item);
    }
    if (m_pbStep >= nSteps) m_pbStep = std::max(0, nSteps - 1);
    emit traceChanged();
    update();
}

void SpaceViewerItem::setViewMode(const QString &v) {
    if (v == m_viewMode || (v != "A3" && v != "A3L" && v != "A2" && v != "xi")) return;
    m_viewMode = v;
    if (m_viewMode == "xi" && !m_showXiAtoms) {
        m_showXiAtoms = true;
    }
    if (m_colorMode == "fid")
        rebuildColorLut();
    resetCamera();
    emit viewChanged();
}

void SpaceViewerItem::setShowXiAtoms(bool v) {
    if (v == m_showXiAtoms) return;
    m_showXiAtoms = v;
    if (!m_showXiAtoms && m_hoverXiIdx >= 0) {
        m_hoverXiIdx = -1;
        if (m_selectionFromXiHover) {
            m_selectionFromXiHover = false;
            m_selectionText = m_savedSelectionText;
            emit selectionChanged();
        }
    }
    update();
    emit viewChanged();
}

void SpaceViewerItem::setSpaceAtoms(const QVariantList &atoms) {
    m_xiAtoms.clear();
    m_xiAtoms.reserve(static_cast<std::size_t>(atoms.size()));

    for (const QVariant &v : atoms) {
        const QVariantMap am = v.toMap();
        XiAtom a;
        a.atomId = am.value(QStringLiteral("atom_id")).toString().trimmed();
        a.label = am.value(QStringLiteral("label")).toString().trimmed();
        if (a.label.isEmpty()) a.label = a.atomId;
        if (a.atomId.isEmpty() && a.label.isEmpty()) continue;

        a.status = am.value(QStringLiteral("status"), QStringLiteral("candidate")).toString().trimmed().toLower();
        a.auroc = float(std::clamp(am.value(QStringLiteral("auroc"), 0.0).toDouble(), 0.0, 1.0));
        a.layer = am.value(QStringLiteral("layer"), 0).toInt();

        const bool hasElev = am.contains(QStringLiteral("elevation"));
        const bool hasCos = am.contains(QStringLiteral("max_word_cos"));
        a.maxWordCos = float(std::clamp(am.value(QStringLiteral("max_word_cos"), 0.5).toDouble(), 0.0, 1.0));
        if (hasElev) {
            a.elevation = float(std::clamp(am.value(QStringLiteral("elevation"), 0.5).toDouble(), 0.0, 1.0));
            if (!hasCos) a.maxWordCos = std::clamp(1.0f - a.elevation, 0.0f, 1.0f);
        } else {
            a.elevation = std::clamp(1.0f - a.maxWordCos, 0.0f, 1.0f);
        }

        const QVariantList idsVar = am.value(QStringLiteral("nearest_token_ids")).toList();
        a.nearestTokenIds.reserve(static_cast<std::size_t>(idsVar.size()));
        for (const QVariant &iv : idsVar) {
            a.nearestTokenIds.push_back(iv.toInt());
        }

        const QVariantList txtsVar = am.value(QStringLiteral("nearest_token_texts")).toList();
        a.nearestTokenTexts.reserve(txtsVar.size());
        for (const QVariant &tv : txtsVar) {
            a.nearestTokenTexts.append(tv.toString());
        }

        const QVariantList wVar = am.value(QStringLiteral("nearest_weights")).toList();
        a.nearestWeights.reserve(static_cast<std::size_t>(wVar.size()));
        for (const QVariant &wv : wVar) {
            a.nearestWeights.push_back(float(wv.toDouble()));
        }

        m_xiAtoms.push_back(std::move(a));
    }

    m_hoverXiIdx = -1;
    m_selectedXiIdx = -1;
    if (m_selectionFromXiHover) {
        m_selectionFromXiHover = false;
        m_selectionText = m_savedSelectionText;
        emit selectionChanged();
    }

    resolveXiAtomPositions();
    emit xiAtomsChanged();
    update();
}

void SpaceViewerItem::resolveXiAtomPositions() {
    const int nAtoms = static_cast<int>(m_xiAtoms.size());
    if (nAtoms == 0) return;

    std::vector<std::uint8_t> resolved(static_cast<std::size_t>(nAtoms), 0);

    // Tier 1: weighted centroid of nearest_token_ids against loaded vocabulary bundle
    if (m_bundle && m_bundle->n > 0) {
        const auto &b = *m_bundle;
        for (int i = 0; i < nAtoms; ++i) {
            auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
            double sx2 = 0.0, sy2 = 0.0;
            double sx3 = 0.0, sy3 = 0.0, sz3 = 0.0;
            double sx3l = 0.0, sy3l = 0.0, sz3l = 0.0;
            double wSum = 0.0;
            for (std::size_t k = 0; k < a.nearestTokenIds.size(); ++k) {
                const int tid = a.nearestTokenIds[k];
                if (tid < 0 || std::uint32_t(tid) >= b.n) continue;
                const double w = (k < a.nearestWeights.size() && a.nearestWeights[k] > 1e-6f)
                                     ? double(a.nearestWeights[k])
                                     : 1.0;
                const std::size_t u = static_cast<std::size_t>(tid);
                sx2 += w * double(b.a2[u * 2 + 0]);
                sy2 += w * double(b.a2[u * 2 + 1]);
                sx3 += w * double(b.a3[u * 3 + 0]);
                sy3 += w * double(b.a3[u * 3 + 1]);
                sz3 += w * double(b.a3[u * 3 + 2]);
                sx3l += w * double(b.a3l[u * 3 + 0]);
                sy3l += w * double(b.a3l[u * 3 + 1]);
                sz3l += w * double(b.a3l[u * 3 + 2]);
                wSum += w;
            }
            if (wSum > 1e-8) {
                const double inv = 1.0 / wSum;
                a.floorX = float(sx2 * inv);
                a.floorY = float(sy2 * inv);
                a.posA3[0] = float(sx3 * inv);
                a.posA3[1] = float(sy3 * inv);
                a.posA3[2] = float(sz3 * inv);
                a.posA3L[0] = float(sx3l * inv);
                a.posA3L[1] = float(sy3l * inv);
                a.posA3L[2] = float(sz3l * inv);
                resolved[static_cast<std::size_t>(i)] = 1;
            }
        }

        // Tier 2: fallback matching nearest_token_texts against loaded vocab in a single O(N) pass
        std::unordered_map<std::string, int> textToId;
        for (int i = 0; i < nAtoms; ++i) {
            if (resolved[static_cast<std::size_t>(i)]) continue;
            for (const QString &txt : m_xiAtoms[static_cast<std::size_t>(i)].nearestTokenTexts) {
                const std::string key = normalizeTokKey(txt.toStdString());
                if (!key.empty()) textToId.emplace(key, -1);
            }
        }
        if (!textToId.empty()) {
            int remaining = static_cast<int>(textToId.size());
            for (std::uint32_t tid = 0; tid < b.n && remaining > 0; ++tid) {
                const std::string key = normalizeTokKey(b.tokenView(int(tid)));
                if (key.empty()) continue;
                auto it = textToId.find(key);
                if (it != textToId.end() && it->second < 0) {
                    it->second = int(tid);
                    --remaining;
                }
            }
            for (int i = 0; i < nAtoms; ++i) {
                if (resolved[static_cast<std::size_t>(i)]) continue;
                auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
                double sx2 = 0.0, sy2 = 0.0;
                double sx3 = 0.0, sy3 = 0.0, sz3 = 0.0;
                double sx3l = 0.0, sy3l = 0.0, sz3l = 0.0;
                double wSum = 0.0;
                for (int k = 0; k < a.nearestTokenTexts.size(); ++k) {
                    const std::string key = normalizeTokKey(a.nearestTokenTexts[k].toStdString());
                    auto it = textToId.find(key);
                    if (it == textToId.end() || it->second < 0) continue;
                    const std::size_t u = static_cast<std::size_t>(it->second);
                    const double w = (std::size_t(k) < a.nearestWeights.size() && a.nearestWeights[std::size_t(k)] > 1e-6f)
                                         ? double(a.nearestWeights[std::size_t(k)])
                                         : 1.0;
                    sx2 += w * double(b.a2[u * 2 + 0]);
                    sy2 += w * double(b.a2[u * 2 + 1]);
                    sx3 += w * double(b.a3[u * 3 + 0]);
                    sy3 += w * double(b.a3[u * 3 + 1]);
                    sz3 += w * double(b.a3[u * 3 + 2]);
                    sx3l += w * double(b.a3l[u * 3 + 0]);
                    sy3l += w * double(b.a3l[u * 3 + 1]);
                    sz3l += w * double(b.a3l[u * 3 + 2]);
                    wSum += w;
                }
                if (wSum > 1e-8) {
                    const double inv = 1.0 / wSum;
                    a.floorX = float(sx2 * inv);
                    a.floorY = float(sy2 * inv);
                    a.posA3[0] = float(sx3 * inv);
                    a.posA3[1] = float(sy3 * inv);
                    a.posA3[2] = float(sz3 * inv);
                    a.posA3L[0] = float(sx3l * inv);
                    a.posA3L[1] = float(sy3l * inv);
                    a.posA3L[2] = float(sz3l * inv);
                    resolved[static_cast<std::size_t>(i)] = 1;
                }
            }
        }
    }

    // Tier 3: deterministic golden-angle radial spread on the vocabulary floor when no vocab pack/match exists
    int fallbackOrd = 0;
    int fallbackTotal = 0;
    for (int i = 0; i < nAtoms; ++i) {
        if (!resolved[static_cast<std::size_t>(i)]) ++fallbackTotal;
    }
    for (int i = 0; i < nAtoms; ++i) {
        if (resolved[static_cast<std::size_t>(i)]) continue;
        auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
        const std::uint32_t h = qHash(a.atomId.isEmpty() ? a.label : a.atomId);
        const float angle = float(fallbackOrd) * 2.39996323f + float(h & 0xFFu) * 0.008f;
        const float rad = 0.18f + 0.68f * std::sqrt(float(fallbackOrd + 1) / float(std::max(1, fallbackTotal)));
        a.floorX = rad * std::cos(angle);
        a.floorY = rad * std::sin(angle);
        a.posA3[0] = a.floorX * 0.85f;
        a.posA3[1] = (a.elevation - 0.5f) * 1.10f;
        a.posA3[2] = a.floorY * 0.85f;
        a.posA3L[0] = a.posA3[0];
        a.posA3L[1] = a.posA3[1];
        a.posA3L[2] = a.posA3[2];
        ++fallbackOrd;
    }
}

void SpaceViewerItem::xiAtomCoordsFor(int idx, float &x, float &y, float &z) const {
    if (idx < 0 || idx >= static_cast<int>(m_xiAtoms.size())) {
        x = y = z = 0.f;
        return;
    }
    const auto &a = m_xiAtoms[static_cast<std::size_t>(idx)];
    if (m_viewMode == "xi") {
        // Horizontal 2D UMAP floor in XZ plane (Y = 0), ξ atom elevated vertically along +Y
        x = a.floorX;
        y = std::clamp(a.elevation, 0.0f, 1.0f) * 0.95f;
        z = a.floorY;
    } else if (m_viewMode == "A3L") {
        x = a.posA3L[0];
        y = a.posA3L[1];
        z = a.posA3L[2];
    } else if (m_viewMode == "A2") {
        x = a.floorX;
        y = a.floorY;
        z = 0.f;
    } else {
        x = a.posA3[0];
        y = a.posA3[1];
        z = a.posA3[2];
    }
}

QString SpaceViewerItem::formatXiAtomSummary(int idx) const {
    if (idx < 0 || idx >= static_cast<int>(m_xiAtoms.size())) return {};
    const auto &a = m_xiAtoms[static_cast<std::size_t>(idx)];
    QStringList nearWords;
    const int maxNear = std::min<int>(4, static_cast<int>(a.nearestTokenTexts.size()));
    for (int k = 0; k < maxNear; ++k) {
        const QString t = cleanTokDisplay(a.nearestTokenTexts[k].trimmed());
        if (!t.isEmpty() && t != QLatin1String("(empty)")) {
            nearWords.append(t);
        }
    }
    if (nearWords.isEmpty() && m_bundle) {
        const int maxIds = std::min<int>(4, static_cast<int>(a.nearestTokenIds.size()));
        for (int k = 0; k < maxIds; ++k) {
            const int tid = a.nearestTokenIds[k];
            if (tid >= 0 && std::uint32_t(tid) < m_bundle->n) {
                const QString t = cleanTokDisplay(m_bundle->tokenAt(tid).trimmed());
                if (!t.isEmpty() && t != QLatin1String("(empty)")) nearWords.append(t);
            }
        }
    }
    const QString nearStr = nearWords.isEmpty() ? QStringLiteral("none") : nearWords.join(QStringLiteral(", "));
    const int distPct = int(std::round(std::clamp(double(a.elevation), 0.0, 1.0) * 100.0));
    const QString rawName = a.label.isEmpty() ? a.atomId : a.label;
    const QString dispName = rawName.startsWith(QString::fromUtf8("ξ"))
                                 ? rawName
                                 : (QString::fromUtf8("ξ ") + rawName);
    return QString::fromUtf8("%1 · %2 · AUROC %3 · dist %4% · near: %5")
        .arg(dispName)
        .arg(a.status.isEmpty() ? QStringLiteral("candidate") : a.status)
        .arg(double(a.auroc), 0, 'f', 2)
        .arg(distPct)
        .arg(nearStr);
}

int SpaceViewerItem::pickXiAtomAt(const QPointF &pos) const {
    if (m_xiAtoms.empty()) return -1;
    const double W = width(), H = height();
    if (W <= 1.0 || H <= 1.0) return -1;
    const float mx = float(pos.x()), my = float(pos.y());

    int bestIdx = -1;
    float bestD2 = 196.0f;  // 14px radius
    float bestDepth = 1e9f;
    for (int i = 0; i < static_cast<int>(m_xiAtoms.size()); ++i) {
        float wx = 0.f, wy = 0.f, wz = 0.f, sx = 0.f, sy = 0.f, dp = 0.f;
        xiAtomCoordsFor(i, wx, wy, wz);
        if (!projectPoint(wx, wy, wz, W, H, sx, sy, dp)) continue;
        const float d2 = (sx - mx) * (sx - mx) + (sy - my) * (sy - my);
        if (d2 < bestD2 && (d2 < bestD2 * 0.65f || dp < bestDepth)) {
            bestD2 = d2;
            bestDepth = dp;
            bestIdx = i;
        }
    }
    return bestIdx;
}

void SpaceViewerItem::setColorMode(const QString &v) {
    if (v == m_colorMode) return;
    m_colorMode = v;
    rebuildColorLut();
    update();
    emit viewChanged();
}

void SpaceViewerItem::setShowRegions(bool v) {
    if (v == m_showRegions) return;
    m_showRegions = v;
    update();
    emit viewChanged();
}

void SpaceViewerItem::setTraceEnabled(bool v) {
    if (v == m_traceEnabled) return;
    m_traceEnabled = v;
    if (!v) resetPlayback();
    update();
    emit viewChanged();
}

void SpaceViewerItem::setShowTraceLabels(bool v) {
    if (v == m_showTraceLabels) return;
    m_showTraceLabels = v;
    update();
    emit viewChanged();
}

void SpaceViewerItem::setAutoOrbit(bool v) {
    if (v == m_autoOrbit) return;
    m_autoOrbit = v;
    update();
    emit viewChanged();
}

void SpaceViewerItem::setBranchThreshold(double v) {
    v = std::clamp(v, 0.005, 0.5);
    if (std::abs(v - m_branchThreshold) < 1e-4) return;
    m_branchThreshold = v;
    m_lastTraceRev = UINT64_MAX;
    syncTraceFromSource();
    update();
    emit viewChanged();
}

void SpaceViewerItem::setPlaySpeed(double v) {
    v = std::clamp(v, 0.25, 4.0);
    if (std::abs(v - m_pbSpeed) < 1e-3) return;
    m_pbSpeed = v;
    emit playbackChanged();
}

void SpaceViewerItem::reloadSpaceAsync() {
    const std::uint64_t gen = ++m_loadGen;
    auto resetSearchAndSelection = [this]() {
        m_hasMatches = false;
        m_matchMask.clear();
        m_matchList.clear();
        m_focusId = -1;
        m_showingNNStar = false;
        m_hoverId = -1;
        m_selectionText.clear();
    };
    if (m_spacePath.isEmpty() || !QFileInfo::exists(m_spacePath)) {
        m_pendingReload = false;
        m_bundle.reset();
        m_catHidden.clear();
        m_colorLut.clear();
        resetSearchAndSelection();
        rebuildCategoryList();
        resolveXiAtomPositions();
        m_statusText = "No space pack loaded yet — click Build Space pack (C++/CUDA) or Open .bin";
        emit dataChanged();
        emit statusChanged();
        update();
        return;
    }
    if (m_loading->exchange(true)) {
        m_pendingReload = true;
        return;
    }
    m_pendingReload = false;
    m_statusText = "Loading UMAP embedded token space...";
    emit statusChanged();

    const QString path = m_spacePath;
    auto busyFlag = m_loading;
    QPointer<SpaceViewerItem> self(this);

    std::thread([path, busyFlag, self, gen] {
        auto bundle = std::make_shared<SpaceBundle>();
        bool ok = false;
        QString errMsg;

        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) {
            errMsg = "Cannot open " + path;
        } else {
            struct Header {
                char magic[4];
                std::uint32_t version, n, kNn, nCats, nRegs, tokBlobLen, metaLen;
            } hdr{};
            if (f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) != sizeof(hdr) ||
                std::memcmp(hdr.magic, "SSPC", 4) != 0 || hdr.version != 1 || hdr.n == 0) {
                errMsg = "Invalid SSPC binary header";
            } else {
                const std::size_t N = hdr.n;
                const std::size_t K = hdr.kNn;
                bundle->n = hdr.n;
                bundle->kNn = hdr.kNn;
                bundle->a3.resize(N * 3);
                bundle->a3l.resize(N * 3);
                bundle->a2.resize(N * 2);
                bundle->cat.resize(N);
                bundle->norm.resize(N);
                bundle->iso.resize(N);
                bundle->fidA3.resize(N);
                bundle->fidA3L.resize(N);
                bundle->fidA2.resize(N);
                bundle->nnIds.resize(N * K);
                bundle->nnSimU16.resize(N * K);
                bundle->regionOf.resize(N);
                bundle->tokOffs.resize(N + 1);
                bundle->tokBlob.resize(hdr.tokBlobLen);
                QByteArray metaBuf(int(hdr.metaLen), Qt::Uninitialized);

                auto rd = [&](void *dst, std::size_t bytes) -> bool {
                    return bytes == 0 || f.read(reinterpret_cast<char *>(dst), qint64(bytes)) == qint64(bytes);
                };
                ok = rd(bundle->a3.data(), bundle->a3.size() * sizeof(float))
                     && rd(bundle->a3l.data(), bundle->a3l.size() * sizeof(float))
                     && rd(bundle->a2.data(), bundle->a2.size() * sizeof(float))
                     && rd(bundle->cat.data(), bundle->cat.size())
                     && rd(bundle->norm.data(), bundle->norm.size() * sizeof(float))
                     && rd(bundle->iso.data(), bundle->iso.size() * sizeof(float))
                     && rd(bundle->fidA3.data(), bundle->fidA3.size())
                     && rd(bundle->fidA3L.data(), bundle->fidA3L.size())
                     && rd(bundle->fidA2.data(), bundle->fidA2.size())
                     && rd(bundle->nnIds.data(), bundle->nnIds.size() * sizeof(std::uint32_t))
                     && rd(bundle->nnSimU16.data(), bundle->nnSimU16.size() * sizeof(std::uint16_t))
                     && rd(bundle->regionOf.data(), bundle->regionOf.size() * sizeof(std::uint16_t))
                     && rd(bundle->tokOffs.data(), bundle->tokOffs.size() * sizeof(std::uint32_t))
                     && rd(bundle->tokBlob.data(), bundle->tokBlob.size())
                     && rd(metaBuf.data(), std::size_t(metaBuf.size()));

                if (ok && bundle->tokOffs[N] <= hdr.tokBlobLen) {
                    const QJsonObject meta = QJsonDocument::fromJson(metaBuf).object();
                    bundle->spaceDesc = meta.value("space").toString("unit(lm_head.weight) -> PCA128 -> UMAP");
                    for (const QJsonValue &cv : meta.value("categories").toArray()) {
                        const QString cname = cv.toString();
                        bundle->categories.append(cname);
                        bundle->catRgb.push_back(parseHexRgb(categoryHex(cname).toLatin1().constData()));
                    }
                    bundle->catCounts.assign(static_cast<std::size_t>(bundle->categories.size()), 0);
                    for (std::size_t i = 0; i < N; ++i) {
                        if (bundle->cat[i] < bundle->catCounts.size())
                            bundle->catCounts[bundle->cat[i]]++;
                    }

                    // Log-norm 1st / 99th quantiles for "Readout Norm" Magma coloring
                    std::vector<float> ln(N);
                    for (std::size_t i = 0; i < N; ++i)
                        ln[i] = std::log(bundle->norm[i] + 1e-6f);
                    const std::size_t q01 = N / 100;
                    const std::size_t q99 = std::min(N - 1, (N * 99) / 100);
                    std::nth_element(ln.begin(), ln.begin() + static_cast<std::ptrdiff_t>(q01), ln.end());
                    bundle->lnLo = ln[q01];
                    std::nth_element(ln.begin(), ln.begin() + static_cast<std::ptrdiff_t>(q99), ln.end());
                    bundle->lnHi = std::max(bundle->lnLo + 1e-4f, ln[q99]);

                    // Precompute region median centroids & spreads for all 3 views
                    const QJsonArray regs = meta.value("regions").toArray();
                    bundle->regions.resize(static_cast<std::size_t>(regs.size()));
                    std::vector<std::vector<int>> regMembers(static_cast<std::size_t>(regs.size()));
                    for (std::size_t i = 0; i < N; ++i) {
                        const int r = bundle->regionOf[i];
                        if (r >= 0 && r < int(regMembers.size()))
                            regMembers[static_cast<std::size_t>(r)].push_back(int(i));
                    }
                    auto medianOf = [](std::vector<float> &v) -> float {
                        if (v.empty()) return 0.f;
                        const std::size_t mid = v.size() / 2;
                        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
                        return v[mid];
                    };
                    auto calcRegPos = [&](const std::vector<int> &m, const std::vector<float> &coords, int dim) {
                        SpaceBundle::RegionViewPos rp;
                        if (m.empty()) return rp;
                        const int step = std::max(1, int(m.size()) / 300);
                        std::vector<float> xs, ys, zs;
                        xs.reserve(300); ys.reserve(300); zs.reserve(300);
                        for (int k = 0; k < int(m.size()); k += step) {
                            const int id = m[static_cast<std::size_t>(k)];
                            xs.push_back(coords[std::size_t(id) * static_cast<std::size_t>(dim) + 0]);
                            ys.push_back(coords[std::size_t(id) * static_cast<std::size_t>(dim) + 1]);
                            zs.push_back(dim == 3 ? coords[std::size_t(id) * 3 + 2] : 0.f);
                        }
                        rp.x = medianOf(xs);
                        rp.y = medianOf(ys);
                        rp.z = (dim == 3) ? medianOf(zs) : 0.f;
                        std::vector<float> ds;
                        ds.reserve(xs.size());
                        for (std::size_t k = 0; k < xs.size(); ++k) {
                            const float dx = xs[k] - rp.x, dy = ys[k] - rp.y, dz = zs[k] - rp.z;
                            ds.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
                        }
                        rp.spread = medianOf(ds);
                        return rp;
                    };
                    for (int ri = 0; ri < regs.size(); ++ri) {
                        const QJsonObject ro = regs[ri].toObject();
                        auto &dst = bundle->regions[static_cast<std::size_t>(ri)];
                        dst.id = ro.value("id").toInt(ri);
                        dst.size = ro.value("size").toInt(int(regMembers[static_cast<std::size_t>(ri)].size()));
                        dst.coherence = float(ro.value("coherence").toDouble(0.0));
                        dst.label = ro.value("label").toString();
                        dst.posA3 = calcRegPos(regMembers[static_cast<std::size_t>(ri)], bundle->a3, 3);
                        dst.posA3L = calcRegPos(regMembers[static_cast<std::size_t>(ri)], bundle->a3l, 3);
                        dst.posA2 = calcRegPos(regMembers[static_cast<std::size_t>(ri)], bundle->a2, 2);
                    }
                } else {
                    ok = false;
                    errMsg = "Truncated or invalid SSPC file: " + path;
                }
            }
        }

        busyFlag->store(false);
        if (!self) return;
        QMetaObject::invokeMethod(self, [self, ok, bundle, errMsg, gen] {
            if (!self) return;
            if (self->m_pendingReload) {
                self->m_pendingReload = false;
                self->reloadSpaceAsync();
                return;
            }
            if (gen != self->m_loadGen) {
                return;
            }
            if (!ok) {
                self->m_statusText = errMsg;
                emit self->statusChanged();
                return;
            }
            self->m_bundle = bundle;
            self->m_hasMatches = false;
            self->m_matchMask.clear();
            self->m_matchList.clear();
            self->m_focusId = -1;
            self->m_showingNNStar = false;
            self->m_hoverId = -1;
            self->m_selectionText.clear();
            self->m_catHidden.assign(static_cast<std::size_t>(bundle->categories.size()), 0);
            self->rebuildCategoryList();
            self->rebuildColorLut();
            self->resolveXiAtomPositions();
            self->m_statusText = QString("%1 tokens · %2").arg(QLocale().toString(int(bundle->n)), bundle->spaceDesc);
            self->m_lastTraceRev = UINT64_MAX;
            self->syncTraceFromSource();
            self->resetCamera();
            emit self->dataChanged();
            emit self->statusChanged();
            self->update();
        }, Qt::QueuedConnection);
    }).detach();
}

void SpaceViewerItem::rebuildCategoryList() {
    QVariantList list;
    if (!m_bundle) {
        m_categoriesList = list;
        emit categoriesChanged();
        return;
    }
    std::vector<int> order(static_cast<std::size_t>(m_bundle->categories.size()));
    for (int i = 0; i < int(order.size()); ++i) order[static_cast<std::size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return m_bundle->catCounts[static_cast<std::size_t>(a)] > m_bundle->catCounts[static_cast<std::size_t>(b)];
    });
    for (int idx : order) {
        const QString &name = m_bundle->categories[idx];
        QVariantMap item;
        item["name"] = name;
        item["color"] = categoryHex(name);
        item["count"] = m_bundle->catCounts[static_cast<std::size_t>(idx)];
        item["hidden"] = (idx < int(m_catHidden.size()) && m_catHidden[static_cast<std::size_t>(idx)] != 0);
        list.append(item);
    }
    m_categoriesList = list;
    emit categoriesChanged();
}

void SpaceViewerItem::rebuildColorLut() {
    if (!m_bundle) return;
    const std::size_t N = m_bundle->n;
    m_colorLut.resize(N);
    if (m_colorMode == "norm") {
        const float inv = 1.0f / std::max(1e-4f, m_bundle->lnHi - m_bundle->lnLo);
        for (std::size_t i = 0; i < N; ++i) {
            const double t = (std::log(m_bundle->norm[i] + 1e-6f) - m_bundle->lnLo) * inv;
            m_colorLut[i] = magmaRgb(t);
        }
    } else if (m_colorMode == "fid") {
        const auto &fid = (m_viewMode == "A3L") ? m_bundle->fidA3L
                        : ((m_viewMode == "A2" || m_viewMode == "xi") ? m_bundle->fidA2 : m_bundle->fidA3);
        for (std::size_t i = 0; i < N; ++i) {
            m_colorLut[i] = viridisRgb(double(fid[i]) / (15.0 * 0.6));
        }
    } else if (m_colorMode == "iso") {
        for (std::size_t i = 0; i < N; ++i) {
            m_colorLut[i] = magmaRgb((double(m_bundle->iso[i]) - 0.30) / 0.60);
        }
    } else {
        for (std::size_t i = 0; i < N; ++i) {
            const std::uint8_t c = m_bundle->cat[i];
            m_colorLut[i] = (c < m_bundle->catRgb.size()) ? m_bundle->catRgb[c] : 0x999999u;
        }
    }
}

void SpaceViewerItem::toggleCategory(const QString &name) {
    if (!m_bundle) return;
    const int idx = m_bundle->categories.indexOf(name);
    if (idx < 0 || idx >= int(m_catHidden.size())) return;
    m_catHidden[static_cast<std::size_t>(idx)] = m_catHidden[static_cast<std::size_t>(idx)] ? 0 : 1;
    rebuildCategoryList();
    update();
}

void SpaceViewerItem::search(const QString &query) {
    if (!m_bundle) return;
    const QString q = query.trimmed();
    m_focusId = -1;
    m_showingNNStar = false;
    m_selectedXiIdx = -1;
    m_selectionFromXiHover = false;
    m_savedSelectionText.clear();
    if (q.isEmpty()) {
        m_hasMatches = false;
        m_matchMask.clear();
        m_matchList.clear();
        m_selectionText.clear();
        emit selectionChanged();
        update();
        return;
    }

    const std::string ql = q.toLower().toStdString();
    const std::size_t N = m_bundle->n;
    m_matchMask.assign(N, 0);
    std::vector<int> exact, part;
    exact.reserve(64);
    part.reserve(1024);

    for (std::size_t i = 0; i < N; ++i) {
        std::string_view sv = m_bundle->tokenView(int(i));
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n')) sv.remove_prefix(1);
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n')) sv.remove_suffix(1);
        if (sv.empty()) continue;

        bool isExact = (sv.size() == ql.size());
        if (isExact) {
            for (std::size_t k = 0; k < sv.size(); ++k) {
                char c = sv[k];
                if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
                if (c != ql[k]) { isExact = false; break; }
            }
        }
        if (isExact) {
            exact.push_back(int(i));
            m_matchMask[i] = 1;
        } else if (part.size() < 2500 && sv.size() >= ql.size()) {
            std::string low(sv);
            for (char &c : low) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            if (low.find(ql) != std::string::npos) {
                part.push_back(int(i));
                m_matchMask[i] = 1;
            }
        }
    }

    m_matchList = exact;
    m_matchList.insert(m_matchList.end(), part.begin(), part.end());
    m_hasMatches = !m_matchList.empty();
    if (!exact.empty()) m_focusId = exact.front();
    else if (!part.empty()) m_focusId = part.front();
    m_selectionText = QString("%1 exact · %2 total matches for \"%3\"")
                          .arg(exact.size()).arg(m_matchList.size()).arg(q);
    emit selectionChanged();
    if (!exact.empty()) flyToIds(exact);
    else if (!part.empty()) flyToIds(part);
    update();
}

void SpaceViewerItem::selectNeighbors(int tokenId) {
    if (!m_bundle || tokenId < 0 || std::uint32_t(tokenId) >= m_bundle->n) return;
    m_selectedXiIdx = -1;
    m_selectionFromXiHover = false;
    m_savedSelectionText.clear();
    m_focusId = tokenId;
    m_showingNNStar = true;
    m_matchMask.assign(m_bundle->n, 0);
    m_matchList.clear();
    m_matchMask[static_cast<std::size_t>(tokenId)] = 1;
    m_matchList.push_back(tokenId);
    const std::size_t K = m_bundle->kNn;
    for (std::size_t k = 0; k < K; ++k) {
        const int nb = int(m_bundle->nnIds[std::size_t(tokenId) * K + k]);
        if (nb >= 0 && std::uint32_t(nb) < m_bundle->n && !m_matchMask[static_cast<std::size_t>(nb)]) {
            m_matchMask[static_cast<std::size_t>(nb)] = 1;
            m_matchList.push_back(nb);
        }
    }
    m_hasMatches = true;
    const QString tok = cleanTokDisplay(m_bundle->tokenAt(tokenId));
    const QString cat = m_bundle->categories.value(m_bundle->cat[static_cast<std::size_t>(tokenId)]);
    m_selectionText = QString("%1 nearest to \"%2\" (id %3 · %4 · iso %5) — Viridis filaments show true cosine neighbours")
                          .arg(K).arg(tok).arg(tokenId).arg(cat)
                          .arg(double(m_bundle->iso[static_cast<std::size_t>(tokenId)]), 0, 'f', 3);
    emit selectionChanged();
    update();
}

void SpaceViewerItem::clearSelection() {
    if (m_focusId < 0 && !m_hasMatches && m_selectedXiIdx < 0 && m_selectionText.isEmpty()) return;
    m_focusId = -1;
    m_selectedXiIdx = -1;
    m_selectionFromXiHover = false;
    m_savedSelectionText.clear();
    m_showingNNStar = false;
    m_hasMatches = false;
    m_matchMask.clear();
    m_matchList.clear();
    m_selectionText.clear();
    emit selectionChanged();
    update();
}

void SpaceViewerItem::clearTrace() {
    if (m_source) m_source->clearTrace();
    m_traceSteps.clear();
    m_traceTokensList.clear();
    resetPlayback();
    emit traceChanged();
    update();
}

void SpaceViewerItem::resetCamera() {
    m_flying = false;
    m_tx = m_ty = m_tz = 0.0;
    if (m_viewMode == "A2") {
        m_yaw = 0.0;
        m_pitch = 0.0;
        m_dist = 2.05;
    } else if (m_viewMode == "xi") {
        m_yaw = 0.45;
        m_pitch = -0.46;
        m_dist = 2.75;
        m_ty = 0.24;
    } else {
        m_yaw = 0.58;
        m_pitch = 0.34;
        m_dist = 2.15;
    }
    update();
}

void SpaceViewerItem::flyToIds(const std::vector<int> &ids) {
    if (!m_bundle || ids.empty()) return;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, minZ = 1e9, maxZ = -1e9;
    int cnt = 0;
    for (int id : ids) {
        if (id < 0 || std::uint32_t(id) >= m_bundle->n) continue;
        float x, y, z;
        coordsFor(id, x, y, z);
        cx += x; cy += y; cz += z;
        minX = std::min(minX, double(x)); maxX = std::max(maxX, double(x));
        minY = std::min(minY, double(y)); maxY = std::max(maxY, double(y));
        minZ = std::min(minZ, double(z)); maxZ = std::max(maxZ, double(z));
        ++cnt;
    }
    if (cnt == 0) return;
    m_flyTx = cx / cnt;
    m_flyTy = cy / cnt;
    m_flyTz = (m_viewMode == "A2") ? 0.0 : (cz / cnt);
    const double span = std::hypot(maxX - minX, std::hypot(maxY - minY, maxZ - minZ));
    m_flyDist = std::clamp(std::max(0.75, span * 1.45), 0.65, 2.75);
    m_flying = true;
}

void SpaceViewerItem::frameTrace() {
    if (m_traceSteps.empty()) return;
    std::vector<int> ids;
    ids.reserve(m_traceSteps.size() * 4);
    for (const auto &s : m_traceSteps) {
        if (s.winId >= 0) ids.push_back(s.winId);
        for (const auto &b : s.branches) ids.push_back(b.id);
    }
    flyToIds(ids);
}

void SpaceViewerItem::togglePlay() {
    if (m_traceSteps.empty()) return;
    if (!m_traceEnabled) setTraceEnabled(true);
    if (!m_pbActive) {
        m_pbActive = true;
        m_pbStep = 0;
        m_pbClockMs = 0.0;
    }
    if (m_pbStep >= int(m_traceSteps.size())) {
        m_pbStep = 0;
        m_pbClockMs = 0.0;
    }
    m_pbStopAt = int(m_traceSteps.size());
    m_pbPlaying = !m_pbPlaying;
    emit playbackChanged();
    update();
}

void SpaceViewerItem::stepForward() {
    if (m_traceSteps.empty()) return;
    if (!m_traceEnabled) setTraceEnabled(true);
    if (!m_pbActive) {
        m_pbActive = true;
        m_pbStep = 0;
    } else if (m_pbStep >= int(m_traceSteps.size())) {
        m_pbStep = 0;
    }
    m_pbClockMs = 0.0;
    m_pbStopAt = m_pbStep + 1;
    m_pbPlaying = true;
    emit playbackChanged();
    update();
}

void SpaceViewerItem::resetPlayback() {
    m_pbActive = false;
    m_pbPlaying = false;
    m_pbStep = 0;
    m_pbClockMs = 0.0;
    m_pbStatus.clear();
    emit playbackChanged();
    update();
}

void SpaceViewerItem::jumpToStep(int stepIdx) {
    if (m_traceSteps.empty()) return;
    if (!m_traceEnabled) setTraceEnabled(true);
    m_pbActive = true;
    m_pbPlaying = false;
    m_pbStep = std::clamp(stepIdx, 0, int(m_traceSteps.size()) - 1);
    m_pbClockMs = 420.0;
    m_pbStatus = QString("pos %1/%2 · %3")
                     .arg(m_pbStep + 1).arg(m_traceSteps.size())
                     .arg(cleanTokDisplay(m_traceSteps[static_cast<std::size_t>(m_pbStep)].winTok));
    emit playbackChanged();
    update();
}

void SpaceViewerItem::coordsFor(int id, float &x, float &y, float &z) const {
    if (!m_bundle || id < 0 || std::uint32_t(id) >= m_bundle->n) {
        x = y = z = 0.f;
        return;
    }
    if (m_viewMode == "A3L") {
        x = m_bundle->a3l[std::size_t(id) * 3 + 0];
        y = m_bundle->a3l[std::size_t(id) * 3 + 1];
        z = m_bundle->a3l[std::size_t(id) * 3 + 2];
    } else if (m_viewMode == "A2") {
        x = m_bundle->a2[std::size_t(id) * 2 + 0];
        y = m_bundle->a2[std::size_t(id) * 2 + 1];
        z = 0.f;
    } else if (m_viewMode == "xi") {
        x = m_bundle->a2[std::size_t(id) * 2 + 0];
        y = 0.f;
        z = m_bundle->a2[std::size_t(id) * 2 + 1];
    } else {
        x = m_bundle->a3[std::size_t(id) * 3 + 0];
        y = m_bundle->a3[std::size_t(id) * 3 + 1];
        z = m_bundle->a3[std::size_t(id) * 3 + 2];
    }
}

bool SpaceViewerItem::projectPoint(float wx, float wy, float wz, double W, double H,
                                   float &sx, float &sy, float &depthOut) const {
    const double cx = W * 0.5, cy = H * 0.5;
    const double scaleBase = 0.44 * std::min(W, H);
    if (m_viewMode == "A2") {
        const double s = (scaleBase * 2.2) / std::max(0.25, m_dist);
        sx = float(cx + (double(wx) - m_tx) * s);
        sy = float(cy - (double(wy) - m_ty) * s);
        depthOut = float(m_dist);
        return true;
    }
    const double dx = double(wx) - m_tx;
    const double dy = double(wy) - m_ty;
    const double dz = double(wz) - m_tz;
    const double syaw = std::sin(m_yaw), cyaw = std::cos(m_yaw);
    const double rx = dx * cyaw - dz * syaw;
    const double rz0 = dx * syaw + dz * cyaw;
    const double sp = std::sin(m_pitch), cp = std::cos(m_pitch);
    const double ry = dy * cp - rz0 * sp;
    const double rz = dy * sp + rz0 * cp;
    const double depth = rz + m_dist;
    if (depth <= 0.12) return false;
    const double s = (scaleBase * 2.35) / depth;
    sx = float(cx + rx * s);
    sy = float(cy - ry * s);
    depthOut = float(depth);
    return true;
}

void SpaceViewerItem::syncTraceFromSource() {
    const TapScopeItem *src = m_source.data();
    if (!src || !m_bundle) return;
    const quint64 rev = src->traceRevision();
    if (rev == m_lastTraceRev) return;
    m_lastTraceRev = rev;

    const auto &dh = src->depthHistory();
    if (dh.empty() && !m_traceSteps.empty() && m_lastExtRunId >= 0) return;
    m_traceSteps.clear();
    m_traceTokensList.clear();
    const int T = int(dh.size());
    for (int t = 0; t < T; ++t) {
        const auto &snap = dh[static_cast<std::size_t>(t)];
        const int wid = snap.preds[3].topId;
        if (wid < 0 || std::uint32_t(wid) >= m_bundle->n) continue;
        TraceStep st;
        st.pos = snap.pos;
        st.winId = wid;
        st.winTok = snap.preds[3].topTok.isEmpty() ? m_bundle->tokenAt(wid) : snap.preds[3].topTok;
        st.entropy = snap.entropyD3;
        st.inThinking = snap.inThinking;

        for (const auto &rc : snap.race) {
            if (rc.id < 0 || std::uint32_t(rc.id) >= m_bundle->n || rc.id == wid) continue;
            float pmax = 0.f, w = 0.f, dw = 0.f;
            for (int d = 0; d < 4; ++d) {
                const float pr = rc.probs[static_cast<std::size_t>(d)];
                pmax = std::max(pmax, pr);
                w += pr;
                dw += pr * float(d);
            }
            if (pmax >= float(m_branchThreshold) && w > 1e-6f) {
                st.branches.push_back({rc.id, pmax, dw / w});
            }
        }
        m_traceSteps.push_back(std::move(st));
    }

    const int nSteps = int(m_traceSteps.size());
    for (int i = 0; i < nSteps; ++i) {
        const double f = (nSteps > 1) ? double(i) / double(nSteps - 1) : 0.0;
        const auto &st = m_traceSteps[static_cast<std::size_t>(i)];
        QVariantMap m;
        m["step"] = i;
        m["pos"] = st.pos;
        m["tok"] = cleanTokDisplay(st.winTok);
        m["color"] = posColor(f, m_accent).name();
        m["thinking"] = st.inThinking;
        m["branches"] = int(st.branches.size());
        m_traceTokensList.append(m);
    }
    if (m_pbStep >= nSteps) m_pbStep = std::max(0, nSteps - 1);
    emit traceChanged();
}

void SpaceViewerItem::tickAnimation() {
    if (!isVisible()) return;
    syncTraceFromSource();

    bool dirty = false;
    if (m_flying) {
        const double a = 0.16;
        m_tx += (m_flyTx - m_tx) * a;
        m_ty += (m_flyTy - m_ty) * a;
        m_tz += (m_flyTz - m_tz) * a;
        m_dist += (m_flyDist - m_dist) * a;
        if (std::abs(m_flyTx - m_tx) + std::abs(m_flyTy - m_ty) + std::abs(m_flyTz - m_tz) + std::abs(m_flyDist - m_dist) < 0.004) {
            m_tx = m_flyTx; m_ty = m_flyTy; m_tz = m_flyTz; m_dist = m_flyDist;
            m_flying = false;
        }
        dirty = true;
    }

    if (m_autoOrbit && m_viewMode != "A2" && !m_dragging) {
        m_yaw += 0.0045;
        if (m_yaw > 2.0 * kPi) m_yaw -= 2.0 * kPi;
        dirty = true;
    }

    const bool traceAnimating = (m_traceEnabled && !m_traceSteps.empty()) || m_showingNNStar;
    if (traceAnimating) {
        m_animPhase += 0.033 * 0.7;
        dirty = true;
    }

    if (m_pbActive && m_pbPlaying && !m_traceSteps.empty()) {
        constexpr double kStepDur = 760.0;  // ms at 1x
        m_pbClockMs += 33.0 * m_pbSpeed;
        while (m_pbStep < int(m_traceSteps.size()) && m_pbClockMs >= kStepDur) {
            m_pbClockMs -= kStepDur;
            ++m_pbStep;
            if (m_pbStep >= m_pbStopAt) {
                m_pbPlaying = false;
                m_pbClockMs = 420.0;
                break;
            }
        }
        if (m_pbStep >= int(m_traceSteps.size())) {
            m_pbPlaying = false;
            m_pbStatus = QString("done · %1 tokens").arg(m_traceSteps.size());
        } else {
            const char *ph = (m_pbClockMs < 140.0) ? "D0"
                           : (m_pbClockMs < 260.0) ? "D1"
                           : (m_pbClockMs < 380.0) ? "D2" : "-> D3";
            m_pbStatus = QString("pos %1/%2 · %3 · %4")
                             .arg(m_pbStep + 1).arg(m_traceSteps.size())
                             .arg(cleanTokDisplay(m_traceSteps[static_cast<std::size_t>(m_pbStep)].winTok), ph);
        }
        emit playbackChanged();
        dirty = true;
    }

    if (dirty) update();
}

int SpaceViewerItem::pickPointAt(const QPointF &pos, bool &isTraceNodeOut, QString &traceNoteOut) const {
    isTraceNodeOut = false;
    traceNoteOut.clear();
    if (!m_bundle) return -1;
    const double W = width(), H = height();
    const float mx = float(pos.x()), my = float(pos.y());

    // 1. Prioritize live trace main nodes & branches
    if (m_traceEnabled && !m_traceSteps.empty()) {
        int bestId = -1;
        float bestD2 = 144.0f;  // 12px radius
        QString bestNote;
        for (int t = 0; t < int(m_traceSteps.size()); ++t) {
            const auto &s = m_traceSteps[static_cast<std::size_t>(t)];
            float wx, wy, wz, sx, sy, dp;
            coordsFor(s.winId, wx, wy, wz);
            if (projectPoint(wx, wy, wz, W, H, sx, sy, dp)) {
                const float d2 = (sx - mx) * (sx - mx) + (sy - my) * (sy - my);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestId = s.winId;
                    bestNote = QString("%1pos %2 · H=%3%4")
                                   .arg(s.inThinking ? "<think> · " : "")
                                   .arg(s.pos)
                                   .arg(double(s.entropy), 0, 'f', 2)
                                   .arg(s.branches.empty() ? QString() : QString(" · %1 branches").arg(s.branches.size()));
                }
            }
            for (const auto &b : s.branches) {
                coordsFor(b.id, wx, wy, wz);
                if (projectPoint(wx, wy, wz, W, H, sx, sy, dp)) {
                    const float d2 = (sx - mx) * (sx - mx) + (sy - my) * (sy - my);
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        bestId = b.id;
                        bestNote = QString("branch to pos %1 · peak p=%2 · mean D%3")
                                       .arg(s.pos).arg(double(b.prob), 0, 'f', 2).arg(double(b.meanDepth), 0, 'f', 1);
                    }
                }
            }
        }
        if (bestId >= 0) {
            isTraceNodeOut = true;
            traceNoteOut = bestNote;
            return bestId;
        }
    }

    // 2. Nearest visible cloud point (nearest to camera within 9px screen radius)
    const bool is2D = (m_viewMode == "A2");
    const bool isXi = (m_viewMode == "xi");
    const double cx = W * 0.5, cy = H * 0.5;
    const double scaleBase = 0.44 * std::min(W, H);
    const double syaw = std::sin(m_yaw), cyaw = std::cos(m_yaw);
    const double sp = std::sin(m_pitch), cp = std::cos(m_pitch);
    const double s2d = (scaleBase * 2.2) / std::max(0.25, m_dist);
    const double focal = scaleBase * 2.35;
    const float *coords = (m_viewMode == "A3L") ? m_bundle->a3l.data()
                        : ((is2D || isXi) ? m_bundle->a2.data() : m_bundle->a3.data());
    const int stride = (is2D || isXi) ? 2 : 3;

    int bestId = -1;
    float bestScore = 81.0f;  // 9px radius^2
    float bestDepth = 1e9f;
    const std::size_t N = m_bundle->n;
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint8_t c = m_bundle->cat[i];
        const bool hit = m_hasMatches && m_matchMask[i];
        if (c < m_catHidden.size() && m_catHidden[c] && !hit) continue;
        if (m_hasMatches && !hit) continue;

        float sx, sy, depth;
        if (is2D) {
            sx = float(cx + (double(coords[i * 2]) - m_tx) * s2d);
            sy = float(cy - (double(coords[i * 2 + 1]) - m_ty) * s2d);
            depth = float(m_dist);
        } else if (isXi) {
            const double dx = double(coords[i * 2]) - m_tx;
            const double dy = -m_ty;
            const double dz = double(coords[i * 2 + 1]) - m_tz;
            const double rx = dx * cyaw - dz * syaw;
            const double rz0 = dx * syaw + dz * cyaw;
            const double ry = dy * cp - rz0 * sp;
            const double rz = dy * sp + rz0 * cp;
            depth = float(rz + m_dist);
            if (depth <= 0.15f) continue;
            const double s = focal / depth;
            sx = float(cx + rx * s);
            sy = float(cy - ry * s);
        } else {
            const double dx = double(coords[i * static_cast<std::size_t>(stride)]) - m_tx;
            const double dy = double(coords[i * static_cast<std::size_t>(stride) + 1]) - m_ty;
            const double dz = double(coords[i * static_cast<std::size_t>(stride) + 2]) - m_tz;
            const double rx = dx * cyaw - dz * syaw;
            const double rz0 = dx * syaw + dz * cyaw;
            const double ry = dy * cp - rz0 * sp;
            const double rz = dy * sp + rz0 * cp;
            depth = float(rz + m_dist);
            if (depth <= 0.15f) continue;
            const double s = focal / depth;
            sx = float(cx + rx * s);
            sy = float(cy - ry * s);
        }
        const float d2 = (sx - mx) * (sx - mx) + (sy - my) * (sy - my);
        if (d2 < bestScore && (d2 < bestScore * 0.65f || depth < bestDepth)) {
            bestScore = d2;
            bestDepth = depth;
            bestId = int(i);
        }
    }
    return bestId;
}

void SpaceViewerItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverPos = event->position();
    if (!m_dragging) {
        const bool xiVisible = !m_xiAtoms.empty() && (m_viewMode == "xi" || m_showXiAtoms);
        const int xiHit = xiVisible ? pickXiAtomAt(m_hoverPos) : -1;
        if (xiHit >= 0) {
            const bool changed = (xiHit != m_hoverXiIdx || m_hoverId >= 0);
            m_hoverXiIdx = xiHit;
            m_hoverId = -1;
            m_hoverIsTrace = false;
            m_hoverTraceNote.clear();
            const QString nextSel = formatXiAtomSummary(xiHit);
            if (m_selectionText != nextSel) {
                if (!m_selectionFromXiHover && m_selectedXiIdx < 0) {
                    m_savedSelectionText = m_selectionText;
                }
                m_selectionText = nextSel;
                m_selectionFromXiHover = true;
                emit selectionChanged();
            }
            if (changed) update();
            event->accept();
            return;
        }

        bool dirty = false;
        if (m_hoverXiIdx >= 0) {
            m_hoverXiIdx = -1;
            dirty = true;
            if (m_selectionFromXiHover) {
                m_selectionFromXiHover = false;
                const QString restored = (m_selectedXiIdx >= 0 && m_selectedXiIdx < static_cast<int>(m_xiAtoms.size()))
                                             ? formatXiAtomSummary(m_selectedXiIdx)
                                             : m_savedSelectionText;
                if (m_selectionText != restored) {
                    m_selectionText = restored;
                    emit selectionChanged();
                }
            }
        }
        if (m_bundle) {
            bool isTr = false;
            QString note;
            const int nid = pickPointAt(m_hoverPos, isTr, note);
            if (nid != m_hoverId || isTr != m_hoverIsTrace) {
                m_hoverId = nid;
                m_hoverIsTrace = isTr;
                m_hoverTraceNote = note;
                dirty = true;
            }
        }
        if (dirty) update();
    }
    event->accept();
}

void SpaceViewerItem::hoverLeaveEvent(QHoverEvent *event) {
    m_hoverPos = QPointF(-1.0, -1.0);
    bool dirty = false;
    if (m_hoverId >= 0) {
        m_hoverId = -1;
        dirty = true;
    }
    if (m_hoverXiIdx >= 0) {
        m_hoverXiIdx = -1;
        dirty = true;
        if (m_selectionFromXiHover) {
            m_selectionFromXiHover = false;
            const QString restored = (m_selectedXiIdx >= 0 && m_selectedXiIdx < static_cast<int>(m_xiAtoms.size()))
                                         ? formatXiAtomSummary(m_selectedXiIdx)
                                         : m_savedSelectionText;
            if (m_selectionText != restored) {
                m_selectionText = restored;
                emit selectionChanged();
            }
        }
    }
    if (dirty) update();
    event->accept();
}

void SpaceViewerItem::mousePressEvent(QMouseEvent *event) {
    m_flying = false;
    m_downPos = event->position();
    m_lastMouse = m_downPos;
    m_dragging = true;
    m_panning = (event->button() == Qt::RightButton)
                || (m_viewMode == "A2")
                || (event->modifiers() & Qt::ShiftModifier);
    event->accept();
}

void SpaceViewerItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) {
        event->ignore();
        return;
    }
    const QPointF d = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    if (m_panning) {
        const double panScale = m_dist / std::max(200.0, std::min(width(), height()));
        if (m_viewMode == "A2") {
            m_tx -= d.x() * panScale;
            m_ty += d.y() * panScale;
        } else {
            const double sy = std::sin(m_yaw), cy = std::cos(m_yaw);
            const double sp = std::sin(m_pitch), cp = std::cos(m_pitch);
            m_tx -= (d.x() * cy + d.y() * sy * sp) * panScale;
            m_ty += (d.y() * cp) * panScale;
            m_tz -= (-d.x() * sy + d.y() * cy * sp) * panScale;
        }
    } else {
        m_yaw += d.x() * 0.0085;
        m_pitch = std::clamp(m_pitch - d.y() * 0.0075, -1.45, 1.45);
    }
    update();
    event->accept();
}

void SpaceViewerItem::mouseReleaseEvent(QMouseEvent *event) {
    if (!m_dragging) {
        event->ignore();
        return;
    }
    m_dragging = false;
    const QPointF delta = event->position() - m_downPos;
    if (std::hypot(delta.x(), delta.y()) < 5.0 && event->button() == Qt::LeftButton) {
        const bool xiVisible = !m_xiAtoms.empty() && (m_viewMode == "xi" || m_showXiAtoms);
        const int xiHit = xiVisible ? pickXiAtomAt(event->position()) : -1;
        if (xiHit >= 0) {
            m_focusId = -1;
            m_showingNNStar = false;
            m_hasMatches = false;
            m_matchMask.clear();
            m_matchList.clear();
            m_selectedXiIdx = xiHit;
            m_selectionFromXiHover = false;
            m_savedSelectionText.clear();
            m_selectionText = formatXiAtomSummary(xiHit);
            emit selectionChanged();
            update();
        } else if (m_bundle) {
            bool isTr = false;
            QString note;
            const int hit = pickPointAt(event->position(), isTr, note);
            if (hit >= 0) selectNeighbors(hit);
            else clearSelection();
        } else {
            clearSelection();
        }
    }
    event->accept();
}

void SpaceViewerItem::mouseDoubleClickEvent(QMouseEvent *event) {
    resetCamera();
    event->accept();
}

void SpaceViewerItem::wheelEvent(QWheelEvent *event) {
    m_flying = false;
    const double dy = event->angleDelta().y();
    m_dist = std::clamp(m_dist * (dy > 0 ? 0.89 : 1.12), 0.35, 6.0);
    update();
    event->accept();
}

void SpaceViewerItem::drawXiFloorGrid(QPainter *p, int W, int H) const {
    const bool light = (m_bgColor.lightnessF() > 0.5);
    QColor gridCol = light ? QColor(20, 20, 22, 42) : QColor(242, 242, 245, 34);
    p->setPen(QPen(gridCol, 1.0));
    p->setBrush(Qt::NoBrush);

    for (int i = -2; i <= 2; ++i) {
        const float u = float(i) * 0.50f;
        float x0, y0, d0, x1, y1, d1;
        if (projectPoint(u, 0.f, -1.0f, W, H, x0, y0, d0) &&
            projectPoint(u, 0.f, 1.0f, W, H, x1, y1, d1)) {
            p->drawLine(QPointF(x0, y0), QPointF(x1, y1));
        }
        if (projectPoint(-1.0f, 0.f, u, W, H, x0, y0, d0) &&
            projectPoint(1.0f, 0.f, u, W, H, x1, y1, d1)) {
            p->drawLine(QPointF(x0, y0), QPointF(x1, y1));
        }
    }

    QColor ringCol = light ? QColor(4, 120, 87, 85) : QColor(16, 185, 129, 72);
    p->setPen(QPen(ringCol, 1.0, Qt::DashLine));
    QPainterPath ring;
    constexpr int kRingSegs = 48;
    bool ringOpen = false;
    for (int s = 0; s <= kRingSegs; ++s) {
        const float ang = float(s) * (2.f * float(kPi) / float(kRingSegs));
        float sx, sy, dp;
        if (projectPoint(1.04f * std::cos(ang), 0.f, 1.04f * std::sin(ang), W, H, sx, sy, dp)) {
            if (!ringOpen) {
                ring.moveTo(QPointF(sx, sy));
                ringOpen = true;
            } else {
                ring.lineTo(QPointF(sx, sy));
            }
        } else {
            ringOpen = false;
        }
    }
    p->drawPath(ring);

    float ax0, ay0, ad0, ax1, ay1, ad1;
    if (projectPoint(-1.05f, 0.f, 1.05f, W, H, ax0, ay0, ad0) &&
        projectPoint(-1.05f, 0.95f, 1.05f, W, H, ax1, ay1, ad1)) {
        p->setPen(QPen(light ? QColor(4, 120, 87, 175) : QColor(52, 211, 153, 150), 1.2));
        p->drawLine(QPointF(ax0, ay0), QPointF(ax1, ay1));
        QFont gf(QStringLiteral("monospace"), 7, QFont::Bold);
        p->setFont(gf);
        p->setPen(light ? QColor("#047857") : QColor("#34D399"));
        p->drawText(QPointF(ax1 + 5.0, ay1 + 3.0), QString::fromUtf8("ξ ELEV (1−cos)"));
        p->setPen(light ? QColor("#5C5B54") : QColor("#8E8E98"));
        p->drawText(QPointF(ax0 + 5.0, ay0 + 3.0), QStringLiteral("FLOOR"));
    }
}

void SpaceViewerItem::drawXiAtomsLayer(QPainter *p, int W, int H) const {
    if (m_xiAtoms.empty()) return;
    const bool isXi = (m_viewMode == "xi");
    const int nAtoms = static_cast<int>(m_xiAtoms.size());

    struct ProjXi {
        int idx = -1;
        float bx = 0.f, by = 0.f, bdp = 0.f;
        float fx = 0.f, fy = 0.f, fdp = 0.f;
        bool beaconOk = false;
        bool floorOk = false;
        bool fired = false;
    };
    std::vector<ProjXi> proj(static_cast<std::size_t>(nAtoms));
    for (int i = 0; i < nAtoms; ++i) {
        auto &pr = proj[static_cast<std::size_t>(i)];
        pr.idx = i;
        float wx = 0.f, wy = 0.f, wz = 0.f;
        xiAtomCoordsFor(i, wx, wy, wz);
        pr.beaconOk = projectPoint(wx, wy, wz, W, H, pr.bx, pr.by, pr.bdp);
        if (isXi) {
            const auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
            pr.floorOk = projectPoint(a.floorX, 0.f, a.floorY, W, H, pr.fx, pr.fy, pr.fdp);
        }
    }

    // 1. Subtle vertical drop-lines from each elevated ξ atom straight down to its (x, y, 0) floor footprint
    if (isXi) {
        for (int i = 0; i < nAtoms; ++i) {
            const auto &pr = proj[static_cast<std::size_t>(i)];
            if (!pr.beaconOk || !pr.floorOk) continue;
            const auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
            const bool isActive = (i == m_hoverXiIdx || i == m_selectedXiIdx);
            QColor col = xiStatusColor(a.status);
            QColor dropCol = col;
            dropCol.setAlpha(isActive ? 205 : 78);
            QPen dropPen(dropCol, isActive ? 1.5 : 0.9, isActive ? Qt::SolidLine : Qt::DashLine, Qt::RoundCap);
            p->setPen(dropPen);
            p->drawLine(QPointF(pr.bx, pr.by), QPointF(pr.fx, pr.fy));

            QColor footCol = col;
            footCol.setAlpha(isActive ? 215 : 112);
            p->setPen(Qt::NoPen);
            p->setBrush(footCol);
            p->drawEllipse(QPointF(pr.fx, pr.fy), isActive ? 3.2 : 1.9, isActive ? 3.2 : 1.9);
        }
    }

    // 2. Subtle lime (#84CC16) firing arcs from live trace tokens on the floor up to matching elevated ξ atoms
    if (m_bundle && m_traceEnabled && !m_traceSteps.empty()) {
        const int T = static_cast<int>(m_traceSteps.size());
        const int doneCount = m_pbActive
                                  ? std::clamp(m_pbStep + (m_pbClockMs >= 520.0 ? 1 : 0), 0, T)
                                  : T;
        std::unordered_map<int, int> traceById;
        std::unordered_map<std::string, int> traceByText;
        traceById.reserve(static_cast<std::size_t>(doneCount) * 2);
        for (int t = 0; t < doneCount; ++t) {
            const auto &s = m_traceSteps[static_cast<std::size_t>(t)];
            if (s.winId >= 0) traceById[s.winId] = t;
            const std::string key = normalizeTokKey(s.winTok.toStdString());
            if (!key.empty()) traceByText[key] = t;
        }

        const double wave = 0.72 + 0.28 * std::sin(2.0 * kPi * (0.25 - m_animPhase));
        for (int i = 0; i < nAtoms; ++i) {
            auto &pr = proj[static_cast<std::size_t>(i)];
            if (!pr.beaconOk) continue;
            const auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
            std::vector<int> matchedSteps;
            for (int tid : a.nearestTokenIds) {
                auto it = traceById.find(tid);
                if (it != traceById.end()) {
                    if (std::find(matchedSteps.begin(), matchedSteps.end(), it->second) == matchedSteps.end()) {
                        matchedSteps.push_back(it->second);
                        if (matchedSteps.size() >= 3) break;
                    }
                }
            }
            if (matchedSteps.empty()) {
                for (const QString &txt : a.nearestTokenTexts) {
                    const std::string key = normalizeTokKey(txt.toStdString());
                    if (key.empty()) continue;
                    auto it = traceByText.find(key);
                    if (it != traceByText.end()) {
                        if (std::find(matchedSteps.begin(), matchedSteps.end(), it->second) == matchedSteps.end()) {
                            matchedSteps.push_back(it->second);
                            if (matchedSteps.size() >= 3) break;
                        }
                    }
                }
            }
            for (int tsIdx : matchedSteps) {
                const auto &s = m_traceSteps[static_cast<std::size_t>(tsIdx)];
                float tx = 0.f, ty = 0.f, tz = 0.f, tsx = 0.f, tsy = 0.f, tdp = 0.f;
                coordsFor(s.winId, tx, ty, tz);
                if (!projectPoint(tx, ty, tz, W, H, tsx, tsy, tdp)) continue;

                const QPointF p0(tsx, tsy);
                const QPointF p1(pr.bx, pr.by);
                const QPointF mid = (p0 + p1) * 0.5;
                const double segLen = std::hypot(p1.x() - p0.x(), p1.y() - p0.y());
                const QPointF ctrl(mid.x(), mid.y() - std::min(segLen * 0.25, 42.0));

                QPainterPath arc;
                arc.moveTo(p0);
                arc.quadTo(ctrl, p1);

                p->setBrush(Qt::NoBrush);
                p->setPen(QPen(QColor(132, 204, 22, int(56 * wave)), 3.8, Qt::SolidLine, Qt::RoundCap));
                p->drawPath(arc);
                p->setPen(QPen(QColor(132, 204, 22, int(208 * wave)), 1.5, Qt::SolidLine, Qt::RoundCap));
                p->drawPath(arc);
                pr.fired = true;
            }
        }
    }

    // 3. Depth-sorted glowing diamond beacons (back-to-front by camera depth)
    std::vector<int> drawOrder;
    drawOrder.reserve(static_cast<std::size_t>(nAtoms));
    for (int i = 0; i < nAtoms; ++i) {
        if (proj[static_cast<std::size_t>(i)].beaconOk) drawOrder.push_back(i);
    }
    std::sort(drawOrder.begin(), drawOrder.end(), [&](int a, int b) {
        return proj[static_cast<std::size_t>(a)].bdp > proj[static_cast<std::size_t>(b)].bdp;
    });

    for (int i : drawOrder) {
        const auto &pr = proj[static_cast<std::size_t>(i)];
        if (pr.bx < -24.f || pr.bx > float(W) + 24.f || pr.by < -24.f || pr.by > float(H) + 24.f) continue;
        const auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
        const bool isActive = (i == m_hoverXiIdx || i == m_selectedXiIdx);
        const QColor col = xiStatusColor(a.status);

        const double aurocNorm = std::clamp((double(a.auroc) - 0.5) * 2.0, 0.0, 1.0);
        const double rad = 4.2 + 4.4 * aurocNorm + (isActive ? 2.0 : 0.0);
        const QPointF pt(pr.bx, pr.by);

        // Soft status glow halo
        QColor halo = col;
        halo.setAlpha(isActive ? 135 : 64);
        p->setPen(Qt::NoPen);
        p->setBrush(halo);
        p->drawEllipse(pt, rad + 3.8, rad + 3.8);

        // Lime outer firing ring when stimulated by live trace
        if (pr.fired) {
            p->setBrush(Qt::NoBrush);
            p->setPen(QPen(QColor(QStringLiteral("#84CC16")), 1.6));
            p->drawEllipse(pt, rad + 5.2, rad + 5.2);
        }

        // Crisp 4-point diamond beacon
        const QPolygonF dia = {
            QPointF(pt.x(), pt.y() - rad),
            QPointF(pt.x() + rad * 0.84, pt.y()),
            QPointF(pt.x(), pt.y() + rad),
            QPointF(pt.x() - rad * 0.84, pt.y())
        };
        p->setBrush(col);
        p->setPen(QPen(isActive ? QColor(QStringLiteral("#FFFFFF")) : col.lighter(150), isActive ? 2.0 : 1.1));
        p->drawPolygon(dia);

        // Bright center specular dot
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(255, 255, 255, 210));
        p->drawEllipse(pt, 1.4, 1.4);
    }

    // 4. Compact monospace labels for top atoms (status -> AUROC -> elevation), always prioritizing active/fired
    std::vector<int> labelOrder = drawOrder;
    std::sort(labelOrder.begin(), labelOrder.end(), [&](int a, int b) {
        const bool aAct = (a == m_hoverXiIdx || a == m_selectedXiIdx);
        const bool bAct = (b == m_hoverXiIdx || b == m_selectedXiIdx);
        if (aAct != bAct) return aAct;
        const bool aFire = proj[static_cast<std::size_t>(a)].fired;
        const bool bFire = proj[static_cast<std::size_t>(b)].fired;
        if (aFire != bFire) return aFire;
        const auto &aa = m_xiAtoms[static_cast<std::size_t>(a)];
        const auto &ab = m_xiAtoms[static_cast<std::size_t>(b)];
        const int ra = xiStatusRank(aa.status), rb = xiStatusRank(ab.status);
        if (ra != rb) return ra > rb;
        if (std::abs(aa.auroc - ab.auroc) > 1e-3f) return aa.auroc > ab.auroc;
        return aa.elevation > ab.elevation;
    });

    const bool light = (m_bgColor.lightnessF() > 0.5);
    QFont xf(QStringLiteral("monospace"), 8, QFont::DemiBold);
    QFontMetrics xfm(xf);
    p->setFont(xf);
    std::vector<QRectF> placed;
    placed.reserve(28);
    int labeled = 0;
    const QColor pillBg = light ? QColor(236, 235, 230, 238) : QColor(9, 9, 12, 236);

    for (int i : labelOrder) {
        const bool isActive = (i == m_hoverXiIdx || i == m_selectedXiIdx);
        if (labeled >= 24 && !isActive && !proj[static_cast<std::size_t>(i)].fired) break;
        const auto &pr = proj[static_cast<std::size_t>(i)];
        if (pr.bx < 24.f || pr.bx > float(W) - 48.f || pr.by < 44.f || pr.by > float(H) - 34.f) continue;

        const auto &a = m_xiAtoms[static_cast<std::size_t>(i)];
        const QString rawName = (a.label.isEmpty() ? a.atomId : a.label).left(22);
        const QString lbl = rawName.startsWith(QString::fromUtf8("ξ"))
                                ? rawName
                                : (QString::fromUtf8("ξ ") + rawName);
        const double tw = xfm.horizontalAdvance(lbl) + 8.0;
        const double th = 14.0;
        const QRectF box(pr.bx - tw * 0.5, pr.by - 21.0, tw, th);
        bool overlap = false;
        if (!isActive) {
            for (const QRectF &ex : placed) {
                if (box.adjusted(-3, -2, 3, 2).intersects(ex)) {
                    overlap = true;
                    break;
                }
            }
        }
        if (overlap) continue;
        placed.push_back(box);

        QColor col = pr.fired ? QColor(light ? QStringLiteral("#4D7C0F") : QStringLiteral("#84CC16")) : xiStatusColor(a.status);
        if (light && col.lightnessF() > 0.48) col = col.darker(150);
        p->setBrush(pillBg);
        p->setPen(QPen(col, isActive ? 1.5 : 1.0));
        p->drawRect(box);
        p->setPen(isActive ? (light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"))) : col);
        p->drawText(box, Qt::AlignCenter, lbl);
        ++labeled;
    }
}

void SpaceViewerItem::paint(QPainter *p) {
    const int W = std::max(1, int(width()));
    const int H = std::max(1, int(height()));
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));

    // 1. Rebuild matte architectural backdrop cache on resize or theme change
    if (W != m_bgW || H != m_bgH || m_bgDirty) {
        m_bgW = W;
        m_bgH = H;
        m_bgDirty = false;
        m_bg = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        m_fb = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        QPainter bp(&m_bg);
        bp.fillRect(0, 0, W, H, m_bgColor);
    }

    const bool is2D = (m_viewMode == "A2");
    const bool isXi = (m_viewMode == "xi");

    if (!m_bundle && !(isXi && !m_xiAtoms.empty())) {
        p->drawImage(0, 0, m_bg);
        p->setPen(inkMuted);
        p->setFont(QFont("monospace", 11));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, m_statusText);
        return;
    }

    if (m_bundle) {
        // 2. Copy cached background into framebuffer & rasterize all ~248K depth-fogged tokens!
        std::memcpy(m_fb.bits(), m_bg.constBits(), std::size_t(m_fb.sizeInBytes()));
        auto *pixels = reinterpret_cast<std::uint32_t *>(m_fb.bits());
        const int stridePx = m_fb.bytesPerLine() / 4;

        const bool traceDim = m_traceEnabled && !m_traceSteps.empty();
        const double cx = W * 0.5, cy = H * 0.5;
        const double scaleBase = 0.44 * std::min(W, H);
        const double syaw = std::sin(m_yaw), cyaw = std::cos(m_yaw);
        const double sp = std::sin(m_pitch), cp = std::cos(m_pitch);
        const double focal = scaleBase * 2.35;
        const double s2d = (scaleBase * 2.2) / std::max(0.25, m_dist);

        const float uNear = std::max(0.15f, float(m_dist) - 0.85f);
        const float uFar = float(m_dist) + 1.15f;
        const float baseAlpha = m_hasMatches ? 0.08f : (traceDim ? 0.10f : (isXi ? 0.56f : 0.72f));

        const float *coords = (m_viewMode == "A3L") ? m_bundle->a3l.data()
                            : ((is2D || isXi) ? m_bundle->a2.data() : m_bundle->a3.data());
        const int cstride = (is2D || isXi) ? 2 : 3;
        const std::size_t N = m_bundle->n;
        const auto *cats = m_bundle->cat.data();
        const auto *lut = m_colorLut.data();
        const auto *hid = m_catHidden.data();
        const int nHid = int(m_catHidden.size());

        for (std::size_t i = 0; i < N; ++i) {
            const std::uint8_t cat = cats[i];
            const bool isMatch = m_hasMatches && m_matchMask[i];
            if (!isMatch && cat < nHid && hid[cat]) continue;

            int px, py;
            float fog = 0.f;
            if (is2D) {
                px = int(cx + (double(coords[i * 2]) - m_tx) * s2d);
                py = int(cy - (double(coords[i * 2 + 1]) - m_ty) * s2d);
            } else if (isXi) {
                const double dx = double(coords[i * 2]) - m_tx;
                const double dy = -m_ty;
                const double dz = double(coords[i * 2 + 1]) - m_tz;
                const double rx = dx * cyaw - dz * syaw;
                const double rz0 = dx * syaw + dz * cyaw;
                const double ry = dy * cp - rz0 * sp;
                const double rz = dy * sp + rz0 * cp;
                const float depth = float(rz + m_dist);
                if (depth <= 0.15f) continue;
                const double s = focal / double(depth);
                px = int(cx + rx * s);
                py = int(cy - ry * s);
                fog = smoothstepf(uNear, uFar, depth);
            } else {
                const double dx = double(coords[i * static_cast<std::size_t>(cstride)]) - m_tx;
                const double dy = double(coords[i * static_cast<std::size_t>(cstride) + 1]) - m_ty;
                const double dz = double(coords[i * static_cast<std::size_t>(cstride) + 2]) - m_tz;
                const double rx = dx * cyaw - dz * syaw;
                const double rz0 = dx * syaw + dz * cyaw;
                const double ry = dy * cp - rz0 * sp;
                const double rz = dy * sp + rz0 * cp;
                const float depth = float(rz + m_dist);
                if (depth <= 0.15f) continue;
                const double s = focal / double(depth);
                px = int(cx + rx * s);
                py = int(cy - ry * s);
                fog = smoothstepf(uNear, uFar, depth);
            }
            if (px < 1 || px >= W - 2 || py < 1 || py >= H - 2) continue;

            if (isMatch) continue;  // Draw highlighted matches on top after base cloud

            const std::uint32_t rgb = lut[i];
            float r = float((rgb >> 16) & 0xFFu);
            float g = float((rgb >> 8) & 0xFFu);
            float b = float(rgb & 0xFFu);
            if (light) {
                // Deepen pastel LUT colors into crisp pigment ink over matte daylight stone
                r *= 0.60f;
                g *= 0.60f;
                b *= 0.60f;
            }
            if (!is2D && fog > 0.001f) {
                const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
                const float sat = fog * 0.60f;
                const float dim = light ? (1.0f + 0.35f * fog) : (1.0f - 0.45f * fog);
                r = std::min(220.f, (r + (lum - r) * sat) * dim);
                g = std::min(220.f, (g + (lum - g) * sat) * dim);
                b = std::min(220.f, (b + (lum - b) * sat) * dim);
            }
            const int a = int(baseAlpha * (1.0f - 0.60f * fog) * 255.0f);
            const int ri = int(r), gi = int(g), bi = int(b);
            std::uint32_t *row0 = pixels + py * stridePx + px;
            blendPixel(row0, ri, gi, bi, a);
            if (!m_hasMatches && !traceDim && fog < 0.45f) {
                const int a2 = a >> 2;
                blendPixel(row0 + 1, ri, gi, bi, a2);
                blendPixel(row0 + stridePx, ri, gi, bi, a2);
            }
        }

        p->drawImage(0, 0, m_fb);
        if (isXi) {
            drawXiFloorGrid(p, W, H);
        }

        // 3. Geodesic Distortion Neighbor Star (Viridis filaments from clicked token -> 30 true PCA-128 NNs)
        if (m_showingNNStar && m_focusId >= 0 && std::uint32_t(m_focusId) < m_bundle->n) {
            float fx, fy, fz, fsx, fsy, fdp;
            coordsFor(m_focusId, fx, fy, fz);
            if (projectPoint(fx, fy, fz, W, H, fsx, fsy, fdp)) {
                const std::size_t K = m_bundle->kNn;
                for (std::size_t k = 0; k < K; ++k) {
                    const int nb = int(m_bundle->nnIds[std::size_t(m_focusId) * K + k]);
                    const double sim = double(m_bundle->nnSimU16[std::size_t(m_focusId) * K + k]) / 65535.0;
                    float nx, ny, nz, nsx, nsy, ndp;
                    coordsFor(nb, nx, ny, nz);
                    if (!projectPoint(nx, ny, nz, W, H, nsx, nsy, ndp)) continue;
                    const std::uint32_t rgb = viridisRgb(sim);
                    const double pulse = 0.65 + 0.35 * std::sin(2.0 * kPi * (double(k) * 0.08 - m_animPhase));
                    QColor lc((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff, int((110 + 95 * sim) * pulse));
                    p->setPen(QPen(lc, 1.35));
                    p->drawLine(QPointF(fsx, fsy), QPointF(nsx, nsy));
                }
            }
        }

        // 4. Highlighted search / neighbor points + floating labels (capped to crisp density)
        if (m_hasMatches) {
            QFont lf("monospace", 8);
            QFontMetrics lfm(lf);
            p->setFont(lf);
            std::vector<QRectF> placedBoxes;
            placedBoxes.reserve(40);
            int labeled = 0;

            for (int id : m_matchList) {
                float wx, wy, wz, sx, sy, dp;
                coordsFor(id, wx, wy, wz);
                if (!projectPoint(wx, wy, wz, W, H, sx, sy, dp)) continue;
                if (sx < -20 || sx > W + 20 || sy < -20 || sy > H + 20) continue;
                const bool isFocus = (id == m_focusId);
                p->setPen(Qt::NoPen);
                p->setBrush(isFocus ? QColor("#FFFFFF") : m_accent.lighter(120));
                const double rad = isFocus ? 5.5 : 3.2;
                p->drawEllipse(QPointF(sx, sy), rad, rad);

                if (labeled < 32 || isFocus) {
                    const QString txt = cleanTokDisplay(m_bundle->tokenAt(id));
                    const QRectF box(sx - lfm.horizontalAdvance(txt) * 0.5 - 3, sy - 18,
                                     lfm.horizontalAdvance(txt) + 6, 14);
                    bool overlap = false;
                    if (!isFocus) {
                        for (const QRectF &b : placedBoxes) {
                            if (b.intersects(box)) { overlap = true; break; }
                        }
                    }
                    if (!overlap) {
                        placedBoxes.push_back(box);
                        const QColor pillBg = light ? QColor(236, 235, 230, 240) : QColor(9, 9, 12, 236);
                        p->setBrush(isFocus ? inkHi : pillBg);
                        QColor pillBorder = m_accent;
                        pillBorder.setAlpha(210);
                        p->setPen(QPen(isFocus ? inkHi : pillBorder, 1.0));
                        p->drawRect(box);
                        p->setPen(isFocus ? (light ? QColor("#F2F1EC") : QColor("#050507")) : inkHi);
                        p->drawText(box, Qt::AlignCenter, txt);
                        ++labeled;
                    }
                }
            }
        }

        // 5. Compact Semantic Region Labels (auto-dim behind active trace, hide scattered regions)
        if (m_showRegions && !m_hasMatches) {
            QFont rf("sans-serif", 9, QFont::DemiBold);
            QFontMetrics rfm(rf);
            p->setFont(rf);
            struct RegDraw {
                const SpaceBundle::RegionInfo *r;
                float sx, sy, spread;
            };
            std::vector<RegDraw> rlist;
            for (const auto &reg : m_bundle->regions) {
                if (reg.size < 300 || reg.label.isEmpty()) continue;
                const auto &rp = (m_viewMode == "A3L") ? reg.posA3L
                               : ((is2D || isXi) ? reg.posA2 : reg.posA3);
                if (rp.spread > 0.24f) continue;
                float sx, sy, dp;
                const float rxW = rp.x;
                const float ryW = isXi ? 0.f : rp.y;
                const float rzW = isXi ? rp.y : rp.z;
                if (!projectPoint(rxW, ryW, rzW, W, H, sx, sy, dp)) continue;
                if (sx < 36 || sx > W - 190 || sy < 48 || sy > H - 36) continue;
                rlist.push_back({&reg, sx, sy, rp.spread});
            }
            std::sort(rlist.begin(), rlist.end(), [](const RegDraw &a, const RegDraw &b) {
                return a.spread < b.spread;
            });
            std::vector<QRectF> boxes;
            int drawn = 0;
            for (const auto &rd : rlist) {
                if (drawn >= 26) break;
                const int tw = rfm.horizontalAdvance(rd.r->label);
                QRectF box(rd.sx - tw * 0.5 - 4, rd.sy - 8, tw + 8, 16);
                bool hit = false;
                for (const QRectF &b : boxes) if (b.intersects(box)) { hit = true; break; }
                if (hit) continue;
                boxes.push_back(box);
                const double alphaF = std::clamp((1.0 - double(rd.spread) / 0.24) * 0.72 + 0.20, 0.15, 0.92)
                                      * (traceDim ? 0.30 : (isXi ? 0.55 : 1.0));
                if (!light) {
                    p->setPen(QColor(8, 11, 16, int(alphaF * 220)));
                    p->drawText(box.translated(1, 1), Qt::AlignCenter, rd.r->label);
                }
                p->setPen(light ? QColor(20, 20, 22, int(alphaF * 235)) : QColor(224, 234, 246, int(alphaF * 255)));
                p->drawText(box, Qt::AlignCenter, rd.r->label);
                ++drawn;
            }
        }

        // 6. Live Trace Through Embedded Space (Main Line + Arched Bezier Depth Branches + 4D Playback!)
        if (m_traceEnabled && !m_traceSteps.empty()) {
            const int T = int(m_traceSteps.size());
            const int doneCount = m_pbActive
                                      ? std::clamp(m_pbStep + (m_pbClockMs >= 520.0 ? 1 : 0), 0, T)
                                      : T;

            auto drawBranchCurve = [&](const QPointF &srcPt, const QPointF &dstPt, const QColor &col, double alpha, double rayU) {
                const QPointF mid = (srcPt + dstPt) * 0.5;
                QPointF dir(mid.x() - cx, mid.y() - cy);
                const double dlen = std::hypot(dir.x(), dir.y());
                if (dlen > 1.0) dir /= dlen;
                else dir = QPointF(0.0, -1.0);
                const double segLen = std::hypot(dstPt.x() - srcPt.x(), dstPt.y() - srcPt.y());
                const QPointF ctrl = mid + dir * std::min(segLen * 0.20, 36.0);

                QPainterPath path;
                path.moveTo(srcPt);
                const int segs = 8;
                for (int s = 1; s <= segs; ++s) {
                    const double u = (double(s) / segs) * rayU;
                    const double om = 1.0 - u;
                    const QPointF q = om * om * srcPt + 2.0 * om * u * ctrl + u * u * dstPt;
                    path.lineTo(q);
                }
                const double wave = 0.72 + 0.28 * std::sin(2.0 * kPi * (0.25 - m_animPhase));
                QColor c = col;
                c.setAlpha(std::clamp(int(alpha * wave * 255.0), 18, 240));
                p->setPen(QPen(c, 1.35));
                p->setBrush(Qt::NoBrush);
                p->drawPath(path);
            };

            // 6a. Branches (either all positions in static trace, or active step in 4D playback!)
            if (!m_pbActive) {
                for (int t = 0; t < T; ++t) {
                    const auto &s = m_traceSteps[static_cast<std::size_t>(t)];
                    float wx, wy, wz, dstX, dstY, ddp;
                    coordsFor(s.winId, wx, wy, wz);
                    if (!projectPoint(wx, wy, wz, W, H, dstX, dstY, ddp)) continue;
                    for (const auto &b : s.branches) {
                        float bx, by, bz, bsx, bsy, bdp;
                        coordsFor(b.id, bx, by, bz);
                        if (!projectPoint(bx, by, bz, W, H, bsx, bsy, bdp)) continue;
                        const QColor col = depthColor(double(b.meanDepth) / 3.0, m_accent);
                        const double al = std::clamp(0.12 + 0.80 * std::sqrt(double(b.prob)), 0.12, 0.92);
                        drawBranchCurve(QPointF(bsx, bsy), QPointF(dstX, dstY), col, al * 0.75, 1.0);
                        QColor nc = col;
                        nc.setAlpha(int(al * 230));
                        p->setPen(Qt::NoPen);
                        p->setBrush(nc);
                        p->drawEllipse(QPointF(bsx, bsy), 2.0 + 3.0 * std::sqrt(double(b.prob)),
                                       2.0 + 3.0 * std::sqrt(double(b.prob)));
                    }
                }
            } else if (m_pbStep >= 0 && m_pbStep < T) {
                const auto &s = m_traceSteps[static_cast<std::size_t>(m_pbStep)];
                float wx, wy, wz, dstX, dstY, ddp;
                coordsFor(s.winId, wx, wy, wz);
                if (projectPoint(wx, wy, wz, W, H, dstX, dstY, ddp)) {
                    const double rayU = std::clamp((m_pbClockMs - 260.0) / 260.0, 0.0, 1.0);
                    const double fade = (m_pbClockMs > 560.0) ? std::max(0.0, 1.0 - (m_pbClockMs - 560.0) / 200.0) : 1.0;
                    for (const auto &b : s.branches) {
                        const double appearMs = double(b.meanDepth) * 80.0;
                        if (m_pbClockMs < appearMs) continue;
                        float bx, by, bz, bsx, bsy, bdp;
                        coordsFor(b.id, bx, by, bz);
                        if (!projectPoint(bx, by, bz, W, H, bsx, bsy, bdp)) continue;
                        const QColor col = depthColor(double(b.meanDepth) / 3.0, m_accent);
                        const double al = std::clamp(0.25 + 0.75 * std::sqrt(double(b.prob)), 0.25, 1.0) * fade;
                        if (rayU > 0.01)
                            drawBranchCurve(QPointF(bsx, bsy), QPointF(dstX, dstY), col, al, rayU);
                        QColor nc = col;
                        nc.setAlpha(int(al * 255));
                        p->setPen(Qt::NoPen);
                        p->setBrush(nc);
                        const double r = 3.5 + 4.5 * std::sqrt(double(b.prob));
                        p->drawEllipse(QPointF(bsx, bsy), r, r);
                    }
                    if (rayU >= 0.95 && fade > 0.05) {
                        const double f = (T > 1) ? double(m_pbStep) / double(T - 1) : 0.0;
                        QColor glow = posColor(f, m_accent);
                        glow.setAlpha(int(120 * fade));
                        p->setPen(Qt::NoPen);
                        p->setBrush(glow);
                        p->drawEllipse(QPointF(dstX, dstY), 12.0, 12.0);
                    }
                }
            }

            // 6b. Main prediction trajectory line (marching dashes colored by sequence position!)
            for (int t = 0; t + 1 < doneCount; ++t) {
                float ax, ay, az, bx, by, bz, sax, say, sbx, sby, da, db;
                coordsFor(m_traceSteps[static_cast<std::size_t>(t)].winId, ax, ay, az);
                coordsFor(m_traceSteps[static_cast<std::size_t>(t + 1)].winId, bx, by, bz);
                if (!projectPoint(ax, ay, az, W, H, sax, say, da) ||
                    !projectPoint(bx, by, bz, W, H, sbx, sby, db)) continue;
                const double f0 = (T > 1) ? double(t) / double(T - 1) : 0.0;
                const double f1 = (T > 1) ? double(t + 1) / double(T - 1) : 1.0;
                QLinearGradient lg(QPointF(sax, say), QPointF(sbx, sby));
                lg.setColorAt(0.0, posColor(f0, m_accent));
                lg.setColorAt(1.0, posColor(f1, m_accent));
                QPen mp(QBrush(lg), 2.4, Qt::CustomDashLine, Qt::RoundCap);
                mp.setDashPattern({5.0, 2.5});
                mp.setDashOffset(-m_animPhase * 12.0);
                p->setPen(mp);
                p->drawLine(QPointF(sax, say), QPointF(sbx, sby));
            }

            // 6c. Main line nodes + floating labels
            QFont tf("monospace", 8, QFont::Bold);
            QFontMetrics tfm(tf);
            p->setFont(tf);
            std::vector<QRectF> tboxes;
            const QColor nodePillBg = light ? QColor(236, 235, 230, 238) : QColor(9, 9, 12, 236);
            for (int t = 0; t < doneCount; ++t) {
                const auto &s = m_traceSteps[static_cast<std::size_t>(t)];
                float wx, wy, wz, sx, sy, dp;
                coordsFor(s.winId, wx, wy, wz);
                if (!projectPoint(wx, wy, wz, W, H, sx, sy, dp)) continue;
                const double f = (T > 1) ? double(t) / double(T - 1) : 0.0;
                QColor col = posColor(f, m_accent);
                if (light && col.lightnessF() > 0.50) col = col.darker(145);
                const bool isLatest = (t == doneCount - 1);
                if (s.inThinking) {
                    p->setPen(QPen(QColor(232, 121, 168, 195), 1.2));
                    p->setBrush(Qt::NoBrush);
                    p->drawEllipse(QPointF(sx, sy), isLatest ? 8.5 : 6.2, isLatest ? 8.5 : 6.2);
                }
                p->setPen(QPen(inkHi, 1.0));
                p->setBrush(col);
                p->drawEllipse(QPointF(sx, sy), isLatest ? 5.5 : 3.8, isLatest ? 5.5 : 3.8);

                if (m_showTraceLabels) {
                    const QString lbl = cleanTokDisplay(s.winTok);
                    QRectF box(sx - tfm.horizontalAdvance(lbl) * 0.5 - 3, sy - 19,
                               tfm.horizontalAdvance(lbl) + 6, 14);
                    bool hit = false;
                    if (!isLatest) {
                        for (const QRectF &b : tboxes) if (b.intersects(box)) { hit = true; break; }
                    }
                    if (!hit) {
                        tboxes.push_back(box);
                        p->setBrush(nodePillBg);
                        p->setPen(QPen(col, 1.0));
                        p->drawRect(box);
                        p->setPen(col);
                        p->drawText(box, Qt::AlignCenter, lbl);
                    }
                }
            }
        }
    } else {
        p->drawImage(0, 0, m_bg);
        if (isXi) {
            drawXiFloorGrid(p, W, H);
        }
    }

    // 6.5. Space View C (ξ Elevation) — Elevated non-verbal ξ atoms, drop-lines & lime firing arcs
    if (!m_xiAtoms.empty() && (isXi || m_showXiAtoms)) {
        drawXiAtomsLayer(p, W, H);
    }

    // 7. Hover Tooltip Card (elevated ξ atom OR vocabulary token)
    if (m_hoverXiIdx >= 0 && m_hoverXiIdx < static_cast<int>(m_xiAtoms.size()) && m_hoverPos.x() >= 0) {
        const auto &a = m_xiAtoms[static_cast<std::size_t>(m_hoverXiIdx)];
        const QColor col = xiStatusColor(a.status);
        const QString rawName = a.label.isEmpty() ? a.atomId : a.label;
        const QString dispName = rawName.startsWith(QString::fromUtf8("ξ"))
                                     ? rawName
                                     : (QString::fromUtf8("ξ ") + rawName);
        const QString line1 = QString::fromUtf8("%1 · %2")
                                  .arg(dispName)
                                  .arg(a.status.isEmpty() ? QStringLiteral("candidate") : a.status);
        QStringList nearWords;
        for (int k = 0; k < std::min<int>(4, static_cast<int>(a.nearestTokenTexts.size())); ++k) {
            const QString t = cleanTokDisplay(a.nearestTokenTexts[k].trimmed());
            if (!t.isEmpty() && t != QLatin1String("(empty)")) nearWords.append(t);
        }
        if (nearWords.isEmpty() && m_bundle) {
            for (int k = 0; k < std::min<int>(4, static_cast<int>(a.nearestTokenIds.size())); ++k) {
                const int tid = a.nearestTokenIds[k];
                if (tid >= 0 && std::uint32_t(tid) < m_bundle->n) {
                    const QString t = cleanTokDisplay(m_bundle->tokenAt(tid).trimmed());
                    if (!t.isEmpty() && t != QLatin1String("(empty)")) nearWords.append(t);
                }
            }
        }
        const int distPct = int(std::round(std::clamp(double(a.elevation), 0.0, 1.0) * 100.0));
        const QString line2 = QStringLiteral("AUROC %1 · dist %2% · L%3 · near: %4")
                                  .arg(double(a.auroc), 0, 'f', 2)
                                  .arg(distPct)
                                  .arg(a.layer)
                                  .arg(nearWords.isEmpty() ? QStringLiteral("none") : nearWords.join(QStringLiteral(", ")));
        QFont f1("monospace", 9, QFont::Bold);
        QFont f2("monospace", 8);
        const int w1 = QFontMetrics(f1).horizontalAdvance(line1);
        const int w2 = QFontMetrics(f2).horizontalAdvance(line2);
        const double bw = std::max(40.0, std::min(double(std::max(64, W - 24)), double(std::max(w1, w2)) + 20.0));
        const double bh = 38.0;
        double bx = m_hoverPos.x() + 14.0;
        double by = m_hoverPos.y() + 14.0;
        if (bx + bw > W - 8.0) bx = m_hoverPos.x() - bw - 12.0;
        if (by + bh > H - 8.0) by = m_hoverPos.y() - bh - 12.0;
        bx = std::max(8.0, bx);
        by = std::max(8.0, by);

        const QRectF card(bx, by, bw, bh);
        p->setBrush(QColor(20, 20, 22, 246));
        p->setPen(QPen(QColor("#3C3C46"), 1.0));
        p->drawRect(card);
        p->fillRect(QRectF(bx, by, bw, 2.0), col);
        p->setFont(f1);
        p->setPen(col.lighter(135));
        p->drawText(QRectF(bx + 9, by + 5, bw - 18, 15), Qt::AlignLeft | Qt::AlignVCenter, line1);
        p->setFont(f2);
        p->setPen(QColor("#A8A79F"));
        p->drawText(QRectF(bx + 9, by + 21, bw - 18, 14), Qt::AlignLeft | Qt::AlignVCenter,
                    QFontMetrics(f2).elidedText(line2, Qt::ElideRight, int(bw - 18)));
    } else if (m_bundle && m_hoverId >= 0 && std::uint32_t(m_hoverId) < m_bundle->n && m_hoverPos.x() >= 0) {
        const QString tok = cleanTokDisplay(m_bundle->tokenAt(m_hoverId));
        const QString cat = m_bundle->categories.value(m_bundle->cat[static_cast<std::size_t>(m_hoverId)]);
        const auto &fidArr = (m_viewMode == "A3L") ? m_bundle->fidA3L
                           : ((is2D || isXi) ? m_bundle->fidA2 : m_bundle->fidA3);
        const QString line2 = m_hoverIsTrace
                                  ? m_hoverTraceNote
                                  : QString("id %1 · %2 · norm %3 · iso %4 · fid %5/15")
                                        .arg(m_hoverId).arg(cat)
                                        .arg(double(m_bundle->norm[static_cast<std::size_t>(m_hoverId)]), 0, 'f', 2)
                                        .arg(double(m_bundle->iso[static_cast<std::size_t>(m_hoverId)]), 0, 'f', 2)
                                        .arg(int(fidArr[static_cast<std::size_t>(m_hoverId)]));
        QFont f1("monospace", 9, QFont::Bold);
        QFont f2("monospace", 8);
        const int w1 = QFontMetrics(f1).horizontalAdvance(tok);
        const int w2 = QFontMetrics(f2).horizontalAdvance(line2);
        const double bw = std::max(w1, w2) + 18;
        const double bh = 38;
        double bx = m_hoverPos.x() + 14;
        double by = m_hoverPos.y() + 14;
        if (bx + bw > W - 8) bx = m_hoverPos.x() - bw - 12;
        if (by + bh > H - 8) by = m_hoverPos.y() - bh - 12;

        QRectF card(bx, by, bw, bh);
        p->setBrush(QColor(20, 20, 22, 246));
        p->setPen(QPen(QColor("#3C3C46"), 1.0));
        p->drawRect(card);
        p->fillRect(QRectF(bx, by, bw, 2.0), m_accent);
        p->setFont(f1);
        p->setPen(QColor("#F2F1EC"));
        p->drawText(QRectF(bx + 9, by + 5, bw - 18, 15), Qt::AlignLeft | Qt::AlignVCenter, tok);
        p->setFont(f2);
        p->setPen(QColor("#A8A79F"));
        p->drawText(QRectF(bx + 9, by + 21, bw - 18, 14), Qt::AlignLeft | Qt::AlignVCenter, line2);
    }
}

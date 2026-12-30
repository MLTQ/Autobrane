#include "tap_scope.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QRadialGradient>
#include <QWheelEvent>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;    // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;    // "ITOK"
constexpr std::uint32_t kXenoMagic = 0x4E455849u;   // "IXEN" (full-model cortical stack)
constexpr std::uint32_t kMetaMagic = 0x54454D49u;   // "IMET" (stream-start metadata)
constexpr std::uint32_t kLogitMagic = 0x474F4C49u;  // "ILOG" (per-token logit scalars)

struct TapHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint16_t num_taps;
    std::uint16_t hidden_dim;
    std::uint32_t seq;
    std::int32_t token_id;
    std::int32_t pos;
    std::uint16_t spec_accepted;
    std::uint16_t spec_width;
    std::uint32_t reserved;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapHeaderV1) == 40);

struct TapTokenHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint16_t num_tokens;
    std::uint16_t reserved;
    std::int32_t pos;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24);

struct TapMetaHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t flags;
    std::uint32_t stream_epoch;
    std::uint32_t num_layers;
    std::uint32_t hidden_dim;
    std::uint32_t vocab_size;
    std::uint16_t num_taps;
    std::uint16_t model_id_len;
    std::uint16_t family_len;
    std::uint16_t labels_len;
    std::uint32_t wpk_dim;
    std::uint32_t wpk_tap_index;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapMetaHeaderV1) == 48);

struct TapLogitHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint32_t seq;
    std::int32_t token_id;
    std::int32_t pos;
    std::uint32_t flags;
    float entropy_nats;
    float top1_prob;
    float top2_margin;
    float varentropy;
    float eff_temp;
    float selected_prob;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapLogitHeaderV1) == 56);

inline float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rotate3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool project3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double &depthOut) {
    const double depth = p.z + 2.7;
    if (depth <= 0.15) return false;
    const double scale = (rad * 2.38) / depth;
    out = QPointF(cx + p.x * scale, cy + p.y * scale * 0.94);
    depthOut = depth;
    return true;
}

inline QString sanitizeTapToken(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    return out;
}

inline void projectOutUnit(std::vector<float> &v, const float *unitDir) {
    if (!unitDir) return;
    double dot = 0.0, norm2 = 0.0;
    const std::size_t n = v.size();
    for (std::size_t i = 0; i < n; ++i) {
        dot += double(v[i]) * double(unitDir[i]);
        norm2 += double(unitDir[i]) * double(unitDir[i]);
    }
    if (norm2 < 1e-12) return;
    const float sc = static_cast<float>(dot / norm2);
    for (std::size_t i = 0; i < n; ++i) v[i] -= sc * unitDir[i];
}

inline void rmsNormalizeVec(std::vector<float> &v, float targetRms) {
    if (v.empty() || targetRms <= 0.f) return;
    double ss = 0.0;
    for (float x : v) ss += double(x) * double(x);
    const double rms = std::sqrt(ss / double(v.size()) + 1e-12);
    const float sc = static_cast<float>(double(targetRms) / rms);
    for (float &x : v) x *= sc;
}

}  // namespace

struct TapScopeItem::VocabTable {
    std::vector<QString> tokens;

    static QString decodeBpeGlyphs(const QString &s) {
        QString out = s;
        out.replace(QChar(0x0120), QLatin1Char(' '));   // GPT-2 / HF BPE Ġ -> space
        out.replace(QChar(0x2581), QLatin1Char(' '));   // SentencePiece ▁ -> space
        out.replace(QChar(0x010A), QLatin1Char('\n'));  // Ċ -> newline
        return out;
    }

    bool loadFile(const QString &path) {
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) return false;

        // 1. Fast native Autobrane SSPC v1 Space Pack binary (O(1) seek directly to token table, < 2 ms)
        char magic[4] = {};
        if (f.peek(magic, 4) == 4 && std::memcmp(magic, "SSPC", 4) == 0) {
            struct SspcHeader {
                char magic[4];
                std::uint32_t version, n, kNn, nCats, nRegs, tokBlobLen, metaLen;
            } hdr{};
            if (f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) == sizeof(hdr) &&
                hdr.version == 1 && hdr.n > 0 && hdr.n <= 2000000u) {
                const std::uint64_t N = hdr.n;
                const std::uint64_t K = hdr.kNn;
                const qint64 skipBytes = qint64(
                    N * (3ULL * 4 + 3ULL * 4 + 2ULL * 4 + 1ULL + 4ULL + 4ULL + 1ULL + 1ULL + 1ULL +
                         K * 4ULL + K * 2ULL + 2ULL));
                if (f.seek(qint64(sizeof(hdr)) + skipBytes)) {
                    std::vector<std::uint32_t> offs(static_cast<std::size_t>(N + 1));
                    const qint64 offBytes = qint64(offs.size() * sizeof(std::uint32_t));
                    if (f.read(reinterpret_cast<char *>(offs.data()), offBytes) == offBytes &&
                        offs[static_cast<std::size_t>(N)] <= hdr.tokBlobLen) {
                        QByteArray blob = f.read(qint64(hdr.tokBlobLen));
                        if (static_cast<std::uint32_t>(blob.size()) >= offs[static_cast<std::size_t>(N)]) {
                            tokens.resize(static_cast<std::size_t>(N));
                            for (std::size_t i = 0; i < static_cast<std::size_t>(N); ++i) {
                                const std::uint32_t a = offs[i];
                                const std::uint32_t b = offs[i + 1];
                                if (b >= a && b <= static_cast<std::uint32_t>(blob.size())) {
                                    tokens[i] = QString::fromUtf8(blob.constData() + a, int(b - a));
                                }
                            }
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        // 2. HuggingFace tokenizer.json / Mistral tekken.json
        if (path.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive)) {
            const QJsonObject root = QJsonDocument::fromJson(f.readAll()).object();
            std::unordered_map<int, QString> byId;
            byId.reserve(131072);
            int maxId = -1;

            if (root.contains(QStringLiteral("model"))) {
                const QJsonObject modelObj = root.value(QStringLiteral("model")).toObject();
                const QJsonValue vocabVal = modelObj.value(QStringLiteral("vocab"));
                if (vocabVal.isObject()) {
                    const QJsonObject vo = vocabVal.toObject();
                    for (auto it = vo.begin(); it != vo.end(); ++it) {
                        const int tid = it.value().toInt(-1);
                        if (tid >= 0) {
                            byId[tid] = decodeBpeGlyphs(it.key());
                            if (tid > maxId) maxId = tid;
                        }
                    }
                } else if (vocabVal.isArray()) {
                    const QJsonArray va = vocabVal.toArray();
                    for (int i = 0; i < va.size(); ++i) {
                        const QJsonArray pair = va[i].toArray();
                        if (!pair.isEmpty()) {
                            byId[i] = decodeBpeGlyphs(pair[0].toString());
                            if (i > maxId) maxId = i;
                        }
                    }
                }
            }
            if (root.contains(QStringLiteral("added_tokens")) &&
                root.value(QStringLiteral("added_tokens")).isArray()) {
                const QJsonArray arr = root.value(QStringLiteral("added_tokens")).toArray();
                for (const QJsonValue &v : arr) {
                    const QJsonObject ao = v.toObject();
                    const int tid = ao.value(QStringLiteral("id")).toInt(-1);
                    const QString content = ao.value(QStringLiteral("content")).toString();
                    if (tid >= 0 && !content.isEmpty()) {
                        byId[tid] = content;
                        if (tid > maxId) maxId = tid;
                    }
                }
            }
            // Mistral tekken.json {"vocab": [{"rank": ..., "token_bytes": base64, "token_str": ...}]}
            if (maxId < 0 && root.value(QStringLiteral("vocab")).isArray()) {
                const QJsonArray va = root.value(QStringLiteral("vocab")).toArray();
                const int specialOffset =
                    root.value(QStringLiteral("config")).toObject()
                        .value(QStringLiteral("default_num_special_tokens")).toInt(1000);
                for (const QJsonValue &v : va) {
                    const QJsonObject vo = v.toObject();
                    const int rank = vo.value(QStringLiteral("rank")).toInt(-1);
                    if (rank < 0) continue;
                    const int tid = rank + specialOffset;
                    QString txt = vo.value(QStringLiteral("token_str")).toString();
                    if (txt.isEmpty()) {
                        const QByteArray b64 = vo.value(QStringLiteral("token_bytes")).toString().toLatin1();
                        txt = QString::fromUtf8(QByteArray::fromBase64(b64));
                    }
                    byId[tid] = txt;
                    if (tid > maxId) maxId = tid;
                }
                const QJsonArray sa = root.value(QStringLiteral("special_tokens")).toArray();
                for (const QJsonValue &v : sa) {
                    const QJsonObject so = v.toObject();
                    const int rank = so.value(QStringLiteral("rank")).toInt(-1);
                    const QString txt = so.value(QStringLiteral("token_str")).toString();
                    if (rank >= 0 && !txt.isEmpty()) {
                        byId[rank] = txt;
                        if (rank > maxId) maxId = rank;
                    }
                }
            }
            if (maxId < 0) return false;
            tokens.assign(static_cast<std::size_t>(maxId + 1), QString());
            for (auto &[id, str] : byId) {
                if (id >= 0 && id <= maxId) tokens[static_cast<std::size_t>(id)] = std::move(str);
            }
            return true;
        }

        // 3. Tiktoken flat base64 vocabulary + sibling tokenizer_config.json
        std::unordered_map<int, QString> byId;
        byId.reserve(262144);
        int maxId = -1;
        while (!f.atEnd()) {
            const QByteArray line = f.readLine().trimmed();
            if (line.isEmpty()) continue;
            const int sp = line.indexOf(' ');
            if (sp <= 0) continue;
            bool ok = false;
            const int rank = line.mid(sp + 1).trimmed().toInt(&ok);
            if (!ok || rank < 0) continue;
            const QByteArray raw = QByteArray::fromBase64(line.left(sp));
            byId[rank] = QString::fromUtf8(raw);
            if (rank > maxId) maxId = rank;
        }
        const QString tcPath = QFileInfo(path).dir().filePath("tokenizer_config.json");
        QFile tcf(tcPath);
        if (tcf.open(QIODevice::ReadOnly)) {
            const QJsonObject root = QJsonDocument::fromJson(tcf.readAll()).object();
            const QJsonObject added = root.value("added_tokens_decoder").toObject();
            for (auto it = added.begin(); it != added.end(); ++it) {
                bool ok = false;
                const int tid = it.key().toInt(&ok);
                if (!ok || tid < 0) continue;
                const QString content = it.value().toObject().value("content").toString();
                if (!content.isEmpty()) {
                    byId[tid] = content;
                    if (tid > maxId) maxId = tid;
                }
            }
        }
        if (maxId < 0) return false;
        tokens.assign(static_cast<std::size_t>(maxId + 1), QString());
        for (auto &[id, str] : byId) {
            if (id >= 0 && id <= maxId) tokens[static_cast<std::size_t>(id)] = std::move(str);
        }
        return true;
    }
};

struct TapScopeItem::TapLensBundle {
    int H = 0;
    int V_scan = 0;
    bool hasR = false;
    bool hasRHub = false;
    std::array<int, 4> tapLayers{};
    float finalRms = 1.0f;
    float cloudScale = 1.0f;
    std::vector<float> Q3;      // [3 * H]
    std::vector<int> topIds;    // [V_scan]
    std::vector<float> WTop;    // [V_scan * H]
    std::vector<float> JR;      // [4 * H * H] if hasR
    std::vector<float> rHub;    // [4 * H] if hasRHub
    std::vector<std::uint32_t> tokOffs;
    std::string tokBlob;
    std::unordered_map<int, int> idToRow;

    QString tokenAtRow(int row) const {
        if (row < 0 || row >= V_scan) return {};
        const std::uint32_t a = tokOffs[static_cast<std::size_t>(row)];
        const std::uint32_t b = tokOffs[static_cast<std::size_t>(row) + 1];
        return QString::fromUtf8(tokBlob.data() + a, int(b - a));
    }

    QString tokenForId(int id) const {
        auto it = idToRow.find(id);
        if (it == idToRow.end()) return {};
        return tokenAtRow(it->second);
    }

    std::array<float, 3> projectUnitQ3(const float *vec) const {
        double n2 = 0.0;
        for (int c = 0; c < H; ++c) n2 += double(vec[c]) * double(vec[c]);
        const double inv = 1.0 / (std::sqrt(n2) + 1e-8);
        std::array<float, 3> out{};
        for (int k = 0; k < 3; ++k) {
            const float *qk = Q3.data() + std::size_t(k) * H;
            double d = 0.0;
            for (int c = 0; c < H; ++c) d += double(qk[c]) * double(vec[c]);
            out[static_cast<std::size_t>(k)] = static_cast<float>(d * inv * double(cloudScale));
        }
        return out;
    }

    bool loadFile(const QString &path) {
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) return false;
        struct Header {
            char magic[4];
            std::uint32_t version, hidden, vScan, numTaps, hasR, tokBlobLen, flags;
        } hdr{};
        if (f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) != sizeof(hdr)) return false;
        if (std::memcmp(hdr.magic, "QTPL", 4) != 0 || hdr.version != 1) return false;
        if (hdr.hidden == 0 || hdr.vScan == 0 || hdr.numTaps != 4) return false;

        H = int(hdr.hidden);
        V_scan = int(hdr.vScan);
        hasR = (hdr.hasR != 0);
        hasRHub = hasR && ((hdr.flags & 1u) != 0u);

        auto rd = [&](void *dst, std::size_t bytes) -> bool {
            return bytes == 0 || f.read(reinterpret_cast<char *>(dst), qint64(bytes)) == qint64(bytes);
        };

        std::array<std::int32_t, 4> tl{};
        float frms = 1.0f, csc = 1.0f;
        if (!rd(tl.data(), sizeof(tl)) || !rd(&frms, sizeof(frms)) || !rd(&csc, sizeof(csc)))
            return false;
        for (int d = 0; d < 4; ++d) tapLayers[static_cast<std::size_t>(d)] = int(tl[static_cast<std::size_t>(d)]);
        finalRms = frms;
        cloudScale = csc;

        Q3.resize(std::size_t(3) * H);
        if (!rd(Q3.data(), Q3.size() * sizeof(float))) return false;

        std::vector<std::uint32_t> idsU32(static_cast<std::size_t>(V_scan));
        if (!rd(idsU32.data(), idsU32.size() * sizeof(std::uint32_t))) return false;
        topIds.resize(static_cast<std::size_t>(V_scan));
        idToRow.reserve(static_cast<std::size_t>(V_scan) * 2);
        for (int i = 0; i < V_scan; ++i) {
            topIds[static_cast<std::size_t>(i)] = int(idsU32[static_cast<std::size_t>(i)]);
            idToRow[topIds[static_cast<std::size_t>(i)]] = i;
        }

        // Convert BF16 W_top -> F32 once on load for fast AVX2 matvec on CPU
        {
            std::vector<std::uint16_t> wbf(std::size_t(V_scan) * H);
            if (!rd(wbf.data(), wbf.size() * sizeof(std::uint16_t))) return false;
            WTop.resize(wbf.size());
            for (std::size_t i = 0; i < wbf.size(); ++i) WTop[i] = bf16_to_f32(wbf[i]);
        }

        if (hasR) {
            std::vector<std::uint16_t> jbf(std::size_t(4) * H * H);
            if (!rd(jbf.data(), jbf.size() * sizeof(std::uint16_t))) return false;
            JR.resize(jbf.size());
            for (std::size_t i = 0; i < jbf.size(); ++i) JR[i] = bf16_to_f32(jbf[i]);
            if (hasRHub) {
                rHub.resize(std::size_t(4) * H);
                if (!rd(rHub.data(), rHub.size() * sizeof(float))) return false;
            }
        }

        tokOffs.resize(static_cast<std::size_t>(V_scan) + 1);
        tokBlob.resize(hdr.tokBlobLen);
        if (!rd(tokOffs.data(), tokOffs.size() * sizeof(std::uint32_t))) return false;
        if (!rd(tokBlob.data(), tokBlob.size())) return false;
        if (tokOffs[static_cast<std::size_t>(V_scan)] > hdr.tokBlobLen) return false;
        return true;
    }
};

TapScopeItem::TapScopeItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAntialiasing(true);
    setRenderTarget(QQuickPaintedItem::FramebufferObject);

    m_repaintTimer.setInterval(33);  // 30 FPS smooth phosphor decay & sphere orbit
    connect(&m_repaintTimer, &QTimer::timeout, this, [this] {
        for (float &pk : m_spectrumPeak) pk *= 0.94f;
        if (!m_dragging) m_yaw += 0.005;
        if (!m_socketPath.isEmpty() && ++m_socketCheckTicks >= 60) {
            m_socketCheckTicks = 0;
            struct stat st{};
            const QByteArray p = m_socketPath.toUtf8();
            if (m_fd < 0 || ::lstat(p.constData(), &st) != 0) {
                closeSocket();
                bindSocket();
            }
        }
        if (m_telemetryDirty) {
            m_telemetryDirty = false;
            emit telemetryChanged();
        }
        if (m_traceDirty) {
            m_traceDirty = false;
            emit traceChanged();
        }
        if (isVisible() && (m_dirty || !m_samples.empty())) {
            m_dirty = false;
            update();
        }
    });
    m_repaintTimer.start();
}

TapScopeItem::~TapScopeItem() {
    closeSocket();
}

void TapScopeItem::setSocketPath(const QString &path) {
    if (m_socketPath == path) return;
    m_socketPath = path;
    closeSocket();
    bindSocket();
    emit socketPathChanged();
}

void TapScopeItem::setVocabPath(const QString &path) {
    if (m_vocabPath == path) return;
    m_vocabPath = path;
    const std::uint64_t gen = ++(*m_vocabLoadGen);
    emit vocabChanged();
    if (path.isEmpty() || !QFileInfo::exists(path)) {
        m_vocab.reset();
        return;
    }
    QPointer<TapScopeItem> self(this);
    auto genPtr = m_vocabLoadGen;
    std::thread([self, genPtr, gen, path]() {
        auto vt = std::make_shared<VocabTable>();
        const bool ok = vt->loadFile(path);
        if (!self || !ok || genPtr->load() != gen) return;
        QMetaObject::invokeMethod(self, [self, genPtr, gen, vt]() {
            if (!self || genPtr->load() != gen) return;
            self->m_vocab = vt;
            emit self->vocabChanged();
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::registerTokenText(int tokenId, const QString &text) {
    if (tokenId < 0 || text.isEmpty()) return;
    if (m_dynamicTokens.size() > 32768) m_dynamicTokens.clear();
    m_dynamicTokens[tokenId] = text;
}

void TapScopeItem::clearDynamicTokens() {
    m_dynamicTokens.clear();
}

QString TapScopeItem::resolveTokenText(int tokenId) const {
    if (tokenId < 0) return {};
    if (auto it = m_dynamicTokens.find(tokenId); it != m_dynamicTokens.end() && !it->second.isEmpty()) {
        return it->second;
    }
    if (m_vocab && static_cast<std::size_t>(tokenId) < m_vocab->tokens.size()) {
        const QString &s = m_vocab->tokens[static_cast<std::size_t>(tokenId)];
        if (!s.isEmpty()) return s;
    }
    if (m_tapLens) {
        const QString s = m_tapLens->tokenForId(tokenId);
        if (!s.isEmpty()) return s;
    }
    return {};
}

void TapScopeItem::setTapLensPath(const QString &path) {
    if (m_tapLensPath == path && !m_tapLensPendingReload) return;
    m_tapLensPath = path;
    const std::uint64_t gen = ++m_tapLensLoadGen;
    emit tapLensChanged();
    if (path.isEmpty() || !QFileInfo::exists(path)) {
        m_tapLensPendingReload = false;
        m_tapLens.reset();
        m_tapLensActive = false;
        m_wordAnchors.clear();
        emit tapLensChanged();
        return;
    }
    if (m_tapLensLoading->exchange(true)) {
        m_tapLensPendingReload = true;
        return;
    }
    m_tapLensPendingReload = false;
    QPointer<TapScopeItem> self(this);
    auto loadFlag = m_tapLensLoading;
    std::thread([self, loadFlag, path, gen]() {
        auto bundle = std::make_shared<TapLensBundle>();
        const bool ok = bundle->loadFile(path);
        loadFlag->store(false);
        if (!self) return;
        QMetaObject::invokeMethod(self, [self, ok, bundle, gen]() {
            if (!self) return;
            if (self->m_tapLensPendingReload) {
                self->m_tapLensPendingReload = false;
                const QString p = self->m_tapLensPath;
                self->setTapLensPath(p);
                return;
            }
            if (gen != self->m_tapLensLoadGen || !ok) return;
            self->m_tapLens = bundle;
            self->m_tapLensActive = true;
            self->rebuildWordAnchors();
            emit self->tapLensChanged();
            emit self->lensDataChanged();
            self->update();
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::rebuildWordAnchors() {
    if (!m_tapLens) {
        m_wordAnchors.clear();
        return;
    }
    const auto &lens = *m_tapLens;
    std::vector<WordAnchor> out;
    out.reserve(140);
    const int V = std::min(lens.V_scan, 2400);
    const int step = std::max(1, V / 420);
    for (int v = 0; v < V && int(out.size()) < 135; v += step) {
        const QString s = lens.tokenAtRow(v).trimmed();
        if (s.size() < 2 || s.size() > 12) continue;
        bool ok = true;
        bool hasAlpha = false, hasDigit = false, hasSym = false, startsUpper = false;
        for (int ci = 0; ci < s.size(); ++ci) {
            const ushort u = s[ci].unicode();
            if (u < 33 || u >= 127) { ok = false; break; }
            if ((u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z')) {
                hasAlpha = true;
                if (ci == 0 && u >= 'A' && u <= 'Z') startsUpper = true;
            } else if (u >= '0' && u <= '9') {
                hasDigit = true;
            } else {
                hasSym = true;
            }
        }
        if (!ok) continue;
        bool dup = false;
        for (const auto &e : out) {
            if (e.tok == s) { dup = true; break; }
        }
        if (dup) continue;
        const auto p3 = lens.projectUnitQ3(lens.WTop.data() + std::size_t(v) * lens.H);
        WordAnchor wa;
        wa.id = lens.topIds[static_cast<std::size_t>(v)];
        wa.tok = s;
        wa.x = p3[0];
        wa.y = p3[1];
        wa.z = p3[2];
        wa.group = hasDigit ? 3 : (hasSym && !hasAlpha ? 0 : (startsUpper ? 2 : 1));
        out.push_back(std::move(wa));
    }
    m_wordAnchors = std::move(out);
}

void TapScopeItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit accentColorChanged();
    update();
}

void TapScopeItem::clearTrace() {
    m_depthHistory.clear();
    m_depthPreds = {};
    m_lastTracePos = -1;
    m_traceResetPending = false;
    ++m_traceRevision;
    emit traceChanged();
    emit lensDataChanged();
    update();
}

void TapScopeItem::clearHistory() {
    m_samples.clear();
    m_lensHistory.clear();
    m_depthHistory.clear();
    m_depthPreds = {};
    m_lastTracePos = -1;
    m_traceResetPending = false;
    ++m_traceRevision;
    m_prevFinal.clear();
    m_spectrum.fill(0.f);
    m_spectrumPeak.fill(0.f);
    m_packetsTotal = 0;
    m_phase = "IDLE";
    emit telemetryChanged();
    emit lensDataChanged();
    emit traceChanged();
    update();
}

void TapScopeItem::bindSocket() {
    if (m_socketPath.isEmpty()) return;
    const QByteArray p = m_socketPath.toUtf8();
    if (p.size() >= static_cast<int>(sizeof(sockaddr_un::sun_path))) return;

    ::unlink(p.constData());
    m_fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (m_fd < 0) return;

    int rcvbuf = 2 << 20;
    ::setsockopt(m_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, p.constData(), static_cast<std::size_t>(p.size()) + 1);
    if (::bind(m_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(m_fd);
        m_fd = -1;
        return;
    }

    m_boundPath = m_socketPath;
    m_boundDev = 0;
    m_boundIno = 0;
    struct stat st{};
    if (::lstat(p.constData(), &st) == 0) {
        m_boundDev = static_cast<std::uint64_t>(st.st_dev);
        m_boundIno = static_cast<std::uint64_t>(st.st_ino);
    }

    m_lastIxenSeq = 0;
    m_lastIxenTimer.invalidate();
    m_notifier = std::make_unique<QSocketNotifier>(m_fd, QSocketNotifier::Read, this);
    connect(m_notifier.get(), &QSocketNotifier::activated, this, &TapScopeItem::onSocketReadable);
}

void TapScopeItem::closeSocket() {
    m_notifier.reset();
    m_lastIxenSeq = 0;
    m_lastIxenTimer.invalidate();
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
        if (!m_boundPath.isEmpty()) {
            const QByteArray p = m_boundPath.toUtf8();
            struct stat st{};
            if (::lstat(p.constData(), &st) == 0 &&
                static_cast<std::uint64_t>(st.st_dev) == m_boundDev &&
                static_cast<std::uint64_t>(st.st_ino) == m_boundIno) {
                ::unlink(p.constData());
            }
        }
        m_boundPath.clear();
        m_boundDev = 0;
        m_boundIno = 0;
    }
}

void TapScopeItem::onSocketReadable() {
    if (m_fd < 0) return;
    if (m_recvBuf.size() < 1048576) m_recvBuf.resize(1048576);
    m_inBurst = true;
    int burst = 0;
    while (burst++ < 32) {
        const ssize_t n = ::recv(m_fd, m_recvBuf.data(), m_recvBuf.size(), MSG_DONTWAIT);
        if (n < 4) break;
        std::uint32_t magic = 0;
        std::memcpy(&magic, m_recvBuf.data(), 4);
        if (magic == kTapMagic) {
            handleItap(m_recvBuf.data(), static_cast<std::size_t>(n));
        } else if (magic == kXenoMagic) {
            handleIxen(m_recvBuf.data(), static_cast<std::size_t>(n));
        } else if (magic == kTokMagic) {
            handleItok(m_recvBuf.data(), static_cast<std::size_t>(n));
        } else if (magic == kMetaMagic) {
            handleImet(m_recvBuf.data(), static_cast<std::size_t>(n));
        } else if (magic == kLogitMagic) {
            handleIlog(m_recvBuf.data(), static_cast<std::size_t>(n));
        }
    }
    m_inBurst = false;
    if (m_traceDirty) {
        m_traceDirty = false;
        emit traceChanged();
    }
    if (m_telemetryDirty) {
        m_telemetryDirty = false;
        emit telemetryChanged();
    }
}

void TapScopeItem::appendLiveToken(int tokenId, int pos, bool inThinking) {
    if (tokenId < 0) return;
    if (m_traceResetPending || (m_lastTracePos >= 0 && pos < m_lastTracePos)) {
        m_depthHistory.clear();
        m_traceResetPending = false;
    }
    m_lastTracePos = pos;

    DepthSnapshot ds;
    ds.pos = pos;
    ds.inThinking = inThinking;
    ds.entropyD3 = static_cast<float>(m_entropyD3);
    ds.preds[3].topId = tokenId;
    ds.preds[3].topProb = 1.0f;
    if (m_tapLens) {
        auto it = m_tapLens->idToRow.find(tokenId);
        if (it != m_tapLens->idToRow.end()) {
            ds.preds[3].topTok = sanitizeTapToken(m_tapLens->tokenAtRow(it->second));
            ds.targetPos = m_tapLens->projectUnitQ3(m_tapLens->WTop.data() + std::size_t(it->second) * m_tapLens->H);
        }
    }
    m_depthHistory.push_back(std::move(ds));
    while (m_depthHistory.size() > kMaxDepthHistory) m_depthHistory.pop_front();
    ++m_traceRevision;
    if (m_inBurst) {
        m_traceDirty = true;
    } else {
        emit traceChanged();
    }
}

void TapScopeItem::handleItok(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapTokenHeaderV1)) return;
    TapTokenHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    m_pos = hdr.pos;
    if (hdr.phase == 0) {
        m_traceResetPending = true;
    }
    const std::size_t need = sizeof(TapTokenHeaderV1) + std::size_t(hdr.num_tokens) * sizeof(std::int32_t);
    if (len >= need && hdr.num_tokens > 0) {
        m_exactStream = true;
        const auto *ids = reinterpret_cast<const std::int32_t *>(data + sizeof(TapTokenHeaderV1));
        for (std::uint16_t i = 0; i < hdr.num_tokens; ++i) {
            if (ids[i] == 248068) m_inThinking = true;
            else if (ids[i] == 248069) m_inThinking = false;
            if (hdr.phase == 1) {
                const int tokPos = std::max(0, hdr.pos - int(hdr.num_tokens - 1 - i));
                appendLiveToken(ids[i], tokPos, m_inThinking);
            }
        }
    }
}

void TapScopeItem::decodeTapLensAsync(const std::uint16_t *raw, int H, int pos, int tokId, bool inThinking) {
    const auto lens = m_tapLens;
    if (!lens || H != lens->H) return;
    bool expected = false;
    if (!m_tapLensBusy->compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;

    std::vector<std::uint16_t> snap(raw, raw + std::size_t(4) * H);
    QPointer<TapScopeItem> self(this);
    auto busy = m_tapLensBusy;

    std::thread([self, lens, busy, snap = std::move(snap), H, pos, tokId, inThinking]() {
        std::array<std::vector<float>, 4> y4;
        std::array<std::array<float, 3>, 4> depthPos{};
        std::vector<float> hin(static_cast<std::size_t>(H));

        for (int d = 0; d < 4; ++d) {
            const std::uint16_t *src = snap.data() + std::size_t(d) * H;
            for (int c = 0; c < H; ++c) hin[static_cast<std::size_t>(c)] = bf16_to_f32(src[c]);

            y4[static_cast<std::size_t>(d)].resize(static_cast<std::size_t>(H));
            auto &yd = y4[static_cast<std::size_t>(d)];
            if (lens->hasR) {
                const float *Jd = lens->JR.data() + std::size_t(d) * H * H;
                for (int r = 0; r < H; ++r) {
                    const float *Jr = Jd + std::size_t(r) * H;
                    float acc = 0.f;
                    for (int c = 0; c < H; ++c) acc += Jr[c] * hin[static_cast<std::size_t>(c)];
                    yd[static_cast<std::size_t>(r)] = acc;
                }
                if (lens->hasRHub) {
                    projectOutUnit(yd, lens->rHub.data() + std::size_t(d) * H);
                }
            } else {
                yd = hin;
            }
            rmsNormalizeVec(yd, lens->finalRms);
            depthPos[static_cast<std::size_t>(d)] = lens->projectUnitQ3(yd.data());
        }

        const int V = lens->V_scan;
        std::array<std::vector<float>, 4> logits;
        std::array<float, 4> maxL = {-1e30f, -1e30f, -1e30f, -1e30f};
        std::array<float, 4> max2 = {-1e30f, -1e30f, -1e30f, -1e30f};
        std::array<int, 4> best1 = {0, 0, 0, 0};
        std::array<int, 4> best2 = {0, 0, 0, 0};
        for (int d = 0; d < 4; ++d) logits[static_cast<std::size_t>(d)].resize(static_cast<std::size_t>(V));

        const float *y0 = y4[0].data();
        const float *y1 = y4[1].data();
        const float *y2 = y4[2].data();
        const float *y3 = y4[3].data();
        for (int v = 0; v < V; ++v) {
            const float *w = lens->WTop.data() + std::size_t(v) * H;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c = 0; c < H; ++c) {
                const float wc = w[c];
                s0 += wc * y0[c];
                s1 += wc * y1[c];
                s2 += wc * y2[c];
                s3 += wc * y3[c];
            }
            const float l[4] = {s0, s1, s2, s3};
            for (int d = 0; d < 4; ++d) {
                logits[static_cast<std::size_t>(d)][static_cast<std::size_t>(v)] = l[d];
                if (l[d] > maxL[d]) {
                    max2[d] = maxL[d];
                    best2[d] = best1[d];
                    maxL[d] = l[d];
                    best1[d] = v;
                } else if (l[d] > max2[d]) {
                    max2[d] = l[d];
                    best2[d] = v;
                }
            }
        }

        std::array<DepthPred, 4> preds{};
        std::array<double, 4> invSums{};
        for (int d = 0; d < 4; ++d) {
            double sumExp = 0.0;
            double sumPLogP = 0.0;
            const float ml = maxL[d];
            auto &lg = logits[static_cast<std::size_t>(d)];
            for (int v = 0; v < V; ++v) {
                const double e = std::exp(double(lg[static_cast<std::size_t>(v)] - ml));
                sumExp += e;
                lg[static_cast<std::size_t>(v)] = static_cast<float>(e);
            }
            const double invSum = 1.0 / std::max(sumExp, 1e-12);
            invSums[static_cast<std::size_t>(d)] = invSum;
            for (int v = 0; v < V; ++v) {
                const double p = double(lg[static_cast<std::size_t>(v)]) * invSum;
                if (p > 1e-9) sumPLogP += p * std::log(p);
            }
            DepthPred dp;
            dp.topId = lens->topIds[static_cast<std::size_t>(best1[d])];
            dp.topTok = sanitizeTapToken(lens->tokenAtRow(best1[d]));
            dp.topProb = static_cast<float>(double(lg[static_cast<std::size_t>(best1[d])]) * invSum);
            dp.altTok = sanitizeTapToken(lens->tokenAtRow(best2[d]));
            dp.altProb = static_cast<float>(double(lg[static_cast<std::size_t>(best2[d])]) * invSum);
            dp.entropy = static_cast<float>(-sumPLogP);
            preds[static_cast<std::size_t>(d)] = std::move(dp);
        }

        std::vector<int> candRows;
        auto addCand = [&](int rowIdx) {
            if (std::find(candRows.begin(), candRows.end(), rowIdx) == candRows.end())
                candRows.push_back(rowIdx);
        };
        for (int d = 3; d >= 0; --d) addCand(best1[d]);
        for (int d = 3; d >= 0; --d) addCand(best2[d]);

        std::vector<RaceCandidate> race;
        race.reserve(candRows.size());
        for (int rowIdx : candRows) {
            RaceCandidate rc;
            rc.id = lens->topIds[static_cast<std::size_t>(rowIdx)];
            rc.tok = sanitizeTapToken(lens->tokenAtRow(rowIdx));
            for (int d = 0; d < 4; ++d) {
                rc.probs[static_cast<std::size_t>(d)] =
                    static_cast<float>(double(logits[static_cast<std::size_t>(d)][static_cast<std::size_t>(rowIdx)]) *
                                       invSums[static_cast<std::size_t>(d)]);
            }
            race.push_back(std::move(rc));
        }
        std::sort(race.begin(), race.end(), [](const RaceCandidate &a, const RaceCandidate &b) {
            const float ma = std::max({a.probs[0], a.probs[1], a.probs[2], a.probs[3]});
            const float mb = std::max({b.probs[0], b.probs[1], b.probs[2], b.probs[3]});
            return ma > mb;
        });
        if (race.size() > 6) race.resize(6);

        // Anchor star position: exact generated token if present in W_top, else D3 top-1
        int tgtRow = best1[3];
        if (tokId >= 0) {
            auto it = lens->idToRow.find(tokId);
            if (it != lens->idToRow.end()) tgtRow = it->second;
        }
        const auto targetPos = lens->projectUnitQ3(lens->WTop.data() + std::size_t(tgtRow) * H);

        const int tgtId = (tokId >= 0) ? tokId : preds[3].topId;
        int conv = 3;
        for (int d = 0; d < 4; ++d) {
            if (preds[static_cast<std::size_t>(d)].topId == tgtId) {
                conv = d;
                break;
            }
        }

        busy->store(false, std::memory_order_release);
        if (!self) return;
        QMetaObject::invokeMethod(
            self,
            [self, preds = std::move(preds), depthPos, targetPos, race = std::move(race), conv, pos, tokId, inThinking]() mutable {
                if (!self) return;
                self->m_depthPreds = preds;
                self->m_entropyD3 = preds[3].entropy;

                // Enrich matching ITOK snapshot in-place so winning token ID stays exact,
                // while attaching live D0..D2 competing branches & 3D Q3 depth arc!
                bool merged = false;
                for (int i = int(self->m_depthHistory.size()) - 1;
                     i >= std::max(0, int(self->m_depthHistory.size()) - 8); --i) {
                    auto &ds = self->m_depthHistory[static_cast<std::size_t>(i)];
                    if (ds.pos == pos && (tokId < 0 || ds.preds[3].topId == tokId)) {
                        const int exactId = ds.preds[3].topId;
                        const QString exactTok = ds.preds[3].topTok;
                        ds.preds = preds;
                        if (exactId >= 0) {
                            ds.preds[3].topId = exactId;
                            if (!exactTok.isEmpty()) ds.preds[3].topTok = exactTok;
                        }
                        ds.depthPos = depthPos;
                        ds.targetPos = targetPos;
                        ds.race = std::move(race);
                        ds.convergeDepth = conv;
                        ds.entropyD3 = preds[3].entropy;
                        ds.hasDepthPos = true;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    DepthSnapshot ds;
                    ds.preds = preds;
                    if (tokId >= 0) {
                        ds.preds[3].topId = tokId;
                        if (self->m_tapLens) {
                            const QString t = self->m_tapLens->tokenForId(tokId);
                            if (!t.isEmpty()) ds.preds[3].topTok = sanitizeTapToken(t);
                        }
                    }
                    ds.depthPos = depthPos;
                    ds.targetPos = targetPos;
                    ds.race = std::move(race);
                    ds.convergeDepth = conv;
                    ds.entropyD3 = preds[3].entropy;
                    ds.inThinking = inThinking;
                    ds.hasDepthPos = true;
                    ds.pos = pos;
                    self->m_depthHistory.push_back(std::move(ds));
                    while (self->m_depthHistory.size() > kMaxDepthHistory) self->m_depthHistory.pop_front();
                }
                ++self->m_traceRevision;
                emit self->traceChanged();
                emit self->telemetryChanged();
                emit self->lensDataChanged();
            },
            Qt::QueuedConnection);
    }).detach();
}

float TapScopeItem::estimateDynTemp(float entropyNats, bool inT) const {
    const float H = std::max(0.f, entropyNats);
    if (m_dynTempMode == "flat") return static_cast<float>(m_temperature);
    if (m_dynTempMode == "phase") return static_cast<float>(inT ? m_thinkingTemperature : m_temperature);
    const bool answerOnly = (m_dynTempMode == "hybrid");
    const float phaseT = static_cast<float>(inT ? m_thinkingTemperature : m_temperature);
    const float safeT = std::max(0.05f, phaseT);
    float tLo = answerOnly ? (inT ? safeT : static_cast<float>(m_dynTempMin))
                           : (inT ? static_cast<float>(m_dynTempMin)
                                  : std::max(0.10f, static_cast<float>(m_dynTempMin) * 0.75f));
    tLo = std::min(std::max(0.05f, tLo), safeT);
    const float span = std::max(1e-4f, static_cast<float>(m_dynTempHHi) - 0.15f);
    const float se = std::clamp((H - 0.15f) / span, 0.f, 1.f);
    return std::max(0.05f, tLo + (safeT - tLo) * se);
}

void TapScopeItem::pushThermalPoint(float effTemp, float entropy, float repBoost, bool inThinking,
                                    bool exactGpu, int pos) {
    m_inThinking = inThinking;
    m_liveEffTemp = effTemp;
    m_lastRepBoost = repBoost;
    m_lastExactGpuTemp = exactGpu;
    m_thermalHistory.push_back(ThermalPoint{effTemp, entropy, repBoost, inThinking, exactGpu, pos});
    while (m_thermalHistory.size() > 180) m_thermalHistory.pop_front();

    double sumT = 0.0, sumA = 0.0;
    int cntT = 0, cntA = 0, coolA = 0;
    for (const auto &pt : m_thermalHistory) {
        if (pt.inThinking) { sumT += pt.effTemp; ++cntT; }
        else { sumA += pt.effTemp; ++cntA; if (pt.effTemp <= 0.35f) ++coolA; }
    }
    m_thinkMeanTemp = (cntT > 0) ? static_cast<float>(sumT / cntT) : 0.f;
    m_answerMeanTemp = (cntA > 0) ? static_cast<float>(sumA / cntA) : 0.f;
    m_answerCoolFrac = (cntA > 0) ? static_cast<float>(double(coolA) / cntA) : 0.f;
}

void TapScopeItem::handleItap(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapHeaderV1)) return;
    TapHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));

    m_packetsTotal++;
    m_pos = hdr.pos;
    if (hdr.phase == 2) {
        m_phase = "IDLE";
        m_dirty = true;
        if (m_inBurst) {
            m_telemetryDirty = true;
        } else {
            emit telemetryChanged();
        }
        return;
    }
    m_phase = (hdr.phase == 0) ? "PREFILL" : "DECODE";
    m_specAccepted = hdr.spec_accepted;
    m_specWidth = hdr.spec_width;
    if (hdr.spec_width > 0) {
        m_specRatio = 0.85 * m_specRatio + 0.15 * static_cast<double>(hdr.spec_accepted + 1);
    }

    if (hdr.phase == 1 && m_lastDecodeUs > 0 && hdr.timestamp_us > m_lastDecodeUs) {
        const double dt = static_cast<double>(hdr.timestamp_us - m_lastDecodeUs) * 1e-6;
        const double stepToks = std::max(1.0, static_cast<double>(hdr.spec_accepted + 1));
        if (dt > 1e-4 && dt < 2.0) {
            const double inst = stepToks / dt;
            m_tokPerSec = (m_tokPerSec > 0.1) ? (0.8 * m_tokPerSec + 0.2 * inst) : inst;
        }
    }
    if (hdr.phase == 1) m_lastDecodeUs = hdr.timestamp_us;

    const int ntAll = std::min<int>(hdr.num_taps, 16);
    const int nTaps = std::min<int>(ntAll, 4);
    const int H = hdr.hidden_dim;
    const std::size_t need = sizeof(TapHeaderV1) + static_cast<std::size_t>(ntAll) * H * 2;
    if (ntAll <= 0 || H <= 0 || len < need) {
        if (m_inBurst) {
            m_telemetryDirty = true;
        } else {
            emit telemetryChanged();
        }
        return;
    }

    const auto *raw = reinterpret_cast<const std::uint16_t *>(data + sizeof(TapHeaderV1));
    Sample s;
    s.pos = hdr.pos;

    std::vector<float> tapsNxH(static_cast<std::size_t>(ntAll) * H);
    std::vector<float> curD0(static_cast<std::size_t>(H));
    std::vector<float> curD3(static_cast<std::size_t>(H));
    for (int d = 0; d < ntAll; ++d) {
        double ss = 0.0;
        const std::uint16_t *row = raw + static_cast<std::size_t>(d) * H;
        float *dst = tapsNxH.data() + static_cast<std::size_t>(d) * H;
        for (int i = 0; i < H; ++i) {
            const float rawV = bf16_to_f32(row[i]);
            const float v = std::isfinite(rawV) ? rawV : 0.f;
            dst[i] = v;
            if (d < nTaps) {
                ss += static_cast<double>(v) * v;
                if (d == 0) curD0[static_cast<std::size_t>(i)] = v;
                if (d == nTaps - 1) curD3[static_cast<std::size_t>(i)] = v;
            }
        }
        if (d < nTaps) {
            s.rms[static_cast<std::size_t>(d)] = static_cast<float>(std::sqrt(ss / static_cast<double>(H)));
        }
    }

    // Cosine drift between early depth D0 and final depth D3.
    double dot03 = 0.0, n0 = 0.0, n3 = 0.0;
    for (int i = 0; i < H; ++i) {
        dot03 += static_cast<double>(curD0[i]) * curD3[i];
        n0 += static_cast<double>(curD0[i]) * curD0[i];
        n3 += static_cast<double>(curD3[i]) * curD3[i];
    }
    const double cos03 = dot03 / std::sqrt(std::max(n0 * n3, 1e-12));
    s.drift = static_cast<float>(std::clamp(1.0 - cos03, 0.0, 2.0));
    m_depthDrift = s.drift;

    // Latent velocity between consecutive decode steps.
    if (static_cast<int>(m_prevFinal.size()) == H) {
        double dv = 0.0;
        for (int i = 0; i < H; ++i) {
            const double df = static_cast<double>(curD3[i]) - m_prevFinal[i];
            dv += df * df;
        }
        s.vel = static_cast<float>(std::sqrt(dv / std::max(n3, 1e-12)));
    }
    m_latentVelocity = s.vel;
    m_prevFinal = curD3;

    // 64-bin spectrum + 16-dim causal signature + deterministic 3D orthogonal projection.
    const int binSz = std::max(1, H / 64);
    float maxBin = 1e-6f;
    for (int b = 0; b < 64; ++b) {
        double acc = 0.0;
        const int i0 = b * binSz;
        const int i1 = std::min(H, i0 + binSz);
        for (int i = i0; i < i1; ++i) acc += static_cast<double>(curD3[i]) * curD3[i];
        const float val = static_cast<float>(std::sqrt(acc / std::max(1, i1 - i0)));
        m_spectrum[static_cast<std::size_t>(b)] = val;
        maxBin = std::max(maxBin, val);
    }
    for (int b = 0; b < 64; ++b) {
        m_spectrum[static_cast<std::size_t>(b)] /= maxBin;
        m_spectrumPeak[static_cast<std::size_t>(b)] =
            std::max(m_spectrumPeak[static_cast<std::size_t>(b)], m_spectrum[static_cast<std::size_t>(b)]);
    }

    // 16-dim normalized signature for Poincare disk & 3D projections.
    const int seg16 = std::max(1, H / 16);
    double sigNorm = 0.0;
    for (int k = 0; k < 16; ++k) {
        double sum = 0.0;
        for (int i = k * seg16; i < std::min(H, (k + 1) * seg16); ++i) {
            sum += (i & 1 ? -1.0 : 1.0) * curD3[i];
        }
        m_sig16[static_cast<std::size_t>(k)] = static_cast<float>(sum);
        sigNorm += sum * sum;
    }
    const float invSig = static_cast<float>(1.0 / std::sqrt(std::max(sigNorm, 1e-12)));
    for (float &v : m_sig16) v *= invSig;

    // 3D coordinates inside unit sphere from orthogonal harmonic projections of D3 (precomputed 3xH trig LUT).
    if (static_cast<int>(m_trigCos.size()) != H) {
        m_trigCos.resize(static_cast<std::size_t>(H));
        m_trigSin.resize(static_cast<std::size_t>(H));
        m_trigCos3.resize(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) {
            const double th = (2.0 * 3.14159265358979323846 * i) / H;
            m_trigCos[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(th));
            m_trigSin[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(th));
            m_trigCos3[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(3.0 * th + 0.7));
        }
    }
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < H; ++i) {
        const double v = curD3[i];
        px += v * m_trigCos[static_cast<std::size_t>(i)];
        py += v * m_trigSin[static_cast<std::size_t>(i)];
        pz += v * m_trigCos3[static_cast<std::size_t>(i)];
    }
    const double pn = std::sqrt(px * px + py * py + pz * pz + 1e-12);
    const double rad = std::clamp(0.38 + 0.48 * std::tanh(s.drift * 1.4), 0.2, 0.92);
    s.x = static_cast<float>((px / pn) * rad);
    s.y = static_cast<float>((py / pn) * rad);
    s.z = static_cast<float>((pz / pn) * rad);
    s.c1 = m_sig16[0] * 1.4f;
    s.c2 = m_sig16[1] * 1.4f;
    s.c3 = m_sig16[2] * 1.4f;
    s.entropy = static_cast<float>(m_entropyD3);
    s.kl = static_cast<float>(m_klD0D3);

    m_samples.push_back(s);
    while (m_samples.size() > 160) m_samples.pop_front();

    const QString tokText = resolveTokenText(hdr.token_id);
    if (hdr.token_id == 248068 || tokText.contains(QStringLiteral("<think>"))) m_inThinking = true;
    else if (hdr.token_id == 248069 || tokText.contains(QStringLiteral("</think>"))) m_inThinking = false;
    if ((hdr.reserved & 0x80000000u) != 0u) m_inThinking = ((hdr.reserved & 0x40000000u) != 0u);

    if (hdr.phase == 0) {
        m_traceResetPending = true;
    } else if (hdr.phase == 1) {
        if (!m_exactStream && hdr.token_id >= 0) {
            appendLiveToken(hdr.token_id, hdr.pos, m_inThinking);
        }
        if (m_tapLens && nTaps >= 4 && H == m_tapLens->H) {
            decodeTapLensAsync(raw, H, hdr.pos, hdr.token_id, m_inThinking);
        }
        if ((hdr.reserved & 0x80000000u) != 0u) {
            const float effT = static_cast<float>(hdr.reserved & 0xFFFFu) * 0.001f;
            const float repB = static_cast<float>((hdr.reserved >> 16) & 0xFFu) * 0.01f;
            const bool inT = ((hdr.reserved & 0x40000000u) != 0u);
            pushThermalPoint(effT, static_cast<float>(m_entropyD3), repB, inT, true, hdr.pos);
        } else {
            const float estT = estimateDynTemp(static_cast<float>(m_entropyD3), m_inThinking);
            pushThermalPoint(estT, static_cast<float>(m_entropyD3), 0.f, m_inThinking, false, hdr.pos);
        }
    }

    // Forward 4-depth residual packet live to 3D Xenobrane unless full-model IXEN stream is active
    const bool ixenActive =
        m_lastIxenTimer.isValid() && (m_lastIxenSeq == hdr.seq || m_lastIxenTimer.elapsed() < 2500);
    if (!ixenActive) {
        emit xenobraneTapReady(tapsNxH, ntAll, H, hdr.token_id, tokText, hdr.pos, m_inThinking, hdr.phase == 0);
    }

    m_dirty = true;
    if (m_inBurst) {
        m_telemetryDirty = true;
    } else {
        emit telemetryChanged();
    }
}

void TapScopeItem::handleIxen(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapHeaderV1)) return;
    TapHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.phase == 2) return;

    const int ntAll = std::min<int>(hdr.num_taps, 64);
    const int H = hdr.hidden_dim;
    const std::size_t need = sizeof(TapHeaderV1) + static_cast<std::size_t>(ntAll) * H * 2;
    if (ntAll <= 0 || H <= 0 || len < need) return;

    const auto *raw = reinterpret_cast<const std::uint16_t *>(data + sizeof(TapHeaderV1));
    const std::size_t totalElems = static_cast<std::size_t>(ntAll) * H;
    std::vector<float> tapsNxH(totalElems);
    for (std::size_t i = 0; i < totalElems; ++i) {
        const float rawV = bf16_to_f32(raw[i]);
        tapsNxH[i] = std::isfinite(rawV) ? rawV : 0.f;
    }

    bool inThinking = m_inThinking;
    if (hdr.token_id == 248068) inThinking = true;
    else if (hdr.token_id == 248069) inThinking = false;
    if ((hdr.reserved & 0x80000000u) != 0u) inThinking = ((hdr.reserved & 0x40000000u) != 0u);
    const QString tokText = resolveTokenText(hdr.token_id);

    m_lastIxenSeq = hdr.seq;
    m_lastIxenTimer.restart();
    emit xenobraneTapReady(tapsNxH, ntAll, H, hdr.token_id, tokText, hdr.pos, inThinking, hdr.phase == 0);
}

void TapScopeItem::handleImet(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapMetaHeaderV1)) return;
    TapMetaHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    const std::size_t layersBytes = static_cast<std::size_t>(hdr.num_taps) * sizeof(std::int32_t);
    const std::size_t need = sizeof(TapMetaHeaderV1) + layersBytes + hdr.model_id_len;
    if (len < need) return;

    m_streamTapLayers.resize(hdr.num_taps);
    for (std::uint16_t i = 0; i < hdr.num_taps; ++i) {
        std::int32_t layer = 0;
        std::memcpy(&layer, data + sizeof(TapMetaHeaderV1) + static_cast<std::size_t>(i) * sizeof(std::int32_t),
                    sizeof(layer));
        m_streamTapLayers[i] = layer;
    }
    const char *midPtr = reinterpret_cast<const char *>(data + sizeof(TapMetaHeaderV1) + layersBytes);
    const QString newModelId = QString::fromUtf8(midPtr, static_cast<int>(hdr.model_id_len));
    if (m_streamModelId != newModelId) {
        m_streamModelId = newModelId;
        if (m_inBurst) {
            m_telemetryDirty = true;
        } else {
            emit telemetryChanged();
        }
    }
}

void TapScopeItem::handleIlog(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapLogitHeaderV1)) return;
    TapLogitHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));

    bool changed = false;
    if ((hdr.flags & 1u) != 0u && std::isfinite(hdr.entropy_nats)) {
        m_entropyD3 = static_cast<double>(hdr.entropy_nats);
        if (!m_samples.empty() && m_samples.back().pos == hdr.pos) {
            m_samples.back().entropy = hdr.entropy_nats;
        }
        if (!m_thermalHistory.empty() && m_thermalHistory.back().pos == hdr.pos) {
            m_thermalHistory.back().entropy = hdr.entropy_nats;
        }
        changed = true;
    }
    if ((hdr.flags & 2u) != 0u && std::isfinite(hdr.top1_prob)) {
        m_top1Prob = static_cast<double>(hdr.top1_prob);
        changed = true;
    }
    if ((hdr.flags & 4u) != 0u && std::isfinite(hdr.top2_margin)) {
        m_top2Margin = static_cast<double>(hdr.top2_margin);
        changed = true;
    }
    if (changed) {
        m_dirty = true;
        if (m_inBurst) {
            m_telemetryDirty = true;
        } else {
            emit telemetryChanged();
        }
    }
}

static std::vector<TapScopeItem::LensToken> parseLensTokens(const QJsonArray &arr) {
    std::vector<TapScopeItem::LensToken> out;
    out.reserve(static_cast<std::size_t>(arr.size()));
    for (const auto &item : arr) {
        const auto to = item.toObject();
        TapScopeItem::LensToken lt;
        lt.id = to.value("id").toInt();
        lt.token = to.value("token").toString();
        lt.prob = static_cast<float>(to.value("prob").toDouble());
        lt.logit = static_cast<float>(to.value("logit").toDouble());
        out.push_back(std::move(lt));
    }
    return out;
}

void TapScopeItem::ingestLensJson(const QJsonObject &obj) {
    const auto arr = obj.value("depths").toArray();
    if (arr.size() < 4) return;

    m_lastLensMode = obj.value("lens_mode").toString("logit");
    m_lastNeuronLensEnabled = obj.value("neuron_lens_enabled").toBool(false);
    m_lastUsedRsLens = obj.value("used_rs_lens").toBool(false);
    m_lastHubStripped = obj.value("hub_stripped").toBool(false);
    m_lastNeuronLayer = obj.value("neuron_layer").toInt(-1);

    std::unordered_map<QString, std::array<float, 4>> raceMap;
    for (int d = 0; d < 4; ++d) {
        const auto dobj = arr[d].toObject();
        auto &ld = m_lensDepths[static_cast<std::size_t>(d)];
        ld.layer = dobj.value("layer").toInt();
        ld.rms = static_cast<float>(dobj.value("rms").toDouble());
        ld.entropy = static_cast<float>(dobj.value("entropy").toDouble());
        ld.klToFinal = static_cast<float>(dobj.value("kl_to_final").toDouble());
        const auto srms = dobj.value("stream_rms").toArray();
        ld.streamCount = std::min(4, static_cast<int>(srms.size()));
        ld.streamRms.fill(0.f);
        for (int s = 0; s < ld.streamCount; ++s) {
            ld.streamRms[static_cast<std::size_t>(s)] = static_cast<float>(srms[s].toDouble());
        }
        ld.topk = parseLensTokens(dobj.value("topk").toArray());
        ld.rTopk = parseLensTokens(dobj.value("r_topk").toArray());
        ld.sTopk = parseLensTokens(dobj.value("s_topk").toArray());
        for (const auto &lt : ld.topk) {
            raceMap[lt.token][static_cast<std::size_t>(d)] = lt.prob;
        }
    }

    m_neuronUnits.clear();
    const auto uarr = obj.value("units").toArray();
    m_neuronUnits.reserve(static_cast<std::size_t>(uarr.size()));
    for (const auto &uval : uarr) {
        const auto uo = uval.toObject();
        NeuronUnit u;
        u.layer = uo.value("layer").toInt();
        u.kind = uo.value("kind").toString();
        u.unitId = uo.value("unit_id").toString();
        u.depthBand = uo.value("depth_band").toString();
        u.expert = uo.value("expert").toInt(-1);
        u.index = uo.value("index").toInt();
        u.pole = uo.value("pole").toInt(1);
        u.activation = static_cast<float>(uo.value("activation").toDouble());
        u.routerWeight = static_cast<float>(uo.value("router_weight").toDouble(1.0));
        u.writeNorm = static_cast<float>(uo.value("write_norm").toDouble());
        u.effectSize = static_cast<float>(uo.value("effect_size").toDouble());
        u.vocabSkew = static_cast<float>(uo.value("vocab_skew").toDouble());
        u.writeR = parseLensTokens(uo.value("write_r").toArray());
        u.writeS = parseLensTokens(uo.value("write_s").toArray());
        m_neuronUnits.push_back(std::move(u));
    }

    // Sort top-6 competing race candidates by max probability across D0..D3 (preferring D3 winners).
    std::vector<RaceCurve> curves;
    curves.reserve(raceMap.size());
    for (const auto &[tok, probs] : raceMap) {
        curves.push_back({tok, probs});
    }
    std::sort(curves.begin(), curves.end(), [](const RaceCurve &a, const RaceCurve &b) {
        const float sa = a.probs[3] * 1.5f + std::max({a.probs[0], a.probs[1], a.probs[2]});
        const float sb = b.probs[3] * 1.5f + std::max({b.probs[0], b.probs[1], b.probs[2]});
        return sa > sb;
    });
    if (curves.size() > 6) curves.resize(6);
    m_raceCurves = std::move(curves);

    m_entropyD3 = m_lensDepths[3].entropy;
    m_klD0D3 = m_lensDepths[0].klToFinal;
    m_hasLensProbe = true;
    m_lensHistory.push_back(m_lensDepths);
    while (m_lensHistory.size() > 24) m_lensHistory.pop_front();

    // Also push full 4-depth branching snapshot onto m_depthHistory for SpaceViewerItem & 3D Word Space!
    {
        DepthSnapshot ds;
        ds.pos = ++m_lensProbeSeq;
        ds.entropyD3 = m_lensDepths[3].entropy;
        std::unordered_map<int, RaceCandidate> byId;
        for (int d = 0; d < 4; ++d) {
            const auto &ld = m_lensDepths[static_cast<std::size_t>(d)];
            auto &dp = ds.preds[static_cast<std::size_t>(d)];
            dp.entropy = ld.entropy;
            if (!ld.topk.empty()) {
                dp.topId = ld.topk[0].id;
                dp.topTok = sanitizeTapToken(ld.topk[0].token);
                dp.topProb = ld.topk[0].prob;
            }
            if (ld.topk.size() > 1) {
                dp.altTok = sanitizeTapToken(ld.topk[1].token);
                dp.altProb = ld.topk[1].prob;
            }
            for (const auto &lt : ld.topk) {
                if (lt.id < 0) continue;
                auto &rc = byId[lt.id];
                rc.id = lt.id;
                if (rc.tok.isEmpty()) rc.tok = sanitizeTapToken(lt.token);
                rc.probs[static_cast<std::size_t>(d)] = std::max(rc.probs[static_cast<std::size_t>(d)], lt.prob);
            }
        }
        ds.race.reserve(byId.size());
        for (auto &[id, rc] : byId) ds.race.push_back(std::move(rc));
        std::sort(ds.race.begin(), ds.race.end(), [](const RaceCandidate &a, const RaceCandidate &b) {
            const float ma = std::max({a.probs[0], a.probs[1], a.probs[2], a.probs[3]});
            const float mb = std::max({b.probs[0], b.probs[1], b.probs[2], b.probs[3]});
            return ma > mb;
        });
        if (ds.race.size() > 8) ds.race.resize(8);
        const int wid = ds.preds[3].topId;
        ds.convergeDepth = 3;
        for (int d = 0; d < 4; ++d) {
            if (ds.preds[static_cast<std::size_t>(d)].topId == wid) {
                ds.convergeDepth = d;
                break;
            }
        }
        if (m_tapLens && wid >= 0) {
            bool allPos = true;
            for (int d = 0; d < 4; ++d) {
                auto it = m_tapLens->idToRow.find(ds.preds[static_cast<std::size_t>(d)].topId);
                if (it != m_tapLens->idToRow.end()) {
                    ds.depthPos[static_cast<std::size_t>(d)] =
                        m_tapLens->projectUnitQ3(m_tapLens->WTop.data() + std::size_t(it->second) * m_tapLens->H);
                } else {
                    allPos = false;
                }
            }
            auto itW = m_tapLens->idToRow.find(wid);
            if (itW != m_tapLens->idToRow.end()) {
                ds.targetPos = m_tapLens->projectUnitQ3(m_tapLens->WTop.data() + std::size_t(itW->second) * m_tapLens->H);
                if (allPos) ds.hasDepthPos = true;
            }
        }
        if (wid >= 0) {
            m_depthPreds = ds.preds;
            m_depthHistory.push_back(std::move(ds));
            while (m_depthHistory.size() > kMaxDepthHistory) m_depthHistory.pop_front();
            ++m_traceRevision;
        }
    }

    // Also update thermal readout immediately when running a /v1/lens probe!
    pushThermalPoint(estimateDynTemp(static_cast<float>(m_entropyD3), false),
                     static_cast<float>(m_entropyD3), 0.f, false, false, m_pos);

    emit telemetryChanged();
    emit lensDataChanged();
    emit traceChanged();
    update();
}

void TapScopeItem::ingestVectorDecodeJson(const QJsonObject &obj) {
    m_vectorDecode.slug = obj.value("slug").toString();
    m_vectorDecode.layer = obj.value("layer").toInt(-1);
    m_vectorDecode.usedRs = obj.value("used_rs_lens").toBool(false);
    m_vectorDecode.hubStripped = obj.value("hub_stripped").toBool(false);
    m_vectorDecode.rPos = parseLensTokens(obj.value("r_pos").toArray());
    m_vectorDecode.rNeg = parseLensTokens(obj.value("r_neg").toArray());
    m_vectorDecode.sPos = parseLensTokens(obj.value("s_pos").toArray());
    m_vectorDecode.sNeg = parseLensTokens(obj.value("s_neg").toArray());
    emit lensDataChanged();
    update();
}

void TapScopeItem::mousePressEvent(QMouseEvent *event) {
    m_dragging = true;
    m_lastMouse = event->position();
}

void TapScopeItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) return;
    const QPointF d = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    m_yaw += d.x() * 0.012;
    m_pitch = std::clamp(m_pitch + d.y() * 0.012, -1.35, 1.35);
    update();
}

void TapScopeItem::mouseReleaseEvent(QMouseEvent *) {
    m_dragging = false;
}

void TapScopeItem::wheelEvent(QWheelEvent *event) {
    const double step = event->angleDelta().y() > 0 ? 1.1 : 0.91;
    m_zoom = std::clamp(m_zoom * step, 0.55, 2.2);
    update();
}

void TapScopeItem::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40) return;

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), QColor("#080B14"));

    // Split horizontally into 3 instrument panes:
    //   [0..44%] 4-Depth Residual Oscilloscope | [44..72%] 64-Bin Spectrum | [72..100%] 3D Sphere
    const double x1 = W * 0.44;
    const double x2 = W * 0.72;
    p->setPen(QPen(QColor("#271a42"), 1));
    p->drawLine(QPointF(x1, 8), QPointF(x1, H - 8));
    p->drawLine(QPointF(x2, 8), QPointF(x2, H - 8));

    QFont mono("monospace");
    mono.setPixelSize(9);
    p->setFont(mono);

    // ── Pane 1: 4-Depth Residual RMS Oscilloscope ──────────────────────────────────────────────
    const QRectF rScope(10, 22, x1 - 20, H - 32);
    p->setPen(QColor("#8c7aa8"));
    p->drawText(QRectF(10, 4, x1 - 140, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("SCOPE · %1 · Δ %2").arg(m_phase).arg(m_depthDrift, 0, 'f', 2));

    // Faint violet phosphor grid
    p->setPen(QPen(QColor("#1a102e"), 1));
    for (int g = 0; g <= 4; ++g) {
        const double gy = rScope.top() + (rScope.height() * g) / 4.0;
        p->drawLine(QPointF(rScope.left(), gy), QPointF(rScope.right(), gy));
    }

    const std::array<QColor, 4> dCols = {QColor("#818cf8"), QColor("#a855f7"), QColor("#e879f9"),
                                         QColor("#f5d0fe")};
    const std::array<QString, 4> dLbls = {"D0", "D1", "D2", "D3"};

    if (!m_samples.empty()) {
        float maxRms = 1.0f;
        for (const auto &s : m_samples) {
            for (float r : s.rms) maxRms = std::max(maxRms, r);
        }
        const int N = static_cast<int>(m_samples.size());
        for (int d = 0; d < 4; ++d) {
            QPainterPath path;
            for (int i = 0; i < N; ++i) {
                const double px = rScope.left() + (rScope.width() * i) / std::max(1, N - 1);
                const double norm = std::clamp(m_samples[static_cast<std::size_t>(i)].rms[static_cast<std::size_t>(d)] / maxRms, 0.0f, 1.0f);
                const double py = rScope.bottom() - norm * (rScope.height() - 6) - 3;
                if (i == 0) path.moveTo(px, py);
                else path.lineTo(px, py);
            }
            QColor glow = dCols[static_cast<std::size_t>(d)];
            glow.setAlpha(48);
            p->setPen(QPen(glow, 4.0));
            p->drawPath(path);
            p->setPen(QPen(dCols[static_cast<std::size_t>(d)], 1.6));
            p->drawPath(path);
        }
    } else {
        p->setPen(QColor("#624f85"));
        p->drawText(rScope, Qt::AlignCenter, "Awaiting live stream…");
    }

    // Legend pills
    for (int d = 0; d < 4; ++d) {
        const double lx = rScope.right() - (4 - d) * 26;
        p->setPen(dCols[static_cast<std::size_t>(d)]);
        p->drawText(QPointF(lx, 14), dLbls[static_cast<std::size_t>(d)]);
    }

    // ── Pane 2: 64-Bin Residual Energy Spectrum ────────────────────────────────────────────────
    const QRectF rSpec(x1 + 10, 22, x2 - x1 - 20, H - 32);
    p->setPen(QColor("#8c7aa8"));
    p->drawText(QRectF(x1 + 10, 4, x2 - x1 - 18, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("SPECTRUM · %1×").arg(m_specRatio, 0, 'f', 2));

    const double barW = std::max(1.5, rSpec.width() / 64.0);
    for (int b = 0; b < 64; ++b) {
        const double v = std::clamp(static_cast<double>(m_spectrum[static_cast<std::size_t>(b)]), 0.0, 1.0);
        const double pk = std::clamp(static_cast<double>(m_spectrumPeak[static_cast<std::size_t>(b)]), 0.0, 1.0);
        const double bx = rSpec.left() + b * barW;
        const double bh = v * (rSpec.height() - 4);
        QColor bc = QColor::fromHsvF(0.69 + 0.18 * (b / 64.0), 0.72, 0.90);
        p->fillRect(QRectF(bx, rSpec.bottom() - bh, std::max(1.0, barW - 1.0), bh), bc);
        const double py = rSpec.bottom() - pk * (rSpec.height() - 4);
        p->fillRect(QRectF(bx, py - 1.5, std::max(1.0, barW - 1.0), 1.5), QColor("#f0abfc"));
    }

    // ── Pane 3: Interactive 3D Latent & Surprisal Sphere ───────────────────────────────────────
    const QRectF rSph(x2 + 8, 22, W - x2 - 16, H - 30);
    p->setPen(QColor("#8c7aa8"));
    p->drawText(QRectF(x2 + 10, 4, W - x2 - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("SPHERE · %1").arg(m_pos));

    const double cx = rSph.center().x();
    const double cy = rSph.center().y();
    const double rad = std::min(rSph.width(), rSph.height()) * 0.42 * m_zoom;

    // Wireframe sphere meridian + equator rings
    p->setPen(QPen(QColor("#251840"), 1));
    p->drawEllipse(QPointF(cx, cy), rad, rad);
    for (int ring = 0; ring < 3; ++ring) {
        QPainterPath rp;
        bool first = true;
        for (int a = 0; a <= 48; ++a) {
            const double th = (2.0 * 3.14159265358979323846 * a) / 48.0;
            Vec3 v;
            if (ring == 0) v = {std::cos(th), 0.0, std::sin(th)};
            else if (ring == 1) v = {std::cos(th), std::sin(th), 0.0};
            else v = {0.0, std::sin(th), std::cos(th)};
            QPointF pt;
            double depth = 0.0;
            if (project3(cx, cy, rad, rotate3(v, m_yaw, m_pitch), pt, depth)) {
                if (first) { rp.moveTo(pt); first = false; }
                else rp.lineTo(pt);
            }
        }
        p->drawPath(rp);
    }

    // Trajectory comet trail inside 3D sphere
    const int nS = static_cast<int>(m_samples.size());
    if (nS > 1) {
        const int start = std::max(0, nS - 80);
        QPointF prevPt;
        bool hasPrev = false;
        for (int i = start; i < nS; ++i) {
            const auto &sm = m_samples[static_cast<std::size_t>(i)];
            QPointF pt;
            double depth = 0.0;
            if (project3(cx, cy, rad, rotate3({sm.x, sm.y, sm.z}, m_yaw, m_pitch), pt, depth)) {
                const double t = static_cast<double>(i - start) / std::max(1, nS - 1 - start);
                QColor col = m_accent;
                col.setAlpha(static_cast<int>(35 + 215 * t));
                if (hasPrev) {
                    p->setPen(QPen(col, 1.0 + 1.8 * t));
                    p->drawLine(prevPt, pt);
                }
                if (i == nS - 1) {
                    QRadialGradient rg(pt, 10.0);
                    rg.setColorAt(0.0, QColor("#ffffff"));
                    rg.setColorAt(0.45, m_accent);
                    rg.setColorAt(1.0, QColor(0, 0, 0, 0));
                    p->setBrush(rg);
                    p->setPen(Qt::NoPen);
                    p->drawEllipse(pt, 10.0, 10.0);
                }
                prevPt = pt;
                hasPrev = true;
            }
        }
    }
}

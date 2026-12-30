#pragma once

#include <QColor>
#include <QElapsedTimer>
#include <QJsonObject>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QSocketNotifier>
#include <QTimer>

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

// Native QPainter 4-depth residual oscilloscope, 64-bin spectrum, and interactive 3D Latent Sphere.
// Binds directly to autobrane-serve's AF_UNIX SOCK_DGRAM ITAP/ITOK socket,
// ingests live `/v1/lens` 4-depth Logit/R/S-Lens snapshots, and optionally decodes live 4-depth
// competing predictions via a compact QTPL tap-lens sidecar for the Embedded Vocabulary Space Path.
class TapScopeItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString socketPath READ socketPath WRITE setSocketPath NOTIFY socketPathChanged)
    Q_PROPERTY(QString vocabPath READ vocabPath WRITE setVocabPath NOTIFY vocabChanged)
    Q_PROPERTY(QString tapLensPath READ tapLensPath WRITE setTapLensPath NOTIFY tapLensChanged)
    Q_PROPERTY(bool tapLensActive READ tapLensActive NOTIFY tapLensChanged)
    Q_PROPERTY(int traceLength READ traceLength NOTIFY traceChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QString phase READ phase NOTIFY telemetryChanged)
    Q_PROPERTY(double tokPerSec READ tokPerSec NOTIFY telemetryChanged)
    Q_PROPERTY(double specRatio READ specRatio NOTIFY telemetryChanged)
    Q_PROPERTY(double depthDrift READ depthDrift NOTIFY telemetryChanged)
    Q_PROPERTY(double latentVelocity READ latentVelocity NOTIFY telemetryChanged)
    Q_PROPERTY(double entropyD3 READ entropyD3 NOTIFY telemetryChanged)
    Q_PROPERTY(double top1Prob READ top1Prob NOTIFY telemetryChanged)
    Q_PROPERTY(double top2Margin READ top2Margin NOTIFY telemetryChanged)
    Q_PROPERTY(QString streamModelId READ streamModelId NOTIFY telemetryChanged)
    Q_PROPERTY(double klD0D3 READ klD0D3 NOTIFY telemetryChanged)
    Q_PROPERTY(int position READ position NOTIFY telemetryChanged)
    Q_PROPERTY(int specAccepted READ specAccepted NOTIFY telemetryChanged)
    Q_PROPERTY(int specWidth READ specWidth NOTIFY telemetryChanged)
    Q_PROPERTY(quint64 packetsTotal READ packetsTotal NOTIFY telemetryChanged)
    Q_PROPERTY(bool hasLensProbe READ hasLensProbe NOTIFY lensDataChanged)
    Q_PROPERTY(QString dynTempMode READ dynTempMode WRITE setDynTempMode NOTIFY telemetryChanged)
    Q_PROPERTY(double temperature READ temperature WRITE setTemperature NOTIFY telemetryChanged)
    Q_PROPERTY(double thinkingTemperature READ thinkingTemperature WRITE setThinkingTemperature NOTIFY telemetryChanged)
    Q_PROPERTY(double dynTempMin READ dynTempMin WRITE setDynTempMin NOTIFY telemetryChanged)
    Q_PROPERTY(double dynTempHHi READ dynTempHHi WRITE setDynTempHHi NOTIFY telemetryChanged)
    Q_PROPERTY(bool thermalKick READ thermalKick WRITE setThermalKick NOTIFY telemetryChanged)
    Q_PROPERTY(double liveEffTemp READ liveEffTemp NOTIFY telemetryChanged)
    Q_PROPERTY(bool inThinkingPhase READ inThinkingPhase NOTIFY telemetryChanged)

public:
    struct Sample {
        std::array<float, 4> rms{};
        float drift = 0.f;
        float vel = 0.f;
        float x = 0.f, y = 0.f, z = 0.f;  // 3D trajectory point in unit sphere
        float c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float entropy = 0.f;
        float kl = 0.f;
        int pos = 0;
    };

    struct ThermalPoint {
        float effTemp = 0.65f;
        float entropy = 0.f;
        float repBoost = 0.f;
        bool inThinking = false;
        bool exactGpu = false;
        int pos = 0;
    };

    struct LensToken {
        int id = -1;
        QString token;
        float prob = 0.f;
        float logit = 0.f;
    };

    struct LensDepth {
        int layer = 0;
        float rms = 0.f;
        float entropy = 0.f;
        float klToFinal = 0.f;
        std::array<float, 4> streamRms{};
        int streamCount = 4;
        std::vector<LensToken> topk;
        std::vector<LensToken> rTopk;
        std::vector<LensToken> sTopk;
    };

    struct NeuronUnit {
        int layer = 0;
        QString kind;       // "gdn_attn" | "qsa_attn" | "moe_expert" | "shared_mlp" | "dense_mlp"
        QString unitId;     // e.g. "L19 a412 +"
        QString depthBand;  // "sensory" | "association" | "workspace" | "motor"
        int expert = -1;
        int index = 0;
        int pole = 1;
        float activation = 0.f;
        float routerWeight = 1.f;
        float writeNorm = 0.f;
        float effectSize = 0.f;
        float vocabSkew = 0.f;
        std::vector<LensToken> writeR;
        std::vector<LensToken> writeS;
    };

    struct VectorDecode {
        QString slug;
        int layer = -1;
        bool usedRs = false;
        bool hubStripped = false;
        std::vector<LensToken> rPos;
        std::vector<LensToken> rNeg;
        std::vector<LensToken> sPos;
        std::vector<LensToken> sNeg;
    };

    struct RaceCurve {
        QString token;
        std::array<float, 4> probs{};
    };

    struct DepthPred {
        int topId = -1;
        QString topTok;
        float topProb = 0.f;
        QString altTok;
        float altProb = 0.f;
        float entropy = 0.f;
    };

    struct RaceCandidate {
        int id = -1;
        QString tok;
        std::array<float, 4> probs{};
    };

    struct WordAnchor {
        int id = -1;
        QString tok;
        float x = 0.f, y = 0.f, z = 0.f;
        int group = 0;  // 0=code/sym, 1=word, 2=cap/concept, 3=num
    };

    struct DepthSnapshot {
        std::array<DepthPred, 4> preds{};
        std::array<std::array<float, 3>, 4> depthPos{};  // D0..D3 path inside 3D Q3 word space
        std::array<float, 3> targetPos{};                // 3D pos of winning token in W_top
        std::vector<RaceCandidate> race;                 // competing tokens across D0..D3
        int convergeDepth = 3;
        float entropyD3 = 0.f;
        bool inThinking = false;
        bool hasDepthPos = false;
        int pos = 0;
    };

    explicit TapScopeItem(QQuickItem *parent = nullptr);
    ~TapScopeItem() override;

    void paint(QPainter *painter) override;

    QString socketPath() const { return m_socketPath; }
    void setSocketPath(const QString &path);

    QString vocabPath() const { return m_vocabPath; }
    void setVocabPath(const QString &path);
    QString resolveTokenText(int tokenId) const;

    QString tapLensPath() const { return m_tapLensPath; }
    void setTapLensPath(const QString &path);
    bool tapLensActive() const { return m_tapLensActive; }
    int traceLength() const { return static_cast<int>(m_depthHistory.size()); }
    quint64 traceRevision() const { return m_traceRevision; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QString phase() const { return m_phase; }
    double tokPerSec() const { return m_tokPerSec; }
    double specRatio() const { return m_specRatio; }
    double depthDrift() const { return m_depthDrift; }
    double latentVelocity() const { return m_latentVelocity; }
    double entropyD3() const { return m_entropyD3; }
    double top1Prob() const { return m_top1Prob; }
    double top2Margin() const { return m_top2Margin; }
    QString streamModelId() const { return m_streamModelId; }
    double klD0D3() const { return m_klD0D3; }
    int position() const { return m_pos; }
    int specAccepted() const { return m_specAccepted; }
    int specWidth() const { return m_specWidth; }
    quint64 packetsTotal() const { return m_packetsTotal; }
    bool hasLensProbe() const { return m_hasLensProbe; }

    QString dynTempMode() const { return m_dynTempMode; }
    void setDynTempMode(const QString &m) { if (m_dynTempMode != m) { m_dynTempMode = m; emit telemetryChanged(); } }
    double temperature() const { return m_temperature; }
    void setTemperature(double v) { if (m_temperature != v) { m_temperature = v; emit telemetryChanged(); } }
    double thinkingTemperature() const { return m_thinkingTemperature; }
    void setThinkingTemperature(double v) { if (m_thinkingTemperature != v) { m_thinkingTemperature = v; emit telemetryChanged(); } }
    double dynTempMin() const { return m_dynTempMin; }
    void setDynTempMin(double v) { if (m_dynTempMin != v) { m_dynTempMin = v; emit telemetryChanged(); } }
    double dynTempHHi() const { return m_dynTempHHi; }
    void setDynTempHHi(double v) { if (m_dynTempHHi != v) { m_dynTempHHi = v; emit telemetryChanged(); } }
    bool thermalKick() const { return m_thermalKick; }
    void setThermalKick(bool v) { if (m_thermalKick != v) { m_thermalKick = v; emit telemetryChanged(); } }
    double liveEffTemp() const { return m_liveEffTemp; }
    bool inThinkingPhase() const { return m_inThinking; }

    Q_INVOKABLE void ingestLensJson(const QJsonObject &obj);
    Q_INVOKABLE void ingestVectorDecodeJson(const QJsonObject &obj);
    Q_INVOKABLE void registerTokenText(int tokenId, const QString &text);
    Q_INVOKABLE void clearDynamicTokens();
    Q_INVOKABLE void clearHistory();
    Q_INVOKABLE void clearTrace();

    // Read-only accessors for modular LensWidgetItem & SpaceViewerItem views.
    const std::deque<Sample> &samples() const { return m_samples; }
    const std::deque<DepthSnapshot> &depthHistory() const { return m_depthHistory; }
    const std::vector<WordAnchor> &wordAnchors() const { return m_wordAnchors; }
    const std::array<DepthPred, 4> &latestDepthPreds() const { return m_depthPreds; }
    const std::deque<ThermalPoint> &thermalHistory() const { return m_thermalHistory; }
    float thinkMeanTemp() const { return m_thinkMeanTemp; }
    float answerMeanTemp() const { return m_answerMeanTemp; }
    float answerCoolFrac() const { return m_answerCoolFrac; }
    float lastRepBoost() const { return m_lastRepBoost; }
    bool lastExactGpuTemp() const { return m_lastExactGpuTemp; }
    const std::array<float, 64> &spectrum() const { return m_spectrum; }
    const std::array<float, 64> &spectrumPeak() const { return m_spectrumPeak; }
    const std::array<LensDepth, 4> &lensDepths() const { return m_lensDepths; }
    const std::vector<RaceCurve> &raceCurves() const { return m_raceCurves; }
    const std::deque<std::array<LensDepth, 4>> &lensHistory() const { return m_lensHistory; }
    const std::array<float, 16> &sig16() const { return m_sig16; }
    const std::vector<NeuronUnit> &neuronUnits() const { return m_neuronUnits; }
    const VectorDecode &vectorDecode() const { return m_vectorDecode; }
    QString lastLensMode() const { return m_lastLensMode; }
    bool lastNeuronLensEnabled() const { return m_lastNeuronLensEnabled; }
    bool lastUsedRsLens() const { return m_lastUsedRsLens; }
    bool lastHubStripped() const { return m_lastHubStripped; }
    int lastNeuronLayer() const { return m_lastNeuronLayer; }

signals:
    void socketPathChanged();
    void vocabChanged();
    void tapLensChanged();
    void traceChanged();
    void accentColorChanged();
    void telemetryChanged();
    void lensDataChanged();
    void xenobraneTapReady(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                           int tokenId, const QString &tokText, int pos,
                           bool inThinking, bool isPrefill);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct TapLensBundle;
    struct VocabTable;

    void bindSocket();
    void closeSocket();
    void onSocketReadable();
    void handleItap(const std::uint8_t *data, std::size_t len);
    void handleIxen(const std::uint8_t *data, std::size_t len);
    void handleItok(const std::uint8_t *data, std::size_t len);
    void handleImet(const std::uint8_t *data, std::size_t len);
    void handleIlog(const std::uint8_t *data, std::size_t len);
    void decodeTapLensAsync(const std::uint16_t *raw, int H, int pos, int tokId, bool inThinking);
    void appendLiveToken(int tokenId, int pos, bool inThinking);
    void rebuildWordAnchors();
    void pushThermalPoint(float effTemp, float entropy, float repBoost, bool inThinking, bool exactGpu, int pos);
    float estimateDynTemp(float entropyNats, bool inThinking) const;

    QString m_socketPath;
    QString m_vocabPath;
    std::shared_ptr<const VocabTable> m_vocab;
    std::unordered_map<int, QString> m_dynamicTokens;
    std::shared_ptr<std::atomic<std::uint64_t>> m_vocabLoadGen =
        std::make_shared<std::atomic<std::uint64_t>>(0);
    QString m_boundPath;
    std::uint64_t m_boundDev = 0;
    std::uint64_t m_boundIno = 0;
    int m_socketCheckTicks = 0;
    QString m_tapLensPath;
    bool m_tapLensActive = false;
    std::shared_ptr<const TapLensBundle> m_tapLens;
    std::shared_ptr<std::atomic<bool>> m_tapLensBusy = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> m_tapLensLoading = std::make_shared<std::atomic<bool>>(false);
    std::uint64_t m_tapLensLoadGen = 0;
    bool m_tapLensPendingReload = false;
    std::array<DepthPred, 4> m_depthPreds{};
    std::deque<DepthSnapshot> m_depthHistory;
    std::vector<WordAnchor> m_wordAnchors;
    quint64 m_traceRevision = 0;
    bool m_exactStream = false;
    bool m_traceResetPending = false;
    int m_lastTracePos = -1;
    int m_lensProbeSeq = 0;
    static constexpr std::size_t kMaxDepthHistory = 256;
    QColor m_accent = QColor("#a855f7");
    int m_fd = -1;
    std::unique_ptr<QSocketNotifier> m_notifier;
    QTimer m_repaintTimer;

    QString m_phase = "IDLE";
    double m_tokPerSec = 0.0;
    double m_specRatio = 1.0;
    double m_depthDrift = 0.0;
    double m_latentVelocity = 0.0;
    double m_entropyD3 = 0.0;
    double m_top1Prob = 0.0;
    double m_top2Margin = 0.0;
    QString m_streamModelId;
    std::vector<int> m_streamTapLayers;
    double m_klD0D3 = 0.0;
    int m_pos = 0;
    int m_specAccepted = 0;
    int m_specWidth = 0;
    quint64 m_packetsTotal = 0;
    std::uint64_t m_lastDecodeUs = 0;
    std::uint32_t m_lastIxenSeq = 0;
    QElapsedTimer m_lastIxenTimer;

    std::deque<Sample> m_samples;
    std::vector<float> m_prevFinal;
    std::vector<std::uint8_t> m_recvBuf;
    std::vector<float> m_trigCos;
    std::vector<float> m_trigSin;
    std::vector<float> m_trigCos3;
    std::array<float, 64> m_spectrum{};
    std::array<float, 64> m_spectrumPeak{};
    std::array<float, 16> m_sig16{};
    bool m_inBurst = false;
    bool m_telemetryDirty = false;
    bool m_traceDirty = false;

    bool m_hasLensProbe = false;
    std::array<LensDepth, 4> m_lensDepths{};
    std::vector<RaceCurve> m_raceCurves;
    std::deque<std::array<LensDepth, 4>> m_lensHistory;
    QString m_lastLensMode = "logit";
    bool m_lastNeuronLensEnabled = false;
    bool m_lastUsedRsLens = false;
    bool m_lastHubStripped = false;
    int m_lastNeuronLayer = -1;
    std::vector<NeuronUnit> m_neuronUnits;
    VectorDecode m_vectorDecode;

    // Interactive 3D sphere orbit state
    double m_yaw = 0.58;
    double m_pitch = 0.34;
    double m_zoom = 1.0;
    bool m_dragging = false;
    QPointF m_lastMouse;
    bool m_dirty = false;

    // Live Dynamic Temperature telemetry state
    QString m_dynTempMode = "hybrid";
    double m_temperature = 0.65;
    double m_thinkingTemperature = 0.93;
    double m_dynTempMin = 0.15;
    double m_dynTempHHi = 1.80;
    bool m_thermalKick = true;
    bool m_inThinking = false;
    double m_liveEffTemp = 0.65;
    float m_thinkMeanTemp = 0.f;
    float m_answerMeanTemp = 0.f;
    float m_answerCoolFrac = 0.f;
    float m_lastRepBoost = 0.f;
    bool m_lastExactGpuTemp = false;
    std::deque<ThermalPoint> m_thermalHistory;
};

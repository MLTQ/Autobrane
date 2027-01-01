#pragma once

#include "tap_scope.h"

#include <QColor>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <array>
#include <deque>
#include <vector>

// Native QPainter 12-axis Affective Circumplex Emotion Starchart for Autobrane Studio.
// Streams live residual activations from TapScopeItem (0 extra GPU overhead) and also renders
// token-level prompt probes, peak envelopes, Valence/Arousal reticles, and click/Alt+Click
// SelfIE emotion self-identification points.
class EmotionStarchartItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString modelId READ modelId WRITE setModelId NOTIFY configChanged)
    Q_PROPERTY(QString activeModel READ activeModel WRITE setActiveModel NOTIFY configChanged)
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)

    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY themeChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY themeChanged)
    Q_PROPERTY(QColor groundColor READ groundColor WRITE setGroundColor NOTIFY themeChanged)
    Q_PROPERTY(QColor panelColor READ panelColor WRITE setPanelColor NOTIFY themeChanged)
    Q_PROPERTY(QColor borderColor READ borderColor WRITE setBorderColor NOTIFY themeChanged)
    Q_PROPERTY(QColor textColor READ textColor WRITE setTextColor NOTIFY themeChanged)
    Q_PROPERTY(QColor mutedColor READ mutedColor WRITE setMutedColor NOTIFY themeChanged)
    Q_PROPERTY(bool lightMode READ lightMode WRITE setLightMode NOTIFY themeChanged)

    Q_PROPERTY(bool calibrated READ calibrated NOTIFY bankChanged)
    Q_PROPERTY(int modelLayer READ modelLayer NOTIFY bankChanged)
    Q_PROPERTY(int tapIndex READ tapIndex NOTIFY bankChanged)
    Q_PROPERTY(int hiddenDim READ hiddenDim NOTIFY bankChanged)
    Q_PROPERTY(int neutralPcsRemoved READ neutralPcsRemoved NOTIFY bankChanged)

    Q_PROPERTY(QString scaleMode READ scaleMode WRITE setScaleMode NOTIFY viewChanged)
    Q_PROPERTY(QString displayMode READ displayMode WRITE setDisplayMode NOTIFY viewChanged)
    Q_PROPERTY(int selectedIndex READ selectedIndex WRITE setSelectedIndex NOTIFY selectionChanged)
    Q_PROPERTY(int hoveredIndex READ hoveredIndex NOTIFY selectionChanged)
    Q_PROPERTY(bool hasClickedPoint READ hasClickedPoint NOTIFY selectionChanged)
    Q_PROPERTY(QString clickedPointSummary READ clickedPointSummary NOTIFY selectionChanged)

    Q_PROPERTY(double valence READ valence NOTIFY scoresChanged)
    Q_PROPERTY(double arousal READ arousal NOTIFY scoresChanged)
    Q_PROPERTY(int dominantIndex READ dominantIndex NOTIFY scoresChanged)
    Q_PROPERTY(QString dominantSlug READ dominantSlug NOTIFY scoresChanged)
    Q_PROPERTY(QString dominantLabel READ dominantLabel NOTIFY scoresChanged)
    Q_PROPERTY(double dominantScore READ dominantScore NOTIFY scoresChanged)

    Q_PROPERTY(QString liveTokenText READ liveTokenText NOTIFY scoresChanged)
    Q_PROPERTY(int liveTokenPos READ liveTokenPos NOTIFY scoresChanged)
    Q_PROPERTY(bool liveInThinking READ liveInThinking NOTIFY scoresChanged)
    Q_PROPERTY(bool liveIsPrefill READ liveIsPrefill NOTIFY scoresChanged)
    Q_PROPERTY(int liveSampleCount READ liveSampleCount NOTIFY scoresChanged)
    Q_PROPERTY(bool hasLiveResidual READ hasLiveResidual NOTIFY scoresChanged)

    Q_PROPERTY(QVariantList emotions READ emotions NOTIFY scoresChanged)
    Q_PROPERTY(QVariantList liveHistory READ liveHistory NOTIFY scoresChanged)

public:
    static constexpr int kNumEmotions = 12;

    explicit EmotionStarchartItem(QQuickItem *parent = nullptr);
    ~EmotionStarchartItem() override = default;

    void paint(QPainter *painter) override;

    QString modelId() const { return m_modelId; }
    void setModelId(const QString &id);

    QString activeModel() const { return m_activeModel; }
    void setActiveModel(const QString &id);

    TapScopeItem *source() const { return m_source; }
    void setSource(TapScopeItem *src);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);
    QColor secondaryColor() const { return m_secondary; }
    void setSecondaryColor(const QColor &c);
    QColor groundColor() const { return m_ground; }
    void setGroundColor(const QColor &c);
    QColor panelColor() const { return m_panel; }
    void setPanelColor(const QColor &c);
    QColor borderColor() const { return m_border; }
    void setBorderColor(const QColor &c);
    QColor textColor() const { return m_text; }
    void setTextColor(const QColor &c);
    QColor mutedColor() const { return m_muted; }
    void setMutedColor(const QColor &c);
    bool lightMode() const { return m_lightMode; }
    void setLightMode(bool v);

    bool calibrated() const { return m_calibrated; }
    int modelLayer() const { return m_layer; }
    int tapIndex() const { return m_tapIndex; }
    int hiddenDim() const { return m_hiddenDim; }
    int neutralPcsRemoved() const { return m_neutralPcsRemoved; }

    QString scaleMode() const { return m_scaleMode; }
    void setScaleMode(const QString &mode);
    QString displayMode() const { return m_displayMode; }
    void setDisplayMode(const QString &mode);

    int selectedIndex() const { return m_selectedIndex; }
    void setSelectedIndex(int idx);
    int hoveredIndex() const { return m_hoveredIndex; }
    bool hasClickedPoint() const { return m_hasClickedPoint; }
    QString clickedPointSummary() const { return m_clickedPointSummary; }

    double valence() const { return m_valence; }
    double arousal() const { return m_arousal; }
    int dominantIndex() const { return m_dominantIndex; }
    QString dominantSlug() const;
    QString dominantLabel() const;
    double dominantScore() const;

    QString liveTokenText() const { return m_liveTokenText; }
    int liveTokenPos() const { return m_liveTokenPos; }
    bool liveInThinking() const { return m_liveInThinking; }
    bool liveIsPrefill() const { return m_liveIsPrefill; }
    int liveSampleCount() const { return m_liveSampleCount; }
    bool hasLiveResidual() const { return !m_lastLiveResidual.empty(); }

    QVariantList emotions() const;
    QVariantList liveHistory() const;

    Q_INVOKABLE void ingestBankJson(const QVariantMap &bank);
    Q_INVOKABLE void ingestProbeScores(const QVariantList &cosList, const QVariantList &zList,
                                       const QVariantList &ghostCosList = {},
                                       const QVariantList &ghostZList = {},
                                       double valenceVal = 0.0, double arousalVal = 0.0,
                                       const QString &tokenLabel = {});
    Q_INVOKABLE void setLiveMode();
    Q_INVOKABLE void resetPeak();
    Q_INVOKABLE QString latestLiveResidualB64() const;
    Q_INVOKABLE QVariantList clickedPointWeights() const;
    Q_INVOKABLE void clearClickedPoint();

    // Exposed for unit testing live tap ingestion directly
    void ingestLiveTap(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                       int tokenId, const QString &tokText, int pos,
                       bool inThinking, bool isPrefill);

signals:
    void configChanged();
    void sourceChanged();
    void themeChanged();
    void bankChanged();
    void viewChanged();
    void selectionChanged();
    void scoresChanged();
    void spokeClicked(int index, const QString &slug);
    void starchartPointSelfieRequested(const QVariantList &weights, const QString &summaryLabel);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;

private:
    struct AxisInfo {
        QString slug;
        QString label;
        QString cluster;
        QColor color;
        float nominalValence = 0.0f;
        float nominalArousal = 0.0f;
        float pcaValence = 0.0f;
        float pcaArousal = 0.0f;
        float neutralMean = 0.0f;
        float neutralStd = 0.05f;
        float snr = 0.0f;
        QStringList topTokens;
        QStringList bottomTokens;
        std::vector<float> unitVector;
    };

    struct LiveHistItem {
        QString text;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
        std::array<float, kNumEmotions> z{};
        std::array<float, kNumEmotions> cos{};
    };

    void initDefaultAxes();
    void recomputeSummary();
    QPointF chartCenter() const;
    double chartRadius() const;
    double spokeAngleRad(int idx) const;
    double scoreToRadiusFrac(float cosVal, float zVal) const;
    int hitTestSpoke(const QPointF &pos) const;
    QVariantList computePointWeights(const QPointF &pos, QString &outSummary) const;

    QString m_modelId;
    QString m_activeModel;
    QPointer<TapScopeItem> m_source;

    QColor m_accent = QColor("#A855F7");
    QColor m_secondary = QColor("#C084FC");
    QColor m_ground = QColor("#E3E2DC");
    QColor m_panel = QColor("#E8E7E1");
    QColor m_border = QColor("#B0AFA7");
    QColor m_text = QColor("#141416");
    QColor m_muted = QColor("#5F5E58");
    bool m_lightMode = true;

    bool m_calibrated = false;
    int m_layer = -1;
    int m_tapIndex = -1;
    int m_hiddenDim = 0;
    int m_neutralPcsRemoved = 0;

    QString m_scaleMode = QStringLiteral("zscore");  // "zscore" | "cosine"
    QString m_displayMode = QStringLiteral("live");  // "live" | "probe"
    int m_selectedIndex = -1;
    int m_hoveredIndex = -1;

    bool m_hasClickedPoint = false;
    QPointF m_clickedNormPos;  // Normalized [-1, 1] in chart coordinates
    QVariantList m_clickedWeights;
    QString m_clickedPointSummary;

    std::array<AxisInfo, kNumEmotions> m_axes{};

    // Active displayed scores (EMA-smoothed in live mode, exact in probe mode)
    std::array<float, kNumEmotions> m_cos{};
    std::array<float, kNumEmotions> m_z{};
    std::array<float, kNumEmotions> m_ghostCos{};
    std::array<float, kNumEmotions> m_ghostZ{};
    bool m_hasGhost = false;

    // Separate live buffers so switching probe -> live restores live immediately
    std::array<float, kNumEmotions> m_liveCos{};
    std::array<float, kNumEmotions> m_liveZ{};
    std::array<float, kNumEmotions> m_livePeakCos{};
    std::array<float, kNumEmotions> m_livePeakZ{};
    std::vector<float> m_lastLiveResidual;
    std::deque<LiveHistItem> m_liveHistory;

    double m_valence = 0.0;
    double m_arousal = 0.0;
    int m_dominantIndex = 0;
    QString m_liveTokenText;
    int m_liveTokenPos = 0;
    bool m_liveInThinking = false;
    bool m_liveIsPrefill = false;
    int m_liveSampleCount = 0;
    QString m_probeCaption;

    QTimer m_repaintTimer;
    bool m_dirty = false;
};

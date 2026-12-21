#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>

#include <vector>

// Interactive GPU JVP Jacobian Lens visualizer:
//   - "spectrum"     : Singular Value spectrum (sigma_i) + Lyapunov contraction curve with sigma=1 stability line
//   - "token_causal" : Lower-triangular Token-to-Token Causal Jacobian heatmap ||d h_{L2,t2} / d h_{L1,t1}||_2
//   - "rs_lens"      : Dual R-Lens (J_L * x) vs S-Lens (K_L^T * x) comparison chart
class JacobianLensCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)
    Q_PROPERTY(QString displayMode READ displayMode WRITE setDisplayMode NOTIFY styleChanged)

    Q_PROPERTY(bool hasData READ hasData NOTIFY dataChanged)
    Q_PROPERTY(int srcLayer READ srcLayer NOTIFY dataChanged)
    Q_PROPERTY(int dstLayer READ dstLayer NOTIFY dataChanged)
    Q_PROPERTY(double rankMe READ rankMe NOTIFY dataChanged)
    Q_PROPERTY(double frobeniusEst READ frobeniusEst NOTIFY dataChanged)
    Q_PROPERTY(double maxContraction READ maxContraction NOTIFY dataChanged)
    Q_PROPERTY(double elapsedMs READ elapsedMs NOTIFY dataChanged)
    Q_PROPERTY(bool hasRsPack READ hasRsPack NOTIFY dataChanged)
    Q_PROPERTY(double vocabSkew READ vocabSkew NOTIFY dataChanged)
    Q_PROPERTY(QString depthBand READ depthBand NOTIFY dataChanged)

    Q_PROPERTY(int selectedModeIdx READ selectedModeIdx WRITE setSelectedModeIdx NOTIFY selectionChanged)
    Q_PROPERTY(QVariantMap selectedMode READ selectedMode NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList modes READ modes NOTIFY dataChanged)

public:
    explicit JacobianLensCanvas(QQuickItem *parent = nullptr);

    void paint(QPainter *painter) override;

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor secondaryColor() const { return m_secondary; }
    void setSecondaryColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    QString displayMode() const { return m_displayMode; }
    void setDisplayMode(const QString &mode);

    bool hasData() const { return m_hasData; }
    int srcLayer() const { return m_srcLayer; }
    int dstLayer() const { return m_dstLayer; }
    double rankMe() const { return m_rankMe; }
    double frobeniusEst() const { return m_frobeniusEst; }
    double maxContraction() const { return m_maxContraction; }
    double elapsedMs() const { return m_elapsedMs; }
    bool hasRsPack() const { return m_hasRsPack; }
    double vocabSkew() const { return m_vocabSkew; }
    QString depthBand() const { return m_depthBand; }

    int selectedModeIdx() const { return m_selectedModeIdx; }
    void setSelectedModeIdx(int idx);
    QVariantMap selectedMode() const;
    QVariantList modes() const { return m_modesVariant; }

    Q_INVOKABLE void setResult(const QVariantMap &result);
    Q_INVOKABLE void clear();

signals:
    void styleChanged();
    void dataChanged();
    void selectionChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;

private:
    struct ModeInfo {
        int index = 0;
        double sigma = 0.0;
        double lyapunov = 0.0;
        QVariantList inputVocab;
        QVariantList outputVocab;
    };

    struct TokItem {
        QString text;
        double prob = 0.0;
        double logit = 0.0;
    };

    void paintSpectrum(QPainter *p, double W, double H);
    void paintTokenCausal(QPainter *p, double W, double H);
    void paintRSLens(QPainter *p, double W, double H);

    QColor m_accent = QColor(QStringLiteral("#A855F7"));
    QColor m_secondary = QColor(QStringLiteral("#C084FC"));
    QColor m_bgColor = QColor(QStringLiteral("#090512"));
    QString m_displayMode = QStringLiteral("spectrum");

    bool m_hasData = false;
    int m_srcLayer = 0;
    int m_dstLayer = 0;
    double m_rankMe = 0.0;
    double m_frobeniusEst = 0.0;
    double m_maxContraction = 0.0;
    double m_elapsedMs = 0.0;

    std::vector<ModeInfo> m_modes;
    QVariantList m_modesVariant;
    int m_selectedModeIdx = 0;
    std::vector<QRectF> m_barHitRects;

    int m_causalDim = 0;
    QStringList m_tokenTexts;
    std::vector<float> m_causalMatrix;
    QRectF m_causalGridRect;
    int m_hoverRow = -1;
    int m_hoverCol = -1;

    bool m_hasRsPack = false;
    double m_vocabSkew = 0.0;
    QString m_depthBand;
    std::vector<TokItem> m_rTop;
    std::vector<TokItem> m_sTop;
};

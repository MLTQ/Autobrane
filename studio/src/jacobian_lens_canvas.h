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

// Interactive GPU Jacobian Lens visualizer:
//   - "grid"         : Full Layer x Token Jacobian readout matrix (lm_head(norm(J_l h)))
//                      with scrollable rows/cols, pinned-token rank heatmap, and conceptual attraction arcs
//   - "spectrum"     : Singular Value spectrum (sigma_i) + Lyapunov contraction curve with sigma=1 stability line
//   - "token_causal" : Lower-triangular Token-to-Token Causal Jacobian heatmap ||d h_{L2,t2} / d h_{L1,t1}||_2
//                      with row-share normalization, cell values, click selection, and source-flow arcs
//   - "rs_lens"      : Dual R-Lens (J_L * x) vs S-Lens (K_L^T * x) comparison chart
class JacobianLensCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)
    Q_PROPERTY(QString displayMode READ displayMode WRITE setDisplayMode NOTIFY styleChanged)
    Q_PROPERTY(bool showArcs READ showArcs WRITE setShowArcs NOTIFY styleChanged)
    Q_PROPERTY(double arcThresholdPct READ arcThresholdPct WRITE setArcThresholdPct NOTIFY styleChanged)
    Q_PROPERTY(bool causalShareMode READ causalShareMode WRITE setCausalShareMode NOTIFY styleChanged)

    // Classic JVP Spectrum / Token Causal / R-S Lens properties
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

    Q_PROPERTY(int selectedCausalRow READ selectedCausalRow NOTIFY causalSelectionChanged)
    Q_PROPERTY(int selectedCausalCol READ selectedCausalCol NOTIFY causalSelectionChanged)
    Q_PROPERTY(int causalDim READ causalDim NOTIFY dataChanged)
    Q_PROPERTY(QVariantMap causalBreakdown READ causalBreakdown NOTIFY causalSelectionChanged)
    Q_PROPERTY(QVariantList rLensTop READ rLensTop NOTIFY dataChanged)
    Q_PROPERTY(QVariantList sLensTop READ sLensTop NOTIFY dataChanged)

    // Full Layer x Token Jacobian Readout Grid properties
    Q_PROPERTY(bool hasGridData READ hasGridData NOTIFY gridDataChanged)
    Q_PROPERTY(int gridLayerCount READ gridLayerCount NOTIFY gridDataChanged)
    Q_PROPERTY(int gridPosCount READ gridPosCount NOTIFY gridDataChanged)
    Q_PROPERTY(int gridNPrompt READ gridNPrompt NOTIFY gridDataChanged)
    Q_PROPERTY(QString gridContinuation READ gridContinuation NOTIFY gridDataChanged)
    Q_PROPERTY(QString gridLensUsed READ gridLensUsed NOTIFY gridDataChanged)
    Q_PROPERTY(bool gridHasJacobianPack READ gridHasJacobianPack NOTIFY gridDataChanged)
    Q_PROPERTY(double gridElapsedMs READ gridElapsedMs NOTIFY gridDataChanged)
    Q_PROPERTY(double gridGenMs READ gridGenMs NOTIFY gridDataChanged)
    Q_PROPERTY(int selectedGridLayerIdx READ selectedGridLayerIdx NOTIFY gridSelectionChanged)
    Q_PROPERTY(int selectedGridPosIdx READ selectedGridPosIdx NOTIFY gridSelectionChanged)
    Q_PROPERTY(QVariantMap selectedGridCell READ selectedGridCell NOTIFY gridSelectionChanged)
    Q_PROPERTY(QVariantList selectedGridColumn READ selectedGridColumn NOTIFY gridSelectionChanged)
    Q_PROPERTY(int pinnedTokenId READ pinnedTokenId NOTIFY gridPinChanged)
    Q_PROPERTY(QString pinnedTokenText READ pinnedTokenText NOTIFY gridPinChanged)
    Q_PROPERTY(bool hasPinnedToken READ hasPinnedToken NOTIFY gridPinChanged)
    Q_PROPERTY(QVariantMap cellReads READ cellReads NOTIFY cellReadsChanged)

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

    bool showArcs() const { return m_showArcs; }
    void setShowArcs(bool show);

    double arcThresholdPct() const { return m_arcThresholdPct; }
    void setArcThresholdPct(double pct);

    bool causalShareMode() const { return m_causalShareMode; }
    void setCausalShareMode(bool shareMode);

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

    int selectedCausalRow() const { return m_selRow; }
    int selectedCausalCol() const { return m_selCol; }
    int causalDim() const { return m_causalDim; }
    QVariantMap causalBreakdown() const;
    QVariantList rLensTop() const;
    QVariantList sLensTop() const;

    // Grid getters
    bool hasGridData() const { return !m_gridLayers.empty() && !m_gridTokens.isEmpty(); }
    int gridLayerCount() const { return static_cast<int>(m_gridLayers.size()); }
    int gridPosCount() const { return m_gridTokens.size(); }
    int gridNPrompt() const { return m_gridNPrompt; }
    QString gridContinuation() const { return m_gridContinuation; }
    QString gridLensUsed() const { return m_gridLensUsed; }
    bool gridHasJacobianPack() const { return m_gridHasPack; }
    double gridElapsedMs() const { return m_gridElapsedMs; }
    double gridGenMs() const { return m_gridGenMs; }
    int selectedGridLayerIdx() const { return m_gridSelLayer; }
    int selectedGridPosIdx() const { return m_gridSelPos; }
    QVariantMap selectedGridCell() const;
    QVariantList selectedGridColumn() const;
    int pinnedTokenId() const { return m_pinnedTokenId; }
    QString pinnedTokenText() const { return m_pinnedTokenText; }
    bool hasPinnedToken() const { return m_pinnedTokenId >= 0; }
    QVariantMap cellReads() const { return m_cellReadsVariant; }

    Q_INVOKABLE void selectCausalCell(int row, int col);
    Q_INVOKABLE void clearCausalSelection();
    Q_INVOKABLE void setResult(const QVariantMap &result);
    Q_INVOKABLE void setGridResult(const QVariantMap &result);
    Q_INVOKABLE void setRankResult(const QVariantMap &result);
    Q_INVOKABLE void setCellReads(const QVariantMap &result);
    Q_INVOKABLE void clearCellReads();
    Q_INVOKABLE void selectGridCell(int layerIdx, int posIdx, bool scrollIntoView = true);
    Q_INVOKABLE void moveGridSelection(int dLayer, int dPos);
    Q_INVOKABLE void pinGridToken(int tokenId, const QString &text);
    Q_INVOKABLE void clearPinnedToken();
    Q_INVOKABLE void clear();

signals:
    void styleChanged();
    void dataChanged();
    void selectionChanged();
    void causalSelectionChanged();
    void gridDataChanged();
    void gridSelectionChanged();
    void gridPinChanged();
    void cellReadsChanged();
    void gridTokenPinRequested(int tokenId, const QString &text);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct ModeInfo {
        int index = 0;
        double sigma = 0.0;
        double lyapunov = 0.0;
        QVariantList inputVocab;
        QVariantList outputVocab;
    };

    struct TokItem {
        int id = -1;
        QString text;
        double prob = 0.0;
        double logit = 0.0;
    };

    struct GridCell {
        int layer = 0;
        int pos = 0;
        float entropy = 0.0f;
        std::vector<TokItem> topK;
    };

    struct ReadArc {
        int pos = 0;
        QString text;
        bool isSelf = false;
        double share = 0.0;
        QString topCarry;
    };

    void paintGrid(QPainter *p, double W, double H);
    void paintSpectrum(QPainter *p, double W, double H);
    void paintTokenCausal(QPainter *p, double W, double H);
    void paintRSLens(QPainter *p, double W, double H);

    void clampGridScroll(double W, double H);
    void ensureSelectedCellVisible(double W, double H);
    bool hitTestGrid(const QPointF &pt, int &layerIdxOut, int &posIdxOut) const;
    const GridCell *gridCellAt(int layerIdx, int posIdx) const;

    QColor m_accent = QColor(QStringLiteral("#A855F7"));
    QColor m_secondary = QColor(QStringLiteral("#C084FC"));
    QColor m_bgColor = QColor(QStringLiteral("#090512"));
    QString m_displayMode = QStringLiteral("grid");
    bool m_showArcs = true;
    double m_arcThresholdPct = 3.0;
    bool m_causalShareMode = false;

    // Classic JVP Spectrum / Causal / R-S state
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
    int m_selRow = -1;
    int m_selCol = -1;

    bool m_hasRsPack = false;
    double m_vocabSkew = 0.0;
    QString m_depthBand;
    std::vector<TokItem> m_rTop;
    std::vector<TokItem> m_sTop;

    // Full Layer x Token Jacobian Grid state
    std::vector<int> m_gridLayers;
    QStringList m_gridLayerLabels;
    QStringList m_gridDepthBands;
    QStringList m_gridTokens;
    std::vector<int> m_gridTokenIds;
    std::vector<GridCell> m_gridCells;
    int m_gridNPrompt = 0;
    QString m_gridContinuation;
    QString m_gridLensUsed;
    bool m_gridHasPack = false;
    double m_gridElapsedMs = 0.0;
    double m_gridGenMs = 0.0;

    int m_gridSelLayer = -1;
    int m_gridSelPos = -1;
    int m_gridHoverLayer = -1;
    int m_gridHoverPos = -1;
    double m_gridScrollX = 0.0;
    double m_gridScrollY = 0.0;
    double m_gridCellW = 84.0;
    double m_gridCellH = 21.0;
    double m_gridHeaderH = 26.0;
    double m_gridLayerColW = 46.0;
    bool m_gridPendingScrollBottom = false;

    int m_pinnedTokenId = -1;
    QString m_pinnedTokenText;
    int m_rankTokenId = -1;
    std::vector<int> m_pinnedRanks;
    std::vector<float> m_pinnedProbs;

    QVariantMap m_cellReadsVariant;
    int m_readsLayer = -1;
    int m_readsPos = -1;
    std::vector<ReadArc> m_readArcs;
};

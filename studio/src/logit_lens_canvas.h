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

// Interactive Layer x Token Logit Lens probability heatmap + synchronized Entropy & KL-to-Final curves.
class LogitLensCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)
    Q_PROPERTY(bool hasData READ hasData NOTIFY dataChanged)
    Q_PROPERTY(int layerCount READ layerCount NOTIFY dataChanged)
    Q_PROPERTY(int posCount READ posCount NOTIFY dataChanged)
    Q_PROPERTY(double elapsedMs READ elapsedMs NOTIFY dataChanged)
    Q_PROPERTY(int selectedLayerIdx READ selectedLayerIdx WRITE setSelectedLayerIdx NOTIFY selectionChanged)
    Q_PROPERTY(int selectedPosIdx READ selectedPosIdx WRITE setSelectedPosIdx NOTIFY selectionChanged)
    Q_PROPERTY(QVariantMap selectedCell READ selectedCell NOTIFY selectionChanged)

public:
    explicit LogitLensCanvas(QQuickItem *parent = nullptr);

    void paint(QPainter *painter) override;

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor secondaryColor() const { return m_secondary; }
    void setSecondaryColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    bool hasData() const { return !m_layers.empty() && !m_promptTokens.isEmpty(); }
    int layerCount() const { return static_cast<int>(m_layers.size()); }
    int posCount() const { return static_cast<int>(m_promptTokens.size()); }
    double elapsedMs() const { return m_elapsedMs; }

    int selectedLayerIdx() const { return m_selLayer; }
    void setSelectedLayerIdx(int idx);

    int selectedPosIdx() const { return m_selPos; }
    void setSelectedPosIdx(int idx);

    QVariantMap selectedCell() const;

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
    struct TokenProb {
        int id = 0;
        QString text;
        float prob = 0.f;
        float logit = 0.f;
    };

    struct Cell {
        int layer = 0;
        int pos = 0;
        float entropy = 0.f;
        float klToFinal = 0.f;
        std::vector<TokenProb> topK;
    };

    const Cell *cellAt(int layerIdx, int posIdx) const;
    bool hitTestGrid(const QPointF &pt, int &layerIdxOut, int &posIdxOut) const;
    bool hitTestCurves(const QPointF &pt, int &layerIdxOut) const;

    QColor m_accent = QColor(QStringLiteral("#A855F7"));
    QColor m_secondary = QColor(QStringLiteral("#C084FC"));
    QColor m_bgColor = QColor(QStringLiteral("#090512"));

    std::vector<int> m_layers;
    QStringList m_layerLabels;
    QStringList m_promptTokens;
    std::vector<Cell> m_grid;  // [layerIdx * posCount + posIdx]
    double m_elapsedMs = 0.0;

    int m_selLayer = 0;
    int m_selPos = 0;
    int m_hoverLayer = -1;
    int m_hoverPos = -1;

    QRectF m_gridRect;
    QRectF m_curveRect;
};

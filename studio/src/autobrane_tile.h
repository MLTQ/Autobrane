#pragma once

#include <QColor>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>

#include <vector>

class XenobraneStudioItem;

// Compact, live-synchronized 2D Concept Map tile for one model's distinct Autobrane inside
// the Multi-model flight "All Autobranes" grid view. Shares cached BraneAtlas objects with
// XenobraneStudioItem so 4..7 models scrub simultaneously at 30-60 FPS.
class AutobraneTileItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *studio READ studio WRITE setStudio NOTIFY configChanged)
    Q_PROPERTY(QString modelId READ modelId WRITE setModelId NOTIFY configChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY configChanged)
    Q_PROPERTY(QString displayName READ displayName NOTIFY statsChanged)
    Q_PROPERTY(QColor accentColor READ accentColor NOTIFY statsChanged)
    Q_PROPERTY(QString braneTag READ braneTag NOTIFY statsChanged)
    Q_PROPERTY(QString topConcept READ topConcept NOTIFY statsChanged)
    Q_PROPERTY(double peakCosine READ peakCosine NOTIFY statsChanged)
    Q_PROPERTY(double outOfBrane READ outOfBrane NOTIFY statsChanged)
    Q_PROPERTY(QString depthLabel READ depthLabel NOTIFY statsChanged)
    Q_PROPERTY(QString tokenText READ tokenText NOTIFY statsChanged)
    Q_PROPERTY(QString state READ state NOTIFY statsChanged)
    Q_PROPERTY(bool hasDistinctAutobrane READ hasDistinctAutobrane NOTIFY statsChanged)
    Q_PROPERTY(QString hoverTip READ hoverTip NOTIFY hoverChanged)

public:
    explicit AutobraneTileItem(QQuickItem *parent = nullptr);

    QObject *studio() const;
    void setStudio(QObject *obj);

    QString modelId() const { return m_modelId; }
    void setModelId(const QString &id);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    QString displayName() const { return m_displayName; }
    QColor accentColor() const { return m_accentColor; }
    QString braneTag() const { return m_braneTag; }
    QString topConcept() const { return m_topConcept; }
    double peakCosine() const { return m_peakCosine; }
    double outOfBrane() const { return m_outOfBrane; }
    QString depthLabel() const { return m_depthLabel; }
    QString tokenText() const { return m_tokenText; }
    QString state() const { return m_state; }
    bool hasDistinctAutobrane() const { return m_hasDistinctAutobrane; }
    QString hoverTip() const { return m_hoverTip; }

    void paint(QPainter *painter) override;

signals:
    void configChanged();
    void statsChanged();
    void hoverChanged();
    void inspectRequested(const QString &modelId);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

private:
    struct HitBox {
        QRectF rect;
        QString tip;
    };

    void reconnectStudio();
    void refreshFromStudio();

    QPointer<XenobraneStudioItem> m_studio;
    QString m_modelId;
    QColor m_bgColor{QStringLiteral("#DAD9D2")};

    QString m_displayName;
    QColor m_accentColor{"#38BDF8"};
    QString m_braneTag;
    QString m_topConcept;
    double m_peakCosine = 0.0;
    double m_outOfBrane = -1.0;
    QString m_depthLabel;
    QString m_tokenText;
    QString m_state;
    bool m_hasDistinctAutobrane = false;
    QString m_hoverTip;
    std::vector<HitBox> m_hits;
};

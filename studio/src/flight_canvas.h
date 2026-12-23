#pragma once

#include "selfie_comparison.h"
#include <QQuickPaintedItem>
#include <QVariantMap>
#include <span>
#include <vector>

// Both instruments draw from their current flight. Switching projections never
// creates a second clock, changes the camera, or replaces a trace.
class FlightCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *probes READ probes CONSTANT)
    Q_PROPERTY(bool probing READ probing WRITE setProbing NOTIFY presentationChanged)
    Q_PROPERTY(QString displayMode READ displayMode WRITE setDisplayMode NOTIFY presentationChanged)
    Q_PROPERTY(bool detailedMesh READ detailedMesh WRITE setDetailedMesh NOTIFY presentationChanged)
public:
    explicit FlightCanvas(QQuickItem *parent = nullptr);
    SelfieComparison *probes() { return &m_probes; }
    bool probing() const { return m_probing; }
    void setProbing(bool value);
    Q_INVOKABLE void probeAt(qreal x, qreal y);
    QString displayMode() const { return m_mode; }
    bool detailedMesh() const { return m_detailed; }
    void setDisplayMode(const QString &mode);
    void setDetailedMesh(bool detailed);
    Q_INVOKABLE QVariantMap readoutHit(qreal x, qreal y) const;

signals:
    void presentationChanged();

protected:
    virtual void captureProbe(int id, QPointF mapLocation) = 0;
    static int nearestConcept(QPointF location, int count, const std::function<QPointF(int)> &at);
    struct Row {
        int id;
        QString name;
        QPointF location;
        QColor color;
        float cosine;
        std::vector<float> scores;
    };
    struct Column {
        QString label, modelId, detail;
        QColor color;
    };
    struct Frame {
        QColor accent, ground;
        QString modelKey;
        QString context, difference;
        bool diverging = false;
        QColor positive, negative;
        int nx = 0, ny = 0;
        std::span<const float> terrain;
        std::vector<Row> rows;
        std::vector<Column> columns;
        int selected = -1;
        double activeColumn = -1;
        void addColumn(Column column, std::span<const float> z,
                       std::span<const float> basis, int dimensions);
    };
    void drawPeakCallout(QPainter *p, QPointF point, const QString &name, double cosine, QColor accent);
    void paintReadout(QPainter *p, const Frame &frame);

private:
    struct Hit {
        QRectF box;
        int id;
        int depth;
        QString model, tip;
        double score;
    };
    void paintMap(QPainter *p, const Frame &frame, const QRectF &area);
    void paintMatrix(QPainter *p, const Frame &frame, const QRectF &area);
    SelfieComparison m_probes;
    bool m_probing = false;
    QRectF m_plot;
    QString m_mode = QStringLiteral("stack");
    bool m_detailed = false;
    std::vector<Hit> m_hits;
};

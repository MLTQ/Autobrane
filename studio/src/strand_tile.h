#pragma once

#include <QColor>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>
#include <QTimer>

#include <vector>

#include "autobrane_flight.h"

// One labeled 2D brane in the Strands 3xN grid. Reads a single tap (one strand) from the
// shared AutobraneFlightItem so every tile stays scrubbed to the same token as the main view.
class StrandBraneTileItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *surface READ surface WRITE setSurface NOTIFY configChanged)
    Q_PROPERTY(int tapIndex READ tapIndex WRITE setTapIndex NOTIFY configChanged)
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY configChanged)
    Q_PROPERTY(QString title READ title WRITE setTitle NOTIFY configChanged)
    Q_PROPERTY(QString subtitle READ subtitle WRITE setSubtitle NOTIFY configChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY configChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY configChanged)
    Q_PROPERTY(QColor inkColor READ inkColor WRITE setInkColor NOTIFY configChanged)
    Q_PROPERTY(QString hoverTip READ hoverTip NOTIFY hoverChanged)
    Q_PROPERTY(QString topConcept READ topConcept NOTIFY statsChanged)
    Q_PROPERTY(double peakCosine READ peakCosine NOTIFY statsChanged)
    Q_PROPERTY(double outOfBrane READ outOfBrane NOTIFY statsChanged)

public:
    explicit StrandBraneTileItem(QQuickItem *parent = nullptr);

    QObject *surface() const { return m_surface.data(); }
    void setSurface(QObject *obj);
    int tapIndex() const { return m_tapIndex; }
    void setTapIndex(int idx);
    QString modelKey() const { return m_modelKey; }
    void setModelKey(const QString &k);
    QString title() const { return m_title; }
    void setTitle(const QString &t);
    QString subtitle() const { return m_subtitle; }
    void setSubtitle(const QString &t);
    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);
    QColor bgColor() const { return m_bg; }
    void setBgColor(const QColor &c);
    QColor inkColor() const { return m_ink; }
    void setInkColor(const QColor &c);
    QString hoverTip() const { return m_hoverTip; }
    QString topConcept() const { return m_snap.topNames.isEmpty() ? QString() : m_snap.topNames.first(); }
    double peakCosine() const { return m_snap.topSims.empty() ? 0.0 : double(m_snap.topSims.front()); }
    double outOfBrane() const { return double(m_snap.outOfBrane); }

    void paint(QPainter *painter) override;

signals:
    void configChanged();
    void statsChanged();
    void hoverChanged();
    void activated(int tapIndex);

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

    void scheduleRefresh();
    void refreshNow();

    QPointer<AutobraneFlightItem> m_surface;
    int m_tapIndex = 0;
    QString m_modelKey;
    QString m_title;
    QString m_subtitle;
    QColor m_accent{"#38BDF8"};
    QColor m_bg{"#DAD9D2"};
    QColor m_ink{"#141416"};
    QString m_hoverTip;
    bool m_hovered = false;
    std::vector<HitBox> m_hits;
    AutobraneFlightItem::TapTile m_snap;
    QTimer m_refreshTimer;
};

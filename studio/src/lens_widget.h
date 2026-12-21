#pragma once

#include <QColor>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QTimer>

#include "tap_scope.h"

// Modular, resizable, interactive QPainter widget rendering live Lens Lab views:
//   "word_space"        - 3D Embedded Word Space Cloud + live trajectory & D0..D3 probe tokens
//   "flow_volume"       - 3D Depth x Token Probability Flow Terrain / River
//   "logit_race"        - 4-Depth Candidate Logit Race (smooth Bezier probability curves D0->D3)
//   "poincare_disk"     - Hyperbolic Poincare Context Disk with similarity geodesics
//   "depth_matrix"      - Live Probe x 4-Depth Logit Lens heatmap + convergence sparkline
//   "attractor_monitor" - Live dKL, Entropy H(D3), Depth Drift & Velocity monitor
//   "causal_spectrum"   - 64-Bin Residual Energy Spectrum with peak hold & hover inspection
//   "phase_portrait"    - Interactive 3D (C1, C2, C3) Phase Portrait (drag to orbit)
//   "stream_anatomy"    - Multi-Stream Gated Residual RMS & evolution across D0..D3
//   "residual_flow"     - 4-Depth Residual RMS & Depth-Drift scrolling thermal heatmap ribbon
class LensWidgetItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString widgetType READ widgetType WRITE setWidgetType NOTIFY widgetTypeChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY bgColorChanged)

public:
    explicit LensWidgetItem(QQuickItem *parent = nullptr);
    void paint(QPainter *painter) override;

    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);

    QString widgetType() const { return m_widgetType; }
    void setWidgetType(const QString &t);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c) {
        if (m_bgColor == c) return;
        m_bgColor = c;
        update();
        emit bgColorChanged();
    }

signals:
    void sourceChanged();
    void widgetTypeChanged();
    void accentColorChanged();
    void bgColorChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    bool is3DWidget() const;
    void paintWordSpace(QPainter *p, const TapScopeItem *src);
    void paintFlowVolume(QPainter *p, const TapScopeItem *src);
    void paintLogitRace(QPainter *p, const TapScopeItem *src);
    void paintPoincareDisk(QPainter *p, const TapScopeItem *src);
    void paintDepthMatrix(QPainter *p, const TapScopeItem *src);
    void paintAttractorMonitor(QPainter *p, const TapScopeItem *src);
    void paintCausalSpectrum(QPainter *p, const TapScopeItem *src);
    void paintPhasePortrait(QPainter *p, const TapScopeItem *src);
    void paintStreamAnatomy(QPainter *p, const TapScopeItem *src);
    void paintResidualFlow(QPainter *p, const TapScopeItem *src);
    void paintDynamicTemp(QPainter *p, const TapScopeItem *src);
    void paintNeuronLens(QPainter *p, const TapScopeItem *src);
    void paintRSCompare(QPainter *p, const TapScopeItem *src);

    QPointer<TapScopeItem> m_source;
    QString m_widgetType = "logit_race";
    QColor m_accent = QColor("#a855f7");
    QColor m_bgColor = QColor("#0b0910");
    QTimer m_timer;

    int m_hoverBin = -1;
    double m_yaw = 0.62;
    double m_pitch = 0.36;
    double m_zoom = 1.0;
    bool m_dragging = false;
    QPointF m_lastMouse;
};

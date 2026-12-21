#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <array>
#include <cstdint>
#include <vector>

// Interactive 3D Globe / Flat Brane Multi-Model Xenobrane Studio canvas.
// Supports native XBRN v2 binary bundles (.xbrn2), live multi-model query flights,
// Overlay All / Dual-Brane (A - B) / Consensus Delta (A - Xenobrane) modes,
// synchronized Normalized Depth (0..100%) + Token scrubbers, and interactive +beta/-beta pin sculpting.
class XenobraneStudioItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString bundlePath READ bundlePath WRITE setBundlePath NOTIFY bundleChanged)
    Q_PROPERTY(QString bundleId READ bundleId NOTIFY bundleChanged)
    Q_PROPERTY(QString bundleName READ bundleName NOTIFY bundleChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY bundleChanged)
    Q_PROPERTY(bool bundleLoaded READ bundleLoaded NOTIFY bundleChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY bundleChanged)

    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(QString compareMode READ compareMode WRITE setCompareMode NOTIFY viewChanged)  // "overlay" | "diff" | "consensus_delta"
    Q_PROPERTY(QString modelA READ modelA WRITE setModelA NOTIFY viewChanged)
    Q_PROPERTY(QString modelB READ modelB WRITE setModelB NOTIFY viewChanged)
    Q_PROPERTY(double depthFrac READ depthFrac WRITE setDepthFrac NOTIFY flightChanged)
    Q_PROPERTY(double tokenFrac READ tokenFrac WRITE setTokenFrac NOTIFY flightChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool showDomainLabels READ showDomainLabels WRITE setShowDomainLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showRibbons READ showRibbons WRITE setShowRibbons NOTIFY viewChanged)

    Q_PROPERTY(QStringList visibleModels READ visibleModels WRITE setVisibleModels NOTIFY flightChanged)
    Q_PROPERTY(QVariantList traceSummaries READ traceSummaries NOTIFY flightChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)
    Q_PROPERTY(QVariantList pins READ pins NOTIFY pinsChanged)

public:
    explicit XenobraneStudioItem(QQuickItem *parent = nullptr);

    void paint(QPainter *painter) override;

    QString bundlePath() const { return m_bundlePath; }
    void setBundlePath(const QString &path);

    QString bundleId() const { return m_bundleId; }
    QString bundleName() const { return m_bundleName; }
    int conceptCount() const { return static_cast<int>(m_concepts.size()); }
    bool bundleLoaded() const { return m_bundleLoaded; }
    QString statusText() const { return m_statusText; }

    bool wrapGlobe() const { return m_wrapTarget > 0.5; }
    void setWrapGlobe(bool v);

    QString compareMode() const { return m_compareMode; }
    void setCompareMode(const QString &mode);

    QString modelA() const { return m_modelA; }
    void setModelA(const QString &id);

    QString modelB() const { return m_modelB; }
    void setModelB(const QString &id);

    double depthFrac() const { return m_depthFrac; }
    void setDepthFrac(double f);

    double tokenFrac() const { return m_tokenFrac; }
    void setTokenFrac(double f);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showDomainLabels() const { return m_showDomainLabels; }
    void setShowDomainLabels(bool v);

    bool showRibbons() const { return m_showRibbons; }
    void setShowRibbons(bool v);

    QStringList visibleModels() const { return m_visibleModels; }
    void setVisibleModels(const QStringList &models);

    QVariantList traceSummaries() const { return m_traceSummaries; }
    QString hoverText() const { return m_hoverText; }

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &q);
    QVariantList searchResults() const { return m_searchResults; }
    QVariantList pins() const;

    Q_INVOKABLE bool loadBundleFile(const QString &path);
    Q_INVOKABLE void ingestFlightResult(const QVariantMap &result);
    Q_INVOKABLE void loadPreviewFlight(const QString &prompt, const QStringList &modelIds);
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void toggleModelVisibility(const QString &modelId);

    // Sculpting in shared Xenobrane space
    Q_INVOKABLE void addPinForConcept(int conceptId, double deltaBeta = 1.0);
    Q_INVOKABLE void setPinBeta(const QString &pinId, double deltaBeta);
    Q_INVOKABLE void removePin(const QString &pinId);
    Q_INVOKABLE void clearPins();
    Q_INVOKABLE QVariantList exportPinsPayload() const;

signals:
    void bundleChanged();
    void viewChanged();
    void flightChanged();
    void hoverChanged();
    void searchChanged();
    void pinsChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    static constexpr int kGridLon = 52;
    static constexpr int kGridLat = 26;
    static constexpr int kGridSize = kGridLon * kGridLat;

    struct Domain {
        QString name;
        QColor color;
        float lon = 0.f;
        float lat = 0.f;
    };

    struct Concept {
        int id = 0;
        QString name;
        QString fullName;
        int domainId = 0;
        float lon = 0.f;
        float lat = 0.f;
        float canopyH = 0.25f;
    };

    struct ModelTrace {
        QString modelId;
        QString displayName;
        QColor color;
        int numTokens = 0;
        int numTaps = 0;
        int kDim = 64;
        QStringList tapLabels;
        QStringList tokenTexts;
        std::vector<float> zProj;               // [numTokens * numTaps * kDim]
        std::vector<float> activeGrid;          // [kGridSize] evaluated at (depthFrac, tokenFrac)
        std::vector<QPointF> ribbonLonLat;      // [numTokens] peak lon/lat trajectory
        float peakResonance = 0.f;
        QString activeDepthLabel;
        QString activeTokenText;
        QString topConceptName;
    };

    struct SharedPin {
        QString id;
        int conceptId = -1;
        QString label;
        float lon = 0.f;
        float lat = 0.f;
        double deltaBeta = 1.0;
        QPointF handleScr;
        bool visible = false;
    };

    void buildDefaultAtlas();
    void rebuildCanopyField();
    void evalZToGrid(const float *z, int kDim, std::vector<float> &outGrid,
                     QString *topConceptOut = nullptr, float *peakOut = nullptr) const;
    void recomputeActiveFields();
    void refreshSearchResults();
    void mapPos3D(float lonN, float latN, float h, float wAmt,
                  float &wx, float &wy, float &wz) const;
    bool project3D(float wx, float wy, float wz, double W, double H, float wAmt,
                   QPointF &scr, float &depthOut) const;
    int pickNearestConcept(const QPointF &pos, double W, double H, float wAmt) const;
    int hitTestPin(const QPointF &pos) const;
    static QColor colorForModelId(const QString &modelId);
    static QString displayNameForModelId(const QString &modelId);

    QString m_bundlePath;
    QString m_bundleId = QStringLiteral("preview_atlas");
    QString m_bundleName = QStringLiteral("Canonical Concept Atlas (Preview)");
    bool m_bundleLoaded = false;
    QString m_statusText =
        QStringLiteral("Interactive Xenobrane Preview · Build or select an .xbrn2 bundle to align live models");

    int m_kDim = 64;
    std::vector<Domain> m_domains;
    std::vector<Concept> m_concepts;
    std::vector<float> m_uXeno;       // [C * kDim]
    std::vector<float> m_canopyGrid;  // [kGridSize]

    std::vector<ModelTrace> m_traces;
    QStringList m_visibleModels;
    QVariantList m_traceSummaries;

    std::vector<SharedPin> m_pins;
    int m_nextPinId = 1;

    QString m_compareMode = QStringLiteral("overlay");
    QString m_modelA = QStringLiteral("qwen4");
    QString m_modelB = QStringLiteral("deepseek");
    double m_depthFrac = 0.55;
    double m_tokenFrac = 1.0;

    double m_wrapTarget = 1.0;  // Start in iconic 3D globe mode; smooth morph to flat sheet
    double m_wrapAmt = 1.0;
    bool m_autoSpin = true;
    bool m_showWire = true;
    bool m_showDomainLabels = true;
    bool m_showRibbons = true;

    double m_yaw = -0.35;
    double m_pitch = 0.34;
    double m_zoom = 1.0;
    bool m_dragging = false;
    int m_draggingPinIdx = -1;
    double m_dragPinStartBeta = 0.0;
    QPointF m_pressPos;
    QPointF m_lastMouse;
    bool m_moved = false;

    int m_hoverConceptId = -1;
    QString m_hoverText;
    QString m_searchQuery;
    QVariantList m_searchResults;

    QTimer m_timer;
};

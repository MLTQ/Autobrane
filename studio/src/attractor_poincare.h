#pragma once

#include "concept_brane.h"

#include <QColor>
#include <QImage>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QString>
#include <QTimer>
#include <QVariantList>

#include <array>
#include <complex>
#include <vector>

// Real cortical & empirical flow snapshot extracted from AutobraneFlightItem
// for the coupled Attractor Phase Portrait + Flux-Weighted Poincare Disk view.
struct AttractorFlowData {
    bool valid = false;
    int kDim = 0;
    int tapIdx = 0;
    int numTaps = 0;
    int patchModelLayer = -1;
    int captureModelLayer = -1;
    QString tapLabel;
    QString nextTapLabel;
    QString liveContextText;

    // Exact cross-layer cortical transition operator T_{d -> d+1} in K-dim space:
    //   z_next = unit( z @ layerFlowM + layerFlowB )
    bool hasLayerFlow = false;
    std::vector<float> layerFlowM;  // [K * K] row-major
    std::vector<float> layerFlowB;  // [K]

    // Empirical live token-to-token transitions (z_t -> z_{t+1}) from active flight
    struct LiveTransition {
        std::vector<float> zFrom;  // [K]
        std::vector<float> zTo;    // [K]
        float oob = 0.f;           // Out-of-brane energy ||xi_perp|| / ||h||
        QString tokFrom;
        QString tokTo;
        int stepIdx = 0;
    };
    std::vector<LiveTransition> transitions;
    int activeStepIdx = -1;
    std::vector<float> activeZ;  // [K] active token state at tapIdx
    float activeOob = 0.f;
    QString activeTokText;
    int activePeakConceptId = -1;
};

// Coupled Side-by-Side Visualizer:
//   LEFT  — 3D Swimming Attractor Flow Space (continuous geodesic parallel-transported 3D tangent
//           frame (e1, e2, e3), perspective depth parallax, 3D RK4 contiguous flow ribbons with
//           swimming flow pulses, Hidden-xi / FTLE stability field, and drag-to-orbit camera)
//   RIGHT — Flux-Weighted Poincare Hyperbolic Disk (centered on current focal concept via exact
//           Mobius isometry synchronized frame-by-frame with the 3D swimming camera; geodesic edge
//           weights & directions driven directly by integrated attractor flux)
class AttractorPoincareItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiChanged)
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY apiChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded WRITE setModelLoaded NOTIFY apiChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)

    // Real GPU Nonlinear Transformer Flow Probe State
    Q_PROPERTY(bool gpuFlowBusy READ gpuFlowBusy NOTIFY gpuFlowChanged)
    Q_PROPERTY(bool hasRealGpuFlow READ hasRealGpuFlow NOTIFY gpuFlowChanged)
    Q_PROPERTY(QString gpuFlowSummary READ gpuFlowSummary NOTIFY gpuFlowChanged)
    Q_PROPERTY(double minDivergence READ minDivergence NOTIFY dataChanged)
    Q_PROPERTY(double maxDivergence READ maxDivergence NOTIFY dataChanged)
    Q_PROPERTY(double maxFtleRidge READ maxFtleRidge NOTIFY dataChanged)

    // Field & Display Controls
    Q_PROPERTY(QString fieldMode READ fieldMode WRITE setFieldMode NOTIFY viewChanged)  // "xi" | "ftle" | "flux"
    Q_PROPERTY(bool view3D READ view3D WRITE setView3D NOTIFY viewChanged)
    Q_PROPERTY(bool autoSwim READ autoSwim WRITE setAutoSwim NOTIFY viewChanged)
    Q_PROPERTY(bool useLiveContext READ useLiveContext WRITE setUseLiveContext NOTIFY viewChanged)
    Q_PROPERTY(bool followLive READ followLive WRITE setFollowLive NOTIFY viewChanged)
    Q_PROPERTY(bool showArrows READ showArrows WRITE setShowArrows NOTIFY viewChanged)
    Q_PROPERTY(bool showStreamlines READ showStreamlines WRITE setShowStreamlines NOTIFY viewChanged)
    Q_PROPERTY(bool showLabels READ showLabels WRITE setShowLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showDiskGeodesics READ showDiskGeodesics WRITE setShowDiskGeodesics NOTIFY viewChanged)
    Q_PROPERTY(double splitRatio READ splitRatio WRITE setSplitRatio NOTIFY viewChanged)
    Q_PROPERTY(double fieldZoom READ fieldZoom WRITE setFieldZoom NOTIFY viewChanged)

    // Focal State & Diagnostics
    Q_PROPERTY(bool built READ built NOTIFY dataChanged)
    Q_PROPERTY(int focalConceptId READ focalConceptId NOTIFY focalChanged)
    Q_PROPERTY(QString focalConceptName READ focalConceptName NOTIFY focalChanged)
    Q_PROPERTY(QString focalConceptDomain READ focalConceptDomain NOTIFY focalChanged)
    Q_PROPERTY(QColor focalConceptColor READ focalConceptColor NOTIFY focalChanged)
    Q_PROPERTY(bool canGoBack READ canGoBack NOTIFY focalChanged)

    Q_PROPERTY(bool hasLiveContext READ hasLiveContext NOTIFY dataChanged)
    Q_PROPERTY(int liveTransitionCount READ liveTransitionCount NOTIFY dataChanged)
    Q_PROPERTY(QString activeLayerFlowLabel READ activeLayerFlowLabel NOTIFY dataChanged)
    Q_PROPERTY(double totalOutgoingFlux READ totalOutgoingFlux NOTIFY dataChanged)
    Q_PROPERTY(double totalIncomingFlux READ totalIncomingFlux NOTIFY dataChanged)
    Q_PROPERTY(double centerConvergence READ centerConvergence NOTIFY dataChanged)
    Q_PROPERTY(double peakHiddenXi READ peakHiddenXi NOTIFY dataChanged)

    Q_PROPERTY(QVariantList outgoingLinks READ outgoingLinks NOTIFY dataChanged)
    Q_PROPERTY(QVariantList incomingLinks READ incomingLinks NOTIFY dataChanged)
    Q_PROPERTY(QVariantList attractorWells READ attractorWells NOTIFY dataChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY dataChanged)

    // Concept Search
    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)

public:
    explicit AttractorPoincareItem(QQuickItem *parent = nullptr);
    ~AttractorPoincareItem() override;

    void paint(QPainter *painter) override;

    QObject *source() const { return m_source.data(); }
    void setSource(QObject *src);

    QString apiBaseUrl() const { return m_apiBaseUrl; }
    void setApiBaseUrl(const QString &url);

    QString modelKey() const { return m_modelKey; }
    void setModelKey(const QString &key);

    bool modelLoaded() const { return m_modelLoaded; }
    void setModelLoaded(bool loaded);

    bool gpuFlowBusy() const { return m_flowReply != nullptr; }
    bool hasRealGpuFlow() const { return m_gpuField.valid; }
    QString gpuFlowSummary() const { return m_gpuFlowSummary; }
    double minDivergence() const { return m_minDiv; }
    double maxDivergence() const { return m_maxDiv; }
    double maxFtleRidge() const { return m_maxFtleRidge; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor bgColor() const { return m_bg; }
    void setBgColor(const QColor &c);

    QString fieldMode() const { return m_fieldMode; }
    void setFieldMode(const QString &mode);

    bool view3D() const { return m_view3D; }
    void setView3D(bool v);

    bool autoSwim() const { return m_autoSwim; }
    void setAutoSwim(bool v);

    bool useLiveContext() const { return m_useLiveContext; }
    void setUseLiveContext(bool v);

    bool followLive() const { return m_followLive; }
    void setFollowLive(bool v);

    bool showArrows() const { return m_showArrows; }
    void setShowArrows(bool v);

    bool showStreamlines() const { return m_showStreamlines; }
    void setShowStreamlines(bool v);

    bool showLabels() const { return m_showLabels; }
    void setShowLabels(bool v);

    bool showDiskGeodesics() const { return m_showDiskGeodesics; }
    void setShowDiskGeodesics(bool v);

    double splitRatio() const { return m_splitRatio; }
    void setSplitRatio(double r);

    double fieldZoom() const { return m_fieldZoom; }
    void setFieldZoom(double z);

    bool built() const { return m_built; }
    int focalConceptId() const { return m_focalId; }
    QString focalConceptName() const { return m_focalName; }
    QString focalConceptDomain() const { return m_focalDomain; }
    QColor focalConceptColor() const { return m_focalColor; }
    bool canGoBack() const { return !m_history.empty(); }

    bool hasLiveContext() const { return !m_flow.transitions.empty(); }
    int liveTransitionCount() const { return static_cast<int>(m_flow.transitions.size()); }
    QString activeLayerFlowLabel() const { return m_layerFlowLabel; }
    double totalOutgoingFlux() const { return m_totalOutFlux; }
    double totalIncomingFlux() const { return m_totalInFlux; }
    double centerConvergence() const { return m_centerConv; }
    double peakHiddenXi() const { return m_peakHiddenXi; }

    QVariantList outgoingLinks() const { return m_outgoingLinks; }
    QVariantList incomingLinks() const { return m_incomingLinks; }
    QVariantList attractorWells() const { return m_attractorWells; }
    QString hoverText() const { return m_hoverText; }
    QString statusText() const { return m_statusText; }

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &q);
    QVariantList searchResults() const { return m_searchResults; }

    Q_INVOKABLE void refreshFromSource();
    Q_INVOKABLE void syncLiveFromSource();
    Q_INVOKABLE void focusConcept(int conceptId, bool animate = true);
    Q_INVOKABLE void goBack();
    Q_INVOKABLE void focusLiveThought();
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void runRealGpuFlowProbe();
    Q_INVOKABLE void clearSearch();

signals:
    void sourceChanged();
    void apiChanged();
    void gpuFlowChanged();
    void styleChanged();
    void viewChanged();
    void dataChanged();
    void focalChanged();
    void hoverChanged();
    void searchChanged();
    void openInConceptBraneRequested(int conceptId);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;

private:
    static constexpr int kGrid = 24;
    static constexpr float kPlaneMax = 1.15f;

    struct LocalNode {
        int conceptId = -1;
        QString name;
        QString fullName;
        QString domain;
        QColor color;
        float cosSim = 0.f;
        // 3D tangent-space coordinates relative to current camera frame (e1, e2, e3)
        float px = 0.f;
        float py = 0.f;
        float pz = 0.f;
        std::complex<double> diskW{0.0, 0.0};  // Live Poincare disk coordinate |w| < 1
        // Per-concept intrinsic layer drift projected into (e1, e2, e3) for rich multi-basin topology
        float driftX = 0.f;
        float driftY = 0.f;
        float driftZ = 0.f;
        // Primary hub (A / current focal) flux
        float outFlux = 0.f;
        float inFlux = 0.f;
        float totalFlux = 0.f;
        // Target hub (B / arriving focal) flux during smooth dual-hub swim crossfade
        float targetOutFlux = 0.f;
        float targetInFlux = 0.f;
        float targetTotalFlux = 0.f;
        // Smooth presence weight [0..1] (fades departing A-only nodes 1->0 and arriving B-only nodes 0->1)
        float presence = 1.f;
        float startPresence = 1.f;
        float endPresence = 1.f;
        float stability = 0.f;
        bool isCenter = false;
        bool isTargetCenter = false;
        bool isWell = false;
        bool isTargetWell = false;
        bool isMacroLandmark = false;
    };

    struct CrossGeodesic {
        int a = 0;
        int b = 0;
        float weight = 0.f;
        float sim = 0.f;
    };

    struct Streamline {
        bool forward = true;
        bool ambient = false;  // global landscape river vs focal-hub streamline
        int targetNodeIdx = -1;
        bool landedXi = false;
        float phaseOffset = 0.f;  // staggered pulse phase along ribbon
        std::vector<std::array<float, 3>> pts3;  // 3D tangent coords (x, y, z)
    };

    struct HiddenXiWell {
        float px = 0.f;
        float py = 0.f;
        float pz = 0.f;
        std::complex<double> diskW{0.0, 0.0};
        float xiScore = 0.f;
        float stability = 0.f;
        float vocabGap = 0.f;
        float flux = 0.f;
        QString label;
    };

    // Fast pre-projected 3D linear flow cache for sub-millisecond evaluation per frame:
    //   z_next(x, y, z) = unit( a0 + s*(x*a1 + y*a2 + z*a3) )
    //   projected onto (e1, e2, e3) via precomputed 4x3 dot table!
    struct FastFlow3D {
        bool valid = false;
        // Projected layer-flow basis: projA[basis][axis] where basis in {0:uCam, 1:e1, 2:e2, 3:e3}, axis in {0:e1,1:e2,2:e3,3:uCam}
        float projA[4][4]{};
        float gamma2D = 1.f;  // Exact RMS scale ratio of linear projection to undo isotropic contraction
        // Pre-projected live context transitions in 3D frame for O(T) tiny vector eval
        struct CtxSample3D {
            float fx = 0.f, fy = 0.f, fz = 0.f;
            float dx = 0.f, dy = 0.f, dz = 0.f;
            float cosU = 0.f;
        };
        std::vector<CtxSample3D> ctx3;
    };

    void stepSwimAnimation();
    void pickNextAutoSwimTarget();
    void ensureAnimTimerState();
    void parallelTransportFrame(const std::vector<float> &uOld, const std::vector<float> &uNew);
    void buildFastFlow3D();
    void evalVelocity3D(float px, float py, float pz,
                        float &outVx, float &outVy, float &outVz,
                        float &outMaxVocabCos) const;
    void recomputeCoupledField(bool preserveFrame = false, int blendTargetId = -1);
    void computeHubFluxesForCenter(int centerConceptId, bool writeToTargetFields);
    void updateFrameGeometryOnly();
    void rebuildHeatmapImage();
    void updateHoverAt(const QPointF &pos);
    void computePaneRects(QRectF &leftRect, QRectF &rightRect, QRectF &divRect) const;
    QPointF project3DToScreen(float px, float py, float pz, const QRectF &leftRect,
                              double *outScale = nullptr, double *outDepth = nullptr) const;
    QPointF diskToScreen(const std::complex<double> &w, const QRectF &rightRect, double &outRadius) const;
    std::complex<double> projectToDiskLive(float px, float py, float cosSim) const;
    void paintPhasePortrait(QPainter *p, const QRectF &rect);
    void paintPoincareDisk(QPainter *p, const QRectF &rect);
    void drawHyperbolicGeodesic(QPainter *p, const std::complex<double> &w1, const std::complex<double> &w2,
                                const QPointF &center, double R, const QColor &col, double width,
                                int dirSign = 0, double arrowPhase = 0.55) const;

    // Real GPU-Measured Nonlinear Transformer Flow Field (/v1/autobrane/flow_field):
    //   Zero synthetic wells — exact scale-matched pullback flow + full-H Cauchy-Green FTLE
    //   + real output concept destinations across the G x G grid!
    struct RealGpuField {
        bool valid = false;
        int G = 0;
        int focalId = -1;
        int patchLayer = -1;
        int captureLayer = -1;
        float span = 1.6f;
        float effMax = 1.15f;
        double latencyMs = 0.0;
        bool usedContext = false;
        std::vector<float> vx;       // [G * G] scale-matched real nonlinear pullback velocity
        std::vector<float> vy;
        std::vector<float> vz;
        std::vector<float> ftleFull; // [G * G] exact full-H-dimensional Cauchy-Green FTLE!
        std::vector<float> maxCos;   // [G * G] exact max_c dot(z_out, u_c) for Hidden-xi!
        std::vector<int> destConceptId;  // [G * G] real destination concept at L_dst
    };

    void scheduleAutoGpuProbe();
    void abortGpuProbe();
    void applyRealGpuFieldToGrid();

    QPointer<QObject> m_source;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_modelKey;
    bool m_modelLoaded = false;
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_flowReply;
    QTimer m_gpuProbeDebounce;
    RealGpuField m_gpuField;
    QString m_gpuFlowSummary;
    double m_minDiv = 0.0;
    double m_maxDiv = 0.0;
    double m_maxFtleRidge = 0.0;
    QColor m_accent{"#38BDF8"};
    QColor m_bg{"#0B0D14"};

    QString m_fieldMode = QStringLiteral("xi");
    bool m_view3D = true;
    bool m_autoSwim = false;
    bool m_useLiveContext = true;
    bool m_followLive = true;
    bool m_showArrows = true;
    bool m_showStreamlines = true;
    bool m_showLabels = true;
    bool m_showDiskGeodesics = true;
    double m_splitRatio = 0.52;
    double m_fieldZoom = 1.85;  // >1.0 zooms OUT to show wider macro-attractor archipelago (0.60 .. 4.0)

    ConceptSpaceSnapshot m_snap;
    AttractorFlowData m_flow;
    bool m_built = false;

    int m_focalId = -1;
    QString m_focalName;
    QString m_focalDomain;
    QColor m_focalColor{"#38BDF8"};
    std::vector<int> m_history;
    std::vector<int> m_recentSwimIds;  // prevents immediate ping-pong loops during Auto-Swim

    // Continuous 3D orthonormal frame (uCam, e1, e2, e3) transported along S^{K-1} geodesics!
    std::vector<float> m_u0;  // current camera point uCam on S^{K-1} [K]
    std::vector<float> m_e1;  // X (right/left) [K]
    std::vector<float> m_e2;  // Y (up/down) [K]
    std::vector<float> m_e3;  // Z (depth / forward swim axis) [K]
    bool m_hasFrame = false;
    float m_planeScale = 0.65f;
    QString m_axis1Label;
    QString m_axis2Label;
    FastFlow3D m_fast3D;

    // 3D perspective camera orbit & dynamic swim banking
    double m_camYaw = -0.24;     // subtle 3D angle so depth & ribbons immediately pop
    double m_camPitch = 0.22;
    double m_swimBankYaw = 0.0;
    double m_swimBankPitch = 0.0;
    double m_swimZoom = 0.0;     // subtle forward surge pulse during swimming
    double m_flowPhase = 0.0;    // continuous ribbon pulse phase [0..1)
    bool m_draggingOrbit = false;
    QPointF m_dragStartPos;
    double m_dragStartYaw = 0.0;
    double m_dragStartPitch = 0.0;

    // Coupled neighborhood nodes, cross-geodesics, 3D streamlines, and Hidden-xi wells
    std::vector<LocalNode> m_nodes;
    std::vector<CrossGeodesic> m_crossEdges;
    std::vector<Streamline> m_streamlines;
    std::vector<HiddenXiWell> m_xiWells;
    std::vector<std::array<float, 3>> m_liveComet3D;
    std::vector<std::complex<double>> m_liveCometDisk;

    // 24x24 2D slice heatmap & 3D vector field (z = 0 midplane)
    std::array<float, kGrid * kGrid> m_vx{};
    std::array<float, kGrid * kGrid> m_vy{};
    std::array<float, kGrid * kGrid> m_vz{};
    std::array<float, kGrid * kGrid> m_conv{};
    std::array<float, kGrid * kGrid> m_ftle{};
    std::array<float, kGrid * kGrid> m_xiField{};
    std::array<float, kGrid * kGrid> m_speed{};
    QImage m_heatmapImg;

    // Smooth EMA normalizers so heatmap brightness & vector lengths NEVER flash/jump across arrivals
    float m_emaMaxConv = 0.f;
    float m_emaMaxFtle = 0.f;
    float m_emaMaxXi = 0.f;
    float m_emaMaxSpd = 0.f;
    double m_diskDistScale = 1.0;  // Calibrated once per pack so hyperbolic radii never jump on arrival

    // Metrics & UI lists
    QString m_layerFlowLabel;
    double m_totalOutFlux = 0.0;
    double m_totalInFlux = 0.0;
    double m_centerConv = 0.0;
    double m_peakHiddenXi = 0.0;
    QVariantList m_outgoingLinks;
    QVariantList m_incomingLinks;
    QVariantList m_attractorWells;
    QString m_hoverText;
    QString m_statusText;

    // Interactive state & Continuous Geodesic 3D Swim + Mobius Animation
    int m_hoverNodeIdx = -1;
    int m_hoverXiIdx = -1;
    bool m_hoverInDisk = false;
    bool m_draggingDivider = false;
    QTimer m_animTimer;
    bool m_swimAnimating = false;
    bool m_swimFromBack = false;
    double m_swimT = 0.0;
    double m_autoSwimPause = 0.0;
    std::vector<float> m_uStart;
    std::vector<float> m_uTarget;
    std::complex<double> m_mobiusTargetW{0.0, 0.0};
    int m_pendingFocalId = -1;

    // Search
    QString m_searchQuery;
    QVariantList m_searchResults;
};

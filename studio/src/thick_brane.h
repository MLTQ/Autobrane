#pragma once

#include <QColor>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <array>
#include <cstdint>
#include <vector>

// Representative crust landmark (or Sheaf-torn Potemkin anchor) on y = 0.
struct ThickConceptPeak {
    int conceptId = -1;
    QString name;
    QString domain;
    QColor color;
    float lon = 0.f;           // [-1, 1]
    float lat = 0.f;           // [-1, 1]
    float canopyH = 0.f;
    float matingHonesty = -1.f;
    float sheafGhostLon = 0.f;
    float sheafGhostLat = 0.f;
    bool hasSheafGhost = false;
};

// Per-token native orthogonal residual packet for Thick Brane bipolar decomposition.
struct ThickStepRaw {
    int stepIdx = 0;
    int pos = 0;
    QString tokText;
    bool inThinking = false;
    bool isPrefill = false;
    float crustLon = 0.f;         // [-1, 1]
    float crustLat = 0.f;         // [-1, 1]
    float outOfBraneAmp = -1.f;   // ||h_perp|| / ||x|| in [0, 1]
    float crustVarShare = 0.f;    // ||x_par||^2 / ||x||^2 in [0, 1]
    float totalCenteredSq = 0.f;  // ||x||^2
    int topConceptId = -1;
    QString topConceptName;
    float topConceptCos = 0.f;
    bool hasRawH = false;
    std::vector<float> hPerp;       // [H] exact orthogonal residual h_perp at activeTap
    std::vector<float> hPerpFinal;  // [H] exact orthogonal residual at final tap T-1 (if activeTap < T-1)
};

// Complete Thick Brane snapshot exported by AutobraneFlightItem (or XenobraneStudioItem).
struct ThickBraneSnapshot {
    static constexpr int kGridX = 120;
    static constexpr int kGridZ = 60;

    bool valid = false;
    bool isPreview = false;
    bool isXenobrane = false;
    QString modelKey;
    QString sourceTitle;
    int hiddenDim = 0;
    int kDim = 0;
    int numTaps = 0;
    int activeTapIdx = 0;
    int activeTokenIdx = 0;
    QStringList tapLabels;
    bool hasMatingHonesty = false;
    bool hasSheafGhosts = false;
    std::vector<ThickConceptPeak> crustPeaks;
    std::vector<float> crustGrid;  // [kGridX * kGridZ] sampled 256D crust relief in [0, 1]
    std::vector<ThickStepRaw> steps;
};

// Living Concept Library atom loaded with native R^H unit direction for real-time h_perp projection.
struct ThickLibraryAtom {
    QString atomId;
    QString status;       // "xeno" | "verified" | "candidate" | "machinery"
    QString label;
    int peakLayer = 0;
    int firingCount = 0;
    float firingFreq = 0.f;
    float heldoutAuroc = -1.f;
    float shuffledAuroc = -1.f;
    bool causalVerified = false;
    float causalRatio = 0.f;
    float outOfBraneRatio = -1.f;
    QString nearestConcept;
    float fallbackLon = 0.f;
    float fallbackLat = 0.f;
    bool hasFallbackLoc = false;
    std::vector<float> direction;  // [H] unit vector
};

struct ThickPrivilegedDim {
    int dim = 0;
    float energyShare = 0.f;
    float medianRatio = 0.f;
};

// Exact 7-way Pythagorean bipolar energy decomposition of a token's centered residual x in R^H:
//   crustShare + (xenoShare + opLiftShare + denseBulkShare)
//              + (dampedShare + machineryShare + sinkShare) == 1.0
struct ThickEnergySplit {
    float xenoShare = 0.f;        // +y: causal / xeno / low-freq verified Living Library atoms
    float opLiftShare = 0.f;      // +y: depth-persistent operational / lookahead residual
    float denseBulkShare = 0.f;   // +y: uncharted token-specific distributed bulk
    float crustShare = 0.f;       //  0: 256D W_PK verbal crust variance (1 - OOB^2)
    float dampedShare = 0.f;      // -y: high-freq syntactic atoms + depth-inhibited/vetoed residual
    float machineryShare = 0.f;   // -y: machinery atoms + live common-mode background bus
    float sinkShare = 0.f;        // -y: privileged outlier sink dims (d_priv)

    float outOfBraneAmp = 0.f;    // sqrt(max(0, 1 - crustShare))
    float altitudeY = 0.f;        // Signed vertical centroid in [-0.84, +0.84]
    float eRankPerp = 0.f;        // Effective rank of uncharted dense bulk over flight window
    bool exactNativeH = false;

    float aboveSum() const { return xenoShare + opLiftShare + denseBulkShare; }
    float belowSum() const { return dampedShare + machineryShare + sinkShare; }
};

// Native C++20 60 FPS Thick Brane Observatory:
// Visualizes signed state-space occupancy ABOVE (+y: Xeno ξ atoms, Operational/Lookahead lift,
// Uncharted Dense Bulk) and BELOW (-y: Syntax/Damped substrate, Always-on Machinery, Privileged
// Sinks) the 256D W_PK verbal crust (y = 0), with Flat Slab <-> Cutaway 3D Planet morphing,
// cross-section slicing, and real-time Living Library R^H decomposition.
class ThickBraneItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiChanged)
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY apiChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded WRITE setModelLoaded NOTIFY apiChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)

    // Presentation & Layer Controls
    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(QString bulkLayout READ bulkLayout WRITE setBulkLayout NOTIFY viewChanged)  // "crust" | "bulk_pca"
    Q_PROPERTY(bool showUpper READ showUpper WRITE setShowUpper NOTIFY viewChanged)
    Q_PROPERTY(bool showCrust READ showCrust WRITE setShowCrust NOTIFY viewChanged)
    Q_PROPERTY(bool showLower READ showLower WRITE setShowLower NOTIFY viewChanged)
    Q_PROPERTY(bool showSlicePlane READ showSlicePlane WRITE setShowSlicePlane NOTIFY viewChanged)
    Q_PROPERTY(double slicePos READ slicePos WRITE setSlicePos NOTIFY viewChanged)  // [-0.85, 0.85]
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY viewChanged)

    // Active Token / Depth Synchronization
    Q_PROPERTY(int activeTokenIdx READ activeTokenIdx WRITE setActiveTokenIdx NOTIFY telemetryChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY telemetryChanged)
    Q_PROPERTY(int depthIndex READ depthIndex WRITE setDepthIndex NOTIFY telemetryChanged)
    Q_PROPERTY(int depthCount READ depthCount NOTIFY telemetryChanged)
    Q_PROPERTY(QString activeDepthLabel READ activeDepthLabel NOTIFY telemetryChanged)
    Q_PROPERTY(QString activeTokenLabel READ activeTokenLabel NOTIFY telemetryChanged)
    Q_PROPERTY(QVariantList tokenList READ tokenList NOTIFY telemetryChanged)

    // Exact Bipolar OOB Energy Telemetry (0..100%)
    Q_PROPERTY(bool valid READ valid NOTIFY telemetryChanged)
    Q_PROPERTY(bool isPreview READ isPreview NOTIFY telemetryChanged)
    Q_PROPERTY(bool exactNativeH READ exactNativeH NOTIFY telemetryChanged)
    Q_PROPERTY(double legacyOobPct READ legacyOobPct NOTIFY telemetryChanged)
    Q_PROPERTY(double oobVarPct READ oobVarPct NOTIFY telemetryChanged)
    Q_PROPERTY(double abovePct READ abovePct NOTIFY telemetryChanged)
    Q_PROPERTY(double crustPct READ crustPct NOTIFY telemetryChanged)
    Q_PROPERTY(double belowPct READ belowPct NOTIFY telemetryChanged)
    Q_PROPERTY(double xenoPct READ xenoPct NOTIFY telemetryChanged)
    Q_PROPERTY(double opLiftPct READ opLiftPct NOTIFY telemetryChanged)
    Q_PROPERTY(double denseBulkPct READ denseBulkPct NOTIFY telemetryChanged)
    Q_PROPERTY(double dampedPct READ dampedPct NOTIFY telemetryChanged)
    Q_PROPERTY(double machineryPct READ machineryPct NOTIFY telemetryChanged)
    Q_PROPERTY(double sinkPct READ sinkPct NOTIFY telemetryChanged)
    Q_PROPERTY(double altitudeY READ altitudeY NOTIFY telemetryChanged)
    Q_PROPERTY(double eRankPerp READ eRankPerp NOTIFY telemetryChanged)
    Q_PROPERTY(int libraryAtomCount READ libraryAtomCount NOTIFY libraryChanged)
    Q_PROPERTY(int privDimCount READ privDimCount NOTIFY telemetryChanged)
    Q_PROPERTY(bool libraryBusy READ libraryBusy NOTIFY libraryChanged)
    Q_PROPERTY(bool hasPotemkinTears READ hasPotemkinTears NOTIFY telemetryChanged)

    // Epistemic Verdict & Selected Node
    Q_PROPERTY(QString verdictTone READ verdictTone NOTIFY telemetryChanged)
    Q_PROPERTY(QString verdictTitle READ verdictTitle NOTIFY telemetryChanged)
    Q_PROPERTY(QString verdictText READ verdictText NOTIFY telemetryChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY telemetryChanged)
    Q_PROPERTY(QVariantMap selectedNode READ selectedNode NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList allNodes READ allNodes NOTIFY telemetryChanged)
    Q_PROPERTY(QString hoveredNodeId READ hoveredNodeId WRITE setHoveredNodeId NOTIFY selectionChanged)

public:
    struct StateNode {
        QString id;
        QString zone;    // "above" | "crust" | "below"
        QString kind;    // "xeno" | "opLift" | "denseBulk" | "crust" | "damped" | "machinery" | "sink" | "ghost"
        float x = 0.f;   // lon in [-1, 1]
        float z = 0.f;   // lat in [-1, 1]
        float y = 0.f;   // signed elevation in [-0.88, +0.88]
        float radius = 1.f;
        int conceptId = -1;
        QString title;
        QString subtitle;
        QVariantList metrics;  // [{label, value}]
    };

    explicit ThickBraneItem(QQuickItem *parent = nullptr);
    ~ThickBraneItem() override;

    void paint(QPainter *painter) override;

    QObject *source() const { return m_source.data(); }
    void setSource(QObject *src);

    QString apiBaseUrl() const { return m_apiBaseUrl; }
    void setApiBaseUrl(const QString &url);

    QString modelKey() const { return m_modelKey; }
    void setModelKey(const QString &key);

    bool modelLoaded() const { return m_modelLoaded; }
    void setModelLoaded(bool loaded);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor bgColor() const { return m_bg; }
    void setBgColor(const QColor &c);

    bool wrapGlobe() const { return m_wrapTarget > 0.5f; }
    void setWrapGlobe(bool v);

    QString bulkLayout() const { return m_bulkLayout; }
    void setBulkLayout(const QString &mode);

    bool showUpper() const { return m_showUpper; }
    void setShowUpper(bool v);

    bool showCrust() const { return m_showCrust; }
    void setShowCrust(bool v);

    bool showLower() const { return m_showLower; }
    void setShowLower(bool v);

    bool showSlicePlane() const { return m_showSlicePlane; }
    void setShowSlicePlane(bool v);

    double slicePos() const { return double(m_slicePos); }
    void setSlicePos(double v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool playingFlight() const { return m_playingFlight; }

    int activeTokenIdx() const { return m_activeTokenIdx; }
    void setActiveTokenIdx(int idx);
    int tokenCount() const { return static_cast<int>(m_snap.steps.size()); }

    int depthIndex() const { return m_depthIndex; }
    void setDepthIndex(int idx);
    int depthCount() const { return std::max(0, m_snap.numTaps); }
    QString activeDepthLabel() const;
    QString activeTokenLabel() const;
    QVariantList tokenList() const { return m_tokenList; }

    bool valid() const { return m_snap.valid && !m_splits.empty(); }
    bool isPreview() const { return m_snap.isPreview; }
    bool exactNativeH() const { return m_activeSplit.exactNativeH; }
    double legacyOobPct() const { return double(m_activeSplit.outOfBraneAmp) * 100.0; }
    double oobVarPct() const { return double(1.f - m_activeSplit.crustShare) * 100.0; }
    double abovePct() const { return double(m_activeSplit.aboveSum()) * 100.0; }
    double crustPct() const { return double(m_activeSplit.crustShare) * 100.0; }
    double belowPct() const { return double(m_activeSplit.belowSum()) * 100.0; }
    double xenoPct() const { return double(m_activeSplit.xenoShare) * 100.0; }
    double opLiftPct() const { return double(m_activeSplit.opLiftShare) * 100.0; }
    double denseBulkPct() const { return double(m_activeSplit.denseBulkShare) * 100.0; }
    double dampedPct() const { return double(m_activeSplit.dampedShare) * 100.0; }
    double machineryPct() const { return double(m_activeSplit.machineryShare) * 100.0; }
    double sinkPct() const { return double(m_activeSplit.sinkShare) * 100.0; }
    double altitudeY() const { return double(m_activeSplit.altitudeY); }
    double eRankPerp() const { return double(m_activeSplit.eRankPerp); }
    int libraryAtomCount() const { return static_cast<int>(m_atoms.size()); }
    int privDimCount() const { return static_cast<int>(m_effectivePrivDims.size()); }
    bool libraryBusy() const { return m_libReply != nullptr; }
    bool hasPotemkinTears() const { return !m_sheafTears.empty(); }

    QString verdictTone() const { return m_verdictTone; }
    QString verdictTitle() const { return m_verdictTitle; }
    QString verdictText() const { return m_verdictText; }
    QString statusText() const { return m_statusText; }
    QVariantMap selectedNode() const { return m_selectedNodeMap; }
    QVariantList allNodes() const { return m_allNodesList; }
    QString hoveredNodeId() const { return m_hoveredNodeId; }
    void setHoveredNodeId(const QString &id);

    // QML-invokable controls
    Q_INVOKABLE void refreshFromSource();
    Q_INVOKABLE void fetchLibraryDirections();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void selectNodeById(const QString &id);

    // Direct programmatic hooks for unit testing and cross-section canvas access
    void setSnapshotDirect(const ThickBraneSnapshot &snap);
    void setLibraryDirect(const std::vector<ThickLibraryAtom> &atoms,
                          const std::vector<ThickPrivilegedDim> &privDims);

    // Geometry queries shared with ThickBraneSliceItem
    float sampleCrustHeight(float u, float v) const;
    float sampleUpperThickness(float u, float v) const;
    float sampleLowerThickness(float u, float v) const;
    QPointF tokenPlaneCoord(int idx) const;
    const std::vector<StateNode> &stateNodes() const { return m_nodes; }
    const ThickStepRaw *activeRawStep() const;
    const ThickEnergySplit &activeSplit() const { return m_activeSplit; }

    // Pure mathematical kernel exposed for direct unit testing
    static ThickEnergySplit decomposeNativeResidual(
        const ThickStepRaw &step,
        const std::vector<int> &privDims,
        const std::vector<ThickLibraryAtom> &atoms,
        const std::vector<float> &commonModeDir,
        float flightERankPerp,
        std::vector<std::pair<int, float>> *outAtomScores = nullptr);

signals:
    void sourceChanged();
    void apiChanged();
    void styleChanged();
    void viewChanged();
    void telemetryChanged();
    void libraryChanged();
    void selectionChanged();
    void sliceRedrawRequested();
    void conceptFocusRequested(int conceptId);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct HitTarget {
        QString id;
        QPointF pos;
        float radius = 14.f;
        int conceptId = -1;
        int tokenIdx = -1;    // >= 0 when this target is a 3D flight token orb
        QString zone;         // "above" | "crust" | "below"
        QString title;
        QString subtitle;
        QStringList lines;
        QColor accent;
    };

    struct SheafTearArc {
        int conceptId = -1;
        QString name;
        float ancLon = 0.f;
        float ancLat = 0.f;
        float ghostLon = 0.f;
        float ghostLat = 0.f;
        float honesty = 0.f;
        float yLift = 0.54f;
    };

    void recomputeAllSteps();
    void rebuildBulkCoordsAndFields();
    void rebuildNodesAndVerdict();
    void rebuildTokenList();
    void updateHoverAt(const QPointF &pos);
    void ensureAnimTimer();
    double effectiveSmoothing() const;
    void syncDisplayGrids(bool snapImmediate = false);
    bool stepDisplayGrids(float dt);
    void mapPoint3D(float u, float v, float yOff, float wAmt, float &ox, float &oy, float &oz) const;
    bool project3D(float wx, float wy, float wz, float W, float H,
                   float &sx, float &sy, float &depth, float &scale) const;
    bool isCutawayPlanet(float u, float v) const;
    bool isLightPalette() const;

    QPointer<QObject> m_source;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_modelKey;
    bool m_modelLoaded = false;
    QColor m_accent = QColor(QStringLiteral("#A855F7"));
    QColor m_bg = QColor(QStringLiteral("#090B10"));

    ThickBraneSnapshot m_snap;
    std::vector<ThickLibraryAtom> m_atoms;
    std::vector<ThickPrivilegedDim> m_libPrivDims;
    std::vector<int> m_effectivePrivDims;
    std::vector<ThickPrivilegedDim> m_effectivePrivInfo;
    std::vector<float> m_commonModeDir;
    float m_flightERankPerp = 0.f;

    std::vector<ThickEnergySplit> m_splits;
    std::vector<std::vector<std::pair<int, float>>> m_stepAtomScores;
    std::vector<QPointF> m_bulkPcaCoords;  // [N] intrinsic h_perp (PC1, PC2) in [-0.90, 0.90]
    std::vector<float> m_upperGrid;        // [kGridX * kGridZ] empirical upper occupancy field
    std::vector<float> m_lowerGrid;        // [kGridX * kGridZ] empirical lower occupancy field
    std::vector<float> m_dispCrustGrid;    // [kGridX * kGridZ] smoothed display crust field
    std::vector<float> m_dispUpperGrid;    // [kGridX * kGridZ] smoothed display upper field
    std::vector<float> m_dispLowerGrid;    // [kGridX * kGridZ] smoothed display lower field
    bool m_dispGridsValid = false;
    bool m_dispMorphing = false;
    ThickEnergySplit m_activeSplit;
    std::vector<StateNode> m_nodes;
    std::vector<SheafTearArc> m_sheafTears;
    std::vector<HitTarget> m_hitTargets;
    bool m_hasHover = false;
    QPointF m_hoverPos;
    int m_hoveredHitIdx = -1;

    int m_activeTokenIdx = 0;
    int m_depthIndex = 0;
    QString m_selectedNodeId;
    QString m_hoveredNodeId;
    QVariantMap m_selectedNodeMap;
    QVariantList m_allNodesList;
    QVariantList m_tokenList;

    QString m_verdictTone = QStringLiteral("crust");
    QString m_verdictTitle;
    QString m_verdictText;
    QString m_statusText;

    // Camera & Presentation State
    QString m_bulkLayout = QStringLiteral("crust");  // "crust" | "bulk_pca"
    float m_wrapTarget = 0.f;
    float m_wrapAmt = 0.f;
    float m_yaw = -0.58f;
    float m_pitch = 0.42f;
    float m_zoom = 1.0f;
    bool m_showUpper = true;
    bool m_showCrust = true;
    bool m_showLower = true;
    bool m_showSlicePlane = true;
    float m_slicePos = 0.f;
    bool m_autoSpin = false;
    bool m_playingFlight = false;
    float m_playAccumSec = 0.f;
    float m_pulseT = 0.f;

    bool m_dragging = false;
    bool m_syncingFromSource = false;
    QPointF m_lastMouse;
    double m_dragDist = 0.0;
    QTimer m_animTimer;
    QTimer m_syncDebounce;

    QNetworkAccessManager m_nam;
    QPointer<QNetworkReply> m_libReply;
    QString m_loadedLibModel;
};

// Synchronized 2D Geological Cross-Section canvas paired with ThickBraneItem.
class ThickBraneSliceItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(ThickBraneItem *thickBrane READ thickBrane WRITE setThickBrane NOTIFY thickBraneChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY bgColorChanged)

public:
    explicit ThickBraneSliceItem(QQuickItem *parent = nullptr);
    void paint(QPainter *painter) override;

    ThickBraneItem *thickBrane() const { return m_thick.data(); }
    void setThickBrane(ThickBraneItem *item);

    QColor bgColor() const { return m_bg; }
    void setBgColor(const QColor &c);

signals:
    void thickBraneChanged();
    void bgColorChanged();

private:
    QPointer<ThickBraneItem> m_thick;
    QColor m_bg = QColor(QStringLiteral("#090B10"));
};

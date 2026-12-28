#pragma once

#include <QColor>
#include <QImage>
#include <QPointF>
#include "brane_atlas.h"
#include "flight_canvas.h"
#include <QRectF>
#include <QSharedPointer>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <array>
#include <cstdint>
#include <vector>

struct ConceptSpaceSnapshot;
struct ThickBraneSnapshot;

// Interactive 60 FPS Z-Buffered 3D Flat Cortical Stack / 3D Planet Multi-Model Xenobrane Studio canvas.
// Features complete LeChatonFat Cortical Stack parity + cross-model Xenobrane capabilities:
//   - Flat Brane default (wrapGlobe = false) with smooth morph <-> 3D Planet Concentric Shells
//   - Auto-rotate OFF by default (autoSpin = false), 4 camera presets (panoramic, side_stack, top, horizon)
//   - Solid shaded bicubic 120x60 3D terrain + Full Cortical Stack / L±1 upper cyan & lower coral ghost wireframes
//   - Multi-model signature-colored overlay sheets, Dual-Brane Diff (A - B), and Consensus Delta (A - Xeno)
//   - Golden Canopy wireframe, 3D Vertical Depth-Evolution Pillar, Multi-Model Thought-Flight Ribbons
//   - Pixel-exact Hover-to-Focus Spike Inspector, Top-10 Live Neuralese Mind Reader, Clickable Token Filmstrip
//   - Live Optics (stackGap, emaBeta, flightSpeed, fmriSharpness, wireBoldness), Depth Sweep & Orbit playback
//   - Interactive 3D Draggable Sculpt Pin Orbs (+beta excite / -beta ablate), Lock, Locate & Cross-Model Porting
class XenobraneStudioItem : public FlightCanvas {
    Q_OBJECT
    Q_PROPERTY(QString bundlePath READ bundlePath WRITE setBundlePath NOTIFY bundleChanged)
    Q_PROPERTY(QString bundleId READ bundleId NOTIFY bundleChanged)
    Q_PROPERTY(QString bundleName READ bundleName NOTIFY bundleChanged)
    Q_PROPERTY(QVariantMap bundleSummary READ bundleSummary NOTIFY bundleChanged)
    Q_PROPERTY(QString famTag READ famTag NOTIFY bundleChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY bundleChanged)
    Q_PROPERTY(int kDim READ kDim NOTIFY bundleChanged)
    Q_PROPERTY(double meanLayoutFidelity READ meanLayoutFidelity NOTIFY bundleChanged)
    Q_PROPERTY(double meanMatingHonesty READ meanMatingHonesty NOTIFY bundleChanged)
    Q_PROPERTY(bool hasMatingHonesty READ hasMatingHonesty NOTIFY bundleChanged)
    Q_PROPERTY(QString braneKind READ braneKind NOTIFY bundleChanged)
    Q_PROPERTY(double liveOutOfBrane READ liveOutOfBrane NOTIFY flightChanged)
    Q_PROPERTY(bool showFidelityOverlay READ showFidelityOverlay WRITE setShowFidelityOverlay NOTIFY viewChanged)
    Q_PROPERTY(bool showMatingOverlay READ showMatingOverlay WRITE setShowMatingOverlay NOTIFY viewChanged)
    Q_PROPERTY(QVariantList memberStats READ memberStats NOTIFY bundleChanged)
    Q_PROPERTY(int numTaps READ numTaps NOTIFY flightChanged)
    Q_PROPERTY(QStringList tapLabels READ tapLabels NOTIFY flightChanged)
    Q_PROPERTY(bool bundleLoaded READ bundleLoaded NOTIFY bundleChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY bundleChanged)

    // Camera, Projection & Cortical Stack Optics
    Q_PROPERTY(QString braneSpace READ braneSpace WRITE setBraneSpace NOTIFY viewChanged)  // "xenobrane" | "autobrane"
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY viewChanged)
    Q_PROPERTY(QString activeBraneKind READ activeBraneKind NOTIFY flightChanged)
    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(QString compareMode READ compareMode WRITE setCompareMode NOTIFY viewChanged)  // "overlay" | "diff" | "consensus_delta"
    Q_PROPERTY(QString modelA READ modelA WRITE setModelA NOTIFY viewChanged)
    Q_PROPERTY(QString modelB READ modelB WRITE setModelB NOTIFY viewChanged)
    Q_PROPERTY(QString focusModel READ focusModel WRITE setFocusModel NOTIFY flightChanged)  // "" = Consensus All, or specific modelId
    Q_PROPERTY(double depthFrac READ depthFrac WRITE setDepthFrac NOTIFY flightChanged)
    Q_PROPERTY(double depthT READ depthT WRITE setDepthT NOTIFY flightChanged)
    Q_PROPERTY(double tokenFrac READ tokenFrac WRITE setTokenFrac NOTIFY flightChanged)
    Q_PROPERTY(double playT READ playT WRITE setPlayT NOTIFY flightChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY flightChanged)

    Q_PROPERTY(double stackGap READ stackGap WRITE setStackGap NOTIFY viewChanged)
    Q_PROPERTY(double emaBeta READ emaBeta WRITE setEmaBeta NOTIFY viewChanged)
    Q_PROPERTY(double temporalSmoothing READ temporalSmoothing WRITE setTemporalSmoothing NOTIFY viewChanged)
    Q_PROPERTY(double flightSpeed READ flightSpeed WRITE setFlightSpeed NOTIFY viewChanged)
    Q_PROPERTY(double fmriSharpness READ fmriSharpness WRITE setFmriSharpness NOTIFY viewChanged)
    Q_PROPERTY(double wireBoldness READ wireBoldness WRITE setWireBoldness NOTIFY viewChanged)

    Q_PROPERTY(bool fullStack READ fullStack WRITE setFullStack NOTIFY viewChanged)
    Q_PROPERTY(bool showAdjGhosts READ showAdjGhosts WRITE setShowAdjGhosts NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool showRibbons READ showRibbons WRITE setShowRibbons NOTIFY viewChanged)
    Q_PROPERTY(bool showPillar READ showPillar WRITE setShowPillar NOTIFY viewChanged)
    Q_PROPERTY(bool showPeakLabels READ showPeakLabels WRITE setShowPeakLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showDomainLabels READ showDomainLabels WRITE setShowDomainLabels NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool loopPlayback READ loopPlayback WRITE setLoopPlayback NOTIFY viewChanged)

    // Playback & HUD Readouts
    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY flightChanged)
    Q_PROPERTY(bool playingOrbit READ playingOrbit NOTIFY flightChanged)
    Q_PROPERTY(bool sweepingLayers READ sweepingLayers NOTIFY flightChanged)
    Q_PROPERTY(QString hudTitle READ hudTitle NOTIFY flightChanged)
    Q_PROPERTY(QString stepLabel READ stepLabel NOTIFY flightChanged)
    Q_PROPERTY(QVariantList flightTokens READ flightTokens NOTIFY flightTokensChanged)
    Q_PROPERTY(QVariantList topConcepts READ topConcepts NOTIFY flightChanged)

    Q_PROPERTY(QStringList visibleModels READ visibleModels WRITE setVisibleModels NOTIFY flightChanged)
    Q_PROPERTY(QVariantList traceSummaries READ traceSummaries NOTIFY flightChanged)
    Q_PROPERTY(QVariantList modelOutputs READ modelOutputs NOTIFY flightOutputsChanged)
    Q_PROPERTY(QString activePrompt READ activePrompt NOTIFY flightOutputsChanged)
    Q_PROPERTY(bool hasRealOutputs READ hasRealOutputs NOTIFY flightOutputsChanged)
    Q_PROPERTY(int maxOutputTokens READ maxOutputTokens NOTIFY flightOutputsChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(int hoveredConceptId READ hoveredConceptId WRITE setHoveredConceptId NOTIFY hoverChanged)
    Q_PROPERTY(int pinnedConceptId READ pinnedConceptId WRITE setPinnedConceptId NOTIFY viewChanged)

    // Search, Extraction & Interactive 3D Sculpt Pins
    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)
    Q_PROPERTY(QVariantList extractedMatches READ extractedMatches NOTIFY searchChanged)
    Q_PROPERTY(QVariantList pins READ pins NOTIFY pinsChanged)
    Q_PROPERTY(int lockedPinCount READ lockedPinCount NOTIFY pinsChanged)
    Q_PROPERTY(QString sculptStatus READ sculptStatus NOTIFY pinsChanged)

public:
    struct TileSnapshot {
        bool valid = false;
        bool hasDistinctAutobrane = false;
        QString modelId;
        QString displayName;
        QColor color;
        QString state;
        QString error;
        QString braneTag;
        QString depthLabel;
        QString tokenText;
        QString topConcept;
        float peakCosine = 0.f;
        float outOfBrane = -1.f;
        int generatedTokens = 0;
        double decodeTps = 0.0;
        QSharedPointer<BraneAtlas> atlas;
        std::vector<float> terrain;  // [BraneAtlas::kNLon * BraneAtlas::kNLat]
        std::vector<int> topIds;
        std::vector<float> topSims;
    };

    explicit XenobraneStudioItem(QQuickItem *parent = nullptr);

    void paint(QPainter *painter) override;
    TileSnapshot buildAutobraneTile(const QString &modelId) const;
    ConceptSpaceSnapshot buildConceptSnapshot() const;
    ThickBraneSnapshot extractThickBraneSnapshot(int tapIdx = -1, int maxTokens = 64) const;

    QString bundlePath() const { return m_bundlePath; }
    void setBundlePath(const QString &path);

    QString bundleId() const { return m_bundleId; }
    QString bundleName() const { return m_bundleName; }
    QVariantMap bundleSummary() const { return m_bundleSummary; }
    QString famTag() const { return m_famTag; }
    int conceptCount() const { return m_activeAtlas ? m_activeAtlas->conceptCount() : 0; }
    int kDim() const { return m_activeAtlas ? m_activeAtlas->kDim : 64; }
    double meanLayoutFidelity() const {
        return (m_activeAtlas && m_activeAtlas->hasLayoutFidelity)
                   ? double(m_activeAtlas->meanLayoutFidelity)
                   : -1.0;
    }
    bool hasMatingHonesty() const {
        return m_activeAtlas && m_activeAtlas->hasMatingHonesty;
    }
    double meanMatingHonesty() const {
        return (m_activeAtlas && m_activeAtlas->hasMatingHonesty)
                   ? double(m_activeAtlas->meanMatingHonesty)
                   : -1.0;
    }
    QString braneKind() const {
        return m_activeAtlas ? m_activeAtlas->braneKind : QStringLiteral("static_anchor");
    }
    double liveOutOfBrane() const { return m_liveOutOfBrane; }
    bool showFidelityOverlay() const { return m_showFidelityOverlay; }
    void setShowFidelityOverlay(bool v);
    bool showMatingOverlay() const { return m_showMatingOverlay; }
    void setShowMatingOverlay(bool v);
    QVariantList memberStats() const { return m_memberStats; }
    int numTaps() const;
    QStringList tapLabels() const;
    bool bundleLoaded() const { return m_bundleLoaded; }
    QString statusText() const { return m_statusText; }

    QString braneSpace() const { return m_braneSpace; }
    void setBraneSpace(const QString &space);
    QString activeBraneKind() const { return m_activeBraneKind; }

    bool wrapGlobe() const { return m_wrapTarget > 0.5; }
    void setWrapGlobe(bool v);

    QString compareMode() const { return m_compareMode; }
    void setCompareMode(const QString &mode);

    QString modelA() const { return m_modelA; }
    void setModelA(const QString &id);

    QString modelB() const { return m_modelB; }
    void setModelB(const QString &id);

    QString focusModel() const { return m_focusModel; }
    void setFocusModel(const QString &id);

    double depthFrac() const { return m_depthFrac; }
    void setDepthFrac(double f);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    double depthT() const { return m_depthT; }
    void setDepthT(double v);

    double tokenFrac() const { return m_tokenFrac; }
    void setTokenFrac(double f);

    double playT() const { return m_playT; }
    void setPlayT(double v);

    int tokenCount() const;

    double stackGap() const { return m_stackGap; }
    void setStackGap(double v);

    double emaBeta() const { return m_emaBeta; }
    void setEmaBeta(double v);

    double temporalSmoothing() const { return m_temporalSmoothing; }
    void setTemporalSmoothing(double v);
    bool isMembraneMorphing() const { return m_membraneMorphing; }
    const std::vector<float> &displayTerrain() const { return m_curZAct; }

    double flightSpeed() const { return m_flightSpeed; }
    void setFlightSpeed(double v);

    double fmriSharpness() const { return m_fmriSharpness; }
    void setFmriSharpness(double v);

    double wireBoldness() const { return m_wireBoldness; }
    void setWireBoldness(double v);

    bool fullStack() const { return m_fullStack; }
    void setFullStack(bool v);

    bool showAdjGhosts() const { return m_showAdjGhosts; }
    void setShowAdjGhosts(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showRibbons() const { return m_showRibbons; }
    void setShowRibbons(bool v);

    bool showPillar() const { return m_showPillar; }
    void setShowPillar(bool v);

    bool showPeakLabels() const { return m_showPeakLabels; }
    void setShowPeakLabels(bool v);

    bool showDomainLabels() const { return m_showDomainLabels; }
    void setShowDomainLabels(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool loopPlayback() const { return m_loopPlayback; }
    void setLoopPlayback(bool v);

    bool playingFlight() const { return m_playingFlight; }
    bool playingOrbit() const { return m_playingOrbit; }
    bool sweepingLayers() const { return m_sweepingLayers; }

    QString hudTitle() const { return m_hudTitle; }
    QString stepLabel() const { return m_stepLabel; }
    QVariantList flightTokens() const { return m_flightTokens; }
    QVariantList topConcepts() const { return m_topConcepts; }

    QStringList visibleModels() const { return m_visibleModels; }
    void setVisibleModels(const QStringList &models);

    QVariantList traceSummaries() const { return m_traceSummaries; }
    QVariantList modelOutputs() const { return m_modelOutputs; }
    QString activePrompt() const { return m_activePrompt; }
    bool hasRealOutputs() const { return m_hasRealOutputs; }
    int maxOutputTokens() const { return m_maxOutputTokens; }
    QString hoverText() const { return m_hoverText; }
    int hoveredConceptId() const { return m_sidebarHoverId; }
    void setHoveredConceptId(int conceptId);
    int pinnedConceptId() const { return m_pinnedConceptId; }
    void setPinnedConceptId(int conceptId);

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &q);
    QVariantList searchResults() const { return m_searchResults; }
    QVariantList extractedMatches() const { return m_extractedMatches; }
    QVariantList pins() const;
    int lockedPinCount() const;
    QString sculptStatus() const { return m_sculptStatus; }

    Q_INVOKABLE bool loadBundleFile(const QString &path);
    Q_INVOKABLE void ingestFlightResult(const QVariantMap &result);
    Q_INVOKABLE void syncFlightJobStatus(const QVariantMap &job);
    Q_INVOKABLE void ingestModelTrace(const QString &bundleId, const QString &prompt, int kDim,
                                      const QVariantMap &trace);
    Q_INVOKABLE void loadPreviewFlight(const QString &prompt, const QStringList &modelIds);
    Q_INVOKABLE void openModelAutobrane(const QString &modelId);
    Q_INVOKABLE void openXenobraneView();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void stepDepth(double delta);
    Q_INVOKABLE void toggleSweepLayers();
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void togglePlayOrbit();
    Q_INVOKABLE void jumpToToken(int idx);
    Q_INVOKABLE void clearFlight();
    Q_INVOKABLE void clearSearch();
    Q_INVOKABLE void toggleModelVisibility(const QString &modelId);

    // Sculpting in shared Xenobrane space
    Q_INVOKABLE void extractConceptQuery(const QString &queryText);
    Q_INVOKABLE void addPinForConcept(int conceptId, double deltaBeta = 1.0);
    Q_INVOKABLE void setPinBeta(const QString &pinId, double deltaBeta);
    Q_INVOKABLE void togglePinLock(const QString &pinId);
    Q_INVOKABLE void locatePin(const QString &pinId);
    Q_INVOKABLE void removePin(const QString &pinId);
    Q_INVOKABLE void clearPins();
    Q_INVOKABLE QVariantList exportPinsPayload() const;

signals:
    void bundleChanged();
    void viewChanged();
    void flightChanged();
    void flightTokensChanged();
    void flightOutputsChanged();
    void hoverChanged();
    void searchChanged();
    void pinsChanged();
    void pinBetaChanged(const QString &pinId, double deltaBeta);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    Frame readoutFrame() const;
    void captureProbe(int id, QPointF mapLocation) override;
    bool m_previewTrace = true;
    QString m_flightBundleId;
    QString m_projectionFile;
    qint64 m_projectionStart = 0;
    qint64 m_projectionTime = 0;
    void prepareProbe(SelfieComparison::Reading &reading, int tap,
                      const std::vector<float> &targetZ,
                      const std::vector<float> &context) const;
    static constexpr int kNLon = BraneAtlas::kNLon;
    static constexpr int kNLat = BraneAtlas::kNLat;
    static constexpr int kNGrid = BraneAtlas::kNGrid;
    static constexpr int kCoarseLon = BraneAtlas::kCoarseLon;
    static constexpr int kCoarseLat = BraneAtlas::kCoarseLat;
    static constexpr int kCoarseGrid = BraneAtlas::kCoarseGrid;
    static constexpr int kWLon = 40;
    static constexpr int kWLat = 20;

    using Domain = BraneAtlas::Domain;
    using Concept = BraneAtlas::Concept;

    struct ModelTrace {
        QString modelId;
        QString displayName;
        QColor color;
        int numTokens = 0;
        int numTaps = 0;
        int kDim = 64;
        QStringList tapLabels;
        QStringList tokenTexts;
        std::vector<float> zProj;               // [numTokens * numTaps * kDim] shared Xenobrane raw
        std::vector<float> zEma;                // [numTokens * numTaps * kDim] shared Xenobrane EMA
        std::vector<float> outOfBrane;          // [numTokens * numTaps] optional ||h_perp|| / ||h_c||
        float meanOutOfBrane = -1.f;
        float activeOutOfBrane = -1.f;
        bool hasXenobrane = false;

        // Generated output & execution telemetry for this prompt
        QString state = QStringLiteral("done"); // "queued" | "loading" | "generating" | "extracting" | "done" | "error" | "cancelled"
        QString outputText;
        QString reasoningText;
        QString finishReason;
        int promptTokens = 0;
        int tracePromptTokens = 0;
        int generatedTokens = 0;
        double prefillTps = 0.0;
        double decodeTps = 0.0;
        double elapsedMs = 0.0;
        QString error;

        // Distinct per-model Autobrane (projected through this model's own XbrnV1Pack)
        bool hasAutobrane = false;
        QString autobranePackPath;
        QString autobraneFamTag;
        QString autobraneMode;
        int autobraneConceptCount = 0;
        int autobraneKDim = 0;
        int autobraneNumTaps = 0;
        QStringList autobraneTapLabels;
        std::vector<float> autobraneZProj;      // [numTokens * autobraneNumTaps * autobraneKDim]
        std::vector<float> autobraneZEma;       // [numTokens * autobraneNumTaps * autobraneKDim]
        std::vector<float> autobraneOutOfBrane; // [numTokens * autobraneNumTaps]
        float autobraneMeanOob = -1.f;
        float autobraneActiveOob = -1.f;
        QString autobraneTopConcept;
        float autobranePeak = 0.f;
        QString autobraneActiveDepthLabel;
        QSharedPointer<BraneAtlas> autobraneAtlas;

        std::vector<float> activeCoarse;        // [kCoarseGrid] active layer coarse heightmap
        std::vector<QPointF> ribbonLonLat;      // [numTokens] peak lon/lat trajectory at active depth
        std::vector<QPointF> pillarLonLat;      // [numTaps] peak lon/lat across depth layers at active token
        float peakResonance = 0.f;
        QString activeDepthLabel;
        QString activeTokenText;
        QString topConceptName;
    };

    struct GhostLayer {
        int layerIdx = -1;
        float yOff = 0.f;
        float hScale = 0.68f;
        int r = 56;
        int g = 189;
        int b = 248;
        int alpha = 150;
        QString label;
        std::vector<float> coarse;  // [kCoarseGrid]
    };

    struct LayerTagHit {
        QRectF rect;
        int layerIdx = -1;
    };

    struct LocalSpikeHit {
        int conceptId = -1;
        float cosVal = 0.f;
        float score = 0.f;
        float height = 0.f;
    };

    struct SharedPin {
        QString id;
        int conceptId = -1;
        QString label;
        float lon = 0.f;
        float lat = 0.f;
        double deltaBeta = 1.0;
        bool locked = true;
        std::vector<float> zVec;  // [m_kDim]
        QPointF baseScr;
        QPointF handleScr;
        QRectF pillRect;
        bool visible = false;
    };

    BraneAtlas &activeAtlas() { return *m_activeAtlas; }
    const BraneAtlas &activeAtlas() const { return *m_activeAtlas; }
    const ModelTrace *activeAutobraneTrace() const;
    const ModelTrace *tokenReferenceTrace() const;
    void syncActiveAtlas();
    void buildDefaultAtlas();
    void rebuildAllEma();
    void rebuildTokenList();
    void rebuildModelOutputs();
    ModelTrace parseTraceMap(const QVariantMap &tm, int defaultKDim) const;
    static void sampleVecZ(const std::vector<float> &zBuf, int numTokens, int numTaps, int kDim,
                           double tFrac, double dFrac, std::vector<float> &outZ,
                           double smoothAmt = 0.0);
    void sampleTraceZ(const ModelTrace &tr, double tFrac, double dFrac, std::vector<float> &outZ) const;
    void evalZToCoarse(const float *z, int kDim, std::vector<float> &outCoarse,
                       bool captureActiveSims, QString *topConceptOut = nullptr,
                       float *peakOut = nullptr);
    void recomputeActiveFields(bool emitSignals = false, bool snapImmediate = false);
    void resetMembraneSmoothing();
    void snapMembraneToTarget();
    bool stepMembraneSmoothing(double dt);
    void refreshSearchResults();
    void updateSurfaceHover(bool triggerRepaint = true);
    void tickAnimation();

    // 3D math & fast z-buffered rasterizer helpers
    float sampleGrid(const std::vector<float> &grid, float lonN, float latN) const;
    float sampleCoarseGrid(const std::vector<float> &grid, float lonN, float latN) const;
    void mapWorldPos(float lonN, float latN, float h, float yOff, float hScale, float wAmt,
                     float &wx, float &wy, float &wz) const;
    void rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const;
    bool projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                   float &sx, float &sy, float &zDepth) const;
    void rasterizeTerrain(int W, int H, float wEase);
    void rasterizeWireMesh(const std::vector<float> &coarseGrid, float yOff, float hScale,
                           int cr, int cg, int cb, int baseAlpha, float widthScale,
                           bool xRayWhenOccluded, float zBias, int W, int H, float wEase);
    void drawSculptHandles(QPainter *painter, int W, int H, float wEase);
    void drawFocusInspectorCard(QPainter *painter, int W, int H, const QPointF &anchorPt,
                                int primaryId, const std::vector<LocalSpikeHit> &cluster,
                                float localSpikeH, bool fromCanvas);
    int hitTestPin(const QPointF &pos) const;
    static QColor colorForModelId(const QString &modelId);
    static QString displayNameForModelId(const QString &modelId);

    QString m_bundlePath;
    QString m_bundleId = QStringLiteral("preview_atlas");
    QString m_bundleName = QStringLiteral("Canonical Concept Atlas (Preview)");
    QString m_famTag = QStringLiteral("XBRN-v2 · Shared Consensus");
    QString m_braneSpace = QStringLiteral("xenobrane");
    QColor m_bgColor{QStringLiteral("#DAD9D2")};
    QString m_activeBraneKind = QStringLiteral("Xenobrane · Consensus");
    bool m_bundleLoaded = false;
    QVariantMap m_bundleSummary;
    QString m_statusText =
        QStringLiteral("Shared Xenobrane Cortical Stack · Hover spikes, drag 3D orbs, or port pins to models");

    QSharedPointer<BraneAtlas> m_xenoAtlas;
    QSharedPointer<BraneAtlas> m_activeAtlas;

    std::vector<float> m_coarseAct;     // [kCoarseGrid]
    std::vector<float> m_targetCoarseAct;        // [kCoarseGrid]
    std::vector<float> m_renderCoarseAct;        // [kCoarseGrid] display coarse field (signed in diff/delta)
    std::vector<float> m_targetRenderCoarseAct;  // [kCoarseGrid] target display coarse field
    std::vector<float> m_curZAct;       // [kNGrid] (signed in diff/delta modes, [0..1] in overlay)
    bool m_showFidelityOverlay = false;
    bool m_showMatingOverlay = false;
    double m_liveOutOfBrane = -1.0;
    QVariantList m_memberStats;
    bool m_curTerrainDiverging = false;
    QColor m_divPosCol{"#A855F7"};
    QColor m_divNegCol{"#38BDF8"};

    std::vector<float> m_rawSims;       // [C] active focus/consensus cosines
    std::vector<float> m_curRes;        // [C] active spike weights
    std::vector<int> m_top10;
    std::vector<GhostLayer> m_activeGhosts;
    std::vector<GhostLayer> m_targetGhosts;
    std::vector<LayerTagHit> m_layerTagHits;

    std::vector<ModelTrace> m_traces;
    QStringList m_visibleModels;
    QVariantList m_traceSummaries;
    QVariantList m_modelOutputs;
    QString m_activeJobId;
    QString m_activePrompt;
    bool m_hasRealOutputs = false;
    int m_maxOutputTokens = 0;
    QVariantList m_flightTokens;
    QVariantList m_topConcepts;

    std::vector<SharedPin> m_pins;
    int m_nextPinId = 1;
    QString m_sculptStatus;

    QString m_compareMode = QStringLiteral("overlay");
    QString m_modelA = QStringLiteral("qwen4");
    QString m_modelB = QStringLiteral("deepseek");
    QString m_focusModel;  // "" = multi-model consensus mean

    double m_depthFrac = 0.57;
    double m_depthT = 4.0;
    double m_tokenFrac = 1.0;
    double m_playT = 0.0;

    // Defaults: FLAT BRANE (wrapGlobe = false), AUTO-ROTATE OFF (autoSpin = false), FULL STACK ON
    double m_wrapTarget = 0.0;
    double m_wrapAmt = 0.0;
    double m_stackGap = 0.48;
    double m_emaBeta = 0.55;
    double m_temporalSmoothing = 0.45;
    bool m_smoothValid = false;
    bool m_smoothDiverging = false;
    bool m_membraneMorphing = false;
    double m_flightSpeed = 1.0;
    double m_fmriSharpness = 8.5;
    double m_wireBoldness = 1.0;

    bool m_fullStack = true;
    bool m_showAdjGhosts = true;
    bool m_showWire = true;
    bool m_showRibbons = true;
    bool m_showPillar = true;
    bool m_showPeakLabels = false;
    bool m_showDomainLabels = false;
    bool m_autoSpin = false;
    bool m_loopPlayback = true;
    bool m_playingFlight = false;
    bool m_playingOrbit = false;
    bool m_sweepingLayers = false;
    double m_sweepDir = 1.0;

    // Panoramic Flat Cortical Stack default camera
    double m_yaw = -0.20;
    double m_pitch = 0.30;
    double m_zoom = 0.90;
    bool m_dragging = false;
    bool m_rightDragging = false;
    int m_draggingPinIdx = -1;
    int m_hoveredPinIdx = -1;
    int m_hoveredLayerTag = -1;
    double m_dragPinStartBeta = 0.0;
    QPointF m_pressPos;
    QPointF m_lastMouse;
    bool m_moved = false;

    // Z-buffered framebuffer & pixel-exact surface pick buffers
    QImage m_fb;
    std::vector<std::uint32_t> m_backdrop;
    std::vector<float> m_zbuf;
    std::vector<float> m_pickLon;
    std::vector<float> m_pickLat;
    std::vector<std::uint8_t> m_pickValid;
    double m_animSec = 0.0;
    bool m_fbDirty = true;

    // Hover & focus beacon state
    bool m_hoverActive = false;
    bool m_hoverSurfaceValid = false;
    QPointF m_hoverPos{-1.0, -1.0};
    float m_hoverLon = 0.f;
    float m_hoverLat = 0.f;
    float m_hoverH = 0.f;
    int m_sidebarHoverId = -1;
    int m_pinnedConceptId = -1;
    std::vector<LocalSpikeHit> m_hoverSpikes;
    QString m_hoverText;

    QString m_hudTitle = QStringLiteral("Xenobrane Multi-Model Cortical Stack · Ready");
    QString m_stepLabel = QStringLiteral("Depth 57%");
    QString m_searchQuery;
    QVariantList m_searchResults;
    QVariantList m_extractedMatches;

    QTimer m_timer;
};

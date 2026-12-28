#pragma once

#include <QColor>
#include <QElapsedTimer>
#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointF>
#include <QPointer>
#include "flight_canvas.h"
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>
#include <QVector>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

struct ConceptSpaceSnapshot;
struct LiveMapperToken;
struct ThickBraneSnapshot;
struct AttractorFlowData;

#ifndef DIRECT_XENOBRANE_SOURCE
#include "tap_scope.h"
#endif

// Native 60 FPS C++20 3D Autobrane Cortical Brane Stack & Thought-Flight Monitor.
// Supports arbitrary cortical stack depth (numTaps in [1..64]) and C = 1,000..10,000+ concepts:
//   - Sparse Gaussian kernel regression (64x32 coarse -> bicubic 120x60) for 60 FPS at C=10,000
//   - Full-model Cortical Stack wireframes + scroll-through-layers (wheel & clickable layer tags)
//   - Pixel-exact 3D Active-Brane Hover-to-Focus Spike Inspector + Live Patchscopes / SelfIE decoding
//   - Smooth Flat Brane <-> 3D Planet Concentric Cortical Shells morph + Side Stack camera preset
//   - 3D Vertical Depth-Evolution Pillar across all layers + Token Flight Ribbon & Counterfactual Ghost Fork
//   - Interactive Concept Sculpting (0 ms W_PK^+ lift, live /v1/autobrane/extract, draggable 3D handles,
//     persistent global GPU excitation/ablation locks including Xenobrane-ported pins)
class AutobraneFlightItem : public FlightCanvas {
    Q_OBJECT
#ifndef DIRECT_XENOBRANE_SOURCE
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
#endif
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY modelKeyChanged)
    Q_PROPERTY(QString packPath READ packPath WRITE setPackPath NOTIFY packPathChanged)
    Q_PROPERTY(bool acceptLiveTaps READ acceptLiveTaps WRITE setAcceptLiveTaps NOTIFY viewChanged)
    Q_PROPERTY(QStringList fallbackTapLabels READ fallbackTapLabels WRITE setFallbackTapLabels NOTIFY packChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiBaseUrlChanged)
    Q_PROPERTY(QString decodeEndpoint READ decodeEndpoint WRITE setDecodeEndpoint NOTIFY decodeEndpointChanged)
    Q_PROPERTY(bool selfIeEnabled READ selfIeEnabled WRITE setSelfIeEnabled NOTIFY viewChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded WRITE setModelLoaded NOTIFY viewChanged)
    Q_PROPERTY(bool generationBusy READ generationBusy WRITE setGenerationBusy NOTIFY viewChanged)
    Q_PROPERTY(bool suspendRender READ suspendRender WRITE setSuspendRender NOTIFY viewChanged)
    Q_PROPERTY(bool peakDecodeBusy READ peakDecodeBusy NOTIFY hoverChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY accentColorChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY accentColorChanged)

    Q_PROPERTY(bool loaded READ loaded NOTIFY packChanged)
    Q_PROPERTY(bool isPreviewAtlas READ isPreviewAtlas NOTIFY packChanged)
    Q_PROPERTY(bool hasPreviewSteps READ hasPreviewSteps NOTIFY flightChanged)
    Q_PROPERTY(bool isLiveFit READ isLiveFit NOTIFY packChanged)
    Q_PROPERTY(int numTaps READ numTaps NOTIFY packChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY packChanged)
    Q_PROPERTY(int packKDim READ packKDim NOTIFY packChanged)
    Q_PROPERTY(double meanLayoutFidelity READ meanLayoutFidelity NOTIFY packChanged)
    Q_PROPERTY(double meanMatingHonesty READ meanMatingHonesty NOTIFY packChanged)
    Q_PROPERTY(bool hasMatingHonesty READ hasMatingHonesty NOTIFY packChanged)
    Q_PROPERTY(QString braneKind READ braneKind NOTIFY packChanged)
    Q_PROPERTY(double liveOutOfBrane READ liveOutOfBrane NOTIFY frameChanged)
    Q_PROPERTY(bool showFidelityOverlay READ showFidelityOverlay WRITE setShowFidelityOverlay NOTIFY displayChanged)
    Q_PROPERTY(bool showMatingOverlay READ showMatingOverlay WRITE setShowMatingOverlay NOTIFY displayChanged)
    Q_PROPERTY(bool showControlFlow READ showControlFlow WRITE setShowControlFlow NOTIFY displayChanged)
    Q_PROPERTY(double controlFlowScale READ controlFlowScale WRITE setControlFlowScale NOTIFY displayChanged)
    Q_PROPERTY(QString controlBraneName READ controlBraneName NOTIFY displayChanged)
    Q_PROPERTY(int controlFlowArrowCount READ controlFlowArrowCount NOTIFY displayChanged)
    Q_PROPERTY(QStringList tapLabels READ tapLabels NOTIFY packChanged)
    Q_PROPERTY(QString famTag READ famTag NOTIFY packChanged)
    Q_PROPERTY(QString modeText READ modeText NOTIFY packChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY packChanged)
    Q_PROPERTY(QString probeCosSummary READ probeCosSummary NOTIFY packChanged)

    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(double depthT READ depthT WRITE setDepthT NOTIFY flightChanged)
    Q_PROPERTY(double emaBeta READ emaBeta WRITE setEmaBeta NOTIFY viewChanged)
    Q_PROPERTY(double temporalSmoothing READ temporalSmoothing WRITE setTemporalSmoothing NOTIFY viewChanged)
    Q_PROPERTY(double fmriSharpness READ fmriSharpness WRITE setFmriSharpness NOTIFY viewChanged)
    Q_PROPERTY(double flightSpeed READ flightSpeed WRITE setFlightSpeed NOTIFY viewChanged)
    Q_PROPERTY(double wireBoldness READ wireBoldness WRITE setWireBoldness NOTIFY viewChanged)
    Q_PROPERTY(bool showAdjGhosts READ showAdjGhosts WRITE setShowAdjGhosts NOTIFY viewChanged)
    Q_PROPERTY(bool fullStack READ fullStack WRITE setFullStack NOTIFY viewChanged)
    Q_PROPERTY(double stackGap READ stackGap WRITE setStackGap NOTIFY viewChanged)
    Q_PROPERTY(bool showRibbon READ showRibbon WRITE setShowRibbon NOTIFY viewChanged)
    Q_PROPERTY(bool showOrbit READ showOrbit WRITE setShowOrbit NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool showDomainLabels READ showDomainLabels WRITE setShowDomainLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showPeakLabels READ showPeakLabels WRITE setShowPeakLabels NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool liveFollow READ liveFollow WRITE setLiveFollow NOTIFY flightChanged)
    Q_PROPERTY(bool loopPlayback READ loopPlayback WRITE setLoopPlayback NOTIFY viewChanged)

    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY flightChanged)
    Q_PROPERTY(bool playingOrbit READ playingOrbit NOTIFY flightChanged)
    Q_PROPERTY(bool sweepingLayers READ sweepingLayers NOTIFY flightChanged)
    Q_PROPERTY(double playT READ playT WRITE setPlayT NOTIFY flightChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY flightChanged)
    Q_PROPERTY(QString hudTitle READ hudTitle NOTIFY flightChanged)
    Q_PROPERTY(QString stepLabel READ stepLabel NOTIFY flightChanged)
    Q_PROPERTY(QVariantList topConcepts READ topConcepts NOTIFY flightChanged)
    Q_PROPERTY(QVariantList flightTokens READ flightTokens NOTIFY flightTokensChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(QVariantList hoverConcepts READ hoverConcepts NOTIFY hoverChanged)
    Q_PROPERTY(int hoveredConceptId READ hoveredConceptId WRITE setHoveredConceptId NOTIFY hoverChanged)

    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)
    Q_PROPERTY(int pinnedConceptId READ pinnedConceptId WRITE setPinnedConceptId NOTIFY viewChanged)

    // Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer
    Q_PROPERTY(QVariantList extractedMatches READ extractedMatches NOTIFY sculptChanged)
    Q_PROPERTY(QVariantList sculptPins READ sculptPins NOTIFY sculptPinsChanged)
    Q_PROPERTY(int lockedPinCount READ lockedPinCount NOTIFY sculptChanged)
    Q_PROPERTY(QString sculptMode READ sculptMode WRITE setSculptMode NOTIFY sculptChanged)
    Q_PROPERTY(bool extractBusy READ extractBusy NOTIFY sculptChanged)
    Q_PROPERTY(bool branchBusy READ branchBusy NOTIFY sculptChanged)
    Q_PROPERTY(bool hasGhostFork READ hasGhostFork NOTIFY sculptChanged)
    Q_PROPERTY(QString sculptStatus READ sculptStatus NOTIFY sculptChanged)

    // Loom Single-Chain Flight Import ("Move to Autobrane")
    Q_PROPERTY(bool hasLoomChain READ hasLoomChain NOTIFY loomChainChanged)
    Q_PROPERTY(QString loomSessionId READ loomSessionId NOTIFY loomChainChanged)
    Q_PROPERTY(QString loomNodeId READ loomNodeId NOTIFY loomChainChanged)
    Q_PROPERTY(QString loomChainSummary READ loomChainSummary NOTIFY loomChainChanged)
    Q_PROPERTY(QVariantList loomChainSegments READ loomChainSegments NOTIFY loomChainChanged)
    Q_PROPERTY(int activeLoomSegmentIdx READ activeLoomSegmentIdx NOTIFY flightChanged)

    // Thought Chain 3D Causal Arc Overlay ("Send to Autobrane")
    Q_PROPERTY(bool hasCausalOverlay READ hasCausalOverlay NOTIFY causalOverlayChanged)
    Q_PROPERTY(int causalEdgeCount READ causalEdgeCount NOTIFY causalOverlayChanged)
    Q_PROPERTY(QString causalOverlaySummary READ causalOverlaySummary NOTIFY causalOverlayChanged)

    // Whole-Field Concept Scan & Interactive Click-to-Mine (/v1/autobrane/super_selfie)
    Q_PROPERTY(bool superSelfieBusy READ superSelfieBusy NOTIFY superSelfieChanged)
    Q_PROPERTY(QString superSelfieStatus READ superSelfieStatus NOTIFY superSelfieChanged)
    Q_PROPERTY(bool showSuperSelfieLabels READ showSuperSelfieLabels WRITE setShowSuperSelfieLabels NOTIFY superSelfieChanged)
    Q_PROPERTY(QVariantList superSelfieResults READ superSelfieResults NOTIFY superSelfieChanged)
    Q_PROPERTY(bool clickToMine READ clickToMine WRITE setClickToMine NOTIFY superSelfieChanged)
    Q_PROPERTY(QString clickMineMode READ clickMineMode WRITE setClickMineMode NOTIFY superSelfieChanged)

    // Live Sparse Top-K SAE Encoder & Exact Decoder Feature Steering
    Q_PROPERTY(bool hasSaeEncoder READ hasSaeEncoder NOTIFY packChanged)
    Q_PROPERTY(bool useLiveSae READ useLiveSae WRITE setUseLiveSae NOTIFY viewChanged)
    Q_PROPERTY(int saeTopK READ saeTopK NOTIFY packChanged)
    Q_PROPERTY(int saeApexLayer READ saeApexLayer NOTIFY packChanged)
    Q_PROPERTY(QString saeStatus READ saeStatus NOTIFY packChanged)

    // Atlas Source Mode Switching (Native SAE vs 10k Wiki FHK)
    Q_PROPERTY(bool isNativeSaePack READ isNativeSaePack NOTIFY packChanged)
    Q_PROPERTY(bool hasSaePack READ hasSaePack NOTIFY packChanged)
    Q_PROPERTY(bool hasWikiPack READ hasWikiPack NOTIFY packChanged)
    Q_PROPERTY(QString saePackPath READ saePackPath NOTIFY packChanged)
    Q_PROPERTY(QString wikiPackPath READ wikiPackPath NOTIFY packChanged)

public:
    static constexpr int kMaxTaps = 64;
    static constexpr int kTileLon = 64;   // == kCoarseLon
    static constexpr int kTileLat = 32;   // == kCoarseLat

    // Lightweight per-tap 2D snapshot used by StrandBraneTile (Strands 3xN grid view).
    struct TapTile {
        bool valid = false;
        bool live = false;
        QString label;
        QString tokenText;
        float outOfBrane = -1.f;
        std::vector<float> coarse;    // [kTileLon * kTileLat], row-major, lat ascending
        std::vector<int> topIds;
        std::vector<float> topSims;
        std::vector<QPointF> topLoc;  // normalized (lon, lat) in [-1, 1]
        QStringList topNames;
    };
    TapTile buildTapTile(int tapIdx, int nTop = 4) const;

    explicit AutobraneFlightItem(QQuickItem *parent = nullptr);
    ~AutobraneFlightItem() override;

    void paint(QPainter *painter) override;

#ifndef DIRECT_XENOBRANE_SOURCE
    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);
#endif

    QString modelKey() const { return m_modelKey; }
    void setModelKey(const QString &key);

    QString packPath() const { return m_packPath; }
    void setPackPath(const QString &path);

    bool acceptLiveTaps() const { return m_acceptLiveTaps; }
    void setAcceptLiveTaps(bool v);

    QStringList fallbackTapLabels() const { return m_fallbackTapLabels; }
    void setFallbackTapLabels(const QStringList &labels);

    QString apiBaseUrl() const { return m_apiBaseUrl; }
    void setApiBaseUrl(const QString &url);

    QString decodeEndpoint() const { return m_decodeEndpoint; }
    void setDecodeEndpoint(const QString &url);

    bool selfIeEnabled() const { return m_selfIeEnabled; }
    void setSelfIeEnabled(bool v);

    bool modelLoaded() const { return m_modelLoaded; }
    void setModelLoaded(bool v);

    bool generationBusy() const { return m_generationBusy; }
    void setGenerationBusy(bool v);

    bool suspendRender() const { return m_suspendRender; }
    void setSuspendRender(bool v);

    bool peakDecodeBusy() const { return m_peakReply != nullptr; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor secondaryColor() const { return m_secondary; }
    void setSecondaryColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    bool loaded() const { return m_pack != nullptr && !m_isPreviewAtlas; }
    bool isPreviewAtlas() const { return m_isPreviewAtlas; }
    bool hasPreviewSteps() const { return m_hasPreviewSteps; }
    bool isLiveFit() const;
    int numTaps() const;
    int conceptCount() const;
    int packKDim() const;
    double meanLayoutFidelity() const;
    double meanMatingHonesty() const;
    bool hasMatingHonesty() const;
    QString braneKind() const;
    double liveOutOfBrane() const { return m_liveOutOfBrane; }
    bool showFidelityOverlay() const { return m_showFidelityOverlay; }
    void setShowFidelityOverlay(bool v);
    bool showMatingOverlay() const { return m_showMatingOverlay; }
    void setShowMatingOverlay(bool v);

    bool showControlFlow() const { return m_showControlFlow; }
    void setShowControlFlow(bool v);
    double controlFlowScale() const { return m_controlFlowScale; }
    void setControlFlowScale(double v);
    QString controlBraneName() const { return m_controlBraneName; }
    int controlFlowArrowCount() const { return static_cast<int>(m_controlFlowArrows.size()); }
    QStringList tapLabels() const;
    QString famTag() const;
    QString modeText() const;
    QString statusText() const { return m_statusText; }
    QString probeCosSummary() const;

    bool wrapGlobe() const { return m_wrapTarget > 0.5; }
    void setWrapGlobe(bool v);

    double depthT() const { return m_depthT; }
    void setDepthT(double v);

    double emaBeta() const { return m_emaBeta; }
    void setEmaBeta(double v);

    double temporalSmoothing() const { return m_temporalSmoothing; }
    void setTemporalSmoothing(double v);
    bool isMembraneMorphing() const {
        return m_membraneMorphing || m_liveWindowActive ||
               (m_liveFrameDirty && m_liveFollow && !m_playingFlight);
    }
    const std::vector<float> &displayTerrain() const { return m_curZAct; }

    double fmriSharpness() const { return m_fmriSharpness; }
    void setFmriSharpness(double v);

    double flightSpeed() const { return m_flightSpeed; }
    void setFlightSpeed(double v);

    double wireBoldness() const { return m_wireBoldness; }
    void setWireBoldness(double v);

    bool showAdjGhosts() const { return m_showAdjGhosts; }
    void setShowAdjGhosts(bool v);

    bool fullStack() const { return m_fullStack; }
    void setFullStack(bool v);

    double stackGap() const { return m_stackGap; }
    void setStackGap(double v);

    bool showRibbon() const { return m_showRibbon; }
    void setShowRibbon(bool v);

    bool showOrbit() const { return m_showOrbit; }
    void setShowOrbit(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showDomainLabels() const { return m_showDomainLabels; }
    void setShowDomainLabels(bool v);

    bool showPeakLabels() const { return m_showPeakLabels; }
    void setShowPeakLabels(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool liveFollow() const { return m_liveFollow; }
    void setLiveFollow(bool v);

    bool loopPlayback() const { return m_loopPlayback; }
    void setLoopPlayback(bool v);

    bool playingFlight() const { return m_playingFlight; }
    bool playingOrbit() const { return m_playingOrbit; }
    bool sweepingLayers() const { return m_sweepingLayers; }
    double playT() const { return m_playT; }
    void setPlayT(double v);

    int tokenCount() const { return static_cast<int>(m_steps.size()); }
    QString hudTitle() const { return m_hudTitle; }
    QString stepLabel() const { return m_stepLabel; }
    QVariantList topConcepts() const { return m_topConcepts; }
    QVariantList flightTokens() const { return m_flightTokens; }
    QString hoverText() const { return m_hoverText; }
    QVariantList hoverConcepts() const { return m_hoverConcepts; }
    int hoveredConceptId() const { return m_sidebarHoverId; }
    void setHoveredConceptId(int conceptId);

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &query);
    QVariantList searchResults() const { return m_searchResults; }
    int pinnedConceptId() const { return m_pinnedConceptId; }
    void setPinnedConceptId(int conceptId);

    QVariantList extractedMatches() const { return m_extractedMatches; }
    QVariantList sculptPins() const;
    int lockedPinCount() const;
    QString sculptMode() const { return m_sculptMode; }
    void setSculptMode(const QString &mode);
    bool extractBusy() const { return m_extractReply != nullptr; }
    bool branchBusy() const { return m_branchReply != nullptr; }
    bool hasGhostFork() const { return !m_ghostRibbon.empty() && m_branchStepIdx >= 0; }
    QString sculptStatus() const { return m_sculptStatus; }

    bool hasLoomChain() const { return !m_loomChainSegments.isEmpty() && !m_steps.empty(); }
    QString loomSessionId() const { return m_loomSessionId; }
    QString loomNodeId() const { return m_loomNodeId; }
    QString loomChainSummary() const { return m_loomChainSummary; }
    QVariantList loomChainSegments() const { return m_loomChainSegments; }
    int activeLoomSegmentIdx() const;

    bool hasCausalOverlay() const { return !m_causalNodes.empty(); }
    int causalEdgeCount() const { return static_cast<int>(m_causalEdges.size()); }
    QString causalOverlaySummary() const { return m_causalOverlaySummary; }

    Q_INVOKABLE void reloadPack();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void stepDepth(double delta);
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void togglePlayOrbit();
    Q_INVOKABLE void toggleSweepLayers();
    Q_INVOKABLE void jumpToToken(int idx);
    Q_INVOKABLE void clearFlight();
    Q_INVOKABLE void clearSearch();

    // Concept Sculpting, Global Excitation/Ablation Locking & Counterfactual Branching
    Q_INVOKABLE void extractConceptQuery(const QString &queryText);
    Q_INVOKABLE void addSculptPinFromConcept(int conceptId, double initialStrength = 1.0);
    Q_INVOKABLE void addSculptPinFromExtracted(double initialStrength = 1.0);
    Q_INVOKABLE void setSculptPinStrength(const QString &pinId, double strength, bool commitLock = true);
    Q_INVOKABLE void toggleSculptPinLock(const QString &pinId);
    Q_INVOKABLE void locateSculptPin(const QString &pinId);
    Q_INVOKABLE void removeSculptPin(const QString &pinId);
    Q_INVOKABLE void clearSculptPins();
    Q_INVOKABLE void clearGhostFork();
    Q_INVOKABLE void runBranchFromCurrentToken();
    Q_INVOKABLE void ingestServerSculptLocks(const QVariantList &locks);
    Q_INVOKABLE void refreshSculptLocksFromServer();
    Q_INVOKABLE bool ingestLoomChainFlight(const QVariantMap &meta, const QByteArray &bf16Taps);
    Q_INVOKABLE void clearLoomChain();
    Q_INVOKABLE void setThoughtChainOverlay(const QVariantMap &chainResult);
    Q_INVOKABLE void clearThoughtChainOverlay();
    Q_INVOKABLE void jumpToModelLayer(int modelLayer);
    Q_INVOKABLE bool loadControlBraneFlowFile(const QString &path);
    Q_INVOKABLE void clearControlBraneFlow();

    // Whole-Field Concept Scan & Click-to-Mine (atlas-free batched concept extraction across brane positions)
    bool superSelfieBusy() const { return m_superSelfieReply != nullptr; }
    QString superSelfieStatus() const { return m_superSelfieStatus; }
    bool showSuperSelfieLabels() const { return m_showSuperSelfieLabels; }
    void setShowSuperSelfieLabels(bool v);
    QVariantList superSelfieResults() const { return m_superSelfieResults; }
    bool clickToMine() const { return m_clickToMine; }
    void setClickToMine(bool v);
    QString clickMineMode() const { return m_clickMineMode; }
    void setClickMineMode(const QString &mode);
    Q_INVOKABLE void runSuperSelfieFieldScan(const QString &mode = QStringLiteral("simd"),
                                             int numPoints = 64, bool activePeakOnly = true);
    Q_INVOKABLE void mineAtLonLat(float lon, float lat, const QString &mode = QStringLiteral("simd"));
    Q_INVOKABLE void clearSuperSelfieField();

    // Live Sparse Top-K SAE Encoder & Exact Decoder Steering
    bool hasSaeEncoder() const { return m_sae != nullptr; }
    bool useLiveSae() const { return m_useLiveSae && m_sae != nullptr; }
    void setUseLiveSae(bool v);
    int saeTopK() const;
    int saeApexLayer() const;
    QString saeStatus() const { return m_saeStatus; }

    // Atlas Source Mode Switching (Native SAE vs 10k Wiki FHK)
    bool isNativeSaePack() const;
    bool hasSaePack() const { return !m_saePackPath.isEmpty(); }
    bool hasWikiPack() const { return !m_wikiPackPath.isEmpty(); }
    QString saePackPath() const { return m_saePackPath; }
    QString wikiPackPath() const { return m_wikiPackPath; }

    // Individual Concept Viewer, 3D Live Mapper-Reeb & Thick Brane bridge helpers
    ConceptSpaceSnapshot buildConceptSnapshot() const;
    std::vector<LiveMapperToken> extractLiveMapperTrajectory(int tapIdx = -1, int maxTokens = 256) const;
    ThickBraneSnapshot extractThickBraneSnapshot(int tapIdx = -1, int maxTokens = 64) const;
    AttractorFlowData extractAttractorFlowData(int tapIdx = -1);
    bool projectUnitHToBraneLonLat(const float *dirH, int hDim, int tapIdx,
                                   float &outLon, float &outLat, float &outOob,
                                   QString &outNearestConcept) const;
    std::vector<float> projectResidualToK(const float *hF32, int hDim, int tapIdx) const;
    std::vector<float> liftKBatchToResiduals(const std::vector<float> &zBatch, int count,
                                             int tapIdx = -1, int *outHiddenDim = nullptr);
    std::vector<float> exactSaeDecoderVec(int conceptId) const;

public slots:
    // Direct ingestion slot for live multi-depth taps [numTaps * H] FP32
    void ingestLiveTap(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                       int tokenId, const QString &tokText, int pos,
                       bool inThinking, bool isPrefill);

signals:
#ifndef DIRECT_XENOBRANE_SOURCE
    void sourceChanged();
#endif
    void modelKeyChanged();
    void packPathChanged();
    void apiBaseUrlChanged();
    void decodeEndpointChanged();
    void accentColorChanged();
    void packChanged();
    void viewChanged();
    void displayChanged();
    void frameChanged();
    void flightChanged();
    void flightTokensChanged();
    void hoverChanged();
    void searchChanged();
    void sculptChanged();
    void sculptPinsChanged();
    void sculptPinStrengthChanged(const QString &pinId, double strength);
    void loomChainChanged();
    void causalOverlayChanged();
    void superSelfieChanged();
    void liveMapperStepArrived(int stepIdx, bool isReset);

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
    static constexpr int kNLon = 120;
    static constexpr int kNLat = 60;
    static constexpr int kNGrid = kNLon * kNLat;
    static constexpr int kCoarseLon = 64;
    static constexpr int kCoarseLat = 32;
    static constexpr int kCoarseGrid = kCoarseLon * kCoarseLat;
    static constexpr int kWLon = 40;
    static constexpr int kWLat = 20;
    static constexpr int kMaxSteps = 2048;

    struct DomainMeta {
        QString name;
        QColor color;
        float lon = 0.f;
        float lat = 0.f;
    };

    struct ConceptMeta {
        QString name;
        QString fullName;
        QString prompt;
        QString domain;
        int domainIdx = -1;
        bool isXeno = false;
    };

    struct XenoPack {
        int numConcepts = 0;
        int kDim = 64;
        int numTaps = 8;
        int hiddenDim = 6656;
        bool isLiveFit = false;
        QString famTag;
        QString modeText;
        std::vector<int> tapBlocks;       // [numTaps]
        std::vector<float> probeCos;      // [numTaps]
        QStringList tapLabels;            // [numTaps]
        std::vector<DomainMeta> domains;  // [D]

        std::vector<ConceptMeta> concepts;
        std::vector<float> lon;             // [C]
        std::vector<float> lat;             // [C]
        std::vector<float> canopyH;         // [C]
        std::vector<float> layoutFidelity;  // [C] optional per-concept 15-NN layout fidelity [0..1]
        float meanLayoutFidelity = -1.f;
        bool hasLayoutFidelity = false;
        QString braneKind = QStringLiteral("static_anchor");
        std::vector<float> matingHonesty;   // [C] optional label-free Mating Honesty [0..1]
        std::vector<float> antiEchoLift;    // [C] optional 1 - cos(define, op)
        std::vector<float> sheafGluing;     // [C] optional cos(sheaf_pred_op, op)
        std::vector<float> opXenoAlignment; // [C] optional LOFO operational alignment
        std::vector<float> sheafGhostLon;   // [C] optional Sheaf-predicted ghost lon
        std::vector<float> sheafGhostLat;   // [C] optional Sheaf-predicted ghost lat
        float meanMatingHonesty = -1.f;
        bool hasMatingHonesty = false;
        bool hasSheafGhosts = false;
        std::vector<float> cU3;             // [C * 3]
        std::vector<float> uXeno;           // [C * K]
        std::vector<float> muX;             // [numTaps * H]
        std::vector<float> wPk;             // [numTaps * H * K]
        std::vector<float> muT;             // [numTaps * K]
    };

    struct FlightStep {
        int seq = 0;
        int tokenId = -1;
        QString tokText;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
        int segmentIdx = -1;
        QString segmentNodeId;
        QString segmentOp;
        QString segmentLabel;
        bool isSegmentStart = false;
        std::vector<std::vector<float>> rawZ;           // [numTaps][kDim]
        std::vector<std::vector<float>> emaZ;           // [numTaps][kDim]
        std::vector<float> outOfBrane;                  // [numTaps] ||h_perp|| / ||h_c|| in [0..1], <0 if n/a
        std::vector<std::array<float, 3>> pos3;         // [numTaps]
        std::vector<std::vector<std::uint16_t>> rawH16; // [numTaps][H] unit-normed native residual (FP16)
        std::vector<float> rawHNorm;                    // [numTaps] original L2 norm of native residual
        int saeCacheTap = -1;
        std::uint64_t saeCacheGen = 0;
        bool saeCacheReady = false;
        std::vector<std::pair<int, float>> saeTopCache; // cached Top-K (featIdx, rawAct) for pop-free 60 FPS blend
    };

    struct PeakDecodeEntry {
        QString conceptText;
        QString raw;
        QString errorMsg;
        double latencyMs = 0.0;
        qint64 attemptMs = 0;
        bool isSubPeak = false;
        bool isBridged = false;
        bool pending = false;
        bool busy = false;
        bool unloaded = false;
        bool failed = false;
    };

    struct GhostLayer {
        int layerIdx = -1;
        float yOff = 0.f;
        float hScale = 0.68f;
        int r = 56;
        int g = 163;
        int b = 255;
        int alpha = 140;
        QString label;
        std::vector<float> coarse;  // [kCoarseGrid]
    };

    struct LocalSpikeHit {
        int conceptId = -1;
        float cosVal = 0.f;
        float score = 0.f;
        float height = 0.f;
    };

    struct LayerTagHit {
        QRectF rect;
        int layerIdx = -1;
    };

    struct SculptPin {
        QString id;
        QString label;
        QString origin = QStringLiteral("local");
        int conceptId = -1;
        int layerStart = 0;
        int layerEnd = -1;
        float lon = 0.f;
        float lat = 0.f;
        QColor color{"#38a3ff"};
        float strength = 1.0f;
        bool locked = false;
        bool directionalAblate = false;
        bool hasNativeVec = false;
        std::vector<float> zVec;       // [kDim]
        std::vector<float> steerVec;   // [H] zero-centered contrastive direction
        // Screen-space 3D handle hit geometry (updated during paint)
        QPointF baseScr;
        QPointF handleScr;
        QRectF pillRect;
        bool handleVisible = false;
    };

    struct CausalNode {
        QString id;
        QString label;
        QString kind;        // "verbal" | "xi_atom" | "output"
        int pos = 0;
        int peakLayer = 0;
        bool hasBranePos = false;
        float braneLon = 0.f;
        float braneLat = 0.f;
        QString braneTopConcept;
        float outputDeltaLogp = 0.f;
    };

    struct CausalEdge {
        QString srcId;
        QString dstId;
        int srcIdx = -1;
        int dstIdx = -1;
        float causalEffect = 0.f;
        float controlEffect = 0.f;
        bool clearsControl = false;
    };

    void initUnitGrids();
    void buildPreviewAtlas();
    void loadPackFile();
    void ensureKernel(float deg);
    void evalCoarseField(const std::vector<float> &weights, std::vector<float> &outCoarse) const;
    void sampleZ(double tVal, double lVal, std::vector<float> &outZ) const;
    void sampleLiveBurstZ(int tStart, int tEnd, double lVal, std::vector<float> &outZ) const;
    void evalZToCoarse(const float *z, int kDim, std::vector<float> &outCoarse, bool captureTop10);
    void rebuildCanopyGrid();
    void rebuildFidelityGrid();
    void rebuildMatingGrid();
    void adaptPreviewPackForLive(int numTapsIn, int hiddenDim);
    void rebuildAllEma();
    void computeAttractorFromZ(const float *z, int kDim, float out3[3]) const;
    void syncFrame(bool forceUi, bool snapImmediate = false);
    void resetMembraneSmoothing();
    void snapMembraneToTarget();
    bool stepMembraneSmoothing(double dt);
    float sampleGrid(const std::vector<float> &grid, float lonN, float latN) const;
    float sampleCoarseGrid(const std::vector<float> &grid, float lonN, float latN) const;
    void tickAnimation();
    void rebuildTokenList();
    void refreshSearchResults();
    void updateSurfaceHover(bool triggerRepaint = true);
    void ensureTapPinv(int tapIdx);
    void rebuildControlFlowField();
    int semanticAnchorTap() const;
    void clearPeakDecodeState();
    bool isHoverSubPeak(int primaryId, const std::vector<LocalSpikeHit> &cluster, float localSpikeH) const;
    QString makePeakDecodeKey(int stepIdx, int dIdx, int primaryId, bool isSubPeak) const;
    std::vector<float> buildPeakResidualVector(int stepIdx, int dIdx, bool isSubPeak,
                                               const std::vector<LocalSpikeHit> &cluster,
                                               bool *outBridged = nullptr);
    void schedulePeakDecode(int stepIdx, int dIdx, int primaryId, float localSpikeH,
                            const std::vector<LocalSpikeHit> &cluster, bool immediate);
    void firePeakDecodeNow();
    void refreshHoverTextFromPeakCache();
    void drawFocusInspectorCard(QPainter *painter, int W, int H, const QPointF &anchorPt,
                                int primaryId, const std::vector<LocalSpikeHit> &cluster,
                                float localSpikeH, bool fromCanvas);

    // Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch helpers
    void projectTapsIntoStep(const float *tapsNxH, int numTapsIn, int hiddenDim, FlightStep &step);
    void flushDeferredTaps(int budgetMs);
    QString resolvedApiBaseUrl() const;
    std::vector<float> buildContrastiveVecFromZ(const float *z, int kDim);
    QJsonObject serializeSculptPinJson(const SculptPin &pin) const;
    void syncSculptLocksToServer(bool forceClear = false);
    int hitTestSculptHandle(const QPointF &pos) const;
    void drawSculptHandles(QPainter *painter, int W, int H, float wEase);
    void drawCausalOverlay(QPainter *painter, int W, int H, float wEase) const;

    // 3D math & fast z-buffered rasterizer helpers
    void mapWorldPos(float lonN, float latN, float h, float yOff, float hScale, float wAmt,
                     float &wx, float &wy, float &wz) const;
    void rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const;
    bool projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                   float &sx, float &sy, float &zDepth) const;
    void rasterizeTerrain(int W, int H, float wEase);
    void rasterizeWireMesh(const std::vector<float> &coarseGrid, float yOff, float hScale,
                           int cr, int cg, int cb, int baseAlpha, float widthScale,
                           bool xRayWhenOccluded, float zBias, int W, int H, float wEase);

#ifndef DIRECT_XENOBRANE_SOURCE
    QPointer<TapScopeItem> m_source;
#endif
    QString m_modelKey;
    QString m_packPath;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_decodeEndpoint = QStringLiteral("http://127.0.0.1:8010/v1/autobrane/decode_peak");
    bool m_selfIeEnabled = true;
    bool m_modelLoaded = true;
    QColor m_accent = QColor("#0866FF");
    QColor m_secondary = QColor("#7CC4FF");
    QColor m_bgColor = QColor("#DAD9D2");
    QString m_statusText = "No Autobrane pack loaded — select a model pack or build one from the Xenobrane tab";

    std::shared_ptr<const XenoPack> m_pack;
    bool m_isPreviewAtlas = false;
    bool m_hasPreviewSteps = false;
    bool m_acceptLiveTaps = true;
    QStringList m_fallbackTapLabels;
    std::vector<float> m_vGridCoarse;  // [kCoarseGrid * 3]

    // Sparse Gaussian splat table (concept -> coarse 64x32 cells) for 60 FPS even at C=10,000
    std::vector<int> m_kernOff;    // [C + 1]
    std::vector<int> m_kernCell;
    std::vector<float> m_kernW;
    std::vector<float> m_kernDen;  // [kCoarseGrid]
    float m_kernSig = -1.f;

    std::vector<float> m_coarseCan;  // [kCoarseGrid]
    std::vector<float> m_coarseAct;  // [kCoarseGrid]
    std::vector<float> m_targetCoarseAct;  // [kCoarseGrid] target field for continuous membrane morphing
    std::vector<float> m_coarseFid;     // [kCoarseGrid]
    std::vector<float> m_coarseMating;  // [kCoarseGrid]
    std::vector<float> m_curZCan;       // [kNGrid]
    std::vector<float> m_curZAct;       // [kNGrid]
    std::vector<float> m_curZFid;       // [kNGrid]
    std::vector<float> m_curZMating;    // [kNGrid]
    std::vector<float> m_curRes;     // [C]
    std::vector<float> m_rawSims;    // [C] (active layer cosines)
    std::vector<float> m_tmpSims;    // [C] (scratch buffer for ghost layers)
    std::vector<GhostLayer> m_activeGhosts;
    std::vector<GhostLayer> m_targetGhosts;

    struct DeferredTap {
        std::vector<float> tapsNxH;
        int numTapsIn = 0;
        int hiddenDim = 0;
        int tokenId = -1;
        QString tokText;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
    };
    std::deque<DeferredTap> m_deferredTaps;
    std::deque<FlightStep> m_steps;
    int m_nextStepSeq = 1;
    std::uint64_t m_flightGen = 1;
    int m_lastIngestedPos = -1;
    std::vector<int> m_attrLandmarks;           // <=512 stratified concept indices for fast ribbon attractor
    std::vector<std::vector<float>> m_tapPinv;  // [numTaps][kDim * H] lazy ridge pseudoinverse W_PK^+
    bool m_generationBusy = false;
    bool m_suspendRender = false;
    bool m_liveFrameDirty = false;
    bool m_tokenListDirty = false;
    QElapsedTimer m_lastFrameSyncTimer;
    QElapsedTimer m_lastTokenListTimer;
    std::array<float, 3> m_curBeaconU3{1.f, 0.f, 0.f};
    std::array<float, 3> m_targetBeaconU3{1.f, 0.f, 0.f};
    std::vector<int> m_top10;
    std::vector<LayerTagHit> m_layerTagHits;

    // Visual & playback parameters (Flat Brane default, Auto-Rotate OFF default, Full Cortical Stack ON)
    double m_wrapTarget = 0.0;
    double m_wrapAmt = 0.0;
    double m_depthT = 2.0;        // Default conceptual apex layer (D2)
    double m_emaBeta = 0.55;
    double m_temporalSmoothing = 0.45;  // Continuous brane deformation smoothing [0.0..1.0]
    enum class SmoothProfile { Live, Playback, Jump };
    SmoothProfile m_smoothProfile = SmoothProfile::Playback;
    int m_lastLiveRenderedSeq = -1;
    int m_liveBurstCount = 1;
    bool m_liveWindowActive = false;
    bool m_smoothValid = false;
    bool m_membraneMorphing = false;
    double m_fmriSharpness = 8.5; // degrees (3..24)
    double m_flightSpeed = 1.0;
    double m_wireBoldness = 1.0;
    bool m_showAdjGhosts = true;
    bool m_fullStack = true;
    double m_stackGap = 0.48;     // 0.08..0.72
    bool m_showRibbon = true;
    bool m_showOrbit = true;
    bool m_showWire = true;
    bool m_showDomainLabels = false;
    bool m_showPeakLabels = false;
    bool m_showFidelityOverlay = false;
    bool m_showMatingOverlay = false;
    bool m_showControlFlow = false;
    double m_controlFlowScale = 0.45;
    QString m_controlBraneName;
    struct ControlFlowLayerData {
        int layer = -1;
        int rank = 0;
        bool nonlinear = false;
        bool hasGate = false;
        float gateB = 0.f;
        std::vector<float> M1k;  // [rank * K]
        std::vector<float> M2k;  // [K * rank]
        std::vector<float> ck;   // [rank]
        std::vector<float> dk;   // [K]
        std::vector<float> wgk;  // [K]
    };
    struct ControlFlowArrow {
        float lon = 0.f;
        float lat = 0.f;
        float dLon = 0.f;
        float dLat = 0.f;
        float mag = 0.f;
        float gate = 1.f;
    };
    std::vector<ControlFlowLayerData> m_controlFlowLayers;
    std::vector<ControlFlowArrow> m_controlFlowArrows;
    int m_controlFlowTapIdx = -1;
    bool m_autoSpin = false;
    bool m_liveFollow = true;
    bool m_loopPlayback = true;
    bool m_playingFlight = false;
    bool m_playingOrbit = false;
    bool m_sweepingLayers = false;
    double m_sweepDir = 1.0;
    double m_playT = 0.0;

    // Live concept search & pin state
    QString m_searchQuery;
    QVariantList m_searchResults;
    int m_pinnedConceptId = -1;

    // Camera & mouse interaction state (Panoramic Flat Cortical Stack framing)
    double m_yaw = -0.20;
    double m_pitch = 0.30;
    double m_zoom = 0.90;
    bool m_dragging = false;
    bool m_rightDragging = false;
    bool m_dragMoved = false;
    QPointF m_pressPos;
    QPointF m_lastMouse;

    // Framebuffer, cached backdrop, Z-buffer & active-brane surface pick buffer
    QImage m_fb;
    std::vector<std::uint32_t> m_backdrop;
    std::vector<float> m_zbuf;
    std::vector<float> m_pickLon;
    std::vector<float> m_pickLat;
    std::vector<std::uint8_t> m_pickValid;
    double m_animSec = 0.0;
    bool m_fbDirty = true;
    bool m_canopyDirty = true;
    bool m_fidelityDirty = true;
    bool m_matingDirty = true;
    double m_liveOutOfBrane = -1.0;

    // Active-brane hover-to-focus state
    bool m_hoverActive = false;
    bool m_hoverSurfaceValid = false;
    float m_hoverLon = 0.f;
    float m_hoverLat = 0.f;
    float m_hoverH = 0.f;
    int m_hoveredLayerTag = -1;
    int m_sidebarHoverId = -1;
    std::vector<LocalSpikeHit> m_hoverSpikes;
    QVariantList m_hoverConcepts;
    QString m_hoverText;
    QPointF m_hoverPos{-1.0, -1.0};

    // Exposed UI readouts
    QString m_hudTitle = "Autobrane Cortical Brane Stack · Idle (Send a prompt or load pack)";
    QString m_stepLabel = "Idle";
    QVariantList m_topConcepts;
    QVariantList m_flightTokens;

    // Localized Patchscopes / SelfIE peak decoding state (non-blocking hover dwell + cache)
    static constexpr float kSelfIeSpikeThreshold = 0.35f;
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_peakReply;
    QTimer m_peakDwellTimer;
    QHash<QString, PeakDecodeEntry> m_peakDecodeCache;
    QString m_activePeakKey;
    QString m_dwellTargetKey;
    QString m_inFlightPeakKey;
    int m_pendingPeakStep = -1;
    int m_pendingPeakDepth = 0;
    int m_pendingPeakPrimaryId = -1;
    bool m_pendingPeakSub = false;
    std::vector<LocalSpikeHit> m_pendingPeakCluster;

    // Interactive Concept Sculpting, Locked Excitations/Ablations & Counterfactual Branch-Steer
    static constexpr double kSculptMinStrength = -1.8;
    static constexpr double kSculptMaxStrength = 2.0;
    std::vector<SculptPin> m_sculptPins;
    int m_nextSculptId = 1;
    QString m_sculptMode = QStringLiteral("sustained");
    QString m_sculptStatus;
    bool m_sculptPreviewActive = false;
    int m_draggingPinIdx = -1;
    int m_hoveredPinIdx = -1;
    double m_dragPinStartStrength = 0.0;
    // Most recent free-form extracted concept (via POST /v1/xenobrane/extract)
    bool m_hasLastExtracted = false;
    QString m_lastExtractedLabel;
    float m_lastExtractedLon = 0.f;
    float m_lastExtractedLat = 0.f;
    std::vector<float> m_lastExtractedZ;
    std::vector<float> m_lastExtractedVec;
    QVariantList m_extractedMatches;
    // Counterfactual ghost fork trajectory
    int m_branchStepIdx = -1;
    QString m_branchSummary;
    std::vector<std::vector<std::array<float, 3>>> m_ghostRibbon;  // [origStepIdx][tapIdx] unit3
    // Async network replies for extract, sculpt_locks, and branch_steer
    QPointer<QNetworkReply> m_extractReply;
    QPointer<QNetworkReply> m_lockReply;
    QPointer<QNetworkReply> m_branchReply;

    // Imported Loom single-chain metadata (root -> selected branch)
    QString m_loomSessionId;
    QString m_loomNodeId;
    QString m_loomChainSummary;
    QVariantList m_loomChainSegments;

    // Thought Chain 3D Causal Arc Overlay
    std::vector<CausalNode> m_causalNodes;
    std::vector<CausalEdge> m_causalEdges;
    QString m_causalOverlaySummary;

    // Whole-Field Concept Scan & Click-to-Mine overlay pins (atlas-free model-native labels)
    struct SuperSelfieFieldPin {
        float lon = 0.f;
        float lat = 0.f;
        float height = 0.f;
        QString label;
        QString simdLabel;
        QString patchscopeLabel;
        float confidence = 0.f;
        int basinId = 0;
        bool isPeak = false;
        bool isUserMined = false;
    };
    std::vector<float> interpolateLonLatToK(float lon, float lat) const;
    void rebuildSuperSelfieResults();
    std::vector<SuperSelfieFieldPin> m_superSelfiePins;
    QVariantList m_superSelfieResults;
    QString m_superSelfieStatus;
    bool m_showSuperSelfieLabels = true;
    bool m_clickToMine = false;
    QString m_clickMineMode = QStringLiteral("simd");
    QPointer<QNetworkReply> m_superSelfieReply;

    struct SaeEncoderData {
        int M = 0;
        int H = 0;
        int topK = 48;
        int apexLayer = -1;
        int apexTapIdx = 0;
        float rmsScale = 1.f;
        std::vector<float> mean;                 // [H]
        std::vector<float> bPre;                 // [H]
        std::vector<float> bEnc;                 // [M]
        std::vector<std::uint16_t> wEncBf16;     // [M * H] row-major BF16
        std::vector<std::uint16_t> wDecBf16;     // [M * H] row-major unit-norm BF16
    };
    void loadSaeEncoderForPack();
    void discoverSiblingPacks();
    void encodeSaeResidualTopK(const float *hRaw, std::vector<std::pair<int, float>> &outTop) const;
    const std::vector<std::pair<int, float>> &ensureStepSaeTop(int stepIdx, int tapIdx);
    bool evalSaeBurstToCoarse(int tStart, int tEnd, int tapIdx, std::vector<float> &outCoarse);
    bool evalSaeSparseToCoarse(int t0, int t1, float ut, int tapIdx, std::vector<float> &outCoarse);
    std::shared_ptr<SaeEncoderData> m_sae;
    std::uint64_t m_saeGen = 0;
    bool m_useLiveSae = true;
    QString m_saeStatus;
    QString m_saePackPath;
    QString m_wikiPackPath;

    // Cached cross-layer cortical flow operator M[K*K], b[K] for Attractor Phase Portrait
    int m_layerFlowCacheTap = -1;
    std::vector<float> m_layerFlowCacheM;
    std::vector<float> m_layerFlowCacheB;

    QTimer m_timer;
};

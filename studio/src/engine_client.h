#pragma once

#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QObject>
#include <QPointer>
#include <QProcess>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

class EngineClient : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiBaseUrlChanged)
    Q_PROPERTY(QString tapSocketPath READ tapSocketPath WRITE setTapSocketPath NOTIFY tapSocketPathChanged)
    Q_PROPERTY(bool connected READ connected NOTIFY statusChanged)
    Q_PROPERTY(bool swapping READ swapping NOTIFY statusChanged)
    Q_PROPERTY(QString activeModel READ activeModel NOTIFY statusChanged)
    Q_PROPERTY(QString activeOperation READ activeOperation NOTIFY statusChanged)
    Q_PROPERTY(QString lastError READ lastError NOTIFY statusChanged)
    Q_PROPERTY(QVariantMap lastSwap READ lastSwap NOTIFY statusChanged)
    Q_PROPERTY(QVariantMap lastWatcherEvent READ lastWatcherEvent NOTIFY statusChanged)
    Q_PROPERTY(QVariantMap backends READ backends NOTIFY statusChanged)
    Q_PROPERTY(QStringList logs READ logs NOTIFY logsChanged)

    // Hardware-agnostic dynamic telemetry (populated exclusively from /v1/hardware & /status)
    Q_PROPERTY(QVariantList gpus READ gpus NOTIFY hardwareChanged)
    Q_PROPERTY(QString primaryGpuName READ primaryGpuName NOTIFY hardwareChanged)
    Q_PROPERTY(double primaryVramTotalMb READ primaryVramTotalMb NOTIFY hardwareChanged)
    Q_PROPERTY(double primaryVramFreeMb READ primaryVramFreeMb NOTIFY hardwareChanged)
    Q_PROPERTY(double primaryVramUsedMb READ primaryVramUsedMb NOTIFY hardwareChanged)
    Q_PROPERTY(bool hasSidecarGpu READ hasSidecarGpu NOTIFY hardwareChanged)
    Q_PROPERTY(QString sidecarGpuName READ sidecarGpuName NOTIFY hardwareChanged)
    Q_PROPERTY(double sidecarVramTotalMb READ sidecarVramTotalMb NOTIFY hardwareChanged)
    Q_PROPERTY(double sidecarVramFreeMb READ sidecarVramFreeMb NOTIFY hardwareChanged)
    Q_PROPERTY(double sidecarVramUsedMb READ sidecarVramUsedMb NOTIFY hardwareChanged)
    Q_PROPERTY(double hostRamTotalMb READ hostRamTotalMb NOTIFY hardwareChanged)
    Q_PROPERTY(double hostRamAvailMb READ hostRamAvailMb NOTIFY hardwareChanged)
    Q_PROPERTY(double hostRamUsedMb READ hostRamUsedMb NOTIFY hardwareChanged)
    Q_PROPERTY(int cpuThreads READ cpuThreads NOTIFY hardwareChanged)

    // Setup & NVFP4 packing
    Q_PROPERTY(QVariantList setupJobs READ setupJobs NOTIFY setupJobsChanged)

    // Server API Lifecycle & Continuous Decision-Mode Auto-Think
    Q_PROPERTY(bool serverBusy READ serverBusy NOTIFY serverControlChanged)
    Q_PROPERTY(bool startUnloaded READ startUnloaded WRITE setStartUnloaded NOTIFY serverConfigChanged)
    Q_PROPERTY(bool autoLoad READ autoLoad WRITE setAutoLoad NOTIFY serverConfigChanged)
    Q_PROPERTY(bool autoThink READ autoThink WRITE setAutoThink NOTIFY serverConfigChanged)
    Q_PROPERTY(QVariantMap autoThinkConfig READ autoThinkConfig NOTIFY serverConfigChanged)
    Q_PROPERTY(QVariantMap lastAutoThink READ lastAutoThink NOTIFY serverConfigChanged)
    Q_PROPERTY(bool dynTemp READ dynTemp WRITE setDynTemp NOTIFY serverConfigChanged)
    Q_PROPERTY(QVariantMap dynTempConfig READ dynTempConfig NOTIFY serverConfigChanged)
    Q_PROPERTY(bool decisionBusy READ decisionBusy NOTIFY decisionChanged)
    Q_PROPERTY(bool autoThinkProbeBusy READ autoThinkProbeBusy NOTIFY decisionChanged)
    Q_PROPERTY(QVariantMap decisionResult READ decisionResult NOTIFY decisionChanged)

    // Streaming Test-Inference
    Q_PROPERTY(bool chatBusy READ chatBusy NOTIFY chatChanged)
    Q_PROPERTY(QString chatModelId READ chatModelId NOTIFY chatChanged)
    Q_PROPERTY(QString chatReasoning READ chatReasoning NOTIFY chatChanged)
    Q_PROPERTY(QString chatContent READ chatContent NOTIFY chatChanged)
    Q_PROPERTY(QString chatStats READ chatStats NOTIFY chatChanged)

    // Live Server Readout & Per-Token Perplexity (/v1/live/snapshot)
    Q_PROPERTY(int liveRunId READ liveRunId NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString liveModelKey READ liveModelKey NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString liveModelId READ liveModelId NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString liveEndpoint READ liveEndpoint NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString livePromptPreview READ livePromptPreview NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString liveReasoning READ liveReasoning NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QString liveContent READ liveContent NOTIFY liveSnapshotChanged)
    Q_PROPERTY(int liveGeneratedTokens READ liveGeneratedTokens NOTIFY liveSnapshotChanged)
    Q_PROPERTY(double liveDecodeTps READ liveDecodeTps NOTIFY liveSnapshotChanged)
    Q_PROPERTY(bool liveFinished READ liveFinished NOTIFY liveSnapshotChanged)
    Q_PROPERTY(double liveMeanPpl READ liveMeanPpl NOTIFY liveSnapshotChanged)
    Q_PROPERTY(double liveMaxPpl READ liveMaxPpl NOTIFY liveSnapshotChanged)
    Q_PROPERTY(double liveLastPpl READ liveLastPpl NOTIFY liveSnapshotChanged)
    Q_PROPERTY(QVariantList liveTokenPpls READ liveTokenPpls NOTIFY liveSnapshotChanged)

    // Lens & Affect busy states
    Q_PROPERTY(bool logitLensBusy READ logitLensBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool jacobianLensBusy READ jacobianLensBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool jacobianCellReadsBusy READ jacobianCellReadsBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool jacobianRanksBusy READ jacobianRanksBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool swapBusy READ swapBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool raceBusy READ raceBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool thoughtChainBusy READ thoughtChainBusy NOTIFY lensBusyChanged)
    Q_PROPERTY(bool affectBusy READ affectBusy NOTIFY affectChanged)
    Q_PROPERTY(QVariantMap affectTriplet READ affectTriplet NOTIFY affectChanged)
    Q_PROPERTY(bool loopBreathBusy READ loopBreathBusy NOTIFY loopBreathChanged)
    Q_PROPERTY(QVariantMap lastBreathCalib READ lastBreathCalib NOTIFY loopBreathChanged)

    // First-class Per-Model Affect Lab Steering Bank & 3-Way Comparison Probe
    Q_PROPERTY(QVariantMap steeringByModel READ steeringByModel NOTIFY steeringChanged)
    Q_PROPERTY(QVariantMap steeringRunnersByModel READ steeringRunnersByModel NOTIFY steeringChanged)
    Q_PROPERTY(bool steeringBusy READ steeringBusy NOTIFY steeringChanged)
    Q_PROPERTY(QString steeringStatus READ steeringStatus NOTIFY steeringChanged)
    Q_PROPERTY(double steeringApplyMs READ steeringApplyMs NOTIFY steeringChanged)
    Q_PROPERTY(bool threeWayBusy READ threeWayBusy NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayNeg READ threeWayNeg NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayNeu READ threeWayNeu NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayPos READ threeWayPos NOTIFY threeWayChanged)

    // Native C++/CUDA Space Builder Jobs & Single-Model Autobrane Pack Builder
    Q_PROPERTY(QVariantList spaceJobs READ spaceJobs NOTIFY spaceJobsChanged)
    Q_PROPERTY(QVariantList autobraneJobs READ autobraneJobs NOTIFY autobraneJobsChanged)
    Q_PROPERTY(bool weightMineBusy READ weightMineBusy NOTIFY autobraneJobsChanged)
    Q_PROPERTY(int tapRecordedPackets READ tapRecordedPackets NOTIFY statusChanged)
    Q_PROPERTY(QString tapRecordedModel READ tapRecordedModel NOTIFY statusChanged)

    // Xenobrane studio
    Q_PROPERTY(QVariantList xenoBundles READ xenoBundles NOTIFY xenoChanged)
    Q_PROPERTY(QVariantList xenoBuildJobs READ xenoBuildJobs NOTIFY xenoChanged)
    Q_PROPERTY(bool xenoFlightBusy READ xenoFlightBusy NOTIFY xenoChanged)
    Q_PROPERTY(QVariantMap xenoFlightJob READ xenoFlightJob NOTIFY xenoChanged)
    Q_PROPERTY(bool xenoPortBusy READ xenoPortBusy NOTIFY xenoChanged)

    // Living Concept Library (xi)
    Q_PROPERTY(bool conceptLibraryBusy READ conceptLibraryBusy NOTIFY conceptLibraryBusyChanged)

    // Activation-Guided Loom (/v1/loom/*)
    Q_PROPERTY(bool loomBusy READ loomBusy NOTIFY loomBusyChanged)
    Q_PROPERTY(bool loomAutobraneBusy READ loomAutobraneBusy NOTIFY loomAutobraneBusyChanged)

    // Choir multi-self extension
    Q_PROPERTY(QVariantMap choirState READ choirState NOTIFY choirChanged)
    Q_PROPERTY(QVariantList choirCheckpoints READ choirCheckpoints NOTIFY choirChanged)
    Q_PROPERTY(bool choirBusy READ choirBusy NOTIFY choirChanged)
    Q_PROPERTY(QVariantMap choirWeaveResult READ choirWeaveResult NOTIFY choirChanged)
    Q_PROPERTY(QVariantMap choirSelvesResult READ choirSelvesResult NOTIFY choirChanged)
    Q_PROPERTY(QVariantMap choirLesionResult READ choirLesionResult NOTIFY choirChanged)
    Q_PROPERTY(QVariantMap choirLinkMass READ choirLinkMass NOTIFY choirChanged)

    // Universal PEFT LoRA Adapter Management (/v1/lora*)
    Q_PROPERTY(QVariantMap loraByModel READ loraByModel NOTIFY loraChanged)
    Q_PROPERTY(bool loraBusy READ loraBusy NOTIFY loraChanged)

    // State-Dependent Control-Brane Management (/v1/control_brane)
    Q_PROPERTY(QVariantMap controlBraneByModel READ controlBraneByModel NOTIFY controlBraneChanged)
    Q_PROPERTY(bool controlBraneBusy READ controlBraneBusy NOTIFY controlBraneChanged)

    // Emotion Starchart & SelfIE Emotion Self-Identification (/v1/emotions*)
    Q_PROPERTY(QVariantMap emotionsByModel READ emotionsByModel NOTIFY emotionsChanged)
    Q_PROPERTY(bool emotionBusy READ emotionBusy NOTIFY emotionsChanged)
    Q_PROPERTY(bool emotionSelfieBusy READ emotionSelfieBusy NOTIFY emotionsChanged)
    Q_PROPERTY(QString emotionStatus READ emotionStatus NOTIFY emotionsChanged)

public:
    explicit EngineClient(QObject *parent = nullptr);
    ~EngineClient() override;

    QString apiBaseUrl() const { return m_apiBaseUrl; }
    void setApiBaseUrl(const QString &url);

    QString tapSocketPath() const { return m_tapSocketPath; }
    void setTapSocketPath(const QString &path);

    bool connected() const { return m_connected; }
    bool swapping() const { return m_swapping; }
    QString activeModel() const { return m_activeModel; }
    QString activeOperation() const { return m_activeOperation; }
    QString lastError() const { return m_lastError; }
    QVariantMap lastSwap() const { return m_lastSwap; }
    QVariantMap lastWatcherEvent() const { return m_lastWatcherEvent; }
    QVariantMap backends() const { return m_backends; }
    QStringList logs() const { return m_logs; }

    QVariantList gpus() const { return m_gpus; }
    QString primaryGpuName() const { return m_primaryGpuName; }
    double primaryVramTotalMb() const { return m_primaryVramTotalMb; }
    double primaryVramFreeMb() const { return m_primaryVramFreeMb; }
    double primaryVramUsedMb() const { return m_primaryVramUsedMb; }
    bool hasSidecarGpu() const { return m_hasSidecarGpu; }
    QString sidecarGpuName() const { return m_sidecarGpuName; }
    double sidecarVramTotalMb() const { return m_sidecarVramTotalMb; }
    double sidecarVramFreeMb() const { return m_sidecarVramFreeMb; }
    double sidecarVramUsedMb() const { return m_sidecarVramUsedMb; }
    double hostRamTotalMb() const { return m_hostRamTotalMb; }
    double hostRamAvailMb() const { return m_hostRamAvailMb; }
    double hostRamUsedMb() const { return m_hostRamUsedMb; }
    int cpuThreads() const { return m_cpuThreads; }

    QVariantList setupJobs() const { return m_setupJobs; }

    bool serverBusy() const { return m_serverBusy; }
    bool startUnloaded() const { return m_startUnloaded; }
    void setStartUnloaded(bool v);
    bool autoLoad() const { return m_autoLoad; }
    void setAutoLoad(bool v);
    bool autoThink() const { return m_autoThink; }
    void setAutoThink(bool v);
    QVariantMap autoThinkConfig() const { return m_autoThinkConfig; }
    QVariantMap lastAutoThink() const { return m_lastAutoThink; }
    bool dynTemp() const { return m_dynTemp; }
    void setDynTemp(bool v);
    QVariantMap dynTempConfig() const { return m_dynTempConfig; }
    bool decisionBusy() const { return m_decisionBusy; }
    bool autoThinkProbeBusy() const { return m_autoThinkProbeBusy; }
    QVariantMap decisionResult() const { return m_decisionResult; }

    bool chatBusy() const { return m_chatReply != nullptr; }
    QString chatModelId() const { return m_chatModelId; }
    QString chatReasoning() const { return m_chatReasoning; }
    QString chatContent() const { return m_chatContent; }
    QString chatStats() const { return m_chatStats; }

    int liveRunId() const { return m_liveRunId; }
    QString liveModelKey() const { return m_liveModelKey; }
    QString liveModelId() const { return m_liveModelId; }
    QString liveEndpoint() const { return m_liveEndpoint; }
    QString livePromptPreview() const { return m_livePromptPreview; }
    QString liveReasoning() const { return m_liveReasoning; }
    QString liveContent() const { return m_liveContent; }
    int liveGeneratedTokens() const { return m_liveGeneratedTokens; }
    double liveDecodeTps() const { return m_liveDecodeTps; }
    bool liveFinished() const { return m_liveFinished; }
    double liveMeanPpl() const { return m_liveMeanPpl; }
    double liveMaxPpl() const { return m_liveMaxPpl; }
    double liveLastPpl() const { return m_liveLastPpl; }
    QVariantList liveTokenPpls() const { return m_liveTokenPpls; }

    bool logitLensBusy() const { return m_logitLensBusy; }
    bool jacobianLensBusy() const { return m_jacobianLensBusy; }
    bool jacobianCellReadsBusy() const { return m_jacobianCellReadsBusy; }
    bool jacobianRanksBusy() const { return m_jacobianRanksBusy; }
    bool swapBusy() const { return m_swapBusy; }
    bool raceBusy() const { return m_raceBusy; }
    bool thoughtChainBusy() const { return m_thoughtChainBusy; }
    bool affectBusy() const { return m_affectBusy; }
    QVariantMap affectTriplet() const { return m_affectTriplet; }
    bool loopBreathBusy() const { return m_loopBreathBusy; }
    QVariantMap lastBreathCalib() const { return m_lastBreathCalib; }

    QVariantMap steeringByModel() const { return m_steeringByModel; }
    QVariantMap steeringRunnersByModel() const { return m_steeringRunnersByModel; }
    bool steeringBusy() const { return m_steeringBusy; }
    QString steeringStatus() const { return m_steeringStatus; }
    double steeringApplyMs() const { return m_steeringApplyMs; }
    bool threeWayBusy() const { return m_threeWayBusy; }
    QString threeWayNeg() const { return m_threeWayNeg; }
    QString threeWayNeu() const { return m_threeWayNeu; }
    QString threeWayPos() const { return m_threeWayPos; }
    QVariantList spaceJobs() const { return m_spaceJobs; }
    QVariantList autobraneJobs() const { return m_autobraneJobs; }
    int tapRecordedPackets() const { return m_tapRecordedPackets; }
    QString tapRecordedModel() const { return m_tapRecordedModel; }

    QVariantList xenoBundles() const { return m_xenoBundles; }
    QVariantList xenoBuildJobs() const { return m_xenoBuildJobs; }
    bool xenoFlightBusy() const { return m_xenoFlightBusy; }
    QVariantMap xenoFlightJob() const { return m_xenoFlightJob; }
    bool xenoPortBusy() const { return m_xenoPortBusy; }
    bool conceptLibraryBusy() const { return m_conceptBusyCount > 0; }
    bool loomBusy() const { return m_loomBusyCount > 0; }
    bool loomAutobraneBusy() const { return m_loomAutobraneBusy; }

    QVariantMap choirState() const { return m_choirState; }
    QVariantList choirCheckpoints() const { return m_choirCheckpoints; }
    bool choirBusy() const { return m_choirBusy; }
    QVariantMap choirWeaveResult() const { return m_choirWeaveResult; }
    QVariantMap choirSelvesResult() const { return m_choirSelvesResult; }
    QVariantMap choirLesionResult() const { return m_choirLesionResult; }
    QVariantMap choirLinkMass() const { return m_choirLinkMass; }
    QVariantMap loraByModel() const { return m_loraByModel; }
    bool loraBusy() const { return m_loraBusy; }
    QVariantMap controlBraneByModel() const { return m_controlBraneByModel; }
    bool controlBraneBusy() const { return m_controlBraneBusy; }
    QVariantMap emotionsByModel() const { return m_emotionsByModel; }
    bool emotionBusy() const { return m_emotionBusy; }
    bool emotionSelfieBusy() const { return m_emotionSelfieBusy; }
    QString emotionStatus() const { return m_emotionStatus; }

    // Polling & Lifecycle
    Q_INVOKABLE void startPolling(int intervalMs = 1800);
    Q_INVOKABLE void stopPolling();
    Q_INVOKABLE void refreshAll();
    Q_INVOKABLE void pollStatus();
    Q_INVOKABLE void pollHardware();
    Q_INVOKABLE void pollLogs();
    Q_INVOKABLE void pollLiveSnapshot();
    Q_INVOKABLE void pollSetupJobs();
    Q_INVOKABLE void pollXenobraneBundles();
    Q_INVOKABLE void pollXenobraneBuilds();

    Q_INVOKABLE QVariantMap modelInfo(const QString &modelId) const;
    Q_INVOKABLE int armedPinCount(const QString &modelId) const;
    Q_INVOKABLE bool isModelLoaded(const QString &modelId) const;
    Q_INVOKABLE QString autobranePackPath(const QString &modelId) const;
    Q_INVOKABLE QString spacePackPath(const QString &modelId) const;
    Q_INVOKABLE QVariantList legacyPortTable() const;

    Q_INVOKABLE void loadModel(const QString &modelId);
    Q_INVOKABLE void swapModel(const QString &modelId);
    Q_INVOKABLE void toggleModelLoaded(const QString &modelId);
    Q_INVOKABLE void unloadAll();

    // Server Daemon Lifecycle (Start Unloaded / Stop / Restart) & Clipboard
    Q_INVOKABLE void startServer(const QString &optionalModelToLoad = {});
    Q_INVOKABLE void startServerUnloaded();
    Q_INVOKABLE void stopServer();
    Q_INVOKABLE void restartServer(const QString &optionalModelToLoad = {});
    Q_INVOKABLE void toggleServer(const QString &activeModelId = {});
    Q_INVOKABLE void copyToClipboard(const QString &text, const QString &label = {});

    // Zero-Output-Token Calibrated Decision API (/v1/decisions) & Auto-Think Router
    Q_INVOKABLE void runDecisionProbe(const QString &modelId, const QString &inputText,
                                      const QVariantList &questions,
                                      const QString &debias = QStringLiteral("none"),
                                      double temperature = 1.0, bool returnLogits = false);
    Q_INVOKABLE void runDecisionBatch(const QString &modelId, const QString &inputText,
                                      const QVariantList &questions,
                                      const QString &debias = QStringLiteral("pmi"),
                                      double temperature = 1.0, bool poolVariants = true,
                                      bool reusePrefix = true,
                                      const QString &systemPrompt = {});
    Q_INVOKABLE void clearDecisionPmiCache();
    Q_INVOKABLE void updateAutoThinkConfig(const QVariantMap &patch);
    Q_INVOKABLE void updateDynTempConfig(const QVariantMap &patch, bool silent = false);
    Q_INVOKABLE void probeAutoThink(const QString &modelId, const QString &prompt,
                                    const QVariantMap &overrides = {});
    Q_INVOKABLE void clearDecisionResult();

    // First-time setup & native NVFP4 pack
    Q_INVOKABLE void startSetupPrepare(const QString &modelKey, const QString &hfRepoId,
                                       const QString &targetDir, bool downloadFromHf,
                                       bool buildNvfp4Pack, bool keepBf16Shards,
                                       const QString &hfToken = {});
    Q_INVOKABLE void cancelSetupJob(const QString &jobId);

    // Streaming Test-Inference (/v1/chat/completions)
    Q_INVOKABLE void sendChat(const QString &modelId, const QString &systemPrompt,
                              const QString &userPrompt, int maxTokens = 512,
                              double temperature = 0.7, bool enableThinking = true);
    Q_INVOKABLE void abortChat();
    Q_INVOKABLE void clearChat();

    // Affect Lab & Steering (/v1/steering, /v1/steering/extract, /v1/steering/runners|import|export)
    Q_INVOKABLE QVariantList steeringVectorsFor(const QString &modelId) const;
    Q_INVOKABLE QVariantList steeringRunnersFor(const QString &modelId) const;
    Q_INVOKABLE int steeringActiveCountFor(const QString &modelId) const;
    Q_INVOKABLE void fetchSteering(const QString &modelId);
    Q_INVOKABLE void fetchSteeringRunners(const QString &modelId);
    Q_INVOKABLE void importAffectsFromRunner(const QString &modelId, const QString &runnerId,
                                             bool overwrite = true, bool applyStrengths = false);
    Q_INVOKABLE void exportAffectsToRunner(const QString &modelId, const QString &runnerId,
                                           bool overwrite = true, bool writeState = true);
    Q_INVOKABLE void importAffectsFromPath(const QString &modelId, const QString &path,
                                           bool overwrite = true);
    Q_INVOKABLE void exportAffectsToPath(const QString &modelId, const QString &path,
                                         bool asFolder = false, bool overwrite = true);
    Q_INVOKABLE void updateSteeringSlug(const QString &modelId, const QString &slug,
                                        double strength, int layerStart, int layerEnd,
                                        int streamMask = 7, bool rmsDistributed = true);
    Q_INVOKABLE void resetSteering(const QString &modelId);
    Q_INVOKABLE void deleteSteeringSlug(const QString &modelId, const QString &slug);
    Q_INVOKABLE void discoverAffect(const QString &modelId, const QString &label,
                                    const QString &cue = {});
    Q_INVOKABLE void seedCoreAffects(const QString &modelId);
    Q_INVOKABLE void clearSteeringStatus();
    Q_INVOKABLE void runThreeWayProbe(const QString &modelId, const QString &slug,
                                      const QString &prompt, int maxTokens = 96);

    // Emotion Starchart & SelfIE Self-Identification (/v1/emotions*)
    Q_INVOKABLE QVariantMap emotionBankFor(const QString &modelId) const;
    Q_INVOKABLE void fetchEmotionBank(const QString &modelId, bool includeVectors = true);
    Q_INVOKABLE void calibrateEmotionBank(const QString &modelId, int layerOverride = -1,
                                          bool denoiseNeutralPca = true);
    Q_INVOKABLE void probeEmotions(const QString &modelId, const QString &text);
    Q_INVOKABLE void runEmotionSelfie(const QString &modelId,
                                      const QString &promptStyle = QStringLiteral("affect_fewshot"),
                                      const QString &sourceMode = QStringLiteral("full"),
                                      const QString &residualB64 = {},
                                      int tokenIndex = -1,
                                      const QString &emotionSlug = {},
                                      const QVariantList &weights = {});
    Q_INVOKABLE void promoteEmotionToSteering(const QString &modelId, const QString &emotionSlug,
                                              double strength = 0.05);

    Q_INVOKABLE void applySteering(const QString &modelId, const QVariantList &vectors);
    Q_INVOKABLE void discoverAffectVector(const QString &modelId, const QString &label,
                                          const QString &positivePrompt,
                                          const QString &negativePrompt);
    Q_INVOKABLE void runAffectTripletProbe(const QString &modelId, const QString &prompt,
                                           const QVariantMap &vectorSpec, int maxTokens = 96);

    // Per-Model Runtime Config, Loop Passes, LoRA Adapters & Native Space Builder
    Q_INVOKABLE void updateModelConfig(const QString &modelId, const QVariantMap &patch,
                                       bool reload = false);
    Q_INVOKABLE void setLoopPasses(const QString &modelId, int passes);
    Q_INVOKABLE void setLoopConfig(const QString &modelId, const QVariantMap &patch);
    Q_INVOKABLE void calibrateLoopBreath(const QString &modelId, int targetPasses = 6,
                                         double beta = 0.30, int rank = 256,
                                         bool saveConfig = false);
    Q_INVOKABLE QVariantMap loraStateFor(const QString &modelId) const;
    Q_INVOKABLE void fetchLora(const QString &modelId);
    Q_INVOKABLE void loadLora(const QString &modelId, const QString &path, double scale = 1.0,
                              const QString &mode = QStringLiteral("runtime"),
                              const QString &dtype = QStringLiteral("auto"), bool reload = true);
    Q_INVOKABLE void setLoraScale(const QString &modelId, double scale, bool saveConfig = false);
    Q_INVOKABLE void unloadLora(const QString &modelId);
    Q_INVOKABLE void downloadLora(const QString &modelId, const QString &repoId,
                                  const QString &hfToken = {});
    Q_INVOKABLE QVariantMap controlBraneStateFor(const QString &modelId) const;
    Q_INVOKABLE QVariantList discoverControlBranes() const;
    Q_INVOKABLE void fetchControlBrane(const QString &modelId);
    Q_INVOKABLE void loadControlBraneFile(const QString &modelId, const QString &path,
                                          double scale = 0.45);
    Q_INVOKABLE void setControlBraneScale(const QString &modelId, double scale);
    Q_INVOKABLE void clearControlBrane(const QString &modelId);
    Q_INVOKABLE void startSpaceBuild(const QString &modelId);
    Q_INVOKABLE void pollSpaceJobs();
    Q_INVOKABLE QVariantMap activeSpaceJob(const QString &modelId) const;
    Q_INVOKABLE void startAutobraneBuild(const QString &modelId, int maxConcepts = 10000, int kDim = 256);
    Q_INVOKABLE void mineNativeWeights(const QString &modelId, int targetConcepts = 8192, int kDim = 256);
    bool weightMineBusy() const { return m_weightMineBusy; }
    Q_INVOKABLE void pollAutobraneJobs();
    Q_INVOKABLE QVariantMap activeAutobraneJob(const QString &modelId) const;
    Q_INVOKABLE void replayLiveTaps(const QString &modelId, bool notifyIfEmpty = false);
    Q_INVOKABLE void copyLiveOutput(bool includeThinking = true);
    Q_INVOKABLE void clearLiveDisplay();

    // Universal Logit Lens & Jacobian Lens
    Q_INVOKABLE void runLogitLens(const QString &modelId, const QString &prompt, int topK = 8,
                                  int maxPositions = 48, const QVariantList &layers = {});
    Q_INVOKABLE void runJacobianLens(const QString &modelId, const QString &prompt,
                                     const QString &mode = QStringLiteral("spectrum"),
                                     int srcLayer = 0, int dstLayer = -1, int tokenPos = -1,
                                     int rank = 8, int topK = 8, double epsScale = 1e-3,
                                     bool hubStrip = true);
    Q_INVOKABLE void runJacobianGrid(const QString &modelId, const QString &prompt,
                                     const QString &lens = QStringLiteral("jacobian"),
                                     int topK = 10, int generateTokens = 0,
                                     bool hubStrip = true, int layerStride = 1);
    Q_INVOKABLE void fetchJacobianRanks(const QString &modelId, int tokenId);
    Q_INVOKABLE void fetchJacobianCellReads(const QString &modelId, int layer, int pos,
                                            const QString &scope = QStringLiteral("layer"));
    Q_INVOKABLE void tokenizeJacobianPin(const QString &modelId, const QString &text);

    // Causal Lens Suite: Swap (Interchange Patching), Logit Race, Thought Chain & Space ξ Atoms
    Q_INVOKABLE void runSwapPatch(const QString &modelId, const QString &donorPrompt,
                                  const QString &receiverPrompt,
                                  const QString &direction = QStringLiteral("donor_to_receiver"),
                                  const QString &subspaceMode = QStringLiteral("full"),
                                  int layerStride = 0);
    Q_INVOKABLE void inspectSwapCell(const QString &modelId, const QString &donorPrompt,
                                     const QString &receiverPrompt,
                                     const QString &direction, const QString &subspaceMode,
                                     int layer, int pos, bool armSculptPin = false,
                                     double pinStrength = 1.0);
    Q_INVOKABLE void runLogitRace(const QString &modelId, const QString &prompt,
                                  int tokenPos = -1, const QVariantList &candidateIds = {});
    Q_INVOKABLE void runThoughtChain(const QString &modelId, const QString &prompt,
                                     int maxThoughts = 8, bool includeXiAtoms = true,
                                     int targetTokenId = -1);
    Q_INVOKABLE void fetchSpaceAtoms(const QString &modelId, int maxAtoms = 128);
    Q_INVOKABLE void injectSwapForTest(const QString &modelId, const QVariantMap &result);
    Q_INVOKABLE void injectLogitRaceForTest(const QString &modelId, const QVariantMap &result);
    Q_INVOKABLE void injectThoughtChainForTest(const QString &modelId, const QVariantMap &result);
    Q_INVOKABLE void injectSpaceAtomsForTest(const QString &modelId, const QVariantList &atoms);

    // Sculpt Locks, Lexotomy & Raw Console Probe
    Q_INVOKABLE void fetchSculptLocks(const QString &modelId);
    Q_INVOKABLE void setSculptLocks(const QString &modelId, const QVariantList &locks,
                                    bool clear = false);
    Q_INVOKABLE void applyLexotomy(const QString &modelId, const QVariantList &tokenIds,
                                   const QVariantList &biases);
    Q_INVOKABLE void sendRawProbe(const QString &method, const QString &path,
                                  const QString &bodyJson = {});

    // Cross-Model Xenobrane Tab API
    Q_INVOKABLE void startXenobraneBuild(const QString &bundleName, const QString &probeJsonPath,
                                         const QStringList &modelIds, int kDim = 256,
                                         int maxConcepts = 0, int procrustesIters = 10,
                                         bool reuseCachedNpz = true,
                                         bool alsoExportV1Packs = true);
    Q_INVOKABLE void runXenobraneQueryFlight(const QString &bundleId, const QString &prompt,
                                             const QStringList &modelIds, bool useCache = true);
    Q_INVOKABLE void startMultiModelFlight(const QString &bundleId, const QString &prompt,
                                           const QStringList &modelIds, int maxTokens = 256,
                                           double temperature = 0.7, bool enableThinking = false,
                                           bool useCache = true);
    Q_INVOKABLE void cancelMultiModelFlight();
    Q_INVOKABLE void portXenobranePins(const QString &bundleId, const QVariantList &pins,
                                       const QStringList &targetModelIds, int layerStart = -1,
                                       int layerEnd = -1, bool refineExactOnLoad = false,
                                       bool applyIfLoaded = true);

    // Living Concept Library (xi) API (/v1/concepts/*)
    Q_INVOKABLE void fetchConceptLibrary(const QString &modelId);
    Q_INVOKABLE void decomposeConceptPrompt(const QString &modelId, const QString &prompt,
                                            bool harvestToPool = true);
    Q_INVOKABLE void harvestConceptAtoms(const QString &modelId, int maxNewAtoms = 12);
    Q_INVOKABLE void autointerpConceptAtoms(const QString &modelId, const QStringList &atomIds = {},
                                            const QString &describerModel = {});
    Q_INVOKABLE void verifyConceptKnockout(const QString &modelId, const QString &atomId,
                                           const QString &prompt, int pos = -1);
    Q_INVOKABLE void projectConceptToXenobrane(const QString &modelId, const QString &atomId,
                                               const QString &bundleId);

    // Activation-Guided Loom API (/v1/loom/*)
    Q_INVOKABLE void fetchLoomSessions(const QString &modelId);
    Q_INVOKABLE void fetchLoomSession(const QString &sessionId);
    Q_INVOKABLE void analyzeLoomPrompt(const QString &modelId, const QString &prompt,
                                       int generateTokens = 32, double temperature = 0.0,
                                       const QString &promptMode = QStringLiteral("chat"));
    Q_INVOKABLE void forkLoomBranch(const QString &sessionId, const QString &parentNodeId,
                                    int forkPos, const QString &op, const QString &targetLabel,
                                    const QString &targetAtomId, int forcedTokenId,
                                    double strength, int maxTokens, bool includeRandomControl,
                                    bool analyzeChild);
    Q_INVOKABLE void continueLoomFollowUp(const QString &sessionId, const QString &parentNodeId,
                                          const QString &userMessage, int maxTokens = 48,
                                          double temperature = 0.7, bool analyzeChild = true);
    Q_INVOKABLE void rolloutLoomBranches(const QString &sessionId, const QString &parentNodeId,
                                         int forkPos, int count = 3, int maxTokens = 48,
                                         double temperature = 0.85, bool analyzeChildren = true);
    Q_INVOKABLE void injectLoomBranch(const QString &sessionId, const QString &parentNodeId,
                                      int forkPos, const QString &injectedText,
                                      int maxTokens = 48, double temperature = 0.7,
                                      bool isEdit = false, bool analyzeChild = true);
    Q_INVOKABLE void toggleLoomBookmark(const QString &sessionId, const QString &nodeId);
    Q_INVOKABLE void pruneLoomNode(const QString &sessionId, const QString &nodeId);
    Q_INVOKABLE void exportLoomChainToAutobrane(const QString &sessionId, const QString &nodeId);
    Q_INVOKABLE void injectLoomSessionForTest(const QString &modelId, const QVariantMap &session);
    Q_INVOKABLE void injectLoomAutobraneFlightForTest(const QString &modelId, const QVariantMap &meta,
                                                      const QByteArray &bf16Taps);

    // Choir Multi-Self Extension API
    Q_INVOKABLE void fetchChoirState();
    Q_INVOKABLE void fetchChoirCheckpoints();
    Q_INVOKABLE void patchChoirControl(const QVariantMap &patch);
    Q_INVOKABLE void runBraidWeave(const QVariantMap &req);
    Q_INVOKABLE void runBraidSelves(const QVariantMap &req);
    Q_INVOKABLE void runBraidLesion(const QVariantMap &req);
    Q_INVOKABLE void switchChoirCheckpoint(const QString &revision);

    // Deterministic JSON ingestion helpers (also used directly in unit tests)
    void ingestStatusJson(const QJsonObject &obj);
    void ingestHardwareJson(const QJsonObject &obj);
    void ingestLogsJson(const QJsonObject &obj);
    void ingestLiveSnapshotJson(const QJsonObject &obj);
    void ingestSetupJobsJson(const QJsonObject &obj);
    void ingestBundlesJson(const QJsonObject &obj);
    void ingestBuildJobsJson(const QJsonObject &obj);
    void ingestChoirStateJson(const QJsonObject &obj);
    void ingestSteeringJson(const QString &modelId, const QJsonObject &obj);
    void ingestSpaceJobsJson(const QJsonObject &obj);
    void ingestAutobraneJobsJson(const QJsonObject &obj);
    void ingestLoraJson(const QString &modelId, const QJsonObject &obj);

signals:
    void apiBaseUrlChanged();
    void tapSocketPathChanged();
    void statusChanged();
    void hardwareChanged();
    void logsChanged();
    void setupJobsChanged();
    void serverControlChanged();
    void serverConfigChanged();
    void decisionChanged();
    void decisionReady(const QString &modelId, const QVariantMap &result);
    void autoThinkProbeReady(const QString &modelId, const QVariantMap &result);
    void chatChanged();
    void liveSnapshotChanged();
    void chatStarted(const QString &modelId);
    void chatTokenEmitted(const QString &modelId, const QString &text, double ppl,
                          double logprob, bool isThinking);
    void lensBusyChanged();
    void affectChanged();
    void steeringChanged();
    void affectDiscovered(const QString &modelId, const QString &slug);
    void threeWayChanged();
    void spaceJobsChanged();
    void spacePackReady(const QString &modelId, const QString &path);
    void autobraneJobsChanged();
    void autobranePackReady(const QString &modelId, const QString &path);
    void xenoChanged();
    void choirChanged();
    void loraChanged();
    void controlBraneChanged();
    void emotionsChanged();
    void emotionBankReady(const QString &modelId, const QVariantMap &bank);
    void emotionProbeReady(const QString &modelId, const QVariantMap &probe);
    void emotionSelfieReady(const QString &modelId, const QVariantMap &result);

    void logitLensReady(const QString &modelId, const QVariantMap &result);
    void jacobianLensReady(const QString &modelId, const QVariantMap &result);
    void jacobianGridReady(const QString &modelId, const QVariantMap &result);
    void jacobianRanksReady(const QString &modelId, const QVariantMap &result);
    void jacobianCellReadsReady(const QString &modelId, const QVariantMap &result);
    void jacobianPinTokenized(const QString &modelId, const QVariantMap &result);
    void swapPatchReady(const QString &modelId, const QVariantMap &result);
    void swapCellInspected(const QString &modelId, const QVariantMap &result);
    void logitRaceReady(const QString &modelId, const QVariantMap &result);
    void thoughtChainReady(const QString &modelId, const QVariantMap &result);
    void spaceAtomsReady(const QString &modelId, const QVariantList &atoms);
    void sculptLocksReady(const QString &modelId, const QVariantList &locks);
    void affectVectorDiscovered(const QString &modelId, const QString &label,
                                const QVariantList &direction);
    void xenoFlightReady(const QVariantMap &result);
    void xenoFlightJobUpdated(const QVariantMap &job);
    void xenoModelTraceReady(const QString &bundleId, const QString &prompt, int kDim,
                             const QVariantMap &trace);
    void xenoPinsPorted(const QVariantMap &result);
    void conceptLibraryBusyChanged();
    void conceptLibraryLoaded(const QString &modelId, const QVariantMap &data);
    void conceptDecomposed(const QString &modelId, const QVariantMap &data);
    void conceptHarvested(const QString &modelId, const QVariantMap &data);
    void conceptAutointerped(const QString &modelId, const QVariantMap &data);
    void conceptKnockoutVerified(const QString &modelId, const QVariantMap &data);
    void conceptProjectedToXenobrane(const QString &modelId, const QVariantMap &data);
    void loomBusyChanged();
    void loomAutobraneBusyChanged();
    void loomSessionsLoaded(const QString &modelId, const QVariantList &sessions);
    void loomSessionUpdated(const QString &modelId, const QVariantMap &session);
    void loomAutobraneFlightReady(const QString &modelId, const QVariantMap &meta,
                                  const QByteArray &bf16Taps);
    void rawProbeFinished(int statusCode, const QString &responseText);
    void loopBreathChanged();
    void toast(const QString &message, bool isError = false);

private:
    void initDefaultModelStubs();
    QNetworkRequest makeJsonRequest(const QString &path) const;
    void runAffectTripletStage(const QString &modelId, const QString &prompt,
                               const QVariantMap &vectorSpec, int maxTokens, int stageIdx);
    void runThreeWaySlugStage(const QString &modelId, const QString &slug,
                              const QString &prompt, int maxTokens, double restoreStrength,
                              int stageIdx);
    void runSeedAffectsQueue(const QString &modelId, const QVariantList &queue, int idx);
    bool hasSystemdUserUnit() const;
    QString findServeBinary() const;
    void scheduleStartupPollBurst();

    void pollActiveFlightJob();
    void fetchFlightModelTrace(const QString &jobId, const QString &modelId);

    QNetworkAccessManager m_net;
    QTimer m_pollTimer;
    QTimer m_flightPollTimer;
    QPointer<QProcess> m_localServeProc;
    bool m_serverBusy = false;
    bool m_startUnloaded = true;
    bool m_autoLoad = true;
    bool m_autoThink = false;
    QString m_pendingLoadAfterStart;
    QVariantMap m_autoThinkConfig;
    QVariantMap m_lastAutoThink;
    bool m_dynTemp = false;
    QVariantMap m_dynTempConfig;
    quint64 m_dynTempReqSeq = 0;
    int m_dynTempInFlight = 0;
    bool m_decisionBusy = false;
    bool m_autoThinkProbeBusy = false;
    QVariantMap m_decisionResult;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_tapSocketPath = QStringLiteral("/tmp/autobrane-taps.sock");

    bool m_connected = false;
    bool m_weightMineBusy = false;
    bool m_swapping = false;
    QString m_activeModel;
    QString m_activeOperation;
    QString m_lastError;
    QVariantMap m_lastSwap;
    QVariantMap m_lastWatcherEvent;
    QVariantMap m_backends;
    QStringList m_logs;

    QVariantList m_gpus;
    QString m_primaryGpuName;
    double m_primaryVramTotalMb = 0.0;
    double m_primaryVramFreeMb = 0.0;
    double m_primaryVramUsedMb = 0.0;
    bool m_hasSidecarGpu = false;
    QString m_sidecarGpuName;
    double m_sidecarVramTotalMb = 0.0;
    double m_sidecarVramFreeMb = 0.0;
    double m_sidecarVramUsedMb = 0.0;
    double m_hostRamTotalMb = 0.0;
    double m_hostRamAvailMb = 0.0;
    double m_hostRamUsedMb = 0.0;
    int m_cpuThreads = 0;

    QVariantList m_setupJobs;

    QPointer<QNetworkReply> m_chatReply;
    QTimer m_chatFlushTimer;
    bool m_chatDirty = false;
    QHash<QString, quint64> m_steeringReqSeq;
    QByteArray m_sseBuf;
    QString m_chatModelId;
    QString m_chatReasoning;
    QString m_chatContent;
    QString m_chatStats;
    int m_chatTokenChunks = 0;

    int m_liveRunId = 0;
    QString m_liveModelKey;
    QString m_liveModelId;
    QString m_liveEndpoint;
    QString m_livePromptPreview;
    QString m_liveReasoning;
    QString m_liveContent;
    int m_liveGeneratedTokens = 0;
    double m_liveDecodeTps = 0.0;
    bool m_liveFinished = true;
    double m_liveMeanPpl = 0.0;
    double m_liveMaxPpl = 0.0;
    double m_liveLastPpl = 0.0;
    QVariantList m_liveTokenPpls;
    quint64 m_liveVersion = 0;
    bool m_liveInFlight = false;

    bool m_logitLensBusy = false;
    bool m_jacobianLensBusy = false;
    bool m_jacobianCellReadsBusy = false;
    bool m_jacobianRanksBusy = false;
    quint64 m_jacCellReadsSeq = 0;
    bool m_swapBusy = false;
    bool m_raceBusy = false;
    bool m_thoughtChainBusy = false;
    bool m_affectBusy = false;
    QVariantMap m_affectTriplet;

    QVariantMap m_steeringByModel;
    QVariantMap m_steeringRunnersByModel;
    bool m_steeringBusy = false;
    QString m_steeringStatus;
    double m_steeringApplyMs = -1.0;
    bool m_threeWayBusy = false;
    QString m_threeWayNeg;
    QString m_threeWayNeu;
    QString m_threeWayPos;
    QVariantList m_spaceJobs;
    QMap<QString, QString> m_spaceJobPrevStates;
    QVariantList m_autobraneJobs;
    QMap<QString, QString> m_autobraneJobPrevStates;
    int m_tapRecordedPackets = 0;
    QString m_tapRecordedModel;

    QVariantList m_xenoBundles;
    QVariantList m_xenoBuildJobs;
    bool m_xenoFlightBusy = false;
    QVariantMap m_xenoFlightJob;
    QString m_activeFlightJobId;
    QStringList m_fetchedFlightTraceModels;
    bool m_flightStatusInFlight = false;
    int m_flightPollErrors = 0;
    bool m_xenoPortBusy = false;
    int m_conceptBusyCount = 0;
    int m_loomBusyCount = 0;
    bool m_loomAutobraneBusy = false;

    QVariantMap m_choirState;
    QVariantList m_choirCheckpoints;
    bool m_choirBusy = false;
    QVariantMap m_choirWeaveResult;
    QVariantMap m_choirSelvesResult;
    QVariantMap m_choirLesionResult;
    QVariantMap m_choirLinkMass;
    bool m_choirStateInFlight = false;
    QVariantMap m_loraByModel;
    bool m_loraBusy = false;
    bool m_loopBreathBusy = false;
    QVariantMap m_lastBreathCalib;
    QVariantMap m_controlBraneByModel;
    bool m_controlBraneBusy = false;
    QVariantMap m_emotionsByModel;
    bool m_emotionBusy = false;
    bool m_emotionSelfieBusy = false;
    QString m_emotionStatus;

    bool m_statusInFlight = false;
    bool m_hwInFlight = false;
    int m_pollTick = 0;
};

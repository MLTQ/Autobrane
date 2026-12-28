#pragma once

#include "kernels.h"
#include "safetensors.h"
#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace choir {

struct ModelConfig {
    int hiddenSize = 1024;
    int numLayers = 40;
    int numHeads = 8;
    int numKvHeads = 4;
    int headDim = 128;
    int intermediateSize = 2816;
    int vocabSize = 49152;
    int maxPos = 4096;
    float ropeTheta = 500000.0f;
    float normEps = 1e-5f;
    bool qkNorm = true;
    bool tieEmbeddings = true;

    bool attnRes = true;
    std::vector<int> attnResBoundaries = {0, 4, 10, 18, 30, 36};
    int energySteps = 2;
    int energyRank = 32;

    int strandK = 0;
    int strandKGrown = 0;
    int strandBandStart = 10;
    int strandMergeLayer = 30;
    int strandDeltaRank = 96;
    std::vector<int> strandLinkLayers = {11, 15, 19, 23, 26, 29};
    std::string strandLinkPartners = "all";
    std::string strandBandEmbedScale = "abs";
    bool strandTeam = true;

    // Toroidal vertical looping ("none" | "strand" | "torus" | "native")
    std::string torusArch;      // "" = Kotodama grafted; "toroid_v2_native" | "toroid_v2_muses"
    std::string torusMode = "none";
    int torusVersion = 1;       // 1 = additive Euler; 2 = contractive leaky-integrator + phase + per-strand
    int torusPasses = 1;
    int torusStart = 18;
    int torusEnd = 30;
    int torusDeltaRank = 32;
    int torusLinkRank = 16;
    int torusOutRank = 32;
    int torusPhaseDim = 16;
    bool torusEulerScale = false;
    float torusFixedDt = 0.0f;  // 0 = Euler 1/(N-1); >0 = fixed contractive step size dt
    bool torusAblationOnePass = false; // matched-parameter N=1 non-looped ablation mode
    std::string baseModelRef;   // non-empty when loaded via lean overlay.safetensors

    nlohmann::json rawJson = nlohmann::json::object();
};

struct DeltaWeights {
    uint16_t *A = nullptr; // [K, rank, inDim] BF16
    uint16_t *B = nullptr; // [K, outDim, rank] BF16
    int inDim = 0;
    int outDim = 0;
    int rank = 0;
};

struct TorusLayerDelta {
    uint16_t *oA = nullptr;    // v1: [maxPasses, r, D]  | v2: [K, r, Hq*Dh]
    uint16_t *oB = nullptr;    // v1: [maxPasses, D, r]  | v2: [K, D, r]
    uint16_t *downA = nullptr; // v1: [maxPasses, r, FFN]| v2: [K, r, FFN]
    uint16_t *downB = nullptr; // v1: [maxPasses, D, r]  | v2: [K, D, r]
    int rank = 0;
    // Choir-800M Private SwiGLU Muse Expert FFN
    uint16_t *ffnGate = nullptr; // [K, ffnSize, D]
    uint16_t *ffnUp   = nullptr; // [K, ffnSize, D]
    uint16_t *ffnDown = nullptr; // [K, D, ffnSize]
    int ffnSize = 0;
};

struct TorusWeights {
    bool present = false;
    int version = 1;
    int maxPasses = 1;
    int outRank = 96;
    int phaseDim = 16;
    int linkRank = 16;

    // v1 tensors
    uint16_t *passEmbed = nullptr;  // [maxPasses, D] BF16
    float *passGate = nullptr;      // [maxPasses, K] F32
    uint16_t *bridgeNorm = nullptr; // [D] BF16
    uint16_t *outA = nullptr;       // [maxPasses, outRank, D] BF16
    uint16_t *outB = nullptr;       // [maxPasses, D, outRank] BF16
    std::unordered_map<int, TorusLayerDelta> layerDeltas;
    std::vector<float> passGateHost;

    // v2 tensors (weight-tied across all laps p >= 1, per-strand individuated)
    float *v2GateBase = nullptr;        // [K] F32
    float *v2GatePhase = nullptr;       // [K, phaseDim] F32
    uint16_t *v2BridgeNorm = nullptr;   // [D] BF16
    uint16_t *v2PassEmbed = nullptr;    // [K, D] BF16
    uint16_t *v2PhaseProj = nullptr;    // [D, phaseDim] BF16
    uint16_t *v2OutA = nullptr;         // [K, outRank, D] BF16
    uint16_t *v2OutB = nullptr;         // [K, D, outRank] BF16
    std::unordered_map<int, TorusLayerDelta> v2LayerDeltas;
    std::unordered_map<int, DeltaWeights> v2LinkQ;
    std::vector<float> v2GateBaseHost;
    std::vector<float> v2GatePhaseHost;
    std::vector<float> v2PhaseProjHost;

    // Native Single-Stream Toroid v2 tensors (torus_arch == "toroid_v2_native")
    uint16_t *natBetaH = nullptr;      // [D] BF16
    uint16_t *natBetaX = nullptr;      // [D] BF16
    uint16_t *natBridgeW = nullptr;    // [D] BF16
    uint16_t *natPhaseProj = nullptr;  // [D, phaseDim] BF16
    float *natGateBase = nullptr;      // [D] F32
    float *natGatePhase = nullptr;     // [D, phaseDim] F32
    std::vector<float> natGateBaseHost;
    std::vector<float> natGatePhaseHost;
    std::vector<float> natPhaseProjHost;

    // Phase-2 Nine Greek Muses Toroid Choir overlay (torus_arch == "toroid_v2_muses")
    bool musePresent = false;
    bool museLinkV2 = false;           // Choir-1.15B exact parity: tanh(J@m)*sig(u) post-blend
    int museK = 0;
    int museDeltaRank = 32;
    int museLinkRank = 64;
    uint16_t *museEmbed = nullptr;     // [K, D] BF16
    std::unordered_map<int, TorusLayerDelta> museDeltas;
    uint16_t *museLinkNormW = nullptr; // [D] BF16
    uint16_t *museLinkWIn = nullptr;   // [rLink, D] BF16
    uint16_t *museLinkWOut = nullptr;  // [D, rLink] BF16
    float *museLinkJSym = nullptr;     // [K, K] F32
    float *museLinkJAsym = nullptr;    // [K, K] F32
    float *museLinkGateU = nullptr;    // [K, rLink] F32
    float *museMergeGateW = nullptr;   // [K, D] F32
    std::vector<float> museJSymHost;
    std::vector<float> museJAsymHost;
};

struct LayerWeights {
    uint16_t *attnNorm = nullptr;  // [D]
    uint16_t *ffnNorm = nullptr;   // [D]
    uint16_t *qProj = nullptr;     // [Hq*Dh, D]
    uint16_t *kProj = nullptr;     // [Hkv*Dh, D]
    uint16_t *vProj = nullptr;     // [Hkv*Dh, D]
    uint16_t *oProj = nullptr;     // [D, Hq*Dh]
    uint16_t *qNorm = nullptr;     // [Dh]
    uint16_t *kNorm = nullptr;     // [Dh]
    uint16_t *gateProj = nullptr;  // [FFN, D]
    uint16_t *upProj = nullptr;    // [FFN, D]
    uint16_t *downProj = nullptr;  // [D, FFN]

    // AttnRes routing (pre-computed qw and wU)
    uint16_t *attnResQw = nullptr;     // [D]
    uint16_t *attnResWU = nullptr;     // [D, rank]
    uint16_t *attnResSigma = nullptr;  // [rank]
    uint16_t *mlpResQw = nullptr;      // [D]
    uint16_t *mlpResWU = nullptr;      // [D, rank]
    uint16_t *mlpResSigma = nullptr;   // [rank]

    // Optional StrandDeltas (on band layers [bandStart, mergeLayer))
    bool hasDelta = false;
    DeltaWeights dO, dGate, dUp, dDown;
};

struct LinkWeights {
    int layerIdx = -1;
    uint16_t *qNorm = nullptr;   // [D]
    uint16_t *kvNorm = nullptr;  // [D]
    uint16_t *qProj = nullptr;   // [H*Dh, D]
    uint16_t *kProj = nullptr;   // [H*Dh, D]
    uint16_t *vProj = nullptr;   // [H*Dh, D]
    uint16_t *oProj = nullptr;   // [D, H*Dh]
    uint16_t *gateW = nullptr;   // [D]
    uint16_t *gateB = nullptr;   // [1]
    uint16_t *nullK = nullptr;   // [H, Dh]
    uint16_t *trunkK = nullptr;  // [D]
    uint16_t *srcK = nullptr;    // [K, D]
    float alpha = 0.0f;
    float rEma = 0.0f;
};

struct MergeWeights {
    bool present = false;
    uint16_t *upW = nullptr;    // [mlpDim, K*D]
    uint16_t *downW = nullptr;  // [K, mlpDim]
    int mlpDim = 256;
    float smooth = 0.1f;
};

struct ControlState {
    bool strandCut = false;
    bool strandDeltaOff = false;
    std::vector<std::vector<float>> hear;       // [K][K], empty = all 1.0
    std::vector<int> valueOff;                  // source indices
    std::vector<std::vector<float>> valueMask;  // [K][K], empty = all 1.0
    std::vector<int> present;                   // empty = all 0..K-1
    std::vector<float> mix;                     // empty = learned merge
    int energySteps = 2;

    // Toroidal vertical loop live controls (0 / "" = use checkpoint defaults)
    int loopPasses = 0;
    std::string loopMode;     // "" | "none" | "strand" | "torus"
    float loopFixedDt = 0.0f; // 0 = Euler 1/(N-1); >0 = fixed contractive step size dt

    // EGV levers
    float v7 = 0.0f;
    float vrep = 0.0f;
    float vmargin = 0.0f;
    float veos = 0.0f;
    float leverK = 0.0f;
    float leverN = 0.0f;
    float leverS = 0.0f;
    int leverLayer = 18;

    // Per-strand affect steering: strandIdx -> (axisName -> strength)
    std::unordered_map<std::string, std::unordered_map<std::string, float>> affectByStrand;
};

// External steering / ablation item (for Autobrane SteeringSpec & SculptLockSpec)
struct ExternalSteerItem {
    std::vector<float> direction; // unit vector [D]
    float strength = 0.0f;
    int layerStart = 0;
    int layerEnd = -1; // -1 = last layer
    bool rmsDistributed = true;
    bool directionalAblate = false;
};

// Single-position residual patch (for Autobrane SelfIE decode_peak & Jacobian JVP)
struct LayerPatchSpec {
    int layer = -1;             // -1 = disabled; -2 = embedding (before layer 0); >= 0 = after layer `layer`
    int tokenPos = 0;           // position index in [0, S)
    float scale = 1.0f;
    bool replaceRmsMatched = false; // true = SelfIE RMS-matched replace; false = additive JVP delta
    const float *vecHost = nullptr; // [D] FP32 host vector
};

struct ForwardOptions {
    bool useStrands = false;
    bool mergeMid = false;
    bool recordMass = false;
    bool useKvCache = false;
    bool captureXenoTaps = false;
    bool applyExternalSteer = true;
    int posOffset = 0;
    int promptLen = 0;
    std::vector<int> captureLayers;
    LayerPatchSpec patch;
};

struct ForwardOutput {
    std::vector<float> hiddenLast;    // [B_out * S * D] final RMSNormed hidden states
    std::vector<float> logitsLast;    // [B_out * V] last-token FP32 logits
    std::vector<float> mergeW;        // [S * K] if mergeMid
    std::unordered_map<int, std::vector<std::vector<float>>> linkMass;
    std::unordered_map<int, std::vector<float>> captured; // layerIdx -> [B_at_layer * S * D] FP32
    std::vector<float> xenoTaps;      // token-major [S * xenoNumTaps * D] FP32
    int xenoNumTaps = 0;
};

class ChoirEngine {
public:
    ChoirEngine();
    ~ChoirEngine();

    bool init(const std::string &repoRoot, int preferredGpu = -1, std::string *err = nullptr);
    void shutdown();

    void setExtraSearchRoots(const std::vector<std::string> &roots);

    bool isLoaded() const { return m_loaded; }
    std::string currentRevision() const { return m_revision; }
    std::string currentModelPath() const { return m_modelPath; }
    const ModelConfig &config() const { return m_cfg; }
    const BpeTokenizer &tokenizer() const { return m_tok; }
    const GpuContext &gpu() const { return m_gpu; }
    const std::vector<std::string> &aliases() const { return m_aliases; }
    bool torusPresent() const { return m_torus.present; }
    int activeLoopPasses() const;
    void setLoopPasses(int passes);
    int kvUsedTokens() const { return m_kvUsedTokens; }

    // Model loading & checkpoint listing
    bool loadModel(const std::string &revisionOrLocal, std::string *err = nullptr,
                   std::function<void(const std::string &)> logCb = nullptr);
    nlohmann::json listAvailableModels() const;

    // Control state
    ControlState controlState() const;
    void setControl(const nlohmann::json &patch);
    void resetControl();

    // Autobrane steering / ablation / lexotomy hooks
    void setExternalSteers(const std::vector<ExternalSteerItem> &items);
    void setLexotomy(const std::vector<int32_t> &tokenIds, const std::vector<float> &biases);
    void clearKvCache();

    // Core GPU forward (prefill or KV-cached step)
    bool forward(const std::vector<int32_t> &ids,         // [B_in * S]
                 int B_in, int S,
                 const std::vector<int32_t> &ticks,       // [B_in * S] (empty if plain)
                 const std::vector<int32_t> &valid,       // [B_in * S] (empty = all 1)
                 const ForwardOptions &opts,
                 ForwardOutput &out,
                 std::string *err = nullptr);

    // Batched GPU hidden -> FP32 logits projection (optional final RMSNorm + tied embedW GEMM)
    bool projectHiddenToLogits(const float *hiddenF32, int nRows, bool applyFinalNorm,
                               std::vector<float> &logitsOut, std::string *err = nullptr);

    // Sampling helper (public so ChoirBackend::generate can reuse exact sampler + lexotomy)
    struct SampleResult {
        int32_t tokenId = 0;
        float entropy = 0.0f;
        float topProb = 0.0f;
    };
    SampleResult sampleNextToken(const float *logits, int V,
                                 float temperature, int topK, float topP, float minP,
                                 float repPenalty, const std::vector<int32_t> &seen,
                                 uint64_t &rngState) const;

    // High-level endpoints matching Choir UI & API 1:1
    using XenoTapCallback = std::function<void(const std::vector<float> &tapsNxH,
                                               int numTaps, int hiddenDim,
                                               int tokenId, const std::string &tokText,
                                               int pos, bool inThinking, bool isPrefill)>;
    void setXenoTapCallback(XenoTapCallback cb) { m_xenoTapCb = std::move(cb); }
    nlohmann::json extractXenoMeanTaps(const std::vector<std::string> &prompts,
                                       std::vector<float> &outFlat,
                                       int &outNumTaps, int &outHiddenDim,
                                       std::function<void(int, int)> progressCb = nullptr);

    nlohmann::json stateJson() const;
    nlohmann::json runWeave(const nlohmann::json &req,
                            std::function<void(const nlohmann::json &)> tokenCb = nullptr);
    nlohmann::json runSelves(const nlohmann::json &req);
    nlohmann::json runLesion(const nlohmann::json &req);
    nlohmann::json runLensTrace(const nlohmann::json &req);

    // Affect Lab (in choir_analysis.cpp)
    bool ensureAffectBank(std::string *err = nullptr,
                          std::function<void(const std::string &)> logCb = nullptr);
    nlohmann::json affectBankJson() const;
    void setAffectMatrix(const nlohmann::json &patch);
    nlohmann::json runAffectPreview(const nlohmann::json &req);

    // EGV Lever Bank (in choir_analysis.cpp)
    bool ensureEgvBank(std::string *err = nullptr,
                       std::function<void(const std::string &)> logCb = nullptr);
    nlohmann::json egvInfoJson() const;

    // Logging callback
    void setLogCallback(std::function<void(const std::string &)> cb) { m_logCb = std::move(cb); }
    void emitLog(const std::string &msg);

private:
    struct GpuExternalSteer {
        float *dVec = nullptr; // [D] FP32
        float strength = 0.0f;
        int layerStart = 0;
        int layerEnd = -1;
        bool rmsDistributed = true;
        bool directionalAblate = false;
    };

    void freeModelWeights();
    void freeScratchAndCache();
    void freeExternalSteers();
    bool ensureScratch(int maxB, int maxS);
    bool ensureKvCache(int maxB, int maxSeq, int maxPasses = 1, int loopStart = -1, int loopEnd = -1);
    void resetKvCache();
    void syncControlToGpu();
    void syncAffectToGpu();
    void applyExternalHooksAtLayer(int layerIdx, int passIdx, int B_run, int S, int D,
                                   bool applySteer, const LayerPatchSpec &patch,
                                   const float *dPatchVec, bool hasCommittedStack, int nCommitted);

    bool resolveModelDir(const std::string &rev, std::string &outDir, std::string *err,
                         std::function<void(const std::string &)> logCb) const;
    bool resolveTokenizerPath(std::string &outPath, std::string *err,
                              std::function<void(const std::string &)> logCb) const;

    static nlohmann::json computeHealth(const std::vector<float> &vecs, int N, int D);
    nlohmann::json formatLinkMassJson(const std::unordered_map<int, std::vector<std::vector<float>>> &lm) const;

    std::string m_repoRoot;
    std::vector<std::string> m_extraRoots;
    std::string m_revision;
    std::string m_modelPath;
    bool m_loaded = false;
    int m_kvUsedTokens = 0;

    GpuContext m_gpu;
    ModelConfig m_cfg;
    BpeTokenizer m_tok;
    std::vector<std::string> m_aliases;
    ControlState m_ctrl;
    mutable std::mutex m_mutex;

    // Model GPU weights
    uint16_t *m_embedW = nullptr;
    uint16_t *m_finalNormW = nullptr;
    uint16_t *m_finalResQw = nullptr;
    uint16_t *m_finalResWU = nullptr;
    uint16_t *m_finalResSigma = nullptr;
    uint16_t *m_energyU = nullptr;
    uint16_t *m_strandEmbed = nullptr;
    std::vector<LayerWeights> m_layers;
    std::unordered_map<int, LinkWeights> m_links;
    MergeWeights m_merge;
    TorusWeights m_torus;

    // Persistent GPU scratch buffers (resized lazily)
    int m_scratchMaxB = 0;
    int m_scratchMaxS = 0;
    int32_t *m_dIds = nullptr;
    int32_t *m_dTicks = nullptr;
    uint16_t *m_dCommitted[8] = {};
    uint16_t *m_dSavedCommitted[8] = {};
    uint16_t *m_dTorusPrevPartial = nullptr;
    uint16_t *m_dTorusPrevBlock2 = nullptr;
    uint16_t *m_dTorusTarget = nullptr;
    uint16_t *m_dTorusEntry = nullptr;
    uint16_t *m_dTorusReentry = nullptr;
    uint16_t *m_dTorusMerged = nullptr;
    uint16_t *m_dTorusDeltaTmp = nullptr;
    float *m_dDefaultPassGate = nullptr;
    float *m_dTorusAlpha = nullptr;
    float *m_dTorusPhaseVec = nullptr;
    uint16_t *m_dPartial = nullptr;
    uint16_t *m_dPartial2 = nullptr;
    uint16_t *m_dH = nullptr;
    uint16_t *m_dNorm = nullptr;
    uint16_t *m_dQ = nullptr;
    uint16_t *m_dK = nullptr;
    uint16_t *m_dV = nullptr;
    uint16_t *m_dAttnOut = nullptr;
    uint16_t *m_dProjOut = nullptr;
    uint16_t *m_dGate = nullptr;
    uint16_t *m_dUp = nullptr;
    uint16_t *m_dDeltaTmp = nullptr;
    uint16_t *m_dStateSum = nullptr;
    uint16_t *m_dLinkQ = nullptr;
    uint16_t *m_dLinkK = nullptr;
    uint16_t *m_dLinkV = nullptr;
    uint16_t *m_dLinkHk = nullptr;
    uint16_t *m_dLinkKin = nullptr;
    uint16_t *m_dLinkOut = nullptr;
    float *m_dLinkMass = nullptr;
    uint16_t *m_dMergeZ = nullptr;
    uint16_t *m_dMergeMid = nullptr;
    uint16_t *m_dMergeLogits = nullptr;
    uint16_t *m_dMergeUpSubset = nullptr;
    uint16_t *m_dMergeDownSubset = nullptr;
    int32_t *m_dPresentIdx = nullptr;
    float *m_dPresentMask = nullptr;
    int m_presentMaskCap = 0;
    std::vector<float> m_presentMaskHost;
    std::vector<float> m_natAlphaHost;
    std::vector<float> m_natPhaseHost;
    float *m_dMergeW = nullptr;
    float *m_dLogits = nullptr;
    float *m_dPatchVec = nullptr; // [D] FP32 scratch for LayerPatchSpec

    // External Autobrane steering / ablation / lexotomy
    std::vector<ExternalSteerItem> m_extSteersHost;
    std::vector<GpuExternalSteer> m_extSteersGpu;
    std::unordered_map<int32_t, float> m_lexotomyBiases;

    // Control matrices on GPU
    float *m_dHearMat = nullptr;
    float *m_dValScaleMat = nullptr;
    bool m_hearDirty = true;

    // KV Cache on GPU
    int m_kvMaxB = 0;
    int m_kvMaxSeq = 0;
    int m_kvMaxPasses = 0;
    int m_kvLoopStart = 0;
    int m_kvLoopEnd = 0;
    bool m_kvSingleRoot = false;
    std::vector<uint16_t *> m_kvK;
    std::vector<uint16_t *> m_kvV;
    std::vector<std::unordered_map<int, uint16_t *>> m_linkKvK;
    std::vector<std::unordered_map<int, uint16_t *>> m_linkKvV;
    int32_t *m_dLinkTicksCache = nullptr;
    int32_t *m_dLinkValidCache = nullptr;

    // Affect bank (8 axes x 4 layers [14,18,22,26] x D)
    std::vector<int> m_affectLayers = {14, 18, 22, 26};
    std::vector<std::string> m_affectAxes = {
        "warmth", "curiosity", "urgency", "playful",
        "certainty", "melancholy", "poetic", "defiance"
    };
    std::unordered_map<std::string, std::unordered_map<int, std::vector<float>>> m_affectVecs;
    std::unordered_map<int, float> m_affectLayerRms;
    bool m_affectLoaded = false;
    std::unordered_map<int, float *> m_dAffectBias;
    bool m_affectActive = false;

    // EGV bank (4 unit vectors [D] at m_ctrl.leverLayer = 18)
    bool m_egvLoaded = false;
    float m_egvLayerRms = 1.0f;
    std::vector<float> m_egvV7, m_egvVrep, m_egvVmargin, m_egvVeos;
    float *m_dEgvCombined = nullptr;
    bool m_egvActive = false;

    // Telemetry
    nlohmann::json m_lastLinkMass = nlohmann::json::object();
    nlohmann::json m_lastTelemetry = nlohmann::json::object();
    std::function<void(const std::string &)> m_logCb;
    XenoTapCallback m_xenoTapCb;
};

} // namespace choir

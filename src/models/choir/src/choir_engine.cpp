#include "choir_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <unordered_set>

namespace choir {

namespace {

static std::string homeDir() {
    const char *h = std::getenv("HOME");
    return h ? std::string(h) : std::string("/tmp");
}

static std::string trimStr(std::string s) {
    auto isWs = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && isWs(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && isWs(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

static bool readFileToString(const std::string &path, std::string &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return true;
}

static bool readJsonFile(const std::string &path, nlohmann::json &out, std::string *err = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "Cannot open JSON file: " + path;
        return false;
    }
    try {
        ifs >> out;
        return true;
    } catch (const std::exception &ex) {
        if (err) *err = std::string("Invalid JSON in ") + path + ": " + ex.what();
        return false;
    }
}

static std::vector<std::string> defaultAliases(const std::string &rev, int k) {
    if (k == 9) return {"Calliope", "Clio", "Urania", "Polyhymnia", "Erato", "Thalia", "Melpomene", "Euterpe", "Terpsichore"};
    if (k == 5 && rev == "main") return {"Atlas", "Lyra", "Corvus", "Wren", "Nova"};
    if (k == 4) return {"Atlas", "Lyra", "Corvus", "Wren"};
    static const char *pool[] = {"Atlas", "Lyra", "Corvus", "Wren", "Nova", "Vesper", "Orion", "Caelum", "Sable", "Lumen"};
    std::vector<std::string> out;
    for (int i = 0; i < k; ++i) {
        if (i < 10) out.push_back(pool[i]);
        else out.push_back("Self-" + std::to_string(i));
    }
    return out;
}

static uint16_t *uploadTensorBF16(const SafeTensorsFile &st, const std::string &key,
                                  GpuContext &gpu, size_t expectedElems = 0) {
    const TensorMeta *m = st.meta(key);
    if (!m) return nullptr;
    const void *src = st.dataPtr(key);
    if (!src) return nullptr;
    size_t n = size_t(m->numel());
    if (expectedElems > 0 && n != expectedElems) {
        fprintf(stderr, "[choir] Shape mismatch for %s: got %zu, expected %zu\n", key.c_str(), n, expectedElems);
    }
    uint16_t *dst = static_cast<uint16_t *>(gpuAlloc(n * sizeof(uint16_t)));
    if (m->dtype == "BF16") {
        gpuMemcpyH2D(dst, src, n * sizeof(uint16_t), gpu.stream);
    } else if (m->dtype == "F32") {
        std::vector<uint16_t> tmp(n);
        const float *fp = static_cast<const float *>(src);
        for (size_t i = 0; i < n; ++i) tmp[i] = floatToBf16(fp[i]);
        gpuMemcpyH2D(dst, tmp.data(), n * sizeof(uint16_t), gpu.stream);
    } else {
        gpuMemsetZero(dst, n * sizeof(uint16_t), gpu.stream);
    }
    return dst;
}

static uint16_t *uploadConcatBF16(const SafeTensorsFile &st, const std::string &baseKey,
                                  const std::string &growKey, GpuContext &gpu) {
    const TensorMeta *mb = st.meta(baseKey);
    if (!mb) return nullptr;
    const TensorMeta *mg = st.meta(growKey);
    size_t nb = size_t(mb->numel());
    size_t ng = mg ? size_t(mg->numel()) : 0;
    std::vector<uint16_t> buf(nb + ng);

    auto copyPart = [](const SafeTensorsFile &f, const TensorMeta *m, uint16_t *out) {
        const void *p = f.dataPtr(m->name);
        size_t n = size_t(m->numel());
        if (m->dtype == "BF16") {
            std::memcpy(out, p, n * sizeof(uint16_t));
        } else if (m->dtype == "F32") {
            const float *fp = static_cast<const float *>(p);
            for (size_t i = 0; i < n; ++i) out[i] = floatToBf16(fp[i]);
        }
    };

    copyPart(st, mb, buf.data());
    if (mg) copyPart(st, mg, buf.data() + nb);

    uint16_t *dst = static_cast<uint16_t *>(gpuAlloc(buf.size() * sizeof(uint16_t)));
    gpuMemcpyH2D(dst, buf.data(), buf.size() * sizeof(uint16_t), gpu.stream);
    return dst;
}

static float readScalar(const SafeTensorsFile &st, const std::string &key, float defVal = 0.0f) {
    const TensorMeta *m = st.meta(key);
    if (!m) return defVal;
    const void *p = st.dataPtr(key);
    if (!p) return defVal;
    if (m->dtype == "BF16") return bf16ToFloat(*static_cast<const uint16_t *>(p));
    if (m->dtype == "F32") return *static_cast<const float *>(p);
    return defVal;
}

static uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float randUniform01(uint64_t &state) {
    return float((splitmix64(state) >> 11) * (1.0 / 9007199254740992.0));
}

} // namespace


// ── Lifecycle ─────────────────────────────────────────────────────────────────

ChoirEngine::ChoirEngine() = default;

ChoirEngine::~ChoirEngine() {
    shutdown();
}

void ChoirEngine::emitLog(const std::string &msg) {
    if (m_logCb) m_logCb(msg);
}

void ChoirEngine::setExtraSearchRoots(const std::vector<std::string> &roots) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_extraRoots = roots;
}

int ChoirEngine::activeLoopPasses() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    if (m_ctrl.loopMode == "none") return 1;
    if (m_ctrl.loopPasses > 0) return m_ctrl.loopPasses;
    return std::max(1, m_cfg.torusPasses);
}

void ChoirEngine::setLoopPasses(int passes) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_ctrl.loopPasses = std::clamp(passes, 1, 64);
    if (m_ctrl.loopPasses <= 1) {
        m_ctrl.loopMode = "none";
    } else if (m_ctrl.loopMode == "none") {
        m_ctrl.loopMode = (!m_cfg.torusMode.empty() && m_cfg.torusMode != "none")
                              ? m_cfg.torusMode
                              : std::string("torus");
    }
}

bool ChoirEngine::init(const std::string &repoRoot, int preferredGpu, std::string *err) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_repoRoot = repoRoot;
    if (!gpuInit(m_gpu, preferredGpu, err)) {
        return false;
    }
    emitLog("CUDA initialized on GPU " + std::to_string(m_gpu.deviceId) + ": " + m_gpu.deviceName +
            " (" + std::to_string(m_gpu.freeMemBytes / (1024 * 1024)) + " / " +
            std::to_string(m_gpu.totalMemBytes / (1024 * 1024)) + " MiB free)");

    std::string tokPath;
    if (!resolveTokenizerPath(tokPath, err, [this](const std::string &s) { emitLog(s); })) {
        gpuShutdown(m_gpu);
        return false;
    }
    if (!m_tok.load(tokPath, err)) {
        gpuShutdown(m_gpu);
        return false;
    }
    emitLog("Loaded native SmolLM2 BPE tokenizer (" + std::to_string(m_tok.vocabSize()) + " tokens)");
    return true;
}

void ChoirEngine::freeExternalSteers() {
    gpuBindDevice(m_gpu.deviceId);
    for (auto &s : m_extSteersGpu) {
        gpuFree(s.dVec);
    }
    m_extSteersGpu.clear();
}

void ChoirEngine::shutdown() {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    freeModelWeights();
    freeScratchAndCache();
    freeExternalSteers();
    for (auto &kv : m_dAffectBias) gpuFree(kv.second);
    m_dAffectBias.clear();
    gpuFree(m_dEgvCombined);
    m_dEgvCombined = nullptr;
    gpuFree(m_dHearMat);
    m_dHearMat = nullptr;
    gpuFree(m_dValScaleMat);
    m_dValScaleMat = nullptr;
    m_affectLoaded = false;
    m_affectActive = false;
    m_egvLoaded = false;
    m_egvActive = false;
    m_kvUsedTokens = 0;
    gpuShutdown(m_gpu);
    m_loaded = false;
}

void ChoirEngine::freeModelWeights() {
    gpuFree(m_embedW); m_embedW = nullptr;
    gpuFree(m_finalNormW); m_finalNormW = nullptr;
    gpuFree(m_finalResQw); m_finalResQw = nullptr;
    gpuFree(m_finalResWU); m_finalResWU = nullptr;
    gpuFree(m_finalResSigma); m_finalResSigma = nullptr;
    gpuFree(m_energyU); m_energyU = nullptr;
    gpuFree(m_strandEmbed); m_strandEmbed = nullptr;

    for (auto &l : m_layers) {
        gpuFree(l.attnNorm); gpuFree(l.ffnNorm);
        gpuFree(l.qProj); gpuFree(l.kProj); gpuFree(l.vProj); gpuFree(l.oProj);
        gpuFree(l.qNorm); gpuFree(l.kNorm);
        gpuFree(l.gateProj); gpuFree(l.upProj); gpuFree(l.downProj);
        gpuFree(l.attnResQw); gpuFree(l.attnResWU); gpuFree(l.attnResSigma);
        gpuFree(l.mlpResQw); gpuFree(l.mlpResWU); gpuFree(l.mlpResSigma);
        gpuFree(l.dO.A); gpuFree(l.dO.B);
        gpuFree(l.dGate.A); gpuFree(l.dGate.B);
        gpuFree(l.dUp.A); gpuFree(l.dUp.B);
        gpuFree(l.dDown.A); gpuFree(l.dDown.B);
    }
    m_layers.clear();

    for (auto &kv : m_links) {
        auto &w = kv.second;
        gpuFree(w.qNorm); gpuFree(w.kvNorm);
        gpuFree(w.qProj); gpuFree(w.kProj); gpuFree(w.vProj); gpuFree(w.oProj);
        gpuFree(w.gateW); gpuFree(w.gateB);
        gpuFree(w.nullK); gpuFree(w.trunkK); gpuFree(w.srcK);
    }
    m_links.clear();

    gpuFree(m_merge.upW); m_merge.upW = nullptr;
    gpuFree(m_merge.downW); m_merge.downW = nullptr;
    m_merge.present = false;

    gpuFree(m_torus.passEmbed); m_torus.passEmbed = nullptr;
    gpuFree(m_torus.passGate); m_torus.passGate = nullptr;
    gpuFree(m_torus.bridgeNorm); m_torus.bridgeNorm = nullptr;
    gpuFree(m_torus.outA); m_torus.outA = nullptr;
    gpuFree(m_torus.outB); m_torus.outB = nullptr;
    for (auto &kv : m_torus.layerDeltas) {
        gpuFree(kv.second.oA); gpuFree(kv.second.oB);
        gpuFree(kv.second.downA); gpuFree(kv.second.downB);
    }
    m_torus.layerDeltas.clear();
    m_torus.passGateHost.clear();

    gpuFree(m_torus.v2GateBase); m_torus.v2GateBase = nullptr;
    gpuFree(m_torus.v2GatePhase); m_torus.v2GatePhase = nullptr;
    gpuFree(m_torus.v2BridgeNorm); m_torus.v2BridgeNorm = nullptr;
    gpuFree(m_torus.v2PassEmbed); m_torus.v2PassEmbed = nullptr;
    gpuFree(m_torus.v2PhaseProj); m_torus.v2PhaseProj = nullptr;
    gpuFree(m_torus.v2OutA); m_torus.v2OutA = nullptr;
    gpuFree(m_torus.v2OutB); m_torus.v2OutB = nullptr;
    for (auto &kv : m_torus.v2LayerDeltas) {
        gpuFree(kv.second.oA); gpuFree(kv.second.oB);
        gpuFree(kv.second.downA); gpuFree(kv.second.downB);
    }
    m_torus.v2LayerDeltas.clear();
    for (auto &kv : m_torus.v2LinkQ) {
        gpuFree(kv.second.A); gpuFree(kv.second.B);
    }
    m_torus.v2LinkQ.clear();
    m_torus.v2GateBaseHost.clear();
    m_torus.v2GatePhaseHost.clear();
    m_torus.v2PhaseProjHost.clear();

    gpuFree(m_torus.natBetaH); m_torus.natBetaH = nullptr;
    gpuFree(m_torus.natBetaX); m_torus.natBetaX = nullptr;
    gpuFree(m_torus.natBridgeW); m_torus.natBridgeW = nullptr;
    gpuFree(m_torus.natPhaseProj); m_torus.natPhaseProj = nullptr;
    gpuFree(m_torus.natGateBase); m_torus.natGateBase = nullptr;
    gpuFree(m_torus.natGatePhase); m_torus.natGatePhase = nullptr;
    m_torus.natGateBaseHost.clear();
    m_torus.natGatePhaseHost.clear();
    m_torus.natPhaseProjHost.clear();

    gpuFree(m_torus.museEmbed); m_torus.museEmbed = nullptr;
    for (auto &kv : m_torus.museDeltas) {
        gpuFree(kv.second.oA); gpuFree(kv.second.oB);
        gpuFree(kv.second.downA); gpuFree(kv.second.downB);
        gpuFree(kv.second.ffnGate); gpuFree(kv.second.ffnUp); gpuFree(kv.second.ffnDown);
    }
    m_torus.museDeltas.clear();
    gpuFree(m_torus.museLinkNormW); m_torus.museLinkNormW = nullptr;
    gpuFree(m_torus.museLinkWIn); m_torus.museLinkWIn = nullptr;
    gpuFree(m_torus.museLinkWOut); m_torus.museLinkWOut = nullptr;
    gpuFree(m_torus.museLinkJSym); m_torus.museLinkJSym = nullptr;
    gpuFree(m_torus.museLinkJAsym); m_torus.museLinkJAsym = nullptr;
    gpuFree(m_torus.museLinkGateU); m_torus.museLinkGateU = nullptr;
    gpuFree(m_torus.museMergeGateW); m_torus.museMergeGateW = nullptr;
    m_torus.museJSymHost.clear();
    m_torus.museJAsymHost.clear();
    m_torus.musePresent = false;
    m_torus.museLinkV2 = false;
    m_torus.museK = 0;

    m_torus.present = false;
    m_torus.version = 1;
    m_torus.maxPasses = 1;

    m_loaded = false;
}

void ChoirEngine::freeScratchAndCache() {
    gpuFree(m_dIds); m_dIds = nullptr;
    gpuFree(m_dTicks); m_dTicks = nullptr;
    for (int i = 0; i < 8; ++i) {
        gpuFree(m_dCommitted[i]); m_dCommitted[i] = nullptr;
        gpuFree(m_dSavedCommitted[i]); m_dSavedCommitted[i] = nullptr;
    }
    gpuFree(m_dTorusPrevPartial); m_dTorusPrevPartial = nullptr;
    gpuFree(m_dTorusPrevBlock2); m_dTorusPrevBlock2 = nullptr;
    gpuFree(m_dTorusTarget); m_dTorusTarget = nullptr;
    gpuFree(m_dTorusEntry); m_dTorusEntry = nullptr;
    gpuFree(m_dTorusReentry); m_dTorusReentry = nullptr;
    gpuFree(m_dTorusMerged); m_dTorusMerged = nullptr;
    gpuFree(m_dTorusDeltaTmp); m_dTorusDeltaTmp = nullptr;
    gpuFree(m_dDefaultPassGate); m_dDefaultPassGate = nullptr;
    gpuFree(m_dTorusAlpha); m_dTorusAlpha = nullptr;
    gpuFree(m_dTorusPhaseVec); m_dTorusPhaseVec = nullptr;
    gpuFree(m_dPartial); m_dPartial = nullptr;
    gpuFree(m_dPartial2); m_dPartial2 = nullptr;
    gpuFree(m_dH); m_dH = nullptr;
    gpuFree(m_dNorm); m_dNorm = nullptr;
    gpuFree(m_dQ); m_dQ = nullptr;
    gpuFree(m_dK); m_dK = nullptr;
    gpuFree(m_dV); m_dV = nullptr;
    gpuFree(m_dAttnOut); m_dAttnOut = nullptr;
    gpuFree(m_dProjOut); m_dProjOut = nullptr;
    gpuFree(m_dGate); m_dGate = nullptr;
    gpuFree(m_dUp); m_dUp = nullptr;
    gpuFree(m_dDeltaTmp); m_dDeltaTmp = nullptr;
    gpuFree(m_dStateSum); m_dStateSum = nullptr;
    gpuFree(m_dLinkQ); m_dLinkQ = nullptr;
    gpuFree(m_dLinkK); m_dLinkK = nullptr;
    gpuFree(m_dLinkV); m_dLinkV = nullptr;
    gpuFree(m_dLinkHk); m_dLinkHk = nullptr;
    gpuFree(m_dLinkKin); m_dLinkKin = nullptr;
    gpuFree(m_dLinkOut); m_dLinkOut = nullptr;
    gpuFree(m_dLinkMass); m_dLinkMass = nullptr;
    gpuFree(m_dMergeZ); m_dMergeZ = nullptr;
    gpuFree(m_dMergeMid); m_dMergeMid = nullptr;
    gpuFree(m_dMergeLogits); m_dMergeLogits = nullptr;
    gpuFree(m_dMergeUpSubset); m_dMergeUpSubset = nullptr;
    gpuFree(m_dMergeDownSubset); m_dMergeDownSubset = nullptr;
    gpuFree(m_dPresentIdx); m_dPresentIdx = nullptr;
    gpuFree(m_dPresentMask); m_dPresentMask = nullptr;
    m_presentMaskCap = 0;
    gpuFree(m_dMergeW); m_dMergeW = nullptr;
    gpuFree(m_dLogits); m_dLogits = nullptr;
    gpuFree(m_dPatchVec); m_dPatchVec = nullptr;
    m_scratchMaxB = 0;
    m_scratchMaxS = 0;

    for (auto *p : m_kvK) gpuFree(p);
    for (auto *p : m_kvV) gpuFree(p);
    m_kvK.clear();
    m_kvV.clear();
    for (auto &mp : m_linkKvK) for (auto &kv : mp) gpuFree(kv.second);
    for (auto &mp : m_linkKvV) for (auto &kv : mp) gpuFree(kv.second);
    m_linkKvK.clear();
    m_linkKvV.clear();
    gpuFree(m_dLinkTicksCache); m_dLinkTicksCache = nullptr;
    gpuFree(m_dLinkValidCache); m_dLinkValidCache = nullptr;
    m_kvMaxB = 0;
    m_kvMaxSeq = 0;
    m_kvMaxPasses = 0;
    m_kvLoopStart = 0;
    m_kvLoopEnd = 0;
}

// ── Local & HF-Cache Checkpoint / Tokenizer Resolution (Pure C++20, Zero Qt) ─

static bool hasCheckpointWeights(const std::string &dir) {
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::path(dir) / "model.safetensors", ec) ||
           std::filesystem::exists(std::filesystem::path(dir) / "overlay.safetensors", ec);
}

bool ChoirEngine::resolveTokenizerPath(std::string &outPath, std::string *err,
                                       std::function<void(const std::string &)>) const {
    std::error_code ec;
    namespace fs = std::filesystem;

    auto tryFile = [&](const fs::path &p) -> bool {
        if (!p.empty() && fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
            outPath = p.string();
            return true;
        }
        return false;
    };

    // 1. Check caller-provided extra search roots (e.g. cfg.model_dir first)
    for (const auto &root : m_extraRoots) {
        if (tryFile(fs::path(root) / "tokenizer.json")) return true;
    }

    // 2. Check m_repoRoot
    if (!m_repoRoot.empty()) {
        if (tryFile(fs::path(m_repoRoot) / "tokenizer.json")) return true;
    }

    // 3. Check HF hub cache for SmolLM2-135M
    fs::path hubBase = fs::path(homeDir()) / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M";
    std::string refHash;
    if (readFileToString((hubBase / "refs/main").string(), refHash)) {
        refHash = trimStr(refHash);
        if (tryFile(hubBase / "snapshots" / refHash / "tokenizer.json")) return true;
    }
    fs::path snaps = hubBase / "snapshots";
    if (fs::exists(snaps, ec) && fs::is_directory(snaps, ec)) {
        for (const auto &entry : fs::directory_iterator(snaps, ec)) {
            if (entry.is_directory(ec) && tryFile(entry.path() / "tokenizer.json")) return true;
        }
    }

    // 4. Fallback standard local locations
    if (tryFile(fs::path(homeDir()) / "Code/Choir/tokenizer.json")) return true;

    if (err) {
        *err = "SmolLM2 tokenizer.json not found in model_dir, repoRoot, or HuggingFace cache (" +
               hubBase.string() + ")";
    }
    return false;
}

bool ChoirEngine::resolveModelDir(const std::string &rev, std::string &outDir, std::string *err,
                                  std::function<void(const std::string &)>) const {
    std::error_code ec;
    namespace fs = std::filesystem;

    auto tryDir = [&](const std::string &cand) -> bool {
        if (!cand.empty() && hasCheckpointWeights(cand)) {
            outDir = cand;
            return true;
        }
        return false;
    };

    // 1. local:<name>
    if (rev.rfind("local:", 0) == 0) {
        std::string name = rev.substr(6);
        if (!m_repoRoot.empty() && tryDir((fs::path(m_repoRoot) / "checkpoints" / name).string())) return true;
        for (const auto &root : m_extraRoots) {
            if (tryDir((fs::path(root) / "checkpoints" / name).string())) return true;
            if (tryDir((fs::path(root) / name).string())) return true;
        }
        if (tryDir((fs::path(homeDir()) / "Code/Choir/checkpoints" / name).string())) return true;
        if (tryDir((fs::path(homeDir()) / ".local/share/autobrane/models/choir" / name).string())) return true;
        if (err) *err = "Local checkpoint not found: " + name;
        return false;
    }

    // 2. Direct path
    if (tryDir(rev)) return true;

    // 3. Subdirectory under checkpoints
    if (!m_repoRoot.empty()) {
        if (tryDir((fs::path(m_repoRoot) / "checkpoints" / rev).string())) return true;
        if (tryDir((fs::path(m_repoRoot) / rev).string())) return true;
    }
    for (const auto &root : m_extraRoots) {
        if (tryDir((fs::path(root) / "checkpoints" / rev).string())) return true;
        if (tryDir((fs::path(root) / rev).string())) return true;
    }
    if (tryDir((fs::path(homeDir()) / "Code/Choir/checkpoints" / rev).string())) return true;

    // 4. HF local hub cache
    fs::path hubBase = fs::path(homeDir()) / ".cache/huggingface/hub/models--LuxiaSL--kotodama-strands-500m";
    std::string refHash;
    if (readFileToString((hubBase / "refs" / rev).string(), refHash)) {
        refHash = trimStr(refHash);
        if (tryDir((hubBase / "snapshots" / refHash).string())) return true;
    }
    if (tryDir((hubBase / "snapshots" / rev).string())) return true;

    // Check any cached snapshot if rev == "main"
    if (rev == "main" && fs::exists(hubBase / "snapshots", ec)) {
        for (const auto &entry : fs::directory_iterator(hubBase / "snapshots", ec)) {
            if (entry.is_directory(ec) && tryDir(entry.path().string())) return true;
        }
    }

    if (err) {
        *err = "Choir checkpoint '" + rev + "' not found locally or in HuggingFace cache (" +
               hubBase.string() + ")";
    }
    return false;
}

nlohmann::json ChoirEngine::listAvailableModels() const {
    nlohmann::json out = nlohmann::json::array();
    auto addEntry = [&](const std::string &id, const std::string &label, const std::string &kind,
                        int k, const std::string &role) {
        out.push_back({
            {"id", id},
            {"label", label},
            {"kind", kind},
            {"strand_k", k},
            {"role", role},
        });
    };
    addEntry("main", "main (5S grown)", "hf", 5, "shared");
    addEntry("shared", "shared (4S)", "hf", 4, "shared");
    addEntry("private", "private (4S)", "hf", 4, "private");
    addEntry("trunk", "trunk (4S)", "hf", 4, "trunk");
    addEntry("ctrl", "ctrl (4S)", "hf", 4, "ctrl");

    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> scanDirs;
    if (!m_repoRoot.empty()) scanDirs.push_back(fs::path(m_repoRoot) / "checkpoints");
    for (const auto &r : m_extraRoots) {
        scanDirs.push_back(fs::path(r) / "checkpoints");
        scanDirs.push_back(fs::path(r));
    }
    scanDirs.push_back(fs::path(homeDir()) / "Code/Choir/checkpoints");

    std::unordered_set<std::string> seen;
    for (const auto &ckptDir : scanDirs) {
        if (!fs::exists(ckptDir, ec) || !fs::is_directory(ckptDir, ec)) continue;
        std::vector<std::string> names;
        for (const auto &entry : fs::directory_iterator(ckptDir, ec)) {
            if (entry.is_directory(ec) || entry.is_symlink(ec)) {
                names.push_back(entry.path().filename().string());
            }
        }
        std::sort(names.begin(), names.end());
        for (const auto &name : names) {
            if (!seen.insert(name).second) continue;
            fs::path sub = ckptDir / name;
            fs::path cfgPath = sub / "config.json";
            fs::path stPath = sub / "model.safetensors";
            fs::path ovPath = sub / "overlay.safetensors";
            if (!fs::exists(cfgPath, ec) || (!fs::exists(stPath, ec) && !fs::exists(ovPath, ec))) continue;
            int k = 0;
            std::string role = "local";
            nlohmann::json c;
            if (readJsonFile(cfgPath.string(), c) && c.is_object()) {
                k = c.value("strand_k", 0);
            }
            nlohmann::json m;
            if (readJsonFile((sub / "choir_meta.json").string(), m) && m.is_object()) {
                std::string r = m.value("role", std::string());
                if (!r.empty()) {
                    role = r;
                } else if (m.contains("strands") && m["strands"].is_array() && !m["strands"].empty() &&
                           m["strands"][0].is_object()) {
                    role = m["strands"][0].value("role", std::string("local"));
                }
            }
            std::string tag = (role.rfind("priv", 0) == 0) ? "PRIV"
                              : ((role.rfind("char", 0) == 0) ? "CHAR" : "SHR");
            addEntry("local:" + name, name + " (" + std::to_string(k) + "S " + tag + ")", "local", k, role);
        }
    }
    return out;
}

// ── Model Loader ──────────────────────────────────────────────────────────────

bool ChoirEngine::loadModel(const std::string &revisionOrLocal, std::string *err,
                            std::function<void(const std::string &)> logCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    auto t0 = std::chrono::steady_clock::now();

    std::string dir;
    if (!resolveModelDir(revisionOrLocal, dir, err, logCb)) {
        return false;
    }

    nlohmann::json cj;
    if (!readJsonFile(dir + "/config.json", cj, err) || !cj.is_object()) {
        if (err && err->empty()) *err = "Cannot read " + dir + "/config.json";
        return false;
    }

    std::error_code ec;
    SafeTensorsFile st;
    SafeTensorsFile ovSt;
    bool hasOverlayFile = false;
    std::string baseModelRef = cj.value("base_model", std::string());
    if (std::filesystem::exists(dir + "/model.safetensors", ec)) {
        if (!st.open(dir + "/model.safetensors", err)) {
            return false;
        }
        if (std::filesystem::exists(dir + "/overlay.safetensors", ec)) {
            if (!ovSt.open(dir + "/overlay.safetensors", err)) return false;
            hasOverlayFile = true;
        }
    } else if (std::filesystem::exists(dir + "/overlay.safetensors", ec)) {
        if (baseModelRef.empty()) {
            nlohmann::json mf;
            if (readJsonFile(dir + "/choir_meta.json", mf) && mf.is_object()) {
                baseModelRef = mf.value("base_model", std::string("main"));
            } else {
                baseModelRef = "main";
            }
        }
        std::string baseDir;
        if (!resolveModelDir(baseModelRef, baseDir, err, logCb)) return false;
        if (!st.open(baseDir + "/model.safetensors", err)) return false;
        if (!ovSt.open(dir + "/overlay.safetensors", err)) return false;
        hasOverlayFile = true;
    } else {
        if (err) *err = "No model.safetensors or overlay.safetensors found in " + dir;
        return false;
    }
    const SafeTensorsFile &torusSt = hasOverlayFile ? ovSt : st;

    freeModelWeights();
    freeScratchAndCache();
    m_affectLoaded = false;
    m_affectActive = false;
    m_egvLoaded = false;
    m_egvActive = false;

    m_cfg = ModelConfig{};
    m_cfg.rawJson = cj;
    m_cfg.hiddenSize = cj.value("hidden_size", 1024);
    m_cfg.numLayers = cj.value("num_layers", 40);
    m_cfg.numHeads = cj.value("num_attention_heads", 8);
    m_cfg.numKvHeads = cj.value("num_kv_heads", 4);
    m_cfg.headDim = cj.value("head_dim", 128);
    m_cfg.intermediateSize = cj.value("intermediate_size", 2816);
    m_cfg.vocabSize = cj.value("vocab_size", 49152);
    m_cfg.maxPos = cj.value("max_position_embeddings", 4096);
    m_cfg.ropeTheta = float(cj.value("rope_theta", 500000.0));
    m_cfg.normEps = float(cj.value("norm_eps", 1e-5));
    m_cfg.qkNorm = cj.value("qk_norm", true);
    m_cfg.tieEmbeddings = cj.value("tie_word_embeddings", true);
    m_cfg.attnRes = cj.value("attn_res", true);
    m_cfg.energySteps = cj.value("attn_res_energy_steps", 2);
    m_cfg.energyRank = cj.value("attn_res_energy_rank", 32);
    m_cfg.strandK = cj.value("strand_k", 0);
    m_cfg.strandKGrown = cj.value("strand_k_grown", 0);
    m_cfg.strandBandStart = cj.value("strand_band_start", 0);
    m_cfg.strandMergeLayer = cj.value("strand_merge_layer", 0);
    m_cfg.strandDeltaRank = cj.value("strand_delta_rank", 96);
    m_cfg.strandLinkPartners = cj.value("strand_link_partners", std::string("all"));
    m_cfg.strandBandEmbedScale = cj.value("strand_band_embed_scale", std::string("abs"));
    m_cfg.strandTeam = cj.value("strand_team", true);

    m_cfg.torusArch = cj.value("torus_arch", std::string());
    m_cfg.torusMode = cj.value("torus_mode", std::string("none"));
    m_cfg.torusVersion = cj.value("torus_version", 1);
    m_cfg.torusPasses = std::clamp(cj.value("torus_passes", 1), 1, 64);
    m_cfg.torusStart = cj.value("torus_start", m_cfg.torusMode == "torus" ? m_cfg.strandBandStart : 18);
    m_cfg.torusEnd = cj.value("torus_end", m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : 30);
    m_cfg.torusDeltaRank = cj.value("torus_delta_rank", 32);
    m_cfg.torusLinkRank = cj.value("torus_link_rank", 16);
    m_cfg.torusOutRank = cj.value("torus_out_rank", 32);
    m_cfg.torusPhaseDim = cj.value("torus_phase_dim", 16);
    m_cfg.torusEulerScale = cj.value("torus_euler_scale", false);
    m_cfg.torusFixedDt = float(cj.value("torus_fixed_dt", 0.0));
    m_cfg.torusAblationOnePass = cj.value("torus_ablation_1pass", false);
    m_cfg.baseModelRef = baseModelRef;

    m_cfg.attnResBoundaries.clear();
    if (cj.contains("attn_res_boundaries") && cj["attn_res_boundaries"].is_array()) {
        for (const auto &v : cj["attn_res_boundaries"]) {
            m_cfg.attnResBoundaries.push_back(v.get<int>());
        }
    }
    if (m_cfg.attnResBoundaries.empty()) m_cfg.attnResBoundaries = {0, 4, 10, 18, 30, 36};

    m_cfg.strandLinkLayers.clear();
    if (cj.contains("strand_link_layers") && cj["strand_link_layers"].is_array()) {
        for (const auto &v : cj["strand_link_layers"]) {
            m_cfg.strandLinkLayers.push_back(v.get<int>());
        }
    }

    const int D = m_cfg.hiddenSize;
    const int rEnergy = m_cfg.energyRank;
    const int K = m_cfg.strandK;

    // Upload global tensors
    m_embedW = uploadTensorBF16(st, "embed_tokens.weight", m_gpu);
    m_finalNormW = uploadTensorBF16(st, "norm.weight", m_gpu);
    m_energyU = uploadTensorBF16(st, "attn_res_energy_U", m_gpu);

    // Precompute final routing terms
    {
        uint16_t *qTmp = uploadTensorBF16(st, "final_res_query", m_gpu);
        uint16_t *nTmp = uploadTensorBF16(st, "final_res_norm.weight", m_gpu);
        m_finalResSigma = uploadTensorBF16(st, "final_res_energy_sigma", m_gpu);
        if (qTmp && nTmp) {
            m_finalResQw = static_cast<uint16_t *>(gpuAlloc(D * sizeof(uint16_t)));
            m_finalResWU = m_energyU ? static_cast<uint16_t *>(gpuAlloc(size_t(D) * rEnergy * sizeof(uint16_t))) : nullptr;
            kPrecomputeRouteTermsBF16(m_gpu.stream, qTmp, nTmp, m_energyU, m_finalResQw, m_finalResWU, D, rEnergy);
            gpuSync(m_gpu.stream);
        }
        gpuFree(qTmp);
        gpuFree(nTmp);
    }

    if (K > 0) {
        m_strandEmbed = uploadConcatBF16(st, "strand_embed", "strand_embed_grow", m_gpu);
    }

    // Upload 40 transformer layers + precompute AttnRes terms + StrandDeltas
    m_layers.resize(m_cfg.numLayers);
    for (int i = 0; i < m_cfg.numLayers; ++i) {
        auto &L = m_layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        L.attnNorm = uploadTensorBF16(st, p + "attn_norm.weight", m_gpu);
        L.ffnNorm = uploadTensorBF16(st, p + "ffn_norm.weight", m_gpu);
        L.qProj = uploadTensorBF16(st, p + "attn.q_proj.weight", m_gpu);
        L.kProj = uploadTensorBF16(st, p + "attn.k_proj.weight", m_gpu);
        L.vProj = uploadTensorBF16(st, p + "attn.v_proj.weight", m_gpu);
        L.oProj = uploadTensorBF16(st, p + "attn.o_proj.weight", m_gpu);
        L.qNorm = uploadTensorBF16(st, p + "attn.q_norm.weight", m_gpu);
        L.kNorm = uploadTensorBF16(st, p + "attn.k_norm.weight", m_gpu);
        L.gateProj = uploadTensorBF16(st, p + "ffn.gate_proj.weight", m_gpu);
        L.upProj = uploadTensorBF16(st, p + "ffn.up_proj.weight", m_gpu);
        L.downProj = uploadTensorBF16(st, p + "ffn.down_proj.weight", m_gpu);

        auto precompSite = [&](const std::string &prefix, uint16_t *&qw, uint16_t *&wU, uint16_t *&sig) {
            uint16_t *qt = uploadTensorBF16(st, prefix + "_query", m_gpu);
            uint16_t *nt = uploadTensorBF16(st, prefix + "_norm.weight", m_gpu);
            sig = uploadTensorBF16(st, prefix + "_energy_sigma", m_gpu);
            if (qt && nt) {
                qw = static_cast<uint16_t *>(gpuAlloc(D * sizeof(uint16_t)));
                wU = m_energyU ? static_cast<uint16_t *>(gpuAlloc(size_t(D) * rEnergy * sizeof(uint16_t))) : nullptr;
                kPrecomputeRouteTermsBF16(m_gpu.stream, qt, nt, m_energyU, qw, wU, D, rEnergy);
                gpuSync(m_gpu.stream);
            }
            gpuFree(qt);
            gpuFree(nt);
        };
        precompSite(p + "attn_res", L.attnResQw, L.attnResWU, L.attnResSigma);
        precompSite(p + "mlp_res", L.mlpResQw, L.mlpResWU, L.mlpResSigma);

        if (st.has(p + "attn.o_proj.strand_delta.A")) {
            L.hasDelta = true;
            auto loadDelta = [&](const std::string &sub, int inD, int outD, DeltaWeights &dw) {
                dw.inDim = inD;
                dw.outDim = outD;
                dw.rank = m_cfg.strandDeltaRank;
                dw.A = uploadConcatBF16(st, p + sub + ".strand_delta.A", p + sub + ".strand_delta.A_grow", m_gpu);
                dw.B = uploadConcatBF16(st, p + sub + ".strand_delta.B", p + sub + ".strand_delta.B_grow", m_gpu);
            };
            loadDelta("attn.o_proj", m_cfg.numHeads * m_cfg.headDim, D, L.dO);
            loadDelta("ffn.gate_proj", D, m_cfg.intermediateSize, L.dGate);
            loadDelta("ffn.up_proj", D, m_cfg.intermediateSize, L.dUp);
            loadDelta("ffn.down_proj", m_cfg.intermediateSize, D, L.dDown);
        }
    }

    // Upload StrandLinks
    for (int lyr : m_cfg.strandLinkLayers) {
        std::string p = "strand_links." + std::to_string(lyr) + ".";
        if (!st.has(p + "q.weight")) continue;
        LinkWeights lw{};
        lw.layerIdx = lyr;
        lw.qNorm = uploadTensorBF16(st, p + "q_norm", m_gpu);
        lw.kvNorm = uploadTensorBF16(st, p + "kv_norm", m_gpu);
        lw.qProj = uploadTensorBF16(st, p + "q.weight", m_gpu);
        lw.kProj = uploadTensorBF16(st, p + "k.weight", m_gpu);
        lw.vProj = uploadTensorBF16(st, p + "v.weight", m_gpu);
        lw.oProj = uploadTensorBF16(st, p + "o.weight", m_gpu);
        lw.gateW = uploadTensorBF16(st, p + "gate.weight", m_gpu);
        lw.gateB = uploadTensorBF16(st, p + "gate.bias", m_gpu);
        lw.nullK = uploadTensorBF16(st, p + "null_k", m_gpu);
        lw.trunkK = uploadTensorBF16(st, p + "trunk_k", m_gpu);
        lw.srcK = uploadTensorBF16(st, p + "src_k", m_gpu);
        lw.alpha = readScalar(st, p + "alpha", 0.0f);
        lw.rEma = readScalar(st, p + "r_ema", 0.0f);
        m_links[lyr] = lw;
    }

    // Upload StrandMerge
    if (st.has("strand_merge.up.weight")) {
        m_merge.present = true;
        m_merge.mlpDim = int(st.meta("strand_merge.up.weight")->shape[0]);
        m_merge.upW = uploadTensorBF16(st, "strand_merge.up.weight", m_gpu);
        m_merge.downW = uploadTensorBF16(st, "strand_merge.down.weight", m_gpu);
        m_merge.smooth = 0.1f;
    }

    // Upload optional Toroidal vertical-loop weights (v2 or legacy v1)
    auto readHostF32 = [&](const SafeTensorsFile &f, const std::string &key, std::vector<float> &dst) -> bool {
        const TensorMeta *m = f.meta(key);
        if (!m) return false;
        size_t n = size_t(m->numel());
        dst.resize(n, 0.0f);
        const void *p = f.dataPtr(key);
        if (m->dtype == "F32") {
            std::memcpy(dst.data(), p, n * sizeof(float));
        } else if (m->dtype == "BF16") {
            const uint16_t *u = static_cast<const uint16_t *>(p);
            for (size_t idx = 0; idx < n; ++idx) dst[idx] = bf16ToFloat(u[idx]);
        }
        return true;
    };

    const SafeTensorsFile &natSt = torusSt.has("torus.nat.gate_base") ? torusSt : st;
    if (natSt.has("torus.nat.gate_base")) {
        m_torus.present = true;
        m_torus.version = 2;
        m_cfg.torusVersion = 2;
        if (m_cfg.torusArch.empty()) m_cfg.torusArch = "toroid_v2_native";
        m_torus.maxPasses = m_cfg.torusPasses;
        m_torus.phaseDim = m_cfg.torusPhaseDim;
        m_torus.natBetaH = uploadTensorBF16(natSt, "torus.nat.beta_h", m_gpu);
        m_torus.natBetaX = uploadTensorBF16(natSt, "torus.nat.beta_x", m_gpu);
        m_torus.natBridgeW = uploadTensorBF16(natSt, "torus.nat.bridge_w", m_gpu);
        m_torus.natPhaseProj = uploadTensorBF16(natSt, "torus.nat.phase_proj", m_gpu);
        readHostF32(natSt, "torus.nat.phase_proj", m_torus.natPhaseProjHost);
        readHostF32(natSt, "torus.nat.gate_base", m_torus.natGateBaseHost);
        if (!m_torus.natGateBaseHost.empty()) {
            m_torus.natGateBase = static_cast<float *>(gpuAlloc(m_torus.natGateBaseHost.size() * sizeof(float)));
            gpuMemcpyH2D(m_torus.natGateBase, m_torus.natGateBaseHost.data(), m_torus.natGateBaseHost.size() * sizeof(float), m_gpu.stream);
        }
        readHostF32(natSt, "torus.nat.gate_phase", m_torus.natGatePhaseHost);
        if (!m_torus.natGatePhaseHost.empty()) {
            const TensorMeta *gpm = natSt.meta("torus.nat.gate_phase");
            if (gpm && gpm->shape.size() >= 2) m_torus.phaseDim = int(gpm->shape[1]);
            m_torus.natGatePhase = static_cast<float *>(gpuAlloc(m_torus.natGatePhaseHost.size() * sizeof(float)));
            gpuMemcpyH2D(m_torus.natGatePhase, m_torus.natGatePhaseHost.data(), m_torus.natGatePhaseHost.size() * sizeof(float), m_gpu.stream);
        }
        // Optional Phase-2 Nine Greek Muses Toroid Choir overlay on top of toroid_v2_native!
        const SafeTensorsFile &mSt = torusSt.has("muses.embed") ? torusSt : st;
        if (mSt.has("muses.embed")) {
            m_torus.musePresent = true;
            const TensorMeta *em = mSt.meta("muses.embed");
            m_torus.museK = (em && !em->shape.empty()) ? int(em->shape[0]) : std::max(1, K);
            if (m_cfg.strandK <= 0) m_cfg.strandK = m_torus.museK;
            m_cfg.torusArch = "toroid_v2_muses";
            m_torus.museEmbed = uploadTensorBF16(mSt, "muses.embed", m_gpu);
            m_torus.museLinkNormW = uploadTensorBF16(mSt, "muses.link.norm_w", m_gpu);
            m_torus.museLinkWIn = uploadTensorBF16(mSt, "muses.link.W_in", m_gpu);
            m_torus.museLinkWOut = uploadTensorBF16(mSt, "muses.link.W_out", m_gpu);
            if (const TensorMeta *wm = mSt.meta("muses.link.W_in")) {
                if (!wm->shape.empty()) m_torus.museLinkRank = int(wm->shape[0]);
            }
            if (readHostF32(mSt, "muses.link.J_sym", m_torus.museJSymHost)) {
                m_torus.museLinkJSym = static_cast<float *>(gpuAlloc(m_torus.museJSymHost.size() * sizeof(float)));
                gpuMemcpyH2D(m_torus.museLinkJSym, m_torus.museJSymHost.data(), m_torus.museJSymHost.size() * sizeof(float), m_gpu.stream);
            }
            if (readHostF32(mSt, "muses.link.J_asym", m_torus.museJAsymHost)) {
                m_torus.museLinkJAsym = static_cast<float *>(gpuAlloc(m_torus.museJAsymHost.size() * sizeof(float)));
                gpuMemcpyH2D(m_torus.museLinkJAsym, m_torus.museJAsymHost.data(), m_torus.museJAsymHost.size() * sizeof(float), m_gpu.stream);
            }
            std::vector<float> tmpF;
            if (readHostF32(mSt, "muses.link.gate_u", tmpF)) {
                m_torus.museLinkGateU = static_cast<float *>(gpuAlloc(tmpF.size() * sizeof(float)));
                gpuMemcpyH2D(m_torus.museLinkGateU, tmpF.data(), tmpF.size() * sizeof(float), m_gpu.stream);
            }
            if (readHostF32(mSt, "muses.merge.gate_w", tmpF)) {
                m_torus.museMergeGateW = static_cast<float *>(gpuAlloc(tmpF.size() * sizeof(float)));
                gpuMemcpyH2D(m_torus.museMergeGateW, tmpF.data(), tmpF.size() * sizeof(float), m_gpu.stream);
            }
            m_torus.museLinkV2 = cj.value("torus_link_v2", false);
            for (int i = m_cfg.torusStart; i < m_cfg.torusEnd; ++i) {
                std::string mp = "muses.delta." + std::to_string(i) + ".";
                std::string fp = "muses.ffn." + std::to_string(i) + ".";
                bool hasDelta = mSt.has(mp + "o_A");
                bool hasFfn = mSt.has(fp + "gate_proj") && mSt.has(fp + "up_proj") && mSt.has(fp + "down_proj");
                if (!hasDelta && !hasFfn) continue;
                TorusLayerDelta td{};
                if (hasDelta) {
                    if (const TensorMeta *dm = mSt.meta(mp + "o_A")) {
                        if (dm->shape.size() >= 2) td.rank = int(dm->shape[1]);
                    }
                    m_torus.museDeltaRank = std::max(m_torus.museDeltaRank, td.rank);
                    td.oA = uploadTensorBF16(mSt, mp + "o_A", m_gpu);
                    td.oB = uploadTensorBF16(mSt, mp + "o_B", m_gpu);
                    if (mSt.has(mp + "down_A") && mSt.has(mp + "down_B")) {
                        td.downA = uploadTensorBF16(mSt, mp + "down_A", m_gpu);
                        td.downB = uploadTensorBF16(mSt, mp + "down_B", m_gpu);
                    }
                }
                if (hasFfn) {
                    m_torus.museLinkV2 = true;
                    if (const TensorMeta *gm = mSt.meta(fp + "gate_proj")) {
                        if (gm->shape.size() >= 2) td.ffnSize = int(gm->shape[1]);
                    }
                    td.ffnGate = uploadTensorBF16(mSt, fp + "gate_proj", m_gpu);
                    td.ffnUp = uploadTensorBF16(mSt, fp + "up_proj", m_gpu);
                    td.ffnDown = uploadTensorBF16(mSt, fp + "down_proj", m_gpu);
                }
                m_torus.museDeltas[i] = td;
            }
        }
    } else if (torusSt.has("torus.v2.gate_base")) {
        m_torus.present = true;
        m_torus.version = 2;
        m_cfg.torusVersion = 2;
        m_torus.maxPasses = m_cfg.torusPasses;
        m_torus.phaseDim = m_cfg.torusPhaseDim;
        m_torus.linkRank = m_cfg.torusLinkRank;
        m_torus.outRank = m_cfg.torusOutRank;

        readHostF32(torusSt, "torus.v2.gate_base", m_torus.v2GateBaseHost);
        if (!m_torus.v2GateBaseHost.empty()) {
            m_torus.v2GateBase = static_cast<float *>(gpuAlloc(m_torus.v2GateBaseHost.size() * sizeof(float)));
            gpuMemcpyH2D(m_torus.v2GateBase, m_torus.v2GateBaseHost.data(), m_torus.v2GateBaseHost.size() * sizeof(float), m_gpu.stream);
        }
        readHostF32(torusSt, "torus.v2.gate_phase", m_torus.v2GatePhaseHost);
        if (!m_torus.v2GatePhaseHost.empty()) {
            const TensorMeta *gpm = torusSt.meta("torus.v2.gate_phase");
            if (gpm && gpm->shape.size() >= 2) m_torus.phaseDim = int(gpm->shape[1]);
            m_torus.v2GatePhase = static_cast<float *>(gpuAlloc(m_torus.v2GatePhaseHost.size() * sizeof(float)));
            gpuMemcpyH2D(m_torus.v2GatePhase, m_torus.v2GatePhaseHost.data(), m_torus.v2GatePhaseHost.size() * sizeof(float), m_gpu.stream);
        }
        readHostF32(torusSt, "torus.v2.phase_proj", m_torus.v2PhaseProjHost);
        m_torus.v2PhaseProj = uploadTensorBF16(torusSt, "torus.v2.phase_proj", m_gpu);
        m_torus.v2PassEmbed = uploadTensorBF16(torusSt, "torus.v2.pass_embed", m_gpu);
        m_torus.v2BridgeNorm = uploadTensorBF16(torusSt, "torus.v2.bridge_norm", m_gpu);
        if (torusSt.has("torus.v2.out_A") && torusSt.has("torus.v2.out_B")) {
            const TensorMeta *oam = torusSt.meta("torus.v2.out_A");
            if (oam && oam->shape.size() >= 2) m_torus.outRank = int(oam->shape[1]);
            m_torus.v2OutA = uploadTensorBF16(torusSt, "torus.v2.out_A", m_gpu);
            m_torus.v2OutB = uploadTensorBF16(torusSt, "torus.v2.out_B", m_gpu);
        }
        for (int i = m_cfg.torusStart; i < m_cfg.torusEnd; ++i) {
            std::string tp = "layers." + std::to_string(i) + ".torus.v2.";
            if (!torusSt.has(tp + "o_A")) continue;
            TorusLayerDelta td{};
            const TensorMeta *tm = torusSt.meta(tp + "o_A");
            td.rank = (tm && tm->shape.size() >= 2) ? int(tm->shape[1]) : m_cfg.torusDeltaRank;
            td.oA = uploadTensorBF16(torusSt, tp + "o_A", m_gpu);
            td.oB = uploadTensorBF16(torusSt, tp + "o_B", m_gpu);
            td.downA = uploadTensorBF16(torusSt, tp + "down_A", m_gpu);
            td.downB = uploadTensorBF16(torusSt, tp + "down_B", m_gpu);
            m_torus.v2LayerDeltas[i] = td;
        }
        for (int lyr : m_cfg.strandLinkLayers) {
            std::string lp = "strand_links." + std::to_string(lyr) + ".torus.v2.";
            if (!torusSt.has(lp + "q_A")) continue;
            DeltaWeights dw{};
            const TensorMeta *lm = torusSt.meta(lp + "q_A");
            dw.rank = (lm && lm->shape.size() >= 2) ? int(lm->shape[1]) : m_cfg.torusLinkRank;
            dw.inDim = D;
            dw.outDim = m_cfg.numHeads * m_cfg.headDim;
            dw.A = uploadTensorBF16(torusSt, lp + "q_A", m_gpu);
            dw.B = uploadTensorBF16(torusSt, lp + "q_B", m_gpu);
            m_torus.v2LinkQ[lyr] = dw;
        }
    } else if (torusSt.has("torus.pass_gate")) {
        m_torus.present = true;
        m_torus.version = 1;
        const TensorMeta *gm = torusSt.meta("torus.pass_gate");
        m_torus.maxPasses = (gm && !gm->shape.empty()) ? int(gm->shape[0]) : m_cfg.torusPasses;
        m_torus.passEmbed = uploadTensorBF16(torusSt, "torus.pass_embed", m_gpu);
        m_torus.bridgeNorm = uploadTensorBF16(torusSt, "torus.bridge_norm", m_gpu);
        if (torusSt.has("torus.out_A") && torusSt.has("torus.out_B")) {
            m_torus.outRank = int(torusSt.meta("torus.out_A")->shape[1]);
            m_torus.outA = uploadTensorBF16(torusSt, "torus.out_A", m_gpu);
            m_torus.outB = uploadTensorBF16(torusSt, "torus.out_B", m_gpu);
        }

        readHostF32(torusSt, "torus.pass_gate", m_torus.passGateHost);
        m_torus.passGate = static_cast<float *>(gpuAlloc(m_torus.passGateHost.size() * sizeof(float)));
        gpuMemcpyH2D(m_torus.passGate, m_torus.passGateHost.data(), m_torus.passGateHost.size() * sizeof(float), m_gpu.stream);

        for (int i = m_cfg.torusStart; i < m_cfg.torusEnd; ++i) {
            std::string tp = "layers." + std::to_string(i) + ".torus.";
            if (!torusSt.has(tp + "o_A")) continue;
            TorusLayerDelta td{};
            td.rank = m_cfg.torusDeltaRank;
            td.oA = uploadTensorBF16(torusSt, tp + "o_A", m_gpu);
            td.oB = uploadTensorBF16(torusSt, tp + "o_B", m_gpu);
            td.downA = uploadTensorBF16(torusSt, tp + "down_A", m_gpu);
            td.downB = uploadTensorBF16(torusSt, tp + "down_B", m_gpu);
            m_torus.layerDeltas[i] = td;
        }
    }

    gpuSync(m_gpu.stream);


    // Load aliases (prefer config.json strand_names, then aliases.json, then defaultAliases)
    const int effK = m_cfg.strandK;
    m_aliases = defaultAliases(revisionOrLocal, effK);
    if (cj.contains("strand_names") && cj["strand_names"].is_array()) {
        const auto &arr = cj["strand_names"];
        if (int(arr.size()) == effK) {
            m_aliases.clear();
            for (const auto &v : arr) m_aliases.push_back(v.get<std::string>());
        }
    }
    nlohmann::json af;
    if (readJsonFile(dir + "/aliases.json", af) && af.is_array() && int(af.size()) == effK) {
        m_aliases.clear();
        for (const auto &v : af) m_aliases.push_back(v.get<std::string>());
    }

    m_revision = revisionOrLocal;
    m_modelPath = dir;
    m_loaded = true;
    resetControl();
    gpuQueryMem(m_gpu);

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    emitLog("Loaded " + revisionOrLocal + " (" + std::to_string(effK) + " strands, " +
            std::to_string(m_cfg.numLayers) + "L) directly into CUDA BF16 in " +
            std::to_string(int(ms)) + " ms (" +
            std::to_string((m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024 * 1024)) + " MiB VRAM used)");
    return true;
}

bool ChoirEngine::ensureScratch(int maxB, int maxS) {
    if (maxB <= m_scratchMaxB && maxS <= m_scratchMaxS) return true;
    int newB = std::max(maxB, std::max(m_cfg.strandK, 1));
    int newS = std::max(maxS, 256);
    if (newS < m_scratchMaxS) newS = m_scratchMaxS;
    if (newB < m_scratchMaxB) newB = m_scratchMaxB;

    // Free old scratch
    gpuFree(m_dIds); gpuFree(m_dTicks);
    for (int i = 0; i < 8; ++i) {
        gpuFree(m_dCommitted[i]); m_dCommitted[i] = nullptr;
        gpuFree(m_dSavedCommitted[i]); m_dSavedCommitted[i] = nullptr;
    }
    gpuFree(m_dTorusPrevPartial); gpuFree(m_dTorusPrevBlock2); gpuFree(m_dTorusTarget);
    gpuFree(m_dTorusEntry); gpuFree(m_dTorusReentry);
    gpuFree(m_dTorusMerged); gpuFree(m_dTorusDeltaTmp); gpuFree(m_dDefaultPassGate);
    gpuFree(m_dTorusAlpha); gpuFree(m_dTorusPhaseVec);
    gpuFree(m_dPartial); gpuFree(m_dPartial2); gpuFree(m_dH); gpuFree(m_dNorm);
    gpuFree(m_dQ); gpuFree(m_dK); gpuFree(m_dV); gpuFree(m_dAttnOut); gpuFree(m_dProjOut);
    gpuFree(m_dGate); gpuFree(m_dUp); gpuFree(m_dDeltaTmp); gpuFree(m_dStateSum);
    gpuFree(m_dLinkQ); gpuFree(m_dLinkK); gpuFree(m_dLinkV);
    gpuFree(m_dLinkHk); gpuFree(m_dLinkKin); gpuFree(m_dLinkOut); gpuFree(m_dLinkMass);
    gpuFree(m_dMergeZ); gpuFree(m_dMergeMid); gpuFree(m_dMergeLogits);
    gpuFree(m_dMergeUpSubset); gpuFree(m_dMergeDownSubset); gpuFree(m_dPresentIdx);
    gpuFree(m_dMergeW); gpuFree(m_dLogits); gpuFree(m_dPatchVec);

    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int K = std::max(1, m_cfg.strandK);
    const int rank = std::max(1, m_cfg.strandDeltaRank);
    const int tRank = std::max({96, m_cfg.torusDeltaRank, m_cfg.torusLinkRank, m_cfg.torusOutRank, m_torus.museDeltaRank, m_torus.museLinkRank});
    size_t BS = size_t(newB) * newS;

    m_dIds = static_cast<int32_t *>(gpuAlloc(BS * sizeof(int32_t)));
    m_dTicks = static_cast<int32_t *>(gpuAlloc(BS * sizeof(int32_t)));
    for (int i = 0; i < 8; ++i) {
        m_dCommitted[i] = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
        m_dSavedCommitted[i] = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    }
    m_dTorusPrevPartial = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusPrevBlock2 = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusTarget = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusEntry = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusReentry = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusMerged = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusDeltaTmp = static_cast<uint16_t *>(gpuAlloc(BS * tRank * sizeof(uint16_t)));
    m_dDefaultPassGate = static_cast<float *>(gpuAlloc(size_t(K) * sizeof(float)));
    m_dTorusAlpha = static_cast<float *>(gpuAlloc(size_t(std::max(K, D)) * sizeof(float)));
    m_dTorusPhaseVec = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
    {
        // Gentle default gate (0.25 -> tanh(0.25)=0.245) when user toggles LOOP 2/3 live on an untrained base model
        std::vector<float> dg(K, 0.25f);
        gpuMemcpyH2D(m_dDefaultPassGate, dg.data(), dg.size() * sizeof(float), m_gpu.stream);
    }
    m_dPartial = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dPartial2 = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dH = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dNorm = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dQ = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dK = static_cast<uint16_t *>(gpuAlloc(BS * Hkv * Dh * sizeof(uint16_t)));
    m_dV = static_cast<uint16_t *>(gpuAlloc(BS * Hkv * Dh * sizeof(uint16_t)));
    m_dAttnOut = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dProjOut = static_cast<uint16_t *>(gpuAlloc(BS * std::max(D, FFN) * sizeof(uint16_t)));
    m_dGate = static_cast<uint16_t *>(gpuAlloc(BS * FFN * sizeof(uint16_t)));
    m_dUp = static_cast<uint16_t *>(gpuAlloc(BS * FFN * sizeof(uint16_t)));
    m_dDeltaTmp = static_cast<uint16_t *>(gpuAlloc(BS * rank * sizeof(uint16_t)));
    m_dStateSum = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));

    m_dLinkQ = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkK = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkV = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkHk = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dLinkKin = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dLinkOut = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkMass = static_cast<float *>(gpuAlloc(BS * Hq * (K + 1) * sizeof(float)));

    int mlpDim = m_merge.present ? m_merge.mlpDim : 256;
    m_dMergeZ = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * K * D * sizeof(uint16_t)));
    m_dMergeMid = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * mlpDim * sizeof(uint16_t)));
    m_dMergeLogits = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * K * sizeof(uint16_t)));
    m_dMergeUpSubset = static_cast<uint16_t *>(gpuAlloc(size_t(mlpDim) * K * D * sizeof(uint16_t)));
    m_dMergeDownSubset = static_cast<uint16_t *>(gpuAlloc(size_t(K) * mlpDim * sizeof(uint16_t)));
    m_dPresentIdx = static_cast<int32_t *>(gpuAlloc(size_t(K) * sizeof(int32_t)));
    m_dMergeW = static_cast<float *>(gpuAlloc(BS * K * sizeof(float)));
    m_dLogits = static_cast<float *>(gpuAlloc(size_t(newB) * m_cfg.vocabSize * sizeof(float)));
    m_dPatchVec = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));

    m_scratchMaxB = newB;
    m_scratchMaxS = newS;
    return true;
}

bool ChoirEngine::ensureKvCache(int maxB, int maxSeq, int maxPasses, int loopStart, int loopEnd) {
    maxPasses = std::clamp(maxPasses, 1, 64);
    const int nL = m_cfg.numLayers;
    const int reqLS = (loopStart >= 0) ? loopStart : m_cfg.strandBandStart;
    const int reqLE = (loopEnd > 0) ? loopEnd : (m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : nL);
    bool bandCovered = (maxPasses <= 1) || (m_kvMaxPasses >= maxPasses && reqLS >= m_kvLoopStart && reqLE <= m_kvLoopEnd);
    if (maxB <= m_kvMaxB && maxSeq <= m_kvMaxSeq && maxPasses <= m_kvMaxPasses && bandCovered) return true;

    int newB = std::max(maxB, std::max(m_cfg.strandK, 1));
    int newSeq = std::max(maxSeq, 256);
    int newP = std::max(maxPasses, std::max(m_kvMaxPasses, 1));
    if (newSeq < m_kvMaxSeq) newSeq = m_kvMaxSeq;
    if (newB < m_kvMaxB) newB = m_kvMaxB;
    int newLS = (m_kvMaxPasses > 1) ? std::min(reqLS, m_kvLoopStart) : reqLS;
    int newLE = (m_kvMaxPasses > 1) ? std::max(reqLE, m_kvLoopEnd) : reqLE;

    for (auto *p : m_kvK) gpuFree(p);
    for (auto *p : m_kvV) gpuFree(p);
    m_kvK.clear();
    m_kvV.clear();
    for (auto &mp : m_linkKvK) for (auto &kv : mp) gpuFree(kv.second);
    for (auto &mp : m_linkKvV) for (auto &kv : mp) gpuFree(kv.second);
    m_linkKvK.clear();
    m_linkKvV.clear();
    gpuFree(m_dLinkTicksCache);
    gpuFree(m_dLinkValidCache);

    const int Hkv = m_cfg.numKvHeads;
    const int Hq = m_cfg.numHeads;
    const int Dh = m_cfg.headDim;

    m_kvK.resize(size_t(newP) * nL, nullptr);
    m_kvV.resize(size_t(newP) * nL, nullptr);
    size_t layerBytes = size_t(newB) * Hkv * newSeq * Dh * sizeof(uint16_t);
    for (int p = 0; p < newP; ++p) {
        for (int i = 0; i < nL; ++i) {
            // Pass 0 needs all layers; extra passes p>=1 only allocate the active looped range [newLS, newLE)
            if (p > 0 && (i < newLS || i >= newLE)) continue;
            m_kvK[size_t(p) * nL + i] = static_cast<uint16_t *>(gpuAlloc(layerBytes));
            m_kvV[size_t(p) * nL + i] = static_cast<uint16_t *>(gpuAlloc(layerBytes));
        }
    }

    m_linkKvK.resize(newP);
    m_linkKvV.resize(newP);
    size_t linkBytes = size_t(newB) * Hq * newSeq * Dh * sizeof(uint16_t);
    for (int p = 0; p < newP; ++p) {
        for (int lyr : m_cfg.strandLinkLayers) {
            // Pass 0 needs all links; extra passes p>=1 only need links inside [newLS, newLE)
            if (p > 0 && (lyr < newLS || lyr >= newLE)) continue;
            m_linkKvK[p][lyr] = static_cast<uint16_t *>(gpuAlloc(linkBytes));
            m_linkKvV[p][lyr] = static_cast<uint16_t *>(gpuAlloc(linkBytes));
        }
    }
    m_dLinkTicksCache = static_cast<int32_t *>(gpuAlloc(size_t(newB) * newSeq * sizeof(int32_t)));
    m_dLinkValidCache = static_cast<int32_t *>(gpuAlloc(size_t(newB) * newSeq * sizeof(int32_t)));

    m_kvMaxB = newB;
    m_kvMaxSeq = newSeq;
    m_kvMaxPasses = newP;
    m_kvLoopStart = newLS;
    m_kvLoopEnd = newLE;
    return true;
}

void ChoirEngine::resetKvCache() {
    m_kvUsedTokens = 0;
    if (m_dLinkValidCache && m_kvMaxB > 0 && m_kvMaxSeq > 0) {
        gpuMemsetZero(m_dLinkValidCache, size_t(m_kvMaxB) * m_kvMaxSeq * sizeof(int32_t), m_gpu.stream);
    }
}


void ChoirEngine::clearKvCache() {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    resetKvCache();
}

// ── Control State ─────────────────────────────────────────────────────────────

ControlState ChoirEngine::controlState() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    return m_ctrl;
}

void ChoirEngine::resetControl() {
    m_ctrl = ControlState{};
    m_ctrl.energySteps = m_cfg.energySteps;
    m_hearDirty = true;
    m_affectActive = false;
    m_egvActive = false;
}

void ChoirEngine::setExternalSteers(const std::vector<ExternalSteerItem> &items) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_extSteersHost = items;
    freeExternalSteers();
    if (!m_loaded || items.empty()) return;
    gpuBindDevice(m_gpu.deviceId);
    const int D = m_cfg.hiddenSize;
    for (const auto &it : items) {
        if (int(it.direction.size()) != D) continue;
        if (!it.directionalAblate && std::fabs(it.strength) < 1e-6f) continue;
        // Normalize unit direction
        std::vector<float> u = it.direction;
        double n2 = 0.0;
        for (float v : u) n2 += double(v) * double(v);
        if (n2 < 1e-12) continue;
        float invN = float(1.0 / std::sqrt(n2));
        for (float &v : u) v *= invN;

        GpuExternalSteer gs{};
        gs.dVec = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        gpuMemcpyH2D(gs.dVec, u.data(), size_t(D) * sizeof(float), m_gpu.stream);
        gs.strength = it.strength;
        gs.layerStart = it.layerStart;
        gs.layerEnd = it.layerEnd;
        gs.rmsDistributed = it.rmsDistributed;
        gs.directionalAblate = it.directionalAblate;
        m_extSteersGpu.push_back(gs);
    }
}

void ChoirEngine::setLexotomy(const std::vector<int32_t> &tokenIds, const std::vector<float> &biases) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_lexotomyBiases.clear();
    const size_t n = std::min(tokenIds.size(), biases.size());
    for (size_t i = 0; i < n; ++i) {
        m_lexotomyBiases[tokenIds[i]] = biases[i];
    }
}

void ChoirEngine::setControl(const nlohmann::json &patch) {
    bool needEgvBuild = false;
    bool hasAffectPatch = false;
    nlohmann::json affectPatch;
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        gpuBindDevice(m_gpu.deviceId);
        if (patch.value("reset", false)) {
            resetControl();
        }
        if (patch.contains("strand_cut") && patch["strand_cut"].is_boolean())
            m_ctrl.strandCut = patch["strand_cut"].get<bool>();
        if (patch.contains("strand_delta_off") && patch["strand_delta_off"].is_boolean())
            m_ctrl.strandDeltaOff = patch["strand_delta_off"].get<bool>();
        if (patch.contains("energy_steps") && patch["energy_steps"].is_number())
            m_ctrl.energySteps = std::clamp(patch["energy_steps"].get<int>(), 0, 6);
        if (patch.contains("loop_passes") && patch["loop_passes"].is_number())
            m_ctrl.loopPasses = std::clamp(patch["loop_passes"].get<int>(), 0, 64);
        if (patch.contains("loop_mode") && patch["loop_mode"].is_string())
            m_ctrl.loopMode = patch["loop_mode"].get<std::string>();
        if (patch.contains("loop_fixed_dt") && patch["loop_fixed_dt"].is_number())
            m_ctrl.loopFixedDt = patch["loop_fixed_dt"].get<float>();

        if (patch.contains("strand_hear")) {
            m_ctrl.hear.clear();
            if (patch["strand_hear"].is_array()) {
                for (const auto &rv : patch["strand_hear"]) {
                    std::vector<float> row;
                    if (rv.is_array()) {
                        for (const auto &cv : rv) row.push_back(cv.is_number() ? cv.get<float>() : 1.0f);
                    }
                    m_ctrl.hear.push_back(std::move(row));
                }
            }
            m_hearDirty = true;
        }
        if (patch.contains("value_off")) {
            m_ctrl.valueOff.clear();
            if (patch["value_off"].is_array()) {
                for (const auto &v : patch["value_off"]) {
                    if (v.is_number()) m_ctrl.valueOff.push_back(v.get<int>());
                }
            }
            m_hearDirty = true;
        }
        if (patch.contains("value_mask")) {
            m_ctrl.valueMask.clear();
            if (patch["value_mask"].is_array()) {
                for (const auto &rv : patch["value_mask"]) {
                    std::vector<float> row;
                    if (rv.is_array()) {
                        for (const auto &cv : rv) row.push_back(cv.is_number() ? cv.get<float>() : 1.0f);
                    }
                    m_ctrl.valueMask.push_back(std::move(row));
                }
            }
            m_hearDirty = true;
        }
        if (patch.contains("present")) {
            m_ctrl.present.clear();
            if (patch["present"].is_array()) {
                for (const auto &v : patch["present"]) {
                    if (v.is_number()) m_ctrl.present.push_back(v.get<int>());
                }
            }
        }
        if (patch.contains("mix")) {
            m_ctrl.mix.clear();
            if (patch["mix"].is_array()) {
                for (const auto &v : patch["mix"]) {
                    if (v.is_number()) m_ctrl.mix.push_back(v.get<float>());
                }
            }
        }
        if (patch.contains("v7") && patch["v7"].is_number()) m_ctrl.v7 = patch["v7"].get<float>();
        if (patch.contains("vrep") && patch["vrep"].is_number()) m_ctrl.vrep = patch["vrep"].get<float>();
        if (patch.contains("vmargin") && patch["vmargin"].is_number()) m_ctrl.vmargin = patch["vmargin"].get<float>();
        if (patch.contains("veos") && patch["veos"].is_number()) m_ctrl.veos = patch["veos"].get<float>();
        if (patch.contains("lever_k") && patch["lever_k"].is_number()) m_ctrl.leverK = patch["lever_k"].get<float>();
        if (patch.contains("lever_n") && patch["lever_n"].is_number()) m_ctrl.leverN = patch["lever_n"].get<float>();
        if (patch.contains("lever_s") && patch["lever_s"].is_number()) m_ctrl.leverS = patch["lever_s"].get<float>();
        if (patch.contains("lever_layer") && patch["lever_layer"].is_number()) {
            int nl = patch["lever_layer"].get<int>();
            if (nl != m_ctrl.leverLayer) {
                m_ctrl.leverLayer = nl;
                m_egvLoaded = false;
            }
        }

        if (patch.contains("affect") && patch["affect"].is_object()) {
            hasAffectPatch = true;
            affectPatch = patch["affect"];
        } else if (patch.contains("matrix") && patch["matrix"].is_object()) {
            hasAffectPatch = true;
            affectPatch = patch;
        }

        float w7 = m_ctrl.v7 + m_ctrl.leverN;
        float wrep = m_ctrl.vrep + m_ctrl.leverK;
        float wm = m_ctrl.vmargin + m_ctrl.leverS;
        float we = m_ctrl.veos;
        bool wantEgv = (std::fabs(w7) > 1e-6f || std::fabs(wrep) > 1e-6f ||
                        std::fabs(wm) > 1e-6f || std::fabs(we) > 1e-6f);
        if (wantEgv && !m_egvLoaded && m_loaded) {
            needEgvBuild = true;
        } else if (m_egvLoaded) {
            const int D = m_cfg.hiddenSize;
            m_egvActive = wantEgv;
            if (m_egvActive) {
                if (!m_dEgvCombined) m_dEgvCombined = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
                std::vector<float> comb(D, 0.0f);
                for (int d = 0; d < D; ++d) {
                    comb[d] = w7 * m_egvV7[d] + wrep * m_egvVrep[d] + wm * m_egvVmargin[d] + we * m_egvVeos[d];
                }
                gpuMemcpyH2D(m_dEgvCombined, comb.data(), size_t(D) * sizeof(float), m_gpu.stream);
            }
        }
    }

    if (needEgvBuild && ensureEgvBank()) {
        std::lock_guard<std::mutex> lk(m_mutex);
        gpuBindDevice(m_gpu.deviceId);
        const int D = m_cfg.hiddenSize;
        float w7 = m_ctrl.v7 + m_ctrl.leverN;
        float wrep = m_ctrl.vrep + m_ctrl.leverK;
        float wm = m_ctrl.vmargin + m_ctrl.leverS;
        float we = m_ctrl.veos;
        m_egvActive = (std::fabs(w7) > 1e-6f || std::fabs(wrep) > 1e-6f ||
                       std::fabs(wm) > 1e-6f || std::fabs(we) > 1e-6f);
        if (m_egvActive) {
            if (!m_dEgvCombined) m_dEgvCombined = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
            std::vector<float> comb(D, 0.0f);
            for (int d = 0; d < D; ++d) {
                comb[d] = w7 * m_egvV7[d] + wrep * m_egvVrep[d] + wm * m_egvVmargin[d] + we * m_egvVeos[d];
            }
            gpuMemcpyH2D(m_dEgvCombined, comb.data(), size_t(D) * sizeof(float), m_gpu.stream);
        }
    }
    if (hasAffectPatch) {
        setAffectMatrix(affectPatch);
    }
}

void ChoirEngine::applyExternalHooksAtLayer(int layerIdx, int passIdx, int B_run, int S, int D,
                                            bool applySteer, const LayerPatchSpec &patch,
                                            const float *dPatchVec, bool hasCommittedStack,
                                            int nCommitted) {
    const int Nt = B_run * S;
    if (passIdx == 0 && applySteer && !m_extSteersGpu.empty()) {
        for (const auto &st : m_extSteersGpu) {
            int lEnd = (st.layerEnd < 0) ? (m_cfg.numLayers - 1) : st.layerEnd;
            if (layerIdx < st.layerStart || layerIdx > lEnd) continue;
            if (st.directionalAblate) {
                if (hasCommittedStack && nCommitted > 0) {
                    // Ablate full residual (sum(committed) + partial) cleanly by zero-projecting m_dStateSum
                    // and subtracting the component from m_dPartial:
                    // First ablate partial directly; for committed blocks, approximate via partial shift
                    kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, Nt * D);
                    // Wait: simpler & exact without extra kernel: ablate m_dCommitted[c] and m_dPartial!
                    for (int c = 0; c < nCommitted; ++c) {
                        kDirectionalAblateBF16(m_gpu.stream, m_dCommitted[c], st.dVec, Nt, D);
                    }
                    kDirectionalAblateBF16(m_gpu.stream, m_dPartial, st.dVec, Nt, D);
                } else {
                    kDirectionalAblateBF16(m_gpu.stream, m_dPartial, st.dVec, Nt, D);
                }
            } else if (std::fabs(st.strength) >= 1e-6f) {
                int span = std::max(1, lEnd - st.layerStart + 1);
                if (st.rmsDistributed) {
                    float perLayer = st.strength * std::sqrt(float(D)) / float(span);
                    kAddRmsScaledVecBF16(m_gpu.stream, m_dPartial, st.dVec, Nt, D, perLayer);
                } else {
                    float perLayer = st.strength / float(span);
                    kAddBroadcastVecBF16(m_gpu.stream, m_dPartial, st.dVec, Nt, D, perLayer);
                }
            }
        }
    }

    // Apply single-token SelfIE replacement or Jacobian JVP additive perturbation
    if (passIdx == 0 && dPatchVec && patch.layer == layerIdx &&
        patch.tokenPos >= 0 && patch.tokenPos < S) {
        if (patch.replaceRmsMatched) {
            if (hasCommittedStack && nCommitted > 0) {
                kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, Nt * D);
                // Replace the combined residual at tokenPos by computing target into m_dStateSum,
                // then zeroing committed blocks at tokenPos via scaling and writing m_dPartial!
                // Even simpler: compute replacement on m_dStateSum and copy into m_dPartial while
                // subtracting the previous committed contribution via a tiny loop on host? No — keep 100% GPU:
                // Replace m_dPartial with RMS-matched target matched to m_dStateSum, and for Block AttnRes
                // apply replace on m_dPartial (post-layer residual contribution) + scale committed?
                // Actually: zeroing m_dCommitted[0..nCommitted-1] at tokenPos using kReplaceTokenRmsMatchedBF16(scale=0)
                // and putting RMS-matched target (matched to m_dStateSum) into m_dPartial is 100% exact on GPU!
                kReplaceTokenRmsMatchedBF16(m_gpu.stream, m_dStateSum, dPatchVec, B_run, S, D, patch.tokenPos, patch.scale, true);
                for (int c = 0; c < nCommitted; ++c) {
                    kReplaceTokenRmsMatchedBF16(m_gpu.stream, m_dCommitted[c], dPatchVec, B_run, S, D, patch.tokenPos, 0.0f, false);
                }
                // Copy replaced token rows from m_dStateSum into m_dPartial
                for (int b = 0; b < B_run; ++b) {
                    size_t off = (size_t(b) * S + patch.tokenPos) * D;
                    gpuMemcpyD2D(m_dPartial + off, m_dStateSum + off, size_t(D) * sizeof(uint16_t), m_gpu.stream);
                }
            } else {
                kReplaceTokenRmsMatchedBF16(m_gpu.stream, m_dPartial, dPatchVec, B_run, S, D, patch.tokenPos, patch.scale, true);
            }
        } else {
            // Additive delta on m_dPartial adds exact `scale * delta` to `sum(committed) + partial`!
            kAddTokenDeltaBF16(m_gpu.stream, m_dPartial, dPatchVec, B_run, S, D, patch.tokenPos, patch.scale);
        }
    }
}

bool ChoirEngine::projectHiddenToLogits(const float *hiddenF32, int nRows, bool applyFinalNorm,
                                        std::vector<float> &logitsOut, std::string *err) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    if (!m_loaded || !m_embedW) {
        if (err) *err = "No model loaded";
        return false;
    }
    if (nRows <= 0 || !hiddenF32) {
        logitsOut.clear();
        return true;
    }
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    const int chunk = std::min(nRows, 64);

    uint16_t *dIn = static_cast<uint16_t *>(gpuAlloc(size_t(chunk) * D * sizeof(uint16_t)));
    uint16_t *dNormed = applyFinalNorm ? static_cast<uint16_t *>(gpuAlloc(size_t(chunk) * D * sizeof(uint16_t))) : nullptr;
    float *dLg = static_cast<float *>(gpuAlloc(size_t(chunk) * V * sizeof(float)));
    if (!dIn || !dLg || (applyFinalNorm && !dNormed)) {
        gpuFree(dIn); gpuFree(dNormed); gpuFree(dLg);
        if (err) *err = "Failed to allocate GPU buffers for projectHiddenToLogits";
        return false;
    }

    logitsOut.resize(size_t(nRows) * V);
    std::vector<uint16_t> hBf(size_t(chunk) * D);

    for (int off = 0; off < nRows; off += chunk) {
        int cur = std::min(chunk, nRows - off);
        for (size_t i = 0; i < size_t(cur) * D; ++i) {
            hBf[i] = floatToBf16(hiddenF32[size_t(off) * D + i]);
        }
        gpuMemcpyH2D(dIn, hBf.data(), size_t(cur) * D * sizeof(uint16_t), m_gpu.stream);
        const uint16_t *srcPtr = dIn;
        if (applyFinalNorm && m_finalNormW) {
            kRmsNormBF16(m_gpu.stream, dIn, m_finalNormW, dNormed, cur, D, m_cfg.normEps);
            srcPtr = dNormed;
        }
        gpuLinearBF16ToF32(m_gpu, srcPtr, m_embedW, dLg, cur, V, D);
        gpuMemcpyD2H(logitsOut.data() + size_t(off) * V, dLg, size_t(cur) * V * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
    }

    gpuFree(dIn);
    gpuFree(dNormed);
    gpuFree(dLg);
    return true;
}

void ChoirEngine::syncControlToGpu() {
    gpuBindDevice(m_gpu.deviceId);
    if (!m_hearDirty || m_cfg.strandK <= 0) return;
    int K = m_cfg.strandK;
    if (!m_dHearMat) m_dHearMat = static_cast<float *>(gpuAlloc(size_t(K) * K * sizeof(float)));
    if (!m_dValScaleMat) m_dValScaleMat = static_cast<float *>(gpuAlloc(size_t(K) * K * sizeof(float)));

    std::vector<float> hear(K * K, 1.0f);
    if (int(m_ctrl.hear.size()) == K) {
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < K && c < int(m_ctrl.hear[r].size()); ++c) {
                hear[r * K + c] = m_ctrl.hear[r][c];
            }
        }
    }
    std::vector<float> vscale(K * K, 1.0f);
    if (int(m_ctrl.valueMask.size()) == K) {
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < K && c < int(m_ctrl.valueMask[r].size()); ++c) {
                vscale[r * K + c] = m_ctrl.valueMask[r][c];
            }
        }
    }
    for (int src : m_ctrl.valueOff) {
        if (src >= 0 && src < K) {
            for (int r = 0; r < K; ++r) vscale[r * K + src] = 0.0f;
        }
    }
    gpuMemcpyH2D(m_dHearMat, hear.data(), hear.size() * sizeof(float), m_gpu.stream);
    gpuMemcpyH2D(m_dValScaleMat, vscale.data(), vscale.size() * sizeof(float), m_gpu.stream);
    m_hearDirty = false;
}

// ── Core Forward Pass (Exact Block AttnRes + Strands + Full KV-Cache) ─────────

bool ChoirEngine::forward(const std::vector<int32_t> &ids,
                          int B_in, int S,
                          const std::vector<int32_t> &ticks,
                          const std::vector<int32_t> &valid,
                          const ForwardOptions &opts,
                          ForwardOutput &out,
                          std::string *err) {
    gpuBindDevice(m_gpu.deviceId);
    if (!m_loaded) {
        if (err) *err = "No model loaded";
        return false;
    }
    const int K = m_cfg.strandK;
    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int rEnergy = m_cfg.energyRank;
    const int eSteps = m_ctrl.energySteps;
    const float eps = m_cfg.normEps;

    const bool useStrands = opts.useStrands && (K > 0);
    if (useStrands && (B_in % K != 0)) {
        if (err) *err = "B_in must be a multiple of strand_k";
        return false;
    }
    const int B_ep = useStrands ? (B_in / K) : B_in;
    const int posOffset = opts.useKvCache ? opts.posOffset : 0;
    const int totalKvLen = posOffset + S;
    if (opts.useKvCache) m_kvUsedTokens = totalKvLen;

    // ── Phase-2 Nine Greek Muses Toroid Choir Forward (toroid_v2_muses) ─────────
    if (m_cfg.torusArch == "toroid_v2_muses" && useStrands && m_torus.musePresent) {
        int activePasses = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
        if (m_ctrl.loopMode == "none") activePasses = 1;
        activePasses = std::clamp(activePasses, 1, 64);
        int coreStart = std::clamp(m_cfg.torusStart, 0, m_cfg.numLayers);
        int coreEnd   = std::clamp(m_cfg.torusEnd, coreStart, m_cfg.numLayers);

        ensureScratch(B_in, S);
        ensureKvCache(B_in, std::max(totalKvLen + 32, 256), activePasses, coreStart, coreEnd);
        syncControlToGpu();

        out.captured.clear();
        out.linkMass.clear();
        out.mergeW.clear();

        auto wantsCaptureM = [&](int lyr) {
            return std::find(opts.captureLayers.begin(), opts.captureLayers.end(), lyr) != opts.captureLayers.end();
        };

        int N_tok = B_in * S;
        size_t actBytes = size_t(N_tok) * D * sizeof(uint16_t);
        gpuMemcpyH2D(m_dIds, ids.data(), size_t(N_tok) * sizeof(int32_t), m_gpu.stream);
        kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, N_tok, D);
        const float *dPatch = nullptr;
        if (opts.patch.vecHost != nullptr && m_dPatchVec) {
            gpuMemcpyH2D(m_dPatchVec, opts.patch.vecHost, size_t(D) * sizeof(float), m_gpu.stream);
            dPatch = m_dPatchVec;
        }
        applyExternalHooksAtLayer(-2, 0, B_in, S, D, false, opts.patch, dPatch, false, 0);

        auto runMuseLayer = [&](int i, int passIdx, int B_run, bool applyMuseDelta, bool allowCap) {
            const auto &L = m_layers[i];
            int Nt = B_run * S;
            int pSlot = (passIdx > 0 && m_kvK[size_t(passIdx) * m_cfg.numLayers + i] != nullptr) ? passIdx : 0;
            uint16_t *kvK = m_kvK[size_t(pSlot) * m_cfg.numLayers + i];
            uint16_t *kvV = m_kvV[size_t(pSlot) * m_cfg.numLayers + i];

            kRmsNormBF16(m_gpu.stream, m_dPartial, L.attnNorm, m_dNorm, Nt, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, Nt, Hq * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, Nt, Hkv * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, Nt, Hkv * Dh, D);
            kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm,
                            nullptr, posOffset, B_run, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
            kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, kvK, kvV,
                               posOffset, B_run, S, Hkv, m_kvMaxSeq, Dh);
            kGqaAttentionBF16(m_gpu.stream, m_dQ, kvK, kvV, m_dAttnOut,
                              B_run, S, posOffset, Hq, Hkv, m_kvMaxSeq, Dh);
            gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, Nt, D, Hq * Dh);
            if (applyMuseDelta && !m_ctrl.strandDeltaOff && m_torus.museDeltas.count(i)) {
                const auto &td = m_torus.museDeltas.at(i);
                if (td.oA && td.oB && td.rank > 0) {
                    int inner = Hq * Dh;
                    for (int b = 0; b < B_ep; ++b) {
                        const uint16_t *xb = m_dAttnOut + size_t(b) * K * S * inner;
                        uint16_t *yb = m_dProjOut + size_t(b) * K * S * D;
                        uint16_t *tb = m_dTorusDeltaTmp + size_t(b) * K * S * td.rank;
                        gpuStridedBatchedLinearBF16(m_gpu, xb, (long long)S * inner, td.oA, (long long)td.rank * inner,
                                                    tb, (long long)S * td.rank, S, td.rank, inner, K, 1.0f, 0.0f);
                        gpuStridedBatchedLinearBF16(m_gpu, tb, (long long)S * td.rank, td.oB, (long long)D * td.rank,
                                                    yb, (long long)S * D, S, D, td.rank, K, 1.0f, 1.0f);
                    }
                }
            }
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, Nt * D);

            kRmsNormBF16(m_gpu.stream, m_dPartial, L.ffnNorm, m_dNorm, Nt, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, Nt, FFN, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, Nt, FFN, D);
            kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, Nt * FFN);
            gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, Nt, D, FFN);
            if (applyMuseDelta && !m_ctrl.strandDeltaOff && m_torus.museDeltas.count(i)) {
                const auto &td = m_torus.museDeltas.at(i);
                if (td.downA && td.downB && td.rank > 0) {
                    for (int b = 0; b < B_ep; ++b) {
                        const uint16_t *xb = m_dGate + size_t(b) * K * S * FFN;
                        uint16_t *yb = m_dProjOut + size_t(b) * K * S * D;
                        uint16_t *tb = m_dTorusDeltaTmp + size_t(b) * K * S * td.rank;
                        gpuStridedBatchedLinearBF16(m_gpu, xb, (long long)S * FFN, td.downA, (long long)td.rank * FFN,
                                                    tb, (long long)S * td.rank, S, td.rank, FFN, K, 1.0f, 0.0f);
                        gpuStridedBatchedLinearBF16(m_gpu, tb, (long long)S * td.rank, td.downB, (long long)D * td.rank,
                                                    yb, (long long)S * D, S, D, td.rank, K, 1.0f, 1.0f);
                    }
                }
                if (td.ffnGate && td.ffnUp && td.ffnDown && td.ffnSize > 0 && td.ffnSize <= FFN) {
                    // Reuse finished m_dGate/m_dUp scratch buffers (Nt * FFN >= Nt * Fm) for private SwiGLU Muse!
                    int Fm = td.ffnSize;
                    for (int b = 0; b < B_ep; ++b) {
                        const uint16_t *xb = m_dNorm + size_t(b) * K * S * D;
                        uint16_t *gb = m_dGate + size_t(b) * K * S * Fm;
                        uint16_t *ub = m_dUp + size_t(b) * K * S * Fm;
                        uint16_t *yb = m_dProjOut + size_t(b) * K * S * D;
                        gpuStridedBatchedLinearBF16(m_gpu, xb, (long long)S * D, td.ffnGate, (long long)Fm * D,
                                                    gb, (long long)S * Fm, S, Fm, D, K, 1.0f, 0.0f);
                        gpuStridedBatchedLinearBF16(m_gpu, xb, (long long)S * D, td.ffnUp, (long long)Fm * D,
                                                    ub, (long long)S * Fm, S, Fm, D, K, 1.0f, 0.0f);
                        kSiluMulBF16(m_gpu.stream, gb, ub, gb, K * S * Fm);
                        gpuStridedBatchedLinearBF16(m_gpu, gb, (long long)S * Fm, td.ffnDown, (long long)D * Fm,
                                                    yb, (long long)S * D, S, D, Fm, K, 1.0f, 1.0f);
                    }
                }
            }
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, Nt * D);
            applyExternalHooksAtLayer(i, passIdx, B_run, S, D, opts.applyExternalSteer, opts.patch, dPatch, false, 0);

            if (allowCap && wantsCaptureM(i)) {
                std::vector<uint16_t> hCap(size_t(Nt) * D);
                gpuMemcpyD2H(hCap.data(), m_dPartial, hCap.size() * sizeof(uint16_t), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> cap(hCap.size());
                for (size_t idx = 0; idx < hCap.size(); ++idx) cap[idx] = bf16ToFloat(hCap[idx]);
                out.captured[i] = std::move(cap);
            }
        };

        auto applyMuseLink = [&](uint16_t *targetBuf) {
            if (m_ctrl.strandCut || !m_torus.museLinkWIn || !m_torus.museLinkWOut ||
                !m_torus.museLinkJSym || !m_torus.museLinkJAsym || !m_torus.museLinkGateU) return;
            int Rl = m_torus.museLinkRank;
            kRmsNormBF16(m_gpu.stream, targetBuf, m_torus.museLinkNormW, m_dNorm, N_tok, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, m_torus.museLinkWIn, m_dLinkQ, N_tok, Rl, D);
            if (m_torus.museLinkV2) {
                kMuseLinkMixV2BF16(m_gpu.stream, m_dLinkQ, m_torus.museLinkJSym, m_torus.museLinkJAsym,
                                   m_dHearMat, m_torus.museLinkGateU, m_dLinkK, B_ep, K, S, Rl);
            } else {
                kMuseLinkMixBF16(m_gpu.stream, m_dLinkQ, m_torus.museLinkJSym, m_torus.museLinkJAsym,
                                 m_dHearMat, m_torus.museLinkGateU, m_dLinkK, B_ep, K, S, Rl);
            }
            gpuLinearBF16(m_gpu, m_dLinkK, m_torus.museLinkWOut, m_dProjOut, N_tok, D, Rl);
            kAddInplaceBF16(m_gpu.stream, targetBuf, m_dProjOut, N_tok * D);
        };

        auto prepMusePhase = [&](int p) {
            float fixedDt = (m_ctrl.loopFixedDt > 0.0f) ? m_ctrl.loopFixedDt : m_cfg.torusFixedDt;
            float dt = (fixedDt > 0.0f) ? fixedDt : ((activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f);
            float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
            int P = std::max(4, m_torus.phaseDim);
            kNatPhasePrepF32(m_gpu.stream, m_torus.natGateBase, m_torus.natGatePhase,
                             m_torus.natPhaseProj, m_dTorusAlpha, nullptr, m_dTorusPhaseVec,
                             D, P, dt, tPhase);
        };

        // Helper to snapshot BF16 [B_ep*K, S, D] averaged across active Muses -> [S, D] FP32
        auto snapMuseStage = [&](const uint16_t *devPtr) {
            std::vector<uint16_t> raw(size_t(K) * S * D);
            gpuMemcpyD2H(raw.data(), devPtr, raw.size() * sizeof(uint16_t), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<float> avg(size_t(S) * D, 0.0f);
            std::vector<float> w(K, 1.0f / float(K));
            if (int(m_ctrl.mix.size()) == K) {
                float sm = 0.0f;
                for (float v : m_ctrl.mix) sm += std::max(0.0f, v);
                if (sm > 1e-6f) for (int k = 0; k < K; ++k) w[k] = std::max(0.0f, m_ctrl.mix[k]) / sm;
            }
            for (int k = 0; k < K; ++k) {
                const float wk = w[k];
                if (wk <= 0.0f) continue;
                const size_t kOff = size_t(k) * S * D;
                for (size_t i = 0; i < size_t(S) * D; ++i) avg[i] += wk * bf16ToFloat(raw[kOff + i]);
            }
            return avg;
        };

        std::vector<float> musePreSnap;
        std::vector<std::vector<float>> museCoreSnaps;
        const bool capXenoMuse = opts.captureXenoTaps && (B_ep == 1);

        // 1. Gauge-anchored Prelude (runs once) + per-Muse identity embedding -> x_0
        for (int i = 0; i < coreStart; ++i) runMuseLayer(i, 0, B_in, false, true);
        if (m_torus.museEmbed) {
            kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_torus.museEmbed, nullptr, B_ep, K, S, D, 1.0f);
        }
        gpuMemcpyD2D(m_dTorusEntry, m_dPartial, actBytes, m_gpu.stream);
        if (capXenoMuse) musePreSnap = snapMuseStage(m_dTorusEntry);

        // 2. Recurrent 9-Muse Torus Core (Pass 0 + Anchored Directed-Coupled Laps p = 1..N-1)
        for (int i = coreStart; i < coreEnd; ++i) runMuseLayer(i, 0, B_in, true, activePasses == 1);
        applyMuseLink(m_dPartial);
        if (capXenoMuse) museCoreSnaps.push_back(snapMuseStage(m_dPartial));
        if (activePasses >= 2) {
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, actBytes, m_gpu.stream);
            for (int p = 1; p < activePasses; ++p) {
                prepMusePhase(p);
                kTorusInjectBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusEntry,
                                 m_torus.natBetaH, m_torus.natBetaX, m_torus.natBridgeW,
                                 m_dTorusPhaseVec, m_dPartial, N_tok, D, eps);
                for (int i = coreStart; i < coreEnd; ++i) runMuseLayer(i, p, B_in, true, p == activePasses - 1);
                if (m_torus.museLinkV2) {
                    kLeakyBlendPerChanBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                           m_dTorusAlpha, m_dTorusPrevPartial, N_tok, D);
                    applyMuseLink(m_dTorusPrevPartial);
                } else {
                    applyMuseLink(m_dPartial);
                    kLeakyBlendPerChanBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                           m_dTorusAlpha, m_dTorusPrevPartial, N_tok, D);
                }
                if (capXenoMuse) museCoreSnaps.push_back(snapMuseStage(m_dTorusPrevPartial));
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, actBytes, m_gpu.stream);
        }

        // Record directed Muse coupling matrix for Desktop LinksTab heatmap
        if (opts.recordMass && int(m_torus.museJSymHost.size()) == K * K && int(m_torus.museJAsymHost.size()) == K * K) {
            std::vector<std::vector<float>> mat(K, std::vector<float>(K + 1, 0.0f));
            for (int k = 0; k < K; ++k) {
                float rowSum = 0.0f;
                for (int j = 0; j < K; ++j) {
                    if (j == k) continue;
                    float js = 0.5f * (m_torus.museJSymHost[k * K + j] + m_torus.museJSymHost[j * K + k]);
                    float ja = 0.5f * (m_torus.museJAsymHost[k * K + j] - m_torus.museJAsymHost[j * K + k]);
                    float hm = (!m_ctrl.hear.empty() && k < int(m_ctrl.hear.size()) && j < int(m_ctrl.hear[k].size()))
                                   ? m_ctrl.hear[k][j] : 1.0f;
                    float mag = m_ctrl.strandCut ? 0.0f : std::fabs(hm * std::tanh(js + ja));
                    mat[k][j] = mag;
                    rowSum += mag;
                }
                mat[k][K] = std::max(0.0f, 1.0f - rowSum);
                float norm = rowSum + mat[k][K];
                if (norm > 1e-6f) for (int j = 0; j <= K; ++j) mat[k][j] /= norm;
            }
            out.linkMass[coreEnd - 1] = std::move(mat);
        }

        // 3. Optional Gauge-Anchored Muse Consensus Merge -> Coda -> Final Norm -> Tied LM Head
        int B_out = B_in;
        if (opts.mergeMid && m_torus.museMergeGateW) {
            float *dPresent = nullptr;
            if (!m_ctrl.present.empty()) {
                if (m_presentMaskCap < K) {
                    if (m_dPresentMask) gpuFree(m_dPresentMask);
                    m_dPresentMask = static_cast<float *>(gpuAlloc(size_t(K) * sizeof(float)));
                    m_presentMaskCap = K;
                }
                m_presentMaskHost.assign(K, 0.0f);
                for (int idx : m_ctrl.present) if (idx >= 0 && idx < K) m_presentMaskHost[idx] = 1.0f;
                dPresent = m_dPresentMask;
                gpuMemcpyH2D(dPresent, m_presentMaskHost.data(), size_t(K) * sizeof(float), m_gpu.stream);
            }
            kMuseMergeFwdBF16(m_gpu.stream, m_dPartial, m_torus.museMergeGateW, dPresent,
                              m_dTorusMerged, m_dMergeW, B_ep, K, S, D, -1, 1.0f, eps);
            gpuMemcpyD2D(m_dPartial, m_dTorusMerged, size_t(B_ep) * S * D * sizeof(uint16_t), m_gpu.stream);
            out.mergeW.resize(size_t(B_ep) * S * K);
            gpuMemcpyD2H(out.mergeW.data(), m_dMergeW, out.mergeW.size() * sizeof(float), m_gpu.stream);
            B_out = B_ep;
        }

        int N_out = B_out * S;
        for (int i = coreEnd; i < m_cfg.numLayers; ++i) runMuseLayer(i, 0, B_out, false, true);
        kRmsNormBF16(m_gpu.stream, m_dPartial, m_finalNormW, m_dNorm, N_out, D, eps);

        std::vector<uint16_t> hBf(size_t(N_out) * D);
        gpuMemcpyD2H(hBf.data(), m_dNorm, hBf.size() * sizeof(uint16_t), m_gpu.stream);
        for (int b = 0; b < B_out; ++b) {
            const uint16_t *hLastDev = m_dNorm + (size_t(b) * S + (S - 1)) * D;
            gpuLinearBF16ToF32(m_gpu, hLastDev, m_embedW, m_dLogits + size_t(b) * m_cfg.vocabSize,
                               1, m_cfg.vocabSize, D);
        }
        out.logitsLast.resize(size_t(B_out) * m_cfg.vocabSize);
        gpuMemcpyD2H(out.logitsLast.data(), m_dLogits, out.logitsLast.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        out.hiddenLast.resize(hBf.size());
        for (size_t idx = 0; idx < hBf.size(); ++idx) out.hiddenLast[idx] = bf16ToFloat(hBf[idx]);
        if (capXenoMuse && !musePreSnap.empty() && !museCoreSnaps.empty()) {
            const int nP = int(museCoreSnaps.size());
            out.xenoNumTaps = 6;
            out.xenoTaps.assign(size_t(S) * 6 * D, 0.0f);
            for (int t = 0; t < S; ++t) {
                float *dst = out.xenoTaps.data() + size_t(t) * 6 * D;
                std::memcpy(dst + 0 * D, musePreSnap.data() + size_t(t) * D, size_t(D) * sizeof(float));
                for (int sl = 0; sl < 4; ++sl) {
                    int pIdx = (nP <= 1) ? 0 : int(std::round(double(sl) * double(nP - 1) / 3.0));
                    pIdx = std::clamp(pIdx, 0, nP - 1);
                    std::memcpy(dst + size_t(1 + sl) * D, museCoreSnaps[pIdx].data() + size_t(t) * D, size_t(D) * sizeof(float));
                }
                if (B_out == 1) {
                    std::memcpy(dst + 5 * D, out.hiddenLast.data() + size_t(t) * D, size_t(D) * sizeof(float));
                } else {
                    for (int k = 0; k < B_out; ++k) {
                        const float *src = out.hiddenLast.data() + (size_t(k) * S + t) * D;
                        for (int d = 0; d < D; ++d) dst[5 * D + d] += src[d] / float(B_out);
                    }
                }
            }
        }
        return true;
    }

    // ── Native Single-Stream Toroid v2 Forward (Prelude + Anchored Core×N + Coda) ─
    if (m_cfg.torusArch == "toroid_v2_native" || m_cfg.torusArch == "toroid_v2_muses") {
        int activePasses = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
        if (m_ctrl.loopMode == "none") activePasses = 1;
        activePasses = std::clamp(activePasses, 1, 64);
        int coreStart = std::clamp(m_cfg.torusStart, 0, m_cfg.numLayers);
        int coreEnd   = std::clamp(m_cfg.torusEnd, coreStart, m_cfg.numLayers);

        ensureScratch(B_in, S);
        ensureKvCache(B_in, std::max(totalKvLen + 32, 256), activePasses, coreStart, coreEnd);

        auto wantsCaptureNat = [&](int lyr) {
            return std::find(opts.captureLayers.begin(), opts.captureLayers.end(), lyr) != opts.captureLayers.end();
        };
        out.captured.clear();
        out.linkMass.clear();
        out.mergeW.clear();

        int N_tok = B_in * S;
        size_t actBytes = size_t(N_tok) * D * sizeof(uint16_t);
        gpuMemcpyH2D(m_dIds, ids.data(), size_t(N_tok) * sizeof(int32_t), m_gpu.stream);
        kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, N_tok, D);
        const float *dPatch = nullptr;
        if (opts.patch.vecHost != nullptr && m_dPatchVec) {
            gpuMemcpyH2D(m_dPatchVec, opts.patch.vecHost, size_t(D) * sizeof(float), m_gpu.stream);
            dPatch = m_dPatchVec;
        }
        applyExternalHooksAtLayer(-2, 0, B_in, S, D, false, opts.patch, dPatch, false, 0);

        auto runNatLayer = [&](int i, int passIdx, bool allowCap) {
            const auto &L = m_layers[i];
            int pSlot = (passIdx > 0 && m_kvK[size_t(passIdx) * m_cfg.numLayers + i] != nullptr) ? passIdx : 0;
            uint16_t *kvK = m_kvK[size_t(pSlot) * m_cfg.numLayers + i];
            uint16_t *kvV = m_kvV[size_t(pSlot) * m_cfg.numLayers + i];

            kRmsNormBF16(m_gpu.stream, m_dPartial, L.attnNorm, m_dNorm, N_tok, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, N_tok, Hq * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, N_tok, Hkv * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, N_tok, Hkv * Dh, D);
            kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm,
                            nullptr, posOffset, B_in, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
            kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, kvK, kvV,
                               posOffset, B_in, S, Hkv, m_kvMaxSeq, Dh);
            kGqaAttentionBF16(m_gpu.stream, m_dQ, kvK, kvV, m_dAttnOut,
                              B_in, S, posOffset, Hq, Hkv, m_kvMaxSeq, Dh);
            gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, N_tok, D, Hq * Dh);
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);

            kRmsNormBF16(m_gpu.stream, m_dPartial, L.ffnNorm, m_dNorm, N_tok, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, N_tok, FFN, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, N_tok, FFN, D);
            kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, N_tok * FFN);
            gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, N_tok, D, FFN);
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);
            applyExternalHooksAtLayer(i, passIdx, B_in, S, D, opts.applyExternalSteer, opts.patch, dPatch, false, 0);

            if (allowCap && wantsCaptureNat(i)) {
                std::vector<uint16_t> hCap(size_t(N_tok) * D);
                gpuMemcpyD2H(hCap.data(), m_dPartial, hCap.size() * sizeof(uint16_t), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> cap(hCap.size());
                for (size_t idx = 0; idx < hCap.size(); ++idx) cap[idx] = bf16ToFloat(hCap[idx]);
                out.captured[i] = std::move(cap);
            }
        };

        auto prepNatPhase = [&](int p) {
            float fixedDt = (m_ctrl.loopFixedDt > 0.0f) ? m_ctrl.loopFixedDt : m_cfg.torusFixedDt;
            float dt = (fixedDt > 0.0f) ? fixedDt : ((activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f);
            float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
            int P = std::max(4, m_torus.phaseDim);
            std::vector<float> phi(P, 0.0f);
            const float kPi = 3.14159265358979323846f;
            for (int m = 0; m < P / 2; ++m) {
                float ang = kPi * float(m + 1) * tPhase;
                phi[2 * m]     = std::sin(ang);
                phi[2 * m + 1] = std::cos(ang);
            }
            m_natAlphaHost.assign(D, dt * 0.5f);
            if (int(m_torus.natGateBaseHost.size()) == D) {
                for (int d = 0; d < D; ++d) {
                    float logit = m_torus.natGateBaseHost[d];
                    if (int(m_torus.natGatePhaseHost.size()) == D * P) {
                        const float *row = m_torus.natGatePhaseHost.data() + size_t(d) * P;
                        for (int m = 0; m < P; ++m) logit += row[m] * phi[m];
                    }
                    m_natAlphaHost[d] = dt / (1.0f + std::exp(-logit));
                }
            }
            m_natPhaseHost.assign(D, 0.0f);
            if (int(m_torus.natPhaseProjHost.size()) == D * P) {
                for (int d = 0; d < D; ++d) {
                    const float *row = m_torus.natPhaseProjHost.data() + size_t(d) * P;
                    float acc = 0.0f;
                    for (int m = 0; m < P; ++m) acc += row[m] * phi[m];
                    m_natPhaseHost[d] = acc;
                }
            }
            gpuMemcpyH2D(m_dTorusAlpha, m_natAlphaHost.data(), size_t(D) * sizeof(float), m_gpu.stream);
            gpuMemcpyH2D(m_dTorusPhaseVec, m_natPhaseHost.data(), size_t(D) * sizeof(float), m_gpu.stream);
        };

        auto snapNatStage = [&](const uint16_t *devPtr) {
            std::vector<uint16_t> raw(size_t(S) * D);
            gpuMemcpyD2H(raw.data(), devPtr, raw.size() * sizeof(uint16_t), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<float> fl(raw.size());
            for (size_t idx = 0; idx < raw.size(); ++idx) fl[idx] = bf16ToFloat(raw[idx]);
            return fl;
        };
        const bool capXenoNat = opts.captureXenoTaps && (B_in == 1);
        std::vector<float> natPreSnap;
        std::vector<std::vector<float>> natCoreSnaps;

        // 1. Prelude layers (run once) -> save immutable x_0 in m_dTorusEntry
        for (int i = 0; i < coreStart; ++i) runNatLayer(i, 0, true);
        gpuMemcpyD2D(m_dTorusEntry, m_dPartial, actBytes, m_gpu.stream);
        if (capXenoNat) natPreSnap = snapNatStage(m_dTorusEntry);

        // 2. Recurrent Torus Core (Pass 0 + Anchored Contractive Laps p = 1..activePasses-1)
        for (int i = coreStart; i < coreEnd; ++i) runNatLayer(i, 0, activePasses == 1);
        if (capXenoNat) natCoreSnaps.push_back(snapNatStage(m_dPartial));
        if (activePasses >= 2) {
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, actBytes, m_gpu.stream);
            for (int p = 1; p < activePasses; ++p) {
                prepNatPhase(p);
                kTorusInjectBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusEntry,
                                 m_torus.natBetaH, m_torus.natBetaX, m_torus.natBridgeW,
                                 m_dTorusPhaseVec, m_dPartial, N_tok, D, eps);
                for (int i = coreStart; i < coreEnd; ++i) runNatLayer(i, p, p == activePasses - 1);
                kLeakyBlendPerChanBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                       m_dTorusAlpha, m_dTorusPrevPartial, N_tok, D);
                if (capXenoNat) natCoreSnaps.push_back(snapNatStage(m_dTorusPrevPartial));
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, actBytes, m_gpu.stream);
        }

        // 3. Coda layers (run once) + Final Norm + Tied LM Head
        for (int i = coreEnd; i < m_cfg.numLayers; ++i) runNatLayer(i, 0, true);
        kRmsNormBF16(m_gpu.stream, m_dPartial, m_finalNormW, m_dNorm, N_tok, D, eps);

        std::vector<uint16_t> hBf(size_t(N_tok) * D);
        gpuMemcpyD2H(hBf.data(), m_dNorm, hBf.size() * sizeof(uint16_t), m_gpu.stream);
        for (int b = 0; b < B_in; ++b) {
            const uint16_t *hLastDev = m_dNorm + (size_t(b) * S + (S - 1)) * D;
            gpuLinearBF16ToF32(m_gpu, hLastDev, m_embedW, m_dLogits + size_t(b) * m_cfg.vocabSize,
                               1, m_cfg.vocabSize, D);
        }
        out.logitsLast.resize(size_t(B_in) * m_cfg.vocabSize);
        gpuMemcpyD2H(out.logitsLast.data(), m_dLogits, out.logitsLast.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        out.hiddenLast.resize(hBf.size());
        for (size_t idx = 0; idx < hBf.size(); ++idx) out.hiddenLast[idx] = bf16ToFloat(hBf[idx]);
        if (capXenoNat && !natPreSnap.empty() && !natCoreSnaps.empty()) {
            const int nP = int(natCoreSnaps.size());
            out.xenoNumTaps = 6;
            out.xenoTaps.assign(size_t(S) * 6 * D, 0.0f);
            for (int t = 0; t < S; ++t) {
                float *dst = out.xenoTaps.data() + size_t(t) * 6 * D;
                std::memcpy(dst + 0 * D, natPreSnap.data() + size_t(t) * D, size_t(D) * sizeof(float));
                for (int sl = 0; sl < 4; ++sl) {
                    int pIdx = (nP <= 1) ? 0 : int(std::round(double(sl) * double(nP - 1) / 3.0));
                    pIdx = std::clamp(pIdx, 0, nP - 1);
                    std::memcpy(dst + size_t(1 + sl) * D, natCoreSnaps[pIdx].data() + size_t(t) * D, size_t(D) * sizeof(float));
                }
                std::memcpy(dst + 5 * D, out.hiddenLast.data() + size_t(t) * D, size_t(D) * sizeof(float));
            }
        }
        return true;
    }

    // Resolve active toroidal loop mode, version, & pass count
    std::string activeLoopMode = !m_ctrl.loopMode.empty() ? m_ctrl.loopMode : m_cfg.torusMode;
    int activePasses = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
    bool ablationOnePass = (m_torus.present && m_torus.version == 2 && m_cfg.torusAblationOnePass);
    if (ablationOnePass || !useStrands || activePasses <= 1 || activeLoopMode == "none" || activeLoopMode.empty()) {
        activeLoopMode = "none";
        activePasses = 1;
    }
    activePasses = std::clamp(activePasses, 1, 12);
    const bool useTorusV2 = (m_torus.present && m_torus.version == 2);
    const int bandEndLayer = m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : 30;
    const int activeLoopStart = (activeLoopMode == "torus") ? m_cfg.strandBandStart : m_cfg.torusStart;
    const int activeLoopEnd = bandEndLayer;

    ensureScratch(B_in, S);
    ensureKvCache(B_in, std::max(totalKvLen + 32, 256), activePasses, activeLoopStart, activeLoopEnd);
    syncControlToGpu();

    // Detect single-root fronted fast path: identical ids across all K strands before L10!
    // Guarded by m_kvSingleRoot so multi-self KV caches (distinct prefill strands) never collapse on decode!
    int bandStart = useStrands ? m_cfg.strandBandStart : 0;
    bool singleRoot = (useStrands && bandStart > 0 && B_ep == 1 && opts.captureLayers.empty() &&
                       opts.patch.vecHost == nullptr && m_extSteersGpu.empty() &&
                       (!opts.useKvCache || posOffset == 0 || m_kvSingleRoot));
    if (singleRoot) {
        for (int k = 1; k < K && singleRoot; ++k) {
            if (std::memcmp(ids.data(), ids.data() + size_t(k) * S, size_t(S) * sizeof(int32_t)) != 0)
                singleRoot = false;
        }
    }
    if (opts.useKvCache && posOffset == 0) m_kvSingleRoot = singleRoot;

    // Upload input_ids and ticks/valid
    int B_root = singleRoot ? 1 : B_in;
    gpuMemcpyH2D(m_dIds, ids.data(), size_t(B_root) * S * sizeof(int32_t), m_gpu.stream);

    if (useStrands) {
        std::vector<int32_t> ticksPad = ticks.empty() ? std::vector<int32_t>(B_in * S, 0) : ticks;
        std::vector<int32_t> validPad = valid.empty() ? std::vector<int32_t>(B_in * S, 1) : valid;
        gpuMemcpyH2D(m_dTicks, ticksPad.data(), size_t(B_in) * S * sizeof(int32_t), m_gpu.stream);

        // Write ticks & valid into the persistent link cache at [posOffset .. posOffset+S-1]
        for (int r = 0; r < B_in; ++r) {
            gpuMemcpyH2D(m_dLinkTicksCache + size_t(r) * m_kvMaxSeq + posOffset,
                         ticksPad.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
            gpuMemcpyH2D(m_dLinkValidCache + size_t(r) * m_kvMaxSeq + posOffset,
                         validPad.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
        }
    }

    const float *dPatch = nullptr;
    if (opts.patch.vecHost != nullptr && m_dPatchVec) {
        gpuMemcpyH2D(m_dPatchVec, opts.patch.vecHost, size_t(D) * sizeof(float), m_gpu.stream);
        dPatch = m_dPatchVec;
    }

    // Embedding lookup -> m_dPartial [B_root, S, D]
    kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, B_root * S, D);
    applyExternalHooksAtLayer(-2, 0, B_root, S, D, false, opts.patch, dPatch, false, 0);
    if (useStrands && m_cfg.strandBandStart == 0 && m_strandEmbed) {
        kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
    }

    // Build block ranges from attnResBoundaries
    std::vector<std::pair<int, int>> blockRanges;
    for (size_t bi = 0; bi < m_cfg.attnResBoundaries.size(); ++bi) {
        int bs = m_cfg.attnResBoundaries[bi];
        int be = (bi + 1 < m_cfg.attnResBoundaries.size()) ? m_cfg.attnResBoundaries[bi + 1] : m_cfg.numLayers;
        blockRanges.push_back({bs, be});
    }

    // Capture layers lookup
    auto wantsCapture = [&](int lyr) {
        return std::find(opts.captureLayers.begin(), opts.captureLayers.end(), lyr) != opts.captureLayers.end();
    };
    out.captured.clear();
    out.linkMass.clear();
    out.mergeW.clear();

    int nCommitted = 0;
    int B_cur = B_root;
    bool inStrands = useStrands && !singleRoot;
    bool linksActive = inStrands && !m_ctrl.strandCut;
    bool deltasActive = inStrands && !m_ctrl.strandDeltaOff;
    int mergeAt = (useStrands && opts.mergeMid && m_merge.present) ? m_cfg.strandMergeLayer : 0;

    auto applyDelta = [&](const DeltaWeights &dw, const uint16_t *xIn, uint16_t *yOut) {
        // For each episode b=0..B_ep-1, run batched GEMM over K strands
        for (int b = 0; b < B_ep; ++b) {
            const uint16_t *xb = xIn + size_t(b) * K * S * dw.inDim;
            uint16_t *yb = yOut + size_t(b) * K * S * dw.outDim;
            uint16_t *tb = m_dDeltaTmp + size_t(b) * K * S * dw.rank;
            gpuStridedBatchedLinearBF16(m_gpu,
                                        xb, (long long)S * dw.inDim,
                                        dw.A, (long long)dw.rank * dw.inDim,
                                        tb, (long long)S * dw.rank,
                                        S, dw.rank, dw.inDim, K, 1.0f, 0.0f);
            gpuStridedBatchedLinearBF16(m_gpu,
                                        tb, (long long)S * dw.rank,
                                        dw.B, (long long)dw.outDim * dw.rank,
                                        yb, (long long)S * dw.outDim,
                                        S, dw.outDim, dw.rank, K, 1.0f, 1.0f);
        }
    };

    auto applyPerStrandLora = [&](const uint16_t *A, const uint16_t *B, int r, int inD, int outD,
                                  const uint16_t *xIn, uint16_t *yOut, float alphaScale = 1.0f, float betaOut = 1.0f) {
        for (int b = 0; b < B_ep; ++b) {
            const uint16_t *xb = xIn + size_t(b) * K * S * inD;
            uint16_t *yb = yOut + size_t(b) * K * S * outD;
            uint16_t *tb = m_dTorusDeltaTmp + size_t(b) * K * S * r;
            gpuStridedBatchedLinearBF16(m_gpu,
                                        xb, (long long)S * inD,
                                        A, (long long)r * inD,
                                        tb, (long long)S * r,
                                        S, r, inD, K, 1.0f, 0.0f);
            gpuStridedBatchedLinearBF16(m_gpu,
                                        tb, (long long)S * r,
                                        B, (long long)outD * r,
                                        yb, (long long)S * outD,
                                        S, outD, r, K, alphaScale, betaOut);
        }
    };

    auto applyTorusDelta = [&](int lyrIdx, int passIdx, bool isO, const uint16_t *xIn, uint16_t *yOut, int inD, int outD) {
        if (!m_torus.present) return;
        bool active = (passIdx > 0) || (ablationOnePass && passIdx == 0);
        if (!active) return;
        if (useTorusV2) {
            auto it = m_torus.v2LayerDeltas.find(lyrIdx);
            if (it == m_torus.v2LayerDeltas.end() || !inStrands) return;
            const auto &td = it->second;
            applyPerStrandLora(isO ? td.oA : td.downA, isO ? td.oB : td.downB, td.rank, inD, outD, xIn, yOut, 1.0f, 1.0f);
            return;
        }
        auto it = m_torus.layerDeltas.find(lyrIdx);
        if (it == m_torus.layerDeltas.end()) return;
        const auto &td = it->second;
        int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
        const uint16_t *A = (isO ? td.oA : td.downA) + size_t(pClamped) * td.rank * inD;
        const uint16_t *B = (isO ? td.oB : td.downB) + size_t(pClamped) * outD * td.rank;
        int N_tok = B_cur * S;
        gpuLinearBF16(m_gpu, xIn, A, m_dTorusDeltaTmp, N_tok, td.rank, inD);
        gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, B, yOut, N_tok, outD, td.rank, 1.0f, 1.0f);
    };

    auto computeV2PhaseStep = [&](int passIdx, int nPasses, float &outStepDt) {
        float fixedDt = (m_ctrl.loopFixedDt > 0.0f) ? m_ctrl.loopFixedDt : m_cfg.torusFixedDt;
        outStepDt = (fixedDt > 0.0f) ? std::min(fixedDt, 1.0f)
                                     : ((nPasses > 1) ? (1.0f / float(nPasses - 1)) : 1.0f);
        float tPhase = std::clamp(float(passIdx) * outStepDt, 0.0f, 1.0f);
        int P = m_torus.phaseDim;
        std::vector<float> phi(P, 0.0f);
        const float kPi = 3.14159265358979323846f;
        for (int m = 0; m < P / 2; ++m) {
            float ang = kPi * float(m + 1) * tPhase;
            phi[2 * m]     = std::sin(ang);
            phi[2 * m + 1] = std::cos(ang);
        }
        // Per-strand contractive rate alpha_k = dt * sigmoid(gateBase[k] + dot(gatePhase[k], phi))
        std::vector<float> alphaHost(K, outStepDt * 0.08f);
        if (int(m_torus.v2GateBaseHost.size()) == K) {
            for (int k = 0; k < K; ++k) {
                float logit = m_torus.v2GateBaseHost[k];
                if (int(m_torus.v2GatePhaseHost.size()) == K * P) {
                    for (int m = 0; m < P; ++m) logit += m_torus.v2GatePhaseHost[size_t(k) * P + m] * phi[m];
                }
                float sig = 1.0f / (1.0f + std::exp(-logit));
                alphaHost[k] = outStepDt * sig;
            }
        }
        gpuMemcpyH2D(m_dTorusAlpha, alphaHost.data(), size_t(K) * sizeof(float), m_gpu.stream);

        // Phase hidden bias phaseVec[d] = dot(phaseProj[d], phi)
        std::vector<float> pVec(D, 0.0f);
        if (int(m_torus.v2PhaseProjHost.size()) == D * P) {
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                const float *row = m_torus.v2PhaseProjHost.data() + size_t(d) * P;
                for (int m = 0; m < P; ++m) acc += row[m] * phi[m];
                pVec[d] = acc;
            }
        }
        gpuMemcpyH2D(m_dTorusPhaseVec, pVec.data(), size_t(D) * sizeof(float), m_gpu.stream);
    };

    auto runStrandLink = [&](int lyrIdx, int passIdx) {
        auto it = m_links.find(lyrIdx);
        if (it == m_links.end()) return;
        const LinkWeights &lw = it->second;
        int BK = B_cur;
        int N_tok = BK * S;
        int inner = Hq * Dh;
        int pSlot = std::clamp(passIdx, 0, m_kvMaxPasses - 1);
        if (pSlot > 0 && !m_linkKvK[pSlot].count(lyrIdx)) pSlot = 0;

        // state = sum(committed) + partial
        kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, N_tok * D);

        // Q = tick_rope(q_proj(rms(state, q_norm, 1e-6)) [+ torus v2 per-strand link Q LoRA], ticks)
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.qNorm, m_dNorm, N_tok, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dNorm, lw.qProj, m_dLinkQ, N_tok, inner, D);
        if (useTorusV2 && (passIdx > 0 || ablationOnePass)) {
            auto lit = m_torus.v2LinkQ.find(lyrIdx);
            if (lit != m_torus.v2LinkQ.end()) {
                const auto &lq = lit->second;
                applyPerStrandLora(lq.A, lq.B, lq.rank, lq.inDim, lq.outDim, m_dNorm, m_dLinkQ, 1.0f, 1.0f);
            }
        }
        kTickRopeBF16(m_gpu.stream, m_dLinkQ, m_dTicks, BK, S, Hq, Dh, 10000.0f);

        // K = tick_rope(k_proj(hk + src_k + trunk_k*(tick<0)), ticks)
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.kvNorm, m_dLinkHk, N_tok, D, 1e-6f);
        kLinkPrepKeyInBF16(m_gpu.stream, m_dLinkHk, lw.srcK, lw.trunkK, m_dTicks, m_dLinkKin, BK, K, S, D);
        gpuLinearBF16(m_gpu, m_dLinkKin, lw.kProj, m_dLinkK, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, m_dLinkK, m_dTicks, BK, S, Hq, Dh, 10000.0f);

        // V = v_proj(hk) * sigmoid(dot(rms_unweighted(state), gate_w) + gate_b)
        gpuLinearBF16(m_gpu, m_dLinkHk, lw.vProj, m_dLinkV, N_tok, inner, D);
        kLinkGateValuesBF16(m_gpu.stream, m_dStateSum, lw.gateW, lw.gateB, m_dLinkV, BK, S, D, inner, 1e-6f);

        // Append K, V into per-pass link KV cache [BK, Hq, maxSeq, Dh]
        uint16_t *lkK = m_linkKvK[pSlot][lyrIdx];
        uint16_t *lkV = m_linkKvV[pSlot][lyrIdx];
        kAppendKvCacheBF16(m_gpu.stream, m_dLinkK, m_dLinkV, lkK, lkV,
                           posOffset, BK, S, Hq, m_kvMaxSeq, Dh);

        // Joint cross-strand attention (partners="all")
        bool recMassNow = opts.recordMass && (passIdx == activePasses - 1 || passIdx == 0);
        float *massPtr = recMassNow ? m_dLinkMass : nullptr;
        kStrandLinkAttendBF16(m_gpu.stream,
                              m_dLinkQ, lkK, lkV,
                              lw.nullK, m_dLinkTicksCache, m_dLinkValidCache,
                              m_dHearMat, m_dValScaleMat,
                              m_dLinkOut, massPtr,
                              B_ep, K, S, posOffset, totalKvLen, Hq, m_kvMaxSeq, Dh);

        // Write = tanh(alpha) * max(r_ema, 0) * o_proj(attn_out)
        gpuLinearBF16(m_gpu, m_dLinkOut, lw.oProj, m_dProjOut, N_tok, D, inner);
        float wScale = std::tanh(lw.alpha) * std::max(0.0f, lw.rEma);
        kAddScaledInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, wScale, N_tok * D);

        if (recMassNow) {
            std::vector<float> hostMass(size_t(BK) * Hq * S * (K + 1));
            gpuMemcpyD2H(hostMass.data(), m_dLinkMass, hostMass.size() * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<std::vector<float>> mat(K, std::vector<float>(K + 1, 0.0f));
            for (int r = 0; r < K; ++r) {
                for (int h = 0; h < Hq; ++h) {
                    size_t base = ((size_t(r) * Hq + h) * S + (S - 1)) * (K + 1);
                    for (int c = 0; c <= K; ++c) mat[r][c] += hostMass[base + c] / float(Hq);
                }
            }
            out.linkMass[lyrIdx] = std::move(mat);
        }
    };

    auto computeMergeWeights = [&](const uint16_t *stateBuf) {
        if (int(m_ctrl.mix.size()) == K) {
            float sum = 0.0f;
            for (float v : m_ctrl.mix) sum += std::max(0.0f, v);
            std::vector<float> wHost(size_t(B_ep) * S * K, 0.0f);
            for (int bs = 0; bs < B_ep * S; ++bs) {
                for (int k = 0; k < K; ++k) {
                    wHost[bs * K + k] = (sum > 0.0f) ? (std::max(0.0f, m_ctrl.mix[k]) / sum) : (1.0f / float(K));
                }
            }
            gpuMemcpyH2D(m_dMergeW, wHost.data(), wHost.size() * sizeof(float), m_gpu.stream);
            out.mergeW = std::move(wHost);
            return;
        }
        bool isSubset = !m_ctrl.present.empty() && int(m_ctrl.present.size()) < K;
        int Kp = isSubset ? int(m_ctrl.present.size()) : K;
        int32_t *presDev = nullptr;
        uint16_t *upW = m_merge.upW;
        uint16_t *downW = m_merge.downW;

        if (isSubset) {
            gpuMemcpyH2D(m_dPresentIdx, m_ctrl.present.data(), Kp * sizeof(int32_t), m_gpu.stream);
            presDev = m_dPresentIdx;
            int mlpDim = m_merge.mlpDim;
            for (int row = 0; row < mlpDim; ++row) {
                for (int j = 0; j < Kp; ++j) {
                    int k = m_ctrl.present[j];
                    gpuMemcpyD2D(m_dMergeUpSubset + (size_t(row) * Kp + j) * D,
                                 m_merge.upW + (size_t(row) * K + k) * D,
                                 D * sizeof(uint16_t), m_gpu.stream);
                }
            }
            for (int j = 0; j < Kp; ++j) {
                int k = m_ctrl.present[j];
                gpuMemcpyD2D(m_dMergeDownSubset + size_t(j) * mlpDim,
                             m_merge.downW + size_t(k) * mlpDim,
                             mlpDim * sizeof(uint16_t), m_gpu.stream);
            }
            upW = m_dMergeUpSubset;
            downW = m_dMergeDownSubset;
        }

        kMergePackNormBF16(m_gpu.stream, stateBuf, presDev, m_dMergeZ, B_ep, K, Kp, S, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dMergeZ, upW, m_dMergeMid, B_ep * S, m_merge.mlpDim, Kp * D);
        kSiluInplaceBF16(m_gpu.stream, m_dMergeMid, B_ep * S * m_merge.mlpDim);
        gpuLinearBF16(m_gpu, m_dMergeMid, downW, m_dMergeLogits, B_ep * S, Kp, m_merge.mlpDim);
        kMergeSoftmaxBF16ToF32(m_gpu.stream, m_dMergeLogits, presDev, m_dMergeW, B_ep, S, K, Kp, m_merge.smooth);

        out.mergeW.resize(size_t(B_ep) * S * K);
        gpuMemcpyD2H(out.mergeW.data(), m_dMergeW, out.mergeW.size() * sizeof(float), m_gpu.stream);
    };

    auto runStrandMerge = [&]() {
        int BK = B_cur;
        kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, BK * S * D);
        computeMergeWeights(m_dStateSum);

        // Combine every committed block AND partial from [B_ep*K, S, D] -> [B_ep, S, D]
        for (int c = 0; c < nCommitted; ++c) {
            kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dCommitted[c], m_dPartial2, B_ep, K, S, D);
            gpuMemcpyD2D(m_dCommitted[c], m_dPartial2, size_t(B_ep) * S * D * sizeof(uint16_t), m_gpu.stream);
        }
        kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dPartial, m_dPartial2, B_ep, K, S, D);
        gpuMemcpyD2D(m_dPartial, m_dPartial2, size_t(B_ep) * S * D * sizeof(uint16_t), m_gpu.stream);

        B_cur = B_ep;
        inStrands = false;
        linksActive = false;
        deltasActive = false;
    };

    auto runLayer = [&](int i, int passIdx, bool preAttnAlreadyRouted, bool allowCapture) {
        const auto &L = m_layers[i];
        int N_tok = B_cur * S;
        int pSlot = (passIdx > 0 && m_kvK[size_t(passIdx) * m_cfg.numLayers + i] != nullptr) ? passIdx : 0;
        uint16_t *kvK = m_kvK[size_t(pSlot) * m_cfg.numLayers + i];
        uint16_t *kvV = m_kvV[size_t(pSlot) * m_cfg.numLayers + i];

        if (!preAttnAlreadyRouted) {
            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             L.attnResQw, L.attnResWU, L.attnResSigma,
                             m_dH, N_tok, D, rEnergy, eSteps, eps);
        }

        // Attention sublayer
        kRmsNormBF16(m_gpu.stream, m_dH, L.attnNorm, m_dNorm, N_tok, D, eps);
        gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, N_tok, Hq * Dh, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, N_tok, Hkv * Dh, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, N_tok, Hkv * Dh, D);

        kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm,
                        nullptr, posOffset, B_cur, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
        kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, kvK, kvV,
                           posOffset, B_cur, S, Hkv, m_kvMaxSeq, Dh);
        kGqaAttentionBF16(m_gpu.stream, m_dQ, kvK, kvV, m_dAttnOut,
                          B_cur, S, posOffset, Hq, Hkv, m_kvMaxSeq, Dh);

        gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, N_tok, D, Hq * Dh);
        if (deltasActive && L.hasDelta) applyDelta(L.dO, m_dAttnOut, m_dProjOut);
        applyTorusDelta(i, passIdx, true, m_dAttnOut, m_dProjOut, Hq * Dh, D);
        kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);

        // Live steering hooks right after attn_sublayer (Pass 0 only — prevents N-fold multiplication during looping!)
        if (passIdx == 0 && m_egvActive && i == m_ctrl.leverLayer && m_dEgvCombined) {
            kAddBroadcastVecBF16(m_gpu.stream, m_dPartial, m_dEgvCombined, N_tok, D, 1.0f);
        }
        if (passIdx == 0 && m_affectActive) {
            auto ait = m_dAffectBias.find(i);
            if (ait != m_dAffectBias.end() && ait->second) {
                if (inStrands) {
                    kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, nullptr, ait->second, B_ep, K, S, D, 1.0f);
                } else {
                    kAddBroadcastVecBF16(m_gpu.stream, m_dPartial, ait->second, N_tok, D, 1.0f);
                }
            }
        }

        // Pre-MLP routing & SwiGLU MLP sublayer
        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                         L.mlpResQw, L.mlpResWU, L.mlpResSigma,
                         m_dH, N_tok, D, rEnergy, eSteps, eps);

        kRmsNormBF16(m_gpu.stream, m_dH, L.ffnNorm, m_dNorm, N_tok, D, eps);
        gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, N_tok, FFN, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, N_tok, FFN, D);
        if (deltasActive && L.hasDelta) {
            applyDelta(L.dGate, m_dNorm, m_dGate);
            applyDelta(L.dUp, m_dNorm, m_dUp);
        }
        kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, N_tok * FFN);
        gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, N_tok, D, FFN);
        if (deltasActive && L.hasDelta) applyDelta(L.dDown, m_dGate, m_dProjOut);
        applyTorusDelta(i, passIdx, false, m_dGate, m_dProjOut, FFN, D);
        kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);
        applyExternalHooksAtLayer(i, passIdx, B_cur, S, D, opts.applyExternalSteer, opts.patch, dPatch, true, nCommitted);

        if (allowCapture && wantsCapture(i)) {
            kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, N_tok * D);
            std::vector<uint16_t> hostBf(size_t(N_tok) * D);
            gpuMemcpyD2H(hostBf.data(), m_dStateSum, hostBf.size() * sizeof(uint16_t), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<float> cap(hostBf.size());
            for (size_t idx = 0; idx < hostBf.size(); ++idx) cap[idx] = bf16ToFloat(hostBf[idx]);
            out.captured[i] = std::move(cap);
        }
    };

    auto getPassGatePtr = [&](int passIdx) -> const float * {
        if (m_torus.present && m_torus.passGate && m_torus.maxPasses > 0) {
            int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
            return m_torus.passGate + size_t(pClamped) * K;
        }
        return m_dDefaultPassGate;
    };
    auto getPassEmbedPtr = [&](int passIdx) -> const uint16_t * {
        if (m_torus.present && m_torus.passEmbed && m_torus.maxPasses > 0) {
            int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
            return m_torus.passEmbed + size_t(pClamped) * D;
        }
        return nullptr;
    };

    // ── Block AttnRes Forward Loop (with Dual-Mode Toroidal Looping, v1 + v2) ─
    int nCommBandEntry = 0;

    for (const auto &br : blockRanges) {
        int bStart = br.first;
        int bEnd = br.second;

        // Mode B ("torus"): right before L30 (mergeAt), feed Pass 0 consensus back to L10 for passes 1..M-1!
        if (activeLoopMode == "torus" && activePasses >= 2 && inStrands && bStart == bandEndLayer && m_merge.present) {
            size_t bkBytes = size_t(B_cur) * S * D * sizeof(uint16_t);
            for (int c = nCommBandEntry; c < nCommitted; ++c) {
                gpuMemcpyD2D(m_dSavedCommitted[c], m_dCommitted[c], bkBytes, m_gpu.stream);
            }
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, bkBytes, m_gpu.stream);
            int savedNComm = nCommitted;
            bool hasBlock2 = (savedNComm > nCommBandEntry + 1);
            if (useTorusV2 && hasBlock2) {
                gpuMemcpyD2D(m_dTorusPrevBlock2, m_dCommitted[savedNComm - 1], bkBytes, m_gpu.stream);
            }

            for (int p = 1; p < activePasses; ++p) {
                float stepDt = 1.0f;
                if (useTorusV2) {
                    computeV2PhaseStep(p, activePasses, stepDt);
                    if (hasBlock2) gpuMemcpyD2D(m_dCommitted[savedNComm - 1], m_dTorusPrevBlock2, bkBytes, m_gpu.stream);
                }

                // Compute Pass-(p-1) consensus state h_merged
                kSumStackBF16(m_gpu.stream, m_dCommitted, savedNComm, m_dTorusPrevPartial, m_dStateSum, B_cur * S * D);
                computeMergeWeights(m_dStateSum);
                kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dStateSum, m_dTorusMerged, B_ep, K, S, D);

                // Broadcast consensus -> all K strands and RMS-scale-match to L9 band entry
                kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dTorusMerged, m_dPartial2, B_ep, K, S, D);
                if (useTorusV2) {
                    kRmsScaleMatchV2BF16(m_gpu.stream, m_dPartial2, m_dTorusEntry,
                                         m_torus.v2BridgeNorm, m_torus.v2PassEmbed, m_dTorusPhaseVec,
                                         m_dPartial, B_ep, K, S, D, eps);
                } else {
                    kRmsScaleMatchBF16(m_gpu.stream, m_dPartial2, m_dTorusEntry,
                                       m_torus.bridgeNorm, getPassEmbedPtr(p),
                                       m_dPartial, B_cur * S, D, eps);
                }

                // Re-run band blocks [bandStart..bandEndLayer) at passIdx = p
                nCommitted = nCommBandEntry;
                for (const auto &tbr : blockRanges) {
                    int tbS = tbr.first, tbE = tbr.second;
                    if (tbS < bandStart || tbS >= bandEndLayer) continue;
                    if (tbS == bandStart && m_strandEmbed) {
                        kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
                    }
                    const auto &Lb = m_layers[tbS];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                                     m_dH, B_cur * S, D, rEnergy, eSteps, eps);
                    gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, bkBytes, m_gpu.stream);
                    nCommitted++;
                    gpuMemsetZero(m_dPartial, bkBytes, m_gpu.stream);

                    for (int i = tbS; i < tbE; ++i) {
                        if (linksActive && i != tbS && m_links.count(i - 1)) runStrandLink(i - 1, p);
                        runLayer(i, p, i == tbS, p == activePasses - 1);
                    }
                    if (linksActive && m_links.count(tbE - 1)) runStrandLink(tbE - 1, p);
                }

                if (useTorusV2) {
                    // Fix Mode B discard bug: contractive leaky-blend BOTH Block 2 (L10..17) and Block 3 (L18..29)!
                    if (hasBlock2) {
                        kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevBlock2, m_dCommitted[savedNComm - 1],
                                        m_dTorusAlpha, m_dTorusPrevBlock2, B_ep, K, S, D);
                    }
                    for (int c = nCommBandEntry; c < savedNComm; ++c) {
                        gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], bkBytes, m_gpu.stream);
                    }
                    if (hasBlock2) {
                        gpuMemcpyD2D(m_dCommitted[savedNComm - 1], m_dTorusPrevBlock2, bkBytes, m_gpu.stream);
                    }
                    nCommitted = savedNComm;
                    gpuMemcpyD2D(m_dTorusTarget, m_dPartial, bkBytes, m_gpu.stream);
                    if (m_torus.v2OutA && m_torus.v2OutB) {
                        applyPerStrandLora(m_torus.v2OutA, m_torus.v2OutB, m_torus.outRank, D, D, m_dPartial, m_dTorusTarget, 1.0f, 1.0f);
                    }
                    kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusTarget,
                                    m_dTorusAlpha, m_dTorusPrevPartial, B_ep, K, S, D);
                } else {
                    stepDt = (m_cfg.torusEulerScale && activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
                    for (int c = nCommBandEntry; c < savedNComm; ++c) {
                        gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], bkBytes, m_gpu.stream);
                    }
                    nCommitted = savedNComm;
                    kPerStrandGateBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                            getPassGatePtr(p), B_ep, K, S, D, stepDt);
                    if (m_torus.present && m_torus.outA && m_torus.outB && m_torus.maxPasses > 0) {
                        int pClamped = std::min(p, m_torus.maxPasses - 1);
                        int rO = m_torus.outRank;
                        kRmsNormBF16(m_gpu.stream, m_dPartial, nullptr, m_dNorm, B_cur * S, D, eps);
                        gpuLinearBF16(m_gpu, m_dNorm, m_torus.outA + size_t(pClamped) * rO * D, m_dTorusDeltaTmp, B_cur * S, rO, D);
                        gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, m_torus.outB + size_t(pClamped) * D * rO, m_dTorusPrevPartial, B_cur * S, D, rO, stepDt, 1.0f);
                    }
                }
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, bkBytes, m_gpu.stream);
        }

        if (mergeAt && bStart == mergeAt) {
            runStrandMerge();
        }
        if (bandStart && bStart == bandStart) {
            // Single-root fronted fan-out 1 -> K right at L10 (5x less L0..9 compute!)
            if (singleRoot && !inStrands) {
                size_t ksBytes = size_t(B_in) * S * D * sizeof(uint16_t);
                for (int c = 0; c < nCommitted; ++c) {
                    kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dCommitted[c], m_dPartial2, 1, K, S, D);
                    gpuMemcpyD2D(m_dCommitted[c], m_dPartial2, ksBytes, m_gpu.stream);
                }
                kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dPartial, m_dPartial2, 1, K, S, D);
                gpuMemcpyD2D(m_dPartial, m_dPartial2, ksBytes, m_gpu.stream);
                B_cur = B_in;
                inStrands = true;
                linksActive = !m_ctrl.strandCut;
                deltasActive = !m_ctrl.strandDeltaOff;
            }
            if (activeLoopMode == "torus" && activePasses >= 2 && inStrands) {
                gpuMemcpyD2D(m_dTorusEntry, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
                nCommBandEntry = nCommitted;
            }
            if (m_strandEmbed) {
                kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
            }
        }

        // Boundary pre-attention routing (uses PREVIOUS committed blocks)
        if (nCommitted == 0) {
            gpuMemcpyD2D(m_dH, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
        } else {
            const auto &Lb = m_layers[bStart];
            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                             m_dH, B_cur * S, D, rEnergy, eSteps, eps);
        }

        // Commit at boundary
        gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
        nCommitted++;
        gpuMemsetZero(m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);

        // Pass 0 execution of this block
        bool isStrandLoopBlock = (activeLoopMode == "strand" && activePasses >= 2 && inStrands &&
                                  bStart == m_cfg.torusStart && bEnd == bandEndLayer);

        for (int i = bStart; i < bEnd; ++i) {
            if (linksActive && i != bStart && m_links.count(i - 1)) runStrandLink(i - 1, 0);
            if (bandStart && i == bandStart && i != bStart && m_strandEmbed) {
                kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
            }
            runLayer(i, 0, i == bStart, !isStrandLoopBlock);
        }
        if (linksActive && m_links.count(bEnd - 1)) runStrandLink(bEnd - 1, 0);

        // Matched-parameter N=1 ablation output bridge right after Block 3
        if (ablationOnePass && inStrands && bStart == m_cfg.torusStart && bEnd == bandEndLayer &&
            m_torus.v2OutA && m_torus.v2OutB) {
            gpuMemcpyD2D(m_dTorusTarget, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
            applyPerStrandLora(m_torus.v2OutA, m_torus.v2OutB, m_torus.outRank, D, D, m_dPartial, m_dTorusTarget, 1.0f, 1.0f);
            gpuMemcpyD2D(m_dPartial, m_dTorusTarget, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
        }

        // Mode A ("strand"): loop individual diverged strands through [18..29] for passes 1..M-1!
        if (isStrandLoopBlock) {
            size_t bkBytes = size_t(B_cur) * S * D * sizeof(uint16_t);
            int cSlot = nCommitted - 1;
            gpuMemcpyD2D(m_dSavedCommitted[cSlot], m_dCommitted[cSlot], bkBytes, m_gpu.stream);
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, bkBytes, m_gpu.stream);

            for (int p = 1; p < activePasses; ++p) {
                if (useTorusV2) {
                    float stepDt = 1.0f;
                    computeV2PhaseStep(p, activePasses, stepDt);

                    // Clean AttnRes re-entry: ONLY band delta (L10..17 + h^(p-1)) — zero Embed+L0..9 double-counting!
                    kAddTwoBF16(m_gpu.stream, m_dSavedCommitted[cSlot], m_dTorusPrevPartial, m_dStateSum, B_cur * S * D);
                    kRmsScaleMatchV2BF16(m_gpu.stream, m_dStateSum, m_dSavedCommitted[cSlot],
                                         m_torus.v2BridgeNorm, m_torus.v2PassEmbed, m_dTorusPhaseVec,
                                         m_dTorusReentry, B_ep, K, S, D, eps);

                    // Fix phantom zero-source bug at L18: route pre-attention BEFORE committing & zeroing partial!
                    const auto &Lb = m_layers[bStart];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, cSlot, m_dTorusReentry,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                                     m_dH, B_cur * S, D, rEnergy, eSteps, eps);
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dTorusReentry, bkBytes, m_gpu.stream);
                    gpuMemsetZero(m_dPartial, bkBytes, m_gpu.stream);

                    for (int i = bStart; i < bEnd; ++i) {
                        if (linksActive && i != bStart && m_links.count(i - 1)) runStrandLink(i - 1, p);
                        runLayer(i, p, i == bStart, p == activePasses - 1);
                    }
                    if (linksActive && m_links.count(bEnd - 1)) runStrandLink(bEnd - 1, p);

                    // Restore original boundary source, apply per-strand output bridge + contractive leaky blend!
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dSavedCommitted[cSlot], bkBytes, m_gpu.stream);
                    gpuMemcpyD2D(m_dTorusTarget, m_dPartial, bkBytes, m_gpu.stream);
                    if (m_torus.v2OutA && m_torus.v2OutB) {
                        applyPerStrandLora(m_torus.v2OutA, m_torus.v2OutB, m_torus.outRank, D, D, m_dPartial, m_dTorusTarget, 1.0f, 1.0f);
                    }
                    kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusTarget,
                                    m_dTorusAlpha, m_dTorusPrevPartial, B_ep, K, S, D);
                } else {
                    kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dTorusPrevPartial, m_dStateSum, B_cur * S * D);
                    kRmsScaleMatchBF16(m_gpu.stream, m_dStateSum, m_dSavedCommitted[cSlot],
                                       m_torus.bridgeNorm, getPassEmbedPtr(p),
                                       m_dTorusReentry, B_cur * S, D, eps);

                    // Temporarily swap boundary source cSlot -> RMS-matched re-entry state
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dTorusReentry, bkBytes, m_gpu.stream);
                    gpuMemsetZero(m_dPartial, bkBytes, m_gpu.stream);

                    for (int i = bStart; i < bEnd; ++i) {
                        if (linksActive && i != bStart && m_links.count(i - 1)) runStrandLink(i - 1, p);
                        runLayer(i, p, false, p == activePasses - 1);
                    }
                    if (linksActive && m_links.count(bEnd - 1)) runStrandLink(bEnd - 1, p);

                    // Restore original boundary source and gate-blend refined delta per-strand!
                    float stepDt = (m_cfg.torusEulerScale && activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dSavedCommitted[cSlot], bkBytes, m_gpu.stream);
                    kPerStrandGateBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                            getPassGatePtr(p), B_ep, K, S, D, stepDt);
                    if (m_torus.present && m_torus.outA && m_torus.outB && m_torus.maxPasses > 0) {
                        int pClamped = std::min(p, m_torus.maxPasses - 1);
                        int rO = m_torus.outRank;
                        kRmsNormBF16(m_gpu.stream, m_dPartial, nullptr, m_dNorm, B_cur * S, D, eps);
                        gpuLinearBF16(m_gpu, m_dNorm, m_torus.outA + size_t(pClamped) * rO * D, m_dTorusDeltaTmp, B_cur * S, rO, D);
                        gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, m_torus.outB + size_t(pClamped) * D * rO, m_dTorusPrevPartial, B_cur * S, D, rO, stepDt, 1.0f);
                    }
                }
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, bkBytes, m_gpu.stream);
        }
    }

    // ── Final Routing + Final RMSNorm ─────────────────────────────────────────
    int N_out = B_cur * S;
    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                     m_finalResQw, m_finalResWU, m_finalResSigma,
                     m_dH, N_out, D, rEnergy, eSteps, eps);
    kRmsNormBF16(m_gpu.stream, m_dH, m_finalNormW, m_dNorm, N_out, D, eps);

    // Copy final hidden states to host (BF16 -> F32)
    std::vector<uint16_t> hBf(size_t(N_out) * D);
    gpuMemcpyD2H(hBf.data(), m_dNorm, hBf.size() * sizeof(uint16_t), m_gpu.stream);

    // Compute LM head logits for the LAST token of each row [B_cur, V] (FP32)
    for (int b = 0; b < B_cur; ++b) {
        const uint16_t *hLastDev = m_dNorm + (size_t(b) * S + (S - 1)) * D;
        gpuLinearBF16ToF32(m_gpu, hLastDev, m_embedW, m_dLogits + size_t(b) * m_cfg.vocabSize,
                           1, m_cfg.vocabSize, D);
    }
    out.logitsLast.resize(size_t(B_cur) * m_cfg.vocabSize);
    gpuMemcpyD2H(out.logitsLast.data(), m_dLogits, out.logitsLast.size() * sizeof(float), m_gpu.stream);
    gpuSync(m_gpu.stream);

    out.hiddenLast.resize(hBf.size());
    for (size_t idx = 0; idx < hBf.size(); ++idx) out.hiddenLast[idx] = bf16ToFloat(hBf[idx]);

    return true;
}

// ── Sampling & Geometric Health ───────────────────────────────────────────────

ChoirEngine::SampleResult ChoirEngine::sampleNextToken(const float *logits, int V,
                                                       float temperature, int topK, float topP, float minP,
                                                       float repPenalty, const std::vector<int32_t> &seen,
                                                       uint64_t &rngState) const {
    std::vector<float> lg(logits, logits + V);

    if (!m_lexotomyBiases.empty()) {
        for (const auto &kv : m_lexotomyBiases) {
            if (kv.first >= 0 && kv.first < V) {
                lg[kv.first] += kv.second;
            }
        }
    }

    if (repPenalty > 1.0f && !seen.empty()) {
        for (int32_t id : seen) {
            if (id >= 0 && id < V) {
                if (lg[id] > 0.0f) lg[id] /= repPenalty;
                else lg[id] *= repPenalty;
            }
        }
    }

    // Compute raw entropy & top prob (pre-temperature for diagnostic clarity)
    float maxL = *std::max_element(lg.begin(), lg.end());
    double sumE = 0.0;
    for (int i = 0; i < V; ++i) sumE += std::exp(double(lg[i] - maxL));
    double ent = 0.0;
    double topPVal = 0.0;
    int argmax = 0;
    for (int i = 0; i < V; ++i) {
        double p = std::exp(double(lg[i] - maxL)) / sumE;
        if (p > topPVal) { topPVal = p; argmax = i; }
        if (p > 1e-12) ent -= p * std::log(p);
    }

    SampleResult res;
    res.entropy = float(ent);
    res.topProb = float(topPVal);

    if (temperature <= 1e-5f) {
        res.tokenId = argmax;
        return res;
    }

    float invT = 1.0f / temperature;
    maxL = -1e30f;
    for (int i = 0; i < V; ++i) {
        lg[i] *= invT;
        if (lg[i] > maxL) maxL = lg[i];
    }

    std::vector<std::pair<float, int>> items;
    items.reserve(256);
    float sumP = 0.0f;
    std::vector<float> probs(V);
    float pMax = 0.0f;
    for (int i = 0; i < V; ++i) {
        float p = std::exp(lg[i] - maxL);
        probs[i] = p;
        sumP += p;
        if (p > pMax) pMax = p;
    }
    float thresh = (minP > 0.0f) ? (minP * pMax) : 0.0f;
    for (int i = 0; i < V; ++i) {
        if (probs[i] >= thresh && probs[i] > 1e-9f * sumP) {
            items.push_back({probs[i] / sumP, i});
        }
    }
    std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    if (topK > 0 && int(items.size()) > topK) items.resize(topK);
    if (topP > 0.0f && topP < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < items.size(); ++keep) {
            cum += items[keep].first;
            if (cum >= topP) { keep++; break; }
        }
        if (keep < items.size() && keep > 0) items.resize(keep);
    }

    float renorm = 0.0f;
    for (const auto &it : items) renorm += it.first;
    float r = randUniform01(rngState) * renorm;
    float acc = 0.0f;
    res.tokenId = items.empty() ? argmax : items.back().second;
    for (const auto &it : items) {
        acc += it.first;
        if (r <= acc) { res.tokenId = it.second; break; }
    }
    return res;
}


nlohmann::json ChoirEngine::computeHealth(const std::vector<float> &vecs, int N, int D) {
    nlohmann::json o = nlohmann::json::object();
    if (N < 2 || D <= 0) {
        o["rankme"] = 1.0;
        o["anisotropy"] = 0.0;
        return o;
    }
    std::vector<float> norms(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) { double v = vecs[size_t(i) * D + d]; s += v * v; }
        norms[i] = float(std::sqrt(s + 1e-12));
    }
    double cosSum = 0.0;
    int pairs = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += double(vecs[size_t(i) * D + d]) * vecs[size_t(j) * D + d];
            cosSum += dot / (double(norms[i]) * norms[j]);
            pairs++;
        }
    }
    double aniso = (pairs > 0) ? (cosSum / pairs) : 0.0;

    int M = std::min(N, 64);
    std::vector<double> G(size_t(M) * M, 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = i; j < M; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += double(vecs[size_t(i) * D + d]) * vecs[size_t(j) * D + d];
            G[size_t(i) * M + j] = G[size_t(j) * M + i] = dot;
        }
    }
    for (int iter = 0; iter < 50 * M; ++iter) {
        int p = 0, q = 1;
        double maxOff = 0.0;
        for (int i = 0; i < M; ++i) {
            for (int j = i + 1; j < M; ++j) {
                double v = std::fabs(G[size_t(i) * M + j]);
                if (v > maxOff) { maxOff = v; p = i; q = j; }
            }
        }
        if (maxOff < 1e-9) break;
        double app = G[size_t(p) * M + p], aqq = G[size_t(q) * M + q], apq = G[size_t(p) * M + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        G[size_t(p) * M + p] = app - t * apq;
        G[size_t(q) * M + q] = aqq + t * apq;
        G[size_t(p) * M + q] = G[size_t(q) * M + p] = 0.0;
        for (int r = 0; r < M; ++r) {
            if (r == p || r == q) continue;
            double arp = G[size_t(r) * M + p], arq = G[size_t(r) * M + q];
            G[size_t(r) * M + p] = G[size_t(p) * M + r] = c * arp - s * arq;
            G[size_t(r) * M + q] = G[size_t(q) * M + r] = s * arp + c * arq;
        }
    }
    std::vector<double> sv;
    double svSum = 0.0;
    for (int i = 0; i < M; ++i) {
        double ev = std::max(0.0, G[size_t(i) * M + i]);
        double s = std::sqrt(ev);
        sv.push_back(s);
        svSum += s;
    }
    double ent = 0.0;
    if (svSum > 1e-12) {
        for (double s : sv) {
            double p = s / svSum;
            if (p > 1e-12) ent -= p * std::log(p);
        }
    }
    o["rankme"] = std::round(std::exp(ent) * 100.0) / 100.0;
    o["anisotropy"] = std::round(aniso * 1000.0) / 1000.0;
    return o;
}

// ── State JSON ────────────────────────────────────────────────────────────────

nlohmann::json ChoirEngine::formatLinkMassJson(const std::unordered_map<int, std::vector<std::vector<float>>> &lm) const {
    nlohmann::json out = nlohmann::json::object();
    for (const auto &kv : lm) {
        nlohmann::json bySrc = nlohmann::json::array();
        nlohmann::json nullArr = nlohmann::json::array();
        for (const auto &r : kv.second) {
            if (r.empty()) continue;
            nlohmann::json ja = nlohmann::json::array();
            for (size_t c = 0; c + 1 < r.size(); ++c) {
                ja.push_back(std::round(double(r[c]) * 10000.0) / 10000.0);
            }
            bySrc.push_back(std::move(ja));
            nullArr.push_back(std::round(double(r.back()) * 10000.0) / 10000.0);
        }
        double ws = 0.0;
        auto lit = m_links.find(kv.first);
        if (lit != m_links.end()) ws = std::tanh(double(lit->second.alpha));
        out[std::to_string(kv.first)] = {
            {"by_source", std::move(bySrc)},
            {"null", std::move(nullArr)},
            {"write_size", std::round(ws * 10000.0) / 10000.0},
        };
    }
    return out;
}

nlohmann::json ChoirEngine::stateJson() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    nlohmann::json o = nlohmann::json::object();
    o["loaded"] = m_loaded;
    o["backend"] = "native-cuda";
    o["revision"] = m_revision;
    o["model_path"] = m_modelPath;
    o["device"] = m_gpu.deviceName;
    o["vram_used_mb"] = int((m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024 * 1024));
    o["vram_total_mb"] = int(m_gpu.totalMemBytes / (1024 * 1024));
    o["strand_k"] = m_cfg.strandK;
    o["strand_k_grown"] = m_cfg.strandKGrown;
    o["num_layers"] = m_cfg.numLayers;
    o["hidden_size"] = m_cfg.hiddenSize;
    o["torus_arch"] = m_cfg.torusArch;
    o["torus_mode"] = m_cfg.torusMode;
    o["torus_version"] = m_torus.present ? m_torus.version : m_cfg.torusVersion;
    o["torus_passes"] = m_cfg.torusPasses;
    o["torus_present"] = m_torus.present;
    o["torus_euler_scale"] = m_cfg.torusEulerScale;
    if (m_torus.present && m_torus.version == 2 && !m_torus.v2GateBaseHost.empty()) {
        nlohmann::json ga = nlohmann::json::array();
        for (float g : m_torus.v2GateBaseHost) {
            double sig = 1.0 / (1.0 + std::exp(-double(g)));
            ga.push_back(std::round(sig * 10000.0) / 10000.0);
        }
        o["torus_gates"] = std::move(ga);
    } else if (m_torus.present && !m_torus.passGateHost.empty()) {
        nlohmann::json ga = nlohmann::json::array();
        for (float g : m_torus.passGateHost) ga.push_back(std::round(double(std::tanh(g)) * 10000.0) / 10000.0);
        o["torus_gates"] = std::move(ga);
    }

    o["aliases"] = m_aliases;
    o["link_layers"] = m_cfg.strandLinkLayers;

    nlohmann::json ctrl = nlohmann::json::object();
    ctrl["strand_cut"] = m_ctrl.strandCut;
    ctrl["strand_delta_off"] = m_ctrl.strandDeltaOff;
    ctrl["energy_steps"] = m_ctrl.energySteps;
    ctrl["loop_passes"] = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
    ctrl["loop_mode"] = !m_ctrl.loopMode.empty() ? m_ctrl.loopMode : m_cfg.torusMode;
    ctrl["value_off"] = m_ctrl.valueOff;
    ctrl["present"] = m_ctrl.present;
    ctrl["mix"] = m_ctrl.mix;
    ctrl["strand_hear"] = m_ctrl.hear;
    ctrl["v7"] = m_ctrl.v7;
    ctrl["vrep"] = m_ctrl.vrep;
    ctrl["vmargin"] = m_ctrl.vmargin;
    ctrl["veos"] = m_ctrl.veos;
    ctrl["lever_k"] = m_ctrl.leverK;
    ctrl["lever_n"] = m_ctrl.leverN;
    ctrl["lever_s"] = m_ctrl.leverS;
    o["control"] = std::move(ctrl);

    o["last_link_mass"] = m_lastLinkMass;
    o["telemetry"] = m_lastTelemetry;
    o["models"] = listAvailableModels();
    o["affect_ready"] = m_affectLoaded;
    o["egv_ready"] = m_egvLoaded;
    return o;
}

// ── [1] WEAVE: KV-Cached Fronted / Plain Generation ───────────────────────────

nlohmann::json ChoirEngine::runWeave(const nlohmann::json &req,
                                     std::function<void(const nlohmann::json &)> tokenCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    nlohmann::json res = nlohmann::json::object();
    if (!m_loaded) {
        res["error"] = "No model loaded";
        return res;
    }

    std::string prompt = req.value("prompt", std::string());
    std::string mode = req.value("mode", std::string("fronted"));
    bool chatFormat = req.value("chat_format", false);
    int maxTokens = std::clamp(req.value("max_tokens", 80), 1, 512);
    float temperature = float(req.value("temperature", 0.7));
    int topK = req.value("top_k", 40);
    float topP = float(req.value("top_p", 0.92));
    float minP = float(req.value("min_p", 0.05));
    float repPenalty = float(req.value("repetition_penalty", 1.15));
    uint64_t seed = uint64_t(req.value("seed", 42));
    if (seed == 0) seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());

    auto encodeWithChatSpecials = [&](const std::string &txt) {
        if (m_cfg.vocabSize != 49152) {
            return m_tok.encode(txt);
        }
        return m_tok.encodeWithSpecials(txt);
    };

    std::vector<int32_t> promptIds;
    if (chatFormat && m_cfg.vocabSize == 49152 && prompt.find("<|im_start|>") == std::string::npos) {
        promptIds.push_back(m_tok.imStartId());
        auto uIds = m_tok.encode("user\n" + prompt);
        promptIds.insert(promptIds.end(), uIds.begin(), uIds.end());
        promptIds.push_back(m_tok.imEndId());
        auto nlIds = m_tok.encode("\n");
        promptIds.insert(promptIds.end(), nlIds.begin(), nlIds.end());
        promptIds.push_back(m_tok.imStartId());
        auto aIds = m_tok.encode("assistant\n");
        promptIds.insert(promptIds.end(), aIds.begin(), aIds.end());
    } else {
        promptIds = encodeWithChatSpecials(prompt);
    }
    if (promptIds.empty()) promptIds.push_back(m_tok.bosId());
    const bool stopOnImEnd = chatFormat || (m_cfg.vocabSize == 49152 && prompt.find("<|im_start|>") != std::string::npos);
    const int K = m_cfg.strandK;
    const bool fronted = (mode != "plain" && K > 0);
    const int B_in = fronted ? K : 1;

    auto t0 = std::chrono::steady_clock::now();
    resetKvCache();

    std::vector<int32_t> preIds;
    preIds.reserve(size_t(B_in) * promptIds.size());
    for (int r = 0; r < B_in; ++r) preIds.insert(preIds.end(), promptIds.begin(), promptIds.end());

    const bool wantXeno = bool(m_xenoTapCb) && !req.value("skip_xeno", false);

    ForwardOptions opts;
    opts.useStrands = fronted;
    opts.mergeMid = fronted;
    opts.useKvCache = true;
    opts.captureXenoTaps = wantXeno;
    opts.posOffset = 0;
    opts.promptLen = int(promptIds.size());
    opts.recordMass = (maxTokens == 1 && fronted);

    ForwardOutput out;
    std::string err;
    if (!forward(preIds, B_in, int(promptIds.size()), {}, {}, opts, out, &err)) {
        res["error"] = err;
        return res;
    }

    if (wantXeno && out.xenoNumTaps > 0 && !out.xenoTaps.empty()) {
        const int nt = out.xenoNumTaps;
        const int D = m_cfg.hiddenSize;
        const size_t stride = size_t(nt) * size_t(D);
        for (int t = 0; t < int(promptIds.size()); ++t) {
            if (size_t(t + 1) * stride > out.xenoTaps.size()) break;
            std::vector<float> slice(out.xenoTaps.begin() + size_t(t) * stride,
                                     out.xenoTaps.begin() + size_t(t + 1) * stride);
            m_xenoTapCb(slice, nt, D, promptIds[t], m_tok.decodeOne(promptIds[t]), t, false, true);
        }
    }

    nlohmann::json tokensArr = nlohmann::json::array();
    std::vector<int> leadCounts(std::max(1, K), 0);
    std::vector<int32_t> generated;
    std::string fullGenText;
    std::vector<float> finalHiddenAccum;
    int pos = int(promptIds.size());

    for (int step = 0; step < maxTokens; ++step) {
        auto sr = sampleNextToken(out.logitsLast.data(), m_cfg.vocabSize,
                                  temperature, topK, topP, minP, repPenalty, generated, seed);
        if (sr.tokenId == m_tok.eosId() || (stopOnImEnd && sr.tokenId == m_tok.imEndId())) break;

        nlohmann::json wArr = nlohmann::json::array();
        int lead = 0;
        if (fronted && !out.mergeW.empty()) {
            int lastOff = (int(out.mergeW.size()) / K - 1) * K;
            float best = -1.0f;
            for (int k = 0; k < K; ++k) {
                float w = out.mergeW[lastOff + k];
                wArr.push_back(std::round(double(w) * 10000.0) / 10000.0);
                if (w > best) { best = w; lead = k; }
            }
        } else {
            wArr.push_back(1.0);
            for (int k = 1; k < K; ++k) wArr.push_back(0.0);
        }
        if (lead < int(leadCounts.size())) leadCounts[lead]++;

        std::string tokText = m_tok.decodeOne(sr.tokenId);
        fullGenText += tokText;
        generated.push_back(sr.tokenId);

        if (out.hiddenLast.size() >= size_t(m_cfg.hiddenSize)) {
            size_t hOff = out.hiddenLast.size() - size_t(m_cfg.hiddenSize);
            finalHiddenAccum.insert(finalHiddenAccum.end(),
                                    out.hiddenLast.begin() + hOff, out.hiddenLast.end());
        }

        nlohmann::json tokObj = {
            {"id", sr.tokenId},
            {"text", tokText},
            {"lead", lead},
            {"weights", wArr},
            {"entropy", std::round(double(sr.entropy) * 1000.0) / 1000.0},
            {"top_prob", std::round(double(sr.topProb) * 1000.0) / 1000.0},
        };
        tokensArr.push_back(tokObj);
        if (tokenCb) tokenCb(tokObj);

        const bool isLast = (step + 1 >= maxTokens);
        if (isLast && !wantXeno) break;

        std::vector<int32_t> stepIds(B_in, sr.tokenId);
        ForwardOptions sOpts;
        sOpts.useStrands = fronted;
        sOpts.mergeMid = fronted;
        sOpts.useKvCache = true;
        sOpts.captureXenoTaps = wantXeno;
        sOpts.posOffset = pos;
        sOpts.promptLen = int(promptIds.size());
        sOpts.recordMass = (step + 2 >= maxTokens) && fronted;

        if (!forward(stepIds, B_in, 1, {}, {}, sOpts, out, &err)) {
            res["error"] = err;
            break;
        }
        if (wantXeno && out.xenoNumTaps > 0 && !out.xenoTaps.empty()) {
            m_xenoTapCb(out.xenoTaps, out.xenoNumTaps, m_cfg.hiddenSize,
                        sr.tokenId, tokText, pos, false, false);
        }
        pos++;
        if (isLast) break;
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsedSec = std::chrono::duration<double>(t1 - t0).count();
    double tokPerSec = (elapsedSec > 1e-6) ? (double(generated.size()) / elapsedSec) : 0.0;

    if (!out.linkMass.empty()) {
        m_lastLinkMass = formatLinkMassJson(out.linkMass);
    }
    nlohmann::json health = computeHealth(finalHiddenAccum, int(generated.size()), m_cfg.hiddenSize);
    health["tok_per_s"] = std::round(tokPerSec * 10.0) / 10.0;
    health["elapsed_ms"] = int(elapsedSec * 1000.0);
    m_lastTelemetry = health;

    res["text"] = fullGenText;
    res["tokens"] = std::move(tokensArr);
    res["lead_counts"] = leadCounts;
    res["tok_per_s"] = health["tok_per_s"];
    res["elapsed_ms"] = health["elapsed_ms"];
    res["health"] = health;
    res["link_mass"] = m_lastLinkMass;
    return res;
}

// ── Live Multi-Depth Xenobrane Mean-Pooled Extraction ─────────────────────────

nlohmann::json ChoirEngine::extractXenoMeanTaps(const std::vector<std::string> &prompts,
                                                std::vector<float> &outFlat,
                                                int &outNumTaps, int &outHiddenDim,
                                                std::function<void(int, int)> progressCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    nlohmann::json res = nlohmann::json::object();
    if (!m_loaded) {
        res["ok"] = false;
        res["error"] = "No model loaded";
        return res;
    }
    const int N = int(prompts.size());
    const int D = m_cfg.hiddenSize;
    const int K = m_cfg.strandK;
    const bool useStrands = (m_cfg.torusArch == "toroid_v2_muses" && K > 0);
    const int B_in = useStrands ? K : 1;
    outNumTaps = 0;
    outHiddenDim = D;
    outFlat.clear();

    for (int i = 0; i < N; ++i) {
        auto ids = m_tok.encode(prompts[i]);
        if (ids.empty()) ids.push_back(m_tok.bosId());
        if (int(ids.size()) > 128) ids.resize(128);
        const int S = int(ids.size());
        std::vector<int32_t> batchIds;
        batchIds.reserve(size_t(B_in) * S);
        for (int b = 0; b < B_in; ++b) batchIds.insert(batchIds.end(), ids.begin(), ids.end());

        ForwardOptions opts;
        opts.useStrands = useStrands;
        opts.mergeMid = useStrands;
        opts.useKvCache = false;
        opts.captureXenoTaps = true;
        ForwardOutput out;
        std::string err;
        if (!forward(batchIds, B_in, S, {}, {}, opts, out, &err) || out.xenoNumTaps <= 0) {
            res["ok"] = false;
            res["error"] = err.empty() ? "Xenobrane tap capture unsupported on this arch" : err;
            return res;
        }
        if (outNumTaps == 0) {
            outNumTaps = out.xenoNumTaps;
            outFlat.assign(size_t(N) * size_t(outNumTaps) * size_t(D), 0.0f);
        }
        const float invS = 1.0f / float(S);
        float *dstBase = outFlat.data() + size_t(i) * size_t(outNumTaps) * size_t(D);
        for (int t = 0; t < S; ++t) {
            const float *srcBase = out.xenoTaps.data() + size_t(t) * size_t(outNumTaps) * size_t(D);
            for (size_t j = 0; j < size_t(outNumTaps) * size_t(D); ++j) {
                dstBase[j] += srcBase[j] * invS;
            }
        }
        if (progressCb && ((i + 1) % 25 == 0 || i + 1 == N)) progressCb(i + 1, N);
    }
    res["ok"] = true;
    res["count"] = N;
    res["num_taps"] = outNumTaps;
    res["hidden_dim"] = D;
    return res;
}

// ── [2] SELVES: Multi-Self Memory Lab ─────────────────────────────────────────

nlohmann::json ChoirEngine::runSelves(const nlohmann::json &req) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    nlohmann::json res = nlohmann::json::object();
    if (!m_loaded || m_cfg.strandK <= 0) {
        res["error"] = "No strand model loaded";
        return res;
    }

    const int K = m_cfg.strandK;
    std::string trunk = req.value("trunk", std::string());
    nlohmann::json selvesIn = req.value("selves", nlohmann::json::array());
    int topN = std::clamp(req.value("top_k_predictions", 8), 1, 20);
    int contTokens = std::clamp(req.value("continue_tokens", req.value("generate_tokens", 0)), 0, 128);
    float temperature = float(req.value("temperature", 0.0));

    std::vector<int32_t> trunkIds = trunk.empty() ? std::vector<int32_t>{} : m_tok.encode(trunk);

    std::vector<std::vector<int32_t>> rowsIds(K);
    std::vector<std::vector<int32_t>> rowsTicks(K);
    int maxLen = 1;

    for (int k = 0; k < K; ++k) {
        nlohmann::json entry = (selvesIn.is_array() && k < int(selvesIn.size()) && selvesIn[k].is_object())
                                   ? selvesIn[k]
                                   : nlohmann::json::object();
        std::string txt = entry.value("text", std::string());
        int tk = entry.value("tick", 0);
        std::vector<int32_t> bIds = txt.empty() ? std::vector<int32_t>{} : m_tok.encode(txt);

        rowsIds[k] = trunkIds;
        rowsIds[k].insert(rowsIds[k].end(), bIds.begin(), bIds.end());
        rowsTicks[k].assign(trunkIds.size(), -1);
        rowsTicks[k].insert(rowsTicks[k].end(), bIds.size(), tk);
        if (rowsIds[k].empty()) {
            rowsIds[k].push_back(m_tok.bosId());
            rowsTicks[k].push_back(tk);
        }
        maxLen = std::max(maxLen, int(rowsIds[k].size()));
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> flatIds(size_t(K) * maxLen, m_tok.eosId());
    std::vector<int32_t> flatTicks(size_t(K) * maxLen, 0);
    std::vector<int32_t> flatValid(size_t(K) * maxLen, 0);
    for (int k = 0; k < K; ++k) {
        for (size_t i = 0; i < rowsIds[k].size(); ++i) {
            flatIds[size_t(k) * maxLen + i] = rowsIds[k][i];
            flatTicks[size_t(k) * maxLen + i] = rowsTicks[k][i];
            flatValid[size_t(k) * maxLen + i] = 1;
        }
    }

    resetKvCache();
    ForwardOptions opts;
    opts.useStrands = true;
    opts.mergeMid = false;
    opts.recordMass = true;
    opts.useKvCache = false;

    ForwardOutput out;
    std::string err;
    if (!forward(flatIds, K, maxLen, flatTicks, flatValid, opts, out, &err)) {
        res["error"] = err;
        return res;
    }

    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    std::vector<float> finalVecs(size_t(K) * D);
    std::vector<uint16_t> finalBf(size_t(K) * D);
    for (int k = 0; k < K; ++k) {
        int lastPos = int(rowsIds[k].size()) - 1;
        size_t off = (size_t(k) * maxLen + lastPos) * D;
        for (int d = 0; d < D; ++d) {
            float v = out.hiddenLast[off + d];
            finalVecs[size_t(k) * D + d] = v;
            finalBf[size_t(k) * D + d] = floatToBf16(v);
        }
    }
    gpuMemcpyH2D(m_dH, finalBf.data(), finalBf.size() * sizeof(uint16_t), m_gpu.stream);
    gpuLinearBF16ToF32(m_gpu, m_dH, m_embedW, m_dLogits, K, V, D);
    std::vector<float> logitsK(size_t(K) * V);
    gpuMemcpyD2H(logitsK.data(), m_dLogits, logitsK.size() * sizeof(float), m_gpu.stream);
    gpuSync(m_gpu.stream);

    std::vector<std::string> continuations(K);
    if (contTokens > 0) {
        uint64_t rng = 42;
        auto curIds = rowsIds;
        auto curTicks = rowsTicks;
        for (int step = 0; step < contTokens; ++step) {
            int newMax = 1;
            for (int k = 0; k < K; ++k) {
                auto sr = sampleNextToken(logitsK.data() + size_t(k) * V, V, temperature, 40, 0.92f, 0.05f, 1.15f, {}, rng);
                if (sr.tokenId != m_tok.eosId()) {
                    continuations[k] += m_tok.decodeOne(sr.tokenId);
                    curIds[k].push_back(sr.tokenId);
                    curTicks[k].push_back(curTicks[k].back());
                }
                newMax = std::max(newMax, int(curIds[k].size()));
            }
            if (step + 1 >= contTokens) break;

            std::vector<int32_t> fIds(size_t(K) * newMax, m_tok.eosId());
            std::vector<int32_t> fTks(size_t(K) * newMax, 0);
            std::vector<int32_t> fVld(size_t(K) * newMax, 0);
            for (int k = 0; k < K; ++k) {
                for (size_t i = 0; i < curIds[k].size(); ++i) {
                    fIds[size_t(k) * newMax + i] = curIds[k][i];
                    fTks[size_t(k) * newMax + i] = curTicks[k][i];
                    fVld[size_t(k) * newMax + i] = 1;
                }
            }
            ForwardOptions cOpts;
            cOpts.useStrands = true;
            cOpts.mergeMid = false;
            ForwardOutput cOut;
            if (!forward(fIds, K, newMax, fTks, fVld, cOpts, cOut, &err)) break;

            for (int k = 0; k < K; ++k) {
                int lp = int(curIds[k].size()) - 1;
                size_t off = (size_t(k) * newMax + lp) * D;
                for (int d = 0; d < D; ++d) finalBf[size_t(k) * D + d] = floatToBf16(cOut.hiddenLast[off + d]);
            }
            gpuMemcpyH2D(m_dH, finalBf.data(), finalBf.size() * sizeof(uint16_t), m_gpu.stream);
            gpuLinearBF16ToF32(m_gpu, m_dH, m_embedW, m_dLogits, K, V, D);
            gpuMemcpyD2H(logitsK.data(), m_dLogits, logitsK.size() * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
        }
    }

    nlohmann::json selvesOut = nlohmann::json::array();
    for (int k = 0; k < K; ++k) {
        const float *lg = logitsK.data() + size_t(k) * V;
        float maxL = *std::max_element(lg, lg + V);
        double sumE = 0.0;
        for (int v = 0; v < V; ++v) sumE += std::exp(double(lg[v] - maxL));
        std::vector<std::pair<float, int>> top;
        top.reserve(256);
        double ent = 0.0;
        for (int v = 0; v < V; ++v) {
            double p = std::exp(double(lg[v] - maxL)) / sumE;
            if (p > 1e-12) ent -= p * std::log(p);
            if (p > 1e-4) top.push_back({float(p), v});
        }
        std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        if (int(top.size()) > topN) top.resize(topN);

        nlohmann::json preds = nlohmann::json::array();
        for (const auto &it : top) {
            preds.push_back({
                {"id", it.second},
                {"token", m_tok.decodeOne(it.second)},
                {"prob", std::round(double(it.first) * 10000.0) / 10000.0},
            });
        }

        selvesOut.push_back({
            {"strand", k},
            {"alias", k < int(m_aliases.size()) ? m_aliases[k] : ("S" + std::to_string(k))},
            {"tick", rowsTicks[k].back()},
            {"n_tokens", int(rowsIds[k].size())},
            {"entropy", std::round(ent * 1000.0) / 1000.0},
            {"top_predictions", preds},
            {"top_k", preds},
            {"continuation", continuations[k]},
            {"generated", continuations[k]},
        });
    }

    auto t1 = std::chrono::steady_clock::now();
    m_lastLinkMass = formatLinkMassJson(out.linkMass);
    nlohmann::json health = computeHealth(finalVecs, K, D);
    health["elapsed_ms"] = int(std::chrono::duration<double, std::milli>(t1 - t0).count());
    m_lastTelemetry = health;

    res["selves"] = std::move(selvesOut);
    res["link_mass"] = m_lastLinkMass;
    res["health"] = health;
    res["elapsed_ms"] = health["elapsed_ms"];
    return res;
}

// ── [1] WEAVE 4-Way Lesion Matrix ─────────────────────────────────────────────

nlohmann::json ChoirEngine::runLesion(const nlohmann::json &req) {
    nlohmann::json res = nlohmann::json::object();
    if (!m_loaded) {
        res["error"] = "No model loaded";
        return res;
    }

    ControlState saved = controlState();
    nlohmann::json results = nlohmann::json::array();

    struct Cond { const char *name; const char *desc; bool plain; bool cut; bool deltaOff; };
    const Cond conds[] = {
        {"live",      "Full braided model (deltas + links + merge)", false, false, false},
        {"cut",       "Links cut (no cross-strand reading)",         false, true,  false},
        {"no_deltas", "Private deltas off (shared trunk + links)",   false, false, true},
        {"plain",     "Plain single trunk (no strands)",             true,  true,  true},
    };

    nlohmann::json runsMap = nlohmann::json::object();
    std::string promptStr = req.value("prompt", std::string());

    for (const auto &c : conds) {
        nlohmann::json patch = {
            {"strand_cut", c.cut},
            {"strand_delta_off", c.deltaOff},
        };
        setControl(patch);

        nlohmann::json wReq = req;
        wReq["mode"] = c.plain ? "plain" : "fronted";
        if (!wReq.contains("temperature")) wReq["temperature"] = 0.0;
        if (!wReq.contains("max_tokens")) wReq["max_tokens"] = 48;
        nlohmann::json wOut = runWeave(wReq);

        int switches = 0;
        int prevLead = -1;
        if (wOut.contains("tokens") && wOut["tokens"].is_array()) {
            for (const auto &tv : wOut["tokens"]) {
                int ld = tv.value("lead", 0);
                if (prevLead >= 0 && ld != prevLead) switches++;
                prevLead = ld;
            }
        }

        nlohmann::json entry = {
            {"condition", c.name},
            {"description", c.desc},
            {"prompt", promptStr},
            {"text", wOut.value("text", std::string())},
            {"generated", wOut.value("text", std::string())},
            {"tokens", wOut.value("tokens", nlohmann::json::array())},
            {"lead_counts", wOut.value("lead_counts", nlohmann::json::array())},
            {"switches", switches},
            {"tok_per_s", wOut.value("tok_per_s", 0.0)},
        };
        results.push_back(entry);
        runsMap[c.name] = std::move(entry);
    }

    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl = saved;
        m_hearDirty = true;
    }
    res["conditions"] = std::move(results);
    res["runs"] = std::move(runsMap);
    return res;
}

} // namespace choir

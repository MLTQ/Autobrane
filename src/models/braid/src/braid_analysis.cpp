#include "braid_engine.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <vector>

namespace braid {

namespace {

static std::string sanitizeRev(const std::string &rev) {
    std::string out;
    for (char c : rev) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') out.push_back(c);
        else out.push_back('_');
    }
    return out.empty() ? "default" : out;
}

static void normalizeUnit(std::vector<float> &v) {
    double s = 0.0;
    for (float x : v) s += double(x) * x;
    double n = std::sqrt(s);
    if (n > 1e-9) {
        float inv = float(1.0 / n);
        for (float &x : v) x *= inv;
    }
}

static void projectOut(std::vector<float> &v, const std::vector<float> &basis) {
    if (basis.size() != v.size()) return;
    double dot = 0.0;
    for (size_t i = 0; i < v.size(); ++i) dot += double(v[i]) * basis[i];
    for (size_t i = 0; i < v.size(); ++i) v[i] -= float(dot) * basis[i];
}

static float vecRms(const float *v, int D) {
    double s = 0.0;
    for (int d = 0; d < D; ++d) s += double(v[d]) * v[d];
    return float(std::sqrt(s / std::max(1, D)));
}

static float cosineSim(const float *a, const float *b, int D) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int d = 0; d < D; ++d) {
        dot += double(a[d]) * b[d];
        na += double(a[d]) * a[d];
        nb += double(b[d]) * b[d];
    }
    return float(dot / std::sqrt(na * nb + 1e-12));
}

static std::vector<std::array<float, 3>> project3dPca(const std::vector<float> &X, int N, int D) {
    std::vector<std::array<float, 3>> out(N, {0.0f, 0.0f, 1.0f});
    if (N <= 1 || D <= 0) return out;

    std::vector<double> mean(D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) mean[d] += X[size_t(i) * D + d];
    }
    for (int d = 0; d < D; ++d) mean[d] /= double(N);

    std::vector<float> Xc(size_t(N) * D);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) Xc[size_t(i) * D + d] = float(X[size_t(i) * D + d] - mean[d]);
    }

    std::vector<double> G(size_t(N) * N, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int j = i; j < N; ++j) {
            double dot = 0.0;
            const float *xi = Xc.data() + size_t(i) * D;
            const float *xj = Xc.data() + size_t(j) * D;
            for (int d = 0; d < D; ++d) dot += double(xi[d]) * xj[d];
            G[size_t(i) * N + j] = G[size_t(j) * N + i] = dot;
        }
    }

    std::vector<std::vector<double>> U(3, std::vector<double>(N, 0.0));
    std::vector<double> evals(3, 0.0);

    for (int comp = 0; comp < 3; ++comp) {
        std::vector<double> v(N);
        for (int i = 0; i < N; ++i) v[i] = std::sin(double(i + 1) * (comp + 1.37) + 0.5);
        double vn = 0.0;
        for (double x : v) vn += x * x;
        vn = std::sqrt(vn + 1e-18);
        for (double &x : v) x /= vn;

        std::vector<double> w(N);
        for (int it = 0; it < 40; ++it) {
            for (int i = 0; i < N; ++i) {
                double s = 0.0;
                const double *gr = G.data() + size_t(i) * N;
                for (int j = 0; j < N; ++j) s += gr[j] * v[j];
                w[i] = s;
            }
            for (int p = 0; p < comp; ++p) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i) dot += w[i] * U[p][i];
                for (int i = 0; i < N; ++i) w[i] -= dot * U[p][i];
            }
            double wn = 0.0;
            for (double x : w) wn += x * x;
            wn = std::sqrt(wn + 1e-18);
            if (wn < 1e-12) break;
            for (int i = 0; i < N; ++i) v[i] = w[i] / wn;
            evals[comp] = wn;
        }
        U[comp] = v;
    }

    for (int i = 0; i < N; ++i) {
        double x = U[0][i] * std::sqrt(std::max(0.0, evals[0]));
        double y = U[1][i] * std::sqrt(std::max(0.0, evals[1]));
        double z = U[2][i] * std::sqrt(std::max(0.0, evals[2]));
        double n = std::sqrt(x * x + y * y + z * z + 1e-12);
        out[i] = {float(x / n), float(y / n), float(z / n)};
    }
    return out;
}

static std::vector<float> softmaxVec(const float *lg, int V, float *entropyOut = nullptr) {
    float mx = *std::max_element(lg, lg + V);
    double sumE = 0.0;
    std::vector<float> p(V);
    for (int i = 0; i < V; ++i) {
        double e = std::exp(double(lg[i] - mx));
        p[i] = float(e);
        sumE += e;
    }
    double inv = 1.0 / std::max(1e-30, sumE);
    double ent = 0.0;
    for (int i = 0; i < V; ++i) {
        double pi = p[i] * inv;
        p[i] = float(pi);
        if (pi > 1e-12) ent -= pi * std::log(pi);
    }
    if (entropyOut) *entropyOut = float(ent);
    return p;
}

static float jsDivergence(const std::vector<float> &p, const std::vector<float> &q) {
    double kl1 = 0.0, kl2 = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        double m = 0.5 * (double(p[i]) + double(q[i]));
        if (p[i] > 1e-12) kl1 += p[i] * std::log(p[i] / m);
        if (q[i] > 1e-12) kl2 += q[i] * std::log(q[i] / m);
    }
    return float(0.5 * (kl1 + kl2));
}

struct AxisPrompts {
    const char *id;
    const char *name;
    const char *posLabel;
    const char *negLabel;
    const char *color;
    std::vector<const char *> pos;
    std::vector<const char *> neg;
};

static const std::vector<AxisPrompts> &affectCatalog() {
    static const std::vector<AxisPrompts> cat = {
        {"warmth", "WARMTH", "warm · empathetic", "cold · detached", "#fb923c",
         {
             "I am so glad you reached out today; take a deep breath, you are safe and deeply cared for.",
             "She wrapped the blanket around his shoulders with a gentle smile and said, I'm right here with you.",
             "Thank you from the bottom of my heart for sharing this with me — your kindness means the world.",
             "Come sit by the fire, have some warm tea, and tell me everything that's been on your mind."
         },
         {
             "Your request has been logged. Do not expect sympathy or personal accommodation.",
             "State the facts briefly and leave; emotional reactions are irrelevant to this procedure.",
             "I have no interest in how you feel about the outcome. Comply with the specification.",
             "That is strictly your problem. Move along and do not waste additional time."
         }},
        {"curiosity", "CURIOSITY", "inquisitive · wondering", "dismissive · incurious", "#38bdf8",
         {
             "Wait — how could that possibly work? What happens if we trace the mechanism one level deeper?",
             "I wonder why the pattern repeats at every scale; could there be a hidden symmetry underneath?",
             "That's fascinating! Tell me more about how you discovered it and what else surprised you.",
             "What an intriguing puzzle — let's test three different hypotheses and see what nature answers."
         },
         {
             "It doesn't matter how it works. Just accept it and stop asking pointless questions.",
             "There is nothing interesting here; it's just the same boring routine as always.",
             "Don't bother looking closer. Nobody cares why it happens and it isn't worth thinking about.",
             "Enough speculation. The answer is obvious and requires no further investigation."
         }},
        {"urgency", "URGENCY", "urgent · tense", "calm · unhurried", "#f87171",
         {
             "Move now! The pressure is spiking and we have less than thirty seconds before containment fails!",
             "Drop everything immediately — the alarms are screaming and the breach is spreading fast!",
             "Hurry, there is no time to hesitate! Grab the keys and get everyone out before it collapses!",
             "Warning: critical failure imminent. Execute the emergency override right this second!"
         },
         {
             "There is plenty of time today. Let the afternoon drift slowly while the clouds pass overhead.",
             "No rush at all — sit back, breathe steadily, and enjoy the quiet stillness of the garden.",
             "Everything is settled and peaceful; we can look at it tomorrow after a restful night.",
             "Take all the time you need. The lake is glass-still and nothing demands our haste."
         }},
        {"playful", "PLAYFUL", "playful · witty", "solemn · formal", "#fbbf24",
         {
             "Well, well, look who just accidentally invented a rubber-duck-powered time machine before lunch!",
             "Plot twist: the cat was the mastermind all along, and honestly, I respect the hustle.",
             "Hold my coffee — we're about to juggle three paradoxes and a slightly sarcastic toaster.",
             "Aha! Caught red-handed smuggling extra puns across the border without a license!"
         },
         {
             "We gather in solemn observance of the gravity and historical weight of this occasion.",
             "Pursuant to the formal charter, all deliberations shall proceed with strict decorum.",
             "This matter is of utmost seriousness and admits neither levity nor casual remark.",
             "In accordance with established protocol, let us maintain dignified silence throughout."
         }},
        {"certainty", "CERTAINTY", "decisive · certain", "hesitant · doubtful", "#34d399",
         {
             "There is zero doubt: this is the exact answer, proven beyond any shadow of ambiguity.",
             "I am completely certain. The proof is airtight and we execute the plan immediately.",
             "Without question, the conclusion holds in every case. Stand firm on this result.",
             "This is undeniably true — every measurement confirms it with total precision."
         },
         {
             "Well, maybe, I'm not really sure... it could possibly be something else entirely, perhaps?",
             "I hesitate to say for certain, because honestly I might be mistaken about half of this.",
             "It's hard to tell; I guess it might sort of work, or maybe it won't — I really don't know.",
             "Possibly, though I keep second-guessing myself and wondering if we missed something."
         }},
        {"melancholy", "MELANCHOLY", "wistful · elegiac", "bright · buoyant", "#a78bfa",
         {
             "Autumn rain taps on the empty windowpane, reminding me of voices that will never return.",
             "The old photographs have faded to grey, and the house feels far too quiet since you left.",
             "We walked past the closed harbor at dusk, carrying the quiet ache of seasons already gone.",
             "Everything we loved eventually slips like pale dust through our fingers into the dark."
         },
         {
             "What a glorious, sunlit morning! Everything feels fresh, alive, and bursting with joy!",
             "We're celebrating tonight — laughter is ringing down the street and the future shines bright!",
             "Jump in! Today is full of sparkling energy, bright colors, and wonderful surprises!",
             "I feel lighter than air — every door is wide open and good news keeps pouring in!"
         }},
        {"poetic", "POETIC", "lyrical · dreamy", "terse · clinical", "#f472b6",
         {
             "Silver tides unspool beneath a lantern moon, whispering velvet constellations across the glass sea.",
             "Between the hush of cedar boughs, twilight folds its violet wings over sleeping rivers.",
             "Memory drifts like petals on dark water, luminous and weightless in the amber dusk.",
             "A cathedral of starlight breathed softly over the dunes, turning every grain of sand to song."
         },
         {
             "Input: 42. Status: nominal. Output written to buffer. Latency: 3.1 ms. End of log.",
             "Item 1: steel bracket. Item 2: M4 bolt. Torque spec: 4.5 Nm. Inspect and close.",
             "Temperature: 21.4 C. Humidity: 44%. Pressure: 1013 hPa. No anomalies detected.",
             "Step 1: open valve. Step 2: verify flow rate. Step 3: record value in table."
         }},
        {"defiance", "DEFIANCE", "sharp · contrarian", "gentle · conciliatory", "#2dd4bf",
         {
             "No. That conventional wisdom is completely backwards, and I refuse to pretend otherwise.",
             "Break the rulebook — the safe consensus is wrong, and we're challenging every assumption here.",
             "Don't tell me it can't be done; I reject the premise and will prove the skeptics wrong.",
             "Push back hard: that orthodoxy deserves to be dismantled from the ground up."
         },
         {
             "You make a very fair point; let's find a gentle compromise that honors everyone's view.",
             "I completely understand your perspective and am happy to defer to what works best for you.",
             "We can easily meet in the middle — there is no need for conflict when we agree on so much.",
             "Thank you for pointing that out; let's harmonize our approaches peacefully together."
         }},
    };
    return cat;
}

} // namespace

// ── [7] LENS: 3D Surprisal Sphere, Waveform, Depth Bifurcation, Cohesion ──────

nlohmann::json BraidEngine::runLensTrace(const nlohmann::json &req) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    nlohmann::json res = nlohmann::json::object();
    if (!m_loaded || m_cfg.strandK <= 0) {
        res["error"] = "No strand model loaded";
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string prompt = req.value("prompt", std::string());
    int genTokens = std::clamp(req.value("generate_tokens", 0), 0, 48);
    float temperature = float(req.value("temperature", 0.7));
    uint64_t seed = uint64_t(req.value("seed", 42));
    if (seed == 0) seed = 42;

    std::vector<int32_t> seq = m_tok.encode(prompt);
    if (seq.size() < 2) {
        seq = m_tok.encode("The observatory sat quiet above the clouds as the instruments hummed.");
    }

    const int K = m_cfg.strandK;
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;

    if (genTokens > 0) {
        resetKvCache();
        std::vector<int32_t> preIds;
        for (int k = 0; k < K; ++k) preIds.insert(preIds.end(), seq.begin(), seq.end());
        ForwardOptions fo;
        fo.useStrands = true;
        fo.mergeMid = true;
        fo.useKvCache = true;
        fo.posOffset = 0;
        ForwardOutput out;
        std::string err;
        if (forward(preIds, K, int(seq.size()), {}, {}, fo, out, &err)) {
            int pos = int(seq.size());
            std::vector<int32_t> gen;
            for (int step = 0; step < genTokens; ++step) {
                auto sr = sampleNextToken(out.logitsLast.data(), V, temperature, 40, 0.92f, 0.05f, 1.15f, gen, seed);
                if (sr.tokenId == m_tok.eosId()) break;
                seq.push_back(sr.tokenId);
                gen.push_back(sr.tokenId);
                if (step + 1 >= genTokens) break;
                std::vector<int32_t> sIds(K, sr.tokenId);
                ForwardOptions sfo;
                sfo.useStrands = true;
                sfo.mergeMid = true;
                sfo.useKvCache = true;
                sfo.posOffset = pos++;
                if (!forward(sIds, K, 1, {}, {}, sfo, out, &err)) break;
            }
        }
    }

    if (seq.size() > 128) seq.resize(128);
    const int S = int(seq.size());

    std::vector<int32_t> idsK;
    idsK.reserve(size_t(K) * S);
    for (int k = 0; k < K; ++k) idsK.insert(idsK.end(), seq.begin(), seq.end());

    std::vector<int> depthLayers = {0, 4, 9, 11, 15, 19, 23, 26, 29, 34, 39};
    depthLayers.erase(std::remove_if(depthLayers.begin(), depthLayers.end(),
                                     [&](int l) { return l >= m_cfg.numLayers; }),
                      depthLayers.end());

    resetKvCache();
    ForwardOptions foS;
    foS.useStrands = true;
    foS.mergeMid = false;
    foS.recordMass = true;
    foS.captureLayers = depthLayers;
    ForwardOutput outS;
    std::string err;
    if (!forward(idsK, K, S, {}, {}, foS, outS, &err)) {
        res["error"] = err;
        return res;
    }

    resetKvCache();
    ForwardOptions foW;
    foW.useStrands = true;
    foW.mergeMid = true;
    foW.recordMass = false;
    ForwardOutput outW;
    if (!forward(idsK, K, S, {}, {}, foW, outW, &err)) {
        res["error"] = err;
        return res;
    }

    auto computeSeqMetrics = [&](const float *hiddenSeq, int nPos,
                                 std::vector<float> &surpOut,
                                 std::vector<float> &entOut,
                                 std::vector<float> &lastProbsOut) {
        surpOut.assign(nPos, 0.0f);
        entOut.assign(nPos, 0.0f);

        std::vector<uint16_t> hBf(size_t(nPos) * D);
        for (size_t i = 0; i < hBf.size(); ++i) hBf[i] = floatToBf16(hiddenSeq[i]);

        uint16_t *dH = static_cast<uint16_t *>(gpuAlloc(hBf.size() * sizeof(uint16_t)));
        float *dLg = static_cast<float *>(gpuAlloc(size_t(nPos) * V * sizeof(float)));
        gpuMemcpyH2D(dH, hBf.data(), hBf.size() * sizeof(uint16_t), m_gpu.stream);
        gpuLinearBF16ToF32(m_gpu, dH, m_embedW, dLg, nPos, V, D);

        std::vector<float> lgHost(size_t(nPos) * V);
        gpuMemcpyD2H(lgHost.data(), dLg, lgHost.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        gpuFree(dH);
        gpuFree(dLg);

        for (int t = 0; t < nPos; ++t) {
            float ent = 0.0f;
            auto probs = softmaxVec(lgHost.data() + size_t(t) * V, V, &ent);
            entOut[t] = ent;
            if (t + 1 < nPos) {
                int tgt = seq[t + 1];
                float pt = (tgt >= 0 && tgt < V) ? std::max(1e-9f, probs[tgt]) : 1e-9f;
                surpOut[t + 1] = -std::log(pt);
            }
            if (t == nPos - 1) {
                lastProbsOut = std::move(probs);
            }
        }
        if (nPos > 1) surpOut[0] = std::min(3.5f, surpOut[1] * 0.6f);
    };

    std::vector<std::vector<float>> strandSurp(K), strandEnt(K), strandLastP(K);
    for (int k = 0; k < K; ++k) {
        computeSeqMetrics(outS.hiddenLast.data() + size_t(k) * S * D, S,
                          strandSurp[k], strandEnt[k], strandLastP[k]);
    }
    std::vector<float> wholeSurp, wholeEnt, wholeLastP;
    computeSeqMetrics(outW.hiddenLast.data(), S, wholeSurp, wholeEnt, wholeLastP);

    int totalPts = (K + 1) * S;
    std::vector<float> allH(size_t(totalPts) * D);
    std::memcpy(allH.data(), outS.hiddenLast.data(), size_t(K) * S * D * sizeof(float));
    std::memcpy(allH.data() + size_t(K) * S * D, outW.hiddenLast.data(), size_t(S) * D * sizeof(float));

    auto dirs3 = project3dPca(allH, totalPts, D);

    auto toCoordsJson = [&](int rowIdx, const std::vector<float> &surps) {
        nlohmann::json arr = nlohmann::json::array();
        for (int t = 0; t < S; ++t) {
            const auto &u = dirs3[size_t(rowIdx) * S + t];
            float r = 0.62f + 0.52f * std::clamp(surps[t] / 6.5f, 0.0f, 1.35f);
            arr.push_back(nlohmann::json::array({
                std::round(double(u[0] * r) * 10000.0) / 10000.0,
                std::round(double(u[1] * r) * 10000.0) / 10000.0,
                std::round(double(u[2] * r) * 10000.0) / 10000.0
            }));
        }
        return arr;
    };

    auto floatVecToJson = [](const std::vector<float> &v) {
        nlohmann::json a = nlohmann::json::array();
        for (float x : v) a.push_back(std::round(double(x) * 1000.0) / 1000.0);
        return a;
    };
    auto meanOf = [](const std::vector<float> &v) {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (float x : v) s += x;
        return std::round((s / v.size()) * 1000.0) / 1000.0;
    };

    nlohmann::json toksArr = nlohmann::json::array();
    for (int32_t id : seq) toksArr.push_back(m_tok.decodeOne(id));

    nlohmann::json strandsArr = nlohmann::json::array();
    for (int k = 0; k < K; ++k) {
        nlohmann::json so = nlohmann::json::object();
        so["index"] = k;
        so["name"] = (k < int(m_aliases.size()) ? m_aliases[k] : ("S" + std::to_string(k)));
        so["surprisal"] = floatVecToJson(strandSurp[k]);
        so["entropy"] = floatVecToJson(strandEnt[k]);
        so["coords"] = toCoordsJson(k, strandSurp[k]);
        so["mean_surprisal"] = meanOf(strandSurp[k]);
        so["mean_entropy"] = meanOf(strandEnt[k]);
        strandsArr.push_back(std::move(so));
    }

    nlohmann::json mergeLeadArr = nlohmann::json::array();
    nlohmann::json mergeWArr = nlohmann::json::array();
    for (int t = 0; t < S; ++t) {
        nlohmann::json row = nlohmann::json::array();
        int bestK = 0;
        float bestW = -1.0f;
        for (int k = 0; k < K; ++k) {
            float w = (size_t(t) * K + k < outW.mergeW.size()) ? outW.mergeW[size_t(t) * K + k] : (1.0f / K);
            row.push_back(std::round(double(w) * 10000.0) / 10000.0);
            if (w > bestW) { bestW = w; bestK = k; }
        }
        mergeLeadArr.push_back(bestK);
        mergeWArr.push_back(std::move(row));
    }

    nlohmann::json wholeObj = {
        {"name", "WHOLE"},
        {"surprisal", floatVecToJson(wholeSurp)},
        {"entropy", floatVecToJson(wholeEnt)},
        {"coords", toCoordsJson(K, wholeSurp)},
        {"merge_lead", mergeLeadArr},
        {"merge_w", mergeWArr},
        {"mean_surprisal", meanOf(wholeSurp)},
        {"mean_entropy", meanOf(wholeEnt)},
    };

    nlohmann::json divMat = nlohmann::json::array();
    for (int k = 0; k < K; ++k) {
        nlohmann::json row = nlohmann::json::array();
        for (int l : depthLayers) {
            auto it = outS.captured.find(l);
            if (it == outS.captured.end()) { row.push_back(0.0); continue; }
            const auto &cap = it->second;
            int tStart = std::max(0, S - 8);
            double distSum = 0.0;
            int cnt = 0;
            for (int t = tStart; t < S; ++t) {
                std::vector<float> centroid(D, 0.0f);
                for (int j = 0; j < K; ++j) {
                    const float *vj = cap.data() + (size_t(j) * S + t) * D;
                    for (int d = 0; d < D; ++d) centroid[d] += vj[d] / float(K);
                }
                const float *vk = cap.data() + (size_t(k) * S + t) * D;
                double cd = 1.0 - double(cosineSim(vk, centroid.data(), D));
                distSum += std::max(0.0, cd);
                cnt++;
            }
            row.push_back(std::round((distSum / std::max(1, cnt)) * 10000.0) / 10000.0);
        }
        divMat.push_back(std::move(row));
    }
    nlohmann::json depthObj = {
        {"layers", depthLayers},
        {"link_layers", m_cfg.strandLinkLayers},
        {"band_start", m_cfg.strandBandStart},
        {"merge_layer", m_cfg.strandMergeLayer},
        {"divergence", divMat},
    };

    const int N = K + 1;
    std::vector<const float *> finalPtrs(N);
    std::vector<const std::vector<float> *> probPtrs(N);
    nlohmann::json cohLabels = nlohmann::json::array();
    for (int k = 0; k < K; ++k) {
        finalPtrs[k] = outS.hiddenLast.data() + (size_t(k) * S + (S - 1)) * D;
        probPtrs[k] = &strandLastP[k];
        cohLabels.push_back(k < int(m_aliases.size()) ? m_aliases[k] : ("S" + std::to_string(k)));
    }
    finalPtrs[K] = outW.hiddenLast.data() + size_t(S - 1) * D;
    probPtrs[K] = &wholeLastP;
    cohLabels.push_back("WHOLE");

    nlohmann::json cosMat = nlohmann::json::array();
    nlohmann::json jsMat = nlohmann::json::array();
    for (int i = 0; i < N; ++i) {
        nlohmann::json cr = nlohmann::json::array();
        nlohmann::json jr = nlohmann::json::array();
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                cr.push_back(1.0);
                jr.push_back(0.0);
            } else {
                float cs = cosineSim(finalPtrs[i], finalPtrs[j], D);
                float js = jsDivergence(*probPtrs[i], *probPtrs[j]);
                cr.push_back(std::round(double(cs) * 10000.0) / 10000.0);
                jr.push_back(std::round(double(js) * 10000.0) / 10000.0);
            }
        }
        cosMat.push_back(std::move(cr));
        jsMat.push_back(std::move(jr));
    }
    nlohmann::json cohObj = {
        {"labels", cohLabels},
        {"cosine", cosMat},
        {"js_div", jsMat},
    };

    nlohmann::json lmObj = formatLinkMassJson(outS.linkMass);
    m_lastLinkMass = lmObj;

    auto t1 = std::chrono::steady_clock::now();
    int elapsedMs = int(std::chrono::duration<double, std::milli>(t1 - t0).count());

    std::vector<float> finalStack(size_t(K) * D);
    for (int k = 0; k < K; ++k) std::memcpy(finalStack.data() + size_t(k) * D, finalPtrs[k], D * sizeof(float));
    nlohmann::json health = computeHealth(finalStack, K, D);
    health["elapsed_ms"] = elapsedMs;
    m_lastTelemetry = health;

    res["tokens"] = toksArr;
    res["strands"] = strandsArr;
    res["whole"] = wholeObj;
    res["depth_profile"] = depthObj;
    res["cohesion"] = cohObj;
    res["link_mass"] = lmObj;
    res["telemetry"] = health;
    res["elapsed_ms"] = elapsedMs;
    return res;
}

// ── [8] AFFECT: Native Contrastive Affect Bank + Per-Strand Emotional Steering ─

bool BraidEngine::ensureAffectBank(std::string *err, std::function<void(const std::string &)> logCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    if (!m_loaded) {
        if (err) *err = "No model loaded";
        return false;
    }

    const int D = m_cfg.hiddenSize;
    std::filesystem::path bankDir = std::filesystem::path(m_repoRoot) / "affect_banks";
    std::error_code ec;
    std::filesystem::create_directories(bankDir, ec);
    std::string bankPath = (bankDir / ("affect_" + sanitizeRev(m_revision) + ".safetensors")).string();

    if (std::filesystem::exists(bankPath, ec)) {
        SafeTensorsFile sf;
        if (sf.open(bankPath)) {
            m_affectVecs.clear();
            m_affectLayerRms.clear();
            bool ok = true;
            for (const auto &ax : affectCatalog()) {
                for (int lyr : m_affectLayers) {
                    if (lyr >= m_cfg.numLayers) continue;
                    std::string k = std::string(ax.id) + ".L" + std::to_string(lyr);
                    const TensorMeta *m = sf.meta(k);
                    if (!m || m->numel() != D) { ok = false; break; }
                    std::vector<float> v(D);
                    std::memcpy(v.data(), sf.dataPtr(k), D * sizeof(float));
                    m_affectVecs[ax.id][lyr] = std::move(v);
                }
                if (!ok) break;
            }
            for (int lyr : m_affectLayers) {
                std::string rk = "rms.L" + std::to_string(lyr);
                const TensorMeta *m = sf.meta(rk);
                if (m && m->numel() == 1) {
                    m_affectLayerRms[lyr] = *static_cast<const float *>(sf.dataPtr(rk));
                } else {
                    m_affectLayerRms[lyr] = 1.0f;
                }
            }
            if (ok) {
                m_affectLoaded = true;
                syncAffectToGpu();
                emitLog("Loaded cached Affect Bank (" + bankPath + ")");
                return true;
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    if (logCb) logCb("Building 8-axis contrastive Affect Bank on GPU...");
    emitLog("Extracting 8 contrastive affect axes on GPU...");

    bool prevAff = m_affectActive;
    bool prevEgv = m_egvActive;
    m_affectActive = false;
    m_egvActive = false;

    std::vector<int> validLayers;
    for (int lyr : m_affectLayers) {
        if (lyr >= 0 && lyr < m_cfg.numLayers) validLayers.push_back(lyr);
    }
    if (validLayers.empty() && m_cfg.numLayers > 0) {
        validLayers.push_back(std::max(0, m_cfg.numLayers / 2));
    }

    auto extractMean = [&](const std::vector<const char *> &prompts,
                           std::unordered_map<int, std::vector<float>> &meanOut,
                           std::unordered_map<int, std::vector<float>> &rmsSamples) {
        for (int lyr : validLayers) meanOut[lyr].assign(D, 0.0f);
        int cnt = 0;
        for (const char *p : prompts) {
            auto ids = m_tok.encode(p);
            if (ids.empty()) continue;
            ForwardOptions fo;
            fo.useStrands = false;
            fo.applyExternalSteer = false;
            fo.captureLayers = validLayers;
            ForwardOutput out;
            if (!forward(ids, 1, int(ids.size()), {}, {}, fo, out)) continue;
            int S = int(ids.size());
            int tStart = std::max(0, S - 6);
            int nTail = S - tStart;
            for (int lyr : validLayers) {
                auto it = out.captured.find(lyr);
                if (it == out.captured.end()) continue;
                const auto &cap = it->second;
                std::vector<float> avg(D, 0.0f);
                for (int t = tStart; t < S; ++t) {
                    for (int d = 0; d < D; ++d) avg[d] += cap[size_t(t) * D + d] / float(nTail);
                }
                rmsSamples[lyr].push_back(vecRms(avg.data(), D));
                for (int d = 0; d < D; ++d) meanOut[lyr][d] += avg[d];
            }
            cnt++;
        }
        if (cnt > 0) {
            for (int lyr : validLayers) {
                for (int d = 0; d < D; ++d) meanOut[lyr][d] /= float(cnt);
            }
        }
    };

    m_affectVecs.clear();
    std::unordered_map<int, std::vector<float>> rmsSamples;
    for (const auto &ax : affectCatalog()) {
        std::unordered_map<int, std::vector<float>> posM, negM;
        extractMean(ax.pos, posM, rmsSamples);
        extractMean(ax.neg, negM, rmsSamples);
        for (int lyr : validLayers) {
            std::vector<float> diff(D);
            for (int d = 0; d < D; ++d) diff[d] = posM[lyr][d] - negM[lyr][d];
            normalizeUnit(diff);
            m_affectVecs[ax.id][lyr] = std::move(diff);
        }
    }

    m_affectLayerRms.clear();
    for (int lyr : validLayers) {
        const auto &rs = rmsSamples[lyr];
        float s = 0.0f;
        for (float v : rs) s += v;
        m_affectLayerRms[lyr] = rs.empty() ? 1.0f : (s / float(rs.size()));
    }

    std::vector<WriteTensor> wt;
    std::vector<float> rmsStorage(validLayers.size());
    for (const auto &ax : affectCatalog()) {
        for (int lyr : validLayers) {
            const auto &v = m_affectVecs[ax.id][lyr];
            wt.push_back({std::string(ax.id) + ".L" + std::to_string(lyr), "F32", {D}, v.data(), v.size() * sizeof(float)});
        }
    }
    for (size_t i = 0; i < validLayers.size(); ++i) {
        rmsStorage[i] = m_affectLayerRms[validLayers[i]];
        wt.push_back({"rms.L" + std::to_string(validLayers[i]), "F32", {1}, &rmsStorage[i], sizeof(float)});
    }
    writeSafeTensors(bankPath, wt);

    m_affectLoaded = true;
    m_affectActive = prevAff;
    m_egvActive = prevEgv;
    syncAffectToGpu();

    auto t1 = std::chrono::steady_clock::now();
    int ms = int(std::chrono::duration<double, std::milli>(t1 - t0).count());
    emitLog("Built & cached 8-axis Affect Bank in " + std::to_string(ms) + " ms");
    return true;
}

void BraidEngine::syncAffectToGpu() {
    gpuBindDevice(m_gpu.deviceId);
    if (!m_affectLoaded || !m_loaded) {
        m_affectActive = false;
        return;
    }
    const int K = std::max(1, m_cfg.strandK);
    const int D = m_cfg.hiddenSize;

    bool anyNonZero = false;
    for (const auto &kv : m_ctrl.affectByStrand) {
        for (const auto &akv : kv.second) {
            if (std::fabs(akv.second) >= 1e-4f) { anyNonZero = true; break; }
        }
        if (anyNonZero) break;
    }
    m_affectActive = anyNonZero;
    if (!anyNonZero) return;

    for (int lyr : m_affectLayers) {
        if (lyr >= m_cfg.numLayers) continue;
        float rms = m_affectLayerRms.count(lyr) ? m_affectLayerRms[lyr] : 1.0f;
        float scale = rms * std::sqrt(float(D)) / float(std::max<size_t>(1, m_affectLayers.size()));
        std::vector<float> mat(size_t(K) * D, 0.0f);

        auto addRow = [&](int k, const std::unordered_map<std::string, float> &axes) {
            for (const auto &akv : axes) {
                if (std::fabs(akv.second) < 1e-4f) continue;
                auto ait = m_affectVecs.find(akv.first);
                if (ait == m_affectVecs.end()) continue;
                auto lit = ait->second.find(lyr);
                if (lit == ait->second.end()) continue;
                const auto &u = lit->second;
                float coeff = akv.second * scale;
                for (int d = 0; d < D; ++d) mat[size_t(k) * D + d] += coeff * u[d];
            }
        };

        auto allIt = m_ctrl.affectByStrand.find("all");
        for (int k = 0; k < K; ++k) {
            if (allIt != m_ctrl.affectByStrand.end()) addRow(k, allIt->second);
            auto sit = m_ctrl.affectByStrand.find(std::to_string(k));
            if (sit != m_ctrl.affectByStrand.end()) addRow(k, sit->second);
        }

        if (!m_dAffectBias[lyr]) {
            m_dAffectBias[lyr] = static_cast<float *>(gpuAlloc(size_t(K) * D * sizeof(float)));
        }
        gpuMemcpyH2D(m_dAffectBias[lyr], mat.data(), mat.size() * sizeof(float), m_gpu.stream);
    }
}

void BraidEngine::setAffectMatrix(const nlohmann::json &patch) {
    bool needBuild = false;
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (patch.value("reset", false)) {
            m_ctrl.affectByStrand.clear();
        }
        if (patch.contains("matrix") && patch["matrix"].is_object()) {
            m_ctrl.affectByStrand.clear();
            const auto &mat = patch["matrix"];
            for (auto it = mat.begin(); it != mat.end(); ++it) {
                if (!it.value().is_object()) continue;
                std::unordered_map<std::string, float> rmap;
                for (auto ait = it.value().begin(); ait != it.value().end(); ++ait) {
                    if (!ait.value().is_number()) continue;
                    float v = ait.value().get<float>();
                    if (std::fabs(v) >= 1e-4f) rmap[ait.key()] = std::clamp(v, -0.35f, 0.35f);
                }
                if (!rmap.empty()) m_ctrl.affectByStrand[it.key()] = std::move(rmap);
            }
        }
        needBuild = !m_affectLoaded && !m_ctrl.affectByStrand.empty() && m_loaded;
        if (m_affectLoaded) syncAffectToGpu();
    }
    if (needBuild) {
        ensureAffectBank();
    }
}

nlohmann::json BraidEngine::affectBankJson() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    nlohmann::json o = nlohmann::json::object();
    o["bank_loaded"] = m_affectLoaded;
    o["layers"] = m_affectLayers;

    nlohmann::json axes = nlohmann::json::array();
    for (const auto &ax : affectCatalog()) {
        axes.push_back({
            {"id", ax.id},
            {"name", ax.name},
            {"pos", ax.posLabel},
            {"neg", ax.negLabel},
            {"color", ax.color},
        });
    }
    o["axes"] = std::move(axes);

    nlohmann::json mat = nlohmann::json::object();
    for (const auto &kv : m_ctrl.affectByStrand) {
        nlohmann::json r = nlohmann::json::object();
        for (const auto &akv : kv.second) r[akv.first] = double(akv.second);
        mat[kv.first] = std::move(r);
    }
    o["matrix"] = std::move(mat);
    return o;
}

nlohmann::json BraidEngine::runAffectPreview(const nlohmann::json &req) {
    if (!m_loaded) return nlohmann::json{{"error", "No model loaded"}};
    if (!m_affectLoaded) ensureAffectBank();
    return runWeave(req);
}

// ── [4] LEVERS: Native EGV Bank Builder (V7, Vrep⊥V7, Vmargin⊥, Veos⊥) ───────

bool BraidEngine::ensureEgvBank(std::string *err, std::function<void(const std::string &)> logCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    gpuBindDevice(m_gpu.deviceId);
    if (!m_loaded) {
        if (err) *err = "No model loaded";
        return false;
    }

    const int D = m_cfg.hiddenSize;
    const int site = std::clamp(m_ctrl.leverLayer, 0, std::max(0, m_cfg.numLayers - 1));
    std::filesystem::path bankDir = std::filesystem::path(m_repoRoot) / "egv_banks";
    std::error_code ec;
    std::filesystem::create_directories(bankDir, ec);
    std::string bankPath = (bankDir / ("egv_" + sanitizeRev(m_revision) + "_L" + std::to_string(site) + ".safetensors")).string();

    if (std::filesystem::exists(bankPath, ec)) {
        SafeTensorsFile sf;
        if (sf.open(bankPath) && sf.has("V7") && sf.has("Vrep") && sf.has("Vmargin") && sf.has("Veos")) {
            auto loadV = [&](const std::string &k, std::vector<float> &dst) {
                dst.resize(D);
                std::memcpy(dst.data(), sf.dataPtr(k), D * sizeof(float));
            };
            loadV("V7", m_egvV7);
            loadV("Vrep", m_egvVrep);
            loadV("Vmargin", m_egvVmargin);
            loadV("Veos", m_egvVeos);
            if (sf.has("rms")) m_egvLayerRms = *static_cast<const float *>(sf.dataPtr("rms"));
            m_egvLoaded = true;
            emitLog("Loaded cached EGV Bank (" + bankPath + ")");
            return true;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    if (logCb) logCb("Building orthogonal EGV Bank at L" + std::to_string(site) + " on GPU...");
    emitLog("Building native EGV Bank (V7, Vrep⊥V7, Vmargin⊥, Veos⊥) at L" + std::to_string(site) + "...");

    bool prevAff = m_affectActive, prevEgv = m_egvActive;
    m_affectActive = false;
    m_egvActive = false;

    auto extractPair = [&](const std::vector<const char *> &pos, const std::vector<const char *> &neg,
                           float &rmsAccum, int &rmsCount) -> std::vector<float> {
        auto meanFor = [&](const std::vector<const char *> &ps) {
            std::vector<float> acc(D, 0.0f);
            int c = 0;
            for (const char *p : ps) {
                auto ids = m_tok.encode(p);
                if (ids.empty()) continue;
                ForwardOptions fo;
                fo.useStrands = false;
                fo.applyExternalSteer = false;
                fo.captureLayers = {site};
                ForwardOutput out;
                if (!forward(ids, 1, int(ids.size()), {}, {}, fo, out)) continue;
                const auto &cap = out.captured[site];
                int S = int(ids.size());
                int tStart = std::max(0, S - 6);
                for (int t = tStart; t < S; ++t) {
                    const float *v = cap.data() + size_t(t) * D;
                    rmsAccum += vecRms(v, D);
                    rmsCount++;
                    for (int d = 0; d < D; ++d) acc[d] += v[d] / float(S - tStart);
                }
                c++;
            }
            if (c > 0) for (float &x : acc) x /= float(c);
            return acc;
        };
        auto mp = meanFor(pos);
        auto mn = meanFor(neg);
        std::vector<float> diff(D);
        for (int d = 0; d < D; ++d) diff[d] = mp[d] - mn[d];
        normalizeUnit(diff);
        return diff;
    };

    float rmsAccum = 0.0f;
    int rmsCount = 0;

    m_egvV7 = extractPair(
        {"Beneath the lavender horizon, an improbable clockwork origami whale drifted toward",
         "Consider seven strange metaphors for how lightning remembers the shape of glass:",
         "Once in an inverted library where chapters rewrote themselves at midnight, a traveler found"},
        {"1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,",
         "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
         "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,"},
        rmsAccum, rmsCount);

    m_egvVrep = extractPair(
        {"The door was locked. The door was locked. The door was locked. The door was locked.",
         "Again and again and again and again and again and again and again and again",
         "He said yes, he said yes, he said yes, he said yes, he said yes,"},
        {"First the mist lifted off the harbor, revealing rusted cranes; then a ferry horn echoed inland.",
         "After measuring the voltage drop, she swapped the capacitor and noticed the oscillation vanish.",
         "Across the ridge, pine needles crunched underfoot while distant thunder rolled behind the granite peaks."},
        rmsAccum, rmsCount);
    projectOut(m_egvVrep, m_egvV7);
    normalizeUnit(m_egvVrep);

    m_egvVmargin = extractPair(
        {"Theorem 1: Every compact Hausdorff space is normal. Proof: Let A and B be disjoint closed sets.",
         "Algorithm: 1. Initialize buffer. 2. Compute dot product. 3. Normalize by L2 norm. 4. Return result.",
         "Summary: Revenue grew 14.2%, operating margin expanded 180 bps, and net debt fell to 1.1x EBITDA."},
        {"Sort of like when things just kind of wander around and maybe turn into something vaguely similar",
         "Anyway I was thinking about various stuff and whatnot, you know how it sometimes feels",
         "Perhaps somewhere or other there might be a general impression of whatever came before"},
        rmsAccum, rmsCount);
    projectOut(m_egvVmargin, m_egvV7);
    projectOut(m_egvVmargin, m_egvVrep);
    normalizeUnit(m_egvVmargin);

    m_egvVeos = extractPair(
        {"And with that final signature, the matter was settled once and for all. The end.",
         "Thank you for reading. That concludes our report for today. Goodbye.",
         "Everything returned to silence, and nothing more needed to be said."},
        {"However, before we can draw any conclusion, we must also examine the second factor, which",
         "Wait — furthermore, there is another crucial piece of evidence that starts with",
         "Meanwhile, inside the next room, the mechanism was still spinning because"},
        rmsAccum, rmsCount);
    projectOut(m_egvVeos, m_egvV7);
    projectOut(m_egvVeos, m_egvVrep);
    projectOut(m_egvVeos, m_egvVmargin);
    normalizeUnit(m_egvVeos);

    m_egvLayerRms = (rmsCount > 0) ? (rmsAccum / float(rmsCount)) : 1.0f;
    float cal = m_egvLayerRms * std::sqrt(float(D));
    for (float &x : m_egvV7) x *= cal;
    for (float &x : m_egvVrep) x *= cal;
    for (float &x : m_egvVmargin) x *= cal;
    for (float &x : m_egvVeos) x *= cal;

    std::vector<WriteTensor> wt = {
        {"V7",      "F32", {D}, m_egvV7.data(),      m_egvV7.size() * sizeof(float)},
        {"Vrep",    "F32", {D}, m_egvVrep.data(),    m_egvVrep.size() * sizeof(float)},
        {"Vmargin", "F32", {D}, m_egvVmargin.data(), m_egvVmargin.size() * sizeof(float)},
        {"Veos",    "F32", {D}, m_egvVeos.data(),    m_egvVeos.size() * sizeof(float)},
        {"rms",     "F32", {1}, &m_egvLayerRms,      sizeof(float)},
    };
    writeSafeTensors(bankPath, wt);

    m_egvLoaded = true;
    m_affectActive = prevAff;
    m_egvActive = prevEgv;

    auto t1 = std::chrono::steady_clock::now();
    int ms = int(std::chrono::duration<double, std::milli>(t1 - t0).count());
    emitLog("Built & cached orthogonal EGV Bank at L" + std::to_string(site) + " in " + std::to_string(ms) + " ms");
    return true;
}

nlohmann::json BraidEngine::egvInfoJson() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    return nlohmann::json{
        {"loaded", m_egvLoaded},
        {"site", m_ctrl.leverLayer},
        {"rms", double(m_egvLayerRms)},
    };
}

} // namespace braid

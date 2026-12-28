#include "brane_atlas.h"

#include <QByteArray>
#include <QDateTime>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLatScale = 0.46f * kPi;

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float catmullRom(float p0, float p1, float p2, float p3, float t) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return 0.5f * ((2.f * p1) + (-p0 + p2) * t +
                   (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t2 +
                   (-p0 + 3.f * p1 - 3.f * p2 + p3) * t3);
}

void computeExact15NNFidelity(BraneAtlas &atlas) {
    const int C = atlas.conceptCount();
    if (C <= 1 || static_cast<int>(atlas.uXeno.size()) < C * atlas.kDim) return;
    const int kNN = std::min(15, C - 1);
    std::vector<std::pair<float, int>> hd(static_cast<std::size_t>(C - 1));
    std::vector<std::pair<float, int>> ld(static_cast<std::size_t>(C - 1));
    std::vector<int> hdTop(static_cast<std::size_t>(kNN));
    double sumFid = 0.0;
    for (int i = 0; i < C; ++i) {
        const float *ui = atlas.uXeno.data() + static_cast<std::size_t>(i) * atlas.kDim;
        const auto &pi = atlas.concepts[static_cast<std::size_t>(i)].u3;
        int w = 0;
        for (int j = 0; j < C; ++j) {
            if (j == i) continue;
            const float *uj = atlas.uXeno.data() + static_cast<std::size_t>(j) * atlas.kDim;
            float dH = 0.f;
            for (int k = 0; k < atlas.kDim; ++k) dH += ui[k] * uj[k];
            const auto &pj = atlas.concepts[static_cast<std::size_t>(j)].u3;
            const float dL = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            hd[static_cast<std::size_t>(w)] = {dH, j};
            ld[static_cast<std::size_t>(w)] = {dL, j};
            ++w;
        }
        auto cmp = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
            return a.first > b.first;
        };
        std::nth_element(hd.begin(), hd.begin() + kNN, hd.end(), cmp);
        std::nth_element(ld.begin(), ld.begin() + kNN, ld.end(), cmp);
        for (int r = 0; r < kNN; ++r) {
            hdTop[static_cast<std::size_t>(r)] = hd[static_cast<std::size_t>(r)].second;
        }
        int ov = 0;
        for (int r = 0; r < kNN; ++r) {
            const int idL = ld[static_cast<std::size_t>(r)].second;
            for (int m = 0; m < kNN; ++m) {
                if (hdTop[static_cast<std::size_t>(m)] == idL) {
                    ++ov;
                    break;
                }
            }
        }
        const float f = float(ov) / float(kNN);
        atlas.concepts[static_cast<std::size_t>(i)].layoutFidelity = f;
        sumFid += double(f);
    }
    atlas.meanLayoutFidelity = float(sumFid / double(C));
    atlas.hasLayoutFidelity = true;
}

}  // namespace

BraneAtlas::BraneAtlas() {
    initUnitGrids();
    kernDen.assign(kCoarseGrid, 0.f);
    coarseCan.assign(kCoarseGrid, 0.f);
    coarseFid.assign(kCoarseGrid, 0.f);
    curZCan.assign(kNGrid, 0.f);
    curZFid.assign(kNGrid, 0.f);
}

void BraneAtlas::initUnitGrids() {
    vGridCoarse.resize(static_cast<std::size_t>(kCoarseGrid * 3));
    for (int j = 0; j < kCoarseLat; ++j) {
        const float lat = (-0.46f + (0.92f * float(j)) / float(kCoarseLat - 1)) * kPi;
        const float cl = std::cos(lat), sl = std::sin(lat);
        for (int i = 0; i < kCoarseLon; ++i) {
            const float lon = (-1.f + (2.f * float(i)) / float(kCoarseLon - 1)) * kPi;
            const int g = (j * kCoarseLon + i) * 3;
            vGridCoarse[g] = cl * std::cos(lon);
            vGridCoarse[g + 1] = cl * std::sin(lon);
            vGridCoarse[g + 2] = sl;
        }
    }
}

void BraneAtlas::upsampleBicubic(const std::vector<float> &src, int sLon, int sLat,
                                 std::vector<float> &dst, int dLon, int dLat, bool allowNegative) {
    std::vector<float> tmp(static_cast<std::size_t>(dLon * sLat), 0.f);
    const float sx = float(sLon - 1) / float(dLon - 1);
    const float sy = float(sLat - 1) / float(dLat - 1);
    for (int j = 0; j < sLat; ++j) {
        const int row = j * sLon;
        const int outRow = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            const float fx = i * sx;
            const int x1 = std::min(sLon - 2, int(fx));
            const float t = fx - float(x1);
            const int x0 = std::max(0, x1 - 1);
            const int x2 = std::min(sLon - 1, x1 + 1);
            const int x3 = std::min(sLon - 1, x1 + 2);
            tmp[static_cast<std::size_t>(outRow + i)] =
                catmullRom(src[row + x0], src[row + x1], src[row + x2], src[row + x3], t);
        }
    }
    dst.resize(static_cast<std::size_t>(dLon * dLat));
    for (int j = 0; j < dLat; ++j) {
        const float fy = j * sy;
        const int y1 = std::min(sLat - 2, int(fy));
        const float t = fy - float(y1);
        const int y0 = std::max(0, y1 - 1);
        const int y2 = std::min(sLat - 1, y1 + 1);
        const int y3 = std::min(sLat - 1, y1 + 2);
        const int r0 = y0 * dLon, r1 = y1 * dLon, r2 = y2 * dLon, r3 = y3 * dLon;
        const int ro = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            const float v = catmullRom(tmp[r0 + i], tmp[r1 + i], tmp[r2 + i], tmp[r3 + i], t);
            dst[static_cast<std::size_t>(ro + i)] = allowNegative ? v : std::max(0.f, v);
        }
    }
}

void BraneAtlas::ensureKernel(float deg) {
    const int C = conceptCount();
    if (C == 0) return;
    if (std::abs(kernSig - deg) < 1e-4f && static_cast<int>(kernOff.size()) == C + 1) return;
    kernSig = deg;

    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    const float thetaCut = std::min(0.68f, rad * 2.65f);
    const float dCut = std::cos(thetaCut);
    const int rLat =
        std::min(kCoarseLat >> 1, int(std::ceil(thetaCut / (0.92f * kPi / float(kCoarseLat - 1)))) + 1);

    kernDen.assign(kCoarseGrid, 0.f);
    kernOff.resize(static_cast<std::size_t>(C + 1));
    kernCell.clear();
    kernW.clear();
    kernCell.reserve(static_cast<std::size_t>(C) * 28);
    kernW.reserve(static_cast<std::size_t>(C) * 28);

    const float dLonStep = (2.f * kPi) / float(kCoarseLon - 1);
    for (int p = 0; p < C; ++p) {
        kernOff[static_cast<std::size_t>(p)] = static_cast<int>(kernCell.size());
        const auto &c = concepts[static_cast<std::size_t>(p)];
        const float ux = c.u3[0], uy = c.u3[1], uz = c.u3[2];
        const int j0 = std::clamp(int(std::round((c.lat + 1.f) * 0.5f * float(kCoarseLat - 1))), 0, kCoarseLat - 1);
        const int i0 = std::clamp(int(std::round((c.lon + 1.f) * 0.5f * float(kCoarseLon - 1))), 0, kCoarseLon - 1);
        const float cosL = std::max(0.18f, std::cos(c.lat * kLatScale));
        const int rLon = int(std::ceil(thetaCut / (dLonStep * cosL))) + 1;
        const bool fullWrap = (rLon * 2 + 1 >= kCoarseLon);
        const int jMin = std::max(0, j0 - rLat);
        const int jMax = std::min(kCoarseLat - 1, j0 + rLat);

        for (int j = jMin; j <= jMax; ++j) {
            const int row = j * kCoarseLon;
            if (fullWrap) {
                for (int i = 0; i < kCoarseLon; ++i) {
                    const int g = row + i;
                    const float d = ux * vGridCoarse[g * 3] + uy * vGridCoarse[g * 3 + 1] + uz * vGridCoarse[g * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            kernCell.push_back(g);
                            kernW.push_back(w);
                            kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            } else {
                for (int di = -rLon; di <= rLon; ++di) {
                    const int i = (i0 + di + kCoarseLon) % kCoarseLon;
                    const int g = row + i;
                    const float d = ux * vGridCoarse[g * 3] + uy * vGridCoarse[g * 3 + 1] + uz * vGridCoarse[g * 3 + 2];
                    if (d >= dCut) {
                        const float w = std::exp(kappa * (d - 1.f));
                        if (w > 0.012f) {
                            kernCell.push_back(g);
                            kernW.push_back(w);
                            kernDen[static_cast<std::size_t>(g)] += w;
                        }
                    }
                }
            }
        }
    }
    kernOff[static_cast<std::size_t>(C)] = static_cast<int>(kernCell.size());
    canopyDirty = true;
    fidelityDirty = true;
}

void BraneAtlas::evalCoarseField(const std::vector<float> &weights,
                                 std::vector<float> &outCoarse) const {
    const int C = conceptCount();
    outCoarse.assign(kCoarseGrid, 0.f);
    if (C == 0 || static_cast<int>(kernOff.size()) != C + 1) return;

    const int *off = kernOff.data();
    const int *cells = kernCell.data();
    const float *ws = kernW.data();
    for (int p = 0; p < C; ++p) {
        const float v = weights[static_cast<std::size_t>(p)];
        if (v <= 1e-5f) continue;
        const int a = off[p], b = off[p + 1];
        for (int idx = a; idx < b; ++idx) {
            outCoarse[static_cast<std::size_t>(cells[idx])] += ws[idx] * v;
        }
    }
    for (int g = 0; g < kCoarseGrid; ++g) {
        const float den = kernDen[static_cast<std::size_t>(g)];
        if (den > 1e-5f) {
            outCoarse[static_cast<std::size_t>(g)] /= (den + 0.20f);
        }
    }
}

void BraneAtlas::rebuildCanopyField(float sharpnessDeg) {
    if (concepts.empty()) return;
    ensureKernel(sharpnessDeg);
    std::vector<float> canW(concepts.size());
    for (std::size_t i = 0; i < concepts.size(); ++i) canW[i] = concepts[i].canopyH;
    evalCoarseField(canW, coarseCan);
    float mx = 1e-6f;
    for (float v : coarseCan) mx = std::max(mx, v);
    const float inv = 1.f / (mx + 1e-8f);
    for (float &v : coarseCan) v *= inv;
    upsampleBicubic(coarseCan, kCoarseLon, kCoarseLat, curZCan, kNLon, kNLat, false);
    canopyDirty = false;
}

void BraneAtlas::rebuildFidelityField(float sharpnessDeg) {
    if (concepts.empty() || !hasLayoutFidelity) {
        coarseFid.assign(kCoarseGrid, 0.f);
        curZFid.assign(kNGrid, 0.f);
        fidelityDirty = false;
        return;
    }
    ensureKernel(sharpnessDeg);
    const int C = conceptCount();
    coarseFid.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(kernOff.size()) == C + 1) {
        const int *off = kernOff.data();
        const int *cells = kernCell.data();
        const float *kw = kernW.data();
        for (int p = 0; p < C; ++p) {
            const float fv = clampf(concepts[static_cast<std::size_t>(p)].layoutFidelity, 0.f, 1.f);
            const int a = off[p], b = off[p + 1];
            for (int idx = a; idx < b; ++idx) {
                coarseFid[static_cast<std::size_t>(cells[idx])] += kw[idx] * fv;
            }
        }
        const float fallback = std::max(0.f, meanLayoutFidelity);
        for (int g = 0; g < kCoarseGrid; ++g) {
            const float den = kernDen[static_cast<std::size_t>(g)];
            coarseFid[static_cast<std::size_t>(g)] =
                (den > 1e-4f) ? clampf(coarseFid[static_cast<std::size_t>(g)] / den, 0.f, 1.f) : fallback;
        }
    }
    upsampleBicubic(coarseFid, kCoarseLon, kCoarseLat, curZFid, kNLon, kNLat, false);
    for (float &v : curZFid) v = clampf(v, 0.f, 1.f);
    fidelityDirty = false;
}

void BraneAtlas::rebuildMatingField(float sharpnessDeg) {
    if (concepts.empty() || !hasMatingHonesty) {
        coarseMating.assign(kCoarseGrid, 0.f);
        curZMating.assign(kNGrid, 0.f);
        matingDirty = false;
        return;
    }
    ensureKernel(sharpnessDeg);
    const int C = conceptCount();
    coarseMating.assign(kCoarseGrid, 0.f);
    if (static_cast<int>(kernOff.size()) == C + 1) {
        const int *off = kernOff.data();
        const int *cells = kernCell.data();
        const float *kw = kernW.data();
        for (int p = 0; p < C; ++p) {
            const float mv = clampf(concepts[static_cast<std::size_t>(p)].matingHonesty, 0.f, 1.f);
            const int a = off[p], b = off[p + 1];
            for (int idx = a; idx < b; ++idx) {
                coarseMating[static_cast<std::size_t>(cells[idx])] += kw[idx] * mv;
            }
        }
        const float fallback = clampf(meanMatingHonesty >= 0.f ? meanMatingHonesty : 0.5f, 0.f, 1.f);
        for (int g = 0; g < kCoarseGrid; ++g) {
            const float den = kernDen[static_cast<std::size_t>(g)];
            coarseMating[static_cast<std::size_t>(g)] =
                (den > 1e-4f) ? clampf(coarseMating[static_cast<std::size_t>(g)] / den, 0.f, 1.f) : fallback;
        }
    }
    upsampleBicubic(coarseMating, kCoarseLon, kCoarseLat, curZMating, kNLon, kNLat, false);
    for (float &v : curZMating) v = clampf(v, 0.f, 1.f);
    matingDirty = false;
}

void BraneAtlas::evalZToCoarse(const float *z, int zDim, float sharpnessDeg,
                               std::vector<float> &outCoarse,
                               std::vector<float> *simsOut, std::vector<float> *resOut,
                               std::vector<int> *top10Out, QString *topConceptOut,
                               float *peakOut) {
    outCoarse.assign(kCoarseGrid, 0.f);
    const int C = conceptCount();
    if (C == 0 || zDim <= 0 || !z || static_cast<int>(uXeno.size()) < C * kDim) return;

    ensureKernel(sharpnessDeg);
    const int K = std::min(zDim, kDim);
    std::vector<float> sims(static_cast<std::size_t>(C), 0.f);
    float meanR = 0.f;
    float bestScore = -1e9f;
    int bestId = -1;
    for (int i = 0; i < C; ++i) {
        const float *u = uXeno.data() + static_cast<std::size_t>(i) * kDim;
        float dot = 0.f;
        for (int k = 0; k < K; ++k) dot += u[k] * z[k];
        sims[static_cast<std::size_t>(i)] = dot;
        meanR += dot;
        if (dot > bestScore) {
            bestScore = dot;
            bestId = i;
        }
    }
    meanR /= float(C);

    if (topConceptOut && bestId >= 0) *topConceptOut = concepts[static_cast<std::size_t>(bestId)].name;
    if (peakOut) *peakOut = std::max(0.f, bestScore);

    std::vector<float> res(static_cast<std::size_t>(C), 0.f);
    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, sims[static_cast<std::size_t>(i)] - meanR);
        res[static_cast<std::size_t>(i)] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    const float invE = 1.f / maxEx;
    for (int i = 0; i < C; ++i) {
        const float v = res[static_cast<std::size_t>(i)];
        if (v > 1e-5f) {
            const float u = v * invE;
            res[static_cast<std::size_t>(i)] = u * std::sqrt(u);
        }
    }

    evalCoarseField(res, outCoarse);
    float maxG = 0.05f;
    for (float v : outCoarse) maxG = std::max(maxG, v);
    const float invG = 1.f / maxG;
    for (float &v : outCoarse) v = clampf(v * invG, 0.f, 1.f);

    if (top10Out) {
        const int nTop = std::min(10, C);
        int topIdx[10]{};
        float topVal[10];
        for (int r = 0; r < nTop; ++r) topVal[r] = -9.f;
        for (int i = 0; i < C; ++i) {
            const float v = sims[static_cast<std::size_t>(i)];
            if (v > topVal[nTop - 1]) {
                int pos = nTop - 1;
                while (pos > 0 && v > topVal[pos - 1]) {
                    topVal[pos] = topVal[pos - 1];
                    topIdx[pos] = topIdx[pos - 1];
                    --pos;
                }
                topVal[pos] = v;
                topIdx[pos] = i;
            }
        }
        top10Out->assign(topIdx, topIdx + nTop);
    }
    if (simsOut) *simsOut = std::move(sims);
    if (resOut) *resOut = std::move(res);
}

QSharedPointer<BraneAtlas> BraneAtlas::loadV1Pack(const QString &path, QString *errOut) {
    if (path.isEmpty()) return nullptr;
    QFileInfo fi(path);
    if (!fi.exists() || !fi.isFile()) {
        if (errOut) *errOut = QStringLiteral("Autobrane pack not found: %1").arg(path);
        return nullptr;
    }

    struct CachedAtlas {
        qint64 mtimeMs = 0;
        QSharedPointer<BraneAtlas> atlas;
    };
    static QHash<QString, CachedAtlas> s_cache;
    const qint64 mtimeMs = fi.lastModified().toMSecsSinceEpoch();
    if (auto it = s_cache.constFind(path); it != s_cache.constEnd() && it->mtimeMs == mtimeMs && it->atlas) {
        return it->atlas;
    }

    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (errOut) *errOut = QStringLiteral("Failed to open Autobrane pack: %1").arg(fi.fileName());
        return nullptr;
    }

    char magic[4] = {};
    if (f.read(magic, 4) != 4 || std::memcmp(magic, "XBRN", 4) != 0) {
        if (errOut) *errOut = QStringLiteral("Invalid XBRN header in %1").arg(fi.fileName());
        return nullptr;
    }
    std::uint32_t hdr[7] = {};  // ver, C, K, T, H, flags, meta_bytes
    if (f.read(reinterpret_cast<char *>(hdr), sizeof(hdr)) != sizeof(hdr)) {
        if (errOut) *errOut = QStringLiteral("Truncated XBRN v1 header in %1").arg(fi.fileName());
        return nullptr;
    }
    const std::uint32_t ver = hdr[0];
    const std::uint32_t C = hdr[1];
    const std::uint32_t K = hdr[2];
    const std::uint32_t T = hdr[3];
    const std::uint32_t H = hdr[4];
    const std::uint32_t metaBytes = hdr[6];
    if (ver != 1 || C == 0 || K == 0 || K > 1024 || T == 0 || H == 0) {
        if (errOut) *errOut = QStringLiteral("Unsupported XBRN v1 pack header in %1").arg(fi.fileName());
        return nullptr;
    }

    // Skip tap_blocks[T] + probe_cos[T]
    const qint64 skipHead = qint64(T) * 2 * 4;
    if (!f.seek(f.pos() + skipHead)) {
        if (errOut) *errOut = QStringLiteral("Unexpected EOF in %1").arg(fi.fileName());
        return nullptr;
    }

    std::vector<float> lon(C), lat(C), can(C), uXeno(static_cast<std::size_t>(C) * K);
    auto readFloats = [&](std::vector<float> &dst) -> bool {
        const qint64 bytes = static_cast<qint64>(dst.size() * sizeof(float));
        return f.read(reinterpret_cast<char *>(dst.data()), bytes) == bytes;
    };
    if (!readFloats(lon) || !readFloats(lat) || !readFloats(can) || !readFloats(uXeno)) {
        if (errOut) *errOut = QStringLiteral("Truncated atlas arrays in %1").arg(fi.fileName());
        return nullptr;
    }

    // Seek directly past mu_x[T*H], w_pk[T*H*K], mu_t[T*K] to metadata JSON!
    const qint64 skipProj = 4LL * qint64(T) * (qint64(H) + qint64(H) * qint64(K) + qint64(K));
    if (!f.seek(f.pos() + skipProj)) {
        if (errOut) *errOut = QStringLiteral("Truncated projection payload in %1").arg(fi.fileName());
        return nullptr;
    }

    const QByteArray metaRaw = f.read(metaBytes);
    if (metaRaw.size() != static_cast<qsizetype>(metaBytes)) {
        if (errOut) *errOut = QStringLiteral("Truncated metadata JSON in %1").arg(fi.fileName());
        return nullptr;
    }
    const QJsonObject meta = QJsonDocument::fromJson(metaRaw).object();

    auto atlas = QSharedPointer<BraneAtlas>::create();
    atlas->packPath = path;
    atlas->famTag = meta.value(QStringLiteral("fam_tag")).toString(fi.baseName());
    atlas->mode = meta.value(QStringLiteral("mode")).toString(QStringLiteral("Autobrane"));
    atlas->kDim = static_cast<int>(K);
    atlas->numTaps = static_cast<int>(T);
    for (const auto &tl : meta.value(QStringLiteral("tap_labels")).toArray())
        atlas->tapLabels.append(tl.toString());
    atlas->isXenobrane = false;
    atlas->uXeno = std::move(uXeno);

    // Optional per-point 15-NN layout fidelity metadata
    std::vector<float> fidVals;
    if (meta.contains(QStringLiteral("layout_fidelity_u8_b64")) &&
        meta.value(QStringLiteral("layout_fidelity_u8_b64")).isString()) {
        const QByteArray fidRaw =
            QByteArray::fromBase64(meta.value(QStringLiteral("layout_fidelity_u8_b64")).toString().toLatin1());
        if (static_cast<std::size_t>(fidRaw.size()) >= C) {
            fidVals.resize(C);
            double sumF = 0.0;
            for (std::uint32_t i = 0; i < C; ++i) {
                const float fv = float(static_cast<std::uint8_t>(fidRaw[int(i)])) / 255.0f;
                fidVals[i] = fv;
                sumF += double(fv);
            }
            atlas->hasLayoutFidelity = true;
            atlas->meanLayoutFidelity = float(sumF / double(C));
        }
    } else if (meta.contains(QStringLiteral("layout_fidelity")) &&
               meta.value(QStringLiteral("layout_fidelity")).isArray()) {
        const QJsonArray farr = meta.value(QStringLiteral("layout_fidelity")).toArray();
        if (static_cast<std::size_t>(farr.size()) >= C) {
            fidVals.resize(C);
            double sumF = 0.0;
            for (std::uint32_t i = 0; i < C; ++i) {
                const float fv = clampf(float(farr[int(i)].toDouble(0.0)), 0.f, 1.f);
                fidVals[i] = fv;
                sumF += double(fv);
            }
            atlas->hasLayoutFidelity = true;
            atlas->meanLayoutFidelity = float(sumF / double(C));
        }
    }
    if (meta.contains(QStringLiteral("mean_layout_fidelity")) &&
        meta.value(QStringLiteral("mean_layout_fidelity")).isDouble()) {
        const double mf = meta.value(QStringLiteral("mean_layout_fidelity")).toDouble(-1.0);
        if (mf >= 0.0) {
            atlas->meanLayoutFidelity = clampf(float(mf), 0.f, 1.f);
            if (!atlas->hasLayoutFidelity && !fidVals.empty()) atlas->hasLayoutFidelity = true;
        }
    }

    // Optional Operational Sheafbrane Mating Honesty & Sheaf Ghost metadata
    atlas->braneKind = meta.value(QStringLiteral("brane_kind")).toString(QStringLiteral("static_anchor"));
    auto decodeU8Range = [&](const QString &key, float lo, float hi) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < C) return out;
        out.resize(C);
        const float span = hi - lo;
        for (std::uint32_t i = 0; i < C; ++i) {
            out[i] = lo + (float(static_cast<std::uint8_t>(raw[int(i)])) / 255.0f) * span;
        }
        return out;
    };
    auto decodeI16Unit = [&](const QString &key) -> std::vector<float> {
        std::vector<float> out;
        if (!meta.contains(key) || !meta.value(key).isString()) return out;
        const QByteArray raw = QByteArray::fromBase64(meta.value(key).toString().toLatin1());
        if (static_cast<std::size_t>(raw.size()) < static_cast<std::size_t>(C) * 2) return out;
        out.resize(C);
        for (std::uint32_t i = 0; i < C; ++i) {
            const std::uint16_t u =
                static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i)])) |
                (static_cast<std::uint16_t>(static_cast<std::uint8_t>(raw[int(2 * i + 1)])) << 8);
            out[i] = clampf(float(static_cast<std::int16_t>(u)) / 32767.0f, -1.f, 1.f);
        }
        return out;
    };
    const auto honVals = decodeU8Range(QStringLiteral("mating_honesty_u8_b64"), 0.f, 1.f);
    const auto aeVals = decodeU8Range(QStringLiteral("anti_echo_u8_b64"), 0.f, 2.f);
    const auto sgVals = decodeU8Range(QStringLiteral("sheaf_gluing_u8_b64"), -1.f, 1.f);
    const auto oxVals = decodeU8Range(QStringLiteral("op_xeno_u8_b64"), -1.f, 1.f);
    const auto gLonVals = decodeI16Unit(QStringLiteral("sheaf_ghost_lon_i16_b64"));
    const auto gLatVals = decodeI16Unit(QStringLiteral("sheaf_ghost_lat_i16_b64"));
    if (honVals.size() == C) {
        atlas->hasMatingHonesty = true;
        double sumH = 0.0;
        for (float v : honVals) sumH += double(v);
        atlas->meanMatingHonesty = float(sumH / double(C));
    }
    if (meta.contains(QStringLiteral("mean_mating_honesty")) &&
        meta.value(QStringLiteral("mean_mating_honesty")).isDouble()) {
        const double mh = meta.value(QStringLiteral("mean_mating_honesty")).toDouble(-1.0);
        if (mh >= 0.0) atlas->meanMatingHonesty = clampf(float(mh), 0.f, 1.f);
    }
    atlas->meanAntiEchoLift = float(meta.value(QStringLiteral("mean_anti_echo_lift")).toDouble(0.0));
    atlas->meanSheafGluing = float(meta.value(QStringLiteral("mean_sheaf_gluing")).toDouble(0.0));
    atlas->meanOpXenoAlignment = float(meta.value(QStringLiteral("mean_op_xeno_alignment")).toDouble(0.0));

    QHash<QString, int> domByName;
    for (const auto &dv : meta.value(QStringLiteral("domains")).toArray()) {
        const QJsonObject d = dv.toObject();
        const QString name = d.value(QStringLiteral("n")).toString();
        domByName.insert(name, static_cast<int>(atlas->domains.size()));
        atlas->domains.push_back({name,
                                  QColor(d.value(QStringLiteral("c")).toString(QStringLiteral("#94A3B8"))),
                                  float(d.value(QStringLiteral("lon")).toDouble()),
                                  float(d.value(QStringLiteral("lat")).toDouble())});
    }

    atlas->concepts.reserve(C);
    const QJsonArray cArr = meta.value(QStringLiteral("concepts")).toArray();
    for (std::uint32_t i = 0; i < C; ++i) {
        const QJsonObject cj = (i < static_cast<std::uint32_t>(cArr.size())) ? cArr[int(i)].toObject() : QJsonObject{};
        Concept c;
        c.id = static_cast<int>(i);
        c.name = cj.value(QStringLiteral("n")).toString(QStringLiteral("Concept %1").arg(i));
        c.fullName = cj.value(QStringLiteral("fn")).toString(c.name);
        const QJsonValue dv = cj.value(QStringLiteral("d"));
        if (dv.isString()) {
            const QString dn = dv.toString();
            if (domByName.contains(dn)) {
                c.domainId = domByName.value(dn);
            } else {
                c.domainId = static_cast<int>(atlas->domains.size());
                domByName.insert(dn, c.domainId);
                atlas->domains.push_back({dn, QColor(QStringLiteral("#94A3B8")), lon[i], lat[i]});
            }
        } else {
            c.domainId = dv.toInt(0);
        }
        c.lon = lon[i];
        c.lat = lat[i];
        c.canopyH = can[i];
        c.layoutFidelity = (i < fidVals.size()) ? fidVals[i] : -1.f;
        if (i < honVals.size()) c.matingHonesty = honVals[i];
        if (i < aeVals.size()) c.antiEchoLift = aeVals[i];
        if (i < sgVals.size()) c.sheafGluing = sgVals[i];
        if (i < oxVals.size()) c.opXenoAlignment = oxVals[i];
        if (i < gLonVals.size() && i < gLatVals.size()) {
            c.sheafGhostLon = gLonVals[i];
            c.sheafGhostLat = gLatVals[i];
            c.hasSheafGhost = true;
        }
        const float lonR = c.lon * kPi;
        const float latR = c.lat * kLatScale;
        const float cl = std::cos(latR);
        c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
        atlas->concepts.push_back(std::move(c));
    }

    atlas->rebuildCanopyField(8.5f);
    atlas->rebuildFidelityField(8.5f);
    atlas->rebuildMatingField(8.5f);
    s_cache.insert(path, CachedAtlas{mtimeMs, atlas});
    return atlas;
}

QSharedPointer<BraneAtlas> BraneAtlas::buildDefaultPreviewAtlas() {
    auto atlas = QSharedPointer<BraneAtlas>::create();
    atlas->kDim = 64;
    atlas->isXenobrane = true;
    atlas->famTag = QStringLiteral("XBRN-v2 · Shared Consensus");
    atlas->mode = QStringLiteral("Preview");
    atlas->domains = {
        {QStringLiteral("Mathematics & Logic"), QColor(QStringLiteral("#38BDF8")), -0.72f, 0.42f},
        {QStringLiteral("Physics & Cosmology"), QColor(QStringLiteral("#A855F7")), -0.22f, 0.56f},
        {QStringLiteral("Systems & Code"), QColor(QStringLiteral("#76B900")), 0.34f, 0.46f},
        {QStringLiteral("Biology & Mind"), QColor(QStringLiteral("#34D399")), 0.78f, 0.22f},
        {QStringLiteral("Philosophy & Ethics"), QColor(QStringLiteral("#F59E0B")), -0.68f, -0.28f},
        {QStringLiteral("Language & Poetics"), QColor(QStringLiteral("#F472B6")), -0.14f, -0.44f},
        {QStringLiteral("History & Society"), QColor(QStringLiteral("#E4B267")), 0.38f, -0.36f},
        {QStringLiteral("Art & Music"), QColor(QStringLiteral("#60A5FA")), 0.80f, -0.46f},
    };

    static const char *kSeeds[8][8] = {
        {"Topology", "Linear Algebra", "Category Theory", "Proof Systems", "Differential Geometry", "Entropy", "Optimization", "Probability"},
        {"Quantum Field", "Relativity", "Thermodynamics", "Wave Mechanics", "Symmetry Breaking", "Attractor Flow", "Optics", "Chaos"},
        {"CUDA Kernels", "Compilers", "Distributed Consensus", "Memory Hierarchy", "Graph Algorithms", "Type Theory", "Cryptography", "Networking"},
        {"Cortical Maps", "Synaptic Plasticity", "Attention", "Metacognition", "Evolution", "Genomics", "Perception", "Homeostasis"},
        {"Epistemology", "Causality", "Phenomenology", "Agency", "Virtue Ethics", "Logic", "Intentionality", "Truth"},
        {"Metaphor", "Syntax", "Pragmatics", "Translation", "Narrative Arc", "Semantics", "Rhetoric", "Prosody"},
        {"Economics", "Governance", "Trade Networks", "Scientific Revolutions", "Diplomacy", "Architecture", "Law", "Ecology"},
        {"Counterpoint", "Color Theory", "Sculpture", "Polyphony", "Perspective", "Cinema", "Typography", "Acoustics"},
    };

    const int C = 64;
    atlas->concepts.reserve(C);
    atlas->uXeno.assign(static_cast<std::size_t>(C) * atlas->kDim, 0.f);
    for (int d = 0; d < 8; ++d) {
        const auto &dom = atlas->domains[static_cast<std::size_t>(d)];
        for (int j = 0; j < 8; ++j) {
            const int id = d * 8 + j;
            const float ang = float(j) * (2.f * kPi / 8.f) + d * 0.37f;
            const float rad = 0.13f + 0.08f * float(j % 3);
            Concept c;
            c.id = id;
            c.name = QString::fromUtf8(kSeeds[d][j]);
            c.fullName = QStringLiteral("%1 · %2").arg(dom.name, c.name);
            c.domainId = d;
            c.lon = std::fmod(dom.lon + std::cos(ang) * rad + 3.f, 2.f) - 1.f;
            c.lat = clampf(dom.lat + std::sin(ang) * rad * 0.85f, -0.92f, 0.92f);
            c.canopyH = 0.28f + 0.26f * float((id * 7) % 5) / 4.f;
            const float lonR = c.lon * kPi;
            const float latR = c.lat * kLatScale;
            const float cl = std::cos(latR);
            c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
            atlas->concepts.push_back(c);

            float *u = atlas->uXeno.data() + static_cast<std::size_t>(id) * atlas->kDim;
            double sq = 0.0;
            for (int k = 0; k < atlas->kDim; ++k) {
                const float v = std::cos((k + 1) * c.lon * kPi * 0.5f + d * 0.9f) * 0.62f +
                                std::sin((k + 1) * c.lat * kPi * 0.5f + j * 0.6f) * 0.38f;
                u[k] = v;
                sq += double(v) * v;
            }
            const float inv = 1.f / std::max(1e-6f, float(std::sqrt(sq)));
            for (int k = 0; k < atlas->kDim; ++k) u[k] *= inv;
        }
    }
    computeExact15NNFidelity(*atlas);
    atlas->rebuildCanopyField(8.5f);
    atlas->rebuildFidelityField(8.5f);
    return atlas;
}

QSharedPointer<BraneAtlas> BraneAtlas::buildModelPreviewAtlas(const QString &modelId,
                                                              const QString &displayName) {
    auto atlas = buildDefaultPreviewAtlas();
    atlas->isXenobrane = false;
    atlas->famTag = QStringLiteral("%1 · Autobrane (Preview)").arg(displayName);
    atlas->mode = QStringLiteral("Autobrane Preview");
    // Give each model's preview Autobrane its own distinct coordinate rotation so the
    // All-Autobranes grid visually distinguishes per-model native concept layouts even offline.
    const std::uint32_t h = qHash(modelId);
    const float lonShift = (float(h % 100) / 100.f) * 1.6f - 0.8f;
    const float latFlip = (h & 1u) ? -1.f : 1.f;
    for (auto &dm : atlas->domains) {
        dm.lon = std::fmod(dm.lon + lonShift + 3.f, 2.f) - 1.f;
        dm.lat = clampf(dm.lat * latFlip, -0.88f, 0.88f);
    }
    for (auto &c : atlas->concepts) {
        c.lon = std::fmod(c.lon + lonShift + 3.f, 2.f) - 1.f;
        c.lat = clampf(c.lat * latFlip, -0.92f, 0.92f);
        const float lonR = c.lon * kPi;
        const float latR = c.lat * kLatScale;
        const float cl = std::cos(latR);
        c.u3 = {cl * std::cos(lonR), cl * std::sin(lonR), std::sin(latR)};
    }
    atlas->kernSig = -1.f;
    atlas->canopyDirty = true;
    atlas->fidelityDirty = true;
    atlas->rebuildCanopyField(8.5f);
    atlas->rebuildFidelityField(8.5f);
    return atlas;
}

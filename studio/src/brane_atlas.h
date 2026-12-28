#pragma once

#include <QColor>
#include <QSharedPointer>
#include <QString>
#include <QStringList>

#include <array>
#include <vector>

// Shared high-dimensional concept atlas + fast sparse Gaussian spherical splat kernel.
// Used both by XenobraneStudioItem (for shared XBRN v2 consensus bundles and per-model
// XBRN v1 Autobrane packs) and by AutobraneTileItem (for the multi-model All-Autobranes grid).
struct BraneAtlas {
    static constexpr int kNLon = 120;
    static constexpr int kNLat = 60;
    static constexpr int kNGrid = kNLon * kNLat;
    static constexpr int kCoarseLon = 64;
    static constexpr int kCoarseLat = 32;
    static constexpr int kCoarseGrid = kCoarseLon * kCoarseLat;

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
        float layoutFidelity = -1.f;
        float matingHonesty = -1.f;     // [0, 1] composite label-free Mating Honesty (< 0 if static pack)
        float antiEchoLift = 0.f;       // [0, 2] 1 - cos(define, op)
        float sheafGluing = 0.f;        // [-1, 1] cos(sheaf_pred_op, op)
        float opXenoAlignment = 0.f;    // [-1, 1] LOFO operational peer alignment
        float sheafGhostLon = 0.f;      // [-1, 1] Sheaf-predicted ghost longitude
        float sheafGhostLat = 0.f;      // [-1, 1] Sheaf-predicted ghost latitude
        bool hasSheafGhost = false;
        std::array<float, 3> u3{1.f, 0.f, 0.f};
    };

    QString packPath;
    QString famTag;
    QString mode;
    QString braneKind = QStringLiteral("static_anchor");
    int kDim = 64;
    int numTaps = 0;
    QStringList tapLabels;
    bool isXenobrane = false;
    bool hasLayoutFidelity = false;
    float meanLayoutFidelity = -1.f;
    bool hasMatingHonesty = false;
    float meanMatingHonesty = -1.f;
    float meanAntiEchoLift = 0.f;
    float meanSheafGluing = 0.f;
    float meanOpXenoAlignment = 0.f;

    std::vector<Domain> domains;
    std::vector<Concept> concepts;
    std::vector<float> uXeno;        // [C * kDim]
    std::vector<float> vGridCoarse;  // [kCoarseGrid * 3]

    // Sparse Gaussian splat table for 60 FPS even at C = 10,000
    std::vector<int> kernOff;
    std::vector<int> kernCell;
    std::vector<float> kernW;
    std::vector<float> kernDen;
    float kernSig = -1.f;

    std::vector<float> coarseCan;    // [kCoarseGrid]
    std::vector<float> curZCan;      // [kNGrid]
    std::vector<float> coarseFid;    // [kCoarseGrid]
    std::vector<float> curZFid;      // [kNGrid]
    std::vector<float> coarseMating; // [kCoarseGrid]
    std::vector<float> curZMating;   // [kNGrid]
    bool canopyDirty = true;
    bool fidelityDirty = true;
    bool matingDirty = true;

    BraneAtlas();

    int conceptCount() const { return static_cast<int>(concepts.size()); }
    void initUnitGrids();
    void ensureKernel(float deg);
    void evalCoarseField(const std::vector<float> &weights, std::vector<float> &outCoarse) const;
    void rebuildCanopyField(float sharpnessDeg);
    void rebuildFidelityField(float sharpnessDeg);
    void rebuildMatingField(float sharpnessDeg);
    void evalZToCoarse(const float *z, int zDim, float sharpnessDeg, std::vector<float> &outCoarse,
                       std::vector<float> *simsOut = nullptr, std::vector<float> *resOut = nullptr,
                       std::vector<int> *top10Out = nullptr, QString *topConceptOut = nullptr,
                       float *peakOut = nullptr);

    static void upsampleBicubic(const std::vector<float> &src, int sLon, int sLat,
                                std::vector<float> &dst, int dLon, int dLat, bool allowNegative);

    // Fast cached loader for XBRN v1 Autobrane packs (.bin). Seeks past mu_x / w_pk / mu_t
    // so only the lightweight concept atlas + uXeno + metadata are read into Studio memory.
    static QSharedPointer<BraneAtlas> loadV1Pack(const QString &path, QString *errOut = nullptr);

    // Default 64-concept preview atlas (Xenobrane consensus preview)
    static QSharedPointer<BraneAtlas> buildDefaultPreviewAtlas();

    // Distinct per-model synthetic preview Autobrane atlas (used offline when no server is running)
    static QSharedPointer<BraneAtlas> buildModelPreviewAtlas(const QString &modelId,
                                                             const QString &displayName);
};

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
#include <vector>

// Lightweight snapshot of a K-dimensional concept manifold (supplied by either
// AutobraneFlightItem or XenobraneStudioItem without duplicating pack I/O).
struct ConceptSpaceSnapshot {
    bool valid = false;
    bool isXenobrane = false;
    QString modelKey;
    QString sourceTitle;
    int kDim = 0;
    int conceptCount = 0;
    int defaultFocalId = 0;

    struct ConceptInfo {
        int id = 0;
        QString name;
        QString fullName;
        QString domainName;
        QColor domainColor;
    };
    std::vector<ConceptInfo> concepts;
    std::vector<float> uCanonical;  // [C * K] unit vectors (Autobrane uXeno or Xenobrane consensus)

    // Optional per-member aligned vectors for Xenobrane Blueprint Fit (Model vs Consensus)
    struct MemberSpace {
        QString modelId;
        QString displayName;
        QColor themeColor;
        std::vector<float> uAligned;  // [C * K]
    };
    std::vector<MemberSpace> members;

    // Optional live flight state focal vector (for "Inspect Live Thought" mode)
    bool hasLiveFocal = false;
    QString liveFocalLabel;
    std::vector<float> liveFocalZ;  // [K]
    int activeTapIdx = 0;
    int numTaps = 0;
    QStringList tapLabels;
};

// Native C++20 60 FPS Single-Concept Focal Autobrane (ported from ~/Code/Xenobrane's
// `platos_key_unwrapped_map` focal brane):
//   - Centers ONE focal concept c (or any custom/live residual) at the tangent pole
//   - Projects all other concepts onto the tangent plane orthogonal to u_c + isotropic whitening -> 360° (lon, lat)
//   - Smoothly animates Flat Map <-> 3D Globe brane terrain colored by Relief Height or Blueprint Fit Residual
//     (Emerald = Locked, Coral = Overshoot, Indigo = Unbuilt Valley) with Cyan Consensus Reference Wireframe
//   - Live Atlas-Free Custom Concept Depth Scrubbing (/v1/autobrane/extract)
//   - Live SIMD Super-SelfIE Brane Extraction (/v1/autobrane/super_selfie)
class ConceptBraneItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiChanged)
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY apiChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded WRITE setModelLoaded NOTIFY apiChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)

    Q_PROPERTY(int conceptId READ conceptId WRITE setConceptId NOTIFY conceptChanged)
    Q_PROPERTY(QString conceptName READ conceptName NOTIFY conceptChanged)
    Q_PROPERTY(QString conceptDomain READ conceptDomain NOTIFY conceptChanged)
    Q_PROPERTY(QColor conceptDomainColor READ conceptDomainColor NOTIFY conceptChanged)
    Q_PROPERTY(bool usingCustomFocal READ usingCustomFocal NOTIFY conceptChanged)
    Q_PROPERTY(bool canGoBack READ canGoBack NOTIFY conceptChanged)

    // Single-Concept Focal Brane Presentation Controls
    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY modeChanged)
    Q_PROPERTY(QString colorMode READ colorMode WRITE setColorMode NOTIFY modeChanged)  // "height" | "residual"
    Q_PROPERTY(double binSizeDeg READ binSizeDeg WRITE setBinSizeDeg NOTIFY modeChanged)
    Q_PROPERTY(bool showRefWire READ showRefWire WRITE setShowRefWire NOTIFY modeChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY modeChanged)
    Q_PROPERTY(bool showLabels READ showLabels WRITE setShowLabels NOTIFY modeChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY modeChanged)
    Q_PROPERTY(QString compareModelId READ compareModelId WRITE setCompareModelId NOTIFY modeChanged)
    Q_PROPERTY(QVariantList availableCompareModels READ availableCompareModels NOTIFY snapshotChanged)
    Q_PROPERTY(bool hasBlueprintRef READ hasBlueprintRef NOTIFY geometryChanged)

    // Live Custom Concept Multi-Layer Depth Scrubber
    Q_PROPERTY(bool hasDepthTrajectory READ hasDepthTrajectory NOTIFY trajectoryChanged)
    Q_PROPERTY(int depthIndex READ depthIndex WRITE setDepthIndex NOTIFY trajectoryChanged)
    Q_PROPERTY(int depthCount READ depthCount NOTIFY trajectoryChanged)
    Q_PROPERTY(QString activeDepthLabel READ activeDepthLabel NOTIFY trajectoryChanged)
    Q_PROPERTY(bool extractBusy READ extractBusy NOTIFY trajectoryChanged)

    // Focal Autobrane Diagnostics
    Q_PROPERTY(QVariantMap metrics READ metrics NOTIFY geometryChanged)
    Q_PROPERTY(QVariantList topNeighbors READ topNeighbors NOTIFY geometryChanged)
    Q_PROPERTY(QVariantList topOvershoots READ topOvershoots NOTIFY geometryChanged)
    Q_PROPERTY(QVariantList topValleys READ topValleys NOTIFY geometryChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)

    // Atlas-Free Concept Scan & Interactive Click-to-Mine
    Q_PROPERTY(bool simdScanBusy READ simdScanBusy NOTIFY simdScanChanged)
    Q_PROPERTY(QString simdScanStatus READ simdScanStatus NOTIFY simdScanChanged)
    Q_PROPERTY(QVariantList simdPins READ simdPins NOTIFY simdScanChanged)
    Q_PROPERTY(bool showSimdPins READ showSimdPins WRITE setShowSimdPins NOTIFY simdScanChanged)
    Q_PROPERTY(bool clickToMine READ clickToMine WRITE setClickToMine NOTIFY modeChanged)
    Q_PROPERTY(QString clickMineMode READ clickMineMode WRITE setClickMineMode NOTIFY modeChanged)

public:
    explicit ConceptBraneItem(QQuickItem *parent = nullptr);
    ~ConceptBraneItem() override;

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

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    int conceptId() const { return m_conceptId; }
    void setConceptId(int id);

    QString conceptName() const { return m_conceptName; }
    QString conceptDomain() const { return m_conceptDomain; }
    QColor conceptDomainColor() const { return m_conceptDomainColor; }
    bool usingCustomFocal() const { return m_usingCustomFocal; }
    bool canGoBack() const { return !m_history.empty(); }

    bool wrapGlobe() const { return m_wrapTarget > 0.5f; }
    void setWrapGlobe(bool v);

    QString colorMode() const { return m_colorMode; }
    void setColorMode(const QString &mode);

    double binSizeDeg() const { return double(m_binSizeDeg); }
    void setBinSizeDeg(double deg);

    bool showRefWire() const { return m_showRefWire; }
    void setShowRefWire(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showLabels() const { return m_showLabels; }
    void setShowLabels(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    QString compareModelId() const { return m_compareModelId; }
    void setCompareModelId(const QString &id);

    QVariantList availableCompareModels() const { return m_compareModels; }
    bool hasBlueprintRef() const { return m_hasRefField; }

    bool hasDepthTrajectory() const { return m_customDepthZ.size() > 1; }
    int depthIndex() const { return m_depthIndex; }
    void setDepthIndex(int idx);
    int depthCount() const { return static_cast<int>(m_customDepthZ.size()); }
    QString activeDepthLabel() const;
    bool extractBusy() const { return m_extractReply != nullptr; }

    QVariantMap metrics() const { return m_metrics; }
    QVariantList topNeighbors() const { return m_topNeighbors; }
    QVariantList topOvershoots() const { return m_topOvershoots; }
    QVariantList topValleys() const { return m_topValleys; }
    QString hoverText() const { return m_hoverText; }

    bool simdScanBusy() const { return m_simdReply != nullptr; }
    QString simdScanStatus() const { return m_simdScanStatus; }
    QVariantList simdPins() const { return m_simdPinsList; }
    bool showSimdPins() const { return m_showSimdPins; }
    void setShowSimdPins(bool v);

    bool clickToMine() const { return m_clickToMine; }
    void setClickToMine(bool v);

    QString clickMineMode() const { return m_clickMineMode; }
    void setClickMineMode(const QString &mode);

    Q_INVOKABLE void mineAtLonLat(float lon, float lat, const QString &mode = QStringLiteral("hybrid"));

    // Actions callable from QML
    Q_INVOKABLE void refreshFromSource();
    Q_INVOKABLE void focusConcept(int id);
    Q_INVOKABLE void goBack();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void focusLiveFlightState();
    Q_INVOKABLE void probeCustomConcept(const QString &text);
    Q_INVOKABLE void runSimdBraneScan(const QString &mode = QStringLiteral("simd"), int numPoints = 24);
    Q_INVOKABLE void clearSimdScan();

    // Direct test / programmatic injection hook
    void setSnapshotDirect(const ConceptSpaceSnapshot &snap);

signals:
    void sourceChanged();
    void apiChanged();
    void styleChanged();
    void conceptChanged();
    void modeChanged();
    void snapshotChanged();
    void trajectoryChanged();
    void geometryChanged();
    void hoverChanged();
    void simdScanChanged();
    void conceptSelected(int conceptId);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    static constexpr int kGridLon = 72;
    static constexpr int kGridLat = 36;
    static constexpr int kGridSize = kGridLon * kGridLat;

    struct FocalPoint {
        int conceptId = -1;
        QString name;
        QString domain;
        QColor color;
        float lon = 0.f;      // [-1, 1]
        float lat = 0.f;      // [-1, 1]
        float u3[3] = {1.f, 0.f, 0.f};
        float cosSim = 0.f;
        float excess = 0.f;
        float refCos = 0.f;
        float refExcess = 0.f;
        float delta = 0.f;    // cosSim - refCos (signed Platonic residual)
    };

    struct SimdBranePin {
        float lon = 0.f;
        float lat = 0.f;
        float height = 0.f;
        QString label;
        QString simdLabel;
        QString patchscopeLabel;
        float confidence = 0.f;
        float saliency = 0.f;
        int basinId = 0;
        bool isPeak = false;
        bool isUserMined = false;
        std::vector<float> zVec;  // [K] unit vector for double-click focal jump!
    };

    struct ScreenPickTarget {
        QPointF pos;
        float depth = 0.f;
        int conceptId = -1;
        int simdPinIdx = -1;
        QString title;
        QString subtitle;
        QColor color;
        bool isSimd = false;
    };

    void rebuildFocalBrane();
    void splatFieldsToGrid();
    std::vector<float> lonLatToFocalZ(float lon, float lat) const;
    bool pickSurfaceLonLat(const QPointF &pt, float &outLon, float &outLat) const;
    void rebuildSimdPinsList();
    float sampleField(const std::vector<float> &grid, float lon, float lat) const;
    void mapBranePos(float lon, float lat, float h, float wAmt, float &wx, float &wy, float &wz) const;
    void updateHoverAt(const QPointF &pt);
    void ensureAnimTimer();

    QPointer<QObject> m_source;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_modelKey;
    bool m_modelLoaded = false;
    QColor m_accent = QColor(QStringLiteral("#A855F7"));
    QColor m_bgColor = QColor(QStringLiteral("#0A0C12"));

    ConceptSpaceSnapshot m_snap;
    int m_conceptId = 0;
    QString m_conceptName;
    QString m_conceptDomain;
    QColor m_conceptDomainColor = QColor(QStringLiteral("#38BDF8"));
    bool m_usingCustomFocal = false;
    std::vector<float> m_customFocalZ;
    std::vector<std::vector<float>> m_customDepthZ;
    QStringList m_customDepthLabels;
    int m_depthIndex = 0;
    std::vector<int> m_history;

    // Focal tangent basis Q_p [K * 3], whitening scales sd_p[3], mean tangent mu_tan[K], and active focal u_c[K]
    std::vector<float> m_basisQ;
    std::vector<float> m_muTan;
    float m_sdP[3] = {1.f, 1.f, 1.f};
    std::vector<float> m_activeFocalZ;

    // Unwrapped 360° focal points & Gaussian-splatted brane grids
    std::vector<FocalPoint> m_points;
    std::vector<int> m_topPinIdx;          // Top-14 focal mountain pins
    std::vector<float> m_gridHeight;       // [kGridSize] normalized [0..1] active focal brane relief
    std::vector<float> m_gridRefHeight;    // [kGridSize] normalized [0..1] consensus reference wireframe
    std::vector<float> m_gridResidual;     // [kGridSize] signed Platonic residual Delta = model - ref
    bool m_hasRefField = false;

    // Presentation controls
    float m_wrapTarget = 0.f;   // 0 = Flat Map, 1 = 3D Globe
    float m_wrapAmt = 0.f;
    QString m_colorMode = QStringLiteral("height");  // "height" | "residual"
    float m_binSizeDeg = 10.f;
    bool m_showRefWire = true;
    bool m_showWire = true;
    bool m_showLabels = true;
    bool m_autoSpin = false;
    QString m_compareModelId;
    QVariantList m_compareModels;

    // Diagnostics & inspector lists
    QVariantMap m_metrics;
    QVariantList m_topNeighbors;
    QVariantList m_topOvershoots;
    QVariantList m_topValleys;

    // Concept Scan & Click-to-Mine extracted pins on the focal brane
    std::vector<SimdBranePin> m_simdPins;
    QVariantList m_simdPinsList;
    QString m_simdScanStatus;
    bool m_showSimdPins = true;
    bool m_clickToMine = false;
    QString m_clickMineMode = QStringLiteral("hybrid");

    // Camera & interaction (matches panoramic flat-brane framing)
    float m_yaw = -0.22f;
    float m_pitch = 0.44f;
    float m_zoom = 0.96f;
    bool m_dragging = false;
    QPointF m_dragStart;
    QPointF m_dragLast;
    QPointF m_hoverPos;
    bool m_hoverInside = false;
    int m_hoveredPickIdx = -1;
    QString m_hoverText;
    mutable std::vector<ScreenPickTarget> m_pickTargets;
    mutable std::vector<QPointF> m_surfScr;
    mutable std::vector<float> m_surfDepth;
    mutable std::vector<uint8_t> m_surfValid;

    QTimer m_animTimer;
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_extractReply;
    QPointer<QNetworkReply> m_simdReply;
};

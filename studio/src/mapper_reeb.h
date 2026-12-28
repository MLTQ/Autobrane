#pragma once

#include "concept_brane.h"

#include <QColor>
#include <QElapsedTimer>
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
#include <deque>
#include <vector>

// Lightweight per-token live residual packet pushed from AutobraneFlightItem
// into MapperReebItem at < 50 us/token with zero impact on LLM decode speed.
struct LiveMapperToken {
    std::vector<float> z;  // [K] unit-normalized or raw K-dim projection
    float oob = 0.f;       // Real out-of-brane residual share ||h_perp|| / ||h|| in [0..1]
    QString tokText;
    int pos = 0;
    int tapIdx = 0;
    bool inThinking = false;
};

// Native C++20 60 FPS 3D Live Topological Mapper-Reeb Visualizer for Autobrane Studio:
//   - Builds a real dense 3D simplicial Mapper-Reeb nerve from all C = 1,000..10,000+ model concepts
//     (overlapping 2D/3D lens cover + K-dim cosine connected-component clustering + 3D spring layout)
//   - Updates live on every generated token via async tap residuals (< 50 us/token, 0% hit to tok/s):
//       * Lights up activated pretrained flares in real time
//       * Tracks temporal persistence + out-of-backbone ||xi_perp|| + multi-flare span
//       * Spawns luminous 3D emergent bridge nodes & curved topological beta_1 handles arching
//         above the pretrained constellation when novel or hidden sub-lexical concepts emerge
//   - Supports Single 3D Orbit View AND Synchronized 2x2 Quad Small-Multiples (Weight / Live Context
//     / Hidden xi_perp / Cross-Model Tension Delta) with synced 3D rotation & hover reticle
//   - Triggers non-blocking background SIMD Super-SelfIE (/v1/autobrane/super_selfie) to label
//     newly spawned emergent 3D bridges or flag them as zero-token hidden xi representations
class MapperReebItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QObject *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString apiBaseUrl READ apiBaseUrl WRITE setApiBaseUrl NOTIFY apiChanged)
    Q_PROPERTY(QString modelKey READ modelKey WRITE setModelKey NOTIFY apiChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded WRITE setModelLoaded NOTIFY apiChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)

    // View & Mapper Cover Controls
    Q_PROPERTY(QString viewMode READ viewMode WRITE setViewMode NOTIFY viewChanged)          // "single3d" | "quad"
    Q_PROPERTY(QString colorMode READ colorMode WRITE setColorMode NOTIFY viewChanged)       // "live" | "xi" | "weight" | "delta" | "domain"
    Q_PROPERTY(int coverBins READ coverBins WRITE setCoverBins NOTIFY coverChanged)          // 6..18
    Q_PROPERTY(int coverOverlap READ coverOverlap WRITE setCoverOverlap NOTIFY coverChanged) // 25..55 (%)
    Q_PROPERTY(bool showEmergentBridges READ showEmergentBridges WRITE setShowEmergentBridges NOTIFY viewChanged)
    Q_PROPERTY(bool showThoughtComet READ showThoughtComet WRITE setShowThoughtComet NOTIFY viewChanged)
    Q_PROPERTY(bool showLabels READ showLabels WRITE setShowLabels NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool autoLabelEmergent READ autoLabelEmergent WRITE setAutoLabelEmergent NOTIFY viewChanged)

    // Live Metrics & Diagnostics
    Q_PROPERTY(bool built READ built NOTIFY graphChanged)
    Q_PROPERTY(int clusterCount READ clusterCount NOTIFY graphChanged)
    Q_PROPERTY(int edgeCount READ edgeCount NOTIFY graphChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY graphChanged)
    Q_PROPERTY(int betti0 READ betti0 NOTIFY graphChanged)
    Q_PROPERTY(int betti1 READ betti1 NOTIFY graphChanged)
    Q_PROPERTY(int emergentNodeCount READ emergentNodeCount NOTIFY liveChanged)
    Q_PROPERTY(int hiddenXiNodeCount READ hiddenXiNodeCount NOTIFY liveChanged)
    Q_PROPERTY(int liveTokenCount READ liveTokenCount NOTIFY liveChanged)
    Q_PROPERTY(double liveHiddenXiScore READ liveHiddenXiScore NOTIFY liveChanged)
    Q_PROPERTY(double livePersistence READ livePersistence NOTIFY liveChanged)
    Q_PROPERTY(double lastUpdateUs READ lastUpdateUs NOTIFY liveChanged)
    Q_PROPERTY(QString lastTokenText READ lastTokenText NOTIFY liveChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY graphChanged)

    // Selection & SIMD Super-SelfIE Status
    Q_PROPERTY(QVariantMap selectedCluster READ selectedCluster NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList emergentBridges READ emergentBridges NOTIFY liveChanged)
    Q_PROPERTY(bool simdLabelBusy READ simdLabelBusy NOTIFY simdChanged)
    Q_PROPERTY(QString simdStatus READ simdStatus NOTIFY simdChanged)

public:
    explicit MapperReebItem(QQuickItem *parent = nullptr);
    ~MapperReebItem() override;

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

    QString viewMode() const { return m_viewMode; }
    void setViewMode(const QString &mode);

    QString colorMode() const { return m_colorMode; }
    void setColorMode(const QString &mode);

    int coverBins() const { return m_coverBins; }
    void setCoverBins(int bins);

    int coverOverlap() const { return m_coverOverlap; }
    void setCoverOverlap(int pct);

    bool showEmergentBridges() const { return m_showEmergentBridges; }
    void setShowEmergentBridges(bool v);

    bool showThoughtComet() const { return m_showThoughtComet; }
    void setShowThoughtComet(bool v);

    bool showLabels() const { return m_showLabels; }
    void setShowLabels(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool autoLabelEmergent() const { return m_autoLabelEmergent; }
    void setAutoLabelEmergent(bool v);

    bool built() const { return !m_nodes.empty(); }
    int clusterCount() const { return static_cast<int>(m_nodes.size()); }
    int edgeCount() const { return static_cast<int>(m_edges.size()); }
    int conceptCount() const { return m_snapshot.conceptCount; }
    int betti0() const { return m_betti0; }
    int betti1() const { return m_betti1 + m_emergentHandles; }
    int emergentNodeCount() const { return static_cast<int>(m_emergent.size()); }
    int hiddenXiNodeCount() const;
    int liveTokenCount() const { return m_liveTokenCount; }
    double liveHiddenXiScore() const { return m_liveHiddenXi; }
    double livePersistence() const { return m_livePersistence; }
    double lastUpdateUs() const { return m_lastUpdateUs; }
    QString lastTokenText() const { return m_lastTokenText; }
    QString statusText() const { return m_statusText; }

    QVariantMap selectedCluster() const;
    QVariantList emergentBridges() const;
    bool simdLabelBusy() const { return m_simdReply != nullptr; }
    QString simdStatus() const { return m_simdStatus; }

    // Direct programmatic ingestion for unit tests and live streams
    void setSnapshotDirect(const ConceptSpaceSnapshot &snap);
    void ingestLiveToken(const LiveMapperToken &tok, bool isReset = false);

    Q_INVOKABLE void refreshFromSource();
    Q_INVOKABLE void syncLiveFromSource();
    Q_INVOKABLE void clearEmergentState();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void selectCluster(int index, bool isEmergent = false);
    Q_INVOKABLE void labelEmergentViaSimd();

signals:
    void sourceChanged();
    void apiChanged();
    void styleChanged();
    void viewChanged();
    void coverChanged();
    void graphChanged();
    void liveChanged();
    void selectionChanged();
    void simdChanged();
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
    struct MapperNode {
        int id = 0;
        std::array<float, 3> pos{0.f, 0.f, 0.f};
        std::vector<float> centroidZ;  // [K] unit vector
        std::vector<int> memberIds;
        int representativeConceptId = 0;
        QString label;
        QString domainName;
        QColor domainColor{"#38BDF8"};
        float radius = 4.5f;
        float weightDensity = 0.5f;   // [0..1]
        float liveAct = 0.f;          // [0..1] real-time decaying token activation
        float peakLiveAct = 0.f;      // [0..1] cumulative conversation context heat
        float hiddenXi = 0.f;         // [0..1] local out-of-backbone / sub-lexical activity
        float tensionDelta = 0.f;     // [-0.3..+0.3] cross-model tension or local dispersion
    };

    struct MapperEdge {
        int a = 0;
        int b = 0;
        int sharedCount = 1;
        float weight = 0.5f;
        bool crossDomain = false;
    };

    struct EmergentNode {
        int id = 0;
        std::array<float, 3> pos{0.f, 0.35f, 0.f};
        std::vector<float> centroidZ;    // [K] unit running mean
        std::vector<int> anchorClusters; // top 2..4 co-activated pretrained cluster indices
        int hitCount = 1;
        int birthTokenIdx = 0;
        float liveAct = 1.0f;
        float hiddenXi = 0.75f;          // high => hidden sub-lexical representation
        float persistence = 0.5f;
        float vocabMatch = 0.15f;        // updated by SIMD Super-SelfIE if run
        bool isHiddenXi = true;
        bool simdLabeled = false;
        QString label;
        QStringList recentTokens;
        QVariantList simdTokens;         // [{text, prob}]
    };

    struct ThoughtTrailPt {
        std::array<float, 3> pos{0.f, 0.f, 0.f};
        float hiddenXi = 0.f;
        QString tokText;
    };

    struct ScreenHit {
        QPointF scr;
        float rad = 6.f;
        int idx = -1;
        bool emergent = false;
    };

    void ensureAnimTimer();
    void rebuildMapperBackbone();
    void computeTopologyMetrics();
    void resetLiveOverlay();
    void maybeScheduleAutoSimdLabel();
    void emitLiveThrottled(bool force = false);

    // 3D Projection & Panel Drawing
    struct Camera3D {
        float rx = 0.42f;
        float ry = 0.52f;
        float zoom = 1.05f;
        float panX = 0.f;
        float panY = 0.f;
    };
    bool project3D(const std::array<float, 3> &p, const QRectF &vp,
                   QPointF &outScr, float &outDepth, float &outScale) const;
    QColor colorForPretrained(const MapperNode &n, const QString &mode) const;
    void paintPanel(QPainter *p, const QRectF &rect, const QString &mode,
                    const QString &letter, const QString &title,
                    const QString &minLbl, const QString &maxLbl,
                    const QColor &badgeCol, bool isQuad,
                    std::vector<ScreenHit> &outHits) const;
    void updateHoverAt(const QPointF &pt);

    QPointer<QObject> m_source;
    QString m_apiBaseUrl = QStringLiteral("http://127.0.0.1:8010");
    QString m_modelKey;
    bool m_modelLoaded = false;
    QColor m_accent{"#A855F7"};
    QColor m_bg{"#0B0E14"};

    ConceptSpaceSnapshot m_snapshot;
    std::vector<MapperNode> m_nodes;
    std::vector<MapperEdge> m_edges;
    std::vector<std::vector<int>> m_adj;  // adjacency for fast 2-hop flare distance check
    int m_betti0 = 0;
    int m_betti1 = 0;

    // Live Token Emergence State
    std::vector<EmergentNode> m_emergent;
    std::vector<std::pair<int, int>> m_emergentChain;  // sequential emergent transitions
    std::deque<ThoughtTrailPt> m_trail;
    std::vector<float> m_prevLiveZ;
    int m_emergentHandles = 0;
    int m_liveTokenCount = 0;
    int m_lastSyncedStepCount = -1;
    double m_liveHiddenXi = 0.0;
    double m_livePersistence = 0.0;
    double m_lastUpdateUs = 0.0;
    QString m_lastTokenText;
    QString m_statusText = QStringLiteral("Waiting for model concept atlas");

    // Presentation Controls
    QString m_viewMode = QStringLiteral("single3d");
    QString m_colorMode = QStringLiteral("live");
    int m_coverBins = 16;
    int m_coverOverlap = 44;
    bool m_showEmergentBridges = true;
    bool m_showThoughtComet = true;
    bool m_showLabels = true;
    bool m_autoSpin = false;
    bool m_autoLabelEmergent = true;

    // Cache-hot contiguous centroid matrix [V * m_fastK] for < 80 us/tok live scoring at V=2500+
    int m_fastK = 0;
    std::vector<float> m_fastCentroids;

    // Camera & Interaction
    Camera3D m_cam;
    float m_animPhase = 0.f;
    bool m_dragging = false;
    bool m_panning = false;
    QPointF m_lastMouse;
    QPointF m_pressMouse;
    mutable std::vector<ScreenHit> m_lastHits;
    int m_selectedIdx = -1;
    bool m_selectedEmergent = false;
    int m_hoveredIdx = -1;
    bool m_hoveredEmergent = false;

    // Timers & Async SIMD Super-SelfIE Network
    QTimer *m_animTimer = nullptr;
    QElapsedTimer m_liveUiTimer;
    QElapsedTimer m_simdThrottleTimer;
    QNetworkAccessManager m_nam;
    QPointer<QNetworkReply> m_simdReply;
    std::vector<int> m_pendingSimdEmergentIds;
    QString m_simdStatus;
};

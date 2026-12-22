#pragma once

#include <QColor>
#include <QImage>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "tap_scope.h"

// Native 60 FPS 3D/2D Embedded Vocabulary Space Viewer for Autobrane Studio.
// Renders the full readout vocabulary manifold (UMAP A3 Global 3D, A3L Local 3D,
// A2 Flat 2D) with depth fog, interactive category filtering, search + fly-to, exact PCA-128 Geodesic
// Distortion Neighbor Stars, compact semantic Region Labels, and live Token + D0..D3 Branch Trace &
// 4D Playback synced from TapScopeItem.
class SpaceViewerItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString spacePath READ spacePath WRITE setSpacePath NOTIFY spacePathChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY bgColorChanged)

    Q_PROPERTY(bool loaded READ loaded NOTIFY dataChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY dataChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY statusChanged)
    Q_PROPERTY(QString selectionText READ selectionText NOTIFY selectionChanged)
    Q_PROPERTY(int selectedId READ selectedId NOTIFY selectionChanged)
    Q_PROPERTY(QString selectedToken READ selectedToken NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList categories READ categories NOTIFY categoriesChanged)

    Q_PROPERTY(QString viewMode READ viewMode WRITE setViewMode NOTIFY viewChanged)         // "A3" | "A3L" | "A2" | "xi"
    Q_PROPERTY(QString colorMode READ colorMode WRITE setColorMode NOTIFY viewChanged)     // "cat" | "norm" | "fid" | "iso"
    Q_PROPERTY(bool showRegions READ showRegions WRITE setShowRegions NOTIFY viewChanged)
    Q_PROPERTY(bool traceEnabled READ traceEnabled WRITE setTraceEnabled NOTIFY viewChanged)
    Q_PROPERTY(bool showTraceLabels READ showTraceLabels WRITE setShowTraceLabels NOTIFY viewChanged)
    Q_PROPERTY(bool autoOrbit READ autoOrbit WRITE setAutoOrbit NOTIFY viewChanged)
    Q_PROPERTY(double branchThreshold READ branchThreshold WRITE setBranchThreshold NOTIFY viewChanged)

    // Space View C (ξ Non-Verbal Atom Elevation over 2D Vocabulary Floor)
    Q_PROPERTY(int xiAtomCount READ xiAtomCount NOTIFY xiAtomsChanged)
    Q_PROPERTY(bool showXiAtoms READ showXiAtoms WRITE setShowXiAtoms NOTIFY viewChanged)

    // 4D Playback state
    Q_PROPERTY(bool playbackActive READ playbackActive NOTIFY playbackChanged)
    Q_PROPERTY(bool playing READ playing NOTIFY playbackChanged)
    Q_PROPERTY(int playStep READ playStep NOTIFY playbackChanged)
    Q_PROPERTY(int traceLength READ traceLength NOTIFY traceChanged)
    Q_PROPERTY(double playSpeed READ playSpeed WRITE setPlaySpeed NOTIFY playbackChanged)
    Q_PROPERTY(QString playbackStatus READ playbackStatus NOTIFY playbackChanged)
    Q_PROPERTY(QVariantList traceTokens READ traceTokens NOTIFY traceChanged)

public:
    explicit SpaceViewerItem(QQuickItem *parent = nullptr);
    ~SpaceViewerItem() override;

    void paint(QPainter *painter) override;

    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);

    QString spacePath() const { return m_spacePath; }
    void setSpacePath(const QString &path);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    bool loaded() const { return m_bundle != nullptr; }
    int tokenCount() const;
    QString statusText() const { return m_statusText; }
    QString selectionText() const { return m_selectionText; }
    int selectedId() const { return m_focusId; }
    QString selectedToken() const;
    QVariantList categories() const { return m_categoriesList; }

    QString viewMode() const { return m_viewMode; }
    void setViewMode(const QString &v);

    QString colorMode() const { return m_colorMode; }
    void setColorMode(const QString &v);

    bool showRegions() const { return m_showRegions; }
    void setShowRegions(bool v);

    bool traceEnabled() const { return m_traceEnabled; }
    void setTraceEnabled(bool v);

    bool showTraceLabels() const { return m_showTraceLabels; }
    void setShowTraceLabels(bool v);

    bool autoOrbit() const { return m_autoOrbit; }
    void setAutoOrbit(bool v);

    double branchThreshold() const { return m_branchThreshold; }
    void setBranchThreshold(double v);

    int xiAtomCount() const { return static_cast<int>(m_xiAtoms.size()); }
    bool showXiAtoms() const { return m_showXiAtoms; }
    void setShowXiAtoms(bool v);

    bool playbackActive() const { return m_pbActive; }
    bool playing() const { return m_pbPlaying; }
    int playStep() const { return m_pbStep; }
    int traceLength() const { return static_cast<int>(m_traceSteps.size()); }
    double playSpeed() const { return m_pbSpeed; }
    void setPlaySpeed(double v);
    QString playbackStatus() const { return m_pbStatus; }
    QVariantList traceTokens() const { return m_traceTokensList; }

    Q_INVOKABLE void toggleCategory(const QString &name);
    Q_INVOKABLE void search(const QString &query);
    Q_INVOKABLE void clearSelection();
    Q_INVOKABLE void clearTrace();
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void frameTrace();
    Q_INVOKABLE void togglePlay();
    Q_INVOKABLE void stepForward();
    Q_INVOKABLE void resetPlayback();
    Q_INVOKABLE void jumpToStep(int stepIdx);
    Q_INVOKABLE void reload();
    Q_INVOKABLE void syncExternalLiveTokens(int runId, const QVariantList &tokenPpls);
    Q_INVOKABLE void setSpaceAtoms(const QVariantList &atoms);

signals:
    void sourceChanged();
    void spacePathChanged();
    void accentColorChanged();
    void bgColorChanged();
    void dataChanged();
    void statusChanged();
    void selectionChanged();
    void categoriesChanged();
    void viewChanged();
    void playbackChanged();
    void traceChanged();
    void xiAtomsChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct SpaceBundle;

    struct TraceBranch {
        int id = -1;
        float prob = 0.f;
        float meanDepth = 0.f;  // 0..3
    };
    struct TraceStep {
        int pos = 0;
        int winId = -1;
        QString winTok;
        float entropy = 0.f;
        bool inThinking = false;
        std::vector<TraceBranch> branches;
    };

    struct XiAtom {
        QString atomId;
        QString label;
        QString status;              // "xeno" | "verified" | "candidate" | "machinery"
        float auroc = 0.f;
        float elevation = 0.5f;      // 1.0 - max_word_cos in [0..1]
        float maxWordCos = 0.5f;
        int layer = 0;
        std::vector<int> nearestTokenIds;
        QStringList nearestTokenTexts;
        std::vector<float> nearestWeights;
        // Resolved coordinates (2D UMAP floor + 3D space fallbacks)
        float floorX = 0.f;
        float floorY = 0.f;
        float posA3[3] = {0.f, 0.f, 0.f};
        float posA3L[3] = {0.f, 0.f, 0.f};
    };

    void reloadSpaceAsync();
    void rebuildCategoryList();
    void rebuildColorLut();
    void syncTraceFromSource();
    void tickAnimation();
    void flyToIds(const std::vector<int> &ids);
    void selectNeighbors(int tokenId);
    int pickPointAt(const QPointF &pos, bool &isTraceNodeOut, QString &traceNoteOut) const;
    void resolveXiAtomPositions();
    void xiAtomCoordsFor(int idx, float &x, float &y, float &z) const;
    int pickXiAtomAt(const QPointF &pos) const;
    QString formatXiAtomSummary(int idx) const;
    void drawXiFloorGrid(QPainter *p, int W, int H) const;
    void drawXiAtomsLayer(QPainter *p, int W, int H) const;

    bool projectPoint(float wx, float wy, float wz, double W, double H,
                      float &sx, float &sy, float &depthOut) const;
    void coordsFor(int id, float &x, float &y, float &z) const;

    QPointer<TapScopeItem> m_source;
    QString m_spacePath;
    QColor m_accent = QColor("#cf3c4e");
    QColor m_bgColor = QColor("#12080b");
    bool m_bgDirty = true;
    int m_lastExtRunId = -1;
    int m_lastExtCount = 0;

    std::shared_ptr<const SpaceBundle> m_bundle;
    std::shared_ptr<std::atomic<bool>> m_loading = std::make_shared<std::atomic<bool>>(false);
    std::uint64_t m_loadGen = 0;
    bool m_pendingReload = false;
    QString m_statusText = "No space pack loaded — browse or select a model space pack (.bin)";
    QString m_selectionText;
    QVariantList m_categoriesList;
    std::vector<std::uint8_t> m_catHidden;
    std::vector<std::uint32_t> m_colorLut;  // RGB 0x00RRGGBB per token for active colorMode

    // View & display options
    QString m_viewMode = "A3";   // "A3" | "A3L" | "A2" | "xi"
    QString m_colorMode = "cat"; // "cat" | "norm" | "fid" | "iso"
    bool m_showRegions = true;
    bool m_traceEnabled = true;
    bool m_showTraceLabels = true;
    bool m_autoOrbit = false;
    bool m_showXiAtoms = true;
    double m_branchThreshold = 0.03;

    // Space View C (ξ Elevation) atoms & hover/selection state
    std::vector<XiAtom> m_xiAtoms;
    int m_hoverXiIdx = -1;
    int m_selectedXiIdx = -1;
    bool m_selectionFromXiHover = false;
    QString m_savedSelectionText;

    // Selection / search / NN star state
    int m_focusId = -1;
    bool m_showingNNStar = false;
    std::vector<std::uint8_t> m_matchMask;  // size N when m_hasMatches
    std::vector<int> m_matchList;
    bool m_hasMatches = false;

    // Hover state
    QPointF m_hoverPos{-1.0, -1.0};
    int m_hoverId = -1;
    bool m_hoverIsTrace = false;
    QString m_hoverTraceNote;

    // Camera state (smooth fly-to interpolation)
    double m_yaw = 0.58;
    double m_pitch = 0.34;
    double m_dist = 2.65;
    double m_tx = 0.0, m_ty = 0.0, m_tz = 0.0;
    bool m_flying = false;
    double m_flyTx = 0.0, m_flyTy = 0.0, m_flyTz = 0.0, m_flyDist = 1.4;

    // Mouse interaction
    bool m_dragging = false;
    bool m_panning = false;
    QPointF m_downPos;
    QPointF m_lastMouse;

    // Cached pixel framebuffer & deep-space background
    QImage m_fb;
    QImage m_bg;
    int m_bgW = 0, m_bgH = 0;

    // Live Trace & 4D Playback state
    std::vector<TraceStep> m_traceSteps;
    QVariantList m_traceTokensList;
    quint64 m_lastTraceRev = UINT64_MAX;
    bool m_pbActive = false;
    bool m_pbPlaying = false;
    int m_pbStep = 0;
    int m_pbStopAt = 1000000;
    double m_pbClockMs = 0.0;
    double m_pbSpeed = 1.0;
    QString m_pbStatus;
    double m_animPhase = 0.0;

    QTimer m_timer;
};

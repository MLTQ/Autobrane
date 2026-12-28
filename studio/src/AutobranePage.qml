import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    Material.theme: theme.lightMode ? Material.Light : Material.Dark
    Material.accent: root.accentCol
    Material.roundedScale: Material.NotRounded

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property bool pageActive: false
    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property color secondaryCol: theme.tabSecondary
    property color accentFgCol: theme.invertedFg

    signal returnToLoomRequested()
    signal returnToLensRequested()

    function loadLoomChainFlight(meta, bf16Taps) {
        var ok = flight.ingestLoomChainFlight(meta, bf16Taps)
        if (ok && tokenRibbon.count > 0) {
            tokenRibbon.positionViewAtBeginning()
        }
        return ok
    }

    function loadThoughtChainOverlay(chainResult) {
        flight.setThoughtChainOverlay(chainResult)
    }

    function jumpToModelLayer(modelLayer) {
        flight.jumpToModelLayer(modelLayer)
    }

    function loomOpColor(op) {
        var k = String(op || "").toLowerCase()
        if (k === "follow_up")      return "#818CF8"
        if (k === "rollout")        return "#22D3EE"
        if (k === "inject" || k === "edit") return "#C084FC"
        if (k === "surface_token")  return "#38BDF8"
        if (k === "knockout")       return "#F59E0B"
        if (k === "rescue")         return "#34D399"
        if (k === "random_control") return "#64748B"
        return root.accentCol
    }

    function loomOpTag(op) {
        var k = String(op || "").toLowerCase()
        if (k === "follow_up")      return "FOLLOW-UP"
        if (k === "rollout")        return "ROLLOUT"
        if (k === "inject")         return "INJECT"
        if (k === "edit")           return "EDIT"
        if (k === "surface_token")  return "SURFACE"
        if (k === "knockout")       return "KNOCKOUT"
        if (k === "rescue")         return "RESCUE"
        if (k === "random_control") return "NULL CTRL"
        return "ROOT"
    }

    readonly property int cornerRadius: 0
    readonly property var autobraneJob: {
        var _dep = engine.autobraneJobs
        return engine.activeAutobraneJob(root.modelId)
    }
    readonly property bool buildRunning: Boolean(
        autobraneJob &&
        (autobraneJob.state === "pending" || autobraneJob.state === "extracting" || autobraneJob.state === "fitting"))

    // Right sidebar mode: 0 = SCULPT & READER, 1 = REPRESENTATIONS (xi)
    property int sidebarMode: 0
    property string conceptFilter: "all"  // "all" | "verified" | "xeno" | "candidate"
    property var conceptLibraryData: ({})
    property var lastDecompData: ({})
    property string conceptActionNote: ""

    readonly property var conceptSummary: (conceptLibraryData && conceptLibraryData.summary)
                                          ? conceptLibraryData.summary
                                          : (conceptLibraryData || ({}))
    readonly property var conceptAtoms: (conceptLibraryData && conceptLibraryData.atoms)
                                        ? conceptLibraryData.atoms
                                        : []
    readonly property int conceptPoolSize: Number(
        (lastDecompData && lastDecompData.pool_size !== undefined)
            ? lastDecompData.pool_size
            : (conceptSummary && conceptSummary.pool_size !== undefined ? conceptSummary.pool_size : 0))
    readonly property bool hasDecompShares: Boolean(
        lastDecompData && lastDecompData.mean_unexplained_share !== undefined)
    readonly property real decompVerbal: hasDecompShares ? Math.max(0, Number(lastDecompData.mean_verbal_share || 0)) : 0
    readonly property real decompSink: hasDecompShares ? Math.max(0, Number(lastDecompData.mean_sink_share || 0)) : 0
    readonly property real decompKnown: hasDecompShares ? Math.max(0, Number(lastDecompData.mean_known_atom_share || 0)) : 0
    readonly property real decompUnexplained: hasDecompShares ? Math.max(0, Number(lastDecompData.mean_unexplained_share || 0)) : 0
    readonly property real decompSum: Math.max(0.0001, decompVerbal + decompSink + decompKnown + decompUnexplained)

    readonly property var filteredConceptAtoms: {
        var arr = root.conceptAtoms || []
        if (root.conceptFilter === "all") return arr
        var out = []
        for (var i = 0; i < arr.length; ++i) {
            var st = String(arr[i].status || "candidate").toLowerCase()
            if (st === root.conceptFilter) out.push(arr[i])
        }
        return out
    }

    function countAtomsByStatus(stKey) {
        var arr = root.conceptAtoms || []
        if (stKey === "all") return arr.length
        var n = 0
        for (var i = 0; i < arr.length; ++i) {
            if (String(arr[i].status || "candidate").toLowerCase() === stKey) n += 1
        }
        return n
    }

    function defaultBundleId() {
        if (engine.xenoBundles && engine.xenoBundles.length > 0) {
            return String(engine.xenoBundles[0].bundle_id || "")
        }
        return ""
    }

    function atomPromptForKnockout(atom) {
        var typed = libPromptField.text.trim()
        if (typed.length > 0) return typed
        if (atom && atom.exemplars && atom.exemplars.length > 0 && atom.exemplars[0].prompt) {
            return String(atom.exemplars[0].prompt)
        }
        return "Explain the hidden geometric mechanism behind this reasoning step."
    }

    function fidelityBadgeColor(fid) {
        if (fid < 0) return theme.textMuted
        if (fid >= 0.30) return theme.emerald
        if (fid >= 0.10) return theme.amber
        return theme.crimson
    }

    function oobBadgeColor(oob) {
        if (oob < 0) return theme.textMuted
        if (oob < 0.35) return theme.emerald
        if (oob < 0.60) return theme.amber
        return theme.crimson
    }

    function tryAutoHydrateLive() {
        if (!engine.connected || engine.activeModel !== root.modelId)
            return
        if ((flight.hasPreviewSteps || flight.tokenCount === 0) &&
            engine.tapRecordedModel === root.modelId && engine.tapRecordedPackets > 0) {
            engine.replayLiveTaps(root.modelId, false)
        }
    }

    onPageActiveChanged: {
        if (pageActive) {
            refreshLocks()
            tryAutoHydrateLive()
            if (sidebarMode === 1 && engine.connected)
                engine.fetchConceptLibrary(root.modelId)
        }
    }

    onSidebarModeChanged: {
        if (sidebarMode === 1 && engine.connected)
            engine.fetchConceptLibrary(root.modelId)
    }

    function refreshLocks() {
        flight.refreshSculptLocksFromServer()
    }

    function layerLabelAt(idx) {
        if (idx >= 0 && idx < flight.tapLabels.length)
            return flight.tapLabels[idx]
        return "D" + Math.max(0, idx)
    }

    function formatCount(n) {
        if (n >= 1000) return n.toLocaleString(Qt.locale(), "f", 0)
        return String(n)
    }

    // Reusable compact neon pill matching LeChatonFat's Cortical Stack studio aesthetic
    component AbPill: StudioButton {
        property color activeColor: root.accentCol
        property bool pillEnabled: true
        compact: true
        enabled: pillEnabled
        accent: activeColor
    }

    property bool opticsExpanded: false
    property bool controlBraneOpen: false
    property bool simdBarOpen: false
    property string manualPackOverride: ""
    property bool wikiModeRequested: false
    readonly property bool inWikiMode: !flight.isNativeSaePack || root.wikiModeRequested
    property var cbCandidates: []

    onModelIdChanged: {
        root.manualPackOverride = ""
        root.wikiModeRequested = false
    }

    function switchAtlasSource(mode) {
        if (mode === "sae") {
            if (!flight.hasSaePack) return
            root.wikiModeRequested = false
            if (flight.packPath !== flight.saePackPath) {
                root.manualPackOverride = flight.saePackPath
                if (engine.activeModel === root.modelId && engine.tapRecordedPackets > 0)
                    engine.replayLiveTaps(root.modelId, false)
            }
        } else if (mode === "wiki") {
            if (flight.hasWikiPack) {
                root.wikiModeRequested = false
                if (flight.packPath !== flight.wikiPackPath) {
                    root.manualPackOverride = flight.wikiPackPath
                    if (engine.activeModel === root.modelId && engine.tapRecordedPackets > 0)
                        engine.replayLiveTaps(root.modelId, false)
                }
            } else {
                // Model has no 10k Wiki pack on disk yet — enter Wiki mode to unlock Fit
                root.wikiModeRequested = true
            }
        }
    }
    readonly property var cbState: (engine.controlBraneByModel && engine.controlBraneByModel[root.modelId])
                                   ? engine.controlBraneByModel[root.modelId] : ({})
    readonly property bool cbActive: Boolean(cbState.active) || flight.controlFlowArrowCount > 0
    readonly property real cbGain: (cbState && cbState.scale !== undefined && cbState.active)
                                   ? Number(cbState.scale) : flight.controlFlowScale

    function mountControlBranePath(path) {
        if (!path || path.length === 0) return
        var g = Math.max(0.05, Math.min(1.0, flight.controlFlowScale))
        flight.loadControlBraneFlowFile(path)
        if (engine.connected) engine.loadControlBraneFile(root.modelId, path, g)
    }

    // ── Strand models (Choir Muses, Kotodama Strands, any K-strand model): Trunk / Strands / Mix ──
    // The backend streams K + 2 sheets: [Trunk, Strand_0 .. Strand_{K-1}, Mix].
    readonly property var strandPalette: ["#38BDF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA",
                                          "#FB923C", "#2DD4BF", "#F87171", "#E879F9", "#60A5FA",
                                          "#4ADE80", "#FACC15", "#FB7185", "#22D3EE", "#818CF8", "#A3E635"]
    readonly property bool isStrandModel: {
        var l = flight.tapLabels
        return Boolean(l) && l.length >= 3 && String(l[0]) === "Trunk" && String(l[l.length - 1]) === "Mix"
    }
    readonly property int strandCount: isStrandModel ? Math.max(0, flight.numTaps - 2) : 0
    property string strandView: "strands"   // "trunk" | "strands" | "mix"
    property string strandGridMode: "3d"    // "3d" | "2d" for the Strands 3xN grid tiles
    property real strandYaw: -0.26          // shared 3D orbit angle across all strand tiles
    property real strandPitch: 0.56
    property int strandFocusIdx: -1         // tap index of a strand opened in 3D from the grid (-1 = grid)
    readonly property bool strandGridActive: isStrandModel && strandView === "strands" && strandFocusIdx < 0

    function strandColor(k) { return strandPalette[((k % strandPalette.length) + strandPalette.length) % strandPalette.length] }

    function applyStrandView() {
        // Compute directly instead of reading `strandGridActive`, whose QML binding may not
        // have re-evaluated yet inside `onStrandFocusIdxChanged` / `onStrandViewChanged`.
        var gridActive = isStrandModel && strandView === "strands" && strandFocusIdx < 0
        if (!isStrandModel || gridActive) return
        flight.fullStack = false
        flight.showAdjGhosts = false
        if (strandView === "trunk") flight.depthT = 0
        else if (strandView === "mix") flight.depthT = Math.max(0, flight.numTaps - 1)
        else if (strandFocusIdx >= 0) flight.depthT = strandFocusIdx
    }

    function stepStrandFocus(delta) {
        if (strandCount <= 0) return
        var k = Math.max(1, strandFocusIdx) - 1
        k = ((k + delta) % strandCount + strandCount) % strandCount
        strandFocusIdx = k + 1
    }

    onStrandViewChanged: {
        strandFocusIdx = -1
        applyStrandView()
    }
    onStrandFocusIdxChanged: applyStrandView()
    onIsStrandModelChanged: applyStrandView()
    onStrandGridActiveChanged: applyStrandView()
    Component.onCompleted: applyStrandView()

    Connections {
        target: flight
        function onPackChanged() {
            if (root.strandFocusIdx > root.strandCount) root.strandFocusIdx = -1
            root.applyStrandView()
        }
    }

    Connections {
        target: engine
        function onSculptLocksReady(mid, locks) {
            if (mid === root.modelId)
                flight.ingestServerSculptLocks(locks)
        }
        function onAutobranePackReady(mid, path) {
            if (mid === root.modelId && path && path.length > 0) {
                root.wikiModeRequested = false
                root.manualPackOverride = path
                flight.reloadPack()
                if (engine.activeModel === root.modelId && engine.tapRecordedPackets > 0)
                    engine.replayLiveTaps(root.modelId, false)
            }
        }
        function onStatusChanged() {
            if (root.pageActive)
                root.tryAutoHydrateLive()
        }
        function onConceptLibraryLoaded(mid, data) {
            if (mid === root.modelId)
                root.conceptLibraryData = data || ({})
        }
        function onConceptDecomposed(mid, data) {
            if (mid !== root.modelId) return
            root.lastDecompData = data || ({})
            var unexp = (Number(data.mean_unexplained_share || 0) * 100.0).toFixed(1)
            var added = Number(data.pool_appended || 0)
            root.conceptActionNote = qsTr("Decomposed L%1 · %2% unexplained · +%3 pool")
                .arg(Number(data.layer || 0)).arg(unexp).arg(added)
        }
        function onConceptHarvested(mid, data) {
            if (mid !== root.modelId) return
            root.conceptActionNote = qsTr("Harvested +%1 new atoms (%2 total · %3 machinery)")
                .arg(Number(data.new_atoms_added || 0))
                .arg(Number(data.total_atoms || 0))
                .arg(Number(data.machinery_flagged || 0))
        }
        function onConceptAutointerped(mid, data) {
            if (mid !== root.modelId) return
            root.conceptActionNote = qsTr("Falsified %1 · %2 verified · %3 ξ-xeno")
                .arg(Number(data.processed || 0))
                .arg(Number(data.verified_count || 0))
                .arg(Number(data.xeno_count || 0))
        }
        function onConceptKnockoutVerified(mid, data) {
            if (mid !== root.modelId) return
            var okCausal = Boolean(data.causal_verified)
            var ratio = Number(data.causal_ratio || 0).toFixed(2)
            root.conceptActionNote = qsTr("Knockout %1: %2 · ratio %3×")
                .arg(String(data.atom_id || ""))
                .arg(okCausal ? "CAUSAL VERIFIED" : "sub-threshold")
                .arg(ratio)
        }
        function onConceptProjectedToXenobrane(mid, data) {
            if (mid !== root.modelId) return
            var oob = (Number(data.out_of_brane_ratio || 0) * 100.0).toFixed(1)
            var near = (data.nearest_concepts && data.nearest_concepts.length > 0)
                       ? String(data.nearest_concepts[0].concept || data.nearest_concepts[0].name || data.nearest_concepts[0][0] || "")
                       : ""
            root.conceptActionNote = qsTr("%1 → %2D Xeno · OOB %3%%4")
                .arg(String(data.atom_id || ""))
                .arg(Number(data.k_dim || 0))
                .arg(oob)
                .arg(near.length > 0 ? (" · near " + near) : "")
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "autobrane_pack_" + root.modelId) {
                root.wikiModeRequested = false
                root.manualPackOverride = path
            } else if (tag === "control_brane_" + root.modelId)
                root.mountControlBranePath(path)
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: Far-Left Vertical Cortical Rail + 3D Stack Viewport + Bottom Filmstrip ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // ── Far-Left Vertical Cortical Layer Depth Rail (widens for 10-sheet Choir Muse Choir) ──
                Rectangle {
                    readonly property var choirMuseColors: ["#38BDF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA", "#FB923C", "#2DD4BF", "#F87171", "#E879F9", "#C084FC"]
                    readonly property bool isMuseStack: root.modelId === "choir" && flight.numTaps >= 10
                    visible: !root.isStrandModel
                    Layout.preferredWidth: isMuseStack ? 110 : 76
                    Layout.fillHeight: true
                    color: root.panelCol

                    WheelHandler {
                        enabled: flight.numTaps > 1
                        onWheel: function(ev) {
                            var dy = ev.angleDelta.y
                            if (Math.abs(dy) > 0)
                                flight.stepDepth((dy / 120.0) * 0.40)
                        }
                    }

                    Rectangle {
                        anchors.right: parent.right
                        width: 1; height: parent.height
                        color: root.borderCol
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 5; anchors.rightMargin: 6
                        anchors.topMargin: 8; anchors.bottomMargin: 8
                        spacing: 6

                        // Current Layer Badge (sharp inverted ink)
                        Rectangle {
                            Layout.fillWidth: true
                            height: 22
                            radius: 0
                            color: theme.invertedBg

                            Text {
                                anchors.centerIn: parent
                                width: parent.width - 4
                                horizontalAlignment: Text.AlignHCenter
                                elide: Text.ElideRight
                                text: root.layerLabelAt(Math.round(flight.depthT))
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.invertedFg
                            }
                            HoverHandler { id: abDepthHov }
                            StudioTip {
                                visible: abDepthHov.hovered
                                heading: qsTr("ACTIVE CORTICAL DEPTH")
                                text: qsTr("Current layer slice (%1). Scroll wheel or drag vertical slider to scrub depth.").arg(root.layerLabelAt(Math.round(flight.depthT)))
                            }
                        }

                        // Continuous Vertical Hairline Needle Slider + Clickable Layer Ticks
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            spacing: 2

                            StudioSlider {
                                id: depthSlider
                                orientation: Qt.Vertical
                                Layout.fillHeight: true
                                Layout.preferredWidth: 20
                                topPadding: 6; bottomPadding: 6
                                from: 0.0
                                to: Math.max(1.0, flight.numTaps - 1)
                                stepSize: 0.02
                                value: flight.depthT
                                enabled: flight.numTaps > 1
                                onMoved: flight.depthT = value
                            }

                            Item {
                                id: tickColumn
                                Layout.fillWidth: true
                                Layout.fillHeight: true

                                Repeater {
                                    model: Math.max(1, flight.numTaps)
                                    delegate: Rectangle {
                                        readonly property int nL: Math.max(1, flight.numTaps)
                                        readonly property int layerIdx: (nL - 1) - index
                                        readonly property int curIdx: Math.round(flight.depthT)
                                        readonly property bool isCur: layerIdx === curIdx
                                        readonly property bool isUp: layerIdx === curIdx + 1
                                        readonly property bool isDn: layerIdx === curIdx - 1
                                        readonly property real frac: nL > 1 ? (index / (nL - 1)) : 0.5

                                        width: tickColumn.width
                                        height: Math.min(20, Math.max(14, (tickColumn.height - 16) / nL))
                                        y: 8 + frac * Math.max(0, tickColumn.height - 16 - height)
                                        radius: 0
                                        color: isCur ? theme.hover : (tickMa.containsMouse ? theme.hover : "transparent")

                                        Rectangle {
                                            readonly property bool showMuseBar: root.modelId === "choir" && nL >= 10
                                            readonly property var musePalette: ["#38BDF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA", "#FB923C", "#2DD4BF", "#F87171", "#E879F9", "#C084FC"]
                                            visible: isCur || showMuseBar
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: isCur ? 3 : 2
                                            color: showMuseBar ? musePalette[layerIdx % musePalette.length] : theme.borderStrong
                                            opacity: isCur ? 1.0 : 0.65
                                        }

                                        Text {
                                            anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 2
                                            verticalAlignment: Text.AlignVCenter
                                            elide: Text.ElideRight
                                            text: root.layerLabelAt(layerIdx)
                                            font.family: "monospace"; font.pixelSize: 10
                                            font.bold: isCur
                                            color: isCur ? theme.textPrimary
                                                         : (isUp || isDn ? theme.textPrimary : theme.textMuted)
                                        }

                                        MouseArea {
                                            id: tickMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: flight.depthT = layerIdx
                                        }
                                    }
                                }
                            }
                        }

                        // Vertical Sweep Symbol Button
                        AbPill {
                            Layout.fillWidth: true
                            iconName: flight.sweepingLayers ? "ic_pause" : "ic_sweep"
                            active: flight.sweepingLayers
                            activeColor: theme.borderStrong
                            pillEnabled: flight.numTaps > 1
                            tipHeading: qsTr("DEPTH SWEEP")
                            tip: qsTr("Continuously sweep up and down the cortical layer stack.")
                            onClicked: flight.toggleSweepLayers()
                        }
                    }
                }

                // ── 3D Flat Cortical Stack / 3D Planet Viewport ──────────────────────────────────
                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    AutobraneFlightItem {
                        id: flight
                        anchors.fill: parent
                        anchors.topMargin: tools.in3D ? 0 : topHud.y + topHud.height + 2
                        modelKey: root.modelId
                        source: root.tapSource
                        acceptLiveTaps: engine.activeModel === root.modelId
                        modelLoaded: engine.activeModel === root.modelId
                        fallbackTapLabels: {
                            var b = engine.backends ? engine.backends[root.modelId] : null
                            return (b && b.tap_labels) ? b.tap_labels : []
                        }
                        generationBusy: engine.chatBusy || engine.swapping || (!engine.liveFinished && engine.liveModelKey === root.modelId)
                        apiBaseUrl: engine.apiBaseUrl
                        decodeEndpoint: engine.apiBaseUrl + "/v1/autobrane/decode_peak"
                        packPath: {
                            if (root.manualPackOverride.length > 0)
                                return root.manualPackOverride
                            var b = engine.backends ? engine.backends[root.modelId] : null
                            return (b && b.autobrane_pack_path) ? String(b.autobrane_pack_path) : ""
                        }
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: theme.well
                        suspendRender: !root.pageActive || root.strandGridActive || flight.displayMode === "concept" || flight.displayMode === "mapper" || flight.displayMode === "attractor" || flight.displayMode === "thick"
                    }

                    ReadoutPointer { surface: flight }

                    // ── Individual Concept Viewer (Single-Concept Focal Autobrane + SIMD Scan) ──
                    ConceptViewerOverlay {
                        id: conceptOverlay
                        objectName: "autobraneConceptOverlay"
                        visible: !root.strandGridActive && flight.displayMode === "concept"
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.topMargin: 4
                        surface: flight
                        modelId: root.modelId
                        multiModel: false
                        showInspector: tools.showInspector
                        groundCol: root.groundCol
                        panelCol: root.panelCol
                        cellCol: root.cellCol
                        borderCol: root.borderCol
                        accentCol: root.accentCol
                        modelLoaded: engine.activeModel === root.modelId
                    }

                    // ── 3D Live Mapper-Reeb Topological Constellation (real-time per-token emergence) ──
                    MapperReebOverlay {
                        id: mapperOverlay
                        objectName: "autobraneMapperOverlay"
                        visible: !root.strandGridActive && flight.displayMode === "mapper"
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.topMargin: 4
                        surface: flight
                        modelId: root.modelId
                        multiModel: false
                        showInspector: tools.showInspector
                        groundCol: root.groundCol
                        panelCol: root.panelCol
                        cellCol: root.cellCol
                        borderCol: root.borderCol
                        accentCol: root.accentCol
                        modelLoaded: engine.activeModel === root.modelId
                        onFocusConceptRequested: function(cid) {
                            flight.pinnedConceptId = cid
                            flight.displayMode = "concept"
                            conceptOverlay.focusConceptById(cid)
                        }
                    }

                    // ── Coupled Side-by-Side Attractor Phase Portrait + Flux-Weighted Poincare Disk ──
                    AttractorPoincareOverlay {
                        id: attractorOverlay
                        objectName: "autobraneAttractorOverlay"
                        visible: !root.strandGridActive && flight.displayMode === "attractor"
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.topMargin: 4
                        surface: flight
                        modelId: root.modelId
                        showInspector: tools.showInspector
                        groundCol: root.groundCol
                        panelCol: root.panelCol
                        cellCol: root.cellCol
                        borderCol: root.borderCol
                        accentCol: root.accentCol
                        modelLoaded: engine.activeModel === root.modelId
                        onFocusConceptRequested: function(cid) {
                            flight.pinnedConceptId = cid
                            flight.displayMode = "concept"
                            conceptOverlay.focusConceptById(cid)
                        }
                    }

                    // ── 3D Thick Brane Observatory (Xeno +y / 256D Crust 0 / Machinery & Sinks -y) ──
                    ThickBraneOverlay {
                        id: thickOverlay
                        objectName: "autobraneThickOverlay"
                        visible: !root.strandGridActive && flight.displayMode === "thick"
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.topMargin: 4
                        surface: flight
                        modelId: root.modelId
                        multiModel: false
                        showInspector: tools.showInspector
                        groundCol: root.groundCol
                        panelCol: root.panelCol
                        cellCol: root.cellCol
                        borderCol: root.borderCol
                        accentCol: root.accentCol
                        modelLoaded: engine.activeModel === root.modelId
                        onFocusConceptRequested: function(cid) {
                            flight.pinnedConceptId = cid
                            flight.displayMode = "concept"
                            conceptOverlay.focusConceptById(cid)
                        }
                        onOpenAtomsRequested: {
                            flight.displayMode = "stack"
                            tools.showInspector = true
                            root.sidebarMode = 1
                            if (engine.connected) engine.fetchConceptLibrary(root.modelId)
                        }
                    }

                    // ── Strands view: 3 x N grid of separate, labeled per-strand branes (scrolls past 9) ──
                    Rectangle {
                        id: strandGrid
                        objectName: "autobraneStrandGrid"
                        visible: root.strandGridActive
                        anchors.fill: parent
                        anchors.topMargin: topHud.y + topHud.height + 6
                        color: theme.well

                        Flickable {
                            id: strandFlick
                            anchors.fill: parent
                            anchors.margins: 8
                            clip: true
                            contentWidth: width
                            contentHeight: strandGridInner.height
                            boundsBehavior: Flickable.StopAtBounds
                            interactive: contentHeight > height
                            ScrollBar.vertical: ScrollBar {
                                policy: strandFlick.contentHeight > strandFlick.height ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff
                            }

                            Grid {
                                id: strandGridInner
                                readonly property bool scrolls: strandFlick.contentHeight > strandFlick.height + 1
                                readonly property int nRows: Math.max(1, Math.ceil(root.strandCount / 3))
                                readonly property real tileW: Math.floor((width - 2 * spacing) / 3)
                                readonly property real tileH: Math.max(170, Math.floor((strandFlick.height - 2 * spacing) / 3))
                                width: strandFlick.width - (scrolls ? 12 : 0)
                                height: nRows * tileH + (nRows - 1) * spacing
                                columns: 3
                                spacing: 8

                                Repeater {
                                    model: root.strandCount
                                    delegate: Item {
                                        id: strandCell
                                        required property int index
                                        width: strandGridInner.tileW
                                        height: strandGridInner.tileH

                                        StrandBraneTile {
                                            id: sTile
                                            objectName: "strandTile_" + strandCell.index
                                            anchors.fill: parent
                                            surface: flight
                                            tapIndex: strandCell.index + 1
                                            modelKey: root.modelId
                                            title: root.layerLabelAt(strandCell.index + 1)
                                            subtitle: qsTr("Strand %1 of %2").arg(strandCell.index + 1).arg(root.strandCount)
                                            renderMode: root.strandGridMode
                                            yaw: root.strandYaw
                                            pitch: root.strandPitch
                                            accentColor: root.strandColor(strandCell.index)
                                            bgColor: theme.well
                                            inkColor: theme.textPrimary
                                            onOrbitDelta: function(dy, dp) {
                                                root.strandYaw += dy
                                                root.strandPitch = Math.max(0.16, Math.min(1.48, root.strandPitch + dp))
                                            }
                                            onActivated: function(tap) { root.strandFocusIdx = tap }
                                        }

                                        StudioTip {
                                            visible: sTile.hoverTip.length > 0
                                            stripeColor: root.strandColor(strandCell.index)
                                            heading: root.layerLabelAt(strandCell.index + 1).toUpperCase()
                                            text: sTile.hoverTip
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Rectangle {
                        id: topHud
                        anchors.top: parent.top
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.margins: 8
                        height: topHudFlow.implicitHeight + 10
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.92)
                        border.width: 1
                        border.color: root.borderCol

                        Flow {
                            id: topHudFlow
                            anchors.fill: parent
                            anchors.margins: 5
                            spacing: 6

                            // Trunk / Strands / Mix selector (any strand model: Choir Muses, Kotodama Strands, ...)
                            Row {
                                objectName: "strandViewBar"
                                visible: root.isStrandModel
                                spacing: -1
                                Repeater {
                                    model: [
                                        { id: "trunk", head: qsTr("TRUNK"),
                                          tip: qsTr("The shared base model before it splits into strands. One brane.") },
                                        { id: "strands", head: qsTr("STRANDS"),
                                          tip: qsTr("Each strand's own pre-merge residual as a separate labeled brane, 3 per row. Click a brane to open it in 3D.") },
                                        { id: "mix", head: qsTr("MIX"),
                                          tip: qsTr("The combined model after the strands are merged. One brane.") }
                                    ]
                                    StudioButton {
                                        required property var modelData
                                        objectName: "strandView_" + modelData.id
                                        text: modelData.id === "trunk" ? qsTr("Trunk")
                                              : modelData.id === "mix" ? qsTr("Mix")
                                              : qsTr("Strands · %1").arg(root.strandCount)
                                        compact: true
                                        solidActive: true
                                        active: root.strandView === modelData.id
                                        tipHeading: modelData.head
                                        tip: modelData.tip
                                        onClicked: {
                                            if (root.strandView === modelData.id) root.strandFocusIdx = -1
                                            else root.strandView = modelData.id
                                        }
                                    }
                                }
                            }

                            // Grid projection toggle (3D deformed sheets vs 2D flat contour maps)
                            Row {
                                objectName: "strandGridModeBar"
                                visible: root.strandGridActive
                                spacing: -1
                                Repeater {
                                    model: [
                                        { id: "3d", label: qsTr("3D"), head: qsTr("3D STRAND BRANES"),
                                          tip: qsTr("Render every strand as its own 3D deformed wireframe brane. Drag any tile to orbit all strands together; click a tile to open it full-screen.") },
                                        { id: "2d", label: qsTr("Map"), head: qsTr("2D CONTOUR MAPS"),
                                          tip: qsTr("Render every strand as a flat top-down topographic contour map. Click a tile to open it full-screen.") }
                                    ]
                                    StudioButton {
                                        required property var modelData
                                        objectName: "strandGridMode_" + modelData.id
                                        text: modelData.label
                                        compact: true
                                        solidActive: true
                                        active: root.strandGridMode === modelData.id
                                        tipHeading: modelData.head
                                        tip: modelData.tip
                                        onClicked: root.strandGridMode = modelData.id
                                    }
                                }
                            }

                            // Focused single strand (opened from the grid): prev / label / next / back to grid
                            Row {
                                visible: root.isStrandModel && root.strandView === "strands" && root.strandFocusIdx >= 0
                                spacing: 4
                                StudioButton {
                                    compact: true
                                    text: "<"
                                    tipHeading: qsTr("PREVIOUS STRAND")
                                    tip: qsTr("Open the previous strand's brane.")
                                    onClicked: root.stepStrandFocus(-1)
                                }
                                Rectangle {
                                    height: 24
                                    width: focusStrandTxt.implicitWidth + 18
                                    radius: 0
                                    color: root.groundCol
                                    border.width: 1
                                    border.color: root.borderCol
                                    Rectangle {
                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                        width: 3
                                        color: root.strandColor(Math.max(0, root.strandFocusIdx - 1))
                                    }
                                    Text {
                                        id: focusStrandTxt
                                        anchors.centerIn: parent
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: theme.textPrimary
                                        text: qsTr("%1 · %2/%3").arg(root.layerLabelAt(root.strandFocusIdx))
                                                                 .arg(root.strandFocusIdx).arg(root.strandCount)
                                    }
                                }
                                StudioButton {
                                    compact: true
                                    text: ">"
                                    tipHeading: qsTr("NEXT STRAND")
                                    tip: qsTr("Open the next strand's brane.")
                                    onClicked: root.stepStrandFocus(1)
                                }
                                StudioButton {
                                    compact: true
                                    text: qsTr("Grid")
                                    tipHeading: qsTr("BACK TO STRAND GRID")
                                    tip: qsTr("Return to the 3 x N grid of all strands.")
                                    onClicked: root.strandFocusIdx = -1
                                }
                            }

                            FlightTools {
                                id: tools
                                objectName: "flightTools"
                                visible: !root.strandGridActive
                                surface: flight
                                accent: root.accentCol
                            }

                            AbPill {
                                iconName: "ic_open"
                                tipHeading: qsTr("OPEN AUTOBRANE PACK")
                                tip: qsTr("Load a fitted .bin cortical pack for %1.").arg(root.displayName)
                                onClicked: filePicker.openFile(qsTr("Open Autobrane Pack (.bin)"), "autobrane_pack_" + root.modelId)
                            }

                            // Native SAE vs 10k Wiki FHK Atlas Switcher
                            Row {
                                id: atlasModeSwitch
                                objectName: "atlasModeSwitch"
                                spacing: -1
                                visible: flight.hasSaePack || flight.hasWikiPack
                                AbPill {
                                    objectName: "atlasSaeBtn"
                                    text: qsTr("SAE")
                                    active: !root.inWikiMode && flight.isNativeSaePack
                                    activeColor: theme.emerald
                                    pillEnabled: flight.hasSaePack && !root.buildRunning
                                    tipHeading: qsTr("NATIVE SAE ATLAS")
                                    tip: flight.hasSaePack
                                         ? qsTr("Use the model-native Top-K Sparse Autoencoder feature atlas (with live SAE encoder & exact decoder steering).")
                                         : qsTr("No Native SAE pack trained for %1 yet.").arg(root.displayName)
                                    onClicked: root.switchAtlasSource("sae")
                                }
                                AbPill {
                                    objectName: "atlasWikiBtn"
                                    text: qsTr("Wiki")
                                    active: root.inWikiMode
                                    activeColor: root.accentCol
                                    pillEnabled: !root.buildRunning
                                    tipHeading: qsTr("10K WIKI FHK ATLAS")
                                    tip: flight.hasWikiPack
                                         ? qsTr("Switch to the 10k Full Human Knowledge (Wiki) reference atlas and enable Refit.")
                                         : qsTr("Switch to Wiki mode to unlock Fit and build a 10k FHK reference pack for %1.").arg(root.displayName)
                                    onClicked: root.switchAtlasSource("wiki")
                                }
                            }

                            AbPill {
                                id: refitPackBtn
                                objectName: "refitPackBtn"
                                text: root.buildRunning
                                      ? (Math.round(Number(root.autobraneJob.progress || 0) * 100) + "%")
                                      : (flight.hasWikiPack ? qsTr("Refit") : qsTr("Fit"))
                                active: root.buildRunning
                                activeColor: root.buildRunning ? theme.amber : theme.borderStrong
                                pillEnabled: root.inWikiMode && engine.connected && !root.buildRunning
                                tipHeading: qsTr("NATIVE C++/CUSOLVER WIKI PACK FIT")
                                tip: root.buildRunning
                                     ? String(root.autobraneJob.stage || qsTr("Building native XBRN v1 Autobrane pack…"))
                                     : (!root.inWikiMode
                                        ? qsTr("Refit rebuilds the 10k Wiki FHK pack. Switch to Wiki mode to enable Refit.")
                                        : qsTr("Extract FHK-10K concepts from %1 and fit a 256D Plato's Key XBRN v1 pack natively.").arg(root.displayName))
                                onClicked: engine.startAutobraneBuild(root.modelId, 10000, 256)
                            }

                            // Compact Monospace Subspace Telemetry Strip
                            Rectangle {
                                height: 24
                                width: kDimBadgeTxt.implicitWidth + 12
                                radius: 0
                                color: root.groundCol
                                border.width: 1
                                border.color: root.borderCol
                                Text {
                                    id: kDimBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.textPrimary
                                    text: flight.packKDim + "D"
                                }
                                HoverHandler { id: kDimHov }
                                StudioTip {
                                    visible: kDimHov.hovered
                                    heading: qsTr("BRANE SUBSPACE DIMENSIONALITY")
                                    text: qsTr("Active Plato's Key ridge-projected concept manifold (%1D).").arg(flight.packKDim)
                                }
                            }

                            Rectangle {
                                objectName: "oobThickPill"
                                height: 24
                                width: oobBadgeTxt.implicitWidth + 12
                                radius: 0
                                readonly property color oobCol: root.oobBadgeColor(flight.liveOutOfBrane)
                                readonly property bool thickActive: flight.displayMode === "thick"
                                color: thickActive ? Qt.rgba(oobCol.r, oobCol.g, oobCol.b, 0.22) : root.groundCol
                                border.width: 1
                                border.color: thickActive ? oobCol : root.borderCol
                                Text {
                                    id: oobBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: flight.liveOutOfBrane >= 0 || parent.thickActive
                                    color: flight.liveOutOfBrane >= 0 ? parent.oobCol : theme.textMuted
                                    text: flight.liveOutOfBrane >= 0
                                          ? ("OOB " + (flight.liveOutOfBrane * 100.0).toFixed(1) + "%")
                                          : "OOB —"
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: flight.displayMode = (flight.displayMode === "thick" ? "stack" : "thick")
                                }
                                HoverHandler { id: oobHov }
                                StudioTip {
                                    visible: oobHov.hovered
                                    heading: qsTr("OUT-OF-BRANE ENERGY (||h⊥|| / ||h||) · CLICK FOR THICK BRANE")
                                    text: qsTr("Residual hidden-state energy orthogonal to the %1D concept subspace. Click to open Thick Brane view and decompose OOB into +y (Xeno / Op Lift / Dense Bulk) vs. −y (Syntax / Machinery / Sinks).").arg(flight.packKDim)
                                }
                            }

                            AbPill {
                                visible: tools.in3D && !root.strandGridActive
                                text: flight.meanLayoutFidelity >= 0
                                      ? ("FID " + Math.round(flight.meanLayoutFidelity * 100.0) + "%")
                                      : "FID"
                                active: flight.showFidelityOverlay
                                activeColor: root.fidelityBadgeColor(flight.meanLayoutFidelity)
                                tipHeading: qsTr("15-NN LAYOUT FIDELITY")
                                tip: qsTr("Toggle 2.5D projection fidelity overlay (emerald = faithful local neighborhood, amber/crimson = distortion).")
                                onClicked: flight.showFidelityOverlay = !flight.showFidelityOverlay
                            }

                            AbPill {
                                visible: tools.in3D && !root.strandGridActive
                                text: flight.hasMatingHonesty && flight.meanMatingHonesty >= 0
                                      ? ("SHEAF " + Math.round(flight.meanMatingHonesty * 100.0) + "%")
                                      : "SHEAF"
                                active: flight.hasMatingHonesty && flight.showMatingOverlay
                                activeColor: flight.meanMatingHonesty >= 0.62 ? theme.emerald
                                             : (flight.meanMatingHonesty >= 0.45 ? theme.amber : theme.crimson)
                                tipHeading: qsTr("OPERATIONAL SHEAF MATING HONESTY")
                                tip: flight.hasMatingHonesty
                                     ? qsTr("Overlay label-free Mating Honesty terrain and 3D Sheaf Tear-Vector quivers (Ghost → Actual Node). Emerald = coherent operational mating; crimson fault basins + shear arrows = Potemkin fractures.")
                                     : qsTr("Open an Operational Sheafbrane pack (*-operational_*-autobrane.bin) to inspect Mating Honesty & Tear-Vector quivers.")
                                onClicked: {
                                    if (flight.hasMatingHonesty) {
                                        flight.showMatingOverlay = !flight.showMatingOverlay
                                    } else {
                                        filePicker.openFile(qsTr("Open Operational Sheafbrane Pack (.bin)"), "autobrane_pack_" + root.modelId)
                                    }
                                }
                            }

                            AbPill {
                                objectName: "controlBraneToggle"
                                visible: !root.strandGridActive
                                text: root.cbActive
                                      ? ("CB · " + root.cbGain.toFixed(2))
                                      : "CB"
                                active: root.controlBraneOpen || root.cbActive
                                activeColor: root.cbActive ? theme.emerald : theme.borderStrong
                                tipHeading: qsTr("CONTROL-BRANE OPERATOR")
                                tip: qsTr("Mount a state-dependent 256D Optimal-Transport Control-Brane (Brane-LoRA + drift gate), tune live gain α, and overlay its 3D flow-field quiver directly on the brane.")
                                onClicked: {
                                    root.controlBraneOpen = !root.controlBraneOpen
                                    if (root.controlBraneOpen) {
                                        root.simdBarOpen = false
                                        root.cbCandidates = engine.discoverControlBranes()
                                        if (engine.connected) engine.fetchControlBrane(root.modelId)
                                    }
                                }
                            }

                            AbPill {
                                id: saeLiveBtn
                                objectName: "saeLiveBtn"
                                visible: flight.hasSaeEncoder && !root.strandGridActive
                                text: flight.useLiveSae
                                      ? qsTr("SAE · k=%1").arg(flight.saeTopK)
                                      : qsTr("SAE Off")
                                active: flight.useLiveSae
                                activeColor: theme.emerald
                                tipHeading: qsTr("LIVE SPARSE TOP-K SAE ENCODER")
                                tip: flight.saeStatus.length > 0
                                     ? flight.saeStatus + qsTr(" · Click to toggle sparse Top-K SAE encoding vs dense cosine projection. Shift+Click any peak to steer/ablate its exact SAE decoder vector.")
                                     : qsTr("Toggle live Top-K sparse autoencoder encoding on the brane.")
                                onClicked: flight.useLiveSae = !flight.useLiveSae
                            }

                            AbPill {
                                id: simdFieldBtn
                                objectName: "superSelfieFieldBtn"
                                visible: tools.in3D && !root.strandGridActive
                                text: flight.superSelfieBusy
                                      ? qsTr("Scanning…")
                                      : (flight.superSelfieResults.length > 0
                                         ? qsTr("Scan · %1").arg(flight.superSelfieResults.length)
                                         : qsTr("Concept Scan"))
                                active: root.simdBarOpen || flight.superSelfieBusy || (flight.superSelfieResults.length > 0 && flight.showSuperSelfieLabels)
                                activeColor: theme.amber
                                pillEnabled: engine.connected && engine.activeModel === root.modelId && flight.loaded
                                tipHeading: qsTr("ATLAS-FREE CONCEPT SCAN")
                                tip: flight.superSelfieStatus.length > 0
                                     ? flight.superSelfieStatus + qsTr(" · Click to open Concept Scan bar.")
                                     : qsTr("Extract model-native concepts directly from active brane coordinates without relying on the 10K map.")
                                onClicked: {
                                    root.simdBarOpen = !root.simdBarOpen
                                    if (root.simdBarOpen) root.controlBraneOpen = false
                                }
                            }

                            Rectangle {
                                height: 24
                                width: Math.min(topHudFlow.width, pkBadgeTxt.implicitWidth + 14)
                                radius: 0
                                color: root.groundCol
                                border.width: 1
                                border.color: root.borderCol
                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: 2
                                    color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? theme.emerald : theme.amber
                                }
                                Text {
                                    id: pkBadgeTxt
                                    width: parent.width - 14
                                    elide: Text.ElideRight
                                    HoverHandler { id: fitHover }
                                    StudioTip {
                                        visible: fitHover.hovered
                                        heading: qsTr("CALIBRATION STATUS")
                                        text: pkBadgeTxt.text
                                    }
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.textPrimary
                                    text: flight.loaded
                                          ? (flight.isLiveFit
                                             ? ("LIVE · " + flight.probeCosSummary)
                                             : ("BOOT · " + flight.probeCosSummary))
                                          : (flight.hasPreviewSteps
                                             ? qsTr("Preview")
                                             : qsTr("Live · %1L").arg(flight.numTaps))
                                }
                            }

                            AbPill {
                                visible: flight.lockedPinCount > 0
                                text: String(flight.lockedPinCount) + " ×"
                                active: true
                                activeColor: theme.amber
                                tipHeading: qsTr("CLEAR LOCKED PINS")
                                tip: qsTr("%1 locked concept excitations/ablations active on every prompt — click to clear all.").arg(flight.lockedPinCount)
                                onClicked: flight.clearSculptPins()
                            }
                        }
                    }

                    // Inline Super-SelfIE SIMD Field Scan Sub-Bar (sharp 0px Studio design language)
                    Rectangle {
                        id: simdFieldBar
                        objectName: "simdFieldBar"
                        visible: root.simdBarOpen && tools.in3D && !root.strandGridActive
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.topMargin: 5
                        anchors.leftMargin: 8
                        anchors.rightMargin: 8
                        height: simdBarFlow.implicitHeight + 10
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.95)
                        border.width: 1
                        border.color: (flight.superSelfieResults.length > 0 || flight.superSelfieBusy) ? theme.amber : root.borderCol

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 2; color: theme.amber
                        }

                        Flow {
                            id: simdBarFlow
                            anchors.fill: parent
                            anchors.margins: 5
                            anchors.leftMargin: 8
                            spacing: 6

                            Text {
                                height: 24
                                verticalAlignment: Text.AlignVCenter
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: flight.superSelfieResults.length > 0 ? theme.amber : theme.textMuted
                                text: flight.superSelfieStatus.length > 0
                                      ? ("CONCEPT SCAN · " + flight.superSelfieStatus)
                                      : qsTr("CONCEPT SCAN · ATLAS-FREE EXTRACTION")
                            }

                            AbPill {
                                text: qsTr("Active Peak (64)")
                                activeColor: theme.amber
                                pillEnabled: !flight.superSelfieBusy
                                tipHeading: qsTr("EVERY-PEAK ACTIVE SCAN · 64 POSITIONS (~2.5 ms)")
                                tip: qsTr("Guarantees every prominent peak on the active thought mountain and ridges is detected and labeled, replacing 10K map labels.")
                                onClicked: flight.runSuperSelfieFieldScan("simd", 64, true)
                            }

                            AbPill {
                                text: qsTr("Whole Map (128)")
                                activeColor: theme.amber
                                pillEnabled: !flight.superSelfieBusy
                                tipHeading: qsTr("EVERY-PEAK WHOLE BRANE SCAN · 128 POSITIONS (~4 ms)")
                                tip: qsTr("Detects and labels every mountain peak across the entire 3D brane plus a uniform surface grid.")
                                onClicked: flight.runSuperSelfieFieldScan("simd", 128, false)
                            }

                            AbPill {
                                text: qsTr("Peak Phrases (32)")
                                activeColor: theme.cyan
                                pillEnabled: !flight.superSelfieBusy
                                tipHeading: qsTr("HYBRID PHRASE SCAN · ACTIVE PEAKS")
                                tip: qsTr("Deduplicates every active peak first, then decodes multi-word natural-language phrases on the top unique basins.")
                                onClicked: flight.runSuperSelfieFieldScan("hybrid", 32, true)
                            }

                            AbPill {
                                objectName: "flightClickMineBtn"
                                text: qsTr("Click-to-Mine")
                                active: flight.clickToMine
                                activeColor: theme.cyan
                                pillEnabled: engine.connected && engine.activeModel === root.modelId && flight.loaded
                                tipHeading: qsTr("INTERACTIVE 3D CLICK-TO-MINE")
                                tip: qsTr("Click any point or peak on the 3D Autobrane terrain to lift its exact coordinate, decode a model-native concept live, and pin it in cyan.")
                                onClicked: flight.clickToMine = !flight.clickToMine
                            }

                            AbPill {
                                visible: flight.superSelfieResults.length > 0
                                text: flight.showSuperSelfieLabels ? qsTr("Labels On") : qsTr("Labels Off")
                                active: flight.showSuperSelfieLabels
                                activeColor: theme.amber
                                onClicked: flight.showSuperSelfieLabels = !flight.showSuperSelfieLabels
                            }

                            AbPill {
                                visible: flight.superSelfieResults.length > 0
                                text: qsTr("Clear")
                                onClicked: flight.clearSuperSelfieField()
                            }

                            AbPill {
                                objectName: "mineNativeWeightsBtn"
                                text: engine.weightMineBusy ? qsTr("Mining Weights…") : qsTr("Mine Native Atlas (8K)")
                                active: engine.weightMineBusy
                                activeColor: theme.emerald
                                pillEnabled: !engine.weightMineBusy && engine.connected && engine.activeModel === root.modelId
                                tipHeading: qsTr("ZERO-CORPUS WEIGHT-SPACE CONCEPT MINER")
                                tip: qsTr("Extract 8,192 model-native concepts directly from MLP & MoE checkpoint weights (zero Wikipedia atlas), auto-label on GPU, and load immediately into 3D Autobrane & Mapper.")
                                onClicked: engine.mineNativeWeights(root.modelId, 8192, 256)
                            }
                        }
                    }

                    // Inline Control-Brane Mount, Live Gain & 3D Flow-Field Quiver Bar
                    Rectangle {
                        id: controlBraneBar
                        objectName: "controlBraneBar"
                        visible: root.controlBraneOpen && !root.strandGridActive
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.topMargin: 5
                        anchors.leftMargin: 8
                        anchors.rightMargin: 8
                        height: cbBarFlow.implicitHeight + 10
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.95)
                        border.width: 1
                        border.color: root.cbActive ? theme.emerald : root.borderCol

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 2; color: root.cbActive ? theme.emerald : theme.borderStrong
                        }

                        Flow {
                            id: cbBarFlow
                            anchors.fill: parent
                            anchors.margins: 5
                            anchors.leftMargin: 8
                            spacing: 6

                            Text {
                                height: 24
                                verticalAlignment: Text.AlignVCenter
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: root.cbActive ? theme.emerald : theme.textMuted
                                text: root.cbActive
                                      ? (String(root.cbState.name || flight.controlBraneName || "Control-Brane") +
                                         (flight.controlFlowArrowCount > 0 ? (" · " + flight.controlFlowArrowCount + " vec") : ""))
                                      : qsTr("CONTROL-BRANE · IDLE")
                            }

                            AbPill {
                                objectName: "controlBraneOpenFile"
                                text: qsTr("Mount")
                                tipHeading: qsTr("OPEN CONTROL-BRANE (.cbrane.json)")
                                tip: qsTr("Select a model-specific .cbrane.json or portable 256D Xenobrane Control-Brane file to mount live on GPU and display its 3D flow field.")
                                onClicked: filePicker.openFile(qsTr("Mount Control-Brane (.cbrane.json)"), "control_brane_" + root.modelId)
                            }

                            Repeater {
                                model: root.cbCandidates.slice(0, 4)
                                delegate: AbPill {
                                    required property var modelData
                                    text: String(modelData.name || "cbrane").slice(0, 22)
                                    active: (String(root.cbState.path || "") === String(modelData.path || "")) ||
                                            (flight.controlBraneName.length > 0 && String(modelData.name || "").indexOf(flight.controlBraneName) >= 0)
                                    activeColor: theme.emerald
                                    tipHeading: String(modelData.folder || "CONTROL-BRANE").toUpperCase()
                                    tip: qsTr("%1 (%2 KB) — click to mount live on %3.").arg(modelData.path).arg(Number(modelData.size_kb || 0).toFixed(0)).arg(root.displayName)
                                    onClicked: root.mountControlBranePath(String(modelData.path || ""))
                                }
                            }

                            Row {
                                spacing: 4
                                height: 24
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: theme.textMuted
                                    text: qsTr("α %1").arg(cbGainSlider.value.toFixed(2))
                                }
                                Slider {
                                    id: cbGainSlider
                                    objectName: "controlBraneGainSlider"
                                    anchors.verticalCenter: parent.verticalCenter
                                    width: 112
                                    height: 20
                                    from: 0.0
                                    to: 1.0
                                    stepSize: 0.05
                                    value: root.cbGain
                                    onMoved: {
                                        flight.controlFlowScale = value
                                        if (engine.connected && root.cbState.active) {
                                            engine.setControlBraneScale(root.modelId, value)
                                        }
                                    }
                                }
                            }

                            AbPill {
                                objectName: "controlBraneFlowToggle"
                                text: qsTr("Flow")
                                active: flight.showControlFlow
                                activeColor: theme.cyan
                                pillEnabled: flight.controlFlowArrowCount > 0 || flight.controlBraneName.length > 0
                                tipHeading: qsTr("3D FLOW-FIELD QUIVER OVERLAY")
                                tip: qsTr("Draw the Optimal-Transport Control-Brane vector field across the 3D brane (amber = drift-gate active correction basins, cyan = gentle guidance flow).")
                                onClicked: flight.showControlFlow = !flight.showControlFlow
                            }

                            AbPill {
                                objectName: "controlBraneClear"
                                visible: root.cbActive
                                text: "×"
                                active: true
                                activeColor: theme.amber
                                tipHeading: qsTr("UNMOUNT CONTROL-BRANE")
                                tip: qsTr("Clear the active Control-Brane from GPU and hide its 3D flow field.")
                                onClicked: {
                                    flight.clearControlBraneFlow()
                                    if (engine.connected) engine.clearControlBrane(root.modelId)
                                }
                            }
                        }
                    }

                    // Live Flight HUD Title Strip
                    Rectangle {
                        id: hudTitlePill
                        visible: tools.in3D && !root.strandGridActive
                        anchors.top: controlBraneBar.visible
                                     ? controlBraneBar.bottom
                                     : (simdFieldBar.visible ? simdFieldBar.bottom : topHud.bottom)
                        anchors.left: parent.left
                        anchors.topMargin: 6
                        anchors.leftMargin: 8
                        height: 22
                        width: Math.min(parent.width - 24, hudTitleTxt.implicitWidth + 14)
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
                        border.width: 1
                        border.color: root.borderCol

                        Text {
                            id: hudTitleTxt
                            anchors.centerIn: parent
                            width: parent.width - 10
                            elide: Text.ElideRight
                            font.family: "monospace"; font.pixelSize: 10
                            color: theme.textPrimary
                            text: flight.hudTitle
                        }
                    }

                    // Loom Single-Chain Lineage Strip
                    Rectangle {
                        id: loomChainBanner
                        objectName: "autobraneLoomChainBanner"
                        visible: flight.hasLoomChain && flight.displayMode !== "thick"
                        anchors.top: (tools.in3D && !root.strandGridActive) ? hudTitlePill.bottom : topHud.bottom
                        anchors.left: parent.left
                        anchors.topMargin: 5
                        anchors.leftMargin: 8
                        height: 24
                        width: Math.min(parent.width - 16, loomChainRow.implicitWidth + 12)
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                        border.width: 1
                        border.color: root.borderCol
                        clip: true

                        Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: root.accentCol }

                        Row {
                            id: loomChainRow
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.left: parent.left
                            anchors.leftMargin: 7
                            spacing: 4

                            Text {
                                text: "LOOM"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: theme.textMuted
                                anchors.verticalCenter: parent.verticalCenter
                            }

                            Repeater {
                                model: flight.loomChainSegments
                                delegate: Row {
                                    required property var modelData
                                    required property int index
                                    readonly property bool isActiveSeg: flight.activeLoomSegmentIdx === index
                                    readonly property color segCol: root.loomOpColor(modelData.op)
                                    spacing: 4
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        visible: index > 0
                                        text: "→"
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: theme.textMuted
                                        anchors.verticalCenter: parent.verticalCenter
                                    }

                                    Rectangle {
                                        height: 17
                                        width: segPillTxt.implicitWidth + 10
                                        radius: 0
                                        color: isActiveSeg ? theme.invertedBg : root.cellCol
                                        border.width: 1
                                        border.color: isActiveSeg ? theme.invertedBg : segCol
                                        anchors.verticalCenter: parent.verticalCenter

                                        Text {
                                            id: segPillTxt
                                            anchors.centerIn: parent
                                            text: {
                                                var nid = String(modelData.node_id || "")
                                                var tag = root.loomOpTag(modelData.op)
                                                var sp = Number(modelData.start_pos || 0)
                                                var ep = Number(modelData.end_pos || 0)
                                                var span = ep >= sp ? (" t" + sp + "–" + ep) : (" @t" + sp)
                                                return (nid === "root" ? "n0" : (nid + " " + tag)) + span
                                            }
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: isActiveSeg
                                            color: isActiveSeg ? theme.invertedFg : theme.textPrimary
                                        }

                                        MouseArea {
                                            id: segMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                var sp = Number(modelData.start_pos || 0)
                                                flight.jumpToToken(sp)
                                                if (tokenRibbon.count > 0) {
                                                    var baseIdx = Math.max(0, flight.tokenCount - tokenRibbon.count)
                                                    var lIdx = Math.max(0, Math.min(tokenRibbon.count - 1, sp - baseIdx))
                                                    tokenRibbon.positionViewAtIndex(lIdx, ListView.Center)
                                                }
                                            }
                                        }

                                        StudioTip {
                                            visible: segMa.containsMouse
                                            stripeColor: segCol
                                            heading: String(modelData.node_id || "").toUpperCase()
                                            text: {
                                                var lbl = String(modelData.label || "")
                                                var ppl = Number(modelData.mean_perplexity || 0)
                                                return qsTr("%1 · Click to jump to token %2%3")
                                                    .arg(lbl.length > 0 ? lbl : root.loomOpTag(modelData.op))
                                                    .arg(Number(modelData.start_pos || 0))
                                                    .arg(ppl > 0 ? (" · PPL " + ppl.toFixed(1)) : "")
                                            }
                                        }
                                    }
                                }
                            }

                            StudioButton {
                                compact: true; implicitHeight: 17
                                text: "← Loom"
                                onClicked: root.returnToLoomRequested()
                            }

                            StudioButton {
                                compact: true; quiet: true; implicitHeight: 17; implicitWidth: 17
                                iconName: "ic_close"; iconSize: 10
                                onClicked: flight.clearLoomChain()
                            }
                        }
                    }

                    // Thought Chain 3D Causal Arc Overlay Banner
                    Rectangle {
                        id: causalOverlayBanner
                        objectName: "autobraneCausalOverlayBanner"
                        visible: flight.hasCausalOverlay
                        anchors.top: loomChainBanner.visible
                                     ? loomChainBanner.bottom
                                     : (hudTitlePill.visible ? hudTitlePill.bottom : topHud.bottom)
                        anchors.left: parent.left
                        anchors.topMargin: 5
                        anchors.leftMargin: 8
                        height: 24
                        width: Math.min(parent.width - 16, causalOverlayRow.implicitWidth + 14)
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                        border.width: 1
                        border.color: root.borderCol
                        clip: true

                        Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: theme.amber }

                        Row {
                            id: causalOverlayRow
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.left: parent.left
                            anchors.leftMargin: 7
                            spacing: 6

                            Text {
                                text: qsTr("CAUSAL · %1 · %2E")
                                          .arg(flight.causalOverlaySummary.length > 0 ? flight.causalOverlaySummary : "ON")
                                          .arg(flight.causalEdgeCount)
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: theme.textPrimary
                                anchors.verticalCenter: parent.verticalCenter
                            }

                            StudioButton {
                                compact: true; implicitHeight: 17
                                text: "← Chain"
                                onClicked: root.returnToLensRequested()
                            }

                            StudioButton {
                                compact: true; quiet: true; implicitHeight: 17; implicitWidth: 17
                                iconName: "ic_close"; iconSize: 10
                                onClicked: flight.clearThoughtChainOverlay()
                            }
                        }
                    }

                    // Bottom-Left Floating Cortical Stack Legend Card
                    Rectangle {
                        visible: tools.in3D && tools.showLegend
                        anchors.left: parent.left
                        anchors.bottom: parent.bottom
                        anchors.margins: 8
                        width: legendCol.implicitWidth + 16
                        height: legendCol.implicitHeight + 12
                        radius: 0
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: legendCol
                            anchors.centerIn: parent
                            spacing: 3

                            RowLayout {
                                visible: flight.showMatingOverlay
                                spacing: 6
                                Rectangle {
                                    width: 18; height: 4; radius: 0
                                    gradient: Gradient {
                                        orientation: Gradient.Horizontal
                                        GradientStop { position: 0.0; color: theme.crimson }
                                        GradientStop { position: 0.45; color: theme.amber }
                                        GradientStop { position: 1.0; color: theme.emerald }
                                    }
                                }
                                Text { text: qsTr("Sheaf Mating: crimson tear = Potemkin · emerald = coherent"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                            }
                            RowLayout {
                                visible: flight.showFidelityOverlay
                                spacing: 6
                                Rectangle {
                                    width: 18; height: 4; radius: 0
                                    gradient: Gradient {
                                        orientation: Gradient.Horizontal
                                        GradientStop { position: 0.0; color: theme.crimson }
                                        GradientStop { position: 0.45; color: theme.amber }
                                        GradientStop { position: 1.0; color: theme.emerald }
                                    }
                                }
                                Text { text: qsTr("15-NN Fidelity: <10% distorted · ≥30% faithful"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                            }
                            RowLayout {
                                visible: !flight.showFidelityOverlay && !flight.showMatingOverlay
                                spacing: 6
                                Rectangle { width: 16; height: 2; color: theme.textPrimary }
                                Text { text: qsTr("Active Wireframe Brane"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 16; height: 1; color: theme.textMuted }
                                Text { text: qsTr("±1 Depth Ghost Planes"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            }
                            RowLayout {
                                spacing: 6
                                Row {
                                    spacing: 2
                                    Rectangle { width: 7; height: 2; color: theme.amber }
                                    Rectangle { width: 7; height: 2; color: theme.cyan }
                                }
                                Text { text: qsTr("+Excite / −Ablate · ξ Emerald"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                            }
                            Text {
                                text: qsTr("Scroll: Depth · Shift+Click: +Pin · Alt+Click: SelfIE")
                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            }
                        }
                    }

                    // Bottom-Right Floating Hover Concept Callout
                    Rectangle {
                        visible: tools.in3D && flight.hoverText.length > 0
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.margins: 8
                        height: 24
                        width: Math.min(parent.width - 280, hovTxt.implicitWidth + 16)
                        radius: 0
                        color: theme.tooltipBg
                        border.width: 1
                        border.color: theme.tooltipBorder
                        Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: theme.amber }
                        Text {
                            id: hovTxt
                            anchors.centerIn: parent
                            width: parent.width - 12
                            elide: Text.ElideRight
                            text: flight.hoverText
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: theme.tooltipFg
                        }
                    }
                }
            }

            // ── Bottom Interactive Token Ribbon & Flight Playback Deck (height: 62) ──────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 62
                color: root.panelCol
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8; anchors.rightMargin: 8
                    anchors.topMargin: 4; anchors.bottomMargin: 4
                    spacing: 4

                    ListView {
                        id: tokenRibbon
                        Layout.fillWidth: true
                        Layout.preferredHeight: 22
                        orientation: ListView.Horizontal
                        clip: true
                        spacing: 3
                        model: flight.flightTokens

                        onCountChanged: {
                            if (flight.liveFollow && count > 0)
                                positionViewAtEnd()
                        }

                        Connections {
                            target: flight
                            function onFlightChanged() {
                                if (flight.playingFlight && tokenRibbon.count > 0) {
                                    var baseIdx = Math.max(0, flight.tokenCount - tokenRibbon.count)
                                    var listIdx = Math.max(0, Math.min(tokenRibbon.count - 1, Math.round(flight.playT) - baseIdx))
                                    tokenRibbon.positionViewAtIndex(listIdx, ListView.Contain)
                                }
                            }
                        }

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool isCur: Math.round(flight.playT) === modelData.idx
                            readonly property bool isSegStart: Boolean(modelData.segStart)
                            readonly property color segCol: root.loomOpColor(modelData.segOp)
                            height: 20
                            width: Math.max(20, tChipLbl.implicitWidth + (isSegStart ? 14 : 10))
                            radius: 0
                            color: isCur ? theme.invertedBg : root.groundCol
                            border.width: 1
                            border.color: isCur ? theme.invertedBg : (isSegStart ? segCol : root.borderCol)

                            Rectangle {
                                visible: isSegStart || (!isCur && modelData.thinking)
                                anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right
                                height: 2
                                color: isSegStart ? segCol : theme.amber
                            }

                            Text {
                                id: tChipLbl
                                anchors.centerIn: parent
                                text: modelData.tok
                                font.family: "monospace"; font.pixelSize: 11; font.bold: isCur || isSegStart
                                color: isCur ? theme.invertedFg : theme.textPrimary
                            }
                            MouseArea {
                                id: tokChipMa
                                anchors.fill: parent; hoverEnabled: isSegStart; cursorShape: Qt.PointingHandCursor
                                onClicked: flight.jumpToToken(modelData.idx)
                            }
                            StudioTip {
                                visible: isSegStart && tokChipMa.containsMouse
                                stripeColor: segCol
                                heading: qsTr("BRANCH BOUNDARY")
                                text: qsTr("%1 · %2").arg(String(modelData.segNodeId || "")).arg(String(modelData.segLabel || root.loomOpTag(modelData.segOp)))
                            }
                        }

                        Text {
                            anchors.centerIn: parent
                            visible: flight.tokenCount === 0
                            text: qsTr("Send any prompt to stream live cortical activation flight.")
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 5

                        AbPill {
                            iconName: flight.playingFlight ? "ic_pause" : "ic_play"
                            active: flight.playingFlight
                            pillEnabled: flight.tokenCount > 1
                            tipHeading: qsTr("PLAY / PAUSE")
                            tip: qsTr("Animate token-by-token progression along the activation trajectory.")
                            onClicked: flight.togglePlayFlight()
                        }
                        AbPill {
                            visible: tools.in3D
                            iconName: "ic_spin"
                            active: flight.playingOrbit
                            pillEnabled: flight.tokenCount > 0 && flight.numTaps > 1
                            tipHeading: qsTr("ORBIT STACK")
                            tip: qsTr("Continuously orbit camera azimuth around the 3D cortical stack.")
                            onClicked: flight.togglePlayOrbit()
                        }
                        AbPill {
                            text: "Live"
                            active: flight.liveFollow
                            activeColor: theme.emerald
                            tipHeading: qsTr("LIVE TAP FOLLOW")
                            tip: flight.hasPreviewSteps
                                 ? qsTr("Sync latest live generation taps from %1 and lock to live token stream.").arg(root.displayName)
                                 : qsTr("Automatically follow newest incoming residual tap tokens.")
                            onClicked: {
                                if (flight.hasPreviewSteps || flight.tokenCount === 0) {
                                    flight.liveFollow = true
                                    engine.replayLiveTaps(root.modelId, true)
                                } else if (!flight.liveFollow) {
                                    flight.liveFollow = true
                                    if (engine.activeModel === root.modelId && flight.tokenCount <= 1 && engine.tapRecordedPackets > 0)
                                        engine.replayLiveTaps(root.modelId, false)
                                } else {
                                    flight.liveFollow = false
                                }
                            }
                        }

                        StudioSlider {
                            Layout.fillWidth: true
                            from: 0
                            to: Math.max(1, flight.tokenCount - 1)
                            value: flight.playT
                            enabled: flight.tokenCount > 1
                            onMoved: {
                                flight.liveFollow = false
                                flight.playT = value
                            }
                        }

                        Text {
                            Layout.maximumWidth: Math.max(82, root.width - (tools.showInspector ? 960 : 620))
                            elide: Text.ElideMiddle
                            text: flight.stepLabel
                            HoverHandler { id: stepHover }
                            StudioTip { visible: stepHover.hovered && flight.stepLabel.length > 0; text: flight.stepLabel }
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: theme.textPrimary
                        }

                        Rectangle { width: 1; height: 18; color: root.borderCol }

                        AbPill {
                            text: flight.sculptMode === "impulse" ? qsTr("Impulse") : qsTr("Hold")
                            active: true
                            tipHeading: qsTr("BRANCH STEERING MODE")
                            tip: qsTr("HOLD keeps sculpted activations sustained across the entire forked answer; IMPULSE injects only at the paused token.")
                            onClicked: flight.sculptMode = (flight.sculptMode === "impulse" ? "sustained" : "impulse")
                        }

                        AbPill {
                            iconName: "ic_branch"
                            active: flight.branchBusy || flight.sculptPins.length > 0
                            activeColor: theme.emerald
                            pillEnabled: flight.tokenCount > 0 && engine.connected && engine.isModelLoaded(root.modelId) && !flight.branchBusy
                            tipHeading: qsTr("COUNTERFACTUAL BRANCH")
                            tip: qsTr("Branch generation from the paused token using active sculpt pins (keeps original trajectory as ghost trail).")
                            onClicked: flight.runBranchFromCurrentToken()
                        }

                        AbPill {
                            visible: flight.hasGhostFork
                            text: qsTr("Unfork")
                            onClicked: flight.clearGhostFork()
                        }

                        AbPill {
                            iconName: "ic_close"
                            pillEnabled: flight.tokenCount > 0
                            tipHeading: qsTr("CLEAR FLIGHT")
                            tip: qsTr("Clear recorded flight trajectory and token ribbon.")
                            onClicked: flight.clearFlight()
                        }
                    }
                }
            }
        }


        SelfiePanel { surface: flight; workspace: root }

        Connections {
            target: flight
            function onPresentationChanged() {
                if (flight.probing) tools.showInspector = true
            }
        }

        // Scrollable minimal flight inspector
        Rectangle {
            visible: tools.showInspector && !flight.probing && flight.displayMode !== "concept" && flight.displayMode !== "thick" && flight.displayMode !== "attractor"
            Layout.preferredWidth: root.width < 1120 ? 290 : 326
            Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: root.borderCol }

            RowLayout {
                id: modes
                anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                height: 34; spacing: 0
                StudioTab {
                    objectName: "showInspector"
                    Layout.fillWidth: true; Layout.fillHeight: true
                    text: qsTr("Inspect"); selected: root.sidebarMode === 0
                    tipHeading: qsTr("CORTICAL INSPECTOR")
                    tip: qsTr("Display toggles, optics sliders, sculpt pins, and live concept alignments.")
                    onClicked: root.sidebarMode = 0
                }
                StudioTab {
                    objectName: "showLibrary"
                    Layout.fillWidth: true; Layout.fillHeight: true
                    text: qsTr("Atoms"); selected: root.sidebarMode === 1
                    tipHeading: qsTr("LIVING REPRESENTATIONS (ξ ATOMS)")
                    tip: qsTr("Discover, falsify, and causally verify non-verbal ξ atoms outside the 10k lexical bank.")
                    onClicked: root.sidebarMode = 1
                }
            }
            Rectangle { anchors.top: modes.bottom; width: parent.width; height: 1; color: root.borderCol }

            Flickable {
                id: rail
                visible: root.sidebarMode === 0
                anchors.topMargin: 35
                anchors.fill: parent
                clip: true
                contentWidth: width
                contentHeight: Math.max(height, (displayCard.visible ? displayCard.implicitHeight : 0) + pinCard.implicitHeight + 236)
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}
                ColumnLayout {
                    x: 8; y: 8
                    width: rail.width - 16
                    height: rail.contentHeight - 16
                    spacing: 8

                    // Pure-Icon Display Matrix + Collapsible Hairline Sliders
                    Rectangle {
                        Layout.fillWidth: true
                        id: displayCard
                        implicitHeight: opticsCol.implicitHeight + 10
                        radius: 0
                        color: root.panelCol
                        border.width: 0

                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                        ColumnLayout {
                            id: opticsCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 4
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                Flow {
                                    Layout.fillWidth: true; spacing: 3
                                    AbPill { visible: tools.in3D; iconName: "ic_ghosts"; active: flight.showAdjGhosts; tipHeading: qsTr("GHOST LAYERS (±1 DEPTH)"); tip: qsTr("Render adjacent upper and lower cortical wireframe planes to reveal vertical concept drift."); onClicked: flight.showAdjGhosts = !flight.showAdjGhosts }
                                    AbPill { visible: tools.in3D; iconName: "ic_canopy"; active: flight.showWire; tipHeading: qsTr("CANOPY WIREFRAME"); tip: qsTr("Overlay the high-contrast cortical canopy wireframe mesh."); onClicked: flight.showWire = !flight.showWire }
                                    AbPill { visible: tools.in3D; iconName: "ic_ribbon"; active: flight.showRibbon; tipHeading: qsTr("FLIGHT RIBBON"); tip: qsTr("Trace token-to-token peak trajectory across the active surface."); onClicked: flight.showRibbon = !flight.showRibbon }
                                    AbPill { visible: tools.in3D; iconName: "ic_pillar"; active: flight.showOrbit; tipHeading: qsTr("DEPTH PILLAR"); tip: qsTr("Connect peak coordinates vertically across all depth layers."); onClicked: flight.showOrbit = !flight.showOrbit }
                                    AbPill { iconName: "ic_selfie"; active: flight.selfIeEnabled; activeColor: theme.amber; tipHeading: qsTr("LIVE SELFIE DECODE"); tip: qsTr("Interpret dominant residual peaks via Patchscopes / SelfIE."); onClicked: flight.selfIeEnabled = !flight.selfIeEnabled }
                                    AbPill { visible: tools.in3D; iconName: "ic_peaks"; active: flight.showPeakLabels; tipHeading: qsTr("PEAK CALLOUTS"); tip: qsTr("Show text annotations on leading activation peaks."); onClicked: flight.showPeakLabels = !flight.showPeakLabels }
                                    AbPill { visible: tools.in3D; iconName: "ic_domains"; active: flight.showDomainLabels; tipHeading: qsTr("DOMAIN SECTORS"); tip: qsTr("Label semantic knowledge regions along the atlas floor."); onClicked: flight.showDomainLabels = !flight.showDomainLabels }
                                    AbPill { visible: tools.in3D; iconName: "ic_spin"; active: flight.autoSpin; tipHeading: qsTr("AUTO-SPIN"); tip: qsTr("Continuously rotate the 3D manifold."); onClicked: flight.autoSpin = !flight.autoSpin }
                                    AbPill { iconName: "ic_loop"; active: flight.loopPlayback; tipHeading: qsTr("LOOP PLAYBACK"); tip: qsTr("Loop flight playback continuously."); onClicked: flight.loopPlayback = !flight.loopPlayback }
                                }
                                StudioButton {
                                    objectName: "adjustOptics"
                                    iconName: "ic_sliders"
                                    compact: true
                                    active: root.opticsExpanded
                                    tipHeading: qsTr("OPTICS SLIDERS")
                                    tip: qsTr("Adjust layer gap, EMA, brane motion smoothing, playback speed, terrain sharpness, and wire weight.")
                                    onClicked: root.opticsExpanded = !root.opticsExpanded
                                }
                            }

                            ColumnLayout {
                                visible: root.opticsExpanded
                                Layout.fillWidth: true; spacing: 3
                                RowLayout {
                                    visible: tools.in3D
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("Gap"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { Layout.fillWidth: true; from: 0.08; to: 0.72; stepSize: 0.02; value: flight.stackGap; onMoved: flight.stackGap = value }
                                    Text { text: flight.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("EMA"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { Layout.fillWidth: true; from: 0.0; to: 0.85; stepSize: 0.05; value: flight.emaBeta; onMoved: flight.emaBeta = value }
                                    Text { text: flight.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("Smooth"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { objectName: "smoothSlider"; Layout.fillWidth: true; from: 0.0; to: 1.0; stepSize: 0.05; value: flight.temporalSmoothing; onMoved: flight.temporalSmoothing = value }
                                    Text { text: flight.temporalSmoothing.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("Speed"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { Layout.fillWidth: true; from: 0.2; to: 3.5; stepSize: 0.1; value: flight.flightSpeed; onMoved: flight.flightSpeed = value }
                                    Text { text: flight.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    visible: tools.terrain
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("Sharp"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { Layout.fillWidth: true; from: 3.0; to: 24.0; stepSize: 0.5; value: flight.fmriSharpness; onMoved: flight.fmriSharpness = value }
                                    Text { text: flight.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    visible: tools.in3D
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("Wire"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                    StudioSlider { Layout.fillWidth: true; from: 0.3; to: 3.5; stepSize: 0.1; value: flight.wireBoldness; onMoved: flight.wireBoldness = value }
                                    Text { text: flight.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                }
                            }
                        }
                    }

                    // Minimal Search + Symbol-Driven Sculpt Pins
                    Rectangle {
                        Layout.fillWidth: true
                        id: pinCard
                        implicitHeight: searchCol.implicitHeight + 10
                        radius: 0
                        color: root.panelCol
                        border.width: 0

                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                        ColumnLayout {
                            id: searchCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 4
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                Rectangle {
                                    Layout.fillWidth: true
                                    height: 24; radius: 0
                                    color: root.cellCol
                                    border.width: 1
                                    border.color: searchField.activeFocus ? theme.borderStrong : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 4; spacing: 5
                                        Image {
                                            width: 12; height: 12; sourceSize: Qt.size(24, 24)
                                            source: theme.iconUrl("ic_search", theme.textMuted)
                                        }
                                        TextInput {
                                            id: searchField
                                            Layout.fillWidth: true; Layout.fillHeight: true
                                            verticalAlignment: Text.AlignVCenter
                                            font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; clip: true
                                            selectByMouse: true
                                            text: flight.searchQuery
                                            onTextEdited: flight.searchQuery = text
                                            onAccepted: {
                                                if (text.trim().length > 0) {
                                                    if (engine.connected && engine.isModelLoaded(root.modelId))
                                                        flight.extractConceptQuery(text)
                                                    else if (flight.searchResults.length > 0)
                                                        flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0)
                                                }
                                            }
                                        }
                                    }
                                    HoverHandler { id: abSrchHov }
                                    StudioTip {
                                        visible: abSrchHov.hovered && !searchField.activeFocus
                                        heading: qsTr("SCULPT SEARCH // %1 CONCEPTS").arg(flight.conceptCount > 0 ? root.formatCount(flight.conceptCount) : "64")
                                        text: qsTr("Search atlas concepts or press Enter to extract any phrase into a live sculpt pin.")
                                    }
                                }
                                AbPill {
                                    iconName: flight.extractBusy ? "ic_spin" : "ic_plus"
                                    active: flight.extractBusy || searchField.text.trim().length > 0
                                    pillEnabled: searchField.text.trim().length > 0 && !flight.extractBusy
                                    tipHeading: qsTr("EXTRACT SCULPT PIN")
                                    tip: qsTr("Extract phrase direction and pin onto the 256D manifold.")
                                    onClicked: {
                                        if (engine.connected && engine.isModelLoaded(root.modelId))
                                            flight.extractConceptQuery(searchField.text)
                                        else if (flight.searchResults.length > 0)
                                            flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0)
                                    }
                                }
                                AbPill {
                                    iconName: "ic_close"
                                    visible: flight.searchQuery.length > 0 || flight.pinnedConceptId >= 0 || flight.extractedMatches.length > 0 || flight.sculptPins.length > 0
                                    tipHeading: qsTr("CLEAR SEARCH / PINS")
                                    tip: qsTr("Clear search query or remove all active sculpt pins.")
                                    onClicked: {
                                        if (searchField.text.length > 0 || flight.extractedMatches.length > 0) {
                                            searchField.text = ""; flight.clearSearch()
                                        } else {
                                            flight.clearSculptPins()
                                        }
                                    }
                                }
                            }

                            // Extracted Matches List
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.extractedMatches.length > 0
                                Layout.preferredHeight: Math.min(82, flight.extractedMatches.length * 22)
                                clip: true; spacing: 2
                                model: flight.extractedMatches
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isExact: !!modelData.isExtracted
                                    width: ListView.view.width; height: 20; radius: 0
                                    color: root.groundCol
                                    border.width: 1; border.color: isExact ? theme.emerald : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: modelData.name; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: isExact ? "EXACT" : ((Number(modelData.cos) >= 0 ? "+" : "") + Number(modelData.cos).toFixed(2)); font.family: "monospace"; font.pixelSize: 10; color: isExact ? theme.emerald : theme.textMuted }
                                        StudioButton { text: "+"; compact: true; implicitWidth: 18; implicitHeight: 16; onClicked: isExact ? flight.addSculptPinFromExtracted(1.0) : flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                    }
                                }
                            }

                            // Substring Atlas Search Results
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.extractedMatches.length === 0 && flight.searchResults.length > 0
                                Layout.preferredHeight: Math.min(82, flight.searchResults.length * 22)
                                clip: true; spacing: 2
                                model: flight.searchResults
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isPinned: flight.pinnedConceptId === modelData.id
                                    width: ListView.view.width; height: 20; radius: 0
                                    color: isPinned ? theme.hover : root.groundCol
                                    border.width: 1; border.color: isPinned ? theme.borderStrong : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: modelData.name; font.family: "monospace"; font.pixelSize: 11; font.bold: isPinned; color: theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: modelData.domain || ""; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; elide: Text.ElideRight; Layout.maximumWidth: 68 }
                                        StudioButton { text: "+"; compact: true; implicitWidth: 18; implicitHeight: 16; onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; anchors.rightMargin: 22; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                        onEntered: flight.hoveredConceptId = modelData.id
                                        onExited: if (flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                        onClicked: flight.pinnedConceptId = modelData.id
                                    }
                                }
                            }

                            // Active 3D Sculpt Pin Handles (symbol-only locate/lock/delete + hairline needle slider)
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.sculptPins.length > 0
                                Layout.preferredHeight: Math.min(162, flight.sculptPins.length * 48)
                                clip: true; spacing: 4
                                model: flight.sculptPins
                                delegate: Rectangle {
                                    required property var modelData
                                    property real liveStr: Number(modelData.strength)
                                    readonly property bool isPos: liveStr > 0.04
                                    readonly property bool isNeg: liveStr < -0.04
                                    readonly property bool isLocked: !!modelData.locked
                                    readonly property bool fromXeno: (modelData.origin || "local").indexOf("xenobrane:") === 0
                                    readonly property color pinCol: isPos ? theme.amber : (isNeg ? theme.cyan : theme.textMuted)

                                    width: ListView.view.width; height: 44; radius: 0
                                    color: root.groundCol
                                    border.width: 1
                                    border.color: isLocked ? theme.borderStrong : root.borderCol

                                    Rectangle {
                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                        width: 2; color: pinCol
                                    }

                                    Connections {
                                        target: flight
                                        function onSculptPinStrengthChanged(pinId, strength) {
                                            if (pinId === modelData.id && !pinSlider.pressed)
                                                liveStr = strength
                                        }
                                    }

                                    ColumnLayout {
                                        anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 4
                                        anchors.topMargin: 2; anchors.bottomMargin: 2; spacing: 1

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 3
                                            Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: pinCol }
                                            Text { Layout.fillWidth: true; text: modelData.label; font.pixelSize: 11; font.weight: Font.DemiBold; color: theme.textPrimary; elide: Text.ElideRight }
                                            Rectangle {
                                                visible: fromXeno
                                                height: 15; width: origLbl.implicitWidth + 6; radius: 0
                                                color: "transparent"; border.width: 1; border.color: theme.amber
                                                HoverHandler { id: originHover }
                                                StudioTip { visible: originHover.hovered; stripeColor: theme.amber; heading: qsTr("PORTED FROM XENOBRANE"); text: String(modelData.origin || "") }
                                                Text { id: origLbl; anchors.centerIn: parent; text: "X"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.amber }
                                            }
                                            Text { text: (liveStr >= 0 ? "+" : "") + liveStr.toFixed(1); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                            StudioButton { iconName: "ic_locate"; compact: true; quiet: true; implicitWidth: 20; implicitHeight: 20; tipHeading: qsTr("LOCATE PIN"); tip: qsTr("Focus camera on %1.").arg(modelData.label); onClicked: flight.locateSculptPin(modelData.id) }
                                            StudioButton { iconName: isLocked ? "ic_lock" : "ic_unlock"; compact: true; quiet: !isLocked; active: isLocked; accent: pinCol; implicitWidth: 20; implicitHeight: 20; tipHeading: isLocked ? qsTr("LOCKED STEERING PIN") : qsTr("UNLOCKED PREVIEW PIN"); tip: qsTr("Lock pin to apply live hidden-state steering on every forward pass."); onClicked: flight.toggleSculptPinLock(modelData.id) }
                                            StudioButton { iconName: "ic_close"; compact: true; quiet: true; implicitWidth: 20; implicitHeight: 20; tip: qsTr("Remove sculpt pin"); onClicked: flight.removeSculptPin(modelData.id) }
                                        }

                                        StudioSlider {
                                            id: pinSlider
                                            Layout.fillWidth: true; implicitHeight: 14
                                            from: -1.8; to: 2.0; stepSize: 0.1; value: liveStr
                                            activeColor: pinCol
                                            onMoved: { liveStr = value; flight.setSculptPinStrength(modelData.id, value, false) }
                                            onPressedChanged: { if (!pressed) flight.setSculptPinStrength(modelData.id, liveStr, true) }
                                        }
                                    }
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                visible: flight.sculptStatus.length > 0
                                text: flight.sculptStatus
                                font.family: "monospace"; font.pixelSize: 10; color: theme.emerald
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // Unlabeled, unnumbered concept alignment rows (details live in ConceptRow hover tooltip!)
                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true

                        ListView {
                            anchors.fill: parent
                            anchors.leftMargin: 2; anchors.rightMargin: 2
                            clip: true
                            spacing: 1
                            model: flight.topConcepts

                            delegate: ConceptRow {
                                surface: flight
                                accent: root.accentCol
                                depthContext: root.layerLabelAt(Math.round(flight.depthT))
                                onAddPin: flight.addSculptPinFromConcept(modelData.id, 1.0)
                            }

                            Text {
                                anchors.centerIn: parent; width: parent.width - 16
                                visible: flight.topConcepts.length === 0
                                horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                text: qsTr("Waiting for live tap stream…")
                            }
                        }
                    }
                }
            }
            Item {
                visible: root.sidebarMode === 1
                anchors.fill: parent
                anchors.margins: 8
                anchors.topMargin: 40
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 7

                    // Card A: NATIVE R^H ENERGY DECOMPOSITION & UNCHARTED POOL
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: decompCol.implicitHeight + 14
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: decompCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text {
                                    text: qsTr("REPRESENTATIONS · R^H SPLIT")
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: root.accentCol
                                }
                                Item { Layout.fillWidth: true }
                                Rectangle {
                                    height: 16; width: poolBadgeLbl.implicitWidth + 10; radius: 0
                                    color: root.conceptPoolSize > 0
                                           ? Qt.rgba(0.96, 0.62, 0.04, 0.20)
                                           : root.groundCol
                                    border.width: 1
                                    border.color: root.conceptPoolSize > 0 ? "#F59E0B" : root.borderCol
                                    Text {
                                        id: poolBadgeLbl; anchors.centerIn: parent
                                        text: qsTr("POOL: %1").arg(root.conceptPoolSize)
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                        color: root.conceptPoolSize > 0 ? "#FDE68A" : theme.textMuted
                                    }
                                }
                                AbPill {
                                    text: qsTr("SYNC")
                                    pillEnabled: engine.connected
                                    tip: qsTr("Refresh Representations for %1").arg(root.displayName)
                                    onClicked: engine.fetchConceptLibrary(root.modelId)
                                }
                            }

                            // 4-Segment Energy Decomposition Bar: Verbal | Sink | Known | Unexplained
                            Rectangle {
                                Layout.fillWidth: true
                                height: 10
                                radius: 0
                                color: root.groundCol
                                border.width: 1; border.color: root.borderCol
                                clip: true

                                Row {
                                    anchors.fill: parent; anchors.margins: 1
                                    visible: root.hasDecompShares
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompVerbal / root.decompSum)
                                        color: theme.cyan
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompSink / root.decompSum)
                                        color: theme.textMuted
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompKnown / root.decompSum)
                                        color: theme.emerald
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: Math.max(0, parent.width - (parent.width * ((root.decompVerbal + root.decompSink + root.decompKnown) / root.decompSum)))
                                        color: theme.amber
                                    }
                                }

                                Text {
                                    anchors.centerIn: parent
                                    visible: !root.hasDecompShares
                                    text: qsTr("Decompose a prompt to inspect R^H energy shares")
                                    font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted
                                }
                            }

                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 8; rowSpacing: 2

                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 0; color: theme.cyan; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Verbal %1%").arg((root.decompVerbal * 100.0).toFixed(1))
                                              : qsTr("Verbal —")
                                        font.family: "monospace"; font.pixelSize: 8; color: theme.cyan
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 0; color: theme.textMuted; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Sink %1%").arg((root.decompSink * 100.0).toFixed(1))
                                              : qsTr("Sink —")
                                        font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 0; color: theme.emerald; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Known ξ %1%").arg((root.decompKnown * 100.0).toFixed(1))
                                              : qsTr("Known ξ —")
                                        font.family: "monospace"; font.pixelSize: 8; color: theme.emerald
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 0; color: theme.amber; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Unexplained %1%").arg((root.decompUnexplained * 100.0).toFixed(1))
                                              : qsTr("Unexplained —")
                                        font.family: "monospace"; font.pixelSize: 8; color: "#FCD34D"
                                    }
                                }
                            }
                        }
                    }

                    // Card B: DECOMPOSE / HARVEST / AUTOINTERP FALSIFICATION CONTROLS
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: libCtrlCol.implicitHeight + 14
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: engine.conceptLibraryBusy ? root.accentCol : root.borderCol

                        ColumnLayout {
                            id: libCtrlCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            TextField {
                                id: libPromptField
                                Layout.fillWidth: true
                                height: 26; implicitHeight: 26
                                topPadding: 2; bottomPadding: 2; leftPadding: 6; rightPadding: 6
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                placeholderText: qsTr("Prompt to decompose & harvest / test knockout…")
                                onAccepted: {
                                    if (text.trim().length > 0 && engine.connected && !engine.conceptLibraryBusy)
                                        engine.decomposeConceptPrompt(root.modelId, text.trim(), true)
                                }
                                background: Rectangle {
                                    radius: 0; color: root.groundCol
                                    border.width: 1; border.color: libPromptField.activeFocus ? root.accentCol : root.borderCol
                                }
                            }

                            AbPill {
                                Layout.fillWidth: true
                                text: engine.conceptLibraryBusy ? qsTr("WORKING…") : qsTr("DECOMPOSE & HARVEST")
                                active: !engine.conceptLibraryBusy && libPromptField.text.trim().length > 0
                                activeColor: root.accentCol
                                pillEnabled: engine.connected && !engine.conceptLibraryBusy && libPromptField.text.trim().length > 0
                                tip: qsTr("Split residual activations into Verbal (NNLS) / Sink / Known Atoms / Unexplained and append unexplained vectors to the Uncharted Pool")
                                onClicked: engine.decomposeConceptPrompt(root.modelId, libPromptField.text.trim(), true)
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                AbPill {
                                    Layout.fillWidth: true
                                    text: qsTr("CLUSTER POOL")
                                    active: root.conceptPoolSize >= 4
                                    activeColor: "#38BDF8"
                                    pillEnabled: engine.connected && !engine.conceptLibraryBusy
                                    tip: qsTr("Spherical clustering on the Uncharted Pool to extract new candidate full-H concept atoms")
                                    onClicked: engine.harvestConceptAtoms(root.modelId, 12)
                                }
                                AbPill {
                                    Layout.fillWidth: true
                                    text: qsTr("FALSIFY (AUROC)")
                                    active: root.countAtomsByStatus("candidate") > 0
                                    activeColor: "#A855F7"
                                    pillEnabled: engine.connected && !engine.conceptLibraryBusy && root.conceptAtoms.length > 0
                                    tip: qsTr("Generate ≤12-word labels and falsify with held-out Yes/No AUROC + shuffled-label control")
                                    onClicked: engine.autointerpConceptAtoms(root.modelId, [], "")
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                visible: root.conceptActionNote.length > 0
                                text: root.conceptActionNote
                                font.family: "monospace"; font.pixelSize: 8
                                color: theme.emerald
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // Card C: FILTER TABS + DISCOVERED CONCEPT ATOMS LIST
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol
                        clip: true

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5

                            Flow {
                                Layout.fillWidth: true; spacing: 4
                                AbPill {
                                    text: qsTr("ALL (%1)").arg(root.countAtomsByStatus("all"))
                                    active: root.conceptFilter === "all"
                                    activeColor: root.secondaryCol
                                    onClicked: root.conceptFilter = "all"
                                }
                                AbPill {
                                    text: qsTr("VERIFIED (%1)").arg(root.countAtomsByStatus("verified"))
                                    active: root.conceptFilter === "verified"
                                    activeColor: "#10B981"
                                    onClicked: root.conceptFilter = "verified"
                                }
                                AbPill {
                                    text: qsTr("ξ-XENO (%1)").arg(root.countAtomsByStatus("xeno"))
                                    active: root.conceptFilter === "xeno"
                                    activeColor: "#F59E0B"
                                    onClicked: root.conceptFilter = "xeno"
                                }
                                AbPill {
                                    text: qsTr("CAND (%1)").arg(root.countAtomsByStatus("candidate"))
                                    active: root.conceptFilter === "candidate"
                                    activeColor: "#94A3B8"
                                    onClicked: root.conceptFilter = "candidate"
                                }
                            }

                            ListView {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                clip: true
                                spacing: 5
                                model: root.filteredConceptAtoms

                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property string atomId: String(modelData.atom_id || modelData.id || "xi_?")
                                    readonly property string st: String(modelData.status || "candidate").toLowerCase()
                                    readonly property bool isVerified: st === "verified"
                                    readonly property bool isXeno: st === "xeno"
                                    readonly property bool isCausal: Boolean(modelData.causal_verified)
                                    readonly property color stCol: isVerified ? "#10B981"
                                                                              : (isXeno ? "#F59E0B"
                                                                                        : (st === "machinery" ? "#64748B" : "#94A3B8"))
                                    readonly property real aurocVal: (modelData.heldout_auroc !== undefined) ? Number(modelData.heldout_auroc) : -1.0
                                    readonly property real ctrlVal: (modelData.shuffled_control_auroc !== undefined) ? Number(modelData.shuffled_control_auroc) : -1.0
                                    readonly property real causalRatio: Number(modelData.causal_ratio || 0.0)
                                    readonly property real atomOob: (modelData.out_of_brane_ratio !== undefined) ? Number(modelData.out_of_brane_ratio) : -1.0
                                    readonly property string rawLbl: String(modelData.label || "").trim()
                                    readonly property string displayLbl: isXeno
                                                                         ? qsTr("Undescribable Xeno-Candidate")
                                                                         : (rawLbl.length > 0 ? rawLbl : qsTr("Unlabeled candidate atom"))

                                    width: ListView.view.width
                                    height: atomCardCol.implicitHeight + 12
                                    radius: 0
                                    color: root.groundCol
                                    border.width: 1
                                    border.color: isXeno ? "#B45309" : (isVerified ? "#047857" : root.borderCol)

                                    ColumnLayout {
                                        id: atomCardCol
                                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                        anchors.margins: 6
                                        spacing: 4

                                        // Row 1: atom_id + status pill + optional CAUSAL pill
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text {
                                                text: atomId
                                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                color: root.secondaryCol
                                            }
                                            Rectangle {
                                                height: 15; width: stBadgeLbl.implicitWidth + 8; radius: 0
                                                color: Qt.rgba(stCol.r, stCol.g, stCol.b, 0.20)
                                                border.width: 1; border.color: stCol
                                                Text {
                                                    id: stBadgeLbl; anchors.centerIn: parent
                                                    text: isXeno ? "ξ-XENO" : st.toUpperCase()
                                                    font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                    color: stCol
                                                }
                                            }
                                            Rectangle {
                                                visible: isCausal
                                                height: 15; width: cauLbl.implicitWidth + 8; radius: 0
                                                color: Qt.rgba(0.06, 0.73, 0.51, 0.22)
                                                border.width: 1; border.color: theme.emerald
                                                Text {
                                                    id: cauLbl; anchors.centerIn: parent
                                                    text: qsTr("CAUSAL")
                                                    font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                    color: theme.emerald
                                                }
                                            }
                                            Item { Layout.fillWidth: true }
                                            Text {
                                                text: "L" + Number(modelData.peak_layer || 0) + " · n=" + Number(modelData.firing_count || 0)
                                                font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                            }
                                        }

                                        // Row 2: Generated label (or "Undescribable Xeno-Candidate")
                                        Text {
                                            Layout.fillWidth: true
                                            text: displayLbl
                                            wrapMode: Text.Wrap
                                            maximumLineCount: 2
                                            elide: Text.ElideRight
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: isVerified || isXeno
                                            font.italic: isXeno
                                            color: isXeno ? "#FCD34D" : (isVerified ? theme.textPrimary : theme.textMuted)
                                        }

                                        // Row 3: AUROC vs Shuffled Control, Causal Ratio, and Xenobrane OOB
                                        Flow {
                                            Layout.fillWidth: true; spacing: 6
                                            Text {
                                                text: aurocVal >= 0
                                                      ? qsTr("AUROC %1").arg(aurocVal.toFixed(2))
                                                      : qsTr("AUROC —")
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: aurocVal >= 0.78
                                                color: aurocVal >= 0.78 ? "#34D399"
                                                                        : (aurocVal >= 0 && aurocVal < 0.62 ? "#F59E0B" : theme.textMuted)
                                            }
                                            Text {
                                                text: ctrlVal >= 0
                                                      ? qsTr("Ctrl %1").arg(ctrlVal.toFixed(2))
                                                      : qsTr("Ctrl —")
                                                font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                            }
                                            Text {
                                                visible: causalRatio > 0.01
                                                text: qsTr("Causal %1×").arg(causalRatio.toFixed(2))
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: isCausal
                                                color: isCausal ? "#34D399" : "#CBD5E1"
                                            }
                                            Text {
                                                visible: atomOob >= 0
                                                text: qsTr("OOB %1%").arg((atomOob * 100.0).toFixed(0))
                                                font.family: "monospace"; font.pixelSize: 8
                                                color: root.oobBadgeColor(atomOob)
                                            }
                                        }

                                        // Row 4: Compact Actions (KNOCKOUT & -> XENOBRANE)
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Rectangle {
                                                Layout.fillWidth: true; height: 20; radius: 0
                                                color: koMa.containsMouse ? Qt.rgba(0.96, 0.25, 0.37, 0.24) : root.cellCol
                                                border.width: 1; border.color: isCausal ? "#10B981" : "#F43F5E"
                                                opacity: (engine.connected && !engine.conceptLibraryBusy) ? 1.0 : 0.45
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: qsTr("KNOCKOUT")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: isCausal ? "#6EE7B7" : "#FDA4AF"
                                                }
                                                MouseArea {
                                                    id: koMa; anchors.fill: parent; hoverEnabled: true
                                                    enabled: engine.connected && !engine.conceptLibraryBusy
                                                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                    onClicked: engine.verifyConceptKnockout(
                                                        root.modelId, atomId, root.atomPromptForKnockout(modelData), -1)
                                                }
                                            }
                                            Rectangle {
                                                Layout.fillWidth: true; height: 20; radius: 0
                                                color: pxMa.containsMouse ? Qt.rgba(0.22, 0.74, 0.97, 0.24) : root.cellCol
                                                border.width: 1; border.color: theme.cyan
                                                opacity: (engine.connected && !engine.conceptLibraryBusy) ? 1.0 : 0.45
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: qsTr("→ XENOBRANE")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: theme.cyan
                                                }
                                                MouseArea {
                                                    id: pxMa; anchors.fill: parent; hoverEnabled: true
                                                    enabled: engine.connected && !engine.conceptLibraryBusy
                                                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                    onClicked: engine.projectConceptToXenobrane(
                                                        root.modelId, atomId, root.defaultBundleId())
                                                }
                                            }
                                        }
                                    }
                                }

                                Text {
                                    anchors.centerIn: parent
                                    width: parent.width - 16
                                    visible: root.filteredConceptAtoms.length === 0
                                    horizontalAlignment: Text.AlignHCenter
                                    wrapMode: Text.Wrap
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                    text: root.conceptAtoms.length === 0
                                          ? qsTr("No discovered ξ atoms yet for %1.\n\n1. Enter a prompt → DECOMPOSE & HARVEST\n2. CLUSTER POOL to extract full-H atoms\n3. FALSIFY (AUROC) to separate Verified vs ξ-Xeno\n4. KNOCKOUT to verify causal power vs random control").arg(root.displayName)
                                          : qsTr("No atoms match filter '%1'.").arg(root.conceptFilter.toUpperCase())
                                }
                            }
                        }
                    }
                }  // end Mode 1 ColumnLayout
            }
        }
    }
}

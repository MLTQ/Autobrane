import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    Material.theme: Material.Dark
    Material.accent: root.accentCol
    Material.roundedScale: theme.radius

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property bool pageActive: false
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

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

    readonly property int cornerRadius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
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
        if (fid < 0) return "#94A3B8"
        if (fid >= 0.30) return "#10B981"
        if (fid >= 0.10) return "#F59E0B"
        return "#EF4444"
    }

    function oobBadgeColor(oob) {
        if (oob < 0) return "#94A3B8"
        if (oob < 0.35) return "#34D399"
        if (oob < 0.60) return "#F59E0B"
        return "#F87171"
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

    Connections {
        target: engine
        function onSculptLocksReady(mid, locks) {
            if (mid === root.modelId)
                flight.ingestServerSculptLocks(locks)
        }
        function onAutobranePackReady(mid, path) {
            if (mid === root.modelId && path && path.length > 0) {
                flight.packPath = path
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
            if (tag === "autobrane_pack_" + root.modelId)
                flight.packPath = path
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

                // ── Far-Left Vertical Cortical Layer Depth Rail (width: 92) ──────────────────────
                Rectangle {
                    Layout.preferredWidth: 92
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

                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            text: qsTr("Layer")
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: "#7DD3FC"
                        }

                        // Current Layer Badge
                        Rectangle {
                            Layout.fillWidth: true
                            height: 24
                            radius: root.cornerRadius
                            color: root.cellCol
                            border.width: 1; border.color: root.accentCol

                            Text {
                                anchors.centerIn: parent
                                width: parent.width - 6
                                horizontalAlignment: Text.AlignHCenter
                                elide: Text.ElideRight
                                text: root.layerLabelAt(Math.round(flight.depthT))
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: "#FDE047"
                            }
                        }

                        // Continuous Vertical Slider + Color-Coded Clickable Layer Ticks
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            spacing: 2

                            Slider {
                                id: depthSlider
                                orientation: Qt.Vertical
                                Layout.fillHeight: true
                                Layout.preferredWidth: 24
                                topPadding: 8; bottomPadding: 8
                                leftPadding: 2; rightPadding: 2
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
                                        radius: 3
                                        color: isCur
                                               ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28)
                                               : (tickMa.containsMouse ? root.cellCol : "transparent")

                                        Rectangle {
                                            visible: isCur
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: 2; radius: 1; color: root.accentCol
                                        }

                                        Text {
                                            anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 2
                                            verticalAlignment: Text.AlignVCenter
                                            elide: Text.ElideRight
                                            text: root.layerLabelAt(layerIdx)
                                            font.family: "monospace"; font.pixelSize: 10
                                            font.bold: isCur || isUp || isDn
                                            color: isCur ? "#FDE047"
                                                         : (isUp ? "#38BDF8"
                                                                 : (isDn ? "#FA7A6B"
                                                                         : (tickMa.containsMouse ? theme.textPrimary : theme.textMuted)))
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

                        // Vertical Sweep Button
                        AbPill {
                            Layout.fillWidth: true
                            text: flight.sweepingLayers ? qsTr("Stop") : qsTr("↕ Sweep")
                            active: flight.sweepingLayers
                            activeColor: "#38BDF8"
                            pillEnabled: flight.numTaps > 1
                            tip: qsTr("Continuously sweep up and down the cortical layer stack")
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
                            var b = engine.backends ? engine.backends[root.modelId] : null
                            return (b && b.autobrane_pack_path) ? String(b.autobrane_pack_path) : ""
                        }
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.groundCol
                    }

                    // Floating Top Control & Camera Strip
                    ReadoutPointer { surface: flight }

                    Rectangle {
                        id: topHud
                        anchors.top: parent.top
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.margins: 8
                        height: topHudFlow.implicitHeight + 10
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
                        border.width: 1
                        border.color: root.borderCol

                        Flow {
                            id: topHudFlow
                            anchors.fill: parent
                            anchors.margins: 5
                            spacing: 6

                            FlightTools {
                                id: tools
                                objectName: "flightTools"
                                surface: flight
                                accent: root.accentCol
                            }
                            // Open Autobrane Pack Button
                            AbPill {
                                text: qsTr("Open pack")
                                activeColor: root.secondaryCol
                                tip: qsTr("Open an Autobrane cortical pack (.bin) for %1").arg(root.displayName)
                                onClicked: filePicker.openFile(qsTr("Open Autobrane Pack (.bin)"), "autobrane_pack_" + root.modelId)
                            }

                            // Native C++/cuSOLVER Single-Model Autobrane Pack Builder
                            AbPill {
                                text: root.buildRunning
                                      ? qsTr("Building %1%").arg(Math.round(Number(root.autobraneJob.progress || 0) * 100))
                                      : (flight.loaded ? qsTr("Refit pack") : qsTr("Build pack"))
                                active: root.buildRunning || !flight.loaded
                                activeColor: root.buildRunning ? "#F59E0B" : root.accentCol
                                pillEnabled: engine.connected && !root.buildRunning
                                tip: root.buildRunning
                                     ? String(root.autobraneJob.stage || qsTr("Building native XBRN v1 Autobrane pack…"))
                                     : qsTr("Extract FHK-10K concepts (10,000) from %1 and fit a 256D Plato's Key XBRN v1 Autobrane pack natively via C++/cuSOLVER").arg(root.displayName)
                                onClicked: engine.startAutobraneBuild(root.modelId, 10000, 256)
                            }

                            // Subspace K-DIM Telemetry Pill
                            Rectangle {
                                height: 24
                                width: kDimBadgeTxt.implicitWidth + 12
                                radius: root.cornerRadius
                                color: flight.packKDim >= 256 ? Qt.rgba(0.22, 0.74, 0.97, 0.16) : root.cellCol
                                border.width: 1
                                border.color: flight.packKDim >= 256 ? "#38BDF8" : root.borderCol
                                Text {
                                    id: kDimBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: flight.packKDim >= 256 ? "#7DD3FC" : theme.textMuted
                                    text: flight.packKDim + "D"
                                }
                                HoverHandler { id: kDimHov }
                                ToolTip.visible: kDimHov.hovered
                                ToolTip.delay: 260
                                ToolTip.text: qsTr("Active Plato's Key brane subspace dimensionality (%1D)").arg(flight.packKDim)
                            }

                            // Live Out-of-Brane Energy Ratio Pill (||h_perp|| / ||h_c||)
                            Rectangle {
                                height: 24
                                width: oobBadgeTxt.implicitWidth + 12
                                radius: root.cornerRadius
                                readonly property color oobCol: root.oobBadgeColor(flight.liveOutOfBrane)
                                color: flight.liveOutOfBrane >= 0
                                       ? Qt.rgba(oobCol.r, oobCol.g, oobCol.b, 0.16)
                                       : root.cellCol
                                border.width: 1
                                border.color: flight.liveOutOfBrane >= 0 ? oobCol : root.borderCol
                                Text {
                                    id: oobBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: flight.liveOutOfBrane >= 0
                                    color: flight.liveOutOfBrane >= 0 ? parent.oobCol : theme.textMuted
                                    text: flight.liveOutOfBrane >= 0
                                          ? qsTr("OOB %1%").arg((flight.liveOutOfBrane * 100.0).toFixed(1))
                                          : qsTr("OOB —")
                                }
                                HoverHandler { id: oobHov }
                                ToolTip.visible: oobHov.hovered
                                ToolTip.delay: 260
                                ToolTip.text: qsTr("Out-of-Brane Energy Ratio (||h⊥|| / ||h||): residual energy lying outside the %1D brane subspace").arg(flight.packKDim)
                            }

                            // 15-NN Layout Fidelity Readout + Visual Overlay Toggle
                            AbPill {
                                visible: tools.in3D
                                text: flight.meanLayoutFidelity >= 0
                                      ? qsTr("FID %1%").arg(Math.round(flight.meanLayoutFidelity * 100.0))
                                      : qsTr("FIDELITY")
                                active: flight.showFidelityOverlay
                                activeColor: root.fidelityBadgeColor(flight.meanLayoutFidelity)
                                tip: qsTr("Toggle 15-NN 2.5D Layout Fidelity overlay (emerald = faithful local neighborhood, amber/red = projection distortion)")
                                onClicked: flight.showFidelityOverlay = !flight.showFidelityOverlay
                            }

                            // Plato's Key / Atlas Calibration Status Badge
                            Rectangle {
                                height: 24
                                width: Math.min(topHudFlow.width, pkBadgeTxt.implicitWidth + 14)
                                radius: root.cornerRadius
                                color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#14261C" : root.cellCol
                                border.width: 1
                                border.color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#22C55E" : "#D49A4C"
                                Text {
                                    id: pkBadgeTxt
                                    width: parent.width - 14
                                    elide: Text.ElideRight
                                    HoverHandler { id: fitHover }
                                    ToolTip.visible: truncated && fitHover.hovered
                                    ToolTip.text: text
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#86EFAC" : "#F5D08E"
                                    text: flight.loaded
                                          ? (flight.isLiveFit
                                             ? ("LIVE PLATO'S KEY · " + flight.probeCosSummary)
                                             : ("BOOTSTRAP · " + flight.probeCosSummary))
                                          : (flight.hasPreviewSteps
                                             ? qsTr("Preview atlas")
                                             : qsTr("Live projection · %1 layers").arg(flight.numTaps))
                                }
                            }

                            // Active Global Locked Excitations / Ablations Pill
                            AbPill {
                                visible: flight.lockedPinCount > 0
                                text: qsTr("%1 locked ×").arg(flight.lockedPinCount)
                                active: true
                                activeColor: "#FBBF24"
                                tip: qsTr("Global locked concept excitations/ablations active on every prompt — click to clear all pins & locks")
                                onClicked: flight.clearSculptPins()
                            }
                        }
                    }

                    // Live Flight HUD Title Pill (directly under top HUD strip)
                    Rectangle {
                        id: hudTitlePill
                        visible: tools.in3D
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.topMargin: 6
                        anchors.leftMargin: 8
                        height: 22
                        width: Math.min(parent.width - 24, hudTitleTxt.implicitWidth + 16)
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.86)
                        border.width: 1
                        border.color: root.borderCol

                        Text {
                            id: hudTitleTxt
                            anchors.centerIn: parent
                            width: parent.width - 12
                            elide: Text.ElideRight
                            font.family: "monospace"; font.pixelSize: 11
                            color: theme.textPrimary
                            text: flight.hudTitle
                        }
                    }

                    // Loom Single-Chain Lineage Strip (clickable root -> branch breadcrumb synced with flight playback)
                    Rectangle {
                        id: loomChainBanner
                        objectName: "autobraneLoomChainBanner"
                        visible: flight.hasLoomChain
                        anchors.top: tools.in3D ? hudTitlePill.bottom : topHud.bottom
                        anchors.left: parent.left
                        anchors.topMargin: 5
                        anchors.leftMargin: 8
                        height: 24
                        width: Math.min(parent.width - 16, loomChainRow.implicitWidth + 12)
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.92)
                        border.width: 1
                        border.color: root.accentCol
                        clip: true

                        Row {
                            id: loomChainRow
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.left: parent.left
                            anchors.leftMargin: 6
                            spacing: 4

                            Text {
                                text: qsTr("LOOM CHAIN")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: root.secondaryCol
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
                                        radius: 3
                                        color: isActiveSeg
                                               ? Qt.rgba(segCol.r, segCol.g, segCol.b, 0.34)
                                               : (segMa.containsMouse
                                                  ? Qt.rgba(segCol.r, segCol.g, segCol.b, 0.20)
                                                  : root.cellCol)
                                        border.width: 1
                                        border.color: isActiveSeg ? segCol : (segMa.containsMouse ? segCol : root.borderCol)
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
                                                return (nid === "root" ? "ROOT" : (nid + " · " + tag)) + span
                                            }
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: isActiveSeg
                                            color: isActiveSeg ? "#FFFFFF" : segCol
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

                                        ToolTip.visible: segMa.containsMouse
                                        ToolTip.delay: 260
                                        ToolTip.text: {
                                            var lbl = String(modelData.label || "")
                                            var ppl = Number(modelData.mean_perplexity || 0)
                                            return qsTr("%1 (%2) · Click to jump to token %3%4")
                                                .arg(String(modelData.node_id || ""))
                                                .arg(lbl.length > 0 ? lbl : root.loomOpTag(modelData.op))
                                                .arg(Number(modelData.start_pos || 0))
                                                .arg(ppl > 0 ? (" · PPL " + ppl.toFixed(1)) : "")
                                        }
                                    }
                                }
                            }

                            Rectangle {
                                height: 17; width: backLoomTxt.implicitWidth + 10; radius: 3
                                color: backLoomMa.containsMouse ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28) : root.cellCol
                                border.width: 1; border.color: backLoomMa.containsMouse ? root.accentCol : root.borderCol
                                anchors.verticalCenter: parent.verticalCenter
                                Text {
                                    id: backLoomTxt
                                    anchors.centerIn: parent
                                    text: qsTr("← Loom")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.secondaryCol
                                }
                                MouseArea {
                                    id: backLoomMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: root.returnToLoomRequested()
                                }
                            }

                            Rectangle {
                                height: 17; width: 17; radius: 3
                                color: dismissChainMa.containsMouse ? Qt.rgba(0.97, 0.44, 0.44, 0.24) : "transparent"
                                anchors.verticalCenter: parent.verticalCenter
                                Text {
                                    anchors.centerIn: parent
                                    text: "×"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: dismissChainMa.containsMouse ? "#FCA5A5" : theme.textMuted
                                }
                                MouseArea {
                                    id: dismissChainMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: flight.clearLoomChain()
                                }
                            }
                        }
                    }

                    // Thought Chain 3D Causal Arc Overlay Banner ("Send to Autobrane")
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
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.92)
                        border.width: 1
                        border.color: "#F59E0B"
                        clip: true

                        Row {
                            id: causalOverlayRow
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.left: parent.left
                            anchors.leftMargin: 7
                            spacing: 6

                            Rectangle {
                                width: 6; height: 6; radius: 3
                                color: "#F59E0B"
                                anchors.verticalCenter: parent.verticalCenter
                            }

                            Text {
                                text: qsTr("CAUSAL OVERLAY · %1 · %2 EDGES")
                                          .arg(flight.causalOverlaySummary.length > 0 ? flight.causalOverlaySummary : qsTr("ACTIVE"))
                                          .arg(flight.causalEdgeCount)
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: "#FDE68A"
                                anchors.verticalCenter: parent.verticalCenter
                            }

                            Rectangle {
                                height: 17; width: backLensTxt.implicitWidth + 10; radius: 3
                                color: backLensMa.containsMouse ? Qt.rgba(0.96, 0.62, 0.04, 0.28) : root.cellCol
                                border.width: 1; border.color: backLensMa.containsMouse ? "#F59E0B" : root.borderCol
                                anchors.verticalCenter: parent.verticalCenter
                                Text {
                                    id: backLensTxt
                                    anchors.centerIn: parent
                                    text: qsTr("← Chain")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: "#FBBF24"
                                }
                                MouseArea {
                                    id: backLensMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: root.returnToLensRequested()
                                }
                            }

                            Rectangle {
                                height: 17; width: 17; radius: 3
                                color: dismissCausalMa.containsMouse ? Qt.rgba(0.97, 0.44, 0.44, 0.24) : "transparent"
                                anchors.verticalCenter: parent.verticalCenter
                                Text {
                                    anchors.centerIn: parent
                                    text: "×"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: dismissCausalMa.containsMouse ? "#FCA5A5" : theme.textMuted
                                }
                                MouseArea {
                                    id: dismissCausalMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: flight.clearThoughtChainOverlay()
                                }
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
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.88)
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: legendCol
                            anchors.centerIn: parent
                            spacing: 3

                            RowLayout {
                                visible: flight.showFidelityOverlay
                                spacing: 6
                                Rectangle {
                                    width: 18; height: 6; radius: 2
                                    gradient: Gradient {
                                        orientation: Gradient.Horizontal
                                        GradientStop { position: 0.0; color: "#EF4444" }
                                        GradientStop { position: 0.45; color: "#F59E0B" }
                                        GradientStop { position: 1.0; color: "#10B981" }
                                    }
                                }
                                Text { text: qsTr("15-NN Fidelity: <10% distorted · ≥30% faithful"); font.family: "monospace"; font.pixelSize: 8; color: "#6EE7B7" }
                            }
                            RowLayout {
                                visible: !flight.showFidelityOverlay
                                spacing: 6
                                Rectangle {
                                    width: 18; height: 6; radius: 2
                                    gradient: Gradient {
                                        orientation: Gradient.Horizontal
                                        GradientStop { position: 0.0; color: root.groundCol }
                                        GradientStop { position: 0.45; color: root.accentCol }
                                        GradientStop { position: 0.80; color: root.secondaryCol }
                                        GradientStop { position: 1.0; color: "#FFF5D6" }
                                    }
                                }
                                Text { text: qsTr("Solid 3D Brane · Active Layer"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#38BDF8" }
                                Text { text: qsTr("Upper Ghost Brane (L+1 / Outer Shell)"); font.family: "monospace"; font.pixelSize: 10; color: "#7DD3FC" }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#FA7A6B" }
                                Text { text: qsTr("Lower Ghost Brane (L−1 / Inner Shell)"); font.family: "monospace"; font.pixelSize: 10; color: "#FDA4AF" }
                            }
                            RowLayout {
                                spacing: 6
                                Row {
                                    spacing: 2
                                    Rectangle { width: 8; height: 2; color: "#FDE047" }
                                    Rectangle { width: 8; height: 2; color: "#F472B6" }
                                }
                                Text { text: qsTr("Canopy · Ribbon · Depth Pillar"); font.family: "monospace"; font.pixelSize: 10; color: "#F5D08E" }
                            }
                            Text {
                                text: flight.fullStack
                                      ? qsTr("Scroll: Scrub Full Stack · Drag 3D Orb ↑/↓: Sculpt · Shift+Click: Drop Pin")
                                      : qsTr("Hover: Focus Spike · Shift+Click: Drop Sculpt Pin · Drag 3D Orb ↑/↓")
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            }
                        }
                    }

                    // Bottom-Right Floating Hover Concept Callout Pill
                    Rectangle {
                        visible: tools.in3D && flight.hoverText.length > 0
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.margins: 8
                        height: 24
                        width: Math.min(parent.width - 280, hovTxt.implicitWidth + 16)
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                        border.width: 1
                        border.color: "#F59E0B"
                        Text {
                            id: hovTxt
                            anchors.centerIn: parent
                            width: parent.width - 12
                            elide: Text.ElideRight
                            text: flight.hoverText
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: "#FCE8B8"
                        }
                    }
                }
            }

            // ── Bottom Interactive Token Ribbon & Flight Playback Deck (height: 68) ──────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 68
                color: root.panelCol
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8; anchors.rightMargin: 8
                    anchors.topMargin: 5; anchors.bottomMargin: 5
                    spacing: 4

                    // Clickable Horizontal Token Filmstrip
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
                            radius: 3
                            color: isCur
                                   ? "#E4B267"
                                   : (modelData.thinking
                                      ? Qt.rgba(0.91, 0.47, 0.66, 0.16)
                                      : (isSegStart
                                         ? Qt.rgba(segCol.r, segCol.g, segCol.b, 0.24)
                                         : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16)))
                            border.width: 1
                            border.color: isCur ? "#FFF5F5" : (isSegStart ? segCol : (modelData.thinking ? "#C9628B" : root.borderCol))

                            // Colored left branch-boundary indicator when reviewing an imported Loom chain
                            Rectangle {
                                visible: isSegStart
                                anchors.left: parent.left
                                anchors.top: parent.top
                                anchors.bottom: parent.bottom
                                anchors.margins: 1
                                width: 3
                                radius: 1
                                color: isCur ? "#140609" : segCol
                            }

                            Text {
                                id: tChipLbl
                                anchors.centerIn: parent
                                anchors.horizontalCenterOffset: isSegStart ? 2 : 0
                                text: modelData.tok
                                font.family: "monospace"; font.pixelSize: 11; font.bold: isCur || isSegStart
                                color: isCur ? "#140609" : (modelData.thinking ? "#F7CFE0" : theme.textPrimary)
                            }
                            MouseArea {
                                id: tokChipMa
                                anchors.fill: parent; hoverEnabled: isSegStart; cursorShape: Qt.PointingHandCursor
                                onClicked: flight.jumpToToken(modelData.idx)
                            }
                            ToolTip.visible: isSegStart && tokChipMa.containsMouse
                            ToolTip.delay: 250
                            ToolTip.text: qsTr("Branch start: %1 · %2").arg(String(modelData.segNodeId || "")).arg(String(modelData.segLabel || root.loomOpTag(modelData.segOp)))
                        }

                        Text {
                            anchors.centerIn: parent
                            visible: flight.tokenCount === 0
                            text: qsTr("Live token flight ribbon — send any prompt to watch cortical brane activation flight in real time")
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                        }
                    }

                    // Playback Controls + Scrubber + Counterfactual Branch-Steer
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 5

                        AbPill {
                            text: flight.playingFlight ? qsTr("Pause") : qsTr("▶ Play")
                            active: flight.playingFlight
                            activeColor: "#E4B267"
                            pillEnabled: flight.tokenCount > 1
                            onClicked: flight.togglePlayFlight()
                        }
                        AbPill {
                            visible: tools.in3D
                            text: flight.playingOrbit ? qsTr("Pause orbit") : qsTr("Orbit")
                            active: flight.playingOrbit
                            activeColor: "#E879A8"
                            pillEnabled: flight.tokenCount > 0 && flight.numTaps > 1
                            onClicked: flight.togglePlayOrbit()
                        }
                        AbPill {
                            text: flight.hasPreviewSteps ? qsTr("Sync live") : qsTr("Live")
                            active: flight.liveFollow
                            activeColor: "#4ADE80"
                            tip: flight.hasPreviewSteps
                                 ? qsTr("Sync latest live generation taps from %1 and lock to live token stream").arg(root.displayName)
                                 : qsTr("Automatically lock to newest incoming tap token (click again to pause/resume)")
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

                        Slider {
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
                            Layout.maximumWidth: Math.max(82, root.width - (tools.showInspector ? 980 : 626))
                            elide: Text.ElideMiddle
                            text: flight.stepLabel
                            HoverHandler { id: stepHover }
                            ToolTip.visible: truncated && stepHover.hovered
                            ToolTip.text: text
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: "#F2C57C"
                        }

                        Rectangle { width: 1; height: 20; color: root.borderCol }

                        AbPill {
                            text: flight.sculptMode === "impulse" ? qsTr("Impulse") : qsTr("Sustained")
                            active: true
                            activeColor: flight.sculptMode === "impulse" ? "#A78BFA" : "#38BDF8"
                            tip: qsTr("Toggle branch steering mode: SUSTAINED holds sculpted activation through the forked answer; IMPULSE injects only at the paused token")
                            onClicked: flight.sculptMode = (flight.sculptMode === "impulse" ? "sustained" : "impulse")
                        }

                        AbPill {
                            text: flight.branchBusy ? qsTr("Branching…") : qsTr("Branch here")
                            active: flight.branchBusy || flight.sculptPins.length > 0
                            activeColor: "#34D399"
                            pillEnabled: flight.tokenCount > 0 && engine.connected && engine.isModelLoaded(root.modelId) && !flight.branchBusy
                            tip: qsTr("Branch counterfactual inference from paused token with active sculpted excitations/ablations (preserves original path as ghost trail)")
                            onClicked: flight.runBranchFromCurrentToken()
                        }

                        AbPill {
                            visible: flight.hasGhostFork
                            text: qsTr("Clear fork")
                            activeColor: "#38BDF8"
                            onClicked: flight.clearGhostFork()
                        }

                        AbPill {
                            text: qsTr("Clear")
                            pillEnabled: flight.tokenCount > 0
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

        // Scrollable flight inspector
        Rectangle {
            visible: tools.showInspector && !flight.probing
            Layout.preferredWidth: root.width < 1120 ? 310 : 354
            Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: root.borderCol }

            Row {
                id: modes
                x: 8; y: 7; spacing: 4
                StudioButton {
                    objectName: "showInspector"
                    text: qsTr("Inspector"); compact: true; active: root.sidebarMode === 0
                    onClicked: root.sidebarMode = 0
                }
                StudioButton {
                    objectName: "showLibrary"
                    text: qsTr("Representations"); compact: true; active: root.sidebarMode === 1
                    onClicked: root.sidebarMode = 1
                }
            }
            Flickable {
                id: rail
                visible: root.sidebarMode === 0
                anchors.topMargin: 32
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

                    // Display options
                    Rectangle {
                        Layout.fillWidth: true
                        id: displayCard
                        implicitHeight: opticsCol.implicitHeight + 14
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: opticsCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Display"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                Text {
                                    Layout.fillWidth: true
                                    text: flight.famTag
                                    font.pixelSize: 11
                                    color: theme.textMuted
                                    elide: Text.ElideRight
                                }
                                StudioButton {
                                    objectName: "adjustOptics"
                                    text: root.opticsExpanded ? qsTr("Hide sliders") : qsTr("Adjust")
                                    compact: true
                                    active: root.opticsExpanded
                                    accent: root.accentCol
                                    onClicked: root.opticsExpanded = !root.opticsExpanded
                                }
                            }

                            // STACK GAP
                            RowLayout {
                                visible: root.opticsExpanded && tools.in3D
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Layer gap"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.08; to: 0.72; stepSize: 0.02; value: flight.stackGap; onMoved: flight.stackGap = value }
                                Text { text: flight.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // CTX EMA
                            RowLayout {
                                visible: root.opticsExpanded
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Smoothing"); font.pixelSize: 11; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.0; to: 0.85; stepSize: 0.05; value: flight.emaBeta; onMoved: flight.emaBeta = value }
                                Text { text: flight.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // SPEED
                            RowLayout {
                                visible: root.opticsExpanded
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Speed"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.2; to: 3.5; stepSize: 0.1; value: flight.flightSpeed; onMoved: flight.flightSpeed = value }
                                Text { text: flight.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // SHARP
                            RowLayout {
                                visible: root.opticsExpanded && tools.terrain
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Sharpness"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 3.0; to: 24.0; stepSize: 0.5; value: flight.fmriSharpness; onMoved: flight.fmriSharpness = value }
                                Text { text: flight.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // WIRE
                            RowLayout {
                                visible: root.opticsExpanded && tools.in3D
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Wire"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.3; to: 3.5; stepSize: 0.1; value: flight.wireBoldness; onMoved: flight.wireBoldness = value }
                                Text { text: flight.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }

                            Flow {
                                Layout.fillWidth: true
                                spacing: 4
                                AbPill { visible: tools.in3D; text: qsTr("Ghosts ±1"); active: flight.showAdjGhosts; activeColor: "#38BDF8"; onClicked: flight.showAdjGhosts = !flight.showAdjGhosts }
                                AbPill { visible: tools.in3D; text: qsTr("Canopy");       active: flight.showWire;      activeColor: "#FDE047"; onClicked: flight.showWire = !flight.showWire }
                                AbPill { visible: tools.in3D; text: qsTr("Ribbon");       active: flight.showRibbon;    activeColor: "#E4B267"; onClicked: flight.showRibbon = !flight.showRibbon }
                                AbPill { visible: tools.in3D; text: qsTr("Pillar");       active: flight.showOrbit;     activeColor: "#F472B6"; onClicked: flight.showOrbit = !flight.showOrbit }
                                AbPill { text: flight.peakDecodeBusy ? "SelfIE…" : "SelfIE"; active: flight.selfIeEnabled; activeColor: "#F472B6"; tip: qsTr("Decode active peaks directly from the model via Patchscopes / SelfIE"); onClicked: flight.selfIeEnabled = !flight.selfIeEnabled }
                                AbPill { visible: tools.in3D; text: qsTr("Peaks");        active: flight.showPeakLabels; activeColor: "#F59E0B"; onClicked: flight.showPeakLabels = !flight.showPeakLabels }
                                AbPill { visible: tools.in3D; text: qsTr("Domains");      active: flight.showDomainLabels; activeColor: "#34D399"; onClicked: flight.showDomainLabels = !flight.showDomainLabels }
                                AbPill { visible: tools.in3D; text: qsTr("Spin");         active: flight.autoSpin;      activeColor: "#4ADE80"; onClicked: flight.autoSpin = !flight.autoSpin }
                                AbPill { text: qsTr("Loop");         active: flight.loopPlayback;  activeColor: root.secondaryCol; onClicked: flight.loopPlayback = !flight.loopPlayback }
                            }
                        }
                    }

                    // Search and pinned concepts
                    Rectangle {
                        Layout.fillWidth: true
                        id: pinCard
                        implicitHeight: searchCol.implicitHeight + 14
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: flight.lockedPinCount > 0 ? "#B45309" : (flight.sculptPins.length > 0 ? "#25584A" : root.borderCol)

                        ColumnLayout {
                            id: searchCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text {
                                    text: qsTr("Sculpt  ·  %1").arg(flight.conceptCount > 0 ? root.formatCount(flight.conceptCount) : "64")
                                    font.pixelSize: 14; font.weight: Font.DemiBold
                                    color: theme.textPrimary
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("Sync")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.refreshSculptLocksFromServer() }
                                }
                                Text {
                                    visible: flight.sculptPins.length > 0
                                    text: qsTr("Clear pins")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#fda4a4"
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.clearSculptPins() }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                TextField {
                                    id: searchField
                                    Layout.fillWidth: true
                                    height: 24; implicitHeight: 24
                                    topPadding: 2; bottomPadding: 2; leftPadding: 6; rightPadding: 6
                                    font.pixelSize: 12; color: theme.textPrimary
                                    placeholderText: qsTr("Any concept/phrase (Enter=extract)…")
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
                                    background: Rectangle {
                                        radius: 3; color: root.groundCol
                                        border.width: 1; border.color: searchField.activeFocus ? "#34D399" : root.borderCol
                                    }
                                }
                                AbPill {
                                    text: flight.extractBusy ? "…" : qsTr("Extract")
                                    active: flight.extractBusy || searchField.text.trim().length > 0
                                    activeColor: "#34D399"
                                    pillEnabled: searchField.text.trim().length > 0 && !flight.extractBusy
                                    onClicked: {
                                        if (engine.connected && engine.isModelLoaded(root.modelId))
                                            flight.extractConceptQuery(searchField.text)
                                        else if (flight.searchResults.length > 0)
                                            flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0)
                                    }
                                }
                                AbPill {
                                    text: "×"
                                    visible: flight.searchQuery.length > 0 || flight.pinnedConceptId >= 0 || flight.extractedMatches.length > 0
                                    onClicked: { searchField.text = ""; flight.clearSearch() }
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
                                    width: ListView.view.width; height: 20; radius: 3
                                    color: isExact ? "#122620" : root.groundCol
                                    border.width: 1; border.color: isExact ? "#34D399" : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: (isExact ? "⊕ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 11; color: isExact ? "#6EE7B7" : theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: isExact ? "EXACT" : ((Number(modelData.cos) >= 0 ? "+" : "") + Number(modelData.cos).toFixed(2)); font.family: "monospace"; font.pixelSize: 10; color: modelData.color || "#34D399" }
                                        Rectangle {
                                            width: 18; height: 15; radius: 3; color: "#162D26"; border.width: 1; border.color: "#34D399"
                                            Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#6EE7B7" }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: isExact ? flight.addSculptPinFromExtracted(1.0) : flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                        }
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
                                    width: ListView.view.width; height: 20; radius: 3
                                    color: isPinned ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.groundCol
                                    border.width: 1; border.color: isPinned ? "#FDE047" : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: (isPinned ? "* " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 11; font.bold: isPinned; color: isPinned ? "#FEF08A" : theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: modelData.domain || ""; font.family: "monospace"; font.pixelSize: 10; color: modelData.color || theme.textMuted; elide: Text.ElideRight; Layout.maximumWidth: 72 }
                                        Rectangle {
                                            width: 18; height: 15; radius: 3; color: "#162D26"; border.width: 1; border.color: "#34D399"
                                            Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#6EE7B7" }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; anchors.rightMargin: 22; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                        onEntered: flight.hoveredConceptId = modelData.id
                                        onExited: if (flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                        onClicked: flight.pinnedConceptId = modelData.id
                                    }
                                }
                            }

                            // Active 3D Sculpt Pin Handles (clearly badges local vs xenobrane:<bundle>!)
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.sculptPins.length > 0
                                Layout.preferredHeight: Math.min(162, flight.sculptPins.length * 54)
                                clip: true; spacing: 4
                                model: flight.sculptPins
                                delegate: Rectangle {
                                    required property var modelData
                                    property real liveStr: Number(modelData.strength)
                                    readonly property bool isPos: liveStr > 0.04
                                    readonly property bool isNeg: liveStr < -0.04
                                    readonly property bool isLocked: !!modelData.locked
                                    readonly property bool fromXeno: (modelData.origin || "local").indexOf("xenobrane:") === 0
                                    readonly property color pinCol: isPos
                                        ? (isLocked ? "#FBBF24" : "#34D399")
                                        : (isNeg ? (isLocked ? "#C084FC" : "#818CF8") : "#CBD5E1")

                                    width: ListView.view.width; height: 50; radius: 4
                                    color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.10) : root.groundCol
                                    border.width: 1
                                    border.color: fromXeno ? "#F59E0B" : (isLocked ? pinCol : root.borderCol)

                                    Connections {
                                        target: flight
                                        function onSculptPinStrengthChanged(pinId, strength) {
                                            if (pinId === modelData.id && !pinSlider.pressed)
                                                liveStr = strength
                                        }
                                    }

                                    ColumnLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 5
                                        anchors.topMargin: 3; anchors.bottomMargin: 2; spacing: 1

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                            Text { Layout.fillWidth: true; text: modelData.label; font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary; elide: Text.ElideRight }
                                            Rectangle {
                                                visible: fromXeno
                                                height: 18; width: origLbl.implicitWidth + 8; radius: 2
                                                HoverHandler { id: originHover }
                                                ToolTip.visible: originHover.hovered
                                                ToolTip.text: modelData.origin
                                                color: Qt.rgba(0.96, 0.62, 0.04, 0.25); border.width: 1; border.color: "#F59E0B"
                                                Text { id: origLbl; anchors.centerIn: parent; text: qsTr("Xeno"); font.pixelSize: 10; font.bold: true; color: "#FDE68A" }
                                            }
                                            Text { text: (liveStr >= 0 ? "+" : "") + liveStr.toFixed(1); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                            Rectangle {
                                                height: 20; width: locLbl.implicitWidth + 10; radius: 3
                                                color: root.cellCol; border.width: 1; border.color: "#38BDF8"
                                                Text { id: locLbl; anchors.centerIn: parent; text: qsTr("Locate"); font.pixelSize: 10; font.bold: true; color: "#7DD3FC" }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.locateSculptPin(modelData.id) }
                                            }
                                            Rectangle {
                                                height: 20; width: lkTxt.implicitWidth + 10; radius: 3
                                                color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.25) : root.panelCol
                                                border.width: 1; border.color: isLocked ? pinCol : root.borderCol
                                                Text { id: lkTxt; anchors.centerIn: parent; text: isLocked ? qsTr("Lock") : qsTr("Arm"); font.pixelSize: 10; font.bold: isLocked; color: isLocked ? pinCol : theme.textMuted }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.toggleSculptPinLock(modelData.id) }
                                            }
                                            Text {
                                                text: "×"; font.pixelSize: 15; font.bold: true; color: theme.textMuted
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.removeSculptPin(modelData.id) }
                                            }
                                        }

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: "⊘"; font.family: "monospace"; font.pixelSize: 10; color: "#818CF8" }
                                            Slider {
                                                id: pinSlider
                                                Layout.fillWidth: true; implicitHeight: 16
                                                from: -1.8; to: 2.0; stepSize: 0.1; value: liveStr
                                                onMoved: { liveStr = value; flight.setSculptPinStrength(modelData.id, value, false) }
                                                onPressedChanged: { if (!pressed) flight.setSculptPinStrength(modelData.id, liveStr, true) }
                                            }
                                            Text { text: "▲"; font.family: "monospace"; font.pixelSize: 10; color: "#34D399" }
                                        }
                                    }
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                visible: flight.sculptStatus.length > 0
                                text: flight.sculptStatus
                                font.family: "monospace"; font.pixelSize: 10; color: "#6EE7B7"
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // Ranked concepts at the current depth
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol
                        clip: true

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Top concepts"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("Cosine  ·  %1").arg(root.layerLabelAt(Math.round(flight.depthT)))
                                    font.pixelSize: 11
                                    color: theme.textMuted
                                }
                            }

                            ListView {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                clip: true
                                spacing: 5
                                model: flight.topConcepts

                                delegate: ConceptRow {
                                    surface: flight
                                    accent: root.accentCol
                                    onAddPin: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                }

                                Text {
                                    anchors.centerIn: parent; width: parent.width - 16
                                    visible: flight.topConcepts.length === 0
                                    horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                    text: qsTr("Waiting for live residual tap stream…\nTop-10 resonating Autobrane concepts at the scrubbed layer will appear here.")
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: tools.in3D ? flight.statusText : qsTr("Shift-click to excite  ·  Right-click to ablate")
                                HoverHandler { id: statusHover }
                                ToolTip.visible: truncated && statusHover.hovered
                                ToolTip.text: text
                                font.pixelSize: 11; color: theme.textMuted
                                elide: Text.ElideRight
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
                        radius: root.cornerRadius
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
                                    height: 16; width: poolBadgeLbl.implicitWidth + 10; radius: 3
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
                                radius: 3
                                color: root.groundCol
                                border.width: 1; border.color: root.borderCol
                                clip: true

                                Row {
                                    anchors.fill: parent; anchors.margins: 1
                                    visible: root.hasDecompShares
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompVerbal / root.decompSum)
                                        color: "#38BDF8"
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompSink / root.decompSum)
                                        color: "#64748B"
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * (root.decompKnown / root.decompSum)
                                        color: "#10B981"
                                    }
                                    Rectangle {
                                        height: parent.height
                                        width: Math.max(0, parent.width - (parent.width * ((root.decompVerbal + root.decompSink + root.decompKnown) / root.decompSum)))
                                        color: "#F59E0B"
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
                                    Rectangle { width: 6; height: 6; radius: 1; color: "#38BDF8"; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Verbal %1%").arg((root.decompVerbal * 100.0).toFixed(1))
                                              : qsTr("Verbal —")
                                        font.family: "monospace"; font.pixelSize: 8; color: "#7DD3FC"
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 1; color: "#64748B"; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Sink %1%").arg((root.decompSink * 100.0).toFixed(1))
                                              : qsTr("Sink —")
                                        font.family: "monospace"; font.pixelSize: 8; color: "#94A3B8"
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 1; color: "#10B981"; anchors.verticalCenter: parent.verticalCenter }
                                    Text {
                                        text: root.hasDecompShares
                                              ? qsTr("Known ξ %1%").arg((root.decompKnown * 100.0).toFixed(1))
                                              : qsTr("Known ξ —")
                                        font.family: "monospace"; font.pixelSize: 8; color: "#6EE7B7"
                                    }
                                }
                                Row {
                                    spacing: 4
                                    Rectangle { width: 6; height: 6; radius: 1; color: "#F59E0B"; anchors.verticalCenter: parent.verticalCenter }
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
                        radius: root.cornerRadius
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
                                    radius: 3; color: root.groundCol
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
                                color: "#6EE7B7"
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // Card C: FILTER TABS + DISCOVERED CONCEPT ATOMS LIST
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: root.cornerRadius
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
                                    radius: 4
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
                                                height: 15; width: stBadgeLbl.implicitWidth + 8; radius: 3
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
                                                height: 15; width: cauLbl.implicitWidth + 8; radius: 3
                                                color: Qt.rgba(0.06, 0.73, 0.51, 0.22)
                                                border.width: 1; border.color: "#10B981"
                                                Text {
                                                    id: cauLbl; anchors.centerIn: parent
                                                    text: qsTr("CAUSAL")
                                                    font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                    color: "#6EE7B7"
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
                                                font.family: "monospace"; font.pixelSize: 8; color: "#94A3B8"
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
                                                Layout.fillWidth: true; height: 20; radius: 3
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
                                                Layout.fillWidth: true; height: 20; radius: 3
                                                color: pxMa.containsMouse ? Qt.rgba(0.22, 0.74, 0.97, 0.24) : root.cellCol
                                                border.width: 1; border.color: "#38BDF8"
                                                opacity: (engine.connected && !engine.conceptLibraryBusy) ? 1.0 : 0.45
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: qsTr("→ XENOBRANE")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: "#7DD3FC"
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

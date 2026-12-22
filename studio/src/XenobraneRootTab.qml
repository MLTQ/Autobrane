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

    property color groundCol: "#070912"
    property color panelCol: "#0F1426"
    property color cellCol: "#131A30"
    property color borderCol: "#243154"
    property color accentCol: "#F59E0B"
    property color secondaryCol: "#38BDF8"
    property color accentFgCol: "black"

    readonly property int cornerRadius: Math.min(4, theme.radius > 0 ? theme.radius : 4)

    signal navigateToModelAutobrane(string modelId)

    property int subView: 0  // 0 = BUILD & ATLAS, 1 = MULTI-MODEL FLIGHT, 2 = SCULPT & PORT PINS
    onSubViewChanged: if (subView === 2) {
        xenoCanvas.probing = false
        tools.showInspector = true
    }
    property var selectedBuildModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedFlightModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedPortTargets: ["qwen4", "deepseek"]
    property string matrixMetric: "mnn25"  // "mnn25" | "cka"
    property string selectedBundleId: ""
    property var openedBundle: null
    property string bundleError: ""

    function openBundle(path) {
        bundleError = ""
        if (xenoCanvas.loadBundleFile(path))
            openedBundle = xenoCanvas.bundleSummary
        else
            bundleError = xenoCanvas.statusText
    }
    property var lastPortResult: ({})

    readonly property var modelTabs: theme.tabs.slice(1)
    readonly property var activeBundle: {
        if (openedBundle) return openedBundle
        const saved = engine.xenoBundles
        if (saved.length > 0)
            return saved.find(b => b.bundle_id === root.selectedBundleId) || saved[0]
        return {
            bundle_id: "preview_atlas",
            name: qsTr("Canonical Frontier Preview"),
            probe_bank_name: "FHK-1000",
            concept_count: 1000,
            k_dim: 64,
            member_ids: ["qwen4", "nemochonk", "deepseek", "muse"],
            member_names: ["Qwen 4", "Mistral NemoChonk", "DeepSeek-V4.1", "Meta Muse Glimmer 1.5"],
            member_themes: ["#A855F7", "#CF3C4E", "#38BDF8", "#0866FF"],
            mnn25_matrix: [1.0, 0.62, 0.68, 0.65,  0.62, 1.0, 0.64, 0.61,  0.68, 0.64, 1.0, 0.71,  0.65, 0.61, 0.71, 1.0],
            cka_matrix:   [1.0, 0.81, 0.86, 0.84,  0.81, 1.0, 0.83, 0.79,  0.86, 0.83, 1.0, 0.88,  0.84, 0.79, 0.88, 1.0]
        }
    }

    property string selectedProbeBank: "10k"   // "1k" (default 64D) | "10k" (default 256D)
    property int selectedKDim: 256             // 64 | 128 | 256 | 512
    readonly property int activeKDim: xenoCanvas.bundleLoaded
                                      ? xenoCanvas.kDim
                                      : Number(root.activeBundle.k_dim || xenoCanvas.kDim || 64)
    readonly property real activeMeanFidelity: {
        if (xenoCanvas.bundleLoaded && xenoCanvas.meanLayoutFidelity >= 0)
            return xenoCanvas.meanLayoutFidelity
        if (root.activeBundle && root.activeBundle.mean_layout_fidelity !== undefined &&
            Number(root.activeBundle.mean_layout_fidelity) > 0)
            return Number(root.activeBundle.mean_layout_fidelity)
        return xenoCanvas.meanLayoutFidelity
    }

    function memberEffectiveRank(idx) {
        if (root.activeBundle && root.activeBundle.member_effective_rank &&
            idx < root.activeBundle.member_effective_rank.length) {
            return Number(root.activeBundle.member_effective_rank[idx])
        }
        if (root.activeBundle && root.activeBundle.members && idx < root.activeBundle.members.length &&
            root.activeBundle.members[idx].effective_rank !== undefined) {
            return Number(root.activeBundle.members[idx].effective_rank)
        }
        if (xenoCanvas.memberStats && idx < xenoCanvas.memberStats.length &&
            xenoCanvas.memberStats[idx].effective_rank !== undefined) {
            return Number(xenoCanvas.memberStats[idx].effective_rank)
        }
        return -1.0
    }

    function memberVarianceCaptured(idx) {
        if (root.activeBundle && root.activeBundle.member_variance_captured &&
            idx < root.activeBundle.member_variance_captured.length) {
            return Number(root.activeBundle.member_variance_captured[idx])
        }
        if (root.activeBundle && root.activeBundle.members && idx < root.activeBundle.members.length &&
            root.activeBundle.members[idx].variance_captured !== undefined) {
            return Number(root.activeBundle.members[idx].variance_captured)
        }
        if (xenoCanvas.memberStats && idx < xenoCanvas.memberStats.length &&
            xenoCanvas.memberStats[idx].variance_captured !== undefined) {
            return Number(xenoCanvas.memberStats[idx].variance_captured)
        }
        return -1.0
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

    function applyProbeBankDefaultDim(bankKey) {
        root.selectedProbeBank = bankKey
        root.selectedKDim = (bankKey === "1k") ? 64 : 256
    }

    function maybeInferBankFromPath(path) {
        var low = String(path || "").toLowerCase()
        if (low.indexOf("10k") >= 0 || low.indexOf("10000") >= 0) {
            root.applyProbeBankDefaultDim("10k")
        } else if (low.indexOf("1k") >= 0 || low.indexOf("1000") >= 0) {
            root.applyProbeBankDefaultDim("1k")
        }
    }

    function meanOffDiag(mat, n) {
        if (!mat || n < 2) return 0.0
        var sum = 0.0, cnt = 0
        for (var r = 0; r < n; ++r) {
            for (var c = 0; c < n; ++c) {
                if (r !== c && (r * n + c) < mat.length) {
                    sum += Number(mat[r * n + c])
                    cnt += 1
                }
            }
        }
        return cnt > 0 ? (sum / cnt) : 0.0
    }

    function layerLabelAt(idx) {
        if (idx >= 0 && idx < xenoCanvas.tapLabels.length)
            return xenoCanvas.tapLabels[idx]
        return "D" + Math.max(0, idx)
    }

    function formatCount(n) {
        if (n >= 1000) return n.toLocaleString(Qt.locale(), "f", 0)
        return String(n)
    }

    function toggleInList(list, val) {
        var copy = list.slice()
        var idx = copy.indexOf(val)
        if (idx >= 0) {
            if (copy.length > 1) copy.splice(idx, 1)
        } else {
            copy.push(val)
        }
        return copy
    }

    // Reusable LeChatonFat-style crisp interactive pill
    component XenoPill: StudioButton {
        property color activeColor: root.accentCol
        property bool pillEnabled: true
        compact: true
        enabled: pillEnabled
        accent: activeColor
    }

    property bool opticsExpanded: false
    property bool autobraneGridView: true
    property int flightMaxTokens: 256
    property bool flightEnableThinking: false
    property bool outputsExpanded: false
    property int outputsHeight: 196
    property string outputsLayout: "side"   // "side" | "focus"
    property bool outputsShowThinking: true

    readonly property bool inAutobraneGrid: xenoCanvas.braneSpace === "autobrane" && root.autobraneGridView

    function ensureBundleLoaded(bundleId) {
        if (!bundleId || bundleId.length === 0 || bundleId === "preview_atlas") return true
        const bundle = engine.xenoBundles.find(b => b.bundle_id === bundleId)
        if (bundle && bundle.path && (!xenoCanvas.bundleLoaded || xenoCanvas.bundleId !== bundleId)) {
            if (!xenoCanvas.loadBundleFile(bundle.path)) {
                root.bundleError = xenoCanvas.statusText
                return false
            }
            root.openedBundle = null
            root.selectedBundleId = bundleId
        }
        return true
    }

    function autoLoadDefaultBundle() {
        if (!engine.connected || root.openedBundle || xenoCanvas.bundleLoaded)
            return
        if (engine.xenoBundles && engine.xenoBundles.length > 0) {
            const targetId = root.selectedBundleId || String(engine.xenoBundles[0].bundle_id || "")
            if (targetId.length > 0)
                root.ensureBundleLoaded(targetId)
        }
    }

    Component.onCompleted: Qt.callLater(root.autoLoadDefaultBundle)

    function stateLabel(st) {
        if (st === "queued") return qsTr("Queued")
        if (st === "loading") return qsTr("Loading")
        if (st === "generating") return qsTr("Generating")
        if (st === "extracting") return qsTr("Autobrane")
        if (st === "done") return qsTr("Done")
        if (st === "error") return qsTr("Error")
        if (st === "cancelled") return qsTr("Stopped")
        return qsTr("Ready")
    }

    function stateColor(st, fallback) {
        if (st === "generating") return "#4ADE80"
        if (st === "loading" || st === "extracting") return "#38BDF8"
        if (st === "error") return "#F87171"
        if (st === "cancelled") return "#F59E0B"
        if (st === "done") return fallback || "#94A3B8"
        return "#94A3B8"
    }

    function formatElapsed(ms) {
        const v = Number(ms || 0)
        if (v <= 0) return ""
        if (v < 1000) return Math.round(v) + "ms"
        return (v / 1000.0).toFixed(1) + "s"
    }

    function focusedOutputEntry() {
        const outs = xenoCanvas.modelOutputs
        if (!outs || outs.length === 0) return null
        if (xenoCanvas.focusModel && xenoCanvas.focusModel.length > 0) {
            for (var i = 0; i < outs.length; ++i) {
                if (outs[i].model_id === xenoCanvas.focusModel) return outs[i]
            }
        }
        return outs[0]
    }

    Connections {
        target: engine
        function onConnectedChanged() {
            root.autoLoadDefaultBundle()
        }
        function onXenoChanged() {
            root.autoLoadDefaultBundle()
        }
        function onXenoFlightReady(result) {
            root.ensureBundleLoaded(result.bundle_id || "")
            xenoCanvas.ingestFlightResult(result)
            if (xenoCanvas.hasRealOutputs) root.outputsExpanded = true
        }
        function onXenoFlightJobUpdated(job) {
            xenoCanvas.syncFlightJobStatus(job)
            if (job && (job.running || (job.models && job.models.length > 0)))
                root.outputsExpanded = true
        }
        function onXenoModelTraceReady(bundleId, prompt, kDim, trace) {
            root.ensureBundleLoaded(bundleId || "")
            xenoCanvas.ingestModelTrace(bundleId || "", prompt || "", kDim || 64, trace)
            if (xenoCanvas.hasRealOutputs) root.outputsExpanded = true
        }
        function onXenoPinsPorted(result) {
            root.lastPortResult = result
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "xeno_probe") {
                builder.probePath = path
                root.maybeInferBankFromPath(path)
            } else if (tag === "xeno_bundle")
                root.openBundle(path)
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: root.panelCol
            Rectangle { width: parent.width; height: 1; anchors.bottom: parent.bottom; color: root.borderCol }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 22
                anchors.rightMargin: 22
                spacing: 0
                Text {
                    text: qsTr("Xenobrane")
                    color: theme.textPrimary
                    font.pixelSize: 15; font.weight: Font.DemiBold
                    Layout.rightMargin: 24
                }
                Repeater {
                    model: [qsTr("Build & atlas"), qsTr("Multi-model flight"), qsTr("Sculpt & port pins")]
                    delegate: StudioTab {
                        required property string modelData
                        required property int index
                        objectName: "xenoTab_" + index
                        Layout.fillHeight: true
                        selected: root.subView === index
                        compact: root.width < 1120
                        accent: root.accentCol
                        text: modelData
                        onClicked: root.subView = index
                    }
                }
                Item { Layout.fillWidth: true }
                Text {
                    visible: root.width >= 1070
                    text: root.activeBundle.name || root.activeBundle.bundle_id || "—"
                    Layout.maximumWidth: Math.min(root.width * .22, 360)
                    Layout.rightMargin: 16
                    elide: Text.ElideMiddle
                    color: theme.textMuted; font.pixelSize: 12
                }
                StudioButton {
                    text: qsTr("Open bundle")
                    tip: qsTr("Open Xenobrane Bundle (.xbrn2)")
                    onClicked: filePicker.openFile(qsTr("Open Xenobrane Bundle (.xbrn2)"), "xeno_bundle")
                }
            }
        }

        // ── SUB-VIEW CONTENT (0 = BUILD & ATLAS, 1..2 = UNIFIED CORTICAL STACK OBSERVATORY) ──
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.subView === 0 ? 0 : 1

            AtlasBuilder {
                id: builder
                studio: root
                onSelectBundle: bundle => {
                    if (bundle.path && !xenoCanvas.loadBundleFile(bundle.path)) {
                        root.bundleError = xenoCanvas.statusText
                        return
                    }
                    root.bundleError = ""
                    root.openedBundle = null
                    root.selectedBundleId = bundle.bundle_id
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // SUB-VIEWS 1 & 2: UNIFIED LECHATONFAT-GRADE MULTI-MODEL XENOBRANE CORTICAL STACK
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0

                // ── Left / Center: Vertical Depth Rail + Prompt Strip + 3D Cortical Stack + Token Filmstrip ──
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                    // Compact Multi-Model Query Prompt & Active Model Toggle Bar
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 40
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 8
                            spacing: 6

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26
                                radius: root.cornerRadius
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: flightPromptInput
                                    Component.onCompleted: cursorPosition = 0
                                    anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                                    text: "Explain how geometric symmetry unifies neural representations across architectures"
                                    font.pixelSize: 13; color: theme.textPrimary; clip: true
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    onAccepted: runFlightAction.run()
                                }
                            }

                            // Quick inline model-logo highlight chips (all highlighted models run the same prompt)
                            Row {
                                spacing: 4
                                Repeater {
                                    model: root.modelTabs
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool sel: root.selectedFlightModels.indexOf(modelData.id) >= 0
                                        readonly property color mCol: modelData.accent
                                        width: 28; height: 26; radius: root.cornerRadius
                                        color: sel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.24) : root.cellCol
                                        border.width: sel ? 1 : 0; border.color: Qt.rgba(mCol.r, mCol.g, mCol.b, .56)
                                        Image { anchors.centerIn: parent; width: 16; height: 16; source: modelData.logo; sourceSize: Qt.size(32, 32); opacity: sel ? 1.0 : 0.42 }
                                        HoverHandler { id: mfHov }
                                        ToolTip.visible: mfHov.hovered
                                        ToolTip.text: modelData.displayName + (sel ? qsTr(" (highlighted — will run in flight)") : qsTr(" (click to include in flight)"))
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                root.selectedFlightModels = root.toggleInList(root.selectedFlightModels, modelData.id)
                                                xenoCanvas.toggleModelVisibility(modelData.id)
                                            }
                                        }
                                    }
                                }
                            }

                            // Compact generation budget & thinking controls
                            XenoPill {
                                id: maxTokPill
                                text: root.flightMaxTokens + "t ▾"
                                active: false
                                activeColor: root.secondaryCol
                                tip: qsTr("Max generated tokens per highlighted model")
                                onClicked: maxTokMenu.open()
                                Menu {
                                    id: maxTokMenu
                                    y: maxTokPill.height + 4
                                    Repeater {
                                        model: [128, 256, 512, 1024]
                                        MenuItem {
                                            required property int modelData
                                            text: qsTr("%1 tokens").arg(modelData)
                                            checkable: true
                                            checked: root.flightMaxTokens === modelData
                                            onTriggered: root.flightMaxTokens = modelData
                                        }
                                    }
                                }
                            }

                            XenoPill {
                                text: qsTr("Think")
                                active: root.flightEnableThinking
                                activeColor: "#EC4899"
                                tip: qsTr("Enable model reasoning / thinking tokens during multi-model flight")
                                onClicked: root.flightEnableThinking = !root.flightEnableThinking
                            }

                            Rectangle {
                                id: runFlightBtn
                                Layout.preferredHeight: 26; Layout.preferredWidth: runFlTxt.implicitWidth + 18
                                radius: root.cornerRadius
                                color: engine.xenoFlightBusy ? root.cellCol : root.accentCol
                                Text {
                                    id: runFlTxt; anchors.centerIn: parent
                                    text: engine.xenoFlightBusy ? qsTr("Running…") : qsTr("Run flight")
                                    font.pixelSize: 13; font.weight: Font.DemiBold
                                    color: engine.xenoFlightBusy ? theme.textMuted : root.accentFgCol
                                }
                                QtObject {
                                    id: runFlightAction
                                    function run() {
                                        root.outputsExpanded = true
                                        if (engine.connected) {
                                            var bid = ""
                                            if (xenoCanvas.bundleLoaded && xenoCanvas.bundleId !== "preview_atlas")
                                                bid = xenoCanvas.bundleId
                                            else if (engine.xenoBundles.length > 0 && root.activeBundle &&
                                                     root.activeBundle.bundle_id && root.activeBundle.bundle_id !== "preview_atlas")
                                                bid = root.activeBundle.bundle_id
                                            engine.startMultiModelFlight(
                                                bid, flightPromptInput.text,
                                                root.selectedFlightModels, root.flightMaxTokens,
                                                0.7, root.flightEnableThinking, true)
                                        } else {
                                            xenoCanvas.loadPreviewFlight(flightPromptInput.text, root.selectedFlightModels)
                                        }
                                    }
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    enabled: !engine.xenoFlightBusy
                                    onClicked: runFlightAction.run()
                                }
                            }

                            XenoPill {
                                visible: engine.xenoFlightBusy
                                text: qsTr("Stop")
                                active: true
                                activeColor: "#EF4444"
                                tip: qsTr("Cancel remaining models in this multi-model flight")
                                onClicked: engine.cancelMultiModelFlight()
                            }
                        }
                    }

                    // Middle Row: Far-Left Vertical Cortical Depth Rail + 3D Flat Cortical Stack Viewport
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 0

                        // ── Far-Left Vertical Cortical Layer Depth Rail (width: 92) ──────────────
                        Rectangle {
                            Layout.preferredWidth: 92
                            Layout.fillHeight: true
                            color: root.panelCol

                            WheelHandler {
                                enabled: xenoCanvas.numTaps > 1
                                onWheel: function(ev) {
                                    var dy = ev.angleDelta.y
                                    if (Math.abs(dy) > 0)
                                        xenoCanvas.stepDepth((dy / 120.0) * 0.40)
                                }
                            }

                            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: root.borderCol }

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 5; anchors.rightMargin: 6
                                anchors.topMargin: 8; anchors.bottomMargin: 8
                                spacing: 6

                                Text {
                                    Layout.fillWidth: true; horizontalAlignment: Text.AlignHCenter
                                    text: qsTr("Depth")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: "#7DD3FC"
                                }

                                Rectangle {
                                    Layout.fillWidth: true; height: 24; radius: root.cornerRadius
                                    color: root.cellCol; border.width: 1; border.color: root.accentCol
                                    Text {
                                        anchors.centerIn: parent; width: parent.width - 6
                                        horizontalAlignment: Text.AlignHCenter; elide: Text.ElideRight
                                        text: root.layerLabelAt(Math.round(xenoCanvas.depthT))
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: "#FDE047"
                                    }
                                }

                                RowLayout {
                                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 2

                                    Slider {
                                        orientation: Qt.Vertical
                                        Layout.fillHeight: true; Layout.preferredWidth: 24
                                        topPadding: 8; bottomPadding: 8; leftPadding: 2; rightPadding: 2
                                        from: 0.0
                                        to: Math.max(1.0, xenoCanvas.numTaps - 1)
                                        stepSize: 0.02
                                        value: xenoCanvas.depthT
                                        enabled: xenoCanvas.numTaps > 1
                                        onMoved: xenoCanvas.depthT = value
                                    }

                                    Item {
                                        id: xenoTickCol
                                        Layout.fillWidth: true; Layout.fillHeight: true

                                        Repeater {
                                            model: Math.max(1, xenoCanvas.numTaps)
                                            delegate: Rectangle {
                                                readonly property int nL: Math.max(1, xenoCanvas.numTaps)
                                                readonly property int layerIdx: (nL - 1) - index
                                                readonly property int curIdx: Math.round(xenoCanvas.depthT)
                                                readonly property bool isCur: layerIdx === curIdx
                                                readonly property bool isUp: layerIdx === curIdx + 1
                                                readonly property bool isDn: layerIdx === curIdx - 1
                                                readonly property real frac: nL > 1 ? (index / (nL - 1)) : 0.5

                                                width: xenoTickCol.width
                                                height: Math.min(20, Math.max(14, (xenoTickCol.height - 16) / nL))
                                                y: 8 + frac * Math.max(0, xenoTickCol.height - 16 - height)
                                                radius: 3
                                                color: isCur
                                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28)
                                                       : (xtMa.containsMouse ? root.cellCol : "transparent")

                                                Rectangle {
                                                    visible: isCur
                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                    width: 2; radius: 1; color: root.accentCol
                                                }
                                                Text {
                                                    anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 2
                                                    verticalAlignment: Text.AlignVCenter; elide: Text.ElideRight
                                                    text: root.layerLabelAt(layerIdx)
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    font.bold: isCur || isUp || isDn
                                                    color: isCur ? "#FDE047"
                                                                 : (isUp ? "#38BDF8"
                                                                         : (isDn ? "#FA7A6B"
                                                                                 : (xtMa.containsMouse ? theme.textPrimary : theme.textMuted)))
                                                }
                                                MouseArea {
                                                    id: xtMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                                    onClicked: xenoCanvas.depthT = layerIdx
                                                }
                                            }
                                        }
                                    }
                                }

                                XenoPill {
                                    Layout.fillWidth: true
                                    text: xenoCanvas.sweepingLayers ? qsTr("Stop") : qsTr("↕ Sweep")
                                    active: xenoCanvas.sweepingLayers
                                    activeColor: "#38BDF8"
                                    pillEnabled: xenoCanvas.numTaps > 1
                                    tip: qsTr("Continuously sweep up and down the synchronized cross-model cortical stack")
                                    onClicked: xenoCanvas.toggleSweepLayers()
                                }
                            }
                        }

                        // ── 3D Flat Cortical Stack / 3D Planet / All-Autobranes Grid Viewport ──
                        Item {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true

                            XenobraneStudioItem {
                                id: xenoCanvas
                                visible: !root.inAutobraneGrid
                                anchors.fill: parent
                                anchors.topMargin: tools.in3D ? 0 : xenoTopHud.y + xenoTopHud.height + 2
                            }

                            // Floating Top HUD Control & Camera Strip (matching LeChatonFat!)
                            ReadoutPointer {
                                objectName: "xenoReadoutPointer"
                                active: !root.inAutobraneGrid
                                surface: xenoCanvas
                                multiModel: true
                            }

                            // ── All-Autobranes Live Multi-Pane Grid (one distinct Autobrane per highlighted model) ──
                            Rectangle {
                                id: autobraneGridHost
                                objectName: "autobraneGridView"
                                visible: root.inAutobraneGrid
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.topMargin: 6
                                anchors.leftMargin: 8
                                anchors.rightMargin: 8
                                anchors.bottomMargin: 6
                                color: root.groundCol

                                Flickable {
                                    id: autobraneGridFlick
                                    anchors.fill: parent
                                    clip: true
                                    contentWidth: width
                                    contentHeight: autobraneGrid.implicitHeight + 8
                                    boundsBehavior: Flickable.StopAtBounds
                                    ScrollBar.vertical: ScrollBar {}

                                    GridLayout {
                                        id: autobraneGrid
                                        width: autobraneGridFlick.width
                                        columnSpacing: 8
                                        rowSpacing: 8
                                        readonly property int tileCount: xenoCanvas.modelOutputs.length
                                        columns: tileCount <= 1 ? 1 : (tileCount <= 4 ? (width >= 520 ? 2 : 1) : (width >= 920 ? 3 : (width >= 520 ? 2 : 1)))
                                        readonly property int rows: Math.max(1, Math.ceil(tileCount / Math.max(1, columns)))
                                        readonly property int tileHeight: Math.max(155, Math.min(340, Math.floor((autobraneGridFlick.height - (rows - 1) * 8 - 4) / rows)))

                                        Repeater {
                                            model: xenoCanvas.modelOutputs
                                            delegate: Rectangle {
                                                id: autoTileCard
                                                required property var modelData
                                                readonly property var pal: theme.paletteForId(modelData.model_id)
                                                readonly property color mCol: modelData.color || (pal ? pal.accent : root.secondaryCol)
                                                readonly property bool isFocused: xenoCanvas.focusModel === modelData.model_id

                                                objectName: "autobraneTileCard_" + modelData.model_id
                                                Layout.fillWidth: true
                                                Layout.preferredHeight: autobraneGrid.tileHeight
                                                radius: root.cornerRadius
                                                color: root.panelCol
                                                border.width: isFocused ? 1.5 : 1
                                                border.color: isFocused ? mCol : root.borderCol
                                                clip: true

                                                ColumnLayout {
                                                    anchors.fill: parent
                                                    spacing: 0

                                                    Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 2; color: autoTileCard.mCol }

                                                    // Card header
                                                    Rectangle {
                                                        Layout.fillWidth: true
                                                        Layout.preferredHeight: 28
                                                        color: root.cellCol
                                                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                                        RowLayout {
                                                            anchors.fill: parent
                                                            anchors.leftMargin: 7; anchors.rightMargin: 6
                                                            spacing: 6

                                                            Image {
                                                                visible: !!autoTileCard.pal && !!autoTileCard.pal.logo && autoTileCard.pal.logo.length > 0
                                                                source: (autoTileCard.pal && autoTileCard.pal.logo) ? autoTileCard.pal.logo : ""
                                                                Layout.preferredWidth: 14; Layout.preferredHeight: 14
                                                                sourceSize: Qt.size(28, 28)
                                                            }
                                                            Text {
                                                                text: modelData.display_name || modelData.model_id
                                                                font.pixelSize: 12; font.weight: Font.DemiBold
                                                                color: theme.textPrimary
                                                                elide: Text.ElideRight
                                                            }
                                                            Rectangle {
                                                                height: 17; width: tagLbl.implicitWidth + 10; radius: 3
                                                                color: autoTile.hasDistinctAutobrane
                                                                       ? Qt.rgba(autoTileCard.mCol.r, autoTileCard.mCol.g, autoTileCard.mCol.b, 0.16)
                                                                       : root.groundCol
                                                                border.width: 1
                                                                border.color: autoTile.hasDistinctAutobrane
                                                                              ? Qt.rgba(autoTileCard.mCol.r, autoTileCard.mCol.g, autoTileCard.mCol.b, 0.55)
                                                                              : root.borderCol
                                                                Text {
                                                                    id: tagLbl; anchors.centerIn: parent
                                                                    text: autoTile.braneTag || qsTr("Autobrane")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: autoTile.hasDistinctAutobrane ? Qt.lighter(autoTileCard.mCol, 1.45) : theme.textMuted
                                                                }
                                                            }
                                                            Item { Layout.fillWidth: true }
                                                            Text {
                                                                visible: autoTile.depthLabel.length > 0
                                                                text: autoTile.depthLabel
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: "#FDE68A"
                                                            }
                                                            Text {
                                                                visible: autoTile.outOfBrane >= 0
                                                                text: qsTr("OOB %1%").arg(Math.round(autoTile.outOfBrane * 100))
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: root.oobBadgeColor(autoTile.outOfBrane)
                                                            }
                                                            Rectangle {
                                                                height: 18; width: inspTxt.implicitWidth + 10; radius: 3
                                                                color: root.groundCol; border.width: 1; border.color: autoTileCard.mCol
                                                                Text {
                                                                    id: inspTxt; anchors.centerIn: parent
                                                                    text: qsTr("Inspect 3D →")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: theme.textPrimary
                                                                }
                                                                MouseArea {
                                                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                                    onClicked: {
                                                                        root.autobraneGridView = false
                                                                        xenoCanvas.openModelAutobrane(modelData.model_id)
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }

                                                    // Live 2D distinct Autobrane Concept Map tile
                                                    AutobraneTile {
                                                        id: autoTile
                                                        Layout.fillWidth: true
                                                        Layout.fillHeight: true
                                                        studio: xenoCanvas
                                                        modelId: modelData.model_id
                                                        onInspectRequested: function(mid) {
                                                            root.autobraneGridView = false
                                                            xenoCanvas.openModelAutobrane(mid)
                                                        }
                                                    }

                                                    // Card footer
                                                    Rectangle {
                                                        Layout.fillWidth: true
                                                        Layout.preferredHeight: 22
                                                        color: root.cellCol
                                                        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

                                                        RowLayout {
                                                            anchors.fill: parent
                                                            anchors.leftMargin: 7; anchors.rightMargin: 7
                                                            spacing: 6

                                                            Text {
                                                                Layout.fillWidth: true
                                                                elide: Text.ElideRight
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: autoTile.hoverTip.length > 0 ? "#FCE8B8" : theme.textPrimary
                                                                text: autoTile.hoverTip.length > 0
                                                                      ? autoTile.hoverTip
                                                                      : (autoTile.topConcept.length > 0
                                                                         ? (autoTile.topConcept + "  ·  cos " + autoTile.peakCosine.toFixed(3))
                                                                         : root.stateLabel(modelData.state))
                                                            }
                                                            Text {
                                                                visible: autoTile.tokenText.length > 0
                                                                Layout.maximumWidth: 96
                                                                elide: Text.ElideRight
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: "#7DD3FC"
                                                                text: "\"" + autoTile.tokenText + "\""
                                                            }
                                                            Text {
                                                                visible: Number(modelData.generated_tokens || 0) > 0
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: theme.textMuted
                                                                text: qsTr("%1 tok").arg(modelData.generated_tokens)
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            Rectangle {
                                id: xenoTopHud
                                anchors.top: parent.top
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.margins: 8
                                height: xenoTopFlow.implicitHeight + 10
                                radius: root.cornerRadius
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
                                border.width: 1; border.color: root.borderCol

                                Flow {
                                    id: xenoTopFlow
                                    anchors.fill: parent; anchors.margins: 5
                                    spacing: 6

                                    // Brane Space Switcher: Shared Xenobrane Consensus vs Distinct Per-Model Autobranes
                                    Row {
                                        spacing: 3
                                        XenoPill {
                                            objectName: "space_xenobrane"
                                            text: qsTr("Xenobrane")
                                            active: xenoCanvas.braneSpace === "xenobrane"
                                            activeColor: root.accentCol
                                            tip: qsTr("Shared cross-model Xenobrane consensus atlas (Procrustes-aligned)")
                                            onClicked: xenoCanvas.openXenobraneView()
                                        }
                                        XenoPill {
                                            objectName: "space_autobranes"
                                            text: qsTr("Autobranes (%1)").arg(Math.max(1, xenoCanvas.modelOutputs.length))
                                            active: xenoCanvas.braneSpace === "autobrane"
                                            activeColor: root.secondaryCol
                                            tip: qsTr("Inspect every highlighted model's own distinct Autobrane for this prompt")
                                            onClicked: {
                                                root.autobraneGridView = true
                                                if (xenoCanvas.braneSpace !== "autobrane")
                                                    xenoCanvas.braneSpace = "autobrane"
                                            }
                                        }
                                    }

                                    Rectangle { width: 1; height: 18; y: 3; color: root.borderCol }

                                    // Distinct Autobrane selector pills (All Grid vs single model)
                                    Row {
                                        visible: xenoCanvas.braneSpace === "autobrane"
                                        spacing: 3
                                        XenoPill {
                                            objectName: "autobraneGridBtn"
                                            text: qsTr("All grid")
                                            active: root.autobraneGridView
                                            activeColor: "#38BDF8"
                                            tip: qsTr("Show all highlighted models' distinct Autobranes side-by-side")
                                            onClicked: root.autobraneGridView = true
                                        }
                                        Repeater {
                                            model: xenoCanvas.modelOutputs
                                            delegate: XenoPill {
                                                required property var modelData
                                                text: (modelData.display_name || modelData.model_id).split(" ")[0]
                                                active: !root.autobraneGridView && xenoCanvas.focusModel === modelData.model_id
                                                activeColor: modelData.color || root.secondaryCol
                                                tip: qsTr("Inspect %1's distinct Autobrane in 3D / Map / Layers").arg(modelData.display_name || modelData.model_id)
                                                onClicked: {
                                                    root.autobraneGridView = false
                                                    xenoCanvas.openModelAutobrane(modelData.model_id)
                                                }
                                            }
                                        }
                                        XenoPill {
                                            visible: !root.autobraneGridView && xenoCanvas.focusModel.length > 0
                                            text: qsTr("Tab →")
                                            active: false
                                            activeColor: root.secondaryCol
                                            tip: qsTr("Jump to this model's dedicated Autobrane studio tab")
                                            onClicked: root.navigateToModelAutobrane(xenoCanvas.focusModel)
                                        }
                                    }

                                    FlightTools {
                                        id: tools
                                        objectName: "flightTools"
                                        visible: !root.inAutobraneGrid
                                        surface: xenoCanvas
                                        multiModel: true
                                        accent: xenoCanvas.braneSpace === "autobrane" ? root.secondaryCol : root.accentCol
                                    }

                                    XenoPill {
                                        visible: root.inAutobraneGrid
                                        text: qsTr("Inspector")
                                        active: tools.showInspector
                                        activeColor: root.secondaryCol
                                        onClicked: tools.toggleInspector()
                                    }

                                    Text {
                                        visible: !root.inAutobraneGrid
                                        height: 24; verticalAlignment: Text.AlignVCenter
                                        color: theme.textMuted; font.pixelSize: 11
                                        text: xenoCanvas.kDim + "D" +
                                              (xenoCanvas.meanLayoutFidelity >= 0 ? qsTr(" · Fidelity %1%").arg(Math.round(xenoCanvas.meanLayoutFidelity * 100)) : "") +
                                              (xenoCanvas.liveOutOfBrane >= 0 ? qsTr(" · Outside %1%").arg(Math.round(xenoCanvas.liveOutOfBrane * 100)) : "")
                                    }

                                    // Brane Identity / Consensus Alignment Status Badge
                                    Rectangle {
                                        height: 24; width: alignBadgeTxt.implicitWidth + 14
                                        radius: root.cornerRadius
                                        color: xenoCanvas.braneSpace === "autobrane"
                                               ? "#102133"
                                               : (xenoCanvas.bundleLoaded ? "#14261C" : root.cellCol)
                                        border.width: 1
                                        border.color: xenoCanvas.braneSpace === "autobrane"
                                                      ? "#38BDF8"
                                                      : (xenoCanvas.bundleLoaded ? "#22C55E" : "#D49A4C")
                                        Text {
                                            id: alignBadgeTxt; anchors.centerIn: parent
                                            font.pixelSize: 11; font.weight: Font.Medium
                                            color: xenoCanvas.braneSpace === "autobrane"
                                                   ? "#7DD3FC"
                                                   : (xenoCanvas.bundleLoaded ? "#86EFAC" : "#F5D08E")
                                            text: {
                                                if (xenoCanvas.braneSpace === "autobrane") {
                                                    return root.inAutobraneGrid
                                                           ? qsTr("Distinct Autobranes · Synchronized depth & token")
                                                           : xenoCanvas.activeBraneKind
                                                }
                                                var nM = (root.activeBundle.member_names || []).length
                                                if (nM < 2 || root.activeBundle.cka_matrix?.length !== nM * nM ||
                                                    root.activeBundle.mnn25_matrix?.length !== nM * nM)
                                                    return qsTr("Xenobrane · Alignment unavailable")
                                                var cka = root.meanOffDiag(root.activeBundle.cka_matrix, nM)
                                                var mnn = root.meanOffDiag(root.activeBundle.mnn25_matrix, nM)
                                                return (root.openedBundle ? qsTr("Xeno") : engine.xenoBundles.length ? qsTr("Xeno") : qsTr("Preview")) +
                                                       " · CKA " + cka.toFixed(2) + " · MNN " + mnn.toFixed(2)
                                            }
                                        }
                                    }

                                    // Active Armed/Locked Shared Pins Badge
                                    XenoPill {
                                        visible: xenoCanvas.pins.length > 0 && !root.inAutobraneGrid
                                        text: qsTr("%1 pinned ×").arg(xenoCanvas.pins.length)
                                        active: true
                                        activeColor: "#FBBF24"
                                        tip: qsTr("Shared Xenobrane pins ready to port — click to clear all pins")
                                        onClicked: xenoCanvas.clearPins()
                                    }
                                }
                            }

                            // Live Flight HUD Title Pill
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.topMargin: 6; anchors.leftMargin: 8
                                height: 22
                                width: Math.min(parent.width - 24, xHudTitleTxt.implicitWidth + 16)
                                radius: root.cornerRadius
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.86)
                                border.width: 1; border.color: root.borderCol
                                Text {
                                    id: xHudTitleTxt; anchors.centerIn: parent
                                    width: parent.width - 12; elide: Text.ElideRight
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    text: xenoCanvas.hudTitle
                                }
                            }

                            // Bottom-Left Floating Cortical Stack Legend Card
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D && tools.showLegend
                                anchors.left: parent.left; anchors.bottom: parent.bottom; anchors.margins: 8
                                width: xLegendCol.implicitWidth + 16; height: xLegendCol.implicitHeight + 12
                                radius: root.cornerRadius
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.88)
                                border.width: 1; border.color: root.borderCol

                                ColumnLayout {
                                    id: xLegendCol; anchors.centerIn: parent; spacing: 3
                                    RowLayout {
                                        spacing: 6
                                        Rectangle {
                                            width: 18; height: 6; radius: 2
                                            gradient: Gradient {
                                                orientation: Gradient.Horizontal
                                                GradientStop { position: 0.0; color: "#1A1E38" }
                                                GradientStop { position: 0.45; color: "#C23842" }
                                                GradientStop { position: 0.80; color: "#F59E0B" }
                                                GradientStop { position: 1.0; color: "#FFF2B2" }
                                            }
                                        }
                                        Text { text: qsTr("Solid 3D Brane · Consensus / Active Layer"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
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
                                        Text { text: qsTr("Canopy · Per-Model Ribbons · Depth Pillar"); font.family: "monospace"; font.pixelSize: 10; color: "#F5D08E" }
                                    }
                                    Text {
                                        text: xenoCanvas.fullStack
                                              ? qsTr("Scroll: Scrub Stack · Drag 3D Orb ↑/↓: Sculpt · Shift+Click: Drop Pin")
                                              : qsTr("Hover: Focus Spike · Shift+Click: Drop +β Pin · Right-Click: Drop −β Ablate")
                                        font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                    }
                                }
                            }

                            // Bottom-Right Floating Hover Concept Callout Pill
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D && xenoCanvas.hoverText.length > 0
                                anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 8
                                height: 24
                                width: Math.min(parent.width - 280, xHovTxt.implicitWidth + 16)
                                radius: root.cornerRadius
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                                border.width: 1; border.color: "#F59E0B"
                                Text {
                                    id: xHovTxt; anchors.centerIn: parent
                                    width: parent.width - 12; elide: Text.ElideRight
                                    text: xenoCanvas.hoverText
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#FCE8B8"
                                }
                            }
                        }
                    }

                    // ── Bottom Interactive Token Ribbon & Flight Playback Deck (height: 68) ──────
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

                            // Interactive Clickable Multi-Model Token Ribbon
                            ListView {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 22
                                orientation: ListView.Horizontal
                                clip: true
                                spacing: 3
                                model: xenoCanvas.flightTokens

                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isCur: Math.round(xenoCanvas.playT) === modelData.idx
                                    readonly property bool isPromptTok: !!modelData.isPrompt
                                    height: 20
                                    width: Math.max(20, xtLbl.implicitWidth + 10)
                                    radius: 3
                                    color: isCur
                                           ? "#F59E0B"
                                           : (modelData.thinking
                                              ? Qt.rgba(0.91, 0.47, 0.66, 0.16)
                                              : (isPromptTok
                                                 ? Qt.rgba(0.58, 0.64, 0.72, 0.14)
                                                 : Qt.rgba(0.22, 0.74, 0.97, 0.16)))
                                    border.width: 1
                                    border.color: isCur ? "#FFFBEB" : (modelData.thinking ? "#C9628B" : (isPromptTok ? "#334155" : root.borderCol))

                                    Text {
                                        id: xtLbl; anchors.centerIn: parent
                                        text: modelData.tok
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: isCur
                                        color: isCur ? "#070912" : (modelData.thinking ? "#F7CFE0" : (isPromptTok ? theme.textMuted : theme.textPrimary))
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: xenoCanvas.jumpToToken(modelData.idx)
                                    }
                                }
                            }

                            // Playback Controls + Scrubber + Port Shortcut
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 5

                                XenoPill {
                                    text: xenoCanvas.playingFlight ? qsTr("Pause") : qsTr("▶ Play")
                                    active: xenoCanvas.playingFlight
                                    activeColor: "#F59E0B"
                                    pillEnabled: xenoCanvas.tokenCount > 1
                                    onClicked: xenoCanvas.togglePlayFlight()
                                }
                                XenoPill {
                                    visible: !root.inAutobraneGrid && tools.in3D
                                    text: xenoCanvas.playingOrbit ? qsTr("Pause orbit") : qsTr("Orbit")
                                    active: xenoCanvas.playingOrbit
                                    activeColor: "#F472B6"
                                    pillEnabled: xenoCanvas.numTaps > 1
                                    onClicked: xenoCanvas.togglePlayOrbit()
                                }

                                Slider {
                                    Layout.fillWidth: true
                                    from: 0
                                    to: Math.max(1, xenoCanvas.tokenCount - 1)
                                    value: xenoCanvas.playT
                                    enabled: xenoCanvas.tokenCount > 1
                                    onMoved: xenoCanvas.playT = value
                                }

                                Text {
                                    Layout.maximumWidth: Math.max(82, root.width - (tools.showInspector ? 980 : 626))
                                    elide: Text.ElideMiddle
                                    text: xenoCanvas.stepLabel
                                    HoverHandler { id: stepHover }
                                    ToolTip.visible: truncated && stepHover.hovered
                                    ToolTip.text: text
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: "#FDE68A"
                                }

                                Rectangle { width: 1; height: 20; color: root.borderCol }

                                XenoPill {
                                    text: root.subView === 2 ? qsTr("← Display") : qsTr("Port pins (%1) →").arg(xenoCanvas.pins.length)
                                    active: xenoCanvas.pins.length > 0
                                    activeColor: "#34D399"
                                    onClicked: root.subView = (root.subView === 2 ? 1 : 2)
                                }

                                XenoPill {
                                    text: qsTr("Clear")
                                    pillEnabled: xenoCanvas.tokenCount > 0
                                    onClicked: xenoCanvas.clearFlight()
                                }
                            }
                        }
                    }

                    // ── Bottom Relative Model Outputs Deck (collapsible & drag-resizable) ────────
                    Rectangle {
                        id: outputsDeck
                        objectName: "outputsDeck"
                        Layout.fillWidth: true
                        Layout.preferredHeight: root.outputsExpanded ? (34 + root.outputsHeight) : 32
                        color: root.panelCol
                        clip: true

                        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

                        // Drag-to-resize top splitter when expanded
                        MouseArea {
                            visible: root.outputsExpanded
                            anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                            height: 6; z: 5
                            cursorShape: Qt.SizeVerCursor
                            property real startY: 0
                            property int startH: 196
                            onPressed: function(ev) {
                                startY = mapToItem(root, ev.x, ev.y).y
                                startH = root.outputsHeight
                            }
                            onPositionChanged: function(ev) {
                                const curY = mapToItem(root, ev.x, ev.y).y
                                const maxH = Math.max(150, Math.min(420, Math.round(root.height * 0.50)))
                                root.outputsHeight = Math.max(120, Math.min(maxH, Math.round(startH + (startY - curY))))
                            }
                        }

                        ColumnLayout {
                            anchors.fill: parent
                            spacing: 0

                            // Header Strip (32px)
                            Rectangle {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 32
                                color: root.cellCol
                                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8; anchors.rightMargin: 8
                                    spacing: 6

                                    Text {
                                        text: qsTr("Relative outputs")
                                        font.pixelSize: 12; font.weight: Font.DemiBold
                                        color: theme.textPrimary
                                    }

                                    Rectangle {
                                        height: 18; width: outCntTxt.implicitWidth + 10; radius: 3
                                        color: root.groundCol; border.width: 1
                                        border.color: engine.xenoFlightBusy ? "#4ADE80" : root.borderCol
                                        Text {
                                            id: outCntTxt; anchors.centerIn: parent
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: engine.xenoFlightBusy ? "#86EFAC" : theme.textMuted
                                            text: {
                                                if (engine.xenoFlightBusy && engine.xenoFlightJob) {
                                                    const job = engine.xenoFlightJob
                                                    let done = Number(job.completed_models || 0)
                                                    let tot = Number(job.total_models || 0)
                                                    if (tot === 0 && job.models && job.models.length > 0) {
                                                        tot = job.models.length
                                                        done = 0
                                                        for (let i = 0; i < job.models.length; ++i) {
                                                            const ms = job.models[i].state
                                                            if (ms === "done" || ms === "error" || ms === "cancelled") ++done
                                                        }
                                                    }
                                                    if (tot === 0) tot = root.selectedFlightModels.length
                                                    return qsTr("%1 / %2 done").arg(done).arg(tot)
                                                }
                                                return qsTr("%1 models").arg(xenoCanvas.modelOutputs.length)
                                            }
                                        }
                                    }

                                    // Live progress status when running
                                    Text {
                                        visible: engine.xenoFlightBusy || xenoCanvas.activePrompt.length > 0
                                        Layout.fillWidth: true
                                        elide: Text.ElideRight
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: engine.xenoFlightBusy ? "#7DD3FC" : theme.textMuted
                                        text: {
                                            if (engine.xenoFlightBusy && engine.xenoFlightJob) {
                                                const job = engine.xenoFlightJob
                                                const activeMid = job.active_model || job.active_model_id || ""
                                                if (activeMid.length > 0) {
                                                    const st = job.active_state || job.state || "running"
                                                    return qsTr("Active: %1 (%2)…").arg(activeMid, root.stateLabel(st))
                                                }
                                            }
                                            if (xenoCanvas.activePrompt.length > 0)
                                                return qsTr("Prompt: \"%1\"").arg(xenoCanvas.activePrompt)
                                            return ""
                                        }
                                    }
                                    Item { visible: !engine.xenoFlightBusy && xenoCanvas.activePrompt.length === 0; Layout.fillWidth: true }

                                    // Thin live progress bar while running
                                    Rectangle {
                                        visible: engine.xenoFlightBusy
                                        Layout.preferredWidth: 72; Layout.preferredHeight: 6; radius: 3
                                        color: root.groundCol; border.width: 1; border.color: root.borderCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            radius: 2; color: "#38BDF8"
                                            width: parent.width * Math.max(0.06, Math.min(1.0, Number((engine.xenoFlightJob && engine.xenoFlightJob.progress) || 0.08)))
                                        }
                                    }

                                    XenoPill {
                                        visible: root.outputsExpanded
                                        objectName: "outputsLayoutSide"
                                        text: qsTr("Side-by-side")
                                        active: root.outputsLayout === "side"
                                        activeColor: root.secondaryCol
                                        onClicked: root.outputsLayout = "side"
                                    }
                                    XenoPill {
                                        visible: root.outputsExpanded
                                        objectName: "outputsLayoutFocus"
                                        text: qsTr("Focused")
                                        active: root.outputsLayout === "focus"
                                        activeColor: root.secondaryCol
                                        onClicked: root.outputsLayout = "focus"
                                    }
                                    XenoPill {
                                        visible: root.outputsExpanded
                                        text: qsTr("Reasoning")
                                        active: root.outputsShowThinking
                                        activeColor: "#EC4899"
                                        onClicked: root.outputsShowThinking = !root.outputsShowThinking
                                    }
                                    XenoPill {
                                        objectName: "outputsToggleBtn"
                                        text: root.outputsExpanded ? qsTr("▾ Hide") : qsTr("▴ Show outputs")
                                        active: root.outputsExpanded
                                        activeColor: root.accentCol
                                        onClicked: root.outputsExpanded = !root.outputsExpanded
                                    }
                                }
                            }

                            // Outputs Body — Side-by-Side Relative Comparison Cards
                            Item {
                                visible: root.outputsExpanded && root.outputsLayout === "side"
                                Layout.fillWidth: true
                                Layout.fillHeight: true

                                Flickable {
                                    id: outputsFlick
                                    anchors.fill: parent
                                    anchors.margins: 6
                                    clip: true
                                    contentWidth: Math.max(width, outputsRow.implicitWidth)
                                    contentHeight: height
                                    boundsBehavior: Flickable.StopAtBounds
                                    ScrollBar.horizontal: ScrollBar {}

                                    Row {
                                        id: outputsRow
                                        height: outputsFlick.height
                                        spacing: 8

                                        Repeater {
                                            model: xenoCanvas.modelOutputs
                                            delegate: Rectangle {
                                                id: outCard
                                                required property var modelData
                                                readonly property var pal: theme.paletteForId(modelData.model_id)
                                                readonly property color mCol: modelData.color || (pal ? pal.accent : root.secondaryCol)
                                                readonly property bool isFocused: xenoCanvas.focusModel === modelData.model_id
                                                readonly property int nCards: Math.max(1, xenoCanvas.modelOutputs.length)
                                                readonly property int visibleSlots: Math.min(4, nCards)
                                                readonly property string fullBody: {
                                                    if (modelData.error && modelData.error.length > 0)
                                                        return qsTr("Error: %1").arg(modelData.error)
                                                    var txt = ""
                                                    if (root.outputsShowThinking && modelData.reasoning_text && modelData.reasoning_text.length > 0)
                                                        txt += qsTr("[Thinking]\n%1\n\n").arg(modelData.reasoning_text)
                                                    if (modelData.output_text && modelData.output_text.length > 0)
                                                        txt += modelData.output_text
                                                    else if (modelData.state === "loading")
                                                        txt = qsTr("Loading %1 into VRAM…").arg(modelData.display_name || modelData.model_id)
                                                    else if (modelData.state === "queued")
                                                        txt = qsTr("Queued to run the same prompt…")
                                                    else if (modelData.state === "generating")
                                                        txt = qsTr("Generating response…")
                                                    else if (modelData.state === "extracting")
                                                        txt = qsTr("Capturing distinct Autobrane activations…")
                                                    else if (modelData.state === "cancelled")
                                                        txt = qsTr("Cancelled before completion.")
                                                    else
                                                        txt = qsTr("Click Run flight to generate this model's output and distinct Autobrane.")
                                                    return txt
                                                }

                                                objectName: "outputCard_" + modelData.model_id
                                                width: Math.max(248, Math.floor((outputsFlick.width - Math.max(0, visibleSlots - 1) * 8) / visibleSlots))
                                                height: outputsRow.height
                                                radius: root.cornerRadius
                                                color: root.groundCol
                                                border.width: isFocused ? 1.5 : 1
                                                border.color: (modelData.error && modelData.error.length > 0)
                                                              ? "#EF4444"
                                                              : (isFocused ? mCol : root.borderCol)
                                                clip: true

                                                ColumnLayout {
                                                    anchors.fill: parent
                                                    spacing: 0

                                                    Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 2; color: outCard.mCol }

                                                    // Card Header
                                                    Rectangle {
                                                        Layout.fillWidth: true
                                                        Layout.preferredHeight: 26
                                                        color: root.cellCol
                                                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                                        MouseArea {
                                                            anchors.fill: parent
                                                            cursorShape: Qt.PointingHandCursor
                                                            onClicked: xenoCanvas.focusModel = (xenoCanvas.focusModel === modelData.model_id && xenoCanvas.braneSpace === "xenobrane") ? "" : modelData.model_id
                                                        }

                                                        RowLayout {
                                                            anchors.fill: parent
                                                            anchors.leftMargin: 6; anchors.rightMargin: 5
                                                            spacing: 5

                                                            Image {
                                                                visible: !!outCard.pal && !!outCard.pal.logo && outCard.pal.logo.length > 0
                                                                source: (outCard.pal && outCard.pal.logo) ? outCard.pal.logo : ""
                                                                Layout.preferredWidth: 14; Layout.preferredHeight: 14
                                                                sourceSize: Qt.size(28, 28)
                                                            }
                                                            Text {
                                                                Layout.fillWidth: true
                                                                elide: Text.ElideRight
                                                                text: modelData.display_name || modelData.model_id
                                                                font.pixelSize: 11; font.weight: Font.DemiBold
                                                                color: theme.textPrimary
                                                            }
                                                            Rectangle {
                                                                height: 16; width: stTxt.implicitWidth + 8; radius: 3
                                                                color: root.groundCol
                                                                border.width: 1
                                                                border.color: root.stateColor(modelData.state, outCard.mCol)
                                                                Text {
                                                                    id: stTxt; anchors.centerIn: parent
                                                                    text: root.stateLabel(modelData.state)
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: root.stateColor(modelData.state, outCard.mCol)
                                                                }
                                                            }
                                                            Rectangle {
                                                                objectName: "openAutobrane_" + modelData.model_id
                                                                height: 17; width: abBtnTxt.implicitWidth + 8; radius: 3
                                                                color: Qt.rgba(outCard.mCol.r, outCard.mCol.g, outCard.mCol.b, 0.16)
                                                                border.width: 1; border.color: outCard.mCol
                                                                Text {
                                                                    id: abBtnTxt; anchors.centerIn: parent
                                                                    text: qsTr("Autobrane")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: theme.textPrimary
                                                                }
                                                                MouseArea {
                                                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                                    onClicked: {
                                                                        root.autobraneGridView = false
                                                                        xenoCanvas.openModelAutobrane(modelData.model_id)
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }

                                                    // Relative Metrics Strip (relative length bar, tokens, tok/s, elapsed, peak concept)
                                                    Rectangle {
                                                        Layout.fillWidth: true
                                                        Layout.preferredHeight: 20
                                                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.8)
                                                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                                        RowLayout {
                                                            anchors.fill: parent
                                                            anchors.leftMargin: 6; anchors.rightMargin: 6
                                                            spacing: 6

                                                            Text {
                                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                color: Qt.lighter(outCard.mCol, 1.4)
                                                                text: qsTr("%1 tok").arg(Number(modelData.generated_tokens || 0))
                                                            }
                                                            // Relative length bar vs longest highlighted model output
                                                            Rectangle {
                                                                Layout.preferredWidth: 42; Layout.preferredHeight: 5; radius: 2
                                                                color: root.cellCol
                                                                Rectangle {
                                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                                    radius: 2; color: outCard.mCol
                                                                    width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.rel_length_ratio || 0.0)))
                                                                }
                                                            }
                                                            Text {
                                                                visible: Number(modelData.decode_tps || 0) > 0.1
                                                                font.family: "monospace"; font.pixelSize: 9
                                                                color: "#86EFAC"
                                                                text: Number(modelData.decode_tps || 0).toFixed(1) + " t/s"
                                                            }
                                                            Text {
                                                                visible: Number(modelData.elapsed_ms || 0) > 0
                                                                font.family: "monospace"; font.pixelSize: 9
                                                                color: theme.textMuted
                                                                text: root.formatElapsed(modelData.elapsed_ms)
                                                            }
                                                            Text {
                                                                Layout.fillWidth: true
                                                                horizontalAlignment: Text.AlignRight
                                                                elide: Text.ElideRight
                                                                font.family: "monospace"; font.pixelSize: 9
                                                                color: "#FDE68A"
                                                                text: modelData.top_concept || ""
                                                            }
                                                        }
                                                    }

                                                    // Scrollable Response Text
                                                    Flickable {
                                                        id: cardBodyFlick
                                                        Layout.fillWidth: true
                                                        Layout.fillHeight: true
                                                        clip: true
                                                        contentWidth: width
                                                        contentHeight: cardBodyEdit.implicitHeight + 12
                                                        boundsBehavior: Flickable.StopAtBounds
                                                        ScrollBar.vertical: ScrollBar {}

                                                        TextEdit {
                                                            id: cardBodyEdit
                                                            x: 7; y: 5
                                                            width: cardBodyFlick.width - 14
                                                            readOnly: true
                                                            selectByMouse: true
                                                            wrapMode: TextEdit.Wrap
                                                            font.pixelSize: 12
                                                            color: (modelData.error && modelData.error.length > 0)
                                                                   ? "#FCA5A5"
                                                                   : ((modelData.output_text && modelData.output_text.length > 0) ? theme.textPrimary : theme.textMuted)
                                                            text: outCard.fullBody
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Outputs Body — Focused Single-Model Comparison View
                            RowLayout {
                                id: focusedOutputPane
                                visible: root.outputsExpanded && root.outputsLayout === "focus"
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                spacing: 0

                                readonly property var curOut: root.focusedOutputEntry()

                                // Left model list with relative token bars
                                ListView {
                                    Layout.preferredWidth: 168
                                    Layout.fillHeight: true
                                    clip: true
                                    spacing: 3
                                    topMargin: 5; bottomMargin: 5; leftMargin: 6; rightMargin: 4
                                    model: xenoCanvas.modelOutputs

                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property color mCol: modelData.color || root.secondaryCol
                                        readonly property bool isSel: focusedOutputPane.curOut && focusedOutputPane.curOut.model_id === modelData.model_id
                                        width: ListView.view.width - 10
                                        height: 36; radius: 3
                                        color: isSel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.16) : root.groundCol
                                        border.width: 1; border.color: isSel ? mCol : root.borderCol

                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 4; spacing: 2
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 3; color: mCol }
                                                Text {
                                                    Layout.fillWidth: true; elide: Text.ElideRight
                                                    text: modelData.display_name || modelData.model_id
                                                    font.pixelSize: 11; font.weight: isSel ? Font.DemiBold : Font.Normal
                                                    color: theme.textPrimary
                                                }
                                                Text {
                                                    text: qsTr("%1t").arg(Number(modelData.generated_tokens || 0))
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                }
                                            }
                                            Rectangle {
                                                Layout.fillWidth: true; Layout.preferredHeight: 4; radius: 2
                                                color: root.cellCol
                                                Rectangle {
                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                    radius: 2; color: mCol
                                                    width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.rel_length_ratio || 0.0)))
                                                }
                                            }
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: xenoCanvas.focusModel = modelData.model_id
                                        }
                                    }
                                }

                                Rectangle { Layout.preferredWidth: 1; Layout.fillHeight: true; color: root.borderCol }

                                // Right full focused output reader
                                ColumnLayout {
                                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                                    RowLayout {
                                        Layout.fillWidth: true; Layout.margins: 6; spacing: 8
                                        Text {
                                            text: focusedOutputPane.curOut ? (focusedOutputPane.curOut.display_name || focusedOutputPane.curOut.model_id) : qsTr("No model selected")
                                            font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary
                                        }
                                        Text {
                                            visible: !!focusedOutputPane.curOut
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                            text: focusedOutputPane.curOut
                                                  ? qsTr("%1 tok · %2 t/s · %3 · peak %4")
                                                        .arg(Number(focusedOutputPane.curOut.generated_tokens || 0))
                                                        .arg(Number(focusedOutputPane.curOut.decode_tps || 0).toFixed(1))
                                                        .arg(root.formatElapsed(focusedOutputPane.curOut.elapsed_ms) || "—")
                                                        .arg(focusedOutputPane.curOut.top_concept || "—")
                                                  : ""
                                        }
                                        Item { Layout.fillWidth: true }
                                        XenoPill {
                                            visible: !!focusedOutputPane.curOut
                                            text: qsTr("Inspect distinct Autobrane →")
                                            active: true
                                            activeColor: focusedOutputPane.curOut ? (focusedOutputPane.curOut.color || root.secondaryCol) : root.secondaryCol
                                            onClicked: if (focusedOutputPane.curOut) {
                                                root.autobraneGridView = false
                                                xenoCanvas.openModelAutobrane(focusedOutputPane.curOut.model_id)
                                            }
                                        }
                                    }

                                    Flickable {
                                        id: focusOutFlick
                                        Layout.fillWidth: true; Layout.fillHeight: true
                                        clip: true
                                        contentWidth: width
                                        contentHeight: focusOutEdit.implicitHeight + 14
                                        boundsBehavior: Flickable.StopAtBounds
                                        ScrollBar.vertical: ScrollBar {}

                                        TextEdit {
                                            id: focusOutEdit
                                            x: 8; y: 2
                                            width: focusOutFlick.width - 16
                                            readOnly: true
                                            selectByMouse: true
                                            wrapMode: TextEdit.Wrap
                                            font.pixelSize: 12
                                            color: theme.textPrimary
                                            text: {
                                                const o = focusedOutputPane.curOut
                                                if (!o) return ""
                                                if (o.error && o.error.length > 0) return qsTr("Error: %1").arg(o.error)
                                                var s = ""
                                                if (root.outputsShowThinking && o.reasoning_text && o.reasoning_text.length > 0)
                                                    s += qsTr("[Thinking]\n%1\n\n").arg(o.reasoning_text)
                                                if (o.output_text && o.output_text.length > 0) s += o.output_text
                                                else s = qsTr("Click Run flight to generate this model's output and distinct Autobrane.")
                                                return s
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                SelfiePanel { surface: xenoCanvas; workspace: root; multiModel: true }

                Connections {
                    target: xenoCanvas
                    function onPresentationChanged() {
                        if (xenoCanvas.probing) tools.showInspector = true
                    }
                }

                // Scrollable flight inspector
                Rectangle {
                    visible: tools.showInspector && !xenoCanvas.probing
                    Layout.preferredWidth: root.width < 1120 ? 310 : 354
                    Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: root.borderCol }

                    Flickable {
                        id: rail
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
                            spacing: 7

                            // Display options
                            Rectangle {
                                visible: root.subView === 1
                                Layout.fillWidth: true
                                id: displayCard
                                implicitHeight: xOpticsCol.implicitHeight + 14
                                radius: root.cornerRadius
                                color: root.cellCol
                                border.width: 1; border.color: root.borderCol

                                ColumnLayout {
                                    id: xOpticsCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 4

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: qsTr("Display"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                        Text {
                                            Layout.fillWidth: true
                                            text: xenoCanvas.activeBraneKind
                                            font.pixelSize: 11
                                            color: xenoCanvas.braneSpace === "autobrane" ? "#7DD3FC" : theme.textMuted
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

                                    RowLayout {
                                        visible: root.opticsExpanded && tools.in3D && !root.inAutobraneGrid
                                        Layout.fillWidth: true; spacing: 6
                                        Text { text: qsTr("Layer gap"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 67 }
                                        Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.08; to: 0.72; stepSize: 0.02; value: xenoCanvas.stackGap; onMoved: xenoCanvas.stackGap = value }
                                        Text { text: xenoCanvas.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                                    }
                                    RowLayout {
                                        visible: root.opticsExpanded
                                        Layout.fillWidth: true; spacing: 6
                                        Text { text: qsTr("Smoothing"); font.pixelSize: 11; color: theme.textMuted; Layout.preferredWidth: 67 }
                                        Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.0; to: 0.85; stepSize: 0.05; value: xenoCanvas.emaBeta; onMoved: xenoCanvas.emaBeta = value }
                                        Text { text: xenoCanvas.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                                    }
                                    RowLayout {
                                        visible: root.opticsExpanded
                                        Layout.fillWidth: true; spacing: 6
                                        Text { text: qsTr("Speed"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                        Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.2; to: 3.5; stepSize: 0.1; value: xenoCanvas.flightSpeed; onMoved: xenoCanvas.flightSpeed = value }
                                        Text { text: xenoCanvas.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                                    }
                                    RowLayout {
                                        visible: root.opticsExpanded && (tools.terrain || root.inAutobraneGrid)
                                        Layout.fillWidth: true; spacing: 6
                                        Text { text: qsTr("Sharpness"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                        Slider { Layout.fillWidth: true; implicitHeight: 19; from: 3.0; to: 24.0; stepSize: 0.5; value: xenoCanvas.fmriSharpness; onMoved: xenoCanvas.fmriSharpness = value }
                                        Text { text: xenoCanvas.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                                    }
                                    RowLayout {
                                        visible: root.opticsExpanded && tools.in3D && !root.inAutobraneGrid
                                        Layout.fillWidth: true; spacing: 6
                                        Text { text: qsTr("Wire"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                        Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.3; to: 3.5; stepSize: 0.1; value: xenoCanvas.wireBoldness; onMoved: xenoCanvas.wireBoldness = value }
                                        Text { text: xenoCanvas.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                                    }

                                    // LeChatonFat Toggle Pills Grid (SPIN defaults to OFF!)
                                    Flow {
                                        Layout.fillWidth: true; spacing: 4
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Ghosts ±1"); active: xenoCanvas.showAdjGhosts; activeColor: "#38BDF8"; onClicked: xenoCanvas.showAdjGhosts = !xenoCanvas.showAdjGhosts }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Canopy");       active: xenoCanvas.showWire;      activeColor: "#FDE047"; onClicked: xenoCanvas.showWire = !xenoCanvas.showWire }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Ribbon");       active: xenoCanvas.showRibbons;   activeColor: "#E4B267"; onClicked: xenoCanvas.showRibbons = !xenoCanvas.showRibbons }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Pillar");       active: xenoCanvas.showPillar;    activeColor: "#F472B6"; onClicked: xenoCanvas.showPillar = !xenoCanvas.showPillar }
                                        XenoPill {
                                            visible: tools.in3D && !root.inAutobraneGrid
                                            text: qsTr("Fidelity")
                                            active: xenoCanvas.showFidelityOverlay
                                            activeColor: root.fidelityBadgeColor(root.activeMeanFidelity)
                                            tip: qsTr("Show local layout fidelity. Red indicates more distortion.")
                                            onClicked: xenoCanvas.showFidelityOverlay = !xenoCanvas.showFidelityOverlay
                                        }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Peaks");        active: xenoCanvas.showPeakLabels; activeColor: "#F59E0B"; onClicked: xenoCanvas.showPeakLabels = !xenoCanvas.showPeakLabels }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Domains");      active: xenoCanvas.showDomainLabels; activeColor: "#34D399"; onClicked: xenoCanvas.showDomainLabels = !xenoCanvas.showDomainLabels }
                                        XenoPill { visible: tools.in3D && !root.inAutobraneGrid; text: qsTr("Spin");         active: xenoCanvas.autoSpin;      activeColor: "#4ADE80"; onClicked: xenoCanvas.autoSpin = !xenoCanvas.autoSpin }
                                        XenoPill { text: qsTr("Loop");         active: xenoCanvas.loopPlayback;  activeColor: root.secondaryCol; onClicked: xenoCanvas.loopPlayback = !xenoCanvas.loopPlayback }
                                    }

                                    Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                    // Cross-Model Compare Mode Pills (Xenobrane shared consensus space only)
                                    RowLayout {
                                        visible: tools.terrain && xenoCanvas.braneSpace === "xenobrane"
                                        Layout.fillWidth: true; spacing: 4
                                        XenoPill { Layout.fillWidth: true; text: qsTr("Overlay");     active: xenoCanvas.compareMode === "overlay";         activeColor: root.accentCol;    onClicked: xenoCanvas.compareMode = "overlay" }
                                        XenoPill { Layout.fillWidth: true; text: qsTr("Diff A−B");    active: xenoCanvas.compareMode === "diff";            activeColor: "#A855F7";         onClicked: xenoCanvas.compareMode = "diff" }
                                        XenoPill { Layout.fillWidth: true; text: qsTr("Delta A−X");   active: xenoCanvas.compareMode === "consensus_delta"; activeColor: root.secondaryCol; onClicked: xenoCanvas.compareMode = "consensus_delta" }
                                    }

                                    RowLayout {
                                        visible: tools.terrain && xenoCanvas.braneSpace === "xenobrane" && xenoCanvas.compareMode !== "overlay"
                                        Layout.fillWidth: true; spacing: 5
                                        ComboBox {
                                            Layout.fillWidth: true; implicitHeight: 24
                                            model: root.selectedFlightModels
                                            onActivated: xenoCanvas.modelA = currentText
                                        }
                                        Text { visible: xenoCanvas.compareMode === "diff"; text: "−"; color: root.accentCol; font.bold: true }
                                        ComboBox {
                                            visible: xenoCanvas.compareMode === "diff"
                                            Layout.fillWidth: true; implicitHeight: 24
                                            model: root.selectedFlightModels
                                            currentIndex: Math.min(1, root.selectedFlightModels.length - 1)
                                            onActivated: xenoCanvas.modelB = currentText
                                        }
                                    }

                                    // Mind Reader Focus Selector (Consensus All vs Individual Model / Distinct Autobrane)
                                    Flow {
                                        Layout.fillWidth: true; spacing: 4
                                        XenoPill {
                                            visible: xenoCanvas.braneSpace === "xenobrane"
                                            text: qsTr("Consensus")
                                            active: xenoCanvas.focusModel === ""
                                            activeColor: "#F59E0B"
                                            onClicked: xenoCanvas.focusModel = ""
                                        }
                                        Repeater {
                                            model: xenoCanvas.braneSpace === "autobrane" ? xenoCanvas.modelOutputs : xenoCanvas.traceSummaries
                                            delegate: XenoPill {
                                                required property var modelData
                                                text: (modelData.display_name || modelData.model_id).split(" ")[0]
                                                tip: (modelData.display_name || modelData.model_id) + " · " + (modelData.top_concept || "—") +
                                                     (Number(modelData.out_of_brane || -1) >= 0 ? qsTr(" · Outside brane %1%").arg(Math.round(Number(modelData.out_of_brane) * 100)) : "")
                                                active: xenoCanvas.focusModel === modelData.model_id
                                                activeColor: modelData.color || root.secondaryCol
                                                onClicked: {
                                                    if (xenoCanvas.braneSpace === "autobrane") {
                                                        xenoCanvas.focusModel = modelData.model_id
                                                    } else {
                                                        xenoCanvas.focusModel = (xenoCanvas.focusModel === modelData.model_id ? "" : modelData.model_id)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Search and pinned concepts
                            Rectangle {
                                Layout.fillWidth: true
                                id: pinCard
                                implicitHeight: xSearchCol.implicitHeight + 14
                                radius: root.cornerRadius
                                color: root.cellCol
                                border.width: 1
                                border.color: xenoCanvas.pins.length > 0 ? "#B45309" : root.borderCol

                                ColumnLayout {
                                    id: xSearchCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 5

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("Sculpt  ·  %1").arg(root.formatCount(xenoCanvas.conceptCount))
                                            font.pixelSize: 14; font.weight: Font.DemiBold
                                            color: theme.textPrimary
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            visible: xenoCanvas.pins.length > 0
                                            text: qsTr("Clear pins")
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#fda4a4"
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.clearPins() }
                                        }
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        TextField {
                                            id: xenoSearchField
                                            Layout.fillWidth: true
                                            height: 24; implicitHeight: 24
                                            topPadding: 2; bottomPadding: 2; leftPadding: 6; rightPadding: 6
                                            font.pixelSize: 12; color: theme.textPrimary
                                            placeholderText: qsTr("Search or extract shared concept…")
                                            text: xenoCanvas.searchQuery
                                            onTextEdited: xenoCanvas.searchQuery = text
                                            onAccepted: if (text.trim().length > 0) xenoCanvas.extractConceptQuery(text)
                                            background: Rectangle {
                                                radius: 3; color: root.groundCol
                                                border.width: 1; border.color: xenoSearchField.activeFocus ? "#34D399" : root.borderCol
                                            }
                                        }
                                        XenoPill {
                                            text: qsTr("Extract")
                                            active: xenoSearchField.text.trim().length > 0
                                            activeColor: "#34D399"
                                            pillEnabled: xenoSearchField.text.trim().length > 0
                                            onClicked: xenoCanvas.extractConceptQuery(xenoSearchField.text)
                                        }
                                        XenoPill {
                                            text: "×"
                                            visible: xenoCanvas.searchQuery.length > 0 || xenoCanvas.pinnedConceptId >= 0 || xenoCanvas.extractedMatches.length > 0
                                            onClicked: { xenoSearchField.text = ""; xenoCanvas.clearSearch() }
                                        }
                                    }

                                    // Atlas / Extracted Search Hits (with quick +β / -β pin buttons)
                                    ListView {
                                        Layout.fillWidth: true
                                        readonly property var hitsModel: xenoCanvas.extractedMatches.length > 0
                                                                         ? xenoCanvas.extractedMatches
                                                                         : (root.subView === 2 || xenoCanvas.searchQuery.length > 0 ? xenoCanvas.searchResults : [])
                                        visible: hitsModel.length > 0
                                        Layout.preferredHeight: Math.min(root.subView === 2 ? 128 : 68, hitsModel.length * 22)
                                        clip: true; spacing: 2
                                        model: hitsModel

                                        delegate: Rectangle {
                                            required property var modelData
                                            readonly property bool isPinned: xenoCanvas.pinnedConceptId === modelData.id
                                            width: ListView.view.width; height: 20; radius: 3
                                            color: isPinned ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.groundCol
                                            border.width: 1; border.color: isPinned ? "#FDE047" : root.borderCol

                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                                Text { Layout.fillWidth: true; text: (isPinned ? "★ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 11; font.bold: isPinned; color: isPinned ? "#FEF08A" : theme.textPrimary; elide: Text.ElideRight }
                                                Rectangle {
                                                    width: 22; height: 15; radius: 3; color: Qt.rgba(0.96, 0.62, 0.04, 0.24); border.width: 1; border.color: "#F59E0B"
                                                    Text { anchors.centerIn: parent; text: "+β"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#FDE68A" }
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.addPinForConcept(modelData.id, 1.0) }
                                                }
                                                Rectangle {
                                                    width: 22; height: 15; radius: 3; color: Qt.rgba(0.96, 0.25, 0.37, 0.24); border.width: 1; border.color: "#F43F5E"
                                                    Text { anchors.centerIn: parent; text: "-β"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#FECDD3" }
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.addPinForConcept(modelData.id, -1.0) }
                                                }
                                            }
                                            MouseArea {
                                                anchors.fill: parent; anchors.rightMargin: 50; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                                onEntered: xenoCanvas.hoveredConceptId = modelData.id
                                                onExited: if (xenoCanvas.hoveredConceptId === modelData.id) xenoCanvas.hoveredConceptId = -1
                                                onClicked: xenoCanvas.pinnedConceptId = modelData.id
                                            }
                                        }
                                    }

                                    // Armed Shared 3D Sculpt Pins (with LOCATE, LOCK, -2..+2 slider!)
                                    ListView {
                                        Layout.fillWidth: true
                                        visible: xenoCanvas.pins.length > 0
                                        Layout.preferredHeight: Math.min(root.subView === 2 ? 216 : 108, xenoCanvas.pins.length * 54)
                                        clip: true; spacing: 4
                                        model: xenoCanvas.pins
                                        delegate: Rectangle {
                                            required property var modelData
                                            property real liveBeta: Number(modelData.delta_beta)
                                            readonly property bool isPos: liveBeta > 0.04
                                            readonly property bool isNeg: liveBeta < -0.04
                                            readonly property bool isLocked: !!modelData.locked
                                            readonly property color pinCol: isPos ? (isLocked ? "#FBBF24" : "#34D399")
                                                                                  : (isNeg ? (isLocked ? "#C084FC" : "#818CF8") : "#CBD5E1")
                                            width: ListView.view.width; height: 50; radius: 4
                                            color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.10) : root.groundCol
                                            border.width: 1; border.color: isLocked ? pinCol : root.borderCol

                                            Connections {
                                                target: xenoCanvas
                                                function onPinBetaChanged(pinId, deltaBeta) {
                                                    if (pinId === modelData.id && !xPinSlider.pressed)
                                                        liveBeta = deltaBeta
                                                }
                                            }

                                            ColumnLayout {
                                                anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 5
                                                anchors.topMargin: 2; anchors.bottomMargin: 2; spacing: 1
                                                RowLayout {
                                                    Layout.fillWidth: true; spacing: 4
                                                    Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                                    Text { Layout.fillWidth: true; text: modelData.label; font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary; elide: Text.ElideRight }
                                                    Text { text: (liveBeta >= 0 ? "+" : "") + liveBeta.toFixed(1); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                                    Rectangle {
                                                        height: 20; width: xLocTxt.implicitWidth + 10; radius: 3; color: root.cellCol; border.width: 1; border.color: "#38BDF8"
                                                        Text { id: xLocTxt; anchors.centerIn: parent; text: qsTr("Locate"); font.pixelSize: 10; font.bold: true; color: "#7DD3FC" }
                                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.locatePin(modelData.id) }
                                                    }
                                                    Rectangle {
                                                        height: 20; width: xLkTxt.implicitWidth + 10; radius: 3
                                                        color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.25) : root.panelCol
                                                        border.width: 1; border.color: isLocked ? pinCol : root.borderCol
                                                        Text { id: xLkTxt; anchors.centerIn: parent; text: isLocked ? qsTr("Lock") : qsTr("Arm"); font.pixelSize: 10; font.bold: isLocked; color: isLocked ? pinCol : theme.textMuted }
                                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.togglePinLock(modelData.id) }
                                                    }
                                                    Text {
                                                        text: "×"; font.pixelSize: 15; font.bold: true; color: theme.textMuted
                                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.removePin(modelData.id) }
                                                    }
                                                }
                                                RowLayout {
                                                    Layout.fillWidth: true; spacing: 4
                                                    Text { text: "⊘"; font.family: "monospace"; font.pixelSize: 10; color: "#818CF8" }
                                                    Slider {
                                                        id: xPinSlider
                                                        Layout.fillWidth: true; implicitHeight: 16
                                                        from: -2.0; to: 2.0; stepSize: 0.1; value: liveBeta
                                                        onMoved: { liveBeta = value; xenoCanvas.setPinBeta(modelData.id, value) }
                                                    }
                                                    Text { text: "▲"; font.family: "monospace"; font.pixelSize: 10; color: "#34D399" }
                                                }
                                            }
                                        }
                                    }

                                    // Port Pins -> Model Tab(s) Section (Full on Sub-View 2, compact bar when pins exist on Sub-View 1!)
                                    ColumnLayout {
                                        visible: root.subView === 2 || xenoCanvas.pins.length > 0
                                        Layout.fillWidth: true
                                        spacing: 5

                                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: qsTr("Port to"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                                            Item { Layout.fillWidth: true }
                                            Row {
                                                spacing: 4
                                                Repeater {
                                                    model: root.modelTabs
                                                    delegate: Rectangle {
                                                        readonly property bool sel: root.selectedPortTargets.indexOf(modelData.id) >= 0
                                                        readonly property color mCol: modelData.accent
                                                        width: 26; height: 22; radius: 3
                                                        color: sel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.26) : root.groundCol
                                                        border.width: sel ? 1.4 : 1; border.color: sel ? mCol : root.borderCol
                                                        Image { anchors.centerIn: parent; width: 14; height: 14; source: modelData.logo; sourceSize: Qt.size(28, 28); opacity: sel ? 1.0 : 0.45 }
                                                        HoverHandler { id: ptHov }
                                                        ToolTip.visible: ptHov.hovered
                                                        ToolTip.text: modelData.displayName
                                                        MouseArea {
                                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                            onClicked: root.selectedPortTargets = root.toggleInList(root.selectedPortTargets, modelData.id)
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 28
                                            radius: root.cornerRadius
                                            color: (xenoCanvas.pins.length > 0 && root.selectedPortTargets.length > 0) ? root.accentCol : root.groundCol
                                            border.width: 1; border.color: root.accentCol
                                            Text {
                                                anchors.centerIn: parent
                                                text: engine.xenoPortBusy ? qsTr("Porting pins…") : qsTr("Port pins (%1) to models").arg(xenoCanvas.pins.length)
                                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                color: (xenoCanvas.pins.length > 0 && root.selectedPortTargets.length > 0) ? root.accentFgCol : theme.textMuted
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                enabled: xenoCanvas.pins.length > 0 && root.selectedPortTargets.length > 0 && !engine.xenoPortBusy
                                                onClicked: engine.portXenobranePins(
                                                    root.activeBundle.bundle_id,
                                                    xenoCanvas.exportPinsPayload(),
                                                    root.selectedPortTargets, -1, -1, false, true)
                                            }
                                        }

                                        Flow {
                                            visible: root.subView === 2
                                            Layout.fillWidth: true; spacing: 5
                                            Repeater {
                                                model: root.selectedPortTargets
                                                delegate: Rectangle {
                                                    readonly property var pal: theme.paletteForId(modelData)
                                                    height: 22; width: jmpTxt.implicitWidth + 14; radius: 3
                                                    color: root.groundCol; border.width: 1; border.color: pal.accent || root.secondaryCol
                                                    Text {
                                                        id: jmpTxt; anchors.centerIn: parent
                                                        text: qsTr("Open %1 →").arg(pal.displayName || modelData)
                                                        font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                    }
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.navigateToModelAutobrane(modelData) }
                                                }
                                            }
                                        }
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        visible: xenoCanvas.sculptStatus.length > 0
                                        text: xenoCanvas.sculptStatus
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
                                border.width: 1; border.color: root.borderCol
                                clip: true

                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 8; spacing: 5

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: qsTr("Top concepts"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: qsTr("Cosine  ·  %1").arg(root.layerLabelAt(Math.round(xenoCanvas.depthT)))
                                            font.pixelSize: 11
                                            color: theme.textMuted
                                        }
                                    }

                                    ListView {
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        clip: true; spacing: 5
                                        model: xenoCanvas.topConcepts

                                        delegate: ConceptRow {
                                            surface: xenoCanvas
                                            accent: root.accentCol
                                            onAddPin: xenoCanvas.addPinForConcept(modelData.id, 1.0)
                                        }
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        text: tools.in3D ? xenoCanvas.statusText : qsTr("Shift-click to excite  ·  Right-click to ablate")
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
                }
            }
        }
    }
}

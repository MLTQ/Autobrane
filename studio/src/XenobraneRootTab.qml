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

    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.amber
    property color secondaryCol: theme.cyan
    property color accentFgCol: theme.invertedFg

    readonly property int cornerRadius: 0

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

    function syncFlightModelsFromBundle(bundle) {
        if (!bundle || !bundle.member_ids || bundle.member_ids.length === 0)
            return
        var ids = []
        for (var i = 0; i < bundle.member_ids.length; ++i) {
            var id = String(bundle.member_ids[i] || "")
            if (id.length > 0 && ids.indexOf(id) < 0) ids.push(id)
        }
        if (ids.length > 0)
            root.selectedFlightModels = ids
    }

    function openBundle(path) {
        bundleError = ""
        if (xenoCanvas.loadBundleFile(path)) {
            openedBundle = xenoCanvas.bundleSummary
            root.syncFlightModelsFromBundle(openedBundle)
        } else {
            bundleError = xenoCanvas.statusText
        }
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
            probe_bank_name: "FHK-10000",
            concept_count: 10000,
            k_dim: 256,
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
            root.syncFlightModelsFromBundle(bundle)
        }
        return true
    }

    function autoLoadDefaultBundle() {
        if (root.openedBundle || xenoCanvas.bundleLoaded)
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
        if (st === "generating") return theme.emerald
        if (st === "loading" || st === "extracting") return theme.cyan
        if (st === "error") return theme.crimson
        if (st === "cancelled") return theme.amber
        if (st === "done") return fallback || theme.textMuted
        return theme.textMuted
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
        function onStatusChanged() {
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
            Layout.preferredHeight: 38
            color: root.panelCol
            Rectangle { width: parent.width; height: 1; anchors.bottom: parent.bottom; color: root.borderCol }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 0
                Rectangle {
                    Layout.preferredWidth: 3
                    Layout.preferredHeight: 16
                    Layout.rightMargin: 9
                    color: root.accentCol
                }
                Text {
                    text: "XENOBRANE"
                    color: theme.textPrimary
                    font.family: "monospace"
                    font.pixelSize: 12; font.bold: true; font.letterSpacing: 0.9
                    Layout.rightMargin: 16
                }
                Rectangle {
                    Layout.preferredWidth: 1
                    Layout.preferredHeight: 18
                    Layout.rightMargin: 8
                    color: root.borderCol
                }
                Repeater {
                    model: [
                        { label: qsTr("Atlas"), head: qsTr("BUILD & ATLAS"),
                          tip: qsTr("Align 2–7 models via 2-pass LOFO + Procrustes and inspect pairwise CKA / MNN25 matrices.") },
                        { label: qsTr("Flight"), head: qsTr("MULTI-MODEL FLIGHT"),
                          tip: qsTr("Run one prompt across selected models on the shared 256D cortical stack.") },
                        { label: qsTr("Pins"), head: qsTr("SCULPT & PORT PINS"),
                          tip: qsTr("Manage shared concept pins and port lifted vectors into target model workspaces.") }
                    ]
                    delegate: StudioTab {
                        required property var modelData
                        required property int index
                        objectName: "xenoTab_" + index
                        Layout.fillHeight: true
                        selected: root.subView === index
                        compact: root.width < 1120
                        accent: root.accentCol
                        text: modelData.label
                        tipHeading: modelData.head
                        tip: modelData.tip
                        onClicked: root.subView = index
                    }
                }
                Item { Layout.fillWidth: true }
                // Quick-switch pill for Operational Sheafbrane bundle whenever available in engine.xenoBundles
                StudioButton {
                    visible: {
                        const arr = engine.xenoBundles || []
                        return arr.some(b => b.brane_kind === "operational_sheaf" ||
                                             String(b.bundle_id || "").indexOf("operational") >= 0)
                    }
                    compact: true
                    Layout.rightMargin: 8
                    text: xenoCanvas.hasMatingHonesty && xenoCanvas.meanMatingHonesty >= 0
                          ? ("SHEAF " + Math.round(xenoCanvas.meanMatingHonesty * 100.0) + "%")
                          : "SHEAF"
                    active: xenoCanvas.hasMatingHonesty && xenoCanvas.showMatingOverlay
                    accent: xenoCanvas.meanMatingHonesty >= 0.62 ? theme.emerald
                            : (xenoCanvas.meanMatingHonesty >= 0.45 ? theme.amber : theme.crimson)
                    tipHeading: qsTr("OPERATIONAL SHEAFBRANE")
                    tip: xenoCanvas.hasMatingHonesty
                         ? qsTr("Toggle Mating Honesty terrain & 3D Sheaf Tear-Vector quivers (Ghost → Actual Node).")
                         : qsTr("Switch directly to the Operational Sheafbrane bundle (3-role operational fibers, Mating Honesty & Tear-Vector quivers).")
                    onClicked: {
                        if (xenoCanvas.hasMatingHonesty) {
                            xenoCanvas.showMatingOverlay = !xenoCanvas.showMatingOverlay
                            if (root.subView === 0) root.subView = 1
                            return
                        }
                        const arr = engine.xenoBundles || []
                        const sb = arr.find(b => b.brane_kind === "operational_sheaf" ||
                                                 String(b.bundle_id || "").indexOf("operational") >= 0)
                        if (sb && sb.path && xenoCanvas.loadBundleFile(sb.path)) {
                            root.bundleError = ""
                            root.openedBundle = null
                            root.selectedBundleId = sb.bundle_id
                            root.syncFlightModelsFromBundle(sb)
                            root.subView = 1
                        }
                    }
                }
                Text {
                    visible: root.width >= 1040
                    text: root.activeBundle.name || root.activeBundle.bundle_id || "—"
                    Layout.maximumWidth: Math.min(root.width * .22, 320)
                    Layout.rightMargin: 10
                    elide: Text.ElideMiddle
                    font.family: "monospace"
                    color: theme.textMuted; font.pixelSize: 11
                }
                StudioButton {
                    compact: true
                    iconName: "ic_open"
                    tipHeading: qsTr("OPEN XENOBRANE BUNDLE")
                    tip: qsTr("Load a saved .xbrn2 cross-model consensus manifold from disk.")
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
                    root.syncFlightModelsFromBundle(bundle)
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
                        Layout.preferredHeight: 38
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 8
                            spacing: 6

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26
                                radius: 0
                                color: root.cellCol; border.width: 1
                                border.color: flightPromptInput.activeFocus ? theme.borderStrong : root.borderCol
                                TextInput {
                                    id: flightPromptInput
                                    Component.onCompleted: cursorPosition = 0
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                    text: "Explain how geometric symmetry unifies neural representations across architectures"
                                    font.family: "monospace"
                                    font.pixelSize: 12; color: theme.textPrimary; clip: true
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    onAccepted: runFlightAction.run()
                                }
                            }

                            // Sharp 0px model highlight boxes with 2px model-color top ticks
                            Row {
                                spacing: 3
                                Repeater {
                                    model: root.modelTabs
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool sel: root.selectedFlightModels.indexOf(modelData.id) >= 0
                                        readonly property color mCol: modelData.accent
                                        width: 26; height: 26; radius: 0
                                        color: sel ? root.groundCol : "transparent"
                                        border.width: 1
                                        border.color: sel ? theme.borderStrong : root.borderCol
                                        Rectangle {
                                            anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                                            height: 2; color: mCol; opacity: sel ? 1.0 : 0.35
                                        }
                                        Image {
                                            anchors.centerIn: parent; anchors.verticalCenterOffset: 1
                                            width: 14; height: 14
                                            source: theme.iconUrl(modelData.logo, theme.textPrimary)
                                            sourceSize: Qt.size(28, 28)
                                            opacity: sel ? 1.0 : 0.35
                                        }
                                        HoverHandler { id: mfHov }
                                        StudioTip {
                                            visible: mfHov.hovered
                                            stripeColor: mCol
                                            heading: modelData.displayName.toUpperCase()
                                            text: sel ? qsTr("Included in multi-model flight · click to exclude.")
                                                      : qsTr("Excluded from flight · click to include.")
                                        }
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
                                text: root.flightMaxTokens + "t"
                                active: false
                                tipHeading: qsTr("MAX TOKENS PER MODEL")
                                tip: qsTr("Maximum generated tokens per selected model during multi-model flight.")
                                onClicked: maxTokMenu.open()
                                Menu {
                                    id: maxTokMenu
                                    y: maxTokPill.height + 2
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
                                activeColor: theme.amber
                                tipHeading: qsTr("REASONING TOKENS")
                                tip: qsTr("Enable chain-of-thought reasoning blocks during multi-model flight.")
                                onClicked: root.flightEnableThinking = !root.flightEnableThinking
                            }

                            StudioButton {
                                id: runFlightBtn
                                primary: !engine.xenoFlightBusy
                                enabled: !engine.xenoFlightBusy
                                compact: true
                                implicitWidth: 28
                                implicitHeight: 26
                                iconName: engine.xenoFlightBusy ? "ic_spin" : "ic_play"
                                tipHeading: qsTr("RUN MULTI-MODEL FLIGHT")
                                tip: qsTr("Stream the prompt through all selected models and project onto the shared 256D cortical stack.")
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
                                onClicked: runFlightAction.run()
                            }

                            XenoPill {
                                visible: engine.xenoFlightBusy
                                iconName: "ic_close"
                                active: true
                                activeColor: theme.crimson
                                tipHeading: qsTr("STOP FLIGHT")
                                tip: qsTr("Cancel remaining models in this multi-model flight.")
                                onClicked: engine.cancelMultiModelFlight()
                            }
                        }
                    }

                    // Middle Row: Far-Left Vertical Cortical Depth Rail + 3D Flat Cortical Stack Viewport
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 0

                        // ── Far-Left Vertical Cortical Depth Calibration Rail (width: 76) ────────
                        Rectangle {
                            Layout.preferredWidth: 76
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

                                Rectangle {
                                    Layout.fillWidth: true; height: 22; radius: 0
                                    color: theme.invertedBg
                                    Text {
                                        anchors.centerIn: parent; width: parent.width - 4
                                        horizontalAlignment: Text.AlignHCenter; elide: Text.ElideRight
                                        text: root.layerLabelAt(Math.round(xenoCanvas.depthT))
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: theme.invertedFg
                                    }
                                    HoverHandler { id: depthLblHov }
                                    StudioTip {
                                        visible: depthLblHov.hovered
                                        heading: qsTr("SYNCHRONIZED DEPTH")
                                        text: qsTr("Current cortical depth slice across visible models (%1). Scroll wheel to scrub layers.").arg(root.layerLabelAt(Math.round(xenoCanvas.depthT)))
                                    }
                                }

                                RowLayout {
                                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 2

                                    StudioSlider {
                                        orientation: Qt.Vertical
                                        Layout.fillHeight: true; Layout.preferredWidth: 20
                                        topPadding: 6; bottomPadding: 6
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
                                                radius: 0
                                                color: isCur ? theme.hover : (xtMa.containsMouse ? theme.hover : "transparent")

                                                Rectangle {
                                                    visible: isCur
                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                    width: 2; color: theme.borderStrong
                                                }
                                                Text {
                                                    anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 2
                                                    verticalAlignment: Text.AlignVCenter; elide: Text.ElideRight
                                                    text: root.layerLabelAt(layerIdx)
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    font.bold: isCur
                                                    color: isCur ? theme.textPrimary
                                                                 : (isUp || isDn ? theme.textPrimary : theme.textMuted)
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
                                    iconName: xenoCanvas.sweepingLayers ? "ic_pause" : "ic_sweep"
                                    active: xenoCanvas.sweepingLayers
                                    activeColor: theme.borderStrong
                                    pillEnabled: xenoCanvas.numTaps > 1
                                    tipHeading: qsTr("DEPTH SWEEP")
                                    tip: qsTr("Continuously sweep up and down the synchronized cross-model cortical stack.")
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
                                visible: !root.inAutobraneGrid && xenoCanvas.displayMode !== "concept" && xenoCanvas.displayMode !== "mapper"
                                anchors.fill: parent
                                anchors.topMargin: tools.in3D ? 0 : xenoTopHud.y + xenoTopHud.height + 2
                                bgColor: theme.well
                            }

                            // Floating Top HUD Control & Camera Strip (matching LeChatonFat!)
                            ReadoutPointer {
                                objectName: "xenoReadoutPointer"
                                active: !root.inAutobraneGrid && xenoCanvas.displayMode !== "concept" && xenoCanvas.displayMode !== "mapper" && xenoCanvas.displayMode !== "thick"
                                surface: xenoCanvas
                                multiModel: true
                            }

                            // ── Individual Concept Viewer (Single-Concept Focal Autobrane) ──
                            ConceptViewerOverlay {
                                id: xenoConceptOverlay
                                objectName: "xenoConceptOverlay"
                                visible: !root.inAutobraneGrid && xenoCanvas.displayMode === "concept"
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.topMargin: 4
                                surface: xenoCanvas
                                modelId: ""
                                multiModel: true
                                showInspector: tools.showInspector
                                groundCol: root.groundCol
                                panelCol: root.panelCol
                                cellCol: root.cellCol
                                borderCol: root.borderCol
                                accentCol: root.accentCol
                                modelLoaded: false
                            }

                            // ── 3D Live Mapper-Reeb (Xenobrane Cross-Model Tension Δ) ──
                            MapperReebOverlay {
                                id: xenoMapperOverlay
                                objectName: "xenoMapperOverlay"
                                visible: !root.inAutobraneGrid && xenoCanvas.displayMode === "mapper"
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.topMargin: 4
                                surface: xenoCanvas
                                modelId: ""
                                multiModel: true
                                showInspector: tools.showInspector
                                groundCol: root.groundCol
                                panelCol: root.panelCol
                                cellCol: root.cellCol
                                borderCol: root.borderCol
                                accentCol: root.accentCol
                                modelLoaded: false
                                onFocusConceptRequested: function(cid) {
                                    xenoCanvas.displayMode = "concept"
                                    xenoConceptOverlay.focusConceptById(cid)
                                }
                            }

                            // ── 3D Thick Brane Observatory (Xenobrane Bipolar OOB Thickness) ──
                            ThickBraneOverlay {
                                id: xenoThickOverlay
                                objectName: "xenoThickOverlay"
                                visible: !root.inAutobraneGrid && xenoCanvas.displayMode === "thick"
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.topMargin: 4
                                surface: xenoCanvas
                                modelId: ""
                                multiModel: true
                                showInspector: tools.showInspector
                                groundCol: root.groundCol
                                panelCol: root.panelCol
                                cellCol: root.cellCol
                                borderCol: root.borderCol
                                accentCol: root.accentCol
                                modelLoaded: false
                                onFocusConceptRequested: function(cid) {
                                    xenoCanvas.displayMode = "concept"
                                    xenoConceptOverlay.focusConceptById(cid)
                                }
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
                                                radius: 0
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
                                                                source: (autoTileCard.pal && autoTileCard.pal.logo) ? theme.iconUrl(autoTileCard.pal.logo, theme.textPrimary) : ""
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
                                                                height: 17; width: tagLbl.implicitWidth + 10; radius: 0
                                                                color: root.groundCol
                                                                border.width: 1
                                                                border.color: autoTile.hasDistinctAutobrane ? autoTileCard.mCol : root.borderCol
                                                                Text {
                                                                    id: tagLbl; anchors.centerIn: parent
                                                                    text: autoTile.braneTag || qsTr("Autobrane")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: autoTile.hasDistinctAutobrane ? autoTileCard.mCol : theme.textMuted
                                                                }
                                                            }
                                                            Item { Layout.fillWidth: true }
                                                            Text {
                                                                visible: autoTile.depthLabel.length > 0
                                                                text: autoTile.depthLabel
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: theme.textPrimary
                                                            }
                                                            Text {
                                                                visible: autoTile.outOfBrane >= 0
                                                                text: qsTr("OOB %1%").arg(Math.round(autoTile.outOfBrane * 100))
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: root.oobBadgeColor(autoTile.outOfBrane)
                                                            }
                                                            StudioButton {
                                                                compact: true
                                                                text: "3D ↗"
                                                                edgeColor: autoTileCard.mCol
                                                                tipHeading: qsTr("INSPECT 3D AUTOBRANE")
                                                                tip: qsTr("Open %1's distinct cortical stack in full 3D.").arg(modelData.display_name || modelData.model_id)
                                                                onClicked: {
                                                                    root.autobraneGridView = false
                                                                    xenoCanvas.openModelAutobrane(modelData.model_id)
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
                                                        bgColor: theme.well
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
                                                                color: autoTile.hoverTip.length > 0 ? theme.amber : theme.textPrimary
                                                                text: autoTile.hoverTip.length > 0
                                                                      ? autoTile.hoverTip
                                                                      : (autoTile.topConcept.length > 0
                                                                         ? (autoTile.topConcept + " · " + autoTile.peakCosine.toFixed(3))
                                                                         : root.stateLabel(modelData.state))
                                                            }
                                                            Text {
                                                                visible: autoTile.tokenText.length > 0
                                                                Layout.maximumWidth: 96
                                                                elide: Text.ElideRight
                                                                font.family: "monospace"; font.pixelSize: 10
                                                                color: theme.cyan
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
                                radius: 0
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
                                        radius: 0
                                        color: root.groundCol
                                        border.width: 1
                                        border.color: root.borderCol
                                        Text {
                                            id: alignBadgeTxt; anchors.centerIn: parent
                                            font.family: "monospace"; font.pixelSize: 10; font.weight: Font.Medium
                                            color: theme.textPrimary
                                            text: {
                                                if (xenoCanvas.braneSpace === "autobrane") {
                                                    return root.inAutobraneGrid
                                                           ? qsTr("Autobranes · Sync")
                                                           : xenoCanvas.activeBraneKind
                                                }
                                                var nM = (root.activeBundle.member_names || []).length
                                                if (nM < 2 || root.activeBundle.cka_matrix?.length !== nM * nM ||
                                                    root.activeBundle.mnn25_matrix?.length !== nM * nM)
                                                    return qsTr("Xeno")
                                                var cka = root.meanOffDiag(root.activeBundle.cka_matrix, nM)
                                                var mnn = root.meanOffDiag(root.activeBundle.mnn25_matrix, nM)
                                                return "CKA " + cka.toFixed(2) + " · MNN " + mnn.toFixed(2)
                                            }
                                        }
                                    }

                                    // Active Armed/Locked Shared Pins Badge
                                    XenoPill {
                                        visible: xenoCanvas.pins.length > 0 && !root.inAutobraneGrid
                                        text: String(xenoCanvas.pins.length) + " ×"
                                        active: true
                                        activeColor: theme.amber
                                        tipHeading: qsTr("CLEAR SHARED PINS")
                                        tip: qsTr("%1 shared Xenobrane sculpt pins armed — click to clear all.").arg(xenoCanvas.pins.length)
                                        onClicked: xenoCanvas.clearPins()
                                    }
                                }
                            }

                            // Live Flight HUD Title Strip
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D
                                anchors.top: xenoTopHud.bottom
                                anchors.left: parent.left
                                anchors.topMargin: 6; anchors.leftMargin: 8
                                height: 22
                                width: Math.min(parent.width - 24, xHudTitleTxt.implicitWidth + 14)
                                radius: 0
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
                                border.width: 1; border.color: root.borderCol
                                Text {
                                    id: xHudTitleTxt; anchors.centerIn: parent
                                    width: parent.width - 10; elide: Text.ElideRight
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    text: xenoCanvas.hudTitle
                                }
                            }

                            // Bottom-Left Floating Cortical Stack Legend Card
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D && tools.showLegend
                                anchors.left: parent.left; anchors.bottom: parent.bottom; anchors.margins: 8
                                width: xLegendCol.implicitWidth + 16; height: xLegendCol.implicitHeight + 12
                                radius: 0
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                                border.width: 1; border.color: root.borderCol

                                ColumnLayout {
                                    id: xLegendCol; anchors.centerIn: parent; spacing: 3
                                    RowLayout {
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
                                        Text { text: qsTr("Model Ribbons · Depth Pillar"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                                    }
                                    Text {
                                        text: qsTr("Scroll: Depth · Shift+Click: +Pin · Right-Click: −Pin · Alt+Click: SelfIE")
                                        font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                    }
                                }
                            }

                            // Bottom-Right Floating Hover Concept Callout
                            Rectangle {
                                visible: !root.inAutobraneGrid && tools.in3D && xenoCanvas.hoverText.length > 0
                                anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 8
                                height: 24
                                width: Math.min(parent.width - 280, xHovTxt.implicitWidth + 16)
                                radius: 0
                                color: theme.tooltipBg
                                border.width: 1; border.color: theme.tooltipBorder
                                Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: theme.amber }
                                Text {
                                    id: xHovTxt; anchors.centerIn: parent
                                    width: parent.width - 12; elide: Text.ElideRight
                                    text: xenoCanvas.hoverText
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.tooltipFg
                                }
                            }
                        }
                    }

                    // ── Bottom Interactive Token Ribbon & Flight Playback Deck (height: 62) ──────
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
                                    radius: 0
                                    color: isCur ? theme.invertedBg : root.groundCol
                                    border.width: 1
                                    border.color: isCur ? theme.invertedBg : root.borderCol

                                    Rectangle {
                                        visible: !isCur && modelData.thinking
                                        anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right
                                        height: 2; color: theme.amber
                                    }

                                    Text {
                                        id: xtLbl; anchors.centerIn: parent
                                        text: modelData.tok
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: isCur
                                        color: isCur ? theme.invertedFg : (isPromptTok ? theme.textMuted : theme.textPrimary)
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: xenoCanvas.jumpToToken(modelData.idx)
                                    }
                                }
                            }

                            // Playback Controls + Hairline Needle Scrubber
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 5

                                XenoPill {
                                    iconName: xenoCanvas.playingFlight ? "ic_pause" : "ic_play"
                                    active: xenoCanvas.playingFlight
                                    pillEnabled: xenoCanvas.tokenCount > 1
                                    tipHeading: qsTr("PLAY / PAUSE FLIGHT")
                                    tip: qsTr("Animate token-by-token progression along the multi-model flight trajectory.")
                                    onClicked: xenoCanvas.togglePlayFlight()
                                }
                                XenoPill {
                                    visible: !root.inAutobraneGrid && tools.in3D
                                    iconName: "ic_spin"
                                    active: xenoCanvas.playingOrbit
                                    pillEnabled: xenoCanvas.numTaps > 1
                                    tipHeading: qsTr("ORBIT STACK")
                                    tip: qsTr("Continuously orbit camera azimuth around the 3D cortical stack.")
                                    onClicked: xenoCanvas.togglePlayOrbit()
                                }

                                StudioSlider {
                                    Layout.fillWidth: true
                                    from: 0
                                    to: Math.max(1, xenoCanvas.tokenCount - 1)
                                    value: xenoCanvas.playT
                                    enabled: xenoCanvas.tokenCount > 1
                                    onMoved: xenoCanvas.playT = value
                                }

                                Text {
                                    Layout.maximumWidth: Math.max(82, root.width - (tools.showInspector ? 960 : 620))
                                    elide: Text.ElideMiddle
                                    text: xenoCanvas.stepLabel
                                    HoverHandler { id: stepHover }
                                    StudioTip {
                                        visible: stepHover.hovered && xenoCanvas.stepLabel.length > 0
                                        text: xenoCanvas.stepLabel
                                    }
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: theme.textPrimary
                                }

                                Rectangle { width: 1; height: 18; color: root.borderCol }

                                XenoPill {
                                    iconName: "ic_pin"
                                    text: xenoCanvas.pins.length > 0 ? String(xenoCanvas.pins.length) : ""
                                    active: root.subView === 2 || xenoCanvas.pins.length > 0
                                    activeColor: theme.amber
                                    tipHeading: qsTr("PORT PINS")
                                    tip: qsTr("Switch to Sculpt & Port Pins view to transfer shared pins into target model workspaces.")
                                    onClicked: root.subView = (root.subView === 2 ? 1 : 2)
                                }

                                XenoPill {
                                    iconName: "ic_close"
                                    pillEnabled: xenoCanvas.tokenCount > 0
                                    tipHeading: qsTr("CLEAR FLIGHT")
                                    tip: qsTr("Reset the active flight trajectory and token ribbon.")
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
                                        height: 18; width: outCntTxt.implicitWidth + 10; radius: 0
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
                                        color: engine.xenoFlightBusy ? theme.cyan : theme.textMuted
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
                                        Layout.preferredWidth: 72; Layout.preferredHeight: 6; radius: 0
                                        color: root.groundCol; border.width: 1; border.color: root.borderCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            radius: 0; color: theme.cyan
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
                                                radius: 0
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
                                                                source: (outCard.pal && outCard.pal.logo) ? theme.iconUrl(outCard.pal.logo, theme.textPrimary) : ""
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
                                                                height: 16; width: stTxt.implicitWidth + 8; radius: 0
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
                                                                height: 17; width: abBtnTxt.implicitWidth + 8; radius: 0
                                                                color: root.groundCol
                                                                border.width: 1; border.color: outCard.mCol
                                                                Text {
                                                                    id: abBtnTxt; anchors.centerIn: parent
                                                                    text: qsTr("Brane")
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
                                                                color: Number(modelData.generated_tokens || 0) > 0
                                                                       ? (theme.lightMode ? Qt.darker(outCard.mCol, 1.15) : Qt.lighter(outCard.mCol, 1.3))
                                                                       : theme.textMuted
                                                                text: qsTr("%1 tok").arg(Number(modelData.generated_tokens || 0))
                                                            }
                                                            // Relative length bar vs longest highlighted model output
                                                            Rectangle {
                                                                Layout.preferredWidth: 42; Layout.preferredHeight: 5; radius: 0
                                                                color: root.cellCol
                                                                Rectangle {
                                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                                    radius: 0; color: outCard.mCol
                                                                    width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.rel_length_ratio || 0.0)))
                                                                }
                                                            }
                                                            Text {
                                                                visible: Number(modelData.decode_tps || 0) > 0.1
                                                                font.family: "monospace"; font.pixelSize: 9
                                                                color: theme.emerald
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
                                                                color: theme.amber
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
                                                                   ? theme.crimson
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
                                        height: 36; radius: 0
                                        color: isSel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.16) : root.groundCol
                                        border.width: 1; border.color: isSel ? mCol : root.borderCol

                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 4; spacing: 2
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 0; color: mCol }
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
                                                Layout.fillWidth: true; Layout.preferredHeight: 4; radius: 0
                                                color: root.cellCol
                                                Rectangle {
                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                    radius: 0; color: mCol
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
                    visible: tools.showInspector && !xenoCanvas.probing && xenoCanvas.displayMode !== "concept" && xenoCanvas.displayMode !== "thick"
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

                            // Display optics (minimal icons + hairline sliders + verbose tooltips)
                            Rectangle {
                                visible: root.subView === 1
                                Layout.fillWidth: true
                                id: displayCard
                                implicitHeight: xOpticsCol.implicitHeight + 12
                                radius: 0
                                color: root.panelCol
                                border.width: 0

                                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                ColumnLayout {
                                    id: xOpticsCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 4
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Flow {
                                            Layout.fillWidth: true; spacing: 3
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_ghosts"; active: xenoCanvas.showAdjGhosts; tipHeading: qsTr("GHOST LAYERS (±1 DEPTH)"); tip: qsTr("Render adjacent upper and lower wireframe planes at low opacity to show vertical drift."); onClicked: xenoCanvas.showAdjGhosts = !xenoCanvas.showAdjGhosts }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_canopy"; active: xenoCanvas.showWire; tipHeading: qsTr("CANOPY WIREFRAME"); tip: qsTr("Overlay the high-contrast cortical canopy lattice."); onClicked: xenoCanvas.showWire = !xenoCanvas.showWire }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_ribbon"; active: xenoCanvas.showRibbons; tipHeading: qsTr("MODEL TRAJECTORY RIBBONS"); tip: qsTr("Draw color-coded cross-model flight ribbons across the active plane."); onClicked: xenoCanvas.showRibbons = !xenoCanvas.showRibbons }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_pillar"; active: xenoCanvas.showPillar; tipHeading: qsTr("DEPTH PILLAR"); tip: qsTr("Link leading peaks vertically across D0–D5 depth planes."); onClicked: xenoCanvas.showPillar = !xenoCanvas.showPillar }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_peaks"; active: xenoCanvas.showPeakLabels; tipHeading: qsTr("PEAK CALLOUTS"); tip: qsTr("Label dominant concept spikes directly on the 3D surface."); onClicked: xenoCanvas.showPeakLabels = !xenoCanvas.showPeakLabels }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_domains"; active: xenoCanvas.showDomainLabels; tipHeading: qsTr("DOMAIN SECTORS"); tip: qsTr("Display knowledge domain annotations on the manifold perimeter."); onClicked: xenoCanvas.showDomainLabels = !xenoCanvas.showDomainLabels }
                                            XenoPill { visible: tools.in3D && !root.inAutobraneGrid; iconName: "ic_spin"; active: xenoCanvas.autoSpin; tipHeading: qsTr("AUTO-SPIN"); tip: qsTr("Slowly rotate the 3D cortical stack continuously."); onClicked: xenoCanvas.autoSpin = !xenoCanvas.autoSpin }
                                            XenoPill { iconName: "ic_loop"; active: xenoCanvas.loopPlayback; tipHeading: qsTr("LOOP PLAYBACK"); tip: qsTr("Wrap flight playback from the last token back to token 0."); onClicked: xenoCanvas.loopPlayback = !xenoCanvas.loopPlayback }
                                            XenoPill {
                                                visible: tools.in3D && !root.inAutobraneGrid
                                                text: "FID"
                                                active: xenoCanvas.showFidelityOverlay
                                                activeColor: root.fidelityBadgeColor(root.activeMeanFidelity)
                                                tipHeading: qsTr("LAYOUT FIDELITY OVERLAY")
                                                tip: qsTr("Color-code local 256D→2D projection fidelity across the terrain.")
                                                onClicked: xenoCanvas.showFidelityOverlay = !xenoCanvas.showFidelityOverlay
                                            }
                                            XenoPill {
                                                visible: tools.in3D && !root.inAutobraneGrid
                                                text: xenoCanvas.hasMatingHonesty && xenoCanvas.meanMatingHonesty >= 0
                                                      ? ("SHEAF " + Math.round(xenoCanvas.meanMatingHonesty * 100.0) + "%")
                                                      : "SHEAF"
                                                active: xenoCanvas.hasMatingHonesty && xenoCanvas.showMatingOverlay
                                                activeColor: xenoCanvas.meanMatingHonesty >= 0.62 ? theme.emerald
                                                             : (xenoCanvas.meanMatingHonesty >= 0.45 ? theme.amber : theme.crimson)
                                                tipHeading: qsTr("OPERATIONAL SHEAF MATING HONESTY")
                                                tip: xenoCanvas.hasMatingHonesty
                                                     ? qsTr("Overlay Mating Honesty tension field and 3D Sheaf Tear-Vector quivers (Ghost → Actual Node) to expose Potemkin fracture basins.")
                                                     : qsTr("Click to load an Operational Sheafbrane bundle (3-role fibers with Mating Honesty & Tear-Vector quivers).")
                                                onClicked: {
                                                    if (xenoCanvas.hasMatingHonesty) {
                                                        xenoCanvas.showMatingOverlay = !xenoCanvas.showMatingOverlay
                                                        return
                                                    }
                                                    const arr = engine.xenoBundles || []
                                                    const sb = arr.find(b => b.brane_kind === "operational_sheaf" ||
                                                                             String(b.bundle_id || "").indexOf("operational") >= 0)
                                                    if (sb && sb.path && xenoCanvas.loadBundleFile(sb.path)) {
                                                        root.bundleError = ""
                                                        root.openedBundle = null
                                                        root.selectedBundleId = sb.bundle_id
                                                        root.syncFlightModelsFromBundle(sb)
                                                    } else {
                                                        filePicker.openFile(qsTr("Open Operational Sheafbrane (.xbrn2)"), "xeno_bundle")
                                                    }
                                                }
                                            }
                                        }
                                        StudioButton {
                                            objectName: "adjustOptics"
                                            iconName: "ic_sliders"
                                            compact: true
                                            active: root.opticsExpanded
                                            tipHeading: qsTr("OPTICS SLIDERS")
                                            tip: qsTr("Show or hide layer gap, EMA, brane motion smoothing, playback speed, sharpness, and wire weight controls.")
                                            onClicked: root.opticsExpanded = !root.opticsExpanded
                                        }
                                    }

                                    ColumnLayout {
                                        visible: root.opticsExpanded
                                        Layout.fillWidth: true; spacing: 3
                                        RowLayout {
                                            visible: tools.in3D && !root.inAutobraneGrid
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("Gap"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { Layout.fillWidth: true; from: 0.08; to: 0.72; stepSize: 0.02; value: xenoCanvas.stackGap; onMoved: xenoCanvas.stackGap = value }
                                            Text { text: xenoCanvas.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("EMA"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { Layout.fillWidth: true; from: 0.0; to: 0.85; stepSize: 0.05; value: xenoCanvas.emaBeta; onMoved: xenoCanvas.emaBeta = value }
                                            Text { text: xenoCanvas.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("Smooth"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { objectName: "xenoSmoothSlider"; Layout.fillWidth: true; from: 0.0; to: 1.0; stepSize: 0.05; value: xenoCanvas.temporalSmoothing; onMoved: xenoCanvas.temporalSmoothing = value }
                                            Text { text: xenoCanvas.temporalSmoothing.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("Speed"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { Layout.fillWidth: true; from: 0.2; to: 3.5; stepSize: 0.1; value: xenoCanvas.flightSpeed; onMoved: xenoCanvas.flightSpeed = value }
                                            Text { text: xenoCanvas.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                        RowLayout {
                                            visible: tools.terrain || root.inAutobraneGrid
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("Sharp"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { Layout.fillWidth: true; from: 3.0; to: 24.0; stepSize: 0.5; value: xenoCanvas.fmriSharpness; onMoved: xenoCanvas.fmriSharpness = value }
                                            Text { text: xenoCanvas.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                        RowLayout {
                                            visible: tools.in3D && !root.inAutobraneGrid
                                            Layout.fillWidth: true; spacing: 6
                                            Text { text: qsTr("Wire"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 42 }
                                            StudioSlider { Layout.fillWidth: true; from: 0.3; to: 3.5; stepSize: 0.1; value: xenoCanvas.wireBoldness; onMoved: xenoCanvas.wireBoldness = value }
                                            Text { text: xenoCanvas.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight }
                                        }
                                    }

                                    // Cross-Model Compare Mode Strip
                                    RowLayout {
                                        visible: tools.terrain && xenoCanvas.braneSpace === "xenobrane"
                                        Layout.fillWidth: true; spacing: -1
                                        XenoPill { Layout.fillWidth: true; solidActive: true; text: qsTr("Overlay"); active: xenoCanvas.compareMode === "overlay"; tipHeading: qsTr("CONSENSUS OVERLAY"); tip: qsTr("Display consensus terrain with all visible model ribbons overlaid."); onClicked: xenoCanvas.compareMode = "overlay" }
                                        XenoPill { Layout.fillWidth: true; solidActive: true; text: "A−B"; active: xenoCanvas.compareMode === "diff"; tipHeading: qsTr("PAIRWISE DIFF (A − B)"); tip: qsTr("Render signed terrain contrast between Model A and Model B."); onClicked: xenoCanvas.compareMode = "diff" }
                                        XenoPill { Layout.fillWidth: true; solidActive: true; text: "A−X"; active: xenoCanvas.compareMode === "consensus_delta"; tipHeading: qsTr("CONSENSUS DELTA (A − X)"); tip: qsTr("Render signed contrast between Model A and the multi-model consensus."); onClicked: xenoCanvas.compareMode = "consensus_delta" }
                                    }

                                    RowLayout {
                                        visible: tools.terrain && xenoCanvas.braneSpace === "xenobrane" && xenoCanvas.compareMode !== "overlay"
                                        Layout.fillWidth: true; spacing: 5
                                        ComboBox {
                                            Layout.fillWidth: true; implicitHeight: 24
                                            model: root.selectedFlightModels
                                            onActivated: xenoCanvas.modelA = currentText
                                        }
                                        Text { visible: xenoCanvas.compareMode === "diff"; text: "−"; color: theme.textPrimary; font.bold: true }
                                        ComboBox {
                                            visible: xenoCanvas.compareMode === "diff"
                                            Layout.fillWidth: true; implicitHeight: 24
                                            model: root.selectedFlightModels
                                            currentIndex: Math.min(1, root.selectedFlightModels.length - 1)
                                            onActivated: xenoCanvas.modelB = currentText
                                        }
                                    }

                                    // Mind Reader Focus Selector
                                    Flow {
                                        Layout.fillWidth: true; spacing: 3
                                        XenoPill {
                                            visible: xenoCanvas.braneSpace === "xenobrane"
                                            text: qsTr("All")
                                            solidActive: true
                                            active: xenoCanvas.focusModel === ""
                                            tipHeading: qsTr("CONSENSUS FOCUS")
                                            tip: qsTr("Show shared multi-model consensus concept alignment.")
                                            onClicked: xenoCanvas.focusModel = ""
                                        }
                                        Repeater {
                                            model: xenoCanvas.braneSpace === "autobrane" ? xenoCanvas.modelOutputs : xenoCanvas.traceSummaries
                                            delegate: XenoPill {
                                                required property var modelData
                                                text: (modelData.display_name || modelData.model_id).split(" ")[0]
                                                edgeColor: modelData.color || root.secondaryCol
                                                tipHeading: (modelData.display_name || modelData.model_id).toUpperCase()
                                                tip: (modelData.top_concept || "—") +
                                                     (Number(modelData.out_of_brane || -1) >= 0 ? qsTr(" · OOB %1%").arg(Math.round(Number(modelData.out_of_brane) * 100)) : "")
                                                active: xenoCanvas.focusModel === modelData.model_id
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

                            // Search and pinned concepts (minimal headerless search bar)
                            Rectangle {
                                Layout.fillWidth: true
                                id: pinCard
                                implicitHeight: xSearchCol.implicitHeight + 10
                                radius: 0
                                color: root.panelCol
                                border.width: 0

                                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: root.borderCol }

                                ColumnLayout {
                                    id: xSearchCol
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
                                            border.color: xenoSearchField.activeFocus ? theme.borderStrong : root.borderCol
                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 4; spacing: 5
                                                Image {
                                                    width: 12; height: 12; sourceSize: Qt.size(24, 24)
                                                    source: theme.iconUrl("ic_search", theme.textMuted)
                                                }
                                                TextInput {
                                                    id: xenoSearchField
                                                    Layout.fillWidth: true; Layout.fillHeight: true
                                                    verticalAlignment: Text.AlignVCenter
                                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; clip: true
                                                    selectByMouse: true
                                                    text: xenoCanvas.searchQuery
                                                    onTextEdited: xenoCanvas.searchQuery = text
                                                    onAccepted: if (text.trim().length > 0) xenoCanvas.extractConceptQuery(text)
                                                }
                                            }
                                            HoverHandler { id: xsHov }
                                            StudioTip {
                                                visible: xsHov.hovered && !xenoSearchField.activeFocus
                                                heading: qsTr("SCULPT SEARCH // %1 CONCEPTS").arg(root.formatCount(xenoCanvas.conceptCount))
                                                text: qsTr("Filter atlas concepts or press Enter to extract any phrase into a live shared sculpt pin.")
                                            }
                                        }
                                        XenoPill {
                                            iconName: "ic_plus"
                                            active: xenoSearchField.text.trim().length > 0
                                            pillEnabled: xenoSearchField.text.trim().length > 0
                                            tipHeading: qsTr("EXTRACT CONCEPT PIN")
                                            tip: qsTr("Project the entered phrase onto the shared Xenobrane and add as a sculpt pin.")
                                            onClicked: xenoCanvas.extractConceptQuery(xenoSearchField.text)
                                        }
                                        XenoPill {
                                            iconName: "ic_close"
                                            visible: xenoCanvas.searchQuery.length > 0 || xenoCanvas.pinnedConceptId >= 0 || xenoCanvas.extractedMatches.length > 0 || xenoCanvas.pins.length > 0
                                            tipHeading: qsTr("CLEAR SEARCH / PINS")
                                            tip: qsTr("Clear search results or remove all active shared sculpt pins.")
                                            onClicked: {
                                                if (xenoSearchField.text.length > 0 || xenoCanvas.extractedMatches.length > 0) {
                                                    xenoSearchField.text = ""; xenoCanvas.clearSearch()
                                                } else {
                                                    xenoCanvas.clearPins()
                                                }
                                            }
                                        }
                                    }

                                    // Atlas / Extracted Search Hits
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
                                            width: ListView.view.width; height: 20; radius: 0
                                            color: isPinned ? theme.hover : root.groundCol
                                            border.width: 1; border.color: isPinned ? theme.borderStrong : root.borderCol

                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                                Text { Layout.fillWidth: true; text: modelData.name; font.family: "monospace"; font.pixelSize: 11; font.bold: isPinned; color: theme.textPrimary; elide: Text.ElideRight }
                                                StudioButton { text: "+"; compact: true; implicitWidth: 18; implicitHeight: 16; edgeColor: theme.amber; tip: qsTr("Drop +1.0 excitation pin"); onClicked: xenoCanvas.addPinForConcept(modelData.id, 1.0) }
                                                StudioButton { text: "−"; compact: true; implicitWidth: 18; implicitHeight: 16; edgeColor: theme.cyan; tip: qsTr("Drop −1.0 ablation pin"); onClicked: xenoCanvas.addPinForConcept(modelData.id, -1.0) }
                                            }
                                            MouseArea {
                                                anchors.fill: parent; anchors.rightMargin: 42; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                                onEntered: xenoCanvas.hoveredConceptId = modelData.id
                                                onExited: if (xenoCanvas.hoveredConceptId === modelData.id) xenoCanvas.hoveredConceptId = -1
                                                onClicked: xenoCanvas.pinnedConceptId = modelData.id
                                            }
                                        }
                                    }

                                    // Armed Shared 3D Sculpt Pins (symbol-only locate/lock/delete + hairline needle slider)
                                    ListView {
                                        Layout.fillWidth: true
                                        visible: xenoCanvas.pins.length > 0
                                        Layout.preferredHeight: Math.min(root.subView === 2 ? 216 : 108, xenoCanvas.pins.length * 48)
                                        clip: true; spacing: 4
                                        model: xenoCanvas.pins
                                        delegate: Rectangle {
                                            required property var modelData
                                            property real liveBeta: Number(modelData.delta_beta)
                                            readonly property bool isPos: liveBeta > 0.04
                                            readonly property bool isNeg: liveBeta < -0.04
                                            readonly property bool isLocked: !!modelData.locked
                                            readonly property color pinCol: isPos ? theme.amber : (isNeg ? theme.cyan : theme.textMuted)
                                            width: ListView.view.width; height: 44; radius: 0
                                            color: root.groundCol
                                            border.width: 1; border.color: isLocked ? theme.borderStrong : root.borderCol

                                            Rectangle {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: 2; color: pinCol
                                            }

                                            Connections {
                                                target: xenoCanvas
                                                function onPinBetaChanged(pinId, deltaBeta) {
                                                    if (pinId === modelData.id && !xPinSlider.pressed)
                                                        liveBeta = deltaBeta
                                                }
                                            }

                                            ColumnLayout {
                                                anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 4
                                                anchors.topMargin: 2; anchors.bottomMargin: 2; spacing: 1
                                                RowLayout {
                                                    Layout.fillWidth: true; spacing: 3
                                                    Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: pinCol }
                                                    Text { Layout.fillWidth: true; text: modelData.label; font.pixelSize: 11; font.weight: Font.DemiBold; color: theme.textPrimary; elide: Text.ElideRight }
                                                    Text { text: (liveBeta >= 0 ? "+" : "") + liveBeta.toFixed(1); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                                    StudioButton { iconName: "ic_locate"; compact: true; quiet: true; implicitWidth: 20; implicitHeight: 20; tipHeading: qsTr("LOCATE PIN"); tip: qsTr("Center camera on %1.").arg(modelData.label); onClicked: xenoCanvas.locatePin(modelData.id) }
                                                    StudioButton { iconName: isLocked ? "ic_lock" : "ic_unlock"; compact: true; quiet: !isLocked; active: isLocked; accent: pinCol; implicitWidth: 20; implicitHeight: 20; tipHeading: isLocked ? qsTr("LOCKED PIN") : qsTr("UNLOCKED PIN"); tip: qsTr("Toggle pin lock for server-side steering & porting."); onClicked: xenoCanvas.togglePinLock(modelData.id) }
                                                    StudioButton { iconName: "ic_close"; compact: true; quiet: true; implicitWidth: 20; implicitHeight: 20; tip: qsTr("Remove pin"); onClicked: xenoCanvas.removePin(modelData.id) }
                                                }
                                                StudioSlider {
                                                    id: xPinSlider
                                                    Layout.fillWidth: true; implicitHeight: 14
                                                    from: -2.0; to: 2.0; stepSize: 0.1; value: liveBeta
                                                    activeColor: pinCol
                                                    onMoved: { liveBeta = value; xenoCanvas.setPinBeta(modelData.id, value) }
                                                }
                                            }
                                        }
                                    }

                                    // Port Pins -> Model Tab(s) Section
                                    ColumnLayout {
                                        visible: root.subView === 2 || xenoCanvas.pins.length > 0
                                        Layout.fillWidth: true
                                        spacing: 5

                                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: qsTr("Port"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted }
                                            Item { Layout.fillWidth: true }
                                            Row {
                                                spacing: 3
                                                Repeater {
                                                    model: root.modelTabs
                                                    delegate: Rectangle {
                                                        readonly property bool sel: root.selectedPortTargets.indexOf(modelData.id) >= 0
                                                        readonly property color mCol: modelData.accent
                                                        width: 24; height: 22; radius: 0
                                                        color: sel ? root.groundCol : "transparent"
                                                        border.width: 1; border.color: sel ? theme.borderStrong : root.borderCol
                                                        Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 2; color: mCol; opacity: sel ? 1.0 : 0.3 }
                                                        Image { anchors.centerIn: parent; width: 13; height: 13; source: theme.iconUrl(modelData.logo, theme.textPrimary); sourceSize: Qt.size(26, 26); opacity: sel ? 1.0 : 0.35 }
                                                        HoverHandler { id: ptHov }
                                                        StudioTip { visible: ptHov.hovered; stripeColor: mCol; heading: modelData.displayName.toUpperCase(); text: sel ? qsTr("Target selected for pin porting.") : qsTr("Click to include as port target.") }
                                                        MouseArea {
                                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                            onClicked: root.selectedPortTargets = root.toggleInList(root.selectedPortTargets, modelData.id)
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        StudioButton {
                                            Layout.fillWidth: true
                                            primary: xenoCanvas.pins.length > 0 && root.selectedPortTargets.length > 0
                                            enabled: xenoCanvas.pins.length > 0 && root.selectedPortTargets.length > 0 && !engine.xenoPortBusy
                                            text: engine.xenoPortBusy ? qsTr("Porting…") : qsTr("Port (%1)").arg(xenoCanvas.pins.length)
                                            tipHeading: qsTr("PORT SHARED PINS VIA W_PK+")
                                            tip: qsTr("Lift shared Xenobrane sculpt pins into each selected target model's hidden space.")
                                            onClicked: engine.portXenobranePins(
                                                root.activeBundle.bundle_id,
                                                xenoCanvas.exportPinsPayload(),
                                                root.selectedPortTargets, -1, -1, false, true)
                                        }

                                        Flow {
                                            visible: root.subView === 2
                                            Layout.fillWidth: true; spacing: 4
                                            Repeater {
                                                model: root.selectedPortTargets
                                                delegate: StudioButton {
                                                    readonly property var pal: theme.paletteForId(modelData)
                                                    compact: true
                                                    edgeColor: pal.accent || root.secondaryCol
                                                    text: (pal.shortCode || modelData) + " ↗"
                                                    tip: qsTr("Open %1 Autobrane workspace").arg(pal.displayName || modelData)
                                                    onClicked: root.navigateToModelAutobrane(modelData)
                                                }
                                            }
                                        }
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        visible: xenoCanvas.sculptStatus.length > 0
                                        text: xenoCanvas.sculptStatus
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
                                    clip: true; spacing: 1
                                    model: xenoCanvas.topConcepts

                                    delegate: ConceptRow {
                                        surface: xenoCanvas
                                        accent: root.accentCol
                                        depthContext: root.layerLabelAt(Math.round(xenoCanvas.depthT))
                                        onAddPin: xenoCanvas.addPinForConcept(modelData.id, 1.0)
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

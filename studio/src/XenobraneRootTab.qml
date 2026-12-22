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
    property var selectedBuildModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedFlightModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedPortTargets: ["qwen4", "deepseek"]
    property string matrixMetric: "mnn25"  // "mnn25" | "cka"
    property int selectedBundleIdx: 0
    property var lastPortResult: ({})
    property string selectedProbeBank: "10k"   // "1k" (default 64D) | "10k" (default 256D)
    property int selectedKDim: 256             // 64 | 128 | 256 | 512

    readonly property var modelTabs: theme.tabs.slice(1)
    readonly property var activeBundle: {
        if (engine.xenoBundles.length > 0 && selectedBundleIdx < engine.xenoBundles.length)
            return engine.xenoBundles[selectedBundleIdx]
        return {
            bundle_id: "preview_atlas",
            name: qsTr("Canonical Frontier Preview"),
            probe_bank_name: "FHK-10K",
            concept_count: 10000,
            k_dim: 256,
            mean_layout_fidelity: 0.224,
            member_ids: ["qwen4", "nemochonk", "deepseek", "muse"],
            member_names: ["Qwen 4", "Mistral NemoChonk", "DeepSeek-V4.1", "Meta Muse Glimmer 1.5"],
            member_themes: ["#A855F7", "#CF3C4E", "#38BDF8", "#0866FF"],
            member_effective_rank: [279.7, 364.4, 232.4, 594.5],
            member_variance_captured: [0.768, 0.765, 0.782, 0.654],
            mnn25_matrix: [1.0, 0.62, 0.68, 0.65,  0.62, 1.0, 0.64, 0.61,  0.68, 0.64, 1.0, 0.71,  0.65, 0.61, 0.71, 1.0],
            cka_matrix:   [1.0, 0.81, 0.86, 0.84,  0.81, 1.0, 0.83, 0.79,  0.86, 0.83, 1.0, 0.88,  0.84, 0.79, 0.88, 1.0]
        }
    }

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
    component XenoPill: Rectangle {
        id: pill
        property string text: ""
        property bool active: false
        property color activeColor: root.accentCol
        property bool pillEnabled: true
        property string tip: ""
        signal clicked()

        implicitHeight: 24
        implicitWidth: pillLbl.implicitWidth + 14
        height: 24
        radius: root.cornerRadius
        opacity: pillEnabled ? 1.0 : 0.42
        color: active
               ? Qt.rgba(activeColor.r, activeColor.g, activeColor.b, 0.24)
               : (pillMa.containsMouse && pillEnabled ? Qt.rgba(1, 1, 1, 0.08) : root.cellCol)
        border.width: 1
        border.color: active ? activeColor : (pillMa.containsMouse && pillEnabled ? root.secondaryCol : root.borderCol)

        Text {
            id: pillLbl
            anchors.centerIn: parent
            text: pill.text
            font.family: "monospace"; font.pixelSize: 9; font.bold: pill.active
            color: pill.active ? theme.textPrimary : theme.textMuted
        }
        MouseArea {
            id: pillMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: pill.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: pill.clicked()
        }
        ToolTip.visible: pill.tip.length > 0 && pillMa.containsMouse
        ToolTip.delay: 260
        ToolTip.text: pill.tip
    }

    Connections {
        target: engine
        function onXenoFlightReady(result) {
            xenoCanvas.ingestFlightResult(result)
        }
        function onXenoPinsPorted(result) {
            root.lastPortResult = result
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "xeno_probe") {
                probePathInput.text = path
                root.maybeInferBankFromPath(path)
            } else if (tag === "xeno_bundle") {
                xenoCanvas.loadBundleFile(path)
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── XENOBRANE SUB-VIEW BAR ───────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 42
            color: root.panelCol

            Rectangle {
                anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                height: 1; color: root.borderCol
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14; anchors.rightMargin: 14
                spacing: 10

                Row {
                    spacing: 8
                    Image {
                        width: 20; height: 20
                        source: "qrc:/assets/autobrane.svg"
                        sourceSize: Qt.size(40, 40)
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        text: qsTr("XENOBRANE")
                        font.family: "monospace"; font.pixelSize: 12; font.bold: true
                        color: root.accentCol
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                Rectangle { width: 1; height: 18; color: root.borderCol }

                Row {
                    spacing: 6
                    Repeater {
                        model: [
                            qsTr("BUILD & ATLAS"),
                            qsTr("MULTI-MODEL FLIGHT"),
                            qsTr("SCULPT & PORT PINS")
                        ]
                        delegate: Rectangle {
                            readonly property bool active: root.subView === index
                            height: 26
                            width: svTxt.implicitWidth + 20
                            radius: root.cornerRadius
                            color: active
                                   ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22)
                                   : "transparent"
                            border.width: active ? 1 : 0
                            border.color: root.accentCol

                            Text {
                                id: svTxt
                                anchors.centerIn: parent
                                text: modelData
                                font.family: "monospace"; font.pixelSize: 10; font.bold: active
                                color: active ? theme.textPrimary : theme.textMuted
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: root.subView = index
                            }
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                // Compact DIM / FIDELITY / OUT-OF-BRANE Telemetry Pills in Header Bar
                Rectangle {
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: hdrDimTxt.implicitWidth + 12
                    radius: root.cornerRadius
                    color: root.activeKDim >= 256 ? Qt.rgba(0.22, 0.74, 0.97, 0.16) : root.cellCol
                    border.width: 1
                    border.color: root.activeKDim >= 256 ? "#38BDF8" : root.borderCol
                    Text {
                        id: hdrDimTxt; anchors.centerIn: parent
                        text: qsTr("DIM %1D").arg(root.activeKDim)
                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                        color: root.activeKDim >= 256 ? "#7DD3FC" : theme.textMuted
                    }
                    HoverHandler { id: hdrDimHov }
                    ToolTip.visible: hdrDimHov.hovered
                    ToolTip.delay: 260
                    ToolTip.text: qsTr("Shared Xenobrane consensus subspace dimensionality (%1D)").arg(root.activeKDim)
                }

                XenoPill {
                    text: root.activeMeanFidelity >= 0
                          ? qsTr("FID %1%").arg((root.activeMeanFidelity * 100.0).toFixed(1))
                          : qsTr("FIDELITY")
                    active: xenoCanvas.showFidelityOverlay
                    activeColor: root.fidelityBadgeColor(root.activeMeanFidelity)
                    tip: qsTr("Mean 15-NN 2.5D Layout Fidelity — click to toggle FIDELITY distortion overlay on canvas")
                    onClicked: xenoCanvas.showFidelityOverlay = !xenoCanvas.showFidelityOverlay
                }

                Rectangle {
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: hdrOobTxt.implicitWidth + 12
                    radius: root.cornerRadius
                    readonly property color oCol: root.oobBadgeColor(xenoCanvas.liveOutOfBrane)
                    color: xenoCanvas.liveOutOfBrane >= 0
                           ? Qt.rgba(oCol.r, oCol.g, oCol.b, 0.16)
                           : root.cellCol
                    border.width: 1
                    border.color: xenoCanvas.liveOutOfBrane >= 0 ? oCol : root.borderCol
                    Text {
                        id: hdrOobTxt; anchors.centerIn: parent
                        text: xenoCanvas.liveOutOfBrane >= 0
                              ? qsTr("OOB %1%").arg((xenoCanvas.liveOutOfBrane * 100.0).toFixed(1))
                              : qsTr("OOB —")
                        font.family: "monospace"; font.pixelSize: 9; font.bold: xenoCanvas.liveOutOfBrane >= 0
                        color: xenoCanvas.liveOutOfBrane >= 0 ? parent.oCol : theme.textMuted
                    }
                    HoverHandler { id: hdrOobHov }
                    ToolTip.visible: hdrOobHov.hovered
                    ToolTip.delay: 260
                    ToolTip.text: qsTr("Out-of-Brane Energy Ratio (||h⊥|| / ||h||) across visible flight trace(s)")
                }

                Text {
                    text: qsTr("Bundle: %1").arg(root.activeBundle.name || "—")
                    font.family: "monospace"; font.pixelSize: 10
                    color: root.secondaryCol
                }

                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: loadBdlTxt.implicitWidth + 16
                    radius: root.cornerRadius
                    color: root.cellCol
                    border.width: 1; border.color: root.borderCol
                    Text {
                        id: loadBdlTxt; anchors.centerIn: parent
                        text: qsTr("OPEN .XBRN2")
                        font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                    }
                    MouseArea {
                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                        onClicked: filePicker.openFile(qsTr("Open Xenobrane Bundle (.xbrn2)"), "xeno_bundle")
                    }
                }
            }
        }

        // ── SUB-VIEW CONTENT (0 = BUILD & ATLAS, 1..2 = UNIFIED CORTICAL STACK OBSERVATORY) ──
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.subView === 0 ? 0 : 1

            // ══════════════════════════════════════════════════════════════════════════════════
            // SUB-VIEW 0: BUILD & ATLAS (GPU cuSOLVER Procrustes + Grand Alignment Matrix)
            // ══════════════════════════════════════════════════════════════════════════════════
            ScrollView {
                clip: true
                contentWidth: availableWidth

                ColumnLayout {
                    width: parent.width - 28
                    x: 14; y: 14
                    spacing: 14

                    GridLayout {
                        Layout.fillWidth: true
                        columns: root.width >= 1020 ? 2 : 1
                        columnSpacing: 14
                        rowSpacing: 14

                        // Left: Native Generalized Orthogonal Procrustes Builder
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: buildCol.implicitHeight + 24
                            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                            color: root.panelCol
                            border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                id: buildCol
                                anchors.fill: parent; anchors.margins: 12
                                spacing: 10

                                Text {
                                    text: qsTr("BUILD CROSS-MODEL XENOBRANE (GPU cuSOLVER PROCRUSTES)")
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: root.accentCol
                                }

                                Text {
                                    text: qsTr("SELECT 2–7 MODELS TO ALIGN (%n models)", "", root.selectedBuildModels.length)
                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                }

                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Repeater {
                                        model: root.modelTabs
                                        delegate: Rectangle {
                                            readonly property bool chosen: root.selectedBuildModels.indexOf(modelData.id) >= 0
                                            readonly property color mCol: modelData.accent
                                            height: 34
                                            width: chipRow.implicitWidth + 16
                                            radius: root.cornerRadius
                                            color: chosen ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.22) : root.cellCol
                                            border.width: chosen ? 1.5 : 1
                                            border.color: chosen ? mCol : root.borderCol

                                            Row {
                                                id: chipRow
                                                anchors.centerIn: parent; spacing: 6
                                                Image { width: 18; height: 18; source: modelData.logo; sourceSize: Qt.size(36, 36); anchors.verticalCenter: parent.verticalCenter }
                                                Text { text: modelData.displayName; font.family: "monospace"; font.pixelSize: 10; color: chosen ? theme.textPrimary : theme.textMuted; anchors.verticalCenter: parent.verticalCenter }
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: root.selectedBuildModels = root.toggleInList(root.selectedBuildModels, modelData.id)
                                            }
                                        }
                                    }
                                }

                                GridLayout {
                                    Layout.fillWidth: true
                                    columns: 2
                                    columnSpacing: 10; rowSpacing: 8

                                    Text { text: qsTr("Bundle Name"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                    Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 30
                                        radius: root.cornerRadius; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        TextInput {
                                            id: bundleNameInput
                                            anchors.fill: parent; anchors.margins: 6
                                            text: "frontier_xenobrane"
                                            font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                            verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        }
                                    }

                                    Text { text: qsTr("Probe Bank JSON"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 30
                                            radius: root.cornerRadius; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            TextInput {
                                                id: probePathInput
                                                anchors.fill: parent; anchors.margins: 6
                                                text: ""
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                                onTextEdited: root.maybeInferBankFromPath(text)
                                            }
                                            Text {
                                                anchors.fill: parent; anchors.margins: 6
                                                visible: probePathInput.text.length === 0
                                                text: qsTr("Auto-detect FHK-1000 / FHK-10K in probe_dir")
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                                verticalAlignment: Text.AlignVCenter
                                            }
                                        }
                                        Rectangle {
                                            Layout.preferredHeight: 30; Layout.preferredWidth: 72
                                            radius: root.cornerRadius; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            Text { anchors.centerIn: parent; text: qsTr("BROWSE"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: filePicker.openFile(qsTr("Select Probe Bank JSON"), "xeno_probe") }
                                        }
                                    }

                                    Text { text: qsTr("Probe Scale"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        XenoPill {
                                            text: qsTr("10K FULL (256D DEF)")
                                            active: root.selectedProbeBank === "10k"
                                            activeColor: root.accentCol
                                            tip: qsTr("Full 10,000-concept bank — auto-selects 256D Procrustes sweet spot")
                                            onClicked: root.applyProbeBankDefaultDim("10k")
                                        }
                                        XenoPill {
                                            text: qsTr("1K FAST (64D DEF)")
                                            active: root.selectedProbeBank === "1k"
                                            activeColor: root.secondaryCol
                                            tip: qsTr("1,000-concept fast bank — auto-selects 64D sample-safe subspace")
                                            onClicked: root.applyProbeBankDefaultDim("1k")
                                        }
                                        Item { Layout.fillWidth: true }
                                    }

                                    Text { text: qsTr("Brane DIM"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Repeater {
                                            model: [64, 128, 256, 512]
                                            delegate: XenoPill {
                                                required property int modelData
                                                text: modelData + "D"
                                                active: root.selectedKDim === modelData
                                                activeColor: modelData === 256 ? "#38BDF8" : root.accentCol
                                                tip: modelData === 256
                                                     ? qsTr("256D consensus sweet spot (~77% variance captured, <1.6% overfit gap on 10K)")
                                                     : qsTr("Project & Procrustes-align in %1D shared subspace").arg(modelData)
                                                onClicked: root.selectedKDim = modelData
                                            }
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: root.selectedKDim === 256
                                                  ? qsTr("Sweet spot for 10K")
                                                  : (root.selectedKDim === 512 ? qsTr("High-D (best ≥10K)") : "")
                                            font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                            elide: Text.ElideRight
                                        }
                                    }
                                }

                                RowLayout {
                                    Layout.fillWidth: true; spacing: 8
                                    property bool reuseNpz: true
                                    property bool exportV1: true
                                    id: buildOptsRow
                                    Rectangle {
                                        height: 26; implicitWidth: npzLbl.implicitWidth + 16; radius: 4
                                        color: buildOptsRow.reuseNpz ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.20) : root.cellCol
                                        border.width: 1; border.color: buildOptsRow.reuseNpz ? root.accentCol : root.borderCol
                                        Text {
                                            id: npzLbl; anchors.centerIn: parent
                                            text: (buildOptsRow.reuseNpz ? "● " : "○ ") + qsTr("REUSE .NPZ CACHE")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: buildOptsRow.reuseNpz
                                            color: buildOptsRow.reuseNpz ? theme.textPrimary : theme.textMuted
                                        }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: buildOptsRow.reuseNpz = !buildOptsRow.reuseNpz }
                                    }
                                    Rectangle {
                                        height: 26; implicitWidth: v1Lbl.implicitWidth + 16; radius: 4
                                        color: buildOptsRow.exportV1 ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.20) : root.cellCol
                                        border.width: 1; border.color: buildOptsRow.exportV1 ? root.secondaryCol : root.borderCol
                                        Text {
                                            id: v1Lbl; anchors.centerIn: parent
                                            text: (buildOptsRow.exportV1 ? "● " : "○ ") + qsTr("EXPORT V1 AUTOBRANE PACKS")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: buildOptsRow.exportV1
                                            color: buildOptsRow.exportV1 ? theme.textPrimary : theme.textMuted
                                        }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: buildOptsRow.exportV1 = !buildOptsRow.exportV1 }
                                    }
                                    Item { Layout.fillWidth: true }
                                    Rectangle {
                                        Layout.preferredHeight: 32; Layout.preferredWidth: buildBtnTxt.implicitWidth + 28
                                        radius: root.cornerRadius
                                        color: root.selectedBuildModels.length >= 2 ? root.accentCol : root.cellCol
                                        border.width: 1; border.color: root.accentCol
                                        Text {
                                            id: buildBtnTxt; anchors.centerIn: parent
                                            text: qsTr("BUILD XENOBRANE")
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                            color: root.selectedBuildModels.length >= 2 ? root.accentFgCol : theme.textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            enabled: root.selectedBuildModels.length >= 2
                                            onClicked: engine.startXenobraneBuild(
                                                bundleNameInput.text, probePathInput.text,
                                                root.selectedBuildModels, root.selectedKDim,
                                                root.selectedProbeBank === "1k" ? 1000 : 0, 10,
                                                buildOptsRow.reuseNpz, buildOptsRow.exportV1)
                                        }
                                    }
                                }

                                Repeater {
                                    model: engine.xenoBuildJobs
                                    delegate: Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 54
                                        radius: root.cornerRadius; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 8; spacing: 4
                                            RowLayout {
                                                Layout.fillWidth: true
                                                Text {
                                                    text: (modelData.bundle_id || "") + " · " + ((modelData.state === "error" && modelData.error) ? ("Error: " + modelData.error) : (modelData.stage || ""))
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    color: modelData.state === "error" ? "#f87171" : theme.textPrimary
                                                    elide: Text.ElideRight; Layout.fillWidth: true
                                                }
                                                Text { text: Math.round((modelData.progress || 0) * 100) + "%"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: modelData.state === "error" ? "#f87171" : root.accentCol }
                                            }
                                            ProgressBar { Layout.fillWidth: true; value: modelData.progress || 0 }
                                        }
                                    }
                                }
                            }
                        }

                        // Right: Saved Bundles & Interactive N x N Mutual-25NN / Linear CKA Grand Matrix
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: Math.max(360, matCol.implicitHeight + 24)
                            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                            color: root.panelCol
                            border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                id: matCol
                                anchors.fill: parent; anchors.margins: 12
                                spacing: 10

                                RowLayout {
                                    Layout.fillWidth: true
                                    Text {
                                        text: qsTr("GRAND ALIGNMENT MATRIX (%1)").arg(root.matrixMetric === "mnn25" ? "Mutual-25NN" : "Linear CKA")
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: root.secondaryCol
                                    }
                                    Item { Layout.fillWidth: true }
                                    Repeater {
                                        model: [
                                            { id: "mnn25", label: "MUTUAL-25NN" },
                                            { id: "cka",   label: "LINEAR CKA" }
                                        ]
                                        delegate: Rectangle {
                                            readonly property bool on: root.matrixMetric === modelData.id
                                            height: 24; width: mtTxt.implicitWidth + 14
                                            radius: root.cornerRadius
                                            color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22) : root.cellCol
                                            border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                                            Text { id: mtTxt; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; color: on ? theme.textPrimary : theme.textMuted }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.matrixMetric = modelData.id }
                                        }
                                    }
                                }

                                Flow {
                                    Layout.fillWidth: true; spacing: 6
                                    Repeater {
                                        model: engine.xenoBundles
                                        delegate: Rectangle {
                                            readonly property bool sel: root.selectedBundleIdx === index
                                            height: 26; width: bdlLbl.implicitWidth + 16
                                            radius: root.cornerRadius
                                            color: sel ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.cellCol
                                            border.width: 1; border.color: sel ? root.accentCol : root.borderCol
                                            Text {
                                                id: bdlLbl; anchors.centerIn: parent
                                                text: (modelData.name || modelData.bundle_id) + " (" + (modelData.concept_count || 0) + "C · " + (modelData.k_dim || 64) + "D)"
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: sel ? theme.textPrimary : theme.textMuted
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: {
                                                    root.selectedBundleIdx = index
                                                    if (modelData.path) xenoCanvas.loadBundleFile(modelData.path)
                                                }
                                            }
                                        }
                                    }
                                    Text {
                                        visible: engine.xenoBundles.length === 0
                                        text: qsTr("Showing preview alignment matrix (build or open a bundle to populate live metrics)")
                                        font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                    }
                                }

                                Item {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 240
                                    readonly property var members: root.activeBundle.member_names || []
                                    readonly property var themes: root.activeBundle.member_themes || []
                                    readonly property var vals: root.matrixMetric === "mnn25"
                                                                ? (root.activeBundle.mnn25_matrix || [])
                                                                : (root.activeBundle.cka_matrix || [])
                                    readonly property int n: members.length

                                    GridLayout {
                                        anchors.fill: parent
                                        columns: parent.n + 1
                                        columnSpacing: 4; rowSpacing: 4

                                        Text {
                                            text: root.matrixMetric === "mnn25" ? "MNN25" : "CKA"
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            horizontalAlignment: Text.AlignHCenter; Layout.preferredWidth: 88
                                        }
                                        Repeater {
                                            model: parent.parent.n
                                            delegate: Text {
                                                text: (parent.parent.members[index] || "").split(" ")[0]
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                color: parent.parent.themes[index] || root.secondaryCol
                                                horizontalAlignment: Text.AlignHCenter
                                                Layout.fillWidth: true; Layout.preferredWidth: 1
                                                elide: Text.ElideRight
                                            }
                                        }
                                        Repeater {
                                            model: parent.parent.n * (parent.parent.n + 1)
                                            delegate: Rectangle {
                                                readonly property int cols: root.activeBundle.member_names.length + 1
                                                readonly property int r: Math.floor(index / cols)
                                                readonly property int c: index % cols
                                                readonly property bool isHdr: c === 0
                                                readonly property double score: (!isHdr && (r * (cols - 1) + (c - 1)) < (root.matrixMetric === "mnn25" ? root.activeBundle.mnn25_matrix.length : root.activeBundle.cka_matrix.length))
                                                                                ? (root.matrixMetric === "mnn25" ? root.activeBundle.mnn25_matrix[r * (cols - 1) + (c - 1)] : root.activeBundle.cka_matrix[r * (cols - 1) + (c - 1)])
                                                                                : 0.0
                                                Layout.fillWidth: !isHdr
                                                Layout.preferredWidth: isHdr ? 88 : 1
                                                Layout.fillHeight: true
                                                radius: root.cornerRadius
                                                color: isHdr ? "transparent"
                                                             : (r === c - 1
                                                                ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                                                : Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, Math.max(0.08, Math.min(0.85, score * 0.78))))
                                                border.width: isHdr ? 0 : 1
                                                border.color: isHdr ? "transparent" : root.borderCol
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: isHdr ? (root.activeBundle.member_names[r] || "").split(" ")[0] : (score * 100.0).toFixed(1) + "%"
                                                    font.family: "monospace"; font.pixelSize: isHdr ? 9 : 11; font.bold: isHdr || r === c - 1
                                                    color: isHdr ? (root.activeBundle.member_themes[r] || theme.textPrimary)
                                                                 : (score > 0.72 && r !== c - 1 ? "#070912" : theme.textPrimary)
                                                }
                                            }
                                        }
                                    }
                                }

                                // Per-Member Spectral Diagnostics (eRank & % Variance Captured)
                                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text {
                                        text: qsTr("MEMBER SPECTRAL COVERAGE (%1D SUBSPACE)").arg(root.activeKDim)
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: root.accentCol
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        visible: root.activeMeanFidelity >= 0
                                        text: qsTr("15-NN FIDELITY %1%").arg((root.activeMeanFidelity * 100.0).toFixed(1))
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: root.fidelityBadgeColor(root.activeMeanFidelity)
                                    }
                                }

                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Repeater {
                                        model: (root.activeBundle.member_names || []).length
                                        delegate: Rectangle {
                                            readonly property string mName: String((root.activeBundle.member_names || [])[index] || ("M" + index))
                                            readonly property color mCol: String((root.activeBundle.member_themes || [])[index] || root.secondaryCol)
                                            readonly property real eRankVal: root.memberEffectiveRank(index)
                                            readonly property real varCapVal: root.memberVarianceCaptured(index)
                                            height: 26
                                            width: specRow.implicitWidth + 14
                                            radius: root.cornerRadius
                                            color: root.cellCol
                                            border.width: 1
                                            border.color: Qt.rgba(mCol.r, mCol.g, mCol.b, 0.55)

                                            Row {
                                                id: specRow
                                                anchors.centerIn: parent
                                                spacing: 6
                                                Rectangle { width: 6; height: 6; radius: 3; color: mCol; anchors.verticalCenter: parent.verticalCenter }
                                                Text {
                                                    text: mName.split(" ")[0]
                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                    color: theme.textPrimary
                                                    anchors.verticalCenter: parent.verticalCenter
                                                }
                                                Text {
                                                    text: eRankVal > 0 ? qsTr("eRank %1").arg(eRankVal.toFixed(1)) : qsTr("eRank —")
                                                    font.family: "monospace"; font.pixelSize: 8
                                                    color: "#7DD3FC"
                                                    anchors.verticalCenter: parent.verticalCenter
                                                }
                                                Text {
                                                    text: varCapVal > 0 ? qsTr("%1% var").arg((varCapVal * 100.0).toFixed(1)) : qsTr("—% var")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: varCapVal >= 0.70
                                                    color: varCapVal >= 0.70 ? "#34D399" : (varCapVal > 0 ? "#F59E0B" : theme.textMuted)
                                                    anchors.verticalCenter: parent.verticalCenter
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
                                    anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                                    text: "Explain how geometric symmetry unifies neural representations across architectures"
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    onAccepted: runFlightAction.run()
                                }
                            }

                            // Quick inline model-logo visibility chips
                            Row {
                                spacing: 4
                                Repeater {
                                    model: root.modelTabs
                                    delegate: Rectangle {
                                        readonly property bool sel: root.selectedFlightModels.indexOf(modelData.id) >= 0
                                        readonly property color mCol: modelData.accent
                                        width: 28; height: 26; radius: root.cornerRadius
                                        color: sel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.24) : root.cellCol
                                        border.width: sel ? 1.5 : 1; border.color: sel ? mCol : root.borderCol
                                        Image { anchors.centerIn: parent; width: 16; height: 16; source: modelData.logo; sourceSize: Qt.size(32, 32); opacity: sel ? 1.0 : 0.42 }
                                        HoverHandler { id: mfHov }
                                        ToolTip.visible: mfHov.hovered
                                        ToolTip.text: modelData.displayName + (sel ? " (visible — click to hide)" : " (hidden — click to include)")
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

                            Rectangle {
                                id: runFlightBtn
                                Layout.preferredHeight: 26; Layout.preferredWidth: runFlTxt.implicitWidth + 18
                                radius: root.cornerRadius
                                color: engine.xenoFlightBusy ? root.cellCol : root.accentCol
                                Text {
                                    id: runFlTxt; anchors.centerIn: parent
                                    text: engine.xenoFlightBusy ? qsTr("FLYING…") : qsTr("▶ RUN FLIGHT")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: engine.xenoFlightBusy ? theme.textMuted : root.accentFgCol
                                }
                                QtObject {
                                    id: runFlightAction
                                    function run() {
                                        if (engine.connected && engine.xenoBundles.length > 0) {
                                            engine.runXenobraneQueryFlight(
                                                root.activeBundle.bundle_id, flightPromptInput.text,
                                                root.selectedFlightModels, true)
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
                                    text: qsTr("SYNC DEPTH")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: "#7DD3FC"
                                }

                                Rectangle {
                                    Layout.fillWidth: true; height: 24; radius: root.cornerRadius
                                    color: root.cellCol; border.width: 1; border.color: root.accentCol
                                    Text {
                                        anchors.centerIn: parent; width: parent.width - 6
                                        horizontalAlignment: Text.AlignHCenter; elide: Text.ElideRight
                                        text: root.layerLabelAt(Math.round(xenoCanvas.depthT))
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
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
                                                    font.family: "monospace"; font.pixelSize: 8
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
                                    text: xenoCanvas.sweepingLayers ? qsTr("❚❚ STOP") : qsTr("↕ SWEEP")
                                    active: xenoCanvas.sweepingLayers
                                    activeColor: "#38BDF8"
                                    pillEnabled: xenoCanvas.numTaps > 1
                                    tip: qsTr("Continuously sweep up and down the synchronized cross-model cortical stack")
                                    onClicked: xenoCanvas.toggleSweepLayers()
                                }
                            }
                        }

                        // ── 3D Flat Cortical Stack / 3D Planet Viewport ──────────────────────────
                        Item {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true

                            XenobraneStudioItem {
                                id: xenoCanvas
                                anchors.fill: parent
                            }

                            // Floating Top HUD Control & Camera Strip (matching LeChatonFat!)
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

                                    // Flat Brane <-> 3D Planet Morph Button
                                    Rectangle {
                                        height: 24; width: xMorphLbl.implicitWidth + 16
                                        radius: root.cornerRadius
                                        gradient: Gradient {
                                            orientation: Gradient.Horizontal
                                            GradientStop { position: 0.0; color: xenoCanvas.wrapGlobe ? "#F59E0B" : root.cellCol }
                                            GradientStop { position: 1.0; color: xenoCanvas.wrapGlobe ? "#38BDF8" : root.panelCol }
                                        }
                                        border.width: 1
                                        border.color: xenoCanvas.wrapGlobe ? "#FDE047" : root.borderCol
                                        Text {
                                            id: xMorphLbl; anchors.centerIn: parent
                                            text: xenoCanvas.wrapGlobe ? qsTr("◉ 3D PLANET  ⇄  FLAT") : qsTr("⊞ FLAT BRANE  ⇄  3D PLANET")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: xenoCanvas.wrapGlobe ? "#070912" : theme.textPrimary
                                        }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.toggleWrapGlobe() }
                                    }

                                    Rectangle { width: 1; height: 22; color: root.borderCol }

                                    XenoPill { text: qsTr("PANORAMIC");  onClicked: xenoCanvas.setCameraPreset("panoramic") }
                                    XenoPill { text: qsTr("SIDE STACK"); activeColor: "#38BDF8"; tip: qsTr("Tilt directly into the 3D Cortical Sandwich"); onClicked: xenoCanvas.setCameraPreset("side_stack") }
                                    XenoPill { text: qsTr("TOP-DOWN");   onClicked: xenoCanvas.setCameraPreset("top") }
                                    XenoPill { text: qsTr("HORIZON");    onClicked: xenoCanvas.setCameraPreset("horizon") }

                                    Rectangle { width: 1; height: 22; color: root.borderCol }

                                    // Full Stack Purple Highlight Button
                                    Rectangle {
                                        height: 24; width: xFsLbl.implicitWidth + 16
                                        radius: root.cornerRadius
                                        color: xenoCanvas.fullStack ? "#7E22CE" : root.cellCol
                                        border.width: 1; border.color: xenoCanvas.fullStack ? "#D8B4FE" : root.borderCol
                                        Text {
                                            id: xFsLbl; anchors.centerIn: parent
                                            text: xenoCanvas.fullStack ? qsTr("▤ FULL STACK: ON") : qsTr("▤ FULL STACK: OFF")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: xenoCanvas.fullStack ? "#FFFFFF" : "#D8B4FE"
                                        }
                                        MouseArea {
                                            id: xFsMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                            onClicked: xenoCanvas.fullStack = !xenoCanvas.fullStack
                                        }
                                        ToolTip.visible: xFsMa.containsMouse
                                        ToolTip.text: qsTr("Show wireframes for all synchronized depth layers and scroll mouse wheel to slice through them")
                                    }

                                    Rectangle { width: 1; height: 22; color: root.borderCol }

                                    // 15-NN Layout Fidelity Toggle Pill in Top HUD Strip
                                    XenoPill {
                                        text: root.activeMeanFidelity >= 0
                                              ? qsTr("FID %1%").arg(Math.round(root.activeMeanFidelity * 100.0))
                                              : qsTr("FIDELITY")
                                        active: xenoCanvas.showFidelityOverlay
                                        activeColor: root.fidelityBadgeColor(root.activeMeanFidelity)
                                        tip: qsTr("Toggle 15-NN 2.5D Layout Fidelity overlay (emerald = faithful local neighborhood, amber/red = 2.5D distortion)")
                                        onClicked: xenoCanvas.showFidelityOverlay = !xenoCanvas.showFidelityOverlay
                                    }

                                    // Consensus Alignment Status Badge (CKA & Mutual-25NN)
                                    Rectangle {
                                        height: 24; width: alignBadgeTxt.implicitWidth + 14
                                        radius: root.cornerRadius
                                        color: xenoCanvas.bundleLoaded ? "#14261C" : root.cellCol
                                        border.width: 1; border.color: xenoCanvas.bundleLoaded ? "#22C55E" : "#D49A4C"
                                        Text {
                                            id: alignBadgeTxt; anchors.centerIn: parent
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: xenoCanvas.bundleLoaded ? "#86EFAC" : "#F5D08E"
                                            text: {
                                                var nM = (root.activeBundle.member_names || []).length
                                                var cka = root.meanOffDiag(root.activeBundle.cka_matrix, nM)
                                                var mnn = root.meanOffDiag(root.activeBundle.mnn25_matrix, nM)
                                                return (xenoCanvas.bundleLoaded ? "LIVE XENOBRANE" : "PREVIEW CONSENSUS") +
                                                       " · CKA " + cka.toFixed(2) + " · MNN25 " + mnn.toFixed(2)
                                            }
                                        }
                                    }

                                    // Active Armed/Locked Shared Pins Badge
                                    XenoPill {
                                        visible: xenoCanvas.pins.length > 0
                                        text: qsTr("PINNED: %1 ×").arg(xenoCanvas.pins.length)
                                        active: true
                                        activeColor: "#FBBF24"
                                        tip: qsTr("Shared Xenobrane pins ready to port — click to clear all pins")
                                        onClicked: xenoCanvas.clearPins()
                                    }
                                }
                            }

                            // Live Flight HUD Title Pill
                            Rectangle {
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
                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                    text: xenoCanvas.hudTitle
                                }
                            }

                            // Bottom-Left Floating Cortical Stack Legend Card
                            Rectangle {
                                anchors.left: parent.left; anchors.bottom: parent.bottom; anchors.margins: 8
                                width: xLegendCol.implicitWidth + 16; height: xLegendCol.implicitHeight + 12
                                radius: root.cornerRadius
                                color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.88)
                                border.width: 1; border.color: root.borderCol

                                ColumnLayout {
                                    id: xLegendCol; anchors.centerIn: parent; spacing: 3
                                    RowLayout {
                                        visible: xenoCanvas.showFidelityOverlay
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
                                        visible: !xenoCanvas.showFidelityOverlay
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
                                        Text { text: qsTr("Solid 3D Brane · Consensus / Active Layer"); font.family: "monospace"; font.pixelSize: 8; color: theme.textPrimary }
                                    }
                                    RowLayout {
                                        spacing: 6
                                        Rectangle { width: 18; height: 2; color: "#38BDF8" }
                                        Text { text: qsTr("Upper Ghost Brane (L+1 / Outer Shell)"); font.family: "monospace"; font.pixelSize: 8; color: "#7DD3FC" }
                                    }
                                    RowLayout {
                                        spacing: 6
                                        Rectangle { width: 18; height: 2; color: "#FA7A6B" }
                                        Text { text: qsTr("Lower Ghost Brane (L−1 / Inner Shell)"); font.family: "monospace"; font.pixelSize: 8; color: "#FDA4AF" }
                                    }
                                    RowLayout {
                                        spacing: 6
                                        Row {
                                            spacing: 2
                                            Rectangle { width: 8; height: 2; color: "#FDE047" }
                                            Rectangle { width: 8; height: 2; color: "#F472B6" }
                                        }
                                        Text { text: qsTr("Canopy · Per-Model Ribbons · Depth Pillar"); font.family: "monospace"; font.pixelSize: 8; color: "#F5D08E" }
                                    }
                                    Text {
                                        text: xenoCanvas.fullStack
                                              ? qsTr("Scroll: Scrub Stack · Drag 3D Orb ↑/↓: Sculpt · Shift+Click: Drop Pin")
                                              : qsTr("Hover: Focus Spike · Shift+Click: Drop +β Pin · Right-Click: Drop −β Ablate")
                                        font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                    }
                                }
                            }

                            // Bottom-Right Floating Hover Concept Callout Pill
                            Rectangle {
                                visible: xenoCanvas.hoverText.length > 0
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
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#FCE8B8"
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
                                    height: 20
                                    width: Math.max(20, xtLbl.implicitWidth + 10)
                                    radius: 3
                                    color: isCur
                                           ? "#F59E0B"
                                           : (modelData.thinking
                                              ? Qt.rgba(0.91, 0.47, 0.66, 0.16)
                                              : Qt.rgba(0.22, 0.74, 0.97, 0.14))
                                    border.width: 1
                                    border.color: isCur ? "#FFFBEB" : (modelData.thinking ? "#C9628B" : root.borderCol)

                                    Text {
                                        id: xtLbl; anchors.centerIn: parent
                                        text: modelData.tok
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: isCur
                                        color: isCur ? "#070912" : (modelData.thinking ? "#F7CFE0" : theme.textPrimary)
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
                                    text: xenoCanvas.playingFlight ? qsTr("❚❚ PAUSE") : qsTr("▶ PLAY FLIGHT")
                                    active: xenoCanvas.playingFlight
                                    activeColor: "#F59E0B"
                                    pillEnabled: xenoCanvas.tokenCount > 1
                                    onClicked: xenoCanvas.togglePlayFlight()
                                }
                                XenoPill {
                                    text: xenoCanvas.playingOrbit ? qsTr("❚❚ ORBIT") : qsTr("◉ ORBIT STACK")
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
                                    text: xenoCanvas.stepLabel
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: "#FDE68A"
                                }

                                Rectangle { width: 1; height: 20; color: root.borderCol }

                                XenoPill {
                                    text: root.subView === 2 ? qsTr("← OPTICS") : qsTr("PORT PINS (%1) →").arg(xenoCanvas.pins.length)
                                    active: xenoCanvas.pins.length > 0
                                    activeColor: "#34D399"
                                    onClicked: root.subView = (root.subView === 2 ? 1 : 2)
                                }

                                XenoPill {
                                    text: qsTr("CLR")
                                    pillEnabled: xenoCanvas.tokenCount > 0
                                    onClicked: xenoCanvas.clearFlight()
                                }
                            }
                        }
                    }
                }

                // ── Right 334px Side Rail: LeChatonFat 3-Card Cortical Studio + Multi-Model Porting ──
                Rectangle {
                    Layout.preferredWidth: 334
                    Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: root.borderCol }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 7

                        // CARD 1 (Sub-View 1): CORTICAL STACK · OPTICS + COMPARE MODE
                        Rectangle {
                            visible: root.subView === 1
                            Layout.fillWidth: true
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
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("CORTICAL STACK · OPTICS"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#F2C57C" }
                                    Text { Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight; text: xenoCanvas.famTag; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                }

                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: "STACK GAP"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 56 }
                                    Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.08; to: 0.72; stepSize: 0.02; value: xenoCanvas.stackGap; onMoved: xenoCanvas.stackGap = value }
                                    Text { text: xenoCanvas.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: "CTX EMA"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.preferredWidth: 56 }
                                    Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.0; to: 0.85; stepSize: 0.05; value: xenoCanvas.emaBeta; onMoved: xenoCanvas.emaBeta = value }
                                    Text { text: xenoCanvas.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: "SPEED"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.preferredWidth: 56 }
                                    Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.2; to: 3.5; stepSize: 0.1; value: xenoCanvas.flightSpeed; onMoved: xenoCanvas.flightSpeed = value }
                                    Text { text: xenoCanvas.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: "SHARP"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.preferredWidth: 56 }
                                    Slider { Layout.fillWidth: true; implicitHeight: 19; from: 3.0; to: 24.0; stepSize: 0.5; value: xenoCanvas.fmriSharpness; onMoved: xenoCanvas.fmriSharpness = value }
                                    Text { text: xenoCanvas.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: "WIRE"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.preferredWidth: 56 }
                                    Slider { Layout.fillWidth: true; implicitHeight: 19; from: 0.3; to: 3.5; stepSize: 0.1; value: xenoCanvas.wireBoldness; onMoved: xenoCanvas.wireBoldness = value }
                                    Text { text: xenoCanvas.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight }
                                }

                                // LeChatonFat Toggle Pills Grid (SPIN defaults to OFF!)
                                Flow {
                                    Layout.fillWidth: true; spacing: 4
                                    XenoPill { text: "GHOSTS (L±1)"; active: xenoCanvas.showAdjGhosts; activeColor: "#38BDF8"; onClicked: xenoCanvas.showAdjGhosts = !xenoCanvas.showAdjGhosts }
                                    XenoPill { text: "CANOPY";       active: xenoCanvas.showWire;      activeColor: "#FDE047"; onClicked: xenoCanvas.showWire = !xenoCanvas.showWire }
                                    XenoPill { text: "RIBBON";       active: xenoCanvas.showRibbons;   activeColor: "#E4B267"; onClicked: xenoCanvas.showRibbons = !xenoCanvas.showRibbons }
                                    XenoPill { text: "PILLAR";       active: xenoCanvas.showPillar;    activeColor: "#F472B6"; onClicked: xenoCanvas.showPillar = !xenoCanvas.showPillar }
                                    XenoPill { text: "FIDELITY";     active: xenoCanvas.showFidelityOverlay; activeColor: root.fidelityBadgeColor(root.activeMeanFidelity); tip: qsTr("Tint terrain by per-point 15-NN layout fidelity (crimson = distorted, amber = mixed, emerald = faithful)"); onClicked: xenoCanvas.showFidelityOverlay = !xenoCanvas.showFidelityOverlay }
                                    XenoPill { text: "PEAKS";        active: xenoCanvas.showPeakLabels; activeColor: "#F59E0B"; onClicked: xenoCanvas.showPeakLabels = !xenoCanvas.showPeakLabels }
                                    XenoPill { text: "DOMAINS";      active: xenoCanvas.showDomainLabels; activeColor: "#34D399"; onClicked: xenoCanvas.showDomainLabels = !xenoCanvas.showDomainLabels }
                                    XenoPill { text: "SPIN";         active: xenoCanvas.autoSpin;      activeColor: "#4ADE80"; onClicked: xenoCanvas.autoSpin = !xenoCanvas.autoSpin }
                                    XenoPill { text: "LOOP";         active: xenoCanvas.loopPlayback;  activeColor: root.secondaryCol; onClicked: xenoCanvas.loopPlayback = !xenoCanvas.loopPlayback }
                                }

                                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                // Cross-Model Compare Mode Pills
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 4
                                    XenoPill { Layout.fillWidth: true; text: qsTr("OVERLAY");     active: xenoCanvas.compareMode === "overlay";         activeColor: root.accentCol;    onClicked: xenoCanvas.compareMode = "overlay" }
                                    XenoPill { Layout.fillWidth: true; text: qsTr("DIFF A−B");    active: xenoCanvas.compareMode === "diff";            activeColor: "#A855F7";         onClicked: xenoCanvas.compareMode = "diff" }
                                    XenoPill { Layout.fillWidth: true; text: qsTr("DELTA A−X");   active: xenoCanvas.compareMode === "consensus_delta"; activeColor: root.secondaryCol; onClicked: xenoCanvas.compareMode = "consensus_delta" }
                                }

                                RowLayout {
                                    visible: xenoCanvas.compareMode !== "overlay"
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

                                // Mind Reader Focus Selector (Consensus All vs Individual Model)
                                Flow {
                                    Layout.fillWidth: true; spacing: 4
                                    XenoPill {
                                        text: qsTr("CONSENSUS")
                                        active: xenoCanvas.focusModel === ""
                                        activeColor: "#F59E0B"
                                        onClicked: xenoCanvas.focusModel = ""
                                    }
                                    Repeater {
                                        model: xenoCanvas.traceSummaries
                                        delegate: XenoPill {
                                            required property var modelData
                                            readonly property real trOob: (modelData.out_of_brane !== undefined) ? Number(modelData.out_of_brane) : -1.0
                                            text: (modelData.display_name || modelData.model_id).split(" ")[0] +
                                                  (trOob >= 0 ? (" · OOB " + Math.round(trOob * 100) + "%") : "")
                                            active: xenoCanvas.focusModel === modelData.model_id
                                            activeColor: modelData.color || root.secondaryCol
                                            tip: (modelData.display_name || modelData.model_id) +
                                                 " · Peak: " + (modelData.top_concept || "—") +
                                                 (trOob >= 0 ? (" · Out-of-Brane: " + (trOob * 100.0).toFixed(1) + "%") : "")
                                            onClicked: xenoCanvas.focusModel = (xenoCanvas.focusModel === modelData.model_id ? "" : modelData.model_id)
                                        }
                                    }
                                }
                            }
                        }

                        // CARD 2 (Shared across Sub-Views 1 & 2): SEARCH · SCULPT + PORT PINS
                        Rectangle {
                            Layout.fillWidth: true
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
                                        text: qsTr("SEARCH · SCULPT (%1)").arg(root.formatCount(xenoCanvas.conceptCount))
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: "#7DD3FC"
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        visible: xenoCanvas.pins.length > 0
                                        text: qsTr("CLEAR PINS")
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#F87171"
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
                                        font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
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
                                        text: qsTr("EXTRACT")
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
                                            Text { Layout.fillWidth: true; text: (isPinned ? "★ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 9; font.bold: isPinned; color: isPinned ? "#FEF08A" : theme.textPrimary; elide: Text.ElideRight }
                                            Rectangle {
                                                width: 22; height: 15; radius: 3; color: Qt.rgba(0.96, 0.62, 0.04, 0.24); border.width: 1; border.color: "#F59E0B"
                                                Text { anchors.centerIn: parent; text: "+β"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#FDE68A" }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.addPinForConcept(modelData.id, 1.0) }
                                            }
                                            Rectangle {
                                                width: 22; height: 15; radius: 3; color: Qt.rgba(0.96, 0.25, 0.37, 0.24); border.width: 1; border.color: "#F43F5E"
                                                Text { anchors.centerIn: parent; text: "-β"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#FECDD3" }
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
                                    Layout.preferredHeight: Math.min(root.subView === 2 ? 176 : 92, xenoCanvas.pins.length * 44)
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
                                        width: ListView.view.width; height: 40; radius: 4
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
                                                Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: pinCol }
                                                Text { Layout.fillWidth: true; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary; elide: Text.ElideRight }
                                                Text { text: (liveBeta >= 0 ? "+" : "") + liveBeta.toFixed(1); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: pinCol }
                                                Rectangle {
                                                    height: 15; width: xLocTxt.implicitWidth + 6; radius: 3; color: root.cellCol; border.width: 1; border.color: "#38BDF8"
                                                    Text { id: xLocTxt; anchors.centerIn: parent; text: qsTr("LOCATE"); font.family: "monospace"; font.pixelSize: 7; font.bold: true; color: "#7DD3FC" }
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.locatePin(modelData.id) }
                                                }
                                                Rectangle {
                                                    height: 15; width: xLkTxt.implicitWidth + 6; radius: 3
                                                    color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.25) : root.panelCol
                                                    border.width: 1; border.color: isLocked ? pinCol : root.borderCol
                                                    Text { id: xLkTxt; anchors.centerIn: parent; text: isLocked ? qsTr("LOCK") : qsTr("ARM"); font.family: "monospace"; font.pixelSize: 7; font.bold: isLocked; color: isLocked ? pinCol : theme.textMuted }
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.togglePinLock(modelData.id) }
                                                }
                                                Text {
                                                    text: "×"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: xenoCanvas.removePin(modelData.id) }
                                                }
                                            }
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 4
                                                Text { text: "⊘"; font.family: "monospace"; font.pixelSize: 8; color: "#818CF8" }
                                                Slider {
                                                    id: xPinSlider
                                                    Layout.fillWidth: true; implicitHeight: 16
                                                    from: -2.0; to: 2.0; stepSize: 0.1; value: liveBeta
                                                    onMoved: { liveBeta = value; xenoCanvas.setPinBeta(modelData.id, value) }
                                                }
                                                Text { text: "▲"; font.family: "monospace"; font.pixelSize: 8; color: "#34D399" }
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
                                        Text { text: qsTr("PORT TARGETS"); font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: root.accentCol }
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
                                            text: engine.xenoPortBusy ? qsTr("PORTING PINS…") : qsTr("PORT %1 PIN(S) → MODEL TAB(S)").arg(xenoCanvas.pins.length)
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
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
                                                    text: qsTr("OPEN %1 AUTOBRANE →").arg(pal.displayName || modelData)
                                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textPrimary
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
                                    font.family: "monospace"; font.pixelSize: 8; color: "#6EE7B7"
                                    elide: Text.ElideRight
                                }
                            }
                        }

                        // CARD 3: LIVE NEURALESE MIND READER (Top-10 Shared Xenobrane Concepts!)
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
                                    Text { text: qsTr("LIVE NEURALESE MIND READER"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#F472B6" }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        text: qsTr("TOP 10 · %1").arg(root.layerLabelAt(Math.round(xenoCanvas.depthT)))
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#FDE047"
                                    }
                                }

                                ListView {
                                    Layout.fillWidth: true
                                    Layout.fillHeight: true
                                    clip: true; spacing: 5
                                    model: xenoCanvas.topConcepts

                                    delegate: Item {
                                        required property var modelData
                                        width: ListView.view.width; height: 27
                                        readonly property color barCol: modelData.color || "#F59E0B"
                                        readonly property bool isPinned: xenoCanvas.pinnedConceptId === modelData.id

                                        ColumnLayout {
                                            anchors.fill: parent; spacing: 2
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 5
                                                Text { text: (modelData.rank < 10 ? "0" : "") + modelData.rank; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: barCol }
                                                Text { Layout.fillWidth: true; text: (isPinned ? "★ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 10; font.bold: modelData.rank <= 3 || isPinned; color: isPinned ? "#FEF08A" : theme.textPrimary; elide: Text.ElideRight }
                                                Text { text: Number(modelData.cos).toFixed(3); font.family: "monospace"; font.pixelSize: 9; color: barCol }
                                                Rectangle {
                                                    width: 16; height: 14; radius: 3
                                                    color: xMrAddMa.containsMouse ? "#1E4B3C" : "#162620"
                                                    border.width: 1; border.color: xMrAddMa.containsMouse ? "#34D399" : "#2E5447"
                                                    Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#6EE7B7" }
                                                    MouseArea {
                                                        id: xMrAddMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                                        onClicked: xenoCanvas.addPinForConcept(modelData.id, 1.0)
                                                    }
                                                }
                                            }
                                            Rectangle {
                                                Layout.fillWidth: true; height: 5; radius: 2; color: root.groundCol
                                                Rectangle {
                                                    height: parent.height; radius: 2
                                                    width: Math.max(4, parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.pct))))
                                                    color: barCol
                                                    Behavior on width { NumberAnimation { duration: 90 } }
                                                }
                                            }
                                        }
                                        MouseArea {
                                            anchors.fill: parent; anchors.rightMargin: 20; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                            onEntered: xenoCanvas.hoveredConceptId = modelData.id
                                            onExited: if (xenoCanvas.hoveredConceptId === modelData.id) xenoCanvas.hoveredConceptId = -1
                                            onClicked: xenoCanvas.pinnedConceptId = (xenoCanvas.pinnedConceptId === modelData.id ? -1 : modelData.id)
                                        }
                                    }
                                }

                                Text {
                                    Layout.fillWidth: true
                                    text: xenoCanvas.statusText
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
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

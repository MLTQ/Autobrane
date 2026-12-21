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

    signal navigateToModelAutobrane(string modelId)

    property int subView: 0  // 0 = BUILD & ATLAS, 1 = MULTI-MODEL FLIGHT, 2 = SCULPT & PORT PINS
    property var selectedBuildModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedFlightModels: ["qwen4", "nemochonk", "deepseek", "muse"]
    property var selectedPortTargets: ["qwen4", "deepseek"]
    property string matrixMetric: "mnn25"  // "mnn25" | "cka"
    property int selectedBundleIdx: 0
    property var lastPortResult: ({})

    readonly property var modelTabs: theme.tabs.slice(1)
    readonly property var activeBundle: {
        if (engine.xenoBundles.length > 0 && selectedBundleIdx < engine.xenoBundles.length)
            return engine.xenoBundles[selectedBundleIdx]
        // Preview matrix when server has no saved bundles yet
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

    Connections {
        target: engine
        function onXenoFlightReady(result) {
            flightCanvas.ingestFlightResult(result)
            sculptCanvas.ingestFlightResult(result)
        }
        function onXenoPinsPorted(result) {
            root.lastPortResult = result
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "xeno_probe")
                probePathInput.text = path
            else if (tag === "xeno_bundle") {
                flightCanvas.loadBundleFile(path)
                sculptCanvas.loadBundleFile(path)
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
                anchors.leftMargin: 14
                anchors.rightMargin: 14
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
                        font.family: "monospace"
                        font.pixelSize: 12
                        font.bold: true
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
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: active
                                   ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22)
                                   : "transparent"
                            border.width: active ? 1 : 0
                            border.color: root.accentCol

                            Text {
                                id: svTxt
                                anchors.centerIn: parent
                                text: modelData
                                font.family: "monospace"
                                font.pixelSize: 10
                                font.bold: active
                                color: active ? theme.textPrimary : theme.textMuted
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: root.subView = index
                            }
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                Text {
                    text: qsTr("Bundle: %1").arg(root.activeBundle.name || "—")
                    font.family: "monospace"
                    font.pixelSize: 10
                    color: root.secondaryCol
                }

                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: loadBdlTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                    color: root.cellCol
                    border.width: 1; border.color: root.borderCol
                    Text {
                        id: loadBdlTxt
                        anchors.centerIn: parent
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

        // ── SUB-VIEW CONTENT ─────────────────────────────────────────────────────────────────
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.subView

            // ══════════════════════════════════════════════════════════════════════════════════
            // SUB-VIEW 0: BUILD & ATLAS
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

                                // Pick 2..7 models using logo chips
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
                                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                            color: chosen ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.22) : root.cellCol
                                            border.width: chosen ? 1.5 : 1
                                            border.color: chosen ? mCol : root.borderCol

                                            Row {
                                                id: chipRow
                                                anchors.centerIn: parent
                                                spacing: 6
                                                Image {
                                                    width: 18; height: 18
                                                    source: modelData.logo
                                                    sourceSize: Qt.size(36, 36)
                                                    anchors.verticalCenter: parent.verticalCenter
                                                }
                                                Text {
                                                    text: modelData.displayName
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    color: chosen ? theme.textPrimary : theme.textMuted
                                                    anchors.verticalCenter: parent.verticalCenter
                                                }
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
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            TextInput {
                                                id: probePathInput
                                                anchors.fill: parent; anchors.margins: 6
                                                text: ""
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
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
                                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            Text { anchors.centerIn: parent; text: qsTr("BROWSE"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: filePicker.openFile(qsTr("Select Probe Bank JSON"), "xeno_probe")
                                            }
                                        }
                                    }
                                }

                                RowLayout {
                                    Layout.fillWidth: true; spacing: 10
                                    CheckBox {
                                        id: reuseNpzChk; checked: true
                                        text: qsTr("Reuse .npz cache")
                                        font.family: "monospace"; font.pixelSize: 10
                                    }
                                    CheckBox {
                                        id: exportV1Chk; checked: true
                                        text: qsTr("Also export v1 Autobrane packs")
                                        font.family: "monospace"; font.pixelSize: 10
                                    }
                                    Item { Layout.fillWidth: true }
                                    Rectangle {
                                        Layout.preferredHeight: 34
                                        Layout.preferredWidth: buildBtnTxt.implicitWidth + 28
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: root.selectedBuildModels.length >= 2 ? root.accentCol : root.cellCol
                                        border.width: 1; border.color: root.accentCol
                                        Text {
                                            id: buildBtnTxt
                                            anchors.centerIn: parent
                                            text: qsTr("BUILD XENOBRANE")
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                            color: root.selectedBuildModels.length >= 2 ? root.accentFgCol : theme.textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            enabled: root.selectedBuildModels.length >= 2
                                            onClicked: engine.startXenobraneBuild(
                                                bundleNameInput.text, probePathInput.text,
                                                root.selectedBuildModels, 64, 0, 10,
                                                reuseNpzChk.checked, exportV1Chk.checked)
                                        }
                                    }
                                }

                                // Live Build Jobs Progress
                                Repeater {
                                    model: engine.xenoBuildJobs
                                    delegate: Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 54
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: root.cellCol
                                        border.width: 1; border.color: root.borderCol

                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 8; spacing: 4
                                            RowLayout {
                                                Layout.fillWidth: true
                                                Text {
                                                    text: (modelData.bundle_id || "") + " · " + (modelData.stage || "")
                                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                    elide: Text.ElideRight; Layout.fillWidth: true
                                                }
                                                Text {
                                                    text: Math.round((modelData.progress || 0) * 100) + "%"
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                    color: root.accentCol
                                                }
                                            }
                                            ProgressBar {
                                                Layout.fillWidth: true
                                                value: modelData.progress || 0
                                            }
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
                                        text: qsTr("GRAND ALIGNMENT MATRIX (%1)")
                                              .arg(root.matrixMetric === "mnn25" ? "Mutual-25NN" : "Linear CKA")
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
                                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                            color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22) : root.cellCol
                                            border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                                            Text {
                                                id: mtTxt; anchors.centerIn: parent
                                                text: modelData.label; font.family: "monospace"; font.pixelSize: 9
                                                color: on ? theme.textPrimary : theme.textMuted
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: root.matrixMetric = modelData.id
                                            }
                                        }
                                    }
                                }

                                // Bundle selector strip
                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Repeater {
                                        model: engine.xenoBundles
                                        delegate: Rectangle {
                                            readonly property bool sel: root.selectedBundleIdx === index
                                            height: 26; width: bdlLbl.implicitWidth + 16
                                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                            color: sel ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.cellCol
                                            border.width: 1; border.color: sel ? root.accentCol : root.borderCol
                                            Text {
                                                id: bdlLbl; anchors.centerIn: parent
                                                text: (modelData.name || modelData.bundle_id) + " (" + (modelData.concept_count || 0) + "C)"
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: sel ? theme.textPrimary : theme.textMuted
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: {
                                                    root.selectedBundleIdx = index
                                                    if (modelData.path) {
                                                        flightCanvas.loadBundleFile(modelData.path)
                                                        sculptCanvas.loadBundleFile(modelData.path)
                                                    }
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

                                // Interactive N x N Matrix Grid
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
                                        columnSpacing: 4
                                        rowSpacing: 4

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
                                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                                color: isHdr
                                                       ? "transparent"
                                                       : (r === c - 1
                                                          ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                                          : Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, Math.max(0.08, Math.min(0.85, score * 0.78))))
                                                border.width: isHdr ? 0 : 1
                                                border.color: isHdr ? "transparent" : root.borderCol

                                                Text {
                                                    anchors.centerIn: parent
                                                    text: isHdr
                                                          ? (root.activeBundle.member_names[r] || "").split(" ")[0]
                                                          : (score * 100.0).toFixed(1) + "%"
                                                    font.family: "monospace"
                                                    font.pixelSize: isHdr ? 9 : 11
                                                    font.bold: isHdr || r === c - 1
                                                    color: isHdr
                                                           ? (root.activeBundle.member_themes[r] || theme.textPrimary)
                                                           : (score > 0.72 && r !== c - 1 ? "#070912" : theme.textPrimary)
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
            // SUB-VIEW 1: MULTI-MODEL FLIGHT
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0

                // Left 3D Xenobrane Multi-Model Globe / Flat Brane Canvas
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                    // Prompt + Model toggle bar
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 50
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent; anchors.margins: 8; spacing: 8
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: flightPromptInput
                                    anchors.fill: parent; anchors.margins: 7
                                    text: "How does geometric symmetry constrain physical conservation laws?"
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                            }

                            Rectangle {
                                Layout.preferredHeight: 34; Layout.preferredWidth: runFlTxt.implicitWidth + 24
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: engine.xenoFlightBusy ? root.cellCol : root.accentCol
                                Text {
                                    id: runFlTxt; anchors.centerIn: parent
                                    text: engine.xenoFlightBusy ? qsTr("FLYING…") : qsTr("RUN FLIGHT")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: engine.xenoFlightBusy ? theme.textMuted : root.accentFgCol
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    enabled: !engine.xenoFlightBusy
                                    onClicked: {
                                        if (engine.connected && engine.xenoBundles.length > 0) {
                                            engine.runXenobraneQueryFlight(
                                                root.activeBundle.bundle_id, flightPromptInput.text,
                                                root.selectedFlightModels, true)
                                        } else {
                                            flightCanvas.loadPreviewFlight(flightPromptInput.text, root.selectedFlightModels)
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Main 3D Xenobrane Studio Canvas
                    XenobraneStudioItem {
                        id: flightCanvas
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                    }

                    // Synchronized Depth (0%..100%) + Token Scrubber Bar
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 62
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; height: 1; color: root.borderCol }

                        GridLayout {
                            anchors.fill: parent; anchors.margins: 8
                            columns: 4
                            columnSpacing: 12; rowSpacing: 2

                            Text {
                                text: qsTr("SYNC DEPTH %1%").arg(Math.round(flightCanvas.depthFrac * 100))
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                            }
                            Slider {
                                Layout.fillWidth: true
                                from: 0.0; to: 1.0; value: flightCanvas.depthFrac
                                onMoved: flightCanvas.depthFrac = value
                            }
                            Text {
                                text: qsTr("SYNC TOKEN %1%").arg(Math.round(flightCanvas.tokenFrac * 100))
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                            }
                            Slider {
                                Layout.fillWidth: true
                                from: 0.0; to: 1.0; value: flightCanvas.tokenFrac
                                onMoved: flightCanvas.tokenFrac = value
                            }
                        }
                    }
                }

                // Right Multi-Model Control Sidebar
                Rectangle {
                    Layout.preferredWidth: 300
                    Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: parent.width - 20; x: 10; y: 10; spacing: 10

                            Text { text: qsTr("COMPARE MODE"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                Repeater {
                                    model: [
                                        { id: "overlay",         label: qsTr("OVERLAY ALL MODELS") },
                                        { id: "diff",            label: qsTr("DUAL-BRANE DIFF (A − B)") },
                                        { id: "consensus_delta", label: qsTr("CONSENSUS DELTA (A − XENO)") }
                                    ]
                                    delegate: Rectangle {
                                        readonly property bool on: flightCanvas.compareMode === modelData.id
                                        Layout.fillWidth: true; Layout.preferredHeight: 28
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.cellCol
                                        border.width: 1; border.color: on ? root.accentCol : root.borderCol
                                        Text {
                                            anchors.centerIn: parent; text: modelData.label
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: on
                                            color: on ? theme.textPrimary : theme.textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: flightCanvas.compareMode = modelData.id
                                        }
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text {
                                        anchors.centerIn: parent
                                        text: flightCanvas.wrapGlobe ? qsTr("3D GLOBE → FLAT") : qsTr("FLAT → 3D GLOBE")
                                        font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                    }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flightCanvas.toggleWrapGlobe() }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 74; Layout.preferredHeight: 28
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: flightCanvas.autoSpin ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22) : root.cellCol
                                    border.width: 1; border.color: flightCanvas.autoSpin ? root.secondaryCol : root.borderCol
                                    Text { anchors.centerIn: parent; text: qsTr("SPIN"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flightCanvas.autoSpin = !flightCanvas.autoSpin }
                                }
                            }

                            // Model A / B selectors for Diff & Consensus Delta
                            RowLayout {
                                visible: flightCanvas.compareMode !== "overlay"
                                Layout.fillWidth: true; spacing: 6
                                ComboBox {
                                    Layout.fillWidth: true
                                    model: root.selectedFlightModels
                                    onActivated: flightCanvas.modelA = currentText
                                }
                                Text { visible: flightCanvas.compareMode === "diff"; text: "−"; color: root.accentCol; font.bold: true }
                                ComboBox {
                                    visible: flightCanvas.compareMode === "diff"
                                    Layout.fillWidth: true
                                    model: root.selectedFlightModels
                                    currentIndex: Math.min(1, root.selectedFlightModels.length - 1)
                                    onActivated: flightCanvas.modelB = currentText
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            Text { text: qsTr("ACTIVE MODELS (2–7)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }

                            Repeater {
                                model: root.modelTabs
                                delegate: Rectangle {
                                    readonly property bool sel: root.selectedFlightModels.indexOf(modelData.id) >= 0
                                    readonly property color mCol: modelData.accent
                                    Layout.fillWidth: true; Layout.preferredHeight: 34
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: sel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.16) : root.cellCol
                                    border.width: sel ? 1.2 : 1; border.color: sel ? mCol : root.borderCol

                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                        Rectangle { width: 8; height: 8; radius: 4; color: sel ? mCol : root.borderCol }
                                        Image { width: 18; height: 18; source: modelData.logo; sourceSize: Qt.size(36, 36) }
                                        Text {
                                            Layout.fillWidth: true
                                            text: modelData.displayName
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: sel ? theme.textPrimary : theme.textMuted
                                            elide: Text.ElideRight
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.selectedFlightModels = root.toggleInList(root.selectedFlightModels, modelData.id)
                                            flightCanvas.toggleModelVisibility(modelData.id)
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                            Text { text: qsTr("LIVE PEAK RESONANCE"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                            Repeater {
                                model: flightCanvas.traceSummaries
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 40
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text { text: modelData.display_name || ""; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: modelData.color || theme.textPrimary }
                                            Item { Layout.fillWidth: true }
                                            Text { text: modelData.depth_label || ""; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        }
                                        Text {
                                            text: qsTr("Peak: %1 (%2)").arg(modelData.top_concept || "—").arg((modelData.peak || 0).toFixed(2))
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // SUB-VIEW 2: SCULPT & PORT PINS
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0

                XenobraneStudioItem {
                    id: sculptCanvas
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    autoSpin: false
                }

                Rectangle {
                    Layout.preferredWidth: 360
                    Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: parent.width - 22; x: 11; y: 11; spacing: 10

                            Text {
                                text: qsTr("SCULPT SHARED XENOBRANE CONCEPTS")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                            }

                            // Concept search box
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 30
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: xenoSearchInput
                                    anchors.fill: parent; anchors.margins: 6
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    onTextChanged: sculptCanvas.searchQuery = text
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 6
                                    visible: xenoSearchInput.text.length === 0
                                    text: qsTr("Search concepts to raise (+β) or ablate (-β)…")
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }

                            // Search hits (quick +β / -β buttons)
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                Repeater {
                                    model: sculptCanvas.searchResults.slice(0, 6)
                                    delegate: Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 28
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6; spacing: 6
                                            Text {
                                                Layout.fillWidth: true
                                                text: modelData.name || ""
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                elide: Text.ElideRight
                                            }
                                            Rectangle {
                                                Layout.preferredWidth: 34; Layout.preferredHeight: 20
                                                radius: 3; color: Qt.rgba(0.96, 0.62, 0.04, 0.25); border.width: 1; border.color: "#F59E0B"
                                                Text { anchors.centerIn: parent; text: "+β"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#FDE68A" }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: sculptCanvas.addPinForConcept(modelData.id, 1.0) }
                                            }
                                            Rectangle {
                                                Layout.preferredWidth: 34; Layout.preferredHeight: 20
                                                radius: 3; color: Qt.rgba(0.96, 0.25, 0.37, 0.25); border.width: 1; border.color: "#F43F5E"
                                                Text { anchors.centerIn: parent; text: "-β"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#FECDD3" }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: sculptCanvas.addPinForConcept(modelData.id, -1.0) }
                                            }
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("ARMED XENOBRANE PINS (%n pins)", "", sculptCanvas.pins.length)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    visible: sculptCanvas.pins.length > 0
                                    text: qsTr("CLEAR")
                                    font.family: "monospace"; font.pixelSize: 9; color: "#F87171"
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: sculptCanvas.clearPins() }
                                }
                            }

                            Repeater {
                                model: sculptCanvas.pins
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 54
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol
                                    border.width: 1; border.color: modelData.ablate ? "#F43F5E" : "#F59E0B"

                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text {
                                                text: modelData.label + (modelData.ablate ? " [ABLATE]" : " [EXCITE]")
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: modelData.ablate ? "#FDA4AF" : "#FDE68A"
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                text: (modelData.delta_beta >= 0 ? "+" : "") + modelData.delta_beta.toFixed(2)
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                            }
                                            Text {
                                                text: "×"
                                                font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: sculptCanvas.removePin(modelData.id) }
                                            }
                                        }
                                        Slider {
                                            Layout.fillWidth: true; from: -2.0; to: 2.0; value: modelData.delta_beta
                                            onMoved: sculptCanvas.setPinBeta(modelData.id, value)
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            Text {
                                text: qsTr("TARGET MODEL TAB(S)")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                            }

                            Flow {
                                Layout.fillWidth: true; spacing: 6
                                Repeater {
                                    model: root.modelTabs
                                    delegate: Rectangle {
                                        readonly property bool sel: root.selectedPortTargets.indexOf(modelData.id) >= 0
                                        readonly property color mCol: modelData.accent
                                        height: 30; width: 42
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: sel ? Qt.rgba(mCol.r, mCol.g, mCol.b, 0.25) : root.cellCol
                                        border.width: sel ? 1.5 : 1; border.color: sel ? mCol : root.borderCol
                                        Image { anchors.centerIn: parent; width: 20; height: 20; source: modelData.logo; sourceSize: Qt.size(40, 40) }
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

                            // PORT PINS -> MODEL TAB(S)
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 36
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: (sculptCanvas.pins.length > 0 && root.selectedPortTargets.length > 0) ? root.accentCol : root.cellCol
                                border.width: 1; border.color: root.accentCol
                                Text {
                                    anchors.centerIn: parent
                                    text: engine.xenoPortBusy ? qsTr("PORTING PINS…") : qsTr("PORT PINS → MODEL TAB(S)")
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: (sculptCanvas.pins.length > 0 && root.selectedPortTargets.length > 0) ? root.accentFgCol : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    enabled: sculptCanvas.pins.length > 0 && root.selectedPortTargets.length > 0 && !engine.xenoPortBusy
                                    onClicked: {
                                        engine.portXenobranePins(
                                            root.activeBundle.bundle_id,
                                            sculptCanvas.exportPinsPayload(),
                                            root.selectedPortTargets, -1, -1, false, true)
                                    }
                                }
                            }

                            // Jump buttons to inspect ported pins directly inside target model's Autobrane tab!
                            Flow {
                                Layout.fillWidth: true; spacing: 6
                                Repeater {
                                    model: root.selectedPortTargets
                                    delegate: Rectangle {
                                        readonly property var pal: theme.paletteForId(modelData)
                                        height: 26; width: jmpTxt.implicitWidth + 16
                                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                        color: root.cellCol; border.width: 1; border.color: pal.accent || root.secondaryCol
                                        Text {
                                            id: jmpTxt; anchors.centerIn: parent
                                            text: qsTr("OPEN %1 AUTOBRANE →").arg(pal.displayName || modelData)
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: root.navigateToModelAutobrane(modelData)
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
}

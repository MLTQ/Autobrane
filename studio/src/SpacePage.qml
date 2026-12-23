import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Embedded Vocabulary Space Map Viewer (Full LeChatonFat Parity + Native C++/CUDA Space Builder):
// Depth-fogged 3D/2D point cloud + search + Geodesic 30-NN Stars + interactive script legend +
// live token & D0..D3 branch trajectory + 4D playback + one-click native SSPC v1 BUILD/REBUILD.
Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    property bool legendOpen: true
    property string manualSpacePath: ""
    property bool xiAtomsAutoFetched: false

    readonly property var modelInfoObj: (engine.backends && engine.backends[root.modelId])
                                        ? engine.backends[root.modelId] : ({})
    readonly property string resolvedSpacePath: {
        if (manualSpacePath.length > 0) return manualSpacePath
        return modelInfoObj && modelInfoObj.space_pack_path ? String(modelInfoObj.space_pack_path) : ""
    }
    readonly property var spaceJob: {
        var _dep = engine.spaceJobs
        return engine.activeSpaceJob(root.modelId)
    }
    readonly property bool spaceBuildBusy: spaceJob && spaceJob.state === "running"
    readonly property double spaceBuildProgress: spaceJob ? Number(spaceJob.progress || 0) : 0.0
    readonly property string spaceBuildStage: spaceJob ? String(spaceJob.stage || "") : ""
    readonly property bool filesPresent: Boolean(modelInfoObj && modelInfoObj.files_present)

    readonly property bool hasFieldFocus: spaceSearchInput.activeFocus
    readonly property bool loaded: spaceView.loaded
    readonly property int tokenCount: spaceView.tokenCount
    readonly property int traceLength: spaceView.traceLength
    readonly property int xiAtomCount: spaceView.xiAtomCount

    function maybeAutoFetchSpaceAtoms() {
        if (visible && engine.connected && spaceView.xiAtomCount === 0 && !xiAtomsAutoFetched) {
            xiAtomsAutoFetched = true
            engine.fetchSpaceAtoms(root.modelId, 128)
        }
    }

    onModelIdChanged: xiAtomsAutoFetched = false
    onVisibleChanged: maybeAutoFetchSpaceAtoms()
    Component.onCompleted: maybeAutoFetchSpaceAtoms()

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "space_pack_" + root.modelId) {
                root.manualSpacePath = path
            }
        }
    }

    Connections {
        target: engine
        function onSpacePackReady(mid, path) {
            if (mid === root.modelId) {
                if (path && path.length > 0 && root.manualSpacePath.length === 0) {
                    root.manualSpacePath = path
                }
                spaceView.reload()
            }
        }
        function onLiveSnapshotChanged() {
            if (engine.liveModelKey === root.modelId && engine.liveTokenPpls && engine.liveTokenPpls.length > 0) {
                spaceView.syncExternalLiveTokens(engine.liveRunId, engine.liveTokenPpls)
            }
        }
        function onSpaceAtomsReady(mid, atoms) {
            if (mid === root.modelId) {
                spaceView.setSpaceAtoms(atoms)
            }
        }
    }

    component SpacePill: StudioButton {
        property bool pillEnabled: true
        property color activeCol: root.accentCol
        enabled: pillEnabled
        accent: activeCol
        compact: true
    }

    // ── Full-Bleed 60 FPS 3D/2D Vocabulary Galaxy Viewport ───────────────────────────────────────
    SpaceViewerItem {
        id: spaceView
        objectName: "spaceViewer_" + root.modelId
        anchors.fill: parent
        source: engine.activeModel === root.modelId ? root.tapSource : null
        spacePath: root.resolvedSpacePath
        accentColor: root.accentCol
        bgColor: theme.well
    }

    // ── Top Floating Control HUD Bar ─────────────────────────────────────────────────────────────
    Rectangle {
        id: topBar
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 8
        height: topFlow.implicitHeight + 10
        radius: 0
        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
        border.width: 1
        border.color: root.borderCol

        Flow {
            id: topFlow
            anchors.fill: parent
            anchors.margins: 5
            spacing: 5

            Rectangle {
                width: 162
                height: 22
                radius: 0
                color: root.cellCol
                border.width: 1
                border.color: spaceSearchInput.activeFocus ? root.accentCol : root.borderCol
                TextInput {
                    id: spaceSearchInput
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    anchors.rightMargin: 6
                    verticalAlignment: Text.AlignVCenter
                    font.family: "monospace"
                    font.pixelSize: 12
                    color: theme.textPrimary
                    selectionColor: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.4)
                    selectByMouse: true
                    onAccepted: spaceView.search(text)
                }
                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    verticalAlignment: Text.AlignVCenter
                    visible: spaceSearchInput.text.length === 0
                    text: spaceView.loaded
                          ? ("Search " + Math.round(spaceView.tokenCount / 1000) + "K tokens...")
                          : "Search tokens..."
                    font.family: "monospace"
                    font.pixelSize: 11
                    color: theme.textMuted
                    elide: Text.ElideRight
                }
            }

            SpacePill {
                text: qsTr("Clear")
                visible: spaceSearchInput.text.length > 0 || spaceView.selectionText.length > 0
                onClicked: {
                    spaceSearchInput.text = ""
                    spaceView.clearSelection()
                }
            }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: "A3 3D";     active: spaceView.viewMode === "A3";  onClicked: spaceView.viewMode = "A3" }
            SpacePill { text: "A3L local"; active: spaceView.viewMode === "A3L"; onClicked: spaceView.viewMode = "A3L" }
            SpacePill { text: "A2 2D";     active: spaceView.viewMode === "A2";  onClicked: spaceView.viewMode = "A2" }
            SpacePill {
                objectName: "spaceViewXi"
                text: "ξ ELEV"
                active: spaceView.viewMode === "xi"
                activeCol: "#C084FC"
                onClicked: {
                    spaceView.viewMode = "xi"
                    engine.fetchSpaceAtoms(root.modelId, 128)
                }
            }
            Rectangle {
                objectName: "spaceXiBadge"
                visible: spaceView.xiAtomCount > 0
                height: 22
                width: xiBadgeTxt.implicitWidth + 12
                radius: 0
                color: spaceView.viewMode === "xi"
                       ? Qt.rgba(0.75, 0.52, 0.99, 0.24)
                       : root.cellCol
                border.width: 1
                border.color: spaceView.viewMode === "xi" ? "#C084FC" : root.borderCol
                Text {
                    id: xiBadgeTxt
                    anchors.centerIn: parent
                    text: "ξ " + spaceView.xiAtomCount
                    font.family: "monospace"
                    font.pixelSize: 10
                    font.bold: true
                    color: root.accentCol
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        if (spaceView.viewMode !== "xi") {
                            spaceView.viewMode = "xi"
                        }
                        engine.fetchSpaceAtoms(root.modelId, 128)
                    }
                }
            }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: qsTr("Category");  active: spaceView.colorMode === "cat";  onClicked: spaceView.colorMode = "cat" }
            SpacePill { text: "Norm"; active: spaceView.colorMode === "norm"; onClicked: spaceView.colorMode = "norm" }
            SpacePill { text: "FID";  active: spaceView.colorMode === "fid";  onClicked: spaceView.colorMode = "fid" }
            SpacePill { text: "ISO";  active: spaceView.colorMode === "iso";  onClicked: spaceView.colorMode = "iso" }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: qsTr("Regions");   active: spaceView.showRegions;  onClicked: spaceView.showRegions = !spaceView.showRegions }
            SpacePill { text: qsTr("Trace");     active: spaceView.traceEnabled; onClicked: spaceView.traceEnabled = !spaceView.traceEnabled }
            SpacePill { text: qsTr("Orbit");     active: spaceView.autoOrbit;    onClicked: spaceView.autoOrbit = !spaceView.autoOrbit }
            SpacePill { text: qsTr("Frame");     visible: spaceView.traceLength > 0; onClicked: spaceView.frameTrace() }
            SpacePill { text: qsTr("Clear trace"); visible: spaceView.traceLength > 0; onClicked: spaceView.clearTrace() }
            SpacePill { text: qsTr("Reset");     onClicked: spaceView.resetCamera() }
            SpacePill { text: qsTr("Legend");    active: root.legendOpen; onClicked: root.legendOpen = !root.legendOpen }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill {
                text: root.spaceBuildBusy
                      ? qsTr("Building %1%").arg(Math.round(root.spaceBuildProgress * 100))
                      : (spaceView.loaded ? qsTr("Rebuild") : qsTr("Build space"))
                active: root.spaceBuildBusy || !spaceView.loaded
                activeCol: root.spaceBuildBusy ? "#f59e0b" : root.accentCol
                pillEnabled: engine.connected && !root.spaceBuildBusy && root.filesPresent
                onClicked: engine.startSpaceBuild(root.modelId)
            }
            SpacePill {
                text: qsTr("Open")
                onClicked: filePicker.openFile(qsTr("Open Vocabulary Space Pack (.bin)"), "space_pack_" + root.modelId)
            }
        }
    }

    // ── Floating Native Space Build Progress Callout (when empty or building) ────────────────────
    Rectangle {
        visible: ((!spaceView.loaded && !(spaceView.viewMode === "xi" && spaceView.xiAtomCount > 0)) && !root.spaceBuildBusy) || root.spaceBuildBusy
        anchors.centerIn: parent
        width: Math.min(parent.width - 80, 480)
        height: emptyCol.implicitHeight + 28
        radius: 0
        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
        border.width: 1
        border.color: root.spaceBuildBusy ? root.accentCol : root.borderCol

        ColumnLayout {
            id: emptyCol
            anchors.fill: parent
            anchors.margins: 14
            spacing: 8

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Rectangle {
                    Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 0
                    color: root.spaceBuildBusy ? "#f59e0b" : root.accentCol
                }
                Text {
                    text: root.spaceBuildBusy
                          ? qsTr("BUILDING %1 VOCABULARY SPACE (NATIVE C++/CUDA)").arg(root.displayName.toUpperCase())
                          : qsTr("%1 VOCABULARY SPACE PACK").arg(root.displayName.toUpperCase())
                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary
                    Layout.fillWidth: true; elide: Text.ElideRight
                }
            }

            Text {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                text: root.spaceBuildBusy
                      ? (root.spaceBuildStage.length > 0 ? root.spaceBuildStage : qsTr("Computing PCA64 + Top-30 cosine kNN + UMAP 3D/2D manifold…"))
                      : (root.filesPresent
                         ? qsTr("No SSPC v1 space pack found on disk yet. Click BUILD SPACE to extract the readout embedding matrix natively in C++/CUDA and compute the 3D/2D galaxy + 30-NN star index.")
                         : qsTr("Checkpoint files not found locally. Download or configure the model directory on Telemetry & Loader, or OPEN an existing .bin space pack."))
            }

            Rectangle {
                visible: root.spaceBuildBusy
                Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 0
                color: root.cellCol; border.width: 1; border.color: root.borderCol
                Rectangle {
                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; radius: 0
                    width: Math.max(8, parent.width * Math.max(0.02, Math.min(1.0, root.spaceBuildProgress)))
                    color: root.accentCol
                    Behavior on width { NumberAnimation { duration: 180 } }
                }
            }

            RowLayout {
                visible: !root.spaceBuildBusy
                Layout.fillWidth: true
                spacing: 8
                Rectangle {
                    visible: root.filesPresent
                    Layout.preferredHeight: 28; implicitWidth: buildBtnTxt.implicitWidth + 24; radius: 0
                    color: engine.connected ? root.accentCol : root.cellCol
                    border.width: 1; border.color: root.accentCol
                    Text {
                        id: buildBtnTxt
                        anchors.centerIn: parent
                        text: qsTr("Build Space pack (C++/CUDA)")
                        font.family: "monospace"; font.pixelSize: 12; font.bold: true
                        color: engine.connected ? root.accentFgCol : theme.textMuted
                    }
                    MouseArea {
                        anchors.fill: parent
                        enabled: engine.connected
                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                        onClicked: engine.startSpaceBuild(root.modelId)
                    }
                }
                Rectangle {
                    Layout.preferredHeight: 28; implicitWidth: openBtnTxt.implicitWidth + 20; radius: 0
                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                    Text {
                        id: openBtnTxt
                        anchors.centerIn: parent
                        text: qsTr("Open .bin")
                        font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: filePicker.openFile(qsTr("Open Vocabulary Space Pack (.bin)"), "space_pack_" + root.modelId)
                    }
                }
                Item { Layout.fillWidth: true }
            }
        }
    }

    // ── Right Floating Interactive Category Legend ────────────────────────────────────────────────
    Rectangle {
        visible: root.legendOpen && spaceView.loaded && spaceView.categories.length > 0
        anchors.top: topBar.bottom
        anchors.right: parent.right
        anchors.topMargin: 8
        anchors.rightMargin: 8
        width: 212
        height: Math.min(parent.height - topBar.height - (playbackDock.visible ? 104 : 44), legList.contentHeight + 28)
        radius: 0
        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.88)
        border.width: 1
        border.color: root.borderCol

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 6
            spacing: 4

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: qsTr("Categories")
                    font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: "×"
                    font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.legendOpen = false }
                }
            }

            ListView {
                id: legList
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                spacing: 2
                model: spaceView.categories
                delegate: Rectangle {
                    required property var modelData
                    width: ListView.view.width
                    height: 21
                    color: "transparent"
                    opacity: modelData.hidden ? 0.34 : 1.0

                    RowLayout {
                        anchors.fill: parent
                        spacing: 5
                        Rectangle {
                            Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 0
                            color: modelData.color
                        }
                        Text {
                            Layout.fillWidth: true
                            text: modelData.name
                            font.family: "monospace"; font.pixelSize: 11
                            font.strikeout: modelData.hidden
                            color: theme.textPrimary
                            elide: Text.ElideRight
                        }
                        Text {
                            text: modelData.count >= 1000 ? ((modelData.count / 1000.0).toFixed(1) + "k") : String(modelData.count)
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: spaceView.toggleCategory(modelData.name)
                    }
                }
            }
        }
    }

    // ── Bottom-Left Selection / 30-NN Star Info Pill ──────────────────────────────────────────────
    Rectangle {
        visible: spaceView.selectionText.length > 0
        anchors.left: parent.left
        anchors.bottom: playbackDock.visible ? playbackDock.top : statusStrip.top
        anchors.margins: 8
        width: Math.min(parent.width - 208, selRow.implicitWidth + 20)
        height: 26
        radius: 0
        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
        border.width: 1
        border.color: root.accentCol

        RowLayout {
            id: selRow
            anchors.fill: parent
            anchors.leftMargin: 8; anchors.rightMargin: 8
            spacing: 6
            Text {
                Layout.fillWidth: true
                text: spaceView.selectionText
                font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                elide: Text.ElideRight
            }
            Text {
                text: "×"
                font.family: "monospace"; font.pixelSize: 11; color: root.accentCol
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: spaceView.clearSelection() }
            }
        }
    }

    // ── Bottom 4D Playback Dock & Clickable Live Token Strip ──────────────────────────────────────
    Rectangle {
        id: playbackDock
        visible: spaceView.loaded && spaceView.traceEnabled && spaceView.traceLength > 0
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: statusStrip.top
        anchors.leftMargin: 8
        anchors.rightMargin: 8
        anchors.bottomMargin: 6
        height: 58
        radius: 0
        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.92)
        border.width: 1
        border.color: root.borderCol

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 5
            spacing: 4

            RowLayout {
                Layout.fillWidth: true
                spacing: 5
                SpacePill {
                    text: spaceView.playing ? "Pause" : "▶ Play 4D"
                    active: spaceView.playing
                    onClicked: spaceView.togglePlay()
                }
                SpacePill { text: qsTr("Step"); onClicked: spaceView.stepForward() }
                SpacePill { text: qsTr("Reset"); visible: spaceView.playbackActive; onClicked: spaceView.resetPlayback() }
                SpacePill {
                    text: spaceView.playSpeed.toFixed(1) + "×"
                    onClicked: spaceView.playSpeed = (spaceView.playSpeed < 0.8 ? 1.0 : (spaceView.playSpeed < 1.5 ? 2.0 : 0.5))
                }
                SpacePill {
                    text: qsTr("Labels")
                    active: spaceView.showTraceLabels
                    onClicked: spaceView.showTraceLabels = !spaceView.showTraceLabels
                }
                Text {
                    text: spaceView.playbackStatus.length > 0
                          ? spaceView.playbackStatus
                          : (spaceView.traceLength + " live tokens"
                             + (root.tapSource && root.tapSource.tapLensActive ? " · D0→D3 branches active" : "")
                             + " · click chip to jump · drag=orbit · click cloud=30-NN star")
                    font.pixelSize: 12; color: theme.textMuted
                    elide: Text.ElideRight; Layout.fillWidth: true
                }
            }

            ListView {
                Layout.fillWidth: true
                Layout.preferredHeight: 20
                orientation: ListView.Horizontal
                clip: true
                spacing: 3
                model: spaceView.traceTokens
                delegate: Rectangle {
                    required property var modelData
                    readonly property bool isCur: spaceView.playbackActive && spaceView.playStep === modelData.step
                    readonly property bool isFut: spaceView.playbackActive && modelData.step > spaceView.playStep
                    height: 18
                    width: tokChipTxt.implicitWidth + 8
                    radius: 0
                    opacity: isFut ? 0.25 : 1.0
                    color: isCur
                           ? modelData.color
                           : Qt.rgba(Qt.color(modelData.color).r, Qt.color(modelData.color).g, Qt.color(modelData.color).b, modelData.thinking ? 0.10 : 0.16)
                    border.width: 1
                    border.color: isCur ? "#ffffff" : (modelData.thinking ? "#e879a8" : modelData.color)
                    Text {
                        id: tokChipTxt
                        anchors.centerIn: parent
                        text: modelData.tok
                        font.family: "monospace"; font.pixelSize: 11; font.bold: isCur
                        color: isCur ? "#140609" : theme.textPrimary
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: spaceView.jumpToStep(modelData.step)
                    }
                }
            }
        }
    }

    // ── Bottom Technical Status & Navigation Hint Strip ───────────────────────────────────────────
    Rectangle {
        id: statusStrip
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 24
        color: Qt.rgba(root.groundCol.r, root.groundCol.g, root.groundCol.b, 0.95)
        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 10; anchors.rightMargin: 10
            spacing: 12
            Text {
                text: root.spaceBuildBusy
                      ? ("Building space (" + Math.round(root.spaceBuildProgress * 100) + "%): " + root.spaceBuildStage)
                      : spaceView.statusText
                font.family: "monospace"; font.pixelSize: 11
                color: root.spaceBuildBusy ? root.accentCol : theme.textMuted
                elide: Text.ElideRight; Layout.fillWidth: true
            }
            Text {
                text: qsTr("Drag to orbit  ·  Right-drag to pan  ·  Scroll to zoom  ·  Click for 30-NN  ·  Double-click to reset")
                font.pixelSize: 11; color: theme.textMuted
            }
        }
    }
}

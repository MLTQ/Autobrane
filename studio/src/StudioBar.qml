import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: bar
    required property color accent
    required property string modelId
    required property bool helpOpen
    signal toggleHelp()
    color: Qt.tint(theme.studio.ground, "#07ffffff")
    implicitHeight: 58
    readonly property bool compact: width < 1180
    readonly property var info: modelId && engine.backends ? engine.backends[modelId] : null
    readonly property bool loaded: modelId !== "" && (engine.activeModel === modelId || !!info?.telemetry?.loaded)
    readonly property string statusText: engine.serverBusy ? qsTr("Switching…") : !engine.connected ? qsTr("Offline")
                                  : engine.swapping ? qsTr("Swapping…") : engine.activeModel || qsTr("Online")
    readonly property string gpu: engine.primaryGpuName.length ? qsTr("GPU %1 / %2 GB")
        .arg((engine.primaryVramUsedMb / 1024).toLocaleString(Qt.locale(), "f", 1))
        .arg((engine.primaryVramTotalMb / 1024).toLocaleString(Qt.locale(), "f", 1)) : ""
    readonly property string ram: engine.hostRamTotalMb > 0 ? qsTr("RAM %1 / %2 GB")
        .arg((engine.hostRamUsedMb / 1024).toLocaleString(Qt.locale(), "f", 0))
        .arg((engine.hostRamTotalMb / 1024).toLocaleString(Qt.locale(), "f", 0)) : ""

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: bar.compact ? 12 : 22
        anchors.rightMargin: bar.compact ? 12 : 22
        spacing: 8
        Text {
            visible: !bar.compact
            text: qsTr("Autobrane")
            font.pixelSize: 19
            font.weight: Font.DemiBold
            font.letterSpacing: -0.45
            color: theme.textPrimary
            Layout.rightMargin: 14
        }
        Rectangle { visible: !bar.compact; Layout.preferredWidth: 1; Layout.preferredHeight: 24; color: theme.studio.border; Layout.rightMargin: 8 }
        Row {
            spacing: bar.compact ? 2 : 6
            Repeater {
                model: theme.tabs
                delegate: AbstractButton {
                    id: tab
                    required property var modelData
                    readonly property bool selected: theme.activeTab === modelData.index
                    readonly property var backend: !modelData.isXenobrane && engine.backends ? engine.backends[modelData.id] : null
                    readonly property bool loaded: !modelData.isXenobrane && (engine.activeModel === modelData.id || !!backend?.telemetry?.loaded)
                    readonly property bool swapping: !modelData.isXenobrane && engine.swapping && engine.activeOperation.indexOf(modelData.id) >= 0
                    readonly property int pins: Number(backend?.armed_sculpt_locks || 0)
                    readonly property color tint: modelData.accent
                    objectName: "modelTab_" + modelData.id
                    width: (bar.compact ? 38 : 46) + (modelData.isXenobrane ? 12 : 0)
                    height: 40
                    hoverEnabled: true
                    focusPolicy: Qt.TabFocus
                    Accessible.name: modelData.displayName
                    Accessible.role: Accessible.PageTab
                    Accessible.selected: selected
                    background: Item {
                        Rectangle {
                            anchors.fill: parent
                            anchors.rightMargin: tab.modelData.isXenobrane ? 12 : 0
                            radius: Math.min(6, theme.radius)
                            color: tab.selected ? Qt.rgba(tab.tint.r,tab.tint.g,tab.tint.b,.15)
                                                : tab.hovered ? "#20ffffff" : "transparent"
                            border.width: tab.visualFocus ? 1 : 0
                            border.color: theme.textPrimary
                            Rectangle {
                                anchors.bottom: parent.bottom
                                anchors.horizontalCenter: parent.horizontalCenter
                                width: parent.width - 10; height: 2
                                visible: tab.selected
                                color: tab.tint
                            }
                            Image {
                                anchors.centerIn: parent
                                source: tab.modelData.logo
                                sourceSize: Qt.size(52,52)
                                width: 24; height: 24
                                fillMode: Image.PreserveAspectFit
                                opacity: tab.selected || tab.hovered ? 1 : .82
                            }
                            Rectangle {
                                visible: tab.loaded || tab.swapping
                                anchors.right: parent.right; anchors.top: parent.top
                                width: 9; height: 9; radius: 5
                                color: tab.swapping ? "#f4b459" : "#56d6a2"
                                border.color: bar.color
                            }
                            Rectangle {
                                visible: tab.pins > 0
                                anchors.right: parent.right; anchors.bottom: parent.bottom
                                radius: 7; height: 14; width: Math.max(14, count.implicitWidth + 7)
                                color: "#edba67"
                                Text { id: count; anchors.centerIn: parent; text: tab.pins; font.pixelSize: 10; font.bold: true; color: "#121720" }
                            }
                        }
                        Rectangle {
                            visible: tab.modelData.isXenobrane
                            anchors.right: parent.right; anchors.verticalCenter: parent.verticalCenter
                            width: 1; height: 24; color: theme.studio.border
                        }
                    }
                    ToolTip.delay: 240
                    ToolTip.visible: hovered || visualFocus
                    ToolTip.text: (modelData.index + 1) + "  " + modelData.displayName
                        + (swapping ? " · " + qsTr("Swapping…") : loaded ? " · " + qsTr("Loaded") : "")
                        + (pins > 0 ? " · " + qsTr("%n pins", "", pins) : "")
                    HoverHandler { cursorShape: Qt.PointingHandCursor }
                    onClicked: theme.activeTab = modelData.index
                    Keys.onReturnPressed: click()
                }
            }
        }
        Item { Layout.fillWidth: true; Layout.minimumWidth: 0 }
        Row {
            id: resources
            spacing: 14
            Layout.rightMargin: 8
            Text {
                visible: bar.width >= 1350 && bar.gpu.length > 0
                text: bar.gpu
                color: theme.textMuted; font.pixelSize: 12
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                visible: bar.width >= 1500 && bar.ram.length > 0
                text: bar.ram
                color: theme.textMuted; font.pixelSize: 12
                anchors.verticalCenter: parent.verticalCenter
            }
            Row {
                spacing: 7
                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 7; height: 7; radius: 4
                    color: engine.swapping || engine.serverBusy ? "#f7bd6c" : engine.connected ? "#58d7a0" : "#8792a7"
                }
                Text {
                    text: bar.statusText
                    font.pixelSize: 13
                    width: Math.min(implicitWidth, bar.compact ? 95 : 145)
                    color: "#c6cedb"
                    elide: Text.ElideRight
                }
            }
            HoverHandler { id: statusHover }
            ToolTip.visible: statusHover.hovered
            ToolTip.delay: 220
            ToolTip.text: [engine.apiBaseUrl + " · " + bar.statusText, engine.primaryGpuName, bar.gpu,
                           engine.hasSidecarGpu ? engine.sidecarGpuName : "", bar.ram].filter(Boolean).join("\n")
        }
        StudioButton {
            visible: engine.connected && bar.modelId !== ""
            enabled: !engine.swapping
            text: engine.swapping ? qsTr("Loading…") : bar.loaded ? qsTr("Unload") : qsTr("Load")
            accent: bar.accent
            primary: !bar.loaded
            tip: bar.loaded ? qsTr("Unload the current model (L)") : qsTr("Load this model into VRAM (L)")
            onClicked: engine.toggleModelLoaded(bar.modelId)
        }
        StudioButton {
            visible: engine.connected && !bar.loaded && (engine.activeModel !== "" || !bar.modelId)
            text: qsTr("Free VRAM")
            enabled: !engine.swapping
            tip: qsTr("Unload active model and keep API online at 0 B GPU VRAM")
            onClicked: engine.unloadAll()
        }
        StudioButton {
            objectName: "serverControl"
            enabled: !engine.serverBusy
            primary: !engine.connected
            accent: bar.accent
            text: engine.serverBusy ? qsTr("Switching…") : engine.connected ? qsTr("Stop server") : qsTr("Start server")
            tip: engine.connected ? qsTr("Stop the server and release VRAM (Space). Press R to restart.")
                 : engine.startUnloaded ? qsTr("Start with all models unloaded (Space)") : qsTr("Start and load the selected model (Space)")
            onClicked: engine.toggleServer(bar.modelId)
        }
        StudioButton {
            text: "?"
            implicitWidth: 32
            active: bar.helpOpen
            accent: bar.accent
            tip: qsTr("Keyboard Shortcuts") + "  ?"
            Accessible.name: qsTr("Keyboard Shortcuts")
            onClicked: bar.toggleHelp()
        }
    }
    Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: theme.studio.border }
}

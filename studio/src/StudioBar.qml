import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: bar
    required property color accent
    required property string modelId
    required property bool helpOpen
    signal toggleHelp()

    color: theme.panel
    implicitHeight: 48
    readonly property bool compact: width < 1180
    readonly property var info: modelId && engine.backends ? engine.backends[modelId] : null
    readonly property bool loaded: modelId !== "" && (engine.activeModel === modelId || !!info?.telemetry?.loaded)
    readonly property string statusText: engine.serverBusy ? qsTr("Switching…") : !engine.connected ? qsTr("Offline")
                                  : engine.swapping ? qsTr("Swapping…") : engine.activeModel || qsTr("Online")
    readonly property string gpuShort: engine.primaryGpuName.length ? qsTr("%1/%2G")
        .arg((engine.primaryVramUsedMb / 1024).toLocaleString(Qt.locale(), "f", 1))
        .arg((engine.primaryVramTotalMb / 1024).toLocaleString(Qt.locale(), "f", 0)) : ""
    readonly property string ramShort: engine.hostRamTotalMb > 0 ? qsTr("%1/%2G")
        .arg((engine.hostRamUsedMb / 1024).toLocaleString(Qt.locale(), "f", 0))
        .arg((engine.hostRamTotalMb / 1024).toLocaleString(Qt.locale(), "f", 0)) : ""

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: bar.compact ? 10 : 16
        anchors.rightMargin: bar.compact ? 10 : 16
        spacing: 8

        // Singularity Grid Brand Mark + Tracked Wordmark
        Row {
            spacing: 9
            Layout.rightMargin: bar.compact ? 4 : 10
            Image {
                anchors.verticalCenter: parent.verticalCenter
                source: theme.iconUrl("autobrane_mark", theme.textPrimary)
                sourceSize: Qt.size(56, 56)
                width: 26
                height: 26
                fillMode: Image.PreserveAspectFit
                smooth: true
            }
            Text {
                visible: !bar.compact
                anchors.verticalCenter: parent.verticalCenter
                text: "AUTOBRANE"
                font.pixelSize: 15
                font.weight: Font.DemiBold
                font.letterSpacing: 1.8
                color: theme.textPrimary
            }
        }

        Rectangle {
            Layout.preferredWidth: 1
            Layout.preferredHeight: 24
            color: theme.border
            Layout.rightMargin: 4
        }

        // 8 Icon-Only Sharp 0px Model Tabs with Surgical 2px Model-Color Underlines
        Row {
            spacing: bar.compact ? 3 : 5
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
                    width: (bar.compact ? 34 : 38) + (modelData.isXenobrane ? 10 : 0)
                    height: 34
                    hoverEnabled: true
                    focusPolicy: Qt.TabFocus
                    Accessible.name: modelData.displayName
                    Accessible.role: Accessible.PageTab
                    Accessible.selected: selected

                    background: Item {
                        Rectangle {
                            anchors.fill: parent
                            anchors.rightMargin: tab.modelData.isXenobrane ? 10 : 0
                            radius: 0
                            color: tab.hovered && !tab.selected ? theme.hover
                                 : tab.selected ? theme.ground
                                 : "transparent"
                            border.width: tab.selected || tab.visualFocus ? 1 : (tab.hovered ? 1 : 1)
                            border.color: tab.selected || tab.visualFocus ? theme.borderStrong : theme.border

                            // Surgical 2px model-identity bottom bar (always visible for instant scanning!)
                            Rectangle {
                                anchors.bottom: parent.bottom
                                anchors.left: parent.left
                                anchors.right: parent.right
                                height: tab.selected ? 3 : 2
                                color: tab.tint
                                opacity: tab.selected ? 1.0 : (tab.hovered ? 0.95 : 0.72)
                            }

                            Image {
                                anchors.centerIn: parent
                                anchors.verticalCenterOffset: -1
                                source: theme.iconUrl(tab.modelData.logo, theme.textPrimary)
                                sourceSize: Qt.size(44, 44)
                                width: 19
                                height: 19
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                                opacity: tab.selected || tab.hovered ? 1.0 : 0.78
                            }

                            // Sharp 5x5 VRAM loaded indicator in top-right
                            Rectangle {
                                visible: tab.loaded || tab.swapping
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.rightMargin: 2
                                anchors.topMargin: 2
                                width: 5
                                height: 5
                                radius: 0
                                color: tab.swapping ? theme.amber : theme.emerald
                            }

                            // Sharp 0px inverted sculpt-pin counter badge in top-right
                            Rectangle {
                                visible: tab.pins > 0
                                anchors.right: parent.right
                                anchors.top: parent.top
                                radius: 0
                                height: 13
                                width: Math.max(13, count.implicitWidth + 5)
                                color: theme.invertedBg
                                Text {
                                    id: count
                                    anchors.centerIn: parent
                                    text: tab.pins
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: theme.invertedFg
                                }
                            }
                        }

                        // 1px divider after Xenobrane observatory slot
                        Rectangle {
                            visible: tab.modelData.isXenobrane
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            width: 1
                            height: 22
                            color: theme.border
                        }
                    }

                    StudioTip {
                        visible: tab.hovered || tab.visualFocus
                        stripeColor: tab.tint
                        heading: "[" + (tab.modelData.index + 1) + "] " + tab.modelData.displayName.toUpperCase()
                        text: (tab.modelData.isXenobrane
                               ? qsTr("Cross-model consensus observatory & Procrustes concept alignment.")
                               : (tab.swapping ? qsTr("Status: Swapping into GPU VRAM…")
                                  : tab.loaded ? qsTr("Status: Resident in primary GPU VRAM.")
                                  : qsTr("Status: Standby (0 B VRAM). Press L to load.")))
                              + (tab.pins > 0 ? "\n" + qsTr("%n armed sculpt pins active.", "", tab.pins) : "")
                    }

                    HoverHandler { cursorShape: Qt.PointingHandCursor }
                    onClicked: theme.activeTab = modelData.index
                    Keys.onReturnPressed: click()
                }
            }
        }

        Item { Layout.fillWidth: true; Layout.minimumWidth: 0 }

        // Compact Iconic Hardware Telemetry (Full details live in hover tooltip)
        Row {
            id: resources
            spacing: 12
            Layout.rightMargin: 4

            Row {
                visible: bar.width >= 1140 && bar.gpuShort.length > 0
                spacing: 5
                anchors.verticalCenter: parent.verticalCenter
                Image {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 13; height: 13
                    sourceSize: Qt.size(26, 26)
                    source: theme.iconUrl("ic_gpu", theme.textMuted)
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: bar.gpuShort
                    font.family: "monospace"
                    font.pixelSize: 11
                    color: theme.textPrimary
                }
            }

            Row {
                visible: bar.width >= 1340 && bar.ramShort.length > 0
                spacing: 5
                anchors.verticalCenter: parent.verticalCenter
                Image {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 13; height: 13
                    sourceSize: Qt.size(26, 26)
                    source: theme.iconUrl("ic_ram", theme.textMuted)
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: bar.ramShort
                    font.family: "monospace"
                    font.pixelSize: 11
                    color: theme.textMuted
                }
            }

            // Sharp connection status square (solid green online, hollow outline offline, amber busy)
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: 8
                height: 8
                radius: 0
                color: engine.swapping || engine.serverBusy ? theme.amber
                     : engine.connected ? theme.emerald
                     : "transparent"
                border.width: engine.connected || engine.swapping || engine.serverBusy ? 0 : 1
                border.color: theme.textMuted
            }

            HoverHandler { id: statusHover }
            StudioTip {
                visible: statusHover.hovered
                stripeColor: engine.connected ? theme.emerald : theme.textMuted
                heading: qsTr("HARDWARE & DAEMON // %1").arg(bar.statusText.toUpperCase())
                text: [
                    engine.apiBaseUrl,
                    engine.primaryGpuName ? (engine.primaryGpuName + "  ·  " + bar.gpuShort) : "",
                    engine.hasSidecarGpu ? ("Sidecar: " + engine.sidecarGpuName) : "",
                    bar.ramShort ? ("Host RAM: " + bar.ramShort) : ""
                ].filter(Boolean).join("\n")
            }
        }

        StudioButton {
            visible: engine.connected && bar.modelId !== ""
            enabled: !engine.swapping
            compact: true
            text: engine.swapping ? "…" : bar.loaded ? qsTr("Unload") : qsTr("Load")
            primary: !bar.loaded
            tipHeading: bar.loaded ? qsTr("UNLOAD MODEL [L]") : qsTr("LOAD MODEL [L]")
            tip: bar.loaded
                 ? qsTr("Evict the active model from GPU VRAM while keeping autobrane-serve online.")
                 : qsTr("Load this model into primary GPU VRAM via the 0 B swap mutex.")
            onClicked: engine.toggleModelLoaded(bar.modelId)
        }

        StudioButton {
            visible: engine.connected && !bar.loaded && (engine.activeModel !== "" || !bar.modelId)
            compact: true
            text: qsTr("0B")
            enabled: !engine.swapping
            tipHeading: qsTr("FREE GPU VRAM")
            tip: qsTr("Unload active model and keep the API server online at 0 B VRAM.")
            onClicked: engine.unloadAll()
        }

        // Iconic Server Power Toggle (replaces verbose "Start server" phrase)
        StudioButton {
            objectName: "serverControl"
            enabled: !engine.serverBusy
            primary: !engine.connected
            active: engine.connected
            iconName: "ic_power"
            iconSize: 15
            implicitWidth: 30
            implicitHeight: 30
            accent: engine.connected ? theme.emerald : theme.borderStrong
            tipStripe: engine.connected ? theme.emerald : theme.amber
            tipHeading: engine.serverBusy ? qsTr("SERVER SWITCHING")
                      : engine.connected ? qsTr("STOP SERVER [SPACE]")
                      : qsTr("START SERVER [SPACE]")
            tip: engine.connected
                 ? qsTr("Stop autobrane-serve and release all GPU VRAM. Press R to restart.")
                 : engine.startUnloaded
                   ? qsTr("Start autobrane-serve with all models unloaded (0 B VRAM).")
                   : qsTr("Start autobrane-serve and load the selected model.")
            onClicked: engine.toggleServer(bar.modelId)
        }

        // Instant Daylight Stone <-> Obsidian Dark Theme Switcher
        StudioButton {
            objectName: "themeToggle"
            iconName: "ic_theme"
            iconSize: 14
            implicitWidth: 30
            implicitHeight: 30
            tipHeading: theme.lightMode ? qsTr("DAYLIGHT STONE [D]") : qsTr("OBSIDIAN DARK [D]")
            tip: qsTr("Toggle between matte daylight stone and obsidian dark wireframe modes.")
            onClicked: theme.toggleLightMode()
        }

        StudioButton {
            text: "?"
            implicitWidth: 30
            implicitHeight: 30
            active: bar.helpOpen
            tipHeading: qsTr("SHORTCUTS [?]")
            tip: qsTr("Show keyboard shortcuts and navigation reference.")
            Accessible.name: qsTr("Keyboard Shortcuts")
            onClicked: bar.toggleHelp()
        }
    }

    Rectangle {
        anchors.bottom: parent.bottom
        width: parent.width
        height: 1
        color: theme.border
    }
}

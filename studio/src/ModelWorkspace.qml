import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: ws
    Material.theme: Material.Dark
    Material.accent: ws.accentCol
    Material.roundedScale: theme.radius
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property string logoPath: "qrc:/assets/logo_qwen.svg"
    property int tabIndex: 1
    property bool isActive: false
    property int currentSubPage: 0
    property var tapSource: null

    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    readonly property bool isBraid: modelId === "braid"
    readonly property var modelMeta: (engine.backends && engine.backends[modelId])
                                     ? engine.backends[modelId] : ({})
    readonly property bool loadedNow: engine.activeModel === modelId || Boolean(modelMeta && modelMeta.telemetry && modelMeta.telemetry.loaded)
    readonly property int armedPins: Number((modelMeta && modelMeta.armed_sculpt_locks) || 0)
    readonly property int steeringCount: {
        var _dep = engine.steeringByModel
        var localN = engine.steeringVectorsFor(modelId).length
        return localN > 0 ? localN : Number((modelMeta && modelMeta.steering_count) || 0)
    }
    readonly property int activeSteeringCount: {
        var _dep = engine.steeringByModel
        return engine.steeringActiveCountFor(modelId)
    }
    readonly property bool spaceReady: Boolean(modelMeta && modelMeta.space_pack_present) || spacePage.loaded

    function refreshAutobraneLocks() {
        autobranePage.refreshLocks()
    }

    function setLensTab(idx) {
        lensLabPage.activeLensTab = idx
    }

    onIsActiveChanged: {
        if (isActive) {
            autobranePage.refreshLocks()
            if (isBraid) {
                engine.fetchBraidState()
                engine.fetchBraidCheckpoints()
            }
        }
    }

    readonly property var subPages: {
        var list = [
            { id: "telemetry", label: qsTr("TELEMETRY & LOADER") },
            { id: "autobrane", label: qsTr("AUTOBRANE") },
            { id: "affect",    label: qsTr("AFFECT LAB") },
            { id: "lens",      label: qsTr("LENS LAB") },
            { id: "space",     label: qsTr("SPACE") },
            { id: "console",   label: qsTr("CONSOLE") },
            { id: "loom",      label: qsTr("LOOM") }
        ]
        if (isBraid) {
            list.push({ id: "selves", label: qsTr("SELVES") })
            list.push({ id: "links",  label: qsTr("LINKS") })
        }
        return list
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── SUB-NAVIGATION BAR ───────────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            color: ws.panelCol

            Rectangle {
                anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                height: 1; color: ws.borderCol
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 14
                spacing: 10

                // Active Model identity badge
                Row {
                    spacing: 7
                    Layout.alignment: Qt.AlignVCenter
                    Image {
                        width: 18; height: 18
                        source: ws.logoPath
                        sourceSize: Qt.size(36, 36)
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        text: ws.displayName
                        font.family: "monospace"
                        font.pixelSize: 12
                        font.bold: true
                        color: theme.textPrimary
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                Rectangle { width: 1; height: 18; color: ws.borderCol }

                // Sub-page pills
                Row {
                    spacing: 4
                    Layout.alignment: Qt.AlignVCenter
                    Repeater {
                        model: ws.subPages
                        delegate: Rectangle {
                            id: subPill
                            readonly property bool active: ws.currentSubPage === index
                            readonly property string badgeText: {
                                if (modelData.id === "autobrane" && ws.armedPins > 0) return String(ws.armedPins)
                                if (modelData.id === "affect" && ws.activeSteeringCount > 0) return ws.activeSteeringCount + " ON"
                                if (modelData.id === "affect" && ws.steeringCount > 0) return String(ws.steeringCount)
                                if (modelData.id === "space" && spacePage.loaded) return Math.round(spacePage.tokenCount / 1000) + "K"
                                if (modelData.id === "loom" && loomPage.nodeCount > 0) return loomPage.nodeCount + "N"
                                return ""
                            }
                            readonly property color badgeCol: {
                                if (modelData.id === "autobrane") return "#F59E0B"
                                if (modelData.id === "affect" && ws.activeSteeringCount > 0) return "#34D399"
                                return ws.cellCol
                            }
                            height: 26
                            width: subRow.implicitWidth + 16
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: active
                                   ? Qt.rgba(ws.accentCol.r, ws.accentCol.g, ws.accentCol.b, 0.24)
                                   : (subHov.hovered ? Qt.rgba(1, 1, 1, 0.05) : "transparent")
                            border.width: active ? 1 : 0
                            border.color: ws.accentCol

                            Row {
                                id: subRow
                                anchors.centerIn: parent
                                spacing: 5
                                Text {
                                    id: subTxt
                                    text: modelData.label
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: subPill.active
                                    color: subPill.active ? theme.textPrimary : theme.textMuted
                                    anchors.verticalCenter: parent.verticalCenter
                                }
                                Rectangle {
                                    visible: subPill.badgeText.length > 0
                                    height: 14
                                    width: Math.max(16, bTxt.implicitWidth + 7)
                                    radius: 3
                                    color: subPill.badgeCol
                                    border.width: subPill.badgeCol === ws.cellCol ? 1 : 0
                                    border.color: ws.borderCol
                                    anchors.verticalCenter: parent.verticalCenter
                                    Text {
                                        id: bTxt
                                        anchors.centerIn: parent
                                        text: subPill.badgeText
                                        font.family: "monospace"
                                        font.pixelSize: 8
                                        font.bold: true
                                        color: subPill.badgeCol === ws.cellCol ? ws.secondaryCol : "#070912"
                                    }
                                }
                            }

                            HoverHandler { id: subHov }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: ws.currentSubPage = index
                            }
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                // Quick Load / Swap indicator
                Rectangle {
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: stTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                    color: ws.loadedNow
                           ? Qt.rgba(0.13, 0.77, 0.37, 0.16)
                           : ws.cellCol
                    border.width: 1
                    border.color: ws.loadedNow ? "#22C55E" : ws.borderCol

                    Text {
                        id: stTxt
                        anchors.centerIn: parent
                        text: ws.loadedNow ? qsTr("ACTIVE IN VRAM") : qsTr("STANDBY")
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: ws.loadedNow ? "#86EFAC" : theme.textMuted
                    }
                }
            }
        }

        // ── SUB-PAGE STACK ───────────────────────────────────────────────────────────────────
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: ws.currentSubPage

            TelemetryLoaderPage {
                id: telemetryPage
                modelId: ws.modelId
                displayName: ws.displayName
                isActiveTab: ws.isActive
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            AutobranePage {
                id: autobranePage
                modelId: ws.modelId
                displayName: ws.displayName
                tapSource: ws.tapSource
                pageActive: ws.isActive && ws.currentSubPage === 1
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            AffectLabPage {
                modelId: ws.modelId
                displayName: ws.displayName
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            LensLabPage {
                id: lensLabPage
                modelId: ws.modelId
                displayName: ws.displayName
                tapSource: ws.tapSource
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            SpacePage {
                id: spacePage
                modelId: ws.modelId
                displayName: ws.displayName
                tapSource: ws.tapSource
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            ConsolePage {
                modelId: ws.modelId
                displayName: ws.displayName
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            LoomPage {
                id: loomPage
                modelId: ws.modelId
                displayName: ws.displayName
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            BraidSelvesPage {
                visible: ws.isBraid
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            BraidLinksPage {
                visible: ws.isBraid
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }
        }
    }
}

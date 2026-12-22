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
    readonly property var loraMeta: (modelMeta && modelMeta.lora) ? modelMeta.lora : ({})
    readonly property bool loraLoaded: Boolean(loraMeta && loraMeta.loaded)
    readonly property bool loraActive: Boolean(loraMeta && loraMeta.active)

    function refreshAutobraneLocks() {
        autobranePage.refreshLocks()
    }

    function setLensTab(idx) {
        lensLabPage.activeLensTab = idx
    }

    onIsActiveChanged: {
        if (isActive) {
            autobranePage.refreshLocks()
            engine.fetchLora(modelId)
            if (isBraid) {
                engine.fetchBraidState()
                engine.fetchBraidCheckpoints()
            }
        }
    }

    Connections {
        target: engine
        function onLoomAutobraneFlightReady(mid, meta, bf16Taps) {
            if (mid !== ws.modelId) return
            if (autobranePage.loadLoomChainFlight(meta, bf16Taps)) {
                ws.currentSubPage = 1
            }
        }
    }

    readonly property var subPages: {
        var list = [
            { id: "telemetry", label: qsTr("Telemetry") },
            { id: "autobrane", label: qsTr("Autobrane") },
            { id: "affect",    label: qsTr("Affect lab") },
            { id: "lens",      label: qsTr("Lens lab") },
            { id: "space",     label: qsTr("Space") },
            { id: "console",   label: qsTr("Console") },
            { id: "loom",      label: qsTr("Loom") },
            { id: "decisions", label: qsTr("Decisions") }
        ]
        if (isBraid) {
            list.push({ id: "selves", label: qsTr("Selves") })
            list.push({ id: "links",  label: qsTr("Links") })
        }
        return list
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: ws.panelCol
            Rectangle { width: parent.width; height: 1; anchors.bottom: parent.bottom; color: ws.borderCol }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 22
                anchors.rightMargin: 22
                spacing: 0
                Text {
                    text: ws.displayName
                    color: theme.textPrimary
                    font.pixelSize: 15
                    font.weight: Font.DemiBold
                    Layout.maximumWidth: ws.width < 1120 ? 170 : 275
                    elide: Text.ElideRight
                    Layout.rightMargin: ws.width < 1120 ? 12 : 24
                }
                Repeater {
                    model: ws.subPages
                    delegate: StudioTab {
                        required property var modelData
                        required property int index
                        objectName: "workspace_" + ws.modelId + "_" + modelData.id
                        text: modelData.label
                        selected: ws.currentSubPage === index
                        compact: ws.isBraid ? ws.width < 1380 : ws.width < 1220
                        Layout.fillHeight: true
                        accent: ws.accentCol
                        badge: {
                            if (modelData.id === "autobrane" && ws.armedPins > 0) return String(ws.armedPins)
                            if (modelData.id === "affect" && ws.activeSteeringCount > 0) return qsTr("%1 on").arg(ws.activeSteeringCount)
                            if (modelData.id === "affect" && ws.steeringCount > 0) return String(ws.steeringCount)
                            if (modelData.id === "space" && spacePage.loaded) return Math.round(spacePage.tokenCount / 1000) + "K"
                            if (modelData.id === "loom" && loomPage.nodeCount > 0) return loomPage.nodeCount + "N"
                            if (modelData.id === "decisions" && engine.autoThink) return "AT"
                            return ""
                        }
                        badgeColor: modelData.id === "autobrane" ? "#f1b461" : modelData.id === "affect" && ws.activeSteeringCount ? "#63ceae" : ws.secondaryCol
                        onClicked: ws.currentSubPage = index
                    }
                }
                Item { Layout.fillWidth: true }
                Rectangle {
                    visible: ws.loraLoaded && ws.width >= 960
                    Layout.rightMargin: 10
                    implicitHeight: 22
                    implicitWidth: loraTopTxt.implicitWidth + 14
                    radius: 3
                    color: ws.loraActive
                           ? Qt.rgba(ws.accentCol.r, ws.accentCol.g, ws.accentCol.b, 0.22)
                           : Qt.rgba(1, 1, 1, 0.06)
                    border.width: 1
                    border.color: ws.loraActive ? ws.accentCol : ws.borderCol
                    Text {
                        id: loraTopTxt
                        anchors.centerIn: parent
                        text: "LoRA " + (ws.loraMeta.name || "") + " · " +
                              Number(ws.loraMeta.scale || 0).toFixed(2) + "×"
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: ws.loraActive
                        color: ws.loraActive ? theme.textPrimary : theme.textMuted
                    }
                }
                Text {
                    visible: ws.width >= 1080
                    text: ws.loadedNow ? qsTr("In VRAM") : qsTr("Standby")
                    font.pixelSize: 12
                    color: ws.loadedNow ? "#71d5ad" : theme.textMuted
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
                onReturnToLoomRequested: ws.currentSubPage = 6
                onReturnToLensRequested: {
                    ws.currentSubPage = 3
                    lensLabPage.activeLensTab = 4
                }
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
                onOverlayThoughtChainOnAutobrane: function(chainResult) {
                    autobranePage.loadThoughtChainOverlay(chainResult)
                    ws.currentSubPage = 1
                }
                onJumpAutobraneToLayer: function(modelLayer) {
                    autobranePage.jumpToModelLayer(modelLayer)
                }
                onOpenAutobraneTab: {
                    ws.currentSubPage = 1
                }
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
                onLaunchThoughtChainRequested: function(promptText) {
                    ws.currentSubPage = 3
                    lensLabPage.launchThoughtChain(promptText)
                }
                onLaunchLogitRaceRequested: function(promptText, tokenPos, candidateIds) {
                    ws.currentSubPage = 3
                    lensLabPage.launchLogitRace(promptText, tokenPos, candidateIds)
                }
            }

            DecisionLabPage {
                id: decisionLabPage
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

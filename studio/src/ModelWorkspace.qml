import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: ws
    Material.theme: theme.lightMode ? Material.Light : Material.Dark
    Material.accent: ws.accentCol
    Material.roundedScale: Material.NotRounded

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property string logoPath: "logo_qwen"
    property int tabIndex: 1
    property bool isActive: false
    property int currentSubPage: 0
    property var tapSource: null

    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property color secondaryCol: theme.tabSecondary
    property color accentFgCol: theme.invertedFg

    readonly property bool isChoir: modelId === "choir"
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
            if (isChoir) {
                engine.fetchChoirState()
                engine.fetchChoirCheckpoints()
            }
        }
    }

    onLoadedNowChanged: {
        if (loadedNow && isChoir) {
            engine.fetchChoirState()
            engine.fetchChoirCheckpoints()
        }
    }

    onCurrentSubPageChanged: {
        if (isChoir && currentSubPage >= 8) {
            engine.fetchChoirState()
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

    // Radical text reduction: single words only; rich explanations live in verbose hover tooltips.
    readonly property var subPages: {
        var list = [
            { id: "telemetry", label: qsTr("Telemetry"), head: qsTr("TELEMETRY & LOADER"),
              tip: qsTr("VRAM usage, throughput, perplexity histogram, runtime configuration, and model setup.") },
            { id: "autobrane", label: qsTr("Autobrane"), head: qsTr("256D CORTICAL STACK"),
              tip: qsTr("Real-time 2.5D concept manifold, live sculpt pins, SelfIE probes, and living ξ atoms.") },
            { id: "affect",    label: qsTr("Affect"),    head: qsTr("EMOTION STARCHART & STEERING"),
              tip: qsTr("Live 12-emotion circumplex starchart, SelfIE emotion self-identification, steering vector banks, and 3-way probes.") },
            { id: "lens",      label: qsTr("Lens"),      head: qsTr("CAUSAL LENS SUITE"),
              tip: qsTr("Logit lens, Jacobian GPU-JVP spectra, Swap activation patching, Logit Race, and Thought Chain.") },
            { id: "space",     label: qsTr("Space"),     head: qsTr("VOCABULARY SPACE"),
              tip: qsTr("Interactive 3D UMAP vocabulary geometry and View C non-verbal ξ elevation.") },
            { id: "console",   label: qsTr("Console"),   head: qsTr("ENGINE CONSOLE"),
              tip: qsTr("Raw daemon diagnostics, live endpoints, and server log stream.") },
            { id: "loom",      label: qsTr("Loom"),      head: qsTr("ACTIVATION-GUIDED LOOM"),
              tip: qsTr("Branching counterfactual DAG, multi-sample rollouts, and 5-lane Stratified Activation Ribbon.") },
            { id: "decisions", label: qsTr("Decisions"), head: qsTr("ZERO-TOKEN DECISION ENGINE"),
              tip: qsTr("Zero-output-token PMI rubric calibration and Continuous Auto-Think router.") }
        ]
        if (isChoir) {
            list.push({ id: "selves", label: qsTr("Selves"), head: qsTr("CHOIR SELVES"),
                        tip: qsTr("Per-stream StrandDelta state and toroidal self controls.") })
            list.push({ id: "links",  label: qsTr("Links"),  head: qsTr("CHOIR LINKS"),
                        tip: qsTr("Simplex energy routing weights and StrandLink topology.") })
        }
        return list
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 38
            color: ws.panelCol
            Rectangle { width: parent.width; height: 1; anchors.bottom: parent.bottom; color: ws.borderCol }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 0

                // Surgical 2px vertical model-identity bar + crisp uppercase/clean model label
                Rectangle {
                    Layout.preferredWidth: 3
                    Layout.preferredHeight: 16
                    Layout.rightMargin: 9
                    color: ws.accentCol
                }
                Text {
                    text: ws.displayName.toUpperCase()
                    color: theme.textPrimary
                    font.family: "monospace"
                    font.pixelSize: 12
                    font.bold: true
                    font.letterSpacing: 0.8
                    Layout.maximumWidth: ws.width < 1120 ? 150 : 250
                    elide: Text.ElideRight
                    Layout.rightMargin: ws.width < 1120 ? 10 : 18
                }
                Rectangle {
                    Layout.preferredWidth: 1
                    Layout.preferredHeight: 18
                    Layout.rightMargin: 8
                    color: ws.borderCol
                }

                Repeater {
                    model: ws.subPages
                    delegate: StudioTab {
                        required property var modelData
                        required property int index
                        objectName: "workspace_" + ws.modelId + "_" + modelData.id
                        text: modelData.label
                        tipHeading: modelData.head
                        tip: modelData.tip
                        selected: ws.currentSubPage === index
                        compact: ws.isChoir ? ws.width < 1380 : ws.width < 1220
                        Layout.fillHeight: true
                        accent: ws.accentCol
                        badge: {
                            if (modelData.id === "autobrane" && ws.armedPins > 0) return String(ws.armedPins)
                            if (modelData.id === "affect" && ws.activeSteeringCount > 0) return String(ws.activeSteeringCount)
                            if (modelData.id === "affect" && ws.steeringCount > 0) return String(ws.steeringCount)
                            if (modelData.id === "space" && spacePage.loaded) return Math.round(spacePage.tokenCount / 1000) + "K"
                            if (modelData.id === "loom" && loomPage.nodeCount > 0) return String(loomPage.nodeCount)
                            if (modelData.id === "decisions" && engine.autoThink) return "AT"
                            return ""
                        }
                        onClicked: ws.currentSubPage = index
                    }
                }

                Item { Layout.fillWidth: true }

                Rectangle {
                    visible: ws.loraLoaded && ws.width >= 960
                    Layout.rightMargin: 10
                    implicitHeight: 20
                    implicitWidth: loraTopTxt.implicitWidth + 12
                    radius: 0
                    color: "transparent"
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

                Row {
                    visible: ws.width >= 1040
                    spacing: 6
                    Rectangle {
                        anchors.verticalCenter: parent.verticalCenter
                        width: 6
                        height: 6
                        radius: 0
                        color: ws.loadedNow ? theme.emerald : "transparent"
                        border.width: ws.loadedNow ? 0 : 1
                        border.color: theme.textMuted
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: ws.loadedNow ? "VRAM" : "IDLE"
                        font.family: "monospace"
                        font.pixelSize: 11
                        font.letterSpacing: 0.6
                        color: ws.loadedNow ? theme.textPrimary : theme.textMuted
                    }
                    HoverHandler { id: vramHover }
                    StudioTip {
                        visible: vramHover.hovered
                        heading: ws.loadedNow ? qsTr("RESIDENT IN VRAM") : qsTr("MODEL STANDBY")
                        text: ws.loadedNow
                              ? qsTr("%1 weights are resident in primary GPU VRAM. Press L to unload.").arg(ws.displayName)
                              : qsTr("%1 occupies 0 B GPU VRAM. Press L to swap into VRAM.").arg(ws.displayName)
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
                onReturnToLoomRequested: ws.currentSubPage = 6
                onReturnToLensRequested: {
                    ws.currentSubPage = 3
                    lensLabPage.activeLensTab = 4
                }
            }

            AffectLabPage {
                modelId: ws.modelId
                displayName: ws.displayName
                tapSource: ws.tapSource
                pageActive: ws.isActive && ws.currentSubPage === 2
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

            ChoirSelvesPage {
                visible: ws.isChoir
                groundCol: ws.groundCol
                panelCol: ws.panelCol
                cellCol: ws.cellCol
                borderCol: ws.borderCol
                accentCol: ws.accentCol
                secondaryCol: ws.secondaryCol
                accentFgCol: ws.accentFgCol
            }

            ChoirLinksPage {
                visible: ws.isChoir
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

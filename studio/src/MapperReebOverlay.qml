import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Native 3D Live Topological Mapper-Reeb Visualizer:
//   - Dense 3D simplicial Mapper backbone built from all 1,000-10,000+ model concepts
//   - Updates live per generated token (< 50 us/tok, 0% hit to decode rate) via async tap stream
//   - Spawns glowing 3D emergent bridge handles & hidden sub-lexical xi_perp arches above the web
//   - Switches instantaneously between Single 3D Orbit and Synchronized 4-Panel (a-d) Small-Multiples
Rectangle {
    id: overlay
    required property var surface
    property string modelId: ""
    property bool multiModel: false
    property bool showInspector: true
    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property bool modelLoaded: false

    signal focusConceptRequested(int conceptId)

    color: theme.well

    onVisibleChanged: {
        if (visible) {
            if (!mapperView.built) mapperView.refreshFromSource()
            else mapperView.syncLiveFromSource()
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: 3D Live Mapper-Reeb Viewport ──────────────────────────────────────────
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true

            MapperReebItem {
                id: mapperView
                objectName: overlay.multiModel ? "xenoMapperReeb" : "autobraneMapperReeb"
                anchors.fill: parent
                source: overlay.surface
                apiBaseUrl: engine.apiBaseUrl
                modelKey: overlay.modelId
                modelLoaded: overlay.modelLoaded
                accentColor: overlay.accentCol
                bgColor: theme.well
                onConceptFocusRequested: function(cid) {
                    overlay.focusConceptRequested(cid)
                }
            }

            // Floating Top Architectural Control Bar
            Rectangle {
                id: mrToolbar
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: 8
                height: mrFlow.implicitHeight + 10
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.92)
                border.width: 1
                border.color: overlay.borderCol

                Flow {
                    id: mrFlow
                    anchors.fill: parent
                    anchors.margins: 5
                    spacing: 6

                    // Single 3D Orbit vs Synchronized 4-Panel (a-d)
                    Row {
                        spacing: -1
                        StudioButton {
                            objectName: "mapperSingle3dBtn"
                            compact: true
                            solidActive: true
                            active: mapperView.viewMode === "single3d"
                            text: qsTr("3D Orbit")
                            tipHeading: qsTr("3D LIVE MAPPER-REEB")
                            tip: qsTr("Orbit the full 3D simplicial Mapper constellation as live tokens stream in and spawn 3D emergent bridge arches.")
                            onClicked: mapperView.viewMode = "single3d"
                        }
                        StudioButton {
                            objectName: "mapperQuadBtn"
                            compact: true
                            solidActive: true
                            active: mapperView.viewMode === "quad"
                            text: qsTr("4-Panel (a–d)")
                            tipHeading: qsTr("SYNCHRONIZED 4-PANEL OVERLAYS")
                            tip: qsTr("Compare Pretrained Weight Density, Live Token Activation, Hidden Non-Token ||ξ⊥||, and Tension Δ side-by-side with synced 3D rotation.")
                            onClicked: mapperView.viewMode = "quad"
                        }
                    }

                    // Overlay coloring (when in Single 3D view)
                    Row {
                        visible: mapperView.viewMode === "single3d"
                        spacing: -1
                        Repeater {
                            model: [
                                { id: "live",   lbl: qsTr("Live"),      head: qsTr("LIVE TOKEN HEAT"),       tip: qsTr("Color 3D clusters by real-time token activation.") },
                                { id: "xi",     lbl: qsTr("Hidden ξ⊥"), head: qsTr("HIDDEN NON-TOKEN MASS"), tip: qsTr("Highlight regions with high out-of-backbone / sub-lexical residual mass ||ξ⊥||.") },
                                { id: "weight", lbl: qsTr("Weight"),    head: qsTr("PRETRAINED DENSITY"),    tip: qsTr("Color clusters by static pretrained concept population.") },
                                { id: "delta",  lbl: qsTr("Δ"),         head: qsTr("TENSION / CURVATURE"),   tip: qsTr("Signed cross-model tension or local cluster angular dispersion.") },
                                { id: "domain", lbl: qsTr("Domain"),    head: qsTr("CONCEPT DOMAINS"),       tip: qsTr("Color each simplicial cluster by its dominant conceptual domain.") }
                            ]
                            StudioButton {
                                required property var modelData
                                compact: true
                                solidActive: true
                                active: mapperView.colorMode === modelData.id
                                text: modelData.lbl
                                tipHeading: modelData.head
                                tip: modelData.tip
                                onClicked: mapperView.colorMode = modelData.id
                            }
                        }
                    }

                    // Layer & visual toggles
                    Row {
                        spacing: 4
                        StudioButton {
                            compact: true
                            active: mapperView.showEmergentBridges
                            accent: "#E879F9"
                            text: qsTr("Bridges")
                            tipHeading: qsTr("EMERGENT 3D BRIDGES")
                            tip: qsTr("Show glowing 3D emergent nodes & curved topological handles rising above the pretrained web.")
                            onClicked: mapperView.showEmergentBridges = !mapperView.showEmergentBridges
                        }
                        StudioButton {
                            compact: true
                            active: mapperView.showThoughtComet
                            accent: theme.amber
                            text: qsTr("Comet")
                            tipHeading: qsTr("LIVE THOUGHT COMET")
                            tip: qsTr("Render the live token-by-token trajectory streaking across the 3D Mapper graph.")
                            onClicked: mapperView.showThoughtComet = !mapperView.showThoughtComet
                        }
                        StudioButton {
                            compact: true
                            active: mapperView.showLabels
                            text: qsTr("Labels")
                            onClicked: mapperView.showLabels = !mapperView.showLabels
                        }
                        StudioButton {
                            compact: true
                            active: mapperView.autoSpin
                            text: qsTr("Spin")
                            onClicked: mapperView.autoSpin = !mapperView.autoSpin
                        }
                    }

                    // Camera presets
                    Row {
                        spacing: -1
                        StudioButton {
                            compact: true
                            text: qsTr("Iso")
                            onClicked: mapperView.setCameraPreset("isometric")
                        }
                        StudioButton {
                            compact: true
                            text: qsTr("Side ξ")
                            tipHeading: qsTr("SIDE EMERGENCE VIEW")
                            tip: qsTr("Horizon camera preset highlighting emergent 3D bridge arches rising above the pretrained plane.")
                            onClicked: mapperView.setCameraPreset("side_emergence")
                        }
                        StudioButton {
                            compact: true
                            text: qsTr("Top")
                            onClicked: mapperView.setCameraPreset("top")
                        }
                    }

                    // Async Concept Scan labeling of emergent 3D bridges
                    StudioButton {
                        objectName: "mapperSimdLabelBtn"
                        visible: !overlay.multiModel
                        compact: true
                        accent: theme.amber
                        enabled: !mapperView.simdLabelBusy
                        text: mapperView.simdLabelBusy ? qsTr("Labeling...") : qsTr("Label Bridges")
                        tipHeading: qsTr("CONCEPT SCAN · EMERGENT BRIDGES")
                        tip: qsTr("Batch-decode all spawned emergent 3D bridge centroids to label them or confirm zero-token Hidden ξ.")
                        onClicked: mapperView.labelEmergentViaSimd()
                    }

                    // Stage 1: Zero-Corpus Native Weight-Space Concept Atlas Miner
                    StudioButton {
                        objectName: "mapperMineNativeBtn"
                        visible: !overlay.multiModel
                        compact: true
                        accent: theme.emerald
                        active: engine.weightMineBusy
                        enabled: !engine.weightMineBusy && overlay.modelLoaded
                        text: engine.weightMineBusy ? qsTr("Mining…") : qsTr("Mine Native Atlas")
                        tipHeading: qsTr("ZERO-CORPUS NATIVE WEIGHT CONCEPT MINER")
                        tip: qsTr("Replace the 10K Wikipedia map by mining 8,192 model-native concepts directly from MLP & MoE weights and auto-labeling them on GPU.")
                        onClicked: engine.mineNativeWeights(overlay.modelId, 8192, 256)
                    }
                }
            }

            // Bottom floating telemetry bar
            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 8
                height: 24
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.90)
                border.width: 1
                border.color: overlay.borderCol

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    spacing: 10

                    Text {
                        text: mapperView.statusText
                        color: theme.textMuted
                        font.family: "monospace"
                        font.pixelSize: 10
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }

                    Text {
                        visible: mapperView.liveTokenCount > 0
                        text: qsTr("LIVE: %1 tok · %2 bridges (%3 Hidden ξ) · %4 µs/tok")
                                  .arg(mapperView.liveTokenCount)
                                  .arg(mapperView.emergentNodeCount)
                                  .arg(mapperView.hiddenXiNodeCount)
                                  .arg(Math.round(mapperView.lastUpdateUs))
                        color: mapperView.hiddenXiNodeCount > 0 ? "#E879F9" : theme.amber
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                    }
                }
            }
        }

        // ── Right Inspector Rail ─────────────────────────────────────────────────────────────────
        Rectangle {
            visible: overlay.showInspector
            Layout.preferredWidth: 288
            Layout.fillHeight: true
            color: overlay.panelCol
            border.width: 1
            border.color: overlay.borderCol

            ScrollView {
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                contentWidth: availableWidth

                ColumnLayout {
                    width: parent.width
                    spacing: 8

                    // 1. Live Topology & Emergence Summary Card
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: topoCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: topoCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("3D LIVE MAPPER-REEB")
                                    color: overlay.accentCol
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: true
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("β₀=%1 · β₁=%2").arg(mapperView.betti0).arg(mapperView.betti1)
                                    color: theme.amber
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: true
                                }
                            }

                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 6
                                rowSpacing: 4

                                Rectangle {
                                    Layout.fillWidth: true; height: 34; color: overlay.cellCol; border.color: overlay.borderCol; border.width: 1
                                    Column {
                                        anchors.fill: parent; anchors.margins: 4
                                        Text { text: qsTr("CONCEPTS → CLUSTERS"); color: theme.textMuted; font.family: "monospace"; font.pixelSize: 8 }
                                        Text { text: mapperView.conceptCount + " → " + mapperView.clusterCount; color: theme.textPrimary; font.family: "monospace"; font.pixelSize: 11; font.bold: true }
                                    }
                                }
                                Rectangle {
                                    Layout.fillWidth: true; height: 34; color: overlay.cellCol; border.color: overlay.borderCol; border.width: 1
                                    Column {
                                        anchors.fill: parent; anchors.margins: 4
                                        Text { text: qsTr("EMERGENT / HIDDEN ξ"); color: theme.textMuted; font.family: "monospace"; font.pixelSize: 8 }
                                        Text {
                                            text: mapperView.emergentNodeCount + " (" + mapperView.hiddenXiNodeCount + " ξ)"
                                            color: mapperView.hiddenXiNodeCount > 0 ? "#E879F9" : theme.emerald
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        }
                                    }
                                }
                            }

                            // Live Hidden ξ⊥ & Persistence Meter
                            Column {
                                Layout.fillWidth: true
                                spacing: 3
                                RowLayout {
                                    width: parent.width
                                    Text { text: qsTr("LIVE HIDDEN ||ξ⊥||"); color: "#E879F9"; font.family: "monospace"; font.pixelSize: 9 }
                                    Item { Layout.fillWidth: true }
                                    Text { text: Math.round(mapperView.liveHiddenXiScore * 100) + "%"; color: "#E879F9"; font.family: "monospace"; font.pixelSize: 9; font.bold: true }
                                }
                                Rectangle {
                                    width: parent.width; height: 5; color: theme.well; border.color: overlay.borderCol; border.width: 1
                                    Rectangle {
                                        width: parent.width * Math.max(0, Math.min(1, mapperView.liveHiddenXiScore))
                                        height: parent.height
                                        color: "#E879F9"
                                    }
                                }
                                RowLayout {
                                    width: parent.width
                                    Text { text: qsTr("TEMPORAL PERSISTENCE"); color: theme.cyan; font.family: "monospace"; font.pixelSize: 9 }
                                    Item { Layout.fillWidth: true }
                                    Text { text: Math.round(mapperView.livePersistence * 100) + "%"; color: theme.cyan; font.family: "monospace"; font.pixelSize: 9; font.bold: true }
                                }
                                Rectangle {
                                    width: parent.width; height: 5; color: theme.well; border.color: overlay.borderCol; border.width: 1
                                    Rectangle {
                                        width: parent.width * Math.max(0, Math.min(1, mapperView.livePersistence))
                                        height: parent.height
                                        color: theme.cyan
                                    }
                                }
                            }

                            Text {
                                visible: mapperView.simdStatus.length > 0
                                Layout.fillWidth: true
                                text: mapperView.simdStatus
                                color: theme.amber
                                font.family: "monospace"
                                font.pixelSize: 9
                                wrapMode: Text.WordWrap
                            }
                        }
                    }

                    // 2. Selected Cluster / Emergent Bridge Inspector
                    Rectangle {
                        id: selCard
                        readonly property var sel: mapperView.selectedCluster
                        visible: Boolean(selCard.sel && selCard.sel.valid)
                        Layout.fillWidth: true
                        implicitHeight: selCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: selCard.sel && selCard.sel.isHiddenXi ? "#E879F9" : overlay.borderCol

                        ColumnLayout {
                            id: selCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: (selCard.sel && selCard.sel.isEmergent)
                                              ? (selCard.sel.isHiddenXi ? qsTr("HIDDEN SUB-LEXICAL ξ") : qsTr("EMERGENT 3D BRIDGE"))
                                              : qsTr("SELECTED SIMPLICIAL CLUSTER")
                                    color: (selCard.sel && selCard.sel.isHiddenXi) ? "#E879F9" : theme.amber
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: (selCard.sel && selCard.sel.isEmergent)
                                              ? qsTr("%1 hits").arg(selCard.sel.population || 0)
                                              : qsTr("%1 pts").arg(selCard.sel ? (selCard.sel.population || 0) : 0)
                                    color: theme.textMuted
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: selCard.sel ? String(selCard.sel.label || "") : ""
                                color: theme.textPrimary
                                font.family: "monospace"
                                font.pixelSize: 12
                                font.bold: true
                                wrapMode: Text.WordWrap
                            }

                            Text {
                                Layout.fillWidth: true
                                text: selCard.sel ? (String(selCard.sel.domain || "") + " · Hidden ξ⊥ " +
                                             Math.round((selCard.sel.hiddenXi || 0) * 100) + "% · Vocab " +
                                             Math.round((selCard.sel.vocabMatch || 0) * 100) + "%") : ""
                                color: theme.textMuted
                                font.family: "monospace"
                                font.pixelSize: 9
                                wrapMode: Text.WordWrap
                            }

                            // Token vs Hidden ξ split bar
                            Row {
                                id: splitBarRow
                                Layout.fillWidth: true
                                height: 6
                                Rectangle {
                                    id: vocabBar
                                    width: splitBarRow.width * Math.max(0.04, Math.min(0.96, (selCard.sel ? Number(selCard.sel.vocabMatch || 0.5) : 0.5)))
                                    height: 6
                                    color: theme.cyan
                                }
                                Rectangle {
                                    width: Math.max(0, splitBarRow.width - vocabBar.width)
                                    height: 6
                                    color: "#E879F9"
                                }
                            }

                            // Bridged flares (for emergent) or Member concepts (for pretrained)
                            Text {
                                visible: Boolean(selCard.sel && selCard.sel.isEmergent && selCard.sel.bridgedFlares && selCard.sel.bridgedFlares.length > 0)
                                Layout.fillWidth: true
                                text: qsTr("Bridges: ") + (selCard.sel && selCard.sel.bridgedFlares ? selCard.sel.bridgedFlares.join(" ↔ ") : "")
                                color: theme.emerald
                                font.family: "monospace"
                                font.pixelSize: 9
                                wrapMode: Text.WordWrap
                            }

                            Text {
                                visible: Boolean(selCard.sel && !selCard.sel.isEmergent && selCard.sel.memberNames && selCard.sel.memberNames.length > 0)
                                Layout.fillWidth: true
                                text: qsTr("Members: ") + (selCard.sel && selCard.sel.memberNames ? selCard.sel.memberNames.join(" · ") : "")
                                color: theme.textMuted
                                font.family: "monospace"
                                font.pixelSize: 9
                                wrapMode: Text.WordWrap
                            }

                            // SIMD Super-SelfIE decoded tokens on emergent bridge
                            Repeater {
                                model: (selCard.sel && selCard.sel.simdTokens) ? selCard.sel.simdTokens : []
                                RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Text {
                                        text: String(modelData.text || "")
                                        color: theme.textPrimary
                                        font.family: "monospace"
                                        font.pixelSize: 10
                                        Layout.preferredWidth: 110
                                        elide: Text.ElideRight
                                    }
                                    Rectangle {
                                        Layout.fillWidth: true; height: 5; color: theme.well
                                        Rectangle {
                                            width: parent.width * Math.max(0.03, Math.min(1, Number(modelData.prob || 0)))
                                            height: parent.height
                                            color: theme.amber
                                        }
                                    }
                                    Text {
                                        text: Math.round(Number(modelData.prob || 0) * 100) + "%"
                                        color: theme.textMuted
                                        font.family: "monospace"
                                        font.pixelSize: 9
                                    }
                                }
                            }

                            StudioButton {
                                visible: Boolean(selCard.sel && Number(selCard.sel.representativeConceptId) >= 0)
                                Layout.fillWidth: true
                                compact: true
                                accent: theme.cyan
                                text: qsTr("Open Cluster Focal Brane →")
                                tipHeading: qsTr("SINGLE-CONCEPT AUTOBRANE")
                                tip: qsTr("Jump to Concept mode centered on this cluster's representative concept.")
                                onClicked: overlay.focusConceptRequested(Number(selCard.sel.representativeConceptId))
                            }
                        }
                    }

                    // 3. Cover & Emergence Controls
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: ctrlCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: ctrlCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5

                            Text {
                                text: qsTr("MAPPER NERVE COVER")
                                color: theme.textMuted
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Bins"); color: theme.textMuted; font.family: "monospace"; font.pixelSize: 10 }
                                Slider {
                                    Layout.fillWidth: true
                                    from: 8; to: 32; stepSize: 1
                                    value: mapperView.coverBins
                                    onMoved: mapperView.coverBins = Math.round(value)
                                }
                                Text { text: mapperView.coverBins; color: theme.textPrimary; font.family: "monospace"; font.pixelSize: 10 }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Overlap"); color: theme.textMuted; font.family: "monospace"; font.pixelSize: 10 }
                                Slider {
                                    Layout.fillWidth: true
                                    from: 25; to: 55; stepSize: 1
                                    value: mapperView.coverOverlap
                                    onMoved: mapperView.coverOverlap = Math.round(value)
                                }
                                Text { text: mapperView.coverOverlap + "%"; color: theme.textPrimary; font.family: "monospace"; font.pixelSize: 10 }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    active: mapperView.autoLabelEmergent
                                    text: qsTr("Auto-Label ξ")
                                    onClicked: mapperView.autoLabelEmergent = !mapperView.autoLabelEmergent
                                }
                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    text: qsTr("Clear Live")
                                    onClicked: mapperView.clearEmergentState()
                                }
                            }
                        }
                    }

                    // 4. Live Spawned Emergent Bridges List
                    Rectangle {
                        visible: mapperView.emergentBridges.length > 0
                        Layout.fillWidth: true
                        implicitHeight: emCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: emCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4

                            Text {
                                text: qsTr("LIVE EMERGENT 3D BRIDGES (%1)").arg(mapperView.emergentNodeCount)
                                color: "#E879F9"
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                            }

                            Repeater {
                                model: mapperView.emergentBridges
                                Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    height: 30
                                    color: overlay.cellCol
                                    border.width: 1
                                    border.color: modelData.isHiddenXi ? "#E879F9" : theme.emerald

                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 6
                                        anchors.rightMargin: 6
                                        Text {
                                            text: String(modelData.label || "")
                                            color: modelData.isHiddenXi ? "#E879F9" : theme.textPrimary
                                            font.family: "monospace"
                                            font.pixelSize: 10
                                            font.bold: true
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                        }
                                        Text {
                                            text: qsTr("ξ %1% · %2×").arg(Math.round(Number(modelData.hiddenXi || 0) * 100)).arg(modelData.hits)
                                            color: theme.textMuted
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                        }
                                    }

                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: mapperView.selectCluster(Number(modelData.id), true)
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

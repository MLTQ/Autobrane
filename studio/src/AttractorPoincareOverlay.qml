import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Coupled Side-by-Side Visualizer:
//   LEFT  — Attractor Phase Portrait (26x26 tangent-plane flow field, Hidden-xi / FTLE stability
//           heatmap, RK4 streamlines, basin wells, live trajectory, directional flux integrals)
//   RIGHT — Flux-Weighted Poincare Hyperbolic Disk (Mobius-centered on current focal concept;
//           geodesic edge weight & direction driven directly by integrated attractor flux)
Rectangle {
    id: overlay
    required property var surface
    property string modelId: ""
    property bool showInspector: true
    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property bool modelLoaded: false

    signal focusConceptRequested(int conceptId)

    color: theme.well

    function focusConceptById(cid) {
        if (cid >= 0) attractorView.focusConcept(cid, false)
    }

    onVisibleChanged: {
        if (visible) {
            if (!attractorView.built) attractorView.refreshFromSource()
            else attractorView.syncLiveFromSource()
        } else {
            attractorView.autoSwim = false
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Main Coupled Side-by-Side Viewport ───────────────────────────────────────────────────
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true

            AttractorPoincareItem {
                id: attractorView
                objectName: "autobraneAttractorPoincare"
                anchors.fill: parent
                source: overlay.surface
                apiBaseUrl: (overlay.surface && overlay.surface.apiBaseUrl) ? overlay.surface.apiBaseUrl : "http://127.0.0.1:8010"
                modelKey: overlay.modelId
                modelLoaded: overlay.modelLoaded
                accentColor: overlay.accentCol
                bgColor: theme.well
                onOpenInConceptBraneRequested: function(cid) {
                    overlay.focusConceptRequested(cid)
                }
            }

            // Floating Top Architectural Control Bar (0px corners, no emojis)
            Rectangle {
                id: apToolbar
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: 8
                height: apFlow.implicitHeight + 8
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.94)
                border.width: 1
                border.color: overlay.borderCol

                Flow {
                    id: apFlow
                    anchors.fill: parent
                    anchors.margins: 4
                    spacing: 6

                    // 3D Perspective Swim vs 2D Flat Plane
                    Row {
                        spacing: -1
                        StudioButton {
                            objectName: "attractorView3dBtn"
                            compact: true
                            solidActive: true
                            active: attractorView.view3D
                            text: qsTr("3D")
                            tipHeading: qsTr("3D SWIMMING FLOW SPACE")
                            tip: qsTr("Parallel-transported 3D tangent frame (e1, e2, e3) with perspective depth parallax, contiguous 3D flow ribbons, and drag-to-orbit camera.")
                            onClicked: attractorView.view3D = true
                        }
                        StudioButton {
                            objectName: "attractorView2dBtn"
                            compact: true
                            solidActive: true
                            active: !attractorView.view3D
                            text: qsTr("2D")
                            tipHeading: qsTr("2D FLAT PHASE PORTRAIT")
                            tip: qsTr("Top-down orthographic 2D phase portrait.")
                            onClicked: attractorView.view3D = false
                        }
                    }

                    // Autonomous Flow-Surfing ("Swim") through consecutive attractor basins
                    StudioButton {
                        objectName: "attractorAutoSwimBtn"
                        compact: true
                        active: attractorView.autoSwim
                        accent: theme.cyan
                        text: attractorView.autoSwim ? qsTr("Swimming") : qsTr("Swim")
                        tipHeading: qsTr("CONTINUOUS 3D FLOW SWIM")
                        tip: qsTr("Autonomously swim through the model's attractor currents from concept to concept via continuous geodesic parallel transport and synchronized Mobius Poincare glides.")
                        onClicked: attractorView.autoSwim = !attractorView.autoSwim
                    }

                    // Attractor Horizon Zoom (Zoom In / Current Scale / Zoom Out to Macro Archipelago)
                    Row {
                        spacing: -1
                        StudioButton {
                            objectName: "attractorZoomInBtn"
                            compact: true
                            text: qsTr("−")
                            tipHeading: qsTr("ZOOM IN (LOCAL BASIN)")
                            tip: qsTr("Narrow the attractor horizon to inspect fine local currents around the centered concept (or scroll up in the left pane).")
                            onClicked: attractorView.fieldZoom = Math.max(0.55, attractorView.fieldZoom / 1.25)
                        }
                        StudioButton {
                            objectName: "attractorZoomResetBtn"
                            compact: true
                            text: attractorView.fieldZoom.toFixed(1) + "×"
                            tipHeading: qsTr("ATTRACTOR HORIZON SCALE")
                            tip: qsTr("Click to reset attractor horizon to 1.8× macro view. Scroll wheel in the left pane to zoom continuously from 0.6× to 4.0×.")
                            onClicked: attractorView.fieldZoom = 1.85
                        }
                        StudioButton {
                            objectName: "attractorZoomOutBtn"
                            compact: true
                            text: qsTr("+")
                            tipHeading: qsTr("ZOOM OUT (MACRO ARCHIPELAGO)")
                            tip: qsTr("Widen the attractor horizon to reveal competing macro-concept basins, saddles, and global flow rivers across the manifold (or scroll down in the left pane).")
                            onClicked: attractorView.fieldZoom = Math.min(4.0, attractorView.fieldZoom * 1.25)
                        }
                    }

                    // Field Heatmap Mode: Hidden xi Detector | FTLE + Basins | Flux Only
                    Row {
                        spacing: -1
                        StudioButton {
                            objectName: "attractorModeXi"
                            compact: true
                            solidActive: true
                            active: attractorView.fieldMode === "xi"
                            text: qsTr("Hidden ξ")
                            tipHeading: qsTr("HIDDEN ξ DETECTOR")
                            tip: qsTr("Highlight regions where flow converges (-div v > 0) away from existing dictionary nodes: E(x) = Stability(-div v) * (1 - MaxVocabCos).")
                            onClicked: attractorView.fieldMode = "xi"
                        }
                        StudioButton {
                            objectName: "attractorModeFtle"
                            compact: true
                            solidActive: true
                            active: attractorView.fieldMode === "ftle"
                            text: qsTr("FTLE + Basins")
                            tipHeading: qsTr("FTLE SEPARATRICES & BASIN WELLS")
                            tip: qsTr("Show Finite-Time Lyapunov Exponent ridges (separatrix boundaries in amber) over convergent basin wells (emerald).")
                            onClicked: attractorView.fieldMode = "ftle"
                        }
                        StudioButton {
                            objectName: "attractorModeFlux"
                            compact: true
                            solidActive: true
                            active: attractorView.fieldMode === "flux"
                            text: qsTr("Flux Speed")
                            tipHeading: qsTr("FLOW SPEED MAGNITUDE")
                            tip: qsTr("Color the 26x26 phase portrait purely by drift speed |v(x, y)|.")
                            onClicked: attractorView.fieldMode = "flux"
                        }
                    }

                    // Real GPU Nonlinear Transformer Flow Field Probe (/v1/autobrane/flow_field)
                    StudioButton {
                        objectName: "attractorProbeGpuBtn"
                        compact: true
                        solidActive: attractorView.hasRealGpuFlow
                        active: attractorView.hasRealGpuFlow || attractorView.gpuFlowBusy
                        accent: attractorView.gpuFlowBusy ? theme.amber : theme.emerald
                        enabled: overlay.modelLoaded && !attractorView.gpuFlowBusy
                        text: attractorView.gpuFlowBusy
                              ? qsTr("Probing…")
                              : (attractorView.hasRealGpuFlow ? qsTr("GPU Live") : qsTr("Probe GPU"))
                        tipHeading: qsTr("REAL GPU NONLINEAR FLOW FIELD")
                        tip: qsTr("Run a 7x7 grid of real patched forward passes through the model's nonlinear transformer blocks (RMSNorm + Attention + MoE/MLP) to measure exact scale-matched pullback flow, bifurcations (div > 0), and full-dimensional Cauchy-Green FTLE separatrices.")
                        onClicked: attractorView.runRealGpuFlowProbe()
                    }

                    // Context Flow vs Weight-Only (Ablate Context)
                    StudioButton {
                        objectName: "attractorCtxBtn"
                        compact: true
                        active: attractorView.useLiveContext && attractorView.hasLiveContext
                        accent: theme.amber
                        text: attractorView.useLiveContext
                              ? (attractorView.hasLiveContext ? qsTr("Live Ctx") : qsTr("Weight Flow"))
                              : qsTr("Ablate Ctx")
                        tipHeading: qsTr("LIVE CONTEXT VS WEIGHT-ONLY FLOW")
                        tip: qsTr("Toggle empirical live token-to-token transitions in the vector field. Disable to ablate context and view pure cross-layer weight flow.")
                        onClicked: attractorView.useLiveContext = !attractorView.useLiveContext
                    }

                    StudioButton {
                        objectName: "attractorFollowBtn"
                        compact: true
                        active: attractorView.followLive
                        accent: theme.emerald
                        text: qsTr("Follow Live")
                        tipHeading: qsTr("FOLLOW LIVE THOUGHT")
                        tip: qsTr("Automatically Mobius-center the Poincare Disk and Attractor Phase Portrait on the active peak concept as tokens stream or scrub.")
                        onClicked: attractorView.followLive = !attractorView.followLive
                    }

                    // Geometry Toggles
                    Row {
                        spacing: -1
                        StudioButton {
                            compact: true
                            active: attractorView.showStreamlines
                            text: qsTr("Streams")
                            tipHeading: qsTr("RK4 STREAMLINES")
                            tip: qsTr("Show forward (green/violet) and backward (amber) RK4 integrated streamlines.")
                            onClicked: attractorView.showStreamlines = !attractorView.showStreamlines
                        }
                        StudioButton {
                            compact: true
                            active: attractorView.showArrows
                            text: qsTr("Quiver")
                            tipHeading: qsTr("VECTOR QUIVER")
                            tip: qsTr("Show 2D tangent-plane flow field arrows.")
                            onClicked: attractorView.showArrows = !attractorView.showArrows
                        }
                        StudioButton {
                            compact: true
                            active: attractorView.showDiskGeodesics
                            text: qsTr("Web")
                            tipHeading: qsTr("CROSS-CONCEPT GEODESICS")
                            tip: qsTr("Show orthogonal hyperbolic geodesics connecting coupled neighbor concepts on the Poincare Disk.")
                            onClicked: attractorView.showDiskGeodesics = !attractorView.showDiskGeodesics
                        }
                        StudioButton {
                            compact: true
                            active: attractorView.showLabels
                            text: qsTr("Labels")
                            tipHeading: qsTr("BASIN & NODE LABELS")
                            tip: qsTr("Toggle concept labels on both the Phase Portrait and Poincare Disk.")
                            onClicked: attractorView.showLabels = !attractorView.showLabels
                        }
                    }

                    StudioButton {
                        objectName: "attractorBackBtn"
                        compact: true
                        enabled: attractorView.canGoBack
                        text: qsTr("← Back")
                        tipHeading: qsTr("PREVIOUS FOCAL CONCEPT")
                        tip: qsTr("Return to the previously centered concept (also right-click anywhere).")
                        onClicked: attractorView.goBack()
                    }
                }
            }

            // Bottom Hover / Status Readout Strip
            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 8
                anchors.bottomMargin: 2
                height: 20
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.90)
                border.width: 1
                border.color: overlay.borderCol

                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    font.family: "monospace"
                    font.pixelSize: 10
                    color: attractorView.hoverText.length > 0 ? theme.textPrimary : theme.textMuted
                    text: attractorView.hoverText.length > 0 ? attractorView.hoverText : attractorView.statusText
                }
            }
        }

        // ── Right Flux & Attractor Inspector Rail ────────────────────────────────────────────────
        Rectangle {
            visible: overlay.showInspector
            Layout.preferredWidth: overlay.width < 1180 ? 270 : 306
            Layout.fillHeight: true
            color: overlay.panelCol

            Rectangle {
                anchors.left: parent.left
                width: 1
                height: parent.height
                color: overlay.borderCol
            }

            Flickable {
                anchors.fill: parent
                clip: true
                contentWidth: width
                contentHeight: railCol.implicitHeight + 20
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}

                ColumnLayout {
                    id: railCol
                    x: 10; y: 10
                    width: parent.width - 20
                    spacing: 10

                    // 1. Centered Concept Card
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: focalCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: theme.borderStrong

                        ColumnLayout {
                            id: focalCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("CENTERED ON POINCARÉ DISK")
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: theme.textMuted
                                    Layout.fillWidth: true
                                }
                                Text {
                                    text: attractorView.activeLayerFlowLabel
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    color: overlay.accentCol
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: attractorView.focalConceptName.length > 0 ? attractorView.focalConceptName : qsTr("—")
                                font.family: "monospace"
                                font.pixelSize: 13
                                font.bold: true
                                color: theme.textPrimary
                                wrapMode: Text.Wrap
                            }

                            Text {
                                Layout.fillWidth: true
                                text: attractorView.focalConceptDomain
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: attractorView.focalConceptColor
                                elide: Text.ElideRight
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Layout.topMargin: 2

                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    text: qsTr("Open Focal Brane →")
                                    enabled: attractorView.focalConceptId >= 0
                                    onClicked: overlay.focusConceptRequested(attractorView.focalConceptId)
                                }
                                StudioButton {
                                    compact: true
                                    text: qsTr("Live")
                                    tipHeading: qsTr("CENTER ON LIVE THOUGHT")
                                    tip: qsTr("Jump the Poincare Disk center to the active live flight peak concept.")
                                    onClicked: attractorView.focusLiveThought()
                                }
                            }

                            // Real GPU Physics Provenance Readout
                            Rectangle {
                                Layout.fillWidth: true
                                Layout.topMargin: 3
                                implicitHeight: gpuCol.implicitHeight + 8
                                color: overlay.groundCol
                                border.width: 1
                                border.color: attractorView.hasRealGpuFlow
                                              ? theme.emerald
                                              : (attractorView.gpuFlowBusy ? theme.amber : overlay.borderCol)

                                ColumnLayout {
                                    id: gpuCol
                                    anchors.fill: parent
                                    anchors.margins: 4
                                    spacing: 2

                                    Text {
                                        Layout.fillWidth: true
                                        text: attractorView.gpuFlowSummary.length > 0
                                              ? attractorView.gpuFlowSummary
                                              : (overlay.modelLoaded
                                                 ? qsTr("LINEAR PREVIEW · CLICK PROBE GPU")
                                                 : qsTr("LINEAR PREVIEW · LOAD MODEL FOR GPU"))
                                        font.family: "monospace"
                                        font.pixelSize: 8
                                        font.bold: attractorView.hasRealGpuFlow
                                        color: attractorView.hasRealGpuFlow
                                               ? theme.emerald
                                               : (attractorView.gpuFlowBusy ? theme.amber : theme.textMuted)
                                        wrapMode: Text.Wrap
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true
                                        visible: attractorView.built
                                        Text {
                                            Layout.fillWidth: true
                                            text: qsTr("div [%1 .. %2]")
                                                  .arg(attractorView.minDivergence.toFixed(2))
                                                  .arg(attractorView.maxDivergence.toFixed(2))
                                            font.family: "monospace"
                                            font.pixelSize: 8
                                            color: attractorView.maxDivergence > 0.05 ? theme.emerald : theme.textMuted
                                        }
                                        Text {
                                            text: qsTr("FTLE Δ%1").arg(attractorView.maxFtleRidge.toFixed(2))
                                            font.family: "monospace"
                                            font.pixelSize: 8
                                            color: theme.amber
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2. Quick Concept Search (Jump & Mobius-center)
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4

                        Rectangle {
                            Layout.fillWidth: true
                            height: 26
                            color: overlay.groundCol
                            border.width: 1
                            border.color: searchBox.activeFocus ? overlay.accentCol : overlay.borderCol

                            TextInput {
                                id: searchBox
                                anchors.fill: parent
                                anchors.leftMargin: 7
                                anchors.rightMargin: 24
                                verticalAlignment: TextInput.AlignVCenter
                                font.family: "monospace"
                                font.pixelSize: 11
                                color: theme.textPrimary
                                selectionColor: overlay.accentCol
                                text: attractorView.searchQuery
                                onTextChanged: attractorView.searchQuery = text
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.left: parent.left
                                anchors.leftMargin: 7
                                visible: searchBox.text.length === 0
                                text: qsTr("Search concept to Möbius-center…")
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: theme.textMuted
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.right: parent.right
                                anchors.rightMargin: 7
                                visible: searchBox.text.length > 0
                                text: "×"
                                font.family: "monospace"
                                font.pixelSize: 12
                                color: theme.textMuted
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: attractorView.clearSearch()
                                }
                            }
                        }

                        Repeater {
                            model: attractorView.searchResults
                            delegate: Rectangle {
                                required property var modelData
                                Layout.fillWidth: true
                                height: 22
                                color: srMa.containsMouse ? overlay.cellCol : overlay.groundCol
                                border.width: 1
                                border.color: overlay.borderCol

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 6
                                    anchors.rightMargin: 6
                                    spacing: 6
                                    Rectangle { width: 6; height: 6; color: String(modelData.color || overlay.accentCol) }
                                    Text {
                                        Layout.fillWidth: true
                                        text: String(modelData.name || "")
                                        font.family: "monospace"
                                        font.pixelSize: 10
                                        color: theme.textPrimary
                                        elide: Text.ElideRight
                                    }
                                }
                                MouseArea {
                                    id: srMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        attractorView.focusConcept(Number(modelData.id), true)
                                        attractorView.clearSearch()
                                    }
                                }
                            }
                        }
                    }

                    // 3. Coupled Flux Telemetry Strip
                    GridLayout {
                        Layout.fillWidth: true
                        columns: 2
                        rowSpacing: 4
                        columnSpacing: 4

                        Rectangle {
                            Layout.fillWidth: true; height: 38
                            color: overlay.cellCol; border.width: 1; border.color: overlay.borderCol
                            Column {
                                anchors.centerIn: parent; spacing: 1
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: qsTr("OUT FLUX (NEXT)")
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: attractorView.totalOutgoingFlux.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.emerald
                                }
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 38
                            color: overlay.cellCol; border.width: 1; border.color: overlay.borderCol
                            Column {
                                anchors.centerIn: parent; spacing: 1
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: qsTr("IN FLUX (SOURCE)")
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: attractorView.totalIncomingFlux.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.amber
                                }
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 38
                            color: overlay.cellCol; border.width: 1; border.color: overlay.borderCol
                            Column {
                                anchors.centerIn: parent; spacing: 1
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: qsTr("STABILITY (−∇·v)")
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: (attractorView.centerConvergence >= 0 ? "+" : "") + attractorView.centerConvergence.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                    color: attractorView.centerConvergence >= 0 ? theme.emerald : theme.crimson
                                }
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 38
                            color: overlay.cellCol; border.width: 1; border.color: overlay.borderCol
                            Column {
                                anchors.centerIn: parent; spacing: 1
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: qsTr("PEAK HIDDEN ξ")
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: Math.round(attractorView.peakHiddenXi * 100) + "%"
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: "#E879F9"
                                }
                            }
                        }
                    }

                    // 4. Outgoing Flux Links (Next Concepts c0 -> cj)
                    Text {
                        text: qsTr("OUTGOING FLUX → NEXT CONCEPTS")
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: theme.emerald
                    }

                    Repeater {
                        model: attractorView.outgoingLinks
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            height: 26
                            color: outMa.containsMouse ? overlay.cellCol : overlay.groundCol
                            border.width: 1
                            border.color: outMa.containsMouse ? theme.emerald : overlay.borderCol

                            Rectangle {
                                anchors.left: parent.left
                                anchors.top: parent.top
                                anchors.bottom: parent.bottom
                                width: Math.max(2, parent.width * Math.min(1.0, Number(modelData.share || 0) * 2.8))
                                color: Qt.rgba(52/255, 211/255, 153/255, 0.16)
                            }
                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 6
                                anchors.rightMargin: 6
                                spacing: 4
                                Text {
                                    Layout.fillWidth: true
                                    text: String(modelData.name || "")
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    color: theme.textPrimary
                                    elide: Text.ElideRight
                                }
                                Text {
                                    text: "Φ " + Number(modelData.flux || 0).toFixed(2)
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: theme.emerald
                                }
                            }
                            MouseArea {
                                id: outMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: attractorView.focusConcept(Number(modelData.id), true)
                            }
                        }
                    }

                    // 5. Incoming Flux Links (Source Concepts ck -> c0)
                    Text {
                        Layout.topMargin: 4
                        text: qsTr("INCOMING FLUX ← SOURCE CONCEPTS")
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: theme.amber
                    }

                    Repeater {
                        model: attractorView.incomingLinks
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            height: 26
                            color: inMa.containsMouse ? overlay.cellCol : overlay.groundCol
                            border.width: 1
                            border.color: inMa.containsMouse ? theme.amber : overlay.borderCol

                            Rectangle {
                                anchors.left: parent.left
                                anchors.top: parent.top
                                anchors.bottom: parent.bottom
                                width: Math.max(2, parent.width * Math.min(1.0, Number(modelData.share || 0) * 2.8))
                                color: Qt.rgba(245/255, 158/255, 11/255, 0.16)
                            }
                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 6
                                anchors.rightMargin: 6
                                spacing: 4
                                Text {
                                    Layout.fillWidth: true
                                    text: String(modelData.name || "")
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    color: theme.textPrimary
                                    elide: Text.ElideRight
                                }
                                Text {
                                    text: "Φ " + Number(modelData.flux || 0).toFixed(2)
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: theme.amber
                                }
                            }
                            MouseArea {
                                id: inMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: attractorView.focusConcept(Number(modelData.id), true)
                            }
                        }
                    }
                }
            }
        }
    }
}

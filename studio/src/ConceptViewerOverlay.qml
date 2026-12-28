import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Native Single-Concept Focal Autobrane (Flat Map <-> 3D Globe 360° tangent-whitened focal brane)
// with Xenobrane Blueprint Fit Residual Coloring (Emerald / Coral / Indigo), Cyan Reference Wireframe,
// Live Atlas-Free Custom Concept Depth Scrubbing, and SIMD Super-SelfIE Extraction.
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

    color: theme.well

    function focusConceptById(cid) {
        if (cid >= 0) conceptView.focusConcept(cid)
    }

    onVisibleChanged: {
        if (visible) {
            conceptView.refreshFromSource()
            if (surface && surface.pinnedConceptId !== undefined && surface.pinnedConceptId >= 0 &&
                !conceptView.usingCustomFocal) {
                conceptView.focusConcept(surface.pinnedConceptId)
            }
        }
    }

    property string simdMode: "simd"  // "simd" (~2ms) | "hybrid" (+Patchscope)

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: Single-Concept Focal Autobrane (Flat Map <-> 3D Globe) ────────────────
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true

            ConceptBraneItem {
                id: conceptView
                objectName: overlay.multiModel ? "xenoConceptBrane" : "autobraneConceptBrane"
                anchors.fill: parent
                source: overlay.surface
                apiBaseUrl: engine.apiBaseUrl
                modelKey: overlay.modelId
                modelLoaded: overlay.modelLoaded
                clickMineMode: overlay.simdMode
                accentColor: overlay.accentCol
                bgColor: theme.well
                onConceptSelected: function(cid) {
                    if (overlay.surface && overlay.surface.pinnedConceptId !== undefined)
                        overlay.surface.pinnedConceptId = cid
                }
            }

            // Top floating control bar matching ~/Code/Xenobrane's focal brane studio
            Rectangle {
                id: cvToolbar
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: 8
                height: cvFlow.implicitHeight + 10
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.92)
                border.width: 1
                border.color: overlay.borderCol

                Flow {
                    id: cvFlow
                    anchors.fill: parent
                    anchors.margins: 5
                    spacing: 6

                    StudioButton {
                        visible: conceptView.canGoBack
                        compact: true
                        text: qsTr("< Back")
                        tipHeading: qsTr("PREVIOUS FOCAL CONCEPT")
                        tip: qsTr("Return to the previously inspected concept's focal Autobrane.")
                        onClicked: conceptView.goBack()
                    }

                    // Flat Map <-> 3D Globe smooth morph
                    Row {
                        spacing: -1
                        StudioButton {
                            objectName: "conceptFlatBtn"
                            compact: true
                            solidActive: true
                            active: !conceptView.wrapGlobe
                            text: qsTr("Flat Brane")
                            tipHeading: qsTr("UNWRAPPED 360° FOCAL BRANE")
                            tip: qsTr("Unwrap the focal concept's tangent neighborhood into a 360° equirectangular relief brane.")
                            onClicked: conceptView.wrapGlobe = false
                        }
                        StudioButton {
                            objectName: "conceptGlobeBtn"
                            compact: true
                            solidActive: true
                            active: conceptView.wrapGlobe
                            text: qsTr("3D Globe")
                            tipHeading: qsTr("3D CONCEPT PLANET")
                            tip: qsTr("Smoothly wrap the focal concept's tangent brane into a 3D spherical planet.")
                            onClicked: conceptView.wrapGlobe = true
                        }
                    }

                    // Color mode: Blueprint Fit (Signed Residual) vs Relief Height
                    Row {
                        visible: conceptView.hasBlueprintRef
                        spacing: -1
                        StudioButton {
                            objectName: "conceptColorResidual"
                            compact: true
                            solidActive: true
                            active: conceptView.colorMode === "residual"
                            text: qsTr("Blueprint Fit")
                            tipHeading: qsTr("PLATONIC RESIDUAL COLORING (Δ = Model − Consensus)")
                            tip: qsTr("Emerald = locked onto consensus · Coral = overshoot/conflation · Indigo = unbuilt valley.")
                            onClicked: conceptView.colorMode = "residual"
                        }
                        StudioButton {
                            objectName: "conceptColorHeight"
                            compact: true
                            solidActive: true
                            active: conceptView.colorMode === "height"
                            text: qsTr("Relief")
                            tipHeading: qsTr("RELIEF HEIGHT COLORING")
                            tip: qsTr("Color the focal brane by excess cosine affinity above median.")
                            onClicked: conceptView.colorMode = "height"
                        }
                    }

                    // Camera Presets
                    Row {
                        spacing: -1
                        StudioButton {
                            compact: true; text: qsTr("3D")
                            onClicked: conceptView.setCameraPreset("panoramic")
                        }
                        StudioButton {
                            compact: true; text: qsTr("Top")
                            onClicked: conceptView.setCameraPreset("top")
                        }
                        StudioButton {
                            compact: true; text: qsTr("Horizon")
                            onClicked: conceptView.setCameraPreset("horizon")
                        }
                    }

                    StudioButton {
                        visible: conceptView.hasBlueprintRef
                        compact: true
                        text: qsTr("Ref Wire")
                        active: conceptView.showRefWire
                        accent: theme.cyan
                        tipHeading: qsTr("CYAN CONSENSUS WIREFRAME")
                        tip: qsTr("Overlay the Xenobrane consensus focal brane as a cyan reference wireframe.")
                        onClicked: conceptView.showRefWire = !conceptView.showRefWire
                    }

                    StudioButton {
                        compact: true
                        text: qsTr("Wire")
                        active: conceptView.showWire
                        onClicked: conceptView.showWire = !conceptView.showWire
                    }

                    StudioButton {
                        compact: true
                        text: qsTr("Labels")
                        active: conceptView.showLabels
                        onClicked: conceptView.showLabels = !conceptView.showLabels
                    }

                    StudioButton {
                        compact: true
                        iconName: "ic_spin"
                        active: conceptView.autoSpin
                        tipHeading: qsTr("AUTO-ORBIT")
                        tip: qsTr("Gently spin the single-concept focal brane.")
                        onClicked: conceptView.autoSpin = !conceptView.autoSpin
                    }

                    // Atlas-Free Concept Scan across every peak on the focal brane
                    StudioButton {
                        objectName: "conceptSimdScanBtn"
                        visible: !overlay.multiModel
                        compact: true
                        primary: conceptView.simdPins.length > 0
                        active: conceptView.simdScanBusy || conceptView.simdPins.length > 0
                        accent: theme.amber
                        enabled: !conceptView.simdScanBusy && engine.connected && overlay.modelLoaded
                        text: conceptView.simdScanBusy
                              ? qsTr("Scanning…")
                              : (overlay.simdMode === "hybrid" ? qsTr("Scan Phrases") : qsTr("Concept Scan"))
                        tipHeading: qsTr("EVERY-PEAK CONCEPT SCAN")
                        tip: qsTr("Detects and labels every prominent surface peak plus surrounding terrain on this focal brane (Fast vocab or Patchscope Phrases).")
                        onClicked: conceptView.runSimdBraneScan(overlay.simdMode, overlay.simdMode === "hybrid" ? 32 : 48)
                    }

                    // Interactive Click-to-Mine anywhere on the focal brane
                    StudioButton {
                        objectName: "conceptClickMineBtn"
                        visible: !overlay.multiModel
                        compact: true
                        solidActive: conceptView.clickToMine
                        active: conceptView.clickToMine
                        accent: theme.cyan
                        enabled: engine.connected && overlay.modelLoaded
                        text: qsTr("Click-to-Mine")
                        tipHeading: qsTr("INTERACTIVE CLICK-TO-MINE")
                        tip: qsTr("Click anywhere on the brane (or Shift+Click anytime) to lift that coordinate and pin a new model-native concept. Double-click any mined pin to enter its focal brane.")
                        onClicked: conceptView.clickToMine = !conceptView.clickToMine
                    }
                }
            }

            // Live Custom Concept Multi-Layer Depth Scrubber
            Rectangle {
                visible: conceptView.hasDepthTrajectory
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: cvBottomBar.top
                anchors.margins: 8
                height: 36
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.94)
                border.width: 1
                border.color: overlay.accentCol

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10; anchors.rightMargin: 10
                    spacing: 8
                    Text {
                        text: qsTr("LAYER DEPTH")
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                        color: overlay.accentCol
                    }
                    StudioSlider {
                        Layout.fillWidth: true
                        from: 0
                        to: Math.max(1, conceptView.depthCount - 1)
                        stepSize: 1
                        value: conceptView.depthIndex
                        onMoved: conceptView.depthIndex = Math.round(value)
                    }
                    Text {
                        text: conceptView.activeDepthLabel
                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                        color: theme.textPrimary
                    }
                }
            }

            // Bottom Hover & Legend Bar
            Rectangle {
                id: cvBottomBar
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 8
                height: 26
                color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.90)
                border.width: 1
                border.color: overlay.borderCol

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8; anchors.rightMargin: 8
                    spacing: 8
                    Text {
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                        font.family: "monospace"; font.pixelSize: 10
                        color: conceptView.hoverText.length > 0 ? theme.textPrimary : theme.textMuted
                        text: conceptView.hoverText.length > 0
                              ? conceptView.hoverText
                              : (conceptView.clickToMine
                                 ? qsTr("Click-to-Mine active · Click anywhere on the brane to extract & pin a new concept · Double-click any mined pin to enter")
                                 : (conceptView.hasBlueprintRef && conceptView.colorMode === "residual"
                                    ? qsTr("Emerald: Locked · Coral: Overshoot · Indigo: Valley · Cyan Wire: Consensus · Shift+Click to mine · Double-click any peak to enter")
                                    : qsTr("Focal row A[c, ·] in tangent-whitened 360° coordinates · Drag to orbit · Shift+Click to mine · Double-click any peak to enter")))
                    }
                    Text {
                        visible: conceptView.simdScanStatus.length > 0
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                        color: theme.amber
                        text: conceptView.simdScanStatus
                    }
                }
            }
        }

        // ── Right Sidebar: Focal Concept Inspector, Custom Probe, Blueprint Residuals & SIMD ────
        Rectangle {
            visible: overlay.showInspector
            Layout.preferredWidth: overlay.width < 1100 ? 270 : 310
            Layout.fillHeight: true
            color: overlay.panelCol
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: overlay.borderCol }

            ScrollView {
                anchors.fill: parent
                clip: true
                contentWidth: availableWidth
                ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

                ColumnLayout {
                    width: parent.width - 16
                    x: 8; y: 8
                    spacing: 10

                    // 1. Focal Concept Header Card
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: focalCol.implicitHeight + 16
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol
                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 3
                            color: conceptView.conceptDomainColor
                        }
                        ColumnLayout {
                            id: focalCol
                            anchors.fill: parent
                            anchors.margins: 8
                            anchors.leftMargin: 11
                            spacing: 4
                            Text {
                                text: conceptView.usingCustomFocal ? qsTr("ATLAS-FREE FOCAL AUTOBRANE") : qsTr("SINGLE-CONCEPT AUTOBRANE")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; font.letterSpacing: 0.8
                                color: conceptView.conceptDomainColor
                            }
                            Text {
                                Layout.fillWidth: true
                                text: conceptView.conceptName || qsTr("—")
                                font.pixelSize: 14; font.bold: true
                                wrapMode: Text.Wrap
                                color: theme.textPrimary
                            }
                            Text {
                                Layout.fillWidth: true
                                text: conceptView.conceptDomain
                                font.family: "monospace"; font.pixelSize: 10
                                color: theme.textMuted
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    text: qsTr("Use Live Thought")
                                    tipHeading: qsTr("LIVE THOUGHT FOCAL AUTOBRANE")
                                    tip: qsTr("Center the focal Autobrane on the active flight's live token/layer residual.")
                                    onClicked: conceptView.focusLiveFlightState()
                                }
                                StudioButton {
                                    compact: true
                                    text: qsTr("Reset")
                                    onClicked: conceptView.resetCamera()
                                }
                            }
                        }
                    }

                    // 1b. Quick Concept Search & Switch
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: atlasSearchCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: atlasSearchCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4
                            Text {
                                text: qsTr("SWITCH FOCAL CONCEPT")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; font.letterSpacing: 0.6
                                color: theme.textMuted
                            }
                            TextField {
                                id: conceptSearchField
                                Layout.fillWidth: true
                                implicitHeight: 26
                                font.pixelSize: 11
                                placeholderText: qsTr("Search focal concept…")
                                onTextChanged: {
                                    if (overlay.surface && overlay.surface.searchQuery !== undefined)
                                        overlay.surface.searchQuery = text
                                }
                            }
                            Repeater {
                                model: (conceptSearchField.text.trim().length > 0 && overlay.surface && overlay.surface.searchResults)
                                       ? overlay.surface.searchResults.slice(0, 6)
                                       : []
                                Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    height: 22
                                    color: srMa.containsMouse ? theme.hover : "transparent"
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 4; anchors.rightMargin: 4
                                        spacing: 6
                                        Rectangle { width: 5; height: 5; color: modelData.color || overlay.accentCol }
                                        Text {
                                            Layout.fillWidth: true
                                            elide: Text.ElideRight
                                            font.pixelSize: 11
                                            color: theme.textPrimary
                                            text: modelData.name || ""
                                        }
                                    }
                                    MouseArea {
                                        id: srMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var cid = (modelData.id !== undefined) ? Number(modelData.id) : Number(modelData.conceptId)
                                            if (!isNaN(cid) && cid >= 0) {
                                                conceptView.focusConcept(cid)
                                                conceptSearchField.text = ""
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2. Atlas-Free Custom Concept Live Probe (Autobrane tab)
                    Rectangle {
                        visible: !overlay.multiModel
                        Layout.fillWidth: true
                        implicitHeight: customProbeCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: customProbeCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5
                            Text {
                                text: qsTr("PROBE ANY CONCEPT (NO 10K MAP)")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; font.letterSpacing: 0.6
                                color: theme.textMuted
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                TextField {
                                    id: customProbeInput
                                    Layout.fillWidth: true
                                    implicitHeight: 26
                                    font.pixelSize: 11
                                    placeholderText: qsTr("Type any concept or phrase…")
                                    onAccepted: conceptView.probeCustomConcept(text)
                                }
                                StudioButton {
                                    compact: true
                                    primary: true
                                    accent: overlay.accentCol
                                    enabled: !conceptView.extractBusy && engine.connected && overlay.modelLoaded && customProbeInput.text.trim().length > 0
                                    text: conceptView.extractBusy ? qsTr("…") : qsTr("Probe")
                                    onClicked: conceptView.probeCustomConcept(customProbeInput.text)
                                }
                            }
                        }
                    }

                    // 3. Xenobrane Model vs Consensus Blueprint Switcher
                    Rectangle {
                        visible: conceptView.availableCompareModels.length > 0
                        Layout.fillWidth: true
                        implicitHeight: cmpCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: cmpCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 5
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("SUBJECT BRANE VS CONSENSUS")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: theme.textMuted
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    visible: conceptView.metrics.mnn25Pct !== undefined
                                    text: qsTr("MNN25 %1%").arg(conceptView.metrics.mnn25Pct)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.emerald
                                }
                            }
                            Flow {
                                Layout.fillWidth: true
                                spacing: 4
                                StudioButton {
                                    compact: true
                                    text: qsTr("Consensus")
                                    active: conceptView.compareModelId === ""
                                    onClicked: conceptView.compareModelId = ""
                                }
                                Repeater {
                                    model: conceptView.availableCompareModels
                                    StudioButton {
                                        required property var modelData
                                        compact: true
                                        text: modelData.name
                                        active: conceptView.compareModelId === modelData.id
                                        accent: modelData.color
                                        onClicked: conceptView.compareModelId = modelData.id
                                    }
                                }
                            }
                        }
                    }

                    // 4. Focal Brane Optics & Metrics
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: metCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: metCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("FOCAL BRANE OPTICS")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; font.letterSpacing: 0.6
                                    color: theme.textMuted
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("Bin %1°").arg(Math.round(conceptView.binSizeDeg))
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: theme.textPrimary
                                }
                            }
                            StudioSlider {
                                Layout.fillWidth: true
                                from: 4.0
                                to: 24.0
                                stepSize: 0.5
                                value: conceptView.binSizeDeg
                                onMoved: conceptView.binSizeDeg = value
                            }
                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 8
                                rowSpacing: 4
                                Repeater {
                                    model: {
                                        var m = conceptView.metrics || ({})
                                        var list = [
                                            { k: qsTr("Peak Cos"),   v: String(m.topCos || 0) },
                                            { k: qsTr("Peak Relief"), v: "+" + String(m.peakRelief || 0) }
                                        ]
                                        if (m.residualRmse !== undefined) {
                                            list.push({ k: qsTr("Residual RMSE"), v: String(m.residualRmse) })
                                            list.push({ k: qsTr("MNN@25 Fit"),    v: String(m.mnn25Pct) + "%" })
                                        } else {
                                            list.push({ k: qsTr("Median Cos"), v: String(m.medianCos || 0) })
                                            list.push({ k: qsTr("Mapped Pts"), v: String(m.mappedConcepts || 0) })
                                        }
                                        return list
                                    }
                                    Column {
                                        required property var modelData
                                        Layout.fillWidth: true
                                        Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary }
                                    }
                                }
                            }
                        }
                    }

                    // 5. Coral Overshoots & Indigo Valleys (when Blueprint Ref active)
                    Rectangle {
                        visible: conceptView.hasBlueprintRef && (conceptView.topOvershoots.length > 0 || conceptView.topValleys.length > 0)
                        Layout.fillWidth: true
                        implicitHeight: resCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: resCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4
                            Text {
                                visible: conceptView.topOvershoots.length > 0
                                text: qsTr("CORAL OVERSHOOTS (+Δ)")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: "#F43F5E"
                            }
                            Repeater {
                                model: conceptView.topOvershoots
                                RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Text { Layout.fillWidth: true; elide: Text.ElideRight; font.pixelSize: 11; color: theme.textPrimary; text: modelData.name }
                                    Text { font.family: "monospace"; font.pixelSize: 10; color: "#F43F5E"; text: "+" + Number(modelData.delta).toFixed(3) }
                                }
                            }
                            Text {
                                visible: conceptView.topValleys.length > 0
                                text: qsTr("INDIGO VALLEYS (−Δ)")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: "#818CF8"
                            }
                            Repeater {
                                model: conceptView.topValleys
                                RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Text { Layout.fillWidth: true; elide: Text.ElideRight; font.pixelSize: 11; color: theme.textPrimary; text: modelData.name }
                                    Text { font.family: "monospace"; font.pixelSize: 10; color: "#818CF8"; text: Number(modelData.delta).toFixed(3) }
                                }
                            }
                        }
                    }

                    // 6. Atlas-Free SIMD Super-SelfIE Focal Brane Extractions
                    Rectangle {
                        visible: !overlay.multiModel
                        Layout.fillWidth: true
                        implicitHeight: simdCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: conceptView.simdPins.length > 0 ? theme.amber : overlay.borderCol

                        ColumnLayout {
                            id: simdCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("CONCEPT SCAN")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: theme.amber
                                }
                                Item { Layout.fillWidth: true }
                                Row {
                                    spacing: -1
                                    StudioButton {
                                        compact: true; text: qsTr("Fast")
                                        active: overlay.simdMode === "simd"
                                        accent: theme.amber
                                        onClicked: {
                                            overlay.simdMode = "simd"
                                            if (!conceptView.simdScanBusy && engine.connected && overlay.modelLoaded && conceptView.simdPins.length > 0)
                                                conceptView.runSimdBraneScan("simd", 48)
                                        }
                                    }
                                    StudioButton {
                                        compact: true; text: qsTr("Phrases")
                                        active: overlay.simdMode === "hybrid"
                                        accent: theme.amber
                                        onClicked: {
                                            overlay.simdMode = "hybrid"
                                            if (!conceptView.simdScanBusy && engine.connected && overlay.modelLoaded)
                                                conceptView.runSimdBraneScan("hybrid", 32)
                                        }
                                    }
                                }
                            }
                            Text {
                                Layout.fillWidth: true
                                wrapMode: Text.Wrap
                                font.family: "monospace"; font.pixelSize: 10
                                color: conceptView.simdPins.length > 0 ? theme.textPrimary : theme.textMuted
                                text: conceptView.simdScanStatus.length > 0
                                      ? conceptView.simdScanStatus
                                      : qsTr("Click Concept Scan to extract model-native concepts across this focal concept's tangent brane without relying on the 10K map.")
                            }
                            Flow {
                                visible: conceptView.simdPins.length > 0
                                Layout.fillWidth: true
                                spacing: 4
                                Repeater {
                                    model: conceptView.simdPins
                                    Rectangle {
                                        required property var modelData
                                        height: 20
                                        width: pinTxt.implicitWidth + 10
                                        color: overlay.groundCol
                                        border.width: 1
                                        border.color: modelData.isUserMined ? theme.cyan : theme.amber
                                        Text {
                                            id: pinTxt
                                            anchors.centerIn: parent
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: theme.textPrimary
                                            text: modelData.label
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 7. Top Focal Mountains (click any to jump into its focal brane!)
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: nbrCol.implicitHeight + 14
                        color: overlay.cellCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: nbrCol
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 4
                            Text {
                                text: qsTr("TOP FOCAL PEAKS (CLICK TO ENTER)")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: theme.textMuted
                            }
                            Repeater {
                                model: conceptView.topNeighbors
                                Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    height: 24
                                    color: nbrMa.containsMouse ? theme.hover : "transparent"
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 4; anchors.rightMargin: 4
                                        spacing: 6
                                        Rectangle { width: 6; height: 6; color: modelData.color || overlay.accentCol }
                                        Text {
                                            Layout.fillWidth: true
                                            elide: Text.ElideRight
                                            font.pixelSize: 11
                                            color: theme.textPrimary
                                            text: modelData.name
                                        }
                                        Text {
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: theme.textMuted
                                            text: Number(modelData.cos || 0).toFixed(3)
                                        }
                                    }
                                    MouseArea {
                                        id: nbrMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: conceptView.focusConcept(Number(modelData.id))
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

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Native 3D Thick Brane Observatory (Xeno +y / 256D Verbal Crust 0 / Machinery & Sinks -y)
// Decomposes opaque Out-of-Brane energy into bipolar state-space occupancy above and below
// the brane using native R^H residuals, Living Concept Library atoms, and live sink detection.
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
    signal openAtomsRequested()

    property bool leftDrawerOpen: false
    property string drawerFilter: "all"  // "all" | "above" | "crust" | "below"

    function filteredDrawerNodes() {
        var all = thickView.allNodes || []
        if (drawerFilter === "all") return all
        var out = []
        for (var i = 0; i < all.length; ++i) {
            if (String(all[i].zone || "") === drawerFilter) out.push(all[i])
        }
        return out
    }

    function countDrawerZone(z) {
        var all = thickView.allNodes || []
        var c = 0
        for (var i = 0; i < all.length; ++i) {
            if (String(all[i].zone || "") === z) c++
        }
        return c
    }

    function nodeKindColor(kind) {
        if (kind === "xeno") return colXeno
        if (kind === "opLift") return colOpLift
        if (kind === "denseBulk") return colDense
        if (kind === "damped") return colDamped
        if (kind === "machinery") return colMachinery
        if (kind === "sink") return colSink
        if (kind === "ghost") return colPotemkin
        return colCrust
    }

    color: theme.well

    readonly property color colXeno:      theme.lightMode ? "#4D7C0F" : "#84CC16"
    readonly property color colOpLift:    theme.lightMode ? "#B45309" : "#F59E0B"
    readonly property color colDense:     theme.lightMode ? "#0E7490" : "#22D3EE"
    readonly property color colCrust:     theme.lightMode ? "#7C3AED" : "#A855F7"
    readonly property color colDamped:    theme.lightMode ? "#1D4ED8" : "#3B82F6"
    readonly property color colMachinery: theme.lightMode ? "#475569" : "#64748B"
    readonly property color colSink:      theme.lightMode ? "#4338CA" : "#6366F1"
    readonly property color colPotemkin:  theme.lightMode ? "#BE123C" : "#F43F5E"

    function toneColor(tone) {
        if (tone === "above") return colXeno
        if (tone === "below") return colSink
        if (tone === "potemkin") return colPotemkin
        return colCrust
    }

    onVisibleChanged: {
        if (visible) {
            thickView.refreshFromSource()
            if (engine.connected && overlay.modelId.length > 0) {
                thickView.fetchLibraryDirections()
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Collapsible Left-Hand Drawer: All Mechano / Conceptual / Xeno Representations ────────
        Rectangle {
            id: leftDrawer
            objectName: "thickLeftDrawer"
            visible: overlay.leftDrawerOpen
            Layout.preferredWidth: 264
            Layout.fillHeight: true
            color: overlay.panelCol
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: overlay.borderCol }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: qsTr("SPACE REPRESENTATIONS")
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                        color: theme.textPrimary
                    }
                    Item { Layout.fillWidth: true }
                    StudioButton {
                        compact: true
                        text: "×"
                        onClicked: overlay.leftDrawerOpen = false
                    }
                }

                // Stratum Filter Pills: All | +y Xeno | 0 Concept | -y Mech
                Flow {
                    Layout.fillWidth: true
                    spacing: 4
                    StudioButton {
                        compact: true; solidActive: true
                        active: overlay.drawerFilter === "all"
                        text: qsTr("All (%1)").arg((thickView.allNodes || []).length)
                        onClicked: overlay.drawerFilter = "all"
                    }
                    StudioButton {
                        compact: true; solidActive: true
                        active: overlay.drawerFilter === "above"
                        accent: overlay.colXeno
                        text: qsTr("+y (%1)").arg(overlay.countDrawerZone("above"))
                        onClicked: overlay.drawerFilter = "above"
                    }
                    StudioButton {
                        compact: true; solidActive: true
                        active: overlay.drawerFilter === "crust"
                        accent: overlay.colCrust
                        text: qsTr("0 (%1)").arg(overlay.countDrawerZone("crust"))
                        onClicked: overlay.drawerFilter = "crust"
                    }
                    StudioButton {
                        compact: true; solidActive: true
                        active: overlay.drawerFilter === "below"
                        accent: overlay.colSink
                        text: qsTr("−y (%1)").arg(overlay.countDrawerZone("below"))
                        onClicked: overlay.drawerFilter = "below"
                    }
                }

                Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

                ListView {
                    id: drawerList
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 4
                    model: overlay.filteredDrawerNodes()

                    delegate: Rectangle {
                        required property var modelData
                        readonly property string nid: String(modelData.id || "")
                        readonly property string zn: String(modelData.zone || "crust")
                        readonly property color kCol: overlay.nodeKindColor(String(modelData.kind || "crust"))
                        readonly property bool isSel: thickView.selectedNode && String(thickView.selectedNode.id || "") === nid
                        readonly property bool isHov: rowMa.containsMouse

                        width: ListView.view.width
                        height: rowCol.implicitHeight + 10
                        color: isSel ? Qt.rgba(kCol.r, kCol.g, kCol.b, 0.16)
                                     : (isHov ? overlay.cellCol : overlay.groundCol)
                        border.width: 1
                        border.color: (isSel || isHov) ? kCol : overlay.borderCol

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 3; color: kCol
                        }

                        ColumnLayout {
                            id: rowCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 5; anchors.leftMargin: 8
                            spacing: 2

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: zn === "above" ? "+y XENO" : (zn === "below" ? "−y MECH" : "0 CONCEPT")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: kCol
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: "y=" + (Number(modelData.y || 0) >= 0 ? "+" : "") + Number(modelData.y || 0).toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 8
                                    color: theme.textMuted
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: String(modelData.title || "")
                                elide: Text.ElideRight
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textPrimary
                            }

                            Text {
                                Layout.fillWidth: true
                                text: String(modelData.subtitle || "")
                                elide: Text.ElideRight
                                font.family: "monospace"; font.pixelSize: 8
                                color: theme.textMuted
                            }
                        }

                        MouseArea {
                            id: rowMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onEntered: thickView.hoveredNodeId = nid
                            onExited: if (thickView.hoveredNodeId === nid) thickView.hoveredNodeId = ""
                            onClicked: thickView.selectNodeById(nid)
                            onDoubleClicked: {
                                if (Number(modelData.conceptId || -1) >= 0) {
                                    overlay.focusConceptRequested(Number(modelData.conceptId))
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── Left-Edge Pull-Tab Strip (always reachable to pull open/close the drawer) ────────────
        Rectangle {
            objectName: "thickLeftDrawerHandle"
            Layout.preferredWidth: 20
            Layout.fillHeight: true
            color: handleMa.containsMouse ? overlay.cellCol : overlay.panelCol
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: overlay.borderCol }

            Text {
                anchors.centerIn: parent
                text: overlay.leftDrawerOpen ? "◂" : "▸"
                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                color: handleMa.containsMouse ? theme.textPrimary : theme.textMuted
            }
            MouseArea {
                id: handleMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: overlay.leftDrawerOpen = !overlay.leftDrawerOpen
            }
            HoverHandler { id: handleHov }
            StudioTip {
                visible: handleHov.hovered
                heading: qsTr("REPRESENTATIONS DRAWER")
                text: qsTr("Pull open to browse, filter, and highlight all +y Xeno, 0 Conceptual, and −y Mechano representations in this space.")
            }
        }

        // ── Left / Center: 3D Thick Brane Viewport + Token Flight Strip ──────────────────────────
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            Item {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true

                ThickBraneItem {
                    id: thickView
                    objectName: overlay.multiModel ? "xenoThickBrane" : "autobraneThickBrane"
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
                    id: tbToolbar
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: 8
                    height: tbFlow.implicitHeight + 10
                    color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.92)
                    border.width: 1
                    border.color: overlay.borderCol

                    Flow {
                        id: tbFlow
                        anchors.fill: parent
                        anchors.margins: 5
                        spacing: 6

                        StudioButton {
                            objectName: "thickDrawerToggleBtn"
                            compact: true
                            active: overlay.leftDrawerOpen
                            text: qsTr("Reps (%1)").arg((thickView.allNodes || []).length)
                            tipHeading: qsTr("MECHANO / CONCEPTUAL / XENO DRAWER")
                            tip: qsTr("Pull open the left drawer listing every +y Xeno, 0 Conceptual Crust, and −y Machinery/Sink representation.")
                            onClicked: overlay.leftDrawerOpen = !overlay.leftDrawerOpen
                        }

                        // Flat Slab <-> 3D Planet Cutaway
                        Row {
                            spacing: -1
                            StudioButton {
                                objectName: "thickFlatBtn"
                                compact: true
                                solidActive: true
                                active: !thickView.wrapGlobe
                                text: qsTr("Flat Slab")
                                tipHeading: qsTr("TRANSLUCENT 3-STRATA SLAB")
                                tip: qsTr("Inspect signed occupancy above (+y Xeno/Op) and below (−y Machinery/Sinks) the flat 256D crust.")
                                onClicked: thickView.wrapGlobe = false
                            }
                            StudioButton {
                                objectName: "thickGlobeBtn"
                                compact: true
                                solidActive: true
                                active: thickView.wrapGlobe
                                text: qsTr("3D Planet")
                                tipHeading: qsTr("CUTAWAY ATMOSPHERE + CRUST + MANTLE")
                                tip: qsTr("Wrap into a 3D planet with a xeno atmosphere (r > R0) and machinery mantle (r < R0); use the Cutaway slider to peel open the interior.")
                                onClicked: thickView.wrapGlobe = true
                            }
                        }

                        // Horizontal Coordinate Basis: Co-Firing Crust Peaks vs Intrinsic Bulk PCA (PC1, PC2 of h⊥)
                        Row {
                            spacing: -1
                            StudioButton {
                                objectName: "thickLayoutCrustBtn"
                                compact: true
                                solidActive: true
                                active: thickView.bulkLayout === "crust"
                                text: qsTr("Crust Co-Fire")
                                tipHeading: qsTr("CO-FIRING CRUST ANCHORS (RAW PEAK LON/LAT)")
                                tip: qsTr("Place each token over its instantaneous raw winning crust mountain so +y/−y thickness shows where off-brane energy co-fires on the 256D atlas.")
                                onClicked: thickView.bulkLayout = "crust"
                            }
                            StudioButton {
                                objectName: "thickLayoutBulkBtn"
                                compact: true
                                solidActive: true
                                active: thickView.bulkLayout === "bulk_pca"
                                text: qsTr("Bulk PCA")
                                tipHeading: qsTr("INTRINSIC h⊥ BULK PCA (PC1, PC2)")
                                tip: qsTr("Unfold tokens across the top-2 principal components of their orthogonal residual h⊥ itself — revealing the internal geometry of the high-eRank bulk.")
                                onClicked: thickView.bulkLayout = "bulk_pca"
                            }
                        }

                        // Camera Presets
                        Row {
                            spacing: -1
                            StudioButton { compact: true; text: qsTr("Iso");   onClicked: thickView.setCameraPreset("iso") }
                            StudioButton { compact: true; text: qsTr("Side");  onClicked: thickView.setCameraPreset("side") }
                            StudioButton { compact: true; text: qsTr("Under"); onClicked: thickView.setCameraPreset("under") }
                            StudioButton { compact: true; text: qsTr("Top");   onClicked: thickView.setCameraPreset("top") }
                        }

                        // Strata Visibility Toggles
                        Row {
                            spacing: 4
                            StudioButton {
                                objectName: "thickUpperToggle"
                                compact: true
                                active: thickView.showUpper
                                accent: overlay.colXeno
                                text: qsTr("+y Xeno")
                                tipHeading: qsTr("UPPER BULK (+y)")
                                tip: qsTr("Toggle upper xeno/operational canopy, ξ filaments, and operational lift columns.")
                                onClicked: thickView.showUpper = !thickView.showUpper
                            }
                            StudioButton {
                                objectName: "thickCrustToggle"
                                compact: true
                                active: thickView.showCrust
                                accent: overlay.colCrust
                                text: qsTr("0 Crust")
                                tipHeading: qsTr("VERBAL CRUST (y = 0)")
                                tip: qsTr("Toggle the 256D W_PK verbal/encyclopedic brane surface.")
                                onClicked: thickView.showCrust = !thickView.showCrust
                            }
                            StudioButton {
                                objectName: "thickLowerToggle"
                                compact: true
                                active: thickView.showLower
                                accent: overlay.colSink
                                text: qsTr("−y Mach")
                                tipHeading: qsTr("LOWER SUBSTRATE (−y)")
                                tip: qsTr("Toggle sub-brane machinery keel, privileged sinks (d_priv), and depth-damped vetoes.")
                                onClicked: thickView.showLower = !thickView.showLower
                            }
                            StudioButton {
                                compact: true
                                active: thickView.showSlicePlane
                                accent: overlay.colOpLift
                                text: thickView.wrapGlobe ? qsTr("Cutaway") : qsTr("Slice")
                                tipHeading: qsTr("CROSS-SECTION / PLANET CUTAWAY")
                                tip: qsTr("Toggle the synchronized 3D cross-section plane (or hemisphere cutaway in Planet mode).")
                                onClicked: thickView.showSlicePlane = !thickView.showSlicePlane
                            }
                        }

                        // Slice / Cutaway Slider
                        Row {
                            height: 24
                            spacing: 4
                            visible: thickView.showSlicePlane
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: thickView.wrapGlobe ? qsTr("Cut") : qsTr("Z")
                                font.family: "monospace"; font.pixelSize: 10
                                color: theme.textMuted
                            }
                            Slider {
                                id: sliceSlider
                                anchors.verticalCenter: parent.verticalCenter
                                width: 84
                                from: -0.85
                                to: 0.85
                                value: thickView.slicePos
                                onMoved: thickView.slicePos = value
                            }
                        }

                        StudioButton {
                            compact: true
                            active: thickView.autoSpin
                            text: qsTr("Spin")
                            onClicked: thickView.autoSpin = !thickView.autoSpin
                        }

                        StudioButton {
                            compact: true
                            visible: !overlay.multiModel && engine.connected
                            text: thickView.libraryBusy
                                  ? qsTr("Syncing…")
                                  : qsTr("Atoms (%1)").arg(thickView.libraryAtomCount)
                            tipHeading: qsTr("SYNC LIVING LIBRARY R^H DIRECTIONS")
                            tip: qsTr("Fetch full-dimensional ξ atom directions & privileged sink coordinates from /v1/concepts/library for exact live projection.")
                            onClicked: thickView.fetchLibraryDirections()
                        }
                    }
                }

                // Floating Axis Key (Top-Left below toolbar)
                Rectangle {
                    anchors.top: tbToolbar.bottom
                    anchors.left: parent.left
                    anchors.topMargin: 8
                    anchors.leftMargin: 8
                    width: keyCol.implicitWidth + 16
                    height: keyCol.implicitHeight + 12
                    color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.88)
                    border.width: 1
                    border.color: overlay.borderCol

                    Column {
                        id: keyCol
                        anchors.centerIn: parent
                        spacing: 3
                        Row {
                            spacing: 6
                            Text { text: "+y"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colXeno }
                            Text { text: qsTr("Xeno ξ · Op Lift · Dense Bulk"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                        }
                        Row {
                            spacing: 6
                            Text { text: " 0"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colCrust }
                            Text { text: qsTr("256D W_PK Verbal Crust"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                        }
                        Row {
                            spacing: 6
                            Text { text: "−y"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colSink }
                            Text { text: qsTr("Damped · Machinery · Sinks"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                        }
                    }
                }

                // Active Token Altitude Badge (Top-Right below toolbar)
                Rectangle {
                    anchors.top: tbToolbar.bottom
                    anchors.right: parent.right
                    anchors.topMargin: 8
                    anchors.rightMargin: 8
                    width: Math.max(altCol.implicitWidth + 16, 150)
                    height: altCol.implicitHeight + 10
                    color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.90)
                    border.width: 1
                    border.color: overlay.borderCol

                    Column {
                        id: altCol
                        anchors.centerIn: parent
                        spacing: 2
                        Text {
                            anchors.right: parent.right
                            text: thickView.exactNativeH
                                  ? qsTr("EXACT NATIVE R^H")
                                  : (thickView.isPreview ? qsTr("PREVIEW ATLAS") : qsTr("K-D ESTIMATE"))
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: thickView.exactNativeH ? theme.emerald : theme.amber
                        }
                        Text {
                            anchors.right: parent.right
                            text: thickView.activeTokenLabel
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: theme.textPrimary
                        }
                    }
                }

                // Bottom-Left Interaction Hint
                Rectangle {
                    anchors.bottom: parent.bottom
                    anchors.left: parent.left
                    anchors.margins: 8
                    width: hintTxt.implicitWidth + 12
                    height: 20
                    color: Qt.rgba(overlay.panelCol.r, overlay.panelCol.g, overlay.panelCol.b, 0.85)
                    border.width: 1
                    border.color: overlay.borderCol
                    Text {
                        id: hintTxt
                        anchors.centerIn: parent
                        text: qsTr("Drag orbit · Scroll zoom · Click ξ / sink / crust node · Double-click concept to focus")
                        font.family: "monospace"; font.pixelSize: 9
                        color: theme.textMuted
                    }
                }
            }

            // Bottom Token Flight Ribbon & Depth Tap Scrubber
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 68
                color: overlay.panelCol
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: overlay.borderCol }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 6
                    spacing: 4

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        StudioButton {
                            objectName: "thickPlayBtn"
                            compact: true
                            solidActive: true
                            active: thickView.playingFlight
                            text: thickView.playingFlight ? qsTr("❚❚ Pause") : qsTr("▶ Play")
                            onClicked: thickView.togglePlayFlight()
                        }
                        Text {
                            text: thickView.statusText
                            font.family: "monospace"; font.pixelSize: 10
                            color: theme.textMuted
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Row {
                            visible: thickView.depthCount > 1
                            spacing: 4
                            StudioButton {
                                compact: true
                                text: "−"
                                enabled: thickView.depthIndex > 0
                                onClicked: thickView.depthIndex = thickView.depthIndex - 1
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: thickView.activeDepthLabel
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textPrimary
                            }
                            StudioButton {
                                compact: true
                                text: "+"
                                enabled: thickView.depthIndex + 1 < thickView.depthCount
                                onClicked: thickView.depthIndex = thickView.depthIndex + 1
                            }
                        }
                    }

                    ListView {
                        id: thickTokList
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        orientation: ListView.Horizontal
                        clip: true
                        spacing: 4
                        boundsBehavior: Flickable.StopAtBounds
                        model: thickView.tokenList

                        function followActive() {
                            if (count <= 0) return
                            var idx = Math.max(0, Math.min(count - 1, thickView.activeTokenIdx))
                            positionViewAtIndex(idx, ListView.Contain)
                        }
                        onCountChanged: Qt.callLater(followActive)
                        Connections {
                            target: thickView
                            function onTelemetryChanged() {
                                Qt.callLater(thickTokList.followActive)
                            }
                        }

                        WheelHandler {
                            acceptedDevices: PointerDevice.Mouse | PointerDevice.TouchPad
                            onWheel: function(ev) {
                                var delta = Math.abs(ev.angleDelta.x) > Math.abs(ev.angleDelta.y)
                                            ? ev.angleDelta.x : ev.angleDelta.y
                                var maxX = Math.max(0, thickTokList.contentWidth - thickTokList.width)
                                thickTokList.contentX = Math.max(0, Math.min(maxX, thickTokList.contentX - delta * 0.6))
                            }
                        }

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool isSel: modelData.idx === thickView.activeTokenIdx
                            readonly property real ay: Number(modelData.altitudeY || 0)
                            readonly property color dotCol: ay > 0.14 ? overlay.colXeno
                                                                      : (ay < -0.14 ? overlay.colSink : overlay.colCrust)
                            height: 22
                            width: tokChipRow.implicitWidth + 12
                            color: isSel ? overlay.accentCol : overlay.groundCol
                            border.width: 1
                            border.color: isSel ? overlay.accentCol : overlay.borderCol

                            Row {
                                id: tokChipRow
                                anchors.centerIn: parent
                                spacing: 4
                                Rectangle {
                                    width: 6; height: 6; radius: 3
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: isSel ? theme.panel : dotCol
                                }
                                Text {
                                    text: String(modelData.text || "·")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: isSel
                                    color: isSel ? theme.panel : theme.textPrimary
                                }
                                Text {
                                    text: Math.round(Number(modelData.oobPct || 0)) + "%"
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: isSel ? theme.panel : theme.textMuted
                                }
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: thickView.activeTokenIdx = modelData.idx
                            }
                        }

                        Text {
                            anchors.centerIn: parent
                            visible: thickTokList.count === 0
                            text: qsTr("Send a prompt to stream live Thick Brane tokens.")
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                        }
                    }
                }
            }
        }

        // ── Right Rail: "Where Did the OOB Energy Go?" Bipolar Gauge + 2D Slice + Node Inspector ─
        Rectangle {
            visible: overlay.showInspector
            Layout.preferredWidth: 334
            Layout.fillHeight: true
            color: overlay.panelCol
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: overlay.borderCol }

            Flickable {
                id: inspFlick
                anchors.fill: parent
                clip: true
                contentWidth: width
                contentHeight: inspCol.implicitHeight + 16
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}

                ColumnLayout {
                    id: inspCol
                    x: 8; y: 8
                    width: inspFlick.width - 16
                    spacing: 8

                    // Card 1: Bipolar OOB Energy Gauge
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: gaugeCol.implicitHeight + 16
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: gaugeCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 8
                            spacing: 8

                            RowLayout {
                                Layout.fillWidth: true
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 1
                                    Text {
                                        text: qsTr("WHERE DID THE OOB ENERGY GO?")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: theme.textPrimary
                                    }
                                    Text {
                                        text: qsTr("Bipolar variance split (+y signal vs −y plumbing)")
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: theme.textMuted
                                    }
                                }
                                Column {
                                    Text {
                                        anchors.right: parent.right
                                        text: qsTr("OOB AMP")
                                        font.family: "monospace"; font.pixelSize: 8
                                        color: theme.textMuted
                                    }
                                    Text {
                                        objectName: "thickLegacyOobText"
                                        anchors.right: parent.right
                                        text: thickView.valid ? (thickView.legacyOobPct.toFixed(1) + "%") : "—"
                                        font.family: "monospace"; font.pixelSize: 14; font.bold: true
                                        color: theme.textPrimary
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

                            // Vertical Bipolar Bar + 7-Row Ledger
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 10

                                // Vertical Bipolar Stack Column
                                ColumnLayout {
                                    Layout.preferredWidth: 48
                                    Layout.fillHeight: true
                                    spacing: 3

                                    Text {
                                        Layout.alignment: Qt.AlignHCenter
                                        text: "+y"
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: overlay.colXeno
                                    }

                                    Rectangle {
                                        Layout.alignment: Qt.AlignHCenter
                                        width: 34
                                        Layout.preferredHeight: 168
                                        color: overlay.cellCol
                                        border.width: 1
                                        border.color: overlay.borderCol
                                        clip: true

                                        Column {
                                            anchors.fill: parent
                                            spacing: 0
                                            Rectangle { width: parent.width; height: parent.height * (thickView.xenoPct / 100.0);      color: overlay.colXeno }
                                            Rectangle { width: parent.width; height: parent.height * (thickView.opLiftPct / 100.0);    color: overlay.colOpLift }
                                            Rectangle { width: parent.width; height: parent.height * (thickView.denseBulkPct / 100.0); color: overlay.colDense }
                                            Rectangle {
                                                width: parent.width
                                                height: Math.max(2, parent.height * (thickView.crustPct / 100.0))
                                                color: overlay.colCrust
                                                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: theme.textPrimary }
                                                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: theme.textPrimary }
                                            }
                                            Rectangle { width: parent.width; height: parent.height * (thickView.dampedPct / 100.0);    color: overlay.colDamped }
                                            Rectangle { width: parent.width; height: parent.height * (thickView.machineryPct / 100.0); color: overlay.colMachinery }
                                            Rectangle { width: parent.width; height: parent.height * (thickView.sinkPct / 100.0);      color: overlay.colSink }
                                        }
                                    }

                                    Text {
                                        Layout.alignment: Qt.AlignHCenter
                                        text: "−y"
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: overlay.colSink
                                    }
                                }

                                // 7-Row Exact Variance Ledger
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 3

                                    // Above header
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: qsTr("ABOVE (+y Signal)"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: overlay.colXeno }
                                        Item { Layout.fillWidth: true }
                                        Text { text: thickView.abovePct.toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colXeno }
                                    }

                                    Repeater {
                                        model: [
                                            { lbl: qsTr("Causal Xeno (ξ)"),  val: thickView.xenoPct,      col: overlay.colXeno },
                                            { lbl: qsTr("Op / Lookahead"),   val: thickView.opLiftPct,    col: overlay.colOpLift },
                                            { lbl: qsTr("Dense Uncharted"),  val: thickView.denseBulkPct, col: overlay.colDense }
                                        ]
                                        delegate: RowLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            Rectangle { width: 7; height: 7; color: modelData.col }
                                            Text { text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.fillWidth: true; elide: Text.ElideRight }
                                            Text { text: Number(modelData.val).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                        }
                                    }

                                    Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

                                    // On-Brane Crust row
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Rectangle { width: 7; height: 7; color: overlay.colCrust }
                                        Text { text: qsTr("ON-BRANE (y=0)"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: overlay.colCrust; Layout.fillWidth: true }
                                        Text { text: thickView.crustPct.toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colCrust }
                                    }

                                    Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

                                    Repeater {
                                        model: [
                                            { lbl: qsTr("Syntax / Damped"),  val: thickView.dampedPct,    col: overlay.colDamped },
                                            { lbl: qsTr("Machinery Bus"),    val: thickView.machineryPct, col: overlay.colMachinery },
                                            { lbl: qsTr("Privileged Sinks"), val: thickView.sinkPct,      col: overlay.colSink }
                                        ]
                                        delegate: RowLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            Rectangle { width: 7; height: 7; color: modelData.col }
                                            Text { text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.fillWidth: true; elide: Text.ElideRight }
                                            Text { text: Number(modelData.val).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                        }
                                    }

                                    // Below footer
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: qsTr("BELOW (−y Plumbing)"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: overlay.colSink }
                                        Item { Layout.fillWidth: true }
                                        Text { text: thickView.belowPct.toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: overlay.colSink }
                                    }
                                }
                            }

                            // Epistemic Verdict Banner
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: verdCol.implicitHeight + 12
                                color: overlay.cellCol
                                border.width: 1
                                border.color: overlay.borderCol

                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: 3
                                    color: overlay.toneColor(thickView.verdictTone)
                                }

                                ColumnLayout {
                                    id: verdCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 6
                                    anchors.leftMargin: 10
                                    spacing: 3
                                    Text {
                                        Layout.fillWidth: true
                                        text: thickView.verdictTitle
                                        wrapMode: Text.Wrap
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: overlay.toneColor(thickView.verdictTone)
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        text: thickView.verdictText
                                        wrapMode: Text.Wrap
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: theme.textMuted
                                    }
                                }
                            }
                        }
                    }

                    // Card 2: Synchronized 2D Geological Cross-Section
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: sliceCardCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: sliceCardCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("VERTICAL CROSS-SECTION")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.textPrimary
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: "z=" + (thickView.slicePos >= 0 ? "+" : "") + thickView.slicePos.toFixed(2)
                                          + (thickView.eRankPerp > 0.5 ? (" · eRank⊥=" + thickView.eRankPerp.toFixed(1)) : "")
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: theme.textMuted
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 132
                                color: theme.well
                                border.width: 1
                                border.color: overlay.borderCol

                                ThickBraneSliceItem {
                                    objectName: "thickSliceCanvas"
                                    anchors.fill: parent
                                    thickBrane: thickView
                                    bgColor: theme.well
                                }
                            }
                        }
                    }

                    // Card 3: Selected State-Space Node Inspector
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: nodeCardCol.implicitHeight + 14
                        color: overlay.groundCol
                        border.width: 1
                        border.color: overlay.borderCol

                        ColumnLayout {
                            id: nodeCardCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("SELECTED STATE-SPACE NODE")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.textPrimary
                                }
                                Item { Layout.fillWidth: true }
                                Rectangle {
                                    visible: thickView.selectedNode && thickView.selectedNode.zone !== undefined
                                    height: 16
                                    width: zoneTxt.implicitWidth + 8
                                    color: overlay.cellCol
                                    border.width: 1
                                    border.color: {
                                        var z = thickView.selectedNode ? String(thickView.selectedNode.zone || "") : ""
                                        return z === "above" ? overlay.colXeno : (z === "below" ? overlay.colSink : overlay.colCrust)
                                    }
                                    Text {
                                        id: zoneTxt
                                        anchors.centerIn: parent
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                        text: {
                                            var z = thickView.selectedNode ? String(thickView.selectedNode.zone || "") : ""
                                            return z === "above" ? "ABOVE (+y)" : (z === "below" ? "BELOW (−y)" : "CRUST (0)")
                                        }
                                        color: parent.border.color
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

                            Text {
                                Layout.fillWidth: true
                                text: thickView.selectedNode && thickView.selectedNode.title
                                      ? String(thickView.selectedNode.title)
                                      : qsTr("Click any node in the 3D slab")
                                wrapMode: Text.Wrap
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: theme.textPrimary
                            }
                            Text {
                                Layout.fillWidth: true
                                visible: Boolean(thickView.selectedNode && thickView.selectedNode.subtitle)
                                text: thickView.selectedNode ? String(thickView.selectedNode.subtitle || "") : ""
                                font.family: "monospace"; font.pixelSize: 9
                                color: theme.textMuted
                            }

                            Repeater {
                                model: (thickView.selectedNode && thickView.selectedNode.metrics) ? thickView.selectedNode.metrics : []
                                delegate: RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Text {
                                        text: String(modelData.label || "")
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: theme.textMuted
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        text: String(modelData.value || "")
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: theme.textPrimary
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                visible: !overlay.multiModel
                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    visible: thickView.selectedNode && Number(thickView.selectedNode.conceptId || -1) >= 0
                                    text: qsTr("Focus Concept")
                                    onClicked: overlay.focusConceptRequested(Number(thickView.selectedNode.conceptId))
                                }
                                StudioButton {
                                    Layout.fillWidth: true
                                    compact: true
                                    text: qsTr("Open Atoms Library")
                                    tipHeading: qsTr("HARVEST & FALSIFY ξ ATOMS")
                                    tip: qsTr("Jump to the Atoms sidebar tab to decompose prompts, harvest uncharted dense bulk, and verify ξ candidates.")
                                    onClicked: overlay.openAtomsRequested()
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

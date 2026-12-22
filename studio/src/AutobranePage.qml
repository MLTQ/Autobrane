import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    Material.theme: Material.Dark
    Material.accent: root.accentCol
    Material.roundedScale: theme.radius

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property bool pageActive: false
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    readonly property int cornerRadius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
    readonly property var autobraneJob: {
        var _dep = engine.autobraneJobs
        return engine.activeAutobraneJob(root.modelId)
    }
    readonly property bool buildRunning: Boolean(
        autobraneJob &&
        (autobraneJob.state === "pending" || autobraneJob.state === "extracting" || autobraneJob.state === "fitting"))

    function tryAutoHydrateLive() {
        if (!engine.connected || engine.activeModel !== root.modelId)
            return
        if ((flight.hasPreviewSteps || flight.tokenCount === 0) &&
            engine.tapRecordedModel === root.modelId && engine.tapRecordedPackets > 0) {
            engine.replayLiveTaps(root.modelId, false)
        }
    }

    onPageActiveChanged: {
        if (pageActive) {
            refreshLocks()
            tryAutoHydrateLive()
        }
    }

    function refreshLocks() {
        flight.refreshSculptLocksFromServer()
    }

    function layerLabelAt(idx) {
        if (idx >= 0 && idx < flight.tapLabels.length)
            return flight.tapLabels[idx]
        return "D" + Math.max(0, idx)
    }

    function formatCount(n) {
        if (n >= 1000) return n.toLocaleString(Qt.locale(), "f", 0)
        return String(n)
    }

    // Reusable compact neon pill matching LeChatonFat's Cortical Stack studio aesthetic
    component AbPill: StudioButton {
        property color activeColor: root.accentCol
        property bool pillEnabled: true
        compact: true
        enabled: pillEnabled
        accent: activeColor
    }

    property bool opticsExpanded: false

    Connections {
        target: engine
        function onSculptLocksReady(mid, locks) {
            if (mid === root.modelId)
                flight.ingestServerSculptLocks(locks)
        }
        function onAutobranePackReady(mid, path) {
            if (mid === root.modelId && path && path.length > 0) {
                flight.packPath = path
                flight.reloadPack()
                if (engine.activeModel === root.modelId && engine.tapRecordedPackets > 0)
                    engine.replayLiveTaps(root.modelId, false)
            }
        }
        function onStatusChanged() {
            if (root.pageActive)
                root.tryAutoHydrateLive()
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "autobrane_pack_" + root.modelId)
                flight.packPath = path
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: Far-Left Vertical Cortical Rail + 3D Stack Viewport + Bottom Filmstrip ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // ── Far-Left Vertical Cortical Layer Depth Rail (width: 92) ──────────────────────
                Rectangle {
                    Layout.preferredWidth: 92
                    Layout.fillHeight: true
                    color: root.panelCol

                    WheelHandler {
                        enabled: flight.numTaps > 1
                        onWheel: function(ev) {
                            var dy = ev.angleDelta.y
                            if (Math.abs(dy) > 0)
                                flight.stepDepth((dy / 120.0) * 0.40)
                        }
                    }

                    Rectangle {
                        anchors.right: parent.right
                        width: 1; height: parent.height
                        color: root.borderCol
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 5; anchors.rightMargin: 6
                        anchors.topMargin: 8; anchors.bottomMargin: 8
                        spacing: 6

                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            text: qsTr("Layer")
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: "#7DD3FC"
                        }

                        // Current Layer Badge
                        Rectangle {
                            Layout.fillWidth: true
                            height: 24
                            radius: root.cornerRadius
                            color: root.cellCol
                            border.width: 1; border.color: root.accentCol

                            Text {
                                anchors.centerIn: parent
                                width: parent.width - 6
                                horizontalAlignment: Text.AlignHCenter
                                elide: Text.ElideRight
                                text: root.layerLabelAt(Math.round(flight.depthT))
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: "#FDE047"
                            }
                        }

                        // Continuous Vertical Slider + Color-Coded Clickable Layer Ticks
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            spacing: 2

                            Slider {
                                id: depthSlider
                                orientation: Qt.Vertical
                                Layout.fillHeight: true
                                Layout.preferredWidth: 24
                                topPadding: 8; bottomPadding: 8
                                leftPadding: 2; rightPadding: 2
                                from: 0.0
                                to: Math.max(1.0, flight.numTaps - 1)
                                stepSize: 0.02
                                value: flight.depthT
                                enabled: flight.numTaps > 1
                                onMoved: flight.depthT = value
                            }

                            Item {
                                id: tickColumn
                                Layout.fillWidth: true
                                Layout.fillHeight: true

                                Repeater {
                                    model: Math.max(1, flight.numTaps)
                                    delegate: Rectangle {
                                        readonly property int nL: Math.max(1, flight.numTaps)
                                        readonly property int layerIdx: (nL - 1) - index
                                        readonly property int curIdx: Math.round(flight.depthT)
                                        readonly property bool isCur: layerIdx === curIdx
                                        readonly property bool isUp: layerIdx === curIdx + 1
                                        readonly property bool isDn: layerIdx === curIdx - 1
                                        readonly property real frac: nL > 1 ? (index / (nL - 1)) : 0.5

                                        width: tickColumn.width
                                        height: Math.min(20, Math.max(14, (tickColumn.height - 16) / nL))
                                        y: 8 + frac * Math.max(0, tickColumn.height - 16 - height)
                                        radius: 3
                                        color: isCur
                                               ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28)
                                               : (tickMa.containsMouse ? root.cellCol : "transparent")

                                        Rectangle {
                                            visible: isCur
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: 2; radius: 1; color: root.accentCol
                                        }

                                        Text {
                                            anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 2
                                            verticalAlignment: Text.AlignVCenter
                                            elide: Text.ElideRight
                                            text: root.layerLabelAt(layerIdx)
                                            font.family: "monospace"; font.pixelSize: 10
                                            font.bold: isCur || isUp || isDn
                                            color: isCur ? "#FDE047"
                                                         : (isUp ? "#38BDF8"
                                                                 : (isDn ? "#FA7A6B"
                                                                         : (tickMa.containsMouse ? theme.textPrimary : theme.textMuted)))
                                        }

                                        MouseArea {
                                            id: tickMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: flight.depthT = layerIdx
                                        }
                                    }
                                }
                            }
                        }

                        // Vertical Sweep Button
                        AbPill {
                            Layout.fillWidth: true
                            text: flight.sweepingLayers ? qsTr("Stop") : qsTr("↕ Sweep")
                            active: flight.sweepingLayers
                            activeColor: "#38BDF8"
                            pillEnabled: flight.numTaps > 1
                            tip: qsTr("Continuously sweep up and down the cortical layer stack")
                            onClicked: flight.toggleSweepLayers()
                        }
                    }
                }

                // ── 3D Flat Cortical Stack / 3D Planet Viewport ──────────────────────────────────
                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    AutobraneFlightItem {
                        id: flight
                        anchors.fill: parent
                        anchors.topMargin: tools.in3D ? 0 : topHud.y + topHud.height + 2
                        modelKey: root.modelId
                        source: root.tapSource
                        acceptLiveTaps: engine.activeModel === root.modelId
                        modelLoaded: engine.activeModel === root.modelId
                        fallbackTapLabels: {
                            var b = engine.backends ? engine.backends[root.modelId] : null
                            return (b && b.tap_labels) ? b.tap_labels : []
                        }
                        generationBusy: engine.chatBusy || engine.swapping || (!engine.liveFinished && engine.liveModelKey === root.modelId)
                        apiBaseUrl: engine.apiBaseUrl
                        decodeEndpoint: engine.apiBaseUrl + "/v1/autobrane/decode_peak"
                        packPath: {
                            var b = engine.backends ? engine.backends[root.modelId] : null
                            return (b && b.autobrane_pack_path) ? String(b.autobrane_pack_path) : ""
                        }
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.groundCol
                    }

                    // Floating Top Control & Camera Strip
                    ReadoutPointer { surface: flight }

                    Rectangle {
                        id: topHud
                        anchors.top: parent.top
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.margins: 8
                        height: topHudFlow.implicitHeight + 10
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.90)
                        border.width: 1
                        border.color: root.borderCol

                        Flow {
                            id: topHudFlow
                            anchors.fill: parent
                            anchors.margins: 5
                            spacing: 6

                            FlightTools {
                                id: tools
                                objectName: "flightTools"
                                surface: flight
                                accent: root.accentCol
                            }
                            // Open Autobrane Pack Button
                            AbPill {
                                text: qsTr("Open pack")
                                activeColor: root.secondaryCol
                                tip: qsTr("Open an Autobrane cortical pack (.bin) for %1").arg(root.displayName)
                                onClicked: filePicker.openFile(qsTr("Open Autobrane Pack (.bin)"), "autobrane_pack_" + root.modelId)
                            }

                            // Native C++/cuSOLVER Single-Model Autobrane Pack Builder
                            AbPill {
                                text: root.buildRunning
                                      ? qsTr("Building %1%").arg(Math.round(Number(root.autobraneJob.progress || 0) * 100))
                                      : (flight.loaded ? qsTr("Refit pack") : qsTr("Build pack"))
                                active: root.buildRunning || !flight.loaded
                                activeColor: root.buildRunning ? "#F59E0B" : root.accentCol
                                pillEnabled: engine.connected && !root.buildRunning
                                tip: root.buildRunning
                                     ? String(root.autobraneJob.stage || qsTr("Building native XBRN v1 Autobrane pack…"))
                                     : qsTr("Extract FHK concepts from %1 and fit a real 64D Plato's Key XBRN v1 Autobrane pack natively via C++/cuSOLVER").arg(root.displayName)
                                onClicked: engine.startAutobraneBuild(root.modelId, 1000)
                            }

                            // Plato's Key / Atlas Calibration Status Badge
                            Rectangle {
                                height: 24
                                width: Math.min(topHudFlow.width, pkBadgeTxt.implicitWidth + 14)
                                radius: root.cornerRadius
                                color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#14261C" : root.cellCol
                                border.width: 1
                                border.color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#22C55E" : "#D49A4C"
                                Text {
                                    id: pkBadgeTxt
                                    width: parent.width - 14
                                    elide: Text.ElideRight
                                    HoverHandler { id: fitHover }
                                    ToolTip.visible: truncated && fitHover.hovered
                                    ToolTip.text: text
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: (flight.isLiveFit || (!flight.loaded && !flight.hasPreviewSteps)) ? "#86EFAC" : "#F5D08E"
                                    text: flight.loaded
                                          ? (flight.isLiveFit
                                             ? ("LIVE PLATO'S KEY · " + flight.probeCosSummary)
                                             : ("BOOTSTRAP · " + flight.probeCosSummary))
                                          : (flight.hasPreviewSteps
                                             ? qsTr("Preview atlas")
                                             : qsTr("Live projection · %1 layers").arg(flight.numTaps))
                                }
                            }

                            // Active Global Locked Excitations / Ablations Pill
                            AbPill {
                                visible: flight.lockedPinCount > 0
                                text: qsTr("%1 locked ×").arg(flight.lockedPinCount)
                                active: true
                                activeColor: "#FBBF24"
                                tip: qsTr("Global locked concept excitations/ablations active on every prompt — click to clear all pins & locks")
                                onClicked: flight.clearSculptPins()
                            }
                        }
                    }

                    // Live Flight HUD Title Pill (directly under top HUD strip)
                    Rectangle {
                        visible: tools.in3D
                        anchors.top: topHud.bottom
                        anchors.left: parent.left
                        anchors.topMargin: 6
                        anchors.leftMargin: 8
                        height: 22
                        width: Math.min(parent.width - 24, hudTitleTxt.implicitWidth + 16)
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.86)
                        border.width: 1
                        border.color: root.borderCol

                        Text {
                            id: hudTitleTxt
                            anchors.centerIn: parent
                            width: parent.width - 12
                            elide: Text.ElideRight
                            font.family: "monospace"; font.pixelSize: 11
                            color: theme.textPrimary
                            text: flight.hudTitle
                        }
                    }

                    // Bottom-Left Floating Cortical Stack Legend Card
                    Rectangle {
                        visible: tools.in3D && tools.showLegend
                        anchors.left: parent.left
                        anchors.bottom: parent.bottom
                        anchors.margins: 8
                        width: legendCol.implicitWidth + 16
                        height: legendCol.implicitHeight + 12
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.88)
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: legendCol
                            anchors.centerIn: parent
                            spacing: 3

                            RowLayout {
                                spacing: 6
                                Rectangle {
                                    width: 18; height: 6; radius: 2
                                    gradient: Gradient {
                                        orientation: Gradient.Horizontal
                                        GradientStop { position: 0.0; color: root.groundCol }
                                        GradientStop { position: 0.45; color: root.accentCol }
                                        GradientStop { position: 0.80; color: root.secondaryCol }
                                        GradientStop { position: 1.0; color: "#FFF5D6" }
                                    }
                                }
                                Text { text: qsTr("Solid 3D Brane · Active Layer"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#38BDF8" }
                                Text { text: qsTr("Upper Ghost Brane (L+1 / Outer Shell)"); font.family: "monospace"; font.pixelSize: 10; color: "#7DD3FC" }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#FA7A6B" }
                                Text { text: qsTr("Lower Ghost Brane (L−1 / Inner Shell)"); font.family: "monospace"; font.pixelSize: 10; color: "#FDA4AF" }
                            }
                            RowLayout {
                                spacing: 6
                                Row {
                                    spacing: 2
                                    Rectangle { width: 8; height: 2; color: "#FDE047" }
                                    Rectangle { width: 8; height: 2; color: "#F472B6" }
                                }
                                Text { text: qsTr("Canopy · Ribbon · Depth Pillar"); font.family: "monospace"; font.pixelSize: 10; color: "#F5D08E" }
                            }
                            Text {
                                text: flight.fullStack
                                      ? qsTr("Scroll: Scrub Full Stack · Drag 3D Orb ↑/↓: Sculpt · Shift+Click: Drop Pin")
                                      : qsTr("Hover: Focus Spike · Shift+Click: Drop Sculpt Pin · Drag 3D Orb ↑/↓")
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            }
                        }
                    }

                    // Bottom-Right Floating Hover Concept Callout Pill
                    Rectangle {
                        visible: tools.in3D && flight.hoverText.length > 0
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.margins: 8
                        height: 24
                        width: Math.min(parent.width - 280, hovTxt.implicitWidth + 16)
                        radius: root.cornerRadius
                        color: Qt.rgba(root.panelCol.r, root.panelCol.g, root.panelCol.b, 0.94)
                        border.width: 1
                        border.color: "#F59E0B"
                        Text {
                            id: hovTxt
                            anchors.centerIn: parent
                            width: parent.width - 12
                            elide: Text.ElideRight
                            text: flight.hoverText
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: "#FCE8B8"
                        }
                    }
                }
            }

            // ── Bottom Interactive Token Ribbon & Flight Playback Deck (height: 68) ──────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 68
                color: root.panelCol
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8; anchors.rightMargin: 8
                    anchors.topMargin: 5; anchors.bottomMargin: 5
                    spacing: 4

                    // Clickable Horizontal Token Filmstrip
                    ListView {
                        id: tokenRibbon
                        Layout.fillWidth: true
                        Layout.preferredHeight: 22
                        orientation: ListView.Horizontal
                        clip: true
                        spacing: 3
                        model: flight.flightTokens

                        onCountChanged: {
                            if (flight.liveFollow && count > 0)
                                positionViewAtEnd()
                        }

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool isCur: Math.round(flight.playT) === modelData.idx
                            height: 20
                            width: Math.max(20, tChipLbl.implicitWidth + 10)
                            radius: 3
                            color: isCur
                                   ? "#E4B267"
                                   : (modelData.thinking
                                      ? Qt.rgba(0.91, 0.47, 0.66, 0.16)
                                      : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16))
                            border.width: 1
                            border.color: isCur ? "#FFF5F5" : (modelData.thinking ? "#C9628B" : root.borderCol)

                            Text {
                                id: tChipLbl
                                anchors.centerIn: parent
                                text: modelData.tok
                                font.family: "monospace"; font.pixelSize: 11; font.bold: isCur
                                color: isCur ? "#140609" : (modelData.thinking ? "#F7CFE0" : theme.textPrimary)
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: flight.jumpToToken(modelData.idx)
                            }
                        }

                        Text {
                            anchors.centerIn: parent
                            visible: flight.tokenCount === 0
                            text: qsTr("Live token flight ribbon — send any prompt to watch cortical brane activation flight in real time")
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                        }
                    }

                    // Playback Controls + Scrubber + Counterfactual Branch-Steer
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 5

                        AbPill {
                            text: flight.playingFlight ? qsTr("Pause") : qsTr("▶ Play")
                            active: flight.playingFlight
                            activeColor: "#E4B267"
                            pillEnabled: flight.tokenCount > 1
                            onClicked: flight.togglePlayFlight()
                        }
                        AbPill {
                            visible: tools.in3D
                            text: flight.playingOrbit ? qsTr("Pause orbit") : qsTr("Orbit")
                            active: flight.playingOrbit
                            activeColor: "#E879A8"
                            pillEnabled: flight.tokenCount > 0 && flight.numTaps > 1
                            onClicked: flight.togglePlayOrbit()
                        }
                        AbPill {
                            text: flight.hasPreviewSteps ? qsTr("Sync live") : qsTr("Live")
                            active: flight.liveFollow
                            activeColor: "#4ADE80"
                            tip: flight.hasPreviewSteps
                                 ? qsTr("Sync latest live generation taps from %1 and lock to live token stream").arg(root.displayName)
                                 : qsTr("Automatically lock to newest incoming tap token (click again to pause/resume)")
                            onClicked: {
                                if (flight.hasPreviewSteps || flight.tokenCount === 0) {
                                    flight.liveFollow = true
                                    engine.replayLiveTaps(root.modelId, true)
                                } else if (!flight.liveFollow) {
                                    flight.liveFollow = true
                                    if (engine.activeModel === root.modelId && flight.tokenCount <= 1 && engine.tapRecordedPackets > 0)
                                        engine.replayLiveTaps(root.modelId, false)
                                } else {
                                    flight.liveFollow = false
                                }
                            }
                        }

                        Slider {
                            Layout.fillWidth: true
                            from: 0
                            to: Math.max(1, flight.tokenCount - 1)
                            value: flight.playT
                            enabled: flight.tokenCount > 1
                            onMoved: {
                                flight.liveFollow = false
                                flight.playT = value
                            }
                        }

                        Text {
                            Layout.maximumWidth: Math.max(82, root.width - (tools.showInspector ? 980 : 626))
                            elide: Text.ElideMiddle
                            text: flight.stepLabel
                            HoverHandler { id: stepHover }
                            ToolTip.visible: truncated && stepHover.hovered
                            ToolTip.text: text
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                            color: "#F2C57C"
                        }

                        Rectangle { width: 1; height: 20; color: root.borderCol }

                        AbPill {
                            text: flight.sculptMode === "impulse" ? qsTr("Impulse") : qsTr("Sustained")
                            active: true
                            activeColor: flight.sculptMode === "impulse" ? "#A78BFA" : "#38BDF8"
                            tip: qsTr("Toggle branch steering mode: SUSTAINED holds sculpted activation through the forked answer; IMPULSE injects only at the paused token")
                            onClicked: flight.sculptMode = (flight.sculptMode === "impulse" ? "sustained" : "impulse")
                        }

                        AbPill {
                            text: flight.branchBusy ? qsTr("Branching…") : qsTr("Branch here")
                            active: flight.branchBusy || flight.sculptPins.length > 0
                            activeColor: "#34D399"
                            pillEnabled: flight.tokenCount > 0 && engine.connected && engine.isModelLoaded(root.modelId) && !flight.branchBusy
                            tip: qsTr("Branch counterfactual inference from paused token with active sculpted excitations/ablations (preserves original path as ghost trail)")
                            onClicked: flight.runBranchFromCurrentToken()
                        }

                        AbPill {
                            visible: flight.hasGhostFork
                            text: qsTr("Clear fork")
                            activeColor: "#38BDF8"
                            onClicked: flight.clearGhostFork()
                        }

                        AbPill {
                            text: qsTr("Clear")
                            pillEnabled: flight.tokenCount > 0
                            onClicked: flight.clearFlight()
                        }
                    }
                }
            }
        }

        // Scrollable flight inspector
        Rectangle {
            visible: tools.showInspector
            Layout.preferredWidth: root.width < 1120 ? 310 : 354
            Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: root.borderCol }

            Flickable {
                id: rail
                anchors.fill: parent
                clip: true
                contentWidth: width
                contentHeight: Math.max(height, (displayCard.visible ? displayCard.implicitHeight : 0) + pinCard.implicitHeight + 236)
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}
                ColumnLayout {
                    x: 8; y: 8
                    width: rail.width - 16
                    height: rail.contentHeight - 16
                    spacing: 8

                    // Display options
                    Rectangle {
                        Layout.fillWidth: true
                        id: displayCard
                        implicitHeight: opticsCol.implicitHeight + 14
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: opticsCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Display"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                Text {
                                    Layout.fillWidth: true
                                    text: flight.famTag
                                    font.pixelSize: 11
                                    color: theme.textMuted
                                    elide: Text.ElideRight
                                }
                                StudioButton {
                                    objectName: "adjustOptics"
                                    text: root.opticsExpanded ? qsTr("Hide sliders") : qsTr("Adjust")
                                    compact: true
                                    active: root.opticsExpanded
                                    accent: root.accentCol
                                    onClicked: root.opticsExpanded = !root.opticsExpanded
                                }
                            }

                            // STACK GAP
                            RowLayout {
                                visible: root.opticsExpanded && tools.in3D
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Layer gap"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.08; to: 0.72; stepSize: 0.02; value: flight.stackGap; onMoved: flight.stackGap = value }
                                Text { text: flight.stackGap.toFixed(2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#C084FC"; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // CTX EMA
                            RowLayout {
                                visible: root.opticsExpanded
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Smoothing"); font.pixelSize: 11; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.0; to: 0.85; stepSize: 0.05; value: flight.emaBeta; onMoved: flight.emaBeta = value }
                                Text { text: flight.emaBeta.toFixed(2); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // SPEED
                            RowLayout {
                                visible: root.opticsExpanded
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Speed"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.2; to: 3.5; stepSize: 0.1; value: flight.flightSpeed; onMoved: flight.flightSpeed = value }
                                Text { text: flight.flightSpeed.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // SHARP
                            RowLayout {
                                visible: root.opticsExpanded && tools.terrain
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Sharpness"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 3.0; to: 24.0; stepSize: 0.5; value: flight.fmriSharpness; onMoved: flight.fmriSharpness = value }
                                Text { text: flight.fmriSharpness.toFixed(1) + "°"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }
                            // WIRE
                            RowLayout {
                                visible: root.opticsExpanded && tools.in3D
                                Layout.fillWidth: true; spacing: 6
                                Text { text: qsTr("Wire"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 67 }
                                Slider { Layout.fillWidth: true; implicitHeight: 20; from: 0.3; to: 3.5; stepSize: 0.1; value: flight.wireBoldness; onMoved: flight.wireBoldness = value }
                                Text { text: flight.wireBoldness.toFixed(1) + "×"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                            }

                            Flow {
                                Layout.fillWidth: true
                                spacing: 4
                                AbPill { visible: tools.in3D; text: qsTr("Ghosts ±1"); active: flight.showAdjGhosts; activeColor: "#38BDF8"; onClicked: flight.showAdjGhosts = !flight.showAdjGhosts }
                                AbPill { visible: tools.in3D; text: qsTr("Canopy");       active: flight.showWire;      activeColor: "#FDE047"; onClicked: flight.showWire = !flight.showWire }
                                AbPill { visible: tools.in3D; text: qsTr("Ribbon");       active: flight.showRibbon;    activeColor: "#E4B267"; onClicked: flight.showRibbon = !flight.showRibbon }
                                AbPill { visible: tools.in3D; text: qsTr("Pillar");       active: flight.showOrbit;     activeColor: "#F472B6"; onClicked: flight.showOrbit = !flight.showOrbit }
                                AbPill { text: flight.peakDecodeBusy ? "SelfIE…" : "SelfIE"; active: flight.selfIeEnabled; activeColor: "#F472B6"; tip: qsTr("Decode active peaks directly from the model via Patchscopes / SelfIE"); onClicked: flight.selfIeEnabled = !flight.selfIeEnabled }
                                AbPill { visible: tools.in3D; text: qsTr("Peaks");        active: flight.showPeakLabels; activeColor: "#F59E0B"; onClicked: flight.showPeakLabels = !flight.showPeakLabels }
                                AbPill { visible: tools.in3D; text: qsTr("Domains");      active: flight.showDomainLabels; activeColor: "#34D399"; onClicked: flight.showDomainLabels = !flight.showDomainLabels }
                                AbPill { visible: tools.in3D; text: qsTr("Spin");         active: flight.autoSpin;      activeColor: "#4ADE80"; onClicked: flight.autoSpin = !flight.autoSpin }
                                AbPill { text: qsTr("Loop");         active: flight.loopPlayback;  activeColor: root.secondaryCol; onClicked: flight.loopPlayback = !flight.loopPlayback }
                            }
                        }
                    }

                    // Search and pinned concepts
                    Rectangle {
                        Layout.fillWidth: true
                        id: pinCard
                        implicitHeight: searchCol.implicitHeight + 14
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: flight.lockedPinCount > 0 ? "#B45309" : (flight.sculptPins.length > 0 ? "#25584A" : root.borderCol)

                        ColumnLayout {
                            id: searchCol
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.margins: 7
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text {
                                    text: qsTr("Sculpt  ·  %1").arg(flight.conceptCount > 0 ? root.formatCount(flight.conceptCount) : "64")
                                    font.pixelSize: 14; font.weight: Font.DemiBold
                                    color: theme.textPrimary
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("Sync")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.refreshSculptLocksFromServer() }
                                }
                                Text {
                                    visible: flight.sculptPins.length > 0
                                    text: qsTr("Clear pins")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#fda4a4"
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.clearSculptPins() }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                TextField {
                                    id: searchField
                                    Layout.fillWidth: true
                                    height: 24; implicitHeight: 24
                                    topPadding: 2; bottomPadding: 2; leftPadding: 6; rightPadding: 6
                                    font.pixelSize: 12; color: theme.textPrimary
                                    placeholderText: qsTr("Any concept/phrase (Enter=extract)…")
                                    text: flight.searchQuery
                                    onTextEdited: flight.searchQuery = text
                                    onAccepted: {
                                        if (text.trim().length > 0) {
                                            if (engine.connected && engine.isModelLoaded(root.modelId))
                                                flight.extractConceptQuery(text)
                                            else if (flight.searchResults.length > 0)
                                                flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0)
                                        }
                                    }
                                    background: Rectangle {
                                        radius: 3; color: root.groundCol
                                        border.width: 1; border.color: searchField.activeFocus ? "#34D399" : root.borderCol
                                    }
                                }
                                AbPill {
                                    text: flight.extractBusy ? "…" : qsTr("Extract")
                                    active: flight.extractBusy || searchField.text.trim().length > 0
                                    activeColor: "#34D399"
                                    pillEnabled: searchField.text.trim().length > 0 && !flight.extractBusy
                                    onClicked: {
                                        if (engine.connected && engine.isModelLoaded(root.modelId))
                                            flight.extractConceptQuery(searchField.text)
                                        else if (flight.searchResults.length > 0)
                                            flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0)
                                    }
                                }
                                AbPill {
                                    text: "×"
                                    visible: flight.searchQuery.length > 0 || flight.pinnedConceptId >= 0 || flight.extractedMatches.length > 0
                                    onClicked: { searchField.text = ""; flight.clearSearch() }
                                }
                            }

                            // Extracted Matches List
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.extractedMatches.length > 0
                                Layout.preferredHeight: Math.min(82, flight.extractedMatches.length * 22)
                                clip: true; spacing: 2
                                model: flight.extractedMatches
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isExact: !!modelData.isExtracted
                                    width: ListView.view.width; height: 20; radius: 3
                                    color: isExact ? "#122620" : root.groundCol
                                    border.width: 1; border.color: isExact ? "#34D399" : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: (isExact ? "⊕ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 11; color: isExact ? "#6EE7B7" : theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: isExact ? "EXACT" : ((Number(modelData.cos) >= 0 ? "+" : "") + Number(modelData.cos).toFixed(2)); font.family: "monospace"; font.pixelSize: 10; color: modelData.color || "#34D399" }
                                        Rectangle {
                                            width: 18; height: 15; radius: 3; color: "#162D26"; border.width: 1; border.color: "#34D399"
                                            Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#6EE7B7" }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: isExact ? flight.addSculptPinFromExtracted(1.0) : flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                        }
                                    }
                                }
                            }

                            // Substring Atlas Search Results
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.extractedMatches.length === 0 && flight.searchResults.length > 0
                                Layout.preferredHeight: Math.min(82, flight.searchResults.length * 22)
                                clip: true; spacing: 2
                                model: flight.searchResults
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isPinned: flight.pinnedConceptId === modelData.id
                                    width: ListView.view.width; height: 20; radius: 3
                                    color: isPinned ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.groundCol
                                    border.width: 1; border.color: isPinned ? "#FDE047" : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 3; spacing: 4
                                        Text { Layout.fillWidth: true; text: (isPinned ? "★ " : "") + modelData.name; font.family: "monospace"; font.pixelSize: 11; font.bold: isPinned; color: isPinned ? "#FEF08A" : theme.textPrimary; elide: Text.ElideRight }
                                        Text { text: modelData.domain || ""; font.family: "monospace"; font.pixelSize: 10; color: modelData.color || theme.textMuted; elide: Text.ElideRight; Layout.maximumWidth: 72 }
                                        Rectangle {
                                            width: 18; height: 15; radius: 3; color: "#162D26"; border.width: 1; border.color: "#34D399"
                                            Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#6EE7B7" }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; anchors.rightMargin: 22; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                        onEntered: flight.hoveredConceptId = modelData.id
                                        onExited: if (flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                        onClicked: flight.pinnedConceptId = modelData.id
                                    }
                                }
                            }

                            // Active 3D Sculpt Pin Handles (clearly badges local vs xenobrane:<bundle>!)
                            ListView {
                                Layout.fillWidth: true
                                visible: flight.sculptPins.length > 0
                                Layout.preferredHeight: Math.min(162, flight.sculptPins.length * 54)
                                clip: true; spacing: 4
                                model: flight.sculptPins
                                delegate: Rectangle {
                                    required property var modelData
                                    property real liveStr: Number(modelData.strength)
                                    readonly property bool isPos: liveStr > 0.04
                                    readonly property bool isNeg: liveStr < -0.04
                                    readonly property bool isLocked: !!modelData.locked
                                    readonly property bool fromXeno: (modelData.origin || "local").indexOf("xenobrane:") === 0
                                    readonly property color pinCol: isPos
                                        ? (isLocked ? "#FBBF24" : "#34D399")
                                        : (isNeg ? (isLocked ? "#C084FC" : "#818CF8") : "#CBD5E1")

                                    width: ListView.view.width; height: 50; radius: 4
                                    color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.10) : root.groundCol
                                    border.width: 1
                                    border.color: fromXeno ? "#F59E0B" : (isLocked ? pinCol : root.borderCol)

                                    Connections {
                                        target: flight
                                        function onSculptPinStrengthChanged(pinId, strength) {
                                            if (pinId === modelData.id && !pinSlider.pressed)
                                                liveStr = strength
                                        }
                                    }

                                    ColumnLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 5
                                        anchors.topMargin: 3; anchors.bottomMargin: 2; spacing: 1

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: isNeg ? "▼" : (isPos ? "▲" : "·"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                            Text { Layout.fillWidth: true; text: modelData.label; font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary; elide: Text.ElideRight }
                                            Rectangle {
                                                visible: fromXeno
                                                height: 18; width: origLbl.implicitWidth + 8; radius: 2
                                                HoverHandler { id: originHover }
                                                ToolTip.visible: originHover.hovered
                                                ToolTip.text: modelData.origin
                                                color: Qt.rgba(0.96, 0.62, 0.04, 0.25); border.width: 1; border.color: "#F59E0B"
                                                Text { id: origLbl; anchors.centerIn: parent; text: qsTr("Xeno"); font.pixelSize: 10; font.bold: true; color: "#FDE68A" }
                                            }
                                            Text { text: (liveStr >= 0 ? "+" : "") + liveStr.toFixed(1); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: pinCol }
                                            Rectangle {
                                                height: 20; width: locLbl.implicitWidth + 10; radius: 3
                                                color: root.cellCol; border.width: 1; border.color: "#38BDF8"
                                                Text { id: locLbl; anchors.centerIn: parent; text: qsTr("Locate"); font.pixelSize: 10; font.bold: true; color: "#7DD3FC" }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.locateSculptPin(modelData.id) }
                                            }
                                            Rectangle {
                                                height: 20; width: lkTxt.implicitWidth + 10; radius: 3
                                                color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.25) : root.panelCol
                                                border.width: 1; border.color: isLocked ? pinCol : root.borderCol
                                                Text { id: lkTxt; anchors.centerIn: parent; text: isLocked ? qsTr("Lock") : qsTr("Arm"); font.pixelSize: 10; font.bold: isLocked; color: isLocked ? pinCol : theme.textMuted }
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.toggleSculptPinLock(modelData.id) }
                                            }
                                            Text {
                                                text: "×"; font.pixelSize: 15; font.bold: true; color: theme.textMuted
                                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.removeSculptPin(modelData.id) }
                                            }
                                        }

                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 4
                                            Text { text: "⊘"; font.family: "monospace"; font.pixelSize: 10; color: "#818CF8" }
                                            Slider {
                                                id: pinSlider
                                                Layout.fillWidth: true; implicitHeight: 16
                                                from: -1.8; to: 2.0; stepSize: 0.1; value: liveStr
                                                onMoved: { liveStr = value; flight.setSculptPinStrength(modelData.id, value, false) }
                                                onPressedChanged: { if (!pressed) flight.setSculptPinStrength(modelData.id, liveStr, true) }
                                            }
                                            Text { text: "▲"; font.family: "monospace"; font.pixelSize: 10; color: "#34D399" }
                                        }
                                    }
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                visible: flight.sculptStatus.length > 0
                                text: flight.sculptStatus
                                font.family: "monospace"; font.pixelSize: 10; color: "#6EE7B7"
                                elide: Text.ElideRight
                            }
                        }
                    }

                    // Ranked concepts at the current depth
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: root.cornerRadius
                        color: root.cellCol
                        border.width: 1
                        border.color: root.borderCol
                        clip: true

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Top concepts"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: qsTr("Cosine  ·  %1").arg(root.layerLabelAt(Math.round(flight.depthT)))
                                    font.pixelSize: 11
                                    color: theme.textMuted
                                }
                            }

                            ListView {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                clip: true
                                spacing: 5
                                model: flight.topConcepts

                                delegate: ConceptRow {
                                    surface: flight
                                    accent: root.accentCol
                                    onAddPin: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                }

                                Text {
                                    anchors.centerIn: parent; width: parent.width - 16
                                    visible: flight.topConcepts.length === 0
                                    horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                    text: qsTr("Waiting for live residual tap stream…\nTop-10 resonating Autobrane concepts at the scrubbed layer will appear here.")
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: tools.in3D ? flight.statusText : qsTr("Shift-click to excite  ·  Right-click to ablate")
                                HoverHandler { id: statusHover }
                                ToolTip.visible: truncated && statusHover.hovered
                                ToolTip.text: text
                                font.pixelSize: 11; color: theme.textMuted
                                elide: Text.ElideRight
                            }
                        }
                    }
                }
            }
        }
    }
}

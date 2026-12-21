import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Live Affect Lab (Full LeChatonFat Technical Parity, Runner-Themed Across All 7 Models):
// - Auto-loads persisted steering vector banks (GET /v1/steering?model=<id>)
// - One-click "+ DISCOVER" contrastive extraction (POST /v1/steering/extract) + "+ SEED 8 CORE AFFECTS"
// - Custom center-zero bipolar sliders (- Opposite <-> + Affect) with live GPU hot-swap
// - Layer-band presets + crisp -/+ layer bounds + multi-stream bitmasks (e.g. NemoChonk 3-stream)
// - Live 3-Way (-1.0 / 0.0 / +1.0) side-by-side comparison probe
Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    property string selectedSlug: ""
    property string confirmDeleteSlug: ""
    property string filterText: ""

    readonly property var infoObj: (engine.backends && engine.backends[root.modelId])
                                   ? engine.backends[root.modelId] : ({})
    readonly property int modelLayers: Number(infoObj.num_layers || 40)
    readonly property int modelStreams: Number(infoObj.model_streams || 1)
    readonly property int hiddenDim: Number(infoObj.hidden_dim || 0)
    readonly property var allVectors: {
        var _dep = engine.steeringByModel
        return engine.steeringVectorsFor(root.modelId)
    }
    readonly property int activeCount: {
        var _dep = engine.steeringByModel
        return engine.steeringActiveCountFor(root.modelId)
    }
    readonly property bool hasFieldFocus:
        discoverLabelInput.activeFocus || discoverCueInput.activeFocus ||
        filterInput.activeFocus || probePromptInput.activeFocus

    Component.onCompleted: {
        if (engine.connected) engine.fetchSteering(root.modelId)
    }

    onVisibleChanged: {
        if (visible && engine.connected) engine.fetchSteering(root.modelId)
    }

    Timer {
        id: delTimer
        interval: 2600
        onTriggered: root.confirmDeleteSlug = ""
    }

    Connections {
        target: engine
        function onStatusChanged() {
            if (engine.connected && root.allVectors.length === 0 && (root.infoObj.steering_count || 0) > 0) {
                engine.fetchSteering(root.modelId)
            }
        }
        function onAffectDiscovered(mid, slug) {
            if (mid === root.modelId) {
                root.selectedSlug = slug
                discoverLabelInput.text = ""
                discoverCueInput.text = ""
            }
        }
        function onSteeringChanged() {
            var all = root.allVectors
            if (!all || all.length === 0) { root.selectedSlug = ""; return }
            for (var i = 0; i < all.length; ++i) {
                if (all[i].slug === root.selectedSlug) return
            }
            root.selectedSlug = all[0].slug
        }
    }

    function filteredVectors() {
        var q = root.filterText.trim().toLowerCase()
        var all = root.allVectors || []
        if (!q) return all
        var out = []
        for (var i = 0; i < all.length; ++i) {
            var a = all[i]
            var hay = ((a.label || "") + " " + (a.slug || "") + " " +
                       (a.opposite || "") + " " + (a.description || "")).toLowerCase()
            if (hay.indexOf(q) >= 0) out.push(a)
        }
        return out
    }

    function bandPresets() {
        var L = Math.max(4, root.modelLayers)
        var mid0 = Math.round(L * 0.40)
        var mid1 = Math.min(L - 1, Math.round(L * 0.70))
        var wide0 = Math.round(L * 0.25)
        var wide1 = Math.min(L - 1, Math.round(L * 0.75))
        return [
            { tag: "MID " + mid0 + "-" + mid1,   l0: mid0,  l1: mid1 },
            { tag: "WIDE " + wide0 + "-" + wide1, l0: wide0, l1: wide1 },
            { tag: "ALL 0-" + (L - 1),           l0: 0,     l1: L - 1 }
        ]
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // ── TOP CONTROL STRIP ────────────────────────────────────────────────────────────────────
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Rectangle {
                width: 7; height: 7; radius: 4
                color: root.activeCount > 0 ? "#34d399" : theme.textMuted
            }
            Text {
                text: "AFFECT LAB · " + root.displayName.toUpperCase() + " · " + root.modelLayers + "L" +
                      (root.modelStreams > 1 ? (" / " + root.modelStreams + "-STREAM WIDE RESID") : "") +
                      (root.allVectors.length > 0 ? (" · " + root.allVectors.length + " VEC") : "")
                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textPrimary
            }

            // + SEED 8 CORE AFFECTS
            Rectangle {
                readonly property bool ready: engine.connected && !engine.steeringBusy
                implicitHeight: 24; implicitWidth: seedLbl.implicitWidth + 16; radius: 4
                color: ready ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16) : root.cellCol
                border.width: 1
                border.color: ready ? root.accentCol : root.borderCol
                Text {
                    id: seedLbl
                    anchors.centerIn: parent
                    text: "+ SEED 8 CORE AFFECTS"
                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                    color: parent.ready ? root.secondaryCol : theme.textMuted
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: parent.ready ? Qt.PointingHandCursor : Qt.ArrowCursor
                    enabled: parent.ready
                    onClicked: engine.seedCoreAffects(root.modelId)
                }
            }

            // REFRESH BANK
            Rectangle {
                implicitHeight: 24; implicitWidth: refLbl.implicitWidth + 14; radius: 4
                color: root.cellCol; border.width: 1; border.color: root.borderCol
                Text { id: refLbl; anchors.centerIn: parent; text: "SYNC BANK"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: engine.fetchSteering(root.modelId)
                }
            }

            Item { Layout.fillWidth: true }

            Text {
                visible: engine.steeringApplyMs >= 0
                font.family: "monospace"; font.pixelSize: 10; color: "#6ee7b7"
                text: "HOT-SWAP " + engine.steeringApplyMs.toFixed(2) + " ms"
            }

            // RESET [0]
            Rectangle {
                implicitHeight: 24; implicitWidth: 88; radius: 4
                color: Qt.rgba(0.50, 0.11, 0.11, 0.28)
                border.width: 1; border.color: "#7f1d1d"
                Text {
                    anchors.centerIn: parent
                    text: "RESET [0]"
                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#fca5a5"
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: engine.resetSteering(root.modelId)
                }
            }
        }

        // ── ONE-CLICK DISCOVER CONCEPT + FILTER BAR ──────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: engine.steeringStatus.length > 0 ? 64 : 40
            radius: 5
            color: root.panelCol
            border.width: 1
            border.color: engine.steeringBusy ? root.accentCol : root.borderCol

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 6
                spacing: 4

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    // Label / Opposite input
                    Rectangle {
                        Layout.preferredWidth: 210
                        Layout.preferredHeight: 28
                        radius: 4
                        color: root.cellCol
                        border.width: 1
                        border.color: discoverLabelInput.activeFocus ? root.accentCol : root.borderCol
                        TextInput {
                            id: discoverLabelInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            enabled: engine.connected && !engine.steeringBusy
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                            selectByMouse: true
                            onAccepted: if (text.trim().length > 0) engine.discoverAffect(root.modelId, text, discoverCueInput.text)
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: discoverLabelInput.text.length === 0
                            text: "New affect (e.g. Nostalgia / Modern)..."
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            elide: Text.ElideRight
                        }
                    }

                    // Cue input
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        radius: 4
                        color: root.cellCol
                        border.width: 1
                        border.color: discoverCueInput.activeFocus ? root.accentCol : root.borderCol
                        TextInput {
                            id: discoverCueInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            enabled: engine.connected && !engine.steeringBusy
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                            selectByMouse: true
                            onAccepted: if (discoverLabelInput.text.trim().length > 0) engine.discoverAffect(root.modelId, discoverLabelInput.text, text)
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: discoverCueInput.text.length === 0
                            text: "Behavioral cue (optional, e.g. 'wistful memory vs sharp present')"
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            elide: Text.ElideRight
                        }
                    }

                    // + DISCOVER button
                    Rectangle {
                        id: discBtn
                        readonly property bool ready: engine.connected && !engine.steeringBusy && discoverLabelInput.text.trim().length > 0
                        Layout.preferredHeight: 28; Layout.preferredWidth: 108; radius: 4
                        color: ready ? root.accentCol : root.cellCol
                        border.width: 1; border.color: ready ? root.accentCol : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: discBtn.ready ? root.accentFgCol : theme.textMuted
                            text: engine.steeringBusy ? "WORKING..." : "+ DISCOVER"
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: discBtn.ready ? Qt.PointingHandCursor : Qt.ArrowCursor
                            enabled: discBtn.ready
                            onClicked: engine.discoverAffect(root.modelId, discoverLabelInput.text, discoverCueInput.text)
                        }
                    }

                    Rectangle { Layout.preferredWidth: 1; Layout.preferredHeight: 20; color: root.borderCol }

                    // Filter affects input
                    Rectangle {
                        Layout.preferredWidth: 150
                        Layout.preferredHeight: 28
                        radius: 4
                        color: root.cellCol
                        border.width: 1
                        border.color: filterInput.activeFocus ? root.secondaryCol : root.borderCol
                        TextInput {
                            id: filterInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                            selectByMouse: true
                            onTextChanged: root.filterText = text
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: filterInput.text.length === 0
                            text: "Filter affects..."
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                        }
                    }
                }

                // Inline extraction status strip
                RowLayout {
                    visible: engine.steeringStatus.length > 0
                    Layout.fillWidth: true
                    spacing: 6
                    Rectangle {
                        width: 6; height: 6; radius: 3
                        color: engine.steeringBusy ? root.accentCol : "#34d399"
                    }
                    Text {
                        Layout.fillWidth: true
                        text: engine.steeringStatus
                        font.family: "monospace"; font.pixelSize: 9
                        color: engine.steeringBusy ? theme.textPrimary : "#6ee7b7"
                        elide: Text.ElideRight
                    }
                    Text {
                        visible: !engine.steeringBusy
                        text: "×"
                        font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.clearSteeringStatus() }
                    }
                }
            }
        }

        // ── BIPOLAR AFFECT SLIDERS LIST ──────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 5
            color: root.groundCol
            border.width: 1; border.color: root.borderCol
            clip: true

            Text {
                anchors.centerIn: parent
                visible: root.allVectors.length === 0
                horizontalAlignment: Text.AlignHCenter
                font.family: "monospace"; font.pixelSize: 11
                color: theme.textMuted
                text: qsTr("No steering vectors loaded for %1 yet.\nClick '+ SEED 8 CORE AFFECTS' above or type any concept into '+ DISCOVER' to extract live residual directions.").arg(root.displayName)
            }

            ListView {
                id: affectList
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                spacing: 7
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                model: {
                    var _d1 = root.allVectors
                    var _d2 = root.filterText
                    return root.filteredVectors()
                }

                delegate: Rectangle {
                    id: affectCard
                    required property var modelData
                    readonly property bool isSel: root.selectedSlug === modelData.slug
                    readonly property double strengthVal: Number(modelData.strength || 0)
                    readonly property double minS: modelData.rms_distributed === true ? -1.5 : -2.0
                    readonly property double maxS: modelData.rms_distributed === true ? 1.5 : 2.0
                    readonly property int lStart: Number(modelData.layer_start || 0)
                    readonly property int lEnd: Number(modelData.layer_end !== undefined && modelData.layer_end >= 0 ? modelData.layer_end : (root.modelLayers - 1))
                    readonly property int sMask: Number(modelData.stream_mask !== undefined ? modelData.stream_mask : 7)

                    width: ListView.view.width
                    height: isSel ? 114 : 84
                    radius: 5
                    color: isSel ? Qt.tint(root.cellCol, Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.08)) : root.cellCol
                    border.width: 1
                    border.color: Math.abs(strengthVal) >= 0.02 ? root.accentCol
                                : (isSel ? Qt.lighter(root.borderCol, 1.45) : root.borderCol)

                    Behavior on height { NumberAnimation { duration: 120 } }

                    MouseArea {
                        anchors.fill: parent
                        z: 0
                        onClicked: root.selectedSlug = affectCard.modelData.slug
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 4
                        z: 1

                        // Header Row: Label + RMS-DIST badge + Meta + Numeric Strength + DEL?
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 7

                            Text {
                                text: affectCard.modelData.label || affectCard.modelData.slug
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary
                            }
                            Rectangle {
                                visible: affectCard.modelData.rms_distributed === true
                                implicitWidth: rmsBadge.implicitWidth + 8; implicitHeight: 16; radius: 3
                                color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16)
                                border.width: 1; border.color: root.accentCol
                                Text { id: rmsBadge; anchors.centerIn: parent; text: "RMS-DIST"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textPrimary }
                            }
                            Text {
                                text: "L" + affectCard.lStart + "–L" + affectCard.lEnd +
                                      (Number(affectCard.modelData.snr || 0) > 0 ? ("  ·  SNR " + Number(affectCard.modelData.snr).toFixed(2)) : "") +
                                      (affectCard.modelData.description ? ("  ·  " + affectCard.modelData.description) : "")
                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Text {
                                text: (affectCard.strengthVal > 0 ? "+" : "") + affectCard.strengthVal.toFixed(2)
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                color: affectCard.strengthVal > 0.02 ? "#34d399"
                                     : (affectCard.strengthVal < -0.02 ? "#fbbf24" : theme.textMuted)
                            }
                            Rectangle {
                                id: delBtn
                                readonly property bool armed: root.confirmDeleteSlug === affectCard.modelData.slug
                                Layout.preferredHeight: 18
                                Layout.preferredWidth: armed ? 42 : 20
                                radius: 3
                                color: armed ? "#450a0a" : "transparent"
                                border.width: 1; border.color: armed ? "#dc2626" : root.borderCol
                                Text {
                                    anchors.centerIn: parent
                                    text: delBtn.armed ? "DEL?" : "×"
                                    font.family: "monospace"
                                    font.pixelSize: delBtn.armed ? 8 : 11
                                    font.bold: delBtn.armed
                                    color: delBtn.armed ? "#fca5a5" : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (root.confirmDeleteSlug === affectCard.modelData.slug) {
                                            delTimer.stop()
                                            root.confirmDeleteSlug = ""
                                            engine.deleteSteeringSlug(root.modelId, affectCard.modelData.slug)
                                        } else {
                                            root.confirmDeleteSlug = affectCard.modelData.slug
                                            delTimer.restart()
                                        }
                                    }
                                }
                            }
                        }

                        // Dominant Residual Channels Row
                        Text {
                            Layout.fillWidth: true
                            text: {
                                var cs = affectCard.modelData.top_channels_str || ""
                                if (cs.length > 0) return "CHANNELS: " + cs
                                return "RESIDUAL: L" + affectCard.lStart + "–L" + affectCard.lEnd +
                                       " (" + (affectCard.modelData.hidden_dim || root.hiddenDim || "—") + "D)"
                            }
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; opacity: 0.85
                            elide: Text.ElideRight
                        }

                        // Custom Crisp Center-Zero Bipolar Track Slider: − Opposite <===[]===> + Label
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8

                            Text {
                                text: "− " + (affectCard.modelData.opposite || "Opposite").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 9; color: "#f59e0b"
                                Layout.preferredWidth: 136; elide: Text.ElideRight
                            }

                            Item {
                                id: bipolarTrack
                                Layout.fillWidth: true
                                Layout.preferredHeight: 22

                                readonly property double normPos: (affectCard.strengthVal - affectCard.minS) / Math.max(0.01, affectCard.maxS - affectCard.minS)
                                readonly property double zeroPos: (0.0 - affectCard.minS) / Math.max(0.01, affectCard.maxS - affectCard.minS)

                                // Rail background
                                Rectangle {
                                    anchors.verticalCenter: parent.verticalCenter
                                    anchors.left: parent.left; anchors.right: parent.right
                                    height: 4; radius: 2
                                    color: root.groundCol
                                    border.width: 1; border.color: root.borderCol

                                    // Active bipolar fill from center zero
                                    Rectangle {
                                        y: 0; height: parent.height; radius: 2
                                        x: Math.min(bipolarTrack.zeroPos, bipolarTrack.normPos) * parent.width
                                        width: Math.abs(bipolarTrack.normPos - bipolarTrack.zeroPos) * parent.width
                                        color: affectCard.strengthVal >= 0 ? "#34d399" : "#f59e0b"
                                    }

                                    // Center zero notch
                                    Rectangle {
                                        x: bipolarTrack.zeroPos * parent.width - 1
                                        y: -3; width: 2; height: 10
                                        color: theme.textMuted
                                    }
                                }

                                // Crisp technical thumb handle
                                Rectangle {
                                    width: 12; height: 14; radius: 3
                                    x: Math.max(0, Math.min(parent.width - width, bipolarTrack.normPos * parent.width - width * 0.5))
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: Math.abs(affectCard.strengthVal) < 0.02
                                           ? root.panelCol
                                           : (affectCard.strengthVal > 0 ? "#34d399" : "#f59e0b")
                                    border.width: 1
                                    border.color: Math.abs(affectCard.strengthVal) < 0.02 ? root.accentCol : "#ffffff"
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    function commitX(mx) {
                                        root.selectedSlug = affectCard.modelData.slug
                                        var f = Math.max(0.0, Math.min(1.0, mx / Math.max(1.0, width)))
                                        var raw = affectCard.minS + f * (affectCard.maxS - affectCard.minS)
                                        var snapped = Math.round(raw * 20.0) / 20.0
                                        if (Math.abs(snapped) < 0.04) snapped = 0.0
                                        engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                  snapped, affectCard.lStart, affectCard.lEnd,
                                                                  affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                    }
                                    onPressed: function(mouse) { commitX(mouse.x) }
                                    onPositionChanged: function(mouse) { if (pressed) commitX(mouse.x) }
                                    onDoubleClicked: {
                                        root.selectedSlug = affectCard.modelData.slug
                                        engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                  0.0, affectCard.lStart, affectCard.lEnd,
                                                                  affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                    }
                                }
                            }

                            Text {
                                text: "+ " + (affectCard.modelData.label || "").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 9; color: "#34d399"
                                Layout.preferredWidth: 136; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                            }
                        }

                        // Expanded Technical Controls (Layer Band Presets + Steppers + Multi-Stream Mask + RMS-DIST Toggle)
                        RowLayout {
                            visible: affectCard.isSel
                            Layout.fillWidth: true
                            spacing: 5

                            // Multi-stream selector (shown when model has >1 residual stream, e.g. NemoChonk S0/S1/S2)
                            Text {
                                visible: root.modelStreams > 1
                                text: "STREAMS:"
                                font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.modelStreams > 1 ? root.modelStreams : 0
                                delegate: Rectangle {
                                    id: streamPill
                                    readonly property bool on: ((affectCard.sMask >> index) & 1) !== 0
                                    width: 28; height: 18; radius: 3
                                    color: streamPill.on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.panelCol
                                    border.width: 1; border.color: streamPill.on ? root.accentCol : root.borderCol
                                    Text {
                                        anchors.centerIn: parent; text: "S" + index
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: streamPill.on
                                        color: streamPill.on ? theme.textPrimary : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var nm = affectCard.sMask ^ (1 << index)
                                            if (nm === 0) nm = (1 << index)
                                            engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                      affectCard.strengthVal, affectCard.lStart, affectCard.lEnd,
                                                                      nm, affectCard.modelData.rms_distributed === true)
                                        }
                                    }
                                }
                            }

                            // RMS-DIST toggle pill
                            Rectangle {
                                id: rmsPill
                                readonly property bool on: affectCard.modelData.rms_distributed === true
                                implicitWidth: rmsTogTxt.implicitWidth + 10; height: 18; radius: 3
                                color: rmsPill.on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22) : root.panelCol
                                border.width: 1; border.color: rmsPill.on ? root.secondaryCol : root.borderCol
                                Text { id: rmsTogTxt; anchors.centerIn: parent; text: rmsPill.on ? "RMS:ON" : "RMS:OFF"; font.family: "monospace"; font.pixelSize: 8; color: rmsPill.on ? theme.textPrimary : theme.textMuted }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, affectCard.lEnd,
                                                                         affectCard.sMask, !rmsPill.on)
                                }
                            }

                            // Compact layer bounds steppers (no bloated Material SpinBox!)
                            Text { text: "L0:"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            Rectangle {
                                width: 16; height: 18; radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                         affectCard.strengthVal, Math.max(0, affectCard.lStart - 1), affectCard.lEnd,
                                                                         affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                }
                            }
                            Text { text: String(affectCard.lStart); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary }
                            Rectangle {
                                width: 16; height: 18; radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                         affectCard.strengthVal, Math.min(affectCard.lEnd, affectCard.lStart + 1), affectCard.lEnd,
                                                                         affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                }
                            }

                            Text { text: "L1:"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            Rectangle {
                                width: 16; height: 18; radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, Math.max(affectCard.lStart, affectCard.lEnd - 1),
                                                                         affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                }
                            }
                            Text { text: String(affectCard.lEnd); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary }
                            Rectangle {
                                width: 16; height: 18; radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, Math.min(root.modelLayers - 1, affectCard.lEnd + 1),
                                                                         affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                }
                            }

                            Item { Layout.fillWidth: true }

                            // Layer Band Presets
                            Text { text: "BAND:"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            Repeater {
                                model: root.bandPresets()
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool activeBand: (affectCard.lStart === modelData.l0 && affectCard.lEnd === modelData.l1)
                                    implicitWidth: bandLbl.implicitWidth + 10; height: 18; radius: 3
                                    color: activeBand ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.panelCol
                                    border.width: 1; border.color: activeBand ? root.accentCol : root.borderCol
                                    Text {
                                        id: bandLbl; anchors.centerIn: parent; text: modelData.tag
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: activeBand
                                        color: activeBand ? theme.textPrimary : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: engine.updateSteeringSlug(root.modelId, affectCard.modelData.slug,
                                                                             affectCard.strengthVal, modelData.l0, modelData.l1,
                                                                             affectCard.sMask, affectCard.modelData.rms_distributed === true)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── LIVE 3-WAY (−1.0 / 0.0 / +1.0) COMPARISON PROBE PANEL ────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 172
            radius: 5
            color: root.panelCol
            border.width: 1; border.color: root.borderCol
            clip: true

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 4
                        color: root.cellCol; border.width: 1
                        border.color: probePromptInput.activeFocus ? root.accentCol : root.borderCol
                        TextInput {
                            id: probePromptInput
                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                            verticalAlignment: Text.AlignVCenter
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                            selectByMouse: true
                            text: "Your tea spilled right before a video call. Two sentences."
                        }
                    }

                    Rectangle {
                        id: probeBtn
                        readonly property bool canProbe: engine.connected && !engine.threeWayBusy && root.selectedSlug.length > 0
                        Layout.preferredHeight: 28; Layout.preferredWidth: 164; radius: 4
                        color: canProbe ? root.accentCol : root.cellCol
                        border.width: 1; border.color: canProbe ? root.accentCol : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: probeBtn.canProbe ? root.accentFgCol : theme.textMuted
                            text: engine.threeWayBusy ? "PROBING -1/0/+1..."
                                : ("PROBE " + (root.selectedSlug || "AFFECT").toUpperCase())
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: probeBtn.canProbe ? Qt.PointingHandCursor : Qt.ArrowCursor
                            enabled: probeBtn.canProbe
                            onClicked: engine.runThreeWayProbe(root.modelId, root.selectedSlug, probePromptInput.text, 96)
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    Repeater {
                        model: [
                            { tag: "−1.0 OPPOSITE", col: "#fbbf24", body: engine.threeWayNeg },
                            { tag: "0.0 BASELINE",  col: "#c7a6ad", body: engine.threeWayNeu },
                            { tag: "+1.0 POSITIVE", col: "#34d399", body: engine.threeWayPos }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: root.cellCol
                            border.width: 1; border.color: root.borderCol
                            clip: true

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 6
                                spacing: 3
                                Text {
                                    text: modelData.tag
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: modelData.col
                                }
                                ScrollView {
                                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                    TextArea {
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        font.pixelSize: 11
                                        color: theme.textPrimary
                                        background: Item {}
                                        text: modelData.body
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

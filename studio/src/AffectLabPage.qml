import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Live Affect Lab (Full LeChatonFat Technical Parity, Runner-Themed Across All 7 Models):
// - Auto-loads persisted steering vector banks (GET /v1/steering?model=<id>)
// - One-click "+ Discover" contrastive extraction (POST /v1/steering/extract) + "+ SEED 8 CORE AFFECTS"
// - Custom center-zero bipolar sliders (- Opposite <-> + Affect) with live GPU hot-swap
// - Layer-band presets + crisp -/+ layer bounds + multi-stream bitmasks (e.g. NemoChonk 3-stream)
// - Live 3-Way (-1.0 / 0.0 / +1.0) side-by-side comparison probe
Item {
    id: root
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

    property string viewMode: "split"   // "split" | "starchart" | "steering"
    property string selectedSlug: ""
    property string activeDragSlug: ""
    property string confirmDeleteSlug: ""
    property string filterText: ""
    property bool showTransferPanel: false
    property bool transferOverwrite: true
    property bool showAllRunners: false

    readonly property var infoObj: (engine.backends && engine.backends[root.modelId])
                                   ? engine.backends[root.modelId] : ({})
    readonly property int modelLayers: Number(infoObj.num_layers || 40)
    readonly property int modelStreams: Number(infoObj.model_streams || 1)
    readonly property int hiddenDim: Number(infoObj.hidden_dim || 0)
    readonly property var allVectors: {
        var _dep = engine.steeringByModel
        return engine.steeringVectorsFor(root.modelId)
    }
    readonly property var allRunners: {
        var _dep = engine.steeringRunnersByModel
        return engine.steeringRunnersFor(root.modelId)
    }
    readonly property int activeCount: {
        var _dep = engine.steeringByModel
        return engine.steeringActiveCountFor(root.modelId)
    }
    readonly property bool hasFieldFocus:
        discoverLabelInput.activeFocus || discoverCueInput.activeFocus ||
        filterInput.activeFocus || probePromptInput.activeFocus ||
        transferPathInput.activeFocus || emotionPanel.hasFieldFocus

    Component.onCompleted: {
        syncAffectModel()
        if (engine.connected) engine.fetchSteering(root.modelId)
    }

    onVisibleChanged: {
        if (visible && engine.connected) engine.fetchSteering(root.modelId)
    }

    onFilterTextChanged: syncAffectModel()
    onModelIdChanged: syncAffectModel()

    ListModel { id: affectModel }

    function syncAffectModel() {
        var next = root.filteredVectors() || []
        var sameOrder = (affectModel.count === next.length)
        if (sameOrder) {
            for (var i = 0; i < next.length; ++i) {
                if (affectModel.get(i).slug !== String(next[i].slug || "")) {
                    sameOrder = false
                    break
                }
            }
        }
        if (sameOrder) {
            // Update rows in-place so ListView NEVER destroys delegates, cancels drags, or resets contentY!
            for (var j = 0; j < next.length; ++j) {
                var item = next[j]
                var sl = String(item.slug || "")
                var cur = affectModel.get(j)
                if (sl !== root.activeDragSlug) {
                    var ns = Number(item.strength || 0)
                    if (Math.abs(cur.strength - ns) > 1e-6) affectModel.setProperty(j, "strength", ns)
                }
                var nl0 = Number(item.layer_start || 0)
                var nl1 = Number(item.layer_end !== undefined && item.layer_end >= 0 ? item.layer_end : (root.modelLayers - 1))
                var nsm = Number(item.stream_mask !== undefined ? item.stream_mask : 7)
                var nrms = (item.rms_distributed === true)
                var nsnr = Number(item.snr || 0)
                var nhd = Number(item.hidden_dim || 0)
                var nlbl = String(item.label || sl)
                var nopp = String(item.opposite || "Opposite")
                var ndesc = String(item.description || "")
                var nch = String(item.top_channels_str || "")
                if (cur.layer_start !== nl0) affectModel.setProperty(j, "layer_start", nl0)
                if (cur.layer_end !== nl1) affectModel.setProperty(j, "layer_end", nl1)
                if (cur.stream_mask !== nsm) affectModel.setProperty(j, "stream_mask", nsm)
                if (cur.rms_distributed !== nrms) affectModel.setProperty(j, "rms_distributed", nrms)
                if (Math.abs(cur.snr - nsnr) > 1e-6) affectModel.setProperty(j, "snr", nsnr)
                if (cur.hidden_dim !== nhd) affectModel.setProperty(j, "hidden_dim", nhd)
                if (cur.label !== nlbl) affectModel.setProperty(j, "label", nlbl)
                if (cur.opposite !== nopp) affectModel.setProperty(j, "opposite", nopp)
                if (cur.description !== ndesc) affectModel.setProperty(j, "description", ndesc)
                if (cur.top_channels_str !== nch) affectModel.setProperty(j, "top_channels_str", nch)
            }
            return
        }

        // Structural change (added/removed/filtered): preserve scroll offset
        var savedY = affectList ? affectList.contentY : 0
        affectModel.clear()
        for (var k = 0; k < next.length; ++k) {
            var it = next[k]
            var slugStr = String(it.slug || "")
            affectModel.append({
                slug: slugStr,
                label: String(it.label || slugStr),
                opposite: String(it.opposite || "Opposite"),
                description: String(it.description || ""),
                top_channels_str: String(it.top_channels_str || ""),
                strength: Number(it.strength || 0),
                snr: Number(it.snr || 0),
                layer_start: Number(it.layer_start || 0),
                layer_end: Number(it.layer_end !== undefined && it.layer_end >= 0 ? it.layer_end : (root.modelLayers - 1)),
                stream_mask: Number(it.stream_mask !== undefined ? it.stream_mask : 7),
                hidden_dim: Number(it.hidden_dim || 0),
                rms_distributed: (it.rms_distributed === true)
            })
        }
        if (affectList && savedY > 0) {
            affectList.contentY = Math.min(savedY, Math.max(0, affectList.contentHeight - affectList.height))
        }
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
            syncAffectModel()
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
                width: 7; height: 7; radius: 0
                color: root.activeCount > 0 ? theme.emerald : theme.textMuted
            }
            Text {
                text: qsTr("Affect") + "  ·  " + root.modelLayers + "L"
                      + (root.modelStreams > 1 ? qsTr("  ·  %1S").arg(root.modelStreams) : "")
                      + qsTr("  ·  %1 vec").arg(root.allVectors.length)
                font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                Layout.minimumWidth: 0
                elide: Text.ElideRight
            }

            // Layout mode pills: Split (Starchart + Steering) | Starchart | Steering
            Row {
                spacing: 3
                Repeater {
                    model: [
                        { id: "split",     tag: qsTr("Split") },
                        { id: "starchart", tag: qsTr("Starchart") },
                        { id: "steering",  tag: qsTr("Steering") }
                    ]
                    delegate: Rectangle {
                        required property var modelData
                        readonly property bool on: root.viewMode === modelData.id
                        implicitHeight: 22; implicitWidth: vmTxt.implicitWidth + 12; radius: 0
                        color: on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22) : root.cellCol
                        border.width: 1; border.color: on ? root.accentCol : root.borderCol
                        Text {
                            id: vmTxt; anchors.centerIn: parent; text: modelData.tag
                            font.family: "monospace"; font.pixelSize: 10; font.bold: on
                            color: on ? theme.textPrimary : theme.textMuted
                        }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onClicked: root.viewMode = modelData.id
                        }
                    }
                }
            }

            StudioButton {
                enabled: engine.connected && !engine.steeringBusy
                text: qsTr("Seed 8 core affects")
                compact: true
                accent: root.accentCol
                onClicked: engine.seedCoreAffects(root.modelId)
            }
            StudioButton {
                text: qsTr("Sync bank")
                compact: true
                onClicked: engine.fetchSteering(root.modelId)
            }
            StudioButton {
                text: root.showTransferPanel ? qsTr("Close Import/Export") : qsTr("Import / Export")
                compact: true
                active: root.showTransferPanel
                accent: root.showTransferPanel ? root.accentCol : theme.borderStrong
                onClicked: {
                    root.showTransferPanel = !root.showTransferPanel
                    if (root.showTransferPanel && engine.connected) {
                        engine.fetchSteeringRunners(root.modelId)
                    }
                }
            }
            Item { Layout.fillWidth: true }

            Text {
                visible: engine.steeringApplyMs >= 0
                font.family: "monospace"; font.pixelSize: 12; color: theme.emerald
                text: "Applied in " + engine.steeringApplyMs.toFixed(2) + " ms"
            }

            // RESET [0]
            Rectangle {
                implicitHeight: 24; implicitWidth: 88; radius: 0
                color: Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, theme.lightMode ? 0.14 : 0.24)
                border.width: 1; border.color: theme.crimson
                Text {
                    anchors.centerIn: parent
                    text: "Reset [0]"
                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.crimson
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: engine.resetSteering(root.modelId)
                }
            }
        }

        // ── IMPORT / EXPORT DRAWER (OLD RUNNERS: QWUNNER, LECHATONFAT + FILES/FOLDERS) ───────────
        Rectangle {
            visible: root.showTransferPanel
            Layout.fillWidth: true
            implicitHeight: transferCol.implicitHeight + 16
            radius: 0
            color: root.panelCol
            border.width: 1
            border.color: root.accentCol

            ColumnLayout {
                id: transferCol
                anchors.left: parent.left; anchors.right: parent.right
                anchors.top: parent.top; anchors.margins: 8
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Text {
                        text: qsTr("Import / Export Affects")
                        font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary
                    }
                    Text {
                        text: qsTr("Sync with old model runners (Qwunner, LeChatonFat) or portable JSON files/folders")
                        font.pixelSize: 11; color: theme.textMuted
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    // Overwrite toggle chip
                    Rectangle {
                        implicitHeight: 22; implicitWidth: overwriteTxt.implicitWidth + 14; radius: 0
                        color: root.transferOverwrite
                               ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.20)
                               : root.cellCol
                        border.width: 1
                        border.color: root.transferOverwrite ? root.accentCol : root.borderCol
                        Text {
                            id: overwriteTxt
                            anchors.centerIn: parent
                            text: root.transferOverwrite ? qsTr("Overwrite: ON") : qsTr("Overwrite: OFF")
                            font.family: "monospace"; font.pixelSize: 10
                            color: root.transferOverwrite ? theme.textPrimary : theme.textMuted
                        }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onClicked: root.transferOverwrite = !root.transferOverwrite
                        }
                    }
                    StudioButton {
                        text: root.showAllRunners ? qsTr("Matching runner") : qsTr("All runners")
                        compact: true
                        onClicked: root.showAllRunners = !root.showAllRunners
                    }
                    StudioButton {
                        text: qsTr("Rescan")
                        compact: true
                        onClicked: engine.fetchSteeringRunners(root.modelId)
                    }
                }

                // Legacy runner rows
                Repeater {
                    model: {
                        var list = root.allRunners || []
                        if (root.showAllRunners) return list
                        var matched = []
                        for (var i = 0; i < list.length; ++i) {
                            if (list[i].matches_model) matched.push(list[i])
                        }
                        return matched.length > 0 ? matched : list
                    }
                    delegate: Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 34
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: modelData.matches_model ? root.accentCol : root.borderCol

                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                            spacing: 8

                            Rectangle {
                                width: 6; height: 6; radius: 0
                                color: modelData.exists ? theme.emerald : theme.textMuted
                            }
                            Text {
                                text: modelData.display_name || modelData.id
                                font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            Text {
                                text: (modelData.vectors_dir || "")
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                elide: Text.ElideMiddle
                                Layout.fillWidth: true
                            }
                            Text {
                                text: modelData.same_as_autobrane
                                      ? qsTr("shared dir · %1 vecs").arg(modelData.vector_count || 0)
                                      : (modelData.exists
                                         ? qsTr("%1 vecs (%2 new)").arg(modelData.vector_count || 0).arg(modelData.new_count || 0)
                                         : qsTr("dir not found"))
                                font.family: "monospace"; font.pixelSize: 10
                                color: (modelData.new_count || 0) > 0 ? theme.emerald : theme.textMuted
                            }
                            StudioButton {
                                enabled: engine.connected && !engine.steeringBusy && Boolean(modelData.exists) && (modelData.vector_count || 0) > 0
                                text: qsTr("Import → Autobrane")
                                compact: true
                                accent: root.accentCol
                                onClicked: engine.importAffectsFromRunner(root.modelId, modelData.id, root.transferOverwrite, false)
                            }
                            StudioButton {
                                enabled: engine.connected && !engine.steeringBusy && root.allVectors.length > 0
                                text: qsTr("Export → %1").arg(modelData.display_name || modelData.id)
                                compact: true
                                onClicked: engine.exportAffectsToRunner(root.modelId, modelData.id, root.transferOverwrite, true)
                            }
                        }
                    }
                }

                // Custom file / folder path import & export
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 26
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: transferPathInput.activeFocus ? root.accentCol : root.borderCol
                        clip: true
                        TextInput {
                            id: transferPathInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            enabled: engine.connected && !engine.steeringBusy
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: transferPathInput.text.length === 0
                            text: qsTr("Custom file (.json bundle / affect) or folder path (e.g. ~/affects.json or ~/.local/share/qwunner/vectors)")
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            elide: Text.ElideRight
                        }
                    }
                    StudioButton {
                        enabled: engine.connected && !engine.steeringBusy && transferPathInput.text.trim().length > 0
                        text: qsTr("Import path")
                        compact: true
                        onClicked: engine.importAffectsFromPath(root.modelId, transferPathInput.text, root.transferOverwrite)
                    }
                    StudioButton {
                        enabled: engine.connected && !engine.steeringBusy && root.allVectors.length > 0 && transferPathInput.text.trim().length > 0
                        text: qsTr("Export path")
                        compact: true
                        onClicked: engine.exportAffectsToPath(root.modelId, transferPathInput.text, false, root.transferOverwrite)
                    }
                }
            }
        }

        // ── MAIN SPLIT WORKSPACE: EMOTION STARCHART (LEFT) + STEERING BANK (RIGHT) ───────────────
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            EmotionStarchartPanel {
                id: emotionPanel
                visible: root.viewMode !== "steering"
                Layout.fillHeight: true
                Layout.fillWidth: root.viewMode === "starchart"
                Layout.preferredWidth: root.viewMode === "starchart"
                                       ? root.width
                                       : Math.max(400, Math.min(540, root.width * 0.44))
                modelId: root.modelId
                displayName: root.displayName
                tapSource: root.tapSource
                pageActive: root.pageActive
                groundCol: root.groundCol
                panelCol: root.panelCol
                cellCol: root.cellCol
                borderCol: root.borderCol
                accentCol: root.accentCol
                secondaryCol: root.secondaryCol
                accentFgCol: root.accentFgCol
            }

            ColumnLayout {
                visible: root.viewMode !== "starchart"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.fillHeight: true
                spacing: 8

        // ── ONE-CLICK DISCOVER CONCEPT + FILTER BAR ──────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: engine.steeringStatus.length > 0 ? 64 : 40
            radius: 0
            clip: true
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
                        Layout.preferredWidth: 165
                        Layout.minimumWidth: 100
                        Layout.preferredHeight: 28
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: discoverLabelInput.activeFocus ? root.accentCol : root.borderCol
                        clip: true
                        TextInput {
                            id: discoverLabelInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            enabled: engine.connected && !engine.steeringBusy
                            font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                            onAccepted: if (text.trim().length > 0) engine.discoverAffect(root.modelId, text, discoverCueInput.text)
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: discoverLabelInput.text.length === 0
                            text: "New affect (e.g. Nostalgia / Modern)..."
                            font.pixelSize: 12; color: theme.textMuted
                            elide: Text.ElideRight
                        }
                    }

                    // Cue input
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 70
                        Layout.preferredHeight: 28
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: discoverCueInput.activeFocus ? root.accentCol : root.borderCol
                        clip: true
                        TextInput {
                            id: discoverCueInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            enabled: engine.connected && !engine.steeringBusy
                            font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                            onAccepted: if (discoverLabelInput.text.trim().length > 0) engine.discoverAffect(root.modelId, discoverLabelInput.text, text)
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: discoverCueInput.text.length === 0
                            text: "Behavioral cue (optional, e.g. 'wistful memory vs sharp present')"
                            font.pixelSize: 12; color: theme.textMuted
                            elide: Text.ElideRight
                        }
                    }

                    // + DISCOVER button
                    Rectangle {
                        id: discBtn
                        readonly property bool ready: engine.connected && !engine.steeringBusy && discoverLabelInput.text.trim().length > 0
                        Layout.preferredHeight: 28; Layout.preferredWidth: 108; radius: 0
                        color: ready ? root.accentCol : root.cellCol
                        border.width: 1; border.color: ready ? root.accentCol : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 12; font.bold: true
                            color: discBtn.ready ? root.accentFgCol : theme.textMuted
                            text: engine.steeringBusy ? "Working…" : "+ Discover"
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
                        radius: 0
                        color: root.cellCol
                        border.width: 1
                        border.color: filterInput.activeFocus ? root.secondaryCol : root.borderCol
                        clip: true
                        TextInput {
                            id: filterInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                            onTextChanged: root.filterText = text
                        }
                        Text {
                            anchors.fill: parent; anchors.leftMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            visible: filterInput.text.length === 0
                            text: "Filter affects..."
                            font.pixelSize: 12; color: theme.textMuted
                        }
                    }
                }

                // Inline extraction status strip
                RowLayout {
                    visible: engine.steeringStatus.length > 0
                    Layout.fillWidth: true
                    spacing: 6
                    Rectangle {
                        width: 6; height: 6; radius: 0
                        color: engine.steeringBusy ? root.accentCol : theme.emerald
                    }
                    Text {
                        Layout.fillWidth: true
                        text: engine.steeringStatus
                        font.family: "monospace"; font.pixelSize: 11
                        color: engine.steeringBusy ? theme.textPrimary : theme.emerald
                        elide: Text.ElideRight
                    }
                    Text {
                        visible: !engine.steeringBusy
                        text: "×"
                        font.pixelSize: 12; color: theme.textMuted
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.clearSteeringStatus() }
                    }
                }
            }
        }

        // ── BIPOLAR AFFECT SLIDERS LIST ──────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 0
            color: root.groundCol
            border.width: 1; border.color: root.borderCol
            clip: true

            Text {
                anchors.centerIn: parent
                visible: root.allVectors.length === 0
                horizontalAlignment: Text.AlignHCenter
                font.family: "monospace"; font.pixelSize: 11
                color: theme.textMuted
                text: qsTr("No steering vectors loaded for %1 yet.\nClick 'Seed 8 core affects' above or type any concept into 'Discover' to extract live residual directions.").arg(root.displayName)
            }

            ListView {
                id: affectList
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                spacing: 7
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
                model: affectModel

                delegate: Rectangle {
                    id: affectCard
                    required property int index
                    required property string slug
                    required property string label
                    required property string opposite
                    required property string description
                    required property string top_channels_str
                    required property double strength
                    required property double snr
                    required property int layer_start
                    required property int layer_end
                    required property int stream_mask
                    required property int hidden_dim
                    required property bool rms_distributed

                    property bool dragging: false
                    property double dragVal: 0.0
                    property double lastSentVal: 999.0

                    readonly property bool isSel: root.selectedSlug === slug
                    readonly property double strengthVal: dragging ? dragVal : strength
                    readonly property double minS: rms_distributed ? -1.5 : -2.0
                    readonly property double maxS: rms_distributed ? 1.5 : 2.0
                    readonly property int lStart: layer_start
                    readonly property int lEnd: layer_end
                    readonly property int sMask: stream_mask

                    function formatStrength(v) {
                        var sign = v > 0.0005 ? "+" : ""
                        var absV = Math.abs(v)
                        var needs3 = Math.abs(Math.round(absV * 100.0) - absV * 100.0) > 0.05
                        return sign + (needs3 ? v.toFixed(3) : v.toFixed(2))
                    }
                    function clampStrength(nextVal) {
                        var clamped = Math.max(affectCard.minS, Math.min(affectCard.maxS, nextVal))
                        var rounded = Math.round(clamped * 1000.0) / 1000.0
                        if (Math.abs(rounded) < 0.003) rounded = 0.0
                        return rounded
                    }
                    function commitStrength(nextVal) {
                        var rounded = clampStrength(nextVal)
                        root.selectedSlug = affectCard.slug
                        if (affectCard.index >= 0 && affectCard.index < affectModel.count) {
                            affectModel.setProperty(affectCard.index, "strength", rounded)
                        }
                        affectCard.lastSentVal = rounded
                        engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                  rounded, affectCard.lStart, affectCard.lEnd,
                                                  affectCard.sMask, affectCard.rms_distributed)
                    }

                    Timer {
                        id: dragSendTimer
                        interval: 45
                        onTriggered: {
                            if (affectCard.dragging && Math.abs(affectCard.dragVal - affectCard.lastSentVal) > 1e-5) {
                                affectCard.lastSentVal = affectCard.dragVal
                                engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                          affectCard.dragVal, affectCard.lStart, affectCard.lEnd,
                                                          affectCard.sMask, affectCard.rms_distributed)
                            }
                        }
                    }

                    width: ListView.view ? ListView.view.width : parent.width
                    height: isSel ? 132 : 96
                    radius: 0
                    color: isSel ? Qt.tint(root.cellCol, Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.08)) : root.cellCol
                    border.width: 1
                    border.color: Math.abs(strengthVal) >= 0.004 ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, .42)
                                : (isSel ? Qt.lighter(root.borderCol, 1.45) : root.borderCol)

                    Behavior on height { NumberAnimation { duration: 120 } }

                    MouseArea {
                        anchors.fill: parent
                        z: 0
                        onClicked: root.selectedSlug = affectCard.slug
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
                                text: affectCard.label || affectCard.slug
                                Layout.maximumWidth: root.width * 0.35
                                elide: Text.ElideRight
                                font.pixelSize: 15; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            Rectangle {
                                visible: affectCard.rms_distributed
                                implicitWidth: rmsBadge.implicitWidth + 8; implicitHeight: 16; radius: 0
                                color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16)
                                border.width: 1; border.color: root.accentCol
                                Text { id: rmsBadge; anchors.centerIn: parent; text: "RMS-DIST"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textPrimary }
                            }
                            Text {
                                text: "L" + affectCard.lStart + "–L" + affectCard.lEnd +
                                      (affectCard.snr > 0 ? ("  ·  SNR " + affectCard.snr.toFixed(2)) : "") +
                                      (affectCard.description.length > 0 ? ("  ·  " + affectCard.description) : "")
                                font.pixelSize: 12; color: theme.textMuted
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Rectangle {
                                Layout.preferredHeight: 18; Layout.preferredWidth: 18; radius: 0
                                color: "transparent"; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: function(mouse) {
                                        var step = (mouse.modifiers & Qt.ShiftModifier) ? 0.005 : 0.01
                                        affectCard.commitStrength(affectCard.strengthVal - step)
                                    }
                                }
                            }
                            Text {
                                text: affectCard.formatStrength(affectCard.strengthVal)
                                Layout.preferredWidth: 46; horizontalAlignment: Text.AlignHCenter
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                color: affectCard.strengthVal > 0.004 ? theme.emerald
                                     : (affectCard.strengthVal < -0.004 ? theme.amber : theme.textMuted)
                            }
                            Rectangle {
                                Layout.preferredHeight: 18; Layout.preferredWidth: 18; radius: 0
                                color: "transparent"; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: function(mouse) {
                                        var step = (mouse.modifiers & Qt.ShiftModifier) ? 0.005 : 0.01
                                        affectCard.commitStrength(affectCard.strengthVal + step)
                                    }
                                }
                            }
                            Rectangle {
                                id: delBtn
                                readonly property bool armed: root.confirmDeleteSlug === affectCard.slug
                                Layout.preferredHeight: 18
                                Layout.preferredWidth: armed ? 42 : 20
                                radius: 0
                                color: armed ? Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, theme.lightMode ? 0.16 : 0.28) : "transparent"
                                border.width: 1; border.color: armed ? theme.crimson : root.borderCol
                                Text {
                                    anchors.centerIn: parent
                                    text: delBtn.armed ? "DEL?" : "×"
                                    font.family: "monospace"
                                    font.pixelSize: delBtn.armed ? 8 : 11
                                    font.bold: delBtn.armed
                                    color: delBtn.armed ? theme.crimson : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (root.confirmDeleteSlug === affectCard.slug) {
                                            delTimer.stop()
                                            root.confirmDeleteSlug = ""
                                            engine.deleteSteeringSlug(root.modelId, affectCard.slug)
                                        } else {
                                            root.confirmDeleteSlug = affectCard.slug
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
                                if (affectCard.top_channels_str.length > 0) return "CHANNELS: " + affectCard.top_channels_str
                                return "RESIDUAL: L" + affectCard.lStart + "–L" + affectCard.lEnd +
                                       " (" + (affectCard.hidden_dim > 0 ? affectCard.hidden_dim : (root.hiddenDim || "—")) + "D)"
                            }
                            font.pixelSize: 12; color: theme.textMuted; opacity: 0.85
                            elide: Text.ElideRight
                        }

                        // Custom Crisp Center-Zero Bipolar Track Slider: − Opposite <===[]===> + Label
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8

                            Text {
                                text: "− " + (affectCard.opposite || "Opposite").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 11; color: theme.amber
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
                                    height: 4; radius: 0
                                    color: root.groundCol
                                    border.width: 1; border.color: root.borderCol

                                    // Active bipolar fill from center zero
                                    Rectangle {
                                        y: 0; height: parent.height; radius: 0
                                        x: Math.min(bipolarTrack.zeroPos, bipolarTrack.normPos) * parent.width
                                        width: Math.abs(bipolarTrack.normPos - bipolarTrack.zeroPos) * parent.width
                                        color: affectCard.strengthVal >= 0 ? theme.emerald : theme.amber
                                    }

                                    // Center zero notch
                                    Rectangle {
                                        x: bipolarTrack.zeroPos * parent.width - 1
                                        y: -3; width: 2; height: 10
                                        color: theme.textMuted
                                    }
                                }

                                // Crisp technical needle thumb handle
                                Rectangle {
                                    width: 8; height: 16; radius: 0
                                    x: Math.max(0, Math.min(parent.width - width, bipolarTrack.normPos * parent.width - width * 0.5))
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: Math.abs(affectCard.strengthVal) < 0.004
                                           ? root.panelCol
                                           : (affectCard.strengthVal > 0 ? theme.emerald : theme.amber)
                                    border.width: 1
                                    border.color: theme.textPrimary
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    preventStealing: true
                                    function snapFromX(mx, fine) {
                                        var f = Math.max(0.0, Math.min(1.0, mx / Math.max(1.0, width)))
                                        var raw = affectCard.minS + f * (affectCard.maxS - affectCard.minS)
                                        var scale = fine ? 200.0 : 100.0  // 0.005 with Shift, 0.01 normal
                                        var snapped = Math.round(raw * scale) / scale
                                        if (Math.abs(snapped) < 0.004) snapped = 0.0
                                        return affectCard.clampStrength(snapped)
                                    }
                                    onPressed: function(mouse) {
                                        root.selectedSlug = affectCard.slug
                                        root.activeDragSlug = affectCard.slug
                                        affectCard.dragging = true
                                        affectCard.dragVal = snapFromX(mouse.x, (mouse.modifiers & Qt.ShiftModifier) !== 0)
                                        affectCard.lastSentVal = affectCard.dragVal
                                        engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                  affectCard.dragVal, affectCard.lStart, affectCard.lEnd,
                                                                  affectCard.sMask, affectCard.rms_distributed)
                                    }
                                    onPositionChanged: function(mouse) {
                                        if (!pressed) return
                                        var next = snapFromX(mouse.x, (mouse.modifiers & Qt.ShiftModifier) !== 0)
                                        if (Math.abs(next - affectCard.dragVal) > 1e-5) {
                                            affectCard.dragVal = next
                                            if (!dragSendTimer.running) dragSendTimer.start()
                                        }
                                    }
                                    onReleased: {
                                        dragSendTimer.stop()
                                        var finalVal = affectCard.dragVal
                                        affectCard.dragging = false
                                        if (root.activeDragSlug === affectCard.slug) root.activeDragSlug = ""
                                        affectCard.commitStrength(finalVal)
                                    }
                                    onCanceled: {
                                        dragSendTimer.stop()
                                        affectCard.dragging = false
                                        if (root.activeDragSlug === affectCard.slug) root.activeDragSlug = ""
                                    }
                                    onWheel: function(wheel) {
                                        var dir = wheel.angleDelta.y > 0 ? 1 : (wheel.angleDelta.y < 0 ? -1 : 0)
                                        if (dir === 0) return
                                        var step = (wheel.modifiers & Qt.ShiftModifier) ? 0.005 : 0.01
                                        affectCard.commitStrength(affectCard.strengthVal + dir * step)
                                        wheel.accepted = true
                                    }
                                    onDoubleClicked: affectCard.commitStrength(0.0)
                                }
                            }

                            Text {
                                text: "+ " + (affectCard.label || "").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 11; color: theme.emerald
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
                                text: "Streams"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.modelStreams > 1 ? root.modelStreams : 0
                                delegate: Rectangle {
                                    id: streamPill
                                    readonly property bool on: ((affectCard.sMask >> index) & 1) !== 0
                                    width: 28; height: 18; radius: 0
                                    color: streamPill.on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.panelCol
                                    border.width: 1; border.color: streamPill.on ? root.accentCol : root.borderCol
                                    Text {
                                        anchors.centerIn: parent; text: "S" + index
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: streamPill.on
                                        color: streamPill.on ? theme.textPrimary : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var nm = affectCard.sMask ^ (1 << index)
                                            if (nm === 0) nm = (1 << index)
                                            engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                      affectCard.strengthVal, affectCard.lStart, affectCard.lEnd,
                                                                      nm, affectCard.rms_distributed)
                                        }
                                    }
                                }
                            }

                            // RMS-DIST toggle pill
                            Rectangle {
                                id: rmsPill
                                readonly property bool on: affectCard.rms_distributed
                                implicitWidth: rmsTogTxt.implicitWidth + 10; height: 18; radius: 0
                                color: rmsPill.on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22) : root.panelCol
                                border.width: 1; border.color: rmsPill.on ? root.secondaryCol : root.borderCol
                                Text { id: rmsTogTxt; anchors.centerIn: parent; text: rmsPill.on ? "RMS:ON" : "RMS:OFF"; font.family: "monospace"; font.pixelSize: 10; color: rmsPill.on ? theme.textPrimary : theme.textMuted }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, affectCard.lEnd,
                                                                         affectCard.sMask, !rmsPill.on)
                                }
                            }

                            // Compact layer bounds steppers (no bloated Material SpinBox!)
                            Text { text: "L0:"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            Rectangle {
                                width: 16; height: 18; radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                         affectCard.strengthVal, Math.max(0, affectCard.lStart - 1), affectCard.lEnd,
                                                                         affectCard.sMask, affectCard.rms_distributed)
                                }
                            }
                            Text { text: String(affectCard.lStart); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary }
                            Rectangle {
                                width: 16; height: 18; radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                         affectCard.strengthVal, Math.min(affectCard.lEnd, affectCard.lStart + 1), affectCard.lEnd,
                                                                         affectCard.sMask, affectCard.rms_distributed)
                                }
                            }

                            Text { text: "L1:"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            Rectangle {
                                width: 16; height: 18; radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, Math.max(affectCard.lStart, affectCard.lEnd - 1),
                                                                         affectCard.sMask, affectCard.rms_distributed)
                                }
                            }
                            Text { text: String(affectCard.lEnd); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary }
                            Rectangle {
                                width: 16; height: 18; radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                         affectCard.strengthVal, affectCard.lStart, Math.min(root.modelLayers - 1, affectCard.lEnd + 1),
                                                                         affectCard.sMask, affectCard.rms_distributed)
                                }
                            }

                            Item { Layout.fillWidth: true }

                            // Layer Band Presets
                            Text { text: "Band"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            Repeater {
                                model: root.bandPresets()
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool activeBand: (affectCard.lStart === modelData.l0 && affectCard.lEnd === modelData.l1)
                                    implicitWidth: bandLbl.implicitWidth + 10; height: 18; radius: 0
                                    color: activeBand ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.panelCol
                                    border.width: 1; border.color: activeBand ? root.accentCol : root.borderCol
                                    Text {
                                        id: bandLbl; anchors.centerIn: parent; text: modelData.tag
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: activeBand
                                        color: activeBand ? theme.textPrimary : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: engine.updateSteeringSlug(root.modelId, affectCard.slug,
                                                                             affectCard.strengthVal, modelData.l0, modelData.l1,
                                                                             affectCard.sMask, affectCard.rms_distributed)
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
            radius: 0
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
                        Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 0
                        color: root.cellCol; border.width: 1; clip: true
                        border.color: probePromptInput.activeFocus ? root.accentCol : root.borderCol
                        TextInput {
                            id: probePromptInput
                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                            verticalAlignment: Text.AlignVCenter
                            font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                            text: "Your tea spilled right before a video call. Two sentences."
                        }
                    }

                    Rectangle {
                        id: probeBtn
                        readonly property bool canProbe: engine.connected && !engine.threeWayBusy && root.selectedSlug.length > 0
                        Layout.preferredHeight: 28; Layout.preferredWidth: 164; radius: 0
                        color: canProbe ? root.accentCol : root.cellCol
                        border.width: 1; border.color: canProbe ? root.accentCol : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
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
                            { tag: "−1.0 OPPOSITE", col: theme.amber, body: engine.threeWayNeg },
                            { tag: "0.0 BASELINE",  col: theme.textMuted, body: engine.threeWayNeu },
                            { tag: "+1.0 POSITIVE", col: theme.emerald, body: engine.threeWayPos }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 0
                            color: root.cellCol
                            border.width: 1; border.color: root.borderCol
                            clip: true

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 6
                                spacing: 3
                                Text {
                                    text: modelData.tag
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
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
    }
}

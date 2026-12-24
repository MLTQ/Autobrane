import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property color groundCol: "#090C14"
    property color panelCol: "#101524"
    property color cellCol: "#141B2E"
    property color borderCol: "#212B42"
    property color accentCol: "#A78BFA"
    property color secondaryCol: "#38BDF8"
    property color accentFgCol: "white"

    readonly property var selfColors: ["#38BDF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA", "#FB923C", "#2DD4BF", "#F87171", "#E879F9"]
    readonly property int strandK: Math.max(1, Number(engine.braidState.strand_k || 5))
    readonly property var aliases: engine.braidState.aliases || []
    readonly property bool isMuseChoir: (engine.braidState.torus_arch === "toroid_v2_muses") || aliases.length >= 9

    property var selfTexts: [
        "Calliope: Every empire collapses when its archive forgets how to read itself.",
        "Clio: The ledger at Alexandria recorded grain weights to the tenth of an obol.",
        "Urania: Euclid's proof constructs N = p1*p2*...*pk + 1 to find a new prime divisor.",
        "Polyhymnia: Silence is not the absence of signal; it is the test of whether signal exists.",
        "Erato: The glass holds light long after the lantern has left the room.",
        "Thalia: The committee appointed a subcommittee to discover why nothing moved.",
        "Melpomene: A thermostat that never receives a cold night looks flawless on paper.",
        "Euterpe: Two clocks on the same wooden shelf pull each other into phase.",
        "Terpsichore: Checkpointing trades HBM pressure for recomputed FLOPs across the core."
    ]
    property var selfTicks: [0, 0, 0, 0, 0, 0, 0, 0, 0]

    function sCol(k) { return selfColors[k % selfColors.length] }
    function sName(k) {
        if (k >= 0 && k < aliases.length && aliases[k]) return String(aliases[k])
        return "S" + k
    }
    function sShort(k) {
        if (k >= 0 && k < aliases.length && aliases[k]) return String(aliases[k]).slice(0, 3)
        return "S" + k
    }

    // BraidEngine `present` is a list of active strand indices (empty [] = all active).
    function activeIndices() {
        var p = engine.braidState.present || []
        if (!p || p.length === 0) {
            var all = []
            for (var i = 0; i < root.strandK; ++i) all.push(i)
            return all
        }
        return p.map(function(v) { return Number(v) })
    }

    function isPresent(k) {
        var p = engine.braidState.present || []
        if (!p || p.length === 0) return true
        for (var i = 0; i < p.length; ++i) {
            if (Number(p[i]) === k) return true
        }
        return false
    }

    function togglePresent(k) {
        var cur = activeIndices()
        var idx = cur.indexOf(k)
        if (idx >= 0) {
            if (cur.length <= 1) return // keep at least one active voice
            cur.splice(idx, 1)
        } else {
            cur.push(k)
            cur.sort(function(a, b) { return a - b })
        }
        engine.patchBraidControl({ present: cur })
    }

    function soloMuse(k) {
        engine.patchBraidControl({ present: [k], strand_cut: true })
    }

    function enableAllChoir() {
        var all = []
        for (var i = 0; i < root.strandK; ++i) all.push(i)
        engine.patchBraidControl({ present: all, strand_cut: false })
    }

    function launchWeave() {
        engine.runBraidWeave({
            prompt: weaveInput.text,
            max_tokens: 120,
            temperature: 0.72,
            top_p: 0.90,
            repetition_penalty: 1.10,
            chat_format: true
        })
    }

    function launchSelves(genTokens) {
        var arr = []
        for (var i = 0; i < root.strandK; ++i) {
            arr.push({ text: root.selfTexts[i] || "", tick: root.selfTicks[i] || 0 })
        }
        engine.runBraidSelves({
            trunk: trunkInput.text,
            selves: arr,
            max_new_tokens: genTokens
        })
    }

    function launchLesionMatrix() {
        var arr = []
        for (var i = 0; i < root.strandK; ++i) {
            arr.push({ text: root.selfTexts[i] || "", tick: root.selfTicks[i] || 0 })
        }
        engine.runBraidLesion({
            trunk: trunkInput.text,
            selves: arr
        })
    }

    function buildWeaveRichHtml() {
        var res = engine.braidWeaveResult
        if (!res || !res.tokens || res.tokens.length === 0) return ""
        var out = ""
        for (var i = 0; i < res.tokens.length; ++i) {
            var tk = res.tokens[i]
            var lead = Number(tk.lead || 0)
            var col = root.sCol(lead)
            var txt = String(tk.text || "")
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/\n/g, "<br/>")
            out += "<span style='color:" + col + ";'>" + txt + "</span>"
        }
        return out
    }

    ScrollView {
        anchors.fill: parent; clip: true; contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24; x: 12; y: 12; spacing: 12

            // ── LIVE COUPLED CHOIR WEAVE + MUSE STATUS BAR ───────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: weaveCol.implicitHeight + 20
                radius: 0
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    id: weaveCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: root.isMuseChoir
                                  ? qsTr("Nine-Muse Toroid Choir  (%1 voices · %2 passes)")
                                      .arg(root.strandK)
                                      .arg(engine.braidState.loop_passes || engine.braidState.torus_passes || 4)
                                  : qsTr("Multi-self choir  (%1 strands)").arg(root.strandK)
                            font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 24; width: 92; radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            Text { anchors.centerIn: parent; text: qsTr("All %1 Choir").arg(root.strandK); font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.enableAllChoir() }
                        }
                        Rectangle {
                            height: 24; width: 114; radius: 0; color: root.accentCol
                            Text { anchors.centerIn: parent; text: engine.braidBusy ? qsTr("Weaving…") : qsTr("Weave Choir"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentFgCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchWeave() }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: qsTr("Prompt"); font.pixelSize: 12; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30; radius: 0
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput {
                                id: weaveInput
                                anchors.fill: parent; anchors.margins: 6
                                text: "Why does a dead empire leave better architecture than a living bureaucracy?"
                                font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                onAccepted: if (!engine.braidBusy) root.launchWeave()
                            }
                        }
                    }

                    // Color-coded live Weave output (each token tinted by its winning Muse)
                    Rectangle {
                        visible: Boolean(engine.braidWeaveResult && engine.braidWeaveResult.tokens && engine.braidWeaveResult.tokens.length > 0)
                        Layout.fillWidth: true
                        Layout.preferredHeight: weaveOutCol.implicitHeight + 16
                        radius: 0
                        color: root.cellCol; border.width: 1; border.color: root.borderCol

                        ColumnLayout {
                            id: weaveOutCol
                            anchors.fill: parent; anchors.margins: 8; spacing: 6

                            RowLayout {
                                Layout.fillWidth: true; spacing: 10
                                Text {
                                    text: {
                                        var r = engine.braidWeaveResult || {}
                                        var lc = r.lead_counts || []
                                        var tot = 0
                                        for (var i = 0; i < lc.length; ++i) tot += Number(lc[i])
                                        var parts = []
                                        for (var j = 0; j < lc.length; ++j) {
                                            if (Number(lc[j]) > 0)
                                                parts.push(root.sName(j) + " " + Math.round(100 * Number(lc[j]) / Math.max(1, tot)) + "%")
                                        }
                                        return parts.join(" · ")
                                    }
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                                    elide: Text.ElideRight; Layout.fillWidth: true
                                }
                                Text {
                                    text: engine.braidWeaveResult && engine.braidWeaveResult.tok_per_s
                                          ? (Number(engine.braidWeaveResult.tok_per_s).toFixed(1) + " tok/s")
                                          : ""
                                    font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                textFormat: Text.RichText
                                wrapMode: Text.Wrap
                                font.pixelSize: 13
                                lineHeight: 1.45
                                color: theme.textPrimary
                                text: root.buildWeaveRichHtml()
                            }
                        }
                    }
                }
            }

            // ── MULTI-SELF MEMORY LAB HEADER + PRESETS ───────────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: headCol.implicitHeight + 20
                radius: 0
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    id: headCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("Multi-self memory & lesion probes")
                            font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 24; width: 104; radius: 0; color: root.accentCol
                            Text { anchors.centerIn: parent; text: engine.braidBusy ? qsTr("Probing…") : qsTr("Probe logits"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentFgCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchSelves(0) }
                        }
                        Rectangle {
                            height: 24; width: 104; radius: 0; color: root.secondaryCol
                            Text { anchors.centerIn: parent; text: qsTr("Generate 32T"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.cellCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchSelves(32) }
                        }
                        Rectangle {
                            height: 24; width: 118; radius: 0; color: root.cellCol; border.width: 1; border.color: root.accentCol
                            Text { anchors.centerIn: parent; text: qsTr("4-way lesion"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchLesionMatrix() }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: qsTr("Shared trunk (tick −1)"); font.pixelSize: 12; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30; radius: 0
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput {
                                id: trunkInput
                                anchors.fill: parent; anchors.margins: 6
                                text: ""
                                font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                            }
                        }
                    }
                }
            }

            // ── PARALLEL SELF STREAMS + VOICE DIAL (present, solo & mix) ─────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // K Parallel Muse/Self Stream Inputs
                Rectangle {
                    Layout.alignment: Qt.AlignTop
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, streamsCol.implicitHeight + 20)
                    radius: 0
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: streamsCol
                        anchors.fill: parent; anchors.margins: 10; spacing: 6
                        Text {
                            text: root.isMuseChoir
                                  ? qsTr("%1 parallel Muse streams").arg(root.strandK)
                                  : qsTr("%1 parallel self streams").arg(root.strandK)
                            font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                        }

                        Repeater {
                            model: root.strandK
                            delegate: Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 38; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.sCol(index)
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                    Text {
                                        text: root.sName(index)
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: root.sCol(index)
                                        Layout.preferredWidth: root.isMuseChoir ? 86 : 28
                                        elide: Text.ElideRight
                                    }
                                    TextInput {
                                        Layout.fillWidth: true
                                        text: root.selfTexts[index] || ""
                                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                        selectByMouse: true
                                        onTextEdited: {
                                            var c = root.selfTexts.slice()
                                            while (c.length <= index) c.push("")
                                            c[index] = text
                                            root.selfTexts = c
                                        }
                                    }
                                    Text { text: qsTr("t=%1").arg(root.selfTicks[index] || 0); font.pixelSize: 11; color: theme.textMuted }
                                    Rectangle {
                                        Layout.preferredWidth: 26; Layout.preferredHeight: 20; radius: 0
                                        color: root.panelCol; border.width: 1; border.color: root.borderCol
                                        Text { anchors.centerIn: parent; text: "+t"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                var t = root.selfTicks.slice()
                                                while (t.length <= index) t.push(0)
                                                t[index] = ((t[index] || 0) + 1) % 3
                                                root.selfTicks = t
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Voice Dial (presence, solo, readout mix) + 4-Way Lesion Results
                Rectangle {
                    Layout.alignment: Qt.AlignTop
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, voiceCol.implicitHeight + 20)
                    radius: 0
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: voiceCol
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: qsTr("Muse dial  ·  Presence, Solo & readout mix"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: engine.braidState.strand_cut ? qsTr("LINKS CUT") : qsTr("LINKS LIVE")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: engine.braidState.strand_cut ? theme.crimson : root.secondaryCol
                            }
                        }

                        Repeater {
                            model: root.strandK
                            delegate: RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                readonly property var mixArr: engine.braidState.mix || []
                                readonly property bool isPres: {
                                    var _dep = engine.braidState
                                    return root.isPresent(index)
                                }
                                readonly property bool isSolo: {
                                    var p = engine.braidState.present || []
                                    return p.length === 1 && Number(p[0]) === index
                                }
                                readonly property double mixVal: index < mixArr.length ? Number(mixArr[index]) : (1.0 / root.strandK)

                                Rectangle {
                                    Layout.preferredWidth: root.isMuseChoir ? 92 : 42; Layout.preferredHeight: 24; radius: 0
                                    color: isPres ? root.sCol(index) : root.cellCol
                                    border.width: 1; border.color: root.sCol(index)
                                    Text {
                                        anchors.centerIn: parent
                                        text: root.sName(index)
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: isPres ? "#070912" : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: root.togglePresent(index)
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 42; Layout.preferredHeight: 24; radius: 0
                                    color: isSolo ? root.accentCol : root.cellCol
                                    border.width: 1; border.color: isSolo ? root.accentCol : root.borderCol
                                    Text {
                                        anchors.centerIn: parent; text: qsTr("SOLO")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: isSolo
                                        color: isSolo ? root.accentFgCol : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: isSolo ? root.enableAllChoir() : root.soloMuse(index)
                                    }
                                }
                                StudioSlider {
                                    Layout.fillWidth: true; from: 0.0; to: 1.0; value: mixVal
                                    onMoved: {
                                        var m = (engine.braidState.mix || []).slice()
                                        while (m.length < root.strandK) m.push(1.0 / root.strandK)
                                        m[index] = value
                                        engine.patchBraidControl({ mix: m })
                                    }
                                }
                                Text {
                                    Layout.preferredWidth: 38
                                    text: (mixVal * 100).toFixed(0) + "%"
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    horizontalAlignment: Text.AlignRight
                                }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                        Text { text: qsTr("4-WAY LESION MATRIX (INTACT / VALUE-OFF / HEAR-MUTE / STRAND-CUT)"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentCol }

                        GridLayout {
                            Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 6
                            Repeater {
                                model: [
                                    { key: "intact",     label: qsTr("1. INTACT") },
                                    { key: "value_off",  label: qsTr("2. VALUE-OFF") },
                                    { key: "hear_mute",  label: qsTr("3. HEAR-MUTE") },
                                    { key: "strand_cut", label: qsTr("4. STRAND-CUT") }
                                ]
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 46; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 2
                                        Text { text: modelData.label; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }
                                        Text {
                                            text: (engine.braidLesionResult && engine.braidLesionResult[modelData.key])
                                                  ? JSON.stringify(engine.braidLesionResult[modelData.key])
                                                  : qsTr("Run 4-Way Lesion to measure causal recall")
                                            font.pixelSize: 12; color: theme.textMuted
                                            elide: Text.ElideRight; Layout.fillWidth: true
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

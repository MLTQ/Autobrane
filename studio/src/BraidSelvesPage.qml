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
    readonly property int strandK: engine.braidState.strand_k || 5

    property var selfTexts: [
        "Mira: I left the key under the blue pot.",
        "Tomas: The train to the coast leaves at noon.",
        "Ana: My sister plays the cello on Sundays.",
        "Wren: Where did Mira leave the key? Under the",
        "Nova: Where did Mira leave the key? Under the"
    ]
    property var selfTicks: [0, 0, 0, 0, 0]

    function sCol(k) { return selfColors[k % selfColors.length] }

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

    ScrollView {
        anchors.fill: parent; clip: true; contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24; x: 12; y: 12; spacing: 12

            // ── MULTI-SELF MEMORY LAB HEADER + PRESETS ───────────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: headCol.implicitHeight + 20
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    id: headCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("MULTI-SELF MEMORY LAB · PARALLEL STREAMS & VOICE DIAL")
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 24; width: 104; radius: 4; color: root.accentCol
                            Text { anchors.centerIn: parent; text: engine.braidBusy ? qsTr("PROBING…") : qsTr("PROBE LOGITS"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentFgCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchSelves(0) }
                        }
                        Rectangle {
                            height: 24; width: 104; radius: 4; color: root.secondaryCol
                            Text { anchors.centerIn: parent; text: qsTr("GENERATE 32T"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#070912" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchSelves(32) }
                        }
                        Rectangle {
                            height: 24; width: 118; radius: 4; color: root.cellCol; border.width: 1; border.color: "#F472B6"
                            Text { anchors.centerIn: parent; text: qsTr("4-WAY LESION"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#F472B6" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !engine.braidBusy; onClicked: root.launchLesionMatrix() }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: qsTr("SHARED TRUNK (tick -1):"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30; radius: 4
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput {
                                id: trunkInput
                                anchors.fill: parent; anchors.margins: 6
                                text: ""
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                            }
                        }
                    }
                }
            }

            // ── PARALLEL SELF STREAMS + VOICE DIAL (present & mix) ───────────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // K Parallel Self Stream Inputs
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, streamsCol.implicitHeight + 20)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: streamsCol
                        anchors.fill: parent; anchors.margins: 10; spacing: 6
                        Text { text: qsTr("K = %1 PARALLEL SELF STREAMS").arg(root.strandK); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }

                        Repeater {
                            model: root.strandK
                            delegate: Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.sCol(index)
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                    Text { text: "S" + index; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.sCol(index); Layout.preferredWidth: 24 }
                                    TextInput {
                                        Layout.fillWidth: true
                                        text: root.selfTexts[index] || ""
                                        font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                        selectByMouse: true
                                        onTextEdited: {
                                            var c = root.selfTexts.slice()
                                            c[index] = text
                                            root.selfTexts = c
                                        }
                                    }
                                    Text { text: qsTr("t=%1").arg(root.selfTicks[index] || 0); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                    Rectangle {
                                        Layout.preferredWidth: 26; Layout.preferredHeight: 20; radius: 3
                                        color: root.panelCol; border.width: 1; border.color: root.borderCol
                                        Text { anchors.centerIn: parent; text: "+t"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                var t = root.selfTicks.slice()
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

                // Voice Dial (presence & readout mix weights) + 4-Way Lesion Results
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, voiceCol.implicitHeight + 20)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: voiceCol
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        Text { text: qsTr("VOICE DIAL (PRESENCE & READOUT MIX)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                        Repeater {
                            model: root.strandK
                            delegate: RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                readonly property var presArr: engine.braidState.present || []
                                readonly property var mixArr: engine.braidState.mix || []
                                readonly property bool isPres: index < presArr.length ? (presArr[index] > 0) : true
                                readonly property double mixVal: index < mixArr.length ? mixArr[index] : 0.2

                                Rectangle {
                                    Layout.preferredWidth: 42; Layout.preferredHeight: 22; radius: 3
                                    color: isPres ? root.sCol(index) : root.cellCol
                                    border.width: 1; border.color: root.sCol(index)
                                    Text { anchors.centerIn: parent; text: "S" + index; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: isPres ? "#070912" : theme.textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var p = (engine.braidState.present || [1,1,1,1,1]).slice()
                                            p[index] = p[index] > 0 ? 0 : 1
                                            engine.patchBraidControl({ present: p })
                                        }
                                    }
                                }
                                Slider {
                                    Layout.fillWidth: true; from: 0.0; to: 1.0; value: mixVal
                                    onMoved: {
                                        var m = (engine.braidState.mix || [0.2,0.2,0.2,0.2,0.2]).slice()
                                        m[index] = value
                                        engine.patchBraidControl({ mix: m })
                                    }
                                }
                                Text {
                                    Layout.preferredWidth: 42
                                    text: (mixVal * 100).toFixed(0) + "%"
                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                    horizontalAlignment: Text.AlignRight
                                }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                        Text { text: qsTr("4-WAY LESION MATRIX (INTACT / VALUE-OFF / HEAR-MUTE / STRAND-CUT)"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#F472B6" }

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
                                    Layout.fillWidth: true; Layout.preferredHeight: 46; radius: 4
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 2
                                        Text { text: modelData.label; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: root.secondaryCol }
                                        Text {
                                            text: (engine.braidLesionResult && engine.braidLesionResult[modelData.key])
                                                  ? JSON.stringify(engine.braidLesionResult[modelData.key])
                                                  : qsTr("Run 4-Way Lesion to measure causal recall")
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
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

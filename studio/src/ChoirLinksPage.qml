import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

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
    readonly property int strandK: Math.max(1, Number(engine.choirState.strand_k || 5))
    readonly property var aliases: engine.choirState.aliases || []
    readonly property var hearMatrix: engine.choirState.strand_hear || []
    readonly property var valueOff: engine.choirState.value_off || []

    function sCol(k) { return selfColors[k % selfColors.length] }
    function sShort(k) {
        if (k >= 0 && k < aliases.length && aliases[k]) return String(aliases[k]).slice(0, 3)
        return "S" + k
    }
    function sName(k) {
        if (k >= 0 && k < aliases.length && aliases[k]) return String(aliases[k])
        return "S" + k
    }

    function applyHearPreset(kind) {
        var K = root.strandK
        var mat = []
        for (var r = 0; r < K; ++r) {
            var row = []
            for (var c = 0; c < K; ++c) {
                if (r === c) row.push(0.0)
                else if (kind === "all") row.push(1.0)
                else if (kind === "none") row.push(0.0)
                else if (kind === "ring") row.push((c === (r + K - 1) % K) ? 1.0 : 0.0)
                else if (kind === "broadcast0") row.push(c === 0 ? 1.0 : 0.0)
                else if (kind === "mute0") row.push(c === 0 ? 0.0 : 1.0)
                else row.push(1.0)
            }
            mat.push(row)
        }
        engine.patchChoirControl({ strand_hear: mat })
    }

    function toggleHear(r, c) {
        var K = root.strandK
        var mat = []
        for (var i = 0; i < K; ++i) {
            var srcRow = (i < root.hearMatrix.length) ? root.hearMatrix[i] : []
            var row = []
            for (var j = 0; j < K; ++j) {
                var v = (j < srcRow.length) ? srcRow[j] : (i === j ? 0.0 : 1.0)
                if (i === r && j === c) v = (v > 0.5) ? 0.0 : 1.0
                row.push(v)
            }
            mat.push(row)
        }
        engine.patchChoirControl({ strand_hear: mat })
    }

    ScrollView {
        anchors.fill: parent; clip: true; contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24; x: 12; y: 12; spacing: 12

            // ── TOP ROW: K×K strand_hear MATRIX + value_off & EGV LEVERS ─────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 1080 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // K x K strand_hear matrix card
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(250, hearCol.implicitHeight + 22)
                    radius: 0
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: hearCol
                        anchors.fill: parent; anchors.margins: 11; spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: root.aliases.length >= 9
                                      ? qsTr("Inter-Muse hearing (%1×%1)").arg(root.strandK)
                                      : qsTr("Inter-self hearing (%1×%1)").arg(root.strandK)
                                font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            Item { Layout.fillWidth: true }
                            Text { text: qsTr("row = reader, col = source"); font.pixelSize: 12; color: theme.textMuted }
                        }

                        Flow {
                            Layout.fillWidth: true; spacing: 5
                            Repeater {
                                model: [
                                    { id: "all",        label: qsTr("All hear all") },
                                    { id: "ring",       label: qsTr("Ring") },
                                    { id: "broadcast0", label: qsTr("%1 broadcast").arg(root.sShort(0)) },
                                    { id: "mute0",      label: qsTr("Mute %1").arg(root.sShort(0)) },
                                    { id: "none",       label: qsTr("Isolate all") }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: pTxt.implicitWidth + 12; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text { id: pTxt; anchors.centerIn: parent; text: modelData.label; font.pixelSize: 12; color: theme.textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.applyHearPreset(modelData.id) }
                                }
                            }
                        }

                        GridLayout {
                            Layout.fillWidth: true
                            columns: root.strandK + 1
                            columnSpacing: 3; rowSpacing: 3

                            Text { text: "R \\ S"; Layout.preferredWidth: 52; font.pixelSize: 11; color: theme.textMuted; horizontalAlignment: Text.AlignHCenter }
                            Repeater {
                                model: root.strandK
                                delegate: Text {
                                    text: root.sShort(index)
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                    color: root.sCol(index)
                                    horizontalAlignment: Text.AlignHCenter; Layout.fillWidth: true
                                }
                            }

                            Repeater {
                                model: root.strandK * (root.strandK + 1)
                                delegate: Rectangle {
                                    readonly property int cols: root.strandK + 1
                                    readonly property int r: Math.floor(index / cols)
                                    readonly property int c: index % cols
                                    readonly property bool isRowHdr: c === 0
                                    readonly property int src: c - 1
                                    readonly property bool diag: !isRowHdr && r === src
                                    readonly property bool canHear: {
                                        if (isRowHdr || diag) return false
                                        if (r < root.hearMatrix.length && src < root.hearMatrix[r].length)
                                            return root.hearMatrix[r][src] > 0.5
                                        return true
                                    }
                                    Layout.fillWidth: !isRowHdr
                                    Layout.preferredWidth: isRowHdr ? 52 : 44
                                    Layout.preferredHeight: root.strandK > 6 ? 24 : 28
                                    radius: 0
                                    color: isRowHdr ? "transparent"
                                           : (diag ? theme.well
                                              : (canHear ? Qt.rgba(Qt.color(root.sCol(src)).r, Qt.color(root.sCol(src)).g, Qt.color(root.sCol(src)).b, theme.lightMode ? 0.16 : 0.22)
                                                         : Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, theme.lightMode ? 0.14 : 0.22)))
                                    border.width: isRowHdr ? 0 : 1
                                    border.color: isRowHdr ? "transparent" : (diag ? theme.border : (canHear ? root.sCol(src) : theme.crimson))

                                    Text {
                                        anchors.centerIn: parent
                                        text: isRowHdr ? root.sShort(r) : (diag ? "·" : (canHear ? "ON" : "MUTE"))
                                        font.family: "monospace"; font.pixelSize: root.strandK > 6 ? 10 : 11; font.bold: isRowHdr || !diag
                                        color: isRowHdr ? root.sCol(r) : (diag ? theme.textMuted : (canHear ? theme.textPrimary : theme.crimson))
                                    }
                                    MouseArea {
                                        anchors.fill: parent; enabled: !isRowHdr && !diag
                                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                        onClicked: root.toggleHear(r, src)
                                    }
                                }
                            }
                        }
                    }
                }

                // value_off switches + EGV Levers card
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(250, egvCol.implicitHeight + 22)
                    radius: 0
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: egvCol
                        anchors.fill: parent; anchors.margins: 11; spacing: 8

                        Text { text: qsTr("Value-off ablation & EGV"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }

                        Flow {
                            Layout.fillWidth: true; spacing: 5
                            Repeater {
                                model: root.strandK
                                delegate: Rectangle {
                                    readonly property bool off: index < root.valueOff.length ? (root.valueOff[index] > 0) : false
                                    height: 24; width: voTxt.implicitWidth + 14; radius: 0
                                    color: off ? Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, theme.lightMode ? 0.14 : 0.24) : root.cellCol
                                    border.width: 1; border.color: off ? theme.crimson : root.sCol(index)
                                    Text {
                                        id: voTxt; anchors.centerIn: parent
                                        text: root.sShort(index) + (off ? " OFF" : " ON")
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: off
                                        color: off ? theme.crimson : theme.textPrimary
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var v = (engine.choirState.value_off || []).slice()
                                            while (v.length < root.strandK) v.push(0)
                                            v[index] = v[index] > 0 ? 0 : 1
                                            engine.patchChoirControl({ value_off: v })
                                        }
                                    }
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Repeater {
                                model: [
                                    { key: "strand_cut",       lbl: "strand_cut",       on: !!engine.choirState.strand_cut },
                                    { key: "strand_delta_off", lbl: "strand_delta_off", on: !!engine.choirState.strand_delta_off }
                                ]
                                delegate: Rectangle {
                                    required property var modelData
                                    height: 24; implicitWidth: swLbl.implicitWidth + 16; radius: 0
                                    color: modelData.on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.cellCol
                                    border.width: 1; border.color: modelData.on ? root.accentCol : root.borderCol
                                    Text {
                                        id: swLbl; anchors.centerIn: parent
                                        text: (modelData.on ? "● " : "○ ") + modelData.lbl
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: modelData.on
                                        color: modelData.on ? theme.textPrimary : theme.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var p = {}
                                            p[modelData.key] = !modelData.on
                                            engine.patchChoirControl(p)
                                        }
                                    }
                                }
                            }
                            Item { Layout.fillWidth: true }
                        }

                        // EGV Levers (v7, vrep, vmargin, veos)
                        GridLayout {
                            Layout.fillWidth: true; columns: 2; columnSpacing: 10; rowSpacing: 4
                            Repeater {
                                model: [
                                    { key: "v7",      label: "v7 (Depth)" },
                                    { key: "vrep",    label: "vrep (Rep)" },
                                    { key: "vmargin", label: "vmargin (Gap)" },
                                    { key: "veos",    label: "veos (EOS)" }
                                ]
                                delegate: ColumnLayout {
                                    Layout.fillWidth: true; spacing: 1
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: modelData.label; font.pixelSize: 12; color: theme.textMuted }
                                        Item { Layout.fillWidth: true }
                                        Text { text: Number(engine.choirState[modelData.key] || 0).toFixed(2); font.family: "monospace"; font.pixelSize: 11; color: root.accentCol }
                                    }
                                    StudioSlider {
                                        Layout.fillWidth: true; from: -2.0; to: 2.0
                                        value: Number(engine.choirState[modelData.key] || 0)
                                        onMoved: {
                                            var p = {}
                                            p[modelData.key] = value
                                            engine.patchChoirControl(p)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── LIVE LINK ATTENTION MASS CANVAS ──────────────────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: root.strandK > 6 ? 420 : 340
                radius: 0
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10; spacing: 6
                    Text {
                        text: root.aliases.length >= 9
                              ? qsTr("MuseLink v2 directed coupling mass (J_sym + J_asym)")
                              : qsTr("StrandLink mass")
                        font.pixelSize: 12; font.weight: Font.DemiBold; color: theme.textPrimary
                    }
                    LinkMassCanvas {
                        Layout.fillWidth: true; Layout.fillHeight: true
                        bgColor: theme.well
                        linkMass: engine.choirLinkMass
                        strandK: root.strandK
                        aliases: root.aliases
                        accent: root.accentCol
                    }
                }
            }
        }
    }
}

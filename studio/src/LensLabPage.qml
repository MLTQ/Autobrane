import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    property int activeLensTab: 0  // 0 = LOGIT LENS, 1 = JACOBIAN LENS, 2 = MODULAR LIVE LENSES
    property string jacMode: "spectrum"  // "spectrum" | "token_causal" | "rs_lens"
    property int logitTopKVal: 8
    property int srcLayerVal: 4
    property int dstLayerVal: -1
    property int jacRankVal: 8

    component TechStepper: Rectangle {
        id: stp
        property string prefix: ""
        property int value: 0
        property int minVal: 0
        property int maxVal: 63
        property string specialMinText: ""
        signal stepped(int nextVal)
        height: 24
        implicitWidth: stpRow.implicitWidth + 8
        radius: 3
        color: root.cellCol
        border.width: 1; border.color: root.borderCol
        Row {
            id: stpRow
            anchors.centerIn: parent
            spacing: 4
            Text {
                visible: stp.prefix.length > 0
                text: stp.prefix
                font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                anchors.verticalCenter: parent.verticalCenter
            }
            Rectangle {
                width: 18; height: 18; radius: 2
                color: root.panelCol; border.width: 1; border.color: root.borderCol
                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: stp.stepped(Math.max(stp.minVal, stp.value - 1))
                }
            }
            Text {
                text: (stp.specialMinText.length > 0 && stp.value === stp.minVal) ? stp.specialMinText : String(stp.value)
                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary
                anchors.verticalCenter: parent.verticalCenter
                width: 24; horizontalAlignment: Text.AlignHCenter
            }
            Rectangle {
                width: 18; height: 18; radius: 2
                color: root.panelCol; border.width: 1; border.color: root.borderCol
                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: stp.stepped(Math.min(stp.maxVal, stp.value + 1))
                }
            }
        }
    }

    ListModel {
        id: modularWidgets
        ListElement { title: "4-Depth Logit Race";      wtype: "logit_race";        w: 440; h: 260; wx: 12;  wy: 12 }
        ListElement { title: "Attractor Monitor";       wtype: "attractor_monitor"; w: 440; h: 260; wx: 468; wy: 12 }
        ListElement { title: "64-Bin Causal Spectrum";  wtype: "causal_spectrum";   w: 440; h: 260; wx: 12;  wy: 288 }
        ListElement { title: "3D Phase Portrait";       wtype: "phase_portrait";    w: 440; h: 260; wx: 468; wy: 288 }
    }

    Connections {
        target: engine
        function onLogitLensReady(mid, result) {
            if (mid === root.modelId)
                logitCanvas.setResult(result)
        }
        function onJacobianLensReady(mid, result) {
            if (mid === root.modelId)
                jacCanvas.setResult(result)
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── LENS LAB HEADER SWITCHER ─────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true; Layout.preferredHeight: 40
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 8
                Repeater {
                    model: [
                        qsTr("LOGIT LENS"),
                        qsTr("JACOBIAN LENS (GPU JVP)"),
                        qsTr("MODULAR LIVE LENS CANVAS")
                    ]
                    delegate: Rectangle {
                        readonly property bool on: root.activeLensTab === index
                        height: 26; width: ltTxt.implicitWidth + 18
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.cellCol
                        border.width: 1; border.color: on ? root.accentCol : root.borderCol
                        Text { id: ltTxt; anchors.centerIn: parent; text: modelData; font.family: "monospace"; font.pixelSize: 10; font.bold: on; color: on ? theme.textPrimary : theme.textMuted }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.activeLensTab = index }
                    }
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: qsTr("Universal Mechanistic Interpretability · %1").arg(root.displayName)
                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                }
            }
        }

        StackLayout {
            Layout.fillWidth: true; Layout.fillHeight: true
            currentIndex: root.activeLensTab

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 0: LOGIT LENS (Layer x Token Heatmap + Top-K Cell Inspector + Entropy/KL)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 54
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                        RowLayout {
                            anchors.fill: parent; anchors.margins: 8; spacing: 8
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 36
                                radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: logitPrompt
                                    anchors.fill: parent; anchors.margins: 6
                                    text: "The capital of France is"
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                            }
                            TechStepper {
                                prefix: "TOP-K"
                                value: root.logitTopKVal; minVal: 3; maxVal: 16
                                onStepped: function(v) { root.logitTopKVal = v }
                            }
                            Rectangle {
                                Layout.preferredWidth: 132; Layout.preferredHeight: 32
                                radius: 4; color: engine.logitLensBusy ? root.cellCol : root.accentCol
                                Text {
                                    anchors.centerIn: parent
                                    text: engine.logitLensBusy ? qsTr("RUNNING…") : qsTr("RUN LOGIT LENS")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: engine.logitLensBusy ? theme.textMuted : root.accentFgCol
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    enabled: !engine.logitLensBusy
                                    onClicked: engine.runLogitLens(root.modelId, logitPrompt.text, root.logitTopKVal, 48, [])
                                }
                            }
                        }
                    }

                    LogitLensCanvas {
                        id: logitCanvas
                        Layout.fillWidth: true; Layout.fillHeight: true
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.groundCol
                    }
                }

                // Right Cell Top-K Inspector Drawer
                Rectangle {
                    Layout.preferredWidth: 270; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        Text { text: qsTr("SELECTED CELL TOP-K"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                        Text {
                            readonly property var sc: logitCanvas.selectedCell
                            text: logitCanvas.hasData
                                  ? qsTr("%1 · pos %2 \"%3\"\nH(L)=%4 · KL→Fin=%5")
                                    .arg(sc.layerLabel || "—")
                                    .arg(sc.pos !== undefined ? sc.pos : 0)
                                    .arg(sc.promptToken || "")
                                    .arg((sc.entropy || 0).toFixed(3))
                                    .arg((sc.klToFinal || 0).toFixed(3))
                                  : qsTr("Click any cell in the heatmap to inspect its full vocabulary distribution.")
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            wrapMode: Text.WordWrap; Layout.fillWidth: true
                        }
                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                        ListView {
                            Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                            spacing: 4
                            model: logitCanvas.selectedCell.topK || []
                            delegate: Rectangle {
                                width: ListView.view ? ListView.view.width : 0
                                height: 28; radius: 3
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: parent.width * Math.min(1.0, modelData.prob || 0)
                                    color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                    radius: 3
                                }
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                    Text { text: JSON.stringify(modelData.text || ""); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                    Text { text: ((modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }
                                }
                            }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 1: JACOBIAN LENS (GPU JVP Spectrum + Lyapunov + Token Causal + R-S Lens)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 96
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        ColumnLayout {
                            anchors.fill: parent; anchors.margins: 8; spacing: 6
                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 30
                                    radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    TextInput {
                                        id: jacPrompt
                                        anchors.fill: parent; anchors.margins: 6
                                        text: "When the bridge collapsed, the engineer immediately"
                                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 146; Layout.preferredHeight: 30
                                    radius: 4; color: engine.jacobianLensBusy ? root.cellCol : root.accentCol
                                    Text {
                                        anchors.centerIn: parent
                                        text: engine.jacobianLensBusy ? qsTr("COMPUTING JVP…") : qsTr("RUN JACOBIAN LENS")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: engine.jacobianLensBusy ? theme.textMuted : root.accentFgCol
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        enabled: !engine.jacobianLensBusy
                                        onClicked: {
                                            jacCanvas.displayMode = root.jacMode
                                            engine.runJacobianLens(root.modelId, jacPrompt.text, root.jacMode,
                                                                   root.srcLayerVal, root.dstLayerVal, -1,
                                                                   root.jacRankVal, 8, 1e-3, true)
                                        }
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                Text { text: qsTr("Mode:"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                Repeater {
                                    model: [
                                        { id: "spectrum",     label: qsTr("SPECTRUM") },
                                        { id: "token_causal", label: qsTr("TOKEN CAUSAL") },
                                        { id: "rs_lens",      label: qsTr("R-S LENS") }
                                    ]
                                    delegate: Rectangle {
                                        readonly property bool on: root.jacMode === modelData.id
                                        height: 24; width: jmTxt.implicitWidth + 14; radius: 3
                                        color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                                        border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                                        Text { id: jmTxt; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; color: on ? theme.textPrimary : theme.textMuted }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: { root.jacMode = modelData.id; jacCanvas.displayMode = modelData.id }
                                        }
                                    }
                                }
                                TechStepper {
                                    prefix: "SRC L"
                                    value: root.srcLayerVal; minVal: 0; maxVal: 63
                                    onStepped: function(v) { root.srcLayerVal = v }
                                }
                                TechStepper {
                                    prefix: "→ DST L"
                                    value: root.dstLayerVal; minVal: -1; maxVal: 63; specialMinText: "END"
                                    onStepped: function(v) { root.dstLayerVal = v }
                                }
                                TechStepper {
                                    prefix: "RANK"
                                    value: root.jacRankVal; minVal: 2; maxVal: 24
                                    onStepped: function(v) { root.jacRankVal = v }
                                }
                                Item { Layout.fillWidth: true }
                            }
                        }
                    }

                    JacobianLensCanvas {
                        id: jacCanvas
                        Layout.fillWidth: true; Layout.fillHeight: true
                        displayMode: root.jacMode
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.groundCol
                    }
                }

                // Right Jacobian Mode Vocab Chips & RankMe Summary
                Rectangle {
                    Layout.preferredWidth: 280; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: parent.width - 20; x: 10; y: 10; spacing: 10

                            Text { text: qsTr("JACOBIAN METRICS"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                            GridLayout {
                                Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 6
                                Repeater {
                                    model: [
                                        { k: "RankMe",   v: jacCanvas.hasData ? jacCanvas.rankMe.toFixed(2) : "—" },
                                        { k: "‖J‖_F",    v: jacCanvas.hasData ? jacCanvas.frobeniusEst.toFixed(2) : "—" },
                                        { k: "Max σ",    v: jacCanvas.hasData ? jacCanvas.maxContraction.toFixed(2) : "—" },
                                        { k: "Span",     v: jacCanvas.hasData ? ("L" + jacCanvas.srcLayer + "→L" + jacCanvas.dstLayer) : "—" }
                                    ]
                                    delegate: Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 4
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        Column {
                                            anchors.centerIn: parent; spacing: 2
                                            Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted; anchors.horizontalCenter: parent.horizontalCenter }
                                            Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol; anchors.horizontalCenter: parent.horizontalCenter }
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            Text {
                                readonly property var sm: jacCanvas.selectedMode
                                text: jacCanvas.hasData && sm.sigma !== undefined
                                      ? qsTr("MODE σ%1 = %2  (λ=%3)")
                                        .arg((sm.index || 0) + 1)
                                        .arg(Number(sm.sigma).toFixed(3))
                                        .arg(Number(sm.lyapunov || 0).toFixed(4))
                                      : qsTr("SINGULAR MODE VOCAB DECODING")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                            }

                            Text { text: qsTr("INPUT RIGHT SINGULAR VECTOR v_i"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            Flow {
                                Layout.fillWidth: true; spacing: 4
                                Repeater {
                                    model: jacCanvas.selectedMode.input_vocab || []
                                    delegate: Rectangle {
                                        height: 22; width: ivTxt.implicitWidth + 10; radius: 3
                                        color: root.cellCol; border.width: 1; border.color: root.accentCol
                                        Text { id: ivTxt; anchors.centerIn: parent; text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                    }
                                }
                            }

                            Text { text: qsTr("OUTPUT LEFT SINGULAR VECTOR u_i"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            Flow {
                                Layout.fillWidth: true; spacing: 4
                                Repeater {
                                    model: jacCanvas.selectedMode.output_vocab || []
                                    delegate: Rectangle {
                                        height: 22; width: ovTxt.implicitWidth + 10; radius: 3
                                        color: root.cellCol; border.width: 1; border.color: root.secondaryCol
                                        Text { id: ovTxt; anchors.centerIn: parent; text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 2: MODULAR DRAGGABLE / RESIZABLE LIVE LENS WIDGET CANVAS
            // ══════════════════════════════════════════════════════════════════════════════════
            ColumnLayout {
                spacing: 0

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 38
                    color: root.panelCol
                    Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                    RowLayout {
                        anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 6
                        Text { text: qsTr("ADD WIDGET:"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Repeater {
                            model: [
                                { t: "logit_race", l: "Logit Race" },
                                { t: "word_space", l: "Word Space 3D" },
                                { t: "flow_volume", l: "Flow Volume" },
                                { t: "poincare_disk", l: "Poincaré" },
                                { t: "depth_matrix", l: "Depth Matrix" },
                                { t: "stream_anatomy", l: "Streams" },
                                { t: "dynamic_temp", l: "Dyn Temp" },
                                { t: "rs_compare", l: "R/S Compare" }
                            ]
                            delegate: Rectangle {
                                height: 22; width: awTxt.implicitWidth + 12; radius: 3
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text { id: awTxt; anchors.centerIn: parent; text: "+ " + modelData.l; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        var px = modHover.hovered ? Math.max(10, modHover.point.position.x - 160) : (24 + modularWidgets.count * 26)
                                        var py = modHover.hovered ? Math.max(10, modHover.point.position.y - 100) : (24 + modularWidgets.count * 22)
                                        modularWidgets.append({ title: modelData.l, wtype: modelData.t, w: 400, h: 250, wx: px, wy: py })
                                    }
                                }
                            }
                        }
                        Item { Layout.fillWidth: true }
                    }
                }

                Item {
                    id: modCanvas
                    Layout.fillWidth: true; Layout.fillHeight: true
                    clip: true
                    HoverHandler { id: modHover }

                    Repeater {
                        model: modularWidgets
                        delegate: Rectangle {
                            id: card
                            x: model.wx; y: model.wy
                            width: model.w; height: model.h
                            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                            color: root.panelCol; border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                anchors.fill: parent; spacing: 0
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 24
                                    color: root.cellCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6
                                        Text { text: model.title; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol; Layout.fillWidth: true }
                                        Text {
                                            text: "×"; font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: modularWidgets.remove(index) }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; anchors.rightMargin: 22
                                        drag.target: card; drag.minimumX: 0; drag.minimumY: 0
                                        cursorShape: Qt.SizeAllCursor
                                    }
                                }
                                LensWidgetItem {
                                    Layout.fillWidth: true; Layout.fillHeight: true
                                    source: root.tapSource
                                    widgetType: model.wtype
                                    accentColor: root.accentCol
                                    bgColor: root.groundCol
                                }
                            }

                            // Bottom-right resize grip
                            Rectangle {
                                width: 12; height: 12
                                anchors.right: parent.right; anchors.bottom: parent.bottom
                                color: root.accentCol; opacity: 0.45
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.SizeFDiagCursor
                                    property point startPt
                                    property real startW
                                    property real startH
                                    onPressed: function(mouse) { startPt = mapToItem(modCanvas, mouse.x, mouse.y); startW = card.width; startH = card.height }
                                    onPositionChanged: function(mouse) {
                                        var p = mapToItem(modCanvas, mouse.x, mouse.y)
                                        card.width = Math.max(240, startW + (p.x - startPt.x))
                                        card.height = Math.max(160, startH + (p.y - startPt.y))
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

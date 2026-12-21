import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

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

    property string rawResponse: ""
    property int rawStatusCode: 0

    ListModel {
        id: lexModel
        ListElement { tokenId: 0; label: "Example token"; bias: -4.0 }
    }

    Connections {
        target: engine
        function onRawProbeFinished(code, resp) {
            root.rawStatusCode = code
            root.rawResponse = resp
        }
    }

    ScrollView {
        anchors.fill: parent; clip: true; contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24; x: 12; y: 12; spacing: 12

            // ── TOP ROW: LIVE LOGS + HERMES WATCHER & LEGACY PORT ALIAS TABLE ────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // Live autobrane-serve logs
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 280
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: qsTr("LIVE AUTOBRANE-SERVE LOGS (/v1/logs)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                height: 22; width: 66; radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: qsTr("REFRESH"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.pollLogs() }
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            ListView {
                                anchors.fill: parent; anchors.margins: 6; clip: true
                                model: engine.logs.length > 0 ? engine.logs : [qsTr("Waiting for autobrane-serve log stream at %1…").arg(engine.apiBaseUrl)]
                                delegate: Text {
                                    width: parent ? parent.width : 300
                                    text: modelData
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: engine.logs.length > 0 ? theme.textPrimary : theme.textMuted
                                    wrapMode: Text.WrapAnywhere
                                }
                            }
                        }
                    }
                }

                // Hermes Switch-Watcher Feed + Legacy Port-Alias Status Table
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 280
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        Text { text: qsTr("HERMES SWITCH-WATCHER & LEGACY PORT ALIASES"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }

                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 46; radius: 4
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 6; spacing: 2
                                Text {
                                    text: engine.lastWatcherEvent.target
                                          ? qsTr("Last Hermes Event: %1 (%2) · %3").arg(engine.lastWatcherEvent.target).arg(engine.lastWatcherEvent.reason || "").arg(engine.lastWatcherEvent.ok ? "OK" : "ERR")
                                          : qsTr("Hermes Watcher: monitoring ~/.hermes for model swaps")
                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                }
                                Text {
                                    text: engine.lastSwap.target
                                          ? qsTr("Last VRAM Swap: %1 in %2 ms (%3)").arg(engine.lastSwap.target).arg(Math.round(engine.lastSwap.duration_ms || 0)).arg(engine.lastSwap.reason || "")
                                          : qsTr("Master Endpoint: %1").arg(engine.apiBaseUrl)
                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                }
                            }
                        }

                        ListView {
                            Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                            spacing: 4
                            model: engine.legacyPortTable()
                            delegate: Rectangle {
                                width: ListView.view ? ListView.view.width : 0
                                height: 24; radius: 3
                                color: root.cellCol; border.width: 1; border.color: modelData.loaded ? "#22C55E" : root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                    Text { text: ":" + modelData.legacy_port; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol; Layout.preferredWidth: 44 }
                                    Text { text: modelData.display_name || modelData.id; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                    Text {
                                        text: modelData.loaded ? qsTr("LOADED") : (modelData.files_present ? qsTr("READY") : qsTr("UNPACKED"))
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: modelData.loaded
                                        color: modelData.loaded ? "#86EFAC" : theme.textMuted
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── BOTTOM ROW: W_U LEXOTOMY BIAS EDITOR + RAW PROBE CONSOLE ─────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // W_U Lexotomy Bias Editor (/v1/lexotomy)
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 270
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: qsTr("W_U LEXOTOMY LOGIT BIAS EDITOR (%1)").arg(root.displayName); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                height: 24; width: 88; radius: 3; color: root.accentCol
                                Text { anchors.centerIn: parent; text: qsTr("APPLY BIAS"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentFgCol }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        var ids = [], bs = []
                                        for (var i = 0; i < lexModel.count; ++i) {
                                            ids.push(lexModel.get(i).tokenId)
                                            bs.push(lexModel.get(i).bias)
                                        }
                                        engine.applyLexotomy(root.modelId, ids, bs)
                                    }
                                }
                            }
                            Rectangle {
                                height: 24; width: 58; radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: qsTr("CLEAR"); font.family: "monospace"; font.pixelSize: 9; color: "#F87171" }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: { lexModel.clear(); engine.applyLexotomy(root.modelId, [], []) }
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.preferredWidth: 96; Layout.preferredHeight: 28; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput { id: lexTokId; anchors.fill: parent; anchors.margins: 5; text: "151645"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput { id: lexLbl; anchors.fill: parent; anchors.margins: 5; text: "Token note"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                            }
                            Rectangle {
                                Layout.preferredWidth: 74; Layout.preferredHeight: 28; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput { id: lexBias; anchors.fill: parent; anchors.margins: 5; text: "-6.0"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                            }
                            Rectangle {
                                Layout.preferredWidth: 52; Layout.preferredHeight: 28; radius: 4
                                color: root.secondaryCol
                                Text { anchors.centerIn: parent; text: "+ ADD"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#070912" }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: lexModel.append({ tokenId: parseInt(lexTokId.text) || 0, label: lexLbl.text, bias: parseFloat(lexBias.text) || 0.0 })
                                }
                            }
                        }

                        ListView {
                            Layout.fillWidth: true; Layout.fillHeight: true; clip: true; spacing: 4
                            model: lexModel
                            delegate: Rectangle {
                                width: ListView.view ? ListView.view.width : 0
                                height: 28; radius: 3
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                    Text { text: "#" + model.tokenId; font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol; Layout.preferredWidth: 68 }
                                    Text { text: model.label; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                    Text { text: (model.bias >= 0 ? "+" : "") + model.bias.toFixed(1); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: model.bias < 0 ? "#F87171" : "#86EFAC" }
                                    Text {
                                        text: "×"; font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: lexModel.remove(index) }
                                    }
                                }
                            }
                        }
                    }
                }

                // Raw HTTP / JSON Probe Console
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 270
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 6
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: qsTr("RAW PROBE CONSOLE"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: root.rawStatusCode > 0
                                text: "HTTP " + root.rawStatusCode
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: root.rawStatusCode >= 200 && root.rawStatusCode < 300 ? "#86EFAC" : "#F87171"
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            ComboBox { id: probeMethod; Layout.preferredWidth: 84; model: ["GET", "POST"] }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 30; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput { id: probePath; anchors.fill: parent; anchors.margins: 6; text: "/status"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                            }
                            Rectangle {
                                Layout.preferredWidth: 68; Layout.preferredHeight: 30; radius: 4; color: root.accentCol
                                Text { anchors.centerIn: parent; text: qsTr("SEND"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentFgCol }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.sendRawProbe(probeMethod.currentText, probePath.text, probeBody.text) }
                            }
                        }
                        Rectangle {
                            visible: probeMethod.currentText === "POST"
                            Layout.fillWidth: true; Layout.preferredHeight: 50; radius: 4
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput { id: probeBody; anchors.fill: parent; anchors.margins: 6; text: "{\"model\": \"" + root.modelId + "\"}"; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; selectByMouse: true }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true; radius: 4
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            ScrollView {
                                anchors.fill: parent; anchors.margins: 6; clip: true
                                TextArea {
                                    readOnly: true; wrapMode: TextArea.Wrap
                                    text: root.rawResponse.length > 0 ? root.rawResponse : qsTr("Send any GET/POST probe to %1").arg(engine.apiBaseUrl)
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: root.rawResponse.length > 0 ? theme.textPrimary : theme.textMuted
                                    background: null
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

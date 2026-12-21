import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Rectangle {
    id: overlay
    color: Qt.rgba(0.02, 0.03, 0.06, 0.78)

    property color panelCol: "#0F1426"
    property color cellCol: "#131A30"
    property color borderCol: "#243154"
    property color accentCol: "#F59E0B"

    signal closeRequested()

    MouseArea {
        anchors.fill: parent
        onClicked: overlay.closeRequested()
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 560)
        height: contentCol.implicitHeight + 36
        radius: Math.min(8, theme.radius > 0 ? theme.radius : 8)
        color: overlay.panelCol
        border.width: 1.5
        border.color: overlay.accentCol

        MouseArea { anchors.fill: parent }

        ColumnLayout {
            id: contentCol
            anchors.fill: parent
            anchors.margins: 18
            spacing: 12

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: qsTr("Keyboard Shortcuts")
                    font.family: "monospace"
                    font.pixelSize: 14
                    font.bold: true
                    color: theme.textPrimary
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: qsTr("ESC / ? to close")
                    font.family: "monospace"
                    font.pixelSize: 10
                    color: theme.textMuted
                }
            }

            Rectangle { Layout.fillWidth: true; height: 1; color: overlay.borderCol }

            GridLayout {
                Layout.fillWidth: true
                columns: 2
                columnSpacing: 16
                rowSpacing: 8

                Repeater {
                    model: [
                        { key: "Space", desc: qsTr("Start Server (Unloaded) or Stop autobrane-serve daemon") },
                        { key: "L", desc: qsTr("Load or Unload active tab's model into VRAM") },
                        { key: "R", desc: qsTr("Restart autobrane-serve daemon in unloaded standby") },
                        { key: "O", desc: qsTr("Toggle collapsible Live Output drawer across all tabs") },
                        { key: "0", desc: qsTr("Zero all active Affect Lab steering strengths on current model") },
                        { key: "1", desc: qsTr("Switch to Xenobrane Multi-Model Studio") },
                        { key: "2 – 8", desc: qsTr("Switch directly to Model Tabs 1–7") },
                        { key: "Ctrl+R", desc: qsTr("Refresh server status, hardware, and bundles") },
                        { key: "?", desc: qsTr("Toggle this keyboard shortcut overlay") },
                        { key: "Esc", desc: qsTr("Close overlay or blur active text input") },
                        { key: "Q", desc: qsTr("Quit Autobrane Studio") },
                        { key: "Drag / Wheel", desc: qsTr("Orbit 3D brane & zoom in Autobrane / Xenobrane / Space") },
                        { key: "Click / Right-Click", desc: qsTr("Drop +β excitation or -β ablation pin on Xenobrane") }
                    ]
                    delegate: RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        Rectangle {
                            Layout.preferredWidth: 118
                            Layout.preferredHeight: 24
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: overlay.cellCol
                            border.width: 1
                            border.color: overlay.borderCol
                            Text {
                                anchors.centerIn: parent
                                text: modelData.key
                                font.family: "monospace"
                                font.pixelSize: 10
                                font.bold: true
                                color: overlay.accentCol
                            }
                        }
                        Text {
                            Layout.fillWidth: true
                            text: modelData.desc
                            font.pixelSize: 11
                            color: theme.textPrimary
                            wrapMode: Text.WordWrap
                        }
                    }
                }
            }
        }
    }
}

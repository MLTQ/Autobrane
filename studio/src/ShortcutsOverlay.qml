import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: overlay
    color: theme.lightMode ? "#99141416" : "#cc030304"
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    signal closeRequested()
    MouseArea { anchors.fill: parent; onClicked: overlay.closeRequested() }

    component Group: ColumnLayout {
        required property string heading
        required property var commands
        Layout.fillWidth: true
        Layout.alignment: Qt.AlignTop
        Layout.preferredWidth: 1
        spacing: 7
        Text {
            text: parent.heading.toUpperCase()
            font.family: "monospace"
            font.pixelSize: 11
            font.bold: true
            font.letterSpacing: 1.0
            color: theme.textMuted
            Layout.bottomMargin: 4
        }
        Repeater {
            model: parent.commands
            delegate: RowLayout {
                required property var modelData
                Layout.fillWidth: true
                spacing: 12
                Rectangle {
                    Layout.preferredWidth: 94
                    Layout.preferredHeight: 24
                    radius: 0
                    color: overlay.cellCol
                    border.width: 1
                    border.color: overlay.borderCol
                    Text {
                        anchors.centerIn: parent
                        text: modelData[0]
                        font.family: "monospace"
                        font.pixelSize: 11
                        font.bold: true
                        color: theme.textPrimary
                    }
                }
                Text {
                    Layout.fillWidth: true
                    text: modelData[1]
                    font.pixelSize: 12
                    color: theme.textPrimary
                    wrapMode: Text.WordWrap
                }
            }
        }
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 820)
        height: content.implicitHeight + 48
        radius: 0
        color: overlay.panelCol
        border.width: 1
        border.color: theme.borderStrong
        MouseArea { anchors.fill: parent }
        ColumnLayout {
            id: content
            anchors.fill: parent
            anchors.margins: 24
            spacing: 18
            RowLayout {
                Layout.fillWidth: true
                Text {
                    Layout.fillWidth: true
                    text: "SHORTCUTS"
                    font.family: "monospace"
                    font.pixelSize: 15
                    font.bold: true
                    font.letterSpacing: 1.4
                    color: theme.textPrimary
                }
                StudioButton {
                    text: "Esc"
                    compact: true
                    tip: qsTr("Close shortcuts overlay")
                    onClicked: overlay.closeRequested()
                }
            }
            Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: overlay.borderCol }
            RowLayout {
                Layout.fillWidth: true
                spacing: 32
                Group {
                    heading: qsTr("Studio")
                    commands: [
                        ["1", qsTr("Open Xenobrane")],
                        ["2 – 8", qsTr("Switch models")],
                        ["D", qsTr("Toggle Daylight Stone / Obsidian Dark")],
                        ["O", qsTr("Toggle live output drawer")],
                        ["Ctrl+R", qsTr("Refresh status and bundles")],
                        ["Space", qsTr("Start or stop the server")],
                        ["L", qsTr("Load or unload this model")],
                        ["R", qsTr("Restart the server")],
                        ["?", qsTr("Show keyboard shortcuts")],
                        ["Esc", qsTr("Close overlay or leave input")],
                        ["Q", qsTr("Quit Autobrane")]
                    ]
                }
                Group {
                    heading: qsTr("Brane & Flights")
                    commands: [
                        ["0", qsTr("Reset steering strengths")],
                        ["Ctrl+I", qsTr("Toggle the inspector")],
                        ["Click", qsTr("Highlight a peak or jump to a layer")],
                        ["Drag", qsTr("Orbit the 3D wireframe")],
                        ["Wheel", qsTr("Move through layers in full stack")],
                        ["Ctrl+Wheel", qsTr("Zoom the surface")],
                        ["Shift+Click", qsTr("Drop an excitation sculpt pin")],
                        ["Right-Click", qsTr("Drop an ablation sculpt pin")],
                        ["Alt+Click", qsTr("Run SelfIE at exact coordinate")]
                    ]
                }
            }
        }
    }
}

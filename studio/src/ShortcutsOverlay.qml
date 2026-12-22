import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: overlay
    color: "#bb060910"
    property color panelCol: "#171d27"
    property color cellCol: "#202835"
    property color borderCol: "#2b3442"
    property color accentCol: "#F59E0B"
    signal closeRequested()
    MouseArea { anchors.fill: parent; onClicked: overlay.closeRequested() }

    component Group: ColumnLayout {
        required property string heading
        required property var commands
        Layout.fillWidth: true
        Layout.alignment: Qt.AlignTop
        Layout.preferredWidth: 1
        spacing: 8
        Text {
            text: parent.heading
            font.pixelSize: 14; font.weight: Font.DemiBold
            color: overlay.accentCol
            Layout.bottomMargin: 6
        }
        Repeater {
            model: parent.commands
            delegate: RowLayout {
                required property var modelData
                Layout.fillWidth: true
                spacing: 14
                Rectangle {
                    Layout.preferredWidth: 96
                    Layout.preferredHeight: 28
                    radius: Math.min(4, theme.radius)
                    color: overlay.cellCol
                    Text {
                        anchors.centerIn: parent
                        text: modelData[0]
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        color: theme.textPrimary
                    }
                }
                Text {
                    Layout.fillWidth: true
                    text: modelData[1]
                    font.pixelSize: 13
                    color: theme.textPrimary
                    wrapMode: Text.WordWrap
                }
            }
        }
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 852)
        height: content.implicitHeight + 56
        radius: Math.min(6, theme.radius)
        color: overlay.panelCol
        border.width: 1
        border.color: overlay.borderCol
        MouseArea { anchors.fill: parent }
        ColumnLayout {
            id: content
            anchors.fill: parent
            anchors.margins: 28
            spacing: 22
            RowLayout {
                Layout.fillWidth: true
                Text {
                    Layout.fillWidth: true
                    text: qsTr("Keyboard Shortcuts")
                    font.pixelSize: 21; font.weight: Font.DemiBold
                    color: theme.textPrimary
                }
                StudioButton {
                    text: qsTr("Close") + "   Esc"
                    onClicked: overlay.closeRequested()
                }
            }
            Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: overlay.borderCol }
            RowLayout {
                Layout.fillWidth: true
                spacing: 36
                Group {
                    heading: qsTr("Studio")
                    commands: [
                        ["1", qsTr("Open Xenobrane")],
                        ["2 – 8", qsTr("Switch models")],
                        ["O", qsTr("Toggle live output")],
                        ["Ctrl+R", qsTr("Refresh status and bundles")],
                        [qsTr("Space"), qsTr("Start or stop the server")],
                        ["L", qsTr("Load or unload this model")],
                        ["R", qsTr("Restart the server")],
                        ["?", qsTr("Show keyboard shortcuts")],
                        ["Esc", qsTr("Close help or leave a text field")],
                        ["Q", qsTr("Quit Autobrane")]
                    ]
                }
                Group {
                    heading: qsTr("Models and flights")
                    commands: [
                        ["0", qsTr("Reset steering strengths")],
                        ["Ctrl+I", qsTr("Toggle the flight inspector")],
                        [qsTr("Click"), qsTr("Highlight a peak or jump to a layer")],
                        [qsTr("Drag"), qsTr("Orbit the surface")],
                        [qsTr("Wheel"), qsTr("Move through layers in full stack")],
                        [qsTr("Ctrl+wheel"), qsTr("Zoom the surface")],
                        [qsTr("Shift+click"), qsTr("Add an excitation pin")],
                        [qsTr("Right-click"), qsTr("Add an ablation pin on Xenobrane")]
                    ]
                }
            }
        }
    }
}

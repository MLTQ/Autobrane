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

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "space_pack_" + root.modelId)
                viewer.spacePath = path
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        ColumnLayout {
            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

            // Top Toolbar
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: 42
                color: root.panelCol
                Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 8

                    Text { text: qsTr("EMBEDDED VOCABULARY SPACE · %1").arg(root.displayName); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                    // View modes A3 / A3L / A2
                    Repeater {
                        model: ["A3", "A3L", "A2"]
                        delegate: Rectangle {
                            readonly property bool on: viewer.viewMode === modelData
                            height: 24; width: 38; radius: 3
                            color: on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25) : root.cellCol
                            border.width: 1; border.color: on ? root.accentCol : root.borderCol
                            Text { anchors.centerIn: parent; text: modelData; font.family: "monospace"; font.pixelSize: 9; color: on ? theme.textPrimary : theme.textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: viewer.viewMode = modelData }
                        }
                    }

                    // Color modes
                    Repeater {
                        model: [
                            { id: "cat",  l: qsTr("CAT") },
                            { id: "norm", l: qsTr("NORM") },
                            { id: "fid",  l: qsTr("FID") },
                            { id: "iso",  l: qsTr("ISO") }
                        ]
                        delegate: Rectangle {
                            readonly property bool on: viewer.colorMode === modelData.id
                            height: 24; width: 42; radius: 3
                            color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                            border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                            Text { anchors.centerIn: parent; text: modelData.l; font.family: "monospace"; font.pixelSize: 9; color: on ? theme.textPrimary : theme.textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: viewer.colorMode = modelData.id }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    Rectangle {
                        height: 24; width: 76; radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                        Text { anchors.centerIn: parent; text: qsTr("RESET CAM"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: viewer.resetCamera() }
                    }
                    Rectangle {
                        height: 24; width: 82; radius: 3; color: root.cellCol; border.width: 1; border.color: root.accentCol
                        Text { anchors.centerIn: parent; text: qsTr("OPEN SPACE"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onClicked: filePicker.openFile(qsTr("Open Vocabulary Space Pack (.bin)"), "space_pack_" + root.modelId)
                        }
                    }
                }
            }

            SpaceViewerItem {
                id: viewer
                Layout.fillWidth: true; Layout.fillHeight: true
                source: root.tapSource
                spacePath: engine.spacePackPath(root.modelId)
                accentColor: root.accentCol
            }

            // Bottom 4D Trace Playback Bar
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: 36
                color: root.panelCol
                Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; height: 1; color: root.borderCol }
                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 8
                    Rectangle {
                        Layout.preferredWidth: 56; Layout.preferredHeight: 22; radius: 3
                        color: viewer.playing ? root.accentCol : root.cellCol
                        border.width: 1; border.color: root.borderCol
                        Text { anchors.centerIn: parent; text: viewer.playing ? qsTr("PAUSE") : qsTr("PLAY"); font.family: "monospace"; font.pixelSize: 9; color: viewer.playing ? root.accentFgCol : theme.textPrimary }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: viewer.togglePlay() }
                    }
                    Text { text: viewer.playbackStatus.length > 0 ? viewer.playbackStatus : viewer.statusText; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.fillWidth: true; elide: Text.ElideRight }
                    Text { text: viewer.selectionText; font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol }
                }
            }
        }

        // Right Search & Category Sidebar
        Rectangle {
            Layout.preferredWidth: 260; Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

            ColumnLayout {
                anchors.fill: parent; anchors.margins: 10; spacing: 8
                Text { text: qsTr("TOKEN SEARCH & FLY-TO"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 4
                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                    TextInput {
                        id: spaceSearch
                        anchors.fill: parent; anchors.margins: 6
                        font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                        onAccepted: viewer.search(text)
                    }
                    Text {
                        anchors.fill: parent; anchors.margins: 6
                        visible: spaceSearch.text.length === 0
                        text: qsTr("Search token & press Enter…")
                        font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                        verticalAlignment: Text.AlignVCenter
                    }
                }
                RowLayout {
                    Layout.fillWidth: true; spacing: 6
                    Switch { text: qsTr("Regions"); checked: viewer.showRegions; onToggled: viewer.showRegions = checked; font.family: "monospace"; font.pixelSize: 9 }
                    Switch { text: qsTr("Orbit"); checked: viewer.autoOrbit; onToggled: viewer.autoOrbit = checked; font.family: "monospace"; font.pixelSize: 9 }
                }
                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                Text { text: qsTr("CATEGORIES"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol }
                ScrollView {
                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                    Flow {
                        width: parent.width; spacing: 5
                        Repeater {
                            model: viewer.categories
                            delegate: Rectangle {
                                height: 22; width: catLbl.implicitWidth + 14; radius: 3
                                color: modelData.hidden ? root.cellCol : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.20)
                                border.width: 1; border.color: modelData.hidden ? root.borderCol : (modelData.color || root.accentCol)
                                Text { id: catLbl; anchors.centerIn: parent; text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 9; color: modelData.hidden ? theme.textMuted : theme.textPrimary }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: viewer.toggleCategory(modelData.name) }
                            }
                        }
                    }
                }
            }
        }
    }
}

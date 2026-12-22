import QtQuick
import QtQuick.Layouts

Item {
    id: entry
    required property var modelData
    required property var surface
    required property color accent
    signal addPin()
    readonly property bool selected: surface.pinnedConceptId === modelData.id
    readonly property color tint: modelData.color || accent
    width: ListView.view.width
    height: 32

    Rectangle {
        anchors.fill: parent
        color: pointer.containsMouse || entry.selected || entry.surface.hoveredConceptId === entry.modelData.id ? "#16ffffff" : "transparent"
    }
    RowLayout {
        anchors.fill: parent
        anchors.bottomMargin: 3
        spacing: 8
        Text {
            Layout.preferredWidth: 19
            text: String(entry.modelData.rank).padStart(2, "0")
            font.family: "monospace"; font.pixelSize: 11
            color: theme.textMuted
        }
        Text {
            Layout.fillWidth: true; Layout.minimumWidth: 0
            text: (entry.selected ? "★ " : "") + entry.modelData.name
            font.pixelSize: 13
            font.weight: entry.selected || entry.modelData.rank <= 3 ? Font.DemiBold : Font.Normal
            elide: Text.ElideRight
            color: entry.selected ? "#ffe397" : theme.textPrimary
        }
        Text {
            text: Number(entry.modelData.cos).toFixed(3)
            font.family: "monospace"; font.pixelSize: 11
            color: theme.textPrimary
        }
        StudioButton {
            objectName: "pinConcept_" + entry.modelData.rank
            text: "+"
            compact: true
            tip: qsTr("Add a sculpt pin for %1").arg(entry.modelData.name)
            Accessible.name: tip
            onClicked: entry.addPin()
        }
    }
    Rectangle {
        anchors.bottom: parent.bottom
        width: parent.width - 32
        height: 2
        color: theme.studio.ground
        Rectangle {
            height: parent.height
            width: parent.width * Math.min(1, Math.max(0, Number(entry.modelData.pct)))
            color: entry.tint
            Behavior on width { NumberAnimation { duration: 90 } }
        }
    }
    MouseArea {
        id: pointer
        anchors.fill: parent
        anchors.rightMargin: 30
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onEntered: entry.surface.hoveredConceptId = entry.modelData.id
        onExited: if (entry.surface.hoveredConceptId === entry.modelData.id) entry.surface.hoveredConceptId = -1
        onClicked: entry.surface.pinnedConceptId = entry.selected ? -1 : entry.modelData.id
    }
}

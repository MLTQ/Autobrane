import QtQuick
import QtQuick.Layouts

// Minimal unlabeled concept readout row (no "Top Concepts" header, no 01..10 rank numbers).
// Full rank, cosine precision, and pin shortcuts live cleanly in the verbose hover tooltip.
Item {
    id: entry
    required property var modelData
    required property var surface
    required property color accent
    property string depthContext: ""
    signal addPin()

    readonly property bool selected: surface.pinnedConceptId === modelData.id
    readonly property bool hoveredRow: pointer.containsMouse || entry.surface.hoveredConceptId === entry.modelData.id
    readonly property string cosFormatted: Number(entry.modelData.cos).toFixed(3).replace(/^0\./, ".").replace(/^-0\./, "-.")
    width: ListView.view.width
    height: 28

    Rectangle {
        anchors.fill: parent
        radius: 0
        color: entry.hoveredRow || entry.selected ? theme.hover : "transparent"
        Rectangle {
            visible: entry.selected
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 2
            color: theme.amber
        }
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: entry.selected ? 6 : 2
        anchors.rightMargin: 2
        spacing: 8

        Text {
            Layout.fillWidth: true
            Layout.minimumWidth: 68
            text: entry.modelData.name
            font.pixelSize: 12
            font.weight: entry.selected || entry.modelData.rank <= 2 ? Font.DemiBold : Font.Normal
            elide: Text.ElideRight
            color: theme.textPrimary
        }

        // Inline razor-thin monochrome metric bar (amber only when pinned/selected)
        Rectangle {
            Layout.preferredWidth: 58
            Layout.preferredHeight: 2
            Layout.alignment: Qt.AlignVCenter
            color: theme.border
            Rectangle {
                height: parent.height
                width: parent.width * Math.min(1, Math.max(0, Number(entry.modelData.pct)))
                color: entry.selected ? theme.amber : theme.textPrimary
                Behavior on width { NumberAnimation { duration: 90 } }
            }
        }

        Text {
            Layout.preferredWidth: 34
            horizontalAlignment: Text.AlignRight
            text: entry.cosFormatted
            font.family: "monospace"
            font.pixelSize: 11
            color: entry.selected ? theme.amber : theme.textPrimary
        }

        StudioButton {
            objectName: "pinConcept_" + entry.modelData.rank
            text: "+"
            compact: true
            quiet: true
            implicitWidth: 20
            implicitHeight: 20
            tipHeading: qsTr("SCULPT PIN // +1.0")
            tip: qsTr("Drop an excitation sculpt pin for %1 onto the active brane surface.").arg(entry.modelData.name)
            Accessible.name: qsTr("Add a sculpt pin for %1").arg(entry.modelData.name)
            onClicked: entry.addPin()
        }
    }

    MouseArea {
        id: pointer
        anchors.fill: parent
        anchors.rightMargin: 24
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onEntered: entry.surface.hoveredConceptId = entry.modelData.id
        onExited: if (entry.surface.hoveredConceptId === entry.modelData.id) entry.surface.hoveredConceptId = -1
        onClicked: entry.surface.pinnedConceptId = entry.selected ? -1 : entry.modelData.id
    }

    StudioTip {
        visible: pointer.containsMouse
        stripeColor: entry.selected ? theme.amber : entry.accent
        heading: qsTr("TOP CONCEPTS · RANK %1%2")
            .arg(String(entry.modelData.rank).padStart(2, "0"))
            .arg(entry.depthContext.length > 0 ? (" · " + entry.depthContext) : "")
        text: qsTr("%1  (cosine %2)\nClick to track across layers · Click + or Shift+Click on map to drop sculpt pin.")
            .arg(entry.modelData.name)
            .arg(Number(entry.modelData.cos).toFixed(3))
    }
}

import QtQuick
import QtQuick.Controls

// Flat sharp-cornered single-word tab with hairline bottom rule and optional verbose hover tooltip.
AbstractButton {
    id: tab
    property bool selected: false
    property color accent: theme.borderStrong
    property string badge: ""
    property color badgeColor: theme.textMuted
    property bool compact: false
    property string tipHeading: ""
    property string tip: ""

    Accessible.role: Accessible.PageTab
    Accessible.selected: selected
    focusPolicy: Qt.TabFocus
    hoverEnabled: true
    implicitHeight: 38
    implicitWidth: content.implicitWidth + (compact ? 14 : 24)

    background: Rectangle {
        radius: 0
        color: tab.hovered || tab.visualFocus ? theme.hover : "transparent"
        Rectangle {
            visible: tab.selected || tab.visualFocus
            anchors.bottom: parent.bottom
            width: parent.width
            height: 2
            color: theme.borderStrong
        }
    }

    contentItem: Item {
        Row {
            id: content
            spacing: 5
            anchors.centerIn: parent
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: tab.text
                color: tab.selected || tab.hovered || tab.visualFocus ? theme.textPrimary : theme.textMuted
                font.pixelSize: tab.compact ? 12 : 13
                font.weight: tab.selected ? Font.DemiBold : Font.Normal
                font.letterSpacing: 0.15
            }
            Text {
                visible: tab.badge.length > 0
                anchors.verticalCenter: parent.verticalCenter
                text: tab.badge
                color: tab.selected ? theme.textPrimary : theme.textMuted
                font.family: "monospace"
                font.pixelSize: 10
                font.bold: true
            }
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }

    StudioTip {
        visible: tab.hovered && (tab.tip.length > 0 || tab.tipHeading.length > 0)
        heading: tab.tipHeading
        text: tab.tip
    }

    Keys.onReturnPressed: click()
}

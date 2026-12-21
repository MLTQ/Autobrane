import QtQuick
import QtQuick.Controls

AbstractButton {
    id: tab
    property bool selected: false
    property color accent: theme.tabAccent
    property string badge: ""
    property color badgeColor: accent
    property bool compact: false
    Accessible.role: Accessible.PageTab
    Accessible.selected: selected
    focusPolicy: Qt.TabFocus
    hoverEnabled: true
    implicitHeight: 44
    implicitWidth: content.implicitWidth + (compact ? 16 : 28)
    background: Rectangle {
        color: tab.hovered || tab.visualFocus ? "#10ffffff" : "transparent"
        Rectangle {
            visible: tab.selected || tab.visualFocus
            anchors.bottom: parent.bottom
            width: parent.width
            height: 2
            color: tab.visualFocus ? theme.textPrimary : tab.accent
        }
    }
    contentItem: Item {
        Row {
            id: content
            spacing: 7
            anchors.centerIn: parent
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: tab.text
                color: tab.selected || tab.hovered || tab.visualFocus ? theme.textPrimary : theme.textMuted
                font.pixelSize: tab.compact ? 12 : 13
                font.weight: tab.selected ? Font.DemiBold : Font.Medium
            }
            Rectangle {
                visible: tab.badge.length > 0
                anchors.verticalCenter: parent.verticalCenter
                width: badgeText.implicitWidth + 10
                height: 17
                radius: Math.min(4, theme.radius)
                color: Qt.rgba(tab.badgeColor.r, tab.badgeColor.g, tab.badgeColor.b, .16)
                Text {
                    id: badgeText
                    anchors.centerIn: parent
                    text: tab.badge
                    color: Qt.tint(tab.badgeColor, "#36ffffff")
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                }
            }
        }
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
    Keys.onReturnPressed: click()
}

import QtQuick
import QtQuick.Controls

// Keep a single visual hierarchy for actions, selected options and ordinary tools.
AbstractButton {
    id: control
    property color accent: theme.studio.accent
    property bool primary: false
    property bool active: false
    property bool compact: false
    property string tip: ""
    property bool quiet: false
    focusPolicy: Qt.TabFocus
    implicitWidth: Math.max(compact ? 24 : 32, label.implicitWidth + (compact ? 14 : 24))
    implicitHeight: compact ? 24 : 32
    padding: 0
    hoverEnabled: true
    opacity: enabled ? 1 : 0.48
    background: Rectangle {
        radius: Math.min(5, theme.radius)
        color: control.down ? Qt.rgba(control.accent.r, control.accent.g, control.accent.b, .36)
             : control.primary && control.enabled ? (control.hovered ? Qt.lighter(control.accent, 1.1) : control.accent)
             : control.active ? Qt.rgba(control.accent.r, control.accent.g, control.accent.b, control.hovered ? .26 : .16)
             : control.hovered ? Qt.tint(theme.studio.cell, "#1dffffff")
             : control.quiet ? "transparent" : Qt.tint(theme.studio.cell, "#0affffff")
        border.width: control.visualFocus || (control.active && !control.primary) ? 1 : 0
        border.color: control.visualFocus ? theme.textPrimary : Qt.rgba(control.accent.r, control.accent.g, control.accent.b, .36)
    }
    contentItem: Text {
        id: label
        text: control.text
        font.pixelSize: control.compact ? 11 : 13
        font.weight: control.active || control.primary ? Font.DemiBold : Font.Medium
        color: control.primary && control.enabled && !control.down ? "#101520"
             : control.active ? Qt.tint(control.accent, "#40ffffff")
             : control.hovered || control.primary ? theme.textPrimary : "#ced6e2"
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    HoverHandler { cursorShape: control.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor }
    ToolTip.delay: 450
    ToolTip.visible: control.hovered && (tip.length > 0 || label.truncated)
    ToolTip.text: tip || text
    Keys.onReturnPressed: click()
}

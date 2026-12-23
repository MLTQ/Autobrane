import QtQuick
import QtQuick.Controls

// Sharp 0px architectural wireframe button supporting symbols, single words, and verbose hover tooltips.
AbstractButton {
    id: control
    property color accent: theme.borderStrong
    property bool primary: false
    property bool active: false
    property bool solidActive: false
    property bool compact: false
    property bool quiet: false
    property string iconName: ""
    property int iconSize: compact ? 13 : 15
    property color edgeColor: "transparent"
    property string tipHeading: ""
    property string tip: ""
    property color tipStripe: "transparent"

    readonly property bool iconOnly: iconName.length > 0 && text.length === 0
    readonly property bool inverted: (primary && enabled && !down) || (active && solidActive)
    readonly property color fgColor: {
        if (inverted) return theme.invertedFg
        if (active && !primary) return theme.textPrimary
        if (hovered || primary) return theme.textPrimary
        return theme.textPrimary
    }

    focusPolicy: Qt.TabFocus
    implicitWidth: iconOnly
        ? (compact ? 26 : 32)
        : Math.max(compact ? 24 : 32, rowContent.implicitWidth + (compact ? 14 : 20))
    implicitHeight: compact ? 24 : 30
    padding: 0
    hoverEnabled: true
    opacity: enabled ? 1.0 : 0.42

    background: Rectangle {
        radius: 0
        color: control.down ? theme.hover
             : control.inverted ? theme.invertedBg
             : control.hovered ? theme.hover
             : control.quiet && !control.active ? "transparent"
             : control.active ? theme.panel
             : theme.panel
        border.width: control.inverted ? 1
                    : control.visualFocus || control.active ? 1
                    : control.quiet && !control.hovered ? 0
                    : 1
        border.color: control.inverted ? theme.invertedBg
                    : control.visualFocus || control.active ? theme.borderStrong
                    : theme.border

        // Optional 2px semantic edge strip
        Rectangle {
            visible: control.edgeColor.a > 0
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 2
            color: control.edgeColor
        }

        // Crisp 4x4 top-right square indicator dot when active in wireframe mode
        Rectangle {
            visible: control.active && !control.inverted && !control.primary
            anchors.top: parent.top
            anchors.right: parent.right
            anchors.topMargin: 3
            anchors.rightMargin: 3
            width: 4
            height: 4
            radius: 0
            color: control.accent !== theme.borderStrong ? control.accent : theme.borderStrong
        }
    }

    contentItem: Item {
        Row {
            id: rowContent
            anchors.centerIn: parent
            spacing: control.iconName.length > 0 && control.text.length > 0 ? 6 : 0
            Image {
                visible: control.iconName.length > 0
                anchors.verticalCenter: parent.verticalCenter
                width: control.iconSize
                height: control.iconSize
                sourceSize: Qt.size(control.iconSize * 2, control.iconSize * 2)
                source: control.iconName.length > 0 ? theme.iconUrl(control.iconName, String(control.fgColor)) : ""
                fillMode: Image.PreserveAspectFit
                smooth: true
            }
            Text {
                id: label
                visible: control.text.length > 0
                anchors.verticalCenter: parent.verticalCenter
                text: control.text
                font.pixelSize: control.compact ? 11 : 12
                font.weight: control.active || control.primary ? Font.DemiBold : Font.Medium
                font.letterSpacing: control.compact ? 0.2 : 0.3
                color: control.fgColor
                elide: Text.ElideRight
            }
        }
    }

    HoverHandler { cursorShape: control.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor }

    StudioTip {
        visible: control.hovered && (control.tip.length > 0 || control.tipHeading.length > 0 || label.truncated)
        heading: control.tipHeading
        text: control.tip || control.text
        stripeColor: control.tipStripe
    }

    Keys.onReturnPressed: click()
}

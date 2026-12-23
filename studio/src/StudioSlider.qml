import QtQuick
import QtQuick.Controls

// Razor-thin hairline slider with a 0px vertical/horizontal needle indicator (zero round knobs).
Slider {
    id: control
    property color trackColor: theme.border
    property color activeColor: theme.textPrimary
    property color needleColor: theme.textPrimary
    property string tipHeading: ""
    property string tip: ""

    implicitWidth: orientation === Qt.Horizontal ? 120 : 22
    implicitHeight: orientation === Qt.Horizontal ? 20 : 120
    padding: 0
    hoverEnabled: true

    background: Item {
        x: control.leftPadding
        y: control.topPadding
        width: control.availableWidth
        height: control.availableHeight

        // Base hairline track
        Rectangle {
            visible: control.orientation === Qt.Horizontal
            anchors.verticalCenter: parent.verticalCenter
            width: parent.width
            height: 1
            color: control.trackColor
            Rectangle {
                width: control.visualPosition * parent.width
                height: 2
                anchors.verticalCenter: parent.verticalCenter
                color: control.activeColor
            }
        }
        Rectangle {
            visible: control.orientation === Qt.Vertical
            anchors.horizontalCenter: parent.horizontalCenter
            width: 1
            height: parent.height
            color: control.trackColor
            Rectangle {
                anchors.bottom: parent.bottom
                width: 2
                height: (1.0 - control.visualPosition) * parent.height
                anchors.horizontalCenter: parent.horizontalCenter
                color: control.activeColor
            }
        }
    }

    handle: Rectangle {
        x: control.orientation === Qt.Horizontal
           ? control.leftPadding + control.visualPosition * (control.availableWidth - width)
           : control.leftPadding + (control.availableWidth - width) / 2
        y: control.orientation === Qt.Horizontal
           ? control.topPadding + (control.availableHeight - height) / 2
           : control.topPadding + control.visualPosition * (control.availableHeight - height)
        width: control.orientation === Qt.Horizontal ? (control.pressed || control.hovered ? 3 : 2) : 14
        height: control.orientation === Qt.Horizontal ? 12 : (control.pressed || control.hovered ? 3 : 2)
        radius: 0
        color: control.needleColor
    }

    HoverHandler { cursorShape: control.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor }

    StudioTip {
        visible: control.hovered && (control.tip.length > 0 || control.tipHeading.length > 0)
        heading: control.tipHeading
        text: control.tip
    }
}

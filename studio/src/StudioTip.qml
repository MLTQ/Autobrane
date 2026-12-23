import QtQuick
import QtQuick.Controls

// Sharp-cornered carbon-ink verbose hover tooltip.
// Chrome stays quiet with symbols & single words; StudioTip carries full context on hover.
ToolTip {
    id: tip
    property string heading: ""
    property color stripeColor: "transparent"
    property int maxTipWidth: 330

    delay: 240
    timeout: -1
    padding: 0
    margins: 6
    enter: Transition {}
    exit: Transition {}

    background: Rectangle {
        color: theme.tooltipBg
        border.width: 1
        border.color: theme.tooltipBorder
        radius: 0
        Rectangle {
            visible: tip.stripeColor.a > 0
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: 2
            color: tip.stripeColor
        }
    }

    contentItem: Column {
        width: Math.min(tip.maxTipWidth, Math.max(headTxt.implicitWidth, bodyTxt.implicitWidth)) + 20
        topPadding: tip.stripeColor.a > 0 ? 9 : 7
        bottomPadding: 8
        leftPadding: 10
        rightPadding: 10
        spacing: tip.heading.length > 0 && tip.text.length > 0 ? 3 : 0

        Text {
            id: headTxt
            visible: tip.heading.length > 0
            width: Math.min(tip.maxTipWidth, implicitWidth)
            text: tip.heading
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: true
            font.letterSpacing: 0.7
            color: tip.stripeColor.a > 0 ? tip.stripeColor : theme.tooltipFg
            wrapMode: Text.Wrap
        }
        Text {
            id: bodyTxt
            visible: tip.text.length > 0
            width: Math.min(tip.maxTipWidth, implicitWidth)
            text: tip.text
            font.family: "monospace"
            font.pixelSize: 11
            lineHeight: 1.28
            color: tip.heading.length > 0 ? theme.tooltipMuted : theme.tooltipFg
            wrapMode: Text.Wrap
        }
    }
}

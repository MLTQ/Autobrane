import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: panel
    required property var surface
    required property var workspace
    property bool multiModel: false
    readonly property var probes: surface.probes
    readonly property int count: probes.points.length
    readonly property bool available: engine.connected && !engine.chatBusy && !engine.swapping &&
                                      !engine.xenoFlightBusy && !engine.serverBusy
    readonly property color accent: workspace.accentCol
    readonly property color muted: theme.textMuted
    readonly property color ink: theme.textPrimary
    color: workspace.panelCol
    visible: surface.probing
    Layout.fillHeight: true
    Layout.preferredWidth: workspace.width < 1120 ? 300 : 350

    Rectangle {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 1
        color: panel.workspace.borderCol
    }

    component Copy: Text {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
        color: panel.muted
        font.pixelSize: 12
    }

    Connections {
        target: panel.probes
        function onFinished() { engine.pollStatus() }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8
        RowLayout {
            Copy {
                text: panel.multiModel ? qsTr("GROUP SELFIE") : qsTr("SELFIE")
                color: panel.ink
                font.family: "monospace"
                font.pixelSize: 12
                font.bold: true
                font.letterSpacing: 0.8
            }
            StudioButton {
                visible: panel.count > 0
                compact: true
                quiet: true
                text: qsTr("Clear")
                enabled: !panel.probes.busy
                onClicked: panel.probes.clear()
            }
            StudioButton {
                compact: true
                quiet: true
                iconName: "ic_close"
                tipHeading: qsTr("CLOSE SELFIE")
                tip: qsTr("Return to the standard inspector.")
                onClicked: panel.surface.probing = false
            }
        }
        Copy {
            visible: panel.count === 0
            text: panel.multiModel
                  ? qsTr("Click any coordinate (or Alt+Click) to compare across visible models.")
                  : qsTr("Click any coordinate (or Alt+Click) to decode via SelfIE.")
            font.pixelSize: 11
        }
        Copy {
            color: theme.amber
            visible: panel.probes.status.length > 0
            text: panel.probes.status
            font.family: "monospace"
            font.pixelSize: 11
        }
        Rectangle { color: panel.workspace.borderCol; Layout.fillWidth: true; implicitHeight: 1 }

        ScrollView {
            id: list
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            contentWidth: availableWidth
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            ColumnLayout {
                width: list.availableWidth - 6
                spacing: 10
                Repeater {
                    model: panel.probes.points
                    delegate: ColumnLayout {
                        id: point
                        required property var modelData
                        required property int index
                        Layout.fillWidth: true
                        spacing: 4
                        RowLayout {
                            spacing: 7
                            Rectangle {
                                implicitWidth: 20; implicitHeight: 20; radius: 0
                                color: theme.invertedBg
                                Text {
                                    anchors.centerIn: parent
                                    text: point.index + 1
                                    color: theme.invertedFg
                                    font.family: "monospace"
                                    font.pixelSize: 11; font.bold: true
                                }
                            }
                            Copy {
                                text: point.modelData.name
                                color: panel.ink; font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }
                            StudioButton {
                                objectName: "removeProbe_" + point.index
                                iconName: "ic_close"
                                tipHeading: qsTr("REMOVE POINT")
                                tip: qsTr("Remove SelfIE probe point %1.").arg(point.index + 1)
                                compact: true; quiet: true
                                enabled: !panel.probes.busy
                                onClicked: panel.probes.remove(point.index)
                            }
                        }
                        Copy { text: point.modelData.context; font.family: "monospace"; font.pixelSize: 10 }
                        Copy {
                            visible: point.modelData.conceptOnly
                            text: qsTr("Concept-only lift (Plato's Key).")
                            color: theme.amber
                            font.pixelSize: 11
                        }
                        Repeater {
                            model: point.modelData.groups
                            delegate: Rectangle {
                                id: group
                                required property var modelData
                                required property int index
                                property bool expanded: false
                                readonly property int count: modelData.members.length
                                readonly property var first: modelData.members[0]
                                Layout.fillWidth: true
                                implicitHeight: content.implicitHeight + 14
                                color: panel.workspace.cellCol
                                border.width: 1
                                border.color: panel.workspace.borderCol
                                radius: 0
                                ColumnLayout {
                                    id: content
                                    anchors.left: parent.left; anchors.right: parent.right
                                    anchors.top: parent.top; anchors.margins: 7
                                    spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Copy {
                                            text: group.modelData.names
                                            color: panel.accent
                                            font.family: "monospace"
                                            font.pixelSize: 11
                                            font.bold: true
                                        }
                                        StudioButton {
                                            objectName: "probeGroup_" + point.index + "_" + group.index
                                            visible: group.count > 1
                                            text: group.expanded ? qsTr("Fold") : String(group.count)
                                            compact: true
                                            tipHeading: qsTr("MEMBER RESPONSES")
                                            tip: qsTr("Expand or fold grouped model SelfIE responses.")
                                            onClicked: group.expanded = !group.expanded
                                        }
                                    }
                                    Copy {
                                        visible: !group.expanded
                                        text: group.modelData.answer || group.modelData.error ||
                                              group.modelData.state || qsTr("Ready")
                                        color: group.modelData.error ? theme.crimson : group.modelData.answer ? panel.ink : panel.muted
                                        font.pixelSize: group.modelData.answer ? 13 : 11
                                    }
                                    Repeater {
                                        model: group.expanded || group.count === 1 ? group.modelData.members : []
                                        delegate: ColumnLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            spacing: 2
                                            Copy {
                                                visible: group.expanded
                                                text: parent.modelData.name + " · " + parent.modelData.answer
                                                color: panel.ink; font.pixelSize: 12
                                            }
                                            Copy {
                                                visible: !parent.modelData.error
                                                text: parent.modelData.conceptOnly
                                                      ? parent.modelData.depth + qsTr(" · Concept only")
                                                      : parent.modelData.depth + " · " + parent.modelData.token +
                                                        " · cos " + parent.modelData.cosine.toFixed(3) +
                                                        (parent.modelData.latency ? " · " + Math.round(parent.modelData.latency) + "ms" : "")
                                                font.family: "monospace"
                                                font.pixelSize: 10
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        StudioButton {
            objectName: "runProbes"
            Layout.fillWidth: true
            primary: !panel.probes.busy
            accent: panel.accent
            enabled: panel.probes.busy || (panel.available && panel.probes.ready)
            text: panel.probes.busy ? qsTr("Stop")
                  : panel.probes.targets.length > 1 ? qsTr("Compare %1").arg(panel.probes.targets.length)
                  : qsTr("Decode")
            tipHeading: qsTr("EXECUTE SELFIE PROBES")
            tip: !engine.connected ? qsTr("Connect to autobrane-serve to run SelfIE.")
                 : qsTr("Loads one model at a time, decodes each coordinate via SelfIE, and restores the prior model.")
            onClicked: panel.probes.busy ? panel.probes.cancel() : panel.probes.run(engine.apiBaseUrl)
        }
    }
}

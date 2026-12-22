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
    Layout.preferredWidth: workspace.width < 1120 ? 310 : 366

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
        spacing: 9
        RowLayout {
            Copy {
                text: panel.multiModel ? qsTr("Group SelfIE") : qsTr("SelfIE probes")
                color: panel.ink
                font.pixelSize: 17
                font.weight: Font.DemiBold
            }
            StudioButton {
                visible: panel.count > 0
                compact: true
                quiet: true
                enabled: !panel.probes.busy
                text: qsTr("Clear")
                onClicked: panel.probes.clear()
            }
            StudioButton {
                compact: true
                quiet: true
                text: "×"
                tip: qsTr("Return to the inspector")
                onClicked: panel.surface.probing = false
            }
        }
        Copy {
            text: panel.count
                ? qsTr("Each point samples that exact brane coordinate (lifted via Plato's Key). Similar model responses fold together.")
                : (panel.multiModel
                   ? qsTr("Click any point on the 3D Xenobrane or 2D map (or Alt+Click anytime) to compare how each visible model interprets that spot.")
                   : qsTr("Click any point on the 3D Autobrane or 2D map (or Alt+Click anytime) to interpret that exact coordinate via SelfIE."))
        }
        Copy {
            color: panel.accent
            visible: panel.probes.status.length > 0
            text: panel.probes.status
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
                spacing: 12
                Repeater {
                    model: panel.probes.points
                    delegate: ColumnLayout {
                        id: point
                        required property var modelData
                        required property int index
                        Layout.fillWidth: true
                        spacing: 5
                        RowLayout {
                            spacing: 7
                            Rectangle {
                                implicitWidth: 23; implicitHeight: 22; radius: 5
                                color: panel.accent
                                Text {
                                    anchors.centerIn: parent
                                    text: point.index + 1
                                    color: "#0b1320"
                                    font.pixelSize: 12; font.bold: true
                                }
                            }
                            Copy {
                                text: point.modelData.name
                                color: panel.ink; font.pixelSize: 14
                                font.weight: Font.DemiBold
                            }
                            StudioButton {
                                objectName: "removeProbe_" + point.index
                                text: "×"
                                tip: qsTr("Remove point %1").arg(point.index + 1)
                                compact: true; quiet: true
                                enabled: !panel.probes.busy
                                onClicked: panel.probes.remove(point.index)
                            }
                        }
                        Copy { text: point.modelData.context; font.pixelSize: 11 }
                        Copy {
                            visible: point.modelData.conceptOnly
                            text: qsTr("Direct brane coordinate decode (lifted via Plato's Key without live token context).")
                            color: "#efb672"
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
                                implicitHeight: content.implicitHeight + 16
                                color: panel.workspace.cellCol
                                radius: 6
                                ColumnLayout {
                                    id: content
                                    anchors.left: parent.left; anchors.right: parent.right
                                    anchors.top: parent.top; anchors.margins: 8
                                    spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Copy {
                                            text: group.modelData.names
                                            color: panel.accent
                                            font.weight: Font.Medium
                                        }
                                        StudioButton {
                                            objectName: "probeGroup_" + point.index + "_" + group.index
                                            visible: group.count > 1
                                            text: group.expanded ? qsTr("Fold") : qsTr("Show %1").arg(group.count)
                                            compact: true
                                            onClicked: group.expanded = !group.expanded
                                        }
                                    }
                                    Copy {
                                        visible: !group.expanded
                                        text: group.modelData.answer || group.modelData.error ||
                                              group.modelData.state || qsTr("Ready")
                                        color: group.modelData.error ? "#ffae9e" : group.modelData.answer ? panel.ink : panel.muted
                                        font.pixelSize: group.modelData.answer ? 14 : 12
                                    }
                                    Repeater {
                                        model: group.expanded || group.count === 1 ? group.modelData.members : []
                                        delegate: ColumnLayout {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            spacing: 3
                                            Copy {
                                                visible: group.expanded
                                                text: parent.modelData.name + "  ·  " + parent.modelData.answer
                                                color: panel.ink; font.pixelSize: 13
                                            }
                                            Copy {
                                                visible: !parent.modelData.error
                                                text: parent.modelData.conceptOnly
                                                      ? parent.modelData.depth + qsTr("  ·  Concept only")
                                                      : parent.modelData.depth + "  ·  " + parent.modelData.token +
                                                      "  ·  cos " + parent.modelData.cosine.toFixed(3) +
                                                      (parent.modelData.latency ? "  ·  " + Math.round(parent.modelData.latency) + " ms" : "")
                                                font.pixelSize: 11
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
        Copy {
            text: !engine.connected ? qsTr("Connect to the server to run SelfIE.")
                : !panel.available && !panel.probes.busy ? qsTr("Wait for the active request to finish.")
                : qsTr("Loads one model at a time and restores the previous model. Steering stays unchanged.")
            font.pixelSize: 11
        }
        StudioButton {
            objectName: "runProbes"
            Layout.fillWidth: true
            primary: !panel.probes.busy
            accent: panel.accent
            enabled: panel.probes.busy || (panel.available && panel.probes.ready)
            text: panel.probes.busy ? qsTr("Stop after current request")
                  : panel.probes.targets.length > 1 ? qsTr("Compare %1 models").arg(panel.probes.targets.length)
                  : qsTr("Run SelfIE")
            onClicked: panel.probes.busy ? panel.probes.cancel() : panel.probes.run(engine.apiBaseUrl)
        }
    }
}

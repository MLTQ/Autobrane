import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Persistent collapsible Live Output Drawer docked across all Autobrane tabs (shortcut: O).
Rectangle {
    id: root
    objectName: "liveOutputDrawer"

    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property color secondaryCol: theme.tabSecondary

    property bool expanded: false
    property int expandedHeight: 186
    property int maxExpandedHeight: 420
    property bool showThinking: true
    property bool followOutput: true

    readonly property int headerHeight: 28
    readonly property bool isStreaming: (engine.liveRunId > 0 && !engine.liveFinished) || engine.chatBusy
    readonly property string activeReasoning: engine.liveReasoning.length > 0 ? engine.liveReasoning : engine.chatReasoning
    readonly property string activeContent: engine.liveContent.length > 0 ? engine.liveContent : engine.chatContent
    readonly property bool hasOutput: activeReasoning.length > 0 || activeContent.length > 0 || engine.liveRunId > 0

    readonly property color statusColor: {
        if (isStreaming) return theme.emerald
        if (hasOutput) return theme.textPrimary
        if (engine.connected) return theme.emerald
        return theme.textMuted
    }

    readonly property string statusLabel: {
        if (isStreaming) return "LIVE"
        if (hasOutput) return "DONE"
        if (engine.connected) return "IDLE"
        return "OFF"
    }

    readonly property string tickerText: {
        if (activeContent.length > 0) {
            var flat = activeContent.replace(/\s+/g, " ").trim()
            return flat.length > 140 ? ("…" + flat.slice(-140)) : flat
        }
        if (activeReasoning.length > 0) {
            var rflat = activeReasoning.replace(/\s+/g, " ").trim()
            return "[think] " + (rflat.length > 130 ? ("…" + rflat.slice(-130)) : rflat)
        }
        if (engine.connected) return engine.apiBaseUrl + "/v1/live"
        return qsTr("Offline · Space to start")
    }

    implicitHeight: expanded ? Math.max(116, Math.min(maxExpandedHeight, expandedHeight)) : headerHeight
    color: root.groundCol
    clip: true

    property bool cursorOn: true
    Timer {
        interval: 480
        repeat: true
        running: root.isStreaming && root.expanded
        onTriggered: root.cursorOn = !root.cursorOn
        onRunningChanged: if (!running) root.cursorOn = true
    }

    function scrollToBottom() {
        if (liveFlick.contentHeight > liveFlick.height) {
            liveFlick.contentY = liveFlick.contentHeight - liveFlick.height
        } else {
            liveFlick.contentY = 0
        }
    }

    Connections {
        target: engine
        function onLiveSnapshotChanged() {
            if (root.expanded && root.followOutput) Qt.callLater(root.scrollToBottom)
        }
        function onChatChanged() {
            if (root.expanded && root.followOutput) Qt.callLater(root.scrollToBottom)
        }
    }

    component MiniPill: StudioButton {
        property bool pillEnabled: true
        property color activeColor: theme.borderStrong
        enabled: pillEnabled
        accent: activeColor
        compact: true
    }

    // Top resize hairline + drag handle
    Rectangle {
        anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
        height: dragMa.containsMouse || dragMa.pressed ? 2 : 1
        color: (dragMa.containsMouse || dragMa.pressed) ? theme.borderStrong : root.borderCol
        z: 10
    }
    MouseArea {
        id: dragMa
        anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
        height: 6; z: 11; hoverEnabled: true; preventStealing: true
        cursorShape: Qt.SizeVerCursor
        property real startGlobalY: 0
        property int startHeight: 0
        onPressed: function(mouse) {
            startGlobalY = mapToGlobal(mouse.x, mouse.y).y
            startHeight = root.expanded ? root.expandedHeight : root.headerHeight
        }
        onPositionChanged: function(mouse) {
            if (!pressed) return
            var dy = startGlobalY - mapToGlobal(mouse.x, mouse.y).y
            var nextH = Math.round(startHeight + dy)
            if (nextH < 72) {
                root.expanded = false
            } else {
                root.expanded = true
                root.expandedHeight = Math.max(116, Math.min(root.maxExpandedHeight, nextH))
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: 1
        spacing: 0

        // ── Minimal 1-Line Live Telemetry Strip ──────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: root.headerHeight
            color: root.panelCol

            Rectangle {
                anchors.bottom: parent.bottom; width: parent.width; height: 1
                visible: root.expanded
                color: root.borderCol
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 8
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 6; Layout.preferredHeight: 6; radius: 0
                    color: root.isStreaming || engine.connected ? root.statusColor : "transparent"
                    border.width: root.isStreaming || engine.connected ? 0 : 1
                    border.color: theme.textMuted
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite
                        running: root.isStreaming
                        NumberAnimation { from: 1.0; to: 0.25; duration: 460 }
                        NumberAnimation { from: 0.25; to: 1.0; duration: 460 }
                    }
                }

                Text {
                    visible: engine.liveRunId > 0
                    text: "#" + engine.liveRunId +
                          (engine.liveModelKey.length > 0 ? (" " + engine.liveModelKey) : "")
                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                    color: theme.textPrimary
                }

                // Prompt preview (expanded) OR 1-line streaming ticker (collapsed)
                Item {
                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.left: parent.left; anchors.right: parent.right
                        elide: Text.ElideRight
                        font.family: "monospace"; font.pixelSize: 11
                        color: root.isStreaming ? theme.textPrimary : theme.textMuted
                        text: root.expanded
                              ? (engine.livePromptPreview.length > 0 ? ("↳ " + engine.livePromptPreview) : "")
                              : root.tickerText
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: root.expanded = !root.expanded
                    }
                }

                Text {
                    visible: engine.liveGeneratedTokens > 0 || engine.liveMeanPpl > 0
                    text: engine.liveGeneratedTokens + " tok" +
                          (engine.liveDecodeTps > 0 ? (" · " + engine.liveDecodeTps.toFixed(1) + " t/s") : "") +
                          (engine.liveMeanPpl > 0 ? (" · ppl " + engine.liveMeanPpl.toFixed(2)) : "")
                    font.family: "monospace"; font.pixelSize: 11
                    color: root.isStreaming ? theme.textPrimary : theme.textMuted
                }

                MiniPill {
                    visible: root.expanded
                    text: qsTr("Think")
                    active: root.showThinking
                    activeColor: theme.amber
                    tipHeading: qsTr("SHOW REASONING TRACE")
                    tip: qsTr("Display <think> chain-of-thought tokens in the live output drawer.")
                    onClicked: root.showThinking = !root.showThinking
                }
                MiniPill {
                    visible: root.expanded
                    text: qsTr("Follow")
                    active: root.followOutput
                    tipHeading: qsTr("AUTO-SCROLL")
                    tip: qsTr("Pin scroll position to the newest incoming token.")
                    onClicked: {
                        root.followOutput = !root.followOutput
                        if (root.followOutput) root.scrollToBottom()
                    }
                }
                MiniPill {
                    visible: root.expanded && root.hasOutput
                    iconName: "ic_copy"
                    tipHeading: qsTr("COPY OUTPUT")
                    tip: qsTr("Copy live response text to clipboard.")
                    onClicked: engine.copyLiveOutput(root.showThinking)
                }
                MiniPill {
                    visible: root.expanded && root.hasOutput
                    iconName: "ic_close"
                    tipHeading: qsTr("CLEAR BUFFER")
                    tip: qsTr("Clear the current live output preview.")
                    onClicked: engine.clearLiveDisplay()
                }
                MiniPill {
                    iconName: root.expanded ? "ic_down" : "ic_up"
                    implicitWidth: 22
                    implicitHeight: 20
                    active: root.expanded
                    tipHeading: qsTr("LIVE OUTPUT [O]")
                    tip: qsTr("Expand or collapse the real-time generation drawer (%1 · %2).")
                         .arg(root.statusLabel).arg(engine.apiBaseUrl)
                    onClicked: root.expanded = !root.expanded
                }
            }
        }

        // ── Expandable Streaming Readout Body ────────────────────────────────────────────────────
        Item {
            visible: root.expanded
            Layout.fillWidth: true
            Layout.fillHeight: true

            Flickable {
                id: liveFlick
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 12
                anchors.topMargin: 6; anchors.bottomMargin: 6
                contentWidth: width
                contentHeight: liveBodyCol.implicitHeight + 10
                boundsBehavior: Flickable.StopAtBounds
                clip: true
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                onContentHeightChanged: {
                    if (root.followOutput) root.scrollToBottom()
                }
                onContentYChanged: {
                    if (dragging || flicking) {
                        var dist = (contentHeight - height) - contentY
                        if (dist > 28) root.followOutput = false
                        else if (dist <= 8) root.followOutput = true
                    }
                }

                ColumnLayout {
                    id: liveBodyCol
                    width: liveFlick.width - 8
                    spacing: 7

                    Text {
                        visible: !root.hasOutput
                        Layout.fillWidth: true; Layout.topMargin: 18
                        horizontalAlignment: Text.AlignHCenter
                        font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                        wrapMode: Text.Wrap
                        text: engine.connected
                              ? qsTr("Listening on %1/v1/live").arg(engine.apiBaseUrl)
                              : qsTr("Press Space to start autobrane-serve.")
                    }

                    Rectangle {
                        visible: root.showThinking && root.activeReasoning.length > 0
                        Layout.fillWidth: true
                        implicitHeight: thinkEdit.contentHeight + 28
                        radius: 0
                        color: root.cellCol
                        border.width: 1; border.color: root.borderCol
                        clip: true

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 2; color: theme.amber
                        }
                        Text {
                            anchors.left: parent.left; anchors.leftMargin: 9
                            anchors.top: parent.top; anchors.topMargin: 4
                            text: "THINK"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.amber
                        }
                        TextEdit {
                            id: thinkEdit
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.leftMargin: 9; anchors.rightMargin: 8; anchors.topMargin: 16
                            readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap
                            font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                            text: root.activeReasoning + (root.isStreaming && root.activeContent.length === 0 && root.cursorOn ? " ▍" : "")
                        }
                    }

                    TextEdit {
                        visible: root.activeContent.length > 0 || (root.isStreaming && (!root.showThinking || root.activeReasoning.length === 0))
                        Layout.fillWidth: true
                        readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap
                        font.pixelSize: 13; color: theme.textPrimary
                        text: root.activeContent + (root.isStreaming && root.cursorOn ? "▍" : "")
                    }
                }
            }
        }
    }
}

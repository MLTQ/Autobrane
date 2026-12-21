import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Persistent collapsible Live Output Drawer docked across all Autobrane tabs (shortcut: O).
// Mirrors every generation flowing through autobrane-serve (/v1/chat/completions, /v1/messages,
// /v1/autobrane/branch_steer) with drag-resizable height and a 1-line live ticker when collapsed.
Rectangle {
    id: root
    objectName: "liveOutputDrawer"

    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"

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
        if (isStreaming) return "#4ade80"
        if (hasOutput) return root.secondaryCol
        if (engine.connected) return root.accentCol
        return "#64748b"
    }

    readonly property string statusLabel: {
        if (isStreaming) return qsTr("STREAMING")
        if (hasOutput) return qsTr("DONE")
        if (engine.connected) return qsTr("IDLE")
        return qsTr("OFFLINE")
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
        if (engine.connected) return qsTr("Listening on %1/v1/live — press O or click to expand").arg(engine.apiBaseUrl)
        return qsTr("Server offline — press Space to start unloaded")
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

    component MiniPill: Rectangle {
        id: mpRect
        property string text: ""
        property bool active: false
        property bool pillEnabled: true
        property color activeColor: root.accentCol
        signal clicked()

        height: 19
        implicitWidth: pillLbl.implicitWidth + 10
        radius: 3
        opacity: pillEnabled ? 1.0 : 0.42
        color: active ? Qt.rgba(activeColor.r, activeColor.g, activeColor.b, 0.22) : root.cellCol
        border.width: 1
        border.color: active ? activeColor : root.borderCol

        Text {
            id: pillLbl
            anchors.centerIn: parent
            text: mpRect.text
            font.family: "monospace"; font.pixelSize: 8; font.bold: mpRect.active
            color: mpRect.active ? theme.textPrimary : theme.textMuted
        }
        MouseArea {
            anchors.fill: parent
            enabled: mpRect.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: mpRect.clicked()
        }
    }

    // Top resize hairline + drag handle
    Rectangle {
        anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
        height: dragMa.containsMouse || dragMa.pressed ? 2 : 1
        color: (dragMa.containsMouse || dragMa.pressed) ? root.accentCol : root.borderCol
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

        // ── Header / 1-Line Live Ticker Strip ────────────────────────────────────────────────────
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
                anchors.leftMargin: 10; anchors.rightMargin: 8
                spacing: 7

                RowLayout {
                    spacing: 6
                    Rectangle {
                        width: 7; height: 7; radius: 4
                        color: root.statusColor
                        SequentialAnimation on opacity {
                            loops: Animation.Infinite
                            running: root.isStreaming
                            NumberAnimation { from: 1.0; to: 0.28; duration: 460 }
                            NumberAnimation { from: 0.28; to: 1.0; duration: 460 }
                        }
                    }
                    Text {
                        text: "LIVE OUTPUT"
                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; font.letterSpacing: 0.5
                        color: theme.textPrimary
                    }
                    Rectangle {
                        implicitWidth: stLbl.implicitWidth + 8; implicitHeight: 15; radius: 3
                        color: Qt.rgba(root.statusColor.r, root.statusColor.g, root.statusColor.b, 0.16)
                        border.width: 1; border.color: root.statusColor
                        Text {
                            id: stLbl; anchors.centerIn: parent
                            text: root.statusLabel
                            font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: root.statusColor
                        }
                    }
                    Rectangle {
                        visible: engine.liveRunId > 0
                        implicitWidth: runLbl.implicitWidth + 8; implicitHeight: 15; radius: 3
                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                        Text {
                            id: runLbl; anchors.centerIn: parent
                            text: "#" + engine.liveRunId +
                                  (engine.liveModelKey.length > 0 ? (" · " + engine.liveModelKey) : "") +
                                  (engine.liveEndpoint.length > 0 ? (" · " + engine.liveEndpoint.replace("/v1/chat/completions", "/v1/chat")) : "")
                            font.family: "monospace"; font.pixelSize: 8; color: theme.textPrimary
                        }
                    }
                }

                // Prompt preview (expanded) OR 1-line streaming ticker (collapsed)
                Item {
                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.left: parent.left; anchors.right: parent.right
                        elide: Text.ElideRight
                        font.family: "monospace"; font.pixelSize: 9
                        color: root.expanded ? theme.textMuted : (root.isStreaming ? theme.textPrimary : theme.textMuted)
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
                    font.family: "monospace"; font.pixelSize: 9
                    color: root.isStreaming ? root.accentCol : theme.textMuted
                }

                MiniPill {
                    visible: root.expanded
                    text: "THINK"
                    active: root.showThinking
                    activeColor: "#f59e0b"
                    onClicked: root.showThinking = !root.showThinking
                }
                MiniPill {
                    visible: root.expanded
                    text: "FOLLOW"
                    active: root.followOutput
                    onClicked: {
                        root.followOutput = !root.followOutput
                        if (root.followOutput) root.scrollToBottom()
                    }
                }
                MiniPill {
                    visible: root.expanded && root.hasOutput
                    text: "COPY"
                    onClicked: engine.copyLiveOutput(root.showThinking)
                }
                MiniPill {
                    visible: root.expanded && root.hasOutput
                    text: "CLR"
                    onClicked: engine.clearLiveDisplay()
                }
                MiniPill {
                    text: root.expanded ? "▾ O" : "▴ O"
                    active: root.expanded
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
                anchors.leftMargin: 10; anchors.rightMargin: 10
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
                        font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                        wrapMode: Text.Wrap
                        text: engine.connected
                              ? qsTr("Listening on %1/v1/live — every /v1/chat/completions, /v1/messages & /v1/autobrane/branch_steer output streams here in real time.").arg(engine.apiBaseUrl)
                              : qsTr("Start autobrane-serve (Space) to stream live generations across all tabs.")
                    }

                    // <think> Reasoning Trace Block
                    Rectangle {
                        visible: root.showThinking && root.activeReasoning.length > 0
                        Layout.fillWidth: true
                        implicitHeight: thinkEdit.contentHeight + 24
                        radius: 4
                        color: root.cellCol
                        border.width: 1; border.color: root.borderCol
                        clip: true

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 2; color: "#f59e0b"
                        }
                        Text {
                            anchors.left: parent.left; anchors.leftMargin: 9
                            anchors.top: parent.top; anchors.topMargin: 4
                            text: "THINKING"
                            font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#f59e0b"
                        }
                        TextEdit {
                            id: thinkEdit
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.leftMargin: 9; anchors.rightMargin: 8; anchors.topMargin: 16
                            readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            text: root.activeReasoning + (root.isStreaming && root.activeContent.length === 0 && root.cursorOn ? " ▍" : "")
                        }
                    }

                    // Main Assistant Response Block
                    TextEdit {
                        visible: root.activeContent.length > 0 || (root.isStreaming && (!root.showThinking || root.activeReasoning.length === 0))
                        Layout.fillWidth: true
                        readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap
                        font.pixelSize: 12; color: theme.textPrimary
                        text: root.activeContent + (root.isStreaming && root.cursorOn ? "▍" : "")
                    }
                }
            }
        }
    }
}

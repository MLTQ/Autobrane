import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    function refreshLocks() {
        flight.refreshSculptLocksFromServer()
    }

    Connections {
        target: engine
        function onSculptLocksReady(mid, locks) {
            if (mid === root.modelId)
                flight.ingestServerSculptLocks(locks)
        }
    }

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === "autobrane_pack_" + root.modelId)
                flight.packPath = path
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── VERTICAL CORTICAL DEPTH RAIL ─────────────────────────────────────────────────────
        Rectangle {
            Layout.preferredWidth: 54
            Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right; width: 1; color: root.borderCol }

            ColumnLayout {
                anchors.fill: parent; anchors.margins: 6; spacing: 4
                Text {
                    Layout.alignment: Qt.AlignHCenter
                    text: qsTr("CORTEX")
                    font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: root.accentCol
                }
                ListView {
                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                    spacing: 3
                    model: flight.tapLabels.length > 0 ? flight.tapLabels : ["L0", "L8", "L16", "L24", "L32", "L40"]
                    delegate: Rectangle {
                        readonly property int tapIdx: (flight.tapLabels.length > 0 ? (flight.tapLabels.length - 1 - index) : (5 - index))
                        readonly property bool sel: Math.round(flight.depthT) === tapIdx
                        width: ListView.view ? ListView.view.width : 0
                        height: 24
                        radius: Math.min(3, theme.radius > 0 ? theme.radius : 3)
                        color: sel ? root.accentCol : root.cellCol
                        border.width: 1; border.color: sel ? root.accentCol : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            text: flight.tapLabels.length > 0 ? flight.tapLabels[tapIdx] : modelData
                            font.family: "monospace"; font.pixelSize: 9; font.bold: sel
                            color: sel ? root.accentFgCol : theme.textMuted
                        }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onClicked: flight.depthT = tapIdx
                        }
                    }
                }
            }
        }

        // ── CENTER 3D SINGLE-MODEL AUTOBRANE CORTICAL STACK ──────────────────────────────────
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Top Toolbar
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: 42
                color: root.panelCol
                Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 6

                    Text {
                        text: qsTr("%1 AUTOBRANE").arg(root.displayName.toUpperCase())
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                    }

                    Repeater {
                        model: [
                            { id: "globe",  label: flight.wrapGlobe ? qsTr("3D GLOBE") : qsTr("FLAT BRANE"), on: flight.wrapGlobe },
                            { id: "ghosts", label: qsTr("L±1 GHOSTS"), on: flight.showAdjGhosts },
                            { id: "stack",  label: qsTr("FULL STACK"), on: flight.fullStack },
                            { id: "selfie", label: qsTr("SELFIE DECODE"), on: flight.selfIeEnabled },
                            { id: "wire",   label: qsTr("CANOPY"), on: flight.showWire }
                        ]
                        delegate: Rectangle {
                            height: 24; width: tbLbl.implicitWidth + 14
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: modelData.on ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.cellCol
                            border.width: 1; border.color: modelData.on ? root.accentCol : root.borderCol
                            Text { id: tbLbl; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; color: modelData.on ? theme.textPrimary : theme.textMuted }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (modelData.id === "globe") flight.toggleWrapGlobe()
                                    else if (modelData.id === "ghosts") flight.showAdjGhosts = !flight.showAdjGhosts
                                    else if (modelData.id === "stack") flight.fullStack = !flight.fullStack
                                    else if (modelData.id === "selfie") flight.selfIeEnabled = !flight.selfIeEnabled
                                    else if (modelData.id === "wire") flight.showWire = !flight.showWire
                                }
                            }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    Rectangle {
                        height: 24; width: forkTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: flight.hasGhostFork ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25) : root.cellCol
                        border.width: 1; border.color: root.secondaryCol
                        Text { id: forkTxt; anchors.centerIn: parent; text: qsTr("GHOST FORK"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.runBranchFromCurrentToken() }
                    }

                    Rectangle {
                        height: 24; width: pkTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                        Text { id: pkTxt; anchors.centerIn: parent; text: qsTr("OPEN PACK"); font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onClicked: filePicker.openFile(qsTr("Open Autobrane Pack (.bin)"), "autobrane_pack_" + root.modelId)
                        }
                    }
                }
            }

            AutobraneFlightItem {
                id: flight
                Layout.fillWidth: true
                Layout.fillHeight: true
                modelKey: root.modelId
                source: root.tapSource
                apiBaseUrl: engine.apiBaseUrl
                decodeEndpoint: engine.apiBaseUrl + "/v1/autobrane/decode_peak"
                packPath: engine.autobranePackPath(root.modelId)
                accentColor: root.accentCol
                secondaryColor: root.secondaryCol
                bgColor: root.groundCol
            }

            // Bottom Flight Playback & Status Bar
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: 36
                color: root.panelCol
                Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; height: 1; color: root.borderCol }
                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 10
                    Rectangle {
                        Layout.preferredWidth: 56; Layout.preferredHeight: 22
                        radius: 3; color: flight.playingFlight ? root.accentCol : root.cellCol
                        border.width: 1; border.color: root.borderCol
                        Text { anchors.centerIn: parent; text: flight.playingFlight ? qsTr("PAUSE") : qsTr("PLAY"); font.family: "monospace"; font.pixelSize: 9; color: flight.playingFlight ? root.accentFgCol : theme.textPrimary }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.togglePlayFlight() }
                    }
                    Slider {
                        Layout.fillWidth: true
                        from: 0; to: Math.max(1, flight.tokenCount - 1)
                        value: flight.playT
                        onMoved: flight.playT = value
                    }
                    Text { text: flight.stepLabel; font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol }
                    Text { text: flight.statusText; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; elide: Text.ElideRight; Layout.maximumWidth: 320 }
                }
            }
        }

        // ── RIGHT SIDEBAR: CONCEPT SEARCH + SCULPT PINS (LOCAL & XENOBRANE-PORTED!) ──────────
        Rectangle {
            Layout.preferredWidth: 320
            Layout.fillHeight: true
            color: root.panelCol
            Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

            ScrollView {
                anchors.fill: parent; clip: true; contentWidth: availableWidth
                ColumnLayout {
                    width: parent.width - 20; x: 10; y: 10; spacing: 10

                    Text { text: qsTr("CONCEPT SEARCH & LIVE EXTRACT"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 6
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 28
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput {
                                id: abSearchInput
                                anchors.fill: parent; anchors.margins: 5
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                onTextChanged: flight.searchQuery = text
                                onAccepted: flight.extractConceptQuery(text)
                            }
                            Text {
                                anchors.fill: parent; anchors.margins: 5
                                visible: abSearchInput.text.length === 0
                                text: qsTr("Search or extract concept…")
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                verticalAlignment: Text.AlignVCenter
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 68; Layout.preferredHeight: 28
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.accentCol
                            Text { anchors.centerIn: parent; text: qsTr("EXTRACT"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentFgCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.extractConceptQuery(abSearchInput.text) }
                        }
                    }

                    Repeater {
                        model: flight.searchResults.slice(0, 5)
                        delegate: Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 26
                            radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6; spacing: 4
                                Text { Layout.fillWidth: true; text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary; elide: Text.ElideRight }
                                Rectangle {
                                    Layout.preferredWidth: 26; Layout.preferredHeight: 18; radius: 3
                                    color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                    Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0) }
                                }
                            }
                        }
                    }

                    Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: qsTr("SCULPT PINS (%n pins)", "", flight.sculptPins.length)
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                        }
                        Item { Layout.fillWidth: true }
                        Text {
                            text: qsTr("SYNC")
                            font.family: "monospace"; font.pixelSize: 9; color: root.accentCol
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.refreshSculptLocksFromServer() }
                        }
                        Text {
                            visible: flight.sculptPins.length > 0
                            text: qsTr("CLEAR")
                            font.family: "monospace"; font.pixelSize: 9; color: "#F87171"
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.clearSculptPins() }
                        }
                    }

                    Text {
                        visible: flight.sculptPins.length === 0
                        text: qsTr("No local or Xenobrane-ported pins armed yet.\nDrop pins here or port them from the Xenobrane tab.")
                        font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                    }

                    // Sculpt Pins list — clearly badges LOCAL vs XENOBRANE:<bundle> origin!
                    Repeater {
                        model: flight.sculptPins
                        delegate: Rectangle {
                            readonly property bool fromXeno: (modelData.origin || "local").indexOf("xenobrane:") === 0
                            Layout.fillWidth: true; Layout.preferredHeight: 74
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol
                            border.width: 1
                            border.color: fromXeno ? "#F59E0B" : (modelData.locked ? root.accentCol : root.borderCol)

                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 7; spacing: 3
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 5
                                    Text {
                                        Layout.fillWidth: true
                                        text: modelData.label || modelData.id
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textPrimary
                                        elide: Text.ElideRight
                                    }
                                    Rectangle {
                                        height: 15; width: origTxt.implicitWidth + 8; radius: 3
                                        color: fromXeno ? Qt.rgba(0.96, 0.62, 0.04, 0.25) : Qt.rgba(1, 1, 1, 0.08)
                                        border.width: 1; border.color: fromXeno ? "#F59E0B" : root.borderCol
                                        Text {
                                            id: origTxt; anchors.centerIn: parent
                                            text: fromXeno ? modelData.origin : "local"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: fromXeno
                                            color: fromXeno ? "#FDE68A" : theme.textMuted
                                        }
                                    }
                                    Text {
                                        text: "×"; font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.removeSculptPin(modelData.id) }
                                    }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text {
                                        text: (modelData.strength >= 0 ? "+" : "") + Number(modelData.strength).toFixed(2) +
                                              (modelData.directionalAblate ? " ABL" : " EXC")
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: modelData.directionalAblate ? "#FDA4AF" : root.secondaryCol
                                    }
                                    Slider {
                                        Layout.fillWidth: true; from: -1.8; to: 2.0; value: modelData.strength
                                        onMoved: flight.setSculptPinStrength(modelData.id, value, true)
                                    }
                                    Rectangle {
                                        Layout.preferredWidth: 44; Layout.preferredHeight: 20; radius: 3
                                        color: modelData.locked ? root.accentCol : root.panelCol
                                        border.width: 1; border.color: root.accentCol
                                        Text {
                                            anchors.centerIn: parent
                                            text: modelData.locked ? qsTr("LOCK") : qsTr("ARM")
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: modelData.locked ? root.accentFgCol : theme.textPrimary
                                        }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: flight.toggleSculptPinLock(modelData.id) }
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        visible: flight.sculptStatus.length > 0
                        text: flight.sculptStatus
                        font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol
                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                    }
                }
            }
        }
    }
}

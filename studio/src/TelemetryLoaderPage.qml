import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property bool isActiveTab: false
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    readonly property alias tapScopeItem: tapScope
    readonly property var info: engine.modelInfo(modelId)
    readonly property var tel: info.telemetry || ({})
    readonly property bool isLoaded: engine.isModelLoaded(modelId)

    property bool sidecarKvEnabled: false
    property bool sidecarL1bEnabled: false

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── TOP ROW: DYNAMIC HARDWARE GAUGES + MODEL LIFECYCLE ────────────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12
                rowSpacing: 12

                // Dynamic Hardware Inventory Card (ZERO hardcoded GPU/CPU names!)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: hwCol.implicitHeight + 22
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: hwCol
                        anchors.fill: parent; anchors.margins: 11
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: qsTr("HARDWARE & MEMORY TELEMETRY")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: root.accentCol
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: engine.cpuThreads > 0
                                text: qsTr("%1 CPU threads").arg(engine.cpuThreads)
                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            }
                        }

                        // Primary GPU bar
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 3
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: engine.primaryGpuName.length > 0
                                          ? qsTr("Primary GPU · %1").arg(engine.primaryGpuName)
                                          : qsTr("Primary GPU · Awaiting /v1/hardware")
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    Layout.fillWidth: true; elide: Text.ElideRight
                                }
                                Text {
                                    text: {
                                        var _l = translator.language
                                        if (engine.primaryVramTotalMb <= 0) return "—"
                                        return (engine.primaryVramUsedMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1) +
                                               " / " + (engine.primaryVramTotalMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1) + " GB"
                                    }
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol
                                }
                            }
                            ProgressBar {
                                Layout.fillWidth: true
                                value: engine.primaryVramTotalMb > 0 ? Math.min(1.0, engine.primaryVramUsedMb / engine.primaryVramTotalMb) : 0
                            }
                        }

                        // Optional Sidecar GPU gauge + toggles (VISIBLE ONLY WHEN hasSidecarGpu IS TRUE!)
                        ColumnLayout {
                            visible: engine.hasSidecarGpu
                            Layout.fillWidth: true; spacing: 4
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("Sidecar GPU · %1").arg(engine.sidecarGpuName)
                                    font.family: "monospace"; font.pixelSize: 10; color: root.secondaryCol
                                    Layout.fillWidth: true; elide: Text.ElideRight
                                }
                                Text {
                                    text: engine.sidecarVramTotalMb > 0
                                          ? ((engine.sidecarVramUsedMb / 1024.0).toFixed(1) + " / " + (engine.sidecarVramTotalMb / 1024.0).toFixed(1) + " GB")
                                          : "—"
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                }
                            }
                            ProgressBar {
                                Layout.fillWidth: true
                                value: engine.sidecarVramTotalMb > 0 ? Math.min(1.0, engine.sidecarVramUsedMb / engine.sidecarVramTotalMb) : 0
                            }
                            RowLayout {
                                Layout.fillWidth: true; spacing: 12
                                Switch {
                                    text: qsTr("Sidecar Split-KV")
                                    checked: root.sidecarKvEnabled
                                    onToggled: root.sidecarKvEnabled = checked
                                    font.family: "monospace"; font.pixelSize: 9
                                }
                                Switch {
                                    text: qsTr("Sidecar L1B Cache")
                                    checked: root.sidecarL1bEnabled
                                    onToggled: root.sidecarL1bEnabled = checked
                                    font.family: "monospace"; font.pixelSize: 9
                                }
                            }
                        }

                        // Host RAM bar
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 3
                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Host System RAM"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: engine.hostRamTotalMb > 0
                                          ? ((engine.hostRamUsedMb / 1024.0).toFixed(1) + " / " + (engine.hostRamTotalMb / 1024.0).toFixed(1) + " GB")
                                          : "—"
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                }
                            }
                            ProgressBar {
                                Layout.fillWidth: true
                                value: engine.hostRamTotalMb > 0 ? Math.min(1.0, engine.hostRamUsedMb / engine.hostRamTotalMb) : 0
                            }
                        }

                        // Cache & Decode KPI chips
                        Flow {
                            Layout.fillWidth: true; spacing: 8
                            Repeater {
                                model: [
                                    { k: qsTr("PREFILL"), v: (root.tel.last_prefill_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("DECODE"),  v: (root.tel.last_decode_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("L1 HIT"),  v: ((root.tel.l1_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("L1+L2"),   v: ((root.tel.l1_plus_l2_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("KV USED"), v: (root.tel.kv_used_tokens || 0) + "/" + (root.tel.kv_max_tokens || 0) }
                                ]
                                delegate: Rectangle {
                                    height: 24; width: kpiTxt.implicitWidth + 14
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text {
                                        id: kpiTxt; anchors.centerIn: parent
                                        text: modelData.k + " " + modelData.v
                                        font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                    }
                                }
                            }
                        }
                    }
                }

                // Model Lifecycle + First-Time Setup & Native NVFP4 Pack Card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(hwCol.implicitHeight + 22, lifeCol.implicitHeight + 22)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: lifeCol
                        anchors.fill: parent; anchors.margins: 11
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: qsTr("MODEL LOADER & NATIVE SETUP")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: root.accentCol
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: (root.info.num_layers || "—") + "L · H=" + (root.info.hidden_dim || "—")
                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                            }
                        }

                        Text {
                            text: (root.info.model_id || root.displayName) + "  ·  " +
                                  (root.info.files_present ? qsTr("Weights detected") : qsTr("Weights not local yet"))
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                            elide: Text.ElideRight; Layout.fillWidth: true
                        }

                        // Load / Swap / Unload (0 B) Buttons
                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 32
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.accentCol
                                Text { anchors.centerIn: parent; text: qsTr("LOAD / SWAP INTO VRAM"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentFgCol }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.swapModel(root.modelId) }
                            }
                            Rectangle {
                                Layout.preferredWidth: 118; Layout.preferredHeight: 32
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: "#EF4444"
                                Text { anchors.centerIn: parent; text: qsTr("UNLOAD (0 B)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#FCA5A5" }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.unloadAll() }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                        // Built-in First-Time Setup & Native NVFP4 Pack Panel
                        Text {
                            text: qsTr("FIRST-TIME SETUP & NATIVE NVFP4 PACK")
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: hfRepoInput
                                    anchors.fill: parent; anchors.margins: 5
                                    text: root.info.hf_repo_id || ""
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 5
                                    visible: hfRepoInput.text.length === 0
                                    text: qsTr("HuggingFace Repo ID (optional)")
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            CheckBox { id: dlHfChk; checked: true; text: qsTr("HF Pull"); font.family: "monospace"; font.pixelSize: 9 }
                            CheckBox { id: nvfp4Chk; checked: true; text: qsTr("NVFP4 Pack"); font.family: "monospace"; font.pixelSize: 9 }
                            Rectangle {
                                Layout.preferredWidth: 88; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22)
                                border.width: 1; border.color: root.secondaryCol
                                Text { anchors.centerIn: parent; text: qsTr("PREPARE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.startSetupPrepare(root.modelId, hfRepoInput.text, "", dlHfChk.checked, nvfp4Chk.checked, true, "")
                                }
                            }
                        }

                        // Active Setup Jobs Progress
                        Repeater {
                            model: engine.setupJobs
                            delegate: Rectangle {
                                visible: modelData.model_key === root.modelId || engine.setupJobs.length <= 2
                                Layout.fillWidth: true; Layout.preferredHeight: 44
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: (modelData.model_key || "") + " · " + (modelData.stage || modelData.state || "")
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text {
                                            text: Math.round((modelData.progress || 0) * 100) + "%"
                                            font.family: "monospace"; font.pixelSize: 9; color: root.accentCol
                                        }
                                        Text {
                                            visible: modelData.state !== "done" && modelData.state !== "error"
                                            text: qsTr("CANCEL")
                                            font.family: "monospace"; font.pixelSize: 9; color: "#F87171"
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.cancelSetupJob(modelData.job_id) }
                                        }
                                    }
                                    ProgressBar { Layout.fillWidth: true; value: modelData.progress || 0 }
                                }
                            }
                        }
                    }
                }
            }

            // ── LIVE RESIDUAL TAP OSCILLOSCOPE (AF_UNIX /tmp/autobrane-taps.sock) ────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 204
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol
                border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 8; spacing: 6
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: qsTr("LIVE RESIDUAL TAP OSCILLOSCOPE (%1)").arg(engine.tapSocketPath)
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                        }
                        Item { Layout.fillWidth: true }
                        Text {
                            text: qsTr("Phase: %1 · %2 tok/s · Pos %3 · Pkts %4")
                                  .arg(tapScope.phase)
                                  .arg(tapScope.tokPerSec.toFixed(1))
                                  .arg(tapScope.position)
                                  .arg(tapScope.packetsTotal)
                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                        }
                        Rectangle {
                            Layout.preferredWidth: 52; Layout.preferredHeight: 20
                            radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            Text { anchors.centerIn: parent; text: qsTr("CLEAR"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: tapScope.clearHistory() }
                        }
                    }
                    TapScopeItem {
                        id: tapScope
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        socketPath: root.isActiveTab ? engine.tapSocketPath : ""
                        accentColor: root.accentCol
                    }
                }
            }

            // ── INTERACTIVE STREAMING TEST-INFERENCE PANE (/v1/chat/completions) ─────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 330
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol
                border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 10
                        Text {
                            text: qsTr("TEST-INFERENCE STREAM (%1)").arg(root.displayName)
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                        }
                        CheckBox { id: thinkChk; checked: true; text: qsTr("Thinking"); font.family: "monospace"; font.pixelSize: 9 }
                        Text { text: qsTr("Temp %1").arg(tempSlider.value.toFixed(2)); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Slider { id: tempSlider; Layout.preferredWidth: 96; from: 0.0; to: 1.5; value: 0.7 }
                        Item { Layout.fillWidth: true }
                        Text { text: engine.chatStats; font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 34
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: promptInput.activeFocus ? root.accentCol : root.borderCol
                            TextInput {
                                id: promptInput
                                anchors.fill: parent; anchors.margins: 7
                                text: "Briefly explain how orthogonal Procrustes aligns concept manifolds across models."
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                onAccepted: if (!engine.chatBusy) engine.sendChat(root.modelId, "", promptInput.text, 512, tempSlider.value, thinkChk.checked)
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 88; Layout.preferredHeight: 34
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: engine.chatBusy ? "#991B1B" : root.accentCol
                            Text {
                                anchors.centerIn: parent
                                text: engine.chatBusy ? qsTr("STOP") : qsTr("SEND")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: engine.chatBusy ? "#FEE2E2" : root.accentFgCol
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (engine.chatBusy) engine.abortChat()
                                    else engine.sendChat(root.modelId, "", promptInput.text, 512, tempSlider.value, thinkChk.checked)
                                }
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 64; Layout.preferredHeight: 34
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            Text { anchors.centerIn: parent; text: qsTr("CLEAR"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.clearChat() }
                        }
                    }

                    // Dual streaming output: Reasoning (left/top) + Content (right)
                    RowLayout {
                        Layout.fillWidth: true; Layout.fillHeight: true; spacing: 8

                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 8; spacing: 4
                                Text { text: qsTr("REASONING TRACE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol }
                                ScrollView {
                                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                    TextArea {
                                        readOnly: true
                                        wrapMode: TextArea.Wrap
                                        text: engine.chatReasoning.length > 0 ? engine.chatReasoning : qsTr("(Reasoning tokens stream here when enabled)")
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: engine.chatReasoning.length > 0 ? "#CBD5E1" : theme.textMuted
                                        background: null
                                    }
                                }
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 8; spacing: 4
                                Text { text: qsTr("ASSISTANT RESPONSE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentCol }
                                ScrollView {
                                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                    TextArea {
                                        readOnly: true
                                        wrapMode: TextArea.Wrap
                                        text: engine.chatContent.length > 0 ? engine.chatContent : qsTr("(Send a prompt to stream live completions + residual taps)")
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: engine.chatContent.length > 0 ? theme.textPrimary : theme.textMuted
                                        background: null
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

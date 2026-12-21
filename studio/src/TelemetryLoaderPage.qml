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

    readonly property alias perplexityHistogram: pplHist
    readonly property var info: engine.modelInfo(modelId)
    readonly property var tel: info.telemetry || ({})
    readonly property bool isLoaded: engine.isModelLoaded(modelId)

    // True when the server's latest live run belongs to this model tab (or when no model filter applies)
    readonly property bool liveMatchesModel: {
        var mk = engine.liveModelKey
        var mid = engine.liveModelId
        if (!mk && !mid) return false
        return mk === root.modelId || mid === (root.info.model_id || "") || mid === root.modelId
    }
    readonly property bool liveIsStreaming: engine.liveRunId > 0 && !engine.liveFinished

    property bool sidecarKvEnabled: false
    property bool sidecarL1bEnabled: false
    property int lastSyncedLiveRunId: -1

    // Wire real-time per-token perplexity from BOTH Studio Test-Inference SSE and external /v1/live/snapshot runs
    Connections {
        target: engine
        function onChatStarted(mid) {
            if (mid === root.modelId) {
                pplHist.clear()
                root.lastSyncedLiveRunId = -1
            }
        }
        function onChatTokenEmitted(mid, tokText, ppl, logprob, isThinking) {
            if (mid === root.modelId) {
                pplHist.pushToken(tokText, ppl, logprob, isThinking)
            }
        }
        function onLiveSnapshotChanged() {
            if (engine.liveTokenPpls && engine.liveTokenPpls.length > 0 &&
                (root.liveMatchesModel || (!engine.chatBusy && root.isLoaded))) {
                // Avoid fighting active local SSE stream; sync authoritative server snapshot for external or completed runs
                if (!engine.chatBusy || engine.chatModelId !== root.modelId) {
                    pplHist.setTokensFromList(engine.liveTokenPpls, engine.liveGeneratedTokens)
                    root.lastSyncedLiveRunId = engine.liveRunId
                }
            }
        }
    }

    Component.onCompleted: {
        if (engine.liveTokenPpls && engine.liveTokenPpls.length > 0 &&
            (root.liveMatchesModel || root.isLoaded)) {
            pplHist.setTokensFromList(engine.liveTokenPpls, engine.liveGeneratedTokens)
        }
    }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 10

            // ── TOP ROW: DYNAMIC HARDWARE GAUGES + MODEL LIFECYCLE ────────────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12
                rowSpacing: 10

                // Dynamic Hardware Inventory Card (ZERO hardcoded GPU/CPU names!)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: hwCol.implicitHeight + 20
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: hwCol
                        anchors.fill: parent; anchors.margins: 10
                        spacing: 7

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
                            Layout.fillWidth: true; spacing: 3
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
                            Layout.fillWidth: true; spacing: 6
                            Repeater {
                                model: [
                                    { k: qsTr("PREFILL"), v: (root.tel.last_prefill_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("DECODE"),  v: (root.tel.last_decode_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("L1 HIT"),  v: ((root.tel.l1_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("L1+L2"),   v: ((root.tel.l1_plus_l2_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("KV USED"), v: (root.tel.kv_used_tokens || 0) + "/" + (root.tel.kv_max_tokens || 0) }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: kpiTxt.implicitWidth + 12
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
                    Layout.preferredHeight: Math.max(hwCol.implicitHeight + 20, lifeCol.implicitHeight + 20)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: lifeCol
                        anchors.fill: parent; anchors.margins: 10
                        spacing: 7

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
                                Layout.fillWidth: true; Layout.preferredHeight: 30
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.accentCol
                                Text { anchors.centerIn: parent; text: qsTr("LOAD / SWAP INTO VRAM"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentFgCol }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.swapModel(root.modelId) }
                            }
                            Rectangle {
                                Layout.preferredWidth: 112; Layout.preferredHeight: 30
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
                                Layout.preferredWidth: 82; Layout.preferredHeight: 28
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
                                Layout.fillWidth: true; Layout.preferredHeight: 42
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

            // ── WIDE PER-TOKEN PERPLEXITY HISTOGRAM (ENTIRE LAST OUTPUT, LATEST ≤ 1000 TOKENS) ─
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 196
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol
                border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 9; spacing: 6

                    RowLayout {
                        Layout.fillWidth: true; spacing: 10
                        Text {
                            text: qsTr("OUTPUT PERPLEXITY HISTOGRAM · PER TOKEN (LATEST %1)").arg(pplHist.maxTokens)
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                        }
                        Text {
                            visible: pplHist.hoverInfo.length > 0
                            text: pplHist.hoverInfo
                            font.family: "monospace"; font.pixelSize: 9; color: "#FDE68A"
                            elide: Text.ElideRight
                        }
                        Item { Layout.fillWidth: true }
                        Row {
                            spacing: 6
                            Repeater {
                                model: [
                                    { k: qsTr("TOK"),  v: pplHist.tokenCount + "/" + pplHist.maxTokens, col: theme.textPrimary },
                                    { k: qsTr("MEAN"), v: pplHist.tokenCount > 0 ? pplHist.meanPpl.toFixed(2) : "—", col: root.secondaryCol },
                                    { k: qsTr("MAX"),  v: pplHist.tokenCount > 0 ? pplHist.maxPpl.toFixed(1) : "—", col: pplHist.maxPpl > 6.0 ? "#FB7185" : theme.textPrimary },
                                    { k: qsTr("LAST"), v: pplHist.tokenCount > 0 ? pplHist.lastPpl.toFixed(2) : "—", col: theme.textMuted }
                                ]
                                delegate: Rectangle {
                                    height: 20; width: pChip.implicitWidth + 10
                                    radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text {
                                        id: pChip; anchors.centerIn: parent
                                        text: modelData.k + " " + modelData.v
                                        font.family: "monospace"; font.pixelSize: 9; color: modelData.col
                                    }
                                }
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 50; Layout.preferredHeight: 20
                            radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            Text { anchors.centerIn: parent; text: qsTr("CLEAR"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: pplHist.clear() }
                        }
                    }

                    PerplexityHistogramItem {
                        id: pplHist
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        maxTokens: 1000
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.cellCol
                        borderColor: root.borderCol
                    }
                }
            }

            // ── BOTTOM SPLIT ROW: COMPACT TEST-INFERENCE (LEFT) + LIVE READOUT (RIGHT) ────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12
                rowSpacing: 10

                // LEFT: Contracted Test-Inference Card with Merged Reasoning + Response Trace
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 350
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 7

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Text {
                                text: qsTr("TEST INFERENCE (%1)").arg(root.displayName)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                            }
                            CheckBox { id: thinkChk; checked: true; text: qsTr("Think"); font.family: "monospace"; font.pixelSize: 9 }
                            Text { text: qsTr("T %1").arg(tempSlider.value.toFixed(2)); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                            Slider { id: tempSlider; Layout.preferredWidth: 74; from: 0.0; to: 1.5; value: 0.7 }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: engine.chatStats
                                font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol
                                elide: Text.ElideRight; Layout.maximumWidth: 160
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 32
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: promptInput.activeFocus ? root.accentCol : root.borderCol
                                TextInput {
                                    id: promptInput
                                    anchors.fill: parent; anchors.margins: 6
                                    text: "Briefly explain how orthogonal Procrustes aligns concept manifolds across models."
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    onAccepted: if (!engine.chatBusy) engine.sendChat(root.modelId, "", promptInput.text, 512, tempSlider.value, thinkChk.checked)
                                }
                            }
                            Rectangle {
                                Layout.preferredWidth: 72; Layout.preferredHeight: 32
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
                                Layout.preferredWidth: 54; Layout.preferredHeight: 32
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text { anchors.centerIn: parent; text: qsTr("CLR"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.clearChat() }
                            }
                        }

                        // Merged single reasoning + response output block
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol

                            ScrollView {
                                anchors.fill: parent; anchors.margins: 8
                                clip: true
                                contentWidth: availableWidth

                                ColumnLayout {
                                    width: parent.width
                                    spacing: 8

                                    // Reasoning section (rendered seamlessly above response when present)
                                    Rectangle {
                                        visible: engine.chatReasoning.length > 0
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: thinkText.implicitHeight + 14
                                        radius: 4
                                        color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                        border.width: 1
                                        border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 7; spacing: 3
                                            Text {
                                                text: qsTr("THINKING")
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: root.secondaryCol
                                            }
                                            TextEdit {
                                                id: thinkText
                                                Layout.fillWidth: true
                                                readOnly: true; selectByMouse: true
                                                wrapMode: TextEdit.Wrap
                                                text: engine.chatReasoning
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: "#94A3B8"
                                            }
                                        }
                                    }

                                    // Response section (merged in same scrollable flow)
                                    TextEdit {
                                        Layout.fillWidth: true
                                        readOnly: true; selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        text: engine.chatContent.length > 0
                                              ? engine.chatContent
                                              : (engine.chatReasoning.length > 0
                                                 ? qsTr("(Generating final response…)")
                                                 : qsTr("(Send a prompt to stream reasoning + response here and plot per-token perplexity above)"))
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: engine.chatContent.length > 0 ? theme.textPrimary : theme.textMuted
                                    }
                                }
                            }
                        }
                    }
                }

                // RIGHT: Live Server Readout (/v1/live/snapshot — monitors Studio, Hermes, CLI & legacy ports)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 350
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol
                    border.width: 1
                    border.color: root.liveIsStreaming ? root.accentCol : root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 7

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Rectangle {
                                width: 8; height: 8; radius: 4
                                color: root.liveIsStreaming ? "#22C55E" : (engine.liveRunId > 0 ? root.secondaryCol : "#475569")
                            }
                            Text {
                                text: qsTr("LIVE READOUT")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                            }
                            Rectangle {
                                visible: engine.liveRunId > 0
                                height: 18; width: liveBadgeTxt.implicitWidth + 10
                                radius: 3
                                color: root.liveIsStreaming ? Qt.rgba(0.13, 0.77, 0.37, 0.18) : root.cellCol
                                border.width: 1
                                border.color: root.liveIsStreaming ? "#22C55E" : root.borderCol
                                Text {
                                    id: liveBadgeTxt; anchors.centerIn: parent
                                    text: root.liveIsStreaming ? qsTr("STREAMING") : qsTr("LAST RUN #%1").arg(engine.liveRunId)
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.liveIsStreaming ? "#86EFAC" : theme.textMuted
                                }
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: engine.liveRunId > 0
                                text: qsTr("%1 · %2 tok · %3 t/s · PPL %4")
                                      .arg(engine.liveModelKey.length > 0 ? engine.liveModelKey : (engine.liveModelId || "—"))
                                      .arg(engine.liveGeneratedTokens)
                                      .arg(engine.liveDecodeTps.toFixed(1))
                                      .arg(engine.liveMeanPpl > 0 ? engine.liveMeanPpl.toFixed(2) : "—")
                                font.family: "monospace"; font.pixelSize: 9; color: root.secondaryCol
                                elide: Text.ElideLeft
                            }
                        }

                        // Compact Prompt & Endpoint Banner
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 32
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                Text {
                                    text: engine.liveEndpoint.length > 0 ? engine.liveEndpoint : "/v1/live/snapshot"
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol
                                }
                                Rectangle { width: 1; height: 14; color: root.borderCol }
                                Text {
                                    Layout.fillWidth: true
                                    text: engine.livePromptPreview.length > 0
                                          ? engine.livePromptPreview
                                          : qsTr("Listening for live completions across Studio, Hermes, and local API clients…")
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: engine.livePromptPreview.length > 0 ? theme.textPrimary : theme.textMuted
                                    elide: Text.ElideRight
                                }
                            }
                        }

                        // Merged Live Server Reasoning + Output Stream
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol

                            ScrollView {
                                anchors.fill: parent; anchors.margins: 8
                                clip: true
                                contentWidth: availableWidth

                                ColumnLayout {
                                    width: parent.width
                                    spacing: 8

                                    Rectangle {
                                        visible: engine.liveReasoning.length > 0
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: liveThinkTxt.implicitHeight + 14
                                        radius: 4
                                        color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                        border.width: 1
                                        border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 7; spacing: 3
                                            Text {
                                                text: qsTr("LIVE THINKING")
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: root.secondaryCol
                                            }
                                            TextEdit {
                                                id: liveThinkTxt
                                                Layout.fillWidth: true
                                                readOnly: true; selectByMouse: true
                                                wrapMode: TextEdit.Wrap
                                                text: engine.liveReasoning
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: "#94A3B8"
                                            }
                                        }
                                    }

                                    TextEdit {
                                        Layout.fillWidth: true
                                        readOnly: true; selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        text: engine.liveContent.length > 0
                                              ? engine.liveContent
                                              : (engine.liveReasoning.length > 0
                                                 ? qsTr("(Streaming live reasoning…)")
                                                 : qsTr("(No active server generation yet — completions from any client appear here in real time)"))
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: engine.liveContent.length > 0 ? theme.textPrimary : theme.textMuted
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

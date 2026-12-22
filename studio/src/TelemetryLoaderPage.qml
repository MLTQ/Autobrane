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
    readonly property var info: (engine.backends && engine.backends[root.modelId])
                                ? engine.backends[root.modelId] : ({})
    readonly property var tel: (info && info.telemetry) ? info.telemetry : ({})
    readonly property bool isLoaded: engine.activeModel === root.modelId || Boolean(tel && tel.loaded)

    readonly property bool isTieredMoE: root.modelId === "nemochonk" || root.modelId === "deepseek" || root.modelId === "cascade"
    readonly property bool isLoopModel: root.modelId === "inkling" || root.modelId === "braid"
    readonly property bool supportsSpec: root.modelId === "qwen4" || root.modelId === "deepseek"
    readonly property bool supportsVision: root.modelId === "qwen4" || root.modelId === "muse"
    readonly property bool configDirty: Boolean(info && info.config_dirty)

    // True when the server's latest live run belongs to this model tab (or when no model filter applies)
    readonly property bool liveMatchesModel: {
        var mk = engine.liveModelKey
        var mid = engine.liveModelId
        if (!mk && !mid) return false
        return mk === root.modelId || mid === (root.info.model_id || "") || mid === root.modelId
    }
    readonly property bool liveIsStreaming: engine.liveRunId > 0 && !engine.liveFinished

    property bool settingsOpen: false
    property bool loraOpen: false
    property string loraSelectedMode: String((info && info.lora_mode) || "runtime")
    property string loraSelectedDtype: String((info && info.lora_dtype) || "auto")
    property double loraScaleDraft: Number((info && info.lora && info.lora.loaded) ? info.lora.scale : ((info && info.lora_scale !== undefined) ? info.lora_scale : 1.0))
    property bool setupOpen: !info.files_present
    readonly property var loraState: {
        var _dep = engine.loraByModel
        return engine.loraStateFor(root.modelId)
    }
    readonly property var loraActiveInfo: (loraState && loraState.active) ? loraState.active : ((info && info.lora) ? info.lora : ({}))
    readonly property var loraAvailableList: (loraState && loraState.available) ? loraState.available : []
    readonly property bool loraSupported: Boolean((loraState && loraState.supported) || (info && info.lora_supported))
    readonly property bool loraLoaded: Boolean(loraActiveInfo && loraActiveInfo.loaded)
    readonly property bool loraLiveScale: Boolean(loraActiveInfo && loraActiveInfo.live_scale_supported)
    property bool pullHfEnabled: true
    property bool packNvfp4Enabled: true
    property bool chatThinkEnabled: true
    property int lastSyncedLiveRunId: -1
    property int probeTab: 0          // 0 = CHAT, 1 = DECISION (0-TOK)
    property string decisionKind: "yes_no"   // "yes_no" | "choice" | "score"
    property bool decisionPmi: false

    function ctxPresets() {
        if (root.modelId === "braid") {
            return [
                { lbl: "2K",  val: 2048 },
                { lbl: "4K",  val: 4096 },
                { lbl: "8K",  val: 8192 },
                { lbl: "16K", val: 16384 }
            ]
        }
        if (root.modelId === "inkling") {
            return [
                { lbl: "4K",  val: 4096 },
                { lbl: "8K",  val: 8192 },
                { lbl: "16K", val: 16384 },
                { lbl: "32K", val: 32768 },
                { lbl: "64K", val: 65536 }
            ]
        }
        return [
            { lbl: "8K",   val: 8192 },
            { lbl: "16K",  val: 16384 },
            { lbl: "32K",  val: 32768 },
            { lbl: "64K",  val: 65536 },
            { lbl: "128K", val: 131072 },
            { lbl: "256K", val: 262144 }
        ]
    }

    function kvPresets() {
        if (root.modelId === "nemochonk") return ["auto", "bf16", "fp8", "k8v4"]
        if (root.modelId === "deepseek")  return ["auto", "bf16", "fp8", "q4"]
        if (root.modelId === "inkling")   return ["auto", "bf16", "loopdelta"]
        if (root.modelId === "braid")     return ["auto", "bf16", "tq4"]
        return ["auto", "bf16", "fp8", "q4"]
    }

    function loopPresets() {
        if (root.modelId === "inkling") return [3, 4, 5]
        if (root.modelId === "braid")   return [1, 2, 3, 4, 6, 8]
        return []
    }

    component TechBar: Rectangle {
        property double fraction: 0.0
        property color fillCol: root.accentCol
        Layout.fillWidth: true
        Layout.preferredHeight: 6
        radius: 3
        color: root.cellCol
        border.width: 1; border.color: root.borderCol
        Rectangle {
            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
            radius: 3
            width: Math.max(0, Math.min(parent.width, parent.width * Math.max(0.0, Math.min(1.0, parent.fraction))))
            color: parent.fillCol
            Behavior on width { NumberAnimation { duration: 180 } }
        }
    }

    component OptionChip: StudioButton {
        property string label: ""
        property color activeColor: root.accentCol
        text: label
        accent: activeColor
        compact: true
    }

    function runCurrentDecisionProbe() {
        var q = { id: "q0", type: root.decisionKind, prompt: decQuestionInput.text }
        if (root.decisionKind === "choice") {
            var parts = decOptionsInput.text.split(",")
            var choices = []
            for (var i = 0; i < parts.length; ++i) {
                var s = parts[i].trim()
                if (s.length > 0) choices.push(s)
            }
            if (choices.length < 2) choices = ["Approve", "Revise", "Reject"]
            q.choices = choices
        } else if (root.decisionKind === "score") {
            q.levels = [
                { label: "Very Low", value: 0.0 },
                { label: "Low",      value: 0.25 },
                { label: "Moderate", value: 0.50 },
                { label: "High",     value: 0.75 },
                { label: "Very High", value: 1.0 }
            ]
        }
        engine.runDecisionProbe(root.modelId, decContextInput.text, [q],
                                root.decisionPmi ? "pmi" : "none", 1.0, false)
    }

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

    Connections {
        target: filePicker
        function onOpenSelected(path, tag) {
            if (tag === ("lora_" + root.modelId) && path && path.length > 0) {
                loraPathInput.text = path
                root.loraOpen = true
            }
        }
    }

    Connections {
        target: engine
        function onLoraChanged() {
            var st = engine.loraStateFor(root.modelId)
            if (st && st.active && st.active.loaded) {
                root.loraScaleDraft = Number(st.active.scale)
                if (st.active.mode) root.loraSelectedMode = String(st.active.mode)
                if (st.active.dtype) root.loraSelectedDtype = String(st.active.dtype)
            } else if (st && st.configured) {
                if (st.configured.scale !== undefined) root.loraScaleDraft = Number(st.configured.scale)
                if (st.configured.mode) root.loraSelectedMode = String(st.configured.mode)
                if (st.configured.dtype) root.loraSelectedDtype = String(st.configured.dtype)
            }
        }
        function onSetupJobsChanged() {
            if (root.isActiveTab) engine.fetchLora(root.modelId)
        }
    }

    Component.onCompleted: {
        if (engine.liveTokenPpls && engine.liveTokenPpls.length > 0 &&
            (root.liveMatchesModel || root.isLoaded)) {
            pplHist.setTokensFromList(engine.liveTokenPpls, engine.liveGeneratedTokens)
        }
        engine.fetchLora(root.modelId)
    }

    ScrollView {
        anchors.fill: parent
        clip: true
        id: dashboard
        contentWidth: availableWidth
        contentHeight: sections.implicitHeight + 32

        ColumnLayout {
            id: sections
            width: dashboard.availableWidth - 32
            x: 16; y: 16
            spacing: 12

            // ── TOP ROW: DYNAMIC HARDWARE GAUGES + MODEL LIFECYCLE ────────────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 980 ? 2 : 1
                columnSpacing: 12
                rowSpacing: 10

                // Dynamic Hardware Inventory Card (ZERO hardcoded GPU/CPU names!)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(hwCol.implicitHeight, lifeCol.implicitHeight) + 32
                    radius: Math.min(6, theme.radius)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: hwCol
                        anchors.fill: parent; anchors.margins: 16
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: qsTr("Memory & throughput")
                                font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: engine.cpuThreads > 0
                                text: qsTr("%1 CPU threads").arg(engine.cpuThreads)
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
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
                                    font.pixelSize: 13; color: theme.textPrimary
                                    Layout.fillWidth: true; elide: Text.ElideRight
                                }
                                Text {
                                    text: {
                                        var _l = translator.language
                                        if (engine.primaryVramTotalMb <= 0) return "—"
                                        return (engine.primaryVramUsedMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1) +
                                               " / " + (engine.primaryVramTotalMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1) + " GB"
                                    }
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: root.secondaryCol
                                }
                            }
                            TechBar {
                                fraction: engine.primaryVramTotalMb > 0 ? (engine.primaryVramUsedMb / engine.primaryVramTotalMb) : 0
                                fillCol: root.accentCol
                            }
                        }

                        // Optional Sidecar GPU gauge (VISIBLE ONLY WHEN hasSidecarGpu IS TRUE!)
                        ColumnLayout {
                            visible: engine.hasSidecarGpu
                            Layout.fillWidth: true; spacing: 3
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: qsTr("Sidecar GPU · %1").arg(engine.sidecarGpuName)
                                    font.family: "monospace"; font.pixelSize: 12; color: root.secondaryCol
                                    Layout.fillWidth: true; elide: Text.ElideRight
                                }
                                Text {
                                    text: engine.sidecarVramTotalMb > 0
                                          ? ((engine.sidecarVramUsedMb / 1024.0).toFixed(1) + " / " + (engine.sidecarVramTotalMb / 1024.0).toFixed(1) + " GB")
                                          : "—"
                                    font.pixelSize: 13; color: theme.textPrimary
                                }
                            }
                            TechBar {
                                fraction: engine.sidecarVramTotalMb > 0 ? (engine.sidecarVramUsedMb / engine.sidecarVramTotalMb) : 0
                                fillCol: root.secondaryCol
                            }
                        }

                        // Host RAM bar
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 3
                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: qsTr("Host System RAM"); font.pixelSize: 13; color: theme.textPrimary }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: engine.hostRamTotalMb > 0
                                          ? ((engine.hostRamUsedMb / 1024.0).toFixed(1) + " / " + (engine.hostRamTotalMb / 1024.0).toFixed(1) + " GB")
                                          : "—"
                                    font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                }
                            }
                            TechBar {
                                fraction: engine.hostRamTotalMb > 0 ? (engine.hostRamUsedMb / engine.hostRamTotalMb) : 0
                                fillCol: "#64748b"
                            }
                        }

                        // Cache & Decode KPI chips
                        Flow {
                            Layout.fillWidth: true; spacing: 6
                            Repeater {
                                model: [
                                    { k: qsTr("Prefill"), v: (root.tel.last_prefill_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("Decode"),  v: (root.tel.last_decode_tps || 0).toFixed(1) + " t/s" },
                                    { k: qsTr("L1 hit"),  v: ((root.tel.l1_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("L1+L2"),   v: ((root.tel.l1_plus_l2_hit_rate || 0) * 100).toFixed(0) + "%" },
                                    { k: qsTr("KV used"), v: (root.tel.kv_used_tokens || 0) + "/" + (root.tel.kv_max_tokens || 0) }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: kpiTxt.implicitWidth + 12
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text {
                                        id: kpiTxt; anchors.centerIn: parent
                                        text: modelData.k + " " + modelData.v
                                        font.pixelSize: 12; color: theme.textPrimary
                                    }
                                }
                            }
                        }
                    }
                }

                // Model Lifecycle + First-Time Setup & Native NVFP4 Pack Card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(hwCol.implicitHeight, lifeCol.implicitHeight) + 32
                    radius: Math.min(6, theme.radius)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: lifeCol
                        anchors.fill: parent; anchors.margins: 16
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: qsTr("Model & server")
                                font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            StudioButton {
                                objectName: "toggleSetup_" + root.modelId
                                text: root.setupOpen ? qsTr("Hide setup") : qsTr("Model setup")
                                tip: qsTr("Download weights or prepare a native NVFP4 pack")
                                compact: true
                                active: root.setupOpen
                                accent: root.accentCol
                                onClicked: root.setupOpen = !root.setupOpen
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                elide: Text.ElideRight
                                Layout.minimumWidth: 0
                                text: (root.info.num_layers || "—") + "L · H=" + (root.info.hidden_dim || "—")
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                            }
                        }

                        Text {
                            text: (root.info.model_id || root.displayName) + "  ·  " +
                                  (root.info.files_present ? qsTr("Weights detected") : qsTr("Weights not local yet"))
                            font.pixelSize: 13; color: theme.textPrimary
                            elide: Text.ElideRight; Layout.fillWidth: true
                        }

                        // Load / Swap / Unload (0 B) / Start Unloaded Buttons
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            StudioButton {
                                Layout.fillWidth: true
                                text: engine.serverBusy ? qsTr("Switching…")
                                    : !engine.connected ? qsTr("Start without loading weights")
                                    : root.isLoaded ? qsTr("Reload model") : qsTr("Load model")
                                enabled: !engine.serverBusy
                                accent: root.accentCol
                                active: true
                                onClicked: engine.connected ? engine.swapModel(root.modelId) : engine.startServerUnloaded()
                            }
                            StudioButton {
                                visible: engine.connected
                                text: qsTr("Unload")
                                tip: qsTr("Release all model weights from VRAM")
                                onClicked: engine.unloadAll()
                            }
                            StudioButton {
                                visible: engine.connected
                                enabled: !engine.serverBusy
                                text: qsTr("Restart")
                                onClicked: engine.restartServer("")
                            }
                        }

                        // Server API & Decision-Mode Toggle Chips (Start Unloaded / Auto-Load / Auto-Think)
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Repeater {
                                model: [
                                    {
                                        key: "startUnloaded",
                                        label: qsTr("Start unloaded"),
                                        checked: engine.startUnloaded,
                                        tip: qsTr("Boot HTTP API in 0 B VRAM standby; summon models on demand via LOAD (L) or API")
                                    },
                                    {
                                        key: "autoLoad",
                                        label: qsTr("Auto-load"),
                                        checked: engine.autoLoad,
                                        tip: qsTr("Automatically load model into VRAM when OpenAI / Anthropic / Decisions API requests arrive")
                                    },
                                    {
                                        key: "autoThink",
                                        label: qsTr("Auto-think"),
                                        checked: engine.autoThink,
                                        tip: qsTr("0-output-token Decision probe before every turn sets continuous thinking budget (OFF / 128–4096 / ∞) via POST /v1/auto_think")
                                    }
                                ]
                                delegate: StudioButton {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    text: modelData.label
                                    compact: true
                                    tip: modelData.tip
                                    active: modelData.checked
                                    accent: root.accentCol
                                    onClicked: {
                                        if (modelData.key === "startUnloaded") engine.startUnloaded = !engine.startUnloaded
                                        else if (modelData.key === "autoLoad") engine.autoLoad = !engine.autoLoad
                                        else if (modelData.key === "autoThink") engine.autoThink = !engine.autoThink
                                    }
                                }
                            }
                        }

                        // Compact Server API Endpoint Strip (Master :8010 + Pinned Legacy Port + Copy)
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 26
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6; spacing: 6
                                Text {
                                    text: engine.apiBaseUrl + "/v1" +
                                          ((root.info.legacy_port || 0) > 0 ? ("  ·  :" + root.info.legacy_port + "/v1") : "") +
                                          "  ·  /v1/decisions"
                                    font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
                                    elide: Text.ElideRight; Layout.fillWidth: true
                                }
                                Rectangle {
                                    Layout.preferredHeight: 18; Layout.preferredWidth: cpUrlTxt.implicitWidth + 10
                                    radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                    Text { id: cpUrlTxt; anchors.centerIn: parent; text: qsTr("Copy URL"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: engine.copyToClipboard(engine.apiBaseUrl + "/v1", qsTr("API base URL"))
                                    }
                                }
                                Rectangle {
                                    Layout.preferredHeight: 18; Layout.preferredWidth: cpDecTxt.implicitWidth + 10
                                    radius: 3; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                    Text { id: cpDecTxt; anchors.centerIn: parent; text: qsTr("cURL"); font.family: "monospace"; font.pixelSize: 10; color: root.accentCol }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var cmd = "curl -s " + engine.apiBaseUrl + "/v1/decisions -H 'Content-Type: application/json' -d '" +
                                                      JSON.stringify({
                                                          model: root.modelId,
                                                          input: "The server booted cleanly with 0 B VRAM used.",
                                                          questions: [{ id: "ok", type: "yes_no", prompt: "Did the server boot cleanly?" }]
                                                      }) + "'"
                                            engine.copyToClipboard(cmd, qsTr("/v1/decisions curl"))
                                        }
                                    }
                                }
                            }
                        }

                        RowLayout {
                            visible: root.setupOpen
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: hfRepoInput
                                    clip: true
                                    anchors.fill: parent; anchors.margins: 5
                                    text: root.info.hf_repo_id || ""
                                    font.pixelSize: 13; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 5
                                    visible: hfRepoInput.text.length === 0
                                    text: qsTr("Hugging Face repo (optional)")
                                    font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            OptionChip {
                                label: qsTr("HF pull")
                                active: root.pullHfEnabled
                                onClicked: root.pullHfEnabled = !root.pullHfEnabled
                            }
                            OptionChip {
                                label: qsTr("NVFP4 pack")
                                active: root.packNvfp4Enabled
                                onClicked: root.packNvfp4Enabled = !root.packNvfp4Enabled
                            }
                            Rectangle {
                                Layout.preferredWidth: 82; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.22)
                                border.width: 1; border.color: root.secondaryCol
                                Text { anchors.centerIn: parent; text: qsTr("Prepare"); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: engine.startSetupPrepare(root.modelId, hfRepoInput.text, "", root.pullHfEnabled, root.packNvfp4Enabled, true, "")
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
                                            font.pixelSize: 12; color: theme.textPrimary
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text {
                                            text: Math.round((modelData.progress || 0) * 100) + "%"
                                            font.family: "monospace"; font.pixelSize: 11; color: root.accentCol
                                        }
                                        Text {
                                            visible: modelData.state !== "done" && modelData.state !== "error"
                                            text: qsTr("CANCEL")
                                            font.family: "monospace"; font.pixelSize: 11; color: "#F87171"
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.cancelSetupJob(modelData.job_id) }
                                        }
                                    }
                                    TechBar { fraction: Number(modelData.progress || 0); fillCol: root.accentCol }
                                }
                            }
                        }
                    }
                }
            }

            // ── MODEL RUNTIME CONFIGURATION (CONTEXT WINDOW, L2 RAM, KV FORMAT, LOOP PASSES) ─
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: cfgCol.implicitHeight + 18
                radius: Math.min(6, theme.radius)
                color: root.panelCol
                border.width: 1
                border.color: root.configDirty ? "#f59e0b" : root.borderCol

                ColumnLayout {
                    id: cfgCol
                    anchors.fill: parent; anchors.leftMargin: 16; anchors.rightMargin: 16; anchors.topMargin: 9; anchors.bottomMargin: 9; spacing: 7

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("Runtime")
                            font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                        }
                        Text {
                            text: "CTX " + Math.round(Number(root.info.max_ctx || 65536) / 1024) + "K" +
                                  (root.isTieredMoE ? (" · L2 " + (Number(root.info.l2_ram_gb || 0) > 0 ? (Number(root.info.l2_ram_gb).toFixed(0) + " GB") : "AUTO")) : "") +
                                  " · KV " + String(root.info.kv_format || "auto").toUpperCase()
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                        }
                        Item { Layout.fillWidth: true }
                        StudioButton {
                            objectName: "toggleSettings_" + root.modelId
                            active: root.settingsOpen
                            accent: root.accentCol
                            compact: true
                            text: root.settingsOpen ? qsTr("Done") : qsTr("Configure")
                            onClicked: root.settingsOpen = !root.settingsOpen
                        }
                        Rectangle {
                            visible: root.configDirty && root.isLoaded
                            implicitHeight: 22; implicitWidth: applyRelTxt.implicitWidth + 16; radius: 3
                            color: Qt.rgba(0.96, 0.62, 0.04, 0.24)
                            border.width: 1; border.color: "#f59e0b"
                            Text {
                                id: applyRelTxt; anchors.centerIn: parent
                                text: qsTr("Apply & reload")
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#fde68a"
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: engine.updateModelConfig(root.modelId, {}, true)
                            }
                        }
                    }

                    Flow {
                        visible: root.settingsOpen
                        Layout.fillWidth: true
                        spacing: 10

                        // Context Window Selector
                        Row {
                            spacing: 4
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "Context"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.ctxPresets()
                                delegate: OptionChip {
                                    required property var modelData
                                    label: modelData.lbl
                                    active: Number(root.info.max_ctx || 65536) === modelData.val
                                    onClicked: engine.updateModelConfig(root.modelId, { max_ctx: modelData.val }, false)
                                }
                            }
                        }

                        // L2 RAM Cache Selector (Tiered MoE models only: NemoChonk, DeepSeek, Cascade)
                        Row {
                            visible: root.isTieredMoE
                            spacing: 4
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "L2 RAM"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: [
                                    { lbl: "AUTO", val: 0 },
                                    { lbl: "16G",  val: 16 },
                                    { lbl: "24G",  val: 24 },
                                    { lbl: "28G",  val: 28 },
                                    { lbl: "32G",  val: 32 },
                                    { lbl: "48G",  val: 48 },
                                    { lbl: "64G",  val: 64 }
                                ]
                                delegate: OptionChip {
                                    required property var modelData
                                    label: modelData.lbl
                                    activeColor: root.secondaryCol
                                    active: Math.round(Number(root.info.l2_ram_gb || 0)) === modelData.val
                                    onClicked: engine.updateModelConfig(root.modelId, { l2_ram_gb: modelData.val }, false)
                                }
                            }
                        }

                        // KV Format Selector
                        Row {
                            spacing: 4
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "KV cache"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.kvPresets()
                                delegate: OptionChip {
                                    required property string modelData
                                    label: modelData.toUpperCase()
                                    active: String(root.info.kv_format || "auto").toLowerCase() === modelData
                                    onClicked: engine.updateModelConfig(root.modelId, { kv_format: modelData }, false)
                                }
                            }
                        }

                        // Recursive Loop Passes (Inkling & Braid live hot-swap!)
                        Row {
                            visible: root.isLoopModel
                            spacing: 4
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "LOOP PASSES"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.loopPresets()
                                delegate: OptionChip {
                                    required property int modelData
                                    label: modelData + "×"
                                    activeColor: root.secondaryCol
                                    active: Number(root.info.loop_passes || 0) === modelData
                                    onClicked: engine.setLoopPasses(root.modelId, modelData)
                                }
                            }
                        }

                        // Execution & Optional Hardware Toggle Chips
                        Row {
                            spacing: 4
                            OptionChip {
                                visible: root.isTieredMoE
                                readonly property bool on: Boolean(root.info.spine_fp8)
                                label: qsTr("Spine FP8")
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { spine_fp8: !on }, false)
                            }
                            OptionChip {
                                readonly property bool on: root.info.embed_cpu !== false
                                label: qsTr("CPU embed")
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { embed_cpu: !on }, false)
                            }
                            OptionChip {
                                visible: root.supportsSpec
                                readonly property bool on: root.info.enable_spec !== false
                                label: qsTr("Speculative decode")
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { enable_spec: !on }, false)
                            }
                            OptionChip {
                                visible: root.supportsVision
                                readonly property bool on: root.info.enable_vision !== false
                                label: qsTr("Vision")
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { enable_vision: !on }, false)
                            }
                            OptionChip {
                                visible: engine.hasSidecarGpu
                                readonly property bool on: Boolean(root.info.enable_sidecar_kv)
                                label: qsTr("Sidecar KV")
                                activeColor: root.secondaryCol
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { enable_sidecar_kv: !on }, false)
                            }
                            OptionChip {
                                visible: engine.hasSidecarGpu && root.isTieredMoE
                                readonly property bool on: Boolean(root.info.enable_sidecar_l1b)
                                label: qsTr("Sidecar L1B")
                                activeColor: root.secondaryCol
                                active: on
                                onClicked: engine.updateModelConfig(root.modelId, { enable_sidecar_l1b: !on }, false)
                            }
                        }
                    }
                }
            }

            // ── PEFT LoRA ADAPTER & LIVE SCALE CONTROL ────────────────────────────────────────
            Rectangle {
                objectName: "loraCard_" + root.modelId
                Layout.fillWidth: true
                Layout.preferredHeight: loraCol.implicitHeight + 18
                radius: Math.min(6, theme.radius)
                color: root.panelCol
                border.width: 1
                border.color: (root.loraLoaded && Boolean(root.loraActiveInfo.active))
                              ? root.accentCol : root.borderCol

                ColumnLayout {
                    id: loraCol
                    anchors.fill: parent
                    anchors.leftMargin: 16; anchors.rightMargin: 16
                    anchors.topMargin: 9; anchors.bottomMargin: 9
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("LoRA adapter")
                            font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                        }
                        Text {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            font.family: "monospace"; font.pixelSize: 11
                            color: root.loraLoaded ? root.secondaryCol : theme.textMuted
                            text: {
                                if (root.loraLoaded) {
                                    var nm = root.loraActiveInfo.name || "adapter"
                                    var r = Number(root.loraActiveInfo.rank || 0)
                                    var sc = Number(root.loraActiveInfo.scale || 0).toFixed(2)
                                    var md = String(root.loraActiveInfo.mode || "runtime").toUpperCase()
                                    var mb = Number(root.loraActiveInfo.vram_mb || 0)
                                    return nm + " · r=" + r + " · " + sc + "× · " + md +
                                           (mb > 0 ? (" · " + mb + " MB") : " · 0 MB")
                                }
                                var cfgPath = String((root.info && root.info.lora_path) || "")
                                if (cfgPath.length > 0) {
                                    var parts = cfgPath.split("/")
                                    return qsTr("Armed: %1 (%2)")
                                           .arg(parts[parts.length - 1])
                                           .arg(String((root.info && root.info.lora_mode) || "runtime").toUpperCase())
                                }
                                return root.loraSupported
                                       ? qsTr("None · Base weights")
                                       : qsTr("Config ready (live runtime active on Inkling-2)")
                            }
                        }
                        StudioButton {
                            text: qsTr("Refresh")
                            compact: true
                            accent: root.secondaryCol
                            onClicked: engine.fetchLora(root.modelId)
                        }
                        StudioButton {
                            objectName: "toggleLora_" + root.modelId
                            active: root.loraOpen
                            accent: root.accentCol
                            compact: true
                            text: root.loraOpen ? qsTr("Done") : qsTr("Adapters")
                            onClicked: {
                                root.loraOpen = !root.loraOpen
                                if (root.loraOpen) engine.fetchLora(root.modelId)
                            }
                        }
                    }

                    // Always-visible Live Scale Slider when a Runtime LoRA is active on GPU
                    RowLayout {
                        visible: root.loraLoaded && root.loraLiveScale
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("LIVE SCALE")
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                        }
                        Repeater {
                            model: [
                                { lbl: "0.0× Base", val: 0.0 },
                                { lbl: "0.5×",      val: 0.5 },
                                { lbl: "1.0× Graft", val: 1.0 },
                                { lbl: "1.5×",      val: 1.5 }
                            ]
                            delegate: OptionChip {
                                required property var modelData
                                label: modelData.lbl
                                active: Math.abs(root.loraScaleDraft - modelData.val) < 0.02
                                onClicked: {
                                    root.loraScaleDraft = modelData.val
                                    engine.setLoraScale(root.modelId, modelData.val, true)
                                }
                            }
                        }
                        Slider {
                            id: liveLoraSlider
                            objectName: "loraScaleSlider_" + root.modelId
                            Layout.fillWidth: true
                            from: -2.0; to: 2.0; stepSize: 0.05
                            value: root.loraScaleDraft
                            onMoved: {
                                root.loraScaleDraft = value
                                engine.setLoraScale(root.modelId, value, false)
                            }
                            onPressedChanged: {
                                if (!pressed) {
                                    engine.setLoraScale(root.modelId, value, true)
                                }
                            }
                        }
                        Text {
                            text: root.loraScaleDraft.toFixed(2) + "×"
                            font.family: "monospace"; font.pixelSize: 12; font.bold: true
                            color: Math.abs(root.loraScaleDraft) > 0.01 ? root.accentCol : theme.textMuted
                            Layout.preferredWidth: 46; horizontalAlignment: Text.AlignRight
                        }
                        StudioButton {
                            text: qsTr("Unload")
                            compact: true
                            accent: "#f87171"
                            enabled: !engine.loraBusy
                            onClicked: engine.unloadLora(root.modelId)
                        }
                    }

                    // Expanded LoRA Browser, Mode/Precision Selector & HuggingFace Downloader
                    ColumnLayout {
                        visible: root.loraOpen
                        Layout.fillWidth: true; spacing: 8

                        // Mode & Storage Precision Chips
                        Flow {
                            Layout.fillWidth: true; spacing: 10
                            Row {
                                spacing: 4
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: qsTr("MODE")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }
                                OptionChip {
                                    label: qsTr("Runtime (Live Scale)")
                                    active: root.loraSelectedMode === "runtime"
                                    onClicked: root.loraSelectedMode = "runtime"
                                }
                                OptionChip {
                                    label: qsTr("Merge (0 B VRAM)")
                                    activeColor: root.secondaryCol
                                    active: root.loraSelectedMode === "merge"
                                    onClicked: root.loraSelectedMode = "merge"
                                }
                            }
                            Row {
                                visible: root.loraSelectedMode === "runtime"
                                spacing: 4
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: qsTr("PRECISION")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }
                                OptionChip {
                                    label: qsTr("Auto (FP8 MoE)")
                                    active: root.loraSelectedDtype === "auto"
                                    onClicked: root.loraSelectedDtype = "auto"
                                }
                                OptionChip {
                                    label: "FP8"
                                    active: root.loraSelectedDtype === "fp8"
                                    onClicked: root.loraSelectedDtype = "fp8"
                                }
                                OptionChip {
                                    label: "BF16"
                                    active: root.loraSelectedDtype === "bf16"
                                    onClicked: root.loraSelectedDtype = "bf16"
                                }
                            }
                        }

                        // Manual Path / PortalFilePicker Row
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: loraPathInput
                                    objectName: "loraPathInput_" + root.modelId
                                    clip: true
                                    anchors.fill: parent; anchors.margins: 5
                                    text: String((root.info && root.info.lora_path) || "")
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 5
                                    visible: loraPathInput.text.length === 0
                                    text: qsTr("Local PEFT LoRA directory or adapter_model.safetensors")
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            StudioButton {
                                text: qsTr("Browse")
                                compact: true
                                accent: root.secondaryCol
                                onClicked: filePicker.openFile(qsTr("Select LoRA safetensors"), "lora_" + root.modelId)
                            }
                            StudioButton {
                                objectName: "loraLoadBtn_" + root.modelId
                                text: engine.loraBusy ? qsTr("Loading...") : qsTr("Load")
                                compact: true
                                active: true
                                accent: root.accentCol
                                enabled: !engine.loraBusy && loraPathInput.text.trim().length > 0
                                onClicked: engine.loadLora(root.modelId, loraPathInput.text.trim(),
                                                           root.loraScaleDraft, root.loraSelectedMode,
                                                           root.loraSelectedDtype, true)
                            }
                            StudioButton {
                                visible: root.loraLoaded || String((root.info && root.info.lora_path) || "").length > 0
                                text: qsTr("Clear")
                                compact: true
                                accent: "#f87171"
                                enabled: !engine.loraBusy
                                onClicked: {
                                    loraPathInput.text = ""
                                    engine.unloadLora(root.modelId)
                                }
                            }
                        }

                        // Discovered Local LoRA Adapters List
                        ColumnLayout {
                            visible: root.loraAvailableList.length > 0
                            Layout.fillWidth: true; spacing: 4
                            Text {
                                text: qsTr("LOCAL ADAPTERS (%1)").arg(root.loraAvailableList.length)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: root.loraAvailableList
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool isCurrent: root.loraLoaded &&
                                        String(root.loraActiveInfo.path || "") === String(modelData.path || "")
                                    Layout.fillWidth: true; Layout.preferredHeight: 30
                                    radius: 4
                                    color: isCurrent
                                           ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16)
                                           : root.cellCol
                                    border.width: 1
                                    border.color: isCurrent ? root.accentCol : root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6; spacing: 8
                                        Text {
                                            text: String(modelData.name || modelData.id || "")
                                            font.pixelSize: 12; font.weight: isCurrent ? Font.DemiBold : Font.Normal
                                            color: modelData.compatible ? theme.textPrimary : theme.textMuted
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text {
                                            text: "r=" + Number(modelData.rank || 0) +
                                                  " α=" + Number(modelData.alpha || 0) +
                                                  (modelData.has_moe_adapters ? " · MoE" : "") +
                                                  " · " + Number(modelData.file_mb || 0) + " MB"
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                        }
                                        StudioButton {
                                            text: isCurrent ? qsTr("Active") : qsTr("Apply")
                                            compact: true
                                            active: isCurrent
                                            accent: modelData.compatible ? root.accentCol : theme.textMuted
                                            enabled: !engine.loraBusy
                                            onClicked: {
                                                loraPathInput.text = String(modelData.path || "")
                                                engine.loadLora(root.modelId, String(modelData.path || ""),
                                                                root.loraScaleDraft, root.loraSelectedMode,
                                                                root.loraSelectedDtype, true)
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // HuggingFace PEFT LoRA Download Row (supports gated repos via HF_TOKEN or optional token box)
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: loraHfInput
                                    objectName: "loraHfInput_" + root.modelId
                                    clip: true
                                    anchors.fill: parent; anchors.margins: 5
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 5
                                    visible: loraHfInput.text.length === 0
                                    text: root.modelId === "inkling"
                                          ? "HF repo or URL (e.g. wassname/inkling-2-mini-4chan-anon-graft)"
                                          : qsTr("Hugging Face LoRA repo (org/adapter-name)")
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            Rectangle {
                                Layout.preferredWidth: 160; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: loraHfTokenInput
                                    clip: true
                                    echoMode: TextInput.Password
                                    anchors.fill: parent; anchors.margins: 5
                                    font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                                Text {
                                    anchors.fill: parent; anchors.margins: 5
                                    visible: loraHfTokenInput.text.length === 0
                                    text: qsTr("HF token (optional)")
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            StudioButton {
                                text: qsTr("Download")
                                compact: true
                                accent: root.secondaryCol
                                enabled: loraHfInput.text.trim().length > 0
                                onClicked: engine.downloadLora(root.modelId, loraHfInput.text.trim(),
                                                               loraHfTokenInput.text.trim())
                            }
                        }
                    }
                }
            }

            // ── WIDE PER-TOKEN PERPLEXITY HISTOGRAM (ENTIRE LAST OUTPUT, LATEST ≤ 1000 TOKENS) ─
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: Math.max(184, Math.min(270, root.height * 0.245))
                radius: Math.min(6, theme.radius)
                color: root.panelCol
                border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 9; spacing: 6

                    RowLayout {
                        Layout.fillWidth: true; spacing: 10
                        Text {
                            text: qsTr("Perplexity by token")
                            font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                        }
                        Text {
                            visible: pplHist.hoverInfo.length > 0
                            Layout.minimumWidth: 0
                            Layout.fillWidth: true
                            text: pplHist.hoverInfo
                            font.family: "monospace"; font.pixelSize: 11; color: "#FDE68A"
                            elide: Text.ElideRight
                        }
                        Item { Layout.fillWidth: true }
                        Row {
                            spacing: 6
                            Repeater {
                                model: [
                                    { k: qsTr("Tokens"),  v: pplHist.tokenCount + "/" + pplHist.maxTokens, col: theme.textPrimary },
                                    { k: qsTr("Mean"), v: pplHist.tokenCount > 0 ? pplHist.meanPpl.toFixed(2) : "—", col: root.secondaryCol },
                                    { k: qsTr("Max"),  v: pplHist.tokenCount > 0 ? pplHist.maxPpl.toFixed(1) : "—", col: pplHist.maxPpl > 6.0 ? "#FB7185" : theme.textPrimary },
                                    { k: qsTr("Last"), v: pplHist.tokenCount > 0 ? pplHist.lastPpl.toFixed(2) : "—", col: theme.textMuted }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: pChip.implicitWidth + 12
                                    radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text {
                                        id: pChip; anchors.centerIn: parent
                                        text: modelData.k + " " + modelData.v
                                        font.family: "monospace"; font.pixelSize: 11; color: modelData.col
                                    }
                                }
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 50; Layout.preferredHeight: 20
                            radius: 3; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            Text { anchors.centerIn: parent; text: qsTr("Clear"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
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

                // LEFT: Contracted Test-Inference / Calibrated Zero-Token Decision Probe Card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(300, root.height - 500)
                    radius: Math.min(6, theme.radius)
                    color: root.panelCol
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 7

                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            // Mode Switch: CHAT vs DECISION (0-TOK)
                            Row {
                                spacing: 4
                                Repeater {
                                    model: [
                                        { idx: 0, label: qsTr("Chat") },
                                        { idx: 1, label: qsTr("Decision (0 tokens)") }
                                    ]
                                    delegate: StudioButton {
                                        required property var modelData
                                        text: modelData.label
                                        compact: true
                                        accent: root.accentCol
                                        active: root.probeTab === modelData.idx
                                        onClicked: root.probeTab = modelData.idx
                                    }
                                }
                            }

                            OptionChip {
                                visible: root.probeTab === 0
                                label: qsTr("Think")
                                active: root.chatThinkEnabled
                                activeColor: root.secondaryCol
                                onClicked: root.chatThinkEnabled = !root.chatThinkEnabled
                            }
                            Text { visible: root.probeTab === 0; text: qsTr("T %1").arg(tempSlider.value.toFixed(2)); font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
                            Slider { visible: root.probeTab === 0; id: tempSlider; Layout.preferredWidth: 68; from: 0.0; to: 1.5; value: 0.7 }

                            // Decision type & PMI toggles (when Decision mode selected)
                            Row {
                                visible: root.probeTab === 1
                                spacing: 4
                                Repeater {
                                    model: [
                                        { k: "yes_no", lbl: qsTr("YES/NO") },
                                        { k: "choice", lbl: qsTr("CHOICE") },
                                        { k: "score",  lbl: qsTr("RUBRIC") }
                                    ]
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool sel: root.decisionKind === modelData.k
                                        height: 20; width: dkLbl.implicitWidth + 10; radius: 3
                                        color: sel ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                                        border.width: 1; border.color: sel ? root.secondaryCol : root.borderCol
                                        Text { id: dkLbl; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 10; font.bold: sel; color: sel ? theme.textPrimary : theme.textMuted }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.decisionKind = modelData.k }
                                    }
                                }
                                Rectangle {
                                    height: 20; width: pmiLbl.implicitWidth + 10; radius: 3
                                    color: root.decisionPmi ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24) : root.cellCol
                                    border.width: 1; border.color: root.decisionPmi ? root.accentCol : root.borderCol
                                    Text { id: pmiLbl; anchors.centerIn: parent; text: qsTr("PMI"); font.family: "monospace"; font.pixelSize: 10; font.bold: root.decisionPmi; color: root.decisionPmi ? theme.textPrimary : theme.textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.decisionPmi = !root.decisionPmi }
                                }
                            }

                            Item { Layout.fillWidth: true }
                            Text {
                                visible: root.probeTab === 0
                                text: engine.chatStats
                                font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
                                elide: Text.ElideRight; Layout.maximumWidth: 165
                            }
                            Text {
                                visible: root.probeTab === 1 && engine.decisionResult.timings !== undefined
                                text: {
                                    var t = engine.decisionResult.timings
                                    if (!t) return ""
                                    return "0 tok · " + Math.round(t.total_ms || 0) + " ms"
                                }
                                font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
                            }
                        }

                        // ── MODE 0: COMPACT CHAT TEST-INFERENCE ───────────────────────────────────
                        ColumnLayout {
                            visible: root.probeTab === 0
                            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 7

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
                                        font.pixelSize: 13; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onAccepted: if (!engine.chatBusy) engine.sendChat(root.modelId, "", promptInput.text, 512, tempSlider.value, root.chatThinkEnabled)
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 72; Layout.preferredHeight: 32
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: engine.chatBusy ? "#991B1B" : root.accentCol
                                    Text {
                                        anchors.centerIn: parent
                                        text: engine.chatBusy ? qsTr("Stop") : qsTr("Send")
                                        font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                        color: engine.chatBusy ? "#FEE2E2" : root.accentFgCol
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            if (engine.chatBusy) engine.abortChat()
                                            else engine.sendChat(root.modelId, "", promptInput.text, 512, tempSlider.value, root.chatThinkEnabled)
                                        }
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 54; Layout.preferredHeight: 32
                                    radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text { anchors.centerIn: parent; text: qsTr("Clear"); font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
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

                                        Rectangle {
                                            visible: engine.chatReasoning.length > 0
                                            Layout.fillWidth: true
                                            Layout.preferredHeight: chatReasoningColumn.implicitHeight + 14
                                            radius: 4
                                            color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                            border.width: 1
                                            border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                            ColumnLayout {
                                                id: chatReasoningColumn
                                                anchors.fill: parent; anchors.margins: 7; spacing: 3
                                                Text {
                                                    text: qsTr("Reasoning")
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                    color: root.secondaryCol
                                                }
                                                TextEdit {
                                                    objectName: "chatReasoning_" + root.modelId
                                                    Layout.fillWidth: true
                                                    readOnly: true; selectByMouse: true
                                                    wrapMode: TextEdit.Wrap
                                                    text: engine.chatReasoning
                                                    font.family: "monospace"; font.pixelSize: 12
                                                    color: "#94A3B8"
                                                }
                                            }
                                        }

                                        TextEdit {
                                            Layout.fillWidth: true
                                            readOnly: true; selectByMouse: true
                                            wrapMode: TextEdit.Wrap
                                            text: engine.chatContent.length > 0
                                                  ? engine.chatContent
                                                  : (engine.chatReasoning.length > 0
                                                     ? qsTr("Generating the response…")
                                                     : qsTr("Send a prompt to see the response and track perplexity by token."))
                                            font.pixelSize: 14
                                            color: engine.chatContent.length > 0 ? theme.textPrimary : theme.textMuted
                                        }
                                    }
                                }
                            }
                        }

                        // ── MODE 1: ZERO-OUTPUT-TOKEN CALIBRATED DECISION PROBE (/v1/decisions) ──
                        ColumnLayout {
                            visible: root.probeTab === 1
                            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 6

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 30
                                radius: 4; color: root.cellCol; border.width: 1
                                border.color: decContextInput.activeFocus ? root.accentCol : root.borderCol
                                TextInput {
                                    id: decContextInput
                                    anchors.fill: parent; anchors.margins: 6
                                    text: "The patch passes all unit tests, reduces peak VRAM by 4.2 GiB, and introduces zero regressions."
                                    font.pixelSize: 12; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 30
                                    radius: 4; color: root.cellCol; border.width: 1
                                    border.color: decQuestionInput.activeFocus ? root.accentCol : root.borderCol
                                    TextInput {
                                        id: decQuestionInput
                                        anchors.fill: parent; anchors.margins: 6
                                        text: root.decisionKind === "yes_no"
                                              ? "Should this patch be merged to main?"
                                              : (root.decisionKind === "choice"
                                                 ? "Which review action fits best?"
                                                 : "Rate the readiness of this patch for release.")
                                        font.pixelSize: 12; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onAccepted: if (!engine.decisionBusy) root.runCurrentDecisionProbe()
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 92; Layout.preferredHeight: 30
                                    radius: 4; color: engine.decisionBusy ? "#92400E" : root.accentCol
                                    Text {
                                        anchors.centerIn: parent
                                        text: engine.decisionBusy ? qsTr("SCORING…") : qsTr("SCORE (0 TOK)")
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: engine.decisionBusy ? "#FEF3C7" : root.accentFgCol
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        enabled: !engine.decisionBusy
                                        onClicked: root.runCurrentDecisionProbe()
                                    }
                                }
                            }

                            Rectangle {
                                visible: root.decisionKind === "choice"
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                TextInput {
                                    id: decOptionsInput
                                    anchors.fill: parent; anchors.margins: 5
                                    text: "Approve, Request Changes, Reject"
                                    font.pixelSize: 12; color: theme.textPrimary
                                    verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                }
                            }

                            // Calibrated Decision Probability Readout
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol

                                ScrollView {
                                    anchors.fill: parent; anchors.margins: 8; clip: true; contentWidth: availableWidth

                                    ColumnLayout {
                                        id: decResCol
                                        width: parent.width; spacing: 6
                                        readonly property var firstRes: {
                                            var r = engine.decisionResult.results
                                            return (r && r.length > 0) ? r[0] : null
                                        }

                                        Text {
                                            visible: !decResCol.firstRes
                                            Layout.fillWidth: true
                                            wrapMode: Text.Wrap
                                            text: qsTr("Click SCORE (0 TOK) to run a calibrated zero-output-token decision via POST /v1/decisions (supports yes_no, choice, rubric, surface-variant logsumexp pooling & PMI debiasing).")
                                            font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                                        }

                                        RowLayout {
                                            visible: decResCol.firstRes !== null
                                            Layout.fillWidth: true; spacing: 8
                                            Text {
                                                text: {
                                                    var fr = decResCol.firstRes
                                                    if (!fr) return ""
                                                    var ans = fr.type === "yes_no" ? (fr.label || String(fr.answer)) : String(fr.answer)
                                                    return qsTr("ANSWER: %1").arg(ans)
                                                }
                                                font.pixelSize: 14; font.bold: true; color: "#86EFAC"
                                            }
                                            Item { Layout.fillWidth: true }
                                            Text {
                                                text: {
                                                    var fr = decResCol.firstRes
                                                    if (!fr) return ""
                                                    var s = "CONF " + ((fr.confidence || 0) * 100).toFixed(0) + "% · MASS " + ((fr.valid_mass || 0) * 100).toFixed(0) + "%"
                                                    if (fr.expected_value !== undefined) s += " · E=" + Number(fr.expected_value).toFixed(2)
                                                    return s
                                                }
                                                font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
                                            }
                                        }

                                        // Probability distribution bars
                                        Repeater {
                                            model: {
                                                var fr = decResCol.firstRes
                                                if (!fr || !fr.probabilities) return []
                                                var rows = []
                                                if (Array.isArray(fr.probabilities)) {
                                                    for (var i = 0; i < fr.probabilities.length; ++i) {
                                                        var item = fr.probabilities[i]
                                                        rows.push({
                                                            label: (item.symbol ? (item.symbol + ") ") : "") + (item.choice || item.label || ""),
                                                            prob: Number(item.probability || 0)
                                                        })
                                                    }
                                                } else {
                                                    var keys = Object.keys(fr.probabilities)
                                                    for (var k = 0; k < keys.length; ++k) {
                                                        rows.push({ label: keys[k], prob: Number(fr.probabilities[keys[k]] || 0) })
                                                    }
                                                }
                                                return rows
                                            }
                                            delegate: ColumnLayout {
                                                required property var modelData
                                                Layout.fillWidth: true; spacing: 2
                                                RowLayout {
                                                    Layout.fillWidth: true
                                                    Text { text: modelData.label; font.pixelSize: 12; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                                    Text { text: (modelData.prob * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentCol }
                                                }
                                                Rectangle {
                                                    Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 3; color: root.panelCol
                                                    Rectangle {
                                                        width: Math.max(2, parent.width * Math.min(1.0, Math.max(0.0, modelData.prob)))
                                                        height: parent.height; radius: 3; color: root.accentCol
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

                // RIGHT: Live Server Readout (/v1/live/snapshot — monitors Studio, Hermes, CLI & legacy ports)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(300, root.height - 500)
                    radius: Math.min(6, theme.radius)
                    color: root.panelCol
                    border.width: 1
                    border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 7

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Rectangle {
                                width: 8; height: 8; radius: 4
                                color: root.liveIsStreaming ? "#22C55E" : (engine.liveRunId > 0 ? root.secondaryCol : "#475569")
                            }
                            Text {
                                text: qsTr("Live output")
                                font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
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
                                    text: root.liveIsStreaming ? qsTr("Streaming") : qsTr("Run #%1").arg(engine.liveRunId)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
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
                                font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol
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
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol
                                }
                                Rectangle { width: 1; height: 14; color: root.borderCol }
                                Text {
                                    Layout.fillWidth: true
                                    text: engine.livePromptPreview.length > 0
                                          ? engine.livePromptPreview
                                          : qsTr("Listening for live completions across Studio, Hermes, and local API clients…")
                                    font.family: "monospace"; font.pixelSize: 11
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
                                        objectName: "liveReasoningBox_" + root.modelId
                                        Layout.preferredHeight: liveReasoningColumn.implicitHeight + 14
                                        radius: 4
                                        color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                        border.width: 1
                                        border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                        ColumnLayout {
                                            id: liveReasoningColumn
                                            anchors.fill: parent; anchors.margins: 7; spacing: 3
                                            Text {
                                                text: qsTr("Reasoning")
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: root.secondaryCol
                                            }
                                            TextEdit {
                                                objectName: "liveReasoning_" + root.modelId
                                                Layout.fillWidth: true
                                                readOnly: true; selectByMouse: true
                                                wrapMode: TextEdit.Wrap
                                                text: engine.liveReasoning
                                                font.family: "monospace"; font.pixelSize: 12
                                                color: "#94A3B8"
                                            }
                                        }
                                    }

                                    TextEdit {
                                        Layout.fillWidth: true
                                        readOnly: true; selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        objectName: "liveAnswer_" + root.modelId
                                        text: engine.liveContent.length > 0
                                              ? engine.liveContent
                                              : (engine.liveReasoning.length > 0
                                                 ? qsTr("Generating the response…")
                                                 : qsTr("Waiting for a response from any connected client."))
                                        font.pixelSize: 14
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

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
    readonly property bool isLoopModel: root.modelId === "inkling" || root.modelId === "choir"
    readonly property bool supportsSpec: root.modelId === "qwen4" || root.modelId === "deepseek"
    readonly property bool supportsVision: root.modelId === "qwen4" || root.modelId === "muse"
    readonly property bool supportsDynTemp: root.modelId === "qwen4" || root.modelId === "inkling" || root.modelId === "deepseek"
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
    property bool dynTempOpen: false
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
        if (root.modelId === "choir") {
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
            { lbl: "256K", val: 262144 },
            { lbl: "512K", val: 524288 },
            { lbl: "1M",   val: 1048576 }
        ]
    }

    function kvPresets() {
        if (root.modelId === "nemochonk") return ["auto", "bf16", "fp8", "k8v4"]
        if (root.modelId === "deepseek")  return ["auto", "bf16", "fp8", "q4"]
        if (root.modelId === "inkling")   return ["auto", "bf16", "loopdelta"]
        if (root.modelId === "choir")     return ["auto", "bf16", "tq4"]
        if (root.modelId === "cascade")   return ["auto", "bf16", "fp8", "selective"]
        if (root.modelId === "muse")      return ["auto", "bf16", "fp8", "q4", "selective"]
        return ["auto", "bf16", "fp8", "q4"]
    }

    function loopPresets() {
        if (root.modelId === "inkling") {
            return Number(root.info.breath_len || 0) > 0 ? [3, 6, 9, 12, 15] : [3, 4, 5, 6, 9, 12, 15]
        }
        if (root.modelId === "choir")   return [1, 2, 3, 4, 6, 8]
        return []
    }

    component TechBar: Rectangle {
        property double fraction: 0.0
        property color fillCol: root.accentCol
        Layout.fillWidth: true
        Layout.preferredHeight: 6
        radius: 0
        color: root.cellCol
        border.width: 1; border.color: root.borderCol
        Rectangle {
            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
            radius: 0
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
                                    radius: 0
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

                        // Server API & Decision-Mode Toggle Chips (Start Unloaded / Auto-Load / Auto-Think / Dyn Temp)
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
                                    },
                                    {
                                        key: "dynTemp",
                                        label: qsTr("Dyn temp"),
                                        checked: engine.dynTemp,
                                        tip: qsTr("Entropy-Varentropy Dynamic Temperature — when ON, overrides temperature settings from all incoming API requests (Qwen 4, Inkling, DeepSeek)")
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
                                        else if (modelData.key === "dynTemp") engine.dynTemp = !engine.dynTemp
                                    }
                                }
                            }
                        }

                        // Compact Dynamic Temperature Override Strip & Collapsible Tuner
                        Rectangle {
                            id: dynTempStrip
                            visible: engine.dynTemp || root.dynTempOpen
                            Layout.fillWidth: true
                            Layout.preferredHeight: dtStripCol.implicitHeight + 12
                            radius: 0
                            color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.08)
                            border.width: 1
                            border.color: engine.dynTemp ? root.accentCol : root.borderCol

                            function dtVal(key, fallback) {
                                var cfg = engine.dynTempConfig
                                return (cfg && cfg[key] !== undefined) ? Number(cfg[key]) : fallback
                            }
                            function dtBool(key, fallback) {
                                var cfg = engine.dynTempConfig
                                return (cfg && cfg[key] !== undefined) ? Boolean(cfg[key]) : fallback
                            }
                            property var pendingPatch: ({})
                            Timer {
                                id: dtSendTimer
                                interval: 75; repeat: false
                                onTriggered: {
                                    var p = dynTempStrip.pendingPatch
                                    dynTempStrip.pendingPatch = ({})
                                    if (Object.keys(p).length > 0) engine.updateDynTempConfig(p, true)
                                }
                            }
                            function queuePatch(key, val, immediate) {
                                var p = Object.assign({}, pendingPatch)
                                p[key] = val
                                pendingPatch = p
                                if (immediate) {
                                    dtSendTimer.stop()
                                    var out = pendingPatch
                                    pendingPatch = ({})
                                    engine.updateDynTempConfig(out, true)
                                } else {
                                    dtSendTimer.restart()
                                }
                            }

                            ColumnLayout {
                                id: dtStripCol
                                anchors.fill: parent; anchors.margins: 6; spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text {
                                        text: qsTr("DYN TEMP OVERRIDE")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: root.accentCol
                                    }
                                    Text {
                                        text: qsTr("T %1–%2 · think %3 · H %4–%5 · V %6")
                                                .arg(dynTempStrip.dtVal("dyn_temp_min", 0.15).toFixed(2))
                                                .arg(dynTempStrip.dtVal("temperature", 0.70).toFixed(2))
                                                .arg(dynTempStrip.dtVal("thinking_temperature", 0.90).toFixed(2))
                                                .arg(dynTempStrip.dtVal("dyn_temp_h_lo", 0.15).toFixed(2))
                                                .arg(dynTempStrip.dtVal("dyn_temp_h_hi", 1.80).toFixed(2))
                                                .arg(dynTempStrip.dtVal("dyn_temp_v_damp", 0.20).toFixed(2))
                                        font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                        elide: Text.ElideRight; Layout.fillWidth: true
                                    }
                                    Rectangle {
                                        Layout.preferredHeight: 18; Layout.preferredWidth: dtTuneLbl.implicitWidth + 10
                                        radius: 0; color: root.panelCol; border.width: 1
                                        border.color: root.dynTempOpen ? root.accentCol : root.borderCol
                                        Text {
                                            id: dtTuneLbl; anchors.centerIn: parent
                                            text: root.dynTempOpen ? qsTr("Hide ▴") : qsTr("Tune ▾")
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: root.dynTempOpen = !root.dynTempOpen
                                        }
                                    }
                                }

                                // Expanded Entropy-Varentropy Tuner
                                ColumnLayout {
                                    visible: root.dynTempOpen
                                    Layout.fillWidth: true; spacing: 6

                                    GridLayout {
                                        Layout.fillWidth: true
                                        columns: 3; columnSpacing: 10; rowSpacing: 5

                                        Repeater {
                                            model: [
                                                { key: "dyn_temp_min", label: "T min", lo: 0.05, hi: 1.00, step: 0.01, def: 0.15, tip: "Low-entropy floor temperature (confident tokens cool down toward T min)" },
                                                { key: "temperature", label: "T max", lo: 0.15, hi: 1.50, step: 0.01, def: 0.70, tip: "High-entropy answer ceiling temperature (overrides API request temperature)" },
                                                { key: "thinking_temperature", label: "T think", lo: 0.15, hi: 1.50, step: 0.01, def: 0.90, tip: "High-entropy ceiling temperature inside <think> reasoning blocks" },
                                                { key: "dyn_temp_h_lo", label: "H lo", lo: 0.00, hi: 1.50, step: 0.05, def: 0.15, tip: "Lower Shannon entropy threshold (nats) below which T stays at T min" },
                                                { key: "dyn_temp_h_hi", label: "H hi", lo: 0.50, hi: 4.00, step: 0.05, def: 1.80, tip: "Upper Shannon entropy saturation (nats) where T reaches T max" },
                                                { key: "dyn_temp_v_damp", label: "V damp", lo: 0.00, hi: 1.00, step: 0.02, def: 0.20, tip: "Varentropy heavy-tail damping (cools ambiguous heavy-tailed logit distributions)" }
                                            ]
                                            delegate: ColumnLayout {
                                                id: dtCell
                                                required property var modelData
                                                Layout.fillWidth: true; spacing: 1
                                                RowLayout {
                                                    Layout.fillWidth: true
                                                    Text { text: dtCell.modelData.label; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                                    Item { Layout.fillWidth: true }
                                                    Text { text: dtSl.value.toFixed(2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textPrimary }
                                                }
                                                StudioSlider {
                                                    id: dtSl
                                                    Layout.fillWidth: true
                                                    from: dtCell.modelData.lo
                                                    to: dtCell.modelData.hi
                                                    stepSize: dtCell.modelData.step
                                                    activeColor: root.accentCol
                                                    needleColor: root.secondaryCol
                                                    tipHeading: dtCell.modelData.label
                                                    tip: dtCell.modelData.tip
                                                    Component.onCompleted: value = dynTempStrip.dtVal(dtCell.modelData.key, dtCell.modelData.def)
                                                    onMoved: dynTempStrip.queuePatch(dtCell.modelData.key, Number(value.toFixed(3)), false)
                                                    onPressedChanged: if (!pressed) dynTempStrip.queuePatch(dtCell.modelData.key, Number(value.toFixed(3)), true)
                                                    Connections {
                                                        target: engine
                                                        function onServerConfigChanged() {
                                                            if (!dtSl.pressed) {
                                                                var srvVal = dynTempStrip.dtVal(dtCell.modelData.key, dtCell.modelData.def)
                                                                if (Math.abs(dtSl.value - srvVal) > 0.002) dtSl.value = srvVal
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        OptionChip {
                                            label: qsTr("Answer only")
                                            active: dynTempStrip.dtBool("dyn_temp_answer_only", false)
                                            activeColor: root.secondaryCol
                                            tip: qsTr("Keep <think> uniformly warm at T think; apply entropy-varentropy cooling only during final answer")
                                            onClicked: engine.updateDynTempConfig({ dyn_temp_answer_only: !dynTempStrip.dtBool("dyn_temp_answer_only", false) }, false)
                                        }
                                        OptionChip {
                                            label: qsTr("Thermal kick")
                                            active: dynTempStrip.dtBool("thermal_kick", false)
                                            activeColor: root.accentCol
                                            tip: qsTr("Smooth repetition-pressure temperature ramp inside <think> to break reasoning loops")
                                            onClicked: engine.updateDynTempConfig({ thermal_kick: !dynTempStrip.dtBool("thermal_kick", false) }, false)
                                        }
                                        Text {
                                            visible: !root.supportsDynTemp
                                            text: qsTr("Entropy scaling: Qwen 4 / Inkling / DeepSeek (this model uses T max)")
                                            font.family: "monospace"; font.pixelSize: 10; color: "#f59e0b"
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Item { visible: root.supportsDynTemp; Layout.fillWidth: true }
                                        Rectangle {
                                            Layout.preferredHeight: 20; Layout.preferredWidth: dtRstLbl.implicitWidth + 10
                                            radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                            Text { id: dtRstLbl; anchors.centerIn: parent; text: qsTr("Reset"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: engine.updateDynTempConfig({ reset: true }, false)
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Compact Server API Endpoint Strip (Master :8010 + Pinned Legacy Port + Copy)
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 26
                            radius: 0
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
                                    radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                    Text { id: cpUrlTxt; anchors.centerIn: parent; text: qsTr("Copy URL"); font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: engine.copyToClipboard(engine.apiBaseUrl + "/v1", qsTr("API base URL"))
                                    }
                                }
                                Rectangle {
                                    Layout.preferredHeight: 18; Layout.preferredWidth: cpDecTxt.implicitWidth + 10
                                    radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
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
                                radius: 0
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
                                radius: 0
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
                                radius: 0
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
                                            font.family: "monospace"; font.pixelSize: 11; color: theme.crimson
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
                            implicitHeight: 22; implicitWidth: applyRelTxt.implicitWidth + 16; radius: 0
                            color: Qt.rgba(0.96, 0.62, 0.04, 0.24)
                            border.width: 1; border.color: theme.amber
                            Text {
                                id: applyRelTxt; anchors.centerIn: parent
                                text: qsTr("Apply & reload")
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.amber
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

                        // Recursive Loop Passes (Inkling & Choir live hot-swap!)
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
                                    onClicked: {
                                        if (Boolean(root.info.supports_loop_breath) && modelData === 3 &&
                                            Number(root.info.breath_len || 0) > 0) {
                                            engine.setLoopConfig(root.modelId, { loop_passes: 3, breath_len: 0, breath_beta: 0.0 })
                                        } else {
                                            engine.setLoopPasses(root.modelId, modelData)
                                        }
                                    }
                                }
                            }
                        }

                        // Macro-Breath Procrustes Re-Entry Controls (Inkling-2-Mini)
                        Row {
                            visible: Boolean(root.info.supports_loop_breath)
                            spacing: 4
                            readonly property bool breathOn: Number(root.info.breath_len || 0) > 0
                            readonly property int bMode: Number(root.info.breath_mode || 0)
                            readonly property double bBeta: Number(root.info.breath_beta || 0)
                            readonly property double bAlpha: Number(root.info.breath_alpha_id || 0)
                            readonly property int bRank: Number(root.info.breath_rank || 0)

                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "MACRO-BREATH"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            OptionChip {
                                label: parent.breathOn ? "×3 ON" : "×3 OFF"
                                activeColor: root.accentCol
                                active: parent.breathOn
                                onClicked: {
                                    if (parent.breathOn) {
                                        engine.setLoopConfig(root.modelId, { breath_len: 0, breath_beta: 0.0 })
                                    } else {
                                        var curP = Number(root.info.loop_passes || 3)
                                        var nextP = (curP >= 6 && curP % 3 === 0) ? curP : 6
                                        var nextBeta = parent.bBeta > 0.01 ? parent.bBeta : 0.30
                                        engine.setLoopConfig(root.modelId, {
                                            loop_passes: nextP,
                                            breath_len: 3,
                                            breath_beta: nextBeta,
                                            breath_mode: 0,
                                            breath_alpha_id: 0.0
                                        })
                                    }
                                }
                            }
                            OptionChip {
                                visible: parent.breathOn
                                label: parent.bMode === 0 ? "HALPERN" : "MANN"
                                activeColor: root.secondaryCol
                                active: parent.bMode === 0
                                onClicked: engine.setLoopConfig(root.modelId, { breath_mode: parent.bMode === 0 ? 1 : 0 })
                            }
                            Text {
                                visible: parent.breathOn
                                anchors.verticalCenter: parent.verticalCenter
                                text: "β"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: parent.breathOn ? [0.0, 0.25, 0.30, 0.50] : []
                                delegate: OptionChip {
                                    required property double modelData
                                    label: modelData.toFixed(2)
                                    activeColor: root.accentCol
                                    active: Math.abs(Number(root.info.breath_beta || 0) - modelData) < 0.015
                                    onClicked: engine.setLoopConfig(root.modelId, { breath_beta: modelData })
                                }
                            }
                            Text {
                                visible: parent.breathOn && parent.bRank > 0
                                anchors.verticalCenter: parent.verticalCenter
                                text: "α"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: (parent.breathOn && parent.bRank > 0) ? [0.0, 0.25, 1.0] : []
                                delegate: OptionChip {
                                    required property double modelData
                                    label: modelData.toFixed(2)
                                    activeColor: modelData >= 0.9 ? "#E11D48" : root.secondaryCol
                                    active: Math.abs(Number(root.info.breath_alpha_id || 0) - modelData) < 0.02
                                    onClicked: engine.setLoopConfig(root.modelId, { breath_alpha_id: modelData })
                                }
                            }
                        }

                        // Breath Bridge Calibration & Selection Row
                        Row {
                            visible: Boolean(root.info.supports_loop_breath)
                            spacing: 6
                            readonly property int bRank: Number(root.info.breath_rank || 0)
                            readonly property string bPath: String(root.info.breath_bridge_path || "")
                            readonly property string bName: bPath.length > 0 ? bPath.split("/").pop() : ""
                            readonly property bool loraMismatch: Boolean(root.info.breath_lora_mismatch)

                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "BRIDGE"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            OptionChip {
                                label: engine.loopBreathBusy
                                       ? "CALIBRATING…"
                                       : (parent.loraMismatch ? "RECALIBRATE (LoRA)" : "CALIBRATE (~10s)")
                                activeColor: parent.loraMismatch ? "#D97706" : root.accentCol
                                active: engine.loopBreathBusy || parent.loraMismatch
                                onClicked: {
                                    if (engine.loopBreathBusy) return
                                    var curP = Number(root.info.loop_passes || 3)
                                    var targetP = (curP >= 6 && curP % 3 === 0) ? curP : 6
                                    var curB = Number(root.info.breath_beta || 0)
                                    var targetB = curB > 0.01 ? curB : 0.30
                                    engine.calibrateLoopBreath(root.modelId, targetP, targetB, 256, false)
                                }
                            }
                            Repeater {
                                model: (root.info.available_breath_bridges && root.info.available_breath_bridges.length > 0)
                                       ? root.info.available_breath_bridges.slice(0, 4) : []
                                delegate: OptionChip {
                                    required property var modelData
                                    label: String(modelData.name || "").replace(".npz", "")
                                    activeColor: root.secondaryCol
                                    active: String(root.info.breath_bridge_path || "") === String(modelData.path || "")
                                    onClicked: {
                                        var curP = Number(root.info.loop_passes || 3)
                                        var nextP = (curP >= 6 && curP % 3 === 0) ? curP : 6
                                        var curB = Number(root.info.breath_beta || 0)
                                        var nextB = curB > 0.01 ? curB : 0.30
                                        engine.setLoopConfig(root.modelId, {
                                            loop_passes: nextP,
                                            breath_len: 3,
                                            breath_beta: nextB,
                                            breath_alpha_id: 0.0,
                                            breath_bridge_path: String(modelData.path || "")
                                        })
                                    }
                                }
                            }
                            OptionChip {
                                visible: parent.bRank > 0
                                label: "CLEAR"
                                activeColor: "#E11D48"
                                active: false
                                onClicked: engine.setLoopConfig(root.modelId, { clear_bridge: true })
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: parent.loraMismatch
                                      ? ("⚠ Bridge built for " + String(root.info.breath_bridge_lora_tag || "other") +
                                         ", active is " + String(root.info.breath_current_lora_tag || ""))
                                      : (parent.bRank > 0
                                         ? ("r=" + parent.bRank + (parent.bName.length > 0 ? (" · " + parent.bName) : " · inline"))
                                         : "No bridge (identity sphere blend)")
                                font.family: "monospace"; font.pixelSize: 10
                                color: parent.loraMismatch ? "#F59E0B" : theme.textMuted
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
                        StudioSlider {
                            id: liveLoraSlider
                            objectName: "loraScaleSlider_" + root.modelId
                            Layout.fillWidth: true
                            from: -2.0; to: 2.0; stepSize: 0.01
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
                                radius: 0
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
                                    radius: 0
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
                                radius: 0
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
                                radius: 0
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
                            font.family: "monospace"; font.pixelSize: 11; color: theme.amber
                            elide: Text.ElideRight
                        }
                        Item { Layout.fillWidth: true }
                        Row {
                            spacing: 6
                            Repeater {
                                model: [
                                    { k: qsTr("Tokens"),  v: pplHist.tokenCount + "/" + pplHist.maxTokens, col: theme.textPrimary },
                                    { k: qsTr("Mean"), v: pplHist.tokenCount > 0 ? pplHist.meanPpl.toFixed(2) : "—", col: root.secondaryCol },
                                    { k: qsTr("Max"),  v: pplHist.tokenCount > 0 ? pplHist.maxPpl.toFixed(1) : "—", col: pplHist.maxPpl > 6.0 ? theme.crimson : theme.textPrimary },
                                    { k: qsTr("Last"), v: pplHist.tokenCount > 0 ? pplHist.lastPpl.toFixed(2) : "—", col: theme.textMuted }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: pChip.implicitWidth + 12
                                    radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                            radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                        bgColor: theme.well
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
                            OptionChip {
                                visible: root.probeTab === 0
                                label: qsTr("Dyn T")
                                active: engine.dynTemp
                                activeColor: root.accentCol
                                tip: qsTr("Entropy-Varentropy Dynamic Temperature — overrides API temperature when enabled")
                                onClicked: engine.dynTemp = !engine.dynTemp
                            }
                            Text {
                                visible: root.probeTab === 0 && !engine.dynTemp
                                text: qsTr("T %1").arg(tempSlider.value.toFixed(2))
                                font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted
                            }
                            StudioSlider {
                                visible: root.probeTab === 0 && !engine.dynTemp
                                id: tempSlider; Layout.preferredWidth: 68; from: 0.0; to: 1.5; value: 0.7
                            }
                            Text {
                                visible: root.probeTab === 0 && engine.dynTemp
                                text: qsTr("DYN %1–%2")
                                        .arg(dynTempStrip.dtVal("dyn_temp_min", 0.15).toFixed(2))
                                        .arg(dynTempStrip.dtVal("temperature", 0.70).toFixed(2))
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.accentCol
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.dynTempOpen = !root.dynTempOpen
                                }
                            }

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
                                        height: 20; width: dkLbl.implicitWidth + 10; radius: 0
                                        color: sel ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                                        border.width: 1; border.color: sel ? root.secondaryCol : root.borderCol
                                        Text { id: dkLbl; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 10; font.bold: sel; color: sel ? theme.textPrimary : theme.textMuted }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.decisionKind = modelData.k }
                                    }
                                }
                                Rectangle {
                                    height: 20; width: pmiLbl.implicitWidth + 10; radius: 0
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
                                elide: Text.ElideRight; Layout.maximumWidth: 280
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
                                    radius: 0; clip: true
                                    color: root.cellCol; border.width: 1; border.color: promptInput.activeFocus ? root.accentCol : root.borderCol
                                    TextInput {
                                        id: promptInput
                                        anchors.fill: parent; anchors.margins: 6
                                        clip: true
                                        text: "Briefly explain how orthogonal Procrustes aligns concept manifolds across models."
                                        font.pixelSize: 13; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onAccepted: if (!engine.chatBusy) engine.sendChat(root.modelId, "", promptInput.text, root.chatThinkEnabled ? 4096 : 2048, tempSlider.value, root.chatThinkEnabled)
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 72; Layout.preferredHeight: 32
                                    radius: 0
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
                                            else engine.sendChat(root.modelId, "", promptInput.text, root.chatThinkEnabled ? 4096 : 2048, tempSlider.value, root.chatThinkEnabled)
                                        }
                                    }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 54; Layout.preferredHeight: 32
                                    radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Text { anchors.centerIn: parent; text: qsTr("Clear"); font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: engine.clearChat() }
                                }
                            }

                            // Merged single reasoning + response output block (explicit Flickable contentHeight so long outputs always scroll to the very bottom)
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                radius: 0; clip: true
                                color: root.cellCol; border.width: 1; border.color: root.borderCol

                                Flickable {
                                    id: chatOutScroll
                                    anchors.fill: parent; anchors.margins: 8
                                    clip: true
                                    boundsBehavior: Flickable.StopAtBounds
                                    flickableDirection: Flickable.VerticalFlick
                                    contentWidth: width
                                    contentHeight: chatOutCol.implicitHeight + 16
                                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                                    Column {
                                        id: chatOutCol
                                        width: Math.max(0, chatOutScroll.width - 14)
                                        spacing: 8

                                        Rectangle {
                                            visible: engine.chatReasoning.length > 0
                                            width: parent.width
                                            height: chatReasoningColumn.implicitHeight + 14
                                            radius: 0; clip: true
                                            color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                            border.width: 1
                                            border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                            Column {
                                                id: chatReasoningColumn
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                anchors.margins: 7; spacing: 3
                                                Text {
                                                    text: qsTr("Reasoning")
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                    color: root.secondaryCol
                                                }
                                                TextEdit {
                                                    objectName: "chatReasoning_" + root.modelId
                                                    width: parent.width
                                                    readOnly: true; selectByMouse: true
                                                    wrapMode: TextEdit.Wrap
                                                    text: engine.chatReasoning
                                                    font.family: "monospace"; font.pixelSize: 12
                                                    color: theme.textMuted
                                                }
                                            }
                                        }

                                        TextEdit {
                                            width: parent.width
                                            readOnly: true; selectByMouse: true
                                            wrapMode: TextEdit.Wrap
                                            text: engine.chatContent.length > 0
                                                  ? engine.chatContent
                                                  : (engine.chatReasoning.length > 0
                                                     ? (engine.chatBusy
                                                        ? qsTr("Generating the response…")
                                                        : qsTr("Stopped during reasoning (token limit reached — retry or disable Think)."))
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
                                radius: 0; color: root.cellCol; border.width: 1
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
                                    radius: 0; color: root.cellCol; border.width: 1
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
                                    radius: 0; color: engine.decisionBusy ? "#92400E" : root.accentCol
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
                                radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                                radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol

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
                                                font.pixelSize: 14; font.bold: true; color: theme.emerald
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
                                                    Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 0; color: root.panelCol
                                                    Rectangle {
                                                        width: Math.max(2, parent.width * Math.min(1.0, Math.max(0.0, modelData.prob)))
                                                        height: parent.height; radius: 0; color: root.accentCol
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
                                width: 8; height: 8; radius: 0
                                color: root.liveIsStreaming ? theme.emerald : (engine.liveRunId > 0 ? root.secondaryCol : theme.textMuted)
                            }
                            Text {
                                text: qsTr("Live output")
                                font.pixelSize: 16; font.weight: Font.DemiBold; color: theme.textPrimary
                            }
                            Rectangle {
                                visible: engine.liveRunId > 0
                                height: 18; width: liveBadgeTxt.implicitWidth + 10
                                radius: 0
                                color: root.liveIsStreaming ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, theme.lightMode ? 0.14 : 0.20) : root.cellCol
                                border.width: 1
                                border.color: root.liveIsStreaming ? theme.emerald : root.borderCol
                                Text {
                                    id: liveBadgeTxt; anchors.centerIn: parent
                                    text: root.liveIsStreaming ? qsTr("Streaming") : qsTr("Run #%1").arg(engine.liveRunId)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: root.liveIsStreaming ? theme.emerald : theme.textMuted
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

                        // Compact Prompt & Endpoint Banner (single-line collapsed + clipped so multi-line prompts never overflow)
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 32
                            radius: 0; clip: true
                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                Text {
                                    text: engine.liveEndpoint.length > 0 ? engine.liveEndpoint : "/v1/live/snapshot"
                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol
                                    maximumLineCount: 1
                                }
                                Rectangle { width: 1; height: 14; color: root.borderCol }
                                Text {
                                    Layout.fillWidth: true
                                    Layout.fillHeight: true
                                    verticalAlignment: Text.AlignVCenter
                                    maximumLineCount: 1
                                    text: engine.livePromptPreview.length > 0
                                          ? engine.livePromptPreview.replace(/\s+/g, " ").trim()
                                          : qsTr("Listening for live completions across Studio, Hermes, and local API clients…")
                                    font.family: "monospace"; font.pixelSize: 11
                                    color: engine.livePromptPreview.length > 0 ? theme.textPrimary : theme.textMuted
                                    elide: Text.ElideRight
                                }
                            }
                        }

                        // Merged Live Server Reasoning + Output Stream (explicit Flickable contentHeight)
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: 0; clip: true
                            color: root.cellCol; border.width: 1; border.color: root.borderCol

                            Flickable {
                                id: liveOutScroll
                                anchors.fill: parent; anchors.margins: 8
                                clip: true
                                boundsBehavior: Flickable.StopAtBounds
                                flickableDirection: Flickable.VerticalFlick
                                contentWidth: width
                                contentHeight: liveOutCol.implicitHeight + 16
                                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                                Column {
                                    id: liveOutCol
                                    width: Math.max(0, liveOutScroll.width - 14)
                                    spacing: 8

                                    Rectangle {
                                        visible: engine.liveReasoning.length > 0
                                        width: parent.width
                                        objectName: "liveReasoningBox_" + root.modelId
                                        height: liveReasoningColumn.implicitHeight + 14
                                        radius: 0; clip: true
                                        color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.08)
                                        border.width: 1
                                        border.color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)

                                        Column {
                                            id: liveReasoningColumn
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                            anchors.margins: 7; spacing: 3
                                            Text {
                                                text: qsTr("Reasoning")
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: root.secondaryCol
                                            }
                                            TextEdit {
                                                objectName: "liveReasoning_" + root.modelId
                                                width: parent.width
                                                readOnly: true; selectByMouse: true
                                                wrapMode: TextEdit.Wrap
                                                text: engine.liveReasoning
                                                font.family: "monospace"; font.pixelSize: 12
                                                color: theme.textMuted
                                            }
                                        }
                                    }

                                    TextEdit {
                                        width: parent.width
                                        readOnly: true; selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        objectName: "liveAnswer_" + root.modelId
                                        text: engine.liveContent.length > 0
                                              ? engine.liveContent
                                              : (engine.liveReasoning.length > 0
                                                 ? (root.liveIsStreaming
                                                    ? qsTr("Generating the response…")
                                                    : qsTr("Reasoning ended without final answer (token limit reached)."))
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

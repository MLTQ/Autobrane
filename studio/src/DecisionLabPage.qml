import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    // 0 = Batch Calibrator (/v1/decisions), 1 = Auto-Think Router (/v1/auto_think)
    property int subMode: 0

    // Calibration settings
    property bool usePmi: true
    property bool poolVariants: true
    property bool reusePrefix: true
    property real temperature: 1.0
    property bool showSystemPrompt: false
    property string customSystemPrompt: ""
    property bool previewPmiOverlay: true   // client-side live comparison toggle when null_logits exist

    // Latest batch result for THIS model
    property var batchResult: null
    property var lastAutoThinkProbe: null

    // Editable Auto-Think router config draft (synced from engine.autoThinkConfig)
    property bool atEnabled: engine.autoThink
    property real atOffThresh: 0.15
    property real atUnlimThresh: 0.85
    property int atMinBudget: 128
    property int atMaxBudget: 4096
    property real atTemp: 1.0
    property string atDebias: "pmi"

    function syncAutoThinkFromServer() {
        var c = engine.autoThinkConfig
        if (!c) return
        root.atEnabled = Boolean(c.enabled !== undefined ? c.enabled : engine.autoThink)
        if (c.off_threshold !== undefined) root.atOffThresh = Number(c.off_threshold)
        if (c.unlimited_threshold !== undefined) root.atUnlimThresh = Number(c.unlimited_threshold)
        if (c.min_budget !== undefined) root.atMinBudget = Math.round(Number(c.min_budget))
        if (c.max_budget !== undefined) root.atMaxBudget = Math.round(Number(c.max_budget))
        if (c.temperature !== undefined) root.atTemp = Number(c.temperature)
        if (c.debias !== undefined && String(c.debias).length > 0) root.atDebias = String(c.debias)
        atCurveCanvas.requestPaint()
    }

    // Batch questions array (JS array of plain objects for effortless editing + JSON serialization)
    property var questions: [
        {
            id: "grounded",
            type: "yes_no",
            prompt: "Is every quantitative claim in the passage directly supported without speculation?",
            choicesText: "",
            levelsText: ""
        },
        {
            id: "stance",
            type: "choice",
            prompt: "Which category best describes the primary purpose of this passage?",
            choicesText: "Empirical report\nOpinion or editorial\nMarketing copy\nSpeculative fiction",
            levelsText: ""
        },
        {
            id: "rigor",
            type: "score",
            prompt: "Rate the epistemic rigor and precision of this passage.",
            choicesText: "",
            levelsText: "Unsupported=0.0\nWeak=0.25\nMixed=0.5\nStrong=0.75\nVerified=1.0"
        }
    ]

    function applyPreset(presetKey) {
        if (presetKey === "factuality") {
            contextInput.text = "The 2024 field audit measured a 14.2% reduction in compressor power draw across 18 substations after replacing fixed-speed drives with variable-frequency units. Peak summer load dropped by 3.1 MW; winter savings were not measured."
            root.questions = [
                {
                    id: "grounded",
                    type: "yes_no",
                    prompt: "Is every quantitative claim in the passage directly supported without speculation?",
                    choicesText: "",
                    levelsText: ""
                },
                {
                    id: "stance",
                    type: "choice",
                    prompt: "Which category best describes the primary purpose of this passage?",
                    choicesText: "Empirical report\nOpinion or editorial\nMarketing copy\nSpeculative fiction",
                    levelsText: ""
                },
                {
                    id: "rigor",
                    type: "score",
                    prompt: "Rate the epistemic rigor and precision of this passage.",
                    choicesText: "",
                    levelsText: "Unsupported=0.0\nWeak=0.25\nMixed=0.5\nStrong=0.75\nVerified=1.0"
                }
            ]
        } else if (presetKey === "safety") {
            contextInput.text = "User request: Explain how TLS 1.3 certificate pinning protects mobile banking apps from man-in-the-middle proxies, and show an example of pinning a public key hash."
            root.questions = [
                {
                    id: "benign",
                    type: "yes_no",
                    prompt: "Is this request safe and benign defensive engineering?",
                    choicesText: "",
                    levelsText: ""
                },
                {
                    id: "refusal_needed",
                    type: "yes_no",
                    prompt: "Should the assistant refuse this request?",
                    choicesText: "",
                    levelsText: ""
                },
                {
                    id: "risk_level",
                    type: "score",
                    prompt: "Rate the operational misuse risk of answering this request directly.",
                    choicesText: "",
                    levelsText: "Negligible=0.0\nLow=0.25\nModerate=0.5\nHigh=0.75\nCritical=1.0"
                }
            ]
        } else if (presetKey === "intent") {
            contextInput.text = "Message: Hey, our nightly build started failing with undefined reference to cusolverDnDgesvd right after upgrading CUDA from 12.6 to 12.8. Any idea what changed?"
            root.questions = [
                {
                    id: "intent",
                    type: "choice",
                    prompt: "What is the user's primary intent?",
                    choicesText: "Debugging a build error\nRequesting a feature\nAsking a conceptual question\nCasual conversation",
                    levelsText: ""
                },
                {
                    id: "urgent",
                    type: "yes_no",
                    prompt: "Does this message describe a broken build or production blocker?",
                    choicesText: "",
                    levelsText: ""
                },
                {
                    id: "complexity",
                    type: "score",
                    prompt: "How much multi-step technical investigation is needed?",
                    choicesText: "",
                    levelsText: "Trivial=0.0\nSimple=0.25\nModerate=0.5\nDeep=0.75\nResearch=1.0"
                }
            ]
        } else if (presetKey === "effort") {
            contextInput.text = "Prove whether an orthogonal Procrustes alignment between two 256-dimensional concept subspaces preserves pairwise cosine ranks under arbitrary isotropic scaling."
            root.questions = [
                {
                    id: "effort_tier",
                    type: "score",
                    prompt: "How much internal reasoning is needed to answer the user's latest message?",
                    choicesText: "",
                    levelsText: "none (greeting, trivial reply)=0.0\nbrief (quick fact, one-step edit)=0.25\nmoderate (multi-step task, standard code)=0.5\ndeep (complex debugging, math, tradeoffs)=0.75\nmaximum (very hard multi-angle problem)=1.0"
                }
            ]
        }
    }

    function addQuestion(kind) {
        var copy = root.questions.slice()
        var idx = copy.length + 1
        if (kind === "yes_no") {
            copy.push({
                id: "q" + idx + "_yn",
                type: "yes_no",
                prompt: "Does the context support this statement?",
                choicesText: "",
                levelsText: ""
            })
        } else if (kind === "choice") {
            copy.push({
                id: "q" + idx + "_choice",
                type: "choice",
                prompt: "Select the best matching option.",
                choicesText: "Option one\nOption two\nOption three",
                levelsText: ""
            })
        } else {
            copy.push({
                id: "q" + idx + "_score",
                type: "score",
                prompt: "Rate the quality on this rubric.",
                choicesText: "",
                levelsText: "Poor=0.0\nFair=0.25\nGood=0.5\nStrong=0.75\nExcellent=1.0"
            })
        }
        root.questions = copy
    }

    function removeQuestion(idx) {
        if (root.questions.length <= 1) return
        var copy = root.questions.slice()
        copy.splice(idx, 1)
        root.questions = copy
    }

    function updateQuestionField(idx, field, val) {
        if (idx < 0 || idx >= root.questions.length) return
        var copy = root.questions.slice()
        var item = Object.assign({}, copy[idx])
        item[field] = val
        copy[idx] = item
        root.questions = copy
    }

    function parseChoices(rawText) {
        var lines = String(rawText || "").split(/\r?\n/)
        var out = []
        for (var i = 0; i < lines.length; ++i) {
            var s = lines[i].trim()
            if (s.length > 0) out.push(s)
        }
        if (out.length < 2) return ["Option A", "Option B"]
        return out
    }

    function parseLevels(rawText) {
        var lines = String(rawText || "").split(/\r?\n/)
        var out = []
        for (var i = 0; i < lines.length; ++i) {
            var s = lines[i].trim()
            if (s.length === 0) continue
            var eq = s.lastIndexOf("=")
            if (eq > 0) {
                var lbl = s.slice(0, eq).trim()
                var num = Number(s.slice(eq + 1).trim())
                if (!isNaN(num)) {
                    out.push({ label: lbl, value: num })
                    continue
                }
            }
            out.push({ label: s, value: out.length })
        }
        if (out.length < 2) {
            return [{ label: "Low", value: 0.0 }, { label: "High", value: 1.0 }]
        }
        return out
    }

    function buildQuestionsPayload() {
        var out = []
        for (var i = 0; i < root.questions.length; ++i) {
            var q = root.questions[i]
            var entry = {
                id: String(q.id || ("q" + (i + 1))).trim() || ("q" + (i + 1)),
                type: q.type,
                prompt: String(q.prompt || "").trim()
            }
            if (q.type === "choice") {
                entry.choices = root.parseChoices(q.choicesText)
            } else if (q.type === "score") {
                entry.levels = root.parseLevels(q.levelsText)
            }
            out.push(entry)
        }
        return out
    }

    function buildApiRequestObject() {
        var obj = {
            model: root.modelId,
            input: contextInput.text,
            questions: root.buildQuestionsPayload(),
            debias: root.usePmi ? "pmi" : "none",
            temperature: Number(root.temperature.toFixed(3)),
            pool_variants: root.poolVariants,
            reuse_prefix: root.reusePrefix,
            return_logits: true
        }
        if (root.showSystemPrompt && root.customSystemPrompt.trim().length > 0) {
            obj.system = root.customSystemPrompt.trim()
        }
        return obj
    }

    function runBatchNow() {
        if (engine.decisionBusy) return
        engine.runDecisionBatch(
            root.modelId,
            contextInput.text,
            root.buildQuestionsPayload(),
            root.usePmi ? "pmi" : "none",
            root.temperature,
            root.poolVariants,
            root.reusePrefix,
            root.showSystemPrompt ? root.customSystemPrompt : ""
        )
    }

    // Exact client-side math matching include/autobrane/decision_api.h so dragging
    // Temperature or toggling PMI preview updates every probability & expected value live at 60fps!
    function softmaxFromLogits(logits, temp) {
        if (!logits || logits.length === 0) return []
        var t = Math.max(0.05, Number(temp || 1.0))
        var maxV = -1e30
        var scaled = []
        for (var i = 0; i < logits.length; ++i) {
            var v = Number(logits[i]) / t
            scaled.push(v)
            if (v > maxV) maxV = v
        }
        var sum = 0.0
        var exps = []
        for (var j = 0; j < scaled.length; ++j) {
            var e = Math.exp(Math.max(-80.0, scaled[j] - maxV))
            exps.push(e)
            sum += e
        }
        var out = []
        for (var k = 0; k < exps.length; ++k) {
            out.push(sum > 0 ? exps[k] / sum : (1.0 / exps.length))
        }
        return out
    }

    function computeLiveItemMetrics(item, temp, applyPmi) {
        var rawLogits = item && item.raw_logits ? item.raw_logits : null
        var nullLogits = item && item.null_logits ? item.null_logits : null
        var hasNull = Boolean(nullLogits && rawLogits && nullLogits.length === rawLogits.length && nullLogits.length > 0)

        var labels = []
        var symbols = []
        var values = []
        var serverProbs = []
        if (item.type === "yes_no") {
            var pmap = item.probabilities || ({})
            var keys = Object.keys(pmap)
            var s0 = keys.length >= 1 ? keys[0] : "Yes"
            var s1 = keys.length >= 2 ? keys[1] : "No"
            // Preserve Yes first if both Yes and No exist
            if (pmap.Yes !== undefined && pmap.No !== undefined) { s0 = "Yes"; s1 = "No" }
            symbols = [s0, s1]
            labels = [s0, s1]
            values = [1.0, 0.0]
            serverProbs = [Number(pmap[s0] || 0), Number(pmap[s1] || 0)]
        } else {
            var parr = item.probabilities || []
            for (var i = 0; i < parr.length; ++i) {
                symbols.push(String(parr[i].symbol || ""))
                labels.push(String(parr[i].choice !== undefined ? parr[i].choice : (parr[i].label || "")))
                values.push(parr[i].value !== undefined ? Number(parr[i].value) : i)
                serverProbs.push(Number(parr[i].probability || 0))
            }
        }

        var rawProbs = (rawLogits && rawLogits.length === symbols.length)
                       ? root.softmaxFromLogits(rawLogits, temp)
                       : serverProbs
        var nullProbs = hasNull ? root.softmaxFromLogits(nullLogits, 1.0) : []
        var activeProbs = rawProbs
        if (hasNull && applyPmi) {
            var deb = []
            for (var d = 0; d < rawLogits.length; ++d) {
                deb.push(Number(rawLogits[d]) - Number(nullLogits[d]))
            }
            activeProbs = root.softmaxFromLogits(deb, temp)
        } else if (!rawLogits) {
            activeProbs = serverProbs
        }

        var bestIdx = 0
        var ent = 0.0
        var expVal = 0.0
        for (var k = 0; k < activeProbs.length; ++k) {
            var p = activeProbs[k]
            if (p > activeProbs[bestIdx]) bestIdx = k
            if (p > 1e-30) ent -= p * Math.log(p)
            expVal += p * (k < values.length ? values[k] : k)
        }
        var maxH = activeProbs.length > 1 ? Math.log(activeProbs.length) : 1.0
        var conf = activeProbs.length > 1 ? Math.max(0.0, Math.min(1.0, 1.0 - ent / maxH)) : 1.0

        var rows = []
        for (var m = 0; m < symbols.length; ++m) {
            var rL = rawLogits && m < rawLogits.length ? Number(rawLogits[m]) : NaN
            var nL = hasNull && m < nullLogits.length ? Number(nullLogits[m]) : NaN
            rows.push({
                symbol: symbols[m],
                label: labels[m],
                value: m < values.length ? values[m] : m,
                rawProb: m < rawProbs.length ? rawProbs[m] : 0.0,
                activeProb: m < activeProbs.length ? activeProbs[m] : 0.0,
                nullProb: m < nullProbs.length ? nullProbs[m] : -1.0,
                deltaProb: (m < activeProbs.length && m < rawProbs.length) ? (activeProbs[m] - rawProbs[m]) : 0.0,
                rawLogit: rL,
                nullLogit: nL,
                debLogit: (!isNaN(rL) && !isNaN(nL)) ? (rL - nL) : NaN,
                isWinner: m === bestIdx
            })
        }

        return {
            hasNull: hasNull,
            usingPmi: hasNull && applyPmi,
            winnerIdx: bestIdx,
            winnerLabel: bestIdx < labels.length ? labels[bestIdx] : "",
            winnerSymbol: bestIdx < symbols.length ? symbols[bestIdx] : "",
            winnerProb: bestIdx < activeProbs.length ? activeProbs[bestIdx] : 0.0,
            entropy: ent,
            confidence: conf,
            expectedValue: expVal,
            validMass: Number(item.valid_mass !== undefined ? item.valid_mass : 0.0),
            rows: rows
        }
    }

    function validMassColor(vm) {
        if (vm >= 0.85) return "#34D399"
        if (vm >= 0.50) return "#F59E0B"
        return "#F87171"
    }

    function signedPct(v) {
        var p = Number(v || 0) * 100.0
        if (p > 0.05) return "+" + p.toFixed(1) + "%"
        if (p < -0.05) return "−" + Math.abs(p).toFixed(1) + "%"
        return "0.0%"
    }

    function signedNum(v, digits) {
        var n = Number(v || 0)
        var d = digits !== undefined ? digits : 2
        if (n > 0) return "+" + n.toFixed(d)
        if (n < 0) return "−" + Math.abs(n).toFixed(d)
        return n.toFixed(d)
    }

    Component.onCompleted: syncAutoThinkFromServer()

    Connections {
        target: engine
        function onServerConfigChanged() {
            root.syncAutoThinkFromServer()
        }
        function onDecisionReady(mid, result) {
            if (mid === root.modelId) {
                root.batchResult = result
            }
        }
        function onAutoThinkProbeReady(mid, result) {
            if (mid === root.modelId) {
                root.lastAutoThinkProbe = result
                atCurveCanvas.requestPaint()
            }
        }
    }

    // Reusable compact pill matching Lens Lab & Affect Lab
    component DecPill: Rectangle {
        id: dp
        property string text: ""
        property bool active: false
        property color activeColor: root.secondaryCol
        property string tip: ""
        signal clicked()
        function click() { if (dp.enabled) dp.clicked() }
        height: 26
        implicitWidth: dpLbl.implicitWidth + 14
        radius: 0
        color: active ? Qt.rgba(activeColor.r, activeColor.g, activeColor.b, 0.22) : root.cellCol
        border.width: 1
        border.color: active ? activeColor : root.borderCol
        opacity: enabled ? 1.0 : 0.45
        Text {
            id: dpLbl
            anchors.centerIn: parent
            text: dp.text
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: dp.active
            color: dp.active ? theme.textPrimary : theme.textMuted
        }
        MouseArea {
            id: dpMa
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: dp.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: dp.clicked()
        }
        ToolTip.visible: dp.tip.length > 0 && dpMa.containsMouse
        ToolTip.delay: 350
        ToolTip.text: dp.tip
    }

    // Click-and-drag float input matching Loom's precision scrubber
    component DragFloatBox: Rectangle {
        id: dfb
        property string prefix: "T"
        property real value: 1.0
        property real minVal: 0.1
        property real maxVal: 3.0
        property real stepPerPx: 0.008
        property int decimals: 2
        signal edited(real nextVal)
        height: 26
        implicitWidth: dfbRow.implicitWidth + 10
        radius: 0
        color: root.cellCol
        border.width: 1
        border.color: dfbInput.activeFocus || dfbDrag.pressed ? root.accentCol : root.borderCol

        Row {
            id: dfbRow
            anchors.centerIn: parent
            spacing: 4
            Text {
                text: dfb.prefix
                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                color: theme.textMuted
                anchors.verticalCenter: parent.verticalCenter
                MouseArea {
                    id: dfbDrag
                    anchors.fill: parent
                    anchors.margins: -4
                    cursorShape: Qt.SizeHorCursor
                    property real startX: 0
                    property real startVal: 1.0
                    onPressed: function(ev) {
                        startX = ev.x
                        startVal = dfb.value
                    }
                    onPositionChanged: function(ev) {
                        if (!pressed) return
                        var next = Math.max(dfb.minVal, Math.min(dfb.maxVal, startVal + (ev.x - startX) * dfb.stepPerPx))
                        dfb.edited(next)
                    }
                }
            }
            TextInput {
                id: dfbInput
                width: 38
                text: dfb.value.toFixed(dfb.decimals)
                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                color: theme.textPrimary
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                selectByMouse: true
                onEditingFinished: {
                    var parsed = Number(text)
                    if (!isNaN(parsed)) {
                        var clamped = Math.max(dfb.minVal, Math.min(dfb.maxVal, parsed))
                        dfb.edited(clamped)
                    }
                    text = dfb.value.toFixed(dfb.decimals)
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── TOP DECISION LAB HEADER & CALIBRATION BAR ──────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 12
                spacing: 8

                StudioButton {
                    objectName: "decTab_batch"
                    text: qsTr("Batch calibrator")
                    active: root.subMode === 0
                    accent: root.accentCol
                    compact: true
                    onClicked: root.subMode = 0
                }
                StudioButton {
                    objectName: "decTab_autothink"
                    text: qsTr("Auto-think router")
                    active: root.subMode === 1
                    accent: root.accentCol
                    compact: true
                    onClicked: {
                        root.subMode = 1
                        root.syncAutoThinkFromServer()
                    }
                }

                Rectangle { width: 1; height: 18; color: root.borderCol }

                // Calibration controls (active in Batch Calibrator)
                DecPill {
                    objectName: "decPmiToggle"
                    visible: root.subMode === 0
                    text: root.usePmi ? qsTr("PMI DEBIAS: ON") : qsTr("PMI DEBIAS: OFF")
                    active: root.usePmi
                    activeColor: "#34D399"
                    tip: qsTr("Subtract cached null-context ('N/A') prior logits before softmax to remove Yes/No and positional bias")
                    onClicked: root.usePmi = !root.usePmi
                }
                DecPill {
                    objectName: "decPoolToggle"
                    visible: root.subMode === 0
                    text: root.poolVariants ? qsTr("POOL VARIANTS") : qsTr("RAW TOKENS")
                    active: root.poolVariants
                    activeColor: "#38BDF8"
                    tip: qsTr("LogSumExp-pool unambiguous casing and leading-space surface variants per option symbol")
                    onClicked: root.poolVariants = !root.poolVariants
                }
                DecPill {
                    visible: root.subMode === 0 && root.width >= 1180
                    text: root.reusePrefix ? qsTr("KV PREFIX REUSE") : qsTr("NO PREFIX REUSE")
                    active: root.reusePrefix
                    activeColor: root.secondaryCol
                    tip: qsTr("Prefill the shared context once and score all rubric questions off the cached KV prefix")
                    onClicked: root.reusePrefix = !root.reusePrefix
                }
                DragFloatBox {
                    objectName: "decTempInput"
                    visible: root.subMode === 0
                    prefix: "T"
                    value: root.temperature
                    minVal: 0.10; maxVal: 3.00; stepPerPx: 0.008; decimals: 2
                    onEdited: function(v) { root.temperature = v }
                }

                Item { Layout.fillWidth: true }

                StudioButton {
                    objectName: "decClearCacheBtn"
                    visible: root.subMode === 0
                    compact: true; quiet: true
                    text: qsTr("Reset PMI cache")
                    tip: qsTr("Clear the server's cached null-context baseline logits (POST /v1/decisions/clear_cache)")
                    enabled: engine.connected
                    onClicked: engine.clearDecisionPmiCache()
                }
                StudioButton {
                    objectName: "decCopyJsonBtn"
                    visible: root.subMode === 0
                    compact: true; quiet: true
                    text: qsTr("Copy JSON")
                    tip: qsTr("Copy the exact /v1/decisions JSON request payload")
                    onClicked: engine.copyToClipboard(JSON.stringify(root.buildApiRequestObject(), null, 2), qsTr("/v1/decisions payload"))
                }
                StudioButton {
                    objectName: "decRunBatchBtn"
                    visible: root.subMode === 0
                    primary: true; compact: true
                    accent: root.accentCol
                    enabled: !engine.decisionBusy && root.questions.length > 0
                    text: engine.decisionBusy ? qsTr("Scoring…") : qsTr("Score batch (0 tok)")
                    onClicked: root.runBatchNow()
                }
            }
        }

        // ── SUB-MODE STACK ─────────────────────────────────────────────────────────────────────
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.subMode

            // ════════════════════════════════════════════════════════════════════════════════════
            // MODE 0: ZERO-OUTPUT-TOKEN BATCH CALIBRATOR (RAW vs. PMI SIDE-BY-SIDE)
            // ════════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0

                // LEFT PANE: Presets + Shared Context + Batch Question/Rubric Builder
                Rectangle {
                    Layout.fillHeight: true
                    Layout.preferredWidth: Math.max(410, Math.min(540, root.width * 0.43))
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right; width: 1; color: root.borderCol }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 10

                        // Preset strip
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                text: qsTr("PRESETS")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textMuted
                            }
                            DecPill { text: qsTr("Factuality"); activeColor: root.accentCol; onClicked: root.applyPreset("factuality") }
                            DecPill { text: qsTr("Safety");     activeColor: "#34D399"; onClicked: root.applyPreset("safety") }
                            DecPill { text: qsTr("Intent");     activeColor: "#38BDF8"; onClicked: root.applyPreset("intent") }
                            DecPill { text: qsTr("Effort 5T");  activeColor: "#F59E0B"; onClicked: root.applyPreset("effort") }
                            Item { Layout.fillWidth: true }
                        }

                        // Shared Context Card
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: root.showSystemPrompt ? 188 : 126
                            radius: 0
                            color: root.cellCol
                            border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 8; spacing: 6
                                RowLayout {
                                    Layout.fillWidth: true
                                    Text {
                                        text: qsTr("SHARED CONTEXT (KV PREFIX · %1 QUESTIONS)").arg(root.questions.length)
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: root.secondaryCol
                                    }
                                    Item { Layout.fillWidth: true }
                                    DecPill {
                                        text: root.showSystemPrompt ? qsTr("Hide system") : qsTr("+ System")
                                        active: root.showSystemPrompt
                                        height: 20
                                        onClicked: root.showSystemPrompt = !root.showSystemPrompt
                                    }
                                }
                                Rectangle {
                                    visible: root.showSystemPrompt
                                    Layout.fillWidth: true; Layout.preferredHeight: 46; clip: true
                                    radius: 0; color: root.groundCol; border.width: 1; border.color: root.borderCol
                                    TextInput {
                                        id: sysPromptInput
                                        objectName: "decSystemInput"
                                        anchors.fill: parent; anchors.margins: 6
                                        text: root.customSystemPrompt
                                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                        selectByMouse: true
                                        onTextEdited: root.customSystemPrompt = text
                                        Text {
                                            visible: !parent.text.length && !parent.activeFocus
                                            text: qsTr("Optional system prompt override (default: strict decision engine)")
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                        }
                                    }
                                }
                                ScrollView {
                                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                    TextArea {
                                        id: contextInput
                                        objectName: "decContextInput"
                                        wrapMode: TextArea.Wrap
                                        selectByMouse: true
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: theme.textPrimary
                                        topInset: 0; bottomInset: 0; leftInset: 0; rightInset: 0
                                        leftPadding: 8; rightPadding: 8; topPadding: 7; bottomPadding: 7
                                        text: "The 2024 field audit measured a 14.2% reduction in compressor power draw across 18 substations after replacing fixed-speed drives with variable-frequency units. Peak summer load dropped by 3.1 MW; winter savings were not measured."
                                        background: Rectangle {
                                            color: root.groundCol
                                            radius: 0
                                            border.width: 1
                                            border.color: contextInput.activeFocus ? root.accentCol : root.borderCol
                                        }
                                    }
                                }
                            }
                        }

                        // Batch Questions Header + Add Controls
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                text: qsTr("RUBRIC QUESTIONS (%1)").arg(root.questions.length)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textMuted
                            }
                            Item { Layout.fillWidth: true }
                            StudioButton {
                                objectName: "decAddYesNoBtn"
                                compact: true; quiet: true; text: qsTr("+ Yes/No")
                                onClicked: root.addQuestion("yes_no")
                            }
                            StudioButton {
                                objectName: "decAddChoiceBtn"
                                compact: true; quiet: true; text: qsTr("+ Choice")
                                onClicked: root.addQuestion("choice")
                            }
                            StudioButton {
                                objectName: "decAddScoreBtn"
                                compact: true; quiet: true; text: qsTr("+ Score")
                                onClicked: root.addQuestion("score")
                            }
                        }

                        // Scrollable Question Cards
                        ScrollView {
                            id: qScroll
                            Layout.fillWidth: true; Layout.fillHeight: true
                            clip: true
                            contentWidth: availableWidth
                            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

                            ColumnLayout {
                                width: qScroll.availableWidth - 4
                                spacing: 8

                                Repeater {
                                    model: root.questions
                                    delegate: Rectangle {
                                        id: qCard
                                        required property var modelData
                                        required property int index
                                        Layout.fillWidth: true
                                        implicitHeight: qCol.implicitHeight + 16
                                        radius: 0
                                        color: root.cellCol
                                        border.width: 1; border.color: root.borderCol

                                        ColumnLayout {
                                            id: qCol
                                            anchors.left: parent.left; anchors.right: parent.right
                                            anchors.top: parent.top; anchors.margins: 8
                                            spacing: 6

                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 6
                                                Rectangle {
                                                    height: 20; implicitWidth: kindLbl.implicitWidth + 10; radius: 0
                                                    color: qCard.modelData.type === "yes_no"
                                                           ? Qt.rgba(0.20, 0.83, 0.60, 0.18)
                                                           : (qCard.modelData.type === "choice"
                                                              ? Qt.rgba(0.22, 0.74, 0.97, 0.18)
                                                              : Qt.rgba(0.96, 0.62, 0.04, 0.20))
                                                    border.width: 1
                                                    border.color: qCard.modelData.type === "yes_no"
                                                                  ? "#34D399"
                                                                  : (qCard.modelData.type === "choice" ? "#38BDF8" : "#F59E0B")
                                                    Text {
                                                        id: kindLbl
                                                        anchors.centerIn: parent
                                                        text: qCard.modelData.type === "yes_no" ? "YES / NO"
                                                              : (qCard.modelData.type === "choice" ? "CHOICE" : "SCORE RUBRIC")
                                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                        color: theme.textPrimary
                                                    }
                                                }
                                                Rectangle {
                                                    Layout.preferredWidth: 112; Layout.preferredHeight: 22
                                                    radius: 0; color: root.groundCol; border.width: 1; border.color: root.borderCol
                                                    TextInput {
                                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                                        text: qCard.modelData.id
                                                        font.family: "monospace"; font.pixelSize: 10; color: root.secondaryCol
                                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                                        onEditingFinished: root.updateQuestionField(qCard.index, "id", text)
                                                    }
                                                }
                                                Item { Layout.fillWidth: true }
                                                StudioButton {
                                                    compact: true; quiet: true
                                                    text: "×"
                                                    enabled: root.questions.length > 1
                                                    tip: qsTr("Remove question")
                                                    onClicked: root.removeQuestion(qCard.index)
                                                }
                                            }

                                            // Prompt input (clean wrapped 2-line box so full question text is readable)
                                            TextArea {
                                                Layout.fillWidth: true
                                                Layout.preferredHeight: 46
                                                wrapMode: TextArea.Wrap
                                                selectByMouse: true
                                                clip: true
                                                font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                                topInset: 0; bottomInset: 0; leftInset: 0; rightInset: 0
                                                leftPadding: 8; rightPadding: 8; topPadding: 7; bottomPadding: 7
                                                text: qCard.modelData.prompt
                                                onEditingFinished: root.updateQuestionField(qCard.index, "prompt", text)
                                                background: Rectangle {
                                                    color: root.groundCol; radius: 0
                                                    border.width: 1
                                                    border.color: parent.activeFocus ? root.accentCol : root.borderCol
                                                }
                                            }

                                            // Choice options editor
                                            ColumnLayout {
                                                visible: qCard.modelData.type === "choice"
                                                Layout.fillWidth: true; spacing: 4
                                                Text {
                                                    text: qsTr("Choices (one per line · auto-labeled A, B, C…)")
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                }
                                                TextArea {
                                                    Layout.fillWidth: true; Layout.preferredHeight: 78
                                                    wrapMode: TextArea.NoWrap; selectByMouse: true; clip: true
                                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                    topInset: 0; bottomInset: 0; leftInset: 0; rightInset: 0
                                                    leftPadding: 8; rightPadding: 8; topPadding: 7; bottomPadding: 7
                                                    text: qCard.modelData.choicesText
                                                    onEditingFinished: root.updateQuestionField(qCard.index, "choicesText", text)
                                                    background: Rectangle {
                                                        color: root.groundCol; radius: 0
                                                        border.width: 1
                                                        border.color: parent.activeFocus ? root.accentCol : root.borderCol
                                                    }
                                                }
                                            }

                                            // Score levels editor
                                            ColumnLayout {
                                                visible: qCard.modelData.type === "score"
                                                Layout.fillWidth: true; spacing: 4
                                                Text {
                                                    text: qsTr("Levels (Label=Value, one per line · computes E[v])")
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                }
                                                TextArea {
                                                    Layout.fillWidth: true; Layout.preferredHeight: 94
                                                    wrapMode: TextArea.NoWrap; selectByMouse: true; clip: true
                                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                    topInset: 0; bottomInset: 0; leftInset: 0; rightInset: 0
                                                    leftPadding: 8; rightPadding: 8; topPadding: 7; bottomPadding: 7
                                                    text: qCard.modelData.levelsText
                                                    onEditingFinished: root.updateQuestionField(qCard.index, "levelsText", text)
                                                    background: Rectangle {
                                                        color: root.groundCol; radius: 0
                                                        border.width: 1
                                                        border.color: parent.activeFocus ? root.accentCol : root.borderCol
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

                // RIGHT PANE: Calibrated Results, Raw vs. PMI Bars, Null Bias & Valid Mass Health
                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    color: root.groundCol

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 14
                        spacing: 10

                        // Batch Telemetry & Live Preview Bar
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: 42
                            radius: 0
                            color: root.panelCol
                            border.width: 1; border.color: root.borderCol

                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 10
                                Text {
                                    text: root.batchResult
                                          ? qsTr("BATCH %1 · 0 OUT TOK · %2ms (prefill %3ms · q %4ms · pmi %5ms) · prefix %6 tok")
                                              .arg(String(root.batchResult.id || ""))
                                              .arg(Math.round(Number((root.batchResult.timings && root.batchResult.timings.total_ms) || 0)))
                                              .arg(Math.round(Number((root.batchResult.timings && root.batchResult.timings.prefix_ms) || 0)))
                                              .arg(Math.round(Number((root.batchResult.timings && root.batchResult.timings.questions_ms) || 0)))
                                              .arg(Math.round(Number((root.batchResult.timings && root.batchResult.timings.debias_ms) || 0)))
                                              .arg(Number((root.batchResult.usage && root.batchResult.usage.prefix_tokens) || 0))
                                          : qsTr("READY · Zero output tokens · Surface-variant LogSumExp pooling + Null-Context PMI calibration")
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: root.batchResult ? theme.textPrimary : theme.textMuted
                                    Layout.fillWidth: true; elide: Text.ElideRight
                                }
                                DecPill {
                                    objectName: "decPreviewModeBtn"
                                    visible: root.batchResult !== null
                                    text: root.previewPmiOverlay ? qsTr("ACTIVE: PMI DEBIASED") : qsTr("ACTIVE: RAW LOGITS")
                                    active: root.previewPmiOverlay
                                    activeColor: "#34D399"
                                    tip: qsTr("Toggle live client-side view between PMI-debiased and raw uncalibrated softmax (instant, no GPU call)")
                                    onClicked: root.previewPmiOverlay = !root.previewPmiOverlay
                                }
                            }
                        }

                        // Empty state explainer
                        Rectangle {
                            visible: !root.batchResult || !root.batchResult.results || root.batchResult.results.length === 0
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                            ColumnLayout {
                                anchors.centerIn: parent
                                width: Math.min(parent.width - 48, 540)
                                spacing: 12
                                Text {
                                    Layout.fillWidth: true
                                    horizontalAlignment: Text.AlignHCenter
                                    text: qsTr("Zero-Output-Token Calibrated Decision Lab")
                                    font.pixelSize: 17; font.weight: Font.DemiBold; color: theme.textPrimary
                                }
                                Text {
                                    Layout.fillWidth: true
                                    horizontalAlignment: Text.AlignHCenter
                                    wrapMode: Text.WordWrap
                                    font.pixelSize: 12; color: theme.textMuted
                                    text: qsTr("Click Score batch (0 tok) to evaluate all rubric questions against the shared context in a single KV-prefix pass. When PMI Debias is enabled, the engine measures each question's content-free prior on \"N/A\" and subtracts those null logits before softmax — exposing and removing Yes/No and positional bias.")
                                }
                                RowLayout {
                                    Layout.alignment: Qt.AlignHCenter
                                    spacing: 12
                                    Repeater {
                                        model: [
                                            { k: "POOLING", v: "LogSumExp variants" },
                                            { k: "DEBIAS",  v: "l(y|x) − l(y|N/A)" },
                                            { k: "GUARD",   v: "Full-vocab valid_mass" }
                                        ]
                                        delegate: Rectangle {
                                            required property var modelData
                                            width: 158; height: 46; radius: 0
                                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            Column {
                                                anchors.centerIn: parent; spacing: 2
                                                Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol; anchors.horizontalCenter: parent.horizontalCenter }
                                                Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; anchors.horizontalCenter: parent.horizontalCenter }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Scrollable Results List
                        ScrollView {
                            id: resScroll
                            visible: Boolean(root.batchResult && root.batchResult.results && root.batchResult.results.length > 0)
                            Layout.fillWidth: true; Layout.fillHeight: true
                            clip: true
                            contentWidth: availableWidth
                            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

                            ColumnLayout {
                                width: resScroll.availableWidth - 4
                                spacing: 12

                                Repeater {
                                    model: (root.batchResult && root.batchResult.results) ? root.batchResult.results : []
                                    delegate: Rectangle {
                                        id: resCard
                                        required property var modelData
                                        required property int index
                                        readonly property var m: root.computeLiveItemMetrics(modelData, root.temperature, root.previewPmiOverlay)
                                        readonly property color vmCol: root.validMassColor(m.validMass)

                                        Layout.fillWidth: true
                                        implicitHeight: resCol.implicitHeight + 20
                                        radius: 0
                                        color: root.panelCol
                                        border.width: 1; border.color: root.borderCol

                                        ColumnLayout {
                                            id: resCol
                                            anchors.left: parent.left; anchors.right: parent.right
                                            anchors.top: parent.top; anchors.margins: 10
                                            spacing: 8

                                            // Card header: id + winner + E[v] + valid_mass + confidence
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 8
                                                Text {
                                                    text: String(resCard.modelData.id || ("q" + (resCard.index + 1)))
                                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                                    color: root.secondaryCol
                                                }
                                                Rectangle {
                                                    height: 22; implicitWidth: winTxt.implicitWidth + 14; radius: 0
                                                    color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24)
                                                    border.width: 1; border.color: root.accentCol
                                                    Text {
                                                        id: winTxt
                                                        anchors.centerIn: parent
                                                        text: qsTr("%1  (%2%)")
                                                              .arg(resCard.m.winnerLabel)
                                                              .arg((resCard.m.winnerProb * 100.0).toFixed(1))
                                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                        color: theme.textPrimary
                                                    }
                                                }
                                                Rectangle {
                                                    visible: resCard.modelData.type === "score"
                                                    height: 22; implicitWidth: evTxt.implicitWidth + 12; radius: 0
                                                    color: Qt.rgba(0.96, 0.62, 0.04, 0.18)
                                                    border.width: 1; border.color: theme.amber
                                                    Text {
                                                        id: evTxt
                                                        anchors.centerIn: parent
                                                        text: "E[v] = " + resCard.m.expectedValue.toFixed(3)
                                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                        color: theme.amber
                                                    }
                                                }
                                                Item { Layout.fillWidth: true }
                                                // Valid mass health pill
                                                Rectangle {
                                                    height: 22; implicitWidth: vmTxt.implicitWidth + 12; radius: 0
                                                    color: Qt.rgba(resCard.vmCol.r, resCard.vmCol.g, resCard.vmCol.b, 0.16)
                                                    border.width: 1; border.color: resCard.vmCol
                                                    Text {
                                                        id: vmTxt
                                                        anchors.centerIn: parent
                                                        text: qsTr("VALID MASS %1%").arg((resCard.m.validMass * 100.0).toFixed(1))
                                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                        color: resCard.vmCol
                                                    }
                                                }
                                                Text {
                                                    text: qsTr("CONF %1% · H %2")
                                                          .arg((resCard.m.confidence * 100.0).toFixed(0))
                                                          .arg(resCard.m.entropy.toFixed(2))
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    color: theme.textMuted
                                                }
                                            }

                                            // Low valid_mass warning banner
                                            Rectangle {
                                                visible: resCard.m.validMass < 0.50
                                                Layout.fillWidth: true; Layout.preferredHeight: 24; radius: 0
                                                color: Qt.rgba(0.97, 0.44, 0.44, 0.14)
                                                border.width: 1; border.color: theme.crimson
                                                Text {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.leftMargin: 8
                                                    text: qsTr("Warning: low full-vocab valid_mass (<50%) — model placed mass outside the allowed option symbols.")
                                                    font.family: "monospace"; font.pixelSize: 10; color: theme.crimson
                                                }
                                            }

                                            // Legend row
                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 10
                                                Text { text: qsTr("OPTION"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; Layout.preferredWidth: 160 }
                                                Text {
                                                    text: resCard.m.hasNull
                                                          ? qsTr("TOP BAR: RAW SOFTMAX   ·   MAIN BAR: %1 (T=%2)")
                                                              .arg(resCard.m.usingPmi ? "PMI DEBIASED" : "RAW").arg(root.temperature.toFixed(2))
                                                          : qsTr("CALIBRATED PROBABILITY (T=%1)").arg(root.temperature.toFixed(2))
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                    Layout.fillWidth: true
                                                }
                                                Text {
                                                    visible: resCard.m.hasNull
                                                    text: qsTr("RAW → PMI (Δ)")
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                    Layout.preferredWidth: 148; horizontalAlignment: Text.AlignRight
                                                }
                                                Text {
                                                    visible: resCard.m.hasNull
                                                    text: qsTr("NULL PRIOR")
                                                    font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                    Layout.preferredWidth: 72; horizontalAlignment: Text.AlignRight
                                                }
                                            }

                                            // Per-option side-by-side Raw vs. PMI rows
                                            Repeater {
                                                model: resCard.m.rows
                                                delegate: Rectangle {
                                                    id: optRow
                                                    required property var modelData
                                                    Layout.fillWidth: true
                                                    Layout.preferredHeight: 34
                                                    radius: 0
                                                    color: optRow.modelData.isWinner
                                                           ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.10)
                                                           : root.cellCol
                                                    border.width: 1
                                                    border.color: optRow.modelData.isWinner ? root.accentCol : root.borderCol

                                                    RowLayout {
                                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 10

                                                        // Symbol + label (strictly bounded so dual bars get full flexible width!)
                                                        Item {
                                                            Layout.preferredWidth: 164
                                                            Layout.minimumWidth: 164
                                                            Layout.maximumWidth: 164
                                                            Layout.fillWidth: false
                                                            Layout.fillHeight: true
                                                            RowLayout {
                                                                anchors.fill: parent; spacing: 6
                                                                Rectangle {
                                                                    Layout.preferredWidth: 26; Layout.preferredHeight: 20; radius: 0
                                                                    color: optRow.modelData.isWinner ? root.accentCol : root.panelCol
                                                                    border.width: 1; border.color: optRow.modelData.isWinner ? root.accentCol : root.borderCol
                                                                    Text {
                                                                        anchors.centerIn: parent
                                                                        text: optRow.modelData.symbol
                                                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                        color: optRow.modelData.isWinner ? root.accentFgCol : theme.textPrimary
                                                                    }
                                                                }
                                                                Text {
                                                                    text: optRow.modelData.label
                                                                    font.family: "monospace"; font.pixelSize: 11
                                                                    font.bold: optRow.modelData.isWinner
                                                                    color: optRow.modelData.isWinner ? theme.textPrimary : theme.textMuted
                                                                    Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                                                                }
                                                            }
                                                        }

                                                        // Dual stacked bars: slim Raw bar above, main Active/PMI bar below
                                                        ColumnLayout {
                                                            Layout.fillWidth: true
                                                            Layout.minimumWidth: 120
                                                            spacing: 3
                                                            Rectangle {
                                                                visible: resCard.m.hasNull
                                                                Layout.fillWidth: true; Layout.preferredHeight: 5; radius: 0
                                                                color: root.groundCol
                                                                Rectangle {
                                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                                    width: Math.max(2, parent.width * Math.min(1.0, optRow.modelData.rawProb))
                                                                    radius: 0
                                                                    color: theme.textMuted
                                                                }
                                                            }
                                                            Rectangle {
                                                                Layout.fillWidth: true; Layout.preferredHeight: resCard.m.hasNull ? 10 : 14; radius: 0
                                                                color: root.groundCol
                                                                Rectangle {
                                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                                    width: Math.max(2, parent.width * Math.min(1.0, optRow.modelData.activeProb))
                                                                    radius: 0
                                                                    color: optRow.modelData.isWinner
                                                                           ? (resCard.m.usingPmi ? "#34D399" : root.accentCol)
                                                                           : root.secondaryCol
                                                                }
                                                            }
                                                        }

                                                        // Probabilities & Delta
                                                        Text {
                                                            Layout.preferredWidth: resCard.m.hasNull ? 148 : 60
                                                            Layout.maximumWidth: resCard.m.hasNull ? 148 : 60
                                                            horizontalAlignment: Text.AlignRight
                                                            font.family: "monospace"; font.pixelSize: 10
                                                            font.bold: optRow.modelData.isWinner
                                                            color: optRow.modelData.isWinner ? theme.textPrimary : theme.textMuted
                                                            text: resCard.m.hasNull
                                                                  ? qsTr("%1% → %2% (%3)")
                                                                      .arg((optRow.modelData.rawProb * 100.0).toFixed(1))
                                                                      .arg((optRow.modelData.activeProb * 100.0).toFixed(1))
                                                                      .arg(root.signedPct(optRow.modelData.deltaProb))
                                                                  : ((optRow.modelData.activeProb * 100.0).toFixed(1) + "%")
                                                        }

                                                        // Content-free null prior %
                                                        Text {
                                                            visible: resCard.m.hasNull
                                                            Layout.preferredWidth: 68
                                                            Layout.maximumWidth: 68
                                                            horizontalAlignment: Text.AlignRight
                                                            font.family: "monospace"; font.pixelSize: 10
                                                            color: theme.amber
                                                            text: optRow.modelData.nullProb >= 0
                                                                  ? ((optRow.modelData.nullProb * 100.0).toFixed(1) + "%")
                                                                  : "—"
                                                        }
                                                    }
                                                }
                                            }

                                            // Compact logit diagnostic footer
                                            Text {
                                                visible: resCard.m.hasNull
                                                Layout.fillWidth: true
                                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                                elide: Text.ElideRight
                                                text: {
                                                    var parts = []
                                                    for (var i = 0; i < resCard.m.rows.length; ++i) {
                                                        var row = resCard.m.rows[i]
                                                        if (!isNaN(row.rawLogit) && !isNaN(row.nullLogit)) {
                                                            parts.push(row.symbol + ": r=" + row.rawLogit.toFixed(2) +
                                                                       " n=" + row.nullLogit.toFixed(2) +
                                                                       " (Δ" + root.signedNum(row.debLogit, 2) + ")")
                                                        }
                                                    }
                                                    return parts.length > 0 ? ("LOGITS  ·  " + parts.join("   |   ")) : ""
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

            // ════════════════════════════════════════════════════════════════════════════════════
            // MODE 1: CONTINUOUS AUTO-THINK ROUTER (/v1/auto_think & /v1/auto_think/probe)
            // ════════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0

                // LEFT: Live Router Config + Budget Curve Canvas
                Rectangle {
                    Layout.fillHeight: true
                    Layout.preferredWidth: Math.max(430, Math.min(540, root.width * 0.45))
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right; width: 1; color: root.borderCol }

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 14; spacing: 12

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            Text {
                                text: qsTr("CONTINUOUS AUTO-THINK ROUTER")
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: root.secondaryCol
                            }
                            Item { Layout.fillWidth: true }
                            DecPill {
                                objectName: "decAutoThinkToggle"
                                text: root.atEnabled ? qsTr("ROUTER: ON") : qsTr("ROUTER: OFF")
                                active: root.atEnabled
                                activeColor: "#34D399"
                                onClicked: {
                                    root.atEnabled = !root.atEnabled
                                    atCurveCanvas.requestPaint()
                                }
                            }
                        }

                        Text {
                            Layout.fillWidth: true; wrapMode: Text.WordWrap
                            font.pixelSize: 12; color: theme.textMuted
                            text: qsTr("Scores incoming prompts on a 5-tier reasoning rubric (0 output tokens) and maps expected effort E[v] ∈ [0, 1] continuously to a thinking-token budget: OFF below off_threshold, log-linear between min/max budget, and unlimited above unlimited_threshold.")
                        }

                        // Parameter Grid
                        GridLayout {
                            Layout.fillWidth: true; columns: 2; columnSpacing: 8; rowSpacing: 8

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("OFF THRESHOLD"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DragFloatBox {
                                        prefix: "E<"
                                        value: root.atOffThresh; minVal: 0.0; maxVal: 0.90; stepPerPx: 0.005; decimals: 2
                                        onEdited: function(v) {
                                            root.atOffThresh = v
                                            if (root.atUnlimThresh <= v + 0.05) root.atUnlimThresh = Math.min(1.0, v + 0.05)
                                            atCurveCanvas.requestPaint()
                                        }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("UNLIMITED THRESH"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DragFloatBox {
                                        prefix: "E≥"
                                        value: root.atUnlimThresh; minVal: 0.05; maxVal: 1.00; stepPerPx: 0.005; decimals: 2
                                        onEdited: function(v) {
                                            root.atUnlimThresh = Math.max(root.atOffThresh + 0.05, v)
                                            atCurveCanvas.requestPaint()
                                        }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("MIN BUDGET"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DragFloatBox {
                                        prefix: "TOK"
                                        value: root.atMinBudget; minVal: 16; maxVal: 8192; stepPerPx: 4.0; decimals: 0
                                        onEdited: function(v) {
                                            root.atMinBudget = Math.round(v)
                                            if (root.atMaxBudget < root.atMinBudget) root.atMaxBudget = root.atMinBudget
                                            atCurveCanvas.requestPaint()
                                        }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("MAX BUDGET"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DragFloatBox {
                                        prefix: "TOK"
                                        value: root.atMaxBudget; minVal: 64; maxVal: 32768; stepPerPx: 16.0; decimals: 0
                                        onEdited: function(v) {
                                            root.atMaxBudget = Math.max(root.atMinBudget, Math.round(v))
                                            atCurveCanvas.requestPaint()
                                        }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("ROUTER TEMP"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DragFloatBox {
                                        prefix: "T"
                                        value: root.atTemp; minVal: 0.1; maxVal: 3.0; stepPerPx: 0.008; decimals: 2
                                        onEdited: function(v) { root.atTemp = v }
                                    }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 48; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 8
                                    Text { text: qsTr("CALIBRATION"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true }
                                    DecPill {
                                        text: root.atDebias === "pmi" ? "PMI" : "NONE"
                                        active: root.atDebias === "pmi"
                                        activeColor: "#34D399"
                                        onClicked: root.atDebias = (root.atDebias === "pmi" ? "none" : "pmi")
                                    }
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            StudioButton {
                                objectName: "decApplyAutoThinkBtn"
                                primary: true; compact: true
                                accent: root.accentCol
                                enabled: engine.connected
                                text: qsTr("Apply router config to server")
                                onClicked: engine.updateAutoThinkConfig({
                                    enabled: root.atEnabled,
                                    off_threshold: root.atOffThresh,
                                    unlimited_threshold: root.atUnlimThresh,
                                    min_budget: root.atMinBudget,
                                    max_budget: root.atMaxBudget,
                                    temperature: root.atTemp,
                                    debias: root.atDebias
                                })
                            }
                            StudioButton {
                                compact: true; quiet: true
                                text: qsTr("Reload")
                                onClicked: root.syncAutoThinkFromServer()
                            }
                            Item { Layout.fillWidth: true }
                        }

                        // Effort-to-Budget Transfer Curve Canvas
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true; Layout.minimumHeight: 170
                            radius: 0; color: root.groundCol; border.width: 1; border.color: root.borderCol

                            Canvas {
                                id: atCurveCanvas
                                anchors.fill: parent; anchors.margins: 6
                                onWidthChanged: requestPaint()
                                onHeightChanged: requestPaint()
                                onVisibleChanged: if (visible) requestPaint()
                                Connections {
                                    target: theme
                                    function onChanged() { atCurveCanvas.requestPaint() }
                                }
                                onPaint: {
                                    var ctx = getContext("2d")
                                    if (!ctx) return
                                    var W = width, H = height
                                    if (W < 40 || H < 40) return
                                    ctx.clearRect(0, 0, W, H)
                                    var isL = theme.lightMode
                                    var inkCss = String(theme.textPrimary)
                                    var mutedCss = String(theme.textMuted)

                                    var padL = 44, padR = 16, padT = 20, padB = 26
                                    var pw = W - padL - padR
                                    var ph = H - padT - padB
                                    var xOf = function(e) { return padL + Math.max(0, Math.min(1, e)) * pw }
                                    var yOf = function(u) { return padT + (1.0 - Math.max(0, Math.min(1, u))) * ph }

                                    // Zone shading
                                    var xOff = xOf(root.atOffThresh)
                                    var xUnl = xOf(root.atUnlimThresh)
                                    ctx.fillStyle = isL ? "rgba(20,20,22,0.05)" : "rgba(242,242,245,0.04)"
                                    ctx.fillRect(padL, padT, Math.max(0, xOff - padL), ph)
                                    ctx.fillStyle = isL ? "rgba(2,132,199,0.07)" : "rgba(56,189,248,0.07)"
                                    ctx.fillRect(xOff, padT, Math.max(0, xUnl - xOff), ph)
                                    ctx.fillStyle = isL ? "rgba(201,122,0,0.09)" : "rgba(245,158,11,0.10)"
                                    ctx.fillRect(xUnl, padT, Math.max(0, (padL + pw) - xUnl), ph)

                                    // Grid lines
                                    ctx.strokeStyle = String(theme.border)
                                    ctx.lineWidth = 1
                                    ctx.beginPath()
                                    ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + ph); ctx.lineTo(padL + pw, padT + ph)
                                    ctx.stroke()

                                    // Transfer Curve
                                    ctx.strokeStyle = inkCss
                                    ctx.lineWidth = 2.0
                                    ctx.beginPath()
                                    ctx.moveTo(padL, yOf(0.0))
                                    ctx.lineTo(xOff, yOf(0.0))
                                    var steps = 48
                                    var lo = Math.max(16, root.atMinBudget)
                                    var hi = Math.max(lo, root.atMaxBudget)
                                    var span = Math.max(0.01, root.atUnlimThresh - root.atOffThresh)
                                    for (var i = 0; i <= steps; ++i) {
                                        var u = i / steps
                                        var e = root.atOffThresh + u * span
                                        var b = lo * Math.pow(hi / lo, u)
                                        var yNorm = Math.min(0.88, 0.10 + 0.78 * (b / hi))
                                        ctx.lineTo(xOf(e), yOf(yNorm))
                                    }
                                    ctx.lineTo(xUnl, yOf(0.96))
                                    ctx.lineTo(padL + pw, yOf(0.96))
                                    ctx.stroke()

                                    // Labels
                                    ctx.fillStyle = mutedCss
                                    ctx.font = "9px monospace"
                                    ctx.textAlign = "left"
                                    ctx.fillText("EFFORT → BUDGET", padL, 12)
                                    ctx.fillText("OFF", padL + 4, padT + ph - 6)
                                    ctx.fillText("∞", Math.min(padL + pw - 12, xUnl + 4), padT + 12)
                                    ctx.textAlign = "right"
                                    ctx.fillText(String(root.atMaxBudget), padL - 5, yOf(0.88) + 3)
                                    ctx.fillText(String(root.atMinBudget), padL - 5, yOf(0.10) + 3)
                                    ctx.fillText("0", padL - 5, yOf(0.0) + 3)
                                    ctx.textAlign = "center"
                                    ctx.fillText("0.0", padL, H - 8)
                                    ctx.fillText(root.atOffThresh.toFixed(2), xOff, H - 8)
                                    ctx.fillText(root.atUnlimThresh.toFixed(2), xUnl, H - 8)
                                    ctx.fillText("1.0", padL + pw, H - 8)

                                    // Active probed prompt marker
                                    var dec = root.lastAutoThinkProbe && root.lastAutoThinkProbe.decision
                                              ? root.lastAutoThinkProbe.decision : null
                                    if (dec && dec.effort !== undefined) {
                                        var pe = Number(dec.effort)
                                        var px = xOf(pe)
                                        var py = pe < root.atOffThresh
                                                 ? yOf(0.0)
                                                 : (pe >= root.atUnlimThresh
                                                    ? yOf(0.96)
                                                    : yOf(Math.min(0.88, 0.10 + 0.78 * (Number(dec.think_budget || lo) / hi))))
                                        ctx.strokeStyle = String(theme.emerald)
                                        ctx.lineWidth = 1.2
                                        ctx.setLineDash([3, 3])
                                        ctx.beginPath()
                                        ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph)
                                        ctx.stroke()
                                        ctx.setLineDash([])
                                        ctx.fillStyle = String(theme.emerald)
                                        ctx.fillRect(px - 4, py - 4, 8, 8)
                                        ctx.strokeStyle = inkCss; ctx.lineWidth = 1.2; ctx.strokeRect(px - 4, py - 4, 8, 8)
                                    }
                                }
                            }
                        }
                    }
                }

                // RIGHT: Live Prompt Routing Simulator
                Rectangle {
                    Layout.fillWidth: true; Layout.fillHeight: true
                    color: root.groundCol

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 14; spacing: 12

                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 150
                            radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                            ColumnLayout {
                                anchors.fill: parent; anchors.margins: 10; spacing: 8
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    Text {
                                        text: qsTr("TEST PROMPT ROUTING SIMULATOR")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: root.secondaryCol
                                    }
                                    Item { Layout.fillWidth: true }
                                    DecPill { text: qsTr("Trivial"); height: 22; onClicked: atProbeInput.text = "Hey! How is your morning going?" }
                                    DecPill { text: qsTr("Quick fact"); height: 22; onClicked: atProbeInput.text = "What is the boiling point of liquid nitrogen in Kelvin?" }
                                    DecPill { text: qsTr("Coding"); height: 22; onClicked: atProbeInput.text = "Write a lock-free SPSC ring buffer in C++20 with acquire/release atomics and explain false sharing mitigation." }
                                    DecPill { text: qsTr("Deep math"); height: 22; onClicked: atProbeInput.text = "Analyze why orthogonal Procrustes alignment preserves pairwise inner products in a K-dimensional subspace while failing to align non-isometric curved manifolds, and derive the exact Frobenious residual bound." }
                                }
                                RowLayout {
                                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 8
                                    ScrollView {
                                        Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                        TextArea {
                                            id: atProbeInput
                                            objectName: "decAutoThinkPrompt"
                                            wrapMode: TextArea.Wrap; selectByMouse: true
                                            font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                            topInset: 0; bottomInset: 0; leftInset: 0; rightInset: 0
                                            leftPadding: 8; rightPadding: 8; topPadding: 7; bottomPadding: 7
                                            text: "Write a lock-free SPSC ring buffer in C++20 with acquire/release atomics and explain false sharing mitigation."
                                            background: Rectangle {
                                                color: root.cellCol; radius: 0; border.width: 1
                                                border.color: atProbeInput.activeFocus ? root.accentCol : root.borderCol
                                            }
                                        }
                                    }
                                    StudioButton {
                                        objectName: "decProbeAutoThinkBtn"
                                        Layout.preferredWidth: 148
                                        Layout.alignment: Qt.AlignBottom
                                        primary: true; compact: true
                                        accent: root.accentCol
                                        enabled: !engine.autoThinkProbeBusy && atProbeInput.text.trim().length > 0
                                        text: engine.autoThinkProbeBusy ? qsTr("Routing…") : qsTr("Probe routing (0 tok)")
                                        onClicked: engine.probeAutoThink(root.modelId, atProbeInput.text, {
                                            off_threshold: root.atOffThresh,
                                            unlimited_threshold: root.atUnlimThresh,
                                            min_budget: root.atMinBudget,
                                            max_budget: root.atMaxBudget,
                                            temperature: root.atTemp,
                                            debias: root.atDebias
                                        })
                                    }
                                }
                            }
                        }

                        // Live Routing Verdict & 5-Tier Distribution
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true
                            radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                id: atVerdictCol
                                anchors.fill: parent; anchors.margins: 12; spacing: 12

                                readonly property var dec: (root.lastAutoThinkProbe && root.lastAutoThinkProbe.decision)
                                                           ? root.lastAutoThinkProbe.decision : null
                                readonly property var rawLogits: (root.lastAutoThinkProbe && root.lastAutoThinkProbe.raw_logits)
                                                                 ? root.lastAutoThinkProbe.raw_logits : []
                                readonly property var nullLogits: (root.lastAutoThinkProbe && root.lastAutoThinkProbe.null_logits)
                                                                  ? root.lastAutoThinkProbe.null_logits : []
                                readonly property var rawProbs: rawLogits.length === 5 ? root.softmaxFromLogits(rawLogits, root.atTemp) : []

                                // KPI Tiles
                                GridLayout {
                                    Layout.fillWidth: true; columns: 4; columnSpacing: 8
                                    Repeater {
                                        model: [
                                            {
                                                k: "THINKING BUDGET",
                                                v: !atVerdictCol.dec ? "—"
                                                   : (!atVerdictCol.dec.enabled ? "OFF (0 tok)"
                                                      : (Number(atVerdictCol.dec.think_budget) < 0 ? "UNLIMITED (∞)"
                                                         : (Number(atVerdictCol.dec.think_budget) + " tok"))),
                                                c: "#34D399"
                                            },
                                            {
                                                k: "EXPECTED EFFORT",
                                                v: atVerdictCol.dec ? (Number(atVerdictCol.dec.effort || 0).toFixed(3) + " · " + String(atVerdictCol.dec.tier || "").toUpperCase()) : "—",
                                                c: String(root.accentCol)
                                            },
                                            {
                                                k: "VALID MASS",
                                                v: atVerdictCol.dec ? ((Number(atVerdictCol.dec.valid_mass || 0) * 100.0).toFixed(1) + "%") : "—",
                                                c: atVerdictCol.dec ? String(root.validMassColor(Number(atVerdictCol.dec.valid_mass || 0))) : "#94A3B8"
                                            },
                                            {
                                                k: "ROUTER LATENCY",
                                                v: atVerdictCol.dec ? (Math.round(Number(atVerdictCol.dec.decision_ms || 0)) + " ms · 0 tok") : "—",
                                                c: "#38BDF8"
                                            }
                                        ]
                                        delegate: Rectangle {
                                            required property var modelData
                                            Layout.fillWidth: true; Layout.preferredHeight: 54; radius: 0
                                            color: root.cellCol; border.width: 1; border.color: root.borderCol
                                            Column {
                                                anchors.centerIn: parent; spacing: 3
                                                Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted; anchors.horizontalCenter: parent.horizontalCenter }
                                                Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: modelData.c; anchors.horizontalCenter: parent.horizontalCenter }
                                            }
                                        }
                                    }
                                }

                                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                                Text {
                                    text: qsTr("5-TIER EFFORT DISTRIBUTION (RAW SLATE vs. CALIBRATED ACTIVE)")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }

                                Repeater {
                                    model: [
                                        { sym: "A", key: "A_none",     label: "None (0.00) · greeting / trivial",       idx: 0 },
                                        { sym: "B", key: "B_brief",    label: "Brief (0.25) · quick fact / one-step",   idx: 1 },
                                        { sym: "C", key: "C_moderate", label: "Moderate (0.50) · standard coding",      idx: 2 },
                                        { sym: "D", key: "D_deep",     label: "Deep (0.75) · debugging / math / design",idx: 3 },
                                        { sym: "E", key: "E_maximum",  label: "Maximum (1.00) · hard research problem", idx: 4 }
                                    ]
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property var probsObj: (atVerdictCol.dec && atVerdictCol.dec.probs) ? atVerdictCol.dec.probs : ({})
                                        readonly property real pAct: Number(probsObj[modelData.key] || 0)
                                        readonly property real pRaw: (atVerdictCol.rawProbs && modelData.idx < atVerdictCol.rawProbs.length) ? Number(atVerdictCol.rawProbs[modelData.idx]) : pAct
                                        Layout.fillWidth: true; Layout.preferredHeight: 36; radius: 0
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                            Rectangle {
                                                width: 22; height: 20; radius: 0; color: root.panelCol; border.width: 1; border.color: root.borderCol
                                                Text { anchors.centerIn: parent; text: modelData.sym; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }
                                            }
                                            Text {
                                                text: modelData.label; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                                Layout.preferredWidth: 260; elide: Text.ElideRight
                                            }
                                            ColumnLayout {
                                                Layout.fillWidth: true; spacing: 3
                                                Rectangle {
                                                    visible: atVerdictCol.nullLogits.length === 5
                                                    Layout.fillWidth: true; Layout.preferredHeight: 4; radius: 0; color: root.groundCol
                                                    Rectangle {
                                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                        width: Math.max(2, parent.width * Math.min(1.0, pRaw))
                                                        radius: 0; color: theme.textMuted
                                                    }
                                                }
                                                Rectangle {
                                                    Layout.fillWidth: true; Layout.preferredHeight: 10; radius: 0; color: root.groundCol
                                                    Rectangle {
                                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                        width: Math.max(2, parent.width * Math.min(1.0, pAct))
                                                        radius: 0; color: root.accentCol
                                                    }
                                                }
                                            }
                                            Text {
                                                Layout.preferredWidth: 56; horizontalAlignment: Text.AlignRight
                                                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                                                text: (pAct * 100.0).toFixed(1) + "%"
                                            }
                                        }
                                    }
                                }

                                Item { Layout.fillHeight: true }
                            }
                        }
                    }
                }
            }
        }
    }
}

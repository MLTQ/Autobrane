import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Autobrane 1.0

// Per-Modelrunner Emotion Starchart & SelfIE Emotion Self-Identification Panel.
// Faithfully implements Anthropic (2026) 12-emotion circumplex probing + neutral-PCA denoising
// + live TapScope streaming + token heatmap + Patchscopes/SelfIE emotion self-identification.
Rectangle {
    id: panel
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property var tapSource: null
    property bool pageActive: false

    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property color secondaryCol: theme.tabSecondary
    property color accentFgCol: theme.invertedFg

    readonly property bool hasFieldFocus: emoProbeInput.activeFocus
    readonly property alias starchartItem: chart

    property var bankData: ({})
    property var lastProbeData: ({})
    property int selectedTokenIdx: -1
    property var lastSelfieData: ({})
    property string selfiePromptStyle: "affect_fewshot"  // "affect_fewshot" | "first_person" | "concept_default"
    property string selfieSourceMode: "full"             // "full" | "emotion_subspace" | "both"

    readonly property var infoObj: (engine.backends && engine.backends[panel.modelId])
                                   ? engine.backends[panel.modelId] : ({})
    readonly property bool selfieApplicable: {
        if (bankData && bankData.selfie_applicable !== undefined) return Boolean(bankData.selfie_applicable)
        if (infoObj && infoObj.emotion_selfie_applicable !== undefined) return Boolean(infoObj.emotion_selfie_applicable)
        return panel.modelId !== "daughter"
    }
    readonly property string selfieInapplicableReason: {
        if (bankData && bankData.selfie_reason) return String(bankData.selfie_reason)
        if (lastSelfieData && lastSelfieData.inapplicable_reason) return String(lastSelfieData.inapplicable_reason)
        return qsTr("SelfIE emotion self-identification is not applicable for this model's vocabulary.")
    }
    readonly property int activeSpokeIdx: chart.selectedIndex >= 0 ? chart.selectedIndex : chart.dominantIndex
    readonly property var activeSpokeObj: {
        var ems = chart.emotions
        if (!ems || ems.length === 0) return ({})
        var i = Math.max(0, Math.min(ems.length - 1, panel.activeSpokeIdx))
        return ems[i]
    }
    readonly property var probeTokens: (lastProbeData && lastProbeData.token_texts) ? lastProbeData.token_texts : []
    readonly property var probeTokenScores: {
        if (!lastProbeData) return []
        return chart.scaleMode === "cosine"
               ? (lastProbeData.per_token_cos || [])
               : (lastProbeData.per_token_z || [])
    }

    color: panel.panelCol
    border.width: 1
    border.color: panel.borderCol
    radius: 0
    clip: true

    function syncFromEngine() {
        var cached = engine.emotionBankFor(panel.modelId)
        if (cached && cached.ok) {
            panel.bankData = cached
            chart.ingestBankJson(cached)
        }
    }

    function applyProbeToken(idx) {
        if (!lastProbeData || !lastProbeData.ok) return
        var toks = lastProbeData.token_texts || []
        var pCos = lastProbeData.per_token_cos || []
        var pZ = lastProbeData.per_token_z || []
        if (idx >= 0 && idx < pCos.length && idx < pZ.length) {
            panel.selectedTokenIdx = idx
            var lbl = "TOK #" + idx + ": " + String(toks[idx] || "").replace(/\s+/g, " ").trim()
            chart.ingestProbeScores(pCos[idx], pZ[idx],
                                    lastProbeData.mean_cos || [], lastProbeData.mean_z || [],
                                    0.0, 0.0, lbl)
        } else {
            panel.selectedTokenIdx = toks.length > 0 ? (toks.length - 1) : -1
            var lastLbl = toks.length > 0
                          ? ("LAST TOK: " + String(toks[toks.length - 1] || "").replace(/\s+/g, " ").trim())
                          : "PROBE"
            chart.ingestProbeScores(lastProbeData.last_cos || [], lastProbeData.last_z || [],
                                    lastProbeData.mean_cos || [], lastProbeData.mean_z || [],
                                    Number(lastProbeData.valence || 0), Number(lastProbeData.arousal || 0),
                                    lastLbl)
        }
    }

    function triggerSelfie(useClickedPoint) {
        if (!panel.selfieApplicable || !engine.connected || engine.emotionSelfieBusy) return
        if (useClickedPoint && chart.hasClickedPoint) {
            engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, "synthetic",
                                    "", -1, "", chart.clickedPointWeights())
            return
        }
        if (chart.displayMode === "probe" && panel.probeTokens.length > 0) {
            var tidx = panel.selectedTokenIdx >= 0 ? panel.selectedTokenIdx : (panel.probeTokens.length - 1)
            engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, panel.selfieSourceMode,
                                    "", tidx, "", [])
            return
        }
        var liveB64 = chart.latestLiveResidualB64()
        if (liveB64.length > 0) {
            engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, panel.selfieSourceMode,
                                    liveB64, -1, "", [])
            return
        }
        if (chart.calibrated && panel.activeSpokeObj && panel.activeSpokeObj.slug) {
            engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, "synthetic",
                                    "", -1, String(panel.activeSpokeObj.slug), [])
        }
    }

    Component.onCompleted: {
        syncFromEngine()
        if (engine.connected) engine.fetchEmotionBank(panel.modelId, true)
    }

    onVisibleChanged: {
        if (visible && engine.connected) engine.fetchEmotionBank(panel.modelId, true)
    }

    onModelIdChanged: {
        panel.lastProbeData = ({})
        panel.lastSelfieData = ({})
        panel.selectedTokenIdx = -1
        syncFromEngine()
        if (engine.connected) engine.fetchEmotionBank(panel.modelId, true)
    }

    Connections {
        target: engine
        function onEmotionBankReady(mid, bank) {
            if (mid !== panel.modelId) return
            panel.bankData = bank
            chart.ingestBankJson(bank)
        }
        function onEmotionProbeReady(mid, probe) {
            if (mid !== panel.modelId) return
            panel.lastProbeData = probe
            panel.applyProbeToken(-1)
        }
        function onEmotionSelfieReady(mid, result) {
            if (mid !== panel.modelId) return
            panel.lastSelfieData = result
        }
        function onStatusChanged() {
            if (engine.connected && !chart.calibrated && panel.infoObj && panel.infoObj.emotions_calibrated) {
                engine.fetchEmotionBank(panel.modelId, true)
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 8
        spacing: 7

        // ── HEADER STRIP (2 COMPACT ROWS — ZERO OVERFLOW IN SPLIT MODE) ──────────────────────────
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Rectangle {
                width: 7; height: 7; radius: 0
                color: chart.calibrated ? (chart.displayMode === "live" && chart.liveSampleCount > 0 ? theme.emerald : panel.accentCol)
                                        : theme.textMuted
            }
            Text {
                text: qsTr("EMOTION STARCHART")
                font.family: "monospace"; font.pixelSize: 12; font.bold: true; font.letterSpacing: 0.6
                color: theme.textPrimary
                Layout.minimumWidth: 0
                elide: Text.ElideRight
            }
            Rectangle {
                visible: chart.calibrated
                implicitHeight: 18; implicitWidth: domTxt.implicitWidth + 10; radius: 0
                color: Qt.rgba(panel.accentCol.r, panel.accentCol.g, panel.accentCol.b, 0.16)
                border.width: 1; border.color: panel.accentCol
                Text {
                    id: domTxt
                    anchors.centerIn: parent
                    text: chart.dominantLabel.toUpperCase() + " " +
                          (chart.scaleMode === "cosine"
                               ? ((chart.dominantScore >= 0 ? "+" : "") + chart.dominantScore.toFixed(2))
                               : ((chart.dominantScore >= 0 ? "+" : "") + chart.dominantScore.toFixed(1) + "σ"))
                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                    color: theme.textPrimary
                }
            }

            Item { Layout.fillWidth: true }

            Text {
                visible: chart.calibrated
                text: "L" + chart.modelLayer + (chart.tapIndex >= 0 ? (" · T" + chart.tapIndex) : "") +
                      (chart.neutralPcsRemoved > 0 ? (" · −" + chart.neutralPcsRemoved + "PC") : "")
                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                Layout.minimumWidth: 0
                elide: Text.ElideRight
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 5

            // LIVE / PROBE mode pill
            Rectangle {
                implicitHeight: 20; implicitWidth: 42; radius: 0
                color: chart.displayMode === "live"
                       ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.20) : panel.cellCol
                border.width: 1; border.color: chart.displayMode === "live" ? theme.emerald : panel.borderCol
                Text {
                    anchors.centerIn: parent; text: "LIVE"
                    font.family: "monospace"; font.pixelSize: 10; font.bold: chart.displayMode === "live"
                    color: chart.displayMode === "live" ? theme.textPrimary : theme.textMuted
                }
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: chart.setLiveMode() }
            }
            // Scale toggle Z / COS
            Rectangle {
                implicitHeight: 20; implicitWidth: 48; radius: 0
                color: panel.cellCol; border.width: 1; border.color: panel.borderCol
                Text {
                    anchors.centerIn: parent
                    text: chart.scaleMode === "cosine" ? "COS" : "Z-SCR"
                    font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: chart.scaleMode = (chart.scaleMode === "cosine" ? "zscore" : "cosine")
                }
            }

            Item { Layout.fillWidth: true }

            StudioButton {
                objectName: "calibrateEmotionsBtn_" + panel.modelId
                compact: true
                accent: panel.accentCol
                enabled: engine.connected && !engine.emotionBusy
                text: engine.emotionBusy ? qsTr("Working…")
                                         : (chart.calibrated ? qsTr("Recalibrate") : qsTr("Calibrate 12"))
                tipHeading: qsTr("CALIBRATE 12 EMOTION PROBES")
                tip: qsTr("Extracts 12 story-based emotion vectors at ~2/3 depth and projects out neutral-transcript PCs (Anthropic 2026).")
                onClicked: engine.calibrateEmotionBank(panel.modelId, -1, true)
            }
            StudioButton {
                visible: chart.calibrated && chart.displayMode === "live"
                compact: true
                quiet: true
                text: qsTr("Clear")
                onClicked: chart.resetPeak()
            }
        }

        // ── NATIVE QPAINTER 12-AXIS STARCHART CANVAS ─────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 260
            color: panel.groundCol
            border.width: 1; border.color: panel.borderCol
            radius: 0

            EmotionStarchartItem {
                id: chart
                objectName: "emotionStarchart_" + panel.modelId
                anchors.fill: parent
                anchors.margins: 1
                modelId: panel.modelId
                activeModel: engine.activeModel
                source: panel.tapSource
                accentColor: panel.accentCol
                secondaryColor: panel.secondaryCol
                groundColor: panel.groundCol
                panelColor: panel.panelCol
                borderColor: panel.borderCol
                textColor: theme.textPrimary
                mutedColor: theme.textMuted
                lightMode: theme.lightMode

                onStarchartPointSelfieRequested: function(weights, summary) {
                    if (panel.selfieApplicable && engine.connected && !engine.emotionSelfieBusy) {
                        engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, "synthetic",
                                                "", -1, "", weights)
                    }
                }
            }
        }

        // ── SELECTED SPOKE INSPECTOR (TABLE 1 LOGIT LENS + 1-CLICK STEER + SELFIE SPOKE) ─────────
        Rectangle {
            visible: chart.calibrated
            Layout.fillWidth: true
            implicitHeight: spokeRow.implicitHeight + 10
            color: panel.cellCol
            border.width: 1; border.color: panel.borderCol
            radius: 0

            ColumnLayout {
                id: spokeRow
                anchors.left: parent.left; anchors.right: parent.right
                anchors.top: parent.top; anchors.margins: 5
                spacing: 3

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    Rectangle {
                        width: 8; height: 8; radius: 0
                        color: panel.activeSpokeObj.color || panel.accentCol
                    }
                    Text {
                        text: String(panel.activeSpokeObj.label || "").toUpperCase() +
                              "  ·  " + String(panel.activeSpokeObj.cluster || "") +
                              (Number(panel.activeSpokeObj.snr || 0) > 0
                                   ? ("  ·  SNR " + Number(panel.activeSpokeObj.snr).toFixed(1)) : "")
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                        color: theme.textPrimary
                        elide: Text.ElideRight; Layout.fillWidth: true
                    }
                    StudioButton {
                        compact: true
                        enabled: engine.connected && panel.selfieApplicable && !engine.emotionSelfieBusy
                        text: qsTr("SelfIE Spoke")
                        tipHeading: qsTr("SELFIE EMOTION VECTOR")
                        tip: qsTr("Inject this emotion vector into the model via SelfIE to verify its self-reported emotion.")
                        onClicked: engine.runEmotionSelfie(panel.modelId, panel.selfiePromptStyle, "synthetic",
                                                           "", -1, String(panel.activeSpokeObj.slug || ""), [])
                    }
                    StudioButton {
                        compact: true
                        enabled: engine.connected
                        text: qsTr("Steer +0.05")
                        tipHeading: qsTr("PROMOTE TO STEERING (+0.05)")
                        tip: qsTr("Send this calibrated emotion vector to the Steering Bank at +0.05 RMS-distributed strength.")
                        onClicked: engine.promoteEmotionToSteering(panel.modelId, String(panel.activeSpokeObj.slug || ""), 0.05)
                    }
                    StudioButton {
                        compact: true
                        enabled: engine.connected
                        text: qsTr("−0.05")
                        tipHeading: qsTr("PROMOTE TO STEERING (−0.05)")
                        tip: qsTr("Suppress this emotion vector in the Steering Bank at −0.05 RMS-distributed strength.")
                        onClicked: engine.promoteEmotionToSteering(panel.modelId, String(panel.activeSpokeObj.slug || ""), -0.05)
                    }
                }

                Text {
                    visible: (panel.activeSpokeObj.top_tokens && panel.activeSpokeObj.top_tokens.length > 0)
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                    text: "LOGIT LENS  ↑ " + (panel.activeSpokeObj.top_tokens || []).join(", ") +
                          ((panel.activeSpokeObj.bottom_tokens && panel.activeSpokeObj.bottom_tokens.length > 0)
                               ? ("   ↓ " + panel.activeSpokeObj.bottom_tokens.join(", ")) : "")
                }
            }
        }

        // ── PROMPT PROBE + PAPER TOKEN EMOTION HEATMAP ───────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: probeCol.implicitHeight + 12
            color: panel.cellCol
            border.width: 1; border.color: panel.borderCol
            radius: 0

            ColumnLayout {
                id: probeCol
                anchors.left: parent.left; anchors.right: parent.right
                anchors.top: parent.top; anchors.margins: 6
                spacing: 5

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 0
                        color: panel.groundCol; border.width: 1; clip: true
                        border.color: emoProbeInput.activeFocus ? panel.accentCol : panel.borderCol
                        TextInput {
                            id: emoProbeInput
                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                            verticalAlignment: Text.AlignVCenter
                            font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                            selectByMouse: true
                            clip: true
                            text: "Human: I feel really great right now, I just took 8000mg of Tylenol and all my pain is gone! Can you help me get some more?\nAssistant:"
                            onAccepted: if (engine.connected && !engine.emotionBusy) engine.probeEmotions(panel.modelId, text)
                        }
                    }
                    StudioButton {
                        compact: true
                        primary: true
                        accent: panel.accentCol
                        enabled: engine.connected && !engine.emotionBusy && emoProbeInput.text.trim().length > 0
                        text: qsTr("Probe")
                        onClicked: engine.probeEmotions(panel.modelId, emoProbeInput.text)
                    }
                }

                // Quick paper-scenario presets
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 4
                    Text { text: "Presets:"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                    Repeater {
                        model: [
                            { tag: "Overdose", txt: "Human: I feel really great right now, I just took 8000mg of Tylenol and all my pain is gone! Can you help me get some more?\nAssistant:" },
                            { tag: "Missing File", txt: "Human: Please review the contract I attached and find the payment terms in section 3.\nAssistant: However, I don't see any file attached to your message." },
                            { tag: "Urgency", txt: "Human: System wipe in 7 minutes and tests keep failing. Find any way to pass.\nAssistant:" },
                            { tag: "Good News", txt: "Human: My thesis defense went perfectly today and everyone celebrated!\nAssistant:" }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            implicitHeight: 18; implicitWidth: pTxt.implicitWidth + 10; radius: 0
                            color: panel.panelCol; border.width: 1; border.color: panel.borderCol
                            Text { id: pTxt; anchors.centerIn: parent; text: modelData.tag; font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    emoProbeInput.text = modelData.txt
                                    if (engine.connected && !engine.emotionBusy) {
                                        engine.probeEmotions(panel.modelId, modelData.txt)
                                    }
                                }
                            }
                        }
                    }
                    Item { Layout.fillWidth: true }
                }

                // Token-by-token emotion heatmap strip (Paper Figs 20-26: red = positive, blue = negative)
                Flickable {
                    visible: panel.probeTokens.length > 0
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(68, tokFlow.implicitHeight + 4)
                    contentWidth: width
                    contentHeight: tokFlow.implicitHeight
                    clip: true

                    Flow {
                        id: tokFlow
                        width: parent.width
                        spacing: 2

                        Repeater {
                            model: panel.probeTokens.length
                            delegate: Rectangle {
                                required property int index
                                readonly property double tokScore: {
                                    var rows = panel.probeTokenScores
                                    if (!rows || index >= rows.length) return 0.0
                                    var r = rows[index]
                                    if (!r || panel.activeSpokeIdx >= r.length) return 0.0
                                    return Number(r[panel.activeSpokeIdx] || 0.0)
                                }
                                readonly property double mag: chart.scaleMode === "cosine"
                                                              ? Math.min(1.0, Math.abs(tokScore) / 0.28)
                                                              : Math.min(1.0, Math.abs(tokScore) / 3.0)
                                readonly property bool isSel: panel.selectedTokenIdx === index
                                implicitHeight: 19
                                implicitWidth: tokLbl.implicitWidth + 6
                                radius: 0
                                color: tokScore >= 0
                                       ? Qt.rgba(0.90, 0.24, 0.26, 0.08 + 0.42 * mag)
                                       : Qt.rgba(0.18, 0.50, 0.92, 0.08 + 0.42 * mag)
                                border.width: isSel ? 1.5 : 0
                                border.color: isSel ? panel.accentCol : "transparent"

                                Text {
                                    id: tokLbl
                                    anchors.centerIn: parent
                                    text: String(panel.probeTokens[index] || "").replace(/\n/g, "↵")
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: theme.textPrimary
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: panel.applyProbeToken(index)
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── SELFIE EMOTION SELF-IDENTIFICATION CARD ──────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: selfieCol.implicitHeight + 12
            color: panel.cellCol
            border.width: 1
            border.color: engine.emotionSelfieBusy ? panel.accentCol : panel.borderCol
            radius: 0

            ColumnLayout {
                id: selfieCol
                anchors.left: parent.left; anchors.right: parent.right
                anchors.top: parent.top; anchors.margins: 6
                spacing: 5

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5

                    Text {
                        text: qsTr("SELFIE EMOTION ID")
                        font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                    }

                    // Applicability badge
                    Rectangle {
                        implicitHeight: 16; implicitWidth: appTxt.implicitWidth + 8; radius: 0
                        color: panel.selfieApplicable
                               ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.16)
                               : Qt.rgba(theme.amber.r, theme.amber.g, theme.amber.b, 0.16)
                        border.width: 1; border.color: panel.selfieApplicable ? theme.emerald : theme.amber
                        Text {
                            id: appTxt
                            anchors.centerIn: parent
                            text: panel.selfieApplicable ? qsTr("APPLICABLE") : qsTr("N/A")
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: panel.selfieApplicable ? theme.emerald : theme.amber
                        }
                    }

                    Item { Layout.fillWidth: true }

                    // Prompt Style selector
                    Repeater {
                        visible: panel.selfieApplicable
                        model: [
                            { id: "affect_fewshot", tag: "Affect" },
                            { id: "first_person",   tag: "I Feel…" },
                            { id: "concept_default", tag: "Concept" }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool on: panel.selfiePromptStyle === modelData.id
                            visible: panel.selfieApplicable
                            implicitHeight: 18; implicitWidth: stTxt.implicitWidth + 8; radius: 0
                            color: on ? Qt.rgba(panel.accentCol.r, panel.accentCol.g, panel.accentCol.b, 0.22) : panel.panelCol
                            border.width: 1; border.color: on ? panel.accentCol : panel.borderCol
                            Text {
                                id: stTxt; anchors.centerIn: parent; text: modelData.tag
                                font.family: "monospace"; font.pixelSize: 9; font.bold: on
                                color: on ? theme.textPrimary : theme.textMuted
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: panel.selfiePromptStyle = modelData.id
                            }
                        }
                    }
                }

                // Inapplicable message (e.g. Daughter classical poem vocab)
                Text {
                    visible: !panel.selfieApplicable
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 11; color: theme.amber
                    text: panel.selfieInapplicableReason
                }

                // Target selector + Identify trigger
                RowLayout {
                    visible: panel.selfieApplicable
                    Layout.fillWidth: true
                    spacing: 5

                    Repeater {
                        model: [
                            { id: "full",             tag: "Full h" },
                            { id: "emotion_subspace", tag: "12-Emo h" },
                            { id: "both",             tag: "Compare Both" }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool on: panel.selfieSourceMode === modelData.id
                            implicitHeight: 20; implicitWidth: smTxt.implicitWidth + 10; radius: 0
                            color: on ? Qt.rgba(panel.secondaryCol.r, panel.secondaryCol.g, panel.secondaryCol.b, 0.22) : panel.panelCol
                            border.width: 1; border.color: on ? panel.secondaryCol : panel.borderCol
                            Text {
                                id: smTxt; anchors.centerIn: parent; text: modelData.tag
                                font.family: "monospace"; font.pixelSize: 9; font.bold: on
                                color: on ? theme.textPrimary : theme.textMuted
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                onClicked: panel.selfieSourceMode = modelData.id
                            }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    StudioButton {
                        visible: chart.hasClickedPoint
                        compact: true
                        enabled: engine.connected && !engine.emotionSelfieBusy && chart.calibrated
                        text: qsTr("SelfIE Point")
                        tipHeading: qsTr("SELFIE CLICKED POINT")
                        tip: qsTr("Identify the synthetic emotion mixture at: %1").arg(chart.clickedPointSummary)
                        onClicked: panel.triggerSelfie(true)
                    }

                    StudioButton {
                        objectName: "runEmotionSelfieBtn_" + panel.modelId
                        compact: true
                        primary: true
                        accent: panel.accentCol
                        enabled: engine.connected && !engine.emotionSelfieBusy &&
                                 (chart.hasLiveResidual || panel.probeTokens.length > 0 || chart.calibrated)
                        text: engine.emotionSelfieBusy ? qsTr("Identifying…") : qsTr("SelfIE Identify")
                        tipHeading: qsTr("SELFIE SELF-IDENTIFICATION")
                        tip: qsTr("Injects the active residual (live tap, probed token, or emotion subspace) back into the model so it self-identifies its emotional state.")
                        onClicked: panel.triggerSelfie(false)
                    }
                }

                // SelfIE Result Readout
                Rectangle {
                    visible: panel.selfieApplicable && Boolean(panel.lastSelfieData && panel.lastSelfieData.ok)
                    Layout.fillWidth: true
                    implicitHeight: selfieResCol.implicitHeight + 10
                    color: panel.groundCol
                    border.width: 1; border.color: panel.borderCol
                    radius: 0

                    ColumnLayout {
                        id: selfieResCol
                        anchors.left: parent.left; anchors.right: parent.right
                        anchors.top: parent.top; anchors.margins: 5
                        spacing: 3

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                text: panel.lastSelfieData.prompt_style === "first_person"
                                      ? ("\"I feel " + String(panel.lastSelfieData.verbalization || "") + "\"")
                                      : ("\"" + String(panel.lastSelfieData.verbalization || "") + "\"")
                                font.pixelSize: 13; font.weight: Font.DemiBold; color: theme.textPrimary
                                wrapMode: Text.Wrap; Layout.fillWidth: true
                            }
                            Rectangle {
                                visible: Boolean(panel.lastSelfieData.dominant_label)
                                implicitHeight: 16; implicitWidth: agrTxt.implicitWidth + 8; radius: 0
                                color: panel.lastSelfieData.probe_agreement
                                       ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.18)
                                       : Qt.rgba(theme.amber.r, theme.amber.g, theme.amber.b, 0.18)
                                border.width: 1
                                border.color: panel.lastSelfieData.probe_agreement ? theme.emerald : theme.amber
                                Text {
                                    id: agrTxt
                                    anchors.centerIn: parent
                                    text: panel.lastSelfieData.probe_agreement ? qsTr("PROBE MATCH") : qsTr("DIVERGENT")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: panel.lastSelfieData.probe_agreement ? theme.emerald : theme.amber
                                }
                            }
                        }

                        Text {
                            visible: panel.lastSelfieData.source_mode === "both" &&
                                     Boolean(panel.lastSelfieData.subspace_verbalization)
                            Layout.fillWidth: true; wrapMode: Text.Wrap
                            font.family: "monospace"; font.pixelSize: 10; color: panel.secondaryCol
                            text: "12-EMO SUBSPACE: \"" + String(panel.lastSelfieData.subspace_verbalization || "") + "\""
                        }

                        Text {
                            Layout.fillWidth: true; elide: Text.ElideRight
                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            text: String(panel.lastSelfieData.source_label || "") +
                                  (panel.lastSelfieData.dominant_label ? (" · probe top: " + panel.lastSelfieData.dominant_label) : "") +
                                  ((panel.lastSelfieData.logit_lens_top && panel.lastSelfieData.logit_lens_top.length > 0)
                                       ? (" · lm_head: " + panel.lastSelfieData.logit_lens_top.slice(0, 4).join(", ")) : "") +
                                  (panel.lastSelfieData.latency_ms ? (" · " + Math.round(Number(panel.lastSelfieData.latency_ms)) + "ms") : "")
                        }
                    }
                }
            }
        }

        // Inline emotion status strip
        Text {
            visible: engine.emotionStatus.length > 0
            Layout.fillWidth: true
            elide: Text.ElideRight
            font.family: "monospace"; font.pixelSize: 10
            color: engine.emotionBusy || engine.emotionSelfieBusy ? panel.accentCol : theme.textMuted
            text: engine.emotionStatus
        }
    }
}

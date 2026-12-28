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

    // 0 = Logit lens, 1 = Jacobian lens, 2 = Swap, 3 = Logit race, 4 = Thought chain, 5 = Live lens canvas
    property int activeLensTab: 0
    property string jacMode: "grid"       // "grid" | "spectrum" | "token_causal" | "rs_lens"
    property string jacGridLens: "jacobian" // "jacobian" | "logit"
    property bool jacGridHubStrip: true
    property int jacGridGenTokens: 0
    property string jacReadsScope: "layer"  // "layer" | "cumulative"
    property var jacPinnedChips: []
    property bool jacShowArcs: true
    property int jacArcThresholdPct: 3
    property bool jacCausalShareMode: false
    property int logitTopKVal: 8
    property int srcLayerVal: 4
    property int dstLayerVal: -1
    property int jacRankVal: 8

    // Unified Lens Lab Prompt & Sequential Multi-Lens Sweep
    property string sharedPrompt: "The country shaped like a boot uses the currency called the"
    property string analyzedPrompt: ""
    property bool swapDonorCustom: false
    property bool sweepRunning: false
    property bool sweepAwaitingIdle: false
    property string sweepActiveKey: ""
    property var sweepQueue: []
    property int sweepTotal: 0
    property int sweepCompleted: 0
    property var lensPromptMap: ({ logit: "", jacobian: "", race: "", chain: "" })
    property int pendingRacePos: -1
    property var pendingRaceCands: []

    readonly property bool anySingleLensBusy: engine.logitLensBusy || engine.jacobianLensBusy ||
                                              engine.raceBusy || engine.thoughtChainBusy
    readonly property bool isSinglePromptTab: root.activeLensTab === 0 || root.activeLensTab === 1 ||
                                              root.activeLensTab === 3 || root.activeLensTab === 4

    function isLensBusy(key) {
        if (key === "logit") return engine.logitLensBusy
        if (key === "jacobian") return engine.jacobianLensBusy
        if (key === "race") return engine.raceBusy
        if (key === "chain") return engine.thoughtChainBusy
        return false
    }

    function lensStatusForTab(tabIdx) {
        var key = tabIdx === 0 ? "logit"
                : tabIdx === 1 ? "jacobian"
                : tabIdx === 3 ? "race"
                : tabIdx === 4 ? "chain"
                : ""
        if (!key) return "none"
        if (root.isLensBusy(key) || (root.sweepRunning && (root.sweepActiveKey === key || root.sweepQueue.indexOf(key) >= 0)))
            return "running"
        var p = root.sharedPrompt.trim()
        if (p.length > 0 && root.lensPromptMap[key] === p)
            return "ready"
        return "idle"
    }

    function markLensPromptReady(key, promptText) {
        var next = {
            logit: root.lensPromptMap.logit || "",
            jacobian: root.lensPromptMap.jacobian || "",
            race: root.lensPromptMap.race || "",
            chain: root.lensPromptMap.chain || ""
        }
        next[key] = String(promptText || root.analyzedPrompt || root.sharedPrompt || "").trim()
        root.lensPromptMap = next
    }

    function runSingleLens(key, promptText, racePos, raceCands) {
        var p = String(promptText !== undefined ? promptText : root.sharedPrompt).trim()
        if (p.length === 0) return false
        root.sharedPrompt = p
        if (sharedPromptInput.text !== p) sharedPromptInput.text = p
        if (!root.swapDonorCustom && swapDonorPrompt.text !== p) swapDonorPrompt.text = p
        root.analyzedPrompt = p
        if (key === "logit") {
            if (engine.logitLensBusy) return false
            engine.runLogitLens(root.modelId, p, root.logitTopKVal, 48, [])
            return true
        }
        if (key === "jacobian") {
            if (engine.jacobianLensBusy) return false
            jacCanvas.displayMode = root.jacMode
            if (root.jacMode === "grid") {
                engine.runJacobianGrid(root.modelId, p, root.jacGridLens, 10,
                                       root.jacGridGenTokens, root.jacGridHubStrip, 1)
            } else {
                engine.runJacobianLens(root.modelId, p, root.jacMode,
                                       root.srcLayerVal, root.dstLayerVal, -1,
                                       root.jacRankVal, 8, 1e-3, true)
            }
            return true
        }
        if (key === "race") {
            if (engine.raceBusy) return false
            var pos = (racePos !== undefined && racePos !== null) ? Number(racePos) : -1
            var cands = (raceCands !== undefined && raceCands !== null) ? raceCands : []
            engine.runLogitRace(root.modelId, p, pos, cands)
            return true
        }
        if (key === "chain") {
            if (engine.thoughtChainBusy) return false
            engine.runThoughtChain(root.modelId, p, root.chainMaxThoughts, root.chainIncludeXi, -1)
            return true
        }
        return false
    }

    function stopLensSweep() {
        root.sweepRunning = false
        root.sweepAwaitingIdle = false
        root.sweepActiveKey = ""
        root.sweepQueue = []
        root.pendingRacePos = -1
        root.pendingRaceCands = []
    }

    function requestSelectedGridCellReads() {
        if (root.jacMode !== "grid" || !jacCanvas.hasGridData || !root.jacShowArcs)
            return
        var sc = jacCanvas.selectedGridCell
        if (!sc || sc.layer === undefined || sc.pos === undefined)
            return
        engine.fetchJacobianCellReads(root.modelId, Number(sc.layer), Number(sc.pos), root.jacReadsScope)
    }

    function togglePinGridToken(tokId, tokText) {
        var id = Number(tokId)
        if (isNaN(id) || id < 0) return
        var exists = false
        var list = root.jacPinnedChips ? root.jacPinnedChips.slice() : []
        for (var i = 0; i < list.length; ++i) {
            if (Number(list[i].id) === id) { exists = true; break }
        }
        if (!exists) {
            list.push({ id: id, text: String(tokText || "") })
            root.jacPinnedChips = list
        }
        if (jacCanvas.hasPinnedToken && jacCanvas.pinnedTokenId === id) {
            jacCanvas.clearPinnedToken()
        } else {
            jacCanvas.pinGridToken(id, String(tokText || ""))
            if (jacCanvas.hasGridData)
                engine.fetchJacobianRanks(root.modelId, id)
        }
    }

    function removePinGridChip(tokId) {
        var id = Number(tokId)
        var list = []
        for (var i = 0; i < root.jacPinnedChips.length; ++i) {
            if (Number(root.jacPinnedChips[i].id) !== id) list.push(root.jacPinnedChips[i])
        }
        root.jacPinnedChips = list
        if (jacCanvas.hasPinnedToken && jacCanvas.pinnedTokenId === id)
            jacCanvas.clearPinnedToken()
    }

    function formatWriteStrength(x) {
        var v = Number(x || 0)
        if (v < 1.5) return (v * 100).toFixed(0) + "%"
        return v.toFixed(1) + "×"
    }

    function dispatchNextSweepLens() {
        if (!root.sweepRunning) return
        if (!root.sweepQueue || root.sweepQueue.length === 0) {
            root.stopLensSweep()
            return
        }
        var key = root.sweepQueue[0]
        root.sweepQueue = root.sweepQueue.slice(1)
        root.sweepActiveKey = key
        root.sweepAwaitingIdle = false
        var started = false
        if (key === "race") {
            started = root.runSingleLens("race", root.analyzedPrompt, root.pendingRacePos, root.pendingRaceCands)
            root.pendingRacePos = -1
            root.pendingRaceCands = []
        } else {
            started = root.runSingleLens(key, root.analyzedPrompt)
        }
        if (started && root.isLensBusy(key)) {
            root.sweepAwaitingIdle = true
        } else {
            root.sweepCompleted = Math.min(root.sweepTotal, root.sweepCompleted + 1)
            root.sweepActiveKey = ""
            if (root.sweepQueue.length > 0) Qt.callLater(root.dispatchNextSweepLens)
            else root.stopLensSweep()
        }
    }

    function runAllLenses(promptText, firstKey, racePos, raceCands) {
        var p = String(promptText !== undefined ? promptText : root.sharedPrompt).trim()
        if (p.length === 0) return
        root.sharedPrompt = p
        if (sharedPromptInput.text !== p) sharedPromptInput.text = p
        if (!root.swapDonorCustom && swapDonorPrompt.text !== p) swapDonorPrompt.text = p

        var activeKey = firstKey || (
            root.activeLensTab === 0 ? "logit"
            : root.activeLensTab === 1 ? "jacobian"
            : root.activeLensTab === 3 ? "race"
            : root.activeLensTab === 4 ? "chain"
            : "logit"
        )
        var baseOrder = ["logit", "race", "jacobian", "chain"]
        var order = [activeKey]
        for (var i = 0; i < baseOrder.length; ++i) {
            if (baseOrder[i] !== activeKey) order.push(baseOrder[i])
        }
        root.analyzedPrompt = p
        root.pendingRacePos = (racePos !== undefined && racePos !== null) ? Number(racePos) : -1
        root.pendingRaceCands = (raceCands !== undefined && raceCands !== null) ? raceCands : []
        root.sweepQueue = order
        root.sweepTotal = order.length
        root.sweepCompleted = 0
        root.sweepRunning = true
        root.sweepAwaitingIdle = false
        root.sweepActiveKey = ""
        root.dispatchNextSweepLens()
    }

    // Outbound signals for cross-page orchestration (e.g., ModelWorkspace -> Autobrane)
    signal overlayThoughtChainOnAutobrane(var chainResult)
    signal jumpAutobraneToLayer(int modelLayer)
    signal openAutobraneTab()

    // Swap (Interchange Activation Patching x 256D Brane) state
    property string swapDirection: "donor_to_receiver"   // "donor_to_receiver" | "receiver_to_donor"
    property string swapSubspaceMode: "full"             // "full" | "brane_only" | "oob_only"
    property var swapData: null
    property var swapInspectData: null
    property var swapCellMap: ({})
    property int selectedSwapLayer: -1
    property int selectedSwapPos: -1
    property int hoverSwapLayerIdx: -1
    property int hoverSwapPosIdx: -1
    property real hoverSwapMouseX: 0
    property real hoverSwapMouseY: 0

    // Logit Race state
    property var raceData: null
    property int activeRaceStep: 0
    property bool raceShowBraneSplit: true
    property bool racePlaying: false

    // Thought Chain state
    property int chainMaxThoughts: 8
    property bool chainIncludeXi: true
    property var chainData: null
    property string selectedChainNodeId: ""
    property string hoverChainNodeId: ""

    readonly property var selectedSwapCellSummary: {
        if (!root.swapData || root.selectedSwapLayer < 0 || root.selectedSwapPos < 0)
            return null
        var k = String(root.selectedSwapLayer) + ":" + String(root.selectedSwapPos)
        return root.swapCellMap[k] || null
    }

    readonly property var hoveredSwapCell: {
        if (!root.swapData || root.hoverSwapLayerIdx < 0 || root.hoverSwapPosIdx < 0)
            return null
        var layers = root.swapData.layers || []
        if (root.hoverSwapLayerIdx >= layers.length)
            return null
        var k = String(layers[root.hoverSwapLayerIdx]) + ":" + String(root.hoverSwapPosIdx)
        return root.swapCellMap[k] || null
    }

    readonly property var activeRaceStepObj: {
        if (!root.raceData || !root.raceData.steps || root.raceData.steps.length === 0)
            return null
        var idx = Math.max(0, Math.min(root.raceData.steps.length - 1, root.activeRaceStep))
        return root.raceData.steps[idx]
    }

    readonly property bool chainHasBraneNodes: {
        if (!root.chainData || !root.chainData.nodes)
            return false
        var nodes = root.chainData.nodes
        for (var i = 0; i < nodes.length; ++i) {
            if (Boolean(nodes[i].has_brane_pos))
                return true
        }
        return false
    }

    readonly property var selectedChainNode: {
        if (!root.chainData || !root.chainData.nodes || !root.selectedChainNodeId)
            return null
        var nodes = root.chainData.nodes
        for (var i = 0; i < nodes.length; ++i) {
            if (nodes[i].id === root.selectedChainNodeId)
                return nodes[i]
        }
        return null
    }

    readonly property var selectedChainOutgoing: {
        if (!root.chainData || !root.chainData.edges || !root.selectedChainNodeId)
            return []
        var out = []
        var edges = root.chainData.edges
        for (var i = 0; i < edges.length; ++i) {
            if (edges[i].src_id === root.selectedChainNodeId)
                out.push(edges[i])
        }
        out.sort(function(a, b) { return Math.abs(b.causal_effect || 0) - Math.abs(a.causal_effect || 0) })
        return out
    }

    readonly property var selectedChainIncoming: {
        if (!root.chainData || !root.chainData.edges || !root.selectedChainNodeId)
            return []
        var inc = []
        var edges = root.chainData.edges
        for (var i = 0; i < edges.length; ++i) {
            if (edges[i].dst_id === root.selectedChainNodeId)
                inc.push(edges[i])
        }
        inc.sort(function(a, b) { return Math.abs(b.causal_effect || 0) - Math.abs(a.causal_effect || 0) })
        return inc
    }

    function launchLogitRace(promptText, tokenPos, candidateIds) {
        var p = (promptText !== undefined && promptText !== null && String(promptText).trim().length > 0)
                ? String(promptText).trim()
                : root.sharedPrompt
        root.activeLensTab = 3
        root.runAllLenses(p, "race", tokenPos, candidateIds)
    }

    function launchThoughtChain(promptText) {
        var p = (promptText !== undefined && promptText !== null && String(promptText).trim().length > 0)
                ? String(promptText).trim()
                : root.sharedPrompt
        root.activeLensTab = 4
        root.runAllLenses(p, "chain", -1, [])
    }

    function cleanTok(t) {
        if (t === undefined || t === null) return "∅"
        var s = String(t).replace(/\n/g, "↵").replace(/\r/g, "").replace(/\t/g, "⇥")
        return s.length > 0 ? s : "∅"
    }

    function signedFixed(v, digits) {
        var n = Number(v || 0)
        var d = digits !== undefined ? digits : 2
        if (n > 0) return "+" + n.toFixed(d)
        if (n < 0) return "−" + Math.abs(n).toFixed(d)
        return n.toFixed(d)
    }

    function chainNodeLabel(nodeId) {
        if (!root.chainData || !root.chainData.nodes) return nodeId || ""
        var nodes = root.chainData.nodes
        for (var i = 0; i < nodes.length; ++i) {
            if (nodes[i].id === nodeId)
                return nodes[i].label || nodeId
        }
        return nodeId || ""
    }

    function roundedRectPath(ctx, x, y, w, h, r) {
        ctx.beginPath()
        ctx.rect(x, y, w, h)
        ctx.closePath()
    }

    function drawArrowHead(ctx, tipX, tipY, angle, size, fillCss) {
        ctx.save()
        ctx.fillStyle = fillCss
        ctx.beginPath()
        ctx.moveTo(tipX, tipY)
        ctx.lineTo(tipX - size * Math.cos(angle - 0.42), tipY - size * Math.sin(angle - 0.42))
        ctx.lineTo(tipX - size * Math.cos(angle + 0.42), tipY - size * Math.sin(angle + 0.42))
        ctx.closePath()
        ctx.fill()
        ctx.restore()
    }

    function swapHeatRgb(rec) {
        var v = Number(rec || 0)
        if (theme.lightMode) {
            // Daylight Matte Stone bipolar heat scale: #DAD9D2 (0) -> Cerulean (<0) / Ochre-Amber (>0)
            var b0r = 218, b0g = 217, b0b = 210
            if (v < 0) {
                var uL = Math.min(1.0, Math.abs(v))
                var tL = Math.pow(uL, 0.72)
                return [Math.round(b0r + (18 - b0r) * tL), Math.round(b0g + (130 - b0g) * tL), Math.round(b0b + (198 - b0b) * tL)]
            }
            var pL = Math.min(1.0, Math.max(0.0, v))
            if (pL < 0.08) return [b0r, b0g, b0b]
            if (pL < 0.65) {
                var aL = (pL - 0.08) / 0.57
                return [Math.round(b0r + (217 - b0r) * aL), Math.round(b0g + (140 - b0g) * aL), Math.round(b0b + (22 - b0b) * aL)]
            }
            var cL = (pL - 0.65) / 0.35
            return [Math.round(217 + (175 - 217) * cL), Math.round(140 + (78 - 140) * cL), Math.round(22 + (6 - 22) * cL)]
        }
        // Obsidian Dark bipolar heat scale: #0B0B10 (0) -> Slate-Cyan (<0) / Amber -> Bone White (>0)
        if (v < 0) {
            var u = Math.min(1.0, Math.abs(v))
            var r0 = 11, g0 = 11, b0 = 16
            var r2 = 56, g2 = 189, b2 = 248
            var f = Math.pow(u, 0.75)
            return [Math.round(r0 + (r2 - r0) * f), Math.round(g0 + (g2 - g0) * f), Math.round(b0 + (b2 - b0) * f)]
        }
        var p = Math.min(1.0, Math.max(0.0, v))
        if (p < 0.08) return [11, 11, 16]
        if (p < 0.75) {
            var a = (p - 0.08) / 0.67
            return [Math.round(16 + (245 - 16) * a), Math.round(15 + (158 - 15) * a), Math.round(18 + (11 - 18) * a)]
        }
        var d = (p - 0.75) / 0.25
        return [Math.round(245 + (254 - 245) * d), Math.round(158 + (249 - 158) * d), Math.round(11 + (231 - 11) * d)]
    }

    Connections {
        target: theme
        function onChanged() {
            swapCanvas.requestPaint()
            raceWalkCanvas.requestPaint()
            raceStripCanvas.requestPaint()
            chainCanvas.requestPaint()
        }
    }

    function depthGradientCss(frac) {
        var t = Math.max(0, Math.min(1, frac))
        var stops = [
            [129, 140, 248],  // indigo
            [168, 85,  247],  // purple
            [236, 72,  153],  // magenta
            [251, 191, 36]    // gold
        ]
        var seg = t * (stops.length - 1)
        var i0 = Math.min(stops.length - 2, Math.floor(seg))
        var u = seg - i0
        var c0 = stops[i0], c1 = stops[i0 + 1]
        var r = Math.round(c0[0] + (c1[0] - c0[0]) * u)
        var g = Math.round(c0[1] + (c1[1] - c0[1]) * u)
        var b = Math.round(c0[2] + (c1[2] - c0[2]) * u)
        return "rgb(" + r + "," + g + "," + b + ")"
    }

    onActiveLensTabChanged: {
        if (activeLensTab === 2) swapCanvas.requestPaint()
        if (activeLensTab === 3) {
            raceWalkCanvas.requestPaint()
            raceStripCanvas.requestPaint()
        }
        if (activeLensTab === 4) chainCanvas.requestPaint()
        if (activeLensTab !== 3 && root.racePlaying) root.racePlaying = false
    }

    onActiveRaceStepChanged: {
        raceWalkCanvas.requestPaint()
        raceStripCanvas.requestPaint()
    }

    onRaceShowBraneSplitChanged: {
        raceWalkCanvas.requestPaint()
    }

    Timer {
        id: racePlayTimer
        interval: 220
        repeat: true
        running: root.racePlaying && root.activeLensTab === 3
        onTriggered: {
            var steps = (root.raceData && root.raceData.steps) ? root.raceData.steps : []
            if (steps.length <= 1) {
                root.racePlaying = false
                return
            }
            if (root.activeRaceStep + 1 < steps.length) {
                root.activeRaceStep = root.activeRaceStep + 1
            } else {
                root.racePlaying = false
            }
        }
    }

    component TechStepper: Rectangle {
        id: stp
        property string prefix: ""
        property int value: 0
        property int minVal: 0
        property int maxVal: 63
        property string specialMinText: ""
        signal stepped(int nextVal)
        height: 24
        implicitWidth: stpRow.implicitWidth + 8
        radius: 0
        color: root.cellCol
        border.width: 1; border.color: root.borderCol
        Row {
            id: stpRow
            anchors.centerIn: parent
            spacing: 4
            Text {
                visible: stp.prefix.length > 0
                text: stp.prefix
                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                anchors.verticalCenter: parent.verticalCenter
            }
            Rectangle {
                width: 18; height: 18; radius: 0
                color: root.panelCol; border.width: 1; border.color: root.borderCol
                Text { anchors.centerIn: parent; text: "−"; font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: stp.stepped(Math.max(stp.minVal, stp.value - 1))
                }
            }
            Text {
                text: (stp.specialMinText.length > 0 && stp.value === stp.minVal) ? stp.specialMinText : String(stp.value)
                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                anchors.verticalCenter: parent.verticalCenter
                width: 24; horizontalAlignment: Text.AlignHCenter
            }
            Rectangle {
                width: 18; height: 18; radius: 0
                color: root.panelCol; border.width: 1; border.color: root.borderCol
                Text { anchors.centerIn: parent; text: "+"; font.family: "monospace"; font.pixelSize: 12; color: theme.textPrimary }
                MouseArea {
                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                    onClicked: stp.stepped(Math.min(stp.maxVal, stp.value + 1))
                }
            }
        }
    }

    component TechPill: Rectangle {
        id: tp
        property string text: ""
        property bool active: false
        property color activeColor: root.secondaryCol
        property bool interactive: true
        signal clicked()
        function click() { if (tp.interactive && tp.enabled) tp.clicked() }
        height: 24
        implicitWidth: tpLbl.implicitWidth + 14
        radius: 0
        color: active ? Qt.rgba(activeColor.r, activeColor.g, activeColor.b, 0.22) : root.cellCol
        border.width: 1
        border.color: active ? activeColor : root.borderCol
        opacity: enabled ? 1.0 : 0.45
        Text {
            id: tpLbl
            anchors.centerIn: parent
            text: tp.text
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: tp.active
            color: tp.active ? theme.textPrimary : theme.textMuted
        }
        MouseArea {
            anchors.fill: parent
            enabled: tp.interactive && tp.enabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: tp.clicked()
        }
    }

    ListModel {
        id: modularWidgets
        ListElement { title: "4-Depth Logit Race";      wtype: "logit_race";        w: 440; h: 260; wx: 12;  wy: 12 }
        ListElement { title: "Attractor Monitor";       wtype: "attractor_monitor"; w: 440; h: 260; wx: 468; wy: 12 }
        ListElement { title: "64-Bin Causal Spectrum";  wtype: "causal_spectrum";   w: 440; h: 260; wx: 12;  wy: 288 }
        ListElement { title: "3D Phase Portrait";       wtype: "phase_portrait";    w: 440; h: 260; wx: 468; wy: 288 }
    }

    Connections {
        target: engine
        function onLensBusyChanged() {
            if (root.sweepRunning && root.sweepAwaitingIdle && root.sweepActiveKey.length > 0 &&
                !root.isLensBusy(root.sweepActiveKey)) {
                root.sweepAwaitingIdle = false
                root.sweepCompleted = Math.min(root.sweepTotal, root.sweepCompleted + 1)
                root.sweepActiveKey = ""
                if (root.sweepQueue.length > 0) Qt.callLater(root.dispatchNextSweepLens)
                else root.stopLensSweep()
            }
        }
        function onLogitLensReady(mid, result) {
            if (mid === root.modelId) {
                logitCanvas.setResult(result)
                root.markLensPromptReady("logit", result && result.prompt ? result.prompt : root.analyzedPrompt)
            }
        }
        function onJacobianLensReady(mid, result) {
            if (mid === root.modelId) {
                jacCanvas.setResult(result)
                root.markLensPromptReady("jacobian", result && result.prompt ? result.prompt : root.analyzedPrompt)
            }
        }
        function onJacobianGridReady(mid, result) {
            if (mid !== root.modelId) return
            jacCanvas.setGridResult(result)
            root.markLensPromptReady("jacobian", root.analyzedPrompt || root.sharedPrompt)
            if (jacCanvas.hasPinnedToken) {
                engine.fetchJacobianRanks(root.modelId, jacCanvas.pinnedTokenId)
            }
            if (!root.sweepRunning) {
                Qt.callLater(root.requestSelectedGridCellReads)
            }
        }
        function onJacobianRanksReady(mid, result) {
            if (mid === root.modelId) {
                jacCanvas.setRankResult(result)
            }
        }
        function onJacobianCellReadsReady(mid, result) {
            if (mid === root.modelId) {
                jacCanvas.setCellReads(result)
            }
        }
        function onJacobianPinTokenized(mid, result) {
            if (mid !== root.modelId || !result || !result.candidates) return
            var cands = result.candidates
            if (cands.length === 0) return
            var pick = cands[0]
            for (var i = 0; i < cands.length; ++i) {
                if (Number(cands[i].n_pieces || 1) === 1) { pick = cands[i]; break }
            }
            root.togglePinGridToken(Number(pick.id), String(pick.text || ""))
        }
        function onSwapPatchReady(mid, result) {
            if (mid !== root.modelId) return
            root.swapData = result
            if (result && result.subspace_mode)
                root.swapSubspaceMode = String(result.subspace_mode)
            if (result && result.direction)
                root.swapDirection = String(result.direction)
            root.swapInspectData = null
            var map = {}
            var cells = (result && result.cells) ? result.cells : []
            var bestLayer = -1
            var bestPos = -1
            var bestAbs = -1.0
            for (var i = 0; i < cells.length; ++i) {
                var c = cells[i]
                map[String(c.layer) + ":" + String(c.pos)] = c
                if (!c.skipped_identical) {
                    var mag = Math.abs(Number(c.recovery || 0))
                    if (mag > bestAbs) {
                        bestAbs = mag
                        bestLayer = Number(c.layer)
                        bestPos = Number(c.pos)
                    }
                }
            }
            if (bestLayer < 0 && cells.length > 0) {
                bestLayer = Number(cells[cells.length - 1].layer)
                bestPos = Number(cells[cells.length - 1].pos)
            }
            root.swapCellMap = map
            root.selectedSwapLayer = bestLayer
            root.selectedSwapPos = bestPos
            root.hoverSwapLayerIdx = -1
            root.hoverSwapPosIdx = -1
            swapCanvas.requestPaint()
        }
        function onSwapCellInspected(mid, result) {
            if (mid !== root.modelId) return
            root.swapInspectData = result
            if (result && result.layer !== undefined)
                root.selectedSwapLayer = Number(result.layer)
            if (result && result.pos !== undefined)
                root.selectedSwapPos = Number(result.pos)
            swapCanvas.requestPaint()
        }
        function onLogitRaceReady(mid, result) {
            if (mid !== root.modelId) return
            root.racePlaying = false
            root.raceData = result
            root.markLensPromptReady("race", result && result.prompt ? result.prompt : root.analyzedPrompt)
            var steps = (result && result.steps) ? result.steps : []
            root.activeRaceStep = steps.length > 0 ? steps.length - 1 : 0
            raceWalkCanvas.requestPaint()
            raceStripCanvas.requestPaint()
        }
        function onThoughtChainReady(mid, result) {
            if (mid !== root.modelId) return
            root.chainData = result
            root.markLensPromptReady("chain", result && result.prompt ? result.prompt : root.analyzedPrompt)
            root.hoverChainNodeId = ""
            var nodes = (result && result.nodes) ? result.nodes : []
            var pickId = ""
            for (var i = 0; i < nodes.length; ++i) {
                if (nodes[i].kind === "output") {
                    pickId = nodes[i].id
                    break
                }
            }
            if (!pickId && nodes.length > 0)
                pickId = nodes[0].id
            root.selectedChainNodeId = pickId
            chainCanvas.requestPaint()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── LENS SUB-TAB BAR (SINGLE WORDS ONLY · VERBOSE HOVER TOOLTIPS) ───────────────────
        Rectangle {
            Layout.fillWidth: true; Layout.preferredHeight: 36
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 4
                Row {
                    spacing: -1
                    Repeater {
                        model: [
                            { label: qsTr("Logit"),    obj: "lensTab_logit",    head: qsTr("LOGIT LENS & 3D J-VOLUME"),
                              tip: qsTr("Project every intermediate layer through the unembedding head; click rows to pin rank heatmaps or orbit the 3D probability spine.") },
                            { label: qsTr("Jacobian"), obj: "lensTab_jacobian", head: qsTr("JACOBIAN LENS (GPU JVP)"),
                              tip: qsTr("Computes exact Jacobian-vector products on GPU to inspect singular-value and Lyapunov contraction spectra across layers.") },
                            { label: qsTr("Swap"),     obj: "lensTab_swap",     head: qsTr("SWAP INTERCHANGE PATCHING"),
                              tip: qsTr("Contrastive (layer × token) causal recovery heatmap across Full Δh, 256D Brane, or OOB h⊥ subspaces with 1-click Sculpt Pin arming.") },
                            { label: qsTr("Race"),     obj: "lensTab_race",     head: qsTr("LOGIT RACE 2D MARGIN WALK"),
                              tip: qsTr("Exact telescoping linear residual-ledger walk decomposing winner vs rival margins layer-by-layer into 256D Brane, h⊥, and ξ contributions.") },
                            { label: qsTr("Chain"),    obj: "lensTab_chain",    head: qsTr("THOUGHT CHAIN CAUSAL GRAPH"),
                              tip: qsTr("Multi-layer stream knockouts with matched-norm random controls; hover any node to lesion downstream sparklines or overlay arcs in 3D.") },
                            { label: qsTr("Live"),     obj: "lensTab_live",     head: qsTr("LIVE LENS CANVAS"),
                              tip: qsTr("Real-time streaming residual lens fed directly from live daemon generation taps.") }
                        ]
                        delegate: StudioButton {
                            required property var modelData
                            required property int index
                            readonly property string lensState: root.lensStatusForTab(index)
                            objectName: modelData.obj
                            text: modelData.label
                            tipHeading: modelData.head
                            tip: modelData.tip
                            active: root.activeLensTab === index
                            solidActive: true
                            compact: true
                            onClicked: root.activeLensTab = index

                            Rectangle {
                                visible: parent.lensState === "ready" || parent.lensState === "running"
                                width: 5; height: 5; radius: 0
                                anchors.top: parent.top; anchors.right: parent.right
                                anchors.topMargin: 2; anchors.rightMargin: 2
                                color: parent.lensState === "running" ? theme.amber : theme.emerald
                            }
                        }
                    }
                }
                Item { Layout.fillWidth: true }
            }
        }

        // ── UNIFIED SINGLE-PROMPT BAR ───────────────────────────────────────────────────────
        Rectangle {
            visible: root.isSinglePromptTab
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 12
                spacing: 6

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 26; clip: true
                    radius: 0; color: root.cellCol
                    border.width: 1
                    border.color: sharedPromptInput.activeFocus ? theme.borderStrong : root.borderCol
                    TextInput {
                        id: sharedPromptInput
                        objectName: "sharedLensPrompt"
                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                        text: root.sharedPrompt
                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                        onTextEdited: {
                            root.sharedPrompt = text
                            if (!root.swapDonorCustom) swapDonorPrompt.text = text
                        }
                        onAccepted: if (!root.anySingleLensBusy && !root.sweepRunning) root.runAllLenses(text)
                    }
                }
                StudioButton {
                    objectName: "runAllLensesBtn"
                    iconName: root.sweepRunning ? "ic_spin" : "ic_play"
                    text: root.sweepRunning
                          ? (Math.min(root.sweepTotal, root.sweepCompleted + 1) + "/" + root.sweepTotal)
                          : qsTr("Run")
                    primary: true; compact: true
                    enabled: !root.sweepRunning && !root.anySingleLensBusy && root.sharedPrompt.trim().length > 0
                    tipHeading: qsTr("ANALYZE ALL SINGLE-PROMPT LENSES")
                    tip: qsTr("Run this prompt sequentially across Logit, Race, Jacobian, and Thought Chain lenses.")
                    onClicked: root.runAllLenses(sharedPromptInput.text)
                }
                StudioButton {
                    visible: root.sweepRunning
                    compact: true
                    iconName: "ic_close"
                    accent: theme.amber
                    tipHeading: qsTr("STOP QUEUE")
                    tip: qsTr("Stop queued lenses after the active pass finishes.")
                    onClicked: root.stopLensSweep()
                }
            }
        }

        StackLayout {
            Layout.fillWidth: true; Layout.fillHeight: true
            currentIndex: root.activeLensTab

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 0: LOGIT LENS (2D Grid + Pinned Rank Heatmap + 3D J-Volume + Top-K Drawer)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 40
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 8
                            Row {
                                spacing: 4
                                TechPill {
                                    objectName: "logitGridModeBtn"
                                    text: qsTr("2D GRID")
                                    active: !logitCanvas.volumeMode
                                    activeColor: root.secondaryCol
                                    onClicked: logitCanvas.volumeMode = false
                                }
                                TechPill {
                                    objectName: "logitVolumeModeBtn"
                                    text: qsTr("3D VOLUME")
                                    active: logitCanvas.volumeMode
                                    activeColor: "#FBBF24"
                                    onClicked: logitCanvas.volumeMode = true
                                }
                            }
                            Rectangle {
                                objectName: "logitPinnedChip"
                                visible: logitCanvas.hasPinnedToken
                                height: 24
                                implicitWidth: pinChipTxt.implicitWidth + 16
                                radius: 0
                                color: Qt.rgba(0.96, 0.62, 0.04, 0.22)
                                border.width: 1; border.color: theme.amber
                                Text {
                                    id: pinChipTxt
                                    anchors.centerIn: parent
                                    text: qsTr("PINNED: \"%1\" ×").arg(root.cleanTok(logitCanvas.pinnedTokenText))
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: theme.amber
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: logitCanvas.clearPinnedToken()
                                }
                            }
                            TechStepper {
                                prefix: "TOP-K"
                                value: root.logitTopKVal; minVal: 3; maxVal: 16
                                onStepped: function(v) { root.logitTopKVal = v }
                            }
                            Item { Layout.fillWidth: true }
                            StudioButton {
                                objectName: "runLogitBtn"
                                compact: true; quiet: true
                                accent: root.accentCol
                                enabled: !engine.logitLensBusy && !root.sweepRunning
                                text: engine.logitLensBusy ? qsTr("Running…") : qsTr("Re-run logit lens")
                                onClicked: root.runSingleLens("logit")
                            }
                        }
                    }

                    LogitLensCanvas {
                        id: logitCanvas
                        Layout.fillWidth: true; Layout.fillHeight: true
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: theme.well
                    }
                }

                // Right Cell Top-K Inspector Drawer
                Rectangle {
                    Layout.preferredWidth: 270; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 8
                        Text { text: qsTr("Top K at selected cell"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }
                        Text {
                            readonly property var sc: logitCanvas.selectedCell
                            text: logitCanvas.hasData
                                  ? qsTr("%1 · pos %2 \"%3\"\nH(L)=%4 · KL→Fin=%5\nClick any row to pin rank heatmap.")
                                    .arg(sc.layerLabel || "—")
                                    .arg(sc.pos !== undefined ? sc.pos : 0)
                                    .arg(sc.promptToken || "")
                                    .arg((sc.entropy || 0).toFixed(3))
                                    .arg((sc.klToFinal || 0).toFixed(3))
                                  : qsTr("Click any cell in the heatmap to inspect its full vocabulary distribution.")
                            font.pixelSize: 11; color: theme.textMuted
                            wrapMode: Text.WordWrap; Layout.fillWidth: true
                        }
                        Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }
                        ListView {
                            Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                            spacing: 4
                            model: logitCanvas.selectedCell.topK || []
                            delegate: Rectangle {
                                id: topKRow
                                required property var modelData
                                required property int index
                                readonly property bool isPinned: logitCanvas.hasPinnedToken && logitCanvas.pinnedTokenId === Number(modelData.id)
                                width: ListView.view ? ListView.view.width : 0
                                height: 28; radius: 0
                                color: isPinned ? Qt.rgba(0.06, 0.72, 0.51, 0.18) : root.cellCol
                                border.width: 1
                                border.color: isPinned ? "#FBBF24" : root.borderCol
                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: parent.width * Math.min(1.0, modelData.prob || 0)
                                    color: topKRow.isPinned
                                           ? Qt.rgba(0.98, 0.75, 0.14, 0.30)
                                           : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                    radius: 0
                                }
                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 6
                                    Text {
                                        text: "#" + (topKRow.index + 1)
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: topKRow.isPinned ? "#FDE68A" : theme.textMuted
                                    }
                                    Text {
                                        text: JSON.stringify(topKRow.modelData.text || "")
                                        font.family: "monospace"; font.pixelSize: 12
                                        color: topKRow.isPinned ? "#FEF08A" : theme.textPrimary
                                        Layout.fillWidth: true; elide: Text.ElideRight
                                    }
                                    Text {
                                        visible: topKRow.isPinned
                                        text: "PIN"
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: theme.amber
                                    }
                                    Text {
                                        text: ((topKRow.modelData.prob || 0) * 100).toFixed(1) + "%"
                                        font.pixelSize: 13; font.weight: Font.DemiBold
                                        color: theme.textPrimary
                                    }
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (topKRow.isPinned) {
                                            logitCanvas.clearPinnedToken()
                                        } else {
                                            logitCanvas.pinToken(Number(topKRow.modelData.id), String(topKRow.modelData.text || ""))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 1: JACOBIAN LENS (Layer x Token Readout Grid + Spectrum + Token Causal + R-S)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 40
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 6
                            Text { text: qsTr("Mode:"); font.pixelSize: 11; color: theme.textMuted }
                            Repeater {
                                model: [
                                    { id: "grid",         label: qsTr("Grid") },
                                    { id: "spectrum",     label: qsTr("Spectrum") },
                                    { id: "token_causal", label: qsTr("Token causal") },
                                    { id: "rs_lens",      label: qsTr("R-S lens") }
                                ]
                                delegate: Rectangle {
                                    readonly property bool on: root.jacMode === modelData.id
                                    height: 24; width: jmTxt.implicitWidth + 12; radius: 0
                                    color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                                    border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                                    Text { id: jmTxt; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 11; color: on ? theme.textPrimary : theme.textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: { root.jacMode = modelData.id; jacCanvas.displayMode = modelData.id }
                                    }
                                }
                            }

                            // ── Grid-mode controls ───────────────────────────────────────────
                            Rectangle {
                                visible: root.jacMode === "grid"
                                height: 24; width: jacGridLensTxt.implicitWidth + 12; radius: 0
                                color: root.jacGridLens === "jacobian"
                                       ? Qt.rgba(0.23, 0.54, 0.90, 0.26)
                                       : root.cellCol
                                border.width: 1
                                border.color: root.jacGridLens === "jacobian" ? "#3B8AE6" : root.borderCol
                                Text {
                                    id: jacGridLensTxt
                                    anchors.centerIn: parent
                                    text: root.jacGridLens === "jacobian" ? qsTr("J-Lens") : qsTr("Logit")
                                    font.family: "monospace"; font.pixelSize: 11
                                    color: theme.textPrimary
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        root.jacGridLens = (root.jacGridLens === "jacobian") ? "logit" : "jacobian"
                                        if (jacCanvas.hasGridData && !engine.jacobianLensBusy)
                                            root.runSingleLens("jacobian")
                                    }
                                }
                            }
                            Rectangle {
                                visible: root.jacMode === "grid" && root.jacGridLens === "jacobian"
                                height: 24; width: jacHubTxt.implicitWidth + 10; radius: 0
                                color: root.jacGridHubStrip
                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.20)
                                       : root.cellCol
                                border.width: 1
                                border.color: root.jacGridHubStrip ? root.accentCol : root.borderCol
                                Text {
                                    id: jacHubTxt
                                    anchors.centerIn: parent
                                    text: root.jacGridHubStrip ? qsTr("hub-strip") : qsTr("raw J")
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: root.jacGridHubStrip ? theme.textPrimary : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        root.jacGridHubStrip = !root.jacGridHubStrip
                                        if (jacCanvas.hasGridData && !engine.jacobianLensBusy)
                                            root.runSingleLens("jacobian")
                                    }
                                }
                            }
                            TechStepper {
                                visible: root.jacMode === "grid"
                                prefix: "+GEN"
                                value: root.jacGridGenTokens; minVal: 0; maxVal: 16
                                onStepped: function(v) { root.jacGridGenTokens = v }
                            }

                            // ── Classic JVP controls (Spectrum / Token causal / R-S) ─────────
                            TechStepper {
                                visible: root.jacMode !== "grid"
                                prefix: "SRC L"
                                value: root.srcLayerVal; minVal: 0; maxVal: 63
                                onStepped: function(v) { root.srcLayerVal = v }
                            }
                            TechStepper {
                                visible: root.jacMode !== "grid"
                                prefix: "→ DST L"
                                value: root.dstLayerVal; minVal: -1; maxVal: 63; specialMinText: "END"
                                onStepped: function(v) { root.dstLayerVal = v }
                            }
                            TechStepper {
                                prefix: "RANK"
                                visible: root.jacMode === "spectrum"
                                value: root.jacRankVal; minVal: 2; maxVal: 24
                                onStepped: function(v) { root.jacRankVal = v }
                            }
                            Rectangle {
                                visible: root.jacMode === "token_causal"
                                height: 24; width: jacShareTxt.implicitWidth + 14; radius: 0
                                color: root.jacCausalShareMode
                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24)
                                       : root.cellCol
                                border.width: 1
                                border.color: root.jacCausalShareMode ? root.accentCol : root.borderCol
                                Text {
                                    id: jacShareTxt
                                    anchors.centerIn: parent
                                    text: root.jacCausalShareMode ? qsTr("% share") : qsTr("raw ‖J‖")
                                    font.family: "monospace"; font.pixelSize: 11
                                    color: root.jacCausalShareMode ? theme.textPrimary : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.jacCausalShareMode = !root.jacCausalShareMode
                                }
                            }
                            Rectangle {
                                visible: root.jacMode === "grid" || root.jacMode === "token_causal"
                                height: 24; width: jacArcsTxt.implicitWidth + 12; radius: 0
                                color: root.jacShowArcs
                                       ? Qt.rgba(0.96, 0.62, 0.04, 0.22)
                                       : root.cellCol
                                border.width: 1
                                border.color: root.jacShowArcs ? theme.amber : root.borderCol
                                Text {
                                    id: jacArcsTxt
                                    anchors.centerIn: parent
                                    text: root.jacShowArcs ? qsTr("arcs") : qsTr("arcs off")
                                    font.family: "monospace"; font.pixelSize: 11
                                    color: root.jacShowArcs ? theme.amber : theme.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        root.jacShowArcs = !root.jacShowArcs
                                        if (root.jacShowArcs && root.jacMode === "grid")
                                            root.requestSelectedGridCellReads()
                                    }
                                }
                            }
                            TechStepper {
                                visible: (root.jacMode === "grid" || root.jacMode === "token_causal") && root.jacShowArcs
                                prefix: "≥"
                                value: root.jacArcThresholdPct; minVal: 1; maxVal: 50
                                onStepped: function(v) { root.jacArcThresholdPct = v }
                            }
                            Item { Layout.fillWidth: true }
                            StudioButton {
                                objectName: "runJacBtn"
                                compact: true; quiet: true
                                accent: root.accentCol
                                enabled: !engine.jacobianLensBusy && !root.sweepRunning
                                text: engine.jacobianLensBusy
                                      ? (root.jacMode === "grid" ? qsTr("Reading layers…") : qsTr("Computing JVP…"))
                                      : (root.jacMode === "grid" ? qsTr("Run Grid") : qsTr("Re-run Jacobian"))
                                onClicked: root.runSingleLens("jacobian")
                            }
                        }
                    }

                    // Compact status & continuation strip for Grid mode (matches Lens Screenshot 1!)
                    Rectangle {
                        visible: root.jacMode === "grid" && jacCanvas.hasGridData
                        Layout.fillWidth: true
                        Layout.preferredHeight: 24
                        color: root.cellCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 10
                            Text {
                                text: {
                                    var lensName = jacCanvas.gridLensUsed === "jacobian_r_pack"
                                                   ? qsTr("Jacobian lens (R-Pack)")
                                                   : qsTr("Direct readout (Logit)")
                                    var genPart = jacCanvas.gridPosCount > jacCanvas.gridNPrompt
                                                  ? qsTr(" · %1 generated greedily in %2 ms")
                                                    .arg(jacCanvas.gridPosCount - jacCanvas.gridNPrompt)
                                                    .arg(jacCanvas.gridGenMs.toFixed(0))
                                                  : ""
                                    return qsTr("%1 tokens × %2 layers · %3 · %4 ms%5")
                                           .arg(jacCanvas.gridPosCount)
                                           .arg(jacCanvas.gridLayerCount)
                                           .arg(lensName)
                                           .arg(jacCanvas.gridElapsedMs.toFixed(0))
                                           .arg(genPart)
                                }
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Text {
                                visible: jacCanvas.gridContinuation.length > 0
                                text: qsTr("→ \"%1\"").arg(jacCanvas.gridContinuation.replace(/\n/g, "↵"))
                                font.family: "monospace"; font.pixelSize: 10; font.italic: true; color: theme.amber
                                elide: Text.ElideRight; Layout.maximumWidth: 260
                            }
                            Text {
                                visible: jacCanvas.hasPinnedToken
                                text: engine.jacobianRanksBusy
                                      ? qsTr("PIN \"%1\" (ranking…)").arg(jacCanvas.pinnedTokenText)
                                      : qsTr("PIN \"%1\" ×").arg(jacCanvas.pinnedTokenText)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.amber
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: jacCanvas.clearPinnedToken()
                                }
                            }
                        }
                    }

                    JacobianLensCanvas {
                        id: jacCanvas
                        Layout.fillWidth: true; Layout.fillHeight: true
                        focus: root.activeLensTab === 1 && root.jacMode === "grid"
                        displayMode: root.jacMode
                        showArcs: root.jacShowArcs
                        arcThresholdPct: root.jacArcThresholdPct
                        causalShareMode: root.jacCausalShareMode
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: theme.well
                        onGridSelectionChanged: {
                            if (root.jacMode === "grid" && jacCanvas.hasGridData && !root.sweepRunning) {
                                root.requestSelectedGridCellReads()
                            }
                        }
                        onGridTokenPinRequested: function(tokId, tokText) {
                            root.togglePinGridToken(tokId, tokText)
                        }
                        Keys.onUpPressed:    if (root.jacMode === "grid") jacCanvas.moveGridSelection(-1, 0)
                        Keys.onDownPressed:  if (root.jacMode === "grid") jacCanvas.moveGridSelection(1, 0)
                        Keys.onLeftPressed:  if (root.jacMode === "grid") jacCanvas.moveGridSelection(0, -1)
                        Keys.onRightPressed: if (root.jacMode === "grid") jacCanvas.moveGridSelection(0, 1)
                    }
                }

                // Right Jacobian Inspector Sidebar (Mode-Aware: Grid / Spectrum / Token Causal / R-S)
                Rectangle {
                    Layout.preferredWidth: root.jacMode === "grid" ? 340 : 300
                    Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: parent.width - 20; x: 10; y: 10; spacing: 9

                            // ── Mode: GRID (Lens-parity Inspector: Top Readout + Reads + Column Map + Pins)
                            ColumnLayout {
                                id: gridInspectorCol
                                visible: root.jacMode === "grid"
                                readonly property var sc: jacCanvas.selectedGridCell
                                readonly property bool hasCell: jacCanvas.hasGridData && sc.layer !== undefined
                                readonly property var cr: jacCanvas.cellReads
                                readonly property bool hasReads: cr && cr.ok === true && cr.sources !== undefined
                                Layout.fillWidth: true; spacing: 8

                                // Cell Header
                                ColumnLayout {
                                    Layout.fillWidth: true; spacing: 2
                                    Text {
                                        text: gridInspectorCol.hasCell
                                              ? (gridInspectorCol.sc.isOutput
                                                 ? qsTr("Model output · position %1 (%2)")
                                                   .arg(gridInspectorCol.sc.pos).arg(gridInspectorCol.sc.token || "")
                                                 : qsTr("Layer %1 · position %2 (%3)")
                                                   .arg(gridInspectorCol.sc.layer).arg(gridInspectorCol.sc.pos)
                                                   .arg(gridInspectorCol.sc.token || ""))
                                              : qsTr("Jacobian Readout Grid")
                                        font.pixelSize: 13; font.weight: Font.DemiBold; color: theme.textPrimary
                                        elide: Text.ElideRight; Layout.fillWidth: true
                                    }
                                    Text {
                                        text: gridInspectorCol.hasCell
                                              ? qsTr("entropy %1 nats · %2 · %3")
                                                .arg(Number(gridInspectorCol.sc.entropy || 0).toFixed(2))
                                                .arg(gridInspectorCol.sc.depthBand || "—")
                                                .arg(jacCanvas.gridLensUsed === "jacobian_r_pack" ? "J-Lens R-Pack" : "Direct")
                                              : qsTr("Click any cell to inspect top readout & conceptual reads.")
                                        font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                }

                                // 1. TOP READOUT (matches Screenshot 1 steel-blue bars + pin button!)
                                Text {
                                    visible: gridInspectorCol.hasCell
                                    text: qsTr("TOP READOUT")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                    Layout.topMargin: 2
                                }
                                ColumnLayout {
                                    visible: gridInspectorCol.hasCell
                                    Layout.fillWidth: true; spacing: 3
                                    Repeater {
                                        model: gridInspectorCol.hasCell ? (gridInspectorCol.sc.topK || []) : []
                                        delegate: Rectangle {
                                            id: jTopRow
                                            required property var modelData
                                            readonly property bool isPinned: jacCanvas.hasPinnedToken && jacCanvas.pinnedTokenId === Number(modelData.id)
                                            Layout.fillWidth: true; height: 22; radius: 2
                                            color: isPinned ? Qt.rgba(0.96, 0.50, 0.14, 0.18) : root.cellCol
                                            border.width: isPinned ? 1 : 0
                                            border.color: theme.amber

                                            Rectangle {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: parent.width * Math.max(0.0, Math.min(1.0, Number(jTopRow.modelData.prob || 0)))
                                                radius: 2
                                                color: jTopRow.isPinned
                                                       ? Qt.rgba(0.96, 0.50, 0.14, 0.45)
                                                       : Qt.rgba(0.23, 0.54, 0.90, 0.45)
                                            }
                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 4; spacing: 6
                                                Text {
                                                    text: String(jTopRow.modelData.text || "")
                                                    font.family: "monospace"; font.pixelSize: 11
                                                    font.bold: jTopRow.isPinned
                                                    color: theme.textPrimary
                                                    Layout.fillWidth: true; elide: Text.ElideRight
                                                }
                                                Text {
                                                    text: (Number(jTopRow.modelData.prob || 0) * 100).toFixed(1) + "%"
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    color: theme.textPrimary
                                                }
                                                Rectangle {
                                                    width: 20; height: 18; radius: 2
                                                    color: jTopRow.isPinned ? Qt.rgba(0.96, 0.50, 0.14, 0.35) : "transparent"
                                                    Text {
                                                        anchors.centerIn: parent
                                                        text: "📌"
                                                        font.pixelSize: 10
                                                        opacity: jTopRow.isPinned ? 1.0 : 0.65
                                                    }
                                                    MouseArea {
                                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                        onClicked: root.togglePinGridToken(Number(jTopRow.modelData.id), String(jTopRow.modelData.rawText || jTopRow.modelData.text || ""))
                                                    }
                                                }
                                            }
                                            MouseArea {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                anchors.right: parent.right; anchors.rightMargin: 24
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: root.togglePinGridToken(Number(jTopRow.modelData.id), String(jTopRow.modelData.rawText || jTopRow.modelData.text || ""))
                                            }
                                        }
                                    }
                                }

                                Rectangle { visible: gridInspectorCol.hasCell; Layout.fillWidth: true; height: 1; color: root.borderCol }

                                // 2. READS FROM EARLIER POSITIONS (Conceptual Attractions + `carries:`)
                                RowLayout {
                                    visible: gridInspectorCol.hasCell
                                    Layout.fillWidth: true; spacing: 6
                                    Text {
                                        text: qsTr("READS FROM EARLIER POSITIONS")
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                        Layout.fillWidth: true
                                    }
                                    Repeater {
                                        model: [
                                            { id: "layer",      label: qsTr("layer") },
                                            { id: "cumulative", label: qsTr("cumul") }
                                        ]
                                        delegate: Rectangle {
                                            readonly property bool on: root.jacReadsScope === modelData.id
                                            height: 19; width: rsTxt.implicitWidth + 10; radius: 2
                                            color: on ? theme.textPrimary : root.cellCol
                                            border.width: 1; border.color: root.borderCol
                                            Text {
                                                id: rsTxt; anchors.centerIn: parent
                                                text: modelData.label; font.family: "monospace"; font.pixelSize: 10
                                                color: on ? root.panelCol : theme.textMuted
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: {
                                                    if (root.jacReadsScope !== modelData.id) {
                                                        root.jacReadsScope = modelData.id
                                                        root.requestSelectedGridCellReads()
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                Text {
                                    visible: gridInspectorCol.hasCell
                                    text: {
                                        if (engine.jacobianCellReadsBusy)
                                            return qsTr("Measuring causal source contributions & decoding carried concepts…")
                                        if (!root.jacShowArcs)
                                            return qsTr("Enable 'arcs' in the toolbar to compute conceptual reads.")
                                        if (!gridInspectorCol.hasReads)
                                            return qsTr("Select a cell to trace which earlier tokens fed into it.")
                                        var cr = gridInspectorCol.cr
                                        var scopeTag = cr.scope === "cumulative" ? qsTr("cumulative L0→L%1").arg(cr.layer) : qsTr("causal L%1").arg(cr.layer)
                                        return qsTr("%1 into pos %2 (%3) · layer write is %4 of incoming residual (%5 ms)")
                                               .arg(scopeTag)
                                               .arg(cr.pos)
                                               .arg(root.cleanTok(String(cr.pos_text || "")))
                                               .arg(root.formatWriteStrength(cr.write_strength))
                                               .arg(Number(cr.elapsed_ms || 0).toFixed(0))
                                    }
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                    wrapMode: Text.WordWrap; Layout.fillWidth: true
                                }

                                Text {
                                    visible: gridInspectorCol.hasCell && gridInspectorCol.hasReads && !engine.jacobianCellReadsBusy
                                    text: qsTr("MERGED SOURCES")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }

                                ColumnLayout {
                                    visible: gridInspectorCol.hasCell && gridInspectorCol.hasReads && !engine.jacobianCellReadsBusy
                                    Layout.fillWidth: true; spacing: 4
                                    Repeater {
                                        model: gridInspectorCol.hasReads ? (gridInspectorCol.cr.sources || []).slice(0, 8) : []
                                        delegate: ColumnLayout {
                                            id: srcReadItem
                                            required property var modelData
                                            Layout.fillWidth: true; spacing: 1

                                            Rectangle {
                                                Layout.fillWidth: true; height: 20; radius: 2
                                                color: root.cellCol
                                                Rectangle {
                                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                    width: parent.width * Math.max(0.0, Math.min(1.0, Number(srcReadItem.modelData.share || 0)))
                                                    radius: 2
                                                    color: srcReadItem.modelData.is_self
                                                           ? Qt.rgba(0.23, 0.54, 0.90, 0.45)
                                                           : Qt.rgba(0.96, 0.52, 0.14, 0.40)
                                                }
                                                RowLayout {
                                                    anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6; spacing: 6
                                                    Text {
                                                        text: srcReadItem.modelData.is_self
                                                              ? qsTr("(itself)")
                                                              : (srcReadItem.modelData.pos + ": " + root.cleanTok(String(srcReadItem.modelData.text || "")))
                                                        font.family: "monospace"; font.pixelSize: 10
                                                        color: theme.textPrimary
                                                        Layout.fillWidth: true; elide: Text.ElideRight
                                                    }
                                                    Text {
                                                        text: (Number(srcReadItem.modelData.share || 0) * 100).toFixed(0) + "%"
                                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                        color: theme.textPrimary
                                                    }
                                                }
                                                MouseArea {
                                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                    onClicked: jacCanvas.selectGridCell(jacCanvas.selectedGridLayerIdx, Number(srcReadItem.modelData.pos), true)
                                                }
                                            }
                                            Text {
                                                visible: (srcReadItem.modelData.carries || []).length > 0
                                                text: {
                                                    var ws = srcReadItem.modelData.carries || []
                                                    var cleaned = []
                                                    for (var i = 0; i < ws.length; ++i) cleaned.push(root.cleanTok(String(ws[i])))
                                                    return qsTr("carries: ") + cleaned.join(" · ")
                                                }
                                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                                elide: Text.ElideRight; Layout.fillWidth: true; Layout.leftMargin: 6
                                            }
                                        }
                                    }
                                }

                                Rectangle { visible: gridInspectorCol.hasCell; Layout.fillWidth: true; height: 1; color: root.borderCol }

                                // 3. PINNED TOKENS (word search + clickable rank-heatmap chips)
                                Text {
                                    text: qsTr("PINNED TOKENS")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    TextField {
                                        id: jacPinInput
                                        Layout.fillWidth: true; Layout.preferredHeight: 26
                                        placeholderText: qsTr("word to pin (e.g. Italy, euro)…")
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: theme.textPrimary
                                        background: Rectangle { color: root.cellCol; border.width: 1; border.color: jacPinInput.activeFocus ? root.accentCol : root.borderCol }
                                        onAccepted: {
                                            var w = jacPinInput.text.trim()
                                            if (w.length > 0) {
                                                engine.tokenizeJacobianPin(root.modelId, w)
                                                jacPinInput.text = ""
                                            }
                                        }
                                    }
                                    StudioButton {
                                        compact: true; quiet: true; accent: root.accentCol
                                        text: qsTr("Pin")
                                        onClicked: {
                                            var w = jacPinInput.text.trim()
                                            if (w.length > 0) {
                                                engine.tokenizeJacobianPin(root.modelId, w)
                                                jacPinInput.text = ""
                                            }
                                        }
                                    }
                                }
                                Flow {
                                    Layout.fillWidth: true; spacing: 4
                                    Repeater {
                                        model: root.jacPinnedChips
                                        delegate: Rectangle {
                                            id: pinChip
                                            required property var modelData
                                            readonly property bool active: jacCanvas.hasPinnedToken && jacCanvas.pinnedTokenId === Number(modelData.id)
                                            height: 22; width: chipRow.implicitWidth + 12; radius: 10
                                            color: active ? "#EA6A12" : root.cellCol
                                            border.width: 1; border.color: active ? "#F59E0B" : root.borderCol
                                            RowLayout {
                                                id: chipRow; anchors.centerIn: parent; spacing: 4
                                                Text {
                                                    text: root.cleanTok(String(pinChip.modelData.text || ""))
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: pinChip.active
                                                    color: pinChip.active ? "white" : theme.textPrimary
                                                }
                                                Text {
                                                    text: "×"
                                                    font.family: "monospace"; font.pixelSize: 10
                                                    color: pinChip.active ? "#FDE68A" : theme.textMuted
                                                    MouseArea {
                                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                        onClicked: root.removePinGridChip(Number(pinChip.modelData.id))
                                                    }
                                                }
                                            }
                                            MouseArea {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                anchors.right: parent.right; anchors.rightMargin: 16
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: root.togglePinGridToken(Number(pinChip.modelData.id), String(pinChip.modelData.text || ""))
                                            }
                                        }
                                    }
                                }
                                RowLayout {
                                    visible: jacCanvas.hasPinnedToken
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: qsTr("rank 1"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                    Rectangle {
                                        Layout.fillWidth: true; height: 7; radius: 3
                                        gradient: Gradient {
                                            orientation: Gradient.Horizontal
                                            GradientStop { position: 0.0; color: "#F48024" }
                                            GradientStop { position: 1.0; color: root.cellCol }
                                        }
                                    }
                                    Text { text: qsTr("≥10⁴"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                }

                                Rectangle { visible: gridInspectorCol.hasCell; Layout.fillWidth: true; height: 1; color: root.borderCol }

                                // 4. COLUMN MAP (Vertical layer trajectory of top-4 readouts for selected token)
                                Text {
                                    visible: gridInspectorCol.hasCell
                                    text: gridInspectorCol.hasCell
                                          ? qsTr("COLUMN · pos %1 (%2)").arg(gridInspectorCol.sc.pos).arg(gridInspectorCol.sc.token || "")
                                          : ""
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                }
                                ColumnLayout {
                                    visible: gridInspectorCol.hasCell
                                    Layout.fillWidth: true; spacing: 1
                                    Repeater {
                                        model: gridInspectorCol.hasCell ? jacCanvas.selectedGridColumn : []
                                        delegate: Rectangle {
                                            id: colMapRow
                                            required property var modelData
                                            readonly property bool isCur: Number(modelData.layerIdx) === jacCanvas.selectedGridLayerIdx
                                            Layout.fillWidth: true; height: 16
                                            color: isCur ? Qt.rgba(1, 1, 1, 0.08) : "transparent"
                                            border.width: isCur ? 1 : 0; border.color: theme.textPrimary
                                            RowLayout {
                                                anchors.fill: parent; spacing: 2
                                                Text {
                                                    text: String(colMapRow.modelData.label || "")
                                                    font.family: "monospace"; font.pixelSize: 9
                                                    font.bold: colMapRow.isCur
                                                    color: colMapRow.isCur ? theme.textPrimary : theme.textMuted
                                                    Layout.preferredWidth: 28; horizontalAlignment: Text.AlignRight
                                                }
                                                Repeater {
                                                    model: (colMapRow.modelData.top || []).slice(0, 4)
                                                    delegate: Rectangle {
                                                        required property var modelData
                                                        Layout.fillWidth: true; Layout.fillHeight: true
                                                        color: Qt.rgba(0.23, 0.54, 0.90, Math.min(0.75, Math.sqrt(Math.max(0, Number(modelData.prob || 0))) * 0.72))
                                                        Text {
                                                            anchors.fill: parent; anchors.leftMargin: 2; anchors.rightMargin: 2
                                                            text: String(modelData.text || "")
                                                            font.family: "monospace"; font.pixelSize: 9
                                                            color: theme.textPrimary; elide: Text.ElideRight
                                                            verticalAlignment: Text.AlignVCenter
                                                        }
                                                    }
                                                }
                                            }
                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: jacCanvas.selectGridCell(Number(colMapRow.modelData.layerIdx), jacCanvas.selectedGridPosIdx, true)
                                            }
                                        }
                                    }
                                }
                            }

                            // ── Classic Jacobian metrics header (Spectrum / Token Causal / R-S)
                            Text {
                                visible: root.jacMode !== "grid"
                                text: qsTr("Jacobian metrics")
                                font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                            }

                            GridLayout {
                                visible: root.jacMode !== "grid"
                                Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 6
                                Repeater {
                                    model: [
                                        { k: root.jacMode === "token_causal" ? "Eff. Rank" : "RankMe",
                                          v: jacCanvas.hasData ? jacCanvas.rankMe.toFixed(2) : "—" },
                                        { k: "‖J‖_F",
                                          v: jacCanvas.hasData ? jacCanvas.frobeniusEst.toFixed(2) : "—" },
                                        { k: root.jacMode === "token_causal" ? "Max ‖J‖" : "Max σ",
                                          v: jacCanvas.hasData ? jacCanvas.maxContraction.toFixed(2) : "—" },
                                        { k: "Span",
                                          v: jacCanvas.hasData ? ("L" + jacCanvas.srcLayer + "→L" + jacCanvas.dstLayer) : "—" }
                                    ]
                                    delegate: Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 0
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        Column {
                                            anchors.centerIn: parent; spacing: 2
                                            Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; anchors.horizontalCenter: parent.horizontalCenter }
                                            Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol; anchors.horizontalCenter: parent.horizontalCenter }
                                        }
                                    }
                                }
                            }

                            Rectangle { visible: root.jacMode !== "grid"; Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // ── Mode: SPECTRUM ─────────────────────────────────────────────
                            ColumnLayout {
                                visible: root.jacMode === "spectrum"
                                Layout.fillWidth: true; spacing: 8

                                Text {
                                    readonly property var sm: jacCanvas.selectedMode
                                    text: jacCanvas.hasData && sm.sigma !== undefined
                                          ? qsTr("MODE σ%1 = %2  (λ=%3)")
                                            .arg((sm.index || 0) + 1)
                                            .arg(Number(sm.sigma).toFixed(3))
                                            .arg(Number(sm.lyapunov || 0).toFixed(4))
                                          : qsTr("SINGULAR MODE VOCAB DECODING")
                                    font.pixelSize: 13; font.weight: Font.DemiBold; color: theme.textPrimary
                                }

                                Text { text: qsTr("Input  ·  Right singular vector vᵢ"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                Flow {
                                    Layout.fillWidth: true; spacing: 4
                                    Repeater {
                                        model: jacCanvas.selectedMode.input_vocab || []
                                        delegate: Rectangle {
                                            height: 22; width: ivTxt.implicitWidth + 10; radius: 0
                                            color: root.cellCol; border.width: 1; border.color: root.accentCol
                                            Text { id: ivTxt; anchors.centerIn: parent; text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                        }
                                    }
                                }

                                Text { text: qsTr("Output  ·  Left singular vector uᵢ"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                Flow {
                                    Layout.fillWidth: true; spacing: 4
                                    Repeater {
                                        model: jacCanvas.selectedMode.output_vocab || []
                                        delegate: Rectangle {
                                            height: 22; width: ovTxt.implicitWidth + 10; radius: 0
                                            color: root.cellCol; border.width: 1; border.color: root.secondaryCol
                                            Text { id: ovTxt; anchors.centerIn: parent; text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol }
                                        }
                                    }
                                }
                            }

                            // ── Mode: TOKEN CAUSAL (Lens-style source breakdown) ───────────
                            ColumnLayout {
                                id: causalInspectorCol
                                visible: root.jacMode === "token_causal"
                                readonly property var cb: jacCanvas.causalBreakdown
                                readonly property bool hasCb: jacCanvas.causalDim > 0 && cb.dstPos !== undefined
                                Layout.fillWidth: true; spacing: 8

                                Text {
                                    text: causalInspectorCol.hasCb
                                          ? qsTr("Position %1 (%2) ← %3 (%4)")
                                            .arg(causalInspectorCol.cb.dstPos)
                                            .arg(causalInspectorCol.cb.dstText || "")
                                            .arg(causalInspectorCol.cb.srcPos)
                                            .arg(causalInspectorCol.cb.srcText || "")
                                          : qsTr("SELECT A CELL TO INSPECT")
                                    font.pixelSize: 13; font.weight: Font.DemiBold; color: theme.textPrimary
                                    elide: Text.ElideRight; Layout.fillWidth: true
                                }

                                Text {
                                    visible: causalInspectorCol.hasCb
                                    text: qsTr("‖J‖₂ = %1  ·  %2% of incoming row sensitivity")
                                          .arg(Number(causalInspectorCol.cb.cellValue || 0).toFixed(3))
                                          .arg(Number(causalInspectorCol.cb.cellSharePct || 0).toFixed(1))
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.amber
                                    Layout.fillWidth: true
                                }

                                // Self vs cross-position split bar
                                ColumnLayout {
                                    id: splitBarCol
                                    visible: causalInspectorCol.hasCb
                                    Layout.fillWidth: true; spacing: 3
                                    readonly property real selfPct: Number(causalInspectorCol.cb.selfSharePct || 0)
                                    readonly property real crossPct: Number(causalInspectorCol.cb.crossSharePct || 0)

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: qsTr("SELF %1%").arg(splitBarCol.selfPct.toFixed(0)); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                        Item { Layout.fillWidth: true }
                                        Text { text: qsTr("EARLIER %1%").arg(splitBarCol.crossPct.toFixed(0)); font.family: "monospace"; font.pixelSize: 10; color: root.secondaryCol }
                                    }
                                    Rectangle {
                                        Layout.fillWidth: true; height: 8; color: root.cellCol
                                        border.width: 1; border.color: root.borderCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0, Math.min(1, splitBarCol.selfPct / 100.0))
                                            color: Qt.rgba(0.35, 0.52, 0.78, 0.85)
                                        }
                                        Rectangle {
                                            anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0, Math.min(1, splitBarCol.crossPct / 100.0))
                                            color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.85)
                                        }
                                    }
                                }

                                Text {
                                    visible: causalInspectorCol.hasCb
                                    text: qsTr("READS FROM EARLIER POSITIONS")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                    Layout.topMargin: 2
                                }

                                Repeater {
                                    model: causalInspectorCol.hasCb ? (causalInspectorCol.cb.incoming || []).slice(0, 10) : []
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool isSel: Number(modelData.pos) === jacCanvas.selectedCausalCol
                                        Layout.fillWidth: true; height: 24; radius: 0
                                        color: isSel ? Qt.rgba(0.96, 0.62, 0.04, 0.16) : root.cellCol
                                        border.width: 1; border.color: isSel ? theme.amber : root.borderCol

                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.sharePct || 0) / 100.0))
                                            color: modelData.isSelf
                                                   ? Qt.rgba(0.35, 0.52, 0.78, 0.30)
                                                   : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.32)
                                        }
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6; spacing: 4
                                            Text {
                                                text: modelData.isSelf ? qsTr("(itself)") : (modelData.pos + ": " + (modelData.text || ""))
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: isSel ? theme.amber : theme.textPrimary
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                text: Number(modelData.value || 0).toFixed(2)
                                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            }
                                            Text {
                                                text: Number(modelData.sharePct || 0).toFixed(0) + "%"
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: isSel ? theme.amber : theme.textPrimary
                                            }
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: jacCanvas.selectCausalCell(jacCanvas.causalBreakdown.dstPos, Number(modelData.pos))
                                        }
                                    }
                                }

                                Text {
                                    visible: causalInspectorCol.hasCb && (causalInspectorCol.cb.outgoing || []).length > 1
                                    text: qsTr("STRONGEST TARGETS FROM pos %1").arg(causalInspectorCol.hasCb ? causalInspectorCol.cb.srcPos : 0)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                    Layout.topMargin: 4
                                }

                                Repeater {
                                    model: causalInspectorCol.hasCb ? (causalInspectorCol.cb.outgoing || []).slice(0, 6) : []
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property bool isSel: Number(modelData.pos) === jacCanvas.selectedCausalRow
                                        Layout.fillWidth: true; height: 22; radius: 0
                                        color: isSel ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.16) : root.cellCol
                                        border.width: 1; border.color: isSel ? root.secondaryCol : root.borderCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.sharePct || 0) / 100.0))
                                            color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.25)
                                        }
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6; spacing: 4
                                            Text {
                                                text: modelData.isSelf ? qsTr("(self)") : (modelData.pos + ": " + (modelData.text || ""))
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: theme.textPrimary
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                text: Number(modelData.value || 0).toFixed(2)
                                                font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            }
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: jacCanvas.selectCausalCell(Number(modelData.pos), jacCanvas.causalBreakdown.srcPos)
                                        }
                                    }
                                }
                            }

                            // ── Mode: R-S LENS ─────────────────────────────────────────────
                            ColumnLayout {
                                visible: root.jacMode === "rs_lens"
                                Layout.fillWidth: true; spacing: 8

                                Text {
                                    text: jacCanvas.hasData
                                          ? qsTr("BAND: %1  ·  SKEW: %2")
                                            .arg(jacCanvas.depthBand || "—")
                                            .arg(jacCanvas.vocabSkew.toFixed(3))
                                          : qsTr("R-S TRANSPORT READOUT")
                                    font.family: "monospace"; font.pixelSize: 10; color: root.secondaryCol
                                }
                                Text { text: qsTr("R-LENS TOP (J_L · x)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted }
                                Repeater {
                                    model: (jacCanvas.rLensTop || []).slice(0, 6)
                                    delegate: Rectangle {
                                        required property var modelData
                                        Layout.fillWidth: true; height: 22; color: root.cellCol
                                        border.width: 1; border.color: root.accentCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.prob || 0)))
                                            color: Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28)
                                        }
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                            Text { text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                            Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                        }
                                    }
                                }
                                Text { text: qsTr("S-LENS TOP (K_Lᵀ · x)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted; Layout.topMargin: 4 }
                                Repeater {
                                    model: (jacCanvas.sLensTop || []).slice(0, 6)
                                    delegate: Rectangle {
                                        required property var modelData
                                        Layout.fillWidth: true; height: 22; color: root.cellCol
                                        border.width: 1; border.color: root.secondaryCol
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: parent.width * Math.max(0.0, Math.min(1.0, Number(modelData.prob || 0)))
                                            color: Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.28)
                                        }
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                            Text { text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                            Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 2: SWAP (Interchange Activation Patching x 256D Brane)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    // Top controls
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 102
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        ColumnLayout {
                            anchors.fill: parent; anchors.margins: 8; spacing: 6

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                Text { text: "A"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.amber }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; clip: true
                                    radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    TextInput {
                                        id: swapDonorPrompt
                                        anchors.fill: parent; anchors.margins: 5
                                        text: root.sharedPrompt
                                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onTextEdited: root.swapDonorCustom = true
                                    }
                                }
                                TechPill {
                                    text: qsTr("← Shared")
                                    active: !root.swapDonorCustom && swapDonorPrompt.text === root.sharedPrompt
                                    activeColor: "#FBBF24"
                                    onClicked: {
                                        root.swapDonorCustom = false
                                        swapDonorPrompt.text = root.sharedPrompt
                                    }
                                }
                                Text { text: "B"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.cyan }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; clip: true
                                    radius: 0; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    TextInput {
                                        id: swapReceiverPrompt
                                        anchors.fill: parent; anchors.margins: 5
                                        text: "The country shaped like a dragon uses the currency called the"
                                        font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                    }
                                }
                                StudioButton {
                                    objectName: "runSwapBtn"
                                    Layout.preferredWidth: 116
                                    text: engine.swapBusy ? qsTr("Patching…") : qsTr("Run swap")
                                    primary: true; compact: true
                                    accent: root.accentCol
                                    enabled: !engine.swapBusy
                                    onClicked: engine.runSwapPatch(root.modelId, swapDonorPrompt.text,
                                                                   swapReceiverPrompt.text, root.swapDirection,
                                                                   root.swapSubspaceMode, 0)
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                Text { text: qsTr("DIR:"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                TechPill {
                                    text: "A → B CARRY"
                                    active: root.swapDirection === "donor_to_receiver"
                                    activeColor: "#FBBF24"
                                    onClicked: root.swapDirection = "donor_to_receiver"
                                }
                                TechPill {
                                    text: "B → A BREAK"
                                    active: root.swapDirection === "receiver_to_donor"
                                    activeColor: "#38BDF8"
                                    onClicked: root.swapDirection = "receiver_to_donor"
                                }
                                Rectangle { width: 1; height: 16; color: root.borderCol }
                                Text { text: qsTr("SUBSPACE:"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                TechPill {
                                    objectName: "swapModeFull"
                                    text: "FULL Δh"
                                    active: root.swapSubspaceMode === "full"
                                    activeColor: root.secondaryCol
                                    onClicked: root.swapSubspaceMode = "full"
                                }
                                TechPill {
                                    objectName: "swapModeBrane"
                                    text: "256D BRANE"
                                    active: root.swapSubspaceMode === "brane_only"
                                    activeColor: "#34D399"
                                    onClicked: root.swapSubspaceMode = "brane_only"
                                }
                                TechPill {
                                    objectName: "swapModeOob"
                                    text: "OOB h⊥"
                                    active: root.swapSubspaceMode === "oob_only"
                                    activeColor: "#F59E0B"
                                    onClicked: root.swapSubspaceMode = "oob_only"
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    visible: root.swapData !== null
                                    text: root.swapData ? (Number(root.swapData.elapsed_ms || 0).toFixed(0) + " ms") : ""
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                }
                            }
                        }
                    }

                    // Swap status strip
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 32
                        color: root.cellCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 10
                            Text {
                                visible: root.swapData === null
                                text: qsTr("INTERCHANGE PATCHING · Compare Donor (A) vs Receiver (B) across Full Δh, 256D Brane, or OOB h⊥ subspaces.")
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Text {
                                visible: root.swapData !== null
                                text: root.swapData
                                      ? ("A: \"" + root.cleanTok(root.swapData.target_a_text) + "\"  vs  B: \"" + root.cleanTok(root.swapData.target_b_text) + "\"")
                                      : ""
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                            }
                            Text {
                                visible: root.swapData !== null
                                text: root.swapData
                                      ? ("GAP A " + root.signedFixed(root.swapData.baseline_gap_a, 2) +
                                         " · GAP B " + root.signedFixed(root.swapData.baseline_gap_b, 2))
                                      : ""
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                            }
                            Item { Layout.fillWidth: true; visible: root.swapData !== null }
                            Rectangle {
                                id: finRecBadge
                                visible: root.swapData !== null
                                readonly property real finRec: root.swapData ? Number(root.swapData.final_cell_recovery || 0) : 0
                                readonly property bool exactOk: Math.abs(finRec - 1.0) <= 0.08
                                height: 20; implicitWidth: finRecTxt.implicitWidth + 12; radius: 0
                                color: exactOk ? Qt.rgba(0.20, 0.83, 0.60, 0.16) : Qt.rgba(0.96, 0.62, 0.04, 0.16)
                                border.width: 1; border.color: exactOk ? theme.emerald : theme.amber
                                Text {
                                    id: finRecTxt
                                    anchors.centerIn: parent
                                    text: "FIN REC " + finRecBadge.finRec.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: finRecBadge.exactOk ? theme.emerald : theme.amber
                                }
                            }
                            Rectangle {
                                id: swapBraneBadge
                                visible: root.swapData !== null
                                readonly property bool hasB: Boolean(root.swapData && root.swapData.has_brane)
                                height: 20; implicitWidth: brDimTxt.implicitWidth + 12; radius: 0
                                color: hasB ? Qt.rgba(theme.cyan.r, theme.cyan.g, theme.cyan.b, 0.14) : root.panelCol
                                border.width: 1; border.color: hasB ? theme.cyan : root.borderCol
                                Text {
                                    id: brDimTxt
                                    anchors.centerIn: parent
                                    text: swapBraneBadge.hasB
                                          ? (Number(root.swapData.brane_k_dim || 256) + "D BRANE")
                                          : "NO BRANE"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: swapBraneBadge.hasB
                                    color: swapBraneBadge.hasB ? theme.cyan : theme.textMuted
                                }
                            }
                        }
                    }

                    // Interactive Swap Heatmap Canvas + Floating Tooltip
                    Item {
                        id: swapCanvasWrap
                        Layout.fillWidth: true; Layout.fillHeight: true
                        clip: true

                        Canvas {
                            id: swapCanvas
                            objectName: "swapHeatmapCanvas"
                            anchors.fill: parent
                            property var gridBounds: ({ x: 52, y: 24, w: 100, h: 100, nL: 0, nP: 0 })

                            onWidthChanged: requestPaint()
                            onHeightChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()

                            onPaint: {
                                var ctx = getContext("2d")
                                if (!ctx) return
                                var W = width
                                var H = height
                                if (W < 30 || H < 30) return

                                ctx.save()
                                ctx.fillStyle = String(theme.well)
                                ctx.fillRect(0, 0, W, H)

                                var data = root.swapData
                                var layers = (data && data.layers) ? data.layers : []
                                var donorToks = (data && data.donor_tokens) ? data.donor_tokens : []
                                var recvToks = (data && data.receiver_tokens) ? data.receiver_tokens : []
                                var nL = layers.length
                                var nP = Math.max(donorToks.length, recvToks.length)
                                var isL = theme.lightMode
                                var inkCss = String(theme.textPrimary)
                                var mutedCss = String(theme.textMuted)
                                var gridCss = String(theme.border)

                                if (!data || nL === 0 || nP === 0) {
                                    ctx.fillStyle = mutedCss
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("SWAP · Enter Donor (A) & Receiver (B) prompts and press ▸", W * 0.5, H * 0.48)
                                    ctx.restore()
                                    return
                                }

                                var padL = 44
                                var padR = 16
                                var padT = 22
                                var padB = 38
                                var gx = padL
                                var gy = padT
                                var gw = Math.max(40, W - padL - padR)
                                var gh = Math.max(40, H - padT - padB)
                                gridBounds = { x: gx, y: gy, w: gw, h: gh, nL: nL, nP: nP }

                                // Minimal top-right scale key only (zero redundant title sentence)
                                ctx.fillStyle = mutedCss
                                ctx.font = "9px monospace"
                                ctx.textAlign = "right"
                                ctx.textBaseline = "middle"
                                ctx.fillText("−1 inhibit · 0 · +1 recover · /// identical", gx + gw, 11)

                                var cellW = gw / nP
                                var cellH = gh / nL
                                var rowStride = Math.max(1, Math.ceil(13 / Math.max(1, cellH)))
                                var firstDiff = data.first_diff_pos !== undefined ? Number(data.first_diff_pos) : 0

                                for (var lIdx = 0; lIdx < nL; ++lIdx) {
                                    var layerNum = Number(layers[lIdx])
                                    var rowFromTop = nL - 1 - lIdx
                                    var cy = gy + rowFromTop * cellH

                                    if (lIdx % rowStride === 0 || lIdx === nL - 1 || layerNum === root.selectedSwapLayer) {
                                        ctx.fillStyle = (layerNum === root.selectedSwapLayer) ? inkCss : mutedCss
                                        ctx.font = (layerNum === root.selectedSwapLayer ? "bold " : "") + "9px monospace"
                                        ctx.textAlign = "right"
                                        ctx.textBaseline = "middle"
                                        ctx.fillText("L" + layerNum, gx - 6, cy + cellH * 0.5)
                                    }

                                    for (var pIdx = 0; pIdx < nP; ++pIdx) {
                                        var cx = gx + pIdx * cellW
                                        var rx = cx
                                        var ry = cy
                                        var rw = Math.max(1, cellW)
                                        var rh = Math.max(1, cellH)
                                        var cell = root.swapCellMap[String(layerNum) + ":" + String(pIdx)] || null

                                        if (!cell || cell.skipped_identical) {
                                            ctx.fillStyle = String(theme.well)
                                            ctx.fillRect(rx, ry, rw, rh)
                                            ctx.save()
                                            ctx.beginPath()
                                            ctx.rect(rx, ry, rw, rh)
                                            ctx.clip()
                                            ctx.strokeStyle = isL ? "rgba(20, 20, 22, 0.14)" : "rgba(242, 242, 245, 0.10)"
                                            ctx.lineWidth = 1
                                            var step = 6
                                            for (var s = -rh; s < rw + rh; s += step) {
                                                ctx.beginPath()
                                                ctx.moveTo(rx + s, ry + rh)
                                                ctx.lineTo(rx + s + rh, ry)
                                                ctx.stroke()
                                            }
                                            ctx.restore()
                                        } else {
                                            var rec = Number(cell.recovery || 0)
                                            var rgb = root.swapHeatRgb(rec)
                                            ctx.fillStyle = "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")"
                                            ctx.fillRect(rx, ry, rw, rh)

                                            if (cellW >= 28 && cellH >= 13) {
                                                var lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0
                                                ctx.fillStyle = lum > 0.44 ? "#141416" : "#F2F2F5"
                                                ctx.font = (cellH >= 16 ? "9px" : "8px") + " monospace"
                                                ctx.textAlign = "center"
                                                ctx.textBaseline = "middle"
                                                ctx.fillText(Math.round(rec * 100) + "%", rx + rw * 0.5, ry + rh * 0.5)
                                            }
                                        }

                                        // Crisp 1px architectural cell border
                                        ctx.strokeStyle = gridCss
                                        ctx.lineWidth = 0.75
                                        ctx.strokeRect(rx + 0.5, ry + 0.5, Math.max(1, rw - 1), Math.max(1, rh - 1))

                                        if (layerNum === root.selectedSwapLayer && pIdx === root.selectedSwapPos) {
                                            ctx.strokeStyle = inkCss
                                            ctx.lineWidth = 2.0
                                            ctx.strokeRect(cx + 1, cy + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2))
                                        } else if (lIdx === root.hoverSwapLayerIdx && pIdx === root.hoverSwapPosIdx) {
                                            ctx.strokeStyle = inkCss
                                            ctx.lineWidth = 1.1
                                            ctx.strokeRect(cx + 0.5, cy + 0.5, Math.max(1, cellW - 1), Math.max(1, cellH - 1))
                                        }
                                    }
                                }

                                // Dashed vertical calibration divider at first_diff_pos
                                if (firstDiff > 0 && firstDiff < nP) {
                                    var dx = gx + firstDiff * cellW
                                    ctx.save()
                                    ctx.strokeStyle = inkCss
                                    ctx.lineWidth = 1.2
                                    if (ctx.setLineDash) ctx.setLineDash([3, 3])
                                    ctx.beginPath()
                                    ctx.moveTo(dx, gy)
                                    ctx.lineTo(dx, gy + gh)
                                    ctx.stroke()
                                    ctx.restore()
                                }

                                // Token labels along bottom X-axis
                                var colStride = Math.max(1, Math.ceil(38 / Math.max(1, cellW)))
                                ctx.font = "9px monospace"
                                ctx.textAlign = "center"
                                ctx.textBaseline = "top"
                                for (var p = 0; p < nP; ++p) {
                                    var dt = p < donorToks.length ? root.cleanTok(donorToks[p]) : ""
                                    var rt = p < recvToks.length ? root.cleanTok(recvToks[p]) : ""
                                    var differs = (dt !== rt)
                                    if (p % colStride !== 0 && !differs && p !== root.selectedSwapPos && p !== nP - 1)
                                        continue
                                    var tx = gx + (p + 0.5) * cellW
                                    ctx.fillStyle = differs || p === root.selectedSwapPos ? inkCss : mutedCss
                                    ctx.font = (differs || p === root.selectedSwapPos ? "bold " : "") + "9px monospace"
                                    var dShort = dt.length > 8 ? dt.slice(0, 7) + "…" : dt
                                    ctx.fillText(dShort, tx, gy + gh + 4)
                                    if (differs) {
                                        ctx.fillStyle = String(theme.cyan)
                                        ctx.font = "9px monospace"
                                        var rShort = rt.length > 8 ? rt.slice(0, 7) + "…" : rt
                                        ctx.fillText(rShort, tx, gy + gh + 16)
                                    }
                                }

                                ctx.restore()
                            }
                        }

                        MouseArea {
                            anchors.fill: swapCanvas
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            function hitCell(mx, my) {
                                var b = swapCanvas.gridBounds
                                if (!b || b.nL <= 0 || b.nP <= 0) return null
                                if (mx < b.x || mx > b.x + b.w || my < b.y || my > b.y + b.h) return null
                                var fx = (mx - b.x) / Math.max(1, b.w)
                                var fy = (my - b.y) / Math.max(1, b.h)
                                var pIdx = Math.max(0, Math.min(b.nP - 1, Math.floor(fx * b.nP)))
                                var rowFromTop = Math.max(0, Math.min(b.nL - 1, Math.floor(fy * b.nL)))
                                var lIdx = b.nL - 1 - rowFromTop
                                return { lIdx: lIdx, pIdx: pIdx }
                            }
                            onPositionChanged: function(mouse) {
                                root.hoverSwapMouseX = mouse.x
                                root.hoverSwapMouseY = mouse.y
                                var hit = hitCell(mouse.x, mouse.y)
                                var nl = hit ? hit.lIdx : -1
                                var np = hit ? hit.pIdx : -1
                                if (nl !== root.hoverSwapLayerIdx || np !== root.hoverSwapPosIdx) {
                                    root.hoverSwapLayerIdx = nl
                                    root.hoverSwapPosIdx = np
                                    swapCanvas.requestPaint()
                                }
                            }
                            onExited: {
                                if (root.hoverSwapLayerIdx !== -1 || root.hoverSwapPosIdx !== -1) {
                                    root.hoverSwapLayerIdx = -1
                                    root.hoverSwapPosIdx = -1
                                    swapCanvas.requestPaint()
                                }
                            }
                            onClicked: function(mouse) {
                                var hit = hitCell(mouse.x, mouse.y)
                                if (!hit || !root.swapData || !root.swapData.layers) return
                                var layerNum = Number(root.swapData.layers[hit.lIdx])
                                root.selectedSwapLayer = layerNum
                                root.selectedSwapPos = hit.pIdx
                                swapCanvas.requestPaint()
                                engine.inspectSwapCell(root.modelId, swapDonorPrompt.text,
                                                       swapReceiverPrompt.text, root.swapDirection,
                                                       root.swapSubspaceMode, layerNum, hit.pIdx,
                                                       false, 1.0)
                            }
                        }

                        // Hover Tooltip
                        Rectangle {
                            id: swapTooltip
                            visible: root.hoveredSwapCell !== null
                            readonly property var hc: root.hoveredSwapCell
                            readonly property string donorTok: {
                                if (!root.swapData || !root.swapData.donor_tokens || root.hoverSwapPosIdx < 0) return ""
                                var arr = root.swapData.donor_tokens
                                return root.hoverSwapPosIdx < arr.length ? root.cleanTok(arr[root.hoverSwapPosIdx]) : ""
                            }
                            readonly property string recvTok: {
                                if (!root.swapData || !root.swapData.receiver_tokens || root.hoverSwapPosIdx < 0) return ""
                                var arr = root.swapData.receiver_tokens
                                return root.hoverSwapPosIdx < arr.length ? root.cleanTok(arr[root.hoverSwapPosIdx]) : ""
                            }
                            x: Math.max(8, Math.min(swapCanvasWrap.width - width - 8, root.hoverSwapMouseX + 14))
                            y: Math.max(8, Math.min(swapCanvasWrap.height - height - 8, root.hoverSwapMouseY - height - 10))
                            width: Math.min(swapCanvasWrap.width - 16, swapTipTxt.implicitWidth + 16)
                            height: swapTipTxt.implicitHeight + 10
                            radius: 0
                            color: theme.tooltipBg
                            border.width: 1; border.color: root.secondaryCol
                            Text {
                                id: swapTipTxt
                                anchors.centerIn: parent
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                text: {
                                    var c = swapTooltip.hc
                                    if (!c) return ""
                                    var recPct = (Number(c.recovery || 0) * 100).toFixed(1)
                                    var brPct = (Number(c.brane_energy_frac || 0) * 100).toFixed(1)
                                    var gain = (c.top_brane_gain && String(c.top_brane_gain).length > 0) ? c.top_brane_gain : "—"
                                    var drop = (c.top_brane_drop && String(c.top_brane_drop).length > 0) ? c.top_brane_drop : "—"
                                    return "L" + c.layer + " @ t" + c.pos +
                                           " (\"" + swapTooltip.donorTok + "\" vs \"" + swapTooltip.recvTok + "\")" +
                                           " · rec=" + recPct + "% · brane=" + brPct + "%" +
                                           " · Δbrane: +" + gain + " / -" + drop
                                }
                            }
                        }
                    }
                }

                // Right Minimal Swap Cell Inspector Drawer (width: 280)
                Rectangle {
                    Layout.preferredWidth: 280; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        id: swapScroll
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: Math.max(220, swapScroll.availableWidth - 20); x: 10; y: 10; spacing: 8

                            Text {
                                readonly property bool hasSel: root.selectedSwapLayer >= 0 && root.selectedSwapPos >= 0
                                text: hasSel
                                      ? ("L" + root.selectedSwapLayer + " · t" + root.selectedSwapPos +
                                         " · " + String((root.swapInspectData && root.swapInspectData.subspace_mode) || root.swapSubspaceMode).toUpperCase())
                                      : qsTr("Select cell")
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: hasSel ? theme.textPrimary : theme.textMuted
                                Layout.fillWidth: true
                            }

                            RowLayout {
                                id: swapMetaVals
                                Layout.fillWidth: true; spacing: 6
                                visible: root.selectedSwapCellSummary !== null || root.swapInspectData !== null
                                readonly property real recVal: root.swapInspectData
                                                               ? Number(root.swapInspectData.recovery || 0)
                                                               : (root.selectedSwapCellSummary ? Number(root.selectedSwapCellSummary.recovery || 0) : 0)
                                readonly property real brFrac: root.swapInspectData
                                                               ? Number(root.swapInspectData.brane_energy_frac || 0)
                                                               : (root.selectedSwapCellSummary ? Number(root.selectedSwapCellSummary.brane_energy_frac || 0) : 0)
                                Rectangle {
                                    Layout.fillWidth: true; height: 42; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Column {
                                        anchors.fill: parent; anchors.margins: 5; spacing: 1
                                        Text { text: "REC"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: (swapMetaVals.recVal * 100).toFixed(1) + "%"
                                            font.family: "monospace"; font.pixelSize: 14; font.bold: true
                                            color: swapMetaVals.recVal >= 0.35 ? theme.amber : (swapMetaVals.recVal < 0 ? theme.cyan : theme.textPrimary)
                                        }
                                    }
                                }
                                Rectangle {
                                    Layout.fillWidth: true; height: 42; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Column {
                                        anchors.fill: parent; anchors.margins: 5; spacing: 1
                                        Text { text: "BRANE"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: (swapMetaVals.brFrac * 100).toFixed(1) + "%"
                                            font.family: "monospace"; font.pixelSize: 14; font.bold: true
                                            color: theme.textPrimary
                                        }
                                    }
                                }
                            }

                            Text {
                                visible: Boolean(root.swapInspectData && root.swapInspectData.pin_armed)
                                text: root.swapInspectData ? ("PIN: " + (root.swapInspectData.pin_label || "")) : ""
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.emerald
                                wrapMode: Text.WordWrap; Layout.fillWidth: true
                            }

                            // Compact Side-by-Side Symbol+Word Action Buttons
                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                StudioButton {
                                    Layout.fillWidth: true
                                    iconName: "ic_pin"
                                    text: qsTr("Pin")
                                    compact: true
                                    edgeColor: theme.amber
                                    enabled: root.selectedSwapLayer >= 0 && root.selectedSwapPos >= 0
                                    tipHeading: qsTr("ARM DIFF AS SCULPT PIN")
                                    tip: qsTr("Lift the causal activation delta at this (layer, token) cell into a locked Autobrane sculpt pin.")
                                    onClicked: engine.inspectSwapCell(root.modelId, swapDonorPrompt.text,
                                                                      swapReceiverPrompt.text, root.swapDirection,
                                                                      root.swapSubspaceMode, root.selectedSwapLayer,
                                                                      root.selectedSwapPos, true, 1.0)
                                }
                                StudioButton {
                                    Layout.fillWidth: true
                                    iconName: "ic_open"
                                    text: qsTr("Brane")
                                    compact: true
                                    enabled: root.selectedSwapLayer >= 0
                                    tipHeading: qsTr("INSPECT LAYER ON AUTOBRANE")
                                    tip: qsTr("Jump directly to L%1 on the 3D Autobrane cortical stack.").arg(root.selectedSwapLayer)
                                    onClicked: {
                                        root.jumpAutobraneToLayer(root.selectedSwapLayer)
                                        root.openAutobraneTab()
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // Patched Tokens (minimal hairline metric bars)
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_patched_tokens) ? root.swapInspectData.top_patched_tokens : []
                                delegate: RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: JSON.stringify(modelData.token || ""); font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; Layout.preferredWidth: 74; elide: Text.ElideRight }
                                    Rectangle {
                                        Layout.fillWidth: true; height: 2; color: root.borderCol
                                        Rectangle { height: parent.height; width: parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.prob || 0))); color: theme.amber }
                                    }
                                    Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.amber; Layout.preferredWidth: 40; horizontalAlignment: Text.AlignRight }
                                }
                            }

                            Rectangle {
                                visible: Boolean(root.swapInspectData && root.swapInspectData.top_baseline_tokens && root.swapInspectData.top_baseline_tokens.length > 0)
                                Layout.fillWidth: true; height: 1; color: root.borderCol
                            }

                            // Baseline Tokens
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_baseline_tokens) ? root.swapInspectData.top_baseline_tokens : []
                                delegate: RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true; spacing: 6
                                    Text { text: JSON.stringify(modelData.token || ""); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 74; elide: Text.ElideRight }
                                    Rectangle {
                                        Layout.fillWidth: true; height: 2; color: root.borderCol
                                        Rectangle { height: parent.height; width: parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.prob || 0))); color: theme.textMuted }
                                    }
                                    Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.preferredWidth: 40; horizontalAlignment: Text.AlignRight }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // Risen 256D Brane Concepts (2px amber left tick)
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_risen_concepts) ? root.swapInspectData.top_risen_concepts : []
                                delegate: Item {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 22
                                    Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: theme.amber }
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 2
                                        Text { text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: root.signedFixed(modelData.delta_cos, 3); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.amber }
                                    }
                                }
                            }

                            // Fallen 256D Brane Concepts (2px cyan left tick)
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_fallen_concepts) ? root.swapInspectData.top_fallen_concepts : []
                                delegate: Item {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 22
                                    Rectangle { anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 2; color: theme.cyan }
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 2
                                        Text { text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: root.signedFixed(modelData.delta_cos, 3); font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.cyan }
                                    }
                                }
                            }

                            Item { Layout.preferredHeight: 10 }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 3: LOGIT RACE (Exact Linear Residual-Ledger Margin Walk x Brane / OOB / ξ)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    // Top bar
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 40
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 8
                            TechPill {
                                text: root.racePlaying ? qsTr("Pause") : qsTr("▶ Play")
                                active: root.racePlaying
                                activeColor: "#34D399"
                                enabled: Boolean(root.raceData && root.raceData.steps && root.raceData.steps.length > 1)
                                onClicked: {
                                    var steps = (root.raceData && root.raceData.steps) ? root.raceData.steps : []
                                    if (!root.racePlaying && root.activeRaceStep >= steps.length - 1)
                                        root.activeRaceStep = 0
                                    root.racePlaying = !root.racePlaying
                                }
                            }
                            TechPill {
                                text: "BRANE/OOB SPLIT"
                                active: root.raceShowBraneSplit
                                activeColor: "#38BDF8"
                                onClicked: root.raceShowBraneSplit = !root.raceShowBraneSplit
                            }
                            Rectangle {
                                id: raceExactBadge
                                readonly property real exactErr: root.raceData ? Number(root.raceData.exactness_error || 0) : -1
                                readonly property bool errGood: exactErr >= 0 && exactErr < 0.001
                                height: 24; implicitWidth: exactBadgeTxt.implicitWidth + 14; radius: 0
                                color: exactErr < 0 ? root.cellCol : (errGood ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.14) : Qt.rgba(theme.amber.r, theme.amber.g, theme.amber.b, 0.14))
                                border.width: 1; border.color: exactErr < 0 ? root.borderCol : (errGood ? theme.emerald : theme.amber)
                                Text {
                                    id: exactBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: raceExactBadge.exactErr < 0 ? theme.textMuted : (raceExactBadge.errGood ? theme.emerald : theme.amber)
                                    text: raceExactBadge.exactErr < 0
                                          ? "EXACT ERR —"
                                          : (raceExactBadge.exactErr < 0.001 ? "EXACT ERR < 0.001" : ("EXACT ERR " + raceExactBadge.exactErr.toFixed(4)))
                                }
                            }
                            Item { Layout.fillWidth: true }
                            StudioButton {
                                objectName: "runRaceBtn"
                                compact: true; quiet: true
                                accent: root.accentCol
                                enabled: !engine.raceBusy && !root.sweepRunning
                                text: engine.raceBusy ? qsTr("Tracing…") : qsTr("Re-run race")
                                onClicked: root.runSingleLens("race")
                            }
                        }
                    }

                    // Upper Tier: 2D Tip-to-Tail Margin Vector Walk
                    Item {
                        Layout.fillWidth: true; Layout.fillHeight: true
                        clip: true

                        Canvas {
                            id: raceWalkCanvas
                            objectName: "raceWalkCanvas"
                            anchors.fill: parent
                            property var stepPts: []

                            onWidthChanged: requestPaint()
                            onHeightChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()

                            onPaint: {
                                var ctx = getContext("2d")
                                if (!ctx) return
                                var W = width
                                var H = height
                                if (W < 30 || H < 30) return

                                ctx.save()
                                ctx.fillStyle = String(root.groundCol)
                                ctx.fillRect(0, 0, W, H)

                                var data = root.raceData
                                var steps = (data && data.steps) ? data.steps : []
                                if (!data || steps.length === 0) {
                                    stepPts = []
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("LOGIT RACE · Exact linear residual-ledger 2D margin walk", W * 0.5, H * 0.46)
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "10px monospace"
                                    ctx.fillText("Click RUN RACE to decompose every layer's margin push into 256D Brane + OOB h⊥ + ξ atoms", W * 0.5, H * 0.46 + 20)
                                    ctx.restore()
                                    return
                                }

                                var activeIdx = Math.max(0, Math.min(steps.length - 1, root.activeRaceStep))
                                var cTexts = data.candidate_texts || ["w", "r1", "r2"]
                                var cProbs = data.actual_final_probs || [0, 0, 0]
                                var wTxt = root.cleanTok(cTexts[0])
                                var r1Txt = root.cleanTok(cTexts[1])
                                var r2Txt = root.cleanTok(cTexts[2])

                                var padL = 56
                                var padR = 26
                                var padT = 36
                                var padB = 34
                                var pw = Math.max(40, W - padL - padR)
                                var ph = Math.max(40, H - padT - padB)

                                // Compute bounds covering (0,0), all cumulative steps, and active Brane split waypoint
                                var minX = 0.0, maxX = 0.0, minY = 0.0, maxY = 0.0
                                for (var i = 0; i < steps.length; ++i) {
                                    var sx = Number(steps[i].cum_margin_r1 || 0)
                                    var sy = Number(steps[i].cum_margin_r2 || 0)
                                    if (sx < minX) minX = sx
                                    if (sx > maxX) maxX = sx
                                    if (sy < minY) minY = sy
                                    if (sy > maxY) maxY = sy
                                }
                                if (root.raceShowBraneSplit) {
                                    var ast = steps[activeIdx]
                                    var px0 = activeIdx > 0 ? Number(steps[activeIdx - 1].cum_margin_r1 || 0) : 0.0
                                    var py0 = activeIdx > 0 ? Number(steps[activeIdx - 1].cum_margin_r2 || 0) : 0.0
                                    var bx = px0 + Number(ast.brane_margin_r1 || 0)
                                    var by = py0 + Number(ast.brane_margin_r2 || 0)
                                    minX = Math.min(minX, bx); maxX = Math.max(maxX, bx)
                                    minY = Math.min(minY, by); maxY = Math.max(maxY, by)
                                }
                                var spanX = Math.max(1.0, maxX - minX)
                                var spanY = Math.max(1.0, maxY - minY)
                                minX -= spanX * 0.14; maxX += spanX * 0.14
                                minY -= spanY * 0.14; maxY += spanY * 0.14

                                function toX(v) { return padL + ((v - minX) / Math.max(1e-5, maxX - minX)) * pw }
                                function toY(v) { return padT + ph - ((v - minY) / Math.max(1e-5, maxY - minY)) * ph }

                                // Plot frame
                                ctx.fillStyle = String(theme.well)
                                ctx.fillRect(padL, padT, pw, ph)
                                ctx.strokeStyle = String(theme.border)
                                ctx.lineWidth = 1
                                ctx.strokeRect(padL, padT, pw, ph)

                                var zx = toX(0)
                                var zy = toY(0)

                                // Subtle emerald tint on (+, +) winner-leads-both quadrant
                                if (zx < padL + pw && zy > padT) {
                                    var qx = Math.max(padL, zx)
                                    var qy = padT
                                    var qw = (padL + pw) - qx
                                    var qh = Math.min(padT + ph, zy) - padT
                                    if (qw > 2 && qh > 2) {
                                        ctx.fillStyle = theme.lightMode ? "rgba(4, 120, 87, 0.07)" : "rgba(52, 211, 153, 0.05)"
                                        ctx.fillRect(qx, qy, qw, qh)
                                        ctx.fillStyle = theme.lightMode ? "rgba(4, 120, 87, 0.85)" : "rgba(110, 231, 183, 0.65)"
                                        ctx.font = "9px monospace"
                                        ctx.textAlign = "right"
                                        ctx.textBaseline = "top"
                                        ctx.fillText("WINNER LEADS BOTH (+,+)", padL + pw - 8, padT + 6)
                                    }
                                }

                                // Zero crosshairs
                                ctx.save()
                                ctx.strokeStyle = theme.lightMode ? "rgba(20, 20, 22, 0.26)" : "rgba(255, 255, 255, 0.28)"
                                ctx.lineWidth = 1
                                if (ctx.setLineDash) ctx.setLineDash([4, 4])
                                if (zx >= padL && zx <= padL + pw) {
                                    ctx.beginPath(); ctx.moveTo(zx, padT); ctx.lineTo(zx, padT + ph); ctx.stroke()
                                }
                                if (zy >= padT && zy <= padT + ph) {
                                    ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(padL + pw, zy); ctx.stroke()
                                }
                                ctx.restore()

                                // Axis labels
                                ctx.fillStyle = String(theme.textMuted)
                                ctx.font = "10px monospace"
                                ctx.textAlign = "center"
                                ctx.textBaseline = "top"
                                ctx.fillText("X = margin(\"" + wTxt + "\" − \"" + r1Txt + "\")", padL + pw * 0.5, padT + ph + 10)

                                ctx.save()
                                ctx.translate(14, padT + ph * 0.5)
                                ctx.rotate(-Math.PI * 0.5)
                                ctx.textAlign = "center"
                                ctx.textBaseline = "top"
                                ctx.fillText("Y = margin(\"" + wTxt + "\" − \"" + r2Txt + "\")", 0, 0)
                                ctx.restore()

                                // Candidate Legend top strip
                                ctx.font = "bold 10px monospace"
                                ctx.textAlign = "left"
                                ctx.textBaseline = "middle"
                                ctx.fillStyle = String(theme.amber)
                                var leg = "WINNER \"" + wTxt + "\" (" + (Number(cProbs[0] || 0) * 100).toFixed(1) + "%)"
                                ctx.fillText(leg, padL, 16)
                                var legW = ctx.measureText(leg).width
                                ctx.font = "10px monospace"
                                ctx.fillStyle = String(theme.cyan)
                                var leg1 = "   vs R1 \"" + r1Txt + "\" (" + (Number(cProbs[1] || 0) * 100).toFixed(1) + "%)"
                                ctx.fillText(leg1, padL + legW, 16)
                                var leg1W = ctx.measureText(leg1).width
                                ctx.fillStyle = theme.lightMode ? "#7E22CE" : "#E879F9"
                                ctx.fillText("   vs R2 \"" + r2Txt + "\" (" + (Number(cProbs[2] || 0) * 100).toFixed(1) + "%)", padL + legW + leg1W, 16)

                                // Origin marker (0, 0)
                                ctx.fillStyle = String(theme.textPrimary)
                                ctx.beginPath(); ctx.arc(zx, zy, 3.2, 0, Math.PI * 2); ctx.fill()
                                ctx.fillStyle = String(theme.textMuted)
                                ctx.font = "9px monospace"
                                ctx.textAlign = "left"
                                ctx.fillText("(0,0)", zx + 5, zy - 6)

                                // Ghost future trajectory beyond activeIdx
                                if (activeIdx < steps.length - 1) {
                                    ctx.save()
                                    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)"
                                    ctx.lineWidth = 1.2
                                    if (ctx.setLineDash) ctx.setLineDash([3, 4])
                                    ctx.beginPath()
                                    ctx.moveTo(toX(Number(steps[activeIdx].cum_margin_r1 || 0)),
                                               toY(Number(steps[activeIdx].cum_margin_r2 || 0)))
                                    for (var g = activeIdx + 1; g < steps.length; ++g) {
                                        ctx.lineTo(toX(Number(steps[g].cum_margin_r1 || 0)),
                                                   toY(Number(steps[g].cum_margin_r2 || 0)))
                                    }
                                    ctx.stroke()
                                    ctx.restore()
                                }

                                // Cumulative tip-to-tail polyline from (0,0) through activeIdx
                                var pts = []
                                var prevX = zx
                                var prevY = zy
                                for (var k = 0; k < steps.length; ++k) {
                                    var st = steps[k]
                                    var nx = toX(Number(st.cum_margin_r1 || 0))
                                    var ny = toY(Number(st.cum_margin_r2 || 0))
                                    pts.push({ x: nx, y: ny, idx: k })

                                    if (k <= activeIdx) {
                                        var frac = steps.length > 1 ? (k / (steps.length - 1)) : 1.0
                                        var segCol = root.depthGradientCss(frac)
                                        ctx.strokeStyle = segCol
                                        ctx.lineWidth = (k === activeIdx) ? 2.6 : 1.8
                                        ctx.beginPath()
                                        ctx.moveTo(prevX, prevY)
                                        ctx.lineTo(nx, ny)
                                        ctx.stroke()

                                        var segLen = Math.hypot(nx - prevX, ny - prevY)
                                        if (segLen >= 9.0) {
                                            var ang = Math.atan2(ny - prevY, nx - prevX)
                                            root.drawArrowHead(ctx, nx, ny, ang, k === activeIdx ? 8 : 6, segCol)
                                        }

                                        ctx.fillStyle = segCol
                                        ctx.beginPath()
                                        ctx.arc(nx, ny, k === activeIdx ? 4.8 : 2.6, 0, Math.PI * 2)
                                        ctx.fill()
                                    } else {
                                        ctx.fillStyle = "rgba(148, 163, 184, 0.40)"
                                        ctx.beginPath(); ctx.arc(nx, ny, 2.2, 0, Math.PI * 2); ctx.fill()
                                    }
                                    prevX = nx
                                    prevY = ny
                                }
                                stepPts = pts

                                // 256D Brane (cyan dashed) + OOB h⊥ (amber) decomposition sub-vectors at active layer
                                if (root.raceShowBraneSplit) {
                                    var cur = steps[activeIdx]
                                    var startMx = activeIdx > 0 ? Number(steps[activeIdx - 1].cum_margin_r1 || 0) : 0.0
                                    var startMy = activeIdx > 0 ? Number(steps[activeIdx - 1].cum_margin_r2 || 0) : 0.0
                                    var midMx = startMx + Number(cur.brane_margin_r1 || 0)
                                    var midMy = startMy + Number(cur.brane_margin_r2 || 0)
                                    var endMx = Number(cur.cum_margin_r1 || 0)
                                    var endMy = Number(cur.cum_margin_r2 || 0)

                                    var sx0 = toX(startMx), sy0 = toY(startMy)
                                    var sxM = toX(midMx),   syM = toY(midMy)
                                    var sx1 = toX(endMx),   sy1 = toY(endMy)

                                    // Cyan dashed 256D Brane sub-vector
                                    if (Math.hypot(sxM - sx0, syM - sy0) > 1.5) {
                                        ctx.save()
                                        ctx.strokeStyle = String(theme.cyan)
                                        ctx.lineWidth = 2.0
                                        if (ctx.setLineDash) ctx.setLineDash([5, 3])
                                        ctx.beginPath(); ctx.moveTo(sx0, sy0); ctx.lineTo(sxM, syM); ctx.stroke()
                                        ctx.restore()
                                        root.drawArrowHead(ctx, sxM, syM, Math.atan2(syM - sy0, sxM - sx0), 7, String(theme.cyan))
                                        ctx.fillStyle = String(theme.cyan)
                                        ctx.font = "bold 9px monospace"
                                        ctx.textAlign = "left"
                                        ctx.fillText("256D BRANE", (sx0 + sxM) * 0.5 + 5, (sy0 + syM) * 0.5 - 5)
                                    }

                                    // Amber OOB h⊥ sub-vector
                                    if (Math.hypot(sx1 - sxM, sy1 - syM) > 1.5) {
                                        ctx.save()
                                        ctx.strokeStyle = String(theme.amber)
                                        ctx.lineWidth = 2.0
                                        ctx.beginPath(); ctx.moveTo(sxM, syM); ctx.lineTo(sx1, sy1); ctx.stroke()
                                        ctx.restore()
                                        root.drawArrowHead(ctx, sx1, sy1, Math.atan2(sy1 - syM, sx1 - sxM), 7, String(theme.amber))
                                        ctx.fillStyle = String(theme.amber)
                                        ctx.font = "bold 9px monospace"
                                        ctx.textAlign = "left"
                                        ctx.fillText("OOB h⊥", (sxM + sx1) * 0.5 + 5, (syM + sy1) * 0.5 + 9)
                                    }
                                }

                                // Highlight active step halo & label
                                var ap = pts[activeIdx]
                                if (ap) {
                                    ctx.strokeStyle = String(theme.textPrimary)
                                    ctx.lineWidth = 1.8
                                    ctx.beginPath(); ctx.arc(ap.x, ap.y, 7.5, 0, Math.PI * 2); ctx.stroke()
                                    ctx.fillStyle = String(theme.textPrimary)
                                    ctx.font = "bold 10px monospace"
                                    ctx.textAlign = "left"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText(String(steps[activeIdx].label || ("L" + activeIdx)), ap.x + 10, ap.y - 8)
                                }

                                ctx.restore()
                            }
                        }

                        MouseArea {
                            anchors.fill: raceWalkCanvas
                            cursorShape: Qt.PointingHandCursor
                            onClicked: function(mouse) {
                                var pts = raceWalkCanvas.stepPts || []
                                if (pts.length === 0) return
                                var bestIdx = -1
                                var bestD = 32.0
                                for (var i = 0; i < pts.length; ++i) {
                                    var d = Math.hypot(pts[i].x - mouse.x, pts[i].y - mouse.y)
                                    if (d < bestD) {
                                        bestD = d
                                        bestIdx = pts[i].idx
                                    }
                                }
                                if (bestIdx >= 0) {
                                    root.racePlaying = false
                                    root.activeRaceStep = bestIdx
                                }
                            }
                        }
                    }

                    // Lower Tier: Margin-over-Depth Strip Canvas (clickable/draggable scrubber)
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 132
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; height: 1; color: root.borderCol }

                        Canvas {
                            id: raceStripCanvas
                            objectName: "raceMarginStripCanvas"
                            anchors.fill: parent
                            anchors.margins: 6
                            property var stripBox: ({ x: 40, w: 100 })

                            onWidthChanged: requestPaint()
                            onHeightChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()

                            onPaint: {
                                var ctx = getContext("2d")
                                if (!ctx) return
                                var W = width
                                var H = height
                                if (W < 30 || H < 20) return

                                ctx.save()
                                ctx.fillStyle = String(root.cellCol)
                                root.roundedRectPath(ctx, 0, 0, W, H, 4)
                                ctx.fill()
                                ctx.strokeStyle = String(root.borderCol)
                                ctx.lineWidth = 1
                                ctx.stroke()

                                var data = root.raceData
                                var steps = (data && data.steps) ? data.steps : []
                                if (!data || steps.length === 0) {
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "10px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("MARGIN OVER DEPTH STRIP · Run race to scrub layers 0..L-1", W * 0.5, H * 0.5)
                                    ctx.restore()
                                    return
                                }

                                var padL = 42, padR = 14, padT = 20, padB = 18
                                var pw = Math.max(40, W - padL - padR)
                                var ph = Math.max(24, H - padT - padB)
                                stripBox = { x: padL, w: pw }

                                var minM = 0.0, maxM = 0.0
                                for (var i = 0; i < steps.length; ++i) {
                                    var m1 = Number(steps[i].cum_margin_r1 || 0)
                                    var m2 = Number(steps[i].cum_margin_r2 || 0)
                                    minM = Math.min(minM, m1, m2)
                                    maxM = Math.max(maxM, m1, m2)
                                }
                                var padM = Math.max(0.5, (maxM - minM) * 0.14)
                                minM -= padM; maxM += padM

                                function sx(idx) {
                                    return padL + (steps.length > 1 ? (pw * idx / (steps.length - 1)) : pw * 0.5)
                                }
                                function sy(v) {
                                    return padT + ph - ((v - minM) / Math.max(1e-5, maxM - minM)) * ph
                                }

                                // Zero baseline
                                var zy = sy(0)
                                ctx.save()
                                ctx.strokeStyle = theme.lightMode ? "rgba(20, 20, 22, 0.25)" : "rgba(255, 255, 255, 0.24)"
                                ctx.lineWidth = 1
                                if (ctx.setLineDash) ctx.setLineDash([4, 3])
                                ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(padL + pw, zy); ctx.stroke()
                                ctx.restore()

                                var r2Ink = theme.lightMode ? "#7E22CE" : "#E879F9"

                                // cum_margin_r1 (cyan)
                                ctx.strokeStyle = String(theme.cyan)
                                ctx.lineWidth = 2.0
                                ctx.beginPath()
                                for (var a = 0; a < steps.length; ++a) {
                                    var ax = sx(a), ay = sy(Number(steps[a].cum_margin_r1 || 0))
                                    if (a === 0) ctx.moveTo(ax, ay); else ctx.lineTo(ax, ay)
                                }
                                ctx.stroke()

                                // cum_margin_r2 (violet/magenta)
                                ctx.strokeStyle = r2Ink
                                ctx.lineWidth = 2.0
                                ctx.beginPath()
                                for (var b = 0; b < steps.length; ++b) {
                                    var bx = sx(b), by = sy(Number(steps[b].cum_margin_r2 || 0))
                                    if (b === 0) ctx.moveTo(bx, by); else ctx.lineTo(bx, by)
                                }
                                ctx.stroke()

                                // Active step scrubber line
                                var curIdx = Math.max(0, Math.min(steps.length - 1, root.activeRaceStep))
                                var curX = sx(curIdx)
                                ctx.strokeStyle = theme.lightMode ? "rgba(20, 20, 22, 0.80)" : "rgba(255, 255, 255, 0.78)"
                                ctx.lineWidth = 1.4
                                ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, padT + ph); ctx.stroke()

                                var c1y = sy(Number(steps[curIdx].cum_margin_r1 || 0))
                                var c2y = sy(Number(steps[curIdx].cum_margin_r2 || 0))
                                ctx.fillStyle = String(theme.cyan); ctx.beginPath(); ctx.arc(curX, c1y, 3.6, 0, Math.PI * 2); ctx.fill()
                                ctx.fillStyle = r2Ink; ctx.beginPath(); ctx.arc(curX, c2y, 3.6, 0, Math.PI * 2); ctx.fill()

                                // Header + legend
                                ctx.font = "bold 9px monospace"
                                ctx.fillStyle = String(theme.textPrimary)
                                ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                ctx.fillText("MARGIN OVER DEPTH · " + String(steps[curIdx].label || ("L" + curIdx)), 8, 10)

                                ctx.font = "9px monospace"
                                ctx.textAlign = "right"
                                ctx.fillStyle = r2Ink
                                var r2Str = "● vs R2=" + root.signedFixed(steps[curIdx].cum_margin_r2, 2)
                                ctx.fillText(r2Str, W - 8, 10)
                                var r2W = ctx.measureText(r2Str).width
                                ctx.fillStyle = String(theme.cyan)
                                ctx.fillText("● vs R1=" + root.signedFixed(steps[curIdx].cum_margin_r1, 2) + "   ", W - 8 - r2W, 10)

                                // Y bounds & X ticks
                                ctx.fillStyle = String(theme.textMuted)
                                ctx.font = "8px monospace"
                                ctx.textAlign = "right"
                                ctx.fillText(maxM.toFixed(1), padL - 5, padT + 4)
                                ctx.fillText(minM.toFixed(1), padL - 5, padT + ph - 3)
                                ctx.textAlign = "left"
                                ctx.fillText(String(steps[0].label || "L0"), padL, padT + ph + 9)
                                ctx.textAlign = "right"
                                ctx.fillText(String(steps[steps.length - 1].label || ("L" + (steps.length - 1))), padL + pw, padT + ph + 9)

                                ctx.restore()
                            }
                        }

                        MouseArea {
                            anchors.fill: raceStripCanvas
                            cursorShape: Qt.PointingHandCursor
                            function scrubAt(mx) {
                                var steps = (root.raceData && root.raceData.steps) ? root.raceData.steps : []
                                if (steps.length === 0) return
                                var box = raceStripCanvas.stripBox
                                var fx = Math.max(0.0, Math.min(1.0, (mx - box.x) / Math.max(1, box.w)))
                                root.racePlaying = false
                                root.activeRaceStep = Math.round(fx * (steps.length - 1))
                            }
                            onPressed: function(mouse) { scrubAt(mouse.x) }
                            onPositionChanged: function(mouse) { if (pressed) scrubAt(mouse.x) }
                        }
                    }
                }

                // Right Logit Race Layer Inspector Drawer (width: 290)
                Rectangle {
                    Layout.preferredWidth: 290; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        id: raceScroll
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            id: raceInspectorCol
                            width: Math.max(230, raceScroll.availableWidth - 20); x: 10; y: 10; spacing: 8
                            readonly property var st: root.activeRaceStepObj
                            readonly property var cTexts: (root.raceData && root.raceData.candidate_texts) ? root.raceData.candidate_texts : ["Winner", "Rival 1", "Rival 2"]

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: raceInspectorCol.st ? qsTr("Layer %1 ledger").arg(raceInspectorCol.st.label || ("L" + raceInspectorCol.st.layer)) : qsTr("Layer ledger")
                                    font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                                    Layout.fillWidth: true
                                }
                                Text {
                                    visible: raceInspectorCol.st !== null
                                    text: raceInspectorCol.st ? ("‖Δh‖=" + Number(raceInspectorCol.st.write_norm || 0).toFixed(2)) : ""
                                    font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                }
                            }

                            Text {
                                visible: raceInspectorCol.st === null
                                text: qsTr("Run Logit Race to inspect exact per-layer Δlogits, 256D Brane vs OOB h⊥ margin split, and top ξ atom contributions.")
                                font.pixelSize: 11; color: theme.textMuted; wrapMode: Text.WordWrap; Layout.fillWidth: true
                            }

                            // Exact Δlogit[3] cards
                            Text { visible: raceInspectorCol.st !== null; text: qsTr("EXACT ΔLOGIT[3] AT LAYER"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted }
                            Repeater {
                                model: raceInspectorCol.st ? [0, 1, 2] : []
                                delegate: Rectangle {
                                    id: raceLogitCard
                                    required property int modelData
                                    readonly property var st: root.activeRaceStepObj
                                    readonly property var cTexts: (root.raceData && root.raceData.candidate_texts) ? root.raceData.candidate_texts : ["", "", ""]
                                    readonly property real dVal: (st && st.delta_logits && modelData < st.delta_logits.length) ? Number(st.delta_logits[modelData]) : 0
                                    readonly property real cVal: (st && st.cum_logits && modelData < st.cum_logits.length) ? Number(st.cum_logits[modelData]) : 0
                                    readonly property color roleCol: modelData === 0 ? theme.amber : (modelData === 1 ? theme.cyan : (theme.lightMode ? "#7E22CE" : "#E879F9"))
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7; spacing: 6
                                        Text {
                                            text: (raceLogitCard.modelData === 0 ? "W" : ("R" + raceLogitCard.modelData)) + " \"" + root.cleanTok(raceLogitCard.cTexts[raceLogitCard.modelData]) + "\""
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: raceLogitCard.roleCol
                                            Layout.fillWidth: true; elide: Text.ElideRight
                                        }
                                        Text {
                                            text: root.signedFixed(raceLogitCard.dVal, 3)
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                            color: raceLogitCard.dVal >= 0 ? theme.emerald : theme.crimson
                                        }
                                        Text {
                                            text: "Σ" + raceLogitCard.cVal.toFixed(1)
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                        }
                                    }
                                }
                            }

                            // Δmargin vs rival1 & rival2
                            Rectangle {
                                visible: raceInspectorCol.st !== null
                                Layout.fillWidth: true; implicitHeight: 46; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 6; spacing: 8
                                    Column {
                                        Layout.fillWidth: true; spacing: 2
                                        Text { text: "ΔMARGIN vs R1"; font.family: "monospace"; font.pixelSize: 9; color: theme.cyan }
                                        Text {
                                            text: root.activeRaceStepObj ? root.signedFixed(root.activeRaceStepObj.delta_margin_r1, 3) : "—"
                                            font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary
                                        }
                                    }
                                    Rectangle { width: 1; Layout.fillHeight: true; color: root.borderCol }
                                    Column {
                                        Layout.fillWidth: true; spacing: 2
                                        Text { text: "ΔMARGIN vs R2"; font.family: "monospace"; font.pixelSize: 9; color: theme.lightMode ? "#7E22CE" : "#E879F9" }
                                        Text {
                                            text: root.activeRaceStepObj ? root.signedFixed(root.activeRaceStepObj.delta_margin_r2, 3) : "—"
                                            font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary
                                        }
                                    }
                                }
                            }

                            Rectangle { visible: raceInspectorCol.st !== null; Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // 256D Brane vs OOB h⊥ Margin Split Bars
                            Text {
                                visible: raceInspectorCol.st !== null
                                text: qsTr("256D BRANE vs OOB (h⊥) MARGIN SPLIT")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.cyan
                            }
                            Repeater {
                                model: raceInspectorCol.st ? [
                                    { title: "vs R1", brane: Number(raceInspectorCol.st.brane_margin_r1 || 0), oob: Number(raceInspectorCol.st.oob_margin_r1 || 0) },
                                    { title: "vs R2", brane: Number(raceInspectorCol.st.brane_margin_r2 || 0), oob: Number(raceInspectorCol.st.oob_margin_r2 || 0) }
                                ] : []
                                delegate: Rectangle {
                                    id: raceSplitCard
                                    required property var modelData
                                    readonly property real totalMag: Math.max(1e-4, Math.abs(modelData.brane) + Math.abs(modelData.oob))
                                    readonly property real brShare: Math.abs(modelData.brane) / totalMag
                                    Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 0
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 4
                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text { text: raceSplitCard.modelData.title; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                            Item { Layout.fillWidth: true }
                                            Text { text: "B:" + root.signedFixed(raceSplitCard.modelData.brane, 2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.cyan }
                                            Text { text: "OOB:" + root.signedFixed(raceSplitCard.modelData.oob, 2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.amber }
                                        }
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 0; color: "#1E293B"; clip: true
                                            Rectangle {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: parent.width * raceSplitCard.brShare; color: theme.cyan
                                            }
                                            Rectangle {
                                                anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: parent.width * (1.0 - raceSplitCard.brShare); color: theme.amber
                                            }
                                        }
                                    }
                                }
                            }

                            // Top Aligned 256D Brane Concept
                            Rectangle {
                                visible: raceInspectorCol.st !== null
                                Layout.fillWidth: true; implicitHeight: braneInfoCol.implicitHeight + 12; radius: 0
                                color: Qt.rgba(0.22, 0.74, 0.97, 0.10); border.width: 1; border.color: Qt.rgba(0.22, 0.74, 0.97, 0.35)
                                ColumnLayout {
                                    id: braneInfoCol
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: "TOP 256D BRANE CONCEPT"; font.family: "monospace"; font.pixelSize: 9; color: theme.cyan }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: root.activeRaceStepObj ? ("E=" + (Number(root.activeRaceStepObj.brane_energy_frac || 0) * 100).toFixed(0) + "%") : ""
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.cyan
                                        }
                                    }
                                    Text {
                                        text: (root.activeRaceStepObj && root.activeRaceStepObj.top_brane_concept)
                                              ? (root.activeRaceStepObj.top_brane_concept + "  (cos " + Number(root.activeRaceStepObj.top_brane_cos || 0).toFixed(3) + ")")
                                              : "—"
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                }
                            }

                            // Top ξ Atom Margin Contribution
                            Rectangle {
                                visible: raceInspectorCol.st !== null
                                Layout.fillWidth: true; implicitHeight: xiInfoCol.implicitHeight + 12; radius: 0
                                color: Qt.rgba(0.06, 0.72, 0.51, 0.10); border.width: 1; border.color: Qt.rgba(0.20, 0.83, 0.60, 0.38)
                                ColumnLayout {
                                    id: xiInfoCol
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    Text { text: "TOP ξ ATOM MARGIN CONTRIBUTION"; font.family: "monospace"; font.pixelSize: 9; color: theme.emerald }
                                    Text {
                                        text: (root.activeRaceStepObj && root.activeRaceStepObj.top_xi_label)
                                              ? root.activeRaceStepObj.top_xi_label
                                              : qsTr("No ξ atom aligned at this layer")
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.textPrimary
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                    RowLayout {
                                        visible: Boolean(root.activeRaceStepObj && root.activeRaceStepObj.top_xi_label)
                                        spacing: 10
                                        Text {
                                            text: "ξ→R1 " + root.signedFixed(root.activeRaceStepObj ? root.activeRaceStepObj.xi_margin_r1 : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.emerald
                                        }
                                        Text {
                                            text: "ξ→R2 " + root.signedFixed(root.activeRaceStepObj ? root.activeRaceStepObj.xi_margin_r2 : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.emerald
                                        }
                                    }
                                }
                            }

                            StudioButton {
                                visible: raceInspectorCol.st !== null
                                Layout.fillWidth: true
                                text: raceInspectorCol.st ? qsTr("INSPECT L%1 ON AUTOBRANE →").arg(raceInspectorCol.st.layer) : qsTr("INSPECT ON AUTOBRANE →")
                                primary: true; compact: true
                                accent: root.accentCol
                                onClicked: {
                                    if (!root.activeRaceStepObj) return
                                    root.jumpAutobraneToLayer(Number(root.activeRaceStepObj.layer))
                                    root.openAutobraneTab()
                                }
                            }

                            Item { Layout.preferredHeight: 10 }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 4: THOUGHT CHAIN (Causal Concept-to-Concept Graph: Verbal + ξ Atoms + Brane)
            // ══════════════════════════════════════════════════════════════════════════════════
            RowLayout {
                spacing: 0
                ColumnLayout {
                    Layout.fillWidth: true; Layout.fillHeight: true; spacing: 0

                    // Top bar (compact single row: params + honesty badges + Re-run + Autobrane overlay CTA)
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 42
                        color: root.panelCol
                        Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 8
                            TechStepper {
                                prefix: "THOUGHTS"
                                value: root.chainMaxThoughts; minVal: 2; maxVal: 14
                                onStepped: function(v) { root.chainMaxThoughts = v }
                            }
                            TechPill {
                                text: "INCLUDE ξ ATOMS"
                                active: root.chainIncludeXi
                                activeColor: "#34D399"
                                onClicked: root.chainIncludeXi = !root.chainIncludeXi
                            }
                            // Honesty badge: knockout_mode
                            Rectangle {
                                id: chainKmBadge
                                readonly property string km: (root.chainData && root.chainData.knockout_mode) ? String(root.chainData.knockout_mode) : ""
                                readonly property bool multi: km === "stream_multi_layer"
                                height: 22; implicitWidth: kmTxt.implicitWidth + 12; radius: 0
                                color: km.length === 0 ? root.cellCol : (multi ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.14) : Qt.rgba(theme.amber.r, theme.amber.g, theme.amber.b, 0.14))
                                border.width: 1; border.color: km.length === 0 ? root.borderCol : (multi ? theme.emerald : theme.amber)
                                Text {
                                    id: kmTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: chainKmBadge.km.length === 0 ? theme.textMuted : (chainKmBadge.multi ? theme.emerald : theme.amber)
                                    text: chainKmBadge.km.length === 0
                                          ? "KNOCKOUT MODE: —"
                                          : (chainKmBadge.multi ? "STREAM MULTI-LAYER" : "PEAK LAYER")
                                }
                            }
                            // Brane dim badge
                            Rectangle {
                                id: chainBraneBadge
                                readonly property bool hasB: Boolean(root.chainData && root.chainData.has_brane)
                                height: 22; implicitWidth: cBrTxt.implicitWidth + 12; radius: 0
                                color: hasB ? Qt.rgba(theme.cyan.r, theme.cyan.g, theme.cyan.b, 0.14) : root.cellCol
                                border.width: 1; border.color: hasB ? theme.cyan : root.borderCol
                                Text {
                                    id: cBrTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: chainBraneBadge.hasB
                                    color: chainBraneBadge.hasB ? theme.cyan : theme.textMuted
                                    text: chainBraneBadge.hasB ? (Number(root.chainData.brane_k_dim || 256) + "D BRANE") : "NO BRANE"
                                }
                            }
                            Text {
                                visible: root.chainData !== null
                                text: root.chainData
                                      ? ("OUT \"" + root.cleanTok(root.chainData.target_token_text) + "\" (" +
                                         (Number(root.chainData.target_base_prob || 0) * 100).toFixed(1) + "%) · " +
                                         (root.chainData.nodes ? root.chainData.nodes.length : 0) + "N / " +
                                         (root.chainData.edges ? root.chainData.edges.length : 0) + "E")
                                      : ""
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                Layout.fillWidth: true; elide: Text.ElideRight
                            }
                            Item { visible: root.chainData === null; Layout.fillWidth: true }
                            StudioButton {
                                objectName: "runChainBtn"
                                compact: true; quiet: true
                                accent: root.accentCol
                                enabled: !engine.thoughtChainBusy && !root.sweepRunning
                                text: engine.thoughtChainBusy ? qsTr("Knocking out…") : qsTr("Re-run chain")
                                onClicked: root.runSingleLens("chain")
                            }
                            StudioButton {
                                objectName: "overlayChainOnAutobraneBtn"
                                text: qsTr("OVERLAY ON AUTOBRANE →")
                                primary: root.chainHasBraneNodes
                                compact: true
                                accent: "#FBBF24"
                                enabled: root.chainHasBraneNodes
                                onClicked: root.overlayThoughtChainOnAutobrane(root.chainData)
                            }
                        }
                    }

                    // Thought Chain Causal Graph Canvas
                    Item {
                        Layout.fillWidth: true; Layout.fillHeight: true
                        clip: true

                        Canvas {
                            id: chainCanvas
                            objectName: "thoughtChainCanvas"
                            anchors.fill: parent
                            property var nodeRects: []

                            onWidthChanged: requestPaint()
                            onHeightChanged: requestPaint()
                            onVisibleChanged: if (visible) requestPaint()

                            onPaint: {
                                var ctx = getContext("2d")
                                if (!ctx) return
                                var W = width
                                var H = height
                                if (W < 40 || H < 40) return

                                ctx.save()
                                ctx.fillStyle = String(root.groundCol)
                                ctx.fillRect(0, 0, W, H)

                                var data = root.chainData
                                var nodes = (data && data.nodes) ? data.nodes : []
                                var edges = (data && data.edges) ? data.edges : []
                                var tokens = (data && data.prompt_tokens) ? data.prompt_tokens : []
                                var capLayers = (data && data.capture_layers) ? data.capture_layers : []

                                if (!data || nodes.length === 0) {
                                    nodeRects = []
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("THOUGHT CHAIN · Causal concept-to-concept graph (Verbal + ξ Atoms + Output)", W * 0.5, H * 0.46)
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "10px monospace"
                                    ctx.fillText("Click RUN CHAIN to trace causal knockouts · Hover any node to preview live downstream lesion curves", W * 0.5, H * 0.46 + 20)
                                    ctx.restore()
                                    return
                                }

                                var nP = Math.max(1, tokens.length)
                                var minL = capLayers.length > 0 ? Number(capLayers[0]) : 0
                                var maxL = capLayers.length > 0 ? Number(capLayers[capLayers.length - 1]) : 1
                                for (var ni = 0; ni < nodes.length; ++ni) {
                                    var pl = Number(nodes[ni].peak_layer || 0)
                                    if (pl < minL) minL = pl
                                    if (pl > maxL) maxL = pl
                                }
                                if (maxL <= minL) maxL = minL + 1

                                var padL = 52
                                var padR = 24
                                var padT = 28
                                var padB = 34
                                var pw = Math.max(80, W - padL - padR)
                                var ph = Math.max(80, H - padT - padB)

                                function xForPos(pos) {
                                    return padL + ((pos + 0.5) / nP) * pw
                                }
                                function yForLayer(layerVal) {
                                    var f = (layerVal - minL) / Math.max(1e-4, maxL - minL)
                                    return padT + ph - f * ph
                                }

                                // Header + legend
                                ctx.fillStyle = String(theme.textPrimary)
                                ctx.font = "bold 10px monospace"
                                ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                ctx.fillText(root.hoverChainNodeId
                                             ? ("LIVE LESION PREVIEW · knocking out \"" + root.chainNodeLabel(root.hoverChainNodeId) + "\"")
                                             : ("CAUSAL THOUGHT GRAPH · hover any node to lesion downstream sparklines"),
                                             padL, 14)

                                ctx.font = "9px monospace"; ctx.textAlign = "right"
                                ctx.fillStyle = String(theme.textMuted)
                                ctx.fillText("orange +support · blue −inhibit · dashed sub-ctrl", padL + pw, 14)

                                // Background grid: vertical token columns & horizontal capture layers
                                ctx.strokeStyle = theme.lightMode ? "rgba(20,20,22,0.08)" : "rgba(242,242,245,0.07)"
                                ctx.lineWidth = 1
                                var colStride = Math.max(1, Math.ceil(42 / Math.max(1, pw / nP)))
                                for (var p = 0; p < nP; ++p) {
                                    var cx = xForPos(p)
                                    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke()
                                    if (p % colStride === 0 || p === nP - 1) {
                                        ctx.fillStyle = String(theme.textMuted)
                                        ctx.font = "9px monospace"
                                        ctx.textAlign = "center"; ctx.textBaseline = "top"
                                        var tt = root.cleanTok(tokens[p])
                                        ctx.fillText(tt.length > 8 ? tt.slice(0, 7) + "…" : tt, cx, padT + ph + 8)
                                    }
                                }

                                var yTicks = capLayers.length > 0 ? capLayers : [minL, Math.round((minL + maxL) * 0.5), maxL]
                                var yStride = Math.max(1, Math.ceil(yTicks.length / 8))
                                for (var yi = 0; yi < yTicks.length; ++yi) {
                                    if (yi % yStride !== 0 && yi !== yTicks.length - 1) continue
                                    var lv = Number(yTicks[yi])
                                    var gy = yForLayer(lv)
                                    ctx.strokeStyle = theme.lightMode ? "rgba(20,20,22,0.08)" : "rgba(242,242,245,0.07)"
                                    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke()
                                    ctx.fillStyle = String(theme.textMuted)
                                    ctx.font = "9px monospace"
                                    ctx.textAlign = "right"; ctx.textBaseline = "middle"
                                    ctx.fillText("L" + lv, padL - 8, gy)
                                }

                                // Compute node card rectangles with deterministic anti-overlap stagger
                                var cardW = Math.max(92, Math.min(134, (pw / Math.max(2, Math.min(nP, 8))) * 0.92))
                                var cardH = 48
                                var buckets = {}
                                for (var i = 0; i < nodes.length; ++i) {
                                    var n = nodes[i]
                                    var bKey = String(n.pos) + ":" + Math.round(Number(n.peak_layer || 0) / Math.max(1, (maxL - minL) / 8))
                                    if (!buckets[bKey]) buckets[bKey] = []
                                    buckets[bKey].push(i)
                                }

                                var layoutById = {}
                                var rects = []
                                for (var j = 0; j < nodes.length; ++j) {
                                    var nd = nodes[j]
                                    var bk = String(nd.pos) + ":" + Math.round(Number(nd.peak_layer || 0) / Math.max(1, (maxL - minL) / 8))
                                    var grp = buckets[bk] || [j]
                                    var slot = grp.indexOf(j)
                                    var offsetY = (slot - (grp.length - 1) * 0.5) * (cardH + 8)
                                    var rawCx = xForPos(Number(nd.pos || 0))
                                    var rawCy = yForLayer(Number(nd.peak_layer || 0)) + offsetY
                                    var rx = Math.max(padL + 2, Math.min(padL + pw - cardW - 2, rawCx - cardW * 0.5))
                                    var ry = Math.max(padT + 2, Math.min(padT + ph - cardH - 2, rawCy - cardH * 0.5))
                                    var item = {
                                        id: nd.id,
                                        x: rx, y: ry, w: cardW, h: cardH,
                                        cx: rx + cardW * 0.5, cy: ry + cardH * 0.5,
                                        node: nd
                                    }
                                    layoutById[nd.id] = item
                                    rects.push(item)
                                }

                                // Deterministic 2D AABB relaxation so adjacent/same-position thoughts never overlap
                                var padGapX = 8
                                var padGapY = 10
                                for (var iter = 0; iter < 16; ++iter) {
                                    var movedAny = false
                                    for (var a = 0; a < rects.length; ++a) {
                                        for (var b = a + 1; b < rects.length; ++b) {
                                            var ra = rects[a], rb = rects[b]
                                            var ox = Math.min(ra.x + ra.w + padGapX, rb.x + rb.w + padGapX) - Math.max(ra.x, rb.x)
                                            var oy = Math.min(ra.y + ra.h + padGapY, rb.y + rb.h + padGapY) - Math.max(ra.y, rb.y)
                                            if (ox > 0 && oy > 0) {
                                                // Prefer vertical push to preserve token-position x alignment; nudge x if needed
                                                var pushY = oy * 0.52 + 1
                                                var signY = (ra.y + ra.h * 0.5 <= rb.y + rb.h * 0.5) ? -1 : 1
                                                ra.y = Math.max(padT + 2, Math.min(padT + ph - ra.h - 2, ra.y + signY * pushY))
                                                rb.y = Math.max(padT + 2, Math.min(padT + ph - rb.h - 2, rb.y - signY * pushY))
                                                var oyAfter = Math.min(ra.y + ra.h + padGapY, rb.y + rb.h + padGapY) - Math.max(ra.y, rb.y)
                                                if (oyAfter > 0) {
                                                    var pushX = ox * 0.35 + 2
                                                    var signX = (ra.x <= rb.x) ? -1 : 1
                                                    ra.x = Math.max(padL + 2, Math.min(padL + pw - ra.w - 2, ra.x + signX * pushX))
                                                    rb.x = Math.max(padL + 2, Math.min(padL + pw - rb.w - 2, rb.x - signX * pushX))
                                                }
                                                ra.cx = ra.x + ra.w * 0.5; ra.cy = ra.y + ra.h * 0.5
                                                rb.cx = rb.x + rb.w * 0.5; rb.cy = rb.y + rb.h * 0.5
                                                movedAny = true
                                            }
                                        }
                                    }
                                    if (!movedAny) break
                                }
                                nodeRects = rects

                                // Build hover-to-lesion downstream lookup map (dst_id -> edge)
                                var hoverId = root.hoverChainNodeId
                                var lesionByDst = {}
                                if (hoverId && hoverId.length > 0) {
                                    for (var ei = 0; ei < edges.length; ++ei) {
                                        if (edges[ei].src_id === hoverId) {
                                            lesionByDst[edges[ei].dst_id] = edges[ei]
                                        }
                                    }
                                }

                                // Draw curved Bezier causal arrows u -> w
                                for (var eIdx = 0; eIdx < edges.length; ++eIdx) {
                                    var e = edges[eIdx]
                                    var src = layoutById[e.src_id]
                                    var dst = layoutById[e.dst_id]
                                    if (!src || !dst) continue

                                    var eff = Number(e.causal_effect || 0)
                                    var clears = Boolean(e.clears_control)
                                    var isHoverEdge = (hoverId.length > 0 && e.src_id === hoverId)
                                    var isDimmed = (hoverId.length > 0 && !isHoverEdge)

                                    var baseRgb = eff >= 0
                                                  ? (theme.lightMode ? "180, 83, 9" : "245, 158, 11")
                                                  : (theme.lightMode ? "2, 132, 199" : "56, 189, 248")
                                    var alpha = isDimmed ? 0.14 : (isHoverEdge ? 0.98 : (clears ? 0.88 : 0.52))
                                    var strokeCss = "rgba(" + baseRgb + ", " + alpha + ")"
                                    var lineW = isHoverEdge
                                                ? (clears ? 3.4 : 2.2)
                                                : (clears ? Math.min(3.4, 1.8 + Math.abs(eff) * 2.4) : 1.15)

                                    // Anchor edge endpoints cleanly on card perimeters
                                    var dx = dst.cx - src.cx
                                    var dy = dst.cy - src.cy
                                    var sx = src.cx + (Math.abs(dx) > Math.abs(dy) ? (dx >= 0 ? src.w * 0.5 : -src.w * 0.5) : 0)
                                    var sy = src.cy + (Math.abs(dx) > Math.abs(dy) ? 0 : (dy >= 0 ? src.h * 0.5 : -src.h * 0.5))
                                    var ex = dst.cx + (Math.abs(dx) > Math.abs(dy) ? (dx >= 0 ? -dst.w * 0.5 : dst.w * 0.5) : 0)
                                    var ey = dst.cy + (Math.abs(dx) > Math.abs(dy) ? 0 : (dy >= 0 ? -dst.h * 0.5 : dst.h * 0.5))

                                    // Smooth quadratic Bezier control point offset perpendicular to chord
                                    var mx = (sx + ex) * 0.5
                                    var my = (sy + ey) * 0.5
                                    var chord = Math.max(1.0, Math.hypot(ex - sx, ey - sy))
                                    var bend = Math.min(44, chord * 0.18) * ((eIdx % 2 === 0) ? 1 : -1)
                                    var cpx = mx - ((ey - sy) / chord) * bend
                                    var cpy = my + ((ex - sx) / chord) * bend

                                    ctx.save()
                                    ctx.strokeStyle = strokeCss
                                    ctx.lineWidth = lineW
                                    if (!clears && ctx.setLineDash) ctx.setLineDash([4, 4])
                                    ctx.beginPath()
                                    ctx.moveTo(sx, sy)
                                    ctx.quadraticCurveTo(cpx, cpy, ex, ey)
                                    ctx.stroke()
                                    ctx.restore()

                                    // Arrowhead aligned with Bezier end tangent (ex - cpx, ey - cpy)
                                    var tang = Math.atan2(ey - cpy, ex - cpx)
                                    root.drawArrowHead(ctx, ex, ey, tang, isHoverEdge ? 8.5 : (clears ? 7.2 : 5.5), strokeCss)
                                }

                                // Draw thought cards with embedded mini sparklines (+ hover-to-lesion ghost/solid diff!)
                                for (var k = 0; k < rects.length; ++k) {
                                    var r = rects[k]
                                    var node = r.node
                                    var kind = String(node.kind || "verbal")
                                    var isSel = (node.id === root.selectedChainNodeId)
                                    var isHov = (node.id === hoverId)
                                    var lesEdge = lesionByDst[node.id] || null

                                    var kindCol = (kind === "xi_atom")
                                                  ? String(theme.emerald)
                                                  : (kind === "output" ? String(theme.amber) : (theme.lightMode ? "#7E22CE" : "#C084FC"))
                                    var kindBg = theme.lightMode
                                                 ? (kind === "xi_atom" ? "#E4ECE8" : (kind === "output" ? "#EFEADF" : "#EAE8E3"))
                                                 : (kind === "xi_atom" ? "rgba(14, 34, 28, 0.96)" : (kind === "output" ? "rgba(38, 28, 12, 0.96)" : "rgba(18, 14, 28, 0.96)"))
                                    var badgeTxt = (kind === "xi_atom") ? "ξ" : (kind === "output" ? "OUT" : "V")

                                    // Outer lesion frame when hovered
                                    if (isHov) {
                                        ctx.save()
                                        ctx.strokeStyle = String(theme.crimson)
                                        ctx.lineWidth = 2.0
                                        ctx.strokeRect(r.x - 2, r.y - 2, r.w + 4, r.h + 4)
                                        ctx.restore()
                                    }

                                    ctx.fillStyle = kindBg
                                    ctx.fillRect(r.x, r.y, r.w, r.h)
                                    ctx.strokeStyle = isSel ? String(theme.textPrimary) : (lesEdge ? String(theme.amber) : kindCol)
                                    ctx.lineWidth = isSel ? 2.0 : (lesEdge ? 1.6 : 1.1)
                                    ctx.strokeRect(r.x, r.y, r.w, r.h)

                                    // Card header: kind pill + label + optional lesion delta
                                    ctx.fillStyle = kindCol
                                    ctx.font = "bold 8px monospace"
                                    ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                    ctx.fillText(badgeTxt, r.x + 6, r.y + 10)
                                    var bw = ctx.measureText(badgeTxt).width + 6

                                    var rightTag = ""
                                    var rightCol = String(theme.textMuted)
                                    if (isHov) {
                                        rightTag = "LESION"
                                        rightCol = String(theme.crimson)
                                    } else if (lesEdge) {
                                        var ce = Number(lesEdge.causal_effect || 0)
                                        rightTag = (ce >= 0 ? "−" : "+") + Math.round(Math.abs(ce) * 100) + "%"
                                        rightCol = ce >= 0 ? String(theme.amber) : String(theme.cyan)
                                    } else {
                                        rightTag = "L" + node.peak_layer
                                    }
                                    ctx.fillStyle = rightCol
                                    ctx.font = "bold 8px monospace"
                                    ctx.textAlign = "right"
                                    ctx.fillText(rightTag, r.x + r.w - 5, r.y + 10)
                                    var rwTag = ctx.measureText(rightTag).width + 6

                                    ctx.fillStyle = String(theme.textPrimary)
                                    ctx.font = "bold 9px monospace"
                                    ctx.textAlign = "left"
                                    var availLabelPx = Math.max(20, r.w - 10 - bw - rwTag)
                                    var rawLbl = root.cleanTok(node.label || node.id)
                                    var maxChars = Math.max(3, Math.floor(availLabelPx / 5.6))
                                    var dispLbl = rawLbl.length > maxChars ? rawLbl.slice(0, maxChars - 1) + "…" : rawLbl
                                    ctx.fillText(dispLbl, r.x + 6 + bw, r.y + 10)

                                    // Embedded mini sparkline of layer_curve (bottom half of card)
                                    var baseCurve = node.layer_curve || []
                                    var koCurve = (lesEdge && lesEdge.dst_curve_after_ko && lesEdge.dst_curve_after_ko.length > 0)
                                                  ? lesEdge.dst_curve_after_ko : null
                                    var spX = r.x + 6
                                    var spY = r.y + 19
                                    var spW = r.w - 12
                                    var spH = r.h - 24

                                    ctx.fillStyle = theme.lightMode ? "rgba(20, 20, 22, 0.06)" : "rgba(0, 0, 0, 0.28)"
                                    ctx.fillRect(spX, spY, spW, spH)

                                    if (baseCurve.length > 1) {
                                        var cMax = 1e-4
                                        for (var ci = 0; ci < baseCurve.length; ++ci) {
                                            var bv = Math.max(0, Number(baseCurve[ci] || 0))
                                            if (bv > cMax) cMax = bv
                                        }
                                        if (koCurve) {
                                            for (var ki = 0; ki < koCurve.length; ++ki) {
                                                var kv = Math.max(0, Number(koCurve[ki] || 0))
                                                if (kv > cMax) cMax = kv
                                            }
                                        }

                                        if (koCurve && koCurve.length > 1) {
                                            // Ghost baseline dashed
                                            ctx.save()
                                            ctx.strokeStyle = theme.lightMode ? "rgba(20, 20, 22, 0.45)" : "rgba(255, 255, 255, 0.45)"
                                            ctx.lineWidth = 1.1
                                            if (ctx.setLineDash) ctx.setLineDash([3, 2])
                                            ctx.beginPath()
                                            for (var bi = 0; bi < baseCurve.length; ++bi) {
                                                var bx = spX + (spW * bi / (baseCurve.length - 1))
                                                var by = spY + spH - (Math.max(0, Number(baseCurve[bi] || 0)) / cMax) * (spH - 2) - 1
                                                if (bi === 0) ctx.moveTo(bx, by); else ctx.lineTo(bx, by)
                                            }
                                            ctx.stroke()
                                            ctx.restore()

                                            // Solid post-lesion remaining curve
                                            var postCol = Number(lesEdge.causal_effect || 0) >= 0 ? String(theme.amber) : String(theme.cyan)
                                            ctx.strokeStyle = postCol
                                            ctx.lineWidth = 1.8
                                            ctx.beginPath()
                                            for (var pi = 0; pi < koCurve.length; ++pi) {
                                                var px = spX + (spW * pi / (koCurve.length - 1))
                                                var py = spY + spH - (Math.max(0, Number(koCurve[pi] || 0)) / cMax) * (spH - 2) - 1
                                                if (pi === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py)
                                            }
                                            ctx.stroke()
                                        } else {
                                            // Normal baseline filled sparkline
                                            ctx.beginPath()
                                            ctx.moveTo(spX, spY + spH)
                                            for (var si = 0; si < baseCurve.length; ++si) {
                                                var sxp = spX + (spW * si / (baseCurve.length - 1))
                                                var syp = spY + spH - (Math.max(0, Number(baseCurve[si] || 0)) / cMax) * (spH - 2) - 1
                                                ctx.lineTo(sxp, syp)
                                            }
                                            ctx.lineTo(spX + spW, spY + spH)
                                            ctx.closePath()
                                            ctx.fillStyle = (kind === "xi_atom")
                                                            ? (theme.lightMode ? "rgba(4, 120, 87, 0.16)" : "rgba(52, 211, 153, 0.22)")
                                                            : (kind === "output"
                                                               ? (theme.lightMode ? "rgba(180, 83, 9, 0.16)" : "rgba(251, 191, 36, 0.24)")
                                                               : (theme.lightMode ? "rgba(126, 34, 206, 0.14)" : "rgba(168, 85, 247, 0.24)"))
                                            ctx.fill()

                                            ctx.strokeStyle = kindCol
                                            ctx.lineWidth = 1.5
                                            ctx.beginPath()
                                            for (var li = 0; li < baseCurve.length; ++li) {
                                                var lxp = spX + (spW * li / (baseCurve.length - 1))
                                                var lyp = spY + spH - (Math.max(0, Number(baseCurve[li] || 0)) / cMax) * (spH - 2) - 1
                                                if (li === 0) ctx.moveTo(lxp, lyp); else ctx.lineTo(lxp, lyp)
                                            }
                                            ctx.stroke()
                                        }
                                    }
                                }

                                ctx.restore()
                            }
                        }

                        MouseArea {
                            anchors.fill: chainCanvas
                            hoverEnabled: true
                            cursorShape: root.hoverChainNodeId.length > 0 ? Qt.PointingHandCursor : Qt.ArrowCursor
                            function hitNode(mx, my) {
                                var rects = chainCanvas.nodeRects || []
                                for (var i = rects.length - 1; i >= 0; --i) {
                                    var r = rects[i]
                                    if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h)
                                        return r.id
                                }
                                return ""
                            }
                            onPositionChanged: function(mouse) {
                                var hid = hitNode(mouse.x, mouse.y)
                                if (hid !== root.hoverChainNodeId) {
                                    root.hoverChainNodeId = hid
                                    chainCanvas.requestPaint()
                                }
                            }
                            onExited: {
                                if (root.hoverChainNodeId.length > 0) {
                                    root.hoverChainNodeId = ""
                                    chainCanvas.requestPaint()
                                }
                            }
                            onClicked: function(mouse) {
                                var hid = hitNode(mouse.x, mouse.y)
                                if (hid.length > 0) {
                                    root.selectedChainNodeId = hid
                                    chainCanvas.requestPaint()
                                }
                            }
                        }
                    }
                }

                // Right Thought Chain Inspector Drawer (width: 290)
                Rectangle {
                    Layout.preferredWidth: 290; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        id: chainScroll
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            id: chainInspectorCol
                            width: Math.max(230, chainScroll.availableWidth - 20); x: 10; y: 10; spacing: 8
                            readonly property var nd: root.selectedChainNode

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text {
                                    text: qsTr("Thought inspector")
                                    font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                                    Layout.fillWidth: true
                                }
                                Rectangle {
                                    id: chainKindBadge
                                    visible: chainInspectorCol.nd !== null
                                    readonly property string kd: chainInspectorCol.nd ? String(chainInspectorCol.nd.kind || "verbal") : ""
                                    readonly property color kc: kd === "xi_atom" ? theme.emerald : (kd === "output" ? theme.amber : (theme.lightMode ? "#7E22CE" : "#C084FC"))
                                    height: 20; implicitWidth: kdTxt.implicitWidth + 10; radius: 0
                                    color: Qt.rgba(kc.r, kc.g, kc.b, 0.18); border.width: 1; border.color: kc
                                    Text {
                                        id: kdTxt
                                        anchors.centerIn: parent
                                        text: chainKindBadge.kd === "xi_atom" ? "ξ ATOM" : (chainKindBadge.kd === "output" ? "OUTPUT" : "VERBAL")
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: chainKindBadge.kc
                                    }
                                }
                            }

                            Text {
                                visible: chainInspectorCol.nd === null
                                text: qsTr("Click any thought node in the causal graph to inspect its knockout evidence, Brane alignment, and edges.")
                                font.pixelSize: 11; color: theme.textMuted; wrapMode: Text.WordWrap; Layout.fillWidth: true
                            }

                            // Selected thought header card
                            Rectangle {
                                visible: chainInspectorCol.nd !== null
                                Layout.fillWidth: true; implicitHeight: selNodeCol.implicitHeight + 14; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                ColumnLayout {
                                    id: selNodeCol
                                    anchors.fill: parent; anchors.margins: 7; spacing: 5
                                    Text {
                                        text: root.selectedChainNode ? root.cleanTok(root.selectedChainNode.label) : ""
                                        font.family: "monospace"; font.pixelSize: 13; font.bold: true; color: theme.textPrimary
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                    GridLayout {
                                        Layout.fillWidth: true; columns: 2; columnSpacing: 8; rowSpacing: 3
                                        Text { text: "POS"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: {
                                                var n = root.selectedChainNode
                                                if (!n) return "—"
                                                var toks = (root.chainData && root.chainData.prompt_tokens) ? root.chainData.prompt_tokens : []
                                                var tok = (n.pos >= 0 && n.pos < toks.length) ? (" \"" + root.cleanTok(toks[n.pos]) + "\"") : ""
                                                return "t" + n.pos + tok
                                            }
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text { text: "PEAK LAYER"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: root.selectedChainNode ? ("L" + root.selectedChainNode.peak_layer + "  (score " + Number(root.selectedChainNode.peak_score || 0).toFixed(3) + ")") : "—"
                                            font.family: "monospace"; font.pixelSize: 10; color: root.secondaryCol
                                        }
                                        Text { text: "256D BRANE"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: (root.selectedChainNode && root.selectedChainNode.brane_top_concept) ? root.selectedChainNode.brane_top_concept : "—"
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.cyan
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text { text: "PRE-POS DRIFT"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Text {
                                            text: root.selectedChainNode ? Number(root.selectedChainNode.pre_pos_max_drift || 0).toExponential(1) : "—"
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                        }
                                    }
                                }
                            }

                            // Output knockout vs random control card
                            Rectangle {
                                visible: chainInspectorCol.nd !== null && chainInspectorCol.nd.kind !== "output"
                                Layout.fillWidth: true; implicitHeight: outEffCol.implicitHeight + 12; radius: 0
                                color: root.cellCol; border.width: 1
                                border.color: (chainInspectorCol.nd && chainInspectorCol.nd.clears_output_ctrl) ? theme.emerald : root.borderCol
                                ColumnLayout {
                                    id: outEffCol
                                    anchors.fill: parent; anchors.margins: 6; spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: "OUTPUT KNOCKOUT"; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                        Item { Layout.fillWidth: true }
                                        Rectangle {
                                            id: chainClearsBadge
                                            readonly property bool clears: Boolean(root.selectedChainNode && root.selectedChainNode.clears_output_ctrl)
                                            height: 18; implicitWidth: clrTxt.implicitWidth + 10; radius: 0
                                            color: clears ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.16) : root.panelCol
                                            border.width: 1; border.color: clears ? theme.emerald : root.borderCol
                                            Text {
                                                id: clrTxt
                                                anchors.centerIn: parent
                                                text: chainClearsBadge.clears ? "CLEARS 2× CTRL" : "SUB-CTRL"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: chainClearsBadge.clears
                                                color: chainClearsBadge.clears ? theme.emerald : theme.textMuted
                                            }
                                        }
                                    }
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 10
                                        Text {
                                            text: "ΔlogP " + root.signedFixed(root.selectedChainNode ? root.selectedChainNode.output_delta_logp : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: theme.amber
                                        }
                                        Text {
                                            text: "ctrl " + root.signedFixed(root.selectedChainNode ? root.selectedChainNode.ctrl_delta_logp : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted
                                        }
                                    }
                                }
                            }

                            // Outgoing causal edges
                            Text {
                                visible: chainInspectorCol.nd !== null
                                text: qsTr("OUTGOING CAUSAL EDGES (%1)").arg(root.selectedChainOutgoing.length)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.amber
                            }
                            Repeater {
                                model: root.selectedChainOutgoing
                                delegate: Rectangle {
                                    id: outEdgeCard
                                    required property var modelData
                                    readonly property real eff: Number(modelData.causal_effect || 0)
                                    readonly property bool sup: eff >= 0
                                    Layout.fillWidth: true; implicitHeight: outEdgeCol.implicitHeight + 10; radius: 0
                                    color: root.cellCol; border.width: 1
                                    border.color: modelData.clears_control ? (sup ? theme.amber : theme.cyan) : root.borderCol
                                    ColumnLayout {
                                        id: outEdgeCol
                                        anchors.fill: parent; anchors.margins: 5; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 5
                                            Text {
                                                text: (outEdgeCard.sup ? "+" : "−") + " → " + root.cleanTok(root.chainNodeLabel(outEdgeCard.modelData.dst_id))
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: outEdgeCard.sup ? theme.amber : theme.cyan
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: Boolean(outEdgeCard.modelData.clears_control)
                                                text: "2×"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.emerald
                                            }
                                        }
                                        Text {
                                            text: "eff " + root.signedFixed(outEdgeCard.modelData.causal_effect, 3) +
                                                  " · geo " + root.signedFixed(outEdgeCard.modelData.geometry_drop, 3) +
                                                  " · ctrl " + root.signedFixed(outEdgeCard.modelData.control_effect, 3)
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            Layout.fillWidth: true; elide: Text.ElideRight
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.selectedChainNodeId = String(outEdgeCard.modelData.dst_id || "")
                                            chainCanvas.requestPaint()
                                        }
                                    }
                                }
                            }

                            // Incoming causal edges
                            Text {
                                visible: chainInspectorCol.nd !== null
                                text: qsTr("INCOMING CAUSAL EDGES (%1)").arg(root.selectedChainIncoming.length)
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.cyan
                            }
                            Repeater {
                                model: root.selectedChainIncoming
                                delegate: Rectangle {
                                    id: incEdgeCard
                                    required property var modelData
                                    readonly property real eff: Number(modelData.causal_effect || 0)
                                    readonly property bool sup: eff >= 0
                                    Layout.fillWidth: true; implicitHeight: incEdgeCol.implicitHeight + 10; radius: 0
                                    color: root.cellCol; border.width: 1
                                    border.color: modelData.clears_control ? (sup ? theme.amber : theme.cyan) : root.borderCol
                                    ColumnLayout {
                                        id: incEdgeCol
                                        anchors.fill: parent; anchors.margins: 5; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 5
                                            Text {
                                                text: root.cleanTok(root.chainNodeLabel(incEdgeCard.modelData.src_id)) + " → (" + (incEdgeCard.sup ? "+" : "−") + ")"
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: incEdgeCard.sup ? theme.amber : theme.cyan
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: Boolean(incEdgeCard.modelData.clears_control)
                                                text: "2×"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.emerald
                                            }
                                        }
                                        Text {
                                            text: "eff " + root.signedFixed(incEdgeCard.modelData.causal_effect, 3) +
                                                  " · geo " + root.signedFixed(incEdgeCard.modelData.geometry_drop, 3) +
                                                  " · ctrl " + root.signedFixed(incEdgeCard.modelData.control_effect, 3)
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            Layout.fillWidth: true; elide: Text.ElideRight
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.selectedChainNodeId = String(incEdgeCard.modelData.src_id || "")
                                            chainCanvas.requestPaint()
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            StudioButton {
                                objectName: "overlayChainDrawerBtn"
                                Layout.fillWidth: true
                                text: qsTr("OVERLAY CHAIN ON AUTOBRANE →")
                                primary: root.chainHasBraneNodes
                                compact: true
                                accent: "#FBBF24"
                                enabled: root.chainHasBraneNodes
                                onClicked: root.overlayThoughtChainOnAutobrane(root.chainData)
                            }

                            Item { Layout.preferredHeight: 10 }
                        }
                    }
                }
            }

            // ══════════════════════════════════════════════════════════════════════════════════
            // TOOL 5: MODULAR DRAGGABLE / RESIZABLE LIVE LENS WIDGET CANVAS
            // ══════════════════════════════════════════════════════════════════════════════════
            ColumnLayout {
                spacing: 0

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 38
                    color: root.panelCol
                    Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }
                    RowLayout {
                        anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10; spacing: 6
                        Text { text: qsTr("Add widget"); font.pixelSize: 12; color: theme.textMuted }
                        Repeater {
                            model: [
                                { t: "logit_race", l: "Logit Race" },
                                { t: "word_space", l: "Word Space 3D" },
                                { t: "flow_volume", l: "Flow Volume" },
                                { t: "poincare_disk", l: "Poincaré" },
                                { t: "depth_matrix", l: "Depth Matrix" },
                                { t: "stream_anatomy", l: "Streams" },
                                { t: "dynamic_temp", l: "Dyn Temp" },
                                { t: "rs_compare", l: "R/S Compare" }
                            ]
                            delegate: Rectangle {
                                height: 22; width: awTxt.implicitWidth + 12; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text { id: awTxt; anchors.centerIn: parent; text: "+ " + modelData.l; font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        var px = modHover.hovered ? Math.max(10, modHover.point.position.x - 160) : (24 + modularWidgets.count * 26)
                                        var py = modHover.hovered ? Math.max(10, modHover.point.position.y - 100) : (24 + modularWidgets.count * 22)
                                        modularWidgets.append({ title: modelData.l, wtype: modelData.t, w: 400, h: 250, wx: px, wy: py })
                                    }
                                }
                            }
                        }
                        Item { Layout.fillWidth: true }
                    }
                }

                Item {
                    id: modCanvas
                    Layout.fillWidth: true; Layout.fillHeight: true
                    clip: true
                    HoverHandler { id: modHover }

                    Repeater {
                        model: modularWidgets
                        delegate: Rectangle {
                            id: card
                            x: model.wx; y: model.wy
                            width: model.w; height: model.h
                            radius: 0
                            color: root.panelCol; border.width: 1; border.color: root.borderCol

                            ColumnLayout {
                                anchors.fill: parent; spacing: 0
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 24
                                    color: root.cellCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6
                                        Text { text: model.title; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol; Layout.fillWidth: true }
                                        Text {
                                            text: "×"; font.family: "monospace"; font.pixelSize: 12; color: theme.textMuted
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: modularWidgets.remove(index) }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; anchors.rightMargin: 22
                                        drag.target: card; drag.minimumX: 0; drag.minimumY: 0
                                        cursorShape: Qt.SizeAllCursor
                                    }
                                }
                                LensWidgetItem {
                                    Layout.fillWidth: true; Layout.fillHeight: true
                                    source: root.tapSource
                                    widgetType: model.wtype
                                    accentColor: root.accentCol
                                    bgColor: theme.well
                                }
                            }

                            // Bottom-right resize grip
                            Rectangle {
                                width: 12; height: 12
                                anchors.right: parent.right; anchors.bottom: parent.bottom
                                color: root.accentCol; opacity: 0.45
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.SizeFDiagCursor
                                    property point startPt
                                    property real startW
                                    property real startH
                                    onPressed: function(mouse) { startPt = mapToItem(modCanvas, mouse.x, mouse.y); startW = card.width; startH = card.height }
                                    onPositionChanged: function(mouse) {
                                        var p = mapToItem(modCanvas, mouse.x, mouse.y)
                                        card.width = Math.max(240, startW + (p.x - startPt.x))
                                        card.height = Math.max(160, startH + (p.y - startPt.y))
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

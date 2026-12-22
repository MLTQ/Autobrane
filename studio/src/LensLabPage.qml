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
    property string jacMode: "spectrum"  // "spectrum" | "token_causal" | "rs_lens"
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
            engine.runJacobianLens(root.modelId, p, root.jacMode,
                                   root.srcLayerVal, root.dstLayerVal, -1,
                                   root.jacRankVal, 8, 1e-3, true)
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
        var rr = Math.min(r, w * 0.5, h * 0.5)
        ctx.beginPath()
        ctx.moveTo(x + rr, y)
        ctx.lineTo(x + w - rr, y)
        ctx.quadraticCurveTo(x + w, y, x + w, y + rr)
        ctx.lineTo(x + w, y + h - rr)
        ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h)
        ctx.lineTo(x + rr, y + h)
        ctx.quadraticCurveTo(x, y + h, x, y + h - rr)
        ctx.lineTo(x, y + rr)
        ctx.quadraticCurveTo(x, y, x + rr, y)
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
        if (v < 0) {
            var u = Math.min(1.0, Math.abs(v))
            var r0 = 21, g0 = 14, b0 = 37
            var r1 = 37, g1 = 99, b1 = 235
            var r2 = 56, g2 = 189, b2 = 248
            if (u < 0.55) {
                var f = u / 0.55
                return [Math.round(r0 + (r1 - r0) * f), Math.round(g0 + (g1 - g0) * f), Math.round(b0 + (b1 - b0) * f)]
            }
            var f2 = (u - 0.55) / 0.45
            return [Math.round(r1 + (r2 - r1) * f2), Math.round(g1 + (g2 - g1) * f2), Math.round(b1 + (b2 - b1) * f2)]
        }
        var p = Math.min(1.0, Math.max(0.0, v))
        if (p < 0.20) {
            var a = p / 0.20
            return [Math.round(21 + (78 - 21) * a), Math.round(14 + (38 - 14) * a), Math.round(37 + (120 - 37) * a)]
        }
        if (p < 0.55) {
            var b = (p - 0.20) / 0.35
            var ar = Math.round(root.accentCol.r * 255)
            var ag = Math.round(root.accentCol.g * 255)
            var ab = Math.round(root.accentCol.b * 255)
            return [Math.round(78 + (ar - 78) * b), Math.round(38 + (ag - 38) * b), Math.round(120 + (ab - 120) * b)]
        }
        if (p < 0.85) {
            var c = (p - 0.55) / 0.30
            var br = Math.round(root.accentCol.r * 255)
            var bg = Math.round(root.accentCol.g * 255)
            var bb = Math.round(root.accentCol.b * 255)
            return [Math.round(br + (245 - br) * c), Math.round(bg + (158 - bg) * c), Math.round(bb + (11 - bb) * c)]
        }
        var d = (p - 0.85) / 0.15
        return [Math.round(245 + (254 - 245) * d), Math.round(158 + (240 - 158) * d), Math.round(11 + (138 - 11) * d)]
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
        radius: 3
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
                width: 18; height: 18; radius: 2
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
                width: 18; height: 18; radius: 2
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
        radius: 3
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

        // ── LENS LAB HEADER SWITCHER (6 SUB-TABS) ────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true; Layout.preferredHeight: 40
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent; anchors.leftMargin: 12; anchors.rightMargin: 12; spacing: 8
                Repeater {
                    model: [
                        { label: qsTr("Logit lens"),               obj: "lensTab_logit" },
                        { label: qsTr("Jacobian lens (GPU JVP)"),  obj: "lensTab_jacobian" },
                        { label: qsTr("Swap"),                     obj: "lensTab_swap" },
                        { label: qsTr("Logit race"),               obj: "lensTab_race" },
                        { label: qsTr("Thought chain"),            obj: "lensTab_chain" },
                        { label: qsTr("Live lens canvas"),         obj: "lensTab_live" }
                    ]
                    delegate: StudioButton {
                        required property var modelData
                        required property int index
                        readonly property string lensState: root.lensStatusForTab(index)
                        objectName: modelData.obj
                        text: modelData.label
                        active: root.activeLensTab === index
                        accent: root.accentCol
                        compact: true
                        onClicked: root.activeLensTab = index

                        Rectangle {
                            visible: parent.lensState === "ready" || parent.lensState === "running"
                            width: 6; height: 6; radius: 3
                            anchors.top: parent.top; anchors.right: parent.right
                            anchors.topMargin: 3; anchors.rightMargin: 3
                            color: parent.lensState === "running" ? "#FBBF24" : "#34D399"
                        }
                    }
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: root.displayName
                    font.pixelSize: 12; color: theme.textMuted
                }
            }
        }

        // ── UNIFIED LENS LAB PROMPT BAR (SHARED ACROSS LOGIT, JACOBIAN, RACE & THOUGHT CHAIN) ──
        Rectangle {
            visible: root.isSinglePromptTab
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: root.panelCol
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: root.borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 12
                spacing: 8

                Text {
                    text: qsTr("PROMPT")
                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                    color: root.secondaryCol
                }
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 32; clip: true
                    radius: 4; color: root.cellCol
                    border.width: 1
                    border.color: sharedPromptInput.activeFocus ? root.accentCol : root.borderCol
                    TextInput {
                        id: sharedPromptInput
                        objectName: "sharedLensPrompt"
                        anchors.fill: parent; anchors.margins: 6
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
                    Layout.preferredWidth: 162
                    text: root.sweepRunning
                          ? qsTr("Analyzing (%1/%2)…").arg(Math.min(root.sweepTotal, root.sweepCompleted + 1)).arg(root.sweepTotal)
                          : qsTr("Analyze all lenses")
                    primary: true; compact: true
                    accent: root.accentCol
                    enabled: !root.sweepRunning && !root.anySingleLensBusy && root.sharedPrompt.trim().length > 0
                    tip: qsTr("Run this prompt once across Logit Lens, Logit Race, Jacobian Lens, and Thought Chain")
                    onClicked: root.runAllLenses(sharedPromptInput.text)
                }
                StudioButton {
                    visible: root.sweepRunning
                    compact: true
                    text: qsTr("Stop")
                    accent: "#F59E0B"
                    tip: qsTr("Stop queued lenses after the active pass finishes")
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
                                radius: 3
                                color: Qt.rgba(0.96, 0.62, 0.04, 0.22)
                                border.width: 1; border.color: "#FBBF24"
                                Text {
                                    id: pinChipTxt
                                    anchors.centerIn: parent
                                    text: qsTr("PINNED: \"%1\" ×").arg(root.cleanTok(logitCanvas.pinnedTokenText))
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: "#FDE68A"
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
                        bgColor: root.groundCol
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
                                height: 28; radius: 3
                                color: isPinned ? Qt.rgba(0.06, 0.72, 0.51, 0.18) : root.cellCol
                                border.width: 1
                                border.color: isPinned ? "#FBBF24" : root.borderCol
                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: parent.width * Math.min(1.0, modelData.prob || 0)
                                    color: topKRow.isPinned
                                           ? Qt.rgba(0.98, 0.75, 0.14, 0.30)
                                           : Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.25)
                                    radius: 3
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
                                        color: "#FBBF24"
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
            // TOOL 1: JACOBIAN LENS (GPU JVP Spectrum + Lyapunov + Token Causal + R-S Lens)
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
                            Text { text: qsTr("Mode:"); font.pixelSize: 12; color: theme.textMuted }
                            Repeater {
                                model: [
                                    { id: "spectrum",     label: qsTr("Spectrum") },
                                    { id: "token_causal", label: qsTr("Token causal") },
                                    { id: "rs_lens",      label: qsTr("R-S lens") }
                                ]
                                delegate: Rectangle {
                                    readonly property bool on: root.jacMode === modelData.id
                                    height: 24; width: jmTxt.implicitWidth + 14; radius: 3
                                    color: on ? Qt.rgba(root.secondaryCol.r, root.secondaryCol.g, root.secondaryCol.b, 0.24) : root.cellCol
                                    border.width: 1; border.color: on ? root.secondaryCol : root.borderCol
                                    Text { id: jmTxt; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 11; color: on ? theme.textPrimary : theme.textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: { root.jacMode = modelData.id; jacCanvas.displayMode = modelData.id }
                                    }
                                }
                            }
                            TechStepper {
                                prefix: "SRC L"
                                value: root.srcLayerVal; minVal: 0; maxVal: 63
                                onStepped: function(v) { root.srcLayerVal = v }
                            }
                            TechStepper {
                                prefix: "→ DST L"
                                value: root.dstLayerVal; minVal: -1; maxVal: 63; specialMinText: "END"
                                onStepped: function(v) { root.dstLayerVal = v }
                            }
                            TechStepper {
                                prefix: "RANK"
                                value: root.jacRankVal; minVal: 2; maxVal: 24
                                onStepped: function(v) { root.jacRankVal = v }
                            }
                            Item { Layout.fillWidth: true }
                            StudioButton {
                                objectName: "runJacBtn"
                                compact: true; quiet: true
                                accent: root.accentCol
                                enabled: !engine.jacobianLensBusy && !root.sweepRunning
                                text: engine.jacobianLensBusy ? qsTr("Computing JVP…") : qsTr("Re-run Jacobian")
                                onClicked: root.runSingleLens("jacobian")
                            }
                        }
                    }

                    JacobianLensCanvas {
                        id: jacCanvas
                        Layout.fillWidth: true; Layout.fillHeight: true
                        displayMode: root.jacMode
                        accentColor: root.accentCol
                        secondaryColor: root.secondaryCol
                        bgColor: root.groundCol
                    }
                }

                // Right Jacobian Mode Vocab Chips & RankMe Summary
                Rectangle {
                    Layout.preferredWidth: 280; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: parent.width - 20; x: 10; y: 10; spacing: 10

                            Text { text: qsTr("Jacobian metrics"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }

                            GridLayout {
                                Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 6
                                Repeater {
                                    model: [
                                        { k: "RankMe",   v: jacCanvas.hasData ? jacCanvas.rankMe.toFixed(2) : "—" },
                                        { k: "‖J‖_F",    v: jacCanvas.hasData ? jacCanvas.frobeniusEst.toFixed(2) : "—" },
                                        { k: "Max σ",    v: jacCanvas.hasData ? jacCanvas.maxContraction.toFixed(2) : "—" },
                                        { k: "Span",     v: jacCanvas.hasData ? ("L" + jacCanvas.srcLayer + "→L" + jacCanvas.dstLayer) : "—" }
                                    ]
                                    delegate: Rectangle {
                                        Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 4
                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                        Column {
                                            anchors.centerIn: parent; spacing: 2
                                            Text { text: modelData.k; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; anchors.horizontalCenter: parent.horizontalCenter }
                                            Text { text: modelData.v; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: root.secondaryCol; anchors.horizontalCenter: parent.horizontalCenter }
                                        }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            Text {
                                readonly property var sm: jacCanvas.selectedMode
                                text: jacCanvas.hasData && sm.sigma !== undefined
                                      ? qsTr("MODE σ%1 = %2  (λ=%3)")
                                        .arg((sm.index || 0) + 1)
                                        .arg(Number(sm.sigma).toFixed(3))
                                        .arg(Number(sm.lyapunov || 0).toFixed(4))
                                      : qsTr("SINGULAR MODE VOCAB DECODING")
                                font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary
                            }

                            Text { text: qsTr("Input  ·  Right singular vector vᵢ"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                            Flow {
                                Layout.fillWidth: true; spacing: 4
                                Repeater {
                                    model: jacCanvas.selectedMode.input_vocab || []
                                    delegate: Rectangle {
                                        height: 22; width: ivTxt.implicitWidth + 10; radius: 3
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
                                        height: 22; width: ovTxt.implicitWidth + 10; radius: 3
                                        color: root.cellCol; border.width: 1; border.color: root.secondaryCol
                                        Text { id: ovTxt; anchors.centerIn: parent; text: modelData.text || ""; font.family: "monospace"; font.pixelSize: 11; color: root.secondaryCol }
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
                                Text { text: "A"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#FBBF24" }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; clip: true
                                    radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                                Text { text: "B"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#38BDF8" }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; clip: true
                                    radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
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
                                height: 20; implicitWidth: finRecTxt.implicitWidth + 12; radius: 3
                                color: exactOk ? Qt.rgba(0.20, 0.83, 0.60, 0.16) : Qt.rgba(0.96, 0.62, 0.04, 0.16)
                                border.width: 1; border.color: exactOk ? "#34D399" : "#F59E0B"
                                Text {
                                    id: finRecTxt
                                    anchors.centerIn: parent
                                    text: "FIN REC " + finRecBadge.finRec.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: finRecBadge.exactOk ? "#6EE7B7" : "#FDE68A"
                                }
                            }
                            Rectangle {
                                id: swapBraneBadge
                                visible: root.swapData !== null
                                readonly property bool hasB: Boolean(root.swapData && root.swapData.has_brane)
                                height: 20; implicitWidth: brDimTxt.implicitWidth + 12; radius: 3
                                color: hasB ? Qt.rgba(0.22, 0.74, 0.97, 0.14) : root.panelCol
                                border.width: 1; border.color: hasB ? "#38BDF8" : root.borderCol
                                Text {
                                    id: brDimTxt
                                    anchors.centerIn: parent
                                    text: swapBraneBadge.hasB
                                          ? (Number(root.swapData.brane_k_dim || 256) + "D BRANE")
                                          : "NO BRANE"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: swapBraneBadge.hasB
                                    color: swapBraneBadge.hasB ? "#7DD3FC" : theme.textMuted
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
                                ctx.fillStyle = String(root.groundCol)
                                ctx.fillRect(0, 0, W, H)

                                var data = root.swapData
                                var layers = (data && data.layers) ? data.layers : []
                                var donorToks = (data && data.donor_tokens) ? data.donor_tokens : []
                                var recvToks = (data && data.receiver_tokens) ? data.receiver_tokens : []
                                var nL = layers.length
                                var nP = Math.max(donorToks.length, recvToks.length)

                                if (!data || nL === 0 || nP === 0) {
                                    ctx.fillStyle = "#8E9BB8"
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("SWAP PATCHING · Enter Donor (A) & Receiver (B) prompts and click RUN SWAP", W * 0.5, H * 0.48)
                                    ctx.fillStyle = "#64748B"
                                    ctx.font = "10px monospace"
                                    ctx.fillText("Sweep Full Δh, 256D Brane, or OOB h⊥ subspaces · Click any cell to inspect & arm causal pin", W * 0.5, H * 0.48 + 20)
                                    ctx.restore()
                                    return
                                }

                                var padL = 52
                                var padR = 16
                                var padT = 24
                                var padB = 38
                                var gx = padL
                                var gy = padT
                                var gw = Math.max(40, W - padL - padR)
                                var gh = Math.max(40, H - padT - padB)
                                gridBounds = { x: gx, y: gy, w: gw, h: gh, nL: nL, nP: nP }

                                // Header + scale hint
                                ctx.fillStyle = "#EEF2FF"
                                ctx.font = "bold 10px monospace"
                                ctx.textAlign = "left"
                                ctx.textBaseline = "middle"
                                ctx.fillText("CAUSAL RECOVERY HEATMAP (" + String(data.subspace_mode || "full").toUpperCase() + ") · " + nL + "L × " + nP + " POS", gx, 12)

                                ctx.fillStyle = "#8E9BB8"
                                ctx.font = "9px monospace"
                                ctx.textAlign = "right"
                                ctx.fillText("<0 inhibit (blue) · 0 · +1.0 recover (gold) · hatched = identical", gx + gw, 12)

                                var cellW = gw / nP
                                var cellH = gh / nL
                                var rowStride = Math.max(1, Math.ceil(13 / Math.max(1, cellH)))
                                var firstDiff = data.first_diff_pos !== undefined ? Number(data.first_diff_pos) : 0

                                for (var lIdx = 0; lIdx < nL; ++lIdx) {
                                    var layerNum = Number(layers[lIdx])
                                    var rowFromTop = nL - 1 - lIdx
                                    var cy = gy + rowFromTop * cellH

                                    if (lIdx % rowStride === 0 || lIdx === nL - 1 || layerNum === root.selectedSwapLayer) {
                                        ctx.fillStyle = (layerNum === root.selectedSwapLayer) ? "#FDE68A" : "#8E9BB8"
                                        ctx.font = "9px monospace"
                                        ctx.textAlign = "right"
                                        ctx.textBaseline = "middle"
                                        ctx.fillText("L" + layerNum, gx - 6, cy + cellH * 0.5)
                                    }

                                    for (var pIdx = 0; pIdx < nP; ++pIdx) {
                                        var cx = gx + pIdx * cellW
                                        var rx = cx + 0.5
                                        var ry = cy + 0.5
                                        var rw = Math.max(1, cellW - 1)
                                        var rh = Math.max(1, cellH - 1)
                                        var cell = root.swapCellMap[String(layerNum) + ":" + String(pIdx)] || null

                                        if (!cell || cell.skipped_identical) {
                                            ctx.fillStyle = "#12101D"
                                            ctx.fillRect(rx, ry, rw, rh)
                                            // Diagonal hatch for pre-diff skipped identical cells
                                            ctx.save()
                                            ctx.beginPath()
                                            ctx.rect(rx, ry, rw, rh)
                                            ctx.clip()
                                            ctx.strokeStyle = "rgba(148, 163, 184, 0.16)"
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
                                                ctx.fillStyle = lum > 0.50 ? "#070912" : "#F8FAFC"
                                                ctx.font = (cellH >= 16 ? "9px" : "8px") + " monospace"
                                                ctx.textAlign = "center"
                                                ctx.textBaseline = "middle"
                                                ctx.fillText(Math.round(rec * 100) + "%", rx + rw * 0.5, ry + rh * 0.5)
                                            }
                                        }

                                        if (layerNum === root.selectedSwapLayer && pIdx === root.selectedSwapPos) {
                                            ctx.strokeStyle = "#FFFFFF"
                                            ctx.lineWidth = 2.0
                                            ctx.strokeRect(cx + 1, cy + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2))
                                        } else if (lIdx === root.hoverSwapLayerIdx && pIdx === root.hoverSwapPosIdx) {
                                            ctx.strokeStyle = "rgba(255, 255, 255, 0.72)"
                                            ctx.lineWidth = 1.2
                                            ctx.strokeRect(cx + 0.5, cy + 0.5, Math.max(1, cellW - 1), Math.max(1, cellH - 1))
                                        }
                                    }
                                }

                                // Vertical divider at first_diff_pos
                                if (firstDiff > 0 && firstDiff < nP) {
                                    var dx = gx + firstDiff * cellW
                                    ctx.save()
                                    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)"
                                    ctx.lineWidth = 1.2
                                    if (ctx.setLineDash) ctx.setLineDash([4, 3])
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
                                    ctx.fillStyle = differs ? "#FBBF24" : (p === root.selectedSwapPos ? "#EEF2FF" : "#8E9BB8")
                                    var dShort = dt.length > 8 ? dt.slice(0, 7) + "…" : dt
                                    ctx.fillText(dShort, tx, gy + gh + 4)
                                    if (differs) {
                                        ctx.fillStyle = "#38BDF8"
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
                            radius: 4
                            color: Qt.rgba(0.06, 0.04, 0.11, 0.94)
                            border.width: 1; border.color: root.secondaryCol
                            Text {
                                id: swapTipTxt
                                anchors.centerIn: parent
                                font.family: "monospace"; font.pixelSize: 10; color: "#EEF2FF"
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

                // Right Swap Cell Inspector Drawer (width: 300)
                Rectangle {
                    Layout.preferredWidth: 300; Layout.fillHeight: true
                    color: root.panelCol
                    Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left; width: 1; color: root.borderCol }

                    ScrollView {
                        id: swapScroll
                        anchors.fill: parent; clip: true; contentWidth: availableWidth
                        ColumnLayout {
                            width: Math.max(240, swapScroll.availableWidth - 20); x: 10; y: 10; spacing: 8

                            Text { text: qsTr("Swap cell inspector"); font.pixelSize: 14; font.weight: Font.DemiBold; color: theme.textPrimary }

                            Rectangle {
                                Layout.fillWidth: true; implicitHeight: swapCellMetaCol.implicitHeight + 14
                                radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                ColumnLayout {
                                    id: swapCellMetaCol
                                    anchors.fill: parent; anchors.margins: 7; spacing: 4
                                    Text {
                                        readonly property bool hasSel: root.selectedSwapLayer >= 0 && root.selectedSwapPos >= 0
                                        text: hasSel
                                              ? ("L" + root.selectedSwapLayer + " · pos " + root.selectedSwapPos +
                                                 " · " + String((root.swapInspectData && root.swapInspectData.subspace_mode) || root.swapSubspaceMode).toUpperCase())
                                              : qsTr("Click any cell in the heatmap to inspect")
                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                        color: hasSel ? root.secondaryCol : theme.textMuted
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                    RowLayout {
                                        id: swapMetaVals
                                        Layout.fillWidth: true; spacing: 8
                                        visible: root.selectedSwapCellSummary !== null || root.swapInspectData !== null
                                        readonly property real recVal: root.swapInspectData
                                                                       ? Number(root.swapInspectData.recovery || 0)
                                                                       : (root.selectedSwapCellSummary ? Number(root.selectedSwapCellSummary.recovery || 0) : 0)
                                        readonly property real brFrac: root.swapInspectData
                                                                       ? Number(root.swapInspectData.brane_energy_frac || 0)
                                                                       : (root.selectedSwapCellSummary ? Number(root.selectedSwapCellSummary.brane_energy_frac || 0) : 0)
                                        Text {
                                            text: "REC " + (swapMetaVals.recVal * 100).toFixed(1) + "%"
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                            color: swapMetaVals.recVal >= 0.35 ? "#FDE68A" : (swapMetaVals.recVal < 0 ? "#38BDF8" : theme.textPrimary)
                                        }
                                        Text {
                                            text: "BRANE " + (swapMetaVals.brFrac * 100).toFixed(1) + "%"
                                            font.family: "monospace"; font.pixelSize: 11; color: "#34D399"
                                        }
                                    }
                                    Text {
                                        visible: Boolean(root.swapInspectData && root.swapInspectData.pin_armed)
                                        text: root.swapInspectData ? ("PIN ARMED: " + (root.swapInspectData.pin_label || "")) : ""
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#6EE7B7"
                                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                                    }
                                }
                            }

                            // Action Buttons
                            StudioButton {
                                Layout.fillWidth: true
                                text: qsTr("ARM DIFF AS SCULPT PIN")
                                primary: true; compact: true
                                accent: "#F59E0B"
                                enabled: root.selectedSwapLayer >= 0 && root.selectedSwapPos >= 0
                                onClicked: engine.inspectSwapCell(root.modelId, swapDonorPrompt.text,
                                                                  swapReceiverPrompt.text, root.swapDirection,
                                                                  root.swapSubspaceMode, root.selectedSwapLayer,
                                                                  root.selectedSwapPos, true, 1.0)
                            }
                            StudioButton {
                                Layout.fillWidth: true
                                text: qsTr("INSPECT LAYER ON AUTOBRANE →")
                                active: root.selectedSwapLayer >= 0; compact: true
                                accent: root.accentCol
                                enabled: root.selectedSwapLayer >= 0
                                onClicked: {
                                    root.jumpAutobraneToLayer(root.selectedSwapLayer)
                                    root.openAutobraneTab()
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // Top Patched Tokens
                            Text { text: qsTr("TOP PATCHED TOKENS"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#FDE68A" }
                            Text {
                                visible: !root.swapInspectData || !(root.swapInspectData.top_patched_tokens && root.swapInspectData.top_patched_tokens.length > 0)
                                text: qsTr("Click a cell to run full token & 256D Brane concept inspection.")
                                font.pixelSize: 11; color: theme.textMuted; wrapMode: Text.WordWrap; Layout.fillWidth: true
                            }
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_patched_tokens) ? root.swapInspectData.top_patched_tokens : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 24; radius: 3
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Rectangle {
                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                        width: parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.prob || 0)))
                                        color: Qt.rgba(0.96, 0.62, 0.04, 0.28); radius: 3
                                    }
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                        Text { text: JSON.stringify(modelData.token || ""); font.family: "monospace"; font.pixelSize: 11; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#FDE68A" }
                                    }
                                }
                            }

                            // Top Baseline Tokens
                            Text {
                                visible: Boolean(root.swapInspectData && root.swapInspectData.top_baseline_tokens && root.swapInspectData.top_baseline_tokens.length > 0)
                                text: qsTr("TOP BASELINE TOKENS")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                            }
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_baseline_tokens) ? root.swapInspectData.top_baseline_tokens : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 22; radius: 3
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    Rectangle {
                                        anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                        width: parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.prob || 0)))
                                        color: Qt.rgba(0.58, 0.64, 0.72, 0.24); radius: 3
                                    }
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                        Text { text: JSON.stringify(modelData.token || ""); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: (Number(modelData.prob || 0) * 100).toFixed(1) + "%"; font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                                    }
                                }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                            // Top Risen 256D Brane Concepts
                            Text { text: qsTr("TOP RISEN 256D BRANE CONCEPTS"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#34D399" }
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_risen_concepts) ? root.swapInspectData.top_risen_concepts : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 24; radius: 3
                                    color: Qt.rgba(0.06, 0.72, 0.51, 0.12); border.width: 1; border.color: Qt.rgba(0.20, 0.83, 0.60, 0.40)
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                        Text { text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: root.signedFixed(modelData.delta_cos, 3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#6EE7B7" }
                                    }
                                }
                            }

                            // Top Fallen 256D Brane Concepts
                            Text { text: qsTr("TOP FALLEN 256D BRANE CONCEPTS"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#38BDF8" }
                            Repeater {
                                model: (root.swapInspectData && root.swapInspectData.top_fallen_concepts) ? root.swapInspectData.top_fallen_concepts : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredHeight: 24; radius: 3
                                    color: Qt.rgba(0.22, 0.74, 0.97, 0.11); border.width: 1; border.color: Qt.rgba(0.22, 0.74, 0.97, 0.38)
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 6
                                        Text { text: modelData.name || ""; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; Layout.fillWidth: true; elide: Text.ElideRight }
                                        Text { text: root.signedFixed(modelData.delta_cos, 3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#7DD3FC" }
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
                                height: 24; implicitWidth: exactBadgeTxt.implicitWidth + 14; radius: 3
                                color: exactErr < 0 ? root.cellCol : (errGood ? Qt.rgba(0.20, 0.83, 0.60, 0.16) : Qt.rgba(0.96, 0.62, 0.04, 0.16))
                                border.width: 1; border.color: exactErr < 0 ? root.borderCol : (errGood ? "#34D399" : "#F59E0B")
                                Text {
                                    id: exactBadgeTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: raceExactBadge.exactErr < 0 ? theme.textMuted : (raceExactBadge.errGood ? "#6EE7B7" : "#FDE68A")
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
                                    ctx.fillStyle = "#8E9BB8"
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("LOGIT RACE · Exact linear residual-ledger 2D margin walk", W * 0.5, H * 0.46)
                                    ctx.fillStyle = "#64748B"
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
                                ctx.fillStyle = "rgba(21, 14, 37, 0.55)"
                                ctx.fillRect(padL, padT, pw, ph)
                                ctx.strokeStyle = "rgba(255, 255, 255, 0.12)"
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
                                        ctx.fillStyle = "rgba(52, 211, 153, 0.05)"
                                        ctx.fillRect(qx, qy, qw, qh)
                                        ctx.fillStyle = "rgba(110, 231, 183, 0.55)"
                                        ctx.font = "9px monospace"
                                        ctx.textAlign = "right"
                                        ctx.textBaseline = "top"
                                        ctx.fillText("WINNER LEADS BOTH (+,+)", padL + pw - 8, padT + 6)
                                    }
                                }

                                // Zero crosshairs
                                ctx.save()
                                ctx.strokeStyle = "rgba(255, 255, 255, 0.28)"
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
                                ctx.fillStyle = "#94A3B8"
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
                                ctx.fillStyle = "#FDE68A"
                                var leg = "WINNER \"" + wTxt + "\" (" + (Number(cProbs[0] || 0) * 100).toFixed(1) + "%)"
                                ctx.fillText(leg, padL, 16)
                                var legW = ctx.measureText(leg).width
                                ctx.font = "10px monospace"
                                ctx.fillStyle = "#38BDF8"
                                var leg1 = "   vs R1 \"" + r1Txt + "\" (" + (Number(cProbs[1] || 0) * 100).toFixed(1) + "%)"
                                ctx.fillText(leg1, padL + legW, 16)
                                var leg1W = ctx.measureText(leg1).width
                                ctx.fillStyle = "#E879F9"
                                ctx.fillText("   vs R2 \"" + r2Txt + "\" (" + (Number(cProbs[2] || 0) * 100).toFixed(1) + "%)", padL + legW + leg1W, 16)

                                // Origin marker (0, 0)
                                ctx.fillStyle = "#FFFFFF"
                                ctx.beginPath(); ctx.arc(zx, zy, 3.2, 0, Math.PI * 2); ctx.fill()
                                ctx.fillStyle = "#94A3B8"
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
                                        ctx.strokeStyle = "#38BDF8"
                                        ctx.lineWidth = 2.0
                                        if (ctx.setLineDash) ctx.setLineDash([5, 3])
                                        ctx.beginPath(); ctx.moveTo(sx0, sy0); ctx.lineTo(sxM, syM); ctx.stroke()
                                        ctx.restore()
                                        root.drawArrowHead(ctx, sxM, syM, Math.atan2(syM - sy0, sxM - sx0), 7, "#38BDF8")
                                        ctx.fillStyle = "#7DD3FC"
                                        ctx.font = "bold 9px monospace"
                                        ctx.textAlign = "left"
                                        ctx.fillText("256D BRANE", (sx0 + sxM) * 0.5 + 5, (sy0 + syM) * 0.5 - 5)
                                    }

                                    // Amber OOB h⊥ sub-vector
                                    if (Math.hypot(sx1 - sxM, sy1 - syM) > 1.5) {
                                        ctx.save()
                                        ctx.strokeStyle = "#F59E0B"
                                        ctx.lineWidth = 2.0
                                        ctx.beginPath(); ctx.moveTo(sxM, syM); ctx.lineTo(sx1, sy1); ctx.stroke()
                                        ctx.restore()
                                        root.drawArrowHead(ctx, sx1, sy1, Math.atan2(sy1 - syM, sx1 - sxM), 7, "#F59E0B")
                                        ctx.fillStyle = "#FDE68A"
                                        ctx.font = "bold 9px monospace"
                                        ctx.textAlign = "left"
                                        ctx.fillText("OOB h⊥", (sxM + sx1) * 0.5 + 5, (syM + sy1) * 0.5 + 9)
                                    }
                                }

                                // Highlight active step halo & label
                                var ap = pts[activeIdx]
                                if (ap) {
                                    ctx.strokeStyle = "#FFFFFF"
                                    ctx.lineWidth = 1.8
                                    ctx.beginPath(); ctx.arc(ap.x, ap.y, 7.5, 0, Math.PI * 2); ctx.stroke()
                                    ctx.fillStyle = "#FFFFFF"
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
                                    ctx.fillStyle = "#64748B"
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
                                ctx.strokeStyle = "rgba(255, 255, 255, 0.24)"
                                ctx.lineWidth = 1
                                if (ctx.setLineDash) ctx.setLineDash([4, 3])
                                ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(padL + pw, zy); ctx.stroke()
                                ctx.restore()

                                // cum_margin_r1 (cyan)
                                ctx.strokeStyle = "#38BDF8"
                                ctx.lineWidth = 2.0
                                ctx.beginPath()
                                for (var a = 0; a < steps.length; ++a) {
                                    var ax = sx(a), ay = sy(Number(steps[a].cum_margin_r1 || 0))
                                    if (a === 0) ctx.moveTo(ax, ay); else ctx.lineTo(ax, ay)
                                }
                                ctx.stroke()

                                // cum_margin_r2 (magenta)
                                ctx.strokeStyle = "#E879F9"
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
                                ctx.strokeStyle = "rgba(255, 255, 255, 0.78)"
                                ctx.lineWidth = 1.4
                                ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, padT + ph); ctx.stroke()

                                var c1y = sy(Number(steps[curIdx].cum_margin_r1 || 0))
                                var c2y = sy(Number(steps[curIdx].cum_margin_r2 || 0))
                                ctx.fillStyle = "#38BDF8"; ctx.beginPath(); ctx.arc(curX, c1y, 3.6, 0, Math.PI * 2); ctx.fill()
                                ctx.fillStyle = "#E879F9"; ctx.beginPath(); ctx.arc(curX, c2y, 3.6, 0, Math.PI * 2); ctx.fill()

                                // Header + legend
                                ctx.font = "bold 9px monospace"
                                ctx.fillStyle = "#EEF2FF"
                                ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                ctx.fillText("MARGIN OVER DEPTH · " + String(steps[curIdx].label || ("L" + curIdx)), 8, 10)

                                ctx.font = "9px monospace"
                                ctx.textAlign = "right"
                                ctx.fillStyle = "#E879F9"
                                var r2Str = "● vs R2=" + root.signedFixed(steps[curIdx].cum_margin_r2, 2)
                                ctx.fillText(r2Str, W - 8, 10)
                                var r2W = ctx.measureText(r2Str).width
                                ctx.fillStyle = "#38BDF8"
                                ctx.fillText("● vs R1=" + root.signedFixed(steps[curIdx].cum_margin_r1, 2) + "   ", W - 8 - r2W, 10)

                                // Y bounds & X ticks
                                ctx.fillStyle = "#8E9BB8"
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
                                    readonly property color roleCol: modelData === 0 ? "#FBBF24" : (modelData === 1 ? "#38BDF8" : "#E879F9")
                                    Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 3
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7; spacing: 6
                                        Text {
                                            text: (raceLogitCard.modelData === 0 ? "W" : ("R" + raceLogitCard.modelData)) + " \"" + root.cleanTok(raceLogitCard.cTexts[raceLogitCard.modelData]) + "\""
                                            font.family: "monospace"; font.pixelSize: 11; color: raceLogitCard.roleCol
                                            Layout.fillWidth: true; elide: Text.ElideRight
                                        }
                                        Text {
                                            text: root.signedFixed(raceLogitCard.dVal, 3)
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                            color: raceLogitCard.dVal >= 0 ? "#6EE7B7" : "#F87171"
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
                                Layout.fillWidth: true; implicitHeight: 46; radius: 4
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                RowLayout {
                                    anchors.fill: parent; anchors.margins: 6; spacing: 8
                                    Column {
                                        Layout.fillWidth: true; spacing: 2
                                        Text { text: "ΔMARGIN vs R1"; font.family: "monospace"; font.pixelSize: 9; color: "#38BDF8" }
                                        Text {
                                            text: root.activeRaceStepObj ? root.signedFixed(root.activeRaceStepObj.delta_margin_r1, 3) : "—"
                                            font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.textPrimary
                                        }
                                    }
                                    Rectangle { width: 1; Layout.fillHeight: true; color: root.borderCol }
                                    Column {
                                        Layout.fillWidth: true; spacing: 2
                                        Text { text: "ΔMARGIN vs R2"; font.family: "monospace"; font.pixelSize: 9; color: "#E879F9" }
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
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#7DD3FC"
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
                                    Layout.fillWidth: true; Layout.preferredHeight: 42; radius: 4
                                    color: root.cellCol; border.width: 1; border.color: root.borderCol
                                    ColumnLayout {
                                        anchors.fill: parent; anchors.margins: 6; spacing: 4
                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text { text: raceSplitCard.modelData.title; font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                                            Item { Layout.fillWidth: true }
                                            Text { text: "B:" + root.signedFixed(raceSplitCard.modelData.brane, 2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#38BDF8" }
                                            Text { text: "OOB:" + root.signedFixed(raceSplitCard.modelData.oob, 2); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#F59E0B" }
                                        }
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 3; color: "#1E293B"; clip: true
                                            Rectangle {
                                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: parent.width * raceSplitCard.brShare; color: "#38BDF8"
                                            }
                                            Rectangle {
                                                anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom
                                                width: parent.width * (1.0 - raceSplitCard.brShare); color: "#F59E0B"
                                            }
                                        }
                                    }
                                }
                            }

                            // Top Aligned 256D Brane Concept
                            Rectangle {
                                visible: raceInspectorCol.st !== null
                                Layout.fillWidth: true; implicitHeight: braneInfoCol.implicitHeight + 12; radius: 4
                                color: Qt.rgba(0.22, 0.74, 0.97, 0.10); border.width: 1; border.color: Qt.rgba(0.22, 0.74, 0.97, 0.35)
                                ColumnLayout {
                                    id: braneInfoCol
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: "TOP 256D BRANE CONCEPT"; font.family: "monospace"; font.pixelSize: 9; color: "#7DD3FC" }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: root.activeRaceStepObj ? ("E=" + (Number(root.activeRaceStepObj.brane_energy_frac || 0) * 100).toFixed(0) + "%") : ""
                                            font.family: "monospace"; font.pixelSize: 9; color: "#38BDF8"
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
                                Layout.fillWidth: true; implicitHeight: xiInfoCol.implicitHeight + 12; radius: 4
                                color: Qt.rgba(0.06, 0.72, 0.51, 0.10); border.width: 1; border.color: Qt.rgba(0.20, 0.83, 0.60, 0.38)
                                ColumnLayout {
                                    id: xiInfoCol
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    Text { text: "TOP ξ ATOM MARGIN CONTRIBUTION"; font.family: "monospace"; font.pixelSize: 9; color: "#6EE7B7" }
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
                                            font.family: "monospace"; font.pixelSize: 10; color: "#34D399"
                                        }
                                        Text {
                                            text: "ξ→R2 " + root.signedFixed(root.activeRaceStepObj ? root.activeRaceStepObj.xi_margin_r2 : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 10; color: "#34D399"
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
                                height: 22; implicitWidth: kmTxt.implicitWidth + 12; radius: 3
                                color: km.length === 0 ? root.cellCol : (multi ? Qt.rgba(0.20, 0.83, 0.60, 0.15) : Qt.rgba(0.96, 0.62, 0.04, 0.15))
                                border.width: 1; border.color: km.length === 0 ? root.borderCol : (multi ? "#34D399" : "#F59E0B")
                                Text {
                                    id: kmTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: chainKmBadge.km.length === 0 ? theme.textMuted : (chainKmBadge.multi ? "#6EE7B7" : "#FDE68A")
                                    text: chainKmBadge.km.length === 0
                                          ? "KNOCKOUT MODE: —"
                                          : (chainKmBadge.multi ? "STREAM MULTI-LAYER" : "PEAK LAYER")
                                }
                            }
                            // Brane dim badge
                            Rectangle {
                                id: chainBraneBadge
                                readonly property bool hasB: Boolean(root.chainData && root.chainData.has_brane)
                                height: 22; implicitWidth: cBrTxt.implicitWidth + 12; radius: 3
                                color: hasB ? Qt.rgba(0.22, 0.74, 0.97, 0.14) : root.cellCol
                                border.width: 1; border.color: hasB ? "#38BDF8" : root.borderCol
                                Text {
                                    id: cBrTxt
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: chainBraneBadge.hasB
                                    color: chainBraneBadge.hasB ? "#7DD3FC" : theme.textMuted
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
                                    ctx.fillStyle = "#8E9BB8"
                                    ctx.font = "11px monospace"
                                    ctx.textAlign = "center"
                                    ctx.textBaseline = "middle"
                                    ctx.fillText("THOUGHT CHAIN · Causal concept-to-concept graph (Verbal + ξ Atoms + Output)", W * 0.5, H * 0.46)
                                    ctx.fillStyle = "#64748B"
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
                                ctx.fillStyle = "#EEF2FF"
                                ctx.font = "bold 10px monospace"
                                ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                ctx.fillText(root.hoverChainNodeId
                                             ? ("LIVE LESION PREVIEW · knocking out \"" + root.chainNodeLabel(root.hoverChainNodeId) + "\"")
                                             : ("CAUSAL THOUGHT GRAPH · hover any node to lesion downstream sparklines"),
                                             padL, 14)

                                ctx.font = "9px monospace"; ctx.textAlign = "right"
                                ctx.fillStyle = "#94A3B8"
                                ctx.fillText("orange +support · blue −inhibit · dashed sub-ctrl", padL + pw, 14)

                                // Background grid: vertical token columns & horizontal capture layers
                                ctx.strokeStyle = "rgba(255, 255, 255, 0.06)"
                                ctx.lineWidth = 1
                                var colStride = Math.max(1, Math.ceil(42 / Math.max(1, pw / nP)))
                                for (var p = 0; p < nP; ++p) {
                                    var cx = xForPos(p)
                                    ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke()
                                    if (p % colStride === 0 || p === nP - 1) {
                                        ctx.fillStyle = "#8E9BB8"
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
                                    ctx.strokeStyle = "rgba(255, 255, 255, 0.07)"
                                    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke()
                                    ctx.fillStyle = "#8E9BB8"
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

                                    var baseRgb = eff >= 0 ? "245, 158, 11" : "56, 189, 248"
                                    var alpha = isDimmed ? 0.14 : (isHoverEdge ? 0.98 : (clears ? 0.85 : 0.48))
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

                                    var kindCol = (kind === "xi_atom") ? "#34D399" : (kind === "output" ? "#FBBF24" : "#A855F7")
                                    var kindBg = (kind === "xi_atom")
                                                 ? "rgba(16, 48, 38, 0.92)"
                                                 : (kind === "output" ? "rgba(48, 34, 12, 0.94)" : "rgba(25, 16, 46, 0.93)")
                                    var badgeTxt = (kind === "xi_atom") ? "ξ" : (kind === "output" ? "OUT" : "V")

                                    // Outer lesion glow when hovered
                                    if (isHov) {
                                        ctx.save()
                                        ctx.strokeStyle = "rgba(248, 113, 113, 0.85)"
                                        ctx.lineWidth = 3.0
                                        root.roundedRectPath(ctx, r.x - 2, r.y - 2, r.w + 4, r.h + 4, 7)
                                        ctx.stroke()
                                        ctx.restore()
                                    }

                                    ctx.fillStyle = kindBg
                                    root.roundedRectPath(ctx, r.x, r.y, r.w, r.h, 5)
                                    ctx.fill()
                                    ctx.strokeStyle = isSel ? "#FFFFFF" : (lesEdge ? "#F59E0B" : kindCol)
                                    ctx.lineWidth = isSel ? 2.0 : (lesEdge ? 1.7 : 1.1)
                                    ctx.stroke()

                                    // Card header: kind pill + label + optional lesion delta
                                    ctx.fillStyle = kindCol
                                    ctx.font = "bold 8px monospace"
                                    ctx.textAlign = "left"; ctx.textBaseline = "middle"
                                    ctx.fillText(badgeTxt, r.x + 6, r.y + 10)
                                    var bw = ctx.measureText(badgeTxt).width + 6

                                    var rightTag = ""
                                    var rightCol = "#94A3B8"
                                    if (isHov) {
                                        rightTag = "LESION"
                                        rightCol = "#FCA5A5"
                                    } else if (lesEdge) {
                                        var ce = Number(lesEdge.causal_effect || 0)
                                        rightTag = (ce >= 0 ? "−" : "+") + Math.round(Math.abs(ce) * 100) + "%"
                                        rightCol = ce >= 0 ? "#FDE68A" : "#7DD3FC"
                                    } else {
                                        rightTag = "L" + node.peak_layer
                                    }
                                    ctx.fillStyle = rightCol
                                    ctx.font = "bold 8px monospace"
                                    ctx.textAlign = "right"
                                    ctx.fillText(rightTag, r.x + r.w - 5, r.y + 10)
                                    var rwTag = ctx.measureText(rightTag).width + 6

                                    ctx.fillStyle = "#F8FAFC"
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

                                    ctx.fillStyle = "rgba(0, 0, 0, 0.25)"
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
                                            ctx.strokeStyle = "rgba(255, 255, 255, 0.45)"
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
                                            var postCol = Number(lesEdge.causal_effect || 0) >= 0 ? "#F59E0B" : "#38BDF8"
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
                                                            ? "rgba(52, 211, 153, 0.22)"
                                                            : (kind === "output" ? "rgba(251, 191, 36, 0.24)" : "rgba(168, 85, 247, 0.24)")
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
                                    readonly property color kc: kd === "xi_atom" ? "#34D399" : (kd === "output" ? "#FBBF24" : "#C084FC")
                                    height: 20; implicitWidth: kdTxt.implicitWidth + 10; radius: 3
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
                                Layout.fillWidth: true; implicitHeight: selNodeCol.implicitHeight + 14; radius: 4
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
                                            font.family: "monospace"; font.pixelSize: 10; color: "#7DD3FC"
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
                                Layout.fillWidth: true; implicitHeight: outEffCol.implicitHeight + 12; radius: 4
                                color: root.cellCol; border.width: 1
                                border.color: (chainInspectorCol.nd && chainInspectorCol.nd.clears_output_ctrl) ? "#34D399" : root.borderCol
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
                                            height: 18; implicitWidth: clrTxt.implicitWidth + 10; radius: 3
                                            color: clears ? Qt.rgba(0.20, 0.83, 0.60, 0.20) : root.panelCol
                                            border.width: 1; border.color: clears ? "#34D399" : root.borderCol
                                            Text {
                                                id: clrTxt
                                                anchors.centerIn: parent
                                                text: chainClearsBadge.clears ? "CLEARS 2× CTRL" : "SUB-CTRL"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: chainClearsBadge.clears
                                                color: chainClearsBadge.clears ? "#6EE7B7" : theme.textMuted
                                            }
                                        }
                                    }
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 10
                                        Text {
                                            text: "ΔlogP " + root.signedFixed(root.selectedChainNode ? root.selectedChainNode.output_delta_logp : 0, 3)
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: "#FDE68A"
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
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#F59E0B"
                            }
                            Repeater {
                                model: root.selectedChainOutgoing
                                delegate: Rectangle {
                                    id: outEdgeCard
                                    required property var modelData
                                    readonly property real eff: Number(modelData.causal_effect || 0)
                                    readonly property bool sup: eff >= 0
                                    Layout.fillWidth: true; implicitHeight: outEdgeCol.implicitHeight + 10; radius: 3
                                    color: root.cellCol; border.width: 1
                                    border.color: modelData.clears_control ? (sup ? "#F59E0B" : "#38BDF8") : root.borderCol
                                    ColumnLayout {
                                        id: outEdgeCol
                                        anchors.fill: parent; anchors.margins: 5; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 5
                                            Text {
                                                text: (outEdgeCard.sup ? "+" : "−") + " → " + root.cleanTok(root.chainNodeLabel(outEdgeCard.modelData.dst_id))
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: outEdgeCard.sup ? "#FDE68A" : "#7DD3FC"
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: Boolean(outEdgeCard.modelData.clears_control)
                                                text: "2×"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#34D399"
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
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#38BDF8"
                            }
                            Repeater {
                                model: root.selectedChainIncoming
                                delegate: Rectangle {
                                    id: incEdgeCard
                                    required property var modelData
                                    readonly property real eff: Number(modelData.causal_effect || 0)
                                    readonly property bool sup: eff >= 0
                                    Layout.fillWidth: true; implicitHeight: incEdgeCol.implicitHeight + 10; radius: 3
                                    color: root.cellCol; border.width: 1
                                    border.color: modelData.clears_control ? (sup ? "#F59E0B" : "#38BDF8") : root.borderCol
                                    ColumnLayout {
                                        id: incEdgeCol
                                        anchors.fill: parent; anchors.margins: 5; spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true; spacing: 5
                                            Text {
                                                text: root.cleanTok(root.chainNodeLabel(incEdgeCard.modelData.src_id)) + " → (" + (incEdgeCard.sup ? "+" : "−") + ")"
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                color: incEdgeCard.sup ? "#FDE68A" : "#7DD3FC"
                                                Layout.fillWidth: true; elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: Boolean(incEdgeCard.modelData.clears_control)
                                                text: "2×"
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#34D399"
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
                                height: 22; width: awTxt.implicitWidth + 12; radius: 3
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
                            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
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
                                    bgColor: root.groundCol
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

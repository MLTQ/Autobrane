import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

// Interactive Activation-Guided Loom + Clickable Output Transcript + Sparse Stratified Activation Ribbon (Lanes 0-4)
// Supports multi-turn follow-up branching, multi-sample temperature rollouts, text injection & non-destructive rewrites,
// branch bookmarking, DAG zoom, keyboard navigation, and controlled counterfactual mechanistic operators.
Item {
    id: root
    Material.theme: theme.lightMode ? Material.Light : Material.Dark
    Material.accent: root.accentCol
    Material.roundedScale: Material.NotRounded

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    signal launchThoughtChainRequested(string promptText)
    signal launchLogitRaceRequested(string promptText, int tokenPos, var candidateIds)

    readonly property int cornerRadius: 0

    // Session & selection state
    property var sessionsList: []
    property var sessionData: ({})
    property string selectedNodeId: ""
    property int selectedTokenPos: -1
    property var selectedChip: null      // { lane: 1|2|3, pos: int, item: {...} }

    // Top toolbar controls
    property string promptMode: "chat"    // "chat" (instruct template) | "raw" (base completion)
    property int genTokens: 0             // 0 = unlimited (until EOS, cap 2048)
    property real seedTemperature: 0.0
    property bool includeRandomControl: true

    // DAG viewport controls
    property real dagZoom: 1.0
    property bool bookmarksOnly: false

    // Output Transcript Box controls
    property bool fullLineageView: false
    property bool showSpecialTokens: false
    property bool reasoningExpanded: false

    // Right sidebar mode: 0 = LOOM BRANCH, 1 = CAUSAL & TELEMETRY
    property int sidebarTab: 0
    property bool sliceAtSelectedToken: false

    // Real Loom Branch Composer controls
    property real branchTemperature: 0.7
    property int branchMaxTokens: 0       // 0 = unlimited (until EOS, cap 2048)
    property int rolloutCount: 3
    property real rolloutTemperature: 0.9
    property int rolloutMaxTokens: 0      // 0 = unlimited (until EOS, cap 2048)

    // Counterfactual Mechanistic Fork Launcher controls
    property real forkStrength: 1.0
    property int forkMaxTokens: 128       // 0 = unlimited (until EOS, cap 2048)

    // Keyboard shortcut guard
    readonly property bool inputHasFocus: promptField.activeFocus || followUpField.activeFocus ||
                                          injectField.activeFocus || customTargetField.activeFocus ||
                                          seedTempBox.editing || branchTempBox.editing || rolloutTempBox.editing ||
                                          seedGenBox.editing || branchTokBox.editing || rolloutTokBox.editing ||
                                          forkTokBox.editing

    // Exposed for ModelWorkspace sub-tab badge
    readonly property string sessionId: String((sessionData && sessionData.session_id) || "")
    readonly property var nodesList: (sessionData && sessionData.nodes) ? sessionData.nodes : []
    readonly property int nodeCount: nodesList.length

    readonly property int bookmarkedCount: {
        var list = root.nodesList
        var n = 0
        for (var i = 0; i < list.length; ++i) {
            if (Boolean(list[i].bookmarked)) n += 1
        }
        return n
    }

    readonly property var selectedNode: {
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].node_id || "") === root.selectedNodeId)
                return list[i]
        }
        return list.length > 0 ? list[0] : ({})
    }

    readonly property var activeRibbon: (selectedNode && selectedNode.ribbon) ? selectedNode.ribbon : []

    readonly property int effectiveForkPos: (root.sliceAtSelectedToken && root.selectedTokenPos >= 0)
                                            ? root.selectedTokenPos
                                            : -1

    readonly property int bifurcationCount: {
        var r = root.activeRibbon
        var n = 0
        for (var i = 0; i < r.length; ++i) {
            if (Boolean(r[i].is_bifurcation)) n += 1
        }
        return n
    }

    readonly property var selectedTokenData: {
        var r = root.activeRibbon
        for (var i = 0; i < r.length; ++i) {
            if (Number(r[i].pos) === root.selectedTokenPos)
                return r[i]
        }
        return r.length > 0 ? r[0] : ({})
    }

    readonly property string selectedNodeReasoning: String((selectedNode && selectedNode.reasoning) || "").trim()
    readonly property string selectedNodeUserTurn: String((selectedNode && selectedNode.user_turn) || "").trim()
    readonly property string selectedNodeInjectedText: String((selectedNode && selectedNode.injected_text) || "").trim()

    // Full lineage chain from root -> selectedNode (inclusive)
    readonly property var lineageChain: {
        var cur = root.selectedNode
        if (!cur || !cur.node_id) return []
        var byId = {}
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i)
            byId[String(list[i].node_id || "")] = list[i]
        var chain = []
        var guard = {}
        var walker = cur
        while (walker && walker.node_id) {
            var id = String(walker.node_id)
            if (guard[id]) break
            guard[id] = true
            chain.push(walker)
            var pid = String(walker.parent_id || "")
            if (pid.length === 0 || !byId[pid]) break
            walker = byId[pid]
        }
        chain.reverse()
        return chain
    }

    readonly property var lineageAncestors: {
        var c = root.lineageChain
        if (c.length <= 1) return []
        return c.slice(0, c.length - 1)
    }

    readonly property string lineageSummaryText: {
        var c = root.lineageChain
        if (c.length === 0) return ""
        var parts = []
        for (var i = 0; i < c.length; ++i)
            parts.push(String(c[i].node_id || ""))
        return parts.join(" → ")
    }

    // Filtered clickable tokens for the Output Transcript Box
    readonly property var visibleTranscriptTokens: {
        var r = root.activeRibbon
        if (!r || r.length === 0) return []
        var hasGenStart = (selectedNode && selectedNode.generated_start_pos !== undefined &&
                           Number(selectedNode.generated_start_pos) >= 0)
        var genStart = hasGenStart ? Number(selectedNode.generated_start_pos) : 0
        var out = []
        var prevWasImStart = false
        var prevWasHidden = false

        for (var i = 0; i < r.length; ++i) {
            var tok = r[i]
            var raw = String(tok.token_text || "")
            var trimmed = raw.trim()
            var isSpec = root.isSpecialTokenText(raw)
            var hide = false

            if (!root.showSpecialTokens) {
                if (isSpec) {
                    hide = true
                } else if (prevWasImStart && (trimmed === "user" || trimmed === "assistant" || trimmed === "system")) {
                    hide = true
                } else if (prevWasHidden && raw.replace(/\r/g, "") === "\n") {
                    hide = true
                }
            }

            prevWasImStart = (trimmed === "<|im_start|>")
            prevWasHidden = hide
            if (hide) continue

            var posVal = Number(tok.pos !== undefined ? tok.pos : i)
            out.push({
                pos: posVal,
                colIdx: i,
                raw: raw,
                display: root.formatTranscriptToken(raw),
                isEmitted: hasGenStart ? (posVal >= genStart) : true,
                isBif: Boolean(tok.is_bifurcation),
                isSpecial: isSpec,
                prob: Number(tok.prob || 0),
                entropy: Number(tok.entropy || 0)
            })
        }
        return out
    }

    // Check if selectedNode.text has emitted content beyond the analyzed ribbon tokens
    readonly property string unribbonedEmittedTail: {
        var txt = String((selectedNode && selectedNode.text) || "").trim()
        if (txt.length === 0) return ""
        var toks = root.visibleTranscriptTokens
        if (toks.length === 0) return ""
        var joined = ""
        for (var i = 0; i < toks.length; ++i) joined += toks[i].raw
        var normJoined = joined.replace(/\s+/g, " ").trim().toLowerCase()
        var normTxt = txt.replace(/\s+/g, " ").trim().toLowerCase()
        if (normTxt.length === 0) return ""
        var probe = normTxt.slice(Math.max(0, normTxt.length - 18))
        if (normJoined.indexOf(probe) >= 0) return ""
        return txt
    }

    // Calibration honesty derived from active node
    readonly property bool hasActiveSession: root.nodeCount > 0
    readonly property bool hasRsLens: Boolean(selectedNode && selectedNode.has_rs_lens)
    readonly property int braneKDim: Number((selectedNode && selectedNode.brane_k_dim) || 0)
    readonly property string lane2Calibration: String((selectedNode && selectedNode.lane2_calibration) || "")
    readonly property string calibrationBadgeText: {
        if (!root.hasActiveSession) return qsTr("NO SESSION · IDLE")
        if (root.hasRsLens) return qsTr("R/S-LENS CALIBRATED")
        var cal = root.lane2Calibration.trim()
        var kPrefix = root.braneKDim > 0 ? (root.braneKDim + "D ") : ""
        if (cal.length === 0 || cal === "autobrane_delta" || cal === "autobrane_only")
            return kPrefix + qsTr("AUTOBRANE DELTA · NO R/S PACK")
        return kPrefix + cal.replace(/_/g, " ").toUpperCase() + qsTr(" · NO R/S PACK")
    }

    // Causal vs. Matched-Norm Null Control twin resolution
    readonly property var controlDiffPair: {
        var cur = root.selectedNode
        if (!cur || !cur.node_id) return null
        var cid = String(cur.node_id || "")
        var ctrlId = String(cur.control_sibling_id || "")
        if (ctrlId.length > 0) {
            var sib = root.findNodeById(ctrlId)
            if (sib) return { causal: cur, control: sib, selectedIsControl: false }
        }
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].control_sibling_id || "") === cid) {
                return { causal: list[i], control: cur, selectedIsControl: true }
            }
        }
        return null
    }

    readonly property string firstCausalPairNodeId: {
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].control_sibling_id || "").length > 0)
                return String(list[i].node_id || "")
        }
        return ""
    }

    // Target resolution for counterfactual fork launcher
    readonly property string resolvedTargetLabel: {
        var typed = customTargetField.text.trim()
        if (typed.length > 0) return typed
        if (root.selectedChip && root.selectedChip.item)
            return String(root.selectedChip.item.label || "")
        if (root.selectedTokenData && root.selectedTokenData.token_text !== undefined)
            return String(root.selectedTokenData.token_text || "")
        return ""
    }
    readonly property string resolvedTargetAtomId: {
        if (customTargetField.text.trim().length > 0) return ""
        if (root.selectedChip && root.selectedChip.item)
            return String(root.selectedChip.item.atom_id || "")
        return ""
    }
    readonly property int resolvedTargetTokenId: {
        if (customTargetField.text.trim().length > 0) return -1
        if (root.selectedChip && root.selectedChip.item && root.selectedChip.item.token_id !== undefined)
            return Number(root.selectedChip.item.token_id)
        if (root.selectedTokenData && root.selectedTokenData.token_id !== undefined)
            return Number(root.selectedTokenData.token_id)
        return -1
    }

    // Nodes visible in DAG (respecting BOOKMARKS filter while preserving connected ancestor paths)
    readonly property var dagVisibleNodes: {
        var list = root.nodesList
        if (!root.bookmarksOnly) return list
        var byId = {}
        var i
        for (i = 0; i < list.length; ++i)
            byId[String(list[i].node_id || "")] = list[i]
        var keep = {}
        for (i = 0; i < list.length; ++i) {
            if (Boolean(list[i].bookmarked)) {
                var w = list[i]
                var guard = {}
                while (w && w.node_id) {
                    var wid = String(w.node_id)
                    if (guard[wid]) break
                    guard[wid] = true
                    keep[wid] = true
                    var pid = String(w.parent_id || "")
                    w = (pid.length > 0 && byId[pid]) ? byId[pid] : null
                }
            }
        }
        var out = []
        for (i = 0; i < list.length; ++i) {
            if (keep[String(list[i].node_id || "")]) out.push(list[i])
        }
        return out
    }

    // DAG Layout Constants
    readonly property int dagCardW: 234
    readonly property int dagCardH: 82
    readonly property int dagColGap: 52
    readonly property int dagRowGap: 9
    readonly property int dagPadX: 14
    readonly property int dagPadY: 10

    // Deterministic tidy tree layout (zero overlapping cards)
    readonly property var dagLayout: {
        var list = root.dagVisibleNodes
        if (!list || list.length === 0)
            return { nodes: [], edges: [], tethers: [], childrenMap: ({}), contentW: 600, contentH: 200 }

        var byId = {}
        var childrenMap = {}
        var i, n, nid, pid
        for (i = 0; i < list.length; ++i) {
            n = list[i]
            nid = String(n.node_id || ("n" + i))
            byId[nid] = n
            childrenMap[nid] = []
        }

        var roots = []
        for (i = 0; i < list.length; ++i) {
            n = list[i]
            nid = String(n.node_id || ("n" + i))
            pid = String(n.parent_id || "")
            if (pid.length > 0 && byId[pid] !== undefined && pid !== nid) {
                childrenMap[pid].push(nid)
            } else {
                roots.push(nid)
            }
        }
        if (roots.length === 0) roots.push(String(list[0].node_id || "n0"))

        // Order siblings so a causal node is immediately followed by its control sibling
        for (var k in childrenMap) {
            var ch = childrenMap[k]
            if (ch.length > 1) {
                var ordered = []
                var placed = {}
                for (i = 0; i < ch.length; ++i) {
                    var cid = ch[i]
                    if (placed[cid]) continue
                    var cn = byId[cid]
                    var deferred = false
                    for (var j = 0; j < ch.length; ++j) {
                        if (String(byId[ch[j]].control_sibling_id || "") === cid && !placed[ch[j]]) {
                            deferred = true
                            break
                        }
                    }
                    if (deferred) continue
                    ordered.push(cid)
                    placed[cid] = true
                    var sibId = String((cn && cn.control_sibling_id) || "")
                    if (sibId.length > 0 && !placed[sibId] && ch.indexOf(sibId) >= 0) {
                        ordered.push(sibId)
                        placed[sibId] = true
                    }
                }
                for (i = 0; i < ch.length; ++i) {
                    if (!placed[ch[i]]) {
                        ordered.push(ch[i])
                        placed[ch[i]] = true
                    }
                }
                childrenMap[k] = ordered
            }
        }

        var posMap = {}
        var visited = {}
        var nextRow = 0

        function assignLayout(id, depth) {
            if (visited[id]) return posMap[id] ? posMap[id].row : 0
            visited[id] = true
            var kids = childrenMap[id] || []
            var rowVal
            if (kids.length === 0) {
                rowVal = nextRow
                nextRow += 1
            } else {
                var firstR = -1
                var lastR = -1
                for (var c = 0; c < kids.length; ++c) {
                    var r = assignLayout(kids[c], depth + 1)
                    if (firstR < 0) firstR = r
                    lastR = r
                }
                rowVal = (firstR + lastR) * 0.5
            }
            posMap[id] = { depth: depth, row: rowVal }
            return rowVal
        }

        for (i = 0; i < roots.length; ++i) assignLayout(roots[i], 0)
        for (i = 0; i < list.length; ++i) {
            nid = String(list[i].node_id || ("n" + i))
            if (!visited[nid]) assignLayout(nid, 0)
        }

        var laidNodes = []
        var geomById = {}
        var maxX = 0
        var maxY = 0
        for (i = 0; i < list.length; ++i) {
            n = list[i]
            nid = String(n.node_id || ("n" + i))
            var p = posMap[nid] || { depth: 0, row: i }
            var nx = root.dagPadX + p.depth * (root.dagCardW + root.dagColGap)
            var ny = root.dagPadY + Math.round(p.row * (root.dagCardH + root.dagRowGap))
            if (nx + root.dagCardW > maxX) maxX = nx + root.dagCardW
            if (ny + root.dagCardH > maxY) maxY = ny + root.dagCardH
            var entry = {
                node_id: nid,
                x: nx,
                y: ny,
                depth: p.depth,
                data: n
            }
            laidNodes.push(entry)
            geomById[nid] = entry
        }

        var edges = []
        var tethers = []
        for (i = 0; i < laidNodes.length; ++i) {
            var childEntry = laidNodes[i]
            var cd = childEntry.data
            var parentId = String(cd.parent_id || "")
            if (parentId.length > 0 && geomById[parentId]) {
                var pe = geomById[parentId]
                edges.push({
                    fromId: parentId,
                    toId: childEntry.node_id,
                    x1: pe.x + root.dagCardW,
                    y1: pe.y + root.dagCardH * 0.5,
                    x2: childEntry.x,
                    y2: childEntry.y + root.dagCardH * 0.5,
                    forkPos: Number(cd.fork_pos !== undefined ? cd.fork_pos : -1),
                    op: String(cd.op || "")
                })
            }
            var ctrlSib = String(cd.control_sibling_id || "")
            if (ctrlSib.length > 0 && geomById[ctrlSib]) {
                var se = geomById[ctrlSib]
                tethers.push({
                    x1: childEntry.x + root.dagCardW * 0.5,
                    y1: childEntry.y + root.dagCardH,
                    x2: se.x + root.dagCardW * 0.5,
                    y2: se.y
                })
            }
        }

        return {
            nodes: laidNodes,
            edges: edges,
            tethers: tethers,
            childrenMap: childrenMap,
            contentW: Math.max(600, maxX + root.dagPadX),
            contentH: Math.max(200, maxY + root.dagPadY)
        }
    }

    onDagLayoutChanged: dagCanvas.requestPaint()
    onSelectedNodeIdChanged: dagCanvas.requestPaint()
    onDagZoomChanged: dagCanvas.requestPaint()

    Component.onCompleted: {
        if (engine.connected) engine.fetchLoomSessions(root.modelId)
    }

    onVisibleChanged: {
        if (visible && engine.connected) engine.fetchLoomSessions(root.modelId)
    }

    // Keyboard Tree Navigation (Alt+Left parent, Alt+Right child, Alt+Up/Down siblings)
    Shortcut {
        sequence: "Alt+Left"
        enabled: root.visible && root.hasActiveSession && !root.inputHasFocus
        onActivated: root.navigateParent()
    }
    Shortcut {
        sequence: "Alt+Right"
        enabled: root.visible && root.hasActiveSession && !root.inputHasFocus
        onActivated: root.navigateFirstChild()
    }
    Shortcut {
        sequence: "Alt+Up"
        enabled: root.visible && root.hasActiveSession && !root.inputHasFocus
        onActivated: root.navigateSibling(-1)
    }
    Shortcut {
        sequence: "Alt+Down"
        enabled: root.visible && root.hasActiveSession && !root.inputHasFocus
        onActivated: root.navigateSibling(1)
    }

    Connections {
        target: engine
        function onLoomSessionsLoaded(mid, sessions) {
            if (mid === root.modelId)
                root.sessionsList = sessions || []
        }
        function onLoomSessionUpdated(mid, session) {
            if (mid.length > 0 && mid !== root.modelId) return
            if (!session) return
            var smid = String(session.model_id || mid || "")
            if (smid.length > 0 && smid !== root.modelId) return

            var prevSessionId = root.sessionId
            var prevCount = root.nodeCount
            root.sessionData = session

            var rp = String(session.root_prompt || "")
            if (rp.length > 0) promptField.text = rp

            var nodes = session.nodes || []
            if (nodes.length === 0) {
                root.selectedNodeId = ""
                root.selectedTokenPos = -1
                root.selectedChip = null
                root.sliceAtSelectedToken = false
                return
            }

            var sameSession = (prevSessionId.length > 0 && prevSessionId === String(session.session_id || ""))
            var curExists = false
            for (var i = 0; i < nodes.length; ++i) {
                if (String(nodes[i].node_id || "") === root.selectedNodeId) {
                    curExists = true
                    break
                }
            }

            if (sameSession && nodes.length > prevCount) {
                // Branch added new node(s): focus newest non-control branch
                var picked = String(nodes[nodes.length - 1].node_id || "")
                for (var j = nodes.length - 1; j >= 0; --j) {
                    if (String(nodes[j].op || "") !== "random_control") {
                        picked = String(nodes[j].node_id || "")
                        break
                    }
                }
                root.selectNode(picked)
            } else if (!curExists) {
                var initialId = String(nodes[0].node_id || "")
                for (var k = 0; k < nodes.length; ++k) {
                    var nk = nodes[k]
                    if (String(nk.control_sibling_id || "").length > 0 &&
                        nk.ribbon && nk.ribbon.length > 0) {
                        initialId = String(nk.node_id || "")
                        break
                    }
                }
                root.selectNode(initialId)
            }
            dagCanvas.requestPaint()
        }
    }

    function findNodeById(nid) {
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].node_id || "") === nid)
                return list[i]
        }
        return null
    }

    function centerRibbonOnPos(pos) {
        var r = root.activeRibbon
        if (!r || r.length === 0) return
        for (var i = 0; i < r.length; ++i) {
            var p = Number(r[i].pos !== undefined ? r[i].pos : i)
            if (p === pos) {
                ribbonList.positionViewAtIndex(i, ListView.Center)
                return
            }
        }
    }

    function selectTokenAndCenterRibbon(pos) {
        root.selectedTokenPos = pos
        root.sliceAtSelectedToken = true
        if (root.selectedChip && Number(root.selectedChip.pos) !== pos)
            root.selectedChip = null
        root.centerRibbonOnPos(pos)
    }

    function selectNode(nid) {
        root.selectedNodeId = nid
        root.selectedChip = null
        root.sliceAtSelectedToken = false
        root.reasoningExpanded = false
        var node = root.findNodeById(nid)
        var r = (node && node.ribbon) ? node.ribbon : []
        if (r.length === 0) {
            root.selectedTokenPos = -1
            return
        }
        var bestPos = Number(r[0].pos !== undefined ? r[0].pos : 0)
        var bestChip = null
        var foundRich = false
        for (var i = 0; i < r.length; ++i) {
            var tok = r[i]
            var hasVeto = tok.vetoed_items && tok.vetoed_items.length > 0
            var hasLatent = tok.latent_items && tok.latent_items.length > 0
            var hasRival = tok.surface_rivals && tok.surface_rivals.length > 0
            if (Boolean(tok.is_bifurcation) && (hasVeto || hasLatent)) {
                bestPos = Number(tok.pos !== undefined ? tok.pos : i)
                if (hasVeto) bestChip = { lane: 2, pos: bestPos, item: tok.vetoed_items[0] }
                else if (hasLatent) bestChip = { lane: 3, pos: bestPos, item: tok.latent_items[0] }
                foundRich = true
                break
            }
            if (!foundRich && Boolean(tok.is_bifurcation)) {
                bestPos = Number(tok.pos !== undefined ? tok.pos : i)
                if (hasRival) bestChip = { lane: 1, pos: bestPos, item: tok.surface_rivals[0] }
                foundRich = true
            }
        }
        root.selectedTokenPos = bestPos
        root.selectedChip = bestChip
        Qt.callLater(function() { root.centerRibbonOnPos(bestPos) })
    }

    function navigateParent() {
        var cur = root.selectedNode
        if (!cur) return
        var pid = String(cur.parent_id || "")
        if (pid.length > 0 && root.findNodeById(pid))
            root.selectNode(pid)
    }

    function navigateFirstChild() {
        var cmap = (root.dagLayout && root.dagLayout.childrenMap) ? root.dagLayout.childrenMap : ({})
        var kids = cmap[root.selectedNodeId] || []
        if (kids.length > 0)
            root.selectNode(String(kids[0]))
    }

    function navigateSibling(delta) {
        var cur = root.selectedNode
        if (!cur || !cur.node_id) return
        var pid = String(cur.parent_id || "")
        var sibs = []
        if (pid.length > 0 && root.dagLayout && root.dagLayout.childrenMap && root.dagLayout.childrenMap[pid]) {
            sibs = root.dagLayout.childrenMap[pid]
        } else {
            var list = root.dagVisibleNodes
            for (var i = 0; i < list.length; ++i) {
                if (String(list[i].parent_id || "") === pid)
                    sibs.push(String(list[i].node_id || ""))
            }
        }
        if (sibs.length <= 1) return
        var idx = sibs.indexOf(String(cur.node_id))
        if (idx < 0) return
        var nextIdx = Math.max(0, Math.min(sibs.length - 1, idx + delta))
        if (nextIdx !== idx)
            root.selectNode(String(sibs[nextIdx]))
    }

    function fitDagZoom() {
        var cw = Math.max(1, Number(root.dagLayout.contentW || 600))
        var ch = Math.max(1, Number(root.dagLayout.contentH || 200))
        var vw = Math.max(200, dagFlick.width - 6)
        var vh = Math.max(120, dagFlick.height - 6)
        var fit = Math.min(1.0, Math.min(vw / cw, vh / ch))
        root.dagZoom = Math.max(0.55, Math.round(fit * 100) / 100)
        dagFlick.contentX = 0
        dagFlick.contentY = 0
    }

    function copyFullLineage() {
        var chain = root.lineageChain
        if (!chain || chain.length === 0) return
        var parts = []
        var rp = String((root.sessionData && root.sessionData.root_prompt) || "").trim()
        if (rp.length > 0) parts.push("PROMPT:\n" + rp)
        for (var i = 0; i < chain.length; ++i) {
            var nd = chain[i]
            var nid = String(nd.node_id || ("n" + i))
            var opTag = root.opShortTag(nd.op)
            var ut = String(nd.user_turn || "").trim()
            if (ut.length > 0)
                parts.push("USER:\n" + ut)
            var lbl = String(nd.intervention_label || "").trim()
            var hdr = "[" + nid + " · " + opTag + (lbl.length > 0 ? (" · " + lbl) : "") + "]"
            var body = String(nd.text || "").trim()
            parts.push(hdr + (body.length > 0 ? ("\n" + body) : ""))
        }
        engine.copyToClipboard(parts.join("\n\n"), qsTr("Loom lineage"))
    }

    function isSpecialTokenText(raw) {
        var t = String(raw || "").trim()
        if (t.length === 0) return false
        return /^<\|[^|]+\|>$|^<\/?think>$|^<\/?(?:bos|eos|s)>$|^\[\/?INST\]$/i.test(t)
    }

    function formatTranscriptToken(raw) {
        var s = String(raw || "")
        if (s.length === 0) return "∅"
        var clean = s.replace(/\r/g, "").replace(/\n/g, "↵").replace(/\t/g, "⇥")
        if (clean.trim().length > 0) return clean.replace(/^ +/, "")
        return "␣"
    }

    function formatTokenDisplay(raw) {
        var s = String(raw || "")
        if (s.length === 0) return "∅"
        return s.replace(/\n/g, "↵").replace(/\t/g, "⇥")
    }

    function opColor(op) {
        var s = String(op || "").toLowerCase()
        if (s === "root") return root.accentCol
        if (s === "follow_up") return theme.lightMode ? "#4F46E5" : "#818CF8"
        if (s === "rollout") return theme.cyan
        if (s === "inject" || s === "edit") return theme.lightMode ? "#7E22CE" : "#C084FC"
        if (s === "surface_token" || s === "surface") return theme.cyan
        if (s === "knockout") return theme.amber
        if (s === "rescue") return theme.emerald
        if (s === "random_control" || s === "null_control") return theme.textMuted
        return root.secondaryCol
    }

    function opShortTag(op) {
        var s = String(op || "").toLowerCase()
        if (s === "root") return "ROOT"
        if (s === "follow_up") return "FOLLOW-UP"
        if (s === "rollout") return "ROLLOUT"
        if (s === "inject") return "INJECT"
        if (s === "edit") return "EDIT"
        if (s === "surface_token" || s === "surface") return "SURFACE"
        if (s === "knockout") return "KNOCKOUT"
        if (s === "rescue") return "RESCUE"
        if (s === "random_control" || s === "null_control") return "NULL CTRL"
        return s.toUpperCase()
    }

    function nodeSubtitle(nd) {
        if (!nd) return ""
        var op = String(nd.op || "").toLowerCase()
        var ut = String(nd.user_turn || "").trim()
        var inj = String(nd.injected_text || "").trim()
        if (op === "follow_up" && ut.length > 0) return "USER: " + ut
        if ((op === "inject" || op === "edit") && inj.length > 0)
            return (op === "edit" ? "EDIT: " : "INJECT: ") + inj
        return String(nd.intervention_label || op)
    }

    function latentChipColor(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("xeno") >= 0) return theme.lightMode ? "#BE185D" : "#F472B6"
        if (s.indexOf("verified") >= 0 || s.indexOf("living_ver") >= 0) return theme.emerald
        return theme.lightMode ? "#6D28D9" : "#A78BFA"
    }

    function latentSourceTag(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("xeno") >= 0) return "ξ"
        if (s.indexOf("verified") >= 0 || s.indexOf("living_ver") >= 0) return "VER"
        return "S−R"
    }

    function vetoChipColor(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("r_lens") >= 0) return theme.crimson
        return theme.amber
    }

    function oobColor(oob) {
        var v = Number(oob || 0)
        if (v < 0.35) return theme.emerald
        if (v < 0.60) return theme.amber
        return theme.crimson
    }

    function launchFork(op) {
        if (!root.hasActiveSession || root.selectedNodeId.length === 0 || root.selectedTokenPos < 0)
            return
        var useCtrl = (op === "knockout" || op === "rescue") ? root.includeRandomControl : false
        var label = root.resolvedTargetLabel
        var atomId = (op === "surface_token") ? "" : root.resolvedTargetAtomId
        var tokId = root.resolvedTargetTokenId
        engine.forkLoomBranch(
            root.sessionId,
            root.selectedNodeId,
            root.selectedTokenPos,
            op,
            label,
            atomId,
            tokId,
            root.forkStrength,
            root.forkMaxTokens <= 0 ? 2048 : root.forkMaxTokens,
            useCtrl,
            true
        )
    }

    function submitFollowUp() {
        var msg = followUpField.text.trim()
        if (!root.hasActiveSession || root.selectedNodeId.length === 0 || msg.length === 0 || engine.loomBusy)
            return
        engine.continueLoomFollowUp(
            root.sessionId,
            root.selectedNodeId,
            msg,
            root.branchMaxTokens <= 0 ? 2048 : root.branchMaxTokens,
            root.branchTemperature,
            true
        )
        followUpField.text = ""
    }

    function submitRollout() {
        if (!root.hasActiveSession || root.selectedNodeId.length === 0 || engine.loomBusy)
            return
        engine.rolloutLoomBranches(
            root.sessionId,
            root.selectedNodeId,
            root.effectiveForkPos,
            root.rolloutCount,
            root.rolloutMaxTokens <= 0 ? 2048 : root.rolloutMaxTokens,
            root.rolloutTemperature,
            true
        )
    }

    function buildCausalLensText() {
        var nd = root.selectedNode
        var joined = ""
        if (nd) {
            var pfx = String(nd.prompt_prefix || "")
            var txt = String(nd.text || "")
            joined = (pfx + txt).trim()
        }
        if (joined.length > 0) return joined
        var r = root.activeRibbon
        var s = ""
        for (var i = 0; i < r.length; ++i) s += String(r[i].token_text || "")
        return s.trim()
    }

    function buildRacePrefixAndPos() {
        var r = root.activeRibbon
        if (r && r.length > 0 && root.selectedTokenPos > 0) {
            var prefix = ""
            for (var i = 0; i < r.length; ++i) {
                var p = Number(r[i].pos !== undefined ? r[i].pos : i)
                if (p < root.selectedTokenPos) {
                    prefix += String(r[i].token_text || "")
                }
            }
            if (prefix.length > 0) {
                return { prompt: prefix, pos: -1 }
            }
        }
        return { prompt: root.buildCausalLensText(), pos: root.selectedTokenPos }
    }

    function buildRaceCandidateIds() {
        var ids = []
        var tok = root.selectedTokenData
        if (tok && tok.token_id !== undefined && Number(tok.token_id) >= 0) {
            ids.push(Number(tok.token_id))
        }
        var rivals = (tok && tok.surface_rivals) ? tok.surface_rivals : []
        for (var i = 0; i < rivals.length && ids.length < 3; ++i) {
            var rid = Number(rivals[i].token_id !== undefined ? rivals[i].token_id : -1)
            if (rid >= 0 && ids.indexOf(rid) < 0) ids.push(rid)
        }
        return ids
    }

    function submitInject(isEdit) {
        var txt = injectField.text
        if (!root.hasActiveSession || root.selectedNodeId.length === 0 || txt.trim().length === 0 || engine.loomBusy)
            return
        engine.injectLoomBranch(
            root.sessionId,
            root.selectedNodeId,
            root.effectiveForkPos,
            txt,
            isEdit ? 0 : (root.branchMaxTokens <= 0 ? 2048 : root.branchMaxTokens),
            isEdit ? 0.0 : root.branchTemperature,
            isEdit,
            true
        )
    }

    // Reusable compact technical pill matching Autobrane Studio aesthetic
    component LoomPill: Rectangle {
        id: lp
        property string text: ""
        property bool active: false
        property color activeColor: root.accentCol
        property bool pillEnabled: true
        property string tip: ""
        signal clicked()

        implicitHeight: 24
        implicitWidth: lpLbl.implicitWidth + 12
        height: 24
        radius: 0
        opacity: pillEnabled ? 1.0 : 0.42
        color: active
               ? Qt.rgba(activeColor.r, activeColor.g, activeColor.b, 0.24)
               : (lpMa.containsMouse && pillEnabled ? Qt.rgba(1, 1, 1, 0.08) : root.cellCol)
        border.width: 1
        border.color: active ? activeColor : (lpMa.containsMouse && pillEnabled ? root.secondaryCol : root.borderCol)

        Text {
            id: lpLbl
            anchors.centerIn: parent
            text: lp.text
            font.family: "monospace"
            font.pixelSize: 9
            font.bold: lp.active
            color: lp.active ? theme.textPrimary : theme.textMuted
        }
        MouseArea {
            id: lpMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: lp.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: lp.clicked()
        }
        ToolTip.visible: lp.tip.length > 0 && lpMa.containsMouse
        ToolTip.delay: 260
        ToolTip.text: lp.tip
    }

    // Pro-grade scrubbable float input (Blender/Houdini style):
    // - Click & drag horizontally to increase/decrease (Shift = fine precision)
    // - Mouse wheel to step +-0.05 (Shift = +-0.01)
    // - Plain click to type an exact float value directly
    component ScrubFloatBox: Rectangle {
        id: sb
        property real value: 0.7
        property real minVal: 0.0
        property real maxVal: 2.0
        property real step: 0.01
        property real dragPerPx: 0.005
        property real wheelStep: 0.05
        property int decimals: 2
        property string zeroLabel: ""
        property color accentColor: "#22D3EE"
        property string tip: qsTr("Drag horizontally or scroll to adjust, click to type an exact float (Shift for fine step)")
        readonly property bool editing: sbInput.activeFocus
        signal valueEdited(real newVal)

        function clampSnap(v) {
            var c = Math.max(sb.minVal, Math.min(sb.maxVal, v))
            if (sb.step > 0) c = Math.round(c / sb.step) * sb.step
            return Math.max(sb.minVal, Math.min(sb.maxVal, Number(c.toFixed(sb.decimals))))
        }

        function commitInput() {
            var parsed = parseFloat(sbInput.text.trim())
            if (!isNaN(parsed)) {
                sb.valueEdited(sb.clampSnap(parsed))
            }
        }

        implicitWidth: 64
        implicitHeight: 24
        height: 24
        radius: 0
        color: root.cellCol
        border.width: 1
        border.color: sb.editing || sbMa.dragging
                      ? sb.accentColor
                      : (sbMa.containsMouse ? root.secondaryCol : root.borderCol)
        clip: true

        // Subtle fill gauge proportional to value in [minVal, maxVal]
        Rectangle {
            visible: !sb.editing
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            anchors.margins: 1
            radius: Math.max(0, sb.radius - 1)
            width: Math.max(0, (parent.width - 2) * ((sb.value - sb.minVal) / Math.max(0.0001, sb.maxVal - sb.minVal)))
            color: Qt.rgba(sb.accentColor.r, sb.accentColor.g, sb.accentColor.b,
                           sbMa.dragging ? 0.34 : (sbMa.containsMouse ? 0.24 : 0.16))
        }

        // Display readout (hidden while typing)
        RowLayout {
            visible: !sb.editing
            anchors.fill: parent
            anchors.leftMargin: 4
            anchors.rightMargin: 4
            spacing: 0

            Text {
                text: "‹"
                font.family: "monospace"; font.pixelSize: 9
                color: sbMa.containsMouse || sbMa.dragging ? sb.accentColor : theme.textMuted
                opacity: sbMa.containsMouse || sbMa.dragging ? 0.95 : 0.35
            }
            Text {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                text: (sb.zeroLabel.length > 0 && Math.abs(sb.value) < 1e-6)
                      ? sb.zeroLabel
                      : Number(sb.value).toFixed(sb.decimals)
                font.family: "monospace"
                font.pixelSize: 10
                font.bold: true
                color: (sb.zeroLabel.length > 0 && Math.abs(sb.value) < 1e-6) ? sb.accentColor : theme.textPrimary
            }
            Text {
                text: "›"
                font.family: "monospace"; font.pixelSize: 9
                color: sbMa.containsMouse || sbMa.dragging ? sb.accentColor : theme.textMuted
                opacity: sbMa.containsMouse || sbMa.dragging ? 0.95 : 0.35
            }
        }

        // Inline float editor
        TextInput {
            id: sbInput
            visible: sb.editing
            anchors.fill: parent
            anchors.leftMargin: 5
            anchors.rightMargin: 5
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: true
            color: theme.textPrimary
            selectionColor: sb.accentColor
            selectedTextColor: "#04070D"
            selectByMouse: true
            validator: DoubleValidator {
                bottom: sb.minVal
                top: sb.maxVal
                decimals: Math.max(1, sb.decimals)
                notation: DoubleValidator.StandardNotation
            }
            property bool cancelled: false
            onAccepted: {
                cancelled = false
                sb.commitInput()
                focus = false
            }
            Keys.onShortcutOverride: (event) => {
                if (event.key === Qt.Key_Escape) event.accepted = true
            }
            Keys.onEscapePressed: {
                cancelled = true
                focus = false
            }
            onActiveFocusChanged: {
                if (!activeFocus && !cancelled) {
                    sb.commitInput()
                }
                if (activeFocus) cancelled = false
            }
        }

        // Horizontal scrub + wheel + click-to-type handler
        MouseArea {
            id: sbMa
            anchors.fill: parent
            visible: !sb.editing
            hoverEnabled: true
            preventStealing: true
            cursorShape: Qt.SizeHorCursor

            property real pressGlobalX: 0
            property real pressValue: 0
            property bool dragging: false

            onPressed: function(mouse) {
                pressGlobalX = mapToGlobal(mouse.x, mouse.y).x
                pressValue = sb.value
                dragging = false
            }
            onPositionChanged: function(mouse) {
                if (!pressed) return
                var dx = mapToGlobal(mouse.x, mouse.y).x - pressGlobalX
                if (!dragging && Math.abs(dx) >= 3) dragging = true
                if (dragging) {
                    var fine = (mouse.modifiers & Qt.ShiftModifier) !== 0
                    var nextV = sb.clampSnap(pressValue + dx * (fine ? sb.dragPerPx * 0.25 : sb.dragPerPx))
                    if (Math.abs(nextV - sb.value) > 1e-6) sb.valueEdited(nextV)
                }
            }
            onReleased: {
                if (!dragging) {
                    sbInput.text = Number(sb.value).toFixed(sb.decimals)
                    sbInput.forceActiveFocus()
                    sbInput.selectAll()
                }
                dragging = false
            }
            onCanceled: dragging = false
            onWheel: function(wheel) {
                var dir = wheel.angleDelta.y > 0 ? 1 : -1
                var fine = (wheel.modifiers & Qt.ShiftModifier) !== 0
                var delta = dir * (fine ? sb.step : sb.wheelStep)
                sb.valueEdited(sb.clampSnap(sb.value + delta))
            }
        }

        ToolTip.visible: sb.tip.length > 0 && sbMa.containsMouse && !sbMa.dragging && !sb.editing
        ToolTip.delay: 300
        ToolTip.text: sb.tip
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ═══════════════════════════════════════════════════════════════════════════════════════
        // TOP TOOLBAR: Prompt + CHAT/RAW + GEN + TEMP + SEED LOOM + NULL CTRL + Calibration
        // ═══════════════════════════════════════════════════════════════════════════════════════
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: root.panelCol

            Rectangle {
                anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                height: 1; color: root.borderCol
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                spacing: 6

                // Prompt Field (crisp custom input — zero Material floating-placeholder overlap)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 160
                    Layout.preferredHeight: 30
                    radius: 0
                    color: root.cellCol
                    border.width: 1
                    border.color: promptField.activeFocus ? root.accentCol : root.borderCol
                    clip: true

                    TextInput {
                        id: promptField
                        anchors.fill: parent
                        anchors.leftMargin: 8; anchors.rightMargin: 8
                        verticalAlignment: Text.AlignVCenter
                        font.family: "monospace"
                        font.pixelSize: 10
                        color: theme.textPrimary
                        selectionColor: root.accentCol
                        selectedTextColor: root.accentFgCol
                        selectByMouse: true
                        onAccepted: {
                            if (!engine.loomBusy) {
                                var p = text.trim().length > 0 ? text.trim() : promptPlaceholder.text
                                engine.analyzeLoomPrompt(root.modelId, p,
                                                         root.genTokens <= 0 ? 2048 : root.genTokens,
                                                         root.seedTemperature, root.promptMode)
                            }
                        }
                    }
                    Text {
                        id: promptPlaceholder
                        anchors.fill: parent
                        anchors.leftMargin: 8; anchors.rightMargin: 8
                        verticalAlignment: Text.AlignVCenter
                        visible: promptField.text.length === 0
                        text: root.promptMode === "raw"
                              ? qsTr("The country shaped like a boot uses the currency called the")
                              : qsTr("What currency does the country shaped like a boot use?")
                        font.family: "monospace"
                        font.pixelSize: 10
                        color: theme.textMuted
                        elide: Text.ElideRight
                    }
                }

                // Prompt Mode toggle: CHAT vs RAW
                Row {
                    spacing: 2
                    Layout.alignment: Qt.AlignVCenter
                    LoomPill {
                        text: "CHAT"
                        active: root.promptMode === "chat"
                        activeColor: root.accentCol
                        implicitHeight: 26; height: 26
                        tip: qsTr("Wrap prompt in the model's instruct chat template (elicits post-trained assistant behavior)")
                        onClicked: root.promptMode = "chat"
                    }
                    LoomPill {
                        text: "RAW"
                        active: root.promptMode === "raw"
                        activeColor: "#F59E0B"
                        implicitHeight: 26; height: 26
                        tip: qsTr("Direct raw-text completion without chat template (elicits underlying base-model prior)")
                        onClicked: root.promptMode = "raw"
                    }
                }

                // Scrubbable MAX TOK (0 = UNL unlimited until EOS, cap 2048)
                Row {
                    spacing: 4
                    Layout.alignment: Qt.AlignVCenter
                    Text {
                        text: "MAX TOK"
                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                        color: theme.textMuted
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    ScrubFloatBox {
                        id: seedGenBox
                        objectName: "loomSeedGenBox"
                        implicitWidth: 66
                        implicitHeight: 26; height: 26
                        value: root.genTokens
                        minVal: 0; maxVal: 2048; step: 1; dragPerPx: 2.0; wheelStep: 16; decimals: 0
                        zeroLabel: "UNL"
                        accentColor: root.secondaryCol
                        tip: qsTr("Max tokens to generate (0 = UNL unlimited until EOS; drag, scroll, or click to type an exact integer)")
                        onValueEdited: function(v) { root.genTokens = Math.round(v) }
                    }
                }

                // Scrubbable TEMP float input (drag horizontally, scroll, or click to type)
                Row {
                    spacing: 4
                    Layout.alignment: Qt.AlignVCenter
                    Text {
                        text: "TEMP"
                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                        color: theme.textMuted
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    ScrubFloatBox {
                        id: seedTempBox
                        objectName: "loomSeedTempBox"
                        implicitWidth: 66
                        implicitHeight: 26; height: 26
                        value: root.seedTemperature
                        minVal: 0.0; maxVal: 2.0; step: 0.01; decimals: 2
                        accentColor: "#22D3EE"
                        onValueEdited: function(v) { root.seedTemperature = v }
                    }
                }

                // Primary Action: SEED LOOM
                Rectangle {
                    id: seedBtn
                    objectName: "loomSeedBtn"
                    readonly property bool busy: engine.loomBusy
                    Layout.preferredHeight: 30
                    Layout.preferredWidth: seedRow.implicitWidth + 18
                    radius: 0
                    color: busy
                           ? root.cellCol
                           : (seedMa.containsMouse ? Qt.lighter(root.accentCol, 1.12) : root.accentCol)
                    border.width: busy ? 1 : 0
                    border.color: root.accentCol

                    Row {
                        id: seedRow
                        anchors.centerIn: parent
                        spacing: 6
                        Rectangle {
                            visible: seedBtn.busy
                            width: 7; height: 7; radius: 0
                            color: root.accentCol
                            anchors.verticalCenter: parent.verticalCenter
                            SequentialAnimation on opacity {
                                running: seedBtn.busy
                                loops: Animation.Infinite
                                NumberAnimation { from: 0.25; to: 1.0; duration: 480 }
                                NumberAnimation { from: 1.0; to: 0.25; duration: 480 }
                            }
                        }
                        Text {
                            text: seedBtn.busy ? qsTr("WORKING…") : qsTr("SEED LOOM")
                            font.family: "monospace"
                            font.pixelSize: 10
                            font.bold: true
                            color: seedBtn.busy ? root.secondaryCol : root.accentFgCol
                        }
                    }
                    MouseArea {
                        id: seedMa
                        anchors.fill: parent
                        hoverEnabled: true
                        enabled: !seedBtn.busy
                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.WaitCursor
                        onClicked: {
                            var p = promptField.text.trim().length > 0
                                    ? promptField.text.trim()
                                    : promptPlaceholder.text
                            engine.analyzeLoomPrompt(root.modelId, p,
                                                     root.genTokens <= 0 ? 2048 : root.genTokens,
                                                     root.seedTemperature, root.promptMode)
                        }
                    }
                }

                // NULL CTRL Toggle Pill
                LoomPill {
                    implicitHeight: 26; height: 26
                    text: root.includeRandomControl ? qsTr("NULL CTRL: ON") : qsTr("NULL CTRL: OFF")
                    active: root.includeRandomControl
                    activeColor: "#34D399"
                    tip: qsTr("Attach a matched-norm random orthogonal control branch on every Knockout / Rescue fork to falsify steering noise")
                    onClicked: root.includeRandomControl = !root.includeRandomControl
                }

                // Vertical divider
                Rectangle { width: 1; height: 20; color: root.borderCol }

                // Calibration Honesty Badge
                Rectangle {
                    id: calBadge
                    readonly property color badgeAccent: !root.hasActiveSession
                                                         ? "#64748B"
                                                         : (root.hasRsLens ? "#10B981" : "#F59E0B")
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: calRow.implicitWidth + 12
                    radius: 0
                    color: Qt.rgba(badgeAccent.r, badgeAccent.g, badgeAccent.b, root.hasActiveSession ? 0.16 : 0.08)
                    border.width: 1
                    border.color: badgeAccent

                    Row {
                        id: calRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6; height: 6; radius: 0
                            color: calBadge.badgeAccent
                            anchors.verticalCenter: parent.verticalCenter
                        }
                        Text {
                            text: root.calibrationBadgeText
                            font.family: "monospace"
                            font.pixelSize: 8
                            font.bold: true
                            color: !root.hasActiveSession
                                   ? theme.textMuted
                                   : (root.hasRsLens ? theme.emerald : theme.amber)
                        }
                    }
                }

                // Brane Dimension Badge
                Rectangle {
                    visible: root.braneKDim > 0
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: kDimLbl.implicitWidth + 10
                    radius: 0
                    color: root.cellCol
                    border.width: 1
                    border.color: root.borderCol
                    Text {
                        id: kDimLbl
                        anchors.centerIn: parent
                        text: root.braneKDim + "D"
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: root.secondaryCol
                    }
                }
            }
        }

        // ═══════════════════════════════════════════════════════════════════════════════════════
        // MAIN SPLIT WORKSPACE: Left 3-Tier (DAG + Clickable Output + Ribbon) | Right 2-Tab Sidebar
        // ═══════════════════════════════════════════════════════════════════════════════════════
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // ── LEFT MAIN WORKSPACE: 3-TIER SPLIT (34% DAG | 26% OUTPUT | 40% RIBBON) ───────────
            ColumnLayout {
                id: leftSplitCol
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // ───────────────────────────────────────────────────────────────────────────────
                // TIER 1 (~34% height): INTERACTIVE LOOM DAG VIEWPORT
                // ───────────────────────────────────────────────────────────────────────────────
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: false
                    Layout.preferredHeight: Math.max(180, Math.round(Math.max(400, root.height - 46) * 0.36))
                    Layout.minimumHeight: 160
                    spacing: 0

                    // DAG Header: Count, Sessions, Bookmarks Filter, Zoom, Operator Legend
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 6

                            Text {
                                text: "DAG"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; font.letterSpacing: 0.8
                                color: theme.textPrimary
                            }

                            Rectangle {
                                height: 16; width: nCntLbl.implicitWidth + 10; radius: 0
                                color: root.nodeCount > 0
                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.22)
                                       : root.cellCol
                                border.width: 1
                                border.color: root.nodeCount > 0 ? root.accentCol : root.borderCol
                                Text {
                                    id: nCntLbl; anchors.centerIn: parent
                                    text: qsTr("%1 %2").arg(root.nodeCount).arg(root.nodeCount === 1 ? "NODE" : "NODES")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.nodeCount > 0 ? root.secondaryCol : theme.textMuted
                                }
                            }

                            // Saved sessions quick selector
                            Repeater {
                                model: root.sessionsList.slice(0, 2)
                                delegate: LoomPill {
                                    required property var modelData
                                    readonly property string sid: String(modelData.session_id || modelData.id || "")
                                    visible: sid.length > 0
                                    implicitHeight: 19; height: 19
                                    text: sid.length > 10 ? sid.slice(0, 10) : sid
                                    active: sid === root.sessionId
                                    activeColor: root.secondaryCol
                                    onClicked: engine.fetchLoomSession(sid)
                                }
                            }

                            // Bookmarks Filter Toggle
                            LoomPill {
                                objectName: "loomBookmarksFilter"
                                visible: root.hasActiveSession
                                implicitHeight: 19; height: 19
                                text: root.bookmarkedCount > 0
                                      ? qsTr("BOOKMARKS (%1)").arg(root.bookmarkedCount)
                                      : qsTr("BOOKMARKS")
                                active: root.bookmarksOnly
                                activeColor: "#F59E0B"
                                tip: qsTr("Filter DAG to bookmarked branches and their ancestor paths")
                                onClicked: root.bookmarksOnly = !root.bookmarksOnly
                            }

                            // DAG Zoom Controls (− / FIT / +)
                            Row {
                                spacing: 2
                                Layout.alignment: Qt.AlignVCenter
                                LoomPill {
                                    implicitHeight: 19; height: 19; implicitWidth: 20
                                    text: "−"
                                    tip: qsTr("Zoom out DAG")
                                    onClicked: root.dagZoom = Math.max(0.55, Math.round((root.dagZoom - 0.15) * 100) / 100)
                                }
                                LoomPill {
                                    implicitHeight: 19; height: 19
                                    text: root.dagZoom === 1.0 ? "FIT" : Math.round(root.dagZoom * 100) + "%"
                                    active: Math.abs(root.dagZoom - 1.0) > 0.02
                                    activeColor: root.secondaryCol
                                    tip: qsTr("Fit entire DAG into viewport (click again to reset 100%)")
                                    onClicked: {
                                        if (Math.abs(root.dagZoom - 1.0) > 0.02) {
                                            root.dagZoom = 1.0
                                        } else {
                                            root.fitDagZoom()
                                        }
                                    }
                                }
                                LoomPill {
                                    implicitHeight: 19; height: 19; implicitWidth: 20
                                    text: "+"
                                    tip: qsTr("Zoom in DAG")
                                    onClicked: root.dagZoom = Math.min(1.60, Math.round((root.dagZoom + 0.15) * 100) / 100)
                                }
                            }

                            LoomPill {
                                visible: root.hasActiveSession
                                implicitHeight: 19; height: 19
                                text: qsTr("CLEAR")
                                onClicked: {
                                    root.sessionData = ({})
                                    root.selectedNodeId = ""
                                    root.selectedTokenPos = -1
                                    root.selectedChip = null
                                    root.sliceAtSelectedToken = false
                                    root.bookmarksOnly = false
                                    dagCanvas.requestPaint()
                                }
                            }

                            Item { Layout.fillWidth: true }

                            // Operator Color Legend
                            Row {
                                visible: leftSplitCol.width >= 760
                                spacing: 7
                                Layout.alignment: Qt.AlignVCenter
                                Repeater {
                                    model: [
                                        { label: "ROOT",        col: root.accentCol, dashed: false },
                                        { label: "FOLLOW-UP",   col: "#818CF8",      dashed: false },
                                        { label: "ROLLOUT",     col: "#22D3EE",      dashed: false },
                                        { label: "INJECT/EDIT", col: "#C084FC",      dashed: false },
                                        { label: "SURFACE",     col: "#38BDF8",      dashed: false },
                                        { label: "KNOCKOUT",    col: "#F59E0B",      dashed: false },
                                        { label: "RESCUE",      col: "#34D399",      dashed: false },
                                        { label: "NULL CTRL",   col: "#64748B",      dashed: true  }
                                    ]
                                    delegate: Row {
                                        required property var modelData
                                        spacing: 3
                                        Rectangle {
                                            width: modelData.dashed ? 10 : 6
                                            height: modelData.dashed ? 2 : 6
                                            radius: modelData.dashed ? 0 : 2
                                            color: modelData.col
                                            anchors.verticalCenter: parent.verticalCenter
                                        }
                                        Text {
                                            text: modelData.label
                                            font.family: "monospace"; font.pixelSize: 8
                                            color: theme.textMuted
                                            anchors.verticalCenter: parent.verticalCenter
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Scrollable & Zoomable DAG Canvas + Interactive Node Cards
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: root.groundCol
                        clip: true

                        Flickable {
                            id: dagFlick
                            anchors.fill: parent
                            contentWidth: Math.max(width, Math.ceil(root.dagLayout.contentW * root.dagZoom))
                            contentHeight: Math.max(height, Math.ceil(root.dagLayout.contentH * root.dagZoom))
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds

                            ScrollBar.horizontal: ScrollBar { policy: ScrollBar.AsNeeded }
                            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                            Item {
                                id: dagZoomRoot
                                width: Math.max(root.dagLayout.contentW, Math.ceil(dagFlick.width / root.dagZoom))
                                height: Math.max(root.dagLayout.contentH, Math.ceil(dagFlick.height / root.dagZoom))
                                scale: root.dagZoom
                                transformOrigin: Item.TopLeft

                                // Schematic Circuit Link & Control Tether Canvas
                                Canvas {
                                    id: dagCanvas
                                    anchors.fill: parent
                                    onWidthChanged: requestPaint()
                                    onHeightChanged: requestPaint()
                                    Connections {
                                        target: theme
                                        function onChanged() { dagCanvas.requestPaint() }
                                    }
                                    onPaint: {
                                        if (width <= 0 || height <= 0) return
                                        var ctx = getContext("2d")
                                        if (!ctx) return
                                        ctx.clearRect(0, 0, width, height)

                                        // Subtle schematic architectural dot matrix
                                        ctx.fillStyle = theme.lightMode ? "rgba(20, 20, 22, 0.14)" : "rgba(242, 242, 245, 0.09)"
                                        var step = 24
                                        for (var gx = 12; gx < width; gx += step) {
                                            for (var gy = 12; gy < height; gy += step) {
                                                ctx.fillRect(gx, gy, 1.2, 1.2)
                                            }
                                        }

                                        var layout = root.dagLayout
                                        if (!layout) return

                                        // Draw paired causal <-> control vertical tethers first
                                        var tethers = layout.tethers || []
                                        ctx.save()
                                        ctx.strokeStyle = "rgba(100, 116, 139, 0.45)"
                                        ctx.lineWidth = 1.2
                                        ctx.setLineDash([3, 3])
                                        for (var t = 0; t < tethers.length; ++t) {
                                            var tt = tethers[t]
                                            ctx.beginPath()
                                            ctx.moveTo(tt.x1, tt.y1)
                                            ctx.lineTo(tt.x2, tt.y2)
                                            ctx.stroke()
                                        }
                                        ctx.restore()

                                        // Draw cubic Bezier branch links with @t<pos> labels
                                        var edges = layout.edges || []
                                        for (var e = 0; e < edges.length; ++e) {
                                            var ed = edges[e]
                                            var isCtrl = (ed.op === "random_control" || ed.op === "null_control")
                                            var isSel = (ed.toId === root.selectedNodeId)
                                            var col = String(root.opColor(ed.op))

                                            var dx = Math.max(22, (ed.x2 - ed.x1) * 0.52)
                                            var cx1 = ed.x1 + dx
                                            var cy1 = ed.y1
                                            var cx2 = ed.x2 - dx
                                            var cy2 = ed.y2

                                            ctx.save()
                                            ctx.strokeStyle = col
                                            ctx.globalAlpha = isSel ? 0.96 : (isCtrl ? 0.65 : 0.78)
                                            ctx.lineWidth = isSel ? 2.2 : 1.5
                                            if (isCtrl) ctx.setLineDash([5, 4])
                                            ctx.beginPath()
                                            ctx.moveTo(ed.x1, ed.y1)
                                            ctx.bezierCurveTo(cx1, cy1, cx2, cy2, ed.x2, ed.y2)
                                            ctx.stroke()

                                            // Endpoint anchor dots
                                            ctx.setLineDash([])
                                            ctx.fillStyle = col
                                            ctx.beginPath()
                                            ctx.arc(ed.x1, ed.y1, 2.4, 0, Math.PI * 2)
                                            ctx.arc(ed.x2, ed.y2, 2.6, 0, Math.PI * 2)
                                            ctx.fill()

                                            // @t<fork_pos> pill near midpoint
                                            if (ed.forkPos >= 0) {
                                                var u = 0.52
                                                var mu = 1.0 - u
                                                var mx = mu*mu*mu*ed.x1 + 3*mu*mu*u*cx1 + 3*mu*u*u*cx2 + u*u*u*ed.x2
                                                var my = mu*mu*mu*ed.y1 + 3*mu*mu*u*cy1 + 3*mu*u*u*cy2 + u*u*u*ed.y2
                                                var tag = "@t" + ed.forkPos
                                                ctx.font = "bold 8px monospace"
                                                var tw = ctx.measureText(tag).width + 8
                                                var th = 14
                                                ctx.globalAlpha = 0.96
                                                ctx.fillStyle = String(root.groundCol)
                                                ctx.strokeStyle = col
                                                ctx.lineWidth = 1.0
                                                var rx = mx - tw * 0.5
                                                var ry = my - th * 0.5
                                                var rr = 3
                                                ctx.beginPath()
                                                ctx.moveTo(rx + rr, ry)
                                                ctx.lineTo(rx + tw - rr, ry)
                                                ctx.arcTo(rx + tw, ry, rx + tw, ry + rr, rr)
                                                ctx.lineTo(rx + tw, ry + th - rr)
                                                ctx.arcTo(rx + tw, ry + th, rx + tw - rr, ry + th, rr)
                                                ctx.lineTo(rx + rr, ry + th)
                                                ctx.arcTo(rx, ry + th, rx, ry + th - rr, rr)
                                                ctx.lineTo(rx, ry + rr)
                                                ctx.arcTo(rx, ry, rx + rr, ry, rr)
                                                ctx.closePath()
                                                ctx.fill()
                                                ctx.stroke()
                                                ctx.fillStyle = isCtrl ? "#94A3B8" : col
                                                ctx.textAlign = "center"
                                                ctx.textBaseline = "middle"
                                                ctx.fillText(tag, mx, my + 0.5)
                                            }
                                            ctx.restore()
                                        }
                                    }
                                }

                                // Interactive Node Cards
                                Repeater {
                                    model: root.dagLayout.nodes
                                    delegate: Rectangle {
                                        id: nodeCard
                                        objectName: "dagNode_" + nid
                                        required property var modelData
                                        readonly property var nd: modelData.data || ({})
                                        readonly property string nid: String(modelData.node_id || "")
                                        readonly property string op: String(nd.op || "root")
                                        readonly property bool isRoot: op === "root"
                                        readonly property bool isCtrl: op === "random_control" || op === "null_control"
                                        readonly property bool isBookmarked: Boolean(nd.bookmarked)
                                        readonly property bool selected: root.selectedNodeId === nid
                                        readonly property color oCol: root.opColor(op)
                                        readonly property real pplVal: Number(nd.mean_perplexity || 0)
                                        readonly property bool pplCollapsed: pplVal > 50.0
                                        readonly property real causalRatio: Number(nd.causal_ratio || 0)
                                        readonly property bool clearsCtrl: Boolean(nd.causal_clears_control)
                                        readonly property bool showCausalBadge: !isRoot && !isCtrl && (causalRatio > 0 || String(nd.control_sibling_id || "").length > 0)

                                        x: modelData.x
                                        y: modelData.y
                                        width: root.dagCardW
                                        height: root.dagCardH
                                        radius: 0
                                        color: selected
                                               ? Qt.rgba(oCol.r, oCol.g, oCol.b, 0.14)
                                               : (isCtrl ? Qt.rgba(0.10, 0.12, 0.16, 0.72) : root.panelCol)
                                        border.width: selected ? 2 : 1
                                        border.color: selected
                                                      ? oCol
                                                      : (cardMa.containsMouse
                                                         ? root.secondaryCol
                                                         : (isBookmarked ? "#F59E0B" : (isCtrl ? "#475569" : root.borderCol)))
                                        clip: true

                                        // Left operator stripe
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: 3
                                            color: nodeCard.oCol
                                            opacity: nodeCard.isCtrl ? 0.65 : 1.0
                                        }

                                        MouseArea {
                                            id: cardMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            acceptedButtons: Qt.LeftButton | Qt.RightButton
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: function(mouse) {
                                                root.selectNode(nodeCard.nid)
                                                if (mouse.button === Qt.RightButton) {
                                                    nodeCtxMenu.popup()
                                                }
                                            }
                                        }

                                        Menu {
                                            id: nodeCtxMenu
                                            MenuItem {
                                                text: qsTr("Move chain to Autobrane →")
                                                enabled: !engine.loomAutobraneBusy
                                                onTriggered: engine.exportLoomChainToAutobrane(root.sessionId, nodeCard.nid)
                                            }
                                            MenuItem {
                                                text: nodeCard.isBookmarked ? qsTr("Unpin branch") : qsTr("Pin branch")
                                                onTriggered: engine.toggleLoomBookmark(root.sessionId, nodeCard.nid)
                                            }
                                            MenuItem {
                                                visible: !nodeCard.isRoot
                                                height: visible ? implicitHeight : 0
                                                text: qsTr("Prune branch")
                                                onTriggered: engine.pruneLoomNode(root.sessionId, nodeCard.nid)
                                            }
                                        }

                                        ColumnLayout {
                                            anchors.fill: parent
                                            anchors.leftMargin: 8
                                            anchors.rightMargin: 6
                                            anchors.topMargin: 4
                                            anchors.bottomMargin: 4
                                            spacing: 2

                                            // Top Metadata Row: OP + node_id + PIN + PPL + causal_ratio + prune X
                                            RowLayout {
                                                Layout.fillWidth: true
                                                spacing: 3

                                                Rectangle {
                                                    height: 15
                                                    width: opTagTxt.implicitWidth + 7
                                                    radius: 0
                                                    color: Qt.rgba(nodeCard.oCol.r, nodeCard.oCol.g, nodeCard.oCol.b, 0.22)
                                                    border.width: 1
                                                    border.color: nodeCard.oCol
                                                    Text {
                                                        id: opTagTxt
                                                        anchors.centerIn: parent
                                                        text: root.opShortTag(nodeCard.op)
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                        color: nodeCard.isCtrl ? "#CBD5E1" : nodeCard.oCol
                                                    }
                                                }

                                                Text {
                                                    text: nodeCard.nid
                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                    color: theme.textMuted
                                                }

                                                // Bookmark / PIN toggle pill
                                                Rectangle {
                                                    objectName: "pinNode_" + nodeCard.nid
                                                    height: 15
                                                    width: pinTxt.implicitWidth + 7
                                                    radius: 0
                                                    color: nodeCard.isBookmarked
                                                           ? Qt.rgba(theme.amber.r, theme.amber.g, theme.amber.b, theme.lightMode ? 0.16 : 0.26)
                                                           : (pinMa.containsMouse ? theme.hoverFill : root.cellCol)
                                                    border.width: 1
                                                    border.color: nodeCard.isBookmarked ? theme.amber : root.borderCol
                                                    Text {
                                                        id: pinTxt
                                                        anchors.centerIn: parent
                                                        text: nodeCard.isBookmarked ? "PINNED" : "PIN"
                                                        font.family: "monospace"; font.pixelSize: 7; font.bold: nodeCard.isBookmarked
                                                        color: nodeCard.isBookmarked ? theme.amber : theme.textMuted
                                                    }
                                                    MouseArea {
                                                        id: pinMa
                                                        anchors.fill: parent
                                                        hoverEnabled: true
                                                        cursorShape: Qt.PointingHandCursor
                                                        onClicked: engine.toggleLoomBookmark(root.sessionId, nodeCard.nid)
                                                    }
                                                }

                                                // PPL Badge (crimson if > 50)
                                                Rectangle {
                                                    visible: nodeCard.pplVal > 0
                                                    height: 15
                                                    width: pplTxt.implicitWidth + 6
                                                    radius: 0
                                                    color: nodeCard.pplCollapsed
                                                           ? Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, 0.16)
                                                           : root.cellCol
                                                    border.width: 1
                                                    border.color: nodeCard.pplCollapsed ? theme.crimson : root.borderCol
                                                    Text {
                                                        id: pplTxt
                                                        anchors.centerIn: parent
                                                        text: "PPL " + nodeCard.pplVal.toFixed(1)
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: nodeCard.pplCollapsed
                                                        color: nodeCard.pplCollapsed ? theme.crimson : theme.textMuted
                                                    }
                                                }

                                                // Causal Ratio Badge
                                                Rectangle {
                                                    visible: nodeCard.showCausalBadge
                                                    height: 15
                                                    width: crTxt.implicitWidth + 6
                                                    radius: 0
                                                    color: nodeCard.clearsCtrl
                                                           ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.16)
                                                           : root.cellCol
                                                    border.width: 1
                                                    border.color: nodeCard.clearsCtrl ? theme.emerald : root.borderCol
                                                    Text {
                                                        id: crTxt
                                                        anchors.centerIn: parent
                                                        text: nodeCard.causalRatio.toFixed(1) + "×"
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                        color: nodeCard.clearsCtrl ? theme.emerald : theme.textMuted
                                                    }
                                                }

                                                Item { Layout.fillWidth: true }

                                                // Prune button (non-root only)
                                                Rectangle {
                                                    visible: !nodeCard.isRoot
                                                    width: 15; height: 15; radius: 0
                                                    color: pruneMa.containsMouse ? Qt.rgba(theme.crimson.r, theme.crimson.g, theme.crimson.b, 0.18) : "transparent"
                                                    Text {
                                                        anchors.centerIn: parent
                                                        text: "×"
                                                        font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                        color: pruneMa.containsMouse ? theme.crimson : theme.textMuted
                                                    }
                                                    MouseArea {
                                                        id: pruneMa
                                                        anchors.fill: parent
                                                        hoverEnabled: true
                                                        cursorShape: Qt.PointingHandCursor
                                                        onClicked: engine.pruneLoomNode(root.sessionId, nodeCard.nid)
                                                    }
                                                }
                                            }

                                            // Subtitle (USER follow-up / INJECT / intervention_label)
                                            Text {
                                                Layout.fillWidth: true
                                                text: root.nodeSubtitle(nodeCard.nd)
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                color: nodeCard.isCtrl ? "#94A3B8" : nodeCard.oCol
                                                elide: Text.ElideRight
                                            }

                                            // 2-line elided text continuation preview
                                            Text {
                                                Layout.fillWidth: true
                                                Layout.fillHeight: true
                                                text: String(nodeCard.nd.text || nodeCard.nd.prompt_prefix || "").trim()
                                                font.family: "monospace"; font.pixelSize: 9
                                                color: nodeCard.isCtrl ? "#CBD5E1" : theme.textPrimary
                                                wrapMode: Text.WordWrap
                                                maximumLineCount: 2
                                                elide: Text.ElideRight
                                                lineHeight: 1.15
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Calm Empty State when no session loaded (or empty bookmark filter)
                        Column {
                            anchors.centerIn: parent
                            spacing: 5
                            visible: !root.hasActiveSession || (root.bookmarksOnly && root.dagVisibleNodes.length === 0)
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: !root.hasActiveSession
                                      ? qsTr("INTERACTIVE ACTIVATION-GUIDED LOOM · READY")
                                      : qsTr("NO BOOKMARKED BRANCHES")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: root.secondaryCol
                            }
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: !root.hasActiveSession
                                      ? qsTr("Enter a prompt above and click SEED LOOM to branch follow-ups, multi-sample rollouts,\ninjections, and controlled counterfactual interventions. Alt+Arrows navigate the tree.")
                                      : qsTr("Click PIN on any DAG node card to bookmark key branches, or turn off BOOKMARKS filter.")
                                horizontalAlignment: Text.AlignHCenter
                                font.family: "monospace"; font.pixelSize: 9
                                color: theme.textMuted
                            }
                        }
                    }
                }

                // Horizontal Pane Divider
                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                // ───────────────────────────────────────────────────────────────────────────────
                // TIER 2 (~26% height): CLICKABLE NODE OUTPUT & LINEAGE TRANSCRIPT BOX
                // ───────────────────────────────────────────────────────────────────────────────
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: false
                    Layout.preferredHeight: Math.max(140, Math.round(Math.max(400, root.height - 46) * 0.24))
                    Layout.minimumHeight: 132
                    spacing: 0

                    // Output Transcript Header
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 6

                            Text {
                                text: qsTr("OUTPUT TRANSCRIPT")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textPrimary
                            }

                            Rectangle {
                                visible: root.hasActiveSession
                                height: 16; width: outNodeBadge.implicitWidth + 10; radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: root.opColor(root.selectedNode.op)
                                Text {
                                    id: outNodeBadge; anchors.centerIn: parent
                                    text: String(root.selectedNode.node_id || "") + " · " + root.opShortTag(root.selectedNode.op)
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.opColor(root.selectedNode.op)
                                }
                            }

                            // ACTIVE NODE | FULL LINEAGE toggle
                            Row {
                                spacing: 2
                                Layout.alignment: Qt.AlignVCenter
                                LoomPill {
                                    objectName: "loomViewActiveNode"
                                    implicitHeight: 19; height: 19
                                    text: qsTr("ACTIVE NODE")
                                    active: !root.fullLineageView
                                    activeColor: root.accentCol
                                    onClicked: root.fullLineageView = false
                                }
                                LoomPill {
                                    objectName: "loomViewFullLineage"
                                    implicitHeight: 19; height: 19
                                    text: qsTr("FULL LINEAGE")
                                    active: root.fullLineageView
                                    activeColor: "#818CF8"
                                    onClicked: root.fullLineageView = true
                                }
                            }

                            // SHOW SPECIALS toggle (hides <|im_start|>...<think></think> by default)
                            LoomPill {
                                objectName: "loomToggleSpecials"
                                implicitHeight: 19; height: 19
                                text: qsTr("SHOW SPECIALS")
                                active: root.showSpecialTokens
                                activeColor: "#F59E0B"
                                tip: qsTr("Show chat template boilerplate tokens (<|im_start|>, <|im_end|>, <think>, </think>)")
                                onClicked: root.showSpecialTokens = !root.showSpecialTokens
                            }

                            // COPY Full Lineage button
                            LoomPill {
                                objectName: "loomCopyLineage"
                                visible: root.hasActiveSession
                                implicitHeight: 19; height: 19
                                text: qsTr("COPY")
                                activeColor: "#34D399"
                                tip: qsTr("Copy complete root-to-node lineage transcript to clipboard")
                                onClicked: root.copyFullLineage()
                            }

                            // MOVE TO AUTOBRANE button (exports single root -> selectedNode chain to Autobrane 3D flight)
                            LoomPill {
                                objectName: "loomMoveToAutobrane"
                                visible: root.hasActiveSession
                                implicitHeight: 19; height: 19
                                text: engine.loomAutobraneBusy
                                      ? qsTr("MOVING…")
                                      : qsTr("MOVE TO AUTOBRANE →")
                                active: true
                                activeColor: root.accentCol
                                pillEnabled: root.hasActiveSession && root.selectedNodeId.length > 0 && !engine.loomAutobraneBusy
                                tip: qsTr("Move the entire single DAG chain (%1) into the Autobrane 3D flight viewer to watch how it evolved across cortical depth")
                                     .arg(root.lineageSummaryText.length > 0 ? root.lineageSummaryText : root.selectedNodeId)
                                onClicked: engine.exportLoomChainToAutobrane(root.sessionId, root.selectedNodeId)
                            }

                            // THOUGHT CHAIN launch (sends selected branch text to Lens Lab Thought Chain causal graph)
                            LoomPill {
                                objectName: "loomLaunchThoughtChain"
                                visible: root.hasActiveSession
                                implicitHeight: 19; height: 19
                                text: qsTr("THOUGHT CHAIN")
                                active: false
                                activeColor: "#38BDF8"
                                pillEnabled: root.hasActiveSession && root.buildCausalLensText().length > 0
                                tip: qsTr("Trace the concept-to-concept causal Thought Chain (with ξ atoms & 3D Brane arcs) for this branch in Lens Lab")
                                onClicked: {
                                    var t = root.buildCausalLensText()
                                    if (t.length > 0) root.launchThoughtChainRequested(t)
                                }
                            }

                            // RACE @t launch (sends selected bifurcation token + rivals to Lens Lab Logit Race)
                            LoomPill {
                                objectName: "loomLaunchLogitRace"
                                visible: root.hasActiveSession && root.selectedTokenPos >= 0
                                implicitHeight: 19; height: 19
                                text: qsTr("RACE @t%1").arg(root.selectedTokenPos)
                                active: Boolean(root.selectedTokenData && root.selectedTokenData.is_bifurcation)
                                activeColor: "#F59E0B"
                                pillEnabled: root.hasActiveSession && root.selectedTokenPos >= 0 && root.buildCausalLensText().length > 0
                                tip: qsTr("Open Logit Race in Lens Lab to see which layers and 256D Brane vs OOB components decided token @t%1 vs its rivals")
                                     .arg(root.selectedTokenPos)
                                onClicked: {
                                    var r = root.buildRacePrefixAndPos()
                                    if (r.prompt.length > 0) {
                                        root.launchLogitRaceRequested(r.prompt, r.pos, root.buildRaceCandidateIds())
                                    }
                                }
                            }

                            Item { Layout.fillWidth: true }

                            // Live click-to-jump / armed fork indicator
                            Text {
                                visible: root.hasActiveSession
                                text: root.selectedTokenPos >= 0
                                      ? qsTr("Click any word to jump ribbon · @t%1 \"%2\"%3")
                                            .arg(root.selectedTokenPos)
                                            .arg(root.formatTranscriptToken(root.selectedTokenData.token_text || ""))
                                            .arg(root.sliceAtSelectedToken ? " [SLICE ARMED]" : "")
                                      : qsTr("Click any word to jump ribbon & arm fork point")
                                font.family: "monospace"; font.pixelSize: 8
                                font.bold: root.sliceAtSelectedToken
                                color: root.sliceAtSelectedToken ? theme.amber : theme.textMuted
                                elide: Text.ElideRight
                                Layout.maximumWidth: 240
                            }
                        }
                    }

                    // Scrollable Transcript Content
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: root.groundCol
                        clip: true

                        Flickable {
                            id: transcriptFlick
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            anchors.topMargin: 6
                            anchors.bottomMargin: 6
                            contentWidth: width
                            contentHeight: transcriptCol.implicitHeight
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds

                            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                            ColumnLayout {
                                id: transcriptCol
                                width: transcriptFlick.width - 10
                                spacing: 6

                                // Ancestor Turns (shown in FULL LINEAGE mode — clickable to jump!)
                                Repeater {
                                    model: root.fullLineageView ? root.lineageAncestors : []
                                    delegate: Rectangle {
                                        required property var modelData
                                        readonly property string aid: String(modelData.node_id || "")
                                        readonly property color aCol: root.opColor(modelData.op)
                                        readonly property string aUser: String(modelData.user_turn || "").trim()
                                        readonly property string aText: String(modelData.text || modelData.prompt_prefix || "").trim()

                                        Layout.fillWidth: true
                                        implicitHeight: ancCol.implicitHeight + 10
                                        radius: 0
                                        color: ancMa.containsMouse ? Qt.rgba(1, 1, 1, 0.06) : root.panelCol
                                        border.width: 1
                                        border.color: ancMa.containsMouse ? aCol : root.borderCol

                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            width: 2; color: aCol
                                        }

                                        ColumnLayout {
                                            id: ancCol
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                            anchors.leftMargin: 8; anchors.rightMargin: 6; anchors.topMargin: 4
                                            spacing: 2

                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 6
                                                Text {
                                                    text: aid + " · " + root.opShortTag(modelData.op)
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: aCol
                                                }
                                                Text {
                                                    Layout.fillWidth: true
                                                    text: String(modelData.intervention_label || "")
                                                    font.family: "monospace"; font.pixelSize: 8
                                                    color: theme.textMuted
                                                    elide: Text.ElideRight
                                                }
                                                Text {
                                                    text: qsTr("JUMP")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: root.secondaryCol
                                                }
                                            }
                                            Text {
                                                visible: aUser.length > 0
                                                Layout.fillWidth: true
                                                text: "USER: " + aUser
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                color: "#A5B4FC"
                                                wrapMode: Text.WordWrap
                                            }
                                            Text {
                                                visible: aText.length > 0
                                                Layout.fillWidth: true
                                                text: aText
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: theme.textMuted
                                                wrapMode: Text.WordWrap
                                                lineHeight: 1.2
                                            }
                                        }

                                        MouseArea {
                                            id: ancMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: root.selectNode(aid)
                                        }
                                    }
                                }

                                // User Follow-Up context banner (if active node is a follow_up turn)
                                Rectangle {
                                    visible: root.hasActiveSession && root.selectedNodeUserTurn.length > 0
                                    Layout.fillWidth: true
                                    implicitHeight: utRow.implicitHeight + 8
                                    radius: 0
                                    color: Qt.rgba(0.51, 0.55, 0.97, 0.12)
                                    border.width: 1
                                    border.color: root.accentCol
                                    RowLayout {
                                        id: utRow
                                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                        anchors.margins: 4; spacing: 6
                                        Text {
                                            text: "USER"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: root.accentCol
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: root.selectedNodeUserTurn
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: theme.textPrimary
                                            wrapMode: Text.WordWrap
                                        }
                                    }
                                }

                                // Injected / Edited context banner (if active node has injected_text)
                                Rectangle {
                                    visible: root.hasActiveSession && root.selectedNodeInjectedText.length > 0
                                    Layout.fillWidth: true
                                    implicitHeight: injRow.implicitHeight + 8
                                    radius: 0
                                    color: Qt.rgba(0.75, 0.52, 0.99, 0.12)
                                    border.width: 1
                                    border.color: root.accentCol
                                    RowLayout {
                                        id: injRow
                                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                        anchors.margins: 4; spacing: 6
                                        Text {
                                            text: String(root.selectedNode.op || "") === "edit" ? "REWRITE" : "INJECTED"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: root.accentCol
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: root.selectedNodeInjectedText
                                            font.family: "monospace"; font.pixelSize: 10
                                            color: theme.textPrimary
                                            wrapMode: Text.WordWrap
                                        }
                                    }
                                }

                                // Collapsible THINKING / REASONING Banner (never cuts off emitted tokens!)
                                Rectangle {
                                    visible: root.hasActiveSession && root.selectedNodeReasoning.length > 0
                                    Layout.fillWidth: true
                                    implicitHeight: reasonCol.implicitHeight + 8
                                    radius: 0
                                    color: Qt.rgba(0.58, 0.64, 0.72, 0.10)
                                    border.width: 1
                                    border.color: root.borderCol

                                    ColumnLayout {
                                        id: reasonCol
                                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                        anchors.margins: 4; spacing: 4

                                        Item {
                                            Layout.fillWidth: true
                                            Layout.preferredHeight: 16
                                            RowLayout {
                                                anchors.fill: parent
                                                spacing: 6
                                                Text {
                                                    text: qsTr("REASONING (%1 chars)").arg(root.selectedNodeReasoning.length)
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: theme.textMuted
                                                }
                                                Item { Layout.fillWidth: true }
                                                Text {
                                                    text: root.reasoningExpanded ? qsTr("HIDE") : qsTr("EXPAND")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: root.secondaryCol
                                                }
                                            }
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: root.reasoningExpanded = !root.reasoningExpanded
                                            }
                                        }
                                        Text {
                                            visible: root.reasoningExpanded
                                            Layout.fillWidth: true
                                            text: root.selectedNodeReasoning
                                            font.family: "monospace"; font.pixelSize: 9; font.italic: true
                                            color: theme.textMuted
                                            wrapMode: Text.WordWrap
                                            lineHeight: 1.22
                                        }
                                    }
                                }

                                // Active Node Clickable Word / Token Flow (clicks jump & center Ribbon!)
                                Flow {
                                    id: clickableTokenFlow
                                    visible: root.hasActiveSession && root.visibleTranscriptTokens.length > 0
                                    Layout.fillWidth: true
                                    spacing: 2

                                    Repeater {
                                        model: root.visibleTranscriptTokens
                                        delegate: Rectangle {
                                            id: tokChip
                                            objectName: "transcriptTok_" + modelData.pos
                                            required property var modelData
                                            readonly property bool isSel: root.selectedTokenPos === modelData.pos
                                            readonly property bool isEmit: Boolean(modelData.isEmitted)
                                            readonly property bool isBif: Boolean(modelData.isBif)

                                            height: 22
                                            width: tokChipTxt.implicitWidth + 8
                                            radius: 0
                                            color: isSel
                                                   ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.34)
                                                   : (tokMa.containsMouse
                                                      ? Qt.rgba(1, 1, 1, 0.10)
                                                      : (isEmit ? Qt.rgba(1, 1, 1, 0.03) : "transparent"))
                                            border.width: isSel ? 1 : (tokMa.containsMouse ? 1 : 0)
                                            border.color: isSel ? root.accentCol : root.secondaryCol

                                            // Subtle amber bottom hairline on bifurcation tokens
                                            Rectangle {
                                                visible: tokChip.isBif && !tokChip.isSel
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                                                anchors.leftMargin: 2; anchors.rightMargin: 2
                                                height: 2; radius: 0
                                                color: theme.amber
                                            }

                                            Text {
                                                id: tokChipTxt
                                                anchors.centerIn: parent
                                                text: tokChip.modelData.display
                                                font.family: "monospace"
                                                font.pixelSize: 11
                                                font.bold: tokChip.isSel || (tokChip.isEmit && tokChip.isBif)
                                                color: tokChip.isSel
                                                       ? "#FFFFFF"
                                                       : (tokChip.modelData.isSpecial
                                                          ? "#F59E0B"
                                                          : (tokChip.isEmit ? theme.textPrimary : "#94A3B8"))
                                            }

                                            MouseArea {
                                                id: tokMa
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: root.selectTokenAndCenterRibbon(tokChip.modelData.pos)
                                            }

                                            ToolTip.visible: tokMa.containsMouse
                                            ToolTip.delay: 280
                                            ToolTip.text: qsTr("@t%1 · P=%2% · H=%3 · Click to center ribbon & arm fork point")
                                                .arg(tokChip.modelData.pos)
                                                .arg((tokChip.modelData.prob * 100).toFixed(1))
                                                .arg(tokChip.modelData.entropy.toFixed(2))
                                        }
                                    }
                                }

                                // Emitted continuation tail (if node text extends past ribbon window)
                                Rectangle {
                                    visible: root.hasActiveSession && root.unribbonedEmittedTail.length > 0
                                    Layout.fillWidth: true
                                    implicitHeight: tailCol.implicitHeight + 10
                                    radius: 0
                                    color: root.panelCol
                                    border.width: 1
                                    border.color: root.borderCol

                                    ColumnLayout {
                                        id: tailCol
                                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                        anchors.margins: 5; spacing: 2
                                        Text {
                                            text: qsTr("EMITTED OUTPUT")
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: root.opColor(root.selectedNode.op)
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: root.unribbonedEmittedTail
                                            font.family: "monospace"; font.pixelSize: 11
                                            color: theme.textPrimary
                                            wrapMode: Text.WordWrap
                                            lineHeight: 1.24
                                        }
                                    }
                                }

                                // Fallback plain text when activeRibbon is empty (e.g. manual rewrite / unanalyzed node)
                                Text {
                                    visible: root.hasActiveSession && root.visibleTranscriptTokens.length === 0
                                    Layout.fillWidth: true
                                    text: String(root.selectedNode.text || root.selectedNode.prompt_prefix || qsTr("(Empty node output)")).trim()
                                    font.family: "monospace"; font.pixelSize: 11
                                    color: theme.textPrimary
                                    wrapMode: Text.WordWrap
                                    lineHeight: 1.26
                                }

                                // Empty state notice
                                Text {
                                    visible: !root.hasActiveSession
                                    Layout.fillWidth: true
                                    Layout.topMargin: 28
                                    horizontalAlignment: Text.AlignHCenter
                                    text: qsTr("Full node output and lineage transcript will appear here. Click any word to jump the activation ribbon and arm a fork slice.")
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: theme.textMuted
                                    wrapMode: Text.WordWrap
                                }
                            }
                        }
                    }
                }

                // Horizontal Pane Divider
                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                // ───────────────────────────────────────────────────────────────────────────────
                // TIER 3 (~40% height): SPARSE STRATIFIED ACTIVATION RIBBON (LANES 0-4)
                // ───────────────────────────────────────────────────────────────────────────────
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 215
                    spacing: 0

                    // Ribbon Header
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 7

                            Text {
                                text: "RIBBON"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; font.letterSpacing: 0.8
                                color: theme.textPrimary
                            }

                            Rectangle {
                                visible: root.hasActiveSession
                                height: 16; width: selNodeLbl.implicitWidth + 10; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.opColor(root.selectedNode.op)
                                Text {
                                    id: selNodeLbl; anchors.centerIn: parent
                                    text: String(root.selectedNode.node_id || "") + " · " + root.nodeSubtitle(root.selectedNode)
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.opColor(root.selectedNode.op)
                                    elide: Text.ElideRight
                                    width: Math.min(implicitWidth, 240)
                                }
                            }

                            Rectangle {
                                visible: root.activeRibbon.length > 0
                                height: 16; width: tokCntLbl.implicitWidth + 10; radius: 0
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text {
                                    id: tokCntLbl; anchors.centerIn: parent
                                    text: qsTr("%1 TOK").arg(root.activeRibbon.length)
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                            }

                            Rectangle {
                                visible: root.bifurcationCount > 0
                                height: 16; width: bifCntLbl.implicitWidth + 10; radius: 0
                                color: Qt.rgba(0.96, 0.62, 0.04, 0.18)
                                border.width: 1; border.color: theme.amber
                                Text {
                                    id: bifCntLbl; anchors.centerIn: parent
                                    text: qsTr("◆ %1 BIFURCATIONS").arg(root.bifurcationCount)
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: theme.amber
                                }
                            }

                            Item { Layout.fillWidth: true }

                            Text {
                                text: qsTr("Click column to slice · Click chip to stage causal fork")
                                font.family: "monospace"; font.pixelSize: 8
                                color: theme.textMuted
                            }
                        }
                    }

                    // Ribbon Matrix: Fixed Left Rail + Horizontally Scrollable Token Columns
                    Rectangle {
                        id: ribbonBody
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: root.groundCol
                        clip: true

                        readonly property real laneScale: Math.min(1.12, Math.max(0.72, (height - 14) / 282.0))
                        readonly property int lane4H: Math.round(36 * laneScale)
                        readonly property int lane3H: Math.round(66 * laneScale)
                        readonly property int lane2H: Math.round(66 * laneScale)
                        readonly property int lane1H: Math.round(58 * laneScale)
                        readonly property int lane0H: Math.round(50 * laneScale)
                        readonly property int totalLanesH: lane4H + lane3H + lane2H + lane1H + lane0H + 4
                        readonly property int chipTallH: Math.min(29, Math.max(22, Math.floor((lane3H - 7) / 2)))
                        readonly property int chipRivalH: Math.min(24, Math.max(19, Math.floor((lane1H - 7) / 2)))
                        readonly property int colWidth: 92

                        RowLayout {
                            anchors.fill: parent
                            spacing: 0

                            // ── FIXED LEFT LANE-HEADER RAIL (112px) ─────────────────────────────
                            Rectangle {
                                Layout.preferredWidth: 112
                                Layout.fillHeight: true
                                color: root.panelCol
                                Rectangle {
                                    anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right
                                    width: 1; color: root.borderCol
                                }

                                Column {
                                    anchors.left: parent.left
                                    anchors.right: parent.right
                                    anchors.rightMargin: 1
                                    y: Math.max(3, Math.floor((parent.height - ribbonBody.totalLanesH - 10) * 0.5))
                                    spacing: 0

                                    // Lane 4 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane4H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 8
                                            spacing: 1
                                            Text { text: "L4 · EPISTEMIC"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.textMuted }
                                            Text { text: "R^H SPLIT · OOB"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 3 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane3H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 8
                                            spacing: 1
                                            Text { text: "L3 · LATENT / ξ"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentCol }
                                            Text { text: "S−R · VER · ξ-XENO"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 2 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane2H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 8
                                            spacing: 1
                                            Text { text: "L2 · VETOED"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#FB7185" }
                                            Text { text: root.hasRsLens ? "R-LENS −Δ" : "BRANE −Δ"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 1 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane1H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 8
                                            spacing: 1
                                            Text { text: "L1 · RIVALS"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.cyan }
                                            Text { text: "LM HEAD PROB"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 0 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane0H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 8
                                            spacing: 1
                                            Text { text: "L0 · EMITTED"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol }
                                            Text { text: "TOKEN · H(p_t)"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                }
                            }

                            // ── HORIZONTALLY SCROLLABLE TOKEN COLUMNS ───────────────────────────
                            Item {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                clip: true

                                ListView {
                                    id: ribbonList
                                    objectName: "loomRibbonList"
                                    anchors.fill: parent
                                    orientation: ListView.Horizontal
                                    spacing: 0
                                    clip: true
                                    boundsBehavior: Flickable.StopAtBounds
                                    model: root.activeRibbon

                                    ScrollBar.horizontal: ScrollBar {
                                        policy: ScrollBar.AsNeeded
                                        height: 10
                                    }

                                    delegate: Item {
                                        id: tokCol
                                        required property var modelData
                                        required property int index

                                        readonly property int tokPos: Number(modelData.pos !== undefined ? modelData.pos : index)
                                        readonly property bool isColSelected: root.selectedTokenPos === tokPos
                                        readonly property bool isBif: Boolean(modelData.is_bifurcation)
                                        readonly property real entVal: Number(modelData.entropy || 0)
                                        readonly property real probVal: Number(modelData.prob || 0)
                                        readonly property real verbalS: Math.max(0, Number(modelData.verbal_share || 0))
                                        readonly property real sinkS: Math.max(0, Number(modelData.sink_share || 0))
                                        readonly property real knownS: Math.max(0, Number(modelData.known_atom_share || 0))
                                        readonly property real unexpS: Math.max(0, Number(modelData.unexplained_share || 0))
                                        readonly property real shareSum: Math.max(0.0001, verbalS + sinkS + knownS + unexpS)
                                        readonly property real oobVal: Number(modelData.out_of_brane_ratio || 0)
                                        readonly property var rivals: modelData.surface_rivals || []
                                        readonly property var vetoed: modelData.vetoed_items || []
                                        readonly property var latent: modelData.latent_items || []

                                        width: ribbonBody.colWidth
                                        height: ribbonList.height

                                        // Column selection / bifurcation highlight
                                        Rectangle {
                                            anchors.fill: parent
                                            color: tokCol.isColSelected
                                                   ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.10)
                                                   : (tokCol.isBif ? Qt.rgba(0.96, 0.62, 0.04, 0.03) : "transparent")
                                        }
                                        Rectangle {
                                            anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right
                                            width: 1; color: root.borderCol; opacity: 0.32
                                        }

                                        // Background column click selector
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                root.selectedTokenPos = tokCol.tokPos
                                                root.sliceAtSelectedToken = true
                                                if (root.selectedChip && Number(root.selectedChip.pos) !== tokCol.tokPos)
                                                    root.selectedChip = null
                                            }
                                        }

                                        Column {
                                            anchors.left: parent.left
                                            anchors.right: parent.right
                                            y: Math.max(3, Math.floor((parent.height - ribbonBody.totalLanesH - 10) * 0.5))
                                            spacing: 0

                                            // ── LANE 4: EPISTEMIC BAR + OOB % ──────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane4H
                                                Column {
                                                    anchors.centerIn: parent
                                                    width: parent.width - 10
                                                    spacing: 3
                                                    Rectangle {
                                                        width: parent.width; height: 8; radius: 0
                                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                                        clip: true
                                                        Row {
                                                            anchors.fill: parent; anchors.margins: 1
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.verbalS / tokCol.shareSum); color: theme.cyan }
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.sinkS / tokCol.shareSum); color: theme.textMuted }
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.knownS / tokCol.shareSum); color: theme.emerald }
                                                            Rectangle {
                                                                height: parent.height
                                                                width: Math.max(0, parent.width - parent.width * ((tokCol.verbalS + tokCol.sinkS + tokCol.knownS) / tokCol.shareSum))
                                                                color: theme.amber
                                                            }
                                                        }
                                                    }
                                                    Text {
                                                        anchors.horizontalCenter: parent.horizontalCenter
                                                        text: tokCol.oobVal >= 0 ? ("OOB " + Math.round(tokCol.oobVal * 100) + "%") : "OOB —"
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: tokCol.oobVal >= 0.5
                                                        color: tokCol.oobVal >= 0 ? root.oobColor(tokCol.oobVal) : theme.textMuted
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 3: LATENT / ξ CHIPS ───────────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane3H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 2
                                                    visible: tokCol.latent.length > 0
                                                    Repeater {
                                                        model: tokCol.latent.slice(0, 2)
                                                        delegate: Rectangle {
                                                            id: latChip
                                                            required property var modelData
                                                            readonly property color cCol: root.latentChipColor(modelData.source)
                                                            readonly property bool chipSel: Boolean(
                                                                root.selectedChip &&
                                                                root.selectedChip.lane === 3 &&
                                                                root.selectedChip.pos === tokCol.tokPos &&
                                                                String(root.selectedChip.item.label || "") === String(modelData.label || ""))
                                                            width: parent.width
                                                            height: ribbonBody.chipTallH
                                                            radius: 0
                                                            color: chipSel
                                                                   ? Qt.rgba(cCol.r, cCol.g, cCol.b, 0.34)
                                                                   : Qt.rgba(cCol.r, cCol.g, cCol.b, 0.16)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? "#FFFFFF" : cCol

                                                            Column {
                                                                anchors.verticalCenter: parent.verticalCenter
                                                                anchors.left: parent.left; anchors.right: parent.right
                                                                anchors.leftMargin: 4; anchors.rightMargin: 4
                                                                spacing: 0
                                                                RowLayout {
                                                                    width: parent.width; spacing: 2
                                                                    Text {
                                                                        text: root.latentSourceTag(latChip.modelData.source)
                                                                        font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                                        color: latChip.cCol
                                                                    }
                                                                    Item { Layout.fillWidth: true }
                                                                    Text {
                                                                        text: Number(latChip.modelData.score || 0).toFixed(2)
                                                                        font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted
                                                                    }
                                                                }
                                                                Text {
                                                                    width: parent.width
                                                                    text: root.formatTokenDisplay(latChip.modelData.label || "")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: theme.textPrimary
                                                                    elide: Text.ElideRight
                                                                }
                                                            }
                                                            MouseArea {
                                                                anchors.fill: parent
                                                                cursorShape: Qt.PointingHandCursor
                                                                onClicked: {
                                                                    root.selectedTokenPos = tokCol.tokPos
                                                                    root.sliceAtSelectedToken = true
                                                                    root.selectedChip = { lane: 3, pos: tokCol.tokPos, item: latChip.modelData }
                                                                    customTargetField.text = ""
                                                                    root.sidebarTab = 1
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 2: VETOED CHIPS ───────────────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane2H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 2
                                                    visible: tokCol.vetoed.length > 0
                                                    Repeater {
                                                        model: tokCol.vetoed.slice(0, 2)
                                                        delegate: Rectangle {
                                                            id: vetoChip
                                                            required property var modelData
                                                            readonly property color cCol: root.vetoChipColor(modelData.source)
                                                            readonly property bool chipSel: Boolean(
                                                                root.selectedChip &&
                                                                root.selectedChip.lane === 2 &&
                                                                root.selectedChip.pos === tokCol.tokPos &&
                                                                String(root.selectedChip.item.label || "") === String(modelData.label || ""))
                                                            width: parent.width
                                                            height: ribbonBody.chipTallH
                                                            radius: 0
                                                            color: chipSel
                                                                   ? Qt.rgba(cCol.r, cCol.g, cCol.b, 0.34)
                                                                   : Qt.rgba(cCol.r, cCol.g, cCol.b, 0.16)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? "#FFFFFF" : cCol

                                                            Column {
                                                                anchors.verticalCenter: parent.verticalCenter
                                                                anchors.left: parent.left; anchors.right: parent.right
                                                                anchors.leftMargin: 4; anchors.rightMargin: 4
                                                                spacing: 0
                                                                RowLayout {
                                                                    width: parent.width; spacing: 2
                                                                    Text {
                                                                        text: "−Δ" + Math.abs(Number(vetoChip.modelData.score || 0)).toFixed(2)
                                                                        font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                                        color: vetoChip.cCol
                                                                    }
                                                                    Item { Layout.fillWidth: true }
                                                                    Text {
                                                                        visible: Number(vetoChip.modelData.peak_layer || 0) > 0
                                                                        text: "L" + Number(vetoChip.modelData.peak_layer || 0)
                                                                        font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted
                                                                    }
                                                                }
                                                                Text {
                                                                    width: parent.width
                                                                    text: root.formatTokenDisplay(vetoChip.modelData.label || "")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: theme.textPrimary
                                                                    elide: Text.ElideRight
                                                                }
                                                            }
                                                            MouseArea {
                                                                anchors.fill: parent
                                                                cursorShape: Qt.PointingHandCursor
                                                                onClicked: {
                                                                    root.selectedTokenPos = tokCol.tokPos
                                                                    root.sliceAtSelectedToken = true
                                                                    root.selectedChip = { lane: 2, pos: tokCol.tokPos, item: vetoChip.modelData }
                                                                    customTargetField.text = ""
                                                                    root.sidebarTab = 1
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 1: SURFACE RIVALS ─────────────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane1H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 2
                                                    visible: tokCol.rivals.length > 0
                                                    Repeater {
                                                        model: tokCol.rivals.slice(0, 2)
                                                        delegate: Rectangle {
                                                            id: rivalChip
                                                            required property var modelData
                                                            readonly property bool chipSel: Boolean(
                                                                root.selectedChip &&
                                                                root.selectedChip.lane === 1 &&
                                                                root.selectedChip.pos === tokCol.tokPos &&
                                                                String(root.selectedChip.item.label || "") === String(modelData.label || ""))
                                                            width: parent.width
                                                            height: ribbonBody.chipRivalH
                                                            radius: 0
                                                            color: chipSel
                                                                   ? Qt.rgba(0.22, 0.74, 0.97, 0.34)
                                                                   : Qt.rgba(0.22, 0.74, 0.97, 0.15)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? theme.textPrimary : theme.cyan

                                                            RowLayout {
                                                                anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 4
                                                                spacing: 2
                                                                Text {
                                                                    Layout.fillWidth: true
                                                                    text: root.formatTokenDisplay(rivalChip.modelData.label || "")
                                                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                                    color: theme.textPrimary
                                                                    elide: Text.ElideRight
                                                                }
                                                                Text {
                                                                    text: Math.round(Number(rivalChip.modelData.score || 0) * 100) + "%"
                                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                                    color: theme.cyan
                                                                }
                                                            }
                                                            MouseArea {
                                                                anchors.fill: parent
                                                                cursorShape: Qt.PointingHandCursor
                                                                onClicked: {
                                                                    root.selectedTokenPos = tokCol.tokPos
                                                                    root.sliceAtSelectedToken = true
                                                                    root.selectedChip = { lane: 1, pos: tokCol.tokPos, item: rivalChip.modelData }
                                                                    customTargetField.text = ""
                                                                    root.sidebarTab = 1
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 0: EMITTED TOKEN PILL ─────────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane0H
                                                Rectangle {
                                                    readonly property real entNorm: Math.min(1.0, Math.max(0.0, tokCol.entVal / 3.5))
                                                    anchors.fill: parent
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    anchors.topMargin: 3; anchors.bottomMargin: 3
                                                    radius: 0
                                                    color: tokCol.isColSelected
                                                           ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, theme.lightMode ? 0.20 : 0.28)
                                                           : (theme.lightMode
                                                              ? Qt.rgba(0.90 - entNorm * 0.04, 0.89 - entNorm * 0.08, 0.86 - entNorm * 0.14, 1.0)
                                                              : Qt.rgba(0.08 + entNorm * 0.20, 0.07 + entNorm * 0.09, 0.12 - entNorm * 0.04, 0.96))
                                                    border.width: tokCol.isColSelected ? 2 : 1
                                                    border.color: tokCol.isColSelected
                                                                  ? root.accentCol
                                                                  : (tokCol.isBif ? theme.amber : root.borderCol)

                                                    Column {
                                                        anchors.fill: parent; anchors.margins: 3; spacing: 1
                                                        RowLayout {
                                                            width: parent.width; spacing: 2
                                                            Text {
                                                                text: "t" + tokCol.tokPos
                                                                font.family: "monospace"; font.pixelSize: 7
                                                                color: theme.textMuted
                                                            }
                                                            Text {
                                                                visible: tokCol.isBif
                                                                text: "◆"
                                                                font.family: "monospace"; font.pixelSize: 8
                                                                color: theme.amber
                                                            }
                                                            Item { Layout.fillWidth: true }
                                                            Text {
                                                                text: Math.round(tokCol.probVal * 100) + "%"
                                                                font.family: "monospace"; font.pixelSize: 7; font.bold: true
                                                                color: tokCol.isColSelected ? root.secondaryCol : theme.textMuted
                                                            }
                                                        }
                                                        Text {
                                                            width: parent.width
                                                            text: root.formatTokenDisplay(tokCol.modelData.token_text || "")
                                                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                            color: theme.textPrimary
                                                            elide: Text.ElideRight
                                                            horizontalAlignment: Text.AlignHCenter
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // Empty Ribbon Notice
                                Text {
                                    anchors.centerIn: parent
                                    visible: root.activeRibbon.length === 0
                                    text: root.hasActiveSession
                                          ? qsTr("Selected node has no analyzed token ribbon.")
                                          : qsTr("Stratified Lanes 0–4 will appear here once a Loom session is seeded.")
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: theme.textMuted
                                }
                            }
                        }
                    }
                }
            }

            // ═══════════════════════════════════════════════════════════════════════════════════
            // RIGHT-HAND SIDEBAR (2 CRISP TABS: LOOM BRANCH | CAUSAL & TELEMETRY)
            // ═══════════════════════════════════════════════════════════════════════════════════
            Rectangle {
                Layout.preferredWidth: Math.max(304, Math.min(410, Math.round(root.width * 0.28)))
                Layout.minimumWidth: 292
                Layout.fillHeight: true
                color: root.panelCol

                Rectangle {
                    anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left
                    width: 1; color: root.borderCol
                }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 1
                    spacing: 0

                    // ── TOP SEGMENTED TAB BAR ────────────────────────────────────────────────────
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 34
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 8
                            anchors.topMargin: 5; anchors.bottomMargin: 5
                            spacing: 5

                            // Tab 0: LOOM BRANCH
                            Rectangle {
                                objectName: "loomSidebarBranchTab"
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                radius: 0
                                color: root.sidebarTab === 0
                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.24)
                                       : (btMa.containsMouse ? Qt.rgba(1, 1, 1, 0.06) : root.cellCol)
                                border.width: 1
                                border.color: root.sidebarTab === 0 ? root.accentCol : root.borderCol
                                Text {
                                    anchors.centerIn: parent
                                    text: qsTr("LOOM BRANCH")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: root.sidebarTab === 0 ? theme.textPrimary : theme.textMuted
                                }
                                MouseArea {
                                    id: btMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.sidebarTab = 0
                                }
                            }

                            // Tab 1: CAUSAL & TELEMETRY
                            Rectangle {
                                objectName: "loomSidebarCausalTab"
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                radius: 0
                                color: root.sidebarTab === 1
                                       ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, theme.lightMode ? 0.14 : 0.22)
                                       : (ctMa.containsMouse ? theme.hoverFill : root.cellCol)
                                border.width: 1
                                border.color: root.sidebarTab === 1 ? theme.emerald : root.borderCol
                                Row {
                                    anchors.centerIn: parent
                                    spacing: 5
                                    Rectangle {
                                        visible: root.controlDiffPair !== null || root.selectedChip !== null
                                        width: 5; height: 5; radius: 0
                                        color: root.controlDiffPair !== null ? theme.emerald : theme.amber
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                    Text {
                                        text: qsTr("CAUSAL & TELEMETRY")
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: root.sidebarTab === 1 ? theme.emerald : theme.textMuted
                                    }
                                }
                                MouseArea {
                                    id: ctMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.sidebarTab = 1
                                }
                            }
                        }
                    }

                    // ── TAB 0: LOOM BRANCH COMPOSER ──────────────────────────────────────────────
                    ScrollView {
                        visible: root.sidebarTab === 0
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        contentWidth: availableWidth

                        ColumnLayout {
                            width: parent.width - 16
                            x: 8
                            y: 8
                            spacing: 8

                            // ── CARD 1: FOLLOW-UP USER QUESTION (CONTINUE) ───────────────────────
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: followCardCol.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: followUpField.activeFocus ? "#818CF8" : root.borderCol

                                ColumnLayout {
                                    id: followCardCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: "↳"
                                            font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                            color: theme.textPrimary
                                        }
                                        Text {
                                            text: root.selectedNodeId.length > 0 ? root.selectedNodeId : qsTr("Continue")
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted
                                        }
                                        Item { Layout.fillWidth: true }
                                    }

                                    // Multi-line Follow-Up Input
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 56
                                        radius: 0
                                        color: root.groundCol
                                        border.width: 1
                                        border.color: followUpField.activeFocus ? "#818CF8" : root.borderCol
                                        clip: true

                                        Flickable {
                                            anchors.fill: parent
                                            anchors.margins: 5
                                            contentWidth: width
                                            contentHeight: followUpField.contentHeight
                                            clip: true
                                            TextEdit {
                                                id: followUpField
                                                width: parent.width
                                                height: Math.max(parent.height, contentHeight)
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: theme.textPrimary
                                                selectionColor: "#818CF8"
                                                selectedTextColor: "white"
                                                wrapMode: TextEdit.Wrap
                                                selectByMouse: true
                                                Keys.onReturnPressed: function(ev) {
                                                    if (ev.modifiers & Qt.ControlModifier) {
                                                        root.submitFollowUp()
                                                        ev.accepted = true
                                                    } else {
                                                        ev.accepted = false
                                                    }
                                                }
                                            }
                                        }
                                        Text {
                                            anchors.fill: parent; anchors.margins: 6
                                            visible: followUpField.text.length === 0
                                            text: qsTr("Ask a follow-up question off this branch… (Ctrl+Enter)")
                                            font.family: "monospace"; font.pixelSize: 9
                                            color: theme.textMuted
                                            wrapMode: Text.WordWrap
                                        }
                                    }

                                    // Scrubbable TEMP float + MAX TOK pills
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 5
                                        Text { text: "TEMP"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted }
                                        ScrubFloatBox {
                                            id: branchTempBox
                                            objectName: "loomBranchTempBox"
                                            implicitWidth: 68
                                            implicitHeight: 22; height: 22
                                            value: root.branchTemperature
                                            minVal: 0.0; maxVal: 2.0; step: 0.01; decimals: 2
                                            accentColor: "#818CF8"
                                            onValueEdited: function(v) { root.branchTemperature = v }
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text { text: "MAX TOK"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted }
                                        ScrubFloatBox {
                                            id: branchTokBox
                                            objectName: "loomBranchTokBox"
                                            implicitWidth: 66
                                            implicitHeight: 22; height: 22
                                            value: root.branchMaxTokens
                                            minVal: 0; maxVal: 2048; step: 1; dragPerPx: 2.0; wheelStep: 16; decimals: 0
                                            zeroLabel: "UNL"
                                            accentColor: "#818CF8"
                                            tip: qsTr("Max tokens for follow-up & inject (0 = UNL unlimited until EOS; drag, scroll, or click to type)")
                                            onValueEdited: function(v) { root.branchMaxTokens = Math.round(v) }
                                        }
                                    }

                                    // SEND FOLLOW-UP button
                                    Rectangle {
                                        objectName: "loomSendFollowUpBtn"
                                        readonly property bool canSend: root.hasActiveSession && followUpField.text.trim().length > 0 && !engine.loomBusy
                                        Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 0
                                        color: canSend
                                               ? (fuMa.containsMouse ? theme.textPrimary : theme.invertedBg)
                                               : root.panelCol
                                        border.width: 1; border.color: canSend ? theme.invertedBg : root.borderCol
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 9; anchors.rightMargin: 9
                                            Text { text: qsTr("SEND FOLLOW-UP"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: parent.parent.canSend ? theme.invertedFg : theme.textMuted }
                                            Item { Layout.fillWidth: true }
                                            Text { text: "POST /continue"; font.family: "monospace"; font.pixelSize: 8; color: parent.parent.canSend ? theme.invertedFg : theme.textMuted; opacity: 0.72 }
                                        }
                                        MouseArea {
                                            id: fuMa; anchors.fill: parent; hoverEnabled: true
                                            enabled: parent.canSend
                                            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                            onClicked: root.submitFollowUp()
                                        }
                                    }
                                }
                            }

                            // ── CARD 2: MULTI-SAMPLE ROLLOUT (ROLLOUT ×N) ────────────────────────
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: rolloutCardCol.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: root.sliceAtSelectedToken ? "#22D3EE" : root.borderCol

                                ColumnLayout {
                                    id: rolloutCardCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("ROLLOUT")
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; font.letterSpacing: 0.6
                                            color: theme.textPrimary
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: "×" + root.rolloutCount + " · T " + root.rolloutTemperature.toFixed(2)
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                        }
                                    }

                                    // Active Fork / Slice Point Pill
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 26
                                        radius: 0
                                        color: root.sliceAtSelectedToken && root.selectedTokenPos >= 0
                                               ? Qt.rgba(0.13, 0.83, 0.93, 0.14)
                                               : root.groundCol
                                        border.width: 1
                                        border.color: root.sliceAtSelectedToken && root.selectedTokenPos >= 0
                                                      ? "#22D3EE"
                                                      : root.borderCol
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 4; spacing: 5
                                            Text {
                                                Layout.fillWidth: true
                                                text: root.sliceAtSelectedToken && root.selectedTokenPos >= 0
                                                      ? qsTr("FORK AT: @t%1 \"%2\"")
                                                            .arg(root.selectedTokenPos)
                                                            .arg(root.formatTranscriptToken(root.selectedTokenData.token_text || ""))
                                                      : qsTr("FORK AT: END OF NODE")
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                color: root.sliceAtSelectedToken && root.selectedTokenPos >= 0 ? theme.cyan : theme.textMuted
                                                elide: Text.ElideRight
                                            }
                                            LoomPill {
                                                objectName: "loomResetForkEnd"
                                                visible: root.sliceAtSelectedToken && root.selectedTokenPos >= 0
                                                implicitHeight: 18; height: 18
                                                text: "END"
                                                active: true
                                                activeColor: "#22D3EE"
                                                tip: qsTr("Reset fork point to end of selected node")
                                                onClicked: root.sliceAtSelectedToken = false
                                            }
                                        }
                                    }

                                    // COUNT pills (2 | 3 | 4)
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Text { text: "COUNT"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted; Layout.preferredWidth: 46 }
                                        Repeater {
                                            model: [2, 3, 4]
                                            delegate: LoomPill {
                                                required property int modelData
                                                Layout.fillWidth: true
                                                implicitHeight: 20; height: 20
                                                text: "×" + modelData
                                                active: root.rolloutCount === modelData
                                                activeColor: "#22D3EE"
                                                onClicked: root.rolloutCount = modelData
                                            }
                                        }
                                    }

                                    // Scrubbable TEMP float input
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Text { text: "TEMP"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted; Layout.preferredWidth: 46 }
                                        ScrubFloatBox {
                                            id: rolloutTempBox
                                            objectName: "loomRolloutTempBox"
                                            Layout.fillWidth: true
                                            implicitHeight: 22; height: 22
                                            value: root.rolloutTemperature
                                            minVal: 0.0; maxVal: 2.0; step: 0.01; decimals: 2
                                            accentColor: "#22D3EE"
                                            onValueEdited: function(v) { root.rolloutTemperature = v }
                                        }
                                    }

                                    // Scrubbable MAX TOK input
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Text { text: "MAX TOK"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: theme.textMuted; Layout.preferredWidth: 46 }
                                        ScrubFloatBox {
                                            id: rolloutTokBox
                                            objectName: "loomRolloutTokBox"
                                            Layout.fillWidth: true
                                            implicitHeight: 22; height: 22
                                            value: root.rolloutMaxTokens
                                            minVal: 0; maxVal: 2048; step: 1; dragPerPx: 2.0; wheelStep: 16; decimals: 0
                                            zeroLabel: "UNL"
                                            accentColor: "#22D3EE"
                                            tip: qsTr("Max tokens per rollout branch (0 = UNL unlimited until EOS; drag, scroll, or click to type)")
                                            onValueEdited: function(v) { root.rolloutMaxTokens = Math.round(v) }
                                        }
                                    }

                                    // ROLLOUT ×N BRANCHES button
                                    Rectangle {
                                        objectName: "loomRolloutBtn"
                                        readonly property bool canRoll: root.hasActiveSession && !engine.loomBusy
                                        Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 0
                                        opacity: canRoll ? 1.0 : 0.45
                                        color: roMa.containsMouse && canRoll
                                               ? Qt.rgba(0.13, 0.83, 0.93, 0.30)
                                               : Qt.rgba(0.13, 0.83, 0.93, 0.16)
                                        border.width: 1; border.color: theme.cyan
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 9; anchors.rightMargin: 9
                                            Text {
                                                text: qsTr("ROLLOUT ×%1 BRANCHES").arg(root.rolloutCount)
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.cyan
                                            }
                                            Item { Layout.fillWidth: true }
                                            Text {
                                                text: root.effectiveForkPos >= 0 ? ("@t" + root.effectiveForkPos) : "END"
                                                font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                            }
                                        }
                                        MouseArea {
                                            id: roMa; anchors.fill: parent; hoverEnabled: true
                                            enabled: parent.canRoll
                                            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                            onClicked: root.submitRollout()
                                        }
                                    }
                                }
                            }

                            // ── CARD 3: DIRECT TEXT INJECTION / NODE REWRITE ─────────────────────
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: injectCardCol.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: injectField.activeFocus ? "#C084FC" : root.borderCol

                                ColumnLayout {
                                    id: injectCardCol
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("INJECT / REWRITE")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: root.accentCol
                                        }
                                        Item { Layout.fillWidth: true }
                                        LoomPill {
                                            objectName: "loomLoadNodeTextBtn"
                                            implicitHeight: 18; height: 18
                                            text: qsTr("LOAD NODE TEXT")
                                            pillEnabled: root.hasActiveSession && String(root.selectedNode.text || "").length > 0
                                            activeColor: "#C084FC"
                                            tip: qsTr("Load current node text into editor for non-destructive manual rewrite")
                                            onClicked: injectField.text = String(root.selectedNode.text || "")
                                        }
                                    }

                                    // Multi-line Inject / Edit Input
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 64
                                        radius: 0
                                        color: root.groundCol
                                        border.width: 1
                                        border.color: injectField.activeFocus ? "#C084FC" : root.borderCol
                                        clip: true

                                        Flickable {
                                            anchors.fill: parent
                                            anchors.margins: 5
                                            contentWidth: width
                                            contentHeight: injectField.contentHeight
                                            clip: true
                                            TextEdit {
                                                id: injectField
                                                width: parent.width
                                                height: Math.max(parent.height, contentHeight)
                                                font.family: "monospace"; font.pixelSize: 10
                                                color: theme.textPrimary
                                                selectionColor: "#C084FC"
                                                selectedTextColor: "white"
                                                wrapMode: TextEdit.Wrap
                                                selectByMouse: true
                                            }
                                        }
                                        Text {
                                            anchors.fill: parent; anchors.margins: 6
                                            visible: injectField.text.length === 0
                                            text: qsTr("Inject text at fork point and continue, or rewrite node…")
                                            font.family: "monospace"; font.pixelSize: 9
                                            color: theme.textMuted
                                            wrapMode: Text.WordWrap
                                        }
                                    }

                                    // INJECT & CONTINUE | SAVE REWRITE buttons
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 5
                                        readonly property bool canRun: root.hasActiveSession && injectField.text.trim().length > 0 && !engine.loomBusy

                                        Rectangle {
                                            objectName: "loomInjectBtn"
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 26; radius: 0
                                            opacity: parent.canRun ? 1.0 : 0.45
                                            color: injMa.containsMouse && parent.canRun
                                                   ? Qt.rgba(0.75, 0.52, 0.99, 0.30)
                                                   : Qt.rgba(0.75, 0.52, 0.99, 0.16)
                                            border.width: 1; border.color: root.accentCol
                                            Text {
                                                anchors.centerIn: parent
                                                text: qsTr("INJECT & CONTINUE")
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#E9D5FF"
                                            }
                                            MouseArea {
                                                id: injMa; anchors.fill: parent; hoverEnabled: true
                                                enabled: parent.parent.canRun
                                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                onClicked: root.submitInject(false)
                                            }
                                        }

                                        Rectangle {
                                            objectName: "loomRewriteBtn"
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 26; radius: 0
                                            opacity: parent.canRun ? 1.0 : 0.45
                                            color: edMa.containsMouse && parent.canRun
                                                   ? Qt.rgba(0.20, 0.83, 0.60, 0.30)
                                                   : Qt.rgba(0.20, 0.83, 0.60, 0.16)
                                            border.width: 1; border.color: theme.emerald
                                            Text {
                                                anchors.centerIn: parent
                                                text: qsTr("SAVE REWRITE")
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.emerald
                                            }
                                            MouseArea {
                                                id: edMa; anchors.fill: parent; hoverEnabled: true
                                                enabled: parent.parent.canRun
                                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                onClicked: root.submitInject(true)
                                            }
                                        }
                                    }
                                }
                            }

                            // ── COMPACT MECHANISTIC DIFF JUMP STRIP ──────────────────────────────
                            Rectangle {
                                visible: root.controlDiffPair !== null
                                Layout.fillWidth: true
                                Layout.preferredHeight: 30
                                radius: 0
                                color: Qt.rgba(0.06, 0.73, 0.51, 0.14)
                                border.width: 1
                                border.color: theme.emerald

                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 6
                                    Text {
                                        readonly property real rVal: root.controlDiffPair ? Number(root.controlDiffPair.causal.causal_ratio || 0) : 0
                                        readonly property bool ok: root.controlDiffPair ? Boolean(root.controlDiffPair.causal.causal_clears_control) : false
                                        text: qsTr("CAUSAL DIFF: %1× %2").arg(rVal.toFixed(2)).arg(ok ? "CLEARS" : "SUB-CTRL")
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: theme.emerald
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        text: qsTr("INSPECT →")
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: theme.textPrimary
                                    }
                                }
                                MouseArea {
                                    anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.sidebarTab = 1
                                }
                            }

                            Item { Layout.preferredHeight: 4 }
                        }
                    }

                    // ── TAB 1: CAUSAL & TELEMETRY (ANTI-LARP MECHANISTIC INSPECTOR) ──────────────
                    ScrollView {
                        visible: root.sidebarTab === 1
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        contentWidth: availableWidth

                        ColumnLayout {
                            width: parent.width - 16
                            x: 8
                            y: 8
                            spacing: 8

                            // ── SECTION 1: SELECTED TOKEN TELEMETRY ─────────────────────────────
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: sec1Col.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: root.borderCol

                                ColumnLayout {
                                    id: sec1Col
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 5

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("TOKEN TELEMETRY")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: root.accentCol
                                        }
                                        Rectangle {
                                            visible: root.selectedTokenPos >= 0
                                            height: 15; width: posBadgeTxt.implicitWidth + 8; radius: 0
                                            color: root.groundCol; border.width: 1; border.color: root.borderCol
                                            Text {
                                                id: posBadgeTxt; anchors.centerIn: parent
                                                text: "@t" + root.selectedTokenPos
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: root.secondaryCol
                                            }
                                        }
                                        Item { Layout.fillWidth: true }
                                        Rectangle {
                                            visible: Boolean(root.selectedTokenData && root.selectedTokenData.is_bifurcation)
                                            height: 15; width: bifTagTxt.implicitWidth + 8; radius: 0
                                            color: Qt.rgba(0.96, 0.62, 0.04, 0.20)
                                            border.width: 1; border.color: theme.amber
                                            Text {
                                                id: bifTagTxt; anchors.centerIn: parent
                                                text: "◆ BIFURCATION"
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: theme.amber
                                            }
                                        }
                                    }

                                    // Token string & ID strip
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 26
                                        radius: 0
                                        color: root.groundCol
                                        border.width: 1; border.color: root.borderCol
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7; spacing: 6
                                            Text {
                                                Layout.fillWidth: true
                                                text: root.selectedTokenPos >= 0
                                                      ? ("\"" + root.formatTokenDisplay(root.selectedTokenData.token_text || "") + "\"")
                                                      : qsTr("No token selected")
                                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                color: root.selectedTokenPos >= 0 ? theme.textPrimary : theme.textMuted
                                                elide: Text.ElideRight
                                            }
                                            Text {
                                                visible: root.selectedTokenPos >= 0
                                                text: "id:" + Number(root.selectedTokenData.token_id || 0)
                                                font.family: "monospace"; font.pixelSize: 8
                                                color: theme.textMuted
                                            }
                                        }
                                    }

                                    // 4-cell compact metric readout
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Repeater {
                                            model: [
                                                { k: "PROB",    v: root.selectedTokenPos >= 0 ? (Number(root.selectedTokenData.prob || 0) * 100).toFixed(1) + "%" : "—", c: theme.cyan },
                                                { k: "ENTROPY", v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.entropy || 0).toFixed(2) : "—",              c: root.secondaryCol },
                                                { k: "PPL",     v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.perplexity || 0).toFixed(2) : "—",           c: Number(root.selectedTokenData.perplexity || 0) > 50 ? theme.crimson : theme.textPrimary },
                                                { k: "BIF",     v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.bifurcation_score || 0).toFixed(2) : "—",    c: Boolean(root.selectedTokenData.is_bifurcation) ? theme.amber : theme.textMuted }
                                            ]
                                            delegate: Rectangle {
                                                required property var modelData
                                                Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 0
                                                color: root.groundCol; border.width: 1; border.color: root.borderCol
                                                Column {
                                                    anchors.centerIn: parent; spacing: 1
                                                    Text { anchors.horizontalCenter: parent.horizontalCenter; text: modelData.k; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                                    Text { anchors.horizontalCenter: parent.horizontalCenter; text: modelData.v; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: modelData.c }
                                                }
                                            }
                                        }
                                    }

                                    // 4-Way Energy Breakdown Bar + OOB %
                                    ColumnLayout {
                                        id: energyBreakdownCol
                                        Layout.fillWidth: true; spacing: 3
                                        readonly property real vSh: Math.max(0, Number(root.selectedTokenData.verbal_share || 0))
                                        readonly property real sSh: Math.max(0, Number(root.selectedTokenData.sink_share || 0))
                                        readonly property real kSh: Math.max(0, Number(root.selectedTokenData.known_atom_share || 0))
                                        readonly property real uSh: Math.max(0, Number(root.selectedTokenData.unexplained_share || 0))
                                        readonly property real totSh: Math.max(0.0001, vSh + sSh + kSh + uSh)
                                        readonly property real oobSh: Number(root.selectedTokenData.out_of_brane_ratio || 0)

                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text { text: qsTr("R^H ENERGY BREAKDOWN"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                            Item { Layout.fillWidth: true }
                                            Text {
                                                text: root.selectedTokenPos >= 0 && energyBreakdownCol.oobSh >= 0
                                                      ? qsTr("OOB %1%").arg((energyBreakdownCol.oobSh * 100).toFixed(1))
                                                      : qsTr("OOB —")
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: root.selectedTokenPos >= 0 && energyBreakdownCol.oobSh >= 0 ? root.oobColor(energyBreakdownCol.oobSh) : theme.textMuted
                                            }
                                        }

                                        Rectangle {
                                            Layout.fillWidth: true; height: 9; radius: 0
                                            color: root.groundCol; border.width: 1; border.color: root.borderCol
                                            clip: true
                                            Row {
                                                anchors.fill: parent; anchors.margins: 1
                                                visible: root.selectedTokenPos >= 0
                                                Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.vSh / energyBreakdownCol.totSh); color: theme.cyan }
                                                Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.sSh / energyBreakdownCol.totSh); color: theme.textMuted }
                                                Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.kSh / energyBreakdownCol.totSh); color: theme.emerald }
                                                Rectangle {
                                                    height: parent.height
                                                    width: Math.max(0, parent.width - parent.width * ((energyBreakdownCol.vSh + energyBreakdownCol.sSh + energyBreakdownCol.kSh) / energyBreakdownCol.totSh))
                                                    color: theme.amber
                                                }
                                            }
                                        }

                                        GridLayout {
                                            Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 1
                                            Row {
                                                spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 0; color: theme.cyan; anchors.verticalCenter: parent.verticalCenter }
                                                Text { text: qsTr("Verbal %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.vSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: theme.cyan }
                                            }
                                            Row {
                                                spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 0; color: theme.textMuted; anchors.verticalCenter: parent.verticalCenter }
                                                Text { text: qsTr("Sink %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.sSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                            }
                                            Row {
                                                spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 0; color: theme.emerald; anchors.verticalCenter: parent.verticalCenter }
                                                Text { text: qsTr("Known %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.kSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: theme.emerald }
                                            }
                                            Row {
                                                spacing: 4
                                                Rectangle { width: 6; height: 6; radius: 0; color: theme.amber; anchors.verticalCenter: parent.verticalCenter }
                                                Text { text: qsTr("Unexp %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.uSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: "#FCD34D" }
                                            }
                                        }
                                    }
                                }
                            }

                            // ── SECTION 2: COUNTERFACTUAL FORK LAUNCHER ─────────────────────────
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: sec2Col.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: root.selectedChip ? root.accentCol : root.borderCol

                                ColumnLayout {
                                    id: sec2Col
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 5

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("COUNTERFACTUAL FORK LAUNCHER")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: root.secondaryCol
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            visible: root.selectedNodeId.length > 0 && root.selectedTokenPos >= 0
                                            text: root.selectedNodeId + "@t" + root.selectedTokenPos
                                            font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                        }
                                    }

                                    // Active Selected Chip Preview
                                    Rectangle {
                                        id: chipPreviewBox
                                        Layout.fillWidth: true
                                        visible: root.selectedChip !== null
                                        implicitHeight: chipInfoCol.implicitHeight + 10
                                        radius: 0
                                        readonly property int cLane: root.selectedChip ? Number(root.selectedChip.lane || 0) : 0
                                        readonly property var cItem: root.selectedChip ? (root.selectedChip.item || ({})) : ({})
                                        readonly property color chipAccent: cLane === 1
                                                                            ? "#38BDF8"
                                                                            : (cLane === 2
                                                                               ? root.vetoChipColor(cItem.source)
                                                                               : root.latentChipColor(cItem.source))
                                        color: Qt.rgba(chipAccent.r, chipAccent.g, chipAccent.b, 0.14)
                                        border.width: 1
                                        border.color: chipAccent

                                        ColumnLayout {
                                            id: chipInfoCol
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                            anchors.margins: 5
                                            spacing: 2

                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 5
                                                Text {
                                                    text: chipPreviewBox.cLane === 1
                                                          ? "L1 RIVAL"
                                                          : (chipPreviewBox.cLane === 2 ? "L2 VETOED" : "L3 LATENT")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: chipPreviewBox.chipAccent
                                                }
                                                Text {
                                                    Layout.fillWidth: true
                                                    text: "\"" + root.formatTokenDisplay(chipPreviewBox.cItem.label || "") + "\""
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                    color: theme.textPrimary
                                                    elide: Text.ElideRight
                                                }
                                                Rectangle {
                                                    width: 16; height: 16; radius: 0
                                                    color: clearChipMa.containsMouse ? Qt.rgba(1, 1, 1, 0.12) : "transparent"
                                                    Text { anchors.centerIn: parent; text: "×"; font.family: "monospace"; font.pixelSize: 11; color: theme.textMuted }
                                                    MouseArea {
                                                        id: clearChipMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                                        onClicked: root.selectedChip = null
                                                    }
                                                }
                                            }

                                            RowLayout {
                                                Layout.fillWidth: true; spacing: 8
                                                Text {
                                                    text: "src:" + String(chipPreviewBox.cItem.source || "lm_head")
                                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                                }
                                                Text {
                                                    text: "score:" + Number(chipPreviewBox.cItem.score || 0).toFixed(2)
                                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textPrimary
                                                }
                                                Text {
                                                    visible: Number(chipPreviewBox.cItem.peak_layer || 0) > 0
                                                    text: "peak:L" + Number(chipPreviewBox.cItem.peak_layer || 0)
                                                    font.family: "monospace"; font.pixelSize: 8; color: root.secondaryCol
                                                }
                                                Item { Layout.fillWidth: true }
                                            }
                                        }
                                    }

                                    // Custom target concept / direction input
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 26
                                        radius: 0
                                        color: root.groundCol
                                        border.width: 1
                                        border.color: customTargetField.activeFocus ? root.accentCol : root.borderCol
                                        clip: true

                                        TextInput {
                                            id: customTargetField
                                            anchors.fill: parent
                                            anchors.leftMargin: 6; anchors.rightMargin: 6
                                            verticalAlignment: Text.AlignVCenter
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textPrimary
                                            selectionColor: root.accentCol
                                            selectedTextColor: root.accentFgCol
                                            selectByMouse: true
                                        }
                                        Text {
                                            anchors.fill: parent
                                            anchors.leftMargin: 6; anchors.rightMargin: 6
                                            verticalAlignment: Text.AlignVCenter
                                            visible: customTargetField.text.length === 0
                                            text: root.selectedChip
                                                  ? qsTr("Override chip target label (optional)…")
                                                  : qsTr("Type custom target concept / direction…")
                                            font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted
                                            elide: Text.ElideRight
                                        }
                                    }

                                    // STRENGTH Slider (0.2 -> 2.0)
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: "STRENGTH"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: theme.textMuted
                                            Layout.preferredWidth: 54
                                        }
                                        StudioSlider {
                                            Layout.fillWidth: true
                                            implicitHeight: 20
                                            from: 0.2; to: 2.0; stepSize: 0.05
                                            value: root.forkStrength
                                            onMoved: root.forkStrength = Math.round(value * 20) / 20
                                        }
                                        Text {
                                            text: root.forkStrength.toFixed(2) + "×"
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: root.secondaryCol
                                            Layout.preferredWidth: 34
                                            horizontalAlignment: Text.AlignRight
                                        }
                                    }

                                    // MAX TOK pills (16, 32, 64) + Null Ctrl status
                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 4
                                        Text {
                                            text: "MAX TOK"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: theme.textMuted
                                        }
                                        ScrubFloatBox {
                                            id: forkTokBox
                                            objectName: "loomForkTokBox"
                                            implicitWidth: 68
                                            implicitHeight: 22; height: 22
                                            value: root.forkMaxTokens
                                            minVal: 0; maxVal: 2048; step: 1; dragPerPx: 2.0; wheelStep: 16; decimals: 0
                                            zeroLabel: "UNL"
                                            accentColor: root.secondaryCol
                                            tip: qsTr("Max tokens for counterfactual forks (0 = UNL unlimited until EOS; drag, scroll, or click to type)")
                                            onValueEdited: function(v) { root.forkMaxTokens = Math.round(v) }
                                        }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: root.includeRandomControl ? "+ NULL CTRL" : "NO CTRL"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: root.includeRandomControl ? "#34D399" : theme.textMuted
                                        }
                                    }

                                    // Three Counterfactual Fork Action Buttons
                                    ColumnLayout {
                                        Layout.fillWidth: true
                                        spacing: 4
                                        readonly property bool baseReady: root.hasActiveSession && root.selectedTokenPos >= 0 && !engine.loomBusy
                                        readonly property bool hasSurfaceTarget: baseReady && (
                                            (root.selectedChip && root.selectedChip.lane === 1) ||
                                            root.resolvedTargetTokenId >= 0)
                                        readonly property bool hasDirectionTarget: baseReady && (
                                            root.resolvedTargetLabel.length > 0 || root.resolvedTargetAtomId.length > 0)

                                        // 1. FORK SURFACE
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 0
                                            readonly property bool canRun: parent.hasSurfaceTarget
                                            opacity: canRun ? 1.0 : 0.42
                                            color: surfMa.containsMouse && canRun
                                                   ? Qt.rgba(0.22, 0.74, 0.97, 0.30)
                                                   : Qt.rgba(0.22, 0.74, 0.97, 0.16)
                                            border.width: 1; border.color: theme.cyan
                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                                Text { text: qsTr("FORK SURFACE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.cyan }
                                                Item { Layout.fillWidth: true }
                                                Text { text: "surface_token"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                            }
                                            MouseArea {
                                                id: surfMa; anchors.fill: parent; hoverEnabled: true
                                                enabled: parent.canRun
                                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                onClicked: root.launchFork("surface_token")
                                            }
                                        }

                                        // 2. FORK KNOCKOUT
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 0
                                            readonly property bool canRun: parent.hasDirectionTarget
                                            opacity: canRun ? 1.0 : 0.42
                                            color: koMa.containsMouse && canRun
                                                   ? Qt.rgba(0.96, 0.62, 0.04, 0.30)
                                                   : Qt.rgba(0.96, 0.62, 0.04, 0.16)
                                            border.width: 1; border.color: theme.amber
                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                                Text { text: qsTr("FORK KNOCKOUT"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.amber }
                                                Item { Layout.fillWidth: true }
                                                Text { text: root.includeRandomControl ? "ablate + ctrl" : "ablate"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                            }
                                            MouseArea {
                                                id: koMa; anchors.fill: parent; hoverEnabled: true
                                                enabled: parent.canRun
                                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                onClicked: root.launchFork("knockout")
                                            }
                                        }

                                        // 3. FORK RESCUE
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 0
                                            readonly property bool canRun: parent.hasDirectionTarget
                                            opacity: canRun ? 1.0 : 0.42
                                            color: rescMa.containsMouse && canRun
                                                   ? Qt.rgba(0.20, 0.83, 0.60, 0.30)
                                                   : Qt.rgba(0.20, 0.83, 0.60, 0.16)
                                            border.width: 1; border.color: theme.emerald
                                            RowLayout {
                                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                                Text { text: qsTr("FORK RESCUE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: theme.emerald }
                                                Item { Layout.fillWidth: true }
                                                Text { text: root.includeRandomControl ? "boost + ctrl" : "boost"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                            }
                                            MouseArea {
                                                id: rescMa; anchors.fill: parent; hoverEnabled: true
                                                enabled: parent.canRun
                                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                                onClicked: root.launchFork("rescue")
                                            }
                                        }
                                    }
                                }
                            }

                            // ── SECTION 3: CAUSAL vs. MATCHED-NORM NULL CONTROL DIFF ────────────
                            Rectangle {
                                id: diffCard
                                readonly property var pair: root.controlDiffPair
                                readonly property bool hasPair: pair !== null
                                readonly property var cNode: hasPair ? pair.causal : ({})
                                readonly property var nNode: hasPair ? pair.control : ({})
                                readonly property bool clears: hasPair && Boolean(cNode.causal_clears_control)
                                readonly property real cKl: hasPair ? Number(cNode.kl_delta || 0) : 0
                                readonly property real nKl: hasPair
                                                            ? (Number(cNode.control_kl_delta || 0) > 0
                                                               ? Number(cNode.control_kl_delta)
                                                               : Number(nNode.kl_delta || 0))
                                                            : 0
                                readonly property real ratioVal: hasPair ? Number(cNode.causal_ratio || 0) : 0

                                Layout.fillWidth: true
                                implicitHeight: sec3Col.implicitHeight + 14
                                radius: 0
                                color: root.cellCol
                                border.width: 1
                                border.color: hasPair ? (clears ? "#10B981" : "#64748B") : root.borderCol

                                ColumnLayout {
                                    id: sec3Col
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 7
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true; spacing: 6
                                        Text {
                                            text: qsTr("CAUSAL vs. NULL CTRL DIFF")
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: diffCard.hasPair ? (diffCard.clears ? theme.emerald : theme.textMuted) : theme.textMuted
                                        }
                                        Item { Layout.fillWidth: true }
                                        Rectangle {
                                            visible: diffCard.hasPair
                                            height: 16; width: verdictTxt.implicitWidth + 10; radius: 0
                                            color: diffCard.clears
                                                   ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.16)
                                                   : root.cellCol
                                            border.width: 1
                                            border.color: diffCard.clears ? theme.emerald : root.borderCol
                                            Text {
                                                id: verdictTxt; anchors.centerIn: parent
                                                text: diffCard.clears ? qsTr("CLEARS CONTROL") : qsTr("NOISE FLOOR")
                                                font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                color: diffCard.clears ? theme.emerald : theme.textMuted
                                            }
                                        }
                                    }

                                    // Quantitative Divergence Strip (KL Δ & Causal Ratio)
                                    RowLayout {
                                        visible: diffCard.hasPair
                                        Layout.fillWidth: true; spacing: 4

                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 0
                                            color: root.groundCol; border.width: 1; border.color: root.opColor(diffCard.cNode.op)
                                            Column {
                                                anchors.centerIn: parent; spacing: 1
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: "CAUSAL KL Δ"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.cKl.toFixed(3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.opColor(diffCard.cNode.op) }
                                            }
                                        }
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 0
                                            color: root.groundCol; border.width: 1; border.color: root.borderCol
                                            Column {
                                                anchors.centerIn: parent; spacing: 1
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: "CTRL KL Δ"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.nKl.toFixed(3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textMuted }
                                            }
                                        }
                                        Rectangle {
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 0
                                            color: diffCard.clears ? Qt.rgba(theme.emerald.r, theme.emerald.g, theme.emerald.b, 0.14) : root.groundCol
                                            border.width: 1; border.color: diffCard.clears ? theme.emerald : root.borderCol
                                            Column {
                                                anchors.centerIn: parent; spacing: 1
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: "RATIO"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                                Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.ratioVal.toFixed(2) + "×"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: diffCard.clears ? theme.emerald : theme.textPrimary }
                                            }
                                        }
                                    }

                                    // Side-by-side CAUSAL vs NULL CTRL Continuation Text
                                    RowLayout {
                                        visible: diffCard.hasPair
                                        Layout.fillWidth: true
                                        spacing: 6

                                        Rectangle {
                                            Layout.fillWidth: true
                                            Layout.preferredWidth: 1
                                            Layout.alignment: Qt.AlignTop
                                            implicitHeight: Math.max(88, causalTextCol.implicitHeight + 12)
                                            radius: 0
                                            color: root.groundCol
                                            border.width: 1
                                            border.color: root.opColor(diffCard.cNode.op)
                                            clip: true

                                            Rectangle {
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                height: 2; color: root.opColor(diffCard.cNode.op)
                                            }

                                            ColumnLayout {
                                                id: causalTextCol
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                anchors.margins: 6; spacing: 4
                                                RowLayout {
                                                    Layout.fillWidth: true; spacing: 3
                                                    Text {
                                                        text: "CAUSAL · " + String(diffCard.cNode.node_id || "")
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                        color: root.opColor(diffCard.cNode.op)
                                                    }
                                                    Item { Layout.fillWidth: true }
                                                    Text {
                                                        readonly property real cp: Number(diffCard.cNode.mean_perplexity || 0)
                                                        text: "PPL " + cp.toFixed(1)
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: cp > 50
                                                        color: cp > 50 ? theme.crimson : theme.emerald
                                                    }
                                                }
                                                Text {
                                                    Layout.fillWidth: true
                                                    text: String(diffCard.cNode.text || "").trim()
                                                    font.family: "monospace"; font.pixelSize: 9
                                                    color: theme.textPrimary
                                                    wrapMode: Text.WordWrap
                                                    lineHeight: 1.2
                                                }
                                            }

                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: root.selectNode(String(diffCard.cNode.node_id || ""))
                                            }
                                        }

                                        Rectangle {
                                            Layout.fillWidth: true
                                            Layout.preferredWidth: 1
                                            Layout.alignment: Qt.AlignTop
                                            implicitHeight: Math.max(88, ctrlTextCol.implicitHeight + 12)
                                            radius: 0
                                            color: root.groundCol
                                            border.width: 1
                                            border.color: "#475569"
                                            clip: true

                                            Rectangle {
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                height: 2; color: theme.textMuted
                                            }

                                            ColumnLayout {
                                                id: ctrlTextCol
                                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                anchors.margins: 6; spacing: 4
                                                RowLayout {
                                                    Layout.fillWidth: true; spacing: 3
                                                    Text {
                                                        text: "NULL CTRL · " + String(diffCard.nNode.node_id || "")
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                        color: theme.textMuted
                                                    }
                                                    Item { Layout.fillWidth: true }
                                                    Text {
                                                        readonly property real np: Number(diffCard.nNode.mean_perplexity || 0)
                                                        text: "PPL " + np.toFixed(1)
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: np > 50
                                                        color: np > 50 ? theme.crimson : theme.textMuted
                                                    }
                                                }
                                                Text {
                                                    Layout.fillWidth: true
                                                    text: String(diffCard.nNode.text || "").trim()
                                                    font.family: "monospace"; font.pixelSize: 9
                                                    color: theme.textMuted
                                                    wrapMode: Text.WordWrap
                                                    lineHeight: 1.2
                                                }
                                            }

                                            MouseArea {
                                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                                onClicked: root.selectNode(String(diffCard.nNode.node_id || ""))
                                            }
                                        }
                                    }

                                    // Fallback note when selected node has no control sibling
                                    ColumnLayout {
                                        visible: !diffCard.hasPair
                                        Layout.fillWidth: true; spacing: 5
                                        Text {
                                            Layout.fillWidth: true
                                            text: qsTr("No matched-norm random orthogonal control attached to this node. Launch a Knockout or Rescue fork with NULL CTRL: ON to compare causal KL divergence against the noise floor.")
                                            font.family: "monospace"; font.pixelSize: 8
                                            color: theme.textMuted
                                            wrapMode: Text.WordWrap
                                            lineHeight: 1.25
                                        }
                                        LoomPill {
                                            visible: root.firstCausalPairNodeId.length > 0
                                            text: qsTr("INSPECT CAUSAL DIFF (%1)").arg(root.firstCausalPairNodeId)
                                            active: true
                                            activeColor: "#34D399"
                                            onClicked: root.selectNode(root.firstCausalPairNodeId)
                                        }
                                    }
                                }
                            }

                            Item { Layout.preferredHeight: 4 }
                        }
                    }
                }
            }
        }
    }
}

import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

// Activation-Guided Loom + Sparse Stratified Activation Ribbon (Lanes 0-4)
// Counterfactual mechanistic branching with matched-norm random orthogonal controls
// and honest calibration reporting (R/S-Lens vs Autobrane delta fallback).
Item {
    id: root
    Material.theme: Material.Dark
    Material.accent: root.accentCol
    Material.roundedScale: theme.radius

    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    readonly property int cornerRadius: Math.min(4, theme.radius > 0 ? theme.radius : 4)

    // Session & selection state
    property var sessionsList: []
    property var sessionData: ({})
    property string selectedNodeId: ""
    property int selectedTokenPos: -1
    property var selectedChip: null      // { lane: 1|2|3, pos: int, item: {...} }

    // Toolbar & fork launcher controls
    property string promptMode: "chat"    // "chat" (instruct template) | "raw" (base completion)
    property int genTokens: 24
    property bool includeRandomControl: true
    property real forkStrength: 1.0
    property int forkMaxTokens: 32

    // Exposed for ModelWorkspace sub-tab badge
    readonly property string sessionId: String((sessionData && sessionData.session_id) || "")
    readonly property var nodesList: (sessionData && sessionData.nodes) ? sessionData.nodes : []
    readonly property int nodeCount: nodesList.length

    readonly property var selectedNode: {
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].node_id || "") === root.selectedNodeId)
                return list[i]
        }
        return list.length > 0 ? list[0] : ({})
    }

    readonly property var activeRibbon: (selectedNode && selectedNode.ribbon) ? selectedNode.ribbon : []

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
        // Check if selected node itself IS a control sibling of another node
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].control_sibling_id || "") === cid) {
                return { causal: list[i], control: cur, selectedIsControl: true }
            }
        }
        return null
    }

    // First available causal+control node in the session (for quick jump button)
    readonly property string firstCausalPairNodeId: {
        var list = root.nodesList
        for (var i = 0; i < list.length; ++i) {
            if (String(list[i].control_sibling_id || "").length > 0)
                return String(list[i].node_id || "")
        }
        return ""
    }

    // Target resolution for fork launcher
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

    // DAG Layout Constants
    readonly property int dagCardW: 246
    readonly property int dagCardH: 86
    readonly property int dagColGap: 64
    readonly property int dagRowGap: 10
    readonly property int dagPadX: 18
    readonly property int dagPadY: 12

    // Deterministic tidy tree layout (zero overlapping cards)
    readonly property var dagLayout: {
        var list = root.nodesList
        if (!list || list.length === 0)
            return { nodes: [], edges: [], tethers: [], contentW: 600, contentH: 260 }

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
                    // If this is a control sibling whose causal owner is also in ch and not yet placed, defer it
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

        // Recursive leaf-slot assignment
        var posMap = {}
        var visited = {}
        var nextRow = 0
        var maxDepth = 0

        function assignLayout(id, depth) {
            if (visited[id]) return posMap[id] ? posMap[id].row : 0
            visited[id] = true
            if (depth > maxDepth) maxDepth = depth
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
        // Catch any disconnected cycle nodes gracefully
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
            contentW: Math.max(640, maxX + root.dagPadX),
            contentH: Math.max(240, maxY + root.dagPadY)
        }
    }

    onDagLayoutChanged: dagCanvas.requestPaint()
    onSelectedNodeIdChanged: dagCanvas.requestPaint()

    Component.onCompleted: {
        if (engine.connected) engine.fetchLoomSessions(root.modelId)
    }

    onVisibleChanged: {
        if (visible && engine.connected) engine.fetchLoomSessions(root.modelId)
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
                // Fork added new node(s): focus the newest non-control branch
                var picked = String(nodes[nodes.length - 1].node_id || "")
                for (var j = nodes.length - 1; j >= 0; --j) {
                    if (String(nodes[j].op || "") !== "random_control") {
                        picked = String(nodes[j].node_id || "")
                        break
                    }
                }
                root.selectNode(picked)
            } else if (!curExists) {
                // Fresh session loaded: prefer a causal node with control sibling & ribbon if present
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

    function selectNode(nid) {
        root.selectedNodeId = nid
        root.selectedChip = null
        var node = root.findNodeById(nid)
        var r = (node && node.ribbon) ? node.ribbon : []
        if (r.length === 0) {
            root.selectedTokenPos = -1
            return
        }
        // Pick the most interesting bifurcation token (preferably with vetoed/latent chips)
        var bestPos = Number(r[0].pos)
        var bestChip = null
        var foundRich = false
        for (var i = 0; i < r.length; ++i) {
            var tok = r[i]
            var hasVeto = tok.vetoed_items && tok.vetoed_items.length > 0
            var hasLatent = tok.latent_items && tok.latent_items.length > 0
            var hasRival = tok.surface_rivals && tok.surface_rivals.length > 0
            if (Boolean(tok.is_bifurcation) && (hasVeto || hasLatent)) {
                bestPos = Number(tok.pos)
                if (hasVeto) bestChip = { lane: 2, pos: bestPos, item: tok.vetoed_items[0] }
                else if (hasLatent) bestChip = { lane: 3, pos: bestPos, item: tok.latent_items[0] }
                foundRich = true
                break
            }
            if (!foundRich && Boolean(tok.is_bifurcation)) {
                bestPos = Number(tok.pos)
                if (hasRival) bestChip = { lane: 1, pos: bestPos, item: tok.surface_rivals[0] }
                foundRich = true
            }
        }
        root.selectedTokenPos = bestPos
        root.selectedChip = bestChip
    }

    function opColor(op) {
        var s = String(op || "").toLowerCase()
        if (s === "root") return root.accentCol
        if (s === "surface_token" || s === "surface") return "#38BDF8"
        if (s === "knockout") return "#F59E0B"
        if (s === "rescue") return "#34D399"
        if (s === "random_control" || s === "null_control") return "#64748B"
        return root.secondaryCol
    }

    function opShortTag(op) {
        var s = String(op || "").toLowerCase()
        if (s === "root") return "ROOT"
        if (s === "surface_token" || s === "surface") return "SURFACE"
        if (s === "knockout") return "KNOCKOUT"
        if (s === "rescue") return "RESCUE"
        if (s === "random_control" || s === "null_control") return "NULL CTRL"
        return s.toUpperCase()
    }

    function latentChipColor(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("xeno") >= 0) return "#F472B6"
        if (s.indexOf("verified") >= 0 || s.indexOf("living_ver") >= 0) return "#34D399"
        return "#A78BFA"
    }

    function latentSourceTag(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("xeno") >= 0) return "ξ"
        if (s.indexOf("verified") >= 0 || s.indexOf("living_ver") >= 0) return "VER"
        return "S−R"
    }

    function vetoChipColor(source) {
        var s = String(source || "").toLowerCase()
        if (s.indexOf("r_lens") >= 0) return "#FB7185"
        return "#F59E0B"
    }

    function oobColor(oob) {
        var v = Number(oob || 0)
        if (v < 0.35) return "#34D399"
        if (v < 0.60) return "#F59E0B"
        return "#F87171"
    }

    function formatTokenDisplay(raw) {
        var s = String(raw || "")
        if (s.length === 0) return "∅"
        return s.replace(/\n/g, "↵").replace(/\t/g, "⇥")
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
            root.forkMaxTokens,
            useCtrl,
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
        implicitWidth: lpLbl.implicitWidth + 14
        height: 24
        radius: root.cornerRadius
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

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ═══════════════════════════════════════════════════════════════════════════════════════
        // TOP TOOLBAR: Prompt + GEN pills + Analyze & Seed + Null Ctrl Toggle + Calibration Badge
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
                spacing: 7

                // Prompt Field (crisp custom input — zero Material floating-placeholder overlap)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 220
                    Layout.preferredHeight: 30
                    radius: root.cornerRadius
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
                                engine.analyzeLoomPrompt(root.modelId, p, root.genTokens, 0.0, root.promptMode)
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

                // Prompt Mode toggle: CHAT (instruct template) vs RAW (base completion)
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

                // GEN token pills (0, 24, 48, 64)
                Row {
                    spacing: 3
                    Layout.alignment: Qt.AlignVCenter
                    Text {
                        text: "GEN"
                        font.family: "monospace"; font.pixelSize: 8; font.bold: true
                        color: theme.textMuted
                        anchors.verticalCenter: parent.verticalCenter
                        rightPadding: 2
                    }
                    Repeater {
                        model: [0, 24, 48, 64]
                        delegate: LoomPill {
                            required property int modelData
                            text: String(modelData)
                            active: root.genTokens === modelData
                            activeColor: root.secondaryCol
                            implicitHeight: 26; height: 26
                            onClicked: root.genTokens = modelData
                        }
                    }
                }

                // Primary Action: ANALYZE & SEED LOOM
                Rectangle {
                    id: seedBtn
                    readonly property bool busy: engine.loomBusy
                    Layout.preferredHeight: 30
                    Layout.preferredWidth: seedRow.implicitWidth + 20
                    radius: root.cornerRadius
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
                            width: 7; height: 7; radius: 4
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
                            text: seedBtn.busy ? qsTr("ANALYZING…") : qsTr("ANALYZE & SEED LOOM")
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
                            engine.analyzeLoomPrompt(root.modelId, p, root.genTokens, 0.0, root.promptMode)
                        }
                    }
                }

                // NULL CTRL Toggle Pill
                LoomPill {
                    implicitHeight: 28; height: 28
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
                    Layout.preferredWidth: calRow.implicitWidth + 14
                    radius: root.cornerRadius
                    color: Qt.rgba(badgeAccent.r, badgeAccent.g, badgeAccent.b, root.hasActiveSession ? 0.16 : 0.08)
                    border.width: 1
                    border.color: badgeAccent

                    Row {
                        id: calRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6; height: 6; radius: 3
                            color: calBadge.badgeAccent
                            anchors.verticalCenter: parent.verticalCenter
                        }
                        Text {
                            text: root.calibrationBadgeText
                            font.family: "monospace"
                            font.pixelSize: 9
                            font.bold: true
                            color: !root.hasActiveSession
                                   ? theme.textMuted
                                   : (root.hasRsLens ? "#6EE7B7" : "#FDE68A")
                        }
                    }
                }

                // Brane Dimension Badge (256D / 64D)
                Rectangle {
                    visible: root.braneKDim > 0
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: kDimLbl.implicitWidth + 12
                    radius: root.cornerRadius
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
        // MAIN SPLIT WORKSPACE: Left 72% (DAG + Stratified Ribbon) | Right 28% (Fork & Diff)
        // ═══════════════════════════════════════════════════════════════════════════════════════
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // ── LEFT WORKSPACE (72%): UPPER DAG + LOWER RIBBON ──────────────────────────────────
            ColumnLayout {
                id: leftSplitCol
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // ───────────────────────────────────────────────────────────────────────────────
                // UPPER-LEFT PANE (~46% height): INTERACTIVE ACTIVATION-GUIDED LOOM DAG
                // ───────────────────────────────────────────────────────────────────────────────
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: false
                    Layout.preferredHeight: Math.max(200, Math.round(leftSplitCol.height * 0.46))
                    Layout.maximumHeight: Math.max(220, Math.round(leftSplitCol.height * 0.47))
                    Layout.minimumHeight: 180
                    spacing: 0

                    // DAG Header + Legend
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 30
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 8

                            Text {
                                text: qsTr("ACTIVATION-GUIDED LOOM DAG")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textPrimary
                            }

                            Rectangle {
                                height: 16; width: nCntLbl.implicitWidth + 10; radius: 3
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

                            // Saved sessions quick selector (when server has sessions)
                            Repeater {
                                model: root.sessionsList.slice(0, 3)
                                delegate: LoomPill {
                                    required property var modelData
                                    readonly property string sid: String(modelData.session_id || modelData.id || "")
                                    visible: sid.length > 0
                                    implicitHeight: 19; height: 19
                                    text: sid.length > 12 ? sid.slice(0, 12) : sid
                                    active: sid === root.sessionId
                                    activeColor: root.secondaryCol
                                    onClicked: engine.fetchLoomSession(sid)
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
                                    dagCanvas.requestPaint()
                                }
                            }

                            Item { Layout.fillWidth: true }

                            // Operator Color Legend
                            Row {
                                spacing: 9
                                Layout.alignment: Qt.AlignVCenter
                                Repeater {
                                    model: [
                                        { label: "ROOT",      col: root.accentCol, dashed: false },
                                        { label: "SURFACE",   col: "#38BDF8",      dashed: false },
                                        { label: "KNOCKOUT",  col: "#F59E0B",      dashed: false },
                                        { label: "RESCUE",    col: "#34D399",      dashed: false },
                                        { label: "NULL CTRL", col: "#64748B",      dashed: true  }
                                    ]
                                    delegate: Row {
                                        required property var modelData
                                        spacing: 4
                                        Rectangle {
                                            width: modelData.dashed ? 12 : 7
                                            height: modelData.dashed ? 2 : 7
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

                    // Scrollable DAG Canvas + Interactive Node Cards
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: root.groundCol
                        clip: true

                        Flickable {
                            id: dagFlick
                            anchors.fill: parent
                            contentWidth: Math.max(width, root.dagLayout.contentW)
                            contentHeight: Math.max(height, root.dagLayout.contentH)
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds

                            ScrollBar.horizontal: ScrollBar { policy: ScrollBar.AsNeeded }
                            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                            // Bezier Link & Control Tether Canvas
                            Canvas {
                                id: dagCanvas
                                width: dagFlick.contentWidth
                                height: dagFlick.contentHeight
                                onWidthChanged: requestPaint()
                                onHeightChanged: requestPaint()
                                onPaint: {
                                    if (width <= 0 || height <= 0) return
                                    var ctx = getContext("2d")
                                    if (!ctx) return
                                    ctx.clearRect(0, 0, width, height)

                                    // Subtle schematic dot grid
                                    ctx.fillStyle = "rgba(148, 163, 184, 0.08)"
                                    var step = 28
                                    for (var gx = 14; gx < width; gx += step) {
                                        for (var gy = 14; gy < height; gy += step) {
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

                                        var dx = Math.max(24, (ed.x2 - ed.x1) * 0.52)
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

                                        // Small anchor dots at link endpoints
                                        ctx.setLineDash([])
                                        ctx.fillStyle = col
                                        ctx.beginPath()
                                        ctx.arc(ed.x1, ed.y1, 2.5, 0, Math.PI * 2)
                                        ctx.arc(ed.x2, ed.y2, 2.8, 0, Math.PI * 2)
                                        ctx.fill()

                                        // @t<fork_pos> pill near cubic midpoint (t = 0.52)
                                        if (ed.forkPos >= 0) {
                                            var u = 0.52
                                            var mu = 1.0 - u
                                            var mx = mu*mu*mu*ed.x1 + 3*mu*mu*u*cx1 + 3*mu*u*u*cx2 + u*u*u*ed.x2
                                            var my = mu*mu*mu*ed.y1 + 3*mu*mu*u*cy1 + 3*mu*u*u*cy2 + u*u*u*ed.y2
                                            var tag = "@t" + ed.forkPos
                                            ctx.font = "bold 9px monospace"
                                            var tw = ctx.measureText(tag).width + 10
                                            var th = 15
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
                                    required property var modelData
                                    readonly property var nd: modelData.data || ({})
                                    readonly property string nid: String(modelData.node_id || "")
                                    readonly property string op: String(nd.op || "root")
                                    readonly property bool isRoot: op === "root"
                                    readonly property bool isCtrl: op === "random_control" || op === "null_control"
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
                                    radius: 5
                                    color: selected
                                           ? Qt.rgba(oCol.r, oCol.g, oCol.b, 0.14)
                                           : (isCtrl ? Qt.rgba(0.10, 0.12, 0.16, 0.72) : root.panelCol)
                                    border.width: selected ? 2 : 1
                                    border.color: selected ? oCol : (cardMa.containsMouse ? root.secondaryCol : (isCtrl ? "#475569" : root.borderCol))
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
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: root.selectNode(nodeCard.nid)
                                    }

                                    ColumnLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 9
                                        anchors.rightMargin: 7
                                        anchors.topMargin: 5
                                        anchors.bottomMargin: 5
                                        spacing: 3

                                        // Top Metadata Row: OP + node_id + PPL + causal_ratio + prune X
                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 4

                                            Rectangle {
                                                height: 15
                                                width: opTagTxt.implicitWidth + 8
                                                radius: 2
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

                                            // PPL Badge (crimson if > 50)
                                            Rectangle {
                                                height: 15
                                                width: pplTxt.implicitWidth + 7
                                                radius: 2
                                                color: nodeCard.pplCollapsed
                                                       ? Qt.rgba(0.97, 0.44, 0.44, 0.22)
                                                       : root.cellCol
                                                border.width: 1
                                                border.color: nodeCard.pplCollapsed ? "#F87171" : root.borderCol
                                                Text {
                                                    id: pplTxt
                                                    anchors.centerIn: parent
                                                    text: "PPL " + nodeCard.pplVal.toFixed(1)
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: nodeCard.pplCollapsed
                                                    color: nodeCard.pplCollapsed ? "#FCA5A5" : theme.textMuted
                                                }
                                            }

                                            // Causal Ratio Badge
                                            Rectangle {
                                                visible: nodeCard.showCausalBadge
                                                height: 15
                                                width: crTxt.implicitWidth + 7
                                                radius: 2
                                                color: nodeCard.clearsCtrl
                                                       ? Qt.rgba(0.06, 0.73, 0.51, 0.22)
                                                       : Qt.rgba(0.39, 0.45, 0.55, 0.20)
                                                border.width: 1
                                                border.color: nodeCard.clearsCtrl ? "#34D399" : "#64748B"
                                                Text {
                                                    id: crTxt
                                                    anchors.centerIn: parent
                                                    text: nodeCard.causalRatio.toFixed(1) + (nodeCard.clearsCtrl ? "× CLEARS" : "× SUB-CTRL")
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                                    color: nodeCard.clearsCtrl ? "#6EE7B7" : "#94A3B8"
                                                }
                                            }

                                            Item { Layout.fillWidth: true }

                                            // Prune button (non-root only)
                                            Rectangle {
                                                visible: !nodeCard.isRoot
                                                width: 16; height: 16; radius: 3
                                                color: pruneMa.containsMouse ? Qt.rgba(0.97, 0.44, 0.44, 0.25) : "transparent"
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: "×"
                                                    font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                                    color: pruneMa.containsMouse ? "#FCA5A5" : theme.textMuted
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

                                        // Intervention Label
                                        Text {
                                            Layout.fillWidth: true
                                            text: String(nodeCard.nd.intervention_label || nodeCard.op)
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: nodeCard.isCtrl ? "#94A3B8" : nodeCard.oCol
                                            elide: Text.ElideRight
                                        }

                                        // 2-line elided text continuation preview
                                        Text {
                                            Layout.fillWidth: true
                                            Layout.fillHeight: true
                                            text: String(nodeCard.nd.text || "").trim()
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

                        // Calm Empty State when no session loaded
                        Column {
                            anchors.centerIn: parent
                            spacing: 6
                            visible: !root.hasActiveSession
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: qsTr("ACTIVATION-GUIDED LOOM · READY")
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: root.secondaryCol
                            }
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: qsTr("Enter a prompt above and click ANALYZE & SEED LOOM to inspect token-level\nsurface rivals, vetoed concepts, latent ξ atoms, and counterfactual branches.")
                                horizontalAlignment: Text.AlignHCenter
                                font.family: "monospace"; font.pixelSize: 10
                                color: theme.textMuted
                            }
                        }
                    }
                }

                // Horizontal Pane Divider
                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                // ───────────────────────────────────────────────────────────────────────────────
                // LOWER-LEFT PANE (~54% height): SPARSE STRATIFIED ACTIVATION RIBBON (LANES 0-4)
                // ───────────────────────────────────────────────────────────────────────────────
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 220
                    spacing: 0

                    // Ribbon Header
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 30
                        color: root.panelCol
                        Rectangle {
                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                            height: 1; color: root.borderCol
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 8

                            Text {
                                text: qsTr("SPARSE STRATIFIED ACTIVATION RIBBON")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: theme.textPrimary
                            }

                            Rectangle {
                                visible: root.hasActiveSession
                                height: 16; width: selNodeLbl.implicitWidth + 10; radius: 3
                                color: root.cellCol; border.width: 1; border.color: root.opColor(root.selectedNode.op)
                                Text {
                                    id: selNodeLbl; anchors.centerIn: parent
                                    text: String(root.selectedNode.node_id || "") + " · " + String(root.selectedNode.intervention_label || "")
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: root.opColor(root.selectedNode.op)
                                }
                            }

                            Rectangle {
                                visible: root.activeRibbon.length > 0
                                height: 16; width: tokCntLbl.implicitWidth + 10; radius: 3
                                color: root.cellCol; border.width: 1; border.color: root.borderCol
                                Text {
                                    id: tokCntLbl; anchors.centerIn: parent
                                    text: qsTr("%1 TOK").arg(root.activeRibbon.length)
                                    font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted
                                }
                            }

                            Rectangle {
                                visible: root.bifurcationCount > 0
                                height: 16; width: bifCntLbl.implicitWidth + 10; radius: 3
                                color: Qt.rgba(0.96, 0.62, 0.04, 0.18)
                                border.width: 1; border.color: "#F59E0B"
                                Text {
                                    id: bifCntLbl; anchors.centerIn: parent
                                    text: qsTr("◆ %1 BIFURCATIONS").arg(root.bifurcationCount)
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: "#FDE68A"
                                }
                            }

                            Item { Layout.fillWidth: true }

                            Text {
                                text: qsTr("Click column to inspect · Click chip to stage counterfactual fork")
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

                        // Synchronized lane heights (exact pixel match between left rail & all columns)
                        readonly property real laneScale: Math.min(1.16, Math.max(0.84, (height - 16) / 338.0))
                        readonly property int lane4H: Math.round(44 * laneScale)
                        readonly property int lane3H: Math.round(78 * laneScale)
                        readonly property int lane2H: Math.round(78 * laneScale)
                        readonly property int lane1H: Math.round(72 * laneScale)
                        readonly property int lane0H: Math.round(58 * laneScale)
                        readonly property int totalLanesH: lane4H + lane3H + lane2H + lane1H + lane0H + 4
                        readonly property int colWidth: 92

                        RowLayout {
                            anchors.fill: parent
                            spacing: 0

                            // ── FIXED LEFT LANE-HEADER RAIL (116px) ─────────────────────────────
                            Rectangle {
                                Layout.preferredWidth: 116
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
                                    y: Math.max(4, Math.floor((parent.height - ribbonBody.totalLanesH - 12) * 0.5))
                                    spacing: 0

                                    // Lane 4 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane4H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 9
                                            spacing: 1
                                            Text { text: "L4 · EPISTEMIC"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#94A3B8" }
                                            Text { text: "R^H SPLIT · OOB"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 3 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane3H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 9
                                            spacing: 1
                                            Text { text: "L3 · LATENT / ξ"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#A78BFA" }
                                            Text { text: "S−R · VER · ξ-XENO"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 2 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane2H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 9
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
                                            anchors.left: parent.left; anchors.leftMargin: 9
                                            spacing: 1
                                            Text { text: "L1 · RIVALS"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#38BDF8" }
                                            Text { text: "LM HEAD PROB"; font.family: "monospace"; font.pixelSize: 8; color: theme.textMuted }
                                        }
                                    }
                                    Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.7 }

                                    // Lane 0 Header
                                    Item {
                                        width: parent.width; height: ribbonBody.lane0H
                                        Column {
                                            anchors.verticalCenter: parent.verticalCenter
                                            anchors.left: parent.left; anchors.leftMargin: 9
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

                                        // Subtle column selection / bifurcation vertical highlight
                                        Rectangle {
                                            anchors.fill: parent
                                            color: tokCol.isColSelected
                                                   ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.08)
                                                   : (tokCol.isBif ? Qt.rgba(0.96, 0.62, 0.04, 0.03) : "transparent")
                                        }
                                        // Right subtle hairline
                                        Rectangle {
                                            anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right
                                            width: 1; color: root.borderCol; opacity: 0.32
                                        }

                                        // Background column click selector
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                if (root.selectedTokenPos !== tokCol.tokPos) {
                                                    root.selectedTokenPos = tokCol.tokPos
                                                    root.selectedChip = null
                                                }
                                            }
                                        }

                                        Column {
                                            anchors.left: parent.left
                                            anchors.right: parent.right
                                            y: Math.max(4, Math.floor((parent.height - ribbonBody.totalLanesH - 12) * 0.5))
                                            spacing: 0

                                            // ── LANE 4: EPISTEMIC BAR + OOB % ──────────────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane4H
                                                Column {
                                                    anchors.centerIn: parent
                                                    width: parent.width - 10
                                                    spacing: 4
                                                    Rectangle {
                                                        width: parent.width; height: 9; radius: 2
                                                        color: root.cellCol; border.width: 1; border.color: root.borderCol
                                                        clip: true
                                                        Row {
                                                            anchors.fill: parent; anchors.margins: 1
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.verbalS / tokCol.shareSum); color: "#38BDF8" }
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.sinkS / tokCol.shareSum); color: "#64748B" }
                                                            Rectangle { height: parent.height; width: parent.width * (tokCol.knownS / tokCol.shareSum); color: "#10B981" }
                                                            Rectangle {
                                                                height: parent.height
                                                                width: Math.max(0, parent.width - parent.width * ((tokCol.verbalS + tokCol.sinkS + tokCol.knownS) / tokCol.shareSum))
                                                                color: "#F59E0B"
                                                            }
                                                        }
                                                    }
                                                    Text {
                                                        anchors.horizontalCenter: parent.horizontalCenter
                                                        text: "OOB " + Math.round(tokCol.oobVal * 100) + "%"
                                                        font.family: "monospace"; font.pixelSize: 8; font.bold: tokCol.oobVal >= 0.5
                                                        color: root.oobColor(tokCol.oobVal)
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 3: LATENT / ξ CHIPS (BLANK WHEN EMPTY) ────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane3H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 3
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
                                                            height: 30
                                                            radius: 3
                                                            color: chipSel
                                                                   ? Qt.rgba(cCol.r, cCol.g, cCol.b, 0.34)
                                                                   : Qt.rgba(cCol.r, cCol.g, cCol.b, 0.16)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? "#FFFFFF" : cCol

                                                            Column {
                                                                anchors.verticalCenter: parent.verticalCenter
                                                                anchors.left: parent.left; anchors.right: parent.right
                                                                anchors.leftMargin: 5; anchors.rightMargin: 5
                                                                spacing: 1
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
                                                                    root.selectedChip = { lane: 3, pos: tokCol.tokPos, item: latChip.modelData }
                                                                    customTargetField.text = ""
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 2: VETOED CHIPS (BLANK WHEN EMPTY) ────────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane2H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 3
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
                                                            height: 30
                                                            radius: 3
                                                            color: chipSel
                                                                   ? Qt.rgba(cCol.r, cCol.g, cCol.b, 0.34)
                                                                   : Qt.rgba(cCol.r, cCol.g, cCol.b, 0.16)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? "#FFFFFF" : cCol

                                                            Column {
                                                                anchors.verticalCenter: parent.verticalCenter
                                                                anchors.left: parent.left; anchors.right: parent.right
                                                                anchors.leftMargin: 5; anchors.rightMargin: 5
                                                                spacing: 1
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
                                                                    root.selectedChip = { lane: 2, pos: tokCol.tokPos, item: vetoChip.modelData }
                                                                    customTargetField.text = ""
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 1: SURFACE RIVALS (BLANK WHEN EMPTY) ──────
                                            Item {
                                                width: parent.width; height: ribbonBody.lane1H
                                                clip: true
                                                Column {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    anchors.left: parent.left; anchors.right: parent.right
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    spacing: 3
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
                                                            height: 24
                                                            radius: 3
                                                            color: chipSel
                                                                   ? Qt.rgba(0.22, 0.74, 0.97, 0.34)
                                                                   : Qt.rgba(0.22, 0.74, 0.97, 0.15)
                                                            border.width: chipSel ? 2 : 1
                                                            border.color: chipSel ? "#FFFFFF" : "#38BDF8"

                                                            RowLayout {
                                                                anchors.fill: parent; anchors.leftMargin: 5; anchors.rightMargin: 5
                                                                spacing: 3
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
                                                                    color: "#7DD3FC"
                                                                }
                                                            }
                                                            MouseArea {
                                                                anchors.fill: parent
                                                                cursorShape: Qt.PointingHandCursor
                                                                onClicked: {
                                                                    root.selectedTokenPos = tokCol.tokPos
                                                                    root.selectedChip = { lane: 1, pos: tokCol.tokPos, item: rivalChip.modelData }
                                                                    customTargetField.text = ""
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            Rectangle { width: parent.width; height: 1; color: root.borderCol; opacity: 0.45 }

                                            // ── LANE 0: EMITTED TOKEN PILL (ENTROPY TINT + BIF) ─
                                            Item {
                                                width: parent.width; height: ribbonBody.lane0H
                                                Rectangle {
                                                    readonly property real entNorm: Math.min(1.0, Math.max(0.0, tokCol.entVal / 3.5))
                                                    anchors.fill: parent
                                                    anchors.leftMargin: 4; anchors.rightMargin: 4
                                                    anchors.topMargin: 5; anchors.bottomMargin: 5
                                                    radius: 4
                                                    color: tokCol.isColSelected
                                                           ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.28)
                                                           : Qt.rgba(
                                                                 0.11 + entNorm * 0.24,
                                                                 0.09 + entNorm * 0.10,
                                                                 0.18 - entNorm * 0.06,
                                                                 0.92)
                                                    border.width: tokCol.isColSelected ? 2 : 1
                                                    border.color: tokCol.isColSelected
                                                                  ? root.accentCol
                                                                  : (tokCol.isBif ? "#F59E0B" : root.borderCol)

                                                    Column {
                                                        anchors.fill: parent; anchors.margins: 4; spacing: 1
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
                                                                color: "#F59E0B"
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
            // RIGHT-HAND SIDEBAR (~28% width, min 280px): TELEMETRY + FORK LAUNCHER + CTRL DIFF
            // ═══════════════════════════════════════════════════════════════════════════════════
            Rectangle {
                Layout.preferredWidth: Math.max(292, Math.min(404, Math.round(root.width * 0.28)))
                Layout.minimumWidth: 280
                Layout.fillHeight: true
                color: root.panelCol

                Rectangle {
                    anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.left: parent.left
                    width: 1; color: root.borderCol
                }

                ScrollView {
                    anchors.fill: parent
                    anchors.leftMargin: 1
                    clip: true
                    contentWidth: availableWidth

                    ColumnLayout {
                        width: parent.width - 16
                        x: 8
                        y: 8
                        spacing: 8

                        // ── SECTION 1: SELECTED TOKEN TELEMETRY ─────────────────────────────────
                        Rectangle {
                            Layout.fillWidth: true
                            implicitHeight: sec1Col.implicitHeight + 14
                            radius: root.cornerRadius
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
                                        height: 15; width: posBadgeTxt.implicitWidth + 8; radius: 2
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
                                        height: 15; width: bifTagTxt.implicitWidth + 8; radius: 2
                                        color: Qt.rgba(0.96, 0.62, 0.04, 0.20)
                                        border.width: 1; border.color: "#F59E0B"
                                        Text {
                                            id: bifTagTxt; anchors.centerIn: parent
                                            text: "◆ BIFURCATION"
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: "#FDE68A"
                                        }
                                    }
                                }

                                // Token string & ID strip
                                Rectangle {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 26
                                    radius: 3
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
                                            { k: "PROB",    v: root.selectedTokenPos >= 0 ? (Number(root.selectedTokenData.prob || 0) * 100).toFixed(1) + "%" : "—", c: "#38BDF8" },
                                            { k: "ENTROPY", v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.entropy || 0).toFixed(2) : "—",              c: root.secondaryCol },
                                            { k: "PPL",     v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.perplexity || 0).toFixed(2) : "—",           c: Number(root.selectedTokenData.perplexity || 0) > 50 ? "#F87171" : theme.textPrimary },
                                            { k: "BIF",     v: root.selectedTokenPos >= 0 ? Number(root.selectedTokenData.bifurcation_score || 0).toFixed(2) : "—",    c: Boolean(root.selectedTokenData.is_bifurcation) ? "#F59E0B" : theme.textMuted }
                                        ]
                                        delegate: Rectangle {
                                            required property var modelData
                                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 3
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
                                            text: root.selectedTokenPos >= 0
                                                  ? qsTr("OOB %1%").arg((energyBreakdownCol.oobSh * 100).toFixed(1))
                                                  : qsTr("OOB —")
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: root.selectedTokenPos >= 0 ? root.oobColor(energyBreakdownCol.oobSh) : theme.textMuted
                                        }
                                    }

                                    Rectangle {
                                        Layout.fillWidth: true; height: 9; radius: 2
                                        color: root.groundCol; border.width: 1; border.color: root.borderCol
                                        clip: true
                                        Row {
                                            anchors.fill: parent; anchors.margins: 1
                                            visible: root.selectedTokenPos >= 0
                                            Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.vSh / energyBreakdownCol.totSh); color: "#38BDF8" }
                                            Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.sSh / energyBreakdownCol.totSh); color: "#64748B" }
                                            Rectangle { height: parent.height; width: parent.width * (energyBreakdownCol.kSh / energyBreakdownCol.totSh); color: "#10B981" }
                                            Rectangle {
                                                height: parent.height
                                                width: Math.max(0, parent.width - parent.width * ((energyBreakdownCol.vSh + energyBreakdownCol.sSh + energyBreakdownCol.kSh) / energyBreakdownCol.totSh))
                                                color: "#F59E0B"
                                            }
                                        }
                                    }

                                    GridLayout {
                                        Layout.fillWidth: true; columns: 2; columnSpacing: 6; rowSpacing: 1
                                        Row {
                                            spacing: 4
                                            Rectangle { width: 6; height: 6; radius: 1; color: "#38BDF8"; anchors.verticalCenter: parent.verticalCenter }
                                            Text { text: qsTr("Verbal %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.vSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: "#7DD3FC" }
                                        }
                                        Row {
                                            spacing: 4
                                            Rectangle { width: 6; height: 6; radius: 1; color: "#64748B"; anchors.verticalCenter: parent.verticalCenter }
                                            Text { text: qsTr("Sink %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.sSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: "#94A3B8" }
                                        }
                                        Row {
                                            spacing: 4
                                            Rectangle { width: 6; height: 6; radius: 1; color: "#10B981"; anchors.verticalCenter: parent.verticalCenter }
                                            Text { text: qsTr("Known %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.kSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: "#6EE7B7" }
                                        }
                                        Row {
                                            spacing: 4
                                            Rectangle { width: 6; height: 6; radius: 1; color: "#F59E0B"; anchors.verticalCenter: parent.verticalCenter }
                                            Text { text: qsTr("Unexp %1%").arg(root.selectedTokenPos >= 0 ? (energyBreakdownCol.uSh * 100).toFixed(0) : "—"); font.family: "monospace"; font.pixelSize: 8; color: "#FCD34D" }
                                        }
                                    }
                                }
                            }
                        }

                        // ── SECTION 2: COUNTERFACTUAL FORK LAUNCHER ─────────────────────────────
                        Rectangle {
                            Layout.fillWidth: true
                            implicitHeight: sec2Col.implicitHeight + 14
                            radius: root.cornerRadius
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
                                    radius: 3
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
                                                width: 16; height: 16; radius: 2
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

                                // Custom target concept / direction input (crisp custom input)
                                Rectangle {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 26
                                    radius: 3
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
                                    Slider {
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
                                    Repeater {
                                        model: [16, 32, 64]
                                        delegate: LoomPill {
                                            required property int modelData
                                            implicitHeight: 20; height: 20
                                            text: String(modelData)
                                            active: root.forkMaxTokens === modelData
                                            activeColor: root.secondaryCol
                                            onClicked: root.forkMaxTokens = modelData
                                        }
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
                                        Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 3
                                        readonly property bool canRun: parent.hasSurfaceTarget
                                        opacity: canRun ? 1.0 : 0.42
                                        color: surfMa.containsMouse && canRun
                                               ? Qt.rgba(0.22, 0.74, 0.97, 0.30)
                                               : Qt.rgba(0.22, 0.74, 0.97, 0.16)
                                        border.width: 1; border.color: "#38BDF8"
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                            Text { text: qsTr("FORK SURFACE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#7DD3FC" }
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
                                        Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 3
                                        readonly property bool canRun: parent.hasDirectionTarget
                                        opacity: canRun ? 1.0 : 0.42
                                        color: koMa.containsMouse && canRun
                                               ? Qt.rgba(0.96, 0.62, 0.04, 0.30)
                                               : Qt.rgba(0.96, 0.62, 0.04, 0.16)
                                        border.width: 1; border.color: "#F59E0B"
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                            Text { text: qsTr("FORK KNOCKOUT"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#FDE68A" }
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
                                        Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 3
                                        readonly property bool canRun: parent.hasDirectionTarget
                                        opacity: canRun ? 1.0 : 0.42
                                        color: rescMa.containsMouse && canRun
                                               ? Qt.rgba(0.20, 0.83, 0.60, 0.30)
                                               : Qt.rgba(0.20, 0.83, 0.60, 0.16)
                                        border.width: 1; border.color: "#34D399"
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8
                                            Text { text: qsTr("FORK RESCUE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#6EE7B7" }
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

                        // ── SECTION 3: CAUSAL vs. MATCHED-NORM NULL CONTROL DIFF ────────────────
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
                            radius: root.cornerRadius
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
                                        color: diffCard.hasPair ? (diffCard.clears ? "#34D399" : "#94A3B8") : theme.textMuted
                                    }
                                    Item { Layout.fillWidth: true }
                                    Rectangle {
                                        visible: diffCard.hasPair
                                        height: 16; width: verdictTxt.implicitWidth + 10; radius: 3
                                        color: diffCard.clears
                                               ? Qt.rgba(0.06, 0.73, 0.51, 0.22)
                                               : Qt.rgba(0.39, 0.45, 0.55, 0.22)
                                        border.width: 1
                                        border.color: diffCard.clears ? "#34D399" : "#64748B"
                                        Text {
                                            id: verdictTxt; anchors.centerIn: parent
                                            text: diffCard.clears ? qsTr("CLEARS CONTROL") : qsTr("NOISE FLOOR")
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: diffCard.clears ? "#6EE7B7" : "#CBD5E1"
                                        }
                                    }
                                }

                                // Quantitative Divergence Strip (KL Δ & Causal Ratio)
                                RowLayout {
                                    visible: diffCard.hasPair
                                    Layout.fillWidth: true; spacing: 4

                                    Rectangle {
                                        Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 3
                                        color: root.groundCol; border.width: 1; border.color: root.opColor(diffCard.cNode.op)
                                        Column {
                                            anchors.centerIn: parent; spacing: 1
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: "CAUSAL KL Δ"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.cKl.toFixed(3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.opColor(diffCard.cNode.op) }
                                        }
                                    }
                                    Rectangle {
                                        Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 3
                                        color: root.groundCol; border.width: 1; border.color: "#475569"
                                        Column {
                                            anchors.centerIn: parent; spacing: 1
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: "CTRL KL Δ"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.nKl.toFixed(3); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#94A3B8" }
                                        }
                                    }
                                    Rectangle {
                                        Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.preferredHeight: 32; radius: 3
                                        color: diffCard.clears ? Qt.rgba(0.06, 0.73, 0.51, 0.14) : root.groundCol
                                        border.width: 1; border.color: diffCard.clears ? "#34D399" : "#64748B"
                                        Column {
                                            anchors.centerIn: parent; spacing: 1
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: "RATIO"; font.family: "monospace"; font.pixelSize: 7; color: theme.textMuted }
                                            Text { anchors.horizontalCenter: parent.horizontalCenter; text: diffCard.ratioVal.toFixed(2) + "×"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: diffCard.clears ? "#6EE7B7" : "#CBD5E1" }
                                        }
                                    }
                                }

                                // Side-by-side CAUSAL vs NULL CTRL Continuation Text
                                RowLayout {
                                    visible: diffCard.hasPair
                                    Layout.fillWidth: true
                                    spacing: 6

                                    // CAUSAL column
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredWidth: 1
                                        Layout.alignment: Qt.AlignTop
                                        implicitHeight: Math.max(96, causalTextCol.implicitHeight + 12)
                                        radius: 3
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
                                                    color: cp > 50 ? "#F87171" : "#6EE7B7"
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

                                    // NULL CTRL column
                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredWidth: 1
                                        Layout.alignment: Qt.AlignTop
                                        implicitHeight: Math.max(96, ctrlTextCol.implicitHeight + 12)
                                        radius: 3
                                        color: root.groundCol
                                        border.width: 1
                                        border.color: "#475569"
                                        clip: true

                                        Rectangle {
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                            height: 2; color: "#64748B"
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
                                                    color: "#94A3B8"
                                                }
                                                Item { Layout.fillWidth: true }
                                                Text {
                                                    readonly property real np: Number(diffCard.nNode.mean_perplexity || 0)
                                                    text: "PPL " + np.toFixed(1)
                                                    font.family: "monospace"; font.pixelSize: 8; font.bold: np > 50
                                                    color: np > 50 ? "#F87171" : theme.textMuted
                                                }
                                            }
                                            Text {
                                                Layout.fillWidth: true
                                                text: String(diffCard.nNode.text || "").trim()
                                                font.family: "monospace"; font.pixelSize: 9
                                                color: "#CBD5E1"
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

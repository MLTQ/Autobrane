import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

ApplicationWindow {
    id: win
    width: 1440
    height: 920
    minimumWidth: 960
    minimumHeight: 620
    visible: true
    title: qsTr("Autobrane")
    color: win.groundCol

    Material.theme: Material.Dark
    Material.accent: win.accentCol
    Material.roundedScale: theme.radius

    // Smoothly animated active-tab runner theme palette
    property color groundCol: theme.ground
    property color panelCol: theme.panel
    property color cellCol: theme.cell
    property color borderCol: theme.border
    property color accentCol: theme.tabAccent
    property color secondaryCol: theme.tabSecondary
    property color accentFgCol: theme.tabAccentForeground

    Behavior on groundCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    Behavior on panelCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    Behavior on cellCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    Behavior on borderCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    Behavior on accentCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }
    Behavior on secondaryCol { ColorAnimation { duration: 220; easing.type: Easing.OutCubic } }

    property bool helpVisible: false
    property bool liveDrawerExpanded: false
    property string toastMessage: ""
    property bool toastIsError: false

    readonly property string activeModelTabId:
        (theme.activeTab > 0 && theme.activeTab < theme.tabs.length) ? theme.tabs[theme.activeTab].id : ""
    readonly property bool textInputFocused:
        win.activeFocusItem !== null && typeof win.activeFocusItem.selectByMouse === "boolean"

    // Jump directly to a specific model tab and optionally a sub-page index (e.g. 1 = AUTOBRANE)
    function jumpToModelSubPage(modelId, subPageIndex) {
        var idx = theme.indexForId(modelId)
        if (idx <= 0)
            return
        theme.activeTab = idx
        var ws = modelRepeater.itemAt(idx - 1)
        if (ws) {
            if (subPageIndex !== undefined && subPageIndex >= 0)
                ws.currentSubPage = subPageIndex
            ws.refreshAutobraneLocks()
        }
    }

    function setXenobraneSubView(idx) {
        theme.activeTab = 0
        xenoRoot.subView = idx
    }

    function setModelLensTab(modelId, lensIdx) {
        jumpToModelSubPage(modelId, 3)
        var idx = theme.indexForId(modelId)
        if (idx > 0) {
            var ws = modelRepeater.itemAt(idx - 1)
            if (ws) ws.setLensTab(lensIdx)
        }
    }

    Connections {
        target: engine
        function onToast(message, isError) {
            win.toastMessage = message
            win.toastIsError = isError
            toastTimer.restart()
        }
        function onLiveSnapshotChanged() {
            var ppls = engine.liveTokenPpls
            if (!ppls || ppls.length === 0) return
            var start = Math.max(0, ppls.length - 64)
            for (var i = start; i < ppls.length; ++i) {
                var item = ppls[i]
                if (item && item.id >= 0 && item.text && item.text.length > 0) {
                    globalTapScope.registerTokenText(item.id, String(item.text))
                }
            }
        }
        function onStatusChanged() {
            if (globalTapScope.lastModelKey !== engine.activeModel) {
                globalTapScope.lastModelKey = engine.activeModel
                globalTapScope.clearDynamicTokens()
            }
        }
    }

    // Single persistent global AF_UNIX TapScope collector — always bound to engine.tapSocketPath
    // so live taps from any model are captured with zero tab-switch socket races.
    TapScopeItem {
        id: globalTapScope
        property string lastModelKey: ""
        visible: false
        width: 1; height: 1
        socketPath: engine.tapSocketPath
        accentColor: win.accentCol
        vocabPath: {
            var mid = engine.activeModel.length > 0 ? engine.activeModel : win.activeModelTabId
            var b = (mid.length > 0 && engine.backends) ? engine.backends[mid] : null
            if (!b) return ""
            if (b.space_pack_present && b.space_pack_path) return String(b.space_pack_path)
            if (b.model_dir) return String(b.model_dir) + "/tokenizer.json"
            return ""
        }
    }

    Timer {
        id: toastTimer
        interval: 4200
        onTriggered: win.toastMessage = ""
    }

    // Keyboard-first Omarchy shortcuts (guarded when typing in text fields)
    Shortcut {
        sequence: "Space"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: engine.toggleServer(win.activeModelTabId)
    }
    Shortcut {
        sequence: "L"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && engine.connected && win.activeModelTabId.length > 0 && !engine.swapping
        onActivated: engine.toggleModelLoaded(win.activeModelTabId)
    }
    Shortcut {
        sequence: "R"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && !engine.serverBusy
        onActivated: engine.restartServer(win.activeModelTabId)
    }
    Shortcut {
        sequence: "O"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.liveDrawerExpanded = !win.liveDrawerExpanded
    }
    Shortcut {
        sequence: "0"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && engine.connected && win.activeModelTabId.length > 0
        onActivated: engine.resetSteering(win.activeModelTabId)
    }
    Shortcut { sequence: "?"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: win.helpVisible = !win.helpVisible }
    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: {
            if (win.helpVisible) win.helpVisible = false
            else if (win.contentItem) win.contentItem.forceActiveFocus()
        }
    }
    Shortcut { sequence: "Q"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: Qt.quit() }
    Shortcut { sequence: "Ctrl+R"; context: Qt.ApplicationShortcut; onActivated: engine.refreshAll() }
    Shortcut { sequence: "1"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 0 }
    Shortcut { sequence: "2"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 1 }
    Shortcut { sequence: "3"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 2 }
    Shortcut { sequence: "4"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 3 }
    Shortcut { sequence: "5"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 4 }
    Shortcut { sequence: "6"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 5 }
    Shortcut { sequence: "7"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 6 }
    Shortcut { sequence: "8"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: theme.activeTab = 7 }

    // Right-to-left languages mirror the window; Translator sets Qt.application.layoutDirection.
    Item {
        anchors.fill: parent
        LayoutMirroring.enabled: Qt.application.layoutDirection === Qt.RightToLeft
        LayoutMirroring.childrenInherit: true

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            // ── TOP-LEVEL LOGO-ONLY TAB BAR ───────────────────────────────────────────────────────
            Rectangle {
                id: topBar
                Layout.fillWidth: true
                Layout.preferredHeight: 54
                color: win.panelCol
                border.width: 0

                Rectangle {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    height: 1
                    color: win.borderCol
                }

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 12
                    anchors.rightMargin: 12
                    spacing: 8

                    // 8 Model Logo-Only Tabs (Tab 0 = Xenobrane, Tabs 1..7 = 7 Frontier Models)
                    Row {
                        spacing: 6
                        Layout.alignment: Qt.AlignVCenter

                        Repeater {
                            model: theme.tabs
                            delegate: Item {
                                id: tabBtn
                                width: 52
                                height: 42
                                readonly property bool selected: theme.activeTab === modelData.index
                                readonly property bool isXeno: modelData.isXenobrane
                                readonly property var mInfo: (!isXeno && engine.backends && engine.backends[modelData.id]) ? engine.backends[modelData.id] : null
                                readonly property bool isLoaded: !isXeno && (engine.activeModel === modelData.id || Boolean(mInfo && mInfo.telemetry && mInfo.telemetry.loaded))
                                readonly property bool isSwappingTarget: !isXeno && engine.swapping && engine.activeOperation.indexOf(modelData.id) >= 0
                                readonly property int armedPins: isXeno ? 0 : Number((mInfo && mInfo.armed_sculpt_locks) || 0)
                                readonly property color tabAcc: modelData.accent

                                Rectangle {
                                    anchors.fill: parent
                                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                                    color: tabBtn.selected
                                           ? Qt.rgba(tabBtn.tabAcc.r, tabBtn.tabAcc.g, tabBtn.tabAcc.b, 0.20)
                                           : (tabHover.hovered ? Qt.rgba(1, 1, 1, 0.06) : "transparent")
                                    border.width: tabBtn.selected ? 1.5 : 1
                                    border.color: tabBtn.selected
                                                  ? tabBtn.tabAcc
                                                  : (tabHover.hovered ? win.borderCol : "transparent")

                                    Behavior on color { ColorAnimation { duration: 150 } }
                                    Behavior on border.color { ColorAnimation { duration: 150 } }

                                    // Active bottom accent bar
                                    Rectangle {
                                        visible: tabBtn.selected
                                        anchors.horizontalCenter: parent.horizontalCenter
                                        anchors.bottom: parent.bottom
                                        anchors.bottomMargin: 2
                                        width: 24
                                        height: 2.5
                                        radius: 1.5
                                        color: tabBtn.tabAcc
                                    }

                                    // Crisp SVG Model Logo ONLY (never runner nicknames!)
                                    Image {
                                        anchors.centerIn: parent
                                        width: 28
                                        height: 28
                                        source: modelData.logo
                                        sourceSize: Qt.size(56, 56)
                                        smooth: true
                                        mipmap: true
                                        opacity: tabBtn.selected || tabHover.hovered ? 1.0 : 0.78
                                        Behavior on opacity { NumberAnimation { duration: 140 } }
                                    }

                                    // Live status dot (top-right): loaded (bright emerald) or swapping (amber)
                                    Rectangle {
                                        visible: tabBtn.isLoaded || tabBtn.isSwappingTarget
                                        width: 8
                                        height: 8
                                        radius: 4
                                        anchors.top: parent.top
                                        anchors.right: parent.right
                                        anchors.topMargin: 4
                                        anchors.rightMargin: 4
                                        color: tabBtn.isSwappingTarget ? "#F59E0B" : "#22C55E"
                                        border.width: 1
                                        border.color: win.panelCol
                                    }

                                    // Armed sculpt pins badge (bottom-right)
                                    Rectangle {
                                        visible: tabBtn.armedPins > 0
                                        height: 14
                                        width: Math.max(14, pinBadgeTxt.implicitWidth + 6)
                                        radius: 7
                                        anchors.bottom: parent.bottom
                                        anchors.right: parent.right
                                        anchors.bottomMargin: 3
                                        anchors.rightMargin: 3
                                        color: "#F59E0B"
                                        Text {
                                            id: pinBadgeTxt
                                            anchors.centerIn: parent
                                            text: tabBtn.armedPins
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#070912"
                                        }
                                    }
                                }

                                // Separator line right after Tab 0 (Xenobrane)
                                Rectangle {
                                    visible: tabBtn.isXeno
                                    width: 1
                                    height: 24
                                    anchors.verticalCenter: parent.verticalCenter
                                    anchors.left: parent.right
                                    anchors.leftMargin: 3
                                    color: win.borderCol
                                }

                                HoverHandler { id: tabHover }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: theme.activeTab = modelData.index
                                }

                                ToolTip.visible: tabHover.hovered
                                ToolTip.delay: 220
                                ToolTip.text: {
                                    var tip = modelData.displayName
                                    if (tabBtn.isLoaded) tip += " · " + qsTr("Loaded")
                                    else if (tabBtn.isSwappingTarget) tip += " · " + qsTr("Swapping…")
                                    if (tabBtn.armedPins > 0) tip += " · " + qsTr("%n pins", "", tabBtn.armedPins)
                                    return tip
                                }
                            }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    // Dynamic Hardware Summary Pill (zero hardcoded GPU/CPU names!)
                    Rectangle {
                        Layout.preferredHeight: 30
                        Layout.preferredWidth: hwRow.implicitWidth + 18
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: win.cellCol
                        border.width: 1
                        border.color: win.borderCol

                        Row {
                            id: hwRow
                            anchors.centerIn: parent
                            spacing: 10

                            Row {
                                spacing: 5
                                anchors.verticalCenter: parent.verticalCenter
                                Rectangle {
                                    width: 7; height: 7; radius: 3.5
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: engine.serverBusy || engine.swapping
                                           ? "#F59E0B"
                                           : (engine.connected
                                              ? (engine.activeModel.length > 0 ? "#22C55E" : "#38BDF8")
                                              : "#EF4444")
                                }
                                Text {
                                    text: engine.serverBusy
                                          ? qsTr("Switching…")
                                          : (engine.connected
                                             ? (engine.swapping
                                                ? qsTr("Swapping")
                                                : (engine.activeModel.length > 0
                                                   ? qsTr("API :8010 · %1").arg(engine.activeModel)
                                                   : qsTr("API :8010 · Unloaded")))
                                             : qsTr("Server Offline"))
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: true
                                    color: engine.connected ? theme.textPrimary : "#F87171"
                                }
                            }

                            Text {
                                visible: engine.primaryGpuName.length > 0
                                text: {
                                    var _l = translator.language
                                    var usedGb = (engine.primaryVramUsedMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1)
                                    var totGb = (engine.primaryVramTotalMb / 1024.0).toLocaleString(Qt.locale(), 'f', 1)
                                    return engine.primaryGpuName + " " + usedGb + "/" + totGb + " GB"
                                }
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: theme.textMuted
                            }

                            Text {
                                visible: engine.hasSidecarGpu && engine.sidecarGpuName.length > 0
                                text: "+ " + engine.sidecarGpuName
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: win.secondaryCol
                            }

                            Text {
                                visible: engine.hostRamTotalMb > 0
                                text: {
                                    var _l = translator.language
                                    var usedGb = (engine.hostRamUsedMb / 1024.0).toLocaleString(Qt.locale(), 'f', 0)
                                    var totGb = (engine.hostRamTotalMb / 1024.0).toLocaleString(Qt.locale(), 'f', 0)
                                    return qsTr("RAM %1/%2 GB").arg(usedGb).arg(totGb)
                                }
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: theme.textMuted
                            }
                        }
                    }

                    // Active-Model LOAD (L) / UNLOAD (L) quick action (visible on model tabs when server online)
                    Rectangle {
                        id: loadBtn
                        visible: engine.connected && win.activeModelTabId.length > 0
                        readonly property var curInfo: (win.activeModelTabId.length > 0 && engine.backends) ? engine.backends[win.activeModelTabId] : null
                        readonly property bool tabLoaded: win.activeModelTabId.length > 0 &&
                                                          (engine.activeModel === win.activeModelTabId || Boolean(curInfo && curInfo.telemetry && curInfo.telemetry.loaded))
                        Layout.preferredHeight: 30
                        Layout.preferredWidth: loadBtnLbl.implicitWidth + 16
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: engine.swapping
                               ? Qt.rgba(0.96, 0.62, 0.04, 0.18)
                               : (loadBtn.tabLoaded ? win.cellCol : Qt.rgba(0.13, 0.77, 0.37, 0.18))
                        border.width: 1
                        border.color: engine.swapping ? "#F59E0B" : (loadBtn.tabLoaded ? win.borderCol : "#22C55E")

                        Text {
                            id: loadBtnLbl
                            anchors.centerIn: parent
                            text: engine.swapping
                                  ? qsTr("LOADING…")
                                  : (loadBtn.tabLoaded ? qsTr("UNLOAD (L)") : qsTr("LOAD (L)"))
                            font.family: "monospace"
                            font.pixelSize: 10
                            font.bold: true
                            color: engine.swapping ? "#FDE68A" : (loadBtn.tabLoaded ? theme.textPrimary : "#86EFAC")
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: engine.swapping ? Qt.ArrowCursor : Qt.PointingHandCursor
                            enabled: !engine.swapping
                            onClicked: engine.toggleModelLoaded(win.activeModelTabId)
                        }
                        HoverHandler { id: loadBtnHover }
                        ToolTip.visible: loadBtnHover.hovered
                        ToolTip.text: loadBtn.tabLoaded
                                      ? qsTr("Unload active model to 0 B GPU VRAM (L)")
                                      : qsTr("Load %1 into VRAM while keeping server running (L)").arg(win.activeModelTabId)
                    }

                    // Unload All (0 B VRAM) quick action (visible whenever a model holds VRAM or on Xenobrane tab)
                    Rectangle {
                        visible: engine.connected && (engine.activeModel.length > 0 || win.activeModelTabId.length === 0)
                        Layout.preferredHeight: 30
                        Layout.preferredWidth: unloadLbl.implicitWidth + 14
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: engine.activeModel.length > 0 ? Qt.rgba(0.94, 0.27, 0.27, 0.16) : win.cellCol
                        border.width: 1
                        border.color: engine.activeModel.length > 0 ? "#EF4444" : win.borderCol

                        Text {
                            id: unloadLbl
                            anchors.centerIn: parent
                            text: qsTr("0 B VRAM")
                            font.family: "monospace"
                            font.pixelSize: 10
                            font.bold: true
                            color: engine.activeModel.length > 0 ? "#FCA5A5" : theme.textMuted
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: engine.unloadAll()
                        }
                        ToolTip.visible: unloadHover.hovered
                        ToolTip.text: qsTr("Unload active model and keep API online at 0 B GPU VRAM")
                        HoverHandler { id: unloadHover }
                    }

                    // Start Server (Unloaded) / Stop Server (Space) master daemon button
                    Rectangle {
                        Layout.preferredHeight: 30
                        Layout.preferredWidth: srvBtnLbl.implicitWidth + 18
                        radius: Math.min(5, theme.radius > 0 ? theme.radius : 5)
                        color: engine.serverBusy
                               ? Qt.rgba(0.96, 0.62, 0.04, 0.20)
                               : (engine.connected ? Qt.rgba(0.94, 0.27, 0.27, 0.14) : win.accentCol)
                        border.width: 1
                        border.color: engine.serverBusy
                                      ? "#F59E0B"
                                      : (engine.connected ? "#EF4444" : win.accentCol)

                        Text {
                            id: srvBtnLbl
                            anchors.centerIn: parent
                            text: engine.serverBusy
                                  ? qsTr("WAIT…")
                                  : (engine.connected
                                     ? qsTr("STOP (Space)")
                                     : (engine.startUnloaded ? qsTr("START UNLOADED") : qsTr("START (Space)")))
                            font.family: "monospace"
                            font.pixelSize: 10
                            font.bold: true
                            color: engine.serverBusy
                                   ? "#FDE68A"
                                   : (engine.connected ? "#FECACA" : win.accentFgCol)
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: engine.serverBusy ? Qt.ArrowCursor : Qt.PointingHandCursor
                            enabled: !engine.serverBusy
                            onClicked: engine.toggleServer(win.activeModelTabId)
                        }
                        HoverHandler { id: srvBtnHover }
                        ToolTip.visible: srvBtnHover.hovered
                        ToolTip.text: engine.connected
                                      ? qsTr("Stop autobrane-serve daemon and free all GPU VRAM (Space) · Press R to restart")
                                      : (engine.startUnloaded
                                         ? qsTr("Start autobrane-serve API (:8010 + legacy ports) with all models unloaded / 0 B VRAM (Space)")
                                         : qsTr("Start autobrane-serve and load active tab model (Space)"))
                    }

                    // Keyboard Shortcuts (?) trigger
                    Rectangle {
                        Layout.preferredHeight: 30
                        Layout.preferredWidth: 30
                        radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                        color: win.helpVisible ? win.accentCol : win.cellCol
                        border.width: 1
                        border.color: win.helpVisible ? win.accentCol : win.borderCol
                        Text {
                            anchors.centerIn: parent
                            text: "?"
                            font.family: "monospace"
                            font.pixelSize: 12
                            font.bold: true
                            color: win.helpVisible ? win.accentFgCol : theme.textPrimary
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: win.helpVisible = !win.helpVisible
                        }
                        HoverHandler { id: helpHover }
                        ToolTip.visible: helpHover.hovered
                        ToolTip.text: qsTr("Keyboard Shortcuts (?)")
                    }
                }
            }

            // ── MAIN WORKSPACE STACK (Tab 0 = Xenobrane, Tabs 1..7 = Model Workspaces) ───────────
            StackLayout {
                id: rootStack
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: theme.activeTab

                XenobraneRootTab {
                    id: xenoRoot
                    groundCol: win.groundCol
                    panelCol: win.panelCol
                    cellCol: win.cellCol
                    borderCol: win.borderCol
                    accentCol: win.accentCol
                    secondaryCol: win.secondaryCol
                    accentFgCol: win.accentFgCol
                    onNavigateToModelAutobrane: function(modelId) {
                        win.jumpToModelSubPage(modelId, 1)
                    }
                }

                Repeater {
                    id: modelRepeater
                    model: theme.tabs.slice(1)
                    delegate: ModelWorkspace {
                        modelId: modelData.id
                        displayName: modelData.displayName
                        logoPath: modelData.logo
                        tabIndex: modelData.index
                        isActive: theme.activeTab === modelData.index
                        tapSource: globalTapScope
                        groundCol: modelData.ground
                        panelCol: modelData.panel
                        cellCol: modelData.cell
                        borderCol: modelData.border
                        accentCol: modelData.accent
                        secondaryCol: modelData.secondary
                        accentFgCol: modelData.accentForeground
                    }
                }
            }

            // ── PERSISTENT COLLAPSIBLE LIVE OUTPUT DRAWER (O) ────────────────────────────────────
            LiveOutputDrawer {
                id: liveDrawer
                Layout.fillWidth: true
                expanded: win.liveDrawerExpanded
                onExpandedChanged: if (win.liveDrawerExpanded !== expanded) win.liveDrawerExpanded = expanded
                groundCol: win.groundCol
                panelCol: win.panelCol
                cellCol: win.cellCol
                borderCol: win.borderCol
                accentCol: win.accentCol
                secondaryCol: win.secondaryCol
            }
        }

        // Toast Notification Pill
        Rectangle {
            visible: win.toastMessage.length > 0
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 18
            height: 34
            width: Math.min(parent.width - 48, toastTxt.implicitWidth + 28)
            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
            color: win.toastIsError ? "#3B1219" : win.panelCol
            border.width: 1
            border.color: win.toastIsError ? "#EF4444" : win.accentCol
            z: 90

            Text {
                id: toastTxt
                anchors.centerIn: parent
                text: win.toastMessage
                font.family: "monospace"
                font.pixelSize: 11
                color: win.toastIsError ? "#FECACA" : theme.textPrimary
                elide: Text.ElideRight
                width: Math.min(implicitWidth, parent.width - 20)
            }
        }

        // Omarchy `?` Keyboard Shortcuts Overlay
        ShortcutsOverlay {
            anchors.fill: parent
            visible: win.helpVisible
            panelCol: win.panelCol
            cellCol: win.cellCol
            borderCol: win.borderCol
            accentCol: win.accentCol
            onCloseRequested: win.helpVisible = false
            z: 100
        }
    }
}

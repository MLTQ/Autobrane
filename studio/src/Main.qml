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

    Material.theme: theme.lightMode ? Material.Light : Material.Dark
    Material.accent: win.accentCol
    Material.roundedScale: Material.NotRounded

    readonly property color groundCol: theme.ground
    readonly property color wellCol: theme.well
    readonly property color panelCol: theme.panel
    readonly property color cellCol: theme.cell
    readonly property color borderCol: theme.border
    readonly property color accentCol: theme.tabAccent
    readonly property color secondaryCol: theme.tabSecondary
    readonly property color accentFgCol: theme.invertedFg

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
        enabled: !win.textInputFocused && !(win.activeFocusItem instanceof AbstractButton) && !win.helpVisible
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
        sequence: "D"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: theme.toggleLightMode()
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

            StudioBar {
                Layout.fillWidth: true
                accent: win.accentCol
                modelId: win.activeModelTabId
                helpOpen: win.helpVisible
                onToggleHelp: win.helpVisible = !win.helpVisible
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
                        groundCol: win.groundCol
                        panelCol: win.panelCol
                        cellCol: win.cellCol
                        borderCol: win.borderCol
                        accentCol: modelData.accent
                        secondaryCol: modelData.secondary
                        accentFgCol: win.accentFgCol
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

        // Sharp 0px Carbon-Ink Toast Notification
        Rectangle {
            visible: win.toastMessage.length > 0
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 36
            height: 32
            width: Math.min(parent.width - 48, toastTxt.implicitWidth + 28)
            radius: 0
            color: theme.tooltipBg
            border.width: 1
            border.color: win.toastIsError ? theme.crimson : theme.tooltipBorder
            z: 90

            Rectangle {
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: 3
                color: win.toastIsError ? theme.crimson : win.accentCol
            }

            Text {
                id: toastTxt
                anchors.centerIn: parent
                text: win.toastMessage
                font.family: "monospace"
                font.pixelSize: 12
                color: theme.tooltipFg
                elide: Text.ElideRight
                width: Math.min(implicitWidth, parent.width - 22)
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

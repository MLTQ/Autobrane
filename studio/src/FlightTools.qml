import QtQuick
import QtQuick.Controls

// Each flight owns its camera and panel state, including when switching models.
Row {
    id: tools
    required property var surface
    required property color accent
    property bool showLegend: false
    property bool showInspector: true
    property bool multiModel: false
    readonly property bool distinctAutobrane: tools.multiModel && tools.surface.braneSpace === "autobrane"
    readonly property bool in3D: surface.displayMode === "stack"
    readonly property bool terrain: in3D || surface.displayMode === "map"
    spacing: 3

    component Tool: StudioButton {
        accent: tools.accent
        compact: true
        quiet: true
    }

    Repeater {
        model: [
            { id: "stack", title: qsTr("3D"), tip: qsTr("Explore the cortical stack") },
            { id: "map", title: qsTr("Map"), tip: qsTr("Locate concepts on the active surface") },
            { id: "layers", title: qsTr("Layers"), tip: qsTr("Follow a concept across depths") },
            { id: "models", title: qsTr("Models"), tip: qsTr("Compare visible models at the current depth") }
        ]
        Tool {
            required property var modelData
            visible: modelData.id !== "models" || (tools.multiModel && !tools.distinctAutobrane)
            objectName: "view_" + modelData.id
            text: modelData.title
            tip: modelData.tip
            active: tools.surface.displayMode === modelData.id
            onClicked: tools.surface.displayMode = modelData.id
        }
    }
    Rectangle {
        visible: tools.in3D
        width: 1; height: 16; y: 4
        color: theme.studio.border
    }
    Tool {
        visible: tools.in3D
        id: camera
        text: qsTr("Camera ▾")
        onClicked: presets.open()
        Menu {
            id: presets
            y: camera.height + 4
            MenuItem {
                text: qsTr("Planet")
                checkable: true
                checked: tools.surface.wrapGlobe
                onTriggered: tools.surface.toggleWrapGlobe()
            }
            MenuItem {
                text: qsTr("Dense mesh")
                checkable: true
                checked: tools.surface.detailedMesh
                onTriggered: tools.surface.detailedMesh = !tools.surface.detailedMesh
            }
            MenuSeparator {}
            MenuItem { text: qsTr("Panoramic"); onTriggered: tools.surface.setCameraPreset("panoramic") }
            MenuItem { text: qsTr("Side stack"); onTriggered: tools.surface.setCameraPreset("side_stack") }
            MenuItem { text: qsTr("Top down"); onTriggered: tools.surface.setCameraPreset("top") }
            MenuItem { text: qsTr("Horizon"); onTriggered: tools.surface.setCameraPreset("horizon") }
        }
    }
    Tool {
        visible: tools.in3D
        objectName: "toggleStack"
        text: qsTr("Full stack")
        active: tools.surface.fullStack
        tip: qsTr("Show all depths together. Scroll to change depth or Ctrl+scroll to zoom.")
        onClicked: tools.surface.fullStack = !tools.surface.fullStack
    }
    Tool {
        visible: tools.in3D
        objectName: "toggleLegend"
        text: qsTr("Legend")
        active: tools.showLegend
        onClicked: tools.showLegend = !tools.showLegend
    }
    Tool {
        objectName: "toggleProbes"
        visible: tools.terrain && !tools.distinctAutobrane
        text: tools.multiModel ? qsTr("Group SelfIE") : qsTr("SelfIE")
        active: tools.surface.probing
        tip: tools.multiModel
             ? qsTr("Click any point on the 3D Xenobrane or 2D map to run Group SelfIE across visible models (or Alt+Click anytime)")
             : qsTr("Click any point on the 3D Autobrane or 2D map to interpret it with SelfIE (or Alt+Click anytime)")
        onClicked: {
            tools.showInspector = true
            tools.surface.probing = !tools.surface.probing
        }
    }
    Tool {
        objectName: "toggleInspector"
        text: qsTr("Inspector")
        tip: qsTr("Show or hide the inspector (Ctrl+I)")
        active: tools.showInspector
        onClicked: tools.toggleInspector()
    }
    function toggleInspector() {
        if (surface.probing) surface.probing = false
        else showInspector = !showInspector
    }
    Shortcut {
        sequence: "Ctrl+I"
        enabled: tools.visible
        onActivated: tools.toggleInspector()
    }
}

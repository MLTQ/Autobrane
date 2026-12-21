import QtQuick
import QtQuick.Controls

// Each flight owns its camera and panel state, including when switching models.
Row {
    id: tools
    required property var surface
    required property color accent
    property bool showLegend: false
    property bool showInspector: true
    spacing: 4

    component Tool: StudioButton {
        accent: tools.accent
        compact: true
        quiet: true
    }

    Tool {
        text: tools.surface.wrapGlobe ? qsTr("Planet") : qsTr("Flat map")
        active: tools.surface.wrapGlobe
        tip: qsTr("Switch between a flat brane and a 3D planet")
        onClicked: tools.surface.toggleWrapGlobe()
    }
    Tool {
        id: camera
        text: qsTr("Camera ▾")
        onClicked: presets.open()
        Menu {
            id: presets
            y: camera.height + 4
            MenuItem { text: qsTr("Panoramic"); onTriggered: tools.surface.setCameraPreset("panoramic") }
            MenuItem { text: qsTr("Side stack"); onTriggered: tools.surface.setCameraPreset("side_stack") }
            MenuItem { text: qsTr("Top down"); onTriggered: tools.surface.setCameraPreset("top") }
            MenuItem { text: qsTr("Horizon"); onTriggered: tools.surface.setCameraPreset("horizon") }
        }
    }
    Tool {
        objectName: "toggleStack"
        text: qsTr("Full stack")
        active: tools.surface.fullStack
        tip: qsTr("Show all depths together. Scroll to change depth or Ctrl+scroll to zoom.")
        onClicked: tools.surface.fullStack = !tools.surface.fullStack
    }
    Tool {
        objectName: "toggleLegend"
        text: qsTr("Legend")
        active: tools.showLegend
        onClicked: tools.showLegend = !tools.showLegend
    }
    Tool {
        objectName: "toggleInspector"
        text: qsTr("Inspector")
        tip: qsTr("Show or hide the inspector (Ctrl+I)")
        active: tools.showInspector
        onClicked: tools.showInspector = !tools.showInspector
    }
    Shortcut {
        sequence: "Ctrl+I"
        enabled: tools.visible
        onActivated: tools.showInspector = !tools.showInspector
    }
}

import QtQuick
import QtQuick.Controls

// Sharp wireframe segmented view modes + pure-icon viewport toggles with verbose tooltips.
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
    spacing: 4

    // Segmented single-word display mode bar (0px corners, solid inverted active state)
    Row {
        spacing: -1
        Repeater {
            model: [
                { id: "stack", title: qsTr("3D"), head: qsTr("3D CORTICAL STACK"),
                  tip: qsTr("Orbit the 2.5D wireframe manifold across depth layers.") },
                { id: "map", title: qsTr("Map"), head: qsTr("2D ATLAS MAP"),
                  tip: qsTr("Top-down concept contour map with cosine readouts.") },
                { id: "layers", title: qsTr("Layers"), head: qsTr("DEPTH PROFILE"),
                  tip: qsTr("Track concept alignment across all sampled layers.") },
                { id: "models", title: qsTr("Models"), head: qsTr("MODEL MATRIX"),
                  tip: qsTr("Compare visible Xenobrane models at matched relative token & depth.") },
                { id: "concept", title: qsTr("Concept"), head: qsTr("SINGLE-CONCEPT AUTOBRANE"),
                  tip: qsTr("Inspect any single concept's 360° tangent-whitened focal Autobrane (Flat Brane ↔ 3D Globe, Blueprint Fit residuals, Concept Scan, and Click-to-Mine).") },
                { id: "mapper", title: qsTr("Mapper"), head: qsTr("3D LIVE MAPPER-REEB"),
                  tip: qsTr("Live 3D topological Mapper-Reeb constellation updating per token (<50 µs/tok) with emergent 3D bridges, hidden non-token ||ξ⊥|| arches, and synchronized 4-panel overlays.") },
                { id: "attractor", title: qsTr("Attractor"), head: qsTr("ATTRACTOR PHASE + POINCARÉ DISK"),
                  tip: qsTr("Side-by-side Attractor Phase Portrait (26×26 flow field, Hidden-ξ / FTLE stability, RK4 streamlines) coupled with a Flux-Weighted Poincaré Hyperbolic Disk centered on the active concept.") },
                { id: "thick", title: qsTr("Thick"), head: qsTr("THICK BRANE (XENO +y / MACHINERY −y)"),
                  tip: qsTr("Decompose Out-of-Brane energy into signed state-space occupancy ABOVE (+y: xeno ξ atoms, operational lift, dense bulk) and BELOW (−y: syntax/damped, machinery, privileged sinks) the 256D crust.") }
            ]
            StudioButton {
                required property var modelData
                visible: (modelData.id !== "models" || (tools.multiModel && !tools.distinctAutobrane)) &&
                         ((modelData.id !== "concept" && modelData.id !== "mapper" && modelData.id !== "attractor" && modelData.id !== "thick") || !tools.distinctAutobrane)
                objectName: "view_" + modelData.id
                text: modelData.title
                compact: true
                solidActive: true
                active: tools.surface.displayMode === modelData.id
                tipHeading: modelData.head
                tip: modelData.tip
                onClicked: tools.surface.displayMode = modelData.id
            }
        }
    }

    Rectangle {
        visible: tools.in3D
        width: 1
        height: 18
        y: 3
        color: theme.border
    }

    // Pure-icon architectural camera & viewport toggles (verbose details in StudioTip)
    StudioButton {
        visible: tools.in3D
        id: camera
        compact: true
        iconName: "ic_camera"
        tipHeading: qsTr("CAMERA & MESH")
        tip: qsTr("Switch projection (Flat / Planet globe), dense wireframe mesh, and viewpoint presets.")
        onClicked: presets.open()
        Menu {
            id: presets
            y: camera.height + 2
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

    StudioButton {
        visible: tools.in3D
        objectName: "toggleStack"
        compact: true
        iconName: "ic_stack"
        active: tools.surface.fullStack
        tipHeading: qsTr("FULL LAYER STACK")
        tip: qsTr("Render all depth planes simultaneously. Scroll to scrub depth · Ctrl+scroll to zoom.")
        onClicked: tools.surface.fullStack = !tools.surface.fullStack
    }

    StudioButton {
        visible: tools.in3D
        objectName: "toggleLegend"
        compact: true
        iconName: "ic_legend"
        active: tools.showLegend
        tipHeading: qsTr("OVERLAY LEGEND")
        tip: qsTr("Toggle the viewport key for depth planes, model traces, and sculpt controls.")
        onClicked: tools.showLegend = !tools.showLegend
    }

    StudioButton {
        objectName: "toggleProbes"
        visible: tools.terrain && !tools.distinctAutobrane
        compact: true
        iconName: "ic_selfie"
        active: tools.surface.probing
        accent: theme.amber
        tipStripe: theme.amber
        tipHeading: tools.multiModel ? qsTr("GROUP SELFIE PROBES") : qsTr("SELFIE PROBES")
        tip: tools.multiModel
             ? qsTr("Click any coordinate on the 3D Xenobrane or 2D map (or Alt+Click anytime) to run Group SelfIE across visible models.")
             : qsTr("Click any coordinate on the 3D Autobrane or 2D map (or Alt+Click anytime) to interpret that exact vector via SelfIE.")
        onClicked: {
            tools.showInspector = true
            tools.surface.probing = !tools.surface.probing
        }
    }

    StudioButton {
        objectName: "toggleInspector"
        compact: true
        iconName: "ic_inspector"
        active: tools.showInspector
        tipHeading: qsTr("INSPECTOR [CTRL+I]")
        tip: qsTr("Show or hide the right-hand optics, sculpt pins, and concept alignment rail.")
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

import QtQuick
import QtQuick.Controls

MouseArea {
    id: pointer
    required property var surface
    property bool multiModel: false
    property bool active: true
    anchors.fill: surface
    visible: active && surface.displayMode !== "stack"
    hoverEnabled: true
    acceptedButtons: Qt.LeftButton | Qt.RightButton
    property string hint: ""
    cursorShape: surface.probing ? Qt.CrossCursor : hint.length ? Qt.PointingHandCursor : Qt.ArrowCursor
    function inspect(x, y) {
        const hit = surface.readoutHit(x, y)
        surface.hoveredConceptId = hit.conceptId ?? -1
        hint = hit.tip ?? ""
    }
    onPositionChanged: mouse => inspect(mouse.x, mouse.y)
    // A stationary cursor can outlive its cell during live decoding. Drop the
    // old numeric tooltip immediately, then re-sample after the frame settles.
    Connections {
        target: pointer.surface
        enabled: pointer.visible && pointer.containsMouse
        function onFlightChanged() {
            pointer.hint = ""
            pointer.surface.hoveredConceptId = -1
            refresh.restart()
        }
    }
    Timer {
        id: refresh
        interval: 90
        onTriggered: if (pointer.visible && pointer.containsMouse) pointer.inspect(pointer.mouseX, pointer.mouseY)
    }
    onExited: {
        hint = ""
        surface.hoveredConceptId = -1
    }
    onClicked: mouse => {
        const hit = surface.readoutHit(mouse.x, mouse.y)
        const id = hit.conceptId ?? -1
        if (surface.probing && mouse.button === Qt.LeftButton && !(mouse.modifiers & Qt.ShiftModifier)) {
            surface.probeAt(mouse.x, mouse.y)
            hint = ""
            return
        }
        if (id >= 0 && (mouse.button === Qt.RightButton || (mouse.modifiers & Qt.ShiftModifier))) {
            const beta = mouse.button === Qt.RightButton ? -1 : 1
            if (multiModel) surface.addPinForConcept(id, beta)
            else surface.addSculptPinFromConcept(id, beta)
            return
        }
        if (mouse.button !== Qt.LeftButton) return
        if (id >= 0)
            surface.pinnedConceptId = id === surface.pinnedConceptId && hit.depthIndex < 0 && !hit.modelId ? -1 : id
        if (hit.depthIndex >= 0) surface.depthT = hit.depthIndex
        if (hit.modelId) surface.focusModel = hit.modelId === surface.focusModel ? "" : hit.modelId
        hint = ""
    }
    onWheel: wheel => {
        if (wheel.angleDelta.y)
            surface.depthT = Math.round(surface.depthT) + Math.sign(wheel.angleDelta.y)
        hint = ""
    }
    ToolTip {
        x: Math.max(0, Math.min(pointer.mouseX + 12, pointer.width - width))
        y: Math.max(0, pointer.mouseY - height - 12)
        delay: 350
        visible: pointer.visible && pointer.containsMouse && pointer.hint.length > 0
        text: pointer.hint
    }
}

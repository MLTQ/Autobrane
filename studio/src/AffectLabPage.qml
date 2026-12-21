import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string modelId: "qwen4"
    property string displayName: "Qwen 4"
    property color groundCol: "#090512"
    property color panelCol: "#110B1E"
    property color cellCol: "#150E25"
    property color borderCol: "#2A1D47"
    property color accentCol: "#A855F7"
    property color secondaryCol: "#C084FC"
    property color accentFgCol: "white"

    property int layerStart: 8
    property int layerEnd: -1
    property bool rmsDistributed: true
    property bool directionalAblate: false
    property int selectedAffectIdx: 0

    ListModel {
        id: affectModel
        ListElement { slug: "curiosity";   label: "Curiosity";   strength: 0.0; posPrompt: "Explore surprising open questions with deep wonder."; negPrompt: "Give a terse factual lookup with zero curiosity." }
        ListElement { slug: "analytical";  label: "Analytical";  strength: 0.0; posPrompt: "Decompose every premise formally step by step.";     negPrompt: "Respond impressionistically without formal structure." }
        ListElement { slug: "concision";   label: "Concision";   strength: 0.0; posPrompt: "Answer in one razor-sharp sentence.";                 negPrompt: "Elaborate expansively with lengthy tangents." }
    }

    property var discoveredDirs: ({})

    function seedCoreAffects() {
        var core = [
            { slug: "curiosity",  label: "Curiosity",  pos: "Explore surprising open questions with wonder.", neg: "Give a flat minimal answer." },
            { slug: "caution",    label: "Caution",    pos: "Verify edge cases and state every caveat carefully.", neg: "Guess boldly without checking caveats." },
            { slug: "joy",        label: "Joy",        pos: "Respond with warm joyful enthusiasm.", neg: "Respond with detached somber tone." },
            { slug: "analytical", label: "Analytical", pos: "Analyze systematically with formal precision.", neg: "Speak casually and loosely." },
            { slug: "concision",  label: "Concision",  pos: "Be maximally brief and dense.", neg: "Be expansive and verbose." },
            { slug: "empathy",    label: "Empathy",    pos: "Acknowledge feelings with genuine empathy.", neg: "Keep strictly clinical distance." },
            { slug: "skepticism", label: "Skepticism", pos: "Critically question hidden assumptions.", neg: "Accept every premise uncritically." },
            { slug: "creativity", label: "Creativity", pos: "Invent unexpected vivid analogies and ideas.", neg: "Repeat standard textbook cliches." }
        ]
        affectModel.clear()
        for (var i = 0; i < core.length; ++i) {
            affectModel.append({
                slug: core[i].slug, label: core[i].label, strength: 0.0,
                posPrompt: core[i].pos, negPrompt: core[i].neg
            })
        }
    }

    function pushSteering() {
        var vecs = []
        for (var i = 0; i < affectModel.count; ++i) {
            var it = affectModel.get(i)
            if (Math.abs(it.strength) < 0.03) continue
            var spec = {
                slug: it.slug,
                label: it.label,
                strength: it.strength,
                layer_start: root.layerStart,
                layer_end: root.layerEnd,
                rms_distributed: root.rmsDistributed,
                directional_ablate: root.directionalAblate || (it.strength < 0)
            }
            if (root.discoveredDirs[it.slug])
                spec.direction = root.discoveredDirs[it.slug]
            vecs.push(spec)
        }
        engine.applySteering(root.modelId, vecs)
    }

    Connections {
        target: engine
        function onAffectVectorDiscovered(mid, label, dir) {
            if (mid !== root.modelId) return
            var slug = label.toLowerCase().replace(/[^a-z0-9]+/g, "_")
            var copy = Object.assign({}, root.discoveredDirs)
            copy[slug] = dir
            root.discoveredDirs = copy
            var found = false
            for (var i = 0; i < affectModel.count; ++i) {
                if (affectModel.get(i).slug === slug) { found = true; break }
            }
            if (!found) {
                affectModel.append({
                    slug: slug, label: label, strength: 0.8,
                    posPrompt: discPosInput.text, negPrompt: discNegInput.text
                })
            }
        }
    }

    ScrollView {
        anchors.fill: parent; clip: true; contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24; x: 12; y: 12; spacing: 12

            // ── HEADER & LAYER BAND CONTROLS ─────────────────────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: bandCol.implicitHeight + 20
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    id: bandCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text {
                            text: qsTr("AFFECT LAB · BIPOLAR RESIDUAL STEERING (%1)").arg(root.displayName)
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 26; width: seedTxt.implicitWidth + 16
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.cellCol; border.width: 1; border.color: root.secondaryCol
                            Text { id: seedTxt; anchors.centerIn: parent; text: qsTr("+ SEED 8 CORE AFFECTS"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.secondaryCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.seedCoreAffects() }
                        }
                        Rectangle {
                            height: 26; width: applyTxt.implicitWidth + 18
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: root.accentCol
                            Text { id: applyTxt; anchors.centerIn: parent; text: qsTr("APPLY TO GPU"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentFgCol }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushSteering() }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 12
                        Text { text: qsTr("Layer Band:"); font.family: "monospace"; font.pixelSize: 10; color: theme.textMuted }
                        SpinBox { from: 0; to: 64; value: root.layerStart; onValueModified: root.layerStart = value }
                        Text { text: "→"; color: root.accentCol; font.bold: true }
                        SpinBox { from: -1; to: 64; value: root.layerEnd; onValueModified: root.layerEnd = value }
                        Switch { text: qsTr("RMS-Distributed"); checked: root.rmsDistributed; onToggled: root.rmsDistributed = checked; font.family: "monospace"; font.pixelSize: 9 }
                        Switch { text: qsTr("Directional Ablate"); checked: root.directionalAblate; onToggled: root.directionalAblate = checked; font.family: "monospace"; font.pixelSize: 9 }
                        Item { Layout.fillWidth: true }
                    }
                }
            }

            // ── BIPOLAR AFFECT SLIDERS + DISCOVER NEW VECTOR ─────────────────────────────────
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 960 ? 2 : 1
                columnSpacing: 12; rowSpacing: 12

                // Bipolar sliders card
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, slCol.implicitHeight + 22)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: slCol
                        anchors.fill: parent; anchors.margins: 11; spacing: 8
                        Text { text: qsTr("BIPOLAR STEERING VECTORS (−2.0 .. +2.0)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.secondaryCol }

                        Repeater {
                            model: affectModel
                            delegate: Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 46
                                radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                                color: root.selectedAffectIdx === index
                                       ? Qt.rgba(root.accentCol.r, root.accentCol.g, root.accentCol.b, 0.16)
                                       : root.cellCol
                                border.width: 1; border.color: root.selectedAffectIdx === index ? root.accentCol : root.borderCol

                                RowLayout {
                                    anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                    Text {
                                        Layout.preferredWidth: 106
                                        text: model.label
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.textPrimary
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.selectedAffectIdx = index }
                                    }
                                    Slider {
                                        Layout.fillWidth: true; from: -2.0; to: 2.0; value: model.strength
                                        onMoved: {
                                            affectModel.setProperty(index, "strength", value)
                                            root.selectedAffectIdx = index
                                        }
                                    }
                                    Text {
                                        Layout.preferredWidth: 46
                                        text: (model.strength >= 0 ? "+" : "") + model.strength.toFixed(2)
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: model.strength > 0.05 ? root.secondaryCol : (model.strength < -0.05 ? "#F87171" : theme.textMuted)
                                        horizontalAlignment: Text.AlignRight
                                    }
                                }
                            }
                        }
                    }
                }

                // + DISCOVER contrastive affect extractor
                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: Math.max(260, discCol.implicitHeight + 22)
                    radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                    color: root.panelCol; border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        id: discCol
                        anchors.fill: parent; anchors.margins: 11; spacing: 8

                        Text { text: qsTr("+ DISCOVER CONTRASTIVE AFFECT VECTOR"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }

                        Text { text: qsTr("Affect Label"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30
                            radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput { id: discLabelInput; anchors.fill: parent; anchors.margins: 6; text: "Poetic Clarity"; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                        }

                        Text { text: qsTr("Positive Pole (+1) Prompt"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30
                            radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput { id: discPosInput; anchors.fill: parent; anchors.margins: 6; text: "Write with luminous imagery and crystalline clarity."; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                        }

                        Text { text: qsTr("Negative Pole (−1) Prompt"); font.family: "monospace"; font.pixelSize: 9; color: theme.textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30
                            radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput { id: discNegInput; anchors.fill: parent; anchors.margins: 6; text: "Write dry bureaucratic boilerplate with zero metaphor."; font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary; verticalAlignment: Text.AlignVCenter; selectByMouse: true }
                        }

                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 34
                            radius: Math.min(4, theme.radius > 0 ? theme.radius : 4)
                            color: engine.affectBusy ? root.cellCol : root.accentCol
                            Text {
                                anchors.centerIn: parent
                                text: engine.affectBusy ? qsTr("EXTRACTING RESIDUALS…") : qsTr("+ DISCOVER AFFECT VECTOR")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: engine.affectBusy ? theme.textMuted : root.accentFgCol
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: !engine.affectBusy
                                onClicked: engine.discoverAffectVector(root.modelId, discLabelInput.text, discPosInput.text, discNegInput.text)
                            }
                        }
                    }
                }
            }

            // ── 3-WAY (−1 / 0 / +1) COMPARISON PROBE ─────────────────────────────────────────
            Rectangle {
                Layout.fillWidth: true; Layout.preferredHeight: 240
                radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
                color: root.panelCol; border.width: 1; border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10; spacing: 8
                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: qsTr("3-WAY COMPARISON PROBE (−1 / 0 / +1)"); font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentCol }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 28
                            radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                            TextInput {
                                id: tripletPrompt
                                anchors.fill: parent; anchors.margins: 6
                                text: "Describe what happens at the horizon of a black hole."
                                font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 126; Layout.preferredHeight: 28
                            radius: 4; color: engine.affectBusy ? root.cellCol : root.secondaryCol
                            Text {
                                anchors.centerIn: parent
                                text: engine.affectBusy ? qsTr("PROBING…") : qsTr("RUN −1 / 0 / +1")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: "#070912"
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: !engine.affectBusy && affectModel.count > 0
                                onClicked: {
                                    var it = affectModel.get(Math.min(root.selectedAffectIdx, affectModel.count - 1))
                                    var spec = {
                                        slug: it.slug, label: it.label,
                                        strength: Math.abs(it.strength) > 0.1 ? Math.abs(it.strength) : 1.0,
                                        layer_start: root.layerStart, layer_end: root.layerEnd,
                                        rms_distributed: root.rmsDistributed
                                    }
                                    if (root.discoveredDirs[it.slug]) spec.direction = root.discoveredDirs[it.slug]
                                    engine.runAffectTripletProbe(root.modelId, tripletPrompt.text, spec, 96)
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; Layout.fillHeight: true; spacing: 8
                        Repeater {
                            model: [
                                { key: "neg",  title: qsTr("−1 NEGATIVE POLE"),  col: "#F87171" },
                                { key: "zero", title: qsTr("0 BASELINE"),        col: theme.textMuted },
                                { key: "pos",  title: qsTr("+1 POSITIVE POLE"),  col: root.secondaryCol }
                            ]
                            delegate: Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                radius: 4; color: root.cellCol; border.width: 1; border.color: root.borderCol
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 8; spacing: 4
                                    Text { text: modelData.title; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: modelData.col }
                                    ScrollView {
                                        Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                        TextArea {
                                            readOnly: true; wrapMode: TextArea.Wrap
                                            text: (engine.affectTriplet && engine.affectTriplet[modelData.key]) ? engine.affectTriplet[modelData.key] : "—"
                                            font.family: "monospace"; font.pixelSize: 10; color: theme.textPrimary
                                            background: null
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
}

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ScrollView {
    id: page
    objectName: "atlasBuilder"
    required property var studio
    property alias probePath: probes.text
    signal selectBundle(var bundle)
    readonly property bool preview: !studio.openedBundle && !engine.xenoBundles.length
    readonly property var bundle: studio.activeBundle
    readonly property var members: bundle.member_names || []
    readonly property int count: members.length
    readonly property bool useCka: studio.matrixMetric === "cka"
    readonly property var scores: (useCka ? bundle.cka_matrix : bundle.mnn25_matrix) || []
    readonly property int picked: studio.selectedBuildModels.length
    readonly property bool narrow: availableWidth < 1120
    readonly property bool shortWindow: Window.window && Window.window.height < 750
    readonly property int inset: shortWindow ? 12 : narrow ? 16 : 22
    readonly property color ink: theme.textPrimary
    readonly property color dim: theme.textMuted
    readonly property color accent: studio.accentCol
    property int hoveredIndex: -1
    readonly property bool ready: count > 1 && scores.length === count * count
    readonly property int strongest: {
        if (!ready) return -1
        let best = -1
        for (let r = 0; r < count; ++r)
            for (let c = r + 1; c < count; ++c)
                if (best < 0 || scores[r * count + c] > scores[best]) best = r * count + c
        return best
    }
    readonly property int pair: ready && hoveredIndex >= 0 && hoveredIndex < scores.length ? hoveredIndex : strongest
    function percent(value) { return Number(100 * value).toLocaleString(Qt.locale(), "f", 1) + "%" }
    function shortName(i) {
        const name = (members[i] || "").split(" ")[0]
        return name.startsWith("DeepSeek-") ? "DeepSeek" : name
    }

    clip: true
    contentWidth: availableWidth
    contentHeight: grid.implicitHeight + page.inset * 2
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    component Heading: Text {
        color: page.ink
        font.family: "monospace"
        font.pixelSize: 13
        font.bold: true
        font.letterSpacing: 1.0
    }
    component Caption: Text {
        color: page.dim
        font.pixelSize: 12
    }
    component Rule: Rectangle {
        color: page.studio.borderCol
        Layout.fillWidth: true
        implicitHeight: 1
    }
    component Entry: TextField {
        Layout.fillWidth: true
        Layout.minimumWidth: 60
        implicitHeight: 32
        color: page.ink
        placeholderTextColor: page.dim
        verticalAlignment: Text.AlignVCenter
        selectByMouse: true
        leftPadding: 10; rightPadding: 10; topPadding: 0; bottomPadding: 0
        font.family: "monospace"
        font.pixelSize: 12
        background: Rectangle {
            color: page.studio.cellCol
            border.width: 1
            border.color: parent.activeFocus ? theme.borderStrong : page.studio.borderCol
            radius: 0
        }
    }
    component Check: AbstractButton {
        checkable: true
        checked: true
        focusPolicy: Qt.TabFocus
        implicitWidth: checkRow.implicitWidth
        implicitHeight: 26
        hoverEnabled: true
        id: check
        contentItem: Row {
            id: checkRow
            spacing: 7
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: 14; height: 14; radius: 0
                color: check.checked ? theme.invertedBg : page.studio.cellCol
                border.width: 1; border.color: check.visualFocus || check.hovered || check.checked ? theme.borderStrong : page.studio.borderCol
                Image {
                    visible: check.checked
                    anchors.centerIn: parent
                    width: 10; height: 10; sourceSize: Qt.size(20, 20)
                    source: theme.iconUrl("ic_check", theme.invertedFg)
                }
            }
            Caption { anchors.verticalCenter: parent.verticalCenter; text: check.text; color: check.checked ? page.ink : page.dim }
        }
        HoverHandler { cursorShape: Qt.PointingHandCursor }
        Keys.onReturnPressed: click()
    }

    GridLayout {
        id: grid
        width: Math.min(page.availableWidth - 2 * page.inset, 1520)
        x: (page.availableWidth - width) / 2
        y: page.inset
        columns: page.availableWidth >= 940 ? 2 : 1
        columnSpacing: page.inset
        rowSpacing: page.inset

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredWidth: 490
            Layout.minimumWidth: page.narrow ? 420 : 485
            Layout.alignment: Qt.AlignTop
            implicitHeight: build.implicitHeight + 2 * page.inset
            color: studio.panelCol
            border.width: 1
            border.color: studio.borderCol
            radius: 0

            ColumnLayout {
                id: build
                x: page.inset; y: page.inset
                width: parent.width - page.inset * 2
                spacing: page.shortWindow ? 8 : 13

                RowLayout {
                    Layout.fillWidth: true
                    Heading { text: "ATLAS" }
                    Item { Layout.fillWidth: true }
                    Caption {
                        text: qsTr("%1 / %2").arg(page.picked).arg(studio.modelTabs.length)
                        font.family: "monospace"
                        color: page.picked < 2 ? theme.amber : page.dim
                    }
                    StudioButton {
                        compact: true; quiet: true
                        text: qsTr("All")
                        enabled: page.picked < studio.modelTabs.length
                        tip: qsTr("Select all 7 model families for alignment.")
                        onClicked: studio.selectedBuildModels = studio.modelTabs.map(m => m.id)
                    }
                }
                Rule {}

                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    columnSpacing: 6; rowSpacing: page.shortWindow ? 4 : 6
                    Repeater {
                        model: studio.modelTabs
                        delegate: AbstractButton {
                            id: modelChoice
                            required property var modelData
                            readonly property bool chosen: studio.selectedBuildModels.includes(modelData.id)
                            objectName: "buildModel_" + modelData.id
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            Layout.minimumWidth: 0
                            Layout.preferredHeight: page.shortWindow ? 32 : page.narrow ? 36 : 40
                            text: modelData.displayName
                            Accessible.checkable: true
                            Accessible.checked: chosen
                            hoverEnabled: true
                            focusPolicy: Qt.TabFocus
                            background: Rectangle {
                                radius: 0
                                color: modelChoice.hovered ? theme.hover : modelChoice.chosen ? studio.groundCol : "transparent"
                                border.width: 1
                                border.color: modelChoice.visualFocus || modelChoice.chosen ? theme.borderStrong : studio.borderCol
                                Rectangle {
                                    anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                    width: 2
                                    color: modelChoice.modelData.accent
                                    opacity: modelChoice.chosen ? 1.0 : 0.35
                                }
                            }
                            contentItem: RowLayout {
                                spacing: 8
                                Item { implicitWidth: 4 }
                                Image {
                                    Layout.preferredWidth: 18; Layout.preferredHeight: 18
                                    source: theme.iconUrl(modelChoice.modelData.logo, theme.textPrimary)
                                    sourceSize: Qt.size(36, 36)
                                    fillMode: Image.PreserveAspectFit
                                    opacity: modelChoice.chosen ? 1.0 : 0.45
                                }
                                Text {
                                    id: modelName
                                    Layout.fillWidth: true; Layout.minimumWidth: 0
                                    color: modelChoice.chosen ? page.ink : page.dim
                                    text: modelChoice.text
                                    font.pixelSize: page.narrow ? 11 : 12
                                    font.weight: modelChoice.chosen ? Font.DemiBold : Font.Normal
                                    elide: Text.ElideRight
                                }
                                Image {
                                    visible: modelChoice.chosen
                                    Layout.preferredWidth: 12; Layout.preferredHeight: 12
                                    sourceSize: Qt.size(24, 24)
                                    source: theme.iconUrl("ic_check", theme.textPrimary)
                                }
                                Item { implicitWidth: 4 }
                            }
                            HoverHandler { cursorShape: Qt.PointingHandCursor }
                            StudioTip {
                                visible: modelChoice.hovered && modelName.truncated
                                text: modelChoice.text
                            }
                            onClicked: studio.selectedBuildModels = studio.toggleInList(studio.selectedBuildModels, modelData.id)
                            Keys.onReturnPressed: click()
                        }
                    }
                }

                Rule { Layout.topMargin: 2 }

                GridLayout {
                    columns: 2
                    columnSpacing: 14; rowSpacing: page.shortWindow ? 6 : 10
                    Layout.fillWidth: true
                    Caption { text: qsTr("Name"); font.family: "monospace" }
                    Entry { id: nameField; text: "frontier_xenobrane"; Accessible.name: qsTr("Bundle name") }

                    RowLayout {
                        Layout.fillWidth: true
                        Caption { text: qsTr("Probes"); font.family: "monospace" }
                        Item { Layout.fillWidth: true }
                        Row {
                            spacing: -1
                            Repeater {
                                model: ["1k", "10k"]
                                StudioButton {
                                    required property string modelData
                                    compact: true; solidActive: true
                                    active: studio.selectedProbeBank === modelData
                                    text: modelData.toUpperCase()
                                    onClicked: studio.applyProbeBankDefaultDim(modelData)
                                }
                            }
                        }
                        Rule { Layout.fillWidth: false; implicitWidth: 1; implicitHeight: 16 }
                        Row {
                            spacing: -1
                            Repeater {
                                model: [64, 128, 256, 512]
                                StudioButton {
                                    required property int modelData
                                    compact: true; solidActive: true
                                    active: studio.selectedKDim === modelData
                                    text: modelData + "D"
                                    onClicked: studio.selectedKDim = modelData
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 4
                        Entry {
                            id: probes
                            onTextEdited: studio.maybeInferBankFromPath(text)
                            Accessible.name: qsTr("Probe bank JSON")
                            placeholderText: qsTr("Auto-detect FHK-1K / 10K")
                            HoverHandler { id: probeHover }
                            StudioTip {
                                visible: probeHover.hovered
                                heading: qsTr("CONCEPT PROBE BANK")
                                text: probes.text || qsTr("Auto-discovers full_human_knowledge_10000.json or 1000.json in probe_dir.")
                            }
                        }
                        StudioButton {
                            compact: true
                            iconName: "ic_open"
                            tipHeading: qsTr("BROWSE PROBE JSON")
                            tip: qsTr("Select a custom concept probe bank JSON file.")
                            onClicked: filePicker.openFile(qsTr("Select Probe Bank JSON"), "xeno_probe")
                        }
                    }
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 16
                    Check { id: reuse; text: qsTr("NPZ cache") }
                    Check { id: exportPacks; text: qsTr("Export v1 packs") }
                }

                Rule {}

                RowLayout {
                    Layout.fillWidth: true
                    Caption {
                        Layout.fillWidth: true
                        font.family: "monospace"
                        text: page.picked < 2 ? qsTr("Select ≥2 models") : qsTr("LOFO Procrustes · %1D").arg(studio.selectedKDim)
                    }
                    StudioButton {
                        objectName: "buildAtlas"
                        primary: true
                        implicitHeight: 32
                        enabled: page.picked >= 2
                        text: qsTr("Build")
                        tipHeading: qsTr("BUILD XENOBRANE MANIFOLD")
                        tip: qsTr("Run GPU cuSOLVER 2-pass LOFO + Generalized Procrustes alignment across the selected models.")
                        onClicked: engine.startXenobraneBuild(nameField.text, probes.text,
                            studio.selectedBuildModels, studio.selectedKDim, studio.selectedProbeBank === "1k" ? 1000 : 0,
                            10, reuse.checked, exportPacks.checked)
                    }
                }

                Repeater {
                    model: engine.xenoBuildJobs
                    delegate: ColumnLayout {
                        id: job
                        required property var modelData
                        readonly property bool failed: modelData.state === "error"
                        readonly property string detail: failed && modelData.error
                            ? qsTr("Failed · %1").arg(modelData.error)
                            : (modelData.stage || (failed ? qsTr("Failed") : ""))
                        Layout.fillWidth: true
                        RowLayout {
                            Caption {
                                objectName: "atlasJob_" + job.modelData.bundle_id
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                font.family: "monospace"
                                textFormat: Text.PlainText
                                text: [job.modelData.bundle_id, job.detail].filter(Boolean).join(" · ")
                                color: job.failed ? theme.crimson : page.dim
                                wrapMode: job.failed ? Text.Wrap : Text.NoWrap
                                elide: job.failed ? Text.ElideNone : Text.ElideRight
                            }
                            Caption {
                                Layout.alignment: Qt.AlignTop
                                font.family: "monospace"
                                text: page.percent(job.modelData.progress || 0)
                                color: job.failed ? theme.crimson : theme.textPrimary
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 2; color: studio.borderCol
                            Rectangle { height: parent.height; width: parent.width * Math.max(0, Math.min(1, Number(modelData.progress || 0))); color: job.failed ? theme.crimson : theme.textPrimary }
                        }
                    }
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredWidth: 570
            Layout.minimumWidth: 390
            Layout.alignment: Qt.AlignTop
            implicitHeight: result.implicitHeight + 2 * page.inset
            color: studio.panelCol
            border.width: 1
            border.color: studio.borderCol
            radius: 0

            ColumnLayout {
                id: result
                x: page.inset; y: page.inset
                width: parent.width - page.inset * 2
                spacing: page.shortWindow ? 8 : 13

                RowLayout {
                    Layout.fillWidth: true
                    Heading { text: "ALIGNMENT" }
                    Item { Layout.fillWidth: true }
                    Row {
                        spacing: -1
                        Repeater {
                            model: [
                                { lbl: "MNN25", head: qsTr("MUTUAL 25-NN OVERLAP"), tip: qsTr("Fraction of shared 25-nearest concept neighbors between each model pair.") },
                                { lbl: "CKA", head: qsTr("LINEAR CKA"), tip: qsTr("Centered Kernel Alignment similarity between model representation geometries.") }
                            ]
                            delegate: StudioButton {
                                required property int index
                                required property var modelData
                                objectName: "metric_" + index
                                text: modelData.lbl
                                tipHeading: modelData.head
                                tip: modelData.tip
                                compact: true; solidActive: true
                                active: page.useCka === (index === 1)
                                onClicked: studio.matrixMetric = index === 1 ? "cka" : "mnn25"
                            }
                        }
                    }
                }

                Caption {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    font.family: "monospace"
                    color: studio.bundleError ? theme.crimson : page.dim
                    text: studio.bundleError || (page.preview ? qsTr("Preview sample · open or build a .xbrn2 bundle")
                                       : qsTr("%1 models · %2 concepts").arg(page.count).arg(studio.formatCount(page.bundle.concept_count || 0)))
                }

                Flow {
                    Layout.fillWidth: true
                    visible: engine.xenoBundles.length > 0
                    spacing: 4
                    Repeater {
                        model: engine.xenoBundles
                        delegate: StudioButton {
                            required property var modelData
                            compact: true
                            width: Math.min(implicitWidth, parent.width)
                            active: !studio.openedBundle && modelData.bundle_id === page.bundle.bundle_id
                            text: (modelData.name || modelData.bundle_id) + " · " + (modelData.k_dim || 64) + "D"
                            onClicked: page.selectBundle(modelData)
                        }
                    }
                }

                Rule {}

                RowLayout {
                    Layout.fillWidth: true
                    Caption { text: qsTr("Mean off-diagonal"); font.family: "monospace" }
                    Item { Layout.fillWidth: true }
                    Text {
                        font.family: "monospace"
                        font.pixelSize: 20; font.bold: true
                        color: page.ink
                        text: page.ready ? page.percent(studio.meanOffDiag(page.scores, page.count)) : "—"
                    }
                }

                GridLayout {
                    id: matrix
                    visible: page.count > 0
                    Layout.fillWidth: true
                    Layout.preferredHeight: page.shortWindow ? 212 : Math.min(392, Math.max(264, page.count * 62 + 40))
                    columns: page.count + 1
                    columnSpacing: 2; rowSpacing: 2

                    Item { Layout.preferredWidth: page.narrow ? 68 : 90; Layout.maximumWidth: Layout.preferredWidth; Layout.preferredHeight: page.shortWindow ? 20 : 26 }
                    Repeater {
                        model: page.count
                        delegate: Caption {
                            required property int index
                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                            font.family: "monospace"
                            text: width < 54 ? page.shortName(index).slice(0, 4) : page.shortName(index)
                            font.pixelSize: 11
                            horizontalAlignment: Text.AlignHCenter
                            elide: Text.ElideRight
                        }
                    }

                    Repeater {
                        model: page.count * (page.count + 1)
                        delegate: Rectangle {
                            id: cell
                            required property int index
                            readonly property int r: Math.floor(index / matrix.columns)
                            readonly property int c: index % matrix.columns - 1
                            readonly property int position: r * page.count + c
                            readonly property bool header: c < 0
                            readonly property bool diagonal: r === c
                            readonly property real score: page.ready && !header ? Number(page.scores[position]) : 0
                            readonly property real intensity: Math.max(0, Math.min(1, score))
                            Layout.fillWidth: true; Layout.fillHeight: true
                            Layout.minimumWidth: 0; Layout.preferredWidth: header ? (page.narrow ? 68 : 90) : 100
                            Layout.maximumWidth: header ? Layout.preferredWidth : Infinity
                            objectName: "alignmentCell_" + index
                            radius: 0
                            color: {
                                if (header) return "transparent"
                                if (diagonal || !page.ready) return studio.cellCol
                                var a = 0.08 + intensity * intensity * 0.72
                                return theme.lightMode
                                       ? Qt.rgba(0.79, 0.48, 0.0, a)
                                       : Qt.rgba(0.96, 0.62, 0.04, a * 0.85)
                            }
                            border.width: header ? 0 : (cellHover.hovered ? 2 : 1)
                            border.color: cellHover.hovered ? theme.borderStrong : studio.borderCol

                            Text {
                                anchors.fill: parent
                                text: cell.header ? page.shortName(cell.r) : !page.ready ? "—" : cell.width < 46 ? Math.round(cell.score * 100) + "%" : page.percent(cell.score)
                                color: cell.header || cell.diagonal ? page.dim
                                     : (cell.intensity > 0.78 && !theme.lightMode ? "#050507" : theme.textPrimary)
                                font.family: "monospace"
                                font.pixelSize: cell.header ? 11 : cell.width < 46 ? 10 : 12
                                font.bold: !cell.header && !cell.diagonal
                                horizontalAlignment: cell.header ? Text.AlignLeft : Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            HoverHandler {
                                id: cellHover
                                enabled: !cell.header && page.ready
                                onHoveredChanged: {
                                    if (hovered) page.hoveredIndex = cell.position
                                    else if (page.hoveredIndex === cell.position) page.hoveredIndex = -1
                                }
                            }
                            StudioTip {
                                visible: cellHover.hovered
                                stripeColor: theme.amber
                                heading: cellHover.hovered ? (page.members[r] + " × " + page.members[c]).toUpperCase() : ""
                                text: cellHover.hovered ? (page.useCka ? "Linear CKA: " : "Mutual 25-NN: ") + page.percent(score) : ""
                            }
                        }
                    }
                }

                Rule { Layout.topMargin: 4 }

                Repeater {
                    model: page.preview ? 0 : page.count
                    RowLayout {
                        required property int index
                        readonly property real rank: studio.memberEffectiveRank(index)
                        readonly property real variance: studio.memberVarianceCaptured(index)
                        visible: rank >= 0 || variance >= 0
                        Layout.fillWidth: true
                        Caption { text: page.shortName(parent.index); font.family: "monospace"; Layout.fillWidth: true; elide: Text.ElideRight }
                        Caption { font.family: "monospace"; text: parent.rank >= 0 ? qsTr("r %1").arg(parent.rank.toFixed(1)) : "—" }
                        Caption { font.family: "monospace"; text: parent.variance >= 0 ? page.percent(parent.variance) : "—" }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        Layout.fillWidth: true; Layout.minimumWidth: 0
                        font.family: "monospace"
                        text: page.pair < 0 ? "—" :
                              page.members[Math.floor(page.pair / page.count)] + " × " + page.members[page.pair % page.count]
                        font.pixelSize: 12; font.bold: true; color: page.ink
                        elide: Text.ElideRight
                    }
                    Text {
                        text: page.pair < 0 ? "—" : page.percent(page.scores[page.pair])
                        font.family: "monospace"
                        font.pixelSize: 14; font.bold: true; color: theme.amber
                    }
                }
            }
        }
    }
}

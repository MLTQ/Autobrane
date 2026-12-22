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
    readonly property int inset: shortWindow ? 12 : narrow ? 16 : 24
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
        font.pixelSize: 20
        font.weight: Font.DemiBold
        font.letterSpacing: -.4
    }
    component Caption: Text {
        color: page.dim
        font.pixelSize: 13
    }
    component Rule: Rectangle {
        color: page.studio.borderCol
        Layout.fillWidth: true
        implicitHeight: 1
    }
    component Entry: TextField {
        Layout.fillWidth: true
        Layout.minimumWidth: 60
        implicitHeight: 36
        color: page.ink
        placeholderTextColor: page.dim
        verticalAlignment: Text.AlignVCenter
        selectByMouse: true
        leftPadding: 12; rightPadding: 12; topPadding: 0; bottomPadding: 0
        font.pixelSize: 13
        background: Rectangle {
            color: page.studio.groundCol
            border.width: 1
            border.color: parent.activeFocus ? page.accent : page.studio.borderCol
            radius: Math.min(4, theme.radius)
        }
    }
    component Check: AbstractButton {
        checkable: true
        checked: true
        focusPolicy: Qt.TabFocus
        implicitWidth: checkRow.implicitWidth
        implicitHeight: 28
        hoverEnabled: true
        id: check
        contentItem: Row {
            id: checkRow
            spacing: 8
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: 16; height: 16
                color: check.checked ? page.accent : page.studio.groundCol
                border.width: 1; border.color: check.visualFocus || check.hovered ? page.ink : check.checked ? page.accent : "#536174"
                radius: Math.min(3, theme.radius)
                Text { anchors.centerIn: parent; visible: check.checked; text: "✓"; font.pixelSize: 13; font.bold: true; color: "#11161e" }
            }
            Caption { anchors.verticalCenter: parent.verticalCenter; text: check.text; color: check.checked ? page.ink : page.dim }
        }
        HoverHandler { cursorShape: Qt.PointingHandCursor }
        Keys.onReturnPressed: click()
    }

    GridLayout {
        id: grid
        width: Math.min(page.availableWidth - 2 * page.inset, 1560)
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
            radius: Math.min(8, theme.radius)
            ColumnLayout {
                id: build
                x: page.inset; y: page.inset
                width: parent.width - page.inset * 2
                spacing: page.shortWindow ? 7 : 14
                Heading { text: qsTr("Build a Xenobrane") }
                Caption {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: qsTr("Align two to seven models against the same concept probes.")
                }
                Rule {}
                RowLayout {
                    Layout.fillWidth: true
                    Text { text: qsTr("Models"); color: page.ink; font.pixelSize: 14; font.weight: Font.DemiBold }
                    Item { Layout.fillWidth: true }
                    Caption { text: qsTr("%1 selected").arg(page.picked); color: page.picked < 2 ? page.accent : page.dim }
                    StudioButton {
                        compact: true; quiet: true
                        text: qsTr("Select all")
                        enabled: page.picked < studio.modelTabs.length
                        onClicked: studio.selectedBuildModels = studio.modelTabs.map(m => m.id)
                    }
                }
                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    columnSpacing: 8; rowSpacing: page.shortWindow ? 4 : 8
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
                            Layout.preferredHeight: page.shortWindow ? 32 : page.narrow ? 39 : 44
                            text: modelData.displayName
                            Accessible.checkable: true
                            Accessible.checked: chosen
                            hoverEnabled: true
                            focusPolicy: Qt.TabFocus
                            background: Rectangle {
                                radius: Math.min(5, theme.radius)
                                color: modelChoice.hovered ? Qt.tint(studio.cellCol, "#13ffffff") : modelChoice.chosen ? studio.cellCol : studio.groundCol
                                border.width: 1
                                border.color: modelChoice.visualFocus ? page.accent : modelChoice.chosen ? Qt.lighter(studio.borderCol, 1.28) : studio.borderCol
                            }
                            contentItem: RowLayout {
                                spacing: 8
                                Item { implicitWidth: 2 }
                                Image {
                                    Layout.preferredWidth: 22; Layout.preferredHeight: 22
                                    source: modelChoice.modelData.logo
                                    sourceSize: Qt.size(44,44)
                                    fillMode: Image.PreserveAspectFit
                                    opacity: modelChoice.chosen ? 1 : .72
                                }
                                Text {
                                    id: modelName
                                    Layout.fillWidth: true; Layout.minimumWidth: 0
                                    color: modelChoice.chosen ? page.ink : page.dim
                                    text: modelChoice.text
                                    font.pixelSize: page.narrow ? 12 : 13
                                    elide: Text.ElideRight
                                }
                                Text { text: modelChoice.chosen ? "✓" : ""; color: page.accent; font.pixelSize: 15; font.bold: true }
                                Item { implicitWidth: 2 }
                            }
                            HoverHandler { cursorShape: Qt.PointingHandCursor }
                            ToolTip.visible: hovered && modelName.truncated
                            ToolTip.text: text
                            onClicked: studio.selectedBuildModels = studio.toggleInList(studio.selectedBuildModels, modelData.id)
                            Keys.onReturnPressed: click()
                        }
                    }
                }
                Rule { Layout.topMargin: 4 }
                GridLayout {
                    columns: 2
                    columnSpacing: 16; rowSpacing: page.shortWindow ? 6 : 12
                    Layout.fillWidth: true
                    Caption { text: qsTr("Bundle name") }
                    Entry { id: nameField; text: "frontier_xenobrane"; Accessible.name: qsTr("Bundle name") }
                    RowLayout {
                    Layout.fillWidth: true
                    Caption { text: qsTr("Probe bank") }
                    Item { Layout.fillWidth: true }
                    Repeater {
                        model: ["1k", "10k"]
                        StudioButton {
                            required property string modelData
                            compact: true
                            active: studio.selectedProbeBank === modelData
                            text: modelData.toUpperCase()
                            onClicked: studio.applyProbeBankDefaultDim(modelData)
                        }
                    }
                    Rule { Layout.fillWidth: false; implicitWidth: 1; implicitHeight: 16 }
                    Repeater {
                        model: [64, 128, 256, 512]
                        StudioButton {
                            required property int modelData
                            compact: true
                            active: studio.selectedKDim === modelData
                            text: modelData + "D"
                            onClicked: studio.selectedKDim = modelData
                        }
                    }
                }
                    RowLayout {
                        Layout.fillWidth: true
                        Entry {
                            id: probes
                            onTextEdited: studio.maybeInferBankFromPath(text)
                            Accessible.name: qsTr("Probe bank JSON")
                            placeholderText: qsTr("Auto-detect FHK-1K or 10K")
                            ToolTip.visible: probeHover.hovered
                            ToolTip.text: text || qsTr("Look for an FHK-1000 or FHK-10K JSON file in probe_dir")
                            HoverHandler { id: probeHover }
                        }
                        StudioButton {
                            text: qsTr("Browse")
                            onClicked: filePicker.openFile(qsTr("Select Probe Bank JSON"), "xeno_probe")
                        }
                    }
                }
                Flow {
                    Layout.fillWidth: true
                    spacing: 18
                    Check { id: reuse; text: qsTr("Reuse NPZ cache") }
                    Check { id: exportPacks; text: qsTr("Export v1 Autobrane packs") }
                }
                Rule {}
                RowLayout {
                    Layout.fillWidth: true
                    Caption {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: page.picked < 2 ? qsTr("Select another model to build.") : qsTr("GPU Procrustes · %1 dimensions").arg(studio.selectedKDim)
                        font.pixelSize: 12
                    }
                    StudioButton {
                        objectName: "buildAtlas"
                        primary: true; accent: page.accent
                        implicitHeight: 38
                        enabled: page.picked >= 2
                        text: qsTr("Build Xenobrane")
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
                            ? qsTr("Build failed · %1").arg(modelData.error)
                            : (modelData.stage || (failed ? qsTr("Build failed") : ""))
                        Layout.fillWidth: true
                        RowLayout {
                            Caption {
                                objectName: "atlasJob_" + job.modelData.bundle_id
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                textFormat: Text.PlainText
                                text: [job.modelData.bundle_id, job.detail].filter(Boolean).join(" · ")
                                color: job.failed ? "#ff9292" : page.dim
                                wrapMode: job.failed ? Text.Wrap : Text.NoWrap
                                elide: job.failed ? Text.ElideNone : Text.ElideRight
                            }
                            Caption {
                                Layout.alignment: Qt.AlignTop
                                text: page.percent(job.modelData.progress || 0)
                                color: job.failed ? "#ff9292" : page.accent
                            }
                        }
                        ProgressBar { Layout.fillWidth: true; value: modelData.progress || 0 }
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
            radius: Math.min(8, theme.radius)
            ColumnLayout {
                id: result
                x: page.inset; y: page.inset
                width: parent.width - page.inset * 2
                spacing: page.shortWindow ? 7 : 14
                RowLayout {
                    Layout.fillWidth: true
                    Heading { text: qsTr("Model alignment"); font.pixelSize: page.narrow ? 17 : 20 }
                    Item { Layout.fillWidth: true }
                    Repeater {
                        model: [qsTr("Mutual 25-NN"), qsTr("Linear CKA")]
                        delegate: StudioButton {
                            required property int index
                            required property string modelData
                            objectName: "metric_" + index
                            text: modelData
                            compact: true
                            active: page.useCka === (index === 1)
                            accent: studio.secondaryCol
                            onClicked: studio.matrixMetric = index === 1 ? "cka" : "mnn25"
                        }
                    }
                }
                Caption {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: studio.bundleError ? "#ffaca6" : page.dim
                    text: studio.bundleError || (page.preview ? qsTr("Preview data. Build or open a bundle to see measured scores.")
                                       : qsTr("%1 models · %2 concepts").arg(page.count).arg(studio.formatCount(page.bundle.concept_count || 0)))
                }
                Flow {
                    Layout.fillWidth: true
                    visible: engine.xenoBundles.length > 0
                    spacing: 6
                    Repeater {
                        model: engine.xenoBundles
                        delegate: StudioButton {
                            required property var modelData
                            compact: true
                            width: Math.min(implicitWidth, parent.width)
                            active: !studio.openedBundle && modelData.bundle_id === page.bundle.bundle_id
                            text: (modelData.name || modelData.bundle_id) + "  ·  " + studio.formatCount(modelData.concept_count || 0) + " · " + (modelData.k_dim || 64) + "D"
                            onClicked: page.selectBundle(modelData)
                        }
                    }
                }
                Rule {}
                RowLayout {
                    Layout.fillWidth: true
                    Caption { text: qsTr("Mean pairwise similarity") }
                    Item { Layout.fillWidth: true }
                    Text {
                        font.pixelSize: 22; font.weight: Font.DemiBold
                        color: page.ink
                        text: page.ready ? page.percent(studio.meanOffDiag(page.scores, page.count)) : "—"
                    }
                }
                GridLayout {
                    id: matrix
                    visible: page.count > 0
                    Layout.fillWidth: true
                    Layout.preferredHeight: page.shortWindow ? 212 : Math.min(398, Math.max(280, page.count * 64 + 44))
                    columns: page.count + 1
                    columnSpacing: page.narrow ? 3 : 5; rowSpacing: page.narrow ? 3 : 5
                    Item { Layout.preferredWidth: page.narrow ? 70 : 94; Layout.maximumWidth: Layout.preferredWidth; Layout.preferredHeight: page.shortWindow ? 20 : 28 }
                    Repeater {
                        model: page.count
                        delegate: Caption {
                            required property int index
                            Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                            text: width < 54 ? page.shortName(index).slice(0, 4) : page.shortName(index)
                            font.pixelSize: page.narrow ? 11 : 12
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
                            Layout.fillWidth: true; Layout.fillHeight: true
                            Layout.minimumWidth: 0; Layout.preferredWidth: header ? (page.narrow ? 70 : 94) : 100
                            Layout.maximumWidth: header ? Layout.preferredWidth : Infinity
                            objectName: "alignmentCell_" + index
                            radius: Math.min(5, theme.radius)
                            color: header ? "transparent" : diagonal || !page.ready ? studio.cellCol
                                : Qt.tint("#182433", Qt.rgba(.23, .77, .76, .07 + Math.max(0, Math.min(1, score)) ** 2 * .8))
                            border.width: cellHover.hovered && !header ? 1 : 0
                            border.color: "#9aeddf"
                            Text {
                                anchors.fill: parent
                                text: cell.header ? page.shortName(cell.r) : !page.ready ? "—" : cell.width < 46 ? Math.round(cell.score * 100) + "%" : page.percent(cell.score)
                                color: cell.header || cell.diagonal ? page.dim : cell.score > .81 ? "#081e24" : "#f4fffe"
                                font.pixelSize: cell.header ? 12 : cell.width < 46 ? 10 : cell.width < 60 ? 11 : 14
                                font.weight: cell.header ? Font.Medium : Font.DemiBold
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
                            ToolTip.visible: cellHover.hovered
                            ToolTip.delay: 450
                            ToolTip.text: cellHover.hovered ? page.members[r] + " × " + page.members[c] + "   " + page.percent(score) : ""
                        }
                    }
                }
                Rule { Layout.topMargin: 8 }
                Repeater {
                    model: page.preview ? 0 : page.count
                    RowLayout {
                        required property int index
                        readonly property real rank: studio.memberEffectiveRank(index)
                        readonly property real variance: studio.memberVarianceCaptured(index)
                        visible: rank >= 0 || variance >= 0
                        Layout.fillWidth: true
                        Caption { text: page.shortName(parent.index); Layout.fillWidth: true; elide: Text.ElideRight }
                        Caption { text: parent.rank >= 0 ? qsTr("Rank %1").arg(parent.rank.toFixed(1)) : "—" }
                        Caption { text: parent.variance >= 0 ? qsTr("Variance %1").arg(page.percent(parent.variance)) : "—" }
                    }
                }
                Caption { visible: page.ready; text: page.hoveredIndex < 0 ? qsTr("Closest pair") : qsTr("Selected pair") }
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        Layout.fillWidth: true; Layout.minimumWidth: 0
                        text: page.pair < 0 ? qsTr("Scores unavailable") :
                            page.members[Math.floor(page.pair / page.count)] + "   ×   " + page.members[page.pair % page.count]
                        font.pixelSize: 15; font.weight: Font.DemiBold; color: page.ink
                        elide: Text.ElideRight
                    }
                    Text {
                        text: page.pair < 0 ? "—" : page.percent(page.scores[page.pair])
                        font.pixelSize: 16; font.weight: Font.DemiBold; color: "#78dacd"
                    }
                }
            }
        }
    }
}

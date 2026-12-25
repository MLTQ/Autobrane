#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPainter>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickItem>
#include <QQuickStyle>
#include <QScopeGuard>
#include <QQuickWindow>
#include <QTemporaryDir>
#include <QTcpServer>
#include <QTcpSocket>
#include <QtTest>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <vector>

#include "autobrane_flight.h"
#include "autobrane_tile.h"
#include "brane_atlas.h"
#include "engine_client.h"
#include "jacobian_lens_canvas.h"
#include "lens_widget.h"
#include "link_canvas.h"
#include "logit_lens_canvas.h"
#include "perplexity_histogram.h"
#include "portalfilepicker.h"
#include "space_viewer.h"
#include "svg_icon_provider.h"
#include "tap_scope.h"
#include "theme.h"
#include "translator.h"
#include "xenobrane_studio.h"

namespace {

QStringList g_qmlWarnings;
QtMessageHandler g_prevHandler = nullptr;

void captureQmlMessages(QtMsgType type, const QMessageLogContext &ctx, const QString &msg) {
    if (type == QtWarningMsg || type == QtCriticalMsg || type == QtFatalMsg) {
        if (msg.contains(QStringLiteral("qrc:/")) || msg.contains(QStringLiteral("QML")) ||
            msg.contains(QStringLiteral("TypeError")) || msg.contains(QStringLiteral("ReferenceError")) ||
            msg.contains(QStringLiteral("Unable to assign")) || msg.contains(QStringLiteral("Binding loop"))) {
            g_qmlWarnings.append(msg);
        }
    }
    if (g_prevHandler)
        g_prevHandler(type, ctx, msg);
}

// Repeater delegates have visual parents which can differ from their QObject parents.
QQuickItem *visibleItem(QQuickItem *item, const QString &name) {
    if (!item->isVisible())
        return nullptr;
    if (item->objectName() == name)
        return item;
    for (auto *child : item->childItems()) {
        if (auto *match = visibleItem(child, name))
            return match;
    }
    return nullptr;
}

// Exercise the same hit geometry used by the QML pointer, without tying
// tests to a particular font, window margin or column width.
QPoint readoutPoint(const FlightCanvas &item, int id, int depth = -1, const QString &model = {}) {
    for (int y = int(item.height()) - 10; y > 0; y -= 9) {
        for (int x = 20; x < item.width(); x += 11) {
            const auto hit = item.readoutHit(x, y);
            if (!hit.isEmpty() && hit["conceptId"].toInt() == id && hit["depthIndex"].toInt() == depth &&
                hit["modelId"].toString() == model) return QPoint(x, y);
        }
    }
    return {};
}

void renderReadout(FlightCanvas &item, const QString &mode) {
    item.setSize(QSizeF(920, 530));
    item.setDisplayMode(mode);
    QImage image(920, 530, QImage::Format_ARGB32_Premultiplied);
    QPainter painter(&image);
    item.paint(&painter);
}

}  // namespace

class AutobraneStudioTests : public QObject {
    Q_OBJECT

private slots:
    void themeFallsBackAndReadsRunnerPalettes() {
        QTemporaryDir dir;
        Theme theme(dir.path());
        QCOMPARE(theme.accent(), QStringLiteral("#FFD60A"));
        QCOMPARE(theme.accentForeground(), QStringLiteral("black"));
        QCOMPARE(theme.tabs().size(), 8);
        QVERIFY(theme.lightMode());

        // Unified monochrome Daylight Matte Stone chrome across all 8 workspaces,
        // with distinct per-model semantic identity accents.
        QSet<QString> grounds, accents;
        for (int i = 0; i < theme.tabs().size(); ++i) {
            theme.setActiveTab(i);
            const auto studio = theme.studio();
            for (const auto *key : {"ground", "well", "panel", "cell", "border", "accent", "secondary"})
                QVERIFY(QColor(studio.value(key).toString()).isValid());
            grounds.insert(studio["ground"].toString());
            accents.insert(studio["accent"].toString());
        }
        QCOMPARE(grounds.size(), 1);
        QCOMPARE(theme.ground(), QStringLiteral("#E3E2DC"));
        QCOMPARE(accents.size(), 8);

        // Verify live toggle to Obsidian Dark and back to Daylight Stone
        theme.toggleLightMode();
        QVERIFY(!theme.lightMode());
        QCOMPARE(theme.ground(), QStringLiteral("#050507"));
        theme.selectTabById(QStringLiteral("qwen4"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#A855F7"));
        theme.selectTabById(QStringLiteral("deepseek"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#38BDF8"));
        theme.selectTabById(QStringLiteral("cascade"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#76B900"));

        theme.toggleLightMode();
        QVERIFY(theme.lightMode());
        QCOMPARE(theme.ground(), QStringLiteral("#E3E2DC"));
        QVERIFY(theme.iconUrl(QStringLiteral("autobrane_mark"), QStringLiteral("#141416"))
                    .startsWith(QStringLiteral("image://mono/autobrane_mark/")));

        for (const QVariant &tv : theme.tabs()) {
            const QString dn = tv.toMap().value(QStringLiteral("displayName")).toString().toLower();
            QVERIFY(!dn.contains(QStringLiteral("qwunner")));
            QVERIFY(!dn.contains(QStringLiteral("squidling")));
            QVERIFY(!dn.contains(QStringLiteral("lechaton")));
            QVERIFY(!dn.contains(QStringLiteral("whalord")));
            QVERIFY(!dn.contains(QStringLiteral("mask")));
        }
    }

    void themeReadsAccentAndHyprlandRounding() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath(QStringLiteral("theme"));
        writeFile(dir.path() + QStringLiteral("/theme/colors.toml"), "accent = \"#112233\"\n");

        const QString response = dir.filePath(QStringLiteral("response.json"));
        const QString cmd = dir.filePath(QStringLiteral("hyprctl"));
        writeFile(cmd, "#!/bin/sh\ncat '" + response.toUtf8() + "'\n");
        QVERIFY(QFile::setPermissions(cmd, QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner));
        writeFile(response, "{\"int\":0}");

        Theme theme(dir.path(), nullptr, cmd);
        QCOMPARE(theme.accent(), QStringLiteral("#112233"));
        QCOMPARE(theme.accentForeground(), QStringLiteral("white"));
        QCOMPARE(theme.radius(), 0);

        writeFile(response, "{\"int\":8}");
        QTRY_COMPARE(theme.radius(), 8);
    }

    void translatorHandlesFallbacksAndPlurals() {
        QTemporaryDir dir;
        writeFile(dir.path() + QStringLiteral("/language"), "pt-BR\n");
        writeFile(dir.path() + QStringLiteral("/pt.json"), R"({"Save": "Guardar", "Open": "Abrir"})");
        writeFile(dir.path() + QStringLiteral("/pt-BR.json"), R"({"Save": "Salvar"})");

        Translator translator(dir.path() + QStringLiteral("/language"), dir.path());
        QCOMPARE(translator.language(), QStringLiteral("pt-BR"));
        QCOMPARE(translator.translate("Main", "Save"), QStringLiteral("Salvar"));
        QCOMPARE(translator.translate("Main", "Open"), QStringLiteral("Abrir"));
        QVERIFY(translator.translate("Main", "Quit").isNull());
        QCOMPARE(Translator::pluralCategory(QStringLiteral("ar"), 11), QStringLiteral("many"));
        QCOMPARE(Translator::pluralCategory(QStringLiteral("ja"), 5), QStringLiteral("other"));
    }

    void engineClientHardwareAgnosticIngestion() {
        EngineClient client;
        QCOMPARE(client.hasSidecarGpu(), false);
        QVERIFY(client.primaryGpuName().isEmpty());

        // Single-GPU machine: sidecar must remain hidden/false
        QJsonObject hw1{
            {QStringLiteral("has_sidecar_gpu"), false},
            {QStringLiteral("host_ram_total_mb"), 65536},
            {QStringLiteral("host_ram_avail_mb"), 48000},
            {QStringLiteral("cpu_threads"), 16},
            {QStringLiteral("gpus"),
             QJsonArray{QJsonObject{{QStringLiteral("device_id"), 0},
                                    {QStringLiteral("name"), QStringLiteral("Accelerator A")},
                                    {QStringLiteral("total_vram_mb"), 24576},
                                    {QStringLiteral("free_vram_mb"), 20000},
                                    {QStringLiteral("is_primary"), true},
                                    {QStringLiteral("is_sidecar"), false}}}},
        };
        client.ingestHardwareJson(hw1);
        QCOMPARE(client.primaryGpuName(), QStringLiteral("Accelerator A"));
        QCOMPARE(client.hasSidecarGpu(), false);
        QCOMPARE(client.cpuThreads(), 16);

        // Dual-GPU machine: sidecar appears dynamically
        QJsonObject hw2 = hw1;
        hw2.insert(QStringLiteral("has_sidecar_gpu"), true);
        hw2.insert(QStringLiteral("gpus"),
                   QJsonArray{
                       QJsonObject{{QStringLiteral("device_id"), 0},
                                   {QStringLiteral("name"), QStringLiteral("Primary Card X")},
                                   {QStringLiteral("total_vram_mb"), 24576},
                                   {QStringLiteral("free_vram_mb"), 12288},
                                   {QStringLiteral("is_primary"), true},
                                   {QStringLiteral("is_sidecar"), false}},
                       QJsonObject{{QStringLiteral("device_id"), 1},
                                   {QStringLiteral("name"), QStringLiteral("Sidecar Card Y")},
                                   {QStringLiteral("total_vram_mb"), 8192},
                                   {QStringLiteral("free_vram_mb"), 7000},
                                   {QStringLiteral("is_primary"), false},
                                   {QStringLiteral("is_sidecar"), true}},
                   });
        client.ingestHardwareJson(hw2);
        QCOMPARE(client.hasSidecarGpu(), true);
        QCOMPARE(client.sidecarGpuName(), QStringLiteral("Sidecar Card Y"));

        // Verify server_config (start_unloaded / auto_load) + auto_think ingestion
        QCOMPARE(client.startUnloaded(), true);
        QCOMPARE(client.autoLoad(), true);
        QCOMPARE(client.autoThink(), false);
        QJsonObject stObj;
        stObj.insert(QStringLiteral("active_model"), QStringLiteral(""));
        stObj.insert(QStringLiteral("server_config"),
                     QJsonObject{{QStringLiteral("start_unloaded"), true},
                                 {QStringLiteral("auto_load"), false}});
        stObj.insert(QStringLiteral("auto_think"),
                     QJsonObject{{QStringLiteral("enabled"), true},
                                 {QStringLiteral("min_budget"), 128},
                                 {QStringLiteral("max_budget"), 4096}});
        stObj.insert(QStringLiteral("last_auto_think"),
                     QJsonObject{{QStringLiteral("tier"), QStringLiteral("medium")},
                                 {QStringLiteral("think_budget"), 724}});
        client.ingestStatusJson(stObj);
        QCOMPARE(client.startUnloaded(), true);
        QCOMPARE(client.autoLoad(), false);
        QCOMPARE(client.autoThink(), true);
        QCOMPARE(client.lastAutoThink().value(QStringLiteral("tier")).toString(), QStringLiteral("medium"));
    }

    void logitAndJacobianCanvasesIngestPayloads() {
        LogitLensCanvas logit;
        QVariantMap logitRes;
        logitRes.insert(QStringLiteral("layers"), QVariantList{0, 12, 24});
        logitRes.insert(QStringLiteral("layer_labels"), QVariantList{"L0", "L12", "L24"});
        logitRes.insert(QStringLiteral("prompt_tokens"), QVariantList{"The", "capital", "is"});
        logitRes.insert(QStringLiteral("elapsed_ms"), 14.2);
        QVariantList cells;
        for (int l : {0, 12, 24}) {
            for (int p = 0; p < 3; ++p) {
                QVariantMap c;
                c.insert(QStringLiteral("layer"), l);
                c.insert(QStringLiteral("pos"), p);
                c.insert(QStringLiteral("entropy"), 4.2 - l * 0.12);
                c.insert(QStringLiteral("kl_to_final"), (24 - l) * 0.14);
                c.insert(QStringLiteral("top_k"),
                         QVariantList{QVariantMap{{QStringLiteral("id"), 100 + l},
                                                  {QStringLiteral("text"), l == 24 ? QStringLiteral(" Paris") : QStringLiteral(" city")},
                                                  {QStringLiteral("prob"), 0.25 + l * 0.028},
                                                  {QStringLiteral("logit"), 12.4}}});
                cells.append(c);
            }
        }
        logitRes.insert(QStringLiteral("cells"), cells);
        logit.setResult(logitRes);
        QVERIFY(logit.hasData());
        QCOMPARE(logit.layerCount(), 3);
        QCOMPARE(logit.posCount(), 3);
        QCOMPARE(logit.selectedCell().value(QStringLiteral("layerLabel")).toString(), QStringLiteral("L24"));

        JacobianLensCanvas jac;
        QVariantMap jacRes;
        jacRes.insert(QStringLiteral("src_layer"), 4);
        jacRes.insert(QStringLiteral("dst_layer"), 24);
        jacRes.insert(QStringLiteral("rank_me"), 5.72);
        jacRes.insert(QStringLiteral("frobenius_est"), 3.41);
        jacRes.insert(QStringLiteral("max_contraction"), 1.38);
        jacRes.insert(QStringLiteral("modes"),
                      QVariantList{
                          QVariantMap{{QStringLiteral("index"), 0},
                                      {QStringLiteral("sigma"), 1.38},
                                      {QStringLiteral("lyapunov"), 0.016},
                                      {QStringLiteral("input_vocab"), QVariantList{QVariantMap{{QStringLiteral("text"), QStringLiteral("bridge")}}}},
                                      {QStringLiteral("output_vocab"), QVariantList{QVariantMap{{QStringLiteral("text"), QStringLiteral("collapse")}}}}},
                          QVariantMap{{QStringLiteral("index"), 1},
                                      {QStringLiteral("sigma"), 0.74},
                                      {QStringLiteral("lyapunov"), -0.015}},
                      });
        jac.setResult(jacRes);
        QVERIFY(jac.hasData());
        QCOMPARE(jac.modes().size(), 2);
        QCOMPARE(jac.selectedMode().value(QStringLiteral("sigma")).toDouble(), 1.38);
    }

    void autobraneReadoutsMatchActiveCosine() {
        AutobraneFlightItem item;
        QCOMPARE(item.displayMode(), "stack");
        QVERIFY(!item.detailedMesh());
        item.setDepthT(1);
        const auto token = item.playT();
        const auto peak = item.topConcepts().first().toMap();
        const int id = peak["id"].toInt();
        for (const auto &mode : {QStringLiteral("map"), QStringLiteral("layers")}) {
            renderReadout(item, mode);
            const auto point = readoutPoint(item, id, mode == "map" ? -1 : 1);
            QVERIFY(!point.isNull());
            const auto hit = item.readoutHit(point.x(), point.y());
            QVERIFY(std::abs(hit["score"].toDouble() - peak["cos"].toDouble()) < 1.e-5);
            QCOMPARE(item.depthT(), 1.);
            QCOMPARE(item.playT(), token);
        }
        item.setDisplayMode("stack");
        item.setDetailedMesh(true);
        QVERIFY(item.detailedMesh());
        QVERIFY(item.readoutHit(60, 90).isEmpty());
    }

    void autobraneFlightIngestsXenobranePortedPins() {
        AutobraneFlightItem item;
        // Flat brane default, autorotate OFF default, full cortical stack ON default
        QCOMPARE(item.wrapGlobe(), false);
        QCOMPARE(item.autoSpin(), false);
        QCOMPARE(item.fullStack(), true);
        QVERIFY(!item.topConcepts().isEmpty());
        QVERIFY(!item.flightTokens().isEmpty());
        // Morphing to 3D Planet must never secretly force autorotate on
        item.setWrapGlobe(true);
        QCOMPARE(item.autoSpin(), false);
        item.setWrapGlobe(false);

        item.setModelKey(QStringLiteral("qwen4"));
        QVariantList locks{
            QVariantMap{{QStringLiteral("id"), QStringLiteral("xp_1")},
                        {QStringLiteral("label"), QStringLiteral("Topology")},
                        {QStringLiteral("concept_id"), 0},
                        {QStringLiteral("strength"), 1.25},
                        {QStringLiteral("directional_ablate"), false},
                        {QStringLiteral("origin"), QStringLiteral("xenobrane:frontier_v1")}},
            QVariantMap{{QStringLiteral("id"), QStringLiteral("xp_2")},
                        {QStringLiteral("label"), QStringLiteral("Boilerplate")},
                        {QStringLiteral("concept_id"), 1},
                        {QStringLiteral("strength"), 0.9},
                        {QStringLiteral("directional_ablate"), true},
                        {QStringLiteral("origin"), QStringLiteral("xenobrane:frontier_v1")}},
        };
        item.ingestServerSculptLocks(locks);
        QCOMPARE(item.sculptPins().size(), 2);
        QCOMPARE(item.sculptPins().at(0).toMap().value(QStringLiteral("origin")).toString(),
                 QStringLiteral("xenobrane:frontier_v1"));
        QCOMPARE(item.sculptPins().at(1).toMap().value(QStringLiteral("directionalAblate")).toBool(), true);
        QCOMPARE(item.lockedPinCount(), 2);
        item.locateSculptPin(QStringLiteral("xp_1"));
    }

    void xenobraneStudioLoadsV2BundleAndExportsPins() {
        QTemporaryDir dir;
        const QString bundlePath = dir.filePath(QStringLiteral("mini.xbrn2"));
        {
            QFile f(bundlePath);
            QVERIFY(f.open(QIODevice::WriteOnly));
            QJsonObject meta;
            meta.insert(QStringLiteral("bundle_id"), QStringLiteral("mini_xeno"));
            meta.insert(QStringLiteral("name"), QStringLiteral("Mini Xenobrane"));
            meta.insert(QStringLiteral("probe_bank_name"), QStringLiteral("test_bank"));
            meta.insert(QStringLiteral("domains"),
                        QJsonArray{QJsonObject{{QStringLiteral("n"), QStringLiteral("Science")},
                                               {QStringLiteral("c"), QStringLiteral("#38BDF8")},
                                               {QStringLiteral("lon"), 0.1},
                                               {QStringLiteral("lat"), 0.2}}});
            meta.insert(QStringLiteral("concepts"),
                        QJsonArray{
                            QJsonObject{{QStringLiteral("n"), QStringLiteral("Symmetry")},
                                        {QStringLiteral("fn"), QStringLiteral("Physical Symmetry")},
                                        {QStringLiteral("d"), 0}},
                            QJsonObject{{QStringLiteral("n"), QStringLiteral("Entropy")},
                                        {QStringLiteral("fn"), QStringLiteral("Shannon Entropy")},
                                        {QStringLiteral("d"), 0}},
                        });
            meta.insert(QStringLiteral("members"),
                        QJsonArray{QJsonObject{{QStringLiteral("display_name"), QStringLiteral("First")}},
                                   QJsonObject{{QStringLiteral("model_id"), QStringLiteral("second")}}});
            const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);

            f.write("XBRN", 4);
            const std::uint32_t hdr[5] = {2u, 2u, 4u, 2u, static_cast<std::uint32_t>(metaBytes.size())};
            f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            f.write(metaBytes);
            const float lon[2] = {-0.2f, 0.3f};
            const float lat[2] = {0.1f, -0.2f};
            const float can[2] = {0.5f, 0.4f};
            const float u[8] = {1, 0, 0, 0, 0, 1, 0, 0};
            f.write(reinterpret_cast<const char *>(lon), sizeof(lon));
            f.write(reinterpret_cast<const char *>(lat), sizeof(lat));
            f.write(reinterpret_cast<const char *>(can), sizeof(can));
            f.write(reinterpret_cast<const char *>(u), sizeof(u));
            const float alignment[] = {1, .25f, .25f, 1, 1, .75f, .75f, 1};
            f.write(reinterpret_cast<const char *>(alignment), sizeof(alignment));
        }

        XenobraneStudioItem xeno;
        // Flat brane default, autorotate OFF default, full cortical stack & pillar ON default
        QCOMPARE(xeno.wrapGlobe(), false);
        QCOMPARE(xeno.autoSpin(), false);
        QCOMPARE(xeno.fullStack(), true);
        QCOMPARE(xeno.showPillar(), true);
        QVERIFY(!xeno.topConcepts().isEmpty());
        QVERIFY(!xeno.flightTokens().isEmpty());
        xeno.setWrapGlobe(true);
        QCOMPARE(xeno.autoSpin(), false);
        xeno.setWrapGlobe(false);

        QVERIFY(xeno.loadBundleFile(bundlePath));
        QCOMPARE(xeno.bundleLoaded(), true);
        QCOMPARE(xeno.bundleId(), QStringLiteral("mini_xeno"));
        QCOMPARE(xeno.conceptCount(), 2);
        const auto summary = xeno.bundleSummary();
        QCOMPARE(summary["member_names"].toStringList(), QStringList({"First", "second"}));
        QCOMPARE(summary["mnn25_matrix"].toList().value(1).toDouble(), .25);
        QCOMPARE(summary["cka_matrix"].toList().value(1).toDouble(), .75);
        QFile bundle(bundlePath);
        QVERIFY(bundle.resize(bundle.size() - sizeof(float)));
        QVERIFY(!xeno.loadBundleFile(bundlePath));
        QCOMPARE(xeno.bundleSummary(), summary);

        // Two unit vectors with known projections, sampled at different
        // tap counts. The bundle's Symmetry direction is the first basis axis.
        auto trace = [](const QString &id, std::vector<float> z) {
            const QByteArray bytes(reinterpret_cast<const char *>(z.data()), z.size() * sizeof(float));
            return QVariantMap{{"model_id", id}, {"num_tokens", 1}, {"num_taps", int(z.size()/4)},
                               {"token_texts", QStringList{"a"}}, {"z_proj_b64", bytes.toBase64()}};
        };
        xeno.ingestFlightResult({{"k_dim", 4}, {"traces", QVariantList{
            trace("first", {1,0,0,0, 0,1,0,0, -1,0,0,0}),
            trace("second", {0,1,0,0, 1,0,0,0})}}});
        xeno.setDepthT(1.);
        renderReadout(xeno, "models");
        auto value = [&](int d, const QString &model) {
            const auto point = readoutPoint(xeno, 0, d, model);
            return xeno.readoutHit(point.x(), point.y()).value("score", -99.).toDouble();
        };
        QVERIFY(std::abs(value(-1, "second") - std::sqrt(.5)) < 1.e-5);
        QCOMPARE(value(-1, "first"), 0.);
        xeno.setFocusModel("first");
        renderReadout(xeno, "layers");
        QCOMPARE(value(0, {}), 1.);
        QCOMPARE(value(1, {}), 0.);
        QCOMPARE(value(2, {}), -1.);
        xeno.setCompareMode("diff");
        renderReadout(xeno, "map");
        QVERIFY(!readoutPoint(xeno, 0).isNull());
        // Even when the labels must be thinned, every depth must remain
        // addressable. Sample each column at its center using the header hit.
        std::vector<float> deep(80 * 4);
        for (int i = 0; i < 80; ++i) deep[4*i] = i % 2 ? -1.f : 1.f;
        xeno.ingestFlightResult({{"k_dim", 4}, {"traces", QVariantList{trace("deep", deep)}}});
        xeno.setCompareMode("overlay");
        renderReadout(xeno, "layers");
        QSet<int> depths;
        for (int x = 0; x < int(xeno.width()); ++x) {
            const auto hit = xeno.readoutHit(x, 450);
            if (hit.isEmpty() || hit["depthIndex"].toInt() < 0) continue;
            const int d = hit["depthIndex"].toInt();
            depths.insert(d);
            if (hit["conceptId"].toInt() == 0)
                QVERIFY(std::abs(hit["score"].toDouble() - (d % 2 ? -1. : 1.)) < 1.e-5);
        }
        QCOMPARE(depths.size(), 80);
        xeno.addPinForConcept(0, 1.4);
        xeno.addPinForConcept(1, -0.8);
        xeno.locatePin(xeno.pins().at(0).toMap().value(QStringLiteral("id")).toString());
        const QVariantList payload = xeno.exportPinsPayload();
        QCOMPARE(payload.size(), 2);
        QCOMPARE(payload.at(0).toMap().value(QStringLiteral("label")).toString(), QStringLiteral("Symmetry"));
        QCOMPARE(payload.at(1).toMap().value(QStringLiteral("delta_beta")).toDouble(), -0.8);
    }

    void perplexityHistogramCapsAt1000AndIngestsLiveSnapshot() {
        PerplexityHistogramItem hist;
        QCOMPARE(hist.maxTokens(), 1000);
        for (int i = 0; i < 1250; ++i) {
            const double ppl = (i == 1200) ? 14.5 : (1.15 + (i % 7) * 0.25);
            hist.pushToken(QStringLiteral("tok%1").arg(i), ppl, -std::log(ppl), i < 300);
        }
        QCOMPARE(hist.tokenCount(), 1000);
        QCOMPARE(hist.totalEmitted(), 1250);
        QVERIFY(hist.maxPpl() >= 14.4);
        QVERIFY(hist.meanPpl() > 1.0 && hist.meanPpl() < 5.0);

        EngineClient ec;
        QJsonArray arr;
        for (int i = 0; i < 12; ++i) {
            arr.append(QJsonObject{
                {QStringLiteral("id"), 100 + i},
                {QStringLiteral("text"), QStringLiteral(" word%1").arg(i)},
                {QStringLiteral("logprob"), -0.4 - 0.1 * i},
                {QStringLiteral("ppl"), std::exp(0.4 + 0.1 * i)},
                {QStringLiteral("is_thinking"), i < 4},
            });
        }
        ec.ingestLiveSnapshotJson(QJsonObject{
            {QStringLiteral("run_id"), 7},
            {QStringLiteral("version"), 42},
            {QStringLiteral("endpoint"), QStringLiteral("/v1/chat/completions")},
            {QStringLiteral("model_key"), QStringLiteral("qwen4")},
            {QStringLiteral("model_id"), QStringLiteral("Qwen4-35B-A3B-NVFP4")},
            {QStringLiteral("prompt_preview"), QStringLiteral("Explain Procrustes alignment")},
            {QStringLiteral("reasoning"), QStringLiteral("First consider orthogonal rotation R...")},
            {QStringLiteral("content"), QStringLiteral("Orthogonal Procrustes minimizes ||AR - B||_F.")},
            {QStringLiteral("generated_tokens"), 12},
            {QStringLiteral("decode_tps"), 84.2},
            {QStringLiteral("finished"), false},
            {QStringLiteral("mean_ppl"), 2.41},
            {QStringLiteral("max_ppl"), 4.48},
            {QStringLiteral("last_ppl"), 4.48},
            {QStringLiteral("token_ppls"), arr},
        });
        QCOMPARE(ec.liveRunId(), 7);
        QCOMPARE(ec.liveModelKey(), QStringLiteral("qwen4"));
        QCOMPARE(ec.liveFinished(), false);
        QCOMPARE(ec.liveTokenPpls().size(), 12);
        hist.setTokensFromList(ec.liveTokenPpls(), ec.liveGeneratedTokens());
        QCOMPARE(hist.tokenCount(), 12);
    }

    void cascadePreviewLiveTapsAndGlobalSocketRouting() {
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        const QString sockPath = tmp.filePath(QStringLiteral("test-autobrane-taps.sock"));

        TapScopeItem globalScope;
        globalScope.setSocketPath(sockPath);
        globalScope.registerTokenText(101, QStringLiteral("Hello"));
        globalScope.registerTokenText(102, QStringLiteral(" Cascade"));
        globalScope.registerTokenText(103, QStringLiteral("!"));
        globalScope.registerTokenText(201, QStringLiteral("Second"));

        AutobraneFlightItem cascadeFlight;
        cascadeFlight.setModelKey(QStringLiteral("cascade"));
        cascadeFlight.setFallbackTapLabels({QStringLiteral("L5"), QStringLiteral("L12"),
                                            QStringLiteral("L19"), QStringLiteral("L26"),
                                            QStringLiteral("L33"), QStringLiteral("L42"),
                                            QStringLiteral("L47"), QStringLiteral("L51")});
        cascadeFlight.setAcceptLiveTaps(true);
        cascadeFlight.setSource(&globalScope);

        AutobraneFlightItem inactiveFlight;
        inactiveFlight.setModelKey(QStringLiteral("qwen4"));
        inactiveFlight.setAcceptLiveTaps(false);
        inactiveFlight.setSource(&globalScope);

        // Initially on preview atlas with 16 synthetic preview steps
        QCOMPARE(cascadeFlight.isPreviewAtlas(), true);
        QCOMPARE(cascadeFlight.hasPreviewSteps(), true);
        QCOMPARE(cascadeFlight.tokenCount(), 16);

        // Send genuine Cascade-shaped ITAP datagrams (8 taps x 2688 hidden_dim) over AF_UNIX!
        struct RawTapHdr {
            std::uint32_t magic;
            std::uint16_t version;
            std::uint16_t phase;
            std::uint16_t num_taps;
            std::uint16_t hidden_dim;
            std::uint32_t seq;
            std::int32_t token_id;
            std::int32_t pos;
            std::uint16_t spec_accepted;
            std::uint16_t spec_width;
            std::uint32_t reserved;
            std::uint64_t timestamp_us;
        };
        static_assert(sizeof(RawTapHdr) == 40);

        const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
        QVERIFY(fd >= 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        const QByteArray sp = sockPath.toUtf8();
        std::memcpy(addr.sun_path, sp.constData(), static_cast<std::size_t>(sp.size()) + 1);

        auto sendItap = [&](std::uint16_t phase, std::int32_t tokId, std::int32_t pos, std::uint32_t seq) {
            constexpr int T = 8;
            constexpr int H = 2688;
            std::vector<std::uint8_t> pkt(sizeof(RawTapHdr) + std::size_t(T) * H * 2, 0);
            RawTapHdr hdr{};
            hdr.magic = 0x50415449u;
            hdr.version = 1;
            hdr.phase = phase;
            hdr.num_taps = T;
            hdr.hidden_dim = H;
            hdr.seq = seq;
            hdr.token_id = tokId;
            hdr.pos = pos;
            hdr.reserved = 0x80000000u | (phase == 1 && tokId == 102 ? 0x40000000u : 0u) | 700u;
            hdr.timestamp_us = 1000000ULL + seq * 20000ULL;
            std::memcpy(pkt.data(), &hdr, sizeof(hdr));
            auto *bf = reinterpret_cast<std::uint16_t *>(pkt.data() + sizeof(hdr));
            for (int d = 0; d < T; ++d) {
                for (int i = 0; i < H; ++i) {
                    const float v = std::sin(float(i + 1) * 0.01f + float(seq) * 0.3f + float(d) * 0.5f);
                    std::uint32_t u = 0;
                    std::memcpy(&u, &v, 4);
                    bf[std::size_t(d) * H + i] = static_cast<std::uint16_t>(u >> 16);
                }
            }
            const ssize_t sent = ::sendto(fd, pkt.data(), pkt.size(), 0,
                                          reinterpret_cast<const sockaddr *>(&addr), sizeof(addr));
            QCOMPARE(sent, ssize_t(pkt.size()));
        };

        // Prompt 1: prefill pos=5, decode pos=6, 7
        sendItap(0, 101, 5, 1);
        sendItap(1, 102, 6, 2);
        sendItap(1, 103, 7, 3);
        QTRY_COMPARE(cascadeFlight.tokenCount(), 3);
        QCOMPARE(cascadeFlight.hasPreviewSteps(), false);
        QCOMPARE(cascadeFlight.numTaps(), 8);
        QCOMPARE(cascadeFlight.tapLabels().at(0), QStringLiteral("L5"));
        QCOMPARE(cascadeFlight.tapLabels().at(7), QStringLiteral("L51"));
        // Verify inactive model did NOT ingest Cascade's live taps!
        QCOMPARE(inactiveFlight.hasPreviewSteps(), true);
        QCOMPARE(inactiveFlight.tokenCount(), 16);

        // Flush throttled token ribbon & verify decoded token strings (never "#101"!)
        cascadeFlight.setGenerationBusy(true);
        cascadeFlight.setGenerationBusy(false);
        const QVariantList toks = cascadeFlight.flightTokens();
        QCOMPARE(toks.size(), 3);
        QCOMPARE(toks.at(0).toMap().value(QStringLiteral("tok")).toString(), QStringLiteral("Hello"));
        QCOMPARE(toks.at(1).toMap().value(QStringLiteral("tok")).toString(), QStringLiteral(" Cascade"));
        QCOMPARE(toks.at(1).toMap().value(QStringLiteral("thinking")).toBool(), true);
        QCOMPARE(toks.at(2).toMap().value(QStringLiteral("tok")).toString(), QStringLiteral("!"));

        // Prompt 2: LONGER prompt (prefill pos=40 > previous decode pos=7) MUST cleanly reset!
        sendItap(0, 201, 40, 4);
        QTRY_COMPARE(cascadeFlight.tokenCount(), 1);
        cascadeFlight.setGenerationBusy(true);
        cascadeFlight.setGenerationBusy(false);
        QCOMPARE(cascadeFlight.flightTokens().at(0).toMap().value(QStringLiteral("tok")).toString(),
                 QStringLiteral("Second"));

        // Also verify fast SSPC v1 vocab loading if Cascade's Space pack exists on disk
        const QString cascadeSpace =
            QDir::homePath() + QStringLiteral("/.local/share/autobrane/space/cascade-3-30b-space.bin");
        if (QFileInfo::exists(cascadeSpace)) {
            TapScopeItem sspcScope;
            sspcScope.setVocabPath(cascadeSpace);
            QTRY_VERIFY(!sspcScope.resolveTokenText(100).isEmpty());
        }

        ::close(fd);
    }

    void selfieLiftsUseEachMemberAndGuardLayerMismatch() {
        QTemporaryDir dir;
        QFile file(dir.filePath("probes.xbrn2"));
        QVERIFY(file.open(QIODevice::WriteOnly));
        // Both map points are basis axes. The first member's fit maps them
        // directly; the second swaps the two axes and has a different width.
        QJsonArray members;
        for (int i = 0; i < 2; ++i) {
            members.append(QJsonObject{{"model_id",i ? "second" : "first"}, {"hidden_dim",3+i},
                                       {"num_taps",1}, {"tap_labels",QJsonArray{"L9"}}});
        }
        QJsonObject meta{{"bundle_id","probes"}, {"members",members},
                         {"concepts",QJsonArray{QJsonObject{{"n","One"}}, QJsonObject{{"n","Two"}}}}};
        auto bytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);
        const quint32 hdr[]{2,2,2,2,quint32(bytes.size())};
        file.write("XBRN",4);
        file.write(reinterpret_cast<const char *>(hdr),sizeof(hdr));
        file.write(bytes);
        auto write = [&](const std::vector<float> &v) {
            file.write(reinterpret_cast<const char *>(v.data()),qint64(v.size()*4));
        };
        write({-.5f,.5f, 0,0, .5f,.5f, 1,0,0,1}); // coordinates, canopy, shared directions
        write(std::vector<float>(8)); // alignment matrices
        for (int i = 0; i < 2; ++i) {
            const int h = 3+i, block = i ? 0 : 9;
            file.write(reinterpret_cast<const char *>(&block),4);
            write(std::vector<float>(1+h+2*h));
            std::vector<float> inverse(2*h);
            inverse[i] = inverse[h+1-i] = 1;
            write(inverse);
            write(std::vector<float>(2+4));
        }
        file.close();
        XenobraneStudioItem map;
        QVERIFY(map.loadBundleFile(file.fileName()));
        const float z[] = {0,1};
        const QByteArray data(reinterpret_cast<const char *>(z),sizeof(z));
        QVariantList traces;
        for (auto id : {"first","second"})
            traces.append(QVariantMap{{"model_id",id}, {"num_tokens",1}, {"num_taps",1},
                                      {"z_proj_b64",data.toBase64()}});
        map.ingestFlightResult({{"bundle_id","probes"}, {"k_dim",2}, {"traces",traces}});
        renderReadout(map,"map");
        map.setProbing(true);
        const auto pos = readoutPoint(map,0);
        QVERIFY(!pos.isNull());
        map.probeAt(pos.x(),pos.y());
        QCOMPARE(map.probes()->targets(), QStringList({"first","second"}));
        const auto &rows = map.probes()->markers().front().readings;
        QCOMPARE(rows.front().residual.size(),12);
        QCOMPARE(rows.back().residual.size(),16);
        float a[3], b[4];
        std::memcpy(a,rows.front().residual.data(),sizeof(a));
        std::memcpy(b,rows.back().residual.data(),sizeof(b));
        QVERIFY(!rows.front().conceptOnly && rows.front().block == 9);
        QVERIFY(std::abs(a[0] - .85/std::hypot(.85,.15)) < 1.e-5);
        QVERIFY(std::abs(a[1] - .15/std::hypot(.85,.15)) < 1.e-5);
        QVERIFY(rows.back().conceptOnly);
        QCOMPARE(b[0],0.f);
        QCOMPARE(b[1],1.f);
        QVERIFY(map.pins().empty());
        map.setVisibleModels({"second"});
        map.probes()->clear();
        renderReadout(map,"map");
        map.probeAt(pos.x(),pos.y());
        QCOMPARE(map.probes()->targets(), QStringList({"second"}));
        map.loadPreviewFlight("test",{"first"});
        QVERIFY(map.probes()->points().isEmpty());
    }

    void multiModelFlightOutputsAndDistinctAutobranes() {
        QTemporaryDir dir;
        auto writeV1Pack = [&](const QString &filename, const QString &famTag,
                               const QStringList &conceptNames, int numTaps,
                               const QStringList &tapLabels) -> QString {
            const QString path = dir.filePath(filename);
            QFile f(path);
            if (!f.open(QIODevice::WriteOnly)) return {};
            const int C = conceptNames.size();
            const int K = 2;
            const int H = 4;
            QJsonArray concepts;
            for (int i = 0; i < C; ++i) {
                concepts.append(QJsonObject{{QStringLiteral("n"), conceptNames[i]},
                                            {QStringLiteral("d"), 0}});
            }
            QJsonArray taps;
            for (const auto &tl : tapLabels) taps.append(tl);
            QJsonObject meta{
                {QStringLiteral("fam_tag"), famTag},
                {QStringLiteral("mode"), QStringLiteral("single_model_autobrane")},
                {QStringLiteral("tap_labels"), taps},
                {QStringLiteral("domains"),
                 QJsonArray{QJsonObject{{QStringLiteral("n"), QStringLiteral("Geometry")},
                                        {QStringLiteral("c"), QStringLiteral("#38BDF8")},
                                        {QStringLiteral("lon"), 0.0},
                                        {QStringLiteral("lat"), 0.0}}}},
                {QStringLiteral("concepts"), concepts},
            };
            const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);
            const quint32 hdr[7] = {1u, quint32(C), quint32(K), quint32(numTaps), quint32(H), 1u,
                                    quint32(metaBytes.size())};
            f.write("XBRN", 4);
            f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            // tap_blocks[T], probe_cos[T]
            std::vector<qint32> blocks(static_cast<std::size_t>(numTaps), 1);
            f.write(reinterpret_cast<const char *>(blocks.data()), qint64(blocks.size() * 4));
            std::vector<float> probeCos(static_cast<std::size_t>(numTaps), 0.9f);
            f.write(reinterpret_cast<const char *>(probeCos.data()), qint64(probeCos.size() * 4));
            // lon[C], lat[C], canopy[C], u_xeno[C*K]
            std::vector<float> lon(static_cast<std::size_t>(C), 0.f);
            std::vector<float> lat(static_cast<std::size_t>(C), 0.f);
            std::vector<float> can(static_cast<std::size_t>(C), 0.5f);
            std::vector<float> u(static_cast<std::size_t>(C * K), 0.f);
            for (int i = 0; i < C; ++i) {
                lon[static_cast<std::size_t>(i)] = (i == 0) ? -0.45f : 0.45f;
                lat[static_cast<std::size_t>(i)] = (i == 0) ? 0.35f : -0.35f;
                u[static_cast<std::size_t>(i * K + (i % K))] = 1.f;
            }
            auto writeF = [&](const std::vector<float> &v) {
                f.write(reinterpret_cast<const char *>(v.data()), qint64(v.size() * 4));
            };
            writeF(lon);
            writeF(lat);
            writeF(can);
            writeF(u);
            // mu_x[T*H], w_pk[T*H*K], mu_t[T*K]
            std::vector<float> skip(static_cast<std::size_t>(numTaps) * (H + H * K + K), 0.f);
            writeF(skip);
            f.write(metaBytes);
            f.close();
            return path;
        };

        const QString packA = writeV1Pack(QStringLiteral("qwen4_auto.bin"), QStringLiteral("Qwen4-1K"),
                                          {QStringLiteral("AlphaWave"), QStringLiteral("BetaField")}, 2,
                                          {QStringLiteral("L4"), QStringLiteral("L12")});
        const QString packB = writeV1Pack(QStringLiteral("inkling_auto.bin"), QStringLiteral("Inkling-1K"),
                                          {QStringLiteral("GammaOrbit"), QStringLiteral("DeltaSpin")}, 3,
                                          {QStringLiteral("V5"), QStringLiteral("V17"), QStringLiteral("V41")});
        QVERIFY(!packA.isEmpty() && !packB.isEmpty());

        auto atlasA = BraneAtlas::loadV1Pack(packA);
        auto atlasB = BraneAtlas::loadV1Pack(packB);
        QVERIFY(atlasA && atlasA->conceptCount() == 2 && atlasA->kDim == 2);
        QVERIFY(atlasB && atlasB->conceptCount() == 2 && atlasB->kDim == 2);
        QCOMPARE(atlasA->concepts[0].name, QStringLiteral("AlphaWave"));
        QCOMPARE(atlasB->concepts[0].name, QStringLiteral("GammaOrbit"));

        auto encodeF = [](const std::vector<float> &v) -> QString {
            return QString::fromLatin1(
                QByteArray(reinterpret_cast<const char *>(v.data()), int(v.size() * sizeof(float))).toBase64());
        };

        // Qwen4 has both shared Xenobrane (64D) and distinct packA Autobrane (2D, pointing at AlphaWave [1,0])
        std::vector<float> zXeno(64, 0.f);
        zXeno[0] = 1.f;
        std::vector<float> zAutoA = {1.f, 0.f, 1.f, 0.f};  // 1 tok * 2 taps * 2D -> AlphaWave
        std::vector<float> zAutoB = {0.f, 1.f, 0.f, 1.f, 0.f, 1.f};  // 1 tok * 3 taps * 2D -> DeltaSpin

        XenobraneStudioItem studio;
        studio.ingestFlightResult(QVariantMap{
            {QStringLiteral("bundle_id"), QStringLiteral("preview_atlas")},
            {QStringLiteral("prompt"), QStringLiteral("Explain symmetry across models")},
            {QStringLiteral("k_dim"), 64},
            {QStringLiteral("traces"),
             QVariantList{
                 QVariantMap{
                     {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                     {QStringLiteral("display_name"), QStringLiteral("Qwen 4")},
                     {QStringLiteral("has_xenobrane"), true},
                     {QStringLiteral("num_tokens"), 1},
                     {QStringLiteral("num_taps"), 1},
                     {QStringLiteral("k_dim"), 64},
                     {QStringLiteral("tap_labels"), QVariantList{QStringLiteral("L34")}},
                     {QStringLiteral("token_texts"), QVariantList{QStringLiteral("Symmetry")}},
                     {QStringLiteral("z_proj_b64"), encodeF(zXeno)},
                     {QStringLiteral("output_text"), QStringLiteral("Qwen explains orthogonal symmetry cleanly.")},
                     {QStringLiteral("generated_tokens"), 80},
                     {QStringLiteral("decode_tps"), 72.5},
                     {QStringLiteral("elapsed_ms"), 1100.0},
                     {QStringLiteral("has_autobrane"), true},
                     {QStringLiteral("autobrane_pack_path"), packA},
                     {QStringLiteral("autobrane_fam_tag"), QStringLiteral("Qwen4-1K")},
                     {QStringLiteral("autobrane_concept_count"), 2},
                     {QStringLiteral("autobrane_k_dim"), 2},
                     {QStringLiteral("autobrane_num_taps"), 2},
                     {QStringLiteral("autobrane_tap_labels"), QVariantList{QStringLiteral("L4"), QStringLiteral("L12")}},
                     {QStringLiteral("autobrane_z_proj_b64"), encodeF(zAutoA)},
                     {QStringLiteral("autobrane_oob_b64"), encodeF({0.20f, 0.15f})},
                 },
                 QVariantMap{
                     {QStringLiteral("model_id"), QStringLiteral("inkling")},
                     {QStringLiteral("display_name"), QStringLiteral("Inkling-1B")},
                     {QStringLiteral("has_xenobrane"), false},
                     {QStringLiteral("num_tokens"), 1},
                     {QStringLiteral("num_taps"), 0},
                     {QStringLiteral("token_texts"), QVariantList{QStringLiteral("Invariance")}},
                     {QStringLiteral("output_text"), QStringLiteral("Inkling focuses on group invariance.")},
                     {QStringLiteral("generated_tokens"), 40},
                     {QStringLiteral("decode_tps"), 115.0},
                     {QStringLiteral("elapsed_ms"), 420.0},
                     {QStringLiteral("has_autobrane"), true},
                     {QStringLiteral("autobrane_pack_path"), packB},
                     {QStringLiteral("autobrane_fam_tag"), QStringLiteral("Inkling-1K")},
                     {QStringLiteral("autobrane_concept_count"), 2},
                     {QStringLiteral("autobrane_k_dim"), 2},
                     {QStringLiteral("autobrane_num_taps"), 3},
                     {QStringLiteral("autobrane_tap_labels"), QVariantList{QStringLiteral("V5"), QStringLiteral("V17"), QStringLiteral("V41")}},
                     {QStringLiteral("autobrane_z_proj_b64"), encodeF(zAutoB)},
                     {QStringLiteral("autobrane_oob_b64"), encodeF({0.30f, 0.25f, 0.18f})},
                 },
             }},
        });

        QCOMPARE(studio.hasRealOutputs(), true);
        QCOMPARE(studio.maxOutputTokens(), 80);
        const QVariantList outs = studio.modelOutputs();
        QCOMPARE(outs.size(), 2);
        QCOMPARE(outs[0].toMap().value(QStringLiteral("model_id")).toString(), QStringLiteral("qwen4"));
        QCOMPARE(outs[0].toMap().value(QStringLiteral("rel_length_ratio")).toDouble(), 1.0);
        QCOMPARE(outs[1].toMap().value(QStringLiteral("model_id")).toString(), QStringLiteral("inkling"));
        QCOMPARE(outs[1].toMap().value(QStringLiteral("rel_length_ratio")).toDouble(), 0.5);

        // Distinct per-model tiles return distinct atlases & peaks
        const auto tileA = studio.buildAutobraneTile(QStringLiteral("qwen4"));
        const auto tileB = studio.buildAutobraneTile(QStringLiteral("inkling"));
        QVERIFY(tileA.valid && tileA.hasDistinctAutobrane);
        QVERIFY(tileB.valid && tileB.hasDistinctAutobrane);
        QCOMPARE(tileA.topConcept, QStringLiteral("AlphaWave"));
        QCOMPARE(tileB.topConcept, QStringLiteral("DeltaSpin"));

        // Inspect Inkling's distinct Autobrane even though it is NOT in the Xenobrane bundle
        studio.openModelAutobrane(QStringLiteral("inkling"));
        QCOMPARE(studio.braneSpace(), QStringLiteral("autobrane"));
        QCOMPARE(studio.focusModel(), QStringLiteral("inkling"));
        QCOMPARE(studio.conceptCount(), 2);
        QCOMPARE(studio.tapLabels(), QStringList({QStringLiteral("V5"), QStringLiteral("V17"), QStringLiteral("V41")}));
        QCOMPARE(studio.topConcepts().first().toMap().value(QStringLiteral("name")).toString(), QStringLiteral("DeltaSpin"));
        renderReadout(studio, QStringLiteral("map"));
        renderReadout(studio, QStringLiteral("layers"));

        // Paint AutobraneTileItem offscreen cleanly
        AutobraneTileItem tileItem;
        tileItem.setStudio(&studio);
        tileItem.setModelId(QStringLiteral("inkling"));
        tileItem.setSize(QSizeF(420, 220));
        QImage tileImg(420, 220, QImage::Format_ARGB32_Premultiplied);
        QPainter tilePainter(&tileImg);
        tileItem.paint(&tilePainter);
        QCOMPARE(tileItem.topConcept(), QStringLiteral("DeltaSpin"));
        QCOMPARE(tileItem.hasDistinctAutobrane(), true);

        // Switch back to shared Xenobrane view
        studio.openXenobraneView();
        QCOMPARE(studio.braneSpace(), QStringLiteral("xenobrane"));
        QVERIFY(studio.conceptCount() >= 64);
    }

    void selfieGroupsKeepOriginalsAndRejectMeaningChanges() {
        QVERIFY(SelfieComparison::similar("Social context.", " SOCIAL   context!"));
        QVERIFY(SelfieComparison::similar("geometric symmetries", "geometric symetries"));
        QVERIFY(!SelfieComparison::similar("The model is active", "The model is not active"));
        QVERIFY(!SelfieComparison::similar("Species 17234", "Species 17235"));
        QVERIFY(!SelfieComparison::similar("positive +2", "positive -2"));
        QVERIFY(!SelfieComparison::similar("cat", "car"));
    }

    void selfieComparisonSwitchesOncePerModel() {
        QTcpServer server;
        QVERIFY(server.listen(QHostAddress::LocalHost));
        SelfieComparison probes(nullptr);
        const auto base = QString("http://127.0.0.1:%1").arg(server.serverPort());
        QString current = "primary";
        QStringList loads, decoded, routes;
        bool busy = false, stopAfterLoad = false;
        connect(&server, &QTcpServer::newConnection, &server, [&] {
            while (auto *sock = server.nextPendingConnection()) {
                auto buf = std::make_shared<QByteArray>();
                connect(sock, &QTcpSocket::readyRead, sock, [&, sock, buf] {
                    buf->append(sock->readAll());
                    const int end = buf->indexOf("\r\n\r\n");
                    if (end < 0) return;
                    int length = 0;
                    for (auto line : buf->left(end).split('\n'))
                        if (line.toLower().startsWith("content-length:")) length = line.mid(15).trimmed().toInt();
                    if (buf->size() < end+4+length) return;
                    const auto route = buf->split(' ').at(1);
                    routes << QString::fromUtf8(route);
                    const auto body = QJsonDocument::fromJson(buf->mid(end+4,length)).object();
                    QJsonObject result{{"ok",true}};
                    if (route == "/v1/health") {
                        result["engine"] = "autobrane";
                        result["active_model"] = current;
                        result["swapping"] = busy;
                    } else if (route == "/v1/load" || route == "/v1/unload") {
                        current = body["model"].toString();
                        loads << current;
                        result["active_model"] = current;
                        if (stopAfterLoad) probes.cancel();
                    } else {
                        QCOMPARE(route, "/v1/autobrane/decode_peak");
                        QCOMPARE(body["model"].toString(), current);
                        const auto bytes = QByteArray::fromBase64(body["residual_b64"].toString().toLatin1());
                        QCOMPARE(bytes.size(), current == "one" ? 8 : 12);
                        decoded << current;
                        result["model"] = current;
                        result["text"] = current == "one" ? "Wave function." : "wave function";
                        if (current == "bad") {
                            result["ok"] = false;
                            result["error"] = "Unsupported model";
                        }
                    }
                    const auto json = QJsonDocument(result).toJson(QJsonDocument::Compact);
                    sock->write("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                                QByteArray::number(json.size()) + "\r\n\r\n" + json);
                    connect(sock, &QTcpSocket::disconnected, sock, &QObject::deleteLater);
                    sock->flush();
                    sock->disconnectFromHost();
                });
            }
        });
        for (int i = 0; i < 2; ++i) {
            SelfieComparison::Point point;
            point.key = QString::number(i);
            for (const auto *model : {"one","bad","two"}) {
                SelfieComparison::Reading r;
                r.name = r.model = model;
                r.residual = QByteArray(r.model == "one" ? 8 : 12, 'x');
                point.readings.push_back(r);
            }
            probes.add(point);
        }
        QVERIFY(probes.ready());
        QCOMPARE(probes.targets(), QStringList({"one","bad","two"}));
        probes.run(base);
        QVERIFY(probes.busy());
        QTRY_VERIFY(!probes.busy());
        QVERIFY2(!loads.isEmpty(), qPrintable(probes.status() + " " + routes.join(",")));
        QCOMPARE(loads, QStringList({"one","bad","two","primary"}));
        QCOMPARE(decoded, QStringList({"one","one","bad","bad","two","two"}));
        for (const auto &point : probes.points()) {
            auto groups = point.toMap()["groups"].toList();
            QCOMPARE(groups.size(), 2);
            const auto members = groups.first().toMap()["members"].toList();
            QCOMPARE(members.size(), 2);
            QCOMPARE(members[0].toMap()["answer"].toString(), "Wave function.");
            QCOMPARE(members[1].toMap()["answer"].toString(), "wave function");
            QCOMPARE(groups.last().toMap()["error"].toString(), "Unsupported model");
        }
        busy = true;
        probes.run(base);
        QTRY_VERIFY(!probes.busy());
        QCOMPARE(loads.size(), 4);
        busy = false;
        stopAfterLoad = true;
        current.clear();
        probes.run(base);
        QTRY_VERIFY(!probes.busy());
        QCOMPARE(decoded.size(), 6);
        QVERIFY(current.isEmpty());
        QCOMPARE(loads.size(), 6);
    }

    void selfIeHoverResolvesWithoutBlinking() {
        QTcpServer srv;
        QVERIFY(srv.listen(QHostAddress::LocalHost, 0));
        const quint16 port = srv.serverPort();

        int requestCount = 0;
        QString lastModel;
        int lastResidualFloats = 0;
        bool respondBusy = false;

        QObject::connect(&srv, &QTcpServer::newConnection, &srv, [&]() {
            while (QTcpSocket *sock = srv.nextPendingConnection()) {
                auto buf = std::make_shared<QByteArray>();
                QObject::connect(sock, &QTcpSocket::readyRead, sock, [&, sock, buf]() {
                    buf->append(sock->readAll());
                    const int hdrEnd = buf->indexOf("\r\n\r\n");
                    if (hdrEnd < 0) return;
                    const QByteArray hdrs = buf->left(hdrEnd);
                    int contentLen = 0;
                    for (const QByteArray &line : hdrs.split('\n')) {
                        if (line.toLower().startsWith("content-length:")) {
                            contentLen = line.mid(15).trimmed().toInt();
                        }
                    }
                    if (buf->size() < hdrEnd + 4 + contentLen) return;
                    const QByteArray body = buf->mid(hdrEnd + 4, contentLen);
                    const QJsonObject obj = QJsonDocument::fromJson(body).object();
                    ++requestCount;
                    lastModel = obj.value(QStringLiteral("model")).toString();
                    const QByteArray raw = QByteArray::fromBase64(
                        obj.value(QStringLiteral("residual_b64")).toString().toLatin1());
                    lastResidualFloats = raw.size() / int(sizeof(float));

                    QByteArray jsonOut;
                    if (respondBusy) {
                        jsonOut = QByteArrayLiteral("{\"ok\":false,\"busy\":true,\"error\":\"GPU busy\"}");
                    } else {
                        jsonOut = QByteArrayLiteral(
                            "{\"ok\":true,\"text\":\"Noble gases\",\"latency_ms\":42.5}");
                    }
                    const QByteArray resp =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                        QByteArray::number(jsonOut.size()) + "\r\nConnection: close\r\n\r\n" + jsonOut;
                    sock->write(resp);
                    sock->flush();
                    sock->disconnectFromHost();
                    sock->deleteLater();
                });
            }
        });

        AutobraneFlightItem flight;
        flight.setSize(QSizeF(800, 520));
        flight.setModelKey(QStringLiteral("cascade"));
        flight.setDecodeEndpoint(QStringLiteral("http://127.0.0.1:%1/v1/autobrane/decode_peak").arg(port));
        flight.setSelfIeEnabled(true);
        flight.setModelLoaded(true);

        // Paint once to initialize pick buffer & surface coordinates
        auto renderOnce = [&]() {
            QImage img(800, 520, QImage::Format_ARGB32_Premultiplied);
            QPainter p(&img);
            flight.paint(&p);
        };
        renderOnce();

        // 1. On preview steps, hovering must NEVER fire HTTP SelfIE requests (no blinking!)
        QHoverEvent hv1(QEvent::HoverMove, QPointF(400, 260), QPointF(400, 260), QPointF(400, 260));
        QCoreApplication::sendEvent(&flight, &hv1);
        QTest::qWait(220);
        QCOMPARE(requestCount, 0);

        // 2. Feed real live Cascade tap (8 taps x 2688 hidden_dim) -> clears preview steps
        std::vector<float> taps(8 * 2688, 0.0f);
        for (int i = 0; i < int(taps.size()); ++i) {
            taps[std::size_t(i)] = std::cos(float(i + 1) * 0.017f);
        }
        flight.ingestLiveTap(taps, 8, 2688, 42, QStringLiteral("helium"), 10, false, false);
        renderOnce();

        // Find a surface pixel whose hover triggers a hot peak (>= 35% spike)
        QPointF hotPt(-1, -1);
        for (int y = 120; y < 440 && hotPt.x() < 0; y += 16) {
            for (int x = 140; x < 660 && hotPt.x() < 0; x += 16) {
                flight.setModelLoaded(false);
                QHoverEvent probe(QEvent::HoverMove, QPointF(x, y), QPointF(x, y), QPointF(x, y));
                QCoreApplication::sendEvent(&flight, &probe);
                if (flight.hoverText().contains(QStringLiteral("spike "))) {
                    const int idx = flight.hoverText().indexOf(QStringLiteral("spike "));
                    const int pct = flight.hoverText().mid(idx + 6).section(QLatin1Char('%'), 0, 0).toInt();
                    if (pct >= 35) {
                        hotPt = QPointF(x, y);
                    }
                }
            }
        }
        QVERIFY2(hotPt.x() >= 0, "Expected at least one hot spike >= 35% on live rendered brane");
        // Verify unloaded model made ZERO HTTP requests!
        QTest::qWait(220);
        QCOMPARE(requestCount, 0);

        // 3. Mark model loaded -> hover hot peak -> resolves cleanly to "SelfIE: Noble gases ..."!
        flight.setModelLoaded(true);
        QHoverEvent hvHot(QEvent::HoverMove, hotPt, hotPt, hotPt);
        QCoreApplication::sendEvent(&flight, &hvHot);
        QTRY_COMPARE_WITH_TIMEOUT(requestCount, 1, 2000);
        QCOMPARE(lastModel, QStringLiteral("cascade"));
        QCOMPARE(lastResidualFloats, 2688);
        QTRY_VERIFY_WITH_TIMEOUT(flight.hoverText().startsWith(QStringLiteral("SelfIE: Noble gases")), 2000);

        // 4. Subsequent 1px hover jitter must hit cache and NOT re-fire HTTP requests!
        QHoverEvent hvJit(QEvent::HoverMove, hotPt + QPointF(1, 0), hotPt, hotPt);
        QCoreApplication::sendEvent(&flight, &hvJit);
        QTest::qWait(220);
        QCOMPARE(requestCount, 1);
    }

    void offscreenQmlLoadsZeroWarningsAndGrabsScreenshots() {
        QQuickStyle::setStyle(QStringLiteral("Material"));

        qmlRegisterType<TapScopeItem>("Autobrane", 1, 0, "TapScopeItem");
        qmlRegisterType<AutobraneFlightItem>("Autobrane", 1, 0, "AutobraneFlightItem");
        qmlRegisterType<SpaceViewerItem>("Autobrane", 1, 0, "SpaceViewerItem");
        qmlRegisterType<LensWidgetItem>("Autobrane", 1, 0, "LensWidgetItem");
        qmlRegisterType<LogitLensCanvas>("Autobrane", 1, 0, "LogitLensCanvas");
        qmlRegisterType<JacobianLensCanvas>("Autobrane", 1, 0, "JacobianLensCanvas");
        qmlRegisterType<PerplexityHistogramItem>("Autobrane", 1, 0, "PerplexityHistogramItem");
        qmlRegisterType<LinkMassCanvas>("Autobrane", 1, 0, "LinkMassCanvas");
        qmlRegisterType<XenobraneStudioItem>("Autobrane", 1, 0, "XenobraneStudioItem");
        qmlRegisterType<AutobraneTileItem>("Autobrane", 1, 0, "AutobraneTile");

        g_qmlWarnings.clear();
        g_prevHandler = qInstallMessageHandler(captureQmlMessages);
        const auto restoreHandler = qScopeGuard([] { qInstallMessageHandler(g_prevHandler); });

        QTemporaryDir tempDir;
        Translator translator(tempDir.path() + QStringLiteral("/language"));
        Theme theme(tempDir.path());
        EngineClient engineClient;
        // Isolate UI fixtures from any local inference server and live desktop tap collector.
        engineClient.setTapSocketPath(tempDir.filePath(QStringLiteral("studio-test.sock")));
        engineClient.setApiBaseUrl(QStringLiteral("http://127.0.0.1:1"));
        PortalFilePicker filePicker;

        // Seed realistic hardware-agnostic telemetry & armed pins for visual verification
        engineClient.ingestStatusJson(QJsonObject{
            {QStringLiteral("active_model"), QStringLiteral("qwen4")},
            {QStringLiteral("swapping"), false},
            {QStringLiteral("hardware"),
             QJsonObject{
                 {QStringLiteral("has_sidecar_gpu"), true},
                 {QStringLiteral("host_ram_total_mb"), 65536},
                 {QStringLiteral("host_ram_avail_mb"), 44032},
                 {QStringLiteral("cpu_threads"), 16},
                 {QStringLiteral("gpus"),
                  QJsonArray{
                      QJsonObject{{QStringLiteral("device_id"), 0},
                                  {QStringLiteral("name"), QStringLiteral("Primary Compute GPU")},
                                  {QStringLiteral("total_vram_mb"), 24576},
                                  {QStringLiteral("free_vram_mb"), 8192},
                                  {QStringLiteral("is_primary"), true},
                                  {QStringLiteral("is_sidecar"), false}},
                      QJsonObject{{QStringLiteral("device_id"), 1},
                                  {QStringLiteral("name"), QStringLiteral("Sidecar Compute GPU")},
                                  {QStringLiteral("total_vram_mb"), 8192},
                                  {QStringLiteral("free_vram_mb"), 6144},
                                  {QStringLiteral("is_primary"), false},
                                  {QStringLiteral("is_sidecar"), true}},
                  }},
             }},
            {QStringLiteral("backends"),
             QJsonObject{
                 {QStringLiteral("qwen4"),
                  QJsonObject{{QStringLiteral("id"), QStringLiteral("qwen4")},
                              {QStringLiteral("display_name"), QStringLiteral("Qwen 4")},
                              {QStringLiteral("model_id"), QStringLiteral("Qwen4-35B-A3B-NVFP4")},
                              {QStringLiteral("files_present"), true},
                              {QStringLiteral("legacy_port"), 8014},
                              {QStringLiteral("num_layers"), 40},
                              {QStringLiteral("hidden_dim"), 2048},
                              {QStringLiteral("max_ctx"), 65536},
                              {QStringLiteral("kv_format"), QStringLiteral("bf16")},
                              {QStringLiteral("enable_spec"), true},
                              {QStringLiteral("enable_vision"), true},
                              {QStringLiteral("armed_sculpt_locks"), 2},
                              {QStringLiteral("telemetry"),
                               QJsonObject{{QStringLiteral("loaded"), true},
                                           {QStringLiteral("last_prefill_tps"), 412.5},
                                           {QStringLiteral("last_decode_tps"), 86.4},
                                           {QStringLiteral("l1_hit_rate"), 0.94},
                                           {QStringLiteral("l1_plus_l2_hit_rate"), 0.99},
                                           {QStringLiteral("kv_used_tokens"), 2048},
                                           {QStringLiteral("kv_max_tokens"), 65536}}}}},
                 {QStringLiteral("nemochonk"),
                  QJsonObject{{QStringLiteral("id"), QStringLiteral("nemochonk")},
                              {QStringLiteral("display_name"), QStringLiteral("Mistral NemoChonk")},
                              {QStringLiteral("model_id"), QStringLiteral("mistralai/NemoChonk-Nano-95B-A7B-Preview")},
                              {QStringLiteral("files_present"), true},
                              {QStringLiteral("space_pack_present"), QFileInfo::exists(QDir::homePath() + QStringLiteral("/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin"))},
                              {QStringLiteral("space_pack_path"), QDir::homePath() + QStringLiteral("/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin")},
                              {QStringLiteral("legacy_port"), 8017},
                              {QStringLiteral("num_layers"), 40},
                              {QStringLiteral("hidden_dim"), 3072},
                              {QStringLiteral("model_streams"), 3},
                              {QStringLiteral("max_ctx"), 65536},
                              {QStringLiteral("l2_ram_gb"), 28.0},
                              {QStringLiteral("kv_format"), QStringLiteral("fp8")},
                              {QStringLiteral("spine_fp8"), true},
                              {QStringLiteral("embed_cpu"), true},
                              {QStringLiteral("enable_sidecar_kv"), true},
                              {QStringLiteral("steering_count"), 11},
                              {QStringLiteral("telemetry"),
                               QJsonObject{{QStringLiteral("loaded"), false},
                                           {QStringLiteral("state"), QStringLiteral("standby")}}}}},
                 {QStringLiteral("cascade"),
                  QJsonObject{{QStringLiteral("id"), QStringLiteral("cascade")},
                              {QStringLiteral("display_name"), QStringLiteral("NVIDIA Nemotron Cascade 3")},
                              {QStringLiteral("model_id"), QStringLiteral("nvidia/Nemotron-Labs-Cascade-3-30B-A3B")},
                              {QStringLiteral("files_present"), true},
                              {QStringLiteral("space_pack_present"), QFileInfo::exists(QDir::homePath() + QStringLiteral("/.local/share/autobrane/space/cascade-3-30b-space.bin"))},
                              {QStringLiteral("space_pack_path"), QDir::homePath() + QStringLiteral("/.local/share/autobrane/space/cascade-3-30b-space.bin")},
                              {QStringLiteral("legacy_port"), 8019},
                              {QStringLiteral("num_layers"), 52},
                              {QStringLiteral("hidden_dim"), 2688},
                              {QStringLiteral("max_ctx"), 65536},
                              {QStringLiteral("l2_ram_gb"), 32.0},
                              {QStringLiteral("kv_format"), QStringLiteral("bf16")},
                              {QStringLiteral("telemetry"),
                               QJsonObject{{QStringLiteral("loaded"), false},
                                           {QStringLiteral("state"), QStringLiteral("standby")}}}}},
             }},
        });

        QQmlApplicationEngine engine;
        engine.addImageProvider(QStringLiteral("mono"), new SvgIconProvider());
        engine.rootContext()->setContextProperty(QStringLiteral("translator"), &translator);
        engine.rootContext()->setContextProperty(QStringLiteral("theme"), &theme);
        engine.rootContext()->setContextProperty(QStringLiteral("engine"), &engineClient);
        engine.rootContext()->setContextProperty(QStringLiteral("filePicker"), &filePicker);
        engine.load(QUrl(QStringLiteral("qrc:/Main.qml")));

        QVERIFY2(!engine.rootObjects().isEmpty(), "Failed to load qrc:/Main.qml");
        auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first());
        QVERIFY(win != nullptr);
        win->resize(1440, 920);
        win->show();
        QVERIFY(QTest::qWaitForWindowExposed(win, 3000));

        const QString outDir = qEnvironmentVariable("AUTOBRANE_SCREENSHOT_DIR",
                                                     QStringLiteral("/tmp/autobrane_studio_verify"));
        QDir().mkpath(outDir);

        auto grab = [&](const QString &name) {
            QTest::qWait(180);
            const QImage img = win->grabWindow();
            QVERIFY2(!img.isNull(), qPrintable("Null grab for " + name));
            QVERIFY(img.save(outDir + QStringLiteral("/") + name));
        };

        auto find = [win](const QString &name) { return visibleItem(win->contentItem(), name); };
        auto click = [&](const QString &name) {
            auto *button = find(name);
            QVERIFY2(button && button->isEnabled(), qPrintable("Missing or disabled: " + name));
            const auto pos = button->mapToScene(button->boundingRect().center()).toPoint();
            QVERIFY2(QRect(QPoint(), win->size()).contains(pos), qPrintable("Offscreen: " + name));
            QTest::mouseClick(win, Qt::LeftButton, Qt::NoModifier, pos);
            QCoreApplication::processEvents();
        };

        // 1. Xenobrane Tab — Build & Atlas (Grand Matrix)
        theme.setActiveTab(0);
        grab(QStringLiteral("01_xenobrane_build_atlas.png"));
        auto *atlas = find(QStringLiteral("atlasBuilder"));
        auto *build = find(QStringLiteral("buildAtlas"));
        QVERIFY(atlas && build && build->isEnabled());
        const QString detail = QStringLiteral("Missing probe cache for <test> in the selected bundle.");
        engineClient.ingestBuildJobsJson({{"jobs", QJsonArray{QJsonObject{
            {"bundle_id", "sample"}, {"stage", "encode"}, {"state", "error"}, {"error", detail},
            {"progress", .4}}}}});
        QTRY_VERIFY(find(QStringLiteral("atlasJob_sample")));
        auto *job = find(QStringLiteral("atlasJob_sample"));
        QVERIFY(job->property("text").toString().contains(detail));
        QVERIFY(!job->property("text").toString().contains("encode"));
        grab(QStringLiteral("31_atlas_build_error.png"));
        engineClient.ingestBuildJobsJson(QJsonObject{});
        QTRY_VERIFY(!find(QStringLiteral("atlasJob_sample")));
        click(QStringLiteral("metric_1"));
        QVERIFY(atlas->property("useCka").toBool());
        click(QStringLiteral("metric_0"));
        QVERIFY(!atlas->property("useCka").toBool());
        for (const auto &id : {"muse", "deepseek", "nemochonk"})
            click(QStringLiteral("buildModel_") + id);
        QCOMPARE(atlas->property("picked").toInt(), 1);
        QVERIFY(!build->isEnabled());
        for (const auto &id : {"nemochonk", "deepseek", "muse"})
            click(QStringLiteral("buildModel_") + id);
        QVERIFY(build->isEnabled());
        win->resize(win->minimumSize());
        grab(QStringLiteral("15_compact_atlas.png"));
        auto *cell = find(QStringLiteral("alignmentCell_2"));
        QVERIFY(cell && cell->width() >= 50 && cell->height() >= 28);
        QVERIFY(build->mapToScene(build->boundingRect().bottomRight()).y() < win->height() - 36);
        QJsonArray names, matrix;
        for (int i = 1; i < 8; ++i)
            names.append(theme.tabs().at(i).toMap().value("displayName").toString());
        for (int i = 0; i < 49; ++i)
            matrix.append(i % 8 == 0 ? 1.0 : .5);
        engineClient.ingestBundlesJson(QJsonObject{{"bundles", QJsonArray{QJsonObject{
            {"name", "Test bundle"}, {"bundle_id", "test"}, {"member_names", names},
            {"mnn25_matrix", matrix}, {"cka_matrix", matrix}, {"concept_count", 1000}
        }}}});
        grab(QStringLiteral("22_seven_model_matrix.png"));
        QCOMPARE(atlas->property("count").toInt(), 7);
        QVERIFY(atlas->property("ready").toBool());
        cell = find(QStringLiteral("alignmentCell_55"));
        QVERIFY(cell && cell->width() >= 38 && cell->height() >= 20);
        engineClient.ingestBundlesJson(QJsonObject{});
        win->resize(1440, 920);

        // 2. Xenobrane Tab — Multi-Model Flight (Flat Cortical Stack default) & Sculpt + Port Pins
        QMetaObject::invokeMethod(win, "setXenobraneSubView", Q_ARG(QVariant, 1));
        grab(QStringLiteral("02_xenobrane_multimodel_flight.png"));
        // Regression guard: ReadoutPointer must stay hidden in 3D stack mode so XenobraneStudioItem receives mouse orbit/hover/pin events
        auto *xenoPtrObj = win->findChild<QQuickItem *>(QStringLiteral("xenoReadoutPointer"));
        QVERIFY(xenoPtrObj != nullptr);
        QVERIFY2(!xenoPtrObj->isVisible(), "xenoReadoutPointer must not swallow mouse events in 3D stack mode");
        click(QStringLiteral("view_map"));
        grab(QStringLiteral("23_xeno_map.png"));
        QVERIFY2(xenoPtrObj->isVisible(), "xenoReadoutPointer should activate in 2D map mode");
        auto *canvas = win->findChild<XenobraneStudioItem *>();
        QVERIFY(canvas);
        QCOMPARE(canvas->displayMode(), "map");
        const int peakId = canvas->topConcepts().first().toMap()["id"].toInt();
        auto point = readoutPoint(*canvas, peakId);
        QVERIFY(!point.isNull());
        auto clickPoint = [&](QPoint pt, Qt::KeyboardModifiers mods = Qt::NoModifier) {
            QTest::mouseClick(win, Qt::LeftButton, mods, canvas->mapToScene(pt).toPoint());
            QCoreApplication::processEvents();
        };
        click(QStringLiteral("toggleProbes"));
        QTest::qWait(100);
        QVERIFY(canvas->probing());
        clickPoint(readoutPoint(*canvas, peakId));
        QCOMPARE(canvas->probes()->points().size(), 1);
        QVERIFY(!canvas->probes()->ready()); // Synthetic preview must never go to the model.
        QVERIFY(canvas->pins().isEmpty());
        clickPoint(canvas->boundingRect().center().toPoint());
        QCOMPARE(canvas->probes()->points().size(), 2);
        auto marked = canvas->probes()->markers();
        canvas->probes()->clear();
        // Illustrate agreement and dissent in the real inspector using explicit test data.
        for (int n = 0; n < int(marked.size()); ++n) {
            auto &p = marked[n];
            p.context = QStringLiteral("Test data  ·  ") + p.context;
            int j = 0;
            for (auto &r : p.readings) {
                r.error.clear();
                r.answer = n ? QStringList{"Speech rhythm", "speech rhythm.", "Cadence", "Speech rhythm"}.at(j)
                             : QStringList{"Meaning in context", "Meaning in context.", "Conversational intent",
                                           "meaning in context"}.at(j);
                r.cosine = .61 - .042 * j++;
            }
            canvas->probes()->add(p);
        }
        grab(QStringLiteral("32_selfie_probes.png"));
        click(QStringLiteral("probeGroup_0_0"));
        grab(QStringLiteral("33_selfie_expanded.png"));
        click(QStringLiteral("removeProbe_0"));
        QCOMPARE(canvas->probes()->points().size(), 1);
        win->resize(win->minimumSize());
        grab(QStringLiteral("34_selfie_compact.png"));
        win->resize(1440, 920);
        canvas->probes()->clear();
        click(QStringLiteral("toggleProbes"));
        QTest::qWait(100);
        clickPoint(point);
        QCOMPARE(canvas->pinnedConceptId(), peakId);
        QVERIFY(canvas->pins().isEmpty());
        clickPoint(point, Qt::ShiftModifier);
        QCOMPARE(canvas->pins().size(), 1);
        canvas->clearPins();
        canvas->setPinnedConceptId(-1);
        canvas->setCompareMode("diff");
        grab(QStringLiteral("28_xeno_difference.png"));
        canvas->setCompareMode("overlay");
        win->resize(win->minimumSize());
        grab(QStringLiteral("29_compact_map.png"));
        win->resize(1440, 920);
        click(QStringLiteral("view_layers"));
        grab(QStringLiteral("24_xeno_layers.png"));
        QCOMPARE(canvas->displayMode(), "layers");
        const double savedDepth = canvas->depthT();
        point = readoutPoint(*canvas, peakId, 0);
        QVERIFY(!point.isNull());
        clickPoint(point);
        QCOMPARE(canvas->depthT(), 0.);
        QCOMPARE(canvas->pinnedConceptId(), peakId);
        canvas->setDepthT(savedDepth);
        canvas->setPinnedConceptId(-1);
        click(QStringLiteral("view_models"));
        grab(QStringLiteral("25_xeno_models.png"));
        QCOMPARE(canvas->displayMode(), "models");
        const auto firstModel = canvas->visibleModels().first();
        point = readoutPoint(*canvas, peakId, -1, firstModel);
        QVERIFY(!point.isNull());
        clickPoint(point);
        QCOMPARE(canvas->focusModel(), firstModel);
        canvas->setFocusModel({});
        canvas->setPinnedConceptId(-1);
        win->resize(win->minimumSize());
        grab(QStringLiteral("30_compact_models.png"));
        win->resize(1440, 920);
        QTest::qWait(80);
        click(QStringLiteral("view_stack"));
        QTest::qWait(80); // Allow the 3D camera controls to reflow.
        auto *tools = find(QStringLiteral("flightTools"));
        QVERIFY(tools && tools->property("showInspector").toBool());
        click(QStringLiteral("toggleLegend"));
        QVERIFY(tools->property("showLegend").toBool());
        click(QStringLiteral("toggleLegend"));
        click(QStringLiteral("toggleInspector"));
        QVERIFY(!tools->property("showInspector").toBool());
        QVERIFY(!find(QStringLiteral("adjustOptics")));
        QTest::keyClick(win, Qt::Key_I, Qt::ControlModifier);
        QTRY_VERIFY(tools->property("showInspector").toBool());
        click(QStringLiteral("adjustOptics"));
        win->resize(win->minimumSize());
        grab(QStringLiteral("16_compact_flight.png"));
        click(QStringLiteral("adjustOptics"));
        win->resize(1440, 920);
        if (auto *xenoItem = win->findChild<XenobraneStudioItem *>()) {
            QCOMPARE(xenoItem->wrapGlobe(), false);
            QCOMPARE(xenoItem->autoSpin(), false);
            click(QStringLiteral("toggleStack"));
            QVERIFY(!xenoItem->fullStack());
            click(QStringLiteral("toggleStack"));
            QVERIFY(xenoItem->fullStack());
            click(QStringLiteral("pinConcept_1"));
            QCOMPARE(xenoItem->pins().size(), 1);
            xenoItem->clearPins();
            xenoItem->addPinForConcept(12, 1.2);
            xenoItem->addPinForConcept(24, -0.9);
        }

        // Verify Multi-Model Relative Outputs deck + All-Autobranes Grid + Single Distinct Autobrane
        click(QStringLiteral("outputsToggleBtn"));
        QTRY_VERIFY(find(QStringLiteral("outputsLayoutSide")));
        click(QStringLiteral("space_autobranes"));
        QTRY_VERIFY(find(QStringLiteral("autobraneGridView")));
        grab(QStringLiteral("35_multimodel_autobranes_grid.png"));
        click(QStringLiteral("openAutobrane_qwen4"));
        QTest::qWait(120);
        QVERIFY(canvas && canvas->braneSpace() == QStringLiteral("autobrane"));
        grab(QStringLiteral("36_multimodel_distinct_autobrane.png"));
        click(QStringLiteral("outputsLayoutFocus"));
        QTest::qWait(80);
        click(QStringLiteral("outputsLayoutSide"));
        click(QStringLiteral("space_xenobrane"));
        click(QStringLiteral("outputsToggleBtn"));
        QTest::qWait(80);

        QMetaObject::invokeMethod(win, "setXenobraneSubView", Q_ARG(QVariant, 2));
        grab(QStringLiteral("03_xenobrane_sculpt_port.png"));

        // 3. Qwen 4 (Amethyst theme) — Telemetry & Loader (Per-Token Perplexity Histogram + Compact Test-Inference + Live Readout)
        QJsonArray livePpls;
        static constexpr double kSamplePpl[] = {
            1.18, 1.42, 2.85, 1.31, 1.09, 4.90, 1.62, 1.24, 1.15, 2.10,
            1.35, 3.40, 1.22, 1.08, 1.95, 7.80, 2.40, 1.50, 1.19, 1.12,
            1.65, 2.95, 1.38, 1.21, 5.40, 1.80, 1.29, 1.14, 1.07, 1.45,
            2.20, 11.4, 3.10, 1.72, 1.33, 1.18, 1.09, 1.55, 2.65, 1.41,
            1.16, 1.08, 3.85, 1.92, 1.34, 1.12, 1.05, 1.28, 1.74, 1.22,
            1.10, 2.45, 6.20, 1.88, 1.30, 1.15, 1.08, 1.21, 1.60, 1.19,
            1.09, 1.38, 2.05, 1.27, 1.11, 1.06, 1.44, 1.82, 1.23, 1.12,
            1.07, 1.19
        };
        for (int i = 0; i < 72; ++i) {
            const double p = kSamplePpl[i];
            livePpls.append(QJsonObject{
                {QStringLiteral("id"), 1000 + i},
                {QStringLiteral("text"), QStringLiteral(" tok%1").arg(i)},
                {QStringLiteral("logprob"), -std::log(p)},
                {QStringLiteral("ppl"), p},
                {QStringLiteral("is_thinking"), i < 24},
            });
        }
        engineClient.ingestLiveSnapshotJson(QJsonObject{
            {QStringLiteral("run_id"), 14},
            {QStringLiteral("version"), 99},
            {QStringLiteral("endpoint"), QStringLiteral("/v1/chat/completions")},
            {QStringLiteral("model_key"), QStringLiteral("qwen4")},
            {QStringLiteral("model_id"), QStringLiteral("Qwen4-35B-A3B-NVFP4")},
            {QStringLiteral("prompt_preview"), QStringLiteral("Briefly explain how orthogonal Procrustes aligns concept manifolds across models.")},
            {QStringLiteral("reasoning"), QStringLiteral("Consider two centered concept matrices A and B in shared K-space. We seek an orthogonal matrix R minimizing ||A R - B||_F via SVD of A^T B.")},
            {QStringLiteral("content"), QStringLiteral("Orthogonal Procrustes aligns two models' concept manifolds by solving min_R ||A R - B||_F subject to R^T R = I. Computing the thin SVD U Σ V^T = A^T B yields the exact optimal isometry R = U V^T, preserving angles and distances across architectures.")},
            {QStringLiteral("generated_tokens"), 72},
            {QStringLiteral("decode_tps"), 86.4},
            {QStringLiteral("finished"), false},
            {QStringLiteral("mean_ppl"), 1.64},
            {QStringLiteral("max_ppl"), 11.4},
            {QStringLiteral("last_ppl"), 1.19},
            {QStringLiteral("token_ppls"), livePpls},
        });
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("04_qwen4_telemetry.png"));
        auto *box = find(QStringLiteral("liveReasoningBox_qwen4"));
        auto *reasoning = find(QStringLiteral("liveReasoning_qwen4"));
        auto *answer = find(QStringLiteral("liveAnswer_qwen4"));
        QVERIFY(box && reasoning && answer);
        QVERIFY(reasoning->mapToItem(box, QPointF(0, reasoning->height())).y() <= box->height());
        QVERIFY(answer->mapToItem(box, QPointF()).y() >= box->height());
        click(QStringLiteral("toggleSettings_qwen4"));
        click(QStringLiteral("toggleSetup_qwen4"));
        grab(QStringLiteral("17_model_settings.png"));
        QVERIFY(find(QStringLiteral("toggleSettings_qwen4"))->property("active").toBool());
        QVERIFY(find(QStringLiteral("toggleSetup_qwen4"))->property("active").toBool());
        click(QStringLiteral("toggleSetup_qwen4"));
        click(QStringLiteral("toggleSettings_qwen4"));

        // Navigate directly to LENS LAB (index 3) via Main.qml's jumpToModelSubPage
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 3));
        QVariantMap logitSample;
        logitSample.insert(QStringLiteral("layers"), QVariantList{0, 6, 12, 18, 24, 30, 36, 39});
        logitSample.insert(QStringLiteral("layer_labels"), QVariantList{"L0", "L6", "L12", "L18", "L24", "L30", "L36", "L39"});
        logitSample.insert(QStringLiteral("prompt_tokens"), QVariantList{"The", "capital", "of", "France", "is"});
        logitSample.insert(QStringLiteral("elapsed_ms"), 18.4);
        QVariantList lCells;
        const QStringList lToks = {" the", " a", " city", " Lyon", " Paris", " Paris", " Paris", " Paris"};
        const QList<int> lLayers = {0, 6, 12, 18, 24, 30, 36, 39};
        for (int li = 0; li < lLayers.size(); ++li) {
            for (int pi = 0; pi < 5; ++pi) {
                const double p = std::min(0.98, 0.08 + 0.11 * li + (pi == 4 ? 0.14 : 0.0));
                QVariantMap c;
                c.insert(QStringLiteral("layer"), lLayers[li]);
                c.insert(QStringLiteral("pos"), pi);
                c.insert(QStringLiteral("entropy"), std::max(0.15, 5.4 - li * 0.62));
                c.insert(QStringLiteral("kl_to_final"), std::max(0.0, (7 - li) * 0.68));
                c.insert(QStringLiteral("top_k"),
                         QVariantList{
                             QVariantMap{{QStringLiteral("id"), 100 + li}, {QStringLiteral("text"), lToks[li]}, {QStringLiteral("prob"), p}, {QStringLiteral("logit"), 14.2}},
                             QVariantMap{{QStringLiteral("id"), 200 + li}, {QStringLiteral("text"), QStringLiteral(" Lyon")}, {QStringLiteral("prob"), (1.0 - p) * 0.45}, {QStringLiteral("logit"), 9.1}},
                             QVariantMap{{QStringLiteral("id"), 300 + li}, {QStringLiteral("text"), QStringLiteral(" Europe")}, {QStringLiteral("prob"), (1.0 - p) * 0.25}, {QStringLiteral("logit"), 7.6}},
                         });
                lCells.append(c);
            }
        }
        logitSample.insert(QStringLiteral("cells"), lCells);
        emit engineClient.logitLensReady(QStringLiteral("qwen4"), logitSample);
        grab(QStringLiteral("05_qwen4_logit_lens.png"));

        // Switch Qwen 4's Lens Lab to Jacobian Lens & emit sample GPU JVP spectrum payload
        QMetaObject::invokeMethod(win, "setModelLensTab",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 1));
        QVariantMap jacSample;
        jacSample.insert(QStringLiteral("src_layer"), 4);
        jacSample.insert(QStringLiteral("dst_layer"), 36);
        jacSample.insert(QStringLiteral("rank_me"), 5.84);
        jacSample.insert(QStringLiteral("frobenius_est"), 3.92);
        jacSample.insert(QStringLiteral("max_contraction"), 1.62);
        jacSample.insert(QStringLiteral("elapsed_ms"), 42.1);
        jacSample.insert(QStringLiteral("modes"),
                         QVariantList{
                             QVariantMap{{QStringLiteral("index"), 0}, {QStringLiteral("sigma"), 1.62}, {QStringLiteral("lyapunov"), 0.015},
                                         {QStringLiteral("input_vocab"), QVariantList{QVariantMap{{QStringLiteral("text"), QStringLiteral("bridge")}}, QVariantMap{{QStringLiteral("text"), QStringLiteral("steel")}}}},
                                         {QStringLiteral("output_vocab"), QVariantList{QVariantMap{{QStringLiteral("text"), QStringLiteral("collapsed")}}, QVariantMap{{QStringLiteral("text"), QStringLiteral("structural")}}}}},
                             QVariantMap{{QStringLiteral("index"), 1}, {QStringLiteral("sigma"), 1.24}, {QStringLiteral("lyapunov"), 0.007}},
                             QVariantMap{{QStringLiteral("index"), 2}, {QStringLiteral("sigma"), 0.96}, {QStringLiteral("lyapunov"), -0.001}},
                             QVariantMap{{QStringLiteral("index"), 3}, {QStringLiteral("sigma"), 0.81}, {QStringLiteral("lyapunov"), -0.007}},
                             QVariantMap{{QStringLiteral("index"), 4}, {QStringLiteral("sigma"), 0.65}, {QStringLiteral("lyapunov"), -0.013}},
                             QVariantMap{{QStringLiteral("index"), 5}, {QStringLiteral("sigma"), 0.51}, {QStringLiteral("lyapunov"), -0.021}},
                         });
        emit engineClient.jacobianLensReady(QStringLiteral("qwen4"), jacSample);
        grab(QStringLiteral("06_qwen4_jacobian_lens.png"));

        // Qwen 4 Autobrane sub-page showing ported pins from Xenobrane tab (origin: xenobrane:frontier_v1)
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 1));
        emit engineClient.sculptLocksReady(
            QStringLiteral("qwen4"),
            QVariantList{
                QVariantMap{{QStringLiteral("id"), QStringLiteral("xp_1")},
                            {QStringLiteral("label"), QStringLiteral("Topology")},
                            {QStringLiteral("strength"), 1.35},
                            {QStringLiteral("directional_ablate"), false},
                            {QStringLiteral("origin"), QStringLiteral("xenobrane:frontier_v1")}},
                QVariantMap{{QStringLiteral("id"), QStringLiteral("xp_2")},
                            {QStringLiteral("label"), QStringLiteral("Boilerplate")},
                            {QStringLiteral("strength"), 0.85},
                            {QStringLiteral("directional_ablate"), true},
                            {QStringLiteral("origin"), QStringLiteral("xenobrane:frontier_v1")}},
            });
        grab(QStringLiteral("07_qwen4_autobrane_ported_pins.png"));
        auto *repBtn = find(QStringLiteral("showLibrary"));
        QVERIFY(repBtn != nullptr);
        QCOMPARE(repBtn->property("text").toString(), QStringLiteral("Atoms"));
        click(QStringLiteral("showLibrary"));
        QTest::qWait(80);
        grab(QStringLiteral("07b_qwen4_representations.png"));
        click(QStringLiteral("showInspector"));
        QTest::qWait(60);
        click(QStringLiteral("view_map"));
        grab(QStringLiteral("26_auto_map.png"));
        click(QStringLiteral("toggleProbes"));
        QTest::qWait(100);
        auto *autoMap = qobject_cast<AutobraneFlightItem *>(find("flightTools")->property("surface").value<QObject *>());
        QVERIFY(autoMap && autoMap->probing());
        QTest::mouseClick(win, Qt::LeftButton, Qt::NoModifier, autoMap->mapToScene(autoMap->boundingRect().center()).toPoint());
        QCOMPARE(autoMap->probes()->points().size(), 1);
        QVERIFY(!autoMap->probes()->ready());
        click(QStringLiteral("toggleProbes"));
        click(QStringLiteral("view_layers"));
        grab(QStringLiteral("27_auto_layers.png"));
        click(QStringLiteral("view_stack"));
        QTest::qWait(80); // Allow the 3D camera controls to reflow.
        win->resize(win->minimumSize());
        grab(QStringLiteral("18_compact_autobrane.png"));
        click(QStringLiteral("toggleInspector"));
        QVERIFY(!find(QStringLiteral("adjustOptics")));
        win->resize(1440, 920);
        grab(QStringLiteral("19_autobrane_focus.png"));
        click(QStringLiteral("toggleInspector"));

        // 4. Mistral NemoChonk (Crimson/Gold theme) + Choir Toroid (Links tab) + NVIDIA Cascade 3 (Volt Green)
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("08_mistral_crimson_gold.png"));

        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("choir")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        auto selectChoirTab = [&](const QString &name) {
            const QString tab = QStringLiteral("workspace_choir_") + name;
            click(tab);
            QTRY_VERIFY(find(tab) && find(tab)->property("selected").toBool());
        };
        selectChoirTab(QStringLiteral("links"));
        grab(QStringLiteral("09_choir_links.png"));
        selectChoirTab(QStringLiteral("selves"));
        grab(QStringLiteral("20_choir_selves.png"));
        selectChoirTab(QStringLiteral("console"));
        grab(QStringLiteral("21_console.png"));

        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("10_nvidia_cascade_volt.png"));
        for (const QString &key : {QStringLiteral("deepseek"), QStringLiteral("muse"), QStringLiteral("inkling")}) {
            QMetaObject::invokeMethod(win, "jumpToModelSubPage", Q_ARG(QVariant, key), Q_ARG(QVariant, 0));
            grab(key + QStringLiteral("_telemetry.png"));
        }

        // 5. Mistral NemoChonk Space (REAL 262K SSPC v1 pack + live token trajectory + expanded Live Output Drawer!)
        if (QFileInfo::exists(QDir::homePath() + QStringLiteral("/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin"))) {
            QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                      Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 4));
            QTest::qWait(800);
            QJsonArray nemoPpls;
            static constexpr int kDemoIds[] = {
                2450, 8192, 12041, 15200, 18940, 21005, 28114, 32100,
                38410, 44120, 49800, 54120, 61004, 67200, 74512, 82100,
                91042, 99400, 108200, 114320, 122100, 131040
            };
            for (int i = 0; i < int(std::size(kDemoIds)); ++i) {
                const double p = 1.25 + 0.25 * (i % 6);
                nemoPpls.append(QJsonObject{
                    {QStringLiteral("id"), kDemoIds[i]},
                    {QStringLiteral("text"), QString()},
                    {QStringLiteral("logprob"), -std::log(p)},
                    {QStringLiteral("ppl"), p},
                    {QStringLiteral("is_thinking"), i < 7},
                });
            }
            engineClient.ingestLiveSnapshotJson(QJsonObject{
                {QStringLiteral("run_id"), 15},
                {QStringLiteral("version"), 120},
                {QStringLiteral("endpoint"), QStringLiteral("/v1/chat/completions")},
                {QStringLiteral("model_key"), QStringLiteral("nemochonk")},
                {QStringLiteral("model_id"), QStringLiteral("mistralai/NemoChonk-Nano-95B-A7B-Preview")},
                {QStringLiteral("prompt_preview"), QStringLiteral("Briefly explain how orthogonal Procrustes aligns concept manifolds across models.")},
                {QStringLiteral("reasoning"), QStringLiteral("Procrustes finds an orthogonal matrix R minimizing ||A R - B||_F via SVD of A^T B, preserving angles and manifold geometry across models.")},
                {QStringLiteral("content"), QStringLiteral("Orthogonal Procrustes aligns two models' concept manifolds by solving min_R ||A R - B||_F subject to R^T R = I. Computing the thin SVD U Σ V^T = A^T B gives the exact global rotation/reflection R = U V^T.")},
                {QStringLiteral("generated_tokens"), int(std::size(kDemoIds))},
                {QStringLiteral("decode_tps"), 28.8},
                {QStringLiteral("finished"), true},
                {QStringLiteral("mean_ppl"), 1.62},
                {QStringLiteral("max_ppl"), 2.50},
                {QStringLiteral("last_ppl"), 1.32},
                {QStringLiteral("token_ppls"), nemoPpls},
            });
            win->setProperty("liveDrawerExpanded", true);
            QTest::qWait(420);
            grab(QStringLiteral("12_mistral_space_galaxy.png"));
            win->setProperty("liveDrawerExpanded", false);
        }

        // 6. Mistral NemoChonk Affect Lab (full redesigned bipolar sliders + 3-stream + 3-way probe)
        engineClient.ingestSteeringJson(
            QStringLiteral("nemochonk"),
            QJsonObject{
                {QStringLiteral("apply_ms"), 0.14},
                {QStringLiteral("vectors"),
                 QJsonArray{
                     QJsonObject{{QStringLiteral("slug"), QStringLiteral("anti_slop")},
                                 {QStringLiteral("label"), QStringLiteral("Anti-Slop (Concrete)")},
                                 {QStringLiteral("opposite"), QStringLiteral("Corporate AI Slop")},
                                 {QStringLiteral("description"), QStringLiteral("Stripped-down concrete human prose vs stock LLM cliché templates")},
                                 {QStringLiteral("snr"), 5.00},
                                 {QStringLiteral("strength"), 0.85},
                                 {QStringLiteral("layer_start"), 16},
                                 {QStringLiteral("layer_end"), 28},
                                 {QStringLiteral("stream_mask"), 7},
                                 {QStringLiteral("rms_distributed"), true},
                                 {QStringLiteral("hidden_dim"), 3072},
                                 {QStringLiteral("top_channels"),
                                  QJsonArray{QJsonObject{{QStringLiteral("channel"), 2095}, {QStringLiteral("value"), 3.87}},
                                             QJsonObject{{QStringLiteral("channel"), 412}, {QStringLiteral("value"), -3.14}},
                                             QJsonObject{{QStringLiteral("channel"), 1665}, {QStringLiteral("value"), 2.99}}}}},
                     QJsonObject{{QStringLiteral("slug"), QStringLiteral("warmth")},
                                 {QStringLiteral("label"), QStringLiteral("Warmth / Empathy")},
                                 {QStringLiteral("opposite"), QStringLiteral("Cold / Clinical")},
                                 {QStringLiteral("description"), QStringLiteral("Genuine human warmth, supportive care, approachable kindness")},
                                 {QStringLiteral("snr"), 4.42},
                                 {QStringLiteral("strength"), -0.45},
                                 {QStringLiteral("layer_start"), 14},
                                 {QStringLiteral("layer_end"), 26},
                                 {QStringLiteral("stream_mask"), 5},
                                 {QStringLiteral("rms_distributed"), true},
                                 {QStringLiteral("hidden_dim"), 3072}},
                     QJsonObject{{QStringLiteral("slug"), QStringLiteral("concise")},
                                 {QStringLiteral("label"), QStringLiteral("Concise / Terse")},
                                 {QStringLiteral("opposite"), QStringLiteral("Verbose / Rambling")},
                                 {QStringLiteral("description"), QStringLiteral("High-signal compact phrasing with zero filler")},
                                 {QStringLiteral("snr"), 3.91},
                                 {QStringLiteral("strength"), 0.0},
                                 {QStringLiteral("layer_start"), 16},
                                 {QStringLiteral("layer_end"), 28},
                                 {QStringLiteral("stream_mask"), 7},
                                 {QStringLiteral("rms_distributed"), true},
                                 {QStringLiteral("hidden_dim"), 3072}},
                 }},
            });
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 2));
        QTest::qWait(260);
        grab(QStringLiteral("13_mistral_affect_lab.png"));

        // 7. NVIDIA Cascade 3 Native C++/CUDA Generated Space Pack (131K tokens, Volt Green theme!)
        if (QFileInfo::exists(QDir::homePath() + QStringLiteral("/.local/share/autobrane/space/cascade-3-30b-space.bin"))) {
            QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                      Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 4));
            if (auto *sv = win->findChild<SpaceViewerItem *>(QStringLiteral("spaceViewer_cascade"))) {
                for (int w = 0; w < 35 && !sv->loaded(); ++w) QTest::qWait(100);
                QVERIFY2(sv->loaded(), "Expected native cascade-3-30b-space.bin to load");
            }
            QTest::qWait(280);
            grab(QStringLiteral("14_cascade_space_native.png"));
        }

        // 8. Qwen 4 Activation-Guided Loom + Sparse Stratified Activation Ribbon (index 6)
        QCOMPARE(engineClient.loomBusy(), false);
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 6));
        auto makeRibbonTok = [](int pos, int tokId, const QString &text, double ent, double prob,
                                double ppl, double bifScore, bool isBif,
                                const QVariantList &rivals, const QVariantList &vetoed,
                                const QVariantList &latent, double verbal, double sink,
                                double known, double unexp, double oob) {
            return QVariantMap{
                {QStringLiteral("pos"), pos},
                {QStringLiteral("token_id"), tokId},
                {QStringLiteral("token_text"), text},
                {QStringLiteral("entropy"), ent},
                {QStringLiteral("prob"), prob},
                {QStringLiteral("perplexity"), ppl},
                {QStringLiteral("bifurcation_score"), bifScore},
                {QStringLiteral("is_bifurcation"), isBif},
                {QStringLiteral("surface_rivals"), rivals},
                {QStringLiteral("vetoed_items"), vetoed},
                {QStringLiteral("latent_items"), latent},
                {QStringLiteral("verbal_share"), verbal},
                {QStringLiteral("sink_share"), sink},
                {QStringLiteral("known_atom_share"), known},
                {QStringLiteral("unexplained_share"), unexp},
                {QStringLiteral("out_of_brane_ratio"), oob},
            };
        };
        const QVariantList richRibbon{
            makeRibbonTok(0, 151644, QStringLiteral("<|im_start|>"), 0.05, 0.99, 1.01, 0.01, false, {}, {}, {}, 0.90, 0.08, 0.01, 0.01, 0.08),
            makeRibbonTok(1, 882, QStringLiteral("user"), 0.08, 0.98, 1.02, 0.01, false, {}, {}, {}, 0.88, 0.08, 0.02, 0.02, 0.10),
            makeRibbonTok(2, 791, QStringLiteral("The"), 0.42, 0.89, 1.12, 0.08, false, {}, {}, {}, 0.72, 0.14, 0.06, 0.08, 0.18),
            makeRibbonTok(3, 3224, QStringLiteral(" country"), 0.68, 0.78, 1.28, 0.14, false, {}, {}, {}, 0.66, 0.06, 0.14, 0.14, 0.24),
            makeRibbonTok(4, 11842, QStringLiteral(" shaped"), 1.12, 0.64, 1.56, 0.28, false,
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" curved")}, {QStringLiteral("token_id"), 19201}, {QStringLiteral("score"), 0.21}, {QStringLiteral("merged_variants"), QVariantList{QStringLiteral(" curved"), QStringLiteral("Curved")}}}},
                          {}, {}, 0.61, 0.05, 0.16, 0.18, 0.29),
            makeRibbonTok(5, 1093, QStringLiteral(" like"), 0.31, 0.93, 1.07, 0.06, false, {}, {}, {}, 0.76, 0.09, 0.07, 0.08, 0.16),
            makeRibbonTok(6, 264, QStringLiteral(" a"), 0.24, 0.95, 1.05, 0.05, false, {}, {}, {}, 0.79, 0.10, 0.05, 0.06, 0.14),
            makeRibbonTok(7, 4210, QStringLiteral(" boot"), 1.94, 0.42, 2.38, 0.68, true,
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" shoe")}, {QStringLiteral("token_id"), 9912}, {QStringLiteral("score"), 0.24}, {QStringLiteral("merged_variants"), QVariantList{QStringLiteral(" shoe"), QStringLiteral("Shoe")}}},
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" horn")}, {QStringLiteral("token_id"), 14320}, {QStringLiteral("score"), 0.11}},
                          },
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" Italy")}, {QStringLiteral("token_id"), 12041}, {QStringLiteral("score"), 0.48}, {QStringLiteral("detail_val"), 0.56}, {QStringLiteral("source"), QStringLiteral("r_lens_veto")}, {QStringLiteral("peak_layer"), 18}},
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" Rome")}, {QStringLiteral("token_id"), 15112}, {QStringLiteral("score"), 0.29}, {QStringLiteral("detail_val"), 0.34}, {QStringLiteral("source"), QStringLiteral("r_lens_veto")}, {QStringLiteral("peak_layer"), 20}},
                          },
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" euro")}, {QStringLiteral("token_id"), 5002}, {QStringLiteral("atom_id"), QString()}, {QStringLiteral("score"), 0.42}, {QStringLiteral("detail_val"), 0.49}, {QStringLiteral("source"), QStringLiteral("s_minus_r")}, {QStringLiteral("peak_layer"), 18}},
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" geo_bridge")}, {QStringLiteral("token_id"), -1}, {QStringLiteral("atom_id"), QStringLiteral("xi_014")}, {QStringLiteral("score"), 0.36}, {QStringLiteral("detail_val"), 0.41}, {QStringLiteral("source"), QStringLiteral("living_xeno")}, {QStringLiteral("peak_layer"), 22}},
                          },
                          0.52, 0.04, 0.18, 0.26, 0.39),
            makeRibbonTok(8, 5829, QStringLiteral(" uses"), 0.54, 0.84, 1.19, 0.11, false, {}, {}, {}, 0.69, 0.07, 0.12, 0.12, 0.22),
            makeRibbonTok(9, 8920, QStringLiteral(" currency"), 1.62, 0.51, 1.96, 0.54, true,
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" coin")}, {QStringLiteral("token_id"), 18021}, {QStringLiteral("score"), 0.19}}},
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" lira")}, {QStringLiteral("token_id"), 28411}, {QStringLiteral("score"), 0.37}, {QStringLiteral("detail_val"), 0.44}, {QStringLiteral("source"), QStringLiteral("r_lens_veto")}, {QStringLiteral("peak_layer"), 21}}},
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" monetary_unit")}, {QStringLiteral("token_id"), -1}, {QStringLiteral("atom_id"), QStringLiteral("xi_007")}, {QStringLiteral("score"), 0.44}, {QStringLiteral("detail_val"), 0.51}, {QStringLiteral("source"), QStringLiteral("living_verified")}, {QStringLiteral("peak_layer"), 19}}},
                          0.56, 0.04, 0.21, 0.19, 0.31),
            makeRibbonTok(10, 151667, QStringLiteral("<think>"), 0.06, 0.99, 1.01, 0.01, false, {}, {}, {}, 0.90, 0.06, 0.02, 0.02, 0.09),
            makeRibbonTok(11, 151668, QStringLiteral("</think>"), 0.06, 0.99, 1.01, 0.01, false, {}, {}, {}, 0.90, 0.06, 0.02, 0.02, 0.09),
            makeRibbonTok(12, 279, QStringLiteral(" the"), 0.28, 0.94, 1.06, 0.05, false, {}, {}, {}, 0.78, 0.08, 0.07, 0.07, 0.15),
            makeRibbonTok(13, 18244, QStringLiteral(" dollar"), 2.31, 0.34, 2.94, 0.79, true,
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" euro")}, {QStringLiteral("token_id"), 5002}, {QStringLiteral("score"), 0.31}},
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" lira")}, {QStringLiteral("token_id"), 28411}, {QStringLiteral("score"), 0.14}},
                          },
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" euro")}, {QStringLiteral("token_id"), 5002}, {QStringLiteral("score"), 0.54}, {QStringLiteral("detail_val"), 0.63}, {QStringLiteral("source"), QStringLiteral("r_lens_veto")}, {QStringLiteral("peak_layer"), 24}},
                          },
                          QVariantList{
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" fallback_usa")}, {QStringLiteral("token_id"), -1}, {QStringLiteral("atom_id"), QStringLiteral("xi_029")}, {QStringLiteral("score"), 0.39}, {QStringLiteral("detail_val"), 0.46}, {QStringLiteral("source"), QStringLiteral("living_xeno")}, {QStringLiteral("peak_layer"), 26}},
                              QVariantMap{{QStringLiteral("label"), QStringLiteral(" lira")}, {QStringLiteral("token_id"), 28411}, {QStringLiteral("atom_id"), QString()}, {QStringLiteral("score"), 0.33}, {QStringLiteral("detail_val"), 0.38}, {QStringLiteral("source"), QStringLiteral("s_minus_r")}, {QStringLiteral("peak_layer"), 22}},
                          },
                          0.41, 0.05, 0.16, 0.38, 0.54),
            makeRibbonTok(14, 304, QStringLiteral(" in"), 0.44, 0.87, 1.15, 0.09, false, {}, {}, {}, 0.74, 0.08, 0.09, 0.09, 0.18),
            makeRibbonTok(15, 19822, QStringLiteral(" informal"), 1.08, 0.61, 1.64, 0.25, false, {}, {}, {}, 0.62, 0.05, 0.17, 0.16, 0.28),
            makeRibbonTok(16, 21401, QStringLiteral(" geography"), 0.72, 0.79, 1.26, 0.15, false, {}, {}, {}, 0.68, 0.06, 0.14, 0.12, 0.23),
            makeRibbonTok(17, 41209, QStringLiteral(" quizzes"), 0.85, 0.74, 1.35, 0.19, false, {}, {}, {}, 0.65, 0.06, 0.15, 0.14, 0.25),
            makeRibbonTok(18, 13, QStringLiteral("."), 0.18, 0.96, 1.04, 0.03, false, {}, {}, {}, 0.84, 0.09, 0.04, 0.03, 0.12),
        };
        const QVariantMap loomSession{
            {QStringLiteral("ok"), true},
            {QStringLiteral("session_id"), QStringLiteral("loom_qwen4_boot_01")},
            {QStringLiteral("model_id"), QStringLiteral("qwen4")},
            {QStringLiteral("root_prompt"), QStringLiteral("The country shaped like a boot uses the currency called the")},
            {QStringLiteral("nodes"),
             QVariantList{
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n0")},
                     {QStringLiteral("parent_id"), QString()},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), -1},
                     {QStringLiteral("op"), QStringLiteral("root")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Unsteered root")},
                     {QStringLiteral("target_chip_label"), QString()},
                     {QStringLiteral("target_atom_id"), QString()},
                     {QStringLiteral("forced_token_id"), -1},
                     {QStringLiteral("layer_start"), 0},
                     {QStringLiteral("layer_end"), -1},
                     {QStringLiteral("strength"), 1.0},
                     {QStringLiteral("prompt_prefix"), QStringLiteral("The country shaped like a boot uses the currency called the")},
                     {QStringLiteral("text"), QStringLiteral("euro, which replaced the Italian lira in 1999 across the republic.")},
                     {QStringLiteral("user_turn"), QString()},
                     {QStringLiteral("injected_text"), QString()},
                     {QStringLiteral("reasoning"), QStringLiteral("Boot-shaped peninsula -> Italy -> Eurozone member since 1999.")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), true},
                     {QStringLiteral("mean_perplexity"), 2.84},
                     {QStringLiteral("kl_delta"), 0.0},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n1")},
                     {QStringLiteral("parent_id"), QStringLiteral("n0")},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), -1},
                     {QStringLiteral("op"), QStringLiteral("follow_up")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Follow-up turn")},
                     {QStringLiteral("user_turn"), QStringLiteral("When did the euro replace the Italian lira?")},
                     {QStringLiteral("injected_text"), QString()},
                     {QStringLiteral("reasoning"), QStringLiteral("Accounting euro launched Jan 1, 1999; physical banknotes entered Jan 1, 2002.")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), true},
                     {QStringLiteral("text"), QStringLiteral("The euro became Italy's accounting currency on January 1, 1999, with physical coins and notes replacing the lira in 2002.")},
                     {QStringLiteral("mean_perplexity"), 2.18},
                     {QStringLiteral("kl_delta"), 0.0},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n2")},
                     {QStringLiteral("parent_id"), QStringLiteral("n0")},
                     {QStringLiteral("control_sibling_id"), QStringLiteral("n3")},
                     {QStringLiteral("fork_pos"), 7},
                     {QStringLiteral("op"), QStringLiteral("knockout")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Knockout ' Italy' (1.20×)")},
                     {QStringLiteral("target_chip_label"), QStringLiteral(" Italy")},
                     {QStringLiteral("forced_token_id"), 12041},
                     {QStringLiteral("strength"), 1.20},
                     {QStringLiteral("user_turn"), QString()},
                     {QStringLiteral("injected_text"), QString()},
                     {QStringLiteral("reasoning"), QStringLiteral("Mid-layer Italy representation ablated; surface prior drifts toward default reserve currency.")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), true},
                     {QStringLiteral("text"), QStringLiteral("the dollar in informal geography quizzes.")},
                     {QStringLiteral("mean_perplexity"), 4.15},
                     {QStringLiteral("kl_delta"), 2.18},
                     {QStringLiteral("control_kl_delta"), 0.49},
                     {QStringLiteral("causal_ratio"), 4.45},
                     {QStringLiteral("causal_clears_control"), true},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n3")},
                     {QStringLiteral("parent_id"), QStringLiteral("n0")},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), 7},
                     {QStringLiteral("op"), QStringLiteral("random_control")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Matched-norm rand orth ctrl")},
                     {QStringLiteral("strength"), 1.20},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), false},
                     {QStringLiteral("text"), QStringLiteral("euro, adopted across the Italian republic after replacing the lira in 1999.")},
                     {QStringLiteral("mean_perplexity"), 2.91},
                     {QStringLiteral("kl_delta"), 0.49},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n4")},
                     {QStringLiteral("parent_id"), QStringLiteral("n2")},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), 13},
                     {QStringLiteral("op"), QStringLiteral("rollout")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Rollout #1 (T=0.9)")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), false},
                     {QStringLiteral("text"), QStringLiteral("lira historically before Italy joined the Eurozone monetary union.")},
                     {QStringLiteral("mean_perplexity"), 3.65},
                     {QStringLiteral("kl_delta"), 0.92},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n5")},
                     {QStringLiteral("parent_id"), QStringLiteral("n2")},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), 13},
                     {QStringLiteral("op"), QStringLiteral("rollout")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Rollout #2 (T=0.9)")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), false},
                     {QStringLiteral("text"), QStringLiteral("florin during Renaissance trade along the Arno river valley.")},
                     {QStringLiteral("mean_perplexity"), 4.90},
                     {QStringLiteral("kl_delta"), 1.41},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
                 QVariantMap{
                     {QStringLiteral("node_id"), QStringLiteral("n6")},
                     {QStringLiteral("parent_id"), QStringLiteral("n1")},
                     {QStringLiteral("control_sibling_id"), QString()},
                     {QStringLiteral("fork_pos"), 14},
                     {QStringLiteral("op"), QStringLiteral("inject")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Inject 'Earlier, Venetian ducats'")},
                     {QStringLiteral("injected_text"), QStringLiteral("Earlier, Venetian ducats")},
                     {QStringLiteral("generated_start_pos"), 12},
                     {QStringLiteral("bookmarked"), false},
                     {QStringLiteral("text"), QStringLiteral("Earlier, Venetian ducats served as a gold standard across Mediterranean ports for centuries.")},
                     {QStringLiteral("mean_perplexity"), 3.12},
                     {QStringLiteral("kl_delta"), 0.78},
                     {QStringLiteral("control_kl_delta"), 0.0},
                     {QStringLiteral("causal_ratio"), 0.0},
                     {QStringLiteral("causal_clears_control"), false},
                     {QStringLiteral("lane2_calibration"), QStringLiteral("r_lens_calibrated")},
                     {QStringLiteral("lane3_calibration"), QStringLiteral("s_minus_r_plus_living")},
                     {QStringLiteral("has_rs_lens"), true},
                     {QStringLiteral("brane_k_dim"), 256},
                     {QStringLiteral("ribbon"), richRibbon},
                 },
             }},
        };
        engineClient.injectLoomSessionForTest(QStringLiteral("qwen4"), loomSession);
        QTest::qWait(320);
        auto *loomTab = find(QStringLiteral("workspace_qwen4_loom"));
        QVERIFY(loomTab && loomTab->property("selected").toBool());
        QCOMPARE(loomTab->property("badge").toString(),
                 QString::number(loomSession.value("nodes").toList().size()));
        // Verify special boilerplate tokens are hidden by default & clicking an emitted word arms fork slice
        QVERIFY(!find(QStringLiteral("transcriptTok_0")));
        QVERIFY(!find(QStringLiteral("transcriptTok_10")));
        QVERIFY(find(QStringLiteral("transcriptTok_13")));
        click(QStringLiteral("transcriptTok_13"));
        QTest::qWait(120);
        QVERIFY(find(QStringLiteral("loomResetForkEnd")));
        // Exercise FULL LINEAGE & SHOW SPECIALS & CAUSAL & TELEMETRY tabs with zero warnings
        click(QStringLiteral("loomViewFullLineage"));
        QTest::qWait(80);
        click(QStringLiteral("loomToggleSpecials"));
        QTest::qWait(80);
        QVERIFY(find(QStringLiteral("transcriptTok_0")));
        click(QStringLiteral("loomToggleSpecials"));
        QTest::qWait(60);
        click(QStringLiteral("loomViewActiveNode"));
        QTest::qWait(60);
        click(QStringLiteral("loomSidebarCausalTab"));
        QTest::qWait(80);
        QVERIFY(find(QStringLiteral("loomMoveToAutobrane")));
        click(QStringLiteral("loomSidebarBranchTab"));
        QTest::qWait(120);
        grab(QStringLiteral("15_qwen4_loom.png"));

        // 8b. Move Loom single chain -> Autobrane: verify auto-switch to Autobrane & clickable lineage strip
        {
            const int nTok = 12;
            const int nTaps = 4;
            const int H = 64;
            QVariantList tIds, tTexts, inThink;
            const QStringList words = {
                "The", "country", "shaped", "like", "a", "boot",
                "uses", "dollar", "in", "informal", "geography", "quizzes"
            };
            for (int t = 0; t < nTok; ++t) {
                tIds << (100 + t);
                tTexts << words[t];
                inThink << false;
            }
            QVariantList segs = {
                QVariantMap{
                    {QStringLiteral("node_id"), QStringLiteral("n0")},
                    {QStringLiteral("op"), QStringLiteral("root")},
                    {QStringLiteral("label"), QStringLiteral("Root")},
                    {QStringLiteral("start_pos"), 0},
                    {QStringLiteral("end_pos"), 5},
                    {QStringLiteral("mean_perplexity"), 2.8},
                },
                QVariantMap{
                    {QStringLiteral("node_id"), QStringLiteral("n2")},
                    {QStringLiteral("op"), QStringLiteral("knockout")},
                    {QStringLiteral("label"), QStringLiteral("Knockout 'Italy'")},
                    {QStringLiteral("start_pos"), 6},
                    {QStringLiteral("end_pos"), 8},
                    {QStringLiteral("mean_perplexity"), 4.2},
                },
                QVariantMap{
                    {QStringLiteral("node_id"), QStringLiteral("n4")},
                    {QStringLiteral("op"), QStringLiteral("rollout")},
                    {QStringLiteral("label"), QStringLiteral("Rollout #1 (T=0.9)")},
                    {QStringLiteral("start_pos"), 9},
                    {QStringLiteral("end_pos"), 11},
                    {QStringLiteral("mean_perplexity"), 3.6},
                },
            };
            QByteArray bf16(nTok * nTaps * H * 2, '\0');
            auto *u16 = reinterpret_cast<std::uint16_t *>(bf16.data());
            for (int t = 0; t < nTok; ++t) {
                for (int d = 0; d < nTaps; ++d) {
                    for (int h = 0; h < H; ++h) {
                        const float v = std::sin(float(t + 1) * 0.37f + float(d) * 0.71f + float(h) * 0.19f);
                        std::uint32_t bits = 0;
                        std::memcpy(&bits, &v, sizeof(bits));
                        u16[(t * nTaps + d) * H + h] = static_cast<std::uint16_t>(bits >> 16);
                    }
                }
            }
            const QVariantMap abMeta{
                {QStringLiteral("ok"), true},
                {QStringLiteral("session_id"), QStringLiteral("loom_1797910001")},
                {QStringLiteral("node_id"), QStringLiteral("n4")},
                {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                {QStringLiteral("chain_summary"), QStringLiteral("n0 → n2 (knockout) → n4 (rollout)")},
                {QStringLiteral("num_tokens"), nTok},
                {QStringLiteral("num_taps"), nTaps},
                {QStringLiteral("hidden_dim"), H},
                {QStringLiteral("token_ids"), tIds},
                {QStringLiteral("token_texts"), tTexts},
                {QStringLiteral("in_thinking"), inThink},
                {QStringLiteral("segments"), segs},
            };
            engineClient.injectLoomAutobraneFlightForTest(QStringLiteral("qwen4"), abMeta, bf16);
            QTest::qWait(260);
            auto *abTab = find(QStringLiteral("workspace_qwen4_autobrane"));
            QVERIFY(abTab && abTab->property("selected").toBool());
            auto *banner = find(QStringLiteral("autobraneLoomChainBanner"));
            QVERIFY(banner && banner->property("visible").toBool());
            grab(QStringLiteral("16_qwen4_autobrane_loom_chain.png"));
        }

        // 8c. Inkling LoRA card + live scale slider + adapter browser drawer (zero warnings)
        {
            theme.selectTabById(QStringLiteral("inkling"));
            QTest::qWait(80);
            click(QStringLiteral("workspace_inkling_telemetry"));
            QTest::qWait(80);
            QJsonObject loraPayload{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model"), QStringLiteral("inkling")},
                {QStringLiteral("family"), QStringLiteral("inkling")},
                {QStringLiteral("supported"), true},
                {QStringLiteral("loaded_on_gpu"), true},
                {QStringLiteral("lora_dir"), QStringLiteral("/tmp/loras")},
                {QStringLiteral("active"),
                 QJsonObject{
                     {QStringLiteral("supported"), true},
                     {QStringLiteral("loaded"), true},
                     {QStringLiteral("active"), true},
                     {QStringLiteral("name"), QStringLiteral("inkling-2-mini-4chan-anon-graft")},
                     {QStringLiteral("path"), QStringLiteral("/tmp/loras/inkling-2-mini-4chan-anon-graft")},
                     {QStringLiteral("mode"), QStringLiteral("runtime")},
                     {QStringLiteral("dtype"), QStringLiteral("auto")},
                     {QStringLiteral("rank"), 64},
                     {QStringLiteral("alpha"), 32.0},
                     {QStringLiteral("scale"), 1.0},
                     {QStringLiteral("vram_mb"), 780},
                     {QStringLiteral("live_scale_supported"), true},
                 }},
                {QStringLiteral("available"),
                 QJsonArray{QJsonObject{
                     {QStringLiteral("id"), QStringLiteral("inkling-2-mini-4chan-anon-graft")},
                     {QStringLiteral("name"), QStringLiteral("inkling-2-mini-4chan-anon-graft")},
                     {QStringLiteral("path"), QStringLiteral("/tmp/loras/inkling-2-mini-4chan-anon-graft")},
                     {QStringLiteral("model_family"), QStringLiteral("inkling")},
                     {QStringLiteral("compatible"), true},
                     {QStringLiteral("rank"), 64},
                     {QStringLiteral("alpha"), 32.0},
                     {QStringLiteral("file_mb"), 2920},
                     {QStringLiteral("has_moe_adapters"), true},
                 }}},
            };
            engineClient.ingestLoraJson(QStringLiteral("inkling"), loraPayload);
            QTest::qWait(80);
            auto *slider = find(QStringLiteral("loraScaleSlider_inkling"));
            QVERIFY(slider && slider->isVisible());
            auto *toggleBtn = find(QStringLiteral("toggleLora_inkling"));
            QVERIFY(toggleBtn && toggleBtn->isVisible());
            click(QStringLiteral("toggleLora_inkling"));
            QTest::qWait(100);
            grab(QStringLiteral("17_inkling_lora.png"));
        }

        // 8d. Qwen 4 Logit Lens 3D J-Volume & Pinned-Token Rank Heatmap
        {
            theme.selectTabById(QStringLiteral("qwen4"));
            QTest::qWait(60);
            QMetaObject::invokeMethod(win, "setModelLensTab",
                                      Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 0));
            QTest::qWait(60);
            QVariantMap logitVol;
            logitVol.insert(QStringLiteral("layers"), QVariantList{0, 6, 12, 18, 24, 30, 36, 39});
            logitVol.insert(QStringLiteral("layer_labels"), QVariantList{"L0", "L6", "L12", "L18", "L24", "L30", "L36", "L39"});
            logitVol.insert(QStringLiteral("prompt_tokens"), QVariantList{"The", "capital", "of", "France", "is"});
            logitVol.insert(QStringLiteral("elapsed_ms"), 16.2);
            QVariantList vCells;
            const QList<int> vLayers = {0, 6, 12, 18, 24, 30, 36, 39};
            for (int li = 0; li < vLayers.size(); ++li) {
                for (int pi = 0; pi < 5; ++pi) {
                    const double parisProb = std::min(0.95, 0.04 + 0.12 * li + (pi == 4 ? 0.10 : -0.02));
                    const double lyonProb  = std::max(0.03, (1.0 - parisProb) * (li < 4 ? 0.52 : 0.25));
                    const double cityProb  = std::max(0.02, (1.0 - parisProb - lyonProb) * 0.55);
                    QVariantList tk;
                    if (li >= 3 || pi == 4) {
                        tk << QVariantMap{{QStringLiteral("id"), 4242}, {QStringLiteral("text"), QStringLiteral(" Paris")}, {QStringLiteral("prob"), parisProb}, {QStringLiteral("logit"), 14.5}}
                           << QVariantMap{{QStringLiteral("id"), 2020}, {QStringLiteral("text"), QStringLiteral(" Lyon")}, {QStringLiteral("prob"), lyonProb}, {QStringLiteral("logit"), 9.4}}
                           << QVariantMap{{QStringLiteral("id"), 3030}, {QStringLiteral("text"), QStringLiteral(" city")}, {QStringLiteral("prob"), cityProb}, {QStringLiteral("logit"), 7.8}};
                    } else {
                        tk << QVariantMap{{QStringLiteral("id"), 3030}, {QStringLiteral("text"), QStringLiteral(" city")}, {QStringLiteral("prob"), 0.42}, {QStringLiteral("logit"), 8.6}}
                           << QVariantMap{{QStringLiteral("id"), 2020}, {QStringLiteral("text"), QStringLiteral(" Lyon")}, {QStringLiteral("prob"), 0.24}, {QStringLiteral("logit"), 7.2}}
                           << QVariantMap{{QStringLiteral("id"), 4242}, {QStringLiteral("text"), QStringLiteral(" Paris")}, {QStringLiteral("prob"), parisProb}, {QStringLiteral("logit"), 6.1}};
                    }
                    QVariantMap c;
                    c.insert(QStringLiteral("layer"), vLayers[li]);
                    c.insert(QStringLiteral("pos"), pi);
                    c.insert(QStringLiteral("entropy"), std::max(0.18, 5.1 - li * 0.6));
                    c.insert(QStringLiteral("kl_to_final"), std::max(0.0, (7 - li) * 0.64));
                    c.insert(QStringLiteral("top_k"), tk);
                    vCells.append(c);
                }
            }
            logitVol.insert(QStringLiteral("cells"), vCells);
            emit engineClient.logitLensReady(QStringLiteral("qwen4"), logitVol);
            QTest::qWait(80);
            click(QStringLiteral("logitVolumeModeBtn"));
            QTest::qWait(120);
            grab(QStringLiteral("37_qwen4_logit_3d_volume.png"));
            click(QStringLiteral("logitGridModeBtn"));
            QTest::qWait(60);
        }

        // 8e. Qwen 4 Swap (Interchange Activation Patching × 256D Brane)
        {
            QMetaObject::invokeMethod(win, "setModelLensTab",
                                      Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 2));
            QTest::qWait(80);
            const QVariantList sLayers = {0, 5, 10, 15, 20, 25, 30, 35, 39};
            const QVariantList dToks = {"The", " country", " shaped", " like", " a", " boot", " uses", " the", " currency", " called", " the"};
            const QVariantList rToks = {"The", " country", " shaped", " like", " a", " dragon", " uses", " the", " currency", " called", " the"};
            QVariantList sCells;
            for (int li = 0; li < sLayers.size(); ++li) {
                const int lay = sLayers[li].toInt();
                for (int pi = 0; pi < dToks.size(); ++pi) {
                    const bool skip = (pi < 5);
                    double rec = 0.0;
                    if (!skip) {
                        if (pi == 5 && lay >= 5 && lay <= 20) rec = 0.68 + 0.16 * std::sin(li * 0.7);
                        else if (pi == 10 && lay >= 20) rec = 0.42 + 0.57 * double(lay - 18) / 21.0;
                        else if (pi == 8 && lay >= 15 && lay <= 25) rec = 0.31;
                        else rec = 0.04 * std::sin(li + pi);
                    }
                    sCells.append(QVariantMap{
                        {QStringLiteral("layer"), lay},
                        {QStringLiteral("pos"), pi},
                        {QStringLiteral("recovery"), rec},
                        {QStringLiteral("patched_gap"), -2.4 + 6.2 * rec},
                        {QStringLiteral("brane_energy_frac"), skip ? 0.0 : (0.58 + 0.03 * li)},
                        {QStringLiteral("delta_norm"), skip ? 0.0 : 14.2},
                        {QStringLiteral("donor_top_tok"), QStringLiteral(" Euro")},
                        {QStringLiteral("receiver_top_tok"), QStringLiteral(" yuan")},
                        {QStringLiteral("top_brane_gain"), QStringLiteral("Italy")},
                        {QStringLiteral("top_brane_drop"), QStringLiteral("China")},
                        {QStringLiteral("skipped_identical"), skip},
                    });
                }
            }
            const QVariantMap swapRes{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                {QStringLiteral("direction"), QStringLiteral("donor_to_receiver")},
                {QStringLiteral("subspace_mode"), QStringLiteral("brane_only")},
                {QStringLiteral("aligned_exact"), true},
                {QStringLiteral("has_brane"), true},
                {QStringLiteral("brane_k_dim"), 256},
                {QStringLiteral("first_diff_pos"), 5},
                {QStringLiteral("target_a_id"), 7710},
                {QStringLiteral("target_b_id"), 8820},
                {QStringLiteral("target_a_text"), QStringLiteral(" Euro")},
                {QStringLiteral("target_b_text"), QStringLiteral(" yuan")},
                {QStringLiteral("baseline_gap_a"), 3.82},
                {QStringLiteral("baseline_gap_b"), -2.44},
                {QStringLiteral("final_cell_recovery"), 0.998},
                {QStringLiteral("layers"), sLayers},
                {QStringLiteral("donor_tokens"), dToks},
                {QStringLiteral("receiver_tokens"), rToks},
                {QStringLiteral("cells"), sCells},
                {QStringLiteral("elapsed_ms"), 214.6},
            };
            engineClient.injectSwapForTest(QStringLiteral("qwen4"), swapRes);
            const QVariantMap swapCell{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                {QStringLiteral("layer"), 15},
                {QStringLiteral("pos"), 5},
                {QStringLiteral("subspace_mode"), QStringLiteral("brane_only")},
                {QStringLiteral("recovery"), 0.84},
                {QStringLiteral("brane_energy_frac"), 0.72},
                {QStringLiteral("brane_k_dim"), 256},
                {QStringLiteral("top_patched_tokens"), QVariantList{
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" Euro")}, {QStringLiteral("prob"), 0.78}},
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" Lira")}, {QStringLiteral("prob"), 0.11}},
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" euro")}, {QStringLiteral("prob"), 0.06}},
                }},
                {QStringLiteral("top_baseline_tokens"), QVariantList{
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" yuan")}, {QStringLiteral("prob"), 0.64}},
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" ngultrum")}, {QStringLiteral("prob"), 0.19}},
                    QVariantMap{{QStringLiteral("token"), QStringLiteral(" pound")}, {QStringLiteral("prob"), 0.07}},
                }},
                {QStringLiteral("top_risen_concepts"), QVariantList{
                    QVariantMap{{QStringLiteral("concept_id"), 12}, {QStringLiteral("name"), QStringLiteral("Italy")}, {QStringLiteral("delta_cos"), 0.41}, {QStringLiteral("lon"), 0.62}, {QStringLiteral("lat"), 0.34}},
                    QVariantMap{{QStringLiteral("concept_id"), 48}, {QStringLiteral("name"), QStringLiteral("Eurozone")}, {QStringLiteral("delta_cos"), 0.32}, {QStringLiteral("lon"), 0.54}, {QStringLiteral("lat"), 0.28}},
                    QVariantMap{{QStringLiteral("concept_id"), 91}, {QStringLiteral("name"), QStringLiteral("Mediterranean")}, {QStringLiteral("delta_cos"), 0.24}, {QStringLiteral("lon"), 0.70}, {QStringLiteral("lat"), 0.19}},
                }},
                {QStringLiteral("top_fallen_concepts"), QVariantList{
                    QVariantMap{{QStringLiteral("concept_id"), 19}, {QStringLiteral("name"), QStringLiteral("China")}, {QStringLiteral("delta_cos"), -0.39}, {QStringLiteral("lon"), -0.58}, {QStringLiteral("lat"), -0.22}},
                    QVariantMap{{QStringLiteral("concept_id"), 77}, {QStringLiteral("name"), QStringLiteral("Bhutan")}, {QStringLiteral("delta_cos"), -0.27}, {QStringLiteral("lon"), -0.44}, {QStringLiteral("lat"), -0.15}},
                }},
                {QStringLiteral("pin_armed"), false},
                {QStringLiteral("elapsed_ms"), 18.2},
            };
            emit engineClient.swapCellInspected(QStringLiteral("qwen4"), swapCell);
            QTest::qWait(140);
            grab(QStringLiteral("38_qwen4_lens_swap.png"));
        }

        // 8f. Qwen 4 Logit Race × 256D Brane & OOB Split
        {
            QMetaObject::invokeMethod(win, "setModelLensTab",
                                      Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 3));
            QTest::qWait(80);
            QVariantList rSteps;
            double cumR1 = 0.0, cumR2 = 0.0;
            double c0 = 0.0, c1 = 0.0, c2 = 0.0;
            const QStringList rConcepts = {"Syntax", "Geography", "Peninsula", "Boot shape", "Italy", "Europe", "Currency", "Eurozone", "Monetary", "Lexical", "Euro", "Final"};
            for (int i = 0; i < 12; ++i) {
                const int lay = (i == 0) ? 0 : i * 3 + 3;
                const double d1 = (i < 4) ? (-0.18 + 0.06 * i) : (0.14 + 0.18 * (i - 3));
                const double d2 = (i < 3) ? (0.05) : (0.22 + 0.14 * (i - 2));
                const double b1 = d1 * (0.55 + 0.02 * i);
                const double b2 = d2 * (0.58 + 0.015 * i);
                const double dl0 = 0.55 + 0.18 * i;
                const double dl1 = dl0 - d1;
                const double dl2 = dl0 - d2;
                c0 += dl0; c1 += dl1; c2 += dl2;
                cumR1 += d1; cumR2 += d2;
                rSteps.append(QVariantMap{
                    {QStringLiteral("layer"), lay},
                    {QStringLiteral("label"), QStringLiteral("L%1").arg(lay)},
                    {QStringLiteral("delta_logits"), QVariantList{dl0, dl1, dl2}},
                    {QStringLiteral("cum_logits"), QVariantList{c0, c1, c2}},
                    {QStringLiteral("delta_margin_r1"), d1},
                    {QStringLiteral("delta_margin_r2"), d2},
                    {QStringLiteral("cum_margin_r1"), cumR1},
                    {QStringLiteral("cum_margin_r2"), cumR2},
                    {QStringLiteral("brane_margin_r1"), b1},
                    {QStringLiteral("brane_margin_r2"), b2},
                    {QStringLiteral("oob_margin_r1"), d1 - b1},
                    {QStringLiteral("oob_margin_r2"), d2 - b2},
                    {QStringLiteral("brane_energy_frac"), 0.56 + 0.02 * i},
                    {QStringLiteral("top_brane_concept"), rConcepts[i]},
                    {QStringLiteral("top_brane_cos"), 0.42 + 0.03 * i},
                    {QStringLiteral("top_xi_atom_id"), i >= 5 ? QStringLiteral("xi_geo_cur") : QString()},
                    {QStringLiteral("top_xi_label"), i >= 5 ? QStringLiteral("ξ[geo→currency]") : QString()},
                    {QStringLiteral("xi_margin_r1"), i >= 5 ? d1 * 0.24 : 0.0},
                    {QStringLiteral("xi_margin_r2"), i >= 5 ? d2 * 0.21 : 0.0},
                    {QStringLiteral("write_norm"), 3.4 + 0.4 * i},
                });
            }
            const QVariantMap raceRes{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                {QStringLiteral("token_pos"), 10},
                {QStringLiteral("token_text"), QStringLiteral(" the")},
                {QStringLiteral("prompt_tokens"), QVariantList{"The", " country", " shaped", " like", " a", " boot", " uses", " the", " currency", " called", " the"}},
                {QStringLiteral("candidate_ids"), QVariantList{7710, 7711, 7712}},
                {QStringLiteral("candidate_texts"), QVariantList{QStringLiteral(" Euro"), QStringLiteral(" Lira"), QStringLiteral(" dollar")}},
                {QStringLiteral("actual_final_logits"), QVariantList{c0, c1, c2}},
                {QStringLiteral("actual_final_probs"), QVariantList{0.81, 0.13, 0.04}},
                {QStringLiteral("exactness_error"), 0.00018},
                {QStringLiteral("has_brane"), true},
                {QStringLiteral("brane_k_dim"), 256},
                {QStringLiteral("steps"), rSteps},
                {QStringLiteral("elapsed_ms"), 34.5},
            };
            engineClient.injectLogitRaceForTest(QStringLiteral("qwen4"), raceRes);
            QTest::qWait(140);
            grab(QStringLiteral("39_qwen4_lens_race.png"));
        }

        // 8g. Qwen 4 Thought Chain × ξ Representations + 3D Autobrane Causal Arc Overlay
        {
            QMetaObject::invokeMethod(win, "setModelLensTab",
                                      Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 4));
            QTest::qWait(80);
            const QVariantList cNodes = {
                QVariantMap{
                    {QStringLiteral("id"), QStringLiteral("t0")}, {QStringLiteral("pos"), 5},
                    {QStringLiteral("kind"), QStringLiteral("verbal")}, {QStringLiteral("label"), QStringLiteral("boot")},
                    {QStringLiteral("peak_layer"), 8}, {QStringLiteral("peak_score"), 0.71}, {QStringLiteral("total_mass"), 2.4},
                    {QStringLiteral("layer_curve"), QVariantList{0.15, 0.62, 0.71, 0.44, 0.22, 0.10}},
                    {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), -1.1}, {QStringLiteral("brane_lat"), 0.45},
                    {QStringLiteral("brane_top_concept"), QStringLiteral("Footwear / Shape")},
                    {QStringLiteral("output_delta_logp"), -0.84}, {QStringLiteral("ctrl_delta_logp"), -0.09},
                    {QStringLiteral("clears_output_ctrl"), true}, {QStringLiteral("pre_pos_max_drift"), 0.00001},
                },
                QVariantMap{
                    {QStringLiteral("id"), QStringLiteral("t1")}, {QStringLiteral("pos"), 5},
                    {QStringLiteral("kind"), QStringLiteral("verbal")}, {QStringLiteral("label"), QStringLiteral("Italy")},
                    {QStringLiteral("peak_layer"), 16}, {QStringLiteral("peak_score"), 0.88}, {QStringLiteral("total_mass"), 3.6},
                    {QStringLiteral("layer_curve"), QVariantList{0.05, 0.28, 0.88, 0.79, 0.52, 0.21}},
                    {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 0.22}, {QStringLiteral("brane_lat"), 0.58},
                    {QStringLiteral("brane_top_concept"), QStringLiteral("Italy")},
                    {QStringLiteral("output_delta_logp"), -1.62}, {QStringLiteral("ctrl_delta_logp"), -0.11},
                    {QStringLiteral("clears_output_ctrl"), true}, {QStringLiteral("pre_pos_max_drift"), 0.00002},
                },
                QVariantMap{
                    {QStringLiteral("id"), QStringLiteral("t2")}, {QStringLiteral("pos"), 8},
                    {QStringLiteral("kind"), QStringLiteral("xi_atom")}, {QStringLiteral("label"), QStringLiteral("ξ[geo→currency]")},
                    {QStringLiteral("atom_id"), QStringLiteral("xi_geo_cur")},
                    {QStringLiteral("peak_layer"), 22}, {QStringLiteral("peak_score"), 0.79}, {QStringLiteral("total_mass"), 2.9},
                    {QStringLiteral("layer_curve"), QVariantList{0.02, 0.14, 0.49, 0.79, 0.66, 0.30}},
                    {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 0.85}, {QStringLiteral("brane_lat"), -0.18},
                    {QStringLiteral("brane_top_concept"), QStringLiteral("Monetary Union")},
                    {QStringLiteral("output_delta_logp"), -1.18}, {QStringLiteral("ctrl_delta_logp"), -0.12},
                    {QStringLiteral("clears_output_ctrl"), true}, {QStringLiteral("pre_pos_max_drift"), 0.00001},
                },
                QVariantMap{
                    {QStringLiteral("id"), QStringLiteral("t3")}, {QStringLiteral("pos"), 8},
                    {QStringLiteral("kind"), QStringLiteral("verbal")}, {QStringLiteral("label"), QStringLiteral("Lira")},
                    {QStringLiteral("peak_layer"), 26}, {QStringLiteral("peak_score"), 0.46}, {QStringLiteral("total_mass"), 1.5},
                    {QStringLiteral("layer_curve"), QVariantList{0.01, 0.08, 0.26, 0.46, 0.31, 0.14}},
                    {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), -0.45}, {QStringLiteral("brane_lat"), -0.52},
                    {QStringLiteral("brane_top_concept"), QStringLiteral("Italian Lira")},
                    {QStringLiteral("output_delta_logp"), 0.29}, {QStringLiteral("ctrl_delta_logp"), 0.07},
                    {QStringLiteral("clears_output_ctrl"), true}, {QStringLiteral("pre_pos_max_drift"), 0.00001},
                },
                QVariantMap{
                    {QStringLiteral("id"), QStringLiteral("out")}, {QStringLiteral("pos"), 10},
                    {QStringLiteral("kind"), QStringLiteral("output")}, {QStringLiteral("label"), QStringLiteral(" Euro")},
                    {QStringLiteral("peak_layer"), 39}, {QStringLiteral("peak_score"), 0.94}, {QStringLiteral("total_mass"), 4.2},
                    {QStringLiteral("layer_curve"), QVariantList{0.01, 0.04, 0.18, 0.54, 0.82, 0.94}},
                    {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 1.42}, {QStringLiteral("brane_lat"), 0.32},
                    {QStringLiteral("brane_top_concept"), QStringLiteral("Euro")},
                    {QStringLiteral("output_delta_logp"), 0.0}, {QStringLiteral("ctrl_delta_logp"), 0.0},
                    {QStringLiteral("clears_output_ctrl"), false}, {QStringLiteral("pre_pos_max_drift"), 0.0},
                },
            };
            const QVariantList cEdges = {
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t0")}, {QStringLiteral("dst_id"), QStringLiteral("t1")},
                            {QStringLiteral("causal_effect"), 0.58}, {QStringLiteral("raw_drop"), 0.62}, {QStringLiteral("geometry_drop"), 0.04},
                            {QStringLiteral("control_effect"), 0.08}, {QStringLiteral("clears_control"), true},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.04, 0.14, 0.36, 0.32, 0.21, 0.09}}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t1")}, {QStringLiteral("dst_id"), QStringLiteral("t2")},
                            {QStringLiteral("causal_effect"), 0.64}, {QStringLiteral("raw_drop"), 0.66}, {QStringLiteral("geometry_drop"), 0.02},
                            {QStringLiteral("control_effect"), 0.09}, {QStringLiteral("clears_control"), true},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.02, 0.07, 0.19, 0.28, 0.22, 0.11}}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t1")}, {QStringLiteral("dst_id"), QStringLiteral("out")},
                            {QStringLiteral("causal_effect"), 0.72}, {QStringLiteral("raw_drop"), 0.72}, {QStringLiteral("geometry_drop"), 0.0},
                            {QStringLiteral("control_effect"), 0.10}, {QStringLiteral("clears_control"), true},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.01, 0.02, 0.08, 0.19, 0.28, 0.31}}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t2")}, {QStringLiteral("dst_id"), QStringLiteral("out")},
                            {QStringLiteral("causal_effect"), 0.53}, {QStringLiteral("raw_drop"), 0.53}, {QStringLiteral("geometry_drop"), 0.0},
                            {QStringLiteral("control_effect"), 0.07}, {QStringLiteral("clears_control"), true},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.01, 0.03, 0.11, 0.24, 0.39, 0.44}}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t3")}, {QStringLiteral("dst_id"), QStringLiteral("out")},
                            {QStringLiteral("causal_effect"), -0.26}, {QStringLiteral("raw_drop"), -0.26}, {QStringLiteral("geometry_drop"), 0.0},
                            {QStringLiteral("control_effect"), 0.06}, {QStringLiteral("clears_control"), true},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.01, 0.05, 0.22, 0.64, 0.91, 0.98}}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("t0")}, {QStringLiteral("dst_id"), QStringLiteral("t3")},
                            {QStringLiteral("causal_effect"), 0.09}, {QStringLiteral("raw_drop"), 0.11}, {QStringLiteral("geometry_drop"), 0.02},
                            {QStringLiteral("control_effect"), 0.08}, {QStringLiteral("clears_control"), false},
                            {QStringLiteral("dst_curve_after_ko"), QVariantList{0.01, 0.07, 0.23, 0.41, 0.28, 0.12}}},
            };
            const QVariantMap chainRes{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model_id"), QStringLiteral("qwen4")},
                {QStringLiteral("knockout_mode"), QStringLiteral("stream_multi_layer")},
                {QStringLiteral("has_brane"), true},
                {QStringLiteral("brane_k_dim"), 256},
                {QStringLiteral("target_token_id"), 7710},
                {QStringLiteral("target_token_text"), QStringLiteral(" Euro")},
                {QStringLiteral("target_base_prob"), 0.81},
                {QStringLiteral("capture_layers"), QVariantList{0, 8, 16, 22, 26, 39}},
                {QStringLiteral("prompt_tokens"), QVariantList{"The", " country", " shaped", " like", " a", " boot", " uses", " the", " currency", " called", " the"}},
                {QStringLiteral("nodes"), cNodes},
                {QStringLiteral("edges"), cEdges},
                {QStringLiteral("elapsed_ms"), 312.4},
            };
            engineClient.injectThoughtChainForTest(QStringLiteral("qwen4"), chainRes);
            QTest::qWait(160);
            grab(QStringLiteral("40_qwen4_lens_thought_chain.png"));

            // Click "OVERLAY ON AUTOBRANE ->" and verify cross-tab switch + causal banner + 3D arcs
            click(QStringLiteral("overlayChainOnAutobraneBtn"));
            QTest::qWait(220);
            auto *abTab = find(QStringLiteral("workspace_qwen4_autobrane"));
            QVERIFY(abTab && abTab->property("selected").toBool());
            auto *causalBanner = find(QStringLiteral("autobraneCausalOverlayBanner"));
            QVERIFY(causalBanner && causalBanner->property("visible").toBool());
            grab(QStringLiteral("41_qwen4_autobrane_causal_arcs.png"));
        }

        // 8h. Qwen 4 Space View C (ξ Elevation)
        {
            QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                      Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 4));
            QTest::qWait(80);
            const QVariantList xiAtoms = {
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_0")}, {QStringLiteral("label"), QStringLiteral("ξ[geo→currency]")}, {QStringLiteral("status"), QStringLiteral("xeno")}, {QStringLiteral("auroc"), 0.96}, {QStringLiteral("elevation"), 0.88}, {QStringLiteral("max_word_cos"), 0.12}, {QStringLiteral("layer"), 22}, {QStringLiteral("nearest_token_texts"), QVariantList{"Euro", "Italy", "currency"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_1")}, {QStringLiteral("label"), QStringLiteral("ξ[epistemic_hedge]")}, {QStringLiteral("status"), QStringLiteral("xeno")}, {QStringLiteral("auroc"), 0.93}, {QStringLiteral("elevation"), 0.79}, {QStringLiteral("max_word_cos"), 0.21}, {QStringLiteral("layer"), 26}, {QStringLiteral("nearest_token_texts"), QVariantList{"perhaps", "likely", "might"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_2")}, {QStringLiteral("label"), QStringLiteral("ξ[refusal_gate]")}, {QStringLiteral("status"), QStringLiteral("verified")}, {QStringLiteral("auroc"), 0.98}, {QStringLiteral("elevation"), 0.64}, {QStringLiteral("max_word_cos"), 0.36}, {QStringLiteral("layer"), 18}, {QStringLiteral("nearest_token_texts"), QVariantList{"cannot", "sorry", "policy"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_3")}, {QStringLiteral("label"), QStringLiteral("ξ[analogical_bridge]")}, {QStringLiteral("status"), QStringLiteral("xeno")}, {QStringLiteral("auroc"), 0.89}, {QStringLiteral("elevation"), 0.92}, {QStringLiteral("max_word_cos"), 0.08}, {QStringLiteral("layer"), 20}, {QStringLiteral("nearest_token_texts"), QVariantList{"like", "resembles", "shaped"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_4")}, {QStringLiteral("label"), QStringLiteral("ξ[code_closure]")}, {QStringLiteral("status"), QStringLiteral("verified")}, {QStringLiteral("auroc"), 0.91}, {QStringLiteral("elevation"), 0.42}, {QStringLiteral("max_word_cos"), 0.58}, {QStringLiteral("layer"), 14}, {QStringLiteral("nearest_token_texts"), QVariantList{"return", "}", "end"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_5")}, {QStringLiteral("label"), QStringLiteral("ξ[temporal_shift]")}, {QStringLiteral("status"), QStringLiteral("candidate")}, {QStringLiteral("auroc"), 0.81}, {QStringLiteral("elevation"), 0.54}, {QStringLiteral("max_word_cos"), 0.46}, {QStringLiteral("layer"), 12}, {QStringLiteral("nearest_token_texts"), QVariantList{"was", "formerly", "until"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_6")}, {QStringLiteral("label"), QStringLiteral("ξ[ironic_register]")}, {QStringLiteral("status"), QStringLiteral("xeno")}, {QStringLiteral("auroc"), 0.87}, {QStringLiteral("elevation"), 0.84}, {QStringLiteral("max_word_cos"), 0.16}, {QStringLiteral("layer"), 28}, {QStringLiteral("nearest_token_texts"), QVariantList{"surely", "obviously", "totally"}}},
                QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("xi_7")}, {QStringLiteral("label"), QStringLiteral("ξ[list_continuation]")}, {QStringLiteral("status"), QStringLiteral("verified")}, {QStringLiteral("auroc"), 0.94}, {QStringLiteral("elevation"), 0.28}, {QStringLiteral("max_word_cos"), 0.72}, {QStringLiteral("layer"), 10}, {QStringLiteral("nearest_token_texts"), QVariantList{"1.", "2.", "first"}}},
            };
            engineClient.injectSpaceAtomsForTest(QStringLiteral("qwen4"), xiAtoms);
            QTest::qWait(80);
            click(QStringLiteral("spaceViewXi"));
            QTest::qWait(160);
            auto *xiBadge = find(QStringLiteral("spaceXiBadge"));
            QVERIFY(xiBadge && xiBadge->property("visible").toBool());
            grab(QStringLiteral("42_qwen4_space_xi_elevation.png"));
        }

        // 8i. Qwen 4 Decision Lab (Zero-Output-Token Batch Calibrator Raw vs. PMI + Auto-Think Router)
        {
            click(QStringLiteral("workspace_qwen4_decisions"));
            QTest::qWait(100);
            QVERIFY(find(QStringLiteral("decRunBatchBtn")) != nullptr);
            QVERIFY(find(QStringLiteral("decPmiToggle")) != nullptr);
            QVERIFY(find(QStringLiteral("decContextInput")) != nullptr);

            const QVariantMap decSample{
                {QStringLiteral("ok"), true},
                {QStringLiteral("id"), QStringLiteral("dec-42")},
                {QStringLiteral("debias"), QStringLiteral("pmi")},
                {QStringLiteral("usage"), QVariantMap{
                    {QStringLiteral("prefix_tokens"), 48},
                    {QStringLiteral("reused_prefix_tokens"), 48},
                    {QStringLiteral("question_tokens"), 64},
                    {QStringLiteral("output_tokens"), 0},
                }},
                {QStringLiteral("timings"), QVariantMap{
                    {QStringLiteral("prefix_ms"), 11.4},
                    {QStringLiteral("questions_ms"), 18.2},
                    {QStringLiteral("debias_ms"), 4.1},
                    {QStringLiteral("total_ms"), 33.7},
                }},
                {QStringLiteral("results"), QVariantList{
                    QVariantMap{
                        {QStringLiteral("id"), QStringLiteral("grounded")},
                        {QStringLiteral("type"), QStringLiteral("yes_no")},
                        {QStringLiteral("answer"), true},
                        {QStringLiteral("valid_mass"), 0.964},
                        {QStringLiteral("confidence"), 0.61},
                        {QStringLiteral("entropy_nats"), 0.27},
                        {QStringLiteral("probabilities"), QVariantMap{{QStringLiteral("Yes"), 0.89}, {QStringLiteral("No"), 0.11}}},
                        // Raw had Yes bias (+1.35 vs +0.10 -> 77.7% raw Yes), null had strong Yes bias (+1.10 vs +0.05 -> 74.1% null Yes),
                        // while debiased flips/calibrates cleanly!
                        {QStringLiteral("raw_logits"), QVariantList{1.65, 0.20}},
                        {QStringLiteral("null_logits"), QVariantList{1.15, 0.10}},
                    },
                    QVariantMap{
                        {QStringLiteral("id"), QStringLiteral("stance")},
                        {QStringLiteral("type"), QStringLiteral("choice")},
                        {QStringLiteral("answer"), QStringLiteral("Empirical report")},
                        {QStringLiteral("valid_mass"), 0.941},
                        {QStringLiteral("confidence"), 0.78},
                        {QStringLiteral("entropy_nats"), 0.30},
                        {QStringLiteral("probabilities"), QVariantList{
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("A")}, {QStringLiteral("choice"), QStringLiteral("Empirical report")}, {QStringLiteral("probability"), 0.86}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("B")}, {QStringLiteral("choice"), QStringLiteral("Opinion or editorial")}, {QStringLiteral("probability"), 0.08}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("C")}, {QStringLiteral("choice"), QStringLiteral("Marketing copy")}, {QStringLiteral("probability"), 0.04}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("D")}, {QStringLiteral("choice"), QStringLiteral("Speculative fiction")}, {QStringLiteral("probability"), 0.02}},
                        }},
                        {QStringLiteral("raw_logits"), QVariantList{2.8, 0.7, 0.3, -0.5}},
                        {QStringLiteral("null_logits"), QVariantList{0.9, 0.6, 0.5, 0.1}},
                    },
                    QVariantMap{
                        {QStringLiteral("id"), QStringLiteral("rigor")},
                        {QStringLiteral("type"), QStringLiteral("score")},
                        {QStringLiteral("answer"), QStringLiteral("Strong")},
                        {QStringLiteral("expected_value"), 0.742},
                        {QStringLiteral("valid_mass"), 0.918},
                        {QStringLiteral("confidence"), 0.58},
                        {QStringLiteral("entropy_nats"), 0.68},
                        {QStringLiteral("probabilities"), QVariantList{
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("A")}, {QStringLiteral("label"), QStringLiteral("Unsupported")}, {QStringLiteral("value"), 0.0}, {QStringLiteral("probability"), 0.02}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("B")}, {QStringLiteral("label"), QStringLiteral("Weak")}, {QStringLiteral("value"), 0.25}, {QStringLiteral("probability"), 0.06}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("C")}, {QStringLiteral("label"), QStringLiteral("Mixed")}, {QStringLiteral("value"), 0.50}, {QStringLiteral("probability"), 0.19}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("D")}, {QStringLiteral("label"), QStringLiteral("Strong")}, {QStringLiteral("value"), 0.75}, {QStringLiteral("probability"), 0.52}},
                            QVariantMap{{QStringLiteral("symbol"), QStringLiteral("E")}, {QStringLiteral("label"), QStringLiteral("Verified")}, {QStringLiteral("value"), 1.00}, {QStringLiteral("probability"), 0.21}},
                        }},
                        {QStringLiteral("raw_logits"), QVariantList{-1.4, -0.2, 1.1, 2.2, 1.3}},
                        {QStringLiteral("null_logits"), QVariantList{-0.3, 0.1, 0.8, 0.7, 0.2}},
                    },
                }},
            };
            emit engineClient.decisionReady(QStringLiteral("qwen4"), decSample);
            QTest::qWait(120);
            grab(QStringLiteral("43_qwen4_decision_lab.png"));
            click(QStringLiteral("decPreviewModeBtn"));
            QTest::qWait(60);
            click(QStringLiteral("decPreviewModeBtn"));
            QTest::qWait(60);

            click(QStringLiteral("decTab_autothink"));
            QTest::qWait(100);
            const QVariantMap atSample{
                {QStringLiteral("ok"), true},
                {QStringLiteral("model"), QStringLiteral("qwen4")},
                {QStringLiteral("decision"), QVariantMap{
                    {QStringLiteral("enabled"), true},
                    {QStringLiteral("tier"), QStringLiteral("high")},
                    {QStringLiteral("effort"), 0.684},
                    {QStringLiteral("think_budget"), 1842},
                    {QStringLiteral("confidence"), 0.64},
                    {QStringLiteral("valid_mass"), 0.952},
                    {QStringLiteral("decision_ms"), 14.3},
                    {QStringLiteral("probs"), QVariantMap{
                        {QStringLiteral("A_none"), 0.02},
                        {QStringLiteral("B_brief"), 0.06},
                        {QStringLiteral("C_moderate"), 0.22},
                        {QStringLiteral("D_deep"), 0.54},
                        {QStringLiteral("E_maximum"), 0.16},
                    }},
                }},
                {QStringLiteral("raw_logits"), QVariantList{-1.8, -0.5, 0.9, 1.9, 0.7}},
                {QStringLiteral("null_logits"), QVariantList{-0.2, 0.3, 0.7, 0.4, -0.1}},
            };
            emit engineClient.autoThinkProbeReady(QStringLiteral("qwen4"), atSample);
            QTest::qWait(120);
            grab(QStringLiteral("44_qwen4_autothink_router.png"));
        }

        // 8b. Verify live Obsidian Dark toggle & on-theme model branes (Qwen, Mistral, Cascade)
        theme.setLightMode(true);
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 1));
        QTest::qWait(140);
        grab(QStringLiteral("47_daylight_mistral_autobrane.png"));
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 1));
        QTest::qWait(140);
        grab(QStringLiteral("49_daylight_cascade_autobrane.png"));

        theme.setLightMode(false);
        theme.setActiveTab(0);
        QTest::qWait(140);
        grab(QStringLiteral("45_obsidian_xenobrane_flight.png"));
        theme.selectTabById(QStringLiteral("qwen4"));
        QTest::qWait(80);
        click(QStringLiteral("workspace_qwen4_autobrane"));
        QTest::qWait(140);
        grab(QStringLiteral("46_obsidian_qwen4_autobrane.png"));
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 1));
        QTest::qWait(140);
        grab(QStringLiteral("48_obsidian_mistral_autobrane.png"));
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 1));
        QTest::qWait(140);
        grab(QStringLiteral("50_obsidian_cascade_autobrane.png"));
        theme.setLightMode(true);
        QTest::qWait(100);

        // 9. Keyboard Shortcuts (?) overlay
        win->setProperty("helpVisible", true);
        grab(QStringLiteral("11_shortcuts_overlay.png"));

        QVERIFY2(g_qmlWarnings.isEmpty(),
                 qPrintable(QStringLiteral("QML warnings detected:\n") + g_qmlWarnings.join('\n')));
    }

    void loomChainIngestionAndSegmentNavigation() {
        AutobraneFlightItem flight;
        const int nTok = 10;
        const int nTaps = 4;
        const int H = 32;
        QVariantList tIds, tTexts, inThink;
        for (int t = 0; t < nTok; ++t) {
            tIds << (t + 1);
            tTexts << QString("tok%1").arg(t);
            inThink << (t == 2);
        }
        QVariantList segs = {
            QVariantMap{
                {QStringLiteral("node_id"), QStringLiteral("root")},
                {QStringLiteral("op"), QStringLiteral("root")},
                {QStringLiteral("label"), QStringLiteral("Root")},
                {QStringLiteral("start_pos"), 0},
                {QStringLiteral("end_pos"), 3},
            },
            QVariantMap{
                {QStringLiteral("node_id"), QStringLiteral("n1")},
                {QStringLiteral("op"), QStringLiteral("follow_up")},
                {QStringLiteral("label"), QStringLiteral("Follow-up")},
                {QStringLiteral("start_pos"), 4},
                {QStringLiteral("end_pos"), 6},
            },
            QVariantMap{
                {QStringLiteral("node_id"), QStringLiteral("n2")},
                {QStringLiteral("op"), QStringLiteral("knockout")},
                {QStringLiteral("label"), QStringLiteral("Knockout")},
                {QStringLiteral("start_pos"), 7},
                {QStringLiteral("end_pos"), 9},
            },
        };
        QByteArray bf16(nTok * nTaps * H * 2, '\0');
        auto *u16 = reinterpret_cast<std::uint16_t *>(bf16.data());
        for (int i = 0; i < nTok * nTaps * H; ++i) {
            const float v = std::cos(float(i + 1) * 0.13f);
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            u16[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        const QVariantMap meta{
            {QStringLiteral("session_id"), QStringLiteral("sess_chain")},
            {QStringLiteral("node_id"), QStringLiteral("n2")},
            {QStringLiteral("chain_summary"), QStringLiteral("root → n1 (follow_up) → n2 (knockout)")},
            {QStringLiteral("num_tokens"), nTok},
            {QStringLiteral("num_taps"), nTaps},
            {QStringLiteral("hidden_dim"), H},
            {QStringLiteral("token_ids"), tIds},
            {QStringLiteral("token_texts"), tTexts},
            {QStringLiteral("in_thinking"), inThink},
            {QStringLiteral("segments"), segs},
        };

        QVERIFY(flight.ingestLoomChainFlight(meta, bf16));
        QVERIFY(flight.hasLoomChain());
        QVERIFY(!flight.liveFollow());
        QVERIFY(flight.playingFlight());
        QCOMPARE(flight.tokenCount(), nTok);
        QCOMPARE(flight.loomChainSegments().size(), 3);
        QCOMPARE(flight.activeLoomSegmentIdx(), 0);
        QCOMPARE(flight.flightTokens().size(), nTok);
        QCOMPARE(flight.flightTokens()[0].toMap().value("segStart").toBool(), true);
        QCOMPARE(flight.flightTokens()[4].toMap().value("segStart").toBool(), true);
        QCOMPARE(flight.flightTokens()[7].toMap().value("segStart").toBool(), true);
        QCOMPARE(flight.flightTokens()[5].toMap().value("segStart").toBool(), false);

        flight.jumpToToken(5);
        QCOMPARE(flight.activeLoomSegmentIdx(), 1);
        flight.jumpToToken(8);
        QCOMPARE(flight.activeLoomSegmentIdx(), 2);

        flight.clearLoomChain();
        QVERIFY(!flight.hasLoomChain());
        QCOMPARE(flight.activeLoomSegmentIdx(), -1);
    }

    void loraClientStateIngestion() {
        EngineClient client;
        QSignalSpy spy(&client, &EngineClient::loraChanged);
        QVERIFY(client.loraStateFor(QStringLiteral("inkling")).isEmpty());

        QJsonObject payload{
            {QStringLiteral("ok"), true},
            {QStringLiteral("model"), QStringLiteral("inkling")},
            {QStringLiteral("supported"), true},
            {QStringLiteral("lora_dir"), QStringLiteral("/tmp/test_loras")},
            {QStringLiteral("active"),
             QJsonObject{
                 {QStringLiteral("loaded"), true},
                 {QStringLiteral("active"), true},
                 {QStringLiteral("name"), QStringLiteral("inkling-2-mini-4chan-anon-graft")},
                 {QStringLiteral("mode"), QStringLiteral("runtime")},
                 {QStringLiteral("scale"), 1.25},
                 {QStringLiteral("rank"), 64},
                 {QStringLiteral("live_scale_supported"), true},
             }},
            {QStringLiteral("available"),
             QJsonArray{QJsonObject{
                 {QStringLiteral("id"), QStringLiteral("inkling-2-mini-4chan-anon-graft")},
                 {QStringLiteral("compatible"), true},
                 {QStringLiteral("rank"), 64},
             }}},
        };
        client.ingestLoraJson(QStringLiteral("inkling"), payload);
        QCOMPARE(spy.count(), 1);

        const QVariantMap st = client.loraStateFor(QStringLiteral("inkling"));
        QCOMPARE(st.value(QStringLiteral("supported")).toBool(), true);
        const QVariantMap act = st.value(QStringLiteral("active")).toMap();
        QCOMPARE(act.value(QStringLiteral("loaded")).toBool(), true);
        QCOMPARE(act.value(QStringLiteral("name")).toString(), QStringLiteral("inkling-2-mini-4chan-anon-graft"));
        QCOMPARE(act.value(QStringLiteral("scale")).toDouble(), 1.25);
        QCOMPARE(st.value(QStringLiteral("available")).toList().size(), 1);
    }

    void logitLensPinAnd3DVolumeMode() {
        LogitLensCanvas canvas;
        canvas.setSize(QSizeF(820, 480));
        QVariantMap res;
        res.insert(QStringLiteral("layers"), QVariantList{0, 10, 20, 30});
        res.insert(QStringLiteral("layer_labels"), QVariantList{"L0", "L10", "L20", "L30"});
        res.insert(QStringLiteral("prompt_tokens"), QVariantList{"The", "boot", "uses"});
        QVariantList cells;
        const QList<int> ls = {0, 10, 20, 30};
        for (int li = 0; li < ls.size(); ++li) {
            for (int pi = 0; pi < 3; ++pi) {
                cells.append(QVariantMap{
                    {QStringLiteral("layer"), ls[li]},
                    {QStringLiteral("pos"), pi},
                    {QStringLiteral("entropy"), 4.0 - li * 0.9},
                    {QStringLiteral("kl_to_final"), (3 - li) * 0.7},
                    {QStringLiteral("top_k"), QVariantList{
                        QVariantMap{{QStringLiteral("id"), 99}, {QStringLiteral("text"), QStringLiteral(" Euro")}, {QStringLiteral("prob"), 0.12 + 0.25 * li}},
                        QVariantMap{{QStringLiteral("id"), 100}, {QStringLiteral("text"), QStringLiteral(" Lira")}, {QStringLiteral("prob"), 0.15}},
                    }},
                });
            }
        }
        res.insert(QStringLiteral("cells"), cells);
        canvas.setResult(res);

        QVERIFY(!canvas.hasPinnedToken());
        QVERIFY(!canvas.volumeMode());
        canvas.pinToken(99, QStringLiteral(" Euro"));
        QVERIFY(canvas.hasPinnedToken());
        QCOMPARE(canvas.pinnedTokenId(), 99);
        QCOMPARE(canvas.pinnedTokenText(), QStringLiteral(" Euro"));

        QImage img2d(820, 480, QImage::Format_ARGB32_Premultiplied);
        img2d.fill(Qt::black);
        {
            QPainter p(&img2d);
            canvas.paint(&p);
        }
        QVERIFY(!img2d.isNull());

        canvas.setVolumeMode(true);
        QVERIFY(canvas.volumeMode());
        QImage img3d(820, 480, QImage::Format_ARGB32_Premultiplied);
        img3d.fill(Qt::black);
        {
            QPainter p(&img3d);
            canvas.paint(&p);
        }
        QVERIFY(img3d != img2d);

        canvas.clearPinnedToken();
        QVERIFY(!canvas.hasPinnedToken());
    }

    void autobraneCausalOverlayAndLayerJump() {
        AutobraneFlightItem flight;
        QVERIFY(!flight.hasCausalOverlay());
        QCOMPARE(flight.causalEdgeCount(), 0);

        const QVariantMap chain{
            {QStringLiteral("target_token_text"), QStringLiteral(" Euro")},
            {QStringLiteral("nodes"), QVariantList{
                QVariantMap{{QStringLiteral("id"), QStringLiteral("n0")}, {QStringLiteral("label"), QStringLiteral("Italy")}, {QStringLiteral("kind"), QStringLiteral("verbal")}, {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 0.2}, {QStringLiteral("brane_lat"), 0.5}},
                QVariantMap{{QStringLiteral("id"), QStringLiteral("n1")}, {QStringLiteral("label"), QStringLiteral("ξ[geo→cur]")}, {QStringLiteral("kind"), QStringLiteral("xi_atom")}, {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 0.9}, {QStringLiteral("brane_lat"), -0.2}},
                QVariantMap{{QStringLiteral("id"), QStringLiteral("out")}, {QStringLiteral("label"), QStringLiteral(" Euro")}, {QStringLiteral("kind"), QStringLiteral("output")}, {QStringLiteral("has_brane_pos"), true}, {QStringLiteral("brane_lon"), 1.3}, {QStringLiteral("brane_lat"), 0.2}},
            }},
            {QStringLiteral("edges"), QVariantList{
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("n0")}, {QStringLiteral("dst_id"), QStringLiteral("n1")}, {QStringLiteral("causal_effect"), 0.62}, {QStringLiteral("control_effect"), 0.08}, {QStringLiteral("clears_control"), true}},
                QVariantMap{{QStringLiteral("src_id"), QStringLiteral("n1")}, {QStringLiteral("dst_id"), QStringLiteral("out")}, {QStringLiteral("causal_effect"), 0.55}, {QStringLiteral("control_effect"), 0.06}, {QStringLiteral("clears_control"), true}},
            }},
        };
        flight.setThoughtChainOverlay(chain);
        QVERIFY(flight.hasCausalOverlay());
        QCOMPARE(flight.causalEdgeCount(), 2);
        QVERIFY(flight.causalOverlaySummary().contains(QStringLiteral("Euro")));

        flight.jumpToModelLayer(24);
        flight.clearThoughtChainOverlay();
        QVERIFY(!flight.hasCausalOverlay());
        QCOMPARE(flight.causalEdgeCount(), 0);
    }

    void spaceViewerXiElevationMode() {
        SpaceViewerItem viewer;
        viewer.setSize(QSizeF(800, 500));
        QCOMPARE(viewer.xiAtomCount(), 0);
        const QVariantList atoms = {
            QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("a0")}, {QStringLiteral("label"), QStringLiteral("ξ[test_xeno]")}, {QStringLiteral("status"), QStringLiteral("xeno")}, {QStringLiteral("auroc"), 0.94}, {QStringLiteral("elevation"), 0.82}, {QStringLiteral("nearest_token_texts"), QVariantList{"alpha", "beta"}}},
            QVariantMap{{QStringLiteral("atom_id"), QStringLiteral("a1")}, {QStringLiteral("label"), QStringLiteral("ξ[test_ver]")}, {QStringLiteral("status"), QStringLiteral("verified")}, {QStringLiteral("auroc"), 0.91}, {QStringLiteral("elevation"), 0.35}, {QStringLiteral("nearest_token_texts"), QVariantList{"gamma"}}},
        };
        viewer.setSpaceAtoms(atoms);
        QCOMPARE(viewer.xiAtomCount(), 2);
        viewer.setViewMode(QStringLiteral("xi"));
        QCOMPARE(viewer.viewMode(), QStringLiteral("xi"));

        QImage img(800, 500, QImage::Format_ARGB32_Premultiplied);
        img.fill(QColor(8, 8, 12));
        {
            QPainter p(&img);
            viewer.paint(&p);
        }
        // Verify non-blank render (grid + elevated ξ atoms drawn)
        int nonBgPixels = 0;
        for (int y = 0; y < img.height(); y += 4) {
            for (int x = 0; x < img.width(); x += 4) {
                const QRgb px = img.pixel(x, y);
                if (qRed(px) > 25 || qGreen(px) > 25 || qBlue(px) > 30) ++nonBgPixels;
            }
        }
        QVERIFY2(nonBgPixels > 100, qPrintable(QStringLiteral("Expected elevated ξ scene pixels, got %1").arg(nonBgPixels)));
    }

    void arbitraryPointGroupSelfieWithoutFlight() {
        QTemporaryDir dir;
        QFile file(dir.filePath("arb_probes.xbrn2"));
        QVERIFY(file.open(QIODevice::WriteOnly));
        QJsonArray members;
        for (int i = 0; i < 2; ++i) {
            members.append(QJsonObject{
                {"model_id", i ? "second" : "first"},
                {"display_name", i ? "Second" : "First"},
                {"hidden_dim", 3 + i},
                {"num_taps", 1},
                {"tap_labels", QJsonArray{i ? "L12" : "L9"}},
            });
        }
        QJsonObject meta{
            {"bundle_id", "arb_probes"},
            {"members", members},
            {"concepts", QJsonArray{QJsonObject{{"n", "East"}}, QJsonObject{{"n", "West"}}}},
        };
        const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);
        const quint32 header[] = {2, 2, 2, 2, quint32(metaBytes.size())};
        file.write("XBRN", 4);
        file.write(reinterpret_cast<const char *>(header), sizeof(header));
        file.write(metaBytes);
        auto write = [&](const std::vector<float> &values) {
            file.write(reinterpret_cast<const char *>(values.data()), qint64(values.size() * 4));
        };
        write({-.5f, .5f, 0.f, 0.f, .5f, .5f, 1.f, 0.f, 0.f, 1.f}); // lon[2], lat[2], can[2], u_xeno[2x2]
        write(std::vector<float>(8, 0.f));                           // mnn25 + cka
        for (int i = 0; i < 2; ++i) {
            const int h = 3 + i;
            const qint32 block = i == 0 ? 9 : 12;
            file.write(reinterpret_cast<const char *>(&block), 4);
            write(std::vector<float>(1 + h + 2 * h, 0.f));
            std::vector<float> inverse(2 * h, 0.f);
            inverse[0] = 1.f;
            inverse[h + 1] = 1.f;
            write(inverse);
            write(std::vector<float>(2 + 4, 0.f));
        }
        file.close();

        XenobraneStudioItem xeno;
        QVERIFY(xeno.loadBundleFile(file.fileName()));
        // Even BEFORE running a live multi-model flight, clicking an arbitrary midpoint (0.0, 0.0)
        // in 2D map or 3D stack must interpolate between East & West and prepare Group SelfIE residuals!
        renderReadout(xeno, "map");
        xeno.setProbing(true);
        const QPointF center = xeno.boundingRect().center();
        xeno.probeAt(center.x(), center.y());
        QCOMPARE(xeno.probes()->points().size(), 1);
        QVERIFY2(xeno.probes()->ready(), "Real bundle must support direct Group SelfIE at arbitrary points before live flight");
        QCOMPARE(xeno.probes()->targets(), QStringList({"first", "second"}));
        const auto &pt = xeno.probes()->markers().front();
        // Verify exact coordinate preserved (not snapped to -0.5 or +0.5!)
        QVERIFY2(std::abs(pt.location.x()) < 0.15, qPrintable(QString("Expected un-snapped midpoint lon, got %1").arg(pt.location.x())));
        QVERIFY(pt.readings.size() == 2);
        QVERIFY(pt.readings[0].conceptOnly && pt.readings[1].conceptOnly);
        float v0[3];
        std::memcpy(v0, pt.readings[0].residual.data(), sizeof(v0));
        // Equal midpoint of (1,0) and (0,1) normalized -> (~0.707, ~0.707, 0)
        QVERIFY2(std::abs(v0[0] - 0.7071f) < 0.08f && std::abs(v0[1] - 0.7071f) < 0.08f,
                 qPrintable(QString("Expected interpolated residual (~0.707, ~0.707), got (%1, %2)").arg(v0[0]).arg(v0[1])));
    }

    void xenobraneLoadsCompanionAutobranePacksAndFullRangePreview() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        QVERIFY(QDir(dir.path()).mkpath(QStringLiteral("autobrane_packs")));

        constexpr int C = 1200;
        constexpr int K = 4;
        constexpr int T = 4;
        constexpr int H = 4;

        QJsonArray concepts;
        std::vector<float> lon(C), lat(C), can(C), u(C * K, 0.f);
        for (int i = 0; i < C; ++i) {
            const QString nm = (i < 1000)
                                   ? QStringLiteral("FHK1K_%1").arg(i)
                                   : QStringLiteral("FHK10K_%1").arg(i);
            concepts.append(QJsonObject{{QStringLiteral("n"), nm}, {QStringLiteral("d"), 0}});
            lon[i] = -0.9f + 1.8f * float(i) / float(C - 1);
            lat[i] = std::sin(float(i) * 0.05f) * 0.6f;
            can[i] = 0.5f;
            const float ang = float(i) * 0.013f;
            const float v0 = std::cos(ang), v1 = std::sin(ang);
            const float v2 = (i >= 1000) ? 0.75f : -0.75f;
            const float v3 = std::cos(ang * 2.1f) * 0.5f;
            const float inv = 1.f / std::sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            u[i * K + 0] = v0 * inv;
            u[i * K + 1] = v1 * inv;
            u[i * K + 2] = v2 * inv;
            u[i * K + 3] = v3 * inv;
        }

        // Write companion 1200-concept V1 pack for qwen4 only (nemochonk intentionally absent)
        const QString v1Path = dir.filePath(QStringLiteral("autobrane_packs/qwen4-test_10k-autobrane.bin"));
        {
            QFile pf(v1Path);
            QVERIFY(pf.open(QIODevice::WriteOnly));
            QJsonObject pmeta{
                {QStringLiteral("fam_tag"), QStringLiteral("Qwen4 · 1200C")},
                {QStringLiteral("mode"), QStringLiteral("Live Plato's Key")},
                {QStringLiteral("tap_labels"), QJsonArray{QStringLiteral("L9"), QStringLiteral("L19"), QStringLiteral("L29"), QStringLiteral("L39")}},
                {QStringLiteral("domains"), QJsonArray{QJsonObject{{QStringLiteral("n"), QStringLiteral("Core")}, {QStringLiteral("c"), QStringLiteral("#A855F7")}}}},
                {QStringLiteral("concepts"), concepts},
            };
            const QByteArray pmetaBytes = QJsonDocument(pmeta).toJson(QJsonDocument::Compact);
            const quint32 phdr[7] = {1u, quint32(C), quint32(K), quint32(T), quint32(H), 1u, quint32(pmetaBytes.size())};
            pf.write("XBRN", 4);
            pf.write(reinterpret_cast<const char *>(phdr), sizeof(phdr));
            const qint32 blocks[T] = {9, 19, 29, 39};
            const float pcos[T] = {0.8f, 0.85f, 0.9f, 0.88f};
            pf.write(reinterpret_cast<const char *>(blocks), sizeof(blocks));
            pf.write(reinterpret_cast<const char *>(pcos), sizeof(pcos));
            auto wf = [&](const std::vector<float> &v) {
                pf.write(reinterpret_cast<const char *>(v.data()), qint64(v.size() * sizeof(float)));
            };
            wf(lon);
            wf(lat);
            wf(can);
            wf(u);
            wf(std::vector<float>(T * (H + H * K + K), 0.f));
            pf.write(pmetaBytes);
            pf.close();
        }

        // Write XBRN v2 bundle with 2 members: qwen4 (has companion pack) & nemochonk (no companion pack)
        const QString v2Path = dir.filePath(QStringLiteral("test_10k.xbrn2"));
        {
            QFile bf(v2Path);
            QVERIFY(bf.open(QIODevice::WriteOnly));
            QJsonArray members{
                QJsonObject{{QStringLiteral("model_id"), QStringLiteral("qwen4")}, {QStringLiteral("display_name"), QStringLiteral("Qwen 4")}, {QStringLiteral("hidden_dim"), H}, {QStringLiteral("num_taps"), T}},
                QJsonObject{{QStringLiteral("model_id"), QStringLiteral("nemochonk")}, {QStringLiteral("display_name"), QStringLiteral("Mistral NemoChonk")}, {QStringLiteral("hidden_dim"), H}, {QStringLiteral("num_taps"), T}},
            };
            QJsonObject bmeta{
                {QStringLiteral("bundle_id"), QStringLiteral("test_10k")},
                {QStringLiteral("name"), QStringLiteral("Test 10K Bundle")},
                {QStringLiteral("members"), members},
                {QStringLiteral("domains"), QJsonArray{QJsonObject{{QStringLiteral("n"), QStringLiteral("Core")}, {QStringLiteral("c"), QStringLiteral("#F59E0B")}}}},
                {QStringLiteral("concepts"), concepts},
            };
            const QByteArray bmetaBytes = QJsonDocument(bmeta).toJson(QJsonDocument::Compact);
            const quint32 bhdr[5] = {2u, quint32(C), quint32(K), 2u, quint32(bmetaBytes.size())};
            bf.write("XBRN", 4);
            bf.write(reinterpret_cast<const char *>(bhdr), sizeof(bhdr));
            bf.write(bmetaBytes);
            auto wf = [&](const std::vector<float> &v) {
                bf.write(reinterpret_cast<const char *>(v.data()), qint64(v.size() * sizeof(float)));
            };
            wf(lon);
            wf(lat);
            wf(can);
            wf(u);
            wf(std::vector<float>(8, 1.f));  // mnn25 + cka
            bf.close();
        }

        XenobraneStudioItem xeno;
        QVERIFY(xeno.loadBundleFile(v2Path));
        QCOMPARE(xeno.conceptCount(), C);
        QCOMPARE(xeno.bundleSummary().value(QStringLiteral("member_ids")).toStringList(),
                 QStringList({QStringLiteral("qwen4"), QStringLiteral("nemochonk")}));

        // 1. qwen4 must load its real 1200-concept companion pack (never the 64-concept preview atlas!)
        const auto qTile = xeno.buildAutobraneTile(QStringLiteral("qwen4"));
        QVERIFY(qTile.valid);
        QVERIFY(qTile.hasDistinctAutobrane);
        QVERIFY(qTile.atlas != nullptr);
        QCOMPARE(qTile.atlas->conceptCount(), C);
        QVERIFY2(qTile.braneTag.startsWith(QStringLiteral("Autobrane · 1200 · 4D · 4L")),
                 qPrintable(qTile.braneTag));
        QVERIFY2(QStringList({QStringLiteral("L9"), QStringLiteral("L19"), QStringLiteral("L29"), QStringLiteral("L39")}).contains(qTile.depthLabel),
                 qPrintable(qTile.depthLabel));

        // 2. nemochonk (no companion pack on disk) must fall back to the real 1200-concept Xenobrane atlas,
        //    NEVER reverting to the synthetic 64-concept preview atlas!
        const auto mTile = xeno.buildAutobraneTile(QStringLiteral("nemochonk"));
        QVERIFY(mTile.valid);
        QVERIFY(!mTile.hasDistinctAutobrane);
        QVERIFY(mTile.atlas != nullptr);
        QCOMPARE(mTile.atlas->conceptCount(), C);

        // 3. Preview flight must sample across the full C > 1000 range, not solely inside indices 0..999
        bool sawBeyond1k = false;
        for (int t = 0; t < xeno.tokenCount(); ++t) {
            xeno.setPlayT(double(t));
            for (const QVariant &v : xeno.topConcepts()) {
                if (v.toMap().value(QStringLiteral("id")).toInt() >= 1000) {
                    sawBeyond1k = true;
                    break;
                }
            }
            if (sawBeyond1k) break;
        }
        QVERIFY2(sawBeyond1k, "Expected 10K preview flight to activate concepts beyond the 0..999 1K prefix");

        // 4. If the real prebaked 10K · 256D Xenobrane bundle is installed locally, verify end-to-end loading
        const QString real10k = QDir::homePath() + QStringLiteral("/.local/share/autobrane/xenobrane/frontier_xenobrane_10k_256d.xbrn2");
        if (QFileInfo::exists(real10k)) {
            QElapsedTimer timer;
            timer.start();
            XenobraneStudioItem realXeno;
            QVERIFY(realXeno.loadBundleFile(real10k));
            const qint64 elapsedMs = timer.elapsed();
            QCOMPARE(realXeno.conceptCount(), 10000);
            QCOMPARE(realXeno.kDim(), 256);
            const auto realTile = realXeno.buildAutobraneTile(QStringLiteral("qwen4"));
            QVERIFY(realTile.valid);
            QVERIFY(realTile.hasDistinctAutobrane);
            QVERIFY(realTile.atlas != nullptr);
            QCOMPARE(realTile.atlas->conceptCount(), 10000);
            QVERIFY2(realTile.braneTag.contains(QStringLiteral("10K · 256D")), qPrintable(realTile.braneTag));
            qInfo() << "Loaded real 10K 256D Xenobrane + 5 companion packs in" << elapsedMs
                    << "ms; top xeno concept:" << realXeno.topConcepts().value(0).toMap().value(QStringLiteral("name")).toString()
                    << "top qwen4 autobrane concept:" << realTile.topConcept;
        }
    }

private:
    static void writeFile(const QString &path, const QByteArray &contents) {
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        QCOMPARE(file.write(contents), contents.size());
    }
};

QTEST_MAIN(AutobraneStudioTests)
#include "autobrane_studio_tests.moc"

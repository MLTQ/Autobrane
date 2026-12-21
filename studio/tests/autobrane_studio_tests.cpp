#include <QDir>
#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTemporaryDir>
#include <QtTest>

#include "autobrane_flight.h"
#include "engine_client.h"
#include "jacobian_lens_canvas.h"
#include "lens_widget.h"
#include "link_canvas.h"
#include "logit_lens_canvas.h"
#include "portalfilepicker.h"
#include "space_viewer.h"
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

        // Verify exact runner themes and zero runner nicknames on tab display names
        theme.selectTabById(QStringLiteral("qwen4"));
        QCOMPARE(theme.ground(), QStringLiteral("#090512"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#A855F7"));

        theme.selectTabById(QStringLiteral("nemochonk"));
        QCOMPARE(theme.ground(), QStringLiteral("#10080A"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#CF3C4E"));

        theme.selectTabById(QStringLiteral("deepseek"));
        QCOMPARE(theme.ground(), QStringLiteral("#050D1C"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#38BDF8"));

        theme.selectTabById(QStringLiteral("muse"));
        QCOMPARE(theme.ground(), QStringLiteral("#040A16"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#0866FF"));

        theme.selectTabById(QStringLiteral("inkling"));
        QCOMPARE(theme.ground(), QStringLiteral("#090611"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#F472B6"));

        theme.selectTabById(QStringLiteral("braid"));
        QCOMPARE(theme.ground(), QStringLiteral("#090C14"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#A78BFA"));

        theme.selectTabById(QStringLiteral("cascade"));
        QCOMPARE(theme.ground(), QStringLiteral("#060E08"));
        QCOMPARE(theme.tabAccent(), QStringLiteral("#76B900"));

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

    void autobraneFlightIngestsXenobranePortedPins() {
        AutobraneFlightItem item;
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
            meta.insert(QStringLiteral("members"), QJsonArray{});
            const QByteArray metaBytes = QJsonDocument(meta).toJson(QJsonDocument::Compact);

            f.write("XBRN", 4);
            const std::uint32_t hdr[5] = {2u, 2u, 4u, 0u, static_cast<std::uint32_t>(metaBytes.size())};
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
        }

        XenobraneStudioItem xeno;
        QVERIFY(xeno.loadBundleFile(bundlePath));
        QCOMPARE(xeno.bundleLoaded(), true);
        QCOMPARE(xeno.bundleId(), QStringLiteral("mini_xeno"));
        QCOMPARE(xeno.conceptCount(), 2);

        xeno.addPinForConcept(0, 1.4);
        xeno.addPinForConcept(1, -0.8);
        const QVariantList payload = xeno.exportPinsPayload();
        QCOMPARE(payload.size(), 2);
        QCOMPARE(payload.at(0).toMap().value(QStringLiteral("label")).toString(), QStringLiteral("Symmetry"));
        QCOMPARE(payload.at(1).toMap().value(QStringLiteral("delta_beta")).toDouble(), -0.8);
    }

    void offscreenQmlLoadsZeroWarningsAndGrabsScreenshots() {
        QQuickStyle::setStyle(QStringLiteral("Material"));

        qmlRegisterType<TapScopeItem>("Autobrane", 1, 0, "TapScopeItem");
        qmlRegisterType<AutobraneFlightItem>("Autobrane", 1, 0, "AutobraneFlightItem");
        qmlRegisterType<SpaceViewerItem>("Autobrane", 1, 0, "SpaceViewerItem");
        qmlRegisterType<LensWidgetItem>("Autobrane", 1, 0, "LensWidgetItem");
        qmlRegisterType<LogitLensCanvas>("Autobrane", 1, 0, "LogitLensCanvas");
        qmlRegisterType<JacobianLensCanvas>("Autobrane", 1, 0, "JacobianLensCanvas");
        qmlRegisterType<LinkMassCanvas>("Autobrane", 1, 0, "LinkMassCanvas");
        qmlRegisterType<XenobraneStudioItem>("Autobrane", 1, 0, "XenobraneStudioItem");

        g_qmlWarnings.clear();
        g_prevHandler = qInstallMessageHandler(captureQmlMessages);

        QTemporaryDir tempDir;
        Translator translator(tempDir.path() + QStringLiteral("/language"));
        Theme theme(tempDir.path());
        EngineClient engineClient;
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
                              {QStringLiteral("armed_sculpt_locks"), 2},
                              {QStringLiteral("telemetry"),
                               QJsonObject{{QStringLiteral("loaded"), true},
                                           {QStringLiteral("last_prefill_tps"), 412.5},
                                           {QStringLiteral("last_decode_tps"), 86.4},
                                           {QStringLiteral("l1_hit_rate"), 0.94},
                                           {QStringLiteral("l1_plus_l2_hit_rate"), 0.99},
                                           {QStringLiteral("kv_used_tokens"), 2048},
                                           {QStringLiteral("kv_max_tokens"), 65536}}}}},
             }},
        });

        QQmlApplicationEngine engine;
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

        const QString outDir = QStringLiteral("/tmp/autobrane_studio_verify");
        QDir().mkpath(outDir);

        auto grab = [&](const QString &name) {
            QTest::qWait(180);
            const QImage img = win->grabWindow();
            QVERIFY2(!img.isNull(), qPrintable("Null grab for " + name));
            QVERIFY(img.save(outDir + QStringLiteral("/") + name));
        };

        // 1. Xenobrane Tab — Build & Atlas (Grand Matrix)
        theme.setActiveTab(0);
        grab(QStringLiteral("01_xenobrane_build_atlas.png"));

        // 2. Xenobrane Tab — Multi-Model Flight (3D Globe) & Sculpt + Port Pins
        QMetaObject::invokeMethod(win, "setXenobraneSubView", Q_ARG(QVariant, 1));
        grab(QStringLiteral("02_xenobrane_multimodel_flight.png"));
        QMetaObject::invokeMethod(win, "setXenobraneSubView", Q_ARG(QVariant, 2));
        grab(QStringLiteral("03_xenobrane_sculpt_port.png"));

        // 3. Qwen 4 (Amethyst theme) — Telemetry & Loader + Lens Lab (Logit & Jacobian) + Autobrane ported pins
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("qwen4")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("04_qwen4_telemetry.png"));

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

        // 4. Mistral NemoChonk (Crimson/Gold theme) + Braid Toroid (Links tab) + NVIDIA Cascade 3 (Volt Green)
        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("nemochonk")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("08_mistral_crimson_gold.png"));

        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("braid")), Q_ARG(QVariant, 7));
        QTest::qWait(260);
        grab(QStringLiteral("09_braid_links.png"));

        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("10_nvidia_cascade_volt.png"));

        // 5. Keyboard Shortcuts (?) overlay
        win->setProperty("helpVisible", true);
        grab(QStringLiteral("11_shortcuts_overlay.png"));

        qInstallMessageHandler(g_prevHandler);
        QVERIFY2(g_qmlWarnings.isEmpty(),
                 qPrintable(QStringLiteral("QML warnings detected:\n") + g_qmlWarnings.join('\n')));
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

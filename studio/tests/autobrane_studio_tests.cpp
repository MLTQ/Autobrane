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
#include <QQuickStyle>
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
#include "engine_client.h"
#include "jacobian_lens_canvas.h"
#include "lens_widget.h"
#include "link_canvas.h"
#include "logit_lens_canvas.h"
#include "perplexity_histogram.h"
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
                              {QStringLiteral("space_pack_present"), QFileInfo::exists(QStringLiteral("/home/m/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin"))},
                              {QStringLiteral("space_pack_path"), QStringLiteral("/home/m/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin")},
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

        // 2. Xenobrane Tab — Multi-Model Flight (Flat Cortical Stack default) & Sculpt + Port Pins
        QMetaObject::invokeMethod(win, "setXenobraneSubView", Q_ARG(QVariant, 1));
        grab(QStringLiteral("02_xenobrane_multimodel_flight.png"));
        if (auto *xenoItem = win->findChild<XenobraneStudioItem *>()) {
            QCOMPARE(xenoItem->wrapGlobe(), false);
            QCOMPARE(xenoItem->autoSpin(), false);
            xenoItem->addPinForConcept(12, 1.2);
            xenoItem->addPinForConcept(24, -0.9);
        }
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
                                  Q_ARG(QVariant, QStringLiteral("braid")), Q_ARG(QVariant, 8));
        QTest::qWait(260);
        grab(QStringLiteral("09_braid_links.png"));

        QMetaObject::invokeMethod(win, "jumpToModelSubPage",
                                  Q_ARG(QVariant, QStringLiteral("cascade")), Q_ARG(QVariant, 0));
        QTest::qWait(260);
        grab(QStringLiteral("10_nvidia_cascade_volt.png"));

        // 5. Mistral NemoChonk Space (REAL 262K SSPC v1 pack + live token trajectory + expanded Live Output Drawer!)
        if (QFileInfo::exists(QStringLiteral("/home/m/Code/LeChatonFat/results/space/nemochonk-nano-95b-space.bin"))) {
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
            makeRibbonTok(0, 791, QStringLiteral("The"), 0.42, 0.89, 1.12, 0.08, false, {}, {}, {}, 0.72, 0.14, 0.06, 0.08, 0.18),
            makeRibbonTok(1, 3224, QStringLiteral(" country"), 0.68, 0.78, 1.28, 0.14, false, {}, {}, {}, 0.66, 0.06, 0.14, 0.14, 0.24),
            makeRibbonTok(2, 11842, QStringLiteral(" shaped"), 1.12, 0.64, 1.56, 0.28, false,
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" curved")}, {QStringLiteral("token_id"), 19201}, {QStringLiteral("score"), 0.21}, {QStringLiteral("merged_variants"), QVariantList{QStringLiteral(" curved"), QStringLiteral("Curved")}}}},
                          {}, {}, 0.61, 0.05, 0.16, 0.18, 0.29),
            makeRibbonTok(3, 1093, QStringLiteral(" like"), 0.31, 0.93, 1.07, 0.06, false, {}, {}, {}, 0.76, 0.09, 0.07, 0.08, 0.16),
            makeRibbonTok(4, 264, QStringLiteral(" a"), 0.24, 0.95, 1.05, 0.05, false, {}, {}, {}, 0.79, 0.10, 0.05, 0.06, 0.14),
            makeRibbonTok(5, 4210, QStringLiteral(" boot"), 1.94, 0.42, 2.38, 0.68, true,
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
            makeRibbonTok(6, 5829, QStringLiteral(" uses"), 0.54, 0.84, 1.19, 0.11, false, {}, {}, {}, 0.69, 0.07, 0.12, 0.12, 0.22),
            makeRibbonTok(7, 8920, QStringLiteral(" currency"), 1.62, 0.51, 1.96, 0.54, true,
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" coin")}, {QStringLiteral("token_id"), 18021}, {QStringLiteral("score"), 0.19}}},
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" lira")}, {QStringLiteral("token_id"), 28411}, {QStringLiteral("score"), 0.37}, {QStringLiteral("detail_val"), 0.44}, {QStringLiteral("source"), QStringLiteral("r_lens_veto")}, {QStringLiteral("peak_layer"), 21}}},
                          QVariantList{QVariantMap{{QStringLiteral("label"), QStringLiteral(" monetary_unit")}, {QStringLiteral("token_id"), -1}, {QStringLiteral("atom_id"), QStringLiteral("xi_007")}, {QStringLiteral("score"), 0.44}, {QStringLiteral("detail_val"), 0.51}, {QStringLiteral("source"), QStringLiteral("living_verified")}, {QStringLiteral("peak_layer"), 19}}},
                          0.56, 0.04, 0.21, 0.19, 0.31),
            makeRibbonTok(8, 279, QStringLiteral(" the"), 0.28, 0.94, 1.06, 0.05, false, {}, {}, {}, 0.78, 0.08, 0.07, 0.07, 0.15),
            makeRibbonTok(9, 18244, QStringLiteral(" dollar"), 2.31, 0.34, 2.94, 0.79, true,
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
                     {QStringLiteral("fork_pos"), 5},
                     {QStringLiteral("op"), QStringLiteral("surface_token")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Surface rival ' shoe'")},
                     {QStringLiteral("target_chip_label"), QStringLiteral(" shoe")},
                     {QStringLiteral("forced_token_id"), 9912},
                     {QStringLiteral("strength"), 1.0},
                     {QStringLiteral("text"), QStringLiteral("shoe is often compared to Italy's Mediterranean peninsula, using the euro.")},
                     {QStringLiteral("mean_perplexity"), 6.40},
                     {QStringLiteral("kl_delta"), 1.32},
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
                     {QStringLiteral("fork_pos"), 5},
                     {QStringLiteral("op"), QStringLiteral("knockout")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Knockout ' Italy' (1.20×)")},
                     {QStringLiteral("target_chip_label"), QStringLiteral(" Italy")},
                     {QStringLiteral("forced_token_id"), 12041},
                     {QStringLiteral("strength"), 1.20},
                     {QStringLiteral("text"), QStringLiteral("dollar in informal geography quizzes, though coastal maps vary widely.")},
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
                     {QStringLiteral("fork_pos"), 5},
                     {QStringLiteral("op"), QStringLiteral("random_control")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Matched-norm rand orth ctrl")},
                     {QStringLiteral("strength"), 1.20},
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
                     {QStringLiteral("fork_pos"), 9},
                     {QStringLiteral("op"), QStringLiteral("rescue")},
                     {QStringLiteral("intervention_label"), QStringLiteral("Rescue ' lira' (1.35×)")},
                     {QStringLiteral("target_chip_label"), QStringLiteral(" lira")},
                     {QStringLiteral("forced_token_id"), 28411},
                     {QStringLiteral("strength"), 1.35},
                     {QStringLiteral("text"), QStringLiteral("lira historically prior to adopting the European single currency.")},
                     {QStringLiteral("mean_perplexity"), 5.80},
                     {QStringLiteral("kl_delta"), 1.74},
                     {QStringLiteral("control_kl_delta"), 0.44},
                     {QStringLiteral("causal_ratio"), 3.95},
                     {QStringLiteral("causal_clears_control"), true},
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
        grab(QStringLiteral("15_qwen4_loom.png"));

        // 9. Keyboard Shortcuts (?) overlay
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

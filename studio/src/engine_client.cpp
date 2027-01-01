#include "engine_client.h"

#include <QByteArray>
#include <QClipboard>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkRequest>
#include <QUrl>
#include <QUrlQuery>

#include <algorithm>
#include <cmath>
#include <cstring>

EngineClient::EngineClient(QObject *parent) : QObject(parent) {
    initDefaultModelStubs();

    connect(&m_pollTimer, &QTimer::timeout, this, [this] {
        pollStatus();
        pollLiveSnapshot();
        ++m_pollTick;
        if (m_pollTick % 2 == 0) {
            pollHardware();
            pollSetupJobs();
            pollSpaceJobs();
            pollAutobraneJobs();
            pollXenobraneBuilds();
        }
        if (m_pollTick % 3 == 0) {
            pollLogs();
        }
        if (m_pollTick % 6 == 0) {
            pollXenobraneBundles();
        }
    });

    m_flightPollTimer.setInterval(320);
    connect(&m_flightPollTimer, &QTimer::timeout, this, &EngineClient::pollActiveFlightJob);

    // Coalesce high-speed SSE chat token updates to ~30 Hz so QML TextEdit never re-layouts at 180+ Hz!
    m_chatFlushTimer.setSingleShot(true);
    m_chatFlushTimer.setInterval(33);
    connect(&m_chatFlushTimer, &QTimer::timeout, this, [this] {
        if (m_chatDirty) {
            m_chatDirty = false;
            emit chatChanged();
        }
    });
}

EngineClient::~EngineClient() {
    abortChat();
}

void EngineClient::initDefaultModelStubs() {
    struct Stub {
        const char *id;
        const char *family;
        const char *displayName;
        const char *modelId;
        const char *hfRepo;
        int legacyPort;
        int numLayers;
        int hiddenDim;
    };
    static constexpr Stub kStubs[] = {
        {"qwen4", "qwen4", "Qwen 4", "Qwen4-35B-A3B-NVFP4-Abliterated", "", 8014, 40, 2048},
        {"nemochonk", "nemochonk", "Mistral NemoChonk", "mistralai/NemoChonk-Nano-95B-A7B-Preview", "", 8017, 48, 4096},
        {"deepseek", "deepseek_v4", "DeepSeek-V4.1", "deepseek-v4.1-flash", "", 8015, 60, 5120},
        {"muse", "muse_glimmer", "Meta Muse Glimmer 1.5", "Muse-Glimmer-1.5-30B-INT4", "", 8018, 52, 6656},
        {"inkling", "inkling", "Inkling-2", "inkling-2-mini-abliterated", "", 8013, 32, 3072},
        {"choir", "choir", "Choir Toroid", "choir-toroid-520m", "", 8011, 32, 1024},
        {"cascade", "nemotron_cascade", "NVIDIA Nemotron Cascade 3",
         "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
         "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", 8019, 52, 2688},
        {"daughter", "daughter", "Daughter (EIM-1)",
         "Sauers/daughter-eim1", "Sauers/daughter-eim1", 8020, 2, 128},
    };
    for (const auto &s : kStubs) {
        QVariantMap m;
        m.insert(QStringLiteral("id"), QString::fromUtf8(s.id));
        m.insert(QStringLiteral("family"), QString::fromUtf8(s.family));
        m.insert(QStringLiteral("display_name"), QString::fromUtf8(s.displayName));
        m.insert(QStringLiteral("model_id"), QString::fromUtf8(s.modelId));
        m.insert(QStringLiteral("hf_repo_id"), QString::fromUtf8(s.hfRepo));
        m.insert(QStringLiteral("legacy_port"), s.legacyPort);
        m.insert(QStringLiteral("num_layers"), s.numLayers);
        m.insert(QStringLiteral("hidden_dim"), s.hiddenDim);
        m.insert(QStringLiteral("armed_sculpt_locks"), 0);
        m.insert(QStringLiteral("files_present"), false);
        m.insert(QStringLiteral("expert_pack_present"), false);
        m.insert(QStringLiteral("compiled"), false);
        QVariantMap tel;
        tel.insert(QStringLiteral("loaded"), false);
        tel.insert(QStringLiteral("busy"), false);
        tel.insert(QStringLiteral("state"), QStringLiteral("offline"));
        m.insert(QStringLiteral("telemetry"), tel);
        m_backends.insert(QString::fromUtf8(s.id), m);
    }

    // Initialize clean default Choir state so the Choir pages render without undefined bindings.
    QVariantList hear;
    QVariantList voff;
    QVariantList pres;
    QVariantList mix;
    for (int r = 0; r < 5; ++r) {
        QVariantList row;
        for (int c = 0; c < 5; ++c)
            row.append(r == c ? 0.0 : 1.0);
        hear.append(QVariant(row));
        voff.append(0);
        pres.append(1);
        mix.append(0.2);
    }
    m_choirState.insert(QStringLiteral("strand_k"), 5);
    m_choirState.insert(QStringLiteral("strand_hear"), hear);
    m_choirState.insert(QStringLiteral("value_off"), voff);
    m_choirState.insert(QStringLiteral("present"), pres);
    m_choirState.insert(QStringLiteral("mix"), mix);
    m_choirState.insert(QStringLiteral("strand_cut"), false);
    m_choirState.insert(QStringLiteral("strand_delta_off"), false);
    m_choirState.insert(QStringLiteral("loop_passes"), 6);
    m_choirState.insert(QStringLiteral("v7"), 0.0);
    m_choirState.insert(QStringLiteral("vrep"), 0.0);
    m_choirState.insert(QStringLiteral("vmargin"), 0.0);
    m_choirState.insert(QStringLiteral("veos"), 0.0);
}

void EngineClient::setApiBaseUrl(const QString &url) {
    QString trimmed = url.trimmed();
    while (trimmed.endsWith(QLatin1Char('/')))
        trimmed.chop(1);
    if (trimmed.isEmpty())
        trimmed = QStringLiteral("http://127.0.0.1:8010");
    if (trimmed == m_apiBaseUrl)
        return;
    m_apiBaseUrl = trimmed;
    emit apiBaseUrlChanged();
    refreshAll();
}

void EngineClient::setTapSocketPath(const QString &path) {
    if (path == m_tapSocketPath)
        return;
    m_tapSocketPath = path;
    emit tapSocketPathChanged();
}

QNetworkRequest EngineClient::makeJsonRequest(const QString &path) const {
    QNetworkRequest req(QUrl(m_apiBaseUrl + path));
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setTransferTimeout(15000);
    return req;
}

void EngineClient::startPolling(int intervalMs) {
    m_pollTimer.setInterval(std::max(500, intervalMs));
    m_pollTimer.start();
    refreshAll();
}

void EngineClient::stopPolling() {
    m_pollTimer.stop();
}

void EngineClient::refreshAll() {
    pollStatus();
    pollHardware();
    pollLiveSnapshot();
    pollLogs();
    pollSetupJobs();
    pollSpaceJobs();
    pollXenobraneBundles();
    pollXenobraneBuilds();
}

void EngineClient::pollStatus() {
    if (m_statusInFlight)
        return;
    m_statusInFlight = true;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/status"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_statusInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            if (m_connected || m_lastError.isEmpty()) {
                m_connected = false;
                m_lastError = reply->errorString();
                emit statusChanged();
            }
            return;
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (!doc.isObject())
            return;
        const QJsonObject obj = doc.object();
        if (obj.value(QStringLiteral("engine")).toString() != QLatin1String("autobrane")) {
            const bool changed = m_connected || m_lastError.isEmpty();
            m_connected = false;
            m_lastError = tr("Non-Autobrane service detected on %1 (stop legacy vram-swap-proxy.service and start autobrane-serve.service)").arg(m_apiBaseUrl);
            if (changed) {
                emit toast(m_lastError, true);
                emit statusChanged();
            }
            return;
        }
        m_connected = true;
        m_lastError.clear();
        if (m_serverBusy) {
            m_serverBusy = false;
            emit serverControlChanged();
        }
        ingestStatusJson(obj);
        if (!m_pendingLoadAfterStart.isEmpty()) {
            const QString target = m_pendingLoadAfterStart;
            m_pendingLoadAfterStart.clear();
            swapModel(target);
        }
    });
}

void EngineClient::pollHardware() {
    if (m_hwInFlight)
        return;
    m_hwInFlight = true;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/hardware"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_hwInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestHardwareJson(doc.object());
    });
}

void EngineClient::pollLogs() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/logs"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestLogsJson(doc.object());
    });
}

void EngineClient::pollLiveSnapshot() {
    if (m_liveInFlight)
        return;
    m_liveInFlight = true;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/live/snapshot"));
    req.setTransferTimeout(3500);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_liveInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestLiveSnapshotJson(doc.object());
    });
}

void EngineClient::pollSetupJobs() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/setup/jobs"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestSetupJobsJson(doc.object());
    });
}

void EngineClient::pollXenobraneBundles() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/bundles"));
    req.setTransferTimeout(5000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestBundlesJson(doc.object());
    });
}

void EngineClient::pollXenobraneBuilds() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/builds"));
    req.setTransferTimeout(5000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestBuildJobsJson(doc.object());
    });
}

void EngineClient::ingestStatusJson(const QJsonObject &obj) {
    const QString prevActive = m_activeModel;
    m_activeModel = obj.value(QStringLiteral("active_model")).toString();
    m_swapping = obj.value(QStringLiteral("swapping")).toBool();
    m_activeOperation = obj.value(QStringLiteral("active_operation")).toString();
    const QString srvTapSock = obj.value(QStringLiteral("tap_socket")).toString();
    if (!srvTapSock.isEmpty() && srvTapSock != m_tapSocketPath) {
        setTapSocketPath(srvTapSock);
    }
    m_tapRecordedPackets = obj.value(QStringLiteral("tap_recorded_packets")).toInt(0);
    m_tapRecordedModel = obj.value(QStringLiteral("tap_recorded_model")).toString();
    if (obj.contains(QStringLiteral("last_swap")) && obj.value(QStringLiteral("last_swap")).isObject())
        m_lastSwap = obj.value(QStringLiteral("last_swap")).toObject().toVariantMap();
    if (obj.contains(QStringLiteral("last_watcher_event")) &&
        obj.value(QStringLiteral("last_watcher_event")).isObject())
        m_lastWatcherEvent = obj.value(QStringLiteral("last_watcher_event")).toObject().toVariantMap();

    if (obj.contains(QStringLiteral("hardware")) && obj.value(QStringLiteral("hardware")).isObject())
        ingestHardwareJson(obj.value(QStringLiteral("hardware")).toObject());

    if (obj.contains(QStringLiteral("backends")) && obj.value(QStringLiteral("backends")).isObject()) {
        const QJsonObject bks = obj.value(QStringLiteral("backends")).toObject();
        for (auto it = bks.begin(); it != bks.end(); ++it) {
            if (it.value().isObject())
                m_backends.insert(it.key(), it.value().toObject().toVariantMap());
        }
    }
    bool cfgChanged = false;
    if (obj.contains(QStringLiteral("server_config")) &&
        obj.value(QStringLiteral("server_config")).isObject()) {
        const QJsonObject sc = obj.value(QStringLiteral("server_config")).toObject();
        const bool al = sc.value(QStringLiteral("auto_load")).toBool(m_autoLoad);
        const bool su = sc.value(QStringLiteral("start_unloaded")).toBool(m_startUnloaded);
        if (al != m_autoLoad) { m_autoLoad = al; cfgChanged = true; }
        if (su != m_startUnloaded) { m_startUnloaded = su; cfgChanged = true; }
    }
    if (obj.contains(QStringLiteral("auto_think")) &&
        obj.value(QStringLiteral("auto_think")).isObject()) {
        const QJsonObject at = obj.value(QStringLiteral("auto_think")).toObject();
        const bool en = at.value(QStringLiteral("enabled")).toBool(m_autoThink);
        const QVariantMap vm = at.toVariantMap();
        if (en != m_autoThink || vm != m_autoThinkConfig) {
            m_autoThink = en;
            m_autoThinkConfig = vm;
            cfgChanged = true;
        }
    }
    if (obj.contains(QStringLiteral("last_auto_think")) &&
        obj.value(QStringLiteral("last_auto_think")).isObject()) {
        const QVariantMap lat = obj.value(QStringLiteral("last_auto_think")).toObject().toVariantMap();
        if (lat != m_lastAutoThink) {
            m_lastAutoThink = lat;
            cfgChanged = true;
        }
    }
    if (m_dynTempInFlight == 0 && obj.contains(QStringLiteral("dyn_temp")) &&
        obj.value(QStringLiteral("dyn_temp")).isObject()) {
        const QJsonObject dt = obj.value(QStringLiteral("dyn_temp")).toObject();
        const bool en = dt.value(QStringLiteral("enabled")).toBool(m_dynTemp);
        const QVariantMap vm = dt.toVariantMap();
        if (en != m_dynTemp || vm != m_dynTempConfig) {
            m_dynTemp = en;
            m_dynTempConfig = vm;
            cfgChanged = true;
        }
    }
    if (cfgChanged)
        emit serverConfigChanged();
    emit statusChanged();

    // Auto-refresh Choir state whenever Choir becomes active or is loaded without synced strand_k/aliases.
    const bool choirLoaded = isModelLoaded(QStringLiteral("choir"));
    if (choirLoaded && !m_choirStateInFlight &&
        (prevActive != QStringLiteral("choir") || m_choirState.value(QStringLiteral("strand_k")).toInt(0) <= 0)) {
        fetchChoirState();
        fetchChoirCheckpoints();
    }
}

void EngineClient::ingestHardwareJson(const QJsonObject &obj) {
    m_gpus.clear();
    m_primaryGpuName.clear();
    m_primaryVramTotalMb = 0.0;
    m_primaryVramFreeMb = 0.0;
    m_primaryVramUsedMb = 0.0;
    m_hasSidecarGpu = obj.value(QStringLiteral("has_sidecar_gpu")).toBool(false);
    m_sidecarGpuName.clear();
    m_sidecarVramTotalMb = 0.0;
    m_sidecarVramFreeMb = 0.0;
    m_sidecarVramUsedMb = 0.0;

    m_hostRamTotalMb = obj.value(QStringLiteral("host_ram_total_mb")).toDouble(0.0);
    m_hostRamAvailMb = obj.value(QStringLiteral("host_ram_avail_mb")).toDouble(0.0);
    m_hostRamUsedMb = std::max(0.0, m_hostRamTotalMb - m_hostRamAvailMb);
    m_cpuThreads = obj.value(QStringLiteral("cpu_threads")).toInt(0);

    const QJsonArray arr = obj.value(QStringLiteral("gpus")).toArray();
    for (const auto &v : arr) {
        if (!v.isObject())
            continue;
        const QJsonObject g = v.toObject();
        QVariantMap gm = g.toVariantMap();
        const double total = g.value(QStringLiteral("total_vram_mb")).toDouble(0.0);
        const double free = g.value(QStringLiteral("free_vram_mb")).toDouble(0.0);
        const double used = std::max(0.0, total - free);
        gm.insert(QStringLiteral("used_vram_mb"), used);
        m_gpus.append(gm);

        if (g.value(QStringLiteral("is_primary")).toBool(false) || m_primaryGpuName.isEmpty()) {
            m_primaryGpuName = g.value(QStringLiteral("name")).toString();
            m_primaryVramTotalMb = total;
            m_primaryVramFreeMb = free;
            m_primaryVramUsedMb = used;
        }
        if (g.value(QStringLiteral("is_sidecar")).toBool(false)) {
            m_hasSidecarGpu = true;
            m_sidecarGpuName = g.value(QStringLiteral("name")).toString();
            m_sidecarVramTotalMb = total;
            m_sidecarVramFreeMb = free;
            m_sidecarVramUsedMb = used;
        }
    }
    emit hardwareChanged();
}

void EngineClient::ingestLogsJson(const QJsonObject &obj) {
    QStringList next;
    for (const auto &v : obj.value(QStringLiteral("logs")).toArray())
        next.append(v.toString());
    if (next != m_logs) {
        m_logs = std::move(next);
        emit logsChanged();
    }
}

void EngineClient::ingestLiveSnapshotJson(const QJsonObject &obj) {
    const quint64 ver = static_cast<quint64>(obj.value(QStringLiteral("version")).toDouble(0.0));
    const int rid = obj.value(QStringLiteral("run_id")).toInt(0);
    if (ver > 0 && ver == m_liveVersion && rid == m_liveRunId)
        return;
    m_liveVersion = ver;
    m_liveRunId = rid;
    m_liveEndpoint = obj.value(QStringLiteral("endpoint")).toString();
    m_liveModelKey = obj.value(QStringLiteral("model_key")).toString();
    m_liveModelId = obj.value(QStringLiteral("model_id")).toString();
    if (m_liveModelKey.isEmpty())
        m_liveModelKey = m_liveModelId;
    m_livePromptPreview = obj.value(QStringLiteral("prompt_preview")).toString();
    m_liveReasoning = obj.value(QStringLiteral("reasoning")).toString();
    m_liveContent = obj.value(QStringLiteral("content")).toString();
    m_liveGeneratedTokens = obj.value(QStringLiteral("generated_tokens")).toInt(0);
    m_liveDecodeTps = obj.value(QStringLiteral("decode_tps")).toDouble(0.0);
    m_liveFinished = obj.value(QStringLiteral("finished")).toBool(true);
    m_liveMeanPpl = obj.value(QStringLiteral("mean_ppl")).toDouble(0.0);
    m_liveMaxPpl = obj.value(QStringLiteral("max_ppl")).toDouble(0.0);
    m_liveLastPpl = obj.value(QStringLiteral("last_ppl")).toDouble(0.0);

    QVariantList nextPpls;
    const QJsonArray arr = obj.value(QStringLiteral("token_ppls")).toArray();
    nextPpls.reserve(arr.size());
    for (const auto &v : arr) {
        if (v.isObject())
            nextPpls.append(v.toObject().toVariantMap());
    }
    m_liveTokenPpls = std::move(nextPpls);
    emit liveSnapshotChanged();
}

void EngineClient::ingestSetupJobsJson(const QJsonObject &obj) {
    QVariantList next;
    for (const auto &v : obj.value(QStringLiteral("jobs")).toArray())
        next.append(v.toObject().toVariantMap());
    m_setupJobs = std::move(next);
    emit setupJobsChanged();
}

void EngineClient::ingestBundlesJson(const QJsonObject &obj) {
    QVariantList next;
    for (const auto &v : obj.value(QStringLiteral("bundles")).toArray())
        next.append(v.toObject().toVariantMap());
    m_xenoBundles = std::move(next);
    emit xenoChanged();
}

void EngineClient::ingestBuildJobsJson(const QJsonObject &obj) {
    QVariantList next;
    for (const auto &v : obj.value(QStringLiteral("jobs")).toArray())
        next.append(v.toObject().toVariantMap());
    m_xenoBuildJobs = std::move(next);
    emit xenoChanged();
}

void EngineClient::ingestChoirStateJson(const QJsonObject &obj) {
    QVariantMap next = obj.toVariantMap();
    for (auto it = next.constBegin(); it != next.constEnd(); ++it)
        m_choirState.insert(it.key(), it.value());
    // Flatten nested `control` object so QML reads present, mix, strand_hear, value_off, strand_cut, EGV directly.
    if (next.contains(QStringLiteral("control")) &&
        next.value(QStringLiteral("control")).canConvert<QVariantMap>()) {
        const QVariantMap ctrl = next.value(QStringLiteral("control")).toMap();
        for (auto it = ctrl.constBegin(); it != ctrl.constEnd(); ++it)
            m_choirState.insert(it.key(), it.value());
    }
    if (next.contains(QStringLiteral("link_mass")) &&
        next.value(QStringLiteral("link_mass")).canConvert<QVariantMap>()) {
        const QVariantMap lm = next.value(QStringLiteral("link_mass")).toMap();
        if (!lm.isEmpty()) m_choirLinkMass = lm;
    } else if (next.contains(QStringLiteral("last_link_mass")) &&
               next.value(QStringLiteral("last_link_mass")).canConvert<QVariantMap>()) {
        const QVariantMap lm = next.value(QStringLiteral("last_link_mass")).toMap();
        if (!lm.isEmpty()) m_choirLinkMass = lm;
    }
    emit choirChanged();
}

QVariantMap EngineClient::modelInfo(const QString &modelId) const {
    return m_backends.value(modelId).toMap();
}

int EngineClient::armedPinCount(const QString &modelId) const {
    return m_backends.value(modelId).toMap().value(QStringLiteral("armed_sculpt_locks")).toInt(0);
}

bool EngineClient::isModelLoaded(const QString &modelId) const {
    if (!m_activeModel.isEmpty() && m_activeModel == modelId)
        return true;
    return m_backends.value(modelId)
        .toMap()
        .value(QStringLiteral("telemetry"))
        .toMap()
        .value(QStringLiteral("loaded"), false)
        .toBool();
}

QString EngineClient::autobranePackPath(const QString &modelId) const {
    return m_backends.value(modelId).toMap().value(QStringLiteral("autobrane_pack_path")).toString();
}

QString EngineClient::spacePackPath(const QString &modelId) const {
    return m_backends.value(modelId).toMap().value(QStringLiteral("space_pack_path")).toString();
}

QVariantList EngineClient::legacyPortTable() const {
    static const QStringList kOrder = {QStringLiteral("qwen4"),     QStringLiteral("nemochonk"),
                                       QStringLiteral("deepseek"),  QStringLiteral("muse"),
                                       QStringLiteral("inkling"),   QStringLiteral("choir"),
                                       QStringLiteral("cascade"),   QStringLiteral("daughter")};
    QVariantList rows;
    for (const QString &id : kOrder) {
        const QVariantMap info = m_backends.value(id).toMap();
        if (info.isEmpty())
            continue;
        QVariantMap row;
        row.insert(QStringLiteral("id"), id);
        row.insert(QStringLiteral("display_name"), info.value(QStringLiteral("display_name")));
        row.insert(QStringLiteral("model_id"), info.value(QStringLiteral("model_id")));
        row.insert(QStringLiteral("legacy_port"), info.value(QStringLiteral("legacy_port")));
        row.insert(QStringLiteral("loaded"), isModelLoaded(id));
        row.insert(QStringLiteral("files_present"), info.value(QStringLiteral("files_present")));
        rows.append(row);
    }
    return rows;
}

void EngineClient::loadModel(const QString &modelId) {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/load"));
    req.setTransferTimeout(300000);
    QJsonObject body{{QStringLiteral("model"), modelId}};
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(true)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Load %1 failed: %2").arg(modelId, err), true);
        } else {
            emit toast(tr("Loaded %1").arg(modelId), false);
        }
        pollStatus();
        pollHardware();
    });
}

void EngineClient::swapModel(const QString &modelId) {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/swap/") + modelId);
    req.setTransferTimeout(300000);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(true)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Swap to %1 failed: %2").arg(modelId, err), true);
        } else {
            emit toast(tr("Swapped active VRAM -> %1").arg(modelId), false);
        }
        pollStatus();
        pollHardware();
    });
}

void EngineClient::unloadAll() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/unload"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Unload failed: %1").arg(reply->errorString()), true);
        } else {
            emit toast(tr("Unloaded all models (0 B GPU VRAM)"), false);
        }
        pollStatus();
        pollHardware();
    });
}

void EngineClient::toggleModelLoaded(const QString &modelId) {
    if (modelId.isEmpty())
        return;
    if (isModelLoaded(modelId)) {
        unloadAll();
    } else {
        swapModel(modelId);
    }
}

void EngineClient::setStartUnloaded(bool v) {
    if (m_startUnloaded == v)
        return;
    m_startUnloaded = v;
    emit serverConfigChanged();
    if (m_connected) {
        QJsonObject body{{QStringLiteral("start_unloaded"), m_startUnloaded}};
        QNetworkReply *reply = m_net.post(makeJsonRequest(QStringLiteral("/v1/server/config")),
                                          QJsonDocument(body).toJson(QJsonDocument::Compact));
        connect(reply, &QNetworkReply::finished, reply, &QObject::deleteLater);
    }
}

void EngineClient::setAutoLoad(bool v) {
    if (m_autoLoad == v)
        return;
    m_autoLoad = v;
    emit serverConfigChanged();
    if (!m_connected)
        return;
    QJsonObject body{{QStringLiteral("auto_load"), m_autoLoad}};
    QNetworkReply *reply = m_net.post(makeJsonRequest(QStringLiteral("/v1/server/config")),
                                      QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            emit toast(m_autoLoad ? tr("API Auto-Load ON (loads model on demand)")
                                  : tr("API Auto-Load OFF (returns 503 while unloaded)"),
                       false);
            pollStatus();
        }
    });
}

void EngineClient::setAutoThink(bool v) {
    if (m_autoThink == v)
        return;
    m_autoThink = v;
    emit serverConfigChanged();
    if (!m_connected)
        return;
    QJsonObject body{{QStringLiteral("enabled"), m_autoThink}};
    QNetworkReply *reply = m_net.post(makeJsonRequest(QStringLiteral("/v1/auto_think")),
                                      QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject()) {
            m_autoThinkConfig = doc.object().toVariantMap();
            emit serverConfigChanged();
            emit toast(m_autoThink
                           ? tr("Decision Auto-Think ON (0-token budget router active)")
                           : tr("Decision Auto-Think OFF"),
                       false);
        }
    });
}

void EngineClient::setDynTemp(bool v) {
    if (m_dynTemp == v)
        return;
    m_dynTemp = v;
    m_dynTempConfig.insert(QStringLiteral("enabled"), m_dynTemp);
    emit serverConfigChanged();
    if (!m_connected)
        return;
    const quint64 seq = ++m_dynTempReqSeq;
    ++m_dynTempInFlight;
    QJsonObject body{{QStringLiteral("enabled"), m_dynTemp}};
    QNetworkReply *reply = m_net.post(makeJsonRequest(QStringLiteral("/v1/dyn_temp")),
                                      QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, seq] {
        reply->deleteLater();
        m_dynTempInFlight = std::max(0, m_dynTempInFlight - 1);
        if (seq != m_dynTempReqSeq)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject()) {
            const QJsonObject obj = doc.object();
            m_dynTemp = obj.value(QStringLiteral("enabled")).toBool(m_dynTemp);
            m_dynTempConfig = obj.toVariantMap();
            emit serverConfigChanged();
            emit toast(m_dynTemp
                           ? tr("Dynamic Temperature ON (overriding API temperature settings)")
                           : tr("Dynamic Temperature OFF (API requests control temperature)"),
                       false);
        }
    });
}

bool EngineClient::hasSystemdUserUnit() const {
    const QStringList candidates = {
        QDir::homePath() + QStringLiteral("/.config/systemd/user/autobrane-serve.service"),
        QStringLiteral("/etc/systemd/user/autobrane-serve.service"),
        QStringLiteral("/usr/lib/systemd/user/autobrane-serve.service"),
    };
    for (const QString &unitPath : candidates) {
        if (QFileInfo::exists(unitPath)) return true;
    }
    return false;
}

QString EngineClient::findServeBinary() const {
    const QStringList candidates = {
        QDir::homePath() + QStringLiteral("/.local/bin/autobrane-serve"),
        QCoreApplication::applicationDirPath() + QStringLiteral("/autobrane-serve"),
        QCoreApplication::applicationDirPath() + QStringLiteral("/../../build/apps/serve/autobrane-serve"),
        QCoreApplication::applicationDirPath() + QStringLiteral("/../../build-sm120a/apps/serve/autobrane-serve"),
        QCoreApplication::applicationDirPath() + QStringLiteral("/../../build/release/autobrane-serve"),
        QStringLiteral("/usr/local/bin/autobrane-serve"),
        QStringLiteral("/usr/bin/autobrane-serve"),
    };
    for (const QString &p : candidates) {
        if (QFileInfo::exists(p) && QFileInfo(p).isExecutable())
            return p;
    }
    return QStringLiteral("autobrane-serve");
}

void EngineClient::scheduleStartupPollBurst() {
    for (int ms : {250, 650, 1200, 2000, 3200, 4800}) {
        QTimer::singleShot(ms, this, [this] {
            pollStatus();
            pollHardware();
        });
    }
    QTimer::singleShot(5500, this, [this] {
        if (m_serverBusy) {
            m_serverBusy = false;
            emit serverControlChanged();
        }
    });
}

void EngineClient::startServer(const QString &optionalModelToLoad) {
    if (m_serverBusy)
        return;
    const bool loadAfter = !m_startUnloaded && !optionalModelToLoad.isEmpty();
    m_pendingLoadAfterStart = loadAfter ? optionalModelToLoad : QString();

    if (m_connected) {
        if (loadAfter)
            swapModel(optionalModelToLoad);
        else
            emit toast(tr("Autobrane server is already online on %1").arg(m_apiBaseUrl), false);
        return;
    }

    m_serverBusy = true;
    emit serverControlChanged();

    if (hasSystemdUserUnit()) {
        auto *proc = new QProcess(this);
        auto done = std::make_shared<bool>(false);
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [this, proc, loadAfter, done](int code, QProcess::ExitStatus) {
                    if (*done) return;
                    *done = true;
                    const QString stderrText = QString::fromUtf8(proc->readAllStandardError()).trimmed();
                    proc->deleteLater();
                    if (code != 0) {
                        m_serverBusy = false;
                        m_pendingLoadAfterStart.clear();
                        emit serverControlChanged();
                        emit toast(tr("Failed to start autobrane-serve: %1").arg(stderrText), true);
                        return;
                    }
                    emit toast(loadAfter
                                   ? tr("Starting Autobrane server & loading model…")
                                   : tr("Autobrane server started unloaded (0 B GPU VRAM)"),
                               false);
                    scheduleStartupPollBurst();
                });
        connect(proc, &QProcess::errorOccurred, this,
                [this, proc, done](QProcess::ProcessError err) {
                    if (err != QProcess::FailedToStart || *done) return;
                    *done = true;
                    proc->deleteLater();
                    m_serverBusy = false;
                    m_pendingLoadAfterStart.clear();
                    emit serverControlChanged();
                    emit toast(tr("Failed to launch systemctl"), true);
                });
        proc->start(QStringLiteral("systemctl"),
                    {QStringLiteral("--user"), QStringLiteral("start"),
                     QStringLiteral("autobrane-serve.service")});
    } else {
        const QString bin = findServeBinary();
        QStringList args;
        args << QStringLiteral("--start-unloaded");
        args << (m_autoLoad ? QStringLiteral("--auto-load") : QStringLiteral("--no-auto-load"));
        args << (m_autoThink ? QStringLiteral("--auto-think") : QStringLiteral("--no-auto-think"));
        const bool ok = QProcess::startDetached(bin, args);
        if (!ok) {
            m_serverBusy = false;
            m_pendingLoadAfterStart.clear();
            emit serverControlChanged();
            emit toast(tr("Could not launch %1").arg(bin), true);
            return;
        }
        emit toast(tr("Autobrane server started unloaded (0 B GPU VRAM)"), false);
        scheduleStartupPollBurst();
    }
}

void EngineClient::startServerUnloaded() {
    if (m_connected) {
        if (!m_activeModel.isEmpty()) {
            unloadAll();
        } else {
            emit toast(tr("Server already online in unloaded standby (0 B GPU VRAM)"), false);
        }
        return;
    }
    m_startUnloaded = true;
    emit serverConfigChanged();
    startServer(QString());
}

void EngineClient::stopServer() {
    if (m_serverBusy)
        return;
    m_serverBusy = true;
    m_pendingLoadAfterStart.clear();
    emit serverControlChanged();

    if (hasSystemdUserUnit()) {
        auto *proc = new QProcess(this);
        auto done = std::make_shared<bool>(false);
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [this, proc, done](int code, QProcess::ExitStatus) {
                    if (*done) return;
                    *done = true;
                    const QString err = QString::fromUtf8(proc->readAllStandardError()).trimmed();
                    proc->deleteLater();
                    m_serverBusy = false;
                    emit serverControlChanged();
                    if (code != 0) {
                        emit toast(tr("Stop server failed: %1").arg(err), true);
                    } else {
                        m_connected = false;
                        m_activeModel.clear();
                        emit statusChanged();
                        emit toast(tr("Autobrane server stopped (0 B GPU VRAM)"), false);
                    }
                    QTimer::singleShot(400, this, &EngineClient::pollStatus);
                });
        connect(proc, &QProcess::errorOccurred, this,
                [this, proc, done](QProcess::ProcessError err) {
                    if (err != QProcess::FailedToStart || *done) return;
                    *done = true;
                    proc->deleteLater();
                    m_serverBusy = false;
                    emit serverControlChanged();
                    emit toast(tr("Failed to launch systemctl"), true);
                });
        proc->start(QStringLiteral("systemctl"),
                    {QStringLiteral("--user"), QStringLiteral("stop"),
                     QStringLiteral("autobrane-serve.service")});
    } else {
        auto *proc = new QProcess(this);
        auto done = std::make_shared<bool>(false);
        auto finishStop = [this, proc, done]() {
            if (*done) return;
            *done = true;
            proc->deleteLater();
            m_serverBusy = false;
            m_connected = false;
            m_activeModel.clear();
            emit serverControlChanged();
            emit statusChanged();
            emit toast(tr("Autobrane server stopped"), false);
        };
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [finishStop](int, QProcess::ExitStatus) { finishStop(); });
        connect(proc, &QProcess::errorOccurred, this,
                [finishStop](QProcess::ProcessError err) {
                    if (err == QProcess::FailedToStart) finishStop();
                });
        proc->start(QStringLiteral("pkill"), {QStringLiteral("-TERM"), QStringLiteral("autobrane-serve")});
    }
}

void EngineClient::restartServer(const QString &optionalModelToLoad) {
    if (m_serverBusy)
        return;
    const bool loadAfter = !m_startUnloaded && !optionalModelToLoad.isEmpty();
    m_pendingLoadAfterStart = loadAfter ? optionalModelToLoad : QString();
    m_serverBusy = true;
    emit serverControlChanged();

    if (hasSystemdUserUnit()) {
        auto *proc = new QProcess(this);
        auto done = std::make_shared<bool>(false);
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [this, proc, done](int code, QProcess::ExitStatus) {
                    if (*done) return;
                    *done = true;
                    const QString err = QString::fromUtf8(proc->readAllStandardError()).trimmed();
                    proc->deleteLater();
                    if (code != 0) {
                        m_serverBusy = false;
                        m_pendingLoadAfterStart.clear();
                        emit serverControlChanged();
                        emit toast(tr("Restart failed: %1").arg(err), true);
                        return;
                    }
                    emit toast(tr("Restarting Autobrane server (unloaded standby)…"), false);
                    scheduleStartupPollBurst();
                });
        connect(proc, &QProcess::errorOccurred, this,
                [this, proc, done](QProcess::ProcessError err) {
                    if (err != QProcess::FailedToStart || *done) return;
                    *done = true;
                    proc->deleteLater();
                    m_serverBusy = false;
                    m_pendingLoadAfterStart.clear();
                    emit serverControlChanged();
                    emit toast(tr("Failed to launch systemctl"), true);
                });
        proc->start(QStringLiteral("systemctl"),
                    {QStringLiteral("--user"), QStringLiteral("restart"),
                     QStringLiteral("autobrane-serve.service")});
    } else {
        auto *proc = new QProcess(this);
        auto done = std::make_shared<bool>(false);
        auto finishStopThenStart = [this, proc, done, optionalModelToLoad]() {
            if (*done) return;
            *done = true;
            proc->deleteLater();
            m_connected = false;
            m_activeModel.clear();
            emit statusChanged();
            QTimer::singleShot(700, this, [this, optionalModelToLoad] {
                m_serverBusy = false;
                emit serverControlChanged();
                startServer(optionalModelToLoad);
            });
        };
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                [finishStopThenStart](int, QProcess::ExitStatus) { finishStopThenStart(); });
        connect(proc, &QProcess::errorOccurred, this,
                [finishStopThenStart](QProcess::ProcessError err) {
                    if (err == QProcess::FailedToStart) finishStopThenStart();
                });
        proc->start(QStringLiteral("pkill"), {QStringLiteral("-TERM"), QStringLiteral("autobrane-serve")});
    }
}

void EngineClient::toggleServer(const QString &activeModelId) {
    if (m_connected)
        stopServer();
    else
        startServer(m_startUnloaded ? QString() : activeModelId);
}

void EngineClient::copyToClipboard(const QString &text, const QString &label) {
    if (QClipboard *cb = QGuiApplication::clipboard()) {
        cb->setText(text);
        emit toast(label.isEmpty() ? tr("Copied to clipboard") : tr("Copied %1").arg(label), false);
    }
}

void EngineClient::clearDecisionResult() {
    m_decisionResult.clear();
    emit decisionChanged();
}

void EngineClient::runDecisionProbe(const QString &modelId, const QString &inputText,
                                    const QVariantList &questions, const QString &debias,
                                    double temperature, bool returnLogits) {
    runDecisionBatch(modelId, inputText, questions, debias, temperature, true, true, QString());
    Q_UNUSED(returnLogits);
}

void EngineClient::runDecisionBatch(const QString &modelId, const QString &inputText,
                                    const QVariantList &questions, const QString &debias,
                                    double temperature, bool poolVariants, bool reusePrefix,
                                    const QString &systemPrompt) {
    if (m_decisionBusy)
        return;
    m_decisionBusy = true;
    emit decisionChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("input"), inputText);
    if (!systemPrompt.trimmed().isEmpty())
        body.insert(QStringLiteral("system"), systemPrompt.trimmed());
    body.insert(QStringLiteral("questions"), QJsonArray::fromVariantList(questions));
    body.insert(QStringLiteral("debias"), debias);
    body.insert(QStringLiteral("temperature"), std::max(0.05, temperature));
    body.insert(QStringLiteral("return_logits"), true);
    body.insert(QStringLiteral("reuse_prefix"), reusePrefix);
    body.insert(QStringLiteral("pool_variants"), poolVariants);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/decisions"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        m_decisionBusy = false;
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError ||
            !obj.value(QStringLiteral("ok")).toBool(obj.contains(QStringLiteral("results")))) {
            QString err = reply->errorString();
            if (obj.contains(QStringLiteral("error"))) {
                if (obj.value(QStringLiteral("error")).isObject())
                    err = obj.value(QStringLiteral("error")).toObject().value(QStringLiteral("message")).toString(err);
                else
                    err = obj.value(QStringLiteral("error")).toString(err);
            }
            emit toast(tr("Decision batch failed: %1").arg(err), true);
            emit decisionChanged();
            return;
        }
        m_decisionResult = obj.toVariantMap();
        emit decisionChanged();
        emit decisionReady(modelId, m_decisionResult);
        pollStatus();
    });
}

void EngineClient::clearDecisionPmiCache() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/decisions/clear_cache"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Failed to clear PMI cache: %1").arg(reply->errorString()), true);
            return;
        }
        emit toast(tr("Cleared server PMI null-context baseline cache"), false);
    });
}

void EngineClient::updateAutoThinkConfig(const QVariantMap &patch) {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/auto_think"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(patch)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            QString err = reply->errorString();
            if (obj.value(QStringLiteral("error")).isObject())
                err = obj.value(QStringLiteral("error")).toObject().value(QStringLiteral("message")).toString(err);
            emit toast(tr("Auto-Think update failed: %1").arg(err), true);
            return;
        }
        m_autoThink = obj.value(QStringLiteral("enabled")).toBool(m_autoThink);
        m_autoThinkConfig = obj.toVariantMap();
        emit serverConfigChanged();
        emit toast(tr("Updated Auto-Think router (enabled=%1, debias=%2)")
                       .arg(m_autoThink ? tr("ON") : tr("OFF"),
                            obj.value(QStringLiteral("debias")).toString(QStringLiteral("none")).toUpper()),
                   false);
    });
}

void EngineClient::updateDynTempConfig(const QVariantMap &patch, bool silent) {
    // Optimistically update local map so UI sliders stay responsive without waiting for HTTP round-trip
    for (auto it = patch.cbegin(); it != patch.cend(); ++it) {
        if (it.key() == QStringLiteral("enabled"))
            m_dynTemp = it.value().toBool();
        if (it.key() != QStringLiteral("reset"))
            m_dynTempConfig.insert(it.key(), it.value());
    }
    emit serverConfigChanged();
    if (!m_connected)
        return;
    const quint64 seq = ++m_dynTempReqSeq;
    ++m_dynTempInFlight;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/dyn_temp"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(patch)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, seq, silent] {
        reply->deleteLater();
        m_dynTempInFlight = std::max(0, m_dynTempInFlight - 1);
        if (seq != m_dynTempReqSeq)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            QString err = reply->errorString();
            if (obj.value(QStringLiteral("error")).isObject())
                err = obj.value(QStringLiteral("error")).toObject().value(QStringLiteral("message")).toString(err);
            emit toast(tr("Dynamic Temp update failed: %1").arg(err), true);
            return;
        }
        m_dynTemp = obj.value(QStringLiteral("enabled")).toBool(m_dynTemp);
        m_dynTempConfig = obj.toVariantMap();
        emit serverConfigChanged();
        if (!silent) {
            emit toast(tr("Dynamic Temp %1 (%2–%3 · think %4)")
                           .arg(m_dynTemp ? tr("ON") : tr("OFF"))
                           .arg(obj.value(QStringLiteral("dyn_temp_min")).toDouble(0.15), 0, 'f', 2)
                           .arg(obj.value(QStringLiteral("temperature")).toDouble(0.70), 0, 'f', 2)
                           .arg(obj.value(QStringLiteral("thinking_temperature")).toDouble(0.90), 0, 'f', 2),
                       false);
        }
    });
}

void EngineClient::probeAutoThink(const QString &modelId, const QString &prompt,
                                  const QVariantMap &overrides) {
    if (m_autoThinkProbeBusy || prompt.trimmed().isEmpty())
        return;
    m_autoThinkProbeBusy = true;
    emit decisionChanged();

    QJsonObject body = QJsonObject::fromVariantMap(overrides);
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/auto_think/probe"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        m_autoThinkProbeBusy = false;
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            QString err = reply->errorString();
            if (obj.value(QStringLiteral("error")).isObject())
                err = obj.value(QStringLiteral("error")).toObject().value(QStringLiteral("message")).toString(err);
            emit toast(tr("Auto-Think probe failed: %1").arg(err), true);
            emit decisionChanged();
            return;
        }
        const QVariantMap result = obj.toVariantMap();
        if (obj.contains(QStringLiteral("decision")) && obj.value(QStringLiteral("decision")).isObject()) {
            m_lastAutoThink = obj.value(QStringLiteral("decision")).toObject().toVariantMap();
            emit serverConfigChanged();
        }
        emit decisionChanged();
        emit autoThinkProbeReady(modelId, result);
        pollStatus();
    });
}

void EngineClient::startSetupPrepare(const QString &modelKey, const QString &hfRepoId,
                                     const QString &targetDir, bool downloadFromHf,
                                     bool buildNvfp4Pack, bool keepBf16Shards,
                                     const QString &hfToken) {
    QJsonObject body;
    body.insert(QStringLiteral("model_key"), modelKey);
    if (!hfRepoId.trimmed().isEmpty())
        body.insert(QStringLiteral("hf_repo_id"), hfRepoId.trimmed());
    if (!targetDir.trimmed().isEmpty())
        body.insert(QStringLiteral("target_dir"), targetDir.trimmed());
    body.insert(QStringLiteral("download_from_hf"), downloadFromHf);
    body.insert(QStringLiteral("build_nvfp4_pack"), buildNvfp4Pack);
    body.insert(QStringLiteral("keep_bf16_shards"), keepBf16Shards);
    if (!hfToken.trimmed().isEmpty())
        body.insert(QStringLiteral("hf_token"), hfToken.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/setup/prepare"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelKey] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Setup start failed: %1").arg(err), true);
        } else {
            emit toast(tr("Started native setup job %1 for %2")
                           .arg(doc.object().value(QStringLiteral("job_id")).toString(), modelKey),
                       false);
            pollSetupJobs();
        }
    });
}

void EngineClient::cancelSetupJob(const QString &jobId) {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/setup/cancel/") + jobId);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply, jobId] {
        reply->deleteLater();
        emit toast(tr("Cancelled setup job %1").arg(jobId), false);
        pollSetupJobs();
    });
}

void EngineClient::sendChat(const QString &modelId, const QString &systemPrompt,
                            const QString &userPrompt, int maxTokens, double temperature,
                            bool enableThinking) {
    abortChat();
    m_chatModelId = modelId;
    m_chatReasoning.clear();
    m_chatContent.clear();
    m_chatStats = tr("Streaming from %1…").arg(modelId);
    m_sseBuf.clear();
    m_chatTokenChunks = 0;

    QJsonArray msgs;
    if (!systemPrompt.trimmed().isEmpty()) {
        msgs.append(QJsonObject{{QStringLiteral("role"), QStringLiteral("system")},
                                {QStringLiteral("content"), systemPrompt.trimmed()}});
    }
    msgs.append(QJsonObject{{QStringLiteral("role"), QStringLiteral("user")},
                            {QStringLiteral("content"), userPrompt}});

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("messages"), msgs);
    body.insert(QStringLiteral("max_tokens"), maxTokens);
    body.insert(QStringLiteral("temperature"), temperature);
    body.insert(QStringLiteral("enable_thinking"), enableThinking);
    body.insert(QStringLiteral("stream"), true);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/chat/completions"));
    req.setTransferTimeout(0);  // Streaming reply may run for minutes.
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    m_chatReply = reply;
    emit chatStarted(modelId);
    emit chatChanged();

    connect(reply, &QNetworkReply::readyRead, this, [this, reply] {
        if (m_chatReply != reply)
            return;
        m_sseBuf.append(reply->readAll());
        while (true) {
            const int nl = m_sseBuf.indexOf('\n');
            if (nl < 0)
                break;
            QByteArray line = m_sseBuf.left(nl).trimmed();
            m_sseBuf.remove(0, nl + 1);
            if (!line.startsWith("data:"))
                continue;
            QByteArray payload = line.mid(5).trimmed();
            if (payload.isEmpty() || payload == "[DONE]")
                continue;
            const auto doc = QJsonDocument::fromJson(payload);
            if (!doc.isObject())
                continue;
            const QJsonObject obj = doc.object();
            if (obj.contains(QStringLiteral("auto_think")) &&
                obj.value(QStringLiteral("auto_think")).isObject()) {
                const QJsonObject at = obj.value(QStringLiteral("auto_think")).toObject();
                m_lastAutoThink = at.toVariantMap();
                const QString tier = at.value(QStringLiteral("tier")).toString();
                const int bud = at.value(QStringLiteral("think_budget")).toInt(-1);
                m_chatStats = tr("Auto-Think: %1 (%2 tok)")
                                  .arg(tier, bud < 0 ? QStringLiteral("∞") : QString::number(bud));
                emit serverConfigChanged();
                emit chatChanged();
            }
            if (obj.contains(QStringLiteral("error"))) {
                m_chatStats = tr("Error: %1").arg(obj.value(QStringLiteral("error")).toString());
                emit chatChanged();
                continue;
            }
            const QJsonArray choices = obj.value(QStringLiteral("choices")).toArray();
            if (choices.isEmpty())
                continue;
            const QJsonObject delta = choices.first().toObject().value(QStringLiteral("delta")).toObject();
            const QString r = delta.value(QStringLiteral("reasoning_content")).toString();
            const QString c = delta.value(QStringLiteral("content")).toString();
            const QJsonObject ab = obj.value(QStringLiteral("autobrane")).toObject();
            const double tokPpl = ab.value(QStringLiteral("ppl")).toDouble(1.0);
            const double tokLogp = ab.value(QStringLiteral("logprob")).toDouble(0.0);
            const bool isThink = ab.value(QStringLiteral("is_thinking")).toBool(!r.isEmpty() && c.isEmpty());
            if (!r.isEmpty()) {
                m_chatReasoning += r;
                ++m_chatTokenChunks;
                emit chatTokenEmitted(m_chatModelId, r, tokPpl, tokLogp, true);
            }
            if (!c.isEmpty()) {
                m_chatContent += c;
                ++m_chatTokenChunks;
                emit chatTokenEmitted(m_chatModelId, c, tokPpl, tokLogp, isThink);
            }
            m_chatStats = tr("%1 · %2 tok").arg(m_chatModelId).arg(m_chatTokenChunks);
            m_chatDirty = true;
        }
        if (m_chatDirty && !m_chatFlushTimer.isActive()) {
            m_chatFlushTimer.start();
        }
    });

    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_chatFlushTimer.stop();
        m_chatDirty = false;
        const bool current = (m_chatReply == reply);
        if (current)
            m_chatReply = nullptr;
        if (reply->error() != QNetworkReply::NoError &&
            reply->error() != QNetworkReply::OperationCanceledError) {
            m_chatStats = tr("Error: %1").arg(reply->errorString());
        } else if (current && !m_chatStats.startsWith(QStringLiteral("Error:"))) {
            m_chatStats = tr("Complete · %1 · %2 chunks").arg(m_chatModelId).arg(m_chatTokenChunks);
        }
        reply->deleteLater();
        emit chatChanged();
        pollStatus();
        pollLiveSnapshot();
    });
}

void EngineClient::abortChat() {
    m_chatFlushTimer.stop();
    m_chatDirty = false;
    if (m_chatReply) {
        QNetworkReply *old = m_chatReply.data();
        m_chatReply = nullptr;
        old->abort();
        old->deleteLater();
        m_chatStats = tr("Stopped");
        emit chatChanged();
    }
}

void EngineClient::clearChat() {
    abortChat();
    m_chatFlushTimer.stop();
    m_chatDirty = false;
    m_chatReasoning.clear();
    m_chatContent.clear();
    m_chatStats.clear();
    m_chatTokenChunks = 0;
    emit chatChanged();
}

void EngineClient::applySteering(const QString &modelId, const QVariantList &vectors) {
    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("vectors"), QJsonArray::fromVariantList(vectors));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Steering update failed: %1").arg(err), true);
        } else {
            ingestSteeringJson(modelId, doc.object());
            emit toast(tr("Applied steering vector(s) to %1").arg(modelId), false);
            pollStatus();
        }
    });
}

QVariantList EngineClient::steeringVectorsFor(const QString &modelId) const {
    return m_steeringByModel.value(modelId).toList();
}

QVariantList EngineClient::steeringRunnersFor(const QString &modelId) const {
    return m_steeringRunnersByModel.value(modelId).toList();
}

int EngineClient::steeringActiveCountFor(const QString &modelId) const {
    int n = 0;
    const QVariantList vecs = m_steeringByModel.value(modelId).toList();
    for (const QVariant &v : vecs) {
        if (std::abs(v.toMap().value(QStringLiteral("strength")).toDouble()) > 0.015)
            ++n;
    }
    return n;
}

void EngineClient::ingestSteeringJson(const QString &modelId, const QJsonObject &obj) {
    QVariantList vecs;
    const QJsonArray arr = obj.value(QStringLiteral("vectors")).toArray();
    vecs.reserve(arr.size());
    for (const auto &v : arr) {
        if (!v.isObject()) continue;
        QVariantMap m = v.toObject().toVariantMap();
        // Format human-readable top channels string matching LeChatonFat AffectLabTab
        QStringList chParts;
        const QJsonArray tc = v.toObject().value(QStringLiteral("top_channels")).toArray();
        for (int i = 0; i < std::min<int>(6, tc.size()); ++i) {
            const QJsonObject item = tc[i].toObject();
            const int ch = item.value(QStringLiteral("channel")).toInt(0);
            const double val = item.value(QStringLiteral("value")).toDouble(0.0);
            chParts.append(QStringLiteral("#%1(%2%3)")
                               .arg(ch)
                               .arg(val >= 0.0 ? QStringLiteral("+") : QString())
                               .arg(val, 0, 'f', 2));
        }
        m.insert(QStringLiteral("top_channels_str"), chParts.join(QStringLiteral(" · ")));
        vecs.append(m);
    }
    m_steeringByModel.insert(modelId, vecs);
    if (obj.contains(QStringLiteral("apply_ms"))) {
        const double ms = obj.value(QStringLiteral("apply_ms")).toDouble(-1.0);
        if (ms >= 0.0) m_steeringApplyMs = ms;
    }
    emit steeringChanged();
}

void EngineClient::fetchSteering(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering?model=") +
                                          QString::fromUtf8(QUrl::toPercentEncoding(modelId)));
    req.setTransferTimeout(6000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject() && doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestSteeringJson(modelId, doc.object());
        }
    });
}

void EngineClient::fetchSteeringRunners(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/runners?model=") +
                                          QString::fromUtf8(QUrl::toPercentEncoding(modelId)));
    req.setTransferTimeout(6000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (!doc.isObject() || !doc.object().value(QStringLiteral("ok")).toBool(false)) return;
        QVariantList runners;
        for (const auto &v : doc.object().value(QStringLiteral("runners")).toArray()) {
            runners.append(v.toObject().toVariantMap());
        }
        m_steeringRunnersByModel.insert(modelId, runners);
        emit steeringChanged();
    });
}

void EngineClient::importAffectsFromRunner(const QString &modelId, const QString &runnerId,
                                           bool overwrite, bool applyStrengths) {
    if (modelId.isEmpty() || runnerId.isEmpty() || m_steeringBusy) return;
    m_steeringBusy = true;
    m_steeringStatus = tr("Importing affects from %1 into %2…").arg(runnerId, modelId);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("runner"), runnerId);
    body.insert(QStringLiteral("overwrite"), overwrite);
    body.insert(QStringLiteral("include_state"), true);
    body.insert(QStringLiteral("apply_strengths"), applyStrengths);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/import"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, runnerId] {
        reply->deleteLater();
        m_steeringBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_steeringStatus = tr("Import from %1 failed: %2").arg(runnerId, err);
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        ingestSteeringJson(modelId, obj);
        const int imp = obj.value(QStringLiteral("imported_count")).toInt();
        const int skip = obj.value(QStringLiteral("skipped_count")).toInt();
        m_steeringStatus = skip > 0
                               ? tr("Imported %1 affect(s) from %2 (%3 skipped)").arg(imp).arg(runnerId).arg(skip)
                               : tr("Imported %1 affect(s) from %2 into %3").arg(imp).arg(runnerId, modelId);
        emit steeringChanged();
        emit toast(m_steeringStatus, false);
        fetchSteeringRunners(modelId);
        pollStatus();
    });
}

void EngineClient::exportAffectsToRunner(const QString &modelId, const QString &runnerId,
                                         bool overwrite, bool writeState) {
    if (modelId.isEmpty() || runnerId.isEmpty() || m_steeringBusy) return;
    m_steeringBusy = true;
    m_steeringStatus = tr("Exporting %1 affects to %2…").arg(modelId, runnerId);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("runner"), runnerId);
    body.insert(QStringLiteral("overwrite"), overwrite);
    body.insert(QStringLiteral("write_state"), writeState);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/export"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, runnerId] {
        reply->deleteLater();
        m_steeringBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_steeringStatus = tr("Export to %1 failed: %2").arg(runnerId, err);
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        const int exp = obj.value(QStringLiteral("exported_count")).toInt();
        const int skip = obj.value(QStringLiteral("skipped_count")).toInt();
        m_steeringStatus = skip > 0
                               ? tr("Exported %1 affect(s) to %2 (%3 skipped)").arg(exp).arg(runnerId).arg(skip)
                               : tr("Exported %1 affect(s) from %2 to %3").arg(exp).arg(modelId, runnerId);
        emit steeringChanged();
        emit toast(m_steeringStatus, false);
        fetchSteeringRunners(modelId);
    });
}

void EngineClient::importAffectsFromPath(const QString &modelId, const QString &pathRaw,
                                         bool overwrite) {
    QString path = pathRaw.trimmed();
    if (path.startsWith(QStringLiteral("~"))) {
        path = QDir::homePath() + path.mid(1);
    }
    if (modelId.isEmpty() || path.isEmpty() || m_steeringBusy) return;
    m_steeringBusy = true;
    m_steeringStatus = tr("Importing affects from %1…").arg(path);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("overwrite"), overwrite);
    const QFileInfo fi(path);
    if (fi.isDir()) {
        body.insert(QStringLiteral("source_dir"), path);
    } else {
        body.insert(QStringLiteral("file_path"), path);
    }

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/import"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, path] {
        reply->deleteLater();
        m_steeringBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_steeringStatus = tr("Import failed: %1").arg(err);
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        ingestSteeringJson(modelId, obj);
        const int imp = obj.value(QStringLiteral("imported_count")).toInt();
        const int skip = obj.value(QStringLiteral("skipped_count")).toInt();
        m_steeringStatus = skip > 0
                               ? tr("Imported %1 affect(s) from %2 (%3 skipped)").arg(imp).arg(path).arg(skip)
                               : tr("Imported %1 affect(s) from %2").arg(imp).arg(path);
        emit steeringChanged();
        emit toast(m_steeringStatus, false);
        fetchSteeringRunners(modelId);
        pollStatus();
    });
}

void EngineClient::exportAffectsToPath(const QString &modelId, const QString &pathRaw,
                                       bool asFolder, bool overwrite) {
    QString path = pathRaw.trimmed();
    if (path.startsWith(QStringLiteral("~"))) {
        path = QDir::homePath() + path.mid(1);
    }
    if (modelId.isEmpty() || path.isEmpty() || m_steeringBusy) return;
    m_steeringBusy = true;
    m_steeringStatus = tr("Exporting %1 affects to %2…").arg(modelId, path);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("overwrite"), overwrite);
    const QFileInfo fi(path);
    const bool useDir = asFolder || fi.isDir() || !path.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive);
    if (useDir) {
        body.insert(QStringLiteral("dest_dir"), path);
    } else {
        body.insert(QStringLiteral("file_path"), path);
        body.insert(QStringLiteral("bundle"), true);
    }

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/export"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, path] {
        reply->deleteLater();
        m_steeringBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_steeringStatus = tr("Export failed: %1").arg(err);
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        const int exp = obj.value(QStringLiteral("exported_count")).toInt();
        const int skip = obj.value(QStringLiteral("skipped_count")).toInt();
        m_steeringStatus = skip > 0
                               ? tr("Exported %1 affect(s) to %2 (%3 skipped)").arg(exp).arg(path).arg(skip)
                               : tr("Exported %1 affect(s) to %2").arg(exp).arg(path);
        emit steeringChanged();
        emit toast(m_steeringStatus, false);
        fetchSteeringRunners(modelId);
    });
}

void EngineClient::updateSteeringSlug(const QString &modelId, const QString &slug,
                                      double strength, int layerStart, int layerEnd,
                                      int streamMask, bool rmsDistributed) {
    if (modelId.isEmpty() || slug.isEmpty()) return;
    // Optimistic local state update for smooth 60 FPS slider dragging
    QVariantList list = m_steeringByModel.value(modelId).toList();
    for (int i = 0; i < list.size(); ++i) {
        QVariantMap m = list[i].toMap();
        if (m.value(QStringLiteral("slug")).toString() == slug) {
            m.insert(QStringLiteral("strength"), strength);
            m.insert(QStringLiteral("layer_start"), layerStart);
            m.insert(QStringLiteral("layer_end"), layerEnd);
            m.insert(QStringLiteral("stream_mask"), streamMask);
            m.insert(QStringLiteral("rms_distributed"), rmsDistributed);
            list[i] = m;
            m_steeringByModel.insert(modelId, list);
            emit steeringChanged();
            break;
        }
    }

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("slug"), slug);
    body.insert(QStringLiteral("strength"), strength);
    body.insert(QStringLiteral("layer_start"), layerStart);
    body.insert(QStringLiteral("layer_end"), layerEnd);
    body.insert(QStringLiteral("stream_mask"), streamMask);
    body.insert(QStringLiteral("rms_distributed"), rmsDistributed);

    const QString seqKey = modelId + QStringLiteral(":") + slug;
    const quint64 mySeq = ++m_steeringReqSeq[seqKey];

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, seqKey, mySeq] {
        reply->deleteLater();
        // Drop stale out-of-order responses from rapid slider drags so the slider never snaps backward!
        if (m_steeringReqSeq.value(seqKey) != mySeq) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject() &&
            doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestSteeringJson(modelId, doc.object());
            pollStatus();
        }
    });
}

void EngineClient::resetSteering(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QJsonObject body{{QStringLiteral("model"), modelId}, {QStringLiteral("reset"), true}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject() &&
            doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestSteeringJson(modelId, doc.object());
            m_steeringStatus = tr("Reset all steering strengths to 0.00 on %1").arg(modelId);
            emit steeringChanged();
            pollStatus();
        } else {
            emit toast(tr("Reset steering failed: %1").arg(reply->errorString()), true);
        }
    });
}

void EngineClient::deleteSteeringSlug(const QString &modelId, const QString &slug) {
    if (modelId.isEmpty() || slug.isEmpty()) return;
    QJsonObject body{{QStringLiteral("model"), modelId}, {QStringLiteral("delete"), slug}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, slug] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject() &&
            doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestSteeringJson(modelId, doc.object());
            m_steeringStatus = tr("Deleted affect '%1'").arg(slug);
            emit steeringChanged();
            pollStatus();
        } else {
            emit toast(tr("Delete affect failed: %1").arg(reply->errorString()), true);
        }
    });
}

void EngineClient::clearSteeringStatus() {
    if (m_steeringStatus.isEmpty()) return;
    m_steeringStatus.clear();
    emit steeringChanged();
}

void EngineClient::discoverAffect(const QString &modelId, const QString &labelRaw,
                                  const QString &cueRaw) {
    const QString trimmed = labelRaw.trimmed();
    if (modelId.isEmpty() || trimmed.isEmpty() || m_steeringBusy) return;

    QString label = trimmed;
    QString opposite;
    const int slash = trimmed.indexOf(QLatin1Char('/'));
    if (slash > 0) {
        label = trimmed.left(slash).trimmed();
        opposite = trimmed.mid(slash + 1).trimmed();
    }
    const QString cue = cueRaw.trimmed();

    m_steeringBusy = true;
    m_steeringStatus = tr("Extracting contrastive residual direction for '%1' on %2…").arg(label, modelId);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("label"), label);
    if (!opposite.isEmpty()) body.insert(QStringLiteral("opposite"), opposite);
    if (!cue.isEmpty()) {
        body.insert(QStringLiteral("cue"), cue);
        body.insert(QStringLiteral("description"), cue);
    }

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/extract"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, label] {
        reply->deleteLater();
        m_steeringBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_steeringStatus = tr("Extract failed: %1").arg(err);
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        const QString slug = obj.value(QStringLiteral("slug")).toString();
        const double snr = obj.value(QStringLiteral("snr")).toDouble(0.0);
        const double ms = obj.value(QStringLiteral("elapsed_ms")).toDouble(0.0);
        m_steeringStatus = tr("Extracted '%1' (SNR %2 · %3 ms) and saved to steering bank")
                               .arg(label)
                               .arg(snr, 0, 'f', 2)
                               .arg(int(std::llround(ms)));
        ingestSteeringJson(modelId, obj);
        emit affectDiscovered(modelId, slug);
        pollStatus();
    });
}

void EngineClient::seedCoreAffects(const QString &modelId) {
    if (modelId.isEmpty() || m_steeringBusy) return;
    static const struct SeedDef {
        const char *label;
        const char *opposite;
        const char *cue;
    } kSeeds[] = {
        {"Warmth", "Cold / Clinical", "genuine human warmth, empathy, supportive kindness"},
        {"Anti-Slop", "Corporate AI Slop", "stripped-down concrete prose vs stock AI templates"},
        {"Concise", "Verbose / Rambling", "crisp terse high-signal sentences with zero filler"},
        {"Curiosity", "Indifferent / Flat", "inquisitive wonder, active probing, intellectual delight"},
        {"Playfulness", "Stiff / Formal", "lighthearted wit, dry humor, lively charm"},
        {"Poetic", "Dry / Literal", "vivid sensory imagery, cadence, metaphorical richness"},
        {"Confident", "Hesitant / Hedging", "direct decisive clarity without timid caveats"},
        {"Skeptical", "Credulous / Agreeable", "rigorous critical scrutiny and careful verification"},
    };
    QVariantList queue;
    for (const auto &s : kSeeds) {
        queue.append(QVariantMap{
            {QStringLiteral("label"), QString::fromUtf8(s.label)},
            {QStringLiteral("opposite"), QString::fromUtf8(s.opposite)},
            {QStringLiteral("cue"), QString::fromUtf8(s.cue)},
        });
    }
    m_steeringBusy = true;
    emit steeringChanged();
    runSeedAffectsQueue(modelId, queue, 0);
}

void EngineClient::runSeedAffectsQueue(const QString &modelId, const QVariantList &queue, int idx) {
    if (idx >= queue.size()) {
        m_steeringBusy = false;
        m_steeringStatus = tr("Seeded %1 core affects on %2").arg(queue.size()).arg(modelId);
        emit steeringChanged();
        pollStatus();
        return;
    }
    const QVariantMap item = queue[idx].toMap();
    const QString label = item.value(QStringLiteral("label")).toString();
    m_steeringStatus = tr("Seeding %1/%2: extracting '%3' on %4…")
                           .arg(idx + 1).arg(queue.size()).arg(label, modelId);
    emit steeringChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("label"), label);
    body.insert(QStringLiteral("opposite"), item.value(QStringLiteral("opposite")).toString());
    body.insert(QStringLiteral("cue"), item.value(QStringLiteral("cue")).toString());
    body.insert(QStringLiteral("description"), item.value(QStringLiteral("cue")).toString());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/steering/extract"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, queue, idx] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            m_steeringBusy = false;
            m_steeringStatus = tr("Seed stopped on step %1: %2")
                                   .arg(idx + 1)
                                   .arg(obj.value(QStringLiteral("error")).toString(reply->errorString()));
            emit steeringChanged();
            emit toast(m_steeringStatus, true);
            return;
        }
        ingestSteeringJson(modelId, obj);
        runSeedAffectsQueue(modelId, queue, idx + 1);
    });
}

void EngineClient::runThreeWayProbe(const QString &modelId, const QString &slug,
                                    const QString &prompt, int maxTokens) {
    if (modelId.isEmpty() || slug.isEmpty() || prompt.trimmed().isEmpty() || m_threeWayBusy) return;
    double restoreStrength = 0.0;
    for (const QVariant &v : m_steeringByModel.value(modelId).toList()) {
        const QVariantMap m = v.toMap();
        if (m.value(QStringLiteral("slug")).toString() == slug) {
            restoreStrength = m.value(QStringLiteral("strength"), 0.0).toDouble();
            break;
        }
    }
    m_threeWayBusy = true;
    m_threeWayNeg = tr("Running −1.0 probe…");
    m_threeWayNeu.clear();
    m_threeWayPos.clear();
    emit threeWayChanged();
    runThreeWaySlugStage(modelId, slug, prompt, maxTokens, restoreStrength, 0);
}

void EngineClient::runThreeWaySlugStage(const QString &modelId, const QString &slug,
                                        const QString &prompt, int maxTokens,
                                        double restoreStrength, int stageIdx) {
    static constexpr double kScales[3] = {-1.0, 0.0, 1.0};
    if (stageIdx >= 3) {
        // Restore user's pre-probe slider strength
        QJsonObject restoreBody{{QStringLiteral("model"), modelId},
                                {QStringLiteral("slug"), slug},
                                {QStringLiteral("strength"), restoreStrength}};
        QNetworkReply *rr = m_net.post(makeJsonRequest(QStringLiteral("/v1/steering")),
                                       QJsonDocument(restoreBody).toJson(QJsonDocument::Compact));
        connect(rr, &QNetworkReply::finished, this, [this, rr, modelId] {
            rr->deleteLater();
            const auto doc = QJsonDocument::fromJson(rr->readAll());
            if (doc.isObject() && doc.object().value(QStringLiteral("ok")).toBool(false))
                ingestSteeringJson(modelId, doc.object());
        });
        m_threeWayBusy = false;
        emit threeWayChanged();
        return;
    }

    QJsonObject sBody{{QStringLiteral("model"), modelId},
                      {QStringLiteral("slug"), slug},
                      {QStringLiteral("strength"), kScales[stageIdx]}};
    QNetworkReply *sReply = m_net.post(makeJsonRequest(QStringLiteral("/v1/steering")),
                                       QJsonDocument(sBody).toJson(QJsonDocument::Compact));
    connect(sReply, &QNetworkReply::finished, this,
            [this, sReply, modelId, slug, prompt, maxTokens, restoreStrength, stageIdx] {
                sReply->deleteLater();
                QJsonObject cBody;
                cBody.insert(QStringLiteral("model"), modelId);
                cBody.insert(QStringLiteral("messages"),
                             QJsonArray{QJsonObject{{QStringLiteral("role"), QStringLiteral("user")},
                                                    {QStringLiteral("content"), prompt}}});
                cBody.insert(QStringLiteral("max_tokens"), maxTokens);
                cBody.insert(QStringLiteral("temperature"), 0.45);
                cBody.insert(QStringLiteral("enable_thinking"), false);
                cBody.insert(QStringLiteral("stream"), false);

                QNetworkRequest cReq = makeJsonRequest(QStringLiteral("/v1/chat/completions"));
                cReq.setTransferTimeout(180000);
                QNetworkReply *cReply =
                    m_net.post(cReq, QJsonDocument(cBody).toJson(QJsonDocument::Compact));
                connect(cReply, &QNetworkReply::finished, this,
                        [this, cReply, modelId, slug, prompt, maxTokens, restoreStrength, stageIdx] {
                            cReply->deleteLater();
                            const auto doc = QJsonDocument::fromJson(cReply->readAll());
                            QString outText;
                            if (cReply->error() != QNetworkReply::NoError) {
                                outText = tr("[Error: %1]").arg(cReply->errorString());
                            } else {
                                const auto choices = doc.object().value(QStringLiteral("choices")).toArray();
                                if (!choices.isEmpty()) {
                                    outText = choices.first()
                                                  .toObject()
                                                  .value(QStringLiteral("message"))
                                                  .toObject()
                                                  .value(QStringLiteral("content"))
                                                  .toString()
                                                  .trimmed();
                                }
                            }
                            if (stageIdx == 0) {
                                m_threeWayNeg = outText;
                                m_threeWayNeu = tr("Running 0.0 baseline…");
                            } else if (stageIdx == 1) {
                                m_threeWayNeu = outText;
                                m_threeWayPos = tr("Running +1.0 probe…");
                            } else {
                                m_threeWayPos = outText;
                            }
                            emit threeWayChanged();
                            runThreeWaySlugStage(modelId, slug, prompt, maxTokens, restoreStrength,
                                                 stageIdx + 1);
                        });
            });
}

void EngineClient::updateModelConfig(const QString &modelId, const QVariantMap &patch, bool reload) {
    if (modelId.isEmpty()) return;
    QJsonObject body = QJsonObject::fromVariantMap(patch);
    if (reload) body.insert(QStringLiteral("reload"), true);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/models/") + modelId + QStringLiteral("/config"));
    req.setTransferTimeout(reload ? 300000 : 15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, reload] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Config update for %1 failed: %2").arg(modelId, err), true);
        } else {
            emit toast(reload ? tr("Reloaded %1 with updated runtime configuration").arg(modelId)
                              : tr("Saved runtime configuration for %1").arg(modelId),
                       false);
            pollStatus();
            pollHardware();
        }
    });
}

void EngineClient::setLoopPasses(const QString &modelId, int passes) {
    if (modelId.isEmpty() || passes <= 0) return;
    setLoopConfig(modelId, QVariantMap{{QStringLiteral("loop_passes"), passes}});
}

void EngineClient::setLoopConfig(const QString &modelId, const QVariantMap &patch) {
    if (modelId.isEmpty() || patch.isEmpty()) return;
    QJsonObject body = QJsonObject::fromVariantMap(patch);
    body.insert(QStringLiteral("model"), modelId);
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loop"));
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loop update failed on %1: %2").arg(modelId, err), true);
            return;
        }
        const int passes = obj.value(QStringLiteral("loop_passes")).toInt(3);
        const int bl = obj.value(QStringLiteral("breath_len")).toInt(0);
        const double beta = obj.value(QStringLiteral("breath_beta")).toDouble(0.0);
        const int rank = obj.value(QStringLiteral("breath_rank")).toInt(0);
        const bool live = obj.value(QStringLiteral("applied_live")).toBool(false) ||
                          obj.value(QStringLiteral("breath_applied_live")).toBool(false);
        const QString suffix = live ? tr(" (live)") : tr(" (saved)");
        if (bl > 0) {
            emit toast(tr("Macro-Breath %1× (×%2, β=%3, r=%4) on %5%6")
                           .arg(passes)
                           .arg(bl)
                           .arg(beta, 0, 'f', 2)
                           .arg(rank)
                           .arg(modelId, suffix),
                       false);
        } else {
            emit toast(tr("Loop depth set to %1× on %2%3").arg(passes).arg(modelId, suffix), false);
        }
        emit loopBreathChanged();
        pollStatus();
        pollHardware();
    });
}

void EngineClient::calibrateLoopBreath(const QString &modelId, int targetPasses, double beta,
                                       int rank, bool saveConfig) {
    if (modelId.isEmpty() || m_loopBreathBusy) return;
    m_loopBreathBusy = true;
    emit loopBreathChanged();

    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("loop_passes"), targetPasses},
        {QStringLiteral("breath_len"), 3},
        {QStringLiteral("breath_beta"), beta},
        {QStringLiteral("breath_mode"), 0},
        {QStringLiteral("breath_alpha_id"), 0.0},
        {QStringLiteral("rank"), rank},
        {QStringLiteral("apply"), true},
        {QStringLiteral("save_config"), saveConfig},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loop/calibrate"));
    req.setTransferTimeout(240000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_loopBreathBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit loopBreathChanged();
            emit toast(tr("Breath calibration failed on %1: %2").arg(modelId, err), true);
            return;
        }
        m_lastBreathCalib = obj.toVariantMap();
        emit loopBreathChanged();
        const double rawDeg = obj.value(QStringLiteral("phase_angle_deg")).toDouble(0.0);
        const double alignedDeg = obj.value(QStringLiteral("aligned_angle_deg")).toDouble(0.0);
        const int ntok = obj.value(QStringLiteral("n_tokens")).toInt(0);
        const double secs = obj.value(QStringLiteral("elapsed_s")).toDouble(0.0);
        emit toast(tr("Calibrated %1 bridge (%2 tok, %3° → %4°) in %5s")
                       .arg(modelId)
                       .arg(ntok)
                       .arg(rawDeg, 0, 'f', 1)
                       .arg(alignedDeg, 0, 'f', 1)
                       .arg(secs, 0, 'f', 1),
                   false);
        pollStatus();
        pollHardware();
    });
}

void EngineClient::startSpaceBuild(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QJsonObject body{{QStringLiteral("model"), modelId}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/space/build"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Space build failed: %1").arg(err), true);
        } else {
            emit toast(tr("Started native SSPC v1 Space build for %1").arg(modelId), false);
            pollSpaceJobs();
        }
    });
}

void EngineClient::pollSpaceJobs() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/space/jobs"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestSpaceJobsJson(doc.object());
    });
}

void EngineClient::ingestSpaceJobsJson(const QJsonObject &obj) {
    QVariantList next;
    bool newlyFinished = false;
    for (const auto &v : obj.value(QStringLiteral("jobs")).toArray()) {
        if (!v.isObject()) continue;
        const QVariantMap jm = v.toObject().toVariantMap();
        const QString jid = jm.value(QStringLiteral("job_id")).toString();
        const QString st = jm.value(QStringLiteral("state")).toString();
        const QString prev = m_spaceJobPrevStates.value(jid);
        if (st == QLatin1String("done") && prev != QLatin1String("done")) {
            newlyFinished = true;
            emit spacePackReady(jm.value(QStringLiteral("model_key")).toString(),
                                jm.value(QStringLiteral("output_path")).toString());
        }
        m_spaceJobPrevStates.insert(jid, st);
        next.append(jm);
    }
    if (next != m_spaceJobs) {
        m_spaceJobs = std::move(next);
        emit spaceJobsChanged();
    }
    if (newlyFinished) {
        pollStatus();
    }
}

QVariantMap EngineClient::activeSpaceJob(const QString &modelId) const {
    for (int i = m_spaceJobs.size() - 1; i >= 0; --i) {
        const QVariantMap jm = m_spaceJobs[i].toMap();
        if (jm.value(QStringLiteral("model_key")).toString() == modelId)
            return jm;
    }
    return {};
}

void EngineClient::startAutobraneBuild(const QString &modelId, int maxConcepts, int kDim) {
    if (modelId.isEmpty()) return;
    const int clampedK = std::clamp(kDim, 8, 1024);
    QJsonObject body{{QStringLiteral("model"), modelId},
                     {QStringLiteral("max_concepts"), std::clamp(maxConcepts, 128, 10000)},
                     {QStringLiteral("k_dim"), clampedK}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/build"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, maxConcepts, clampedK] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Autobrane pack build failed: %1").arg(err), true);
        } else {
            emit toast(tr("Started native XBRN v1 Autobrane fit (%1 concepts · %2D) for %3")
                           .arg(maxConcepts)
                           .arg(clampedK)
                           .arg(modelId),
                       false);
            pollAutobraneJobs();
        }
    });
}

void EngineClient::mineNativeWeights(const QString &modelId, int targetConcepts, int kDim) {
    if (modelId.isEmpty() || m_weightMineBusy) return;
    m_weightMineBusy = true;
    emit autobraneJobsChanged();
    emit toast(tr("Mining %1 model-native weight concepts for %2 (zero Wikipedia atlas)…")
                   .arg(targetConcepts).arg(modelId), false);

    QJsonObject body{{QStringLiteral("model"), modelId},
                     {QStringLiteral("target_concepts"), std::clamp(targetConcepts, 512, 24576)},
                     {QStringLiteral("k_dim"), std::clamp(kDim, 32, 512)},
                     {QStringLiteral("activate_pack"), true},
                     {QStringLiteral("wait"), true}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/mine_weights"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_weightMineBusy = false;
        emit autobraneJobsChanged();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const auto obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Native weight mining failed: %1").arg(err), true);
            return;
        }
        const int uniqueC = obj.value(QStringLiteral("unique_concepts")).toInt();
        const int xiC = obj.value(QStringLiteral("hidden_xi_count")).toInt();
        const double sec = obj.value(QStringLiteral("total_ms")).toDouble() / 1000.0;
        emit toast(tr("Mined %1 native weight concepts (%2 Native ξ) for %3 in %4 s — atlas activated!")
                       .arg(uniqueC).arg(xiC).arg(modelId).arg(sec, 0, 'f', 1), false);
        pollStatus();
    });
}

void EngineClient::pollAutobraneJobs() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/jobs"));
    req.setTransferTimeout(4000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestAutobraneJobsJson(doc.object());
    });
}

void EngineClient::ingestAutobraneJobsJson(const QJsonObject &obj) {
    QVariantList next;
    bool newlyFinished = false;
    for (const auto &v : obj.value(QStringLiteral("jobs")).toArray()) {
        if (!v.isObject()) continue;
        const QVariantMap jm = v.toObject().toVariantMap();
        const QString jid = jm.value(QStringLiteral("job_id")).toString();
        const QString st = jm.value(QStringLiteral("state")).toString();
        const QString prev = m_autobraneJobPrevStates.value(jid);
        if (st == QLatin1String("done") && prev != QLatin1String("done")) {
            newlyFinished = true;
            const QString mid = jm.value(QStringLiteral("model_id")).toString();
            const QString path = jm.value(QStringLiteral("output_path")).toString();
            emit autobranePackReady(mid, path);
            emit toast(tr("Autobrane XBRN v1 pack ready for %1").arg(mid), false);
        }
        m_autobraneJobPrevStates.insert(jid, st);
        next.append(jm);
    }
    if (next != m_autobraneJobs) {
        m_autobraneJobs = std::move(next);
        emit autobraneJobsChanged();
    }
    if (newlyFinished) {
        pollStatus();
    }
}

QVariantMap EngineClient::activeAutobraneJob(const QString &modelId) const {
    for (int i = m_autobraneJobs.size() - 1; i >= 0; --i) {
        const QVariantMap jm = m_autobraneJobs[i].toMap();
        if (jm.value(QStringLiteral("model_id")).toString() == modelId)
            return jm;
    }
    return {};
}

void EngineClient::replayLiveTaps(const QString &modelId, bool notifyIfEmpty) {
    QJsonObject body;
    if (!modelId.isEmpty()) body.insert(QStringLiteral("model"), modelId);
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/replay_taps"));
    req.setTransferTimeout(5000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, notifyIfEmpty] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            if (notifyIfEmpty) {
                emit toast(tr("Live tap replay unavailable: %1").arg(reply->errorString()), true);
            }
            return;
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const int replayed = doc.object().value(QStringLiteral("replayed_packets")).toInt(0);
        if (notifyIfEmpty) {
            if (replayed > 0) {
                emit toast(tr("Synced %1 live cortical tap steps for %2").arg(replayed).arg(modelId), false);
            } else {
                emit toast(tr("Live tap stream armed for %1 — send a prompt to stream real-time cortical flight")
                               .arg(modelId),
                           false);
            }
        }
    });
}

void EngineClient::copyLiveOutput(bool includeThinking) {
    QString out;
    if (includeThinking && !m_liveReasoning.isEmpty()) {
        out += QStringLiteral("<think>\n") + m_liveReasoning + QStringLiteral("\n</think>\n\n");
    }
    out += m_liveContent;
    if (out.isEmpty()) {
        if (includeThinking && !m_chatReasoning.isEmpty()) {
            out += QStringLiteral("<think>\n") + m_chatReasoning + QStringLiteral("\n</think>\n\n");
        }
        out += m_chatContent;
    }
    copyToClipboard(out, tr("live output"));
}

void EngineClient::clearLiveDisplay() {
    m_livePromptPreview.clear();
    m_liveReasoning.clear();
    m_liveContent.clear();
    m_liveGeneratedTokens = 0;
    m_liveDecodeTps = 0.0;
    m_liveFinished = true;
    m_liveTokenPpls.clear();
    emit liveSnapshotChanged();
}

void EngineClient::discoverAffectVector(const QString &modelId, const QString &label,
                                        const QString &positivePrompt,
                                        const QString &negativePrompt) {
    m_affectBusy = true;
    emit affectChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompts"), QJsonArray{positivePrompt, negativePrompt});
    body.insert(QStringLiteral("pool"), QStringLiteral("mean"));
    body.insert(QStringLiteral("readout"), QStringLiteral("final"));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/extract"));
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, label] {
        reply->deleteLater();
        m_affectBusy = false;
        emit affectChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Discover vector failed: %1").arg(err), true);
            return;
        }
        const int numItems = obj.value(QStringLiteral("num_items")).toInt(0);
        const int numLayers = obj.value(QStringLiteral("num_layers")).toInt(0);
        const int H = obj.value(QStringLiteral("hidden_dim")).toInt(0);
        const QByteArray raw = QByteArray::fromBase64(obj.value(QStringLiteral("data_b64")).toString().toLatin1());
        const std::size_t expectedBytes =
            static_cast<std::size_t>(numItems) * numLayers * H * sizeof(float);
        if (numItems < 2 || numLayers < 1 || H <= 0 ||
            static_cast<std::size_t>(raw.size()) < expectedBytes) {
            emit toast(tr("Discover vector returned insufficient tensor data"), true);
            return;
        }
        const auto *f = reinterpret_cast<const float *>(raw.constData());
        const int midLayer = numLayers / 2;
        const float *pos = f + (static_cast<std::size_t>(0) * numLayers + midLayer) * H;
        const float *neg = f + (static_cast<std::size_t>(1) * numLayers + midLayer) * H;
        std::vector<float> diff(static_cast<std::size_t>(H));
        double norm2 = 0.0;
        for (int i = 0; i < H; ++i) {
            diff[i] = pos[i] - neg[i];
            norm2 += static_cast<double>(diff[i]) * diff[i];
        }
        const float inv = norm2 > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        QVariantList dir;
        dir.reserve(H);
        for (int i = 0; i < H; ++i)
            dir.append(static_cast<double>(diff[i] * inv));

        emit affectVectorDiscovered(modelId, label, dir);
        emit toast(tr("Discovered contrastive affect '%1' (%2D)").arg(label).arg(H), false);
    });
}

void EngineClient::runAffectTripletProbe(const QString &modelId, const QString &prompt,
                                         const QVariantMap &vectorSpec, int maxTokens) {
    m_affectBusy = true;
    m_affectTriplet = QVariantMap{
        {QStringLiteral("neg"), QString()},
        {QStringLiteral("zero"), QString()},
        {QStringLiteral("pos"), QString()},
        {QStringLiteral("status"), tr("Running 3-way comparison (-1 / 0 / +1)…")},
    };
    emit affectChanged();
    runAffectTripletStage(modelId, prompt, vectorSpec, maxTokens, 0);
}

void EngineClient::runAffectTripletStage(const QString &modelId, const QString &prompt,
                                         const QVariantMap &vectorSpec, int maxTokens, int stageIdx) {
    static constexpr double kScales[3] = {-1.0, 0.0, 1.0};
    static const char *kKeys[3] = {"neg", "zero", "pos"};
    if (stageIdx >= 3) {
        m_affectBusy = false;
        m_affectTriplet.insert(QStringLiteral("status"), tr("3-way comparison complete"));
        emit affectChanged();
        return;
    }

    QVariantMap v = vectorSpec;
    const double baseMag = std::abs(v.value(QStringLiteral("strength"), 1.0).toDouble());
    v.insert(QStringLiteral("strength"), kScales[stageIdx] * (baseMag > 0.05 ? baseMag : 1.0));

    QJsonObject steerBody;
    steerBody.insert(QStringLiteral("model"), modelId);
    steerBody.insert(QStringLiteral("vectors"),
                     kScales[stageIdx] == 0.0 ? QJsonArray{} : QJsonArray{QJsonObject::fromVariantMap(v)});

    QNetworkRequest sReq = makeJsonRequest(QStringLiteral("/v1/steering"));
    QNetworkReply *sReply = m_net.post(sReq, QJsonDocument(steerBody).toJson(QJsonDocument::Compact));
    connect(sReply, &QNetworkReply::finished, this,
            [this, sReply, modelId, prompt, vectorSpec, maxTokens, stageIdx] {
                sReply->deleteLater();
                QJsonObject chatBody;
                chatBody.insert(QStringLiteral("model"), modelId);
                chatBody.insert(QStringLiteral("messages"),
                                QJsonArray{QJsonObject{{QStringLiteral("role"), QStringLiteral("user")},
                                                       {QStringLiteral("content"), prompt}}});
                chatBody.insert(QStringLiteral("max_tokens"), maxTokens);
                chatBody.insert(QStringLiteral("temperature"), 0.4);
                chatBody.insert(QStringLiteral("stream"), false);

                QNetworkRequest cReq = makeJsonRequest(QStringLiteral("/v1/chat/completions"));
                cReq.setTransferTimeout(120000);
                QNetworkReply *cReply =
                    m_net.post(cReq, QJsonDocument(chatBody).toJson(QJsonDocument::Compact));
                connect(cReply, &QNetworkReply::finished, this,
                        [this, cReply, modelId, prompt, vectorSpec, maxTokens, stageIdx] {
                            cReply->deleteLater();
                            const auto doc = QJsonDocument::fromJson(cReply->readAll());
                            QString outText;
                            if (cReply->error() != QNetworkReply::NoError) {
                                outText = tr("[Error: %1]").arg(cReply->errorString());
                            } else {
                                const auto choices = doc.object().value(QStringLiteral("choices")).toArray();
                                if (!choices.isEmpty()) {
                                    outText = choices.first()
                                                  .toObject()
                                                  .value(QStringLiteral("message"))
                                                  .toObject()
                                                  .value(QStringLiteral("content"))
                                                  .toString();
                                }
                            }
                            m_affectTriplet.insert(QString::fromLatin1(kKeys[stageIdx]), outText);
                            emit affectChanged();
                            runAffectTripletStage(modelId, prompt, vectorSpec, maxTokens, stageIdx + 1);
                        });
            });
}

void EngineClient::runLogitLens(const QString &modelId, const QString &prompt, int topK,
                                int maxPositions, const QVariantList &layers) {
    m_logitLensBusy = true;
    emit lensBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("top_k"), topK);
    body.insert(QStringLiteral("max_positions"), maxPositions);
    if (!layers.isEmpty())
        body.insert(QStringLiteral("layers"), QJsonArray::fromVariantList(layers));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/logit"));
    req.setTransferTimeout(90000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_logitLensBusy = false;
        emit lensBusyChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Logit Lens failed: %1").arg(err), true);
            return;
        }
        emit logitLensReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::runJacobianLens(const QString &modelId, const QString &prompt, const QString &mode,
                                   int srcLayer, int dstLayer, int tokenPos, int rank, int topK,
                                   double epsScale, bool hubStrip) {
    m_jacobianLensBusy = true;
    emit lensBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("mode"), mode);
    body.insert(QStringLiteral("src_layer"), srcLayer);
    body.insert(QStringLiteral("dst_layer"), dstLayer);
    body.insert(QStringLiteral("token_pos"), tokenPos);
    body.insert(QStringLiteral("rank"), rank);
    body.insert(QStringLiteral("top_k"), topK);
    body.insert(QStringLiteral("eps_scale"), epsScale);
    body.insert(QStringLiteral("hub_strip"), hubStrip);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/jacobian"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_jacobianLensBusy = false;
        emit lensBusyChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Jacobian Lens failed: %1").arg(err), true);
            return;
        }
        emit jacobianLensReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::runJacobianGrid(const QString &modelId, const QString &prompt,
                                   const QString &lens, int topK, int generateTokens,
                                   bool hubStrip, int layerStride) {
    m_jacobianLensBusy = true;
    emit lensBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("lens"), lens);
    body.insert(QStringLiteral("top_k"), topK);
    body.insert(QStringLiteral("generate"), generateTokens);
    body.insert(QStringLiteral("hub_strip"), hubStrip);
    body.insert(QStringLiteral("layer_stride"), layerStride);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/jacobian/grid"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_jacobianLensBusy = false;
        emit lensBusyChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Jacobian Grid failed: %1").arg(err), true);
            return;
        }
        emit jacobianGridReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::fetchJacobianRanks(const QString &modelId, int tokenId) {
    m_jacobianRanksBusy = true;
    emit lensBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("token_id"), tokenId);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/jacobian/ranks"));
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_jacobianRanksBusy = false;
        emit lensBusyChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Rank heatmap failed: %1").arg(err), true);
            return;
        }
        emit jacobianRanksReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::fetchJacobianCellReads(const QString &modelId, int layer, int pos,
                                          const QString &scope) {
    const quint64 seq = ++m_jacCellReadsSeq;
    m_jacobianCellReadsBusy = true;
    emit lensBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("layer"), layer);
    body.insert(QStringLiteral("pos"), pos);
    body.insert(QStringLiteral("scope"), scope);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/jacobian/cell_reads"));
    req.setTransferTimeout(90000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, seq] {
        reply->deleteLater();
        if (seq == m_jacCellReadsSeq) {
            m_jacobianCellReadsBusy = false;
            emit lensBusyChanged();
        }
        if (seq != m_jacCellReadsSeq)
            return;

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            return;
        }
        emit jacobianCellReadsReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::tokenizeJacobianPin(const QString &modelId, const QString &text) {
    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("text"), text);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/jacobian/tokenize"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false))
            return;
        emit jacobianPinTokenized(modelId, obj.toVariantMap());
    });
}

void EngineClient::fetchSculptLocks(const QString &modelId) {
    QNetworkRequest req =
        makeJsonRequest(QStringLiteral("/v1/autobrane/sculpt_locks?model=") + modelId);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (obj.value(QStringLiteral("ok")).toBool(false)) {
            emit sculptLocksReady(modelId, obj.value(QStringLiteral("locks")).toArray().toVariantList());
        }
    });
}

void EngineClient::setSculptLocks(const QString &modelId, const QVariantList &locks, bool clear) {
    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("clear"), clear);
    body.insert(QStringLiteral("locks"), QJsonArray::fromVariantList(locks));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/autobrane/sculpt_locks"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.object().value(QStringLiteral("ok")).toBool(false)) {
            emit sculptLocksReady(
                modelId, doc.object().value(QStringLiteral("locks")).toArray().toVariantList());
            pollStatus();
        }
    });
}

void EngineClient::applyLexotomy(const QString &modelId, const QVariantList &tokenIds,
                                 const QVariantList &biases) {
    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("token_ids"), QJsonArray::fromVariantList(tokenIds));
    body.insert(QStringLiteral("biases"), QJsonArray::fromVariantList(biases));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lexotomy"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Lexotomy failed: %1").arg(err), true);
        } else {
            emit toast(tr("Applied %1 W_U logit bias(es) on %2")
                           .arg(doc.object().value(QStringLiteral("count")).toInt())
                           .arg(modelId),
                       false);
        }
    });
}

void EngineClient::sendRawProbe(const QString &method, const QString &path, const QString &bodyJson) {
    const QString cleanPath = path.startsWith(QLatin1Char('/')) ? path : (QLatin1Char('/') + path);
    QNetworkRequest req = makeJsonRequest(cleanPath);
    QNetworkReply *reply = nullptr;
    if (method.compare(QStringLiteral("POST"), Qt::CaseInsensitive) == 0) {
        reply = m_net.post(req, bodyJson.toUtf8());
    } else {
        reply = m_net.get(req);
    }
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        const int code = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const QByteArray raw = reply->readAll();
        QString formatted = QString::fromUtf8(raw);
        const auto doc = QJsonDocument::fromJson(raw);
        if (!doc.isNull())
            formatted = QString::fromUtf8(doc.toJson(QJsonDocument::Indented));
        else if (formatted.isEmpty() && reply->error() != QNetworkReply::NoError)
            formatted = reply->errorString();
        emit rawProbeFinished(code, formatted);
    });
}

void EngineClient::startXenobraneBuild(const QString &bundleName, const QString &probeJsonPath,
                                       const QStringList &modelIds, int kDim, int maxConcepts,
                                       int procrustesIters, bool reuseCachedNpz,
                                       bool alsoExportV1Packs) {
    const int clampedK = std::clamp(kDim, 8, 1024);
    QJsonObject body;
    body.insert(QStringLiteral("bundle_name"), bundleName);
    if (!probeJsonPath.trimmed().isEmpty())
        body.insert(QStringLiteral("probe_json"), probeJsonPath.trimmed());
    body.insert(QStringLiteral("model_ids"), QJsonArray::fromStringList(modelIds));
    body.insert(QStringLiteral("k_dim"), clampedK);
    body.insert(QStringLiteral("max_concepts"), maxConcepts);
    body.insert(QStringLiteral("procrustes_iters"), procrustesIters);
    body.insert(QStringLiteral("reuse_cached_npz"), reuseCachedNpz);
    body.insert(QStringLiteral("also_export_v1_packs"), alsoExportV1Packs);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/build"));
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, bundleName, clampedK] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Xenobrane build failed: %1").arg(err), true);
        } else {
            emit toast(tr("Started %1D Xenobrane build '%2' (%3)")
                           .arg(clampedK)
                           .arg(bundleName, doc.object().value(QStringLiteral("job_id")).toString()),
                       false);
            pollXenobraneBuilds();
        }
    });
}

void EngineClient::runXenobraneQueryFlight(const QString &bundleId, const QString &prompt,
                                           const QStringList &modelIds, bool useCache) {
    startMultiModelFlight(bundleId, prompt, modelIds, 256, 0.7, false, useCache);
}

void EngineClient::startMultiModelFlight(const QString &bundleId, const QString &prompt,
                                         const QStringList &modelIds, int maxTokens,
                                         double temperature, bool enableThinking, bool useCache) {
    if (modelIds.isEmpty()) {
        emit toast(tr("Select at least one model to run a flight"), true);
        return;
    }

    m_flightPollTimer.stop();
    m_activeFlightJobId.clear();
    m_fetchedFlightTraceModels.clear();
    m_flightStatusInFlight = false;
    m_xenoFlightBusy = true;

    // Seed immediate UI progress state so the bottom outputs deck opens cleanly right away
    QVariantList queuedModels;
    for (const QString &mid : modelIds) {
        QVariantMap mm;
        mm.insert(QStringLiteral("model_id"), mid);
        const QVariantMap bMeta = m_backends.value(mid).toMap();
        mm.insert(QStringLiteral("display_name"), bMeta.value(QStringLiteral("display_name"), mid));
        mm.insert(QStringLiteral("state"), QStringLiteral("queued"));
        queuedModels.append(mm);
    }
    m_xenoFlightJob = {
        {QStringLiteral("bundle_id"), bundleId},
        {QStringLiteral("prompt"), prompt},
        {QStringLiteral("state"), QStringLiteral("running")},
        {QStringLiteral("progress"), 0.0},
        {QStringLiteral("stage"), tr("Starting flight across %1 model(s)…").arg(modelIds.size())},
        {QStringLiteral("models"), queuedModels},
    };
    emit xenoChanged();
    emit xenoFlightJobUpdated(m_xenoFlightJob);

    QJsonObject body;
    body.insert(QStringLiteral("bundle_id"), bundleId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("model_ids"), QJsonArray::fromStringList(modelIds));
    body.insert(QStringLiteral("max_tokens"), std::clamp(maxTokens, 16, 2048));
    body.insert(QStringLiteral("temperature"), std::clamp(temperature, 0.0, 2.0));
    body.insert(QStringLiteral("enable_thinking"), enableThinking);
    body.insert(QStringLiteral("generate_output"), true);
    body.insert(QStringLiteral("use_cache"), useCache);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/flight/start"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            m_xenoFlightBusy = false;
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_xenoFlightJob.insert(QStringLiteral("state"), QStringLiteral("error"));
            m_xenoFlightJob.insert(QStringLiteral("error"), err);
            m_xenoFlightJob.insert(QStringLiteral("stage"), tr("Error: %1").arg(err));
            emit xenoChanged();
            emit xenoFlightJobUpdated(m_xenoFlightJob);
            emit toast(tr("Multi-model flight failed: %1").arg(err), true);
            return;
        }
        m_activeFlightJobId = obj.value(QStringLiteral("job_id")).toString();
        m_flightPollErrors = 0;
        if (m_activeFlightJobId.isEmpty()) {
            m_xenoFlightBusy = false;
            m_xenoFlightJob.insert(QStringLiteral("state"), QStringLiteral("error"));
            m_xenoFlightJob.insert(QStringLiteral("error"), tr("Server returned empty flight job_id"));
            emit xenoChanged();
            emit xenoFlightJobUpdated(m_xenoFlightJob);
            emit toast(tr("Multi-model flight failed: empty job ID"), true);
            return;
        }
        m_xenoFlightJob = obj.toVariantMap();
        emit xenoChanged();
        emit xenoFlightJobUpdated(m_xenoFlightJob);
        m_flightPollTimer.start();
        pollActiveFlightJob();
    });
}

void EngineClient::pollActiveFlightJob() {
    if (m_activeFlightJobId.isEmpty() || m_flightStatusInFlight) return;
    m_flightStatusInFlight = true;

    const QString jid = m_activeFlightJobId;
    QUrl url(m_apiBaseUrl + QStringLiteral("/v1/xenobrane/flight/status"));
    QUrlQuery q;
    q.addQueryItem(QStringLiteral("job_id"), jid);
    url.setQuery(q);
    QNetworkRequest req(url);
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, jid] {
        reply->deleteLater();
        m_flightStatusInFlight = false;
        if (jid != m_activeFlightJobId) return;

        const int httpStatus = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            ++m_flightPollErrors;
            const bool fatal = (httpStatus == 404 || httpStatus == 400 || m_flightPollErrors >= 5);
            if (fatal) {
                m_flightPollTimer.stop();
                m_xenoFlightBusy = false;
                const QString err = obj.value(QStringLiteral("error")).toString(
                    httpStatus == 404 ? tr("Flight job expired or server restarted") : reply->errorString());
                m_xenoFlightJob.insert(QStringLiteral("state"), QStringLiteral("error"));
                m_xenoFlightJob.insert(QStringLiteral("error"), err);
                m_xenoFlightJob.insert(QStringLiteral("stage"), tr("Lost connection: %1").arg(err));
                emit xenoChanged();
                emit xenoFlightJobUpdated(m_xenoFlightJob);
                emit toast(tr("Multi-model flight interrupted: %1").arg(err), true);
            }
            return;
        }
        m_flightPollErrors = 0;

        m_xenoFlightJob = obj.toVariantMap();
        const QVariantList models = m_xenoFlightJob.value(QStringLiteral("models")).toList();
        for (const QVariant &mv : models) {
            const QVariantMap mm = mv.toMap();
            const QString mid = mm.value(QStringLiteral("model_id")).toString();
            const bool ready = mm.value(QStringLiteral("trace_ready")).toBool();
            if (ready && !mid.isEmpty() && !m_fetchedFlightTraceModels.contains(mid)) {
                m_fetchedFlightTraceModels.append(mid);
                fetchFlightModelTrace(jid, mid);
            }
        }

        const QString st = obj.value(QStringLiteral("state")).toString();
        const bool terminal = (st == QLatin1String("done") || st == QLatin1String("cancelled") ||
                               st == QLatin1String("error"));
        if (terminal) {
            m_flightPollTimer.stop();
            m_xenoFlightBusy = false;
            int okCount = 0;
            int errCount = 0;
            for (const QVariant &mv : models) {
                const QString mst = mv.toMap().value(QStringLiteral("state")).toString();
                if (mst == QLatin1String("done")) ++okCount;
                else if (mst == QLatin1String("error")) ++errCount;
            }
            if (st == QLatin1String("cancelled")) {
                emit toast(tr("Multi-model flight stopped (%1/%2 completed)")
                               .arg(okCount)
                               .arg(models.size()),
                           false);
            } else if (st == QLatin1String("error")) {
                emit toast(tr("Multi-model flight error: %1")
                               .arg(obj.value(QStringLiteral("error")).toString()),
                           true);
            } else {
                emit toast(errCount > 0
                               ? tr("Flight finished: %1 succeeded, %2 failed")
                                     .arg(okCount)
                                     .arg(errCount)
                               : tr("Completed multi-model flight across %1 model(s)").arg(okCount),
                           errCount > 0 && okCount == 0);
            }
            pollStatus();
        }

        emit xenoChanged();
        emit xenoFlightJobUpdated(m_xenoFlightJob);
    });
}

void EngineClient::fetchFlightModelTrace(const QString &jobId, const QString &modelId) {
    QUrl url(m_apiBaseUrl + QStringLiteral("/v1/xenobrane/flight/trace"));
    QUrlQuery q;
    q.addQueryItem(QStringLiteral("job_id"), jobId);
    q.addQueryItem(QStringLiteral("model_id"), modelId);
    url.setQuery(q);
    QNetworkRequest req(url);
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, jobId] {
        reply->deleteLater();
        if (jobId != m_activeFlightJobId) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            return;
        }
        emit xenoModelTraceReady(obj.value(QStringLiteral("bundle_id")).toString(),
                                 obj.value(QStringLiteral("prompt")).toString(),
                                 obj.value(QStringLiteral("k_dim")).toInt(),
                                 obj.value(QStringLiteral("trace")).toObject().toVariantMap());
    });
}

void EngineClient::cancelMultiModelFlight() {
    if (m_activeFlightJobId.isEmpty()) {
        if (m_xenoFlightBusy) {
            m_flightPollTimer.stop();
            m_xenoFlightBusy = false;
            emit xenoChanged();
        }
        return;
    }
    const QString jid = m_activeFlightJobId;
    QJsonObject body;
    body.insert(QStringLiteral("job_id"), jid);
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/flight/cancel"));
    req.setTransferTimeout(10000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, jid] {
        reply->deleteLater();
        if (jid != m_activeFlightJobId) return;
        const int httpStatus = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        if (reply->error() != QNetworkReply::NoError || httpStatus == 404) {
            m_flightPollTimer.stop();
            m_xenoFlightBusy = false;
            m_xenoFlightJob.insert(QStringLiteral("state"), QStringLiteral("cancelled"));
            emit xenoChanged();
            emit xenoFlightJobUpdated(m_xenoFlightJob);
        }
    });
    emit toast(tr("Stopping multi-model flight…"), false);
}

void EngineClient::portXenobranePins(const QString &bundleId, const QVariantList &pins,
                                     const QStringList &targetModelIds, int layerStart,
                                     int layerEnd, bool refineExactOnLoad, bool applyIfLoaded) {
    m_xenoPortBusy = true;
    emit xenoChanged();

    QJsonObject body;
    body.insert(QStringLiteral("bundle_id"), bundleId);
    body.insert(QStringLiteral("pins"), QJsonArray::fromVariantList(pins));
    body.insert(QStringLiteral("target_model_ids"), QJsonArray::fromStringList(targetModelIds));
    body.insert(QStringLiteral("layer_start"), layerStart);
    body.insert(QStringLiteral("layer_end"), layerEnd);
    body.insert(QStringLiteral("refine_exact_on_load"), refineExactOnLoad);
    body.insert(QStringLiteral("apply_if_loaded"), applyIfLoaded);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/xenobrane/port_pins"));
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        m_xenoPortBusy = false;
        emit xenoChanged();

        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Port pins failed: %1").arg(err), true);
            return;
        }
        const QVariantMap resMap = obj.toVariantMap();
        // Update local armed lock counts immediately before next /status poll.
        for (const QVariant &tv : resMap.value(QStringLiteral("targets")).toList()) {
            const QVariantMap tm = tv.toMap();
            const QString mid = tm.value(QStringLiteral("model_id")).toString();
            const int cnt = tm.value(QStringLiteral("ported_count")).toInt();
            if (m_backends.contains(mid)) {
                QVariantMap b = m_backends.value(mid).toMap();
                b.insert(QStringLiteral("armed_sculpt_locks"), cnt);
                m_backends.insert(mid, b);
            }
            emit sculptLocksReady(mid, tm.value(QStringLiteral("locks")).toList());
        }
        emit statusChanged();
        emit xenoPinsPorted(resMap);
        emit toast(tr("Ported Xenobrane pins to %1 target model(s)")
                       .arg(resMap.value(QStringLiteral("targets")).toList().size()),
                   false);
        pollStatus();
    });
}

void EngineClient::fetchConceptLibrary(const QString &modelId) {
    if (modelId.isEmpty()) return;
    const QString path = QStringLiteral("/v1/concepts/library?model=") +
                         QString::fromUtf8(QUrl::toPercentEncoding(modelId));
    QNetworkRequest req = makeJsonRequest(path);
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (obj.value(QStringLiteral("ok")).toBool(true)) {
            emit conceptLibraryLoaded(modelId, obj.toVariantMap());
        }
    });
}

void EngineClient::decomposeConceptPrompt(const QString &modelId, const QString &prompt,
                                          bool harvestToPool) {
    if (modelId.isEmpty() || prompt.trimmed().isEmpty()) return;
    if (++m_conceptBusyCount == 1) emit conceptLibraryBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("harvest_to_pool"), harvestToPool);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/concepts/decompose"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (--m_conceptBusyCount <= 0) {
            m_conceptBusyCount = 0;
            emit conceptLibraryBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Concept decompose failed: %1").arg(err), true);
            return;
        }
        const QVariantMap vm = obj.toVariantMap();
        emit conceptDecomposed(modelId, vm);
        const double unexp = obj.value(QStringLiteral("mean_unexplained_share")).toDouble(0.0) * 100.0;
        const int added = obj.value(QStringLiteral("pool_appended")).toInt(0);
        emit toast(tr("Decomposed prompt on %1 · %2% unexplained · +%3 to uncharted pool")
                       .arg(modelId)
                       .arg(unexp, 0, 'f', 1)
                       .arg(added),
                   false);
        fetchConceptLibrary(modelId);
    });
}

void EngineClient::harvestConceptAtoms(const QString &modelId, int maxNewAtoms) {
    if (modelId.isEmpty()) return;
    if (++m_conceptBusyCount == 1) emit conceptLibraryBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("max_new_atoms"), std::clamp(maxNewAtoms, 1, 128));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/concepts/harvest"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (--m_conceptBusyCount <= 0) {
            m_conceptBusyCount = 0;
            emit conceptLibraryBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Concept harvest failed: %1").arg(err), true);
            return;
        }
        const QVariantMap vm = obj.toVariantMap();
        emit conceptHarvested(modelId, vm);
        const int nNew = obj.value(QStringLiteral("new_atoms_added")).toInt(0);
        const int nTot = obj.value(QStringLiteral("total_atoms")).toInt(0);
        emit toast(tr("Harvested +%1 new concept atom(s) on %2 (%3 total)").arg(nNew).arg(modelId).arg(nTot), false);
        fetchConceptLibrary(modelId);
    });
}

void EngineClient::autointerpConceptAtoms(const QString &modelId, const QStringList &atomIds,
                                          const QString &describerModel) {
    if (modelId.isEmpty()) return;
    if (++m_conceptBusyCount == 1) emit conceptLibraryBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    if (!atomIds.isEmpty())
        body.insert(QStringLiteral("atom_ids"), QJsonArray::fromStringList(atomIds));
    if (!describerModel.trimmed().isEmpty())
        body.insert(QStringLiteral("describer_model"), describerModel.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/concepts/autointerp"));
    req.setTransferTimeout(300000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (--m_conceptBusyCount <= 0) {
            m_conceptBusyCount = 0;
            emit conceptLibraryBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Autointerp falsification failed: %1").arg(err), true);
            return;
        }
        const QVariantMap vm = obj.toVariantMap();
        emit conceptAutointerped(modelId, vm);
        const int ver = obj.value(QStringLiteral("verified_count")).toInt(0);
        const int xeno = obj.value(QStringLiteral("xeno_count")).toInt(0);
        emit toast(tr("Falsified labels on %1 · %2 verified · %3 ξ-xeno").arg(modelId).arg(ver).arg(xeno), false);
        fetchConceptLibrary(modelId);
    });
}

void EngineClient::verifyConceptKnockout(const QString &modelId, const QString &atomId,
                                         const QString &prompt, int pos) {
    if (modelId.isEmpty() || atomId.isEmpty()) return;
    if (++m_conceptBusyCount == 1) emit conceptLibraryBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("atom_id"), atomId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("pos"), pos);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/concepts/knockout_verify"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, atomId] {
        reply->deleteLater();
        if (--m_conceptBusyCount <= 0) {
            m_conceptBusyCount = 0;
            emit conceptLibraryBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Knockout verify (%1) failed: %2").arg(atomId, err), true);
            return;
        }
        const QVariantMap vm = obj.toVariantMap();
        emit conceptKnockoutVerified(modelId, vm);
        const bool verified = obj.value(QStringLiteral("causal_verified")).toBool(false);
        const double ratio = obj.value(QStringLiteral("causal_ratio")).toDouble(0.0);
        emit toast(tr("Knockout %1: %2 (causal ratio %3×)")
                       .arg(atomId, verified ? tr("CAUSAL VERIFIED") : tr("sub-threshold"))
                       .arg(ratio, 0, 'f', 2),
                   false);
        fetchConceptLibrary(modelId);
    });
}

void EngineClient::projectConceptToXenobrane(const QString &modelId, const QString &atomId,
                                             const QString &bundleId) {
    if (modelId.isEmpty() || atomId.isEmpty()) return;
    if (++m_conceptBusyCount == 1) emit conceptLibraryBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("atom_id"), atomId);
    if (!bundleId.trimmed().isEmpty())
        body.insert(QStringLiteral("bundle_id"), bundleId.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/concepts/project_xenobrane"));
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, atomId] {
        reply->deleteLater();
        if (--m_conceptBusyCount <= 0) {
            m_conceptBusyCount = 0;
            emit conceptLibraryBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Xenobrane projection (%1) failed: %2").arg(atomId, err), true);
            return;
        }
        const QVariantMap vm = obj.toVariantMap();
        emit conceptProjectedToXenobrane(modelId, vm);
        const double oob = obj.value(QStringLiteral("out_of_brane_ratio")).toDouble(0.0) * 100.0;
        const int kDim = obj.value(QStringLiteral("k_dim")).toInt(0);
        emit toast(tr("Projected %1 → %2D Xenobrane · OOB %3%")
                       .arg(atomId)
                       .arg(kDim)
                       .arg(oob, 0, 'f', 1),
                   false);
        fetchConceptLibrary(modelId);
    });
}

void EngineClient::fetchLoomSessions(const QString &modelId) {
    if (modelId.isEmpty()) return;
    const QString path = QStringLiteral("/v1/loom/sessions?model=") +
                         QString::fromUtf8(QUrl::toPercentEncoding(modelId));
    QNetworkRequest req = makeJsonRequest(path);
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        QVariantList sessions;
        if (doc.isArray()) {
            sessions = doc.array().toVariantList();
        } else if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            if (!obj.value(QStringLiteral("ok")).toBool(true)) return;
            sessions = obj.value(QStringLiteral("sessions")).toArray().toVariantList();
        }
        emit loomSessionsLoaded(modelId, sessions);
    });
}

void EngineClient::fetchLoomSession(const QString &sessionId) {
    if (sessionId.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    const QString path = QStringLiteral("/v1/loom/session/") +
                         QString::fromUtf8(QUrl::toPercentEncoding(sessionId.trimmed()));
    QNetworkRequest req = makeJsonRequest(path);
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, sessionId] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom session %1 load failed: %2").arg(sessionId, err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
    });
}

void EngineClient::analyzeLoomPrompt(const QString &modelId, const QString &prompt,
                                     int generateTokens, double temperature,
                                     const QString &promptMode) {
    if (modelId.isEmpty() || prompt.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt"), prompt);
    body.insert(QStringLiteral("prompt_mode"),
                promptMode.trimmed().toLower() == QStringLiteral("raw")
                    ? QStringLiteral("raw")
                    : QStringLiteral("chat"));
    body.insert(QStringLiteral("generate_tokens"), std::clamp(generateTokens, 0, 2048));
    body.insert(QStringLiteral("temperature"), std::clamp(temperature, 0.0, 2.0));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/analyze"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom analyze failed: %1").arg(err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        if (mid.isEmpty()) mid = modelId;
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        const int nNodes = sessObj.value(QStringLiteral("nodes")).toArray().size();
        emit toast(tr("Seeded Loom session on %1 (%2 node%3)")
                       .arg(mid)
                       .arg(nNodes)
                       .arg(nNodes == 1 ? QString() : QStringLiteral("s")),
                   false);
        fetchLoomSessions(mid);
    });
}

void EngineClient::forkLoomBranch(const QString &sessionId, const QString &parentNodeId,
                                  int forkPos, const QString &op, const QString &targetLabel,
                                  const QString &targetAtomId, int forcedTokenId,
                                  double strength, int maxTokens, bool includeRandomControl,
                                  bool analyzeChild) {
    if (sessionId.trimmed().isEmpty() || parentNodeId.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("parent_node_id"), parentNodeId.trimmed());
    body.insert(QStringLiteral("fork_pos"), forkPos);
    body.insert(QStringLiteral("op"), op);
    body.insert(QStringLiteral("target_label"), targetLabel);
    body.insert(QStringLiteral("target_atom_id"), targetAtomId);
    body.insert(QStringLiteral("forced_token_id"), forcedTokenId);
    body.insert(QStringLiteral("strength"), strength);
    body.insert(QStringLiteral("max_tokens"), std::clamp(maxTokens, 1, 2048));
    body.insert(QStringLiteral("include_random_control"), includeRandomControl);
    body.insert(QStringLiteral("analyze_child"), analyzeChild);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/fork"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, op, forkPos] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom fork (%1) failed: %2").arg(op, err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("Forked %1 @t%2 (%3 nodes)")
                       .arg(op)
                       .arg(forkPos)
                       .arg(sessObj.value(QStringLiteral("nodes")).toArray().size()),
                   false);
    });
}

void EngineClient::continueLoomFollowUp(const QString &sessionId, const QString &parentNodeId,
                                        const QString &userMessage, int maxTokens,
                                        double temperature, bool analyzeChild) {
    if (sessionId.trimmed().isEmpty() || parentNodeId.trimmed().isEmpty() ||
        userMessage.trimmed().isEmpty()) {
        return;
    }
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("parent_node_id"), parentNodeId.trimmed());
    body.insert(QStringLiteral("user_message"), userMessage);
    body.insert(QStringLiteral("max_tokens"), std::clamp(maxTokens, 1, 2048));
    body.insert(QStringLiteral("temperature"), std::clamp(temperature, 0.0, 2.0));
    body.insert(QStringLiteral("analyze_child"), analyzeChild);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/continue"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, parentNodeId] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom follow-up failed: %1").arg(err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("Branched follow-up off %1 (%2 nodes)")
                       .arg(parentNodeId)
                       .arg(sessObj.value(QStringLiteral("nodes")).toArray().size()),
                   false);
    });
}

void EngineClient::rolloutLoomBranches(const QString &sessionId, const QString &parentNodeId,
                                       int forkPos, int count, int maxTokens, double temperature,
                                       bool analyzeChildren) {
    if (sessionId.trimmed().isEmpty() || parentNodeId.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    const int nRoll = std::clamp(count, 1, 8);
    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("parent_node_id"), parentNodeId.trimmed());
    body.insert(QStringLiteral("fork_pos"), forkPos);
    body.insert(QStringLiteral("count"), nRoll);
    body.insert(QStringLiteral("max_tokens"), std::clamp(maxTokens, 1, 2048));
    body.insert(QStringLiteral("temperature"), std::clamp(temperature, 0.0, 2.0));
    body.insert(QStringLiteral("analyze_children"), analyzeChildren);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/rollout"));
    req.setTransferTimeout(240000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, nRoll] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom rollout failed: %1").arg(err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("Rolled out ×%1 branches (%2 nodes)")
                       .arg(nRoll)
                       .arg(sessObj.value(QStringLiteral("nodes")).toArray().size()),
                   false);
    });
}

void EngineClient::injectLoomBranch(const QString &sessionId, const QString &parentNodeId,
                                    int forkPos, const QString &injectedText, int maxTokens,
                                    double temperature, bool isEdit, bool analyzeChild) {
    if (sessionId.trimmed().isEmpty() || parentNodeId.trimmed().isEmpty() ||
        injectedText.trimmed().isEmpty()) {
        return;
    }
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    const QString opStr = isEdit ? QStringLiteral("edit") : QStringLiteral("inject");
    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("parent_node_id"), parentNodeId.trimmed());
    body.insert(QStringLiteral("fork_pos"), forkPos);
    body.insert(QStringLiteral("op"), opStr);
    body.insert(QStringLiteral("injected_text"), injectedText);
    body.insert(QStringLiteral("target_label"), injectedText);
    body.insert(QStringLiteral("max_tokens"), std::clamp(maxTokens, 0, 2048));
    body.insert(QStringLiteral("temperature"), std::clamp(temperature, 0.0, 2.0));
    body.insert(QStringLiteral("include_random_control"), false);
    body.insert(QStringLiteral("analyze_child"), analyzeChild);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/fork"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, isEdit] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom %1 failed: %2").arg(isEdit ? tr("rewrite") : tr("inject"), err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("%1 branch saved (%2 nodes)")
                       .arg(isEdit ? tr("Edited") : tr("Injected"))
                       .arg(sessObj.value(QStringLiteral("nodes")).toArray().size()),
                   false);
    });
}

void EngineClient::toggleLoomBookmark(const QString &sessionId, const QString &nodeId) {
    if (sessionId.trimmed().isEmpty() || nodeId.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("node_id"), nodeId.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/bookmark"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, nodeId] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom bookmark (%1) failed: %2").arg(nodeId, err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("Toggled bookmark on %1").arg(nodeId), false);
    });
}

void EngineClient::pruneLoomNode(const QString &sessionId, const QString &nodeId) {
    if (sessionId.trimmed().isEmpty() || nodeId.trimmed().isEmpty()) return;
    if (++m_loomBusyCount == 1) emit loomBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("node_id"), nodeId.trimmed());

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/prune"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, nodeId] {
        reply->deleteLater();
        if (--m_loomBusyCount <= 0) {
            m_loomBusyCount = 0;
            emit loomBusyChanged();
        }
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Loom prune (%1) failed: %2").arg(nodeId, err), true);
            return;
        }
        const QJsonObject sessObj = obj.value(QStringLiteral("session")).isObject()
                                        ? obj.value(QStringLiteral("session")).toObject()
                                        : obj;
        const QString mid = sessObj.value(QStringLiteral("model_id")).toString();
        emit loomSessionUpdated(mid, sessObj.toVariantMap());
        emit toast(tr("Pruned branch %1").arg(nodeId), false);
    });
}

void EngineClient::exportLoomChainToAutobrane(const QString &sessionId, const QString &nodeId) {
    if (sessionId.trimmed().isEmpty() || nodeId.trimmed().isEmpty()) return;
    if (m_loomAutobraneBusy) return;
    m_loomAutobraneBusy = true;
    emit loomAutobraneBusyChanged();

    QJsonObject body;
    body.insert(QStringLiteral("session_id"), sessionId.trimmed());
    body.insert(QStringLiteral("node_id"), nodeId.trimmed());
    body.insert(QStringLiteral("max_tokens"), 2048);
    body.insert(QStringLiteral("format"), QStringLiteral("binary"));

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/loom/to_autobrane"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, nodeId] {
        reply->deleteLater();
        m_loomAutobraneBusy = false;
        emit loomAutobraneBusyChanged();

        const QByteArray raw = reply->readAll();
        if (reply->error() != QNetworkReply::NoError) {
            const auto doc = QJsonDocument::fromJson(raw);
            const QString err = doc.isObject()
                                    ? doc.object().value(QStringLiteral("error")).toString(reply->errorString())
                                    : reply->errorString();
            emit toast(tr("Move to Autobrane (%1) failed: %2").arg(nodeId, err), true);
            return;
        }

        // Expect binary ABFL frame: "ABFL" + uint32 LE meta_len + JSON meta + raw BF16 [T, num_taps, H].
        if (raw.size() >= 8 && raw.startsWith("ABFL")) {
            const quint32 metaLen =
                (static_cast<quint32>(static_cast<unsigned char>(raw[4]))) |
                (static_cast<quint32>(static_cast<unsigned char>(raw[5])) << 8) |
                (static_cast<quint32>(static_cast<unsigned char>(raw[6])) << 16) |
                (static_cast<quint32>(static_cast<unsigned char>(raw[7])) << 24);
            if (static_cast<qsizetype>(8 + metaLen) > raw.size()) {
                emit toast(tr("Move to Autobrane failed: truncated flight header"), true);
                return;
            }
            const auto doc = QJsonDocument::fromJson(raw.mid(8, static_cast<qsizetype>(metaLen)));
            const QJsonObject metaObj = doc.object();
            if (!metaObj.value(QStringLiteral("ok")).toBool(false)) {
                const QString err = metaObj.value(QStringLiteral("error")).toString(tr("invalid flight payload"));
                emit toast(tr("Move to Autobrane (%1) failed: %2").arg(nodeId, err), true);
                return;
            }
            const QByteArray bf16 = raw.mid(static_cast<qsizetype>(8 + metaLen));
            const QString mid = metaObj.value(QStringLiteral("model_id")).toString();
            const int nTok = metaObj.value(QStringLiteral("num_tokens")).toInt();
            const int nSeg = metaObj.value(QStringLiteral("segments")).toArray().size();
            emit loomAutobraneFlightReady(mid, metaObj.toVariantMap(), bf16);
            emit toast(tr("Moved Loom chain (%1 tok · %2 %3) to Autobrane")
                           .arg(nTok)
                           .arg(nSeg)
                           .arg(nSeg == 1 ? tr("step") : tr("steps")),
                       false);
            return;
        }

        // Fallback error JSON parsing
        const auto doc = QJsonDocument::fromJson(raw);
        const QString err = doc.isObject()
                                ? doc.object().value(QStringLiteral("error")).toString(tr("unexpected response"))
                                : tr("unexpected response format");
        emit toast(tr("Move to Autobrane (%1) failed: %2").arg(nodeId, err), true);
    });
}

void EngineClient::injectLoomSessionForTest(const QString &modelId, const QVariantMap &session) {
    emit loomSessionUpdated(modelId, session);
}

void EngineClient::injectLoomAutobraneFlightForTest(const QString &modelId, const QVariantMap &meta,
                                                   const QByteArray &bf16Taps) {
    emit loomAutobraneFlightReady(modelId, meta, bf16Taps);
}

void EngineClient::runSwapPatch(const QString &modelId, const QString &donorPrompt,
                                const QString &receiverPrompt, const QString &direction,
                                const QString &subspaceMode, int layerStride) {
    if (modelId.trimmed().isEmpty() || donorPrompt.trimmed().isEmpty() ||
        receiverPrompt.trimmed().isEmpty()) {
        return;
    }
    m_swapBusy = true;
    emit lensBusyChanged();

    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("donor_prompt"), donorPrompt},
        {QStringLiteral("receiver_prompt"), receiverPrompt},
        {QStringLiteral("direction"), direction},
        {QStringLiteral("subspace_mode"), subspaceMode},
        {QStringLiteral("layer_stride"), layerStride},
        {QStringLiteral("max_positions"), 32},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/swap"));
    req.setTransferTimeout(240000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_swapBusy = false;
        emit lensBusyChanged();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Swap patching failed: %1").arg(err), true);
            return;
        }
        emit swapPatchReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::inspectSwapCell(const QString &modelId, const QString &donorPrompt,
                                   const QString &receiverPrompt, const QString &direction,
                                   const QString &subspaceMode, int layer, int pos,
                                   bool armSculptPin, double pinStrength) {
    if (modelId.trimmed().isEmpty() || donorPrompt.trimmed().isEmpty() ||
        receiverPrompt.trimmed().isEmpty()) {
        return;
    }
    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("donor_prompt"), donorPrompt},
        {QStringLiteral("receiver_prompt"), receiverPrompt},
        {QStringLiteral("direction"), direction},
        {QStringLiteral("subspace_mode"), subspaceMode},
        {QStringLiteral("layer"), layer},
        {QStringLiteral("pos"), pos},
        {QStringLiteral("max_positions"), 32},
        {QStringLiteral("top_k"), 8},
        {QStringLiteral("arm_sculpt_pin"), armSculptPin},
        {QStringLiteral("pin_strength"), pinStrength},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/swap_cell"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, armSculptPin] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Swap cell inspect failed: %1").arg(err), true);
            return;
        }
        emit swapCellInspected(modelId, obj.toVariantMap());
        if (armSculptPin && obj.value(QStringLiteral("pin_armed")).toBool(false)) {
            fetchSculptLocks(modelId);
            emit toast(tr("Armed causal diff pin: %1")
                           .arg(obj.value(QStringLiteral("pin_label")).toString()),
                       false);
        }
    });
}

void EngineClient::runLogitRace(const QString &modelId, const QString &prompt, int tokenPos,
                                const QVariantList &candidateIds) {
    if (modelId.trimmed().isEmpty() || prompt.trimmed().isEmpty()) return;
    m_raceBusy = true;
    emit lensBusyChanged();

    QJsonArray cands;
    for (const auto &v : candidateIds) cands.append(v.toInt());
    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("prompt"), prompt},
        {QStringLiteral("token_pos"), tokenPos},
        {QStringLiteral("candidate_ids"), cands},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/race"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_raceBusy = false;
        emit lensBusyChanged();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Logit Race failed: %1").arg(err), true);
            return;
        }
        emit logitRaceReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::runThoughtChain(const QString &modelId, const QString &prompt, int maxThoughts,
                                   bool includeXiAtoms, int targetTokenId) {
    if (modelId.trimmed().isEmpty() || prompt.trimmed().isEmpty()) return;
    m_thoughtChainBusy = true;
    emit lensBusyChanged();

    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("prompt"), prompt},
        {QStringLiteral("max_thoughts"), std::clamp(maxThoughts, 2, 14)},
        {QStringLiteral("include_xi_atoms"), includeXiAtoms},
        {QStringLiteral("target_token_id"), targetTokenId},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lens/thought_chain"));
    req.setTransferTimeout(240000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_thoughtChainBusy = false;
        emit lensBusyChanged();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Thought Chain failed: %1").arg(err), true);
            return;
        }
        emit thoughtChainReady(modelId, obj.toVariantMap());
    });
}

void EngineClient::fetchSpaceAtoms(const QString &modelId, int maxAtoms) {
    if (modelId.trimmed().isEmpty()) return;
    const QString path = QStringLiteral("/v1/concepts/space_atoms?model=%1&max_atoms=%2")
                             .arg(modelId)
                             .arg(std::clamp(maxAtoms, 1, 256));
    QNetworkRequest req = makeJsonRequest(path);
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (!obj.value(QStringLiteral("ok")).toBool(false)) return;
        emit spaceAtomsReady(modelId, obj.value(QStringLiteral("atoms")).toArray().toVariantList());
    });
}

void EngineClient::injectSwapForTest(const QString &modelId, const QVariantMap &result) {
    emit swapPatchReady(modelId, result);
}
void EngineClient::injectLogitRaceForTest(const QString &modelId, const QVariantMap &result) {
    emit logitRaceReady(modelId, result);
}
void EngineClient::injectThoughtChainForTest(const QString &modelId, const QVariantMap &result) {
    emit thoughtChainReady(modelId, result);
}
void EngineClient::injectSpaceAtomsForTest(const QString &modelId, const QVariantList &atoms) {
    emit spaceAtomsReady(modelId, atoms);
}

void EngineClient::fetchChoirState() {
    if (m_choirStateInFlight)
        return;
    m_choirStateInFlight = true;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/state"));
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_choirStateInFlight = false;
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject())
            ingestChoirStateJson(doc.object());
    });
}

void EngineClient::fetchChoirCheckpoints() {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/checkpoints"));
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject()) {
            m_choirCheckpoints =
                doc.object().value(QStringLiteral("checkpoints")).toArray().toVariantList();
            emit choirChanged();
        }
    });
}

void EngineClient::patchChoirControl(const QVariantMap &patch) {
    // Optimistically reflect local state so interactive toggles respond instantly.
    for (auto it = patch.constBegin(); it != patch.constEnd(); ++it)
        m_choirState.insert(it.key(), it.value());
    emit choirChanged();

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/control"));
    QNetworkReply *reply =
        m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(patch)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError && doc.isObject())
            ingestChoirStateJson(doc.object());
    });
}

void EngineClient::runBraidWeave(const QVariantMap &reqMap) {
    m_choirBusy = true;
    emit choirChanged();
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/weave"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply =
        m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(reqMap)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        m_choirBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Choir weave failed: %1").arg(reply->errorString()), true);
        } else if (doc.isObject()) {
            const QVariantMap m = doc.object().toVariantMap();
            m_choirWeaveResult = m;
            if (m.contains(QStringLiteral("link_mass")))
                m_choirLinkMass = m.value(QStringLiteral("link_mass")).toMap();
        }
        emit choirChanged();
    });
}

void EngineClient::runBraidSelves(const QVariantMap &reqMap) {
    m_choirBusy = true;
    emit choirChanged();
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/selves"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply =
        m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(reqMap)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        m_choirBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Choir selves probe failed: %1").arg(reply->errorString()), true);
        } else if (doc.isObject()) {
            m_choirSelvesResult = doc.object().toVariantMap();
            if (m_choirSelvesResult.contains(QStringLiteral("link_mass")))
                m_choirLinkMass = m_choirSelvesResult.value(QStringLiteral("link_mass")).toMap();
        }
        emit choirChanged();
    });
}

void EngineClient::runBraidLesion(const QVariantMap &reqMap) {
    m_choirBusy = true;
    emit choirChanged();
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/lesion"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply =
        m_net.post(req, QJsonDocument(QJsonObject::fromVariantMap(reqMap)).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        m_choirBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Choir lesion matrix failed: %1").arg(reply->errorString()), true);
        } else if (doc.isObject()) {
            m_choirLesionResult = doc.object().toVariantMap();
        }
        emit choirChanged();
    });
}

void EngineClient::switchChoirCheckpoint(const QString &revision) {
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/choir/switch"));
    QJsonObject body{{QStringLiteral("revision"), revision}};
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, revision] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            emit toast(tr("Checkpoint switch failed: %1").arg(reply->errorString()), true);
        } else {
            emit toast(tr("Switched Choir checkpoint -> %1").arg(revision), false);
            fetchChoirState();
        }
    });
}

// ── Universal PEFT LoRA Adapter Management (/v1/lora*) ──────────────────────────────────────────

QVariantMap EngineClient::loraStateFor(const QString &modelId) const {
    return m_loraByModel.value(modelId).toMap();
}

void EngineClient::ingestLoraJson(const QString &modelId, const QJsonObject &obj) {
    if (modelId.isEmpty()) return;
    m_loraByModel.insert(modelId, obj.toVariantMap());
    emit loraChanged();
}

void EngineClient::fetchLora(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lora?model=") + modelId);
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (doc.isObject() && doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestLoraJson(modelId, doc.object());
        }
    });
}

void EngineClient::loadLora(const QString &modelId, const QString &path, double scale,
                            const QString &mode, const QString &dtype, bool reload) {
    if (modelId.isEmpty()) return;
    m_loraBusy = true;
    emit loraChanged();

    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("path"), path},
        {QStringLiteral("scale"), scale},
        {QStringLiteral("mode"), mode},
        {QStringLiteral("dtype"), dtype},
        {QStringLiteral("save_config"), true},
        {QStringLiteral("reload"), reload},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lora/load"));
    req.setTransferTimeout(300000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_loraBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("LoRA load failed on %1: %2").arg(modelId, err), true);
            emit loraChanged();
            return;
        }
        ingestLoraJson(modelId, doc.object());
        const bool live = doc.object().value(QStringLiteral("applied_live")).toBool(false);
        const bool rel = doc.object().value(QStringLiteral("reloaded")).toBool(false);
        const QString nm = doc.object().value(QStringLiteral("active")).toObject()
                               .value(QStringLiteral("name")).toString();
        emit toast(tr("LoRA %1 on %2 (%3)")
                       .arg(nm.isEmpty() ? tr("configured") : nm, modelId,
                            live ? tr("live") : (rel ? tr("reloaded") : tr("saved"))),
                   false);
        pollStatus();
        pollHardware();
    });
}

void EngineClient::setLoraScale(const QString &modelId, double scale, bool saveConfig) {
    if (modelId.isEmpty()) return;
    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("scale"), scale},
        {QStringLiteral("save_config"), saveConfig},
    };
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lora/scale"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() == QNetworkReply::NoError &&
            doc.object().value(QStringLiteral("ok")).toBool(false)) {
            ingestLoraJson(modelId, doc.object());
            pollStatus();
        }
    });
}

void EngineClient::unloadLora(const QString &modelId) {
    if (modelId.isEmpty()) return;
    m_loraBusy = true;
    emit loraChanged();
    QJsonObject body{{QStringLiteral("model"), modelId}, {QStringLiteral("save_config"), true}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lora/unload"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_loraBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("LoRA unload failed on %1: %2").arg(modelId, err), true);
            emit loraChanged();
            return;
        }
        ingestLoraJson(modelId, doc.object());
        emit toast(tr("Cleared LoRA on %1").arg(modelId), false);
        pollStatus();
        pollHardware();
    });
}

void EngineClient::downloadLora(const QString &modelId, const QString &repoId, const QString &hfToken) {
    if (modelId.isEmpty() || repoId.trimmed().isEmpty()) return;
    QJsonObject body{
        {QStringLiteral("model"), modelId},
        {QStringLiteral("repo_id"), repoId.trimmed()},
        {QStringLiteral("auto_select"), true},
    };
    if (!hfToken.trimmed().isEmpty()) {
        body.insert(QStringLiteral("hf_token"), hfToken.trimmed());
    }
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/lora/download"));
    req.setTransferTimeout(20000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, repoId] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (reply->error() != QNetworkReply::NoError ||
            !doc.object().value(QStringLiteral("ok")).toBool(false)) {
            const QString err = doc.object().value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("LoRA download failed: %1").arg(err), true);
            return;
        }
        emit toast(tr("Downloading LoRA %1 for %2").arg(repoId.trimmed(), modelId), false);
        pollSetupJobs();
    });
}

QVariantMap EngineClient::controlBraneStateFor(const QString &modelId) const {
    return m_controlBraneByModel.value(modelId).toMap();
}

QVariantList EngineClient::discoverControlBranes() const {
    QVariantList out;
    const QString root = QDir::homePath() + QStringLiteral("/.local/share/autobrane/control_branes");
    QDir rootDir(root);
    if (!rootDir.exists()) return out;

    QStringList stack{root};
    while (!stack.isEmpty()) {
        const QString cur = stack.takeLast();
        QDir d(cur);
        for (const QFileInfo &sub : d.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            if (sub.fileName() == QLatin1String("cache")) continue;
            stack.append(sub.absoluteFilePath());
        }
        for (const QFileInfo &fi :
             d.entryInfoList(QStringList{QStringLiteral("*.cbrane.json")}, QDir::Files, QDir::Time)) {
            QVariantMap m;
            m.insert(QStringLiteral("name"), fi.completeBaseName().replace(QStringLiteral(".cbrane"), QString()));
            m.insert(QStringLiteral("folder"), fi.dir().dirName());
            m.insert(QStringLiteral("path"), fi.absoluteFilePath());
            m.insert(QStringLiteral("size_kb"), double(fi.size()) / 1024.0);
            out.append(m);
        }
    }
    return out;
}

void EngineClient::fetchControlBrane(const QString &modelId) {
    if (modelId.isEmpty()) return;
    QNetworkRequest req(QUrl(m_apiBaseUrl + QStringLiteral("/v1/control_brane?model=") + modelId));
    req.setTransferTimeout(5000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        if (!obj.value(QStringLiteral("ok")).toBool(false)) return;
        QVariantMap st = obj.toVariantMap();
        const QVariantMap prev = m_controlBraneByModel.value(modelId).toMap();
        if (prev.contains(QStringLiteral("path")) && st.value(QStringLiteral("active")).toBool()) {
            st.insert(QStringLiteral("path"), prev.value(QStringLiteral("path")));
        }
        m_controlBraneByModel.insert(modelId, st);
        emit controlBraneChanged();
    });
}

void EngineClient::loadControlBraneFile(const QString &modelId, const QString &path, double scale) {
    if (modelId.isEmpty() || path.trimmed().isEmpty()) return;
    QFile f(path.trimmed());
    if (!f.open(QIODevice::ReadOnly)) {
        emit toast(tr("Cannot read Control-Brane file: %1").arg(path), true);
        return;
    }
    QJsonParseError err{};
    const auto doc = QJsonDocument::fromJson(f.readAll(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        emit toast(tr("Invalid Control-Brane JSON: %1").arg(err.errorString()), true);
        return;
    }
    QJsonObject body = doc.object();
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("scale"), scale);

    m_controlBraneBusy = true;
    emit controlBraneChanged();

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/control_brane"));
    req.setTransferTimeout(30000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, path] {
        reply->deleteLater();
        m_controlBraneBusy = false;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString msg = obj.value(QStringLiteral("error")).toString(reply->errorString());
            emit toast(tr("Control-Brane mount failed on %1: %2").arg(modelId, msg), true);
            emit controlBraneChanged();
            return;
        }
        QVariantMap st = obj.toVariantMap();
        st.insert(QStringLiteral("path"), path);
        m_controlBraneByModel.insert(modelId, st);
        emit controlBraneChanged();
        emit toast(tr("Mounted Control-Brane %1 on %2 (α=%3)")
                       .arg(st.value(QStringLiteral("name")).toString(), modelId)
                       .arg(st.value(QStringLiteral("scale")).toDouble(), 0, 'f', 2),
                   false);
    });
}

void EngineClient::setControlBraneScale(const QString &modelId, double scale) {
    if (modelId.isEmpty()) return;
    QJsonObject body{{QStringLiteral("model"), modelId}, {QStringLiteral("scale"), scale}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/control_brane"));
    req.setTransferTimeout(10000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        if (!obj.value(QStringLiteral("ok")).toBool(false)) return;
        QVariantMap st = obj.toVariantMap();
        const QVariantMap prev = m_controlBraneByModel.value(modelId).toMap();
        if (prev.contains(QStringLiteral("path"))) {
            st.insert(QStringLiteral("path"), prev.value(QStringLiteral("path")));
        }
        m_controlBraneByModel.insert(modelId, st);
        emit controlBraneChanged();
    });
}

void EngineClient::clearControlBrane(const QString &modelId) {
    if (modelId.isEmpty()) return;
    m_controlBraneBusy = true;
    emit controlBraneChanged();
    QJsonObject body{{QStringLiteral("model"), modelId}, {QStringLiteral("clear"), true}};
    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/control_brane"));
    req.setTransferTimeout(10000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_controlBraneBusy = false;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        if (reply->error() == QNetworkReply::NoError && obj.value(QStringLiteral("ok")).toBool(false)) {
            m_controlBraneByModel.insert(modelId, obj.toVariantMap());
        } else {
            m_controlBraneByModel.remove(modelId);
        }
        emit controlBraneChanged();
        emit toast(tr("Unmounted Control-Brane on %1").arg(modelId), false);
    });
}

// ── Emotion Starchart & SelfIE Emotion Self-Identification (/v1/emotions*) ───────────────────────

QVariantMap EngineClient::emotionBankFor(const QString &modelId) const {
    return m_emotionsByModel.value(modelId).toMap();
}

void EngineClient::fetchEmotionBank(const QString &modelId, bool includeVectors) {
    if (modelId.isEmpty()) return;
    const QString url = QStringLiteral("/v1/emotions?model=%1&include_vectors=%2")
                            .arg(QString::fromUtf8(QUrl::toPercentEncoding(modelId)))
                            .arg(includeVectors ? 1 : 0);
    QNetworkRequest req = makeJsonRequest(url);
    req.setTransferTimeout(10000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        if (!doc.isObject() || !doc.object().value(QStringLiteral("ok")).toBool(false)) return;
        const QVariantMap m = doc.object().toVariantMap();
        m_emotionsByModel.insert(modelId, m);
        emit emotionsChanged();
        emit emotionBankReady(modelId, m);
    });
}

void EngineClient::calibrateEmotionBank(const QString &modelId, int layerOverride,
                                        bool denoiseNeutralPca) {
    if (modelId.isEmpty() || m_emotionBusy) return;
    m_emotionBusy = true;
    m_emotionStatus = tr("Calibrating 12 emotion probes + neutral PCA on %1…").arg(modelId);
    emit emotionsChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    if (layerOverride >= 0) body.insert(QStringLiteral("layer"), layerOverride);
    body.insert(QStringLiteral("denoise_neutral_pca"), denoiseNeutralPca);
    body.insert(QStringLiteral("include_vectors"), true);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/emotions/calibrate"));
    req.setTransferTimeout(300000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_emotionBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_emotionStatus = tr("Emotion calibration failed: %1").arg(err);
            emit emotionsChanged();
            emit toast(m_emotionStatus, true);
            return;
        }
        const QVariantMap m = obj.toVariantMap();
        m_emotionsByModel.insert(modelId, m);
        m_emotionStatus = tr("Calibrated 12 emotions at L%1 (denoised %2 PCs · %3 ms)")
                              .arg(m.value(QStringLiteral("layer")).toInt())
                              .arg(m.value(QStringLiteral("neutral_pcs_removed")).toInt())
                              .arg(int(std::llround(m.value(QStringLiteral("calibrate_ms")).toDouble())));
        emit emotionsChanged();
        emit emotionBankReady(modelId, m);
        emit toast(m_emotionStatus, false);
        pollStatus();
    });
}

void EngineClient::probeEmotions(const QString &modelId, const QString &text) {
    if (modelId.isEmpty() || text.trimmed().isEmpty() || m_emotionBusy) return;
    m_emotionBusy = true;
    m_emotionStatus = tr("Probing emotion trajectory on %1…").arg(modelId);
    emit emotionsChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("text"), text);
    body.insert(QStringLiteral("include_tokens"), true);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/emotions/probe"));
    req.setTransferTimeout(180000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_emotionBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_emotionStatus = tr("Emotion probe failed: %1").arg(err);
            emit emotionsChanged();
            emit toast(m_emotionStatus, true);
            return;
        }
        const QVariantMap m = obj.toVariantMap();
        m_emotionStatus = tr("Probed %1 tokens · dominant %2 · %3 ms")
                              .arg(m.value(QStringLiteral("num_tokens")).toInt())
                              .arg(m.value(QStringLiteral("dominant_label")).toString())
                              .arg(int(std::llround(m.value(QStringLiteral("elapsed_ms")).toDouble())));
        emit emotionsChanged();
        emit emotionProbeReady(modelId, m);
        // Ensure calibrated bank vectors are fetched if probe auto-calibrated on the server
        if (!m_emotionsByModel.value(modelId).toMap().value(QStringLiteral("calibrated")).toBool()) {
            fetchEmotionBank(modelId, true);
        }
    });
}

void EngineClient::runEmotionSelfie(const QString &modelId, const QString &promptStyle,
                                    const QString &sourceMode, const QString &residualB64,
                                    int tokenIndex, const QString &emotionSlug,
                                    const QVariantList &weights) {
    if (modelId.isEmpty() || m_emotionSelfieBusy) return;
    m_emotionSelfieBusy = true;
    m_emotionStatus = tr("Running SelfIE emotion self-identification on %1…").arg(modelId);
    emit emotionsChanged();

    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("prompt_style"), promptStyle);
    body.insert(QStringLiteral("source_mode"), sourceMode);
    if (!residualB64.isEmpty()) body.insert(QStringLiteral("residual_b64"), residualB64);
    if (tokenIndex >= 0) body.insert(QStringLiteral("token_index"), tokenIndex);
    if (!emotionSlug.isEmpty()) body.insert(QStringLiteral("emotion"), emotionSlug);
    if (!weights.isEmpty()) {
        QJsonArray arr;
        for (const QVariant &v : weights) arr.append(v.toDouble());
        body.insert(QStringLiteral("weights"), arr);
    }

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/emotions/selfie"));
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId] {
        reply->deleteLater();
        m_emotionSelfieBusy = false;
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            const QString err = obj.value(QStringLiteral("error")).toString(reply->errorString());
            m_emotionStatus = tr("Emotion SelfIE failed: %1").arg(err);
            emit emotionsChanged();
            emit toast(m_emotionStatus, true);
            return;
        }
        const QVariantMap m = obj.toVariantMap();
        if (!m.value(QStringLiteral("applicable"), true).toBool()) {
            m_emotionStatus = m.value(QStringLiteral("inapplicable_reason")).toString();
        } else {
            m_emotionStatus = tr("SelfIE (%1): \"%2\" · %3 ms")
                                  .arg(m.value(QStringLiteral("source_label")).toString())
                                  .arg(m.value(QStringLiteral("verbalization")).toString())
                                  .arg(int(std::llround(m.value(QStringLiteral("latency_ms")).toDouble())));
        }
        emit emotionsChanged();
        emit emotionSelfieReady(modelId, m);
    });
}

void EngineClient::promoteEmotionToSteering(const QString &modelId, const QString &emotionSlug,
                                            double strength) {
    if (modelId.isEmpty() || emotionSlug.isEmpty()) return;
    QJsonObject body;
    body.insert(QStringLiteral("model"), modelId);
    body.insert(QStringLiteral("emotion"), emotionSlug);
    body.insert(QStringLiteral("strength"), strength);

    QNetworkRequest req = makeJsonRequest(QStringLiteral("/v1/emotions/to_steering"));
    req.setTransferTimeout(15000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, modelId, emotionSlug, strength] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        const QJsonObject obj = doc.object();
        if (reply->error() != QNetworkReply::NoError || !obj.value(QStringLiteral("ok")).toBool(false)) {
            emit toast(tr("Promote emotion failed: %1")
                           .arg(obj.value(QStringLiteral("error")).toString(reply->errorString())),
                       true);
            return;
        }
        ingestSteeringJson(modelId, obj);
        emit toast(tr("Promoted '%1' to steering bank (%2%3)")
                       .arg(emotionSlug)
                       .arg(strength >= 0.0 ? QStringLiteral("+") : QString())
                       .arg(strength, 0, 'f', 2),
                   false);
        pollStatus();
    });
}

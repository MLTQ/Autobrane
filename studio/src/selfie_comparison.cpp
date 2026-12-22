#include "selfie_comparison.h"

#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QPointer>
#include <QRegularExpression>
#include <algorithm>
#include <cmath>

namespace {
// Only one Studio flight may drive the server's single loaded-model slot.
QPointer<SelfieComparison> running;

QString normalize(QString text) {
    static const QRegularExpression punctuation(
        QStringLiteral(R"([^\p{L}\p{M}\p{N}'’+\-−=<>%/]+)"));
    return text.normalized(QString::NormalizationForm_KC).toCaseFolded()
        .replace(QChar(0x2019), '\'').replace(punctuation, " ").simplified();
}

// One typo in a long word is allowed. Preserve short words, numbers,
// mathematical signs, word order and negations, even in long phrases.
bool oneEdit(QStringView a, QStringView b) {
    if (a.size() > b.size()) return oneEdit(b, a);
    if (a.size() < 6 || b.size() - a.size() > 1 ||
        !std::all_of(a.begin(), a.end(), [](QChar c){ return c.isLetter(); }) ||
        !std::all_of(b.begin(), b.end(), [](QChar c){ return c.isLetter(); })) return false;
    qsizetype i = 0;
    while (i < a.size() && a[i] == b[i]) ++i;
    return i == a.size() || a.sliced(i + (a.size() == b.size())) == b.sliced(i+1);
}
}

SelfieComparison::SelfieComparison(QObject *parent) : QObject(parent) {}

bool SelfieComparison::similar(const QString &a, const QString &b) {
    const auto left = normalize(a), right = normalize(b);
    if (left.isEmpty() || right.isEmpty()) return a.trimmed() == b.trimmed();
    if (left == right) return true;
    if (std::min(left.size(), right.size()) < 12) return false;
    const auto l = left.split(' '), r = right.split(' ');
    if (l.size() != r.size()) return false;
    bool edited = false;
    for (int i = 0; i < l.size(); ++i) {
        if (l[i] == r[i]) continue;
        if (edited || !oneEdit(l[i], r[i])) return false;
        edited = true;
    }
    return true;
}

QVariantList SelfieComparison::points() const {
    QVariantList out;
    for (const auto &p : m_points) {
        QList<QVariantList> groups;
        for (const auto &r : p.readings) {
            // Complete-link grouping prevents a chain of small edits from
            // merging distinct answers. Failures always remain separate.
            int index = 0;
            for (; index < groups.size(); ++index) {
                if (!r.answer.isEmpty() && std::all_of(groups[index].begin(), groups[index].end(), [&](const auto &v) {
                    return similar(r.answer, v.toMap()["answer"].toString());
                })) break;
            }
            if (index == groups.size()) groups.append(QVariantList{});
            groups[index].append(QVariantMap{{"name",r.name}, {"model",r.model}, {"depth",r.depth},
                {"token",r.token}, {"cosine",r.cosine}, {"answer",r.answer}, {"error",r.error},
                {"state",r.state}, {"latency",r.latency}, {"conceptOnly",r.conceptOnly}});
        }
        QVariantList cards;
        for (const auto &members : groups) {
            const auto first = members.first().toMap();
            QStringList names;
            for (const auto &v : members) names.append(v.toMap()["name"].toString());
            cards.append(QVariantMap{{"names",names.join("  ·  ")}, {"answer",first["answer"]},
                {"error",first["error"]}, {"state",first["state"]}, {"members",members}});
        }
        const bool conceptOnly = std::any_of(p.readings.begin(), p.readings.end(),
            [](const auto &r){return r.conceptOnly;});
        out.append(QVariantMap{{"conceptOnly",conceptOnly}, {"name",p.name}, {"context",p.context}, {"id",p.id}, {"groups",cards}});
    }
    return out;
}

QStringList SelfieComparison::targets() const {
    QStringList result;
    for (const auto &p : m_points)
        for (const auto &r : p.readings)
            if (!r.residual.isEmpty() && !result.contains(r.model)) result << r.model;
    return result;
}

bool SelfieComparison::ready() const { return !m_busy && !targets().isEmpty(); }

void SelfieComparison::progress(const QString &message) {
    m_status = message;
    emit changed();
}

void SelfieComparison::add(Point point) {
    if (m_busy) return;
    auto it = std::find_if(m_points.begin(), m_points.end(), [&](const auto &p){return p.key == point.key;});
    if (it != m_points.end()) {
        progress(tr("Already marked as point %1").arg(it - m_points.begin() + 1));
        return;
    }
    m_points.push_back(std::move(point));
    progress({});
}

void SelfieComparison::remove(int index) {
    if (m_busy || index < 0 || index >= int(m_points.size())) return;
    m_points.erase(m_points.begin() + index);
    progress({});
}

void SelfieComparison::clear() {
    if (m_busy) return;
    m_points.clear();
    progress({});
}

void SelfieComparison::reset() {
    if (m_busy) {
        m_reset = true;
        cancel();
    } else clear();
}

void SelfieComparison::request(const QString &route, const QJsonObject &body, Reply done) {
    QNetworkRequest req{QUrl(m_url + route)};
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::ManualRedirectPolicy);
    req.setTransferTimeout(route == "/v1/load" ? 300000 : 60000);
    auto *reply = route == "/v1/health" ? m_net.get(req)
        : m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [reply, done = std::move(done)] {
        reply->deleteLater();
        const auto doc = QJsonDocument::fromJson(reply->readAll());
        auto obj = doc.object();
        QString error = obj["error"].toString();
        if (error.isEmpty() && reply->error() != QNetworkReply::NoError) error = reply->errorString();
        if (error.isEmpty() && (!doc.isObject() || obj.value("ok").toBool(true) == false))
            error = obj["busy"].toBool() ? tr("GPU busy") : tr("No usable reply from the server");
        done(obj, error);
    });
}

void SelfieComparison::run(const QString &url) {
    if (!ready()) return;
    if (running) return progress(tr("Another SelfIE comparison is running"));
    m_url = url;
    m_queue = targets();
    m_busy = true;
    m_stopping = m_reset = false;
    running = this;
    progress(tr("Checking model availability…"));
    request("/v1/health", {}, [this](const QJsonObject &j, const QString &error) {
        if (!error.isEmpty()) return finish(error);
        if (j["engine"] != "autobrane" || !j.contains("active_model"))
            return finish(tr("Connect to the Autobrane server"));
        if (j["swapping"].toBool() || !j["active_operation"].toString().isEmpty())
            return finish(tr("Server busy. Retry when idle."));
        if (m_stopping) return finish(tr("Stopped"));
        m_original = m_current = j["active_model"].toString();
        if (m_queue.removeOne(m_current)) m_queue.prepend(m_current);
        for (auto &point : m_points)
            for (auto &r : point.readings) {
                if (r.residual.isEmpty()) continue;
                r.state = tr("Queued");
                r.error.clear();
                r.answer.clear();
                r.latency = 0;
            }
        nextModel();
    });
}

void SelfieComparison::cancel() {
    if (!m_busy) return;
    // Never abort a model load halfway through or cancel someone else's inference.
    m_stopping = true;
    progress(tr("Stopping after the current request…"));
}

void SelfieComparison::checkSession(std::function<void()> next) {
    request("/v1/health", {}, [this, next = std::move(next)](const QJsonObject &j, const QString &err) {
        if (!err.isEmpty()) return finish(err);
        if (j["engine"] != "autobrane" || !j.contains("active_model") ||
            j["active_model"].toString() != m_current || j["swapping"].toBool() ||
            !j["active_operation"].toString().isEmpty())
            return finish(tr("Server state changed. Stopped switching models."));
        next();
    });
}

void SelfieComparison::nextModel() {
    if (m_queue.isEmpty() || m_stopping) {
        const auto end = m_stopping ? tr("Stopped") : tr("Comparison complete");
        if (m_current == m_original) return finish(end);
        progress(tr("Restoring the previous model…"));
        return checkSession([this, end] {
            request(m_original.isEmpty() ? "/v1/unload" : "/v1/load", {{"model",m_original}},
                    [this, end](const QJsonObject &j, const QString &error) {
                if (!error.isEmpty() || !j.contains("active_model") || j["active_model"].toString() != m_original)
                    return finish(tr("Could not restore the previous model. %1").arg(error));
                finish(end);
            });
        });
    }
    const QString id = m_queue.takeFirst();
    if (id == m_current) return nextPoint();
    progress(tr("Loading %1…").arg(id));
    checkSession([this, id] {
        if (m_stopping) return nextModel();
        request("/v1/load", {{"model",id}}, [this, id](const QJsonObject &j, const QString &error) {
            if (!error.isEmpty() || j["active_model"].toString() != id) {
                for (auto &point : m_points)
                    for (auto &r : point.readings)
                        if (r.model == id && !r.residual.isEmpty()) {
                            r.state.clear();
                            r.error = error.isEmpty() ? tr("Model not loaded") : error;
                        }
                // A failed allocation can leave the previous model unloaded.
                // Continue only when the server is idle and its state is known.
                return request("/v1/health", {}, [this](const QJsonObject &health, const QString &err) {
                    if (!err.isEmpty() || !health.contains("active_model")) return finish(tr("Lost server connection"));
                    if (health["active_model"].toString().isEmpty()) m_current.clear();
                    checkSession([this] { nextModel(); });
                });
            }
            m_current = id;
            nextPoint();
        });
    });
}

void SelfieComparison::nextPoint() {
    if (m_stopping) return nextModel();
    for (auto &p : m_points) {
        for (auto &r : p.readings) {
            if (r.model != m_current || r.residual.isEmpty() || !r.error.isEmpty() || !r.answer.isEmpty()) continue;
            r.state = tr("Decoding…");
            progress(tr("%1 · %2").arg(r.name, p.name));
            request("/v1/autobrane/decode_peak", {{"model",r.model}, {"source_block",r.block},
                {"inject_block",-1}, {"max_tokens",12}, {"wait",false},
                {"residual_b64",QString::fromLatin1(r.residual.toBase64())}},
                [this, &r](const QJsonObject &j, const QString &error) {
                    r.state.clear();
                    r.error = error;
                    if (j.contains("model") && j["model"].toString() != r.model)
                        r.error = tr("Server returned a different model");
                    if (r.error.isEmpty()) {
                        r.answer = j["text"].toString().trimmed();
                        if (r.answer.isEmpty()) r.answer = j["raw"].toString().trimmed();
                        r.latency = j["latency_ms"].toDouble();
                        if (r.answer.isEmpty()) r.error = tr("No verbalization");
                    }
                    emit changed();
                    nextPoint();
                });
            return;
        }
    }
    nextModel();
}

void SelfieComparison::finish(const QString &message) {
    for (auto &point : m_points)
        for (auto &r : point.readings)
            if (!r.state.isEmpty()) r.state = tr("Skipped");
    m_busy = false;
    running.clear();
    if (m_reset) clear();
    else progress(message);
    emit finished();
}

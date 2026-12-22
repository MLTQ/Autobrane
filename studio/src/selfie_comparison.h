#pragma once

#include <QNetworkAccessManager>
#include <QPointF>
#include <QVariantList>
#include <functional>
#include <vector>

// A probe is a frozen measurement, never a steering lock. Residuals are local
// to one backend and must not be re-used across models, even at equal width.
class SelfieComparison final : public QObject {
    Q_OBJECT
    Q_PROPERTY(QVariantList points READ points NOTIFY changed)
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(bool ready READ ready NOTIFY changed)
    Q_PROPERTY(QString status READ status NOTIFY changed)
    Q_PROPERTY(QStringList targets READ targets NOTIFY changed)
public:
    struct Reading {
        QString model, name, depth, token;
        int block = -1;
        double cosine = 0;
        QByteArray residual;
        QString error, answer, state;
        double latency = 0;
        bool conceptOnly = false;
    };
    struct Point {
        int id = -1;
        QPointF location;
        QString name, context, key;
        std::vector<Reading> readings;
    };

    explicit SelfieComparison(QObject *parent);
    QVariantList points() const;
    const std::vector<Point> &markers() const { return m_points; }
    bool busy() const { return m_busy; }
    bool ready() const;
    QString status() const { return m_status; }
    QStringList targets() const;
    static bool similar(const QString &a, const QString &b);
    void add(Point point);
    void reset();
    Q_INVOKABLE void remove(int index);
    Q_INVOKABLE void clear();
    Q_INVOKABLE void run(const QString &url);
    Q_INVOKABLE void cancel();

signals:
    void changed();
    void finished();

private:
    using Reply = std::function<void(const QJsonObject &, const QString &)>;
    void request(const QString &route, const QJsonObject &body, Reply done);
    void nextModel();
    void nextPoint();
    void finish(const QString &message);
    void progress(const QString &message);
    void checkSession(std::function<void()> next);

    std::vector<Point> m_points;
    QString m_status, m_url, m_original, m_current;
    QStringList m_queue;
    bool m_busy = false, m_stopping = false, m_reset = false;
    QNetworkAccessManager m_net;
};

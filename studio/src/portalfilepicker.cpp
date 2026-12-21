// xdg-desktop-portal FileChooser over D-Bus (pattern from Omacut, MIT).
#include "portalfilepicker.h"

#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QUrl>
#include <QUuid>

PortalFilePicker::PortalFilePicker(QObject *parent) : FilePicker(parent) {}

void PortalFilePicker::openFile(const QString &title, const QString &tag) {
    auto bus = QDBusConnection::sessionBus();
    QDBusInterface iface(QStringLiteral("org.freedesktop.portal.Desktop"),
                         QStringLiteral("/org/freedesktop/portal/desktop"),
                         QStringLiteral("org.freedesktop.portal.FileChooser"), bus);
    if (!iface.isValid()) {
        emit failed(tr("xdg-desktop-portal FileChooser is unavailable."));
        return;
    }

    const QString token =
        QStringLiteral("autobrane_open_") + QUuid::createUuid().toString(QUuid::Id128).left(12);
    QVariantMap opts;
    opts.insert(QStringLiteral("handle_token"), token);
    opts.insert(QStringLiteral("multiple"), false);

    QDBusReply<QDBusObjectPath> reply = iface.call(QStringLiteral("OpenFile"), QString(), title, opts);
    if (!reply.isValid()) {
        emit failed(reply.error().message());
        return;
    }

    m_mode = Mode::Open;
    m_activeTag = tag;
    m_activeHandle = reply.value().path();
    bus.connect(QStringLiteral("org.freedesktop.portal.Desktop"), m_activeHandle,
                QStringLiteral("org.freedesktop.portal.Request"), QStringLiteral("Response"),
                this, SLOT(onPortalResponse(uint, QVariantMap)));
}

void PortalFilePicker::savePng(const QString &title, const QString &suggestedName) {
    auto bus = QDBusConnection::sessionBus();
    QDBusInterface iface(QStringLiteral("org.freedesktop.portal.Desktop"),
                         QStringLiteral("/org/freedesktop/portal/desktop"),
                         QStringLiteral("org.freedesktop.portal.FileChooser"), bus);
    if (!iface.isValid()) {
        emit failed(tr("xdg-desktop-portal FileChooser is unavailable."));
        return;
    }

    const QString token =
        QStringLiteral("autobrane_save_") + QUuid::createUuid().toString(QUuid::Id128).left(12);
    QVariantMap opts;
    opts.insert(QStringLiteral("handle_token"), token);
    opts.insert(QStringLiteral("current_name"), suggestedName);

    QDBusReply<QDBusObjectPath> reply = iface.call(QStringLiteral("SaveFile"), QString(), title, opts);
    if (!reply.isValid()) {
        emit failed(reply.error().message());
        return;
    }

    m_mode = Mode::Save;
    m_activeTag.clear();
    m_activeHandle = reply.value().path();
    bus.connect(QStringLiteral("org.freedesktop.portal.Desktop"), m_activeHandle,
                QStringLiteral("org.freedesktop.portal.Request"), QStringLiteral("Response"),
                this, SLOT(onPortalResponse(uint, QVariantMap)));
}

void PortalFilePicker::onPortalResponse(uint response, const QVariantMap &results) {
    QDBusConnection::sessionBus().disconnect(
        QStringLiteral("org.freedesktop.portal.Desktop"), m_activeHandle,
        QStringLiteral("org.freedesktop.portal.Request"), QStringLiteral("Response"),
        this, SLOT(onPortalResponse(uint, QVariantMap)));
    const Mode finishedMode = m_mode;
    const QString tag = m_activeTag;
    m_activeHandle.clear();
    m_activeTag.clear();
    m_mode = Mode::None;

    if (response != 0)
        return;
    const QStringList uris = results.value(QStringLiteral("uris")).toStringList();
    if (uris.isEmpty())
        return;
    const QUrl url(uris.first());
    if (!url.isLocalFile())
        return;
    if (finishedMode == Mode::Open)
        emit openSelected(url.toLocalFile(), tag);
    else if (finishedMode == Mode::Save)
        emit saveSelected(url.toLocalFile());
}

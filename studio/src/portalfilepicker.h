#pragma once

#include "filepicker.h"

#include <QDBusObjectPath>
#include <QVariantMap>

// xdg-desktop-portal FileChooser over D-Bus (pattern from Omacut, MIT).
class PortalFilePicker : public FilePicker {
    Q_OBJECT

public:
    explicit PortalFilePicker(QObject *parent = nullptr);

    void openFile(const QString &title, const QString &tag = {}) override;
    void savePng(const QString &title, const QString &suggestedName) override;

private slots:
    void onPortalResponse(uint response, const QVariantMap &results);

private:
    enum class Mode { None, Open, Save };
    QString m_activeHandle;
    QString m_activeTag;
    Mode m_mode = Mode::None;
};

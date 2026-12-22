#pragma once

#include <QColor>
#include <QFileSystemWatcher>
#include <QObject>
#include <QProcess>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

struct TabPalette {
    QString id;
    QString displayName;
    QString logoPath;
    QString ground;
    QString panel;
    QString cell;
    QString border;
    QString accent;
    QString secondary;
};

class Theme : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString accent READ accent NOTIFY changed)
    Q_PROPERTY(QString accentForeground READ accentForeground NOTIFY changed)
    Q_PROPERTY(int radius READ radius NOTIFY changed)

    Q_PROPERTY(int activeTab READ activeTab WRITE setActiveTab NOTIFY tabChanged)
    Q_PROPERTY(QString activeTabId READ activeTabId NOTIFY tabChanged)
    Q_PROPERTY(QVariantMap studio READ studio NOTIFY tabChanged)
    Q_PROPERTY(QString ground READ ground NOTIFY tabChanged)
    Q_PROPERTY(QString panel READ panel NOTIFY tabChanged)
    Q_PROPERTY(QString cell READ cell NOTIFY tabChanged)
    Q_PROPERTY(QString border READ border NOTIFY tabChanged)
    Q_PROPERTY(QString tabAccent READ tabAccent NOTIFY tabChanged)
    Q_PROPERTY(QString tabSecondary READ tabSecondary NOTIFY tabChanged)
    Q_PROPERTY(QString tabAccentForeground READ tabAccentForeground NOTIFY tabChanged)
    Q_PROPERTY(QString textPrimary READ textPrimary CONSTANT)
    Q_PROPERTY(QString textMuted READ textMuted CONSTANT)
    Q_PROPERTY(QVariantList tabs READ tabs CONSTANT)

public:
    explicit Theme(const QString &currentDirectory = {}, QObject *parent = nullptr,
                   const QString &hyprctl = {});
    ~Theme() override;

    QString accent() const { return m_accent; }
    QString accentForeground() const;
    int radius() const { return m_radius; }

    int activeTab() const { return m_activeTab; }
    void setActiveTab(int index);
    Q_INVOKABLE void selectTabById(const QString &id);
    Q_INVOKABLE QVariantMap paletteForId(const QString &id) const;
    Q_INVOKABLE int indexForId(const QString &id) const;

    QString activeTabId() const;
    QVariantMap studio() const { return m_tabsList.at(m_activeTab).toMap().value(QStringLiteral("studio")).toMap(); }
    QString ground() const;
    QString panel() const;
    QString cell() const;
    QString border() const;
    QString tabAccent() const;
    QString tabSecondary() const;
    QString tabAccentForeground() const;
    QString textPrimary() const { return QStringLiteral("#EDF1F8"); }
    QString textMuted() const { return QStringLiteral("#A2AEC0"); }
    QVariantList tabs() const { return m_tabsList; }

    static QString readAccent(const QString &path);
    static QString foregroundForColor(const QString &hex);

signals:
    void changed();
    void tabChanged();

private:
    void initTabPalettes();
    void reload();
    void refreshRounding();

    QString m_directory;
    QString m_accent = QStringLiteral("#FFD60A");
    QFileSystemWatcher m_watcher;
    QTimer m_debounce;
    QString m_hyprctl;
    int m_radius = 0;
    QProcess m_roundingProcess;
    QTimer m_roundingPoll;
    QTimer m_roundingTimeout;

    int m_activeTab = 0;
    QList<TabPalette> m_palettes;
    QVariantList m_tabsList;
};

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
    QString shortCode;
    QString logoPath;
    QString accentDark;
    QString secondaryDark;
    QString accentLight;
    QString secondaryLight;
};

class Theme : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString accent READ accent NOTIFY changed)
    Q_PROPERTY(QString accentForeground READ accentForeground NOTIFY changed)
    Q_PROPERTY(int radius READ radius NOTIFY changed)
    Q_PROPERTY(bool lightMode READ lightMode WRITE setLightMode NOTIFY changed)

    Q_PROPERTY(int activeTab READ activeTab WRITE setActiveTab NOTIFY tabChanged)
    Q_PROPERTY(QString activeTabId READ activeTabId NOTIFY tabChanged)
    Q_PROPERTY(QVariantMap studio READ studio NOTIFY tabChanged)

    // Unified industrial wireframe surface & ink tokens (Daylight Matte Stone / Obsidian Dark)
    Q_PROPERTY(QString ground READ ground NOTIFY changed)
    Q_PROPERTY(QString well READ well NOTIFY changed)
    Q_PROPERTY(QString panel READ panel NOTIFY changed)
    Q_PROPERTY(QString cell READ cell NOTIFY changed)
    Q_PROPERTY(QString hover READ hover NOTIFY changed)
    Q_PROPERTY(QString border READ border NOTIFY changed)
    Q_PROPERTY(QString borderStrong READ borderStrong NOTIFY changed)
    Q_PROPERTY(QString textPrimary READ textPrimary NOTIFY changed)
    Q_PROPERTY(QString textMuted READ textMuted NOTIFY changed)
    Q_PROPERTY(QString invertedBg READ invertedBg NOTIFY changed)
    Q_PROPERTY(QString invertedFg READ invertedFg NOTIFY changed)
    Q_PROPERTY(QString tooltipBg READ tooltipBg NOTIFY changed)
    Q_PROPERTY(QString tooltipFg READ tooltipFg NOTIFY changed)
    Q_PROPERTY(QString tooltipMuted READ tooltipMuted NOTIFY changed)
    Q_PROPERTY(QString tooltipBorder READ tooltipBorder NOTIFY changed)

    // Surgical semantic signal inks (calibrated for Daylight Stone vs Obsidian Dark)
    Q_PROPERTY(QString amber READ amber NOTIFY changed)
    Q_PROPERTY(QString cyan READ cyan NOTIFY changed)
    Q_PROPERTY(QString crimson READ crimson NOTIFY changed)
    Q_PROPERTY(QString emerald READ emerald NOTIFY changed)

    // Model identity accent for the active tab (2px ticks, model markers, flight ribbons)
    Q_PROPERTY(QString tabAccent READ tabAccent NOTIFY tabChanged)
    Q_PROPERTY(QString tabSecondary READ tabSecondary NOTIFY tabChanged)
    Q_PROPERTY(QString tabAccentForeground READ tabAccentForeground NOTIFY tabChanged)
    Q_PROPERTY(QVariantList tabs READ tabs NOTIFY changed)

public:
    explicit Theme(const QString &currentDirectory = {}, QObject *parent = nullptr,
                   const QString &hyprctl = {});
    ~Theme() override;

    QString accent() const { return m_accent; }
    QString accentForeground() const;
    int radius() const { return m_radius; }

    bool lightMode() const { return m_lightMode; }
    void setLightMode(bool light);
    Q_INVOKABLE void toggleLightMode() { setLightMode(!m_lightMode); }

    int activeTab() const { return m_activeTab; }
    void setActiveTab(int index);
    Q_INVOKABLE void selectTabById(const QString &id);
    Q_INVOKABLE QVariantMap paletteForId(const QString &id) const;
    Q_INVOKABLE int indexForId(const QString &id) const;
    Q_INVOKABLE QString modelAccent(const QString &id) const;
    Q_INVOKABLE QString iconUrl(const QString &nameOrPath, const QString &hexColor = {}) const;

    QString activeTabId() const;
    QVariantMap studio() const;

    QString ground() const { return m_lightMode ? QStringLiteral("#E3E2DC") : QStringLiteral("#050507"); }
    QString well() const { return m_lightMode ? QStringLiteral("#DAD9D2") : QStringLiteral("#030304"); }
    QString panel() const { return m_lightMode ? QStringLiteral("#E8E7E1") : QStringLiteral("#09090C"); }
    QString cell() const { return m_lightMode ? QStringLiteral("#DDDCD5") : QStringLiteral("#101015"); }
    QString hover() const { return m_lightMode ? QStringLiteral("#D2D1C9") : QStringLiteral("#181820"); }
    QString border() const { return m_lightMode ? QStringLiteral("#B0AFA7") : QStringLiteral("#26262E"); }
    QString borderStrong() const { return m_lightMode ? QStringLiteral("#141416") : QStringLiteral("#F2F2F5"); }
    QString textPrimary() const { return m_lightMode ? QStringLiteral("#141416") : QStringLiteral("#F2F2F5"); }
    QString textMuted() const { return m_lightMode ? QStringLiteral("#5F5E58") : QStringLiteral("#7C7C8A"); }
    QString invertedBg() const { return m_lightMode ? QStringLiteral("#141416") : QStringLiteral("#F2F2F5"); }
    QString invertedFg() const { return m_lightMode ? QStringLiteral("#ECEBE6") : QStringLiteral("#050507"); }
    QString tooltipBg() const { return m_lightMode ? QStringLiteral("#141416") : QStringLiteral("#111116"); }
    QString tooltipFg() const { return m_lightMode ? QStringLiteral("#ECEBE6") : QStringLiteral("#F2F2F5"); }
    QString tooltipMuted() const { return m_lightMode ? QStringLiteral("#A4A39C") : QStringLiteral("#9494A2"); }
    QString tooltipBorder() const { return m_lightMode ? QStringLiteral("#141416") : QStringLiteral("#3C3C48"); }

    QString amber() const { return m_lightMode ? QStringLiteral("#C97A00") : QStringLiteral("#F59E0B"); }
    QString cyan() const { return m_lightMode ? QStringLiteral("#0284C7") : QStringLiteral("#38BDF8"); }
    QString crimson() const { return m_lightMode ? QStringLiteral("#C81E32") : QStringLiteral("#E53E51"); }
    QString emerald() const { return m_lightMode ? QStringLiteral("#047857") : QStringLiteral("#10B981"); }

    QString tabAccent() const;
    QString tabSecondary() const;
    QString tabAccentForeground() const;
    QVariantList tabs() const { return m_tabsList; }

    static QString readAccent(const QString &path);
    static QString foregroundForColor(const QString &hex);

signals:
    void changed();
    void tabChanged();

private:
    void initTabPalettes();
    void rebuildTabsList();
    void reload();
    void refreshRounding();

    QString m_directory;
    QString m_accent = QStringLiteral("#FFD60A");
    bool m_lightMode = true;  // Daylight Matte Stone default; toggleable live to Obsidian Dark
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

// Theme watching follows Omacut (MIT, David Heinemeier Hansson).
#include "theme.h"

#include <QColor>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QStandardPaths>

#include <algorithm>
#include <cmath>

Theme::Theme(const QString &directory, QObject *parent, const QString &hyprctl)
    : QObject(parent),
      m_directory(directory.isEmpty() ? QDir::homePath() + "/.local/state/omarchy/current" : directory) {
    initTabPalettes();
    rebuildTabsList();

    m_debounce.setSingleShot(true);
    m_debounce.setInterval(80);
    connect(&m_watcher, &QFileSystemWatcher::directoryChanged, this, [this] { m_debounce.start(); });
    connect(&m_watcher, &QFileSystemWatcher::fileChanged, this, [this] { m_debounce.start(); });
    connect(&m_debounce, &QTimer::timeout, this, &Theme::reload);

    // Keep querying Hyprland rounding for platform metadata; the industrial UI
    // strictly renders 0px sharp geometry regardless of compositor corner radius.
    m_hyprctl = !hyprctl.isEmpty() ? hyprctl
              : directory.isEmpty() && !qEnvironmentVariableIsEmpty("HYPRLAND_INSTANCE_SIGNATURE")
                  ? QStandardPaths::findExecutable(QStringLiteral("hyprctl"))
                  : QString();

    m_roundingTimeout.setSingleShot(true);
    m_roundingTimeout.setInterval(500);
    connect(&m_roundingTimeout, &QTimer::timeout, &m_roundingProcess, &QProcess::kill);
    connect(&m_roundingProcess, &QProcess::errorOccurred, this, [this] { m_roundingTimeout.stop(); });
    connect(&m_roundingProcess, &QProcess::finished, this, [this](int code, QProcess::ExitStatus status) {
        m_roundingTimeout.stop();
        const auto value =
            QJsonDocument::fromJson(m_roundingProcess.readAllStandardOutput()).object().value(QStringLiteral("int"));
        if (code != 0 || status != QProcess::NormalExit || !value.isDouble() || value.toInt(-1) < 0)
            return;
        if (value.toInt() != m_radius) {
            m_radius = value.toInt();
            emit changed();
        }
    });

    m_roundingPoll.setInterval(1000);
    connect(&m_roundingPoll, &QTimer::timeout, this, &Theme::refreshRounding);
    if (!m_hyprctl.isEmpty())
        m_roundingPoll.start();
    reload();
}

Theme::~Theme() {
    if (m_roundingProcess.state() != QProcess::NotRunning) {
        m_roundingProcess.kill();
        m_roundingProcess.waitForFinished(1000);
    }
}

void Theme::initTabPalettes() {
    // Monochrome chrome everywhere; color is reserved strictly for surgical model
    // identity coding (2px ticks, model markers, multi-model flight traces).
    // Daylight uses deeper Rotring technical-pen inks; Obsidian uses crisp neon signals.
    m_palettes = {
        {QStringLiteral("xenobrane"), QStringLiteral("Xenobrane"), QStringLiteral("XBRN"),
         QStringLiteral("autobrane_mark"),
         QStringLiteral("#F59E0B"), QStringLiteral("#38BDF8"),
         QStringLiteral("#C97A00"), QStringLiteral("#0284C7")},

        {QStringLiteral("qwen4"), QStringLiteral("Qwen 4"), QStringLiteral("QWN4"),
         QStringLiteral("logo_qwen"),
         QStringLiteral("#A855F7"), QStringLiteral("#C084FC"),
         QStringLiteral("#7E22CE"), QStringLiteral("#9333EA")},

        {QStringLiteral("nemochonk"), QStringLiteral("Mistral NemoChonk"), QStringLiteral("MSTL"),
         QStringLiteral("logo_mistral"),
         QStringLiteral("#CF3C4E"), QStringLiteral("#E4B267"),
         QStringLiteral("#C81E32"), QStringLiteral("#B45309")},

        {QStringLiteral("deepseek"), QStringLiteral("DeepSeek-V4.1"), QStringLiteral("DSK4"),
         QStringLiteral("logo_deepseek"),
         QStringLiteral("#38BDF8"), QStringLiteral("#6F94BF"),
         QStringLiteral("#0284C7"), QStringLiteral("#0369A1")},

        {QStringLiteral("muse"), QStringLiteral("Meta Muse Glimmer 1.5"), QStringLiteral("MUSE"),
         QStringLiteral("logo_meta"),
         QStringLiteral("#0866FF"), QStringLiteral("#7CC4FF"),
         QStringLiteral("#1D4ED8"), QStringLiteral("#2563EB")},

        {QStringLiteral("inkling"), QStringLiteral("Inkling-2"), QStringLiteral("INKL"),
         QStringLiteral("logo_inkling"),
         QStringLiteral("#F472B6"), QStringLiteral("#A855F7"),
         QStringLiteral("#BE185D"), QStringLiteral("#7E22CE")},

        {QStringLiteral("choir"), QStringLiteral("Choir Toroid"), QStringLiteral("CHR"),
         QStringLiteral("logo_choir"),
         QStringLiteral("#A78BFA"), QStringLiteral("#38BDF8"),
         QStringLiteral("#4F46E5"), QStringLiteral("#0284C7")},

        {QStringLiteral("cascade"), QStringLiteral("NVIDIA Nemotron Cascade 3"), QStringLiteral("CSCD"),
         QStringLiteral("logo_nvidia"),
         QStringLiteral("#76B900"), QStringLiteral("#A3E635"),
         QStringLiteral("#4D7C0F"), QStringLiteral("#65A30D")},

        {QStringLiteral("daughter"), QStringLiteral("Daughter (EIM-1)"), QStringLiteral("EIM1"),
         QStringLiteral("logo_daughter"),
         QStringLiteral("#2DD4BF"), QStringLiteral("#FDE68A"),
         QStringLiteral("#0D9488"), QStringLiteral("#B45309")},
    };
}

void Theme::rebuildTabsList() {
    m_tabsList.clear();
    const QString g = ground();
    const QString w = well();
    const QString pnl = panel();
    const QString cl = cell();
    const QString bd = border();

    for (int i = 0; i < m_palettes.size(); ++i) {
        const auto &p = m_palettes[i];
        const QString acc = m_lightMode ? p.accentLight : p.accentDark;
        const QString sec = m_lightMode ? p.secondaryLight : p.secondaryDark;

        QVariantMap studioMap{
            {QStringLiteral("ground"), g},
            {QStringLiteral("well"), w},
            {QStringLiteral("panel"), pnl},
            {QStringLiteral("cell"), cl},
            {QStringLiteral("border"), bd},
            {QStringLiteral("accent"), acc},
            {QStringLiteral("secondary"), sec},
        };

        QVariantMap m;
        m.insert(QStringLiteral("index"), i);
        m.insert(QStringLiteral("id"), p.id);
        m.insert(QStringLiteral("displayName"), p.displayName);
        m.insert(QStringLiteral("shortCode"), p.shortCode);
        m.insert(QStringLiteral("logo"), p.logoPath);
        m.insert(QStringLiteral("ground"), g);
        m.insert(QStringLiteral("well"), w);
        m.insert(QStringLiteral("panel"), pnl);
        m.insert(QStringLiteral("cell"), cl);
        m.insert(QStringLiteral("border"), bd);
        m.insert(QStringLiteral("accent"), acc);
        m.insert(QStringLiteral("secondary"), sec);
        m.insert(QStringLiteral("accentDark"), p.accentDark);
        m.insert(QStringLiteral("accentLight"), p.accentLight);
        m.insert(QStringLiteral("accentForeground"), foregroundForColor(acc));
        m.insert(QStringLiteral("isXenobrane"), i == 0);
        m.insert(QStringLiteral("studio"), studioMap);
        m_tabsList.append(m);
    }
}

void Theme::setLightMode(bool light) {
    if (m_lightMode == light)
        return;
    m_lightMode = light;
    rebuildTabsList();
    emit changed();
    emit tabChanged();
}

void Theme::setActiveTab(int index) {
    const int clamped = std::clamp(index, 0, static_cast<int>(m_palettes.size()) - 1);
    if (clamped == m_activeTab)
        return;
    m_activeTab = clamped;
    emit tabChanged();
}

void Theme::selectTabById(const QString &id) {
    const int idx = indexForId(id);
    if (idx >= 0)
        setActiveTab(idx);
}

int Theme::indexForId(const QString &id) const {
    for (int i = 0; i < m_palettes.size(); ++i) {
        if (m_palettes[i].id.compare(id, Qt::CaseInsensitive) == 0)
            return i;
    }
    return -1;
}

QVariantMap Theme::paletteForId(const QString &id) const {
    const int idx = indexForId(id);
    if (idx >= 0 && idx < m_tabsList.size())
        return m_tabsList[idx].toMap();
    return m_tabsList.isEmpty() ? QVariantMap{} : m_tabsList.first().toMap();
}

QString Theme::modelAccent(const QString &id) const {
    const int idx = indexForId(id);
    if (idx < 0 || idx >= m_palettes.size())
        return amber();
    const auto &p = m_palettes[idx];
    return m_lightMode ? p.accentLight : p.accentDark;
}

QString Theme::iconUrl(const QString &nameOrPath, const QString &hexColor) const {
    QString name = nameOrPath;
    if (name.startsWith(QStringLiteral("qrc:/assets/")))
        name = name.mid(QStringLiteral("qrc:/assets/").size());
    else if (name.startsWith(QStringLiteral(":/assets/")))
        name = name.mid(QStringLiteral(":/assets/").size());
    if (name.endsWith(QStringLiteral(".svg")))
        name.chop(4);

    QString hex = hexColor.isEmpty() ? textPrimary() : hexColor;
    if (hex.startsWith(QLatin1Char('#')))
        hex = hex.mid(1);
    if (hex.size() == 8)
        hex = hex.right(6);  // QML QColor.toString() can include alpha prefix #aarrggbb
    return QStringLiteral("image://mono/") + name + QLatin1Char('/') + hex;
}

QString Theme::activeTabId() const { return m_palettes[m_activeTab].id; }

QVariantMap Theme::studio() const {
    return m_tabsList.at(m_activeTab).toMap().value(QStringLiteral("studio")).toMap();
}

QString Theme::tabAccent() const {
    const auto &p = m_palettes[m_activeTab];
    return m_lightMode ? p.accentLight : p.accentDark;
}

QString Theme::tabSecondary() const {
    const auto &p = m_palettes[m_activeTab];
    return m_lightMode ? p.secondaryLight : p.secondaryDark;
}

QString Theme::tabAccentForeground() const {
    return foregroundForColor(tabAccent());
}

void Theme::refreshRounding() {
    if (m_hyprctl.isEmpty() || m_roundingProcess.state() != QProcess::NotRunning)
        return;
    m_roundingProcess.start(m_hyprctl, {QStringLiteral("-j"), QStringLiteral("getoption"),
                                        QStringLiteral("decoration:rounding")});
    m_roundingTimeout.start();
}

QString Theme::readAccent(const QString &path) {
    QFile file(path);
    if (file.open(QIODevice::ReadOnly)) {
        const QRegularExpression expression(R"re(^\s*accent\s*=\s*["'](#[0-9a-fA-F]{6})["'])re",
                                            QRegularExpression::MultilineOption);
        const auto match = expression.match(QString::fromUtf8(file.readAll()));
        if (match.hasMatch())
            return match.captured(1);
    }
    return QStringLiteral("#FFD60A");
}

QString Theme::foregroundForColor(const QString &hex) {
    const QColor c(hex);
    auto linear = [](double v) { return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4); };
    const double luminance =
        .2126 * linear(c.redF()) + .7152 * linear(c.greenF()) + .0722 * linear(c.blueF());
    return luminance > .179 ? QStringLiteral("black") : QStringLiteral("white");
}

QString Theme::accentForeground() const {
    return foregroundForColor(m_accent);
}

void Theme::reload() {
    refreshRounding();
    const auto paths = m_watcher.files() + m_watcher.directories();
    if (!paths.isEmpty())
        m_watcher.removePaths(paths);

    // A theme switch replaces symlinks and files, so watch the parents too and re-arm after every change.
    QString ancestor = m_directory;
    while (!QFileInfo::exists(ancestor) && ancestor != QLatin1String("/"))
        ancestor = QFileInfo(ancestor).absolutePath();
    QStringList candidates{ancestor, QFileInfo(ancestor).absolutePath(), m_directory,
                           m_directory + "/theme", m_directory + "/theme/colors.toml"};
    candidates.removeDuplicates();
    for (const auto &path : candidates)
        if (QFileInfo::exists(path))
            m_watcher.addPath(path);

    const auto accent = readAccent(m_directory + "/theme/colors.toml");
    if (accent != m_accent) {
        m_accent = accent;
        emit changed();
    }
}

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

    m_debounce.setSingleShot(true);
    m_debounce.setInterval(80);
    connect(&m_watcher, &QFileSystemWatcher::directoryChanged, this, [this] { m_debounce.start(); });
    connect(&m_watcher, &QFileSystemWatcher::fileChanged, this, [this] { m_debounce.start(); });
    connect(&m_debounce, &QTimer::timeout, this, &Theme::reload);

    // Corners follow Hyprland's effective rounding, which themes and personal
    // overrides can both set, so ask hyprctl rather than reading its config.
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
    m_palettes = {
        {QStringLiteral("xenobrane"), QStringLiteral("Xenobrane"),
         QStringLiteral("qrc:/assets/autobrane.svg"),
         QStringLiteral("#070912"), QStringLiteral("#0F1426"), QStringLiteral("#131A30"),
         QStringLiteral("#243154"), QStringLiteral("#F59E0B"), QStringLiteral("#38BDF8")},

        {QStringLiteral("qwen4"), QStringLiteral("Qwen 4"),
         QStringLiteral("qrc:/assets/logo_qwen.svg"),
         QStringLiteral("#090512"), QStringLiteral("#110B1E"), QStringLiteral("#150E25"),
         QStringLiteral("#2A1D47"), QStringLiteral("#A855F7"), QStringLiteral("#C084FC")},

        {QStringLiteral("nemochonk"), QStringLiteral("Mistral NemoChonk"),
         QStringLiteral("qrc:/assets/logo_mistral.svg"),
         QStringLiteral("#10080A"), QStringLiteral("#1A0D11"), QStringLiteral("#13090C"),
         QStringLiteral("#351B22"), QStringLiteral("#CF3C4E"), QStringLiteral("#E4B267")},

        {QStringLiteral("deepseek"), QStringLiteral("DeepSeek-V4.1"),
         QStringLiteral("qrc:/assets/logo_deepseek.svg"),
         QStringLiteral("#050D1C"), QStringLiteral("#0A1A33"), QStringLiteral("#061327"),
         QStringLiteral("#183761"), QStringLiteral("#38BDF8"), QStringLiteral("#6F94BF")},

        {QStringLiteral("muse"), QStringLiteral("Meta Muse Glimmer 1.5"),
         QStringLiteral("qrc:/assets/logo_meta.svg"),
         QStringLiteral("#040A16"), QStringLiteral("#0A162B"), QStringLiteral("#071122"),
         QStringLiteral("#1A3561"), QStringLiteral("#0866FF"), QStringLiteral("#7CC4FF")},

        {QStringLiteral("inkling"), QStringLiteral("Inkling-2"),
         QStringLiteral("qrc:/assets/logo_inkling.svg"),
         QStringLiteral("#090611"), QStringLiteral("#120A1F"), QStringLiteral("#180F29"),
         QStringLiteral("#2E1E4D"), QStringLiteral("#F472B6"), QStringLiteral("#A855F7")},

        {QStringLiteral("braid"), QStringLiteral("Braid Toroid"),
         QStringLiteral("qrc:/assets/logo_braid.svg"),
         QStringLiteral("#090C14"), QStringLiteral("#101524"), QStringLiteral("#141B2E"),
         QStringLiteral("#212B42"), QStringLiteral("#A78BFA"), QStringLiteral("#38BDF8")},

        {QStringLiteral("cascade"), QStringLiteral("NVIDIA Nemotron Cascade 3"),
         QStringLiteral("qrc:/assets/logo_nvidia.svg"),
         QStringLiteral("#060E08"), QStringLiteral("#0C1A10"), QStringLiteral("#102315"),
         QStringLiteral("#1D3B25"), QStringLiteral("#76B900"), QStringLiteral("#A3E635")},
    };

    // Keep the exact runner colors for model identities and traces. Large surfaces
    // need a narrower saturation range and a consistent lightness hierarchy.
    struct StudioColors {
        const char *ground, *panel, *cell, *border, *accent, *secondary;
    };
    static const QHash<QString, StudioColors> studioColors = {
        {QStringLiteral("xenobrane"), {"#0b1120", "#131d31", "#1c2941", "#2c405b", "#f4b75b", "#71ccea"}},
        {QStringLiteral("qwen4"),     {"#140f20", "#211a32", "#302542", "#47375e", "#c198fb", "#b8a1ed"}},
        {QStringLiteral("nemochonk"), {"#1a1015", "#291b22", "#39252e", "#54343f", "#ed7c86", "#e6ba79"}},
        {QStringLiteral("deepseek"),  {"#091722", "#102637", "#183548", "#294d64", "#67c9ef", "#96bbda"}},
        {QStringLiteral("muse"),      {"#0c1327", "#142344", "#1e3154", "#344c77", "#7ca8ff", "#9bd5ff"}},
        {QStringLiteral("inkling"),   {"#1a1020", "#2b1931", "#3a2543", "#57375e", "#ef95bd", "#c7a2fa"}},
        {QStringLiteral("braid"),     {"#101326", "#1c213b", "#282e4c", "#3d466b", "#b5a5ff", "#7bc9ec"}},
        {QStringLiteral("cascade"),   {"#0d1915", "#162920", "#20392d", "#375542", "#a2ce68", "#c3df8c"}},
    };

    m_tabsList.clear();
    for (int i = 0; i < m_palettes.size(); ++i) {
        const auto &p = m_palettes[i];
        QVariantMap m;
        m.insert(QStringLiteral("index"), i);
        m.insert(QStringLiteral("id"), p.id);
        m.insert(QStringLiteral("displayName"), p.displayName);
        m.insert(QStringLiteral("logo"), p.logoPath);
        m.insert(QStringLiteral("ground"), p.ground);
        m.insert(QStringLiteral("panel"), p.panel);
        m.insert(QStringLiteral("cell"), p.cell);
        m.insert(QStringLiteral("border"), p.border);
        m.insert(QStringLiteral("accent"), p.accent);
        m.insert(QStringLiteral("secondary"), p.secondary);
        m.insert(QStringLiteral("accentForeground"), foregroundForColor(p.accent));
        m.insert(QStringLiteral("isXenobrane"), i == 0);
        const auto t = studioColors.value(p.id, studioColors.value(QStringLiteral("xenobrane")));
        m.insert(QStringLiteral("studio"), QVariantMap{
            {QStringLiteral("ground"), QString::fromLatin1(t.ground)},
            {QStringLiteral("panel"), QString::fromLatin1(t.panel)},
            {QStringLiteral("cell"), QString::fromLatin1(t.cell)},
            {QStringLiteral("border"), QString::fromLatin1(t.border)},
            {QStringLiteral("accent"), QString::fromLatin1(t.accent)},
            {QStringLiteral("secondary"), QString::fromLatin1(t.secondary)}
        });
        m_tabsList.append(m);
    }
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

QString Theme::activeTabId() const { return m_palettes[m_activeTab].id; }
QString Theme::ground() const { return m_palettes[m_activeTab].ground; }
QString Theme::panel() const { return m_palettes[m_activeTab].panel; }
QString Theme::cell() const { return m_palettes[m_activeTab].cell; }
QString Theme::border() const { return m_palettes[m_activeTab].border; }
QString Theme::tabAccent() const { return m_palettes[m_activeTab].accent; }
QString Theme::tabSecondary() const { return m_palettes[m_activeTab].secondary; }
QString Theme::tabAccentForeground() const { return foregroundForColor(m_palettes[m_activeTab].accent); }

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

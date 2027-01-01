// Autobrane Studio — native Qt6 Quick Omarchy desktop studio for multi-model inference,
// Xenobrane cross-model alignment, and mechanistic interpretability.

#include <QCommandLineParser>
#include <QGuiApplication>
#include <QIcon>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QUrl>

#include "autobrane_flight.h"
#include "autobrane_tile.h"
#include "concept_brane.h"
#include "mapper_reeb.h"
#include "thick_brane.h"
#include "attractor_poincare.h"
#include "strand_tile.h"
#include "emotion_starchart.h"
#include "engine_client.h"
#include "jacobian_lens_canvas.h"
#include "lens_widget.h"
#include "link_canvas.h"
#include "logit_lens_canvas.h"
#include "perplexity_histogram.h"
#include "portalfilepicker.h"
#include "space_viewer.h"
#include "svg_icon_provider.h"
#include "tap_scope.h"
#include "theme.h"
#include "translator.h"
#include "xenobrane_studio.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("autobrane"));
    app.setApplicationDisplayName(QStringLiteral("Autobrane"));
    app.setApplicationVersion(QStringLiteral("0.3.0"));

    // Matches the window to autobrane.desktop, so the compositor (Wayland app_id)
    // and the Omarchy launcher pick up the installed flying-carpet brane icon.
    app.setDesktopFileName(QStringLiteral("autobrane"));
    app.setWindowIcon(QIcon::fromTheme(QStringLiteral("autobrane"),
                                       QIcon(QStringLiteral(":/assets/autobrane.svg"))));

    QQuickStyle::setStyle(QStringLiteral("Material"));

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Autobrane Desktop Studio"));
    parser.addHelpOption();
    parser.addVersionOption();
    QCommandLineOption apiOpt({QStringLiteral("a"), QStringLiteral("api-url")},
                              QStringLiteral("Autobrane server base URL"), QStringLiteral("url"),
                              QStringLiteral("http://127.0.0.1:8010"));
    QCommandLineOption tabOpt({QStringLiteral("t"), QStringLiteral("tab")},
                              QStringLiteral("Initial top-level tab id (xenobrane, qwen4, ...)"),
                              QStringLiteral("id"));
    QCommandLineOption themeOpt(QStringLiteral("theme"),
                                QStringLiteral("Initial palette mode (daylight | obsidian | dark)"),
                                QStringLiteral("mode"));
    parser.addOption(apiOpt);
    parser.addOption(tabOpt);
    parser.addOption(themeOpt);
    parser.process(app);

    Translator translator;
    app.installTranslator(&translator);

    Theme theme;
    if (parser.isSet(tabOpt))
        theme.selectTabById(parser.value(tabOpt));
    if (parser.isSet(themeOpt)) {
        const QString mode = parser.value(themeOpt).toLower();
        if (mode == QStringLiteral("dark") || mode == QStringLiteral("obsidian"))
            theme.setLightMode(false);
        else if (mode == QStringLiteral("light") || mode == QStringLiteral("daylight"))
            theme.setLightMode(true);
    }

    EngineClient engineClient;
    engineClient.setApiBaseUrl(parser.value(apiOpt));
    if (qEnvironmentVariableIsEmpty("AUTOBRANE_OFFSCREEN_TEST"))
        engineClient.startPolling(1800);
    else
        engineClient.setTapSocketPath({});  // Never claim the running studio's socket in previews.

    PortalFilePicker filePicker;

    qmlRegisterType<TapScopeItem>("Autobrane", 1, 0, "TapScopeItem");
    qmlRegisterType<AutobraneFlightItem>("Autobrane", 1, 0, "AutobraneFlightItem");
    qmlRegisterType<SpaceViewerItem>("Autobrane", 1, 0, "SpaceViewerItem");
    qmlRegisterType<LensWidgetItem>("Autobrane", 1, 0, "LensWidgetItem");
    qmlRegisterType<LogitLensCanvas>("Autobrane", 1, 0, "LogitLensCanvas");
    qmlRegisterType<JacobianLensCanvas>("Autobrane", 1, 0, "JacobianLensCanvas");
    qmlRegisterType<PerplexityHistogramItem>("Autobrane", 1, 0, "PerplexityHistogramItem");
    qmlRegisterType<LinkMassCanvas>("Autobrane", 1, 0, "LinkMassCanvas");
    qmlRegisterType<XenobraneStudioItem>("Autobrane", 1, 0, "XenobraneStudioItem");
    qmlRegisterType<AutobraneTileItem>("Autobrane", 1, 0, "AutobraneTile");
    qmlRegisterType<StrandBraneTileItem>("Autobrane", 1, 0, "StrandBraneTile");
    qmlRegisterType<ConceptBraneItem>("Autobrane", 1, 0, "ConceptBraneItem");
    qmlRegisterType<MapperReebItem>("Autobrane", 1, 0, "MapperReebItem");
    qmlRegisterType<ThickBraneItem>("Autobrane", 1, 0, "ThickBraneItem");
    qmlRegisterType<ThickBraneSliceItem>("Autobrane", 1, 0, "ThickBraneSliceItem");
    qmlRegisterType<AttractorPoincareItem>("Autobrane", 1, 0, "AttractorPoincareItem");
    qmlRegisterType<EmotionStarchartItem>("Autobrane", 1, 0, "EmotionStarchartItem");

    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("mono"), new SvgIconProvider());
    QObject::connect(&translator, &Translator::changed, &engine, &QQmlEngine::retranslate);
    engine.rootContext()->setContextProperty(QStringLiteral("translator"), &translator);
    engine.rootContext()->setContextProperty(QStringLiteral("theme"), &theme);
    engine.rootContext()->setContextProperty(QStringLiteral("engine"), &engineClient);
    engine.rootContext()->setContextProperty(QStringLiteral("filePicker"), &filePicker);

    engine.load(QUrl(QStringLiteral("qrc:/Main.qml")));
    if (engine.rootObjects().isEmpty())
        return 1;

    return app.exec();
}

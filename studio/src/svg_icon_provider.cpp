#include "svg_icon_provider.h"

#include <QColor>
#include <QPainter>
#include <QSvgRenderer>

SvgIconProvider::SvgIconProvider()
    : QQuickImageProvider(QQuickImageProvider::Pixmap) {}

QPixmap SvgIconProvider::requestPixmap(const QString &id, QSize *size, const QSize &requestedSize) {
    // Format: "<assetName>/<hexColor>" or "<assetName>" (defaults to #141416)
    const int slash = id.indexOf(QLatin1Char('/'));
    const QString name = (slash > 0) ? id.left(slash) : id;
    QString colorStr = (slash > 0) ? id.mid(slash + 1) : QStringLiteral("141416");
    if (!colorStr.startsWith(QLatin1Char('#')))
        colorStr.prepend(QLatin1Char('#'));

    const QString resourcePath = name.endsWith(QStringLiteral(".svg"))
                                     ? QStringLiteral(":/assets/") + name
                                     : QStringLiteral(":/assets/") + name + QStringLiteral(".svg");

    const int w = requestedSize.width() > 0 ? requestedSize.width() : 64;
    const int h = requestedSize.height() > 0 ? requestedSize.height() : 64;
    if (size)
        *size = QSize(w, h);

    QPixmap pm(w, h);
    pm.fill(Qt::transparent);

    QSvgRenderer renderer(resourcePath);
    if (!renderer.isValid())
        return pm;

    {
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        renderer.render(&p, QRectF(0, 0, w, h));
        const QColor tint(colorStr);
        if (tint.isValid()) {
            p.setCompositionMode(QPainter::CompositionMode_SourceIn);
            p.fillRect(pm.rect(), tint);
        }
    }
    return pm;
}

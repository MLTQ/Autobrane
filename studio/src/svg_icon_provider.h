#pragma once

#include <QQuickImageProvider>

// Renders crisp monochrome vector SVGs from qrc:/assets/<name>.svg tinted to a
// requested hex color: image://mono/<assetName>/<rrggbb>
class SvgIconProvider : public QQuickImageProvider {
public:
    SvgIconProvider();
    QPixmap requestPixmap(const QString &id, QSize *size, const QSize &requestedSize) override;
};

#include "strand_tile.h"
#include "brane_palette.h"

#include <QCursor>
#include <QFontMetricsF>
#include <QHoverEvent>
#include <QImage>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>

namespace {

QColor withAlpha(QColor c, int a) {
    c.setAlpha(std::clamp(a, 0, 255));
    return c;
}

void drawElided(QPainter *p, const QRectF &r, const QString &s, const QColor &c, int px, bool bold,
                Qt::Alignment align) {
    if (r.width() < 6.0 || r.height() < 6.0 || s.isEmpty()) return;
    QFont f = p->font();
    f.setPixelSize(px);
    f.setWeight(bold ? QFont::DemiBold : QFont::Normal);
    p->setFont(f);
    p->setPen(c);
    p->drawText(r, align | Qt::AlignVCenter | Qt::TextSingleLine,
                p->fontMetrics().elidedText(s, Qt::ElideRight, int(r.width())));
}

}  // namespace

StrandBraneTileItem::StrandBraneTileItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);
    setCursor(Qt::PointingHandCursor);
    m_refreshTimer.setSingleShot(true);
    m_refreshTimer.setInterval(45);  // ~22 Hz cap per tile; 9 tiles stay smooth during 80 tok/s decode
    connect(&m_refreshTimer, &QTimer::timeout, this, &StrandBraneTileItem::refreshNow);
    connect(this, &QQuickItem::visibleChanged, this, [this] {
        if (isVisible()) scheduleRefresh();
    });
}

void StrandBraneTileItem::setSurface(QObject *obj) {
    auto *next = qobject_cast<AutobraneFlightItem *>(obj);
    if (m_surface.data() == next) return;
    if (m_surface) disconnect(m_surface, nullptr, this, nullptr);
    m_surface = next;
    if (m_surface) {
        connect(m_surface, &AutobraneFlightItem::frameChanged, this, &StrandBraneTileItem::scheduleRefresh);
        connect(m_surface, &AutobraneFlightItem::flightChanged, this, &StrandBraneTileItem::scheduleRefresh);
        connect(m_surface, &AutobraneFlightItem::packChanged, this, &StrandBraneTileItem::scheduleRefresh);
        connect(m_surface, &AutobraneFlightItem::viewChanged, this, &StrandBraneTileItem::scheduleRefresh);
    }
    emit configChanged();
    scheduleRefresh();
}

void StrandBraneTileItem::setTapIndex(int idx) {
    if (m_tapIndex == idx) return;
    m_tapIndex = idx;
    emit configChanged();
    scheduleRefresh();
}

void StrandBraneTileItem::setModelKey(const QString &k) {
    if (m_modelKey == k) return;
    m_modelKey = k;
    emit configChanged();
    update();
}

void StrandBraneTileItem::setTitle(const QString &t) {
    if (m_title == t) return;
    m_title = t;
    emit configChanged();
    update();
}

void StrandBraneTileItem::setSubtitle(const QString &t) {
    if (m_subtitle == t) return;
    m_subtitle = t;
    emit configChanged();
    update();
}

void StrandBraneTileItem::setAccentColor(const QColor &c) {
    if (!c.isValid() || m_accent == c) return;
    m_accent = c;
    emit configChanged();
    update();
}

void StrandBraneTileItem::setBgColor(const QColor &c) {
    if (!c.isValid() || m_bg == c) return;
    m_bg = c;
    emit configChanged();
    update();
}

void StrandBraneTileItem::setInkColor(const QColor &c) {
    if (!c.isValid() || m_ink == c) return;
    m_ink = c;
    emit configChanged();
    update();
}

void StrandBraneTileItem::scheduleRefresh() {
    if (!isVisible()) return;
    if (!m_refreshTimer.isActive()) m_refreshTimer.start();
}

void StrandBraneTileItem::refreshNow() {
    if (m_surface) {
        m_snap = m_surface->buildTapTile(m_tapIndex, 4);
    } else {
        m_snap = {};
    }
    emit statsChanged();
    update();
}

void StrandBraneTileItem::hoverMoveEvent(QHoverEvent *event) {
    m_hovered = true;
    QString next;
    for (auto it = m_hits.rbegin(); it != m_hits.rend(); ++it) {
        if (it->rect.contains(event->position())) {
            next = it->tip;
            break;
        }
    }
    if (next != m_hoverTip) {
        m_hoverTip = next;
        emit hoverChanged();
    }
    update();
}

void StrandBraneTileItem::hoverLeaveEvent(QHoverEvent *) {
    m_hovered = false;
    if (!m_hoverTip.isEmpty()) {
        m_hoverTip.clear();
        emit hoverChanged();
    }
    update();
}

void StrandBraneTileItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) event->accept();
    else event->ignore();
}

void StrandBraneTileItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && boundingRect().contains(event->position())) {
        emit activated(m_tapIndex);
    }
}

void StrandBraneTileItem::paint(QPainter *p) {
    m_hits.clear();
    const double W = width();
    const double H = height();
    if (W < 40.0 || H < 40.0) return;

    const bool light = m_bg.lightnessF() > 0.5;
    const QColor muted = light ? QColor("#5C5B54") : QColor("#8E8E98");
    QColor accent = m_accent;
    if (light && accent.lightnessF() > 0.55) accent = accent.darker(135);

    p->save();
    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(boundingRect(), m_bg);

    // Header strip: color weave bar + label + subtitle + OOB
    const double headH = 24.0;
    const QRectF head(0, 0, W, headH);
    p->fillRect(head, light ? QColor(236, 235, 230) : QColor(14, 14, 18));
    p->fillRect(QRectF(0, 0, 4, headH), accent);
    drawElided(p, QRectF(10, 0, W * 0.45, headH), m_title.isEmpty() ? m_snap.label : m_title, m_ink, 12, true,
               Qt::AlignLeft);
    QString right;
    if (m_snap.outOfBrane >= 0.f) right = QStringLiteral("OOB %1%").arg(double(m_snap.outOfBrane) * 100.0, 0, 'f', 0);
    if (!m_subtitle.isEmpty()) right = right.isEmpty() ? m_subtitle : (m_subtitle + QStringLiteral("  ·  ") + right);
    drawElided(p, QRectF(W * 0.45, 0, W * 0.55 - 8, headH), right, muted, 10, false, Qt::AlignRight);

    const double pad = 4.0;
    const double footH = 18.0;
    const QRectF plot(pad, headH + pad, W - 2 * pad, H - headH - footH - 2 * pad);

    const int nx = AutobraneFlightItem::kTileLon;
    const int ny = AutobraneFlightItem::kTileLat;
    if (!m_snap.valid || static_cast<int>(m_snap.coarse.size()) < nx * ny || plot.height() < 20.0) {
        drawElided(p, plot, tr("Waiting for pack · %1").arg(m_title), muted, 11, false, Qt::AlignHCenter);
    } else {
        const auto prof = BranePalette::profileFor(m_modelKey, light);
        QImage raster(nx, ny, QImage::Format_RGB32);
        for (int y = 0; y < ny; ++y) {
            auto *dst = reinterpret_cast<QRgb *>(raster.scanLine(ny - 1 - y));
            for (int x = 0; x < nx; ++x) {
                const float v = std::clamp(m_snap.coarse[static_cast<std::size_t>(y * nx + x)], 0.f, 1.f);
                dst[x] = BranePalette::toQColor(BranePalette::sampleRamp(prof, v)).rgb();
            }
        }
        const double dx = plot.width() / double(nx - 1);
        const double dy = plot.height() / double(ny - 1);
        p->save();
        p->setClipRect(plot);
        p->setRenderHint(QPainter::SmoothPixmapTransform, true);
        p->drawImage(plot.adjusted(-dx * 0.5, -dy * 0.5, dx * 0.5, dy * 0.5), raster);

        // Sparse isolines (marching squares on the coarse field)
        for (int level = 1; level <= 6; ++level) {
            const double iso = level * 0.14;
            QPainterPath lines;
            for (int y = 0; y < ny - 1; ++y) {
                for (int x = 0; x < nx - 1; ++x) {
                    const float *g = m_snap.coarse.data() + y * nx + x;
                    const double v[4] = {g[0], g[1], g[nx + 1], g[nx]};
                    QPointF pts[4];
                    int count = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int j = (i + 1) % 4;
                        if ((v[i] >= iso) == (v[j] >= iso)) continue;
                        const double t = (iso - v[i]) / (v[j] - v[i]);
                        const double u = (i == 0) ? t : (i == 1) ? 1.0 : (i == 2) ? (1.0 - t) : 0.0;
                        const double b = (i == 0) ? 0.0 : (i == 1) ? t : (i == 2) ? 1.0 : (1.0 - t);
                        pts[count++] = {plot.left() + (x + u) * dx, plot.bottom() - (y + b) * dy};
                    }
                    for (int i = 0; i + 1 < count; i += 2) {
                        lines.moveTo(pts[i]);
                        lines.lineTo(pts[i + 1]);
                    }
                }
            }
            p->setPen(QPen(BranePalette::mapContourColor(prof, float(iso), level % 3 == 0),
                           level % 3 == 0 ? 0.9 : 0.5));
            p->drawPath(lines);
        }

        // Peak markers with labels for the top concepts of this strand
        QFont f = p->font();
        f.setPixelSize(10);
        f.setWeight(QFont::DemiBold);
        p->setFont(f);
        QFontMetricsF fm(f);
        std::vector<QRectF> placed;
        const QColor tagBg = light ? QColor(236, 235, 230, 235) : QColor(9, 9, 12, 225);
        const int nShow = std::min<int>(3, static_cast<int>(m_snap.topIds.size()));
        for (int i = 0; i < nShow; ++i) {
            const QPointF loc = m_snap.topLoc[static_cast<std::size_t>(i)];
            const QPointF pt(plot.center().x() + plot.width() * 0.5 * loc.x(),
                             plot.center().y() - plot.height() * 0.5 * loc.y());
            const bool lead = (i == 0);
            const QColor c = lead ? accent : m_ink;
            p->setBrush(m_bg);
            p->setPen(QPen(c, lead ? 1.8 : 1.1));
            const double r = lead ? 4.0 : 2.8;
            p->drawRect(QRectF(pt.x() - r, pt.y() - r, 2 * r, 2 * r));

            const QString name = m_snap.topNames.value(i);
            const QString txt = lead ? QStringLiteral("%1 %2").arg(name.left(20)).arg(double(m_snap.topSims[0]), 0, 'f', 2)
                                     : name.left(16);
            const double tw = std::min(plot.width() * 0.6, fm.horizontalAdvance(txt) + 10.0);
            const double th = 15.0;
            double bx = pt.x() + 7.0;
            if (bx + tw > plot.right() - 3.0) bx = pt.x() - tw - 7.0;
            bx = std::clamp(bx, plot.left() + 3.0, std::max(plot.left() + 3.0, plot.right() - tw - 3.0));
            const double by = std::clamp(pt.y() - th * 0.5, plot.top() + 3.0,
                                         std::max(plot.top() + 3.0, plot.bottom() - th - 3.0));
            const QRectF pill(bx, by, tw, th);
            bool overlaps = false;
            for (const auto &e : placed) {
                if (pill.adjusted(-2, -2, 2, 2).intersects(e)) {
                    overlaps = true;
                    break;
                }
            }
            const QString tip = QStringLiteral("%1 · %2 · cos %3")
                                    .arg(m_title, name)
                                    .arg(double(m_snap.topSims[static_cast<std::size_t>(i)]), 0, 'f', 4);
            m_hits.push_back({QRectF(pt.x() - 7, pt.y() - 7, 14, 14), tip});
            if (overlaps) continue;
            placed.push_back(pill);
            p->setBrush(tagBg);
            p->setPen(QPen(withAlpha(c, lead ? 240 : 160), lead ? 1.1 : 0.8));
            p->drawRect(pill);
            drawElided(p, pill.adjusted(4, 0, -4, 0), txt, c, 10, lead, Qt::AlignHCenter);
            m_hits.push_back({pill, tip});
        }
        p->restore();
    }

    // Footer: lead concept + token being viewed
    const QRectF foot(0, H - footH, W, footH);
    QString footTxt;
    if (!m_snap.topNames.isEmpty() && m_snap.live) {
        footTxt = QStringLiteral("Peak: %1").arg(m_snap.topNames.first());
    } else if (!m_snap.live) {
        footTxt = tr("Idle · send a prompt");
    }
    drawElided(p, QRectF(10, foot.top(), W * 0.62, footH), footTxt, m_ink, 10, false, Qt::AlignLeft);
    if (m_snap.live && !m_snap.tokenText.isEmpty()) {
        QString tok = m_snap.tokenText;
        tok.replace(QLatin1Char('\n'), QStringLiteral("\\n"));
        drawElided(p, QRectF(W * 0.62, foot.top(), W * 0.38 - 8, footH), QStringLiteral("\"%1\"").arg(tok), muted,
                   10, false, Qt::AlignRight);
    }

    // Frame: accent weave border (thicker on hover)
    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(withAlpha(accent, m_hovered ? 255 : 150), m_hovered ? 2.0 : 1.0));
    p->drawRect(QRectF(0.5, 0.5, W - 1.0, H - 1.0));
    p->restore();
}

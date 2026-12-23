#include "autobrane_tile.h"
#include "brane_atlas.h"
#include "brane_palette.h"
#include "xenobrane_studio.h"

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

QColor tint(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(std::lerp(a.redF(), b.redF(), t),
                            std::lerp(a.greenF(), b.greenF(), t),
                            std::lerp(a.blueF(), b.blueF(), t));
}

QColor alphaCol(QColor c, int a) {
    c.setAlpha(a);
    return c;
}

void drawTextElided(QPainter *p, QRectF r, const QString &s, QColor c, int px,
                    bool bold = false, Qt::Alignment align = Qt::AlignLeft) {
    if (r.width() < 6.0 || r.height() < 6.0) return;
    auto font = p->font();
    font.setPixelSize(px);
    font.setWeight(bold ? QFont::DemiBold : QFont::Normal);
    p->setFont(font);
    p->setPen(c);
    p->drawText(r, align | Qt::AlignVCenter | Qt::TextSingleLine,
                p->fontMetrics().elidedText(s, Qt::ElideRight, int(r.width())));
}

}  // namespace

AutobraneTileItem::AutobraneTileItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);
    setCursor(Qt::PointingHandCursor);
}

QObject *AutobraneTileItem::studio() const { return m_studio.data(); }

void AutobraneTileItem::setStudio(QObject *obj) {
    auto *next = qobject_cast<XenobraneStudioItem *>(obj);
    if (m_studio.data() == next) return;
    if (m_studio) disconnect(m_studio, nullptr, this, nullptr);
    m_studio = next;
    reconnectStudio();
    emit configChanged();
    refreshFromStudio();
}

void AutobraneTileItem::setModelId(const QString &id) {
    if (m_modelId == id) return;
    m_modelId = id;
    emit configChanged();
    refreshFromStudio();
}

void AutobraneTileItem::setBgColor(const QColor &c) {
    if (!c.isValid() || m_bgColor == c) return;
    m_bgColor = c;
    emit configChanged();
    update();
}

void AutobraneTileItem::reconnectStudio() {
    if (!m_studio) return;
    connect(m_studio, &XenobraneStudioItem::flightChanged, this, &AutobraneTileItem::refreshFromStudio);
    connect(m_studio, &XenobraneStudioItem::bundleChanged, this, &AutobraneTileItem::refreshFromStudio);
    connect(m_studio, &XenobraneStudioItem::viewChanged, this, &AutobraneTileItem::refreshFromStudio);
    connect(m_studio, &XenobraneStudioItem::flightOutputsChanged, this, &AutobraneTileItem::refreshFromStudio);
}

void AutobraneTileItem::refreshFromStudio() {
    if (m_studio && !m_modelId.isEmpty()) {
        const auto snap = m_studio->buildAutobraneTile(m_modelId);
        m_displayName = snap.displayName;
        m_accentColor = snap.color;
        m_braneTag = snap.braneTag;
        m_topConcept = snap.topConcept;
        m_peakCosine = double(snap.peakCosine);
        m_outOfBrane = double(snap.outOfBrane);
        m_depthLabel = snap.depthLabel;
        m_tokenText = snap.tokenText;
        m_state = snap.state;
        m_hasDistinctAutobrane = snap.hasDistinctAutobrane;
        emit statsChanged();
    }
    update();
}

void AutobraneTileItem::hoverMoveEvent(QHoverEvent *event) {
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
}

void AutobraneTileItem::hoverLeaveEvent(QHoverEvent *) {
    if (!m_hoverTip.isEmpty()) {
        m_hoverTip.clear();
        emit hoverChanged();
    }
}

void AutobraneTileItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        event->accept();
    } else {
        event->ignore();
    }
}

void AutobraneTileItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && !m_modelId.isEmpty() &&
        boundingRect().contains(event->position())) {
        emit inspectRequested(m_modelId);
    }
}

void AutobraneTileItem::paint(QPainter *p) {
    m_hits.clear();
    const double W = width();
    const double H = height();
    if (W < 32.0 || H < 32.0) return;

    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor kGround = m_bgColor;
    const QColor kInk = light ? QColor("#141416") : QColor("#F2F2F5");
    const QColor kMuted = light ? QColor("#5C5B54") : QColor("#8E8E98");
    const QColor kTagBg = light ? QColor(236, 235, 230, 238) : QColor(9, 9, 12, 232);

    p->save();
    p->setRenderHint(QPainter::Antialiasing, true);
    p->setClipRect(boundingRect());
    p->fillRect(boundingRect(), kGround);

    if (!m_studio || m_modelId.isEmpty()) {
        drawTextElided(p, boundingRect().adjusted(12, 0, -12, 0),
                       tr("Waiting for trace…"), kMuted, 11, false, Qt::AlignHCenter);
        p->restore();
        return;
    }

    const auto snap = m_studio->buildAutobraneTile(m_modelId);
    QColor accent = snap.color.isValid() ? snap.color : QColor(light ? "#0369A1" : "#38BDF8");
    if (light && accent.lightnessF() > 0.52) accent = accent.darker(140);

    if (!snap.valid || !snap.atlas || snap.terrain.size() < size_t(BraneAtlas::kNGrid)) {
        QString msg;
        QColor msgCol = kMuted;
        if (!snap.error.isEmpty()) {
            msg = tr("Error: %1").arg(snap.error);
            msgCol = light ? QColor("#B91C1C") : QColor("#F87171");
        } else if (snap.state == QLatin1String("loading")) {
            msg = tr("Loading %1…").arg(snap.displayName);
            msgCol = accent;
        } else if (snap.state == QLatin1String("generating")) {
            msg = tr("%1 tok%2")
                      .arg(snap.generatedTokens)
                      .arg(snap.decodeTps > 0.1 ? QStringLiteral(" · %1 t/s").arg(snap.decodeTps, 0, 'f', 1)
                                                : QString());
            msgCol = light ? QColor("#047857") : QColor("#34D399");
        } else if (snap.state == QLatin1String("extracting")) {
            msg = tr("Extracting…");
            msgCol = accent;
        } else if (snap.state == QLatin1String("queued")) {
            msg = tr("Queued…");
        } else if (snap.state == QLatin1String("cancelled")) {
            msg = tr("Stopped");
        } else {
            msg = tr("Run flight · %1").arg(snap.displayName);
        }
        drawTextElided(p, boundingRect().adjusted(14, 0, -14, 0), msg, msgCol, 11,
                       snap.state == QLatin1String("generating"), Qt::AlignHCenter);
        p->restore();
        return;
    }

    const bool useGutters = (W >= 360.0 && H >= 150.0);
    const double pad = 6.0;
    const double gutter = useGutters ? std::clamp(W * 0.23, 86.0, 126.0) : 0.0;
    const QRectF plot(pad + gutter, pad, W - 2.0 * (pad + gutter), H - 2.0 * pad);
    if (plot.width() < 40.0 || plot.height() < 40.0) {
        p->restore();
        return;
    }

    const auto braneProf = BranePalette::profileFor(m_modelId, light);
    const int nx = BraneAtlas::kNLon;
    const int ny = BraneAtlas::kNLat;
    const double dx = plot.width() / double(nx - 1);
    const double dy = plot.height() / double(ny - 1);

    QImage raster(nx, ny, QImage::Format_RGB32);
    for (int y = 0; y < ny; ++y) {
        auto *dst = reinterpret_cast<QRgb *>(raster.scanLine(ny - 1 - y));
        for (int x = 0; x < nx; ++x) {
            dst[x] = BranePalette::toQColor(BranePalette::sampleRamp(braneProf, snap.terrain[size_t(y * nx + x)])).rgb();
        }
    }

    p->save();
    p->setClipRect(plot);
    p->setRenderHint(QPainter::SmoothPixmapTransform, true);
    p->drawImage(plot.adjusted(-dx * 0.5, -dy * 0.5, dx * 0.5, dy * 0.5), raster);

    p->setPen(QPen(alphaCol(braneProf.darkFloor ? QColor("#F2F2F5") : kInk, braneProf.darkFloor ? 22 : (light ? 24 : 20)), 0.75));
    for (int i = 1; i < 8; ++i) {
        const double x = plot.x() + plot.width() * double(i) / 8.0;
        p->drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()));
        if (i % 2 == 0) {
            const double y = plot.y() + plot.height() * double(i) / 8.0;
            p->drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
        }
    }

    // Fine hierarchical topographic isolines (16 levels @ 0.06 step; every 4th is a crisp index contour)
    for (int level = 1; level <= 16; ++level) {
        const double iso = level * 0.06;
        QPainterPath lines;
        for (int y = 0; y < ny - 1; ++y) {
            for (int x = 0; x < nx - 1; ++x) {
                const float *g = snap.terrain.data() + y * nx + x;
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
                if (count == 4 && (((v[0] + v[1] + v[2] + v[3]) * 0.25 >= iso) != (v[0] >= iso))) {
                    std::swap(pts[1], pts[3]);
                }
                for (int i = 0; i < count; i += 2) {
                    lines.moveTo(pts[i]);
                    lines.lineTo(pts[i + 1]);
                }
            }
        }
        const bool isMajor = (level % 4) == 0;
        p->setPen(QPen(BranePalette::mapContourColor(braneProf, float(iso), isMajor), isMajor ? 0.95 : 0.50));
        p->drawPath(lines);
    }
    p->restore();

    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(alphaCol(accent, light ? 150 : 110), 1.0));
    p->drawRect(plot);

    struct PeakRow {
        int id = 0;
        QString name;
        QPointF loc;
        QColor color;
        float cosVal = 0.f;
    };
    const int nShow = std::min<int>(useGutters ? 6 : 4, static_cast<int>(snap.topIds.size()));
    std::vector<PeakRow> rows;
    rows.reserve(size_t(nShow));
    const auto &atlas = *snap.atlas;
    for (int i = 0; i < nShow; ++i) {
        const int cid = snap.topIds[size_t(i)];
        if (cid < 0 || cid >= atlas.conceptCount()) continue;
        const auto &c = atlas.concepts[size_t(cid)];
        QColor col = accent;
        if (c.domainId >= 0 && size_t(c.domainId) < atlas.domains.size()) {
            col = atlas.domains[size_t(c.domainId)].color;
        }
        const float cv = (i < int(snap.topSims.size())) ? snap.topSims[size_t(i)] : 0.f;
        rows.push_back({cid, c.name, {c.lon, c.lat}, col, cv});
    }

    if (useGutters && !rows.empty()) {
        std::vector<const PeakRow *> order;
        for (const auto &r : rows) order.push_back(&r);
        std::stable_sort(order.begin(), order.end(),
                         [](const PeakRow *a, const PeakRow *b) { return a->loc.x() < b->loc.x(); });
        auto split = order.begin() + (order.size() + 1) / 2;
        auto byLat = [](const PeakRow *a, const PeakRow *b) { return a->loc.y() > b->loc.y(); };
        std::stable_sort(order.begin(), split, byLat);
        std::stable_sort(split, order.end(), byLat);

        const int leadId = rows.front().id;
        for (auto it = order.begin(); it != order.end(); ++it) {
            const PeakRow &r = **it;
            const bool left = (it < split);
            const bool lead = (r.id == leadId);
            const int sideCount = int(left ? (split - order.begin()) : (order.end() - split));
            const double slot = plot.height() / double(std::max(1, sideCount));
            const double cy = plot.top() + (double(it - (left ? order.begin() : split)) + 0.5) * slot;
            const double edge = left ? plot.left() : plot.right();
            const QPointF pt(plot.center().x() + plot.width() * 0.5 * r.loc.x(),
                             plot.center().y() - plot.height() * 0.5 * r.loc.y());
            const QRectF box(left ? pad : (edge + 6.0), cy - slot * 0.5, gutter - 6.0, slot);
            QColor c = lead ? accent : tint(r.color, kInk, light ? 0.65 : 0.45);
            if (light && c.lightnessF() > 0.50) c = c.darker(140);

            QPainterPath leader(pt);
            leader.lineTo(QPointF(std::lerp(edge, pt.x(), 0.2), cy));
            leader.lineTo(QPointF(edge + (left ? -4.0 : 4.0), cy));
            p->setPen(QPen(alphaCol(kGround, 170), 2.4));
            p->drawPath(leader);
            p->setPen(QPen(alphaCol(c, lead ? 255 : 180), lead ? 1.4 : 0.9));
            p->drawPath(leader);

            p->setBrush(kGround);
            p->setPen(QPen(c, lead ? 1.8 : 1.2));
            const double pr = lead ? 4.2 : 3.0;
            p->drawRect(QRectF(pt.x() - pr, pt.y() - pr, pr * 2.0, pr * 2.0));
            p->setPen(Qt::NoPen);
            p->setBrush(c);
            p->drawRect(QRectF(pt.x() - 1.4, pt.y() - 1.4, 2.8, 2.8));
            p->setBrush(Qt::NoBrush);

            const Qt::Alignment align = left ? Qt::AlignRight : Qt::AlignLeft;
            const bool twoLine = slot > 28.0;
            drawTextElided(p, {box.left(), cy - (twoLine ? 14.0 : 7.0), box.width(), 14.0},
                           r.name, lead ? c : kInk, 11, lead, align);
            if (twoLine) {
                drawTextElided(p, {box.left(), cy, box.width(), 13.0},
                               QString::number(r.cosVal, 'f', 3), c, 10, false, align);
            }
            const QString tip = QStringLiteral("%1 · cos %2")
                                    .arg(r.name)
                                    .arg(QString::number(r.cosVal, 'f', 4));
            m_hits.push_back({box, tip});
            m_hits.push_back({QRectF(pt.x() - 7.0, pt.y() - 7.0, 14.0, 14.0), tip});
        }
    } else {
        std::vector<QRectF> placed;
        QFont f = p->font();
        f.setPixelSize(10);
        f.setWeight(QFont::DemiBold);
        QFontMetricsF fm(f);
        for (int i = 0; i < int(rows.size()); ++i) {
            const auto &r = rows[size_t(i)];
            const bool lead = (i == 0);
            const QPointF pt(plot.center().x() + plot.width() * 0.5 * r.loc.x(),
                             plot.center().y() - plot.height() * 0.5 * r.loc.y());
            QColor c = lead ? accent : tint(r.color, kInk, light ? 0.65 : 0.45);
            if (light && c.lightnessF() > 0.50) c = c.darker(140);
            p->setBrush(kGround);
            p->setPen(QPen(c, lead ? 1.8 : 1.2));
            const double pr = lead ? 4.0 : 2.8;
            p->drawRect(QRectF(pt.x() - pr, pt.y() - pr, pr * 2.0, pr * 2.0));

            const QString txt = lead ? QStringLiteral("%1 %2").arg(r.name.left(18), QString::number(r.cosVal, 'f', 2))
                                     : r.name.left(16);
            const double tw = std::min(plot.width() * 0.55, fm.horizontalAdvance(txt) + 10.0);
            const double th = 16.0;
            double bx = pt.x() + 7.0;
            if (bx + tw > plot.right() - 4.0) bx = pt.x() - tw - 7.0;
            bx = std::clamp(bx, plot.left() + 4.0, std::max(plot.left() + 4.0, plot.right() - tw - 4.0));
            const double by = std::clamp(pt.y() - th * 0.5, plot.top() + 4.0,
                                         std::max(plot.top() + 4.0, plot.bottom() - th - 4.0));
            const QRectF pill(bx, by, tw, th);
            bool overlaps = false;
            for (const auto &ex : placed) {
                if (pill.adjusted(-2, -2, 2, 2).intersects(ex)) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                placed.push_back(pill);
                p->setBrush(kTagBg);
                p->setPen(QPen(alphaCol(c, lead ? 240 : 165), lead ? 1.2 : 0.9));
                p->drawRect(pill);
                drawTextElided(p, pill.adjusted(4, 0, -4, 0), txt, lead ? c : kInk, 10, lead, Qt::AlignHCenter);
                m_hits.push_back({pill, QStringLiteral("%1 · cos %2").arg(r.name, QString::number(r.cosVal, 'f', 4))});
            }
        }
    }

    p->restore();
}

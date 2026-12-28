#include "flight_canvas.h"
#include "brane_palette.h"

#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
struct CanvasPalette {
    bool light = false;
    QColor ink;
    QColor muted;
    QColor sea;
    QColor clay;
};
CanvasPalette paletteFor(const QColor &ground) {
    const bool light = ground.lightnessF() > 0.5;
    if (light) {
        return {true, QColor("#141416"), QColor("#5C5B54"), QColor("#0369A1"), QColor("#B91C1C")};
    }
    return {false, QColor("#F2F2F5"), QColor("#8E8E98"), QColor("#38BDF8"), QColor("#F87171")};
}
QColor tint(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0., 1.);
    return QColor::fromRgbF(std::lerp(a.redF(), b.redF(), t), std::lerp(a.greenF(), b.greenF(), t),
                            std::lerp(a.blueF(), b.blueF(), t));
}
QColor alpha(QColor c, int a) {
    c.setAlpha(a);
    return c;
}
void label(QPainter *p, QRectF r, const QString &s, QColor c, int size,
           bool bold = false, Qt::Alignment align = Qt::AlignLeft) {
    if (r.width() < 4) return;
    auto font = p->font();
    font.setPixelSize(size);
    font.setWeight(bold ? QFont::DemiBold : QFont::Normal);
    p->setFont(font);
    p->setPen(c);
    p->drawText(r, align | Qt::AlignVCenter | Qt::TextSingleLine,
                p->fontMetrics().elidedText(s, Qt::ElideRight, int(r.width())));
}
QString score(double value, int digits = 2) {
    return QString::number(std::abs(value) < 0.5 * std::pow(10., -digits) ? 0. : value, 'f', digits);
}
}

FlightCanvas::FlightCanvas(QQuickItem *parent) : QQuickPaintedItem(parent), m_probes(this) {
    connect(&m_probes, &SelfieComparison::changed, this, [this] { update(); });
}

void FlightCanvas::setProbing(bool value) {
    if (value == m_probing) return;
    m_probing = value;
    emit presentationChanged();
    update();
}

void FlightCanvas::probeAt(qreal x, qreal y) {
    if (!m_probing || m_mode != "map" || m_probes.busy() || m_plot.isEmpty()) return;
    const int id = readoutHit(x, y).value("conceptId", -1).toInt();
    if (id < 0 && !m_plot.contains({x, y})) return;
    captureProbe(id, {2 * (x - m_plot.left()) / m_plot.width() - 1,
                      1 - 2 * (y - m_plot.top()) / m_plot.height()});
}

int FlightCanvas::nearestConcept(QPointF location, int count, const std::function<QPointF(int)> &at) {
    int best = -1;
    double distance = std::numeric_limits<double>::infinity();
    for (int i = 0; i < count; ++i) {
        const auto offset = location - at(i);
        const auto d = QPointF::dotProduct(offset, offset);
        if (d < distance) {
            best = i;
            distance = d;
        }
    }
    return best;
}

void FlightCanvas::setDisplayMode(const QString &mode) {
    if (mode == m_mode || (mode != "stack" && mode != "map" && mode != "layers" && mode != "models" && mode != "concept" && mode != "mapper" && mode != "thick" && mode != "attractor")) return;
    m_mode = mode;
    m_plot = {};
    if (mode != "stack" && mode != "map") m_probing = false;
    setAcceptHoverEvents(mode == "stack");
    m_hits.clear();
    emit presentationChanged();
    update();
}
void FlightCanvas::setDetailedMesh(bool value) {
    if (m_detailed == value) return;
    m_detailed = value;
    emit presentationChanged();
    update();
}

QVariantMap FlightCanvas::readoutHit(qreal x, qreal y) const {
    for (auto it = m_hits.rbegin(); it != m_hits.rend(); ++it) {
        if (it->box.contains({x, y}))
            return {{"conceptId", it->id}, {"depthIndex", it->depth}, {"modelId", it->model},
                    {"tip", it->tip}, {"score", it->score}};
    }
    return {};
}

void FlightCanvas::Frame::addColumn(Column column, std::span<const float> z,
                                    std::span<const float> basis, int dimensions) {
    // Only score the displayed concepts. No full-atlas search per layer.
    columns.push_back(std::move(column));
    for (auto &row : rows) {
        const auto u = basis.subspan(size_t(row.id) * dimensions, dimensions);
        row.scores.push_back(std::inner_product(z.begin(), z.begin() + std::min(u.size(), z.size()),
                                                u.begin(), 0.f));
    }
}

void FlightCanvas::drawPeakCallout(QPainter *p, QPointF point, const QString &name, double cosine, QColor accent) {
    if (point.x() < 12 || point.y() < 85 || point.x() > width() - 12 || point.y() > height() - 20)
        return;
    p->save();
    auto font = p->font();
    font.setFamily(QStringLiteral("monospace"));
    font.setPixelSize(11);
    font.setWeight(QFont::DemiBold);
    const QString text = name + "  " + score(cosine, 3);
    const double w = std::min(width() * .36, QFontMetricsF(font).horizontalAdvance(text) + 20);
    const bool right = point.x() < width() / 2;
    const double x = right ? point.x() + 42 : point.x() - 42;
    const double y = point.y() + (point.y() > 175 ? -72 : 60);
    const QRectF box(right ? x : x - w, y - 12, w, 24);
    QPainterPath path(point);
    path.lineTo(point.x() + (right ? 24 : -24), y);
    path.lineTo(x, y);
    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(accent, 1.3));
    p->drawPath(path);
    p->setBrush(QColor(20, 20, 22, 245));
    p->setPen(QPen(accent, 1.2));
    p->drawRect(QRectF(point.x() - 3.5, point.y() - 3.5, 7.0, 7.0));
    p->setPen(QPen(QColor("#3C3C46"), 1.0));
    p->drawRect(box);
    p->fillRect(QRectF(box.left(), box.top(), box.width(), 2.0), accent);
    label(p, box.adjusted(8, 2, -8, 0), text, QColor("#F2F1EC"), 11, true, Qt::AlignHCenter);
    p->restore();
}

void FlightCanvas::paintReadout(QPainter *p, const Frame &f) {
    m_hits.clear();
    m_plot = {};
    const auto pal = paletteFor(f.ground);
    p->save();
    p->setRenderHint(QPainter::Antialiasing);
    p->setClipRect(boundingRect());
    p->fillRect(boundingRect(), f.ground);
    const bool map = m_mode == "map", models = m_mode == "models";
    const bool compact = width() < 650 || height() < 400;
    const double pad = compact ? 10 : 18, w = width() - 2 * pad;
    const QRectF area(pad, compact ? 50 : 62, w, height() - (compact ? 76 : 96));
    const QString title = map ? tr("Map") : models ? tr("Models") : tr("Layers");
    label(p, {pad, 3, w, 27}, title, pal.ink, compact ? 14 : 16, true);
    label(p, {pad, 28, w, 20}, f.context, pal.muted, compact ? 10 : 11);
    if (area.height() < 154 || w < 270 || f.rows.empty() || (map ? f.terrain.empty() : f.columns.empty())) {
        label(p, boundingRect(), f.rows.empty() ? tr("Waiting for a trace") : tr("Expand the view"),
              pal.muted, 12, false, Qt::AlignHCenter);
    } else {
        if (map) paintMap(p, f, area);
        else paintMatrix(p, f, area);
        const auto hint = m_probing ? tr("Click point or label to drop SelfIE probe")
            : map ? tr("Click: track · Shift+Click: pin")
            : models ? tr("Click column to focus model")
                     : tr("Click cell to focus layer & concept");
        label(p, {pad, area.bottom(), w, height() - area.bottom()}, hint, pal.muted, compact ? 10 : 11);
    }
    p->restore();
}

void FlightCanvas::paintMap(QPainter *p, const Frame &f, const QRectF &area) {
    const auto pal = paletteFor(f.ground);
    const double w = area.width(), h = area.height();
    const bool compact = w < 640;
    const double gutter = std::min(171., w * .185);
    const QRectF plot = area.adjusted(gutter, 0, -gutter, 0);
    m_plot = plot;
    const QColor base = tint(f.ground, pal.ink, pal.light ? .02 : .04);
    const auto braneProf = BranePalette::profileFor(f.modelKey, pal.light);
    auto ramp = [&](double z) {
        if (f.diverging) return tint(base, z < 0 ? f.negative : f.positive, std::sqrt(std::abs(z)));
        return BranePalette::toQColor(BranePalette::sampleRamp(braneProf, float(z)));
    };
    const double key = compact ? 68 : 112;
    const double kx = area.right() - key - 20;
    label(p, {area.left() + 116, 3, kx - area.left() - 149, 27},
          f.diverging ? f.difference : tr("Height"), pal.muted, 11, false, Qt::AlignRight);
    label(p, {kx - 30, 3, 23, 27}, f.diverging ? "−1" : "0", pal.muted, 11, false, Qt::AlignRight);
    label(p, {area.right() - 12, 3, 12, 27}, "1", pal.muted, 11);
    QLinearGradient keyFill(kx, 0, kx + key, 0);
    for (int i = 0; i <= 32; ++i) keyFill.setColorAt(i / 32., ramp(f.diverging ? i / 16. - 1 : i / 32.));
    p->fillRect(QRectF(kx, 13, key, 6), keyFill);

    const int nx = f.nx, ny = f.ny;
    const double dx = plot.width() / (nx - 1), dy = plot.height() / (ny - 1);
    QImage raster(nx, ny, QImage::Format_RGB32);
    for (int y = 0; y < ny; ++y) {
        auto *dst = reinterpret_cast<QRgb *>(raster.scanLine(ny - 1 - y));
        for (int x = 0; x < nx; ++x) dst[x] = ramp(f.terrain[y * nx + x]).rgb();
    }
    p->save();
    p->setClipRect(plot);
    p->setRenderHint(QPainter::SmoothPixmapTransform);
    p->drawImage(plot.adjusted(-dx/2, -dy/2, dx/2, dy/2), raster);
    p->setPen(QPen(alpha(braneProf.darkFloor ? QColor("#F2F2F5") : pal.ink, braneProf.darkFloor ? 22 : (pal.light ? 24 : 20)), 0.8));
    for (int i = 1; i < 12; ++i) {
        const double x = plot.x() + plot.width() * i / 12.;
        p->drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()));
        if (i % 2 == 0) {
            const double y = plot.y() + plot.height() * i / 12.;
            p->drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
        }
    }

    // Fine hierarchical topographic isolines (24 levels @ 0.04 step; every 5th is a crisp index contour)
    const int minLvl = f.diverging ? -12 : 1;
    const int maxLvl = f.diverging ? 12 : 24;
    const double stepIso = f.diverging ? 0.08 : 0.04;
    const int majorMod = f.diverging ? 3 : 5;
    for (int level = minLvl; level <= maxLvl; ++level) {
        if (!level) continue;
        const double iso = level * stepIso;
        QPainterPath lines;
        for (int y = 0; y < ny - 1; ++y) {
            for (int x = 0; x < nx - 1; ++x) {
                const auto *g = f.terrain.data() + y * nx + x;
                const double v[] = {g[0], g[1], g[nx + 1], g[nx]};
                QPointF points[4];
                int count = 0;
                for (int i = 0; i < 4; ++i) {
                    const int j = (i + 1) % 4;
                    if ((v[i] >= iso) == (v[j] >= iso)) continue;
                    const double t = (iso - v[i]) / (v[j] - v[i]);
                    const double u = i == 0 ? t : i == 1 ? 1 : i == 2 ? 1 - t : 0;
                    const double b = i == 0 ? 0 : i == 1 ? t : i == 2 ? 1 : 1 - t;
                    points[count++] = {plot.left() + (x + u) * dx, plot.bottom() - (y + b) * dy};
                }
                if (count == 4 && (((v[0]+v[1]+v[2]+v[3]) / 4 >= iso) != (v[0] >= iso)))
                    std::swap(points[1], points[3]);
                for (int i = 0; i < count; i += 2) {
                    lines.moveTo(points[i]);
                    lines.lineTo(points[i+1]);
                }
            }
        }
        const bool isMajor = (std::abs(level) % majorMod) == 0;
        const QColor isoCol = f.diverging
                                  ? alpha((std::abs(iso) > 0.55 && !pal.light) ? f.ground : pal.ink, isMajor ? 145 : 64)
                                  : BranePalette::mapContourColor(braneProf, float(iso), isMajor);
        p->setPen(QPen(isoCol, isMajor ? 1.0 : 0.55));
        p->drawPath(lines);
    }
    p->restore();
    p->setBrush(Qt::NoBrush);
    p->setPen(alpha(pal.ink, pal.light ? 95 : 52));
    p->drawRect(plot);

    std::vector<const Row *> order;
    for (auto &r : f.rows) order.push_back(&r);
    std::stable_sort(order.begin(), order.end(), [](auto a, auto b) { return a->location.x() < b->location.x(); });
    auto split = order.begin() + (order.size() + 1) / 2;
    const auto byLatitude = [](auto a, auto b) { return a->location.y() > b->location.y(); };
    std::stable_sort(order.begin(), split, byLatitude);
    std::stable_sort(split, order.end(), byLatitude);
    const auto selected = f.selected < 0 ? f.rows.front().id : f.selected;
    for (auto it = order.begin(); it != order.end(); ++it) {
        const Row &r = **it;
        const bool left = it < split, active = r.id == selected;
        const double slot = h / (left ? split - order.begin() : order.end() - split);
        const double cy = area.top() + (it - (left ? order.begin() : split) + .5) * slot;
        const double edge = left ? plot.left() : plot.right();
        const auto pt = QPointF(plot.center().x() + plot.width() * .5 * r.location.x(),
                                plot.center().y() - plot.height() * .5 * r.location.y());
        const QRectF box(left ? area.left() : edge + 9, cy - slot * .5, gutter - 9, slot);
        QColor c = active ? f.accent : tint(r.color, pal.ink, pal.light ? .65 : .42);
        if (pal.light && c.lightnessF() > 0.50) c = c.darker(145);
        QPainterPath leader(pt);
        leader.lineTo(QPointF(std::lerp(edge, pt.x(), .18), cy));
        leader.lineTo(QPointF(edge + (left ? -5 : 5), cy));
        p->setPen(QPen(alpha(f.ground, 175), 2.6));
        p->drawPath(leader);
        p->setPen(QPen(alpha(c, active ? 255 : 185), active ? 1.6 : 1.0));
        p->drawPath(leader);
        p->setBrush(f.ground);
        p->setPen(QPen(c, active ? 2.0 : 1.3));
        const double pr = active ? 5.0 : 3.5;
        p->drawRect(QRectF(pt.x() - pr, pt.y() - pr, pr * 2.0, pr * 2.0));
        p->setPen(Qt::NoPen);
        p->setBrush(c);
        p->drawRect(QRectF(pt.x() - 1.5, pt.y() - 1.5, 3.0, 3.0));
        p->setBrush(Qt::NoBrush);
        const auto align = left ? Qt::AlignRight : Qt::AlignLeft;
        const bool twoLines = slot > 35;
        label(p, {box.left(), cy - (twoLines ? 19 : 9), box.width(), 18},
              r.name, active ? c : pal.ink, compact ? 11 : 12, true, align);
        if (twoLines) label(p, {box.left(), cy, box.width(), 17}, score(r.cosine, 3), c, 11, false, align);
        const auto tip = r.name + tr("  ·  Cosine %1").arg(score(r.cosine, 4));
        m_hits.push_back({box, r.id, -1, {}, tip, r.cosine});
        m_hits.push_back({QRectF(pt.x()-8, pt.y()-8, 16, 16), r.id, -1, {}, tip, r.cosine});
    }
    if (m_probing) {
        std::vector<QRectF> placed;
        int number = 0;
        for (const auto &mark : m_probes.markers()) {
            const auto center = QPointF(plot.center().x() + plot.width() * .5 * mark.location.x(),
                                        plot.center().y() - plot.height() * .5 * mark.location.y());
            QRectF badge(center.x() - 11, center.y() - 34, 22, 20);
            if (badge.top() < plot.top()) badge.moveTop(center.y() + 13);
            const double move = center.x() < plot.center().x() ? 24 : -24;
            while (std::any_of(placed.begin(), placed.end(), [&](auto box){return box.intersects(badge);}))
                badge.translate(move, 0);
            placed.push_back(badge);
            p->setPen(QPen(f.accent, 1.5));
            p->drawLine(center, badge.center());
            p->setBrush(f.ground);
            p->drawRect(QRectF(center.x() - 3.5, center.y() - 3.5, 7.0, 7.0));
            p->setBrush(f.accent);
            p->drawRect(badge);
            label(p, badge, QString::number(++number), pal.light ? QColor("#F2F1EC") : QColor("#050507"), 11, true, Qt::AlignHCenter);
            m_hits.push_back({badge, mark.id, -1, {}, mark.name + "  ·  " + mark.context, 0});
            p->setBrush(Qt::NoBrush);
        }
    }
}

void FlightCanvas::paintMatrix(QPainter *p, const Frame &f, const QRectF &area) {
    const auto pal = paletteFor(f.ground);
    const bool models = m_mode == "models", compact = area.width() < 640;
    const int n = int(f.columns.size()), nr = int(f.rows.size());
    const double gutter = std::min(184., area.width() * .255);
    const double x0 = area.left() + gutter, cw = (area.width() - gutter) / n;
    const double chartH = area.height() < 284 ? 0. : std::min(144., area.height() * .295);
    const double y0 = area.top() + chartH + 27, rh = (area.bottom() - y0) / nr;
    const auto active = std::find_if(f.rows.begin(), f.rows.end(), [&](const Row &r) {return r.id == f.selected;});
    const auto &focus = active == f.rows.end() ? f.rows.front() : *active;
    const QColor zero = tint(f.ground, pal.ink, pal.light ? .035 : .062);
    auto heat = [&](double value) {
        const QColor end = value < 0 ? pal.clay : pal.sea;
        const double mag = std::abs(value);
        return mag < .65 ? tint(zero, end, mag / .65) : tint(end, pal.ink, (mag - .65) * 1.1);
    };
    const double kx = area.right() - (compact ? 82 : 122);
    label(p, {area.left() + 160, 3, kx - area.left() - 198, 27}, tr("Cosine"), pal.muted, 11, false, Qt::AlignRight);
    label(p, {kx - 31, 3, 23, 27}, "−1", pal.clay, 11, false, Qt::AlignRight);
    label(p, {area.right() - 16, 3, 16, 27}, "+1", pal.sea, 11);
    QLinearGradient scale(kx, 0, area.right() - 22, 0);
    for (int i = 0; i <= 32; ++i) scale.setColorAt(i / 32., heat(i / 16. - 1));
    p->fillRect(QRectF(kx, 13, area.right() - 22 - kx, 6), scale);

    auto cellHit = [&](QRectF box, int j, const Row *row) {
        const auto &c = f.columns[j];
        const double val = row ? row->scores[j] : 0.;
        const QString tip = (row ? row->name + tr("  ·  Cosine %1").arg(score(val, 4)) + "  ·  " : "")
                            + (c.detail.isEmpty() ? c.label : c.detail);
        m_hits.push_back({box, row ? row->id : -1, models ? -1 : j, c.modelId, tip, val});
    };
    if (chartH > 0) {
        const QRectF plot(x0, area.top(), cw * n, chartH - 5);
        const auto [low, high] = std::minmax_element(focus.scores.begin(), focus.scores.end());
        const double lo = std::min(0., std::floor(*low * 5.) / 5.);
        const double hi = std::max(lo == 0. ? .2 : 0., std::ceil(*high * 5.) / 5.);
        auto ordinate = [&](double v) { return plot.bottom()-9 - (v-lo) / (hi-lo) * (plot.height()-24); };
        const double baseline = ordinate(0.);
        auto point = [&](int j) { return QPointF(x0 + (j + .5) * cw, ordinate(focus.scores[j])); };
        p->fillRect(plot, tint(f.ground, pal.ink, pal.light ? .025 : .038));
        p->setPen(QPen(alpha(pal.ink, pal.light ? 50 : 34), 1.0));
        p->drawRect(plot);
        label(p, {area.left(), plot.center().y()-27, gutter - 24, 22}, focus.name,
              f.accent, compact ? 12 : 14, true);
        const double delta = focus.scores.back() - focus.scores.front();
        const QString summary = models ? tr("Range %1").arg(score(*high - *low, 3))
                                       : tr("Δ %1").arg((delta >= .0005 ? "+" : "") + score(delta, 3));
        label(p, {area.left(), plot.center().y()-2, gutter - 28, 19}, summary, pal.muted, 11);
        for (const double tick : {lo, lo < 0. && hi > 0. ? 0. : (lo+hi)/2, hi}) {
            const double y = ordinate(tick);
            p->setPen(QPen(alpha(pal.ink, tick ? 35 : 95), 1, tick ? Qt::DashLine : Qt::SolidLine));
            p->drawLine(QPointF(x0, y), QPointF(area.right(), y));
            label(p, {x0 - 32, y - 8, 26, 16}, score(tick, 1), pal.muted, 10, false, Qt::AlignRight);
        }
        if (!models && n > 1) {
            QPainterPath line(point(0));
            for (int j = 1; j < n; ++j) line.lineTo(point(j));
            auto fill = line;
            fill.lineTo(point(n - 1).x(), baseline);
            fill.lineTo(point(0).x(), baseline);
            p->fillPath(fill, alpha(f.accent, pal.light ? 34 : 44));
            p->setPen(QPen(f.accent, 1.8));
            p->drawPath(line);
        }
        for (int j = 0; j < n; ++j) {
            const QPointF pt = point(j);
            QColor c = models ? f.columns[j].color : f.accent;
            if (pal.light && c.lightnessF() > 0.54) c = c.darker(140);
            if (models) {
                const double bw = std::min(65., cw * .47);
                p->fillRect(QRectF(pt.x()-bw/2, baseline, bw, pt.y()-baseline).normalized(), c);
            } else if (cw > 9) {
                p->setPen(QPen(c, 1.8));
                p->setBrush(f.ground);
                p->drawRect(QRectF(pt.x() - 2.5, pt.y() - 2.5, 5.0, 5.0));
                p->setBrush(Qt::NoBrush);
            }
            const double ly = std::clamp(pt.y() + (focus.scores[j] < 0 ? 5 : -21), plot.top()-3, plot.bottom()-13);
            if (cw > 48 && ly >= plot.top() - 4 && ly + 16 <= plot.bottom() + 4)
                label(p, {pt.x() - cw/2, ly, cw, 16}, score(focus.scores[j]), pal.ink, 11, true, Qt::AlignHCenter);
            cellHit({x0 + j*cw, plot.top(), cw, plot.height()}, j, &focus);
        }
    }
    label(p, {area.left(), y0-27, gutter, 27}, tr("Concept"), pal.muted, 11, true);
    const int interval = std::max(1, int(std::ceil(46. / cw)));
    const int nearest = int(std::round(f.activeColumn));
    const double sw = std::min(cw*interval, cw*n);
    auto labelX = [&](int j) {
        return std::clamp(x0 + (j+.5)*cw - sw/2, x0, std::max(x0, area.right()-sw));
    };
    double rightEdge = x0;
    for (int j = 0; j < n; ++j) {
        auto &col = f.columns[j];
        const double x = x0 + j*cw;
        const bool here = nearest == j;
        const double sx = labelX(j);
        if (here || (sx >= rightEdge - .1 && (nearest < 0 || std::abs(sx - labelX(nearest)) >= sw - .1))) {
            QColor colInk = here ? f.accent : (models ? col.color : pal.muted);
            if (pal.light && models && colInk.lightnessF() > 0.52) colInk = colInk.darker(145);
            label(p, {sx, y0-27, sw, 27}, col.label, colInk, 11, true, Qt::AlignHCenter);
            rightEdge = sx + sw;
        }
        cellHit({x, y0-27, cw, 27}, j, nullptr);
    }
    for (int i = 0; i < nr; ++i) {
        const auto &r = f.rows[i];
        const double y = y0 + i*rh;
        const bool selected = r.id == focus.id;
        const QRectF nameBox(area.left(), y, gutter, rh);
        if (selected) p->fillRect(nameBox, alpha(f.accent, pal.light ? 28 : 26));
        p->setPen(Qt::NoPen);
        p->setBrush(pal.light ? r.color.darker(130) : tint(r.color, pal.ink, .25));
        p->drawRect(QRectF(area.left() + 3, y + rh * .5 - 2.5, 5.0, 5.0));
        p->setBrush(Qt::NoBrush);
        label(p, nameBox.adjusted(14, 0, -6, 0), r.name, selected ? f.accent : pal.ink,
              std::max(8, std::min(compact ? 11 : 12, int(rh)-1)), selected);
        m_hits.push_back({nameBox, r.id, -1, {}, r.name, r.cosine});
        for (int j = 0; j < n; ++j) {
            const QRectF box(x0 + j*cw, y, cw, rh);
            const double val = r.scores[j], inset = cw < 10 ? 0 : 1;
            const QColor c = heat(val);
            p->fillRect(box.adjusted(inset, 1, -inset, -1), c);
            if (cw >= 43 && rh >= 15)
                label(p, box, score(val), qGray(c.rgb()) > 130 ? QColor("#141416") : QColor("#F2F2F5"),
                      rh < 23 ? 11 : 12, selected, Qt::AlignHCenter);
            cellHit(box, j, &r);
        }
        if (selected) {
            p->setPen(QPen(alpha(pal.ink, 195), 1.4));
            p->drawRect(QRectF(x0, y, cw*n, rh));
        }
    }
    if (f.activeColumn >= 0) {
        p->setPen(QPen(f.accent, 1.8));
        p->drawRect(QRectF(x0 + nearest*cw, y0, cw, rh*nr));
    }
}

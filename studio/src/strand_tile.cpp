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
#include <cstdint>

namespace {

constexpr float kTileSX = 1.66f;
constexpr float kTileSZ = 0.92f;
constexpr float kTileHScale = 0.56f;
constexpr float kTileYShift = -0.14f;
constexpr float kTileCamDist = 3.05f;

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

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

inline void blendPixel(std::uint32_t *dst, int r, int g, int b, int a) {
    if (a <= 0) return;
    const std::uint32_t bg = *dst;
    const int br = int((bg >> 16) & 0xFFu);
    const int bgc = int((bg >> 8) & 0xFFu);
    const int bb = int(bg & 0xFFu);
    const int ia = 255 - a;
    const int nr = (r * a + br * ia) >> 8;
    const int ng = (g * a + bgc * ia) >> 8;
    const int nb = (b * a + bb * ia) >> 8;
    *dst = 0xFF000000u | (std::uint32_t(nr) << 16) | (std::uint32_t(ng) << 8) | std::uint32_t(nb);
}

void drawZLine(std::uint32_t *bits, const float *zbuf, int W, int H,
               float x0, float y0, float z0, float x1, float y1, float z1,
               int r, int g, int b, int alpha, float zBias) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
    if (steps > 2048) return;
    const float invS = 1.f / float(steps);
    for (int s = 0; s <= steps; ++s) {
        const float t = float(s) * invS;
        const int px = int(std::lround(x0 + dx * t));
        const int py = int(std::lround(y0 + dy * t));
        if (px < 0 || px >= W || py < 0 || py >= H) continue;
        const std::size_t idx = static_cast<std::size_t>(py) * static_cast<std::size_t>(W) + static_cast<std::size_t>(px);
        const float pz = z0 + (z1 - z0) * t;
        if (pz + zBias >= zbuf[idx]) {
            blendPixel(bits + idx, r, g, b, alpha);
        }
    }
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

void StrandBraneTileItem::invalidateCache() {
    m_cacheDirty = true;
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
    invalidateCache();
    emit configChanged();
    scheduleRefresh();
}

void StrandBraneTileItem::setTapIndex(int idx) {
    if (m_tapIndex == idx) return;
    m_tapIndex = idx;
    invalidateCache();
    emit configChanged();
    scheduleRefresh();
}

void StrandBraneTileItem::setModelKey(const QString &k) {
    if (m_modelKey == k) return;
    m_modelKey = k;
    invalidateCache();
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

void StrandBraneTileItem::setRenderMode(const QString &m) {
    const QString norm = (m.trimmed().toLower() == QLatin1String("2d"))
                             ? QStringLiteral("2d")
                             : QStringLiteral("3d");
    if (m_renderMode == norm) return;
    m_renderMode = norm;
    invalidateCache();
    emit configChanged();
    update();
}

void StrandBraneTileItem::setYaw(double v) {
    if (std::abs(m_yaw - v) < 1e-4) return;
    m_yaw = v;
    invalidateCache();
    emit cameraChanged();
    update();
}

void StrandBraneTileItem::setPitch(double v) {
    v = std::clamp(v, 0.16, 1.48);
    if (std::abs(m_pitch - v) < 1e-4) return;
    m_pitch = v;
    invalidateCache();
    emit cameraChanged();
    update();
}

void StrandBraneTileItem::setAccentColor(const QColor &c) {
    if (!c.isValid() || m_accent == c) return;
    m_accent = c;
    invalidateCache();
    emit configChanged();
    update();
}

void StrandBraneTileItem::setBgColor(const QColor &c) {
    if (!c.isValid() || m_bg == c) return;
    m_bg = c;
    invalidateCache();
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
    invalidateCache();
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
    if (event->button() == Qt::LeftButton) {
        m_dragging = true;
        m_moved = false;
        m_pressPos = event->position();
        m_lastPos = m_pressPos;
        event->accept();
    } else {
        event->ignore();
    }
}

void StrandBraneTileItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging || m_renderMode != QLatin1String("3d")) {
        event->ignore();
        return;
    }
    const QPointF pos = event->position();
    if (!m_moved) {
        const QPointF total = pos - m_pressPos;
        if (std::hypot(total.x(), total.y()) >= 5.0) {
            m_moved = true;
            setCursor(Qt::ClosedHandCursor);
        }
    }
    if (m_moved) {
        const QPointF delta = pos - m_lastPos;
        emit orbitDelta(-delta.x() * 0.0085, delta.y() * 0.0075);
    }
    m_lastPos = pos;
    event->accept();
}

void StrandBraneTileItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        const bool wasDrag = m_moved;
        m_dragging = false;
        m_moved = false;
        setCursor(Qt::PointingHandCursor);
        if (!wasDrag && boundingRect().contains(event->position())) {
            emit activated(m_tapIndex);
        }
        event->accept();
        return;
    }
    event->ignore();
}

float StrandBraneTileItem::sampleHeight(float lonN, float latN) const {
    const int nx = AutobraneFlightItem::kTileLon;
    const int ny = AutobraneFlightItem::kTileLat;
    if (static_cast<int>(m_snap.coarse.size()) < nx * ny) return 0.f;
    const float fx = clampf((lonN + 1.f) * 0.5f, 0.f, 1.f) * float(nx - 1);
    const float fy = clampf((latN + 1.f) * 0.5f, 0.f, 1.f) * float(ny - 1);
    const int x0 = std::clamp(int(std::floor(fx)), 0, nx - 1);
    const int y0 = std::clamp(int(std::floor(fy)), 0, ny - 1);
    const int x1 = std::min(nx - 1, x0 + 1);
    const int y1 = std::min(ny - 1, y0 + 1);
    const float tx = fx - float(x0);
    const float ty = fy - float(y0);
    const float h00 = m_snap.coarse[static_cast<std::size_t>(y0 * nx + x0)];
    const float h10 = m_snap.coarse[static_cast<std::size_t>(y0 * nx + x1)];
    const float h01 = m_snap.coarse[static_cast<std::size_t>(y1 * nx + x0)];
    const float h11 = m_snap.coarse[static_cast<std::size_t>(y1 * nx + x1)];
    const float h0 = h00 + (h10 - h00) * tx;
    const float h1 = h01 + (h11 - h01) * tx;
    return clampf(h0 + (h1 - h0) * ty, 0.f, 1.08f);
}

bool StrandBraneTileItem::project3D(float lonN, float latN, float h, int W, int H,
                                    float &sx, float &sy, float &rz) const {
    const float wx = lonN * kTileSX;
    const float wz = latN * kTileSZ;
    const float wy = h * kTileHScale + kTileYShift;
    const float cyaw = std::cos(float(m_yaw));
    const float syaw = std::sin(float(m_yaw));
    const float cpitch = std::cos(float(m_pitch));
    const float spitch = std::sin(float(m_pitch));
    const float x1 = wx * cyaw - wz * syaw;
    const float z1 = wx * syaw + wz * cyaw;
    const float ry = wy * cpitch - z1 * spitch;
    rz = wy * spitch + z1 * cpitch;
    const float dist = kTileCamDist - rz;
    if (dist < 0.35f) return false;
    const float scale = std::min(float(W) * 0.65f, float(H) * 1.44f);
    sx = float(W) * 0.50f + (x1 / dist) * scale;
    sy = float(H) * 0.59f - (ry / dist) * scale;
    return true;
}

void StrandBraneTileItem::ensureRaster3D(int W, int H, bool light) {
    if (!m_cacheDirty && m_cacheW == W && m_cacheH == H && m_cacheLight == light &&
        !m_cache3D.isNull()) {
        return;
    }
    m_cacheW = W;
    m_cacheH = H;
    m_cacheLight = light;
    m_cacheDirty = false;

    if (m_cache3D.width() != W || m_cache3D.height() != H) {
        m_cache3D = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
    }
    const std::size_t nPix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    m_zbuf3D.assign(nPix, -1e9f);

    // Matte architectural well backdrop with subtle center lift
    auto *bits = reinterpret_cast<std::uint32_t *>(m_cache3D.bits());
    const float er = float(m_bg.red());
    const float eg = float(m_bg.green());
    const float eb = float(m_bg.blue());
    const float lift = light ? 4.f : 5.f;
    const float cr = std::min(255.f, er + lift);
    const float cg = std::min(255.f, eg + lift);
    const float cb = std::min(255.f, eb + lift);
    const float cx = float(W) * 0.5f;
    const float cy = float(H) * 0.52f;
    const float invR = 1.f / std::max(1.f, std::min(float(W), float(H)) * 0.85f);
    for (int y = 0; y < H; ++y) {
        auto *row = bits + static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
        const float dy = (float(y) - cy) * invR;
        for (int x = 0; x < W; ++x) {
            const float dx = (float(x) - cx) * invR;
            const float d = std::min(1.f, std::sqrt(dx * dx + dy * dy));
            const int r = int(cr + (er - cr) * d);
            const int g = int(cg + (eg - cg) * d);
            const int b = int(cb + (eb - cb) * d);
            row[x] = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
        }
    }

    const int nx = AutobraneFlightItem::kTileLon;
    const int ny = AutobraneFlightItem::kTileLat;
    if (!m_snap.valid || static_cast<int>(m_snap.coarse.size()) < nx * ny) return;

    struct Vtx {
        float sx, sy, rz;
        float r, g, b, h;
        bool ok;
    };
    std::vector<Vtx> verts(static_cast<std::size_t>(nx * ny));

    const float dx = 2.f / float(nx - 1);
    const float dy = 2.f / float(ny - 1);
    const float cyaw = std::cos(float(m_yaw));
    const float syaw = std::sin(float(m_yaw));
    const float cpitch = std::cos(float(m_pitch));
    const float spitch = std::sin(float(m_pitch));
    const auto prof = BranePalette::profileFor(m_modelKey, light);

    for (int j = 0; j < ny; ++j) {
        const float latN = -1.f + 2.f * float(j) / float(ny - 1);
        const int jm = std::max(0, j - 1);
        const int jp = std::min(ny - 1, j + 1);
        for (int i = 0; i < nx; ++i) {
            const float lonN = -1.f + 2.f * float(i) / float(nx - 1);
            const int im = std::max(0, i - 1);
            const int ip = std::min(nx - 1, i + 1);
            const int gIdx = j * nx + i;
            const float h = clampf(m_snap.coarse[static_cast<std::size_t>(gIdx)], 0.f, 1.08f);
            const float dLon = (m_snap.coarse[static_cast<std::size_t>(j * nx + ip)] -
                                m_snap.coarse[static_cast<std::size_t>(j * nx + im)]) /
                               (float(ip - im) * dx);
            const float dLat = (m_snap.coarse[static_cast<std::size_t>(jp * nx + i)] -
                                m_snap.coarse[static_cast<std::size_t>(jm * nx + i)]) /
                               (float(jp - jm) * dy);

            const float nFx = -(dLon * kTileHScale / kTileSX);
            const float nFy = 1.f;
            const float nFz = -(dLat * kTileHScale / kTileSZ);
            const float invNF = 1.f / std::sqrt(nFx * nFx + nFy * nFy + nFz * nFz);
            const float nX = nFx * invNF;
            const float nY = nFy * invNF;
            const float nZ = nFz * invNF;

            const float nx1 = nX * cyaw - nZ * syaw;
            const float nz1 = nX * syaw + nZ * cyaw;
            const float nry = nY * cpitch - nz1 * spitch;
            const float nrz = nY * spitch + nz1 * cpitch;

            Vtx &v = verts[static_cast<std::size_t>(gIdx)];
            v.ok = project3D(lonN, latN, h, W, H, v.sx, v.sy, v.rz);
            v.h = h;
            BranePalette::shadeVertex3D(prof, h, nx1, nry, nrz, light, v.r, v.g, v.b);
        }
    }

    // PASS 1: Z-buffered shaded 3D brane surface with fine topographic contours
    auto drawTri = [&](const Vtx &a, const Vtx &b, const Vtx &c) {
        if (!a.ok || !b.ok || !c.ok) return;
        const int x0 = std::max(0, int(std::floor(std::min({a.sx, b.sx, c.sx}))));
        const int x1 = std::min(W - 1, int(std::ceil(std::max({a.sx, b.sx, c.sx}))));
        const int y0 = std::max(0, int(std::floor(std::min({a.sy, b.sy, c.sy}))));
        const int y1 = std::min(H - 1, int(std::ceil(std::max({a.sy, b.sy, c.sy}))));
        if (x0 > x1 || y0 > y1) return;

        const float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
        if (std::abs(area) < 1e-4f) return;
        const float invArea = 1.f / area;

        const float dw0dx = (b.sy - c.sy) * invArea;
        const float dw0dy = (c.sx - b.sx) * invArea;
        const float dw1dx = (c.sy - a.sy) * invArea;
        const float dw1dy = (a.sx - c.sx) * invArea;
        const float dhdx = dw0dx * (a.h - c.h) + dw1dx * (b.h - c.h);
        const float dhdy = dw0dy * (a.h - c.h) + dw1dy * (b.h - c.h);
        const float gradH = std::hypot(dhdx, dhdy);

        const float px0 = float(x0) + 0.5f;
        const float py0 = float(y0) + 0.5f;
        float w0Row = ((b.sx - px0) * (c.sy - py0) - (b.sy - py0) * (c.sx - px0)) * invArea;
        float w1Row = ((c.sx - px0) * (a.sy - py0) - (c.sy - py0) * (a.sx - px0)) * invArea;

        for (int y = y0; y <= y1; ++y) {
            const std::size_t rowOff = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
            auto *row = bits + rowOff;
            float *zrow = m_zbuf3D.data() + rowOff;
            float w0 = w0Row;
            float w1 = w1Row;
            for (int x = x0; x <= x1; ++x, w0 += dw0dx, w1 += dw1dx) {
                if (w0 < -1e-4f || w1 < -1e-4f) continue;
                const float w2 = 1.f - w0 - w1;
                if (w2 < -1e-4f) continue;

                const float z = w0 * a.rz + w1 * b.rz + w2 * c.rz;
                if (z <= zrow[x]) continue;
                zrow[x] = z;

                const float ph = w0 * a.h + w1 * b.h + w2 * c.h;
                float fr = w0 * a.r + w1 * b.r + w2 * c.r;
                float fg = w0 * a.g + w1 * b.g + w2 * c.g;
                float fb = w0 * a.b + w1 * b.b + w2 * c.b;
                BranePalette::applyFineContour3D(prof, ph, gradH, fr, fg, fb);
                const int cr = int(clampf(fr, 0.f, 1.f) * 255.f);
                const int cg = int(clampf(fg, 0.f, 1.f) * 255.f);
                const int cb = int(clampf(fb, 0.f, 1.f) * 255.f);
                row[x] = 0xFF000000u | (std::uint32_t(cr) << 16) | (std::uint32_t(cg) << 8) | std::uint32_t(cb);
            }
            w0Row += dw0dy;
            w1Row += dw1dy;
        }
    };

    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const int a = j * nx + i;
            const int b = a + 1;
            const int c = a + nx;
            const int d = c + 1;
            drawTri(verts[static_cast<std::size_t>(a)], verts[static_cast<std::size_t>(b)],
                    verts[static_cast<std::size_t>(d)]);
            drawTri(verts[static_cast<std::size_t>(a)], verts[static_cast<std::size_t>(d)],
                    verts[static_cast<std::size_t>(c)]);
        }
    }

    // PASS 2: Crisp hidden-line wireframe hugging the 3D brane (perimeter carries subtle strand accent)
    const QColor wCol = BranePalette::toQColor(prof.wire);
    QColor rimCol = m_accent;
    if (light && rimCol.lightnessF() > 0.55) rimCol = rimCol.darker(145);
    const int rimR = (wCol.red() * 6 + rimCol.red() * 4) / 10;
    const int rimG = (wCol.green() * 6 + rimCol.green() * 4) / 10;
    const int rimB = (wCol.blue() * 6 + rimCol.blue() * 4) / 10;
    const int wireAlpha = prof.darkFloor ? 92 : 112;
    const int rimAlpha = prof.darkFloor ? 195 : 205;
    constexpr float kZBias = 0.022f;

    for (int j = 0; j < ny; ++j) {
        const bool isRim = (j == 0 || j == ny - 1);
        if (!isRim && (j % 4) != 0) continue;
        const int alpha = isRim ? rimAlpha : wireAlpha;
        const int lr = isRim ? rimR : wCol.red();
        const int lg = isRim ? rimG : wCol.green();
        const int lb = isRim ? rimB : wCol.blue();
        for (int i = 0; i < nx - 1; ++i) {
            const Vtx &v0 = verts[static_cast<std::size_t>(j * nx + i)];
            const Vtx &v1 = verts[static_cast<std::size_t>(j * nx + i + 1)];
            if (!v0.ok || !v1.ok) continue;
            drawZLine(bits, m_zbuf3D.data(), W, H, v0.sx, v0.sy, v0.rz, v1.sx, v1.sy, v1.rz,
                      lr, lg, lb, alpha, kZBias);
        }
    }
    for (int i = 0; i < nx; ++i) {
        const bool isRim = (i == 0 || i == nx - 1);
        if (!isRim && (i % 4) != 0) continue;
        const int alpha = isRim ? rimAlpha : wireAlpha;
        const int lr = isRim ? rimR : wCol.red();
        const int lg = isRim ? rimG : wCol.green();
        const int lb = isRim ? rimB : wCol.blue();
        for (int j = 0; j < ny - 1; ++j) {
            const Vtx &v0 = verts[static_cast<std::size_t>(j * nx + i)];
            const Vtx &v1 = verts[static_cast<std::size_t>((j + 1) * nx + i)];
            if (!v0.ok || !v1.ok) continue;
            drawZLine(bits, m_zbuf3D.data(), W, H, v0.sx, v0.sy, v0.rz, v1.sx, v1.sy, v1.rz,
                      lr, lg, lb, alpha, kZBias);
        }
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
    } else if (m_renderMode == QLatin1String("3d")) {
        const int pw = std::max(1, int(std::round(plot.width())));
        const int ph = std::max(1, int(std::round(plot.height())));
        ensureRaster3D(pw, ph, light);

        p->save();
        p->setClipRect(plot);
        p->drawImage(plot.topLeft(), m_cache3D);

        // 3D peak stems + concept callouts anchored to the deformed sheet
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
            const float hSurf = sampleHeight(float(loc.x()), float(loc.y()));
            float bx = 0.f, by = 0.f, brz = 0.f;
            float tx = 0.f, ty = 0.f, trz = 0.f;
            if (!project3D(float(loc.x()), float(loc.y()), hSurf, pw, ph, bx, by, brz)) continue;
            const bool hasTip = project3D(float(loc.x()), float(loc.y()), hSurf + 0.19f, pw, ph, tx, ty, trz);
            const QPointF basePt(plot.left() + double(bx), plot.top() + double(by));
            const QPointF tipPt = hasTip ? QPointF(plot.left() + double(tx), plot.top() + double(ty))
                                         : QPointF(basePt.x(), basePt.y() - 16.0);
            const bool lead = (i == 0);
            const QColor c = lead ? accent : m_ink;

            // Vertical leader stem + peak anchor node
            p->setPen(QPen(withAlpha(c, lead ? 220 : 140), lead ? 1.2 : 0.8));
            p->drawLine(basePt, tipPt);
            p->setBrush(m_bg);
            p->setPen(QPen(c, lead ? 1.6 : 1.0));
            const double r = lead ? 3.2 : 2.3;
            p->drawRect(QRectF(basePt.x() - r, basePt.y() - r, 2 * r, 2 * r));

            const QString name = m_snap.topNames.value(i);
            const QString txt = lead ? QStringLiteral("%1 %2").arg(name.left(18)).arg(double(m_snap.topSims[0]), 0, 'f', 2)
                                     : name.left(14);
            const double tw = std::min(plot.width() * 0.58, fm.horizontalAdvance(txt) + 10.0);
            const double th = 15.0;
            double px = tipPt.x() + 5.0;
            if (px + tw > plot.right() - 3.0) px = tipPt.x() - tw - 5.0;
            px = std::clamp(px, plot.left() + 3.0, std::max(plot.left() + 3.0, plot.right() - tw - 3.0));
            const double py = std::clamp(tipPt.y() - th * 0.5, plot.top() + 3.0,
                                         std::max(plot.top() + 3.0, plot.bottom() - th - 3.0));
            const QRectF pill(px, py, tw, th);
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
            m_hits.push_back({QRectF(basePt.x() - 7, basePt.y() - 7, 14, 14), tip});
            if (overlaps) continue;
            placed.push_back(pill);
            p->setBrush(tagBg);
            p->setPen(QPen(withAlpha(c, lead ? 240 : 160), lead ? 1.1 : 0.8));
            p->drawRect(pill);
            drawElided(p, pill.adjusted(4, 0, -4, 0), txt, c, 10, lead, Qt::AlignHCenter);
            m_hits.push_back({pill, tip});
        }
        p->restore();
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

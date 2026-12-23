#include "lens_widget.h"

#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QRadialGradient>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rotate3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool project3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double *depthOut = nullptr) {
    const double depth = p.z + 2.8;
    if (depth <= 0.15) return false;
    const double s = (rad * 2.4) / depth;
    out = QPointF(cx + p.x * s, cy + p.y * s * 0.92);
    if (depthOut) *depthOut = depth;
    return true;
}

inline QString cleanTok(QString t) {
    t.replace("\n", "↵");
    t.replace("\r", "");
    t.replace("\t", "⇥");
    if (t.isEmpty()) return "∅";
    if (t.size() > 14) t = t.left(13) + "…";
    return t;
}

struct LensPal {
    bool light = false;
    QColor ink;
    QColor muted;
    QColor panel;
    QColor cell;
    QColor border;
    QColor grid;
    QColor c1;
    QColor c2;
    QColor c3;
    QColor c4;
};

inline LensPal lensPalFor(const QColor &bg) {
    if (bg.lightnessF() > 0.5) {
        return {true, QColor("#141416"), QColor("#5C5B54"), QColor("#E8E7E1"),
                QColor("#D5D4CC"), QColor("#B0AFA7"), QColor("#C6C5BC"),
                QColor("#0369A1"), QColor("#B4690E"), QColor("#047857"), QColor("#6D28D9")};
    }
    return {false, QColor("#F2F2F5"), QColor("#8E8E98"), QColor("#09090C"),
            QColor("#111116"), QColor("#26262E"), QColor("#1A1A22"),
            QColor("#38BDF8"), QColor("#F59E0B"), QColor("#34D399"), QColor("#C084FC")};
}

inline QColor heatColor(double t, bool light = false) {
    t = std::clamp(t, 0.0, 1.0);
    if (light) {
        if (t < 0.45) {
            const double u = t / 0.45;
            return QColor::fromRgbF(0.84 - 0.30 * u, 0.84 - 0.30 * u, 0.80 - 0.28 * u);
        }
        const double u = (t - 0.45) / 0.55;
        return QColor::fromRgbF(0.54 + 0.25 * u, 0.54 - 0.14 * u, 0.52 - 0.44 * u);
    }
    if (t < 0.34) {
        const double u = t / 0.34;
        return QColor::fromRgbF(0.10 + 0.12 * u, 0.11 + 0.24 * u, 0.16 + 0.42 * u);
    } else if (t < 0.70) {
        const double u = (t - 0.34) / 0.36;
        return QColor::fromRgbF(0.22 + 0.65 * u, 0.35 + 0.28 * u, 0.58 - 0.44 * u);
    } else {
        const double u = (t - 0.70) / 0.30;
        return QColor::fromRgbF(0.87 + 0.12 * u, 0.63 + 0.32 * u, 0.14 + 0.54 * u);
    }
}

}  // namespace

LensWidgetItem::LensWidgetItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);

    m_timer.setInterval(45);
    connect(&m_timer, &QTimer::timeout, this, [this] {
        if (is3DWidget() && !m_dragging) m_yaw += 0.006;
        if (m_source) update();
    });
    m_timer.start();
}

void LensWidgetItem::setSource(TapScopeItem *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (m_source) {
        connect(m_source, &TapScopeItem::telemetryChanged, this, [this] { update(); });
        connect(m_source, &TapScopeItem::lensDataChanged, this, [this] { update(); });
        connect(m_source, &TapScopeItem::traceChanged, this, [this] { update(); });
    }
    emit sourceChanged();
    update();
}

void LensWidgetItem::setWidgetType(const QString &t) {
    if (m_widgetType == t) return;
    m_widgetType = t;
    emit widgetTypeChanged();
    update();
}

void LensWidgetItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit accentColorChanged();
    update();
}

bool LensWidgetItem::is3DWidget() const {
    return m_widgetType == "word_space" || m_widgetType == "flow_volume" ||
           m_widgetType == "phase_portrait";
}

void LensWidgetItem::hoverMoveEvent(QHoverEvent *event) {
    if (m_widgetType == "causal_spectrum" && width() > 24) {
        const double u = (event->position().x() - 12.0) / std::max(1.0, width() - 24.0);
        m_hoverBin = std::clamp(static_cast<int>(u * 64.0), 0, 63);
        update();
    }
}

void LensWidgetItem::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoverBin != -1) {
        m_hoverBin = -1;
        update();
    }
}

void LensWidgetItem::mousePressEvent(QMouseEvent *event) {
    if (is3DWidget()) {
        m_dragging = true;
        m_lastMouse = event->position();
    }
}

void LensWidgetItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) return;
    const QPointF d = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    m_yaw += d.x() * 0.012;
    m_pitch = std::clamp(m_pitch + d.y() * 0.012, -1.35, 1.35);
    update();
}

void LensWidgetItem::mouseReleaseEvent(QMouseEvent *) {
    m_dragging = false;
}

void LensWidgetItem::wheelEvent(QWheelEvent *event) {
    if (!is3DWidget()) return;
    const double f = event->angleDelta().y() > 0 ? 1.1 : 0.91;
    m_zoom = std::clamp(m_zoom * f, 0.55, 2.3);
    update();
}

void LensWidgetItem::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 20 || H < 20) return;

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), m_bgColor);

    QFont mono("monospace");
    mono.setPixelSize(10);
    p->setFont(mono);

    if (!m_source) {
        const auto pal = lensPalFor(m_bgColor);
        p->setPen(pal.muted);
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "No telemetry source");
        return;
    }

    if (m_widgetType == "word_space") paintWordSpace(p, m_source);
    else if (m_widgetType == "flow_volume") paintFlowVolume(p, m_source);
    else if (m_widgetType == "logit_race") paintLogitRace(p, m_source);
    else if (m_widgetType == "poincare_disk") paintPoincareDisk(p, m_source);
    else if (m_widgetType == "depth_matrix") paintDepthMatrix(p, m_source);
    else if (m_widgetType == "attractor_monitor") paintAttractorMonitor(p, m_source);
    else if (m_widgetType == "causal_spectrum") paintCausalSpectrum(p, m_source);
    else if (m_widgetType == "phase_portrait") paintPhasePortrait(p, m_source);
    else if (m_widgetType == "stream_anatomy") paintStreamAnatomy(p, m_source);
    else if (m_widgetType == "dynamic_temp") paintDynamicTemp(p, m_source);
    else if (m_widgetType == "neuron_lens") paintNeuronLens(p, m_source);
    else if (m_widgetType == "rs_compare") paintRSCompare(p, m_source);
    else paintResidualFlow(p, m_source);
}

void LensWidgetItem::paintWordSpace(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.5;
    const double rad = 0.43 * std::min(W, H) * m_zoom;
    const auto pal = lensPalFor(m_bgColor);

    p->fillRect(QRectF(0, 0, W, H), m_bgColor);

    p->setPen(QPen(pal.border, 1.0));
    p->setBrush(Qt::NoBrush);
    p->drawEllipse(QPointF(cx, cy), rad * 0.96, rad * 0.90);

    const auto &anchors = src->wordAnchors();
    if (!anchors.empty()) {
        struct ProjWord {
            const TapScopeItem::WordAnchor *a;
            QPointF pt;
            double depth;
        };
        std::vector<ProjWord> words;
        words.reserve(anchors.size());
        for (const auto &wa : anchors) {
            QPointF pt;
            double d = 0.0;
            if (project3(cx, cy, rad, rotate3({wa.x, wa.y, wa.z}, m_yaw, m_pitch), pt, &d))
                words.push_back({&wa, pt, d});
        }
        std::sort(words.begin(), words.end(), [](const ProjWord &u, const ProjWord &v) { return u.depth > v.depth; });

        const std::array<QColor, 4> grpCols = {pal.c1, pal.c2, pal.c3, pal.c4};
        QFont wf("monospace", 7);
        p->setFont(wf);
        const int nW = int(words.size());
        for (int i = 0; i < nW; ++i) {
            const auto &pw = words[static_cast<std::size_t>(i)];
            const double front = std::clamp(1.38 - 0.34 * pw.depth, 0.14, 1.0);
            QColor c = grpCols[static_cast<std::size_t>(std::clamp(pw.a->group, 0, 3))];
            c.setAlphaF(0.22 + 0.56 * front);
            p->setPen(Qt::NoPen);
            p->setBrush(c);
            const double rDot = 1.2 + 1.4 * front;
            p->drawRect(QRectF(pw.pt.x() - rDot, pw.pt.y() - rDot, rDot * 2.0, rDot * 2.0));

            if (front > 0.56 && (i % 2 == 0 || m_zoom > 1.25)) {
                QColor tc = pal.light ? c : c.lighter(115);
                tc.setAlphaF(0.32 + 0.54 * (front - 0.50));
                p->setPen(tc);
                p->drawText(QPointF(pw.pt.x() + 4.0, pw.pt.y() + 3.0), pw.a->tok);
            }
        }
    } else {
        p->setPen(QPen(pal.grid, 1));
        const Vec3 axes[6] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        for (int i = 0; i < 6; i += 2) {
            QPointF a, b;
            if (project3(cx, cy, rad, rotate3(axes[i], m_yaw, m_pitch), a) &&
                project3(cx, cy, rad, rotate3(axes[i + 1], m_yaw, m_pitch), b)) {
                p->drawLine(a, b);
            }
        }
    }

    const auto &hist = src->depthHistory();
    bool drewRealPath = false;
    std::vector<const TapScopeItem::DepthSnapshot *> withPos;
    withPos.reserve(hist.size());
    for (const auto &ds : hist) {
        if (ds.hasDepthPos) withPos.push_back(&ds);
    }

    if (!withPos.empty()) {
        drewRealPath = true;
        const int maxTail = 36;
        const int startIdx = std::max(0, int(withPos.size()) - maxTail);
        const int N = int(withPos.size()) - startIdx;
        QPointF prevPt;
        bool hasPrev = false;
        for (int k = 0; k < N; ++k) {
            const auto &ds = *withPos[static_cast<std::size_t>(startIdx + k)];
            const auto &p3 = ds.depthPos[3];
            QPointF pt;
            double d = 0.0;
            if (project3(cx, cy, rad, rotate3({p3[0], p3[1], p3[2]}, m_yaw, m_pitch), pt, &d)) {
                const double age = double(k + 1) / double(N);
                QColor col = heatColor(std::clamp(double(ds.entropyD3) / 3.0, 0.0, 1.0), pal.light);
                if (hasPrev) {
                    col.setAlphaF(0.24 + 0.74 * age * age);
                    p->setPen(QPen(col, 1.2 + 1.6 * age, Qt::SolidLine, Qt::FlatCap));
                    p->drawLine(prevPt, pt);
                }
                p->setPen(Qt::NoPen);
                col.setAlphaF(0.30 + 0.68 * age);
                p->setBrush(col);
                const double r = 1.6 + 1.5 * age;
                p->drawRect(QRectF(pt.x() - r, pt.y() - r, r * 2.0, r * 2.0));

                if (k >= N - 5 && !ds.preds[3].topTok.isEmpty()) {
                    QFont tf("monospace", 8);
                    tf.setBold(k == N - 1);
                    p->setFont(tf);
                    QColor tc = (k == N - 1) ? pal.ink : pal.muted;
                    p->setPen(tc);
                    p->drawText(QPointF(pt.x() + 5.0, pt.y() - 4.0), cleanTok(ds.preds[3].topTok));
                }
                prevPt = pt;
                hasPrev = true;
            } else {
                hasPrev = false;
            }
        }

        const auto &cur = *withPos.back();
        const std::array<QColor, 4> dCols = {pal.c1, pal.c2, pal.c3, pal.c4};
        const std::array<const char *, 4> dTag = {"D0", "D1", "D2", "D3"};
        QPointF prevD;
        bool hasD = false;
        QFont df("monospace", 7);
        df.setBold(true);
        p->setFont(df);
        for (int k = 0; k < 4; ++k) {
            const auto &dp = cur.depthPos[static_cast<std::size_t>(k)];
            QPointF pt;
            double d = 0.0;
            if (project3(cx, cy, rad, rotate3({dp[0], dp[1], dp[2]}, m_yaw, m_pitch), pt, &d)) {
                if (hasD) {
                    p->setPen(QPen(dCols[static_cast<std::size_t>(k)], 2.0, Qt::SolidLine, Qt::FlatCap));
                    p->drawLine(prevD, pt);
                }
                p->setPen(Qt::NoPen);
                p->setBrush(k == 3 ? pal.ink : dCols[static_cast<std::size_t>(k)]);
                const double rr = k == 3 ? 3.5 : 2.5;
                p->drawRect(QRectF(pt.x() - rr, pt.y() - rr, rr * 2.0, rr * 2.0));
                p->setPen(dCols[static_cast<std::size_t>(k)]);
                p->drawText(QPointF(pt.x() - 14.0, pt.y() + 12.0), dTag[static_cast<std::size_t>(k)]);
                prevD = pt;
                hasD = true;
            }
        }

        QPointF tgtPt;
        double td = 0.0;
        if (hasD && project3(cx, cy, rad, rotate3({cur.targetPos[0], cur.targetPos[1], cur.targetPos[2]}, m_yaw, m_pitch), tgtPt, &td)) {
            p->setPen(QPen(pal.c2, 1.2, Qt::DashLine));
            p->drawLine(prevD, tgtPt);
            p->setPen(QPen(pal.c2, 1.2));
            p->setBrush(pal.panel);
            p->drawRect(QRectF(tgtPt.x() - 4.0, tgtPt.y() - 4.0, 8.0, 8.0));
            QFont sf("monospace", 8);
            sf.setBold(true);
            p->setFont(sf);
            p->setPen(pal.ink);
            p->drawText(QPointF(tgtPt.x() + 7.0, tgtPt.y() + 3.0), "★ " + cleanTok(cur.preds[3].topTok));
        }
    }

    if (!drewRealPath) {
        const auto &smps = src->samples();
        if (smps.size() > 1) {
            QPointF prev;
            bool hasPrev = false;
            const int n = static_cast<int>(smps.size());
            const int i0 = std::max(0, n - 96);
            for (int i = i0; i < n; ++i) {
                QPointF pt;
                if (project3(cx, cy, rad, rotate3({smps[i].x, smps[i].y, smps[i].z}, m_yaw, m_pitch), pt)) {
                    const double t = static_cast<double>(i - i0) / std::max(1, n - 1 - i0);
                    QColor c = m_accent;
                    c.setAlpha(static_cast<int>(40 + 215 * t));
                    if (hasPrev) {
                        p->setPen(QPen(c, 1.2 + 1.8 * t));
                        p->drawLine(prev, pt);
                    }
                    prev = pt;
                    hasPrev = true;
                }
            }
        } else if (anchors.empty()) {
            p->setPen(pal.muted);
            p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "Awaiting probe or chat…");
        }
    }

    QFont hf("monospace", 8);
    p->setFont(hf);
    p->setPen(pal.muted);
    p->drawText(QRectF(8, 5, W - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                anchors.empty() ? QString("WORD SPACE")
                                : QString("%1 ANCHORS · D0→D3").arg(anchors.size()));
}

void LensWidgetItem::paintFlowVolume(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.55;
    const double rad = std::min(W, H) * 0.42 * m_zoom;
    const auto pal = lensPalFor(m_bgColor);

    const auto &smps = src->samples();
    const int cols = 20;
    const int nS = static_cast<int>(smps.size());
    float maxRms = 1.0f;
    for (const auto &s : smps) for (float r : s.rms) maxRms = std::max(maxRms, r);

    QPointF grid[4][20];
    bool ok[4][20] = {};
    for (int d = 0; d < 4; ++d) {
        for (int c = 0; c < cols; ++c) {
            const int si = nS > 0 ? std::clamp(nS - cols + c, 0, nS - 1) : -1;
            const double val = (si >= 0) ? (smps[static_cast<std::size_t>(si)].rms[static_cast<std::size_t>(d)] / maxRms)
                                         : (0.15 + 0.1 * std::sin(c * 0.5 + d));
            Vec3 v{(c / double(cols - 1) - 0.5) * 1.9, 0.55 - val * 1.05, (d / 3.0 - 0.5) * 1.3};
            ok[d][c] = project3(cx, cy, rad, rotate3(v, m_yaw, m_pitch), grid[d][c]);
        }
    }
    const std::array<QColor, 4> dCols = {pal.c1, pal.c2, pal.c3, pal.c4};
    for (int d = 0; d < 4; ++d) {
        p->setPen(QPen(dCols[static_cast<std::size_t>(d)], 1.6));
        for (int c = 1; c < cols; ++c) {
            if (ok[d][c - 1] && ok[d][c]) p->drawLine(grid[d][c - 1], grid[d][c]);
        }
    }
    p->setPen(QPen(pal.grid, 1));
    for (int c = 0; c < cols; c += 2) {
        for (int d = 1; d < 4; ++d) {
            if (ok[d - 1][c] && ok[d][c]) p->drawLine(grid[d - 1][c], grid[d][c]);
        }
    }
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 16), "DEPTH × TIME FLOW");
}

void LensWidgetItem::paintLogitRace(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const QRectF plot(42, 24, W - 135, H - 46);
    const auto pal = lensPalFor(m_bgColor);

    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "LOGIT RACE · D0→D3");

    if (!src->hasLensProbe() || src->raceCurves().empty()) {
        p->setPen(pal.muted);
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "Run a probe to plot D0→D3 race");
        return;
    }

    for (int g = 0; g <= 4; ++g) {
        const double y = plot.bottom() - (plot.height() * g) / 4.0;
        p->setPen(QPen(pal.grid, 1));
        p->drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
        p->setPen(pal.muted);
        p->drawText(QPointF(6, y + 4), QString("%1%").arg(g * 25));
    }

    for (int d = 0; d < 4; ++d) {
        const double x = plot.left() + (plot.width() * d) / 3.0;
        p->setPen(QPen(pal.border, 1, Qt::DashLine));
        p->drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()));
        p->setPen(pal.ink);
        p->drawText(QPointF(x - 14, plot.bottom() + 14),
                    QString("D%1·L%2").arg(d).arg(src->lensDepths()[static_cast<std::size_t>(d)].layer));
    }

    const std::array<QColor, 6> cols = {pal.c2, pal.c1, pal.c3, pal.c4, pal.ink, pal.muted};
    const auto &curves = src->raceCurves();
    for (int ci = 0; ci < static_cast<int>(curves.size()); ++ci) {
        const auto &cv = curves[static_cast<std::size_t>(ci)];
        const QColor col = cols[static_cast<std::size_t>(ci % 6)];
        QPointF pts[4];
        for (int d = 0; d < 4; ++d) {
            const double x = plot.left() + (plot.width() * d) / 3.0;
            const double y = plot.bottom() - std::clamp<double>(cv.probs[static_cast<std::size_t>(d)], 0.0, 1.0) * plot.height();
            pts[d] = QPointF(x, y);
        }
        QPainterPath path;
        path.moveTo(pts[0]);
        for (int d = 0; d < 3; ++d) {
            const double mx = 0.5 * (pts[d].x() + pts[d + 1].x());
            path.cubicTo(QPointF(mx, pts[d].y()), QPointF(mx, pts[d + 1].y()), pts[d + 1]);
        }
        p->setBrush(Qt::NoBrush);
        p->setPen(QPen(col, ci == 0 ? 2.4 : 1.5));
        p->drawPath(path);
        p->setBrush(col);
        p->setPen(Qt::NoPen);
        for (int d = 0; d < 4; ++d) p->drawRect(QRectF(pts[d].x() - 2.5, pts[d].y() - 2.5, 5.0, 5.0));

        const double ly = plot.top() + 10 + ci * 20;
        p->setPen(col);
        p->drawText(QPointF(plot.right() + 10, ly),
                    QString("%1 %2%").arg(cleanTok(cv.token)).arg(cv.probs[3] * 100.0, 0, 'f', 1));
    }
}

void LensWidgetItem::paintPoincareDisk(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.53;
    const double R = std::min(W, H) * 0.40;
    const auto pal = lensPalFor(m_bgColor);

    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "POINCARÉ DISK");

    for (int r = 1; r <= 4; ++r) {
        p->setPen(QPen(r == 4 ? pal.border : pal.grid, r == 4 ? 1.4 : 1.0));
        p->drawEllipse(QPointF(cx, cy), R * (r / 4.0), R * (r / 4.0));
    }

    const auto &smps = src->samples();
    if (smps.size() > 1) {
        const int n = static_cast<int>(smps.size());
        const int i0 = std::max(0, n - 48);
        std::vector<QPointF> pts;
        pts.reserve(static_cast<std::size_t>(n - i0));
        for (int i = i0; i < n; ++i) {
            const double age = static_cast<double>(n - 1 - i) / std::max(1, n - 1 - i0);
            const double hypR = std::tanh(0.25 + 1.15 * age) * R * 0.94;
            const double ang = std::atan2(smps[static_cast<std::size_t>(i)].y,
                                          smps[static_cast<std::size_t>(i)].x);
            pts.emplace_back(cx + hypR * std::cos(ang), cy + hypR * std::sin(ang));
        }
        for (std::size_t i = 1; i < pts.size(); ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(pts.size());
            QColor c = pal.c1;
            c.setAlpha(static_cast<int>(45 + 205 * t));
            p->setPen(QPen(c, 1.0 + 1.4 * t));
            QPainterPath arc;
            arc.moveTo(pts[i - 1]);
            QPointF ctrl = 0.5 * (pts[i - 1] + pts[i]) * 0.78 + QPointF(cx, cy) * 0.22;
            arc.quadTo(ctrl, pts[i]);
            p->drawPath(arc);
        }
        p->setBrush(pal.c2);
        p->setPen(Qt::NoPen);
        p->drawRect(QRectF(pts.back().x() - 3.5, pts.back().y() - 3.5, 7.0, 7.0));
    } else {
        p->setPen(pal.muted);
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "Awaiting trajectory…");
    }
}

void LensWidgetItem::paintDepthMatrix(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const auto pal = lensPalFor(m_bgColor);
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "DEPTH MATRIX");

    if (!src->hasLensProbe()) {
        p->setPen(pal.muted);
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "Run a probe to populate matrix");
        return;
    }

    const QRectF area(12, 24, W - 24, H - 34);
    const double colW = area.width() / 4.0;
    const double rowH = std::min(30.0, (area.height() - 24) / 6.0);

    for (int d = 0; d < 4; ++d) {
        const auto &ld = src->lensDepths()[static_cast<std::size_t>(d)];
        const double x = area.left() + d * colW;
        p->setPen(pal.ink);
        p->drawText(QPointF(x + 4, area.top() + 12),
                    QString("L%1 · KL %2").arg(ld.layer).arg(ld.klToFinal, 0, 'f', 2));

        const int nShow = std::min<int>(5, static_cast<int>(ld.topk.size()));
        for (int r = 0; r < nShow; ++r) {
            const auto &tk = ld.topk[static_cast<std::size_t>(r)];
            const QRectF cell(x + 2, area.top() + 20 + r * (rowH + 3), colW - 6, rowH);
            p->fillRect(cell, pal.panel);
            QColor bar = heatColor(tk.prob, pal.light);
            bar.setAlpha(140);
            p->fillRect(QRectF(cell.left(), cell.top(), cell.width() * std::clamp<double>(tk.prob, 0.0, 1.0),
                               cell.height()),
                        bar);
            p->setPen(pal.border);
            p->drawRect(cell);
            p->setPen(pal.ink);
            p->drawText(cell.adjusted(5, 0, -5, 0), Qt::AlignVCenter | Qt::AlignLeft, cleanTok(tk.token));
            p->setPen(pal.muted);
            p->drawText(cell.adjusted(5, 0, -5, 0), Qt::AlignVCenter | Qt::AlignRight,
                        QString("%1%").arg(tk.prob * 100.0, 0, 'f', 1));
        }
    }
}

void LensWidgetItem::paintAttractorMonitor(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const auto pal = lensPalFor(m_bgColor);
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14),
                QString("H=%1 · KL=%2 · V=%3")
                    .arg(src->entropyD3(), 0, 'f', 2)
                    .arg(src->klD0D3(), 0, 'f', 2)
                    .arg(src->latentVelocity(), 0, 'f', 2));

    const QRectF plot(12, 24, W - 24, H - 36);
    p->setPen(QPen(pal.border, 1));
    p->drawRect(plot);

    const auto &smps = src->samples();
    if (smps.size() < 2) {
        p->setPen(pal.muted);
        p->drawText(plot, Qt::AlignCenter, "Awaiting drift & velocity…");
        return;
    }

    const int n = static_cast<int>(smps.size());
    QPainterPath pDrift, pVel;
    for (int i = 0; i < n; ++i) {
        const double x = plot.left() + (plot.width() * i) / std::max(1, n - 1);
        const double yd = plot.bottom() - std::clamp<double>(smps[i].drift / 1.5, 0.0, 1.0) * (plot.height() - 8) - 4;
        const double yv = plot.bottom() - std::clamp<double>(smps[i].vel / 1.5, 0.0, 1.0) * (plot.height() - 8) - 4;
        if (i == 0) { pDrift.moveTo(x, yd); pVel.moveTo(x, yv); }
        else { pDrift.lineTo(x, yd); pVel.lineTo(x, yv); }
    }
    p->setPen(QPen(pal.c2, 1.8));
    p->drawPath(pDrift);
    p->setPen(QPen(pal.c1, 1.8));
    p->drawPath(pVel);

    p->setPen(pal.c2);
    p->drawText(QPointF(plot.left() + 6, plot.top() + 14), "— DRIFT");
    p->setPen(pal.c1);
    p->drawText(QPointF(plot.left() + 74, plot.top() + 14), "— VELOCITY");
}

void LensWidgetItem::paintCausalSpectrum(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const QRectF r(12, 24, W - 24, H - 36);
    const auto &spec = src->spectrum();
    const auto &pk = src->spectrumPeak();
    const auto pal = lensPalFor(m_bgColor);

    QString hdr = "64-BIN SPECTRUM";
    if (m_hoverBin >= 0) {
        hdr += QString(" · BIN %1 = %2").arg(m_hoverBin).arg(spec[static_cast<std::size_t>(m_hoverBin)], 0, 'f', 3);
    }
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), hdr);

    const double bw = r.width() / 64.0;
    for (int i = 0; i < 64; ++i) {
        const double v = std::clamp<double>(spec[static_cast<std::size_t>(i)], 0.0, 1.0);
        const double pv = std::clamp<double>(pk[static_cast<std::size_t>(i)], 0.0, 1.0);
        const double x = r.left() + i * bw;
        const double h = v * (r.height() - 4);
        QColor c = (i == m_hoverBin) ? pal.ink : heatColor(v, pal.light);
        p->fillRect(QRectF(x, r.bottom() - h, std::max(1.2, bw - 1.2), h), c);
        p->fillRect(QRectF(x, r.bottom() - pv * (r.height() - 4) - 1.5, std::max(1.2, bw - 1.2), 1.5), pal.c2);
    }
}

void LensWidgetItem::paintPhasePortrait(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.53;
    const double rad = std::min(W, H) * 0.40 * m_zoom;
    const auto pal = lensPalFor(m_bgColor);

    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "3D PHASE");

    p->setPen(QPen(pal.border, 1));
    p->drawEllipse(QPointF(cx, cy), rad, rad);

    const auto &smps = src->samples();
    if (smps.size() > 1) {
        QPointF prev;
        bool hasPrev = false;
        const int n = static_cast<int>(smps.size());
        const int i0 = std::max(0, n - 100);
        for (int i = i0; i < n; ++i) {
            QPointF pt;
            const auto &s = smps[static_cast<std::size_t>(i)];
            if (project3(cx, cy, rad, rotate3({s.c1, s.c2, s.c3}, m_yaw, m_pitch), pt)) {
                const double t = static_cast<double>(i - i0) / std::max(1, n - 1 - i0);
                QColor c = pal.c1;
                c.setAlpha(static_cast<int>(45 + 205 * t));
                if (hasPrev) {
                    p->setPen(QPen(c, 1.1 + 1.6 * t));
                    p->drawLine(prev, pt);
                }
                prev = pt;
                hasPrev = true;
            }
        }
    }
}

void LensWidgetItem::paintStreamAnatomy(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const auto pal = lensPalFor(m_bgColor);
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "4-STREAM GR RMS");

    if (!src->hasLensProbe()) {
        p->setPen(pal.muted);
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "Run a probe to inspect 4 GR streams");
        return;
    }

    const QRectF area(36, 26, W - 48, H - 46);
    float maxR = 1.0f;
    for (int d = 0; d < 4; ++d) {
        for (int s = 0; s < src->lensDepths()[d].streamCount; ++s) {
            maxR = std::max(maxR, src->lensDepths()[d].streamRms[s]);
        }
    }

    const std::array<QColor, 4> sCols = {pal.c1, pal.c2, pal.c3, pal.c4};
    const double grpW = area.width() / 4.0;
    for (int d = 0; d < 4; ++d) {
        const auto &ld = src->lensDepths()[static_cast<std::size_t>(d)];
        const double gx = area.left() + d * grpW + 8;
        const int S = std::max(1, ld.streamCount);
        const double bw = (grpW - 20) / S;
        for (int s = 0; s < S; ++s) {
            const double val = ld.streamRms[static_cast<std::size_t>(s)] / maxR;
            const double bh = val * (area.height() - 16);
            p->fillRect(QRectF(gx + s * bw, area.bottom() - bh, std::max(4.0, bw - 3.0), bh),
                        sCols[static_cast<std::size_t>(s)]);
        }
        p->setPen(pal.ink);
        p->drawText(QPointF(gx, area.bottom() + 14), QString("D%1·L%2").arg(d).arg(ld.layer));
    }
    for (int s = 0; s < 4; ++s) {
        p->setPen(sCols[static_cast<std::size_t>(s)]);
        p->drawText(QPointF(W - 128 + s * 30, 14), QString("S%1").arg(s));
    }
}

void LensWidgetItem::paintResidualFlow(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const auto pal = lensPalFor(m_bgColor);
    p->setPen(pal.muted);
    p->drawText(QPointF(10, 14), "RESIDUAL RMS");

    const QRectF r(32, 24, W - 44, H - 34);
    const auto &smps = src->samples();
    if (smps.empty()) {
        p->setPen(pal.muted);
        p->drawText(r, Qt::AlignCenter, "Awaiting samples…");
        return;
    }

    float maxR = 1.0f;
    for (const auto &s : smps) for (float v : s.rms) maxR = std::max(maxR, v);
    const int n = static_cast<int>(smps.size());
    const double cw = r.width() / std::max(1, n);
    const double rh = r.height() / 4.0;
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 4; ++d) {
            const double t = smps[static_cast<std::size_t>(i)].rms[static_cast<std::size_t>(d)] / maxR;
            p->fillRect(QRectF(r.left() + i * cw, r.top() + d * rh, cw + 0.5, rh - 1.5), heatColor(t, pal.light));
        }
    }
    p->setPen(pal.ink);
    for (int d = 0; d < 4; ++d) {
        p->drawText(QPointF(8, r.top() + d * rh + rh * 0.65), QString("D%1").arg(d));
    }
}

static QColor qwThermalCol(double t, bool light = false) {
    auto mix = [](const QColor &a, const QColor &b, double u) {
        u = std::clamp(u, 0.0, 1.0);
        return QColor(int(a.red() + (b.red() - a.red()) * u),
                      int(a.green() + (b.green() - a.green()) * u),
                      int(a.blue() + (b.blue() - a.blue()) * u));
    };
    const double u = std::clamp((t - 0.15) / 0.90, 0.0, 1.0);
    if (light) {
        if (u < 0.5) return mix(QColor("#0369A1"), QColor("#B4690E"), u / 0.5);
        return mix(QColor("#B4690E"), QColor("#B91C1C"), (u - 0.5) / 0.5);
    }
    if (u < 0.5) return mix(QColor("#38BDF8"), QColor("#F59E0B"), u / 0.5);
    return mix(QColor("#F59E0B"), QColor("#F87171"), (u - 0.5) / 0.5);
}

void LensWidgetItem::paintDynamicTemp(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const auto pal = lensPalFor(m_bgColor);
    const auto &hist = src->thermalHistory();
    const double liveT = src->liveEffTemp();
    const bool inThink = src->inThinkingPhase();
    const double tThink = src->thinkingTemperature();
    const double tAnsMax = src->temperature();
    const double tAnsMin = src->dynTempMin();
    const double tCeiling = std::max({1.20, tThink + 0.22, tAnsMax + 0.20});

    QFont fBig("monospace"); fBig.setPixelSize(16); fBig.setBold(true);
    QFont fSm("monospace"); fSm.setPixelSize(9);
    QFont fTiny("monospace"); fTiny.setPixelSize(9); fTiny.setBold(true);

    const QColor liveCol = qwThermalCol(liveT, pal.light);
    p->setFont(fBig);
    p->setPen(liveCol);
    p->drawText(QRectF(pad, pad - 2.0, 88.0, 22.0), Qt::AlignLeft | Qt::AlignVCenter,
                QString("T=%1").arg(liveT, 0, 'f', 2));

    const QRectF phasePill(pad + 86.0, pad + 1.0, 68.0, 17.0);
    const QColor phCol = inThink ? pal.c2 : pal.c1;
    p->setPen(QPen(phCol, 1.0));
    p->setBrush(QColor(phCol.red(), phCol.green(), phCol.blue(), 26));
    p->drawRect(phasePill);
    p->setFont(fTiny);
    p->setPen(phCol);
    p->drawText(phasePill, Qt::AlignCenter, inThink ? "THINK" : "OUTPUT");

    const QRectF modePill(phasePill.right() + 6.0, pad + 1.0, 56.0, 17.0);
    p->setPen(QPen(pal.border, 1.0));
    p->setBrush(pal.panel);
    p->drawRect(modePill);
    p->setPen(src->lastExactGpuTemp() ? pal.c2 : pal.muted);
    p->drawText(modePill, Qt::AlignCenter,
                src->lastExactGpuTemp() ? "GPU" : src->dynTempMode().toUpper());

    const float curH = hist.empty() ? static_cast<float>(src->entropyD3()) : hist.back().entropy;
    const float kick = src->lastRepBoost();
    p->setFont(fSm);
    p->setPen(kick > 0.01f ? pal.c2 : pal.muted);
    const QString rightMeta = kick > 0.01f
                                  ? QString("H=%1 · +%2").arg(curH, 0, 'f', 2).arg(kick, 0, 'f', 2)
                                  : QString("H=%1").arg(curH, 0, 'f', 2);
    p->drawText(QRectF(modePill.right() + 6.0, pad + 1.0, std::max(40.0, W - modePill.right() - pad - 6.0), 17.0),
                Qt::AlignRight | Qt::AlignVCenter, rightMeta);

    const double topY = pad + 24.0;
    const double botH = 30.0;
    const QRectF plot(pad, topY, std::max(40.0, W - 2.0 * pad), std::max(40.0, H - topY - botH - pad));
    p->setPen(QPen(pal.border, 1.0));
    p->setBrush(pal.panel);
    p->drawRect(plot);

    auto yForT = [&](double t) -> double {
        const double u = std::clamp(t / tCeiling, 0.0, 1.0);
        return plot.bottom() - 4.0 - u * (plot.height() - 8.0);
    };
    auto drawRef = [&](double tVal, const QColor &col, const QString &lbl) {
        const double y = yForT(tVal);
        p->setPen(QPen(col, 1.0, Qt::DashLine));
        p->drawLine(QPointF(plot.left() + 1.0, y), QPointF(plot.right() - 1.0, y));
        p->setFont(fSm);
        p->setPen(col);
        p->drawText(QRectF(plot.left() + 4.0, y - 12.0, 96.0, 12.0), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("%1 %2").arg(lbl).arg(tVal, 0, 'f', 2));
    };
    if (src->dynTempMode() != "flat") drawRef(tThink, pal.c2, "THINK");
    drawRef(tAnsMax, pal.ink, "MAX");
    if (src->dynTempMode() == "hybrid" || src->dynTempMode() == "full")
        drawRef(tAnsMin, pal.c1, "MIN");

    if (hist.size() < 2) {
        p->setFont(fSm);
        p->setPen(pal.muted);
        p->drawText(plot, Qt::AlignCenter, "Awaiting live decode or probe…");
    } else {
        const int n = static_cast<int>(hist.size());
        const double dx = plot.width() / std::max(1, n - 1);
        p->setPen(Qt::NoPen);
        for (int i = 0; i < n; ++i) {
            const double x0 = plot.left() + i * dx;
            const double x1 = std::min(plot.right(), x0 + dx + 0.5);
            const QColor tintC = hist[static_cast<std::size_t>(i)].inThinking ? pal.c2 : pal.c1;
            p->setBrush(QColor(tintC.red(), tintC.green(), tintC.blue(), 18));
            p->drawRect(QRectF(x0, plot.top() + 1.0, std::max(1.0, x1 - x0), plot.height() - 2.0));
        }
        QPainterPath hPath;
        for (int i = 0; i < n; ++i) {
            const double x = plot.left() + i * dx;
            const double hu = std::clamp(double(hist[static_cast<std::size_t>(i)].entropy) / 3.0, 0.0, 1.0);
            const double y = plot.bottom() - 4.0 - hu * (plot.height() - 8.0);
            if (i == 0) hPath.moveTo(x, y);
            else hPath.lineTo(x, y);
        }
        p->setPen(QPen(pal.muted, 1.0, Qt::DotLine));
        p->setBrush(Qt::NoBrush);
        p->drawPath(hPath);

        for (int i = 1; i < n; ++i) {
            const auto &a = hist[static_cast<std::size_t>(i - 1)];
            const auto &b = hist[static_cast<std::size_t>(i)];
            p->setPen(QPen(qwThermalCol(b.effTemp, pal.light), 2.0));
            p->drawLine(QPointF(plot.left() + (i - 1) * dx, yForT(a.effTemp)),
                        QPointF(plot.left() + i * dx, yForT(b.effTemp)));
        }
        const auto &last = hist.back();
        p->setPen(Qt::NoPen);
        p->setBrush(liveCol);
        p->drawRect(QRectF(plot.right() - 5.0, yForT(last.effTemp) - 3.0, 6.0, 6.0));
    }

    const double barY = plot.bottom() + 6.0;
    const QRectF barRect(pad, barY, std::max(40.0, W - 2.0 * pad), 4.0);
    QLinearGradient grad(barRect.left(), 0, barRect.right(), 0);
    grad.setColorAt(0.0, pal.c1);
    grad.setColorAt(0.55, pal.c2);
    grad.setColorAt(1.0, pal.light ? QColor("#B91C1C") : QColor("#F87171"));
    p->setPen(Qt::NoPen);
    p->setBrush(pal.cell);
    p->drawRect(barRect);
    p->setBrush(grad);
    p->drawRect(QRectF(barRect.left(), barRect.top(),
                       barRect.width() * std::clamp(liveT / tCeiling, 0.0, 1.0), barRect.height()));

    p->setFont(fSm);
    p->setPen(pal.muted);
    const QString statsLine = QString("THINK μ=%1 · OUT μ=%2 · COOL=%3% · n=%4")
                                  .arg(src->thinkMeanTemp() > 0.f ? QString::number(src->thinkMeanTemp(), 'f', 2) : "—")
                                  .arg(src->answerMeanTemp() > 0.f ? QString::number(src->answerMeanTemp(), 'f', 2) : "—")
                                  .arg(src->answerCoolFrac() * 100.0, 0, 'f', 0)
                                  .arg(hist.size());
    p->drawText(QRectF(pad, barRect.bottom() + 3.0, W - 2.0 * pad, 14.0), Qt::AlignLeft | Qt::AlignVCenter, statsLine);
}

void LensWidgetItem::paintNeuronLens(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const auto pal = lensPalFor(m_bgColor);

    QFont fSm("monospace");
    fSm.setPixelSize(9);
    QFont fMd("monospace");
    fMd.setPixelSize(10);
    fMd.setBold(true);

    const bool nlOn = src->lastNeuronLensEnabled();
    const bool rsOn = src->lastUsedRsLens();
    const auto &units = src->neuronUnits();

    const QColor badgeCol = !nlOn ? pal.muted : (rsOn ? pal.c2 : pal.c1);
    const QString badgeTxt = !nlOn
                                 ? "NEURON OFF"
                                 : (rsOn ? (src->lastHubStripped() ? "R/S · HUB-STRIP" : "R/S · RAW")
                                         : "DIRECT");
    const QRectF badge(pad, pad, std::min(148.0, W * 0.42), 18.0);
    p->setPen(QPen(badgeCol, 1.0));
    p->setBrush(QColor(badgeCol.red(), badgeCol.green(), badgeCol.blue(), 22));
    p->drawRect(badge);
    p->setFont(fMd);
    p->setPen(badgeCol);
    p->drawText(badge, Qt::AlignCenter, badgeTxt);

    p->setFont(fSm);
    p->setPen(pal.muted);
    const QString scopeTxt = src->lastNeuronLayer() >= 0
                                 ? QString("L%1 · %2u").arg(src->lastNeuronLayer()).arg(units.size())
                                 : QString("4-TAPS · %1u").arg(units.size());
    p->drawText(QRectF(badge.right() + 8.0, pad + 1.0, std::max(40.0, W - badge.right() - pad - 8.0), 16.0),
                Qt::AlignRight | Qt::AlignVCenter,
                QString("ATTN · MOE · SHRD  |  %1").arg(scopeTxt));

    const double y0 = pad + 24.0;
    const QRectF tbl(pad, y0, std::max(40.0, W - 2.0 * pad), std::max(40.0, H - y0 - pad));
    p->setPen(QPen(pal.border, 1.0));
    p->setBrush(pal.panel);
    p->drawRect(tbl);

    if (units.empty()) {
        p->setFont(fSm);
        p->setPen(pal.muted);
        const QString msg = nlOn
                                ? "Click 'Probe' to inspect firing attention & MoE units"
                                : "Enable NEURON above to capture units";
        p->drawText(tbl.adjusted(10, 0, -10, 0), Qt::AlignCenter | Qt::TextWordWrap, msg);
        return;
    }

    const double hdrH = 16.0;
    const double xId = tbl.left() + 6.0;
    const double wId = std::min(126.0, tbl.width() * 0.24);
    const double xEff = xId + wId + 4.0;
    const double wEff = std::min(62.0, tbl.width() * 0.12);
    const double remW = std::max(80.0, tbl.right() - (xEff + wEff + 8.0));
    const double xR = xEff + wEff + 6.0;
    const double wR = remW * 0.52;
    const double xS = xR + wR + 6.0;
    const double wS = std::max(40.0, tbl.right() - xS - 4.0);

    p->fillRect(QRectF(tbl.left() + 1, tbl.top() + 1, tbl.width() - 2, hdrH), pal.cell);
    p->setFont(fSm);
    p->setPen(pal.muted);
    p->drawText(QRectF(xId, tbl.top(), wId, hdrH), Qt::AlignLeft | Qt::AlignVCenter, "UNIT");
    p->drawText(QRectF(xEff, tbl.top(), wEff, hdrH), Qt::AlignLeft | Qt::AlignVCenter, "EFF");
    p->drawText(QRectF(xR, tbl.top(), wR, hdrH), Qt::AlignLeft | Qt::AlignVCenter, "WRITE_R");
    p->drawText(QRectF(xS, tbl.top(), wS, hdrH), Qt::AlignLeft | Qt::AlignVCenter, "WRITE_S");

    float maxEff = 1e-4f;
    for (const auto &u : units) maxEff = std::max(maxEff, u.effectSize);

    const double rowH = 19.0;
    const int maxRows = std::max(1, static_cast<int>((tbl.height() - hdrH - 4.0) / rowH));
    const int nShow = std::min<int>(static_cast<int>(units.size()), maxRows);

    auto joinToks = [](const std::vector<TapScopeItem::LensToken> &toks, int limit) -> QString {
        QStringList parts;
        const int n = std::min<int>(static_cast<int>(toks.size()), limit);
        for (int i = 0; i < n; ++i) {
            parts.push_back(cleanTok(toks[static_cast<std::size_t>(i)].token));
        }
        return parts.join(" · ");
    };

    for (int i = 0; i < nShow; ++i) {
        const auto &u = units[static_cast<std::size_t>(i)];
        const double ry = tbl.top() + hdrH + 2.0 + i * rowH;
        if (i % 2 == 1) {
            p->fillRect(QRectF(tbl.left() + 1, ry, tbl.width() - 2, rowH),
                        pal.light ? QColor(20, 20, 22, 8) : QColor(242, 242, 245, 8));
        }

        QColor kCol = pal.c4;
        if (u.kind == "gdn_attn" || u.kind == "qsa_attn") kCol = pal.c1;
        else if (u.kind == "moe_expert") kCol = pal.c2;

        p->setPen(Qt::NoPen);
        p->setBrush(kCol);
        p->drawRect(QRectF(xId + 1.0, ry + rowH * 0.5 - 2.5, 5.0, 5.0));

        p->setFont(fSm);
        p->setPen(u.pole >= 0 ? pal.ink : pal.c2);
        p->drawText(QRectF(xId + 9.0, ry, wId - 9.0, rowH), Qt::AlignLeft | Qt::AlignVCenter,
                    p->fontMetrics().elidedText(u.unitId, Qt::ElideRight, int(wId - 10.0)));

        const double frac = std::clamp(double(u.effectSize) / double(maxEff), 0.04, 1.0);
        const QRectF barBg(xEff, ry + 6.0, wEff - 6.0, rowH - 12.0);
        p->setBrush(pal.cell);
        p->drawRect(barBg);
        p->setBrush(QColor(kCol.red(), kCol.green(), kCol.blue(), 195));
        p->drawRect(QRectF(barBg.left(), barBg.top(), barBg.width() * frac, barBg.height()));

        const QString rTxt = joinToks(u.writeR, 3);
        const QString skewTag = (u.vocabSkew < -0.6f) ? " [−]" : ((u.vocabSkew > 1.2f) ? " [+]" : "");
        p->setPen(pal.ink);
        p->drawText(QRectF(xR, ry, wR, rowH), Qt::AlignLeft | Qt::AlignVCenter,
                    p->fontMetrics().elidedText(rTxt + skewTag, Qt::ElideRight, int(wR)));

        const QString sTxt = joinToks(u.writeS, 3);
        p->setPen(pal.muted);
        p->drawText(QRectF(xS, ry, wS, rowH), Qt::AlignLeft | Qt::AlignVCenter,
                    p->fontMetrics().elidedText(sTxt, Qt::ElideRight, int(wS)));
    }
}

void LensWidgetItem::paintRSCompare(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const auto pal = lensPalFor(m_bgColor);

    QFont fSm("monospace");
    fSm.setPixelSize(9);
    QFont fMd("monospace");
    fMd.setPixelSize(10);
    fMd.setBold(true);

    const bool hasVec = !src->vectorDecode().slug.isEmpty();
    const double footerH = hasVec ? 36.0 : 0.0;

    p->setFont(fMd);
    p->setPen(pal.c1);
    p->drawText(QRectF(pad, pad, W * 0.42, 16.0), Qt::AlignLeft | Qt::AlignVCenter,
                "◀ S-LENS");
    p->setPen(pal.c2);
    p->drawText(QRectF(W * 0.58, pad, W * 0.42 - pad, 16.0), Qt::AlignRight | Qt::AlignVCenter,
                "R-LENS ▶");

    const double topY = pad + 20.0;
    const QRectF body(pad, topY, std::max(40.0, W - 2.0 * pad),
                      std::max(40.0, H - topY - footerH - pad));
    p->setPen(QPen(pal.border, 1.0));
    p->setBrush(pal.panel);
    p->drawRect(body);

    const auto &depths = src->lensDepths();
    const bool hasRS = src->hasLensProbe() && (!depths[0].rTopk.empty() || !depths[0].sTopk.empty());
    if (!hasRS) {
        p->setFont(fSm);
        p->setPen(pal.muted);
        p->drawText(body.adjusted(10, 0, -10, 0), Qt::AlignCenter | Qt::TextWordWrap,
                    "Enable NEURON and Probe to compare S-Lens vs R-Lens");
    } else {
        const double spineW = 68.0;
        const double sideW = std::max(40.0, (body.width() - spineW - 12.0) * 0.5);
        const double xLeft = body.left() + 6.0;
        const double xSpine = xLeft + sideW;
        const double xRight = xSpine + spineW;
        const double rowH = body.height() / 4.0;
        const char *bands[4] = {"ASSOC", "WKSP", "MOTOR", "FINAL"};

        for (int d = 0; d < 4; ++d) {
            const auto &ld = depths[static_cast<std::size_t>(d)];
            const double ry = body.top() + d * rowH;
            if (d > 0) {
                p->setPen(QPen(pal.grid, 1.0));
                p->drawLine(QPointF(body.left() + 1, ry), QPointF(body.right() - 1, ry));
            }

            p->fillRect(QRectF(xSpine + 2, ry + 2, spineW - 4, rowH - 4), pal.cell);
            p->setFont(fMd);
            p->setPen(pal.ink);
            p->drawText(QRectF(xSpine, ry + 3, spineW, rowH * 0.48), Qt::AlignCenter,
                        QString("L%1").arg(ld.layer));
            p->setFont(fSm);
            p->setPen(pal.muted);
            p->drawText(QRectF(xSpine, ry + rowH * 0.48, spineW, rowH * 0.45), Qt::AlignCenter,
                        QString("%1 · %2").arg(bands[d]).arg(ld.klToFinal, 0, 'f', 1));

            const int sn = std::min<int>(3, static_cast<int>(ld.sTopk.size()));
            const double lineH = std::max(10.0, (rowH - 6.0) / 3.0);
            for (int i = 0; i < sn; ++i) {
                const auto &tk = ld.sTopk[static_cast<std::size_t>(i)];
                const double ly = ry + 3.0 + i * lineH;
                const double bw = std::clamp(double(tk.prob), 0.04, 1.0) * (sideW - 6.0);
                p->setPen(Qt::NoPen);
                p->setBrush(QColor(pal.c1.red(), pal.c1.green(), pal.c1.blue(), 42));
                p->drawRect(QRectF(xSpine - 4.0 - bw, ly + 1.0, bw, lineH - 2.0));
                p->setFont(fSm);
                p->setPen(i == 0 ? pal.ink : pal.c1);
                p->drawText(QRectF(xLeft, ly, sideW - 8.0, lineH), Qt::AlignRight | Qt::AlignVCenter,
                            QString("%1  z%2").arg(cleanTok(tk.token)).arg(tk.logit, 0, 'f', 1));
            }

            const auto &rtoks = ld.rTopk.empty() ? ld.topk : ld.rTopk;
            const int rn = std::min<int>(3, static_cast<int>(rtoks.size()));
            for (int i = 0; i < rn; ++i) {
                const auto &tk = rtoks[static_cast<std::size_t>(i)];
                const double ly = ry + 3.0 + i * lineH;
                const double bw = std::clamp(double(tk.prob), 0.04, 1.0) * (sideW - 6.0);
                p->setPen(Qt::NoPen);
                p->setBrush(QColor(pal.c2.red(), pal.c2.green(), pal.c2.blue(), 42));
                p->drawRect(QRectF(xRight + 4.0, ly + 1.0, bw, lineH - 2.0));
                p->setFont(fSm);
                p->setPen(i == 0 ? pal.ink : pal.c2);
                p->drawText(QRectF(xRight + 8.0, ly, sideW - 8.0, lineH), Qt::AlignLeft | Qt::AlignVCenter,
                            QString("%1  %2%").arg(cleanTok(tk.token)).arg(tk.prob * 100.0, 0, 'f', 0));
            }
        }
    }

    if (hasVec) {
        const auto &vd = src->vectorDecode();
        const QRectF foot(pad, body.bottom() + 4.0, body.width(), footerH - 4.0);
        p->setPen(QPen(pal.border, 1.0));
        p->setBrush(pal.cell);
        p->drawRect(foot);
        auto fmt3 = [](const std::vector<TapScopeItem::LensToken> &t) {
            QStringList s;
            for (int i = 0; i < std::min<int>(3, int(t.size())); ++i) s.push_back(cleanTok(t[i].token));
            return s.join(", ");
        };
        p->setFont(fSm);
        p->setPen(pal.ink);
        p->drawText(foot.adjusted(6, 2, -6, -14), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("STEER [%1 @ L%2]  +R: %3   |   −R: %4")
                        .arg(vd.slug).arg(vd.layer).arg(fmt3(vd.rPos), fmt3(vd.rNeg)));
        p->setPen(pal.muted);
        p->drawText(foot.adjusted(6, 15, -6, -2), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("+S: %1   |   −S: %2").arg(fmt3(vd.sPos), fmt3(vd.sNeg)));
    }
}

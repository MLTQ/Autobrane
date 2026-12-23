#include "logit_lens_canvas.h"

#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace {

QString cleanTokenText(QString t) {
    t.replace(QLatin1Char('\n'), QStringLiteral("↵"));
    t.replace(QLatin1Char('\r'), QString());
    t.replace(QLatin1Char('\t'), QStringLiteral("⇥"));
    if (t.isEmpty())
        return QStringLiteral("∅");
    return t;
}

QColor probHeatColor(double p, const QColor &bg, const QColor &acc, const QColor &sec) {
    const double t = std::clamp(std::pow(std::clamp(p, 0.0, 1.0), 0.65), 0.0, 1.0);
    if (t < 0.45) {
        const double u = t / 0.45;
        return QColor::fromRgbF(
            bg.redF() + (acc.redF() * 0.65 - bg.redF()) * u,
            bg.greenF() + (acc.greenF() * 0.65 - bg.greenF()) * u,
            bg.blueF() + (acc.blueF() * 0.65 - bg.blueF()) * u);
    } else if (t < 0.82) {
        const double u = (t - 0.45) / 0.37;
        const double r0 = acc.redF() * 0.65;
        const double g0 = acc.greenF() * 0.65;
        const double b0 = acc.blueF() * 0.65;
        return QColor::fromRgbF(r0 + (sec.redF() - r0) * u, g0 + (sec.greenF() - g0) * u,
                                b0 + (sec.blueF() - b0) * u);
    }
    const double u = (t - 0.82) / 0.18;
    return QColor::fromRgbF(sec.redF() + (0.98 - sec.redF()) * u,
                            sec.greenF() + (0.98 - sec.greenF()) * u,
                            sec.blueF() + (1.0 - sec.blueF()) * u);
}

QColor pinnedHeatColor(double p, int rank) {
    const double t = std::clamp(std::pow(std::clamp(p, 0.0, 1.0), 0.55), 0.0, 1.0);
    const double b = std::clamp(t + (rank == 1 ? 0.12 : 0.0), 0.0, 1.0);
    const QColor c0(QStringLiteral("#0D3228"));
    const QColor c1(QStringLiteral("#10B981"));
    const QColor c2(QStringLiteral("#EAB308"));
    const QColor c3(QStringLiteral("#FEF08A"));
    auto lerpCol = [](const QColor &a, const QColor &z, double u) {
        return QColor::fromRgbF(a.redF() + (z.redF() - a.redF()) * u,
                                a.greenF() + (z.greenF() - a.greenF()) * u,
                                a.blueF() + (z.blueF() - a.blueF()) * u);
    };
    if (b < 0.45)
        return lerpCol(c0, c1, b / 0.45);
    if (b < 0.80)
        return lerpCol(c1, c2, (b - 0.45) / 0.35);
    return lerpCol(c2, c3, (b - 0.80) / 0.20);
}

QColor lerpColor(const QColor &a, const QColor &b, double u) {
    const double t = std::clamp(u, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t);
}

}  // namespace

LogitLensCanvas::LogitLensCanvas(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);
}

void LogitLensCanvas::setAccentColor(const QColor &c) {
    if (m_accent == c)
        return;
    m_accent = c;
    emit styleChanged();
    update();
}

void LogitLensCanvas::setSecondaryColor(const QColor &c) {
    if (m_secondary == c)
        return;
    m_secondary = c;
    emit styleChanged();
    update();
}

void LogitLensCanvas::setBgColor(const QColor &c) {
    if (m_bgColor == c)
        return;
    m_bgColor = c;
    emit styleChanged();
    update();
}

void LogitLensCanvas::setSelectedLayerIdx(int idx) {
    if (m_layers.empty())
        return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_layers.size()) - 1);
    if (clamped == m_selLayer)
        return;
    m_selLayer = clamped;
    emit selectionChanged();
    update();
}

void LogitLensCanvas::setSelectedPosIdx(int idx) {
    if (m_promptTokens.isEmpty())
        return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_promptTokens.size()) - 1);
    if (clamped == m_selPos)
        return;
    m_selPos = clamped;
    emit selectionChanged();
    update();
}

void LogitLensCanvas::pinToken(int tokenId, const QString &text) {
    if (tokenId < 0) {
        clearPinnedToken();
        return;
    }
    if (m_pinnedTokenId == tokenId && m_pinnedTokenText == text)
        return;
    m_pinnedTokenId = tokenId;
    m_pinnedTokenText = text;
    emit pinChanged();
    update();
}

void LogitLensCanvas::clearPinnedToken() {
    if (m_pinnedTokenId < 0 && m_pinnedTokenText.isEmpty())
        return;
    m_pinnedTokenId = -1;
    m_pinnedTokenText.clear();
    emit pinChanged();
    update();
}

void LogitLensCanvas::setVolumeMode(bool v) {
    if (m_volumeMode == v)
        return;
    m_volumeMode = v;
    m_draggingVol = false;
    emit viewModeChanged();
    update();
}

void LogitLensCanvas::clear() {
    m_layers.clear();
    m_layerLabels.clear();
    m_promptTokens.clear();
    m_grid.clear();
    m_volHits.clear();
    m_elapsedMs = 0.0;
    m_selLayer = 0;
    m_selPos = 0;
    m_hoverLayer = -1;
    m_hoverPos = -1;
    const bool hadPin = hasPinnedToken();
    m_pinnedTokenId = -1;
    m_pinnedTokenText.clear();
    emit dataChanged();
    emit selectionChanged();
    if (hadPin)
        emit pinChanged();
    update();
}

void LogitLensCanvas::setResult(const QVariantMap &result) {
    m_layers.clear();
    m_layerLabels.clear();
    m_promptTokens.clear();
    m_grid.clear();
    m_hoverLayer = -1;
    m_hoverPos = -1;
    m_volHits.clear();
    m_elapsedMs = result.value(QStringLiteral("elapsed_ms"), 0.0).toDouble();

    std::unordered_map<int, int> layerToIdx;
    for (const QVariant &lv : result.value(QStringLiteral("layers")).toList()) {
        const int l = lv.toInt();
        layerToIdx[l] = static_cast<int>(m_layers.size());
        m_layers.push_back(l);
    }
    for (const QVariant &lbl : result.value(QStringLiteral("layer_labels")).toList())
        m_layerLabels.append(lbl.toString());
    while (m_layerLabels.size() < static_cast<int>(m_layers.size())) {
        m_layerLabels.append(QStringLiteral("L%1").arg(m_layers[static_cast<std::size_t>(m_layerLabels.size())]));
    }

    for (const QVariant &tv : result.value(QStringLiteral("prompt_tokens")).toList())
        m_promptTokens.append(tv.toString());

    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());
    if (nL > 0 && nP > 0) {
        m_grid.resize(static_cast<std::size_t>(nL) * static_cast<std::size_t>(nP));
        for (const QVariant &cv : result.value(QStringLiteral("cells")).toList()) {
            const QVariantMap cm = cv.toMap();
            const int lVal = cm.value(QStringLiteral("layer")).toInt();
            const int pIdx = cm.value(QStringLiteral("pos")).toInt();
            auto it = layerToIdx.find(lVal);
            if (it == layerToIdx.end() || pIdx < 0 || pIdx >= nP)
                continue;
            const int lIdx = it->second;
            Cell &cell = m_grid[static_cast<std::size_t>(lIdx) * nP + pIdx];
            cell.layer = lVal;
            cell.pos = pIdx;
            cell.entropy = static_cast<float>(cm.value(QStringLiteral("entropy")).toDouble());
            cell.klToFinal = static_cast<float>(cm.value(QStringLiteral("kl_to_final")).toDouble());
            cell.topK.clear();
            for (const QVariant &tkv : cm.value(QStringLiteral("top_k")).toList()) {
                const QVariantMap tm = tkv.toMap();
                TokenProb tp;
                tp.id = tm.value(QStringLiteral("id")).toInt();
                tp.text = tm.value(QStringLiteral("text")).toString();
                tp.prob = static_cast<float>(tm.value(QStringLiteral("prob")).toDouble());
                tp.logit = static_cast<float>(tm.value(QStringLiteral("logit")).toDouble());
                cell.topK.push_back(std::move(tp));
            }
        }
        m_selLayer = nL - 1;
        m_selPos = nP - 1;
    } else {
        m_selLayer = 0;
        m_selPos = 0;
    }

    emit dataChanged();
    emit selectionChanged();
    update();
}

const LogitLensCanvas::Cell *LogitLensCanvas::cellAt(int layerIdx, int posIdx) const {
    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());
    if (layerIdx < 0 || layerIdx >= nL || posIdx < 0 || posIdx >= nP)
        return nullptr;
    return &m_grid[static_cast<std::size_t>(layerIdx) * nP + posIdx];
}

QVariantMap LogitLensCanvas::selectedCell() const {
    QVariantMap out;
    const Cell *c = cellAt(m_selLayer, m_selPos);
    if (!c)
        return out;
    out.insert(QStringLiteral("layer"), c->layer);
    out.insert(QStringLiteral("layerLabel"),
               m_selLayer < m_layerLabels.size() ? m_layerLabels[m_selLayer] : QStringLiteral("L%1").arg(c->layer));
    out.insert(QStringLiteral("pos"), c->pos);
    out.insert(QStringLiteral("promptToken"),
               m_selPos < m_promptTokens.size() ? m_promptTokens[m_selPos] : QString());
    out.insert(QStringLiteral("entropy"), double(c->entropy));
    out.insert(QStringLiteral("klToFinal"), double(c->klToFinal));
    QVariantList tk;
    for (const auto &t : c->topK) {
        tk.append(QVariantMap{{QStringLiteral("id"), t.id},
                              {QStringLiteral("text"), t.text},
                              {QStringLiteral("prob"), double(t.prob)},
                              {QStringLiteral("logit"), double(t.logit)}});
    }
    out.insert(QStringLiteral("topK"), tk);
    return out;
}

bool LogitLensCanvas::hitTestGrid(const QPointF &pt, int &layerIdxOut, int &posIdxOut) const {
    if (!hasData() || !m_gridRect.contains(pt))
        return false;
    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());
    const double fx = (pt.x() - m_gridRect.left()) / std::max(1.0, m_gridRect.width());
    const double fy = (pt.y() - m_gridRect.top()) / std::max(1.0, m_gridRect.height());
    posIdxOut = std::clamp(int(fx * nP), 0, nP - 1);
    // Row 0 at top is the final layer (nL - 1); bottom row is layer 0.
    const int rowFromTop = std::clamp(int(fy * nL), 0, nL - 1);
    layerIdxOut = nL - 1 - rowFromTop;
    return true;
}

bool LogitLensCanvas::hitTestCurves(const QPointF &pt, int &layerIdxOut) const {
    if (!hasData() || !m_curveRect.contains(pt))
        return false;
    const int nL = static_cast<int>(m_layers.size());
    const double fx = (pt.x() - m_curveRect.left()) / std::max(1.0, m_curveRect.width());
    layerIdxOut = std::clamp(int(std::round(fx * std::max(1, nL - 1))), 0, nL - 1);
    return true;
}

void LogitLensCanvas::hoverMoveEvent(QHoverEvent *event) {
    if (m_volumeMode) {
        if (m_hoverLayer != -1 || m_hoverPos != -1) {
            m_hoverLayer = -1;
            m_hoverPos = -1;
            update();
        }
        return;
    }
    int l = -1, p = -1;
    if (hitTestGrid(event->position(), l, p)) {
        if (l != m_hoverLayer || p != m_hoverPos) {
            m_hoverLayer = l;
            m_hoverPos = p;
            update();
        }
    } else if (m_hoverLayer != -1 || m_hoverPos != -1) {
        m_hoverLayer = -1;
        m_hoverPos = -1;
        update();
    }
}

void LogitLensCanvas::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoverLayer != -1 || m_hoverPos != -1) {
        m_hoverLayer = -1;
        m_hoverPos = -1;
        update();
    }
}

void LogitLensCanvas::mousePressEvent(QMouseEvent *event) {
    if (m_volumeMode) {
        if (event->button() == Qt::LeftButton) {
            m_draggingVol = true;
            m_lastDragPos = event->position();
            m_pressPos = event->position();
            event->accept();
        }
        return;
    }

    int l = -1, p = -1;
    if (hitTestGrid(event->position(), l, p)) {
        m_selLayer = l;
        m_selPos = p;
        emit selectionChanged();
        if (event->modifiers() & Qt::ShiftModifier) {
            if (const Cell *c = cellAt(l, p); c && !c->topK.empty()) {
                pinToken(c->topK.front().id, c->topK.front().text);
            }
        }
        update();
    } else if (hitTestCurves(event->position(), l)) {
        m_selLayer = l;
        emit selectionChanged();
        update();
    }
}

void LogitLensCanvas::mouseMoveEvent(QMouseEvent *event) {
    if (m_volumeMode && m_draggingVol) {
        const QPointF delta = event->position() - m_lastDragPos;
        m_lastDragPos = event->position();
        m_volYaw += delta.x() * 0.009;
        m_volPitch = std::clamp(m_volPitch + delta.y() * 0.008, 0.12, 1.38);
        event->accept();
        update();
        return;
    }
    QQuickPaintedItem::mouseMoveEvent(event);
}

void LogitLensCanvas::mouseReleaseEvent(QMouseEvent *event) {
    if (m_volumeMode && m_draggingVol) {
        m_draggingVol = false;
        const QPointF moved = event->position() - m_pressPos;
        if (std::hypot(moved.x(), moved.y()) < 5.0 && !m_volHits.empty()) {
            int bestIdx = -1;
            double bestScore = 18.0;
            double bestDepth = std::numeric_limits<double>::max();
            for (int i = 0; i < static_cast<int>(m_volHits.size()); ++i) {
                const auto &h = m_volHits[static_cast<std::size_t>(i)];
                const double dist = std::hypot(h.screenPos.x() - event->position().x(),
                                               h.screenPos.y() - event->position().y());
                if (dist < bestScore - 1.5 ||
                    (std::abs(dist - bestScore) <= 1.5 && h.depth < bestDepth)) {
                    bestScore = dist;
                    bestDepth = h.depth;
                    bestIdx = i;
                }
            }
            if (bestIdx >= 0) {
                const auto &hit = m_volHits[static_cast<std::size_t>(bestIdx)];
                m_selLayer = hit.layerIdx;
                m_selPos = hit.posIdx;
                emit selectionChanged();
                if (event->modifiers() & Qt::ShiftModifier) {
                    if (const Cell *c = cellAt(hit.layerIdx, hit.posIdx);
                        c && hit.rankIdx >= 0 &&
                        hit.rankIdx < static_cast<int>(c->topK.size())) {
                        const auto &tp = c->topK[static_cast<std::size_t>(hit.rankIdx)];
                        pinToken(tp.id, tp.text);
                    }
                }
                update();
            }
        }
        event->accept();
        return;
    }
    QQuickPaintedItem::mouseReleaseEvent(event);
}

void LogitLensCanvas::wheelEvent(QWheelEvent *event) {
    if (m_volumeMode) {
        const double dy = event->angleDelta().y();
        if (dy != 0.0) {
            m_volZoom = std::clamp(m_volZoom * std::pow(1.0014, dy), 0.45, 2.8);
            event->accept();
            update();
        }
        return;
    }
    event->ignore();
}

void LogitLensCanvas::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40)
        return;

    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor boxBg = light ? QColor(QStringLiteral("#E8E7E1")) : QColor(QStringLiteral("#09090C"));
    const QColor boxBorder = light ? QColor(QStringLiteral("#B0AFA7")) : QColor(QStringLiteral("#26262E"));
    const QColor amberCol = light ? QColor(QStringLiteral("#C97A00")) : QColor(QStringLiteral("#F59E0B"));
    const QColor emptyCell = light ? QColor(QStringLiteral("#D3D2CA")) : QColor(QStringLiteral("#13151E"));
    QColor secInk = m_secondary;
    if (light && secInk.lightnessF() > 0.50) secInk = secInk.darker(150);

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), m_bgColor);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    if (!hasData()) {
        p->setPen(inkMuted);
        p->drawText(QRectF(16, 16, W - 32, H - 32), Qt::AlignCenter | Qt::TextWordWrap,
                    tr("LOGIT · Enter a prompt and run to inspect layer × token probabilities, Entropy H(L), and KL→Final."));
        return;
    }

    if (m_volumeMode) {
        paintVolume(p);
        return;
    }

    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());
    const bool pinned = hasPinnedToken();

    const double padL = 48.0;
    const double padR = 14.0;
    const double padT = 22.0;
    const double curveH = std::clamp(H * 0.27, 74.0, 128.0);
    const double tokenLabelH = 22.0;
    const double gap = 14.0;

    m_gridRect = QRectF(padL, padT, std::max(40.0, W - padL - padR),
                        std::max(40.0, H - padT - tokenLabelH - gap - curveH - 12.0));
    m_curveRect = QRectF(padL, m_gridRect.bottom() + tokenLabelH + gap, m_gridRect.width(), curveH);

    QFont headFont = mono;
    headFont.setBold(true);
    p->setFont(headFont);
    if (pinned) {
        p->setPen(amberCol);
        p->drawText(QRectF(padL, 3, W - padL - padR, 16), Qt::AlignLeft | Qt::AlignVCenter,
                    tr("PINNED · \"%1\" · %2L × %3")
                        .arg(cleanTokenText(m_pinnedTokenText))
                        .arg(nL)
                        .arg(nP));
    } else {
        p->setPen(inkHi);
        p->drawText(QRectF(padL, 3, W - padL - padR, 16), Qt::AlignLeft | Qt::AlignVCenter,
                    tr("LOGIT · %1L × %2").arg(nL).arg(nP));
    }
    p->setFont(mono);
    p->setPen(inkMuted);
    p->drawText(QRectF(padL, 3, W - padL - padR, 16), Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("%1 ms · Shift+Click pin").arg(m_elapsedMs, 0, 'f', 1));

    const double cellW = m_gridRect.width() / nP;
    const double cellH = m_gridRect.height() / nL;

    QFont cellFont = mono;
    cellFont.setPixelSize(cellH >= 16.0 ? 9 : 8);
    p->setFont(cellFont);
    const QFontMetrics fm(cellFont);

    const int rowStride = std::max(1, int(std::ceil(13.0 / std::max(1.0, cellH))));

    auto findPinned = [&](const Cell *c, int &rankOut, double &probOut) -> bool {
        if (!c || m_pinnedTokenId < 0)
            return false;
        for (int i = 0; i < static_cast<int>(c->topK.size()); ++i) {
            if (c->topK[static_cast<std::size_t>(i)].id == m_pinnedTokenId) {
                rankOut = i + 1;
                probOut = double(c->topK[static_cast<std::size_t>(i)].prob);
                return true;
            }
        }
        return false;
    };

    const QColor heatBase = light ? QColor(QStringLiteral("#E2E1DA")) : m_bgColor.lighter(120);

    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        const int rowFromTop = nL - 1 - lIdx;
        const double y = m_gridRect.top() + rowFromTop * cellH;

        if (lIdx % rowStride == 0 || lIdx == nL - 1 || lIdx == m_selLayer) {
            p->setPen(lIdx == m_selLayer ? secInk : inkMuted);
            p->drawText(QRectF(4, y, padL - 8, cellH), Qt::AlignRight | Qt::AlignVCenter,
                        m_layerLabels[lIdx]);
        }

        for (int pIdx = 0; pIdx < nP; ++pIdx) {
            const double x = m_gridRect.left() + pIdx * cellW;
            const QRectF r(x + 0.5, y + 0.5, std::max(1.0, cellW - 1.0), std::max(1.0, cellH - 1.0));
            const Cell *c = cellAt(lIdx, pIdx);

            if (pinned) {
                int pinRank = 0;
                double pinProb = 0.0;
                const bool found = findPinned(c, pinRank, pinProb);
                const QColor fill = found ? pinnedHeatColor(pinProb, pinRank) : emptyCell;
                p->fillRect(r, fill);

                if (found && pinRank == 1 && cellW >= 8.0 && cellH >= 8.0) {
                    p->setPen(QPen(amberCol, 1.0));
                    p->setBrush(Qt::NoBrush);
                    p->drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5));
                }

                if (found && cellW >= 26.0 && cellH >= 12.0) {
                    const double lum = 0.2126 * fill.redF() + 0.7152 * fill.greenF() + 0.0722 * fill.blueF();
                    p->setPen(lum > 0.48 ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5")));
                    const QString pct = (pinProb >= 0.095)
                                            ? QStringLiteral("%1%").arg(int(std::round(pinProb * 100.0)))
                                            : QStringLiteral("%1%").arg(pinProb * 100.0, 0, 'f', 1);
                    const QString raw = (cellW >= 44.0)
                                            ? QStringLiteral("#%1 %2").arg(pinRank).arg(pct)
                                            : QStringLiteral("#%1").arg(pinRank);
                    const QString txt = fm.elidedText(raw, Qt::ElideRight, std::max(4, int(cellW) - 4));
                    p->drawText(r.adjusted(2, 0, -2, 0), Qt::AlignCenter, txt);
                } else if (!found && cellW >= 24.0 && cellH >= 12.0) {
                    p->setPen(light ? QColor(20, 20, 22, 48) : QColor(255, 255, 255, 34));
                    p->drawText(r, Qt::AlignCenter, QStringLiteral("·"));
                }
            } else {
                const double topProb = (c && !c->topK.empty()) ? double(c->topK.front().prob) : 0.0;
                const QColor fill = probHeatColor(topProb, heatBase, m_accent, m_secondary);
                p->fillRect(r, fill);

                if (c && !c->topK.empty() && cellW >= 32.0 && cellH >= 13.0) {
                    const double lum = 0.2126 * fill.redF() + 0.7152 * fill.greenF() + 0.0722 * fill.blueF();
                    p->setPen(lum > 0.48 ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5")));
                    const QString txt = fm.elidedText(cleanTokenText(c->topK.front().text), Qt::ElideRight,
                                                      std::max(4, int(cellW) - 4));
                    p->drawText(r.adjusted(2, 0, -2, 0), Qt::AlignCenter, txt);
                }
            }
        }
    }

    if (m_hoverLayer >= 0 && m_hoverPos >= 0) {
        const int rowFromTop = nL - 1 - m_hoverLayer;
        const QRectF hr(m_gridRect.left() + m_hoverPos * cellW, m_gridRect.top() + rowFromTop * cellH,
                        cellW, cellH);
        p->setPen(QPen(inkMuted, 1.2));
        p->setBrush(Qt::NoBrush);
        p->drawRect(hr);
    }
    {
        const int rowFromTop = nL - 1 - m_selLayer;
        const QRectF sr(m_gridRect.left() + m_selPos * cellW, m_gridRect.top() + rowFromTop * cellH,
                        cellW, cellH);
        p->setPen(QPen(inkHi, 2.0));
        p->setBrush(Qt::NoBrush);
        p->drawRect(sr);
    }

    const int colStride = std::max(1, int(std::ceil(34.0 / std::max(1.0, cellW))));
    for (int pIdx = 0; pIdx < nP; ++pIdx) {
        if (pIdx % colStride != 0 && pIdx != m_selPos && pIdx != nP - 1)
            continue;
        const double x = m_gridRect.left() + pIdx * cellW;
        const QRectF trRect(x - 10, m_gridRect.bottom() + 2, std::max(cellW + 20, 32.0), tokenLabelH - 2);
        p->setPen(pIdx == m_selPos ? secInk : inkMuted);
        p->drawText(trRect, Qt::AlignHCenter | Qt::AlignTop,
                    fm.elidedText(cleanTokenText(m_promptTokens[pIdx]), Qt::ElideRight, int(trRect.width())));
    }

    p->setPen(QPen(boxBorder, 1.0));
    p->setBrush(boxBg);
    p->drawRect(m_curveRect);

    double maxH = 0.5;
    double maxKL = 0.5;
    std::vector<double> entVals(static_cast<std::size_t>(nL), 0.0);
    std::vector<double> klVals(static_cast<std::size_t>(nL), 0.0);
    std::vector<double> pinProbs(static_cast<std::size_t>(nL), 0.0);
    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        if (const Cell *c = cellAt(lIdx, m_selPos)) {
            entVals[static_cast<std::size_t>(lIdx)] = std::max(0.0, double(c->entropy));
            klVals[static_cast<std::size_t>(lIdx)] = std::max(0.0, double(c->klToFinal));
            maxH = std::max(maxH, entVals[static_cast<std::size_t>(lIdx)]);
            maxKL = std::max(maxKL, klVals[static_cast<std::size_t>(lIdx)]);
            if (pinned) {
                int rk = 0;
                double pr = 0.0;
                if (findPinned(c, rk, pr))
                    pinProbs[static_cast<std::size_t>(lIdx)] = pr;
            }
        }
    }
    const double yMax = std::max(maxH, maxKL) * 1.12;
    const QRectF plot = m_curveRect.adjusted(8, 20, -8, -14);

    p->setPen(QPen(light ? QColor(20, 20, 22, 32) : QColor(255, 255, 255, 18), 1.0, Qt::DotLine));
    for (int g = 1; g <= 3; ++g) {
        const double gy = plot.bottom() - (plot.height() * g / 4.0);
        p->drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy));
    }

    auto xForLayer = [&](int lIdx) {
        return plot.left() + (nL > 1 ? (plot.width() * lIdx / double(nL - 1)) : plot.width() * 0.5);
    };
    auto yForVal = [&](double v) {
        return plot.bottom() - std::clamp(v / std::max(1e-4, yMax), 0.0, 1.0) * plot.height();
    };

    QPainterPath entPath;
    QPainterPath klPath;
    QPainterPath pinPath;
    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        const QPointF pe(xForLayer(lIdx), yForVal(entVals[static_cast<std::size_t>(lIdx)]));
        const QPointF pk(xForLayer(lIdx), yForVal(klVals[static_cast<std::size_t>(lIdx)]));
        const QPointF pp(xForLayer(lIdx),
                         plot.bottom() - std::clamp(pinProbs[static_cast<std::size_t>(lIdx)], 0.0, 1.0) * plot.height());
        if (lIdx == 0) {
            entPath.moveTo(pe);
            klPath.moveTo(pk);
            pinPath.moveTo(pp);
        } else {
            entPath.lineTo(pe);
            klPath.lineTo(pk);
            pinPath.lineTo(pp);
        }
    }
    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(secInk, 1.8));
    p->drawPath(entPath);
    p->setPen(QPen(m_accent, 1.8));
    p->drawPath(klPath);
    if (pinned) {
        p->setPen(QPen(amberCol, 1.8));
        p->drawPath(pinPath);
    }

    const double selX = xForLayer(m_selLayer);
    p->setPen(QPen(inkHi, 1.1, Qt::DashLine));
    p->drawLine(QPointF(selX, plot.top()), QPointF(selX, plot.bottom()));

    const Cell *sc = cellAt(m_selLayer, m_selPos);
    p->setFont(mono);
    p->setPen(inkHi);
    p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2, m_curveRect.width() - 16, 16),
                Qt::AlignLeft | Qt::AlignVCenter,
                tr("DEPTH · pos %1 \"%2\" · %3")
                    .arg(m_selPos)
                    .arg(cleanTokenText(m_promptTokens[m_selPos]))
                    .arg(m_layerLabels[m_selLayer]));

    if (sc) {
        int rightOffset = 0;
        if (pinned) {
            int rk = 0;
            double pr = 0.0;
            const bool f = findPinned(sc, rk, pr);
            const QString pLbl = f ? QStringLiteral("  ● P(pin)=%1% (#%2)").arg(pr * 100.0, 0, 'f', 1).arg(rk)
                                   : QStringLiteral("  ● P(pin)=—");
            p->setPen(amberCol);
            p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2,
                               m_curveRect.width() - 16, 16),
                        Qt::AlignRight | Qt::AlignVCenter, pLbl);
            rightOffset += p->fontMetrics().horizontalAdvance(pLbl);
        }
        const QString kLbl = QStringLiteral("  ● KL→Fin=%1").arg(sc->klToFinal, 0, 'f', 2);
        const QString hLbl = QStringLiteral("● H(L)=%1").arg(sc->entropy, 0, 'f', 2);
        const int klW = p->fontMetrics().horizontalAdvance(kLbl);
        p->setPen(m_accent);
        p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2,
                           m_curveRect.width() - 16 - rightOffset, 16),
                    Qt::AlignRight | Qt::AlignVCenter, kLbl);
        p->setPen(secInk);
        p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2,
                           m_curveRect.width() - 16 - rightOffset - klW, 16),
                    Qt::AlignRight | Qt::AlignVCenter, hLbl);
    }

    p->setPen(inkMuted);
    p->drawText(QRectF(plot.left(), plot.bottom() + 1, 52, 12), Qt::AlignLeft, m_layerLabels.first());
    p->drawText(QRectF(plot.right() - 52, plot.bottom() + 1, 52, 12), Qt::AlignRight, m_layerLabels.last());
}

void LogitLensCanvas::paintVolume(QPainter *p) {
    m_volHits.clear();
    const double W = width();
    const double H = height();
    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());
    if (nL <= 0 || nP <= 0)
        return;

    int maxRank = 1;
    for (const auto &c : m_grid) {
        maxRank = std::max(maxRank, static_cast<int>(c.topK.size()));
    }
    maxRank = std::clamp(maxRank, 1, 6);

    const int spinePos = std::clamp(m_selPos, 0, nP - 1);
    int spineTokenId = -1;
    QString spineTokenLabel;
    const bool pinned = hasPinnedToken();
    if (pinned) {
        spineTokenId = m_pinnedTokenId;
        spineTokenLabel = m_pinnedTokenText;
    } else if (const Cell *fc = cellAt(nL - 1, spinePos); fc && !fc->topK.empty()) {
        spineTokenId = fc->topK.front().id;
        spineTokenLabel = fc->topK.front().text;
    }

    const double worldW = 2.6;
    const double worldD = 2.4;
    const double worldH = 1.45;
    const double zCenter = 0.68;

    const double cosY = std::cos(m_volYaw);
    const double sinY = std::sin(m_volYaw);
    const double cosP = std::cos(m_volPitch);
    const double sinP = std::sin(m_volPitch);
    const double camDist = 5.4;
    const double focal = std::min(W, H) * 0.88 * m_volZoom;
    const double cx = W * 0.50;
    const double cy = H * 0.54;

    struct Proj {
        QPointF pt;
        double depth = 0.0;
    };
    auto project = [&](double wx, double wy, double wz) -> Proj {
        const double x1 = wx * cosY - wy * sinY;
        const double y1 = wx * sinY + wy * cosY;
        const double z1 = wz - zCenter;
        const double camX = x1;
        const double camY = z1 * cosP + y1 * sinP;
        const double camZ = camDist + y1 * cosP - z1 * sinP;
        const double persp = focal / std::max(0.75, camZ);
        return Proj{QPointF(cx + camX * persp, cy - camY * persp), camZ};
    };

    auto wxForPos = [&](int pIdx) {
        return ((pIdx + 0.5) / double(nP) - 0.5) * worldW;
    };
    auto wyForLayer = [&](int lIdx) {
        return ((lIdx + 0.5) / double(nL) - 0.5) * worldD;
    };
    auto wzForRank = [&](int rIdx) {
        if (maxRank <= 1)
            return 0.25 + worldH * 0.75;
        return 0.14 + (double(maxRank - 1 - rIdx) / double(maxRank - 1)) * worldH;
    };

    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor amberCol = light ? QColor(QStringLiteral("#C97A00")) : QColor(QStringLiteral("#F59E0B"));
    QColor secInk = m_secondary;
    if (light && secInk.lightnessF() > 0.50) secInk = secInk.darker(150);

    // Translucent floor plane at z = 0
    const double hxF = worldW * 0.5;
    const double hyF = worldD * 0.5;
    QPolygonF floorPoly;
    floorPoly << project(-hxF, -hyF, 0.0).pt << project(hxF, -hyF, 0.0).pt
              << project(hxF, hyF, 0.0).pt << project(-hxF, hyF, 0.0).pt;
    p->setPen(QPen(light ? QColor(20, 20, 22, 85) : QColor(242, 242, 245, 52), 1.0));
    p->setBrush(light ? QColor(20, 20, 22, 10) : QColor(255, 255, 255, 11));
    p->drawPolygon(floorPoly);

    // Subtle floor gridlines (X positions & Y layers)
    p->setPen(QPen(light ? QColor(20, 20, 22, 34) : QColor(255, 255, 255, 18), 1.0));
    for (int pIdx = 0; pIdx <= nP; ++pIdx) {
        const double gx = (double(pIdx) / double(nP) - 0.5) * worldW;
        p->drawLine(project(gx, -hyF, 0.0).pt, project(gx, hyF, 0.0).pt);
    }
    const int layerGridStep = std::max(1, nL / 8);
    for (int lIdx = 0; lIdx <= nL; lIdx += layerGridStep) {
        const double gy = (double(lIdx) / double(nL) - 0.5) * worldD;
        p->drawLine(project(-hxF, gy, 0.0).pt, project(hxF, gy, 0.0).pt);
    }
    if (nL % layerGridStep != 0) {
        p->drawLine(project(-hxF, hyF, 0.0).pt, project(hxF, hyF, 0.0).pt);
    }

    // Highlight selected position track on the floor
    {
        const double sx0 = (double(spinePos) / double(nP) - 0.5) * worldW;
        const double sx1 = (double(spinePos + 1) / double(nP) - 0.5) * worldW;
        QPolygonF trackPoly;
        trackPoly << project(sx0, -hyF, 0.002).pt << project(sx1, -hyF, 0.002).pt
                  << project(sx1, hyF, 0.002).pt << project(sx0, hyF, 0.002).pt;
        p->setPen(QPen(amberCol, 1.0));
        p->setBrush(QColor(amberCol.red(), amberCol.green(), amberCol.blue(), 28));
        p->drawPolygon(trackPoly);
    }

    // Back-corner vertical rank elevation axis
    const double backX = (-sinY >= 0.0) ? -hxF : hxF;
    const double backY = (-cosY >= 0.0) ? -hyF : hyF;
    p->setPen(QPen(light ? QColor(20, 20, 22, 90) : QColor(255, 255, 255, 52), 1.0, Qt::DashLine));
    p->drawLine(project(backX, backY, 0.0).pt, project(backX, backY, wzForRank(0) + 0.12).pt);

    QFont axisFont(QStringLiteral("monospace"));
    axisFont.setPixelSize(9);
    p->setFont(axisFont);
    for (int r = 0; r < maxRank; ++r) {
        const QPointF rp = project(backX, backY, wzForRank(r)).pt;
        p->setPen(r == 0 ? amberCol : inkMuted);
        p->drawText(QRectF(rp.x() - 28, rp.y() - 7, 24, 14), Qt::AlignRight | Qt::AlignVCenter,
                    QStringLiteral("#%1").arg(r + 1));
    }

    const double frontYEdge = (-cosY >= 0.0) ? (hyF + 0.14) : (-hyF - 0.14);
    const double frontXEdge = (-sinY >= 0.0) ? (hxF + 0.16) : (-hxF - 0.16);
    const int tokStride = std::max(1, int(std::ceil(double(nP) / 14.0)));
    const QFontMetrics afm(axisFont);
    for (int pIdx = 0; pIdx < nP; ++pIdx) {
        if (pIdx % tokStride != 0 && pIdx != spinePos && pIdx != nP - 1)
            continue;
        const QPointF tp = project(wxForPos(pIdx), frontYEdge, 0.0).pt;
        p->setPen(pIdx == spinePos ? amberCol : inkMuted);
        const QString lbl = afm.elidedText(cleanTokenText(m_promptTokens[pIdx]), Qt::ElideRight, 58);
        p->drawText(QRectF(tp.x() - 30, tp.y() - 7, 60, 14), Qt::AlignCenter, lbl);
    }
    const int layStride = std::max(1, int(std::ceil(double(nL) / 8.0)));
    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        if (lIdx % layStride != 0 && lIdx != m_selLayer && lIdx != nL - 1)
            continue;
        const QPointF lp = project(frontXEdge, wyForLayer(lIdx), 0.0).pt;
        p->setPen(lIdx == m_selLayer ? secInk : inkMuted);
        p->drawText(QRectF(lp.x() - 22, lp.y() - 7, 44, 14), Qt::AlignCenter, m_layerLabels[lIdx]);
    }

    // Collect Z-sorted 3D voxels
    struct VoxelDraw {
        double wx = 0.0, wy = 0.0, wz = 0.0;
        double hx = 0.0, hy = 0.0, hz = 0.0;
        double depth = 0.0;
        QColor color;
        QColor border;
        double alpha = 0.5;
        bool isSpine = false;
        bool isSelected = false;
        int lIdx = 0;
        int pIdx = 0;
        int rIdx = 0;
        QPointF centerPt;
    };

    const double baseHalfX = (worldW / double(nP)) * 0.38;
    const double baseHalfY = (worldD / double(nL)) * 0.38;
    const double baseHalfZ = (worldH / double(std::max(2, maxRank))) * 0.30;

    std::vector<VoxelDraw> voxels;
    voxels.reserve(static_cast<std::size_t>(nL * nP * maxRank));

    struct SpineNode {
        int lIdx = 0;
        int rankIdx = 0;
        double prob = 0.0;
        QPointF pt;
    };
    std::vector<SpineNode> spineNodes;

    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        const double wy = wyForLayer(lIdx);
        for (int pIdx = 0; pIdx < nP; ++pIdx) {
            const Cell *c = cellAt(lIdx, pIdx);
            if (!c || c->topK.empty())
                continue;
            const double wx = wxForPos(pIdx);
            const int kLimit = std::min(maxRank, static_cast<int>(c->topK.size()));
            for (int r = 0; r < kLimit; ++r) {
                const auto &tp = c->topK[static_cast<std::size_t>(r)];
                const double prob = std::clamp(double(tp.prob), 0.0, 1.0);
                const bool isTargetTok = (spineTokenId >= 0 && tp.id == spineTokenId);
                const bool isSpine = isTargetTok && (pIdx == spinePos);
                const bool isSelected = (lIdx == m_selLayer && pIdx == m_selPos && r == 0);

                const double wz = wzForRank(r);
                const Proj cp = project(wx, wy, wz);

                if (isSpine) {
                    spineNodes.push_back(SpineNode{lIdx, r, prob, cp.pt});
                }

                if (prob < 0.02 && r > 0 && !isSpine && !isSelected && !(pinned && isTargetTok))
                    continue;

                const double scale = 0.28 + 0.72 * std::pow(prob, 0.45);
                const double boost = isSpine ? 1.12 : 1.0;

                VoxelDraw vd;
                vd.wx = wx;
                vd.wy = wy;
                vd.wz = wz;
                vd.hx = baseHalfX * scale * boost;
                vd.hy = baseHalfY * scale * boost;
                vd.hz = baseHalfZ * (0.40 + 0.60 * scale) * boost;
                vd.depth = cp.depth;
                vd.centerPt = cp.pt;
                vd.isSpine = isSpine;
                vd.isSelected = isSelected;
                vd.lIdx = lIdx;
                vd.pIdx = pIdx;
                vd.rIdx = r;

                if (isSpine) {
                    vd.color = lerpColor(QColor(QStringLiteral("#F59E0B")),
                                         QColor(QStringLiteral("#FEF08A")),
                                         std::pow(prob, 0.5));
                    vd.border = QColor(QStringLiteral("#FFFBEB"));
                    vd.alpha = 0.94;
                } else if (pinned && isTargetTok) {
                    vd.color = pinnedHeatColor(prob, r + 1);
                    vd.border = QColor(253, 224, 71, 180);
                    vd.alpha = 0.35 + 0.58 * std::pow(prob, 0.5);
                } else if (pinned) {
                    vd.color = QColor(light ? QStringLiteral("#C5C4BC") : QStringLiteral("#23273A"));
                    vd.border = light ? QColor(20, 20, 22, 42) : QColor(255, 255, 255, 24);
                    vd.alpha = 0.09 + 0.16 * prob;
                } else {
                    const QColor baseHeat = probHeatColor(prob, light ? QColor(QStringLiteral("#DDDCD5")) : m_bgColor.lighter(135), m_accent, m_secondary);
                    const double rankFade = 1.0 - 0.12 * double(r);
                    vd.color = QColor::fromRgbF(baseHeat.redF() * rankFade,
                                                baseHeat.greenF() * rankFade,
                                                std::min(1.0, baseHeat.blueF() * (0.94 + 0.06 * rankFade)));
                    vd.border = isSelected ? inkHi
                                           : (light ? QColor(20, 20, 22, r == 0 ? 115 : 50)
                                                    : QColor(255, 255, 255, r == 0 ? 75 : 35));
                    vd.alpha = std::clamp(0.14 + 0.78 * std::pow(prob, 0.55) * (r == 0 ? 1.0 : 0.72),
                                          0.12, 0.92);
                }
                voxels.push_back(vd);
            }
        }
    }

    // Strictly back-to-front painter's sort
    std::sort(voxels.begin(), voxels.end(), [](const VoxelDraw &a, const VoxelDraw &b) {
        return a.depth > b.depth;
    });

    const double xFaceSign = (-sinY * cosP >= 0.0) ? 1.0 : -1.0;
    const double yFaceSign = (-cosY * cosP >= 0.0) ? 1.0 : -1.0;

    m_volHits.reserve(voxels.size());
    for (const auto &v : voxels) {
        m_volHits.push_back(ProjectedHit{v.lIdx, v.pIdx, v.rIdx, v.centerPt, v.depth});

        const double x0 = v.wx - v.hx, x1 = v.wx + v.hx;
        const double y0 = v.wy - v.hy, y1 = v.wy + v.hy;
        const double z0 = v.wz - v.hz, z1 = v.wz + v.hz;

        const double xf = (xFaceSign > 0.0) ? x1 : x0;
        const double yf = (yFaceSign > 0.0) ? y1 : y0;

        QColor topCol = v.color;
        topCol.setAlphaF(v.alpha);
        QColor xSideCol = v.color.darker(132);
        xSideCol.setAlphaF(v.alpha * 0.92);
        QColor ySideCol = v.color.darker(162);
        ySideCol.setAlphaF(v.alpha * 0.88);

        const QPen edgePen(v.border, (v.isSelected || v.isSpine) ? 1.35 : 0.65);

        // Side X face
        QPolygonF fxPoly;
        fxPoly << project(xf, y0, z0).pt << project(xf, y1, z0).pt
               << project(xf, y1, z1).pt << project(xf, y0, z1).pt;
        p->setPen(edgePen);
        p->setBrush(xSideCol);
        p->drawPolygon(fxPoly);

        // Side Y face
        QPolygonF fyPoly;
        fyPoly << project(x0, yf, z0).pt << project(x1, yf, z0).pt
               << project(x1, yf, z1).pt << project(x0, yf, z1).pt;
        p->setBrush(ySideCol);
        p->drawPolygon(fyPoly);

        // Top +Z face
        QPolygonF fzPoly;
        fzPoly << project(x0, y0, z1).pt << project(x1, y0, z1).pt
               << project(x1, y1, z1).pt << project(x0, y1, z1).pt;
        p->setBrush(topCol);
        p->drawPolygon(fzPoly);
    }

    // Glowing golden spine climbing across layers toward Rank #1
    if (spineNodes.size() >= 2) {
        QPainterPath spinePath;
        spinePath.moveTo(spineNodes.front().pt);
        for (std::size_t i = 1; i < spineNodes.size(); ++i) {
            spinePath.lineTo(spineNodes[i].pt);
        }
        p->setBrush(Qt::NoBrush);
        p->setPen(QPen(QColor(251, 191, 36, 72), 7.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->drawPath(spinePath);
        p->setPen(QPen(QColor(QStringLiteral("#F59E0B")), 3.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->drawPath(spinePath);
        p->setPen(QPen(QColor(QStringLiteral("#FEF08A")), 1.4, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->drawPath(spinePath);
    }
    for (std::size_t i = 0; i < spineNodes.size(); ++i) {
        const auto &sn = spineNodes[i];
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(251, 191, 36, 90));
        p->drawEllipse(sn.pt, 6.5, 6.5);
        p->setBrush(QColor(QStringLiteral("#FEF08A")));
        p->setPen(QPen(QColor(QStringLiteral("#92400E")), 1.0));
        p->drawEllipse(sn.pt, 3.4, 3.4);

        const bool isKey = (i == 0 || i + 1 == spineNodes.size() ||
                            (sn.rankIdx == 0 && (i == 0 || spineNodes[i - 1].rankIdx > 0)));
        if (isKey) {
            p->setPen(amberCol);
            p->drawText(QRectF(sn.pt.x() + 6, sn.pt.y() - 12, 72, 14),
                        Qt::AlignLeft | Qt::AlignVCenter,
                        QStringLiteral("%1 #%2").arg(m_layerLabels[sn.lIdx]).arg(sn.rankIdx + 1));
        }
    }

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    QFont headFont = mono;
    headFont.setBold(true);
    p->setFont(headFont);
    p->setPen(inkHi);
    p->drawText(QRectF(14, 6, W - 28, 16), Qt::AlignLeft | Qt::AlignVCenter,
                tr("3D VOLUME · %1L × %2 × TOP-%3").arg(nL).arg(nP).arg(maxRank));

    p->setFont(mono);
    p->setPen(inkMuted);
    p->drawText(QRectF(14, 6, W - 28, 16), Qt::AlignRight | Qt::AlignVCenter,
                tr("Drag orbit · Wheel zoom · Click voxel"));

    if (spineTokenId >= 0) {
        const QString badge = tr("SPINE (%1): \"%2\" @ %3 \"%4\"")
                                  .arg(pinned ? tr("PIN") : tr("NEXT"))
                                  .arg(cleanTokenText(spineTokenLabel))
                                  .arg(spinePos)
                                  .arg(cleanTokenText(m_promptTokens[spinePos]));
        const int bw = p->fontMetrics().horizontalAdvance(badge) + 18;
        const QRectF bRect(14, H - 28, std::min<double>(bw, W - 28), 20);
        p->setPen(QPen(amberCol, 1.0));
        p->setBrush(QColor(20, 20, 22, 236));
        p->drawRect(bRect);
        p->setPen(QColor(QStringLiteral("#FDE68A")));
        p->drawText(bRect.adjusted(8, 0, -8, 0), Qt::AlignVCenter | Qt::AlignLeft, badge);
    }
}

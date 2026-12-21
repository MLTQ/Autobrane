#include "logit_lens_canvas.h"

#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>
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

void LogitLensCanvas::clear() {
    m_layers.clear();
    m_layerLabels.clear();
    m_promptTokens.clear();
    m_grid.clear();
    m_elapsedMs = 0.0;
    m_selLayer = 0;
    m_selPos = 0;
    m_hoverLayer = -1;
    m_hoverPos = -1;
    emit dataChanged();
    emit selectionChanged();
    update();
}

void LogitLensCanvas::setResult(const QVariantMap &result) {
    m_layers.clear();
    m_layerLabels.clear();
    m_promptTokens.clear();
    m_grid.clear();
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
    int l = -1, p = -1;
    if (hitTestGrid(event->position(), l, p)) {
        m_selLayer = l;
        m_selPos = p;
        emit selectionChanged();
        update();
    } else if (hitTestCurves(event->position(), l)) {
        m_selLayer = l;
        emit selectionChanged();
        update();
    }
}

void LogitLensCanvas::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40)
        return;

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), m_bgColor);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    if (!hasData()) {
        p->setPen(QColor(QStringLiteral("#8E9BB8")));
        p->drawText(QRectF(16, 16, W - 32, H - 32), Qt::AlignCenter | Qt::TextWordWrap,
                    tr("LOGIT LENS · Enter a prompt and click RUN LOGIT LENS to inspect\n"
                       "layer × token top-1 probabilities, Top-K distributions, Entropy H(L), and KL-to-Final."));
        return;
    }

    const int nL = static_cast<int>(m_layers.size());
    const int nP = static_cast<int>(m_promptTokens.size());

    const double padL = 48.0;
    const double padR = 14.0;
    const double padT = 22.0;
    const double curveH = std::clamp(H * 0.27, 74.0, 128.0);
    const double tokenLabelH = 22.0;
    const double gap = 14.0;

    m_gridRect = QRectF(padL, padT, std::max(40.0, W - padL - padR),
                        std::max(40.0, H - padT - tokenLabelH - gap - curveH - 12.0));
    m_curveRect = QRectF(padL, m_gridRect.bottom() + tokenLabelH + gap, m_gridRect.width(), curveH);

    // Header strip
    p->setPen(QColor(QStringLiteral("#EEF2FF")));
    QFont headFont = mono;
    headFont.setBold(true);
    p->setFont(headFont);
    p->drawText(QRectF(padL, 3, W - padL - padR, 16), Qt::AlignLeft | Qt::AlignVCenter,
                tr("LOGIT LENS HEATMAP · %1L × %2 TOKENS").arg(nL).arg(nP));
    p->setFont(mono);
    p->setPen(QColor(QStringLiteral("#8E9BB8")));
    p->drawText(QRectF(padL, 3, W - padL - padR, 16), Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("%1 ms · click any cell for Top-K").arg(m_elapsedMs, 0, 'f', 1));

    const double cellW = m_gridRect.width() / nP;
    const double cellH = m_gridRect.height() / nL;

    // Draw Layer x Token heatmap cells
    QFont cellFont = mono;
    cellFont.setPixelSize(cellH >= 16.0 ? 9 : 8);
    p->setFont(cellFont);
    const QFontMetrics fm(cellFont);

    const int rowStride = std::max(1, int(std::ceil(13.0 / std::max(1.0, cellH))));

    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        const int rowFromTop = nL - 1 - lIdx;
        const double y = m_gridRect.top() + rowFromTop * cellH;

        if (lIdx % rowStride == 0 || lIdx == nL - 1 || lIdx == m_selLayer) {
            p->setPen(lIdx == m_selLayer ? m_secondary : QColor(QStringLiteral("#8E9BB8")));
            p->drawText(QRectF(4, y, padL - 8, cellH), Qt::AlignRight | Qt::AlignVCenter,
                        m_layerLabels[lIdx]);
        }

        for (int pIdx = 0; pIdx < nP; ++pIdx) {
            const double x = m_gridRect.left() + pIdx * cellW;
            const QRectF r(x + 0.5, y + 0.5, std::max(1.0, cellW - 1.0), std::max(1.0, cellH - 1.0));
            const Cell *c = cellAt(lIdx, pIdx);
            const double topProb = (c && !c->topK.empty()) ? double(c->topK.front().prob) : 0.0;
            const QColor fill = probHeatColor(topProb, m_bgColor.lighter(120), m_accent, m_secondary);
            p->fillRect(r, fill);

            if (c && !c->topK.empty() && cellW >= 32.0 && cellH >= 13.0) {
                const double lum = 0.2126 * fill.redF() + 0.7152 * fill.greenF() + 0.0722 * fill.blueF();
                p->setPen(lum > 0.48 ? QColor(QStringLiteral("#070912")) : QColor(QStringLiteral("#F8FAFC")));
                const QString txt = fm.elidedText(cleanTokenText(c->topK.front().text), Qt::ElideRight,
                                                  std::max(4, int(cellW) - 4));
                p->drawText(r.adjusted(2, 0, -2, 0), Qt::AlignCenter, txt);
            }
        }
    }

    // Highlight hovered and selected cells
    if (m_hoverLayer >= 0 && m_hoverPos >= 0) {
        const int rowFromTop = nL - 1 - m_hoverLayer;
        const QRectF hr(m_gridRect.left() + m_hoverPos * cellW, m_gridRect.top() + rowFromTop * cellH,
                        cellW, cellH);
        p->setPen(QPen(QColor(255, 255, 255, 165), 1.2));
        p->setBrush(Qt::NoBrush);
        p->drawRect(hr);
    }
    {
        const int rowFromTop = nL - 1 - m_selLayer;
        const QRectF sr(m_gridRect.left() + m_selPos * cellW, m_gridRect.top() + rowFromTop * cellH,
                        cellW, cellH);
        p->setPen(QPen(QColor(QStringLiteral("#FFFFFF")), 2.0));
        p->setBrush(Qt::NoBrush);
        p->drawRect(sr);
    }

    // Prompt token labels below heatmap
    const int colStride = std::max(1, int(std::ceil(34.0 / std::max(1.0, cellW))));
    for (int pIdx = 0; pIdx < nP; ++pIdx) {
        if (pIdx % colStride != 0 && pIdx != m_selPos && pIdx != nP - 1)
            continue;
        const double x = m_gridRect.left() + pIdx * cellW;
        const QRectF trRect(x - 10, m_gridRect.bottom() + 2, std::max(cellW + 20, 32.0), tokenLabelH - 2);
        p->setPen(pIdx == m_selPos ? m_secondary : QColor(QStringLiteral("#8E9BB8")));
        p->drawText(trRect, Qt::AlignHCenter | Qt::AlignTop,
                    fm.elidedText(cleanTokenText(m_promptTokens[pIdx]), Qt::ElideRight, int(trRect.width())));
    }

    // Synchronized Entropy H(L) & KL-to-Final curves across depth for m_selPos
    p->setPen(QPen(QColor(255, 255, 255, 28), 1.0));
    p->setBrush(m_bgColor.lighter(115));
    p->drawRoundedRect(m_curveRect, 4, 4);

    double maxH = 0.5;
    double maxKL = 0.5;
    std::vector<double> entVals(static_cast<std::size_t>(nL), 0.0);
    std::vector<double> klVals(static_cast<std::size_t>(nL), 0.0);
    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        if (const Cell *c = cellAt(lIdx, m_selPos)) {
            entVals[static_cast<std::size_t>(lIdx)] = std::max(0.0, double(c->entropy));
            klVals[static_cast<std::size_t>(lIdx)] = std::max(0.0, double(c->klToFinal));
            maxH = std::max(maxH, entVals[static_cast<std::size_t>(lIdx)]);
            maxKL = std::max(maxKL, klVals[static_cast<std::size_t>(lIdx)]);
        }
    }
    const double yMax = std::max(maxH, maxKL) * 1.12;
    const QRectF plot = m_curveRect.adjusted(8, 20, -8, -14);

    // Subtle horizontal gridlines
    p->setPen(QPen(QColor(255, 255, 255, 18), 1.0, Qt::DotLine));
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

    // Entropy curve (secondary color)
    QPainterPath entPath;
    QPainterPath klPath;
    for (int lIdx = 0; lIdx < nL; ++lIdx) {
        const QPointF pe(xForLayer(lIdx), yForVal(entVals[static_cast<std::size_t>(lIdx)]));
        const QPointF pk(xForLayer(lIdx), yForVal(klVals[static_cast<std::size_t>(lIdx)]));
        if (lIdx == 0) {
            entPath.moveTo(pe);
            klPath.moveTo(pk);
        } else {
            entPath.lineTo(pe);
            klPath.lineTo(pk);
        }
    }
    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(m_secondary, 2.0));
    p->drawPath(entPath);
    p->setPen(QPen(m_accent, 2.0));
    p->drawPath(klPath);

    // Selected layer vertical indicator
    const double selX = xForLayer(m_selLayer);
    p->setPen(QPen(QColor(255, 255, 255, 140), 1.2, Qt::DashLine));
    p->drawLine(QPointF(selX, plot.top()), QPointF(selX, plot.bottom()));

    // Curve header + values at selected cell
    const Cell *sc = cellAt(m_selLayer, m_selPos);
    p->setFont(mono);
    p->setPen(QColor(QStringLiteral("#EEF2FF")));
    p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2, m_curveRect.width() - 16, 16),
                Qt::AlignLeft | Qt::AlignVCenter,
                tr("DEPTH CURVES · pos %1 \"%2\" · %3")
                    .arg(m_selPos)
                    .arg(cleanTokenText(m_promptTokens[m_selPos]))
                    .arg(m_layerLabels[m_selLayer]));

    if (sc) {
        p->setPen(m_secondary);
        const QString hLbl = QStringLiteral("● H(L)=%1").arg(sc->entropy, 0, 'f', 2);
        const QString kLbl = QStringLiteral("  ● KL→Fin=%1").arg(sc->klToFinal, 0, 'f', 2);
        const int klW = p->fontMetrics().horizontalAdvance(kLbl);
        p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2,
                           m_curveRect.width() - 16 - klW, 16),
                    Qt::AlignRight | Qt::AlignVCenter, hLbl);
        p->setPen(m_accent);
        p->drawText(QRectF(m_curveRect.left() + 8, m_curveRect.top() + 2,
                           m_curveRect.width() - 16, 16),
                    Qt::AlignRight | Qt::AlignVCenter, kLbl);
    }

    // Axis ticks at bottom of curve box
    p->setPen(QColor(QStringLiteral("#8E9BB8")));
    p->drawText(QRectF(plot.left(), plot.bottom() + 1, 52, 12), Qt::AlignLeft, m_layerLabels.first());
    p->drawText(QRectF(plot.right() - 52, plot.bottom() + 1, 52, 12), Qt::AlignRight, m_layerLabels.last());
}

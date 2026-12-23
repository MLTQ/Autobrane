#include "jacobian_lens_canvas.h"

#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>

namespace {

QString cleanTok(QString t) {
    t.replace(QLatin1Char('\n'), QStringLiteral("↵"));
    t.replace(QLatin1Char('\r'), QString());
    t.replace(QLatin1Char('\t'), QStringLiteral("⇥"));
    return t.isEmpty() ? QStringLiteral("∅") : t;
}

}  // namespace

JacobianLensCanvas::JacobianLensCanvas(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAcceptHoverEvents(true);
    setAntialiasing(true);
}

void JacobianLensCanvas::setAccentColor(const QColor &c) {
    if (m_accent == c)
        return;
    m_accent = c;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setSecondaryColor(const QColor &c) {
    if (m_secondary == c)
        return;
    m_secondary = c;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setBgColor(const QColor &c) {
    if (m_bgColor == c)
        return;
    m_bgColor = c;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setDisplayMode(const QString &mode) {
    if (m_displayMode == mode)
        return;
    m_displayMode = mode;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setSelectedModeIdx(int idx) {
    if (m_modes.empty())
        return;
    const int clamped = std::clamp(idx, 0, static_cast<int>(m_modes.size()) - 1);
    if (clamped == m_selectedModeIdx)
        return;
    m_selectedModeIdx = clamped;
    emit selectionChanged();
    update();
}

QVariantMap JacobianLensCanvas::selectedMode() const {
    if (m_selectedModeIdx < 0 || m_selectedModeIdx >= m_modesVariant.size())
        return {};
    return m_modesVariant[m_selectedModeIdx].toMap();
}

void JacobianLensCanvas::clear() {
    m_hasData = false;
    m_modes.clear();
    m_modesVariant.clear();
    m_barHitRects.clear();
    m_causalDim = 0;
    m_hoverRow = -1;
    m_hoverCol = -1;
    m_tokenTexts.clear();
    m_causalMatrix.clear();
    m_rTop.clear();
    m_sTop.clear();
    m_selectedModeIdx = 0;
    emit dataChanged();
    emit selectionChanged();
    update();
}

void JacobianLensCanvas::setResult(const QVariantMap &result) {
    m_hasData = true;
    m_srcLayer = result.value(QStringLiteral("src_layer")).toInt();
    m_dstLayer = result.value(QStringLiteral("dst_layer")).toInt();
    m_rankMe = result.value(QStringLiteral("rank_me")).toDouble();
    m_frobeniusEst = result.value(QStringLiteral("frobenius_est")).toDouble();
    m_maxContraction = result.value(QStringLiteral("max_contraction")).toDouble();
    m_elapsedMs = result.value(QStringLiteral("elapsed_ms")).toDouble();

    m_modes.clear();
    m_modesVariant = result.value(QStringLiteral("modes")).toList();
    for (const QVariant &mv : m_modesVariant) {
        const QVariantMap mm = mv.toMap();
        ModeInfo mi;
        mi.index = mm.value(QStringLiteral("index")).toInt();
        mi.sigma = mm.value(QStringLiteral("sigma")).toDouble();
        mi.lyapunov = mm.value(QStringLiteral("lyapunov")).toDouble();
        mi.inputVocab = mm.value(QStringLiteral("input_vocab")).toList();
        mi.outputVocab = mm.value(QStringLiteral("output_vocab")).toList();
        m_modes.push_back(std::move(mi));
    }
    m_selectedModeIdx = 0;

    m_causalDim = result.value(QStringLiteral("causal_dim")).toInt();
    m_hoverRow = -1;
    m_hoverCol = -1;
    m_tokenTexts.clear();
    for (const QVariant &tv : result.value(QStringLiteral("token_texts")).toList())
        m_tokenTexts.append(tv.toString());
    m_causalMatrix.clear();
    for (const QVariant &cv : result.value(QStringLiteral("causal_matrix")).toList())
        m_causalMatrix.push_back(static_cast<float>(cv.toDouble()));

    m_hasRsPack = result.value(QStringLiteral("has_rs_pack")).toBool();
    m_vocabSkew = result.value(QStringLiteral("vocab_skew")).toDouble();
    m_depthBand = result.value(QStringLiteral("depth_band")).toString();
    m_rTop.clear();
    for (const QVariant &rv : result.value(QStringLiteral("r_lens_top")).toList()) {
        const QVariantMap rm = rv.toMap();
        m_rTop.push_back({rm.value(QStringLiteral("text")).toString(),
                          rm.value(QStringLiteral("prob")).toDouble(),
                          rm.value(QStringLiteral("logit")).toDouble()});
    }
    m_sTop.clear();
    for (const QVariant &sv : result.value(QStringLiteral("s_lens_top")).toList()) {
        const QVariantMap sm = sv.toMap();
        m_sTop.push_back({sm.value(QStringLiteral("text")).toString(),
                          sm.value(QStringLiteral("prob")).toDouble(),
                          sm.value(QStringLiteral("logit")).toDouble()});
    }

    // Automatically focus the view matching whichever payload was populated.
    if (m_causalDim > 0 && !m_causalMatrix.empty() && m_modes.empty())
        m_displayMode = QStringLiteral("token_causal");
    else if (m_hasRsPack && (!m_rTop.empty() || !m_sTop.empty()) && m_modes.empty())
        m_displayMode = QStringLiteral("rs_lens");

    emit dataChanged();
    emit selectionChanged();
    emit styleChanged();
    update();
}

void JacobianLensCanvas::hoverMoveEvent(QHoverEvent *event) {
    if (m_displayMode == QLatin1String("token_causal") && m_causalDim > 0 &&
        m_causalGridRect.contains(event->position())) {
        const double fx = (event->position().x() - m_causalGridRect.left()) /
                          std::max(1.0, m_causalGridRect.width());
        const double fy = (event->position().y() - m_causalGridRect.top()) /
                          std::max(1.0, m_causalGridRect.height());
        const int col = std::clamp(int(fx * m_causalDim), 0, m_causalDim - 1);
        const int row = std::clamp(int(fy * m_causalDim), 0, m_causalDim - 1);
        if (row != m_hoverRow || col != m_hoverCol) {
            m_hoverRow = row;
            m_hoverCol = col;
            update();
        }
    } else if (m_hoverRow != -1 || m_hoverCol != -1) {
        m_hoverRow = -1;
        m_hoverCol = -1;
        update();
    }
}

void JacobianLensCanvas::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoverRow != -1 || m_hoverCol != -1) {
        m_hoverRow = -1;
        m_hoverCol = -1;
        update();
    }
}

void JacobianLensCanvas::mousePressEvent(QMouseEvent *event) {
    if (m_displayMode == QLatin1String("spectrum")) {
        for (int i = 0; i < static_cast<int>(m_barHitRects.size()); ++i) {
            if (m_barHitRects[static_cast<std::size_t>(i)].contains(event->position())) {
                setSelectedModeIdx(i);
                return;
            }
        }
    }
}

void JacobianLensCanvas::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40)
        return;

    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), m_bgColor);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    if (!m_hasData) {
        p->setPen(inkMuted);
        p->drawText(QRectF(16, 16, W - 32, H - 32), Qt::AlignCenter | Qt::TextWordWrap,
                    tr("JACOBIAN · Select layers and mode, then run for singular values, Lyapunov exponents, and causal flow."));
        return;
    }

    if (m_displayMode == QLatin1String("token_causal"))
        paintTokenCausal(p, W, H);
    else if (m_displayMode == QLatin1String("rs_lens"))
        paintRSLens(p, W, H);
    else
        paintSpectrum(p, W, H);
}

void JacobianLensCanvas::paintSpectrum(QPainter *p, double W, double H) {
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor boxBg = light ? QColor(QStringLiteral("#E8E7E1")) : QColor(QStringLiteral("#09090C"));
    const QColor boxBorder = light ? QColor(QStringLiteral("#B0AFA7")) : QColor(QStringLiteral("#26262E"));
    const QColor amberCol = light ? QColor(QStringLiteral("#C97A00")) : QColor(QStringLiteral("#F59E0B"));
    QColor secInk = m_secondary;
    if (light && secInk.lightnessF() > 0.50) secInk = secInk.darker(150);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    const double padL = 48.0;
    const double padR = 16.0;
    const double padT = 26.0;
    const double lyapH = std::clamp(H * 0.30, 68.0, 118.0);
    const double gap = 18.0;
    const QRectF specRect(padL, padT, std::max(40.0, W - padL - padR),
                          std::max(40.0, H - padT - gap - lyapH - 18.0));
    const QRectF lyapRect(padL, specRect.bottom() + gap, specRect.width(), lyapH);

    QFont bold = mono;
    bold.setBold(true);
    p->setFont(bold);
    p->setPen(inkHi);
    p->drawText(QRectF(padL, 4, W - padL - padR, 18), Qt::AlignLeft | Qt::AlignVCenter,
                tr("SPECTRUM · L%1 → L%2").arg(m_srcLayer).arg(m_dstLayer));
    p->setFont(mono);
    p->setPen(secInk);
    p->drawText(QRectF(padL, 4, W - padL - padR, 18), Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("RankMe %1 · ‖J‖F %2 · %3 ms")
                    .arg(m_rankMe, 0, 'f', 2)
                    .arg(m_frobeniusEst, 0, 'f', 2)
                    .arg(m_elapsedMs, 0, 'f', 1));

    m_barHitRects.clear();
    if (m_modes.empty()) {
        p->setPen(inkMuted);
        p->drawText(specRect, Qt::AlignCenter, tr("No singular modes returned"));
        return;
    }

    p->setPen(QPen(boxBorder, 1.0));
    p->setBrush(boxBg);
    p->drawRect(specRect);
    p->drawRect(lyapRect);

    double maxSigma = 1.35;
    double maxAbsLyap = 0.15;
    for (const auto &m : m_modes) {
        maxSigma = std::max(maxSigma, m.sigma * 1.14);
        maxAbsLyap = std::max(maxAbsLyap, std::abs(m.lyapunov) * 1.25);
    }

    const QRectF plotS = specRect.adjusted(10, 14, -10, -18);
    const int N = static_cast<int>(m_modes.size());
    const double slotW = plotS.width() / std::max(1, N);
    const double barW = std::clamp(slotW * 0.62, 10.0, 44.0);

    const double yOne = plotS.bottom() - (1.0 / maxSigma) * plotS.height();
    p->setPen(QPen(amberCol, 1.4, Qt::DashLine));
    p->drawLine(QPointF(plotS.left(), yOne), QPointF(plotS.right(), yOne));
    p->setPen(amberCol);
    p->drawText(QRectF(4, yOne - 7, padL - 8, 14), Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("σ=1.0"));
    p->drawText(QRectF(plotS.right() - 120, yOne - 14, 118, 13), Qt::AlignRight,
                tr("σ=1 BOUNDARY"));

    QPainterPath specCurve;
    for (int i = 0; i < N; ++i) {
        const auto &m = m_modes[static_cast<std::size_t>(i)];
        const double cx = plotS.left() + (i + 0.5) * slotW;
        const double hBar = std::clamp(m.sigma / maxSigma, 0.0, 1.0) * plotS.height();
        const QRectF br(cx - barW * 0.5, plotS.bottom() - hBar, barW, hBar);
        m_barHitRects.push_back(QRectF(cx - slotW * 0.5, specRect.top(), slotW, specRect.height()));

        const bool expansive = m.sigma > 1.0;
        QColor fill = expansive ? amberCol : m_accent;

        p->setPen(i == m_selectedModeIdx ? QPen(inkHi, 1.6) : QPen(fill, 1.0));
        p->setBrush(QColor(fill.red(), fill.green(), fill.blue(), i == m_selectedModeIdx ? 235 : 175));
        p->drawRect(br);

        p->setPen(inkHi);
        p->drawText(QRectF(cx - slotW * 0.5, br.top() - 14, slotW, 13), Qt::AlignCenter,
                    QString::number(m.sigma, 'f', 2));
        p->setPen(i == m_selectedModeIdx ? secInk : inkMuted);
        p->drawText(QRectF(cx - slotW * 0.5, plotS.bottom() + 2, slotW, 14), Qt::AlignCenter,
                    QStringLiteral("σ%1").arg(m.index + 1));

        const QPointF pt(cx, br.top());
        if (i == 0)
            specCurve.moveTo(pt);
        else
            specCurve.lineTo(pt);
    }
    p->setBrush(Qt::NoBrush);
    p->setPen(QPen(inkHi, 1.4));
    p->drawPath(specCurve);

    const QRectF plotL = lyapRect.adjusted(10, 18, -10, -10);
    p->setPen(inkHi);
    p->drawText(QRectF(lyapRect.left() + 8, lyapRect.top() + 2, lyapRect.width() - 16, 14),
                Qt::AlignLeft | Qt::AlignVCenter,
                tr("LYAPUNOV λ_i = ln(σ_i) / ΔL"));

    const double yZero = plotL.center().y();
    p->setPen(QPen(boxBorder, 1.0, Qt::DashLine));
    p->drawLine(QPointF(plotL.left(), yZero), QPointF(plotL.right(), yZero));
    p->setPen(inkMuted);
    p->drawText(QRectF(4, yZero - 7, padL - 8, 14), Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("λ=0"));

    QPainterPath lyapPath;
    for (int i = 0; i < N; ++i) {
        const auto &m = m_modes[static_cast<std::size_t>(i)];
        const double cx = plotL.left() + (i + 0.5) * (plotL.width() / std::max(1, N));
        const double ny = std::clamp(m.lyapunov / maxAbsLyap, -1.0, 1.0);
        const double py = yZero - ny * (plotL.height() * 0.45);
        const QPointF pt(cx, py);
        if (i == 0)
            lyapPath.moveTo(pt);
        else
            lyapPath.lineTo(pt);
    }
    p->setPen(QPen(secInk, 1.8));
    p->drawPath(lyapPath);
    for (int i = 0; i < N; ++i) {
        const auto &m = m_modes[static_cast<std::size_t>(i)];
        const double cx = plotL.left() + (i + 0.5) * (plotL.width() / std::max(1, N));
        const double ny = std::clamp(m.lyapunov / maxAbsLyap, -1.0, 1.0);
        const double py = yZero - ny * (plotL.height() * 0.45);
        p->setPen(Qt::NoPen);
        p->setBrush(m.lyapunov > 0.0 ? amberCol : m_accent);
        const double r = (i == m_selectedModeIdx) ? 4.0 : 3.0;
        p->drawRect(QRectF(cx - r, py - r, r * 2.0, r * 2.0));
    }
}

void JacobianLensCanvas::paintTokenCausal(QPainter *p, double W, double H) {
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor acausalBg = light ? QColor(QStringLiteral("#D3D2CA")) : QColor(QStringLiteral("#0B0B0F"));
    const QColor cellBase = light ? QColor(QStringLiteral("#E4E3DD")) : QColor(QStringLiteral("#09090D"));
    QColor secInk = m_secondary;
    if (light && secInk.lightnessF() > 0.50) secInk = secInk.darker(150);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    const double padL = 74.0;
    const double padT = 26.0;
    const double padR = 16.0;
    const double padB = 30.0;
    m_causalGridRect = QRectF(padL, padT, std::max(40.0, W - padL - padR),
                              std::max(40.0, H - padT - padB));

    p->setPen(inkHi);
    p->drawText(QRectF(padL, 4, W - padL - padR, 18), Qt::AlignLeft | Qt::AlignVCenter,
                tr("CAUSAL JACOBIAN · ‖∂h(L%1,t_dst) / ∂h(L%2,t_src)‖₂")
                    .arg(m_dstLayer)
                    .arg(m_srcLayer));

    if (m_causalDim <= 0 || static_cast<int>(m_causalMatrix.size()) < m_causalDim * m_causalDim) {
        p->setPen(inkMuted);
        p->drawText(m_causalGridRect, Qt::AlignCenter,
                    tr("Select Token Causal mode and run to compute causal flow."));
        return;
    }

    float maxVal = 1e-6f;
    for (float v : m_causalMatrix)
        maxVal = std::max(maxVal, v);

    const double cw = m_causalGridRect.width() / m_causalDim;
    const double ch = m_causalGridRect.height() / m_causalDim;
    const QFontMetrics fm(mono);

    for (int r = 0; r < m_causalDim; ++r) {
        const double y = m_causalGridRect.top() + r * ch;
        const QString rLbl = (r < m_tokenTexts.size()) ? cleanTok(m_tokenTexts[r]) : QString::number(r);
        p->setPen(r == m_hoverRow ? secInk : inkMuted);
        p->drawText(QRectF(4, y, padL - 8, ch), Qt::AlignRight | Qt::AlignVCenter,
                    fm.elidedText(rLbl, Qt::ElideRight, int(padL - 10)));

        for (int c = 0; c < m_causalDim; ++c) {
            const double x = m_causalGridRect.left() + c * cw;
            const QRectF cr(x + 0.5, y + 0.5, std::max(1.0, cw - 1.0), std::max(1.0, ch - 1.0));
            if (c > r) {
                p->fillRect(cr, acausalBg);
                continue;
            }
            const float val = m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + c];
            const double t = std::clamp(std::pow(double(val) / double(maxVal), 0.55), 0.0, 1.0);
            const QColor col = QColor::fromRgbF(
                cellBase.redF() + (m_accent.redF() - cellBase.redF()) * t,
                cellBase.greenF() + (m_accent.greenF() - cellBase.greenF()) * t,
                cellBase.blueF() + (m_accent.blueF() - cellBase.blueF()) * t);
            p->fillRect(cr, col);
        }
    }

    for (int c = 0; c < m_causalDim; ++c) {
        const double x = m_causalGridRect.left() + c * cw;
        const QString cLbl = (c < m_tokenTexts.size()) ? cleanTok(m_tokenTexts[c]) : QString::number(c);
        p->setPen(c == m_hoverCol ? secInk : inkMuted);
        p->drawText(QRectF(x - 6, m_causalGridRect.bottom() + 3, std::max(cw + 12, 26.0), 18),
                    Qt::AlignHCenter | Qt::AlignTop, fm.elidedText(cLbl, Qt::ElideRight, int(std::max(cw + 10, 26.0))));
    }

    if (m_hoverRow >= 0 && m_hoverRow < m_causalDim && m_hoverCol >= 0 &&
        m_hoverCol <= m_hoverRow) {
        const std::size_t idx = static_cast<std::size_t>(m_hoverRow) * m_causalDim + m_hoverCol;
        if (idx < m_causalMatrix.size()) {
            const float val = m_causalMatrix[idx];
            const QString srcT = m_hoverCol < m_tokenTexts.size() ? cleanTok(m_tokenTexts[m_hoverCol]) : QString::number(m_hoverCol);
            const QString dstT = m_hoverRow < m_tokenTexts.size() ? cleanTok(m_tokenTexts[m_hoverRow]) : QString::number(m_hoverRow);
            p->setPen(inkHi);
            p->drawText(QRectF(padL, 4, W - padL - padR, 18), Qt::AlignRight | Qt::AlignVCenter,
                        QStringLiteral("\"%1\" → \"%2\" : %3").arg(srcT, dstT).arg(val, 0, 'f', 3));
        }
    }
}

void JacobianLensCanvas::paintRSLens(QPainter *p, double W, double H) {
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor(QStringLiteral("#141416")) : QColor(QStringLiteral("#F2F2F5"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#5C5B54")) : QColor(QStringLiteral("#8E8E98"));
    const QColor boxBg = light ? QColor(QStringLiteral("#E8E7E1")) : QColor(QStringLiteral("#09090C"));
    const QColor boxBorder = light ? QColor(QStringLiteral("#B0AFA7")) : QColor(QStringLiteral("#26262E"));

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    p->setFont(mono);

    const double pad = 14.0;
    p->setPen(inkHi);
    p->drawText(QRectF(pad, 6, W - 2 * pad, 18), Qt::AlignLeft | Qt::AlignVCenter,
                tr("R-LENS vs S-LENS · %1 · Skew %2")
                    .arg(m_depthBand.isEmpty() ? QStringLiteral("—") : m_depthBand)
                    .arg(m_vocabSkew, 0, 'f', 3));

    if (m_rTop.empty() && m_sTop.empty()) {
        p->setPen(inkMuted);
        p->drawText(QRectF(pad, 32, W - 2 * pad, H - 40), Qt::AlignCenter | Qt::TextWordWrap,
                    tr("No R/S-Lens transport pack data returned."));
        return;
    }

    auto drawColumn = [&](const QRectF &box, const QString &title, const std::vector<TokItem> &items,
                          const QColor &barColor) {
        QColor bCol = barColor;
        if (light && bCol.lightnessF() > 0.52) bCol = bCol.darker(145);
        p->setPen(QPen(boxBorder, 1.0));
        p->setBrush(boxBg);
        p->drawRect(box);
        p->setPen(bCol);
        p->drawText(box.adjusted(10, 6, -10, 0), Qt::AlignLeft | Qt::AlignTop, title);

        const int N = std::min(10, static_cast<int>(items.size()));
        if (N <= 0)
            return;
        const double topY = box.top() + 26.0;
        const double rowH = std::min(24.0, (box.height() - 34.0) / N);
        double maxP = 0.01;
        for (int i = 0; i < N; ++i)
            maxP = std::max(maxP, items[static_cast<std::size_t>(i)].prob);

        for (int i = 0; i < N; ++i) {
            const auto &it = items[static_cast<std::size_t>(i)];
            const double y = topY + i * rowH;
            const double barMaxW = std::max(20.0, box.width() - 135.0);
            const double bw = std::clamp(it.prob / maxP, 0.0, 1.0) * barMaxW;
            p->setPen(Qt::NoPen);
            p->setBrush(QColor(bCol.red(), bCol.green(), bCol.blue(), 175));
            p->drawRect(QRectF(box.left() + 86, y + 3, bw, std::max(6.0, rowH - 6)));

            p->setPen(inkHi);
            p->drawText(QRectF(box.left() + 8, y, 74, rowH), Qt::AlignLeft | Qt::AlignVCenter,
                        p->fontMetrics().elidedText(cleanTok(it.text), Qt::ElideRight, 72));
            p->setPen(inkMuted);
            p->drawText(QRectF(box.right() - 46, y, 40, rowH), Qt::AlignRight | Qt::AlignVCenter,
                        QStringLiteral("%1%").arg(it.prob * 100.0, 0, 'f', 1));
        }
    };

    const double colW = (W - pad * 3.0) * 0.5;
    drawColumn(QRectF(pad, 30, colW, H - 44), tr("R-LENS (J_L · x)"), m_rTop, m_accent);
    drawColumn(QRectF(pad * 2.0 + colW, 30, colW, H - 44), tr("S-LENS (K_L^T · x)"),
               m_sTop, m_secondary);
}

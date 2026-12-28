#include "jacobian_lens_canvas.h"

#include <QFont>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {

QString cleanTok(QString t) {
    t.replace(QLatin1Char('\n'), QStringLiteral("↵"));
    t.replace(QLatin1Char('\r'), QString());
    t.replace(QLatin1Char('\t'), QStringLiteral("⇥"));
    t.replace(QLatin1Char(' '), QStringLiteral("_"));
    return t.isEmpty() ? QStringLiteral("∅") : t;
}

QColor lerpColor(const QColor &a, const QColor &b, double u) {
    const double t = std::clamp(u, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t);
}

QColor blendOver(const QColor &bg, const QColor &fg, double alpha) {
    const double a = std::clamp(alpha, 0.0, 1.0);
    return QColor::fromRgbF(bg.redF() * (1.0 - a) + fg.redF() * a,
                            bg.greenF() * (1.0 - a) + fg.greenF() * a,
                            bg.blueF() * (1.0 - a) + fg.blueF() * a);
}

QColor causalHeatColor(double t, bool light, const QColor &accent, const QColor &secondary) {
    const double u = std::clamp(t, 0.0, 1.0);
    if (light) {
        const QColor c0(QStringLiteral("#EAE9E2"));
        const QColor c1(QStringLiteral("#C4B5FD"));
        const QColor c2 = accent;
        const QColor c3(QStringLiteral("#D97706"));
        if (u < 0.38) return lerpColor(c0, c1, u / 0.38);
        if (u < 0.78) return lerpColor(c1, c2, (u - 0.38) / 0.40);
        return lerpColor(c2, c3, (u - 0.78) / 0.22);
    }
    const QColor c0(QStringLiteral("#0E1420"));
    const QColor c1(QStringLiteral("#1D4E89"));
    const QColor c2 = lerpColor(accent, secondary, 0.45);
    const QColor c3(QStringLiteral("#F59E0B"));
    if (u < 0.40) return lerpColor(c0, c1, u / 0.40);
    if (u < 0.80) return lerpColor(c1, c2, (u - 0.40) / 0.40);
    return lerpColor(c2, c3, (u - 0.80) / 0.20);
}

// Lens-authentic steel-blue probability fill (matches ~/Code/Lens Screenshot 1)
QColor gridProbColor(double prob, bool light) {
    const double a = std::clamp(std::sqrt(std::clamp(prob, 0.0, 1.0)) * (light ? 0.58 : 0.64), 0.0, 0.78);
    if (light) {
        return blendOver(QColor(QStringLiteral("#F5F4EE")), QColor(QStringLiteral("#1D6FD6")), a);
    }
    return blendOver(QColor(QStringLiteral("#16171A")), QColor(QStringLiteral("#3B8AE6")), a);
}

// Lens-authentic warm orange-amber log-rank heatmap for pinned tokens
QColor gridRankColor(int rank, bool light) {
    if (rank <= 0)
        return light ? QColor(QStringLiteral("#F5F4EE")) : QColor(QStringLiteral("#16171A"));
    // rank 1 -> 1.0, rank 10 -> 0.75, rank 100 -> 0.5, rank 1000 -> 0.25, rank >=10000 -> 0
    const double a = std::clamp(1.0 - std::log10(double(rank)) / 4.0, 0.0, 1.0) * (light ? 0.82 : 0.86);
    if (light) {
        return blendOver(QColor(QStringLiteral("#F5F4EE")), QColor(QStringLiteral("#EA6A12")), a);
    }
    return blendOver(QColor(QStringLiteral("#16171A")), QColor(QStringLiteral("#F48024")), a);
}

QColor sourceArcColor(int idx) {
    static const QColor kPalette[] = {
        QColor(QStringLiteral("#F59E0B")),
        QColor(QStringLiteral("#38BDF8")),
        QColor(QStringLiteral("#C084FC")),
        QColor(QStringLiteral("#34D399")),
        QColor(QStringLiteral("#FB7185")),
        QColor(QStringLiteral("#FACC15")),
    };
    return kPalette[std::abs(idx) % 6];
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

void JacobianLensCanvas::setShowArcs(bool show) {
    if (m_showArcs == show)
        return;
    m_showArcs = show;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setArcThresholdPct(double pct) {
    const double clamped = std::clamp(pct, 0.0, 100.0);
    if (std::abs(m_arcThresholdPct - clamped) < 1e-6)
        return;
    m_arcThresholdPct = clamped;
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setCausalShareMode(bool shareMode) {
    if (m_causalShareMode == shareMode)
        return;
    m_causalShareMode = shareMode;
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

void JacobianLensCanvas::selectCausalCell(int row, int col) {
    if (m_causalDim <= 0)
        return;
    const int r = std::clamp(row, 0, m_causalDim - 1);
    const int c = std::clamp(col, 0, r);
    if (r == m_selRow && c == m_selCol)
        return;
    m_selRow = r;
    m_selCol = c;
    emit causalSelectionChanged();
    update();
}

void JacobianLensCanvas::clearCausalSelection() {
    if (m_selRow == -1 && m_selCol == -1)
        return;
    m_selRow = -1;
    m_selCol = -1;
    emit causalSelectionChanged();
    update();
}

QVariantMap JacobianLensCanvas::causalBreakdown() const {
    QVariantMap out;
    if (m_causalDim <= 0 || static_cast<int>(m_causalMatrix.size()) < m_causalDim * m_causalDim)
        return out;

    const int dst = (m_selRow >= 0 && m_selRow < m_causalDim) ? m_selRow : (m_causalDim - 1);
    const int src = (m_selCol >= 0 && m_selCol <= dst) ? m_selCol : dst;

    auto tokAt = [&](int idx) -> QString {
        return (idx >= 0 && idx < m_tokenTexts.size()) ? cleanTok(m_tokenTexts[idx])
                                                       : QString::number(idx);
    };

    double rowTotal = 0.0;
    for (int c = 0; c <= dst; ++c) {
        const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(dst) * m_causalDim + c]));
        rowTotal += v;
    }
    const double selfVal = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(dst) * m_causalDim + dst]));
    const double cellVal = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(dst) * m_causalDim + src]));
    const double invRow = rowTotal > 1e-12 ? (100.0 / rowTotal) : 0.0;

    out.insert(QStringLiteral("dstPos"), dst);
    out.insert(QStringLiteral("dstText"), tokAt(dst));
    out.insert(QStringLiteral("srcPos"), src);
    out.insert(QStringLiteral("srcText"), tokAt(src));
    out.insert(QStringLiteral("cellValue"), cellVal);
    out.insert(QStringLiteral("cellSharePct"), cellVal * invRow);
    out.insert(QStringLiteral("rowTotal"), rowTotal);
    out.insert(QStringLiteral("selfSharePct"), selfVal * invRow);
    out.insert(QStringLiteral("crossSharePct"), std::max(0.0, (rowTotal - selfVal) * invRow));

    struct Entry {
        int pos;
        double val;
        double sharePct;
        bool isSelf;
    };
    std::vector<Entry> inc;
    inc.reserve(static_cast<std::size_t>(dst + 1));
    for (int c = 0; c <= dst; ++c) {
        const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(dst) * m_causalDim + c]));
        inc.push_back({c, v, v * invRow, c == dst});
    }
    std::sort(inc.begin(), inc.end(), [](const Entry &a, const Entry &b) {
        return a.val > b.val;
    });
    QVariantList incList;
    for (const auto &e : inc) {
        QVariantMap m;
        m.insert(QStringLiteral("pos"), e.pos);
        m.insert(QStringLiteral("text"), tokAt(e.pos));
        m.insert(QStringLiteral("value"), e.val);
        m.insert(QStringLiteral("sharePct"), e.sharePct);
        m.insert(QStringLiteral("isSelf"), e.isSelf);
        incList.push_back(std::move(m));
    }
    out.insert(QStringLiteral("incoming"), std::move(incList));

    double colTotal = 0.0;
    for (int r = src; r < m_causalDim; ++r) {
        colTotal += std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + src]));
    }
    const double invCol = colTotal > 1e-12 ? (100.0 / colTotal) : 0.0;
    std::vector<Entry> outE;
    outE.reserve(static_cast<std::size_t>(m_causalDim - src));
    for (int r = src; r < m_causalDim; ++r) {
        const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + src]));
        outE.push_back({r, v, v * invCol, r == src});
    }
    std::sort(outE.begin(), outE.end(), [](const Entry &a, const Entry &b) {
        return a.val > b.val;
    });
    QVariantList outList;
    for (const auto &e : outE) {
        QVariantMap m;
        m.insert(QStringLiteral("pos"), e.pos);
        m.insert(QStringLiteral("text"), tokAt(e.pos));
        m.insert(QStringLiteral("value"), e.val);
        m.insert(QStringLiteral("sharePct"), e.sharePct);
        m.insert(QStringLiteral("isSelf"), e.isSelf);
        outList.push_back(std::move(m));
    }
    out.insert(QStringLiteral("outgoing"), std::move(outList));
    return out;
}

QVariantList JacobianLensCanvas::rLensTop() const {
    QVariantList out;
    for (const auto &it : m_rTop) {
        QVariantMap m;
        m.insert(QStringLiteral("text"), it.text);
        m.insert(QStringLiteral("prob"), it.prob);
        m.insert(QStringLiteral("logit"), it.logit);
        out.push_back(std::move(m));
    }
    return out;
}

QVariantList JacobianLensCanvas::sLensTop() const {
    QVariantList out;
    for (const auto &it : m_sTop) {
        QVariantMap m;
        m.insert(QStringLiteral("text"), it.text);
        m.insert(QStringLiteral("prob"), it.prob);
        m.insert(QStringLiteral("logit"), it.logit);
        out.push_back(std::move(m));
    }
    return out;
}

const JacobianLensCanvas::GridCell *JacobianLensCanvas::gridCellAt(int layerIdx, int posIdx) const {
    const int nL = static_cast<int>(m_gridLayers.size());
    const int nP = m_gridTokens.size();
    if (layerIdx < 0 || layerIdx >= nL || posIdx < 0 || posIdx >= nP)
        return nullptr;
    const std::size_t idx = static_cast<std::size_t>(layerIdx) * nP + posIdx;
    if (idx >= m_gridCells.size())
        return nullptr;
    return &m_gridCells[idx];
}

QVariantMap JacobianLensCanvas::selectedGridCell() const {
    QVariantMap out;
    const GridCell *c = gridCellAt(m_gridSelLayer, m_gridSelPos);
    if (!c)
        return out;
    const bool isOut = (m_gridSelLayer == static_cast<int>(m_gridLayers.size()) - 1);
    out.insert(QStringLiteral("layerIdx"), m_gridSelLayer);
    out.insert(QStringLiteral("layer"), c->layer);
    out.insert(QStringLiteral("isOutput"), isOut);
    out.insert(QStringLiteral("layerLabel"),
               (m_gridSelLayer < m_gridLayerLabels.size())
                   ? m_gridLayerLabels[m_gridSelLayer]
                   : QStringLiteral("L%1").arg(c->layer));
    out.insert(QStringLiteral("depthBand"),
               (m_gridSelLayer < m_gridDepthBands.size()) ? m_gridDepthBands[m_gridSelLayer] : QString());
    out.insert(QStringLiteral("pos"), m_gridSelPos);
    out.insert(QStringLiteral("token"),
               (m_gridSelPos < m_gridTokens.size()) ? cleanTok(m_gridTokens[m_gridSelPos]) : QString());
    out.insert(QStringLiteral("rawToken"),
               (m_gridSelPos < m_gridTokens.size()) ? m_gridTokens[m_gridSelPos] : QString());
    out.insert(QStringLiteral("isGenerated"), m_gridSelPos >= m_gridNPrompt);
    out.insert(QStringLiteral("entropy"), double(c->entropy));

    QVariantList tk;
    for (const auto &t : c->topK) {
        QVariantMap tm;
        tm.insert(QStringLiteral("id"), t.id);
        tm.insert(QStringLiteral("text"), cleanTok(t.text));
        tm.insert(QStringLiteral("rawText"), t.text);
        tm.insert(QStringLiteral("prob"), t.prob);
        tm.insert(QStringLiteral("logit"), t.logit);
        tk.append(std::move(tm));
    }
    out.insert(QStringLiteral("topK"), std::move(tk));
    return out;
}

QVariantList JacobianLensCanvas::selectedGridColumn() const {
    QVariantList rows;
    const int nL = static_cast<int>(m_gridLayers.size());
    if (nL <= 0 || m_gridSelPos < 0 || m_gridSelPos >= m_gridTokens.size())
        return rows;

    for (int li = 0; li < nL; ++li) {
        const GridCell *c = gridCellAt(li, m_gridSelPos);
        if (!c)
            continue;
        QVariantMap r;
        r.insert(QStringLiteral("layerIdx"), li);
        r.insert(QStringLiteral("layer"), c->layer);
        r.insert(QStringLiteral("label"),
                 li < m_gridLayerLabels.size() ? m_gridLayerLabels[li] : QStringLiteral("L%1").arg(c->layer));
        r.insert(QStringLiteral("isOut"), li == nL - 1);
        QVariantList tops;
        const int nTop = std::min<int>(static_cast<int>(c->topK.size()), 6);
        for (int k = 0; k < nTop; ++k) {
            const auto &t = c->topK[static_cast<std::size_t>(k)];
            tops.append(QVariantMap{
                {QStringLiteral("id"), t.id},
                {QStringLiteral("text"), cleanTok(t.text)},
                {QStringLiteral("prob"), t.prob},
            });
        }
        r.insert(QStringLiteral("top"), std::move(tops));
        rows.append(std::move(r));
    }
    return rows;
}

void JacobianLensCanvas::clear() {
    m_hasData = false;
    m_modes.clear();
    m_modesVariant.clear();
    m_barHitRects.clear();
    m_causalDim = 0;
    m_hoverRow = -1;
    m_hoverCol = -1;
    m_selRow = -1;
    m_selCol = -1;
    m_tokenTexts.clear();
    m_causalMatrix.clear();
    m_rTop.clear();
    m_sTop.clear();
    m_selectedModeIdx = 0;

    m_gridLayers.clear();
    m_gridLayerLabels.clear();
    m_gridDepthBands.clear();
    m_gridTokens.clear();
    m_gridTokenIds.clear();
    m_gridCells.clear();
    m_gridNPrompt = 0;
    m_gridContinuation.clear();
    m_gridSelLayer = -1;
    m_gridSelPos = -1;
    m_gridHoverLayer = -1;
    m_gridHoverPos = -1;
    m_gridScrollX = 0.0;
    m_gridScrollY = 0.0;
    m_pinnedTokenId = -1;
    m_pinnedTokenText.clear();
    m_rankTokenId = -1;
    m_pinnedRanks.clear();
    m_pinnedProbs.clear();
    m_cellReadsVariant.clear();
    m_readsLayer = -1;
    m_readsPos = -1;
    m_readArcs.clear();

    emit dataChanged();
    emit selectionChanged();
    emit causalSelectionChanged();
    emit gridDataChanged();
    emit gridSelectionChanged();
    emit gridPinChanged();
    emit cellReadsChanged();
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

    if (m_causalDim > 0 && static_cast<int>(m_causalMatrix.size()) >= m_causalDim * m_causalDim &&
        m_frobeniusEst <= 0.0 && m_maxContraction <= 0.0) {
        double frob2 = 0.0;
        double maxV = 0.0;
        for (int r = 0; r < m_causalDim; ++r) {
            for (int c = 0; c <= r; ++c) {
                const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + c]));
                frob2 += v * v;
                maxV = std::max(maxV, v);
            }
        }
        m_frobeniusEst = std::sqrt(frob2);
        m_maxContraction = maxV;
        if (frob2 > 1e-18) {
            double ent = 0.0;
            for (int r = 0; r < m_causalDim; ++r) {
                double rowE = 0.0;
                for (int c = 0; c <= r; ++c) {
                    const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + c]));
                    rowE += v * v;
                }
                const double p = rowE / frob2;
                if (p > 1e-12) ent -= p * std::log(p);
            }
            m_rankMe = std::exp(ent);
        }
    }

    if (m_causalDim > 0) {
        m_selRow = m_causalDim - 1;
        int bestSrc = m_selRow;
        double bestVal = -1.0;
        for (int c = 0; c < m_selRow; ++c) {
            const double v = std::max(0.0, double(m_causalMatrix[static_cast<std::size_t>(m_selRow) * m_causalDim + c]));
            if (v > bestVal) {
                bestVal = v;
                bestSrc = c;
            }
        }
        m_selCol = bestSrc;
    } else {
        m_selRow = -1;
        m_selCol = -1;
    }

    m_hasRsPack = result.value(QStringLiteral("has_rs_pack")).toBool();
    m_vocabSkew = result.value(QStringLiteral("vocab_skew")).toDouble();
    m_depthBand = result.value(QStringLiteral("depth_band")).toString();
    m_rTop.clear();
    for (const QVariant &rv : result.value(QStringLiteral("r_lens_top")).toList()) {
        const QVariantMap rm = rv.toMap();
        m_rTop.push_back({rm.value(QStringLiteral("id"), -1).toInt(),
                          rm.value(QStringLiteral("text")).toString(),
                          rm.value(QStringLiteral("prob")).toDouble(),
                          rm.value(QStringLiteral("logit")).toDouble()});
    }
    m_sTop.clear();
    for (const QVariant &sv : result.value(QStringLiteral("s_lens_top")).toList()) {
        const QVariantMap sm = sv.toMap();
        m_sTop.push_back({sm.value(QStringLiteral("id"), -1).toInt(),
                          sm.value(QStringLiteral("text")).toString(),
                          sm.value(QStringLiteral("prob")).toDouble(),
                          sm.value(QStringLiteral("logit")).toDouble()});
    }

    emit dataChanged();
    emit selectionChanged();
    emit causalSelectionChanged();
    emit styleChanged();
    update();
}

void JacobianLensCanvas::setGridResult(const QVariantMap &result) {
    m_gridLayers.clear();
    m_gridLayerLabels.clear();
    m_gridDepthBands.clear();
    m_gridTokens.clear();
    m_gridTokenIds.clear();
    m_gridCells.clear();
    m_gridHoverLayer = -1;
    m_gridHoverPos = -1;
    m_rankTokenId = -1;
    m_pinnedRanks.clear();
    m_pinnedProbs.clear();
    m_cellReadsVariant.clear();
    m_readsLayer = -1;
    m_readsPos = -1;
    m_readArcs.clear();

    m_gridLensUsed = result.value(QStringLiteral("lens_used")).toString();
    m_gridHasPack = result.value(QStringLiteral("has_jacobian_pack")).toBool();
    m_gridElapsedMs = result.value(QStringLiteral("elapsed_ms")).toDouble();
    m_gridGenMs = result.value(QStringLiteral("gen_ms")).toDouble();
    m_gridNPrompt = result.value(QStringLiteral("n_prompt")).toInt();
    m_gridContinuation = result.value(QStringLiteral("continuation")).toString();

    std::unordered_map<int, int> layerToIdx;
    for (const QVariant &lv : result.value(QStringLiteral("layers")).toList()) {
        const int l = lv.toInt();
        layerToIdx[l] = static_cast<int>(m_gridLayers.size());
        m_gridLayers.push_back(l);
    }
    for (const QVariant &lbl : result.value(QStringLiteral("layer_labels")).toList())
        m_gridLayerLabels.append(lbl.toString());
    while (m_gridLayerLabels.size() < static_cast<int>(m_gridLayers.size())) {
        const int idx = m_gridLayerLabels.size();
        m_gridLayerLabels.append(idx == static_cast<int>(m_gridLayers.size()) - 1
                                     ? QStringLiteral("out")
                                     : QStringLiteral("L%1").arg(m_gridLayers[static_cast<std::size_t>(idx)]));
    }
    for (const QVariant &db : result.value(QStringLiteral("depth_bands")).toList())
        m_gridDepthBands.append(db.toString());

    for (const QVariant &tv : result.value(QStringLiteral("tokens")).toList())
        m_gridTokens.append(tv.toString());
    for (const QVariant &idv : result.value(QStringLiteral("token_ids")).toList())
        m_gridTokenIds.push_back(idv.toInt());

    const int nL = static_cast<int>(m_gridLayers.size());
    const int nP = m_gridTokens.size();
    if (m_gridNPrompt <= 0 || m_gridNPrompt > nP)
        m_gridNPrompt = nP;

    if (nL > 0 && nP > 0) {
        m_gridCells.resize(static_cast<std::size_t>(nL) * nP);
        for (const QVariant &cv : result.value(QStringLiteral("cells")).toList()) {
            const QVariantMap cm = cv.toMap();
            const int lVal = cm.value(QStringLiteral("layer")).toInt();
            const int pIdx = cm.value(QStringLiteral("pos")).toInt();
            auto it = layerToIdx.find(lVal);
            if (it == layerToIdx.end() || pIdx < 0 || pIdx >= nP)
                continue;
            GridCell &cell = m_gridCells[static_cast<std::size_t>(it->second) * nP + pIdx];
            cell.layer = lVal;
            cell.pos = pIdx;
            cell.entropy = static_cast<float>(cm.value(QStringLiteral("entropy")).toDouble());
            cell.topK.clear();
            for (const QVariant &tkv : cm.value(QStringLiteral("top_k")).toList()) {
                const QVariantMap tm = tkv.toMap();
                cell.topK.push_back({tm.value(QStringLiteral("id")).toInt(),
                                     tm.value(QStringLiteral("text")).toString(),
                                     tm.value(QStringLiteral("prob")).toDouble(),
                                     tm.value(QStringLiteral("logit")).toDouble()});
            }
        }
        // Default selection: last prompt token at `out` row (exactly like Screenshot 1!)
        m_gridSelLayer = nL - 1;
        m_gridSelPos = std::clamp(m_gridNPrompt - 1, 0, nP - 1);
        m_gridScrollX = 0.0;
        m_gridPendingScrollBottom = true;
    } else {
        m_gridSelLayer = -1;
        m_gridSelPos = -1;
    }

    emit gridDataChanged();
    emit gridSelectionChanged();
    emit cellReadsChanged();
    update();
}

void JacobianLensCanvas::setRankResult(const QVariantMap &result) {
    m_rankTokenId = result.value(QStringLiteral("token_id"), -1).toInt();
    m_pinnedRanks.clear();
    m_pinnedProbs.clear();
    for (const QVariant &rv : result.value(QStringLiteral("ranks")).toList())
        m_pinnedRanks.push_back(rv.toInt());
    for (const QVariant &pv : result.value(QStringLiteral("probs")).toList())
        m_pinnedProbs.push_back(static_cast<float>(pv.toDouble()));
    update();
}

void JacobianLensCanvas::setCellReads(const QVariantMap &result) {
    m_cellReadsVariant = result;
    m_readsLayer = result.value(QStringLiteral("layer"), -1).toInt();
    m_readsPos = result.value(QStringLiteral("pos"), -1).toInt();
    m_readArcs.clear();
    for (const QVariant &sv : result.value(QStringLiteral("sources")).toList()) {
        const QVariantMap sm = sv.toMap();
        ReadArc a;
        a.pos = sm.value(QStringLiteral("pos")).toInt();
        a.text = sm.value(QStringLiteral("text")).toString();
        a.isSelf = sm.value(QStringLiteral("is_self")).toBool();
        a.share = sm.value(QStringLiteral("share")).toDouble();
        const QVariantList carries = sm.value(QStringLiteral("carries")).toList();
        if (!carries.isEmpty())
            a.topCarry = cleanTok(carries.first().toString());
        m_readArcs.push_back(std::move(a));
    }
    emit cellReadsChanged();
    update();
}

void JacobianLensCanvas::clearCellReads() {
    m_cellReadsVariant.clear();
    m_readsLayer = -1;
    m_readsPos = -1;
    m_readArcs.clear();
    emit cellReadsChanged();
    update();
}

void JacobianLensCanvas::selectGridCell(int layerIdx, int posIdx, bool scrollIntoView) {
    if (!hasGridData())
        return;
    const int nL = static_cast<int>(m_gridLayers.size());
    const int nP = m_gridTokens.size();
    const int nl = std::clamp(layerIdx, 0, nL - 1);
    const int np = std::clamp(posIdx, 0, nP - 1);
    if (nl == m_gridSelLayer && np == m_gridSelPos)
        return;
    m_gridSelLayer = nl;
    m_gridSelPos = np;
    if (scrollIntoView)
        ensureSelectedCellVisible(width(), height());
    emit gridSelectionChanged();
    update();
}

void JacobianLensCanvas::moveGridSelection(int dLayer, int dPos) {
    if (!hasGridData())
        return;
    const int curL = m_gridSelLayer >= 0 ? m_gridSelLayer : (static_cast<int>(m_gridLayers.size()) - 1);
    const int curP = m_gridSelPos >= 0 ? m_gridSelPos : (m_gridTokens.size() - 1);
    selectGridCell(curL + dLayer, curP + dPos, true);
}

void JacobianLensCanvas::pinGridToken(int tokenId, const QString &text) {
    if (tokenId < 0) {
        clearPinnedToken();
        return;
    }
    if (m_pinnedTokenId == tokenId && m_pinnedTokenText == text)
        return;
    m_pinnedTokenId = tokenId;
    m_pinnedTokenText = text;
    if (m_rankTokenId != tokenId) {
        m_pinnedRanks.clear();
        m_pinnedProbs.clear();
    }
    emit gridPinChanged();
    update();
}

void JacobianLensCanvas::clearPinnedToken() {
    if (m_pinnedTokenId < 0 && m_pinnedTokenText.isEmpty())
        return;
    m_pinnedTokenId = -1;
    m_pinnedTokenText.clear();
    m_rankTokenId = -1;
    m_pinnedRanks.clear();
    m_pinnedProbs.clear();
    emit gridPinChanged();
    update();
}

void JacobianLensCanvas::clampGridScroll(double W, double H) {
    const int nL = static_cast<int>(m_gridLayers.size());
    const int nP = m_gridTokens.size();
    const double viewW = std::max(1.0, W - m_gridLayerColW - 8.0);
    const double viewH = std::max(1.0, H - m_gridHeaderH - 8.0);
    const double contentW = nP * m_gridCellW;
    const double contentH = nL * m_gridCellH;
    const double maxX = std::max(0.0, contentW - viewW);
    const double maxY = std::max(0.0, contentH - viewH);
    if (m_gridPendingScrollBottom) {
        m_gridScrollY = maxY;
        m_gridScrollX = std::max(0.0, contentW - viewW);
        m_gridPendingScrollBottom = false;
    }
    m_gridScrollX = std::clamp(m_gridScrollX, 0.0, maxX);
    m_gridScrollY = std::clamp(m_gridScrollY, 0.0, maxY);
}

void JacobianLensCanvas::ensureSelectedCellVisible(double W, double H) {
    if (!hasGridData() || m_gridSelLayer < 0 || m_gridSelPos < 0)
        return;
    const double viewW = std::max(1.0, W - m_gridLayerColW - 10.0);
    const double viewH = std::max(1.0, H - m_gridHeaderH - 10.0);
    const double cx0 = m_gridSelPos * m_gridCellW;
    const double cx1 = cx0 + m_gridCellW;
    const double cy0 = m_gridSelLayer * m_gridCellH;
    const double cy1 = cy0 + m_gridCellH;

    if (cx0 < m_gridScrollX) m_gridScrollX = cx0;
    else if (cx1 > m_gridScrollX + viewW) m_gridScrollX = cx1 - viewW;

    if (cy0 < m_gridScrollY) m_gridScrollY = cy0;
    else if (cy1 > m_gridScrollY + viewH) m_gridScrollY = cy1 - viewH;

    clampGridScroll(W, H);
}

bool JacobianLensCanvas::hitTestGrid(const QPointF &pt, int &layerIdxOut, int &posIdxOut) const {
    if (!hasGridData())
        return false;
    if (pt.x() < m_gridLayerColW || pt.y() < m_gridHeaderH)
        return false;
    const int col = int((pt.x() - m_gridLayerColW + m_gridScrollX) / m_gridCellW);
    const int row = int((pt.y() - m_gridHeaderH + m_gridScrollY) / m_gridCellH);
    if (row < 0 || row >= static_cast<int>(m_gridLayers.size()) || col < 0 || col >= m_gridTokens.size())
        return false;
    layerIdxOut = row;
    posIdxOut = col;
    return true;
}

void JacobianLensCanvas::hoverMoveEvent(QHoverEvent *event) {
    if (m_displayMode == QLatin1String("grid")) {
        int li = -1, pi = -1;
        if (hitTestGrid(event->position(), li, pi)) {
            if (li != m_gridHoverLayer || pi != m_gridHoverPos) {
                m_gridHoverLayer = li;
                m_gridHoverPos = pi;
                update();
            }
        } else if (m_gridHoverLayer != -1 || m_gridHoverPos != -1) {
            m_gridHoverLayer = -1;
            m_gridHoverPos = -1;
            update();
        }
        return;
    }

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
    bool dirty = false;
    if (m_hoverRow != -1 || m_hoverCol != -1) {
        m_hoverRow = -1;
        m_hoverCol = -1;
        dirty = true;
    }
    if (m_gridHoverLayer != -1 || m_gridHoverPos != -1) {
        m_gridHoverLayer = -1;
        m_gridHoverPos = -1;
        dirty = true;
    }
    if (dirty)
        update();
}

void JacobianLensCanvas::mousePressEvent(QMouseEvent *event) {
    if (m_displayMode == QLatin1String("grid")) {
        int li = -1, pi = -1;
        if (hitTestGrid(event->position(), li, pi)) {
            selectGridCell(li, pi, false);
            if (event->modifiers() & Qt::ShiftModifier) {
                if (const GridCell *c = gridCellAt(li, pi); c && !c->topK.empty()) {
                    emit gridTokenPinRequested(c->topK.front().id, c->topK.front().text);
                }
            }
        }
        return;
    }
    if (m_displayMode == QLatin1String("spectrum")) {
        for (int i = 0; i < static_cast<int>(m_barHitRects.size()); ++i) {
            if (m_barHitRects[static_cast<std::size_t>(i)].contains(event->position())) {
                setSelectedModeIdx(i);
                return;
            }
        }
    } else if (m_displayMode == QLatin1String("token_causal") && m_causalDim > 0 &&
               m_causalGridRect.contains(event->position())) {
        const double fx = (event->position().x() - m_causalGridRect.left()) /
                          std::max(1.0, m_causalGridRect.width());
        const double fy = (event->position().y() - m_causalGridRect.top()) /
                          std::max(1.0, m_causalGridRect.height());
        const int col = std::clamp(int(fx * m_causalDim), 0, m_causalDim - 1);
        const int row = std::clamp(int(fy * m_causalDim), 0, m_causalDim - 1);
        if (col <= row) {
            selectCausalCell(row, col);
        }
    }
}

void JacobianLensCanvas::wheelEvent(QWheelEvent *event) {
    if (m_displayMode != QLatin1String("grid") || !hasGridData()) {
        event->ignore();
        return;
    }
    const QPoint px = event->pixelDelta();
    const QPoint ang = event->angleDelta();
    double dx = !px.isNull() ? -double(px.x()) : -double(ang.x()) * 0.45;
    double dy = !px.isNull() ? -double(px.y()) : -double(ang.y()) * 0.45;
    if (event->modifiers() & Qt::ShiftModifier) {
        dx += dy;
        dy = 0.0;
    }
    m_gridScrollX += dx;
    m_gridScrollY += dy;
    clampGridScroll(width(), height());
    event->accept();
    update();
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

    if (m_displayMode == QLatin1String("grid")) {
        paintGrid(p, W, H);
        return;
    }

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

void JacobianLensCanvas::paintGrid(QPainter *p, double W, double H) {
    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor wellBg = light ? QColor(QStringLiteral("#F5F4EE")) : QColor(QStringLiteral("#141518"));
    const QColor hdrBg = light ? QColor(QStringLiteral("#EAE8E0")) : QColor(QStringLiteral("#1B1C20"));
    const QColor lineCol = light ? QColor(QStringLiteral("#D4D1C7")) : QColor(QStringLiteral("#2A2C32"));
    const QColor inkHi = light ? QColor(QStringLiteral("#161618")) : QColor(QStringLiteral("#F2F1EC"));
    const QColor inkMuted = light ? QColor(QStringLiteral("#646158")) : QColor(QStringLiteral("#8D8A82"));
    const QColor selOutline = light ? QColor(QStringLiteral("#161618")) : QColor(QStringLiteral("#FFFFFF"));
    const QColor genOrange = light ? QColor(QStringLiteral("#D9640A")) : QColor(QStringLiteral("#F58220"));

    p->fillRect(QRectF(0, 0, W, H), wellBg);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(11);
    QFont monoSmall(QStringLiteral("monospace"));
    monoSmall.setPixelSize(10);
    QFont monoBold = mono;
    monoBold.setBold(true);
    QFont monoGen = monoBold;
    monoGen.setItalic(true);

    if (!hasGridData()) {
        p->setFont(mono);
        p->setPen(inkMuted);
        p->drawText(QRectF(24, 24, W - 48, H - 48), Qt::AlignCenter | Qt::TextWordWrap,
                    tr("JACOBIAN READOUT GRID · Run the prompt to inspect layer × token conceptual attractions via lm_head(norm(J_l · h))."));
        return;
    }

    const int nL = static_cast<int>(m_gridLayers.size());
    const int nP = m_gridTokens.size();

    // Responsive column width: fits cleanly when short, scrolls smoothly when wide
    const double availW = std::max(60.0, W - m_gridLayerColW - 8.0);
    m_gridCellW = std::clamp(availW / std::max(1, nP), 74.0, 108.0);
    m_gridCellH = 21.0;
    m_gridHeaderH = 26.0;
    m_gridLayerColW = 46.0;
    clampGridScroll(W, H);

    const double bodyX = m_gridLayerColW;
    const double bodyY = m_gridHeaderH;
    const double bodyW = std::max(1.0, W - bodyX - 6.0);
    const double bodyH = std::max(1.0, H - bodyY - 6.0);
    const QRectF bodyRect(bodyX, bodyY, bodyW, bodyH);

    const int firstRow = std::clamp(int(m_gridScrollY / m_gridCellH), 0, nL - 1);
    const int lastRow = std::clamp(int((m_gridScrollY + bodyH) / m_gridCellH) + 1, 0, nL - 1);
    const int firstCol = std::clamp(int(m_gridScrollX / m_gridCellW), 0, nP - 1);
    const int lastCol = std::clamp(int((m_gridScrollX + bodyW) / m_gridCellW) + 1, 0, nP - 1);

    const bool pinActive = (m_pinnedTokenId >= 0);
    const bool haveExactRanks =
        pinActive && m_rankTokenId == m_pinnedTokenId &&
        static_cast<int>(m_pinnedRanks.size()) >= nL * nP;

    const QFontMetrics fm(mono);
    const QFontMetrics fmSmall(monoSmall);

    // ── 1. Scrollable grid cells ────────────────────────────────────────────────────────────────
    p->save();
    p->setClipRect(bodyRect);

    for (int li = firstRow; li <= lastRow; ++li) {
        const double y = bodyY + li * m_gridCellH - m_gridScrollY;
        const bool isOutRow = (li == nL - 1);

        for (int t = firstCol; t <= lastCol; ++t) {
            const double x = bodyX + t * m_gridCellW - m_gridScrollX;
            const QRectF cr(x, y, m_gridCellW, m_gridCellH);
            const GridCell *cell = gridCellAt(li, t);

            QColor bg = wellBg;
            QString label;
            bool boldTok = false;

            if (cell && !cell->topK.empty()) {
                label = cleanTok(cell->topK.front().text);
                if (pinActive) {
                    int rank = 0;
                    if (haveExactRanks) {
                        rank = m_pinnedRanks[static_cast<std::size_t>(li) * nP + t];
                    } else {
                        for (std::size_t k = 0; k < cell->topK.size(); ++k) {
                            if (cell->topK[k].id == m_pinnedTokenId) {
                                rank = static_cast<int>(k) + 1;
                                break;
                            }
                        }
                    }
                    bg = (rank > 0) ? gridRankColor(rank, light) : wellBg;
                    boldTok = (rank == 1);
                } else {
                    bg = gridProbColor(cell->topK.front().prob, light);
                }
            }

            p->fillRect(cr, bg);

            // Subtle column separator
            p->setPen(QPen(QColor(lineCol.red(), lineCol.green(), lineCol.blue(), light ? 150 : 120), 0.7));
            p->drawLine(QPointF(cr.right(), cr.top()), QPointF(cr.right(), cr.bottom()));

            if (!label.isEmpty()) {
                const bool brightBg = (bg.lightnessF() > 0.56);
                p->setPen(brightBg ? QColor(QStringLiteral("#121316")) : QColor(QStringLiteral("#F1F0EA")));
                p->setFont(boldTok ? monoBold : mono);
                p->drawText(cr.adjusted(4, 0, -3, 0), Qt::AlignLeft | Qt::AlignVCenter,
                            fm.elidedText(label, Qt::ElideRight, int(m_gridCellW - 7)));
            }

            // Hover & Selection outlines
            if (li == m_gridSelLayer && t == m_gridSelPos) {
                p->setPen(QPen(selOutline, 2.0));
                p->setBrush(Qt::NoBrush);
                p->drawRect(cr.adjusted(1.0, 1.0, -1.0, -1.0));
            } else if (li == m_gridHoverLayer && t == m_gridHoverPos) {
                p->setPen(QPen(QColor(selOutline.red(), selOutline.green(), selOutline.blue(), 130), 1.0));
                p->setBrush(Qt::NoBrush);
                p->drawRect(cr.adjusted(0.5, 0.5, -0.5, -0.5));
            }
        }

        // Bold top divider above the final `out` row (matches Screenshot 1!)
        if (isOutRow) {
            p->setPen(QPen(inkMuted, 1.8));
            p->drawLine(QPointF(bodyRect.left(), y), QPointF(bodyRect.right(), y));
        }
    }

    // Orange vertical boundary separating prompt from greedy continuation tokens
    if (m_gridNPrompt > 0 && m_gridNPrompt < nP) {
        const double gx = bodyX + m_gridNPrompt * m_gridCellW - m_gridScrollX;
        if (gx >= bodyRect.left() && gx <= bodyRect.right()) {
            p->setPen(QPen(genOrange, 2.0));
            p->drawLine(QPointF(gx, bodyRect.top()), QPointF(gx, bodyRect.bottom()));
        }
    }

    // ── 2. Curved Conceptual Attraction Arcs overlaid directly on the grid ──────────────────────
    if (m_showArcs && m_gridSelLayer >= 0 && m_gridSelPos >= 0 &&
        m_gridSelLayer < nL && m_readsLayer == m_gridLayers[static_cast<std::size_t>(m_gridSelLayer)] &&
        m_readsPos == m_gridSelPos && !m_readArcs.empty()) {
        const double dstX = bodyX + (m_gridSelPos + 0.5) * m_gridCellW - m_gridScrollX;
        const double dstY = bodyY + (m_gridSelLayer + 0.5) * m_gridCellH - m_gridScrollY;

        // Sort weakest-first so strongest arcs paint cleanly on top
        std::vector<ReadArc> sortedArcs = m_readArcs;
        std::sort(sortedArcs.begin(), sortedArcs.end(),
                  [](const ReadArc &a, const ReadArc &b) { return a.share < b.share; });

        int crossRank = 0;
        const int totalCross = static_cast<int>(std::count_if(
            sortedArcs.begin(), sortedArcs.end(), [&](const ReadArc &a) {
                return !a.isSelf && a.share * 100.0 >= m_arcThresholdPct;
            }));

        for (std::size_t idx = 0; idx < sortedArcs.size(); ++idx) {
            const auto &a = sortedArcs[idx];
            if (a.share * 100.0 < m_arcThresholdPct)
                continue;
            QColor col = a.isSelf ? QColor(QStringLiteral("#60A5FA")) : sourceArcColor(a.pos);
            const double alpha = std::clamp(0.42 + a.share * 2.0, 0.42, 0.96);
            col.setAlphaF(alpha);
            const double penW = std::clamp(1.4 + 12.0 * a.share, 1.4, 6.0);

            if (a.isSelf) {
                const double r = 5.0 + 9.0 * a.share;
                p->setPen(QPen(col, penW));
                p->setBrush(Qt::NoBrush);
                p->drawEllipse(QPointF(dstX, dstY - 10.0), r, r);
                continue;
            }
            if (a.pos < 0 || a.pos >= m_gridSelPos)
                continue;

            const double srcX = bodyX + (a.pos + 0.5) * m_gridCellW - m_gridScrollX;
            const double srcY = dstY;
            const double spanX = std::abs(dstX - srcX);
            const double hgt = std::min(135.0, 20.0 + spanX * 0.34);
            const double midX = 0.5 * (srcX + dstX);
            const double ctrlY = srcY - 2.0 * hgt;

            QPainterPath path;
            path.moveTo(srcX, srcY);
            path.quadTo(midX, ctrlY, dstX, dstY);
            p->setPen(QPen(col, penW, Qt::SolidLine, Qt::RoundCap));
            p->setBrush(Qt::NoBrush);
            p->drawPath(path);

            // Small source anchor dot
            p->setPen(Qt::NoPen);
            p->setBrush(col);
            p->drawEllipse(QPointF(srcX, srcY), 3.0, 3.0);

            // Label apex of the top 2 strongest cross-position arcs with carried concept
            ++crossRank;
            if (crossRank > totalCross - 2 && !a.topCarry.isEmpty()) {
                const double apexY = srcY - hgt;
                const QString tag = QStringLiteral("%1 (%2%)")
                                        .arg(a.topCarry)
                                        .arg(a.share * 100.0, 0, 'f', 0);
                p->setFont(monoSmall);
                const double tw = fmSmall.horizontalAdvance(tag) + 10.0;
                const QRectF pill(midX - tw * 0.5, apexY - 9.0, tw, 16.0);
                p->setPen(QPen(col, 1.0));
                p->setBrush(light ? QColor(250, 250, 246, 235) : QColor(20, 22, 27, 235));
                p->drawRoundedRect(pill, 3.0, 3.0);
                p->setPen(inkHi);
                p->drawText(pill, Qt::AlignCenter, tag);
            }
        }
    }
    p->restore();

    // ── 3. Sticky Left Layer Column ─────────────────────────────────────────────────────────────
    p->save();
    p->setClipRect(QRectF(0, bodyY, m_gridLayerColW, bodyH));
    p->fillRect(QRectF(0, bodyY, m_gridLayerColW, bodyH), hdrBg);
    for (int li = firstRow; li <= lastRow; ++li) {
        const double y = bodyY + li * m_gridCellH - m_gridScrollY;
        const bool isSel = (li == m_gridSelLayer);
        const bool isOut = (li == nL - 1);
        const QString lbl = (li < m_gridLayerLabels.size())
                                ? m_gridLayerLabels[li]
                                : QStringLiteral("L%1").arg(m_gridLayers[static_cast<std::size_t>(li)]);
        if (isOut) {
            p->setPen(QPen(inkMuted, 1.8));
            p->drawLine(QPointF(0, y), QPointF(m_gridLayerColW, y));
        }
        p->setFont((isSel || isOut) ? monoBold : monoSmall);
        p->setPen(isSel ? inkHi : inkMuted);
        p->drawText(QRectF(2, y, m_gridLayerColW - 8, m_gridCellH),
                    Qt::AlignRight | Qt::AlignVCenter, lbl);
    }
    p->setPen(QPen(lineCol, 1.0));
    p->drawLine(QPointF(m_gridLayerColW - 0.5, bodyY), QPointF(m_gridLayerColW - 0.5, H));
    p->restore();

    // ── 4. Sticky Top Token Header Row ──────────────────────────────────────────────────────────
    p->save();
    p->setClipRect(QRectF(bodyX, 0, bodyW, m_gridHeaderH));
    p->fillRect(QRectF(bodyX, 0, bodyW, m_gridHeaderH), hdrBg);
    for (int t = firstCol; t <= lastCol; ++t) {
        const double x = bodyX + t * m_gridCellW - m_gridScrollX;
        const bool isGen = (t >= m_gridNPrompt);
        const bool isSel = (t == m_gridSelPos);
        const QRectF hr(x, 0, m_gridCellW, m_gridHeaderH);
        if (isSel) {
            p->fillRect(hr, QColor(m_accent.red(), m_accent.green(), m_accent.blue(), light ? 36 : 48));
        }
        if (t == m_gridNPrompt && m_gridNPrompt < nP) {
            p->setPen(QPen(genOrange, 2.0));
            p->drawLine(QPointF(x, 0), QPointF(x, m_gridHeaderH));
        }
        p->setFont(isGen ? monoGen : monoBold);
        p->setPen(isGen ? genOrange : (isSel ? inkHi : inkMuted));
        p->drawText(hr.adjusted(4, 0, -4, 0), Qt::AlignCenter,
                    fm.elidedText(cleanTok(m_gridTokens[t]), Qt::ElideRight, int(m_gridCellW - 8)));
    }
    p->setPen(QPen(lineCol, 1.0));
    p->drawLine(QPointF(bodyX, m_gridHeaderH - 0.5), QPointF(W, m_gridHeaderH - 0.5));
    p->restore();

    // Sticky top-left corner cell
    p->fillRect(QRectF(0, 0, m_gridLayerColW, m_gridHeaderH), hdrBg);
    p->setPen(QPen(lineCol, 1.0));
    p->drawLine(QPointF(m_gridLayerColW - 0.5, 0), QPointF(m_gridLayerColW - 0.5, m_gridHeaderH));
    p->drawLine(QPointF(0, m_gridHeaderH - 0.5), QPointF(m_gridLayerColW, m_gridHeaderH - 0.5));
    p->setFont(monoSmall);
    p->setPen(inkMuted);
    p->drawText(QRectF(2, 0, m_gridLayerColW - 6, m_gridHeaderH), Qt::AlignCenter, tr("Layer"));

    // ── 5. Subtle Scrollbars ────────────────────────────────────────────────────────────────────
    const double contentW = nP * m_gridCellW;
    const double contentH = nL * m_gridCellH;
    if (contentH > bodyH + 1.0) {
        const double barH = std::max(24.0, (bodyH / contentH) * bodyH);
        const double maxScrollY = std::max(1.0, contentH - bodyH);
        const double barY = bodyY + (m_gridScrollY / maxScrollY) * (bodyH - barH);
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(inkMuted.red(), inkMuted.green(), inkMuted.blue(), 120));
        p->drawRoundedRect(QRectF(W - 5.0, barY, 4.0, barH), 2.0, 2.0);
    }
    if (contentW > bodyW + 1.0) {
        const double barW = std::max(28.0, (bodyW / contentW) * bodyW);
        const double maxScrollX = std::max(1.0, contentW - bodyW);
        const double barX = bodyX + (m_gridScrollX / maxScrollX) * (bodyW - barW);
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(inkMuted.red(), inkMuted.green(), inkMuted.blue(), 120));
        p->drawRoundedRect(QRectF(barX, H - 5.0, barW, 4.0), 2.0, 2.0);
    }

    // ── 6. Compact Floating Hover Readout Pill ──────────────────────────────────────────────────
    if (m_gridHoverLayer >= 0 && m_gridHoverPos >= 0) {
        if (const GridCell *hc = gridCellAt(m_gridHoverLayer, m_gridHoverPos); hc && !hc->topK.empty()) {
            const QString lLbl = m_gridHoverLayer < m_gridLayerLabels.size()
                                     ? m_gridLayerLabels[m_gridHoverLayer]
                                     : QStringLiteral("L%1").arg(hc->layer);
            QString msg = QStringLiteral("%1 · pos %2 (%3) · top \"%4\" %5% · H=%6")
                              .arg(lLbl)
                              .arg(m_gridHoverPos)
                              .arg(cleanTok(m_gridTokens[m_gridHoverPos]))
                              .arg(cleanTok(hc->topK.front().text))
                              .arg(hc->topK.front().prob * 100.0, 0, 'f', 1)
                              .arg(double(hc->entropy), 0, 'f', 2);
            if (haveExactRanks) {
                const int rk = m_pinnedRanks[static_cast<std::size_t>(m_gridHoverLayer) * nP + m_gridHoverPos];
                msg += QStringLiteral(" · pin rank #%1").arg(rk);
            }
            p->setFont(monoSmall);
            const double tw = fmSmall.horizontalAdvance(msg) + 16.0;
            const QRectF tipRect(bodyX + 8.0, H - 28.0, std::min(tw, bodyW - 16.0), 20.0);
            p->setPen(QPen(lineCol, 1.0));
            p->setBrush(light ? QColor(250, 249, 245, 238) : QColor(18, 19, 24, 238));
            p->drawRoundedRect(tipRect, 4.0, 4.0);
            p->setPen(inkHi);
            p->drawText(tipRect.adjusted(6, 0, -6, 0), Qt::AlignLeft | Qt::AlignVCenter,
                        fmSmall.elidedText(msg, Qt::ElideRight, int(tipRect.width() - 12)));
        }
    }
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
    const QColor acausalBg = light ? QColor(QStringLiteral("#D3D2CA")) : QColor(QStringLiteral("#0B0D14"));
    const QColor amberCol = light ? QColor(QStringLiteral("#C97A00")) : QColor(QStringLiteral("#F59E0B"));
    QColor secInk = m_secondary;
    if (light && secInk.lightnessF() > 0.50) secInk = secInk.darker(150);

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(10);
    QFont bold = mono;
    bold.setBold(true);
    p->setFont(mono);

    const double padL = 82.0;
    const double padT = 30.0;
    const double padR = 18.0;
    const double padB = (m_showArcs && m_causalDim > 1) ? 58.0 : 32.0;
    m_causalGridRect = QRectF(padL, padT, std::max(40.0, W - padL - padR),
                              std::max(40.0, H - padT - padB));

    p->setFont(bold);
    p->setPen(inkHi);
    const QString modeLabel = m_causalShareMode
                                  ? tr("INCOMING SHARE (%)")
                                  : tr("‖∂h(L%1,dst) / ∂h(L%2,src)‖₂").arg(m_dstLayer).arg(m_srcLayer);
    p->drawText(QRectF(padL, 4, std::max(120.0, W - padL - padR - 180.0), 20),
                Qt::AlignLeft | Qt::AlignVCenter,
                tr("CAUSAL JACOBIAN · %1").arg(modeLabel));
    p->setFont(mono);

    if (m_causalDim <= 0 || static_cast<int>(m_causalMatrix.size()) < m_causalDim * m_causalDim) {
        p->setPen(inkMuted);
        p->drawText(m_causalGridRect, Qt::AlignCenter,
                    tr("Select Token causal mode and run to compute causal flow."));
        return;
    }

    std::vector<double> rowTotals(static_cast<std::size_t>(m_causalDim), 0.0);
    float maxVal = 1e-6f;
    for (int r = 0; r < m_causalDim; ++r) {
        double rs = 0.0;
        for (int c = 0; c <= r; ++c) {
            const float v = std::max(0.0f, m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + c]);
            rs += double(v);
            maxVal = std::max(maxVal, v);
        }
        rowTotals[static_cast<std::size_t>(r)] = rs;
    }

    const double legendW = 92.0;
    const QRectF legendRect(W - padR - legendW - 34.0, 9.0, legendW, 8.0);
    QLinearGradient lg(legendRect.left(), 0, legendRect.right(), 0);
    lg.setColorAt(0.0, causalHeatColor(0.0, light, m_accent, m_secondary));
    lg.setColorAt(0.45, causalHeatColor(0.45, light, m_accent, m_secondary));
    lg.setColorAt(0.80, causalHeatColor(0.80, light, m_accent, m_secondary));
    lg.setColorAt(1.0, causalHeatColor(1.0, light, m_accent, m_secondary));
    p->fillRect(legendRect, lg);
    p->setPen(QPen(inkMuted, 0.7));
    p->drawRect(legendRect);
    p->setPen(inkMuted);
    p->drawText(QRectF(legendRect.left() - 20, 4, 18, 18), Qt::AlignRight | Qt::AlignVCenter, QStringLiteral("0"));
    p->drawText(QRectF(legendRect.right() + 4, 4, 34, 18), Qt::AlignLeft | Qt::AlignVCenter,
                m_causalShareMode ? QStringLiteral("100%") : QString::number(maxVal, 'f', 2));

    const double cw = m_causalGridRect.width() / m_causalDim;
    const double ch = m_causalGridRect.height() / m_causalDim;
    const QFontMetrics fm(mono);
    const int activeRow = (m_hoverRow >= 0 && m_hoverRow < m_causalDim) ? m_hoverRow : m_selRow;
    const int activeCol = (m_hoverCol >= 0 && m_hoverCol <= m_hoverRow) ? m_hoverCol : m_selCol;
    const bool drawValues = (cw >= 38.0 && ch >= 18.0);

    for (int r = 0; r < m_causalDim; ++r) {
        const double y = m_causalGridRect.top() + r * ch;
        const QString rLbl = (r < m_tokenTexts.size()) ? cleanTok(m_tokenTexts[r]) : QString::number(r);
        const bool isActiveRow = (r == activeRow);
        p->setFont(isActiveRow ? bold : mono);
        p->setPen(isActiveRow ? amberCol : inkMuted);
        p->drawText(QRectF(4, y, padL - 10, ch), Qt::AlignRight | Qt::AlignVCenter,
                    fm.elidedText(rLbl, Qt::ElideRight, int(padL - 12)));

        const double rt = rowTotals[static_cast<std::size_t>(r)];
        for (int c = 0; c < m_causalDim; ++c) {
            const double x = m_causalGridRect.left() + c * cw;
            const QRectF cr(x + 0.5, y + 0.5, std::max(1.0, cw - 1.0), std::max(1.0, ch - 1.0));
            if (c > r) {
                p->fillRect(cr, acausalBg);
                continue;
            }
            const float val = std::max(0.0f, m_causalMatrix[static_cast<std::size_t>(r) * m_causalDim + c]);
            const double share = rt > 1e-12 ? (double(val) / rt) : 0.0;
            const double t = m_causalShareMode
                                 ? std::clamp(std::pow(share, 0.65), 0.0, 1.0)
                                 : std::clamp(std::pow(double(val) / double(maxVal), 0.55), 0.0, 1.0);
            const QColor col = causalHeatColor(t, light, m_accent, m_secondary);
            p->fillRect(cr, col);

            if (c == r) {
                p->setPen(QPen(QColor(255, 255, 255, light ? 75 : 55), 1.0));
                p->drawRect(cr.adjusted(0.5, 0.5, -0.5, -0.5));
            }
            if (r == activeRow && c <= activeRow) {
                p->fillRect(cr, QColor(amberCol.red(), amberCol.green(), amberCol.blue(), 22));
            } else if (c == activeCol && r >= activeCol) {
                p->fillRect(cr, QColor(secInk.red(), secInk.green(), secInk.blue(), 20));
            }
            if (drawValues) {
                const bool brightCell = (col.lightnessF() > 0.52);
                p->setPen(brightCell ? QColor(QStringLiteral("#111318")) : QColor(QStringLiteral("#F3F4F6")));
                p->setFont(mono);
                const QString valStr = m_causalShareMode
                                           ? QStringLiteral("%1%").arg(share * 100.0, 0, 'f', 0)
                                           : QString::number(val, 'f', val >= 10.0f ? 1 : 2);
                p->drawText(cr, Qt::AlignCenter, valStr);
            }
            if (r == m_selRow && c == m_selCol) {
                p->setPen(QPen(amberCol, 2.0));
                p->setBrush(Qt::NoBrush);
                p->drawRect(cr.adjusted(1.0, 1.0, -1.0, -1.0));
            } else if (r == m_hoverRow && c == m_hoverCol) {
                p->setPen(QPen(inkHi, 1.4));
                p->setBrush(Qt::NoBrush);
                p->drawRect(cr.adjusted(0.7, 0.7, -0.7, -0.7));
            }
        }
    }

    const double axisY = m_causalGridRect.bottom() + 4.0;
    for (int c = 0; c < m_causalDim; ++c) {
        const double x = m_causalGridRect.left() + c * cw;
        const QString cLbl = (c < m_tokenTexts.size()) ? cleanTok(m_tokenTexts[c]) : QString::number(c);
        const bool isSrc = (c == activeCol);
        const bool isDst = (c == activeRow);
        p->setFont((isSrc || isDst) ? bold : mono);
        p->setPen(isDst ? amberCol : (isSrc ? secInk : inkMuted));
        p->drawText(QRectF(x - 6, axisY, std::max(cw + 12, 26.0), 18),
                    Qt::AlignHCenter | Qt::AlignTop,
                    fm.elidedText(cLbl, Qt::ElideRight, int(std::max(cw + 10, 26.0))));
    }

    if (m_showArcs && activeRow > 0 && activeRow < m_causalDim) {
        const double rt = rowTotals[static_cast<std::size_t>(activeRow)];
        if (rt > 1e-12) {
            const double dstX = m_causalGridRect.left() + (activeRow + 0.5) * cw;
            const double baseY = axisY + 20.0;
            const double maxDrop = std::max(14.0, padB - 28.0);
            for (int s = 0; s < activeRow; ++s) {
                const float v = std::max(0.0f, m_causalMatrix[static_cast<std::size_t>(activeRow) * m_causalDim + s]);
                const double pct = (double(v) / rt) * 100.0;
                if (pct < m_arcThresholdPct)
                    continue;
                const double srcX = m_causalGridRect.left() + (s + 0.5) * cw;
                const double distFrac = double(activeRow - s) / std::max(1, m_causalDim - 1);
                const double drop = 8.0 + distFrac * (maxDrop - 8.0);
                const double alpha = std::clamp(0.28 + (pct / 50.0) * 0.72, 0.28, 1.0);
                const double penW = std::clamp(1.0 + (pct / 20.0) * 2.2, 1.0, 3.6);
                QColor arcCol = (s == m_selCol) ? amberCol : m_secondary;
                arcCol.setAlphaF(alpha);
                QPainterPath path;
                path.moveTo(srcX, baseY);
                path.cubicTo(srcX, baseY + drop, dstX, baseY + drop, dstX, baseY);
                p->setPen(QPen(arcCol, penW, Qt::SolidLine, Qt::RoundCap));
                p->setBrush(Qt::NoBrush);
                p->drawPath(path);
            }
        }
    }

    if (activeRow >= 0 && activeRow < m_causalDim && activeCol >= 0 && activeCol <= activeRow) {
        const std::size_t idx = static_cast<std::size_t>(activeRow) * m_causalDim + activeCol;
        if (idx < m_causalMatrix.size()) {
            const float val = std::max(0.0f, m_causalMatrix[idx]);
            const double rt = rowTotals[static_cast<std::size_t>(activeRow)];
            const double pct = rt > 1e-12 ? (double(val) / rt) * 100.0 : 0.0;
            const QString srcT = activeCol < m_tokenTexts.size() ? cleanTok(m_tokenTexts[activeCol]) : QString::number(activeCol);
            const QString dstT = activeRow < m_tokenTexts.size() ? cleanTok(m_tokenTexts[activeRow]) : QString::number(activeRow);
            p->setFont(mono);
            p->setPen(inkHi);
            p->drawText(QRectF(padL, 4, std::max(100.0, legendRect.left() - padL - 28.0), 20),
                        Qt::AlignRight | Qt::AlignVCenter,
                        QStringLiteral("\"%1\" → \"%2\" · %3 (%4%)")
                            .arg(srcT, dstT)
                            .arg(val, 0, 'f', 3)
                            .arg(pct, 0, 'f', 1));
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

        const int N = std::min(12, static_cast<int>(items.size()));
        if (N <= 0)
            return;
        const double topY = box.top() + 26.0;
        const double rowH = std::min(26.0, (box.height() - 34.0) / N);
        double maxP = 0.01;
        for (int i = 0; i < N; ++i)
            maxP = std::max(maxP, items[static_cast<std::size_t>(i)].prob);

        for (int i = 0; i < N; ++i) {
            const auto &it = items[static_cast<std::size_t>(i)];
            const double y = topY + i * rowH;
            const double barMaxW = std::max(20.0, box.width() - 140.0);
            const double bw = std::clamp(it.prob / maxP, 0.0, 1.0) * barMaxW;
            p->setPen(Qt::NoPen);
            p->setBrush(QColor(bCol.red(), bCol.green(), bCol.blue(), 175));
            p->drawRect(QRectF(box.left() + 88, y + 3, bw, std::max(6.0, rowH - 6)));

            p->setPen(inkHi);
            p->drawText(QRectF(box.left() + 8, y, 76, rowH), Qt::AlignLeft | Qt::AlignVCenter,
                        p->fontMetrics().elidedText(cleanTok(it.text), Qt::ElideRight, 74));
            p->setPen(inkMuted);
            p->drawText(QRectF(box.right() - 48, y, 42, rowH), Qt::AlignRight | Qt::AlignVCenter,
                        QStringLiteral("%1%").arg(it.prob * 100.0, 0, 'f', 1));
        }
    };

    const double colW = (W - pad * 3.0) * 0.5;
    drawColumn(QRectF(pad, 30, colW, H - 44), tr("R-LENS (J_L · x)"), m_rTop, m_accent);
    drawColumn(QRectF(pad * 2.0 + colW, 30, colW, H - 44), tr("S-LENS (K_L^T · x)"),
               m_sTop, m_secondary);
}

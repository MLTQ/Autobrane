#include "link_canvas.h"

#include <QColor>
#include <QFont>
#include <QPainter>
#include <QVariantList>
#include <algorithm>

namespace {
const QColor kSelfColors[9] = {
    QColor("#38bdf8"), // S0 cyan (Calliope)
    QColor("#f472b6"), // S1 pink (Clio)
    QColor("#fbbf24"), // S2 amber (Urania)
    QColor("#34d399"), // S3 emerald (Polyhymnia)
    QColor("#a78bfa"), // S4 violet (Erato)
    QColor("#fb923c"), // S5 orange (Thalia)
    QColor("#2dd4bf"), // S6 teal (Melpomene)
    QColor("#f87171"), // S7 coral (Euterpe)
    QColor("#e879f9"), // S8 orchid (Terpsichore)
};
} // namespace

LinkMassCanvas::LinkMassCanvas(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setRenderTarget(QQuickPaintedItem::FramebufferObject);
}

void LinkMassCanvas::setLinkMass(const QVariantMap &v) {
    m_linkMass = v;
    emit dataChanged();
    update();
}

void LinkMassCanvas::setStrandK(int k) {
    if (m_strandK == k)
        return;
    m_strandK = std::max(1, k);
    emit dataChanged();
    update();
}

void LinkMassCanvas::setAliases(const QStringList &a) {
    if (m_aliases == a)
        return;
    m_aliases = a;
    emit dataChanged();
    update();
}

void LinkMassCanvas::setAccent(const QString &c) {
    if (m_accent == c)
        return;
    m_accent = c;
    emit dataChanged();
    update();
}

void LinkMassCanvas::setBgColor(const QColor &c) {
    if (!c.isValid() || m_bgColor == c)
        return;
    m_bgColor = c;
    emit dataChanged();
    update();
}

void LinkMassCanvas::paint(QPainter *p) {
    const int W = int(width());
    const int H = int(height());
    if (W <= 10 || H <= 10)
        return;

    const bool light = (m_bgColor.lightnessF() > 0.5);
    const QColor inkHi = light ? QColor("#141416") : QColor("#F2F2F5");
    const QColor inkMuted = light ? QColor("#5C5B54") : QColor("#8E8E98");
    const QColor cardBg = light ? QColor("#E8E7E1") : QColor("#09090C");
    const QColor borderCol = light ? QColor("#B0AFA7") : QColor("#26262E");
    const QColor diagBg = light ? QColor("#D5D4CC") : QColor("#121218");

    p->fillRect(0, 0, W, H, m_bgColor);

    QList<int> layers;
    for (auto it = m_linkMass.constBegin(); it != m_linkMass.constEnd(); ++it) {
        bool ok = false;
        int lyr = it.key().toInt(&ok);
        if (ok)
            layers.append(lyr);
    }
    std::sort(layers.begin(), layers.end());

    QFont fMono("monospace");
    fMono.setPixelSize(10);
    p->setFont(fMono);

    if (layers.isEmpty()) {
        p->setPen(inkMuted);
        p->drawText(QRect(0, 0, W, H), Qt::AlignCenter,
                    "Run WEAVE or SELVES probe to populate StrandLink mass");
        return;
    }

    const int nCards = layers.size();
    const int maxCols = (W >= 780) ? 3 : ((W >= 460) ? 2 : 1);
    const int cols = std::max(1, std::min(nCards, maxCols));
    const int rows = (nCards + cols - 1) / cols;
    const int pad = 8;
    const int cardW = (W - pad * (cols + 1)) / cols;
    const int cardH = std::max(120, (H - pad * (rows + 1)) / rows);

    const int K = std::max(1, m_strandK);
    const QColor acc(m_accent);
    auto labelFor = [&](int idx, bool wide) -> QString {
        if (idx >= 0 && idx < m_aliases.size() && !m_aliases[idx].isEmpty()) {
            const QString &name = m_aliases[idx];
            return wide ? name.left(10) : name.left(3);
        }
        return QString("S%1").arg(idx);
    };

    for (int idx = 0; idx < nCards; ++idx) {
        const int col = idx % cols;
        const int row = idx / cols;
        const int cx = pad + col * (cardW + pad);
        const int cy = pad + row * (cardH + pad);

        p->setPen(QPen(borderCol, 1));
        p->setBrush(cardBg);
        p->drawRect(cx, cy, cardW, cardH);

        const QString key = QString::number(layers[idx]);
        const QVariantMap entry = m_linkMass.value(key).toMap();
        const QVariantList bySource = entry.value("by_source").toList();
        const QVariantList nullList = entry.value("null").toList();
        const double writeSize = entry.value("write_size").toDouble();

        QFont fHead("monospace");
        fHead.setPixelSize(10);
        fHead.setBold(true);
        p->setFont(fHead);
        p->setPen(inkHi);
        p->drawText(cx + 8, cy + 16, QString("L%1").arg(layers[idx]));
        fHead.setBold(false);
        p->setFont(fHead);
        p->setPen(inkMuted);
        p->drawText(cx + 8, cy + 16, cardW - 16, 14, Qt::AlignRight | Qt::AlignVCenter,
                    QString("g %1").arg(writeSize, 0, 'f', 2));

        const bool wideRowLbl = (cardW >= 480 && !m_aliases.isEmpty());
        const int rowLblW = wideRowLbl ? 76 : 32;
        const int gx0 = cx + rowLblW + 6;
        const int gy0 = cy + 34;
        const int gw = cardW - rowLblW - 14;
        const int gh = cardH - 42;
        const int nCols = K + 1;
        const double cellW = double(gw) / nCols;
        const double cellH = double(gh) / K;

        QFont fSmall("monospace");
        fSmall.setPixelSize(9);
        p->setFont(fSmall);

        for (int s = 0; s < nCols; ++s) {
            const int x = gx0 + int(s * cellW);
            QColor sc = (s < K) ? kSelfColors[s % 9] : inkMuted;
            if (light && s < K && sc.lightnessF() > 0.48) sc = sc.darker(155);
            p->setPen(sc);
            const QString lbl = (s < K) ? labelFor(s, cellW >= 66) : QString("Ø");
            p->drawText(QRect(x, cy + 20, int(cellW), 13), Qt::AlignCenter, lbl);
        }

        for (int r = 0; r < K; ++r) {
            const int y = gy0 + int(r * cellH);
            QColor rc = kSelfColors[r % 9];
            if (light && rc.lightnessF() > 0.48) rc = rc.darker(155);
            p->setPen(rc);
            p->drawText(QRect(cx + 4, y, rowLblW, int(cellH)),
                        wideRowLbl ? (Qt::AlignRight | Qt::AlignVCenter) : Qt::AlignCenter,
                        labelFor(r, wideRowLbl));

            const QVariantList rVals = (r < bySource.size()) ? bySource[r].toList() : QVariantList();
            for (int s = 0; s < nCols; ++s) {
                const int x = gx0 + int(s * cellW);
                const QRect cellRect(x + 1, y + 1, std::max(4, int(cellW) - 2), std::max(4, int(cellH) - 2));

                if (s < K && s == r) {
                    p->fillRect(cellRect, diagBg);
                    p->setPen(inkMuted);
                    p->drawText(cellRect, Qt::AlignCenter, "·");
                    continue;
                }

                double val = 0.0;
                if (s < K && s < rVals.size()) {
                    val = rVals[s].toDouble();
                } else if (s == K && r < nullList.size()) {
                    val = nullList[r].toDouble();
                }
                val = std::clamp(val, 0.0, 1.0);

                QColor base = (s < K) ? kSelfColors[s % 9] : QColor("#64748b");
                if (light && base.lightnessF() > 0.48) base = base.darker(145);
                const double t = std::min(1.0, val * 1.35);
                const QColor zeroCol = light ? QColor("#DFDED7") : QColor("#101521");
                QColor fill(
                    int(zeroCol.red() + (base.red() - zeroCol.red()) * t),
                    int(zeroCol.green() + (base.green() - zeroCol.green()) * t),
                    int(zeroCol.blue() + (base.blue() - zeroCol.blue()) * t)
                );
                p->fillRect(cellRect, fill);
                p->setPen(qGray(fill.rgb()) > 130 ? QColor("#141416") : QColor("#F2F2F5"));
                if (cellW >= 26 && cellH >= 14) {
                    p->drawText(cellRect, Qt::AlignCenter, QString::number(int(val * 100.0 + 0.5)));
                }
            }
        }
    }
    Q_UNUSED(acc);
}

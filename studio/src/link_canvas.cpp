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

void LinkMassCanvas::setAccent(const QString &c) {
    if (m_accent == c)
        return;
    m_accent = c;
    emit dataChanged();
    update();
}

void LinkMassCanvas::paint(QPainter *p) {
    const int W = int(width());
    const int H = int(height());
    if (W <= 10 || H <= 10)
        return;

    p->fillRect(0, 0, W, H, QColor("#0d1017"));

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
        p->setPen(QColor("#6b7280"));
        p->drawText(QRect(0, 0, W, H), Qt::AlignCenter,
                    "Run WEAVE or SELVES probe to populate live StrandLink Attention Mass");
        return;
    }

    const int nCards = layers.size();
    const int cols = (W >= 780) ? 3 : ((W >= 460) ? 2 : 1);
    const int rows = (nCards + cols - 1) / cols;
    const int pad = 8;
    const int cardW = (W - pad * (cols + 1)) / cols;
    const int cardH = std::max(120, (H - pad * (rows + 1)) / rows);

    const int K = std::max(1, m_strandK);
    const QColor acc(m_accent);

    for (int idx = 0; idx < nCards; ++idx) {
        const int col = idx % cols;
        const int row = idx / cols;
        const int cx = pad + col * (cardW + pad);
        const int cy = pad + row * (cardH + pad);

        // Card background
        p->setPen(QPen(QColor("#1f2636"), 1));
        p->setBrush(QColor("#111622"));
        p->drawRoundedRect(cx, cy, cardW, cardH, 4, 4);

        const QString key = QString::number(layers[idx]);
        const QVariantMap entry = m_linkMass.value(key).toMap();
        const QVariantList bySource = entry.value("by_source").toList();
        const QVariantList nullList = entry.value("null").toList();
        const double writeSize = entry.value("write_size").toDouble();

        // Header
        QFont fHead("monospace");
        fHead.setPixelSize(10);
        fHead.setBold(true);
        p->setFont(fHead);
        p->setPen(QColor("#e5e7eb"));
        p->drawText(cx + 8, cy + 16, QString("LINK L%1").arg(layers[idx]));
        fHead.setBold(false);
        p->setFont(fHead);
        p->setPen(QColor("#7b8599"));
        p->drawText(cx + 8, cy + 16, cardW - 16, 14, Qt::AlignRight | Qt::AlignVCenter,
                    QString("gate %1").arg(writeSize, 0, 'f', 2));

        // Grid geometry: K rows (readers) x (K + 1) cols (sources S0..S_{K-1} + NULL)
        const int gx0 = cx + 26;
        const int gy0 = cy + 34;
        const int gw = cardW - 34;
        const int gh = cardH - 42;
        const int nCols = K + 1;
        const double cellW = double(gw) / nCols;
        const double cellH = double(gh) / K;

        QFont fSmall("monospace");
        fSmall.setPixelSize(9);
        p->setFont(fSmall);

        // Column headers
        for (int s = 0; s < nCols; ++s) {
            const int x = gx0 + int(s * cellW);
            p->setPen(s < K ? kSelfColors[s % 9] : QColor("#9ca3af"));
            const QString lbl = (s < K) ? QString("S%1").arg(s) : QString("Ø");
            p->drawText(QRect(x, cy + 20, int(cellW), 13), Qt::AlignCenter, lbl);
        }

        // Cells
        for (int r = 0; r < K; ++r) {
            const int y = gy0 + int(r * cellH);
            p->setPen(kSelfColors[r % 9]);
            p->drawText(QRect(cx + 4, y, 20, int(cellH)), Qt::AlignCenter, QString("S%1").arg(r));

            const QVariantList rVals = (r < bySource.size()) ? bySource[r].toList() : QVariantList();
            for (int s = 0; s < nCols; ++s) {
                const int x = gx0 + int(s * cellW);
                const QRect cellRect(x + 1, y + 1, std::max(4, int(cellW) - 2), std::max(4, int(cellH) - 2));

                if (s < K && s == r) {
                    // Self diagonal (links only read partners)
                    p->fillRect(cellRect, QColor("#181e2c"));
                    p->setPen(QColor("#374151"));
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
                QColor fill(
                    int(16 + (base.red() - 16) * std::min(1.0, val * 1.35)),
                    int(21 + (base.green() - 21) * std::min(1.0, val * 1.35)),
                    int(33 + (base.blue() - 33) * std::min(1.0, val * 1.35))
                );
                p->fillRect(cellRect, fill);
                p->setPen(val > 0.35 ? QColor("#0b0d12") : QColor("#cbd5e1"));
                if (cellW >= 26 && cellH >= 14) {
                    p->drawText(cellRect, Qt::AlignCenter, QString::number(int(val * 100.0 + 0.5)));
                }
            }
        }
    }
}

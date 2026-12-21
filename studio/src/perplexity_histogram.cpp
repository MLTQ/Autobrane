#include "perplexity_histogram.h"

#include <QFont>
#include <QHoverEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QVariantMap>

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPadLeft = 42.0;
constexpr double kPadRight = 12.0;
constexpr double kPadTop = 12.0;
constexpr double kPadBottom = 20.0;

QColor lerpColor(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor(
        int(std::round(a.red() + (b.red() - a.red()) * t)),
        int(std::round(a.green() + (b.green() - a.green()) * t)),
        int(std::round(a.blue() + (b.blue() - a.blue()) * t)),
        int(std::round(a.alpha() + (b.alpha() - a.alpha()) * t)));
}

QString sanitizeToken(QString s) {
    s.replace(QLatin1Char('\n'), QStringLiteral("\\n"));
    s.replace(QLatin1Char('\r'), QStringLiteral("\\r"));
    s.replace(QLatin1Char('\t'), QStringLiteral("\\t"));
    if (s.size() > 24)
        s = s.left(23) + QStringLiteral("…");
    return s;
}

double niceLogTop(double maxPpl) {
    static constexpr double kSteps[] = {10.0, 20.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0, 10000.0};
    for (double s : kSteps) {
        if (maxPpl <= s * 0.92)
            return s;
    }
    return 10000.0;
}

}  // namespace

PerplexityHistogramItem::PerplexityHistogramItem(QQuickItem *parent)
    : QQuickPaintedItem(parent) {
    setAcceptHoverEvents(true);
    setAntialiasing(true);
}

void PerplexityHistogramItem::setAccentColor(const QColor &c) {
    if (m_accentColor == c) return;
    m_accentColor = c;
    emit styleChanged();
    update();
}

void PerplexityHistogramItem::setSecondaryColor(const QColor &c) {
    if (m_secondaryColor == c) return;
    m_secondaryColor = c;
    emit styleChanged();
    update();
}

void PerplexityHistogramItem::setBgColor(const QColor &c) {
    if (m_bgColor == c) return;
    m_bgColor = c;
    emit styleChanged();
    update();
}

void PerplexityHistogramItem::setBorderColor(const QColor &c) {
    if (m_borderColor == c) return;
    m_borderColor = c;
    emit styleChanged();
    update();
}

void PerplexityHistogramItem::setMaxTokens(int n) {
    n = std::clamp(n, 32, 4096);
    if (m_maxTokens == n) return;
    m_maxTokens = n;
    while (static_cast<int>(m_bars.size()) > m_maxTokens)
        m_bars.pop_front();
    recomputeStats();
    emit dataChanged();
    update();
}

void PerplexityHistogramItem::clear() {
    m_bars.clear();
    m_totalEmitted = 0;
    m_meanPpl = 0.0;
    m_maxPpl = 0.0;
    m_lastPpl = 0.0;
    m_hoverIdx = -1;
    m_hoverInfo.clear();
    emit hoverChanged();
    emit dataChanged();
    update();
}

void PerplexityHistogramItem::pushToken(const QString &text, double ppl, double logprob,
                                        bool isThinking) {
    TokenBar b;
    b.text = text;
    b.ppl = std::isfinite(ppl) ? std::clamp(ppl, 1.0, 10000.0) : 1.0;
    b.logprob = std::isfinite(logprob) ? logprob : -std::log(b.ppl);
    b.isThinking = isThinking;
    b.seqIndex = ++m_totalEmitted;
    m_bars.push_back(std::move(b));
    while (static_cast<int>(m_bars.size()) > m_maxTokens)
        m_bars.pop_front();
    recomputeStats();
    emit dataChanged();
    update();
}

void PerplexityHistogramItem::setTokensFromList(const QVariantList &tokens, int totalEmittedHint) {
    const int n = tokens.size();
    const int keepStart = std::max(0, n - m_maxTokens);
    const int kept = n - keepStart;
    const int total = totalEmittedHint >= kept ? totalEmittedHint : n;

    // Fast path: skip repaint if identical length, total, and tail values
    if (kept == static_cast<int>(m_bars.size()) && total == m_totalEmitted) {
        if (kept == 0)
            return;
        const QVariantMap tail = tokens.last().toMap();
        const double tailPpl = std::clamp(tail.value(QStringLiteral("ppl"), 1.0).toDouble(), 1.0, 10000.0);
        if (std::abs(tailPpl - m_bars.back().ppl) < 1e-4 &&
            tail.value(QStringLiteral("text")).toString() == m_bars.back().text) {
            return;
        }
    }

    m_bars.clear();
    const int baseSeq = std::max(1, total - kept + 1);
    for (int i = keepStart; i < n; ++i) {
        const QVariantMap m = tokens.at(i).toMap();
        TokenBar b;
        b.text = m.value(QStringLiteral("text")).toString();
        const double rawPpl = m.value(QStringLiteral("ppl"), 1.0).toDouble();
        b.ppl = std::isfinite(rawPpl) ? std::clamp(rawPpl, 1.0, 10000.0) : 1.0;
        b.logprob = m.value(QStringLiteral("logprob"), -std::log(b.ppl)).toDouble();
        b.isThinking = m.value(QStringLiteral("is_thinking"), false).toBool();
        b.seqIndex = baseSeq + (i - keepStart);
        m_bars.push_back(std::move(b));
    }
    m_totalEmitted = total;
    if (m_hoverIdx >= static_cast<int>(m_bars.size()))
        m_hoverIdx = -1;
    recomputeStats();
    emit dataChanged();
    update();
}

void PerplexityHistogramItem::recomputeStats() {
    if (m_bars.empty()) {
        m_meanPpl = 0.0;
        m_maxPpl = 0.0;
        m_lastPpl = 0.0;
        return;
    }
    double sumLog = 0.0;
    double mx = 1.0;
    for (const auto &b : m_bars) {
        sumLog += std::log(std::max(1.0, b.ppl));
        if (b.ppl > mx) mx = b.ppl;
    }
    m_meanPpl = std::exp(sumLog / static_cast<double>(m_bars.size()));
    m_maxPpl = mx;
    m_lastPpl = m_bars.back().ppl;
}

void PerplexityHistogramItem::updateHoverAt(const QPointF &pos) {
    const double plotW = width() - kPadLeft - kPadRight;
    const double plotH = height() - kPadTop - kPadBottom;
    if (m_bars.empty() || plotW <= 4.0 || plotH <= 4.0 ||
        pos.x() < kPadLeft || pos.x() > kPadLeft + plotW ||
        pos.y() < kPadTop || pos.y() > kPadTop + plotH) {
        if (m_hoverIdx != -1) {
            m_hoverIdx = -1;
            m_hoverInfo.clear();
            emit hoverChanged();
            update();
        }
        return;
    }
    const double frac = (pos.x() - kPadLeft) / plotW;
    const int idx = std::clamp(int(frac * static_cast<double>(m_bars.size())), 0,
                               static_cast<int>(m_bars.size()) - 1);
    m_hoverPos = pos;
    if (idx != m_hoverIdx) {
        m_hoverIdx = idx;
        const auto &b = m_bars[static_cast<std::size_t>(idx)];
        const double probPct = std::clamp(100.0 / std::max(1.0, b.ppl), 0.01, 100.0);
        m_hoverInfo = QStringLiteral("#%1 · \"%2\" · PPL %3 · p=%4% · %5")
                          .arg(b.seqIndex)
                          .arg(sanitizeToken(b.text))
                          .arg(b.ppl, 0, 'f', b.ppl < 10.0 ? 2 : 1)
                          .arg(probPct, 0, 'f', probPct < 10.0 ? 1 : 0)
                          .arg(b.isThinking ? QStringLiteral("THINK") : QStringLiteral("OUT"));
        emit hoverChanged();
        update();
    }
}

void PerplexityHistogramItem::hoverMoveEvent(QHoverEvent *event) {
    updateHoverAt(event->position());
}

void PerplexityHistogramItem::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoverIdx != -1) {
        m_hoverIdx = -1;
        m_hoverInfo.clear();
        emit hoverChanged();
        update();
    }
}

void PerplexityHistogramItem::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 32.0 || H < 32.0) return;

    p->setRenderHint(QPainter::Antialiasing, true);

    // Recessed plot background
    p->setPen(QPen(m_borderColor, 1.0));
    p->setBrush(m_bgColor);
    p->drawRoundedRect(QRectF(0.5, 0.5, W - 1.0, H - 1.0), 4.0, 4.0);

    const double plotL = kPadLeft;
    const double plotT = kPadTop;
    const double plotW = std::max(10.0, W - kPadLeft - kPadRight);
    const double plotH = std::max(10.0, H - kPadTop - kPadBottom);
    const double plotB = plotT + plotH;

    QFont mono(QStringLiteral("monospace"));
    mono.setPixelSize(9);
    p->setFont(mono);

    const double yTop = niceLogTop(std::max(4.0, m_maxPpl));
    const double logTop = std::log(yTop);
    auto pplToY = [&](double ppl) -> double {
        const double v = std::clamp(ppl, 1.0, yTop);
        const double norm = std::log(v) / logTop;
        return plotB - norm * plotH;
    };

    // Subtle log-scale horizontal gridlines & Y ticks
    static constexpr double kTicks[] = {1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1000.0};
    for (double tk : kTicks) {
        if (tk > yTop * 1.001) break;
        const double y = pplToY(tk);
        // Skip overly dense ticks
        if (tk > 1.0 && tk < yTop && (plotB - y < 12.0 || y - plotT < 10.0)) continue;
        p->setPen(QPen(QColor(m_borderColor.red(), m_borderColor.green(), m_borderColor.blue(),
                              tk == 1.0 ? 140 : 68),
                       1.0, tk == 1.0 ? Qt::SolidLine : Qt::DotLine));
        p->drawLine(QPointF(plotL, y), QPointF(plotL + plotW, y));

        p->setPen(QColor(148, 163, 184, 175));
        p->drawText(QRectF(2.0, y - 6.0, kPadLeft - 6.0, 12.0), Qt::AlignRight | Qt::AlignVCenter,
                    QString::number(int(tk)));
    }

    if (m_bars.empty()) {
        p->setPen(QColor(148, 163, 184, 130));
        p->drawText(QRectF(plotL, plotT, plotW, plotH), Qt::AlignCenter,
                    tr("Awaiting output tokens — per-token perplexity histogram fills live (latest %1 tokens)")
                        .arg(m_maxTokens));
        return;
    }

    const int N = static_cast<int>(m_bars.size());
    const double stepW = plotW / static_cast<double>(N);
    const double gap = stepW >= 6.0 ? 1.5 : (stepW >= 2.5 ? 0.6 : 0.0);
    const double drawW = std::max(0.85, stepW - gap);
    const bool roundCaps = drawW >= 4.0;

    const QColor warnAmber(QStringLiteral("#F59E0B"));
    const QColor spikeCrimson(QStringLiteral("#F43F5E"));
    const QColor thinkBase = lerpColor(m_secondaryColor, QColor(QStringLiteral("#64748B")), 0.45);

    p->setPen(Qt::NoPen);
    for (int i = 0; i < N; ++i) {
        const auto &b = m_bars[static_cast<std::size_t>(i)];
        const double x = plotL + static_cast<double>(i) * stepW + gap * 0.5;
        const double rawY = pplToY(b.ppl);
        const double y = std::min(plotB - 3.0, rawY);  // Ensure PPL=1.00 baseline stays cleanly visible
        const double bh = std::max(3.0, plotB - y);

        // Color encodes token surprise while matching the active tab's theme
        QColor barCol = b.isThinking ? thinkBase : m_accentColor;
        if (b.ppl > 6.0) {
            const double t = std::clamp((std::log(b.ppl) - std::log(6.0)) / (std::log(40.0) - std::log(6.0)), 0.0, 1.0);
            barCol = lerpColor(warnAmber, spikeCrimson, t);
        } else if (b.ppl > 1.8) {
            const double t = std::clamp((std::log(b.ppl) - std::log(1.8)) / (std::log(6.0) - std::log(1.8)), 0.0, 1.0);
            barCol = lerpColor(barCol, warnAmber, t);
        }

        const bool isHov = (i == m_hoverIdx);
        if (isHov) {
            barCol = lerpColor(barCol, QColor(QStringLiteral("#FFFFFF")), 0.35);
        } else {
            barCol.setAlpha(b.isThinking ? 175 : 225);
        }

        p->setBrush(barCol);
        if (roundCaps) {
            p->drawRoundedRect(QRectF(x, y, drawW, bh), 1.6, 1.6);
        } else {
            p->drawRect(QRectF(x, y, drawW, bh));
        }
    }

    // Dashed Mean PPL reference line
    if (m_meanPpl >= 1.0) {
        const double my = std::clamp(pplToY(m_meanPpl), plotT + 2.0, plotB - 2.0);
        p->setPen(QPen(QColor(248, 250, 252, 145), 1.0, Qt::DashLine));
        p->drawLine(QPointF(plotL, my), QPointF(plotL + plotW, my));

        const QString mLbl = QStringLiteral("μ %1").arg(m_meanPpl, 0, 'f', m_meanPpl < 10.0 ? 2 : 1);
        const QRectF pill(plotL + plotW - 46.0, std::max(plotT + 1.0, my - 13.0), 44.0, 12.0);
        p->setPen(Qt::NoPen);
        p->setBrush(QColor(10, 14, 24, 190));
        p->drawRoundedRect(pill, 3.0, 3.0);
        p->setPen(QColor(226, 232, 240, 220));
        p->drawText(pill, Qt::AlignCenter, mLbl);
    }

    // Bottom X-axis token range labels
    const int firstSeq = m_bars.front().seqIndex;
    const int lastSeq = m_bars.back().seqIndex;
    p->setPen(QColor(148, 163, 184, 165));
    p->drawText(QRectF(plotL, plotB + 3.0, 90.0, 14.0), Qt::AlignLeft | Qt::AlignVCenter,
                QStringLiteral("tok #%1").arg(firstSeq));
    if (N > 2) {
        const int midSeq = m_bars[static_cast<std::size_t>(N / 2)].seqIndex;
        p->drawText(QRectF(plotL + plotW * 0.5 - 45.0, plotB + 3.0, 90.0, 14.0),
                    Qt::AlignCenter, QStringLiteral("tok #%1").arg(midSeq));
    }
    p->drawText(QRectF(plotL + plotW - 140.0, plotB + 3.0, 140.0, 14.0),
                Qt::AlignRight | Qt::AlignVCenter,
                QStringLiteral("tok #%1 (%2/%3)").arg(lastSeq).arg(N).arg(m_maxTokens));

    // Hover hairline & floating token readout pill
    if (m_hoverIdx >= 0 && m_hoverIdx < N) {
        const double hx = plotL + (static_cast<double>(m_hoverIdx) + 0.5) * stepW;
        p->setPen(QPen(QColor(255, 255, 255, 130), 1.0));
        p->drawLine(QPointF(hx, plotT), QPointF(hx, plotB));

        const QFontMetricsF fm(mono);
        const double pillW = std::min(plotW - 8.0, fm.horizontalAdvance(m_hoverInfo) + 16.0);
        double pillX = hx + 8.0;
        if (pillX + pillW > plotL + plotW)
            pillX = hx - pillW - 8.0;
        pillX = std::clamp(pillX, plotL + 2.0, std::max(plotL + 2.0, plotL + plotW - pillW));
        const QRectF pillRect(pillX, plotT + 3.0, pillW, 18.0);
        p->setPen(QPen(m_accentColor, 1.0));
        p->setBrush(QColor(8, 11, 20, 232));
        p->drawRoundedRect(pillRect, 4.0, 4.0);
        p->setPen(QColor(248, 250, 252));
        p->drawText(pillRect.adjusted(6.0, 0.0, -6.0, 0.0), Qt::AlignVCenter | Qt::AlignLeft, m_hoverInfo);
    }
}

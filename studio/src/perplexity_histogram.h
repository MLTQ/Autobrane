#pragma once

#include <QColor>
#include <QQuickPaintedItem>
#include <QString>
#include <QVariantList>

#include <deque>

class PerplexityHistogramItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY styleChanged)
    Q_PROPERTY(QColor secondaryColor READ secondaryColor WRITE setSecondaryColor NOTIFY styleChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY styleChanged)
    Q_PROPERTY(QColor borderColor READ borderColor WRITE setBorderColor NOTIFY styleChanged)
    Q_PROPERTY(int maxTokens READ maxTokens WRITE setMaxTokens NOTIFY dataChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY dataChanged)
    Q_PROPERTY(int totalEmitted READ totalEmitted NOTIFY dataChanged)
    Q_PROPERTY(double meanPpl READ meanPpl NOTIFY dataChanged)
    Q_PROPERTY(double maxPpl READ maxPpl NOTIFY dataChanged)
    Q_PROPERTY(double lastPpl READ lastPpl NOTIFY dataChanged)
    Q_PROPERTY(QString hoverInfo READ hoverInfo NOTIFY hoverChanged)

public:
    explicit PerplexityHistogramItem(QQuickItem *parent = nullptr);

    QColor accentColor() const { return m_accentColor; }
    void setAccentColor(const QColor &c);

    QColor secondaryColor() const { return m_secondaryColor; }
    void setSecondaryColor(const QColor &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    QColor borderColor() const { return m_borderColor; }
    void setBorderColor(const QColor &c);

    int maxTokens() const { return m_maxTokens; }
    void setMaxTokens(int n);

    int tokenCount() const { return static_cast<int>(m_bars.size()); }
    int totalEmitted() const { return m_totalEmitted; }
    double meanPpl() const { return m_meanPpl; }
    double maxPpl() const { return m_maxPpl; }
    double lastPpl() const { return m_lastPpl; }
    QString hoverInfo() const { return m_hoverInfo; }

    Q_INVOKABLE void clear();
    Q_INVOKABLE void pushToken(const QString &text, double ppl, double logprob,
                               bool isThinking = false);
    Q_INVOKABLE void setTokensFromList(const QVariantList &tokens, int totalEmittedHint = -1);

    void paint(QPainter *painter) override;

signals:
    void styleChanged();
    void dataChanged();
    void hoverChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;

private:
    struct TokenBar {
        QString text;
        double ppl = 1.0;
        double logprob = 0.0;
        bool isThinking = false;
        int seqIndex = 0;
    };

    void recomputeStats();
    void updateHoverAt(const QPointF &pos);

    QColor m_accentColor = QColor(QStringLiteral("#A855F7"));
    QColor m_secondaryColor = QColor(QStringLiteral("#C084FC"));
    QColor m_bgColor = QColor(QStringLiteral("#0D0818"));
    QColor m_borderColor = QColor(QStringLiteral("#2A1D47"));

    int m_maxTokens = 1000;
    int m_totalEmitted = 0;
    double m_meanPpl = 0.0;
    double m_maxPpl = 0.0;
    double m_lastPpl = 0.0;

    std::deque<TokenBar> m_bars;

    int m_hoverIdx = -1;
    QPointF m_hoverPos;
    QString m_hoverInfo;
};

#pragma once

#include <QColor>
#include <QQuickPaintedItem>
#include <QVariantMap>

// Renders per-layer Kotodama StrandLink attention mass matrices (reader -> partner + null slot).
class LinkMassCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QVariantMap linkMass READ linkMass WRITE setLinkMass NOTIFY dataChanged)
    Q_PROPERTY(int strandK READ strandK WRITE setStrandK NOTIFY dataChanged)
    Q_PROPERTY(QStringList aliases READ aliases WRITE setAliases NOTIFY dataChanged)
    Q_PROPERTY(QString accent READ accent WRITE setAccent NOTIFY dataChanged)
    Q_PROPERTY(QColor bgColor READ bgColor WRITE setBgColor NOTIFY dataChanged)

public:
    explicit LinkMassCanvas(QQuickItem *parent = nullptr);

    QVariantMap linkMass() const { return m_linkMass; }
    void setLinkMass(const QVariantMap &v);

    int strandK() const { return m_strandK; }
    void setStrandK(int k);

    QStringList aliases() const { return m_aliases; }
    void setAliases(const QStringList &a);

    QString accent() const { return m_accent; }
    void setAccent(const QString &c);

    QColor bgColor() const { return m_bgColor; }
    void setBgColor(const QColor &c);

    void paint(QPainter *painter) override;

signals:
    void dataChanged();

private:
    QVariantMap m_linkMass;
    int m_strandK = 5;
    QStringList m_aliases;
    QString m_accent = "#a78bfa";
    QColor m_bgColor{QStringLiteral("#DAD9D2")};
};

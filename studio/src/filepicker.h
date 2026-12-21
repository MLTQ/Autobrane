#pragma once

#include <QObject>
#include <QString>

class FilePicker : public QObject {
    Q_OBJECT

public:
    explicit FilePicker(QObject *parent = nullptr) : QObject(parent) {}
    ~FilePicker() override = default;

    Q_INVOKABLE virtual void openFile(const QString &title, const QString &tag = {}) = 0;
    Q_INVOKABLE virtual void savePng(const QString &title, const QString &suggestedName) = 0;

signals:
    void openSelected(const QString &path, const QString &tag);
    void saveSelected(const QString &path);
    void failed(const QString &message);
};

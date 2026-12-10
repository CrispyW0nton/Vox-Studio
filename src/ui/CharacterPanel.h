#pragma once

#include <QJsonObject>
#include <QString>
#include <QWidget>

#include <vector>

class QLabel;
class QListWidget;
class QScrollArea;
class QVBoxLayout;

namespace voxstudio::ui {

// Browses voice personality profiles built by the personality engine (personality/vox_personality):
// who the character is, how they measurably talk, and one delivery recipe per emotion.
class CharacterPanel final : public QWidget {
    Q_OBJECT

public:
    explicit CharacterPanel(QWidget* parent = nullptr);

    [[nodiscard]] QString folder() const { return m_folder; }

signals:
    // delivery = one of Vox's twelve native take deliveries; instruction = the recipe's VoxCPM instruction.
    void useRecipeRequested(const QString& character, const QString& delivery, const QString& instruction);

private:
    struct Entry {
        QString key;
        QString name;
        QString game;
        QString path;
        QJsonObject profile;
    };

    void chooseFolder();
    void loadFolder(const QString& folder);
    void loadSample();
    void showCharacter(int row);
    void clearDetail();

    QString m_folder;
    std::vector<Entry> m_entries;
    QLabel* m_folderLabel{nullptr};
    QListWidget* m_list{nullptr};
    QScrollArea* m_scroll{nullptr};
    QWidget* m_detail{nullptr};
    QVBoxLayout* m_detailLayout{nullptr};
};

} // namespace voxstudio::ui

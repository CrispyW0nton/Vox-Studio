#pragma once

#include <QString>
#include <QWidget>

class QAbstractItemModel;
class QLabel;
class QListView;
class QModelIndex;
class QStackedWidget;

namespace voxstudio::ui {

// Landing page: generated hero artwork, the main jobs as large cards, recent projects and the workflow.
class HomePanel final : public QWidget {
    Q_OBJECT

public:
    explicit HomePanel(QWidget* parent = nullptr);

    void setRecentProjectsModel(QAbstractItemModel* model);
    void setProjectName(const QString& name);

signals:
    void newProjectRequested();
    void openProjectRequested();
    void recentProjectActivated(const QModelIndex& index);
    void pageRequested(const QString& pageId);

private:
    void updateRecentEmptyState();

    QListView* m_recentList{nullptr};
    QLabel* m_recentEmpty{nullptr};
    QLabel* m_projectLabel{nullptr};
    QAbstractItemModel* m_recentModel{nullptr};
};

} // namespace voxstudio::ui

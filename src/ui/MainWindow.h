#pragma once

#include "core/Project.h"
#include "db/ProjectRepository.h"
#include "ui/RecentProjectsModel.h"

#include <QMainWindow>
#include <QStringList>

#include <memory>
#include <optional>

class QAction;
class QMenu;
class QLabel;
class QModelIndex;
class QListWidget;
class QStackedWidget;
class QCloseEvent;

namespace voxstudio::ui {

class CharacterPanel;
class HomePanel;
class ProjectHud;
class LiveMicPanel;
class ScriptViewerPanel;
class TextToSpeechPanel;
class TimelinePanel;
class VoiceLibraryPanel;
class VoiceLabPanel;

class MainWindow final : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

protected:
    void closeEvent(QCloseEvent* event) override;

private:
    void createMenus();
    void createProjectHud();
    void createWorkspace();
    void addPage(const QString& id, const QString& title, int glyph, QWidget* page);
    void showPage(const QString& id);
    void setCurrentProject(core::Project project);
    void setDirty(bool isDirty);
    void updateWindowTitle();
    void updateProjectHud();
    void updateWorkspaceProjectText();
    void showError(const QString& title, const core::Error& error);
    void refreshCurrentProjectFromDisk();

    void createProject();
    void openProject();
    void openRecentProject(const QModelIndex& index);
    void saveProject();
    void showSettings();
    void promptForApiKeyIfMissing();

    db::ProjectRepository m_projectRepository;
    std::unique_ptr<RecentProjectsModel> m_recentProjectsModel;
    std::optional<core::Project> m_currentProject;
    ProjectHud* m_projectHud{nullptr};
    LiveMicPanel* m_liveMicPanel{nullptr};
    ScriptViewerPanel* m_scriptViewerPanel{nullptr};
    TextToSpeechPanel* m_textToSpeechPanel{nullptr};
    TimelinePanel* m_timelinePanel{nullptr};
    VoiceLibraryPanel* m_voiceLibraryPanel{nullptr};
    VoiceLabPanel* m_voiceLabPanel{nullptr};
    HomePanel* m_homePanel{nullptr};
    CharacterPanel* m_characterPanel{nullptr};
    QListWidget* m_nav{nullptr};
    QStackedWidget* m_pages{nullptr};
    QStringList m_pageIds;
    QAction* m_saveAction{nullptr};
    QMenu* m_viewMenu{nullptr};
    bool m_isDirty{false};
    bool m_promptedForApiKey{false};
};

} // namespace voxstudio::ui

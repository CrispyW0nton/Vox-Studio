#include "ui/MainWindow.h"
#include "ui/VoiceLabPanel.h"
#include <QCloseEvent>

#include "ui/CharacterPanel.h"
#include "ui/HomePanel.h"
#include "ui/NewProjectWizard.h"
#include "ui/Theme.h"
#include "ui/LiveMicPanel.h"
#include "ui/ProjectHud.h"
#include "ui/ScriptViewerPanel.h"
#include "ui/SettingsDialog.h"
#include "ui/TextToSpeechPanel.h"
#include "ui/TimelinePanel.h"
#include "ui/VoiceLibraryPanel.h"

#include <QAction>
#include <QDockWidget>
#include <QFrame>
#include <QHBoxLayout>
#include <QListWidget>
#include <QStackedWidget>
#include <QVBoxLayout>
#include <QFileDialog>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPushButton>
#include <QString>
#include <QStatusBar>
#include <QTimer>

#include <memory>

namespace voxstudio::ui {

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent) {
    m_recentProjectsModel = std::make_unique<RecentProjectsModel>();

    createMenus();
    createWorkspace();
    createProjectHud();
    updateWindowTitle();
    QTimer::singleShot(0, this, &MainWindow::promptForApiKeyIfMissing);
    resize(1440, 900);
    setMinimumSize(1080, 700);
}

MainWindow::~MainWindow() = default;

void MainWindow::createMenus() {
    QMenu* fileMenu = menuBar()->addMenu(QStringLiteral("&File"));

    QAction* newAction = fileMenu->addAction(QStringLiteral("&New Project..."));
    connect(newAction, &QAction::triggered, this, &MainWindow::createProject);

    QAction* openAction = fileMenu->addAction(QStringLiteral("&Open Project..."));
    connect(openAction, &QAction::triggered, this, &MainWindow::openProject);

    m_saveAction = fileMenu->addAction(QStringLiteral("&Save"));
    m_saveAction->setEnabled(false);
    connect(m_saveAction, &QAction::triggered, this, &MainWindow::saveProject);

    QAction* settingsAction = fileMenu->addAction(QStringLiteral("Se&ttings..."));
    connect(settingsAction, &QAction::triggered, this, &MainWindow::showSettings);

    fileMenu->addSeparator();

    QAction* exitAction = fileMenu->addAction(QStringLiteral("E&xit"));
    connect(exitAction, &QAction::triggered, this, &QWidget::close);

    m_viewMenu = menuBar()->addMenu(QStringLiteral("&View"));
}

void MainWindow::createProjectHud() {
    auto dock = std::make_unique<QDockWidget>(QStringLiteral("Project HUD"), this);
    dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);

    auto hud = std::make_unique<ProjectHud>(dock.get());
    m_projectHud = hud.get();
    m_projectHud->setRecentProjectsModel(m_recentProjectsModel.get());

    connect(m_projectHud, &ProjectHud::newProjectRequested, this, &MainWindow::createProject);
    connect(m_projectHud, &ProjectHud::openProjectRequested, this, &MainWindow::openProject);
    connect(m_projectHud, &ProjectHud::saveProjectRequested, this, &MainWindow::saveProject);
    connect(m_projectHud, &ProjectHud::recentProjectActivated, this,
            &MainWindow::openRecentProject);

    dock->setWidget(hud.release());
    addDockWidget(Qt::RightDockWidgetArea, dock.get());
    m_viewMenu->addAction(dock->toggleViewAction());
    dock->hide();
    dock.release();
}

void MainWindow::createWorkspace() {
    auto* shell = new QWidget(this);
    auto* shellLayout = new QHBoxLayout(shell);
    shellLayout->setContentsMargins(0, 0, 0, 0);
    shellLayout->setSpacing(0);

    // Navigation rail: brand, one entry per page, settings at the bottom.
    auto* rail = new QFrame(shell);
    rail->setObjectName(QStringLiteral("NavRail"));
    rail->setFixedWidth(232);
    auto* railLayout = new QVBoxLayout(rail);
    railLayout->setContentsMargins(0, 18, 0, 14);
    railLayout->setSpacing(10);
    auto* brand = new QHBoxLayout();
    brand->setContentsMargins(20, 0, 16, 8);
    brand->setSpacing(10);
    auto* logo = new QLabel(rail);
    logo->setPixmap(theme::art(QStringLiteral("app_icon"))
                        .scaled(40, 40, Qt::KeepAspectRatio, Qt::SmoothTransformation));
    brand->addWidget(logo);
    auto* brandText = new QVBoxLayout();
    brandText->setSpacing(0);
    auto* name = new QLabel(QStringLiteral("Vox Studio"), rail);
    name->setObjectName(QStringLiteral("NavBrand"));
    auto* tagline = new QLabel(QStringLiteral("Character voice studio"), rail);
    tagline->setObjectName(QStringLiteral("NavTagline"));
    brandText->addWidget(name);
    brandText->addWidget(tagline);
    brand->addLayout(brandText, 1);
    railLayout->addLayout(brand);

    m_nav = new QListWidget(rail);
    m_nav->setObjectName(QStringLiteral("NavList"));
    m_nav->setIconSize(QSize(20, 20));
    m_nav->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    m_nav->setCursor(Qt::PointingHandCursor);
    railLayout->addWidget(m_nav, 1);

    auto* settings = new QPushButton(theme::icon(theme::Glyph::Settings), QStringLiteral("Settings"), rail);
    settings->setProperty("variant", QStringLiteral("ghost"));
    settings->setStyleSheet(QStringLiteral("text-align: left; padding: 10px 22px;"));
    connect(settings, &QPushButton::clicked, this, &MainWindow::showSettings);
    railLayout->addWidget(settings);
    shellLayout->addWidget(rail);

    auto* host = new QFrame(shell);
    host->setObjectName(QStringLiteral("PageHost"));
    auto* hostLayout = new QVBoxLayout(host);
    hostLayout->setContentsMargins(0, 0, 0, 0);
    m_pages = new QStackedWidget(host);
    hostLayout->addWidget(m_pages);
    shellLayout->addWidget(host, 1);

    m_homePanel = new HomePanel(m_pages);
    m_homePanel->setRecentProjectsModel(m_recentProjectsModel.get());
    connect(m_homePanel, &HomePanel::newProjectRequested, this, &MainWindow::createProject);
    connect(m_homePanel, &HomePanel::openProjectRequested, this, &MainWindow::openProject);
    connect(m_homePanel, &HomePanel::recentProjectActivated, this, &MainWindow::openRecentProject);
    connect(m_homePanel, &HomePanel::pageRequested, this, &MainWindow::showPage);
    addPage(QStringLiteral("home"), QStringLiteral("Home"), static_cast<int>(theme::Glyph::Home), m_homePanel);

    m_characterPanel = new CharacterPanel(m_pages);
    addPage(QStringLiteral("characters"), QStringLiteral("Characters"), static_cast<int>(theme::Glyph::Characters),
            m_characterPanel);

    m_voiceLibraryPanel = new VoiceLibraryPanel(m_pages);
    connect(m_voiceLibraryPanel, &VoiceLibraryPanel::voiceCacheChanged, this,
            &MainWindow::refreshCurrentProjectFromDisk);
    addPage(QStringLiteral("voices"), QStringLiteral("Voices"), static_cast<int>(theme::Glyph::Voices),
            m_voiceLibraryPanel);

    m_scriptViewerPanel = new ScriptViewerPanel(m_pages);
    connect(m_scriptViewerPanel, &ScriptViewerPanel::scriptImported, this,
            &MainWindow::refreshCurrentProjectFromDisk);
    addPage(QStringLiteral("scripts"), QStringLiteral("Scripts"), static_cast<int>(theme::Glyph::Script),
            m_scriptViewerPanel);

    m_textToSpeechPanel = new TextToSpeechPanel(m_pages);
    addPage(QStringLiteral("tts"), QStringLiteral("Text to Speech"), static_cast<int>(theme::Glyph::Speech),
            m_textToSpeechPanel);
    connect(m_characterPanel, &CharacterPanel::useRecipeRequested, this,
            [this](const QString& character, const QString& delivery, const QString& instruction) {
                m_textToSpeechPanel->applyDirection(character, delivery, instruction);
                showPage(QStringLiteral("tts"));
            });

    m_voiceLabPanel = new VoiceLabPanel(m_pages);
    addPage(QStringLiteral("lab"), QStringLiteral("Voice Lab"), static_cast<int>(theme::Glyph::Lab),
            m_voiceLabPanel);

    m_timelinePanel = new TimelinePanel(m_pages);
    connect(m_timelinePanel, &TimelinePanel::sequenceChanged, this, &MainWindow::refreshCurrentProjectFromDisk);
    addPage(QStringLiteral("timeline"), QStringLiteral("Timeline"), static_cast<int>(theme::Glyph::Timeline),
            m_timelinePanel);

    m_liveMicPanel = new LiveMicPanel(m_pages);
    addPage(QStringLiteral("live"), QStringLiteral("Live Mic"), static_cast<int>(theme::Glyph::Mic), m_liveMicPanel);

    connect(m_nav, &QListWidget::currentRowChanged, m_pages, &QStackedWidget::setCurrentIndex);
    m_nav->setCurrentRow(0);
    setCentralWidget(shell);
}

void MainWindow::addPage(const QString& id, const QString& title, const int glyph, QWidget* page) {
    m_pageIds.append(id);
    m_pages->addWidget(page);
    auto* item = new QListWidgetItem(theme::icon(static_cast<theme::Glyph>(glyph), theme::kTextDim, Qt::white),
                                     title, m_nav);
    item->setSizeHint(QSize(180, 42));
}

void MainWindow::showPage(const QString& id) {
    const int index = static_cast<int>(m_pageIds.indexOf(id));
    if (index >= 0) {
        m_nav->setCurrentRow(index);
    }
}

void MainWindow::setCurrentProject(core::Project project) {
    m_currentProject = std::move(project);
    m_recentProjectsModel->addOrUpdate(*m_currentProject);
    setDirty(false);
    updateProjectHud();
    updateWorkspaceProjectText();
    if (m_voiceLibraryPanel != nullptr) {
        m_voiceLibraryPanel->setProject(m_currentProject);
    }
    if (m_scriptViewerPanel != nullptr) {
        m_scriptViewerPanel->setProject(m_currentProject);
    }
    if (m_textToSpeechPanel != nullptr) {
        m_textToSpeechPanel->setProject(m_currentProject);
    }
    if (m_timelinePanel != nullptr) {
        m_timelinePanel->setProject(m_currentProject);
    }
    if (m_liveMicPanel != nullptr) {
        m_liveMicPanel->setProject(m_currentProject);
    }
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (m_voiceLabPanel && m_voiceLabPanel->isRunning()) {
        QMessageBox::information(this, QStringLiteral("Voice Lab is running"),
                                 QStringLiteral("Stop the Voice Lab render or wait for the preview to finish before closing Vox Studio."));
        event->ignore();
        return;
    }
    QMainWindow::closeEvent(event);
}

void MainWindow::setDirty(const bool isDirty) {
    m_isDirty = isDirty;
    const bool canSave = m_currentProject.has_value() && m_isDirty;
    if (m_saveAction != nullptr) {
        m_saveAction->setEnabled(canSave);
    }
    if (m_projectHud != nullptr) {
        m_projectHud->setDirty(canSave);
    }
    updateWindowTitle();
}

void MainWindow::updateWindowTitle() {
    QString title = QStringLiteral("Vox Studio");
    if (m_currentProject.has_value()) {
        title += QStringLiteral(" - ");
        title += QString::fromStdString(m_currentProject->name());
        if (m_isDirty) {
            title += QStringLiteral("*");
        }
    }
    setWindowTitle(title);
}

void MainWindow::updateProjectHud() {
    if (m_projectHud == nullptr) {
        return;
    }

    m_projectHud->setProject(m_currentProject.has_value() ? &(*m_currentProject) : nullptr);
    m_projectHud->setDirty(m_currentProject.has_value() && m_isDirty);
}

void MainWindow::updateWorkspaceProjectText() {
    if (m_homePanel == nullptr) {
        return;
    }
    m_homePanel->setProjectName(m_currentProject.has_value()
                                    ? QString::fromStdString(m_currentProject->name())
                                    : QString());
}

void MainWindow::showError(const QString& title, const core::Error& error) {
    QMessageBox::critical(this, title, QString::fromStdString(error.message));
}

void MainWindow::refreshCurrentProjectFromDisk() {
    if (!m_currentProject.has_value()) {
        return;
    }

    auto refreshedProject = m_projectRepository.openProject(m_currentProject->rootPath());
    if (!refreshedProject) {
        showError(QStringLiteral("Refresh Project"), refreshedProject.error());
        return;
    }

    m_currentProject = std::move(refreshedProject).value();
    updateProjectHud();
    updateWorkspaceProjectText();
    updateWindowTitle();
    if (m_scriptViewerPanel != nullptr) {
        m_scriptViewerPanel->setProject(m_currentProject);
    }
    if (m_textToSpeechPanel != nullptr) {
        m_textToSpeechPanel->setProject(m_currentProject);
    }
    if (m_timelinePanel != nullptr) {
        m_timelinePanel->setProject(m_currentProject);
    }
    if (m_liveMicPanel != nullptr) {
        m_liveMicPanel->setProject(m_currentProject);
    }
}

void MainWindow::createProject() {
    NewProjectWizard wizard{this};
    if (wizard.exec() != QDialog::Accepted) {
        return;
    }

    auto project = m_projectRepository.createProject(wizard.projectDirectory(),
                                                     wizard.projectName().toStdString());
    if (!project) {
        showError(QStringLiteral("New Project"), project.error());
        return;
    }

    setCurrentProject(std::move(project).value());
    statusBar()->showMessage(QStringLiteral("Project created"), 3000);
}

void MainWindow::openProject() {
    const QString directory =
        QFileDialog::getExistingDirectory(this, QStringLiteral("Open Vox Project"));
    if (directory.isEmpty()) {
        return;
    }

    auto project = m_projectRepository.openProject(std::filesystem::path{directory.toStdString()});
    if (!project) {
        showError(QStringLiteral("Open Project"), project.error());
        return;
    }

    setCurrentProject(std::move(project).value());
    statusBar()->showMessage(QStringLiteral("Project opened"), 3000);
}

void MainWindow::openRecentProject(const QModelIndex& index) {
    const auto recentProject = m_recentProjectsModel->projectAt(index);
    if (!recentProject.has_value()) {
        return;
    }

    auto project = m_projectRepository.openProject(
        std::filesystem::path{recentProject->path.toStdString()});
    if (!project) {
        showError(QStringLiteral("Open Recent Project"), project.error());
        return;
    }

    setCurrentProject(std::move(project).value());
    statusBar()->showMessage(QStringLiteral("Project opened"), 3000);
}

void MainWindow::saveProject() {
    if (!m_currentProject.has_value()) {
        return;
    }

    auto savedProject = m_projectRepository.saveProject(*m_currentProject);
    if (!savedProject) {
        showError(QStringLiteral("Save Project"), savedProject.error());
        return;
    }

    setCurrentProject(std::move(savedProject).value());
    statusBar()->showMessage(QStringLiteral("Project saved"), 3000);
}

void MainWindow::showSettings() {
    SettingsDialog dialog{this};
    dialog.exec();
}

void MainWindow::promptForApiKeyIfMissing() {
    if (m_promptedForApiKey) {
        return;
    }

    m_promptedForApiKey = true;
    const secrets::DpapiVault vault;
    if (vault.hasElevenLabsApiKey()) {
        return;
    }

    SettingsDialog dialog{this};
    dialog.requireApiKeyBeforeUse();
    if (dialog.exec() != QDialog::Accepted) {
        close();
    }
}

} // namespace voxstudio::ui

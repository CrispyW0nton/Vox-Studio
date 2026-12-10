#include "ui/HomePanel.h"

#include "ui/Theme.h"

#include <QAbstractItemModel>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLinearGradient>
#include <QListView>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QScrollArea>
#include <QVBoxLayout>

#include <array>

namespace voxstudio::ui {
namespace {

QLabel* makeLabel(const QString& text, const char* role, QWidget* parent = nullptr) {
    auto* label = new QLabel(text, parent);
    label->setProperty("role", QString::fromLatin1(role));
    label->setWordWrap(true);
    return label;
}

// Cover-scaled generated artwork with a left fade so the headline stays readable.
class HeroBanner final : public QWidget {
public:
    explicit HeroBanner(QWidget* parent) : QWidget(parent), m_art(theme::art(QStringLiteral("hero"))) {
        setMinimumHeight(300);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    }

protected:
    // Scaling the artwork through a rounded, anti-aliased clip is expensive, so the banner is composed once per
    // size and every repaint (hover, scrolling, other windows passing over) only copies the cached pixmap.
    void paintEvent(QPaintEvent*) override {
        const qreal dpr = devicePixelRatioF();
        const QSize pixels = (QSizeF(size()) * dpr).toSize();
        if (m_cache.size() != pixels) {
            m_cache = QPixmap(pixels);
            m_cache.setDevicePixelRatio(dpr);
            m_cache.fill(Qt::transparent);
            QPainter c(&m_cache);
            paintBanner(c);
        }
        QPainter p(this);
        p.drawPixmap(0, 0, m_cache);
    }

private:
    void paintBanner(QPainter& p) const {
        p.setRenderHint(QPainter::Antialiasing);
        p.setRenderHint(QPainter::SmoothPixmapTransform);
        QPainterPath clip;
        clip.addRoundedRect(QRectF(rect()), 18, 18);
        p.setClipPath(clip);
        const QSizeF target = QSizeF(m_art.size()).scaled(size(), Qt::KeepAspectRatioByExpanding);
        const QRectF dst((width() - target.width()) / 2.0 + width() * 0.08, (height() - target.height()) / 2.0,
                         target.width(), target.height());
        p.fillRect(rect(), theme::kWindow);
        p.drawPixmap(dst, m_art, QRectF(m_art.rect()));
        QLinearGradient fade(0, 0, width(), 0);
        fade.setColorAt(0.0, QColor(11, 15, 26, 250));
        fade.setColorAt(0.42, QColor(11, 15, 26, 200));
        fade.setColorAt(0.75, QColor(11, 15, 26, 30));
        fade.setColorAt(1.0, QColor(11, 15, 26, 0));
        p.fillRect(rect(), fade);
        p.setClipping(false);
        p.setPen(QPen(theme::kBorder, 1));
        p.setBrush(Qt::NoBrush);
        p.drawRoundedRect(QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5), 18, 18);
    }

    QPixmap m_art;
    QPixmap m_cache;
};

// A large clickable card: icon, title and one line of explanation.
QPushButton* actionCard(theme::Glyph glyph, const QString& title, const QString& subtitle, const QColor& tint,
                        QWidget* parent) {
    auto* button = new QPushButton(parent);
    button->setProperty("variant", QStringLiteral("action"));
    button->setCursor(Qt::PointingHandCursor);
    // Height comes from the theme (QPushButton[variant="action"] min-height): a stylesheet min-height replaces
    // setMinimumHeight() when the style is applied, and the layout inside a button does not feed its size hint.
    button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Minimum);
    auto* layout = new QHBoxLayout(button);
    layout->setContentsMargins(16, 14, 16, 14);
    layout->setSpacing(14);
    auto* badge = new QLabel(button);
    badge->setFixedSize(44, 44);
    badge->setAlignment(Qt::AlignCenter);
    badge->setPixmap(theme::glyphPixmap(glyph, 24, tint));
    badge->setStyleSheet(QStringLiteral("background: rgba(%1,%2,%3,38); border-radius: 12px;")
                             .arg(tint.red())
                             .arg(tint.green())
                             .arg(tint.blue()));
    layout->addWidget(badge, 0, Qt::AlignTop);
    auto* text = new QVBoxLayout();
    text->setSpacing(3);
    text->addWidget(makeLabel(title, "h3", button));
    text->addWidget(makeLabel(subtitle, "muted", button));
    text->addStretch(1);
    layout->addLayout(text, 1);
    for (auto* child : button->findChildren<QLabel*>()) {
        child->setAttribute(Qt::WA_TransparentForMouseEvents);
    }
    return button;
}

} // namespace

HomePanel::HomePanel(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("HomePanel"));
    auto* outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    outer->addWidget(scroll);

    auto* page = new QWidget(scroll);
    auto* root = new QVBoxLayout(page);
    root->setContentsMargins(28, 24, 28, 28);
    root->setSpacing(22);
    scroll->setWidget(page);

    // Hero
    auto* hero = new HeroBanner(page);
    auto* heroLayout = new QVBoxLayout(hero);
    heroLayout->setContentsMargins(36, 34, 36, 34);
    heroLayout->setSpacing(10);
    heroLayout->addWidget(makeLabel(QStringLiteral("VOX STUDIO 2"), "eyebrow", hero));
    auto* headline = makeLabel(QStringLiteral("Every character,\nin their own voice."), "h1", hero);
    headline->setMaximumWidth(560);
    heroLayout->addWidget(headline);
    auto* pitch = makeLabel(
        QStringLiteral("Clone voices, measure how each character really talks, and direct new lines with "
                       "personality-aware delivery. Everything renders locally on your own GPU."),
        "body", hero);
    pitch->setMaximumWidth(520);
    heroLayout->addWidget(pitch);
    m_projectLabel = makeLabel(QStringLiteral("No project open"), "muted", hero);
    heroLayout->addWidget(m_projectLabel);
    heroLayout->addStretch(1);
    auto* heroButtons = new QHBoxLayout();
    heroButtons->setSpacing(10);
    auto* newButton = new QPushButton(theme::icon(theme::Glyph::Plus, Qt::white, Qt::white),
                                      QStringLiteral("New project"), hero);
    newButton->setProperty("variant", QStringLiteral("primary"));
    newButton->setMinimumHeight(40);
    newButton->setCursor(Qt::PointingHandCursor);
    auto* openButton = new QPushButton(theme::icon(theme::Glyph::Folder), QStringLiteral("Open project"), hero);
    openButton->setMinimumHeight(40);
    openButton->setCursor(Qt::PointingHandCursor);
    heroButtons->addWidget(newButton);
    heroButtons->addWidget(openButton);
    heroButtons->addStretch(1);
    heroLayout->addLayout(heroButtons);
    root->addWidget(hero);
    connect(newButton, &QPushButton::clicked, this, &HomePanel::newProjectRequested);
    connect(openButton, &QPushButton::clicked, this, &HomePanel::openProjectRequested);

    // What do you want to do?
    root->addWidget(makeLabel(QStringLiteral("What would you like to do?"), "h2", page));
    struct Card {
        theme::Glyph glyph;
        const char* title;
        const char* subtitle;
        const char* page;
        QColor tint;
    };
    const std::array<Card, 6> cards{{
        {theme::Glyph::Characters, "Characters", "Personality profiles and delivery recipes for each voice",
         "characters", theme::kViolet},
        {theme::Glyph::Speech, "Write lines", "Type a line, pick an emotion and render takes", "tts", theme::kCyan},
        {theme::Glyph::Voices, "Voices", "Clone, import and organise character voices", "voices", theme::kAmber},
        {theme::Glyph::Script, "Scripts", "Import Fountain, Ren'Py, Yarn, CSV or plain text", "scripts",
         theme::kGreen},
        {theme::Glyph::Lab, "Voice Lab", "Audition engines and compare takes side by side", "lab",
         QColor(0xF4, 0x72, 0xB6)},
        {theme::Glyph::Mic, "Live mic", "Perform in character in real time", "live", QColor(0x60, 0xA5, 0xFA)},
    }};
    auto* grid = new QGridLayout();
    grid->setHorizontalSpacing(14);
    grid->setVerticalSpacing(14);
    for (int i = 0; i < static_cast<int>(cards.size()); ++i) {
        const auto& c = cards[static_cast<std::size_t>(i)];
        auto* card = actionCard(c.glyph, QString::fromUtf8(c.title), QString::fromUtf8(c.subtitle), c.tint, page);
        const QString pageId = QString::fromLatin1(c.page);
        connect(card, &QPushButton::clicked, this, [this, pageId]() { emit pageRequested(pageId); });
        grid->addWidget(card, i / 3, i % 3);
    }
    root->addLayout(grid);

    // Recent projects + workflow side by side
    auto* lower = new QHBoxLayout();
    lower->setSpacing(14);

    auto* recentCard = new QFrame(page);
    recentCard->setProperty("role", QStringLiteral("card"));
    auto* recentLayout = new QVBoxLayout(recentCard);
    recentLayout->setContentsMargins(18, 16, 18, 16);
    recentLayout->setSpacing(10);
    recentLayout->addWidget(makeLabel(QStringLiteral("Recent projects"), "h3", recentCard));
    m_recentList = new QListView(recentCard);
    m_recentList->setMinimumHeight(170);
    m_recentList->setStyleSheet(QStringLiteral("QListView { background: transparent; border: 0; }"));
    m_recentList->setCursor(Qt::PointingHandCursor);
    recentLayout->addWidget(m_recentList, 1);
    m_recentEmpty = makeLabel(QStringLiteral("Projects you open appear here."), "muted", recentCard);
    recentLayout->addWidget(m_recentEmpty);
    connect(m_recentList, &QListView::activated, this, &HomePanel::recentProjectActivated);
    connect(m_recentList, &QListView::clicked, this, &HomePanel::recentProjectActivated);
    lower->addWidget(recentCard, 1);

    auto* flowCard = new QFrame(page);
    flowCard->setProperty("role", QStringLiteral("card"));
    auto* flowLayout = new QVBoxLayout(flowCard);
    flowLayout->setContentsMargins(18, 16, 18, 16);
    flowLayout->setSpacing(12);
    flowLayout->addWidget(makeLabel(QStringLiteral("How a line gets made"), "h3", flowCard));
    const std::array<std::pair<const char*, const char*>, 4> steps{{
        {"Capture", "Import a character's original lines or record your own."},
        {"Profile", "The personality engine measures pace, pitch, pauses and emotion."},
        {"Direct", "Each sentence gets the delivery that fits it, questions included."},
        {"Pick", "Takes are word-checked, compared to the character's average, then you listen."},
    }};
    for (int i = 0; i < static_cast<int>(steps.size()); ++i) {
        auto* row = new QHBoxLayout();
        row->setSpacing(12);
        auto* num = new QLabel(QString::number(i + 1), flowCard);
        num->setFixedSize(28, 28);
        num->setAlignment(Qt::AlignCenter);
        num->setStyleSheet(QStringLiteral("background: #2a2363; color: #ffffff; border-radius: 14px; font-weight: 700;"));
        row->addWidget(num, 0, Qt::AlignTop);
        auto* text = new QVBoxLayout();
        text->setSpacing(1);
        text->addWidget(makeLabel(QString::fromLatin1(steps[static_cast<std::size_t>(i)].first), "h3", flowCard));
        text->addWidget(makeLabel(QString::fromLatin1(steps[static_cast<std::size_t>(i)].second), "muted", flowCard));
        row->addLayout(text, 1);
        flowLayout->addLayout(row);
    }
    flowLayout->addStretch(1);
    lower->addWidget(flowCard, 1);
    root->addLayout(lower);
    root->addStretch(1);
}

void HomePanel::setRecentProjectsModel(QAbstractItemModel* model) {
    m_recentModel = model;
    m_recentList->setModel(model);
    if (model != nullptr) {
        connect(model, &QAbstractItemModel::rowsInserted, this, &HomePanel::updateRecentEmptyState);
        connect(model, &QAbstractItemModel::rowsRemoved, this, &HomePanel::updateRecentEmptyState);
        connect(model, &QAbstractItemModel::modelReset, this, &HomePanel::updateRecentEmptyState);
    }
    updateRecentEmptyState();
}

void HomePanel::setProjectName(const QString& name) {
    m_projectLabel->setText(name.isEmpty() ? QStringLiteral("No project open")
                                           : QStringLiteral("Current project: %1").arg(name));
}

void HomePanel::updateRecentEmptyState() {
    const bool empty = m_recentModel == nullptr || m_recentModel->rowCount() == 0;
    m_recentEmpty->setVisible(empty);
    m_recentList->setVisible(!empty);
}

} // namespace voxstudio::ui

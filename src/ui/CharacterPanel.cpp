#include "ui/CharacterPanel.h"

#include "ui/Theme.h"

#include <QClipboard>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QListWidget>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QSplitter>
#include <QStandardPaths>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>

namespace voxstudio::ui {
namespace {

constexpr auto kFolderKey = "personality/folder";
const QString kSampleFolder = QStringLiteral(":/samples/personality");

QLabel* label(const QString& text, const char* role, QWidget* parent) {
    auto* l = new QLabel(text, parent);
    l->setProperty("role", QString::fromLatin1(role));
    l->setWordWrap(true);
    return l;
}

QFrame* card(QWidget* parent, QVBoxLayout** layout, const QString& title = {}) {
    auto* frame = new QFrame(parent);
    frame->setProperty("role", QStringLiteral("card"));
    auto* l = new QVBoxLayout(frame);
    l->setContentsMargins(18, 16, 18, 16);
    l->setSpacing(10);
    if (!title.isEmpty()) {
        l->addWidget(label(title, "h3", frame));
    }
    *layout = l;
    return frame;
}

QJsonObject readJson(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return {};
    }
    return QJsonDocument::fromJson(file.readAll()).object();
}

double num(const QJsonValue& v, double fallback = std::nan("")) {
    return v.isDouble() ? v.toDouble() : fallback;
}

QString pct(double share) {
    return std::isnan(share) ? QStringLiteral("-") : QStringLiteral("%1%").arg(qRound(share * 100));
}

QString titleCase(QString s) {
    s.replace(QLatin1Char('_'), QLatin1Char(' '));
    if (!s.isEmpty()) {
        s[0] = s[0].toUpper();
    }
    return s;
}

// Rows of "label  ███████░░░  42%" bars, plus a single stacked overview strip on top.
class MixChart final : public QWidget {
public:
    MixChart(std::vector<std::pair<QString, double>> rows, QWidget* parent)
        : QWidget(parent), m_rows(std::move(rows)) {
        setMinimumHeight(30 + static_cast<int>(m_rows.size()) * 26);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const qreal w = width();
        // stacked strip
        qreal x = 0;
        const QRectF strip(0, 2, w, 12);
        QPainterPath clip;
        clip.addRoundedRect(strip, 6, 6);
        p.save();
        p.setClipPath(clip);
        p.fillRect(strip, theme::kRaised);
        for (const auto& [name, share] : m_rows) {
            const qreal seg = share * w;
            p.fillRect(QRectF(x, strip.top(), seg, strip.height()), theme::labelColor(name));
            x += seg;
        }
        p.restore();
        // rows
        QFont f = font();
        p.setFont(f);
        const qreal labelW = std::min<qreal>(130, w * 0.32);
        qreal y = 26;
        for (const auto& [name, share] : m_rows) {
            const QColor c = theme::labelColor(name);
            p.setPen(Qt::NoPen);
            p.setBrush(c);
            p.drawEllipse(QPointF(5, y + 9), 4, 4);
            p.setPen(theme::kText);
            p.drawText(QRectF(16, y, labelW - 16, 18), Qt::AlignVCenter | Qt::AlignLeft, titleCase(name));
            const QRectF track(labelW, y + 5, w - labelW - 48, 8);
            p.setPen(Qt::NoPen);
            p.setBrush(theme::kRaised);
            p.drawRoundedRect(track, 4, 4);
            p.setBrush(c);
            p.drawRoundedRect(QRectF(track.left(), track.top(), std::max<qreal>(4, track.width() * share), 8), 4, 4);
            p.setPen(theme::kTextDim);
            p.drawText(QRectF(w - 44, y, 44, 18), Qt::AlignVCenter | Qt::AlignRight, pct(share));
            y += 26;
        }
    }

private:
    std::vector<std::pair<QString, double>> m_rows;
};

std::vector<std::pair<QString, double>> shares(const QJsonObject& obj, bool nested) {
    std::vector<std::pair<QString, double>> rows;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        const double share = nested ? it.value().toObject().value(QStringLiteral("share")).toDouble()
                                    : it.value().toDouble();
        rows.emplace_back(it.key(), share);
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    if (rows.size() > 8) {
        rows.resize(8);
    }
    return rows;
}

QFrame* statTile(const QString& value, const QString& caption, const QColor& accent, QWidget* parent) {
    auto* tile = new QFrame(parent);
    tile->setProperty("role", QStringLiteral("tile"));
    auto* l = new QVBoxLayout(tile);
    l->setContentsMargins(14, 12, 14, 12);
    l->setSpacing(2);
    auto* v = label(value, "statValue", tile);
    v->setStyleSheet(QStringLiteral("color: %1;").arg(accent.name()));
    l->addWidget(v);
    l->addWidget(label(caption, "statLabel", tile));
    return tile;
}

QString findProfile(const QDir& dir) {
    auto files = dir.entryList({QStringLiteral("voice_personality*.json")}, QDir::Files, QDir::Name);
    if (files.isEmpty()) {
        return {};
    }
    // voice_personality.json (current) wins over versioned voice_personality_vNNN.json; else the newest version.
    if (files.contains(QStringLiteral("voice_personality.json"))) {
        return dir.filePath(QStringLiteral("voice_personality.json"));
    }
    return dir.filePath(files.last());
}

} // namespace

CharacterPanel::CharacterPanel(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("CharacterPanel"));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(28, 22, 28, 22);
    root->setSpacing(14);

    auto* header = new QHBoxLayout();
    auto* titles = new QVBoxLayout();
    titles->setSpacing(2);
    titles->addWidget(label(QStringLiteral("Characters"), "h1", this));
    m_folderLabel = label(QString(), "muted", this);
    titles->addWidget(m_folderLabel);
    header->addLayout(titles, 1);
    auto* sample = new QPushButton(theme::icon(theme::Glyph::Sparkle), QStringLiteral("Sample character"), this);
    sample->setProperty("variant", QStringLiteral("ghost"));
    auto* reload = new QPushButton(theme::icon(theme::Glyph::Refresh), QStringLiteral("Reload"), this);
    auto* choose = new QPushButton(theme::icon(theme::Glyph::Folder, Qt::white, Qt::white),
                                   QStringLiteral("Profiles folder..."), this);
    choose->setProperty("variant", QStringLiteral("primary"));
    header->addWidget(sample, 0, Qt::AlignBottom);
    header->addWidget(reload, 0, Qt::AlignBottom);
    header->addWidget(choose, 0, Qt::AlignBottom);
    root->addLayout(header);

    auto* splitter = new QSplitter(Qt::Horizontal, this);
    splitter->setHandleWidth(14);
    m_list = new QListWidget(splitter);
    m_list->setIconSize(QSize(40, 40));
    m_list->setMinimumWidth(240);
    m_list->setMaximumWidth(340);
    m_list->setSpacing(2);
    m_scroll = new QScrollArea(splitter);
    m_scroll->setWidgetResizable(true);
    m_scroll->setFrameShape(QFrame::NoFrame);
    clearDetail();
    splitter->addWidget(m_list);
    splitter->addWidget(m_scroll);
    splitter->setStretchFactor(1, 1);
    root->addWidget(splitter, 1);

    connect(choose, &QPushButton::clicked, this, &CharacterPanel::chooseFolder);
    connect(reload, &QPushButton::clicked, this, [this]() { loadFolder(m_folder); });
    connect(sample, &QPushButton::clicked, this, &CharacterPanel::loadSample);
    connect(m_list, &QListWidget::currentRowChanged, this, &CharacterPanel::showCharacter);

    QString folder = QSettings().value(QString::fromLatin1(kFolderKey)).toString();
    if (folder.isEmpty()) {
        folder = qEnvironmentVariable("VOX_PERSONALITY_DIR");
    }
    if (folder.isEmpty()) {
        folder = QDir(QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation))
                     .filePath(QStringLiteral("VoxStudio/personality_profiles"));
    }
    loadFolder(QDir(folder).exists() ? folder : kSampleFolder);
}

void CharacterPanel::chooseFolder() {
    const QString folder = QFileDialog::getExistingDirectory(
        this, QStringLiteral("Choose a personality profiles folder"),
        m_folder.startsWith(QLatin1Char(':')) ? QString() : m_folder);
    if (folder.isEmpty()) {
        return;
    }
    QSettings().setValue(QString::fromLatin1(kFolderKey), folder);
    loadFolder(folder);
}

void CharacterPanel::loadSample() {
    loadFolder(kSampleFolder);
}

void CharacterPanel::loadFolder(const QString& folder) {
    m_folder = folder;
    m_entries.clear();
    const QDir dir(folder);
    const QJsonObject index = readJson(dir.filePath(QStringLiteral("index.json")));
    const QJsonObject chars = index.value(QStringLiteral("characters")).toObject();
    for (auto it = chars.begin(); it != chars.end(); ++it) {
        const QJsonObject c = it.value().toObject();
        QString path = c.value(QStringLiteral("profile")).toString();
        if (!path.isEmpty() && QFileInfo(path).isRelative()) {
            path = dir.filePath(path);
        }
        if (path.isEmpty() || !QFileInfo::exists(path)) {
            path = findProfile(QDir(dir.filePath(it.key())));
        }
        if (!path.isEmpty()) {
            m_entries.push_back({it.key(), c.value(QStringLiteral("display_name")).toString(it.key()),
                                 c.value(QStringLiteral("game")).toString(), path, {}});
        }
    }
    if (m_entries.empty()) {  // no index: scan sub-folders
        for (const auto& sub : dir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            const QString path = findProfile(QDir(dir.filePath(sub)));
            if (!path.isEmpty()) {
                m_entries.push_back({sub, sub, QString(), path, {}});
            }
        }
    }
    for (auto& e : m_entries) {
        e.profile = readJson(e.path);
        e.name = e.profile.value(QStringLiteral("display_name")).toString(e.name);
        e.game = e.profile.value(QStringLiteral("game")).toString(e.game);
    }
    std::sort(m_entries.begin(), m_entries.end(), [](const Entry& a, const Entry& b) { return a.name < b.name; });

    const bool sample = folder.startsWith(QLatin1Char(':'));
    m_folderLabel->setText(sample ? QStringLiteral("Showing the built-in sample. Choose your profiles folder to see "
                                                   "your own characters.")
                                  : QStringLiteral("%1 character%2 in %3")
                                        .arg(m_entries.size())
                                        .arg(m_entries.size() == 1 ? QString() : QStringLiteral("s"))
                                        .arg(QDir::toNativeSeparators(folder)));
    m_list->clear();
    for (const auto& e : m_entries) {
        const QJsonObject src = e.profile.value(QStringLiteral("source")).toObject();
        const int clips = src.value(QStringLiteral("clips_analysed")).toInt();
        auto* item = new QListWidgetItem(QIcon(theme::avatar(e.name, 40)),
                                         QStringLiteral("%1\n%2%3")
                                             .arg(e.name, e.game.isEmpty() ? QString() : e.game + QStringLiteral(" · "))
                                             .arg(clips > 0 ? QStringLiteral("%1 clips").arg(clips)
                                                            : QStringLiteral("profile")));
        item->setSizeHint(QSize(220, 58));
        m_list->addItem(item);
    }
    if (m_entries.empty()) {
        clearDetail();
        auto* art = new QLabel(m_detail);
        art->setAlignment(Qt::AlignCenter);
        art->setPixmap(theme::art(QStringLiteral("characters")).scaledToWidth(560, Qt::SmoothTransformation));
        m_detailLayout->addWidget(art);
        auto* text = label(QStringLiteral("No personality profiles here yet. Build them with\n"
                                          "python -m vox_personality all   (from the personality folder)\n"
                                          "or open the sample character to see what a profile looks like."),
                           "muted", m_detail);
        text->setAlignment(Qt::AlignCenter);
        m_detailLayout->addWidget(text);
        m_detailLayout->addStretch(1);
    } else {
        m_list->setCurrentRow(0);
    }
}

void CharacterPanel::clearDetail() {
    // A fresh page each time: QScrollArea::setWidget deletes the previous page and everything in it.
    m_detail = new QWidget();
    m_detailLayout = new QVBoxLayout(m_detail);
    m_detailLayout->setContentsMargins(0, 0, 6, 0);
    m_detailLayout->setSpacing(14);
    m_scroll->setWidget(m_detail);
}

void CharacterPanel::showCharacter(const int row) {
    if (row < 0 || row >= static_cast<int>(m_entries.size())) {
        return;
    }
    clearDetail();
    const Entry& e = m_entries[static_cast<std::size_t>(row)];
    const QJsonObject& p = e.profile;
    const QJsonObject measured = p.value(QStringLiteral("measured")).toObject();
    const QJsonObject source = p.value(QStringLiteral("source")).toObject();
    const QJsonObject personality = p.value(QStringLiteral("personality")).toObject();
    const QJsonObject recipes = p.value(QStringLiteral("delivery_recipes")).toObject();

    // Header
    QVBoxLayout* l = nullptr;
    auto* head = card(m_detail, &l);
    auto* headRow = new QHBoxLayout();
    headRow->setSpacing(16);
    auto* av = new QLabel(head);
    av->setPixmap(theme::avatar(e.name, 76));
    headRow->addWidget(av, 0, Qt::AlignTop);
    auto* headText = new QVBoxLayout();
    headText->setSpacing(4);
    headText->addWidget(label(e.name, "h1", head));
    const double minutes = num(source.value(QStringLiteral("seconds_analysed")), 0) / 60.0;
    headText->addWidget(label(QStringLiteral("%1%2 original clips · %3 min of speech · %4 delivery recipes")
                                  .arg(e.game.isEmpty() ? QString() : e.game + QStringLiteral(" · "))
                                  .arg(source.value(QStringLiteral("clips_analysed")).toInt())
                                  .arg(minutes, 0, 'f', 1)
                                  .arg(recipes.size()),
                              "muted", head));
    auto* chips = new QHBoxLayout();
    chips->setSpacing(6);
    for (const auto& [name, share] : shares(measured.value(QStringLiteral("vox_delivery_labels")).toObject(), true)) {
        if (chips->count() >= 4) {
            break;
        }
        auto* chip = label(QStringLiteral("%1 %2").arg(titleCase(name), pct(share)), "chip", head);
        chip->setWordWrap(false);
        chip->setStyleSheet(QStringLiteral("color: %1;").arg(theme::labelColor(name).name()));
        chips->addWidget(chip);
    }
    if (source.value(QStringLiteral("too_little_audio")).toBool()) {
        auto* warn = label(QStringLiteral("Thin source: treat small recipes as tentative"), "chip", head);
        warn->setWordWrap(false);
        warn->setStyleSheet(QStringLiteral("color: %1;").arg(theme::kAmber.name()));
        chips->addWidget(warn);
    }
    chips->addStretch(1);
    headText->addLayout(chips);
    headRow->addLayout(headText, 1);
    l->addLayout(headRow);
    m_detailLayout->addWidget(head);

    // Stat tiles
    const QJsonObject acoustic = measured.value(QStringLiteral("acoustic_vox_features")).toObject();
    const auto p50 = [](const QJsonObject& o, const char* key) {
        return num(o.value(QString::fromLatin1(key)).toObject().value(QStringLiteral("p50")));
    };
    const double f0 = p50(measured.value(QStringLiteral("register")).toObject(), "f0_hz_median_of_clips");
    const double syl = p50(measured.value(QStringLiteral("pacing")).toObject(), "syllables_per_second");
    const double pause = p50(acoustic, "pause_ratio");
    const double range = p50(acoustic, "pitch_range_semitones");
    const double questions =
        num(measured.value(QStringLiteral("text_habits")).toObject().value(QStringLiteral("question_share")));
    auto* stats = new QHBoxLayout();
    stats->setSpacing(10);
    stats->addWidget(statTile(std::isnan(f0) ? QStringLiteral("-") : QStringLiteral("%1 Hz").arg(qRound(f0)),
                              QStringLiteral("Typical pitch"), theme::kViolet, m_detail));
    stats->addWidget(statTile(std::isnan(range) ? QStringLiteral("-") : QStringLiteral("%1 st").arg(range, 0, 'f', 1),
                              QStringLiteral("Pitch movement per line"), theme::kCyan, m_detail));
    stats->addWidget(statTile(std::isnan(syl) ? QStringLiteral("-") : QStringLiteral("%1/s").arg(syl, 0, 'f', 1),
                              QStringLiteral("Syllables per second"), theme::kAmber, m_detail));
    stats->addWidget(statTile(pct(pause), QStringLiteral("Time spent pausing"), theme::kGreen, m_detail));
    stats->addWidget(statTile(pct(questions), QStringLiteral("Lines that are questions"),
                              QColor(0xF4, 0x72, 0xB6), m_detail));
    m_detailLayout->addLayout(stats);

    // Personality prose
    static const std::array<std::pair<const char*, const char*>, 6> prose{{
        {"core_temperament", "Core temperament"}, {"emotional_baseline", "Emotional baseline"},
        {"emotional_range", "Emotional range"},   {"speech_rhythm", "Speech rhythm"},
        {"favoured_phrasing", "Words and phrasing"}, {"cautions", "Cautions for new lines"},
    }};
    QVBoxLayout* pl = nullptr;
    auto* proseCard = card(m_detail, &pl, QStringLiteral("Personality"));
    auto* proseGrid = new QGridLayout();
    proseGrid->setHorizontalSpacing(22);
    proseGrid->setVerticalSpacing(12);
    int cell = 0;
    for (const auto& [key, title] : prose) {
        const QString text = personality.value(QString::fromLatin1(key)).toString();
        if (text.isEmpty()) {
            continue;
        }
        auto* box = new QVBoxLayout();
        box->setSpacing(3);
        auto* t = label(QString::fromLatin1(title).toUpper(), "eyebrow", proseCard);
        box->addWidget(t);
        box->addWidget(label(text, "body", proseCard));
        proseGrid->addLayout(box, cell / 2, cell % 2, Qt::AlignTop);
        ++cell;
    }
    if (cell == 0) {
        pl->addWidget(label(QStringLiteral("Add notes/<character>.json to describe the personality in words."),
                            "muted", proseCard));
    }
    pl->addLayout(proseGrid);
    m_detailLayout->addWidget(proseCard);

    // Delivery + emotion mix
    auto* mixes = new QHBoxLayout();
    mixes->setSpacing(14);
    QVBoxLayout* dl = nullptr;
    auto* deliveryCard = card(m_detail, &dl, QStringLiteral("How they deliver lines"));
    dl->addWidget(new MixChart(shares(measured.value(QStringLiteral("vox_delivery_labels")).toObject(), true),
                               deliveryCard));
    mixes->addWidget(deliveryCard, 1);
    const QJsonObject emo = measured.value(QStringLiteral("emotion2vec_top_class_share")).toObject();
    if (!emo.isEmpty()) {
        QVBoxLayout* el = nullptr;
        auto* emotionCard = card(m_detail, &el, QStringLiteral("Emotion heard in their lines"));
        el->addWidget(new MixChart(shares(emo, false), emotionCard));
        mixes->addWidget(emotionCard, 1);
    }
    m_detailLayout->addLayout(mixes);

    // Distinctive words
    const QJsonArray words =
        measured.value(QStringLiteral("text_habits")).toObject().value(QStringLiteral("distinctive_words")).toArray();
    if (!words.isEmpty()) {
        QVBoxLayout* wl = nullptr;
        auto* wordCard = card(m_detail, &wl, QStringLiteral("Words they reach for"));
        auto* flow = new QHBoxLayout();
        flow->setSpacing(6);
        int shown = 0;
        static const QStringList stop{QStringLiteral("the"), QStringLiteral("a"), QStringLiteral("and"),
                                      QStringLiteral("of"),  QStringLiteral("to"), QStringLiteral("i"),
                                      QStringLiteral("you"), QStringLiteral("is"), QStringLiteral("it")};
        for (const auto& w : words) {
            const QString term = w.toObject().value(QStringLiteral("term")).toString();
            if (stop.contains(term) || shown >= 12) {
                continue;
            }
            auto* chip = label(term, "chip", wordCard);
            chip->setWordWrap(false);
            flow->addWidget(chip);
            ++shown;
        }
        flow->addStretch(1);
        wl->addLayout(flow);
        m_detailLayout->addWidget(wordCard);
    }

    // Recipes
    m_detailLayout->addWidget(label(QStringLiteral("Delivery recipes"), "h2", m_detail));
    m_detailLayout->addWidget(label(QStringLiteral("One per emotion. Each says which native delivery to ask for, "
                                                   "the instruction to give the model and which original clips to "
                                                   "condition on."),
                                    "muted", m_detail));
    const QStringList keys = recipes.keys();
    std::vector<QString> order(keys.begin(), keys.end());
    std::sort(order.begin(), order.end(), [&](const QString& a, const QString& b) {
        return recipes.value(a).toObject().value(QStringLiteral("clips")).toInt() >
               recipes.value(b).toObject().value(QStringLiteral("clips")).toInt();
    });
    for (const QString& key : order) {
        const QJsonObject r = recipes.value(key).toObject();
        QVBoxLayout* rl = nullptr;
        auto* rc = card(m_detail, &rl);
        const QColor c = theme::labelColor(key);
        rc->setStyleSheet(QStringLiteral("QFrame[role=\"card\"] { border-left: 3px solid %1; }").arg(c.name()));
        auto* top = new QHBoxLayout();
        auto* name = label(titleCase(key), "h3", rc);
        name->setWordWrap(false);
        top->addWidget(name);
        const QString delivery = r.value(QStringLiteral("vox_take_delivery")).toString(QStringLiteral("natural"));
        auto* chip = label(QStringLiteral("Vox delivery: %1").arg(delivery), "chip", rc);
        chip->setWordWrap(false);
        chip->setStyleSheet(QStringLiteral("color: %1;").arg(theme::labelColor(delivery).name()));
        top->addWidget(chip);
        auto* meta = label(QStringLiteral("%1 clips · %2 · intensity %3")
                               .arg(r.value(QStringLiteral("clips")).toInt())
                               .arg(pct(num(r.value(QStringLiteral("share")))))
                               .arg(num(r.value(QStringLiteral("intensity_median")), 0), 0, 'f', 2),
                           "muted", rc);
        meta->setWordWrap(false);
        top->addWidget(meta);
        top->addStretch(1);
        const QString instruction = r.value(QStringLiteral("voxcpm_instruction")).toString();
        auto* copy = new QPushButton(theme::icon(theme::Glyph::Copy), QStringLiteral("Copy"), rc);
        copy->setProperty("variant", QStringLiteral("ghost"));
        copy->setToolTip(QStringLiteral("Copy the model instruction"));
        auto* use = new QPushButton(theme::icon(theme::Glyph::Speech, Qt::white, Qt::white),
                                    QStringLiteral("Use in Text to Speech"), rc);
        use->setProperty("variant", QStringLiteral("primary"));
        top->addWidget(copy);
        top->addWidget(use);
        rl->addLayout(top);
        if (!instruction.isEmpty()) {
            auto* ins = label(instruction, "body", rc);
            ins->setTextInteractionFlags(Qt::TextSelectableByMouse);
            rl->addWidget(ins);
        }
        const QString how = r.value(QStringLiteral("how_voiced")).toString();
        if (!how.isEmpty()) {
            rl->addWidget(label(QStringLiteral("How it sounds: %1").arg(how), "muted", rc));
        }
        const QJsonArray refs = r.value(QStringLiteral("references")).toArray();
        for (int i = 0; i < std::min<int>(3, refs.size()); ++i) {
            const QJsonObject ref = refs.at(i).toObject();
            auto* refLabel = label(QStringLiteral("▸  “%1”   %2 · %3 s")
                                       .arg(ref.value(QStringLiteral("text")).toString(),
                                            ref.value(QStringLiteral("id")).toString())
                                       .arg(num(ref.value(QStringLiteral("duration")), 0), 0, 'f', 1),
                                   "muted", rc);
            refLabel->setToolTip(ref.value(QStringLiteral("why")).toString());
            rl->addWidget(refLabel);
        }
        connect(copy, &QPushButton::clicked, this, [instruction]() {
            QGuiApplication::clipboard()->setText(instruction);
        });
        const QString character = e.name;
        connect(use, &QPushButton::clicked, this, [this, character, delivery, instruction]() {
            emit useRecipeRequested(character, delivery, instruction);
        });
        m_detailLayout->addWidget(rc);
    }
    m_detailLayout->addStretch(1);
}

} // namespace voxstudio::ui

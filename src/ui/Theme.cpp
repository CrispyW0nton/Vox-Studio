#include "ui/Theme.h"

#include <QApplication>
#include <QFile>
#include <QFont>
#include <QFontDatabase>
#include <QIconEngine>
#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QRadialGradient>
#include <QStyleFactory>

#include <array>
#include <cmath>

namespace voxstudio::ui::theme {
namespace {

QString hex(const QColor& c) {
    return c.name(QColor::HexRgb);
}

QString styleSheet() {
    QString qss = QStringLiteral(R"QSS(
* { outline: 0; }
QWidget { color: @text; font-size: 10pt; }
QMainWindow, QDialog { background: @window; }
QToolTip { background: @raised; color: @text; border: 1px solid @border; border-radius: 6px; padding: 6px 8px; }

QMenuBar { background: @window; border-bottom: 1px solid @border; padding: 2px 6px; }
QMenuBar::item { padding: 6px 10px; border-radius: 6px; background: transparent; }
QMenuBar::item:selected { background: @hover; }
QMenu { background: @surface; border: 1px solid @border; border-radius: 8px; padding: 6px; }
QMenu::item { padding: 7px 26px 7px 14px; border-radius: 6px; }
QMenu::item:selected { background: @hover; }
QMenu::separator { height: 1px; background: @border; margin: 6px 8px; }

QStatusBar { background: @window; color: @dim; border-top: 1px solid @border; }
QStatusBar::item { border: 0; }

QDockWidget { color: @dim; titlebar-close-icon: none; }
QDockWidget::title { background: @window; padding: 8px 12px; text-transform: uppercase; }

QLabel { background: transparent; }
QLabel[role="h1"] { font-size: 22pt; font-weight: 700; color: @text; }
QLabel[role="h2"] { font-size: 14pt; font-weight: 650; color: @text; }
QLabel[role="h3"] { font-size: 11pt; font-weight: 650; color: @text; }
QLabel[role="eyebrow"] { font-size: 8.5pt; font-weight: 700; color: @cyan; letter-spacing: 1.5px; }
QLabel[role="muted"] { color: @dim; }
QLabel[role="body"] { color: @text; font-size: 10.5pt; }
QLabel[role="chip"] { background: @raised; border: 1px solid @border; border-radius: 10px; padding: 3px 9px; color: @dim; font-size: 9pt; }
QLabel[role="statValue"] { font-size: 17pt; font-weight: 700; color: @text; }
QLabel[role="statLabel"] { font-size: 8.5pt; color: @dim; }

QFrame[role="card"] { background: @surface; border: 1px solid @border; border-radius: 14px; }
QFrame[role="tile"] { background: @raised; border: 1px solid @border; border-radius: 12px; }
QFrame[role="divider"] { background: @border; max-height: 1px; min-height: 1px; border: 0; }

QPushButton, QToolButton {
  background: @raised; color: @text; border: 1px solid @border; border-radius: 8px; padding: 7px 14px; min-height: 18px;
}
QPushButton:hover, QToolButton:hover { background: @hover; border-color: #3a4766; }
QPushButton:pressed, QToolButton:pressed { background: #253150; }
QPushButton:checked, QToolButton:checked { background: #2a2363; border-color: @violet; color: #ffffff; }
QPushButton:disabled, QToolButton:disabled { color: #5d6884; background: #141a2a; border-color: #1f283c; }
QPushButton[variant="primary"] {
  color: #ffffff; font-weight: 650; border: 0;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 @violet, stop:1 @indigo);
}
QPushButton[variant="primary"]:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #9d75f8, stop:1 #7b7ef4); }
QPushButton[variant="primary"]:disabled { background: #2a2f45; color: #7d86a3; }
QPushButton[variant="ghost"] { background: transparent; border-color: transparent; color: @dim; }
QPushButton[variant="ghost"]:hover { background: @hover; color: @text; }
QPushButton[variant="action"] {
  text-align: left; padding: 0px; min-height: 76px; border-radius: 14px; background: @surface; font-size: 10.5pt;
  font-weight: 600;
}
QPushButton[variant="action"]:hover { border-color: @violet; background: #171f35; }
QPushButton[deliveryTag="true"] { min-height: 28px; padding: 3px 10px; border-radius: 14px; }
QPushButton[deliveryTag="true"]:checked { background: @cyan; color: #06202a; border-color: #7be6f7; font-weight: 700; }
QPushButton[performanceMode="true"]:checked { background: @violet; color: #ffffff; border-color: #b49cfb; font-weight: 700; }

QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QAbstractSpinBox {
  background: @raised; color: @text; border: 1px solid @border; border-radius: 8px; padding: 6px 9px;
  selection-background-color: @violet; selection-color: #ffffff;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QAbstractSpinBox:focus { border-color: @violet; }
QComboBox::drop-down { border: 0; width: 24px; }
QComboBox QAbstractItemView { background: @surface; border: 1px solid @border; border-radius: 8px; padding: 4px;
  selection-background-color: @hover; }

QCheckBox, QRadioButton { spacing: 8px; background: transparent; }
QCheckBox::indicator, QRadioButton::indicator { width: 16px; height: 16px; border: 1px solid #3a4766; background: @raised; }
QCheckBox::indicator { border-radius: 4px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:checked, QRadioButton::indicator:checked { background: @violet; border-color: #b49cfb; }

QGroupBox { background: @surface; border: 1px solid @border; border-radius: 12px; margin-top: 14px; padding: 14px 12px 12px 12px; font-weight: 650; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: @dim; }

QTabWidget::pane { border: 1px solid @border; border-radius: 10px; background: @surface; top: -1px; }
QTabBar::tab { background: transparent; color: @dim; padding: 8px 14px; border: 0; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: @text; border-bottom: 2px solid @violet; }
QTabBar::tab:hover { color: @text; }

QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget {
  background: @surface; alternate-background-color: #141b2c; border: 1px solid @border; border-radius: 10px;
  gridline-color: @border; selection-background-color: #2a2363; selection-color: #ffffff;
}
QListView::item, QTreeView::item { padding: 6px 4px; border-radius: 6px; }
QListView::item:hover, QTreeView::item:hover, QTableView::item:hover { background: @hover; }
QHeaderView::section { background: @raised; color: @dim; border: 0; border-bottom: 1px solid @border; padding: 7px 8px; font-weight: 600; }
QTableCornerButton::section { background: @raised; border: 0; }

QScrollArea { background: transparent; border: 0; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle { background: #2b3652; border-radius: 4px; min-height: 28px; min-width: 28px; }
QScrollBar::handle:hover { background: #3a4766; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; border: 0; width: 0; height: 0; }

QProgressBar { background: @raised; border: 1px solid @border; border-radius: 6px; text-align: center; color: @dim; min-height: 10px; }
QProgressBar::chunk { border-radius: 5px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 @violet, stop:1 @cyan); }
QSlider::groove:horizontal { height: 4px; background: @border; border-radius: 2px; }
QSlider::sub-page:horizontal { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 @violet, stop:1 @cyan); border-radius: 2px; }
QSlider::handle:horizontal { width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; background: #ffffff; border: 2px solid @violet; }
QSplitter::handle { background: @window; }

/* Navigation rail */
QFrame#NavRail { background: #090c15; border-right: 1px solid @border; }
QListWidget#NavList { background: transparent; border: 0; padding: 4px 10px; font-size: 10.5pt; }
QListWidget#NavList::item { padding: 10px 12px; margin: 2px 0; border-radius: 10px; color: @dim; }
QListWidget#NavList::item:hover { background: #121a2c; color: @text; }
QListWidget#NavList::item:selected { color: #ffffff;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2c2266, stop:1 #13213f); }
QLabel#NavBrand { font-size: 14pt; font-weight: 750; color: @text; }
QLabel#NavTagline { font-size: 8.5pt; color: @dim; }
QFrame#PageHost { background: @window; }

/* Panels that used to carry their own palettes inherit the theme now */
#TextToSpeechPanel, #LiveMicPanel { background: @window; }
#TextToSpeechTitle, #LiveMicTitle { font-size: 20pt; font-weight: 700; }
#TextToSpeechGenerateButton { min-height: 38px; color: #ffffff; border: 0; border-radius: 10px; font-weight: 700;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 @violet, stop:1 @indigo); }
)QSS");
    const std::array<std::pair<const char*, QColor>, 10> tokens{{
        {"@window", kWindow}, {"@surface", kSurface}, {"@raised", kRaised}, {"@hover", kHover},
        {"@border", kBorder}, {"@text", kText}, {"@dim", kTextDim}, {"@violet", kViolet},
        {"@indigo", kIndigo}, {"@cyan", kCyan},
    }};
    for (const auto& [token, color] : tokens) {
        qss.replace(QString::fromLatin1(token), hex(color));
    }
    return qss;
}

void stroke(QPainter& p, const QColor& color, qreal width) {
    QPen pen(color, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    p.setPen(pen);
    p.setBrush(Qt::NoBrush);
}

// All glyphs are drawn on a 24x24 grid and scaled.
void drawGlyph(QPainter& p, Glyph glyph, const QColor& c) {
    const qreal w = 1.8;
    stroke(p, c, w);
    switch (glyph) {
    case Glyph::Home: {
        QPainterPath path;
        path.moveTo(4, 11);
        path.lineTo(12, 4);
        path.lineTo(20, 11);
        p.drawPath(path);
        p.drawRoundedRect(QRectF(6.5, 10, 11, 10), 2, 2);
        p.drawLine(QPointF(12, 15), QPointF(12, 20));
        break;
    }
    case Glyph::Characters:
        p.drawEllipse(QPointF(9, 8.5), 3.2, 3.2);
        p.drawArc(QRectF(3.5, 13, 11, 10), 0, 180 * 16);
        p.drawEllipse(QPointF(16.5, 9.5), 2.6, 2.6);
        p.drawArc(QRectF(13, 14.5, 8.5, 8), 20 * 16, 140 * 16);
        break;
    case Glyph::Voices: {
        const std::array<qreal, 7> h{4, 9, 14, 7, 11, 5, 3};
        for (std::size_t i = 0; i < h.size(); ++i) {
            const qreal x = 4 + static_cast<qreal>(i) * 2.65;
            p.drawLine(QPointF(x, 12 - h[i] / 2), QPointF(x, 12 + h[i] / 2));
        }
        break;
    }
    case Glyph::Script:
        p.drawRoundedRect(QRectF(5, 3.5, 14, 17), 2.5, 2.5);
        p.drawLine(QPointF(8.5, 8.5), QPointF(15.5, 8.5));
        p.drawLine(QPointF(8.5, 12), QPointF(15.5, 12));
        p.drawLine(QPointF(8.5, 15.5), QPointF(13, 15.5));
        break;
    case Glyph::Speech: {
        QPainterPath bubble;
        bubble.addRoundedRect(QRectF(3.5, 4.5, 17, 12), 4, 4);
        p.drawPath(bubble);
        QPainterPath tail;
        tail.moveTo(8, 16.5);
        tail.lineTo(7, 20.5);
        tail.lineTo(12, 16.5);
        p.drawPath(tail);
        p.drawLine(QPointF(8.5, 10.5), QPointF(8.5, 10.5));
        p.drawLine(QPointF(12, 8.5), QPointF(12, 12.5));
        p.drawLine(QPointF(15.5, 9.5), QPointF(15.5, 11.5));
        break;
    }
    case Glyph::Lab: {
        QPainterPath flask;
        flask.moveTo(9.5, 3.5);
        flask.lineTo(9.5, 9.5);
        flask.lineTo(4.5, 18.5);
        flask.quadTo(4, 20.5, 6.5, 20.5);
        flask.lineTo(17.5, 20.5);
        flask.quadTo(20, 20.5, 19.5, 18.5);
        flask.lineTo(14.5, 9.5);
        flask.lineTo(14.5, 3.5);
        p.drawPath(flask);
        p.drawLine(QPointF(8, 3.5), QPointF(16, 3.5));
        p.drawLine(QPointF(7, 15), QPointF(17, 15));
        break;
    }
    case Glyph::Timeline:
        p.drawLine(QPointF(4, 6.5), QPointF(20, 6.5));
        p.drawRoundedRect(QRectF(4, 10, 8, 4), 1.5, 1.5);
        p.drawRoundedRect(QRectF(10, 16, 10, 4), 1.5, 1.5);
        p.drawLine(QPointF(14.5, 4), QPointF(14.5, 21));
        break;
    case Glyph::Mic:
        p.drawRoundedRect(QRectF(9, 3.5, 6, 11), 3, 3);
        p.drawArc(QRectF(5.5, 7, 13, 11), 180 * 16, 180 * 16);
        p.drawLine(QPointF(12, 18), QPointF(12, 21));
        p.drawLine(QPointF(9, 21), QPointF(15, 21));
        break;
    case Glyph::Settings: {
        p.drawEllipse(QPointF(12, 12), 3, 3);
        for (int i = 0; i < 8; ++i) {
            const qreal a = i * M_PI / 4.0;
            p.drawLine(QPointF(12 + std::cos(a) * 6.2, 12 + std::sin(a) * 6.2),
                       QPointF(12 + std::cos(a) * 8.6, 12 + std::sin(a) * 8.6));
        }
        p.drawEllipse(QPointF(12, 12), 6.2, 6.2);
        break;
    }
    case Glyph::Plus:
        p.drawLine(QPointF(12, 5), QPointF(12, 19));
        p.drawLine(QPointF(5, 12), QPointF(19, 12));
        break;
    case Glyph::Folder: {
        QPainterPath f;
        f.moveTo(3.5, 7);
        f.quadTo(3.5, 5, 5.5, 5);
        f.lineTo(9.5, 5);
        f.lineTo(11.5, 7.5);
        f.lineTo(18.5, 7.5);
        f.quadTo(20.5, 7.5, 20.5, 9.5);
        f.lineTo(20.5, 17.5);
        f.quadTo(20.5, 19.5, 18.5, 19.5);
        f.lineTo(5.5, 19.5);
        f.quadTo(3.5, 19.5, 3.5, 17.5);
        f.closeSubpath();
        p.drawPath(f);
        break;
    }
    case Glyph::Play: {
        QPainterPath t;
        t.moveTo(8, 5);
        t.lineTo(19, 12);
        t.lineTo(8, 19);
        t.closeSubpath();
        p.setBrush(c);
        p.drawPath(t);
        break;
    }
    case Glyph::Copy:
        p.drawRoundedRect(QRectF(8.5, 8.5, 11, 12), 2, 2);
        p.drawRoundedRect(QRectF(4.5, 3.5, 11, 12), 2, 2);
        break;
    case Glyph::Refresh:
        p.drawArc(QRectF(5, 5, 14, 14), 40 * 16, 280 * 16);
        p.drawLine(QPointF(17.5, 4.5), QPointF(17.8, 8.6));
        p.drawLine(QPointF(17.8, 8.6), QPointF(13.8, 8.4));
        break;
    case Glyph::Sparkle: {
        QPainterPath s;
        s.moveTo(12, 3);
        s.quadTo(13, 11, 21, 12);
        s.quadTo(13, 13, 12, 21);
        s.quadTo(11, 13, 3, 12);
        s.quadTo(11, 11, 12, 3);
        p.setBrush(c);
        p.drawPath(s);
        break;
    }
    case Glyph::Check:
        p.drawLine(QPointF(5, 12.5), QPointF(10, 17.5));
        p.drawLine(QPointF(10, 17.5), QPointF(19.5, 7));
        break;
    }
}

class GlyphEngine final : public QIconEngine {
public:
    GlyphEngine(Glyph glyph, QColor normal, QColor active)
        : m_glyph(glyph), m_normal(std::move(normal)), m_active(std::move(active)) {}

    void paint(QPainter* painter, const QRect& rect, QIcon::Mode mode, QIcon::State state) override {
        const QColor c = mode == QIcon::Disabled ? QColor(0x5d, 0x68, 0x84)
                         : (mode == QIcon::Selected || mode == QIcon::Active || state == QIcon::On) ? m_active
                                                                                                    : m_normal;
        painter->save();
        painter->setRenderHint(QPainter::Antialiasing);
        painter->translate(rect.topLeft());
        const qreal s = std::min(rect.width(), rect.height()) / 24.0;
        painter->scale(s, s);
        drawGlyph(*painter, m_glyph, c);
        painter->restore();
    }

    QPixmap pixmap(const QSize& size, QIcon::Mode mode, QIcon::State state) override {
        QPixmap pm(size);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        paint(&p, QRect(QPoint(0, 0), size), mode, state);
        return pm;
    }

    QIconEngine* clone() const override { return new GlyphEngine(m_glyph, m_normal, m_active); }

private:
    Glyph m_glyph;
    QColor m_normal;
    QColor m_active;
};

} // namespace

void apply(QApplication& application) {
    application.setStyle(QStyleFactory::create(QStringLiteral("Fusion")));

    QPalette palette;
    palette.setColor(QPalette::Window, kWindow);
    palette.setColor(QPalette::WindowText, kText);
    palette.setColor(QPalette::Base, kRaised);
    palette.setColor(QPalette::AlternateBase, kSurface);
    palette.setColor(QPalette::Text, kText);
    palette.setColor(QPalette::PlaceholderText, QColor(0x6B, 0x78, 0x96));
    palette.setColor(QPalette::Button, kRaised);
    palette.setColor(QPalette::ButtonText, kText);
    palette.setColor(QPalette::Highlight, kViolet);
    palette.setColor(QPalette::HighlightedText, Qt::white);
    palette.setColor(QPalette::ToolTipBase, kRaised);
    palette.setColor(QPalette::ToolTipText, kText);
    palette.setColor(QPalette::Link, kCyan);
    palette.setColor(QPalette::BrightText, kAmber);
    palette.setColor(QPalette::Disabled, QPalette::Text, QColor(0x5d, 0x68, 0x84));
    palette.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(0x5d, 0x68, 0x84));
    palette.setColor(QPalette::Disabled, QPalette::WindowText, QColor(0x5d, 0x68, 0x84));
    application.setPalette(palette);

    QFont font(QStringLiteral("Segoe UI Variable Text"));
    if (!QFontDatabase::families().contains(font.family())) {
        font = QFont(QStringLiteral("Segoe UI"));
    }
    font.setPointSizeF(10);
    font.setHintingPreference(QFont::PreferNoHinting);
    application.setFont(font);
    application.setStyleSheet(styleSheet());
    application.setWindowIcon(QIcon(art(QStringLiteral("app_icon"))));
}

QIcon icon(Glyph glyph, const QColor& color, const QColor& active) {
    return QIcon(new GlyphEngine(glyph, color, active));
}

QPixmap glyphPixmap(Glyph glyph, int size, const QColor& color) {
    return icon(glyph, color, color).pixmap(size, size);
}

QColor labelColor(const QString& label) {
    static const std::array<std::pair<const char*, QColor>, 16> known{{
        {"natural", QColor(0x94, 0xA3, 0xB8)}, {"neutral", QColor(0x94, 0xA3, 0xB8)},
        {"calm", QColor(0x60, 0xA5, 0xFA)},    {"measured", QColor(0x81, 0x8C, 0xF8)},
        {"reflective", QColor(0xA7, 0x8B, 0xFA)}, {"warm", QColor(0xFB, 0xBF, 0x24)},
        {"wry", QColor(0x2D, 0xD4, 0xBF)},     {"sarcastic", QColor(0x22, 0xD3, 0xEE)},
        {"guarded", QColor(0x64, 0x74, 0x8B)}, {"wounded", QColor(0xF4, 0x72, 0xB6)},
        {"sad", QColor(0x60, 0xA5, 0xFA)},     {"resolute", QColor(0xF9, 0x73, 0x16)},
        {"urgent", QColor(0xF8, 0x71, 0x71)},  {"angry", QColor(0xEF, 0x44, 0x44)},
        {"happy", QColor(0x34, 0xD3, 0x99)},   {"questioning", QColor(0xC0, 0x84, 0xFC)},
    }};
    const QString key = label.toLower();
    for (const auto& [name, color] : known) {
        if (key.startsWith(QString::fromLatin1(name))) {
            return color;
        }
    }
    const int hue = static_cast<int>(qHash(key) % 360U);
    return QColor::fromHsv(hue, 150, 235);
}

QPixmap avatar(const QString& name, const int size) {
    const qreal dpr = 2.0;
    QPixmap pm(QSize(size, size) * dpr);
    pm.setDevicePixelRatio(dpr);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing);
    const int hue = static_cast<int>(qHash(name.toLower()) % 360U);
    QLinearGradient g(0, 0, size, size);
    g.setColorAt(0, QColor::fromHsv(hue, 170, 245));
    g.setColorAt(1, QColor::fromHsv((hue + 60) % 360, 200, 150));
    p.setPen(Qt::NoPen);
    p.setBrush(g);
    p.drawEllipse(QRectF(0, 0, size, size));
    QRadialGradient shine(size * 0.3, size * 0.25, size * 0.6);
    shine.setColorAt(0, QColor(255, 255, 255, 70));
    shine.setColorAt(1, QColor(255, 255, 255, 0));
    p.setBrush(shine);
    p.drawEllipse(QRectF(0, 0, size, size));
    QString initials;
    for (const auto& part : name.split(QLatin1Char(' '), Qt::SkipEmptyParts)) {
        if (initials.size() < 2 && part.at(0).isLetter()) {
            initials += part.at(0).toUpper();
        }
    }
    QFont f = p.font();
    f.setPixelSize(static_cast<int>(size * 0.38));
    f.setBold(true);
    p.setFont(f);
    p.setPen(QColor(255, 255, 255, 235));
    p.drawText(QRectF(0, 0, size, size), Qt::AlignCenter, initials.isEmpty() ? QStringLiteral("?") : initials);
    return pm;
}

QPixmap art(const QString& name) {
    QPixmap pm(QStringLiteral(":/art/%1.png").arg(name));
    if (!pm.isNull()) {
        return pm;
    }
    // Painted fallback so a build without the artwork still looks intentional.
    QPixmap fallback(1536, 640);
    QPainter p(&fallback);
    p.setRenderHint(QPainter::Antialiasing);
    QLinearGradient g(0, 0, 1536, 640);
    g.setColorAt(0, kWindow);
    g.setColorAt(0.55, QColor(0x1b, 0x14, 0x45));
    g.setColorAt(1, QColor(0x0b, 0x3a, 0x4a));
    p.fillRect(fallback.rect(), g);
    QPen pen(kCyan, 3);
    p.setPen(pen);
    QPainterPath wave;
    for (int x = 0; x <= 1536; x += 6) {
        const qreal t = x / 1536.0;
        const qreal y = 320 + std::sin(t * 18) * 90 * t * std::sin(t * 3.1);
        x == 0 ? wave.moveTo(x, y) : wave.lineTo(x, y);
    }
    p.drawPath(wave);
    return fallback;
}

} // namespace voxstudio::ui::theme

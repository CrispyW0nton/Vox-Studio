#pragma once

#include <QColor>
#include <QIcon>
#include <QPixmap>
#include <QString>

class QApplication;

namespace voxstudio::ui::theme {

// Design tokens. Every panel reads these instead of hard-coding colours.
inline const QColor kWindow{0x0B, 0x0F, 0x1A};
inline const QColor kSurface{0x12, 0x18, 0x28};
inline const QColor kRaised{0x18, 0x20, 0x33};
inline const QColor kHover{0x1F, 0x29, 0x40};
inline const QColor kBorder{0x26, 0x31, 0x49};
inline const QColor kText{0xE8, 0xEC, 0xF5};
inline const QColor kTextDim{0x9A, 0xA6, 0xBF};
inline const QColor kViolet{0x8B, 0x5C, 0xF6};
inline const QColor kIndigo{0x63, 0x66, 0xF1};
inline const QColor kCyan{0x22, 0xD3, 0xEE};
inline const QColor kAmber{0xF5, 0x9E, 0x0B};
inline const QColor kGreen{0x34, 0xD3, 0x99};
inline const QColor kRed{0xF8, 0x71, 0x71};

// Fusion style, dark palette, Segoe UI Variable and the global stylesheet.
void apply(QApplication& application);

enum class Glyph {
    Home,
    Characters,
    Voices,
    Script,
    Speech,
    Lab,
    Timeline,
    Mic,
    Settings,
    Plus,
    Folder,
    Play,
    Copy,
    Refresh,
    Sparkle,
    Check,
};

// Vector icons drawn at every requested size (crisp on any DPI, no SVG plugin needed).
[[nodiscard]] QIcon icon(Glyph glyph, const QColor& color = kTextDim, const QColor& active = kText);
[[nodiscard]] QPixmap glyphPixmap(Glyph glyph, int size, const QColor& color);

// Circular gradient avatar with initials; the hue is stable per name.
[[nodiscard]] QPixmap avatar(const QString& name, int size);

// Colour for a delivery / emotion label (stable, readable on the dark surface).
[[nodiscard]] QColor labelColor(const QString& label);

// Generated artwork bundled as Qt resources (falls back to a painted gradient if missing).
[[nodiscard]] QPixmap art(const QString& name);

} // namespace voxstudio::ui::theme

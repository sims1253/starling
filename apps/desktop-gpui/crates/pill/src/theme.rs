//! Plumage design tokens for the floating recording pill across Dark,
//! Light, and High-Contrast themes.
//!
//! Matches Starling's existing palette in `crates/app/src/theme.rs`:
//! Night indigo coat, Pale speck text, Beak gold action/working accent,
//! Sheen teal completion accent, and Rose recording/error accent.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PillColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl PillColor {
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn rgb(hex: u32) -> Self {
        Self {
            r: ((hex >> 16) & 0xFF) as u8,
            g: ((hex >> 8) & 0xFF) as u8,
            b: (hex & 0xFF) as u8,
            a: 255,
        }
    }

    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    pub(crate) fn mix(self, other: Self, amount: f32) -> Self {
        let lerp = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * amount).round() as u8;
        Self::rgba(
            lerp(self.r, other.r),
            lerp(self.g, other.g),
            lerp(self.b, other.b),
            lerp(self.a, other.a),
        )
    }

    pub fn to_skia(self) -> tiny_skia::Color {
        tiny_skia::Color::from_rgba8(self.r, self.g, self.b, self.a)
    }

    pub fn to_cosmic(self) -> cosmic_text::Color {
        cosmic_text::Color::rgba(self.r, self.g, self.b, self.a)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PillThemeMode {
    #[default]
    Dark,
    Light,
    HighContrast,
}

/// Color palette for one theme variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PillPalette {
    pub surface: PillColor,
    pub surface_elevated: PillColor,
    pub border: PillColor,
    pub inner_highlight: PillColor,
    pub shadow: PillColor,
    pub divider: PillColor,
    pub text_primary: PillColor,
    pub text_secondary: PillColor,
    pub text_dim: PillColor,
    pub badge_bg: PillColor,
    pub badge_border: PillColor,
    pub badge_text: PillColor,
    pub waveform_idle: PillColor,
    pub accent_listening: PillColor,
    pub accent_working: PillColor,
    pub accent_done: PillColor,
    pub accent_error: PillColor,
    pub warning_bg: PillColor,
    pub warning_text: PillColor,
    pub border_width: u8,
}

/// Layout and typographic tokens (logical pixels at 1× scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PillTokens {
    pub compact_width: u32,
    pub compact_height: u32,
    pub expanded_width: u32,
    pub expanded_height: u32,
    pub fallback_banner_height: u32,
    pub shadow_pad: u32,
    pub corner_radius: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub badge_radius: f32,
    pub waveform_bar_width: f32,
    pub waveform_bar_gap: f32,
    pub waveform_max_height: f32,
    pub waveform_min_height: f32,
    pub label_font_size: f32,
    pub timer_font_size: f32,
    pub badge_font_size: f32,
    pub preview_font_size: f32,
    pub note_font_size: f32,
}

impl Default for PillTokens {
    fn default() -> Self {
        Self {
            compact_width: 356,
            compact_height: 52,
            expanded_width: 472,
            expanded_height: 118,
            fallback_banner_height: 32,
            shadow_pad: 14,
            corner_radius: 26.0,
            pad_x: 18.0,
            pad_y: 10.0,
            badge_radius: 10.0,
            waveform_bar_width: 3.0,
            waveform_bar_gap: 3.0,
            waveform_max_height: 24.0,
            waveform_min_height: 3.0,
            label_font_size: 14.0,
            timer_font_size: 13.0,
            badge_font_size: 11.0,
            preview_font_size: 15.0,
            note_font_size: 12.0,
        }
    }
}

impl PillPalette {
    pub const fn for_mode(mode: PillThemeMode) -> Self {
        match mode {
            PillThemeMode::Dark => Self::dark(),
            PillThemeMode::Light => Self::light(),
            PillThemeMode::HighContrast => Self::high_contrast(),
        }
    }

    /// Plumage Night — opaque for consistent contrast over other windows.
    pub const fn dark() -> Self {
        Self {
            surface: PillColor::rgb(0x191830),
            surface_elevated: PillColor::rgb(0x232142),
            border: PillColor::rgb(0x3B3866),
            inner_highlight: PillColor::rgba(239, 233, 220, 26),
            shadow: PillColor::rgba(9, 8, 22, 128),
            divider: PillColor::rgb(0x34325A),
            text_primary: PillColor::rgb(0xEFE9DC),
            text_secondary: PillColor::rgb(0xA6A2C4),
            text_dim: PillColor::rgb(0x8985AC),
            badge_bg: PillColor::rgb(0x28264A),
            badge_border: PillColor::rgb(0x413E6D),
            badge_text: PillColor::rgb(0xC9C5E3),
            waveform_idle: PillColor::rgb(0x666290),
            accent_listening: PillColor::rgb(0xE0607E),
            accent_working: PillColor::rgb(0xE3AC3B),
            accent_done: PillColor::rgb(0x5FB3A6),
            accent_error: PillColor::rgb(0xE0607E),
            warning_bg: PillColor::rgb(0x322B34),
            warning_text: PillColor::rgb(0xF3CA77),
            border_width: 1,
        }
    }

    /// Plumage Sheet — refined light surface pill.
    pub const fn light() -> Self {
        Self {
            surface: PillColor::rgb(0xF2F1F6),
            surface_elevated: PillColor::rgb(0xE7E5EE),
            border: PillColor::rgb(0xC4C0D6),
            inner_highlight: PillColor::rgba(255, 255, 255, 190),
            shadow: PillColor::rgba(25, 24, 48, 89),
            divider: PillColor::rgb(0xD2CFE0),
            text_primary: PillColor::rgb(0x1E1C36),
            text_secondary: PillColor::rgb(0x55527A),
            text_dim: PillColor::rgb(0x6E6A91),
            badge_bg: PillColor::rgb(0xE5E2EE),
            badge_border: PillColor::rgb(0xC9C5D9),
            badge_text: PillColor::rgb(0x3B385C),
            waveform_idle: PillColor::rgb(0x9994B1),
            accent_listening: PillColor::rgb(0xBE2F56),
            accent_working: PillColor::rgb(0x8F620A),
            accent_done: PillColor::rgb(0x1F7A6F),
            accent_error: PillColor::rgb(0xAE2F50),
            warning_bg: PillColor::rgb(0xF9EFD9),
            warning_text: PillColor::rgb(0x7A5512),
            border_width: 1,
        }
    }

    /// High-contrast accessibility variant (WCAG AAA contrast ratios).
    pub const fn high_contrast() -> Self {
        Self {
            surface: PillColor::rgb(0x000000),
            surface_elevated: PillColor::rgb(0x111111),
            border: PillColor::rgb(0xFFFFFF),
            inner_highlight: PillColor::rgba(255, 255, 255, 80),
            shadow: PillColor::rgba(0, 0, 0, 180),
            divider: PillColor::rgb(0xFFFFFF),
            text_primary: PillColor::rgb(0xFFFFFF),
            text_secondary: PillColor::rgb(0xDDDDDD),
            text_dim: PillColor::rgb(0xCCCCCC),
            badge_bg: PillColor::rgb(0x000000),
            badge_border: PillColor::rgb(0xFFFFFF),
            badge_text: PillColor::rgb(0xFFFFFF),
            waveform_idle: PillColor::rgb(0xAAAAAA),
            accent_listening: PillColor::rgb(0xFF7898),
            accent_working: PillColor::rgb(0xFFD15C),
            accent_done: PillColor::rgb(0x4EF0D8),
            accent_error: PillColor::rgb(0xFF7898),
            warning_bg: PillColor::rgb(0x241C00),
            warning_text: PillColor::rgb(0xFFD15C),
            border_width: 2,
        }
    }
}

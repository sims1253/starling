//! Pure-Rust vector + text renderer for the floating recording pill using
//! `tiny-skia` and `cosmic-text` with Starling's embedded Plumage fonts.

use std::path::Path;

use cosmic_text::{
    Align, Attrs, Buffer, Ellipsize, EllipsizeHeightLimit, Family, FontSystem, Metrics, Shaping,
    Style, SwashCache, Weight, Wrap,
};
use tiny_skia::{FillRule, LineCap, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::state::{format_elapsed, pill_dimensions, PillPhase, PillState, WAVEFORM_BARS};
use crate::theme::{PillColor, PillPalette, PillThemeMode, PillTokens};

const UI_REGULAR: &[u8] =
    include_bytes!("../../app/assets/fonts/AtkinsonHyperlegibleNext-Regular.ttf");
const UI_SEMIBOLD: &[u8] =
    include_bytes!("../../app/assets/fonts/AtkinsonHyperlegibleNext-SemiBold.ttf");
const MONO_REGULAR: &[u8] =
    include_bytes!("../../app/assets/fonts/AtkinsonHyperlegibleMono-Regular.ttf");
const LITERATA_REGULAR: &[u8] = include_bytes!("../../app/assets/fonts/Literata-Regular.ttf");

const LITERATA_ITALIC: &[u8] = include_bytes!("../../app/assets/fonts/Literata-Italic.ttf");

const UI_FAMILY: &str = "Atkinson Hyperlegible Next";
const MONO_FAMILY: &str = "Atkinson Hyperlegible Mono";
const READING_FAMILY: &str = "Literata";

/// Stateful renderer caching the embedded `FontSystem` and glyph atlas so
/// per-frame renders stay fast and allocation-light inside the resident daemon.
pub struct PillRenderer {
    font_system: FontSystem,
    swash_cache: SwashCache,
    tokens: PillTokens,
    background: Option<(Shell, Pixmap)>,
}

impl Default for PillRenderer {
    fn default() -> Self {
        Self::new(PillTokens::default())
    }
}

impl PillRenderer {
    pub fn new(tokens: PillTokens) -> Self {
        let mut font_system = FontSystem::new();
        {
            let db = font_system.db_mut();
            db.load_font_data(UI_REGULAR.to_vec());
            db.load_font_data(UI_SEMIBOLD.to_vec());
            db.load_font_data(MONO_REGULAR.to_vec());
            db.load_font_data(LITERATA_REGULAR.to_vec());
            db.load_font_data(LITERATA_ITALIC.to_vec());
        }
        Self {
            font_system,
            swash_cache: SwashCache::new(),
            tokens,
            background: None,
        }
    }

    pub fn tokens(&self) -> &PillTokens {
        &self.tokens
    }

    pub fn set_tokens(&mut self, tokens: PillTokens) {
        self.tokens = tokens;
        self.background = None;
    }

    /// Render `state` at display `scale` (e.g. `1.0` or `2.0` HiDPI).
    pub fn render(&mut self, state: &PillState, scale: f32) -> Pixmap {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let palette = PillPalette::for_mode(state.theme);
        let t = self.tokens;
        let (width, height) = pill_dimensions(state, &t);
        let shell = Shell {
            width,
            height,
            banner: state.placement_note.is_some(),
            theme: state.theme,
            scale,
        };
        // Reuse the static, premultiplied plate across animation frames.
        if self.background.as_ref().map(|(key, _)| *key) != Some(shell) {
            self.background = Some((shell, shell.paint(&t, &palette)));
        }
        let mut pixmap = self.background.as_ref().unwrap().1.clone();
        let pad = t.shadow_pad as f32;
        let left = pad + t.pad_x;
        let right = pad + width as f32 - t.pad_x;
        let cy = pad + t.compact_height as f32 * 0.5;
        let xf = Transform::from_scale(scale, scale);
        let accent = phase_accent(state.phase, &palette);
        draw_phase_glyph(
            &mut pixmap,
            left + 7.0,
            cy,
            state.phase,
            state.frame_time_s,
            accent,
            xf,
        );

        // Reserve the measured timer and meter first. Badges may shorten, but
        // neither metadata nor a long running take can overwrite the meter.
        let timer = self.line(
            &format_elapsed(state.elapsed_ms),
            MONO_FAMILY,
            t.timer_font_size,
            Weight::NORMAL,
            84.0,
            scale,
        );
        let timer_x = right - timer.width;
        self.draw_line(&mut pixmap, timer, timer_x, cy, palette.text_secondary);
        let meter_width =
            WAVEFORM_BARS as f32 * (t.waveform_bar_width + t.waveform_bar_gap) - t.waveform_bar_gap;
        let meter_x = ((timer_x - 13.0 - meter_width) * scale).round() / scale;
        draw_waveform(&mut pixmap, meter_x, cy, state, accent, &palette, &t, xf);

        let label_x = left + 22.0;
        let label = self.line(
            state.phase.label(),
            UI_FAMILY,
            t.label_font_size,
            Weight::SEMIBOLD,
            130.0,
            scale,
        );
        let mut x = label_x + label.width + 10.0;
        self.draw_line(&mut pixmap, label, label_x, cy, palette.text_primary);
        for badge in [
            Some(state.mode_badge.as_str()),
            state.context_badge.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            let room = meter_x - 12.0 - x;
            if room < 34.0 || badge.trim().is_empty() {
                continue;
            }
            let line = self.line(
                badge.trim(),
                UI_FAMILY,
                t.badge_font_size,
                Weight::SEMIBOLD,
                room - 14.0,
                scale,
            );
            let bw = line.width + 14.0;
            let bx = (x * scale).round() / scale;
            // Nested fills keep the hairline entirely inside the badge.
            for (inset, color) in [(0.0, palette.badge_border), (1.0, palette.badge_bg)] {
                if let Some(path) = rounded_rect(
                    bx + inset,
                    cy - 10.0 + inset,
                    bw - 2.0 * inset,
                    20.0 - 2.0 * inset,
                    t.badge_radius - inset,
                ) {
                    pixmap.fill_path(&path, &solid_paint(color), FillRule::Winding, xf, None);
                }
            }
            self.draw_line(&mut pixmap, line, bx + 7.0, cy, palette.badge_text);
            x = bx + bw + 5.0;
        }

        if state.has_preview() {
            let top = pad + t.compact_height as f32;
            let bottom = pad + t.expanded_height as f32;
            if let Some(divider) = tiny_skia::Rect::from_xywh(left, top, right - left, 1.0) {
                pixmap.fill_rect(divider, &solid_paint(palette.divider), xf, None);
            }
            self.draw_preview(
                &mut pixmap,
                state,
                &palette,
                (left, (top + bottom) * 0.5),
                right - left,
                scale,
            );
        }
        if let Some(note) = state.placement_note.as_deref() {
            let note = self.line(
                note,
                UI_FAMILY,
                t.note_font_size,
                Weight::NORMAL,
                right - left,
                scale,
            );
            let x = (left + right - note.width) * 0.5;
            let y = pad + height as f32
                - (t.fallback_banner_height + palette.border_width as u32) as f32 * 0.5;
            self.draw_line(&mut pixmap, note, x, y, palette.warning_text);
        }
        pixmap
    }

    fn line(
        &mut self,
        text: &str,
        family: &str,
        size: f32,
        weight: Weight,
        max_w: f32,
        scale: f32,
    ) -> TextLine {
        let size = size * scale;
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(size, size * 1.3));
        buffer.set_wrap(Wrap::None);
        buffer.set_size(Some(max_w * scale), None);
        buffer.set_ellipsize(Ellipsize::End(EllipsizeHeightLimit::Lines(1)));
        let attrs = Attrs::new().family(Family::Name(family)).weight(weight);
        let text = text.split(['\r', '\n']).next().unwrap_or_default();
        buffer.set_text(text, &attrs, Shaping::Advanced, Some(Align::Left));
        buffer.shape_until_scroll(&mut self.font_system, false);
        let (width, baseline) = buffer
            .layout_runs()
            .next()
            .map_or((0.0, 0.0), |run| (run.line_w / scale, run.line_y.floor()));
        // Align the Atkinson cap box to the midline, independent of descenders.
        let offset = size * 0.32 - baseline;
        TextLine {
            buffer,
            width,
            offset,
            scale,
        }
    }

    fn draw_line(
        &mut self,
        pixmap: &mut Pixmap,
        mut line: TextLine,
        x: f32,
        cy: f32,
        color: PillColor,
    ) {
        let ox = (x * line.scale).round() as i32;
        let oy = (cy * line.scale + line.offset).round() as i32;
        line.buffer.draw(
            &mut self.font_system,
            &mut self.swash_cache,
            color.to_cosmic(),
            |gx, gy, w, h, c| {
                blend_rect(pixmap, ox + gx, oy + gy, w, h, c);
            },
        );
    }

    fn draw_preview(
        &mut self,
        pixmap: &mut Pixmap,
        state: &PillState,
        palette: &PillPalette,
        (x, cy): (f32, f32),
        width: f32,
        scale: f32,
    ) {
        let detail = state
            .detail
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let size = self.tokens.preview_font_size;
        let leading = (size * 1.45 * scale).round().max(1.0);
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(size * scale, leading));
        buffer.set_size(Some(width * scale), None);
        buffer.set_wrap(Wrap::WordOrGlyph);
        let base = Attrs::new().family(Family::Name(READING_FAMILY));
        if let Some(detail) = detail {
            let attrs = Attrs::new().family(Family::Name(UI_FAMILY)).color(
                palette
                    .accent_error
                    .mix(palette.text_primary, 0.32)
                    .to_cosmic(),
            );
            buffer.set_ellipsize(Ellipsize::End(EllipsizeHeightLimit::Lines(2)));
            buffer.set_text(
                &detail.replace(['\r', '\n'], " "),
                &attrs,
                Shaping::Advanced,
                None,
            );
        } else {
            let stable = state.stable_preview.trim();
            let live = state.live_preview.trim();
            let space = if stable.is_empty() || live.is_empty() {
                ""
            } else {
                " "
            };
            let frozen = base.clone().color(palette.text_primary.to_cosmic());
            let mutable = base
                .clone()
                .style(Style::Italic)
                .color(palette.text_secondary.to_cosmic());
            buffer.set_rich_text(
                [(stable, frozen), (space, base.clone()), (live, mutable)],
                &base,
                Shaping::Advanced,
                None,
            );
        }
        buffer.shape_until_scroll(&mut self.font_system, false);
        // Keep the most recent two shaped lines, even for wide glyphs and
        // unbroken words. Fade the old edge only when earlier lines scrolled.
        let count = buffer.layout_runs().count();
        let Some(first) = buffer.layout_runs().nth(count.saturating_sub(2)) else {
            return;
        };
        let rtl = first.rtl;
        let ox = (x * scale).round() as i32;
        let top = (cy * scale - count.min(2) as f32 * leading * 0.5).round() as i32;
        let oy = top - first.line_top.round() as i32;
        buffer.draw(
            &mut self.font_system,
            &mut self.swash_cache,
            palette.text_primary.to_cosmic(),
            |gx, gy, w, h, mut c| {
                let y = oy + gy;
                if y < top {
                    return;
                }
                if count > 2
                    && y < top + leading as i32
                    && state.theme != PillThemeMode::HighContrast
                {
                    let distance = if rtl {
                        width * scale - gx as f32
                    } else {
                        gx as f32
                    };
                    let fade = (0.55 + distance / (44.0 * scale)).clamp(0.55, 1.0);
                    c = cosmic_text::Color::rgba(c.r(), c.g(), c.b(), (c.a() as f32 * fade) as u8);
                }
                blend_rect(pixmap, ox + gx, y, w, h, c);
            },
        );
    }
}

struct TextLine {
    buffer: Buffer,
    width: f32,
    offset: f32,
    scale: f32,
}

#[derive(Clone, Copy, PartialEq)]
struct Shell {
    width: u32,
    height: u32,
    banner: bool,
    theme: PillThemeMode,
    scale: f32,
}

impl Shell {
    fn paint(self, t: &PillTokens, palette: &PillPalette) -> Pixmap {
        let scale = self.scale;
        let pad = t.shadow_pad as f32;
        let w = self.width as f32;
        let h = self.height as f32;
        let radius = t.corner_radius.min(if self.height == t.compact_height {
            h * 0.5
        } else {
            19.0
        });
        let pixels = |n: f32| (((n + pad * 2.0) * scale).round() as u32).max(1);
        let mut pixmap = Pixmap::new(pixels(w), pixels(h)).expect("valid pill pixmap");
        let stride = pixmap.width() as usize * 4;
        let shadow = palette.shadow;
        // A smooth sigmoid of signed distance approximates a blurred edge.
        // Sample pixel centers in logical units so both lobes scale with DPI.
        for (row, scanline) in pixmap.data_mut().chunks_exact_mut(stride).enumerate() {
            let y = (row as f32 + 0.5) / scale - pad - h * 0.5;
            for (col, pixel) in scanline.chunks_exact_mut(4).enumerate() {
                let x = (col as f32 + 0.5) / scale - pad - w * 0.5;
                let dx = x.abs() - w * 0.5 + radius;
                if dx <= 0.0 && y.abs() < h * 0.5 - 1.0 {
                    continue;
                }
                let coverage = |offset: f32, softness: f32| {
                    let dy = (y - offset).abs() - h * 0.5 + radius;
                    let d = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt()
                        + dx.max(dy).min(0.0)
                        - radius;
                    1.0 / (1.0 + (d / softness).exp())
                };
                let alpha =
                    shadow.a as f32 * (0.50 * coverage(2.0, 2.1) + 0.50 * coverage(3.0, 1.05));
                let premul = |channel: u8| (channel as f32 * alpha / 255.0).round() as u8;
                pixel.copy_from_slice(&[
                    premul(shadow.r),
                    premul(shadow.g),
                    premul(shadow.b),
                    alpha.round() as u8,
                ]);
            }
        }
        let xf = Transform::from_scale(scale, scale);
        let bw = palette.border_width as f32;
        // Concentric fills share the same corner centers. The border is the
        // outer silhouette, so no dark corners can escape a white HC outline.
        for (inset, color) in [(0.0, palette.border), (bw, palette.surface)] {
            if let Some(path) = rounded_rect(
                pad + inset,
                pad + inset,
                w - 2.0 * inset,
                h - 2.0 * inset,
                radius - inset,
            ) {
                pixmap.fill_path(&path, &solid_paint(color), FillRule::Winding, xf, None);
            }
        }
        if self.banner {
            let bh = t.fallback_banner_height as f32;
            let y = pad + h - bh;
            if let Some(path) = rounded_bottom_rect(pad + bw, y, w - 2.0 * bw, bh - bw, radius - bw)
            {
                pixmap.fill_path(
                    &path,
                    &solid_paint(palette.warning_bg),
                    FillRule::Winding,
                    xf,
                    None,
                );
            }
            if let Some(rect) = tiny_skia::Rect::from_xywh(pad + bw, y, w - 2.0 * bw, 1.0) {
                pixmap.fill_rect(
                    rect,
                    &solid_paint(
                        palette
                            .warning_text
                            .with_alpha(if bw > 1.0 { 255 } else { 56 }),
                    ),
                    xf,
                    None,
                );
            }
        }
        pixmap
    }
}

/// Convenience one-shot render helper.
pub fn render_pill(state: &PillState, scale: f32) -> Pixmap {
    let mut renderer = PillRenderer::default();
    renderer.render(state, scale)
}

/// Save a `tiny_skia::Pixmap` to an un-premultiplied RGBA PNG file.
pub fn save_png(pixmap: &Pixmap, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, pixmap.width(), pixmap.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;

    // tiny-skia stores premultiplied RGBA; PNG expects straight RGBA.
    let src = pixmap.data();
    let mut straight = Vec::with_capacity(src.len());
    for px in src.chunks_exact(4) {
        let a = px[3];
        if a == 0 {
            straight.extend_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            straight.extend_from_slice(px);
        } else {
            let af = a as f32 / 255.0;
            let un = |v: u8| ((v as f32 / af).round().clamp(0.0, 255.0)) as u8;
            straight.extend_from_slice(&[un(px[0]), un(px[1]), un(px[2]), a]);
        }
    }
    writer
        .write_image_data(&straight)
        .map_err(|e| e.to_string())
}

fn phase_accent(phase: PillPhase, palette: &PillPalette) -> PillColor {
    match phase {
        PillPhase::Listening => palette.accent_listening,
        PillPhase::Starting
        | PillPhase::Finishing
        | PillPhase::Processing
        | PillPhase::Delivering => palette.accent_working,
        PillPhase::Delivered => palette.accent_done,
        PillPhase::Failed => palette.accent_error,
        PillPhase::Cancelled => palette.text_secondary,
        PillPhase::Hidden => palette.text_dim,
    }
}

fn draw_phase_glyph(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    phase: PillPhase,
    time_s: f32,
    accent: PillColor,
    xf: Transform,
) {
    if phase.is_recording() || phase.is_busy() {
        let pulse = 0.5 + 0.5 * (time_s * 3.2).sin();
        if let Some(circle) = circle_path(cx, cy, 7.0 + pulse * 2.5) {
            let halo = accent.with_alpha((72.0 - pulse * 34.0) as u8);
            pixmap.fill_path(&circle, &solid_paint(halo), FillRule::Winding, xf, None);
        }
    }
    if matches!(
        phase,
        PillPhase::Delivered | PillPhase::Failed | PillPhase::Cancelled
    ) {
        let mut pb = PathBuilder::new();
        if phase == PillPhase::Delivered {
            pb.move_to(cx - 5.0, cy);
            pb.line_to(cx - 1.5, cy + 3.5);
            pb.line_to(cx + 5.0, cy - 3.5);
        } else {
            for dy in [-4.0, 4.0] {
                pb.move_to(cx - 4.0, cy + dy);
                pb.line_to(cx + 4.0, cy - dy);
            }
        }
        if let Some(path) = pb.finish() {
            let stroke = Stroke {
                width: 2.2,
                line_cap: LineCap::Round,
                ..Default::default()
            };
            pixmap.stroke_path(&path, &solid_paint(accent), &stroke, xf, None);
        }
        return;
    }
    if let Some(core) = circle_path(cx, cy, 4.6) {
        pixmap.fill_path(&core, &solid_paint(accent), FillRule::Winding, xf, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_waveform(
    pixmap: &mut Pixmap,
    start_x: f32,
    cy: f32,
    state: &PillState,
    accent: PillColor,
    palette: &PillPalette,
    t: &PillTokens,
    xf: Transform,
) {
    let active = state.phase == PillPhase::Listening || state.phase.is_busy();
    for i in 0..WAVEFORM_BARS {
        let raw = state
            .waveform
            .get(i)
            .copied()
            .unwrap_or_default()
            .clamp(0.0, 1.0);
        let position = i as f32 / (WAVEFORM_BARS - 1) as f32;
        let edge = (position * 2.0 - 1.0).powi(2);
        let envelope = 1.0 - 0.55 * edge;
        let (amp, tint) = if state.phase.is_busy() {
            // A travelling, gold crest stays distinct from a recorded signal.
            let beat = 0.5 + 0.5 * (state.frame_time_s * 4.8 - position * 8.0).cos();
            (0.08 + 0.68 * beat.powi(2), 0.55 + 0.45 * beat)
        } else if state.phase == PillPhase::Listening {
            let breath = 0.5 + 0.5 * (state.frame_time_s * 2.8 - position * 5.0).sin();
            (raw.max(0.1 * breath), (0.28 + raw * 1.8).min(1.0))
        } else {
            (0.0, 0.0)
        };
        let h = t.waveform_min_height
            + amp * envelope * (t.waveform_max_height - t.waveform_min_height);
        let bx = start_x + i as f32 * (t.waveform_bar_width + t.waveform_bar_gap);
        let by = cy - h * 0.5;
        let warmth = if state.phase == PillPhase::Listening {
            (raw - 0.55).max(0.0)
        } else {
            0.0
        };
        let peak = accent.mix(palette.accent_working, warmth);
        let color = palette.waveform_idle.mix(peak, tint);
        let color = if active && state.theme != PillThemeMode::HighContrast {
            color.with_alpha((255.0 - 80.0 * edge) as u8)
        } else {
            color
        };
        if let Some(path) =
            rounded_rect(bx, by, t.waveform_bar_width, h, t.waveform_bar_width * 0.5)
        {
            pixmap.fill_path(&path, &solid_paint(color), FillRule::Winding, xf, None);
        }
    }
}

fn solid_paint(color: PillColor) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color(color.to_skia());
    p.anti_alias = true;
    p
}

fn circle_path(cx: f32, cy: f32, r: f32) -> Option<tiny_skia::Path> {
    PathBuilder::from_circle(cx, cy, r)
}

fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let k = r * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn rounded_bottom_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w * 0.5).min(h).max(0.0);
    let k = r * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(x, y);
    pb.line_to(x + w, y);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.close();
    pb.finish()
}

fn blend_rect(pixmap: &mut Pixmap, x: i32, y: i32, w: u32, h: u32, color: cosmic_text::Color) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let sa = color.a() as f32 / 255.0;
    if sa <= 0.0 {
        return;
    }
    let sr = (color.r() as f32 / 255.0) * sa;
    let sg = (color.g() as f32 / 255.0) * sa;
    let sb = (color.b() as f32 / 255.0) * sa;
    let data = pixmap.data_mut();
    for dy in 0..h as i32 {
        let py = y + dy;
        if py < 0 || py >= ph {
            continue;
        }
        for dx in 0..w as i32 {
            let px = x + dx;
            if px < 0 || px >= pw {
                continue;
            }
            let idx = ((py * pw + px) * 4) as usize;
            let dr = data[idx] as f32 / 255.0;
            let dg = data[idx + 1] as f32 / 255.0;
            let db = data[idx + 2] as f32 / 255.0;
            let da = data[idx + 3] as f32 / 255.0;
            let inv = 1.0 - sa;
            data[idx] = ((sr + dr * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
            data[idx + 1] = ((sg + dg * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
            data[idx + 2] = ((sb + db * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
            data[idx + 3] = ((sa + da * inv) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_falls_off_smoothly_and_banner_stays_inside_hc_outline() {
        let mut renderer = PillRenderer::default();
        let state = PillState {
            phase: PillPhase::Listening,
            theme: PillThemeMode::HighContrast,
            placement_note: Some("Compositor managed".into()),
            ..Default::default()
        };
        for scale in [1, 2] {
            let frame = renderer.render(&state, scale as f32);
            let pad = renderer.tokens().shadow_pad * scale;
            let x = frame.width() / 2;
            let bottom = frame.height() - pad;
            let pixel = |y: u32| {
                let i = ((y * frame.width() + x) * 4) as usize;
                &frame.data()[i..i + 4]
            };
            for y in bottom - 2 * scale..bottom {
                assert_eq!(pixel(y), [255; 4]);
            }
            let alphas: Vec<_> = (bottom..frame.height()).map(|y| pixel(y)[3]).collect();
            assert!(alphas.windows(2).all(|p| p[0] >= p[1]));
            assert!(alphas.windows(2).filter(|p| p[0] > p[1]).count() >= 9);
            assert!(alphas.last().unwrap() <= &1);
            assert!(frame
                .data()
                .chunks_exact(4)
                .all(|p| p[..3].iter().all(|c| *c <= p[3])));
        }
    }

    #[test]
    fn shaped_badge_width_depends_on_glyphs_and_respects_the_available_room() {
        let mut renderer = PillRenderer::default();
        for scale in [1.0, 2.0] {
            let mut measure = |text| {
                renderer
                    .line(text, UI_FAMILY, 11.0, Weight::SEMIBOLD, 48.0, scale)
                    .width
            };
            assert!(measure("WWW") > measure("iii"));
            assert!(measure("WindowsTerminal") <= 48.0);
        }
    }

    #[test]
    fn scrolling_preview_keeps_the_newest_line_without_overwriting_the_header() {
        let mut renderer = PillRenderer::default();
        let mut state = PillState {
            phase: PillPhase::Listening,
            stable_preview: "An earlier sentence. ".repeat(20),
            live_preview: "the last word".into(),
            ..Default::default()
        };
        let a = renderer.render(&state, 1.0);
        state.live_preview = "the last line".into();
        let b = renderer.render(&state, 1.0);
        let t = renderer.tokens();
        let header = ((t.shadow_pad + t.compact_height) * a.width() * 4) as usize;
        assert_eq!(&a.data()[..header], &b.data()[..header]);
        assert_ne!(&a.data()[header..], &b.data()[header..]);
    }
}

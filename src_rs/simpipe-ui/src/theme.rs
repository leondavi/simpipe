//! Visual identity: a high-contrast dark theme, embedded fonts and the shared
//! colour tokens. All text colours meet WCAG AA (most AAA) on their surfaces.

use std::sync::Arc;

use eframe::egui::{
    self, Color32 as C, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText, Shadow, Stroke,
    Style, TextStyle, Theme, ThemePreference, Visuals,
};

// ------------------------------------------------------------------ surfaces
pub const BG: C = C::from_rgb(0x0D, 0x11, 0x17);
pub const SURFACE: C = C::from_rgb(0x14, 0x1A, 0x22);
pub const CARD: C = C::from_rgb(0x1A, 0x21, 0x2B);
pub const RAISED: C = C::from_rgb(0x22, 0x2B, 0x37);
pub const HOVER: C = C::from_rgb(0x2B, 0x36, 0x45);
pub const BORDER: C = C::from_rgb(0x2A, 0x34, 0x42);
pub const BORDER_STRONG: C = C::from_rgb(0x3A, 0x47, 0x59);
pub const SELECT: C = C::from_rgb(0x1E, 0x3A, 0x5F);

// ---------------------------------------------------------------------- text
pub const TEXT: C = C::from_rgb(0xE6, 0xED, 0xF3);
pub const TEXT_2: C = C::from_rgb(0xB4, 0xBF, 0xCC);
pub const TEXT_3: C = C::from_rgb(0x8D, 0x99, 0xA8);
pub const ON_FILL: C = C::from_rgb(0xFF, 0xFF, 0xFF);
pub const ON_LIGHT: C = C::from_rgb(0x0B, 0x0F, 0x14);

// ------------------------------------------------------------------ semantic
pub const ACCENT: C = C::from_rgb(0x6A, 0xA6, 0xFF);
pub const ACCENT_FILL: C = C::from_rgb(0x25, 0x63, 0xEB);
pub const ACCENT_2: C = C::from_rgb(0x3D, 0xD6, 0xC6);
pub const SUCCESS: C = C::from_rgb(0x4A, 0xDE, 0x9A);
pub const SUCCESS_FILL: C = C::from_rgb(0x18, 0x79, 0x4E);
pub const WARN: C = C::from_rgb(0xF7, 0xC0, 0x4A);
/// Fill of the reset button: amber, so it stands out next to Run and Step.
/// Its symbol is drawn in [`ON_LIGHT`] (white on amber is too faint).
pub const RESET_FILL: C = C::from_rgb(0xF1, 0xB2, 0x3D);
pub const ERROR: C = C::from_rgb(0xFF, 0x7A, 0x7A);
/// Accent of custom hardware units built into simpipe (`builtin:*`, "RS").
pub const CUSTOM_RS: C = C::from_rgb(0xF2, 0xA9, 0x3B);
/// Accent of custom hardware units written in Python (`python:*`, "PY").
pub const CUSTOM_PY: C = C::from_rgb(0xF4, 0x7F, 0xB4);
/// Fill for destructive actions.
#[allow(dead_code)]
pub const ERROR_FILL: C = C::from_rgb(0xB4, 0x23, 0x2B);

pub const TEXT_DIM: C = TEXT_3;

/// Pipeline stage colours: fetch, decode, dispatch/IQ wait, execute, wait-retire, retire.
pub const STAGE: [C; 6] = [
    C::from_rgb(0x4C, 0x8D, 0xFF),
    C::from_rgb(0xA0, 0x7C, 0xFF),
    C::from_rgb(0x2B, 0x56, 0x70),
    C::from_rgb(0xFF, 0xB2, 0x3E),
    C::from_rgb(0x2A, 0x66, 0x48),
    C::from_rgb(0xE6, 0xED, 0xF3),
];
pub const STAGE_LABEL: [&str; 6] = ["Fetch", "Decode", "Issue queue", "Execute", "Wait to retire", "Retire"];
pub const STAGE_LETTER: [&str; 6] = ["F", "D", "Q", "X", "C", "R"];
pub const STAGE_HELP: [&str; 6] = [
    "Instruction fetched from the I-cache into the fetch buffer.",
    "Decode pipeline (front-end depth).",
    "Renamed and dispatched; waiting in the issue queue for its operands and a functional unit.",
    "Executing in a functional unit (or waiting for memory, for loads).",
    "Finished executing; waiting to retire in program order.",
    "Retired (committed).",
];
/// Long-latency execute (cache-missing loads).
pub const STAGE_LONG: C = C::from_rgb(0xFF, 0x6A, 0x3D);

/// Categorical chart palette (Okabe-Ito tuned for dark backgrounds).
pub const SERIES: [C; 8] = [
    C::from_rgb(0x56, 0xB4, 0xE9),
    C::from_rgb(0xE6, 0x9F, 0x00),
    C::from_rgb(0x2E, 0xC4, 0xA0),
    C::from_rgb(0xF0, 0xE4, 0x42),
    C::from_rgb(0x7A, 0x9C, 0xFF),
    C::from_rgb(0xFF, 0x7F, 0x50),
    C::from_rgb(0xE0, 0x8B, 0xC0),
    C::from_rgb(0xB8, 0xC2, 0xCC),
];

/// Top-down category colours: retiring, bad speculation, frontend, backend memory, backend core.
pub const TOPDOWN: [C; 5] = [
    C::from_rgb(0x2E, 0xC4, 0xA0),
    C::from_rgb(0xFF, 0x7F, 0x50),
    C::from_rgb(0xE0, 0x8B, 0xC0),
    C::from_rgb(0xE6, 0x9F, 0x00),
    C::from_rgb(0x56, 0xB4, 0xE9),
];
pub const TOPDOWN_HELP: [&str; 5] = [
    "Slots used by instructions that eventually retire.",
    "Slots lost to mispredicted branches and squashed work (wrong-path recovery).",
    "Slots lost because the front end delivered no instructions (I-cache, fetch bandwidth).",
    "Slots lost while the oldest instruction waits on the memory hierarchy.",
    "Slots lost to core resources: dependencies, functional units, ROB/IQ/register pressure.",
];

/// Semibold font family name.
pub fn semibold() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// Install fonts and the complete dark style (both theme slots, forced dark).
pub fn apply(ctx: &egui::Context) {
    let mut f = FontDefinitions::default();
    let fonts: [(&str, &'static [u8]); 3] = [
        ("inter", include_bytes!("../assets/fonts/Inter-Regular.ttf")),
        ("inter-sb", include_bytes!("../assets/fonts/Inter-SemiBold.ttf")),
        ("jbm", include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf")),
    ];
    for (n, b) in fonts {
        f.font_data.insert(n.into(), Arc::new(FontData::from_static(b)));
    }
    f.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "inter".into());
    f.families.get_mut(&FontFamily::Monospace).unwrap().insert(0, "jbm".into());
    let mut sb = vec!["inter-sb".to_string(), "inter".to_string()];
    sb.extend(f.families[&FontFamily::Proportional].iter().skip(1).cloned());
    f.families.insert(semibold(), sb);
    ctx.set_fonts(f);

    let s = style();
    ctx.set_theme(ThemePreference::Dark);
    ctx.set_style_of(Theme::Dark, s.clone());
    ctx.set_style_of(Theme::Light, s);
}

thread_local! {
    /// Reduce motion (Settings > Appearance): animations jump to their end.
    static REDUCED_MOTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Turn animations off (or on again) for the app on this thread's context.
pub fn set_reduced_motion(ctx: &egui::Context, on: bool) {
    REDUCED_MOTION.with(|r| r.set(on));
    let t = if on { 0.0 } else { Style::default().animation_time };
    ctx.all_styles_mut(|s| s.animation_time = t);
}

/// Whether animations are off.
pub fn reduced_motion() -> bool {
    REDUCED_MOTION.with(|r| r.get())
}

/// The duration of an animation of `secs` seconds (0 with reduced motion).
pub fn motion(secs: f32) -> f32 {
    if reduced_motion() {
        0.0
    } else {
        secs
    }
}

/// The frame of dialog windows (Settings, About): the window look with
/// room around the content.
pub fn dialog_frame() -> egui::Frame {
    egui::Frame::window(&style()).inner_margin(Margin::symmetric(20, 16))
}

pub fn style() -> Style {
    let mut s = Style {
        text_styles: [
            (TextStyle::Heading, FontId::new(17.0, semibold())),
            (TextStyle::Body, FontId::proportional(13.5)),
            (TextStyle::Button, FontId::proportional(13.5)),
            (TextStyle::Small, FontId::proportional(11.5)),
            (TextStyle::Monospace, FontId::monospace(12.5)),
        ]
        .into(),
        ..Style::default()
    };
    s.spacing.item_spacing = egui::vec2(8.0, 6.0);
    s.spacing.button_padding = egui::vec2(12.0, 5.0);
    s.spacing.interact_size = egui::vec2(40.0, 26.0);
    s.spacing.scroll = egui::style::ScrollStyle::thin();
    s.spacing.menu_margin = Margin::same(8);
    let v: &mut Visuals = &mut s.visuals;
    *v = Visuals::dark();
    v.panel_fill = SURFACE;
    v.window_fill = CARD;
    v.extreme_bg_color = BG;
    v.text_edit_bg_color = Some(BG);
    v.faint_bg_color = C::from_rgb(0x1E, 0x26, 0x31);
    v.code.bg_color = BG;
    v.override_text_color = None;
    v.weak_text_color = Some(TEXT_3);
    v.hyperlink_color = ACCENT;
    v.warn_fg_color = WARN;
    v.error_fg_color = ERROR;
    v.selection.bg_fill = SELECT;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.window_shadow = Shadow { offset: [0, 8], blur: 24, spread: 0, color: C::from_black_alpha(120) };
    v.popup_shadow = Shadow { offset: [0, 6], blur: 18, spread: 0, color: C::from_black_alpha(110) };
    v.collapsing_header_frame = false;
    v.indent_has_left_vline = false;
    v.grid.striped = false;
    v.slider_trailing_fill = true;
    let w = &mut v.widgets;
    let r = CornerRadius::same(6);
    for (wv, bg, st, fg) in [
        (&mut w.noninteractive, CARD, BORDER, TEXT_2),
        (&mut w.inactive, RAISED, BORDER, TEXT),
        (&mut w.hovered, HOVER, BORDER_STRONG, TEXT),
        (&mut w.active, SELECT, ACCENT, TEXT),
        (&mut w.open, HOVER, BORDER_STRONG, TEXT),
    ] {
        wv.bg_fill = bg;
        wv.weak_bg_fill = bg;
        wv.bg_stroke = Stroke::new(1.0, st);
        wv.fg_stroke = Stroke::new(1.5, fg);
        wv.corner_radius = r;
        wv.expansion = 0.0;
    }
    s
}

/// Card container.
pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
}

/// Section heading inside a card.
pub fn h(t: &str) -> RichText {
    RichText::new(t).family(semibold()).size(14.0).color(TEXT)
}

/// Large heading.
pub fn h1(t: &str) -> RichText {
    RichText::new(t).family(semibold()).size(22.0).color(TEXT)
}

/// Small uppercase caption.
pub fn caption(t: &str) -> RichText {
    RichText::new(t.to_uppercase()).size(10.5).extra_letter_spacing(0.7).color(TEXT_3)
}

/// Secondary text.
pub fn dim(t: impl Into<String>) -> RichText {
    RichText::new(t.into()).color(TEXT_2)
}

/// Hint / tertiary text.
pub fn hint(t: impl Into<String>) -> RichText {
    RichText::new(t.into()).color(TEXT_3)
}

/// Blend `c` over `base` with opacity `a` (opaque result).
pub fn mix(base: C, c: C, a: f32) -> C {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * a).round().clamp(0.0, 255.0) as u8;
    C::from_rgb(l(base.r(), c.r()), l(base.g(), c.g()), l(base.b(), c.b()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lum(c: C) -> f64 {
        let f = |v: u8| {
            let s = v as f64 / 255.0;
            if s <= 0.03928 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
    }
    fn contrast(a: C, b: C) -> f64 {
        let (x, y) = (lum(a), lum(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn text_contrast_meets_wcag_aa() {
        for bg in [BG, SURFACE, CARD, RAISED] {
            assert!(contrast(TEXT, bg) >= 7.0);
            assert!(contrast(TEXT_2, bg) >= 4.5);
            assert!(contrast(TEXT_3, bg) >= 4.5, "TEXT_3 on {bg:?}: {}", contrast(TEXT_3, bg));
            for c in [ACCENT, ACCENT_2, SUCCESS, WARN, ERROR, CUSTOM_RS, CUSTOM_PY] {
                assert!(contrast(c, bg) >= 4.5);
            }
        }
        for fill in [ACCENT_FILL, SUCCESS_FILL, ERROR_FILL] {
            assert!(contrast(ON_FILL, fill) >= 4.5);
        }
        assert!(contrast(ON_LIGHT, RESET_FILL) >= 4.5);
        for s in [STAGE[0], STAGE[1], STAGE[3], STAGE_LONG] {
            assert!(contrast(ON_LIGHT, s) >= 4.5);
        }
    }

    #[test]
    fn fonts_parse() {
        for b in [
            &include_bytes!("../assets/fonts/Inter-Regular.ttf")[..],
            &include_bytes!("../assets/fonts/Inter-SemiBold.ttf")[..],
            &include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf")[..],
        ] {
            assert!(b.len() > 100_000 && b[0..4] == [0, 1, 0, 0]);
        }
    }
}

//! Colours and fonts of the architecture figures.
//!
//! The palette is the one of the documentation figures
//! (`docs/tools/how_it_works.py`), so generated figures sit next to the
//! hand-drawn ones without a seam. Block fills are the accent colour blended
//! into the card colour, computed here, so the SVG carries plain hex colours
//! (no opacity, no gradients) and renders the same everywhere.

use super::model::Kind;
use super::Theme;

/// Sans-serif stack (the documentation site's).
pub const FONT: &str = "Inter, ui-sans-serif, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif";
/// Monospace stack, for numbers.
pub const MONO: &str = "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace";

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub bg: &'static str,
    pub card: &'static str,
    pub card2: &'static str,
    pub border: &'static str,
    pub text: &'static str,
    pub text2: &'static str,
    pub text3: &'static str,
    pub line: &'static str,
    pub blue: &'static str,
    pub teal: &'static str,
    pub violet: &'static str,
    pub amber: &'static str,
    pub rose: &'static str,
    pub green: &'static str,
    /// Share of the accent in a block's fill, and in its border.
    pub tint: f64,
    pub edge: f64,
    pub dark: bool,
}

pub const DARK: Palette = Palette {
    bg: "#0d1117",
    card: "#161b22",
    card2: "#1c2330",
    border: "#30363d",
    text: "#e6edf3",
    text2: "#aeb8c4",
    text3: "#8d98a6",
    line: "#5b6675",
    blue: "#6aa6ff",
    teal: "#3dd6c6",
    violet: "#a78bfa",
    amber: "#f7c04a",
    rose: "#ff7eb6",
    green: "#4ade9a",
    tint: 0.13,
    edge: 0.42,
    dark: true,
};

pub const LIGHT: Palette = Palette {
    bg: "#ffffff",
    card: "#f6f8fa",
    card2: "#eef2f6",
    border: "#d0d7de",
    text: "#1f2328",
    text2: "#4b5563",
    text3: "#5f6672",
    line: "#8b949e",
    blue: "#2563eb",
    // Darker than the documentation figures' teal, amber and rose so that
    // text in them, and white on them, reach WCAG AA (4.5:1).
    teal: "#0b7a70",
    violet: "#7c3aed",
    amber: "#8a5a12",
    rose: "#be185d",
    green: "#137a3a",
    tint: 0.08,
    edge: 0.38,
    dark: false,
};

impl Palette {
    pub fn of(t: Theme) -> &'static Palette {
        match t {
            Theme::Light => &LIGHT,
            Theme::Dark => &DARK,
        }
    }

    /// The accent colour of a kind of block.
    pub fn accent(&self, k: Kind) -> &'static str {
        match k {
            Kind::Compute => self.blue,
            Kind::Memory => self.teal,
            Kind::Interconnect => self.violet,
            Kind::Dram => self.green,
            Kind::CustomRust => self.amber,
            Kind::CustomPython => self.rose,
            Kind::Neutral => self.line,
        }
    }

    /// Fill of a block of kind `k` (the accent blended into the card).
    pub fn fill(&self, k: Kind) -> String {
        match k {
            Kind::Neutral => self.card.to_string(),
            _ => blend(self.accent(k), self.bg, self.tint),
        }
    }

    /// A stronger fill (meters, lane bars).
    pub fn fill_strong(&self, k: Kind) -> String {
        blend(self.accent(k), self.bg, if self.dark { 0.55 } else { 0.62 })
    }

    /// Border of a block of kind `k`.
    pub fn stroke(&self, k: Kind) -> String {
        match k {
            Kind::Neutral => self.border.to_string(),
            _ => blend(self.accent(k), self.bg, self.edge),
        }
    }

    /// Track (empty part) of meters and lane bars.
    pub fn track(&self, k: Kind) -> String {
        blend(self.accent(k), self.bg, if self.dark { 0.2 } else { 0.14 })
    }
}

fn rgb(hex: &str) -> (f64, f64, f64) {
    let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0);
    (((v >> 16) & 255) as f64, ((v >> 8) & 255) as f64, (v & 255) as f64)
}

/// `a` over `b` with opacity `t`, as a hex colour.
pub fn blend(a: &str, b: &str, t: f64) -> String {
    let (a, b) = (rgb(a), rgb(b));
    let m = |x: f64, y: f64| (x * t + y * (1.0 - t)).round().clamp(0.0, 255.0) as u32;
    format!("#{:02x}{:02x}{:02x}", m(a.0, b.0), m(a.1, b.1), m(a.2, b.2))
}

/// WCAG contrast ratio of two colours (checked by the tests).
#[cfg(test)]
pub fn contrast(a: &str, b: &str) -> f64 {
    let lum = |h: &str| {
        let (r, g, b) = rgb(h);
        let c = |v: f64| {
            let v = v / 255.0;
            if v <= 0.03928 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b)
    };
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// Approximate advance width of `s` at font size `size` (no font metrics in
/// core; good enough to fit and truncate labels deterministically).
pub fn text_width(s: &str, size: f64, mono: bool) -> f64 {
    if mono {
        return s.chars().count() as f64 * size * 0.61;
    }
    let em: f64 = s
        .chars()
        .map(|c| match c {
            'i' | 'l' | 'j' | '.' | ',' | ':' | ';' | '\'' | '|' | '!' | ' ' => 0.29,
            'f' | 't' | 'r' | 'I' | '(' | ')' | '[' | ']' | '-' => 0.38,
            'm' | 'w' | 'M' | 'W' => 0.84,
            'A'..='Z' | '0'..='9' => 0.64,
            '×' | '·' => 0.5,
            _ => 0.55,
        })
        .sum();
    em * size
}

/// `s` fitted to `w` at `size`: whole trailing ` · ` items are dropped first
/// (the least important come last), so a number is never cut; only text
/// with no item left to drop is truncated with an ellipsis.
pub fn fit(s: &str, size: f64, mono: bool, w: f64) -> String {
    if text_width(s, size, mono) <= w {
        return s.to_string();
    }
    let mut items: Vec<&str> = s.split(" · ").collect();
    while items.len() > 1 {
        items.pop();
        let t = items.join(" · ");
        if text_width(&t, size, mono) <= w {
            return t;
        }
    }
    let s = items[0];
    let mut out: Vec<char> = s.chars().collect();
    // Keep at least three characters: shorter stubs say nothing.
    while out.len() > 3 {
        out.pop();
        let t: String = out.iter().collect::<String>().trim_end().to_string() + "…";
        if text_width(&t, size, mono) <= w {
            return t;
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_endpoints() {
        assert_eq!(blend("#ffffff", "#000000", 1.0), "#ffffff");
        assert_eq!(blend("#ffffff", "#000000", 0.0), "#000000");
        assert_eq!(blend("#2563eb", "#ffffff", 0.5), "#92b1f5");
    }

    /// Text reaches WCAG AA (4.5:1) on every background it is drawn on: the
    /// texts and the accents (rail captions, tile and stop labels) on the
    /// page, the cards and every block fill, and badge letters on their
    /// accent.
    #[test]
    fn text_contrast_reaches_wcag_aa() {
        let kinds = [Kind::Compute, Kind::Memory, Kind::Interconnect, Kind::Dram, Kind::CustomRust, Kind::CustomPython];
        for p in [&LIGHT, &DARK] {
            let mut grounds = vec![p.bg.to_string(), p.card.to_string()];
            grounds.extend(kinds.iter().map(|&k| p.fill(k)));
            let mut inks = vec![p.text, p.text2, p.text3];
            inks.extend(kinds.iter().map(|&k| p.accent(k)));
            for ink in &inks {
                for g in &grounds {
                    let c = contrast(ink, g);
                    assert!(c >= 4.5, "{} theme: {ink} on {g}: {c:.2}", if p.dark { "dark" } else { "light" });
                }
            }
            let badge = if p.dark { p.bg } else { "#ffffff" };
            for k in [Kind::CustomRust, Kind::CustomPython] {
                let c = contrast(badge, p.accent(k));
                assert!(c >= 4.5, "badge on {}: {c:.2}", p.accent(k));
            }
        }
    }

    #[test]
    fn fit_truncates() {
        assert_eq!(fit("L2", 12.0, false, 100.0), "L2");
        assert_eq!(fit("1 cyc · 4 MSHRs", 10.5, true, 40.0), "1 cyc");
        let t = fit("a very long label indeed", 12.0, false, 60.0);
        assert!(t.ends_with('…') && text_width(&t, 12.0, false) <= 60.0, "{t}");
        assert_eq!(fit("abc", 12.0, false, 1.0), "");
        assert_eq!(fit("Registers", 12.0, false, 20.0), "");
    }
}

//! The heat palette of the architecture view and its smoothing.
//!
//! Utilization maps to a perceptually ordered ramp: idle units are a cool
//! steel blue, busier ones turn teal, amber, orange and red, and saturated
//! ones a dark red-brown. Luminance falls monotonically along the ramp, so
//! the order also reads in grayscale (busier is darker), and labels pick
//! whichever of the light or dark text colour contrasts more.

use eframe::egui::Color32;

/// Ramp stops: (utilization, colour). Luminance strictly decreases.
pub const STOPS: [(f32, [u8; 3]); 7] = [
    (0.00, [0x69, 0x7F, 0x9C]), // steel (idle)
    (0.18, [0x20, 0x7E, 0x73]), // teal
    (0.38, [0x86, 0x5D, 0x13]), // amber
    (0.55, [0x8F, 0x41, 0x12]), // orange
    (0.72, [0x89, 0x1E, 0x18]), // red
    (0.87, [0x69, 0x10, 0x12]), // dark red
    (1.00, [0x3A, 0x1B, 0x0D]), // brown (saturated)
];

/// Vivid glow colours matching the stops (for halos and flow pulses: the
/// fills are deliberately deep so labels stay legible).
const GLOW: [[u8; 3]; 7] = [
    [0x8F, 0xB4, 0xE0],
    [0x3D, 0xD6, 0xC6],
    [0xFF, 0xB8, 0x3E],
    [0xFF, 0x8A, 0x3D],
    [0xFF, 0x5A, 0x48],
    [0xE8, 0x3A, 0x3A],
    [0xC8, 0x5A, 0x2A],
];

fn to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn to_srgb(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    s * 255.0
}

/// Interpolate in linear light: luminance is linear in it, so it moves
/// monotonically between two stops.
fn lerp3(a: [u8; 3], b: [u8; 3], t: f32) -> [f32; 3] {
    let l = |x: u8, y: u8| to_srgb(to_linear(x) + (to_linear(y) - to_linear(x)) * t);
    [l(a[0], b[0]), l(a[1], b[1]), l(a[2], b[2])]
}

fn sample(table: &[[u8; 3]; 7], u: f32) -> Color32 {
    let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    let mut i = 0;
    while i + 2 < STOPS.len() && u > STOPS[i + 1].0 {
        i += 1;
    }
    let (u0, u1) = (STOPS[i].0, STOPS[i + 1].0);
    let t = ((u - u0) / (u1 - u0)).clamp(0.0, 1.0);
    let c = lerp3(table[i], table[i + 1], t);
    Color32::from_rgb(c[0].round() as u8, c[1].round() as u8, c[2].round() as u8)
}

/// Fill colour for utilization `u` in [0, 1].
pub fn color(u: f32) -> Color32 {
    let table: [[u8; 3]; 7] = std::array::from_fn(|i| STOPS[i].1);
    sample(&table, u)
}

/// Bright glow colour for utilization `u` (halos, flow pulses).
pub fn glow(u: f32) -> Color32 {
    sample(&GLOW, u)
}

/// Relative luminance (WCAG).
pub fn luminance(c: Color32) -> f32 {
    let f = |v: u8| {
        let s = v as f32 / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
}

pub fn contrast(a: Color32, b: Color32) -> f32 {
    let (x, y) = (luminance(a), luminance(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// Light or dark label colour, whichever contrasts more with `fill`.
pub fn text_on(fill: Color32) -> Color32 {
    let light = Color32::WHITE;
    let dark = Color32::BLACK;
    if contrast(light, fill) >= contrast(dark, fill) {
        light
    } else {
        dark
    }
}

/// Secondary (capacity) label colour on `fill`: the label colour, softened.
pub fn subtext_on(fill: Color32) -> Color32 {
    let t = text_on(fill);
    crate::theme::mix(fill, t, 0.78)
}

/// Exponential smoothing towards `target` over `dt` seconds with time
/// constant `tau` (frame-rate independent).
pub fn smooth(cur: f32, target: f32, dt: f32, tau: f32) -> f32 {
    if !target.is_finite() {
        return cur;
    }
    if tau <= 0.0 || !cur.is_finite() {
        return target;
    }
    let k = 1.0 - (-dt.max(0.0) / tau).exp();
    cur + (target - cur) * k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luminance_falls_monotonically_along_the_ramp() {
        let mut last = f32::INFINITY;
        for i in 0..=200 {
            let l = luminance(color(i as f32 / 200.0));
            // Monotonic up to the 8-bit quantization of the colours.
            assert!(l <= last + 2.5e-3, "luminance rises at {}: {l} > {last}", i as f32 / 200.0);
            last = l;
        }
        // Stops are strictly ordered.
        for w in STOPS.windows(2) {
            let l = |c: [u8; 3]| luminance(Color32::from_rgb(c[0], c[1], c[2]));
            assert!(l(w[0].1) > l(w[1].1) + 0.01);
        }
        // Distinct enough to read in grayscale: idle is several times lighter.
        assert!(luminance(color(0.0)) > 8.0 * luminance(color(1.0)));
    }

    #[test]
    fn endpoints_and_clamping() {
        assert_eq!(color(0.0), Color32::from_rgb(0x69, 0x7F, 0x9C));
        assert_eq!(color(1.0), Color32::from_rgb(0x3A, 0x1B, 0x0D));
        assert_eq!(color(-3.0), color(0.0));
        assert_eq!(color(7.0), color(1.0));
        assert_eq!(color(f32::NAN), color(0.0));
        // Idle is cool (blue dominant), saturation warm (red dominant).
        let (c0, c1) = (color(0.0), color(1.0));
        assert!(c0.b() > c0.r());
        assert!(c1.r() > c1.b() && c1.r() > c1.g());
    }

    #[test]
    fn labels_stay_legible_on_every_fill() {
        for i in 0..=100 {
            let f = color(i as f32 / 100.0);
            assert!(contrast(text_on(f), f) >= 4.5, "at {i}%: {}", contrast(text_on(f), f));
        }
    }

    #[test]
    fn smoothing_converges_without_overshoot() {
        let mut v = 0.0;
        for _ in 0..240 {
            let n = smooth(v, 1.0, 1.0 / 60.0, 0.25);
            assert!(n >= v && n <= 1.0);
            v = n;
        }
        assert!(v > 0.99);
        assert_eq!(smooth(0.3, 0.8, 0.0, 0.25), 0.3);
        assert_eq!(smooth(0.3, 0.8, 0.1, 0.0), 0.8);
        assert_eq!(smooth(0.3, f32::NAN, 0.1, 0.2), 0.3);
    }
}

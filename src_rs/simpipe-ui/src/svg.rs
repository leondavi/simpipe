//! A small SVG line-chart writer.
//!
//! The plots on screen are drawn by egui_plot, which cannot write vector
//! files. Exports to SVG redraw the same series here, in a light,
//! print-friendly style (white background, dark text), so the figures drop
//! straight into papers and slides.

use std::fmt::Write;

/// One line of a chart.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    pub name: String,
    /// Stroke colour (sRGB).
    pub color: [u8; 3],
    pub points: Vec<[f64; 2]>,
    /// Dashed stroke (for a second, comparable line).
    pub dashed: bool,
}

impl Series {
    pub fn new(name: impl Into<String>, color: [u8; 3], points: Vec<[f64; 2]>) -> Series {
        Series { name: name.into(), color, points, dashed: false }
    }

    pub fn dashed(mut self) -> Series {
        self.dashed = true;
        self
    }
}

/// A line chart: title, axis labels and series.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chart {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<Series>,
}

impl Chart {
    pub fn new(title: impl Into<String>, x_label: impl Into<String>, y_label: impl Into<String>) -> Chart {
        Chart { title: title.into(), x_label: x_label.into(), y_label: y_label.into(), series: Vec::new() }
    }

    pub fn with(mut self, s: Series) -> Chart {
        self.series.push(s);
        self
    }

    /// Data range over all finite points: ((x0, x1), (y0, y1)). The y range
    /// always includes zero; empty or flat ranges are widened.
    pub fn bounds(&self) -> ((f64, f64), (f64, f64)) {
        let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, f64::NEG_INFINITY);
        for p in self.series.iter().flat_map(|s| s.points.iter()) {
            if p[0].is_finite() && p[1].is_finite() {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
        }
        if !x0.is_finite() {
            (x0, x1) = (0.0, 1.0);
        }
        if !y1.is_finite() {
            y1 = 1.0;
        }
        if x1 - x0 <= 0.0 {
            x1 = x0 + 1.0;
        }
        if y1 - y0 <= 0.0 {
            y1 = y0 + 1.0;
        }
        ((x0, x1), (y0, y1))
    }
}

/// Round tick positions covering `[lo, hi]` with about `target` intervals:
/// steps of 1, 2 or 5 times a power of ten, starting at or below `lo` and
/// ending at or above `hi`.
pub fn nice_ticks(lo: f64, hi: f64, target: usize) -> Vec<f64> {
    if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
        return vec![lo];
    }
    let raw = (hi - lo) / target.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let start = (lo / step).floor();
    // Ticks are rounded to the step's decimals, so 3 x 0.2 gives 0.6 and
    // not 0.6000000000000001.
    let scale = 10f64.powi((-step.log10().floor()).max(0.0) as i32);
    let mut out = Vec::new();
    let mut k = 0;
    loop {
        let v = ((start + k as f64) * step * scale).round() / scale;
        out.push(if v.abs() < step * 1e-9 { 0.0 } else { v });
        if v >= hi - step * 1e-9 || k > 1000 {
            break;
        }
        k += 1;
    }
    out
}

/// Tick label: thousands as K/M/G, otherwise just enough decimals for `step`.
pub fn tick_label(v: f64, step: f64) -> String {
    let a = v.abs();
    if a >= 1e9 && step >= 1e8 {
        trim(format!("{:.1}", v / 1e9)) + "G"
    } else if a >= 1e6 && step >= 1e5 {
        trim(format!("{:.1}", v / 1e6)) + "M"
    } else if a >= 1e3 && step >= 1e2 {
        trim(format!("{:.1}", v / 1e3)) + "K"
    } else {
        let decimals = if step >= 1.0 { 0 } else { (-step.log10().floor()) as usize };
        format!("{v:.decimals$}")
    }
}

fn trim(s: String) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// Escape text for SVG.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            c => o.push(c),
        }
    }
    o
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Render the chart as a standalone SVG document of `w` x `h` pixels.
pub fn render(chart: &Chart, w: f64, h: f64) -> String {
    const FONT: &str = "font-family=\"Helvetica, Arial, sans-serif\"";
    let ((x0, x1), (y0, y1)) = chart.bounds();
    let xt = nice_ticks(x0, x1, 6);
    let yt = nice_ticks(y0, y1, 5);
    // The axes span the ticks, so the outermost labels sit on the frame.
    let (x0, x1) = (xt[0].min(x0), xt.last().copied().unwrap_or(x1).max(x1));
    let (y0, y1) = (yt[0].min(y0), yt.last().copied().unwrap_or(y1).max(y1));
    let xstep = if xt.len() > 1 { xt[1] - xt[0] } else { 1.0 };
    let ystep = if yt.len() > 1 { yt[1] - yt[0] } else { 1.0 };
    let legend = chart.series.len() > 1;
    let (left, right) = (64.0, 18.0);
    let top = if chart.title.is_empty() { 18.0 } else { 40.0 } + if legend { 22.0 } else { 0.0 };
    let bottom = if chart.x_label.is_empty() { 34.0 } else { 54.0 };
    let pw = (w - left - right).max(10.0);
    let ph = (h - top - bottom).max(10.0);
    let sx = |x: f64| left + (x - x0) / (x1 - x0) * pw;
    let sy = |y: f64| top + ph - (y - y0) / (y1 - y0) * ph;

    let mut s = String::new();
    let _ =
        writeln!(s, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">");
    let _ = writeln!(s, "<rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"#ffffff\"/>");
    if !chart.title.is_empty() {
        let _ = writeln!(
            s,
            "<text x=\"{left}\" y=\"24\" {FONT} font-size=\"15\" font-weight=\"600\" fill=\"#1a1d21\">{}</text>",
            esc(&chart.title)
        );
    }
    // Grid and tick labels.
    let _ = writeln!(s, "<g {FONT} font-size=\"11\" fill=\"#4a5260\">");
    for &v in &yt {
        let y = sy(v);
        let _ = writeln!(
            s,
            "<line x1=\"{left:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" stroke=\"#e3e6ea\" stroke-width=\"1\"/>",
            left + pw
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\">{}</text>",
            left - 8.0,
            y + 4.0,
            esc(&tick_label(v, ystep))
        );
    }
    for &v in &xt {
        let x = sx(v);
        let _ = writeln!(
            s,
            "<line x1=\"{x:.1}\" y1=\"{:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" stroke=\"#9aa3ad\" stroke-width=\"1\"/>",
            top + ph,
            top + ph + 4.0
        );
        let _ = writeln!(
            s,
            "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\">{}</text>",
            top + ph + 17.0,
            esc(&tick_label(v, xstep))
        );
    }
    let _ = writeln!(s, "</g>");
    let _ = writeln!(
        s,
        "<rect x=\"{left}\" y=\"{top}\" width=\"{pw:.1}\" height=\"{ph:.1}\" fill=\"none\" stroke=\"#9aa3ad\" \
         stroke-width=\"1\"/>"
    );
    if !chart.x_label.is_empty() {
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" {FONT} font-size=\"12\" fill=\"#1a1d21\" text-anchor=\"middle\">{}</text>",
            left + pw / 2.0,
            h - 12.0,
            esc(&chart.x_label)
        );
    }
    if !chart.y_label.is_empty() {
        let (cx, cy) = (16.0, top + ph / 2.0);
        let _ = writeln!(
            s,
            "<text x=\"{cx}\" y=\"{cy:.1}\" {FONT} font-size=\"12\" fill=\"#1a1d21\" text-anchor=\"middle\" \
             transform=\"rotate(-90 {cx} {cy:.1})\">{}</text>",
            esc(&chart.y_label)
        );
    }
    // Series, clipped to the plot area.
    let _ = writeln!(
        s,
        "<clipPath id=\"plot\"><rect x=\"{left}\" y=\"{top}\" width=\"{pw:.1}\" height=\"{ph:.1}\"/></clipPath>"
    );
    let _ = writeln!(s, "<g clip-path=\"url(#plot)\" fill=\"none\" stroke-width=\"1.8\" stroke-linejoin=\"round\">");
    for ser in &chart.series {
        let pts: Vec<String> = ser
            .points
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .map(|p| format!("{:.2},{:.2}", sx(p[0]), sy(p[1])))
            .collect();
        if pts.is_empty() {
            continue;
        }
        let dash = if ser.dashed { " stroke-dasharray=\"6 4\"" } else { "" };
        let _ = writeln!(s, "<polyline stroke=\"{}\"{dash} points=\"{}\"/>", hex(ser.color), pts.join(" "));
    }
    let _ = writeln!(s, "</g>");
    // Legend, in a row above the plot.
    if legend {
        let y = top - 12.0;
        let mut x = left;
        let _ = writeln!(s, "<g {FONT} font-size=\"12\" fill=\"#1a1d21\">");
        for ser in &chart.series {
            let dash = if ser.dashed { " stroke-dasharray=\"6 4\"" } else { "" };
            let _ = writeln!(
                s,
                "<line x1=\"{x:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" stroke=\"{}\" stroke-width=\"2.5\"{dash}/>",
                x + 22.0,
                hex(ser.color)
            );
            let _ = writeln!(s, "<text x=\"{:.1}\" y=\"{:.1}\">{}</text>", x + 28.0, y + 4.0, esc(&ser.name));
            // About 6.5 px per character at 12 px.
            x += 28.0 + 6.5 * ser.name.chars().count() as f64 + 22.0;
        }
        let _ = writeln!(s, "</g>");
    }
    s.push_str("</svg>\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_and_cover_the_range() {
        assert_eq!(nice_ticks(0.0, 1.0, 5), vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
        let t = nice_ticks(0.0, 2.37, 5);
        assert_eq!(t.first(), Some(&0.0));
        assert!(*t.last().unwrap() >= 2.37);
        assert!((t[1] - t[0] - 0.5).abs() < 1e-12, "{t:?}");
        let t = nice_ticks(13.0, 987_000.0, 6);
        assert_eq!(t[1] - t[0], 200_000.0);
        assert!(t[0] <= 13.0 && *t.last().unwrap() >= 987_000.0);
        // Degenerate ranges give one tick.
        assert_eq!(nice_ticks(3.0, 3.0, 5), vec![3.0]);
        assert_eq!(nice_ticks(f64::NAN, 1.0, 5).len(), 1);
    }

    #[test]
    fn tick_labels_match_the_step() {
        assert_eq!(tick_label(0.4, 0.2), "0.4");
        assert_eq!(tick_label(0.25, 0.05), "0.25");
        assert_eq!(tick_label(2.0, 0.5), "2.0");
        assert_eq!(tick_label(1_200_000.0, 200_000.0), "1.2M");
        assert_eq!(tick_label(2_000_000.0, 1_000_000.0), "2M");
        assert_eq!(tick_label(15_000.0, 5_000.0), "15K");
        assert_eq!(tick_label(40.0, 10.0), "40");
    }

    #[test]
    fn text_is_escaped() {
        assert_eq!(esc("a<b & \"c\""), "a&lt;b &amp; &quot;c&quot;");
        let c = Chart::new("IPC <A> & B", "x", "y").with(Series::new("A & B", [1, 2, 3], vec![[0.0, 1.0]]));
        let svg = render(&c, 400.0, 300.0);
        assert!(svg.contains("IPC &lt;A&gt; &amp; B"));
        assert!(!svg.contains("<A>"));
    }

    #[test]
    fn bounds_include_zero_and_widen_flat_data() {
        let c = Chart::new("", "", "").with(Series::new("s", [0, 0, 0], vec![[5.0, 2.0], [5.0, 2.0]]));
        assert_eq!(c.bounds(), ((5.0, 6.0), (0.0, 2.0)));
        assert_eq!(Chart::default().bounds(), ((0.0, 1.0), (0.0, 1.0)));
        let c = Chart::new("", "", "").with(Series::new("s", [0, 0, 0], vec![[0.0, f64::NAN], [1.0, -1.0]]));
        assert_eq!(c.bounds(), ((1.0, 2.0), (-1.0, 0.0)));
    }

    #[test]
    fn polyline_maps_data_to_the_plot_area() {
        // Without a title, legend or x label the plot area is
        // [64, 400-18] x [18, 300-34]; the data span the ticks exactly.
        let c = Chart::new("", "", "").with(Series::new("s", [0x12, 0xab, 0xef], vec![[0.0, 0.0], [10.0, 2.0]]));
        let svg = render(&c, 400.0, 300.0);
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"400\" height=\"300\""));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("stroke=\"#12abef\" points=\"64.00,266.00 382.00,18.00\""), "{svg}");
        // One series: no legend.
        assert!(!svg.contains("stroke-width=\"2.5\""));
        // Balanced groups.
        assert_eq!(svg.matches("<g ").count() + svg.matches("<g>").count(), svg.matches("</g>").count());
    }

    #[test]
    fn two_series_get_a_legend_and_dashes() {
        let c = Chart::new("IPC over time", "instructions", "IPC")
            .with(Series::new("A", [0, 0, 255], vec![[0.0, 1.0], [1.0, 1.5]]))
            .with(Series::new("B", [255, 0, 0], vec![[0.0, 0.5], [1.0, 0.7]]).dashed());
        let svg = render(&c, 640.0, 360.0);
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert_eq!(svg.matches("stroke-dasharray").count(), 2, "line and legend swatch");
        assert!(svg.contains(">A</text>") && svg.contains(">B</text>"));
        assert!(svg.contains(">instructions</text>") && svg.contains("rotate(-90"));
        // Empty series are skipped without breaking the document.
        let c = c.with(Series::new("empty", [0, 0, 0], vec![]));
        assert_eq!(render(&c, 640.0, 360.0).matches("<polyline").count(), 2);
    }
}

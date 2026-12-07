//! Depth post-processing and the side-by-side stereo warp.
//!
//! The warp only ever shifts pixels horizontally, so each output pixel is a
//! single 1-D interpolation along its source row. All rows run in parallel
//! with rayon; a 1080p full-SBS frame takes a few milliseconds.

use eframe::egui::Color32;
use rayon::prelude::*;

/// Low-resolution disparity map (0 = far, 1 = near).
#[derive(Clone)]
pub struct DepthMap {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl DepthMap {
    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

/// Anaglyph modes shown in the panel (index = `Settings::anaglyph`).
pub const ANAGLYPH_NAMES: [&str; 4] =
    ["Side-by-side", "Anaglyph red / cyan", "Anaglyph green / magenta", "Anaglyph amber / blue"];

/// Dubois least-squares anaglyph matrices, row-major (row = output R, G, B),
/// for [left eye, right eye]. Index 0 = red/cyan, 1 = green/magenta,
/// 2 = amber/blue. They cut ghosting and keep more colour than plain
/// channel swapping.
pub const DUBOIS: [[[f32; 9]; 2]; 3] = [
    [
        [0.437, 0.449, 0.164, -0.062, -0.062, -0.024, -0.048, -0.050, -0.017],
        [-0.011, -0.032, -0.007, 0.377, 0.761, 0.009, -0.026, -0.093, 1.234],
    ],
    [
        [-0.062, -0.158, -0.039, 0.284, 0.668, 0.143, -0.015, -0.027, 0.021],
        [0.529, 0.705, 0.024, -0.016, -0.015, -0.065, 0.009, 0.075, 0.937],
    ],
    [
        [1.062, -0.205, 0.299, -0.026, 0.908, 0.068, -0.038, -0.173, 0.022],
        [-0.016, -0.123, -0.017, 0.006, 0.062, -0.017, 0.094, 0.185, 0.911],
    ],
];

pub fn anaglyph_mix(mode: u8, l: [f32; 3], r: [f32; 3]) -> [f32; 3] {
    let m = &DUBOIS[(mode.clamp(1, 3) - 1) as usize];
    let mut out = [0f32; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let mut v = 0.0;
        for k in 0..3 {
            v += m[0][c * 3 + k] * l[k] + m[1][c * 3 + k] * r[k];
        }
        *o = v.clamp(0.0, 1.0);
    }
    out
}

pub struct StereoParams {
    pub strength: f32,
    pub convergence: f32,
    pub half: bool,
    pub swap: bool,
    pub show_depth: bool,
    pub anaglyph: u8,
    /// 3D off: output the picture as-is
    pub mono: bool,
}

/// Keeps depth stable from frame to frame.
#[derive(Default)]
pub struct DepthNormalizer {
    lo: Option<f32>,
    hi: Option<f32>,
    prev: Option<DepthMap>,
}

impl DepthNormalizer {
    /// Raw model output (bigger = nearer, arbitrary scale) -> 0..1 disparity.
    /// `temporal` 0..0.9 blends with the previous frame; `edge_fix` grows
    /// near objects by a couple of pixels so their edges don't smear.
    pub fn process(&mut self, raw: DepthMap, temporal: f32, edge_fix: bool) -> DepthMap {
        let (lo, hi) = percentiles(&raw.data, 0.02, 0.98);
        let ema = 0.9;
        let lo = self.lo.map_or(lo, |p| ema * p + (1.0 - ema) * lo);
        let hi = self.hi.map_or(hi, |p| ema * p + (1.0 - ema) * hi);
        self.lo = Some(lo);
        self.hi = Some(hi);
        let scale = 1.0 / (hi - lo).max(1e-6);

        let mut d = raw;
        d.data.par_iter_mut().for_each(|v| *v = ((*v - lo) * scale).clamp(0.0, 1.0));
        if edge_fix {
            d = max_filter(&d, 2);
        }
        d = box_blur3(&d);

        let t = temporal.clamp(0.0, 0.95);
        if t > 0.0 {
            if let Some(p) = &self.prev {
                if p.width == d.width && p.height == d.height {
                    d.data
                        .par_iter_mut()
                        .zip(p.data.par_iter())
                        .for_each(|(v, pv)| *v = t * pv + (1.0 - t) * *v);
                }
            }
        }
        self.prev = Some(d.clone());
        d
    }
}

fn percentiles(data: &[f32], lo: f32, hi: f32) -> (f32, f32) {
    let step = (data.len() / 20000).max(1);
    let mut s: Vec<f32> = data.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    let pick = |q: f32| s[((s.len() - 1) as f32 * q).round() as usize];
    (pick(lo), pick(hi))
}

/// Separable max filter (radius r).
fn max_filter(d: &DepthMap, r: usize) -> DepthMap {
    let (w, h) = (d.width, d.height);
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
            row[x] = (a..=b).map(|i| d.data[y * w + i]).fold(f32::MIN, f32::max);
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (a, b) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            row[x] = (a..=b).map(|j| tmp[j * w + x]).fold(f32::MIN, f32::max);
        }
    });
    DepthMap { width: w, height: h, data: out }
}

fn box_blur3(d: &DepthMap) -> DepthMap {
    let (w, h) = (d.width, d.height);
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut sum = 0.0;
            let mut n = 0.0;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    sum += d.data[yy * w + xx];
                    n += 1.0;
                }
            }
            row[x] = sum / n;
        }
    });
    DepthMap { width: w, height: h, data: out }
}

/// Build the SBS image. Returns (width, height, pixels).
pub fn render(
    rgba: &[u8],
    w: usize,
    h: usize,
    depth: &DepthMap,
    p: &StereoParams,
) -> (usize, usize, Vec<Color32>) {
    if p.mono {
        let px = rgba.chunks_exact(4).take(w * h).map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
        return (w, h, px);
    }
    let ana = p.anaglyph > 0 && !p.show_depth;
    let eye_w = if p.half { w / 2 } else { w };
    let out_w = if ana { w } else { eye_w * 2 };
    let mut out = vec![Color32::BLACK; out_w * h];

    let sx = depth.width as f32 / w as f32;
    let sy = depth.height as f32 / h as f32;
    let src_per_out = w as f32 / eye_w as f32;
    // per-eye shift in source pixels for disparity 1.0
    let max_shift = p.strength * w as f32 * 0.5;

    out.par_chunks_mut(out_w).enumerate().for_each(|(y, row)| {
        // depth row (bilinear in y)
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (depth.height - 1) as f32);
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(depth.height - 1);
        let wy = fy - y0 as f32;
        let src = &rgba[y * w * 4..(y + 1) * w * 4];

        let depth_at = |xs: f32| -> f32 {
            let fx = ((xs + 0.5) * sx - 0.5).clamp(0.0, (depth.width - 1) as f32);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(depth.width - 1);
            let wx = fx - x0 as f32;
            let top = depth.at(x0, y0) * (1.0 - wx) + depth.at(x1, y0) * wx;
            let bot = depth.at(x0, y1) * (1.0 - wx) + depth.at(x1, y1) * wx;
            top * (1.0 - wy) + bot * wy
        };

        let sample = |xs: f32| -> Color32 {
            let xs = xs.clamp(0.0, (w - 1) as f32);
            let x0 = xs as usize;
            let x1 = (x0 + 1).min(w - 1);
            let t = xs - x0 as f32;
            let a = &src[x0 * 4..x0 * 4 + 3];
            let b = &src[x1 * 4..x1 * 4 + 3];
            let mix = |i: usize| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t + 0.5) as u8;
            Color32::from_rgb(mix(0), mix(1), mix(2))
        };

        if ana {
            for (x, px) in row.iter_mut().enumerate() {
                let xs = x as f32;
                let shift = (depth_at(xs) - p.convergence) * max_shift;
                let (mut l, mut r) = (sample(xs - shift), sample(xs + shift));
                if p.swap {
                    std::mem::swap(&mut l, &mut r);
                }
                let f = |c: Color32| [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0];
                let o = anaglyph_mix(p.anaglyph, f(l), f(r));
                *px = Color32::from_rgb((o[0] * 255.0 + 0.5) as u8, (o[1] * 255.0 + 0.5) as u8, (o[2] * 255.0 + 0.5) as u8);
            }
            return;
        }
        let (left_half, right_half) = row.split_at_mut(eye_w);
        for x in 0..eye_w {
            let xs = (x as f32 + 0.5) * src_per_out - 0.5;
            let d = depth_at(xs);
            if p.show_depth {
                let g = (d * 255.0) as u8;
                left_half[x] = Color32::from_gray(g);
                right_half[x] = Color32::from_gray(g);
                continue;
            }
            // Near content (d > convergence) shifts right in the left eye and
            // left in the right eye, so it appears in front of the screen.
            let shift = (d - p.convergence) * max_shift;
            let l = sample(xs - shift);
            let r = sample(xs + shift);
            if p.swap {
                left_half[x] = r;
                right_half[x] = l;
            } else {
                left_half[x] = l;
                right_half[x] = r;
            }
        }
    });
    (out_w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripes(w: usize, h: usize) -> Vec<u8> {
        let mut v = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in (0..w).step_by(10) {
                let i = (y * w + x) * 4;
                v[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        v
    }

    fn lit(row: &[Color32], a: usize, b: usize) -> Vec<usize> {
        (a..b).filter(|&x| row[x].r() > 200).collect()
    }

    #[test]
    fn near_object_has_crossed_disparity() {
        let (w, h) = (200, 120);
        let img = stripes(w, h);
        let mut d = DepthMap { width: w, height: h, data: vec![0.0; w * h] };
        for y in 40..80 {
            for x in 80..120 {
                d.data[y * w + x] = 1.0;
            }
        }
        let p = StereoParams { strength: 0.06, convergence: 0.0, half: false, swap: false, show_depth: false, anaglyph: 0, mono: false };
        let (ow, oh, out) = render(&img, w, h, &d, &p);
        assert_eq!((ow, oh), (400, 120));
        let row = &out[60 * ow..61 * ow];
        // 0.06 * 200 = 12 px total parallax -> 6 px per eye
        assert_eq!(lit(row, 88, 112), vec![96, 106]); // left eye: moved right
        assert_eq!(lit(&row[w..], 88, 112), vec![94, 104]); // right eye: moved left
        // far background (d = 0, convergence 0) is unshifted
        assert_eq!(lit(row, 0, 30), vec![0, 10, 20]);
    }

    #[test]
    fn half_sbs_keeps_width() {
        let (w, h) = (200, 50);
        let img = stripes(w, h);
        let d = DepthMap { width: 20, height: 10, data: vec![0.5; 200] };
        let p = StereoParams { strength: 0.03, convergence: 0.5, half: true, swap: true, show_depth: false, anaglyph: 0, mono: false };
        let (ow, oh, out) = render(&img, w, h, &d, &p);
        assert_eq!((ow, oh, out.len()), (200, 50, 200 * 50));
    }

    #[test]
    fn anaglyph_is_single_width_and_splits_colours() {
        let (w, h) = (200, 50);
        let img = vec![255u8; w * h * 4]; // white
        let d = DepthMap { width: 20, height: 10, data: vec![0.5; 200] };
        let p = StereoParams { strength: 0.03, convergence: 0.5, half: false, swap: false, show_depth: false, anaglyph: 1, mono: false };
        let (ow, oh, out) = render(&img, w, h, &d, &p);
        assert_eq!((ow, oh), (200, 50));
        // white through red/cyan Dubois stays close to white-ish, never black
        let c = out[25 * ow + 100];
        assert!(c.r() > 150 && c.g() > 150 && c.b() > 150, "{c:?}");
        // pure red seen only by the left eye -> red channel, little cyan
        let o = anaglyph_mix(1, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        assert!(o[0] > 0.4 && o[1] == 0.0 && o[2] == 0.0, "{o:?}");
        // pure blue seen only by the right eye -> blue channel
        let o = anaglyph_mix(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert!(o[2] > 0.9 && o[0] == 0.0, "{o:?}");
    }

    #[test]
    fn normalizer_maps_to_unit_range() {
        let mut n = DepthNormalizer::default();
        let raw = DepthMap { width: 100, height: 10, data: (0..1000).map(|i| i as f32 * 3.0 + 7.0).collect() };
        let d = n.process(raw, 0.0, false);
        let (mn, mx) = d.data.iter().fold((1f32, 0f32), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(mn >= 0.0 && mn < 0.05 && mx <= 1.0 && mx > 0.95, "{mn} {mx}");
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    #[ignore]
    fn speed_1080p() {
        let (w, h) = (1920, 1080);
        let img = vec![128u8; w * h * 4];
        let mut n = DepthNormalizer::default();
        let raw = DepthMap { width: 518, height: 294, data: (0..518 * 294).map(|i| (i % 97) as f32).collect() };
        let p = StereoParams { strength: 0.035, convergence: 0.35, half: false, swap: false, show_depth: false, anaglyph: 0, mono: false };
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let d = n.process(raw.clone(), 0.3, true);
            let t1 = t.elapsed();
            let (ow, _, _) = render(&img, w, h, &d, &p);
            eprintln!("threads {} | depth post {:?} | full SBS {ow}x{h} total {:?}", rayon::current_num_threads(), t1, t.elapsed());
        }
    }
}

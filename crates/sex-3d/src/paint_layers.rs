// SPDX-License-Identifier: GPL-3.0-only
//! Ucupaint / Substance Painter-style non-destructive PBR layer painting stack:
//! multi-channel PBR layers, 12 blend modes (including tangent-space normal
//! blending), procedural generators, adjustments, paintable/procedural masks,
//! soft/hard brush dabs, solo/visibility controls, and full PBR flattening.

use crate::uv_pro::BakedImage;

// ---------------------------------------------------------------------------
// Channels & Blend Modes

/// Target PBR texture channel for a [`PaintLayer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PbrChannel {
    BaseColor,
    Roughness,
    Metallic,
    Normal,
    Height,
    Emission,
}

impl PbrChannel {
    /// Neutral base RGBA value for a channel before any layers are composited.
    pub fn default_rgba(self) -> [f32; 4] {
        match self {
            PbrChannel::BaseColor => [0.5, 0.5, 0.5, 1.0],
            PbrChannel::Roughness => [0.5, 0.5, 0.5, 1.0],
            PbrChannel::Metallic => [0.0, 0.0, 0.0, 1.0],
            PbrChannel::Normal => [0.5, 0.5, 1.0, 1.0],
            PbrChannel::Height => [0.5, 0.5, 0.5, 1.0],
            PbrChannel::Emission => [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// 12 layer blend modes including tangent-space normal blending (`MixNormal`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    Add,
    Subtract,
    Darken,
    Lighten,
    ColorDodge,
    LinearBurn,
    MixNormal,
}

fn blend_channel(d: f32, s: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Normal => s,
        BlendMode::Multiply => d * s,
        BlendMode::Screen => 1.0 - (1.0 - d) * (1.0 - s),
        BlendMode::Overlay => {
            if d < 0.5 {
                2.0 * d * s
            } else {
                1.0 - 2.0 * (1.0 - d) * (1.0 - s)
            }
        }
        BlendMode::SoftLight => {
            // Pegtop soft light: smooth and branchless.
            ((1.0 - 2.0 * s) * d + 2.0 * s) * d
        }
        BlendMode::Add => (d + s).min(1.0),
        BlendMode::Subtract => (d - s).max(0.0),
        BlendMode::Darken => d.min(s),
        BlendMode::Lighten => d.max(s),
        BlendMode::ColorDodge => {
            if s >= 1.0 - 1e-6 {
                1.0
            } else {
                (d / (1.0 - s)).min(1.0)
            }
        }
        BlendMode::LinearBurn => (d + s - 1.0).max(0.0),
        BlendMode::MixNormal => s,
    }
}

/// Composite `src` over `dst` using `mode` and effective `opacity` in `[0, 1]`.
pub fn blend_rgba(dst: [f32; 4], src: [f32; 4], mode: BlendMode, opacity: f32) -> [f32; 4] {
    let eff_a = (src[3] * opacity).clamp(0.0, 1.0);
    if eff_a <= 0.0 {
        return dst;
    }

    let blended = if mode == BlendMode::MixNormal {
        // Whiteout tangent-space normal blending.
        let n1 = [dst[0] * 2.0 - 1.0, dst[1] * 2.0 - 1.0, dst[2] * 2.0 - 1.0];
        let n2 = [src[0] * 2.0 - 1.0, src[1] * 2.0 - 1.0, src[2] * 2.0 - 1.0];
        let x = n1[0] + n2[0];
        let y = n1[1] + n2[1];
        let z = n1[2] * n2[2];
        let len = (x * x + y * y + z * z).sqrt().max(1e-6);
        [
            (x / len) * 0.5 + 0.5,
            (y / len) * 0.5 + 0.5,
            (z / len) * 0.5 + 0.5,
        ]
    } else {
        [
            blend_channel(dst[0], src[0], mode),
            blend_channel(dst[1], src[1], mode),
            blend_channel(dst[2], src[2], mode),
        ]
    };

    let inv_a = 1.0 - eff_a;
    [
        (dst[0] * inv_a + blended[0] * eff_a).clamp(0.0, 1.0),
        (dst[1] * inv_a + blended[1] * eff_a).clamp(0.0, 1.0),
        (dst[2] * inv_a + blended[2] * eff_a).clamp(0.0, 1.0),
        (eff_a + dst[3] * inv_a).clamp(0.0, 1.0),
    ]
}

// ---------------------------------------------------------------------------
// Deterministic Noise (Perlin FBM & Worley Cellular)

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash_2d(ix: i32, iy: i32, seed: u32) -> u32 {
    let h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(1_442_695_041);
    hash_u32(h)
}

fn hash_2d_f32(ix: i32, iy: i32, seed: u32) -> f32 {
    (hash_2d(ix, iy, seed) & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn grad_2d(ix: i32, iy: i32, seed: u32, dx: f32, dy: f32) -> f32 {
    let angle = hash_2d_f32(ix, iy, seed) * std::f32::consts::TAU;
    angle.cos() * dx + angle.sin() * dy
}

fn perlin_2d(x: f32, y: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let u = fade(fx);
    let v = fade(fy);

    let n00 = grad_2d(x0, y0, seed, fx, fy);
    let n10 = grad_2d(x0 + 1, y0, seed, fx - 1.0, fy);
    let n01 = grad_2d(x0, y0 + 1, seed, fx, fy - 1.0);
    let n11 = grad_2d(x0 + 1, y0 + 1, seed, fx - 1.0, fy - 1.0);

    let nx0 = lerp(n00, n10, u);
    let nx1 = lerp(n01, n11, u);
    (lerp(nx0, nx1, v) * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// Fractal Brownian Motion (Perlin) returning a value in `[0, 1]`.
pub fn perlin_fbm(u: f32, v: f32, scale: f32, octaves: u32, seed: u32) -> f32 {
    let oct = octaves.clamp(1, 12);
    let mut freq = scale.max(1e-4);
    let mut amp = 1.0f32;
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    for i in 0..oct {
        sum += perlin_2d(u * freq, v * freq, seed.wrapping_add(i * 1013)) * amp;
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// 2D Worley (Voronoi F1) cellular distance in `[0, 1]`.
pub fn worley_cells(u: f32, v: f32, scale: f32, seed: u32) -> f32 {
    let x = u * scale.max(1e-4);
    let y = v * scale.max(1e-4);
    let cx = x.floor() as i32;
    let cy = y.floor() as i32;
    let mut min_d2 = f32::INFINITY;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let nx = cx + dx;
            let ny = cy + dy;
            let px = nx as f32 + hash_2d_f32(nx, ny, seed);
            let py = ny as f32 + hash_2d_f32(nx, ny, seed.wrapping_add(7919));
            let d2 = (px - x) * (px - x) + (py - y) * (py - y);
            min_d2 = min_d2.min(d2);
        }
    }
    min_d2.sqrt().clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Procedural Sources, Adjustments, Masks, and Layers

/// Procedural texture generators.
#[derive(Clone, Debug, PartialEq)]
pub enum ProceduralSource {
    Solid([f32; 4]),
    PerlinNoise {
        scale: f32,
        octaves: u32,
        seed: u32,
    },
    WorleyCells {
        scale: f32,
        seed: u32,
    },
    CurvatureWear {
        contrast: f32,
        bias: f32,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },
    CavityDirt {
        contrast: f32,
        color: [f32; 4],
    },
    HeightGradient {
        min_h: f32,
        max_h: f32,
        low_color: [f32; 4],
        high_color: [f32; 4],
    },
}

/// Non-destructive color/value adjustment operations.
#[derive(Clone, Debug, PartialEq)]
pub enum AdjustmentOp {
    Levels { black: f32, white: f32, gamma: f32 },
    HueSatVal { hue_shift: f32, sat_scale: f32, val_scale: f32 },
    Invert,
    Clamp { min: f32, max: f32 },
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = if max > 1e-6 { d / max } else { 0.0 };
    (h, s, max)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Apply an [`AdjustmentOp`] to a single RGBA pixel.
pub fn apply_adjustment(px: [f32; 4], op: &AdjustmentOp) -> [f32; 4] {
    match *op {
        AdjustmentOp::Levels { black, white, gamma } => {
            let span = (white - black).max(1e-5);
            let inv_g = 1.0 / gamma.max(1e-4);
            let f = |c: f32| ((c - black) / span).clamp(0.0, 1.0).powf(inv_g);
            [f(px[0]), f(px[1]), f(px[2]), px[3]]
        }
        AdjustmentOp::HueSatVal { hue_shift, sat_scale, val_scale } => {
            let (h, s, v) = rgb_to_hsv(px[0], px[1], px[2]);
            let (r, g, b) = hsv_to_rgb(
                (h + hue_shift).rem_euclid(1.0),
                (s * sat_scale).clamp(0.0, 1.0),
                (v * val_scale).clamp(0.0, 1.0),
            );
            [r, g, b, px[3]]
        }
        AdjustmentOp::Invert => [1.0 - px[0], 1.0 - px[1], 1.0 - px[2], px[3]],
        AdjustmentOp::Clamp { min, max } => [
            px[0].clamp(min, max),
            px[1].clamp(min, max),
            px[2].clamp(min, max),
            px[3],
        ],
    }
}

/// Source for a [`MaskLayer`]: either a paintable scalar buffer or a procedural generator.
#[derive(Clone, Debug, PartialEq)]
pub enum MaskSource {
    Paint(Vec<f32>),
    Curvature { contrast: f32, bias: f32 },
    Cavity { contrast: f32, bias: f32 },
    Noise { scale: f32, octaves: u32, seed: u32 },
    Height { min_h: f32, max_h: f32 },
}

/// How multiple masks on the same layer combine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskBlend {
    #[default]
    Multiply,
    Add,
    Subtract,
    Replace,
}

/// A non-destructive layer mask (paintable or procedural).
#[derive(Clone, Debug, PartialEq)]
pub struct MaskLayer {
    pub name: String,
    pub source: MaskSource,
    pub invert: bool,
    pub opacity: f32,
    pub blend: MaskBlend,
    pub enabled: bool,
}

impl MaskLayer {
    pub fn paint(name: impl Into<String>, width: u32, height: u32, fill: f32) -> Self {
        Self {
            name: name.into(),
            source: MaskSource::Paint(vec![fill.clamp(0.0, 1.0); (width as usize) * (height as usize)]),
            invert: false,
            opacity: 1.0,
            blend: MaskBlend::Multiply,
            enabled: true,
        }
    }

    pub fn procedural(name: impl Into<String>, source: MaskSource) -> Self {
        Self {
            name: name.into(),
            source,
            invert: false,
            opacity: 1.0,
            blend: MaskBlend::Multiply,
            enabled: true,
        }
    }
}

/// Content kind of a [`PaintLayer`].
#[derive(Clone, Debug, PartialEq)]
pub enum LayerKind {
    Paint { rgba: Vec<[f32; 4]> },
    Fill { color: [f32; 4] },
    Procedural(ProceduralSource),
    Adjustment(AdjustmentOp),
}

/// A single layer in a [`LayerStack`].
#[derive(Clone, Debug, PartialEq)]
pub struct PaintLayer {
    pub id: u64,
    pub name: String,
    pub channel: PbrChannel,
    pub kind: LayerKind,
    pub blend: BlendMode,
    pub opacity: f32,
    pub visible: bool,
    pub solo: bool,
    pub masks: Vec<MaskLayer>,
}

/// Full set of flattened RGBA8 PBR textures produced by [`LayerStack::flatten_all_pbr`].
#[derive(Clone, Debug, PartialEq)]
pub struct PbrTextureSet {
    pub width: u32,
    pub height: u32,
    pub base_color: Vec<u8>,
    pub roughness: Vec<u8>,
    pub metallic: Vec<u8>,
    pub normal: Vec<u8>,
    pub height_map: Vec<u8>,
    pub emission: Vec<u8>,
}

/// Non-destructive multi-channel PBR layer painting stack.
#[derive(Clone, Debug)]
pub struct LayerStack {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<PaintLayer>,
    pub curvature: Option<Vec<f32>>,
    pub cavity: Option<Vec<f32>>,
    pub height_map: Option<Vec<f32>>,
    next_id: u64,
}

impl LayerStack {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            layers: Vec::new(),
            curvature: None,
            cavity: None,
            height_map: None,
            next_id: 1,
        }
    }

    /// Attach optional baked helper maps (each length `width * height`, values in `0..=1`).
    pub fn set_baked_maps(
        &mut self,
        curvature: Option<Vec<f32>>,
        cavity: Option<Vec<f32>>,
        height: Option<Vec<f32>>,
    ) {
        self.curvature = curvature;
        self.cavity = cavity;
        self.height_map = height;
    }

    /// Extract a scalar `[0, 1]` helper map from a [`BakedImage`] (red channel).
    pub fn scalar_from_baked(img: &BakedImage) -> Vec<f32> {
        img.rgba.chunks_exact(4).map(|p| p[0] as f32 / 255.0).collect()
    }

    /// Add a layer to the top of the stack and return its unique id.
    pub fn add_layer(
        &mut self,
        name: impl Into<String>,
        channel: PbrChannel,
        kind: LayerKind,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(PaintLayer {
            id,
            name: name.into(),
            channel,
            kind,
            blend: BlendMode::Normal,
            opacity: 1.0,
            visible: true,
            solo: false,
            masks: Vec::new(),
        });
        id
    }

    /// Convenience helper to add a blank transparent `LayerKind::Paint` layer.
    pub fn add_paint_layer(&mut self, name: impl Into<String>, channel: PbrChannel) -> u64 {
        let n = (self.width as usize) * (self.height as usize);
        self.add_layer(name, channel, LayerKind::Paint { rgba: vec![[0.0; 4]; n] })
    }

    pub fn layer(&self, id: u64) -> Option<&PaintLayer> {
        self.layers.iter().find(|l| l.id == id)
    }

    pub fn layer_mut(&mut self, id: u64) -> Option<&mut PaintLayer> {
        self.layers.iter_mut().find(|l| l.id == id)
    }

    /// Remove a layer by id.
    pub fn remove_layer(&mut self, id: u64) -> Option<PaintLayer> {
        let pos = self.layers.iter().position(|l| l.id == id)?;
        Some(self.layers.remove(pos))
    }

    /// Move layer `id` to `new_index` (clamped to stack bounds).
    pub fn reorder_layer(&mut self, id: u64, new_index: usize) -> bool {
        let Some(old_pos) = self.layers.iter().position(|l| l.id == id) else {
            return false;
        };
        let layer = self.layers.remove(old_pos);
        let target = new_index.min(self.layers.len());
        self.layers.insert(target, layer);
        true
    }

    /// Paint a circular brush dab onto a `LayerKind::Paint` layer.
    ///
    /// - `(x, y)`: dab center in pixel coordinates.
    /// - `radius`: brush radius in pixels.
    /// - `hardness`: `0.0` (soft radial falloff) to `1.0` (hard edge).
    /// - `opacity`: dab opacity in `0.0..=1.0`.
    pub fn paint_dab(
        &mut self,
        layer_id: u64,
        x: f32,
        y: f32,
        radius: f32,
        color: [f32; 4],
        hardness: f32,
        opacity: f32,
    ) -> bool {
        if radius <= 0.0 || opacity <= 0.0 {
            return false;
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let Some(layer) = self.layers.iter_mut().find(|l| l.id == layer_id) else {
            return false;
        };
        let LayerKind::Paint { rgba } = &mut layer.kind else {
            return false;
        };
        if rgba.len() != (w as usize) * (h as usize) {
            return false;
        }

        let hard = hardness.clamp(0.0, 1.0);
        let op = opacity.clamp(0.0, 1.0);
        let min_x = (x - radius).floor().max(0.0) as i32;
        let max_x = (x + radius).ceil().min((w - 1) as f32) as i32;
        let min_y = (y - radius).floor().max(0.0) as i32;
        let max_y = (y + radius).ceil().min((h - 1) as f32) as i32;

        for py in min_y..=max_y {
            let dy = (py as f32 + 0.5) - y;
            for px in min_x..=max_x {
                let dx = (px as f32 + 0.5) - x;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > radius {
                    continue;
                }
                let t = dist / radius;
                let falloff = if hard >= 0.999 {
                    1.0
                } else if t <= hard {
                    1.0
                } else {
                    let s = ((t - hard) / (1.0 - hard)).clamp(0.0, 1.0);
                    // Smoothstep falloff.
                    1.0 - s * s * (3.0 - 2.0 * s)
                };
                let idx = (py as usize) * (w as usize) + (px as usize);
                rgba[idx] = blend_rgba(rgba[idx], color, BlendMode::Normal, op * falloff);
            }
        }
        true
    }

    /// Paint a circular brush dab onto a `MaskSource::Paint` mask of `layer_id`.
    pub fn paint_mask_dab(
        &mut self,
        layer_id: u64,
        mask_index: usize,
        x: f32,
        y: f32,
        radius: f32,
        value: f32,
        hardness: f32,
        opacity: f32,
    ) -> bool {
        if radius <= 0.0 || opacity <= 0.0 {
            return false;
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let Some(layer) = self.layers.iter_mut().find(|l| l.id == layer_id) else {
            return false;
        };
        let Some(mask) = layer.masks.get_mut(mask_index) else {
            return false;
        };
        let MaskSource::Paint(buf) = &mut mask.source else {
            return false;
        };
        if buf.len() != (w as usize) * (h as usize) {
            return false;
        }

        let hard = hardness.clamp(0.0, 1.0);
        let op = opacity.clamp(0.0, 1.0);
        let val = value.clamp(0.0, 1.0);
        let min_x = (x - radius).floor().max(0.0) as i32;
        let max_x = (x + radius).ceil().min((w - 1) as f32) as i32;
        let min_y = (y - radius).floor().max(0.0) as i32;
        let max_y = (y + radius).ceil().min((h - 1) as f32) as i32;

        for py in min_y..=max_y {
            let dy = (py as f32 + 0.5) - y;
            for px in min_x..=max_x {
                let dx = (px as f32 + 0.5) - x;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > radius {
                    continue;
                }
                let t = dist / radius;
                let falloff = if hard >= 0.999 || t <= hard {
                    1.0
                } else {
                    let s = ((t - hard) / (1.0 - hard)).clamp(0.0, 1.0);
                    1.0 - s * s * (3.0 - 2.0 * s)
                };
                let idx = (py as usize) * (w as usize) + (px as usize);
                let a = op * falloff;
                buf[idx] = lerp(buf[idx], val, a).clamp(0.0, 1.0);
            }
        }
        true
    }

    fn sample_helper(map: &Option<Vec<f32>>, idx: usize, default: f32) -> f32 {
        map.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(default)
    }

    fn eval_procedural(&self, src: &ProceduralSource, idx: usize, u: f32, v: f32) -> [f32; 4] {
        match *src {
            ProceduralSource::Solid(c) => c,
            ProceduralSource::PerlinNoise { scale, octaves, seed } => {
                let n = perlin_fbm(u, v, scale, octaves, seed);
                [n, n, n, 1.0]
            }
            ProceduralSource::WorleyCells { scale, seed } => {
                let c = worley_cells(u, v, scale, seed);
                [c, c, c, 1.0]
            }
            ProceduralSource::CurvatureWear { contrast, bias, color_a, color_b } => {
                let curv = Self::sample_helper(&self.curvature, idx, 0.5);
                let t = ((curv - 0.5) * contrast + 0.5 + bias).clamp(0.0, 1.0);
                [
                    lerp(color_a[0], color_b[0], t),
                    lerp(color_a[1], color_b[1], t),
                    lerp(color_a[2], color_b[2], t),
                    lerp(color_a[3], color_b[3], t),
                ]
            }
            ProceduralSource::CavityDirt { contrast, color } => {
                let cav = Self::sample_helper(&self.cavity, idx, 0.0);
                let a = (cav * contrast).clamp(0.0, 1.0) * color[3];
                [color[0], color[1], color[2], a]
            }
            ProceduralSource::HeightGradient { min_h, max_h, low_color, high_color } => {
                let h = Self::sample_helper(&self.height_map, idx, v);
                let span = (max_h - min_h).max(1e-5);
                let t = ((h - min_h) / span).clamp(0.0, 1.0);
                [
                    lerp(low_color[0], high_color[0], t),
                    lerp(low_color[1], high_color[1], t),
                    lerp(low_color[2], high_color[2], t),
                    lerp(low_color[3], high_color[3], t),
                ]
            }
        }
    }

    fn eval_masks(&self, masks: &[MaskLayer], idx: usize, u: f32, v: f32) -> f32 {
        let mut combined = 1.0f32;
        for m in masks {
            if !m.enabled || m.opacity <= 0.0 {
                continue;
            }
            let raw = match &m.source {
                MaskSource::Paint(buf) => buf.get(idx).copied().unwrap_or(1.0),
                MaskSource::Curvature { contrast, bias } => {
                    let c = Self::sample_helper(&self.curvature, idx, 0.5);
                    ((c - 0.5) * contrast + 0.5 + bias).clamp(0.0, 1.0)
                }
                MaskSource::Cavity { contrast, bias } => {
                    let c = Self::sample_helper(&self.cavity, idx, 0.0);
                    (c * contrast + bias).clamp(0.0, 1.0)
                }
                MaskSource::Noise { scale, octaves, seed } => {
                    perlin_fbm(u, v, *scale, *octaves, *seed)
                }
                MaskSource::Height { min_h, max_h } => {
                    let h = Self::sample_helper(&self.height_map, idx, v);
                    let span = (max_h - min_h).max(1e-5);
                    ((h - min_h) / span).clamp(0.0, 1.0)
                }
            };
            let val = if m.invert { 1.0 - raw } else { raw }.clamp(0.0, 1.0);
            let op = m.opacity.clamp(0.0, 1.0);
            let blended = match m.blend {
                MaskBlend::Multiply => combined * val,
                MaskBlend::Add => (combined + val).min(1.0),
                MaskBlend::Subtract => (combined - val).max(0.0),
                MaskBlend::Replace => val,
            };
            combined = lerp(combined, blended, op).clamp(0.0, 1.0);
        }
        combined
    }

    /// Flatten all active layers belonging to `channel` into an RGBA8 buffer
    /// (`width * height * 4` bytes).
    pub fn flatten_channel(&self, channel: PbrChannel) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;
        let mut accum = vec![channel.default_rgba(); n];

        let any_solo = self.layers.iter().any(|l| l.channel == channel && l.solo);

        for layer in &self.layers {
            if layer.channel != channel {
                continue;
            }
            if any_solo {
                if !layer.solo {
                    continue;
                }
            } else if !layer.visible {
                continue;
            }
            if layer.opacity <= 0.0 {
                continue;
            }

            for y in 0..h {
                let v = (y as f32 + 0.5) / h as f32;
                for x in 0..w {
                    let u = (x as f32 + 0.5) / w as f32;
                    let idx = y * w + x;
                    let mask_val = self.eval_masks(&layer.masks, idx, u, v);
                    if mask_val <= 0.0 {
                        continue;
                    }
                    let eff_op = (layer.opacity * mask_val).clamp(0.0, 1.0);
                    let src = match &layer.kind {
                        LayerKind::Paint { rgba } => rgba.get(idx).copied().unwrap_or([0.0; 4]),
                        LayerKind::Fill { color } => *color,
                        LayerKind::Procedural(p) => self.eval_procedural(p, idx, u, v),
                        LayerKind::Adjustment(op) => apply_adjustment(accum[idx], op),
                    };
                    accum[idx] = blend_rgba(accum[idx], src, layer.blend, eff_op);
                }
            }
        }

        let mut out = Vec::with_capacity(n * 4);
        for px in accum {
            out.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }

    /// Flatten every PBR channel into a complete [`PbrTextureSet`].
    pub fn flatten_all_pbr(&self) -> PbrTextureSet {
        PbrTextureSet {
            width: self.width,
            height: self.height,
            base_color: self.flatten_channel(PbrChannel::BaseColor),
            roughness: self.flatten_channel(PbrChannel::Roughness),
            metallic: self.flatten_channel(PbrChannel::Metallic),
            normal: self.flatten_channel(PbrChannel::Normal),
            height_map: self.flatten_channel(PbrChannel::Height),
            emission: self.flatten_channel(PbrChannel::Emission),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_12_blend_modes() {
        let dst = [0.4, 0.6, 0.8, 1.0];
        let src = [0.5, 0.25, 0.75, 1.0];
        let modes = [
            BlendMode::Normal,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::SoftLight,
            BlendMode::Add,
            BlendMode::Subtract,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColorDodge,
            BlendMode::LinearBurn,
            BlendMode::MixNormal,
        ];
        for m in modes {
            let out = blend_rgba(dst, src, m, 1.0);
            for c in out {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c), "mode {m:?} invalid: {out:?}");
            }
        }

        // Spot-check exact formulas:
        let mul = blend_rgba([0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], BlendMode::Multiply, 1.0);
        assert!((mul[0] - 0.25).abs() < 1e-5);

        let scr = blend_rgba([0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], BlendMode::Screen, 1.0);
        assert!((scr[0] - 0.75).abs() < 1e-5);

        // Flat normal + flat normal via MixNormal stays flat (0.5, 0.5, 1.0).
        let nrm = blend_rgba([0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0], BlendMode::MixNormal, 1.0);
        assert!((nrm[0] - 0.5).abs() < 1e-5 && (nrm[1] - 0.5).abs() < 1e-5 && (nrm[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_layer_stack_crud_reorder_and_solo() {
        let mut stack = LayerStack::new(4, 4);
        let red = stack.add_layer("Red", PbrChannel::BaseColor, LayerKind::Fill { color: [1.0, 0.0, 0.0, 1.0] });
        let blue = stack.add_layer("Blue", PbrChannel::BaseColor, LayerKind::Fill { color: [0.0, 0.0, 1.0, 1.0] });

        // Blue is on top -> output is blue.
        let flat = stack.flatten_channel(PbrChannel::BaseColor);
        assert_eq!(&flat[0..4], &[0, 0, 255, 255]);

        // Reorder red on top of blue -> output is red.
        assert!(stack.reorder_layer(red, 1));
        let flat = stack.flatten_channel(PbrChannel::BaseColor);
        assert_eq!(&flat[0..4], &[255, 0, 0, 255]);

        // Solo blue -> output is blue even though red is on top.
        stack.layer_mut(blue).unwrap().solo = true;
        let flat = stack.flatten_channel(PbrChannel::BaseColor);
        assert_eq!(&flat[0..4], &[0, 0, 255, 255]);

        // Remove blue -> red shows again.
        assert!(stack.remove_layer(blue).is_some());
        let flat = stack.flatten_channel(PbrChannel::BaseColor);
        assert_eq!(&flat[0..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn test_paint_dab_soft_and_hard() {
        let mut stack = LayerStack::new(16, 16);
        let bg = stack.add_layer("BG", PbrChannel::BaseColor, LayerKind::Fill { color: [0.0, 0.0, 0.0, 1.0] });
        let _ = bg;
        let paint = stack.add_paint_layer("Strokes", PbrChannel::BaseColor);

        assert!(stack.paint_dab(paint, 8.0, 8.0, 4.0, [1.0, 0.5, 0.0, 1.0], 0.5, 1.0));
        let img = stack.flatten_channel(PbrChannel::BaseColor);

        // Center pixel (8, 8) should be bright orange.
        let center = (8 * 16 + 8) * 4;
        assert!(img[center] > 240);
        assert!(img[center + 1] > 110);
        assert_eq!(img[center + 2], 0);

        // Far corner (0, 0) should remain black.
        assert_eq!(&img[0..3], &[0, 0, 0]);
    }

    #[test]
    fn test_procedural_sources_and_helper_maps() {
        let mut stack = LayerStack::new(16, 16);
        let n = 16 * 16;
        let mut curv = vec![0.2f32; n];
        let mut cav = vec![0.0f32; n];
        let mut hmap = vec![0.0f32; n];
        for y in 0..16 {
            for x in 0..16 {
                let idx = y * 16 + x;
                if x >= 8 {
                    curv[idx] = 0.9; // convex right half
                } else {
                    cav[idx] = 0.85; // concave left half
                }
                hmap[idx] = y as f32 / 15.0;
            }
        }
        stack.set_baked_maps(Some(curv), Some(cav), Some(hmap));

        // CurvatureWear: left half dark, right half bright.
        stack.add_layer(
            "EdgeWear",
            PbrChannel::BaseColor,
            LayerKind::Procedural(ProceduralSource::CurvatureWear {
                contrast: 2.0,
                bias: 0.0,
                color_a: [0.1, 0.1, 0.1, 1.0],
                color_b: [0.9, 0.9, 0.9, 1.0],
            }),
        );
        // CavityDirt: tints left half brownish.
        stack.add_layer(
            "Dirt",
            PbrChannel::BaseColor,
            LayerKind::Procedural(ProceduralSource::CavityDirt {
                contrast: 1.0,
                color: [0.4, 0.25, 0.1, 1.0],
            }),
        );
        // PerlinNoise on Roughness.
        stack.add_layer(
            "NoiseRough",
            PbrChannel::Roughness,
            LayerKind::Procedural(ProceduralSource::PerlinNoise { scale: 4.0, octaves: 3, seed: 42 }),
        );
        // WorleyCells on Metallic.
        stack.add_layer(
            "CellsMetal",
            PbrChannel::Metallic,
            LayerKind::Procedural(ProceduralSource::WorleyCells { scale: 4.0, seed: 7 }),
        );
        // HeightGradient on Height.
        stack.add_layer(
            "HeightGrad",
            PbrChannel::Height,
            LayerKind::Procedural(ProceduralSource::HeightGradient {
                min_h: 0.0,
                max_h: 1.0,
                low_color: [0.0, 0.0, 0.0, 1.0],
                high_color: [1.0, 1.0, 1.0, 1.0],
            }),
        );

        let pbr = stack.flatten_all_pbr();
        assert_eq!(pbr.base_color.len(), n * 4);
        assert_eq!(pbr.roughness.len(), n * 4);
        assert_eq!(pbr.metallic.len(), n * 4);
        assert_eq!(pbr.normal.len(), n * 4);
        assert_eq!(pbr.height_map.len(), n * 4);
        assert_eq!(pbr.emission.len(), n * 4);

        // Right half (x=12) should be much brighter than left half (x=2) in BaseColor.
        let left_r = pbr.base_color[(8 * 16 + 2) * 4];
        let right_r = pbr.base_color[(8 * 16 + 12) * 4];
        assert!(right_r > left_r + 80, "left={left_r}, right={right_r}");

        // HeightGradient: bottom row (y=15) brighter than top row (y=0).
        assert!(pbr.height_map[(15 * 16) * 4] > pbr.height_map[0] + 200);
    }

    #[test]
    fn test_adjustments_and_masks() {
        let mut stack = LayerStack::new(8, 8);
        stack.add_layer("Base", PbrChannel::BaseColor, LayerKind::Fill { color: [0.2, 0.4, 0.8, 1.0] });
        let inv_id = stack.add_layer("Invert", PbrChannel::BaseColor, LayerKind::Adjustment(AdjustmentOp::Invert));

        // Mask out the invert layer on the left half (mask=0) and enable on right half (mask=1).
        let mut mask = MaskLayer::paint("HalfMask", 8, 8, 0.0);
        if let MaskSource::Paint(ref mut buf) = mask.source {
            for y in 0..8 {
                for x in 4..8 {
                    buf[y * 8 + x] = 1.0;
                }
            }
        }
        stack.layer_mut(inv_id).unwrap().masks.push(mask);

        let img = stack.flatten_channel(PbrChannel::BaseColor);
        // Left pixel (1, 1) stays ~(51, 102, 204).
        let l = (1 * 8 + 1) * 4;
        assert!((img[l] as i32 - 51).abs() <= 2);
        // Right pixel (6, 1) is inverted ~(204, 153, 51).
        let r = (1 * 8 + 6) * 4;
        assert!((img[r] as i32 - 204).abs() <= 2);

        // Test Levels, HueSatVal, Clamp directly.
        let lvl = apply_adjustment([0.5, 0.5, 0.5, 1.0], &AdjustmentOp::Levels { black: 0.25, white: 0.75, gamma: 1.0 });
        assert!((lvl[0] - 0.5).abs() < 1e-4);
        let cl = apply_adjustment([0.9, 0.1, 0.5, 1.0], &AdjustmentOp::Clamp { min: 0.2, max: 0.8 });
        assert!((cl[0] - 0.8).abs() < 1e-5 && (cl[1] - 0.2).abs() < 1e-5);
        let hsv = apply_adjustment([1.0, 0.0, 0.0, 1.0], &AdjustmentOp::HueSatVal { hue_shift: 1.0 / 3.0, sat_scale: 1.0, val_scale: 1.0 });
        assert!(hsv[1] > 0.95 && hsv[0] < 0.05);
    }
}

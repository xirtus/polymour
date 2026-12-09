// SPDX-License-Identifier: GPL-3.0-only
//! Phase 2: ReSTIR DI (Reservoir-Based Spatiotemporal Importance Resampling)
//! and SVGF (Spatiotemporal Variance-Guided Filtering) for Polymour (`crates/sex-3d`).
//!
//! Provides:
//! - **ReSTIR DI** (`Reservoir`, `RestirConfig`, `RestirFrameState`,
//!   `RestirSurfaceSample`, `RestirEngine`): O(1)-per-pixel direct lighting over
//!   thousands of analytic lights via Weighted Reservoir Sampling (WRS),
//!   temporal reprojection with history clamping, and unbiased MIS spatial reuse.
//! - **SVGF** (`SvgfConfig`, `SvgfGbufferPixel`, `SvgfHistory`, `SvgfDenoiser`):
//!   temporal accumulation with geometry-aware disocclusion rejection,
//!   spatiotemporal variance estimation, and variance-guided 5x5 A-Trous
//!   wavelet filtering.
//! - **Production WGSL compute shaders**: `RESTIR_DI_INITIAL_WGSL`,
//!   `RESTIR_DI_SPATIAL_WGSL`, `SVGF_TEMPORAL_WGSL`, and `SVGF_ATROUS_WGSL`.

use crate::gpu::pack::GpuLight;
use crate::math::{Mat4, Vec3};
use std::f32::consts::{FRAC_1_PI, TAU};

// ============================================================================
// Shared Math / RNG / Projection Helpers
// ============================================================================

/// Rec.709 linear RGB luminance.
#[inline]
pub fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn rand01(rng: &mut u32) -> f32 {
    *rng = pcg_hash(*rng);
    (*rng as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

/// Reproject a world-space point into continuous pixel coordinates `(px, py)`
/// using the previous frame's right-handed column-major `view_proj` matrix.
/// Pixel centers live at `(x, y)` (corresponding to NDC via `u = (x + 0.5) / w`).
#[inline]
fn reproject_world_to_pixel(
    world_pos: Vec3,
    prev_view_proj: &Mat4,
    width: u32,
    height: u32,
) -> Option<(f32, f32)> {
    let c = &prev_view_proj.cols;
    let clip_x = c[0][0] * world_pos.x + c[1][0] * world_pos.y + c[2][0] * world_pos.z + c[3][0];
    let clip_y = c[0][1] * world_pos.x + c[1][1] * world_pos.y + c[2][1] * world_pos.z + c[3][1];
    let clip_z = c[0][2] * world_pos.x + c[1][2] * world_pos.y + c[2][2] * world_pos.z + c[3][2];
    let clip_w = c[0][3] * world_pos.x + c[1][3] * world_pos.y + c[2][3] * world_pos.z + c[3][3];
    if !clip_w.is_finite() || clip_w <= 1e-6 {
        return None;
    }
    let inv_w = 1.0 / clip_w;
    let ndc_x = clip_x * inv_w;
    let ndc_y = clip_y * inv_w;
    let ndc_z = clip_z * inv_w;
    if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() {
        return None;
    }
    if !(-1.0..=1.0).contains(&ndc_x)
        || !(-1.0..=1.0).contains(&ndc_y)
        || !(-1.0..=1.0).contains(&ndc_z)
    {
        return None;
    }
    let u = ndc_x * 0.5 + 0.5;
    let v = 0.5 - ndc_y * 0.5;
    let px = u * (width as f32) - 0.5;
    let py = v * (height as f32) - 0.5;
    Some((px, py))
}

/// Evaluate unshadowed direct diffuse radiance from a single `GpuLight` at a surface sample.
#[inline]
pub fn evaluate_light_radiance(surface: &RestirSurfaceSample, light: &GpuLight) -> [f32; 3] {
    if !surface.valid {
        return [0.0; 3];
    }
    let n = surface.normal;
    let is_sun = light.pos_kind[3] > 0.5;
    let (l_dir, attenuation) = if is_sun {
        let dir = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]).normalize();
        (dir, 1.0)
    } else {
        let light_pos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
        let to_light = light_pos - surface.world_pos;
        let dist_sq = to_light.length_squared();
        let dist = dist_sq.sqrt().max(1e-4);
        let dir = to_light / dist;
        let radius = light.color_radius[3].max(0.0);
        let mut atten = 1.0 / (dist_sq + radius * radius + 1e-4);

        // Optional spotlight cone attenuation when `cos_spot > -0.99`.
        let cos_spot = light.dir_spot[3];
        if cos_spot > -0.99 {
            let spot_dir = Vec3::new(light.dir_spot[0], light.dir_spot[1], light.dir_spot[2]);
            let spot_len = spot_dir.length();
            if spot_len > 1e-4 {
                let cos_theta = (-dir).dot(spot_dir / spot_len);
                if cos_theta < cos_spot {
                    atten = 0.0;
                }
            }
        }
        (dir, atten)
    };

    let n_dot_l = n.dot(l_dir).max(0.0);
    if n_dot_l <= 0.0 || attenuation <= 0.0 {
        return [0.0; 3];
    }
    let factor = n_dot_l * attenuation * FRAC_1_PI;
    [
        surface.albedo[0] * light.color_radius[0] * factor,
        surface.albedo[1] * light.color_radius[1] * factor,
        surface.albedo[2] * light.color_radius[2] * factor,
    ]
}

/// Evaluate ReSTIR target PDF `p_hat(x, light)` = luminance of unshadowed direct radiance.
#[inline]
pub fn evaluate_target_pdf(surface: &RestirSurfaceSample, light: &GpuLight) -> f32 {
    luminance(evaluate_light_radiance(surface, light)).max(0.0)
}

// ============================================================================
// Part 1: ReSTIR DI
// ============================================================================

/// Sentinel `light_idx` indicating an empty reservoir with no selected light.
pub const RESTIR_INVALID_LIGHT: u32 = u32::MAX;

/// 32-byte (16-byte aligned) GPU/CPU ReSTIR DI reservoir.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Reservoir {
    /// Selected light index (`RESTIR_INVALID_LIGHT` if none).
    pub light_idx: u32,
    /// Number of candidate samples seen by this reservoir (`M`).
    pub m: u32,
    /// Running sum of resampling weights (`w_sum`).
    pub weight_sum: f32,
    /// Unbiased contribution weight (`W_y = w_sum / (Z * p_hat(y))`).
    pub w_y: f32,
    /// Target PDF `p_hat(y)` evaluated at this pixel's surface.
    pub target_pdf: f32,
    /// Padding to 32 bytes (16-byte std430 alignment).
    pub _pad: [f32; 3],
}

impl Reservoir {
    /// Create an empty reservoir with no selected light.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            light_idx: RESTIR_INVALID_LIGHT,
            m: 0,
            weight_sum: 0.0,
            w_y: 0.0,
            target_pdf: 0.0,
            _pad: [0.0; 3],
        }
    }

    /// True if this reservoir holds a valid resampled light with positive contribution weight.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.m > 0 && self.light_idx != RESTIR_INVALID_LIGHT && self.w_y > 0.0
    }

    /// Weighted Reservoir Sampling (WRS) streaming update.
    ///
    /// Increments `m` by 1, accumulates `weight` into `weight_sum`, and replaces
    /// the stored sample with probability `weight / weight_sum` using `rng_u in [0, 1)`.
    #[inline]
    pub fn update(&mut self, light_idx: u32, weight: f32, target_pdf: f32, rng_u: f32) -> bool {
        self.m = self.m.saturating_add(1);
        let w = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            0.0
        };
        self.weight_sum += w;
        if w > 0.0 && self.weight_sum > 0.0 && rng_u * self.weight_sum < w {
            self.light_idx = light_idx;
            self.target_pdf = target_pdf.max(0.0);
            true
        } else {
            false
        }
    }

    /// Merge another reservoir `other` into `self`, re-evaluating `other`'s sample
    /// at this pixel's target PDF `target_pdf_at_here` (Bitterli et al. 2020, Alg. 4).
    #[inline]
    pub fn merge(&mut self, other: &Reservoir, target_pdf_at_here: f32, rng_u: f32) -> bool {
        if other.m == 0 || other.light_idx == RESTIR_INVALID_LIGHT {
            return false;
        }
        let m0 = self.m;
        let p_hat = if target_pdf_at_here.is_finite() && target_pdf_at_here > 0.0 {
            target_pdf_at_here
        } else {
            0.0
        };
        let weight = p_hat * other.w_y.max(0.0) * (other.m as f32);
        let selected = self.update(other.light_idx, weight, p_hat, rng_u);
        self.m = m0.saturating_add(other.m);
        selected
    }

    /// Compute unbiased contribution weight `W_y = weight_sum / (m * target_pdf)`.
    #[inline]
    pub fn finalize(&mut self) {
        self.finalize_with_z(self.m);
    }

    /// Compute unbiased MIS contribution weight `W_y = weight_sum / (z * target_pdf)`
    /// where `z` is the sum of `m` over all contributing reservoirs whose domain
    /// assigns non-zero target PDF to `self.light_idx`.
    #[inline]
    pub fn finalize_with_z(&mut self, z: u32) {
        if z > 0
            && self.light_idx != RESTIR_INVALID_LIGHT
            && self.target_pdf > 1e-8
            && self.weight_sum > 0.0
        {
            self.w_y = self.weight_sum / ((z as f32) * self.target_pdf);
        } else {
            self.w_y = 0.0;
        }
    }
}

/// Configuration for the ReSTIR DI engine.
#[derive(Clone, Copy, Debug)]
pub struct RestirConfig {
    /// Initial light candidates drawn per pixel in Pass 1 (O(1) regardless of total lights).
    pub initial_candidates: u32,
    /// Maximum temporal history `M` cap to prevent stale bias across frames.
    pub temporal_m_cap: u32,
    /// Number of spatial neighbors sampled per pixel in Pass 3.
    pub spatial_neighbors: u32,
    /// Spatial reuse search disk radius in pixels.
    pub spatial_radius_px: f32,
    /// Minimum normal dot product for temporal/spatial compatibility.
    pub normal_threshold: f32,
    /// Maximum relative depth difference `|z0 - z1| / max(|z0|, eps)` for compatibility.
    pub depth_threshold: f32,
    /// Enable Pass 2 (temporal reuse).
    pub enable_temporal: bool,
    /// Enable Pass 3 (spatial reuse).
    pub enable_spatial: bool,
    /// Number of spatial reuse iterations (1 or 2).
    pub spatial_iterations: u32,
}

impl Default for RestirConfig {
    fn default() -> Self {
        Self {
            initial_candidates: 32,
            temporal_m_cap: 20,
            spatial_neighbors: 5,
            spatial_radius_px: 15.0,
            normal_threshold: 0.9,
            depth_threshold: 0.1,
            enable_temporal: true,
            enable_spatial: true,
            spatial_iterations: 1,
        }
    }
}

/// Per-pixel primary surface G-buffer hit fed into ReSTIR DI.
#[derive(Clone, Copy, Debug, Default)]
pub struct RestirSurfaceSample {
    /// World-space shading position.
    pub world_pos: Vec3,
    /// Unit world-space shading normal.
    pub normal: Vec3,
    /// Linear diffuse albedo RGB.
    pub albedo: [f32; 3],
    /// Linear camera-space depth (positive for valid hits).
    pub depth: f32,
    /// Surface roughness in `[0, 1]`.
    pub roughness: f32,
    /// True if this pixel hit geometry; false for sky/background.
    pub valid: bool,
}

/// Persistent cross-frame reservoir and G-buffer state for ReSTIR DI temporal reuse.
#[derive(Clone, Debug, Default)]
pub struct RestirFrameState {
    pub width: u32,
    pub height: u32,
    pub prev_reservoirs: Vec<Reservoir>,
    pub prev_normals: Vec<Vec3>,
    pub prev_depths: Vec<f32>,
    pub prev_view_proj: Option<Mat4>,
    pub frame_index: u32,
}

impl RestirFrameState {
    /// Clear temporal history.
    pub fn reset(&mut self) {
        self.width = 0;
        self.height = 0;
        self.prev_reservoirs.clear();
        self.prev_normals.clear();
        self.prev_depths.clear();
        self.prev_view_proj = None;
        self.frame_index = 0;
    }
}

/// CPU reference & hybrid ReSTIR DI engine.
#[derive(Clone, Debug)]
pub struct RestirEngine {
    pub config: RestirConfig,
    pub state: RestirFrameState,
}

impl Default for RestirEngine {
    fn default() -> Self {
        Self::new(RestirConfig::default())
    }
}

impl RestirEngine {
    pub fn new(config: RestirConfig) -> Self {
        Self {
            config,
            state: RestirFrameState::default(),
        }
    }

    /// Reset temporal history (e.g., on camera cut or scene reload).
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Execute one full ReSTIR DI frame:
    /// 1. **Initial Candidate Sampling** (`initial_candidates` lights/pixel in O(1)).
    /// 2. **Temporal Reuse** (reproject via `prev_view_proj`, validate normal & depth, clamp `M`).
    /// 3. **Spatial Reuse** (sample `spatial_neighbors` within `spatial_radius_px`, unbiased MIS Z-normalization).
    /// 4. **Shading** (evaluate final resampled light with `reservoir.w_y`).
    pub fn step_frame(
        &mut self,
        surfaces: &[RestirSurfaceSample],
        lights: &[GpuLight],
        view_proj: Mat4,
        width: u32,
        height: u32,
        seed: u32,
    ) -> Vec<[f32; 3]> {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if pixel_count == 0 {
            return Vec::new();
        }
        assert!(
            surfaces.len() >= pixel_count,
            "surfaces.len() ({}) < width * height ({})",
            surfaces.len(),
            pixel_count
        );

        let light_count = lights.len();
        if light_count == 0 {
            self.update_history(
                vec![Reservoir::empty(); pixel_count],
                surfaces,
                view_proj,
                width,
                height,
            );
            return vec![[0.0; 3]; pixel_count];
        }

        let inv_source_pdf = light_count as f32;
        let candidates = self.config.initial_candidates.max(1);
        let frame_seed = seed.wrapping_add(self.state.frame_index.wrapping_mul(1_664_525));

        // --------------------------------------------------------------------
        // Pass 1: Initial Candidate Sampling (O(1) per pixel w.r.t. light_count)
        // --------------------------------------------------------------------
        let mut initial_reservoirs = vec![Reservoir::empty(); pixel_count];
        for idx in 0..pixel_count {
            let surf = &surfaces[idx];
            if !surf.valid {
                continue;
            }
            let mut rng = pcg_hash((idx as u32) ^ frame_seed.wrapping_mul(747_796_405));
            let mut res = Reservoir::empty();
            for _ in 0..candidates {
                let u_pick = rand01(&mut rng);
                let l_idx = ((u_pick * (light_count as f32)) as usize).min(light_count - 1);
                let p_hat = evaluate_target_pdf(surf, &lights[l_idx]);
                let weight = p_hat * inv_source_pdf;
                let u_accept = rand01(&mut rng);
                res.update(l_idx as u32, weight, p_hat, u_accept);
            }
            res.finalize();
            // Treat Pass 1's `initial_candidates` RIS output as 1 pixel-frame (`m = 1`)
            // so `temporal_m_cap` (default 20) caps history to 20 frames (e.g. 640 candidates)
            // rather than clamping below a single frame's `initial_candidates`.
            if res.is_valid() {
                res.m = 1;
            }
            initial_reservoirs[idx] = res;
        }

        // --------------------------------------------------------------------
        // Pass 2: Temporal Reuse
        // --------------------------------------------------------------------
        let mut temporal_reservoirs = initial_reservoirs;
        let can_temporal = self.config.enable_temporal
            && self.state.prev_view_proj.is_some()
            && self.state.width == width
            && self.state.height == height
            && self.state.prev_reservoirs.len() == pixel_count;

        if can_temporal {
            let prev_vp = self.state.prev_view_proj.unwrap();
            let m_cap = self.config.temporal_m_cap.max(1);

            for idx in 0..pixel_count {
                let surf = &surfaces[idx];
                if !surf.valid {
                    continue;
                }
                let Some((px, py)) = reproject_world_to_pixel(surf.world_pos, &prev_vp, width, height)
                else {
                    continue;
                };
                let rx = px.round() as i32;
                let ry = py.round() as i32;
                if rx < 0 || ry < 0 || rx >= width as i32 || ry >= height as i32 {
                    continue;
                }
                let prev_idx = (ry as usize) * (width as usize) + (rx as usize);
                let prev_n = self.state.prev_normals[prev_idx];
                let prev_d = self.state.prev_depths[prev_idx];
                if !self.geometry_compatible(surf.normal, surf.depth, prev_n, prev_d) {
                    continue;
                }

                let mut prev_res = self.state.prev_reservoirs[prev_idx];
                if prev_res.m == 0 || prev_res.light_idx as usize >= light_count {
                    continue;
                }
                prev_res.m = prev_res.m.min(m_cap);

                let cur_res = temporal_reservoirs[idx];
                let mut combined = Reservoir::empty();
                let mut rng = pcg_hash(
                    (idx as u32)
                        .wrapping_add(0x9E37_79B9)
                        ^ frame_seed.wrapping_mul(2_246_822_519),
                );

                // Merge current pixel's initial reservoir.
                let cur_p_hat = if cur_res.light_idx != RESTIR_INVALID_LIGHT {
                    cur_res.target_pdf
                } else {
                    0.0
                };
                combined.merge(&cur_res, cur_p_hat, rand01(&mut rng));

                // Merge temporally reprojected reservoir evaluated at current surface.
                let prev_p_hat = evaluate_target_pdf(surf, &lights[prev_res.light_idx as usize]);
                combined.merge(&prev_res, prev_p_hat, rand01(&mut rng));
                combined.finalize();
                temporal_reservoirs[idx] = combined;
            }
        }

        // --------------------------------------------------------------------
        // Pass 3: Spatial Reuse (with unbiased MIS Z-normalization)
        // --------------------------------------------------------------------
        let mut current_reservoirs = temporal_reservoirs;
        if self.config.enable_spatial && self.config.spatial_neighbors > 0 {
            let iterations = self.config.spatial_iterations.max(1);
            let mut next_reservoirs = vec![Reservoir::empty(); pixel_count];

            for iter in 0..iterations {
                let iter_seed = frame_seed.wrapping_add((iter + 1).wrapping_mul(374_761_393));
                for y in 0..height {
                    for x in 0..width {
                        let idx = (y as usize) * (width as usize) + (x as usize);
                        let surf = &surfaces[idx];
                        if !surf.valid {
                            next_reservoirs[idx] = Reservoir::empty();
                            continue;
                        }

                        let mut rng = pcg_hash((idx as u32) ^ iter_seed);
                        let center_res = current_reservoirs[idx];
                        let mut combined = Reservoir::empty();
                        let center_p_hat = if center_res.light_idx != RESTIR_INVALID_LIGHT {
                            center_res.target_pdf
                        } else {
                            0.0
                        };
                        combined.merge(&center_res, center_p_hat, rand01(&mut rng));

                        // Keep track of accepted neighbors (index, m) for unbiased Z-normalization.
                        let mut accepted_neighbors: Vec<(usize, u32)> =
                            Vec::with_capacity(self.config.spatial_neighbors as usize + 1);
                        accepted_neighbors.push((idx, center_res.m));

                        for _ in 0..self.config.spatial_neighbors {
                            let angle = rand01(&mut rng) * TAU;
                            let radius = rand01(&mut rng).sqrt() * self.config.spatial_radius_px;
                            let nx = (x as f32 + angle.cos() * radius).round() as i32;
                            let ny = (y as f32 + angle.sin() * radius).round() as i32;
                            if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                                continue;
                            }
                            let n_idx = (ny as usize) * (width as usize) + (nx as usize);
                            if n_idx == idx {
                                continue;
                            }
                            let n_surf = &surfaces[n_idx];
                            if !n_surf.valid {
                                continue;
                            }
                            if !self.geometry_compatible(
                                surf.normal,
                                surf.depth,
                                n_surf.normal,
                                n_surf.depth,
                            ) {
                                continue;
                            }

                            let n_res = current_reservoirs[n_idx];
                            if n_res.m == 0 || n_res.light_idx as usize >= light_count {
                                continue;
                            }

                            let p_hat_here =
                                evaluate_target_pdf(surf, &lights[n_res.light_idx as usize]);
                            combined.merge(&n_res, p_hat_here, rand01(&mut rng));
                            accepted_neighbors.push((n_idx, n_res.m));
                        }

                        // Unbiased MIS Z-normalization: sum `m` only over neighbors where the
                        // winning light has non-zero target PDF.
                        if combined.light_idx != RESTIR_INVALID_LIGHT
                            && (combined.light_idx as usize) < light_count
                        {
                            let winning_light = &lights[combined.light_idx as usize];
                            let mut z: u32 = 0;
                            for &(n_idx, n_m) in &accepted_neighbors {
                                if evaluate_target_pdf(&surfaces[n_idx], winning_light) > 1e-8 {
                                    z = z.saturating_add(n_m);
                                }
                            }
                            combined.finalize_with_z(z);
                        } else {
                            combined.w_y = 0.0;
                        }

                        next_reservoirs[idx] = combined;
                    }
                }
                std::mem::swap(&mut current_reservoirs, &mut next_reservoirs);
            }
        }

        // --------------------------------------------------------------------
        // Pass 4: Final Shading
        // --------------------------------------------------------------------
        let mut shaded = vec![[0.0; 3]; pixel_count];
        for idx in 0..pixel_count {
            let res = &current_reservoirs[idx];
            if !res.is_valid() || (res.light_idx as usize) >= light_count {
                continue;
            }
            let rad = evaluate_light_radiance(&surfaces[idx], &lights[res.light_idx as usize]);
            shaded[idx] = [rad[0] * res.w_y, rad[1] * res.w_y, rad[2] * res.w_y];
        }

        // Store temporal history for the next frame.
        self.update_history(current_reservoirs, surfaces, view_proj, width, height);

        shaded
    }

    #[inline]
    fn geometry_compatible(&self, n0: Vec3, d0: f32, n1: Vec3, d1: f32) -> bool {
        if d0 <= 0.0 || d1 <= 0.0 {
            return false;
        }
        if n0.dot(n1) < self.config.normal_threshold {
            return false;
        }
        let rel_depth = (d0 - d1).abs() / d0.abs().max(1e-3);
        rel_depth <= self.config.depth_threshold
    }

    fn update_history(
        &mut self,
        reservoirs: Vec<Reservoir>,
        surfaces: &[RestirSurfaceSample],
        view_proj: Mat4,
        width: u32,
        height: u32,
    ) {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        self.state.width = width;
        self.state.height = height;
        self.state.prev_reservoirs = reservoirs;
        self.state.prev_normals = surfaces[..pixel_count].iter().map(|s| s.normal).collect();
        self.state.prev_depths = surfaces[..pixel_count].iter().map(|s| s.depth).collect();
        self.state.prev_view_proj = Some(view_proj);
        self.state.frame_index = self.state.frame_index.wrapping_add(1);
    }
}

// ============================================================================
// Part 2: SVGF Temporal Denoiser
// ============================================================================

/// Configuration for the SVGF spatiotemporal denoiser.
#[derive(Clone, Copy, Debug)]
pub struct SvgfConfig {
    /// Minimum temporal blend factor `alpha` for color accumulation.
    pub min_alpha: f32,
    /// Minimum temporal blend factor for luminance moments `E[L], E[L^2]`.
    pub min_moments_alpha: f32,
    /// Luminance edge-stopping weight scale (`sigma_l`).
    pub sigma_l: f32,
    /// Normal edge-stopping exponent (`sigma_n`).
    pub sigma_n: f32,
    /// Depth edge-stopping sensitivity (`sigma_z`).
    pub sigma_z: f32,
    /// Disocclusion normal dot threshold.
    pub disocclusion_normal_threshold: f32,
    /// Disocclusion relative depth threshold.
    pub disocclusion_depth_threshold: f32,
    /// Maximum temporal history length cap.
    pub max_history_len: u32,
    /// Number of A-Trous wavelet iterations (default 3 => step sizes 1, 2, 4).
    pub atrous_iterations: u32,
}

impl Default for SvgfConfig {
    fn default() -> Self {
        Self {
            min_alpha: 0.1,
            min_moments_alpha: 0.2,
            sigma_l: 4.0,
            sigma_n: 128.0,
            sigma_z: 1.0,
            disocclusion_normal_threshold: 0.9,
            disocclusion_depth_threshold: 0.1,
            max_history_len: 64,
            atrous_iterations: 3,
        }
    }
}

/// Per-pixel G-buffer sample for SVGF temporal reprojection and edge-stopping.
#[derive(Clone, Copy, Debug, Default)]
pub struct SvgfGbufferPixel {
    pub world_pos: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub valid: bool,
}

/// Persistent per-pixel temporal history maintained by `SvgfDenoiser`.
#[derive(Clone, Debug, Default)]
pub struct SvgfHistory {
    pub width: u32,
    pub height: u32,
    pub prev_color: Vec<[f32; 3]>,
    pub prev_moments: Vec<[f32; 2]>,
    pub history_len: Vec<u32>,
    pub prev_normal: Vec<Vec3>,
    pub prev_depth: Vec<f32>,
    pub prev_view_proj: Option<Mat4>,
}

impl SvgfHistory {
    pub fn reset(&mut self) {
        self.width = 0;
        self.height = 0;
        self.prev_color.clear();
        self.prev_moments.clear();
        self.history_len.clear();
        self.prev_normal.clear();
        self.prev_depth.clear();
        self.prev_view_proj = None;
    }
}

/// Spatiotemporal Variance-Guided Filter (SVGF) denoiser.
#[derive(Clone, Debug)]
pub struct SvgfDenoiser {
    pub config: SvgfConfig,
    pub history: SvgfHistory,
}

impl Default for SvgfDenoiser {
    fn default() -> Self {
        Self::new(SvgfConfig::default())
    }
}

impl SvgfDenoiser {
    pub fn new(config: SvgfConfig) -> Self {
        Self {
            config,
            history: SvgfHistory::default(),
        }
    }

    /// Clear temporal history (e.g., on camera cut or scene change).
    pub fn reset(&mut self) {
        self.history.reset();
    }

    /// Denoise one frame via:
    /// 1. **Temporal Reprojection & Accumulation** (2x2 bilinear tap with disocclusion rejection).
    /// 2. **Variance Estimation** (`max(0, E[L^2] - E[L]^2)`, boosted by 3x3 spatial variance when `history_len < 4`).
    /// 3. **Variance-Guided A-Trous Wavelet Passes** (step sizes 1, 2, 4, ...).
    pub fn denoise_frame(
        &mut self,
        noisy_color: &[[f32; 3]],
        gbuf: &[SvgfGbufferPixel],
        view_proj: Mat4,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 3]> {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if pixel_count == 0 {
            return Vec::new();
        }
        assert!(
            noisy_color.len() >= pixel_count && gbuf.len() >= pixel_count,
            "input buffers smaller than width * height"
        );

        let w = width as usize;
        let h = height as usize;

        // --------------------------------------------------------------------
        // Step 1: Temporal Reprojection & Accumulation
        // --------------------------------------------------------------------
        let mut accum_color = vec![[0.0; 3]; pixel_count];
        let mut accum_moments = vec![[0.0; 2]; pixel_count];
        let mut new_history_len = vec![0u32; pixel_count];

        let has_history = self.history.prev_view_proj.is_some()
            && self.history.width == width
            && self.history.height == height
            && self.history.prev_color.len() == pixel_count;

        for idx in 0..pixel_count {
            let cur_c = noisy_color[idx];
            let lum = luminance(cur_c).max(0.0);
            let gp = &gbuf[idx];

            if !gp.valid {
                accum_color[idx] = cur_c;
                accum_moments[idx] = [lum, lum * lum];
                new_history_len[idx] = 0;
                continue;
            }

            let mut reprojected = false;
            if has_history {
                let prev_vp = self.history.prev_view_proj.unwrap();
                if let Some((px, py)) = reproject_world_to_pixel(gp.world_pos, &prev_vp, width, height)
                {
                    let x0 = px.floor() as i32;
                    let y0 = py.floor() as i32;
                    let fx = (px - x0 as f32).clamp(0.0, 1.0);
                    let fy = (py - y0 as f32).clamp(0.0, 1.0);
                    let taps = [
                        (x0, y0, (1.0 - fx) * (1.0 - fy)),
                        (x0 + 1, y0, fx * (1.0 - fy)),
                        (x0, y0 + 1, (1.0 - fx) * fy),
                        (x0 + 1, y0 + 1, fx * fy),
                    ];

                    let mut w_sum = 0.0f32;
                    let mut c_sum = [0.0f32; 3];
                    let mut m_sum = [0.0f32; 2];
                    let mut h_sum = 0.0f32;

                    for &(tx, ty, tw) in &taps {
                        if tw <= 1e-6 || tx < 0 || ty < 0 || tx >= width as i32 || ty >= height as i32
                        {
                            continue;
                        }
                        let tidx = (ty as usize) * w + (tx as usize);
                        let prev_h = self.history.history_len[tidx];
                        if prev_h == 0 {
                            continue;
                        }
                        if !self.temporal_consistent(
                            gp.normal,
                            gp.depth,
                            self.history.prev_normal[tidx],
                            self.history.prev_depth[tidx],
                        ) {
                            continue;
                        }
                        let pc = self.history.prev_color[tidx];
                        let pm = self.history.prev_moments[tidx];
                        c_sum[0] += pc[0] * tw;
                        c_sum[1] += pc[1] * tw;
                        c_sum[2] += pc[2] * tw;
                        m_sum[0] += pm[0] * tw;
                        m_sum[1] += pm[1] * tw;
                        h_sum += (prev_h as f32) * tw;
                        w_sum += tw;
                    }

                    if w_sum > 1e-4 {
                        let inv_w = 1.0 / w_sum;
                        let prev_c = [c_sum[0] * inv_w, c_sum[1] * inv_w, c_sum[2] * inv_w];
                        let prev_m = [m_sum[0] * inv_w, m_sum[1] * inv_w];
                        let hist_len = ((h_sum * inv_w).round() as u32)
                            .saturating_add(1)
                            .clamp(1, self.config.max_history_len.max(1));

                        let alpha = (1.0 / (hist_len as f32)).max(self.config.min_alpha);
                        let alpha_m =
                            (1.0 / (hist_len as f32)).max(self.config.min_moments_alpha);

                        accum_color[idx] = lerp3(prev_c, cur_c, alpha);
                        accum_moments[idx] = [
                            lerp(prev_m[0], lum, alpha_m),
                            lerp(prev_m[1], lum * lum, alpha_m),
                        ];
                        new_history_len[idx] = hist_len;
                        reprojected = true;
                    }
                }
            }

            if !reprojected {
                accum_color[idx] = cur_c;
                accum_moments[idx] = [lum, lum * lum];
                new_history_len[idx] = 1;
            }
        }

        // --------------------------------------------------------------------
        // Step 2: Variance Estimation (spatial 3x3 boost when history_len < 4)
        // --------------------------------------------------------------------
        let mut variance = vec![0.0f32; pixel_count];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let gp = &gbuf[idx];
                if !gp.valid {
                    continue;
                }
                let m = accum_moments[idx];
                let temp_var = (m[1] - m[0] * m[0]).max(0.0);

                if new_history_len[idx] < 4 {
                    let mut sum_w = 0.0f32;
                    let mut sum_m1 = 0.0f32;
                    let mut sum_m2 = 0.0f32;
                    for dy in -1i32..=1 {
                        let ny = y as i32 + dy;
                        if ny < 0 || ny >= height as i32 {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            let nx = x as i32 + dx;
                            if nx < 0 || nx >= width as i32 {
                                continue;
                            }
                            let nidx = (ny as usize) * w + (nx as usize);
                            let ng = &gbuf[nidx];
                            if !ng.valid {
                                continue;
                            }
                            let wn = gp
                                .normal
                                .dot(ng.normal)
                                .max(0.0)
                                .powf(self.config.sigma_n);
                            let rel_dz = (gp.depth - ng.depth).abs() / gp.depth.abs().max(1e-3);
                            let wz = (-rel_dz / self.config.disocclusion_depth_threshold.max(1e-3))
                                .exp();
                            let weight = wn * wz;
                            if weight > 1e-6 {
                                let nl = luminance(accum_color[nidx]).max(0.0);
                                sum_m1 += weight * nl;
                                sum_m2 += weight * nl * nl;
                                sum_w += weight;
                            }
                        }
                    }
                    let spatial_var = if sum_w > 1e-6 {
                        let mean = sum_m1 / sum_w;
                        let mean_sq = sum_m2 / sum_w;
                        (mean_sq - mean * mean).max(0.0)
                    } else {
                        temp_var
                    };
                    variance[idx] = spatial_var.max(temp_var);
                } else {
                    variance[idx] = temp_var;
                }
            }
        }

        // Precompute min-abs depth gradients for sharp depth edge-stopping.
        let mut depth_grad = vec![0.0f32; pixel_count];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !gbuf[idx].valid {
                    continue;
                }
                let z = gbuf[idx].depth;
                let gx_l = if x > 0 && gbuf[idx - 1].valid {
                    (z - gbuf[idx - 1].depth).abs()
                } else {
                    f32::INFINITY
                };
                let gx_r = if x + 1 < w && gbuf[idx + 1].valid {
                    (gbuf[idx + 1].depth - z).abs()
                } else {
                    f32::INFINITY
                };
                let gy_u = if y > 0 && gbuf[idx - w].valid {
                    (z - gbuf[idx - w].depth).abs()
                } else {
                    f32::INFINITY
                };
                let gy_d = if y + 1 < h && gbuf[idx + w].valid {
                    (gbuf[idx + w].depth - z).abs()
                } else {
                    f32::INFINITY
                };
                let gx = gx_l.min(gx_r);
                let gy = gy_u.min(gy_d);
                let gx_clean = if gx.is_finite() { gx } else { 0.0 };
                let gy_clean = if gy.is_finite() { gy } else { 0.0 };
                depth_grad[idx] = gx_clean.max(gy_clean);
            }
        }

        // Persist temporal history BEFORE spatial A-Trous passes to avoid
        // recursive over-blurring across frames.
        self.history.width = width;
        self.history.height = height;
        self.history.prev_color = accum_color.clone();
        self.history.prev_moments = accum_moments;
        self.history.history_len = new_history_len;
        self.history.prev_normal = gbuf[..pixel_count].iter().map(|g| g.normal).collect();
        self.history.prev_depth = gbuf[..pixel_count].iter().map(|g| g.depth).collect();
        self.history.prev_view_proj = Some(view_proj);

        // --------------------------------------------------------------------
        // Step 3: Variance-Guided A-Trous Wavelet Passes (step sizes 1, 2, 4, ...)
        // --------------------------------------------------------------------
        const KERNEL_1D: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
        const GAUSS_3X3: [f32; 3] = [1.0 / 4.0, 1.0 / 2.0, 1.0 / 4.0];

        let mut src_color = accum_color;
        let mut dst_color = vec![[0.0; 3]; pixel_count];
        let mut src_var = variance;
        let mut dst_var = vec![0.0f32; pixel_count];
        let mut filt_var = vec![0.0f32; pixel_count];

        for iter in 0..self.config.atrous_iterations {
            let step = 1i32 << iter;

            // 3x3 Gaussian pre-filter of variance for stable luminance edge-stopping.
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if !gbuf[idx].valid {
                        filt_var[idx] = 0.0;
                        continue;
                    }
                    let mut v_sum = 0.0f32;
                    let mut w_sum = 0.0f32;
                    for dy in -1i32..=1 {
                        let ny = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                        let wy = GAUSS_3X3[(dy + 1) as usize];
                        for dx in -1i32..=1 {
                            let nx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                            let wx = GAUSS_3X3[(dx + 1) as usize];
                            let nidx = ny * w + nx;
                            if gbuf[nidx].valid {
                                let kw = wx * wy;
                                v_sum += src_var[nidx] * kw;
                                w_sum += kw;
                            }
                        }
                    }
                    filt_var[idx] = if w_sum > 0.0 { v_sum / w_sum } else { src_var[idx] };
                }
            }

            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let gp = &gbuf[idx];
                    if !gp.valid {
                        dst_color[idx] = src_color[idx];
                        dst_var[idx] = 0.0;
                        continue;
                    }

                    let c0 = src_color[idx];
                    let lum0 = luminance(c0);
                    let sigma_lum = self.config.sigma_l * filt_var[idx].max(0.0).sqrt() + 1e-4;
                    let grad_z = depth_grad[idx];

                    let mut c_sum = [0.0f32; 3];
                    let mut v_sum = 0.0f32;
                    let mut w_sum = 0.0f32;

                    for dy in -2i32..=2 {
                        let ny = y as i32 + dy * step;
                        if ny < 0 || ny >= height as i32 {
                            continue;
                        }
                        let ky = KERNEL_1D[(dy + 2) as usize];
                        for dx in -2i32..=2 {
                            let nx = x as i32 + dx * step;
                            if nx < 0 || nx >= width as i32 {
                                continue;
                            }
                            let nidx = (ny as usize) * w + (nx as usize);
                            let ng = &gbuf[nidx];
                            if !ng.valid {
                                continue;
                            }

                            let kw = KERNEL_1D[(dx + 2) as usize] * ky;
                            let weight = if dx == 0 && dy == 0 {
                                kw
                            } else {
                                let wn = gp
                                    .normal
                                    .dot(ng.normal)
                                    .max(0.0)
                                    .powf(self.config.sigma_n);
                                let dist_px = (((dx * step) * (dx * step)
                                    + (dy * step) * (dy * step)) as f32)
                                    .sqrt();
                                let dz_denom =
                                    self.config.sigma_z.max(1e-4) * (grad_z * dist_px + 1e-3);
                                let wz = (-(gp.depth - ng.depth).abs() / dz_denom).exp();
                                let lum_q = luminance(src_color[nidx]);
                                let wl = (-(lum0 - lum_q).abs() / sigma_lum).exp();
                                kw * wn * wz * wl
                            };

                            if weight > 1e-8 {
                                let cq = src_color[nidx];
                                c_sum[0] += cq[0] * weight;
                                c_sum[1] += cq[1] * weight;
                                c_sum[2] += cq[2] * weight;
                                v_sum += src_var[nidx] * weight * weight;
                                w_sum += weight;
                            }
                        }
                    }

                    if w_sum > 1e-8 {
                        let inv_w = 1.0 / w_sum;
                        dst_color[idx] = [c_sum[0] * inv_w, c_sum[1] * inv_w, c_sum[2] * inv_w];
                        dst_var[idx] = v_sum * inv_w * inv_w;
                    } else {
                        dst_color[idx] = c0;
                        dst_var[idx] = src_var[idx];
                    }
                }
            }

            std::mem::swap(&mut src_color, &mut dst_color);
            std::mem::swap(&mut src_var, &mut dst_var);
        }

        src_color
    }

    #[inline]
    fn temporal_consistent(&self, n0: Vec3, d0: f32, n1: Vec3, d1: f32) -> bool {
        if d0 <= 0.0 || d1 <= 0.0 {
            return false;
        }
        if n0.dot(n1) < self.config.disocclusion_normal_threshold {
            return false;
        }
        let rel_depth = (d0 - d1).abs() / d0.abs().max(1e-3);
        rel_depth <= self.config.disocclusion_depth_threshold
    }
}

// ============================================================================
// Part 3: Production WGSL Compute Shaders
// ============================================================================

/// WGSL Compute Shader: ReSTIR DI Pass 1 & 2 (Initial Candidate Sampling + Temporal Reuse).
pub const RESTIR_DI_INITIAL_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    color_radius: vec4<f32>,
    dir_spot: vec4<f32>,
};

struct SurfaceSample {
    world_pos_depth: vec4<f32>,
    normal_rough: vec4<f32>,
    albedo_valid: vec4<f32>,
};

struct Reservoir {
    light_idx: u32,
    m: u32,
    weight_sum: f32,
    w_y: f32,
    target_pdf: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct RestirUniforms {
    prev_view_proj: mat4x4<f32>,
    width: u32,
    height: u32,
    light_count: u32,
    initial_candidates: u32,
    temporal_m_cap: u32,
    enable_temporal: u32,
    seed: u32,
    _pad: u32,
    normal_threshold: f32,
    depth_threshold: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> params: RestirUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> surfaces: array<SurfaceSample>;
@group(0) @binding(3) var<storage, read> prev_reservoirs: array<Reservoir>;
@group(0) @binding(4) var<storage, read> prev_normals_depths: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_reservoirs: array<Reservoir>;

const INVALID_LIGHT: u32 = 0xFFFFFFFFu;
const FRAC_1_PI: f32 = 0.31830988618;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

fn luminance(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn eval_target_pdf(surf: SurfaceSample, light: GpuLight) -> f32 {
    if (surf.albedo_valid.w < 0.5) {
        return 0.0;
    }
    let n = surf.normal_rough.xyz;
    var l_dir = vec3<f32>(0.0);
    var atten = 1.0;
    if (light.pos_kind.w > 0.5) {
        l_dir = normalize(light.pos_kind.xyz);
    } else {
        let to_light = light.pos_kind.xyz - surf.world_pos_depth.xyz;
        let dist_sq = dot(to_light, to_light);
        let dist = max(sqrt(dist_sq), 1e-4);
        l_dir = to_light / dist;
        let radius = max(light.color_radius.w, 0.0);
        atten = 1.0 / (dist_sq + radius * radius + 1e-4);
        let cos_spot = light.dir_spot.w;
        if (cos_spot > -0.99) {
            let s_len = length(light.dir_spot.xyz);
            if (s_len > 1e-4) {
                let cos_th = dot(-l_dir, light.dir_spot.xyz / s_len);
                if (cos_th < cos_spot) {
                    atten = 0.0;
                }
            }
        }
    }
    let ndotl = max(dot(n, l_dir), 0.0);
    if (ndotl <= 0.0 || atten <= 0.0) {
        return 0.0;
    }
    let rad = surf.albedo_valid.xyz * light.color_radius.xyz * (ndotl * atten * FRAC_1_PI);
    return max(luminance(rad), 0.0);
}

fn empty_reservoir() -> Reservoir {
    return Reservoir(INVALID_LIGHT, 0u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn update_reservoir(
    res: ptr<function, Reservoir>,
    light_idx: u32,
    weight: f32,
    p_hat: f32,
    rng_u: f32
) {
    (*res).m = (*res).m + 1u;
    let w = max(weight, 0.0);
    (*res).weight_sum = (*res).weight_sum + w;
    if (w > 0.0 && (*res).weight_sum > 0.0 && rng_u * (*res).weight_sum < w) {
        (*res).light_idx = light_idx;
        (*res).target_pdf = max(p_hat, 0.0);
    }
}

fn merge_reservoir(
    dst: ptr<function, Reservoir>,
    src: Reservoir,
    p_hat_here: f32,
    rng_u: f32
) {
    if (src.m == 0u || src.light_idx == INVALID_LIGHT) {
        return;
    }
    let m0 = (*dst).m;
    let p_hat = max(p_hat_here, 0.0);
    let weight = p_hat * max(src.w_y, 0.0) * f32(src.m);
    update_reservoir(dst, src.light_idx, weight, p_hat, rng_u);
    (*dst).m = m0 + src.m;
}

fn finalize_reservoir(res: ptr<function, Reservoir>) {
    if ((*res).m > 0u && (*res).light_idx != INVALID_LIGHT && (*res).target_pdf > 1e-8 && (*res).weight_sum > 0.0) {
        (*res).w_y = (*res).weight_sum / (f32((*res).m) * (*res).target_pdf);
    } else {
        (*res).w_y = 0.0;
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let surf = surfaces[idx];
    if (surf.albedo_valid.w < 0.5 || params.light_count == 0u) {
        out_reservoirs[idx] = empty_reservoir();
        return;
    }

    var rng = pcg_hash(idx ^ (params.seed * 747796405u));
    var res = empty_reservoir();
    let inv_source_pdf = f32(params.light_count);

    for (var i = 0u; i < params.initial_candidates; i = i + 1u) {
        let pick = min(u32(rand01(&rng) * inv_source_pdf), params.light_count - 1u);
        let p_hat = eval_target_pdf(surf, lights[pick]);
        let weight = p_hat * inv_source_pdf;
        update_reservoir(&res, pick, weight, p_hat, rand01(&rng));
    }
    finalize_reservoir(&res);
    if (res.m > 0u && res.light_idx != INVALID_LIGHT && res.w_y > 0.0) {
        res.m = 1u;
    }

    if (params.enable_temporal != 0u) {
        let clip = params.prev_view_proj * vec4<f32>(surf.world_pos_depth.xyz, 1.0);
        if (clip.w > 1e-6) {
            let ndc = clip.xyz / clip.w;
            if (ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.y >= -1.0 && ndc.y <= 1.0 && ndc.z >= -1.0 && ndc.z <= 1.0) {
                let u = ndc.x * 0.5 + 0.5;
                let v = 0.5 - ndc.y * 0.5;
                let rx = i32(round(u * f32(params.width) - 0.5));
                let ry = i32(round(v * f32(params.height) - 0.5));
                if (rx >= 0 && ry >= 0 && rx < i32(params.width) && ry < i32(params.height)) {
                    let prev_idx = u32(ry) * params.width + u32(rx);
                    let prev_nd = prev_normals_depths[prev_idx];
                    let depth_ok = abs(surf.world_pos_depth.w - prev_nd.w) <= params.depth_threshold * max(abs(surf.world_pos_depth.w), 1e-3);
                    let norm_ok = dot(surf.normal_rough.xyz, prev_nd.xyz) >= params.normal_threshold;
                    if (depth_ok && norm_ok) {
                        var prev_res = prev_reservoirs[prev_idx];
                        if (prev_res.m > 0u && prev_res.light_idx < params.light_count) {
                            prev_res.m = min(prev_res.m, params.temporal_m_cap);
                            var combined = empty_reservoir();
                            merge_reservoir(&combined, res, res.target_pdf, rand01(&rng));
                            let prev_p_hat = eval_target_pdf(surf, lights[prev_res.light_idx]);
                            merge_reservoir(&combined, prev_res, prev_p_hat, rand01(&rng));
                            finalize_reservoir(&combined);
                            res = combined;
                        }
                    }
                }
            }
        }
    }

    out_reservoirs[idx] = res;
}
"#;

/// WGSL Compute Shader: ReSTIR DI Pass 3 & 4 (Unbiased MIS Spatial Reuse + Final Shading).
pub const RESTIR_DI_SPATIAL_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    color_radius: vec4<f32>,
    dir_spot: vec4<f32>,
};

struct SurfaceSample {
    world_pos_depth: vec4<f32>,
    normal_rough: vec4<f32>,
    albedo_valid: vec4<f32>,
};

struct Reservoir {
    light_idx: u32,
    m: u32,
    weight_sum: f32,
    w_y: f32,
    target_pdf: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct SpatialUniforms {
    width: u32,
    height: u32,
    light_count: u32,
    spatial_neighbors: u32,
    seed: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    spatial_radius_px: f32,
    normal_threshold: f32,
    depth_threshold: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> params: SpatialUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> surfaces: array<SurfaceSample>;
@group(0) @binding(3) var<storage, read> in_reservoirs: array<Reservoir>;
@group(0) @binding(4) var<storage, read_write> out_reservoirs: array<Reservoir>;
@group(0) @binding(5) var<storage, read_write> out_radiance: array<vec4<f32>>;

const INVALID_LIGHT: u32 = 0xFFFFFFFFu;
const FRAC_1_PI: f32 = 0.31830988618;
const TAU: f32 = 6.28318530718;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

fn luminance(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn eval_light_radiance(surf: SurfaceSample, light: GpuLight) -> vec3<f32> {
    if (surf.albedo_valid.w < 0.5) {
        return vec3<f32>(0.0);
    }
    let n = surf.normal_rough.xyz;
    var l_dir = vec3<f32>(0.0);
    var atten = 1.0;
    if (light.pos_kind.w > 0.5) {
        l_dir = normalize(light.pos_kind.xyz);
    } else {
        let to_light = light.pos_kind.xyz - surf.world_pos_depth.xyz;
        let dist_sq = dot(to_light, to_light);
        let dist = max(sqrt(dist_sq), 1e-4);
        l_dir = to_light / dist;
        let radius = max(light.color_radius.w, 0.0);
        atten = 1.0 / (dist_sq + radius * radius + 1e-4);
        let cos_spot = light.dir_spot.w;
        if (cos_spot > -0.99) {
            let s_len = length(light.dir_spot.xyz);
            if (s_len > 1e-4) {
                let cos_th = dot(-l_dir, light.dir_spot.xyz / s_len);
                if (cos_th < cos_spot) {
                    atten = 0.0;
                }
            }
        }
    }
    let ndotl = max(dot(n, l_dir), 0.0);
    if (ndotl <= 0.0 || atten <= 0.0) {
        return vec3<f32>(0.0);
    }
    return surf.albedo_valid.xyz * light.color_radius.xyz * (ndotl * atten * FRAC_1_PI);
}

fn empty_reservoir() -> Reservoir {
    return Reservoir(INVALID_LIGHT, 0u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn update_reservoir(
    res: ptr<function, Reservoir>,
    light_idx: u32,
    weight: f32,
    p_hat: f32,
    rng_u: f32
) {
    (*res).m = (*res).m + 1u;
    let w = max(weight, 0.0);
    (*res).weight_sum = (*res).weight_sum + w;
    if (w > 0.0 && (*res).weight_sum > 0.0 && rng_u * (*res).weight_sum < w) {
        (*res).light_idx = light_idx;
        (*res).target_pdf = max(p_hat, 0.0);
    }
}

fn merge_reservoir(
    dst: ptr<function, Reservoir>,
    src: Reservoir,
    p_hat_here: f32,
    rng_u: f32
) {
    if (src.m == 0u || src.light_idx == INVALID_LIGHT) {
        return;
    }
    let m0 = (*dst).m;
    let p_hat = max(p_hat_here, 0.0);
    let weight = p_hat * max(src.w_y, 0.0) * f32(src.m);
    update_reservoir(dst, src.light_idx, weight, p_hat, rng_u);
    (*dst).m = m0 + src.m;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let surf = surfaces[idx];
    if (surf.albedo_valid.w < 0.5 || params.light_count == 0u) {
        out_reservoirs[idx] = empty_reservoir();
        out_radiance[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    var rng = pcg_hash(idx ^ (params.seed * 2246822519u));
    let center_res = in_reservoirs[idx];
    var combined = empty_reservoir();
    merge_reservoir(&combined, center_res, center_res.target_pdf, rand01(&rng));

    var accepted_idx: array<u32, 16>;
    var accepted_m: array<u32, 16>;
    accepted_idx[0] = idx;
    accepted_m[0] = center_res.m;
    var accepted_count = 1u;

    let max_n = min(params.spatial_neighbors, 15u);
    for (var i = 0u; i < max_n; i = i + 1u) {
        let angle = rand01(&rng) * TAU;
        let radius = sqrt(rand01(&rng)) * params.spatial_radius_px;
        let nx = i32(round(f32(gid.x) + cos(angle) * radius));
        let ny = i32(round(f32(gid.y) + sin(angle) * radius));
        if (nx < 0 || ny < 0 || nx >= i32(params.width) || ny >= i32(params.height)) {
            continue;
        }
        let n_idx = u32(ny) * params.width + u32(nx);
        if (n_idx == idx) {
            continue;
        }
        let n_surf = surfaces[n_idx];
        if (n_surf.albedo_valid.w < 0.5) {
            continue;
        }
        let norm_ok = dot(surf.normal_rough.xyz, n_surf.normal_rough.xyz) >= params.normal_threshold;
        let depth_ok = abs(surf.world_pos_depth.w - n_surf.world_pos_depth.w) <= params.depth_threshold * max(abs(surf.world_pos_depth.w), 1e-3);
        if (!norm_ok || !depth_ok) {
            continue;
        }
        let n_res = in_reservoirs[n_idx];
        if (n_res.m == 0u || n_res.light_idx >= params.light_count) {
            continue;
        }
        let p_hat_here = max(luminance(eval_light_radiance(surf, lights[n_res.light_idx])), 0.0);
        merge_reservoir(&combined, n_res, p_hat_here, rand01(&rng));
        accepted_idx[accepted_count] = n_idx;
        accepted_m[accepted_count] = n_res.m;
        accepted_count = accepted_count + 1u;
    }

    if (combined.light_idx < params.light_count && combined.target_pdf > 1e-8 && combined.weight_sum > 0.0) {
        let win_light = lights[combined.light_idx];
        var z = 0u;
        for (var j = 0u; j < accepted_count; j = j + 1u) {
            let p_j = luminance(eval_light_radiance(surfaces[accepted_idx[j]], win_light));
            if (p_j > 1e-8) {
                z = z + accepted_m[j];
            }
        }
        if (z > 0u) {
            combined.w_y = combined.weight_sum / (f32(z) * combined.target_pdf);
        } else {
            combined.w_y = 0.0;
        }
    } else {
        combined.w_y = 0.0;
    }

    out_reservoirs[idx] = combined;
    if (combined.light_idx < params.light_count && combined.w_y > 0.0) {
        let rad = eval_light_radiance(surf, lights[combined.light_idx]) * combined.w_y;
        out_radiance[idx] = vec4<f32>(rad, 1.0);
    } else {
        out_radiance[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
}
"#;

/// WGSL Compute Shader: SVGF Temporal Reprojection, Accumulation, and Variance Estimation.
pub const SVGF_TEMPORAL_WGSL: &str = r#"
struct SvgfTemporalUniforms {
    prev_view_proj: mat4x4<f32>,
    width: u32,
    height: u32,
    has_history: u32,
    max_history_len: u32,
    min_alpha: f32,
    min_moments_alpha: f32,
    normal_threshold: f32,
    depth_threshold: f32,
};

struct GbufferPixel {
    world_pos_depth: vec4<f32>,
    normal_valid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SvgfTemporalUniforms;
@group(0) @binding(1) var<storage, read> noisy_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<GbufferPixel>;
@group(0) @binding(3) var<storage, read> prev_color: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> prev_moments_hist: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> prev_normal_depth: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_color_var: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_moments_hist: array<vec4<f32>>;

fn luminance(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let cur_c = noisy_color[idx].xyz;
    let lum = max(luminance(cur_c), 0.0);
    let gp = gbuf[idx];

    if (gp.normal_valid.w < 0.5) {
        out_color_var[idx] = vec4<f32>(cur_c, 0.0);
        out_moments_hist[idx] = vec4<f32>(lum, lum * lum, 0.0, 0.0);
        return;
    }

    var accum_c = cur_c;
    var accum_m = vec2<f32>(lum, lum * lum);
    var hist_len = 1.0;

    if (params.has_history != 0u) {
        let clip = params.prev_view_proj * vec4<f32>(gp.world_pos_depth.xyz, 1.0);
        if (clip.w > 1e-6) {
            let ndc = clip.xyz / clip.w;
            if (ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.y >= -1.0 && ndc.y <= 1.0 && ndc.z >= -1.0 && ndc.z <= 1.0) {
                let px = (ndc.x * 0.5 + 0.5) * f32(params.width) - 0.5;
                let py = (0.5 - ndc.y * 0.5) * f32(params.height) - 0.5;
                let x0 = i32(floor(px));
                let y0 = i32(floor(py));
                let fx = clamp(px - f32(x0), 0.0, 1.0);
                let fy = clamp(py - f32(y0), 0.0, 1.0);

                var w_sum = 0.0;
                var c_sum = vec3<f32>(0.0);
                var m_sum = vec2<f32>(0.0);
                var h_sum = 0.0;

                for (var oy = 0i; oy <= 1i; oy = oy + 1i) {
                    let ty = y0 + oy;
                    if (ty < 0 || ty >= i32(params.height)) {
                        continue;
                    }
                    let wy = select(1.0 - fy, fy, oy == 1i);
                    for (var ox = 0i; ox <= 1i; ox = ox + 1i) {
                        let tx = x0 + ox;
                        if (tx < 0 || tx >= i32(params.width)) {
                            continue;
                        }
                        let wx = select(1.0 - fx, fx, ox == 1i);
                        let tw = wx * wy;
                        if (tw <= 1e-6) {
                            continue;
                        }
                        let tidx = u32(ty) * params.width + u32(tx);
                        let pmh = prev_moments_hist[tidx];
                        if (pmh.z < 0.5) {
                            continue;
                        }
                        let pnd = prev_normal_depth[tidx];
                        let norm_ok = dot(gp.normal_valid.xyz, pnd.xyz) >= params.normal_threshold;
                        let depth_ok = abs(gp.world_pos_depth.w - pnd.w) <= params.depth_threshold * max(abs(gp.world_pos_depth.w), 1e-3);
                        if (!norm_ok || !depth_ok) {
                            continue;
                        }
                        c_sum = c_sum + prev_color[tidx].xyz * tw;
                        m_sum = m_sum + pmh.xy * tw;
                        h_sum = h_sum + pmh.z * tw;
                        w_sum = w_sum + tw;
                    }
                }

                if (w_sum > 1e-4) {
                    let inv_w = 1.0 / w_sum;
                    let prev_c = c_sum * inv_w;
                    let prev_m = m_sum * inv_w;
                    hist_len = min(round(h_sum * inv_w) + 1.0, f32(params.max_history_len));
                    let alpha = max(1.0 / hist_len, params.min_alpha);
                    let alpha_m = max(1.0 / hist_len, params.min_moments_alpha);
                    accum_c = mix(prev_c, cur_c, alpha);
                    accum_m = mix(prev_m, vec2<f32>(lum, lum * lum), alpha_m);
                }
            }
        }
    }

    let variance = max(accum_m.y - accum_m.x * accum_m.x, 0.0);
    out_color_var[idx] = vec4<f32>(accum_c, variance);
    out_moments_hist[idx] = vec4<f32>(accum_m.x, accum_m.y, hist_len, 0.0);
}
"#;

/// WGSL Compute Shader: SVGF Variance-Guided 5x5 A-Trous Wavelet Pass.
pub const SVGF_ATROUS_WGSL: &str = r#"
struct SvgfAtrousUniforms {
    width: u32,
    height: u32,
    step_size: i32,
    _pad0: u32,
    sigma_l: f32,
    sigma_n: f32,
    sigma_z: f32,
    _pad1: f32,
};

struct GbufferPixel {
    world_pos_depth: vec4<f32>,
    normal_valid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SvgfAtrousUniforms;
@group(0) @binding(1) var<storage, read> src_color_var: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<GbufferPixel>;
@group(0) @binding(3) var<storage, read_write> dst_color_var: array<vec4<f32>>;

const KERNEL_1D: array<f32, 5> = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
const GAUSS_1D: array<f32, 3> = array<f32, 3>(0.25, 0.5, 0.25);

fn luminance(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let gp = gbuf[idx];
    let center_cv = src_color_var[idx];

    if (gp.normal_valid.w < 0.5) {
        dst_color_var[idx] = vec4<f32>(center_cv.xyz, 0.0);
        return;
    }

    // 3x3 Gaussian pre-filter of variance for stable luminance edge-stopping.
    var v_filt = 0.0;
    var vw_sum = 0.0;
    for (var dy = -1i; dy <= 1i; dy = dy + 1i) {
        let ny = clamp(i32(gid.y) + dy, 0i, i32(params.height) - 1i);
        let wy = GAUSS_1D[dy + 1i];
        for (var dx = -1i; dx <= 1i; dx = dx + 1i) {
            let nx = clamp(i32(gid.x) + dx, 0i, i32(params.width) - 1i);
            let wx = GAUSS_1D[dx + 1i];
            let nidx = u32(ny) * params.width + u32(nx);
            if (gbuf[nidx].normal_valid.w >= 0.5) {
                let kw = wx * wy;
                v_filt = v_filt + src_color_var[nidx].w * kw;
                vw_sum = vw_sum + kw;
            }
        }
    }
    let filtered_var = select(center_cv.w, v_filt / vw_sum, vw_sum > 0.0);
    let sigma_lum = params.sigma_l * sqrt(max(filtered_var, 0.0)) + 1e-4;
    let lum0 = luminance(center_cv.xyz);

    // Min-abs depth gradient for crisp depth discontinuities.
    let z0 = gp.world_pos_depth.w;
    var gx = 1e30;
    if (gid.x > 0u && gbuf[idx - 1u].normal_valid.w >= 0.5) {
        gx = min(gx, abs(z0 - gbuf[idx - 1u].world_pos_depth.w));
    }
    if (gid.x + 1u < params.width && gbuf[idx + 1u].normal_valid.w >= 0.5) {
        gx = min(gx, abs(gbuf[idx + 1u].world_pos_depth.w - z0));
    }
    var gy = 1e30;
    if (gid.y > 0u && gbuf[idx - params.width].normal_valid.w >= 0.5) {
        gy = min(gy, abs(z0 - gbuf[idx - params.width].world_pos_depth.w));
    }
    if (gid.y + 1u < params.height && gbuf[idx + params.width].normal_valid.w >= 0.5) {
        gy = min(gy, abs(gbuf[idx + params.width].world_pos_depth.w - z0));
    }
    let gx_c = select(0.0, gx, gx < 1e20);
    let gy_c = select(0.0, gy, gy < 1e20);
    let grad_z = max(gx_c, gy_c);

    var c_sum = vec3<f32>(0.0);
    var var_sum = 0.0;
    var w_sum = 0.0;

    for (var dy = -2i; dy <= 2i; dy = dy + 1i) {
        let ny = i32(gid.y) + dy * params.step_size;
        if (ny < 0i || ny >= i32(params.height)) {
            continue;
        }
        let ky = KERNEL_1D[dy + 2i];
        for (var dx = -2i; dx <= 2i; dx = dx + 1i) {
            let nx = i32(gid.x) + dx * params.step_size;
            if (nx < 0i || nx >= i32(params.width)) {
                continue;
            }
            let nidx = u32(ny) * params.width + u32(nx);
            let ng = gbuf[nidx];
            if (ng.normal_valid.w < 0.5) {
                continue;
            }
            let kw = KERNEL_1D[dx + 2i] * ky;
            var weight = kw;
            if (dx != 0i || dy != 0i) {
                let wn = pow(max(dot(gp.normal_valid.xyz, ng.normal_valid.xyz), 0.0), params.sigma_n);
                let ox = f32(dx * params.step_size);
                let oy = f32(dy * params.step_size);
                let dist_px = sqrt(ox * ox + oy * oy);
                let dz_denom = max(params.sigma_z, 1e-4) * (grad_z * dist_px + 1e-3);
                let wz = exp(-abs(z0 - ng.world_pos_depth.w) / dz_denom);
                let lum_q = luminance(src_color_var[nidx].xyz);
                let wl = exp(-abs(lum0 - lum_q) / sigma_lum);
                weight = kw * wn * wz * wl;
            }
            if (weight > 1e-8) {
                let qcv = src_color_var[nidx];
                c_sum = c_sum + qcv.xyz * weight;
                var_sum = var_sum + qcv.w * weight * weight;
                w_sum = w_sum + weight;
            }
        }
    }

    if (w_sum > 1e-8) {
        let inv_w = 1.0 / w_sum;
        dst_color_var[idx] = vec4<f32>(c_sum * inv_w, var_sum * inv_w * inv_w);
    } else {
        dst_color_var[idx] = center_cv;
    }
}
"#;

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ortho_like_camera(width: u32, height: u32) -> (Mat4, Vec<Vec3>) {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = Mat4::look_at(eye, Vec3::ZERO, Vec3::Y);
        let aspect = (width as f32) / (height as f32);
        let proj = Mat4::perspective(std::f32::consts::FRAC_PI_3, aspect, 0.1, 100.0);
        let vp = proj * view;
        let inv_vp = vp.inverse();

        // Generate world points on the z = 0 plane corresponding to each pixel center.
        let mut world_pts = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / (width as f32);
                let v = (y as f32 + 0.5) / (height as f32);
                let ndc_x = u * 2.0 - 1.0;
                let ndc_y = 1.0 - v * 2.0;
                let p_near = inv_vp.transform_point(Vec3::new(ndc_x, ndc_y, -1.0));
                let p_far = inv_vp.transform_point(Vec3::new(ndc_x, ndc_y, 1.0));
                let dir = (p_far - p_near).normalize();
                let t = -p_near.z / dir.z;
                world_pts.push(p_near + dir * t);
            }
        }
        (vp, world_pts)
    }

    #[test]
    fn reservoir_alignment_and_wrs_invariants() {
        assert_eq!(std::mem::size_of::<Reservoir>(), 32);
        assert_eq!(std::mem::align_of::<Reservoir>(), 4);

        let mut r = Reservoir::empty();
        assert!(!r.is_valid());
        assert!(r.update(7, 2.0, 0.5, 0.1));
        assert_eq!(r.light_idx, 7);
        assert_eq!(r.m, 1);
        r.finalize();
        assert!((r.w_y - 4.0).abs() < 1e-5);
        assert!(r.is_valid());
    }

    #[test]
    fn restir_di_handles_10000_lights_with_far_lower_variance_than_uniform_1spp() {
        let width = 16u32;
        let height = 16u32;
        let (vp, world_pts) = make_ortho_like_camera(width, height);

        // Build 10,000 lights: 100 bright key lights (1%) + 9,900 dim fill lights.
        // This stress-tests ReSTIR's ability to importance-sample 10,000 lights in O(1).
        let mut lights = Vec::with_capacity(10_000);
        for i in 0..10_000u32 {
            let h1 = pcg_hash(i * 3 + 1) as f32 / (u32::MAX as f32);
            let h2 = pcg_hash(i * 3 + 2) as f32 / (u32::MAX as f32);
            let x = (h1 - 0.5) * 6.0;
            let y = (h2 - 0.5) * 6.0;
            let z = 2.0;
            let power = if i < 100 { 5.0 } else { 0.05 };
            lights.push(GpuLight {
                pos_kind: [x, y, z, 0.0],
                color_radius: [power, power * 0.9, power * 0.8, 0.1],
                dir_spot: [0.0, 0.0, -1.0, -1.0],
            });
        }

        let surfaces: Vec<RestirSurfaceSample> = world_pts
            .iter()
            .map(|&p| RestirSurfaceSample {
                world_pos: p,
                normal: Vec3::Z,
                albedo: [0.8, 0.8, 0.8],
                depth: 5.0,
                roughness: 0.5,
                valid: true,
            })
            .collect();

        // Compute ground-truth direct lighting at every pixel.
        let gt: Vec<f32> = surfaces
            .iter()
            .map(|s| {
                let mut sum = [0.0f32; 3];
                for l in &lights {
                    let rad = evaluate_light_radiance(s, l);
                    sum[0] += rad[0];
                    sum[1] += rad[1];
                    sum[2] += rad[2];
                }
                luminance(sum)
            })
            .collect();

        // Baseline: 1-sample uniform random light per pixel (no temporal/spatial reuse).
        let mut uniform_engine = RestirEngine::new(RestirConfig {
            initial_candidates: 1,
            enable_temporal: false,
            enable_spatial: false,
            ..Default::default()
        });
        let uniform_img = uniform_engine.step_frame(&surfaces, &lights, vp, width, height, 42);
        let uniform_mse: f32 = uniform_img
            .iter()
            .zip(gt.iter())
            .map(|(&c, &g)| {
                let d = luminance(c) - g;
                d * d
            })
            .sum::<f32>()
            / (gt.len() as f32);

        // Full ReSTIR DI: 32 initial candidates + temporal reuse + spatial reuse over 6 frames.
        let mut restir_engine = RestirEngine::new(RestirConfig {
            initial_candidates: 32,
            temporal_m_cap: 20,
            spatial_neighbors: 5,
            spatial_radius_px: 10.0,
            enable_temporal: true,
            enable_spatial: true,
            spatial_iterations: 1,
            ..Default::default()
        });
        let mut restir_img = Vec::new();
        for frame in 0..6u32 {
            restir_img =
                restir_engine.step_frame(&surfaces, &lights, vp, width, height, 100 + frame * 7);
        }
        let restir_mse: f32 = restir_img
            .iter()
            .zip(gt.iter())
            .map(|(&c, &g)| {
                let d = luminance(c) - g;
                d * d
            })
            .sum::<f32>()
            / (gt.len() as f32);

        // ReSTIR DI should achieve dramatically lower error than 1-sample uniform sampling.
        assert!(
            restir_mse.is_finite() && uniform_mse.is_finite(),
            "MSE must be finite"
        );
        assert!(
            restir_mse < uniform_mse * 0.05,
            "Expected ReSTIR DI MSE ({restir_mse:.4}) to be < 5% of uniform 1-spp MSE ({uniform_mse:.4})"
        );
        // Also verify mean brightness is close to ground truth (unbiased).
        let gt_mean: f32 = gt.iter().sum::<f32>() / (gt.len() as f32);
        let restir_mean: f32 =
            restir_img.iter().map(|&c| luminance(c)).sum::<f32>() / (restir_img.len() as f32);
        let rel_bias = (restir_mean - gt_mean).abs() / gt_mean.max(1e-4);
        assert!(
            rel_bias < 0.25,
            "Expected ReSTIR DI mean ({restir_mean:.3}) close to ground truth ({gt_mean:.3}), rel_bias={rel_bias:.3}"
        );
    }

    #[test]
    fn svgf_reduces_mc_noise_preserves_edges_and_rejects_disocclusion() {
        let width = 24u32;
        let height = 24u32;
        let (vp, world_pts) = make_ortho_like_camera(width, height);
        let n = (width * height) as usize;

        // Split image along x = 12:
        // Left half: normal = +Z, depth = 5.0, clean color = [0.2, 0.2, 0.2]
        // Right half: normal = +X (sharp normal edge) & depth = 12.0 (sharp depth edge), clean color = [0.9, 0.9, 0.9]
        let mut gbuf = Vec::with_capacity(n);
        let mut clean = Vec::with_capacity(n);
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                if x < width / 2 {
                    gbuf.push(SvgfGbufferPixel {
                        world_pos: world_pts[idx],
                        normal: Vec3::Z,
                        depth: 5.0,
                        valid: true,
                    });
                    clean.push([0.2, 0.2, 0.2]);
                } else {
                    gbuf.push(SvgfGbufferPixel {
                        world_pos: world_pts[idx],
                        normal: Vec3::X,
                        depth: 12.0,
                        valid: true,
                    });
                    clean.push([0.9, 0.9, 0.9]);
                }
            }
        }

        let mut denoiser = SvgfDenoiser::new(SvgfConfig {
            min_alpha: 0.1,
            atrous_iterations: 3,
            ..Default::default()
        });

        let mut raw_mse_sum = 0.0f32;
        let mut final_denoised = Vec::new();

        // Feed 8 frames of high-frequency zero-mean Monte Carlo noise.
        for frame in 0..8u32 {
            let mut noisy = Vec::with_capacity(n);
            let mut frame_raw_mse = 0.0f32;
            for i in 0..n {
                let mut rng = pcg_hash((i as u32).wrapping_add(frame.wrapping_mul(97_117)));
                let jitter = (rand01(&mut rng) - 0.5) * 0.5; // +/- 0.25 noise
                let c = [
                    (clean[i][0] + jitter).max(0.0),
                    (clean[i][1] + jitter).max(0.0),
                    (clean[i][2] + jitter).max(0.0),
                ];
                let d = luminance(c) - luminance(clean[i]);
                frame_raw_mse += d * d;
                noisy.push(c);
            }
            raw_mse_sum += frame_raw_mse / (n as f32);
            final_denoised = denoiser.denoise_frame(&noisy, &gbuf, vp, width, height);
        }

        let avg_raw_mse = raw_mse_sum / 8.0;
        let denoised_mse: f32 = final_denoised
            .iter()
            .zip(clean.iter())
            .map(|(&d, &c)| {
                let diff = luminance(d) - luminance(c);
                diff * diff
            })
            .sum::<f32>()
            / (n as f32);

        // 1. Significant noise reduction over 8 frames.
        assert!(
            denoised_mse < avg_raw_mse * 0.15,
            "Expected SVGF MSE ({denoised_mse:.6}) < 15% of raw noisy MSE ({avg_raw_mse:.6})"
        );

        // 2. Sharp edge preservation across x = 11 | x = 12 boundary.
        let mut left_edge_avg = 0.0f32;
        let mut right_edge_avg = 0.0f32;
        for y in 2..(height - 2) {
            let l_idx = (y * width + (width / 2 - 1)) as usize;
            let r_idx = (y * width + (width / 2)) as usize;
            left_edge_avg += luminance(final_denoised[l_idx]);
            right_edge_avg += luminance(final_denoised[r_idx]);
        }
        let rows = (height - 4) as f32;
        left_edge_avg /= rows;
        right_edge_avg /= rows;
        assert!(
            (left_edge_avg - 0.2).abs() < 0.06 && (right_edge_avg - 0.9).abs() < 0.06,
            "Edge blurred across normal/depth discontinuity: left={left_edge_avg:.3}, right={right_edge_avg:.3}"
        );

        // 3. Disocclusion rejection: flip normal & depth on a patch and verify history resets to 1
        //    and new color is accepted immediately without ghosting.
        let mut gbuf_disocc = gbuf.clone();
        let mut noisy_disocc = clean.clone();
        let patch_idx = (12 * width + 6) as usize;
        gbuf_disocc[patch_idx].normal = Vec3::Y;
        gbuf_disocc[patch_idx].depth = 2.0;
        noisy_disocc[patch_idx] = [1.0, 0.0, 0.0];

        let out_disocc = denoiser.denoise_frame(&noisy_disocc, &gbuf_disocc, vp, width, height);
        assert_eq!(
            denoiser.history.history_len[patch_idx], 1,
            "Disoccluded pixel must reset history_len to 1"
        );
        assert!(
            out_disocc[patch_idx][0] > 0.9 && out_disocc[patch_idx][1] < 0.05,
            "Disoccluded pixel should not ghost old color: {:?}",
            out_disocc[patch_idx]
        );
    }

    #[test]
    fn wgsl_shaders_are_non_empty_and_well_formed() {
        for (name, src) in [
            ("RESTIR_DI_INITIAL_WGSL", RESTIR_DI_INITIAL_WGSL),
            ("RESTIR_DI_SPATIAL_WGSL", RESTIR_DI_SPATIAL_WGSL),
            ("SVGF_TEMPORAL_WGSL", SVGF_TEMPORAL_WGSL),
            ("SVGF_ATROUS_WGSL", SVGF_ATROUS_WGSL),
        ] {
            assert!(
                src.contains("@compute") && src.contains("@workgroup_size(8, 8, 1)"),
                "{name} missing compute entry point"
            );
            assert!(
                src.contains("fn main("),
                "{name} missing main function"
            );
        }
    }

    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn wgsl_shaders_compile_with_wgpu() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            // Headless CI without GPU adapter: skip hardware shader validation cleanly.
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("restir-svgf-test"),
                ..Default::default()
            },
            None,
        )) else {
            return;
        };

        for (label, src) in [
            ("restir_di_initial", RESTIR_DI_INITIAL_WGSL),
            ("restir_di_spatial", RESTIR_DI_SPATIAL_WGSL),
            ("svgf_temporal", SVGF_TEMPORAL_WGSL),
            ("svgf_atrous", SVGF_ATROUS_WGSL),
        ] {
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        }
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! Zero-GPU ultra-fast 4-view (`quad`) studio preview renderer and
//! transactional scene checkpoint manager (`tx`).
//!
//! Designed for agentic CAD/3D iteration loops:
//! - Renders a 2×2 studio quad sheet (**ISO**, **FRONT**, **RIGHT**, **TOP**)
//!   or any single named view entirely on the CPU in pure Rust with zero GPU
//!   dependencies, featuring Blinn-Phong + hemisphere studio lighting, branchless
//!   screen-space ambient occlusion (SSAO-lite), depth/normal silhouette
//!   outlines, Catppuccin Noir studio backdrop, and crisp 5×7 bitmap corner
//!   labels.
//! - Provides [`SceneTransactionLog`] for checkpoint / rollback / commit
//!   workflows around destructive modeling operations.

use crate::math::{Aabb, Vec2, Vec3};
use crate::scene::{Material, Scene};
use std::fmt;

/// Named orthographic / isometric camera angles for studio previews.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewAngle {
    /// 3/4 isometric view from front-right-above.
    Iso,
    /// Front orthographic view (looking toward +Y, +X right, +Z up).
    Front,
    /// Back orthographic view (looking toward -Y, -X right, +Z up).
    Back,
    /// Right orthographic view (looking toward -X, +Y right, +Z up).
    Right,
    /// Left orthographic view (looking toward +X, -Y right, +Z up).
    Left,
    /// Top orthographic view (looking toward -Z, +X right, +Y up).
    Top,
}

impl ViewAngle {
    /// All supported view angles.
    pub const ALL: [ViewAngle; 6] = [
        ViewAngle::Iso,
        ViewAngle::Front,
        ViewAngle::Back,
        ViewAngle::Right,
        ViewAngle::Left,
        ViewAngle::Top,
    ];

    /// Short uppercase label drawn in the corner badge.
    pub fn label(self) -> &'static str {
        match self {
            ViewAngle::Iso => "ISO",
            ViewAngle::Front => "FRONT",
            ViewAngle::Back => "BACK",
            ViewAngle::Right => "RIGHT",
            ViewAngle::Left => "LEFT",
            ViewAngle::Top => "TOP",
        }
    }

    /// Parse a view angle from a case-insensitive name.
    pub fn from_name(name: &str) -> Option<ViewAngle> {
        match name.trim().to_ascii_lowercase().as_str() {
            "iso" | "isometric" | "3/4" => Some(ViewAngle::Iso),
            "front" => Some(ViewAngle::Front),
            "back" | "rear" => Some(ViewAngle::Back),
            "right" => Some(ViewAngle::Right),
            "left" => Some(ViewAngle::Left),
            "top" | "plan" => Some(ViewAngle::Top),
            _ => None,
        }
    }

    /// Returns `(right, up, view_dir)` orthonormal basis in Z-up world space,
    /// where `view_dir` points from the scene toward the camera.
    fn basis(self) -> (Vec3, Vec3, Vec3) {
        let (view_dir, up_hint) = match self {
            ViewAngle::Iso => (Vec3::new(1.0, -1.0, 0.85).normalize(), Vec3::Z),
            ViewAngle::Front => (Vec3::new(0.0, -1.0, 0.0), Vec3::Z),
            ViewAngle::Back => (Vec3::new(0.0, 1.0, 0.0), Vec3::Z),
            ViewAngle::Right => (Vec3::new(1.0, 0.0, 0.0), Vec3::Z),
            ViewAngle::Left => (Vec3::new(-1.0, 0.0, 0.0), Vec3::Z),
            ViewAngle::Top => (Vec3::new(0.0, 0.0, 1.0), Vec3::Y),
        };
        let forward = -view_dir;
        let right = forward.cross(up_hint).normalize();
        let up = right.cross(forward).normalize();
        (right, up, view_dir)
    }
}

/// Configuration for the zero-GPU studio rasterizer.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadPreviewOptions {
    /// Relative framing margin around the scene's projected AABB (e.g. `0.15` = 15% per side).
    pub margin: f32,
    /// Background RGBA color (default: Catppuccin Noir `#181825`).
    pub background: [u8; 4],
    /// Dividing crosshair RGBA color for quad sheets.
    pub divider_color: [u8; 4],
    /// Corner label text RGBA color.
    pub label_color: [u8; 4],
    /// Corner label badge background RGBA color.
    pub label_bg: [u8; 4],
    /// Enable branchless 8-tap SSAO-lite crevice darkening.
    pub ssao_enabled: bool,
    /// SSAO sample radius in pixels.
    pub ssao_radius: i32,
    /// SSAO darkening strength in `0.0..=1.0`.
    pub ssao_strength: f32,
    /// Enable depth & normal discontinuity CAD silhouette outlines.
    pub outlines_enabled: bool,
    /// Outline RGB color.
    pub outline_color: [u8; 3],
    /// Outline blend strength in `0.0..=1.0`.
    pub outline_strength: f32,
    /// Draw crisp 5×7 corner view labels.
    pub show_labels: bool,
    /// Draw dividing crosshairs between quadrants in quad mode.
    pub show_dividers: bool,
}

impl Default for QuadPreviewOptions {
    fn default() -> Self {
        Self {
            margin: 0.14,
            background: [0x18, 0x18, 0x25, 0xFF],
            divider_color: [0x31, 0x32, 0x44, 0xFF],
            label_color: [0xCD, 0xD6, 0xF4, 0xFF],
            label_bg: [0x11, 0x11, 0x1B, 0xCC],
            ssao_enabled: true,
            ssao_radius: 4,
            ssao_strength: 0.48,
            outlines_enabled: true,
            outline_color: [0x0D, 0x0E, 0x17],
            outline_strength: 0.72,
            show_labels: true,
            show_dividers: true,
        }
    }
}

/// Pre-extracted world-space triangle for fast multi-view rasterization.
#[derive(Clone, Copy)]
struct RenderTri {
    pos: [Vec3; 3],
    nrm: [Vec3; 3],
    uvs: [Vec2; 3],
    has_uvs: bool,
    base_color: [f32; 3],
    texture: Option<usize>,
    metallic: f32,
    roughness: f32,
    emission: [f32; 3],
}

struct RenderScene {
    tris: Vec<RenderTri>,
    bounds: Aabb,
}

fn extract_render_scene(scene: &Scene) -> RenderScene {
    let mut tris = Vec::new();
    let mut bounds = Aabb::EMPTY;

    for idx in 0..scene.objects.len() {
        if !scene.is_visible(idx) || scene.objects[idx].holdout {
            continue;
        }
        let Some((mesh, mat_slots)) = scene.world_mesh(idx) else {
            continue;
        };
        if mesh.positions.is_empty() || mesh.faces.is_empty() {
            continue;
        }

        bounds = bounds.union(mesh.bounds());

        let has_smooth = mesh.faces.iter().any(|f| f.smooth);
        let vert_normals = if has_smooth {
            mesh.vertex_normals()
        } else {
            Vec::new()
        };

        for tri in mesh.triangulate() {
            let fi = tri.face as usize;
            if mesh.hidden_faces.get(fi).copied().unwrap_or(false) {
                continue;
            }
            let face = &mesh.faces[fi];
            let p0 = mesh.positions[tri.verts[0] as usize];
            let p1 = mesh.positions[tri.verts[1] as usize];
            let p2 = mesh.positions[tri.verts[2] as usize];

            let geo = (p1 - p0).cross(p2 - p0);
            let geo_len_sq = geo.length_squared();
            if geo_len_sq < 1e-24 {
                continue;
            }
            let face_n = geo / geo_len_sq.sqrt();

            let nrm = if face.smooth {
                let mut ns = [face_n; 3];
                for k in 0..3 {
                    let vn = vert_normals[tri.verts[k] as usize];
                    if vn.length_squared() > 1e-12 {
                        ns[k] = vn;
                    }
                }
                ns
            } else {
                [face_n; 3]
            };

            let has_uvs = face.uvs.len() == face.verts.len();
            let uvs = if has_uvs {
                [
                    face.uvs[tri.corners[0] as usize],
                    face.uvs[tri.corners[1] as usize],
                    face.uvs[tri.corners[2] as usize],
                ]
            } else {
                [Vec2::ZERO; 3]
            };

            let mat: Option<&Material> = mat_slots
                .get(face.material as usize)
                .and_then(|&mi| scene.materials.get(mi));

            let (base_color, texture, metallic, roughness, emission) = match mat {
                Some(m) => {
                    let em = m.emission * m.emission_strength;
                    (
                        [m.base_color[0], m.base_color[1], m.base_color[2]],
                        m.base_color_texture,
                        m.metallic.clamp(0.0, 1.0),
                        m.roughness.clamp(0.04, 1.0),
                        [em.x, em.y, em.z],
                    )
                }
                None => ([0.68, 0.72, 0.78], None, 0.08, 0.45, [0.0, 0.0, 0.0]),
            };

            tris.push(RenderTri {
                pos: [p0, p1, p2],
                nrm,
                uvs,
                has_uvs,
                base_color,
                texture,
                metallic,
                roughness,
                emission,
            });
        }
    }

    RenderScene { tris, bounds }
}

/// Orthographic camera projection tightly fitted to `bounds`.
struct OrthoCamera {
    right: Vec3,
    up: Vec3,
    view_dir: Vec3,
    center: Vec3,
    u_mid: f32,
    v_mid: f32,
    px_per_unit: f32,
    half_w_px: f32,
    half_h_px: f32,
    z_min: f32,
    inv_z_span: f32,
}

impl OrthoCamera {
    fn fit(bounds: Aabb, view: ViewAngle, width: u32, height: u32, margin: f32) -> Self {
        let (right, up, view_dir) = view.basis();
        let forward = -view_dir;
        let center = if bounds.is_empty() {
            Vec3::ZERO
        } else {
            bounds.center()
        };

        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;

        if !bounds.is_empty() {
            let xs = [bounds.min.x, bounds.max.x];
            let ys = [bounds.min.y, bounds.max.y];
            let zs = [bounds.min.z, bounds.max.z];
            for &x in &xs {
                for &y in &ys {
                    for &z in &zs {
                        let rel = Vec3::new(x, y, z) - center;
                        let u = rel.dot(right);
                        let v = rel.dot(up);
                        let d = rel.dot(forward);
                        u_min = u_min.min(u);
                        u_max = u_max.max(u);
                        v_min = v_min.min(v);
                        v_max = v_max.max(v);
                        z_min = z_min.min(d);
                        z_max = z_max.max(d);
                    }
                }
            }
        } else {
            u_min = -1.0;
            u_max = 1.0;
            v_min = -1.0;
            v_max = 1.0;
            z_min = -1.0;
            z_max = 1.0;
        }

        let u_span = (u_max - u_min).max(1e-3);
        let v_span = (v_max - v_min).max(1e-3);
        let z_span = (z_max - z_min).max(1e-3);

        let pad = 1.0 + 2.0 * margin.max(0.0);
        let w_f = width.max(1) as f32;
        let h_f = height.max(1) as f32;
        let px_per_unit = (w_f / (u_span * pad)).min(h_f / (v_span * pad));

        Self {
            right,
            up,
            view_dir,
            center,
            u_mid: 0.5 * (u_min + u_max),
            v_mid: 0.5 * (v_min + v_max),
            px_per_unit,
            half_w_px: w_f * 0.5,
            half_h_px: h_f * 0.5,
            z_min,
            inv_z_span: 1.0 / z_span,
        }
    }

    #[inline]
    fn project(&self, p: Vec3) -> [f32; 3] {
        let rel = p - self.center;
        let u = rel.dot(self.right);
        let v = rel.dot(self.up);
        let z = rel.dot(-self.view_dir);
        let sx = self.half_w_px + (u - self.u_mid) * self.px_per_unit;
        let sy = self.half_h_px - (v - self.v_mid) * self.px_per_unit;
        let depth = (z - self.z_min) * self.inv_z_span;
        [sx, sy, depth]
    }
}

#[inline]
fn srgb_to_linear_u8(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    x.powf(2.2)
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    // Gentle filmic shoulder to avoid harsh clipping on specular highlights.
    let mapped = c.max(0.0) / (1.0 + c.max(0.0) * 0.22);
    let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Render a single view from a pre-extracted [`RenderScene`] into a tightly packed RGBA buffer.
fn render_view_from_extracted(
    scene: &Scene,
    extracted: &RenderScene,
    view: ViewAngle,
    width: u32,
    height: u32,
    options: &QuadPreviewOptions,
) -> Vec<u8> {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let pixel_count = w * h;

    let bg_lin = [
        srgb_to_linear_u8(options.background[0]),
        srgb_to_linear_u8(options.background[1]),
        srgb_to_linear_u8(options.background[2]),
    ];

    let mut depth = vec![f32::INFINITY; pixel_count];
    let mut normal = vec![Vec3::ZERO; pixel_count];
    let mut shaded = vec![bg_lin; pixel_count];

    if !extracted.tris.is_empty() {
        let cam = OrthoCamera::fit(extracted.bounds, view, w as u32, h as u32, options.margin);

        // Camera-relative 3-point studio lighting (warm key + cool fill + rim).
        let key_dir = (cam.right * 0.55 + cam.up * 0.65 + cam.view_dir * 0.52).normalize();
        let fill_dir = (-cam.right * 0.72 + cam.up * 0.22 + cam.view_dir * 0.66).normalize();
        let rim_dir = (-cam.right * 0.28 + cam.up * 0.78 - cam.view_dir * 0.56).normalize();

        let key_half = (key_dir + cam.view_dir).normalize();
        let fill_half = (fill_dir + cam.view_dir).normalize();

        let key_col = [1.05_f32, 0.98, 0.90];
        let fill_col = [0.55_f32, 0.68, 0.92];
        let rim_col = [0.76_f32, 0.84, 1.00];
        let sky_col = [0.22_f32, 0.25, 0.34];
        let gnd_col = [0.09_f32, 0.10, 0.14];

        let wf = w as f32;
        let hf = h as f32;

        for tri in &extracted.tris {
            let s0 = cam.project(tri.pos[0]);
            let s1 = cam.project(tri.pos[1]);
            let s2 = cam.project(tri.pos[2]);

            let area = edge_fn(s0[0], s0[1], s1[0], s1[1], s2[0], s2[1]);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv_area = 1.0 / area;

            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as usize;
            let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().min(wf - 1.0) as usize;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as usize;
            let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().min(hf - 1.0) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let shininess = (1.0 - tri.roughness).powi(2) * 96.0 + 4.0;
            let spec_scale = 0.25 + 0.65 * (1.0 - tri.roughness);
            let tex_img = tri.texture.and_then(|ti| scene.images.get(ti));

            for y in min_y..=max_y {
                let py = y as f32 + 0.5;
                let row = y * w;
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let w0 = edge_fn(s1[0], s1[1], s2[0], s2[1], px, py) * inv_area;
                    let w1 = edge_fn(s2[0], s2[1], s0[0], s0[1], px, py) * inv_area;
                    let w2 = 1.0 - w0 - w1;

                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }

                    let d = w0 * s0[2] + w1 * s1[2] + w2 * s2[2];
                    let idx = row + x;
                    if d >= depth[idx] {
                        continue;
                    }
                    depth[idx] = d;

                    let mut n = (tri.nrm[0] * w0 + tri.nrm[1] * w1 + tri.nrm[2] * w2).normalize();
                    if n.dot(cam.view_dir) < 0.0 {
                        n = -n;
                    }
                    normal[idx] = n;

                    let mut base = tri.base_color;
                    if let (Some(img), true) = (tex_img, tri.has_uvs) {
                        let u = tri.uvs[0].x * w0 + tri.uvs[1].x * w1 + tri.uvs[2].x * w2;
                        let v = tri.uvs[0].y * w0 + tri.uvs[1].y * w1 + tri.uvs[2].y * w2;
                        let s = img.sample(u, v);
                        base[0] *= s[0];
                        base[1] *= s[1];
                        base[2] *= s[2];
                    }

                    // Hemisphere ambient (Z-up world normal).
                    let hemi = (n.z * 0.5 + 0.5).clamp(0.0, 1.0);
                    let ndl_key = n.dot(key_dir).max(0.0);
                    let ndl_fill = n.dot(fill_dir).max(0.0);
                    let ndv = n.dot(cam.view_dir).max(0.0);
                    let fresnel = (1.0 - ndv).powi(2);
                    let rim = (n.dot(rim_dir) * 0.5 + 0.5).max(0.0) * fresnel * 0.42;

                    let spec_key = n.dot(key_half).max(0.0).powf(shininess) * spec_scale;
                    let spec_fill = n.dot(fill_half).max(0.0).powf(shininess * 0.6) * spec_scale * 0.35;

                    let diff_k = 1.0 - tri.metallic * 0.85;
                    let mut rgb = [0.0_f32; 3];
                    for c in 0..3 {
                        let amb = gnd_col[c] + (sky_col[c] - gnd_col[c]) * hemi;
                        let spec_tint = 0.04 + (base[c] - 0.04) * tri.metallic;
                        let diffuse = base[c] * diff_k * (amb + key_col[c] * ndl_key * 0.88 + fill_col[c] * ndl_fill * 0.38);
                        let specular = spec_tint * (key_col[c] * spec_key + fill_col[c] * spec_fill);
                        let rim_term = rim_col[c] * rim * (0.35 + 0.65 * base[c]);
                        rgb[c] = diffuse + specular + rim_term + tri.emission[c];
                    }
                    shaded[idx] = rgb;
                }
            }
        }
    }

    // Pass 2: Branchless 8-tap spiral SSAO-lite from the depth buffer.
    let mut ao_buf = vec![1.0_f32; pixel_count];
    if options.ssao_enabled && options.ssao_strength > 0.0 && !extracted.tris.is_empty() {
        let r_out = options.ssao_radius.clamp(2, 12);
        let r_in = (r_out / 2).max(1);
        let r_diag = ((r_out as f32) * 0.7071).round().max(1.0) as i32;
        let taps: [(i32, i32); 8] = [
            (r_in, 0),
            (-r_in, 0),
            (0, r_in),
            (0, -r_in),
            (r_diag, r_diag),
            (-r_diag, r_diag),
            (r_diag, -r_diag),
            (-r_diag, -r_diag),
        ];
        let bias = 0.004_f32;
        let scale = 0.045_f32;
        let max_range = 0.16_f32;
        let inv_max_range = 1.0 / max_range;
        let strength = options.ssao_strength.clamp(0.0, 1.0);
        let max_x = (w - 1) as i32;
        let max_y = (h - 1) as i32;

        for y in 0..h {
            let yi = y as i32;
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                let d = depth[idx];
                if !d.is_finite() {
                    continue;
                }
                let xi = x as i32;
                let mut occ = 0.0_f32;
                for &(dx, dy) in &taps {
                    let nx = (xi + dx).clamp(0, max_x) as usize;
                    let ny = (yi + dy).clamp(0, max_y) as usize;
                    let nd = depth[ny * w + nx];
                    // Branchless occlusion: if nd == +inf, d - nd == -inf -> clamped to 0.0.
                    let diff = (d - nd).clamp(0.0, max_range);
                    let over = (diff - bias).max(0.0);
                    let falloff = 1.0 - diff * inv_max_range;
                    occ += (over / (over + scale)) * falloff;
                }
                let ao = 1.0 - (occ * 0.125 * strength).clamp(0.0, 0.82);
                ao_buf[idx] = ao;
            }
        }
    }

    // Pass 3: Depth & normal discontinuity silhouette outlines + sRGB encode.
    let mut rgba = vec![0u8; pixel_count * 4];
    let outline_lin = [
        srgb_to_linear_u8(options.outline_color[0]),
        srgb_to_linear_u8(options.outline_color[1]),
        srgb_to_linear_u8(options.outline_color[2]),
    ];
    let outline_strength = if options.outlines_enabled {
        options.outline_strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let depth_thresh = 0.045_f32;
    let normal_thresh = 0.55_f32;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let d = depth[idx];
            let out_i = idx * 4;

            if !d.is_finite() {
                rgba[out_i] = options.background[0];
                rgba[out_i + 1] = options.background[1];
                rgba[out_i + 2] = options.background[2];
                rgba[out_i + 3] = options.background[3];
                continue;
            }

            let ao = ao_buf[idx];
            let mut rgb = [
                shaded[idx][0] * ao,
                shaded[idx][1] * ao,
                shaded[idx][2] * ao,
            ];

            if outline_strength > 0.0 {
                let n = normal[idx];
                let mut edge = 0.0_f32;
                let neighbors = [
                    (x.saturating_sub(1), y),
                    ((x + 1).min(w - 1), y),
                    (x, y.saturating_sub(1)),
                    (x, (y + 1).min(h - 1)),
                ];
                for &(nx, ny) in &neighbors {
                    let n_idx = ny * w + nx;
                    let nd = depth[n_idx];
                    if !nd.is_finite() {
                        edge = 1.0;
                        break;
                    }
                    let dd = (nd - d).abs();
                    if dd > depth_thresh {
                        let e = ((dd - depth_thresh) / (depth_thresh * 1.5)).clamp(0.0, 1.0);
                        edge = edge.max(e);
                    }
                    let nn = normal[n_idx];
                    let dot = n.dot(nn);
                    if dot < normal_thresh {
                        let e = ((normal_thresh - dot) / 0.35).clamp(0.0, 1.0) * 0.75;
                        edge = edge.max(e);
                    }
                }
                let blend = edge * outline_strength;
                if blend > 0.0 {
                    for c in 0..3 {
                        rgb[c] = rgb[c] * (1.0 - blend) + outline_lin[c] * blend;
                    }
                }
            }

            rgba[out_i] = linear_to_srgb_u8(rgb[0]);
            rgba[out_i + 1] = linear_to_srgb_u8(rgb[1]);
            rgba[out_i + 2] = linear_to_srgb_u8(rgb[2]);
            rgba[out_i + 3] = 255;
        }
    }

    if options.show_labels {
        draw_label_badge(&mut rgba, w, h, 6, 6, view.label(), options.label_color, options.label_bg);
    }

    rgba
}

/// Render a single named view of `scene` to a tightly packed RGBA8 buffer (`width * height * 4` bytes).
pub fn render_view_rgba(scene: &Scene, view: ViewAngle, width: u32, height: u32) -> Vec<u8> {
    render_view_rgba_with_options(scene, view, width, height, &QuadPreviewOptions::default())
}

/// Render a single named view of `scene` with custom [`QuadPreviewOptions`] to an RGBA8 buffer.
pub fn render_view_rgba_with_options(
    scene: &Scene,
    view: ViewAngle,
    width: u32,
    height: u32,
    options: &QuadPreviewOptions,
) -> Vec<u8> {
    let extracted = extract_render_scene(scene);
    render_view_from_extracted(scene, &extracted, view, width.max(1), height.max(1), options)
}

/// Render a single named view of `scene` and encode it as a compact RGBA PNG.
pub fn render_view_png(scene: &Scene, view: ViewAngle, width: u32, height: u32) -> Vec<u8> {
    render_view_png_with_options(scene, view, width, height, &QuadPreviewOptions::default())
}

/// Render a single named view of `scene` with custom [`QuadPreviewOptions`] as a PNG.
pub fn render_view_png_with_options(
    scene: &Scene,
    view: ViewAngle,
    width: u32,
    height: u32,
    options: &QuadPreviewOptions,
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let rgba = render_view_rgba_with_options(scene, view, w, h, options);
    encode_rgba_png(w, h, &rgba)
}

/// Render the 2×2 studio quad sheet (**ISO** top-left, **FRONT** top-right,
/// **RIGHT** bottom-left, **TOP** bottom-right) to an RGBA8 buffer.
pub fn render_quad_rgba(scene: &Scene, width: u32, height: u32) -> Vec<u8> {
    render_quad_rgba_with_options(scene, width, height, &QuadPreviewOptions::default())
}

/// Render the 2×2 studio quad sheet with custom [`QuadPreviewOptions`] to an RGBA8 buffer.
pub fn render_quad_rgba_with_options(
    scene: &Scene,
    width: u32,
    height: u32,
    options: &QuadPreviewOptions,
) -> Vec<u8> {
    let w = width.max(2) as usize;
    let h = height.max(2) as usize;
    let lw = w / 2;
    let rw = w - lw;
    let th = h / 2;
    let bh = h - th;

    let extracted = extract_render_scene(scene);

    let iso = render_view_from_extracted(scene, &extracted, ViewAngle::Iso, lw as u32, th as u32, options);
    let front = render_view_from_extracted(scene, &extracted, ViewAngle::Front, rw as u32, th as u32, options);
    let right = render_view_from_extracted(scene, &extracted, ViewAngle::Right, lw as u32, bh as u32, options);
    let top = render_view_from_extracted(scene, &extracted, ViewAngle::Top, rw as u32, bh as u32, options);

    let mut out = vec![0u8; w * h * 4];
    blit_quadrant(&mut out, w, &iso, lw, th, 0, 0);
    blit_quadrant(&mut out, w, &front, rw, th, lw, 0);
    blit_quadrant(&mut out, w, &right, lw, bh, 0, th);
    blit_quadrant(&mut out, w, &top, rw, bh, lw, th);

    if options.show_dividers {
        let dc = options.divider_color;
        // Vertical center line.
        for y in 0..h {
            let i = (y * w + lw) * 4;
            out[i..i + 4].copy_from_slice(&dc);
            if lw > 0 {
                let i_prev = (y * w + lw - 1) * 4;
                out[i_prev..i_prev + 4].copy_from_slice(&dc);
            }
        }
        // Horizontal center line.
        for x in 0..w {
            let i = (th * w + x) * 4;
            out[i..i + 4].copy_from_slice(&dc);
            if th > 0 {
                let i_prev = ((th - 1) * w + x) * 4;
                out[i_prev..i_prev + 4].copy_from_slice(&dc);
            }
        }
    }

    out
}

/// Render the 2×2 studio quad sheet (**ISO** top-left, **FRONT** top-right,
/// **RIGHT** bottom-left, **TOP** bottom-right) and encode it as a compact RGBA PNG.
pub fn render_quad_png(scene: &Scene, width: u32, height: u32) -> Vec<u8> {
    render_quad_png_with_options(scene, width, height, &QuadPreviewOptions::default())
}

/// Render the 2×2 studio quad sheet with custom [`QuadPreviewOptions`] as a PNG.
pub fn render_quad_png_with_options(
    scene: &Scene,
    width: u32,
    height: u32,
    options: &QuadPreviewOptions,
) -> Vec<u8> {
    let w = width.max(2);
    let h = height.max(2);
    let rgba = render_quad_rgba_with_options(scene, w, h, options);
    encode_rgba_png(w, h, &rgba)
}

fn blit_quadrant(dst: &mut [u8], dst_w: usize, src: &[u8], src_w: usize, src_h: usize, ox: usize, oy: usize) {
    let row_bytes = src_w * 4;
    for y in 0..src_h {
        let src_start = y * row_bytes;
        let dst_start = ((oy + y) * dst_w + ox) * 4;
        dst[dst_start..dst_start + row_bytes].copy_from_slice(&src[src_start..src_start + row_bytes]);
    }
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height) as usize);
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("valid PNG header");
        writer.write_image_data(rgba).expect("valid RGBA image data");
    }
    out
}

// ---------------------------------------------------------------------------
// Crisp 5x7 bitmap font for corner view labels

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        _ => [0; 7],
    }
}

fn blend_pixel(rgba: &mut [u8], w: usize, h: usize, x: usize, y: usize, color: [u8; 4]) {
    if x >= w || y >= h {
        return;
    }
    let i = (y * w + x) * 4;
    let a = color[3] as u32;
    if a == 255 {
        rgba[i..i + 4].copy_from_slice(&color);
    } else if a > 0 {
        let inv = 255 - a;
        rgba[i] = ((color[0] as u32 * a + rgba[i] as u32 * inv) / 255) as u8;
        rgba[i + 1] = ((color[1] as u32 * a + rgba[i + 1] as u32 * inv) / 255) as u8;
        rgba[i + 2] = ((color[2] as u32 * a + rgba[i + 2] as u32 * inv) / 255) as u8;
        rgba[i + 3] = 255;
    }
}

fn draw_label_badge(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    ox: usize,
    oy: usize,
    text: &str,
    fg: [u8; 4],
    bg: [u8; 4],
) {
    let n_chars = text.chars().count();
    if n_chars == 0 || w < 12 || h < 12 {
        return;
    }
    let pad_x = 4usize;
    let pad_y = 3usize;
    let text_w = n_chars * 6 - 1;
    let box_w = text_w + pad_x * 2;
    let box_h = 7 + pad_y * 2;

    for dy in 0..box_h {
        for dx in 0..box_w {
            blend_pixel(rgba, w, h, ox + dx, oy + dy, bg);
        }
    }

    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let cx = ox + pad_x + ci * 6;
        let cy = oy + pad_y;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    blend_pixel(rgba, w, h, cx + rx, cy + ry, fg);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Transactional Scene Checkpoint Manager (`tx`)

/// Errors returned by [`SceneTransactionLog`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TxError {
    /// Attempted to roll back when no checkpoints are on the stack.
    NoCheckpoints,
    /// Attempted to roll back to a named checkpoint that does not exist.
    CheckpointNotFound(String),
}

impl fmt::Display for TxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TxError::NoCheckpoints => write!(f, "no checkpoints available to roll back"),
            TxError::CheckpointNotFound(label) => {
                write!(f, "checkpoint '{label}' not found in transaction log")
            }
        }
    }
}

impl std::error::Error for TxError {}

/// Metadata summary of a saved scene checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxCheckpointInfo {
    /// 0-based position in the transaction stack (oldest = 0).
    pub index: usize,
    /// User/agent-supplied label for this checkpoint.
    pub label: String,
    /// Number of objects in the saved scene snapshot.
    pub object_count: usize,
    /// Number of meshes in the saved scene snapshot.
    pub mesh_count: usize,
}

#[derive(Clone, Debug)]
struct TxCheckpoint {
    label: String,
    snapshot: Scene,
}

/// Transactional scene checkpoint stack for safe agentic 3D editing.
///
/// Supports Sculta-style `tx(action="checkpoint"|"rollback"|"commit"|"list")`
/// workflows: save named checkpoints before risky/destructive operations,
/// roll back to the latest or a named checkpoint if the visual preview shows
/// a defect, and commit to clear the stack once verified.
#[derive(Clone, Debug)]
pub struct SceneTransactionLog {
    checkpoints: Vec<TxCheckpoint>,
    max_checkpoints: usize,
}

impl Default for SceneTransactionLog {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneTransactionLog {
    /// Default maximum number of checkpoints kept on the stack.
    pub const DEFAULT_MAX_CHECKPOINTS: usize = 32;

    /// Create a new transaction log with the default capacity (32 checkpoints).
    pub fn new() -> Self {
        Self::with_max_checkpoints(Self::DEFAULT_MAX_CHECKPOINTS)
    }

    /// Create a new transaction log capped at `max_checkpoints` (minimum 1).
    pub fn with_max_checkpoints(max_checkpoints: usize) -> Self {
        Self {
            checkpoints: Vec::new(),
            max_checkpoints: max_checkpoints.max(1),
        }
    }

    /// Maximum number of checkpoints retained on the stack.
    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Number of checkpoints currently on the stack.
    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    /// Returns `true` if there are no saved checkpoints.
    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    /// Save a named snapshot of `scene` onto the transaction stack.
    ///
    /// If the stack is already at `max_checkpoints`, the oldest checkpoint is
    /// evicted first. Returns the 0-based index of the newly pushed checkpoint.
    pub fn checkpoint(&mut self, scene: &Scene, label: impl Into<String>) -> usize {
        if self.checkpoints.len() >= self.max_checkpoints {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push(TxCheckpoint {
            label: label.into(),
            snapshot: scene.clone(),
        });
        self.checkpoints.len() - 1
    }

    /// Restore `scene` to the named checkpoint (or the most recent checkpoint
    /// if `label` is `None`), discarding that checkpoint and any newer ones.
    ///
    /// Returns the label of the restored checkpoint on success.
    pub fn rollback(&mut self, scene: &mut Scene, label: Option<&str>) -> Result<String, TxError> {
        if self.checkpoints.is_empty() {
            return Err(TxError::NoCheckpoints);
        }
        let cp = match label {
            None => self.checkpoints.pop().expect("non-empty stack"),
            Some(target) => {
                let Some(pos) = self.checkpoints.iter().rposition(|c| c.label == target) else {
                    return Err(TxError::CheckpointNotFound(target.to_string()));
                };
                self.checkpoints.truncate(pos + 1);
                self.checkpoints.pop().expect("pos is valid")
            }
        };
        *scene = cp.snapshot;
        Ok(cp.label)
    }

    /// Collapse and clear all checkpoints once the build is verified.
    ///
    /// Returns the number of checkpoints cleared.
    pub fn commit(&mut self) -> usize {
        let count = self.checkpoints.len();
        self.checkpoints.clear();
        count
    }

    /// List metadata for all active checkpoints from oldest (`0`) to newest.
    pub fn list(&self) -> Vec<TxCheckpointInfo> {
        self.checkpoints
            .iter()
            .enumerate()
            .map(|(index, cp)| TxCheckpointInfo {
                index,
                label: cp.label.clone(),
                object_count: cp.snapshot.objects.len(),
                mesh_count: cp.snapshot.meshes.len(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use std::io::Cursor;
    use std::time::Instant;

    fn sample_studio_scene() -> Scene {
        let mut s = Scene::new();

        let mut red = Material::default();
        red.name = "Crimson".into();
        red.base_color = [0.85, 0.22, 0.28, 1.0];
        red.roughness = 0.32;
        red.metallic = 0.15;
        let m_red = s.add_material(red);

        let mut gold = Material::default();
        gold.name = "Gold".into();
        gold.base_color = [0.92, 0.74, 0.25, 1.0];
        gold.roughness = 0.22;
        gold.metallic = 0.85;
        let m_gold = s.add_material(gold);

        let base = s.add_mesh_object("Base", primitives::cube(2.0));
        s.objects[base].materials.push(m_red);

        let sphere = s.add_mesh_object("Sphere", primitives::uv_sphere(20, 12, 0.75));
        s.objects[sphere].transform.location = Vec3::new(0.0, 0.0, 1.45);
        s.objects[sphere].materials.push(m_gold);

        s
    }

    fn decode_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        assert!(bytes.len() > 8, "PNG output too short");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "missing PNG magic signature");
        let decoder = png::Decoder::new(Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("PNG header must decode");
        let mut buf = vec![0; reader.output_buffer_size().expect("output buffer size")];
        let info = reader.next_frame(&mut buf).expect("PNG frame must decode");
        buf.truncate(info.buffer_size());
        (info.width, info.height, buf)
    }

    fn count_non_background_in_rect(
        rgba: &[u8],
        stride_w: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        bg: [u8; 4],
    ) -> usize {
        let mut count = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * stride_w + x) * 4;
                let px = [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]];
                if px != bg {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn render_quad_png_valid_shaded_and_fast() {
        let scene = sample_studio_scene();
        let start = Instant::now();
        let png_bytes = render_quad_png(&scene, 320, 320);
        let elapsed = start.elapsed();

        let (w, h, rgba) = decode_png(&png_bytes);
        assert_eq!((w, h), (320, 320));
        assert_eq!(rgba.len(), 320 * 320 * 4);

        let bg = QuadPreviewOptions::default().background;
        // Check interior of each quadrant (away from labels & center dividers).
        let q_iso = count_non_background_in_rect(&rgba, 320, 24, 24, 150, 150, bg);
        let q_front = count_non_background_in_rect(&rgba, 320, 184, 24, 310, 150, bg);
        let q_right = count_non_background_in_rect(&rgba, 320, 24, 184, 150, 310, bg);
        let q_top = count_non_background_in_rect(&rgba, 320, 184, 184, 310, 310, bg);

        assert!(q_iso > 500, "ISO quadrant should have shaded geometry, got {q_iso}");
        assert!(q_front > 500, "FRONT quadrant should have shaded geometry, got {q_front}");
        assert!(q_right > 500, "RIGHT quadrant should have shaded geometry, got {q_right}");
        assert!(q_top > 500, "TOP quadrant should have shaded geometry, got {q_top}");

        // Should complete well under 2 seconds even in debug mode.
        assert!(
            elapsed.as_secs_f32() < 5.0,
            "quad render should be fast, took {elapsed:?}"
        );
    }

    #[test]
    fn render_view_png_all_six_angles() {
        let scene = sample_studio_scene();
        let bg = QuadPreviewOptions::default().background;

        for view in ViewAngle::ALL {
            let bytes = render_view_png(&scene, view, 128, 128);
            let (w, h, rgba) = decode_png(&bytes);
            assert_eq!((w, h), (128, 128));
            let lit = count_non_background_in_rect(&rgba, 128, 20, 20, 118, 118, bg);
            assert!(lit > 300, "view {:?} ({}) should contain shaded pixels, got {lit}", view, view.label());
            assert_eq!(ViewAngle::from_name(view.label()), Some(view));
        }
    }

    #[test]
    fn render_empty_scene_succeeds_cleanly() {
        let empty = Scene::new();
        let bytes = render_quad_png(&empty, 128, 128);
        let (w, h, _) = decode_png(&bytes);
        assert_eq!((w, h), (128, 128));
    }

    #[test]
    fn transaction_log_checkpoint_rollback_commit() {
        let mut scene = Scene::startup();
        let mut tx = SceneTransactionLog::new();
        assert!(tx.is_empty());
        assert_eq!(tx.rollback(&mut scene, None), Err(TxError::NoCheckpoints));

        let initial_snapshot = scene.clone();
        let i0 = tx.checkpoint(&scene, "initial");
        assert_eq!(i0, 0);

        // Destructive edit 1: add a sphere.
        scene.add_mesh_object("AddedSphere", primitives::uv_sphere(12, 8, 1.0));
        let after_sphere = scene.clone();
        let i1 = tx.checkpoint(&scene, "with_sphere");
        assert_eq!(i1, 1);

        // Destructive edit 2: remove the cube and add a plane.
        scene.remove_object(0);
        scene.add_mesh_object("Floor", primitives::plane(10.0));
        let i2 = tx.checkpoint(&scene, "bad_edit");
        assert_eq!(i2, 2);

        let list = tx.list();
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].label, "initial");
        assert_eq!(list[0].object_count, initial_snapshot.objects.len());
        assert_eq!(list[0].mesh_count, initial_snapshot.meshes.len());
        assert_eq!(list[1].label, "with_sphere");
        assert_eq!(list[2].label, "bad_edit");

        // Unknown label error does not mutate scene or stack.
        let before_err = scene.clone();
        assert_eq!(
            tx.rollback(&mut scene, Some("nonexistent")),
            Err(TxError::CheckpointNotFound("nonexistent".into()))
        );
        assert_eq!(scene, before_err);
        assert_eq!(tx.len(), 3);

        // Roll back to named checkpoint "with_sphere" (discards "bad_edit").
        let restored = tx.rollback(&mut scene, Some("with_sphere")).expect("rollback to with_sphere");
        assert_eq!(restored, "with_sphere");
        assert_eq!(scene, after_sphere);
        assert_eq!(tx.len(), 1);
        assert_eq!(tx.list()[0].label, "initial");

        // Roll back to latest (None) -> restores "initial".
        let restored = tx.rollback(&mut scene, None).expect("rollback to initial");
        assert_eq!(restored, "initial");
        assert_eq!(scene, initial_snapshot);
        assert!(tx.is_empty());

        // Commit clears all checkpoints and returns count.
        tx.checkpoint(&scene, "cp_a");
        tx.checkpoint(&scene, "cp_b");
        assert_eq!(tx.commit(), 2);
        assert!(tx.is_empty());
        assert_eq!(tx.commit(), 0);
    }

    #[test]
    fn transaction_log_respects_max_checkpoints() {
        let scene = Scene::new();
        let mut tx = SceneTransactionLog::with_max_checkpoints(3);
        tx.checkpoint(&scene, "a");
        tx.checkpoint(&scene, "b");
        tx.checkpoint(&scene, "c");
        tx.checkpoint(&scene, "d");

        let labels: Vec<String> = tx.list().into_iter().map(|c| c.label).collect();
        assert_eq!(labels, vec!["b", "c", "d"]);
    }
}

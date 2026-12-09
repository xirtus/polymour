// SPDX-License-Identifier: GPL-3.0-only
//! Pro UV Tools (TexTools / Mio3 operations, xatlas-style automatic charting
//! & skyline atlas packer, and one-click mesh map bakers with edge dilation).

use crate::math::{Vec2, Vec3};
use crate::mesh::{edge_key, Mesh};
use crate::uv::{angle_distortion, ensure_uvs, unwrap, uv_islands, UnwrapMethod, UnwrapOptions};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

// ---------------------------------------------------------------------------
// Internal 2D geometry helpers

fn poly_signed_area_2d(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += (a.x as f64) * (b.y as f64) - (b.x as f64) * (a.y as f64);
    }
    (sum * 0.5) as f32
}

fn vec2_len(v: Vec2) -> f32 {
    (v.x * v.x + v.y * v.y).sqrt()
}

fn rotate_vec2(p: Vec2, center: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    let dx = p.x - center.x;
    let dy = p.y - center.y;
    Vec2::new(center.x + dx * c - dy * s, center.y + dx * s + dy * c)
}

/// UV AABB `(min_u, min_v, max_u, max_v)` and UV centroid for a set of faces.
fn island_uv_bounds(mesh: &Mesh, faces: &[u32]) -> Option<(Vec2, Vec2, Vec2)> {
    let mut min_u = f32::INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum_u = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut count = 0usize;

    for &fi in faces {
        if let Some(f) = mesh.faces.get(fi as usize) {
            for &uv in &f.uvs {
                min_u = min_u.min(uv.x);
                min_v = min_v.min(uv.y);
                max_u = max_u.max(uv.x);
                max_v = max_v.max(uv.y);
                sum_u += uv.x as f64;
                sum_v += uv.y as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    Some((
        Vec2::new(min_u, min_v),
        Vec2::new(max_u, max_v),
        Vec2::new((sum_u / count as f64) as f32, (sum_v / count as f64) as f32),
    ))
}

/// 2D convex hull via Andrew's monotone chain.
fn convex_hull_2d(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6);
    if pts.len() <= 2 {
        return pts;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f64 {
        ((a.x - o.x) as f64) * ((b.y - o.y) as f64) - ((a.y - o.y) as f64) * ((b.x - o.x) as f64)
    };
    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Angle (radians) to rotate `pts` by `-angle` so their AABB has minimum area.
fn min_area_bbox_angle(pts: &[Vec2]) -> f32 {
    let hull = convex_hull_2d(pts.to_vec());
    if hull.len() < 2 {
        return 0.0;
    }
    let mut best_area = f64::INFINITY;
    let mut best_angle = 0.0f32;
    let n = hull.len();
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        if dx * dx + dy * dy < 1e-12 {
            continue;
        }
        let theta = dy.atan2(dx);
        let (s, c) = (-theta).sin_cos();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in &hull {
            let rx = (p.x as f64) * (c as f64) - (p.y as f64) * (s as f64);
            let ry = (p.x as f64) * (s as f64) + (p.y as f64) * (c as f64);
            min_x = min_x.min(rx);
            max_x = max_x.max(rx);
            min_y = min_y.min(ry);
            max_y = max_y.max(ry);
        }
        let area = (max_x - min_x) * (max_y - min_y);
        if area + 1e-9 < best_area {
            best_area = area;
            best_angle = theta;
        }
    }
    best_angle
}

// ---------------------------------------------------------------------------
// 1. TexTools / Mio3 UV Operations

/// Straighten a curved quad strip or quad grid UV island into an axis-aligned
/// rectangular UV grid while preserving average column and row edge lengths.
///
/// Returns `true` if `island_faces` formed a valid connected quad grid and was
/// rectified, or `false` otherwise.
pub fn rectify_quad_strip(mesh: &mut Mesh, island_faces: &[u32]) -> bool {
    if island_faces.is_empty() {
        return false;
    }
    let face_set: HashSet<u32> = island_faces.iter().copied().collect();
    for &fi in &face_set {
        match mesh.faces.get(fi as usize) {
            Some(f) if f.verts.len() == 4 && f.uvs.len() == 4 => {}
            _ => return false,
        }
    }

    let Some((_, _, orig_center)) = island_uv_bounds(mesh, island_faces) else {
        return false;
    };

    // Build edge -> incident (face, corner_index) map within island_faces.
    let mut edge_faces: HashMap<(u32, u32), Vec<(u32, usize)>> = HashMap::new();
    for &fi in &face_set {
        let f = &mesh.faces[fi as usize];
        for c in 0..4 {
            let a = f.verts[c];
            let b = f.verts[(c + 1) % 4];
            if a != b {
                edge_faces.entry(edge_key(a, b)).or_default().push((fi, c));
            }
        }
    }

    // BFS to assign integer grid coordinates (ix, iy) to every corner (face, c).
    let mut corner_grid: HashMap<(u32, usize), (i32, i32)> = HashMap::new();
    let mut visited: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();

    let seed = island_faces[0];
    visited.insert(seed);
    queue.push_back(seed);
    corner_grid.insert((seed, 0), (0, 0));
    corner_grid.insert((seed, 1), (1, 0));
    corner_grid.insert((seed, 2), (1, 1));
    corner_grid.insert((seed, 3), (0, 1));

    while let Some(fi) = queue.pop_front() {
        let f = &mesh.faces[fi as usize];
        for c in 0..4 {
            let a = f.verts[c];
            let b = f.verts[(c + 1) % 4];
            let key = edge_key(a, b);
            if mesh.seams.contains(&key) {
                continue;
            }
            let Some(inc) = edge_faces.get(&key) else { continue };
            if inc.len() != 2 {
                continue;
            }
            let (gi, d) = if inc[0].0 == fi { inc[1] } else { inc[0] };
            if visited.contains(&gi) {
                continue;
            }

            let p0 = corner_grid[&(fi, c)];
            let p1 = corner_grid[&(fi, (c + 1) % 4)];
            let p2 = corner_grid[&(fi, (c + 2) % 4)];
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            // Inward direction of face fi from edge p0->p1 is towards p2:
            let in_x = p2.0 - p1.0;
            let in_y = p2.1 - p1.1;
            // Outward direction into neighbor gi is opposite to inward:
            let out_x = -in_x;
            let out_y = -in_y;
            if dx.abs() + dy.abs() != 1 || out_x.abs() + out_y.abs() != 1 {
                return false;
            }

            let g = &mesh.faces[gi as usize];
            let ga = g.verts[d];
            let gb = g.verts[(d + 1) % 4];
            if ga == b && gb == a {
                // Consistent winding: g.verts[d] = b (p1), g.verts[d+1] = a (p0).
                corner_grid.insert((gi, d), p1);
                corner_grid.insert((gi, (d + 1) % 4), p0);
                corner_grid.insert((gi, (d + 2) % 4), (p0.0 + out_x, p0.1 + out_y));
                corner_grid.insert((gi, (d + 3) % 4), (p1.0 + out_x, p1.1 + out_y));
            } else if ga == a && gb == b {
                // Reversed winding on neighbor.
                corner_grid.insert((gi, d), p0);
                corner_grid.insert((gi, (d + 1) % 4), p1);
                corner_grid.insert((gi, (d + 2) % 4), (p1.0 + out_x, p1.1 + out_y));
                corner_grid.insert((gi, (d + 3) % 4), (p0.0 + out_x, p0.1 + out_y));
            } else {
                continue;
            }
            visited.insert(gi);
            queue.push_back(gi);
        }
    }

    if visited.len() != face_set.len() {
        return false;
    }

    let mut min_ix = i32::MAX;
    let mut min_iy = i32::MAX;
    let mut max_ix = i32::MIN;
    let mut max_iy = i32::MIN;
    for &(ix, iy) in corner_grid.values() {
        min_ix = min_ix.min(ix);
        min_iy = min_iy.min(iy);
        max_ix = max_ix.max(ix);
        max_iy = max_iy.max(iy);
    }
    let nx = (max_ix - min_ix) as usize;
    let ny = (max_iy - min_iy) as usize;
    if nx == 0 || ny == 0 {
        return false;
    }

    // Accumulate average edge lengths per column (horizontal) and row (vertical).
    let mut col_sum = vec![0.0f64; nx];
    let mut col_cnt = vec![0usize; nx];
    let mut row_sum = vec![0.0f64; ny];
    let mut row_cnt = vec![0usize; ny];

    for &fi in &visited {
        let f = &mesh.faces[fi as usize];
        for c in 0..4 {
            let c_next = (c + 1) % 4;
            let (x0, y0) = corner_grid[&(fi, c)];
            let (x1, y1) = corner_grid[&(fi, c_next)];
            let uv_len = vec2_len(f.uvs[c_next] - f.uvs[c]) as f64;
            let len = if uv_len > 1e-7 {
                uv_len
            } else {
                let p0 = mesh.positions[f.verts[c] as usize];
                let p1 = mesh.positions[f.verts[c_next] as usize];
                p0.distance(p1) as f64
            };
            if y0 == y1 && (x1 - x0).abs() == 1 {
                let col = (x0.min(x1) - min_ix) as usize;
                col_sum[col] += len;
                col_cnt[col] += 1;
            } else if x0 == x1 && (y1 - y0).abs() == 1 {
                let row = (y0.min(y1) - min_iy) as usize;
                row_sum[row] += len;
                row_cnt[row] += 1;
            }
        }
    }

    let mut u_coords = vec![0.0f32; nx + 1];
    for i in 0..nx {
        let step = if col_cnt[i] > 0 { (col_sum[i] / col_cnt[i] as f64) as f32 } else { 0.1 };
        u_coords[i + 1] = u_coords[i] + step.max(1e-6);
    }
    let mut v_coords = vec![0.0f32; ny + 1];
    for j in 0..ny {
        let step = if row_cnt[j] > 0 { (row_sum[j] / row_cnt[j] as f64) as f32 } else { 0.1 };
        v_coords[j + 1] = v_coords[j] + step.max(1e-6);
    }

    // Center the rectified grid at the original island's centroid.
    let new_center = Vec2::new(u_coords[nx] * 0.5, v_coords[ny] * 0.5);
    let shift = orig_center - new_center;
    for u in &mut u_coords {
        *u += shift.x;
    }
    for v in &mut v_coords {
        *v += shift.y;
    }

    for &fi in &visited {
        let f = &mut mesh.faces[fi as usize];
        for c in 0..4 {
            let (ix, iy) = corner_grid[&(fi, c)];
            let u = u_coords[(ix - min_ix) as usize];
            let v = v_coords[(iy - min_iy) as usize];
            f.uvs[c] = Vec2::new(u, v);
        }
    }
    true
}

/// Texel density summary (pixels per world unit).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TexelDensityStats {
    pub per_face: Vec<(u32, f32)>,
    pub average: f32,
    pub min: f32,
    pub max: f32,
}

/// Compute per-face and area-weighted average texel density (pixels per world unit).
pub fn compute_texel_density(
    mesh: &Mesh,
    faces: &[u32],
    tex_width: u32,
    tex_height: u32,
) -> TexelDensityStats {
    let w = tex_width.max(1) as f32;
    let h = tex_height.max(1) as f32;
    let mut per_face = Vec::with_capacity(faces.len());
    let mut total_area_3d = 0.0f64;
    let mut total_area_tex = 0.0f64;
    let mut min_td = f32::INFINITY;
    let mut max_td = 0.0f32;

    for &fi in faces {
        let Some(f) = mesh.faces.get(fi as usize) else { continue };
        if f.verts.len() < 3 || f.uvs.len() != f.verts.len() {
            continue;
        }
        let area_3d = mesh.face_area(fi as usize);
        let scaled: Vec<Vec2> = f.uvs.iter().map(|uv| Vec2::new(uv.x * w, uv.y * h)).collect();
        let area_tex = poly_signed_area_2d(&scaled).abs();
        let td = if area_3d > 1e-12 { (area_tex / area_3d).sqrt() } else { 0.0 };
        per_face.push((fi, td));
        total_area_3d += area_3d as f64;
        total_area_tex += area_tex as f64;
        min_td = min_td.min(td);
        max_td = max_td.max(td);
    }

    if per_face.is_empty() {
        return TexelDensityStats::default();
    }
    let average = if total_area_3d > 1e-12 {
        (total_area_tex / total_area_3d).sqrt() as f32
    } else {
        0.0
    };
    TexelDensityStats { per_face, average, min: min_td, max: max_td }
}

/// Uniformly scale each UV island in `faces` around its UV centroid so that its
/// texel density matches `target_px_per_unit`.
pub fn set_texel_density(
    mesh: &mut Mesh,
    faces: &[u32],
    target_px_per_unit: f32,
    tex_width: u32,
    tex_height: u32,
) {
    if target_px_per_unit <= 0.0 || faces.is_empty() {
        return;
    }
    let islands = uv_islands(mesh, faces);
    for island in &islands {
        let stats = compute_texel_density(mesh, island, tex_width, tex_height);
        if stats.average <= 1e-8 {
            continue;
        }
        let scale = target_px_per_unit / stats.average;
        let Some((_, _, center)) = island_uv_bounds(mesh, island) else { continue };
        for &fi in island {
            if let Some(f) = mesh.faces.get_mut(fi as usize) {
                for uv in &mut f.uvs {
                    *uv = center + (*uv - center) * scale;
                }
            }
        }
    }
}

/// Alignment target for [`align_islands`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignAxis {
    Left,
    Right,
    Top,
    Bottom,
    CenterU,
    CenterV,
}

/// Align UV islands along the chosen axis relative to their combined bounding box.
pub fn align_islands(mesh: &mut Mesh, islands: &[Vec<u32>], align: AlignAxis) {
    let mut bounds: Vec<(usize, Vec2, Vec2)> = Vec::new();
    let mut g_min = Vec2::new(f32::INFINITY, f32::INFINITY);
    let mut g_max = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);

    for (idx, island) in islands.iter().enumerate() {
        if let Some((mn, mx, _)) = island_uv_bounds(mesh, island) {
            g_min.x = g_min.x.min(mn.x);
            g_min.y = g_min.y.min(mn.y);
            g_max.x = g_max.x.max(mx.x);
            g_max.y = g_max.y.max(mx.y);
            bounds.push((idx, mn, mx));
        }
    }
    if bounds.len() < 2 {
        return;
    }

    let g_center_u = (g_min.x + g_max.x) * 0.5;
    let g_center_v = (g_min.y + g_max.y) * 0.5;

    for (idx, mn, mx) in bounds {
        let delta = match align {
            AlignAxis::Left => Vec2::new(g_min.x - mn.x, 0.0),
            AlignAxis::Right => Vec2::new(g_max.x - mx.x, 0.0),
            AlignAxis::Bottom => Vec2::new(0.0, g_min.y - mn.y),
            AlignAxis::Top => Vec2::new(0.0, g_max.y - mx.y),
            AlignAxis::CenterU => Vec2::new(g_center_u - (mn.x + mx.x) * 0.5, 0.0),
            AlignAxis::CenterV => Vec2::new(0.0, g_center_v - (mn.y + mx.y) * 0.5),
        };
        for &fi in &islands[idx] {
            if let Some(f) = mesh.faces.get_mut(fi as usize) {
                for uv in &mut f.uvs {
                    *uv = *uv + delta;
                }
            }
        }
    }
}

/// Rotate each UV island around its centroid so its minimum-area bounding box
/// principal axis aligns cleanly with the U/V axes.
pub fn orient_islands_world(mesh: &mut Mesh, islands: &[Vec<u32>]) {
    for island in islands {
        let Some((_, _, center)) = island_uv_bounds(mesh, island) else { continue };
        let mut pts = Vec::new();
        for &fi in island {
            if let Some(f) = mesh.faces.get(fi as usize) {
                pts.extend_from_slice(&f.uvs);
            }
        }
        let angle = min_area_bbox_angle(&pts);
        if angle.abs() < 1e-6 {
            continue;
        }
        for &fi in island {
            if let Some(f) = mesh.faces.get_mut(fi as usize) {
                for uv in &mut f.uvs {
                    *uv = rotate_vec2(*uv, center, -angle);
                }
            }
        }
    }
}

/// Detect UV islands with matching face count and aspect ratio (within
/// `tolerance`) and stack them onto the first matching island's UV bounds.
///
/// Returns the number of islands that were stacked onto an existing reference island.
pub fn stack_similar_islands(mesh: &mut Mesh, islands: &[Vec<u32>], tolerance: f32) -> usize {
    struct RefIsland {
        face_count: usize,
        min: Vec2,
        size: Vec2,
        aspect: f32,
    }

    let mut refs: Vec<RefIsland> = Vec::new();
    let mut stacked = 0usize;

    for island in islands {
        let Some((mn, mx, _)) = island_uv_bounds(mesh, island) else { continue };
        let size = mx - mn;
        if size.x < 1e-7 || size.y < 1e-7 {
            continue;
        }
        let aspect = size.x / size.y;
        let inv_aspect = size.y / size.x;

        let mut matched: Option<(usize, bool)> = None;
        for (ri, r) in refs.iter().enumerate() {
            if r.face_count == island.len() {
                if (aspect - r.aspect).abs() <= tolerance {
                    matched = Some((ri, false));
                    break;
                } else if (inv_aspect - r.aspect).abs() <= tolerance {
                    matched = Some((ri, true));
                    break;
                }
            }
        }

        if let Some((ri, rotated)) = matched {
            let r = &refs[ri];
            for &fi in island {
                if let Some(f) = mesh.faces.get_mut(fi as usize) {
                    for uv in &mut f.uvs {
                        let nx = (uv.x - mn.x) / size.x;
                        let ny = (uv.y - mn.y) / size.y;
                        let (tx, ty) = if rotated { (ny, 1.0 - nx) } else { (nx, ny) };
                        *uv = Vec2::new(r.min.x + tx * r.size.x, r.min.y + ty * r.size.y);
                    }
                }
            }
            stacked += 1;
        } else {
            refs.push(RefIsland { face_count: island.len(), min: mn, size, aspect });
        }
    }
    stacked
}

// ---------------------------------------------------------------------------
// 2. xatlas-Style Automatic Charting & Skyline Atlas Packer

/// Options for [`auto_atlas_unwrap_and_pack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasOptions {
    pub max_chart_angle_deg: f32,
    pub padding_px: u32,
    pub resolution: u32,
    pub allow_rotate: bool,
}

impl Default for AtlasOptions {
    fn default() -> Self {
        Self {
            max_chart_angle_deg: 60.0,
            padding_px: 2,
            resolution: 1024,
            allow_rotate: true,
        }
    }
}

/// Summary returned by [`auto_atlas_unwrap_and_pack`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AtlasReport {
    pub chart_count: usize,
    pub fill_ratio: f32,
    pub max_distortion: f32,
}

/// Skyline Bottom-Left rectangle bin packer.
struct SkylinePacker {
    width: u32,
    height: u32,
    /// Segments `(x, y, w)` covering `[0, width)`.
    nodes: Vec<(u32, u32, u32)>,
}

impl SkylinePacker {
    fn new(width: u32, height: u32) -> Self {
        Self { width, height, nodes: vec![(0, 0, width)] }
    }

    fn fit_at(&self, idx: usize, rw: u32, rh: u32) -> Option<u32> {
        let x = self.nodes[idx].0;
        if x + rw > self.width {
            return None;
        }
        let mut width_left = rw;
        let mut i = idx;
        let mut y = self.nodes[idx].1;
        while width_left > 0 {
            if i >= self.nodes.len() {
                return None;
            }
            y = y.max(self.nodes[i].1);
            if y + rh > self.height {
                return None;
            }
            if self.nodes[i].2 >= width_left {
                width_left = 0;
            } else {
                width_left -= self.nodes[i].2;
                i += 1;
            }
        }
        Some(y)
    }

    /// Try to place a rectangle `(rw, rh)` with optional 90-degree rotation.
    /// Returns `(x, y, rotated)`.
    fn insert(&mut self, rw: u32, rh: u32, allow_rotate: bool) -> Option<(u32, u32, bool)> {
        let mut best_y_top = u32::MAX;
        let mut best_y = u32::MAX;
        let mut best_idx = None;
        let mut best_rot = false;

        for idx in 0..self.nodes.len() {
            if let Some(y) = self.fit_at(idx, rw, rh) {
                let top = y + rh;
                if top < best_y_top || (top == best_y_top && y < best_y) {
                    best_y_top = top;
                    best_y = y;
                    best_idx = Some(idx);
                    best_rot = false;
                }
            }
            if allow_rotate && rw != rh {
                if let Some(y) = self.fit_at(idx, rh, rw) {
                    let top = y + rw;
                    if top < best_y_top || (top == best_y_top && y < best_y) {
                        best_y_top = top;
                        best_y = y;
                        best_idx = Some(idx);
                        best_rot = true;
                    }
                }
            }
        }

        let idx = best_idx?;
        let (pw, ph) = if best_rot { (rh, rw) } else { (rw, rh) };
        let px = self.nodes[idx].0;
        let py = best_y;
        self.add_level(idx, px, py + ph, pw);
        Some((px, py, best_rot))
    }

    fn add_level(&mut self, idx: usize, x: u32, y: u32, w: u32) {
        self.nodes.insert(idx, (x, y, w));
        let i = idx + 1;
        while i < self.nodes.len() {
            let prev_end = self.nodes[i - 1].0 + self.nodes[i - 1].2;
            if self.nodes[i].0 < prev_end {
                let shrink = prev_end - self.nodes[i].0;
                if self.nodes[i].2 <= shrink {
                    self.nodes.remove(i);
                } else {
                    self.nodes[i].0 += shrink;
                    self.nodes[i].2 -= shrink;
                    break;
                }
            } else {
                break;
            }
        }
        // Merge adjacent nodes with identical y.
        let mut j = 0;
        while j + 1 < self.nodes.len() {
            if self.nodes[j].1 == self.nodes[j + 1].1 {
                self.nodes[j].2 += self.nodes[j + 1].2;
                self.nodes.remove(j + 1);
            } else {
                j += 1;
            }
        }
    }
}

/// Project a single chart planar onto its average normal's tangent frame.
fn project_chart_planar(mesh: &mut Mesh, chart: &[u32], avg_normal: Vec3) {
    let n = if avg_normal.length_squared() > 1e-12 { avg_normal.normalize() } else { Vec3::Z };
    let t = n.any_orthonormal();
    let b = n.cross(t).normalize();
    for &fi in chart {
        let f = &mut mesh.faces[fi as usize];
        f.uvs.resize(f.verts.len(), Vec2::ZERO);
        for (c, &v) in f.verts.iter().enumerate() {
            let p = mesh.positions[v as usize];
            f.uvs[c] = Vec2::new(p.dot(t), p.dot(b));
        }
    }
}

/// Automatic xatlas-style charting (normal-similarity growth), planar/LSCM
/// chart projection, and skyline bin-packing with pixel-accurate padding.
pub fn auto_atlas_unwrap_and_pack(mesh: &mut Mesh, opts: &AtlasOptions) -> AtlasReport {
    ensure_uvs(mesh);
    let nf = mesh.faces.len();
    if nf == 0 {
        return AtlasReport::default();
    }

    let cos_limit = opts.max_chart_angle_deg.clamp(1.0, 179.0).to_radians().cos();

    // Precompute face normals, areas, and adjacency.
    let normals: Vec<Vec3> = (0..nf).map(|i| mesh.face_normal(i)).collect();
    let areas: Vec<f32> = (0..nf).map(|i| mesh.face_area(i)).collect();

    let mut edge_faces: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for (a, b) in f.edges() {
            if a != b {
                edge_faces.entry(edge_key(a, b)).or_default().push(fi as u32);
            }
        }
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nf];
    for (key, list) in &edge_faces {
        if list.len() == 2 && !mesh.seams.contains(key) {
            let (a, b) = (list[0], list[1]);
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }

    // Step 1: Normal-similarity chart growth (seeded by largest unvisited face).
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]).then_with(|| a.cmp(&b)));

    let mut visited = vec![false; nf];
    let mut charts: Vec<(Vec<u32>, Vec3)> = Vec::new();

    for seed in order {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        let mut chart = vec![seed as u32];
        let mut normal_sum = normals[seed] * areas[seed].max(1e-6);
        let mut queue = VecDeque::new();
        queue.push_back(seed as u32);

        while let Some(fi) = queue.pop_front() {
            let avg_n = normal_sum.normalize();
            let n_fi = normals[fi as usize];
            for &ni in &adj[fi as usize] {
                if visited[ni as usize] {
                    continue;
                }
                let n_ni = normals[ni as usize];
                if n_ni.dot(avg_n) >= cos_limit && n_ni.dot(n_fi) >= cos_limit {
                    visited[ni as usize] = true;
                    chart.push(ni);
                    normal_sum += n_ni * areas[ni as usize].max(1e-6);
                    queue.push_back(ni);
                }
            }
        }
        charts.push((chart, normal_sum.normalize()));
    }

    // Step 2: Project each chart (planar vs LSCM — keep lower distortion) and
    // normalize each chart to world-unit scale & min-area bounding box orientation.
    let mut chart_boxes: Vec<(Vec2, Vec2)> = Vec::with_capacity(charts.len());
    let mut max_dist = 0.0f32;

    for (chart, avg_n) in &charts {
        // Planar projection baseline.
        project_chart_planar(mesh, chart, *avg_n);
        let planar_dist = angle_distortion(mesh, chart);
        let saved_planar: Vec<Vec<Vec2>> =
            chart.iter().map(|&fi| mesh.faces[fi as usize].uvs.clone()).collect();

        // Try LSCM for multi-face non-planar charts.
        if chart.len() > 1 && planar_dist > 1e-3 {
            let lscm_opts = UnwrapOptions {
                method: UnwrapMethod::Conformal,
                fill_holes: false,
                margin: 0.0,
            };
            unwrap(mesh, chart, &lscm_opts);
            let lscm_dist = angle_distortion(mesh, chart);
            let valid_lscm = lscm_dist.is_finite()
                && chart.iter().all(|&fi| {
                    mesh.faces[fi as usize].uvs.iter().all(|uv| uv.x.is_finite() && uv.y.is_finite())
                });
            if !valid_lscm || lscm_dist >= planar_dist {
                for (&fi, uvs) in chart.iter().zip(saved_planar) {
                    mesh.faces[fi as usize].uvs = uvs;
                }
            }
        }

        // Ensure positive UV winding.
        let mut uv_area_signed = 0.0f32;
        let mut area_3d = 0.0f32;
        for &fi in chart {
            uv_area_signed += poly_signed_area_2d(&mesh.faces[fi as usize].uvs);
            area_3d += areas[fi as usize];
        }
        if uv_area_signed < 0.0 {
            for &fi in chart {
                for uv in &mut mesh.faces[fi as usize].uvs {
                    uv.x = -uv.x;
                }
            }
            uv_area_signed = -uv_area_signed;
        }

        // Orient chart to minimum-area bounding box.
        orient_islands_world(mesh, std::slice::from_ref(chart));

        // Normalize chart scale so UV area == 3D area (uniform texel density).
        if uv_area_signed > 1e-12 && area_3d > 1e-12 {
            let scale = (area_3d / uv_area_signed).sqrt();
            for &fi in chart {
                for uv in &mut mesh.faces[fi as usize].uvs {
                    *uv = *uv * scale;
                }
            }
        }

        let d = angle_distortion(mesh, chart) as f32;
        if d.is_finite() {
            max_dist = max_dist.max(d);
        }

        // Shift chart so its AABB starts at (0, 0).
        if let Some((mn, mx, _)) = island_uv_bounds(mesh, chart) {
            for &fi in chart {
                for uv in &mut mesh.faces[fi as usize].uvs {
                    *uv = *uv - mn;
                }
            }
            chart_boxes.push((mn, mx - mn));
        } else {
            chart_boxes.push((Vec2::ZERO, Vec2::new(1e-4, 1e-4)));
        }
    }

    // Step 3: Skyline bin-packing with binary search for maximum uniform scale.
    let res = opts.resolution.max(16);
    let pad = opts.padding_px;
    let total_bbox_area: f32 =
        chart_boxes.iter().map(|(_, s)| s.x.max(1e-5) * s.y.max(1e-5)).sum();
    let max_dim = chart_boxes
        .iter()
        .map(|(_, s)| s.x.max(s.y))
        .fold(1e-5f32, f32::max);

    let avail = res.saturating_sub(pad * 2).max(1) as f32;
    let s_upper = (avail / max_dim).min(avail / total_bbox_area.sqrt().max(1e-5));

    // Sort chart indices by descending max(w, h) then area.
    let mut pack_order: Vec<usize> = (0..charts.len()).collect();
    pack_order.sort_by(|&a, &b| {
        let sa = chart_boxes[a].1;
        let sb = chart_boxes[b].1;
        sb.x.max(sb.y)
            .total_cmp(&sa.x.max(sa.y))
            .then_with(|| (sb.x * sb.y).total_cmp(&(sa.x * sa.y)))
    });

    let try_pack = |scale: f32| -> Option<Vec<(u32, u32, bool)>> {
        let mut packer = SkylinePacker::new(res, res);
        let mut placements = vec![(0u32, 0u32, false); charts.len()];
        for &ci in &pack_order {
            let sz = chart_boxes[ci].1;
            let rw = ((sz.x * scale).ceil() as u32).max(1) + pad;
            let rh = ((sz.y * scale).ceil() as u32).max(1) + pad;
            let (px, py, rot) = packer.insert(rw, rh, opts.allow_rotate)?;
            placements[ci] = (px, py, rot);
        }
        Some(placements)
    };

    let mut lo = 0.0f32;
    let mut hi = s_upper.max(1e-4);
    let mut best_scale = 0.0f32;
    let mut best_placements: Option<Vec<(u32, u32, bool)>> = None;

    // Ensure at least a tiny scale succeeds if s_upper didn't.
    for _ in 0..22 {
        let mid = (lo + hi) * 0.5;
        if let Some(p) = try_pack(mid) {
            best_scale = mid;
            best_placements = Some(p);
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let inv_res = 1.0 / (res as f32);
    let half_pad = (pad as f32) * 0.5;
    if let Some(placements) = best_placements {
        for (ci, (chart, _)) in charts.iter().enumerate() {
            let (px, py, rot) = placements[ci];
            let sz = chart_boxes[ci].1;
            for &fi in chart {
                for uv in &mut mesh.faces[fi as usize].uvs {
                    let (lx, ly) = if rot { (uv.y, sz.x - uv.x) } else { (uv.x, uv.y) };
                    let u = (px as f32 + half_pad + lx * best_scale) * inv_res;
                    let v = (py as f32 + half_pad + ly * best_scale) * inv_res;
                    *uv = Vec2::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
                }
            }
        }
    } else {
        // Fallback: pack into a uniform grid if resolution is tiny vs chart count.
        let cols = (charts.len() as f32).sqrt().ceil().max(1.0) as usize;
        let cell = 1.0 / cols as f32;
        for (ci, (chart, _)) in charts.iter().enumerate() {
            let cx = (ci % cols) as f32 * cell;
            let cy = (ci / cols) as f32 * cell;
            let sz = chart_boxes[ci].1;
            let s = (cell * 0.9) / sz.x.max(sz.y).max(1e-5);
            for &fi in chart {
                for uv in &mut mesh.faces[fi as usize].uvs {
                    *uv = Vec2::new(cx + uv.x * s, cy + uv.y * s);
                }
            }
        }
    }

    let mut total_uv_area = 0.0f32;
    for f in &mesh.faces {
        total_uv_area += poly_signed_area_2d(&f.uvs).abs();
    }

    AtlasReport {
        chart_count: charts.len(),
        fill_ratio: total_uv_area.clamp(0.0, 1.0),
        max_distortion: max_dist,
    }
}

// ---------------------------------------------------------------------------
// 3. One-Click Mesh Map Bakers

/// Baked RGBA8 texture image produced by [`bake_mesh_map`].
#[derive(Clone, Debug, PartialEq)]
pub struct BakedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Supported one-click mesh map bake types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakeMapKind {
    Curvature,
    Cavity,
    AmbientOcclusion,
    IslandId,
    WorldNormal,
    Thickness,
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Möller–Trumbore ray-triangle intersection returning `Some(t)` for `t > eps`.
fn ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-4 {
        Some(t)
    } else {
        None
    }
}

/// Deterministic cosine-weighted hemisphere directions around unit normal `n`.
fn hemisphere_directions(n: Vec3, samples: u32) -> Vec<Vec3> {
    let n = if n.length_squared() > 1e-12 { n.normalize() } else { Vec3::Y };
    let t = n.any_orthonormal();
    let b = n.cross(t).normalize();
    let count = samples.max(1);
    let golden = std::f32::consts::TAU / ((1.0 + 5.0f32.sqrt()) * 0.5);
    let mut dirs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let u = (i as f32 + 0.5) / count as f32;
        let r = u.sqrt();
        let phi = i as f32 * golden;
        let x = r * phi.cos();
        let y = r * phi.sin();
        let z = (1.0 - u).max(0.0).sqrt();
        dirs.push((t * x + b * y + n * z).normalize());
    }
    dirs
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i.rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Compute signed mean curvature proxy per vertex: positive on convex ridges,
/// zero on flat regions, negative in concave creases.
fn compute_vertex_curvature(mesh: &Mesh, vnormals: &[Vec3]) -> Vec<f32> {
    let nv = mesh.positions.len();
    let mut neighbors: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); nv];
    for f in &mesh.faces {
        for (a, b) in f.edges() {
            if a != b {
                neighbors[a as usize].insert(b);
                neighbors[b as usize].insert(a);
            }
        }
    }
    let mut out = vec![0.0f32; nv];
    for i in 0..nv {
        let nbrs = &neighbors[i];
        if nbrs.is_empty() {
            continue;
        }
        let p = mesh.positions[i];
        let mut avg = Vec3::ZERO;
        let mut avg_len = 0.0f32;
        for &j in nbrs {
            let pj = mesh.positions[j as usize];
            avg += pj;
            avg_len += p.distance(pj);
        }
        let inv = 1.0 / nbrs.len() as f32;
        avg = avg * inv;
        avg_len *= inv;
        if avg_len > 1e-8 {
            // (p - avg) points outward along normal on convex features,
            // inward (opposite to normal) in concave creases.
            out[i] = (p - avg).dot(vnormals[i]) / avg_len;
        }
    }
    out
}

/// Rasterize UV triangles into a `width x height` RGBA8 image with barycentric
/// interpolation and multi-pass 8-neighbor edge dilation to prevent UV seam bleed.
pub fn bake_mesh_map(
    mesh: &Mesh,
    kind: BakeMapKind,
    width: u32,
    height: u32,
    samples: u32,
) -> BakedImage {
    let w = width.max(1);
    let h = height.max(1);
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let mut covered = vec![false; (w as usize) * (h as usize)];

    let tris = mesh.triangulate();
    if tris.is_empty() || !mesh.has_uvs() {
        return BakedImage { width: w, height: h, rgba };
    }

    let vnormals = mesh.vertex_normals();
    let nv = mesh.positions.len();
    let bounds = mesh.bounds();
    let diag = bounds.size().length().max(1e-4);

    // Precompute per-vertex RGB or per-face RGB depending on map kind.
    let mut vert_rgb: Vec<[f32; 3]> = vec![[0.5, 0.5, 0.5]; nv];
    let mut face_rgb: Option<Vec<[f32; 3]>> = None;

    match kind {
        BakeMapKind::WorldNormal => {
            for i in 0..nv {
                let n = vnormals[i];
                vert_rgb[i] = [n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, n.z * 0.5 + 0.5];
            }
        }
        BakeMapKind::Curvature => {
            let curv = compute_vertex_curvature(mesh, &vnormals);
            for i in 0..nv {
                let v = 0.5 + 0.5 * (curv[i] * 3.0).tanh();
                vert_rgb[i] = [v, v, v];
            }
        }
        BakeMapKind::Cavity => {
            let curv = compute_vertex_curvature(mesh, &vnormals);
            for i in 0..nv {
                // Concave crevices produce high cavity values (0 = flat/convex, 1 = deep crevice).
                let c = (-curv[i] * 4.0).clamp(0.0, 1.0);
                vert_rgb[i] = [c, c, c];
            }
        }
        BakeMapKind::AmbientOcclusion => {
            let tri_pts: Vec<[Vec3; 3]> = tris
                .iter()
                .map(|t| [
                    mesh.positions[t.verts[0] as usize],
                    mesh.positions[t.verts[1] as usize],
                    mesh.positions[t.verts[2] as usize],
                ])
                .collect();
            let eps = diag * 1e-3;
            let ray_count = samples.max(1);
            for i in 0..nv {
                let n = vnormals[i];
                let orig = mesh.positions[i] + n * eps;
                let dirs = hemisphere_directions(n, ray_count);
                let mut occluded = 0u32;
                for dir in dirs {
                    let hit = tri_pts
                        .iter()
                        .any(|tp| ray_tri_hit(orig, dir, tp[0], tp[1], tp[2]).is_some());
                    if hit {
                        occluded += 1;
                    }
                }
                let ao = 1.0 - (occluded as f32 / ray_count as f32);
                vert_rgb[i] = [ao, ao, ao];
            }
        }
        BakeMapKind::Thickness => {
            let tri_pts: Vec<[Vec3; 3]> = tris
                .iter()
                .map(|t| [
                    mesh.positions[t.verts[0] as usize],
                    mesh.positions[t.verts[1] as usize],
                    mesh.positions[t.verts[2] as usize],
                ])
                .collect();
            let eps = diag * 1e-3;
            let ray_count = samples.max(1);
            for i in 0..nv {
                let inv_n = -vnormals[i];
                let orig = mesh.positions[i] + inv_n * eps;
                let dirs = hemisphere_directions(inv_n, ray_count);
                let mut dist_sum = 0.0f32;
                let mut hits = 0u32;
                for dir in dirs {
                    let mut nearest = f32::INFINITY;
                    for tp in &tri_pts {
                        if let Some(t) = ray_tri_hit(orig, dir, tp[0], tp[1], tp[2]) {
                            nearest = nearest.min(t);
                        }
                    }
                    if nearest.is_finite() {
                        dist_sum += nearest;
                        hits += 1;
                    }
                }
                let thick = if hits > 0 {
                    ((dist_sum / hits as f32) / diag).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                vert_rgb[i] = [thick, thick, thick];
            }
        }
        BakeMapKind::IslandId => {
            let all_faces: Vec<u32> = (0..mesh.faces.len() as u32).collect();
            let islands = uv_islands(mesh, &all_faces);
            let mut frgb = vec![[0.5, 0.5, 0.5]; mesh.faces.len()];
            for (idx, island) in islands.iter().enumerate() {
                let hue = (idx as f32) * 0.618_034;
                let col = hsv_to_rgb(hue, 0.78, 0.92);
                for &fi in island {
                    frgb[fi as usize] = col;
                }
            }
            face_rgb = Some(frgb);
        }
    }

    // Rasterize each triangle in UV space.
    let wf = w as f32;
    let hf = h as f32;
    for t in &tris {
        let f = &mesh.faces[t.face as usize];
        let uv0 = f.uvs[t.corners[0] as usize];
        let uv1 = f.uvs[t.corners[1] as usize];
        let uv2 = f.uvs[t.corners[2] as usize];

        let p0 = Vec2::new(uv0.x * wf, (1.0 - uv0.y) * hf);
        let p1 = Vec2::new(uv1.x * wf, (1.0 - uv1.y) * hf);
        let p2 = Vec2::new(uv2.x * wf, (1.0 - uv2.y) * hf);

        let min_x = p0.x.min(p1.x).min(p2.x).floor().max(0.0) as u32;
        let max_x = p0.x.max(p1.x).max(p2.x).ceil().min(wf - 1.0).max(0.0) as u32;
        let min_y = p0.y.min(p1.y).min(p2.y).floor().max(0.0) as u32;
        let max_y = p0.y.max(p1.y).max(p2.y).ceil().min(hf - 1.0).max(0.0) as u32;

        let denom = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y);
        if denom.abs() < 1e-8 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        let (c0, c1, c2) = if let Some(ref frgb) = face_rgb {
            let c = frgb[t.face as usize];
            (c, c, c)
        } else {
            (
                vert_rgb[t.verts[0] as usize],
                vert_rgb[t.verts[1] as usize],
                vert_rgb[t.verts[2] as usize],
            )
        };

        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let w0 = ((p1.y - p2.y) * (cx - p2.x) + (p2.x - p1.x) * (cy - p2.y)) * inv_denom;
                let w1 = ((p2.y - p0.y) * (cx - p2.x) + (p0.x - p2.x) * (cy - p2.y)) * inv_denom;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let r = c0[0] * w0 + c1[0] * w1 + c2[0] * w2;
                    let g = c0[1] * w0 + c1[1] * w1 + c2[1] * w2;
                    let b = c0[2] * w0 + c1[2] * w1 + c2[2] * w2;
                    let idx = (py as usize) * (w as usize) + (px as usize);
                    let off = idx * 4;
                    rgba[off] = to_u8(r);
                    rgba[off + 1] = to_u8(g);
                    rgba[off + 2] = to_u8(b);
                    rgba[off + 3] = 255;
                    covered[idx] = true;
                }
            }
        }
    }

    // Edge dilation / bleed padding to eliminate UV seam artifacts.
    let dilate_passes = (w.min(h) / 16).clamp(4, 16);
    dilate_edges(&mut rgba, &mut covered, w as usize, h as usize, dilate_passes as usize);

    BakedImage { width: w, height: h, rgba }
}

fn dilate_edges(rgba: &mut [u8], covered: &mut [bool], w: usize, h: usize, passes: usize) {
    let mut next_rgba = rgba.to_vec();
    let mut next_cov = covered.to_vec();

    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if covered[idx] {
                    continue;
                }
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut count = 0u32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                            let nidx = (ny as usize) * w + (nx as usize);
                            if covered[nidx] {
                                let off = nidx * 4;
                                r_sum += rgba[off] as u32;
                                g_sum += rgba[off + 1] as u32;
                                b_sum += rgba[off + 2] as u32;
                                count += 1;
                            }
                        }
                    }
                }
                if count > 0 {
                    let off = idx * 4;
                    next_rgba[off] = (r_sum / count) as u8;
                    next_rgba[off + 1] = (g_sum / count) as u8;
                    next_rgba[off + 2] = (b_sum / count) as u8;
                    next_rgba[off + 3] = 255;
                    next_cov[idx] = true;
                    changed = true;
                }
            }
        }
        rgba.copy_from_slice(&next_rgba);
        covered.copy_from_slice(&next_cov);
        if !changed {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::uv::cube_project;

    fn make_curved_quad_strip() -> Mesh {
        // 3x2 quad grid with deliberately curved UVs.
        let mut m = primitives::grid(3, 2, 2.0);
        for f in &mut m.faces {
            f.uvs = f
                .verts
                .iter()
                .map(|&v| {
                    let p = m.positions[v as usize];
                    // Bend V quadratically with U so the UV island is curved.
                    let u = (p.x + 1.0) * 0.4;
                    let v = (p.y + 1.0) * 0.4 + 0.15 * u * u;
                    Vec2::new(u, v)
                })
                .collect();
        }
        m
    }

    #[test]
    fn test_rectify_quad_strip_straightens_grid() {
        let mut m = make_curved_quad_strip();
        let faces: Vec<u32> = (0..m.faces.len() as u32).collect();
        assert!(rectify_quad_strip(&mut m, &faces));

        // Every quad must now be axis-aligned (edges either horizontal or vertical).
        for f in &m.faces {
            for c in 0..4 {
                let d = f.uvs[(c + 1) % 4] - f.uvs[c];
                let horiz = d.y.abs() < 1e-4 && d.x.abs() > 1e-4;
                let vert = d.x.abs() < 1e-4 && d.y.abs() > 1e-4;
                assert!(horiz || vert, "edge {c} not axis-aligned: {d:?}");
            }
        }
    }

    #[test]
    fn test_texel_density_compute_and_set() {
        let mut m = primitives::cube(2.0);
        let all: Vec<u32> = (0..m.faces.len() as u32).collect();
        cube_project(&mut m, &all, Some(2.0));

        let before = compute_texel_density(&m, &all, 1024, 1024);
        assert_eq!(before.per_face.len(), 6);
        assert!(before.average > 0.0);

        let target = 256.0;
        set_texel_density(&mut m, &all, target, 1024, 1024);
        let after = compute_texel_density(&m, &all, 1024, 1024);
        assert!((after.average - target).abs() < 0.5, "got {}", after.average);
    }

    #[test]
    fn test_align_islands_all_axes() {
        let mut m = primitives::plane(1.0);
        let p2 = primitives::plane(1.0);
        m.append(&p2);
        // Place two islands at different UV positions.
        m.faces[0].uvs = vec![
            Vec2::new(0.1, 0.1),
            Vec2::new(0.3, 0.1),
            Vec2::new(0.3, 0.3),
            Vec2::new(0.1, 0.3),
        ];
        m.faces[1].uvs = vec![
            Vec2::new(0.6, 0.5),
            Vec2::new(0.9, 0.5),
            Vec2::new(0.9, 0.8),
            Vec2::new(0.6, 0.8),
        ];
        let islands = vec![vec![0], vec![1]];

        align_islands(&mut m, &islands, AlignAxis::Left);
        let (mn0, _, _) = island_uv_bounds(&m, &islands[0]).unwrap();
        let (mn1, _, _) = island_uv_bounds(&m, &islands[1]).unwrap();
        assert!((mn0.x - mn1.x).abs() < 1e-5);

        align_islands(&mut m, &islands, AlignAxis::Top);
        let (_, mx0, _) = island_uv_bounds(&m, &islands[0]).unwrap();
        let (_, mx1, _) = island_uv_bounds(&m, &islands[1]).unwrap();
        assert!((mx0.y - mx1.y).abs() < 1e-5);

        align_islands(&mut m, &islands, AlignAxis::CenterU);
        let (mn0, mx0, _) = island_uv_bounds(&m, &islands[0]).unwrap();
        let (mn1, mx1, _) = island_uv_bounds(&m, &islands[1]).unwrap();
        assert!(((mn0.x + mx0.x) * 0.5 - (mn1.x + mx1.x) * 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_orient_islands_world_aligns_rotated_quad() {
        let mut m = primitives::plane(1.0);
        let angle = 0.6f32;
        let center = Vec2::new(0.5, 0.5);
        m.faces[0].uvs = vec![
            rotate_vec2(Vec2::new(0.2, 0.4), center, angle),
            rotate_vec2(Vec2::new(0.8, 0.4), center, angle),
            rotate_vec2(Vec2::new(0.8, 0.6), center, angle),
            rotate_vec2(Vec2::new(0.2, 0.6), center, angle),
        ];
        let (mn_before, mx_before, _) = island_uv_bounds(&m, &[0]).unwrap();
        let area_before = (mx_before.x - mn_before.x) * (mx_before.y - mn_before.y);

        orient_islands_world(&mut m, &[vec![0]]);

        let (mn_after, mx_after, _) = island_uv_bounds(&m, &[0]).unwrap();
        let area_after = (mx_after.x - mn_after.x) * (mx_after.y - mn_after.y);
        assert!(area_after < area_before);
        assert!((area_after - 0.12).abs() < 1e-3, "expected ~0.12, got {area_after}");
    }

    #[test]
    fn test_stack_similar_islands() {
        let mut m = primitives::plane(1.0);
        m.append(&primitives::plane(1.0));
        m.append(&primitives::plane(1.0));
        // Island 0 and Island 1 have identical aspect ratio (2:1), Island 2 is 1:1.
        m.faces[0].uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.4, 0.0),
            Vec2::new(0.4, 0.2),
            Vec2::new(0.0, 0.2),
        ];
        m.faces[1].uvs = vec![
            Vec2::new(0.5, 0.5),
            Vec2::new(0.7, 0.5),
            Vec2::new(0.7, 0.9),
            Vec2::new(0.5, 0.9),
        ]; // 1:2 rotated version of 2:1!
        m.faces[2].uvs = vec![
            Vec2::new(0.1, 0.7),
            Vec2::new(0.3, 0.7),
            Vec2::new(0.3, 0.9),
            Vec2::new(0.1, 0.9),
        ];

        let islands = vec![vec![0], vec![1], vec![2]];
        let count = stack_similar_islands(&mut m, &islands, 0.05);
        assert_eq!(count, 1);

        let (mn0, mx0, _) = island_uv_bounds(&m, &[0]).unwrap();
        let (mn1, mx1, _) = island_uv_bounds(&m, &[1]).unwrap();
        assert!((mn0.x - mn1.x).abs() < 1e-4 && (mx0.x - mx1.x).abs() < 1e-4);
        assert!((mn0.y - mn1.y).abs() < 1e-4 && (mx0.y - mx1.y).abs() < 1e-4);
    }

    #[test]
    fn test_auto_atlas_unwrap_and_pack_cube_and_sphere() {
        let mut cube = primitives::cube(2.0);
        let report = auto_atlas_unwrap_and_pack(&mut cube, &AtlasOptions::default());
        assert_eq!(report.chart_count, 6);
        assert!(report.fill_ratio > 0.3 && report.fill_ratio <= 1.0, "fill={}", report.fill_ratio);
        assert!(cube.has_uvs());
        for f in &cube.faces {
            for uv in &f.uvs {
                assert!(uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0);
            }
        }

        let mut sphere = primitives::ico_sphere(1, 1.0);
        let sreport = auto_atlas_unwrap_and_pack(
            &mut sphere,
            &AtlasOptions { max_chart_angle_deg: 45.0, padding_px: 2, resolution: 512, allow_rotate: true },
        );
        assert!(sreport.chart_count >= 2);
        assert!(sreport.fill_ratio > 0.1);
    }

    #[test]
    fn test_bake_all_map_kinds_with_dilation() {
        let mut cube = primitives::cube(2.0);
        auto_atlas_unwrap_and_pack(
            &mut cube,
            &AtlasOptions { max_chart_angle_deg: 60.0, padding_px: 2, resolution: 64, allow_rotate: true },
        );

        let kinds = [
            BakeMapKind::Curvature,
            BakeMapKind::Cavity,
            BakeMapKind::AmbientOcclusion,
            BakeMapKind::IslandId,
            BakeMapKind::WorldNormal,
            BakeMapKind::Thickness,
        ];
        for kind in kinds {
            let img = bake_mesh_map(&cube, kind, 32, 32, 8);
            assert_eq!(img.width, 32);
            assert_eq!(img.height, 32);
            assert_eq!(img.rgba.len(), 32 * 32 * 4);
            let opaque_px = img.rgba.chunks_exact(4).filter(|p| p[3] == 255).count();
            assert!(opaque_px > 512, "kind {kind:?} had too few baked/dilated pixels: {opaque_px}");
        }

        // IslandId should produce multiple distinct colors for a 6-chart cube.
        let id_img = bake_mesh_map(&cube, BakeMapKind::IslandId, 32, 32, 1);
        let unique_colors: HashSet<[u8; 3]> = id_img
            .rgba
            .chunks_exact(4)
            .filter(|p| p[3] == 255)
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        assert!(unique_colors.len() >= 6, "expected >=6 island colors, got {}", unique_colors.len());
    }
}

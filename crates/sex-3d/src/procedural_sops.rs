// SPDX-License-Identifier: GPL-3.0-only
//! Houdini-style procedural SOPs (Surface Operators) and a mini VEX-style
//! per-vertex attribute wrangle evaluator.
//!
//! Includes:
//! - [`PointCloud`], [`scatter_points`] (area-weighted Poisson-disk sampling),
//!   and [`copy_to_points`] (oriented instancing with `@N`, `@up`, `@pscale`).
//! - [`VdbSdfGrid`]: level-set voxel SDF primitives, CSG booleans, smooth
//!   blends, and waterproof surface-nets iso-surface extraction.
//! - [`curve_sweep`] (twist-free Bishop parallel transport frames) and
//!   [`poly_wire`] (tubular skeleton/wireframe meshing with joint spheres).
//! - [`wrangle_mesh`]: mini VEX attribute expression parser & evaluator.

use crate::math::{Aabb, Quat, Vec2, Vec3};
use crate::mesh::{Face, Mesh};
use crate::primitives;
use core::f32::consts::{PI, TAU};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Deterministic PRNG

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

// ---------------------------------------------------------------------------
// PointCloud, Scatter, Copy to Points

/// Houdini-style point cloud with standard attributes (`@P`, `@N`, `@pscale`, `@Cd`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointCloud {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub pscale: Vec<f32>,
    pub colors: Vec<[f32; 3]>,
}

impl PointCloud {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn push(&mut self, pos: Vec3, normal: Vec3, pscale: f32, color: [f32; 3]) {
        self.positions.push(pos);
        self.normals.push(normal);
        self.pscale.push(pscale);
        self.colors.push(color);
    }
}

/// Area-weighted triangle surface scatter with optional Poisson-disk blue-noise
/// minimum distance rejection.
pub fn scatter_points(mesh: &Mesh, count: usize, min_distance: f32, seed: u64) -> PointCloud {
    let mut cloud = PointCloud::new();
    if count == 0 || mesh.faces.is_empty() || mesh.positions.is_empty() {
        return cloud;
    }

    let tris = mesh.triangulate();
    if tris.is_empty() {
        return cloud;
    }

    let vnorms = mesh.vertex_normals();
    let mut cdf = Vec::with_capacity(tris.len());
    let mut total_area = 0.0f32;

    for t in &tris {
        let a = mesh.positions[t.verts[0] as usize];
        let b = mesh.positions[t.verts[1] as usize];
        let c = mesh.positions[t.verts[2] as usize];
        let area = (b - a).cross(c - a).length() * 0.5;
        total_area += area;
        cdf.push(total_area);
    }

    if total_area <= 1e-12 {
        return cloud;
    }

    let mut rng = Rng::new(seed);
    let use_poisson = min_distance > 1e-6;
    let min_dist_sq = min_distance * min_distance;
    let inv_cell = if use_poisson { 1.0 / min_distance } else { 1.0 };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();

    let cell_of = |p: Vec3| -> (i64, i64, i64) {
        (
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        )
    };

    let max_attempts = if use_poisson { count.saturating_mul(32).max(256) } else { count };

    for _ in 0..max_attempts {
        if cloud.len() >= count {
            break;
        }
        let target = rng.next_f32() * total_area;
        let tri_idx = match cdf.binary_search_by(|a| a.total_cmp(&target)) {
            Ok(i) => i.min(tris.len() - 1),
            Err(i) => i.min(tris.len() - 1),
        };
        let t = &tris[tri_idx];
        let (ia, ib, ic) = (t.verts[0] as usize, t.verts[1] as usize, t.verts[2] as usize);
        let (pa, pb, pc) = (mesh.positions[ia], mesh.positions[ib], mesh.positions[ic]);

        // Uniform barycentric sampling on triangle.
        let mut r1 = rng.next_f32();
        let mut r2 = rng.next_f32();
        if r1 + r2 > 1.0 {
            r1 = 1.0 - r1;
            r2 = 1.0 - r2;
        }
        let r0 = 1.0 - r1 - r2;
        let pos = pa * r0 + pb * r1 + pc * r2;

        if use_poisson {
            let c = cell_of(pos);
            let mut too_close = false;
            'check: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                            for &idx in bucket {
                                if (cloud.positions[idx] - pos).length_squared() < min_dist_sq {
                                    too_close = true;
                                    break 'check;
                                }
                            }
                        }
                    }
                }
            }
            if too_close {
                continue;
            }
            let new_idx = cloud.len();
            grid.entry(c).or_default().push(new_idx);
        }

        let face_n = (pb - pa).cross(pc - pa).normalize();
        let interp_n = (vnorms[ia] * r0 + vnorms[ib] * r1 + vnorms[ic] * r2).normalize();
        let normal = if interp_n.length_squared() > 1e-6 { interp_n } else { face_n };

        cloud.push(pos, normal, 1.0, [1.0, 1.0, 1.0]);
    }

    cloud
}

/// Instance `instance` onto every point in `points`, orienting each copy's +Z
/// axis to `@N` with an `@up` reference frame and scaling uniformly by `@pscale`.
pub fn copy_to_points(instance: &Mesh, points: &PointCloud) -> Mesh {
    let mut out = Mesh::new();
    if instance.positions.is_empty() || points.is_empty() {
        return out;
    }

    for i in 0..points.positions.len() {
        let pos = points.positions[i];
        let raw_n = points.normals.get(i).copied().unwrap_or(Vec3::Z);
        let z_axis = if raw_n.length_squared() > 1e-10 { raw_n.normalize() } else { Vec3::Z };
        let up = if z_axis.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
        let x_axis = up.cross(z_axis).normalize();
        let y_axis = z_axis.cross(x_axis).normalize();
        let scale = points.pscale.get(i).copied().unwrap_or(1.0);

        let base_v = out.positions.len() as u32;
        for &p in &instance.positions {
            let world = pos + (x_axis * p.x + y_axis * p.y + z_axis * p.z) * scale;
            out.positions.push(world);
        }
        for f in &instance.faces {
            let mut nf = f.clone();
            for v in &mut nf.verts {
                *v += base_v;
            }
            out.faces.push(nf);
        }
    }

    out
}

// ---------------------------------------------------------------------------
// VdbSdfGrid: Level-Set Voxel SDF Booleans, Smooth Blends, Surface Nets

/// Dense voxel level-set signed distance grid (negative inside, positive outside).
#[derive(Clone, Debug, PartialEq)]
pub struct VdbSdfGrid {
    pub origin: Vec3,
    pub voxel_size: f32,
    pub dims: [usize; 3],
    pub values: Vec<f32>,
}

impl VdbSdfGrid {
    /// Allocate an empty SDF grid covering `bounds` expanded by `padding` voxels
    /// on each side, initialized to `+1e6` (far outside).
    pub fn from_bounds(bounds: Aabb, voxel_size: f32, padding: usize) -> Self {
        let vs = voxel_size.max(1e-4);
        let pad = padding as f32 * vs;
        let min = if bounds.is_empty() { Vec3::splat(-1.0) } else { bounds.min } - Vec3::splat(pad);
        let max = if bounds.is_empty() { Vec3::splat(1.0) } else { bounds.max } + Vec3::splat(pad);
        let size = max - min;
        let nx = ((size.x / vs).ceil() as usize + 1).max(2);
        let ny = ((size.y / vs).ceil() as usize + 1).max(2);
        let nz = ((size.z / vs).ceil() as usize + 1).max(2);
        Self {
            origin: min,
            voxel_size: vs,
            dims: [nx, ny, nz],
            values: vec![1e6; nx * ny * nz],
        }
    }

    /// Allocate an SDF grid covering a mesh's bounding box plus `padding` voxels.
    pub fn from_mesh_bounds(mesh: &Mesh, voxel_size: f32, padding: usize) -> Self {
        Self::from_bounds(mesh.bounds(), voxel_size, padding)
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    #[inline]
    pub fn voxel_pos(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin + Vec3::new(x as f32, y as f32, z as f32) * self.voxel_size
    }

    /// Trilinearly sample the SDF at world position `p`.
    pub fn sample(&self, p: Vec3) -> f32 {
        let local = (p - self.origin) / self.voxel_size;
        let max_x = (self.dims[0] - 1) as f32;
        let max_y = (self.dims[1] - 1) as f32;
        let max_z = (self.dims[2] - 1) as f32;
        let gx = local.x.clamp(0.0, max_x);
        let gy = local.y.clamp(0.0, max_y);
        let gz = local.z.clamp(0.0, max_z);

        let x0 = (gx.floor() as usize).min(self.dims[0] - 2);
        let y0 = (gy.floor() as usize).min(self.dims[1] - 2);
        let z0 = (gz.floor() as usize).min(self.dims[2] - 2);
        let (tx, ty, tz) = (gx - x0 as f32, gy - y0 as f32, gz - z0 as f32);

        let c000 = self.values[self.idx(x0, y0, z0)];
        let c100 = self.values[self.idx(x0 + 1, y0, z0)];
        let c010 = self.values[self.idx(x0, y0 + 1, z0)];
        let c110 = self.values[self.idx(x0 + 1, y0 + 1, z0)];
        let c001 = self.values[self.idx(x0, y0, z0 + 1)];
        let c101 = self.values[self.idx(x0 + 1, y0, z0 + 1)];
        let c011 = self.values[self.idx(x0, y0 + 1, z0 + 1)];
        let c111 = self.values[self.idx(x0 + 1, y0 + 1, z0 + 1)];

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    fn fill_with(&mut self, f: impl Fn(Vec3) -> f32) {
        let [nx, ny, nz] = self.dims;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = self.idx(x, y, z);
                    self.values[i] = f(self.voxel_pos(x, y, z));
                }
            }
        }
    }

    /// Evaluate a sphere SDF into this grid.
    pub fn eval_sphere(&mut self, center: Vec3, radius: f32) {
        self.fill_with(|p| (p - center).length() - radius);
    }

    /// Evaluate an axis-aligned box SDF into this grid.
    pub fn eval_box(&mut self, center: Vec3, half_extents: Vec3) {
        self.fill_with(|p| {
            let q = (p - center).abs() - half_extents;
            let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).length();
            let inside = q.x.max(q.y).max(q.z).min(0.0);
            outside + inside
        });
    }

    /// Evaluate a capsule SDF (line segment `a`..`b` inflated by `radius`) into this grid.
    pub fn eval_capsule(&mut self, a: Vec3, b: Vec3, radius: f32) {
        let ba = b - a;
        let ba_len_sq = ba.length_squared().max(1e-12);
        self.fill_with(|p| {
            let pa = p - a;
            let h = (pa.dot(ba) / ba_len_sq).clamp(0.0, 1.0);
            (pa - ba * h).length() - radius
        });
    }

    fn combine(&self, other: &VdbSdfGrid, op: impl Fn(f32, f32) -> f32) -> VdbSdfGrid {
        let same_layout = self.dims == other.dims
            && self.origin.approx_eq(other.origin, 1e-6)
            && (self.voxel_size - other.voxel_size).abs() < 1e-6;

        let mut out = self.clone();
        if same_layout {
            for (dst, &b) in out.values.iter_mut().zip(&other.values) {
                *dst = op(*dst, b);
            }
        } else {
            let [nx, ny, nz] = self.dims;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let i = self.idx(x, y, z);
                        let b = other.sample(self.voxel_pos(x, y, z));
                        out.values[i] = op(self.values[i], b);
                    }
                }
            }
        }
        out
    }

    /// CSG union (`min(a, b)`).
    pub fn union(&self, other: &VdbSdfGrid) -> VdbSdfGrid {
        self.combine(other, |a, b| a.min(b))
    }

    /// CSG subtraction (`max(a, -b)`): removes `other` from `self`.
    pub fn subtract(&self, other: &VdbSdfGrid) -> VdbSdfGrid {
        self.combine(other, |a, b| a.max(-b))
    }

    /// CSG intersection (`max(a, b)`).
    pub fn intersect(&self, other: &VdbSdfGrid) -> VdbSdfGrid {
        self.combine(other, |a, b| a.max(b))
    }

    /// Polynomial smooth union with blend radius `k`.
    pub fn smooth_union(&self, other: &VdbSdfGrid, k: f32) -> VdbSdfGrid {
        if k <= 1e-6 {
            return self.union(other);
        }
        self.combine(other, |a, b| {
            let h = (k - (a - b).abs()).max(0.0) / k;
            a.min(b) - h * h * k * 0.25
        })
    }

    /// Polynomial smooth subtraction (`self` minus `other`) with blend radius `k`.
    pub fn smooth_subtract(&self, other: &VdbSdfGrid, k: f32) -> VdbSdfGrid {
        if k <= 1e-6 {
            return self.subtract(other);
        }
        self.combine(other, |a, b| {
            let h = (k - (a + b).abs()).max(0.0) / k;
            a.max(-b) + h * h * k * 0.25
        })
    }

    /// Extract a closed, outward-facing iso-surface mesh at level `iso` using
    /// dual surface-nets contouring.
    pub fn to_mesh_marching_cubes(&self, iso: f32) -> Mesh {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return Mesh::new();
        }
        let (cx, cy, cz) = (nx - 1, ny - 1, nz - 1);
        let mut cell_vert: Vec<u32> = vec![u32::MAX; cx * cy * cz];
        let mut mesh = Mesh::new();

        const CUBE_EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7), // X edges
            (0, 2), (1, 3), (4, 6), (5, 7), // Y edges
            (0, 4), (1, 5), (2, 6), (3, 7), // Z edges
        ];
        const CORNER_OFFSETS: [[usize; 3]; 8] = [
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ];

        // 1. Place one vertex per sign-changing cell at the mean of edge zero-crossings.
        for z in 0..cz {
            for y in 0..cy {
                for x in 0..cx {
                    let mut vals = [0.0f32; 8];
                    let mut mask = 0u8;
                    for c in 0..8 {
                        let [dx, dy, dz] = CORNER_OFFSETS[c];
                        let v = self.values[self.idx(x + dx, y + dy, z + dz)] - iso;
                        vals[c] = v;
                        if v <= 0.0 {
                            mask |= 1 << c;
                        }
                    }
                    if mask == 0 || mask == 0xFF {
                        continue;
                    }
                    let mut sum = Vec3::ZERO;
                    let mut crossings = 0u32;
                    for &(e0, e1) in &CUBE_EDGES {
                        let v0 = vals[e0];
                        let v1 = vals[e1];
                        if (v0 <= 0.0) != (v1 <= 0.0) {
                            let denom = v0 - v1;
                            let t = if denom.abs() > 1e-12 { (v0 / denom).clamp(0.0, 1.0) } else { 0.5 };
                            let o0 = CORNER_OFFSETS[e0];
                            let o1 = CORNER_OFFSETS[e1];
                            let p0 = self.voxel_pos(x + o0[0], y + o0[1], z + o0[2]);
                            let p1 = self.voxel_pos(x + o1[0], y + o1[1], z + o1[2]);
                            sum += p0.lerp(p1, t);
                            crossings += 1;
                        }
                    }
                    if crossings > 0 {
                        let vid = mesh.add_vertex(sum / crossings as f32);
                        cell_vert[(z * cy + y) * cx + x] = vid;
                    }
                }
            }
        }

        let get_cv = |x: usize, y: usize, z: usize| cell_vert[(z * cy + y) * cx + x];

        // 2. Emit one outward-facing quad for every interior grid edge with a sign change.
        // X-aligned edges: (x, y, z) -> (x+1, y, z)
        for z in 1..cz {
            for y in 1..cy {
                for x in 0..cx {
                    let v0 = self.values[self.idx(x, y, z)] - iso;
                    let v1 = self.values[self.idx(x + 1, y, z)] - iso;
                    if (v0 <= 0.0) == (v1 <= 0.0) {
                        continue;
                    }
                    let q = [
                        get_cv(x, y - 1, z - 1),
                        get_cv(x, y, z - 1),
                        get_cv(x, y, z),
                        get_cv(x, y - 1, z),
                    ];
                    if q.iter().all(|&v| v != u32::MAX) {
                        if v0 <= 0.0 {
                            mesh.add_face(&q);
                        } else {
                            mesh.add_face(&[q[0], q[3], q[2], q[1]]);
                        }
                    }
                }
            }
        }

        // Y-aligned edges: (x, y, z) -> (x, y+1, z)
        for z in 1..cz {
            for y in 0..cy {
                for x in 1..cx {
                    let v0 = self.values[self.idx(x, y, z)] - iso;
                    let v1 = self.values[self.idx(x, y + 1, z)] - iso;
                    if (v0 <= 0.0) == (v1 <= 0.0) {
                        continue;
                    }
                    let q = [
                        get_cv(x - 1, y, z - 1),
                        get_cv(x - 1, y, z),
                        get_cv(x, y, z),
                        get_cv(x, y, z - 1),
                    ];
                    if q.iter().all(|&v| v != u32::MAX) {
                        if v0 <= 0.0 {
                            mesh.add_face(&q);
                        } else {
                            mesh.add_face(&[q[0], q[3], q[2], q[1]]);
                        }
                    }
                }
            }
        }

        // Z-aligned edges: (x, y, z) -> (x, y, z+1)
        for z in 0..cz {
            for y in 1..cy {
                for x in 1..cx {
                    let v0 = self.values[self.idx(x, y, z)] - iso;
                    let v1 = self.values[self.idx(x, y, z + 1)] - iso;
                    if (v0 <= 0.0) == (v1 <= 0.0) {
                        continue;
                    }
                    let q = [
                        get_cv(x - 1, y - 1, z),
                        get_cv(x, y - 1, z),
                        get_cv(x, y, z),
                        get_cv(x - 1, y, z),
                    ];
                    if q.iter().all(|&v| v != u32::MAX) {
                        if v0 <= 0.0 {
                            mesh.add_face(&q);
                        } else {
                            mesh.add_face(&[q[0], q[3], q[2], q[1]]);
                        }
                    }
                }
            }
        }

        for f in &mut mesh.faces {
            f.smooth = true;
        }
        mesh
    }
}

// ---------------------------------------------------------------------------
// Curve Sweep (Bishop Parallel Transport Frames) & PolyWire

/// Sweep a 2D `profile` cross-section along a 3D `path` using twist-free
/// Bishop parallel transport frames.
pub fn curve_sweep(
    path: &[Vec3],
    profile: &[Vec2],
    closed_path: bool,
    closed_profile: bool,
) -> Mesh {
    let mut mesh = Mesh::new();
    let n = path.len();
    let m = profile.len();
    if n < 2 || m < 2 {
        return mesh;
    }

    // 1. Compute tangents along the path.
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let dir = if closed_path {
            path[(i + 1) % n] - path[(i + n - 1) % n]
        } else if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        let t = if dir.length_squared() > 1e-12 { dir.normalize() } else { Vec3::Z };
        tangents.push(t);
    }

    // 2. Parallel-transport initial frame along tangents.
    let mut normals = Vec::with_capacity(n);
    let mut cur_n = tangents[0].any_orthonormal();
    normals.push(cur_n);
    for i in 1..n {
        let q = Quat::from_rotation_arc(tangents[i - 1], tangents[i]);
        let transported = q.rotate(cur_n);
        let t = tangents[i];
        let ortho = transported - t * transported.dot(t);
        cur_n = if ortho.length_squared() > 1e-10 { ortho.normalize() } else { t.any_orthonormal() };
        normals.push(cur_n);
    }

    // 3. For closed paths, distribute any accumulated holonomy twist smoothly.
    if closed_path && n >= 3 {
        let q_close = Quat::from_rotation_arc(tangents[n - 1], tangents[0]);
        let end_n = q_close.rotate(normals[n - 1]);
        let t0 = tangents[0];
        let end_n = (end_n - t0 * end_n.dot(t0)).normalize();
        let cos_a = normals[0].dot(end_n).clamp(-1.0, 1.0);
        let sin_a = normals[0].cross(end_n).dot(t0);
        let twist = sin_a.atan2(cos_a);
        if twist.abs() > 1e-5 {
            for i in 1..n {
                let frac = i as f32 / n as f32;
                let rot = Quat::from_axis_angle(tangents[i], -twist * frac);
                normals[i] = rot.rotate(normals[i]).normalize();
            }
        }
    }

    // 4. Generate swept rings.
    for i in 0..n {
        let t = tangents[i];
        let n_vec = normals[i];
        let b_vec = t.cross(n_vec).normalize();
        for &prof in profile {
            mesh.add_vertex(path[i] + n_vec * prof.x + b_vec * prof.y);
        }
    }

    let ring_count = if closed_path { n } else { n - 1 };
    let seg_count = if closed_profile { m } else { m - 1 };

    for i in 0..ring_count {
        let r0 = i * m;
        let r1 = ((i + 1) % n) * m;
        let v0 = i as f32 / ring_count.max(1) as f32;
        let v1 = (i + 1) as f32 / ring_count.max(1) as f32;
        for j in 0..seg_count {
            let j1 = (j + 1) % m;
            let u0 = j as f32 / seg_count.max(1) as f32;
            let u1 = (j + 1) as f32 / seg_count.max(1) as f32;
            mesh.faces.push(Face {
                verts: vec![(r0 + j) as u32, (r0 + j1) as u32, (r1 + j1) as u32, (r1 + j) as u32],
                uvs: vec![
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
                material: 0,
                smooth: true,
            });
        }
    }

    mesh
}

/// Convert a 3D wireframe or branching skeleton graph into smooth tubular
/// geometry with joint spheres at vertices.
pub fn poly_wire(points: &[Vec3], edges: &[(usize, usize)], radius: f32, sides: u32) -> Mesh {
    let mut mesh = Mesh::new();
    if points.is_empty() || edges.is_empty() || radius <= 0.0 {
        return mesh;
    }

    let sides = sides.max(3);
    let profile: Vec<Vec2> = (0..sides)
        .map(|s| {
            let ang = TAU * s as f32 / sides as f32;
            Vec2::new(radius * ang.cos(), radius * ang.sin())
        })
        .collect();

    let mut used = vec![false; points.len()];
    for &(a, b) in edges {
        if a >= points.len() || b >= points.len() || a == b {
            continue;
        }
        let pa = points[a];
        let pb = points[b];
        if pa.distance(pb) <= 1e-6 {
            continue;
        }
        used[a] = true;
        used[b] = true;
        let tube = curve_sweep(&[pa, pb], &profile, false, true);
        mesh.append(&tube);
    }

    let rings = (sides / 2).max(4);
    let joint_proto = primitives::uv_sphere(sides, rings, radius);
    for (idx, &is_used) in used.iter().enumerate() {
        if is_used {
            let mut sphere = joint_proto.clone();
            sphere.translate(points[idx]);
            mesh.append(&sphere);
        }
    }

    mesh
}

// ---------------------------------------------------------------------------
// Mini VEX-Style Attribute Wrangle

#[derive(Clone, Copy, Debug)]
enum TargetComp {
    Px,
    Py,
    Pz,
}

#[derive(Clone, Copy, Debug)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f32),
    Attr(AttrRef),
    Neg(Box<Expr>),
    BinOp(BinOp, Box<Expr>, Box<Expr>),
    Call(Func, Vec<Expr>),
}

#[derive(Clone, Copy, Debug)]
enum AttrRef {
    Px,
    Py,
    Pz,
    Nx,
    Ny,
    Nz,
    PtNum,
    NumPt,
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug)]
enum Func {
    Sin,
    Cos,
    Abs,
    Sqrt,
    Clamp,
    Min,
    Max,
    Pow,
}

#[derive(Clone, Debug)]
struct Stmt {
    target: TargetComp,
    op: AssignOp,
    rhs: Expr,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f32),
    Ident(String),
    Attr(String), // e.g. "P.x", "ptnum"
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    Comma,
    Semi,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let mut toks = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `// ...`
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match c {
            '(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            ',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            ';' => {
                toks.push(Tok::Semi);
                i += 1;
            }
            '=' => {
                toks.push(Tok::Eq);
                i += 1;
            }
            '+' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok::PlusEq);
                    i += 2;
                } else {
                    toks.push(Tok::Plus);
                    i += 1;
                }
            }
            '-' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok::MinusEq);
                    i += 2;
                } else {
                    toks.push(Tok::Minus);
                    i += 1;
                }
            }
            '*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok::StarEq);
                    i += 2;
                } else {
                    toks.push(Tok::Star);
                    i += 1;
                }
            }
            '/' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok::SlashEq);
                    i += 2;
                } else {
                    toks.push(Tok::Slash);
                    i += 1;
                }
            }
            '@' => {
                i += 1;
                let start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric()
                        || bytes[i] == b'_'
                        || bytes[i] == b'.')
                {
                    i += 1;
                }
                if i == start {
                    return Err("expected attribute name after '@'".into());
                }
                toks.push(Tok::Attr(input[start..i].to_string()));
            }
            '0'..='9' | '.' => {
                let start = i;
                let mut seen_dot = c == '.';
                i += 1;
                while i < bytes.len() {
                    let ch = bytes[i] as char;
                    if ch.is_ascii_digit() {
                        i += 1;
                    } else if ch == '.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else if (ch == 'e' || ch == 'E') && i + 1 < bytes.len() {
                        i += 1;
                        if bytes[i] == b'+' || bytes[i] == b'-' {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                let num: f32 = input[start..i]
                    .parse()
                    .map_err(|_| format!("invalid number literal '{}'", &input[start..i]))?;
                toks.push(Tok::Num(num));
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                toks.push(Tok::Ident(input[start..i].to_string()));
            }
            _ => return Err(format!("unexpected character '{c}' in wrangle expression")),
        }
    }
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while let Some(tok) = self.peek() {
            if *tok == Tok::Semi {
                self.next();
                continue;
            }
            stmts.push(self.parse_stmt()?);
            if matches!(self.peek(), Some(Tok::Semi)) {
                self.next();
            }
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        let target = match self.next() {
            Some(Tok::Attr(name)) => match name.as_str() {
                "P.x" => TargetComp::Px,
                "P.y" => TargetComp::Py,
                "P.z" => TargetComp::Pz,
                other => return Err(format!("cannot assign to attribute '@{other}'")),
            },
            other => return Err(format!("expected assignment target (@P.x/y/z), found {other:?}")),
        };
        let op = match self.next() {
            Some(Tok::Eq) => AssignOp::Set,
            Some(Tok::PlusEq) => AssignOp::Add,
            Some(Tok::MinusEq) => AssignOp::Sub,
            Some(Tok::StarEq) => AssignOp::Mul,
            Some(Tok::SlashEq) => AssignOp::Div,
            other => return Err(format!("expected assignment operator, found {other:?}")),
        };
        let rhs = self.parse_add()?;
        Ok(Stmt { target, op, rhs })
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::Attr(name)) => {
                let a = match name.as_str() {
                    "P.x" => AttrRef::Px,
                    "P.y" => AttrRef::Py,
                    "P.z" => AttrRef::Pz,
                    "N.x" => AttrRef::Nx,
                    "N.y" => AttrRef::Ny,
                    "N.z" => AttrRef::Nz,
                    "ptnum" => AttrRef::PtNum,
                    "numpt" => AttrRef::NumPt,
                    other => return Err(format!("unknown attribute '@{other}'")),
                };
                Ok(Expr::Attr(a))
            }
            Some(Tok::Ident(name)) => {
                if name.eq_ignore_ascii_case("pi") {
                    return Ok(Expr::Num(PI));
                }
                let (func, expected_args) = match name.as_str() {
                    "sin" => (Func::Sin, 1),
                    "cos" => (Func::Cos, 1),
                    "abs" => (Func::Abs, 1),
                    "sqrt" => (Func::Sqrt, 1),
                    "clamp" => (Func::Clamp, 3),
                    "min" => (Func::Min, 2),
                    "max" => (Func::Max, 2),
                    "pow" => (Func::Pow, 2),
                    other => return Err(format!("unknown function or identifier '{other}'")),
                };
                if !matches!(self.next(), Some(Tok::LParen)) {
                    return Err(format!("expected '(' after function '{name}'"));
                }
                let mut args = Vec::with_capacity(expected_args);
                if !matches!(self.peek(), Some(Tok::RParen)) {
                    loop {
                        args.push(self.parse_add()?);
                        if matches!(self.peek(), Some(Tok::Comma)) {
                            self.next();
                        } else {
                            break;
                        }
                    }
                }
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err(format!("expected ')' after arguments to '{name}'"));
                }
                if args.len() != expected_args {
                    return Err(format!(
                        "function '{name}' expects {expected_args} argument(s), got {}",
                        args.len()
                    ));
                }
                Ok(Expr::Call(func, args))
            }
            Some(Tok::LParen) => {
                let e = self.parse_add()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err("missing closing ')'".into());
                }
                Ok(e)
            }
            other => Err(format!("unexpected token {other:?} in expression")),
        }
    }
}

struct EvalCtx {
    p: Vec3,
    n: Vec3,
    ptnum: f32,
    numpt: f32,
}

fn eval_expr(expr: &Expr, ctx: &EvalCtx) -> f32 {
    match expr {
        Expr::Num(v) => *v,
        Expr::Attr(a) => match a {
            AttrRef::Px => ctx.p.x,
            AttrRef::Py => ctx.p.y,
            AttrRef::Pz => ctx.p.z,
            AttrRef::Nx => ctx.n.x,
            AttrRef::Ny => ctx.n.y,
            AttrRef::Nz => ctx.n.z,
            AttrRef::PtNum => ctx.ptnum,
            AttrRef::NumPt => ctx.numpt,
        },
        Expr::Neg(e) => -eval_expr(e, ctx),
        Expr::BinOp(op, a, b) => {
            let va = eval_expr(a, ctx);
            let vb = eval_expr(b, ctx);
            match op {
                BinOp::Add => va + vb,
                BinOp::Sub => va - vb,
                BinOp::Mul => va * vb,
                BinOp::Div => if vb.abs() > 1e-12 { va / vb } else { 0.0 },
            }
        }
        Expr::Call(f, args) => match f {
            Func::Sin => eval_expr(&args[0], ctx).sin(),
            Func::Cos => eval_expr(&args[0], ctx).cos(),
            Func::Abs => eval_expr(&args[0], ctx).abs(),
            Func::Sqrt => eval_expr(&args[0], ctx).max(0.0).sqrt(),
            Func::Clamp => {
                let x = eval_expr(&args[0], ctx);
                let lo = eval_expr(&args[1], ctx);
                let hi = eval_expr(&args[2], ctx);
                x.clamp(lo.min(hi), lo.max(hi))
            }
            Func::Min => eval_expr(&args[0], ctx).min(eval_expr(&args[1], ctx)),
            Func::Max => eval_expr(&args[0], ctx).max(eval_expr(&args[1], ctx)),
            Func::Pow => eval_expr(&args[0], ctx).powf(eval_expr(&args[1], ctx)),
        },
    }
}

/// Evaluate a mini VEX-style attribute wrangle program on every vertex of `mesh`.
///
/// Supports semicolon-separated assignments to `@P.x`, `@P.y`, `@P.z` using
/// `=`, `+=`, `-=`, `*=`, `/=` and expressions with `+`, `-`, `*`, `/`,
/// parentheses, `sin`, `cos`, `abs`, `sqrt`, `clamp`, `@P.x/y/z`, `@N.x/y/z`,
/// `@ptnum`, and `@numpt`.
///
/// Returns the number of vertices processed.
pub fn wrangle_mesh(mesh: &mut Mesh, expr: &str) -> Result<usize, String> {
    let toks = tokenize(expr)?;
    let mut parser = Parser { toks, pos: 0 };
    let stmts = parser.parse_program()?;

    let normals = mesh.vertex_normals();
    let numpt = mesh.positions.len();
    let numpt_f = numpt as f32;

    for i in 0..numpt {
        let mut ctx = EvalCtx {
            p: mesh.positions[i],
            n: normals.get(i).copied().unwrap_or(Vec3::Z),
            ptnum: i as f32,
            numpt: numpt_f,
        };
        for stmt in &stmts {
            let val = eval_expr(&stmt.rhs, &ctx);
            let slot = match stmt.target {
                TargetComp::Px => &mut ctx.p.x,
                TargetComp::Py => &mut ctx.p.y,
                TargetComp::Pz => &mut ctx.p.z,
            };
            match stmt.op {
                AssignOp::Set => *slot = val,
                AssignOp::Add => *slot += val,
                AssignOp::Sub => *slot -= val,
                AssignOp::Mul => *slot *= val,
                AssignOp::Div => {
                    if val.abs() > 1e-12 {
                        *slot /= val;
                    }
                }
            }
        }
        mesh.positions[i] = ctx.p;
    }

    Ok(numpt)
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_points_respects_poisson_min_distance() {
        let plane = primitives::grid(4, 4, 4.0);
        let min_d = 0.4;
        let cloud = scatter_points(&plane, 40, min_d, 123);
        assert!(cloud.len() >= 15, "expected plenty of scattered points, got {}", cloud.len());
        for i in 0..cloud.len() {
            assert!((cloud.positions[i].z).abs() < 1e-5);
            for j in (i + 1)..cloud.len() {
                let d = cloud.positions[i].distance(cloud.positions[j]);
                assert!(d >= min_d - 1e-5, "points {i} and {j} closer than min_distance: {d}");
            }
        }
    }

    #[test]
    fn copy_to_points_instances_with_scale_and_normal() {
        let inst = primitives::cube(1.0);
        let mut pts = PointCloud::new();
        pts.push(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, 1.0, [1.0, 1.0, 1.0]);
        pts.push(Vec3::new(5.0, 0.0, 0.0), Vec3::X, 2.0, [1.0, 1.0, 1.0]);

        let merged = copy_to_points(&inst, &pts);
        assert_eq!(merged.vertex_count(), inst.vertex_count() * 2);
        assert_eq!(merged.face_count(), inst.face_count() * 2);
        assert!(merged.validate().is_ok());

        // Second cube has scale 2.0 (volume 8.0), first has volume 1.0 -> total 9.0.
        assert!((merged.volume() - 9.0).abs() < 1e-3, "merged volume {}", merged.volume());
    }

    #[test]
    fn vdb_sdf_boolean_and_smooth_union_extract_valid_mesh() {
        let bounds = Aabb { min: Vec3::splat(-2.0), max: Vec3::splat(2.0) };
        let mut a = VdbSdfGrid::from_bounds(bounds, 0.2, 2);
        let mut b = a.clone();
        a.eval_sphere(Vec3::new(-0.5, 0.0, 0.0), 1.0);
        b.eval_sphere(Vec3::new(0.5, 0.0, 0.0), 1.0);

        let blended = a.smooth_union(&b, 0.4);
        let mesh = blended.to_mesh_marching_cubes(0.0);
        assert!(mesh.face_count() > 100);
        assert!(mesh.validate().is_ok());
        assert!(mesh.volume() > 4.0, "smooth union volume should be > single sphere: {}", mesh.volume());

        // Subtraction should reduce volume compared to single sphere.
        let single_vol = a.to_mesh_marching_cubes(0.0).volume();
        let carved = a.subtract(&b);
        let carved_vol = carved.to_mesh_marching_cubes(0.0).volume();
        assert!(carved_vol > 0.5 && carved_vol < single_vol);

        // Capsule & box evaluation sanity.
        let mut cap = VdbSdfGrid::from_bounds(bounds, 0.25, 2);
        cap.eval_capsule(Vec3::new(0.0, 0.0, -0.8), Vec3::new(0.0, 0.0, 0.8), 0.5);
        assert!(cap.to_mesh_marching_cubes(0.0).volume() > 0.5);

        let mut bx = VdbSdfGrid::from_mesh_bounds(&primitives::cube(2.0), 0.25, 2);
        bx.eval_box(Vec3::ZERO, Vec3::splat(0.8));
        assert!(bx.to_mesh_marching_cubes(0.0).volume() > 3.0);
    }

    #[test]
    fn curve_sweep_and_poly_wire_generate_valid_geometry() {
        // Circular profile swept along a 3D helix.
        let profile: Vec<Vec2> = (0..8)
            .map(|i| {
                let a = TAU * i as f32 / 8.0;
                Vec2::new(0.2 * a.cos(), 0.2 * a.sin())
            })
            .collect();
        let path: Vec<Vec3> = (0..16)
            .map(|i| {
                let t = i as f32 * 0.4;
                Vec3::new(t.cos(), t.sin(), t * 0.3)
            })
            .collect();

        let swept = curve_sweep(&path, &profile, false, true);
        assert_eq!(swept.face_count(), 15 * 8);
        assert!(swept.validate().is_ok());

        // Branching Y-junction poly_wire.
        let pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 2.0),
            Vec3::new(-1.0, 0.0, 2.0),
        ];
        let edges = vec![(0, 1), (1, 2), (1, 3)];
        let wire = poly_wire(&pts, &edges, 0.15, 8);
        assert!(wire.face_count() > 50);
        assert!(wire.validate().is_ok());
    }

    #[test]
    fn wrangle_mesh_evaluates_vex_expressions() {
        let mut grid = primitives::grid(4, 4, 2.0);
        let orig = grid.positions.clone();
        let count = wrangle_mesh(
            &mut grid,
            "@P.z += sin(@P.x * 3.0) * 0.25; @P.x = @P.x * 1.5; @P.y -= clamp(cos(@P.y), -0.5, 0.5) * 0.1;",
        )
        .expect("wrangle should parse and run");
        assert_eq!(count, orig.len());

        for (i, (before, after)) in orig.iter().zip(&grid.positions).enumerate() {
            let expected_z = before.z + (before.x * 3.0).sin() * 0.25;
            let expected_x = before.x * 1.5;
            let expected_y = before.y - before.y.cos().clamp(-0.5, 0.5) * 0.1;
            assert!((after.x - expected_x).abs() < 1e-5, "v{i} x mismatch");
            assert!((after.y - expected_y).abs() < 1e-5, "v{i} y mismatch");
            assert!((after.z - expected_z).abs() < 1e-5, "v{i} z mismatch");
        }

        // Test @ptnum, @numpt, @N, abs, sqrt, and error handling.
        let mut cube = primitives::cube(2.0);
        wrangle_mesh(&mut cube, "@P.z += @N.z * sqrt(abs(@ptnum / @numpt));").unwrap();
        assert!(wrangle_mesh(&mut cube, "@bad = 1.0;").is_err());
        assert!(wrangle_mesh(&mut cube, "@P.x = sin(1.0, 2.0);").is_err());
    }
}

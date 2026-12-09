// SPDX-License-Identifier: GPL-3.0-only
//! Retopology & Field-Aligned Quad Auto-Remesher (Pillar 2 for Polymour).
//!
//! Provides:
//! 1. [`SurfaceTarget`] / [`SurfaceHit`]: SAH/median-split triangle BVH for exact
//!    closest-point queries, raycasting, and surface snapping.
//! 2. [`PolyQuiltSession`] / [`QuiltGesture`]: stateful gesture-based retopology
//!    (snapped quad creation, single-gesture edge extrude, quad knife split,
//!    tangential surface-constrained Laplacian relaxation).
//! 3. RetopoFlow operators: [`contours_ring`], [`contours_bridge`],
//!    [`poly_strips`], and [`strokes_bridge`].
//! 4. Field-aligned quad auto-remesher: [`quad_remesh`] with 4-RoSy orientation
//!    field smoothing, periodic position field optimization, field-aligned quad
//!    extraction, tangential relaxation, and surface error reporting.

use crate::math::{Aabb, Mat3, Quat, Vec3};
use crate::mesh::{edge_key, Face, Mesh};
use std::collections::{HashMap, HashSet};

// ===========================================================================
// 1. Fast Triangle BVH Surface-Snapping Engine
// ===========================================================================

/// Result of a closest-point or raycast query against a [`SurfaceTarget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceHit {
    /// Hit or closest point on the target surface.
    pub point: Vec3,
    /// Unit surface normal (barycentric-interpolated smooth normal, falling back
    /// to geometric triangle normal).
    pub normal: Vec3,
    /// Source polygon face index in the target [`Mesh`].
    pub face: u32,
    /// Euclidean distance from query point (or ray parameter `t` for raycast).
    pub distance: f32,
    /// Barycentric coordinates `[w0, w1, w2]` on the hit triangle.
    pub barycentric: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct BvhTri {
    verts: [u32; 3],
    face: u32,
    bounds: Aabb,
    centroid: Vec3,
    geo_normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    left: u32,
    right: u32,
    first: u32,
    count: u32,
}

/// BVH-accelerated triangulated surface for fast snapping, closest-point, and
/// raycast queries.
#[derive(Clone, Debug)]
pub struct SurfaceTarget {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

impl SurfaceTarget {
    /// Build a BVH over the triangulated target [`Mesh`].
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let positions = mesh.positions.clone();
        let normals = mesh.vertex_normals();
        let raw_tris = mesh.triangulate();
        let mut tris = Vec::with_capacity(raw_tris.len());
        for t in raw_tris {
            let p0 = positions[t.verts[0] as usize];
            let p1 = positions[t.verts[1] as usize];
            let p2 = positions[t.verts[2] as usize];
            let mut bounds = Aabb::EMPTY;
            bounds.grow(p0);
            bounds.grow(p1);
            bounds.grow(p2);
            let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
            let geo_normal = (p1 - p0).cross(p2 - p0).normalize();
            tris.push(BvhTri {
                verts: t.verts,
                face: t.face,
                bounds,
                centroid,
                geo_normal,
            });
        }
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            let total = tris.len();
            nodes.reserve(total * 2);
            build_bvh_recursive(&mut tris, &mut nodes, 0, total);
        }
        Self { positions, normals, tris, nodes }
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes.first().map_or(Aabb::EMPTY, |n| n.bounds)
    }

    /// Exact closest point on the target surface with barycentric-interpolated
    /// smooth normal, source face index, and Euclidean distance.
    pub fn closest_point(&self, p: Vec3) -> SurfaceHit {
        self.closest_point_internal(p).0
    }

    /// Closest point plus a robust signed-distance pseudo-normal (geometric
    /// normal for triangle interior hits, smooth normal on edges/vertices).
    fn closest_point_internal(&self, p: Vec3) -> (SurfaceHit, Vec3) {
        if self.nodes.is_empty() {
            let hit = SurfaceHit {
                point: p,
                normal: Vec3::Z,
                face: 0,
                distance: f32::INFINITY,
                barycentric: [1.0, 0.0, 0.0],
            };
            return (hit, Vec3::Z);
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best_pt = p;
        let mut best_bary = [1.0f32, 0.0, 0.0];
        let mut best_tri = 0usize;

        let mut stack = Vec::with_capacity(64);
        stack.push(0u32);

        while let Some(ni) = stack.pop() {
            let node = self.nodes[ni as usize];
            if aabb_distance_sq(&node.bounds, p) >= best_dist_sq {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    let a = self.positions[tri.verts[0] as usize];
                    let b = self.positions[tri.verts[1] as usize];
                    let c = self.positions[tri.verts[2] as usize];
                    let (q, bary) = closest_point_on_triangle(p, a, b, c);
                    let d2 = (p - q).length_squared();
                    if d2 < best_dist_sq {
                        best_dist_sq = d2;
                        best_pt = q;
                        best_bary = bary;
                        best_tri = ti;
                    }
                }
            } else {
                let dl = aabb_distance_sq(&self.nodes[node.left as usize].bounds, p);
                let dr = aabb_distance_sq(&self.nodes[node.right as usize].bounds, p);
                if dl < dr {
                    if dr < best_dist_sq {
                        stack.push(node.right);
                    }
                    if dl < best_dist_sq {
                        stack.push(node.left);
                    }
                } else {
                    if dl < best_dist_sq {
                        stack.push(node.left);
                    }
                    if dr < best_dist_sq {
                        stack.push(node.right);
                    }
                }
            }
        }

        let tri = &self.tris[best_tri];
        let smooth_n = self.interpolated_normal(tri, best_bary);
        let is_interior = best_bary[0] > 1e-4 && best_bary[1] > 1e-4 && best_bary[2] > 1e-4;
        let sign_n = if is_interior && tri.geo_normal.length_squared() > 1e-12 {
            tri.geo_normal
        } else {
            smooth_n
        };

        let hit = SurfaceHit {
            point: best_pt,
            normal: smooth_n,
            face: tri.face,
            distance: best_dist_sq.sqrt(),
            barycentric: best_bary,
        };
        (hit, sign_n)
    }

    /// Cast a ray from `origin` in direction `dir` against the target surface.
    pub fn raycast(&self, origin: Vec3, dir: Vec3) -> Option<SurfaceHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let d = dir.normalize();
        if d.length_squared() < 1e-12 {
            return None;
        }

        let mut best_t = f32::INFINITY;
        let mut best_bary = [1.0f32, 0.0, 0.0];
        let mut best_tri = None;

        let mut stack = Vec::with_capacity(64);
        if ray_aabb_hit(&self.nodes[0].bounds, origin, d, best_t).is_some() {
            stack.push(0u32);
        }

        while let Some(ni) = stack.pop() {
            let node = self.nodes[ni as usize];
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    let a = self.positions[tri.verts[0] as usize];
                    let b = self.positions[tri.verts[1] as usize];
                    let c = self.positions[tri.verts[2] as usize];
                    if let Some((t, bary)) = ray_triangle_hit(origin, d, a, b, c) {
                        if t >= 0.0 && t < best_t {
                            best_t = t;
                            best_bary = bary;
                            best_tri = Some(ti);
                        }
                    }
                }
            } else {
                let tl = ray_aabb_hit(&self.nodes[node.left as usize].bounds, origin, d, best_t);
                let tr = ray_aabb_hit(&self.nodes[node.right as usize].bounds, origin, d, best_t);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl < dr {
                            stack.push(node.right);
                            stack.push(node.left);
                        } else {
                            stack.push(node.left);
                            stack.push(node.right);
                        }
                    }
                    (Some(_), None) => stack.push(node.left),
                    (None, Some(_)) => stack.push(node.right),
                    (None, None) => {}
                }
            }
        }

        let ti = best_tri?;
        let tri = &self.tris[ti];
        let point = origin + d * best_t;
        let normal = self.interpolated_normal(tri, best_bary);
        Some(SurfaceHit {
            point,
            normal,
            face: tri.face,
            distance: best_t,
            barycentric: best_bary,
        })
    }

    /// Snap a 3D point onto the target surface, displaced along the surface
    /// normal by `offset`.
    pub fn snap_point(&self, p: Vec3, offset: f32) -> Vec3 {
        if self.is_empty() {
            return p;
        }
        let hit = self.closest_point(p);
        hit.point + hit.normal * offset
    }

    /// Snap every vertex of `retopo` onto the target surface with normal `offset`.
    pub fn snap_mesh(&self, retopo: &mut Mesh, offset: f32) {
        if self.is_empty() {
            return;
        }
        for p in &mut retopo.positions {
            *p = self.snap_point(*p, offset);
        }
    }

    /// Signed distance estimate (negative inside a closed outward-facing mesh,
    /// positive outside).
    fn signed_distance(&self, p: Vec3) -> f32 {
        let (hit, sign_n) = self.closest_point_internal(p);
        let d = p - hit.point;
        if d.dot(sign_n) < 0.0 { -hit.distance } else { hit.distance }
    }

    fn interpolated_normal(&self, tri: &BvhTri, bary: [f32; 3]) -> Vec3 {
        let n0 = self.normals[tri.verts[0] as usize];
        let n1 = self.normals[tri.verts[1] as usize];
        let n2 = self.normals[tri.verts[2] as usize];
        let n = n0 * bary[0] + n1 * bary[1] + n2 * bary[2];
        if n.length_squared() > 1e-12 {
            n.normalize()
        } else if tri.geo_normal.length_squared() > 1e-12 {
            tri.geo_normal
        } else {
            Vec3::Z
        }
    }
}

fn build_bvh_recursive(tris: &mut [BvhTri], nodes: &mut Vec<BvhNode>, first: usize, count: usize) -> u32 {
    let node_idx = nodes.len() as u32;
    let mut bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    for tri in &tris[first..first + count] {
        bounds = bounds.union(tri.bounds);
        centroid_bounds.grow(tri.centroid);
    }

    nodes.push(BvhNode {
        bounds,
        left: 0,
        right: 0,
        first: first as u32,
        count: count as u32,
    });

    const LEAF_MAX: usize = 4;
    if count <= LEAF_MAX {
        return node_idx;
    }

    let extent = centroid_bounds.size();
    if extent.max_elem() < 1e-7 {
        return node_idx;
    }

    // Binned SAH across all 3 axes.
    const BINS: usize = 8;
    let parent_area = bounds.surface_area().max(1e-12);
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0f32;

    for axis in 0..3 {
        let axis_min = centroid_bounds.min[axis];
        let axis_extent = extent[axis];
        if axis_extent < 1e-7 {
            continue;
        }
        let mut bin_bounds = [Aabb::EMPTY; BINS];
        let mut bin_counts = [0usize; BINS];
        let inv_extent = BINS as f32 / axis_extent;

        for tri in &tris[first..first + count] {
            let b = (((tri.centroid[axis] - axis_min) * inv_extent) as usize).min(BINS - 1);
            bin_counts[b] += 1;
            bin_bounds[b] = bin_bounds[b].union(tri.bounds);
        }

        let mut left_area = [0.0f32; BINS - 1];
        let mut left_count = [0usize; BINS - 1];
        let mut acc_box = Aabb::EMPTY;
        let mut acc_cnt = 0usize;
        for i in 0..BINS - 1 {
            acc_box = acc_box.union(bin_bounds[i]);
            acc_cnt += bin_counts[i];
            left_area[i] = acc_box.surface_area();
            left_count[i] = acc_cnt;
        }

        let mut right_box = Aabb::EMPTY;
        let mut right_cnt = 0usize;
        for i in (0..BINS - 1).rev() {
            right_box = right_box.union(bin_bounds[i + 1]);
            right_cnt += bin_counts[i + 1];
            if left_count[i] == 0 || right_cnt == 0 {
                continue;
            }
            let cost = 1.0
                + (left_area[i] * left_count[i] as f32 + right_box.surface_area() * right_cnt as f32)
                    / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = axis_min + axis_extent * ((i + 1) as f32 / BINS as f32);
            }
        }
    }

    let mid = if best_cost.is_finite() {
        let slice = &mut tris[first..first + count];
        let mut i = 0usize;
        let mut j = slice.len();
        while i < j {
            if slice[i].centroid[best_axis] < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                slice.swap(i, j);
            }
        }
        if i == 0 || i == count {
            // Fallback to median split.
            let axis = longest_axis(extent);
            let m = count / 2;
            slice.select_nth_unstable_by(m, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
            first + m
        } else {
            first + i
        }
    } else {
        let axis = longest_axis(extent);
        let m = count / 2;
        let slice = &mut tris[first..first + count];
        slice.select_nth_unstable_by(m, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
        first + m
    };

    let left = build_bvh_recursive(tris, nodes, first, mid - first);
    let right = build_bvh_recursive(tris, nodes, mid, first + count - mid);
    nodes[node_idx as usize].left = left;
    nodes[node_idx as usize].right = right;
    nodes[node_idx as usize].count = 0;
    node_idx
}

fn longest_axis(v: Vec3) -> usize {
    if v.x >= v.y && v.x >= v.z {
        0
    } else if v.y >= v.z {
        1
    } else {
        2
    }
}

fn aabb_distance_sq(b: &Aabb, p: Vec3) -> f32 {
    let dx = (b.min.x - p.x).max(0.0).max(p.x - b.max.x);
    let dy = (b.min.y - p.y).max(0.0).max(p.y - b.max.y);
    let dz = (b.min.z - p.z).max(0.0).max(p.z - b.max.z);
    dx * dx + dy * dy + dz * dz
}

fn ray_aabb_hit(b: &Aabb, origin: Vec3, dir: Vec3, max_t: f32) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for axis in 0..3 {
        let d = dir[axis];
        let o = origin[axis];
        let bmin = b.min[axis];
        let bmax = b.max[axis];
        if d.abs() < 1e-20 {
            if o < bmin || o > bmax {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (bmin - o) * inv;
            let mut t2 = (bmax - o) * inv;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Möller–Trumbore ray-triangle intersection (double-sided).
fn ray_triangle_hit(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, [f32; 3])> {
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = origin - a;
    let u = inv_det * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    if t < 0.0 {
        return None;
    }
    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0 - u);
    let w = (1.0 - u - v).max(0.0);
    Some((t, [w, u, v]))
}

/// Exact closest point on triangle `(a, b, c)` to point `p` with barycentric
/// coordinates `[w0, w1, w2]` (Ericson, Real-Time Collision Detection).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-20 { d1 / denom } else { 0.0 };
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-20 { d2 / denom } else { 0.0 };
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-20 { (d4 - d3) / denom } else { 0.0 };
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }

    let denom = va + vb + vc;
    if denom.abs() <= 1e-20 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    let u = (1.0 - v - w).max(0.0);
    (a + ab * v + ac * w, [u, v, w])
}

// ===========================================================================
// 2. PolyQuilt Gesture Retopology Session
// ===========================================================================

/// High-level interactive gesture command for [`PolyQuiltSession`].
#[derive(Clone, Debug, PartialEq)]
pub enum QuiltGesture {
    AddQuad([Vec3; 4]),
    ExtrudeEdge { a: u32, b: u32, drag_to: Vec3 },
    KnifeSplitQuad { face_idx: u32, split_u: bool },
    Relax { verts: Vec<u32>, iterations: usize, strength: f32 },
}

/// Stateful gesture-based retopology tool holding the in-progress retopo mesh,
/// normal offset, and vertex-welding snap radius.
#[derive(Clone, Debug)]
pub struct PolyQuiltSession {
    pub mesh: Mesh,
    pub surface_offset: f32,
    pub snap_radius: f32,
    pub pin_boundary_on_relax: bool,
}

impl Default for PolyQuiltSession {
    fn default() -> Self {
        Self {
            mesh: Mesh::new(),
            surface_offset: 0.0,
            snap_radius: 1e-3,
            pin_boundary_on_relax: true,
        }
    }
}

impl PolyQuiltSession {
    pub fn new(surface_offset: f32, snap_radius: f32) -> Self {
        Self {
            mesh: Mesh::new(),
            surface_offset,
            snap_radius: snap_radius.max(0.0),
            pin_boundary_on_relax: true,
        }
    }

    pub fn with_mesh(mesh: Mesh, surface_offset: f32, snap_radius: f32) -> Self {
        Self {
            mesh,
            surface_offset,
            snap_radius: snap_radius.max(0.0),
            pin_boundary_on_relax: true,
        }
    }

    /// Execute a [`QuiltGesture`] against `target`.
    pub fn apply(&mut self, target: &SurfaceTarget, gesture: QuiltGesture) -> bool {
        match gesture {
            QuiltGesture::AddQuad(pts) => {
                self.add_quad_snapped(target, pts);
                true
            }
            QuiltGesture::ExtrudeEdge { a, b, drag_to } => {
                self.extrude_edge_snapped(target, a, b, drag_to).is_some()
            }
            QuiltGesture::KnifeSplitQuad { face_idx, split_u } => {
                self.knife_split_quad(target, face_idx, split_u)
            }
            QuiltGesture::Relax { verts, iterations, strength } => {
                self.relax_vertices(target, &verts, iterations, strength);
                true
            }
        }
    }

    fn find_or_add_snapped(&mut self, target: &SurfaceTarget, p: Vec3) -> u32 {
        let snapped = target.snap_point(p, self.surface_offset);
        if self.snap_radius > 0.0 {
            let r2 = self.snap_radius * self.snap_radius;
            let mut best = None;
            let mut best_d2 = r2;
            for (i, &existing) in self.mesh.positions.iter().enumerate() {
                let d2 = (existing - snapped).length_squared();
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best = Some(i as u32);
                }
            }
            if let Some(v) = best {
                return v;
            }
        }
        self.mesh.add_vertex(snapped)
    }

    /// Snap 4 corner points onto `target` (welding to existing vertices within
    /// `snap_radius`), enforce outward winding matching the target surface
    /// normal, and add the resulting quad face.
    pub fn add_quad_snapped(&mut self, target: &SurfaceTarget, pts: [Vec3; 4]) -> u32 {
        let mut verts = [0u32; 4];
        for i in 0..4 {
            verts[i] = self.find_or_add_snapped(target, pts[i]);
        }
        orient_quad_outward(&self.mesh.positions, target, &mut verts);
        self.mesh.add_face(&verts)
    }

    /// Single-gesture edge extrude along `target`: drags edge `(a, b)` toward
    /// `drag_to`, snaps the two new corners onto `target`, welds within
    /// `snap_radius`, enforces outward winding, and adds the new quad.
    pub fn extrude_edge_snapped(
        &mut self,
        target: &SurfaceTarget,
        a: u32,
        b: u32,
        drag_to: Vec3,
    ) -> Option<u32> {
        let n = self.mesh.positions.len() as u32;
        if a == b || a >= n || b >= n {
            return None;
        }
        let pa = self.mesh.positions[a as usize];
        let pb = self.mesh.positions[b as usize];
        let mid = (pa + pb) * 0.5;
        let drag_snapped = target.snap_point(drag_to, self.surface_offset);
        let delta = drag_snapped - mid;
        if delta.length_squared() < 1e-12 {
            return None;
        }

        let c = self.find_or_add_snapped(target, pb + delta);
        let d = self.find_or_add_snapped(target, pa + delta);
        if c == a || c == b || d == a || d == b || c == d {
            return None;
        }

        let mut verts = [a, b, c, d];
        orient_quad_outward(&self.mesh.positions, target, &mut verts);
        Some(self.mesh.add_face(&verts))
    }

    /// Split quad `face_idx` along U (`split_u == true`, splitting edges 0-1 and
    /// 2-3) or V (`split_u == false`, splitting edges 1-2 and 3-0), re-snapping
    /// the new edge midpoints onto `target`.
    pub fn knife_split_quad(&mut self, target: &SurfaceTarget, face_idx: u32, split_u: bool) -> bool {
        let fi = face_idx as usize;
        if fi >= self.mesh.faces.len() || self.mesh.faces[fi].verts.len() != 4 {
            return false;
        }
        let [v0, v1, v2, v3] = [
            self.mesh.faces[fi].verts[0],
            self.mesh.faces[fi].verts[1],
            self.mesh.faces[fi].verts[2],
            self.mesh.faces[fi].verts[3],
        ];
        let [p0, p1, p2, p3] = [
            self.mesh.positions[v0 as usize],
            self.mesh.positions[v1 as usize],
            self.mesh.positions[v2 as usize],
            self.mesh.positions[v3 as usize],
        ];

        let (mut q1, mut q2) = if split_u {
            let m01 = self.find_or_add_snapped(target, (p0 + p1) * 0.5);
            let m23 = self.find_or_add_snapped(target, (p2 + p3) * 0.5);
            ([v0, m01, m23, v3], [m01, v1, v2, m23])
        } else {
            let m12 = self.find_or_add_snapped(target, (p1 + p2) * 0.5);
            let m30 = self.find_or_add_snapped(target, (p3 + p0) * 0.5);
            ([v0, v1, m12, m30], [m30, m12, v2, v3])
        };

        orient_quad_outward(&self.mesh.positions, target, &mut q1);
        orient_quad_outward(&self.mesh.positions, target, &mut q2);

        self.mesh.faces[fi].verts = q1.to_vec();
        self.mesh.faces[fi].uvs.clear();
        self.mesh.add_face(&q2);
        true
    }

    /// Tangential surface-constrained umbrella/Laplacian vertex relaxation.
    /// Moves each listed vertex toward its 1-ring neighbor centroid projected
    /// onto the local tangent plane, then re-projects onto `target` with
    /// `self.surface_offset`. Boundary vertices remain pinned when
    /// `self.pin_boundary_on_relax` is true.
    pub fn relax_vertices(
        &mut self,
        target: &SurfaceTarget,
        verts: &[u32],
        iterations: usize,
        strength: f32,
    ) {
        relax_mesh_vertices(
            &mut self.mesh,
            target,
            verts,
            iterations,
            strength,
            self.surface_offset,
            self.pin_boundary_on_relax,
        );
    }
}

fn orient_quad_outward(positions: &[Vec3], target: &SurfaceTarget, verts: &mut [u32; 4]) {
    if target.is_empty() {
        return;
    }
    let p0 = positions[verts[0] as usize];
    let p1 = positions[verts[1] as usize];
    let p2 = positions[verts[2] as usize];
    let p3 = positions[verts[3] as usize];
    let center = (p0 + p1 + p2 + p3) * 0.25;
    let quad_n = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
    let target_n = target.closest_point(center).normal;
    if quad_n.dot(target_n) < 0.0 {
        verts.reverse();
    }
}

fn build_adjacency_and_boundary(mesh: &Mesh) -> (Vec<Vec<u32>>, Vec<bool>) {
    let n = mesh.positions.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for f in &mesh.faces {
        for (a, b) in f.edges() {
            if a == b {
                continue;
            }
            adj[a as usize].push(b);
            adj[b as usize].push(a);
            *edge_counts.entry(edge_key(a, b)).or_insert(0) += 1;
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut is_boundary = vec![false; n];
    for ((a, b), count) in edge_counts {
        if count == 1 {
            is_boundary[a as usize] = true;
            is_boundary[b as usize] = true;
        }
    }
    (adj, is_boundary)
}

fn relax_mesh_vertices(
    mesh: &mut Mesh,
    target: &SurfaceTarget,
    verts: &[u32],
    iterations: usize,
    strength: f32,
    offset: f32,
    pin_boundary: bool,
) {
    if verts.is_empty() || iterations == 0 || target.is_empty() {
        return;
    }
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let (adj, is_boundary) = build_adjacency_and_boundary(mesh);
    let n = mesh.positions.len();

    for _ in 0..iterations {
        let mut updates: Vec<(usize, Vec3)> = Vec::with_capacity(verts.len());
        for &vi in verts {
            let i = vi as usize;
            if i >= n || adj[i].is_empty() || (pin_boundary && is_boundary[i]) {
                continue;
            }
            let mut centroid = Vec3::ZERO;
            for &nb in &adj[i] {
                centroid += mesh.positions[nb as usize];
            }
            centroid = centroid / adj[i].len() as f32;

            let p = mesh.positions[i];
            let hit = target.closest_point(p);
            let delta = centroid - p;
            let tangential = delta - hit.normal * delta.dot(hit.normal);
            let candidate = p + tangential * strength;
            updates.push((i, target.snap_point(candidate, offset)));
        }
        for (i, pos) in updates {
            mesh.positions[i] = pos;
        }
    }
}

// ===========================================================================
// 3. RetopoFlow Core Operators
// ===========================================================================

/// Slice `target` with the plane `(plane_origin, plane_normal)` and resample the
/// resulting closed contour loop uniformly into `segments` points snapped onto
/// `target` with `offset`.
pub fn contours_ring(
    target: &SurfaceTarget,
    plane_origin: Vec3,
    plane_normal: Vec3,
    segments: u32,
    offset: f32,
) -> Vec<Vec3> {
    if target.is_empty() {
        return Vec::new();
    }
    let n = plane_normal.normalize();
    if n.length_squared() < 1e-12 {
        return Vec::new();
    }
    let segments = segments.max(3) as usize;

    // Intersect every triangle with the plane.
    let mut segs: Vec<(Vec3, Vec3)> = Vec::new();
    for tri in &target.tris {
        let p = [
            target.positions[tri.verts[0] as usize],
            target.positions[tri.verts[1] as usize],
            target.positions[tri.verts[2] as usize],
        ];
        // Slight perturbation avoids ambiguous exact-zero vertex hits on shared edges.
        let d = [
            (p[0] - plane_origin).dot(n),
            (p[1] - plane_origin).dot(n),
            (p[2] - plane_origin).dot(n),
        ];
        let mut pts = [Vec3::ZERO; 2];
        let mut cnt = 0usize;
        for e in 0..3 {
            let i0 = e;
            let i1 = (e + 1) % 3;
            let d0 = if d[i0].abs() < 1e-7 { 1e-7 } else { d[i0] };
            let d1 = if d[i1].abs() < 1e-7 { 1e-7 } else { d[i1] };
            if (d0 > 0.0) != (d1 > 0.0) {
                let t = d0 / (d0 - d1);
                if cnt < 2 {
                    pts[cnt] = p[i0].lerp(p[i1], t);
                    cnt += 1;
                }
            }
        }
        if cnt == 2 && pts[0].distance(pts[1]) > 1e-7 {
            segs.push((pts[0], pts[1]));
        }
    }

    if segs.is_empty() {
        return Vec::new();
    }

    // Chain segments into polylines.
    let diag = target.bounds().size().length().max(1.0);
    let tol = (1e-3 * diag).max(1e-5);
    let loops = chain_segments(&segs, tol);
    if loops.is_empty() {
        return Vec::new();
    }

    // Pick the closed loop closest to plane_origin (fallback to longest loop).
    let mut best_loop = &loops[0].0;
    let mut best_closed = loops[0].1;
    let mut best_score = loop_distance_to_point(&loops[0].0, plane_origin);
    for (pts, closed) in &loops[1..] {
        let score = loop_distance_to_point(pts, plane_origin);
        let better = (*closed && !best_closed)
            || (*closed == best_closed && score < best_score);
        if better {
            best_loop = pts;
            best_closed = *closed;
            best_score = score;
        }
    }

    let mut ordered = best_loop.clone();
    if ordered.len() < 3 {
        return Vec::new();
    }

    // Enforce consistent CCW winding around plane_normal.
    let u = n.any_orthonormal();
    let v = n.cross(u);
    let mut signed_area = 0.0f32;
    for i in 0..ordered.len() {
        let a = ordered[i] - plane_origin;
        let b = ordered[(i + 1) % ordered.len()] - plane_origin;
        signed_area += a.dot(u) * b.dot(v) - a.dot(v) * b.dot(u);
    }
    if signed_area < 0.0 {
        ordered.reverse();
    }

    // Resample uniformly around the closed loop and snap to surface.
    let resampled = resample_closed_loop(&ordered, segments);
    resampled
        .into_iter()
        .map(|p| target.snap_point(p, offset))
        .collect()
}

/// Bridge two closed contour rings of equal length into a clean loop of quads.
/// Automatically aligns ring rotation/reversal to minimize twist and ensures
/// outward-facing quad normals.
pub fn contours_bridge(mesh: &mut Mesh, ring_a: &[u32], ring_b: &[u32]) -> Vec<u32> {
    let n = ring_a.len();
    if n < 3 || ring_b.len() != n {
        return Vec::new();
    }
    let max_v = mesh.positions.len() as u32;
    if ring_a.iter().chain(ring_b.iter()).any(|&v| v >= max_v) {
        return Vec::new();
    }

    // Find optimal shift and direction for ring_b to minimize twist.
    let mut best_cost = f32::INFINITY;
    let mut best_b: Vec<u32> = ring_b.to_vec();

    for rev in [false, true] {
        let mut candidate: Vec<u32> = ring_b.to_vec();
        if rev {
            candidate.reverse();
        }
        for shift in 0..n {
            let mut cost = 0.0f32;
            for i in 0..n {
                let pa = mesh.positions[ring_a[i] as usize];
                let pb = mesh.positions[candidate[(i + shift) % n] as usize];
                cost += (pa - pb).length_squared();
            }
            if cost < best_cost {
                best_cost = cost;
                best_b = (0..n).map(|i| candidate[(i + shift) % n]).collect();
            }
        }
    }

    // Determine outward orientation relative to the tube centerline.
    let center_a = ring_a.iter().fold(Vec3::ZERO, |acc, &v| acc + mesh.positions[v as usize]) / n as f32;
    let center_b = best_b.iter().fold(Vec3::ZERO, |acc, &v| acc + mesh.positions[v as usize]) / n as f32;
    let mid_center = (center_a + center_b) * 0.5;

    let mut outward_score = 0.0f32;
    for i in 0..n {
        let j = (i + 1) % n;
        let p0 = mesh.positions[ring_a[i] as usize];
        let p1 = mesh.positions[ring_a[j] as usize];
        let p2 = mesh.positions[best_b[j] as usize];
        let p3 = mesh.positions[best_b[i] as usize];
        let fc = (p0 + p1 + p2 + p3) * 0.25;
        let fn_ = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
        outward_score += fn_.dot(fc - mid_center);
    }
    let flip = outward_score < 0.0;

    let mut created = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let verts = if flip {
            [ring_a[j], ring_a[i], best_b[i], best_b[j]]
        } else {
            [ring_a[i], ring_a[j], best_b[j], best_b[i]]
        };
        created.push(mesh.add_face(&verts));
    }
    created
}

/// Resample a 3D `stroke` onto `target` and build a surface-normal-aligned quad
/// strip of `segments` quads and total width `width` snapped onto `target`.
pub fn poly_strips(
    target: &SurfaceTarget,
    stroke: &[Vec3],
    width: f32,
    segments: u32,
    offset: f32,
) -> Mesh {
    let mut out = Mesh::new();
    if target.is_empty() || stroke.len() < 2 || width <= 0.0 {
        return out;
    }
    let segments = segments.max(1) as usize;
    let snapped_stroke: Vec<Vec3> = stroke.iter().map(|&p| target.snap_point(p, offset)).collect();
    let spine: Vec<Vec3> = resample_open_polyline(&snapped_stroke, segments + 1)
        .into_iter()
        .map(|p| target.snap_point(p, offset))
        .collect();
    if spine.len() < 2 {
        return out;
    }

    let half_w = width * 0.5;
    let mut prev_b = Vec3::ZERO;
    let mut left_ids = Vec::with_capacity(spine.len());
    let mut right_ids = Vec::with_capacity(spine.len());

    for i in 0..spine.len() {
        let p = spine[i];
        let hit = target.closest_point(p);
        let n = hit.normal;
        let raw_t = if i == 0 {
            spine[1] - spine[0]
        } else if i + 1 == spine.len() {
            spine[i] - spine[i - 1]
        } else {
            spine[i + 1] - spine[i - 1]
        };
        let mut t = (raw_t - n * raw_t.dot(n)).normalize();
        if t.length_squared() < 1e-12 {
            t = n.any_orthonormal();
        }
        let mut b = n.cross(t).normalize();
        if b.length_squared() < 1e-12 {
            b = n.any_orthonormal();
        }
        if i > 0 && b.dot(prev_b) < 0.0 {
            b = -b;
        }
        prev_b = b;

        let lp = target.snap_point(p - b * half_w, offset);
        let rp = target.snap_point(p + b * half_w, offset);
        left_ids.push(out.add_vertex(lp));
        right_ids.push(out.add_vertex(rp));
    }

    // Determine consistent strip orientation against target surface normals.
    let mut orient_sum = 0.0f32;
    for i in 0..spine.len() - 1 {
        let p0 = out.positions[left_ids[i] as usize];
        let p1 = out.positions[right_ids[i] as usize];
        let p2 = out.positions[right_ids[i + 1] as usize];
        let p3 = out.positions[left_ids[i + 1] as usize];
        let fc = (p0 + p1 + p2 + p3) * 0.25;
        let fn_ = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
        orient_sum += fn_.dot(target.closest_point(fc).normal);
    }
    let flip = orient_sum < 0.0;

    for i in 0..spine.len() - 1 {
        let verts = if flip {
            [left_ids[i], left_ids[i + 1], right_ids[i + 1], right_ids[i]]
        } else {
            [left_ids[i], right_ids[i], right_ids[i + 1], left_ids[i + 1]]
        };
        out.add_face(&verts);
    }

    out
}

/// Generate a surface-snapped quad grid bridging an existing `boundary_chain`
/// to a drawn `stroke` with `rows` quad rows.
pub fn strokes_bridge(
    target: &SurfaceTarget,
    boundary_chain: &[Vec3],
    stroke: &[Vec3],
    rows: u32,
    offset: f32,
) -> Mesh {
    let mut out = Mesh::new();
    if target.is_empty() || boundary_chain.len() < 2 || stroke.len() < 2 {
        return out;
    }
    let cols = boundary_chain.len();
    let rows = rows.max(1) as usize;

    // Align stroke direction with boundary_chain direction to avoid bowtie twist.
    let mut aligned_stroke = stroke.to_vec();
    let d_same = boundary_chain[0].distance(aligned_stroke[0])
        + boundary_chain[cols - 1].distance(*aligned_stroke.last().unwrap());
    let d_rev = boundary_chain[0].distance(*aligned_stroke.last().unwrap())
        + boundary_chain[cols - 1].distance(aligned_stroke[0]);
    if d_rev < d_same {
        aligned_stroke.reverse();
    }

    let resampled_stroke = resample_open_polyline(&aligned_stroke, cols);
    for r in 0..=rows {
        let v = r as f32 / rows as f32;
        for c in 0..cols {
            let p = boundary_chain[c].lerp(resampled_stroke[c], v);
            out.add_vertex(target.snap_point(p, offset));
        }
    }

    let idx = |r: usize, c: usize| (r * cols + c) as u32;
    let mut orient_sum = 0.0f32;
    for r in 0..rows {
        for c in 0..cols - 1 {
            let p0 = out.positions[idx(r, c) as usize];
            let p1 = out.positions[idx(r, c + 1) as usize];
            let p2 = out.positions[idx(r + 1, c + 1) as usize];
            let p3 = out.positions[idx(r + 1, c) as usize];
            let fc = (p0 + p1 + p2 + p3) * 0.25;
            let fn_ = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
            orient_sum += fn_.dot(target.closest_point(fc).normal);
        }
    }
    let flip = orient_sum < 0.0;

    for r in 0..rows {
        for c in 0..cols - 1 {
            let verts = if flip {
                [idx(r, c), idx(r + 1, c), idx(r + 1, c + 1), idx(r, c + 1)]
            } else {
                [idx(r, c), idx(r, c + 1), idx(r + 1, c + 1), idx(r + 1, c)]
            };
            out.add_face(&verts);
        }
    }
    out
}

fn chain_segments(segs: &[(Vec3, Vec3)], tol: f32) -> Vec<(Vec<Vec3>, bool)> {
    let mut used = vec![false; segs.len()];
    let mut chains = Vec::new();
    let tol2 = tol * tol;

    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut pts = vec![segs[start].0, segs[start].1];

        // Extend forward.
        loop {
            let tail = *pts.last().unwrap();
            let mut best = None;
            let mut best_d2 = tol2;
            for (i, &(a, b)) in segs.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let da = (a - tail).length_squared();
                if da < best_d2 {
                    best_d2 = da;
                    best = Some((i, b));
                }
                let db = (b - tail).length_squared();
                if db < best_d2 {
                    best_d2 = db;
                    best = Some((i, a));
                }
            }
            if let Some((idx, next_pt)) = best {
                used[idx] = true;
                pts.push(next_pt);
            } else {
                break;
            }
        }

        // Extend backward.
        loop {
            let head = pts[0];
            let mut best = None;
            let mut best_d2 = tol2;
            for (i, &(a, b)) in segs.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let da = (a - head).length_squared();
                if da < best_d2 {
                    best_d2 = da;
                    best = Some((i, b));
                }
                let db = (b - head).length_squared();
                if db < best_d2 {
                    best_d2 = db;
                    best = Some((i, a));
                }
            }
            if let Some((idx, prev_pt)) = best {
                used[idx] = true;
                pts.insert(0, prev_pt);
            } else {
                break;
            }
        }

        let closed = pts.len() >= 3 && (pts[0] - *pts.last().unwrap()).length_squared() <= tol2 * 4.0;
        if closed {
            pts.pop();
        }
        chains.push((pts, closed));
    }

    chains
}

fn loop_distance_to_point(pts: &[Vec3], p: Vec3) -> f32 {
    pts.iter().map(|&q| q.distance(p)).fold(f32::INFINITY, f32::min)
}

fn resample_closed_loop(pts: &[Vec3], count: usize) -> Vec<Vec3> {
    let n = pts.len();
    if n == 0 || count == 0 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0f32);
    for i in 0..n {
        let len = pts[i].distance(pts[(i + 1) % n]);
        cum.push(cum[i] + len);
    }
    let total = *cum.last().unwrap();
    if total < 1e-12 {
        return vec![pts[0]; count];
    }

    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let target_s = total * (k as f32 / count as f32);
        while seg + 1 < n && cum[seg + 1] < target_s {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 { (target_s - s0) / (s1 - s0) } else { 0.0 };
        out.push(pts[seg].lerp(pts[(seg + 1) % n], t.clamp(0.0, 1.0)));
    }
    out
}

fn resample_open_polyline(pts: &[Vec3], count: usize) -> Vec<Vec3> {
    let n = pts.len();
    if n == 0 || count == 0 {
        return Vec::new();
    }
    if n == 1 || count == 1 {
        return vec![pts[0]; count];
    }
    let mut cum = Vec::with_capacity(n);
    cum.push(0.0f32);
    for i in 0..n - 1 {
        cum.push(cum[i] + pts[i].distance(pts[i + 1]));
    }
    let total = *cum.last().unwrap();
    if total < 1e-12 {
        return vec![pts[0]; count];
    }

    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let target_s = total * (k as f32 / (count - 1) as f32);
        while seg + 2 < n && cum[seg + 1] < target_s {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 { (target_s - s0) / (s1 - s0) } else { 0.0 };
        out.push(pts[seg].lerp(pts[seg + 1], t.clamp(0.0, 1.0)));
    }
    out
}

// ===========================================================================
// 4. Field-Aligned Quad Auto-Remesher
// ===========================================================================

/// Configuration for [`quad_remesh`].
#[derive(Clone, Debug)]
pub struct QuadRemeshOptions {
    /// Desired average quad edge length.
    pub target_edge_len: f32,
    /// Gauss-Seidel iterations for 4-RoSy orientation field smoothing.
    pub orientation_iters: usize,
    /// Gauss-Seidel iterations for periodic lattice position field optimization.
    pub position_iters: usize,
    /// Tangential surface-constrained relaxation iterations after extraction.
    pub relax_iters: usize,
    /// Dihedral angle threshold (degrees) for sharp crease alignment hints.
    pub crease_angle_deg: f32,
    /// Normal offset applied when snapping extracted vertices to the target.
    pub surface_offset: f32,
}

impl Default for QuadRemeshOptions {
    fn default() -> Self {
        Self {
            target_edge_len: 0.25,
            orientation_iters: 16,
            position_iters: 16,
            relax_iters: 4,
            crease_angle_deg: 35.0,
            surface_offset: 0.0,
        }
    }
}

/// Quality metrics returned by [`quad_remesh`].
#[derive(Clone, Debug, Default)]
pub struct QuadRemeshReport {
    pub vertex_count: usize,
    pub face_count: usize,
    pub quad_count: usize,
    pub tri_count: usize,
    pub quad_ratio: f32,
    pub mean_surface_error: f32,
    pub max_surface_error: f32,
}

/// Match `cand_dir` (in `n_cand`'s tangent plane) to the closest 4-way
/// rotational symmetry (`0°`, `90°`, `180°`, `270°`) of `ref_dir` in `n_ref`'s
/// tangent plane via parallel transport.
pub fn closest_rosy_match(ref_dir: Vec3, n_ref: Vec3, cand_dir: Vec3, n_cand: Vec3) -> Vec3 {
    let n_ref = n_ref.normalize();
    let n_cand = n_cand.normalize();
    let transported = Quat::from_rotation_arc(n_cand, n_ref).rotate(cand_dir);
    let mut t = transported - n_ref * transported.dot(n_ref);
    if t.length_squared() < 1e-12 {
        t = ref_dir - n_ref * ref_dir.dot(n_ref);
    }
    t = t.normalize();
    if t.length_squared() < 1e-12 {
        return n_ref.any_orthonormal();
    }
    let ortho = n_ref.cross(t).normalize();
    let candidates = [t, ortho, -t, -ortho];
    let mut best = candidates[0];
    let mut best_dot = best.dot(ref_dir);
    for &c in &candidates[1..] {
        let d = c.dot(ref_dir);
        if d > best_dot {
            best_dot = d;
            best = c;
        }
    }
    best
}

struct FieldSolution {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    orientations: Vec<Vec3>,
    pos_field: Vec<Vec3>,
    dominant_frame: Mat3,
}

/// Pure-Rust Instant Meshes / QuadriFlow-inspired field-aligned quad remesher.
pub fn quad_remesh(target: &Mesh, opts: &QuadRemeshOptions) -> (Mesh, QuadRemeshReport) {
    if target.positions.is_empty() || target.faces.is_empty() {
        return (Mesh::new(), QuadRemeshReport::default());
    }

    let surface = SurfaceTarget::from_mesh(target);
    let bounds = surface.bounds();
    let max_extent = bounds.size().max_elem().max(1e-4);
    let edge_len = opts.target_edge_len.clamp(max_extent / 64.0, max_extent * 0.9);

    // 1–3. Build a densely sampled working mesh, solve 4-RoSy orientation field
    //      and periodic position field.
    let field = solve_rosy_and_position_fields(target, edge_len, opts);

    // 4. Extract field-aligned quad mesh & re-project onto target surface.
    let is_closed = target.half_edges().is_closed_manifold();
    let mut remeshed = if is_closed {
        extract_closed_field_aligned_quads(&surface, &field, edge_len, opts.surface_offset)
    } else {
        extract_open_field_aligned_quads(&surface, &field, edge_len, opts.surface_offset)
    };

    // Enforce outward normals for closed meshes.
    if is_closed && remeshed.volume() < 0.0 {
        remeshed.flip_normals();
    }

    // Tangential surface-constrained relaxation.
    if opts.relax_iters > 0 && !remeshed.positions.is_empty() {
        let all_verts: Vec<u32> = (0..remeshed.positions.len() as u32).collect();
        relax_mesh_vertices(
            &mut remeshed,
            &surface,
            &all_verts,
            opts.relax_iters,
            0.35,
            opts.surface_offset,
            !is_closed,
        );
    }

    let report = compute_remesh_report(&remeshed, &surface, opts.surface_offset);
    (remeshed, report)
}

fn solve_rosy_and_position_fields(
    target: &Mesh,
    edge_len: f32,
    opts: &QuadRemeshOptions,
) -> FieldSolution {
    // Subdivide coarse triangles so the field has enough interior samples.
    let work = subdivide_for_field(target, edge_len * 0.85, 6000);
    let n = work.positions.len();
    let normals = work.vertex_normals();
    let (adj, _) = build_adjacency_and_boundary(&work);

    // Detect sharp crease edges by dihedral angle.
    let crease_cos = opts.crease_angle_deg.to_radians().cos();
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, f) in work.faces.iter().enumerate() {
        for (a, b) in f.edges() {
            edge_faces.entry(edge_key(a, b)).or_default().push(fi);
        }
    }
    let face_normals: Vec<Vec3> = (0..work.faces.len()).map(|fi| work.face_normal(fi)).collect();

    let mut crease_hints: Vec<Option<Vec3>> = vec![None; n];
    for ((a, b), faces) in &edge_faces {
        let is_sharp = if faces.len() >= 2 {
            face_normals[faces[0]].dot(face_normals[faces[1]]) < crease_cos
        } else {
            // Boundary edge is also a feature curve.
            true
        };
        if is_sharp {
            let dir = (work.positions[*b as usize] - work.positions[*a as usize]).normalize();
            if dir.length_squared() > 1e-12 {
                for &v in &[*a as usize, *b as usize] {
                    let nv = normals[v];
                    let proj = (dir - nv * dir.dot(nv)).normalize();
                    if proj.length_squared() > 1e-12 && crease_hints[v].is_none() {
                        crease_hints[v] = Some(proj);
                    }
                }
            }
        }
    }

    // Initialize 4-RoSy orientations from crease hints or principal curvature estimate.
    let mut orient = vec![Vec3::ZERO; n];
    for i in 0..n {
        let ni = normals[i];
        if let Some(hint) = crease_hints[i] {
            orient[i] = hint;
        } else {
            // Estimate principal curvature direction via max normal variation across 1-ring.
            let mut best_dir = Vec3::ZERO;
            let mut best_var = 0.0f32;
            for &nb in &adj[i] {
                let d_n = (normals[nb as usize] - ni).length();
                let edge = work.positions[nb as usize] - work.positions[i];
                let tang = edge - ni * edge.dot(ni);
                let l = tang.length();
                if l > 1e-7 {
                    let curv = d_n / l;
                    if curv > best_var {
                        best_var = curv;
                        best_dir = tang / l;
                    }
                }
            }
            orient[i] = if best_dir.length_squared() > 1e-12 {
                best_dir
            } else {
                ni.any_orthonormal()
            };
        }
    }

    // Gauss-Seidel 4-RoSy orientation field smoothing.
    for _ in 0..opts.orientation_iters {
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let ni = normals[i];
            let mut sum = Vec3::ZERO;
            for &nb in &adj[i] {
                let j = nb as usize;
                sum += closest_rosy_match(orient[i], ni, orient[j], normals[j]);
            }
            if let Some(hint) = crease_hints[i] {
                let w = adj[i].len() as f32 * 2.0;
                sum += closest_rosy_match(orient[i], ni, hint, ni) * w;
            }
            let proj = (sum - ni * sum.dot(ni)).normalize();
            if proj.length_squared() > 1e-12 {
                orient[i] = proj;
            }
        }
    }

    // Gauss-Seidel periodic lattice position field optimization.
    let mut pos_field = work.positions.clone();
    for _ in 0..opts.position_iters {
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let pi = work.positions[i];
            let ni = normals[i];
            let ui = orient[i];
            let vi = ni.cross(ui).normalize();

            let mut acc = Vec3::ZERO;
            for &nb in &adj[i] {
                let j = nb as usize;
                let oj = pos_field[j];
                let uj = orient[j];
                let vj = normals[j].cross(uj).normalize();
                // Nearest lattice point of j's grid to i's current lattice origin.
                let snapped_j = snap_to_local_lattice(oj, pos_field[i], uj, vj, edge_len);
                acc += snapped_j;
            }
            let avg = acc / adj[i].len() as f32;
            // Project offset onto tangent plane and wrap into [-h/2, h/2]^2.
            let rel = avg - pi;
            let du = wrap_lattice_coord(rel.dot(ui), edge_len);
            let dv = wrap_lattice_coord(rel.dot(vi), edge_len);
            pos_field[i] = pi + ui * du + vi * dv;
        }
    }

    let dominant_frame = compute_dominant_frame(&normals, &orient, &crease_hints);

    FieldSolution {
        positions: work.positions,
        normals,
        orientations: orient,
        pos_field,
        dominant_frame,
    }
}

fn snap_to_local_lattice(origin: Vec3, query: Vec3, u: Vec3, v: Vec3, h: f32) -> Vec3 {
    let d = query - origin;
    let iu = (d.dot(u) / h).round();
    let iv = (d.dot(v) / h).round();
    origin + u * (iu * h) + v * (iv * h)
}

fn wrap_lattice_coord(x: f32, h: f32) -> f32 {
    x - (x / h).round() * h
}

/// Extract a global orthonormal frame aligned with the dominant 4-RoSy field
/// directions (giving extra weight to sharp creases so rotated cubes/cylinders
/// align their quad loops cleanly with their feature edges).
fn compute_dominant_frame(
    normals: &[Vec3],
    orient: &[Vec3],
    crease_hints: &[Option<Vec3>],
) -> Mat3 {
    // Accumulate a 3x3 orientation tensor weighted by creases.
    let mut best_u = Vec3::X;
    let mut best_w = -1.0f32;

    // Pick a seed direction from crease hints if available, else axis with highest alignment.
    let candidates: Vec<Vec3> = {
        let mut c = vec![Vec3::X, Vec3::Y, Vec3::Z];
        for h in crease_hints.iter().flatten().take(32) {
            c.push(*h);
        }
        c
    };

    for &cand in &candidates {
        let mut score = 0.0f32;
        for i in 0..orient.len() {
            let w = if crease_hints[i].is_some() { 4.0 } else { 1.0 };
            let ni = normals[i];
            let ui = orient[i];
            let vi = ni.cross(ui).normalize();
            let align = cand.dot(ui).abs().max(cand.dot(vi).abs()).max(cand.dot(ni).abs());
            score += w * align * align;
        }
        if score > best_w {
            best_w = score;
            best_u = cand.normalize();
        }
    }

    // Pick a second orthogonal axis maximizing alignment.
    let ortho_a = best_u.any_orthonormal();
    let ortho_b = best_u.cross(ortho_a).normalize();
    let mut best_v = ortho_a;
    let mut best_vw = -1.0f32;
    for k in 0..16 {
        let ang = (k as f32) * (core::f32::consts::FRAC_PI_2 / 16.0);
        let (s, c) = ang.sin_cos();
        let cand = (ortho_a * c + ortho_b * s).normalize();
        let mut score = 0.0f32;
        for i in 0..orient.len() {
            let w = if crease_hints[i].is_some() { 4.0 } else { 1.0 };
            let ni = normals[i];
            let ui = orient[i];
            let vi = ni.cross(ui).normalize();
            let align = cand.dot(ui).abs().max(cand.dot(vi).abs()).max(cand.dot(ni).abs());
            score += w * align * align;
        }
        if score > best_vw {
            best_vw = score;
            best_v = cand;
        }
    }

    let w = best_u.cross(best_v).normalize();
    let v = w.cross(best_u).normalize();
    Mat3::from_cols(best_u, v, w)
}

fn subdivide_for_field(mesh: &Mesh, max_edge: f32, max_verts: usize) -> Mesh {
    let mut positions = mesh.positions.clone();
    let mut tris: Vec<[u32; 3]> = mesh.triangulate().into_iter().map(|t| t.verts).collect();
    let max_edge_sq = max_edge * max_edge;

    for _ in 0..4 {
        if positions.len() >= max_verts {
            break;
        }
        let mut needs_split = false;
        for &[a, b, c] in &tris {
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            if (pb - pa).length_squared() > max_edge_sq
                || (pc - pb).length_squared() > max_edge_sq
                || (pa - pc).length_squared() > max_edge_sq
            {
                needs_split = true;
                break;
            }
        }
        if !needs_split {
            break;
        }
        let mut mid_map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let mut mid = |u: u32, v: u32, pos: &mut Vec<Vec3>| -> u32 {
                *mid_map.entry(edge_key(u, v)).or_insert_with(|| {
                    pos.push((pos[u as usize] + pos[v as usize]) * 0.5);
                    (pos.len() - 1) as u32
                })
            };
            let ab = mid(a, b, &mut positions);
            let bc = mid(b, c, &mut positions);
            let ca = mid(c, a, &mut positions);
            next_tris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = next_tris;
    }

    Mesh {
        positions,
        faces: tris.into_iter().map(|t| Face::new(t.to_vec())).collect(),
        ..Default::default()
    }
}

/// Extract a watertight 100%-quad surface using field-aligned Surface Nets
/// (dual contouring of the signed distance field in the dominant 4-RoSy frame),
/// then snap vertices onto `surface` and nudge tangentially toward the local
/// position field.
fn extract_closed_field_aligned_quads(
    surface: &SurfaceTarget,
    field: &FieldSolution,
    edge_len: f32,
    offset: f32,
) -> Mesh {
    let frame = field.dominant_frame;
    let inv_frame = frame.transpose();

    // Compute bounds in the dominant 4-RoSy frame.
    let mut local_bounds = Aabb::EMPTY;
    for &p in &surface.positions {
        local_bounds.grow(inv_frame.mul_vec(p));
    }
    let size = local_bounds.size();
    let max_dim = size.max_elem().max(1e-4);
    let h = edge_len.max(max_dim / 56.0);

    // Pad by 2 cells on each side so the surface never clips the grid border.
    let origin = local_bounds.min - Vec3::splat(h * 2.0);
    let nx = ((size.x / h).ceil() as usize + 5).clamp(4, 64);
    let ny = ((size.y / h).ceil() as usize + 5).clamp(4, 64);
    let nz = ((size.z / h).ceil() as usize + 5).clamp(4, 64);

    let g_idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut sdf = vec![0.0f32; nx * ny * nz];

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let lp = origin + Vec3::new(x as f32 * h, y as f32 * h, z as f32 * h);
                let wp = frame.mul_vec(lp);
                sdf[g_idx(x, y, z)] = surface.signed_distance(wp);
            }
        }
    }

    let cnx = nx - 1;
    let cny = ny - 1;
    let cnz = nz - 1;
    let c_idx = |x: usize, y: usize, z: usize| (z * cny + y) * cnx + x;
    let mut cell_vert = vec![u32::MAX; cnx * cny * cnz];
    let mut out = Mesh::new();

    // Cube corner offsets and 12 edges.
    const CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    // Place one dual vertex per sign-changing cell, snapped to SurfaceTarget
    // and guided by the position field.
    for z in 0..cnz {
        for y in 0..cny {
            for x in 0..cnx {
                let mut vals = [0.0f32; 8];
                let mut any_neg = false;
                let mut any_pos = false;
                for (ci, &[dx, dy, dz]) in CORNERS.iter().enumerate() {
                    let v = sdf[g_idx(x + dx, y + dy, z + dz)];
                    vals[ci] = v;
                    if v < 0.0 {
                        any_neg = true;
                    } else {
                        any_pos = true;
                    }
                }
                if !(any_neg && any_pos) {
                    continue;
                }

                let mut acc = Vec3::ZERO;
                let mut cnt = 0usize;
                for &[a, b] in &EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = CORNERS[a];
                        let cb = CORNERS[b];
                        let pa = origin
                            + Vec3::new((x + ca[0]) as f32 * h, (y + ca[1]) as f32 * h, (z + ca[2]) as f32 * h);
                        let pb = origin
                            + Vec3::new((x + cb[0]) as f32 * h, (y + cb[1]) as f32 * h, (z + cb[2]) as f32 * h);
                        acc += pa.lerp(pb, t);
                        cnt += 1;
                    }
                }
                let local_p = acc / cnt.max(1) as f32;
                let mut world_p = surface.snap_point(frame.mul_vec(local_p), offset);

                // Gently pull toward nearest position-field lattice sample tangentially.
                if let Some(pf) = nearest_field_lattice_target(world_p, field, edge_len) {
                    let hit = surface.closest_point(world_p);
                    let delta = pf - world_p;
                    let tang = delta - hit.normal * delta.dot(hit.normal);
                    let max_step = h * 0.2;
                    let step = if tang.length() > max_step {
                        tang.normalize() * max_step
                    } else {
                        tang * 0.25
                    };
                    world_p = surface.snap_point(world_p + step, offset);
                }

                let vid = out.add_vertex(world_p);
                cell_vert[c_idx(x, y, z)] = vid;
            }
        }
    }

    // Emit one quad per sign-changing interior grid edge.
    // X-edges: (x, y, z) -> (x + 1, y, z), shared by 4 cells around (y, z).
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 0..nx - 1 {
                let s0 = sdf[g_idx(x, y, z)] < 0.0;
                let s1 = sdf[g_idx(x + 1, y, z)] < 0.0;
                if s0 == s1 {
                    continue;
                }
                let q = [
                    cell_vert[c_idx(x, y - 1, z - 1)],
                    cell_vert[c_idx(x, y, z - 1)],
                    cell_vert[c_idx(x, y, z)],
                    cell_vert[c_idx(x, y - 1, z)],
                ];
                if q.iter().all(|&v| v != u32::MAX) {
                    if s0 {
                        out.add_face(&q);
                    } else {
                        out.add_face(&[q[3], q[2], q[1], q[0]]);
                    }
                }
            }
        }
    }

    // Y-edges: (x, y, z) -> (x, y + 1, z).
    for z in 1..nz - 1 {
        for y in 0..ny - 1 {
            for x in 1..nx - 1 {
                let s0 = sdf[g_idx(x, y, z)] < 0.0;
                let s1 = sdf[g_idx(x, y + 1, z)] < 0.0;
                if s0 == s1 {
                    continue;
                }
                let q = [
                    cell_vert[c_idx(x - 1, y, z - 1)],
                    cell_vert[c_idx(x - 1, y, z)],
                    cell_vert[c_idx(x, y, z)],
                    cell_vert[c_idx(x, y, z - 1)],
                ];
                if q.iter().all(|&v| v != u32::MAX) {
                    if s0 {
                        out.add_face(&q);
                    } else {
                        out.add_face(&[q[3], q[2], q[1], q[0]]);
                    }
                }
            }
        }
    }

    // Z-edges: (x, y, z) -> (x, y, z + 1).
    for z in 0..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let s0 = sdf[g_idx(x, y, z)] < 0.0;
                let s1 = sdf[g_idx(x, y, z + 1)] < 0.0;
                if s0 == s1 {
                    continue;
                }
                let q = [
                    cell_vert[c_idx(x - 1, y - 1, z)],
                    cell_vert[c_idx(x, y - 1, z)],
                    cell_vert[c_idx(x, y, z)],
                    cell_vert[c_idx(x - 1, y, z)],
                ];
                if q.iter().all(|&v| v != u32::MAX) {
                    if s0 {
                        out.add_face(&q);
                    } else {
                        out.add_face(&[q[3], q[2], q[1], q[0]]);
                    }
                }
            }
        }
    }

    out.remove_unused_vertices();
    out
}

/// Fallback extractor for open (non-closed) surfaces: builds a field-aligned
/// quad grid in the dominant tangent plane and projects it onto `surface`.
fn extract_open_field_aligned_quads(
    surface: &SurfaceTarget,
    field: &FieldSolution,
    edge_len: f32,
    offset: f32,
) -> Mesh {
    let mut avg_n = Vec3::ZERO;
    for &n in &field.normals {
        avg_n += n;
    }
    let n = if avg_n.length_squared() > 1e-12 { avg_n.normalize() } else { Vec3::Z };
    let u_raw = field.dominant_frame.cols[0];
    let u = {
        let p = u_raw - n * u_raw.dot(n);
        if p.length_squared() > 1e-12 { p.normalize() } else { n.any_orthonormal() }
    };
    let v = n.cross(u).normalize();

    let mut u_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut n_mid = 0.0f32;
    for &p in &surface.positions {
        u_min = u_min.min(p.dot(u));
        u_max = u_max.max(p.dot(u));
        v_min = v_min.min(p.dot(v));
        v_max = v_max.max(p.dot(v));
        n_mid += p.dot(n);
    }
    n_mid /= surface.positions.len().max(1) as f32;

    let nu = ((u_max - u_min) / edge_len).round().max(1.0) as usize;
    let nv = ((v_max - v_min) / edge_len).round().max(1.0) as usize;
    let nu = nu.min(64);
    let nv = nv.min(64);

    let mut out = Mesh::new();
    let mut grid_ids = vec![u32::MAX; (nu + 1) * (nv + 1)];
    let g = |i: usize, j: usize| j * (nu + 1) + i;

    let max_snap_dist = edge_len * 1.5;
    for j in 0..=nv {
        let tv = v_min + (v_max - v_min) * (j as f32 / nv as f32);
        for i in 0..=nu {
            let tu = u_min + (u_max - u_min) * (i as f32 / nu as f32);
            let probe = u * tu + v * tv + n * n_mid;
            let hit = surface.closest_point(probe);
            if (hit.point - probe).dot(u).abs() <= max_snap_dist
                && (hit.point - probe).dot(v).abs() <= max_snap_dist
            {
                grid_ids[g(i, j)] = out.add_vertex(hit.point + hit.normal * offset);
            }
        }
    }

    for j in 0..nv {
        for i in 0..nu {
            let mut q = [
                grid_ids[g(i, j)],
                grid_ids[g(i + 1, j)],
                grid_ids[g(i + 1, j + 1)],
                grid_ids[g(i, j + 1)],
            ];
            if q.iter().all(|&id| id != u32::MAX) {
                let unique: HashSet<u32> = q.iter().copied().collect();
                if unique.len() == 4 {
                    orient_quad_outward(&out.positions, surface, &mut q);
                    out.add_face(&q);
                }
            }
        }
    }

    out.remove_unused_vertices();
    out
}

fn nearest_field_lattice_target(p: Vec3, field: &FieldSolution, h: f32) -> Option<Vec3> {
    if field.positions.is_empty() {
        return None;
    }
    let mut best_i = 0usize;
    let mut best_d2 = f32::INFINITY;
    // Stride if field is very large to stay fast.
    let stride = (field.positions.len() / 512).max(1);
    let mut i = 0;
    while i < field.positions.len() {
        let d2 = (field.positions[i] - p).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
        i += stride;
    }
    let u = field.orientations[best_i];
    let v = field.normals[best_i].cross(u).normalize();
    Some(snap_to_local_lattice(field.pos_field[best_i], p, u, v, h))
}

fn compute_remesh_report(
    remeshed: &Mesh,
    surface: &SurfaceTarget,
    offset: f32,
) -> QuadRemeshReport {
    let face_count = remeshed.faces.len();
    let quad_count = remeshed.faces.iter().filter(|f| f.verts.len() == 4).count();
    let tri_count = remeshed.faces.iter().filter(|f| f.verts.len() == 3).count();
    let quad_ratio = if face_count > 0 { quad_count as f32 / face_count as f32 } else { 0.0 };

    let mut err_sum = 0.0f32;
    let mut max_err = 0.0f32;
    let mut samples = 0usize;

    for &p in &remeshed.positions {
        let d = (surface.closest_point(p).distance - offset.abs()).abs();
        err_sum += d;
        max_err = max_err.max(d);
        samples += 1;
    }
    for fi in 0..remeshed.faces.len() {
        let c = remeshed.face_center(fi);
        let d = (surface.closest_point(c).distance - offset.abs()).abs();
        err_sum += d;
        max_err = max_err.max(d);
        samples += 1;
    }

    QuadRemeshReport {
        vertex_count: remeshed.positions.len(),
        face_count,
        quad_count,
        tri_count,
        quad_ratio,
        mean_surface_error: if samples > 0 { err_sum / samples as f32 } else { 0.0 },
        max_surface_error: max_err,
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use core::f32::consts::{FRAC_PI_2, PI};

    #[test]
    fn bvh_closest_point_and_raycast_on_sphere_and_cube() {
        let sphere = primitives::ico_sphere(3, 1.0);
        let target = SurfaceTarget::from_mesh(&sphere);
        assert!(!target.is_empty());

        // Closest point from outside along +X should land near (1, 0, 0).
        let hit = target.closest_point(Vec3::new(3.0, 0.0, 0.0));
        assert!((hit.point.length() - 1.0).abs() < 0.02, "point={:?}", hit.point);
        assert!((hit.distance - 2.0).abs() < 0.02, "dist={}", hit.distance);
        assert!(hit.normal.dot(Vec3::X) > 0.98, "normal={:?}", hit.normal);

        // Snap with offset displaces outward along normal.
        let snapped = target.snap_point(Vec3::new(0.0, 2.5, 0.0), 0.1);
        assert!((snapped.length() - 1.1).abs() < 0.02, "snapped={:?}", snapped);

        // Raycast from outside towards origin.
        let ray_hit = target
            .raycast(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0))
            .expect("ray should hit sphere");
        assert!((ray_hit.distance - 4.0).abs() < 0.02, "t={}", ray_hit.distance);
        assert!(ray_hit.normal.dot(Vec3::Z) > 0.98, "n={:?}", ray_hit.normal);

        // Ray that misses completely.
        assert!(target.raycast(Vec3::new(5.0, 5.0, 5.0), Vec3::X).is_none());

        // Exact closest point and raycast on a unit cube.
        let cube = primitives::cube(2.0);
        let cube_target = SurfaceTarget::from_mesh(&cube);
        let c_hit = cube_target.closest_point(Vec3::new(2.5, 0.25, -0.3));
        assert!(c_hit.point.approx_eq(Vec3::new(1.0, 0.25, -0.3), 1e-4));
        assert!((c_hit.distance - 1.5).abs() < 1e-4);

        let r_hit = cube_target
            .raycast(Vec3::new(-4.0, 0.0, 0.0), Vec3::X)
            .expect("ray should hit cube");
        assert!((r_hit.distance - 3.0).abs() < 1e-4);
        assert!(r_hit.point.approx_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-4));

        // snap_mesh snaps all vertices of a floating plane onto the cube top.
        let mut patch = primitives::plane(1.0);
        patch.translate(Vec3::new(0.0, 0.0, 2.0));
        cube_target.snap_mesh(&mut patch, 0.0);
        for &p in &patch.positions {
            assert!((p.z - 1.0).abs() < 1e-4, "snapped z={}", p.z);
        }
        cube_target.snap_mesh(&mut patch, 0.05);
        for &p in &patch.positions {
            assert!(p.z > 1.02 && p.z <= 1.051, "offset z={}", p.z);
            assert!(cube_target.closest_point(p).distance > 0.03);
        }
    }

    #[test]
    fn polyquilt_add_extrude_knife_and_relax() {
        let sphere = primitives::ico_sphere(3, 2.0);
        let target = SurfaceTarget::from_mesh(&sphere);
        let mut session = PolyQuiltSession::new(0.0, 0.05);

        // Add a quad on the +Z cap with deliberately reversed winding; PolyQuilt
        // should snap it to radius 2 and flip winding outward (+Z).
        let f0 = session.add_quad_snapped(
            &target,
            [
                Vec3::new(-0.3, -0.3, 3.0),
                Vec3::new(-0.3, 0.3, 3.0),
                Vec3::new(0.3, 0.3, 3.0),
                Vec3::new(0.3, -0.3, 3.0),
            ],
        );
        assert_eq!(f0, 0);
        assert_eq!(session.mesh.vertex_count(), 4);
        assert!(session.mesh.face_normal(0).dot(Vec3::Z) > 0.9);
        for &p in &session.mesh.positions {
            assert!((p.length() - 2.0).abs() < 0.03);
        }

        // Extrude an edge toward +X.
        let v_a = session.mesh.faces[0].verts[1];
        let v_b = session.mesh.faces[0].verts[2];
        let f1 = session
            .extrude_edge_snapped(&target, v_a, v_b, Vec3::new(0.9, 0.0, 2.5))
            .expect("extrude should create a quad");
        assert_eq!(f1, 1);
        assert_eq!(session.mesh.face_count(), 2);
        assert!(session.mesh.face_normal(1).dot(Vec3::Z) > 0.7);

        // Knife-split face 0 along U and then face 1 along V.
        assert!(session.knife_split_quad(&target, 0, true));
        assert_eq!(session.mesh.face_count(), 3);
        assert!(session.knife_split_quad(&target, 1, false));
        assert_eq!(session.mesh.face_count(), 4);
        for &p in &session.mesh.positions {
            assert!((p.length() - 2.0).abs() < 0.03, "knifed vert off surface: {p:?}");
        }

        // Relax an interior vertex on a 2x2 quad grid projected onto the sphere.
        let mut grid = primitives::grid(2, 2, 1.0);
        grid.translate(Vec3::new(0.0, 0.0, 2.5));
        target.snap_mesh(&mut grid, 0.0);
        // Perturb center vertex (index 4) off-center tangentially.
        grid.positions[4] = target.snap_point(Vec3::new(0.3, 0.25, 2.5), 0.0);
        let before_dist = grid.positions[4].x.hypot(grid.positions[4].y);

        let mut relax_session = PolyQuiltSession::with_mesh(grid, 0.0, 1e-3);
        relax_session.relax_vertices(&target, &[4], 10, 0.5);
        let after = relax_session.mesh.positions[4];
        let after_dist = after.x.hypot(after.y);
        assert!(after_dist < before_dist * 0.3, "expected center vertex to relax toward origin: before={before_dist}, after={after_dist}");
        assert!((after.length() - 2.0).abs() < 0.03, "relaxed vertex stayed on sphere");
    }

    #[test]
    fn retopoflow_contours_polystrips_and_strokes() {
        // 1. Contours + bridge around a cylinder.
        let cyl = primitives::cylinder(32, 1.0, 4.0);
        let cyl_target = SurfaceTarget::from_mesh(&cyl);
        let ring0 = contours_ring(&cyl_target, Vec3::new(0.0, 0.0, -0.5), Vec3::Z, 16, 0.0);
        let ring1 = contours_ring(&cyl_target, Vec3::new(0.0, 0.0, 0.5), Vec3::Z, 16, 0.0);
        assert_eq!(ring0.len(), 16);
        assert_eq!(ring1.len(), 16);
        for &p in &ring0 {
            assert!((p.x.hypot(p.y) - 1.0).abs() < 0.03, "ring0 radius off: {p:?}");
            assert!((p.z + 0.5).abs() < 0.03, "ring0 z off: {p:?}");
        }

        let mut tube = Mesh::new();
        let ids0: Vec<u32> = ring0.iter().map(|&p| tube.add_vertex(p)).collect();
        let ids1: Vec<u32> = ring1.iter().map(|&p| tube.add_vertex(p)).collect();
        let faces = contours_bridge(&mut tube, &ids0, &ids1);
        assert_eq!(faces.len(), 16);
        tube.validate().unwrap();
        for fi in 0..tube.face_count() {
            let fc = tube.face_center(fi);
            let radial = Vec3::new(fc.x, fc.y, 0.0).normalize();
            assert!(tube.face_normal(fi).dot(radial) > 0.9, "bridged quad normal inward");
        }

        // 2. PolyStrips along the equator of a sphere.
        let sphere = primitives::ico_sphere(3, 1.5);
        let sphere_target = SurfaceTarget::from_mesh(&sphere);
        let stroke: Vec<Vec3> = (0..=8)
            .map(|i| {
                let a = (i as f32 / 8.0) * FRAC_PI_2;
                Vec3::new(a.cos() * 1.6, a.sin() * 1.6, 0.0)
            })
            .collect();
        let strip = poly_strips(&sphere_target, &stroke, 0.3, 8, 0.0);
        assert_eq!(strip.face_count(), 8);
        assert_eq!(strip.vertex_count(), 18);
        strip.validate().unwrap();
        for &p in &strip.positions {
            assert!((p.length() - 1.5).abs() < 0.03, "strip vert off sphere: {p:?}");
        }

        // 3. Strokes bridge on a sphere patch.
        let chain: Vec<Vec3> = (0..=4)
            .map(|i| {
                let a = -0.4 + 0.2 * i as f32;
                sphere_target.snap_point(Vec3::new(a.cos() * 1.5, a.sin() * 1.5, -0.3), 0.0)
            })
            .collect();
        // Provide stroke in reverse order to also verify automatic alignment.
        let stroke_b: Vec<Vec3> = (0..=4)
            .rev()
            .map(|i| {
                let a = -0.4 + 0.2 * i as f32;
                sphere_target.snap_point(Vec3::new(a.cos() * 1.5, a.sin() * 1.5, 0.3), 0.0)
            })
            .collect();
        let grid = strokes_bridge(&sphere_target, &chain, &stroke_b, 3, 0.0);
        assert_eq!(grid.face_count(), 12); // 3 rows * 4 cols
        assert_eq!(grid.vertex_count(), 20); // 4 * 5
        grid.validate().unwrap();
        for fi in 0..grid.face_count() {
            let fc = grid.face_center(fi);
            assert!(
                grid.face_normal(fi).dot(fc.normalize()) > 0.85,
                "strokes_bridge quad facing inward"
            );
        }
    }

    #[test]
    fn rosy_symmetry_matching_respects_90_degree_rotations() {
        let n = Vec3::Z;
        let r = Vec3::X;
        assert!(closest_rosy_match(r, n, Vec3::Y, n).approx_eq(Vec3::X, 1e-5));
        assert!(closest_rosy_match(r, n, -Vec3::X, n).approx_eq(Vec3::X, 1e-5));
        assert!(closest_rosy_match(r, n, -Vec3::Y, n).approx_eq(Vec3::X, 1e-5));
        // Small angle perturbation snaps to closest 90-degree copy.
        let tilted = Vec3::new(0.1, 0.995, 0.0).normalize();
        let matched = closest_rosy_match(r, n, tilted, n);
        assert!(matched.dot(r) > 0.99, "matched={matched:?}");
    }

    #[test]
    fn quad_remesh_sphere_cube_and_cylinder() {
        // Sphere
        let sphere = primitives::ico_sphere(3, 1.0);
        let opts = QuadRemeshOptions {
            target_edge_len: 0.3,
            ..Default::default()
        };
        let (q_sphere, rep_s) = quad_remesh(&sphere, &opts);
        q_sphere.validate().unwrap();
        assert!(q_sphere.half_edges().is_closed_manifold(), "remeshed sphere not closed manifold");
        assert!(q_sphere.volume() > 0.0, "remeshed sphere faces inward");
        assert!(rep_s.quad_ratio >= 0.95, "sphere quad_ratio={}", rep_s.quad_ratio);
        assert!(rep_s.mean_surface_error < 0.05, "sphere error={}", rep_s.mean_surface_error);
        assert!(rep_s.face_count >= 24);

        // Cube
        let cube = primitives::cube(2.0);
        let (q_cube, rep_c) = quad_remesh(
            &cube,
            &QuadRemeshOptions {
                target_edge_len: 0.5,
                ..Default::default()
            },
        );
        q_cube.validate().unwrap();
        assert!(q_cube.half_edges().is_closed_manifold(), "remeshed cube not closed manifold");
        assert!(q_cube.volume() > 0.0, "remeshed cube faces inward");
        assert!(rep_c.quad_ratio >= 0.95, "cube quad_ratio={}", rep_c.quad_ratio);
        assert!(rep_c.mean_surface_error < 0.08, "cube error={}", rep_c.mean_surface_error);

        // Cylinder
        let cyl = primitives::cylinder(24, 1.0, 2.0);
        let (q_cyl, rep_cyl) = quad_remesh(
            &cyl,
            &QuadRemeshOptions {
                target_edge_len: 0.35,
                ..Default::default()
            },
        );
        q_cyl.validate().unwrap();
        assert!(q_cyl.half_edges().is_closed_manifold(), "remeshed cylinder not closed manifold");
        assert!(q_cyl.volume() > 0.0, "remeshed cylinder faces inward");
        assert!(rep_cyl.quad_ratio >= 0.95, "cyl quad_ratio={}", rep_cyl.quad_ratio);
        assert!(rep_cyl.mean_surface_error < 0.08, "cyl error={}", rep_cyl.mean_surface_error);

        // Open plane
        let plane = primitives::grid(4, 4, 2.0);
        let (q_plane, rep_p) = quad_remesh(
            &plane,
            &QuadRemeshOptions {
                target_edge_len: 0.5,
                ..Default::default()
            },
        );
        q_plane.validate().unwrap();
        assert!(rep_p.face_count >= 4);
        assert!(rep_p.quad_ratio >= 0.95);
        assert!(rep_p.mean_surface_error < 0.02);

        // Keep PI/TAU used cleanly if needed, or verify sphere area/volume sanity.
        let expected_vol = (4.0 / 3.0) * PI;
        assert!((q_sphere.volume() - expected_vol).abs() < 0.6, "sphere vol={}", q_sphere.volume());
    }
}

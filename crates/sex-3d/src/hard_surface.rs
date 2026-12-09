// SPDX-License-Identifier: GPL-3.0-only
//! Hard-surface & CAD modeling tools for Polymour:
//! - **EdgeFlow ("Set Flow")**: curvature-interpolating loop repositioning across quad strips.
//! - **F2 Smart Quad Fill**: single-vertex parallelogram quad prediction and boundary-edge quad extrusion.
//! - **Quick Attach**: surface projection, orientation alignment, and boundary welding of detail patches.
//! - **EasyOps / HardOps Non-Destructive Hard-Surface Stack**: live cutters with pure-Rust BSP boolean CSG
//!   (`Difference`, `Union`, `Intersect`, `Slice`, `Inset`), optional live mirroring, per-cutter bevels,
//!   and auto-sharp dihedral edge marking.

use crate::math::{Mat4, Quat, Vec3};
use crate::mesh::{edge_key, Face, HalfEdgeMesh, Mesh, NONE};
use crate::modifiers::Modifier;
use crate::ops;
use std::collections::{HashMap, HashSet};

// ===========================================================================
// 1. EdgeFlow ("Set Flow")
// ===========================================================================

/// Configuration for [`set_edge_flow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeFlowOptions {
    /// Curvature tension factor: `0.0` places vertices at the linear chord midpoint,
    /// `1.0` follows the exact circular-arc / spline curvature, `> 1.0` exaggerates curvature.
    pub tension: f32,
    /// Number of Jacobi relaxation iterations.
    pub iterations: u32,
    /// Minimum transverse bend angle (radians) required to apply curvature offset;
    /// below this angle vertices are placed at the linear midpoint.
    pub min_angle: f32,
    /// When `true`, vertices on a mesh boundary are not moved.
    pub preserve_boundary: bool,
}

impl Default for EdgeFlowOptions {
    fn default() -> Self {
        Self {
            tension: 1.0,
            iterations: 2,
            min_angle: 0.0,
            preserve_boundary: true,
        }
    }
}

/// Trace a quad edge loop starting from edge `(a, b)` in both directions across
/// valence-4 quad vertices. Returns the ordered list of vertex indices along the loop.
///
/// For closed loops the starting vertex is not repeated at the end. Returns an empty
/// vector if `(a, b)` is not an edge of `mesh`.
pub fn edge_loop_from_edge(mesh: &Mesh, a: u32, b: u32) -> Vec<u32> {
    if a == b || a as usize >= mesh.positions.len() || b as usize >= mesh.positions.len() {
        return Vec::new();
    }
    let he = mesh.half_edges();
    let start_h = (0..he.half_edges.len() as u32).find(|&h| {
        let o = he.half_edges[h as usize].origin;
        let d = he.dest(h);
        (o == a && d == b) || (o == b && d == a)
    });
    let Some(h0) = start_h else {
        return Vec::new();
    };

    let loop_hes = he.edge_loop(h0, mesh);
    if loop_hes.is_empty() {
        return Vec::new();
    }

    // Reconstruct ordered vertex chain from the ordered half-edges.
    // Note: HalfEdgeMesh::edge_loop traverses forward from h0 and backward from twin(h0),
    // so half-edges inserted at the front may be oriented in reverse relative to the chain.
    let mut edges: Vec<(u32, u32)> = loop_hes
        .iter()
        .map(|&h| (he.half_edges[h as usize].origin, he.dest(h)))
        .collect();

    if edges.len() == 1 {
        return vec![edges[0].0, edges[0].1];
    }

    // Orient first edge so its second vertex connects to the second edge.
    let (u0, v0) = edges[0];
    let (u1, v1) = edges[1];
    if u0 == u1 || u0 == v1 {
        edges[0] = (v0, u0);
    }

    let mut verts = Vec::with_capacity(edges.len() + 1);
    verts.push(edges[0].0);
    verts.push(edges[0].1);
    for &(u, v) in &edges[1..] {
        let last = *verts.last().unwrap();
        let next = if u == last {
            v
        } else if v == last {
            u
        } else {
            // Fallback if disconnected
            v
        };
        if verts.first() == Some(&next) {
            // Closed loop: do not duplicate start vertex.
            break;
        }
        verts.push(next);
    }
    verts
}

/// Find the opposite vertex across a valence-4 quad vertex `center` when arriving from `from`.
fn step_across_quad_vertex(he: &HalfEdgeMesh, mesh: &Mesh, from: u32, center: u32) -> Option<u32> {
    // Find half-edge from -> center.
    let h_in = (0..he.half_edges.len() as u32)
        .find(|&h| he.half_edges[h as usize].origin == from && he.dest(h) == center)?;

    if he.vertex_neighbors(center).len() != 4 {
        return None;
    }
    let next_h = he.half_edges[h_in as usize].next;
    let face_idx = he.half_edges[next_h as usize].face as usize;
    if mesh.faces[face_idx].verts.len() != 4 {
        return None;
    }
    let twin_h = he.half_edges[next_h as usize].twin;
    if twin_h == NONE {
        return None;
    }
    let face_idx2 = he.half_edges[twin_h as usize].face as usize;
    if mesh.faces[face_idx2].verts.len() != 4 {
        return None;
    }
    let out_h = he.half_edges[twin_h as usize].next;
    Some(he.dest(out_h))
}

/// Find the midpoint of the circular arc between `p1` and `p2` on the circumcircle
/// defined by `(a, b, c)`, where `p1` and `p2` are two of `{a, b, c}`.
/// Returns `None` if the three points are nearly collinear.
fn circumcircle_arc_midpoint(a: Vec3, b: Vec3, c: Vec3, p1: Vec3, p2: Vec3) -> Option<Vec3> {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    let n_len2 = n.length_squared();
    if n_len2 < 1e-12 {
        return None;
    }
    // Circumcenter relative to a:
    // center = a + ((|ac|^2 (n x ab) + |ab|^2 (ac x n)) / (2 |n|^2))
    let center = a + (n.cross(ab) * ac.length_squared() + ac.cross(n) * ab.length_squared()) / (2.0 * n_len2);
    let r = center.distance(p1);
    if r < 1e-8 || !r.is_finite() {
        return None;
    }
    let mid = (p1 + p2) * 0.5;
    let dir = mid - center;
    let dir_len = dir.length();
    if dir_len < 1e-8 {
        // p1 and p2 are antipodal; pick perpendicular in the plane.
        let chord = (p2 - p1).normalize();
        let perp = n.normalize().cross(chord).normalize();
        // Choose side away from the third point so the arc stays smooth.
        let third = if a != p1 && a != p2 {
            a
        } else if b != p1 && b != p2 {
            b
        } else {
            c
        };
        let side = if (mid + perp - third).length_squared() >= (mid - perp - third).length_squared() {
            perp
        } else {
            -perp
        };
        return Some(center + side * r);
    }
    Some(center + (dir / dir_len) * r)
}

/// Evaluate curvature-interpolating target position for a vertex between `p1` and `p2`,
/// with optional outer ring points `p0` (before `p1`) and `p3` (after `p2`).
fn evaluate_flow_target(
    p0: Option<Vec3>,
    p1: Vec3,
    p2: Vec3,
    p3: Option<Vec3>,
    tension: f32,
    min_angle: f32,
) -> Vec3 {
    let mid = (p1 + p2) * 0.5;
    if tension.abs() < 1e-6 || (p0.is_none() && p3.is_none()) {
        return mid;
    }

    // Check bend angle against min_angle threshold.
    let mut max_bend = 0.0f32;
    if let Some(a) = p0 {
        let d0 = (p1 - a).normalize();
        let d1 = (p2 - p1).normalize();
        if d0.length_squared() > 0.5 && d1.length_squared() > 0.5 {
            max_bend = max_bend.max(d0.dot(d1).clamp(-1.0, 1.0).acos());
        }
    }
    if let Some(d) = p3 {
        let d1 = (p2 - p1).normalize();
        let d2 = (d - p2).normalize();
        if d1.length_squared() > 0.5 && d2.length_squared() > 0.5 {
            max_bend = max_bend.max(d1.dot(d2).clamp(-1.0, 1.0).acos());
        }
    }
    if min_angle > 0.0 && max_bend < min_angle {
        return mid;
    }

    // Fit circular arcs on left (p0, p1, p2) and right (p1, p2, p3), falling back to Catmull-Rom.
    let left_arc = p0.and_then(|a| circumcircle_arc_midpoint(a, p1, p2, p1, p2));
    let right_arc = p3.and_then(|d| circumcircle_arc_midpoint(p1, p2, d, p1, p2));

    let curved = match (left_arc, right_arc) {
        (Some(l), Some(r)) => (l + r) * 0.5,
        (Some(l), None) => l,
        (None, Some(r)) => r,
        (None, None) => {
            // Fallback to Catmull-Rom midpoint if points are collinear or degenerate.
            let a = p0.unwrap_or(p1 * 2.0 - p2);
            let d = p3.unwrap_or(p2 * 2.0 - p1);
            let m1 = (p2 - a) * 0.5;
            let m2 = (d - p1) * 0.5;
            mid + (m1 - m2) * 0.125
        }
    };

    mid + (curved - mid) * tension
}

/// Reposition vertices of `edge_loop` so they follow the surrounding surface curvature
/// (Maya / Benjamin Sauder EdgeFlow "Set Flow" algorithm).
///
/// For each vertex `v` in `edge_loop`, locates its transverse neighbor chains
/// `prev2 -> prev1 -> v -> next1 -> next2` across adjacent quad strips and repositions `v`
/// along the fitted circular-arc / Catmull-Rom curve.
///
/// Returns the number of vertices that were repositioned.
pub fn set_edge_flow(mesh: &mut Mesh, edge_loop: &[u32], opts: &EdgeFlowOptions) -> usize {
    if edge_loop.is_empty() || opts.iterations == 0 {
        return 0;
    }
    let he = mesh.half_edges();
    let loop_set: HashSet<u32> = edge_loop.iter().copied().collect();

    // Identify boundary vertices.
    let mut is_boundary = vec![false; mesh.positions.len()];
    for &h in &he.boundary_half_edges() {
        let o = he.half_edges[h as usize].origin as usize;
        let d = he.dest(h) as usize;
        if o < is_boundary.len() {
            is_boundary[o] = true;
        }
        if d < is_boundary.len() {
            is_boundary[d] = true;
        }
    }

    // Precompute transverse stencils: (v, prev2, prev1, next1, next2).
    let mut stencils: Vec<(u32, Option<u32>, u32, u32, Option<u32>)> = Vec::new();
    let mut seen_v = HashSet::new();
    for &v in edge_loop {
        if !seen_v.insert(v) || v as usize >= mesh.positions.len() {
            continue;
        }
        if opts.preserve_boundary && is_boundary[v as usize] {
            continue;
        }

        let neighbors = he.vertex_neighbors(v);
        if neighbors.len() != 4 {
            continue;
        }
        // In cyclic order around valence-4 vertex v: neighbors = [n0, n1, n2, n3].
        // Opposite pairs are (n0, n2) and (n1, n3).
        let pair0_in_loop = loop_set.contains(&neighbors[0]) as u8 + loop_set.contains(&neighbors[2]) as u8;
        let pair1_in_loop = loop_set.contains(&neighbors[1]) as u8 + loop_set.contains(&neighbors[3]) as u8;

        let (prev1, next1) = if pair0_in_loop > pair1_in_loop {
            (neighbors[1], neighbors[3])
        } else if pair1_in_loop > pair0_in_loop {
            (neighbors[0], neighbors[2])
        } else {
            // Ambiguous (e.g. single-vertex loop or grid intersection); skip.
            continue;
        };

        let prev2 = step_across_quad_vertex(&he, mesh, v, prev1);
        let next2 = step_across_quad_vertex(&he, mesh, v, next1);
        stencils.push((v, prev2, prev1, next1, next2));
    }

    if stencils.is_empty() {
        return 0;
    }

    let mut moved = HashSet::new();
    for _ in 0..opts.iterations {
        let snapshot = mesh.positions.clone();
        for &(v, prev2, prev1, next1, next2) in &stencils {
            let p0 = prev2.map(|i| snapshot[i as usize]);
            let p1 = snapshot[prev1 as usize];
            let p2 = snapshot[next1 as usize];
            let p3 = next2.map(|i| snapshot[i as usize]);
            let target = evaluate_flow_target(p0, p1, p2, p3, opts.tension, opts.min_angle);
            if target.x.is_finite() && target.y.is_finite() && target.z.is_finite() {
                if snapshot[v as usize].distance(target) > 1e-7 {
                    moved.insert(v);
                }
                mesh.positions[v as usize] = target;
            }
        }
    }

    moved.len()
}

// ===========================================================================
// 2. F2 Smart Quad Fill
// ===========================================================================

/// Smart F2 quad fill from a single boundary vertex `vert`.
///
/// Locates the two open boundary edges `(a -> vert)` and `(vert -> b)` incident to `vert`,
/// predicts the 4th parallelogram corner `p = pos[a] + pos[b] - pos[vert]` (or snaps to an
/// existing open vertex that closes a 4-sided hole or lies within snap distance), and creates
/// a consistently wound quad face `[vert, a, p, b]`.
///
/// Returns the new face index, or `None` if `vert` does not have a valid pair of open
/// boundary edges.
pub fn f2_fill_from_vertex(mesh: &mut Mesh, vert: u32) -> Option<u32> {
    if vert as usize >= mesh.positions.len() {
        return None;
    }
    let he = mesh.half_edges();

    // Find incoming boundary half-edge (a -> vert) and outgoing boundary half-edge (vert -> b).
    let mut incoming: Vec<u32> = Vec::new();
    let mut outgoing: Vec<u32> = Vec::new();
    let mut boundary_verts: HashSet<u32> = HashSet::new();
    let mut boundary_adj: HashMap<u32, Vec<u32>> = HashMap::new();

    for &h in &he.boundary_half_edges() {
        let o = he.half_edges[h as usize].origin;
        let d = he.dest(h);
        boundary_verts.insert(o);
        boundary_verts.insert(d);
        boundary_adj.entry(o).or_default().push(d);
        boundary_adj.entry(d).or_default().push(o);
        if d == vert {
            incoming.push(o);
        }
        if o == vert {
            outgoing.push(d);
        }
    }

    if incoming.len() != 1 || outgoing.len() != 1 {
        return None;
    }
    let a = incoming[0];
    let b = outgoing[0];
    if a == b || a == vert || b == vert {
        return None;
    }

    let pv = mesh.positions[vert as usize];
    let pa = mesh.positions[a as usize];
    let pb = mesh.positions[b as usize];
    let pred = pa + pb - pv;

    let avg_len = ((pa - pv).length() + (pb - pv).length()) * 0.5;
    let snap_thresh = (avg_len * 0.05).max(1e-4);

    // 1. Check if `a` and `b` already share a common boundary neighbor `u != vert` (4-sided hole).
    let shared_hole_vert = boundary_adj.get(&a).and_then(|adj_a| {
        boundary_adj.get(&b).and_then(|adj_b| {
            adj_a
                .iter()
                .copied()
                .find(|&u| u != vert && u != a && u != b && adj_b.contains(&u))
        })
    });

    // 2. Otherwise check if any open boundary vertex lies within snap distance of `pred`.
    let snap_vert = shared_hole_vert.or_else(|| {
        boundary_verts
            .iter()
            .copied()
            .filter(|&u| u != vert && u != a && u != b)
            .min_by(|&u1, &u2| {
                let d1 = mesh.positions[u1 as usize].distance(pred);
                let d2 = mesh.positions[u2 as usize].distance(pred);
                d1.total_cmp(&d2)
            })
            .filter(|&u| mesh.positions[u as usize].distance(pred) <= snap_thresh)
    });

    let p_idx = match snap_vert {
        Some(existing) => existing,
        None => mesh.add_vertex(pred),
    };

    // Existing faces have (a -> vert) and (vert -> b); new quad uses opposite edges
    // (vert -> a) and (b -> vert), so winding is [vert, a, p_idx, b].
    let fi = mesh.add_face(&[vert, a, p_idx, b]);
    Some(fi)
}

/// Smart F2 quad fill from an open boundary edge `(a, b)`.
///
/// Extrudes a matching quad outward along the adjacent face's tangent plane, using the
/// average adjacent side-edge length for the extrusion distance. Snaps to existing
/// boundary vertices if they lie within threshold.
///
/// Returns the new face index, or `None` if `(a, b)` is not an open boundary edge.
pub fn f2_fill_from_edge(mesh: &mut Mesh, a: u32, b: u32) -> Option<u32> {
    if a == b || a as usize >= mesh.positions.len() || b as usize >= mesh.positions.len() {
        return None;
    }
    let he = mesh.half_edges();

    // Locate the unique boundary half-edge matching undirected edge (a, b).
    let bh = he.boundary_half_edges().into_iter().find(|&h| {
        let o = he.half_edges[h as usize].origin;
        let d = he.dest(h);
        (o == a && d == b) || (o == b && d == a)
    })?;

    let u = he.half_edges[bh as usize].origin;
    let w = he.dest(bh);
    let f = he.half_edges[bh as usize].face as usize;
    let normal = mesh.face_normal(f);
    if normal.length_squared() < 1e-12 {
        return None;
    }

    let pu = mesh.positions[u as usize];
    let pw = mesh.positions[w as usize];
    let edge_vec = pw - pu;
    let edge_len = edge_vec.length();
    if edge_len < 1e-12 {
        return None;
    }

    // Outward direction in face's tangent plane: e x n points outside a CCW face.
    let outward = edge_vec.cross(normal).normalize();
    if outward.length_squared() < 1e-12 {
        return None;
    }

    // Extrusion depth: average of the two side edges of face `f` incident to `u` and `w`.
    let prev_h = he.half_edges[bh as usize].prev;
    let next_h = he.half_edges[bh as usize].next;
    let prev_v = he.half_edges[prev_h as usize].origin;
    let next_v = he.dest(next_h);
    let len_u = mesh.positions[prev_v as usize].distance(pu);
    let len_w = mesh.positions[next_v as usize].distance(pw);
    let depth = if len_u > 1e-8 && len_w > 1e-8 {
        (len_u + len_w) * 0.5
    } else {
        edge_len
    };

    let target_u = pu + outward * depth;
    let target_w = pw + outward * depth;
    let snap_thresh = (depth * 0.05).max(1e-4);

    let mut boundary_verts: HashSet<u32> = HashSet::new();
    for &h in &he.boundary_half_edges() {
        boundary_verts.insert(he.half_edges[h as usize].origin);
        boundary_verts.insert(he.dest(h));
    }

    let find_or_add = |mesh: &mut Mesh, target: Vec3, forbid: &[u32]| -> u32 {
        if let Some(v) = boundary_verts
            .iter()
            .copied()
            .filter(|v| !forbid.contains(v))
            .min_by(|&v1, &v2| {
                mesh.positions[v1 as usize]
                    .distance(target)
                    .total_cmp(&mesh.positions[v2 as usize].distance(target))
            })
            .filter(|&v| mesh.positions[v as usize].distance(target) <= snap_thresh)
        {
            v
        } else {
            mesh.add_vertex(target)
        }
    };

    let nu = find_or_add(mesh, target_u, &[u, w]);
    let nw = find_or_add(mesh, target_w, &[u, w, nu]);

    // Existing face has (u -> w); new quad uses (w -> u), so [w, u, nu, nw].
    let fi = mesh.add_face(&[w, u, nu, nw]);
    Some(fi)
}

// ===========================================================================
// 3. Quick Attach
// ===========================================================================

/// Options for [`quick_attach`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuickAttachOptions {
    /// Weld distance for stitching patch vertices onto nearby `base` vertices (`0.0` disables welding).
    pub weld_distance: f32,
    /// Rotate the patch so its average normal aligns with the target face normal on `base`.
    pub align_normal: bool,
    /// Offset along the target surface normal after projection.
    pub offset: f32,
    /// If `true`, project every patch vertex individually onto the nearest surface point of `base`.
    pub project_per_vertex: bool,
}

impl Default for QuickAttachOptions {
    fn default() -> Self {
        Self {
            weld_distance: 0.01,
            align_normal: true,
            offset: 0.0,
            project_per_vertex: false,
        }
    }
}

/// Summary returned by [`quick_attach`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuickAttachReport {
    pub vertices_added: usize,
    pub faces_added: usize,
    pub vertices_welded: usize,
    pub target_face: Option<u32>,
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Möller–Trumbore ray-triangle intersection (returns ray parameter `t` for any real `t`).
fn ray_triangle_intersect(orig: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = orig - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    Some(t)
}

/// Shortest-arc quaternion rotating unit vector `from` to unit vector `to`.
fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
    let f = from.normalize();
    let t = to.normalize();
    if f.length_squared() < 0.5 || t.length_squared() < 0.5 {
        return Quat::IDENTITY;
    }
    let d = f.dot(t).clamp(-1.0, 1.0);
    if d > 0.99999 {
        return Quat::IDENTITY;
    }
    if d < -0.99999 {
        let axis = f.any_orthonormal();
        return Quat::from_axis_angle(axis, core::f32::consts::PI);
    }
    let c = f.cross(t);
    Quat {
        x: c.x,
        y: c.y,
        z: c.z,
        w: 1.0 + d,
    }
    .normalize()
}

/// Project `patch` onto the nearest surface of `base`, align orientation, optionally weld
/// boundary vertices within `opts.weld_distance`, and stitch into `base`.
pub fn quick_attach(base: &mut Mesh, patch: &Mesh, opts: &QuickAttachOptions) -> QuickAttachReport {
    if patch.positions.is_empty() {
        return QuickAttachReport::default();
    }
    let base_tris = base.triangulate();
    if base_tris.is_empty() {
        let v_before = base.vertex_count();
        let f_before = base.face_count();
        base.append(patch);
        return QuickAttachReport {
            vertices_added: base.vertex_count() - v_before,
            faces_added: base.face_count() - f_before,
            vertices_welded: 0,
            target_face: None,
        };
    }

    // Compute patch centroid and average normal.
    let mut centroid = Vec3::ZERO;
    for &p in &patch.positions {
        centroid += p;
    }
    centroid = centroid / (patch.positions.len() as f32);

    let mut patch_normal = Vec3::ZERO;
    for fi in 0..patch.faces.len() {
        patch_normal += patch.face_normal(fi) * patch.face_area(fi).max(1e-6);
    }
    patch_normal = if patch_normal.length_squared() > 1e-12 {
        patch_normal.normalize()
    } else {
        Vec3::Z
    };

    // Find target point on base: try ray along -patch_normal (and +patch_normal) first,
    // then fall back to nearest point on any triangle.
    let mut best_hit: Option<(f32, Vec3, Vec3, u32)> = None;
    for tri in &base_tris {
        let [a, b, c] = tri.verts.map(|i| base.positions[i as usize]);
        if let Some(t) = ray_triangle_intersect(centroid, -patch_normal, a, b, c) {
            let dist = t.abs();
            let hit_p = centroid - patch_normal * t;
            let hit_n = base.face_normal(tri.face as usize);
            if best_hit.is_none_or(|(bd, _, _, _)| dist < bd) {
                best_hit = Some((dist, hit_p, hit_n, tri.face));
            }
        }
    }

    let (_, hit_point, hit_normal, target_face) = match best_hit {
        Some(h) => h,
        None => {
            let mut closest = (f32::INFINITY, Vec3::ZERO, Vec3::Z, 0u32);
            for tri in &base_tris {
                let [a, b, c] = tri.verts.map(|i| base.positions[i as usize]);
                let cp = closest_point_on_triangle(centroid, a, b, c);
                let d2 = cp.distance(centroid);
                if d2 < closest.0 {
                    closest = (d2, cp, base.face_normal(tri.face as usize), tri.face);
                }
            }
            closest
        }
    };

    let rot = if opts.align_normal {
        quat_from_to(patch_normal, hit_normal)
    } else {
        Quat::IDENTITY
    };

    let mut transformed = patch.clone();
    for p in &mut transformed.positions {
        let mut q = hit_point + rot.rotate(*p - centroid) + hit_normal * opts.offset;
        if opts.project_per_vertex {
            let mut best_d = f32::INFINITY;
            let mut best_p = q;
            let mut best_n = hit_normal;
            for tri in &base_tris {
                let [a, b, c] = tri.verts.map(|i| base.positions[i as usize]);
                let cp = closest_point_on_triangle(q, a, b, c);
                let d = cp.distance(q);
                if d < best_d {
                    best_d = d;
                    best_p = cp;
                    best_n = base.face_normal(tri.face as usize);
                }
            }
            q = best_p + best_n * opts.offset;
        }
        *p = q;
    }

    let base_vert_count = base.vertex_count();
    let base_face_count = base.face_count();
    let patch_offset = base.append(&transformed) as usize;
    let mut vertices_welded = 0usize;

    if opts.weld_distance > 0.0 {
        // Weld patch vertices onto existing base vertices within weld_distance.
        let total = base.positions.len();
        let mut remap: Vec<u32> = (0..total as u32).collect();
        let mut removed = vec![false; total];
        for pv in patch_offset..total {
            let p = base.positions[pv];
            let mut best_bv: Option<(u32, f32)> = None;
            for bv in 0..base_vert_count {
                let d = base.positions[bv].distance(p);
                if d <= opts.weld_distance && best_bv.is_none_or(|(_, bd)| d < bd) {
                    best_bv = Some((bv as u32, d));
                }
            }
            if let Some((bv, _)) = best_bv {
                remap[pv] = bv;
                removed[pv] = true;
                vertices_welded += 1;
            }
        }

        if vertices_welded > 0 {
            // Compact positions and build final remap.
            let mut new_positions = Vec::with_capacity(total - vertices_welded);
            let mut compact_id = vec![NONE; total];
            for i in 0..total {
                if !removed[i] {
                    compact_id[i] = new_positions.len() as u32;
                    new_positions.push(base.positions[i]);
                }
            }
            let final_remap: Vec<u32> = (0..total)
                .map(|i| {
                    let target = remap[i] as usize;
                    compact_id[target]
                })
                .collect();
            base.positions = new_positions;
            base.remap_vertices(&final_remap);
        }
    }

    QuickAttachReport {
        vertices_added: base.vertex_count().saturating_sub(base_vert_count),
        faces_added: base.face_count().saturating_sub(base_face_count),
        vertices_welded,
        target_face: Some(target_face),
    }
}

// ===========================================================================
// 4. EasyOps / HardOps Non-Destructive Hard-Surface Stack & Pure-Rust BSP CSG
// ===========================================================================

/// Boolean / hard-surface cutter operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutterOp {
    Difference,
    Union,
    Intersect,
    /// Splits the base mesh into `A - B` and `A ∩ B`, keeping both shells.
    Slice,
    /// Cuts `A - B` and inserts a slightly inset panel derived from `A ∩ B`.
    Inset,
}

/// Optional live symmetry axes for [`HardSurfaceStack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MirrorAxes {
    pub x: bool,
    pub y: bool,
    pub z: bool,
    pub merge_distance: f32,
}

impl Default for MirrorAxes {
    fn default() -> Self {
        Self {
            x: false,
            y: false,
            z: false,
            merge_distance: 1e-4,
        }
    }
}

impl MirrorAxes {
    pub fn any(&self) -> bool {
        self.x || self.y || self.z
    }
}

/// One live cutter in a [`HardSurfaceStack`].
#[derive(Clone, Debug)]
pub struct HardSurfaceCutter {
    pub name: String,
    pub mesh: Mesh,
    pub transform: Mat4,
    pub op: CutterOp,
    pub enabled: bool,
    pub bevel_width: f32,
    pub bevel_segments: u32,
}

impl HardSurfaceCutter {
    pub fn new(name: impl Into<String>, mesh: Mesh, op: CutterOp) -> Self {
        Self {
            name: name.into(),
            mesh,
            transform: Mat4::IDENTITY,
            op,
            enabled: true,
            bevel_width: 0.0,
            bevel_segments: 1,
        }
    }
}

/// Non-destructive HardOps/EasyOps modifier stack.
#[derive(Clone, Debug)]
pub struct HardSurfaceStack {
    pub base: Mesh,
    pub cutters: Vec<HardSurfaceCutter>,
    pub mirror: Option<MirrorAxes>,
    /// Dihedral angle threshold (radians) for automatic sharp-edge marking.
    pub auto_sharp_angle: Option<f32>,
}

/// Evaluated output of [`HardSurfaceStack::evaluate`].
#[derive(Clone, Debug)]
pub struct HardSurfaceResult {
    pub mesh: Mesh,
    pub sharp_edge_count: usize,
    pub applied_cutters: usize,
}

/// Mark every manifold edge whose adjacent face normals meet at a dihedral angle
/// strictly greater than `angle_rad` as sharp (`mesh.set_sharp(a, b, true)`).
/// Returns the number of sharp edges marked.
pub fn mark_sharp_edges(mesh: &mut Mesh, angle_rad: f32) -> usize {
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for (a, b) in f.edges() {
            edge_faces.entry(edge_key(a, b)).or_default().push(fi);
        }
    }
    let normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let cos_thresh = angle_rad.cos();
    let mut count = 0usize;
    for ((a, b), faces) in edge_faces {
        if faces.len() == 2 {
            let n0 = normals[faces[0]];
            let n1 = normals[faces[1]];
            if n0.length_squared() > 0.5 && n1.length_squared() > 0.5 {
                let d = n0.dot(n1).clamp(-1.0, 1.0);
                if d < cos_thresh {
                    mesh.set_sharp(a, b, true);
                    count += 1;
                }
            }
        }
    }
    count
}

impl HardSurfaceStack {
    pub fn new(base: Mesh) -> Self {
        Self {
            base,
            cutters: Vec::new(),
            mirror: None,
            auto_sharp_angle: Some(30f32.to_radians()),
        }
    }

    pub fn add_cutter(&mut self, cutter: HardSurfaceCutter) -> usize {
        self.cutters.push(cutter);
        self.cutters.len() - 1
    }

    /// Evaluate the non-destructive stack: apply enabled cutters via BSP CSG,
    /// apply optional live mirroring, and mark auto-sharp edges.
    pub fn evaluate(&self) -> HardSurfaceResult {
        let mut current = self.base.clone();
        let mut applied_cutters = 0usize;

        for cutter in &self.cutters {
            if !cutter.enabled || cutter.mesh.faces.is_empty() {
                continue;
            }
            let mut cm = cutter.mesh.clone();
            if cutter.bevel_width > 0.0 && cutter.bevel_segments >= 1 {
                let bev = Modifier::Bevel {
                    width: cutter.bevel_width,
                    segments: cutter.bevel_segments,
                    angle: 30f32.to_radians(),
                };
                cm = bev.apply(&cm);
            }
            cm.transform(&cutter.transform);
            current = csg_boolean(&current, &cm, cutter.op);
            applied_cutters += 1;
        }

        if let Some(m) = self.mirror {
            if m.any() {
                let mir = Modifier::Mirror {
                    x: m.x,
                    y: m.y,
                    z: m.z,
                    merge: m.merge_distance > 0.0,
                    merge_distance: m.merge_distance,
                };
                current = mir.apply(&current);
                ops::remove_doubled_faces(&mut current);
            }
        }

        let sharp_edge_count = match self.auto_sharp_angle {
            Some(ang) => mark_sharp_edges(&mut current, ang),
            None => 0,
        };

        HardSurfaceResult {
            mesh: current,
            sharp_edge_count,
            applied_cutters,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust BSP Boolean CSG
// ---------------------------------------------------------------------------

const BSP_EPS: f32 = 1e-5;
const MAX_BSP_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug)]
struct BspPlane {
    normal: Vec3,
    w: f32,
}

impl BspPlane {
    fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
        let n = (b - a).cross(c - a);
        let len = n.length();
        if len < 1e-10 {
            return None;
        }
        let normal = n / len;
        Some(Self {
            normal,
            w: normal.dot(a),
        })
    }

    fn flip(&mut self) {
        self.normal = -self.normal;
        self.w = -self.w;
    }

    fn split_polygon(
        &self,
        poly: BspPoly,
        front: &mut Vec<BspPoly>,
        back: &mut Vec<BspPoly>,
        coplanar: Option<&mut Vec<BspPoly>>,
    ) {
        const COPLANAR: u8 = 0;
        const FRONT: u8 = 1;
        const BACK: u8 = 2;
        const SPANNING: u8 = 3;

        let mut poly_type = 0u8;
        let mut types = Vec::with_capacity(poly.verts.len());
        for &v in &poly.verts {
            let t = self.normal.dot(v) - self.w;
            let ty = if t < -BSP_EPS {
                BACK
            } else if t > BSP_EPS {
                FRONT
            } else {
                COPLANAR
            };
            poly_type |= ty;
            types.push(ty);
        }

        match poly_type {
            COPLANAR => {
                if let Some(cop) = coplanar {
                    cop.push(poly);
                } else if self.normal.dot(poly.plane.normal) > 0.0 {
                    front.push(poly);
                } else {
                    back.push(poly);
                }
            }
            FRONT => front.push(poly),
            BACK => back.push(poly),
            SPANNING => {
                let mut f_verts = Vec::new();
                let mut b_verts = Vec::new();
                let n = poly.verts.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let ti = types[i];
                    let tj = types[j];
                    let vi = poly.verts[i];
                    let vj = poly.verts[j];
                    if ti != BACK {
                        f_verts.push(vi);
                    }
                    if ti != FRONT {
                        b_verts.push(vi);
                    }
                    if (ti | tj) == SPANNING {
                        let denom = self.normal.dot(vj - vi);
                        if denom.abs() > 1e-12 {
                            let t = ((self.w - self.normal.dot(vi)) / denom).clamp(0.0, 1.0);
                            let v = vi.lerp(vj, t);
                            f_verts.push(v);
                            b_verts.push(v);
                        }
                    }
                }
                if f_verts.len() >= 3 {
                    front.push(BspPoly {
                        verts: f_verts,
                        plane: poly.plane,
                    });
                }
                if b_verts.len() >= 3 {
                    back.push(BspPoly {
                        verts: b_verts,
                        plane: poly.plane,
                    });
                }
            }
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
struct BspPoly {
    verts: Vec<Vec3>,
    plane: BspPlane,
}

impl BspPoly {
    fn flip(&mut self) {
        self.verts.reverse();
        self.plane.flip();
    }
}

#[derive(Clone, Debug)]
struct BspNode {
    plane: Option<BspPlane>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
    polygons: Vec<BspPoly>,
}

impl BspNode {
    fn new(polys: Vec<BspPoly>) -> Self {
        let mut node = Self {
            plane: None,
            front: None,
            back: None,
            polygons: Vec::new(),
        };
        node.build(polys, 0);
        node
    }

    fn build(&mut self, polys: Vec<BspPoly>, depth: usize) {
        if polys.is_empty() {
            return;
        }
        if depth >= MAX_BSP_DEPTH {
            self.polygons.extend(polys);
            return;
        }
        if self.plane.is_none() {
            self.plane = Some(polys[0].plane);
        }
        let plane = self.plane.unwrap();
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polys {
            plane.split_polygon(p, &mut front, &mut back, Some(&mut self.polygons));
        }
        if !front.is_empty() {
            let f = self.front.get_or_insert_with(|| {
                Box::new(BspNode {
                    plane: None,
                    front: None,
                    back: None,
                    polygons: Vec::new(),
                })
            });
            f.build(front, depth + 1);
        }
        if !back.is_empty() {
            let b = self.back.get_or_insert_with(|| {
                Box::new(BspNode {
                    plane: None,
                    front: None,
                    back: None,
                    polygons: Vec::new(),
                })
            });
            b.build(back, depth + 1);
        }
    }

    fn invert(&mut self) {
        for p in &mut self.polygons {
            p.flip();
        }
        if let Some(ref mut plane) = self.plane {
            plane.flip();
        }
        if let Some(ref mut f) = self.front {
            f.invert();
        }
        if let Some(ref mut b) = self.back {
            b.invert();
        }
        core::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polys: Vec<BspPoly>) -> Vec<BspPoly> {
        let Some(plane) = self.plane else {
            return polys;
        };
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polys {
            plane.split_polygon(p, &mut front, &mut back, None);
        }
        if let Some(ref f) = self.front {
            front = f.clip_polygons(front);
        }
        if let Some(ref b) = self.back {
            back = b.clip_polygons(back);
        } else {
            back.clear();
        }
        front.extend(back);
        front
    }

    fn clip_to(&mut self, other: &BspNode) {
        let polys = core::mem::take(&mut self.polygons);
        self.polygons = other.clip_polygons(polys);
        if let Some(ref mut f) = self.front {
            f.clip_to(other);
        }
        if let Some(ref mut b) = self.back {
            b.clip_to(other);
        }
    }

    fn all_polygons(&self) -> Vec<BspPoly> {
        let mut out = self.polygons.clone();
        if let Some(ref f) = self.front {
            out.extend(f.all_polygons());
        }
        if let Some(ref b) = self.back {
            out.extend(b.all_polygons());
        }
        out
    }
}

fn mesh_to_bsp_polys(m: &Mesh) -> Vec<BspPoly> {
    let mut polys = Vec::new();
    for tri in m.triangulate() {
        let [a, b, c] = tri.verts.map(|i| m.positions[i as usize]);
        if let Some(plane) = BspPlane::from_points(a, b, c) {
            polys.push(BspPoly {
                verts: vec![a, b, c],
                plane,
            });
        }
    }
    polys
}

fn bsp_polys_to_mesh(polys: Vec<BspPoly>) -> Mesh {
    let mut m = Mesh::new();
    for p in polys {
        if p.verts.len() < 3 {
            continue;
        }
        // Fan-triangulate convex BSP polygon into triangles for clean manifoldness.
        let base = m.positions.len() as u32;
        for &v in &p.verts {
            m.positions.push(v);
        }
        for i in 1..(p.verts.len() - 1) {
            let v0 = base;
            let v1 = base + i as u32;
            let v2 = base + (i + 1) as u32;
            let area2 = (m.positions[v1 as usize] - m.positions[v0 as usize])
                .cross(m.positions[v2 as usize] - m.positions[v0 as usize])
                .length_squared();
            if area2 > 1e-12 {
                m.faces.push(Face::new(vec![v0, v1, v2]));
            }
        }
    }
    m.weld(1e-5);
    m.remove_unused_vertices();
    m
}

fn bsp_union(a_polys: Vec<BspPoly>, b_polys: Vec<BspPoly>) -> Mesh {
    let mut a = BspNode::new(a_polys);
    let mut b = BspNode::new(b_polys);
    a.clip_to(&b);
    b.clip_to(&a);
    b.invert();
    b.clip_to(&a);
    b.invert();
    a.build(b.all_polygons(), 0);
    bsp_polys_to_mesh(a.all_polygons())
}

fn bsp_difference(a_polys: Vec<BspPoly>, b_polys: Vec<BspPoly>) -> Mesh {
    let mut a = BspNode::new(a_polys);
    let mut b = BspNode::new(b_polys);
    a.invert();
    a.clip_to(&b);
    b.clip_to(&a);
    b.invert();
    b.clip_to(&a);
    b.invert();
    a.build(b.all_polygons(), 0);
    a.invert();
    bsp_polys_to_mesh(a.all_polygons())
}

fn bsp_intersect(a_polys: Vec<BspPoly>, b_polys: Vec<BspPoly>) -> Mesh {
    let mut a = BspNode::new(a_polys);
    let mut b = BspNode::new(b_polys);
    a.invert();
    b.clip_to(&a);
    b.invert();
    a.clip_to(&b);
    b.clip_to(&a);
    a.build(b.all_polygons(), 0);
    a.invert();
    bsp_polys_to_mesh(a.all_polygons())
}

/// Pure-Rust BSP boolean CSG operation between two closed polyhedral meshes.
pub fn csg_boolean(a: &Mesh, b: &Mesh, op: CutterOp) -> Mesh {
    let a_polys = mesh_to_bsp_polys(a);
    let b_polys = mesh_to_bsp_polys(b);
    if a_polys.is_empty() {
        return match op {
            CutterOp::Union => b.clone(),
            _ => Mesh::new(),
        };
    }
    if b_polys.is_empty() {
        return match op {
            CutterOp::Intersect => Mesh::new(),
            _ => a.clone(),
        };
    }
    match op {
        CutterOp::Union => bsp_union(a_polys, b_polys),
        CutterOp::Difference => bsp_difference(a_polys, b_polys),
        CutterOp::Intersect => bsp_intersect(a_polys, b_polys),
        CutterOp::Slice => {
            let mut diff = bsp_difference(a_polys.clone(), b_polys.clone());
            let inter = bsp_intersect(a_polys, b_polys);
            diff.append(&inter);
            diff
        }
        CutterOp::Inset => {
            let mut diff = bsp_difference(a_polys.clone(), b_polys.clone());
            let mut inter = bsp_intersect(a_polys, b_polys);
            if !inter.positions.is_empty() {
                let c = inter.bounds().center();
                for p in &mut inter.positions {
                    *p = c + (*p - c) * 0.92;
                }
                diff.append(&inter);
            }
            diff
        }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn edge_loop_traces_sphere_equator_and_grid_strip() {
        let sphere = primitives::uv_sphere(16, 8, 1.0);
        let he = sphere.half_edges();
        // Find an equator edge.
        let eq_edge = (0..he.half_edges.len() as u32)
            .find_map(|h| {
                let o = he.half_edges[h as usize].origin;
                let d = he.dest(h);
                if sphere.positions[o as usize].z.abs() < 1e-4 && sphere.positions[d as usize].z.abs() < 1e-4 {
                    Some((o, d))
                } else {
                    None
                }
            })
            .unwrap();
        let verts = edge_loop_from_edge(&sphere, eq_edge.0, eq_edge.1);
        assert_eq!(verts.len(), 16, "equator loop should have 16 unique vertices");

        // Open grid loop.
        let grid = primitives::grid(4, 4, 4.0);
        // Middle horizontal row j=2: row stride is 5, vertices 10..=14.
        let loop_v = edge_loop_from_edge(&grid, 11, 12);
        assert_eq!(loop_v.len(), 5);
        assert!(loop_v.contains(&10) && loop_v.contains(&14));
    }

    #[test]
    fn edge_flow_restores_cylinder_curvature() {
        // Build an open quad tube (5 rings along Z, 16 segments around) on a circle of radius 1.0,
        // then flatten the middle ring inward and verify set_edge_flow restores it back to radius ~1.0.
        let segs = 16u32;
        let rings = 5u32;
        let mut m = Mesh::new();
        for r in 0..rings {
            let z = r as f32 - 2.0;
            for s in 0..segs {
                let ang = core::f32::consts::TAU * s as f32 / segs as f32;
                // Slightly curved barrel profile in Z: radius = 1.0 + 0.5 * cos(z * 0.5)
                let rad = 2.0 - 0.1 * z * z;
                m.add_vertex(Vec3::new(rad * ang.cos(), rad * ang.sin(), z));
            }
        }
        for r in 0..(rings - 1) {
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                let a = r * segs + s;
                let b = r * segs + s1;
                let c = (r + 1) * segs + s1;
                let d = (r + 1) * segs + s;
                m.add_face(&[a, b, c, d]);
            }
        }

        // Record original middle ring (r = 2, z = 0, rad = 2.0).
        let mid_ring: Vec<u32> = (0..segs).map(|s| 2 * segs + s).collect();
        let orig_r = 2.0f32;

        // Pinch the middle ring inward to rad = 1.2.
        for &v in &mid_ring {
            let p = m.positions[v as usize];
            let r_now = (p.x * p.x + p.y * p.y).sqrt();
            m.positions[v as usize] = Vec3::new(p.x / r_now * 1.2, p.y / r_now * 1.2, p.z);
        }

        let moved = set_edge_flow(&mut m, &mid_ring, &EdgeFlowOptions::default());
        assert_eq!(moved, segs as usize);

        for &v in &mid_ring {
            let p = m.positions[v as usize];
            let r_restored = (p.x * p.x + p.y * p.y).sqrt();
            assert!(
                (r_restored - orig_r).abs() < 0.05,
                "expected radius near {orig_r}, got {r_restored}"
            );
        }
    }

    #[test]
    fn edge_flow_respects_preserve_boundary_and_zero_tension() {
        let mut g = primitives::grid(4, 4, 4.0);
        // Curve the grid along Y into a circular arc in XZ.
        for p in &mut g.positions {
            let x = p.x;
            p.z = -(x * x) * 0.15;
        }
        // Perturb middle vertical column (i = 2): indices 2, 7, 12, 17, 22.
        let col = vec![2u32, 7, 12, 17, 22];
        let b0_before = g.positions[2];
        let b4_before = g.positions[22];
        for &v in &col {
            g.positions[v as usize].z -= 1.0;
        }
        g.positions[2] = b0_before;
        g.positions[22] = b4_before;

        let opts = EdgeFlowOptions {
            tension: 0.0,
            iterations: 1,
            min_angle: 0.0,
            preserve_boundary: true,
        };
        let moved = set_edge_flow(&mut g, &col, &opts);
        assert_eq!(moved, 3, "only the 3 interior vertices should move");
        assert_eq!(g.positions[2], b0_before);
        assert_eq!(g.positions[22], b4_before);
        // With tension=0, vertex 12 should be at the linear midpoint of vertices 11 and 13.
        let expected_mid = (g.positions[11] + g.positions[13]) * 0.5;
        assert!(g.positions[12].approx_eq(expected_mid, 1e-5));
    }

    #[test]
    fn f2_fill_from_vertex_creates_parallelogram_and_closes_hole() {
        // Start with an L-shaped 3-quad grid (2x2 grid with top-right quad removed).
        let mut m = primitives::grid(2, 2, 2.0);
        // grid(2, 2, 2.0) has 4 faces: (0,0), (1,0), (0,1), (1,1). Remove face 3 (top-right).
        m.faces.remove(3);
        let center_v = 4u32; // (0, 0, 0)

        let f_new = f2_fill_from_vertex(&mut m, center_v).expect("should fill L-corner");
        assert_eq!(m.face_count(), 4);
        assert_eq!(m.faces[f_new as usize].verts.len(), 4);
        // Center vertex should now have consistent outward +Z normal on the new face.
        let n = m.face_normal(f_new as usize);
        assert!(n.z > 0.99, "expected +Z normal, got {n:?}");
        m.validate().unwrap();
    }

    #[test]
    fn f2_fill_from_edge_extrudes_quad_outward() {
        let mut m = primitives::plane(2.0);
        // grid(1, 1, 2.0) vertices: 0=(-1,-1,0), 1=(1,-1,0), 2=(-1,1,0), 3=(1,1,0); face [0,1,3,2].
        let fi = f2_fill_from_edge(&mut m, 1, 3).expect("should extrude from right boundary edge");
        assert_eq!(m.face_count(), 2);
        assert_eq!(m.vertex_count(), 6);
        let n = m.face_normal(fi as usize);
        assert!(n.z > 0.99, "extruded quad normal should match +Z, got {n:?}");
        // New quad center should be at x = 2.0, y = 0.0, z = 0.0.
        let c = m.face_center(fi as usize);
        assert!(c.approx_eq(Vec3::new(2.0, 0.0, 0.0), 1e-4), "center was {c:?}");
        m.validate().unwrap();
    }

    #[test]
    fn quick_attach_projects_aligns_and_welds_patch() {
        let mut base = primitives::cube(2.0);
        // Create a small flat plane patch hovering above the +Z face (z = 1.0) and tilted.
        let mut patch = primitives::plane(0.5);
        patch.transform(&Mat4::from_trs(
            Vec3::new(0.0, 0.0, 3.0),
            Quat::from_axis_angle(Vec3::X, 0.35),
            Vec3::ONE,
        ));

        let rep = quick_attach(
            &mut base,
            &patch,
            &QuickAttachOptions {
                weld_distance: 0.0,
                align_normal: true,
                offset: 0.0,
                project_per_vertex: false,
            },
        );
        assert_eq!(rep.faces_added, 1);
        assert_eq!(rep.vertices_added, 4);
        assert!(rep.target_face.is_some());

        // Attached face should now lie on z = 1.0 with normal +Z.
        let last_f = base.face_count() - 1;
        let c = base.face_center(last_f);
        let n = base.face_normal(last_f);
        assert!((c.z - 1.0).abs() < 1e-4, "expected z=1.0, got {c:?}");
        assert!(n.z > 0.99, "expected +Z normal, got {n:?}");
        base.validate().unwrap();

        // Test welding when patch matches a face's corners.
        let mut base2 = primitives::plane(2.0);
        let mut patch2 = primitives::plane(2.0);
        patch2.translate(Vec3::new(0.0, 0.0, 0.5));
        let rep2 = quick_attach(
            &mut base2,
            &patch2,
            &QuickAttachOptions {
                weld_distance: 0.05,
                align_normal: true,
                offset: 0.0,
                project_per_vertex: false,
            },
        );
        assert_eq!(rep2.vertices_welded, 4);
        assert_eq!(base2.vertex_count(), 4);
        base2.validate().unwrap();
    }

    #[test]
    fn bsp_csg_boolean_volumes_are_accurate() {
        // Cube A: [-1, 1]^3 (volume 8).
        // Cube B: [0, 2] x [-1, 1] x [-1, 1] (volume 8, overlap [0, 1] x [-1, 1]^2 has volume 4).
        let a = primitives::cube(2.0);
        let mut b = primitives::cube(2.0);
        b.translate(Vec3::new(1.0, 0.0, 0.0));

        let diff = csg_boolean(&a, &b, CutterOp::Difference);
        diff.validate().unwrap();
        assert!(
            (diff.volume() - 4.0).abs() < 0.05,
            "difference volume should be ~4.0, got {}",
            diff.volume()
        );

        let inter = csg_boolean(&a, &b, CutterOp::Intersect);
        inter.validate().unwrap();
        assert!(
            (inter.volume() - 4.0).abs() < 0.05,
            "intersect volume should be ~4.0, got {}",
            inter.volume()
        );

        let uni = csg_boolean(&a, &b, CutterOp::Union);
        uni.validate().unwrap();
        assert!(
            (uni.volume() - 12.0).abs() < 0.05,
            "union volume should be ~12.0, got {}",
            uni.volume()
        );

        let slice = csg_boolean(&a, &b, CutterOp::Slice);
        slice.validate().unwrap();
        assert!(
            (slice.volume() - 8.0).abs() < 0.1,
            "slice total volume should be ~8.0, got {}",
            slice.volume()
        );

        let inset = csg_boolean(&a, &b, CutterOp::Inset);
        inset.validate().unwrap();
        assert!(inset.face_count() > diff.face_count());
    }

    #[test]
    fn hard_surface_stack_evaluates_cutters_mirror_and_sharp_edges() {
        // Base cube shifted to +X so mirroring across X produces a symmetric pair.
        let mut base = primitives::cube(2.0);
        base.translate(Vec3::new(1.5, 0.0, 0.0));

        let mut stack = HardSurfaceStack::new(base);
        let mut cutter = HardSurfaceCutter::new("slot", primitives::cube(1.0), CutterOp::Difference);
        cutter.transform = Mat4::translation(Vec3::new(2.0, 0.0, 0.8));
        stack.add_cutter(cutter);

        // Disabled cutter should be ignored.
        let mut disabled = HardSurfaceCutter::new("ignored", primitives::cube(5.0), CutterOp::Difference);
        disabled.enabled = false;
        stack.add_cutter(disabled);

        stack.mirror = Some(MirrorAxes {
            x: true,
            y: false,
            z: false,
            merge_distance: 1e-4,
        });
        stack.auto_sharp_angle = Some(30f32.to_radians());

        let res = stack.evaluate();
        res.mesh.validate().unwrap();
        assert_eq!(res.applied_cutters, 1);
        assert!(res.sharp_edge_count > 0, "cube with boolean cut should have sharp edges");
        // Mirrored mesh should span both -X and +X symmetrically.
        let b = res.mesh.bounds();
        assert!((b.min.x + b.max.x).abs() < 1e-3, "expected X-symmetric bounds, got {b:?}");
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! 2D Parametric CAD Constraint Sketcher & 3D Solid Generation (Extrude / Revolve).
//!
//! Provides a 2D sketch embedded on an arbitrary 3D [`SketchPlane`], geometric entities
//! (points, lines, circles, arcs), 15 algebraic/geometric constraint types, an iterative
//! damped Gauss-Newton / Levenberg-Marquardt solver, and closed-manifold 3D extrusion
//! and revolution of solved 2D profiles.

use crate::math::{Mat3, Vec2, Vec3};
use crate::mesh::Mesh;
use core::f32::consts::TAU;

// ===========================================================================
// 1. Sketch Plane
// ===========================================================================

/// Local 2D coordinate frame embedded in 3D space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchPlane {
    pub origin: Vec3,
    pub u_axis: Vec3,
    pub v_axis: Vec3,
}

impl Default for SketchPlane {
    fn default() -> Self {
        Self::xy()
    }
}

impl SketchPlane {
    /// Construct an orthonormal sketch plane from an origin and two spanning axes.
    pub fn new(origin: Vec3, u_axis: Vec3, v_axis: Vec3) -> Self {
        let u = if u_axis.length_squared() > 1e-12 {
            u_axis.normalize()
        } else {
            Vec3::X
        };
        let n = u.cross(v_axis);
        let v = if n.length_squared() > 1e-12 {
            n.normalize().cross(u).normalize()
        } else {
            u.any_orthonormal()
        };
        Self {
            origin,
            u_axis: u,
            v_axis: v,
        }
    }

    pub fn xy() -> Self {
        Self {
            origin: Vec3::ZERO,
            u_axis: Vec3::X,
            v_axis: Vec3::Y,
        }
    }

    pub fn xz() -> Self {
        Self {
            origin: Vec3::ZERO,
            u_axis: Vec3::X,
            v_axis: Vec3::Z,
        }
    }

    pub fn yz() -> Self {
        Self {
            origin: Vec3::ZERO,
            u_axis: Vec3::Y,
            v_axis: Vec3::Z,
        }
    }

    /// Build a sketch plane centered on `mesh.faces[face_idx]`, with `+normal` matching
    /// the face's outward Newell normal.
    pub fn from_face(mesh: &Mesh, face_idx: usize) -> Option<Self> {
        let face = mesh.faces.get(face_idx)?;
        if face.verts.len() < 3 {
            return None;
        }
        let normal = mesh.face_normal(face_idx);
        if normal.length_squared() < 1e-12 {
            return None;
        }
        let origin = mesh.face_center(face_idx);
        let mut u = Vec3::ZERO;
        for (a, b) in face.edges() {
            let e = mesh.positions[b as usize] - mesh.positions[a as usize];
            let proj = e - normal * e.dot(normal);
            if proj.length_squared() > 1e-12 {
                u = proj.normalize();
                break;
            }
        }
        if u.length_squared() < 0.5 {
            u = normal.any_orthonormal();
        }
        let v = normal.cross(u).normalize();
        Some(Self {
            origin,
            u_axis: u,
            v_axis: v,
        })
    }

    /// Unit normal of the sketch plane (`u_axis x v_axis`).
    pub fn normal(&self) -> Vec3 {
        self.u_axis.cross(self.v_axis).normalize()
    }

    /// Lift a 2D sketch point into 3D world space.
    pub fn to_3d(&self, p: Vec2) -> Vec3 {
        self.origin + self.u_axis * p.x + self.v_axis * p.y
    }

    /// Project a 3D world point onto this 2D sketch plane.
    pub fn to_2d(&self, p: Vec3) -> Vec2 {
        let d = p - self.origin;
        Vec2::new(d.dot(self.u_axis), d.dot(self.v_axis))
    }
}

// ===========================================================================
// 2. Entities & Constraints
// ===========================================================================

pub type PointId = u32;
pub type LineId = u32;
pub type CircleId = u32;
pub type ArcId = u32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchPoint {
    pub id: PointId,
    pub pos: Vec2,
    pub fixed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SketchLine {
    pub id: LineId,
    pub a: PointId,
    pub b: PointId,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchCircle {
    pub id: CircleId,
    pub center: PointId,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SketchArc {
    pub id: ArcId,
    pub center: PointId,
    pub start: PointId,
    pub end: PointId,
}

/// Parametric geometric constraint in a 2D [`Sketch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    Fixed(PointId, Vec2),
    Coincident(PointId, PointId),
    Distance(PointId, PointId, f32),
    Horizontal(PointId, PointId),
    Vertical(PointId, PointId),
    Parallel(LineId, LineId),
    Perpendicular(LineId, LineId),
    EqualLength(LineId, LineId),
    /// Directed angle (radians) from the first line's direction to the second line's direction.
    Angle(LineId, LineId, f32),
    PointOnLine(PointId, LineId),
    PointOnCircle(PointId, CircleId),
    TangentLineCircle(LineId, CircleId),
    TangentCircleCircle(CircleId, CircleId),
    Concentric(CircleId, CircleId),
    Radius(CircleId, f32),
}

/// Result summary from [`Sketch::solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveReport {
    pub converged: bool,
    pub iterations: usize,
    pub max_residual: f32,
    /// Estimated remaining degrees of freedom (`free_variables - numerical_rank(J)`).
    pub dof_estimate: i32,
}

// ===========================================================================
// 3. Sketch Container & Levenberg-Marquardt Solver
// ===========================================================================

/// 2D parametric CAD sketch on a [`SketchPlane`].
#[derive(Clone, Debug, Default)]
pub struct Sketch {
    pub plane: SketchPlane,
    pub points: Vec<SketchPoint>,
    pub lines: Vec<SketchLine>,
    pub circles: Vec<SketchCircle>,
    pub arcs: Vec<SketchArc>,
    pub constraints: Vec<Constraint>,
}

impl Sketch {
    pub fn new(plane: SketchPlane) -> Self {
        Self {
            plane,
            ..Default::default()
        }
    }

    pub fn add_point(&mut self, pos: Vec2, fixed: bool) -> PointId {
        let id = self.points.len() as PointId;
        self.points.push(SketchPoint { id, pos, fixed });
        id
    }

    pub fn add_line(&mut self, a: PointId, b: PointId) -> LineId {
        let id = self.lines.len() as LineId;
        self.lines.push(SketchLine { id, a, b });
        id
    }

    pub fn add_circle(&mut self, center: PointId, radius: f32) -> CircleId {
        let id = self.circles.len() as CircleId;
        self.circles.push(SketchCircle {
            id,
            center,
            radius: radius.max(1e-4),
        });
        id
    }

    pub fn add_arc(&mut self, center: PointId, start: PointId, end: PointId) -> ArcId {
        let id = self.arcs.len() as ArcId;
        self.arcs.push(SketchArc {
            id,
            center,
            start,
            end,
        });
        id
    }

    pub fn add_constraint(&mut self, c: Constraint) {
        self.constraints.push(c);
    }

    pub fn point(&self, id: PointId) -> Option<&SketchPoint> {
        self.points.get(id as usize)
    }

    pub fn circle(&self, id: CircleId) -> Option<&SketchCircle> {
        self.circles.get(id as usize)
    }

    /// Solve all constraints using an iterative damped Gauss-Newton / Levenberg-Marquardt
    /// nonlinear least-squares solver in `f64` precision.
    pub fn solve(&mut self, max_iters: usize, tol: f32) -> SolveReport {
        // Map free scalar variables into parameter vector `x`.
        // Each non-fixed point -> 2 vars (x, y); each circle -> 1 var (radius).
        let mut pt_var_idx: Vec<Option<usize>> = vec![None; self.points.len()];
        let mut circ_var_idx: Vec<Option<usize>> = vec![None; self.circles.len()];
        let mut x: Vec<f64> = Vec::new();

        for (i, pt) in self.points.iter().enumerate() {
            if !pt.fixed {
                pt_var_idx[i] = Some(x.len());
                x.push(pt.pos.x as f64);
                x.push(pt.pos.y as f64);
            }
        }
        for (i, c) in self.circles.iter().enumerate() {
            circ_var_idx[i] = Some(x.len());
            x.push(c.radius as f64);
        }

        let n_vars = x.len();
        let eval_r = |xv: &[f64]| -> Vec<f64> {
            self.evaluate_residuals(xv, &pt_var_idx, &circ_var_idx)
        };

        let mut r = eval_r(&x);
        let n_eqs = r.len();
        let max_abs = |v: &[f64]| -> f64 { v.iter().fold(0.0f64, |acc, &e| acc.max(e.abs())) };
        let cost_of = |v: &[f64]| -> f64 { v.iter().map(|&e| e * e).sum::<f64>() };

        if n_eqs == 0 {
            return SolveReport {
                converged: true,
                iterations: 0,
                max_residual: 0.0,
                dof_estimate: n_vars as i32,
            };
        }

        let tol64 = (tol as f64).max(1e-12);
        let mut lambda = 1e-3f64;
        let mut iters = 0usize;
        let mut last_j: Vec<Vec<f64>> = Vec::new();

        for iter in 0..max_iters {
            let max_r = max_abs(&r);
            if max_r <= tol64 || n_vars == 0 {
                last_j = compute_jacobian(&eval_r, &x, n_eqs);
                iters = iter;
                break;
            }
            iters = iter + 1;

            let j_mat = compute_jacobian(&eval_r, &x, n_eqs);
            let cur_cost = cost_of(&r);

            // Build normal equations: A = J^T J, g = -J^T r.
            let mut jtj = vec![vec![0.0f64; n_vars]; n_vars];
            let mut g = vec![0.0f64; n_vars];
            for row in 0..n_eqs {
                let rr = r[row];
                let jrow = &j_mat[row];
                for c in 0..n_vars {
                    let jc = jrow[c];
                    if jc == 0.0 {
                        continue;
                    }
                    g[c] -= jc * rr;
                    for c2 in c..n_vars {
                        jtj[c][c2] += jc * jrow[c2];
                    }
                }
            }
            for c in 0..n_vars {
                for c2 in 0..c {
                    jtj[c][c2] = jtj[c2][c];
                }
            }

            // Try Levenberg-Marquardt step with adaptive damping.
            let mut accepted = false;
            for _ in 0..10 {
                let mut a = jtj.clone();
                for i in 0..n_vars {
                    let diag = a[i][i].abs().max(1.0);
                    a[i][i] += lambda * diag;
                }
                if let Some(dx) = solve_linear_system(&mut a, &g) {
                    let mut x_try = x.clone();
                    for i in 0..n_vars {
                        x_try[i] += dx[i];
                    }
                    // Keep circle radii positive.
                    for idx in circ_var_idx.iter().flatten() {
                        if x_try[*idx] < 1e-4 {
                            x_try[*idx] = 1e-4;
                        }
                    }
                    let r_try = eval_r(&x_try);
                    let try_cost = cost_of(&r_try);
                    if try_cost < cur_cost {
                        x = x_try;
                        r = r_try;
                        lambda = (lambda * 0.3).max(1e-10);
                        accepted = true;
                        break;
                    }
                }
                lambda = (lambda * 5.0).min(1e9);
            }

            last_j = j_mat;
            if !accepted {
                // Local minimum or stalled.
                break;
            }
        }

        let final_max = max_abs(&r) as f32;
        if last_j.is_empty() && n_vars > 0 {
            last_j = compute_jacobian(&eval_r, &x, n_eqs);
        }

        // Write solved variables back to sketch entities.
        for (i, slot) in pt_var_idx.iter().enumerate() {
            if let Some(idx) = slot {
                self.points[i].pos = Vec2::new(x[*idx] as f32, x[*idx + 1] as f32);
            }
        }
        for (i, slot) in circ_var_idx.iter().enumerate() {
            if let Some(idx) = slot {
                self.circles[i].radius = (x[*idx] as f32).max(1e-4);
            }
        }

        let rank = if n_vars == 0 {
            0
        } else {
            numerical_rank(&last_j, n_vars, 1e-6)
        };
        let dof_estimate = n_vars as i32 - rank as i32;

        SolveReport {
            converged: final_max <= tol,
            iterations: iters,
            max_residual: final_max,
            dof_estimate,
        }
    }

    fn evaluate_residuals(
        &self,
        x: &[f64],
        pt_var_idx: &[Option<usize>],
        circ_var_idx: &[Option<usize>],
    ) -> Vec<f64> {
        let pt_pos = |id: PointId| -> (f64, f64) {
            let i = id as usize;
            if let Some(Some(idx)) = pt_var_idx.get(i) {
                (x[*idx], x[*idx + 1])
            } else if let Some(p) = self.points.get(i) {
                (p.pos.x as f64, p.pos.y as f64)
            } else {
                (0.0, 0.0)
            }
        };

        let circ_rad = |id: CircleId| -> f64 {
            let i = id as usize;
            if let Some(Some(idx)) = circ_var_idx.get(i) {
                x[*idx]
            } else if let Some(c) = self.circles.get(i) {
                c.radius as f64
            } else {
                0.0
            }
        };

        let line_pts = |id: LineId| -> Option<((f64, f64), (f64, f64))> {
            let l = self.lines.get(id as usize)?;
            Some((pt_pos(l.a), pt_pos(l.b)))
        };

        let mut out = Vec::with_capacity(self.constraints.len() * 2);
        for &c in &self.constraints {
            match c {
                Constraint::Fixed(p, target) => {
                    let (px, py) = pt_pos(p);
                    out.push(px - target.x as f64);
                    out.push(py - target.y as f64);
                }
                Constraint::Coincident(a, b) => {
                    let (ax, ay) = pt_pos(a);
                    let (bx, by) = pt_pos(b);
                    out.push(ax - bx);
                    out.push(ay - by);
                }
                Constraint::Distance(a, b, d) => {
                    let (ax, ay) = pt_pos(a);
                    let (bx, by) = pt_pos(b);
                    let dist = ((ax - bx).powi(2) + (ay - by).powi(2) + 1e-18).sqrt();
                    out.push(dist - d as f64);
                }
                Constraint::Horizontal(a, b) => {
                    let (_, ay) = pt_pos(a);
                    let (_, by) = pt_pos(b);
                    out.push(ay - by);
                }
                Constraint::Vertical(a, b) => {
                    let (ax, _) = pt_pos(a);
                    let (bx, _) = pt_pos(b);
                    out.push(ax - bx);
                }
                Constraint::Parallel(l1, l2) => {
                    if let (Some((a1, b1)), Some((a2, b2))) = (line_pts(l1), line_pts(l2)) {
                        let (dx1, dy1) = (b1.0 - a1.0, b1.1 - a1.1);
                        let (dx2, dy2) = (b2.0 - a2.0, b2.1 - a2.1);
                        let len1 = (dx1 * dx1 + dy1 * dy1 + 1e-18).sqrt();
                        let len2 = (dx2 * dx2 + dy2 * dy2 + 1e-18).sqrt();
                        out.push((dx1 * dy2 - dy1 * dx2) / (len1 * len2));
                    }
                }
                Constraint::Perpendicular(l1, l2) => {
                    if let (Some((a1, b1)), Some((a2, b2))) = (line_pts(l1), line_pts(l2)) {
                        let (dx1, dy1) = (b1.0 - a1.0, b1.1 - a1.1);
                        let (dx2, dy2) = (b2.0 - a2.0, b2.1 - a2.1);
                        let len1 = (dx1 * dx1 + dy1 * dy1 + 1e-18).sqrt();
                        let len2 = (dx2 * dx2 + dy2 * dy2 + 1e-18).sqrt();
                        out.push((dx1 * dx2 + dy1 * dy2) / (len1 * len2));
                    }
                }
                Constraint::EqualLength(l1, l2) => {
                    if let (Some((a1, b1)), Some((a2, b2))) = (line_pts(l1), line_pts(l2)) {
                        let len1 = ((b1.0 - a1.0).powi(2) + (b1.1 - a1.1).powi(2) + 1e-18).sqrt();
                        let len2 = ((b2.0 - a2.0).powi(2) + (b2.1 - a2.1).powi(2) + 1e-18).sqrt();
                        out.push(len1 - len2);
                    }
                }
                Constraint::Angle(l1, l2, theta) => {
                    if let (Some((a1, b1)), Some((a2, b2))) = (line_pts(l1), line_pts(l2)) {
                        let (dx1, dy1) = (b1.0 - a1.0, b1.1 - a1.1);
                        let (dx2, dy2) = (b2.0 - a2.0, b2.1 - a2.1);
                        let len1 = (dx1 * dx1 + dy1 * dy1 + 1e-18).sqrt();
                        let len2 = (dx2 * dx2 + dy2 * dy2 + 1e-18).sqrt();
                        let (ux1, uy1) = (dx1 / len1, dy1 / len1);
                        let (ux2, uy2) = (dx2 / len2, dy2 / len2);
                        let (s, cs) = (theta as f64).sin_cos();
                        let (rx, ry) = (ux1 * cs - uy1 * s, ux1 * s + uy1 * cs);
                        let cross = rx * uy2 - ry * ux2;
                        let dot = rx * ux2 + ry * uy2;
                        out.push(cross.atan2(dot));
                    }
                }
                Constraint::PointOnLine(p, l) => {
                    if let Some((a, b)) = line_pts(l) {
                        let (px, py) = pt_pos(p);
                        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                        let len = (dx * dx + dy * dy + 1e-18).sqrt();
                        let cross = (px - a.0) * dy - (py - a.1) * dx;
                        out.push(cross / len);
                    }
                }
                Constraint::PointOnCircle(p, cid) => {
                    if let Some(circ) = self.circles.get(cid as usize) {
                        let (px, py) = pt_pos(p);
                        let (cx, cy) = pt_pos(circ.center);
                        let r = circ_rad(cid);
                        let dist = ((px - cx).powi(2) + (py - cy).powi(2) + 1e-18).sqrt();
                        out.push(dist - r);
                    }
                }
                Constraint::TangentLineCircle(l, cid) => {
                    if let (Some((a, b)), Some(circ)) = (line_pts(l), self.circles.get(cid as usize)) {
                        let (cx, cy) = pt_pos(circ.center);
                        let r = circ_rad(cid);
                        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                        let len = (dx * dx + dy * dy + 1e-18).sqrt();
                        let signed_d = ((cx - a.0) * dy - (cy - a.1) * dx) / len;
                        let abs_d = (signed_d * signed_d + 1e-18).sqrt();
                        out.push(abs_d - r);
                    }
                }
                Constraint::TangentCircleCircle(c1, c2) => {
                    if let (Some(circ1), Some(circ2)) =
                        (self.circles.get(c1 as usize), self.circles.get(c2 as usize))
                    {
                        let (x1, y1) = pt_pos(circ1.center);
                        let (x2, y2) = pt_pos(circ2.center);
                        let r1 = circ_rad(c1);
                        let r2 = circ_rad(c2);
                        let d = ((x1 - x2).powi(2) + (y1 - y2).powi(2) + 1e-18).sqrt();
                        let ext = d - (r1 + r2);
                        let int = d - (r1 - r2).abs();
                        out.push(if ext.abs() <= int.abs() { ext } else { int });
                    }
                }
                Constraint::Concentric(c1, c2) => {
                    if let (Some(circ1), Some(circ2)) =
                        (self.circles.get(c1 as usize), self.circles.get(c2 as usize))
                    {
                        let (x1, y1) = pt_pos(circ1.center);
                        let (x2, y2) = pt_pos(circ2.center);
                        out.push(x1 - x2);
                        out.push(y1 - y2);
                    }
                }
                Constraint::Radius(cid, target_r) => {
                    let r = circ_rad(cid);
                    out.push(r - target_r as f64);
                }
            }
        }
        out
    }

    // ===========================================================================
    // 4. 3D Solid Generation (Extrude & Revolve)
    // ===========================================================================

    /// Sample `segments` points around `circle_id`, add them to the sketch, and return
    /// their [`PointId`]s in CCW order ready for [`Self::extrude_profile`] or
    /// [`Self::revolve_profile`].
    pub fn circle_to_profile(&mut self, circle_id: CircleId, segments: u32) -> Vec<PointId> {
        let Some(&circ) = self.circles.get(circle_id as usize) else {
            return Vec::new();
        };
        let Some(&center_pt) = self.points.get(circ.center as usize) else {
            return Vec::new();
        };
        let n = segments.max(3);
        let mut ids = Vec::with_capacity(n as usize);
        for i in 0..n {
            let ang = TAU * i as f32 / n as f32;
            let p = Vec2::new(
                center_pt.pos.x + circ.radius * ang.cos(),
                center_pt.pos.y + circ.radius * ang.sin(),
            );
            ids.push(self.add_point(p, false));
        }
        ids
    }

    /// Extrude a closed 2D profile loop (`loop_pts`) along the sketch plane's normal by
    /// `depth`, producing a closed, outward-oriented manifold [`Mesh`].
    ///
    /// When `both_sides` is `true`, the extrusion spans `[-depth/2, +depth/2]`; otherwise
    /// it spans `[0, depth]` (or `[depth, 0]` if `depth < 0`).
    pub fn extrude_profile(&self, loop_pts: &[PointId], depth: f32, both_sides: bool) -> Mesh {
        if loop_pts.len() < 3 || depth.abs() < 1e-8 {
            return Mesh::new();
        }
        let mut poly: Vec<Vec2> = loop_pts
            .iter()
            .filter_map(|&id| self.points.get(id as usize).map(|p| p.pos))
            .collect();
        if poly.len() < 3 {
            return Mesh::new();
        }

        // Ensure CCW winding in 2D so top cap faces +normal and bottom cap faces -normal.
        if signed_area_2d(&poly) < 0.0 {
            poly.reverse();
        }

        let (z0, z1) = if both_sides {
            let h = depth.abs() * 0.5;
            (-h, h)
        } else if depth >= 0.0 {
            (0.0, depth)
        } else {
            (depth, 0.0)
        };

        let n_dir = self.plane.normal();
        let n = poly.len() as u32;
        let mut mesh = Mesh::new();

        // Bottom ring: 0..n
        for &p in &poly {
            mesh.add_vertex(self.plane.to_3d(p) + n_dir * z0);
        }
        // Top ring: n..2n
        for &p in &poly {
            mesh.add_vertex(self.plane.to_3d(p) + n_dir * z1);
        }

        // Bottom cap (reversed so normal points along -n_dir).
        let bottom_face: Vec<u32> = (0..n).rev().collect();
        mesh.add_face(&bottom_face);
        // Top cap (CCW so normal points along +n_dir).
        let top_face: Vec<u32> = (n..(2 * n)).collect();
        mesh.add_face(&top_face);

        // Side quads.
        for i in 0..n {
            let j = (i + 1) % n;
            mesh.add_face(&[i, j, n + j, n + i]);
        }

        mesh
    }

    /// Revolve a closed 2D profile loop (`loop_pts`) around the 2D axis `(axis_origin, axis_dir)`
    /// in the sketch plane by `angle_rad` radians in `segments` steps, producing a closed,
    /// outward-oriented [`Mesh`].
    pub fn revolve_profile(
        &self,
        loop_pts: &[PointId],
        axis_origin: Vec2,
        axis_dir: Vec2,
        angle_rad: f32,
        segments: u32,
    ) -> Mesh {
        if loop_pts.len() < 3 || angle_rad.abs() < 1e-6 {
            return Mesh::new();
        }
        let dir_len = (axis_dir.x * axis_dir.x + axis_dir.y * axis_dir.y).sqrt();
        if dir_len < 1e-8 {
            return Mesh::new();
        }
        let poly: Vec<Vec2> = loop_pts
            .iter()
            .filter_map(|&id| self.points.get(id as usize).map(|p| p.pos))
            .collect();
        if poly.len() < 3 {
            return Mesh::new();
        }

        let segs = segments.max(3);
        let full_turn = angle_rad.abs() >= TAU - 1e-4;
        let ring_count = if full_turn { segs } else { segs + 1 };
        let step_angle = if full_turn {
            TAU * angle_rad.signum() / segs as f32
        } else {
            angle_rad / segs as f32
        };

        let origin3 = self.plane.to_3d(axis_origin);
        let axis3 = (self.plane.u_axis * axis_dir.x + self.plane.v_axis * axis_dir.y).normalize();
        let m_pts = poly.len() as u32;
        let base_pts3: Vec<Vec3> = poly.iter().map(|&p| self.plane.to_3d(p) - origin3).collect();

        let mut mesh = Mesh::new();
        for s in 0..ring_count {
            let rot = Mat3::from_axis_angle(axis3, step_angle * s as f32);
            for &rel in &base_pts3 {
                mesh.add_vertex(origin3 + rot.mul_vec(rel));
            }
        }

        let ring_v = |ring: u32, i: u32| (ring % ring_count) * m_pts + (i % m_pts);
        for s in 0..segs {
            let s_next = if full_turn { (s + 1) % segs } else { s + 1 };
            for i in 0..m_pts {
                let j = (i + 1) % m_pts;
                let a = ring_v(s, i);
                let b = ring_v(s, j);
                let c = ring_v(s_next, j);
                let d = ring_v(s_next, i);
                mesh.add_face(&[a, b, c, d]);
            }
        }

        if !full_turn {
            // Start cap and end cap.
            let start_cap: Vec<u32> = (0..m_pts).rev().collect();
            let end_cap: Vec<u32> = (0..m_pts).map(|i| segs * m_pts + i).collect();
            mesh.add_face(&start_cap);
            mesh.add_face(&end_cap);
        }

        // Weld vertices that sit directly on the revolution axis and drop degenerate faces.
        mesh.weld(1e-6);
        mesh.remove_unused_vertices();

        // Ensure outward winding via signed volume.
        if mesh.volume() < 0.0 {
            mesh.flip_normals();
        }
        mesh
    }
}

// ===========================================================================
// Numerical Linear Algebra Helpers
// ===========================================================================

fn signed_area_2d(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    let mut sum = 0.0f32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

fn compute_jacobian<F: Fn(&[f64]) -> Vec<f64>>(eval: &F, x: &[f64], n_eqs: usize) -> Vec<Vec<f64>> {
    let n_vars = x.len();
    let mut j = vec![vec![0.0f64; n_vars]; n_eqs];
    let h = 1e-6f64;
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for col in 0..n_vars {
        let orig = x[col];
        xp[col] = orig + h;
        xm[col] = orig - h;
        let rp = eval(&xp);
        let rm = eval(&xm);
        let inv2h = 0.5 / h;
        for row in 0..n_eqs {
            j[row][col] = (rp[row] - rm[row]) * inv2h;
        }
        xp[col] = orig;
        xm[col] = orig;
    }
    j
}

/// Solve `A x = b` via Gaussian elimination with partial pivoting (in-place on `a`).
fn solve_linear_system(a: &mut [Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = a[k][k].abs();
        for i in (k + 1)..n {
            let v = a[i][k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if max_val < 1e-14 || !max_val.is_finite() {
            return None;
        }
        if pivot_row != k {
            a.swap(k, pivot_row);
            rhs.swap(k, pivot_row);
        }
        let pivot = a[k][k];
        for i in (k + 1)..n {
            let factor = a[i][k] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[i][k] = 0.0;
            for j in (k + 1)..n {
                a[i][j] -= factor * a[k][j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Numerical row rank of an `m x n` matrix via row-echelon elimination with partial pivoting.
fn numerical_rank(mat: &[Vec<f64>], n_cols: usize, tol: f64) -> usize {
    let m = mat.len();
    if m == 0 || n_cols == 0 {
        return 0;
    }
    let mut a = mat.to_vec();
    let mut rank = 0usize;
    for col in 0..n_cols {
        if rank >= m {
            break;
        }
        let mut pivot_row = rank;
        let mut max_val = a[rank][col].abs();
        for r in (rank + 1)..m {
            let v = a[r][col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val <= tol {
            continue;
        }
        a.swap(rank, pivot_row);
        let pivot = a[rank][col];
        for r in (rank + 1)..m {
            let factor = a[r][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            for c in col..n_cols {
                a[r][c] -= factor * a[rank][c];
            }
        }
        rank += 1;
    }
    rank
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
    fn sketch_plane_roundtrip_and_from_face() {
        let cube = primitives::cube(2.0);
        // Face 1 of cube(2.0) is the +Z top face at z = 1.0.
        let plane = SketchPlane::from_face(&cube, 1).expect("valid face plane");
        assert!(plane.normal().approx_eq(Vec3::Z, 1e-5));
        assert!((plane.origin.z - 1.0).abs() < 1e-5);

        let p2 = Vec2::new(0.4, -0.75);
        let p3 = plane.to_3d(p2);
        let back = plane.to_2d(p3);
        assert!((back.x - p2.x).abs() < 1e-5 && (back.y - p2.y).abs() < 1e-5);
    }

    #[test]
    fn solve_constrained_rectangle_with_zero_dof() {
        let mut sk = Sketch::new(SketchPlane::xy());
        // Perturbed initial rectangle vertices.
        let p0 = sk.add_point(Vec2::new(0.0, 0.0), true);
        let p1 = sk.add_point(Vec2::new(3.7, 0.4), false);
        let p2 = sk.add_point(Vec2::new(4.2, 2.3), false);
        let p3 = sk.add_point(Vec2::new(-0.3, 1.8), false);

        let l0 = sk.add_line(p0, p1);
        let l1 = sk.add_line(p1, p2);
        let l2 = sk.add_line(p2, p3);
        let l3 = sk.add_line(p3, p0);

        sk.add_constraint(Constraint::Horizontal(p0, p1));
        sk.add_constraint(Constraint::Horizontal(p3, p2));
        sk.add_constraint(Constraint::Vertical(p0, p3));
        sk.add_constraint(Constraint::Vertical(p1, p2));
        sk.add_constraint(Constraint::Distance(p0, p1, 4.0));
        sk.add_constraint(Constraint::Distance(p0, p3, 2.0));
        // Add redundant perpendicular/parallel check to verify rank/LM handles it cleanly.
        sk.add_constraint(Constraint::Parallel(l0, l2));
        sk.add_constraint(Constraint::Perpendicular(l0, l1));
        sk.add_constraint(Constraint::EqualLength(l1, l3));

        let rep = sk.solve(80, 1e-5);
        assert!(rep.converged, "solver failed to converge: {rep:?}");
        assert_eq!(rep.dof_estimate, 0);

        assert!((sk.point(p1).unwrap().pos.x - 4.0).abs() < 1e-4);
        assert!(sk.point(p1).unwrap().pos.y.abs() < 1e-4);
        assert!((sk.point(p2).unwrap().pos.x - 4.0).abs() < 1e-4);
        assert!((sk.point(p2).unwrap().pos.y - 2.0).abs() < 1e-4);
        assert!(sk.point(p3).unwrap().pos.x.abs() < 1e-4);
        assert!((sk.point(p3).unwrap().pos.y - 2.0).abs() < 1e-4);
    }

    #[test]
    fn solve_tangent_concentric_angle_and_point_on_constraints() {
        let mut sk = Sketch::new(SketchPlane::xy());
        // Horizontal line along y = 0 from (0,0) to (5,0).
        let a = sk.add_point(Vec2::new(0.0, 0.0), true);
        let b = sk.add_point(Vec2::new(5.0, 0.0), true);
        let line = sk.add_line(a, b);

        // Circle 1 tangent to line with radius 1.5, centered near (2.0, 2.5).
        let c1_pt = sk.add_point(Vec2::new(2.0, 2.5), false);
        let c1 = sk.add_circle(c1_pt, 1.0);
        sk.add_constraint(Constraint::Radius(c1, 1.5));
        sk.add_constraint(Constraint::TangentLineCircle(line, c1));

        // Circle 2 concentric with c1, radius 0.5.
        let c2_pt = sk.add_point(Vec2::new(2.2, 2.1), false);
        let c2 = sk.add_circle(c2_pt, 0.8);
        sk.add_constraint(Constraint::Concentric(c1, c2));
        sk.add_constraint(Constraint::Radius(c2, 0.5));

        // Circle 3 externally tangent to c1 with radius 1.0, center on line y=1.5 (horizontal with c1).
        let c3_pt = sk.add_point(Vec2::new(5.2, 1.7), false);
        let c3 = sk.add_circle(c3_pt, 1.0);
        sk.add_constraint(Constraint::Radius(c3, 1.0));
        sk.add_constraint(Constraint::Horizontal(c1_pt, c3_pt));
        sk.add_constraint(Constraint::TangentCircleCircle(c1, c3));

        // Point on line and point on circle.
        let pol = sk.add_point(Vec2::new(3.0, 0.4), false);
        sk.add_constraint(Constraint::PointOnLine(pol, line));

        let poc = sk.add_point(Vec2::new(2.0, 3.8), false);
        sk.add_constraint(Constraint::PointOnCircle(poc, c1));

        // Angled line from `a` at 45 degrees.
        let d_pt = sk.add_point(Vec2::new(2.0, 1.2), false);
        let l_ang = sk.add_line(a, d_pt);
        sk.add_constraint(Constraint::Angle(line, l_ang, FRAC_PI_2 * 0.5));
        sk.add_constraint(Constraint::Distance(a, d_pt, 2.0));

        let rep = sk.solve(100, 1e-5);
        assert!(rep.converged, "failed to converge: {rep:?}");

        let c1_pos = sk.point(c1_pt).unwrap().pos;
        let c2_pos = sk.point(c2_pt).unwrap().pos;
        let c3_pos = sk.point(c3_pt).unwrap().pos;
        assert!((c1_pos.y - 1.5).abs() < 1e-4, "c1 center y should be 1.5, got {}", c1_pos.y);
        assert!((c1_pos.x - c2_pos.x).abs() < 1e-4 && (c1_pos.y - c2_pos.y).abs() < 1e-4);
        let c1_c3_dist = ((c3_pos.x - c1_pos.x).powi(2) + (c3_pos.y - c1_pos.y).powi(2)).sqrt();
        assert!((c1_c3_dist - 2.5).abs() < 1e-4, "tangent distance should be 2.5, got {c1_c3_dist}");
        assert!(sk.point(pol).unwrap().pos.y.abs() < 1e-4);
        let poc_p = sk.point(poc).unwrap().pos;
        let poc_dist = ((poc_p.x - c1_pos.x).powi(2) + (poc_p.y - c1_pos.y).powi(2)).sqrt();
        assert!((poc_dist - 1.5).abs() < 1e-4);
        let dp = sk.point(d_pt).unwrap().pos;
        assert!((dp.x - 2.0f32.sqrt()).abs() < 1e-4 && (dp.y - 2.0f32.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn extrude_rectangle_and_circle_profiles() {
        // Extrude a 4x2 rectangle by depth 3.0 -> volume 24.0.
        let mut sk = Sketch::new(SketchPlane::xy());
        let p0 = sk.add_point(Vec2::new(0.0, 0.0), true);
        let p1 = sk.add_point(Vec2::new(4.0, 0.0), true);
        let p2 = sk.add_point(Vec2::new(4.0, 2.0), true);
        let p3 = sk.add_point(Vec2::new(0.0, 2.0), true);

        let box_mesh = sk.extrude_profile(&[p0, p1, p2, p3], 3.0, false);
        box_mesh.validate().unwrap();
        assert!(box_mesh.half_edges().is_closed_manifold());
        assert!((box_mesh.volume() - 24.0).abs() < 1e-3, "volume was {}", box_mesh.volume());

        // Both-sides extrusion centered on Z = 0.
        let sym_mesh = sk.extrude_profile(&[p0, p1, p2, p3], 3.0, true);
        sym_mesh.validate().unwrap();
        let b = sym_mesh.bounds();
        assert!((b.min.z + 1.5).abs() < 1e-4 && (b.max.z - 1.5).abs() < 1e-4);

        // Circle-to-profile extrusion -> cylinder of radius 1.0, height 2.0 (volume ~ 2*pi).
        let c_center = sk.add_point(Vec2::ZERO, true);
        let cid = sk.add_circle(c_center, 1.0);
        let loop_pts = sk.circle_to_profile(cid, 32);
        let cyl = sk.extrude_profile(&loop_pts, 2.0, false);
        cyl.validate().unwrap();
        assert!(cyl.half_edges().is_closed_manifold());
        let expected_vol = 2.0 * PI;
        assert!(
            (cyl.volume() - expected_vol).abs() < 0.1,
            "cylinder volume expected ~{expected_vol}, got {}",
            cyl.volume()
        );
    }

    #[test]
    fn revolve_profile_creates_closed_torus_and_partial_wedge() {
        let mut sk = Sketch::new(SketchPlane::xz());
        // Square cross-section of side 1.0 centered at (R=3.0, z=0.0): [2.5, 3.5] x [-0.5, 0.5].
        // By Pappus's theorem, full revolution around Z axis (u=0, dir=(0,1)) has volume:
        // V = 2 * pi * R * Area = 2 * pi * 3.0 * 1.0 = 6 * pi.
        let p0 = sk.add_point(Vec2::new(2.5, -0.5), true);
        let p1 = sk.add_point(Vec2::new(3.5, -0.5), true);
        let p2 = sk.add_point(Vec2::new(3.5, 0.5), true);
        let p3 = sk.add_point(Vec2::new(2.5, 0.5), true);

        let full = sk.revolve_profile(&[p0, p1, p2, p3], Vec2::ZERO, Vec2::new(0.0, 1.0), TAU, 36);
        full.validate().unwrap();
        assert!(full.half_edges().is_closed_manifold());
        let expected_full = 6.0 * PI;
        assert!(
            (full.volume() - expected_full).abs() < 0.25,
            "full revolve volume expected ~{expected_full}, got {}",
            full.volume()
        );

        // Half revolution (PI) should have half the volume (~3 * pi) and be closed with end caps.
        let half = sk.revolve_profile(&[p0, p1, p2, p3], Vec2::ZERO, Vec2::new(0.0, 1.0), PI, 18);
        half.validate().unwrap();
        assert!(half.half_edges().is_closed_manifold());
        let expected_half = 3.0 * PI;
        assert!(
            (half.volume() - expected_half).abs() < 0.2,
            "half revolve volume expected ~{expected_half}, got {}",
            half.volume()
        );
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic CAD fact extraction, wall-thickness analysis, 2D cross-section
//! slicing, pairwise assembly contact graph, and craftsmanship linting.

use crate::math::{Aabb, Mat4, Vec2, Vec3};
use crate::mesh::{HalfEdgeMesh, Mesh};
use crate::scene::Scene;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};

// ---------------------------------------------------------------------------
// 1. Deterministic CAD Fact Extractor
// ---------------------------------------------------------------------------

/// A merged coplanar surface region on a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarRegion {
    pub normal: Vec3,
    /// Plane offset `d = normal.dot(p)`.
    pub offset: f32,
    pub area: f32,
    pub centroid: Vec3,
    pub face_count: usize,
}

/// Classification of a detected cylindrical feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CylindricalKind {
    /// Inward-pointing normals (hole / pocket / bore).
    Bore,
    /// Outward-pointing normals (pin / shaft / boss).
    Boss,
}

/// A detected cylindrical face band (bore or boss).
#[derive(Clone, Debug, PartialEq)]
pub struct CylindricalFeature {
    pub kind: CylindricalKind,
    /// Unit axis direction (canonicalized so first non-zero component is positive).
    pub axis: Vec3,
    /// Midpoint on the cylinder axis.
    pub center: Vec3,
    pub radius: f32,
    pub depth: f32,
    pub is_through: bool,
    pub face_count: usize,
}

/// Wall thickness distribution sampled by casting inward rays from face centroids.
#[derive(Clone, Debug, PartialEq)]
pub struct WallThicknessStats {
    pub min_wall: f32,
    pub p01_wall: f32,
    pub median_wall: f32,
    pub max_wall: f32,
    pub sample_count: usize,
}

/// Mirror symmetry flags across local X/Y/Z centroid planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SymmetryFlags {
    pub sym_x: bool,
    pub sym_y: bool,
    pub sym_z: bool,
}

/// Complete deterministic CAD inspection facts for a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct CadFacts {
    pub name: String,
    pub vertex_count: usize,
    pub edge_count: usize,
    pub face_count: usize,
    pub shell_count: usize,
    pub watertight: bool,
    pub manifold: bool,
    pub euler_chi: i64,
    pub genus: Option<i64>,
    pub signed_volume: f32,
    pub surface_area: f32,
    pub bounds: Aabb,
    pub planar_regions: Vec<PlanarRegion>,
    pub cylindrical_features: Vec<CylindricalFeature>,
    pub wall_thickness: Option<WallThicknessStats>,
    pub symmetry: SymmetryFlags,
}

impl CadFacts {
    /// Ultra-low-token JSON summary suitable for MCP tool responses.
    pub fn to_compact_json(&self) -> Value {
        let r4 = |v: f32| -> f64 { ((v as f64) * 10_000.0).round() / 10_000.0 };
        let v3 = |p: Vec3| json!([r4(p.x), r4(p.y), r4(p.z)]);

        let planes: Vec<Value> = self
            .planar_regions
            .iter()
            .take(12)
            .map(|p| {
                json!({
                    "n": v3(p.normal),
                    "d": r4(p.offset),
                    "area": r4(p.area),
                    "faces": p.face_count,
                })
            })
            .collect();

        let cyls: Vec<Value> = self
            .cylindrical_features
            .iter()
            .map(|c| {
                json!({
                    "kind": match c.kind { CylindricalKind::Bore => "bore", CylindricalKind::Boss => "boss" },
                    "axis": v3(c.axis),
                    "center": v3(c.center),
                    "r": r4(c.radius),
                    "depth": r4(c.depth),
                    "through": c.is_through,
                })
            })
            .collect();

        let wall = self.wall_thickness.as_ref().map(|w| {
            json!({
                "min": r4(w.min_wall),
                "p01": r4(w.p01_wall),
                "median": r4(w.median_wall),
                "max": r4(w.max_wall),
                "n": w.sample_count,
            })
        });

        let bounds = if self.bounds.is_empty() {
            Value::Null
        } else {
            json!({
                "min": v3(self.bounds.min),
                "max": v3(self.bounds.max),
                "size": v3(self.bounds.size()),
            })
        };

        json!({
            "name": self.name,
            "verts": self.vertex_count,
            "edges": self.edge_count,
            "faces": self.face_count,
            "shells": self.shell_count,
            "watertight": self.watertight,
            "manifold": self.manifold,
            "chi": self.euler_chi,
            "genus": self.genus,
            "vol": r4(self.signed_volume),
            "area": r4(self.surface_area),
            "bounds": bounds,
            "planes": planes,
            "cylinders": cyls,
            "wall": wall,
            "sym": {
                "x": self.symmetry.sym_x,
                "y": self.symmetry.sym_y,
                "z": self.symmetry.sym_z,
            },
        })
    }
}

/// Extract deterministic topological, geometric, wall-thickness, and symmetry
/// facts from `mesh`.
pub fn extract_cad_facts(mesh: &Mesh, name: &str) -> CadFacts {
    let vertex_count = mesh.positions.len();
    let edge_count = mesh.edges().len();
    let face_count = mesh.faces.len();
    let he = HalfEdgeMesh::build(mesh);

    let manifold = !mesh.faces.is_empty() && he.non_manifold_edges == 0;
    let watertight = manifold && he.boundary_half_edges().is_empty();
    let euler_chi = vertex_count as i64 - edge_count as i64 + face_count as i64;
    let shell_count = count_face_shells(mesh, &he);
    let genus = if watertight && shell_count == 1 && (2 - euler_chi) >= 0 && (2 - euler_chi) % 2 == 0 {
        Some((2 - euler_chi) / 2)
    } else {
        None
    };

    let signed_volume = mesh.volume();
    let surface_area = mesh.surface_area();
    let bounds = mesh.bounds();

    let face_normals: Vec<Vec3> = (0..face_count).map(|f| mesh.face_normal(f)).collect();
    let face_centers: Vec<Vec3> = (0..face_count).map(|f| mesh.face_center(f)).collect();
    let face_areas: Vec<f32> = (0..face_count).map(|f| mesh.face_area(f)).collect();

    let planar_regions = extract_planar_regions(&face_normals, &face_centers, &face_areas);
    let cylindrical_features = extract_cylindrical_features(mesh, &he, &face_normals, &face_centers);
    let wall_thickness = compute_wall_thickness(mesh, &face_normals, &face_centers, &face_areas, &bounds);
    let symmetry = detect_symmetry(mesh, &bounds);

    CadFacts {
        name: name.to_string(),
        vertex_count,
        edge_count,
        face_count,
        shell_count,
        watertight,
        manifold,
        euler_chi,
        genus,
        signed_volume,
        surface_area,
        bounds,
        planar_regions,
        cylindrical_features,
        wall_thickness,
        symmetry,
    }
}

fn count_face_shells(mesh: &Mesh, he: &HalfEdgeMesh) -> usize {
    let n = mesh.faces.len();
    if n == 0 {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut shells = 0;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        shells += 1;
        visited[start] = true;
        queue.push_back(start);
        while let Some(f) = queue.pop_front() {
            for nb in he.face_neighbors(f as u32, mesh) {
                let nbi = nb as usize;
                if nbi < n && !visited[nbi] {
                    visited[nbi] = true;
                    queue.push_back(nbi);
                }
            }
        }
    }
    shells
}

fn extract_planar_regions(
    face_normals: &[Vec3],
    face_centers: &[Vec3],
    face_areas: &[f32],
) -> Vec<PlanarRegion> {
    let cos_tol = 2.0_f32.to_radians().cos();
    let offset_tol = 1e-3_f32;

    struct Cluster {
        weighted_normal: Vec3,
        normal: Vec3,
        weighted_centroid: Vec3,
        offset: f32,
        area: f32,
        face_count: usize,
    }

    let mut clusters: Vec<Cluster> = Vec::new();
    for i in 0..face_normals.len() {
        let area = face_areas[i];
        let n = face_normals[i];
        if area <= 1e-10 || n.length_squared() < 0.5 {
            continue;
        }
        let c = face_centers[i];
        let d = n.dot(c);

        let mut matched = None;
        for (ci, cl) in clusters.iter().enumerate() {
            if n.dot(cl.normal) >= cos_tol && (d - cl.offset).abs() <= offset_tol {
                matched = Some(ci);
                break;
            }
        }

        if let Some(ci) = matched {
            let cl = &mut clusters[ci];
            cl.weighted_normal += n * area;
            cl.weighted_centroid += c * area;
            cl.area += area;
            cl.face_count += 1;
            let nn = cl.weighted_normal.normalize();
            if nn.length_squared() > 0.5 {
                cl.normal = nn;
            }
            let centroid = cl.weighted_centroid / cl.area;
            cl.offset = cl.normal.dot(centroid);
        } else {
            clusters.push(Cluster {
                weighted_normal: n * area,
                normal: n,
                weighted_centroid: c * area,
                offset: d,
                area,
                face_count: 1,
            });
        }
    }

    let mut regions: Vec<PlanarRegion> = clusters
        .into_iter()
        .map(|cl| PlanarRegion {
            normal: cl.normal,
            offset: cl.offset,
            area: cl.area,
            centroid: cl.weighted_centroid / cl.area,
            face_count: cl.face_count,
        })
        .collect();

    regions.sort_by(|a, b| {
        b.area
            .total_cmp(&a.area)
            .then_with(|| a.offset.total_cmp(&b.offset))
            .then_with(|| a.normal.x.total_cmp(&b.normal.x))
            .then_with(|| a.normal.y.total_cmp(&b.normal.y))
            .then_with(|| a.normal.z.total_cmp(&b.normal.z))
    });
    regions
}

fn canonical_axis(a: Vec3) -> Vec3 {
    let n = a.normalize();
    if n.x.abs() > 1e-4 {
        if n.x < 0.0 { -n } else { n }
    } else if n.y.abs() > 1e-4 {
        if n.y < 0.0 { -n } else { n }
    } else if n.z < 0.0 {
        -n
    } else {
        n
    }
}

/// 2D algebraic Kasa circle fit returning `(cx, cy, radius)`.
fn fit_circle_2d(pts: &[Vec2]) -> Option<(f32, f32, f32)> {
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for p in pts {
        mx += p.x as f64;
        my += p.y as f64;
    }
    mx /= n;
    my /= n;

    let mut suu = 0.0_f64;
    let mut suv = 0.0_f64;
    let mut svv = 0.0_f64;
    let mut suw = 0.0_f64;
    let mut svw = 0.0_f64;
    let mut sw = 0.0_f64;

    for p in pts {
        let u = p.x as f64 - mx;
        let v = p.y as f64 - my;
        let w = u * u + v * v;
        suu += u * u;
        suv += u * v;
        svv += v * v;
        suw += u * w;
        svw += v * w;
        sw += w;
    }

    let det = suu * svv - suv * suv;
    if det.abs() < 1e-14 {
        return None;
    }
    let a = (svv * suw - suv * svw) / det;
    let b = (suu * svw - suv * suw) / det;
    let c = sw / n;
    let r2 = c + 0.25 * (a * a + b * b);
    if !r2.is_finite() || r2 <= 1e-12 {
        return None;
    }
    let cx = (mx + 0.5 * a) as f32;
    let cy = (my + 0.5 * b) as f32;
    let r = r2.sqrt() as f32;
    Some((cx, cy, r))
}

fn extract_cylindrical_features(
    mesh: &Mesh,
    he: &HalfEdgeMesh,
    face_normals: &[Vec3],
    face_centers: &[Vec3],
) -> Vec<CylindricalFeature> {
    let nf = mesh.faces.len();
    if nf < 4 {
        return Vec::new();
    }

    // 1. Gather candidate axes from dihedral cross products of adjacent curved faces.
    let cos_min_angle = 2.0_f32.to_radians().cos();
    let cos_max_angle = 65.0_f32.to_radians().cos();
    let axis_cluster_cos = 3.0_f32.to_radians().cos();

    let mut axis_clusters: Vec<(Vec3, usize)> = Vec::new();
    for f in 0..nf {
        let n1 = face_normals[f];
        if n1.length_squared() < 0.5 {
            continue;
        }
        for nb in he.face_neighbors(f as u32, mesh) {
            let nbi = nb as usize;
            if nbi <= f || nbi >= nf {
                continue;
            }
            let n2 = face_normals[nbi];
            if n2.length_squared() < 0.5 {
                continue;
            }
            let d = n1.dot(n2);
            if d < cos_max_angle || d > cos_min_angle {
                continue;
            }
            let cross = n1.cross(n2);
            if cross.length_squared() < 1e-8 {
                continue;
            }
            let ax = canonical_axis(cross);
            let mut found = false;
            for (c_ax, count) in &mut axis_clusters {
                if c_ax.dot(ax).abs() >= axis_cluster_cos {
                    let sign = if c_ax.dot(ax) < 0.0 { -1.0 } else { 1.0 };
                    *c_ax = canonical_axis(*c_ax * (*count as f32) + ax * sign);
                    *count += 1;
                    found = true;
                    break;
                }
            }
            if !found {
                axis_clusters.push((ax, 1));
            }
        }
    }

    axis_clusters.sort_by(|a, b| b.1.cmp(&a.1));

    let perp_tol = 5.0_f32.to_radians().sin();
    let mut claimed = vec![false; nf];
    let mut features = Vec::new();

    for (axis, _votes) in axis_clusters {
        // Faces perpendicular to this axis and not yet claimed.
        let mut is_cand = vec![false; nf];
        for f in 0..nf {
            if !claimed[f] && face_normals[f].length_squared() > 0.5 && face_normals[f].dot(axis).abs() <= perp_tol {
                is_cand[f] = true;
            }
        }

        // Connected components among candidate faces.
        let mut visited = vec![false; nf];
        let mut queue = VecDeque::new();
        for start in 0..nf {
            if !is_cand[start] || visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            visited[start] = true;
            queue.push_back(start);
            while let Some(f) = queue.pop_front() {
                comp.push(f);
                for nb in he.face_neighbors(f as u32, mesh) {
                    let nbi = nb as usize;
                    if nbi < nf && is_cand[nbi] && !visited[nbi] {
                        visited[nbi] = true;
                        queue.push_back(nbi);
                    }
                }
            }

            if comp.len() < 4 {
                continue;
            }

            let u = axis.any_orthonormal();
            let v = axis.cross(u);

            // Collect unique vertices of this component.
            let mut vert_set = HashSet::new();
            let mut pts_2d = Vec::new();
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;
            for &f in &comp {
                for &vi in &mesh.faces[f].verts {
                    if vert_set.insert(vi) {
                        let p = mesh.positions[vi as usize];
                        pts_2d.push(Vec2::new(p.dot(u), p.dot(v)));
                        let t = p.dot(axis);
                        t_min = t_min.min(t);
                        t_max = t_max.max(t);
                    }
                }
            }

            let depth = t_max - t_min;
            if depth <= 1e-4 {
                continue;
            }

            let Some((cx, cy, radius)) = fit_circle_2d(&pts_2d) else { continue };
            if radius <= 1e-4 {
                continue;
            }

            // Validate radial fit for every vertex in the component.
            let rad_tol = (radius * 0.02).max(1e-3);
            let all_on_circle = pts_2d.iter().all(|p| {
                let d = ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt();
                (d - radius).abs() <= rad_tol
            });
            if !all_on_circle {
                continue;
            }

            // Check face normals point consistently outward (Boss) or inward (Bore),
            // and verify angular coverage.
            let axis_origin = u * cx + v * cy;
            let mut dot_sum = 0.0_f32;
            let mut angles = Vec::with_capacity(comp.len());
            for &f in &comp {
                let c = face_centers[f];
                let proj = axis_origin + axis * c.dot(axis);
                let radial = (c - proj).normalize();
                dot_sum += face_normals[f].dot(radial);
                angles.push((c.dot(v) - cy).atan2(c.dot(u) - cx));
            }
            let mean_dot = dot_sum / comp.len() as f32;
            let kind = if mean_dot > 0.85 {
                CylindricalKind::Boss
            } else if mean_dot < -0.85 {
                CylindricalKind::Bore
            } else {
                continue;
            };

            // Verify angular span >= 180 degrees (max gap between sorted angles <= 180°).
            angles.sort_by(|a, b| a.total_cmp(b));
            let mut max_gap = 0.0_f32;
            for i in 0..angles.len() {
                let next = if i + 1 < angles.len() {
                    angles[i + 1]
                } else {
                    angles[0] + core::f32::consts::TAU
                };
                max_gap = max_gap.max(next - angles[i]);
            }
            let angular_span = core::f32::consts::TAU - max_gap;
            if angular_span < core::f32::consts::PI * 0.95 {
                continue;
            }

            // Determine whether a bore passes all the way through the mesh along `axis`.
            let (mut mesh_t_min, mut mesh_t_max) = (f32::INFINITY, f32::NEG_INFINITY);
            for &p in &mesh.positions {
                let t = p.dot(axis);
                mesh_t_min = mesh_t_min.min(t);
                mesh_t_max = mesh_t_max.max(t);
            }
            let mesh_span = (mesh_t_max - mesh_t_min).max(1e-3);
            let is_through = matches!(kind, CylindricalKind::Bore)
                && (t_min - mesh_t_min).abs() <= mesh_span * 0.02
                && (mesh_t_max - t_max).abs() <= mesh_span * 0.02;

            for &f in &comp {
                claimed[f] = true;
            }

            features.push(CylindricalFeature {
                kind,
                axis,
                center: axis_origin + axis * (0.5 * (t_min + t_max)),
                radius,
                depth,
                is_through,
                face_count: comp.len(),
            });
        }
    }

    features.sort_by(|a, b| b.radius.total_cmp(&a.radius).then_with(|| b.depth.total_cmp(&a.depth)));
    features
}

fn compute_wall_thickness(
    mesh: &Mesh,
    face_normals: &[Vec3],
    face_centers: &[Vec3],
    face_areas: &[f32],
    bounds: &Aabb,
) -> Option<WallThicknessStats> {
    if mesh.faces.is_empty() || bounds.is_empty() {
        return None;
    }
    let bvh = TriBvh::build_from_mesh(mesh, None);
    if bvh.tris.is_empty() {
        return None;
    }

    let diag = bounds.size().length();
    let eps = (diag * 1e-4).max(1e-5);
    let mut samples = Vec::with_capacity(mesh.faces.len());

    for f in 0..mesh.faces.len() {
        if face_areas[f] <= 1e-10 || face_normals[f].length_squared() < 0.5 {
            continue;
        }
        let n = face_normals[f];
        let origin = face_centers[f] - n * eps;
        let dir = -n;
        if let Some(t) = bvh.raycast_closest(origin, dir, eps * 0.5, Some(f as u32)) {
            let thickness = t + eps;
            if thickness.is_finite() && thickness > 0.0 {
                samples.push(thickness);
            }
        }
    }

    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min_wall = samples[0];
    let max_wall = samples[n - 1];
    let p01_idx = (((n - 1) as f32) * 0.01).round() as usize;
    let p01_wall = samples[p01_idx.min(n - 1)];
    let median_wall = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };

    Some(WallThicknessStats {
        min_wall,
        p01_wall,
        median_wall,
        max_wall,
        sample_count: n,
    })
}

fn detect_symmetry(mesh: &Mesh, bounds: &Aabb) -> SymmetryFlags {
    if mesh.positions.is_empty() || bounds.is_empty() {
        return SymmetryFlags::default();
    }
    let center = bounds.center();
    let tol = (bounds.size().length() * 1e-3).max(1e-4);
    let cell = tol * 2.0;
    let inv_cell = 1.0 / cell;

    let key_of = |p: Vec3| -> (i64, i64, i64) {
        (
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        )
    };

    let mut grid: HashMap<(i64, i64, i64), Vec<Vec3>> = HashMap::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        grid.entry(key_of(p)).or_default().push(p);
    }

    let tol_sq = tol * tol;
    let has_match = |target: Vec3| -> bool {
        let (gx, gy, gz) = key_of(target);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        if bucket.iter().any(|&p| (p - target).length_squared() <= tol_sq) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };

    let check_axis = |axis: usize| -> bool {
        mesh.positions.iter().all(|&p| {
            let mut m = p;
            match axis {
                0 => m.x = 2.0 * center.x - p.x,
                1 => m.y = 2.0 * center.y - p.y,
                _ => m.z = 2.0 * center.z - p.z,
            }
            has_match(m)
        })
    };

    SymmetryFlags {
        sym_x: check_axis(0),
        sym_y: check_axis(1),
        sym_z: check_axis(2),
    }
}

// ---------------------------------------------------------------------------
// 2. 2D Cross-Section Slicer
// ---------------------------------------------------------------------------

/// A single closed 2D contour loop from a planar cross-section.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionLoop {
    pub points: Vec<Vec2>,
    /// Signed shoelace area: positive for CCW outer contours, negative for CW holes.
    pub signed_area: f32,
    pub perimeter: f32,
    pub is_hole: bool,
}

/// Result of slicing a mesh with the horizontal plane `Z = z`.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionResult {
    pub z: f32,
    pub loops: Vec<SectionLoop>,
    pub net_area: f32,
    pub total_perimeter: f32,
    pub outer_count: usize,
    pub hole_count: usize,
}

/// Slice `mesh` with plane `Z = z`, chaining intersection segments into closed
/// 2D polylines with exact shoelace area and perimeter.
pub fn slice_section(mesh: &Mesh, z: f32) -> SectionResult {
    let mut segments: Vec<(Vec2, Vec2)> = Vec::new();

    for t in mesh.triangulate() {
        let pts = t.verts.map(|v| mesh.positions[v as usize]);
        let d = [pts[0].z - z, pts[1].z - z, pts[2].z - z];
        let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
        let count_above = above.iter().filter(|&&a| a).count();
        if count_above == 0 || count_above == 3 {
            continue;
        }

        // Collect the two edge intersections with Z = z.
        let mut p_above_to_below = None;
        let mut p_below_to_above = None;
        for e in 0..3 {
            let i = e;
            let j = (e + 1) % 3;
            if above[i] != above[j] {
                let denom = d[j] - d[i];
                if denom.abs() < 1e-12 {
                    continue;
                }
                let frac = (-d[i] / denom).clamp(0.0, 1.0);
                let hit = pts[i].lerp(pts[j], frac);
                let p2 = Vec2::new(hit.x, hit.y);
                if above[i] {
                    p_above_to_below = Some(p2);
                } else {
                    p_below_to_above = Some(p2);
                }
            }
        }

        if let (Some(mut a), Some(mut b)) = (p_above_to_below, p_below_to_above) {
            let seg = b - a;
            if seg.x * seg.x + seg.y * seg.y < 1e-12 {
                continue;
            }
            // Enforce orientation consistent with Vec3::Z x face_normal (CCW outer, CW hole).
            let normal = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
            let tangent = Vec2::new(-normal.y, normal.x);
            if seg.x * tangent.x + seg.y * tangent.y < 0.0 {
                core::mem::swap(&mut a, &mut b);
            }
            segments.push((a, b));
        }
    }

    if segments.is_empty() {
        return SectionResult {
            z,
            loops: Vec::new(),
            net_area: 0.0,
            total_perimeter: 0.0,
            outer_count: 0,
            hole_count: 0,
        };
    }

    // Chain directed segments into closed 2D loops using quantized vertex keys.
    let quant = 1e4_f32;
    let key_of = |p: Vec2| -> (i64, i64) { ((p.x * quant).round() as i64, (p.y * quant).round() as i64) };

    let mut outgoing: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(segments.len());
    for (idx, &(a, _)) in segments.iter().enumerate() {
        outgoing.entry(key_of(a)).or_default().push(idx);
    }

    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (start_pt, mut cur_end) = segments[start_idx];
        let start_key = key_of(start_pt);
        let mut poly = vec![start_pt];
        let mut closed = false;

        for _ in 0..segments.len() {
            let cur_key = key_of(cur_end);
            if cur_key == start_key && poly.len() >= 3 {
                closed = true;
                break;
            }
            poly.push(cur_end);

            // Search exact bucket and immediate neighbors for robustness on rounding boundaries.
            let mut best_next: Option<(usize, f32)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(cands) = outgoing.get(&(cur_key.0 + dx, cur_key.1 + dy)) {
                        for &ci in cands {
                            if used[ci] {
                                continue;
                            }
                            let diff = segments[ci].0 - cur_end;
                            let d2 = diff.x * diff.x + diff.y * diff.y;
                            if d2 <= 1e-6 && best_next.map_or(true, |(_, bd2)| d2 < bd2) {
                                best_next = Some((ci, d2));
                            }
                        }
                    }
                }
            }

            if let Some((next_idx, _)) = best_next {
                used[next_idx] = true;
                cur_end = segments[next_idx].1;
            } else {
                break;
            }
        }

        if !closed && poly.len() >= 3 {
            let d = poly[0] - cur_end;
            if d.x * d.x + d.y * d.y <= 1e-5 {
                closed = true;
            }
        }

        if closed && poly.len() >= 3 {
            let mut area2 = 0.0_f32;
            let mut perim = 0.0_f32;
            let n = poly.len();
            for i in 0..n {
                let p = poly[i];
                let q = poly[(i + 1) % n];
                area2 += p.x * q.y - q.x * p.y;
                let d = q - p;
                perim += (d.x * d.x + d.y * d.y).sqrt();
            }
            let signed_area = 0.5 * area2;
            if signed_area.abs() > 1e-9 {
                loops.push(SectionLoop {
                    points: poly,
                    signed_area,
                    perimeter: perim,
                    is_hole: signed_area < 0.0,
                });
            }
        }
    }

    loops.sort_by(|a, b| b.signed_area.abs().total_cmp(&a.signed_area.abs()));

    let net_area: f32 = loops.iter().map(|l| l.signed_area).sum();
    let total_perimeter: f32 = loops.iter().map(|l| l.perimeter).sum();
    let outer_count = loops.iter().filter(|l| !l.is_hole).count();
    let hole_count = loops.iter().filter(|l| l.is_hole).count();

    SectionResult {
        z,
        loops,
        net_area,
        total_perimeter,
        outer_count,
        hole_count,
    }
}

// ---------------------------------------------------------------------------
// 3. 3D Clearance, Pairwise Assembly Contact Graph & Craftsmanship Lint
// ---------------------------------------------------------------------------

/// Spatial relationship between two mesh objects in an assembly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContactRelation {
    Intersecting,
    Contact,
    NearGap(f32),
    Disjoint(f32),
}

/// Pairwise contact entry between two visible mesh objects.
#[derive(Clone, Debug, PartialEq)]
pub struct AssemblyContact {
    pub object_a: String,
    pub object_b: String,
    pub clearance: f32,
    pub relation: ContactRelation,
}

/// Pairwise contact graph across all visible mesh objects in a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct AssemblyContactGraph {
    pub objects: Vec<String>,
    pub contacts: Vec<AssemblyContact>,
}

/// Craftsmanship issue category emitted by [`craftsmanship_lint`].
#[derive(Clone, Debug, PartialEq)]
pub enum CraftsmanshipWarningKind {
    NonWatertight,
    ThinWall { min_wall: f32, threshold: f32 },
    Intersecting { other: String, penetration: f32 },
    NearGap { other: String, gap: f32 },
}

/// A single actionable CAD craftsmanship warning.
#[derive(Clone, Debug, PartialEq)]
pub struct CraftsmanshipWarning {
    pub object: String,
    pub kind: CraftsmanshipWarningKind,
    pub message: String,
}

/// Exact AABB/BVH-pruned minimum clearance between mesh `a` (at `a_world`) and
/// mesh `b` (at `b_world`).
///
/// Returns `< 0.0` if the meshes strictly intersect / penetrate, `0.0` if they
/// touch cleanly without penetration, and `> 0.0` for positive clearance.
pub fn compute_clearance(a: &Mesh, a_world: &Mat4, b: &Mesh, b_world: &Mat4) -> f32 {
    let bvh_a = TriBvh::build_from_mesh(a, Some(a_world));
    let bvh_b = TriBvh::build_from_mesh(b, Some(b_world));
    if bvh_a.tris.is_empty() || bvh_b.tris.is_empty() {
        return f32::INFINITY;
    }

    // 1. Compute exact minimum triangle-to-triangle surface distance via BVH.
    let mut best_sq = f32::INFINITY;
    for ta in &bvh_a.tris {
        bvh_b.min_distance_sq_to_tri(ta.verts, &ta.bounds, &mut best_sq);
        if best_sq <= 1e-12 {
            best_sq = 0.0;
            break;
        }
    }

    // 2. Check for strict interior penetration (both when surfaces touch and for
    //    complete enclosure where surfaces may be separated).
    let aabb_overlap = aabb_overlaps(&bvh_a.root_bounds(), &bvh_b.root_bounds());
    if aabb_overlap {
        let pen = detect_penetration(&bvh_a, &bvh_b);
        if pen > 0.0 {
            return -pen;
        }
    }

    if best_sq <= 1e-10 {
        0.0
    } else {
        best_sq.sqrt()
    }
}

/// Analyze all visible mesh pairs in world space and classify their contacts.
pub fn build_assembly_contact_graph(
    scene: &Scene,
    contact_tol: f32,
    near_gap_tol: f32,
) -> AssemblyContactGraph {
    let mut entries: Vec<(String, Mesh, Mat4)> = Vec::new();
    for i in 0..scene.objects.len() {
        if !scene.is_visible(i) {
            continue;
        }
        if let Some(mesh) = scene.evaluated_mesh(i) {
            if !mesh.faces.is_empty() {
                entries.push((scene.objects[i].name.clone(), mesh, scene.world_matrix(i)));
            }
        }
    }

    let objects: Vec<String> = entries.iter().map(|(n, _, _)| n.clone()).collect();
    let mut contacts = Vec::new();

    for i in 0..entries.len() {
        for j in (i + 1)..entries.len() {
            let clearance = compute_clearance(&entries[i].1, &entries[i].2, &entries[j].1, &entries[j].2);
            let relation = if clearance < -contact_tol {
                ContactRelation::Intersecting
            } else if clearance <= contact_tol {
                ContactRelation::Contact
            } else if clearance <= near_gap_tol {
                ContactRelation::NearGap(clearance)
            } else {
                ContactRelation::Disjoint(clearance)
            };
            contacts.push(AssemblyContact {
                object_a: entries[i].0.clone(),
                object_b: entries[j].0.clone(),
                clearance,
                relation,
            });
        }
    }

    AssemblyContactGraph { objects, contacts }
}

/// Lint a scene for CAD craftsmanship issues.
///
/// Emits **zero** warnings on a clean assembly (watertight solids with walls
/// `>= min_wall_threshold`, cleanly touching or clearly disjoint).
pub fn craftsmanship_lint(scene: &Scene, min_wall_threshold: f32) -> Vec<CraftsmanshipWarning> {
    let mut warnings = Vec::new();

    // 1. Per-object watertightness and minimum wall thickness checks (in world space).
    for i in 0..scene.objects.len() {
        if !scene.is_visible(i) {
            continue;
        }
        if let Some((mesh, _)) = scene.world_mesh(i) {
            if mesh.faces.is_empty() {
                continue;
            }
            let name = &scene.objects[i].name;
            let facts = extract_cad_facts(&mesh, name);
            if !facts.watertight {
                warnings.push(CraftsmanshipWarning {
                    object: name.clone(),
                    kind: CraftsmanshipWarningKind::NonWatertight,
                    message: format!("'{name}' is not watertight"),
                });
            }
            if let Some(wt) = &facts.wall_thickness {
                if wt.min_wall + 1e-4 < min_wall_threshold {
                    warnings.push(CraftsmanshipWarning {
                        object: name.clone(),
                        kind: CraftsmanshipWarningKind::ThinWall {
                            min_wall: wt.min_wall,
                            threshold: min_wall_threshold,
                        },
                        message: format!(
                            "'{name}' minimum wall thickness {:.4} is below threshold {:.4}",
                            wt.min_wall, min_wall_threshold
                        ),
                    });
                }
            }
        }
    }

    // 2. Pairwise assembly contact checks.
    let contact_tol = 1e-3_f32;
    let near_gap_tol = (min_wall_threshold * 0.25).clamp(1e-2, 0.05);
    let graph = build_assembly_contact_graph(scene, contact_tol, near_gap_tol);
    for c in graph.contacts {
        match c.relation {
            ContactRelation::Intersecting => {
                let penetration = -c.clearance;
                warnings.push(CraftsmanshipWarning {
                    object: c.object_a.clone(),
                    kind: CraftsmanshipWarningKind::Intersecting {
                        other: c.object_b.clone(),
                        penetration,
                    },
                    message: format!(
                        "'{}' intersects '{}' (penetration {:.4})",
                        c.object_a, c.object_b, penetration
                    ),
                });
            }
            ContactRelation::NearGap(gap) => {
                warnings.push(CraftsmanshipWarning {
                    object: c.object_a.clone(),
                    kind: CraftsmanshipWarningKind::NearGap {
                        other: c.object_b.clone(),
                        gap,
                    },
                    message: format!(
                        "'{}' has a near-gap of {:.4} to '{}'",
                        c.object_a, gap, c.object_b
                    ),
                });
            }
            ContactRelation::Contact | ContactRelation::Disjoint(_) => {}
        }
    }

    warnings
}

// ---------------------------------------------------------------------------
// Internal Geometry & BVH Primitives
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BvhTri {
    verts: [Vec3; 3],
    bounds: Aabb,
    centroid: Vec3,
    face: u32,
}

struct BvhNode {
    bounds: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

struct TriBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    fn build_from_mesh(mesh: &Mesh, world: Option<&Mat4>) -> TriBvh {
        let raw_tris = mesh.triangulate();
        let mut tris = Vec::with_capacity(raw_tris.len());
        for t in raw_tris {
            let verts = t.verts.map(|v| {
                let p = mesh.positions[v as usize];
                match world {
                    Some(m) => m.transform_point(p),
                    None => p,
                }
            });
            let mut bounds = Aabb::EMPTY;
            bounds.grow(verts[0]);
            bounds.grow(verts[1]);
            bounds.grow(verts[2]);
            let centroid = (verts[0] + verts[1] + verts[2]) / 3.0;
            tris.push(BvhTri { verts, bounds, centroid, face: t.face });
        }

        let mut bvh = TriBvh { tris, nodes: Vec::new() };
        if !bvh.tris.is_empty() {
            let count = bvh.tris.len();
            bvh.build_node(0, count);
        }
        bvh
    }

    fn root_bounds(&self) -> Aabb {
        self.nodes.first().map_or(Aabb::EMPTY, |n| n.bounds)
    }

    fn build_node(&mut self, start: usize, count: usize) -> usize {
        let mut bounds = Aabb::EMPTY;
        let mut c_bounds = Aabb::EMPTY;
        for t in &self.tris[start..start + count] {
            bounds = bounds.union(t.bounds);
            c_bounds.grow(t.centroid);
        }
        let node_idx = self.nodes.len();
        self.nodes.push(BvhNode { bounds, left: 0, right: 0, start, count });

        if count <= 4 {
            return node_idx;
        }

        let extent = c_bounds.size();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 1e-9 {
            return node_idx;
        }

        let mid = count / 2;
        self.tris[start..start + count].select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));

        let left = self.build_node(start, mid);
        let right = self.build_node(start + mid, count - mid);
        self.nodes[node_idx].left = left;
        self.nodes[node_idx].right = right;
        self.nodes[node_idx].count = 0;
        node_idx
    }

    fn raycast_closest(&self, origin: Vec3, dir: Vec3, t_min: f32, skip_face: Option<u32>) -> Option<f32> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { f32::INFINITY },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { f32::INFINITY },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { f32::INFINITY },
        );
        let mut best = f32::INFINITY;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if !ray_aabb_hit(origin, inv_dir, &node.bounds, t_min, best) {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if skip_face == Some(t.face) {
                        continue;
                    }
                    if let Some(hit_t) = ray_tri_hit(origin, dir, t.verts) {
                        if hit_t >= t_min && hit_t < best {
                            best = hit_t;
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        best.is_finite().then_some(best)
    }

    fn raycast_hit_count(&self, origin: Vec3, dir: Vec3) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { f32::INFINITY },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { f32::INFINITY },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { f32::INFINITY },
        );
        let mut hits = 0usize;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if !ray_aabb_hit(origin, inv_dir, &node.bounds, 1e-6, f32::INFINITY) {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if let Some(hit_t) = ray_tri_hit(origin, dir, t.verts) {
                        if hit_t > 1e-6 {
                            hits += 1;
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        hits
    }

    fn min_distance_sq_to_point(&self, p: Vec3) -> f32 {
        if self.nodes.is_empty() {
            return f32::INFINITY;
        }
        let mut best = f32::INFINITY;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if point_aabb_dist_sq(p, &node.bounds) >= best {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    let d2 = point_tri_dist_sq(p, t.verts);
                    if d2 < best {
                        best = d2;
                    }
                }
            } else {
                let dl = point_aabb_dist_sq(p, &self.nodes[node.left].bounds);
                let dr = point_aabb_dist_sq(p, &self.nodes[node.right].bounds);
                if dl < dr {
                    if dr < best {
                        stack.push(node.right);
                    }
                    if dl < best {
                        stack.push(node.left);
                    }
                } else {
                    if dl < best {
                        stack.push(node.left);
                    }
                    if dr < best {
                        stack.push(node.right);
                    }
                }
            }
        }
        best
    }

    fn min_distance_sq_to_tri(&self, tri: [Vec3; 3], tri_bounds: &Aabb, best: &mut f32) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if aabb_aabb_dist_sq(tri_bounds, &node.bounds) >= *best {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if aabb_aabb_dist_sq(tri_bounds, &t.bounds) >= *best {
                        continue;
                    }
                    let d2 = tri_tri_dist_sq(tri, t.verts);
                    if d2 < *best {
                        *best = d2;
                        if *best <= 1e-12 {
                            return;
                        }
                    }
                }
            } else {
                let dl = aabb_aabb_dist_sq(tri_bounds, &self.nodes[node.left].bounds);
                let dr = aabb_aabb_dist_sq(tri_bounds, &self.nodes[node.right].bounds);
                if dl < dr {
                    if dr < *best {
                        stack.push(node.right);
                    }
                    if dl < *best {
                        stack.push(node.left);
                    }
                } else {
                    if dl < *best {
                        stack.push(node.left);
                    }
                    if dr < *best {
                        stack.push(node.right);
                    }
                }
            }
        }
    }

    fn point_strictly_inside(&self, p: Vec3, surface_eps: f32) -> Option<f32> {
        let rb = self.root_bounds();
        if p.x <= rb.min.x + surface_eps
            || p.x >= rb.max.x - surface_eps
            || p.y <= rb.min.y + surface_eps
            || p.y >= rb.max.y - surface_eps
            || p.z <= rb.min.z + surface_eps
            || p.z >= rb.max.z - surface_eps
        {
            return None;
        }
        let dist_sq = self.min_distance_sq_to_point(p);
        if dist_sq <= surface_eps * surface_eps {
            return None;
        }
        // Majority vote across 3 skewed rays for robust parity.
        let dirs = [
            Vec3::new(0.7131, 0.5217, 0.4683).normalize(),
            Vec3::new(-0.4123, 0.8011, 0.4339).normalize(),
            Vec3::new(0.2819, -0.6317, 0.7221).normalize(),
        ];
        let inside_votes = dirs.iter().filter(|&&d| self.raycast_hit_count(p, d) % 2 == 1).count();
        (inside_votes >= 2).then(|| dist_sq.sqrt())
    }
}

fn detect_penetration(bvh_a: &TriBvh, bvh_b: &TriBvh) -> f32 {
    let scale = bvh_a.root_bounds().size().length().max(bvh_b.root_bounds().size().length()).max(1.0);
    let surface_eps = (scale * 1e-4).max(1e-5);
    let mut max_pen = 0.0_f32;

    // 1. Check whether any triangle centroid or vertex of A is strictly inside B, and vice versa.
    for t in &bvh_a.tris {
        if let Some(d) = bvh_b.point_strictly_inside(t.centroid, surface_eps) {
            max_pen = max_pen.max(d);
        }
        for &v in &t.verts {
            if let Some(d) = bvh_b.point_strictly_inside(v, surface_eps) {
                max_pen = max_pen.max(d);
            }
        }
    }
    for t in &bvh_b.tris {
        if let Some(d) = bvh_a.point_strictly_inside(t.centroid, surface_eps) {
            max_pen = max_pen.max(d);
        }
        for &v in &t.verts {
            if let Some(d) = bvh_a.point_strictly_inside(v, surface_eps) {
                max_pen = max_pen.max(d);
            }
        }
    }
    if max_pen > 0.0 {
        return max_pen;
    }

    // 2. Check for strict edge-through-triangle interior crossings.
    let plane_eps = (scale * 1e-4).max(1e-5);
    let mut stack = Vec::new();
    for ta in &bvh_a.tris {
        stack.clear();
        stack.push(0usize);
        while let Some(ni) = stack.pop() {
            let node = &bvh_b.nodes[ni];
            if !aabb_overlaps(&ta.bounds, &node.bounds) {
                continue;
            }
            if node.count > 0 {
                for tb in &bvh_b.tris[node.start..node.start + node.count] {
                    if !aabb_overlaps(&ta.bounds, &tb.bounds) {
                        continue;
                    }
                    let cross_depth = strict_tri_tri_crossing(ta.verts, tb.verts, plane_eps);
                    if cross_depth > 0.0 {
                        max_pen = max_pen.max(cross_depth);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
    max_pen
}

fn strict_tri_tri_crossing(a: [Vec3; 3], b: [Vec3; 3], eps: f32) -> f32 {
    let check = |edges_of: [Vec3; 3], target: [Vec3; 3]| -> f32 {
        let n = (target[1] - target[0]).cross(target[2] - target[0]);
        let n_len = n.length();
        if n_len < 1e-12 {
            return 0.0;
        }
        let n = n / n_len;
        let mut best = 0.0_f32;
        for e in 0..3 {
            let p0 = edges_of[e];
            let p1 = edges_of[(e + 1) % 3];
            let d0 = (p0 - target[0]).dot(n);
            let d1 = (p1 - target[0]).dot(n);
            // Must strictly straddle the target triangle's plane.
            if (d0 > eps && d1 < -eps) || (d0 < -eps && d1 > eps) {
                let dir = p1 - p0;
                if let Some(t) = ray_tri_hit(p0, dir, target) {
                    if t > 1e-5 && t < 1.0 - 1e-5 {
                        best = best.max(d0.abs().min(d1.abs()));
                    }
                }
            }
        }
        best
    };
    check(a, b).max(check(b, a))
}

fn ray_aabb_hit(origin: Vec3, inv_dir: Vec3, b: &Aabb, t_min: f32, t_max: f32) -> bool {
    let mut tmin = t_min;
    let mut tmax = t_max;
    for axis in 0..3 {
        let inv = inv_dir[axis];
        if inv.is_infinite() {
            if origin[axis] < b.min[axis] || origin[axis] > b.max[axis] {
                return false;
            }
        } else {
            let mut t0 = (b.min[axis] - origin[axis]) * inv;
            let mut t1 = (b.max[axis] - origin[axis]) * inv;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

fn ray_tri_hit(origin: Vec3, dir: Vec3, tri: [Vec3; 3]) -> Option<f32> {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - tri[0];
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    t.is_finite().then_some(t)
}

fn aabb_overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

fn point_aabb_dist_sq(p: Vec3, b: &Aabb) -> f32 {
    let dx = (b.min.x - p.x).max(0.0).max(p.x - b.max.x);
    let dy = (b.min.y - p.y).max(0.0).max(p.y - b.max.y);
    let dz = (b.min.z - p.z).max(0.0).max(p.z - b.max.z);
    dx * dx + dy * dy + dz * dz
}

fn aabb_aabb_dist_sq(a: &Aabb, b: &Aabb) -> f32 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `tri` to point `p` (Ericson, RTCD §5.1.5).
fn point_tri_dist_sq(p: Vec3, tri: [Vec3; 3]) -> f32 {
    let [a, b, c] = tri;
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p - a).length_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p - b).length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p - c).length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// Minimum squared distance between segments `(p1, q1)` and `(p2, q2)` (Ericson, RTCD §5.1.9).
fn seg_seg_dist_sq(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    (c1 - c2).length_squared()
}

/// Exact minimum squared distance between two 3D triangles.
fn tri_tri_dist_sq(a: [Vec3; 3], b: [Vec3; 3]) -> f32 {
    // Check if any edge of one triangle intersects the other triangle.
    for e in 0..3 {
        let dir_a = a[(e + 1) % 3] - a[e];
        if let Some(t) = ray_tri_hit(a[e], dir_a, b) {
            if (0.0..=1.0).contains(&t) {
                return 0.0;
            }
        }
        let dir_b = b[(e + 1) % 3] - b[e];
        if let Some(t) = ray_tri_hit(b[e], dir_b, a) {
            if (0.0..=1.0).contains(&t) {
                return 0.0;
            }
        }
    }

    let mut best = f32::INFINITY;
    for &va in &a {
        best = best.min(point_tri_dist_sq(va, b));
    }
    for &vb in &b {
        best = best.min(point_tri_dist_sq(vb, a));
    }
    for i in 0..3 {
        let a0 = a[i];
        let a1 = a[(i + 1) % 3];
        for j in 0..3 {
            let b0 = b[j];
            let b1 = b[(j + 1) % 3];
            best = best.min(seg_seg_dist_sq(a0, a1, b0, b1));
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn cad_facts_cube_and_torus() {
        let size = 2.0_f32;
        let cube = primitives::cube(size);
        let facts = extract_cad_facts(&cube, "UnitCube");

        assert_eq!(facts.vertex_count, 8);
        assert_eq!(facts.edge_count, 12);
        assert_eq!(facts.face_count, 6);
        assert!(facts.watertight);
        assert!(facts.manifold);
        assert_eq!(facts.euler_chi, 2);
        assert_eq!(facts.genus, Some(0));
        assert!((facts.signed_volume - 8.0).abs() < 1e-4);
        assert!((facts.surface_area - 24.0).abs() < 1e-4);
        assert_eq!(facts.planar_regions.len(), 6);
        for r in &facts.planar_regions {
            assert!((r.area - 4.0).abs() < 1e-4);
        }
        assert!(facts.cylindrical_features.is_empty());

        let wt = facts.wall_thickness.as_ref().expect("cube wall thickness");
        assert_eq!(wt.sample_count, 6);
        assert!((wt.min_wall - size).abs() < 1e-3, "min_wall={}", wt.min_wall);
        assert!((wt.median_wall - size).abs() < 1e-3, "median_wall={}", wt.median_wall);
        assert!((wt.max_wall - size).abs() < 1e-3, "max_wall={}", wt.max_wall);

        assert!(facts.symmetry.sym_x);
        assert!(facts.symmetry.sym_y);
        assert!(facts.symmetry.sym_z);

        let compact = facts.to_compact_json();
        assert_eq!(compact["name"], "UnitCube");
        assert_eq!(compact["chi"], 2);
        assert_eq!(compact["genus"], 0);
        assert_eq!(compact["watertight"], true);

        // Torus: chi = 0, genus = 1.
        let torus = primitives::torus(24, 12, 1.0, 0.25);
        let tf = extract_cad_facts(&torus, "Torus");
        assert!(tf.watertight);
        assert!(tf.manifold);
        assert_eq!(tf.euler_chi, 0);
        assert_eq!(tf.genus, Some(1));
        assert!(tf.symmetry.sym_x && tf.symmetry.sym_y && tf.symmetry.sym_z);
    }

    #[test]
    fn cad_facts_detects_cylindrical_boss() {
        let cyl = primitives::cylinder(32, 0.75, 3.0);
        let facts = extract_cad_facts(&cyl, "Shaft");

        assert!(facts.watertight);
        assert_eq!(facts.cylindrical_features.len(), 1, "features={:?}", facts.cylindrical_features);
        let boss = &facts.cylindrical_features[0];
        assert_eq!(boss.kind, CylindricalKind::Boss);
        assert!((boss.axis.dot(Vec3::Z).abs() - 1.0).abs() < 1e-3);
        assert!((boss.radius - 0.75).abs() < 1e-2, "radius={}", boss.radius);
        assert!((boss.depth - 3.0).abs() < 1e-2, "depth={}", boss.depth);
        assert!(boss.center.approx_eq(Vec3::ZERO, 1e-2));
    }

    #[test]
    fn slice_section_cube_at_zero() {
        let size = 2.5_f32;
        let cube = primitives::cube(size);
        let sec = slice_section(&cube, 0.0);

        assert_eq!(sec.loops.len(), 1);
        assert_eq!(sec.outer_count, 1);
        assert_eq!(sec.hole_count, 0);
        assert!((sec.net_area - size * size).abs() < 1e-3, "net_area={}", sec.net_area);
        assert!((sec.total_perimeter - 4.0 * size).abs() < 1e-3, "perim={}", sec.total_perimeter);
        assert!(!sec.loops[0].is_hole);
    }

    #[test]
    fn assembly_contact_graph_and_craftsmanship_lint() {
        // 1. Clean touching assembly: two 2x2x2 cubes flush at x = 1.0 -> 0 warnings.
        let mut clean = Scene::new();
        let a = clean.add_mesh_object("Base", primitives::cube(2.0));
        let b = clean.add_mesh_object("Cap", primitives::cube(2.0));
        clean.objects[a].transform.location = Vec3::new(0.0, 0.0, 0.0);
        clean.objects[b].transform.location = Vec3::new(2.0, 0.0, 0.0);

        let clean_graph = build_assembly_contact_graph(&clean, 1e-3, 0.05);
        assert_eq!(clean_graph.contacts.len(), 1);
        assert_eq!(clean_graph.contacts[0].relation, ContactRelation::Contact);
        assert!(clean_graph.contacts[0].clearance.abs() <= 1e-4);

        let clean_warnings = craftsmanship_lint(&clean, 0.5);
        assert!(clean_warnings.is_empty(), "expected 0 warnings, got: {:?}", clean_warnings);

        // 2. Full classification: Intersecting, Contact, NearGap, Disjoint.
        let mut scene = Scene::new();
        let o_ref = scene.add_mesh_object("Ref", primitives::cube(2.0));
        let o_int = scene.add_mesh_object("Overlapping", primitives::cube(2.0));
        let o_con = scene.add_mesh_object("Touching", primitives::cube(2.0));
        let o_gap = scene.add_mesh_object("NearGapBox", primitives::cube(2.0));
        let o_dis = scene.add_mesh_object("FarBox", primitives::cube(2.0));

        scene.objects[o_ref].transform.location = Vec3::new(0.0, 0.0, 0.0);
        // Overlaps Ref on +X by 0.2 (x in [0.8, 2.8] vs [-1, 1]).
        scene.objects[o_int].transform.location = Vec3::new(1.8, 0.0, 0.0);
        // Flush contact on -X (x in [-3, -1]).
        scene.objects[o_con].transform.location = Vec3::new(-2.0, 0.0, 0.0);
        // Near gap on +Y by 0.02 (y in [1.02, 3.02]).
        scene.objects[o_gap].transform.location = Vec3::new(0.0, 2.02, 0.0);
        // Disjoint on -Y by 3.0 (y in [-6, -4]).
        scene.objects[o_dis].transform.location = Vec3::new(0.0, -5.0, 0.0);

        let graph = build_assembly_contact_graph(&scene, 1e-3, 0.05);
        let find_pair = |x: &str, y: &str| -> &AssemblyContact {
            graph
                .contacts
                .iter()
                .find(|c| (c.object_a == x && c.object_b == y) || (c.object_a == y && c.object_b == x))
                .expect("pair present")
        };

        let c_int = find_pair("Ref", "Overlapping");
        assert_eq!(c_int.relation, ContactRelation::Intersecting, "c_int={:?}", c_int);
        assert!(c_int.clearance < 0.0);

        let c_con = find_pair("Ref", "Touching");
        assert_eq!(c_con.relation, ContactRelation::Contact, "c_con={:?}", c_con);
        assert!(c_con.clearance.abs() <= 1e-4);

        let c_gap = find_pair("Ref", "NearGapBox");
        match c_gap.relation {
            ContactRelation::NearGap(g) => assert!((g - 0.02).abs() < 1e-3, "gap={g}"),
            other => panic!("expected NearGap, got {other:?}"),
        }

        let c_dis = find_pair("Ref", "FarBox");
        match c_dis.relation {
            ContactRelation::Disjoint(d) => assert!((d - 3.0).abs() < 1e-3, "dist={d}"),
            other => panic!("expected Disjoint, got {other:?}"),
        }

        // Craftsmanship lint should flag the intersection and near-gap.
        let warnings = craftsmanship_lint(&scene, 0.5);
        assert!(warnings.iter().any(|w| matches!(w.kind, CraftsmanshipWarningKind::Intersecting { .. })));
        assert!(warnings.iter().any(|w| matches!(w.kind, CraftsmanshipWarningKind::NearGap { .. })));
    }

    /// Build a watertight hollow cylinder (tube) along Z with outer radius `r_out`,
    /// inner bore radius `r_in`, height `depth`, and `n` radial segments.
    fn make_tube(n: u32, r_out: f32, r_in: f32, depth: f32) -> Mesh {
        let h = depth * 0.5;
        let mut m = Mesh::new();
        let tau = core::f32::consts::TAU;
        // Ring 0: outer bottom, Ring 1: outer top, Ring 2: inner bottom, Ring 3: inner top.
        for &(r, z) in &[(r_out, -h), (r_out, h), (r_in, -h), (r_in, h)] {
            for i in 0..n {
                let a = tau * i as f32 / n as f32;
                m.add_vertex(Vec3::new(r * a.cos(), r * a.sin(), z));
            }
        }
        let (ob, ot, ib, it) = (0, n, 2 * n, 3 * n);
        for i in 0..n {
            let j = (i + 1) % n;
            // Outer wall (outward normals)
            m.add_face(&[ob + i, ob + j, ot + j, ot + i]);
            // Inner bore wall (inward normals pointing toward Z axis)
            m.add_face(&[ib + j, ib + i, it + i, it + j]);
            // Top annular cap (+Z normal)
            m.add_face(&[ot + i, ot + j, it + j, it + i]);
            // Bottom annular cap (-Z normal)
            m.add_face(&[ob + j, ob + i, ib + i, ib + j]);
        }
        m
    }

    #[test]
    fn tube_bore_boss_and_hollow_section() {
        let tube = make_tube(32, 2.0, 1.0, 2.0);
        let facts = extract_cad_facts(&tube, "Bushing");

        assert!(facts.watertight);
        assert_eq!(facts.euler_chi, 0);
        assert_eq!(facts.genus, Some(1));
        assert_eq!(facts.cylindrical_features.len(), 2, "features={:?}", facts.cylindrical_features);

        let boss = facts.cylindrical_features.iter().find(|f| f.kind == CylindricalKind::Boss).expect("boss");
        let bore = facts.cylindrical_features.iter().find(|f| f.kind == CylindricalKind::Bore).expect("bore");
        assert!((boss.radius - 2.0).abs() < 1e-2);
        assert!((bore.radius - 1.0).abs() < 1e-2);
        assert!(bore.is_through);

        let wt = facts.wall_thickness.as_ref().expect("tube wall thickness");
        assert!((wt.min_wall - 1.0).abs() < 0.05, "min_wall={}", wt.min_wall);

        // Cross-section at z = 0 should have 1 outer loop and 1 hole loop.
        let sec = slice_section(&tube, 0.0);
        assert_eq!(sec.outer_count, 1);
        assert_eq!(sec.hole_count, 1);
        let expected_area = core::f32::consts::PI * (4.0 - 1.0);
        assert!((sec.net_area - expected_area).abs() < 0.15, "net_area={} expected={}", sec.net_area, expected_area);
    }

    #[test]
    fn craftsmanship_lint_flags_non_watertight_and_thin_wall() {
        let mut scene = Scene::new();
        scene.add_mesh_object("OpenSheet", primitives::plane(2.0));
        let thin = scene.add_mesh_object("ThinPlate", primitives::cube(0.1));
        scene.objects[thin].transform.location = Vec3::new(5.0, 0.0, 0.0);

        let warnings = craftsmanship_lint(&scene, 0.5);
        assert!(warnings.iter().any(|w| w.object == "OpenSheet" && matches!(w.kind, CraftsmanshipWarningKind::NonWatertight)));
        assert!(warnings.iter().any(|w| w.object == "ThinPlate" && matches!(w.kind, CraftsmanshipWarningKind::ThinWall { .. })));
    }
}

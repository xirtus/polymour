// SPDX-License-Identifier: GPL-3.0-only
//! 3D Voronoi mesh fracture (Houdini RBD Material Fracture style) and
//! breakable glue constraint networks.
//!
//! Each Voronoi cell is computed by clipping the input mesh against bisector
//! half-space planes of neighboring sites using 3D Sutherland-Hodgman polygon
//! clipping, capping each cut plane with a triangulated interior polygon, and
//! tracking surviving shared cut faces to build an exact adjacency-based glue
//! constraint graph.

use crate::math::{Aabb, Vec2, Vec3};
use crate::mesh::{Face, Mesh};
use core::f32::consts::TAU;
use std::collections::{BTreeMap, HashMap};

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)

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

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    fn in_unit_sphere(&mut self) -> Vec3 {
        let u = self.next_f32();
        let cos_theta = self.range(-1.0, 1.0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = self.next_f32() * TAU;
        let r = u.cbrt();
        Vec3::new(r * sin_theta * phi.cos(), r * sin_theta * phi.sin(), r * cos_theta)
    }
}

// ---------------------------------------------------------------------------
// Public Types

/// How Voronoi fracture seed points are distributed inside the mesh bounds.
#[derive(Clone, Debug, PartialEq)]
pub enum SeedDistribution {
    /// Uniformly scattered sites across the mesh bounding box.
    Uniform { count: usize, seed: u64 },
    /// Multiple tight clusters of sites (e.g. brittle stress pockets).
    Clustered { clusters: usize, per_cluster: usize, radius: f32, seed: u64 },
    /// Dense shards around an impact point plus coarser outer shards.
    RadialImpact {
        impact_point: Vec3,
        inner_count: usize,
        outer_count: usize,
        impact_radius: f32,
        seed: u64,
    },
    /// Caller-supplied Voronoi seed positions.
    Explicit(Vec<Vec3>),
}

/// Configuration for [`voronoi_fracture`].
#[derive(Clone, Debug, PartialEq)]
pub struct FractureOptions {
    pub distribution: SeedDistribution,
    /// Material slot index assigned to newly generated interior cut faces.
    pub interior_material: u32,
    /// Outward explosion offset multiplier relative to the mesh center.
    pub explode_scale: f32,
    /// Generate planar UVs on newly created interior cut faces.
    pub generate_interior_uvs: bool,
}

impl Default for FractureOptions {
    fn default() -> Self {
        Self {
            distribution: SeedDistribution::Uniform { count: 8, seed: 42 },
            interior_material: 1,
            explode_scale: 0.0,
            generate_interior_uvs: true,
        }
    }
}

/// A single fractured piece produced by [`voronoi_fracture`].
#[derive(Clone, Debug, PartialEq)]
pub struct FractureShard {
    pub id: usize,
    pub seed_point: Vec3,
    pub centroid: Vec3,
    pub volume: f32,
    pub mesh: Mesh,
}

/// A breakable glue bond connecting two adjacent fracture shards.
#[derive(Clone, Debug, PartialEq)]
pub struct GlueBond {
    pub shard_a: usize,
    pub shard_b: usize,
    pub contact_area: f32,
    pub break_impulse: f32,
    pub broken: bool,
}

/// Network of breakable glue constraints between fractured shards.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlueNetwork {
    pub bonds: Vec<GlueBond>,
    pub shard_count: usize,
    bond_centers: Vec<Vec3>,
}

impl GlueNetwork {
    /// Build a glue network from explicit shard count, bonds, and bond contact centers.
    pub fn new(shard_count: usize, bonds: Vec<GlueBond>, bond_centers: Vec<Vec3>) -> Self {
        Self { bonds, shard_count, bond_centers }
    }

    /// Scale all bond `break_impulse` values proportionally to their `contact_area`.
    pub fn set_strength_per_area(&mut self, strength: f32) {
        for bond in &mut self.bonds {
            bond.break_impulse = bond.contact_area * strength.max(0.0);
        }
    }

    /// Number of currently intact (unbroken) glue bonds.
    pub fn intact_bond_count(&self) -> usize {
        self.bonds.iter().filter(|b| !b.broken).count()
    }

    /// Apply an impact impulse at `point` with linear falloff over `falloff_radius`.
    /// Breaks any intact bond whose attenuated impulse exceeds `break_impulse`.
    /// Returns the number of newly broken bonds.
    pub fn apply_impact_impulse(&mut self, point: Vec3, impulse: f32, falloff_radius: f32) -> usize {
        let mut newly_broken = 0;
        for (i, bond) in self.bonds.iter_mut().enumerate() {
            if bond.broken {
                continue;
            }
            let center = self.bond_centers.get(i).copied().unwrap_or(Vec3::ZERO);
            let dist = center.distance(point);
            let attenuated = if falloff_radius > 0.0 {
                let factor = (1.0 - dist / falloff_radius).max(0.0);
                impulse * factor
            } else if dist <= 1e-6 {
                impulse
            } else {
                0.0
            };
            if attenuated > bond.break_impulse {
                bond.broken = true;
                newly_broken += 1;
            }
        }
        newly_broken
    }

    /// Compute surviving connected rigid clusters of shard IDs using union-find.
    pub fn connected_clusters(&self) -> Vec<Vec<usize>> {
        let mut parent: Vec<usize> = (0..self.shard_count).collect();

        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }

        for bond in &self.bonds {
            if !bond.broken && bond.shard_a < self.shard_count && bond.shard_b < self.shard_count {
                let ra = find(&mut parent, bond.shard_a);
                let rb = find(&mut parent, bond.shard_b);
                if ra != rb {
                    if ra < rb {
                        parent[rb] = ra;
                    } else {
                        parent[ra] = rb;
                    }
                }
            }
        }

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..self.shard_count {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(i);
        }
        groups.into_values().collect()
    }
}

/// Result of [`voronoi_fracture`]: all surviving shards and their glue network.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureResult {
    pub shards: Vec<FractureShard>,
    pub glue: GlueNetwork,
}

impl FractureResult {
    /// Merge all shard meshes into a single combined [`Mesh`].
    pub fn to_combined_mesh(&self) -> Mesh {
        let mut combined = Mesh::new();
        for shard in &self.shards {
            combined.append(&shard.mesh);
        }
        combined
    }
}

// ---------------------------------------------------------------------------
// Seed Generation

fn clamp_to_aabb(p: Vec3, bounds: Aabb) -> Vec3 {
    Vec3::new(
        p.x.clamp(bounds.min.x, bounds.max.x),
        p.y.clamp(bounds.min.y, bounds.max.y),
        p.z.clamp(bounds.min.z, bounds.max.z),
    )
}

fn generate_seeds(bounds: Aabb, dist: &SeedDistribution) -> Vec<Vec3> {
    if bounds.is_empty() {
        return Vec::new();
    }
    match dist {
        SeedDistribution::Uniform { count, seed } => {
            let mut rng = Rng::new(*seed);
            (0..*count)
                .map(|_| {
                    Vec3::new(
                        rng.range(bounds.min.x, bounds.max.x),
                        rng.range(bounds.min.y, bounds.max.y),
                        rng.range(bounds.min.z, bounds.max.z),
                    )
                })
                .collect()
        }
        SeedDistribution::Clustered { clusters, per_cluster, radius, seed } => {
            let mut rng = Rng::new(*seed);
            let mut out = Vec::with_capacity(clusters.saturating_mul(*per_cluster));
            for _ in 0..*clusters {
                let center = Vec3::new(
                    rng.range(bounds.min.x, bounds.max.x),
                    rng.range(bounds.min.y, bounds.max.y),
                    rng.range(bounds.min.z, bounds.max.z),
                );
                for _ in 0..*per_cluster {
                    let offset = rng.in_unit_sphere() * *radius;
                    out.push(clamp_to_aabb(center + offset, bounds));
                }
            }
            out
        }
        SeedDistribution::RadialImpact {
            impact_point,
            inner_count,
            outer_count,
            impact_radius,
            seed,
        } => {
            let mut rng = Rng::new(*seed);
            let mut out = Vec::with_capacity(inner_count + outer_count);
            for _ in 0..*inner_count {
                // Bias slightly toward the impact point for denser core shattering.
                let dir = rng.in_unit_sphere();
                let p = *impact_point + dir * (*impact_radius * rng.next_f32().sqrt());
                out.push(clamp_to_aabb(p, bounds));
            }
            for _ in 0..*outer_count {
                out.push(Vec3::new(
                    rng.range(bounds.min.x, bounds.max.x),
                    rng.range(bounds.min.y, bounds.max.y),
                    rng.range(bounds.min.z, bounds.max.z),
                ));
            }
            out
        }
        SeedDistribution::Explicit(pts) => pts.clone(),
    }
}

// ---------------------------------------------------------------------------
// 3D Sutherland-Hodgman Polygon Clipping & Planar Cap Triangulation

#[derive(Clone, Debug)]
struct PolyVert {
    pos: Vec3,
    uv: Vec2,
}

#[derive(Clone, Debug)]
struct WorkPoly {
    verts: Vec<PolyVert>,
    material: u16,
    smooth: bool,
    /// `None` for original exterior faces; `Some(site_idx)` for cut faces
    /// created by the bisector plane against `site_idx`.
    neighbor_site: Option<usize>,
}

const PLANE_EPS: f32 = 1e-5;

/// Clip a single convex polygon against half-space `normal.dot(p) <= plane_d`.
/// Returns `(clipped_poly, optional_cut_segment (p_in, p_out))`.
fn clip_polygon_halfspace(
    poly: &WorkPoly,
    normal: Vec3,
    plane_d: f32,
) -> (Option<WorkPoly>, Option<(Vec3, Vec3)>) {
    let n = poly.verts.len();
    if n < 3 {
        return (None, None);
    }

    let dists: Vec<f32> = poly.verts.iter().map(|v| normal.dot(v.pos) - plane_d).collect();
    let any_in = dists.iter().any(|&d| d <= PLANE_EPS);
    if !any_in {
        return (None, None);
    }
    let any_out = dists.iter().any(|&d| d > PLANE_EPS);
    if !any_out {
        return (Some(poly.clone()), None);
    }

    let mut out_verts = Vec::with_capacity(n + 1);
    let mut p_in: Option<Vec3> = None;
    let mut p_out: Option<Vec3> = None;

    for i in 0..n {
        let j = (i + 1) % n;
        let va = &poly.verts[i];
        let vb = &poly.verts[j];
        let da = dists[i];
        let db = dists[j];
        let a_in = da <= PLANE_EPS;
        let b_in = db <= PLANE_EPS;

        if a_in {
            out_verts.push(va.clone());
        }

        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-12 { (da / denom).clamp(0.0, 1.0) } else { 0.5 };
            let pos = va.pos.lerp(vb.pos, t);
            let uv = va.uv.lerp(vb.uv, t);
            out_verts.push(PolyVert { pos, uv });
            if a_in && !b_in {
                p_out = Some(pos);
            } else {
                p_in = Some(pos);
            }
        }
    }

    // Remove consecutive duplicate vertices.
    let mut cleaned: Vec<PolyVert> = Vec::with_capacity(out_verts.len());
    for v in out_verts {
        if cleaned.last().is_none_or(|prev| prev.pos.distance(v.pos) > 1e-6) {
            cleaned.push(v);
        }
    }
    if cleaned.len() > 1 && cleaned.first().unwrap().pos.distance(cleaned.last().unwrap().pos) <= 1e-6 {
        cleaned.pop();
    }

    let cut_seg = match (p_in, p_out) {
        (Some(a), Some(b)) if a.distance(b) > 1e-6 => Some((a, b)),
        _ => None,
    };

    if cleaned.len() < 3 {
        return (None, cut_seg);
    }

    (
        Some(WorkPoly {
            verts: cleaned,
            material: poly.material,
            smooth: poly.smooth,
            neighbor_site: poly.neighbor_site,
        }),
        cut_seg,
    )
}

/// Chain directed cut segments `(a -> b)` into closed 3D polygon loops.
fn chain_cut_segments(segments: &[(Vec3, Vec3)]) -> Vec<Vec<Vec3>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();
    let tol = 1e-3;

    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![segments[start].0, segments[start].1];

        loop {
            let tail = *chain.last().unwrap();
            if chain.len() >= 3 && tail.distance(chain[0]) <= tol {
                chain.pop();
                break;
            }
            // Find the closest unused segment whose start matches `tail`.
            let mut best_idx = None;
            let mut best_dist = tol;
            for (k, &(sa, _)) in segments.iter().enumerate() {
                if !used[k] {
                    let d = sa.distance(tail);
                    if d < best_dist {
                        best_dist = d;
                        best_idx = Some(k);
                    }
                }
            }
            if let Some(k) = best_idx {
                used[k] = true;
                let next_pt = segments[k].1;
                if next_pt.distance(tail) > 1e-6 {
                    chain.push(next_pt);
                }
            } else {
                break;
            }
        }

        if chain.len() >= 3 {
            loops.push(chain);
        }
    }

    loops
}

/// Build an orthonormal tangent basis `(u, v)` on a plane with unit normal `n`
/// such that `u.cross(v) == n`.
fn plane_basis(n: Vec3) -> (Vec3, Vec3) {
    let u = n.any_orthonormal();
    let v = n.cross(u).normalize();
    (u, v)
}

/// Signed area of a 2D polygon (positive for counter-clockwise).
fn signed_area_2d(pts: &[Vec2]) -> f32 {
    let mut a = 0.0;
    let n = pts.len();
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a += p.x * q.y - q.x * p.y;
    }
    a * 0.5
}

fn cross_2d(o: Vec2, a: Vec2, b: Vec2) -> f32 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let d1 = cross_2d(a, b, p);
    let d2 = cross_2d(b, c, p);
    let d3 = cross_2d(c, a, p);
    d1 >= -1e-6 && d2 >= -1e-6 && d3 >= -1e-6
}

/// Triangulate a simple CCW 2D polygon via ear clipping.
fn ear_clip_2d(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n;

    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = idx[(i + m - 1) % m];
            let curr = idx[i];
            let next = idx[(i + 1) % m];
            let (a, b, c) = (pts[prev], pts[curr], pts[next]);
            if cross_2d(a, b, c) <= 1e-8 {
                continue;
            }
            let any_inside = idx.iter().any(|&k| {
                k != prev && k != curr && k != next && point_in_tri_2d(pts[k], a, b, c)
            });
            if !any_inside {
                tris.push([prev, curr, next]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for nearly collinear/degenerate vertices.
            for i in 1..idx.len() - 1 {
                tris.push([idx[0], idx[i], idx[i + 1]]);
            }
            return tris;
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

/// Clip a closed polygon soup by half-space `normal.dot(p) <= plane_d` and cap
/// the resulting opening with triangulated interior faces.
fn clip_soup_by_plane(
    polys: Vec<WorkPoly>,
    normal: Vec3,
    plane_d: f32,
    neighbor_site: usize,
    interior_material: u16,
    generate_interior_uvs: bool,
    uv_scale: f32,
) -> Vec<WorkPoly> {
    // Quick AABB reject: if all vertices are strictly inside, no clip needed.
    let mut any_out = false;
    let mut any_in = false;
    for poly in &polys {
        for v in &poly.verts {
            let d = normal.dot(v.pos) - plane_d;
            if d > PLANE_EPS {
                any_out = true;
            } else {
                any_in = true;
            }
        }
    }
    if !any_out {
        return polys;
    }
    if !any_in {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(polys.len() + 4);
    let mut cut_segments = Vec::new();

    for poly in &polys {
        let (clipped, seg) = clip_polygon_halfspace(poly, normal, plane_d);
        if let Some(cp) = clipped {
            out.push(cp);
        }
        if let Some(s) = seg {
            cut_segments.push(s);
        }
    }

    if cut_segments.len() >= 3 {
        let (u, v) = plane_basis(normal);
        let loops = chain_cut_segments(&cut_segments);
        for mut lp in loops {
            let mut pts2d: Vec<Vec2> = lp.iter().map(|&p| Vec2::new(p.dot(u), p.dot(v))).collect();
            if signed_area_2d(&pts2d) < 0.0 {
                lp.reverse();
                pts2d.reverse();
            }
            let tris = ear_clip_2d(&pts2d);
            for [a, b, c] in tris {
                let pa = lp[a];
                let pb = lp[b];
                let pc = lp[c];
                let area = (pb - pa).cross(pc - pa).length() * 0.5;
                if area <= 1e-8 {
                    continue;
                }
                let make_uv = |p: Vec3| -> Vec2 {
                    if generate_interior_uvs {
                        Vec2::new(p.dot(u) * uv_scale, p.dot(v) * uv_scale)
                    } else {
                        Vec2::ZERO
                    }
                };
                out.push(WorkPoly {
                    verts: vec![
                        PolyVert { pos: pa, uv: make_uv(pa) },
                        PolyVert { pos: pb, uv: make_uv(pb) },
                        PolyVert { pos: pc, uv: make_uv(pc) },
                    ],
                    material: interior_material,
                    smooth: false,
                    neighbor_site: Some(neighbor_site),
                });
            }
        }
    }

    out
}

fn poly_area_and_center(poly: &WorkPoly) -> (f32, Vec3) {
    if poly.verts.len() < 3 {
        return (0.0, Vec3::ZERO);
    }
    let p0 = poly.verts[0].pos;
    let mut area_vec = Vec3::ZERO;
    let mut center = Vec3::ZERO;
    for i in 1..poly.verts.len() - 1 {
        let a = poly.verts[i].pos - p0;
        let b = poly.verts[i + 1].pos - p0;
        let cr = a.cross(b);
        let w = cr.length() * 0.5;
        area_vec += cr;
        center += (p0 + poly.verts[i].pos + poly.verts[i + 1].pos) * (w / 3.0);
    }
    let area = area_vec.length() * 0.5;
    if area > 1e-9 {
        (area, center / area)
    } else {
        (0.0, p0)
    }
}

fn build_mesh_from_soup(polys: &[WorkPoly], has_uvs: bool) -> Mesh {
    let mut mesh = Mesh::new();
    for poly in polys {
        if poly.verts.len() < 3 {
            continue;
        }
        let mut verts = Vec::with_capacity(poly.verts.len());
        let mut uvs = if has_uvs { Vec::with_capacity(poly.verts.len()) } else { Vec::new() };
        for v in &poly.verts {
            let idx = mesh.add_vertex(v.pos);
            verts.push(idx);
            if has_uvs {
                uvs.push(v.uv);
            }
        }
        mesh.faces.push(Face {
            verts,
            uvs,
            material: poly.material,
            smooth: poly.smooth,
        });
    }
    mesh.weld(1e-5);
    mesh
}

fn compute_volume_and_centroid(mesh: &Mesh) -> (f32, Vec3) {
    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return (0.0, Vec3::ZERO);
    }
    let ref_p = mesh.positions.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
        / (mesh.positions.len() as f32);
    let mut vol6 = 0.0f32;
    let mut weighted_c = Vec3::ZERO;
    for t in mesh.triangulate() {
        let a = mesh.positions[t.verts[0] as usize] - ref_p;
        let b = mesh.positions[t.verts[1] as usize] - ref_p;
        let c = mesh.positions[t.verts[2] as usize] - ref_p;
        let v6 = a.dot(b.cross(c));
        vol6 += v6;
        weighted_c += (a + b + c) * (v6 * 0.25);
    }
    let volume = vol6 / 6.0;
    if volume.abs() > 1e-8 {
        (volume, ref_p + weighted_c / vol6)
    } else {
        (volume, ref_p)
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point

/// Fracture `mesh` into 3D Voronoi shards and automatically construct a
/// breakable [`GlueNetwork`] between adjacent shards.
pub fn voronoi_fracture(mesh: &Mesh, opts: &FractureOptions) -> FractureResult {
    let bounds = mesh.bounds();
    if bounds.is_empty() || mesh.faces.is_empty() {
        return FractureResult {
            shards: Vec::new(),
            glue: GlueNetwork::default(),
        };
    }

    let seeds = generate_seeds(bounds, &opts.distribution);
    if seeds.is_empty() {
        return FractureResult {
            shards: Vec::new(),
            glue: GlueNetwork::default(),
        };
    }

    // Triangulate input mesh into initial convex working polygons.
    let tris = mesh.triangulate();
    let input_has_uvs = mesh.has_uvs();
    let mut base_soup = Vec::with_capacity(tris.len());
    for tri in &tris {
        let face = &mesh.faces[tri.face as usize];
        let mut verts = Vec::with_capacity(3);
        for k in 0..3 {
            let vi = tri.verts[k] as usize;
            let ci = tri.corners[k] as usize;
            let uv = face.uvs.get(ci).copied().unwrap_or(Vec2::ZERO);
            verts.push(PolyVert { pos: mesh.positions[vi], uv });
        }
        base_soup.push(WorkPoly {
            verts,
            material: face.material,
            smooth: face.smooth,
            neighbor_site: None,
        });
    }

    let max_extent = bounds.size().max_elem().max(1e-4);
    let uv_scale = 1.0 / max_extent;
    let interior_mat = opts.interior_material.min(u16::MAX as u32) as u16;
    let out_has_uvs = input_has_uvs || opts.generate_interior_uvs;
    let mesh_center = bounds.center();

    let mut shards = Vec::new();
    let mut site_to_shard: HashMap<usize, usize> = HashMap::new();
    // Raw adjacency: (site_a, site_b) -> (total_area, area_weighted_center)
    let mut raw_contacts: HashMap<(usize, usize), (f32, Vec3)> = HashMap::new();

    for (i, &si) in seeds.iter().enumerate() {
        // Order candidate neighbor sites by distance for faster early pruning.
        let mut neighbors: Vec<(usize, f32)> = seeds
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(j, &sj)| (j, (sj - si).length_squared()))
            .collect();
        neighbors.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut soup = base_soup.clone();
        for (j, dist_sq) in neighbors {
            if soup.is_empty() {
                break;
            }
            if dist_sq < 1e-10 {
                continue;
            }
            let sj = seeds[j];
            let normal = (sj - si).normalize();
            let mid = (si + sj) * 0.5;
            let plane_d = normal.dot(mid);

            soup = clip_soup_by_plane(
                soup,
                normal,
                plane_d,
                j,
                interior_mat,
                opts.generate_interior_uvs,
                uv_scale,
            );
        }

        if soup.is_empty() {
            continue;
        }

        // Accumulate surviving shared Voronoi face areas for glue bonds.
        for poly in &soup {
            if let Some(j) = poly.neighbor_site {
                let (area, center) = poly_area_and_center(poly);
                if area > 1e-7 {
                    let key = if i < j { (i, j) } else { (j, i) };
                    let entry = raw_contacts.entry(key).or_insert((0.0, Vec3::ZERO));
                    entry.0 += area;
                    entry.1 += center * area;
                }
            }
        }

        let mut shard_mesh = build_mesh_from_soup(&soup, out_has_uvs);
        let (volume, mut centroid) = compute_volume_and_centroid(&shard_mesh);
        if volume <= 1e-7 || shard_mesh.faces.is_empty() {
            continue;
        }

        if opts.explode_scale != 0.0 {
            let offset = (centroid - mesh_center) * opts.explode_scale;
            shard_mesh.translate(offset);
            centroid += offset;
        }

        let shard_id = shards.len();
        site_to_shard.insert(i, shard_id);
        shards.push(FractureShard {
            id: shard_id,
            seed_point: si,
            centroid,
            volume,
            mesh: shard_mesh,
        });
    }

    // Build glue bonds for surviving adjacent shard pairs.
    let mut bonds = Vec::new();
    let mut bond_centers = Vec::new();
    let mut sorted_keys: Vec<(usize, usize)> = raw_contacts.keys().copied().collect();
    sorted_keys.sort_unstable();

    for (site_a, site_b) in sorted_keys {
        let (Some(&shard_a), Some(&shard_b)) = (site_to_shard.get(&site_a), site_to_shard.get(&site_b)) else {
            continue;
        };
        let (sum_area, weighted_center) = raw_contacts[&(site_a, site_b)];
        // Both sides of the bisector contributed their cap area, so divide by 2.
        let contact_area = sum_area * 0.5;
        let center = if sum_area > 1e-8 {
            weighted_center / sum_area
        } else {
            (shards[shard_a].centroid + shards[shard_b].centroid) * 0.5
        };
        if contact_area > 1e-6 {
            let (a, b) = if shard_a < shard_b { (shard_a, shard_b) } else { (shard_b, shard_a) };
            bonds.push(GlueBond {
                shard_a: a,
                shard_b: b,
                contact_area,
                break_impulse: contact_area * 10.0,
                broken: false,
            });
            bond_centers.push(center);
        }
    }

    let glue = GlueNetwork::new(shards.len(), bonds, bond_centers);
    FractureResult { shards, glue }
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn voronoi_two_explicit_seeds_bisect_cube_exactly() {
        let cube = primitives::cube(2.0); // volume = 8.0
        let opts = FractureOptions {
            distribution: SeedDistribution::Explicit(vec![
                Vec3::new(-0.5, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
            ]),
            interior_material: 3,
            explode_scale: 0.0,
            generate_interior_uvs: true,
        };
        let res = voronoi_fracture(&cube, &opts);
        assert_eq!(res.shards.len(), 2);

        let total_vol: f32 = res.shards.iter().map(|s| s.volume).sum();
        assert!((total_vol - 8.0).abs() < 1e-3, "expected total volume 8.0, got {total_vol}");
        for shard in &res.shards {
            assert!((shard.volume - 4.0).abs() < 1e-3, "half-cube volume {}", shard.volume);
            assert!(shard.mesh.validate().is_ok());
            assert!(shard.mesh.faces.iter().any(|f| f.material == 3), "interior material missing");
            assert!(shard.mesh.has_uvs(), "interior UVs should be generated");
        }

        // Single glue bond across the 2x2 = 4.0 contact plane.
        assert_eq!(res.glue.bonds.len(), 1);
        assert!(
            (res.glue.bonds[0].contact_area - 4.0).abs() < 0.05,
            "expected contact area ~4.0, got {}",
            res.glue.bonds[0].contact_area
        );
        assert_eq!(res.glue.connected_clusters().len(), 1);
    }

    #[test]
    fn voronoi_uniform_preserves_volume_and_validity() {
        let cube = primitives::cube(2.0);
        let opts = FractureOptions {
            distribution: SeedDistribution::Uniform { count: 12, seed: 1337 },
            interior_material: 2,
            explode_scale: 0.0,
            generate_interior_uvs: true,
        };
        let res = voronoi_fracture(&cube, &opts);
        assert_eq!(res.shards.len(), 12);

        let total_vol: f32 = res.shards.iter().map(|s| s.volume).sum();
        assert!(
            (total_vol - 8.0).abs() < 0.05,
            "sum of shard volumes should equal cube volume 8.0, got {total_vol}"
        );
        for shard in &res.shards {
            assert!(shard.volume > 0.0);
            assert!(shard.mesh.validate().is_ok());
        }
        assert!(!res.glue.bonds.is_empty());
        assert_eq!(res.glue.connected_clusters().len(), 1);
    }

    #[test]
    fn radial_impact_and_clustered_distributions_work() {
        let sphere = primitives::ico_sphere(2, 1.0);
        let sphere_vol = sphere.volume();

        let radial = voronoi_fracture(
            &sphere,
            &FractureOptions {
                distribution: SeedDistribution::RadialImpact {
                    impact_point: Vec3::new(0.8, 0.0, 0.0),
                    inner_count: 6,
                    outer_count: 4,
                    impact_radius: 0.4,
                    seed: 7,
                },
                interior_material: 1,
                explode_scale: 0.25,
                generate_interior_uvs: true,
            },
        );
        assert!(radial.shards.len() >= 6);
        let vol_sum: f32 = radial.shards.iter().map(|s| s.volume).sum();
        assert!((vol_sum - sphere_vol).abs() < 0.1, "sphere vol {sphere_vol} vs {vol_sum}");

        let clustered = voronoi_fracture(
            &primitives::cube(2.0),
            &FractureOptions {
                distribution: SeedDistribution::Clustered {
                    clusters: 2,
                    per_cluster: 4,
                    radius: 0.3,
                    seed: 99,
                },
                interior_material: 1,
                explode_scale: 0.0,
                generate_interior_uvs: false,
            },
        );
        assert_eq!(clustered.shards.len(), 8);
    }

    #[test]
    fn glue_network_breaks_locally_and_splits_clusters() {
        // 3 slices along X: [-1,-1/3], [-1/3,1/3], [1/3,1]
        let cube = primitives::cube(2.0);
        let opts = FractureOptions {
            distribution: SeedDistribution::Explicit(vec![
                Vec3::new(-0.66, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.66, 0.0, 0.0),
            ]),
            interior_material: 1,
            explode_scale: 0.0,
            generate_interior_uvs: true,
        };
        let mut res = voronoi_fracture(&cube, &opts);
        assert_eq!(res.shards.len(), 3);
        assert_eq!(res.glue.bonds.len(), 2);
        assert_eq!(res.glue.connected_clusters().len(), 1);

        // Hit only the right bond near x = +0.33 with a small radius.
        let broken = res.glue.apply_impact_impulse(Vec3::new(0.33, 0.0, 0.0), 100.0, 0.4);
        assert_eq!(broken, 1);
        assert_eq!(res.glue.intact_bond_count(), 1);

        let clusters = res.glue.connected_clusters();
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0], vec![0, 1]);
        assert_eq!(clusters[1], vec![2]);

        // Hit the remaining bond near x = -0.33.
        let broken2 = res.glue.apply_impact_impulse(Vec3::new(-0.33, 0.0, 0.0), 100.0, 0.4);
        assert_eq!(broken2, 1);
        assert_eq!(res.glue.connected_clusters().len(), 3);
    }
}

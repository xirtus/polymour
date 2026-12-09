// SPDX-License-Identifier: GPL-3.0-only
//! Declarative `Polymour-Pipe` Modeling DSL, Semantic Selectors & CAD Primitives.
//!
//! Provides:
//! - **Semantic Selectors** ([`SemanticSelector`], [`select_faces`], [`select_edges`]):
//!   pure geometric face and edge selection based on face normals and bounding-box
//!   extrema, eliminating fragile integer topology indices.
//! - **CAD Primitives**: [`make_box`], [`make_thread`], [`make_loft`], [`make_text3d`].
//! - **Declarative Pipe DSL** ([`eval_pipe`]): multi-line scripts with `#` comments,
//!   `units(...)`, part assignments, pipe chains (`|`), batched CSG booleans,
//!   relational placement (`on`, `align`), linear/radial patterns, PBR materials,
//!   and built-in geometric queries (`section`, `clearance`).
//! - **LLM Tooling**: [`pipe_llm_spec`] and [`pipe_gbnf_grammar`].

use crate::hard_surface::{csg_boolean, CutterOp};
use crate::math::{Aabb, Mat4, Quat, Vec2, Vec3};
use crate::mesh::{edge_key, Face, Mesh};
use crate::ops;
use crate::primitives;
use crate::scene::{Material, Object, ObjectData, Scene};
use core::f32::consts::TAU;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

// ===========================================================================
// 1. Semantic Edge & Face Selectors
// ===========================================================================

/// Geometric topology selector that operates on face normals and bounding-box
/// extrema rather than fragile integer indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemanticSelector {
    All,
    Top,
    Bottom,
    Sides,
    TopRim,
    BottomRim,
    Vertical,
    OuterRim,
}

impl SemanticSelector {
    /// Parse a selector name (case-insensitive, accepts underscores or hyphens).
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "all" => Some(Self::All),
            "top" => Some(Self::Top),
            "bottom" => Some(Self::Bottom),
            "sides" | "side" => Some(Self::Sides),
            "top_rim" | "toprim" => Some(Self::TopRim),
            "bottom_rim" | "bottomrim" => Some(Self::BottomRim),
            "vertical" | "vert" => Some(Self::Vertical),
            "outer_rim" | "outerrim" | "outer" => Some(Self::OuterRim),
            _ => None,
        }
    }
}

/// Select face indices matching a [`SemanticSelector`] using pure geometric
/// predicates (face normals and bounding-box Z/XY extrema).
pub fn select_faces(mesh: &Mesh, selector: SemanticSelector) -> Vec<usize> {
    if mesh.faces.is_empty() {
        return Vec::new();
    }
    if selector == SemanticSelector::All {
        return (0..mesh.faces.len()).collect();
    }
    let bounds = mesh.bounds();
    let eps = (bounds.size().max_elem() * 1e-3).max(1e-4);
    let center_xy = Vec2::new(bounds.center().x, bounds.center().y);

    let max_r_sq = if selector == SemanticSelector::OuterRim {
        mesh.positions
            .iter()
            .map(|p| {
                let dx = p.x - center_xy.x;
                let dy = p.y - center_xy.y;
                dx * dx + dy * dy
            })
            .fold(0.0f32, f32::max)
    } else {
        0.0
    };
    let max_r = max_r_sq.sqrt();

    let mut out = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            continue;
        }
        let n = mesh.face_normal(fi);
        let c = mesh.face_center(fi);
        let keep = match selector {
            SemanticSelector::All => true,
            SemanticSelector::Top => n.z > 0.7,
            SemanticSelector::Bottom => n.z < -0.7,
            SemanticSelector::Sides | SemanticSelector::Vertical => n.z.abs() < 0.35,
            SemanticSelector::TopRim => {
                n.z > 0.7 && c.z >= bounds.max.z - eps
            }
            SemanticSelector::BottomRim => {
                n.z < -0.7 && c.z <= bounds.min.z + eps
            }
            SemanticSelector::OuterRim => {
                if n.z.abs() >= 0.35 {
                    false
                } else {
                    f.verts.iter().all(|&vi| {
                        let p = mesh.positions[vi as usize];
                        let on_box_wall = (p.x - bounds.min.x).abs() <= eps
                            || (p.x - bounds.max.x).abs() <= eps
                            || (p.y - bounds.min.y).abs() <= eps
                            || (p.y - bounds.max.y).abs() <= eps;
                        let r = ((p.x - center_xy.x).powi(2) + (p.y - center_xy.y).powi(2)).sqrt();
                        on_box_wall || r >= max_r - eps * 2.0
                    })
                }
            }
        };
        if keep {
            out.push(fi);
        }
    }
    out
}

/// Select undirected mesh edges `[a, b]` matching a [`SemanticSelector`].
pub fn select_edges(mesh: &Mesh, selector: SemanticSelector) -> Vec<[u32; 2]> {
    let all_edges = mesh.edges();
    if all_edges.is_empty() {
        return Vec::new();
    }
    if selector == SemanticSelector::All {
        return all_edges;
    }

    let bounds = mesh.bounds();
    let eps = (bounds.size().max_elem() * 1e-3).max(1e-4);
    let center_xy = Vec2::new(bounds.center().x, bounds.center().y);

    // Map each undirected edge to its adjacent face normals.
    let mut edge_normals: HashMap<(u32, u32), Vec<Vec3>> = HashMap::with_capacity(all_edges.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        for (a, b) in f.edges() {
            edge_normals.entry(edge_key(a, b)).or_default().push(n);
        }
    }

    let max_r = if selector == SemanticSelector::OuterRim {
        mesh.positions
            .iter()
            .map(|p| ((p.x - center_xy.x).powi(2) + (p.y - center_xy.y).powi(2)).sqrt())
            .fold(0.0f32, f32::max)
    } else {
        0.0
    };

    let mut out = Vec::new();
    for [a, b] in all_edges {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let normals = edge_normals.get(&edge_key(a, b));

        let keep = match selector {
            SemanticSelector::All => true,
            SemanticSelector::Top => {
                pa.z >= bounds.max.z - eps && pb.z >= bounds.max.z - eps
            }
            SemanticSelector::Bottom => {
                pa.z <= bounds.min.z + eps && pb.z <= bounds.min.z + eps
            }
            SemanticSelector::Sides => normals.is_some_and(|ns| ns.iter().any(|n| n.z.abs() < 0.35)),
            SemanticSelector::TopRim => {
                let at_top = pa.z >= bounds.max.z - eps && pb.z >= bounds.max.z - eps;
                if !at_top {
                    false
                } else if let Some(ns) = normals {
                    // Exclude interior diagonals shared exclusively by coplanar top faces.
                    ns.len() == 1 || ns.iter().any(|n| n.z <= 0.7)
                } else {
                    true
                }
            }
            SemanticSelector::BottomRim => {
                let at_bot = pa.z <= bounds.min.z + eps && pb.z <= bounds.min.z + eps;
                if !at_bot {
                    false
                } else if let Some(ns) = normals {
                    ns.len() == 1 || ns.iter().any(|n| n.z >= -0.7)
                } else {
                    true
                }
            }
            SemanticSelector::Vertical => {
                let dir = (pb - pa).normalize();
                dir.z.abs() > 0.7
            }
            SemanticSelector::OuterRim => {
                let on_outer = |p: Vec3| -> bool {
                    let on_box = (p.x - bounds.min.x).abs() <= eps
                        || (p.x - bounds.max.x).abs() <= eps
                        || (p.y - bounds.min.y).abs() <= eps
                        || (p.y - bounds.max.y).abs() <= eps;
                    let r = ((p.x - center_xy.x).powi(2) + (p.y - center_xy.y).powi(2)).sqrt();
                    on_box || r >= max_r - eps * 2.0
                };
                on_outer(pa) && on_outer(pb)
            }
        };

        if keep {
            out.push([a, b]);
        }
    }
    out
}

// ===========================================================================
// 2. CAD Primitives
// ===========================================================================

/// Axis-aligned box with dimensions `(w, d, h)` along `(X, Y, Z)`, centered at
/// the origin `[-w/2..w/2, -d/2..d/2, -h/2..h/2]` matching [`primitives::cube`].
pub fn make_box(w: f32, d: f32, h: f32) -> Mesh {
    let (hx, hy, hz) = (w.abs().max(1e-5) * 0.5, d.abs().max(1e-5) * 0.5, h.abs().max(1e-5) * 0.5);
    let mut m = Mesh::new();
    for i in 0..8 {
        m.add_vertex(Vec3::new(
            if i & 1 != 0 { hx } else { -hx },
            if i & 2 != 0 { hy } else { -hy },
            if i & 4 != 0 { hz } else { -hz },
        ));
    }
    let faces = [
        [0, 2, 3, 1], // -Z bottom
        [4, 5, 7, 6], // +Z top
        [0, 1, 5, 4], // -Y front
        [2, 6, 7, 3], // +Y back
        [0, 4, 6, 2], // -X left
        [1, 3, 7, 5], // +X right
    ];
    let uv = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    for f in faces {
        m.faces.push(Face {
            verts: f.to_vec(),
            uvs: uv.to_vec(),
            ..Default::default()
        });
    }
    m
}

/// Watertight helical screw thread cylinder with a triangular V-profile ridge
/// spiraling around the Z axis, centered in Z.
///
/// - `major_r`: outer crest radius.
/// - `pitch`: axial distance between consecutive thread crests.
/// - `turns`: number of helical revolutions.
/// - `depth`: radial thread depth (`minor_r = major_r - depth`).
/// - `segs`: angular segments per revolution (clamped to `>= 6`).
pub fn make_thread(major_r: f32, pitch: f32, turns: f32, depth: f32, segs: u32) -> Mesh {
    let segs = segs.max(6);
    let major_r = major_r.abs().max(1e-3);
    let pitch = pitch.abs().max(1e-3);
    let turns = turns.abs().max(0.5);
    let depth = depth.abs().clamp(1e-4, major_r * 0.85);
    let minor_r = major_r - depth;

    let total_h = pitch * turns;
    let z_min = -total_h * 0.5;

    // Use 6 axial subdivisions per turn so every helical V-ridge has crisp crests and roots.
    let rows_per_turn = 6u32;
    let n_rows = ((turns * rows_per_turn as f32).ceil() as u32).max(4);

    let mut m = Mesh::new();
    let bot_center = m.add_vertex(Vec3::new(0.0, 0.0, z_min));
    let top_center = m.add_vertex(Vec3::new(0.0, 0.0, -z_min));

    let ring_start = m.vertex_count() as u32;
    for r in 0..=n_rows {
        let v = r as f32 / n_rows as f32;
        let z = z_min + v * total_h;
        // Taper thread depth cleanly to 0 at the bottom and top cap rings so caps are flat circles.
        let end_fade = if r == 0 || r == n_rows {
            0.0
        } else if r == 1 || r == n_rows - 1 {
            0.5
        } else {
            1.0
        };
        for c in 0..segs {
            let u = c as f32 / segs as f32;
            let theta = u * TAU;
            let phase = (v * turns - u).rem_euclid(1.0);
            // Triangular V-profile: 0 at root (phase=0,1), 1 at crest (phase=0.5).
            let v_prof = 1.0 - (2.0 * phase - 1.0).abs();
            let rad = minor_r + depth * v_prof * end_fade;
            m.add_vertex(Vec3::new(rad * theta.cos(), rad * theta.sin(), z));
        }
    }

    let vid = |r: u32, c: u32| ring_start + r * segs + (c % segs);

    // Side wall: triangulated along the helix diagonal for sharp V-crest continuity.
    for r in 0..n_rows {
        for c in 0..segs {
            let a = vid(r, c);
            let b = vid(r, c + 1);
            let d = vid(r + 1, c);
            let e = vid(r + 1, c + 1);
            m.add_face(&[a, b, e]);
            m.add_face(&[a, e, d]);
        }
    }

    // Bottom cap (-Z outward) and top cap (+Z outward).
    for c in 0..segs {
        m.add_face(&[bot_center, vid(0, c + 1), vid(0, c)]);
        m.add_face(&[top_center, vid(n_rows, c), vid(n_rows, c + 1)]);
    }

    m
}

/// Resample a closed 3D polygon to `target_n` evenly spaced vertices by arc length.
fn resample_profile(profile: &[Vec3], target_n: usize) -> Vec<Vec3> {
    if profile.len() == target_n || profile.is_empty() {
        return profile.to_vec();
    }
    let m = profile.len();
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0f32);
    let mut total = 0.0f32;
    for i in 0..m {
        total += profile[i].distance(profile[(i + 1) % m]);
        cum.push(total);
    }
    if total <= 1e-12 {
        return vec![profile[0]; target_n];
    }
    let mut out = Vec::with_capacity(target_n);
    for k in 0..target_n {
        let s = (k as f32 / target_n as f32) * total;
        let mut idx = 0usize;
        while idx + 1 < m && cum[idx + 1] < s {
            idx += 1;
        }
        let seg_len = (cum[idx + 1] - cum[idx]).max(1e-12);
        let t = ((s - cum[idx]) / seg_len).clamp(0.0, 1.0);
        out.push(profile[idx].lerp(profile[(idx + 1) % m], t));
    }
    out
}

/// Newell's method polygon normal for a 3D ring.
fn ring_normal(ring: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    let k = ring.len();
    for i in 0..k {
        let a = ring[i];
        let b = ring[(i + 1) % k];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n.normalize()
}

fn ring_center(ring: &[Vec3]) -> Vec3 {
    if ring.is_empty() {
        return Vec3::ZERO;
    }
    let sum = ring.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
    sum / ring.len() as f32
}

/// Watertight lofted solid skinning consecutive 3D polygon profiles with start
/// and end caps (or closed smoothly into a ring when `closed == true`).
pub fn make_loft(profiles: &[Vec<Vec3>], closed: bool) -> Mesh {
    if profiles.len() < 2 || profiles.iter().any(|p| p.len() < 3) {
        return Mesh::new();
    }
    let target_n = profiles.iter().map(|p| p.len()).max().unwrap_or(3).max(3);
    let mut rings: Vec<Vec<Vec3>> = profiles
        .iter()
        .map(|p| resample_profile(p, target_n))
        .collect();

    // Ensure profile winding is CCW when viewed along the loft direction so
    // side faces and caps face outward.
    let loft_dir = (ring_center(&rings[1]) - ring_center(&rings[0])).normalize();
    let n0 = ring_normal(&rings[0]);
    if loft_dir.length_squared() > 1e-10 && n0.dot(loft_dir) < 0.0 {
        for r in &mut rings {
            r.reverse();
        }
    }

    let mut m = Mesh::new();
    let k = rings.len();
    for r in &rings {
        for &p in r {
            m.add_vertex(p);
        }
    }

    let vid = |ri: usize, ci: usize| (ri * target_n + (ci % target_n)) as u32;
    let spans = if closed { k } else { k - 1 };
    for ri in 0..spans {
        let next_ri = (ri + 1) % k;
        for ci in 0..target_n {
            let a = vid(ri, ci);
            let b = vid(ri, ci + 1);
            let c = vid(next_ri, ci + 1);
            let d = vid(next_ri, ci);
            m.add_face(&[a, b, c, d]);
        }
    }

    if !closed {
        let start_cap: Vec<u32> = (0..target_n).rev().map(|ci| vid(0, ci)).collect();
        let end_cap: Vec<u32> = (0..target_n).map(|ci| vid(k - 1, ci)).collect();
        m.add_face(&start_cap);
        m.add_face(&end_cap);
    }

    if m.volume() < 0.0 {
        m.flip_normals();
    }
    m
}

/// 5x7 uppercase ASCII & digit bitmap font (each row is a 5-bit mask, bit 4 = leftmost pixel).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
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
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        ' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111],
    }
}

/// Extrude a string into clean, watertight 3D voxel-merged box glyphs using a
/// built-in 5x7 uppercase ASCII/digit bitmap font.
///
/// Adjacent pixels share vertices and omit internal faces; diagonally touching
/// checkerboard corners receive distinct vertex indices so every glyph is a
/// strictly closed 2-manifold with zero pinch edges.
pub fn make_text3d(text: &str, height: f32, depth: f32) -> Mesh {
    let height = height.abs().max(1e-4);
    let depth = depth.abs().max(1e-4);
    let px = height / 7.0;
    let hz = depth * 0.5;
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Mesh::new();
    }

    let char_stride = 6.0 * px;
    let total_w = (chars.len() as f32 * 6.0 - 1.0) * px;
    let x_origin = -total_w * 0.5;
    let y_origin = -height * 0.5;

    let mut m = Mesh::new();

    for (ci, ch) in chars.iter().enumerate() {
        let rows = glyph_5x7(*ch);
        let filled = |c: i32, r: i32| -> bool {
            if !(0..5).contains(&c) || !(0..7).contains(&r) {
                return false;
            }
            (rows[r as usize] >> (4 - c)) & 1 != 0
        };

        let base_x = x_origin + ci as f32 * char_stride;

        // Allocate corner vertices per (grid_x, grid_y, z_layer, split_group) so
        // face-adjacent voxels share vertices while diagonal-only checkerboard
        // corners stay manifold (valence-2 edges).
        let mut corner_map: HashMap<(i32, i32, u8, u8), u32> = HashMap::new();
        let mut get_corner = |m: &mut Mesh, c: i32, r: i32, dc: i32, dr: i32, z_top: u8| -> u32 {
            let gx = c + dc;
            let gy = r + dr; // grid row from top (0..=7)
            // Check the 4 voxels around grid vertex (gx, gy):
            let tl = filled(gx - 1, gy - 1);
            let tr = filled(gx, gy - 1);
            let bl = filled(gx - 1, gy);
            let br = filled(gx, gy);
            let checkerboard = (tl && br && !tr && !bl) || (tr && bl && !tl && !br);
            let group = if checkerboard {
                // Separate the two diagonally opposite voxels into groups 0 and 1.
                if (c == gx - 1 && r == gy - 1) || (c == gx && r == gy - 1) {
                    0
                } else {
                    1
                }
            } else {
                0
            };
            *corner_map.entry((gx, gy, z_top, group)).or_insert_with(|| {
                let x = base_x + gx as f32 * px;
                let y = y_origin + (7 - gy) as f32 * px;
                let z = if z_top == 1 { hz } else { -hz };
                m.add_vertex(Vec3::new(x, y, z))
            })
        };

        for r in 0..7i32 {
            for c in 0..5i32 {
                if !filled(c, r) {
                    continue;
                }
                // Note: gy increases downward (row 0 = top = +Y, row 7 = bottom = -Y).
                // So bottom of pixel is dr=1 (lower Y), top of pixel is dr=0 (higher Y).
                let b00 = get_corner(&mut m, c, r, 0, 1, 0); // -X, -Y, -Z
                let b10 = get_corner(&mut m, c, r, 1, 1, 0); // +X, -Y, -Z
                let b11 = get_corner(&mut m, c, r, 1, 0, 0); // +X, +Y, -Z
                let b01 = get_corner(&mut m, c, r, 0, 0, 0); // -X, +Y, -Z

                let t00 = get_corner(&mut m, c, r, 0, 1, 1); // -X, -Y, +Z
                let t10 = get_corner(&mut m, c, r, 1, 1, 1); // +X, -Y, +Z
                let t11 = get_corner(&mut m, c, r, 1, 0, 1); // +X, +Y, +Z
                let t01 = get_corner(&mut m, c, r, 0, 0, 1); // -X, +Y, +Z

                // +Z front face and -Z back face (always exposed).
                m.add_face(&[t00, t10, t11, t01]);
                m.add_face(&[b00, b01, b11, b10]);

                // Side faces only when neighbor voxel is empty.
                if !filled(c - 1, r) {
                    m.add_face(&[b00, t00, t01, b01]); // -X
                }
                if !filled(c + 1, r) {
                    m.add_face(&[b10, b11, t11, t10]); // +X
                }
                if !filled(c, r - 1) {
                    m.add_face(&[b01, t01, t11, b11]); // +Y (row - 1 is above)
                }
                if !filled(c, r + 1) {
                    m.add_face(&[b00, b10, t10, t00]); // -Y (row + 1 is below)
                }
            }
        }
    }

    m
}

// ===========================================================================
// 3. Geometric Helpers (Shell, Section, Clearance)
// ===========================================================================

/// Hollow a solid mesh with wall `thickness` and optional open face
/// (`"top"`, `"bottom"`, or `"none"`).
fn apply_shell(mesh: &Mesh, thickness: f32, open: &str) -> Result<Mesh, String> {
    let thickness = thickness.abs();
    if thickness <= 1e-6 {
        return Ok(mesh.clone());
    }
    let b = mesh.bounds();
    if b.is_empty() {
        return Ok(mesh.clone());
    }
    let sz = b.size();
    let center = b.center();

    let sx = ((sz.x - 2.0 * thickness) / sz.x.max(1e-6)).max(0.05);
    let sy = ((sz.y - 2.0 * thickness) / sz.y.max(1e-6)).max(0.05);

    let (inner_min_z, inner_max_z) = match open.trim().to_ascii_lowercase().as_str() {
        "top" => (
            b.min.z + thickness.min(sz.z * 0.9),
            b.max.z + thickness.max(sz.z * 0.15),
        ),
        "bottom" => (
            b.min.z - thickness.max(sz.z * 0.15),
            b.max.z - thickness.min(sz.z * 0.9),
        ),
        "none" | "closed" => (
            b.min.z + thickness.min(sz.z * 0.45),
            b.max.z - thickness.min(sz.z * 0.45),
        ),
        other => {
            return Err(format!(
                "shell(): invalid open mode '{other}', expected \"top\", \"bottom\", or \"none\""
            ))
        }
    };

    let inner_h = (inner_max_z - inner_min_z).max(1e-4);
    let sz_scale = inner_h / sz.z.max(1e-6);
    let inner_cz = 0.5 * (inner_min_z + inner_max_z);

    let mut inner = mesh.clone();
    let to_origin = Mat4::translation(-center);
    let scale = Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::new(sx, sy, sz_scale));
    let to_target = Mat4::translation(Vec3::new(center.x, center.y, inner_cz));
    let xform = to_target * scale * to_origin;
    inner.transform(&xform);

    Ok(csg_boolean(mesh, &inner, CutterOp::Difference))
}

/// Horizontal cross-section summary at plane `Z = z`.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionSummary {
    pub z: f32,
    pub segment_count: usize,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

/// Compute horizontal slice intersections of `mesh` with plane `Z = z`.
pub fn mesh_section_z(mesh: &Mesh, z: f32) -> Option<SectionSummary> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut segs = 0usize;

    for tri in mesh.triangulate() {
        let pts = tri.verts.map(|i| mesh.positions[i as usize]);
        let mut hits = Vec::with_capacity(3);
        for e in 0..3 {
            let a = pts[e];
            let b = pts[(e + 1) % 3];
            let da = a.z - z;
            let db = b.z - z;
            if da.abs() <= 1e-6 {
                hits.push(a);
            } else if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                let t = da / (da - db);
                hits.push(a.lerp(b, t));
            }
        }
        // Deduplicate nearly identical hit points on this triangle.
        let mut uniq: Vec<Vec3> = Vec::with_capacity(2);
        for p in hits {
            if !uniq.iter().any(|q| q.distance(p) <= 1e-5) {
                uniq.push(p);
            }
        }
        if uniq.len() >= 2 {
            segs += 1;
            for p in uniq {
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
                min_y = min_y.min(p.y);
                max_y = max_y.max(p.y);
            }
        }
    }

    if segs == 0 {
        None
    } else {
        Some(SectionSummary {
            z,
            segment_count: segs,
            min_x,
            max_x,
            min_y,
            max_y,
        })
    }
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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

/// Squared minimum distance between two 3D line segments `(p1, q1)` and `(p2, q2)`.
fn segment_segment_dist_sq(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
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
            let mut s = if denom != 0.0 {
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

/// Minimum distance between two triangles in 3D (checks vertices vs opposite
/// triangle and all 9 edge-edge pairs).
fn tri_tri_dist_sq(t1: [Vec3; 3], t2: [Vec3; 3]) -> f32 {
    let mut best = f32::INFINITY;
    for &p in &t1 {
        let q = closest_point_on_tri(p, t2[0], t2[1], t2[2]);
        best = best.min((p - q).length_squared());
    }
    for &p in &t2 {
        let q = closest_point_on_tri(p, t1[0], t1[1], t1[2]);
        best = best.min((p - q).length_squared());
    }
    for i in 0..3 {
        let a1 = t1[i];
        let b1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let a2 = t2[j];
            let b2 = t2[(j + 1) % 3];
            best = best.min(segment_segment_dist_sq(a1, b1, a2, b2));
        }
    }
    best
}

fn aabb_dist_sq(a: Aabb, b: Aabb) -> f32 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Exact minimum surface distance between two meshes.
pub fn mesh_clearance(a: &Mesh, b: &Mesh) -> f32 {
    let tris_a: Vec<([Vec3; 3], Aabb)> = a
        .triangulate()
        .into_iter()
        .map(|t| {
            let pts = t.verts.map(|i| a.positions[i as usize]);
            let mut bb = Aabb::EMPTY;
            for p in pts {
                bb.grow(p);
            }
            (pts, bb)
        })
        .collect();
    let tris_b: Vec<([Vec3; 3], Aabb)> = b
        .triangulate()
        .into_iter()
        .map(|t| {
            let pts = t.verts.map(|i| b.positions[i as usize]);
            let mut bb = Aabb::EMPTY;
            for p in pts {
                bb.grow(p);
            }
            (pts, bb)
        })
        .collect();

    if tris_a.is_empty() || tris_b.is_empty() {
        return f32::INFINITY;
    }

    let mut best_sq = f32::INFINITY;
    for &(ta, bba) in &tris_a {
        for &(tb, bbb) in &tris_b {
            if aabb_dist_sq(bba, bbb) >= best_sq {
                continue;
            }
            let d2 = tri_tri_dist_sq(ta, tb);
            if d2 < best_sq {
                best_sq = d2;
                if best_sq <= 1e-12 {
                    return 0.0;
                }
            }
        }
    }
    best_sq.sqrt()
}

// ===========================================================================
// 4. Declarative Pipe DSL — Lexer, AST, Parser & Evaluator
// ===========================================================================

/// Result of evaluating a Polymour-Pipe script via [`eval_pipe`].
#[derive(Clone, Debug)]
pub struct PipeEvalResult {
    pub scene: Scene,
    pub unit: String,
    pub parts: Vec<String>,
    pub queries: Vec<String>,
    pub eval_ms: f64,
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(f32),
    Str(String),
    Pipe,
    Eq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Semicolon,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    line: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    line,
                });
                line += 1;
                i += 1;
            }
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'|' => {
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    line,
                });
                i += 1;
            }
            b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Eq,
                    line,
                });
                i += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                });
                i += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                });
                i += 1;
            }
            b'[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                });
                i += 1;
            }
            b']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                });
                i += 1;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                });
                i += 1;
            }
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    line,
                });
                i += 1;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    line,
                });
                i += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    line,
                });
                i += 1;
            }
            b'/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    line,
                });
                i += 1;
            }
            b';' => {
                tokens.push(Token {
                    kind: TokenKind::Semicolon,
                    line,
                });
                i += 1;
            }
            b'"' | b'\'' => {
                let quote = b;
                i += 1;
                let mut s = String::new();
                while i < bytes.len() && bytes[i] != quote {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b't' => s.push('\t'),
                            b'\\' => s.push('\\'),
                            b'"' => s.push('"'),
                            b'\'' => s.push('\''),
                            other => s.push(other as char),
                        }
                    } else {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        s.push(bytes[i] as char);
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(format!("line {line}: unterminated string literal"));
                }
                i += 1; // consume closing quote
                tokens.push(Token {
                    kind: TokenKind::Str(s),
                    line,
                });
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let text = &src[start..i];
                let num: f32 = text
                    .parse()
                    .map_err(|_| format!("line {line}: invalid number '{text}'"))?;
                tokens.push(Token {
                    kind: TokenKind::Number(num),
                    line,
                });
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(src[start..i].to_string()),
                    line,
                });
            }
            other => {
                return Err(format!(
                    "line {line}: unexpected character '{}'",
                    other as char
                ));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(tokens)
}

#[derive(Clone, Debug)]
enum Stmt {
    Units(String),
    Assign { name: String, expr: Expr },
    QuerySection { part: String, z: Expr },
    QueryClearance { part_a: String, part_b: String },
    ExprStmt(Expr),
}

#[derive(Clone, Debug)]
struct CallArgs {
    pos: Vec<Expr>,
    kw: Vec<(String, Expr)>,
}

#[derive(Clone, Debug)]
enum Expr {
    Number(f32),
    Str(String),
    Ident(String),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Call { name: String, args: CallArgs },
    Pipe { lhs: Box<Expr>, op_name: String, args: CallArgs },
    UnaryNeg(Box<Expr>),
    Binary { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Semicolon) {
            self.bump();
        }
    }

    fn skip_inner_newlines(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline) {
            self.bump();
        }
    }

    fn peek_past_newlines(&self) -> &Token {
        let mut idx = self.pos;
        while idx < self.tokens.len() && matches!(self.tokens[idx].kind, TokenKind::Newline) {
            idx += 1;
        }
        &self.tokens[idx.min(self.tokens.len() - 1)]
    }

    fn expect(&mut self, expected: TokenKind, label: &str) -> Result<(), String> {
        let tok = self.peek();
        if tok.kind == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!("line {}: expected {label}, found {:?}", tok.line, tok.kind))
        }
    }

    fn parse_script(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_newlines();
        while self.peek().kind != TokenKind::Eof {
            stmts.push(self.parse_stmt()?);
            self.skip_newlines();
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        // Assignment: `ident = expr`
        if let TokenKind::Ident(name) = &self.peek().kind {
            if self.peek_at(1).kind == TokenKind::Eq {
                let name = name.clone();
                self.bump(); // ident
                self.bump(); // '='
                self.skip_inner_newlines();
                let expr = self.parse_pipe_expr()?;
                return Ok(Stmt::Assign { name, expr });
            }
            // Built-in top-level directives/queries: units(...), section(...), clearance(...)
            if self.peek_at(1).kind == TokenKind::LParen {
                match name.as_str() {
                    "units" => {
                        let line = self.peek().line;
                        self.bump();
                        let args = self.parse_call_args()?;
                        if args.pos.len() != 1 {
                            return Err(format!("line {line}: units() expects 1 string argument"));
                        }
                        if let Expr::Str(u) = &args.pos[0] {
                            return Ok(Stmt::Units(u.clone()));
                        }
                        return Err(format!("line {line}: units() expects a string like \"mm\""));
                    }
                    "section" => {
                        let line = self.peek().line;
                        self.bump();
                        let args = self.parse_call_args()?;
                        if args.pos.len() != 2 {
                            return Err(format!(
                                "line {line}: section(part, z) expects 2 arguments"
                            ));
                        }
                        let part = match &args.pos[0] {
                            Expr::Ident(s) | Expr::Str(s) => s.clone(),
                            _ => {
                                return Err(format!(
                                    "line {line}: section() first argument must be a part name"
                                ))
                            }
                        };
                        return Ok(Stmt::QuerySection {
                            part,
                            z: args.pos[1].clone(),
                        });
                    }
                    "clearance" => {
                        let line = self.peek().line;
                        self.bump();
                        let args = self.parse_call_args()?;
                        if args.pos.len() != 2 {
                            return Err(format!(
                                "line {line}: clearance(part_a, part_b) expects 2 arguments"
                            ));
                        }
                        let part_a = match &args.pos[0] {
                            Expr::Ident(s) | Expr::Str(s) => s.clone(),
                            _ => {
                                return Err(format!(
                                    "line {line}: clearance() expects part names"
                                ))
                            }
                        };
                        let part_b = match &args.pos[1] {
                            Expr::Ident(s) | Expr::Str(s) => s.clone(),
                            _ => {
                                return Err(format!(
                                    "line {line}: clearance() expects part names"
                                ))
                            }
                        };
                        return Ok(Stmt::QueryClearance { part_a, part_b });
                    }
                    _ => {}
                }
            }
        }

        let expr = self.parse_pipe_expr()?;
        Ok(Stmt::ExprStmt(expr))
    }

    fn parse_pipe_expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add_expr()?;
        while self.peek_past_newlines().kind == TokenKind::Pipe {
            self.skip_inner_newlines();
            self.bump(); // '|'
            self.skip_inner_newlines();
            let tok = self.bump();
            let op_name = match tok.kind {
                TokenKind::Ident(s) => s,
                other => {
                    return Err(format!(
                        "line {}: expected pipe operator name after '|', found {:?}",
                        tok.line, other
                    ))
                }
            };
            let args = if self.peek().kind == TokenKind::LParen {
                self.parse_call_args()?
            } else {
                CallArgs {
                    pos: Vec::new(),
                    kw: Vec::new(),
                }
            };
            lhs = Expr::Pipe {
                lhs: Box::new(lhs),
                op_name,
                args,
            };
        }
        Ok(lhs)
    }

    fn parse_add_expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul_expr()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary_expr()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary_expr()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, String> {
        if self.peek().kind == TokenKind::Minus {
            self.bump();
            let inner = self.parse_unary_expr()?;
            return Ok(Expr::UnaryNeg(Box::new(inner)));
        }
        if self.peek().kind == TokenKind::Plus {
            self.bump();
            return self.parse_unary_expr();
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Number(n)),
            TokenKind::Str(s) => Ok(Expr::Str(s)),
            TokenKind::Ident(name) => {
                if self.peek().kind == TokenKind::LParen {
                    let args = self.parse_call_args()?;
                    Ok(Expr::Call { name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            TokenKind::LParen => {
                self.skip_inner_newlines();
                if self.peek().kind == TokenKind::RParen {
                    self.bump();
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.parse_pipe_expr()?;
                self.skip_inner_newlines();
                if self.peek().kind == TokenKind::Comma {
                    let mut elems = vec![first];
                    while self.peek().kind == TokenKind::Comma {
                        self.bump();
                        self.skip_inner_newlines();
                        if self.peek().kind == TokenKind::RParen {
                            break;
                        }
                        elems.push(self.parse_pipe_expr()?);
                        self.skip_inner_newlines();
                    }
                    self.expect(TokenKind::RParen, "')'")?;
                    Ok(Expr::Tuple(elems))
                } else {
                    self.expect(TokenKind::RParen, "')'")?;
                    Ok(first)
                }
            }
            TokenKind::LBracket => {
                self.skip_inner_newlines();
                let mut elems = Vec::new();
                while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof
                {
                    elems.push(self.parse_pipe_expr()?);
                    self.skip_inner_newlines();
                    if self.peek().kind == TokenKind::Comma {
                        self.bump();
                        self.skip_inner_newlines();
                    } else {
                        break;
                    }
                }
                self.expect(TokenKind::RBracket, "']'")?;
                Ok(Expr::List(elems))
            }
            other => Err(format!(
                "line {}: unexpected token {:?} in expression",
                tok.line, other
            )),
        }
    }

    fn parse_call_args(&mut self) -> Result<CallArgs, String> {
        self.expect(TokenKind::LParen, "'('")?;
        self.skip_inner_newlines();
        let mut pos = Vec::new();
        let mut kw = Vec::new();

        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            // Check for keyword argument: `ident = expr`
            if let TokenKind::Ident(k) = &self.peek().kind {
                if self.peek_at(1).kind == TokenKind::Eq {
                    let key = k.clone();
                    self.bump();
                    self.bump();
                    self.skip_inner_newlines();
                    let val = self.parse_pipe_expr()?;
                    kw.push((key, val));
                } else {
                    pos.push(self.parse_pipe_expr()?);
                }
            } else {
                pos.push(self.parse_pipe_expr()?);
            }
            self.skip_inner_newlines();
            if self.peek().kind == TokenKind::Comma {
                self.bump();
                self.skip_inner_newlines();
            } else {
                break;
            }
        }
        self.expect(TokenKind::RParen, "')'")?;
        Ok(CallArgs { pos, kw })
    }
}

#[derive(Clone, Debug)]
struct PartValue {
    mesh: Mesh,
    material: Option<usize>,
}

#[derive(Clone, Debug)]
enum Value {
    Number(f32),
    Str(String),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Part(PartValue),
}

impl Value {
    fn as_f32(&self, ctx: &str) -> Result<f32, String> {
        match self {
            Value::Number(n) => Ok(*n),
            other => Err(format!("{ctx}: expected number, got {other:?}")),
        }
    }

    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Value::Str(s) => Ok(s.as_str()),
            other => Err(format!("{ctx}: expected string, got {other:?}")),
        }
    }

    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Value::Tuple(v) | Value::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_f32(ctx)?,
                v[1].as_f32(ctx)?,
                v[2].as_f32(ctx)?,
            )),
            other => Err(format!("{ctx}: expected 3-tuple (x, y, z), got {other:?}")),
        }
    }

    fn as_part(&self, ctx: &str) -> Result<&PartValue, String> {
        match self {
            Value::Part(p) => Ok(p),
            other => Err(format!("{ctx}: expected mesh/part, got {other:?}")),
        }
    }
}

struct Evaluator {
    scene: Scene,
    unit: String,
    parts: HashMap<String, PartValue>,
    part_order: Vec<String>,
    material_by_name: HashMap<String, usize>,
    queries: Vec<String>,
    anon_counter: usize,
}

impl Evaluator {
    fn new() -> Self {
        Self {
            scene: Scene::new(),
            unit: "m".to_string(),
            parts: HashMap::new(),
            part_order: Vec::new(),
            material_by_name: HashMap::new(),
            queries: Vec::new(),
            anon_counter: 0,
        }
    }

    fn eval_args(&mut self, args: &CallArgs) -> Result<(Vec<Value>, HashMap<String, Value>), String> {
        let mut pos = Vec::with_capacity(args.pos.len());
        for e in &args.pos {
            pos.push(self.eval_expr(e)?);
        }
        let mut kw = HashMap::with_capacity(args.kw.len());
        for (k, e) in &args.kw {
            kw.insert(k.clone(), self.eval_expr(e)?);
        }
        Ok((pos, kw))
    }

    fn get_f32(
        pos: &[Value],
        kw: &HashMap<String, Value>,
        idx: usize,
        name: &str,
        default: Option<f32>,
        ctx: &str,
    ) -> Result<f32, String> {
        if let Some(v) = kw.get(name) {
            return v.as_f32(ctx);
        }
        if let Some(v) = pos.get(idx) {
            return v.as_f32(ctx);
        }
        default.ok_or_else(|| format!("{ctx}: missing required numeric argument '{name}'"))
    }

    fn get_str<'a>(
        pos: &'a [Value],
        kw: &'a HashMap<String, Value>,
        idx: usize,
        name: &str,
        default: Option<&'a str>,
        ctx: &str,
    ) -> Result<&'a str, String> {
        if let Some(v) = kw.get(name) {
            return v.as_str(ctx);
        }
        if let Some(v) = pos.get(idx) {
            return v.as_str(ctx);
        }
        default.ok_or_else(|| format!("{ctx}: missing required string argument '{name}'"))
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value, String> {
        match expr {
            Expr::Number(n) => Ok(Value::Number(*n)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Ident(name) => {
                if let Some(p) = self.parts.get(name) {
                    Ok(Value::Part(p.clone()))
                } else {
                    match name.as_str() {
                        "true" => Ok(Value::Number(1.0)),
                        "false" => Ok(Value::Number(0.0)),
                        "pi" | "PI" => Ok(Value::Number(core::f32::consts::PI)),
                        _ => Err(format!("unknown identifier '{name}'")),
                    }
                }
            }
            Expr::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e)?);
                }
                Ok(Value::Tuple(out))
            }
            Expr::List(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e)?);
                }
                Ok(Value::List(out))
            }
            Expr::UnaryNeg(inner) => {
                let v = self.eval_expr(inner)?;
                Ok(Value::Number(-v.as_f32("unary '-'")?))
            }
            Expr::Binary { op, lhs, rhs } => {
                let a = self.eval_expr(lhs)?.as_f32("binary op")?;
                let b = self.eval_expr(rhs)?.as_f32("binary op")?;
                let res = match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => {
                        if b.abs() <= 1e-12 {
                            return Err("division by zero".to_string());
                        }
                        a / b
                    }
                };
                Ok(Value::Number(res))
            }
            Expr::Call { name, args } => self.eval_primitive(name, args),
            Expr::Pipe { lhs, op_name, args } => {
                let lhs_val = self.eval_expr(lhs)?;
                let part = lhs_val.as_part(op_name)?.clone();
                let next = self.eval_pipe_op(part, op_name, args)?;
                Ok(Value::Part(next))
            }
        }
    }

    fn eval_primitive(&mut self, name: &str, args: &CallArgs) -> Result<Value, String> {
        let (pos, kw) = self.eval_args(args)?;
        let mesh = match name {
            "box" | "cube" => {
                if pos.len() == 1 && kw.is_empty() {
                    let s = pos[0].as_f32("box")?;
                    make_box(s, s, s)
                } else {
                    let w = Self::get_f32(&pos, &kw, 0, "w", None, "box")?;
                    let d = Self::get_f32(&pos, &kw, 1, "d", Some(w), "box")?;
                    let h = Self::get_f32(&pos, &kw, 2, "h", Some(w), "box")?;
                    make_box(w, d, h)
                }
            }
            "cyl" | "cylinder" => {
                let r = Self::get_f32(&pos, &kw, 0, "r", None, name)?;
                let h = Self::get_f32(&pos, &kw, 1, "h", None, name)?;
                let segs = Self::get_f32(&pos, &kw, 2, "segs", Some(24.0), name)?.round() as u32;
                primitives::cylinder(segs.max(3), r.abs().max(1e-5), h.abs().max(1e-5))
            }
            "sphere" => {
                let r = Self::get_f32(&pos, &kw, 0, "r", None, "sphere")?;
                let segs = Self::get_f32(&pos, &kw, 1, "segs", Some(24.0), "sphere")?.round() as u32;
                let rings =
                    Self::get_f32(&pos, &kw, 2, "rings", Some(12.0), "sphere")?.round() as u32;
                primitives::uv_sphere(segs.max(3), rings.max(2), r.abs().max(1e-5))
            }
            "cone" => {
                if pos.len() == 2 && !kw.contains_key("r2") {
                    let r1 = Self::get_f32(&pos, &kw, 0, "r1", None, "cone")?;
                    let h = Self::get_f32(&pos, &kw, 1, "h", None, "cone")?;
                    let segs =
                        Self::get_f32(&pos, &kw, 2, "segs", Some(24.0), "cone")?.round() as u32;
                    primitives::cone(segs.max(3), r1.abs(), 0.0, h.abs().max(1e-5))
                } else {
                    let r1 = Self::get_f32(&pos, &kw, 0, "r1", None, "cone")?;
                    let r2 = Self::get_f32(&pos, &kw, 1, "r2", Some(0.0), "cone")?;
                    let h = Self::get_f32(&pos, &kw, 2, "h", None, "cone")?;
                    let segs =
                        Self::get_f32(&pos, &kw, 3, "segs", Some(24.0), "cone")?.round() as u32;
                    primitives::cone(segs.max(3), r1.abs(), r2.abs(), h.abs().max(1e-5))
                }
            }
            "torus" => {
                let major = Self::get_f32(&pos, &kw, 0, "major", None, "torus")?;
                let minor = Self::get_f32(&pos, &kw, 1, "minor", None, "torus")?;
                let major_segs =
                    Self::get_f32(&pos, &kw, 2, "major_segs", Some(32.0), "torus")?.round() as u32;
                let minor_segs =
                    Self::get_f32(&pos, &kw, 3, "minor_segs", Some(12.0), "torus")?.round() as u32;
                primitives::torus(
                    major_segs.max(3),
                    minor_segs.max(3),
                    major.abs().max(1e-4),
                    minor.abs().max(1e-5),
                )
            }
            "thread" => {
                let r = Self::get_f32(&pos, &kw, 0, "r", None, "thread")?;
                let pitch = Self::get_f32(&pos, &kw, 1, "pitch", None, "thread")?;
                let turns = Self::get_f32(&pos, &kw, 2, "turns", None, "thread")?;
                let depth = Self::get_f32(&pos, &kw, 3, "depth", Some(pitch * 0.5), "thread")?;
                let segs = Self::get_f32(&pos, &kw, 4, "segs", Some(24.0), "thread")?.round() as u32;
                make_thread(r, pitch, turns, depth, segs)
            }
            "text3d" => {
                let text = Self::get_str(&pos, &kw, 0, "text", None, "text3d")?;
                let height = Self::get_f32(&pos, &kw, 1, "height", Some(10.0), "text3d")?;
                let depth = Self::get_f32(&pos, &kw, 2, "depth", Some(2.0), "text3d")?;
                make_text3d(text, height, depth)
            }
            "loft" => {
                let prof_val = pos
                    .first()
                    .or_else(|| kw.get("profiles"))
                    .ok_or_else(|| "loft(): missing profiles list".to_string())?;
                let Value::List(raw_profiles) = prof_val else {
                    return Err("loft(): profiles must be a list of point lists".to_string());
                };
                let mut profiles = Vec::with_capacity(raw_profiles.len());
                for p in raw_profiles {
                    let Value::List(pts) = p else {
                        return Err("loft(): each profile must be a list of 3-tuples".to_string());
                    };
                    let mut ring = Vec::with_capacity(pts.len());
                    for pt in pts {
                        ring.push(pt.as_vec3("loft")?);
                    }
                    profiles.push(ring);
                }
                let closed = Self::get_f32(&pos, &kw, 1, "closed", Some(0.0), "loft")? != 0.0;
                make_loft(&profiles, closed)
            }
            other => return Err(format!("unknown primitive '{other}'")),
        };
        Ok(Value::Part(PartValue {
            mesh,
            material: None,
        }))
    }

    fn eval_pipe_op(
        &mut self,
        mut part: PartValue,
        op_name: &str,
        args: &CallArgs,
    ) -> Result<PartValue, String> {
        // `on(part_name)` accepts a bare identifier referring to a named part.
        if op_name == "on" {
            let target_name = match args.pos.first() {
                Some(Expr::Ident(s)) | Some(Expr::Str(s)) => s.clone(),
                _ => return Err("on(part_name): expected target part name".to_string()),
            };
            let target = self
                .parts
                .get(&target_name)
                .ok_or_else(|| format!("on(): unknown part '{target_name}'"))?;
            let sb = part.mesh.bounds();
            let tb = target.mesh.bounds();
            if !sb.is_empty() && !tb.is_empty() {
                let delta = Vec3::new(
                    tb.center().x - sb.center().x,
                    tb.center().y - sb.center().y,
                    tb.max.z - sb.min.z,
                );
                part.mesh.translate(delta);
            }
            return Ok(part);
        }

        let (pos, kw) = self.eval_args(args)?;

        match op_name {
            "translate" | "move" => {
                let d = if pos.len() == 1 && kw.is_empty() {
                    pos[0].as_vec3(op_name)?
                } else {
                    let x = Self::get_f32(&pos, &kw, 0, "x", Some(0.0), op_name)?;
                    let y = Self::get_f32(&pos, &kw, 1, "y", Some(0.0), op_name)?;
                    let z = Self::get_f32(&pos, &kw, 2, "z", Some(0.0), op_name)?;
                    Vec3::new(x, y, z)
                };
                part.mesh.translate(d);
            }
            "rotate" => {
                let rx = Self::get_f32(&pos, &kw, 0, "rx", Some(0.0), "rotate")?.to_radians();
                let ry = Self::get_f32(&pos, &kw, 1, "ry", Some(0.0), "rotate")?.to_radians();
                let rz = Self::get_f32(&pos, &kw, 2, "rz", Some(0.0), "rotate")?.to_radians();
                let q = Quat::from_euler_xyz(rx, ry, rz);
                part.mesh
                    .transform(&Mat4::from_trs(Vec3::ZERO, q, Vec3::ONE));
            }
            "scale" => {
                let s = if pos.len() == 1 && kw.is_empty() {
                    let u = pos[0].as_f32("scale")?;
                    Vec3::splat(u)
                } else {
                    let sx = Self::get_f32(&pos, &kw, 0, "sx", Some(1.0), "scale")?;
                    let sy = Self::get_f32(&pos, &kw, 1, "sy", Some(sx), "scale")?;
                    let sz = Self::get_f32(&pos, &kw, 2, "sz", Some(sx), "scale")?;
                    Vec3::new(sx, sy, sz)
                };
                part.mesh
                    .transform(&Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, s));
                if s.x * s.y * s.z < 0.0 {
                    part.mesh.flip_normals();
                }
            }
            "bevel" => {
                let width = Self::get_f32(&pos, &kw, 0, "width", None, "bevel")?;
                let sel_str = Self::get_str(&pos, &kw, 1, "sel", Some("all"), "bevel")?;
                let segments =
                    Self::get_f32(&pos, &kw, 2, "segments", Some(1.0), "bevel")?.round() as u32;
                let selector = SemanticSelector::from_name(sel_str)
                    .ok_or_else(|| format!("bevel(): unknown selector '{sel_str}'"))?;
                let edges = select_edges(&part.mesh, selector);
                if !edges.is_empty() && width > 0.0 {
                    ops::bevel_edges(&mut part.mesh, &edges, width, segments.max(1));
                }
            }
            "shell" => {
                let thickness = Self::get_f32(&pos, &kw, 0, "thickness", None, "shell")?;
                let open = Self::get_str(&pos, &kw, 1, "open", Some("top"), "shell")?;
                part.mesh = apply_shell(&part.mesh, thickness, open)?;
            }
            "cut" | "union" | "intersect" => {
                let tool = pos
                    .first()
                    .or_else(|| kw.get("tool"))
                    .ok_or_else(|| format!("{op_name}(): missing tool mesh argument"))?
                    .as_part(op_name)?
                    .mesh
                    .clone();
                let csg_op = match op_name {
                    "cut" => CutterOp::Difference,
                    "union" => CutterOp::Union,
                    _ => CutterOp::Intersect,
                };
                if let Some(at_val) = kw.get("at") {
                    let offsets: Vec<Vec3> = match at_val {
                        Value::List(items) => {
                            let mut pts = Vec::with_capacity(items.len());
                            for it in items {
                                pts.push(it.as_vec3(op_name)?);
                            }
                            pts
                        }
                        Value::Tuple(_) => vec![at_val.as_vec3(op_name)?],
                        other => {
                            return Err(format!(
                                "{op_name}(): 'at' expects a list of 3-tuples, got {other:?}"
                            ))
                        }
                    };
                    let mut acc = part.mesh;
                    for offset in offsets {
                        let mut moved = tool.clone();
                        moved.translate(offset);
                        acc = csg_boolean(&acc, &moved, csg_op);
                    }
                    part.mesh = acc;
                } else {
                    part.mesh = csg_boolean(&part.mesh, &tool, csg_op);
                }
            }
            "align" => {
                let axis = Self::get_str(&pos, &kw, 0, "axis", None, "align")?
                    .to_ascii_lowercase();
                let mode = Self::get_str(&pos, &kw, 1, "mode", None, "align")?
                    .to_ascii_lowercase();
                let val = Self::get_f32(&pos, &kw, 2, "val", Some(0.0), "align")?;
                let b = part.mesh.bounds();
                if !b.is_empty() {
                    let (min_v, ctr_v, max_v) = match axis.as_str() {
                        "x" => (b.min.x, b.center().x, b.max.x),
                        "y" => (b.min.y, b.center().y, b.max.y),
                        "z" => (b.min.z, b.center().z, b.max.z),
                        other => {
                            return Err(format!(
                                "align(): invalid axis '{other}', expected \"x\", \"y\", or \"z\""
                            ))
                        }
                    };
                    let cur = match mode.as_str() {
                        "min" => min_v,
                        "center" | "centre" | "mid" => ctr_v,
                        "max" => max_v,
                        other => {
                            return Err(format!(
                                "align(): invalid mode '{other}', expected \"min\", \"center\", or \"max\""
                            ))
                        }
                    };
                    let shift = val - cur;
                    let delta = match axis.as_str() {
                        "x" => Vec3::new(shift, 0.0, 0.0),
                        "y" => Vec3::new(0.0, shift, 0.0),
                        _ => Vec3::new(0.0, 0.0, shift),
                    };
                    part.mesh.translate(delta);
                }
            }
            "pattern_linear" => {
                let count =
                    (Self::get_f32(&pos, &kw, 0, "count", None, "pattern_linear")?.round() as i32)
                        .max(1) as usize;
                let dx = Self::get_f32(&pos, &kw, 1, "dx", Some(0.0), "pattern_linear")?;
                let dy = Self::get_f32(&pos, &kw, 2, "dy", Some(0.0), "pattern_linear")?;
                let dz = Self::get_f32(&pos, &kw, 3, "dz", Some(0.0), "pattern_linear")?;
                let base = part.mesh;
                let mut combined = Mesh::new();
                for i in 0..count {
                    let mut copy = base.clone();
                    copy.translate(Vec3::new(dx * i as f32, dy * i as f32, dz * i as f32));
                    combined.append(&copy);
                }
                part.mesh = combined;
            }
            "pattern_radial" => {
                let count =
                    (Self::get_f32(&pos, &kw, 0, "count", None, "pattern_radial")?.round() as i32)
                        .max(1) as usize;
                let radius = Self::get_f32(&pos, &kw, 1, "radius", Some(0.0), "pattern_radial")?;
                let base = part.mesh;
                let mut combined = Mesh::new();
                for i in 0..count {
                    let angle = TAU * i as f32 / count as f32;
                    let mut copy = base.clone();
                    copy.translate(Vec3::new(radius, 0.0, 0.0));
                    let rot = Quat::from_axis_angle(Vec3::Z, angle);
                    copy.transform(&Mat4::from_trs(Vec3::ZERO, rot, Vec3::ONE));
                    combined.append(&copy);
                }
                part.mesh = combined;
            }
            "mat" | "material" => {
                let mat_name = Self::get_str(&pos, &kw, 0, "name", Some("Material"), "mat")?;
                let metallic = Self::get_f32(&pos, &kw, 2, "metallic", Some(0.0), "mat")?;
                let roughness = Self::get_f32(&pos, &kw, 3, "roughness", Some(0.5), "mat")?;
                let base_color = if let Some(cval) = kw.get("color").or_else(|| pos.get(1)) {
                    match cval {
                        Value::Tuple(v) | Value::List(v) if v.len() == 3 => [
                            v[0].as_f32("mat color")?,
                            v[1].as_f32("mat color")?,
                            v[2].as_f32("mat color")?,
                            1.0,
                        ],
                        Value::Tuple(v) | Value::List(v) if v.len() == 4 => [
                            v[0].as_f32("mat color")?,
                            v[1].as_f32("mat color")?,
                            v[2].as_f32("mat color")?,
                            v[3].as_f32("mat color")?,
                        ],
                        other => {
                            return Err(format!(
                                "mat(): color must be (r, g, b) or (r, g, b, a), got {other:?}"
                            ))
                        }
                    }
                } else {
                    [0.8, 0.8, 0.8, 1.0]
                };

                let mat_idx = if let Some(&existing) = self.material_by_name.get(mat_name) {
                    let m = &mut self.scene.materials[existing];
                    m.base_color = base_color;
                    m.metallic = metallic.clamp(0.0, 1.0);
                    m.roughness = roughness.clamp(0.0, 1.0);
                    existing
                } else {
                    let mat = Material {
                        name: mat_name.to_string(),
                        base_color,
                        metallic: metallic.clamp(0.0, 1.0),
                        roughness: roughness.clamp(0.0, 1.0),
                        ..Material::default()
                    };
                    let idx = self.scene.add_material(mat);
                    self.material_by_name.insert(mat_name.to_string(), idx);
                    idx
                };
                part.material = Some(mat_idx);
            }
            other => return Err(format!("unknown pipe operator '{other}'")),
        }

        Ok(part)
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Units(u) => {
                let norm = u.trim().to_ascii_lowercase();
                match norm.as_str() {
                    "mm" | "cm" | "m" => self.unit = norm,
                    _ => {
                        return Err(format!(
                            "units(): unsupported unit '{u}', expected \"mm\", \"cm\", or \"m\""
                        ))
                    }
                }
            }
            Stmt::Assign { name, expr } => {
                let val = self.eval_expr(expr)?;
                let part = val.as_part(name)?.clone();
                if !self.parts.contains_key(name) {
                    self.part_order.push(name.clone());
                }
                self.parts.insert(name.clone(), part);
            }
            Stmt::QuerySection { part, z } => {
                let z_val = self.eval_expr(z)?.as_f32("section")?;
                let pv = self
                    .parts
                    .get(part)
                    .ok_or_else(|| format!("section(): unknown part '{part}'"))?;
                let msg = if let Some(s) = mesh_section_z(&pv.mesh, z_val) {
                    format!(
                        "section({part}, z={z_val:.3}): segments={}, x=[{:.3}, {:.3}] (w={:.3}), y=[{:.3}, {:.3}] (d={:.3})",
                        s.segment_count,
                        s.min_x,
                        s.max_x,
                        s.max_x - s.min_x,
                        s.min_y,
                        s.max_y,
                        s.max_y - s.min_y
                    )
                } else {
                    format!("section({part}, z={z_val:.3}): empty")
                };
                self.queries.push(msg);
            }
            Stmt::QueryClearance { part_a, part_b } => {
                let pa = self
                    .parts
                    .get(part_a)
                    .ok_or_else(|| format!("clearance(): unknown part '{part_a}'"))?;
                let pb = self
                    .parts
                    .get(part_b)
                    .ok_or_else(|| format!("clearance(): unknown part '{part_b}'"))?;
                let dist = mesh_clearance(&pa.mesh, &pb.mesh);
                let state = if dist <= 1e-4 { "touching" } else { "clear" };
                self.queries.push(format!(
                    "clearance({part_a}, {part_b}): min_dist={dist:.4} ({state})"
                ));
            }
            Stmt::ExprStmt(expr) => {
                let val = self.eval_expr(expr)?;
                if let Value::Part(part) = val {
                    let name = format!("part_{}", self.anon_counter);
                    self.anon_counter += 1;
                    self.part_order.push(name.clone());
                    self.parts.insert(name, part);
                }
            }
        }
        Ok(())
    }

    fn finalize(mut self, start: Instant) -> PipeEvalResult {
        let mut seen = HashSet::new();
        let mut final_parts = Vec::new();
        for name in &self.part_order {
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(mut pv) = self.parts.remove(name) {
                for f in &mut pv.mesh.faces {
                    f.material = 0;
                }
                let mi = self.scene.add_mesh(name, pv.mesh);
                let mut obj = Object::new(name, ObjectData::Mesh(mi));
                if let Some(mat_idx) = pv.material {
                    obj.materials.push(mat_idx);
                }
                self.scene.add_object(obj);
                final_parts.push(name.clone());
            }
        }
        PipeEvalResult {
            scene: self.scene,
            unit: self.unit,
            parts: final_parts,
            queries: self.queries,
            eval_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

/// Evaluate a declarative `Polymour-Pipe` modeling script into a [`Scene`].
pub fn eval_pipe(script: &str) -> Result<PipeEvalResult, String> {
    let start = Instant::now();
    let tokens = lex(script)?;
    let mut parser = Parser::new(tokens);
    let stmts = parser.parse_script()?;
    let mut eval = Evaluator::new();
    for stmt in &stmts {
        eval.exec_stmt(stmt)?;
    }
    Ok(eval.finalize(start))
}

// ===========================================================================
// 5. LLM Specification & GBNF Grammar
// ===========================================================================

/// Compact (~450-token) Polymour-Pipe DSL reference for AI modeling agents.
pub fn pipe_llm_spec() -> &'static str {
    r#"# Polymour-Pipe Declarative CAD DSL (Z-up, right-handed)

## Structure
- Comments start with `#`.
- Optional unit header: `units("mm")` | `units("cm")` | `units("m")`.
- Assign named parts with `name = expr | op(...) | op(...)`. Multi-line pipes allowed.
- Every primitive is centered at `(0, 0, 0)` along `(X, Y, Z)`.

## Primitives
- `box(w, d, h)` — axis-aligned box
- `cyl(r, h)` / `cylinder(r, h, segs=24)` — Z-aligned cylinder
- `sphere(r)` — UV sphere
- `cone(r1, r2, h)` — frustum/cone along Z
- `torus(major, minor)` — torus around Z
- `thread(r, pitch, turns, depth)` — watertight helical V-thread along Z
- `text3d("TEXT", height, depth)` — 3D extruded 5x7 block text

## Pipe Operators
- `translate(x, y, z)` / `move(x, y, z)`
- `rotate(rx_deg, ry_deg, rz_deg)`
- `scale(sx, sy, sz)` or `scale(s)`
- `bevel(width, sel="top_rim"|"bottom_rim"|"vertical"|"all")`
- `shell(thickness, open="top"|"bottom"|"none")`
- `cut(tool_expr, at=[(x,y,z), ...])` — CSG difference (batched if `at=` given)
- `union(tool_expr, at=[(x,y,z), ...])` — CSG union
- `intersect(tool_expr)` — CSG intersection
- `on(part_name)` — place `min.z` flush onto `part_name.max.z`, centered in XY
- `align(axis, mode, val)` — `axis`: `"x"|"y"|"z"`, `mode`: `"min"|"center"|"max"`
- `pattern_linear(count, dx, dy, dz)` — linear array
- `pattern_radial(count, radius)` — polar array around Z
- `mat("name", color=(r,g,b), metallic=0.0, roughness=0.5)`

## Queries
- `section(part_name, z)` — XY slice bounds at height `z`
- `clearance(part_a, part_b)` — exact minimum surface distance

## Example
```
units("mm")
plate = box(80, 50, 8)
  | mat("steel", color=(0.7, 0.72, 0.75), metallic=0.9, roughness=0.3)
  | cut(cyl(10, 20))
  | cut(cyl(3.2, 20), at=[(-30, -15, 0), (30, -15, 0), (-30, 15, 0), (30, 15, 0)])
boss = cyl(14, 12) | on(plate) | cut(cyl(8, 20))
section(plate, 0)
clearance(plate, boss)
```"#
}

/// Valid GBNF grammar for constrained LLM decoding of Polymour-Pipe scripts.
pub fn pipe_gbnf_grammar() -> &'static str {
    r##"root        ::= ws stmt*
stmt        ::= (units-stmt | query-stmt | assign-stmt | pipe-expr) stmt-sep
units-stmt  ::= "units(" ws unit-str ws ")"
unit-str    ::= "\"mm\"" | "\"cm\"" | "\"m\""
query-stmt  ::= ("section(" ws ident ws "," ws num-expr ws ")")
              | ("clearance(" ws ident ws "," ws ident ws ")")
assign-stmt ::= ident ws "=" ws pipe-expr
pipe-expr   ::= prim-expr (ws "|" ws pipe-op)*
prim-expr   ::= prim-call | ident | "(" ws pipe-expr ws ")"
prim-call   ::= prim-name "(" ws arg-list? ws ")"
prim-name   ::= "box" | "cyl" | "cylinder" | "sphere" | "cone" | "torus" | "thread" | "text3d"
pipe-op     ::= op-name "(" ws arg-list? ws ")"
op-name     ::= "translate" | "move" | "rotate" | "scale" | "bevel" | "shell"
              | "cut" | "union" | "intersect" | "on" | "align"
              | "pattern_linear" | "pattern_radial" | "mat"
arg-list    ::= arg (ws "," ws arg)*
arg         ::= (ident ws "=" ws)? arg-val
arg-val     ::= pipe-expr | num-expr | string | tuple | list
tuple       ::= "(" ws arg-val (ws "," ws arg-val)* ws ")"
list        ::= "[" ws (arg-val (ws "," ws arg-val)*)? ws "]"
num-expr    ::= num-term (ws ("+" | "-") ws num-term)*
num-term    ::= num-atom (ws ("*" | "/") ws num-atom)*
num-atom    ::= "-"? number | "(" ws num-expr ws ")"
ident       ::= [a-zA-Z_] [a-zA-Z0-9_]*
number      ::= [0-9]+ ("." [0-9]+)?
string      ::= "\"" [^"\\\n]* "\""
stmt-sep    ::= ([ \t]* ("#" [^\n]*)? "\n" ws) | (ws ";" ws) | ws
ws          ::= [ \t\r\n]*"##
}

// ===========================================================================
// 6. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flanged_bracket_script_watertight_and_material() {
        let script = r#"
# Flanged mounting bracket
units("mm")
bracket = box(80, 50, 8)
  | mat("steel", color=(0.7, 0.72, 0.75), metallic=0.9, roughness=0.3)
  | cut(cyl(12, 20, 16))
  | cut(cyl(3.2, 20, 12), at=[(-30, -15, 0), (30, -15, 0), (-30, 15, 0), (30, 15, 0)])
section(bracket, 0)
"#;
        let res = eval_pipe(script).expect("flanged bracket script should evaluate");
        assert_eq!(res.unit, "mm");
        assert_eq!(res.parts, vec!["bracket"]);
        assert_eq!(res.scene.objects.len(), 1);
        assert_eq!(res.scene.materials.len(), 1);

        let mat = &res.scene.materials[0];
        assert_eq!(mat.name, "steel");
        assert!((mat.metallic - 0.9).abs() < 1e-5);
        assert!((mat.roughness - 0.3).abs() < 1e-5);
        assert!((mat.base_color[0] - 0.7).abs() < 1e-5);

        let obj = &res.scene.objects[0];
        assert_eq!(obj.materials, vec![0]);

        let mesh = &res.scene.meshes[0];
        mesh.validate().expect("bracket mesh valid");
        let vol = mesh.volume();
        // Solid box = 80*50*8 = 32000; center hole ~ pi*144*8 = 3619; 4 bolt holes ~ 4*pi*10.24*8 = 1029.
        // Expected volume ~ 27350.
        assert!(vol > 25000.0 && vol < 29000.0, "unexpected bracket volume: {vol}");

        let b = mesh.bounds();
        assert!((b.size().x - 80.0).abs() < 1e-2);
        assert!((b.size().y - 50.0).abs() < 1e-2);
        assert!((b.size().z - 8.0).abs() < 1e-2);

        assert_eq!(res.queries.len(), 1);
        assert!(res.queries[0].contains("section(bracket"));
        assert!(res.queries[0].contains("w=80.000"));
    }

    #[test]
    fn relational_on_and_align_and_clearance() {
        let script = r#"
units("mm")
base = box(40, 40, 10) | translate(5, -3, 0)
boss = cyl(8, 12, 16) | on(base) | align("x", "min", 0.0)
spacer = box(6, 6, 6) | translate(100, 0, 0)
clearance(base, boss)
clearance(base, spacer)
"#;
        let res = eval_pipe(script).expect("relational placement script");
        assert_eq!(res.parts, vec!["base", "boss", "spacer"]);

        let base_mesh = &res.scene.meshes[0];
        let boss_mesh = &res.scene.meshes[1];
        let base_b = base_mesh.bounds();
        let boss_b = boss_mesh.bounds();

        // `on(base)` placed boss.min.z flush on base.max.z (= 5.0), and centered in Y (= -3.0).
        assert!(
            (boss_b.min.z - base_b.max.z).abs() < 1e-4,
            "boss min.z {} != base max.z {}",
            boss_b.min.z,
            base_b.max.z
        );
        assert!(
            (boss_b.center().y - base_b.center().y).abs() < 1e-4,
            "boss center.y {} != base center.y {}",
            boss_b.center().y,
            base_b.center().y
        );
        // `align("x", "min", 0.0)` placed boss.min.x at 0.0.
        assert!(
            boss_b.min.x.abs() < 1e-4,
            "boss min.x {} != 0.0",
            boss_b.min.x
        );

        // Clearance queries: base & boss touch (dist ~ 0), base & spacer separated.
        assert_eq!(res.queries.len(), 2);
        assert!(res.queries[0].contains("touching"), "{}", res.queries[0]);
        assert!(res.queries[1].contains("clear"), "{}", res.queries[1]);
        let d = mesh_clearance(base_mesh, &res.scene.meshes[2]);
        // base.max.x = 25, spacer.min.x = 97 => distance = 72.
        assert!((d - 72.0).abs() < 1e-2, "expected clearance ~72, got {d}");
    }

    #[test]
    fn patterns_linear_and_radial() {
        let script = r#"
row = box(2, 2, 2) | pattern_linear(4, 5, 0, 0)
ring = box(2, 2, 2) | pattern_radial(6, 10)
"#;
        let res = eval_pipe(script).expect("pattern script");
        let row = &res.scene.meshes[0];
        let ring = &res.scene.meshes[1];

        row.validate().unwrap();
        assert_eq!(row.face_count(), 6 * 4);
        let rb = row.bounds();
        // 4 boxes of width 2 spaced by 5: x from -1 to 15 + 1 = 16 => size 17.
        assert!((rb.min.x - (-1.0)).abs() < 1e-4);
        assert!((rb.max.x - 16.0).abs() < 1e-4);

        ring.validate().unwrap();
        assert_eq!(ring.face_count(), 6 * 6);
        let ring_b = ring.bounds();
        // Radial centers at radius 10 with box half-width 1 => x spans [-11, 11].
        assert!((ring_b.max.x - 11.0).abs() < 1e-3);
        assert!((ring_b.min.x - (-11.0)).abs() < 1e-3);
    }

    #[test]
    fn cad_primitives_thread_loft_text3d_are_watertight() {
        // 1. Thread
        let th = make_thread(5.0, 2.0, 4.0, 0.8, 24);
        th.validate().expect("thread valid");
        assert!(th.half_edges().is_closed_manifold(), "thread must be closed manifold");
        assert!(th.volume() > 0.0, "thread volume must be positive");
        assert_eq!(th.euler_characteristic(), 2);
        let tb = th.bounds();
        assert!((tb.size().z - 8.0).abs() < 1e-3);

        // 2. Loft (square to smaller rotated square to circle-ish octagon)
        let sq_bot = vec![
            Vec3::new(-4.0, -4.0, 0.0),
            Vec3::new(4.0, -4.0, 0.0),
            Vec3::new(4.0, 4.0, 0.0),
            Vec3::new(-4.0, 4.0, 0.0),
        ];
        let sq_mid = vec![
            Vec3::new(-2.5, -2.5, 5.0),
            Vec3::new(2.5, -2.5, 5.0),
            Vec3::new(2.5, 2.5, 5.0),
            Vec3::new(-2.5, 2.5, 5.0),
        ];
        let sq_top = vec![
            Vec3::new(-3.5, -3.5, 10.0),
            Vec3::new(3.5, -3.5, 10.0),
            Vec3::new(3.5, 3.5, 10.0),
            Vec3::new(-3.5, 3.5, 10.0),
        ];
        let loft = make_loft(&[sq_bot, sq_mid, sq_top], false);
        loft.validate().expect("loft valid");
        assert!(loft.half_edges().is_closed_manifold(), "loft must be closed manifold");
        assert!(loft.volume() > 0.0, "loft volume positive");
        assert_eq!(loft.euler_characteristic(), 2);

        // 3. Text3D (includes characters with diagonal pixels like X, K, 2, 7)
        let txt = make_text3d("CAD-X7", 7.0, 2.0);
        txt.validate().expect("text3d valid");
        assert!(txt.half_edges().is_closed_manifold(), "text3d must be closed manifold");
        assert!(txt.volume() > 0.0, "text3d volume positive");
        let txt_b = txt.bounds();
        assert!((txt_b.size().y - 7.0).abs() < 1e-3);
        assert!((txt_b.size().z - 2.0).abs() < 1e-3);
    }

    #[test]
    fn semantic_selectors_and_bevel_and_shell() {
        let bx = make_box(20.0, 10.0, 6.0);

        // Face selectors
        let top_f = select_faces(&bx, SemanticSelector::Top);
        let bot_f = select_faces(&bx, SemanticSelector::Bottom);
        let side_f = select_faces(&bx, SemanticSelector::Sides);
        assert_eq!(top_f.len(), 1);
        assert_eq!(bot_f.len(), 1);
        assert_eq!(side_f.len(), 4);

        // Edge selectors
        let top_rim = select_edges(&bx, SemanticSelector::TopRim);
        let bot_rim = select_edges(&bx, SemanticSelector::BottomRim);
        let vert = select_edges(&bx, SemanticSelector::Vertical);
        let all = select_edges(&bx, SemanticSelector::All);
        assert_eq!(top_rim.len(), 4);
        assert_eq!(bot_rim.len(), 4);
        assert_eq!(vert.len(), 4);
        assert_eq!(all.len(), 12);

        // DSL bevel + shell
        let script = r#"
chamfered = box(20, 20, 10) | bevel(1.5, sel="top_rim")
cup = box(20, 20, 12) | shell(2.0, open="top")
bolt = thread(4, 1.5, 3, 0.5)
label = text3d("OK", 7, 2)
"#;
        let res = eval_pipe(script).expect("bevel + shell + primitives script");
        let chamfered = &res.scene.meshes[0];
        chamfered.validate().unwrap();
        assert!(chamfered.half_edges().is_closed_manifold());
        assert!(chamfered.face_count() > 6, "bevel should add chamfer faces");
        assert!(chamfered.volume() < 20.0 * 20.0 * 10.0);

        let cup = &res.scene.meshes[1];
        cup.validate().unwrap();
        let cup_vol = cup.volume();
        // Outer box = 20*20*12 = 4800; inner cavity = 16*16*10 = 2560 => shell ~ 2240.
        assert!(
            (cup_vol - 2240.0).abs() < 50.0,
            "expected hollow cup volume ~2240, got {cup_vol}"
        );

        let bolt = &res.scene.meshes[2];
        bolt.validate().unwrap();
        assert!(bolt.half_edges().is_closed_manifold());

        let label = &res.scene.meshes[3];
        label.validate().unwrap();
        assert!(label.half_edges().is_closed_manifold());
    }

    #[test]
    fn llm_spec_and_gbnf_grammar_sanity() {
        let spec = pipe_llm_spec();
        assert!(spec.contains("Polymour-Pipe"));
        assert!(spec.contains("top_rim"));
        assert!(spec.contains("pattern_radial"));
        assert!(spec.contains("clearance"));
        // Compact ~450 tokens (< 2600 chars)
        assert!(spec.len() < 2600, "spec too long: {} bytes", spec.len());

        let gbnf = pipe_gbnf_grammar();
        assert!(gbnf.contains("root"));
        assert!(gbnf.contains("::="));
        assert!(gbnf.contains("pipe-expr"));
        assert!(gbnf.contains("pattern_linear"));
        assert!(gbnf.contains("text3d"));
        assert!(gbnf.contains("thread"));
        // Every non-empty line in GBNF either defines a rule with `::=` or continues with `|`.
        for line in gbnf.lines().map(str::trim).filter(|l| !l.is_empty()) {
            assert!(
                line.contains("::=") || line.starts_with('|'),
                "invalid GBNF line: {line}"
            );
        }
    }

    #[test]
    fn extra_primitives_booleans_transforms_and_errors() {
        let script = r#"
units("cm")
s = sphere(3) | scale(1.5)
c = cone(4, 1, 8) | rotate(0, 0, 45)
t = torus(6, 1.5) | move(0, 0, 10)
u = box(10, 10, 10) | union(box(10, 10, 10), at=[(5, 0, 0)])
i = box(10, 10, 10) | intersect(box(10, 10, 10) | translate(5, 0, 0))
hollow = box(10, 10, 10) | shell(1.5, open="none")
"#;
        let res = eval_pipe(script).expect("extra primitives & ops");
        assert_eq!(res.unit, "cm");
        assert_eq!(res.parts.len(), 6);

        // Union of two overlapping 10x10x10 cubes shifted by 5 -> 15x10x10 = 1500
        let u_vol = res.scene.meshes[3].volume();
        assert!((u_vol - 1500.0).abs() < 20.0, "union vol: {u_vol}");

        // Intersection -> 5x10x10 = 500
        let i_vol = res.scene.meshes[4].volume();
        assert!((i_vol - 500.0).abs() < 20.0, "intersect vol: {i_vol}");

        // Closed shell: outer 10^3 = 1000, inner 7^3 = 343 => 657
        let h_vol = res.scene.meshes[5].volume();
        assert!((h_vol - 657.0).abs() < 20.0, "closed shell vol: {h_vol}");

        // OuterRim selector on cylinder
        let cyl = primitives::cylinder(16, 5.0, 10.0);
        assert!(!select_edges(&cyl, SemanticSelector::OuterRim).is_empty());
        assert_eq!(select_faces(&cyl, SemanticSelector::OuterRim).len(), 16);

        // Error handling
        assert!(eval_pipe("units(\"furlongs\")").is_err());
        assert!(eval_pipe("a = unknown_prim(1)").is_err());
        assert!(eval_pipe("a = box(1, 1, 1) | unknown_op()").is_err());
    }
}

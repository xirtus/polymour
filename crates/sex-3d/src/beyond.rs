// SPDX-License-Identifier: GPL-3.0-only
//! Next-Gen "Beyond Blender" differentiators for Polymour (`sex-3d`):
//!
//! 1. **Git-Native Structural 3D Diff & 3-Way Scene Merge**
//!    ([`SceneDiff`], [`ObjectDiff`], [`MergeConflict`], [`MergeResult`], [`diff_scenes`], [`merge_scenes_3way`])
//! 2. **Real-Time Topology & Game/3D-Print Readiness Linter**
//!    ([`TopologyIssue`], [`TopologyAudit`], [`audit_mesh`], [`auto_fix_mesh`])
//! 3. **Parametric Modeling History DAG**
//!    ([`ParamOp`], [`ParamNode`], [`ParametricHistory`])
//! 4. **Adaptive Micro-Mesh / Nanite-Style Cluster LOD Hierarchy**
//!    ([`MeshCluster`], [`ClusterLodDag`], [`build_cluster_dag`], [`select_lod_clusters`])

use crate::math::{Aabb, Mat4, Quat, Vec3};
use crate::mesh::{edge_key, Face, Mesh};
use crate::modifiers::Modifier;
use crate::primitives;
use crate::scene::{Material, Object, ObjectData, Scene, Transform};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

// ===========================================================================
// 1. Git-Native Structural 3D Diff & 3-Way Scene Merge
// ===========================================================================

const DIFF_EPS: f32 = 1e-5;

/// Semantic difference between two object transforms.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformDelta {
    pub location_delta: Vec3,
    /// Geodesic angle between the two orientations, in radians.
    pub rotation_angle_rad: f32,
    pub scale_delta: Vec3,
}

/// Semantic difference between two polygon meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshDelta {
    pub vertex_count_delta: isize,
    pub face_count_delta: isize,
    pub aabb_min_delta: Vec3,
    pub aabb_max_delta: Vec3,
    /// Root-mean-square displacement across matching vertex indices.
    pub vertex_rms_displacement: f32,
}

/// Per-object semantic diff between two scenes.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectDiff {
    pub name: String,
    pub transform: Option<TransformDelta>,
    pub material_changed: bool,
    pub materials_before: Vec<String>,
    pub materials_after: Vec<String>,
    pub mesh: Option<MeshDelta>,
    pub visibility_changed: bool,
}

/// Structural diff between two [`Scene`] snapshots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneDiff {
    pub added_objects: Vec<String>,
    pub removed_objects: Vec<String>,
    pub modified_objects: Vec<ObjectDiff>,
}

impl SceneDiff {
    pub fn is_empty(&self) -> bool {
        self.added_objects.is_empty()
            && self.removed_objects.is_empty()
            && self.modified_objects.is_empty()
    }
}

/// Deterministic resolution policy when both branches edit the same aspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictResolution {
    KeepOurs,
    KeepTheirs,
}

/// Which aspect of an object conflicted during a 3-way merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictKind {
    Transform,
    Mesh,
    Material,
    Visibility,
    AddAdd,
    ModifyDelete,
}

/// Recorded conflict from [`merge_scenes_3way`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeConflict {
    pub object_name: String,
    pub kind: ConflictKind,
    pub description: String,
    pub resolved_with: ConflictResolution,
}

/// Output of a 3-way structural scene merge.
#[derive(Clone, Debug)]
pub struct MergeResult {
    pub scene: Scene,
    pub conflicts: Vec<MergeConflict>,
    pub merged_from_ours: Vec<String>,
    pub merged_from_theirs: Vec<String>,
}

impl MergeResult {
    pub fn is_clean(&self) -> bool {
        self.conflicts.is_empty()
    }
}

fn quat_angle_rad(a: Quat, b: Quat) -> f32 {
    let dot = a.normalize().dot(b.normalize()).abs().clamp(0.0, 1.0);
    2.0 * dot.acos()
}

fn diff_transform(a: &Transform, b: &Transform) -> Option<TransformDelta> {
    let loc_d = b.location - a.location;
    let rot_a = quat_angle_rad(a.rotation, b.rotation);
    let scl_d = b.scale - a.scale;
    if loc_d.length() > DIFF_EPS || rot_a > DIFF_EPS || scl_d.length() > DIFF_EPS {
        Some(TransformDelta {
            location_delta: loc_d,
            rotation_angle_rad: rot_a,
            scale_delta: scl_d,
        })
    } else {
        None
    }
}

fn object_mesh<'a>(scene: &'a Scene, obj: &Object) -> Option<&'a Mesh> {
    match obj.data {
        ObjectData::Mesh(mi) => scene.meshes.get(mi),
        _ => None,
    }
}

fn object_material_names(scene: &Scene, obj: &Object) -> Vec<String> {
    obj.materials
        .iter()
        .filter_map(|&mi| scene.materials.get(mi).map(|m| m.name.clone()))
        .collect()
}

fn material_approx_eq(a: &Material, b: &Material) -> bool {
    a.name == b.name
        && (0..4).all(|i| (a.base_color[i] - b.base_color[i]).abs() <= DIFF_EPS)
        && (a.metallic - b.metallic).abs() <= DIFF_EPS
        && (a.roughness - b.roughness).abs() <= DIFF_EPS
        && (a.transmission - b.transmission).abs() <= DIFF_EPS
        && (a.emission_strength - b.emission_strength).abs() <= DIFF_EPS
        && a.emission.approx_eq(b.emission, DIFF_EPS)
        && a.double_sided == b.double_sided
}

fn materials_differ(sa: &Scene, oa: &Object, sb: &Scene, ob: &Object) -> bool {
    if oa.materials.len() != ob.materials.len() {
        return true;
    }
    for (&ia, &ib) in oa.materials.iter().zip(&ob.materials) {
        match (sa.materials.get(ia), sb.materials.get(ib)) {
            (Some(ma), Some(mb)) => {
                if !material_approx_eq(ma, mb) {
                    return true;
                }
            }
            (None, None) => {}
            _ => return true,
        }
    }
    false
}

fn aabb_or_zero(m: &Mesh) -> (Vec3, Vec3) {
    let b = m.bounds();
    if b.is_empty() {
        (Vec3::ZERO, Vec3::ZERO)
    } else {
        (b.min, b.max)
    }
}

fn diff_mesh(a: &Mesh, b: &Mesh) -> Option<MeshDelta> {
    let v_delta = b.positions.len() as isize - a.positions.len() as isize;
    let f_delta = b.faces.len() as isize - a.faces.len() as isize;
    let (amin, amax) = aabb_or_zero(a);
    let (bmin, bmax) = aabb_or_zero(b);
    let aabb_min_delta = bmin - amin;
    let aabb_max_delta = bmax - amax;

    let shared = a.positions.len().min(b.positions.len());
    let mut sum_sq = 0.0f64;
    for i in 0..shared {
        let d = b.positions[i] - a.positions[i];
        sum_sq += d.length_squared() as f64;
    }
    let rms = if shared > 0 {
        (sum_sq / shared as f64).sqrt() as f32
    } else {
        0.0
    };

    let faces_changed = a.faces.len() != b.faces.len()
        || a.faces
            .iter()
            .zip(&b.faces)
            .any(|(fa, fb)| fa.verts != fb.verts || fa.material != fb.material);

    if v_delta != 0
        || f_delta != 0
        || rms > DIFF_EPS
        || aabb_min_delta.length() > DIFF_EPS
        || aabb_max_delta.length() > DIFF_EPS
        || faces_changed
    {
        Some(MeshDelta {
            vertex_count_delta: v_delta,
            face_count_delta: f_delta,
            aabb_min_delta,
            aabb_max_delta,
            vertex_rms_displacement: rms,
        })
    } else {
        None
    }
}

fn diff_object_pair(sa: &Scene, oa: &Object, sb: &Scene, ob: &Object) -> Option<ObjectDiff> {
    let transform = diff_transform(&oa.transform, &ob.transform);
    let material_changed = materials_differ(sa, oa, sb, ob);
    let mesh = match (object_mesh(sa, oa), object_mesh(sb, ob)) {
        (Some(ma), Some(mb)) => diff_mesh(ma, mb),
        (None, Some(mb)) => Some(MeshDelta {
            vertex_count_delta: mb.positions.len() as isize,
            face_count_delta: mb.faces.len() as isize,
            aabb_min_delta: aabb_or_zero(mb).0,
            aabb_max_delta: aabb_or_zero(mb).1,
            vertex_rms_displacement: 0.0,
        }),
        (Some(ma), None) => Some(MeshDelta {
            vertex_count_delta: -(ma.positions.len() as isize),
            face_count_delta: -(ma.faces.len() as isize),
            aabb_min_delta: -aabb_or_zero(ma).0,
            aabb_max_delta: -aabb_or_zero(ma).1,
            vertex_rms_displacement: 0.0,
        }),
        (None, None) => None,
    };
    let visibility_changed = oa.visible != ob.visible;

    if transform.is_some() || material_changed || mesh.is_some() || visibility_changed {
        Some(ObjectDiff {
            name: oa.name.clone(),
            transform,
            material_changed,
            materials_before: object_material_names(sa, oa),
            materials_after: object_material_names(sb, ob),
            mesh,
            visibility_changed,
        })
    } else {
        None
    }
}

/// Semantically compare two [`Scene`] snapshots by object name.
pub fn diff_scenes(a: &Scene, b: &Scene) -> SceneDiff {
    let map_a: BTreeMap<&str, &Object> = a.objects.iter().map(|o| (o.name.as_str(), o)).collect();
    let map_b: BTreeMap<&str, &Object> = b.objects.iter().map(|o| (o.name.as_str(), o)).collect();

    let mut diff = SceneDiff::default();
    for (&name, &ob) in &map_b {
        if !map_a.contains_key(name) {
            diff.added_objects.push(ob.name.clone());
        }
    }
    for (&name, &oa) in &map_a {
        match map_b.get(name) {
            None => diff.removed_objects.push(oa.name.clone()),
            Some(&ob) => {
                if let Some(od) = diff_object_pair(a, oa, b, ob) {
                    diff.modified_objects.push(od);
                }
            }
        }
    }
    diff
}

fn clone_materials_for_object(src: &Scene, obj: &Object, dst: &mut Scene) -> Vec<usize> {
    let mut slots = Vec::with_capacity(obj.materials.len());
    for &mi in &obj.materials {
        if let Some(mat) = src.materials.get(mi) {
            if let Some(existing) = dst.materials.iter().position(|m| material_approx_eq(m, mat)) {
                slots.push(existing);
            } else {
                let idx = dst.add_material(mat.clone());
                slots.push(idx);
            }
        }
    }
    slots
}

fn insert_object_from_scene(src: &Scene, obj: &Object, dst: &mut Scene) {
    let mut cloned = obj.clone();
    cloned.parent = None;
    cloned.collection = 0;
    cloned.materials = clone_materials_for_object(src, obj, dst);
    if let ObjectData::Mesh(mi) = obj.data {
        if let Some(mesh) = src.meshes.get(mi) {
            let new_mi = dst.add_mesh(&obj.name, mesh.clone());
            cloned.data = ObjectData::Mesh(new_mi);
        }
    }
    dst.objects.push(cloned);
}

/// 3-way structural scene merge with default [`ConflictResolution::KeepOurs`] policy.
pub fn merge_scenes_3way(base: &Scene, ours: &Scene, theirs: &Scene) -> MergeResult {
    merge_scenes_3way_with_policy(base, ours, theirs, ConflictResolution::KeepOurs)
}

/// 3-way structural scene merge with explicit conflict resolution policy.
pub fn merge_scenes_3way_with_policy(
    base: &Scene,
    ours: &Scene,
    theirs: &Scene,
    policy: ConflictResolution,
) -> MergeResult {
    let map_base: BTreeMap<&str, &Object> =
        base.objects.iter().map(|o| (o.name.as_str(), o)).collect();
    let map_ours: BTreeMap<&str, &Object> =
        ours.objects.iter().map(|o| (o.name.as_str(), o)).collect();
    let map_theirs: BTreeMap<&str, &Object> = theirs
        .objects
        .iter()
        .map(|o| (o.name.as_str(), o))
        .collect();

    let mut all_names: BTreeSet<&str> = BTreeSet::new();
    all_names.extend(map_base.keys().copied());
    all_names.extend(map_ours.keys().copied());
    all_names.extend(map_theirs.keys().copied());

    let mut out = Scene::new();
    out.name = ours.name.clone();
    out.frame_start = ours.frame_start;
    out.frame_end = ours.frame_end;
    out.frame_current = ours.frame_current;
    out.fps = ours.fps;

    let mut conflicts = Vec::new();
    let mut merged_from_ours = Vec::new();
    let mut merged_from_theirs = Vec::new();

    for name in all_names {
        match (map_base.get(name), map_ours.get(name), map_theirs.get(name)) {
            // Present in all three: aspect-by-aspect 3-way merge.
            (Some(&ob), Some(&oo), Some(&ot)) => {
                let mut merged = ob.clone();
                merged.parent = None;
                merged.collection = 0;
                let mut took_ours = false;
                let mut took_theirs = false;

                // 1. Transform
                let t_ours = diff_transform(&ob.transform, &oo.transform).is_some();
                let t_theirs = diff_transform(&ob.transform, &ot.transform).is_some();
                let t_same = diff_transform(&oo.transform, &ot.transform).is_none();
                match (t_ours, t_theirs) {
                    (false, false) => {}
                    (true, false) => {
                        merged.transform = oo.transform;
                        took_ours = true;
                    }
                    (false, true) => {
                        merged.transform = ot.transform;
                        took_theirs = true;
                    }
                    (true, true) if t_same => {
                        merged.transform = oo.transform;
                        took_ours = true;
                    }
                    (true, true) => {
                        conflicts.push(MergeConflict {
                            object_name: name.to_string(),
                            kind: ConflictKind::Transform,
                            description: format!("Both branches modified transform of '{name}'"),
                            resolved_with: policy,
                        });
                        match policy {
                            ConflictResolution::KeepOurs => {
                                merged.transform = oo.transform;
                                took_ours = true;
                            }
                            ConflictResolution::KeepTheirs => {
                                merged.transform = ot.transform;
                                took_theirs = true;
                            }
                        }
                    }
                }

                // 2. Visibility
                let v_ours = ob.visible != oo.visible;
                let v_theirs = ob.visible != ot.visible;
                match (v_ours, v_theirs) {
                    (false, false) => {}
                    (true, false) => {
                        merged.visible = oo.visible;
                        took_ours = true;
                    }
                    (false, true) => {
                        merged.visible = ot.visible;
                        took_theirs = true;
                    }
                    (true, true) if oo.visible == ot.visible => {
                        merged.visible = oo.visible;
                        took_ours = true;
                    }
                    (true, true) => {
                        conflicts.push(MergeConflict {
                            object_name: name.to_string(),
                            kind: ConflictKind::Visibility,
                            description: format!("Both branches modified visibility of '{name}'"),
                            resolved_with: policy,
                        });
                        merged.visible = match policy {
                            ConflictResolution::KeepOurs => {
                                took_ours = true;
                                oo.visible
                            }
                            ConflictResolution::KeepTheirs => {
                                took_theirs = true;
                                ot.visible
                            }
                        };
                    }
                }

                // 3. Materials
                let m_ours = materials_differ(base, ob, ours, oo);
                let m_theirs = materials_differ(base, ob, theirs, ot);
                let m_same = !materials_differ(ours, oo, theirs, ot);
                let mat_src: (&Scene, &Object) = match (m_ours, m_theirs) {
                    (false, false) => (base, ob),
                    (true, false) => {
                        took_ours = true;
                        (ours, oo)
                    }
                    (false, true) => {
                        took_theirs = true;
                        (theirs, ot)
                    }
                    (true, true) if m_same => {
                        took_ours = true;
                        (ours, oo)
                    }
                    (true, true) => {
                        conflicts.push(MergeConflict {
                            object_name: name.to_string(),
                            kind: ConflictKind::Material,
                            description: format!("Both branches modified materials of '{name}'"),
                            resolved_with: policy,
                        });
                        match policy {
                            ConflictResolution::KeepOurs => {
                                took_ours = true;
                                (ours, oo)
                            }
                            ConflictResolution::KeepTheirs => {
                                took_theirs = true;
                                (theirs, ot)
                            }
                        }
                    }
                };
                merged.materials = clone_materials_for_object(mat_src.0, mat_src.1, &mut out);

                // 4. Mesh geometry
                let (mb, mo, mt) = (
                    object_mesh(base, ob),
                    object_mesh(ours, oo),
                    object_mesh(theirs, ot),
                );
                if let (Some(mb), Some(mo), Some(mt)) = (mb, mo, mt) {
                    let g_ours = diff_mesh(mb, mo).is_some();
                    let g_theirs = diff_mesh(mb, mt).is_some();
                    let g_same = diff_mesh(mo, mt).is_none();
                    let chosen_mesh = match (g_ours, g_theirs) {
                        (false, false) => mb,
                        (true, false) => {
                            took_ours = true;
                            mo
                        }
                        (false, true) => {
                            took_theirs = true;
                            mt
                        }
                        (true, true) if g_same => {
                            took_ours = true;
                            mo
                        }
                        (true, true) => {
                            conflicts.push(MergeConflict {
                                object_name: name.to_string(),
                                kind: ConflictKind::Mesh,
                                description: format!(
                                    "Both branches modified mesh geometry of '{name}'"
                                ),
                                resolved_with: policy,
                            });
                            match policy {
                                ConflictResolution::KeepOurs => {
                                    took_ours = true;
                                    mo
                                }
                                ConflictResolution::KeepTheirs => {
                                    took_theirs = true;
                                    mt
                                }
                            }
                        }
                    };
                    let new_mi = out.add_mesh(name, chosen_mesh.clone());
                    merged.data = ObjectData::Mesh(new_mi);
                } else if let ObjectData::Mesh(mi) = ob.data {
                    if let Some(m) = base.meshes.get(mi) {
                        let new_mi = out.add_mesh(name, m.clone());
                        merged.data = ObjectData::Mesh(new_mi);
                    }
                }

                out.objects.push(merged);
                if took_ours {
                    merged_from_ours.push(name.to_string());
                }
                if took_theirs {
                    merged_from_theirs.push(name.to_string());
                }
            }

            // Deleted in both -> omit.
            (Some(_), None, None) => {}

            // Deleted in ours, present in theirs.
            (Some(&ob), None, Some(&ot)) => {
                if diff_object_pair(base, ob, theirs, ot).is_some() {
                    conflicts.push(MergeConflict {
                        object_name: name.to_string(),
                        kind: ConflictKind::ModifyDelete,
                        description: format!(
                            "'{name}' was deleted in ours but modified in theirs"
                        ),
                        resolved_with: policy,
                    });
                    if policy == ConflictResolution::KeepTheirs {
                        insert_object_from_scene(theirs, ot, &mut out);
                        merged_from_theirs.push(name.to_string());
                    }
                }
            }

            // Deleted in theirs, present in ours.
            (Some(&ob), Some(&oo), None) => {
                if diff_object_pair(base, ob, ours, oo).is_some() {
                    conflicts.push(MergeConflict {
                        object_name: name.to_string(),
                        kind: ConflictKind::ModifyDelete,
                        description: format!(
                            "'{name}' was modified in ours but deleted in theirs"
                        ),
                        resolved_with: policy,
                    });
                    if policy == ConflictResolution::KeepOurs {
                        insert_object_from_scene(ours, oo, &mut out);
                        merged_from_ours.push(name.to_string());
                    }
                }
            }

            // Added only in ours.
            (None, Some(&oo), None) => {
                insert_object_from_scene(ours, oo, &mut out);
                merged_from_ours.push(name.to_string());
            }

            // Added only in theirs.
            (None, None, Some(&ot)) => {
                insert_object_from_scene(theirs, ot, &mut out);
                merged_from_theirs.push(name.to_string());
            }

            // Added in both branches.
            (None, Some(&oo), Some(&ot)) => {
                if diff_object_pair(ours, oo, theirs, ot).is_none() {
                    insert_object_from_scene(ours, oo, &mut out);
                    merged_from_ours.push(name.to_string());
                } else {
                    conflicts.push(MergeConflict {
                        object_name: name.to_string(),
                        kind: ConflictKind::AddAdd,
                        description: format!(
                            "Both branches added different objects named '{name}'"
                        ),
                        resolved_with: policy,
                    });
                    match policy {
                        ConflictResolution::KeepOurs => {
                            insert_object_from_scene(ours, oo, &mut out);
                            merged_from_ours.push(name.to_string());
                        }
                        ConflictResolution::KeepTheirs => {
                            insert_object_from_scene(theirs, ot, &mut out);
                            merged_from_theirs.push(name.to_string());
                        }
                    }
                }
            }

            (None, None, None) => {}
        }
    }

    MergeResult {
        scene: out,
        conflicts,
        merged_from_ours,
        merged_from_theirs,
    }
}

// ===========================================================================
// 2. Real-Time Topology & Game/3D-Print Readiness Linter
// ===========================================================================

/// Target downstream pipeline for readiness scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadinessTarget {
    Game,
    SubD,
    Print3D,
}

/// Severity of a topology lint issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssueSeverity {
    Info,
    Warning,
    Error,
}

/// Individual topology issue discovered by [`audit_mesh`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TopologyIssue {
    NonManifoldEdges { edges: Vec<(u32, u32)> },
    OpenBoundaryEdges { edges: Vec<(u32, u32)> },
    Ngons { faces: Vec<u32> },
    Triangles { faces: Vec<u32> },
    HighValencePoles { vertices: Vec<(u32, usize)> },
    DegenerateFaces { faces: Vec<u32> },
    InconsistentWinding { edges: Vec<(u32, u32)> },
    InvertedNormals,
    MissingUvs { faces: Vec<u32> },
}

impl TopologyIssue {
    pub fn severity(&self) -> IssueSeverity {
        match self {
            TopologyIssue::NonManifoldEdges { .. }
            | TopologyIssue::DegenerateFaces { .. }
            | TopologyIssue::InconsistentWinding { .. }
            | TopologyIssue::InvertedNormals => IssueSeverity::Error,
            TopologyIssue::OpenBoundaryEdges { .. }
            | TopologyIssue::Ngons { .. }
            | TopologyIssue::HighValencePoles { .. }
            | TopologyIssue::MissingUvs { .. } => IssueSeverity::Warning,
            TopologyIssue::Triangles { .. } => IssueSeverity::Info,
        }
    }
}

/// Full topology & pipeline-readiness audit report for a [`Mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct TopologyAudit {
    pub vertex_count: usize,
    pub face_count: usize,
    pub triangle_count: usize,
    pub quad_count: usize,
    pub ngon_count: usize,
    pub non_manifold_edge_count: usize,
    pub open_boundary_edge_count: usize,
    pub high_valence_pole_count: usize,
    pub degenerate_face_count: usize,
    pub inconsistent_winding_edge_count: usize,
    pub inverted_normals: bool,
    pub missing_uv_face_count: usize,
    pub is_watertight: bool,
    pub is_manifold: bool,
    pub issues: Vec<TopologyIssue>,
    /// Overall readiness score (0..=100).
    pub readiness_score: u8,
    /// Game-engine export readiness score (0..=100).
    pub game_score: u8,
    /// Subdivision-surface readiness score (0..=100).
    pub subd_score: u8,
    /// 3D-printing / watertightness readiness score (0..=100).
    pub print3d_score: u8,
}

impl TopologyAudit {
    pub fn score_for(&self, target: ReadinessTarget) -> u8 {
        match target {
            ReadinessTarget::Game => self.game_score,
            ReadinessTarget::SubD => self.subd_score,
            ReadinessTarget::Print3D => self.print3d_score,
        }
    }
}

/// Inspect a [`Mesh`] and report topology issues and 0..=100 readiness scores.
pub fn audit_mesh(mesh: &Mesh) -> TopologyAudit {
    let mut undirected_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut directed_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut vertex_neighbors: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); mesh.positions.len()];

    let mut triangle_faces = Vec::new();
    let mut quad_count = 0usize;
    let mut ngon_faces = Vec::new();
    let mut degenerate_faces = Vec::new();
    let mut missing_uv_faces = Vec::new();

    for (fi, face) in mesh.faces.iter().enumerate() {
        let n = face.verts.len();
        if n < 3 {
            degenerate_faces.push(fi as u32);
            continue;
        }
        match n {
            3 => triangle_faces.push(fi as u32),
            4 => quad_count += 1,
            _ => ngon_faces.push(fi as u32),
        }

        if mesh.face_area(fi) < 1e-8 {
            degenerate_faces.push(fi as u32);
        }
        if face.uvs.len() != n {
            missing_uv_faces.push(fi as u32);
        }

        for (a, b) in face.edges() {
            if a == b {
                continue;
            }
            let uk = edge_key(a, b);
            *undirected_counts.entry(uk).or_insert(0) += 1;
            *directed_counts.entry((a, b)).or_insert(0) += 1;
            if (a as usize) < vertex_neighbors.len() && (b as usize) < vertex_neighbors.len() {
                vertex_neighbors[a as usize].insert(b);
                vertex_neighbors[b as usize].insert(a);
            }
        }
    }

    let mut non_manifold_edges: Vec<(u32, u32)> = Vec::new();
    let mut open_boundary_edges: Vec<(u32, u32)> = Vec::new();
    let mut inconsistent_winding_edges: Vec<(u32, u32)> = Vec::new();

    for (&ek, &cnt) in &undirected_counts {
        if cnt > 2 {
            non_manifold_edges.push(ek);
        } else if cnt == 1 {
            open_boundary_edges.push(ek);
        } else if cnt == 2 {
            let fwd = directed_counts.get(&(ek.0, ek.1)).copied().unwrap_or(0);
            let rev = directed_counts.get(&(ek.1, ek.0)).copied().unwrap_or(0);
            if fwd == 2 || rev == 2 {
                inconsistent_winding_edges.push(ek);
            }
        }
    }
    non_manifold_edges.sort_unstable();
    open_boundary_edges.sort_unstable();
    inconsistent_winding_edges.sort_unstable();

    let mut high_valence_poles: Vec<(u32, usize)> = Vec::new();
    for (vi, nbrs) in vertex_neighbors.iter().enumerate() {
        if nbrs.len() >= 6 {
            high_valence_poles.push((vi as u32, nbrs.len()));
        }
    }

    let is_manifold = non_manifold_edges.is_empty();
    let is_watertight = !mesh.faces.is_empty() && is_manifold && open_boundary_edges.is_empty();
    let inverted_normals =
        is_watertight && inconsistent_winding_edges.is_empty() && mesh.volume() < -1e-6;

    let mut issues = Vec::new();
    if !non_manifold_edges.is_empty() {
        issues.push(TopologyIssue::NonManifoldEdges {
            edges: non_manifold_edges.clone(),
        });
    }
    if !open_boundary_edges.is_empty() {
        issues.push(TopologyIssue::OpenBoundaryEdges {
            edges: open_boundary_edges.clone(),
        });
    }
    if !ngon_faces.is_empty() {
        issues.push(TopologyIssue::Ngons {
            faces: ngon_faces.clone(),
        });
    }
    if !triangle_faces.is_empty() {
        issues.push(TopologyIssue::Triangles {
            faces: triangle_faces.clone(),
        });
    }
    if !high_valence_poles.is_empty() {
        issues.push(TopologyIssue::HighValencePoles {
            vertices: high_valence_poles.clone(),
        });
    }
    if !degenerate_faces.is_empty() {
        issues.push(TopologyIssue::DegenerateFaces {
            faces: degenerate_faces.clone(),
        });
    }
    if !inconsistent_winding_edges.is_empty() {
        issues.push(TopologyIssue::InconsistentWinding {
            edges: inconsistent_winding_edges.clone(),
        });
    }
    if inverted_normals {
        issues.push(TopologyIssue::InvertedNormals);
    }
    if !missing_uv_faces.is_empty() {
        issues.push(TopologyIssue::MissingUvs {
            faces: missing_uv_faces.clone(),
        });
    }

    let penalize = |base: i32, p: i32| -> i32 { (base - p).clamp(0, 100) };

    // Game score: cares about manifold, degenerate faces, winding/normals, n-gons, UVs.
    let mut game = if mesh.faces.is_empty() { 0 } else { 100 };
    game = penalize(game, (non_manifold_edges.len() as i32 * 15).min(45));
    game = penalize(game, (degenerate_faces.len() as i32 * 10).min(30));
    game = penalize(game, (inconsistent_winding_edges.len() as i32 * 10).min(30));
    if inverted_normals {
        game = penalize(game, 25);
    }
    game = penalize(game, (ngon_faces.len() as i32 * 5).min(20));
    if !missing_uv_faces.is_empty() {
        game = penalize(game, 15);
    }

    // SubD score: strongly prefers quads, low-valence poles, manifold, consistent winding.
    let mut subd = if mesh.faces.is_empty() { 0 } else { 100 };
    subd = penalize(subd, (non_manifold_edges.len() as i32 * 20).min(50));
    subd = penalize(subd, (degenerate_faces.len() as i32 * 15).min(30));
    subd = penalize(subd, (inconsistent_winding_edges.len() as i32 * 15).min(30));
    subd = penalize(subd, (ngon_faces.len() as i32 * 10).min(35));
    subd = penalize(subd, (triangle_faces.len() as i32 * 4).min(25));
    subd = penalize(subd, (high_valence_poles.len() as i32 * 5).min(25));
    if inverted_normals {
        subd = penalize(subd, 20);
    }

    // 3D-Print score: watertightness, manifold, no degenerate faces, outward normals.
    let mut print3d = if mesh.faces.is_empty() { 0 } else { 100 };
    print3d = penalize(print3d, (non_manifold_edges.len() as i32 * 25).min(60));
    print3d = penalize(print3d, (open_boundary_edges.len() as i32 * 15).min(55));
    print3d = penalize(print3d, (degenerate_faces.len() as i32 * 12).min(30));
    print3d = penalize(print3d, (inconsistent_winding_edges.len() as i32 * 15).min(35));
    if inverted_normals {
        print3d = penalize(print3d, 30);
    }

    let readiness_score = ((game + subd + print3d) / 3) as u8;

    TopologyAudit {
        vertex_count: mesh.positions.len(),
        face_count: mesh.faces.len(),
        triangle_count: triangle_faces.len(),
        quad_count,
        ngon_count: ngon_faces.len(),
        non_manifold_edge_count: non_manifold_edges.len(),
        open_boundary_edge_count: open_boundary_edges.len(),
        high_valence_pole_count: high_valence_poles.len(),
        degenerate_face_count: degenerate_faces.len(),
        inconsistent_winding_edge_count: inconsistent_winding_edges.len(),
        inverted_normals,
        missing_uv_face_count: missing_uv_faces.len(),
        is_watertight,
        is_manifold,
        issues,
        readiness_score,
        game_score: game as u8,
        subd_score: subd as u8,
        print3d_score: print3d as u8,
    }
}

/// Configuration options for [`auto_fix_mesh_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoFixOptions {
    pub weld_epsilon: f32,
    pub degenerate_area_epsilon: f32,
    pub triangulate_ngons: bool,
    pub recalculate_normals: bool,
}

impl Default for AutoFixOptions {
    fn default() -> Self {
        Self {
            weld_epsilon: 1e-5,
            degenerate_area_epsilon: 1e-8,
            triangulate_ngons: false,
            recalculate_normals: true,
        }
    }
}

/// Summary of repairs performed by [`auto_fix_mesh`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoFixReport {
    pub vertices_welded: usize,
    pub degenerate_faces_removed: usize,
    pub ngons_triangulated: usize,
    pub faces_flipped: usize,
    pub normals_recalculated: bool,
}

/// Automatically repair common mesh defects using default [`AutoFixOptions`].
pub fn auto_fix_mesh(mesh: &mut Mesh) -> AutoFixReport {
    auto_fix_mesh_with_options(mesh, &AutoFixOptions::default())
}

/// Automatically repair common mesh defects: weld duplicates, drop degenerate faces,
/// optionally triangulate N-gons, and recalculate consistent outward normals.
pub fn auto_fix_mesh_with_options(mesh: &mut Mesh, opts: &AutoFixOptions) -> AutoFixReport {
    let mut report = AutoFixReport::default();

    // 1. Weld duplicate vertices within epsilon.
    if opts.weld_epsilon > 0.0 && !mesh.positions.is_empty() {
        report.vertices_welded = mesh.weld(opts.weld_epsilon);
    }

    // 2. Remove degenerate / zero-area faces.
    let mut kept_faces = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 || mesh.face_area(fi) < opts.degenerate_area_epsilon {
            report.degenerate_faces_removed += 1;
        } else {
            kept_faces.push(f.clone());
        }
    }
    mesh.faces = kept_faces;

    // 3. Optionally triangulate N-gons (> 4 vertices).
    if opts.triangulate_ngons {
        let tris = mesh.triangulate();
        let mut tris_by_face: HashMap<usize, Vec<[u16; 3]>> = HashMap::new();
        for t in tris {
            tris_by_face
                .entry(t.face as usize)
                .or_default()
                .push(t.corners);
        }
        let old_faces = std::mem::take(&mut mesh.faces);
        for (fi, f) in old_faces.into_iter().enumerate() {
            if f.verts.len() > 4 {
                report.ngons_triangulated += 1;
                if let Some(tlist) = tris_by_face.get(&fi) {
                    for corners in tlist {
                        let verts = corners.iter().map(|&c| f.verts[c as usize]).collect();
                        let uvs = if f.uvs.len() == f.verts.len() {
                            corners.iter().map(|&c| f.uvs[c as usize]).collect()
                        } else {
                            Vec::new()
                        };
                        mesh.faces.push(Face {
                            verts,
                            uvs,
                            material: f.material,
                            smooth: f.smooth,
                        });
                    }
                }
            } else {
                mesh.faces.push(f);
            }
        }
    }

    // 4. Recalculate consistent outward normals across connected components.
    if opts.recalculate_normals && !mesh.faces.is_empty() {
        report.faces_flipped = make_normals_consistent_outward(mesh);
        report.normals_recalculated = true;
    }

    mesh.remove_unused_vertices();
    report
}

fn make_normals_consistent_outward(mesh: &mut Mesh) -> usize {
    let nf = mesh.faces.len();
    // Map undirected edge -> list of (face_index, edge_is_forward_in_face).
    let mut edge_faces: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for (a, b) in f.edges() {
            if a == b {
                continue;
            }
            let ek = edge_key(a, b);
            edge_faces.entry(ek).or_default().push((fi, a < b));
        }
    }

    // Adjacency across manifold edges (shared by exactly 2 faces).
    // Store (neighbor_face, needs_flip_if_same_direction).
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
    for inc in edge_faces.values() {
        if inc.len() == 2 {
            let (f0, d0) = inc[0];
            let (f1, d1) = inc[1];
            if f0 != f1 {
                // Consistent winding requires opposite directions on shared edge.
                let same_dir = d0 == d1;
                adj[f0].push((f1, same_dir));
                adj[f1].push((f0, same_dir));
            }
        }
    }

    let mut visited = vec![false; nf];
    let mut flipped = vec![false; nf];
    let mut total_flipped = 0usize;

    for start in 0..nf {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        visited[start] = true;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &(v, same_dir) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    // If u was flipped, its direction inverted; v should be flipped
                    // iff (flipped[u] ^ same_dir).
                    flipped[v] = flipped[u] ^ same_dir;
                    queue.push_back(v);
                }
            }
        }

        // Apply relative flips first.
        for &fi in &comp {
            if flipped[fi] {
                mesh.faces[fi].verts.reverse();
                mesh.faces[fi].uvs.reverse();
            }
        }

        // Compute signed volume of this component; if negative, flip whole component.
        let mut signed_vol6 = 0.0f32;
        for &fi in &comp {
            let f = &mesh.faces[fi];
            if f.verts.len() < 3 {
                continue;
            }
            let p0 = mesh.positions[f.verts[0] as usize];
            for i in 1..(f.verts.len() - 1) {
                let p1 = mesh.positions[f.verts[i] as usize];
                let p2 = mesh.positions[f.verts[i + 1] as usize];
                signed_vol6 += p0.dot(p1.cross(p2));
            }
        }
        if signed_vol6 < -1e-6 {
            for &fi in &comp {
                mesh.faces[fi].verts.reverse();
                mesh.faces[fi].uvs.reverse();
                flipped[fi] = !flipped[fi];
            }
        }

        for &fi in &comp {
            if flipped[fi] {
                total_flipped += 1;
            }
        }
    }

    total_flipped
}

// ===========================================================================
// 3. Parametric Modeling History DAG
// ===========================================================================

/// Mirror axis for [`ParamOp::Mirror`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirrorAxis {
    X,
    Y,
    Z,
}

/// Parametric modeling step recorded in a [`ParametricHistory`] DAG.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamOp {
    CreateCube {
        size: f32,
    },
    CreateCylinder {
        radius: f32,
        depth: f32,
        segments: u32,
    },
    CreateSphere {
        radius: f32,
        segments: u32,
        rings: u32,
    },
    Transform {
        translate: Vec3,
        scale: Vec3,
    },
    Bevel {
        width: f32,
        segments: u32,
    },
    Subdivide {
        levels: u32,
    },
    Mirror {
        axis: MirrorAxis,
    },
    Smooth {
        iterations: u32,
        factor: f32,
    },
}

/// One node in the parametric modeling history DAG.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamNode {
    pub id: u32,
    pub parent: Option<u32>,
    pub label: String,
    pub op: ParamOp,
    pub muted: bool,
}

/// Fusion 360 / Houdini-style live parametric modeling history DAG with
/// retroactive parameter editing, node muting, branching, and deterministic replay.
#[derive(Clone, Debug)]
pub struct ParametricHistory {
    nodes: Vec<ParamNode>,
    branches: BTreeMap<String, Option<u32>>,
    active_branch: String,
    next_id: u32,
}

impl Default for ParametricHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl ParametricHistory {
    pub fn new() -> Self {
        let mut branches = BTreeMap::new();
        branches.insert("main".to_string(), None);
        Self {
            nodes: Vec::new(),
            branches,
            active_branch: "main".to_string(),
            next_id: 1,
        }
    }

    /// Append a new modeling operation onto the active branch and return its node ID.
    pub fn push(&mut self, label: impl Into<String>, op: ParamOp) -> u32 {
        let parent = self
            .branches
            .get(&self.active_branch)
            .copied()
            .flatten();
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.push(ParamNode {
            id,
            parent,
            label: label.into(),
            op,
            muted: false,
        });
        self.branches.insert(self.active_branch.clone(), Some(id));
        id
    }

    /// Retroactively replace the operation/parameters of an existing node.
    pub fn set_param(&mut self, node_id: u32, new_op: ParamOp) -> bool {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            node.op = new_op;
            true
        } else {
            false
        }
    }

    /// Mute or unmute (bypass) a node during evaluation.
    pub fn set_muted(&mut self, node_id: u32, muted: bool) -> bool {
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            node.muted = muted;
            true
        } else {
            false
        }
    }

    pub fn get_node(&self, node_id: u32) -> Option<&ParamNode> {
        self.nodes.iter().find(|n| n.id == node_id)
    }

    pub fn active_branch(&self) -> &str {
        &self.active_branch
    }

    pub fn active_tip(&self) -> Option<u32> {
        self.branches.get(&self.active_branch).copied().flatten()
    }

    pub fn branch_names(&self) -> Vec<&str> {
        self.branches.keys().map(String::as_str).collect()
    }

    /// Fork a new named branch from `from_node` (or the current active tip if `None`)
    /// and switch the active branch to it.
    pub fn fork_branch(
        &mut self,
        branch_name: impl Into<String>,
        from_node: Option<u32>,
    ) -> Result<(), String> {
        let name = branch_name.into();
        if self.branches.contains_key(&name) {
            return Err(format!("branch '{name}' already exists"));
        }
        let base = match from_node {
            Some(id) => {
                if self.get_node(id).is_none() {
                    return Err(format!("node {id} does not exist"));
                }
                Some(id)
            }
            None => self.active_tip(),
        };
        self.branches.insert(name.clone(), base);
        self.active_branch = name;
        Ok(())
    }

    /// Switch to an existing branch by name.
    pub fn checkout_branch(&mut self, branch_name: &str) -> Result<(), String> {
        if !self.branches.contains_key(branch_name) {
            return Err(format!("branch '{branch_name}' does not exist"));
        }
        self.active_branch = branch_name.to_string();
        Ok(())
    }

    /// Return the ordered lineage of nodes from root to `tip_id`.
    pub fn lineage(&self, tip_id: u32) -> Vec<&ParamNode> {
        let mut chain = Vec::new();
        let mut cur = Some(tip_id);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > self.nodes.len() {
                break;
            }
            guard += 1;
            if let Some(node) = self.get_node(id) {
                chain.push(node);
                cur = node.parent;
            } else {
                break;
            }
        }
        chain.reverse();
        chain
    }

    /// Deterministically replay the active branch to produce the evaluated [`Mesh`].
    pub fn evaluate(&self) -> Mesh {
        match self.active_tip() {
            Some(tip) => self.evaluate_at(tip).unwrap_or_default(),
            None => Mesh::new(),
        }
    }

    /// Evaluate a specific named branch without changing the active branch.
    pub fn evaluate_branch(&self, branch_name: &str) -> Option<Mesh> {
        let tip = *self.branches.get(branch_name)?;
        match tip {
            Some(id) => self.evaluate_at(id),
            None => Some(Mesh::new()),
        }
    }

    /// Deterministically replay the DAG up to `node_id`.
    pub fn evaluate_at(&self, node_id: u32) -> Option<Mesh> {
        self.get_node(node_id)?;
        let chain = self.lineage(node_id);
        let mut mesh = Mesh::new();
        for node in chain {
            if node.muted {
                continue;
            }
            mesh = apply_param_op(mesh, &node.op);
        }
        Some(mesh)
    }
}

fn apply_param_op(mut mesh: Mesh, op: &ParamOp) -> Mesh {
    match *op {
        ParamOp::CreateCube { size } => primitives::cube(size.max(1e-4)),
        ParamOp::CreateCylinder {
            radius,
            depth,
            segments,
        } => primitives::cylinder(segments.max(3), radius.max(1e-4), depth.max(1e-4)),
        ParamOp::CreateSphere {
            radius,
            segments,
            rings,
        } => primitives::uv_sphere(segments.max(3), rings.max(2), radius.max(1e-4)),
        ParamOp::Transform { translate, scale } => {
            let mat = Mat4::from_trs(translate, Quat::IDENTITY, scale);
            mesh.transform(&mat);
            mesh
        }
        ParamOp::Bevel { width, segments } => Modifier::Bevel {
            width: width.max(0.0),
            segments: segments.max(1),
            angle: 0.523_598_8, // 30 degrees
        }
        .apply(&mesh),
        ParamOp::Subdivide { levels } => Modifier::Subdivision {
            levels: levels.min(crate::modifiers::MAX_SUBDIVISION_LEVELS),
            simple: false,
        }
        .apply(&mesh),
        ParamOp::Mirror { axis } => Modifier::Mirror {
            x: axis == MirrorAxis::X,
            y: axis == MirrorAxis::Y,
            z: axis == MirrorAxis::Z,
            merge: true,
            merge_distance: 1e-4,
        }
        .apply(&mesh),
        ParamOp::Smooth { iterations, factor } => Modifier::Smooth {
            factor,
            iterations,
            vertex_group: None,
            invert_vertex_group: false,
        }
        .apply(&mesh),
    }
}

// ===========================================================================
// 4. Adaptive Micro-Mesh / Nanite-Style Cluster LOD Hierarchy
// ===========================================================================

/// Bounding sphere for fast view-dependent screen-space error projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl BoundingSphere {
    pub fn from_points(points: &[Vec3]) -> Self {
        if points.is_empty() {
            return Self {
                center: Vec3::ZERO,
                radius: 0.0,
            };
        }
        let mut aabb = Aabb::EMPTY;
        for &p in points {
            aabb.grow(p);
        }
        let center = aabb.center();
        let mut max_r2 = 0.0f32;
        for &p in points {
            max_r2 = max_r2.max((p - center).length_squared());
        }
        Self {
            center,
            radius: max_r2.sqrt(),
        }
    }
}

/// One spatial micro-mesh cluster in a [`ClusterLodDag`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshCluster {
    pub id: u32,
    /// 0 = finest source micro-mesh leaf, higher = coarser simplified parent.
    pub lod_level: u32,
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub bounds: BoundingSphere,
    /// Object-space geometric simplification error (0.0 for LOD 0).
    pub geometric_error: f32,
    /// Parent cluster's geometric error (`f32::INFINITY` for root clusters).
    pub parent_error: f32,
    pub children: Vec<u32>,
    pub parent: Option<u32>,
}

/// Multi-level Nanite-style cluster LOD DAG.
#[derive(Clone, Debug, Default)]
pub struct ClusterLodDag {
    pub clusters: Vec<MeshCluster>,
    pub roots: Vec<u32>,
    pub max_lod_level: u32,
    pub total_source_triangles: usize,
}

impl ClusterLodDag {
    /// Count of clusters at each LOD level `0..=max_lod_level`.
    pub fn level_counts(&self) -> Vec<usize> {
        if self.clusters.is_empty() {
            return Vec::new();
        }
        let mut counts = vec![0usize; self.max_lod_level as usize + 1];
        for c in &self.clusters {
            counts[c.lod_level as usize] += 1;
        }
        counts
    }
}

/// Build a compact local vertex + triangle cluster from global positions and triangle indices.
fn pack_cluster(
    id: u32,
    lod_level: u32,
    global_positions: &[Vec3],
    tris: &[[u32; 3]],
    geometric_error: f32,
    children: Vec<u32>,
) -> MeshCluster {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut triangles = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let mut map_v = |v: u32| -> u32 {
            *remap.entry(v).or_insert_with(|| {
                let idx = positions.len() as u32;
                positions.push(global_positions[v as usize]);
                idx
            })
        };
        triangles.push([map_v(a), map_v(b), map_v(c)]);
    }
    let bounds = BoundingSphere::from_points(&positions);
    MeshCluster {
        id,
        lod_level,
        positions,
        triangles,
        bounds,
        geometric_error,
        parent_error: f32::INFINITY,
        children,
        parent: None,
    }
}

/// Top-down BVH-style spatial median split into leaves of at most `max_tris` triangles.
fn partition_triangles_spatial(
    positions: &[Vec3],
    tri_list: &mut [(Vec3, [u32; 3])],
    max_tris: usize,
    out_leaves: &mut Vec<Vec<[u32; 3]>>,
) {
    if tri_list.len() <= max_tris {
        out_leaves.push(tri_list.iter().map(|t| t.1).collect());
        return;
    }
    let mut centroid_bounds = Aabb::EMPTY;
    for (c, _) in tri_list.iter() {
        centroid_bounds.grow(*c);
    }
    let sz = centroid_bounds.size();
    let axis = if sz.x >= sz.y && sz.x >= sz.z {
        0
    } else if sz.y >= sz.z {
        1
    } else {
        2
    };
    let mid = tri_list.len() / 2;
    tri_list.select_nth_unstable_by(mid, |a, b| {
        a.0[axis]
            .partial_cmp(&b.0[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (left, right) = tri_list.split_at_mut(mid);
    partition_triangles_spatial(positions, left, max_tris, out_leaves);
    partition_triangles_spatial(positions, right, max_tris, out_leaves);
}

/// Simplify a merged group of triangles via spatial vertex clustering.
/// Returns `(positions, triangles, geometric_error)`.
fn simplify_vertex_clustering(
    src_positions: &[Vec3],
    src_tris: &[[u32; 3]],
    target_tris: usize,
) -> (Vec<Vec3>, Vec<[u32; 3]>, f32) {
    if src_tris.is_empty() {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let mut aabb = Aabb::EMPTY;
    for &p in src_positions {
        aabb.grow(p);
    }
    let diag = aabb.size().length().max(1e-4);

    // Choose a grid resolution whose cell size simplifies triangles toward `target_tris`.
    // Start with a moderate grid and coarsen if needed to ensure reduction.
    let mut grid_res = ((target_tris as f32).sqrt().ceil() as i32).clamp(2, 16);
    let mut best_pos = src_positions.to_vec();
    let mut best_tris = src_tris.to_vec();
    let mut best_err = diag * 0.01;

    for _ in 0..4 {
        let cell = (diag / grid_res as f32).max(1e-5);
        let mut cell_sum: HashMap<(i64, i64, i64), (Vec3, u32, u32)> = HashMap::new();
        let mut vert_to_cell = Vec::with_capacity(src_positions.len());

        for &p in src_positions {
            let key = (
                ((p.x - aabb.min.x) / cell).floor() as i64,
                ((p.y - aabb.min.y) / cell).floor() as i64,
                ((p.z - aabb.min.z) / cell).floor() as i64,
            );
            let next_idx = cell_sum.len() as u32;
            let entry = cell_sum.entry(key).or_insert((Vec3::ZERO, 0, next_idx));
            entry.0 += p;
            entry.1 += 1;
            vert_to_cell.push(entry.2);
        }

        let mut new_pos = vec![Vec3::ZERO; cell_sum.len()];
        for (sum, cnt, idx) in cell_sum.values() {
            new_pos[*idx as usize] = *sum / (*cnt as f32);
        }

        let mut max_err = 0.0f32;
        for (vi, &p) in src_positions.iter().enumerate() {
            let q = new_pos[vert_to_cell[vi] as usize];
            max_err = max_err.max(p.distance(q));
        }

        let mut seen_tris: BTreeSet<[u32; 3]> = BTreeSet::new();
        let mut new_tris = Vec::new();
        for &[a, b, c] in src_tris {
            let (na, nb, nc) = (
                vert_to_cell[a as usize],
                vert_to_cell[b as usize],
                vert_to_cell[c as usize],
            );
            if na != nb && nb != nc && nc != na {
                let mut key = [na, nb, nc];
                key.sort_unstable();
                if seen_tris.insert(key) {
                    new_tris.push([na, nb, nc]);
                }
            }
        }

        if !new_tris.is_empty() {
            best_pos = new_pos;
            best_tris = new_tris;
            best_err = max_err.max(cell * 0.25);
            if best_tris.len() <= target_tris {
                break;
            }
        }
        if grid_res <= 2 {
            break;
        }
        grid_res = (grid_res / 2).max(2);
    }

    (best_pos, best_tris, best_err)
}

/// Partition a [`Mesh`] into spatially coherent micro-mesh clusters and build a
/// multi-level Nanite-style LOD DAG.
///
/// `target_cluster_tris` is clamped to `4..=128` (passing `0` defaults to `64`).
pub fn build_cluster_dag(mesh: &Mesh, target_cluster_tris: usize) -> ClusterLodDag {
    let tris = mesh.triangulate();
    if tris.is_empty() {
        return ClusterLodDag::default();
    }
    let max_tris = if target_cluster_tris == 0 {
        64
    } else {
        target_cluster_tris.clamp(4, 128)
    };

    let mut tri_items: Vec<(Vec3, [u32; 3])> = tris
        .iter()
        .map(|t| {
            let c = (mesh.positions[t.verts[0] as usize]
                + mesh.positions[t.verts[1] as usize]
                + mesh.positions[t.verts[2] as usize])
                / 3.0;
            (c, t.verts)
        })
        .collect();

    let mut leaf_groups = Vec::new();
    partition_triangles_spatial(&mesh.positions, &mut tri_items, max_tris, &mut leaf_groups);

    let mut clusters = Vec::new();
    let mut frontier: Vec<u32> = Vec::with_capacity(leaf_groups.len());
    for group in leaf_groups {
        let id = clusters.len() as u32;
        clusters.push(pack_cluster(id, 0, &mesh.positions, &group, 0.0, Vec::new()));
        frontier.push(id);
    }

    let mut lod_level = 0u32;
    while frontier.len() > 1 && lod_level < 8 {
        lod_level += 1;

        // Sort frontier spatially along its longest bounding axis so grouped clusters are neighbors.
        let mut f_aabb = Aabb::EMPTY;
        for &cid in &frontier {
            f_aabb.grow(clusters[cid as usize].bounds.center);
        }
        let sz = f_aabb.size();
        let axis = if sz.x >= sz.y && sz.x >= sz.z {
            0
        } else if sz.y >= sz.z {
            1
        } else {
            2
        };
        frontier.sort_by(|&a, &b| {
            clusters[a as usize].bounds.center[axis]
                .partial_cmp(&clusters[b as usize].bounds.center[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let group_size = if frontier.len() >= 4 { 4 } else { 2 };
        let mut next_frontier = Vec::new();

        for chunk in frontier.chunks(group_size) {
            let mut merged_pos = Vec::new();
            let mut merged_tris = Vec::new();
            let mut max_child_err = 0.0f32;

            for &cid in chunk {
                let c = &clusters[cid as usize];
                let offset = merged_pos.len() as u32;
                merged_pos.extend_from_slice(&c.positions);
                for &[a, b, d] in &c.triangles {
                    merged_tris.push([a + offset, b + offset, d + offset]);
                }
                max_child_err = max_child_err.max(c.geometric_error);
            }

            let target = (merged_tris.len() / 2).max(max_tris.min(merged_tris.len())).max(1);
            let (s_pos, s_tris, simp_err) =
                simplify_vertex_clustering(&merged_pos, &merged_tris, target);
            let parent_geo_err = simp_err.max(max_child_err + 1e-3);

            let parent_id = clusters.len() as u32;
            let bounds = BoundingSphere::from_points(&s_pos);
            clusters.push(MeshCluster {
                id: parent_id,
                lod_level,
                positions: s_pos,
                triangles: s_tris,
                bounds,
                geometric_error: parent_geo_err,
                parent_error: f32::INFINITY,
                children: chunk.to_vec(),
                parent: None,
            });

            for &cid in chunk {
                clusters[cid as usize].parent = Some(parent_id);
                clusters[cid as usize].parent_error = parent_geo_err;
            }
            next_frontier.push(parent_id);
        }

        frontier = next_frontier;
    }

    ClusterLodDag {
        clusters,
        roots: frontier,
        max_lod_level: lod_level,
        total_source_triangles: tris.len(),
    }
}

/// Project an object-space geometric error onto screen pixels for a perspective camera.
pub fn project_error_to_pixels(
    geometric_error: f32,
    bounds: BoundingSphere,
    camera_pos: Vec3,
    fov_y_rad: f32,
    viewport_height: f32,
) -> f32 {
    let dist = (bounds.center.distance(camera_pos) - bounds.radius).max(1e-4);
    let tan_half_fov = (fov_y_rad * 0.5).tan().max(1e-4);
    let proj_scale = viewport_height / (2.0 * tan_half_fov);
    (geometric_error / dist) * proj_scale
}

/// Select the exact non-overlapping cut of cluster IDs to render for a given
/// camera position, vertical FOV, viewport height, and maximum allowed pixel error.
pub fn select_lod_clusters(
    dag: &ClusterLodDag,
    camera_pos: Vec3,
    fov_y_rad: f32,
    viewport_height: f32,
    max_pixel_error: f32,
) -> Vec<u32> {
    let mut selected = Vec::new();
    let mut stack: Vec<u32> = dag.roots.iter().rev().copied().collect();

    while let Some(cid) = stack.pop() {
        let Some(cluster) = dag.clusters.get(cid as usize) else {
            continue;
        };
        let px_err = project_error_to_pixels(
            cluster.geometric_error,
            cluster.bounds,
            camera_pos,
            fov_y_rad,
            viewport_height,
        );
        if cluster.children.is_empty() || px_err <= max_pixel_error {
            selected.push(cid);
        } else {
            for &child in cluster.children.iter().rev() {
                stack.push(child);
            }
        }
    }

    selected
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- 1. Git-Native Structural 3D Diff & 3-Way Scene Merge ---

    #[test]
    fn diff_scenes_detects_add_remove_transform_material_and_mesh() {
        let base = Scene::startup();
        let mut modified = base.clone();

        // Remove Light, add Sphere.
        let light_idx = modified.find_object("Light").unwrap();
        modified.remove_object(light_idx);
        modified.add_mesh_object("HeroSphere", primitives::uv_sphere(12, 8, 1.0));

        // Move Cube, change its material, and displace a vertex.
        let cube_idx = modified.find_object("Cube").unwrap();
        modified.objects[cube_idx].transform.location += Vec3::new(1.5, 0.0, 0.0);
        modified.materials[0].roughness = 0.1;
        if let ObjectData::Mesh(mi) = modified.objects[cube_idx].data {
            modified.meshes[mi].positions[0].z += 0.5;
        }

        let diff = diff_scenes(&base, &modified);
        assert!(!diff.is_empty());
        assert_eq!(diff.added_objects, vec!["HeroSphere"]);
        assert_eq!(diff.removed_objects, vec!["Light"]);
        assert_eq!(diff.modified_objects.len(), 1);

        let cube_diff = &diff.modified_objects[0];
        assert_eq!(cube_diff.name, "Cube");
        let td = cube_diff.transform.as_ref().expect("transform delta");
        assert!(td.location_delta.approx_eq(Vec3::new(1.5, 0.0, 0.0), 1e-4));
        assert!(cube_diff.material_changed);
        let md = cube_diff.mesh.as_ref().expect("mesh delta");
        assert_eq!(md.vertex_count_delta, 0);
        assert!(md.vertex_rms_displacement > 0.1);
    }

    #[test]
    fn merge_scenes_3way_clean_merge_of_non_conflicting_edits() {
        let base = Scene::startup();
        let mut ours = base.clone();
        let mut theirs = base.clone();

        // Ours adds an object and moves Cube.
        ours.add_mesh_object("OursCrate", primitives::cube(1.0));
        let cube_o = ours.find_object("Cube").unwrap();
        ours.objects[cube_o].transform.location = Vec3::new(3.0, 0.0, 0.0);

        // Theirs adds a different object and edits Cube's mesh geometry (non-conflicting with transform!).
        theirs.add_mesh_object("TheirsPillar", primitives::cylinder(12, 0.5, 2.0));
        let cube_t = theirs.find_object("Cube").unwrap();
        if let ObjectData::Mesh(mi) = theirs.objects[cube_t].data {
            theirs.meshes[mi].positions[0] += Vec3::new(0.0, 0.0, 1.0);
        }

        let res = merge_scenes_3way(&base, &ours, &theirs);
        assert!(res.is_clean(), "expected clean merge, got {:?}", res.conflicts);
        assert!(res.scene.find_object("OursCrate").is_some());
        assert!(res.scene.find_object("TheirsPillar").is_some());
        let merged_cube = res.scene.find_object("Cube").unwrap();
        assert!(res.scene.objects[merged_cube]
            .transform
            .location
            .approx_eq(Vec3::new(3.0, 0.0, 0.0), 1e-4));
        if let ObjectData::Mesh(mi) = res.scene.objects[merged_cube].data {
            assert!(res.scene.meshes[mi].positions[0].z > 0.0 - 0.1);
        } else {
            panic!("Cube should still be a mesh");
        }
    }

    #[test]
    fn merge_scenes_3way_records_conflict_and_respects_policy() {
        let base = Scene::startup();
        let mut ours = base.clone();
        let mut theirs = base.clone();

        let co = ours.find_object("Cube").unwrap();
        let ct = theirs.find_object("Cube").unwrap();
        ours.objects[co].transform.location = Vec3::new(1.0, 0.0, 0.0);
        theirs.objects[ct].transform.location = Vec3::new(-5.0, 0.0, 0.0);

        let keep_ours = merge_scenes_3way(&base, &ours, &theirs);
        assert_eq!(keep_ours.conflicts.len(), 1);
        assert_eq!(keep_ours.conflicts[0].kind, ConflictKind::Transform);
        assert_eq!(keep_ours.conflicts[0].resolved_with, ConflictResolution::KeepOurs);
        let idx = keep_ours.scene.find_object("Cube").unwrap();
        assert!(keep_ours.scene.objects[idx]
            .transform
            .location
            .approx_eq(Vec3::new(1.0, 0.0, 0.0), 1e-4));

        let keep_theirs =
            merge_scenes_3way_with_policy(&base, &ours, &theirs, ConflictResolution::KeepTheirs);
        assert_eq!(keep_theirs.conflicts.len(), 1);
        assert_eq!(
            keep_theirs.conflicts[0].resolved_with,
            ConflictResolution::KeepTheirs
        );
        let idx2 = keep_theirs.scene.find_object("Cube").unwrap();
        assert!(keep_theirs.scene.objects[idx2]
            .transform
            .location
            .approx_eq(Vec3::new(-5.0, 0.0, 0.0), 1e-4));
    }

    // --- 2. Real-Time Topology & Game/3D-Print Readiness Linter ---

    #[test]
    fn audit_mesh_clean_cube_scores_100() {
        let cube = primitives::cube(2.0);
        let audit = audit_mesh(&cube);
        assert!(audit.is_watertight);
        assert!(audit.is_manifold);
        assert_eq!(audit.non_manifold_edge_count, 0);
        assert_eq!(audit.open_boundary_edge_count, 0);
        assert_eq!(audit.degenerate_face_count, 0);
        assert_eq!(audit.ngon_count, 0);
        assert_eq!(audit.missing_uv_face_count, 0);
        assert!(!audit.inverted_normals);
        assert_eq!(audit.game_score, 100);
        assert_eq!(audit.subd_score, 100);
        assert_eq!(audit.print3d_score, 100);
        assert_eq!(audit.readiness_score, 100);
    }

    #[test]
    fn audit_mesh_detects_non_manifold_open_ngon_degenerate_and_missing_uv() {
        let mut m = primitives::cylinder(8, 1.0, 2.0);
        // Remove one side face to create open boundary edges.
        m.faces.pop();
        // Add a zero-area degenerate face.
        let v0 = m.add_vertex(Vec3::ZERO);
        let v1 = m.add_vertex(Vec3::ZERO);
        let v2 = m.add_vertex(Vec3::ZERO);
        m.add_face(&[v0, v1, v2]);
        // Add an extra fin face sharing an existing edge to make it non-manifold.
        let fin_v = m.add_vertex(Vec3::new(3.0, 0.0, 0.0));
        let e_a = m.faces[0].verts[0];
        let e_b = m.faces[0].verts[1];
        m.add_face(&[e_a, e_b, fin_v]);

        let audit = audit_mesh(&m);
        assert!(!audit.is_watertight);
        assert!(!audit.is_manifold);
        assert!(audit.non_manifold_edge_count >= 1);
        assert!(audit.open_boundary_edge_count >= 1);
        assert!(audit.ngon_count >= 1);
        assert!(audit.degenerate_face_count >= 1);
        assert!(audit.missing_uv_face_count >= 1);
        assert!(audit.readiness_score < 80);
    }

    #[test]
    fn auto_fix_mesh_welds_removes_degenerate_triangulates_ngons_and_fixes_normals() {
        let mut m = primitives::cube(2.0);
        // Flip one face to create inconsistent winding, and flip whole cube inside-out.
        m.flip_normals();
        m.faces[0].verts.reverse();
        // Duplicate a vertex and add a degenerate face.
        let dup = m.add_vertex(m.positions[0] + Vec3::new(1e-7, 0.0, 0.0));
        m.add_face(&[0, dup, 1]);

        let before = audit_mesh(&m);
        assert!(before.degenerate_face_count >= 1);
        assert!(before.inconsistent_winding_edge_count >= 1);

        let report = auto_fix_mesh(&mut m);
        assert!(report.vertices_welded >= 1);
        assert!(report.normals_recalculated);
        assert!(m.volume() > 0.0, "expected outward positive volume");

        let after = audit_mesh(&m);
        assert_eq!(after.degenerate_face_count, 0);
        assert_eq!(after.inconsistent_winding_edge_count, 0);
        assert!(!after.inverted_normals);
        assert!(after.is_watertight);
        assert_eq!(after.print3d_score, 100);

        // Also verify optional N-gon triangulation on a cylinder.
        let mut cyl = primitives::cylinder(8, 1.0, 2.0);
        assert_eq!(audit_mesh(&cyl).ngon_count, 2);
        let opts = AutoFixOptions {
            triangulate_ngons: true,
            ..Default::default()
        };
        let cyl_rep = auto_fix_mesh_with_options(&mut cyl, &opts);
        assert_eq!(cyl_rep.ngons_triangulated, 2);
        assert_eq!(audit_mesh(&cyl).ngon_count, 0);
    }

    // --- 3. Parametric Modeling History DAG ---

    #[test]
    fn parametric_history_retroactive_edit_mute_and_branch() {
        let mut hist = ParametricHistory::new();
        let n_cube = hist.push("Base Cube", ParamOp::CreateCube { size: 2.0 });
        let n_bevel = hist.push(
            "Bevel Edges",
            ParamOp::Bevel {
                width: 0.1,
                segments: 1,
            },
        );
        let _n_subdiv = hist.push("Subdivide", ParamOp::Subdivide { levels: 1 });

        let mesh_v1 = hist.evaluate();
        assert!(mesh_v1.face_count() > 6);
        let size_v1 = mesh_v1.bounds().size();

        // Retroactively edit the root cube size from 2.0 to 4.0.
        assert!(hist.set_param(n_cube, ParamOp::CreateCube { size: 4.0 }));
        let mesh_v2 = hist.evaluate();
        let size_v2 = mesh_v2.bounds().size();
        assert!(
            size_v2.x > size_v1.x * 1.8,
            "retroactive edit should scale downstream mesh"
        );

        // Mute the bevel node and confirm face count drops.
        assert!(hist.set_muted(n_bevel, true));
        let mesh_muted = hist.evaluate();
        assert!(mesh_muted.face_count() < mesh_v2.face_count());

        // Fork a branch from the base cube and apply a mirror + smooth instead.
        hist.fork_branch("variant-smooth", Some(n_cube))
            .expect("fork branch");
        hist.push(
            "Shift",
            ParamOp::Transform {
                translate: Vec3::new(3.0, 0.0, 0.0),
                scale: Vec3::ONE,
            },
        );
        hist.push("Mirror X", ParamOp::Mirror { axis: MirrorAxis::X });
        hist.push(
            "Smooth",
            ParamOp::Smooth {
                iterations: 2,
                factor: 0.5,
            },
        );

        let variant = hist.evaluate();
        let main_eval = hist.evaluate_branch("main").expect("main branch");
        assert!(variant.bounds().size().x > 7.0);
        assert_ne!(variant.face_count(), main_eval.face_count());
    }

    // --- 4. Adaptive Micro-Mesh / Nanite-Style Cluster LOD Hierarchy ---

    #[test]
    fn cluster_lod_dag_builds_hierarchy_and_adapts_to_camera_distance() {
        let sphere = primitives::uv_sphere(32, 24, 2.0);
        let dag = build_cluster_dag(&sphere, 32);

        assert!(dag.total_source_triangles > 500);
        assert!(dag.max_lod_level >= 1, "expected multi-level LOD hierarchy");
        assert_eq!(dag.roots.len(), 1, "expected single root cluster");

        // Verify monotonic geometric error from children to parents.
        for c in &dag.clusters {
            if let Some(pid) = c.parent {
                let p = &dag.clusters[pid as usize];
                assert!(p.geometric_error > c.geometric_error);
                assert_eq!(c.parent_error, p.geometric_error);
            }
        }

        let fov_y = 60f32.to_radians();
        let viewport_h = 1080.0;
        let max_px_err = 2.0;

        // Close camera -> selects fine LOD-0 clusters.
        let near_cut = select_lod_clusters(&dag, Vec3::new(0.0, 0.0, 3.0), fov_y, viewport_h, max_px_err);
        // Far camera -> selects coarse root cluster.
        let far_cut = select_lod_clusters(&dag, Vec3::new(0.0, 0.0, 5000.0), fov_y, viewport_h, max_px_err);

        assert!(
            near_cut.len() > far_cut.len(),
            "near camera ({}) should select more clusters than far camera ({})",
            near_cut.len(),
            far_cut.len()
        );
        assert_eq!(far_cut, dag.roots);

        let near_tris: usize = near_cut
            .iter()
            .map(|&id| dag.clusters[id as usize].triangles.len())
            .sum();
        let far_tris: usize = far_cut
            .iter()
            .map(|&id| dag.clusters[id as usize].triangles.len())
            .sum();
        assert!(near_tris > far_tris);
    }
}

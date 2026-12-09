// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust Unity project, scene (`.unity`), prefab (`.prefab`), and material
//! (`.mat`) importer for Polymour.
//!
//! # Coordinate System Conversion
//! Unity uses a **left-handed, Y-up** coordinate system (`+X` right, `+Y` up,
//! `+Z` forward). Polymour uses a **right-handed, Z-up** coordinate system
//! (`+X` right, `+Y` forward, `+Z` up).
//!
//! Swapping Y and Z via `P(x, y, z) = (x, z, y)` has `det(P) = -1`, which
//! cleanly converts left-handed Y-up to right-handed Z-up:
//! - Position: `(x, y, z) -> (x, z, y)`
//! - Scale: `(sx, sy, sz) -> (sx, sz, sy)`
//! - Rotation: `R_p = P * R_u * P⁻¹`, which in Hamilton quaternion form is
//!   `q_p = (-q.x, -q.z, -q.y, q.w).normalize()`.

use crate::io::{self, Format};
use crate::math::{Quat, Vec2, Vec3};
use crate::mesh::{Face, Mesh};
use crate::primitives;
use crate::scene::{Camera, Light, LightKind, Material, Object, ObjectData, Scene, Transform};
use core::f32::consts::{FRAC_PI_2, TAU};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// 1. Coordinate Conversion (Unity LH Y-Up -> Polymour RH Z-Up)
// ---------------------------------------------------------------------------

/// Convert a position from Unity (left-handed Y-up) to Polymour (right-handed Z-up).
///
/// Maps Unity `+X` (right) -> `+X`, `+Z` (forward) -> `+Y`, `+Y` (up) -> `+Z`.
pub fn unity_pos_to_polymour(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, p.y)
}

/// Convert a scale vector from Unity (Y-up) to Polymour (Z-up).
pub fn unity_scale_to_polymour(s: Vec3) -> Vec3 {
    Vec3::new(s.x, s.z, s.y)
}

/// Convert a unit quaternion from Unity (left-handed Y-up) to Polymour
/// (right-handed Z-up).
///
/// Satisfies `unity_quat_to_polymour(q).rotate(unity_pos_to_polymour(v)) ==
/// unity_pos_to_polymour(q.rotate(v))` for all unit quaternions `q` and vectors `v`,
/// and preserves quaternion composition (`parent * child`).
pub fn unity_quat_to_polymour(q: Quat) -> Quat {
    Quat { x: -q.x, y: -q.z, z: -q.y, w: q.w }.normalize()
}

// ---------------------------------------------------------------------------
// 2. `.meta` GUID Asset Indexer
// ---------------------------------------------------------------------------

/// Index of all assets in a Unity project, keyed by `.meta` GUID.
#[derive(Clone, Debug, Default)]
pub struct UnityAssetIndex {
    /// Project root directory that was indexed.
    pub root: PathBuf,
    /// Map of lowercase 32-char hex GUID -> asset file path (with `.meta` stripped).
    pub by_guid: HashMap<String, PathBuf>,
    /// Discovered `.unity` scene files.
    pub scenes: Vec<PathBuf>,
    /// Discovered `.prefab` files.
    pub prefabs: Vec<PathBuf>,
    /// Discovered `.mat` material files.
    pub materials: Vec<PathBuf>,
    /// Discovered `.cs` C# script files.
    pub scripts: Vec<PathBuf>,
    /// Discovered 3D mesh files (`.fbx`, `.glb`, `.gltf`, `.obj`).
    pub meshes: Vec<PathBuf>,
}

impl UnityAssetIndex {
    /// Resolve a Unity asset GUID (case-insensitive) to its asset path on disk.
    pub fn resolve(&self, guid: &str) -> Option<&PathBuf> {
        let key = guid.trim().to_ascii_lowercase();
        self.by_guid.get(&key)
    }
}

/// Recursively index a Unity project directory.
///
/// Walks `<root>/Assets` if that directory exists, otherwise walks `<root>`.
/// Parses every `*.meta` file for `guid: <hex>` and categorizes `.unity`,
/// `.prefab`, `.mat`, `.cs`, and 3D mesh files (`.fbx`, `.glb`, `.gltf`, `.obj`).
pub fn index_unity_project(root: &Path) -> UnityAssetIndex {
    let mut index = UnityAssetIndex { root: root.to_path_buf(), ..Default::default() };
    let assets_dir = root.join("Assets");
    let walk_root = if assets_dir.is_dir() { assets_dir } else { root.to_path_buf() };

    let mut stack = vec![walk_root];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
            match ext.as_deref() {
                Some("meta") => {
                    if let Ok(text) = fs::read_to_string(&path) {
                        if let Some(guid) = parse_meta_guid(&text) {
                            let asset_path = strip_meta_extension(&path);
                            index.by_guid.insert(guid, asset_path);
                        }
                    }
                }
                Some("unity") => index.scenes.push(path),
                Some("prefab") => index.prefabs.push(path),
                Some("mat") => index.materials.push(path),
                Some("cs") => index.scripts.push(path),
                Some("fbx" | "glb" | "gltf" | "obj") => index.meshes.push(path),
                _ => {}
            }
        }
    }

    index.scenes.sort();
    index.prefabs.sort();
    index.materials.sort();
    index.scripts.sort();
    index.meshes.sort();
    index
}

fn parse_meta_guid(meta_yaml: &str) -> Option<String> {
    for line in meta_yaml.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("guid:") {
            let guid = rest.trim().trim_matches('"').trim_matches('\'');
            if !guid.is_empty() {
                return Some(guid.to_ascii_lowercase());
            }
        }
    }
    None
}

fn strip_meta_extension(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(stripped) = s.strip_suffix(".meta") {
        PathBuf::from(stripped)
    } else {
        path.with_extension("")
    }
}

// ---------------------------------------------------------------------------
// 3. Unity `.mat` PBR Material Parser
// ---------------------------------------------------------------------------

/// Texture GUID references extracted from a Unity `.mat` file's `m_TexEnvs`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnityMaterialTextures {
    pub base_map: Option<String>,
    pub main_tex: Option<String>,
    pub bump_map: Option<String>,
    pub metallic_gloss_map: Option<String>,
}

/// Full result of parsing a Unity `.mat` file: the converted Polymour
/// [`Material`] plus any referenced texture GUIDs.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedUnityMaterial {
    pub material: Material,
    pub textures: UnityMaterialTextures,
}

/// Parse a Unity YAML `.mat` file (Standard, URP Lit, or HDRP Lit) into a
/// Polymour [`Material`] along with referenced texture GUIDs.
pub fn parse_unity_material_detailed(yaml: &str, name: &str) -> ParsedUnityMaterial {
    let mut mat = Material::default();
    let mut textures = UnityMaterialTextures::default();

    let mut yaml_name: Option<String> = None;
    let mut base_color: Option<[f32; 4]> = None;
    let mut legacy_color: Option<[f32; 4]> = None;
    let mut emission_color: Option<[f32; 4]> = None;
    let mut metallic: Option<f32> = None;
    let mut smoothness: Option<f32> = None;
    let mut glossiness: Option<f32> = None;

    let mut current_tex_slot: Option<&'static str> = None;

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('%') || trimmed.starts_with("---") {
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("m_Name:") {
            let n = unquote(rest.trim());
            if !n.is_empty() {
                yaml_name = Some(n);
            }
            current_tex_slot = None;
            continue;
        }

        // Detect texture slot headers under m_TexEnvs:
        //   - _BaseMap:
        //   - _MainTex:
        //   - _BumpMap:
        //   - _MetallicGlossMap:
        if let Some(item) = trimmed.strip_prefix("- ") {
            let item_trimmed = item.trim();
            if let Some(slot_name) = item_trimmed.strip_suffix(':') {
                current_tex_slot = match slot_name.trim() {
                    "_BaseMap" => Some("_BaseMap"),
                    "_MainTex" => Some("_MainTex"),
                    "_BumpMap" => Some("_BumpMap"),
                    "_MetallicGlossMap" => Some("_MetallicGlossMap"),
                    _ => None,
                };
                continue;
            }
            // Float or Color property lines: `- _PropName: value`
            current_tex_slot = None;
            if let Some((k, v)) = item_trimmed.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                match key {
                    "_BaseColor" => {
                        if let Some(c) = parse_inline_color(val) {
                            base_color = Some(c);
                        }
                    }
                    "_Color" => {
                        if let Some(c) = parse_inline_color(val) {
                            legacy_color = Some(c);
                        }
                    }
                    "_EmissionColor" => {
                        if let Some(c) = parse_inline_color(val) {
                            emission_color = Some(c);
                        }
                    }
                    "_Metallic" => {
                        if let Ok(f) = val.parse::<f32>() {
                            metallic = Some(f.clamp(0.0, 1.0));
                        }
                    }
                    "_Smoothness" => {
                        if let Ok(f) = val.parse::<f32>() {
                            smoothness = Some(f.clamp(0.0, 1.0));
                        }
                    }
                    "_Glossiness" => {
                        if let Ok(f) = val.parse::<f32>() {
                            glossiness = Some(f.clamp(0.0, 1.0));
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        // Texture GUID inside an active `m_TexEnvs` slot.
        if let Some(slot) = current_tex_slot {
            if let Some(rest) = trimmed.strip_prefix("m_Texture:") {
                if let Some(guid) = parse_file_ref(rest).guid {
                    if !is_zero_guid(&guid) {
                        match slot {
                            "_BaseMap" => textures.base_map = Some(guid),
                            "_MainTex" => textures.main_tex = Some(guid),
                            "_BumpMap" => textures.bump_map = Some(guid),
                            "_MetallicGlossMap" => textures.metallic_gloss_map = Some(guid),
                            _ => {}
                        }
                    }
                }
            } else if trimmed.starts_with("m_Floats:") || trimmed.starts_with("m_Colors:") || trimmed.starts_with("m_Ints:") {
                current_tex_slot = None;
            }
        }
    }

    mat.name = if !name.is_empty() {
        name.to_string()
    } else {
        yaml_name.unwrap_or_else(|| "Material".to_string())
    };

    if let Some(c) = base_color.or(legacy_color) {
        mat.base_color = c;
    }
    if let Some(m) = metallic {
        mat.metallic = m;
    }
    if let Some(s) = smoothness.or(glossiness) {
        mat.roughness = (1.0 - s).clamp(0.0, 1.0);
    }
    if let Some([r, g, b, _]) = emission_color {
        let max_c = r.max(g).max(b);
        if max_c > 1e-6 {
            if max_c > 1.0 {
                mat.emission = Vec3::new(r / max_c, g / max_c, b / max_c);
                mat.emission_strength = max_c;
            } else {
                mat.emission = Vec3::new(r, g, b);
                mat.emission_strength = 1.0;
            }
        }
    }

    ParsedUnityMaterial { material: mat, textures }
}

/// Parse a Unity YAML `.mat` file (Standard, URP Lit, or HDRP Lit) into a
/// Polymour [`Material`].
pub fn parse_unity_material(yaml: &str, name: &str) -> Material {
    parse_unity_material_detailed(yaml, name).material
}

// ---------------------------------------------------------------------------
// 4. Unity `.unity` Scene & `.prefab` Tagged YAML Parser
// ---------------------------------------------------------------------------

/// A `MonoBehaviour` script attachment discovered during Unity YAML import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnityScriptRef {
    /// Name of the GameObject carrying the MonoBehaviour.
    pub game_object: String,
    /// Lowercase GUID of the attached `.cs` script asset.
    pub script_guid: String,
    /// Resolved path to the `.cs` file when a [`UnityAssetIndex`] was provided.
    pub script_path: Option<PathBuf>,
    /// Custom serialized field names declared on this MonoBehaviour.
    pub fields: Vec<String>,
}

/// Summary report produced by importing a Unity `.unity` scene, `.prefab`, or project.
#[derive(Clone, Debug, Default)]
pub struct UnityImportReport {
    pub objects_imported: usize,
    pub meshes_imported: usize,
    pub materials_imported: usize,
    pub lights_imported: usize,
    pub cameras_imported: usize,
    pub scripts_found: Vec<UnityScriptRef>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default)]
struct UnityFileRef {
    file_id: i64,
    guid: Option<String>,
}

#[derive(Clone, Debug)]
struct RawGameObject {
    file_id: i64,
    name: String,
    is_active: bool,
    tag: String,
    #[allow(dead_code)]
    components: Vec<i64>,
}

#[derive(Clone, Debug)]
struct RawTransform {
    file_id: i64,
    game_object_id: i64,
    local_pos: Vec3,
    local_rot: Quat,
    local_scale: Vec3,
    father_id: i64,
    children_ids: Vec<i64>,
}

#[derive(Clone, Debug)]
struct RawMeshFilter {
    game_object_id: i64,
    mesh_ref: UnityFileRef,
}

#[derive(Clone, Debug)]
struct RawMeshRenderer {
    game_object_id: i64,
    materials: Vec<UnityFileRef>,
}

#[derive(Clone, Debug)]
struct RawLight {
    game_object_id: i64,
    light_type: i32,
    color: Vec3,
    intensity: f32,
    range: f32,
    spot_angle: f32,
}

#[derive(Clone, Debug)]
struct RawCamera {
    game_object_id: i64,
    fov_deg: f32,
    near: f32,
    far: f32,
    orthographic: bool,
    ortho_size: f32,
}

#[derive(Clone, Debug)]
struct RawMonoBehaviour {
    game_object_id: i64,
    script_guid: String,
    fields: Vec<String>,
}

/// Import a Unity multi-document YAML scene (`.unity`) or prefab (`.prefab`)
/// into a Polymour [`Scene`].
///
/// If `assets` is provided, external `.mat` materials, `.obj`/`.glb`/`.gltf`/`.fbx`
/// meshes, and `.cs` script paths are resolved by GUID.
pub fn import_unity_yaml(yaml: &str, assets: Option<&UnityAssetIndex>) -> (Scene, UnityImportReport) {
    let mut report = UnityImportReport::default();

    let mut game_objects: Vec<RawGameObject> = Vec::new();
    let mut transforms: Vec<RawTransform> = Vec::new();
    let mut mesh_filters: HashMap<i64, RawMeshFilter> = HashMap::new();
    let mut mesh_renderers: HashMap<i64, RawMeshRenderer> = HashMap::new();
    let mut lights: HashMap<i64, RawLight> = HashMap::new();
    let mut cameras: HashMap<i64, RawCamera> = HashMap::new();
    let mut mono_behaviours: Vec<RawMonoBehaviour> = Vec::new();

    for (class_id, file_id, body) in split_unity_documents(yaml) {
        match class_id {
            1 => game_objects.push(parse_game_object(file_id, body)),
            4 | 224 => transforms.push(parse_transform(file_id, body)),
            20 => {
                let cam = parse_camera(body);
                if cam.game_object_id != 0 {
                    cameras.insert(cam.game_object_id, cam);
                }
            }
            23 => {
                let mr = parse_mesh_renderer(body);
                if mr.game_object_id != 0 {
                    mesh_renderers.insert(mr.game_object_id, mr);
                }
            }
            33 => {
                let mf = parse_mesh_filter(body);
                if mf.game_object_id != 0 {
                    mesh_filters.insert(mf.game_object_id, mf);
                }
            }
            108 => {
                let l = parse_light(body);
                if l.game_object_id != 0 {
                    lights.insert(l.game_object_id, l);
                }
            }
            114 => {
                let mb = parse_mono_behaviour(body);
                if !mb.script_guid.is_empty() || !mb.fields.is_empty() {
                    mono_behaviours.push(mb);
                }
            }
            _ => {}
        }
    }

    // Index transforms by game_object_id and by transform file_id.
    let mut transform_by_go: HashMap<i64, usize> = HashMap::new();
    let mut go_by_transform: HashMap<i64, i64> = HashMap::new();
    let mut father_by_transform: HashMap<i64, i64> = HashMap::new();

    for (ti, tr) in transforms.iter().enumerate() {
        if tr.game_object_id != 0 {
            transform_by_go.insert(tr.game_object_id, ti);
            go_by_transform.insert(tr.file_id, tr.game_object_id);
        }
        if tr.father_id != 0 {
            father_by_transform.insert(tr.file_id, tr.father_id);
        }
        for &child_tid in &tr.children_ids {
            if child_tid != 0 {
                father_by_transform.entry(child_tid).or_insert(tr.file_id);
            }
        }
    }

    let mut scene = Scene::new();
    let mut go_to_scene_obj: HashMap<i64, usize> = HashMap::new();
    let mut go_names: HashMap<i64, String> = HashMap::new();
    let mut mesh_cache: HashMap<String, usize> = HashMap::new();
    let mut material_cache: HashMap<String, usize> = HashMap::new();
    let mut main_camera_idx: Option<usize> = None;
    let mut first_camera_idx: Option<usize> = None;

    for go in &game_objects {
        go_names.insert(go.file_id, go.name.clone());

        let (data, needs_forward_rot) = if let Some(mf) = mesh_filters.get(&go.file_id) {
            if let Some(mesh_idx) = resolve_unity_mesh(&mut scene, &mf.mesh_ref, assets, &mut mesh_cache, &mut report) {
                report.meshes_imported += 1;
                (ObjectData::Mesh(mesh_idx), false)
            } else {
                (ObjectData::Empty, false)
            }
        } else if let Some(cam) = cameras.get(&go.file_id) {
            let mut c = Camera::default();
            c.fov_y = cam.fov_deg.clamp(1.0, 179.0).to_radians();
            c.near = cam.near.max(1e-4);
            c.far = cam.far.max(c.near + 1.0);
            if cam.orthographic {
                c.ortho_scale = Some((cam.ortho_size * 2.0).max(0.01));
            }
            report.cameras_imported += 1;
            (ObjectData::Camera(c), true)
        } else if let Some(light) = lights.get(&go.file_id) {
            let mut l = Light::default();
            l.kind = match light.light_type {
                0 => LightKind::Spot { angle: light.spot_angle.clamp(1.0, 179.0).to_radians(), blend: 0.15 },
                1 => LightKind::Sun,
                2 => LightKind::Point,
                3 => LightKind::Area { size: 1.0 },
                _ => LightKind::Point,
            };
            l.color = light.color;
            l.power = light.intensity.max(0.0);
            if light.range > 0.0 && !matches!(l.kind, LightKind::Sun) {
                l.radius = (light.range * 0.01).clamp(0.01, 1.0);
            }
            let directional = matches!(l.kind, LightKind::Sun | LightKind::Spot { .. } | LightKind::Area { .. });
            report.lights_imported += 1;
            (ObjectData::Light(l), directional)
        } else {
            (ObjectData::Empty, false)
        };

        let mut obj = Object::new(&go.name, data);
        obj.visible = go.is_active;

        if let Some(&ti) = transform_by_go.get(&go.file_id) {
            let tr = &transforms[ti];
            let mut rot = unity_quat_to_polymour(tr.local_rot);
            if needs_forward_rot {
                // Unity cameras & directional/spot lights look along +Z (Polymour +Y);
                // Polymour cameras & lights look along local -Z with +Y up.
                rot = (rot * Quat::from_axis_angle(Vec3::X, FRAC_PI_2)).normalize();
            }
            obj.transform = Transform {
                location: unity_pos_to_polymour(tr.local_pos),
                rotation: rot,
                scale: unity_scale_to_polymour(tr.local_scale),
            };
        }

        // Resolve MeshRenderer material slots.
        if let Some(mr) = mesh_renderers.get(&go.file_id) {
            for mat_ref in &mr.materials {
                if let Some(mat_idx) = resolve_unity_material(&mut scene, mat_ref, assets, &mut material_cache, &mut report) {
                    obj.materials.push(mat_idx);
                }
            }
        }

        let is_camera = matches!(obj.data, ObjectData::Camera(_));
        let obj_idx = scene.add_object(obj);
        go_to_scene_obj.insert(go.file_id, obj_idx);
        report.objects_imported += 1;

        if is_camera {
            if first_camera_idx.is_none() {
                first_camera_idx = Some(obj_idx);
            }
            if go.tag == "MainCamera" && main_camera_idx.is_none() {
                main_camera_idx = Some(obj_idx);
            }
        }
    }

    // Wire up parent-child hierarchy via Transform m_Father / m_Children.
    for tr in &transforms {
        let Some(&child_obj_idx) = go_to_scene_obj.get(&tr.game_object_id) else {
            continue;
        };
        let father_tid = father_by_transform.get(&tr.file_id).copied().unwrap_or(tr.father_id);
        if father_tid == 0 {
            continue;
        }
        if let Some(&parent_go_id) = go_by_transform.get(&father_tid) {
            if let Some(&parent_obj_idx) = go_to_scene_obj.get(&parent_go_id) {
                if parent_obj_idx != child_obj_idx {
                    scene.objects[child_obj_idx].parent = Some(parent_obj_idx);
                }
            }
        }
    }

    // Record discovered MonoBehaviour scripts.
    for mb in mono_behaviours {
        let go_name = go_names.get(&mb.game_object_id).cloned().unwrap_or_else(|| format!("GameObject_{}", mb.game_object_id));
        let script_path = assets.and_then(|idx| idx.resolve(&mb.script_guid)).cloned();
        report.scripts_found.push(UnityScriptRef {
            game_object: go_name,
            script_guid: mb.script_guid,
            script_path,
            fields: mb.fields,
        });
    }

    scene.active_camera = main_camera_idx.or(first_camera_idx);
    scene.active_object = if scene.objects.is_empty() { None } else { Some(0) };

    (scene, report)
}

/// Import a Unity project directory by indexing `.meta` GUIDs and loading the
/// primary `.unity` scene (or first `.prefab` if no `.unity` scene exists).
pub fn import_unity_project(root: &Path) -> Result<(Scene, UnityImportReport), String> {
    if !root.exists() {
        return Err(format!("Unity project path does not exist: {}", root.display()));
    }
    let index = index_unity_project(root);

    let target_file = index
        .scenes
        .iter()
        .find(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("main") || s.eq_ignore_ascii_case("samplescene"))
        })
        .or_else(|| index.scenes.first())
        .or_else(|| index.prefabs.first())
        .cloned()
        .ok_or_else(|| format!("No .unity scene or .prefab files found under {}", root.display()))?;

    let yaml = fs::read_to_string(&target_file)
        .map_err(|e| format!("Failed to read Unity scene {}: {e}", target_file.display()))?;

    let (mut scene, report) = import_unity_yaml(&yaml, Some(&index));
    if let Some(stem) = target_file.file_stem().and_then(|s| s.to_str()) {
        scene.name = stem.to_string();
    }
    Ok((scene, report))
}

// ---------------------------------------------------------------------------
// Mesh & Material Resolution Helpers
// ---------------------------------------------------------------------------

fn resolve_unity_mesh(
    scene: &mut Scene,
    mesh_ref: &UnityFileRef,
    assets: Option<&UnityAssetIndex>,
    cache: &mut HashMap<String, usize>,
    report: &mut UnityImportReport,
) -> Option<usize> {
    let is_builtin = mesh_ref.guid.as_deref().is_none_or(is_builtin_guid);

    if is_builtin {
        let (name, mesh) = match mesh_ref.file_id {
            10202 => ("Unity_Cube", primitives::cube(1.0)),
            10207 => ("Unity_Sphere", primitives::uv_sphere(32, 16, 0.5)),
            10206 => ("Unity_Cylinder", primitives::cylinder(32, 0.5, 2.0)),
            10209 => ("Unity_Plane", primitives::grid(10, 10, 10.0)),
            10208 => ("Unity_Capsule", build_capsule_mesh(24, 6, 0.5, 2.0)),
            10210 => ("Unity_Quad", primitives::plane(1.0)),
            0 => return None,
            other => {
                report.warnings.push(format!("Unknown Unity built-in mesh fileID {other}"));
                return None;
            }
        };
        let key = format!("builtin:{}", mesh_ref.file_id);
        if let Some(&idx) = cache.get(&key) {
            return Some(idx);
        }
        let idx = scene.add_mesh(name, mesh);
        cache.insert(key, idx);
        return Some(idx);
    }

    let guid = mesh_ref.guid.as_ref()?;
    if let Some(&idx) = cache.get(guid) {
        return Some(idx);
    }

    let Some(index) = assets else {
        report.warnings.push(format!("Cannot resolve external mesh GUID {guid} without UnityAssetIndex"));
        return None;
    };
    let Some(path) = index.resolve(guid) else {
        report.warnings.push(format!("Mesh GUID {guid} not found in UnityAssetIndex"));
        return None;
    };

    let Some(format) = path.to_str().and_then(Format::from_path) else {
        report.warnings.push(format!("Unsupported mesh asset format: {}", path.display()));
        return None;
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            report.warnings.push(format!("Failed to read mesh {}: {e}", path.display()));
            return None;
        }
    };

    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let resolver = |rel: &str| fs::read(base_dir.join(rel)).ok();
    let imported = match io::import(&bytes, format, &resolver) {
        Ok(s) => s,
        Err(e) => {
            report.warnings.push(format!("Failed to import mesh {}: {e}", path.display()));
            return None;
        }
    };

    if imported.meshes.is_empty() {
        report.warnings.push(format!("Mesh asset {} contained no geometry", path.display()));
        return None;
    }

    let mut combined = Mesh::new();
    for m in &imported.meshes {
        combined.append(m);
    }
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Mesh");
    let idx = scene.add_mesh(name, combined);
    cache.insert(guid.clone(), idx);
    Some(idx)
}

fn resolve_unity_material(
    scene: &mut Scene,
    mat_ref: &UnityFileRef,
    assets: Option<&UnityAssetIndex>,
    cache: &mut HashMap<String, usize>,
    report: &mut UnityImportReport,
) -> Option<usize> {
    let guid = mat_ref.guid.as_ref()?;
    if is_builtin_guid(guid) {
        let key = format!("builtin_mat:{}", mat_ref.file_id);
        if let Some(&idx) = cache.get(&key) {
            return Some(idx);
        }
        let mut mat = Material::default();
        mat.name = "Default-Material".to_string();
        let idx = scene.add_material(mat);
        cache.insert(key, idx);
        report.materials_imported += 1;
        return Some(idx);
    }

    if let Some(&idx) = cache.get(guid) {
        return Some(idx);
    }

    let Some(index) = assets else {
        report.warnings.push(format!("Cannot resolve material GUID {guid} without UnityAssetIndex"));
        return None;
    };
    let Some(path) = index.resolve(guid) else {
        report.warnings.push(format!("Material GUID {guid} not found in UnityAssetIndex"));
        return None;
    };

    let yaml = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            report.warnings.push(format!("Failed to read material {}: {e}", path.display()));
            return None;
        }
    };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let parsed = parse_unity_material_detailed(&yaml, stem);
    let idx = scene.add_material(parsed.material);
    cache.insert(guid.clone(), idx);
    report.materials_imported += 1;
    Some(idx)
}

/// Build a closed, Z-up capsule mesh with given `radius` and `total_height`.
fn build_capsule_mesh(segments: u32, hemi_rings: u32, radius: f32, total_height: f32) -> Mesh {
    let segments = segments.max(6);
    let hemi_rings = hemi_rings.max(2);
    let cyl_half = ((total_height * 0.5) - radius).max(0.0);

    let mut m = Mesh::new();
    let bottom_pole = m.add_vertex(Vec3::new(0.0, 0.0, -(cyl_half + radius)));

    // Rings from bottom hemisphere equator to top hemisphere equator.
    let mut ring_starts: Vec<u32> = Vec::new();
    // Bottom hemisphere rings: r = 1..=hemi_rings (angle from -PI/2 to 0)
    for r in 1..=hemi_rings {
        let th = -FRAC_PI_2 + FRAC_PI_2 * (r as f32 / hemi_rings as f32);
        let z = -cyl_half + radius * th.sin();
        let rad = radius * th.cos();
        ring_starts.push(m.vertex_count() as u32);
        for s in 0..segments {
            let ph = TAU * s as f32 / segments as f32;
            m.add_vertex(Vec3::new(rad * ph.cos(), rad * ph.sin(), z));
        }
    }
    // Top hemisphere rings: r = 0..hemi_rings (angle from 0 to +PI/2)
    for r in 0..hemi_rings {
        let th = FRAC_PI_2 * (r as f32 / hemi_rings as f32);
        let z = cyl_half + radius * th.sin();
        let rad = radius * th.cos();
        ring_starts.push(m.vertex_count() as u32);
        for s in 0..segments {
            let ph = TAU * s as f32 / segments as f32;
            m.add_vertex(Vec3::new(rad * ph.cos(), rad * ph.sin(), z));
        }
    }
    let top_pole = m.add_vertex(Vec3::new(0.0, 0.0, cyl_half + radius));

    let total_rings = ring_starts.len();
    let v_at = |ring_idx: usize, s: u32| ring_starts[ring_idx] + (s % segments);
    let uv = |s: u32, v: f32| Vec2::new(s as f32 / segments as f32, v);

    // Bottom cap fan
    for s in 0..segments {
        let v1 = 1.0 / (total_rings as f32 + 1.0);
        m.faces.push(Face {
            verts: vec![bottom_pole, v_at(0, s + 1), v_at(0, s)],
            uvs: vec![uv(s, 0.0), uv(s + 1, v1), uv(s, v1)],
            smooth: true,
            material: 0,
        });
    }
    // Side quads
    for ri in 0..total_rings.saturating_sub(1) {
        let v0 = (ri as f32 + 1.0) / (total_rings as f32 + 1.0);
        let v1 = (ri as f32 + 2.0) / (total_rings as f32 + 1.0);
        for s in 0..segments {
            m.faces.push(Face {
                verts: vec![v_at(ri, s), v_at(ri, s + 1), v_at(ri + 1, s + 1), v_at(ri + 1, s)],
                uvs: vec![uv(s, v0), uv(s + 1, v0), uv(s + 1, v1), uv(s, v1)],
                smooth: true,
                material: 0,
            });
        }
    }
    // Top cap fan
    let last = total_rings - 1;
    let v_last = (total_rings as f32) / (total_rings as f32 + 1.0);
    for s in 0..segments {
        m.faces.push(Face {
            verts: vec![v_at(last, s), v_at(last, s + 1), top_pole],
            uvs: vec![uv(s, v_last), uv(s + 1, v_last), uv(s, 1.0)],
            smooth: true,
            material: 0,
        });
    }
    m
}

// ---------------------------------------------------------------------------
// Unity YAML Low-Level Parsers
// ---------------------------------------------------------------------------

/// Split a Unity multi-document YAML stream on `--- !u!<class_id> &<file_id>` headers.
fn split_unity_documents(yaml: &str) -> Vec<(u32, i64, &str)> {
    let mut headers: Vec<(usize, usize, u32, i64)> = Vec::new();
    let mut offset = 0usize;

    for line in yaml.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("--- !u!") {
            if let Some((class_str, after_amp)) = rest.split_once('&') {
                let class_id = class_str.trim().parse::<u32>().ok();
                let file_id_token = after_amp.split_whitespace().next().unwrap_or("");
                let file_id = file_id_token.parse::<i64>().ok();
                if let (Some(cid), Some(fid)) = (class_id, file_id) {
                    headers.push((offset, offset + line.len(), cid, fid));
                }
            }
        }
        offset += line.len();
    }

    let mut docs = Vec::with_capacity(headers.len());
    for i in 0..headers.len() {
        let (_, body_start, cid, fid) = headers[i];
        let body_end = if i + 1 < headers.len() { headers[i + 1].0 } else { yaml.len() };
        if body_start <= body_end {
            docs.push((cid, fid, &yaml[body_start..body_end]));
        }
    }
    docs
}

fn parse_game_object(file_id: i64, body: &str) -> RawGameObject {
    let mut go = RawGameObject {
        file_id,
        name: format!("GameObject_{file_id}"),
        is_active: true,
        tag: String::new(),
        components: Vec::new(),
    };
    let mut in_components = false;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if in_components {
            if let Some(item) = trimmed.strip_prefix("- ") {
                let r = parse_file_ref(item);
                if r.file_id != 0 {
                    go.components.push(r.file_id);
                }
                continue;
            } else {
                in_components = false;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("m_Name:") {
            let n = unquote(rest.trim());
            if !n.is_empty() {
                go.name = n;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_IsActive:") {
            go.is_active = rest.trim() != "0" && !rest.trim().eq_ignore_ascii_case("false");
        } else if let Some(rest) = trimmed.strip_prefix("m_TagString:") {
            go.tag = unquote(rest.trim());
        } else if trimmed.starts_with("m_Component:") {
            in_components = !trimmed.ends_with("[]");
        }
    }
    go
}

fn parse_transform(file_id: i64, body: &str) -> RawTransform {
    let mut tr = RawTransform {
        file_id,
        game_object_id: 0,
        local_pos: Vec3::ZERO,
        local_rot: Quat::IDENTITY,
        local_scale: Vec3::ONE,
        father_id: 0,
        children_ids: Vec::new(),
    };
    let mut in_children = false;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if in_children {
            if let Some(item) = trimmed.strip_prefix("- ") {
                let r = parse_file_ref(item);
                if r.file_id != 0 {
                    tr.children_ids.push(r.file_id);
                }
                continue;
            } else {
                in_children = false;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            tr.game_object_id = parse_file_ref(rest).file_id;
        } else if let Some(rest) = trimmed.strip_prefix("m_LocalPosition:") {
            if let Some(v) = parse_inline_vec3(rest) {
                tr.local_pos = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_LocalRotation:") {
            if let Some(q) = parse_inline_quat(rest) {
                tr.local_rot = q;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_LocalScale:") {
            if let Some(s) = parse_inline_vec3(rest) {
                tr.local_scale = s;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_Father:") {
            tr.father_id = parse_file_ref(rest).file_id;
        } else if trimmed.starts_with("m_Children:") {
            in_children = !trimmed.ends_with("[]");
        }
    }
    tr
}

fn parse_mesh_filter(body: &str) -> RawMeshFilter {
    let mut mf = RawMeshFilter { game_object_id: 0, mesh_ref: UnityFileRef::default() };
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            mf.game_object_id = parse_file_ref(rest).file_id;
        } else if let Some(rest) = trimmed.strip_prefix("m_Mesh:") {
            mf.mesh_ref = parse_file_ref(rest);
        }
    }
    mf
}

fn parse_mesh_renderer(body: &str) -> RawMeshRenderer {
    let mut mr = RawMeshRenderer { game_object_id: 0, materials: Vec::new() };
    let mut in_materials = false;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if in_materials {
            if let Some(item) = trimmed.strip_prefix("- ") {
                let r = parse_file_ref(item);
                if r.file_id != 0 || r.guid.is_some() {
                    mr.materials.push(r);
                }
                continue;
            } else {
                in_materials = false;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            mr.game_object_id = parse_file_ref(rest).file_id;
        } else if trimmed.starts_with("m_Materials:") {
            in_materials = !trimmed.ends_with("[]");
        }
    }
    mr
}

fn parse_light(body: &str) -> RawLight {
    let mut l = RawLight {
        game_object_id: 0,
        light_type: 2,
        color: Vec3::ONE,
        intensity: 1.0,
        range: 10.0,
        spot_angle: 30.0,
    };
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            l.game_object_id = parse_file_ref(rest).file_id;
        } else if let Some(rest) = trimmed.strip_prefix("m_Type:") {
            if let Ok(t) = rest.trim().parse::<i32>() {
                l.light_type = t;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_Color:") {
            if let Some([r, g, b, _]) = parse_inline_color(rest) {
                l.color = Vec3::new(r, g, b);
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_Intensity:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                l.intensity = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_Range:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                l.range = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("m_SpotAngle:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                l.spot_angle = v;
            }
        }
    }
    l
}

fn parse_camera(body: &str) -> RawCamera {
    let mut c = RawCamera {
        game_object_id: 0,
        fov_deg: 60.0,
        near: 0.3,
        far: 1000.0,
        orthographic: false,
        ortho_size: 5.0,
    };
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            c.game_object_id = parse_file_ref(rest).file_id;
        } else if let Some(rest) = trimmed.strip_prefix("field of view:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                c.fov_deg = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("near clip plane:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                c.near = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("far clip plane:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                c.far = v;
            }
        } else if let Some(rest) = trimmed.strip_prefix("orthographic:") {
            let v = rest.trim();
            c.orthographic = v == "1" || v.eq_ignore_ascii_case("true");
        } else if let Some(rest) = trimmed.strip_prefix("orthographic size:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                c.ortho_size = v;
            }
        }
    }
    c
}

const MONOBEHAVIOUR_INTERNAL_KEYS: &[&str] = &[
    "MonoBehaviour",
    "serializedVersion",
    "m_ObjectHideFlags",
    "m_CorrespondingSourceObject",
    "m_PrefabInstance",
    "m_PrefabAsset",
    "m_GameObject",
    "m_Enabled",
    "m_EditorHideFlags",
    "m_Script",
    "m_Name",
    "m_EditorClassIdentifier",
];

fn parse_mono_behaviour(body: &str) -> RawMonoBehaviour {
    let mut mb = RawMonoBehaviour { game_object_id: 0, script_guid: String::new(), fields: Vec::new() };
    let mut base_indent: Option<usize> = None;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "MonoBehaviour:" {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if base_indent.is_none() {
            base_indent = Some(indent);
        }
        if let Some(rest) = trimmed.strip_prefix("m_GameObject:") {
            mb.game_object_id = parse_file_ref(rest).file_id;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("m_Script:") {
            if let Some(g) = parse_file_ref(rest).guid {
                mb.script_guid = g;
            }
            continue;
        }
        // Only record top-level serialized fields on the MonoBehaviour.
        if Some(indent) == base_indent && !trimmed.starts_with('-') {
            if let Some((key, _)) = trimmed.split_once(':') {
                let k = key.trim();
                if !k.is_empty() && !MONOBEHAVIOUR_INTERNAL_KEYS.contains(&k) {
                    mb.fields.push(k.to_string());
                }
            }
        }
    }
    mb
}

// ---------------------------------------------------------------------------
// Inline YAML Flow-Mapping Parsers
// ---------------------------------------------------------------------------

fn parse_file_ref(s: &str) -> UnityFileRef {
    let mut out = UnityFileRef::default();
    let Some(start) = s.find('{') else {
        return out;
    };
    let Some(end) = s[start..].find('}') else {
        return out;
    };
    let inner = &s[start + 1..start + end];
    for part in inner.split(',') {
        let Some((k, v)) = part.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "fileID" => {
                if let Ok(id) = val.parse::<i64>() {
                    out.file_id = id;
                }
            }
            "guid" => {
                let g = unquote(val).to_ascii_lowercase();
                if !g.is_empty() {
                    out.guid = Some(g);
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_inline_vec3(s: &str) -> Option<Vec3> {
    let inner = extract_braces(s)?;
    let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
    let mut any = false;
    for part in inner.split(',') {
        let Some((k, v)) = part.split_once(':') else {
            continue;
        };
        let Ok(val) = v.trim().parse::<f32>() else {
            continue;
        };
        match k.trim() {
            "x" => {
                x = val;
                any = true;
            }
            "y" => {
                y = val;
                any = true;
            }
            "z" => {
                z = val;
                any = true;
            }
            _ => {}
        }
    }
    any.then_some(Vec3::new(x, y, z))
}

fn parse_inline_quat(s: &str) -> Option<Quat> {
    let inner = extract_braces(s)?;
    let (mut x, mut y, mut z, mut w) = (0.0f32, 0.0f32, 0.0f32, 1.0f32);
    let mut any = false;
    for part in inner.split(',') {
        let Some((k, v)) = part.split_once(':') else {
            continue;
        };
        let Ok(val) = v.trim().parse::<f32>() else {
            continue;
        };
        match k.trim() {
            "x" => {
                x = val;
                any = true;
            }
            "y" => {
                y = val;
                any = true;
            }
            "z" => {
                z = val;
                any = true;
            }
            "w" => {
                w = val;
                any = true;
            }
            _ => {}
        }
    }
    any.then(|| Quat { x, y, z, w }.normalize())
}

fn parse_inline_color(s: &str) -> Option<[f32; 4]> {
    let inner = extract_braces(s)?;
    let (mut r, mut g, mut b, mut a) = (0.0f32, 0.0f32, 0.0f32, 1.0f32);
    let mut any = false;
    for part in inner.split(',') {
        let Some((k, v)) = part.split_once(':') else {
            continue;
        };
        let Ok(val) = v.trim().parse::<f32>() else {
            continue;
        };
        match k.trim() {
            "r" => {
                r = val;
                any = true;
            }
            "g" => {
                g = val;
                any = true;
            }
            "b" => {
                b = val;
                any = true;
            }
            "a" => {
                a = val;
                any = true;
            }
            _ => {}
        }
    }
    any.then_some([r, g, b, a])
}

fn extract_braces(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s[start..].find('}')?;
    Some(&s[start + 1..start + end])
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2) || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2) {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn is_zero_guid(guid: &str) -> bool {
    guid.is_empty() || guid.bytes().all(|b| b == b'0')
}

fn is_builtin_guid(guid: &str) -> bool {
    let g = guid.trim().to_ascii_lowercase();
    is_zero_guid(&g) || g == "0000000000000000e000000000000000" || g == "0000000000000000f000000000000000"
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coord_and_quaternion_conversion() {
        // Basis vectors: Unity (+X right, +Y up, +Z forward) -> Polymour (+X right, +Y forward, +Z up)
        assert_eq!(unity_pos_to_polymour(Vec3::X), Vec3::X);
        assert_eq!(unity_pos_to_polymour(Vec3::Y), Vec3::Z);
        assert_eq!(unity_pos_to_polymour(Vec3::Z), Vec3::Y);
        assert_eq!(unity_scale_to_polymour(Vec3::new(1.0, 2.0, 3.0)), Vec3::new(1.0, 3.0, 2.0));

        // Identity quaternion preserves basis
        let id = unity_quat_to_polymour(Quat::IDENTITY);
        assert!(id.rotate(Vec3::X).approx_eq(Vec3::X, 1e-5));
        assert!(id.rotate(Vec3::Y).approx_eq(Vec3::Y, 1e-5));
        assert!(id.rotate(Vec3::Z).approx_eq(Vec3::Z, 1e-5));

        // +90 deg yaw about Unity +Y (up) turns Unity +Z (forward) -> +X (right).
        // In Polymour, +Y (forward) must rotate -> +X (right), while +Z (up) stays +Z.
        let s = (core::f32::consts::PI * 0.25).sin();
        let c = (core::f32::consts::PI * 0.25).cos();
        let unity_yaw_90 = Quat { x: 0.0, y: s, z: 0.0, w: c };
        let poly_yaw_90 = unity_quat_to_polymour(unity_yaw_90);
        assert!(poly_yaw_90.rotate(Vec3::Y).approx_eq(Vec3::X, 1e-5));
        assert!(poly_yaw_90.rotate(Vec3::X).approx_eq(-Vec3::Y, 1e-5));
        assert!(poly_yaw_90.rotate(Vec3::Z).approx_eq(Vec3::Z, 1e-5));

        // General equivariance test: P(q_u * v) == q_p * P(v) for arbitrary axis/angle.
        let q_u = Quat::from_axis_angle(Vec3::new(0.3, 0.7, -0.5), 1.23);
        let q_p = unity_quat_to_polymour(q_u);
        for v in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.5, -2.0, 0.75)] {
            let lhs = q_p.rotate(unity_pos_to_polymour(v));
            let rhs = unity_pos_to_polymour(q_u.rotate(v));
            assert!(lhs.approx_eq(rhs, 1e-5), "mismatch for {v:?}: lhs={lhs:?} rhs={rhs:?}");
        }

        // Composition preservation: convert(q1 * q2) == convert(q1) * convert(q2)
        let q1 = Quat::from_axis_angle(Vec3::Y, 0.6);
        let q2 = Quat::from_axis_angle(Vec3::X, -0.4);
        let composed_direct = unity_quat_to_polymour(q1 * q2);
        let composed_after = unity_quat_to_polymour(q1) * unity_quat_to_polymour(q2);
        let probe = Vec3::new(1.0, 2.0, 3.0);
        assert!(composed_direct.rotate(probe).approx_eq(composed_after.rotate(probe), 1e-5));
    }

    #[test]
    fn parse_standard_and_urp_materials() {
        let standard_yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!21 &2100000
Material:
  m_Name: BrushedMetal
  m_SavedProperties:
    m_TexEnvs:
    - _MainTex:
        m_Texture: {fileID: 2800000, guid: aaaa1111bbbb2222cccc3333dddd4444, type: 3}
        m_Scale: {x: 1, y: 1}
        m_Offset: {x: 0, y: 0}
    - _BumpMap:
        m_Texture: {fileID: 2800000, guid: 99998888777766665555444433332222, type: 3}
    m_Floats:
    - _Glossiness: 0.75
    - _Metallic: 0.9
    m_Colors:
    - _Color: {r: 0.7, g: 0.72, b: 0.75, a: 1}
    - _EmissionColor: {r: 0, g: 0, b: 0, a: 1}
"#;
        let std_parsed = parse_unity_material_detailed(standard_yaml, "BrushedMetal");
        assert_eq!(std_parsed.material.name, "BrushedMetal");
        assert!((std_parsed.material.base_color[0] - 0.7).abs() < 1e-5);
        assert!((std_parsed.material.metallic - 0.9).abs() < 1e-5);
        assert!((std_parsed.material.roughness - 0.25).abs() < 1e-5);
        assert_eq!(std_parsed.material.emission_strength, 0.0);
        assert_eq!(std_parsed.textures.main_tex.as_deref(), Some("aaaa1111bbbb2222cccc3333dddd4444"));
        assert_eq!(std_parsed.textures.bump_map.as_deref(), Some("99998888777766665555444433332222"));

        let urp_yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!21 &2100000
Material:
  m_Name: NeonCore
  m_SavedProperties:
    m_TexEnvs:
    - _BaseMap:
        m_Texture: {fileID: 2800000, guid: 11112222333344445555666677778888, type: 3}
    - _MetallicGlossMap:
        m_Texture: {fileID: 2800000, guid: ffffeeeebbbbccccddddaaaa00001111, type: 3}
    m_Floats:
    - _Metallic: 0.2
    - _Smoothness: 0.8
    m_Colors:
    - _BaseColor: {r: 0.1, g: 0.8, b: 0.9, a: 1}
    - _EmissionColor: {r: 0.0, g: 2.0, b: 4.0, a: 1}
"#;
        let urp_parsed = parse_unity_material_detailed(urp_yaml, "");
        assert_eq!(urp_parsed.material.name, "NeonCore");
        assert!((urp_parsed.material.base_color[1] - 0.8).abs() < 1e-5);
        assert!((urp_parsed.material.metallic - 0.2).abs() < 1e-5);
        assert!((urp_parsed.material.roughness - 0.2).abs() < 1e-5);
        assert!((urp_parsed.material.emission_strength - 4.0).abs() < 1e-5);
        assert!(urp_parsed.material.emission.approx_eq(Vec3::new(0.0, 0.5, 1.0), 1e-5));
        assert_eq!(urp_parsed.textures.base_map.as_deref(), Some("11112222333344445555666677778888"));
        assert_eq!(urp_parsed.textures.metallic_gloss_map.as_deref(), Some("ffffeeeebbbbccccddddaaaa00001111"));

        // Direct `parse_unity_material` returns the same Material.
        assert_eq!(parse_unity_material(urp_yaml, ""), urp_parsed.material);
    }

    #[test]
    fn import_full_unity_yaml_scene() {
        let scene_yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100
GameObject:
  m_Component:
  - component: {fileID: 101}
  - component: {fileID: 102}
  m_Name: Main Camera
  m_TagString: MainCamera
  m_IsActive: 1
--- !u!4 &101
Transform:
  m_GameObject: {fileID: 100}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalPosition: {x: 0, y: 2, z: -10}
  m_LocalScale: {x: 1, y: 1, z: 1}
  m_Children: []
  m_Father: {fileID: 0}
--- !u!20 &102
Camera:
  m_GameObject: {fileID: 100}
  field of view: 75
  near clip plane: 0.25
  far clip plane: 500
  orthographic: 0
--- !u!1 &200
GameObject:
  m_Component:
  - component: {fileID: 201}
  - component: {fileID: 202}
  - component: {fileID: 203}
  - component: {fileID: 204}
  m_Name: PlayerRoot
  m_IsActive: 1
--- !u!4 &201
Transform:
  m_GameObject: {fileID: 200}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalPosition: {x: 1, y: 3, z: 5}
  m_LocalScale: {x: 1, y: 1, z: 1}
  m_Children:
  - {fileID: 301}
  m_Father: {fileID: 0}
--- !u!33 &202
MeshFilter:
  m_GameObject: {fileID: 200}
  m_Mesh: {fileID: 10202, guid: 0000000000000000e000000000000000, type: 0}
--- !u!23 &203
MeshRenderer:
  m_GameObject: {fileID: 200}
  m_Materials:
  - {fileID: 10303, guid: 0000000000000000f000000000000000, type: 0}
--- !u!114 &204
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_GameObject: {fileID: 200}
  m_Enabled: 1
  m_Script: {fileID: 11500000, guid: deadbeef000011112222333344445555, type: 3}
  m_Name:
  m_EditorClassIdentifier:
  moveSpeed: 6.5
  jumpForce: 8.0
--- !u!1 &300
GameObject:
  m_Component:
  - component: {fileID: 301}
  - component: {fileID: 302}
  m_Name: HeadSphere
  m_IsActive: 1
--- !u!4 &301
Transform:
  m_GameObject: {fileID: 300}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalPosition: {x: 0, y: 1.5, z: 0}
  m_LocalScale: {x: 0.5, y: 0.5, z: 0.5}
  m_Children: []
  m_Father: {fileID: 201}
--- !u!33 &302
MeshFilter:
  m_GameObject: {fileID: 300}
  m_Mesh: {fileID: 10207, guid: 0000000000000000e000000000000000, type: 0}
--- !u!1 &400
GameObject:
  m_Component:
  - component: {fileID: 401}
  - component: {fileID: 402}
  m_Name: Floor
  m_IsActive: 1
--- !u!4 &401
Transform:
  m_GameObject: {fileID: 400}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalPosition: {x: 0, y: 0, z: 0}
  m_LocalScale: {x: 2, y: 1, z: 2}
  m_Children: []
  m_Father: {fileID: 0}
--- !u!33 &402
MeshFilter:
  m_GameObject: {fileID: 400}
  m_Mesh: {fileID: 10209, guid: 0000000000000000e000000000000000, type: 0}
--- !u!1 &500
GameObject:
  m_Component:
  - component: {fileID: 501}
  - component: {fileID: 502}
  m_Name: SunLight
  m_IsActive: 1
--- !u!4 &501
Transform:
  m_GameObject: {fileID: 500}
  m_LocalRotation: {x: 0.40821788, y: -0.23456968, z: 0.10938163, w: 0.8754261}
  m_LocalPosition: {x: 0, y: 10, z: 0}
  m_LocalScale: {x: 1, y: 1, z: 1}
  m_Children: []
  m_Father: {fileID: 0}
--- !u!108 &502
Light:
  m_GameObject: {fileID: 500}
  m_Type: 1
  m_Color: {r: 1, g: 0.95, b: 0.84, a: 1}
  m_Intensity: 2.0
  m_Range: 10
--- !u!1 &600
GameObject:
  m_Component:
  - component: {fileID: 601}
  - component: {fileID: 602}
  m_Name: LampPoint
  m_IsActive: 0
--- !u!4 &601
Transform:
  m_GameObject: {fileID: 600}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalPosition: {x: 2, y: 4, z: -1}
  m_LocalScale: {x: 1, y: 1, z: 1}
  m_Children: []
  m_Father: {fileID: 0}
--- !u!108 &602
Light:
  m_GameObject: {fileID: 600}
  m_Type: 2
  m_Color: {r: 0.2, g: 0.6, b: 1.0, a: 1}
  m_Intensity: 5.0
  m_Range: 15
"#;

        let (scene, report) = import_unity_yaml(scene_yaml, None);
        assert_eq!(report.objects_imported, 6);
        assert_eq!(report.meshes_imported, 3);
        assert_eq!(report.lights_imported, 2);
        assert_eq!(report.cameras_imported, 1);
        assert_eq!(report.materials_imported, 1);
        assert!(report.warnings.is_empty(), "unexpected warnings: {:?}", report.warnings);

        // Active camera check
        let cam_idx = scene.find_object("Main Camera").expect("Main Camera");
        assert_eq!(scene.active_camera, Some(cam_idx));
        assert!(scene.objects[cam_idx].transform.location.approx_eq(Vec3::new(0.0, -10.0, 2.0), 1e-5));
        if let ObjectData::Camera(cam) = scene.objects[cam_idx].data {
            assert!((cam.fov_y - 75.0f32.to_radians()).abs() < 1e-5);
            assert!((cam.near - 0.25).abs() < 1e-5);
            assert!((cam.far - 500.0).abs() < 1e-5);
            assert!(cam.ortho_scale.is_none());
        } else {
            panic!("Main Camera should have Camera data");
        }

        // Parent-child hierarchy check
        let player_idx = scene.find_object("PlayerRoot").expect("PlayerRoot");
        let head_idx = scene.find_object("HeadSphere").expect("HeadSphere");
        assert_eq!(scene.objects[player_idx].parent, None);
        assert_eq!(scene.objects[head_idx].parent, Some(player_idx));
        assert!(scene.objects[player_idx].transform.location.approx_eq(Vec3::new(1.0, 5.0, 3.0), 1e-5));
        assert!(scene.objects[head_idx].transform.location.approx_eq(Vec3::new(0.0, 0.0, 1.5), 1e-5));

        // Lights check
        let sun_idx = scene.find_object("SunLight").expect("SunLight");
        if let ObjectData::Light(l) = scene.objects[sun_idx].data {
            assert_eq!(l.kind, LightKind::Sun);
            assert!((l.power - 2.0).abs() < 1e-5);
        } else {
            panic!("SunLight should be Light");
        }
        let lamp_idx = scene.find_object("LampPoint").expect("LampPoint");
        assert!(!scene.objects[lamp_idx].visible);
        if let ObjectData::Light(l) = scene.objects[lamp_idx].data {
            assert_eq!(l.kind, LightKind::Point);
            assert!((l.power - 5.0).abs() < 1e-5);
        } else {
            panic!("LampPoint should be Light");
        }

        // MonoBehaviour script discovery
        assert_eq!(report.scripts_found.len(), 1);
        let script = &report.scripts_found[0];
        assert_eq!(script.game_object, "PlayerRoot");
        assert_eq!(script.script_guid, "deadbeef000011112222333344445555");
        assert_eq!(script.fields, vec!["moveSpeed".to_string(), "jumpForce".to_string()]);
    }

    #[test]
    fn import_unity_project_end_to_end_with_meta_guids() {
        let unique = format!(
            "sex3d_unity_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let assets = root.join("Assets");
        fs::create_dir_all(assets.join("Scenes")).unwrap();
        fs::create_dir_all(assets.join("Materials")).unwrap();
        fs::create_dir_all(assets.join("Models")).unwrap();
        fs::create_dir_all(assets.join("Scripts")).unwrap();

        let mat_guid = "11111111222222223333333344444444";
        let obj_guid = "aaaaaaaabbbbbbbbccccccccdddddddd";
        let cs_guid = "99999999888888887777777766666666";

        // Write .mat + .mat.meta
        let mat_path = assets.join("Materials/RedPlastic.mat");
        fs::write(
            &mat_path,
            "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: RedPlastic\n  m_SavedProperties:\n    m_Floats:\n    - _Metallic: 0.1\n    - _Smoothness: 0.7\n    m_Colors:\n    - _BaseColor: {r: 0.9, g: 0.1, b: 0.1, a: 1}\n",
        )
        .unwrap();
        fs::write(assets.join("Materials/RedPlastic.mat.meta"), format!("fileFormatVersion: 2\nguid: {mat_guid}\n")).unwrap();

        // Write .obj + .obj.meta (a single triangle)
        let obj_path = assets.join("Models/Tri.obj");
        fs::write(&obj_path, "o Tri\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        fs::write(assets.join("Models/Tri.obj.meta"), format!("fileFormatVersion: 2\nguid: {obj_guid}\n")).unwrap();

        // Write .cs + .cs.meta
        let cs_path = assets.join("Scripts/Rotator.cs");
        fs::write(&cs_path, "public class Rotator : MonoBehaviour { public float speed = 10f; }\n").unwrap();
        fs::write(assets.join("Scripts/Rotator.cs.meta"), format!("fileFormatVersion: 2\nguid: {cs_guid}\n")).unwrap();

        // Write .unity scene referencing all three by GUID
        let scene_path = assets.join("Scenes/Main.unity");
        fs::write(
            &scene_path,
            format!(
                r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &10
GameObject:
  m_Component:
  - component: {{fileID: 11}}
  - component: {{fileID: 12}}
  - component: {{fileID: 13}}
  - component: {{fileID: 14}}
  m_Name: CustomTri
  m_IsActive: 1
--- !u!4 &11
Transform:
  m_GameObject: {{fileID: 10}}
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 2, y: 1, z: 3}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
  m_Children: []
  m_Father: {{fileID: 0}}
--- !u!33 &12
MeshFilter:
  m_GameObject: {{fileID: 10}}
  m_Mesh: {{fileID: 4300000, guid: {obj_guid}, type: 3}}
--- !u!23 &13
MeshRenderer:
  m_GameObject: {{fileID: 10}}
  m_Materials:
  - {{fileID: 2100000, guid: {mat_guid}, type: 2}}
--- !u!114 &14
MonoBehaviour:
  m_GameObject: {{fileID: 10}}
  m_Script: {{fileID: 11500000, guid: {cs_guid}, type: 3}}
  speed: 10
"#
            ),
        )
        .unwrap();

        // Verify indexer directly
        let idx = index_unity_project(&root);
        assert_eq!(idx.scenes.len(), 1);
        assert_eq!(idx.materials.len(), 1);
        assert_eq!(idx.meshes.len(), 1);
        assert_eq!(idx.scripts.len(), 1);
        assert_eq!(idx.resolve(mat_guid), Some(&mat_path));
        assert_eq!(idx.resolve(obj_guid), Some(&obj_path));
        assert_eq!(idx.resolve(cs_guid), Some(&cs_path));

        // Verify full end-to-end project import
        let (scene, report) = import_unity_project(&root).expect("project import should succeed");
        assert_eq!(scene.name, "Main");
        assert_eq!(report.objects_imported, 1);
        assert_eq!(report.meshes_imported, 1);
        assert_eq!(report.materials_imported, 1);
        assert!(report.warnings.is_empty(), "warnings: {:?}", report.warnings);

        let tri_idx = scene.find_object("CustomTri").expect("CustomTri object");
        let tri_obj = &scene.objects[tri_idx];
        assert!(tri_obj.transform.location.approx_eq(Vec3::new(2.0, 3.0, 1.0), 1e-5));
        assert_eq!(tri_obj.materials.len(), 1);
        let mat = &scene.materials[tri_obj.materials[0]];
        assert_eq!(mat.name, "RedPlastic");
        assert!((mat.base_color[0] - 0.9).abs() < 1e-5);
        assert!((mat.roughness - 0.3).abs() < 1e-5);

        if let ObjectData::Mesh(mi) = tri_obj.data {
            assert_eq!(scene.meshes[mi].vertex_count(), 3);
            assert_eq!(scene.meshes[mi].faces.len(), 1);
        } else {
            panic!("CustomTri should have Mesh data");
        }

        assert_eq!(report.scripts_found.len(), 1);
        assert_eq!(report.scripts_found[0].script_path.as_ref(), Some(&cs_path));
        assert_eq!(report.scripts_found[0].fields, vec!["speed".to_string()]);

        let _ = fs::remove_dir_all(&root);
    }
}

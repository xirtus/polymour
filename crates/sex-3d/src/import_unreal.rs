// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust Unreal Engine project, T3D level, and binary `.uasset`/`.umap` importer.
//!
//! Converts Unreal Engine's Left-Handed Z-Up centimetre coordinate system into
//! Polymour's Right-Handed Z-Up metre coordinate system, scans `.uproject` and
//! `Config/*.ini` files, imports Unreal T3D text level exports, and parses
//! binary UE4/UE5 `.uasset`/`.umap` package headers (`FPackageFileSummary`,
//! `NameMap`, `ImportMap`, `ExportMap`) with zero external Unreal dependencies.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::math::{Quat, Vec3};
use crate::mesh::Mesh;
use crate::primitives;
use crate::scene::{Camera, Light, LightKind, Material, Object, ObjectData, Scene, Transform};

// ============================================================================
// 1. Coordinate & Unit Conversion (Unreal LH Z-Up cm -> Polymour RH Z-Up m)
// ============================================================================

/// Convert an Unreal Engine position in centimetres (Left-Handed, +X forward,
/// +Y right, +Z up) to Polymour metres (Right-Handed, +X forward, -Y right /
/// +Y left, +Z up).
pub fn unreal_pos_to_polymour(cm: Vec3) -> Vec3 {
    Vec3::new(cm.x * 0.01, -cm.y * 0.01, cm.z * 0.01)
}

/// Convert an Unreal Engine `FRotator(Pitch, Yaw, Roll)` in degrees (LH Z-up)
/// into a Polymour unit [`Quat`] (RH Z-up).
///
/// Under the Y-reflection `M = diag(1, -1, 1)` mapping Unreal LH to Polymour RH:
/// - Yaw (+Z, clockwise from above in LH: +X -> +Y) becomes `-yaw` around +Z in RH.
/// - Pitch (+Y, nose up in LH: +X -> +Z) becomes `-pitch` around +Y in RH.
/// - Roll (+X, right wing down in LH: +Z -> +Y) becomes `+roll` around +X in RH.
///
/// Intrinsic Z-Y-X composition (`Yaw * Pitch * Roll`) is preserved under `M R M`.
pub fn unreal_rot_deg_to_polymour(pitch: f32, yaw: f32, roll: f32) -> Quat {
    let q_yaw = Quat::from_axis_angle(Vec3::Z, -yaw.to_radians());
    let q_pitch = Quat::from_axis_angle(Vec3::Y, -pitch.to_radians());
    let q_roll = Quat::from_axis_angle(Vec3::X, roll.to_radians());
    (q_yaw * q_pitch * q_roll).normalize()
}

/// Convert an Unreal Engine 3D scale vector to Polymour scale.
pub fn unreal_scale_to_polymour(s: Vec3) -> Vec3 {
    s
}

// ============================================================================
// 2. `.uproject` & `Config/*.ini` Scanner
// ============================================================================

/// Plugin reference from a `.uproject` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnrealPluginRef {
    pub name: String,
    pub enabled: bool,
}

/// C++ / runtime module reference from a `.uproject` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnrealModuleRef {
    pub name: String,
    pub module_type: String,
    pub loading_phase: String,
}

/// Action input binding from `Config/DefaultInput.ini` (`+ActionMappings=...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputActionMapping {
    pub action_name: String,
    pub key: String,
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub cmd: bool,
}

/// Axis input binding from `Config/DefaultInput.ini` (`+AxisMappings=...`).
#[derive(Clone, Debug, PartialEq)]
pub struct InputAxisMapping {
    pub axis_name: String,
    pub key: String,
    pub scale: f32,
}

/// Metadata and asset inventory extracted from an Unreal Engine project root.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnrealProjectInfo {
    pub project_name: String,
    pub project_file: Option<PathBuf>,
    pub file_version: u32,
    pub engine_association: String,
    pub plugins: Vec<UnrealPluginRef>,
    pub modules: Vec<UnrealModuleRef>,
    pub game_default_map: Option<String>,
    pub action_mappings: Vec<InputActionMapping>,
    pub axis_mappings: Vec<InputAxisMapping>,
    pub umap_files: Vec<PathBuf>,
    pub uasset_files: Vec<PathBuf>,
    pub t3d_files: Vec<PathBuf>,
    pub mesh_files: Vec<PathBuf>,
}

/// Scan an Unreal Engine project directory for its `.uproject`, `Config/*.ini`,
/// and `Content/` asset inventory.
pub fn scan_unreal_project(root: &Path) -> Result<UnrealProjectInfo, String> {
    if !root.exists() {
        return Err(format!("Unreal project root does not exist: {}", root.display()));
    }
    if !root.is_dir() {
        return Err(format!("Unreal project root is not a directory: {}", root.display()));
    }

    let mut info = UnrealProjectInfo::default();
    info.project_name = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("UnrealProject")
        .to_string();

    // Locate first *.uproject in root.
    let mut uproject_files: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(root)
        .map_err(|e| format!("Failed to read project directory {}: {e}", root.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("uproject"))
        {
            uproject_files.push(path);
        }
    }
    uproject_files.sort();

    if let Some(uproject_path) = uproject_files.into_iter().next() {
        if let Some(stem) = uproject_path.file_stem().and_then(|s| s.to_str()) {
            info.project_name = stem.to_string();
        }
        let raw = fs::read_to_string(&uproject_path)
            .map_err(|e| format!("Failed to read {}: {e}", uproject_path.display()))?;
        parse_uproject_json(&raw, &mut info)?;
        info.project_file = Some(uproject_path);
    }

    // Parse Config/DefaultEngine.ini
    let engine_ini = root.join("Config").join("DefaultEngine.ini");
    if engine_ini.is_file() {
        if let Ok(content) = fs::read_to_string(&engine_ini) {
            info.game_default_map = parse_default_engine_ini(&content);
        }
    }

    // Parse Config/DefaultInput.ini
    let input_ini = root.join("Config").join("DefaultInput.ini");
    if input_ini.is_file() {
        if let Ok(content) = fs::read_to_string(&input_ini) {
            let (actions, axes) = parse_default_input_ini(&content);
            info.action_mappings = actions;
            info.axis_mappings = axes;
        }
    }

    // Recursively index Content/
    let content_dir = root.join("Content");
    if content_dir.is_dir() {
        index_content_dir(&content_dir, &mut info);
        info.umap_files.sort();
        info.uasset_files.sort();
        info.t3d_files.sort();
        info.mesh_files.sort();
    }

    Ok(info)
}

fn parse_uproject_json(json_str: &str, info: &mut UnrealProjectInfo) -> Result<(), String> {
    let val: serde_json::Value = serde_json::from_str(json_str)
        .map_err(|e| format!("Invalid .uproject JSON: {e}"))?;

    if let Some(fv) = val.get("FileVersion").and_then(|v| v.as_u64()) {
        info.file_version = fv as u32;
    }
    if let Some(ea) = val.get("EngineAssociation").and_then(|v| v.as_str()) {
        info.engine_association = ea.to_string();
    }
    if let Some(plugins) = val.get("Plugins").and_then(|v| v.as_array()) {
        for p in plugins {
            let name = p
                .get("Name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let enabled = p.get("Enabled").and_then(|v| v.as_bool()).unwrap_or(false);
            if !name.is_empty() {
                info.plugins.push(UnrealPluginRef { name, enabled });
            }
        }
    }
    if let Some(modules) = val.get("Modules").and_then(|v| v.as_array()) {
        for m in modules {
            let name = m
                .get("Name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let module_type = m
                .get("Type")
                .and_then(|v| v.as_str())
                .unwrap_or("Runtime")
                .to_string();
            let loading_phase = m
                .get("LoadingPhase")
                .and_then(|v| v.as_str())
                .unwrap_or("Default")
                .to_string();
            if !name.is_empty() {
                info.modules.push(UnrealModuleRef {
                    name,
                    module_type,
                    loading_phase,
                });
            }
        }
    }
    Ok(())
}

fn parse_default_engine_ini(content: &str) -> Option<String> {
    let mut fallback: Option<String> = None;
    let mut in_game_maps = false;
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_game_maps = line.contains("GameMapsSettings");
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == "GameDefaultMap" {
                let cleaned = v.trim().trim_matches('"').to_string();
                if !cleaned.is_empty() {
                    if in_game_maps {
                        return Some(cleaned);
                    }
                    if fallback.is_none() {
                        fallback = Some(cleaned);
                    }
                }
            }
        }
    }
    fallback
}

fn parse_default_input_ini(content: &str) -> (Vec<InputActionMapping>, Vec<InputAxisMapping>) {
    let mut actions = Vec::new();
    let mut axes = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("+ActionMappings=")
            .or_else(|| line.strip_prefix("ActionMappings="))
        {
            let fields = parse_paren_kv(rest);
            if let (Some(action_name), Some(key)) = (fields.get("ActionName"), fields.get("Key")) {
                actions.push(InputActionMapping {
                    action_name: unquote(action_name),
                    key: unquote(key),
                    shift: parse_ue_bool(fields.get("bShift").map(String::as_str)),
                    ctrl: parse_ue_bool(fields.get("bCtrl").map(String::as_str)),
                    alt: parse_ue_bool(fields.get("bAlt").map(String::as_str)),
                    cmd: parse_ue_bool(fields.get("bCmd").map(String::as_str)),
                });
            }
        } else if let Some(rest) = line
            .strip_prefix("+AxisMappings=")
            .or_else(|| line.strip_prefix("AxisMappings="))
        {
            let fields = parse_paren_kv(rest);
            if let (Some(axis_name), Some(key)) = (fields.get("AxisName"), fields.get("Key")) {
                let scale = fields
                    .get("Scale")
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(1.0);
                axes.push(InputAxisMapping {
                    axis_name: unquote(axis_name),
                    key: unquote(key),
                    scale,
                });
            }
        }
    }
    (actions, axes)
}

fn index_content_dir(dir: &Path, info: &mut UnrealProjectInfo) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            index_content_dir(&path, info);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase());
            match ext.as_deref() {
                Some("umap") => info.umap_files.push(path),
                Some("uasset") => info.uasset_files.push(path),
                Some("t3d") => info.t3d_files.push(path),
                Some("fbx" | "glb" | "obj") => info.mesh_files.push(path),
                _ => {}
            }
        }
    }
}

// ============================================================================
// 3. Unreal T3D Text Level / Actor Importer
// ============================================================================

/// Reference to a Blueprint actor discovered during T3D level import.
#[derive(Clone, Debug, PartialEq)]
pub struct BlueprintActorRef {
    pub name: String,
    pub class_path: String,
    pub location: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

/// Summary report produced when importing Unreal T3D levels or projects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnrealImportReport {
    pub actors_imported: usize,
    pub meshes_created: usize,
    pub lights_created: usize,
    pub cameras_created: usize,
    pub materials_created: usize,
    pub blueprint_actors: Vec<BlueprintActorRef>,
    pub uasset_summaries: Vec<UassetSummary>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default)]
struct ParsedT3dActor {
    class_path: String,
    name: String,
    actor_label: Option<String>,
    location_cm: Option<Vec3>,
    rotation_deg: Option<(f32, f32, f32)>,
    scale: Option<Vec3>,
    static_mesh: Option<String>,
    light_kind: Option<T3dLightType>,
    light_intensity: Option<f32>,
    light_color: Option<Vec3>,
    attenuation_radius_cm: Option<f32>,
    source_radius_cm: Option<f32>,
    outer_cone_angle_deg: Option<f32>,
    inner_cone_angle_deg: Option<f32>,
    is_camera: bool,
    fov_deg: Option<f32>,
    ortho_width_cm: Option<f32>,
    is_ortho: bool,
    override_materials: Vec<(usize, String)>,
    mat_base_color: Option<[f32; 4]>,
    mat_roughness: Option<f32>,
    mat_metallic: Option<f32>,
    mat_emissive: Option<Vec3>,
    attach_parent: Option<String>,
    component_names: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum T3dLightType {
    Point,
    Spot,
    Directional,
}

/// Import an Unreal Engine T3D text level or actor clipboard snippet into a
/// Polymour [`Scene`] and [`UnrealImportReport`].
pub fn import_unreal_t3d(t3d: &str) -> (Scene, UnrealImportReport) {
    let mut scene = Scene::new();
    scene.name = "UnrealLevel".into();
    let mut report = UnrealImportReport::default();

    let actors = parse_t3d_actors(t3d);

    let mut mesh_cache: HashMap<String, usize> = HashMap::new();
    let mut material_cache: HashMap<String, usize> = HashMap::new();
    // Map Unreal actor names (and component names) -> scene object index for AttachParent resolution.
    let mut name_to_obj: HashMap<String, usize> = HashMap::new();
    let mut pending_parents: Vec<(usize, String)> = Vec::new();

    for actor in actors {
        let display_name = actor
            .actor_label
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if actor.name.is_empty() {
                    "Actor".to_string()
                } else {
                    actor.name.clone()
                }
            });

        let loc = actor
            .location_cm
            .map(unreal_pos_to_polymour)
            .unwrap_or(Vec3::ZERO);
        let rot = actor
            .rotation_deg
            .map(|(p, y, r)| unreal_rot_deg_to_polymour(p, y, r))
            .unwrap_or(Quat::IDENTITY);
        let scale = actor
            .scale
            .map(unreal_scale_to_polymour)
            .unwrap_or(Vec3::ONE);

        let is_blueprint = actor.class_path.starts_with("/Game/")
            || actor.class_path.contains("/Game/")
            || actor.class_path.ends_with("_C");

        if is_blueprint {
            report.blueprint_actors.push(BlueprintActorRef {
                name: display_name.clone(),
                class_path: actor.class_path.clone(),
                location: loc,
                rotation: rot,
                scale,
            });
        }

        let class_lower = actor.class_path.to_ascii_lowercase();
        let data = if let Some(light_type) = actor.light_kind.or_else(|| {
            if class_lower.contains("directionallight") {
                Some(T3dLightType::Directional)
            } else if class_lower.contains("spotlight") {
                Some(T3dLightType::Spot)
            } else if class_lower.contains("pointlight") {
                Some(T3dLightType::Point)
            } else {
                None
            }
        }) {
            let mut light = Light::default();
            light.kind = match light_type {
                T3dLightType::Point => LightKind::Point,
                T3dLightType::Directional => LightKind::Sun,
                T3dLightType::Spot => {
                    let outer_deg = actor.outer_cone_angle_deg.unwrap_or(44.0).clamp(1.0, 179.0);
                    let inner_deg = actor
                        .inner_cone_angle_deg
                        .unwrap_or(outer_deg * 0.5)
                        .clamp(0.0, outer_deg);
                    let blend = if outer_deg > 1e-3 {
                        (1.0 - inner_deg / outer_deg).clamp(0.0, 1.0)
                    } else {
                        0.15
                    };
                    LightKind::Spot {
                        angle: outer_deg.to_radians(),
                        blend,
                    }
                }
            };
            if let Some(color) = actor.light_color {
                light.color = color;
            }
            if let Some(intensity) = actor.light_intensity {
                light.power = intensity;
            } else if light_type == T3dLightType::Directional {
                light.power = 3.14159;
            }
            if let Some(sr_cm) = actor.source_radius_cm {
                light.radius = (sr_cm * 0.01).max(0.0);
            } else if let Some(atten_cm) = actor.attenuation_radius_cm {
                // Keep a sensible soft shadow radius derived from attenuation if source radius absent.
                light.radius = (atten_cm * 0.01 * 0.01).clamp(0.01, 1.0);
            }
            report.lights_created += 1;
            ObjectData::Light(light)
        } else if actor.is_camera || class_lower.contains("cameraactor") {
            let mut cam = Camera::default();
            if let Some(fov_h_deg) = actor.fov_deg {
                // Unreal FieldOfView is horizontal FOV in degrees; convert to vertical FOV at 16:9.
                let half_h = (fov_h_deg.clamp(1.0, 175.0).to_radians() * 0.5).tan();
                let aspect = 16.0 / 9.0;
                cam.fov_y = 2.0 * (half_h / aspect).atan();
            }
            if actor.is_ortho || actor.ortho_width_cm.is_some() {
                let width_m = actor.ortho_width_cm.unwrap_or(512.0) * 0.01;
                cam.ortho_scale = Some(width_m);
            }
            report.cameras_created += 1;
            ObjectData::Camera(cam)
        } else if let Some(ref mesh_ref) = actor.static_mesh {
            let mesh_idx = if let Some(&cached) = mesh_cache.get(mesh_ref) {
                cached
            } else {
                let (mesh_name, mesh, warning) = build_unreal_static_mesh(mesh_ref);
                if let Some(w) = warning {
                    report.warnings.push(w);
                }
                let idx = scene.add_mesh(&mesh_name, mesh);
                mesh_cache.insert(mesh_ref.clone(), idx);
                report.meshes_created += 1;
                idx
            };
            ObjectData::Mesh(mesh_idx)
        } else if class_lower.contains("staticmeshactor") {
            let key = "/Engine/BasicShapes/Cube.Cube".to_string();
            let mesh_idx = if let Some(&cached) = mesh_cache.get(&key) {
                cached
            } else {
                let idx = scene.add_mesh("Cube", primitives::cube(1.0));
                mesh_cache.insert(key, idx);
                report.meshes_created += 1;
                idx
            };
            ObjectData::Mesh(mesh_idx)
        } else {
            ObjectData::Empty
        };

        let mut obj = Object::new(&display_name, data);
        obj.transform = Transform {
            location: loc,
            rotation: rot,
            scale,
        };

        // Attach override materials or inline material parameter hints.
        let has_mat_hints = actor.mat_base_color.is_some()
            || actor.mat_roughness.is_some()
            || actor.mat_metallic.is_some()
            || actor.mat_emissive.is_some();

        if !actor.override_materials.is_empty() {
            let mut sorted_mats = actor.override_materials.clone();
            sorted_mats.sort_by_key(|(slot, _)| *slot);
            for (_slot, mat_ref) in sorted_mats {
                let mat_name = extract_asset_short_name(&mat_ref);
                let mat_idx = if has_mat_hints {
                    let mut m = Material::default();
                    m.name = mat_name;
                    apply_material_hints(&mut m, &actor);
                    report.materials_created += 1;
                    scene.add_material(m)
                } else if let Some(&cached) = material_cache.get(&mat_ref) {
                    cached
                } else {
                    let mut m = Material::default();
                    m.name = mat_name;
                    let idx = scene.add_material(m);
                    material_cache.insert(mat_ref, idx);
                    report.materials_created += 1;
                    idx
                };
                obj.materials.push(mat_idx);
            }
        } else if has_mat_hints {
            let mut m = Material::default();
            m.name = format!("{display_name}_Mat");
            apply_material_hints(&mut m, &actor);
            let idx = scene.add_material(m);
            report.materials_created += 1;
            obj.materials.push(idx);
        }

        let is_cam_obj = matches!(obj.data, ObjectData::Camera(_));
        let obj_idx = scene.add_object(obj);
        if is_cam_obj && scene.active_camera.is_none() {
            scene.active_camera = Some(obj_idx);
        }

        if !actor.name.is_empty() {
            name_to_obj.insert(actor.name.clone(), obj_idx);
        }
        name_to_obj.insert(display_name, obj_idx);
        for comp in &actor.component_names {
            if !actor.name.is_empty() {
                name_to_obj.insert(format!("{}.{}", actor.name, comp), obj_idx);
            }
            name_to_obj.entry(comp.clone()).or_insert(obj_idx);
        }

        if let Some(parent_ref) = actor.attach_parent {
            pending_parents.push((obj_idx, parent_ref));
        }

        report.actors_imported += 1;
    }

    // Resolve AttachParent hierarchy.
    for (child_idx, parent_ref) in pending_parents {
        if let Some(parent_idx) = resolve_attach_parent(&parent_ref, &name_to_obj) {
            if parent_idx != child_idx && !creates_parent_cycle(&scene, child_idx, parent_idx) {
                scene.objects[child_idx].parent = Some(parent_idx);
            }
        }
    }

    (scene, report)
}

fn apply_material_hints(m: &mut Material, actor: &ParsedT3dActor) {
    if let Some(bc) = actor.mat_base_color {
        m.base_color = bc;
    }
    if let Some(r) = actor.mat_roughness {
        m.roughness = r.clamp(0.0, 1.0);
    }
    if let Some(met) = actor.mat_metallic {
        m.metallic = met.clamp(0.0, 1.0);
    }
    if let Some(em) = actor.mat_emissive {
        m.emission = em;
        if em.length_squared() > 0.0 {
            m.emission_strength = 1.0;
        }
    }
}

fn build_unreal_static_mesh(mesh_ref: &str) -> (String, Mesh, Option<String>) {
    let cleaned = strip_ue_object_ref(mesh_ref);
    let short = extract_asset_short_name(&cleaned);
    let lower = cleaned.to_ascii_lowercase();

    if lower.contains("/engine/basicshapes/cube") || short.eq_ignore_ascii_case("Cube") {
        ("Cube".into(), primitives::cube(1.0), None)
    } else if lower.contains("/engine/basicshapes/sphere") || short.eq_ignore_ascii_case("Sphere") {
        ("Sphere".into(), primitives::uv_sphere(24, 16, 0.5), None)
    } else if lower.contains("/engine/basicshapes/cylinder")
        || short.eq_ignore_ascii_case("Cylinder")
    {
        ("Cylinder".into(), primitives::cylinder(24, 0.5, 1.0), None)
    } else if lower.contains("/engine/basicshapes/cone") || short.eq_ignore_ascii_case("Cone") {
        ("Cone".into(), primitives::cone(24, 0.5, 0.0, 1.0), None)
    } else if lower.contains("/engine/basicshapes/plane") || short.eq_ignore_ascii_case("Plane") {
        ("Plane".into(), primitives::plane(1.0), None)
    } else {
        let warn = format!(
            "Unbundled Unreal StaticMesh '{}' replaced with 1m proxy cube",
            cleaned
        );
        (short, primitives::cube(1.0), Some(warn))
    }
}

fn resolve_attach_parent(parent_ref: &str, map: &HashMap<String, usize>) -> Option<usize> {
    let cleaned = strip_ue_object_ref(parent_ref);
    if let Some(&idx) = map.get(&cleaned) {
        return Some(idx);
    }
    // Format like "/Game/Maps/Main.Main:PersistentLevel.ParentActor.RootComponent"
    if let Some(after_colon) = cleaned.rsplit(':').next() {
        let parts: Vec<&str> = after_colon.split('.').collect();
        // Try Actor.Component, then Actor, then last segment.
        if parts.len() >= 2 {
            let actor_comp = format!("{}.{}", parts[parts.len() - 2], parts[parts.len() - 1]);
            if let Some(&idx) = map.get(&actor_comp) {
                return Some(idx);
            }
            if let Some(&idx) = map.get(parts[parts.len() - 2]) {
                return Some(idx);
            }
        }
        for &part in parts.iter().rev() {
            if let Some(&idx) = map.get(part) {
                return Some(idx);
            }
        }
    }
    let short = extract_asset_short_name(&cleaned);
    map.get(&short).copied()
}

fn creates_parent_cycle(scene: &Scene, child: usize, mut candidate_parent: usize) -> bool {
    let mut visited = 0usize;
    while visited <= scene.objects.len() {
        if candidate_parent == child {
            return true;
        }
        match scene.objects[candidate_parent].parent {
            Some(p) => candidate_parent = p,
            None => return false,
        }
        visited += 1;
    }
    true
}

fn parse_t3d_actors(t3d: &str) -> Vec<ParsedT3dActor> {
    let mut actors = Vec::new();
    let mut current: Option<ParsedT3dActor> = None;
    let mut object_depth: usize = 0;

    for raw_line in t3d.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = strip_prefix_ignore_ascii_case(line, "Begin Actor") {
            let header = parse_space_kv(rest);
            let mut actor = ParsedT3dActor::default();
            actor.class_path = unquote(header.get("Class").map(String::as_str).unwrap_or(""));
            actor.name = unquote(header.get("Name").map(String::as_str).unwrap_or(""));
            current = Some(actor);
            object_depth = 0;
            continue;
        }

        if starts_with_ignore_ascii_case(line, "End Actor") {
            if let Some(actor) = current.take() {
                actors.push(actor);
            }
            object_depth = 0;
            continue;
        }

        let Some(actor) = current.as_mut() else {
            continue;
        };

        if let Some(rest) = strip_prefix_ignore_ascii_case(line, "Begin Object") {
            object_depth += 1;
            let header = parse_space_kv(rest);
            if let Some(cls) = header.get("Class") {
                let cls_lower = cls.to_ascii_lowercase();
                if cls_lower.contains("directionallightcomponent") {
                    actor.light_kind = Some(T3dLightType::Directional);
                } else if cls_lower.contains("spotlightcomponent") {
                    actor.light_kind = Some(T3dLightType::Spot);
                } else if cls_lower.contains("pointlightcomponent") {
                    actor.light_kind = Some(T3dLightType::Point);
                } else if cls_lower.contains("cameracomponent") {
                    actor.is_camera = true;
                }
            }
            if let Some(comp_name) = header.get("Name") {
                let cname = unquote(comp_name);
                if !cname.is_empty() {
                    actor.component_names.push(cname);
                }
            }
            continue;
        }

        if starts_with_ignore_ascii_case(line, "End Object") {
            object_depth = object_depth.saturating_sub(1);
            continue;
        }

        // Parse Key=Value lines inside Actor or its nested Objects.
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();

        match key {
            "ActorLabel" => {
                actor.actor_label = Some(unquote(val));
            }
            "RelativeLocation" => {
                if actor.location_cm.is_none() || object_depth <= 1 {
                    if let Some(v) = parse_ue_vec3(val) {
                        actor.location_cm = Some(v);
                    }
                }
            }
            "RelativeRotation" => {
                if actor.rotation_deg.is_none() || object_depth <= 1 {
                    if let Some(r) = parse_ue_rotator(val) {
                        actor.rotation_deg = Some(r);
                    }
                }
            }
            "RelativeScale3D" => {
                if actor.scale.is_none() || object_depth <= 1 {
                    if let Some(s) = parse_ue_vec3(val) {
                        actor.scale = Some(s);
                    }
                }
            }
            "StaticMesh" => {
                if !val.eq_ignore_ascii_case("None") {
                    actor.static_mesh = Some(val.to_string());
                }
            }
            "Intensity" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.light_intensity = Some(v);
                }
            }
            "LightColor" => {
                if let Some(c) = parse_ue_color_rgb(val) {
                    actor.light_color = Some(c);
                }
            }
            "AttenuationRadius" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.attenuation_radius_cm = Some(v);
                }
            }
            "SourceRadius" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.source_radius_cm = Some(v);
                }
            }
            "OuterConeAngle" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.outer_cone_angle_deg = Some(v);
                }
            }
            "InnerConeAngle" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.inner_cone_angle_deg = Some(v);
                }
            }
            "FieldOfView" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.fov_deg = Some(v);
                }
            }
            "OrthoWidth" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.ortho_width_cm = Some(v);
                }
            }
            "ProjectionMode" => {
                if val.to_ascii_lowercase().contains("orthographic") {
                    actor.is_ortho = true;
                }
            }
            "AttachParent" => {
                let cleaned = unquote(val);
                if !cleaned.is_empty() && !cleaned.eq_ignore_ascii_case("None") {
                    actor.attach_parent = Some(cleaned);
                }
            }
            "BaseColor" => {
                if let Some(c) = parse_ue_color_rgba(val) {
                    actor.mat_base_color = Some(c);
                }
            }
            "Roughness" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.mat_roughness = Some(v);
                }
            }
            "Metallic" => {
                if let Ok(v) = val.parse::<f32>() {
                    actor.mat_metallic = Some(v);
                }
            }
            "EmissiveColor" => {
                if let Some(c) = parse_ue_color_rgb(val) {
                    actor.mat_emissive = Some(c);
                }
            }
            _ => {
                if let Some(slot_str) = key
                    .strip_prefix("OverrideMaterials(")
                    .and_then(|s| s.strip_suffix(')'))
                {
                    if let Ok(slot) = slot_str.parse::<usize>() {
                        if !val.eq_ignore_ascii_case("None") {
                            actor.override_materials.push((slot, val.to_string()));
                        }
                    }
                }
            }
        }
    }

    actors
}

// ============================================================================
// 4. Pure-Rust Binary UE4/UE5 `.uasset` / `.umap` Package Reader
// ============================================================================

/// Little-endian Unreal Engine package tag (`0x9E2A83C1`).
pub const UNREAL_PACKAGE_MAGIC_LE: u32 = 0x9E2A_83C1;
/// Big-endian Unreal Engine package tag (`0xC1832A9E`).
pub const UNREAL_PACKAGE_MAGIC_BE: u32 = 0xC183_2A9E;

/// High-level inventory summary of a binary `.uasset` or `.umap` package.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UassetSummary {
    pub file_path: Option<PathBuf>,
    pub package_name: String,
    pub legacy_file_version: i32,
    pub file_version_ue4: i32,
    pub file_version_ue5: i32,
    pub is_ue5: bool,
    pub folder_name: String,
    pub package_flags: u32,
    pub name_count: usize,
    pub import_count: usize,
    pub export_count: usize,
    pub asset_classes: Vec<String>,
    pub export_names: Vec<String>,
}

/// Entry in a `.uasset` / `.umap` `ImportMap` (`FObjectImport`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UassetImport {
    pub class_package: String,
    pub class_name: String,
    pub outer_index: i32,
    pub object_name: String,
}

/// Entry in a `.uasset` / `.umap` `ExportMap` (`FObjectExport`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UassetExport {
    pub class_index: i32,
    pub super_index: i32,
    pub template_index: i32,
    pub outer_index: i32,
    pub object_name: String,
    pub object_flags: u32,
    pub serial_size: i64,
    pub serial_offset: i64,
    pub class_name: String,
}

/// Parsed binary UE4/UE5 `.uasset` or `.umap` package header and tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UassetPackage {
    pub is_big_endian: bool,
    pub legacy_file_version: i32,
    pub legacy_ue3_version: i32,
    pub file_version_ue4: i32,
    pub file_version_ue5: i32,
    pub file_version_licensee_ue4: i32,
    pub total_header_size: i32,
    pub folder_name: String,
    pub package_flags: u32,
    pub name_count: u32,
    pub name_offset: u32,
    pub export_count: u32,
    pub export_offset: u32,
    pub import_count: u32,
    pub import_offset: u32,
    pub names: Vec<String>,
    pub imports: Vec<UassetImport>,
    pub exports: Vec<UassetExport>,
}

impl UassetPackage {
    /// Resolve an Unreal `FPackageIndex` (`< 0` -> import, `> 0` -> export, `0` -> `"Class"`).
    pub fn resolve_package_index(&self, index: i32) -> String {
        if index < 0 {
            let i = (-index - 1) as usize;
            self.imports
                .get(i)
                .map(|imp| imp.object_name.clone())
                .unwrap_or_else(|| format!("Import[{i}]"))
        } else if index > 0 {
            let i = (index - 1) as usize;
            self.exports
                .get(i)
                .map(|exp| exp.object_name.clone())
                .unwrap_or_else(|| format!("Export[{i}]"))
        } else {
            "Class".to_string()
        }
    }

    /// Build a [`UassetSummary`] listing all asset class and export names in
    /// this package so migration tooling can inventory binary Unreal packages
    /// without Unreal Engine.
    pub fn extract_asset_summary(&self) -> UassetSummary {
        let mut class_set: HashSet<String> = HashSet::new();
        let mut export_names: Vec<String> = Vec::with_capacity(self.exports.len());

        for exp in &self.exports {
            if !exp.class_name.is_empty() {
                class_set.insert(exp.class_name.clone());
            }
            export_names.push(exp.object_name.clone());
        }

        let mut asset_classes: Vec<String> = class_set.into_iter().collect();
        asset_classes.sort();

        UassetSummary {
            file_path: None,
            package_name: self.folder_name.clone(),
            legacy_file_version: self.legacy_file_version,
            file_version_ue4: self.file_version_ue4,
            file_version_ue5: self.file_version_ue5,
            is_ue5: self.legacy_file_version <= -8 || self.file_version_ue5 > 0,
            folder_name: self.folder_name.clone(),
            package_flags: self.package_flags,
            name_count: self.names.len(),
            import_count: self.imports.len(),
            export_count: self.exports.len(),
            asset_classes,
            export_names,
        }
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
    big_endian: bool,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8], big_endian: bool) -> Self {
        Self {
            data,
            pos: 0,
            big_endian,
        }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn seek(&mut self, offset: usize) -> Result<(), String> {
        if offset > self.data.len() {
            return Err(format!(
                "Seek offset {offset} out of bounds (len {})",
                self.data.len()
            ));
        }
        self.pos = offset;
        Ok(())
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let next = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "Offset overflow".to_string())?;
        self.seek(next)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "Offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "Unexpected EOF reading {n} bytes at offset {} (len {})",
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(if self.big_endian {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(if self.big_endian {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(self.read_u32()? as i32)
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(if self.big_endian {
            i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    }

    fn read_fstring(&mut self) -> Result<String, String> {
        let len = self.read_i32()?;
        if len == 0 {
            return Ok(String::new());
        }
        if len > 0 {
            let n = len as usize;
            if n > 1024 * 1024 {
                return Err(format!("Unreasonable FString length: {n}"));
            }
            let raw = self.read_bytes(n)?;
            let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
            Ok(String::from_utf8_lossy(trimmed).into_owned())
        } else {
            // Negative length = UTF-16 code units (including NUL terminator).
            let count = len.unsigned_abs() as usize;
            if count > 512 * 1024 {
                return Err(format!("Unreasonable UTF-16 FString length: {count}"));
            }
            let mut units = Vec::with_capacity(count);
            for _ in 0..count {
                units.push(self.read_u16()?);
            }
            if units.last() == Some(&0) {
                units.pop();
            }
            Ok(String::from_utf16_lossy(&units))
        }
    }

    fn read_fname(&mut self, names: &[String]) -> Result<String, String> {
        let idx = self.read_i32()?;
        let number = self.read_i32()?;
        if idx < 0 || (idx as usize) >= names.len() {
            return Err(format!(
                "FName index {idx} out of range (NameMap len {})",
                names.len()
            ));
        }
        let base = &names[idx as usize];
        if number > 0 {
            Ok(format!("{}_{}", base, number - 1))
        } else {
            Ok(base.clone())
        }
    }
}

/// Parse a binary UE4/UE5 `.uasset` or `.umap` package from raw bytes.
pub fn parse_uasset(bytes: &[u8]) -> Result<UassetPackage, String> {
    if bytes.len() < 4 {
        return Err("File too small to be an Unreal package".to_string());
    }

    let magic_le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let is_big_endian = match magic_le {
        UNREAL_PACKAGE_MAGIC_LE => false,
        UNREAL_PACKAGE_MAGIC_BE => true,
        other => {
            return Err(format!(
                "Invalid Unreal package magic tag: 0x{other:08X} (expected 0x9E2A83C1 or 0xC1832A9E)"
            ));
        }
    };

    let mut r = BinReader::new(bytes, is_big_endian);
    let _tag = r.read_u32()?;
    let legacy_file_version = r.read_i32()?;
    if legacy_file_version >= 0 {
        return Err(format!(
            "Unsupported legacy Unreal package version: {legacy_file_version} (expected negative UE4/UE5 version)"
        ));
    }

    let legacy_ue3_version = if legacy_file_version != -4 {
        r.read_i32()?
    } else {
        0
    };
    let file_version_ue4 = r.read_i32()?;
    let file_version_ue5 = if legacy_file_version <= -8 {
        r.read_i32()?
    } else {
        0
    };
    let file_version_licensee_ue4 = r.read_i32()?;

    // CustomVersionContainer (legacy <= -2): i32 count + count * (16-byte GUID + 4-byte version).
    if legacy_file_version <= -2 {
        let custom_count = r.read_i32()?;
        if custom_count < 0 || custom_count > 65536 {
            return Err(format!("Invalid CustomVersion count: {custom_count}"));
        }
        r.skip((custom_count as usize) * 20)?;
    }

    let total_header_size = r.read_i32()?;
    let folder_name = r.read_fstring()?;
    let package_flags = r.read_u32()?;
    let name_count = r.read_u32()?;
    let name_offset = r.read_u32()?;

    // Save position immediately after NameOffset so we can parse full UE4/UE5
    // summary fields and fall back to compact headers if needed.
    let after_name_offset = r.pos;
    let (export_count, export_offset, import_count, import_offset) =
        parse_export_import_offsets(&mut r, after_name_offset, file_version_ue4, file_version_ue5)?;

    // Parse NameMap
    let mut names = Vec::with_capacity(name_count as usize);
    if name_count > 0 {
        r.seek(name_offset as usize)?;
        let has_name_hashes = file_version_ue4 >= 504 || file_version_ue5 > 0;
        for _ in 0..name_count {
            let s = r.read_fstring()?;
            if has_name_hashes && r.remaining() >= 4 {
                let _non_case_hash = r.read_u16()?;
                let _case_hash = r.read_u16()?;
            }
            names.push(s);
        }
    }

    // Parse ImportMap
    let mut imports = Vec::with_capacity(import_count as usize);
    if import_count > 0 {
        r.seek(import_offset as usize)?;
        for _ in 0..import_count {
            let class_package = r.read_fname(&names)?;
            let class_name = r.read_fname(&names)?;
            let outer_index = r.read_i32()?;
            let object_name = r.read_fname(&names)?;
            imports.push(UassetImport {
                class_package,
                class_name,
                outer_index,
                object_name,
            });
        }
    }

    // Parse ExportMap
    let mut exports = Vec::with_capacity(export_count as usize);
    if export_count > 0 {
        r.seek(export_offset as usize)?;
        let has_template_index = file_version_ue4 >= 508 || file_version_ue5 > 0;
        let has_i64_serial = file_version_ue4 >= 511 || file_version_ue5 > 0;
        for _ in 0..export_count {
            let class_index = r.read_i32()?;
            let super_index = r.read_i32()?;
            let template_index = if has_template_index { r.read_i32()? } else { 0 };
            let outer_index = r.read_i32()?;
            let object_name = r.read_fname(&names)?;
            let object_flags = r.read_u32()?;
            let (serial_size, serial_offset) = if has_i64_serial {
                (r.read_i64()?, r.read_i64()?)
            } else {
                (r.read_i32()? as i64, r.read_i32()? as i64)
            };
            exports.push(UassetExport {
                class_index,
                super_index,
                template_index,
                outer_index,
                object_name,
                object_flags,
                serial_size,
                serial_offset,
                class_name: String::new(),
            });
        }
    }

    let mut pkg = UassetPackage {
        is_big_endian,
        legacy_file_version,
        legacy_ue3_version,
        file_version_ue4,
        file_version_ue5,
        file_version_licensee_ue4,
        total_header_size,
        folder_name,
        package_flags,
        name_count,
        name_offset,
        export_count,
        export_offset,
        import_count,
        import_offset,
        names,
        imports,
        exports,
    };

    // Resolve class_name for each export from ImportMap / ExportMap.
    for i in 0..pkg.exports.len() {
        let cls_idx = pkg.exports[i].class_index;
        let resolved = pkg.resolve_package_index(cls_idx);
        pkg.exports[i].class_name = resolved;
    }

    Ok(pkg)
}

fn parse_export_import_offsets(
    r: &mut BinReader<'_>,
    after_name_offset: usize,
    file_version_ue4: i32,
    file_version_ue5: i32,
) -> Result<(u32, u32, u32, u32), String> {
    let valid = |ec: u32, eo: u32, ic: u32, io: u32, len: usize| -> bool {
        let eo_ok = ec == 0 || (eo as usize) < len;
        let io_ok = ic == 0 || (io as usize) < len;
        ec < 1_000_000 && ic < 1_000_000 && eo_ok && io_ok
    };

    // Attempt full UE4/UE5 FPackageFileSummary layout first.
    let attempt_full = (|| -> Result<(u32, u32, u32, u32), String> {
        r.seek(after_name_offset)?;
        if file_version_ue5 >= 1008 {
            let _soft_paths_count = r.read_i32()?;
            let _soft_paths_offset = r.read_i32()?;
        }
        if file_version_ue4 >= 516 {
            let _localization_id = r.read_fstring()?;
        }
        if file_version_ue4 >= 459 {
            let _gatherable_count = r.read_i32()?;
            let _gatherable_offset = r.read_i32()?;
        }
        let ec = r.read_u32()?;
        let eo = r.read_u32()?;
        let ic = r.read_u32()?;
        let io = r.read_u32()?;
        if valid(ec, eo, ic, io, r.data.len()) {
            Ok((ec, eo, ic, io))
        } else {
            Err("Full summary offsets out of bounds".into())
        }
    })();

    if let Ok(res) = attempt_full {
        return Ok(res);
    }

    // Fallback: compact summary where ExportCount/ExportOffset/ImportCount/ImportOffset
    // immediately follow NameOffset.
    r.seek(after_name_offset)?;
    let ec = r.read_u32()?;
    let eo = r.read_u32()?;
    let ic = r.read_u32()?;
    let io = r.read_u32()?;
    if valid(ec, eo, ic, io, r.data.len()) {
        Ok((ec, eo, ic, io))
    } else {
        Err(format!(
            "Invalid Export/Import offsets in Unreal package (exports={ec}@{eo}, imports={ic}@{io}, len={})",
            r.data.len()
        ))
    }
}

// ============================================================================
// 5. Full Unreal Project Importer
// ============================================================================

/// Scan an Unreal Engine project, import any `.t3d` levels found into a
/// Polymour [`Scene`], and inventory all binary `.umap` / `.uasset` packages.
pub fn import_unreal_project(
    root: &Path,
) -> Result<(Scene, UnrealProjectInfo, UnrealImportReport), String> {
    let info = scan_unreal_project(root)?;
    let mut scene = Scene::new();
    scene.name = info.project_name.clone();
    let mut report = UnrealImportReport::default();

    // Import all discovered .t3d level files and merge into the combined scene.
    for t3d_path in &info.t3d_files {
        match fs::read_to_string(t3d_path) {
            Ok(text) => {
                let (sub_scene, sub_report) = import_unreal_t3d(&text);
                merge_scene(&mut scene, sub_scene);
                report.actors_imported += sub_report.actors_imported;
                report.meshes_created += sub_report.meshes_created;
                report.lights_created += sub_report.lights_created;
                report.cameras_created += sub_report.cameras_created;
                report.materials_created += sub_report.materials_created;
                report.blueprint_actors.extend(sub_report.blueprint_actors);
                report.warnings.extend(sub_report.warnings);
            }
            Err(e) => {
                report
                    .warnings
                    .push(format!("Failed to read T3D file {}: {e}", t3d_path.display()));
            }
        }
    }

    // Inventory binary .umap and .uasset files.
    for pkg_path in info.umap_files.iter().chain(info.uasset_files.iter()) {
        match fs::read(pkg_path) {
            Ok(bytes) => match parse_uasset(&bytes) {
                Ok(pkg) => {
                    let mut summary = pkg.extract_asset_summary();
                    summary.file_path = Some(pkg_path.clone());
                    if summary.package_name.is_empty() || summary.package_name == "None" {
                        if let Some(stem) = pkg_path.file_stem().and_then(|s| s.to_str()) {
                            summary.package_name = stem.to_string();
                        }
                    }
                    // If no .t3d levels were imported, add an Empty node representing each package.
                    if info.t3d_files.is_empty() {
                        let obj_name = pkg_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("UnrealAsset");
                        scene.add_object(Object::new(obj_name, ObjectData::Empty));
                        report.actors_imported += 1;
                    }
                    report.uasset_summaries.push(summary);
                }
                Err(e) => {
                    report.warnings.push(format!(
                        "Failed to parse Unreal package {}: {e}",
                        pkg_path.display()
                    ));
                }
            },
            Err(e) => {
                report.warnings.push(format!(
                    "Failed to read Unreal package {}: {e}",
                    pkg_path.display()
                ));
            }
        }
    }

    Ok((scene, info, report))
}

fn merge_scene(dst: &mut Scene, src: Scene) {
    let mesh_offset = dst.meshes.len();
    for (mesh, name) in src.meshes.into_iter().zip(src.mesh_names.into_iter()) {
        dst.add_mesh(&name, mesh);
    }

    let mat_offset = dst.materials.len();
    for mat in src.materials {
        dst.add_material(mat);
    }

    let obj_offset = dst.objects.len();
    for mut obj in src.objects {
        if let ObjectData::Mesh(ref mut mi) = obj.data {
            *mi += mesh_offset;
        }
        for m in &mut obj.materials {
            *m += mat_offset;
        }
        if let Some(ref mut p) = obj.parent {
            *p += obj_offset;
        }
        dst.add_object(obj);
    }

    if dst.active_camera.is_none() {
        if let Some(cam) = src.active_camera {
            dst.active_camera = Some(cam + obj_offset);
        }
    }
}

// ============================================================================
// Parsing Helpers
// ============================================================================

fn unquote(s: &str) -> String {
    let mut t = s.trim();
    loop {
        if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
            || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
        {
            t = &t[1..t.len() - 1];
        } else {
            break;
        }
    }
    t.to_string()
}

fn strip_ue_object_ref(s: &str) -> String {
    let t = s.trim();
    // Handle StaticMesh'"/Engine/BasicShapes/Cube.Cube"' or StaticMesh'/Engine/BasicShapes/Cube.Cube'
    if let Some(start) = t.find('\'') {
        if let Some(end) = t.rfind('\'') {
            if end > start {
                return unquote(&t[start + 1..end]);
            }
        }
    }
    unquote(t)
}

fn extract_asset_short_name(asset_ref: &str) -> String {
    let cleaned = strip_ue_object_ref(asset_ref);
    let after_slash = cleaned.rsplit('/').next().unwrap_or(&cleaned);
    let short = after_slash.rsplit('.').next().unwrap_or(after_slash);
    if short.is_empty() {
        "UnrealAsset".to_string()
    } else {
        short.to_string()
    }
}

fn parse_ue_bool(s: Option<&str>) -> bool {
    s.is_some_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1")
}

fn parse_paren_kv(s: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let inner = s.trim().trim_start_matches('(').trim_end_matches(')');
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut parts = Vec::new();
    for ch in inner.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                cur.push(ch);
            }
            ',' if !in_quotes => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    for part in parts {
        if let Some((k, v)) = part.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn parse_space_kv(s: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut in_single = false;
    for ch in s.chars() {
        match ch {
            '"' if !in_single => {
                in_quotes = !in_quotes;
                cur.push(ch);
            }
            '\'' if !in_quotes => {
                in_single = !in_single;
                cur.push(ch);
            }
            c if c.is_whitespace() && !in_quotes && !in_single => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    for tok in tokens {
        if let Some((k, v)) = tok.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn parse_ue_vec3(s: &str) -> Option<Vec3> {
    let kv = parse_paren_kv(s);
    let x = kv.get("X").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let y = kv.get("Y").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let z = kv.get("Z").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    if kv.contains_key("X") || kv.contains_key("Y") || kv.contains_key("Z") {
        Some(Vec3::new(x, y, z))
    } else {
        None
    }
}

fn parse_ue_rotator(s: &str) -> Option<(f32, f32, f32)> {
    let kv = parse_paren_kv(s);
    if !(kv.contains_key("Pitch") || kv.contains_key("Yaw") || kv.contains_key("Roll")) {
        return None;
    }
    let pitch = kv
        .get("Pitch")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let yaw = kv
        .get("Yaw")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let roll = kv
        .get("Roll")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    Some((pitch, yaw, roll))
}

fn parse_ue_color_rgba(s: &str) -> Option<[f32; 4]> {
    let kv = parse_paren_kv(s);
    if !(kv.contains_key("R") || kv.contains_key("G") || kv.contains_key("B")) {
        return None;
    }
    let r = kv.get("R").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let g = kv.get("G").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let b = kv.get("B").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let a = kv.get("A").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    // FColor uses 0..255 bytes; FLinearColor uses 0.0..1.0 floats.
    if r > 1.0 || g > 1.0 || b > 1.0 || a > 1.0 {
        Some([
            (r / 255.0).clamp(0.0, 1.0),
            (g / 255.0).clamp(0.0, 1.0),
            (b / 255.0).clamp(0.0, 1.0),
            (a / 255.0).clamp(0.0, 1.0),
        ])
    } else {
        Some([
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        ])
    }
}

fn parse_ue_color_rgb(s: &str) -> Option<Vec3> {
    parse_ue_color_rgba(s).map(|[r, g, b, _]| Vec3::new(r, g, b))
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if starts_with_ignore_ascii_case(s, prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sex3d_unreal_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fstring(buf: &mut Vec<u8>, s: &str) {
        if s.is_empty() {
            buf.extend_from_slice(&0i32.to_le_bytes());
        } else {
            let len = (s.len() + 1) as i32;
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
        }
    }

    /// Build a synthetic valid UE5 binary `.uasset` (`0x9E2A83C1`, `legacy = -8`,
    /// `NameMap`, `ImportMap`, `ExportMap`).
    fn build_synthetic_ue5_uasset(
        folder_name: &str,
        names: &[&str],
        imports: &[(i32, i32, i32, i32)], // (class_pkg, class_name, outer, obj_name)
        exports: &[(i32, i32, i32, i32, i32, u32, i64, i64)], // (cls, sup, tmpl, outer, name_idx, flags, size, off)
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        // Magic (LE)
        buf.extend_from_slice(&UNREAL_PACKAGE_MAGIC_LE.to_le_bytes());
        // LegacyFileVersion = -8 (UE5)
        buf.extend_from_slice(&(-8i32).to_le_bytes());
        // LegacyUE3Version
        buf.extend_from_slice(&864i32.to_le_bytes());
        // FileVersionUE4 = 522
        buf.extend_from_slice(&522i32.to_le_bytes());
        // FileVersionUE5 = 1000
        buf.extend_from_slice(&1000i32.to_le_bytes());
        // FileVersionLicenseeUE4 = 0
        buf.extend_from_slice(&0i32.to_le_bytes());
        // CustomVersionCount = 0
        buf.extend_from_slice(&0i32.to_le_bytes());
        // TotalHeaderSize placeholder
        let total_header_pos = buf.len();
        buf.extend_from_slice(&0i32.to_le_bytes());
        // FolderName
        write_fstring(&mut buf, folder_name);
        // PackageFlags
        buf.extend_from_slice(&0x0000_0001u32.to_le_bytes());
        // NameCount, NameOffset placeholder
        buf.extend_from_slice(&(names.len() as u32).to_le_bytes());
        let name_offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        // LocalizationId (file_version_ue4 >= 516)
        write_fstring(&mut buf, "");
        // GatherableTextDataCount/Offset (file_version_ue4 >= 459)
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        // ExportCount, ExportOffset placeholder
        buf.extend_from_slice(&(exports.len() as u32).to_le_bytes());
        let export_offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        // ImportCount, ImportOffset placeholder
        buf.extend_from_slice(&(imports.len() as u32).to_le_bytes());
        let import_offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());

        // Write NameMap (with 4-byte UE4/UE5 hash trailer)
        let name_offset = buf.len() as u32;
        buf[name_offset_pos..name_offset_pos + 4].copy_from_slice(&name_offset.to_le_bytes());
        for &n in names {
            write_fstring(&mut buf, n);
            buf.extend_from_slice(&0x1234u16.to_le_bytes());
            buf.extend_from_slice(&0x5678u16.to_le_bytes());
        }

        // Write ImportMap
        let import_offset = buf.len() as u32;
        buf[import_offset_pos..import_offset_pos + 4].copy_from_slice(&import_offset.to_le_bytes());
        for &(cp, cn, outer, obj) in imports {
            buf.extend_from_slice(&cp.to_le_bytes());
            buf.extend_from_slice(&0i32.to_le_bytes());
            buf.extend_from_slice(&cn.to_le_bytes());
            buf.extend_from_slice(&0i32.to_le_bytes());
            buf.extend_from_slice(&outer.to_le_bytes());
            buf.extend_from_slice(&obj.to_le_bytes());
            buf.extend_from_slice(&0i32.to_le_bytes());
        }

        // Write ExportMap
        let export_offset = buf.len() as u32;
        buf[export_offset_pos..export_offset_pos + 4].copy_from_slice(&export_offset.to_le_bytes());
        for &(cls, sup, tmpl, outer, name_idx, flags, size, off) in exports {
            buf.extend_from_slice(&cls.to_le_bytes());
            buf.extend_from_slice(&sup.to_le_bytes());
            buf.extend_from_slice(&tmpl.to_le_bytes());
            buf.extend_from_slice(&outer.to_le_bytes());
            buf.extend_from_slice(&name_idx.to_le_bytes());
            buf.extend_from_slice(&0i32.to_le_bytes());
            buf.extend_from_slice(&flags.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }

        let total_header_size = buf.len() as i32;
        buf[total_header_pos..total_header_pos + 4]
            .copy_from_slice(&total_header_size.to_le_bytes());

        buf
    }

    #[test]
    fn test_coordinate_and_unit_conversions() {
        let p = unreal_pos_to_polymour(Vec3::new(100.0, 250.0, -50.0));
        assert!(p.approx_eq(Vec3::new(1.0, -2.5, -0.5), 1e-6));

        let s = unreal_scale_to_polymour(Vec3::new(2.0, 3.0, 4.0));
        assert_eq!(s, Vec3::new(2.0, 3.0, 4.0));

        // Yaw +90 deg in UE LH turns +X (forward) to +Y (right); in Polymour RH that's -Y.
        let q_yaw = unreal_rot_deg_to_polymour(0.0, 90.0, 0.0);
        assert!(q_yaw.rotate(Vec3::X).approx_eq(Vec3::new(0.0, -1.0, 0.0), 1e-5));

        // Pitch +90 deg in UE LH pitches nose (+X) up to +Z.
        let q_pitch = unreal_rot_deg_to_polymour(90.0, 0.0, 0.0);
        assert!(q_pitch.rotate(Vec3::X).approx_eq(Vec3::Z, 1e-5));

        // Roll +90 deg in UE LH tilts +Z toward +Y_ue (-Y_rh).
        let q_roll = unreal_rot_deg_to_polymour(0.0, 0.0, 90.0);
        assert!(q_roll.rotate(Vec3::Z).approx_eq(Vec3::new(0.0, -1.0, 0.0), 1e-5));
    }

    #[test]
    fn test_scan_uproject_and_ini_configs() {
        let root = make_temp_dir("scan");
        fs::create_dir_all(root.join("Config")).unwrap();
        fs::create_dir_all(root.join("Content/Maps")).unwrap();
        fs::create_dir_all(root.join("Content/Meshes")).unwrap();

        fs::write(
            root.join("MyGame.uproject"),
            r#"{
                "FileVersion": 3,
                "EngineAssociation": "5.4",
                "Modules": [
                    { "Name": "MyGame", "Type": "Runtime", "LoadingPhase": "Default" }
                ],
                "Plugins": [
                    { "Name": "ModelingToolsEditorMode", "Enabled": true },
                    { "Name": "UnusedPlugin", "Enabled": false }
                ]
            }"#,
        )
        .unwrap();

        fs::write(
            root.join("Config/DefaultEngine.ini"),
            "[/Script/EngineSettings.GameMapsSettings]\nGameDefaultMap=/Game/Maps/MainLevel.MainLevel\n",
        )
        .unwrap();

        fs::write(
            root.join("Config/DefaultInput.ini"),
            "[/Script/Engine.InputSettings]\n\
             +ActionMappings=(ActionName=\"Jump\",bShift=False,bCtrl=False,bAlt=False,bCmd=False,Key=SpaceBar)\n\
             +ActionMappings=(ActionName=\"Sprint\",bShift=True,bCtrl=False,bAlt=False,bCmd=False,Key=LeftShift)\n\
             +AxisMappings=(AxisName=\"MoveForward\",Scale=1.000000,Key=W)\n\
             +AxisMappings=(AxisName=\"MoveForward\",Scale=-1.000000,Key=S)\n",
        )
        .unwrap();

        fs::write(root.join("Content/Maps/MainLevel.umap"), b"").unwrap();
        fs::write(root.join("Content/Maps/MainLevel.t3d"), "Begin Map\nEnd Map\n").unwrap();
        fs::write(root.join("Content/Meshes/Hero.uasset"), b"").unwrap();
        fs::write(root.join("Content/Meshes/Crate.fbx"), b"").unwrap();
        fs::write(root.join("Content/Meshes/Prop.glb"), b"").unwrap();

        let info = scan_unreal_project(&root).unwrap();
        assert_eq!(info.project_name, "MyGame");
        assert_eq!(info.file_version, 3);
        assert_eq!(info.engine_association, "5.4");
        assert_eq!(info.modules.len(), 1);
        assert_eq!(info.modules[0].name, "MyGame");
        assert_eq!(info.plugins.len(), 2);
        assert!(info.plugins[0].enabled);
        assert!(!info.plugins[1].enabled);
        assert_eq!(
            info.game_default_map.as_deref(),
            Some("/Game/Maps/MainLevel.MainLevel")
        );
        assert_eq!(info.action_mappings.len(), 2);
        assert_eq!(info.action_mappings[0].action_name, "Jump");
        assert_eq!(info.action_mappings[0].key, "SpaceBar");
        assert!(info.action_mappings[1].shift);
        assert_eq!(info.axis_mappings.len(), 2);
        assert_eq!(info.axis_mappings[1].scale, -1.0);
        assert_eq!(info.umap_files.len(), 1);
        assert_eq!(info.t3d_files.len(), 1);
        assert_eq!(info.uasset_files.len(), 1);
        assert_eq!(info.mesh_files.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_import_unreal_t3d_multi_actor_level() {
        let t3d = r#"
Begin Map
   Begin Level
      Begin Actor Class=/Script/Engine.StaticMeshActor Name=FloorCube
         Begin Object Class=/Script/Engine.StaticMeshComponent Name="StaticMeshComponent0"
            StaticMesh=StaticMesh'"/Engine/BasicShapes/Cube.Cube"'
            OverrideMaterials(0)=Material'"/Game/Materials/M_Floor.M_Floor"'
            RelativeLocation=(X=100.0,Y=200.0,Z=0.0)
            RelativeRotation=(Pitch=0.0,Yaw=90.0,Roll=0.0)
            RelativeScale3D=(X=10.0,Y=10.0,Z=0.5)
         End Object
         ActorLabel="FloorCube"
      End Actor
      Begin Actor Class=/Script/Engine.StaticMeshActor Name=OrbSphere
         Begin Object Class=/Script/Engine.StaticMeshComponent Name="StaticMeshComponent0"
            StaticMesh=StaticMesh'/Engine/BasicShapes/Sphere.Sphere'
            RelativeLocation=(X=0.0,Y=0.0,Z=150.0)
            AttachParent=FloorCube
            BaseColor=(R=255,G=128,B=0,A=255)
            Roughness=0.25
            Metallic=0.8
         End Object
      End Actor
      Begin Actor Class=/Script/Engine.StaticMeshActor Name=PillarCyl
         Begin Object Class=/Script/Engine.StaticMeshComponent Name="StaticMeshComponent0"
            StaticMesh=StaticMesh'/Engine/BasicShapes/Cylinder.Cylinder'
            RelativeLocation=(X=300.0,Y=-100.0,Z=100.0)
         End Object
      End Actor
      Begin Actor Class=/Script/Engine.StaticMeshActor Name=CustomProp
         Begin Object Class=/Script/Engine.StaticMeshComponent Name="StaticMeshComponent0"
            StaticMesh=StaticMesh'/Game/Meshes/SM_Statue.SM_Statue'
            RelativeLocation=(X=50.0,Y=50.0,Z=50.0)
         End Object
      End Actor
      Begin Actor Class=/Script/Engine.PointLight Name=LampLight
         Begin Object Class=/Script/Engine.PointLightComponent Name="LightComponent0"
            Intensity=5000.0
            LightColor=(B=128,G=200,R=255,A=255)
            AttenuationRadius=1000.0
            SourceRadius=25.0
            RelativeLocation=(X=0.0,Y=0.0,Z=300.0)
         End Object
      End Actor
      Begin Actor Class=/Script/Engine.DirectionalLight Name=SunLight
         Begin Object Class=/Script/Engine.DirectionalLightComponent Name="LightComponent0"
            Intensity=10.0
            LightColor=(B=240,G=250,R=255,A=255)
            RelativeRotation=(Pitch=-45.0,Yaw=30.0,Roll=0.0)
         End Object
      End Actor
      Begin Actor Class=/Script/Engine.CameraActor Name=MainCam
         Begin Object Class=/Script/Engine.CameraComponent Name="CameraComponent"
            FieldOfView=90.0
            RelativeLocation=(X=-500.0,Y=0.0,Z=200.0)
         End Object
      End Actor
      Begin Actor Class=/Game/Blueprints/BP_EnemySpawner.BP_EnemySpawner_C Name=Spawner_1
         Begin Object Class=/Script/Engine.SceneComponent Name="DefaultSceneRoot"
            RelativeLocation=(X=400.0,Y=100.0,Z=0.0)
         End Object
      End Actor
   End Level
End Map
"#;

        let (scene, report) = import_unreal_t3d(t3d);

        assert_eq!(report.actors_imported, 8);
        assert_eq!(report.meshes_created, 4);
        assert_eq!(report.lights_created, 2);
        assert_eq!(report.cameras_created, 1);
        assert_eq!(report.materials_created, 2);
        assert_eq!(report.blueprint_actors.len(), 1);
        assert_eq!(report.blueprint_actors[0].name, "Spawner_1");
        assert!(report.blueprint_actors[0]
            .class_path
            .contains("BP_EnemySpawner"));
        // Custom unbundled static mesh emits a proxy warning.
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("SM_Statue"));

        // Verify FloorCube transform and material.
        let floor_idx = scene.find_object("FloorCube").unwrap();
        let floor = &scene.objects[floor_idx];
        assert!(floor
            .transform
            .location
            .approx_eq(Vec3::new(1.0, -2.0, 0.0), 1e-5));
        assert_eq!(floor.transform.scale, Vec3::new(10.0, 10.0, 0.5));
        assert_eq!(floor.materials.len(), 1);
        assert_eq!(scene.materials[floor.materials[0]].name, "M_Floor");

        // Verify OrbSphere parented to FloorCube + material hints.
        let orb_idx = scene.find_object("OrbSphere").unwrap();
        assert_eq!(scene.objects[orb_idx].parent, Some(floor_idx));
        let orb_mat = &scene.materials[scene.objects[orb_idx].materials[0]];
        assert!((orb_mat.roughness - 0.25).abs() < 1e-5);
        assert!((orb_mat.metallic - 0.8).abs() < 1e-5);
        assert!((orb_mat.base_color[0] - 1.0).abs() < 1e-4);

        // Verify PointLight & DirectionalLight.
        let lamp_idx = scene.find_object("LampLight").unwrap();
        match scene.objects[lamp_idx].data {
            ObjectData::Light(l) => {
                assert_eq!(l.kind, LightKind::Point);
                assert!((l.power - 5000.0).abs() < 1e-3);
                assert!((l.radius - 0.25).abs() < 1e-4);
                assert!((l.color.x - 1.0).abs() < 1e-3);
            }
            _ => panic!("Expected PointLight"),
        }

        let sun_idx = scene.find_object("SunLight").unwrap();
        match scene.objects[sun_idx].data {
            ObjectData::Light(l) => {
                assert_eq!(l.kind, LightKind::Sun);
                assert!((l.power - 10.0).abs() < 1e-3);
            }
            _ => panic!("Expected Sun Light"),
        }

        // Verify CameraActor and active_camera.
        let cam_idx = scene.find_object("MainCam").unwrap();
        assert_eq!(scene.active_camera, Some(cam_idx));
        match scene.objects[cam_idx].data {
            ObjectData::Camera(c) => {
                assert!(c.fov_y > 0.5 && c.fov_y < 1.5);
                assert!(c.ortho_scale.is_none());
            }
            _ => panic!("Expected Camera"),
        }
    }

    #[test]
    fn test_parse_synthetic_ue5_uasset_roundtrip() {
        let names = [
            "/Script/CoreUObject",
            "Class",
            "/Script/Engine",
            "StaticMesh",
            "MaterialInstanceConstant",
            "SM_Chair",
            "MI_Wood",
        ];
        // Import 0 (index -1): StaticMesh class
        // Import 1 (index -2): MaterialInstanceConstant class
        let imports = [
            (0, 1, 0, 3), // ClassPackage=/Script/CoreUObject, ClassName=Class, Outer=0, ObjectName=StaticMesh
            (0, 1, 0, 4), // MaterialInstanceConstant
        ];
        // Export 0: SM_Chair of class StaticMesh (class_index = -1)
        // Export 1: MI_Wood of class MaterialInstanceConstant (class_index = -2)
        let exports = [
            (-1, 0, 0, 0, 5, 0x0000_000B, 4096, 512),
            (-2, 0, 0, 0, 6, 0x0000_000B, 1024, 4608),
        ];

        let bytes = build_synthetic_ue5_uasset("/Game/Props/SM_Chair", &names, &imports, &exports);
        let pkg = parse_uasset(&bytes).expect("UE5 uasset should parse cleanly");

        assert!(!pkg.is_big_endian);
        assert_eq!(pkg.legacy_file_version, -8);
        assert_eq!(pkg.file_version_ue4, 522);
        assert_eq!(pkg.file_version_ue5, 1000);
        assert_eq!(pkg.folder_name, "/Game/Props/SM_Chair");
        assert_eq!(pkg.names.len(), names.len());
        assert_eq!(pkg.names[3], "StaticMesh");
        assert_eq!(pkg.imports.len(), 2);
        assert_eq!(pkg.imports[0].object_name, "StaticMesh");
        assert_eq!(pkg.imports[1].object_name, "MaterialInstanceConstant");
        assert_eq!(pkg.exports.len(), 2);
        assert_eq!(pkg.exports[0].object_name, "SM_Chair");
        assert_eq!(pkg.exports[0].class_name, "StaticMesh");
        assert_eq!(pkg.exports[0].serial_size, 4096);
        assert_eq!(pkg.exports[0].serial_offset, 512);
        assert_eq!(pkg.exports[1].object_name, "MI_Wood");
        assert_eq!(pkg.exports[1].class_name, "MaterialInstanceConstant");

        let summary = pkg.extract_asset_summary();
        assert!(summary.is_ue5);
        assert_eq!(summary.name_count, 7);
        assert_eq!(summary.import_count, 2);
        assert_eq!(summary.export_count, 2);
        assert_eq!(
            summary.asset_classes,
            vec![
                "MaterialInstanceConstant".to_string(),
                "StaticMesh".to_string()
            ]
        );
        assert_eq!(
            summary.export_names,
            vec!["SM_Chair".to_string(), "MI_Wood".to_string()]
        );
    }

    #[test]
    fn test_parse_uasset_invalid_magic_rejected() {
        let err = parse_uasset(&[0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0]).unwrap_err();
        assert!(err.contains("Invalid Unreal package magic tag"));
    }

    #[test]
    fn test_import_unreal_project_end_to_end() {
        let root = make_temp_dir("project_e2e");
        fs::create_dir_all(root.join("Config")).unwrap();
        fs::create_dir_all(root.join("Content/Maps")).unwrap();

        fs::write(
            root.join("DemoProject.uproject"),
            r#"{"FileVersion": 3, "EngineAssociation": "5.3", "Plugins": [], "Modules": []}"#,
        )
        .unwrap();

        fs::write(
            root.join("Content/Maps/Level01.t3d"),
            "Begin Map\nBegin Level\nBegin Actor Class=/Script/Engine.StaticMeshActor Name=Box1\n\
             Begin Object Class=/Script/Engine.StaticMeshComponent Name=\"SMC\"\n\
             StaticMesh=StaticMesh'/Engine/BasicShapes/Cube.Cube'\n\
             RelativeLocation=(X=200.0,Y=0.0,Z=100.0)\n\
             End Object\nEnd Actor\nEnd Level\nEnd Map\n",
        )
        .unwrap();

        let uasset = build_synthetic_ue5_uasset(
            "/Game/Maps/Level01",
            &["/Script/CoreUObject", "Class", "Level", "PersistentLevel"],
            &[(0, 1, 0, 2)],
            &[(-1, 0, 0, 0, 3, 1, 256, 128)],
        );
        fs::write(root.join("Content/Maps/Level01.umap"), &uasset).unwrap();

        let (scene, info, report) = import_unreal_project(&root).unwrap();
        assert_eq!(scene.name, "DemoProject");
        assert_eq!(info.project_name, "DemoProject");
        assert_eq!(report.actors_imported, 1);
        assert_eq!(report.meshes_created, 1);
        assert_eq!(report.uasset_summaries.len(), 1);
        assert_eq!(report.uasset_summaries[0].asset_classes, vec!["Level"]);
        assert!(scene.find_object("Box1").is_some());

        let _ = fs::remove_dir_all(&root);
    }
}

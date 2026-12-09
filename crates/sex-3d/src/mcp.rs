// SPDX-License-Identifier: GPL-3.0-only
//! Native Rust Model Context Protocol (MCP) server for Polymour.
//!
//! Speaks JSON-RPC 2.0 over newline-delimited stdio (`McpServer::run_stdio`)
//! or direct line dispatch (`McpServer::handle_json_line`), exposing live
//! `Scene` inspection, modeling primitives, transforms, materials, native
//! `polyops` scripting, headless path-traced PNG previews, and scene export.

use crate::io::{self, Format};
use crate::math::{Aabb, EulerOrder, Mat4, Quat, Vec3};
use crate::primitives;
use crate::render::{self, RenderSettings};
use crate::scene::{Camera, LightKind, Material, Object, ObjectData, Scene, Transform};
use crate::script::{self, SessionLimits};
use base64::Engine as _;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

/// MCP protocol version implemented by this server.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

/// Default server name reported during `initialize`.
pub const SERVER_NAME: &str = "polymour-mcp";

/// Default server version reported during `initialize`.
pub const SERVER_VERSION: &str = "0.1.0";

// Standard JSON-RPC 2.0 error codes.
pub const ERR_PARSE: i64 = -32700;
pub const ERR_INVALID_REQUEST: i64 = -32600;
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
pub const ERR_INVALID_PARAMS: i64 = -32602;
pub const ERR_INTERNAL: i64 = -32603;

/// Configuration for [`McpServer`].
#[derive(Clone, Debug)]
pub struct McpServerConfig {
    pub server_name: String,
    pub server_version: String,
    pub protocol_version: String,
    /// Maximum width in pixels for `render_preview`.
    pub max_preview_width: u32,
    /// Maximum height in pixels for `render_preview`.
    pub max_preview_height: u32,
    /// Maximum samples per pixel for `render_preview`.
    pub max_preview_samples: u32,
    /// Resource limits enforced on `run_script` invocations.
    pub script_limits: SessionLimits,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            server_name: SERVER_NAME.to_string(),
            server_version: SERVER_VERSION.to_string(),
            protocol_version: PROTOCOL_VERSION.to_string(),
            max_preview_width: 512,
            max_preview_height: 512,
            max_preview_samples: 32,
            script_limits: SessionLimits::sandboxed(),
        }
    }
}

/// Live Model Context Protocol (JSON-RPC 2.0) server backed by a Polymour [`Scene`].
#[derive(Clone, Debug)]
pub struct McpServer {
    pub scene: Scene,
    pub config: McpServerConfig,
    pub tx_log: crate::quad_preview::SceneTransactionLog,
}

impl McpServer {
    /// Create a server wrapping `scene` with default configuration.
    pub fn new(scene: Scene) -> Self {
        Self {
            scene,
            config: McpServerConfig::default(),
            tx_log: crate::quad_preview::SceneTransactionLog::new(),
        }
    }

    /// Create a server initialized with Polymour's default startup scene.
    pub fn startup() -> Self {
        Self::new(Scene::startup())
    }

    /// Create a server with explicit configuration.
    pub fn with_config(scene: Scene, config: McpServerConfig) -> Self {
        Self {
            scene,
            config,
            tx_log: crate::quad_preview::SceneTransactionLog::new(),
        }
    }

    /// Immutable access to the live scene.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Mutable access to the live scene.
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// Handle one line-delimited JSON-RPC 2.0 message.
    ///
    /// Returns `None` for blank lines and notifications (messages without `id`).
    /// Returns `Some(json)` for requests and parse/protocol errors.
    pub fn handle_json_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let value: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = jsonrpc_error(Value::Null, ERR_PARSE, &format!("Parse error: {e}"));
                return Some(err.to_string());
            }
        };
        self.handle_value(&value).map(|v| v.to_string())
    }

    /// Handle a parsed JSON-RPC 2.0 value.
    pub fn handle_value(&mut self, req: &Value) -> Option<Value> {
        let Some(obj) = req.as_object() else {
            return Some(jsonrpc_error(Value::Null, ERR_INVALID_REQUEST, "Invalid Request: expected JSON object"));
        };

        let id = obj.get("id").cloned();

        if let Some(v) = obj.get("jsonrpc") {
            if v.as_str() != Some("2.0") {
                return Some(jsonrpc_error(
                    id.unwrap_or(Value::Null),
                    ERR_INVALID_REQUEST,
                    "Invalid Request: jsonrpc must be \"2.0\"",
                ));
            }
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                ERR_INVALID_REQUEST,
                "Invalid Request: missing string \"method\"",
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        // Notifications (no `id` field) must not produce a JSON-RPC response.
        let Some(req_id) = id else {
            if method == "notifications/initialized" || method.starts_with("notifications/") {
                return None;
            }
            // Still ignore response for any notification per JSON-RPC 2.0.
            let _ = self.dispatch(method, &params);
            return None;
        };

        match self.dispatch(method, &params) {
            Ok(result) => Some(jsonrpc_result(req_id, result)),
            Err((code, msg)) => Some(jsonrpc_error(req_id, code, &msg)),
        }
    }

    /// Run the MCP server over `stdin`/`stdout` until EOF, flushing after each response.
    pub fn run_stdio(&mut self) -> std::io::Result<()> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        self.run_io(stdin.lock(), stdout.lock())
    }

    /// Run the line-delimited JSON-RPC loop over arbitrary `BufRead`/`Write` streams.
    pub fn run_io<R: BufRead, W: Write>(&mut self, reader: R, mut writer: W) -> std::io::Result<()> {
        for line in reader.lines() {
            let line = line?;
            if let Some(resp) = self.handle_json_line(&line) {
                writer.write_all(resp.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    fn dispatch(&mut self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "initialize" => Ok(self.handle_initialize()),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tools_call(params),
            "resources/list" => Ok(json!({ "resources": resource_definitions() })),
            "resources/read" => self.handle_resources_read(params),
            _ => Err((ERR_METHOD_NOT_FOUND, format!("Method not found: {method}"))),
        }
    }

    fn handle_initialize(&self) -> Value {
        json!({
            "protocolVersion": self.config.protocol_version,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "subscribe": false, "listChanged": false }
            },
            "serverInfo": {
                "name": self.config.server_name,
                "version": self.config.server_version
            }
        })
    }

    fn handle_resources_read(&self, params: &Value) -> Result<Value, (i64, String)> {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"uri\"".to_string()))?;

        let payload = match uri {
            "polymour://scene/graph" => self.resource_scene_graph(),
            "polymour://scene/materials" => self.resource_scene_materials(),
            "polymour://scene/stats" => self.resource_scene_stats(),
            _ => return Err((ERR_INVALID_PARAMS, format!("Unknown resource URI: {uri}"))),
        };

        Ok(json!({
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": payload.to_string()
                }
            ]
        }))
    }

    fn handle_tools_call(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let obj = params
            .as_object()
            .ok_or_else(|| (ERR_INVALID_PARAMS, "tools/call params must be an object".to_string()))?;

        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;

        let empty_args = Value::Object(serde_json::Map::new());
        let args = match obj.get("arguments") {
            None | Some(Value::Null) => &empty_args,
            Some(v) if v.is_object() => v,
            Some(_) => return Err((ERR_INVALID_PARAMS, "\"arguments\" must be a JSON object".to_string())),
        };

        match name {
            "scene_overview" => Ok(tool_text_ok(self.tool_scene_overview())),
            "create_primitive" => self.tool_create_primitive(args),
            "transform_object" => self.tool_transform_object(args),
            "delete_object" => self.tool_delete_object(args),
            "duplicate_object" => self.tool_duplicate_object(args),
            "set_material" => self.tool_set_material(args),
            "run_script" => self.tool_run_script(args),
            "inspect_mesh" => self.tool_inspect_mesh(args),
            "render_preview" => self.tool_render_preview(args),
            "export_scene" => self.tool_export_scene(args),
            "audit_mesh" => self.tool_audit_mesh(args),
            "voronoi_fracture" => self.tool_voronoi_fracture(args),
            "quad_remesh" => self.tool_quad_remesh(args),
            "uv_auto_atlas" => self.tool_uv_auto_atlas(args),
            "wrangle_mesh" => self.tool_wrangle_mesh(args),
            "export_canvas_html" => self.tool_export_canvas_html(args),
            "eval_pipe" => self.tool_eval_pipe(args),
            "cad_inspect" => self.tool_cad_inspect(args),
            "tx" => self.tool_tx(args),
            "quad_preview" => self.tool_quad_preview(args),
            "export_cad" => self.tool_export_cad(args),
            "import_project" => self.tool_import_project(args),
            _ => Err((ERR_INVALID_PARAMS, format!("Unknown tool: {name}"))),
        }
    }

    // -----------------------------------------------------------------------
    // Resources

    fn resource_scene_graph(&self) -> Value {
        let objects: Vec<Value> = self
            .scene
            .objects
            .iter()
            .enumerate()
            .map(|(idx, obj)| {
                let kind = object_kind_str(&obj.data);
                let parent = obj.parent.and_then(|p| self.scene.objects.get(p)).map(|p| p.name.clone());
                let collection = self.scene.collections.get(obj.collection).map(|c| c.name.as_str()).unwrap_or("Collection");
                let rot_deg = quat_to_euler_deg(obj.transform.rotation);
                let mut entry = json!({
                    "index": idx,
                    "name": obj.name,
                    "type": kind,
                    "parent": parent,
                    "collection": collection,
                    "visible": self.scene.is_visible(idx),
                    "location": vec3_json(obj.transform.location),
                    "rotation_deg": rot_deg,
                    "scale": vec3_json(obj.transform.scale),
                    "modifiers": obj.modifiers.len(),
                    "materials": resolve_material_names(&self.scene, &obj.materials),
                });
                if let ObjectData::Mesh(mi) = obj.data {
                    if let Some(mesh) = self.scene.meshes.get(mi) {
                        entry["vertices"] = json!(mesh.vertex_count());
                        entry["faces"] = json!(mesh.face_count());
                    }
                }
                entry
            })
            .collect();

        json!({
            "scene": self.scene.name,
            "active_object": self.scene.active_object.and_then(|i| self.scene.objects.get(i)).map(|o| o.name.as_str()),
            "active_camera": self.scene.active_camera.and_then(|i| self.scene.objects.get(i)).map(|o| o.name.as_str()),
            "objects": objects
        })
    }

    fn resource_scene_materials(&self) -> Value {
        let mats: Vec<Value> = self
            .scene
            .materials
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                json!({
                    "index": idx,
                    "name": m.name,
                    "base_color": m.base_color,
                    "metallic": m.metallic,
                    "roughness": m.roughness,
                    "emission": vec3_json(m.emission),
                    "emission_strength": m.emission_strength,
                    "ior": m.ior,
                    "transmission": m.transmission,
                    "double_sided": m.double_sided
                })
            })
            .collect();
        json!({
            "count": mats.len(),
            "materials": mats
        })
    }

    fn resource_scene_stats(&self) -> Value {
        let mut mesh_objects = 0usize;
        let mut cameras = 0usize;
        let mut lights = 0usize;
        let mut total_vertices = 0usize;
        let mut total_faces = 0usize;

        for (idx, obj) in self.scene.objects.iter().enumerate() {
            match obj.data {
                ObjectData::Mesh(_) => {
                    mesh_objects += 1;
                    if let Some(m) = self.scene.evaluated_mesh(idx) {
                        total_vertices += m.vertex_count();
                        total_faces += m.face_count();
                    }
                }
                ObjectData::Camera(_) => cameras += 1,
                ObjectData::Light(_) => lights += 1,
                _ => {}
            }
        }

        let bounds = self.scene.bounds();
        json!({
            "scene": self.scene.name,
            "total_objects": self.scene.objects.len(),
            "mesh_objects": mesh_objects,
            "cameras": cameras,
            "lights": lights,
            "materials": self.scene.materials.len(),
            "total_vertices": total_vertices,
            "total_faces": total_faces,
            "bounds": aabb_json(bounds)
        })
    }

    // -----------------------------------------------------------------------
    // Built-in Live 3D Tools

    fn tool_scene_overview(&self) -> Value {
        let mut objects = Vec::new();
        let mut cameras = Vec::new();
        let mut lights = Vec::new();

        for (idx, obj) in self.scene.objects.iter().enumerate() {
            let kind = object_kind_str(&obj.data);
            let mut item = json!({
                "name": obj.name,
                "type": kind,
                "location": vec3_json(obj.transform.location),
                "scale": vec3_json(obj.transform.scale),
                "visible": self.scene.is_visible(idx),
            });
            match &obj.data {
                ObjectData::Mesh(_) => {
                    if let Some(m) = self.scene.evaluated_mesh(idx) {
                        item["vertices"] = json!(m.vertex_count());
                        item["faces"] = json!(m.face_count());
                    }
                    item["materials"] = json!(resolve_material_names(&self.scene, &obj.materials));
                }
                ObjectData::Camera(cam) => {
                    cameras.push(json!({
                        "name": obj.name,
                        "active": self.scene.active_camera == Some(idx),
                        "location": vec3_json(obj.transform.location),
                        "fov_y_deg": cam.fov_y.to_degrees(),
                        "orthographic": cam.ortho_scale.is_some(),
                    }));
                }
                ObjectData::Light(light) => {
                    let light_kind = match light.kind {
                        LightKind::Point => "point",
                        LightKind::Sun => "sun",
                        LightKind::Spot { .. } => "spot",
                        LightKind::Area { .. } => "area",
                    };
                    lights.push(json!({
                        "name": obj.name,
                        "kind": light_kind,
                        "location": vec3_json(obj.transform.location),
                        "color": vec3_json(light.color),
                        "power": light.power,
                    }));
                }
                _ => {}
            }
            objects.push(item);
        }

        let materials: Vec<Value> = self
            .scene
            .materials
            .iter()
            .map(|m| {
                json!({
                    "name": m.name,
                    "base_color": m.base_color,
                    "metallic": m.metallic,
                    "roughness": m.roughness,
                })
            })
            .collect();

        json!({
            "scene": self.scene.name,
            "object_count": self.scene.objects.len(),
            "objects": objects,
            "cameras": cameras,
            "lights": lights,
            "materials": materials,
            "bounds": aabb_json(self.scene.bounds()),
        })
    }

    fn tool_create_primitive(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let kind_raw = args
            .get("kind")
            .or_else(|| args.get("primitive"))
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"kind\"".to_string()))?;

        let size = match args.get("size") {
            None | Some(Value::Null) => 2.0f32,
            Some(v) => {
                let s = v
                    .as_f64()
                    .ok_or_else(|| (ERR_INVALID_PARAMS, "\"size\" must be a number".to_string()))? as f32;
                if !s.is_finite() || s <= 0.0 {
                    return Err((ERR_INVALID_PARAMS, "\"size\" must be a positive finite number".to_string()));
                }
                s
            }
        };

        let radius = size * 0.5;
        let kind_lc = kind_raw.to_ascii_lowercase();
        let (default_name, mesh) = match kind_lc.as_str() {
            "cube" => ("Cube", primitives::cube(size)),
            "plane" => ("Plane", primitives::plane(size)),
            "uv_sphere" | "sphere" => ("Sphere", primitives::uv_sphere(32, 16, radius)),
            "ico_sphere" | "icosphere" => ("IcoSphere", primitives::ico_sphere(2, radius)),
            "cylinder" => ("Cylinder", primitives::cylinder(32, radius, size)),
            "cone" => ("Cone", primitives::cone(32, radius, 0.0, size)),
            "torus" => ("Torus", primitives::torus(48, 12, radius, radius * 0.25)),
            "grid" => ("Grid", primitives::grid(10, 10, size)),
            "monkey" => ("Monkey", primitives::monkey()),
            _ => {
                return Err((
                    ERR_INVALID_PARAMS,
                    format!(
                        "Unsupported primitive \"{kind_raw}\". Expected one of: cube, plane, uv_sphere, ico_sphere, cylinder, cone, torus, grid"
                    ),
                ))
            }
        };

        let base_name = match args.get("name") {
            None | Some(Value::Null) => default_name,
            Some(v) => v
                .as_str()
                .ok_or_else(|| (ERR_INVALID_PARAMS, "\"name\" must be a string".to_string()))?,
        };

        let location = parse_opt_vec3(args, "location")?.unwrap_or(Vec3::ZERO);
        let scale = parse_opt_vec3(args, "scale")?.unwrap_or(Vec3::ONE);

        let verts = mesh.vertex_count();
        let faces = mesh.face_count();
        let idx = self.scene.add_mesh_object(base_name, mesh);
        self.scene.objects[idx].transform.location = location;
        self.scene.objects[idx].transform.scale = scale;
        self.scene.active_object = Some(idx);

        let assigned_name = self.scene.objects[idx].name.clone();
        Ok(tool_text_ok(json!({
            "name": assigned_name,
            "index": idx,
            "kind": kind_lc,
            "vertices": verts,
            "faces": faces,
            "location": vec3_json(location),
            "scale": vec3_json(scale),
        })))
    }

    fn tool_transform_object(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;

        let location = parse_opt_vec3(args, "location")?;
        let rotation_deg = parse_opt_vec3(args, "rotation_deg")?;
        let scale = parse_opt_vec3(args, "scale")?;
        let relative = match args.get("relative") {
            None | Some(Value::Null) => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| (ERR_INVALID_PARAMS, "\"relative\" must be a boolean".to_string()))?,
        };

        let Some(idx) = self.scene.find_object(name) else {
            return Ok(tool_text_err(&format!("Object not found: {name}")));
        };

        let t = &mut self.scene.objects[idx].transform;
        if let Some(loc) = location {
            if relative {
                t.location += loc;
            } else {
                t.location = loc;
            }
        }
        if let Some(rot) = rotation_deg {
            let q = Quat::from_euler_xyz(rot.x.to_radians(), rot.y.to_radians(), rot.z.to_radians());
            if relative {
                t.rotation = (q * t.rotation).normalize();
            } else {
                t.rotation = q;
            }
        }
        if let Some(sc) = scale {
            if relative {
                t.scale = t.scale.mul_elem(sc);
            } else {
                t.scale = sc;
            }
        }

        let updated = *t;
        Ok(tool_text_ok(json!({
            "name": self.scene.objects[idx].name,
            "location": vec3_json(updated.location),
            "rotation_deg": quat_to_euler_deg(updated.rotation),
            "scale": vec3_json(updated.scale),
        })))
    }

    fn tool_delete_object(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;

        let Some(idx) = self.scene.find_object(name) else {
            return Ok(tool_text_err(&format!("Object not found: {name}")));
        };

        let removed = self.scene.remove_object(idx);
        Ok(tool_text_ok(json!({
            "deleted": removed.name,
            "remaining_objects": self.scene.objects.len(),
        })))
    }

    fn tool_duplicate_object(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;

        let new_name = match args.get("new_name") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| (ERR_INVALID_PARAMS, "\"new_name\" must be a string".to_string()))?
                    .to_string(),
            ),
        };
        let offset = parse_opt_vec3(args, "offset")?.unwrap_or(Vec3::ZERO);
        let linked = match args.get("linked") {
            None | Some(Value::Null) => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| (ERR_INVALID_PARAMS, "\"linked\" must be a boolean".to_string()))?,
        };

        let Some(src_idx) = self.scene.find_object(name) else {
            return Ok(tool_text_err(&format!("Object not found: {name}")));
        };

        let mut cloned = self.scene.objects[src_idx].clone();
        if let Some(ref custom) = new_name {
            cloned.name = custom.clone();
        }
        cloned.transform.location += offset;

        if !linked {
            if let ObjectData::Mesh(mi) = cloned.data {
                if let Some(mesh) = self.scene.meshes.get(mi).cloned() {
                    let mesh_name = self.scene.mesh_names.get(mi).cloned().unwrap_or_else(|| cloned.name.clone());
                    let new_mi = self.scene.add_mesh(&mesh_name, mesh);
                    cloned.data = ObjectData::Mesh(new_mi);
                }
            }
        }

        let new_idx = self.scene.add_object(cloned);
        self.scene.active_object = Some(new_idx);

        let obj = &self.scene.objects[new_idx];
        Ok(tool_text_ok(json!({
            "source": name,
            "name": obj.name,
            "index": new_idx,
            "location": vec3_json(obj.transform.location),
        })))
    }

    fn tool_set_material(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let obj_name = args
            .get("object")
            .or_else(|| args.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"object\"".to_string()))?;

        let mat_name_opt = match args.get("material_name") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| (ERR_INVALID_PARAMS, "\"material_name\" must be a string".to_string()))?
                    .to_string(),
            ),
        };
        let base_color = parse_opt_color(args, "base_color")?;
        let metallic = parse_opt_unit_f32(args, "metallic")?;
        let roughness = parse_opt_unit_f32(args, "roughness")?;

        let Some(obj_idx) = self.scene.find_object(obj_name) else {
            return Ok(tool_text_err(&format!("Object not found: {obj_name}")));
        };

        let mat_idx = if let Some(ref mname) = mat_name_opt {
            if let Some(existing) = self.scene.materials.iter().position(|m| m.name == *mname) {
                existing
            } else {
                let mut m = Material::default();
                m.name = mname.clone();
                self.scene.add_material(m)
            }
        } else if let Some(&slot0) = self.scene.objects[obj_idx].materials.first() {
            if slot0 < self.scene.materials.len() {
                slot0
            } else {
                let mut m = Material::default();
                m.name = format!("{obj_name}_Material");
                self.scene.add_material(m)
            }
        } else {
            let mut m = Material::default();
            m.name = format!("{obj_name}_Material");
            self.scene.add_material(m)
        };

        let mat = &mut self.scene.materials[mat_idx];
        if let Some(c) = base_color {
            mat.base_color = c;
        }
        if let Some(m) = metallic {
            mat.metallic = m;
        }
        if let Some(r) = roughness {
            mat.roughness = r;
        }

        let mat_snapshot = json!({
            "object": obj_name,
            "material_index": mat_idx,
            "material_name": mat.name,
            "base_color": mat.base_color,
            "metallic": mat.metallic,
            "roughness": mat.roughness,
        });

        let slots = &mut self.scene.objects[obj_idx].materials;
        if slots.is_empty() {
            slots.push(mat_idx);
        } else {
            slots[0] = mat_idx;
        }

        Ok(tool_text_ok(mat_snapshot))
    }

    fn tool_run_script(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let src = args
            .get("script")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"script\"".to_string()))?;

        let has_header = src
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .is_some_and(|l| l.starts_with("polyops "));

        let program = if has_header {
            src.to_string()
        } else {
            format!("polyops 1\n{src}\n")
        };

        match script::run_with_limits(&mut self.scene, &program, self.config.script_limits) {
            Ok(report) => Ok(tool_text_ok(json!({
                "commands": report.commands,
                "created": report.created,
                "replies": report.replies,
                "complete": report.complete,
            }))),
            Err(e) => Ok(tool_text_err(&format!("Script error: {e}"))),
        }
    }

    fn tool_inspect_mesh(&self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;

        let Some(idx) = self.scene.find_object(name) else {
            return Ok(tool_text_err(&format!("Object not found: {name}")));
        };

        let Some(mesh) = self.scene.evaluated_mesh(idx) else {
            return Ok(tool_text_err(&format!("Object \"{name}\" is not a mesh")));
        };

        let mut triangles = 0usize;
        let mut quads = 0usize;
        let mut ngons = 0usize;
        for f in &mesh.faces {
            match f.len() {
                3 => triangles += 1,
                4 => quads += 1,
                n if n > 4 => ngons += 1,
                _ => {}
            }
        }

        let world_bounds = self
            .scene
            .world_mesh(idx)
            .map(|(wm, _)| wm.bounds())
            .unwrap_or(Aabb::EMPTY);

        let obj = &self.scene.objects[idx];
        Ok(tool_text_ok(json!({
            "name": obj.name,
            "vertex_count": mesh.vertex_count(),
            "edge_count": mesh.edges().len(),
            "face_count": mesh.face_count(),
            "triangles": triangles,
            "quads": quads,
            "ngons": ngons,
            "has_uvs": mesh.has_uvs(),
            "euler_characteristic": mesh.euler_characteristic(),
            "local_bounds": aabb_json(mesh.bounds()),
            "world_bounds": aabb_json(world_bounds),
            "modifiers_count": obj.modifiers.len(),
            "materials": resolve_material_names(&self.scene, &obj.materials),
        })))
    }

    fn tool_render_preview(&self, args: &Value) -> Result<Value, (i64, String)> {
        let width = parse_opt_u32(args, "width")?
            .unwrap_or(256)
            .clamp(16, self.config.max_preview_width.max(16));
        let height = parse_opt_u32(args, "height")?
            .unwrap_or(192)
            .clamp(16, self.config.max_preview_height.max(16));
        let samples = parse_opt_u32(args, "samples")?
            .unwrap_or(8)
            .clamp(1, self.config.max_preview_samples.max(1));
        let max_bounces = parse_opt_u32(args, "max_bounces")?.unwrap_or(4).clamp(0, 16);

        let settings = RenderSettings {
            width,
            height,
            samples,
            max_bounces,
            ..RenderSettings::default()
        };

        let gpu = crate::gpu::GpuRenderer::auto();
        let (color, gpu_report) = if self.scene.active_camera.is_some() {
            gpu.render_scene(&self.scene, &settings)
        } else {
            let mut temp = self.scene.clone();
            let bounds = temp.bounds();
            let target = if bounds.is_empty() { Vec3::ZERO } else { bounds.center() };
            let radius = if bounds.is_empty() { 2.0 } else { bounds.size().length().max(1.0) };
            let eye = target + Vec3::new(radius * 1.8, -radius * 1.8, radius * 1.2);
            let cam_idx = temp.add_object(Object::new("_McpPreviewCamera", ObjectData::Camera(Camera::default())));
            temp.objects[cam_idx].transform = Transform::from_matrix(&Mat4::look_at(eye, target, Vec3::Z).inverse());
            temp.active_camera = Some(cam_idx);
            gpu.render_scene(&temp, &settings)
        };

        let rgba = render::to_srgb8(&color);
        let png_bytes = encode_rgba_png(color.width, color.height, &rgba)
            .map_err(|e| (ERR_INTERNAL, format!("PNG encode failed: {e}")))?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

        let meta = json!({
            "width": color.width,
            "height": color.height,
            "samples": samples,
            "backend": format!("{:?}", gpu_report.backend),
            "render_ms": gpu_report.total_ms,
            "png_bytes": png_bytes.len(),
        });

        Ok(json!({
            "content": [
                {
                    "type": "image",
                    "data": b64,
                    "mimeType": "image/png"
                },
                {
                    "type": "text",
                    "text": meta.to_string()
                }
            ],
            "isError": false
        }))
    }

    fn tool_export_scene(&self, args: &Value) -> Result<Value, (i64, String)> {
        let fmt_raw = args
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"format\"".to_string()))?;

        let Some(format) = Format::from_extension(fmt_raw) else {
            return Err((
                ERR_INVALID_PARAMS,
                format!("Unsupported export format \"{fmt_raw}\". Expected one of: obj, stl, ply, gltf, glb, blend, fbx"),
            ));
        };

        let path_opt = match args.get("path") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| (ERR_INVALID_PARAMS, "\"path\" must be a string".to_string()))?,
            ),
        };

        if let Some(path) = path_opt {
            let bytes = match io::export(&self.scene, format) {
                Ok(b) => b,
                Err(e) => return Ok(tool_text_err(&format!("Export failed: {e}"))),
            };
            if let Some(parent) = std::path::Path::new(path).parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        return Ok(tool_text_err(&format!("Failed to create directory: {e}")));
                    }
                }
            }
            if let Err(e) = std::fs::write(path, &bytes) {
                return Ok(tool_text_err(&format!("Failed to write file \"{path}\": {e}")));
            }
            return Ok(tool_text_ok(json!({
                "format": format.extension(),
                "path": path,
                "bytes_written": bytes.len(),
            })));
        }

        // No path supplied: return ASCII text for text-capable formats, base64 for binary formats.
        match format {
            Format::Obj | Format::Gltf => {
                let bytes = match io::export(&self.scene, format) {
                    Ok(b) => b,
                    Err(e) => return Ok(tool_text_err(&format!("Export failed: {e}"))),
                };
                let text = String::from_utf8_lossy(&bytes).into_owned();
                Ok(json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }))
            }
            Format::Stl => {
                let bytes = io::stl::export_ascii(&self.scene);
                let text = String::from_utf8_lossy(&bytes).into_owned();
                Ok(json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }))
            }
            Format::Ply => {
                let bytes = io::ply::export_ascii(&self.scene);
                let text = String::from_utf8_lossy(&bytes).into_owned();
                Ok(json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }))
            }
            Format::Glb | Format::Blend | Format::Fbx => {
                let bytes = match io::export(&self.scene, format) {
                    Ok(b) => b,
                    Err(e) => return Ok(tool_text_err(&format!("Export failed: {e}"))),
                };
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                Ok(tool_text_ok(json!({
                    "format": format.extension(),
                    "encoding": "base64",
                    "bytes": bytes.len(),
                    "data": b64,
                })))
            }
        }
    }

    fn tool_audit_mesh(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;
        let auto_fix = args.get("auto_fix").and_then(Value::as_bool).unwrap_or(false);
        let obj_idx = self
            .scene
            .find_object(name)
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
        let mesh_idx = match self.scene.objects[obj_idx].data {
            ObjectData::Mesh(idx) => idx,
            _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
        };
        let fix_summary = if auto_fix {
            let r = crate::beyond::auto_fix_mesh(&mut self.scene.meshes[mesh_idx]);
            Some(json!({
                "vertices_welded": r.vertices_welded,
                "degenerate_faces_removed": r.degenerate_faces_removed,
                "ngons_triangulated": r.ngons_triangulated,
                "faces_flipped": r.faces_flipped,
            }))
        } else {
            None
        };
        let audit = crate::beyond::audit_mesh(&self.scene.meshes[mesh_idx]);
        Ok(tool_text_ok(json!({
            "name": name,
            "readiness_score": audit.readiness_score,
            "game_score": audit.game_score,
            "subd_score": audit.subd_score,
            "print3d_score": audit.print3d_score,
            "non_manifold_edge_count": audit.non_manifold_edge_count,
            "open_boundary_edge_count": audit.open_boundary_edge_count,
            "ngon_count": audit.ngon_count,
            "high_valence_pole_count": audit.high_valence_pole_count,
            "degenerate_face_count": audit.degenerate_face_count,
            "issue_count": audit.issues.len(),
            "auto_fix": fix_summary,
        })))
    }

    fn tool_voronoi_fracture(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;
        let count = args.get("count").and_then(Value::as_u64).unwrap_or(8).clamp(2, 64) as usize;
        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(42);
        let explode = args.get("explode_scale").and_then(Value::as_f64).unwrap_or(0.05) as f32;
        let obj_idx = self
            .scene
            .find_object(name)
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
        let (mesh_clone, xform, collection) = match self.scene.objects[obj_idx].data {
            ObjectData::Mesh(idx) => (
                self.scene.meshes[idx].clone(),
                self.scene.objects[obj_idx].transform.clone(),
                self.scene.objects[obj_idx].collection,
            ),
            _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
        };
        let opts = crate::fracture::FractureOptions {
            distribution: crate::fracture::SeedDistribution::Uniform { count, seed },
            explode_scale: explode,
            ..Default::default()
        };
        let res = crate::fracture::voronoi_fracture(&mesh_clone, &opts);
        let mut shard_names = Vec::with_capacity(res.shards.len());
        for shard in res.shards {
            let sname = format!("{name}_shard_{}", shard.id);
            let mid = self.scene.add_mesh(&sname, shard.mesh);
            let mut obj = Object::new(&sname, ObjectData::Mesh(mid));
            obj.transform = xform.clone();
            obj.collection = collection;
            self.scene.add_object(obj);
            shard_names.push(sname);
        }
        Ok(tool_text_ok(json!({
            "source": name,
            "shards_created": shard_names.len(),
            "glue_bonds": res.glue.bonds.len(),
            "shard_names": shard_names,
        })))
    }

    fn tool_quad_remesh(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;
        let target_edge_len = (args.get("target_edge_len").and_then(Value::as_f64).unwrap_or(0.25) as f32).max(0.02);
        let obj_idx = self
            .scene
            .find_object(name)
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
        let mesh_idx = match self.scene.objects[obj_idx].data {
            ObjectData::Mesh(idx) => idx,
            _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
        };
        let opts = crate::retopo::QuadRemeshOptions {
            target_edge_len,
            ..Default::default()
        };
        let (remeshed, report) = crate::retopo::quad_remesh(&self.scene.meshes[mesh_idx], &opts);
        self.scene.meshes[mesh_idx] = remeshed;
        Ok(tool_text_ok(json!({
            "name": name,
            "vertex_count": report.vertex_count,
            "face_count": report.face_count,
            "quad_ratio": report.quad_ratio,
            "mean_surface_error": report.mean_surface_error,
        })))
    }

    fn tool_uv_auto_atlas(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;
        let resolution = args.get("resolution").and_then(Value::as_u64).unwrap_or(1024).clamp(64, 4096) as u32;
        let padding_px = args.get("padding_px").and_then(Value::as_u64).unwrap_or(4) as u32;
        let obj_idx = self
            .scene
            .find_object(name)
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
        let mesh_idx = match self.scene.objects[obj_idx].data {
            ObjectData::Mesh(idx) => idx,
            _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
        };
        let opts = crate::uv_pro::AtlasOptions {
            resolution,
            padding_px,
            ..Default::default()
        };
        let report = crate::uv_pro::auto_atlas_unwrap_and_pack(&mut self.scene.meshes[mesh_idx], &opts);
        Ok(tool_text_ok(json!({
            "name": name,
            "chart_count": report.chart_count,
            "fill_ratio": report.fill_ratio,
            "max_distortion": report.max_distortion,
        })))
    }

    fn tool_wrangle_mesh(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"name\"".to_string()))?;
        let expr = args
            .get("expr")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"expr\"".to_string()))?;
        let obj_idx = self
            .scene
            .find_object(name)
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
        let mesh_idx = match self.scene.objects[obj_idx].data {
            ObjectData::Mesh(idx) => idx,
            _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
        };
        match crate::procedural_sops::wrangle_mesh(&mut self.scene.meshes[mesh_idx], expr) {
            Ok(modified) => Ok(tool_text_ok(json!({
                "name": name,
                "vertices_modified": modified,
            }))),
            Err(e) => Ok(tool_text_err(&format!("Wrangle error: {e}"))),
        }
    }

    fn tool_export_canvas_html(&self, args: &Value) -> Result<Value, (i64, String)> {
        let html = crate::canvas_export::render_canvas_html(&self.scene, &crate::canvas_export::RenderInfo::default());
        if let Some(path) = args.get("path").and_then(Value::as_str) {
            match std::fs::write(path, &html) {
                Ok(()) => Ok(tool_text_ok(json!({ "path": path, "bytes": html.len() }))),
                Err(e) => Ok(tool_text_err(&format!("Failed to write {path}: {e}"))),
            }
        } else {
            Ok(tool_text_ok(json!({ "bytes": html.len(), "html": html })))
        }
    }

    fn tool_eval_pipe(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let script = args
            .get("script")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"script\"".to_string()))?;
        let lint = args.get("lint").and_then(Value::as_bool).unwrap_or(true);
        let with_quad = args.get("quad_preview").and_then(Value::as_bool).unwrap_or(false);

        let res = match crate::pipe_dsl::eval_pipe(script) {
            Ok(r) => r,
            Err(e) => return Ok(tool_text_err(&format!("Pipe DSL error: {e}"))),
        };
        self.scene = res.scene;
        let warnings: Vec<Value> = if lint {
            crate::cad_inspect::craftsmanship_lint(&self.scene, 0.01)
                .into_iter()
                .map(|w| json!({ "kind": format!("{:?}", w.kind), "message": w.message }))
                .collect()
        } else {
            Vec::new()
        };

        let mut summary = json!({
            "unit": res.unit,
            "parts": res.parts,
            "queries": res.queries,
            "eval_ms": res.eval_ms,
        });
        if !warnings.is_empty() {
            summary["warnings"] = Value::Array(warnings);
        }

        if with_quad {
            let png = crate::quad_preview::render_quad_png(&self.scene, 640, 480);
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
            Ok(json!({
                "content": [
                    { "type": "image", "data": b64, "mimeType": "image/png" },
                    { "type": "text", "text": summary.to_string() }
                ],
                "isError": false
            }))
        } else {
            Ok(tool_text_ok(summary))
        }
    }

    fn tool_cad_inspect(&self, args: &Value) -> Result<Value, (i64, String)> {
        let mut out = serde_json::Map::new();
        if let Some(name) = args.get("part").and_then(Value::as_str) {
            let obj_idx = self
                .scene
                .find_object(name)
                .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Object not found: {name}")))?;
            let mesh_idx = match self.scene.objects[obj_idx].data {
                ObjectData::Mesh(idx) => idx,
                _ => return Ok(tool_text_err(&format!("Object '{name}' is not a mesh"))),
            };
            let facts = crate::cad_inspect::extract_cad_facts(&self.scene.meshes[mesh_idx], name);
            out.insert("facts".into(), facts.to_compact_json());
            if let Some(z) = args.get("section_z").and_then(Value::as_f64) {
                let sec = crate::cad_inspect::slice_section(&self.scene.meshes[mesh_idx], z as f32);
                out.insert(
                    "section".into(),
                    json!({
                        "z": z,
                        "net_area": sec.net_area,
                        "perimeter": sec.total_perimeter,
                        "outer_loops": sec.outer_count,
                        "hole_loops": sec.hole_count,
                    }),
                );
            }
        }
        if args.get("contacts").and_then(Value::as_bool).unwrap_or(false) {
            let graph = crate::cad_inspect::build_assembly_contact_graph(&self.scene, 1e-3, 0.05);
            let pairs: Vec<Value> = graph
                .contacts
                .iter()
                .map(|c| {
                    json!({
                        "a": c.object_a,
                        "b": c.object_b,
                        "relation": format!("{:?}", c.relation),
                        "clearance": c.clearance,
                    })
                })
                .collect();
            out.insert("contacts".into(), Value::Array(pairs));
        }
        if args.get("lint").and_then(Value::as_bool).unwrap_or(false) {
            let min_wall = args.get("min_wall").and_then(Value::as_f64).unwrap_or(0.01) as f32;
            let warns: Vec<Value> = crate::cad_inspect::craftsmanship_lint(&self.scene, min_wall)
                .into_iter()
                .map(|w| json!({ "kind": format!("{:?}", w.kind), "message": w.message }))
                .collect();
            if !warns.is_empty() {
                out.insert("warnings".into(), Value::Array(warns));
            }
        }
        Ok(tool_text_ok(Value::Object(out)))
    }

    fn tool_tx(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"action\"".to_string()))?;
        match action {
            "checkpoint" => {
                let label = args.get("label").and_then(Value::as_str).unwrap_or("checkpoint");
                let idx = self.tx_log.checkpoint(&self.scene, label);
                Ok(tool_text_ok(json!({ "action": "checkpoint", "index": idx, "label": label })))
            }
            "rollback" => {
                let label = args.get("label").and_then(Value::as_str);
                match self.tx_log.rollback(&mut self.scene, label) {
                    Ok(restored) => Ok(tool_text_ok(json!({ "action": "rollback", "restored": restored }))),
                    Err(e) => Ok(tool_text_err(&format!("Rollback failed: {e:?}"))),
                }
            }
            "commit" => {
                let cleared = self.tx_log.commit();
                Ok(tool_text_ok(json!({ "action": "commit", "cleared": cleared })))
            }
            "list" => {
                let list: Vec<Value> = self
                    .tx_log
                    .list()
                    .into_iter()
                    .map(|c| {
                        json!({
                            "index": c.index,
                            "label": c.label,
                            "objects": c.object_count,
                            "meshes": c.mesh_count,
                        })
                    })
                    .collect();
                Ok(tool_text_ok(json!({ "checkpoints": list })))
            }
            _ => Err((ERR_INVALID_PARAMS, format!("Unknown tx action: {action}"))),
        }
    }

    fn tool_quad_preview(&self, args: &Value) -> Result<Value, (i64, String)> {
        let width = args.get("width").and_then(Value::as_u64).unwrap_or(640).clamp(128, 1280) as u32;
        let height = args.get("height").and_then(Value::as_u64).unwrap_or(480).clamp(128, 960) as u32;
        let view = args.get("view").and_then(Value::as_str).unwrap_or("quad");
        let png = if view == "quad" {
            crate::quad_preview::render_quad_png(&self.scene, width, height)
        } else {
            let angle = crate::quad_preview::ViewAngle::from_name(view)
                .ok_or_else(|| (ERR_INVALID_PARAMS, format!("Unknown view angle: {view}")))?;
            crate::quad_preview::render_view_png(&self.scene, angle, width, height)
        };
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        Ok(json!({
            "content": [
                { "type": "image", "data": b64, "mimeType": "image/png" },
                { "type": "text", "text": json!({ "view": view, "width": width, "height": height, "png_bytes": png.len() }).to_string() }
            ],
            "isError": false
        }))
    }

    fn tool_export_cad(&self, args: &Value) -> Result<Value, (i64, String)> {
        let fmt = args
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"format\"".to_string()))?;
        let unit = match args.get("unit").and_then(Value::as_str).unwrap_or("mm") {
            "m" | "meter" => crate::cad_export::CadUnit::Meter,
            "cm" | "centimeter" => crate::cad_export::CadUnit::Centimeter,
            _ => crate::cad_export::CadUnit::Millimeter,
        };
        let path = args.get("path").and_then(Value::as_str);
        match fmt {
            "step" | "stp" => {
                let text = crate::cad_export::export_step(&self.scene, unit);
                if let Some(p) = path {
                    std::fs::write(p, &text).map_err(|e| (ERR_INTERNAL, format!("Write failed: {e}")))?;
                    Ok(tool_text_ok(json!({ "format": "step", "unit": unit.label(), "path": p, "bytes": text.len() })))
                } else {
                    Ok(tool_text_ok(json!({ "format": "step", "unit": unit.label(), "bytes": text.len(), "data": text })))
                }
            }
            "3mf" => {
                let bytes = crate::cad_export::export_3mf(&self.scene, unit);
                if let Some(p) = path {
                    std::fs::write(p, &bytes).map_err(|e| (ERR_INTERNAL, format!("Write failed: {e}")))?;
                    Ok(tool_text_ok(json!({ "format": "3mf", "unit": unit.label(), "path": p, "bytes": bytes.len() })))
                } else {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                    Ok(tool_text_ok(json!({ "format": "3mf", "unit": unit.label(), "encoding": "base64", "bytes": bytes.len(), "data": b64 })))
                }
            }
            "svg" => {
                let svg = crate::cad_export::export_blueprint_svg(&self.scene, unit);
                if let Some(p) = path {
                    std::fs::write(p, &svg).map_err(|e| (ERR_INTERNAL, format!("Write failed: {e}")))?;
                    Ok(tool_text_ok(json!({ "format": "svg", "unit": unit.label(), "path": p, "bytes": svg.len() })))
                } else {
                    Ok(tool_text_ok(json!({ "format": "svg", "unit": unit.label(), "bytes": svg.len(), "data": svg })))
                }
            }
            _ => Err((ERR_INVALID_PARAMS, format!("Unsupported CAD format: {fmt} (expected step, 3mf, svg)"))),
        }
    }

    fn tool_import_project(&mut self, args: &Value) -> Result<Value, (i64, String)> {
        let engine = args
            .get("engine")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"engine\" (unity|unreal)".to_string()))?;
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "Missing required string parameter \"path\"".to_string()))?;
        let src = std::path::Path::new(path_str);
        match engine {
            "unity" => match crate::import_unity::import_unity_project(src) {
                Ok((scene, report)) => {
                    self.scene = scene;
                    Ok(tool_text_ok(json!({
                        "engine": "unity",
                        "objects_imported": report.objects_imported,
                        "meshes_imported": report.meshes_imported,
                        "materials_imported": report.materials_imported,
                        "lights_imported": report.lights_imported,
                        "cameras_imported": report.cameras_imported,
                        "scripts_found": report.scripts_found.len(),
                        "warnings": report.warnings,
                    })))
                }
                Err(e) => Ok(tool_text_err(&format!("Unity import error: {e}"))),
            },
            "unreal" => match crate::import_unreal::import_unreal_project(src) {
                Ok((scene, info, report)) => {
                    self.scene = scene;
                    Ok(tool_text_ok(json!({
                        "engine": "unreal",
                        "engine_association": info.engine_association,
                        "actors_imported": report.actors_imported,
                        "meshes_created": report.meshes_created,
                        "materials_created": report.materials_created,
                        "lights_created": report.lights_created,
                        "cameras_created": report.cameras_created,
                        "uassets_inventoried": report.uasset_summaries.len(),
                        "blueprint_actors": report.blueprint_actors.len(),
                        "warnings": report.warnings,
                    })))
                }
                Err(e) => Ok(tool_text_err(&format!("Unreal import error: {e}"))),
            },
            _ => Err((ERR_INVALID_PARAMS, format!("Unsupported engine: {engine} (expected unity or unreal)"))),
        }
    }
}

// ---------------------------------------------------------------------------
// MCP Schemas

fn resource_definitions() -> Value {
    json!([
        {
            "uri": "polymour://scene/graph",
            "name": "Scene Graph",
            "description": "JSON object hierarchy, transforms, types, and polycounts",
            "mimeType": "application/json"
        },
        {
            "uri": "polymour://scene/materials",
            "name": "Scene Materials",
            "description": "JSON material list with base color, metallic, and roughness",
            "mimeType": "application/json"
        },
        {
            "uri": "polymour://scene/stats",
            "name": "Scene Statistics",
            "description": "Total objects, vertices, faces, and world-space bounding box",
            "mimeType": "application/json"
        }
    ])
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "scene_overview",
            "description": "Return a concise structured summary of all objects, cameras, lights, materials, and world-space bounds in the live Polymour scene.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "create_primitive",
            "description": "Create a 3D primitive mesh object in the live scene.",
            "inputSchema": {
                "type": "object",
                "required": ["kind"],
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["cube", "plane", "uv_sphere", "ico_sphere", "cylinder", "cone", "torus", "grid"],
                        "description": "Primitive mesh type to create."
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional object name (made unique automatically)."
                    },
                    "location": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "World/local [x, y, z] location."
                    },
                    "scale": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Object [x, y, z] scale."
                    },
                    "size": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Overall primitive size in metres (default 2.0)."
                    }
                }
            }
        },
        {
            "name": "transform_object",
            "description": "Set or offset location, Euler XYZ rotation (degrees), and scale of a named object.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Name of the target object." },
                    "location": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3
                    },
                    "rotation_deg": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "XYZ Euler rotation in degrees."
                    },
                    "scale": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3
                    },
                    "relative": {
                        "type": "boolean",
                        "description": "When true, offset location/rotation/scale relative to current transform (default false)."
                    }
                }
            }
        },
        {
            "name": "delete_object",
            "description": "Remove a named object from the live scene.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Name of the object to delete." }
                }
            }
        },
        {
            "name": "duplicate_object",
            "description": "Clone a named object with an optional new name and location offset.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Source object name." },
                    "new_name": { "type": "string", "description": "Optional name for the clone." },
                    "offset": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional [x, y, z] translation offset applied to the clone."
                    },
                    "linked": {
                        "type": "boolean",
                        "description": "Share mesh datablock with source instead of cloning mesh data (default false)."
                    }
                }
            }
        },
        {
            "name": "set_material",
            "description": "Assign or update a Principled PBR material (base_color, metallic, roughness) on an object.",
            "inputSchema": {
                "type": "object",
                "required": ["object"],
                "properties": {
                    "object": { "type": "string", "description": "Target object name." },
                    "material_name": { "type": "string", "description": "Optional material name to create or reuse." },
                    "base_color": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 3,
                        "maxItems": 4,
                        "description": "Linear RGB or RGBA color with components in [0, 1]."
                    },
                    "metallic": { "type": "number", "minimum": 0, "maximum": 1 },
                    "roughness": { "type": "number", "minimum": 0, "maximum": 1 }
                }
            }
        },
        {
            "name": "run_script",
            "description": "Execute Polymour polyops script lines atomically against the live scene.",
            "inputSchema": {
                "type": "object",
                "required": ["script"],
                "properties": {
                    "script": {
                        "type": "string",
                        "description": "Polyops command lines (a `polyops 1` header is added automatically if omitted)."
                    }
                }
            }
        },
        {
            "name": "inspect_mesh",
            "description": "Return detailed topology statistics (vertex/edge/face counts, tri/quad/ngon breakdown, AABB, UV status) for a named mesh object.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Name of the mesh object to inspect." }
                }
            }
        },
        {
            "name": "render_preview",
            "description": "Render a headless CPU path-traced PNG preview of the current scene and return it as an MCP image content block.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "minimum": 16, "maximum": 512, "description": "Image width in pixels (default 256)." },
                    "height": { "type": "integer", "minimum": 16, "maximum": 512, "description": "Image height in pixels (default 192)." },
                    "samples": { "type": "integer", "minimum": 1, "maximum": 32, "description": "Path tracer samples per pixel (default 8)." },
                    "max_bounces": { "type": "integer", "minimum": 0, "maximum": 16, "description": "Maximum light bounces (default 4)." }
                }
            }
        },
        {
            "name": "export_scene",
            "description": "Export the live scene to obj, stl, ply, gltf, glb, blend, or fbx at a file path (or inline text/base64 when path is omitted).",
            "inputSchema": {
                "type": "object",
                "required": ["format"],
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["obj", "stl", "ply", "gltf", "glb", "blend", "fbx"],
                        "description": "Output 3D file format."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional destination file path. If omitted, ASCII formats return text inline and binary formats return base64."
                    }
                }
            }
        },
        {
            "name": "audit_mesh",
            "description": "Run Polymour's real-time topology & game/SubD/3D-print readiness linter on a mesh object, with optional auto-fix.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "auto_fix": { "type": "boolean", "description": "If true, weld duplicate verts, remove degenerate faces, and recalculate outward normals before auditing." }
                }
            }
        },
        {
            "name": "voronoi_fracture",
            "description": "Shatter a mesh object into 3D Voronoi shards with a breakable glue constraint network.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "count": { "type": "integer", "description": "Number of Voronoi shards (2..64)." },
                    "seed": { "type": "integer" },
                    "explode_scale": { "type": "number" }
                }
            }
        },
        {
            "name": "quad_remesh",
            "description": "Run Polymour's 4-RoSy field-aligned quad auto-remesher on a mesh object.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "target_edge_len": { "type": "number" }
                }
            }
        },
        {
            "name": "uv_auto_atlas",
            "description": "Unwrap and skyline-pack UVs with xatlas-style charting and pixel-accurate padding.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "resolution": { "type": "integer" },
                    "padding_px": { "type": "integer" }
                }
            }
        },
        {
            "name": "wrangle_mesh",
            "description": "Evaluate a VEX-style Attribute Wrangle expression over a mesh's vertices (e.g. '@P.y += sin(@P.x * 3.0) * 0.25;').",
            "inputSchema": {
                "type": "object",
                "required": ["name", "expr"],
                "properties": {
                    "name": { "type": "string" },
                    "expr": { "type": "string" }
                }
            }
        },
        {
            "name": "export_canvas_html",
            "description": "Export the live scene as a self-contained Polymour Interactive HTML Canvas audit document.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional output .html path." }
                }
            }
        },
        {
            "name": "eval_pipe",
            "description": "Evaluate a declarative Polymour-Pipe CAD script (box | bevel(sel='top_rim') | shell | cut | on) into the live scene with optional 1-turn quad preview and zero-noise craftsmanship lint.",
            "inputSchema": {
                "type": "object",
                "required": ["script"],
                "properties": {
                    "script": { "type": "string" },
                    "lint": { "type": "boolean" },
                    "quad_preview": { "type": "boolean" }
                }
            }
        },
        {
            "name": "cad_inspect",
            "description": "Extract deterministic CAD facts (Euler genus, planar regions, bores/bosses, wall thickness, symmetry), 2D Z cross-sections, pairwise assembly contact graph, and craftsmanship lint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part": { "type": "string" },
                    "section_z": { "type": "number" },
                    "contacts": { "type": "boolean" },
                    "lint": { "type": "boolean" },
                    "min_wall": { "type": "number" }
                }
            }
        },
        {
            "name": "tx",
            "description": "Transactional scene checkpoints: checkpoint, rollback, commit, or list.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "commit", "list"] },
                    "label": { "type": "string" }
                }
            }
        },
        {
            "name": "quad_preview",
            "description": "Zero-GPU millisecond 4-view (ISO/FRONT/RIGHT/TOP) or single-view studio PNG preview with SSAO-lite and CAD silhouettes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "view": { "type": "string", "enum": ["quad", "iso", "front", "back", "right", "left", "top"] },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" }
                }
            }
        },
        {
            "name": "export_cad",
            "description": "Export the live scene to ISO 10303-21 .step (AP214), .3mf, or a dimensioned 1200x900 vector .svg engineering blueprint.",
            "inputSchema": {
                "type": "object",
                "required": ["format"],
                "properties": {
                    "format": { "type": "string", "enum": ["step", "3mf", "svg"] },
                    "unit": { "type": "string", "enum": ["mm", "cm", "m"] },
                    "path": { "type": "string" }
                }
            }
        },
        {
            "name": "import_project",
            "description": "Import a Unity or Unreal Engine project directory directly into the live Polymour scene and report converted meshes, materials, lights, cameras, and scripts/Blueprints.",
            "inputSchema": {
                "type": "object",
                "required": ["engine", "path"],
                "properties": {
                    "engine": { "type": "string", "enum": ["unity", "unreal"] },
                    "path": { "type": "string" }
                }
            }
        }
    ])
}

// ---------------------------------------------------------------------------
// Helpers

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_text_ok(payload: Value) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": payload.to_string()
            }
        ],
        "isError": false
    })
}

fn tool_text_err(message: &str) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": message
            }
        ],
        "isError": true
    })
}

fn object_kind_str(data: &ObjectData) -> &'static str {
    match data {
        ObjectData::Empty => "empty",
        ObjectData::Mesh(_) => "mesh",
        ObjectData::Camera(_) => "camera",
        ObjectData::Light(_) => "light",
        ObjectData::Armature(_) => "armature",
        ObjectData::Lattice(_) => "lattice",
        ObjectData::GreasePencil(_) => "grease_pencil",
    }
}

fn resolve_material_names(scene: &Scene, slots: &[usize]) -> Vec<String> {
    slots
        .iter()
        .map(|&idx| {
            scene
                .materials
                .get(idx)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "Default".to_string())
        })
        .collect()
}

fn vec3_json(v: Vec3) -> Value {
    json!([v.x, v.y, v.z])
}

fn quat_to_euler_deg(q: Quat) -> Value {
    let e = q.to_euler(EulerOrder::XYZ);
    json!([e[0].to_degrees(), e[1].to_degrees(), e[2].to_degrees()])
}

fn aabb_json(b: Aabb) -> Value {
    if b.is_empty() {
        Value::Null
    } else {
        json!({
            "min": vec3_json(b.min),
            "max": vec3_json(b.max),
            "center": vec3_json(b.center()),
            "size": vec3_json(b.size()),
        })
    }
}

fn parse_opt_vec3(args: &Value, key: &str) -> Result<Option<Vec3>, (i64, String)> {
    let Some(val) = args.get(key) else { return Ok(None) };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}\" must be an array of 3 numbers")))?;
    if arr.len() != 3 {
        return Err((ERR_INVALID_PARAMS, format!("\"{key}\" must have exactly 3 numbers")));
    }
    let mut out = [0.0f32; 3];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}[{i}]\" must be a number")))? as f32;
        if !n.is_finite() {
            return Err((ERR_INVALID_PARAMS, format!("\"{key}[{i}]\" must be finite")));
        }
        out[i] = n;
    }
    Ok(Some(Vec3::from_array(out)))
}

fn parse_opt_color(args: &Value, key: &str) -> Result<Option<[f32; 4]>, (i64, String)> {
    let Some(val) = args.get(key) else { return Ok(None) };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}\" must be an array of 3 or 4 numbers")))?;
    if arr.len() != 3 && arr.len() != 4 {
        return Err((ERR_INVALID_PARAMS, format!("\"{key}\" must have 3 or 4 numbers")));
    }
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}[{i}]\" must be a number")))? as f32;
        if !n.is_finite() {
            return Err((ERR_INVALID_PARAMS, format!("\"{key}[{i}]\" must be finite")));
        }
        out[i] = n.clamp(0.0, 1.0);
    }
    Ok(Some(out))
}

fn parse_opt_unit_f32(args: &Value, key: &str) -> Result<Option<f32>, (i64, String)> {
    let Some(val) = args.get(key) else { return Ok(None) };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_f64()
        .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}\" must be a number")))? as f32;
    if !n.is_finite() {
        return Err((ERR_INVALID_PARAMS, format!("\"{key}\" must be finite")));
    }
    Ok(Some(n.clamp(0.0, 1.0)))
}

fn parse_opt_u32(args: &Value, key: &str) -> Result<Option<u32>, (i64, String)> {
    let Some(val) = args.get(key) else { return Ok(None) };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .ok_or_else(|| (ERR_INVALID_PARAMS, format!("\"{key}\" must be a non-negative integer")))?;
    u32::try_from(n)
        .map(Some)
        .map_err(|_| (ERR_INVALID_PARAMS, format!("\"{key}\" is out of range")))
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, png::EncodingError> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(rgba)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpc(server: &mut McpServer, req: Value) -> Value {
        let line = req.to_string();
        let resp = server.handle_json_line(&line).expect("expected JSON-RPC response");
        serde_json::from_str(&resp).expect("valid JSON response")
    }

    fn call_tool(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> Value {
        let resp = rpc(
            server,
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            }),
        );
        assert!(resp.get("error").is_none(), "unexpected RPC error: {resp}");
        resp["result"].clone()
    }

    fn parse_tool_json(result: &Value) -> Value {
        assert_eq!(result["isError"], json!(false), "tool returned error: {result}");
        let text = result["content"][0]["text"].as_str().expect("text content");
        serde_json::from_str(text).expect("valid JSON in tool text")
    }

    #[test]
    fn initialize_ping_and_notification() {
        let mut server = McpServer::startup();

        let init = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }));
        assert_eq!(init["jsonrpc"], "2.0");
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(init["result"]["serverInfo"]["name"], "polymour-mcp");
        assert_eq!(init["result"]["serverInfo"]["version"], "0.1.0");
        assert!(init["result"]["capabilities"]["tools"].is_object());
        assert!(init["result"]["capabilities"]["resources"].is_object());

        // Notification must return None.
        let notif = server.handle_json_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        assert!(notif.is_none());

        // Blank line returns None.
        assert!(server.handle_json_line("   \n").is_none());

        // Ping returns empty object.
        let ping = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }));
        assert_eq!(ping["result"], json!({}));
    }

    #[test]
    fn tools_and_resources_list_and_read() {
        let mut server = McpServer::startup();

        let tools = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }));
        let list = tools["result"]["tools"].as_array().expect("tools array");
        let names: Vec<&str> = list.iter().filter_map(|t| t["name"].as_str()).collect();
        for expected in [
            "scene_overview",
            "create_primitive",
            "transform_object",
            "delete_object",
            "duplicate_object",
            "set_material",
            "run_script",
            "inspect_mesh",
            "render_preview",
            "export_scene",
        ] {
            assert!(names.contains(&expected), "missing tool {expected}");
        }

        let res_list = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 2, "method": "resources/list" }));
        let uris: Vec<&str> = res_list["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["uri"].as_str())
            .collect();
        assert_eq!(
            uris,
            vec!["polymour://scene/graph", "polymour://scene/materials", "polymour://scene/stats"]
        );

        for uri in uris {
            let read = rpc(
                &mut server,
                json!({ "jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": { "uri": uri } }),
            );
            let contents = read["result"]["contents"].as_array().unwrap();
            assert_eq!(contents.len(), 1);
            assert_eq!(contents[0]["uri"], uri);
            assert_eq!(contents[0]["mimeType"], "application/json");
            let parsed: Value = serde_json::from_str(contents[0]["text"].as_str().unwrap()).unwrap();
            assert!(parsed.is_object());
        }
    }

    #[test]
    fn primitive_lifecycle_transform_duplicate_delete() {
        let mut server = McpServer::startup();

        // Create primitive
        let created = parse_tool_json(&call_tool(
            &mut server,
            1,
            "create_primitive",
            json!({
                "kind": "uv_sphere",
                "name": "Orb",
                "location": [1.0, 2.0, 3.0],
                "scale": [1.5, 1.5, 1.5],
                "size": 2.0
            }),
        ));
        assert_eq!(created["name"], "Orb");
        assert!(created["vertices"].as_u64().unwrap() > 100);

        // Transform absolute
        let xf = parse_tool_json(&call_tool(
            &mut server,
            2,
            "transform_object",
            json!({
                "name": "Orb",
                "location": [4.0, 5.0, 6.0],
                "rotation_deg": [0.0, 0.0, 90.0],
                "scale": [2.0, 2.0, 2.0]
            }),
        ));
        assert_eq!(xf["location"], json!([4.0, 5.0, 6.0]));
        assert_eq!(xf["scale"], json!([2.0, 2.0, 2.0]));
        let rz = xf["rotation_deg"][2].as_f64().unwrap();
        assert!((rz - 90.0).abs() < 1e-3, "expected ~90 deg, got {rz}");

        // Transform relative
        let xf_rel = parse_tool_json(&call_tool(
            &mut server,
            3,
            "transform_object",
            json!({
                "name": "Orb",
                "location": [1.0, -1.0, 0.5],
                "relative": true
            }),
        ));
        assert_eq!(xf_rel["location"], json!([5.0, 4.0, 6.5]));

        // Duplicate
        let dup = parse_tool_json(&call_tool(
            &mut server,
            4,
            "duplicate_object",
            json!({
                "name": "Orb",
                "new_name": "OrbClone",
                "offset": [2.0, 0.0, 0.0]
            }),
        ));
        assert_eq!(dup["name"], "OrbClone");
        assert_eq!(dup["location"], json!([7.0, 4.0, 6.5]));
        assert!(server.scene.find_object("OrbClone").is_some());

        // Delete
        let del = parse_tool_json(&call_tool(&mut server, 5, "delete_object", json!({ "name": "OrbClone" })));
        assert_eq!(del["deleted"], "OrbClone");
        assert!(server.scene.find_object("OrbClone").is_none());
    }

    #[test]
    fn set_material_inspect_mesh_and_run_script() {
        let mut server = McpServer::startup();

        let mat = parse_tool_json(&call_tool(
            &mut server,
            1,
            "set_material",
            json!({
                "object": "Cube",
                "material_name": "Gold",
                "base_color": [1.0, 0.8, 0.2],
                "metallic": 0.95,
                "roughness": 0.15
            }),
        ));
        assert_eq!(mat["material_name"], "Gold");
        assert!((mat["metallic"].as_f64().unwrap() - 0.95).abs() < 1e-6);
        assert!((mat["roughness"].as_f64().unwrap() - 0.15).abs() < 1e-6);

        let info = parse_tool_json(&call_tool(&mut server, 2, "inspect_mesh", json!({ "name": "Cube" })));
        assert_eq!(info["vertex_count"], 8);
        assert_eq!(info["face_count"], 6);
        assert_eq!(info["quads"], 6);
        assert_eq!(info["triangles"], 0);
        assert_eq!(info["ngons"], 0);
        assert_eq!(info["has_uvs"], true);
        assert_eq!(info["materials"], json!(["Gold"]));

        // run_script without explicit `polyops 1` header
        let scr = parse_tool_json(&call_tool(
            &mut server,
            3,
            "run_script",
            json!({
                "script": "add_primitive cylinder name=Pillar location=3,0,1\n"
            }),
        ));
        assert_eq!(scr["commands"], 1);
        assert!(server.scene.find_object("Pillar").is_some());

        // scene_overview reflects new object and material
        let ov = parse_tool_json(&call_tool(&mut server, 4, "scene_overview", json!({})));
        assert!(ov["object_count"].as_u64().unwrap() >= 4);
        assert!(ov["bounds"].is_object());
    }

    #[test]
    fn render_preview_returns_valid_base64_png() {
        let mut server = McpServer::startup();
        let res = call_tool(
            &mut server,
            1,
            "render_preview",
            json!({ "width": 32, "height": 24, "samples": 1, "max_bounces": 1 }),
        );
        assert_eq!(res["isError"], json!(false));
        let content = res["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "image");
        assert_eq!(content[0]["mimeType"], "image/png");
        let b64 = content[0]["data"].as_str().unwrap();
        let png_bytes = base64::engine::general_purpose::STANDARD.decode(b64).expect("valid base64");
        // Verify PNG magic signature.
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "not a valid PNG header");

        // Decode with `png` crate to confirm dimensions.
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let reader = decoder.read_info().expect("valid PNG stream");
        assert_eq!(reader.info().width, 32);
        assert_eq!(reader.info().height, 24);
    }

    #[test]
    fn export_scene_inline_ascii() {
        let mut server = McpServer::startup();
        let obj_res = call_tool(&mut server, 1, "export_scene", json!({ "format": "obj" }));
        assert_eq!(obj_res["isError"], json!(false));
        let obj_text = obj_res["content"][0]["text"].as_str().unwrap();
        assert!(obj_text.contains("v "), "OBJ output should contain vertices");
        assert!(obj_text.contains("f "), "OBJ output should contain faces");

        let gltf_res = call_tool(&mut server, 2, "export_scene", json!({ "format": "gltf" }));
        assert_eq!(gltf_res["isError"], json!(false));
        let gltf_json: Value = serde_json::from_str(gltf_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(gltf_json["asset"]["version"], "2.0");
    }

    #[test]
    fn jsonrpc_error_codes_and_stdio_loop() {
        let mut server = McpServer::startup();

        // Parse error (-32700)
        let parse_err_str = server.handle_json_line("{not valid json").unwrap();
        let parse_err: Value = serde_json::from_str(&parse_err_str).unwrap();
        assert_eq!(parse_err["error"]["code"], ERR_PARSE);
        assert_eq!(parse_err["id"], Value::Null);

        // Method not found (-32601)
        let not_found = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 10, "method": "no/such_method" }));
        assert_eq!(not_found["error"]["code"], ERR_METHOD_NOT_FOUND);
        assert_eq!(not_found["id"], 10);

        // Invalid params (-32602): missing required tool argument
        let bad_params = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": { "name": "create_primitive", "arguments": {} }
            }),
        );
        assert_eq!(bad_params["error"]["code"], ERR_INVALID_PARAMS);

        // Invalid params (-32602): unknown resource URI
        let bad_res = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "resources/read",
                "params": { "uri": "polymour://scene/does_not_exist" }
            }),
        );
        assert_eq!(bad_res["error"]["code"], ERR_INVALID_PARAMS);

        // Test run_io stdio loop with a request + notification + ping
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n"
        );
        let mut output = Vec::new();
        server.run_io(std::io::Cursor::new(input), &mut output).unwrap();
        let out_str = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2);
        let r1: Value = serde_json::from_str(lines[0]).unwrap();
        let r2: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r2["id"], 2);
    }
}

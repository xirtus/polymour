// SPDX-License-Identifier: GPL-3.0-only
//! Self-contained Interactive HTML Canvas Exporter for Polymour / `sex-3d`.
//!
//! Produces a standalone dark Catppuccin Mocha HTML document ("Polymour Scene Audit & Render Canvas")
//! compatible with Spread Eagle / x9 `xp://` addressing (including `xp://local/polymour/<slug>`
//! and the `xp://beau-5090` compute node link), embedding structured scene JSON inside
//! `<script id="polymour-canvas-data" type="application/json">`.

use crate::scene::{ObjectData, Scene};
use serde_json::json;
use std::io;
use std::path::Path;

/// Render engine metadata included in the exported Scene Audit & Render Canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderInfo {
    pub engine: String,
    pub resolution: (u32, u32),
    pub samples: u32,
    pub max_bounces: u32,
    pub denoise: bool,
}

impl Default for RenderInfo {
    fn default() -> Self {
        Self {
            engine: "Path Tracer".to_string(),
            resolution: (1920, 1080),
            samples: 16,
            max_bounces: 8,
            denoise: false,
        }
    }
}

/// Convert a scene name into a URL/URI-safe lowercase slug for `xp://local/polymour/<slug>`.
pub fn slugify(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "scene".to_string()
    } else {
        out
    }
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Prevent `</script>` or HTML comment sequences inside an embedded JSON `<script>` tag.
fn safe_json_script(value: &serde_json::Value) -> String {
    let raw = serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string());
    raw.replace("</", "<\\/")
        .replace("<!--", "\\u003c!--")
}

fn object_kind_info(data: &ObjectData) -> (&'static str, &'static str, &'static str) {
    match data {
        ObjectData::Mesh(_) => ("Mesh", "mesh", "badge-blue"),
        ObjectData::Camera(_) => ("Camera", "camera", "badge-mauve"),
        ObjectData::Light(_) => ("Light", "light", "badge-yellow"),
        ObjectData::Armature(_) => ("Armature", "armature", "badge-peach"),
        ObjectData::Lattice(_) => ("Lattice", "lattice", "badge-teal"),
        ObjectData::GreasePencil(_) => ("Grease Pencil", "gpencil", "badge-green"),
        ObjectData::Empty => ("Empty", "empty", "badge-subtext"),
    }
}

fn mesh_poly_stats(scene: &Scene, data: &ObjectData) -> (usize, usize, usize) {
    if let ObjectData::Mesh(mi) = *data {
        if let Some(mesh) = scene.meshes.get(mi) {
            let verts = mesh.positions.len();
            let faces = mesh.faces.len();
            let tris: usize = mesh
                .faces
                .iter()
                .map(|f| f.verts.len().saturating_sub(2))
                .sum();
            return (verts, faces, tris);
        }
    }
    (0, 0, 0)
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn rgba_to_hex(rgba: [f32; 4]) -> String {
    format!(
        "#{:02x}{:02x}{:02x}",
        linear_to_srgb_u8(rgba[0]),
        linear_to_srgb_u8(rgba[1]),
        linear_to_srgb_u8(rgba[2])
    )
}

/// Build the structured JSON payload embedded in `<script id="polymour-canvas-data">`.
pub fn build_canvas_json(scene: &Scene, render: &RenderInfo) -> serde_json::Value {
    let slug = slugify(&scene.name);
    let xp_uri = format!("xp://local/polymour/{slug}");
    let compute_uri = "xp://beau-5090";

    let mut total_verts = 0usize;
    let mut total_faces = 0usize;
    let mut total_tris = 0usize;
    let mut mesh_objects = 0usize;
    let mut light_objects = 0usize;
    let mut camera_objects = 0usize;

    let objects_json: Vec<serde_json::Value> = scene
        .objects
        .iter()
        .enumerate()
        .map(|(idx, obj)| {
            let (kind_label, filter_group, _) = object_kind_info(&obj.data);
            let (verts, faces, tris) = mesh_poly_stats(scene, &obj.data);
            total_verts += verts;
            total_faces += faces;
            total_tris += tris;
            match obj.data {
                ObjectData::Mesh(_) => mesh_objects += 1,
                ObjectData::Light(_) => light_objects += 1,
                ObjectData::Camera(_) => camera_objects += 1,
                _ => {}
            }
            let collection_name = scene
                .collections
                .get(obj.collection)
                .map(|c| c.name.as_str())
                .unwrap_or("Collection");
            let mat_names: Vec<String> = obj
                .materials
                .iter()
                .filter_map(|&mi| scene.materials.get(mi).map(|m| m.name.clone()))
                .collect();
            json!({
                "index": idx + 1,
                "name": obj.name,
                "kind": kind_label,
                "filter_group": filter_group,
                "collection": collection_name,
                "visible": obj.visible,
                "vertices": verts,
                "polygons": faces,
                "triangles": tris,
                "modifiers_count": obj.modifiers.len(),
                "materials": mat_names,
                "location": [
                    (obj.transform.location.x * 1000.0).round() / 1000.0,
                    (obj.transform.location.y * 1000.0).round() / 1000.0,
                    (obj.transform.location.z * 1000.0).round() / 1000.0,
                ],
            })
        })
        .collect();

    let materials_json: Vec<serde_json::Value> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            json!({
                "index": idx + 1,
                "name": m.name,
                "base_color_hex": rgba_to_hex(m.base_color),
                "metallic": (m.metallic * 100.0).round() / 100.0,
                "roughness": (m.roughness * 100.0).round() / 100.0,
                "transmission": (m.transmission * 100.0).round() / 100.0,
                "emission_strength": (m.emission_strength * 100.0).round() / 100.0,
                "use_nodes": m.node_tree.is_some(),
                "double_sided": m.double_sided,
            })
        })
        .collect();

    json!({
        "schema": "polymour.scene.canvas/v1",
        "app": "Polymour",
        "engine_crate": "sex-3d",
        "version": env!("CARGO_PKG_VERSION"),
        "xp_uri": xp_uri,
        "compute_node_uri": compute_uri,
        "slug": slug,
        "scene": {
            "name": scene.name,
            "frame_start": scene.frame_start,
            "frame_end": scene.frame_end,
            "frame_current": scene.frame_current,
            "fps": scene.fps,
            "collections_count": scene.collections.len(),
            "images_count": scene.images.len(),
            "has_compositor": scene.compositor.is_some(),
        },
        "render": {
            "engine": render.engine,
            "resolution_x": render.resolution.0,
            "resolution_y": render.resolution.1,
            "samples": render.samples,
            "max_bounces": render.max_bounces,
            "denoise": render.denoise,
        },
        "summary": {
            "object_count": scene.objects.len(),
            "mesh_objects": mesh_objects,
            "light_objects": light_objects,
            "camera_objects": camera_objects,
            "total_vertices": total_verts,
            "total_polygons": total_faces,
            "total_triangles": total_tris,
            "material_count": scene.materials.len(),
        },
        "objects": objects_json,
        "materials": materials_json,
    })
}

/// Render a self-contained dark Catppuccin Mocha HTML Canvas document for a Polymour scene.
pub fn render_canvas_html(scene: &Scene, render: &RenderInfo) -> String {
    let payload = build_canvas_json(scene, render);
    let json_block = safe_json_script(&payload);
    let slug = slugify(&scene.name);
    let xp_uri = format!("xp://local/polymour/{slug}");
    let compute_uri = "xp://beau-5090";

    let title_esc = escape_html(&scene.name);
    let uri_esc = escape_html(&xp_uri);
    let engine_esc = escape_html(&render.engine);

    let total_objects = scene.objects.len();
    let total_materials = scene.materials.len();
    let mut total_verts = 0usize;
    let mut total_faces = 0usize;
    let mut total_tris = 0usize;

    let mut obj_rows_html = String::new();
    for (idx, obj) in scene.objects.iter().enumerate() {
        let (kind_label, filter_group, badge_cls) = object_kind_info(&obj.data);
        let (verts, faces, tris) = mesh_poly_stats(scene, &obj.data);
        total_verts += verts;
        total_faces += faces;
        total_tris += tris;

        let collection_name = scene
            .collections
            .get(obj.collection)
            .map(|c| c.name.as_str())
            .unwrap_or("Collection");
        let name_esc = escape_html(&obj.name);
        let coll_esc = escape_html(collection_name);

        let mat_cell = if obj.materials.is_empty() {
            r#"<span class="muted">—</span>"#.to_string()
        } else {
            let mut chips = String::new();
            for &mi in &obj.materials {
                if let Some(m) = scene.materials.get(mi) {
                    let hex = rgba_to_hex(m.base_color);
                    chips.push_str(&format!(
                        r#"<span class="mat-chip"><span class="swatch" style="background:{hex}"></span>{}</span> "#,
                        escape_html(&m.name)
                    ));
                }
            }
            if chips.is_empty() {
                r#"<span class="muted">—</span>"#.to_string()
            } else {
                chips
            }
        };

        let vis_badge = if obj.visible {
            r#"<span class="badge badge-green">Visible</span>"#
        } else {
            r#"<span class="badge badge-subtext">Hidden</span>"#
        };

        let search_blob = escape_html(&format!(
            "{} {} {} {}",
            obj.name.to_lowercase(),
            kind_label.to_lowercase(),
            collection_name.to_lowercase(),
            obj.materials
                .iter()
                .filter_map(|&mi| scene.materials.get(mi).map(|m| m.name.to_lowercase()))
                .collect::<Vec<_>>()
                .join(" ")
        ));

        obj_rows_html.push_str(&format!(
            r#"<tr data-kind="{filter_group}" data-search="{search_blob}">
  <td class="num">{num}</td>
  <td class="obj-name">{name_esc}</td>
  <td><span class="badge {badge_cls}">{kind_label}</span></td>
  <td class="muted">{coll_esc}</td>
  <td class="mono">{verts}</td>
  <td class="mono">{faces}</td>
  <td class="mono">{tris}</td>
  <td class="mono">{mods}</td>
  <td>{mat_cell}</td>
  <td>{vis_badge}</td>
</tr>
"#,
            num = idx + 1,
            mods = obj.modifiers.len(),
        ));
    }

    let mut mat_rows_html = String::new();
    for (idx, m) in scene.materials.iter().enumerate() {
        let hex = rgba_to_hex(m.base_color);
        let nodes_badge = if m.node_tree.is_some() {
            r#"<span class="badge badge-mauve">Node Tree</span>"#
        } else {
            r#"<span class="badge badge-subtext">Principled</span>"#
        };
        mat_rows_html.push_str(&format!(
            r#"<tr>
  <td class="num">{num}</td>
  <td class="obj-name">{name}</td>
  <td class="mono"><span class="mat-chip"><span class="swatch" style="background:{hex}"></span>{hex}</span></td>
  <td class="mono">{metallic:.2}</td>
  <td class="mono">{roughness:.2}</td>
  <td class="mono">{transmission:.2}</td>
  <td class="mono">{emission:.2}</td>
  <td>{nodes_badge}</td>
</tr>
"#,
            num = idx + 1,
            name = escape_html(&m.name),
            metallic = m.metallic,
            roughness = m.roughness,
            transmission = m.transmission,
            emission = m.emission_strength,
        ));
    }
    if mat_rows_html.is_empty() {
        mat_rows_html.push_str(
            r#"<tr><td colspan="8" class="muted">No materials defined in this scene.</td></tr>"#,
        );
    }

    let denoise_label = if render.denoise { "On" } else { "Off" };

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — Polymour Scene Audit &amp; Render Canvas</title>
<style>
  :root {{
    --base: #1e1e2e;
    --mantle: #181825;
    --crust: #11111b;
    --surface0: #313244;
    --surface1: #45475a;
    --text: #cdd6f4;
    --subtext0: #a6adc8;
    --subtext1: #bac2de;
    --mauve: #cba6f7;
    --blue: #89b4fa;
    --green: #a6e3a1;
    --yellow: #f9e2af;
    --peach: #fab387;
    --red: #f38ba8;
    --teal: #94e2d5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--base);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    padding: 20px 24px;
    background: var(--mantle);
    border: 1px solid var(--surface0);
    border-radius: 14px;
    margin-bottom: 20px;
  }}
  .brand {{
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--blue);
    font-weight: 700;
  }}
  h1 {{ margin: 4px 0 8px; font-size: 26px; font-weight: 700; }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; color: var(--subtext1); }}
  .meta-chip {{
    background: var(--surface0);
    padding: 4px 10px;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .uri-stack {{ display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }}
  .uri-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--crust);
    border: 1px solid var(--blue);
    color: var(--blue);
    padding: 7px 13px;
    border-radius: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    text-decoration: none;
    cursor: pointer;
  }}
  .uri-badge.compute {{
    border-color: var(--peach);
    color: var(--peach);
  }}
  .uri-badge:hover {{ background: var(--surface0); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--mantle);
    border: 1px solid var(--surface0);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--subtext0); text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-value {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: var(--text); }}
  .panel {{
    background: var(--mantle);
    border: 1px solid var(--surface0);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 20px;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .panel h2 {{ margin: 0; font-size: 16px; color: var(--subtext1); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .filter-btn {{
    background: var(--surface0);
    color: var(--subtext1);
    border: 1px solid var(--surface1);
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
  }}
  .filter-btn.active {{
    background: var(--blue);
    color: var(--crust);
    border-color: var(--blue);
    font-weight: 700;
  }}
  .search-input {{
    background: var(--crust);
    color: var(--text);
    border: 1px solid var(--surface1);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
    min-width: 200px;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--surface0); }}
  th {{ color: var(--subtext0); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  tr:hover td {{ background: rgba(49, 50, 68, 0.45); }}
  .num {{ color: var(--subtext0); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; width: 36px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .muted {{ color: var(--subtext0); }}
  .obj-name {{ font-weight: 600; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; vertical-align: middle; margin-right: 5px; border: 1px solid rgba(255,255,255,0.2); }}
  .mat-chip {{
    display: inline-flex;
    align-items: center;
    background: var(--surface0);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .badge-green {{ background: rgba(166, 227, 161, 0.16); color: var(--green); }}
  .badge-blue {{ background: rgba(137, 180, 250, 0.16); color: var(--blue); }}
  .badge-peach {{ background: rgba(250, 179, 135, 0.16); color: var(--peach); }}
  .badge-mauve {{ background: rgba(203, 166, 247, 0.16); color: var(--mauve); }}
  .badge-yellow {{ background: rgba(249, 226, 175, 0.16); color: var(--yellow); }}
  .badge-teal {{ background: rgba(148, 226, 213, 0.16); color: var(--teal); }}
  .badge-subtext {{ background: rgba(166, 173, 200, 0.16); color: var(--subtext0); }}
  footer {{ text-align: center; font-size: 12px; color: var(--subtext0); margin-top: 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">Polymour &bull; Scene Audit &amp; Render Canvas</div>
      <h1>{title_esc}</h1>
      <div class="meta-row">
        <span class="meta-chip">Engine: {engine_esc}</span>
        <span class="meta-chip">{res_x}&times;{res_y}</span>
        <span class="meta-chip">{samples} samples</span>
        <span class="meta-chip">{bounces} bounces</span>
        <span class="meta-chip">Denoise: {denoise_label}</span>
        <span class="meta-chip">Frames {f_start}–{f_end} @ {fps:.1} fps</span>
      </div>
    </div>
    <div class="uri-stack">
      <a class="uri-badge" href="{uri_esc}" data-xp-uri="{uri_esc}" onclick="copyUri(event, this)" title="Copy scene x9 URI">{uri_esc}</a>
      <a class="uri-badge compute" href="{compute_uri}" data-xp-uri="{compute_uri}" onclick="copyUri(event, this)" title="Beau 5090 GPU Render Node">Compute Node: {compute_uri}</a>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Objects</div><div class="kpi-value">{total_objects}</div></div>
    <div class="kpi"><div class="kpi-label">Polygons</div><div class="kpi-value">{total_faces}</div></div>
    <div class="kpi"><div class="kpi-label">Triangles</div><div class="kpi-value">{total_tris}</div></div>
    <div class="kpi"><div class="kpi-label">Vertices</div><div class="kpi-value">{total_verts}</div></div>
    <div class="kpi"><div class="kpi-label">Materials</div><div class="kpi-value">{total_materials}</div></div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Scene Objects, Polycount &amp; Materials</h2>
      <div class="controls">
        <button class="filter-btn active" type="button" data-filter="all">All</button>
        <button class="filter-btn" type="button" data-filter="mesh">Mesh</button>
        <button class="filter-btn" type="button" data-filter="light">Light</button>
        <button class="filter-btn" type="button" data-filter="camera">Camera</button>
        <button class="filter-btn" type="button" data-filter="armature">Armature</button>
        <input class="search-input" id="obj-search" type="search" placeholder="Filter objects, collections, materials...">
      </div>
    </div>
    <div class="table-wrap">
      <table id="objects-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Object</th>
            <th>Type</th>
            <th>Collection</th>
            <th>Verts</th>
            <th>Polys</th>
            <th>Tris</th>
            <th>Mods</th>
            <th>Materials</th>
            <th>Visibility</th>
          </tr>
        </thead>
        <tbody>
{obj_rows_html}        </tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head"><h2>Materials Audit</h2></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Material</th>
            <th>Base Color</th>
            <th>Metallic</th>
            <th>Roughness</th>
            <th>Transmission</th>
            <th>Emission</th>
            <th>Shader</th>
          </tr>
        </thead>
        <tbody>
{mat_rows_html}        </tbody>
      </table>
    </div>
  </section>

  <footer>Exported by Polymour (sex-3d v{version}) &bull; Spread Eagle / x9 Interactive Canvas &bull; Catppuccin Mocha</footer>
</div>

<script id="polymour-canvas-data" type="application/json">
{json_block}
</script>
<script>
function copyUri(ev, el) {{
  const uri = el.getAttribute('data-xp-uri');
  if (navigator.clipboard && uri) {{
    navigator.clipboard.writeText(uri).catch(() => {{}});
  }}
}}
(() => {{
  let activeKind = 'all';
  const search = document.getElementById('obj-search');
  const rows = Array.from(document.querySelectorAll('#objects-table tbody tr'));
  const buttons = Array.from(document.querySelectorAll('.filter-btn'));
  function applyFilters() {{
    const q = (search ? search.value : '').trim().toLowerCase();
    for (const row of rows) {{
      const kindOk = activeKind === 'all' || row.dataset.kind === activeKind;
      const textOk = !q || (row.dataset.search || '').includes(q);
      row.style.display = (kindOk && textOk) ? '' : 'none';
    }}
  }}
  for (const btn of buttons) {{
    btn.addEventListener('click', () => {{
      activeKind = btn.dataset.filter || 'all';
      for (const b of buttons) b.classList.toggle('active', b === btn);
      applyFilters();
    }});
  }}
  if (search) search.addEventListener('input', applyFilters);
}})();
</script>
</body>
</html>
"#,
        res_x = render.resolution.0,
        res_y = render.resolution.1,
        samples = render.samples,
        bounces = render.max_bounces,
        f_start = scene.frame_start,
        f_end = scene.frame_end,
        fps = scene.fps,
        version = env!("CARGO_PKG_VERSION"),
    )
}

/// Export the Polymour Scene Audit & Render Canvas HTML to `path`.
pub fn export_canvas_to_file(scene: &Scene, render: &RenderInfo, path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let html = render_canvas_html(scene, render);
    std::fs::write(path, html)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_embedded_json(html: &str) -> serde_json::Value {
        let marker = r#"<script id="polymour-canvas-data" type="application/json">"#;
        let start = html.find(marker).expect("embedded JSON script tag missing") + marker.len();
        let rest = &html[start..];
        let end = rest.find("</script>").expect("closing script tag missing");
        let raw = rest[..end].trim().replace("<\\/", "</");
        serde_json::from_str(&raw).expect("embedded JSON must be valid")
    }

    #[test]
    fn slugify_normalizes_scene_names() {
        assert_eq!(slugify("Hero Shot <v2>"), "hero-shot-v2");
        assert_eq!(slugify("   "), "scene");
        assert_eq!(slugify("--A__B--"), "a-b");
    }

    #[test]
    fn export_startup_scene_produces_valid_html() {
        let mut scene = Scene::startup();
        scene.name = "Hero <Studio> & Rig".to_string();
        let render = RenderInfo {
            engine: "Path Tracer".to_string(),
            resolution: (1920, 1080),
            samples: 64,
            max_bounces: 8,
            denoise: true,
        };
        let html = render_canvas_html(&scene, &render);

        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("Polymour Scene Audit &amp; Render Canvas"));
        assert!(html.contains("#1e1e2e"));
        assert!(html.contains("xp://local/polymour/hero-studio-rig"));
        assert!(html.contains("xp://beau-5090"));
        assert!(html.contains("Hero &lt;Studio&gt; &amp; Rig"));
        assert!(html.contains("Cube"));
        assert!(html.contains("Path Tracer"));
        assert!(html.contains(r#"<script id="polymour-canvas-data" type="application/json">"#));

        let data = extract_embedded_json(&html);
        assert_eq!(data["schema"], "polymour.scene.canvas/v1");
        assert_eq!(data["app"], "Polymour");
        assert_eq!(data["xp_uri"], "xp://local/polymour/hero-studio-rig");
        assert_eq!(data["compute_node_uri"], "xp://beau-5090");
        assert_eq!(data["render"]["samples"], 64);
        assert_eq!(data["summary"]["object_count"], 3);
        assert_eq!(data["summary"]["total_polygons"], 6);
        assert_eq!(data["summary"]["total_triangles"], 12);
        assert_eq!(data["summary"]["total_vertices"], 8);
    }

    #[test]
    fn script_breakout_in_scene_name_is_escaped() {
        let mut scene = Scene::new();
        scene.name = "Evil </script><!--comment-->".to_string();
        let html = render_canvas_html(&scene, &RenderInfo::default());
        let data = extract_embedded_json(&html);
        assert_eq!(data["scene"]["name"], "Evil </script><!--comment-->");
        assert!(html.contains("No materials defined in this scene."));
    }

    #[test]
    fn export_canvas_to_file_writes_html() {
        let scene = Scene::startup();
        let out = std::env::temp_dir().join(format!(
            "polymour-canvas-test-{}.html",
            std::process::id()
        ));
        export_canvas_to_file(&scene, &RenderInfo::default(), &out).expect("write html");
        let written = std::fs::read_to_string(&out).expect("read html");
        let _ = std::fs::remove_file(&out);
        assert!(written.contains("<!DOCTYPE html>"));
        assert!(written.contains("polymour-canvas-data"));
        assert!(written.contains("xp://local/polymour/scene"));
        assert!(written.contains("xp://beau-5090"));
    }
}

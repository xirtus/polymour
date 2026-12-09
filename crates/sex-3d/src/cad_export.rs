// SPDX-License-Identifier: GPL-3.0-only
//! CAD & Engineering Exporters:
//! - Analytic ISO 10303-21 `.step` (AP214) B-Rep exporter with cylindrical band detection
//! - Pure-Rust `.3mf` (3D Manufacturing Format) ZIP/XML exporter
//! - Dimensioned 1200x900 multi-view vector `.svg` technical blueprint generator

use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::scene::Scene;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;

/// Target engineering unit for CAD, 3MF, and blueprint exports.
///
/// Polymour scenes store coordinates in meters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CadUnit {
    #[default]
    Millimeter,
    Centimeter,
    Meter,
}

impl CadUnit {
    /// Multiplier converting scene coordinates (meters) into this unit.
    pub fn scale_from_meters(self) -> f64 {
        match self {
            CadUnit::Millimeter => 1000.0,
            CadUnit::Centimeter => 100.0,
            CadUnit::Meter => 1.0,
        }
    }

    /// ISO 10303-21 `SI_UNIT` prefix token (`".MILLI."`, `".CENTI."`, or `"$"`).
    pub fn step_prefix(self) -> &'static str {
        match self {
            CadUnit::Millimeter => ".MILLI.",
            CadUnit::Centimeter => ".CENTI.",
            CadUnit::Meter => "$",
        }
    }

    /// 3MF `<model unit="...">` attribute name.
    pub fn threemf_name(self) -> &'static str {
        match self {
            CadUnit::Millimeter => "millimeter",
            CadUnit::Centimeter => "centimeter",
            CadUnit::Meter => "meter",
        }
    }

    /// Short engineering suffix (`"mm"`, `"cm"`, `"m"`).
    pub fn label(self) -> &'static str {
        match self {
            CadUnit::Millimeter => "mm",
            CadUnit::Centimeter => "cm",
            CadUnit::Meter => "m",
        }
    }
}

/// Collected visible mesh in world space (already evaluated through modifiers).
struct VisiblePart {
    name: String,
    mesh: Mesh,
}

fn collect_visible_parts(scene: &Scene) -> Vec<VisiblePart> {
    let mut parts = Vec::new();
    for idx in 0..scene.objects.len() {
        if !scene.is_visible(idx) {
            continue;
        }
        if let Some((mesh, _)) = scene.world_mesh(idx) {
            if !mesh.positions.is_empty() && !mesh.faces.is_empty() {
                parts.push(VisiblePart { name: scene.objects[idx].name.clone(), mesh });
            }
        }
    }
    parts
}

// ============================================================================
// Double-precision 3D vector helper (for analytic STEP geometry & circle fits)
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct DVec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl DVec3 {
    const ZERO: DVec3 = DVec3 { x: 0.0, y: 0.0, z: 0.0 };
    const X: DVec3 = DVec3 { x: 1.0, y: 0.0, z: 0.0 };
    const Y: DVec3 = DVec3 { x: 0.0, y: 1.0, z: 0.0 };
    const Z: DVec3 = DVec3 { x: 0.0, y: 0.0, z: 1.0 };

    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn from_vec3_scaled(v: Vec3, scale: f64) -> Self {
        Self { x: v.x as f64 * scale, y: v.y as f64 * scale, z: v.z as f64 * scale }
    }

    fn add(self, o: DVec3) -> DVec3 {
        DVec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    fn sub(self, o: DVec3) -> DVec3 {
        DVec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    fn scale(self, s: f64) -> DVec3 {
        DVec3::new(self.x * s, self.y * s, self.z * s)
    }

    fn dot(self, o: DVec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    fn cross(self, o: DVec3) -> DVec3 {
        DVec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    fn normalize(self) -> DVec3 {
        let l = self.length();
        if l > 1e-12 { self.scale(1.0 / l) } else { DVec3::ZERO }
    }

    fn any_orthonormal(self) -> DVec3 {
        let a = if self.x.abs() > 0.9 { DVec3::Y } else { DVec3::X };
        self.cross(a).normalize()
    }

    fn quantize(self, inv_tol: f64) -> [i64; 3] {
        [
            (self.x * inv_tol).round() as i64,
            (self.y * inv_tol).round() as i64,
            (self.z * inv_tol).round() as i64,
        ]
    }
}

// ============================================================================
// 1. ISO 10303-21 (.step) AP214 Analytic B-Rep Exporter
// ============================================================================

fn step_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            c if c.is_ascii_graphic() || c == ' ' => out.push(c),
            _ => out.push('_'),
        }
    }
    out
}

fn fmt_step_f64(v: f64) -> String {
    let clean = if v.abs() < 1e-12 { 0.0 } else { v };
    let s = format!("{clean:.6}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

struct StepWriter {
    next_id: u64,
    body: String,
    points: HashMap<[i64; 3], u64>,
    vertices: HashMap<u64, u64>,
    directions: HashMap<[i64; 3], u64>,
    /// Canonical undirected edge `(min_vp, max_vp) -> edge_curve_id`.
    edges: HashMap<(u64, u64), u64>,
}

impl StepWriter {
    fn new() -> Self {
        Self {
            next_id: 1,
            body: String::with_capacity(8192),
            points: HashMap::new(),
            vertices: HashMap::new(),
            directions: HashMap::new(),
            edges: HashMap::new(),
        }
    }

    fn emit(&mut self, expr: &str) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let _ = writeln!(self.body, "#{id}={expr};");
        id
    }

    fn comment(&mut self, text: &str) {
        let safe = text.replace("*/", "* /");
        let _ = writeln!(self.body, "/* {safe} */");
    }

    fn point(&mut self, p: DVec3) -> u64 {
        let key = p.quantize(1e6);
        if let Some(&id) = self.points.get(&key) {
            return id;
        }
        let id = self.emit(&format!(
            "CARTESIAN_POINT('',({},{},{}))",
            fmt_step_f64(p.x),
            fmt_step_f64(p.y),
            fmt_step_f64(p.z)
        ));
        self.points.insert(key, id);
        id
    }

    fn vertex_point(&mut self, p: DVec3) -> (u64, u64) {
        let pt_id = self.point(p);
        if let Some(&vp_id) = self.vertices.get(&pt_id) {
            return (pt_id, vp_id);
        }
        let vp_id = self.emit(&format!("VERTEX_POINT('',#{pt_id})"));
        self.vertices.insert(pt_id, vp_id);
        (pt_id, vp_id)
    }

    fn direction(&mut self, d: DVec3) -> u64 {
        let n = d.normalize();
        let n = if n.length() < 0.5 { DVec3::Z } else { n };
        let key = n.quantize(1e6);
        if let Some(&id) = self.directions.get(&key) {
            return id;
        }
        let id = self.emit(&format!(
            "DIRECTION('',({},{},{}))",
            fmt_step_f64(n.x),
            fmt_step_f64(n.y),
            fmt_step_f64(n.z)
        ));
        self.directions.insert(key, id);
        id
    }

    fn axis2_placement_3d(&mut self, name: &str, origin: DVec3, axis: DVec3, ref_dir: DVec3) -> u64 {
        let o = self.point(origin);
        let z = self.direction(axis);
        let x = self.direction(ref_dir);
        self.emit(&format!("AXIS2_PLACEMENT_3D('{}',#{o},#{z},#{x})", step_escape(name)))
    }

    /// Deduplicated `EDGE_CURVE` between two vertices, returning `(edge_curve_id, same_sense)`.
    fn edge_curve(&mut self, p_a: DVec3, p_b: DVec3) -> Option<(u64, bool)> {
        let (pt_a, vp_a) = self.vertex_point(p_a);
        let (pt_b, vp_b) = self.vertex_point(p_b);
        if vp_a == vp_b {
            return None;
        }
        let (low_vp, high_vp, low_pt, p_low, p_high, same_sense) = if vp_a < vp_b {
            (vp_a, vp_b, pt_a, p_a, p_b, true)
        } else {
            (vp_b, vp_a, pt_b, p_b, p_a, false)
        };
        if let Some(&ec_id) = self.edges.get(&(low_vp, high_vp)) {
            return Some((ec_id, same_sense));
        }
        let dir = p_high.sub(p_low).normalize();
        let dir_id = self.direction(dir);
        let vec_id = self.emit(&format!("VECTOR('',#{dir_id},1.0)"));
        let line_id = self.emit(&format!("LINE('',#{low_pt},#{vec_id})"));
        let ec_id = self.emit(&format!("EDGE_CURVE('',#{low_vp},#{high_vp},#{line_id},.T.)"));
        self.edges.insert((low_vp, high_vp), ec_id);
        Some((ec_id, same_sense))
    }
}

/// Fitted analytic cylinder for a connected band of mesh faces.
struct DetectedCylinder {
    origin: DVec3,
    axis: DVec3,
    ref_dir: DVec3,
    radius: f64,
    faces: Vec<usize>,
}

/// Fit a 2D circle `(cx, cy, r)` to points via Kåsa algebraic least-squares.
fn fit_circle_2d(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 4 {
        return None;
    }
    // Center coordinates first for numerical conditioning.
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;

    let mut suu = 0.0;
    let mut suv = 0.0;
    let mut svv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;

    for &(x, y) in pts {
        let u = x - mx;
        let v = y - my;
        let uu = u * u;
        let vv = v * v;
        suu += uu;
        suv += u * v;
        svv += vv;
        suuu += uu * u;
        svvv += vv * v;
        suvv += u * vv;
        svuu += v * uu;
    }

    let det = suu * svv - suv * suv;
    if det.abs() < 1e-12 {
        return None;
    }
    let rhs1 = 0.5 * (suuu + suvv);
    let rhs2 = 0.5 * (svvv + svuu);
    let uc = (rhs1 * svv - rhs2 * suv) / det;
    let vc = (suu * rhs2 - suv * rhs1) / det;
    let r2 = uc * uc + vc * vc + (suu + svv) / n;
    if r2 <= 1e-12 {
        return None;
    }
    Some((mx + uc, my + vc, r2.sqrt()))
}

/// Detect cylindrical face bands via normal-circle fitting.
///
/// Returns detected cylinders and a map `face_idx -> cylinder_idx`.
fn detect_cylindrical_bands(positions: &[DVec3], mesh: &Mesh) -> (Vec<DetectedCylinder>, HashMap<usize, usize>) {
    let nf = mesh.faces.len();
    if nf < 6 {
        return (Vec::new(), HashMap::new());
    }

    // Compute per-face unit normals.
    let mut normals = vec![DVec3::ZERO; nf];
    for (fi, face) in mesh.faces.iter().enumerate() {
        let mut n = DVec3::ZERO;
        for (a, b) in face.edges() {
            let p = positions[a as usize];
            let q = positions[b as usize];
            n.x += (p.y - q.y) * (p.z + q.z);
            n.y += (p.z - q.z) * (p.x + q.x);
            n.z += (p.x - q.x) * (p.y + q.y);
        }
        normals[fi] = n.normalize();
    }

    // Build edge -> adjacent faces map.
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, face) in mesh.faces.iter().enumerate() {
        for (a, b) in face.edges() {
            let k = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(k).or_default().push(fi);
        }
    }

    // Build face adjacency for smoothly curving edges (angle between 1° and 62°).
    let cos_min_curve = (1.0_f64).to_radians().cos();
    let cos_max_curve = (62.0_f64).to_radians().cos();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for faces in edge_faces.values() {
        if faces.len() == 2 {
            let (f0, f1) = (faces[0], faces[1]);
            let d = normals[f0].dot(normals[f1]);
            if d < cos_min_curve && d > cos_max_curve {
                adj[f0].push(f1);
                adj[f1].push(f0);
            }
        }
    }

    let mut visited = vec![false; nf];
    let mut cylinders = Vec::new();
    let mut face_to_cyl = HashMap::new();

    for start in 0..nf {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        if comp.len() < 6 {
            continue;
        }

        // Estimate cylinder axis from cross products of adjacent face normals.
        let mut axis_sum = DVec3::ZERO;
        let mut ref_axis: Option<DVec3> = None;
        for &u in &comp {
            for &v in &adj[u] {
                if v <= u {
                    continue;
                }
                let c = normals[u].cross(normals[v]);
                if c.length() > 1e-4 {
                    let cn = c.normalize();
                    match ref_axis {
                        None => {
                            ref_axis = Some(cn);
                            axis_sum = axis_sum.add(cn);
                        }
                        Some(ra) => {
                            let aligned = if cn.dot(ra) < 0.0 { cn.scale(-1.0) } else { cn };
                            axis_sum = axis_sum.add(aligned);
                        }
                    }
                }
            }
        }
        let axis = axis_sum.normalize();
        if axis.length() < 0.5 {
            continue;
        }

        // Every face normal in the band must be perpendicular to the axis.
        if !comp.iter().all(|&fi| normals[fi].dot(axis).abs() < 0.05) {
            continue;
        }

        // Collect unique vertices and project onto plane perpendicular to axis.
        let u_dir = axis.any_orthonormal();
        let v_dir = axis.cross(u_dir).normalize();
        let mut vert_set = HashSet::new();
        for &fi in &comp {
            for &vi in &mesh.faces[fi].verts {
                vert_set.insert(vi as usize);
            }
        }
        let mut pts_2d = Vec::with_capacity(vert_set.len());
        let mut axial_sum = 0.0;
        for &vi in &vert_set {
            let p = positions[vi];
            pts_2d.push((p.dot(u_dir), p.dot(v_dir)));
            axial_sum += p.dot(axis);
        }
        let Some((cx, cy, radius)) = fit_circle_2d(&pts_2d) else {
            continue;
        };
        if radius < 1e-5 {
            continue;
        }

        // Verify radial fit tolerance (<= 3% of radius).
        let max_err = pts_2d
            .iter()
            .map(|&(x, y)| (((x - cx).powi(2) + (y - cy).powi(2)).sqrt() - radius).abs())
            .fold(0.0_f64, f64::max);
        if max_err / radius > 0.03 {
            continue;
        }

        let axial_mid = axial_sum / vert_set.len() as f64;
        let origin = axis.scale(axial_mid).add(u_dir.scale(cx)).add(v_dir.scale(cy));
        let cyl_idx = cylinders.len();
        for &fi in &comp {
            face_to_cyl.insert(fi, cyl_idx);
        }
        cylinders.push(DetectedCylinder {
            origin,
            axis,
            ref_dir: u_dir,
            radius,
            faces: comp,
        });
    }

    (cylinders, face_to_cyl)
}

/// Export the visible meshes of `scene` as a valid ISO 10303-21 (AP214) `.step` file.
pub fn export_step(scene: &Scene, unit: CadUnit) -> String {
    let scale = unit.scale_from_meters();
    let scene_name = if scene.name.is_empty() { "PolymourScene" } else { scene.name.as_str() };
    let escaped_name = step_escape(scene_name);

    let mut w = StepWriter::new();

    // Application / Product / Representation context
    let app_ctx = w.emit("APPLICATION_CONTEXT('automotive design')");
    let _app_proto = w.emit(&format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    ));
    let prod_ctx = w.emit(&format!("PRODUCT_CONTEXT('',#{app_ctx},'mechanical')"));
    let prod = w.emit(&format!(
        "PRODUCT('{escaped_name}','{escaped_name}','',(#{prod_ctx}))"
    ));
    let pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"));
    let pdc = w.emit(&format!(
        "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
    ));
    let pd = w.emit(&format!("PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"));
    let pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

    // Units & 3D Geometric Representation Context
    let len_unit = w.emit(&format!(
        "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({},.METRE.) )",
        unit.step_prefix()
    ));
    let angle_unit = w.emit("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )");
    let solid_angle_unit = w.emit("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )");
    let uncertainty = w.emit(&format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{len_unit},'distance_accuracy_value','confusion accuracy')"
    ));
    let geom_ctx = w.emit(&format!(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncertainty})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{angle_unit},#{solid_angle_unit})) REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
    ));

    let world_axis = w.axis2_placement_3d("WorldOrigin", DVec3::ZERO, DVec3::Z, DVec3::X);

    let parts = collect_visible_parts(scene);
    let mut rep_items = vec![world_axis];

    for part in &parts {
        let positions: Vec<DVec3> = part
            .mesh
            .positions
            .iter()
            .map(|&p| DVec3::from_vec3_scaled(p, scale))
            .collect();

        // Detect analytic cylindrical bands on this part.
        let (cylinders, face_to_cyl) = detect_cylindrical_bands(&positions, &part.mesh);
        let mut cyl_surface_ids = Vec::with_capacity(cylinders.len());
        for (ci, cyl) in cylinders.iter().enumerate() {
            w.comment(&format!(
                "Analytic CYLINDRICAL_SURFACE #{} on '{}' (R={} {}, {} faces)",
                ci + 1,
                part.name,
                fmt_step_f64(cyl.radius),
                unit.label(),
                cyl.faces.len()
            ));
            let ax = w.axis2_placement_3d("", cyl.origin, cyl.axis, cyl.ref_dir);
            let cs = w.emit(&format!("CYLINDRICAL_SURFACE('',#{ax},{})", fmt_step_f64(cyl.radius)));
            cyl_surface_ids.push(cs);
        }

        let mut face_ids = Vec::with_capacity(part.mesh.faces.len());
        for (fi, face) in part.mesh.faces.iter().enumerate() {
            if face.verts.len() < 3 {
                continue;
            }
            let mut oriented_edges = Vec::with_capacity(face.verts.len());
            for (a, b) in face.edges() {
                let pa = positions[a as usize];
                let pb = positions[b as usize];
                if let Some((ec_id, same_sense)) = w.edge_curve(pa, pb) {
                    let sense = if same_sense { ".T." } else { ".F." };
                    let oe = w.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{sense})"));
                    oriented_edges.push(oe);
                }
            }
            if oriented_edges.len() < 3 {
                continue;
            }
            let oe_list = oriented_edges
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(",");
            let edge_loop = w.emit(&format!("EDGE_LOOP('',({oe_list}))"));
            let bound = w.emit(&format!("FACE_OUTER_BOUND('',#{edge_loop},.T.)"));

            let surface_id = if let Some(&cyl_idx) = face_to_cyl.get(&fi) {
                cyl_surface_ids[cyl_idx]
            } else {
                // Compute Newell plane normal & reference direction.
                let mut n = DVec3::ZERO;
                for (a, b) in face.edges() {
                    let p = positions[a as usize];
                    let q = positions[b as usize];
                    n.x += (p.y - q.y) * (p.z + q.z);
                    n.y += (p.z - q.z) * (p.x + q.x);
                    n.z += (p.x - q.x) * (p.y + q.y);
                }
                let n = n.normalize();
                let n = if n.length() < 0.5 { DVec3::Z } else { n };
                let p0 = positions[face.verts[0] as usize];
                let p1 = positions[face.verts[1] as usize];
                let e0 = p1.sub(p0);
                let ref_raw = e0.sub(n.scale(e0.dot(n))).normalize();
                let ref_dir = if ref_raw.length() < 0.5 { n.any_orthonormal() } else { ref_raw };
                let ax = w.axis2_placement_3d("", p0, n, ref_dir);
                w.emit(&format!("PLANE('',#{ax})"))
            };

            let adv_face = w.emit(&format!("ADVANCED_FACE('',(#{bound}),#{surface_id},.T.)"));
            face_ids.push(adv_face);
        }

        if !face_ids.is_empty() {
            let escaped_part = step_escape(&part.name);
            let f_list = face_ids
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(",");
            let shell = w.emit(&format!("CLOSED_SHELL('{escaped_part}',({f_list}))"));
            let solid = w.emit(&format!("MANIFOLD_SOLID_BREP('{escaped_part}',#{shell})"));
            rep_items.push(solid);
        }
    }

    let items_list = rep_items
        .iter()
        .map(|id| format!("#{id}"))
        .collect::<Vec<_>>()
        .join(",");
    let brep_rep = w.emit(&format!(
        "ADVANCED_BREP_SHAPE_REPRESENTATION('{escaped_name}',({items_list}),#{geom_ctx})"
    ));
    let _sdr = w.emit(&format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{brep_rep})"));

    let mut out = String::with_capacity(w.body.len() + 512);
    out.push_str("ISO-10303-21;\n");
    out.push_str("HEADER;\n");
    out.push_str("FILE_DESCRIPTION(('Polymour CAD Export (AP214)'),'2;1');\n");
    let _ = writeln!(
        out,
        "FILE_NAME('{escaped_name}.step','2026-01-01T00:00:00',('Polymour'),('SexOS'),'Polymour sex-3d','Polymour','');"
    );
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n");
    out.push_str("ENDSEC;\n");
    out.push_str("DATA;\n");
    out.push_str(&w.body);
    out.push_str("ENDSEC;\n");
    out.push_str("END-ISO-10303-21;\n");
    out
}

// ============================================================================
// 2. Pure-Rust Minimal PKZIP Builder & .3mf Exporter
// ============================================================================

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

struct ZipEntryMeta {
    name: Vec<u8>,
    method: u16,
    crc: u32,
    compressed_size: u32,
    uncompressed_size: u32,
    local_header_offset: u32,
}

struct ZipBuilder {
    buf: Vec<u8>,
    entries: Vec<ZipEntryMeta>,
}

impl ZipBuilder {
    fn new() -> Self {
        Self { buf: Vec::with_capacity(4096), entries: Vec::new() }
    }

    fn add_file(&mut self, path: &str, data: &[u8]) {
        let crc = crc32(data);
        let uncompressed_size = data.len() as u32;

        // Deflate using flate2; fall back to Store (0) if Deflate is not smaller.
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        let deflated = if encoder.write_all(data).is_ok() {
            encoder.finish().ok()
        } else {
            None
        };
        let (method, payload): (u16, &[u8]) = match deflated.as_deref() {
            Some(comp) if comp.len() < data.len() => (8, comp),
            _ => (0, data),
        };
        let compressed_size = payload.len() as u32;
        let name = path.as_bytes().to_vec();
        let local_header_offset = self.buf.len() as u32;

        // Local File Header (30 bytes + filename)
        self.buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes()); // PK\x03\x04
        self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        self.buf.extend_from_slice(&method.to_le_bytes()); // compression method
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf.extend_from_slice(&compressed_size.to_le_bytes());
        self.buf.extend_from_slice(&uncompressed_size.to_le_bytes());
        self.buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        self.buf.extend_from_slice(&name);
        self.buf.extend_from_slice(payload);

        self.entries.push(ZipEntryMeta {
            name,
            method,
            crc,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
    }

    fn finish(mut self) -> Vec<u8> {
        let cd_offset = self.buf.len() as u32;

        // Central Directory File Headers
        for e in &self.entries {
            self.buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes()); // PK\x01\x02
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            self.buf.extend_from_slice(&e.method.to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
            self.buf.extend_from_slice(&e.crc.to_le_bytes());
            self.buf.extend_from_slice(&e.compressed_size.to_le_bytes());
            self.buf.extend_from_slice(&e.uncompressed_size.to_le_bytes());
            self.buf.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment len
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk number start
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            self.buf.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            self.buf.extend_from_slice(&e.local_header_offset.to_le_bytes());
            self.buf.extend_from_slice(&e.name);
        }

        let cd_size = self.buf.len() as u32 - cd_offset;
        let entry_count = self.entries.len() as u16;

        // End of Central Directory Record (22 bytes)
        self.buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes()); // PK\x05\x06
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk number
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
        self.buf.extend_from_slice(&entry_count.to_le_bytes());
        self.buf.extend_from_slice(&entry_count.to_le_bytes());
        self.buf.extend_from_slice(&cd_size.to_le_bytes());
        self.buf.extend_from_slice(&cd_offset.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment length

        self.buf
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Export the visible meshes of `scene` as a `.3mf` (3D Manufacturing Format) ZIP archive.
pub fn export_3mf(scene: &Scene, unit: CadUnit) -> Vec<u8> {
    let scale = unit.scale_from_meters();
    let parts = collect_visible_parts(scene);

    let content_types = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n",
        "  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n",
        "  <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n",
        "</Types>\n"
    );

    let rels = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n",
        "  <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n",
        "</Relationships>\n"
    );

    let mut model = String::with_capacity(4096);
    model.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        model,
        "<model unit=\"{}\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">",
        unit.threemf_name()
    );
    model.push_str("  <metadata name=\"Application\">Polymour sex-3d</metadata>\n");
    let title = if scene.name.is_empty() { "PolymourScene" } else { scene.name.as_str() };
    let _ = writeln!(model, "  <metadata name=\"Title\">{}</metadata>", xml_escape(title));
    model.push_str("  <resources>\n");

    let mut build_ids = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let obj_id = i + 1;
        let tris = part.mesh.triangulate();
        if tris.is_empty() {
            continue;
        }
        build_ids.push(obj_id);
        let _ = writeln!(
            model,
            "    <object id=\"{obj_id}\" name=\"{}\" type=\"model\">",
            xml_escape(&part.name)
        );
        model.push_str("      <mesh>\n");
        model.push_str("        <vertices>\n");
        for &p in &part.mesh.positions {
            let x = p.x as f64 * scale;
            let y = p.y as f64 * scale;
            let z = p.z as f64 * scale;
            let _ = writeln!(
                model,
                "          <vertex x=\"{}\" y=\"{}\" z=\"{}\"/>",
                fmt_step_f64(x),
                fmt_step_f64(y),
                fmt_step_f64(z)
            );
        }
        model.push_str("        </vertices>\n");
        model.push_str("        <triangles>\n");
        for t in &tris {
            let _ = writeln!(
                model,
                "          <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>",
                t.verts[0], t.verts[1], t.verts[2]
            );
        }
        model.push_str("        </triangles>\n");
        model.push_str("      </mesh>\n");
        model.push_str("    </object>\n");
    }

    model.push_str("  </resources>\n");
    model.push_str("  <build>\n");
    for id in build_ids {
        let _ = writeln!(model, "    <item objectid=\"{id}\"/>");
    }
    model.push_str("  </build>\n");
    model.push_str("</model>\n");

    let mut zip = ZipBuilder::new();
    zip.add_file("[Content_Types].xml", content_types.as_bytes());
    zip.add_file("_rels/.rels", rels.as_bytes());
    zip.add_file("3D/3dmodel.model", model.as_bytes());
    zip.finish()
}

// ============================================================================
// 3. Dimensioned 1200x900 Multi-View Vector .svg Technical Blueprint
// ============================================================================

struct BlueprintEdge {
    a: DVec3,
    b: DVec3,
    /// Adjacent face normals (empty for loose edges, 1 for boundary, 2 for manifold).
    normals: Vec<DVec3>,
    always_visible: bool,
}

fn extract_blueprint_edges(parts: &[VisiblePart], scale: f64) -> Vec<BlueprintEdge> {
    let cos_crease = (20.0_f64).to_radians().cos();
    let mut out = Vec::new();

    for part in parts {
        let positions: Vec<DVec3> = part
            .mesh
            .positions
            .iter()
            .map(|&p| DVec3::from_vec3_scaled(p, scale))
            .collect();

        let mut face_normals = Vec::with_capacity(part.mesh.faces.len());
        for face in &part.mesh.faces {
            let mut n = DVec3::ZERO;
            for (a, b) in face.edges() {
                let p = positions[a as usize];
                let q = positions[b as usize];
                n.x += (p.y - q.y) * (p.z + q.z);
                n.y += (p.z - q.z) * (p.x + q.x);
                n.z += (p.x - q.x) * (p.y + q.y);
            }
            face_normals.push(n.normalize());
        }

        let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (fi, face) in part.mesh.faces.iter().enumerate() {
            for (a, b) in face.edges() {
                let k = if a < b { (a, b) } else { (b, a) };
                edge_faces.entry(k).or_default().push(fi);
            }
        }

        for ((a, b), faces) in edge_faces {
            let normals: Vec<DVec3> = faces.iter().map(|&fi| face_normals[fi]).collect();
            let is_crease = if faces.len() != 2 || part.mesh.is_sharp(a, b) {
                true
            } else {
                normals[0].dot(normals[1]) < cos_crease
            };
            out.push(BlueprintEdge {
                a: positions[a as usize],
                b: positions[b as usize],
                normals,
                always_visible: is_crease,
            });
        }

        for &[a, b] in &part.mesh.loose_edges {
            if (a as usize) < positions.len() && (b as usize) < positions.len() {
                out.push(BlueprintEdge {
                    a: positions[a as usize],
                    b: positions[b as usize],
                    normals: Vec::new(),
                    always_visible: true,
                });
            }
        }
    }

    out
}

#[derive(Clone, Copy)]
struct PanelView {
    title: &'static str,
    /// Panel rectangle `(x, y, w, h)` in SVG pixels.
    rect: (f64, f64, f64, f64),
    /// Orthonormal right, up, and view (towards camera) vectors in 3D.
    right: DVec3,
    up: DVec3,
    view_dir: DVec3,
    /// Optional `(horizontal_label, vertical_label)` for overall dimension callouts.
    dims: Option<(&'static str, &'static str)>,
}

impl PanelView {
    fn project(&self, p: DVec3) -> (f64, f64) {
        (p.dot(self.right), p.dot(self.up))
    }

    fn edge_visible(&self, e: &BlueprintEdge) -> bool {
        if e.always_visible {
            return true;
        }
        // Silhouette edge: adjacent faces straddle the view direction.
        if e.normals.len() == 2 {
            let d0 = e.normals[0].dot(self.view_dir);
            let d1 = e.normals[1].dot(self.view_dir);
            return (d0 >= 0.0) != (d1 >= 0.0);
        }
        false
    }
}

/// Export a dimensioned 1200x900 multi-view vector `.svg` engineering blueprint
/// with **TOP**, **FRONT**, **RIGHT**, and **ISOMETRIC** projections plus a
/// Polymour Engineering Title Block.
pub fn export_blueprint_svg(scene: &Scene, unit: CadUnit) -> String {
    let scale = unit.scale_from_meters();
    let parts = collect_visible_parts(scene);
    let edges = extract_blueprint_edges(&parts, scale);

    // Compute overall world bounding box in target units.
    let mut bmin = DVec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = DVec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut total_faces = 0usize;
    let mut total_verts = 0usize;
    for part in &parts {
        total_faces += part.mesh.faces.len();
        total_verts += part.mesh.positions.len();
        for &p in &part.mesh.positions {
            let q = DVec3::from_vec3_scaled(p, scale);
            bmin.x = bmin.x.min(q.x);
            bmin.y = bmin.y.min(q.y);
            bmin.z = bmin.z.min(q.z);
            bmax.x = bmax.x.max(q.x);
            bmax.y = bmax.y.max(q.y);
            bmax.z = bmax.z.max(q.z);
        }
    }
    let (dim_w, dim_d, dim_h) = if bmin.x.is_finite() {
        ((bmax.x - bmin.x).max(0.0), (bmax.y - bmin.y).max(0.0), (bmax.z - bmin.z).max(0.0))
    } else {
        (0.0, 0.0, 0.0)
    };

    let iso_view = DVec3::new(1.0, -1.0, 1.0).normalize();
    let iso_right = DVec3::new(1.0, 1.0, 0.0).normalize();
    let iso_up = iso_view.cross(iso_right).normalize();

    let panels = [
        PanelView {
            title: "TOP",
            rect: (24.0, 24.0, 570.0, 420.0),
            right: DVec3::X,
            up: DVec3::Y,
            view_dir: DVec3::Z,
            dims: Some(("W", "D")),
        },
        PanelView {
            title: "ISOMETRIC",
            rect: (606.0, 24.0, 570.0, 420.0),
            right: iso_right,
            up: iso_up,
            view_dir: iso_view,
            dims: None,
        },
        PanelView {
            title: "FRONT",
            rect: (24.0, 456.0, 570.0, 420.0),
            right: DVec3::X,
            up: DVec3::Z,
            view_dir: DVec3::new(0.0, -1.0, 0.0),
            dims: Some(("W", "H")),
        },
        PanelView {
            title: "RIGHT",
            rect: (606.0, 456.0, 570.0, 296.0),
            right: DVec3::Y,
            up: DVec3::Z,
            view_dir: DVec3::X,
            dims: Some(("D", "H")),
        },
    ];

    let mut svg = String::with_capacity(16384);
    svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    svg.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 900\" width=\"1200\" height=\"900\">\n");
    svg.push_str("  <defs>\n");
    svg.push_str("    <pattern id=\"bp-grid-minor\" width=\"20\" height=\"20\" patternUnits=\"userSpaceOnUse\">\n");
    svg.push_str("      <path d=\"M 20 0 L 0 0 0 20\" fill=\"none\" stroke=\"#122844\" stroke-width=\"0.6\"/>\n");
    svg.push_str("    </pattern>\n");
    svg.push_str("    <pattern id=\"bp-grid-major\" width=\"100\" height=\"100\" patternUnits=\"userSpaceOnUse\">\n");
    svg.push_str("      <rect width=\"100\" height=\"100\" fill=\"url(#bp-grid-minor)\"/>\n");
    svg.push_str("      <path d=\"M 100 0 L 0 0 0 100\" fill=\"none\" stroke=\"#1B3A63\" stroke-width=\"1.0\"/>\n");
    svg.push_str("    </pattern>\n");
    svg.push_str("    <marker id=\"dim-arrow-end\" viewBox=\"0 0 10 6\" refX=\"10\" refY=\"3\" markerWidth=\"8\" markerHeight=\"5\" orient=\"auto\">\n");
    svg.push_str("      <path d=\"M 0 0 L 10 3 L 0 6 z\" fill=\"#5BC0EB\"/>\n");
    svg.push_str("    </marker>\n");
    svg.push_str("    <marker id=\"dim-arrow-start\" viewBox=\"0 0 10 6\" refX=\"0\" refY=\"3\" markerWidth=\"8\" markerHeight=\"5\" orient=\"auto\">\n");
    svg.push_str("      <path d=\"M 10 0 L 0 3 L 10 6 z\" fill=\"#5BC0EB\"/>\n");
    svg.push_str("    </marker>\n");
    svg.push_str("  </defs>\n");

    // Background & outer engineering frame
    svg.push_str("  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"900\" fill=\"#0B192C\"/>\n");
    svg.push_str("  <rect x=\"16\" y=\"16\" width=\"1168\" height=\"868\" fill=\"url(#bp-grid-major)\" stroke=\"#4A89C7\" stroke-width=\"2\"/>\n");

    let unit_lbl = unit.label();

    for panel in &panels {
        let (px, py, pw, ph) = panel.rect;
        let _ = writeln!(svg, "  <g id=\"view-{}\">", panel.title.to_lowercase());
        let _ = writeln!(
            svg,
            "    <rect x=\"{px:.1}\" y=\"{py:.1}\" width=\"{pw:.1}\" height=\"{ph:.1}\" fill=\"#0D1F38\" fill-opacity=\"0.65\" stroke=\"#2D5A88\" stroke-width=\"1.2\"/>"
        );
        // Panel header label
        let _ = writeln!(
            svg,
            "    <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#7CC6FE\" font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" letter-spacing=\"1.5\">{}</text>",
            px + 12.0,
            py + 22.0,
            panel.title
        );

        // Project visible edges & find 2D bounds
        let mut projected = Vec::new();
        let mut umin = f64::INFINITY;
        let mut umax = f64::NEG_INFINITY;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;

        for e in &edges {
            if !panel.edge_visible(e) {
                continue;
            }
            let (ua, va) = panel.project(e.a);
            let (ub, vb) = panel.project(e.b);
            umin = umin.min(ua).min(ub);
            umax = umax.max(ua).max(ub);
            vmin = vmin.min(va).min(vb);
            vmax = vmax.max(va).max(vb);
            projected.push((ua, va, ub, vb));
        }

        if !projected.is_empty() && umin.is_finite() {
            let du = (umax - umin).max(1e-6);
            let dv = (vmax - vmin).max(1e-6);

            let pad_left = 44.0;
            let pad_top = 42.0;
            let pad_right = if panel.dims.is_some() { 92.0 } else { 40.0 };
            let pad_bottom = if panel.dims.is_some() { 54.0 } else { 34.0 };

            let avail_w = (pw - pad_left - pad_right).max(20.0);
            let avail_h = (ph - pad_top - pad_bottom).max(20.0);
            let s = (avail_w / du).min(avail_h / dv);

            let draw_w = du * s;
            let draw_h = dv * s;
            let ox = px + pad_left + (avail_w - draw_w) * 0.5;
            let oy = py + pad_top + (avail_h - draw_h) * 0.5;

            let map_pt = |u: f64, v: f64| -> (f64, f64) {
                (ox + (u - umin) * s, oy + (vmax - v) * s)
            };

            // Geometry lines
            svg.push_str("    <g stroke=\"#E8F4FD\" stroke-width=\"1.4\" stroke-linecap=\"round\">\n");
            for (ua, va, ub, vb) in projected {
                let (x1, y1) = map_pt(ua, va);
                let (x2, y2) = map_pt(ub, vb);
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\"/>"
                );
            }
            svg.push_str("    </g>\n");

            // Dimension lines for orthographic panels
            if let Some((h_lbl, v_lbl)) = panel.dims {
                let x_left = ox;
                let x_right = ox + draw_w;
                let y_top = oy;
                let y_bot = oy + draw_h;

                // Horizontal dimension line below geometry
                let dim_y = y_bot + 24.0;
                svg.push_str("    <g stroke=\"#5BC0EB\" stroke-width=\"1.0\">\n");
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{x_left:.2}\" y1=\"{:.2}\" x2=\"{x_left:.2}\" y2=\"{:.2}\" stroke-opacity=\"0.7\"/>",
                    y_bot + 4.0,
                    dim_y + 5.0
                );
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{x_right:.2}\" y1=\"{:.2}\" x2=\"{x_right:.2}\" y2=\"{:.2}\" stroke-opacity=\"0.7\"/>",
                    y_bot + 4.0,
                    dim_y + 5.0
                );
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{x_left:.2}\" y1=\"{dim_y:.2}\" x2=\"{x_right:.2}\" y2=\"{dim_y:.2}\" marker-start=\"url(#dim-arrow-start)\" marker-end=\"url(#dim-arrow-end)\"/>"
                );
                // Vertical dimension line right of geometry
                let dim_x = x_right + 24.0;
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{:.2}\" y1=\"{y_top:.2}\" x2=\"{:.2}\" y2=\"{y_top:.2}\" stroke-opacity=\"0.7\"/>",
                    x_right + 4.0,
                    dim_x + 5.0
                );
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{:.2}\" y1=\"{y_bot:.2}\" x2=\"{:.2}\" y2=\"{y_bot:.2}\" stroke-opacity=\"0.7\"/>",
                    x_right + 4.0,
                    dim_x + 5.0
                );
                let _ = writeln!(
                    svg,
                    "      <line x1=\"{dim_x:.2}\" y1=\"{y_top:.2}\" x2=\"{dim_x:.2}\" y2=\"{y_bot:.2}\" marker-start=\"url(#dim-arrow-start)\" marker-end=\"url(#dim-arrow-end)\"/>"
                );
                svg.push_str("    </g>\n");

                let _ = writeln!(
                    svg,
                    "    <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" fill=\"#9CE0FF\" font-family=\"monospace\" font-size=\"11\">{h_lbl}: {du:.1} {unit_lbl}</text>",
                    (x_left + x_right) * 0.5,
                    dim_y + 15.0
                );
                let _ = writeln!(
                    svg,
                    "    <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"start\" fill=\"#9CE0FF\" font-family=\"monospace\" font-size=\"11\">{v_lbl}: {dv:.1} {unit_lbl}</text>",
                    dim_x + 8.0,
                    (y_top + y_bot) * 0.5 + 4.0
                );
            }
        }

        svg.push_str("  </g>\n");
    }

    // Bottom-right Polymour Engineering Title Block
    let scene_label = if scene.name.is_empty() { "Untitled" } else { scene.name.as_str() };
    svg.push_str("  <g id=\"title-block\">\n");
    svg.push_str("    <rect x=\"606\" y=\"764\" width=\"570\" height=\"112\" fill=\"#0A1628\" stroke=\"#4A89C7\" stroke-width=\"1.6\"/>\n");
    svg.push_str("    <line x1=\"606\" y1=\"794\" x2=\"1176\" y2=\"794\" stroke=\"#2D5A88\" stroke-width=\"1\"/>\n");
    svg.push_str("    <line x1=\"606\" y1=\"836\" x2=\"1176\" y2=\"836\" stroke=\"#2D5A88\" stroke-width=\"1\"/>\n");
    svg.push_str("    <line x1=\"890\" y1=\"794\" x2=\"890\" y2=\"876\" stroke=\"#2D5A88\" stroke-width=\"1\"/>\n");
    svg.push_str("    <text x=\"618\" y=\"784\" fill=\"#E8F4FD\" font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" letter-spacing=\"1.2\">POLYMOUR ENGINEERING TITLE BLOCK</text>\n");
    svg.push_str("    <text x=\"1164\" y=\"784\" text-anchor=\"end\" fill=\"#7CC6FE\" font-family=\"monospace\" font-size=\"11\">ISO / 3RD ANGLE</text>\n");
    let _ = writeln!(
        svg,
        "    <text x=\"618\" y=\"812\" fill=\"#8BB8D8\" font-family=\"monospace\" font-size=\"10\">SCENE</text>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"618\" y=\"828\" fill=\"#E8F4FD\" font-family=\"monospace\" font-size=\"12\" font-weight=\"bold\">{}</text>",
        xml_escape(scene_label)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"902\" y=\"812\" fill=\"#8BB8D8\" font-family=\"monospace\" font-size=\"10\">UNITS / PARTS</text>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"902\" y=\"828\" fill=\"#E8F4FD\" font-family=\"monospace\" font-size=\"12\">{} | {} parts | {} faces ({} verts)</text>",
        unit.threemf_name(),
        parts.len(),
        total_faces,
        total_verts
    );
    let _ = writeln!(
        svg,
        "    <text x=\"618\" y=\"852\" fill=\"#8BB8D8\" font-family=\"monospace\" font-size=\"10\">OVERALL BOUNDING BOX (W x D x H)</text>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"618\" y=\"868\" fill=\"#9CE0FF\" font-family=\"monospace\" font-size=\"12\">{dim_w:.1} x {dim_d:.1} x {dim_h:.1} {unit_lbl}</text>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"902\" y=\"852\" fill=\"#8BB8D8\" font-family=\"monospace\" font-size=\"10\">GENERATOR</text>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"902\" y=\"868\" fill=\"#E8F4FD\" font-family=\"monospace\" font-size=\"11\">SexOS Polymour sex-3d</text>"
    );
    svg.push_str("  </g>\n");
    svg.push_str("</svg>\n");

    svg
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    /// Minimal ZIP reader used in tests to extract an entry by path and verify
    /// PKZIP headers, CRC-32, and deflate payload integrity.
    fn extract_zip_entry(zip: &[u8], target: &str) -> Option<Vec<u8>> {
        let mut pos = 0usize;
        while pos + 30 <= zip.len() {
            let sig = u32::from_le_bytes(zip[pos..pos + 4].try_into().ok()?);
            if sig != 0x0403_4B50 {
                break;
            }
            let method = u16::from_le_bytes(zip[pos + 8..pos + 10].try_into().ok()?);
            let expected_crc = u32::from_le_bytes(zip[pos + 14..pos + 18].try_into().ok()?);
            let comp_size = u32::from_le_bytes(zip[pos + 18..pos + 22].try_into().ok()?) as usize;
            let name_len = u16::from_le_bytes(zip[pos + 26..pos + 28].try_into().ok()?) as usize;
            let extra_len = u16::from_le_bytes(zip[pos + 28..pos + 30].try_into().ok()?) as usize;
            let name_start = pos + 30;
            let data_start = name_start + name_len + extra_len;
            let name = std::str::from_utf8(&zip[name_start..name_start + name_len]).ok()?;
            let comp_data = &zip[data_start..data_start + comp_size];
            if name == target {
                let raw = match method {
                    0 => comp_data.to_vec(),
                    8 => {
                        let mut dec = DeflateDecoder::new(comp_data);
                        let mut out = Vec::new();
                        dec.read_to_end(&mut out).ok()?;
                        out
                    }
                    _ => return None,
                };
                assert_eq!(crc32(&raw), expected_crc, "CRC-32 mismatch for {target}");
                return Some(raw);
            }
            pos = data_start + comp_size;
        }
        None
    }

    #[test]
    fn cad_unit_conversions_and_labels() {
        assert_eq!(CadUnit::Millimeter.scale_from_meters(), 1000.0);
        assert_eq!(CadUnit::Centimeter.scale_from_meters(), 100.0);
        assert_eq!(CadUnit::Meter.scale_from_meters(), 1.0);
        assert_eq!(CadUnit::Millimeter.step_prefix(), ".MILLI.");
        assert_eq!(CadUnit::Centimeter.step_prefix(), ".CENTI.");
        assert_eq!(CadUnit::Meter.step_prefix(), "$");
        assert_eq!(CadUnit::Millimeter.threemf_name(), "millimeter");
        assert_eq!(CadUnit::Centimeter.threemf_name(), "centimeter");
        assert_eq!(CadUnit::Meter.threemf_name(), "meter");
        assert_eq!(CadUnit::Millimeter.label(), "mm");
        assert_eq!(CadUnit::Centimeter.label(), "cm");
        assert_eq!(CadUnit::Meter.label(), "m");
    }

    #[test]
    fn step_export_cube_millimeters() {
        let mut scene = Scene::new();
        scene.name = "Bracket".into();
        scene.add_mesh_object("Cube", primitives::cube(2.0));

        let step = export_step(&scene, CadUnit::Millimeter);
        assert!(step.starts_with("ISO-10303-21;\n"));
        assert!(step.trim_end().ends_with("END-ISO-10303-21;"));
        assert!(step.contains("FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));"));
        assert!(step.contains("SI_UNIT(.MILLI.,.METRE.)"));
        assert!(step.contains("MANIFOLD_SOLID_BREP('Cube'"));
        assert!(step.contains("CLOSED_SHELL('Cube'"));
        assert!(step.contains("ADVANCED_BREP_SHAPE_REPRESENTATION('Bracket'"));
        // 6 faces on a cube -> 6 ADVANCED_FACE entities
        assert_eq!(step.matches("ADVANCED_FACE(").count(), 6);
        // 12 deduplicated edges on a cube -> 12 EDGE_CURVE entities
        assert_eq!(step.matches("EDGE_CURVE(").count(), 12);
        // 8 deduplicated vertices on a cube -> 8 VERTEX_POINT entities
        assert_eq!(step.matches("VERTEX_POINT(").count(), 8);
        // Cube of 2.0 m spans -1000..+1000 mm
        assert!(step.contains("1000.0"));
        assert!(step.contains("-1000.0"));
    }

    #[test]
    fn step_export_detects_analytic_cylinder() {
        let mut scene = Scene::new();
        scene.add_mesh_object("Shaft", primitives::cylinder(24, 0.5, 2.0));

        let step = export_step(&scene, CadUnit::Millimeter);
        assert!(step.contains("CYLINDRICAL_SURFACE("));
        // Radius 0.5 m = 500 mm
        assert!(step.contains("500.0"));
        assert!(step.contains("MANIFOLD_SOLID_BREP('Shaft'"));
    }

    #[test]
    fn threemf_export_valid_pkzip_and_xml() {
        let mut scene = Scene::new();
        scene.name = "PrintPart".into();
        scene.add_mesh_object("Cube", primitives::cube(2.0));

        let bytes = export_3mf(&scene, CadUnit::Millimeter);
        // Starts with PK\x03\x04 local file header
        assert_eq!(&bytes[0..4], b"PK\x03\x04");
        // Ends with 22-byte EOCD starting with PK\x05\x06
        let eocd_start = bytes.len() - 22;
        assert_eq!(&bytes[eocd_start..eocd_start + 4], b"PK\x05\x06");

        let ct = String::from_utf8(extract_zip_entry(&bytes, "[Content_Types].xml").unwrap()).unwrap();
        assert!(ct.contains("3dmanufacturing-3dmodel+xml"));

        let rels = String::from_utf8(extract_zip_entry(&bytes, "_rels/.rels").unwrap()).unwrap();
        assert!(rels.contains("/3D/3dmodel.model"));

        let model = String::from_utf8(extract_zip_entry(&bytes, "3D/3dmodel.model").unwrap()).unwrap();
        assert!(model.contains("xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\""));
        assert!(model.contains("unit=\"millimeter\""));
        assert!(model.contains("<object id=\"1\" name=\"Cube\" type=\"model\">"));
        assert!(model.contains("<item objectid=\"1\"/>"));
        // 8 vertices, 12 triangles for a 2m cube (scaled to +-1000 mm)
        assert_eq!(model.matches("<vertex ").count(), 8);
        assert_eq!(model.matches("<triangle ").count(), 12);
        assert!(model.contains("x=\"1000.0\""));
    }

    #[test]
    fn blueprint_svg_has_four_views_dimensions_and_title_block() {
        let mut scene = Scene::new();
        scene.name = "Housing".into();
        scene.add_mesh_object("Cube", primitives::cube(2.0));

        let svg = export_blueprint_svg(&scene, CadUnit::Millimeter);
        assert!(svg.contains("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("viewBox=\"0 0 1200 900\""));
        assert!(svg.contains(">TOP<"));
        assert!(svg.contains(">FRONT<"));
        assert!(svg.contains(">RIGHT<"));
        assert!(svg.contains(">ISOMETRIC<"));
        assert!(svg.contains("W: 2000.0 mm"));
        assert!(svg.contains("D: 2000.0 mm"));
        assert!(svg.contains("H: 2000.0 mm"));
        assert!(svg.contains("POLYMOUR ENGINEERING TITLE BLOCK"));
        assert!(svg.contains("Housing"));
        assert!(svg.contains("<line "));
    }
}

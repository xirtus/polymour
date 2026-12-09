// SPDX-License-Identifier: GPL-3.0-only
//! Generates authentic Polymour CPU path-traced showcase renders for the README:
//!   cargo run --release -p sex-3d --example showcase_renders -- <out_dir>
use sex_3d::{
    cad_sketch::{Constraint, Sketch, SketchPlane},
    fracture::{voronoi_fracture, FractureOptions, SeedDistribution},
    gpu::GpuRenderer,
    modifiers::Modifier,
    primitives,
    procedural_sops::{curve_sweep, wrangle_mesh, VdbSdfGrid},
    render::{self, RenderSettings, ViewTransform},
    scene::{Light, LightKind, Material, Object, ObjectData, Scene},
    Aabb, Vec2, Vec3,
};
use std::path::Path;

fn save_render(gpu: &GpuRenderer, scene: &Scene, path: &Path, width: u32, height: u32, samples: u32) {
    let settings = RenderSettings {
        width,
        height,
        samples,
        denoise: true,
        ..Default::default()
    };
    let (img, report) = gpu.render_scene(scene, &settings);
    eprintln!(
        "Rendered {} ({}x{}, {} spp) via {:?} in {:.1}ms (trace {:.1}ms, denoise {:.1}ms, {:.1} Mrays/s)",
        path.display(),
        width,
        height,
        samples,
        report.backend,
        report.total_ms,
        report.trace_ms,
        report.denoise_ms,
        report.rays_per_sec / 1e6,
    );
    let rgba = render::to_srgb8_with(&img, ViewTransform::AgX, 0.15);
    let f = std::fs::File::create(path).expect("create png");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&rgba).unwrap();
}

fn studio_scene() -> Scene {
    let mut s = Scene::startup();
    // Hide default Cube without shifting object indices (preserves active_camera index)
    if let Some(cube) = s.objects.iter_mut().find(|o| o.name == "Cube") {
        cube.visible = false;
    }
    // Studio floor
    let floor_mat = s.add_material(Material {
        name: "StudioFloor".into(),
        base_color: [0.11, 0.12, 0.16, 1.0],
        roughness: 0.45,
        metallic: 0.05,
        ..Default::default()
    });
    let floor = s.add_mesh_object("Floor", primitives::plane(40.0));
    s.objects[floor].transform.location = Vec3::new(0.0, 0.0, -1.05);
    s.objects[floor].materials.push(floor_mat);

    // Add a cool rim light opposite the default key light
    let rim = Light {
        kind: LightKind::Point,
        color: Vec3::new(0.45, 0.72, 1.0),
        power: 650.0,
        radius: 0.8,
        ..Default::default()
    };
    let mut rim_obj = Object::new("RimLight", ObjectData::Light(rim));
    rim_obj.transform.location = Vec3::new(-5.0, 4.5, 4.0);
    s.add_object(rim_obj);

    s.world.color = Vec3::new(0.08, 0.10, 0.15);
    s
}

fn scene_pbr_studio() -> Scene {
    let mut s = studio_scene();
    let glass = s.add_material(Material {
        name: "CrystalGlass".into(),
        base_color: [0.92, 0.97, 1.0, 1.0],
        transmission: 1.0,
        roughness: 0.02,
        ior: 1.52,
        ..Default::default()
    });
    let gold = s.add_material(Material {
        name: "BrushedGold".into(),
        base_color: [1.0, 0.73, 0.30, 1.0],
        metallic: 1.0,
        roughness: 0.22,
        ..Default::default()
    });
    let coral = s.add_material(Material {
        name: "AnodizedCoral".into(),
        base_color: [0.95, 0.38, 0.48, 1.0],
        metallic: 0.75,
        roughness: 0.28,
        ..Default::default()
    });

    // CAD Sketcher extruded mechanical bracket in background
    let mut sk = Sketch::new(SketchPlane::xy());
    let p0 = sk.add_point(Vec2::new(-1.0, -0.5), true);
    let p1 = sk.add_point(Vec2::new(1.0, -0.5), false);
    let p2 = sk.add_point(Vec2::new(1.0, 0.5), false);
    let p3 = sk.add_point(Vec2::new(-1.0, 0.5), false);
    sk.add_constraint(Constraint::Fixed(p0, Vec2::new(-1.0, -0.5)));
    sk.add_constraint(Constraint::Horizontal(p0, p1));
    sk.add_constraint(Constraint::Distance(p0, p1, 2.0));
    sk.add_constraint(Constraint::Vertical(p1, p2));
    sk.add_constraint(Constraint::Distance(p1, p2, 1.0));
    sk.add_constraint(Constraint::Horizontal(p2, p3));
    sk.add_constraint(Constraint::Vertical(p3, p0));
    let _ = sk.solve(64, 1e-4);
    let cad_mesh = sk.extrude_profile(&[p0, p1, p2, p3], 0.45, false);
    let cad_obj = s.add_mesh_object("CadBlock", cad_mesh);
    s.objects[cad_obj].transform.location = Vec3::new(-1.6, 0.8, -1.05);
    s.objects[cad_obj].materials.push(coral);

    let sphere = s.add_mesh_object("GlassSphere", primitives::ico_sphere(3, 0.95));
    s.objects[sphere].transform.location = Vec3::new(1.7, -0.6, -0.1);
    s.objects[sphere].materials.push(glass);

    let torus = s.add_mesh_object("GoldTorus", primitives::torus(40, 18, 1.15, 0.34));
    s.objects[torus].transform.location = Vec3::new(-0.3, -1.3, -0.71);
    s.objects[torus].materials.push(gold);
    s.objects[torus].modifiers.push(Modifier::Subdivision {
        levels: 1,
        simple: false,
    });
    s
}

fn scene_voronoi_fracture() -> Scene {
    let mut s = studio_scene();
    let obsidian = s.add_material(Material {
        name: "ObsidianShell".into(),
        base_color: [0.16, 0.18, 0.26, 1.0],
        metallic: 0.85,
        roughness: 0.22,
        ..Default::default()
    });
    let core_gold = s.add_material(Material {
        name: "MoltenCore".into(),
        base_color: [1.0, 0.52, 0.18, 1.0],
        metallic: 0.9,
        roughness: 0.25,
        emission: Vec3::new(0.85, 0.35, 0.08),
        emission_strength: 1.4,
        ..Default::default()
    });

    let base = primitives::cube(2.2);
    let opts = FractureOptions {
        distribution: SeedDistribution::RadialImpact {
            impact_point: Vec3::new(0.4, -0.4, 0.3),
            inner_count: 8,
            outer_count: 8,
            impact_radius: 0.85,
            seed: 2026,
        },
        interior_material: 1,
        explode_scale: 0.32,
        generate_interior_uvs: true,
    };
    let res = voronoi_fracture(&base, &opts);
    for shard in res.shards {
        let idx = s.add_mesh_object(&format!("Shard_{}", shard.id), shard.mesh);
        s.objects[idx].transform.location = Vec3::new(0.0, 0.0, 0.35);
        s.objects[idx].materials = vec![obsidian, core_gold];
    }
    s
}

fn scene_procedural_sops() -> Scene {
    let mut s = studio_scene();
    let cyan = s.add_material(Material {
        name: "VdbCyan".into(),
        base_color: [0.22, 0.82, 0.95, 1.0],
        metallic: 0.75,
        roughness: 0.20,
        ..Default::default()
    });
    let violet = s.add_material(Material {
        name: "SweepViolet".into(),
        base_color: [0.74, 0.45, 0.98, 1.0],
        metallic: 0.85,
        roughness: 0.22,
        ..Default::default()
    });

    // VDB Smooth Boolean metaball sculpture
    let bounds = Aabb { min: Vec3::splat(-2.0), max: Vec3::splat(2.0) };
    let mut a = VdbSdfGrid::from_bounds(bounds, 0.14, 2);
    a.eval_sphere(Vec3::new(-0.55, 0.0, 0.0), 0.85);
    let mut b = VdbSdfGrid::from_bounds(bounds, 0.14, 2);
    b.eval_sphere(Vec3::new(0.55, 0.1, 0.25), 0.78);
    a.smooth_union(&b, 0.45);
    let mut c = VdbSdfGrid::from_bounds(bounds, 0.14, 2);
    c.eval_capsule(Vec3::new(0.0, -0.8, -0.2), Vec3::new(0.0, 0.8, 0.4), 0.42);
    a.smooth_union(&c, 0.35);
    let mut vdb_mesh = a.to_mesh_marching_cubes(0.0);
    let _ = wrangle_mesh(&mut vdb_mesh, "@P.z += sin(@P.x * 2.5) * 0.08;");
    let vdb_obj = s.add_mesh_object("VdbSculpture", vdb_mesh);
    s.objects[vdb_obj].transform.location = Vec3::new(0.0, 0.0, 0.25);
    s.objects[vdb_obj].materials.push(cyan);

    // Bishop parallel-transport helical CurveSweep ribbon
    let path: Vec<Vec3> = (0..48)
        .map(|i| {
            let t = i as f32 / 47.0 * std::f32::consts::TAU;
            Vec3::new(t.cos() * 2.1, t.sin() * 2.1, (t * 2.0).sin() * 0.45 + 0.1)
        })
        .collect();
    let profile: Vec<Vec2> = (0..12)
        .map(|i| {
            let a = i as f32 / 12.0 * std::f32::consts::TAU;
            Vec2::new(a.cos() * 0.14, a.sin() * 0.14)
        })
        .collect();
    let sweep = curve_sweep(&path, &profile, true, true);
    let sw_obj = s.add_mesh_object("HelixSweep", sweep);
    s.objects[sw_obj].materials.push(violet);
    s
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "docs/media".to_string());
    let dir = Path::new(&out_dir);
    std::fs::create_dir_all(dir).expect("create output dir");

    let gpu = GpuRenderer::auto();
    eprintln!("Polymour GPU backend: {:?}", gpu.capabilities().backend);

    let (w, h, spp) = if gpu.is_gpu_accelerated() {
        (1280, 720, 64)
    } else {
        (800, 450, 32)
    };

    save_render(&gpu, &scene_pbr_studio(), &dir.join("showcase_pbr.png"), w, h, spp);
    save_render(
        &gpu,
        &scene_voronoi_fracture(),
        &dir.join("showcase_fracture.png"),
        w,
        h,
        spp,
    );
    save_render(
        &gpu,
        &scene_procedural_sops(),
        &dir.join("showcase_procedural.png"),
        w,
        h,
        spp,
    );
}

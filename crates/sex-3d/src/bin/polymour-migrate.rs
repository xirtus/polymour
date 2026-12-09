// SPDX-License-Identifier: GPL-3.0-only
//! Standalone CLI for migrating Unity and Unreal Engine projects to Polymour / pure Rust:
//!   polymour-migrate unity  <src_dir> --out <out_dir>
//!   polymour-migrate unreal <src_dir> --out <out_dir>
use sex_3d::{
    canvas_export::{render_canvas_html, RenderInfo},
    import_unity::{import_unity_project, index_unity_project},
    import_unreal::import_unreal_project,
    io::{self, Format},
    migrate_logic::{
        parse_blueprint_t3d, transpile_unity_csharp, transpile_unreal_blueprint,
        write_migrated_rust_project, AssetConversionEntry, MigrationSummary, TranspiledRustModule,
    },
    quad_preview::render_quad_png,
};
use std::path::{Path, PathBuf};

fn usage() {
    eprintln!("polymour-migrate 0.1.0 — Unity & Unreal Engine -> Polymour / Pure-Rust Migrator");
    eprintln!("Usage:");
    eprintln!("  polymour-migrate unity  <project_dir> [--out <out_dir>]");
    eprintln!("  polymour-migrate unreal <project_dir> [--out <out_dir>]");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return;
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("polymour-migrate 0.1.0");
        return;
    }

    let engine = args[0].as_str();
    let src = args.get(1).map(PathBuf::from).unwrap_or_else(|| {
        usage();
        std::process::exit(1);
    });
    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out" || w[0] == "-o")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| PathBuf::from("polymour_migrated"));

    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| {
        eprintln!("Failed to create {}: {e}", out_dir.display());
        std::process::exit(1);
    });

    let project_name = src
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("migrated_project")
        .to_string();

    match engine {
        "unity" => run_unity(&src, &out_dir, &project_name),
        "unreal" => run_unreal(&src, &out_dir, &project_name),
        other => {
            eprintln!("Unknown engine '{other}'. Expected 'unity' or 'unreal'.");
            usage();
            std::process::exit(1);
        }
    }
}

fn export_scene_bundle(scene: &sex_3d::Scene, out_dir: &Path) {
    if let Ok(glb) = io::export(scene, Format::Glb) {
        let _ = std::fs::write(out_dir.join("scene.glb"), glb);
    }
    if let Ok(blend) = io::export(scene, Format::Blend) {
        let _ = std::fs::write(out_dir.join("scene.blend"), blend);
    }
    let html = render_canvas_html(scene, &RenderInfo::default());
    let _ = std::fs::write(out_dir.join("scene_audit.html"), html);
    let png = render_quad_png(scene, 800, 600);
    let _ = std::fs::write(out_dir.join("quad_preview.png"), png);
}

fn run_unity(src: &Path, out_dir: &Path, project_name: &str) {
    let (scene, report) = import_unity_project(src).unwrap_or_else(|e| {
        eprintln!("Unity import failed: {e}");
        std::process::exit(1);
    });
    export_scene_bundle(&scene, out_dir);

    let index = index_unity_project(src);
    let mut modules: Vec<TranspiledRustModule> = Vec::new();
    for cs_path in &index.scripts {
        if let Ok(code) = std::fs::read_to_string(cs_path) {
            let fname = cs_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("script.cs");
            modules.push(transpile_unity_csharp(&code, fname));
        }
    }

    let summary = MigrationSummary {
        source_engine: "Unity".to_string(),
        source_project: src.display().to_string(),
        assets: vec![
            AssetConversionEntry {
                source_path: format!("{} scene(s)", index.scenes.len()),
                target_path: "scene.glb / scene.blend".into(),
                kind: "Scene".into(),
                status: "converted".into(),
                notes: format!(
                    "{} objects, {} meshes, {} lights, {} cameras (LH Y-Up -> RH Z-Up)",
                    report.objects_imported,
                    report.meshes_imported,
                    report.lights_imported,
                    report.cameras_imported
                ),
            },
            AssetConversionEntry {
                source_path: format!("{} material(s)", index.materials.len()),
                target_path: "scene.blend (materials)".into(),
                kind: "Material".into(),
                status: "converted".into(),
                notes: format!("{} PBR materials converted", report.materials_imported),
            },
            AssetConversionEntry {
                source_path: format!("{} C# script(s)", index.scripts.len()),
                target_path: "rust_logic/src/".into(),
                kind: "Logic".into(),
                status: "transpiled".into(),
                notes: format!("{} Rust PolymourHost modules generated", modules.len()),
            },
        ],
        notes: report.warnings,
    };

    write_migrated_rust_project(out_dir, project_name, &modules, &summary).unwrap_or_else(|e| {
        eprintln!("Failed writing migrated project: {e}");
        std::process::exit(1);
    });

    println!(
        "Migrated Unity project '{}' -> {} ({} objects, {} meshes, {} scripts)",
        project_name,
        out_dir.display(),
        report.objects_imported,
        report.meshes_imported,
        modules.len()
    );
}

fn run_unreal(src: &Path, out_dir: &Path, project_name: &str) {
    let (scene, info, report) = import_unreal_project(src).unwrap_or_else(|e| {
        eprintln!("Unreal import failed: {e}");
        std::process::exit(1);
    });
    export_scene_bundle(&scene, out_dir);

    let mut modules: Vec<TranspiledRustModule> = Vec::new();
    for t3d_path in &info.t3d_files {
        if let Ok(text) = std::fs::read_to_string(t3d_path) {
            if text.contains("K2Node_") {
                let graph = parse_blueprint_t3d(&text);
                if !graph.nodes.is_empty() {
                    modules.push(transpile_unreal_blueprint(&graph));
                }
            }
        }
    }

    let summary = MigrationSummary {
        source_engine: format!("Unreal Engine ({})", info.engine_association),
        source_project: src.display().to_string(),
        assets: vec![
            AssetConversionEntry {
                source_path: format!("{} T3D level(s)", info.t3d_files.len()),
                target_path: "scene.glb / scene.blend".into(),
                kind: "Level".into(),
                status: "converted".into(),
                notes: format!(
                    "{} actors, {} meshes, {} lights, {} cameras (LH Z-Up cm -> RH Z-Up m)",
                    report.actors_imported,
                    report.meshes_created,
                    report.lights_created,
                    report.cameras_created
                ),
            },
            AssetConversionEntry {
                source_path: format!("{} .uasset/.umap", info.uasset_files.len() + info.umap_files.len()),
                target_path: "MIGRATION_REPORT.md".into(),
                kind: "Package".into(),
                status: "inventoried".into(),
                notes: format!("{} binary packages parsed", report.uasset_summaries.len()),
            },
            AssetConversionEntry {
                source_path: format!("{} Blueprint(s)", report.blueprint_actors.len().max(modules.len())),
                target_path: "rust_logic/src/".into(),
                kind: "Logic".into(),
                status: "transpiled".into(),
                notes: format!("{} Rust PolymourHost modules generated", modules.len()),
            },
        ],
        notes: report.warnings,
    };

    write_migrated_rust_project(out_dir, project_name, &modules, &summary).unwrap_or_else(|e| {
        eprintln!("Failed writing migrated project: {e}");
        std::process::exit(1);
    });

    println!(
        "Migrated Unreal project '{}' -> {} ({} actors, {} meshes, {} blueprints)",
        project_name,
        out_dir.display(),
        report.actors_imported,
        report.meshes_created,
        modules.len()
    );
}

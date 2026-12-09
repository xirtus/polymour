<div align="center">

<img src="docs/media/polymour-hero.png" alt="Polymour — Pure-Rust 3D Suite" width="100%" />

# **Polymour**

### **Next-Generation Pure-Rust 3D Modeling, CAD, Retopology, VFX & Path-Tracing Suite**

*Blender's workflows + Houdini's procedural power + Substance's layer stack + Fusion's CAD constraints + Native MCP for AI agents — compiled to a single blazing-fast Rust binary.*

[![Release](https://img.shields.io/github/v/release/xirtus/polymour?color=f38ba8&style=for-the-badge)](https://github.com/xirtus/polymour/releases)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-cba6f7?style=for-the-badge)](LICENSE)
[![Pure Rust](https://img.shields.io/badge/100%25-Pure%20Rust-fab387?style=for-the-badge&logo=rust)](crates/sex-3d)
[![Native MCP](https://img.shields.io/badge/AI-Native%20MCP%20Server-89dceb?style=for-the-badge)](crates/sex-3d/src/mcp.rs)
[![.blend + bpy](https://img.shields.io/badge/Blender-.blend%20%2B%20bpy-a6e3a1?style=for-the-badge)](apps/polymour/python)

[**Download Latest Release**](https://github.com/xirtus/polymour/releases) · [**Quick Start**](#-quick-start) · [**AI / MCP Setup**](#-native-rust-mcp-server-ai-native-3d) · [**Feature Matrix**](#-built-in-where-others-need-paid-addons)

</div>

---

## ✨ Rendered Directly on GPU in Polymour

Every 1280×720 64-spp image below was procedurally generated and **GPU path-traced natively in Rust** using `crates/sex-3d/src/gpu` (`wgpu` Metal / Vulkan / DX12 + SexOS `sex-satin` Vulkan compute) with 3-pass GPU A-Trous wavelet denoising (~3.9–14 ms) and AgX tonemapping — hitting **334+ Mrays/s on Apple M5 Metal**.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/media/showcase_pbr.png" alt="Polymour PBR Path Tracer + CAD Sketcher" width="100%" /><br/>
      <b>AgX Path Tracer + 2D CAD Sketcher</b><br/>
      <sub>Refractive glass, brushed gold SubD torus &amp; constraint-solved extruded CAD block</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/media/showcase_fracture.png" alt="Polymour 3D Voronoi Fracture" width="100%" /><br/>
      <b>3D Voronoi Fracture &amp; Glue Networks</b><br/>
      <sub>Radial-impact shattering with auto-capped interior UVs &amp; emissive core slot</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/media/showcase_procedural.png" alt="Polymour VDB Smooth Booleans & SOPs" width="100%" /><br/>
      <b>VDB Smooth Booleans + CurveSweep + Wrangle</b><br/>
      <sub>Level-set SDF blending, Bishop parallel-transport sweep &amp; VEX-style displacement</sub>
    </td>
  </tr>
</table>

---

## 🚀 Built-In Where Others Need Paid Addons

Polymour is developed as the flagship 3D suite of [SexOS](https://github.com/Xaebia/sexos) and mirrors here as a standalone GPL-3.0 repository. Instead of forcing artists to hunt for dozens of slow Python addons, Polymour builds industry-standard workflows **directly into its multithreaded Rust core**:

| Capability | Typical Workflow Elsewhere | **Polymour (Built-In, Pure Rust)** |
| :--- | :--- | :--- |
| **Hard-Surface Modeling** | Paid addons (HardOps, Boxcutter, EdgeFlow, F2) | **EdgeFlow** (`set_edge_flow`), **F2** smart quad fill, **Quick Attach**, & **EasyOps** non-destructive live boolean/mirror/bevel stack |
| **Parametric 2D CAD** | Separate CAD app or Python plugin | **Built-in 2D Constraint Sketcher** (15 constraints, Levenberg-Marquardt solver, DOF estimation, 3D Extrude & Revolve) |
| **Retopology & Auto-Remesh** | Python `bmesh` bottleneck / external tool | **SAH BVH Surface Snap**, **PolyQuilt** gesture retopo, **RetopoFlow** Contours/PolyStrips/Strokes, & **4-RoSy Quad Auto-Remesher** |
| **UVs & PBR Layer Painting** | Weak default packer + external Substance Painter | **TexTools/Mio3** rectify & texel density, **xatlas-style** skyline packer, **Curvature/Cavity/AO/ID bakers**, & **Ucupaint** non-destructive PBR layer stack |
| **Procedural VFX & Destruction** | Separate Houdini license | **3D Voronoi Shatter** + breakable **Glue Networks**, **VDB SDF Smooth Booleans**, **Poisson Scatter**, **PolyWire**, **VEX-style Attribute Wrangle**, & **FLIP Whitewater/Foam** |
| **AI Agent Control** | Fragile socket/Python bridge | **Native Rust MCP Server** (`polymour --mcp` / `polymour-mcp`) with 16 live tools & headless PNG visual feedback |
| **Version Control & Pipeline** | Opaque binary `.blend` files | **Git-Native 3D Scene Diff & 3-Way Merge**, **Real-Time Topology/Print Linter**, **Parametric History DAG**, **Nanite-Style Cluster LOD**, & **Interactive HTML Canvas Export** |

---

## 🤖 Native Rust MCP Server (AI-Native 3D)

Polymour speaks **Model Context Protocol (JSON-RPC 2.0)** natively over `stdio` — no Python IPC lag, no sockets to configure. Connect Claude Desktop, Cursor, or Antigravity directly to `polymour-mcp`:

```json
{
  "mcpServers": {
    "polymour": {
      "command": "polymour-mcp",
      "args": []
    }
  }
}
```

**16 Built-in Live Tools**: `scene_overview` · `create_primitive` · `transform_object` · `duplicate_object` · `delete_object` · `set_material` · `run_script` (`polyops` / `bpy`) · `inspect_mesh` · `render_preview` *(returns live base64 PNG!)* · `export_scene` *(glTF/GLB/OBJ/STL/PLY/FBX/.blend)* · `audit_mesh` · `voronoi_fracture` · `quad_remesh` · `uv_auto_atlas` · `wrangle_mesh` · `export_canvas_html`.

---

## 🧩 Code Examples (Pure Rust Core)

<details open>
<summary><b>1. 3D Voronoi Fracture & Breakable Glue Network</b></summary>

```rust
use sex_3d::{primitives, fracture::*, Vec3};

let cube = primitives::cube(2.0);
let mut result = voronoi_fracture(&cube, &FractureOptions {
    distribution: SeedDistribution::RadialImpact {
        impact_point: Vec3::new(0.4, -0.3, 0.2),
        inner_count: 10,
        outer_count: 8,
        impact_radius: 0.75,
        seed: 42,
    },
    interior_material: 1,
    explode_scale: 0.15,
    generate_interior_uvs: true,
});

// Break glue bonds around an impact impulse and query surviving rigid clusters
let broken = result.glue.apply_impact_impulse(Vec3::new(0.4, -0.3, 0.2), 50.0, 0.9);
let clusters = result.glue.connected_clusters();
```

</details>

<details>
<summary><b>2. Parametric 2D CAD Constraint Sketcher → 3D Solid</b></summary>

```rust
use sex_3d::{cad_sketch::*, Vec2};

let mut sketch = Sketch::new(SketchPlane::xy());
let p0 = sketch.add_point(Vec2::new(0.0, 0.0), true);
let p1 = sketch.add_point(Vec2::new(2.3, 0.1), false);
let p2 = sketch.add_point(Vec2::new(2.1, 1.4), false);
let p3 = sketch.add_point(Vec2::new(-0.2, 1.1), false);

sketch.add_constraint(Constraint::Fixed(p0, Vec2::ZERO));
sketch.add_constraint(Constraint::Horizontal(p0, p1));
sketch.add_constraint(Constraint::Distance(p0, p1, 2.0));
sketch.add_constraint(Constraint::Vertical(p1, p2));
sketch.add_constraint(Constraint::Distance(p1, p2, 1.0));
sketch.add_constraint(Constraint::Horizontal(p2, p3));
sketch.add_constraint(Constraint::Vertical(p3, p0));

let report = sketch.solve(64, 1e-5);
assert!(report.converged && report.dof_estimate == 0);
let solid_mesh = sketch.extrude_profile(&[p0, p1, p2, p3], 0.5, false);
```

</details>

<details>
<summary><b>3. VEX-Style Attribute Wrangle & VDB Smooth Booleans</b></summary>

```rust
use sex_3d::{procedural_sops::*, Aabb, Vec3};

let bounds = Aabb { min: Vec3::splat(-2.0), max: Vec3::splat(2.0) };
let mut a = VdbSdfGrid::from_bounds(bounds, 0.12, 2);
a.eval_sphere(Vec3::new(-0.5, 0.0, 0.0), 0.8);
let mut b = VdbSdfGrid::from_bounds(bounds, 0.12, 2);
b.eval_sphere(Vec3::new(0.5, 0.0, 0.0), 0.8);
a.smooth_union(&b, 0.4);

let mut mesh = a.to_mesh_marching_cubes(0.0);
wrangle_mesh(&mut mesh, "@P.z += sin(@P.x * 3.0) * 0.12;").unwrap();
```

</details>

<details>
<summary><b>4. Git-Native 3D Scene Diff, 3-Way Merge & Topology Linter</b></summary>

```rust
use sex_3d::{beyond::*, primitives, scene::Scene};

// Real-time game/SubD/3D-print readiness audit + one-click auto-fix
let mut mesh = primitives::cube(2.0);
let audit = audit_mesh(&mesh);
println!("Readiness: {}/100 (watertight={})", audit.readiness_score, audit.is_watertight);

// Structural 3-way merge of scenes edited by two artists on separate git branches
let base = Scene::startup();
let ours = base.clone();
let theirs = base.clone();
let merged = merge_scenes_3way(&base, &ours, &theirs);
assert!(merged.conflicts.is_empty());
```

</details>

---

## ⚡ Quick Start

### Download Prebuilt Binaries
Grab the latest release from [**Releases**](https://github.com/xirtus/polymour/releases) — includes the standalone `polymour-mcp` native Rust MCP server binary and source bundles.

### Build & Run from Source

```sh
# Run the full 341-test core suite (CPU + GPU backends)
cargo test --release -p sex-3d --features gpu-wgpu

# Render 1280x720 64-spp showcase images on your GPU (Metal / Vulkan / DX12)
cargo run --release -p sex-3d --features gpu-wgpu --example showcase_renders -- docs/media

# Launch the GPU-accelerated native Rust MCP server over stdio
cargo run --release -p sex-3d --features gpu-wgpu --bin polymour-mcp
```

### Full GUI Suite (via [SexOS](https://github.com/Xaebia/sexos))
```sh
cargo run --release -p polymour -- --screenshot out.png
cargo run --release -p polymour -- --mcp
```

---

## 🗂 Repository Layout

| Path | Description |
| :--- | :--- |
| `crates/sex-3d` | Pure-Rust 3D core: half-edge meshes, hard-surface/CAD, retopo, UV/layer paint, Voronoi fracture, VDB SOPs, physics/FLIP whitewater, AgX path tracer, `.blend`/glTF/FBX/OBJ/STL/PLY I/O, Git 3D diff/merge, and native MCP server |
| `apps/polymour` | Full Blender-keyed desktop & SexOS 3D GUI (Viewport, Outliner, Shader/Geo Node Editor, Timeline, Sculpt, Grease Pencil, Sequencer, Python `bpy` runtime) |
| `crates/polymour-sdk` | Rust guest SDK for writing high-speed WASM addons |
| `crates/polymour-wasm` | Sandboxed WASM addon runtime with fuel & memory limits |
| `scripts/polymour` | `.blend` SDNA table generator, macOS/Linux packaging, and SexOS mirror script |

> **Contributing**: Polymour is developed inside [Xaebia/sexos](https://github.com/Xaebia/sexos) and synced here. Pull requests and issues are welcome!

---

<div align="center">
  <sub>Licensed under <b>GPL-3.0-only</b> · Built with ❤️ in Rust</sub>
</div>

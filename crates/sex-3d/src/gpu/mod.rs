// SPDX-License-Identifier: GPL-3.0-only
//! Unified GPU Compute & Rendering Layer for Polymour (`crates/sex-3d`).
//!
//! Supports:
//! - **`gpu-wgpu`** (macOS Metal, Linux Vulkan, Windows DX12): real hardware GPU
//!   BVH path tracing, GPU A-Trous denoising, and FLIP whitewater particle advection.
//! - **`gpu-satin`** (SexOS native): direct Satin Vulkan compute root-table & QMD
//!   dispatch bridge targeting `sexgpu-nv` on NVIDIA Ampere (RTX 3070+).
//! - **CPU fallback**: seamless fallback to `crate::render::render` when no GPU
//!   backend is compiled or available (headless CI).
pub mod cwbvh;
pub mod pack;
pub mod restir_svgf;
pub mod satin_backend;
pub mod sexos_native;
pub mod shaders;
pub mod wavefront;
#[cfg(feature = "gpu-wgpu")]
pub mod wgpu_backend;

use crate::math::Vec3;
use crate::physics::whitewater::WhitewaterParticle;
use crate::render::{self, RenderSettings};
use crate::scene::{Image, Scene};
use std::time::Instant;

/// Active GPU execution backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuBackendKind {
    Wgpu {
        adapter_name: String,
        backend: String,
    },
    Satin {
        arch: String,
    },
    CpuFallback,
}

/// Hardware capabilities reported by the active backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub available: bool,
    pub backend: GpuBackendKind,
    pub max_storage_buffer_bytes: u64,
    pub workgroup_size: [u32; 3],
}

/// Timing & throughput telemetry for a GPU/CPU render.
#[derive(Clone, Debug)]
pub struct GpuRenderReport {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub backend: GpuBackendKind,
    pub build_ms: f64,
    pub trace_ms: f64,
    pub denoise_ms: f64,
    pub total_ms: f64,
    pub rays_per_sec: f64,
}

/// Unified Polymour GPU renderer with automatic hardware detection and CPU fallback.
pub struct GpuRenderer {
    #[cfg(feature = "gpu-wgpu")]
    wgpu: Option<wgpu_backend::WgpuBackend>,
    caps: GpuCapabilities,
}

impl GpuRenderer {
    /// Detect the best available GPU backend (Metal / Vulkan / DX12 via `wgpu`),
    /// falling back cleanly to CPU if no GPU is present.
    pub fn auto() -> Self {
        #[cfg(feature = "gpu-wgpu")]
        {
            if let Some(wb) = wgpu_backend::WgpuBackend::try_new() {
                let caps = wb.capabilities().clone();
                return Self {
                    wgpu: Some(wb),
                    caps,
                };
            }
            return Self {
                wgpu: None,
                caps: cpu_fallback_caps(),
            };
        }
        #[cfg(not(feature = "gpu-wgpu"))]
        {
            Self {
                caps: cpu_fallback_caps(),
            }
        }
    }

    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }

    pub fn is_gpu_accelerated(&self) -> bool {
        self.caps.available
    }

    /// Render a scene using the GPU compute path tracer (+ optional GPU A-Trous denoiser),
    /// or fall back transparently to the CPU path tracer.
    pub fn render_scene(&self, scene: &Scene, settings: &RenderSettings) -> (Image, GpuRenderReport) {
        #[cfg(feature = "gpu-wgpu")]
        if let Some(wb) = &self.wgpu {
            return wb.render_scene(scene, settings);
        }

        let t0 = Instant::now();
        let res = render::render(scene, settings);
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let est_rays = (settings.width as f64)
            * (settings.height as f64)
            * (settings.samples.max(1) as f64)
            * (settings.max_bounces.max(1) as f64 * 0.65);
        let report = GpuRenderReport {
            width: settings.width,
            height: settings.height,
            samples: settings.samples,
            backend: GpuBackendKind::CpuFallback,
            build_ms: 0.0,
            trace_ms: total_ms,
            denoise_ms: 0.0,
            total_ms,
            rays_per_sec: est_rays / (total_ms / 1000.0).max(1e-6),
        };
        (res.color, report)
    }

    /// Advect FLIP whitewater particles on GPU (or CPU fallback).
    pub fn advect_whitewater(
        &self,
        particles: &mut [WhitewaterParticle],
        gravity: Vec3,
        surface_y: f32,
        buoyancy: f32,
        drag: f32,
        dt: f32,
    ) {
        #[cfg(feature = "gpu-wgpu")]
        if let Some(wb) = &self.wgpu {
            wb.advect_whitewater(particles, gravity, surface_y, buoyancy, drag, dt);
            return;
        }

        // CPU fallback matching WHITEWATER_ADVECT_WGSL
        use crate::physics::whitewater::WhitewaterKind;
        for p in particles.iter_mut() {
            p.age += dt;
            match p.kind {
                WhitewaterKind::Spray => {
                    p.vel = p.vel + gravity * dt;
                    p.vel = p.vel * (1.0 - drag * dt).max(0.0);
                    p.pos = p.pos + p.vel * dt;
                    if p.pos.y <= surface_y {
                        p.pos.y = surface_y;
                        p.vel.y = 0.0;
                        p.kind = WhitewaterKind::Foam;
                    }
                }
                WhitewaterKind::Bubble => {
                    p.vel.y += buoyancy * dt;
                    p.vel = p.vel * (1.0 - drag * 2.0 * dt).max(0.0);
                    p.pos = p.pos + p.vel * dt;
                    if p.pos.y >= surface_y {
                        p.pos.y = surface_y;
                        p.vel.y = 0.0;
                        p.kind = WhitewaterKind::Foam;
                    }
                }
                WhitewaterKind::Foam => {
                    p.vel.y = 0.0;
                    p.vel = p.vel * (1.0 - drag * 1.5 * dt).max(0.0);
                    p.pos = p.pos + p.vel * dt;
                    p.pos.y = surface_y;
                }
            }
        }
    }
}

fn cpu_fallback_caps() -> GpuCapabilities {
    GpuCapabilities {
        available: false,
        backend: GpuBackendKind::CpuFallback,
        max_storage_buffer_bytes: 0,
        workgroup_size: [1, 1, 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::pack::{GpuRenderParams, PackedGpuScene};
    use crate::gpu::satin_backend::{SatinRootTable, SatinSceneAddresses};
    use crate::physics::whitewater::{WhitewaterKind, WhitewaterParticle};

    #[test]
    fn gpu_scene_packing_builds_valid_bvh_and_buffers() {
        let scene = Scene::startup();
        let packed = PackedGpuScene::from_scene(&scene, 640, 360);
        assert!(!packed.bvh_nodes.is_empty());
        assert_eq!(packed.tris.len(), 12); // default cube = 6 quads = 12 tris
        assert!(!packed.materials.is_empty());
        assert!(!packed.lights.is_empty());
        assert_eq!(std::mem::size_of::<pack::GpuBvhNode>(), 32);
        assert_eq!(std::mem::size_of::<pack::GpuTri>(), 96);
        assert_eq!(std::mem::size_of::<pack::GpuMaterial>(), 48);
    }

    #[test]
    fn satin_root_table_encodes_workgroups_push_constants_and_vas() {
        let addrs = SatinSceneAddresses {
            bvh_nodes: (0x0001_0000_2000, 4096),
            tris: (0x0001_0000_4000, 8192),
            materials: (0x0001_0000_8000, 512),
            lights: (0x0001_0000_9000, 256),
            camera: (0x0001_0000_A000, 80),
            accum_color: (0x0002_0000_0000, 1024 * 1024),
            gbuf_normal: (0x0002_0010_0000, 1024 * 1024),
            gbuf_albedo: (0x0002_0020_0000, 1024 * 1024),
        };
        let params = GpuRenderParams {
            width: 1920,
            height: 1080,
            sample_start: 0,
            sample_count: 64,
            max_bounces: 8,
            tri_count: 100,
            light_count: 2,
            seed: 42,
        };
        let table = SatinRootTable::encode_path_trace(&addrs, &params);
        assert_eq!(table.workgroups, [240, 135, 1]);
        assert_eq!(table.words[0], 240);
        assert_eq!(table.words[1], 135);
        assert_eq!(table.buffer_va(0), 0x0001_0000_2000);
        assert_eq!(table.buffer_size(0), 4096);
        assert_eq!(table.buffer_va(5), 0x0002_0000_0000);
        assert_eq!(table.buffer_size(5), 1024 * 1024);
    }

    #[test]
    fn gpu_renderer_renders_startup_scene_and_advects_whitewater() {
        let renderer = GpuRenderer::auto();
        let scene = Scene::startup();
        let settings = RenderSettings {
            width: 128,
            height: 72,
            samples: 8,
            denoise: true,
            ..Default::default()
        };
        let (film, report) = renderer.render_scene(&scene, &settings);
        assert_eq!(film.width, 128);
        assert_eq!(film.height, 72);
        assert!(report.total_ms > 0.0);
        // Verify non-black pixels were produced
        let bright = film
            .pixels
            .iter()
            .filter(|p| p[0] + p[1] + p[2] > 0.05)
            .count();
        assert!(bright > 100, "expected lit pixels, got {bright}");

        // Test whitewater advection
        let mut ww = vec![
            WhitewaterParticle {
                pos: Vec3::new(0.0, 1.0, 0.0),
                vel: Vec3::new(1.0, -5.0, 0.0),
                kind: WhitewaterKind::Spray,
                age: 0.0,
                max_age: 3.0,
                size: 0.05,
            },
            WhitewaterParticle {
                pos: Vec3::new(0.0, -0.5, 0.0),
                vel: Vec3::new(0.0, 2.0, 0.0),
                kind: WhitewaterKind::Bubble,
                age: 0.0,
                max_age: 3.0,
                size: 0.05,
            },
        ];
        renderer.advect_whitewater(&mut ww, Vec3::new(0.0, -9.81, 0.0), 0.0, 4.0, 0.2, 0.5);
        assert_eq!(ww[0].kind, WhitewaterKind::Foam); // Spray landed on surface_y
        assert_eq!(ww[1].kind, WhitewaterKind::Foam); // Bubble rose to surface_y
    }
}

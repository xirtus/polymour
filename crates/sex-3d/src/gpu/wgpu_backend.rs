// SPDX-License-Identifier: GPL-3.0-only
//! Real hardware GPU compute backend via `wgpu` (Metal on macOS, Vulkan on Linux, DX12 on Windows).
use super::pack::{
    GpuDenoiseParams, GpuRenderParams, GpuWhitewaterParams, GpuWhitewaterParticle, PackedGpuScene,
};
use super::shaders::{ATROUS_DENOISE_WGSL, PATH_TRACE_WGSL, WHITEWATER_ADVECT_WGSL};
use super::{GpuBackendKind, GpuCapabilities, GpuRenderReport};
use crate::math::Vec3;
use crate::physics::whitewater::WhitewaterParticle;
use crate::render::RenderSettings;
use crate::scene::{Image, Scene};
use std::time::Instant;
use wgpu::util::DeviceExt;

pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pt_pipeline: wgpu::ComputePipeline,
    denoise_pipeline: wgpu::ComputePipeline,
    ww_pipeline: wgpu::ComputePipeline,
    caps: GpuCapabilities,
}

impl WgpuBackend {
    pub fn try_new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;

        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("polymour-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let pt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("polymour-path-trace"),
            source: wgpu::ShaderSource::Wgsl(PATH_TRACE_WGSL.into()),
        });
        let pt_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("polymour-pt-pipeline"),
            layout: None,
            module: &pt_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let dn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("polymour-atrous-denoise"),
            source: wgpu::ShaderSource::Wgsl(ATROUS_DENOISE_WGSL.into()),
        });
        let denoise_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("polymour-denoise-pipeline"),
            layout: None,
            module: &dn_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let ww_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("polymour-whitewater-advect"),
            source: wgpu::ShaderSource::Wgsl(WHITEWATER_ADVECT_WGSL.into()),
        });
        let ww_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("polymour-ww-pipeline"),
            layout: None,
            module: &ww_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let backend_name = format!("{:?}", info.backend);
        let caps = GpuCapabilities {
            available: true,
            backend: GpuBackendKind::Wgpu {
                adapter_name: info.name,
                backend: backend_name,
            },
            max_storage_buffer_bytes: limits.max_storage_buffer_binding_size as u64,
            workgroup_size: [8, 8, 1],
        };

        Some(Self {
            device,
            queue,
            pt_pipeline,
            denoise_pipeline,
            ww_pipeline,
            caps,
        })
    }

    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }

    pub fn render_scene(&self, scene: &Scene, settings: &RenderSettings) -> (Image, GpuRenderReport) {
        let t_total = Instant::now();
        let w = settings.width.max(1);
        let h = settings.height.max(1);
        let samples = settings.samples.max(1);
        let max_bounces = settings.max_bounces.clamp(1, 16);

        let t_build = Instant::now();
        let packed = PackedGpuScene::from_scene(scene, w, h);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        let pix_count = (w as usize) * (h as usize);
        let vec4_bytes = (pix_count * 16) as u64;

        let bvh_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bvh_nodes"),
                contents: bytemuck::cast_slice(&packed.bvh_nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let tri_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tris"),
                contents: bytemuck::cast_slice(&packed.tris),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("materials"),
                contents: bytemuck::cast_slice(&packed.materials),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let light_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lights"),
                contents: bytemuck::cast_slice(&packed.lights),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let cam_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("camera"),
                contents: bytemuck::bytes_of(&packed.camera),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let accum_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum_a"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let accum_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum_b"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gbuf_normal = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuf_normal"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let gbuf_albedo = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuf_albedo"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<GpuRenderParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pt_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt_bg"),
            layout: &self.pt_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bvh_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tri_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: accum_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: gbuf_normal.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: gbuf_albedo.as_entire_binding() },
            ],
        });

        let wg_x = (w + 7) / 8;
        let wg_y = (h + 7) / 8;

        // Dispatch path tracing in chunks of up to 16 spp to keep GPU responsive
        let t_trace = Instant::now();
        let chunk_spp = 16u32;
        let mut done = 0u32;
        while done < samples {
            let batch = (samples - done).min(chunk_spp);
            let p = GpuRenderParams {
                width: w,
                height: h,
                sample_start: done,
                sample_count: batch,
                max_bounces,
                tri_count: packed.tris.len() as u32,
                light_count: packed.lights.len() as u32,
                seed: settings.seed.wrapping_add(done.wrapping_mul(977)),
            };
            self.queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt_enc") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pt_pipeline);
                pass.set_bind_group(0, &pt_bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(Some(enc.finish()));
            done += batch;
        }
        self.device.poll(wgpu::Maintain::Wait);
        let trace_ms = t_trace.elapsed().as_secs_f64() * 1000.0;

        // Optional 3-pass GPU A-Trous wavelet denoiser (steps 1, 2, 4)
        let t_dn = Instant::now();
        let final_buf = if settings.denoise {
            let dn_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dn_params"),
                size: std::mem::size_of::<GpuDenoiseParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg_a_to_b = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dn_ab"),
                layout: &self.denoise_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dn_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: accum_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gbuf_normal.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: gbuf_albedo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: accum_b.as_entire_binding() },
                ],
            });
            let bg_b_to_a = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dn_ba"),
                layout: &self.denoise_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dn_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: accum_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: gbuf_normal.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: gbuf_albedo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: accum_a.as_entire_binding() },
                ],
            });

            for (pass_i, step) in [1u32, 2u32, 4u32].into_iter().enumerate() {
                let dp = GpuDenoiseParams {
                    width: w,
                    height: h,
                    step_size: step,
                    _pad: 0,
                };
                self.queue.write_buffer(&dn_params_buf, 0, bytemuck::bytes_of(&dp));
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.denoise_pipeline);
                    pass.set_bind_group(0, if pass_i % 2 == 0 { &bg_a_to_b } else { &bg_b_to_a }, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                self.queue.submit(Some(enc.finish()));
            }
            self.device.poll(wgpu::Maintain::Wait);
            // 3 passes: 0 (A->B), 1 (B->A), 2 (A->B) -> final result is in accum_b
            &accum_b
        } else {
            &accum_a
        };
        let denoise_ms = t_dn.elapsed().as_secs_f64() * 1000.0;

        // Read back HDR pixels to Film
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(final_buf, 0, &readback, 0, vec4_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range();
        let pixels: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let mut film = Image::new("gpu_render", w, h);
        for (i, p) in pixels.iter().enumerate() {
            let inv = if settings.denoise { 1.0 } else { 1.0 / p[3].max(1.0) };
            film.pixels[i] = [p[0] * inv, p[1] * inv, p[2] * inv, 1.0];
        }
        drop(data);
        readback.unmap();

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let est_rays = (w as f64) * (h as f64) * (samples as f64) * (max_bounces as f64 * 0.65);
        let rays_per_sec = est_rays / (trace_ms / 1000.0).max(1e-6);

        let report = GpuRenderReport {
            width: w,
            height: h,
            samples,
            backend: self.caps.backend.clone(),
            build_ms,
            trace_ms,
            denoise_ms,
            total_ms,
            rays_per_sec,
        };
        (film, report)
    }

    pub fn advect_whitewater(
        &self,
        particles: &mut [WhitewaterParticle],
        gravity: Vec3,
        surface_y: f32,
        buoyancy: f32,
        drag: f32,
        dt: f32,
    ) {
        if particles.is_empty() {
            return;
        }
        let gpu_in: Vec<GpuWhitewaterParticle> = particles
            .iter()
            .map(|p| GpuWhitewaterParticle::from_cpu(p, buoyancy, drag))
            .collect();
        let byte_len = (gpu_in.len() * std::mem::size_of::<GpuWhitewaterParticle>()) as u64;

        let p_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ww_particles"),
                contents: bytemuck::cast_slice(&gpu_in),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let params = GpuWhitewaterParams {
            gravity: [gravity.x, gravity.y, gravity.z],
            surface_y,
            dt,
            count: particles.len() as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ww_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ww_bg"),
            layout: &self.ww_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p_buf.as_entire_binding() },
            ],
        });

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ww_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ww_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((particles.len() as u32 + 63) / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&p_buf, 0, &readback, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range();
        let out: &[GpuWhitewaterParticle] = bytemuck::cast_slice(&mapped);
        for (src, dst) in out.iter().zip(particles.iter_mut()) {
            src.write_back(dst);
        }
        drop(mapped);
        readback.unmap();
    }
}

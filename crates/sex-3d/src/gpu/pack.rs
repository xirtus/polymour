// SPDX-License-Identifier: GPL-3.0-only
//! GPU-aligned (16-byte / std430) scene packing: flattened 32-byte SAH BVH,
//! smooth-normal triangles, PBR materials, lights, and camera pose.
use crate::math::{Aabb, Vec3};
use crate::modifiers::{apply_stack_with, EvalContext};
use crate::physics::whitewater::{WhitewaterKind, WhitewaterParticle};
use crate::scene::{LightKind, ObjectData, Scene};

/// 32-byte GPU BVH node (matches WGSL `BvhNode` and Satin root-table ABI).
/// Inner nodes have `count == 0` and `first` = left child index (`first + 1` = right child).
/// Leaf nodes have `count > 0` and `first` = start index into `tris`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuBvhNode {
    pub min: [f32; 3],
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// 96-byte GPU triangle with precomputed Möller-Trumbore edges and smooth vertex normals.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuTri {
    pub v0: [f32; 3],
    pub mat_id: u32,
    pub e1: [f32; 3],
    pub _pad0: u32,
    pub e2: [f32; 3],
    pub _pad1: u32,
    pub n0: [f32; 3],
    pub _pad2: u32,
    pub n1: [f32; 3],
    pub _pad3: u32,
    pub n2: [f32; 3],
    pub _pad4: u32,
}

/// 48-byte GPU Principled PBR material.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuMaterial {
    /// RGB base color + metallic in `.w`.
    pub base_color_metallic: [f32; 4],
    /// roughness, transmission, ior, emission_strength.
    pub rough_trans_ior_emstr: [f32; 4],
    /// Linear emission RGB + pad.
    pub emission: [f32; 4],
}

/// 48-byte GPU analytic light (Point / Sun / Spot / Area).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuLight {
    /// Position (for Point/Area/Spot) or direction-to-light (for Sun), `.w` = kind (0=Point, 1=Sun).
    pub pos_kind: [f32; 4],
    /// Linear RGB color * power, `.w` = radius.
    pub color_radius: [f32; 4],
    /// Direction for Spot/Area/Sun, `.w` = cos_spot_angle.
    pub dir_spot: [f32; 4],
}

/// 80-byte GPU camera & world sky uniform.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuCamera {
    pub origin: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub forward: [f32; 4],
    /// World sky RGB + tan_half_fov_y in `.w`.
    pub sky_fov: [f32; 4],
}

/// 32-byte dispatch parameters uniform.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuRenderParams {
    pub width: u32,
    pub height: u32,
    pub sample_start: u32,
    pub sample_count: u32,
    pub max_bounces: u32,
    pub tri_count: u32,
    pub light_count: u32,
    pub seed: u32,
}

/// 16-byte A-Trous denoiser pass parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuDenoiseParams {
    pub width: u32,
    pub height: u32,
    pub step_size: u32,
    pub _pad: u32,
}

/// 32-byte GPU whitewater particle for compute advection.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuWhitewaterParticle {
    /// xyz = position, w = age
    pub pos_age: [f32; 4],
    /// xyz = velocity, w = max_age
    pub vel_max_age: [f32; 4],
    /// x = kind (0=Foam, 1=Bubble, 2=Spray), y = size, z = buoyancy, w = drag
    pub meta: [f32; 4],
}

/// 32-byte whitewater step uniform.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuWhitewaterParams {
    pub gravity: [f32; 3],
    pub surface_y: f32,
    pub dt: f32,
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl GpuWhitewaterParticle {
    pub fn from_cpu(p: &WhitewaterParticle, buoyancy: f32, drag: f32) -> Self {
        let k = match p.kind {
            WhitewaterKind::Foam => 0.0,
            WhitewaterKind::Bubble => 1.0,
            WhitewaterKind::Spray => 2.0,
        };
        Self {
            pos_age: [p.pos.x, p.pos.y, p.pos.z, p.age],
            vel_max_age: [p.vel.x, p.vel.y, p.vel.z, p.max_age],
            meta: [k, p.size, buoyancy, drag],
        }
    }

    pub fn write_back(&self, dst: &mut WhitewaterParticle) {
        dst.pos = Vec3::new(self.pos_age[0], self.pos_age[1], self.pos_age[2]);
        dst.age = self.pos_age[3];
        dst.vel = Vec3::new(self.vel_max_age[0], self.vel_max_age[1], self.vel_max_age[2]);
        dst.max_age = self.vel_max_age[3];
        dst.kind = match self.meta[0].round() as i32 {
            0 => WhitewaterKind::Foam,
            1 => WhitewaterKind::Bubble,
            _ => WhitewaterKind::Spray,
        };
        dst.size = self.meta[1];
    }
}

/// Complete GPU-ready snapshot of a `Scene`.
#[derive(Clone, Debug)]
pub struct PackedGpuScene {
    pub bvh_nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuTri>,
    pub materials: Vec<GpuMaterial>,
    pub lights: Vec<GpuLight>,
    pub camera: GpuCamera,
}

impl PackedGpuScene {
    pub fn from_scene(scene: &Scene, width: u32, height: u32) -> Self {
        // 1. Pack materials (index 0 is default grey if scene has none)
        let mut materials: Vec<GpuMaterial> = scene
            .materials
            .iter()
            .map(|m| GpuMaterial {
                base_color_metallic: [m.base_color[0], m.base_color[1], m.base_color[2], m.metallic],
                rough_trans_ior_emstr: [
                    m.roughness.clamp(0.02, 1.0),
                    m.transmission.clamp(0.0, 1.0),
                    m.ior.max(1.0),
                    m.emission_strength.max(0.0),
                ],
                emission: [m.emission.x, m.emission.y, m.emission.z, 0.0],
            })
            .collect();
        if materials.is_empty() {
            materials.push(GpuMaterial {
                base_color_metallic: [0.75, 0.75, 0.75, 0.0],
                rough_trans_ior_emstr: [0.5, 0.0, 1.45, 0.0],
                emission: [0.0; 4],
            });
        }
        let default_mat_idx = (materials.len() - 1) as u32;

        // 2. Pack visible meshes & lights
        let mut raw_tris = Vec::new();
        let mut lights = Vec::new();
        let eval_ctx = EvalContext {
            scene: Some(scene),
            ..Default::default()
        };

        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible {
                continue;
            }
            let world = scene.world_matrix(obj_idx);
            match &obj.data {
                ObjectData::Mesh(mid) => {
                    let Some(base_mesh) = scene.meshes.get(*mid) else {
                        continue;
                    };
                    let eval_mesh = if obj.modifiers.is_empty() {
                        base_mesh.clone()
                    } else {
                        apply_stack_with(base_mesh, &obj.modifiers, &eval_ctx)
                    };
                    let vnorms = eval_mesh.vertex_normals();
                    for face in &eval_mesh.faces {
                        if face.verts.len() < 3 {
                            continue;
                        }
                        let slot = face.material as usize;
                        let mat_id = obj
                            .materials
                            .get(slot)
                            .copied()
                            .filter(|&m| m < materials.len())
                            .map(|m| m as u32)
                            .unwrap_or(default_mat_idx);

                        let i0 = face.verts[0] as usize;
                        for k in 1..face.verts.len() - 1 {
                            let i1 = face.verts[k] as usize;
                            let i2 = face.verts[k + 1] as usize;
                            let p0 = world.transform_point(eval_mesh.positions[i0]);
                            let p1 = world.transform_point(eval_mesh.positions[i1]);
                            let p2 = world.transform_point(eval_mesh.positions[i2]);
                            let e1 = p1 - p0;
                            let e2 = p2 - p0;
                            let gnorm = e1.cross(e2);
                            if gnorm.dot(gnorm) < 1e-16 {
                                continue;
                            }
                            let gnorm = gnorm.normalize();
                            let (n0, n1, n2) = if face.smooth {
                                (
                                    world.transform_vector(vnorms[i0]).normalize(),
                                    world.transform_vector(vnorms[i1]).normalize(),
                                    world.transform_vector(vnorms[i2]).normalize(),
                                )
                            } else {
                                (gnorm, gnorm, gnorm)
                            };
                            raw_tris.push(GpuTri {
                                v0: [p0.x, p0.y, p0.z],
                                mat_id,
                                e1: [e1.x, e1.y, e1.z],
                                _pad0: 0,
                                e2: [e2.x, e2.y, e2.z],
                                _pad1: 0,
                                n0: [n0.x, n0.y, n0.z],
                                _pad2: 0,
                                n1: [n1.x, n1.y, n1.z],
                                _pad3: 0,
                                n2: [n2.x, n2.y, n2.z],
                                _pad4: 0,
                            });
                        }
                    }
                }
                ObjectData::Light(l) => {
                    let pos = world.transform_point(Vec3::ZERO);
                    let dir = world.transform_vector(-Vec3::Z).normalize();
                    let kind = match l.kind {
                        LightKind::Sun => 1.0,
                        _ => 0.0,
                    };
                    let power_scale = match l.kind {
                        LightKind::Sun => l.power,
                        _ => l.power / (4.0 * core::f32::consts::PI),
                    };
                    lights.push(GpuLight {
                        pos_kind: [pos.x, pos.y, pos.z, kind],
                        color_radius: [
                            l.color.x * power_scale,
                            l.color.y * power_scale,
                            l.color.z * power_scale,
                            l.radius.max(0.05),
                        ],
                        dir_spot: [-dir.x, -dir.y, -dir.z, -1.0],
                    });
                }
                _ => {}
            }
        }

        // Ensure at least one dummy light / tri so GPU storage buffers are never zero-sized
        if lights.is_empty() {
            lights.push(GpuLight {
                pos_kind: [4.0, -4.0, 6.0, 0.0],
                color_radius: [80.0, 80.0, 80.0, 0.5],
                dir_spot: [0.0, 0.0, 1.0, -1.0],
            });
        }

        // 3. Build 16-bin SAH BVH over raw_tris
        let (bvh_nodes, tris) = build_gpu_bvh(raw_tris);

        // 4. Pack active camera
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let cam_obj = scene.active_camera.filter(|&i| i < scene.objects.len());
        let (origin, right, up, forward, tan_half_fov_y) = if let Some(idx) = cam_obj {
            let m = scene.world_matrix(idx);
            let orig = m.transform_point(Vec3::ZERO);
            let r = m.transform_vector(Vec3::X).normalize();
            let u = m.transform_vector(Vec3::Y).normalize();
            let f = m.transform_vector(-Vec3::Z).normalize();
            let fov = if let ObjectData::Camera(c) = &scene.objects[idx].data {
                (c.fov_y.clamp(0.1, 2.8) * 0.5).tan()
            } else {
                0.36
            };
            (orig, r, u, f, fov)
        } else {
            let orig = Vec3::new(7.35, -6.92, 4.95);
            let f = (Vec3::ZERO - orig).normalize();
            let r = f.cross(Vec3::Z).normalize();
            let u = r.cross(f).normalize();
            (orig, r, u, f, 0.36)
        };

        let camera = GpuCamera {
            origin: [origin.x, origin.y, origin.z, aspect],
            right: [right.x, right.y, right.z, 0.0],
            up: [up.x, up.y, up.z, 0.0],
            forward: [forward.x, forward.y, forward.z, 0.0],
            sky_fov: [
                scene.world.color.x,
                scene.world.color.y,
                scene.world.color.z,
                tan_half_fov_y,
            ],
        };

        Self {
            bvh_nodes,
            tris,
            materials,
            lights,
            camera,
        }
    }
}

fn tri_bounds(t: &GpuTri) -> Aabb {
    let v0 = Vec3::new(t.v0[0], t.v0[1], t.v0[2]);
    let v1 = v0 + Vec3::new(t.e1[0], t.e1[1], t.e1[2]);
    let v2 = v0 + Vec3::new(t.e2[0], t.e2[1], t.e2[2]);
    let mut b = Aabb::EMPTY;
    b.grow(v0);
    b.grow(v1);
    b.grow(v2);
    b
}

fn grow_aabb(a: &mut Aabb, b: Aabb) {
    if b.min.x <= b.max.x {
        a.grow(b.min);
        a.grow(b.max);
    }
}

fn aabb_area(b: Aabb) -> f32 {
    let d = b.max - b.min;
    if d.x < 0.0 || d.y < 0.0 || d.z < 0.0 {
        return 0.0;
    }
    2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
}

fn build_gpu_bvh(mut tris: Vec<GpuTri>) -> (Vec<GpuBvhNode>, Vec<GpuTri>) {
    if tris.is_empty() {
        return (
            vec![GpuBvhNode {
                min: [0.0; 3],
                first: 0,
                max: [0.0; 3],
                count: 0,
            }],
            vec![GpuTri::default()],
        );
    }

    let n = tris.len();
    let mut order: Vec<usize> = (0..n).collect();
    let bounds: Vec<Aabb> = tris.iter().map(tri_bounds).collect();
    let centroids: Vec<Vec3> = bounds.iter().map(|b| b.center()).collect();

    let mut nodes = Vec::with_capacity(2 * n);
    nodes.push(GpuBvhNode::default());

    fn build_node(
        node_idx: usize,
        start: usize,
        end: usize,
        order: &mut [usize],
        bounds: &[Aabb],
        centroids: &[Vec3],
        nodes: &mut Vec<GpuBvhNode>,
    ) {
        let mut node_bb = Aabb::EMPTY;
        let mut cent_bb = Aabb::EMPTY;
        for &idx in &order[start..end] {
            grow_aabb(&mut node_bb, bounds[idx]);
            cent_bb.grow(centroids[idx]);
        }
        let count = end - start;
        nodes[node_idx].min = [node_bb.min.x, node_bb.min.y, node_bb.min.z];
        nodes[node_idx].max = [node_bb.max.x, node_bb.max.y, node_bb.max.z];

        if count <= 4 {
            nodes[node_idx].first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        const BINS: usize = 16;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split = 0usize;

        let extent = cent_bb.max - cent_bb.min;
        for axis in 0..3 {
            let ext = match axis {
                0 => extent.x,
                1 => extent.y,
                _ => extent.z,
            };
            if ext < 1e-6 {
                continue;
            }
            let cmin = match axis {
                0 => cent_bb.min.x,
                1 => cent_bb.min.y,
                _ => cent_bb.min.z,
            };
            let mut bin_bb = [Aabb::EMPTY; BINS];
            let mut bin_cnt = [0u32; BINS];
            let scale = BINS as f32 / ext;
            for &idx in &order[start..end] {
                let c = match axis {
                    0 => centroids[idx].x,
                    1 => centroids[idx].y,
                    _ => centroids[idx].z,
                };
                let b = (((c - cmin) * scale) as usize).min(BINS - 1);
                bin_cnt[b] += 1;
                grow_aabb(&mut bin_bb[b], bounds[idx]);
            }

            let mut left_area = [0.0f32; BINS - 1];
            let mut left_cnt = [0u32; BINS - 1];
            let mut cur_bb = Aabb::EMPTY;
            let mut cur_c = 0u32;
            for i in 0..BINS - 1 {
                grow_aabb(&mut cur_bb, bin_bb[i]);
                cur_c += bin_cnt[i];
                left_area[i] = aabb_area(cur_bb);
                left_cnt[i] = cur_c;
            }
            cur_bb = Aabb::EMPTY;
            cur_c = 0;
            for i in (1..BINS).rev() {
                grow_aabb(&mut cur_bb, bin_bb[i]);
                cur_c += bin_cnt[i];
                let cost = left_cnt[i - 1] as f32 * left_area[i - 1] + cur_c as f32 * aabb_area(cur_bb);
                if cost > 0.0 && cost < best_cost && left_cnt[i - 1] > 0 && cur_c > 0 {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = i;
                }
            }
        }

        let mid = if best_cost.is_finite() {
            let cmin = match best_axis {
                0 => cent_bb.min.x,
                1 => cent_bb.min.y,
                _ => cent_bb.min.z,
            };
            let ext = match best_axis {
                0 => extent.x,
                1 => extent.y,
                _ => extent.z,
            };
            let split_pos = cmin + (best_split as f32 / BINS as f32) * ext;
            let mut i = start;
            let mut j = end;
            while i < j {
                let c = match best_axis {
                    0 => centroids[order[i]].x,
                    1 => centroids[order[i]].y,
                    _ => centroids[order[i]].z,
                };
                if c < split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    order.swap(i, j);
                }
            }
            if i == start || i == end {
                (start + end) / 2
            } else {
                i
            }
        } else {
            (start + end) / 2
        };

        let left_idx = nodes.len();
        nodes.push(GpuBvhNode::default());
        nodes.push(GpuBvhNode::default());
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        build_node(left_idx, start, mid, order, bounds, centroids, nodes);
        build_node(left_idx + 1, mid, end, order, bounds, centroids, nodes);
    }

    build_node(0, 0, n, &mut order, &bounds, &centroids, &mut nodes);
    let ordered_tris: Vec<GpuTri> = order.into_iter().map(|i| tris[i]).collect();
    tris.clear();
    (nodes, ordered_tris)
}

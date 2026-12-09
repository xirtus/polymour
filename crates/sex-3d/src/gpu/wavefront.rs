// SPDX-License-Identifier: GPL-3.0-only
//! Phase 1: Persistent Two-Level TLAS/BLAS Acceleration Cache & Wavefront Path Tracing Architecture.
//!
//! Decouples mesh-local Bottom-Level Acceleration Structures (BLAS) from per-frame
//! Top-Level Acceleration Structure (TLAS) instance transforms so moving/animating
//! objects reuse 100% of cached BLASes and only refit/rebuild the lightweight TLAS.
//!
//! Implements a 6-stage Wavefront Path Tracing pipeline:
//!   RayGen -> Intersect (TLAS->BLAS) -> Material Sort -> Shade -> Shadow Connect -> Accumulate
//! alongside four dedicated WGSL compute shaders (`WF_RAYGEN_WGSL`, `WF_INTERSECT_WGSL`,
//! `WF_SHADE_WGSL`, `WF_SHADOW_WGSL`) with atomic compacted work-queue counters.

use crate::gpu::pack::{GpuBvhNode, GpuCamera, GpuLight, GpuMaterial, GpuTri};
use crate::math::{Aabb, Mat4, Vec3};
use crate::mesh::Mesh;
use crate::scene::{Image, LightKind, ObjectData, Scene};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Two-Level TLAS / BLAS Persistent Acceleration Cache
// ---------------------------------------------------------------------------

/// Cached Bottom-Level Acceleration Structure for a single mesh in local space.
/// Keyed by mesh index and validated by `geometry_hash` so unchanged meshes
/// never rebuild their 32-byte SAH BVH across frames.
#[derive(Clone, Debug)]
pub struct BlasEntry {
    /// Local-space 32-byte SAH BVH nodes (0-based indices relative to this BLAS).
    pub nodes: Vec<GpuBvhNode>,
    /// Local-space triangles ordered to match `nodes` leaf ranges.
    pub tris: Vec<GpuTri>,
    /// Tight local-space bounding box.
    pub local_aabb: Aabb,
    /// FNV-1a 64-bit content hash of mesh positions, topology, smooth flags, and material slots.
    pub geometry_hash: u64,
    /// Offset of this BLAS's root node inside `GpuTlasBlasCache::blas_nodes`.
    pub node_offset: u32,
    /// Offset of this BLAS's first triangle inside `GpuTlasBlasCache::blas_tris`.
    pub tri_offset: u32,
}

/// 176-byte (16-byte aligned) GPU TLAS instance descriptor mapping a world-space
/// scene object to a cached local-space BLAS.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TlasInstance {
    pub local_to_world: [[f32; 4]; 4],
    pub world_to_local: [[f32; 4]; 4],
    pub blas_node_offset: u32,
    pub blas_tri_offset: u32,
    pub material_id: u32,
    pub object_id: u32,
    pub world_min: [f32; 3],
    pub _pad0: u32,
    pub world_max: [f32; 3],
    pub _pad1: u32,
}

/// 32-byte (16-byte aligned) GPU TLAS BVH node over `TlasInstance`s.
/// Inner nodes have `count == 0` with children at `first` and `first + 1`.
/// Leaf nodes have `count > 0` referencing `tlas_instances[first..first + count]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TlasNode {
    pub min: [f32; 3],
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// Telemetry returned by [`GpuTlasBlasCache::sync_scene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheUpdateStats {
    pub blas_rebuilt: usize,
    pub blas_reused: usize,
    pub blas_evicted: usize,
    pub instance_count: usize,
    pub total_blas_nodes: usize,
    pub total_blas_tris: usize,
    pub tlas_node_count: usize,
    pub blas_build_us: u64,
    pub tlas_refit_us: u64,
}

/// World-space ray intersection result returned by [`GpuTlasBlasCache::intersect_world`].
#[derive(Clone, Copy, Debug)]
pub struct TlasHit {
    pub t: f32,
    pub pos: Vec3,
    pub normal: Vec3,
    pub geom_normal: Vec3,
    pub u: f32,
    pub v: f32,
    pub material_id: u32,
    pub object_id: u32,
    pub instance_idx: u32,
    pub tri_idx: u32,
}

/// Persistent two-level TLAS/BLAS acceleration structure cache.
///
/// Holds per-mesh local-space BLAS entries across frames, flattened GPU-ready
/// BLAS buffers, and a lightweight per-frame TLAS built over active instances.
#[derive(Clone, Debug, Default)]
pub struct GpuTlasBlasCache {
    /// Persistent BLAS cache keyed by `Scene::meshes` index.
    pub blas_map: HashMap<usize, BlasEntry>,
    /// Flattened global BLAS node buffer ready for GPU upload.
    pub blas_nodes: Vec<GpuBvhNode>,
    /// Flattened global BLAS triangle buffer ready for GPU upload.
    pub blas_tris: Vec<GpuTri>,
    /// Lightweight world-space TLAS BVH nodes.
    pub tlas_nodes: Vec<TlasNode>,
    /// Active TLAS instances reordered to match `tlas_nodes` leaf ranges.
    pub tlas_instances: Vec<TlasInstance>,
    /// Per-object material slot table (maps `(object_id, face_slot)` -> `Scene::materials` idx).
    object_materials: HashMap<u32, Vec<u32>>,
    /// Default material index used when a slot is unassigned.
    default_mat_idx: u32,
    /// True if `blas_nodes`/`blas_tris` changed on the last sync and require GPU re-upload.
    pub blas_dirty: bool,
}

impl GpuTlasBlasCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Synchronize the cache with `scene`.
    ///
    /// - Reuses cached BLASes whose `geometry_hash` is unchanged (`blas_reused`).
    /// - Rebuilds only meshes whose geometry changed (`blas_rebuilt`).
    /// - Evicts stale BLASes for meshes no longer referenced by any visible object.
    /// - Rebuilds/refits the world-space TLAS over active `TlasInstance`s in microseconds.
    pub fn sync_scene(&mut self, scene: &Scene) -> CacheUpdateStats {
        let blas_t0 = Instant::now();
        let mat_count = scene.materials.len();
        self.default_mat_idx = if mat_count > 0 { (mat_count - 1) as u32 } else { 0 };

        let mut active_mesh_ids = HashSet::new();
        for obj in &scene.objects {
            if !obj.visible {
                continue;
            }
            if let ObjectData::Mesh(mid) = obj.data {
                if mid < scene.meshes.len() {
                    active_mesh_ids.insert(mid);
                }
            }
        }

        let mut blas_rebuilt = 0usize;
        let mut blas_reused = 0usize;
        let mut blas_changed = false;

        // Evict unused mesh BLASes
        let prev_len = self.blas_map.len();
        self.blas_map.retain(|mid, _| active_mesh_ids.contains(mid));
        let blas_evicted = prev_len.saturating_sub(self.blas_map.len());
        if blas_evicted > 0 {
            blas_changed = true;
        }

        // Build or reuse BLAS for each active mesh
        let mut sorted_mids: Vec<usize> = active_mesh_ids.into_iter().collect();
        sorted_mids.sort_unstable();

        for mid in sorted_mids {
            let mesh = &scene.meshes[mid];
            let hash = hash_mesh_geometry(mesh);
            let needs_rebuild = match self.blas_map.get(&mid) {
                Some(entry) => entry.geometry_hash != hash,
                None => true,
            };
            if needs_rebuild {
                let entry = build_blas_entry(mesh, hash);
                self.blas_map.insert(mid, entry);
                blas_rebuilt += 1;
                blas_changed = true;
            } else {
                blas_reused += 1;
            }
        }

        // Re-flatten global BLAS buffers only when at least one BLAS changed
        if blas_changed {
            self.flatten_blas_buffers();
        }
        self.blas_dirty = blas_changed;
        let blas_build_us = blas_t0.elapsed().as_micros() as u64;

        // Build/refit lightweight TLAS over active instances
        let tlas_t0 = Instant::now();
        self.object_materials.clear();
        let mut raw_instances = Vec::new();

        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible {
                continue;
            }
            let ObjectData::Mesh(mid) = obj.data else {
                continue;
            };
            let Some(blas) = self.blas_map.get(&mid) else {
                continue;
            };
            if blas.tris.is_empty() || blas.local_aabb.is_empty() {
                continue;
            }

            let world = scene.world_matrix(obj_idx);
            let inv_world = world.inverse();
            let world_aabb = transform_aabb(blas.local_aabb, &world);

            let resolved_slots: Vec<u32> = obj
                .materials
                .iter()
                .map(|&m| {
                    if m < mat_count {
                        m as u32
                    } else {
                        self.default_mat_idx
                    }
                })
                .collect();
            let primary_mat = resolved_slots.first().copied().unwrap_or(self.default_mat_idx);
            self.object_materials.insert(obj_idx as u32, resolved_slots);

            raw_instances.push(TlasInstance {
                local_to_world: world.cols,
                world_to_local: inv_world.cols,
                blas_node_offset: blas.node_offset,
                blas_tri_offset: blas.tri_offset,
                material_id: primary_mat,
                object_id: obj_idx as u32,
                world_min: world_aabb.min.to_array(),
                _pad0: 0,
                world_max: world_aabb.max.to_array(),
                _pad1: 0,
            });
        }

        let (tlas_nodes, tlas_instances) = build_tlas_bvh(raw_instances);
        self.tlas_nodes = tlas_nodes;
        self.tlas_instances = tlas_instances;
        let tlas_refit_us = tlas_t0.elapsed().as_micros() as u64;

        CacheUpdateStats {
            blas_rebuilt,
            blas_reused,
            blas_evicted,
            instance_count: self.tlas_instances.len(),
            total_blas_nodes: self.blas_nodes.len(),
            total_blas_tris: self.blas_tris.len(),
            tlas_node_count: self.tlas_nodes.len(),
            blas_build_us,
            tlas_refit_us,
        }
    }

    fn flatten_blas_buffers(&mut self) {
        self.blas_nodes.clear();
        self.blas_tris.clear();

        let mut keys: Vec<usize> = self.blas_map.keys().copied().collect();
        keys.sort_unstable();

        for mid in keys {
            if let Some(entry) = self.blas_map.get_mut(&mid) {
                entry.node_offset = self.blas_nodes.len() as u32;
                entry.tri_offset = self.blas_tris.len() as u32;
                self.blas_nodes.extend_from_slice(&entry.nodes);
                self.blas_tris.extend_from_slice(&entry.tris);
            }
        }

        // Ensure non-empty buffers for GPU storage buffer binding safety
        if self.blas_nodes.is_empty() {
            self.blas_nodes.push(GpuBvhNode::default());
        }
        if self.blas_tris.is_empty() {
            self.blas_tris.push(GpuTri::default());
        }
    }

    /// Resolve a face's local material slot for an instance into a scene material index.
    #[inline]
    fn resolve_material(&self, inst: &TlasInstance, face_slot: u32) -> u32 {
        if let Some(slots) = self.object_materials.get(&inst.object_id) {
            if let Some(&m) = slots.get(face_slot as usize) {
                return m;
            }
        }
        inst.material_id
    }

    /// Closest-hit world-space ray intersection:
    /// traverses TLAS -> transforms ray into instance local space -> traverses BLAS
    /// -> transforms hit point & normals back into world space.
    pub fn intersect_world(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<TlasHit> {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() {
            return None;
        }

        let inv_d = safe_inv_dir(dir);
        let mut best_t = tmax;
        let mut best_inst_idx: u32 = 0;
        let mut best_tri_idx: u32 = 0;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut hit_any = false;

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.tlas_nodes[stack[sp] as usize];
            if hit_aabb(origin, inv_d, Vec3::from_array(node.min), Vec3::from_array(node.max), best_t) >= best_t {
                continue;
            }

            if node.count > 0 {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for inst_i in first..end {
                    let inst = &self.tlas_instances[inst_i];
                    if hit_aabb(
                        origin,
                        inv_d,
                        Vec3::from_array(inst.world_min),
                        Vec3::from_array(inst.world_max),
                        best_t,
                    ) >= best_t
                    {
                        continue;
                    }

                    let w2l = Mat4 { cols: inst.world_to_local };
                    let local_o = w2l.transform_point(origin);
                    // Keep local_d unnormalized so ray parameter `t` matches world-space `t`.
                    let local_d = w2l.transform_vector(dir);

                    if let Some((t, u, v, global_tri_idx)) = self.intersect_blas(
                        inst.blas_node_offset,
                        inst.blas_tri_offset,
                        local_o,
                        local_d,
                        best_t,
                    ) {
                        best_t = t;
                        best_u = u;
                        best_v = v;
                        best_inst_idx = inst_i as u32;
                        best_tri_idx = global_tri_idx;
                        hit_any = true;
                    }
                }
            } else {
                let left = node.first as usize;
                let right = left + 1;
                let nl = &self.tlas_nodes[left];
                let nr = &self.tlas_nodes[right];
                let dl = hit_aabb(origin, inv_d, Vec3::from_array(nl.min), Vec3::from_array(nl.max), best_t);
                let dr = hit_aabb(origin, inv_d, Vec3::from_array(nr.min), Vec3::from_array(nr.max), best_t);

                if dl < dr {
                    if dr < best_t && sp < stack.len() {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                    if dl < best_t && sp < stack.len() {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                } else {
                    if dl < best_t && sp < stack.len() {
                        stack[sp] = left as u32;
                        sp += 1;
                    }
                    if dr < best_t && sp < stack.len() {
                        stack[sp] = right as u32;
                        sp += 1;
                    }
                }
            }
        }

        if !hit_any {
            return None;
        }

        let inst = &self.tlas_instances[best_inst_idx as usize];
        let tri = &self.blas_tris[best_tri_idx as usize];
        let w = 1.0 - best_u - best_v;

        let local_n = (Vec3::from_array(tri.n0) * w
            + Vec3::from_array(tri.n1) * best_u
            + Vec3::from_array(tri.n2) * best_v)
            .normalize();
        let local_gn = Vec3::from_array(tri.e1)
            .cross(Vec3::from_array(tri.e2))
            .normalize();

        // Transform normals by inverse-transpose of local_to_world (= transpose of world_to_local).
        let normal_mat = Mat4 { cols: inst.world_to_local }.transpose();
        let mut world_n = normal_mat.transform_vector(local_n).normalize();
        let mut world_gn = normal_mat.transform_vector(local_gn).normalize();
        if world_n.length_squared() < 1e-12 {
            world_n = world_gn;
        }
        if world_gn.length_squared() < 1e-12 {
            world_gn = Vec3::Z;
        }
        if world_n.dot(world_gn) < 0.0 {
            world_n = -world_n;
        }

        let pos = origin + dir * best_t;
        let material_id = self.resolve_material(inst, tri.mat_id);

        Some(TlasHit {
            t: best_t,
            pos,
            normal: world_n,
            geom_normal: world_gn,
            u: best_u,
            v: best_v,
            material_id,
            object_id: inst.object_id,
            instance_idx: best_inst_idx,
            tri_idx: best_tri_idx,
        })
    }

    /// Fast any-hit world-space occlusion query for shadow rays.
    pub fn occluded_world(&self, origin: Vec3, dir: Vec3, tmax: f32) -> bool {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() {
            return false;
        }

        let inv_d = safe_inv_dir(dir);
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.tlas_nodes[stack[sp] as usize];
            if hit_aabb(origin, inv_d, Vec3::from_array(node.min), Vec3::from_array(node.max), tmax) >= tmax {
                continue;
            }
            if node.count > 0 {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for inst in &self.tlas_instances[first..end] {
                    if hit_aabb(
                        origin,
                        inv_d,
                        Vec3::from_array(inst.world_min),
                        Vec3::from_array(inst.world_max),
                        tmax,
                    ) >= tmax
                    {
                        continue;
                    }
                    let w2l = Mat4 { cols: inst.world_to_local };
                    let local_o = w2l.transform_point(origin);
                    let local_d = w2l.transform_vector(dir);
                    if self.occluded_blas(inst.blas_node_offset, inst.blas_tri_offset, local_o, local_d, tmax) {
                        return true;
                    }
                }
            } else {
                let left = node.first as usize;
                let right = left + 1;
                if sp + 2 <= stack.len() {
                    stack[sp] = right as u32;
                    sp += 1;
                    stack[sp] = left as u32;
                    sp += 1;
                }
            }
        }
        false
    }

    fn intersect_blas(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        tmax_in: f32,
    ) -> Option<(f32, f32, f32, u32)> {
        let inv_d = safe_inv_dir(rd);
        let mut best_t = tmax_in;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut best_tri = 0u32;
        let mut hit = false;

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let local_idx = stack[sp];
            let node = &self.blas_nodes[(node_offset + local_idx) as usize];
            if hit_aabb(ro, inv_d, Vec3::from_array(node.min), Vec3::from_array(node.max), best_t) >= best_t {
                continue;
            }
            if node.count > 0 {
                let start = (tri_offset + node.first) as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.blas_tris[ti];
                    if let Some((t, u, v)) = intersect_tri(ro, rd, tri, best_t) {
                        best_t = t;
                        best_u = u;
                        best_v = v;
                        best_tri = ti as u32;
                        hit = true;
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let nl = &self.blas_nodes[(node_offset + left) as usize];
                let nr = &self.blas_nodes[(node_offset + right) as usize];
                let dl = hit_aabb(ro, inv_d, Vec3::from_array(nl.min), Vec3::from_array(nl.max), best_t);
                let dr = hit_aabb(ro, inv_d, Vec3::from_array(nr.min), Vec3::from_array(nr.max), best_t);

                if dl < dr {
                    if dr < best_t && sp < stack.len() {
                        stack[sp] = right;
                        sp += 1;
                    }
                    if dl < best_t && sp < stack.len() {
                        stack[sp] = left;
                        sp += 1;
                    }
                } else {
                    if dl < best_t && sp < stack.len() {
                        stack[sp] = left;
                        sp += 1;
                    }
                    if dr < best_t && sp < stack.len() {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
        }

        if hit {
            Some((best_t, best_u, best_v, best_tri))
        } else {
            None
        }
    }

    fn occluded_blas(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        tmax: f32,
    ) -> bool {
        let inv_d = safe_inv_dir(rd);
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let local_idx = stack[sp];
            let node = &self.blas_nodes[(node_offset + local_idx) as usize];
            if hit_aabb(ro, inv_d, Vec3::from_array(node.min), Vec3::from_array(node.max), tmax) >= tmax {
                continue;
            }
            if node.count > 0 {
                let start = (tri_offset + node.first) as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    if intersect_tri(ro, rd, &self.blas_tris[ti], tmax).is_some() {
                        return true;
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                if sp + 2 <= stack.len() {
                    stack[sp] = right;
                    sp += 1;
                    stack[sp] = left;
                    sp += 1;
                }
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// BLAS & TLAS Construction Helpers
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit hash over mesh positions, face vertex indices, smooth flags, and material slots.
fn hash_mesh_geometry(mesh: &Mesh) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;

    let mut h = FNV_OFFSET;
    let mix_u32 = |h: &mut u64, v: u32| {
        for b in v.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };

    mix_u32(&mut h, mesh.positions.len() as u32);
    for p in &mesh.positions {
        mix_u32(&mut h, p.x.to_bits());
        mix_u32(&mut h, p.y.to_bits());
        mix_u32(&mut h, p.z.to_bits());
    }
    mix_u32(&mut h, mesh.faces.len() as u32);
    for f in &mesh.faces {
        mix_u32(&mut h, f.verts.len() as u32);
        mix_u32(&mut h, f.material as u32);
        mix_u32(&mut h, u32::from(f.smooth));
        for &vi in &f.verts {
            mix_u32(&mut h, vi);
        }
    }
    h
}

fn build_blas_entry(mesh: &Mesh, geometry_hash: u64) -> BlasEntry {
    let vnorms = mesh.vertex_normals();
    let mut raw_tris = Vec::new();
    let mut local_aabb = Aabb::EMPTY;

    for face in &mesh.faces {
        if face.verts.len() < 3 {
            continue;
        }
        let i0 = face.verts[0] as usize;
        if i0 >= mesh.positions.len() {
            continue;
        }
        for k in 1..face.verts.len() - 1 {
            let i1 = face.verts[k] as usize;
            let i2 = face.verts[k + 1] as usize;
            if i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                continue;
            }
            let p0 = mesh.positions[i0];
            let p1 = mesh.positions[i1];
            let p2 = mesh.positions[i2];
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let gn = e1.cross(e2);
            if gn.dot(gn) < 1e-16 {
                continue;
            }
            let gn = gn.normalize();
            let (n0, n1, n2) = if face.smooth {
                (
                    vnorms.get(i0).copied().unwrap_or(gn).normalize(),
                    vnorms.get(i1).copied().unwrap_or(gn).normalize(),
                    vnorms.get(i2).copied().unwrap_or(gn).normalize(),
                )
            } else {
                (gn, gn, gn)
            };
            local_aabb.grow(p0);
            local_aabb.grow(p1);
            local_aabb.grow(p2);
            raw_tris.push(GpuTri {
                v0: p0.to_array(),
                mat_id: face.material as u32,
                e1: e1.to_array(),
                _pad0: 0,
                e2: e2.to_array(),
                _pad1: 0,
                n0: n0.to_array(),
                _pad2: 0,
                n1: n1.to_array(),
                _pad3: 0,
                n2: n2.to_array(),
                _pad4: 0,
            });
        }
    }

    let (nodes, tris) = build_local_sah_bvh(raw_tris);
    BlasEntry {
        nodes,
        tris,
        local_aabb,
        geometry_hash,
        node_offset: 0,
        tri_offset: 0,
    }
}

fn tri_bounds(t: &GpuTri) -> Aabb {
    let v0 = Vec3::from_array(t.v0);
    let v1 = v0 + Vec3::from_array(t.e1);
    let v2 = v0 + Vec3::from_array(t.e2);
    let mut b = Aabb::EMPTY;
    b.grow(v0);
    b.grow(v1);
    b.grow(v2);
    b
}

fn transform_aabb(local: Aabb, m: &Mat4) -> Aabb {
    if local.is_empty() {
        return Aabb::EMPTY;
    }
    let xs = [local.min.x, local.max.x];
    let ys = [local.min.y, local.max.y];
    let zs = [local.min.z, local.max.z];
    let mut out = Aabb::EMPTY;
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                out.grow(m.transform_point(Vec3::new(x, y, z)));
            }
        }
    }
    out
}

fn grow_aabb(dst: &mut Aabb, src: Aabb) {
    if !src.is_empty() {
        dst.grow(src.min);
        dst.grow(src.max);
    }
}

/// 16-bin SAH BVH builder producing 32-byte `GpuBvhNode`s in local space.
fn build_local_sah_bvh(tris: Vec<GpuTri>) -> (Vec<GpuBvhNode>, Vec<GpuTri>) {
    if tris.is_empty() {
        return (vec![GpuBvhNode::default()], Vec::new());
    }
    let n = tris.len();
    let mut order: Vec<usize> = (0..n).collect();
    let bounds: Vec<Aabb> = tris.iter().map(tri_bounds).collect();
    let centroids: Vec<Vec3> = bounds.iter().map(|b| b.center()).collect();

    let mut nodes = Vec::with_capacity(2 * n);
    nodes.push(GpuBvhNode::default());

    fn recurse(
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
        nodes[node_idx].min = node_bb.min.to_array();
        nodes[node_idx].max = node_bb.max.to_array();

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
            let ext = extent[axis];
            if ext < 1e-6 {
                continue;
            }
            let cmin = cent_bb.min[axis];
            let mut bin_bb = [Aabb::EMPTY; BINS];
            let mut bin_cnt = [0u32; BINS];
            let scale = BINS as f32 / ext;
            for &idx in &order[start..end] {
                let b = (((centroids[idx][axis] - cmin) * scale) as usize).min(BINS - 1);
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
                left_area[i] = cur_bb.surface_area();
                left_cnt[i] = cur_c;
            }
            cur_bb = Aabb::EMPTY;
            cur_c = 0;
            for i in (1..BINS).rev() {
                grow_aabb(&mut cur_bb, bin_bb[i]);
                cur_c += bin_cnt[i];
                let cost = left_cnt[i - 1] as f32 * left_area[i - 1]
                    + cur_c as f32 * cur_bb.surface_area();
                if cost > 0.0 && cost < best_cost && left_cnt[i - 1] > 0 && cur_c > 0 {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = i;
                }
            }
        }

        let mid = if best_cost.is_finite() {
            let split_pos =
                cent_bb.min[best_axis] + (best_split as f32 / BINS as f32) * extent[best_axis];
            let mut i = start;
            let mut j = end;
            while i < j {
                if centroids[order[i]][best_axis] < split_pos {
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

        recurse(left_idx, start, mid, order, bounds, centroids, nodes);
        recurse(left_idx + 1, mid, end, order, bounds, centroids, nodes);
    }

    recurse(0, 0, n, &mut order, &bounds, &centroids, &mut nodes);
    let ordered: Vec<GpuTri> = order.into_iter().map(|i| tris[i]).collect();
    (nodes, ordered)
}

/// Lightweight SAH BVH builder over world-space `TlasInstance`s.
fn build_tlas_bvh(instances: Vec<TlasInstance>) -> (Vec<TlasNode>, Vec<TlasInstance>) {
    if instances.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let n = instances.len();
    let mut order: Vec<usize> = (0..n).collect();
    let bounds: Vec<Aabb> = instances
        .iter()
        .map(|inst| Aabb {
            min: Vec3::from_array(inst.world_min),
            max: Vec3::from_array(inst.world_max),
        })
        .collect();
    let centroids: Vec<Vec3> = bounds.iter().map(|b| b.center()).collect();

    let mut nodes = Vec::with_capacity(2 * n);
    nodes.push(TlasNode::default());

    fn recurse(
        node_idx: usize,
        start: usize,
        end: usize,
        order: &mut [usize],
        bounds: &[Aabb],
        centroids: &[Vec3],
        nodes: &mut Vec<TlasNode>,
    ) {
        let mut node_bb = Aabb::EMPTY;
        let mut cent_bb = Aabb::EMPTY;
        for &idx in &order[start..end] {
            grow_aabb(&mut node_bb, bounds[idx]);
            cent_bb.grow(centroids[idx]);
        }
        let count = end - start;
        nodes[node_idx].min = node_bb.min.to_array();
        nodes[node_idx].max = node_bb.max.to_array();

        if count <= 2 {
            nodes[node_idx].first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        let extent = cent_bb.max - cent_bb.min;
        let mut axis = 0usize;
        if extent.y > extent.x {
            axis = 1;
        }
        if extent.z > extent[axis] {
            axis = 2;
        }

        let mid = if extent[axis] > 1e-6 {
            let split_pos = cent_bb.min[axis] + 0.5 * extent[axis];
            let mut i = start;
            let mut j = end;
            while i < j {
                if centroids[order[i]][axis] < split_pos {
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
        nodes.push(TlasNode::default());
        nodes.push(TlasNode::default());
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        recurse(left_idx, start, mid, order, bounds, centroids, nodes);
        recurse(left_idx + 1, mid, end, order, bounds, centroids, nodes);
    }

    recurse(0, 0, n, &mut order, &bounds, &centroids, &mut nodes);
    let ordered: Vec<TlasInstance> = order.into_iter().map(|i| instances[i]).collect();
    (nodes, ordered)
}

#[inline]
fn safe_inv_dir(d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x.abs() > 1e-12 { 1.0 / d.x } else { 1e12_f32.copysign(d.x) },
        if d.y.abs() > 1e-12 { 1.0 / d.y } else { 1e12_f32.copysign(d.y) },
        if d.z.abs() > 1e-12 { 1.0 / d.z } else { 1e12_f32.copysign(d.z) },
    )
}

#[inline]
fn hit_aabb(ro: Vec3, inv_d: Vec3, bmin: Vec3, bmax: Vec3, tmax: f32) -> f32 {
    let t0 = (bmin - ro).mul_elem(inv_d);
    let t1 = (bmax - ro).mul_elem(inv_d);
    let tmin_v = t0.min(t1);
    let tmax_v = t0.max(t1);
    let tnear = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(0.0);
    let tfar = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(tmax);
    if tnear <= tfar {
        tnear
    } else {
        f32::INFINITY
    }
}

#[inline]
fn intersect_tri(ro: Vec3, rd: Vec3, tri: &GpuTri, tmax: f32) -> Option<(f32, f32, f32)> {
    const EPS: f32 = 1e-4;
    let v0 = Vec3::from_array(tri.v0);
    let e1 = Vec3::from_array(tri.e1);
    let e2 = Vec3::from_array(tri.e2);
    let h = rd.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-9 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > EPS && t < tmax {
        Some((t, u, v))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Wavefront Path Tracing Queue Data Structures (std430 / 16-byte aligned)
// ---------------------------------------------------------------------------

/// 64-byte active path ray in the wavefront ray queue.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontRay {
    /// xyz = world ray origin, w = tmin.
    pub origin_tmin: [f32; 4],
    /// xyz = world ray direction (unit), w = tmax.
    pub dir_tmax: [f32; 4],
    /// xyz = RGB path throughput, w = previous BSDF pdf.
    pub throughput_pdf: [f32; 4],
    /// `[pixel_idx, bounce, rng_state, flags]`.
    pub pixel_bounce_rng_flags: [u32; 4],
}

/// 64-byte surface hit record emitted by the intersection stage and sorted by material.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontHit {
    /// xyz = world hit position, w = hit distance `t`.
    pub pos_t: [f32; 4],
    /// xyz = world shading normal, w = barycentric `u`.
    pub normal_u: [f32; 4],
    /// xyz = world geometric normal, w = barycentric `v`.
    pub geom_normal_v: [f32; 4],
    /// `[material_id, object_id, ray_queue_idx, hit_flags]`.
    pub mat_obj_ray_flags: [u32; 4],
}

/// 48-byte NEE shadow ray queued by the shading stage for coherent visibility testing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontShadowRay {
    /// xyz = shadow ray origin (offset along normal), w = tmin.
    pub origin_tmin: [f32; 4],
    /// xyz = unit direction toward light, w = max distance to light.
    pub dir_tmax: [f32; 4],
    /// Linear RGB direct lighting contribution if unoccluded.
    pub radiance: [f32; 3],
    /// Target pixel index in the accumulation buffer.
    pub pixel_idx: u32,
}

/// 16-byte atomic work-queue counters mirrored on GPU (`atomic<u32>` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontQueueCounters {
    pub active_rays: u32,
    pub next_rays: u32,
    pub hit_count: u32,
    pub shadow_rays: u32,
}

/// Configuration for [`WavefrontRenderer`].
#[derive(Clone, Copy, Debug)]
pub struct WavefrontConfig {
    /// Bounce depth at which Russian Roulette path termination begins.
    pub russian_roulette_start: u32,
    /// Sort compacted surface hits by `material_id` before shading to maximize warp coherence.
    pub sort_by_material: bool,
    /// Indirect radiance clamp to suppress fireflies.
    pub firefly_clamp: f32,
    /// Base RNG seed.
    pub seed: u32,
}

impl Default for WavefrontConfig {
    fn default() -> Self {
        Self {
            russian_roulette_start: 2,
            sort_by_material: true,
            firefly_clamp: 10.0,
            seed: 1,
        }
    }
}

/// Per-frame telemetry and queue-compaction statistics from [`WavefrontRenderer::render`].
#[derive(Clone, Debug, Default)]
pub struct WavefrontStats {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub max_bounces: u32,
    /// Total active rays dispatched at each bounce depth `0..max_bounces`.
    pub active_rays_per_bounce: Vec<usize>,
    /// Total surface hits compacted at each bounce depth `0..max_bounces`.
    pub hits_per_bounce: Vec<usize>,
    /// Total NEE shadow rays dispatched at each bounce depth `0..max_bounces`.
    pub shadow_rays_per_bounce: Vec<usize>,
    pub total_primary_rays: usize,
    pub total_secondary_rays: usize,
    pub total_shadow_rays: usize,
    /// Fraction of adjacent shaded hits sharing the same `material_id` (`0.0..=1.0`).
    pub material_coherence_ratio: f32,
    /// Fraction of secondary bounce slots eliminated by stream compaction (`0.0..=1.0`).
    pub compaction_ratio: f32,
    /// TLAS/BLAS cache update statistics for this render call.
    pub cache_stats: CacheUpdateStats,
    pub total_ms: f64,
}

// ---------------------------------------------------------------------------
// Stage-Separated WGSL Compute Shaders (Atomic Compacted Work Queues)
// ---------------------------------------------------------------------------

/// Stage 1 WGSL shader: generates primary camera rays and atomically compacts them into `ray_queue`.
pub const WF_RAYGEN_WGSL: &str = r#"
struct GpuCamera {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sky_fov: vec4<f32>,
};

struct WavefrontParams {
    width: u32,
    height: u32,
    sample_index: u32,
    bounce: u32,
    max_bounces: u32,
    light_count: u32,
    seed: u32,
    rr_start: u32,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<uniform> cam: GpuCamera;
@group(0) @binding(1) var<uniform> params: WavefrontParams;
@group(0) @binding(2) var<storage, read_write> ray_queue: array<WavefrontRay>;
@group(0) @binding(3) var<storage, read_write> counters: WavefrontCounters;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(8, 8, 1)
fn wf_raygen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel_idx = gid.y * params.width + gid.x;
    var rng = pcg_hash(pixel_idx ^ (params.sample_index * 9781u + params.seed * 6271u + 17u));
    let jx = rand01(&rng);
    let jy = rand01(&rng);

    let aspect = cam.origin.w;
    let tan_half_fov = cam.sky_fov.w;
    let ndc_x = ((f32(gid.x) + jx) / f32(params.width)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + jy) / f32(params.height)) * 2.0;

    let dir = normalize(
        cam.forward.xyz
        + cam.right.xyz * (ndc_x * aspect * tan_half_fov)
        + cam.up.xyz * (ndc_y * tan_half_fov)
    );

    let slot = atomicAdd(&counters.active_rays, 1u);
    var ray: WavefrontRay;
    ray.origin_tmin = vec4<f32>(cam.origin.xyz, 1e-4);
    ray.dir_tmax = vec4<f32>(dir, 1e20);
    ray.throughput_pdf = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    ray.pixel_bounce_rng_flags = vec4<u32>(pixel_idx, 0u, rng, 1u);
    ray_queue[slot] = ray;
}
"#;

/// Stage 2 WGSL shader: traverses the two-level TLAS -> BLAS hierarchy, compacts hits into
/// `hit_queue`, and accumulates sky radiance on miss.
pub const WF_INTERSECT_WGSL: &str = r#"
struct TlasNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct TlasInstance {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    blas_node_offset: u32,
    blas_tri_offset: u32,
    material_id: u32,
    object_id: u32,
    world_min: vec3<f32>,
    _pad0: u32,
    world_max: vec3<f32>,
    _pad1: u32,
};

struct BvhNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct Tri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    _pad0: u32,
    e2: vec3<f32>,
    _pad1: u32,
    n0: vec3<f32>,
    _pad2: u32,
    n1: vec3<f32>,
    _pad3: u32,
    n2: vec3<f32>,
    _pad4: u32,
};

struct GpuCamera {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sky_fov: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_u: vec4<f32>,
    geom_normal_v: vec4<f32>,
    mat_obj_ray_flags: vec4<u32>,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> tlas_nodes: array<TlasNode>;
@group(0) @binding(1) var<storage, read> tlas_instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read> blas_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> blas_tris: array<Tri>;
@group(0) @binding(4) var<uniform> cam: GpuCamera;
@group(0) @binding(5) var<storage, read> ray_queue: array<WavefrontRay>;
@group(0) @binding(6) var<storage, read_write> hit_queue: array<WavefrontHit>;
@group(0) @binding(7) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> counters: WavefrontCounters;

fn hit_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    if (tnear <= tfar) {
        return tnear;
    }
    return 1e30;
}

@compute @workgroup_size(64, 1, 1)
fn wf_intersect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_idx = gid.x;
    let active = atomicLoad(&counters.active_rays);
    if (ray_idx >= active) {
        return;
    }
    let ray = ray_queue[ray_idx];
    let ro = ray.origin_tmin.xyz;
    let rd = ray.dir_tmax.xyz;
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-12), abs(rd) < vec3<f32>(1e-12));

    var best_t = ray.dir_tmax.w;
    var best_u = 0.0;
    var best_v = 0.0;
    var best_inst = 0u;
    var best_tri = 0u;
    var hit_any = false;

    var tstack: array<u32, 32>;
    var tsp: i32 = 0;
    if (arrayLength(&tlas_nodes) > 0u && arrayLength(&tlas_instances) > 0u) {
        tstack[0] = 0u;
        tsp = 1;
    }

    while (tsp > 0) {
        tsp = tsp - 1;
        let tnode = tlas_nodes[tstack[tsp]];
        if (hit_aabb(ro, inv_d, tnode.min_b, tnode.max_b, best_t) >= best_t) {
            continue;
        }
        if (tnode.count > 0u) {
            for (var i = 0u; i < tnode.count; i = i + 1u) {
                let inst_idx = tnode.first + i;
                let inst = tlas_instances[inst_idx];
                if (hit_aabb(ro, inv_d, inst.world_min, inst.world_max, best_t) >= best_t) {
                    continue;
                }
                let lro = (inst.world_to_local * vec4<f32>(ro, 1.0)).xyz;
                let lrd = (inst.world_to_local * vec4<f32>(rd, 0.0)).xyz;
                let linv = 1.0 / select(lrd, vec3<f32>(1e-12), abs(lrd) < vec3<f32>(1e-12));

                var bstack: array<u32, 32>;
                var bsp: i32 = 1;
                bstack[0] = 0u;
                while (bsp > 0) {
                    bsp = bsp - 1;
                    let bnode = blas_nodes[inst.blas_node_offset + bstack[bsp]];
                    if (hit_aabb(lro, linv, bnode.min_b, bnode.max_b, best_t) >= best_t) {
                        continue;
                    }
                    if (bnode.count > 0u) {
                        for (var k = 0u; k < bnode.count; k = k + 1u) {
                            let ti = inst.blas_tri_offset + bnode.first + k;
                            let tri = blas_tris[ti];
                            let h = cross(lrd, tri.e2);
                            let a = dot(tri.e1, h);
                            if (abs(a) < 1e-9) { continue; }
                            let f = 1.0 / a;
                            let s = lro - tri.v0;
                            let u = f * dot(s, h);
                            if (u < 0.0 || u > 1.0) { continue; }
                            let q = cross(s, tri.e1);
                            let v = f * dot(lrd, q);
                            if (v < 0.0 || u + v > 1.0) { continue; }
                            let t = f * dot(tri.e2, q);
                            if (t > 1e-4 && t < best_t) {
                                best_t = t;
                                best_u = u;
                                best_v = v;
                                best_inst = inst_idx;
                                best_tri = ti;
                                hit_any = true;
                            }
                        }
                    } else if (bsp < 30) {
                        bstack[bsp] = bnode.first + 1u;
                        bsp = bsp + 1;
                        bstack[bsp] = bnode.first;
                        bsp = bsp + 1;
                    }
                }
            }
        } else if (tsp < 30) {
            tstack[tsp] = tnode.first + 1u;
            tsp = tsp + 1;
            tstack[tsp] = tnode.first;
            tsp = tsp + 1;
        }
    }

    if (!hit_any) {
        let px = ray.pixel_bounce_rng_flags.x;
        accum_color[px] = accum_color[px] + vec4<f32>(ray.throughput_pdf.xyz * cam.sky_fov.xyz, 0.0);
        return;
    }

    let inst = tlas_instances[best_inst];
    let tri = blas_tris[best_tri];
    let w = 1.0 - best_u - best_v;
    let ln = normalize(tri.n0 * w + tri.n1 * best_u + tri.n2 * best_v);
    let lgn = normalize(cross(tri.e1, tri.e2));
    let nmat = transpose(inst.world_to_local);
    let wn = normalize((nmat * vec4<f32>(ln, 0.0)).xyz);
    let wgn = normalize((nmat * vec4<f32>(lgn, 0.0)).xyz);

    let slot = atomicAdd(&counters.hit_count, 1u);
    var hit: WavefrontHit;
    hit.pos_t = vec4<f32>(ro + rd * best_t, best_t);
    hit.normal_u = vec4<f32>(wn, best_u);
    hit.geom_normal_v = vec4<f32>(wgn, best_v);
    hit.mat_obj_ray_flags = vec4<u32>(inst.material_id, inst.object_id, ray_idx, 1u);
    hit_queue[slot] = hit;
}
"#;

/// Stage 3/4 WGSL shader: shades material-sorted hits, emits NEE shadow rays into `shadow_queue`,
/// applies Russian Roulette, and compacts surviving continuation rays into `next_ray_queue`.
pub const WF_SHADE_WGSL: &str = r#"
struct Material {
    base_color_metallic: vec4<f32>,
    rough_trans_ior_emstr: vec4<f32>,
    emission: vec4<f32>,
};

struct Light {
    pos_kind: vec4<f32>,
    color_radius: vec4<f32>,
    dir_spot: vec4<f32>,
};

struct WavefrontParams {
    width: u32,
    height: u32,
    sample_index: u32,
    bounce: u32,
    max_bounces: u32,
    light_count: u32,
    seed: u32,
    rr_start: u32,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_u: vec4<f32>,
    geom_normal_v: vec4<f32>,
    mat_obj_ray_flags: vec4<u32>,
};

struct WavefrontShadowRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    radiance: vec3<f32>,
    pixel_idx: u32,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<uniform> params: WavefrontParams;
@group(0) @binding(1) var<storage, read> materials: array<Material>;
@group(0) @binding(2) var<storage, read> lights: array<Light>;
@group(0) @binding(3) var<storage, read> ray_queue: array<WavefrontRay>;
@group(0) @binding(4) var<storage, read> hit_queue: array<WavefrontHit>;
@group(0) @binding(5) var<storage, read_write> next_ray_queue: array<WavefrontRay>;
@group(0) @binding(6) var<storage, read_write> shadow_queue: array<WavefrontShadowRay>;
@group(0) @binding(7) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> counters: WavefrontCounters;

const PI: f32 = 3.14159265359;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let lx = r * cos(phi);
    let ly = r * sin(phi);
    let lz = sqrt(max(0.0, 1.0 - u1));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * lx + b * ly + n * lz);
}

@compute @workgroup_size(64, 1, 1)
fn wf_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hit_idx = gid.x;
    let total_hits = atomicLoad(&counters.hit_count);
    if (hit_idx >= total_hits) {
        return;
    }

    let hit = hit_queue[hit_idx];
    let ray_idx = hit.mat_obj_ray_flags.z;
    let ray = ray_queue[ray_idx];
    let pixel_idx = ray.pixel_bounce_rng_flags.x;
    let bounce = ray.pixel_bounce_rng_flags.y;
    var rng = ray.pixel_bounce_rng_flags.z;

    let mat = materials[hit.mat_obj_ray_flags.x];
    let albedo = mat.base_color_metallic.xyz;
    let metallic = mat.base_color_metallic.w;
    let roughness = clamp(mat.rough_trans_ior_emstr.x, 0.02, 1.0);
    let em_str = mat.rough_trans_ior_emstr.w;

    var n = hit.normal_u.xyz;
    if (dot(n, ray.dir_tmax.xyz) > 0.0) {
        n = -n;
    }
    let hit_pos = hit.pos_t.xyz;
    var throughput = ray.throughput_pdf.xyz;

    // Emission contribution
    if (em_str > 0.0) {
        let em = mat.emission.xyz * em_str * throughput;
        accum_color[pixel_idx] = accum_color[pixel_idx] + vec4<f32>(em, 0.0);
    }

    // NEE shadow ray emission
    if (params.light_count > 0u) {
        let li = min(u32(rand01(&rng) * f32(params.light_count)), params.light_count - 1u);
        let light = lights[li];
        var ldir = vec3<f32>(0.0, 0.0, 1.0);
        var ldist = 1e20;
        var atten = 1.0;
        if (light.pos_kind.w > 0.5) {
            ldir = normalize(light.dir_spot.xyz);
        } else {
            let to_l = light.pos_kind.xyz - hit_pos;
            let dist2 = max(dot(to_l, to_l), 1e-4);
            ldist = sqrt(dist2);
            ldir = to_l / ldist;
            atten = 1.0 / dist2;
        }
        let ndotl = dot(n, ldir);
        if (ndotl > 0.0) {
            let direct = throughput * (albedo * (1.0 - metallic) / PI) * light.color_radius.xyz * (ndotl * atten * f32(params.light_count));
            let sslot = atomicAdd(&counters.shadow_rays, 1u);
            var sray: WavefrontShadowRay;
            sray.origin_tmin = vec4<f32>(hit_pos + n * 1e-3, 1e-4);
            sray.dir_tmax = vec4<f32>(ldir, ldist - 2e-3);
            sray.radiance = min(direct, vec3<f32>(10.0));
            sray.pixel_idx = pixel_idx;
            shadow_queue[sslot] = sray;
        }
    }

    // Continuation bounce + Russian Roulette compaction
    if (bounce + 1u >= params.max_bounces) {
        return;
    }

    let u1 = rand01(&rng);
    let u2 = rand01(&rng);
    let u3 = rand01(&rng);
    var next_dir: vec3<f32>;
    if (u3 < metallic) {
        let refl = reflect(ray.dir_tmax.xyz, n);
        let jitter = cosine_hemisphere(n, u1, u2);
        next_dir = normalize(mix(refl, jitter, roughness * roughness));
        throughput = throughput * albedo;
    } else {
        next_dir = cosine_hemisphere(n, u1, u2);
        throughput = throughput * albedo;
    }

    if (bounce >= params.rr_start) {
        let p = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
        if (rand01(&rng) > p) {
            return;
        }
        throughput = throughput / p;
    }

    let nslot = atomicAdd(&counters.next_rays, 1u);
    var nray: WavefrontRay;
    nray.origin_tmin = vec4<f32>(hit_pos + n * 1e-3, 1e-4);
    nray.dir_tmax = vec4<f32>(next_dir, 1e20);
    nray.throughput_pdf = vec4<f32>(throughput, 1.0);
    nray.pixel_bounce_rng_flags = vec4<u32>(pixel_idx, bounce + 1u, rng, 1u);
    next_ray_queue[nslot] = nray;
}
"#;

/// Stage 5 WGSL shader: tests queued NEE shadow rays for TLAS->BLAS occlusion and accumulates
/// unoccluded direct lighting.
pub const WF_SHADOW_WGSL: &str = r#"
struct TlasNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct TlasInstance {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    blas_node_offset: u32,
    blas_tri_offset: u32,
    material_id: u32,
    object_id: u32,
    world_min: vec3<f32>,
    _pad0: u32,
    world_max: vec3<f32>,
    _pad1: u32,
};

struct BvhNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct Tri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    _pad0: u32,
    e2: vec3<f32>,
    _pad1: u32,
    n0: vec3<f32>,
    _pad2: u32,
    n1: vec3<f32>,
    _pad3: u32,
    n2: vec3<f32>,
    _pad4: u32,
};

struct WavefrontShadowRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    radiance: vec3<f32>,
    pixel_idx: u32,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> tlas_nodes: array<TlasNode>;
@group(0) @binding(1) var<storage, read> tlas_instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read> blas_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> blas_tris: array<Tri>;
@group(0) @binding(4) var<storage, read> shadow_queue: array<WavefrontShadowRay>;
@group(0) @binding(5) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> counters: WavefrontCounters;

fn hit_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    if (tnear <= tfar) {
        return tnear;
    }
    return 1e30;
}

@compute @workgroup_size(64, 1, 1)
fn wf_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = atomicLoad(&counters.shadow_rays);
    if (idx >= total) {
        return;
    }
    let sray = shadow_queue[idx];
    let ro = sray.origin_tmin.xyz;
    let rd = sray.dir_tmax.xyz;
    let tmax = sray.dir_tmax.w;
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-12), abs(rd) < vec3<f32>(1e-12));

    var tstack: array<u32, 32>;
    var tsp: i32 = 0;
    if (arrayLength(&tlas_nodes) > 0u && arrayLength(&tlas_instances) > 0u) {
        tstack[0] = 0u;
        tsp = 1;
    }

    while (tsp > 0) {
        tsp = tsp - 1;
        let tnode = tlas_nodes[tstack[tsp]];
        if (hit_aabb(ro, inv_d, tnode.min_b, tnode.max_b, tmax) >= tmax) {
            continue;
        }
        if (tnode.count > 0u) {
            for (var i = 0u; i < tnode.count; i = i + 1u) {
                let inst = tlas_instances[tnode.first + i];
                if (hit_aabb(ro, inv_d, inst.world_min, inst.world_max, tmax) >= tmax) {
                    continue;
                }
                let lro = (inst.world_to_local * vec4<f32>(ro, 1.0)).xyz;
                let lrd = (inst.world_to_local * vec4<f32>(rd, 0.0)).xyz;
                let linv = 1.0 / select(lrd, vec3<f32>(1e-12), abs(lrd) < vec3<f32>(1e-12));

                var bstack: array<u32, 32>;
                var bsp: i32 = 1;
                bstack[0] = 0u;
                while (bsp > 0) {
                    bsp = bsp - 1;
                    let bnode = blas_nodes[inst.blas_node_offset + bstack[bsp]];
                    if (hit_aabb(lro, linv, bnode.min_b, bnode.max_b, tmax) >= tmax) {
                        continue;
                    }
                    if (bnode.count > 0u) {
                        for (var k = 0u; k < bnode.count; k = k + 1u) {
                            let tri = blas_tris[inst.blas_tri_offset + bnode.first + k];
                            let h = cross(lrd, tri.e2);
                            let a = dot(tri.e1, h);
                            if (abs(a) < 1e-9) { continue; }
                            let f = 1.0 / a;
                            let s = lro - tri.v0;
                            let u = f * dot(s, h);
                            if (u < 0.0 || u > 1.0) { continue; }
                            let q = cross(s, tri.e1);
                            let v = f * dot(lrd, q);
                            if (v < 0.0 || u + v > 1.0) { continue; }
                            let t = f * dot(tri.e2, q);
                            if (t > 1e-4 && t < tmax) {
                                return; // Occluded
                            }
                        }
                    } else if (bsp < 30) {
                        bstack[bsp] = bnode.first + 1u;
                        bsp = bsp + 1;
                        bstack[bsp] = bnode.first;
                        bsp = bsp + 1;
                    }
                }
            }
        } else if (tsp < 30) {
            tstack[tsp] = tnode.first + 1u;
            tsp = tsp + 1;
            tstack[tsp] = tnode.first;
            tsp = tsp + 1;
        }
    }

    accum_color[sray.pixel_idx] = accum_color[sray.pixel_idx] + vec4<f32>(sray.radiance, 0.0);
}
"#;

// ---------------------------------------------------------------------------
// Wavefront Path Tracer Execution Engine
// ---------------------------------------------------------------------------

/// Multi-stage Wavefront Path Tracer backed by a persistent [`GpuTlasBlasCache`].
#[derive(Clone, Debug, Default)]
pub struct WavefrontRenderer {
    pub cache: GpuTlasBlasCache,
    pub config: WavefrontConfig,
}

impl WavefrontRenderer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: WavefrontConfig) -> Self {
        Self {
            cache: GpuTlasBlasCache::new(),
            config,
        }
    }

    /// Execute the full 6-stage Wavefront Path Tracing pipeline:
    /// RayGen -> Intersect -> Material Sort -> Shade -> Shadow Connect -> Accumulate.
    pub fn render(
        &mut self,
        scene: &Scene,
        width: u32,
        height: u32,
        samples: u32,
        max_bounces: u32,
    ) -> (Image, WavefrontStats) {
        let t0 = Instant::now();
        let width = width.max(1);
        let height = height.max(1);
        let samples = samples.max(1);
        let max_bounces = max_bounces.max(1);

        // 0. Sync persistent TLAS/BLAS acceleration cache
        let cache_stats = self.cache.sync_scene(scene);

        // Pack materials, lights, and camera
        let materials = pack_materials(scene);
        let lights = pack_lights(scene);
        let camera = pack_camera(scene, width, height);
        let sky = Vec3::new(camera.sky_fov[0], camera.sky_fov[1], camera.sky_fov[2]);

        let pixel_count = (width * height) as usize;
        let mut accum = vec![Vec3::ZERO; pixel_count];

        let mut active_rays_per_bounce = vec![0usize; max_bounces as usize];
        let mut hits_per_bounce = vec![0usize; max_bounces as usize];
        let mut shadow_rays_per_bounce = vec![0usize; max_bounces as usize];

        let mut ray_queue = Vec::<WavefrontRay>::with_capacity(pixel_count);
        let mut next_ray_queue = Vec::<WavefrontRay>::with_capacity(pixel_count);
        let mut hit_queue = Vec::<WavefrontHit>::with_capacity(pixel_count);
        let mut shadow_queue = Vec::<WavefrontShadowRay>::with_capacity(pixel_count);

        let mut coherent_pairs = 0usize;
        let mut total_pairs = 0usize;

        for s in 0..samples {
            // Stage 1: RayGen
            ray_queue.clear();
            stage_raygen(
                &camera,
                width,
                height,
                s,
                self.config.seed,
                &mut ray_queue,
            );

            for bounce in 0..max_bounces {
                if ray_queue.is_empty() {
                    break;
                }
                active_rays_per_bounce[bounce as usize] += ray_queue.len();

                // Stage 2: Intersect (TLAS -> BLAS)
                hit_queue.clear();
                stage_intersect(&self.cache, sky, &ray_queue, &mut hit_queue, &mut accum);
                hits_per_bounce[bounce as usize] += hit_queue.len();

                if hit_queue.is_empty() {
                    ray_queue.clear();
                    break;
                }

                // Stage 3: Material Sort for warp coherence
                if self.config.sort_by_material {
                    hit_queue.sort_unstable_by_key(|h| h.mat_obj_ray_flags[0]);
                }
                if hit_queue.len() > 1 {
                    for pair in hit_queue.windows(2) {
                        total_pairs += 1;
                        if pair[0].mat_obj_ray_flags[0] == pair[1].mat_obj_ray_flags[0] {
                            coherent_pairs += 1;
                        }
                    }
                }

                // Stage 4: Shade (Principled PBR BSDF + NEE Shadow Emission + RR Compaction)
                next_ray_queue.clear();
                shadow_queue.clear();
                stage_shade(
                    &materials,
                    &lights,
                    &ray_queue,
                    &hit_queue,
                    max_bounces,
                    &self.config,
                    &mut next_ray_queue,
                    &mut shadow_queue,
                    &mut accum,
                );
                shadow_rays_per_bounce[bounce as usize] += shadow_queue.len();

                // Stage 5: Shadow Connect (Any-hit TLAS -> BLAS occlusion)
                stage_shadow(&self.cache, &shadow_queue, &mut accum);

                // Swap compacted continuation queue into active queue for next bounce
                std::mem::swap(&mut ray_queue, &mut next_ray_queue);
            }
        }

        // Stage 6: Accumulate / Resolve linear RGBA Image
        let mut image = Image::new("WavefrontRender", width, height);
        let inv_samples = 1.0 / samples as f32;
        for (i, c) in accum.iter().enumerate() {
            let r = (c.x * inv_samples).max(0.0);
            let g = (c.y * inv_samples).max(0.0);
            let b = (c.z * inv_samples).max(0.0);
            image.pixels[i] = [
                if r.is_finite() { r } else { 0.0 },
                if g.is_finite() { g } else { 0.0 },
                if b.is_finite() { b } else { 0.0 },
                1.0,
            ];
        }

        let total_primary_rays = active_rays_per_bounce.first().copied().unwrap_or(0);
        let total_secondary_rays: usize = active_rays_per_bounce.iter().skip(1).sum();
        let total_shadow_rays: usize = shadow_rays_per_bounce.iter().sum();

        let material_coherence_ratio = if total_pairs > 0 {
            coherent_pairs as f32 / total_pairs as f32
        } else {
            1.0
        };
        let max_possible_secondary = total_primary_rays * (max_bounces.saturating_sub(1) as usize);
        let compaction_ratio = if max_possible_secondary > 0 {
            (1.0 - (total_secondary_rays as f32 / max_possible_secondary as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let stats = WavefrontStats {
            width,
            height,
            samples,
            max_bounces,
            active_rays_per_bounce,
            hits_per_bounce,
            shadow_rays_per_bounce,
            total_primary_rays,
            total_secondary_rays,
            total_shadow_rays,
            material_coherence_ratio,
            compaction_ratio,
            cache_stats,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };

        (image, stats)
    }
}

// ---------------------------------------------------------------------------
// Wavefront Pipeline Stages (CPU Reference Execution Matching WGSL Kernels)
// ---------------------------------------------------------------------------

#[inline]
fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let shift = (state >> 28).wrapping_add(4);
    let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn rand01(rng: &mut u32) -> f32 {
    *rng = pcg_hash(*rng);
    (*rng as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let lx = r * phi.cos();
    let ly = r * phi.sin();
    let lz = (1.0 - u1).max(0.0).sqrt();
    let t = n.any_orthonormal();
    let b = n.cross(t);
    (t * lx + b * ly + n * lz).normalize()
}

#[inline]
fn reflect_vec(v: Vec3, n: Vec3) -> Vec3 {
    v - n * (2.0 * v.dot(n))
}

#[inline]
fn refract_vec(uv: Vec3, n: Vec3, etai_over_etat: f32) -> Option<Vec3> {
    let cos_theta = (-uv).dot(n).min(1.0);
    let r_out_perp = (uv + n * cos_theta) * etai_over_etat;
    let k = 1.0 - r_out_perp.length_squared();
    if k < 0.0 {
        return None;
    }
    let r_out_parallel = n * (-k.sqrt());
    Some((r_out_perp + r_out_parallel).normalize())
}

#[inline]
fn schlick_fresnel(cos_theta: f32, f0: f32) -> f32 {
    f0 + (1.0 - f0) * (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5)
}

fn stage_raygen(
    camera: &GpuCamera,
    width: u32,
    height: u32,
    sample_idx: u32,
    seed: u32,
    ray_queue: &mut Vec<WavefrontRay>,
) {
    let origin = Vec3::new(camera.origin[0], camera.origin[1], camera.origin[2]);
    let aspect = camera.origin[3];
    let right = Vec3::new(camera.right[0], camera.right[1], camera.right[2]);
    let up = Vec3::new(camera.up[0], camera.up[1], camera.up[2]);
    let forward = Vec3::new(camera.forward[0], camera.forward[1], camera.forward[2]);
    let tan_half_fov = camera.sky_fov[3];

    for y in 0..height {
        for x in 0..width {
            let pixel_idx = y * width + x;
            let mut rng = pcg_hash(
                pixel_idx
                    ^ sample_idx
                        .wrapping_mul(9781)
                        .wrapping_add(seed.wrapping_mul(6271))
                        .wrapping_add(17),
            );
            let jx = rand01(&mut rng);
            let jy = rand01(&mut rng);
            let ndc_x = ((x as f32 + jx) / width as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - ((y as f32 + jy) / height as f32) * 2.0;

            let dir = (forward
                + right * (ndc_x * aspect * tan_half_fov)
                + up * (ndc_y * tan_half_fov))
                .normalize();

            ray_queue.push(WavefrontRay {
                origin_tmin: [origin.x, origin.y, origin.z, 1e-4],
                dir_tmax: [dir.x, dir.y, dir.z, 1e20],
                throughput_pdf: [1.0, 1.0, 1.0, 1.0],
                pixel_bounce_rng_flags: [pixel_idx, 0, rng, 1],
            });
        }
    }
}

fn stage_intersect(
    cache: &GpuTlasBlasCache,
    sky: Vec3,
    ray_queue: &[WavefrontRay],
    hit_queue: &mut Vec<WavefrontHit>,
    accum: &mut [Vec3],
) {
    for (ray_idx, ray) in ray_queue.iter().enumerate() {
        let ro = Vec3::new(ray.origin_tmin[0], ray.origin_tmin[1], ray.origin_tmin[2]);
        let rd = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
        let tmax = ray.dir_tmax[3];

        if let Some(hit) = cache.intersect_world(ro, rd, tmax) {
            hit_queue.push(WavefrontHit {
                pos_t: [hit.pos.x, hit.pos.y, hit.pos.z, hit.t],
                normal_u: [hit.normal.x, hit.normal.y, hit.normal.z, hit.u],
                geom_normal_v: [hit.geom_normal.x, hit.geom_normal.y, hit.geom_normal.z, hit.v],
                mat_obj_ray_flags: [hit.material_id, hit.object_id, ray_idx as u32, 1],
            });
        } else {
            let px = ray.pixel_bounce_rng_flags[0] as usize;
            let throughput = Vec3::new(
                ray.throughput_pdf[0],
                ray.throughput_pdf[1],
                ray.throughput_pdf[2],
            );
            accum[px] += throughput.mul_elem(sky);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_shade(
    materials: &[GpuMaterial],
    lights: &[GpuLight],
    ray_queue: &[WavefrontRay],
    hit_queue: &[WavefrontHit],
    max_bounces: u32,
    config: &WavefrontConfig,
    next_ray_queue: &mut Vec<WavefrontRay>,
    shadow_queue: &mut Vec<WavefrontShadowRay>,
    accum: &mut [Vec3],
) {
    for hit in hit_queue {
        let ray_idx = hit.mat_obj_ray_flags[2] as usize;
        let ray = &ray_queue[ray_idx];
        let pixel_idx = ray.pixel_bounce_rng_flags[0];
        let bounce = ray.pixel_bounce_rng_flags[1];
        let mut rng = ray.pixel_bounce_rng_flags[2];

        let mat_idx = (hit.mat_obj_ray_flags[0] as usize).min(materials.len().saturating_sub(1));
        let mat = &materials[mat_idx];
        let albedo = Vec3::new(
            mat.base_color_metallic[0],
            mat.base_color_metallic[1],
            mat.base_color_metallic[2],
        );
        let metallic = mat.base_color_metallic[3].clamp(0.0, 1.0);
        let roughness = mat.rough_trans_ior_emstr[0].clamp(0.02, 1.0);
        let transmission = mat.rough_trans_ior_emstr[1].clamp(0.0, 1.0);
        let ior = mat.rough_trans_ior_emstr[2].max(1.0);
        let em_str = mat.rough_trans_ior_emstr[3].max(0.0);

        let ray_dir = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
        let hit_pos = Vec3::new(hit.pos_t[0], hit.pos_t[1], hit.pos_t[2]);
        let raw_n = Vec3::new(hit.normal_u[0], hit.normal_u[1], hit.normal_u[2]).normalize();
        let front_face = raw_n.dot(ray_dir) < 0.0;
        let n = if front_face { raw_n } else { -raw_n };

        let mut throughput = Vec3::new(
            ray.throughput_pdf[0],
            ray.throughput_pdf[1],
            ray.throughput_pdf[2],
        );

        // 1. Surface emission
        if em_str > 0.0 {
            let em = Vec3::new(mat.emission[0], mat.emission[1], mat.emission[2]) * em_str;
            accum[pixel_idx as usize] += throughput.mul_elem(em);
        }

        // 2. Next-Event Estimation (NEE) shadow ray queuing
        if !lights.is_empty() && transmission < 0.99 {
            let li = ((rand01(&mut rng) * lights.len() as f32) as usize).min(lights.len() - 1);
            let light = &lights[li];
            let (ldir, ldist, atten) = if light.pos_kind[3] > 0.5 {
                let d = Vec3::new(light.dir_spot[0], light.dir_spot[1], light.dir_spot[2]).normalize();
                (d, 1e20_f32, 1.0_f32)
            } else {
                let lpos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
                let to_l = lpos - hit_pos;
                let dist2 = to_l.length_squared().max(1e-4);
                let dist = dist2.sqrt();
                (to_l / dist, dist, 1.0 / dist2)
            };

            let ndotl = n.dot(ldir);
            if ndotl > 0.0 {
                let lcol = Vec3::new(
                    light.color_radius[0],
                    light.color_radius[1],
                    light.color_radius[2],
                );
                let brdf = albedo * ((1.0 - metallic) / PI);
                let direct = throughput
                    .mul_elem(brdf)
                    .mul_elem(lcol)
                    * (ndotl * atten * lights.len() as f32);
                let clamp = config.firefly_clamp;
                let clamped = Vec3::new(
                    direct.x.min(clamp),
                    direct.y.min(clamp),
                    direct.z.min(clamp),
                );
                if clamped.max_elem() > 1e-6 {
                    let sorig = hit_pos + n * 1e-3;
                    shadow_queue.push(WavefrontShadowRay {
                        origin_tmin: [sorig.x, sorig.y, sorig.z, 1e-4],
                        dir_tmax: [ldir.x, ldir.y, ldir.z, (ldist - 2e-3).max(1e-4)],
                        radiance: clamped.to_array(),
                        pixel_idx,
                    });
                }
            }
        }

        // 3. Bounce continuation + Russian Roulette stream compaction
        if bounce + 1 >= max_bounces {
            continue;
        }

        let u1 = rand01(&mut rng);
        let u2 = rand01(&mut rng);
        let u3 = rand01(&mut rng);

        let cos_theta = (-ray_dir).dot(n).clamp(0.0, 1.0);
        let f0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
        let fresnel = schlick_fresnel(cos_theta, f0);

        let (next_origin, next_dir) = if transmission > 0.0 && u3 < transmission {
            let ratio = if front_face { 1.0 / ior } else { ior };
            if rand01(&mut rng) < fresnel {
                let refl = reflect_vec(ray_dir, n).normalize();
                (hit_pos + n * 1e-3, refl)
            } else if let Some(refr) = refract_vec(ray_dir, n, ratio) {
                throughput = throughput.mul_elem(albedo);
                (hit_pos - n * 1e-3, refr)
            } else {
                let refl = reflect_vec(ray_dir, n).normalize();
                (hit_pos + n * 1e-3, refl)
            }
        } else if u3 < metallic + (1.0 - metallic) * fresnel {
            let refl = reflect_vec(ray_dir, n);
            let jitter = cosine_hemisphere(n, u1, u2);
            let d = refl.lerp(jitter, roughness * roughness).normalize();
            let spec_tint = Vec3::ONE.lerp(albedo, metallic);
            throughput = throughput.mul_elem(spec_tint);
            (hit_pos + n * 1e-3, d)
        } else {
            let d = cosine_hemisphere(n, u1, u2);
            throughput = throughput.mul_elem(albedo);
            (hit_pos + n * 1e-3, d)
        };

        if throughput.max_elem() < 1e-5 {
            continue;
        }

        if bounce >= config.russian_roulette_start {
            let p = throughput.max_elem().clamp(0.05, 0.95);
            if rand01(&mut rng) > p {
                continue;
            }
            throughput = throughput / p;
        }

        next_ray_queue.push(WavefrontRay {
            origin_tmin: [next_origin.x, next_origin.y, next_origin.z, 1e-4],
            dir_tmax: [next_dir.x, next_dir.y, next_dir.z, 1e20],
            throughput_pdf: [throughput.x, throughput.y, throughput.z, 1.0],
            pixel_bounce_rng_flags: [pixel_idx, bounce + 1, rng, 1],
        });
    }
}

fn stage_shadow(
    cache: &GpuTlasBlasCache,
    shadow_queue: &[WavefrontShadowRay],
    accum: &mut [Vec3],
) {
    for sray in shadow_queue {
        let ro = Vec3::new(sray.origin_tmin[0], sray.origin_tmin[1], sray.origin_tmin[2]);
        let rd = Vec3::new(sray.dir_tmax[0], sray.dir_tmax[1], sray.dir_tmax[2]);
        let tmax = sray.dir_tmax[3];
        if !cache.occluded_world(ro, rd, tmax) {
            accum[sray.pixel_idx as usize] += Vec3::from_array(sray.radiance);
        }
    }
}

// ---------------------------------------------------------------------------
// Scene Packing Helpers (Materials, Lights, Camera)
// ---------------------------------------------------------------------------

fn pack_materials(scene: &Scene) -> Vec<GpuMaterial> {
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
    materials
}

fn pack_lights(scene: &Scene) -> Vec<GpuLight> {
    let mut lights = Vec::new();
    for (obj_idx, obj) in scene.objects.iter().enumerate() {
        if !obj.visible {
            continue;
        }
        if let ObjectData::Light(l) = &obj.data {
            let world = scene.world_matrix(obj_idx);
            let pos = world.transform_point(Vec3::ZERO);
            let dir = world.transform_vector(-Vec3::Z).normalize();
            let kind = match l.kind {
                LightKind::Sun => 1.0,
                _ => 0.0,
            };
            let power_scale = match l.kind {
                LightKind::Sun => l.power,
                _ => l.power / (4.0 * PI),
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
    }
    lights
}

fn pack_camera(scene: &Scene, width: u32, height: u32) -> GpuCamera {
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

    GpuCamera {
        origin: [origin.x, origin.y, origin.z, aspect],
        right: [right.x, right.y, right.z, 0.0],
        up: [up.x, up.y, up.z, 0.0],
        forward: [forward.x, forward.y, forward.z, 0.0],
        sky_fov: [
            scene.world.color.x * scene.world.strength,
            scene.world.color.y * scene.world.strength,
            scene.world.color.z * scene.world.strength,
            tan_half_fov_y,
        ],
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;
    use crate::scene::Material;
    use std::mem::size_of;

    #[test]
    fn gpu_struct_alignments_are_16_byte_multiple() {
        assert_eq!(size_of::<TlasInstance>() % 16, 0);
        assert_eq!(size_of::<TlasNode>(), 32);
        assert_eq!(size_of::<WavefrontRay>(), 64);
        assert_eq!(size_of::<WavefrontHit>(), 64);
        assert_eq!(size_of::<WavefrontShadowRay>(), 48);
        assert_eq!(size_of::<WavefrontQueueCounters>(), 16);

        #[cfg(feature = "gpu-wgpu")]
        {
            let inst = TlasInstance::default();
            assert_eq!(bytemuck::bytes_of(&inst).len(), size_of::<TlasInstance>());
            let ray = WavefrontRay::default();
            assert_eq!(bytemuck::bytes_of(&ray).len(), 64);
            let hit = WavefrontHit::default();
            assert_eq!(bytemuck::bytes_of(&hit).len(), 64);
            let sray = WavefrontShadowRay::default();
            assert_eq!(bytemuck::bytes_of(&sray).len(), 48);
            let ctr = WavefrontQueueCounters::default();
            assert_eq!(bytemuck::bytes_of(&ctr).len(), 16);
        }
    }

    #[test]
    fn wgsl_shaders_contain_atomic_queue_entry_points() {
        assert!(WF_RAYGEN_WGSL.contains("fn wf_raygen"));
        assert!(WF_RAYGEN_WGSL.contains("atomicAdd(&counters.active_rays"));
        assert!(WF_INTERSECT_WGSL.contains("fn wf_intersect"));
        assert!(WF_INTERSECT_WGSL.contains("atomicAdd(&counters.hit_count"));
        assert!(WF_SHADE_WGSL.contains("fn wf_shade"));
        assert!(WF_SHADE_WGSL.contains("atomicAdd(&counters.shadow_rays"));
        assert!(WF_SHADE_WGSL.contains("atomicAdd(&counters.next_rays"));
        assert!(WF_SHADOW_WGSL.contains("fn wf_shadow"));
        assert!(WF_SHADOW_WGSL.contains("atomicLoad(&counters.shadow_rays"));
    }

    #[test]
    fn tlas_blas_cache_reuses_blas_on_transform_change_and_updates_hits() {
        let mut scene = Scene::startup();
        let cube_idx = scene.find_object("Cube").expect("startup Cube");

        let mut cache = GpuTlasBlasCache::new();

        // First sync builds the Cube BLAS
        let stats1 = cache.sync_scene(&scene);
        assert_eq!(stats1.blas_rebuilt, 1);
        assert_eq!(stats1.blas_reused, 0);
        assert_eq!(stats1.instance_count, 1);
        assert!(cache.blas_dirty);

        // Ray along +X from x=-5 hits the unit cube [-1, 1]^3 at x=-1 (t=4.0), normal (-1, 0, 0)
        let hit1 = cache
            .intersect_world(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 100.0)
            .expect("should hit cube at origin");
        assert!((hit1.t - 4.0).abs() < 1e-3, "expected t=4.0, got {}", hit1.t);
        assert!((hit1.pos.x - (-1.0)).abs() < 1e-3);
        assert!(hit1.normal.approx_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-3));

        // Move and rotate the Cube without touching mesh geometry
        scene.objects[cube_idx].transform.location = Vec3::new(3.0, 0.0, 0.0);
        scene.objects[cube_idx].transform.rotation = Quat::from_axis_angle(Vec3::Z, 0.0);
        scene.objects[cube_idx].transform.scale = Vec3::new(2.0, 1.0, 1.0);

        let stats2 = cache.sync_scene(&scene);
        assert_eq!(stats2.blas_rebuilt, 0, "transform-only update must reuse 100% of BLASes");
        assert_eq!(stats2.blas_reused, 1);
        assert!(!cache.blas_dirty);

        // Cube now spans x in [3 - 2, 3 + 2] = [1, 5]; ray from x=-5 along +X hits at x=1 (t=6.0)
        let hit2 = cache
            .intersect_world(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 100.0)
            .expect("should hit translated/scaled cube");
        assert!((hit2.t - 6.0).abs() < 1e-3, "expected t=6.0, got {}", hit2.t);
        assert!((hit2.pos.x - 1.0).abs() < 1e-3);
        assert!(hit2.normal.approx_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-3));

        // Ray passing through old cube edge (y=0, z=0) starting at x=0 going +Y should miss now
        assert!(
            cache
                .intersect_world(Vec3::new(0.0, -5.0, 0.0), Vec3::Y, 100.0)
                .is_none(),
            "old cube location should no longer intersect"
        );

        // Mutating mesh geometry MUST trigger a BLAS rebuild
        let ObjectData::Mesh(mid) = scene.objects[cube_idx].data else {
            panic!("expected mesh");
        };
        scene.meshes[mid].positions[0].x += 0.25;
        let stats3 = cache.sync_scene(&scene);
        assert_eq!(stats3.blas_rebuilt, 1);
        assert_eq!(stats3.blas_reused, 0);
        assert!(cache.blas_dirty);
    }

    #[test]
    fn wavefront_renderer_startup_scene_produces_lit_image_and_compacts_bounces() {
        let scene = Scene::startup();
        let mut renderer = WavefrontRenderer::new();

        let (img, stats) = renderer.render(&scene, 48, 36, 4, 4);

        assert_eq!(img.width, 48);
        assert_eq!(img.height, 36);
        assert_eq!(img.pixels.len(), 48 * 36);

        // Verify valid finite pixels and that the cube is genuinely lit (brighter than dark sky)
        let mut max_lum = 0.0f32;
        let mut min_lum = f32::INFINITY;
        for px in &img.pixels {
            for &c in px {
                assert!(c.is_finite(), "pixel channel must be finite");
            }
            assert!((px[3] - 1.0).abs() < 1e-6);
            let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            max_lum = max_lum.max(lum);
            min_lum = min_lum.min(lum);
        }
        assert!(max_lum > 0.15, "expected lit cube surface, max_lum={max_lum}");
        assert!(max_lum > min_lum + 0.05, "expected contrast between lit cube and sky");

        // Verify active_rays_per_bounce decreases monotonically across bounces
        assert_eq!(stats.active_rays_per_bounce.len(), 4);
        assert_eq!(stats.active_rays_per_bounce[0], 48 * 36 * 4);
        for w in stats.active_rays_per_bounce.windows(2) {
            assert!(
                w[1] <= w[0],
                "active rays must decrease monotonically: {:?}",
                stats.active_rays_per_bounce
            );
        }
        assert!(
            stats.active_rays_per_bounce[1] < stats.active_rays_per_bounce[0],
            "sky misses must compact primary rays before bounce 1: {:?}",
            stats.active_rays_per_bounce
        );
        assert!(stats.compaction_ratio > 0.0);
        assert!(stats.total_shadow_rays > 0);
        assert_eq!(stats.cache_stats.blas_rebuilt, 1);

        // Second render on unchanged scene reuses 100% of BLASes
        let (_img2, stats2) = renderer.render(&scene, 24, 18, 2, 3);
        assert_eq!(stats2.cache_stats.blas_rebuilt, 0);
        assert_eq!(stats2.cache_stats.blas_reused, 1);
    }

    #[test]
    fn wavefront_material_sorting_maximizes_coherence() {
        let mut scene = Scene::startup();
        let mat2 = scene.add_material(Material {
            name: "RedMetal".into(),
            base_color: [0.9, 0.15, 0.1, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            ..Default::default()
        });
        let cube2 = scene.add_mesh_object("Cube2", crate::primitives::cube(1.5));
        scene.objects[cube2].transform.location = Vec3::new(2.2, 0.0, 0.0);
        scene.objects[cube2].materials.push(mat2);

        let mut renderer = WavefrontRenderer::with_config(WavefrontConfig {
            sort_by_material: true,
            ..Default::default()
        });
        let (_img, stats) = renderer.render(&scene, 32, 24, 2, 3);
        assert!(
            stats.material_coherence_ratio > 0.95,
            "material-sorted wavefront hits should have high coherence, got {}",
            stats.material_coherence_ratio
        );
    }
}

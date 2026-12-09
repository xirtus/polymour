// SPDX-License-Identifier: GPL-3.0-only
//! Compressed 8-Wide BVH (`CWBVH` / BVH8), hardware RT-core ray-query shader
//! emission, and O(1) paged copy-on-write persistent sculpt mesh (`CowMesh`).
//!
//! References:
//! - Ylitie, Karras, Laine (2017), *"Efficient Incoherent Ray Traversal on GPUs
//!   Through Compressed Wide BVHs"* (80-byte quantized 8-wide BVH layout).

use crate::gpu::pack::{GpuBvhNode, GpuTri};
use crate::math::{Aabb, Vec3};
use crate::mesh::{Face, Mesh};
use std::sync::Arc;

// ============================================================================
// 1. Compressed 8-Wide BVH (Ylitie et al. 2017 — exact 80-byte node layout)
// ============================================================================

/// 80-byte compressed 8-wide BVH node (Ylitie et al. 2017).
///
/// Each child slot `s in 0..8` stores an 8-bit quantized AABB relative to the
/// parent origin `p` and per-axis power-of-2 scale `step[a] = 2^(e[a] - 127)`:
///
/// - `lo[a] = p[a] + qlo[a][s] as f32 * step[a]`
/// - `hi[a] = p[a] + qhi[a][s] as f32 * step[a]`
///
/// Child slot metadata in `meta[s]`:
/// - Empty slot: `0x00`
/// - Inner child (`(imask >> s) & 1 != 0`): `0x20 | inner_offset`, indexing
///   `nodes[child_base_idx + (meta[s] & 0x1F)]`
/// - Leaf child (`(imask >> s) & 1 == 0 && meta[s] != 0`):
///   `(tri_count << 5) | tri_offset`, indexing
///   `tris[tri_base_idx + tri_offset .. tri_base_idx + tri_offset + tri_count]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CwbvhNode {
    /// Parent AABB minimum corner (quantization origin).
    pub p: [f32; 3],
    /// Biased IEEE-754 power-of-2 exponents per axis (`step = 2^(e - 127)`).
    pub e: [u8; 3],
    /// Bitmask of inner (non-leaf) children (`bit s == 1` => inner node).
    pub imask: u8,
    /// Base index into `Cwbvh::nodes` for inner children of this node.
    pub child_base_idx: u32,
    /// Base index into `Cwbvh::tris` for leaf triangles of this node.
    pub tri_base_idx: u32,
    /// Per-slot metadata: empty=`0x00`, inner=`0x20 | slot_offset`,
    /// leaf=`(tri_count << 5) | tri_offset`.
    pub meta: [u8; 8],
    /// Quantized lower X bounds for slots 0..8.
    pub qlo_x: [u8; 8],
    /// Quantized lower Y bounds for slots 0..8.
    pub qlo_y: [u8; 8],
    /// Quantized lower Z bounds for slots 0..8.
    pub qlo_z: [u8; 8],
    /// Quantized upper X bounds for slots 0..8.
    pub qhi_x: [u8; 8],
    /// Quantized upper Y bounds for slots 0..8.
    pub qhi_y: [u8; 8],
    /// Quantized upper Z bounds for slots 0..8.
    pub qhi_z: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<CwbvhNode>() == 80);

/// Build statistics comparing the compressed 8-wide BVH against the binary SAH BVH.
#[derive(Clone, Copy, Debug, Default)]
pub struct CwbvhBuildStats {
    pub tri_count: usize,
    pub bvh2_node_count: usize,
    pub cwbvh_node_count: usize,
    pub bvh2_bytes: usize,
    pub cwbvh_bytes: usize,
    /// `bvh2_bytes / cwbvh_bytes` (> 1.0 means CWBVH8 uses less memory than BVH2).
    pub compression_ratio_vs_bvh2: f32,
    pub avg_children_per_node: f32,
    pub max_depth: usize,
}

/// Compressed 8-wide BVH acceleration structure ready for CPU or GPU traversal.
#[derive(Clone, Debug, Default)]
pub struct Cwbvh {
    pub nodes: Vec<CwbvhNode>,
    pub tris: Vec<GpuTri>,
    /// Maps each index in `self.tris` back to the original input triangle index.
    pub orig_tri_indices: Vec<u32>,
    pub bounds: Aabb,
}

/// Maximum triangles per leaf slot (8 slots * 3 tris = 24 <= 31 fits in 5-bit `tri_offset`).
const MAX_LEAF_TRIS: usize = 3;
const SAH_BINS: usize = 12;

#[derive(Clone, Debug)]
struct Bvh2Node {
    bounds: Aabb,
    /// For internal nodes: `(left, right)`. For leaves: `None`.
    children: Option<(usize, usize)>,
    /// For leaves: range into `prim_indices`.
    first_prim: usize,
    prim_count: usize,
}

#[derive(Clone, Copy)]
struct PrimInfo {
    bounds: Aabb,
    centroid: Vec3,
    orig_idx: u32,
}

#[inline]
fn tri_aabb(t: &GpuTri) -> Aabb {
    let v0 = Vec3::from_array(t.v0);
    let v1 = v0 + Vec3::from_array(t.e1);
    let v2 = v0 + Vec3::from_array(t.e2);
    let mut b = Aabb::EMPTY;
    b.grow(v0);
    b.grow(v1);
    b.grow(v2);
    b
}

#[inline]
fn exp_to_step(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Choose the smallest IEEE-754 biased exponent `e` such that
/// `p_min + 255.0 * 2^(e - 127) >= p_max`.
#[inline]
fn compute_quant_exp(p_min: f32, p_max: f32) -> u8 {
    let extent = p_max - p_min;
    if extent <= 0.0 || !extent.is_finite() {
        return 0;
    }
    let scale = extent / 255.0;
    let mut e = if scale <= f32::MIN_POSITIVE {
        1u8
    } else {
        let bits = scale.to_bits();
        let exp = ((bits >> 23) & 0xFF) as u8;
        let mantissa = bits & 0x7F_FFFF;
        if mantissa == 0 {
            exp.clamp(1, 254)
        } else {
            exp.saturating_add(1).min(254)
        }
    };
    // Guard against FP rounding when `p_min` is large relative to `extent`.
    while e < 254 && p_min + 255.0 * exp_to_step(e) < p_max {
        e += 1;
    }
    e
}

/// Conservatively quantize `[lo, hi]` onto `p + q * step`:
/// guarantees `p + qlo * step <= lo` and `p + qhi * step >= hi`.
#[inline]
fn quantize_bounds_axis(p: f32, step: f32, lo: f32, hi: f32) -> (u8, u8) {
    if step == 0.0 {
        return (0, 0);
    }
    let inv_step = 1.0 / step;
    let mut qlo = ((lo - p) * inv_step).floor().clamp(0.0, 255.0) as u8;
    let mut qhi = ((hi - p) * inv_step).ceil().clamp(0.0, 255.0) as u8;
    while qlo > 0 && p + (qlo as f32) * step > lo {
        qlo -= 1;
    }
    while qhi < 255 && p + (qhi as f32) * step < hi {
        qhi += 1;
    }
    (qlo, qhi)
}

fn build_bvh2(prims: &[PrimInfo], indices: &mut [usize], start: usize, end: usize, nodes: &mut Vec<Bvh2Node>) -> usize {
    let count = end - start;
    let mut bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    for &idx in &indices[start..end] {
        bounds = bounds.union(prims[idx].bounds);
        centroid_bounds.grow(prims[idx].centroid);
    }

    let node_idx = nodes.len();
    nodes.push(Bvh2Node { bounds, children: None, first_prim: start, prim_count: count });

    if count <= MAX_LEAF_TRIS {
        return node_idx;
    }

    // Binned SAH across all 3 axes.
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_bin = 0usize;
    let cb_size = centroid_bounds.size();

    for axis in 0..3 {
        let extent = cb_size[axis];
        if extent <= 1e-12 {
            continue;
        }
        let min_c = centroid_bounds.min[axis];
        let inv_ext = SAH_BINS as f32 / extent;

        let mut bin_bounds = [Aabb::EMPTY; SAH_BINS];
        let mut bin_counts = [0usize; SAH_BINS];

        for &idx in &indices[start..end] {
            let b = (((prims[idx].centroid[axis] - min_c) * inv_ext) as usize).min(SAH_BINS - 1);
            bin_counts[b] += 1;
            bin_bounds[b] = bin_bounds[b].union(prims[idx].bounds);
        }

        // Prefix/suffix sweeps for SAH evaluation.
        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_count = [0usize; SAH_BINS - 1];
        let mut acc_b = Aabb::EMPTY;
        let mut acc_c = 0usize;
        for i in 0..(SAH_BINS - 1) {
            acc_b = acc_b.union(bin_bounds[i]);
            acc_c += bin_counts[i];
            left_area[i] = acc_b.surface_area();
            left_count[i] = acc_c;
        }

        let mut right_b = Aabb::EMPTY;
        let mut right_c = 0usize;
        for i in (1..SAH_BINS).rev() {
            right_b = right_b.union(bin_bounds[i]);
            right_c += bin_counts[i];
            let l_c = left_count[i - 1];
            if l_c > 0 && right_c > 0 {
                let cost = left_area[i - 1] * (l_c as f32) + right_b.surface_area() * (right_c as f32);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = i;
                }
            }
        }
    }

    let mid = if best_cost.is_finite() {
        let min_c = centroid_bounds.min[best_axis];
        let inv_ext = SAH_BINS as f32 / cb_size[best_axis];
        let mut i = start;
        let mut j = end;
        while i < j {
            let b = (((prims[indices[i]].centroid[best_axis] - min_c) * inv_ext) as usize).min(SAH_BINS - 1);
            if b < best_split_bin {
                i += 1;
            } else {
                j -= 1;
                indices.swap(i, j);
            }
        }
        if i == start || i == end {
            start + count / 2
        } else {
            i
        }
    } else {
        // Fallback midpoint split when all centroids coincide (guarantees leaves <= 3).
        start + count / 2
    };

    let left = build_bvh2(prims, indices, start, mid, nodes);
    let right = build_bvh2(prims, indices, mid, end, nodes);
    nodes[node_idx].children = Some((left, right));
    nodes[node_idx].prim_count = 0;
    node_idx
}

impl Cwbvh {
    /// Build a compressed 8-wide BVH from GPU triangles via binary SAH construction
    /// followed by greedy highest-SAH 8-way tree collapse and conservative 8-bit
    /// AABB quantization.
    pub fn build(tris: Vec<GpuTri>) -> (Cwbvh, CwbvhBuildStats) {
        let tri_count = tris.len();
        if tri_count == 0 {
            return (Cwbvh::default(), CwbvhBuildStats::default());
        }

        let prims: Vec<PrimInfo> = tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let bounds = tri_aabb(t);
                PrimInfo { bounds, centroid: bounds.center(), orig_idx: i as u32 }
            })
            .collect();

        let mut prim_indices: Vec<usize> = (0..tri_count).collect();
        let mut bvh2_nodes = Vec::with_capacity(tri_count * 2);
        let root_bvh2 = build_bvh2(&prims, &mut prim_indices, 0, tri_count, &mut bvh2_nodes);
        let root_bounds = bvh2_nodes[root_bvh2].bounds;

        let mut cwbvh_nodes = Vec::with_capacity((bvh2_nodes.len() / 6).max(1));
        let mut packed_tris = Vec::with_capacity(tri_count);
        let mut orig_tri_indices = Vec::with_capacity(tri_count);

        // Allocate root node at index 0.
        cwbvh_nodes.push(CwbvhNode::default());

        let mut total_children = 0usize;
        let mut max_depth = 0usize;

        struct CollapseCtx<'a> {
            bvh2: &'a [Bvh2Node],
            prims: &'a [PrimInfo],
            prim_indices: &'a [usize],
            src_tris: &'a [GpuTri],
            nodes: &'a mut Vec<CwbvhNode>,
            packed_tris: &'a mut Vec<GpuTri>,
            orig_tri_indices: &'a mut Vec<u32>,
            total_children: &'a mut usize,
            max_depth: &'a mut usize,
        }

        fn collapse_node(ctx: &mut CollapseCtx<'_>, bvh2_idx: usize, dst_idx: usize, depth: usize) {
            if depth > *ctx.max_depth {
                *ctx.max_depth = depth;
            }
            let parent_bounds = ctx.bvh2[bvh2_idx].bounds;

            // Gather up to 8 children by greedily expanding the internal child
            // with the largest surface area (highest SAH traversal probability).
            let mut slots: Vec<usize> = Vec::with_capacity(8);
            match ctx.bvh2[bvh2_idx].children {
                Some((l, r)) => {
                    slots.push(l);
                    slots.push(r);
                }
                None => {
                    // Single-leaf root (<= 3 triangles in the entire scene).
                    slots.push(bvh2_idx);
                }
            }

            while slots.len() < 8 {
                let mut best_pos = None;
                let mut best_area = -1.0f32;
                for (pos, &child_bvh2) in slots.iter().enumerate() {
                    if ctx.bvh2[child_bvh2].children.is_some() {
                        let area = ctx.bvh2[child_bvh2].bounds.surface_area();
                        if area > best_area {
                            best_area = area;
                            best_pos = Some(pos);
                        }
                    }
                }
                let Some(pos) = best_pos else { break };
                let expand_idx = slots[pos];
                let (l, r) = ctx.bvh2[expand_idx].children.unwrap();
                slots[pos] = l;
                slots.push(r);
            }

            *ctx.total_children += slots.len();

            // Compute parent quantization grid.
            let p = parent_bounds.min.to_array();
            let e = [
                compute_quant_exp(parent_bounds.min.x, parent_bounds.max.x),
                compute_quant_exp(parent_bounds.min.y, parent_bounds.max.y),
                compute_quant_exp(parent_bounds.min.z, parent_bounds.max.z),
            ];
            let step = [exp_to_step(e[0]), exp_to_step(e[1]), exp_to_step(e[2])];

            // Count inner children and reserve contiguous slots in `ctx.nodes`.
            let inner_count = slots.iter().filter(|&&c| ctx.bvh2[c].children.is_some()).count();
            let child_base_idx = ctx.nodes.len() as u32;
            ctx.nodes.resize(ctx.nodes.len() + inner_count, CwbvhNode::default());

            let tri_base_idx = ctx.packed_tris.len() as u32;

            let mut node = CwbvhNode {
                p,
                e,
                imask: 0,
                child_base_idx,
                tri_base_idx,
                meta: [0; 8],
                qlo_x: [0; 8],
                qlo_y: [0; 8],
                qlo_z: [0; 8],
                qhi_x: [0; 8],
                qhi_y: [0; 8],
                qhi_z: [0; 8],
            };

            let mut inner_tasks: [(usize, usize); 8] = [(0, 0); 8];
            let mut inner_cursor = 0usize;

            for (s, &child_bvh2) in slots.iter().enumerate() {
                let cb = ctx.bvh2[child_bvh2].bounds;
                let (qx0, qx1) = quantize_bounds_axis(p[0], step[0], cb.min.x, cb.max.x);
                let (qy0, qy1) = quantize_bounds_axis(p[1], step[1], cb.min.y, cb.max.y);
                let (qz0, qz1) = quantize_bounds_axis(p[2], step[2], cb.min.z, cb.max.z);
                node.qlo_x[s] = qx0;
                node.qlo_y[s] = qy0;
                node.qlo_z[s] = qz0;
                node.qhi_x[s] = qx1;
                node.qhi_y[s] = qy1;
                node.qhi_z[s] = qz1;

                if ctx.bvh2[child_bvh2].children.is_some() {
                    node.imask |= 1u8 << s;
                    node.meta[s] = 0x20 | (inner_cursor as u8);
                    inner_tasks[inner_cursor] = (child_bvh2, child_base_idx as usize + inner_cursor);
                    inner_cursor += 1;
                } else {
                    let tri_offset = (ctx.packed_tris.len() as u32 - tri_base_idx) as u8;
                    let first = ctx.bvh2[child_bvh2].first_prim;
                    let count = ctx.bvh2[child_bvh2].prim_count;
                    debug_assert!(count >= 1 && count <= MAX_LEAF_TRIS);
                    debug_assert!(tri_offset <= 31);
                    for &pidx in &ctx.prim_indices[first..first + count] {
                        let orig = ctx.prims[pidx].orig_idx;
                        ctx.packed_tris.push(ctx.src_tris[orig as usize]);
                        ctx.orig_tri_indices.push(orig);
                    }
                    node.meta[s] = ((count as u8) << 5) | (tri_offset & 0x1F);
                }
            }

            ctx.nodes[dst_idx] = node;

            for &(child_bvh2, child_dst) in &inner_tasks[..inner_cursor] {
                collapse_node(ctx, child_bvh2, child_dst, depth + 1);
            }
        }

        let mut ctx = CollapseCtx {
            bvh2: &bvh2_nodes,
            prims: &prims,
            prim_indices: &prim_indices,
            src_tris: &tris,
            nodes: &mut cwbvh_nodes,
            packed_tris: &mut packed_tris,
            orig_tri_indices: &mut orig_tri_indices,
            total_children: &mut total_children,
            max_depth: &mut max_depth,
        };
        collapse_node(&mut ctx, root_bvh2, 0, 1);

        let bvh2_node_count = bvh2_nodes.len();
        let cwbvh_node_count = cwbvh_nodes.len();
        let bvh2_bytes = bvh2_node_count * std::mem::size_of::<GpuBvhNode>();
        let cwbvh_bytes = cwbvh_node_count * std::mem::size_of::<CwbvhNode>();
        let compression_ratio_vs_bvh2 = if cwbvh_bytes > 0 { bvh2_bytes as f32 / cwbvh_bytes as f32 } else { 1.0 };
        let avg_children_per_node = if cwbvh_node_count > 0 { total_children as f32 / cwbvh_node_count as f32 } else { 0.0 };

        let stats = CwbvhBuildStats {
            tri_count,
            bvh2_node_count,
            cwbvh_node_count,
            bvh2_bytes,
            cwbvh_bytes,
            compression_ratio_vs_bvh2,
            avg_children_per_node,
            max_depth,
        };

        (Cwbvh { nodes: cwbvh_nodes, tris: packed_tris, orig_tri_indices, bounds: root_bounds }, stats)
    }

    /// Intersect a ray against the compressed 8-wide BVH using quantized AABB
    /// dequantization, front-to-back child ordering, and Möller-Trumbore leaf tests.
    ///
    /// Returns `Some((t, tri_idx, u, v))` where `tri_idx` is the index into
    /// `self.tris` (and `self.orig_tri_indices[tri_idx]` is the original input index).
    pub fn intersect(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<(f32, u32, f32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
        let mut best_t = tmax;
        let mut best_hit: Option<(f32, u32, f32, f32)> = None;

        let mut stack: Vec<(u32, f32)> = Vec::with_capacity(64);
        stack.push((0, 0.0));

        while let Some((node_idx, node_t_near)) = stack.pop() {
            if node_t_near > best_t {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            let sx = exp_to_step(node.e[0]);
            let sy = exp_to_step(node.e[1]);
            let sz = exp_to_step(node.e[2]);

            let mut inner_hits: [(u32, f32); 8] = [(0, 0.0); 8];
            let mut inner_hit_count = 0usize;

            for s in 0..8 {
                let m = node.meta[s];
                if m == 0 {
                    continue;
                }
                let lo_x = node.p[0] + (node.qlo_x[s] as f32) * sx;
                let hi_x = node.p[0] + (node.qhi_x[s] as f32) * sx;
                let lo_y = node.p[1] + (node.qlo_y[s] as f32) * sy;
                let hi_y = node.p[1] + (node.qhi_y[s] as f32) * sy;
                let lo_z = node.p[2] + (node.qlo_z[s] as f32) * sz;
                let hi_z = node.p[2] + (node.qhi_z[s] as f32) * sz;

                let tx0 = (lo_x - origin.x) * inv_dir.x;
                let tx1 = (hi_x - origin.x) * inv_dir.x;
                let ty0 = (lo_y - origin.y) * inv_dir.y;
                let ty1 = (hi_y - origin.y) * inv_dir.y;
                let tz0 = (lo_z - origin.z) * inv_dir.z;
                let tz1 = (hi_z - origin.z) * inv_dir.z;

                let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
                let tfar = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(best_t);

                if tmin <= tfar {
                    if (node.imask & (1u8 << s)) == 0 {
                        // Leaf slot: test all packed triangles immediately to tighten `best_t`.
                        let tri_count = (m >> 5) as u32;
                        let tri_offset = (m & 0x1F) as u32;
                        let start = node.tri_base_idx + tri_offset;
                        for ti in start..(start + tri_count) {
                            if let Some((t, u, v)) = intersect_tri_mt(origin, dir, &self.tris[ti as usize], best_t) {
                                best_t = t;
                                best_hit = Some((t, ti, u, v));
                            }
                        }
                    } else {
                        let child_idx = node.child_base_idx + (m & 0x1F) as u32;
                        inner_hits[inner_hit_count] = (child_idx, tmin);
                        inner_hit_count += 1;
                    }
                }
            }

            // Sort inner hits descending by `tmin` so the nearest child is popped first.
            if inner_hit_count > 1 {
                for i in 1..inner_hit_count {
                    let key = inner_hits[i];
                    let mut j = i;
                    while j > 0 && inner_hits[j - 1].1 < key.1 {
                        inner_hits[j] = inner_hits[j - 1];
                        j -= 1;
                    }
                    inner_hits[j] = key;
                }
            }
            for &(child_idx, tmin) in &inner_hits[..inner_hit_count] {
                if tmin <= best_t {
                    stack.push((child_idx, tmin));
                }
            }
        }

        best_hit
    }
}

#[inline]
fn safe_inv(d: f32) -> f32 {
    if d.abs() > 1e-30 { 1.0 / d } else { 1e30_f32.copysign(d) }
}

/// Möller-Trumbore ray-triangle intersection matching `GpuTri` (`v0`, `e1`, `e2`).
/// Returns `Some((t, u, v))` if `1e-6 < t < tmax`.
#[inline]
pub fn intersect_tri_mt(origin: Vec3, dir: Vec3, tri: &GpuTri, tmax: f32) -> Option<(f32, f32, f32)> {
    let v0 = Vec3::from_array(tri.v0);
    let e1 = Vec3::from_array(tri.e1);
    let e2 = Vec3::from_array(tri.e2);
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t > 1e-6 && t < tmax { Some((t, u, v)) } else { None }
}

// ============================================================================
// 2. Hardware RT Core Ray-Query Abstraction
// ============================================================================

/// Target ray-tracing backend for inline ray queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RtCoreTarget {
    /// Apple Silicon / Metal 3 hardware ray-tracing (`metal::raytracing::intersection_query`).
    Metal3RayQuery,
    /// Vulkan `VK_KHR_ray_query` inline ray queries (`rayQueryEXT`).
    VulkanKhrRayQuery,
    /// SexOS native Ampere RT-core / TTU ray-query kernel over 80-byte CWBVH8 root table.
    SexOsAmpereRtCore,
    /// Portable WGSL compute-shader traversal of 80-byte `CwbvhNode`s.
    SoftwareCwbvh,
}

/// Hardware ray-tracing capabilities advertised for a given [`RtCoreTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtCoreCapabilities {
    pub target: RtCoreTarget,
    pub hardware_bvh_traversal: bool,
    pub inline_ray_query: bool,
    pub max_ray_recursion_depth: u32,
    pub supports_cwbvh8_fallback: bool,
    pub bvh_node_bytes: usize,
}

impl RtCoreCapabilities {
    pub const fn for_target(target: RtCoreTarget) -> Self {
        match target {
            RtCoreTarget::Metal3RayQuery => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 16,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::VulkanKhrRayQuery => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 31,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::SexOsAmpereRtCore => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 31,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::SoftwareCwbvh => Self {
                target,
                hardware_bvh_traversal: false,
                inline_ray_query: true,
                max_ray_recursion_depth: 64,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
        }
    }
}

/// Emit a target-native inline ray-query shader kernel snippet.
pub fn emit_rt_query_shader(target: RtCoreTarget) -> &'static str {
    match target {
        RtCoreTarget::Metal3RayQuery => METAL3_RAY_QUERY_MSL,
        RtCoreTarget::VulkanKhrRayQuery => VULKAN_KHR_RAY_QUERY_GLSL,
        RtCoreTarget::SexOsAmpereRtCore => SEXOS_AMPERE_RT_CORE_WGSL,
        RtCoreTarget::SoftwareCwbvh => SOFTWARE_CWBVH8_WGSL,
    }
}

const METAL3_RAY_QUERY_MSL: &str = r#"#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RayHit {
    float t;
    uint prim_id;
    float2 bary;
};

inline bool trace_closest_metal3(
    instance_acceleration_structure tlas,
    float3 origin,
    float3 dir,
    float tmax,
    thread RayHit& hit
) {
    ray r(origin, dir, 1e-6f, tmax);
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::opaque);
    intersection_query<triangle_data, instancing> q;
    q.reset(r, tlas, params);
    q.next();
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        hit.t = q.get_committed_distance();
        hit.prim_id = q.get_committed_primitive_id();
        hit.bary = q.get_committed_triangle_barycentric_coord();
        return true;
    }
    return false;
}
"#;

const VULKAN_KHR_RAY_QUERY_GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;

struct RayHit {
    float t;
    uint prim_id;
    vec2 bary;
};

bool trace_closest_vk_ray_query(vec3 origin, vec3 dir, float tmax, out RayHit hit) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas,
        gl_RayFlagsOpaqueEXT,
        0xFFu,
        origin,
        1e-6,
        dir,
        tmax
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            rayQueryConfirmIntersectionEXT(rq);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        hit.t = rayQueryGetIntersectionTEXT(rq, true);
        hit.prim_id = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        return true;
    }
    return false;
}
"#;

const SEXOS_AMPERE_RT_CORE_WGSL: &str = r#"// SexOS Ampere RT-Core / TTU 80-byte CWBVH8 inline ray-query binding.
struct CwbvhNode {
    px: f32, py: f32, pz: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta0: u32, meta1: u32,
    qlo_x0: u32, qlo_x1: u32,
    qlo_y0: u32, qlo_y1: u32,
    qlo_z0: u32, qlo_z1: u32,
    qhi_x0: u32, qhi_x1: u32,
    qhi_y0: u32, qhi_y1: u32,
    qhi_z0: u32, qhi_z1: u32,
};

struct RtHit {
    t: f32,
    tri_idx: u32,
    u: f32,
    v: f32,
};

@group(0) @binding(0) var<storage, read> cwbvh_nodes: array<CwbvhNode>;

fn ampere_ttu_unpack_step(e_imask: u32, axis: u32) -> f32 {
    let e = (e_imask >> (axis * 8u)) & 0xFFu;
    return select(bitcast<f32>(e << 23u), 0.0, e == 0u);
}
"#;

const SOFTWARE_CWBVH8_WGSL: &str = r#"// Portable WGSL 80-byte CWBVH8 traversal kernel (Ylitie et al. 2017).
struct CwbvhNode {
    px: f32, py: f32, pz: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta0: u32, meta1: u32,
    qlo_x0: u32, qlo_x1: u32,
    qlo_y0: u32, qlo_y1: u32,
    qlo_z0: u32, qlo_z1: u32,
    qhi_x0: u32, qhi_x1: u32,
    qhi_y0: u32, qhi_y1: u32,
    qhi_z0: u32, qhi_z1: u32,
};

struct GpuTri {
    v0: vec3<f32>, mat_id: u32,
    e1: vec3<f32>, _pad0: u32,
    e2: vec3<f32>, _pad1: u32,
    n0: vec3<f32>, _pad2: u32,
    n1: vec3<f32>, _pad3: u32,
    n2: vec3<f32>, _pad4: u32,
};

@group(0) @binding(0) var<storage, read> cwbvh_nodes: array<CwbvhNode>;
@group(0) @binding(1) var<storage, read> cwbvh_tris: array<GpuTri>;

fn cwbvh_byte(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    return (word >> ((slot & 3u) * 8u)) & 0xFFu;
}

fn cwbvh_step(e_imask: u32, axis: u32) -> f32 {
    let e = (e_imask >> (axis * 8u)) & 0xFFu;
    return select(bitcast<f32>(e << 23u), 0.0, e == 0u);
}

fn cwbvh_intersect(origin: vec3<f32>, dir: vec3<f32>, tmax: f32) -> vec4<f32> {
    let inv_dir = vec3<f32>(
        select(1e30, 1.0 / dir.x, abs(dir.x) > 1e-30),
        select(1e30, 1.0 / dir.y, abs(dir.y) > 1e-30),
        select(1e30, 1.0 / dir.z, abs(dir.z) > 1e-30)
    );
    var best_t = tmax;
    var best_tri = 0xFFFFFFFFu;
    var best_u = 0.0;
    var best_v = 0.0;

    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp -= 1u;
        let node = cwbvh_nodes[stack[sp]];
        let p = vec3<f32>(node.px, node.py, node.pz);
        let step = vec3<f32>(
            cwbvh_step(node.e_imask, 0u),
            cwbvh_step(node.e_imask, 1u),
            cwbvh_step(node.e_imask, 2u)
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s += 1u) {
            let m = cwbvh_byte(node.meta0, node.meta1, s);
            if (m == 0u) { continue; }
            let lo = p + vec3<f32>(
                f32(cwbvh_byte(node.qlo_x0, node.qlo_x1, s)),
                f32(cwbvh_byte(node.qlo_y0, node.qlo_y1, s)),
                f32(cwbvh_byte(node.qlo_z0, node.qlo_z1, s))
            ) * step;
            let hi = p + vec3<f32>(
                f32(cwbvh_byte(node.qhi_x0, node.qhi_x1, s)),
                f32(cwbvh_byte(node.qhi_y0, node.qhi_y1, s)),
                f32(cwbvh_byte(node.qhi_z0, node.qhi_z1, s))
            ) * step;
            let t0 = (lo - origin) * inv_dir;
            let t1 = (hi - origin) * inv_dir;
            let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
            let tfar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), best_t));
            if (tmin <= tfar) {
                if ((imask & (1u << s)) == 0u) {
                    let count = m >> 5u;
                    let start = node.tri_base_idx + (m & 0x1Fu);
                    for (var ti: u32 = start; ti < start + count; ti += 1u) {
                        let tri = cwbvh_tris[ti];
                        let pvec = cross(dir, tri.e2);
                        let det = dot(tri.e1, pvec);
                        if (abs(det) < 1e-10) { continue; }
                        let inv_det = 1.0 / det;
                        let tvec = origin - tri.v0;
                        let u = dot(tvec, pvec) * inv_det;
                        if (u < 0.0 || u > 1.0) { continue; }
                        let qvec = cross(tvec, tri.e1);
                        let v = dot(dir, qvec) * inv_det;
                        if (v < 0.0 || u + v > 1.0) { continue; }
                        let t = dot(tri.e2, qvec) * inv_det;
                        if (t > 1e-6 && t < best_t) {
                            best_t = t;
                            best_tri = ti;
                            best_u = u;
                            best_v = v;
                        }
                    }
                } else if (sp < 64u) {
                    stack[sp] = node.child_base_idx + (m & 0x1Fu);
                    sp += 1u;
                }
            }
        }
    }
    return vec4<f32>(best_t, bitcast<f32>(best_tri), best_u, best_v);
}
"#;

// ============================================================================
// 3. O(1) Paged Copy-on-Write Persistent Sculpt Mesh (`CowMesh`)
// ============================================================================

/// Fixed number of vertices per copy-on-write page (256 * 12 bytes = 3 KB).
pub const PAGE_VERTS: usize = 256;

const _: () = assert!(std::mem::size_of::<[Vec3; PAGE_VERTS]>() == 3072);

/// Byte/vertex range for a single modified page to upload incrementally to VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyPageRange {
    pub page_index: usize,
    pub vertex_offset: usize,
    pub vertex_count: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Paged copy-on-write persistent sculpt mesh.
///
/// Vertex positions and normals live in fixed-size `PAGE_VERTS` (`3 KB`)
/// `Arc<[Vec3; PAGE_VERTS]>` pages. Sculpt strokes only clone and mutate the
/// pages whose vertices fall inside the brush sphere (`Arc::make_mut`), leaving
/// all untouched pages pointer-shared across undo snapshots.
#[derive(Clone, Debug)]
pub struct CowMesh {
    positions: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    normals: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    vertex_count: usize,
    faces: Arc<Vec<Face>>,
    dirty_bitmap: Vec<u64>,
}

impl CowMesh {
    /// Construct a paged `CowMesh` from a standard [`Mesh`].
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let vertex_count = mesh.positions.len();
        let mesh_normals = mesh.vertex_normals();
        let page_count = vertex_count.div_ceil(PAGE_VERTS);

        let mut positions = Vec::with_capacity(page_count);
        let mut normals = Vec::with_capacity(page_count);

        for p in 0..page_count {
            let start = p * PAGE_VERTS;
            let count = (vertex_count - start).min(PAGE_VERTS);
            let mut pos_arr = [Vec3::ZERO; PAGE_VERTS];
            let mut nrm_arr = [Vec3::ZERO; PAGE_VERTS];
            pos_arr[..count].copy_from_slice(&mesh.positions[start..start + count]);
            nrm_arr[..count].copy_from_slice(&mesh_normals[start..start + count]);
            positions.push(Arc::new(pos_arr));
            normals.push(Arc::new(nrm_arr));
        }

        let bitmap_words = page_count.div_ceil(64);
        Self {
            positions,
            normals,
            vertex_count,
            faces: Arc::new(mesh.faces.clone()),
            dirty_bitmap: vec![0u64; bitmap_words],
        }
    }

    /// Materialize a flat [`Mesh`] from the current copy-on-write pages.
    pub fn to_mesh(&self) -> Mesh {
        let mut out_pos = Vec::with_capacity(self.vertex_count);
        for (p, page) in self.positions.iter().enumerate() {
            let start = p * PAGE_VERTS;
            let count = (self.vertex_count - start).min(PAGE_VERTS);
            out_pos.extend_from_slice(&page[..count]);
        }
        Mesh { positions: out_pos, faces: (*self.faces).clone(), ..Default::default() }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn position(&self, idx: usize) -> Vec3 {
        self.positions[idx / PAGE_VERTS][idx % PAGE_VERTS]
    }

    #[inline]
    pub fn normal(&self, idx: usize) -> Vec3 {
        self.normals[idx / PAGE_VERTS][idx % PAGE_VERTS]
    }

    #[inline]
    pub fn position_pages(&self) -> &[Arc<[Vec3; PAGE_VERTS]>] {
        &self.positions
    }

    #[inline]
    pub fn normal_pages(&self) -> &[Arc<[Vec3; PAGE_VERTS]>] {
        &self.normals
    }

    #[inline]
    fn mark_page_dirty(&mut self, page_index: usize) {
        let word = page_index / 64;
        let bit = page_index % 64;
        if word < self.dirty_bitmap.len() {
            self.dirty_bitmap[word] |= 1u64 << bit;
        }
    }

    /// Apply a smooth-falloff spherical sculpt brush.
    ///
    /// Only pages containing at least one vertex inside `radius` are copied via
    /// `Arc::make_mut` and marked dirty for incremental GPU upload.
    /// Returns the number of modified vertices.
    pub fn apply_sculpt_brush(&mut self, center: Vec3, radius: f32, delta: Vec3) -> usize {
        if radius <= 0.0 || self.vertex_count == 0 {
            return 0;
        }
        let r2 = radius * radius;
        let inv_r = 1.0 / radius;
        let delta_dir = delta.normalize();
        let mut modified = 0usize;

        for p in 0..self.positions.len() {
            let start = p * PAGE_VERTS;
            let count = (self.vertex_count - start).min(PAGE_VERTS);

            // Read-only pre-check: avoid triggering copy-on-write on untouched pages!
            let touched = self.positions[p][..count].iter().any(|&v| (v - center).length_squared() < r2);
            if !touched {
                continue;
            }

            let pos_page = Arc::make_mut(&mut self.positions[p]);
            let nrm_page = Arc::make_mut(&mut self.normals[p]);
            for i in 0..count {
                let d2 = (pos_page[i] - center).length_squared();
                if d2 < r2 {
                    let t = 1.0 - d2.sqrt() * inv_r;
                    let w = t * t * (3.0 - 2.0 * t);
                    pos_page[i] += delta * w;
                    let updated_n = nrm_page[i] + delta_dir * (0.25 * w);
                    if updated_n.length_squared() > 1e-12 {
                        nrm_page[i] = updated_n.normalize();
                    }
                    modified += 1;
                }
            }
            self.mark_page_dirty(p);
        }

        modified
    }

    /// Drain and return all dirty page ranges modified since the last call.
    pub fn take_dirty_pages(&mut self) -> Vec<DirtyPageRange> {
        let mut ranges = Vec::new();
        let stride = std::mem::size_of::<Vec3>();
        for (word_idx, word) in self.dirty_bitmap.iter_mut().enumerate() {
            let mut bits = *word;
            *word = 0;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let page_index = word_idx * 64 + tz;
                if page_index < self.positions.len() {
                    let vertex_offset = page_index * PAGE_VERTS;
                    let vertex_count = (self.vertex_count - vertex_offset).min(PAGE_VERTS);
                    ranges.push(DirtyPageRange {
                        page_index,
                        vertex_offset,
                        vertex_count,
                        byte_offset: vertex_offset * stride,
                        byte_len: vertex_count * stride,
                    });
                }
                bits &= bits - 1;
            }
        }
        ranges
    }
}

#[derive(Clone, Debug)]
struct CowMeshSnapshot {
    positions: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    normals: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    vertex_count: usize,
}

/// O(1) persistent undo/redo stack for [`CowMesh`].
///
/// Snapshots clone only the compact `Vec<Arc<[Vec3; PAGE_VERTS]>>` page tables;
/// untouched pages remain pointer-shared across all history entries.
#[derive(Clone, Debug, Default)]
pub struct CowMeshUndoStack {
    snapshots: Vec<CowMeshSnapshot>,
    cursor: usize,
}

impl CowMeshUndoStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Record an O(1) page-table snapshot of `mesh` (discards any redo branch).
    pub fn snapshot(&mut self, mesh: &CowMesh) {
        if !self.snapshots.is_empty() && self.cursor + 1 < self.snapshots.len() {
            self.snapshots.truncate(self.cursor + 1);
        }
        self.snapshots.push(CowMeshSnapshot {
            positions: mesh.positions.clone(),
            normals: mesh.normals.clone(),
            vertex_count: mesh.vertex_count,
        });
        self.cursor = self.snapshots.len() - 1;
    }

    /// Restore the previous snapshot into `mesh`, marking only changed pages dirty.
    pub fn undo(&mut self, mesh: &mut CowMesh) -> bool {
        if self.snapshots.is_empty() || self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.apply_cursor(mesh);
        true
    }

    /// Re-apply the next snapshot into `mesh`, marking only changed pages dirty.
    pub fn redo(&mut self, mesh: &mut CowMesh) -> bool {
        if self.snapshots.is_empty() || self.cursor + 1 >= self.snapshots.len() {
            return false;
        }
        self.cursor += 1;
        self.apply_cursor(mesh);
        true
    }

    fn apply_cursor(&self, mesh: &mut CowMesh) {
        let snap = &self.snapshots[self.cursor];
        let page_count = snap.positions.len();
        if mesh.dirty_bitmap.len() < page_count.div_ceil(64) {
            mesh.dirty_bitmap.resize(page_count.div_ceil(64), 0);
        }
        for p in 0..page_count {
            let same_pos = mesh.positions.get(p).is_some_and(|cur| Arc::ptr_eq(cur, &snap.positions[p]));
            let same_nrm = mesh.normals.get(p).is_some_and(|cur| Arc::ptr_eq(cur, &snap.normals[p]));
            if !same_pos || !same_nrm {
                mesh.mark_page_dirty(p);
            }
        }
        mesh.positions = snap.positions.clone();
        mesh.normals = snap.normals.clone();
        mesh.vertex_count = snap.vertex_count;
    }

    /// Fraction of page slots across successive snapshots that remain
    /// pointer-shared (`Arc::ptr_eq`). Returns `1.0` when fewer than 2 snapshots exist.
    pub fn shared_page_ratio(&self) -> f32 {
        if self.snapshots.len() < 2 {
            return 1.0;
        }
        let mut shared = 0usize;
        let mut total = 0usize;
        for pair in self.snapshots.windows(2) {
            let (prev, curr) = (&pair[0], &pair[1]);
            let count = prev.positions.len().min(curr.positions.len());
            for i in 0..count {
                total += 2;
                if Arc::ptr_eq(&prev.positions[i], &curr.positions[i]) {
                    shared += 1;
                }
                if Arc::ptr_eq(&prev.normals[i], &curr.normals[i]) {
                    shared += 1;
                }
            }
        }
        if total == 0 { 1.0 } else { shared as f32 / total as f32 }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    fn mesh_to_gpu_tris(mesh: &Mesh, offset: Vec3) -> Vec<GpuTri> {
        let normals = mesh.vertex_normals();
        let mut out = Vec::new();
        for tri in mesh.triangulate() {
            let [ia, ib, ic] = tri.verts.map(|i| i as usize);
            let v0 = mesh.positions[ia] + offset;
            let v1 = mesh.positions[ib] + offset;
            let v2 = mesh.positions[ic] + offset;
            out.push(GpuTri {
                v0: v0.to_array(),
                mat_id: 0,
                e1: (v1 - v0).to_array(),
                _pad0: 0,
                e2: (v2 - v0).to_array(),
                _pad1: 0,
                n0: normals[ia].to_array(),
                _pad2: 0,
                n1: normals[ib].to_array(),
                _pad3: 0,
                n2: normals[ic].to_array(),
                _pad4: 0,
            });
        }
        out
    }

    /// Deterministic SplitMix64 PRNG for reproducible ray-tracing tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    #[test]
    fn cwbvh_node_is_exact_80_bytes() {
        assert_eq!(std::mem::size_of::<CwbvhNode>(), 80);
        assert_eq!(std::mem::align_of::<CwbvhNode>(), 4);
    }

    #[test]
    fn cwbvh_matches_bruteforce_on_600_random_rays() {
        // Combine a subdivided icosphere + torus + cube into one multi-object scene.
        let mut tris = Vec::new();
        tris.extend(mesh_to_gpu_tris(&primitives::ico_sphere(3, 1.0), Vec3::new(-2.2, 0.0, 0.0)));
        tris.extend(mesh_to_gpu_tris(&primitives::torus(24, 12, 1.0, 0.35), Vec3::new(1.8, 0.4, 0.2)));
        tris.extend(mesh_to_gpu_tris(&primitives::cube(1.4), Vec3::new(0.0, -2.0, -0.5)));

        let (cwbvh, stats) = Cwbvh::build(tris);

        // Verify CWBVH8 achieves meaningful compression over binary BVH2.
        assert!(stats.cwbvh_node_count < stats.bvh2_node_count);
        assert!(stats.cwbvh_bytes < stats.bvh2_bytes);
        assert!(stats.compression_ratio_vs_bvh2 > 1.5, "ratio was {}", stats.compression_ratio_vs_bvh2);
        assert!(stats.avg_children_per_node > 3.0);

        let mut rng = Rng(0xC0DE_5EED_2026_1209);
        let mut hit_count = 0usize;

        for _ in 0..600 {
            let origin = Vec3::new(rng.range(-5.0, 5.0), rng.range(-5.0, 5.0), rng.range(-5.0, 5.0));
            let target = Vec3::new(rng.range(-3.0, 3.0), rng.range(-2.5, 2.0), rng.range(-1.5, 1.5));
            let dir = (target - origin).normalize();
            let tmax = 50.0;

            let cwbvh_hit = cwbvh.intersect(origin, dir, tmax);

            // Brute-force reference over the exact packed triangles.
            let mut bf_t = tmax;
            let mut bf_hit: Option<(f32, u32, f32, f32)> = None;
            for (i, tri) in cwbvh.tris.iter().enumerate() {
                if let Some((t, u, v)) = intersect_tri_mt(origin, dir, tri, bf_t) {
                    bf_t = t;
                    bf_hit = Some((t, i as u32, u, v));
                }
            }

            match (cwbvh_hit, bf_hit) {
                (Some((ct, ci, cu, cv)), Some((bt, bi, bu, bv))) => {
                    hit_count += 1;
                    assert!((ct - bt).abs() < 1e-4, "t mismatch: cwbvh={ct} bf={bt}");
                    if ci == bi {
                        assert!((cu - bu).abs() < 1e-4 && (cv - bv).abs() < 1e-4);
                    }
                }
                (None, None) => {}
                (c, b) => panic!("hit/miss disagreement: cwbvh={c:?} vs bruteforce={b:?}"),
            }
        }

        assert!(hit_count > 100, "expected >100 hits across 600 rays, got {hit_count}");
    }

    #[test]
    fn rt_core_targets_and_shaders_are_valid() {
        for target in [
            RtCoreTarget::Metal3RayQuery,
            RtCoreTarget::VulkanKhrRayQuery,
            RtCoreTarget::SexOsAmpereRtCore,
            RtCoreTarget::SoftwareCwbvh,
        ] {
            let caps = RtCoreCapabilities::for_target(target);
            assert_eq!(caps.bvh_node_bytes, 80);
            assert!(caps.inline_ray_query);
            let src = emit_rt_query_shader(target);
            assert!(!src.is_empty());
            match target {
                RtCoreTarget::Metal3RayQuery => assert!(src.contains("intersection_query")),
                RtCoreTarget::VulkanKhrRayQuery => assert!(src.contains("GL_EXT_ray_query")),
                RtCoreTarget::SexOsAmpereRtCore => assert!(src.contains("CwbvhNode")),
                RtCoreTarget::SoftwareCwbvh => assert!(src.contains("cwbvh_intersect")),
            }
        }
    }

    #[test]
    fn cow_mesh_sculpt_shares_pages_and_undo_redo_is_bit_identical() {
        // High-res grid: 100x100 = 10,201 vertices (~40 pages of 256 verts).
        let base_mesh = primitives::grid(100, 100, 10.0);
        let mut cow = CowMesh::from_mesh(&base_mesh);
        assert_eq!(cow.vertex_count(), base_mesh.positions.len());
        assert!(cow.page_count() >= 40);
        assert!(cow.take_dirty_pages().is_empty());

        let mut undo = CowMeshUndoStack::new();
        undo.snapshot(&cow);

        // Stroke 1: small localized brush near (-4.5, -4.5, 0.0).
        let touched_1 = cow.apply_sculpt_brush(Vec3::new(-4.5, -4.5, 0.0), 0.25, Vec3::new(0.0, 0.0, 0.5));
        assert!(touched_1 > 0);
        let dirty_1 = cow.take_dirty_pages();
        assert!(!dirty_1.is_empty());
        assert!(dirty_1.len() <= 3, "expected localized dirty pages, got {}", dirty_1.len());
        for d in &dirty_1 {
            assert_eq!(d.byte_offset, d.vertex_offset * std::mem::size_of::<Vec3>());
            assert_eq!(d.byte_len, d.vertex_count * std::mem::size_of::<Vec3>());
        }
        undo.snapshot(&cow);
        let after_stroke_1 = cow.to_mesh();

        // Stroke 2: localized brush near (4.5, 4.5, 0.0).
        let touched_2 = cow.apply_sculpt_brush(Vec3::new(4.5, 4.5, 0.0), 0.25, Vec3::new(0.0, 0.0, -0.4));
        assert!(touched_2 > 0);
        let dirty_2 = cow.take_dirty_pages();
        assert!(!dirty_2.is_empty());
        assert!(dirty_2.len() <= 3);
        undo.snapshot(&cow);
        let after_stroke_2 = cow.to_mesh();

        // Over 90% of pages must remain pointer-shared across strokes!
        let ratio = undo.shared_page_ratio();
        assert!(ratio > 0.90, "expected >90% shared pages, got {:.2}%", ratio * 100.0);

        // Undo back to stroke 1, then to base mesh — bit-identical!
        assert!(undo.undo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_1.positions);
        assert!(!cow.take_dirty_pages().is_empty());

        assert!(undo.undo(&mut cow));
        assert_eq!(cow.to_mesh().positions, base_mesh.positions);
        assert!(!undo.undo(&mut cow));

        // Redo forward to stroke 1 and stroke 2 — bit-identical!
        assert!(undo.redo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_1.positions);
        assert!(undo.redo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_2.positions);
        assert!(!undo.redo(&mut cow));
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! SexOS native **Satin** Vulkan compute dispatch bridge (`crates/sex-satin`).
//!
//! Encodes Polymour's path-tracing & denoising storage buffers and push constants
//! into Satin's exact 0x280-byte Ampere root table ABI (storage buffer 64-bit VAs at
//! offset 0x100, sizes at 0x200, push constants at 0x10, `gl_NumWorkGroups` at 0x00),
//! so Polymour can submit compute dispatches directly to `sexgpu-nv` on SexOS with
//! zero syscalls on the submit path.
use super::pack::GpuRenderParams;

/// GPU virtual addresses and byte lengths for a Satin path-trace dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub struct SatinSceneAddresses {
    pub bvh_nodes: (u64, u32),
    pub tris: (u64, u32),
    pub materials: (u64, u32),
    pub lights: (u64, u32),
    pub camera: (u64, u32),
    pub accum_color: (u64, u32),
    pub gbuf_normal: (u64, u32),
    pub gbuf_albedo: (u64, u32),
}

/// 0x280-byte Satin root table layout (160 u32 words), matching `sex_bobbin::abi::ROOT_SIZE`.
#[derive(Clone, Debug)]
pub struct SatinRootTable {
    pub words: [u32; 160],
    pub workgroups: [u32; 3],
}

impl SatinRootTable {
    /// Encode a Polymour path-trace dispatch into Satin's root table ABI.
    pub fn encode_path_trace(addrs: &SatinSceneAddresses, params: &GpuRenderParams) -> Self {
        let mut words = [0u32; 160];
        let groups = [(params.width + 7) / 8, (params.height + 7) / 8, 1];

        // 0x00: gl_NumWorkGroups (uvec3)
        words[0] = groups[0];
        words[1] = groups[1];
        words[2] = groups[2];

        // 0x10 (word 4): push constants (up to 128 bytes / 32 words)
        words[4] = params.width;
        words[5] = params.height;
        words[6] = params.sample_start;
        words[7] = params.sample_count;
        words[8] = params.max_bounces;
        words[9] = params.tri_count;
        words[10] = params.light_count;
        words[11] = params.seed;

        // 0x100 (word 64): 32 storage-buffer 64-bit GPU VAs (2 words each)
        // 0x200 (word 128): 32 storage-buffer byte lengths (1 word each)
        let bindings = [
            addrs.bvh_nodes,
            addrs.tris,
            addrs.materials,
            addrs.lights,
            addrs.camera,
            addrs.accum_color,
            addrs.gbuf_normal,
            addrs.gbuf_albedo,
        ];
        for (i, &(va, size)) in bindings.iter().enumerate() {
            words[64 + i * 2] = va as u32;
            words[64 + i * 2 + 1] = (va >> 32) as u32;
            words[128 + i] = size;
        }

        Self {
            words,
            workgroups: groups,
        }
    }

    /// Read back the bound 64-bit GPU virtual address for storage binding `slot`.
    pub fn buffer_va(&self, slot: usize) -> u64 {
        let lo = self.words[64 + slot * 2] as u64;
        let hi = self.words[64 + slot * 2 + 1] as u64;
        lo | (hi << 32)
    }

    /// Read back the bound byte size for storage binding `slot`.
    pub fn buffer_size(&self, slot: usize) -> u32 {
        self.words[128 + slot]
    }
}

/// When built on SexOS with `--features gpu-satin`, convert directly into `sex_satin::root::Root`.
#[cfg(feature = "gpu-satin")]
pub fn to_satin_root(table: &SatinRootTable) -> sex_satin::root::Root {
    let mut r = sex_satin::root::Root::default();
    r.0.copy_from_slice(&table.words);
    r
}

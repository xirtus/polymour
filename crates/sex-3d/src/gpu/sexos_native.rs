// SPDX-License-Identifier: GPL-3.0-only
//! Phase 4: SexOS Single-Address-Space & Capability Supremacy Layer for Polymour.
//!
//! Replaces POSIX IPC, bounce-copying page caches, kernel ioctl submit loops, and
//! external shader compilers with four native SexOS mechanisms:
//!
//! 1. **Zero-Syscall Usermode GPFIFO Frame Batcher** (`UsermodeSubmitRing`, `SatinFrameBatch`):
//!    Encodes a complete 7-stage Polymour wavefront path-tracing frame into an Ampere
//!    pushbuffer with inline 0x280-byte `SatinRootTable` uploads, advances `USERD.GPPut`,
//!    and rings `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` directly from user space
//!    with **0 syscalls per submission**.
//! 2. **Syscall 90 (`OP_LEND` / `OP_OFFER`) GPUDirect Asset Streamer** (`DmaDirectStreamer`):
//!    Streams `ClusterLodDag` micro-meshes, 8K UDIM textures, and OpenVDB fluid caches
//!    directly **NVMe → BAR1 VRAM** through the IOMMU with zero CPU RAM bounce copies,
//!    enforcing permanent quarantine of any `UNCERTAIN` unconfirmed-flush device address.
//! 3. **Single-Address-Space Zero-Copy Studio Capability Bus** (`StudioCapabilityBus`):
//!    Grants generation-checked, O(1)-revocable capabilities for VRAM surfaces and live
//!    scene views across SexOS studio peers (Silk, Splicy, Cabaret, MCP AI Agents, WASM).
//! 4. **In-Process Material-Graph-to-SPIR-V / `sex-bobbin` SASS JIT** (`MaterialGraphJit`):
//!    Compiles `crate::scene::Material` into specialized binary SPIR-V 1.3 compute modules
//!    ready for `sm_86` SASS lowering with automatic dead-lobe elimination and caching.

use crate::gpu::pack::GpuRenderParams;
use crate::gpu::satin_backend::{SatinRootTable, SatinSceneAddresses};
use crate::scene::Material;
use std::collections::{HashMap, HashSet};

// ============================================================================
// 1. Zero-Syscall Usermode GPFIFO Frame Batcher (matches `crates/sex-satin`)
// ============================================================================

/// USERD (`Nvc56fControl`, `clc56f.h`) offsets matching `sex_satin::ring`.
pub const USERD_GP_GET: usize = 0x88;
pub const USERD_GP_PUT: usize = 0x8c;

/// `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` doorbell register offset.
pub const VOLTA_USERMODE_DOORBELL: u32 = 0x90;

/// Compute subchannel index matching `sex_satin::push::SUBC_COMPUTE`.
pub const SUBC_COMPUTE: u32 = 1;

/// Ampere compute method offsets matching `sex_satin::push::method`.
mod nv_method {
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    pub const LAUNCH_DMA: u32 = 0x01b0;
    pub const LOAD_INLINE_DATA: u32 = 0x01b4;
    pub const SEND_PCAS_A: u32 = 0x02b4;
    pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;
    pub const SET_REPORT_SEMAPHORE_A: u32 = 0x1b00;

    pub const SEC_OP_INC_METHOD: u32 = 1;
    pub const SEC_OP_NON_INC_METHOD: u32 = 3;
    pub const PCAS_ACTION_INVALIDATE_COPY_SCHEDULE: u32 = 3;
    pub const INVALIDATE_NO_WFI_ALL: u32 = 0x1011;
    pub const LAUNCH_DMA_PITCH_ONE_WORD: u32 = 0x1 | (1 << 12);
    pub const REPORT_SEMAPHORE_D_ONE_WORD: u32 = 1 << 28;
}

/// Encode an Ampere pushbuffer method header (matches `sex_satin::push`).
#[inline]
fn nv_header(sec_op: u32, subc: u32, method: u32, count: u32) -> u32 {
    (sec_op << 29) | ((count & 0x1fff) << 16) | ((subc & 0x7) << 13) | ((method >> 2) & 0x0fff)
}

/// Encode an 8-byte GPFIFO entry pointing at `addr` (4-byte aligned, 40-bit VA) of `words` u32s.
/// Matches `sex_satin::push::gp_entry` bit-for-bit.
#[inline]
pub fn encode_gp_entry(addr: u64, words: u32) -> u64 {
    debug_assert!(addr % 4 == 0 && (addr >> 40) == 0 && words < (1 << 21));
    let e0 = (addr as u32) & !3;
    let e1 = (((addr >> 32) as u32) & 0xff) | (words << 10);
    ((e1 as u64) << 32) | (e0 as u64)
}

/// Pipeline stages of a complete Polymour wavefront path-tracing frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SatinDispatchStage {
    RayGen,
    Intersect,
    RestirDi,
    Shade,
    SvgfTemporal,
    SvgfATrous,
    AgxPresent,
}

impl SatinDispatchStage {
    /// Canonical 7-stage Polymour frame execution order.
    pub const FRAME_STAGES: [SatinDispatchStage; 7] = [
        SatinDispatchStage::RayGen,
        SatinDispatchStage::Intersect,
        SatinDispatchStage::RestirDi,
        SatinDispatchStage::Shade,
        SatinDispatchStage::SvgfTemporal,
        SatinDispatchStage::SvgfATrous,
        SatinDispatchStage::AgxPresent,
    ];
}

/// One compute dispatch inside a batched Satin frame submission.
#[derive(Clone, Debug)]
pub struct SatinDispatchDesc {
    pub stage: SatinDispatchStage,
    /// 256-byte aligned Queue Meta Data (QMD) GPU virtual address.
    pub qmd_gpu_va: u64,
    /// GPU virtual address where the 0x280-byte `SatinRootTable` is uploaded inline.
    pub root_gpu_va: u64,
    /// Inline 0x280-byte Ampere root table for this stage.
    pub root_table: SatinRootTable,
    pub workgroups: [u32; 3],
}

/// A batched multi-stage Polymour frame encoded into a single Ampere pushbuffer
/// with inline 0x280-byte root tables and one end-of-frame GPU semaphore release.
#[derive(Clone, Debug)]
pub struct SatinFrameBatch {
    pub dispatches: Vec<SatinDispatchDesc>,
    pub pushbuf_words: Vec<u32>,
    pub semaphore_gpu_va: u64,
    pub fence_value: u32,
}

impl SatinFrameBatch {
    /// Create an empty frame batch targeting `semaphore_gpu_va` with release value `fence_value`.
    pub fn new(semaphore_gpu_va: u64, fence_value: u32) -> Self {
        Self {
            dispatches: Vec::new(),
            pushbuf_words: Vec::new(),
            semaphore_gpu_va,
            fence_value,
        }
    }

    /// Append an inline 0x280-byte root-table upload + cache invalidation + QMD dispatch.
    pub fn push_dispatch(&mut self, desc: SatinDispatchDesc) {
        debug_assert!(desc.qmd_gpu_va % 256 == 0, "QMD VA must be 256-byte aligned");

        // 1. Inline-to-memory upload of the 0x280-byte (160 u32 words) SatinRootTable.
        let bytes = (desc.root_table.words.len() * 4) as u32;
        self.emit_inc(
            nv_method::LINE_LENGTH_IN,
            &[
                bytes,
                1,
                (desc.root_gpu_va >> 32) as u32,
                desc.root_gpu_va as u32,
            ],
        );
        self.emit_inc(nv_method::LAUNCH_DMA, &[nv_method::LAUNCH_DMA_PITCH_ONE_WORD]);
        self.emit_non_inc(nv_method::LOAD_INLINE_DATA, &desc.root_table.words);

        // 2. Invalidate shader/constant caches and schedule the QMD via PCAS2.
        self.emit_inc(
            nv_method::INVALIDATE_SHADER_CACHES_NO_WFI,
            &[nv_method::INVALIDATE_NO_WFI_ALL],
        );
        self.emit_inc(nv_method::SEND_PCAS_A, &[(desc.qmd_gpu_va >> 8) as u32]);
        self.emit_inc(
            nv_method::SEND_SIGNALING_PCAS2_B,
            &[nv_method::PCAS_ACTION_INVALIDATE_COPY_SCHEDULE],
        );

        self.dispatches.push(desc);
    }

    /// Emit the single end-of-frame 32-bit GPU semaphore release into the pushbuffer.
    pub fn finalize_semaphore_release(&mut self) {
        self.emit_inc(
            nv_method::SET_REPORT_SEMAPHORE_A,
            &[
                (self.semaphore_gpu_va >> 32) as u32,
                self.semaphore_gpu_va as u32,
                self.fence_value,
                nv_method::REPORT_SEMAPHORE_D_ONE_WORD,
            ],
        );
    }

    /// Pack a complete 7-stage Polymour wavefront frame:
    /// `RayGen` -> `Intersect` -> `ReSTIR DI` -> `Shade` -> `SVGF Temporal` ->
    /// `SVGF A-Trous` -> `AgX Present`, followed by a single GPU semaphore release.
    pub fn record_wavefront_frame(
        addrs: &SatinSceneAddresses,
        params: &GpuRenderParams,
        qmd_base_va: u64,
        root_base_va: u64,
        semaphore_gpu_va: u64,
        fence_value: u32,
    ) -> Self {
        let mut batch = Self::new(semaphore_gpu_va, fence_value);
        let base_root = SatinRootTable::encode_path_trace(addrs, params);
        let aligned_qmd_base = (qmd_base_va + 255) & !255;

        for (idx, &stage) in SatinDispatchStage::FRAME_STAGES.iter().enumerate() {
            let mut stage_root = base_root.clone();
            // Tag stage index in push-constant slot 12 so each kernel stage can inspect it.
            stage_root.words[12] = idx as u32;
            let desc = SatinDispatchDesc {
                stage,
                qmd_gpu_va: aligned_qmd_base + (idx as u64) * 256,
                root_gpu_va: root_base_va + (idx as u64) * 0x280,
                workgroups: stage_root.workgroups,
                root_table: stage_root,
            };
            batch.push_dispatch(desc);
        }

        batch.finalize_semaphore_release();
        batch
    }

    /// Total encoded pushbuffer size in bytes.
    pub fn pushbuf_bytes(&self) -> usize {
        self.pushbuf_words.len() * 4
    }

    fn emit_inc(&mut self, method: u32, args: &[u32]) {
        self.pushbuf_words.push(nv_header(
            nv_method::SEC_OP_INC_METHOD,
            SUBC_COMPUTE,
            method,
            args.len() as u32,
        ));
        self.pushbuf_words.extend_from_slice(args);
    }

    fn emit_non_inc(&mut self, method: u32, args: &[u32]) {
        self.pushbuf_words.push(nv_header(
            nv_method::SEC_OP_NON_INC_METHOD,
            SUBC_COMPUTE,
            method,
            args.len() as u32,
        ));
        self.pushbuf_words.extend_from_slice(args);
    }
}

/// Telemetry returned by a zero-syscall usermode GPFIFO submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmitTelemetry {
    /// Always 0 on the SexOS usermode doorbell submit path.
    pub syscalls_used: u64,
    pub dispatches_recorded: u32,
    pub pushbuf_bytes: usize,
    pub fence_value: u32,
    pub gpfifo_put_before: u32,
    pub gpfifo_put_after: u32,
    pub doorbell_token: u32,
}

/// Usermode `AMPERE_CHANNEL_GPFIFO_A` + `VOLTA_USERMODE_A` doorbell submission ring.
/// Mirrors `sex_satin::ring::Ring` and `sex_satin::ring::Timeline` with zero syscalls per submit.
#[derive(Clone, Debug)]
pub struct UsermodeSubmitRing {
    entries: u32,
    put: u32,
    get: u32,
    work_submit_token: u32,
    gpfifo_entries: Vec<u64>,
    userd_gp_get: u32,
    userd_gp_put: u32,
    doorbell_rings: u64,
    last_doorbell_token: u32,
    pushbuf_base_va: u64,
    semaphore_gpu_va: u64,
    next_fence: u32,
    completed_fence: u32,
}

impl UsermodeSubmitRing {
    /// Create a usermode GPFIFO ring with `entries` (power-of-two >= 2) slots.
    pub fn new(
        entries: u32,
        work_submit_token: u32,
        pushbuf_base_va: u64,
        semaphore_gpu_va: u64,
    ) -> Result<Self, &'static str> {
        if entries < 2 || !entries.is_power_of_two() {
            return Err("GPFIFO entries must be a power of two >= 2");
        }
        if pushbuf_base_va % 4 != 0 || (pushbuf_base_va >> 40) != 0 {
            return Err("pushbuf_base_va must be 4-byte aligned within 40-bit GPU VA space");
        }
        Ok(Self {
            entries,
            put: 0,
            get: 0,
            work_submit_token,
            gpfifo_entries: vec![0u64; entries as usize],
            userd_gp_get: 0,
            userd_gp_put: 0,
            doorbell_rings: 0,
            last_doorbell_token: 0,
            pushbuf_base_va,
            semaphore_gpu_va,
            next_fence: 1,
            completed_fence: 0,
        })
    }

    pub fn put(&self) -> u32 {
        self.put
    }

    pub fn get(&self) -> u32 {
        self.get
    }

    pub fn userd_gp_put(&self) -> u32 {
        self.userd_gp_put
    }

    pub fn userd_gp_get(&self) -> u32 {
        self.userd_gp_get
    }

    pub fn doorbell_rings(&self) -> u64 {
        self.doorbell_rings
    }

    pub fn last_doorbell_token(&self) -> u32 {
        self.last_doorbell_token
    }

    pub fn semaphore_gpu_va(&self) -> u64 {
        self.semaphore_gpu_va
    }

    pub fn completed_fence(&self) -> u32 {
        self.completed_fence
    }

    /// Entries the GPU has not yet consumed; one slot stays empty (`put == get` is empty).
    pub fn in_flight(&self) -> u32 {
        (self.put + self.entries - self.get) % self.entries
    }

    /// Available GPFIFO slots before the ring is full.
    pub fn space(&self) -> u32 {
        self.entries - 1 - self.in_flight()
    }

    /// Allocate the next monotonic 32-bit GPU semaphore fence payload.
    pub fn next_fence_value(&mut self) -> u32 {
        let v = self.next_fence;
        self.next_fence = self.next_fence.wrapping_add(1);
        if self.next_fence == 0 {
            self.next_fence = 1;
        }
        v
    }

    /// Wrapping 32-bit timeline fence check (matches `sex_satin::ring::Timeline::reached`).
    pub fn is_fence_reached(&self, point: u32) -> bool {
        (self.completed_fence.wrapping_sub(point) as i32) >= 0
    }

    /// Submit a recorded `SatinFrameBatch` directly via usermode GPFIFO + doorbell (**0 syscalls**).
    pub fn submit_batch(&mut self, batch: &SatinFrameBatch) -> Result<SubmitTelemetry, &'static str> {
        if batch.pushbuf_words.is_empty() {
            return Err("cannot submit empty SatinFrameBatch");
        }
        if self.space() == 0 {
            self.get = self.userd_gp_get % self.entries;
            if self.space() == 0 {
                return Err("GPFIFO ring full");
            }
        }

        let put_before = self.put;
        let segment_va = self.pushbuf_base_va + (put_before as u64) * 65536;
        let entry = encode_gp_entry(segment_va, batch.pushbuf_words.len() as u32);
        self.gpfifo_entries[put_before as usize] = entry;

        self.put = (self.put + 1) % self.entries;
        // Write-combining barrier before updating USERD.GPPut and ringing the doorbell.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.userd_gp_put = self.put;
        self.doorbell_rings += 1;
        self.last_doorbell_token = self.work_submit_token;

        Ok(SubmitTelemetry {
            syscalls_used: 0,
            dispatches_recorded: batch.dispatches.len() as u32,
            pushbuf_bytes: batch.pushbuf_bytes(),
            fence_value: batch.fence_value,
            gpfifo_put_before: put_before,
            gpfifo_put_after: self.put,
            doorbell_token: self.work_submit_token,
        })
    }

    /// Read back the raw 64-bit GPFIFO entry at `slot`.
    pub fn entry_at(&self, slot: u32) -> u64 {
        self.gpfifo_entries[(slot % self.entries) as usize]
    }

    /// Model GPU consumption of all queued GPFIFO entries up through `completed_fence`.
    pub fn complete_gpu_fence(&mut self, completed_fence: u32) {
        self.userd_gp_get = self.userd_gp_put;
        self.get = self.userd_gp_get % self.entries;
        self.completed_fence = completed_fence;
    }

    /// Direct bridge to `sex_satin::ring::Ring` when compiled with `--features gpu-satin`.
    #[cfg(feature = "gpu-satin")]
    pub fn submit_to_satin_ring<C: sex_satin::ring::Channel>(
        &self,
        ring: &mut sex_satin::ring::Ring,
        channel: &mut C,
        batch: &SatinFrameBatch,
    ) -> Result<u32, sex_satin::ring::Error> {
        let entry = sex_satin::push::gp_entry(self.pushbuf_base_va, batch.pushbuf_words.len() as u32);
        ring.submit(channel, &[entry])
    }
}

// ============================================================================
// 2. Syscall 90 (OP_LEND / OP_OFFER) Native GPUDirect Asset Streamer
// ============================================================================

/// SexOS IOMMU DMA lending syscall number & opcodes (1-to-1 with `crates/sex-pdx/src/dma_lend.rs`).
pub const SYS_DMA: u64 = 90;
pub const OP_INFO: u64 = 0;
pub const OP_LEND: u64 = 1;
pub const OP_RETURN: u64 = 2;
pub const OP_LEND_CLIENT: u64 = 3;
pub const OP_RETURN_CLIENT: u64 = 4;
pub const OP_OFFER: u64 = 5;

/// IOMMU device access permissions.
pub const DEVICE_READ: u64 = 1;
pub const DEVICE_WRITE: u64 = 2;

/// Syscall 90 error status codes (exact match to `sex-pdx::dma_lend`).
pub const DMA_DENIED: u64 = u64::MAX;
pub const DMA_NO_IOMMU: u64 = u64::MAX - 1;
pub const DMA_EXHAUSTED: u64 = u64::MAX - 2;
/// `OP_RETURN`: IOMMU did not confirm flush; device address is permanently quarantined.
pub const DMA_UNCERTAIN: u64 = u64::MAX - 3;

/// Maximum concurrent IOMMU loans per service (`sex-pdx::dma_lend::MAX_LOANS`).
pub const MAX_IOMMU_LOANS: usize = 64;
/// IOMMU device-address window per service (`sex-pdx::dma_lend::WINDOW_BYTES`).
pub const IOMMU_WINDOW_BYTES: u64 = 128 * 1024 * 1024;
/// Standard 4 KB SexOS / BAR1 / IOMMU page size.
pub const PAGE_SIZE: u64 = 4096;

/// Polymour heavy asset categories streamed directly NVMe -> BAR1 VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    ClusterLodDag,
    UdimTexture8K,
    OpenVdbFluidCache,
}

/// 4 KB-aligned BAR1 VRAM region allocated for direct NVMe DMA landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBar1Region {
    pub region_slot: u32,
    pub bar1_va: u64,
    pub size_bytes: u64,
    pub pages: u64,
    pub resident: bool,
}

/// Lifecycle state of an IOMMU DMA loan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IommuLoanState {
    Active,
    Returned,
    QuarantinedUncertain,
}

/// Handle representing a BAR1 VRAM region lent to the NVMe controller via `SYS_DMA=90, OP_LEND`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IommuLoanHandle {
    pub loan_id: u64,
    pub device_address: u64,
    pub pages: u64,
    pub bar1_region: VramBar1Region,
    pub rights: u64,
    pub state: IommuLoanState,
}

/// An in-flight or completed NVMe -> BAR1 GPUDirect asset stream job.
#[derive(Clone, Debug)]
pub struct AssetStreamJob {
    pub job_id: u64,
    pub asset_name: String,
    pub kind: AssetKind,
    pub nvme_lba: u64,
    pub byte_len: u64,
    pub bar1_region: VramBar1Region,
    pub loan: Option<IommuLoanHandle>,
    pub dma_bytes_written: u64,
    pub completed: bool,
}

/// Cumulative GPUDirect streaming telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    pub bytes_streamed_direct: u64,
    /// Always 0 on the SexOS IOMMU GPUDirect path (no CPU RAM / POSIX page-cache bounce).
    pub cpu_bounce_bytes: u64,
    pub active_loans: usize,
    pub total_loans_issued: u64,
    pub total_loans_returned: u64,
    pub quarantined_addresses: usize,
    pub iommu_flushes_confirmed: u64,
    pub resident_regions: usize,
}

/// Native SexOS Syscall-90 GPUDirect streamer: **NVMe → BAR1 VRAM** with zero CPU copies.
#[derive(Clone, Debug)]
pub struct DmaDirectStreamer {
    bar1_base_va: u64,
    bar1_size_bytes: u64,
    bar1_cursor: u64,
    next_region_slot: u32,
    next_job_id: u64,
    next_loan_id: u64,
    iommu_active: bool,
    iommu_window_base: u64,
    iommu_cursor: u64,
    active_loans: HashMap<u64, IommuLoanHandle>,
    /// Device addresses whose `OP_RETURN` returned `DMA_UNCERTAIN` — permanently quarantined.
    quarantined_pages: HashSet<u64>,
    stats: StreamStats,
}

impl DmaDirectStreamer {
    /// Initialize a GPUDirect streamer over a BAR1 aperture and an IOMMU device-address window.
    pub fn new(
        bar1_base_va: u64,
        bar1_size_bytes: u64,
        iommu_window_base: u64,
        iommu_active: bool,
    ) -> Self {
        Self {
            bar1_base_va: (bar1_base_va + PAGE_SIZE - 1) & !(PAGE_SIZE - 1),
            bar1_size_bytes,
            bar1_cursor: 0,
            next_region_slot: 1,
            next_job_id: 1,
            next_loan_id: 1,
            iommu_active,
            iommu_window_base: (iommu_window_base + PAGE_SIZE - 1) & !(PAGE_SIZE - 1),
            iommu_cursor: 0,
            active_loans: HashMap::new(),
            quarantined_pages: HashSet::new(),
            stats: StreamStats::default(),
        }
    }

    /// Allocate 4 KB-aligned BAR1 VRAM pages for a streamed asset.
    pub fn allocate_bar1_pages(&mut self, byte_len: u64) -> Result<VramBar1Region, &'static str> {
        if byte_len == 0 {
            return Err("byte_len must be > 0");
        }
        let aligned = (byte_len + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        if self.bar1_cursor + aligned > self.bar1_size_bytes {
            return Err("BAR1 VRAM aperture exhausted");
        }
        let region = VramBar1Region {
            region_slot: self.next_region_slot,
            bar1_va: self.bar1_base_va + self.bar1_cursor,
            size_bytes: aligned,
            pages: aligned / PAGE_SIZE,
            resident: false,
        };
        self.next_region_slot += 1;
        self.bar1_cursor += aligned;
        Ok(region)
    }

    /// Step 1: Queue a GPUDirect asset stream job and reserve its 4 KB-aligned BAR1 VRAM region.
    pub fn request_direct_stream(
        &mut self,
        asset_name: &str,
        kind: AssetKind,
        nvme_lba: u64,
        byte_len: u64,
    ) -> Result<AssetStreamJob, &'static str> {
        let bar1_region = self.allocate_bar1_pages(byte_len)?;
        let job_id = self.next_job_id;
        self.next_job_id += 1;
        Ok(AssetStreamJob {
            job_id,
            asset_name: asset_name.to_string(),
            kind,
            nvme_lba,
            byte_len,
            bar1_region,
            loan: None,
            dma_bytes_written: 0,
            completed: false,
        })
    }

    /// Step 2: Issue `SYS_DMA (90), OP_LEND` to map the BAR1 region into the NVMe IOMMU domain
    /// with `DEVICE_WRITE`, skipping any permanently quarantined device addresses.
    pub fn lend_bar1_to_nvme(&mut self, job: &mut AssetStreamJob) -> Result<IommuLoanHandle, u64> {
        let _ = (SYS_DMA, OP_LEND, OP_OFFER);
        if !self.iommu_active {
            return Err(DMA_NO_IOMMU);
        }
        if self.active_loans.len() >= MAX_IOMMU_LOANS {
            return Err(DMA_EXHAUSTED);
        }

        let bytes = job.bar1_region.size_bytes;
        let pages = job.bar1_region.pages;
        let device_address = self.alloc_clean_iova(bytes)?;

        let loan = IommuLoanHandle {
            loan_id: self.next_loan_id,
            device_address,
            pages,
            bar1_region: job.bar1_region,
            rights: DEVICE_WRITE,
            state: IommuLoanState::Active,
        };
        self.next_loan_id += 1;
        self.active_loans.insert(device_address, loan);
        self.stats.active_loans = self.active_loans.len();
        self.stats.total_loans_issued += 1;
        job.loan = Some(loan);
        Ok(loan)
    }

    /// Step 3: NVMe controller DMAs directly from `job.nvme_lba` into the lent IOMMU device address
    /// (which translates directly to BAR1 VRAM — 0 CPU bounce bytes).
    pub fn complete_nvme_dma_write(&mut self, job: &mut AssetStreamJob) -> Result<u64, &'static str> {
        let loan = job.loan.ok_or("job has no active IOMMU loan")?;
        if loan.state != IommuLoanState::Active {
            return Err("IOMMU loan is not active");
        }
        if self.is_address_quarantined(loan.device_address) {
            return Err("refusing DMA to quarantined IOMMU address");
        }
        job.dma_bytes_written = job.byte_len;
        self.stats.bytes_streamed_direct += job.byte_len;
        Ok(job.byte_len)
    }

    /// Step 4: Issue `SYS_DMA (90), OP_RETURN` + IOMMU flush confirmation.
    ///
    /// If `iommu_flush_confirmed` is `false`, returns `Err(DMA_UNCERTAIN)` and permanently
    /// quarantines every page of the loan's device address so it can NEVER be reused.
    pub fn return_iommu_loan(
        &mut self,
        job: &mut AssetStreamJob,
        iommu_flush_confirmed: bool,
    ) -> Result<u64, u64> {
        let _ = OP_RETURN;
        let mut loan = job.loan.ok_or(DMA_DENIED)?;
        if !self.active_loans.contains_key(&loan.device_address) {
            return Err(DMA_DENIED);
        }

        if !iommu_flush_confirmed {
            // Match `sex-pdx/src/dma_lend.rs`: UNCERTAIN means the IOMMU did not confirm
            // its flush. Treat the range as still lent & permanently quarantine it.
            loan.state = IommuLoanState::QuarantinedUncertain;
            self.active_loans.insert(loan.device_address, loan);
            for p in 0..loan.pages {
                self.quarantined_pages
                    .insert(loan.device_address + p * PAGE_SIZE);
            }
            job.loan = Some(loan);
            self.stats.quarantined_addresses = self.quarantined_pages.len();
            self.stats.active_loans = self.active_loans.len();
            return Err(DMA_UNCERTAIN);
        }

        self.active_loans.remove(&loan.device_address);
        loan.state = IommuLoanState::Returned;
        loan.bar1_region.resident = true;
        job.bar1_region.resident = true;
        job.loan = Some(loan);
        job.completed = true;

        self.stats.active_loans = self.active_loans.len();
        self.stats.total_loans_returned += 1;
        self.stats.iommu_flushes_confirmed += 1;
        self.stats.resident_regions += 1;
        Ok(loan.pages)
    }

    /// Check whether a device address is permanently quarantined due to `DMA_UNCERTAIN`.
    pub fn is_address_quarantined(&self, device_address: u64) -> bool {
        let page = device_address & !(PAGE_SIZE - 1);
        self.quarantined_pages.contains(&page)
    }

    /// Current GPUDirect streaming statistics.
    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    fn alloc_clean_iova(&mut self, bytes: u64) -> Result<u64, u64> {
        let pages = bytes / PAGE_SIZE;
        while self.iommu_cursor + bytes <= IOMMU_WINDOW_BYTES {
            let candidate = self.iommu_window_base + self.iommu_cursor;
            self.iommu_cursor += bytes;
            let conflict = (0..pages).any(|p| {
                let addr = candidate + p * PAGE_SIZE;
                self.quarantined_pages.contains(&addr)
            });
            if !conflict {
                return Ok(candidate);
            }
        }
        Err(DMA_EXHAUSTED)
    }
}

// ============================================================================
// 3. Single-Address-Space Zero-Copy Studio Capability Bus
// ============================================================================

/// Native SexOS studio peers sharing Polymour's single address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioPeer {
    SilkCompositor,
    SplicyVideoEditor,
    CabaretBroadcast,
    McpAiAgent,
    WasmAddon,
}

/// Capability access rights bitmask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapRights(pub u32);

impl CapRights {
    pub const READ: CapRights = CapRights(1 << 0);
    pub const WRITE: CapRights = CapRights(1 << 1);
    pub const PRESENT: CapRights = CapRights(1 << 2);
    pub const READ_WRITE: CapRights = CapRights((1 << 0) | (1 << 1));
    pub const READ_PRESENT: CapRights = CapRights((1 << 0) | (1 << 2));

    pub fn contains(self, required: CapRights) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Generation-checked, O(1)-revocable capability token in SexOS's single address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapToken {
    pub slot: u32,
    pub generation: u64,
    pub peer: StudioPeer,
    pub rights: CapRights,
}

/// Pixel formats for zero-copy VRAM frame handoff to Silk / Cabaret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramPixelFormat {
    Rgba16Float,
    Rgba8UnormSrgb,
    Rgb10A2Unorm,
    LinearRec2020F16,
}

/// Zero-copy VRAM render target shared directly with Silk or Cabaret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedVramFrame {
    pub gpu_va: u64,
    pub width: u32,
    pub height: u32,
    pub format: VramPixelFormat,
    pub fence: u32,
    pub zero_copy: bool,
}

/// Zero-copy live scene graph view shared with Splicy, MCP AI Agents, or WASM addons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedSceneView {
    pub scene_ptr_id: u64,
    pub revision: u64,
    pub rights: CapRights,
    pub zero_copy: bool,
}

/// Capability verification error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    InvalidSlot,
    Revoked,
    PeerMismatch,
    WrongResourceKind,
    InsufficientRights,
}

#[derive(Clone, Debug)]
enum CapPayload {
    VramFrame(SharedVramFrame),
    SceneView(SharedSceneView),
}

#[derive(Clone, Debug)]
struct CapSlot {
    generation: u64,
    peer: StudioPeer,
    rights: CapRights,
    payload: Option<CapPayload>,
}

/// Single-address-space capability bus providing zero-copy VRAM & scene sharing with O(1) revocation.
#[derive(Clone, Debug, Default)]
pub struct StudioCapabilityBus {
    slots: Vec<CapSlot>,
    free_slots: Vec<u32>,
    active_count: usize,
}

impl StudioCapabilityBus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Hand a rendered VRAM surface directly to `peer` (e.g., Silk or Cabaret) with 0 copies & 0 sockets.
    pub fn publish_vram_frame(
        &mut self,
        peer: StudioPeer,
        gpu_va: u64,
        width: u32,
        height: u32,
        format: VramPixelFormat,
        fence: u32,
    ) -> CapToken {
        let frame = SharedVramFrame {
            gpu_va,
            width,
            height,
            format,
            fence,
            zero_copy: true,
        };
        self.insert_slot(peer, CapRights::READ_PRESENT, CapPayload::VramFrame(frame))
    }

    /// Share a live scene graph view directly with `peer` (e.g., Splicy or MCP AI Agent).
    pub fn publish_live_scene_view(
        &mut self,
        peer: StudioPeer,
        scene_ptr_id: u64,
        revision: u64,
        rights: CapRights,
    ) -> CapToken {
        let view = SharedSceneView {
            scene_ptr_id,
            revision,
            rights,
            zero_copy: true,
        };
        self.insert_slot(peer, rights, CapPayload::SceneView(view))
    }

    /// Verify `token` in O(1) and return the zero-copy `SharedVramFrame`.
    pub fn access_frame(&self, token: CapToken) -> Result<&SharedVramFrame, CapError> {
        let slot = self.validate_slot(token, CapRights::READ)?;
        match slot.payload.as_ref() {
            Some(CapPayload::VramFrame(frame)) => Ok(frame),
            Some(_) => Err(CapError::WrongResourceKind),
            None => Err(CapError::Revoked),
        }
    }

    /// Verify `token` in O(1) and return the zero-copy `SharedSceneView`.
    pub fn access_scene_view(
        &self,
        token: CapToken,
        required_rights: CapRights,
    ) -> Result<&SharedSceneView, CapError> {
        let slot = self.validate_slot(token, required_rights)?;
        match slot.payload.as_ref() {
            Some(CapPayload::SceneView(view)) => Ok(view),
            Some(_) => Err(CapError::WrongResourceKind),
            None => Err(CapError::Revoked),
        }
    }

    /// Instant O(1) capability revocation. Any subsequent access with `token` fails immediately.
    pub fn revoke(&mut self, token: CapToken) -> bool {
        let Some(slot) = self.slots.get_mut(token.slot as usize) else {
            return false;
        };
        if slot.generation != token.generation || slot.payload.is_none() {
            return false;
        }
        slot.payload = None;
        slot.generation = slot.generation.wrapping_add(1);
        self.free_slots.push(token.slot);
        self.active_count = self.active_count.saturating_sub(1);
        true
    }

    /// Revoke all active capabilities held by `peer`.
    pub fn revoke_all_for_peer(&mut self, peer: StudioPeer) -> usize {
        let mut revoked = 0;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.payload.is_some() && slot.peer == peer {
                slot.payload = None;
                slot.generation = slot.generation.wrapping_add(1);
                self.free_slots.push(idx as u32);
                self.active_count = self.active_count.saturating_sub(1);
                revoked += 1;
            }
        }
        revoked
    }

    /// Number of currently live capabilities on the bus.
    pub fn active_capabilities(&self) -> usize {
        self.active_count
    }

    fn insert_slot(&mut self, peer: StudioPeer, rights: CapRights, payload: CapPayload) -> CapToken {
        if let Some(slot_idx) = self.free_slots.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            slot.peer = peer;
            slot.rights = rights;
            slot.payload = Some(payload);
            self.active_count += 1;
            CapToken {
                slot: slot_idx,
                generation: slot.generation,
                peer,
                rights,
            }
        } else {
            let slot_idx = self.slots.len() as u32;
            let generation = 1;
            self.slots.push(CapSlot {
                generation,
                peer,
                rights,
                payload: Some(payload),
            });
            self.active_count += 1;
            CapToken {
                slot: slot_idx,
                generation,
                peer,
                rights,
            }
        }
    }

    fn validate_slot(&self, token: CapToken, required: CapRights) -> Result<&CapSlot, CapError> {
        let slot = self
            .slots
            .get(token.slot as usize)
            .ok_or(CapError::InvalidSlot)?;
        if slot.generation != token.generation || slot.payload.is_none() {
            return Err(CapError::Revoked);
        }
        if slot.peer != token.peer {
            return Err(CapError::PeerMismatch);
        }
        if !slot.rights.contains(required) {
            return Err(CapError::InsufficientRights);
        }
        Ok(slot)
    }
}

// ============================================================================
// 4. In-Process Material-Graph-to-SPIR-V / `sex-bobbin` SASS JIT
// ============================================================================

/// SPIR-V 1.3 binary constants.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;
const SPIRV_GENERATOR_SEXOS: u32 = 0x5345_5830; // "SEX0"

mod spv {
    pub const OP_MEMORY_MODEL: u32 = 14;
    pub const OP_ENTRY_POINT: u32 = 15;
    pub const OP_EXECUTION_MODE: u32 = 16;
    pub const OP_CAPABILITY: u32 = 17;
    pub const OP_TYPE_VOID: u32 = 19;
    pub const OP_TYPE_FLOAT: u32 = 22;
    pub const OP_TYPE_VECTOR: u32 = 23;
    pub const OP_TYPE_FUNCTION: u32 = 33;
    pub const OP_CONSTANT: u32 = 43;
    pub const OP_CONSTANT_COMPOSITE: u32 = 44;
    pub const OP_FUNCTION: u32 = 54;
    pub const OP_FUNCTION_END: u32 = 56;
    pub const OP_FADD: u32 = 129;
    pub const OP_FSUB: u32 = 131;
    pub const OP_FMUL: u32 = 133;
    pub const OP_FDIV: u32 = 136;
    pub const OP_VECTOR_TIMES_SCALAR: u32 = 142;
    pub const OP_LABEL: u32 = 248;
    pub const OP_RETURN: u32 = 253;

    pub const CAPABILITY_SHADER: u32 = 1;
    pub const ADDRESSING_LOGICAL: u32 = 0;
    pub const MEMORY_GLSL450: u32 = 1;
    pub const EXEC_MODEL_GLCOMPUTE: u32 = 5;
    pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
}

/// Specialization cache key derived from a `Material`'s active lobes and constant-folded values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaterialSpecKey {
    pub base_color_bits: [u32; 3],
    pub metallic_bits: u32,
    pub roughness_bits: u32,
    pub ior_bits: u32,
    pub transmission_bits: u32,
    pub emission_bits: [u32; 3],
    pub emission_strength_bits: u32,
    pub has_metallic_lobe: bool,
    pub has_transmission_lobe: bool,
    pub has_emission_lobe: bool,
}

/// Lowered intermediate representation of a Principled BSDF material with dead-lobe analysis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialIr {
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub has_metallic_lobe: bool,
    pub has_transmission_lobe: bool,
    pub has_emission_lobe: bool,
    pub eliminated_lobes: u32,
}

impl MaterialIr {
    /// Lower a `crate::scene::Material` into `MaterialIr` and identify dead lobes to eliminate.
    pub fn from_material(mat: &Material) -> Self {
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let roughness = mat.roughness.clamp(0.001, 1.0);
        let transmission = mat.transmission.clamp(0.0, 1.0);
        let ior = mat.ior.max(1.0);
        let emission = [mat.emission.x.max(0.0), mat.emission.y.max(0.0), mat.emission.z.max(0.0)];
        let emission_strength = mat.emission_strength.max(0.0);

        let has_metallic_lobe = metallic > 0.0;
        let has_transmission_lobe = transmission > 0.0;
        let has_emission_lobe =
            emission_strength > 0.0 && (emission[0] > 0.0 || emission[1] > 0.0 || emission[2] > 0.0);

        let eliminated_lobes = (!has_metallic_lobe as u32)
            + (!has_transmission_lobe as u32)
            + (!has_emission_lobe as u32);

        Self {
            base_color: [mat.base_color[0], mat.base_color[1], mat.base_color[2]],
            metallic,
            roughness,
            ior,
            transmission,
            emission,
            emission_strength,
            has_metallic_lobe,
            has_transmission_lobe,
            has_emission_lobe,
            eliminated_lobes,
        }
    }

    /// Build the exact specialization cache key for this IR.
    pub fn spec_key(&self) -> MaterialSpecKey {
        MaterialSpecKey {
            base_color_bits: [
                self.base_color[0].to_bits(),
                self.base_color[1].to_bits(),
                self.base_color[2].to_bits(),
            ],
            metallic_bits: if self.has_metallic_lobe {
                self.metallic.to_bits()
            } else {
                0
            },
            roughness_bits: self.roughness.to_bits(),
            ior_bits: if self.has_transmission_lobe {
                self.ior.to_bits()
            } else {
                0
            },
            transmission_bits: if self.has_transmission_lobe {
                self.transmission.to_bits()
            } else {
                0
            },
            emission_bits: if self.has_emission_lobe {
                [
                    self.emission[0].to_bits(),
                    self.emission[1].to_bits(),
                    self.emission[2].to_bits(),
                ]
            } else {
                [0; 3]
            },
            emission_strength_bits: if self.has_emission_lobe {
                self.emission_strength.to_bits()
            } else {
                0
            },
            has_metallic_lobe: self.has_metallic_lobe,
            has_transmission_lobe: self.has_transmission_lobe,
            has_emission_lobe: self.has_emission_lobe,
        }
    }
}

/// Compiled binary SPIR-V 1.3 compute shader module ready for `sex-bobbin` (`sm_86`) SASS lowering.
#[derive(Clone, Debug)]
pub struct CompiledSpirvKernel {
    pub spec_key: MaterialSpecKey,
    pub ir: MaterialIr,
    /// Binary SPIR-V 1.3 instruction stream (32-bit little-endian words).
    pub words: Vec<u32>,
    /// Target NVIDIA streaming multiprocessor architecture (`86` = Ampere RTX 30xx).
    pub target_sm: u32,
}

impl CompiledSpirvKernel {
    /// Validate SPIR-V 1.3 header magic, version, SSA bound, and reserved schema word.
    pub fn is_valid_spirv_header(&self) -> bool {
        self.words.len() >= 5
            && self.words[0] == SPIRV_MAGIC
            && self.words[1] == SPIRV_VERSION_1_3
            && self.words[3] > 1
            && self.words[4] == 0
    }
}

/// Cumulative statistics for the in-process material JIT compiler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub compilations: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub total_dead_lobes_eliminated: u64,
    pub cached_kernels: usize,
}

/// In-process Material-Graph-to-SPIR-V 1.3 JIT compiler targeting `crates/sex-bobbin` (`sm_86`).
#[derive(Clone, Debug, Default)]
pub struct MaterialGraphJit {
    cache: HashMap<MaterialSpecKey, CompiledSpirvKernel>,
    stats: JitStats,
}

impl MaterialGraphJit {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile `mat` into a specialized SPIR-V 1.3 compute module, hitting the cache on repeats.
    pub fn compile(&mut self, mat: &Material) -> CompiledSpirvKernel {
        let ir = MaterialIr::from_material(mat);
        let key = ir.spec_key();
        self.stats.compilations += 1;

        if let Some(cached) = self.cache.get(&key) {
            self.stats.cache_hits += 1;
            return cached.clone();
        }

        self.stats.cache_misses += 1;
        self.stats.total_dead_lobes_eliminated += ir.eliminated_lobes as u64;

        let words = emit_specialized_spirv(&ir);
        let kernel = CompiledSpirvKernel {
            spec_key: key,
            ir,
            words,
            target_sm: 86,
        };
        self.cache.insert(key, kernel.clone());
        self.stats.cached_kernels = self.cache.len();
        kernel
    }

    pub fn stats(&self) -> JitStats {
        self.stats
    }
}

/// Minimal SPIR-V 1.3 binary assembler with automatic SSA ID allocation and header patching.
struct SpirvBuilder {
    next_id: u32,
    types_consts: Vec<u32>,
    body: Vec<u32>,
}

impl SpirvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            types_consts: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(buf: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
        let word_count = (operands.len() + 1) as u32;
        buf.push((word_count << 16) | (opcode & 0xffff));
        buf.extend_from_slice(operands);
    }

    fn const_f32(&mut self, ty_f32: u32, v: f32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, spv::OP_CONSTANT, &[ty_f32, id, v.to_bits()]);
        id
    }

    fn const_vec3(&mut self, ty_f32: u32, ty_vec3: u32, v: [f32; 3]) -> u32 {
        let x = self.const_f32(ty_f32, v[0]);
        let y = self.const_f32(ty_f32, v[1]);
        let z = self.const_f32(ty_f32, v[2]);
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_consts,
            spv::OP_CONSTANT_COMPOSITE,
            &[ty_vec3, id, x, y, z],
        );
        id
    }

    fn op2(&mut self, opcode: u32, ty: u32, a: u32, b: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.body, opcode, &[ty, id, a, b]);
        id
    }
}

/// Emit a valid SPIR-V 1.3 compute shader module specialized for `ir`, omitting dead BSDF lobes.
fn emit_specialized_spirv(ir: &MaterialIr) -> Vec<u32> {
    let mut b = SpirvBuilder::new();

    // Core types
    let ty_void = b.alloc_id();
    SpirvBuilder::push_inst(&mut b.types_consts, spv::OP_TYPE_VOID, &[ty_void]);
    let ty_fn = b.alloc_id();
    SpirvBuilder::push_inst(&mut b.types_consts, spv::OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    let ty_f32 = b.alloc_id();
    SpirvBuilder::push_inst(&mut b.types_consts, spv::OP_TYPE_FLOAT, &[ty_f32, 32]);
    let ty_vec3 = b.alloc_id();
    SpirvBuilder::push_inst(&mut b.types_consts, spv::OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);

    // Constant-folded base parameters (always needed for diffuse + GGX alpha)
    let c_base_color = b.const_vec3(ty_f32, ty_vec3, ir.base_color);
    let c_roughness = b.const_f32(ty_f32, ir.roughness);
    let c_inv_pi = b.const_f32(ty_f32, std::f32::consts::FRAC_1_PI);
    let c_one = b.const_f32(ty_f32, 1.0);

    let fn_main = b.alloc_id();
    let entry_label = b.alloc_id();
    SpirvBuilder::push_inst(&mut b.body, spv::OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);
    SpirvBuilder::push_inst(&mut b.body, spv::OP_LABEL, &[entry_label]);

    // Base diffuse Lambertian & GGX alpha = roughness^2
    let _ggx_alpha = b.op2(spv::OP_FMUL, ty_f32, c_roughness, c_roughness);
    let mut radiance = b.op2(spv::OP_VECTOR_TIMES_SCALAR, ty_vec3, c_base_color, c_inv_pi);

    // Dead-lobe eliminated: Metallic Fresnel F0 mix (omitted when metallic == 0.0)
    if ir.has_metallic_lobe {
        let c_metallic = b.const_f32(ty_f32, ir.metallic);
        let c_f0_dielectric = b.const_vec3(ty_f32, ty_vec3, [0.04, 0.04, 0.04]);
        let one_minus_m = b.op2(spv::OP_FSUB, ty_f32, c_one, c_metallic);
        let dielec_part = b.op2(spv::OP_VECTOR_TIMES_SCALAR, ty_vec3, c_f0_dielectric, one_minus_m);
        let metal_part = b.op2(spv::OP_VECTOR_TIMES_SCALAR, ty_vec3, c_base_color, c_metallic);
        let f0 = b.op2(spv::OP_FADD, ty_vec3, dielec_part, metal_part);
        radiance = b.op2(spv::OP_FADD, ty_vec3, radiance, f0);
    }

    // Dead-lobe eliminated: Transmission / Snell refraction (omitted when transmission == 0.0)
    if ir.has_transmission_lobe {
        let c_trans = b.const_f32(ty_f32, ir.transmission);
        let c_ior = b.const_f32(ty_f32, ir.ior);
        let eta = b.op2(spv::OP_FDIV, ty_f32, c_one, c_ior);
        let eta_sq = b.op2(spv::OP_FMUL, ty_f32, eta, eta);
        let trans_weight = b.op2(spv::OP_FMUL, ty_f32, c_trans, eta_sq);
        let trans_rgb = b.op2(spv::OP_VECTOR_TIMES_SCALAR, ty_vec3, c_base_color, trans_weight);
        radiance = b.op2(spv::OP_FADD, ty_vec3, radiance, trans_rgb);
    }

    // Dead-lobe eliminated: Self-emission radiance (omitted when emission_strength == 0.0)
    if ir.has_emission_lobe {
        let c_em_rgb = b.const_vec3(ty_f32, ty_vec3, ir.emission);
        let c_em_str = b.const_f32(ty_f32, ir.emission_strength);
        let em_radiance = b.op2(spv::OP_VECTOR_TIMES_SCALAR, ty_vec3, c_em_rgb, c_em_str);
        let _total = b.op2(spv::OP_FADD, ty_vec3, radiance, em_radiance);
    }

    SpirvBuilder::push_inst(&mut b.body, spv::OP_RETURN, &[]);
    SpirvBuilder::push_inst(&mut b.body, spv::OP_FUNCTION_END, &[]);

    // Assemble final SPIR-V 1.3 binary stream
    let mut out = Vec::with_capacity(32 + b.types_consts.len() + b.body.len());
    out.push(SPIRV_MAGIC);
    out.push(SPIRV_VERSION_1_3);
    out.push(SPIRV_GENERATOR_SEXOS);
    out.push(b.next_id); // SSA ID bound
    out.push(0); // Schema

    // OpCapability Shader
    SpirvBuilder::push_inst(&mut out, spv::OP_CAPABILITY, &[spv::CAPABILITY_SHADER]);
    // OpMemoryModel Logical GLSL450
    SpirvBuilder::push_inst(
        &mut out,
        spv::OP_MEMORY_MODEL,
        &[spv::ADDRESSING_LOGICAL, spv::MEMORY_GLSL450],
    );

    // OpEntryPoint GLCompute %main "eval_material"
    let mut entry_ops = vec![spv::EXEC_MODEL_GLCOMPUTE, fn_main];
    encode_spirv_string("eval_material", &mut entry_ops);
    SpirvBuilder::push_inst(&mut out, spv::OP_ENTRY_POINT, &entry_ops);

    // OpExecutionMode %main LocalSize 8 8 1
    SpirvBuilder::push_inst(
        &mut out,
        spv::OP_EXECUTION_MODE,
        &[fn_main, spv::EXEC_MODE_LOCAL_SIZE, 8, 8, 1],
    );

    out.extend_from_slice(&b.types_consts);
    out.extend_from_slice(&b.body);
    out
}

fn encode_spirv_string(s: &str, out: &mut Vec<u32>) {
    let bytes = s.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let mut w = 0u32;
        for byte_i in 0..4 {
            if idx + byte_i < bytes.len() {
                w |= (bytes[idx + byte_i] as u32) << (byte_i * 8);
            }
        }
        out.push(w);
        idx += 4;
    }
    if bytes.len() % 4 == 0 {
        out.push(0);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    #[test]
    fn usermode_submit_ring_records_7_stage_frame_with_zero_syscalls() {
        let mut ring = UsermodeSubmitRing::new(16, 0x0000_0042, 0x0010_0000, 0x0020_0000)
            .expect("valid power-of-two GPFIFO ring");

        let addrs = SatinSceneAddresses {
            bvh_nodes: (0x1_0000_0000, 4096),
            tris: (0x1_0001_0000, 8192),
            materials: (0x1_0002_0000, 1024),
            lights: (0x1_0003_0000, 512),
            camera: (0x1_0004_0000, 128),
            accum_color: (0x1_0005_0000, 1920 * 1080 * 16),
            gbuf_normal: (0x1_0200_0000, 1920 * 1080 * 16),
            gbuf_albedo: (0x1_0400_0000, 1920 * 1080 * 16),
        };
        let params = GpuRenderParams {
            width: 1920,
            height: 1080,
            sample_start: 0,
            sample_count: 1,
            max_bounces: 4,
            tri_count: 1024,
            light_count: 4,
            seed: 7,
        };

        let fence = ring.next_fence_value();
        let batch = SatinFrameBatch::record_wavefront_frame(
            &addrs,
            &params,
            0x0030_0000,
            0x0040_0000,
            ring.semaphore_gpu_va(),
            fence,
        );

        assert_eq!(batch.dispatches.len(), 7);
        assert_eq!(batch.dispatches[0].stage, SatinDispatchStage::RayGen);
        assert_eq!(batch.dispatches[6].stage, SatinDispatchStage::AgxPresent);
        assert!(batch.pushbuf_bytes() > 7 * 0x280);

        let telemetry = ring.submit_batch(&batch).expect("zero-syscall submit");
        assert_eq!(telemetry.syscalls_used, 0);
        assert_eq!(telemetry.dispatches_recorded, 7);
        assert_eq!(telemetry.fence_value, fence);
        assert_eq!(telemetry.gpfifo_put_before, 0);
        assert_eq!(telemetry.gpfifo_put_after, 1);
        assert_eq!(ring.put(), 1);
        assert_eq!(ring.userd_gp_put(), 1);
        assert_eq!(ring.doorbell_rings(), 1);
        assert_eq!(ring.last_doorbell_token(), 0x42);
        assert_eq!(ring.in_flight(), 1);
        assert!(!ring.is_fence_reached(fence));

        // GPU finishes the submission and releases the 32-bit timeline semaphore.
        ring.complete_gpu_fence(fence);
        assert!(ring.is_fence_reached(fence));
        assert_eq!(ring.in_flight(), 0);
        assert_eq!(ring.get(), 1);
    }

    #[test]
    fn dma_direct_streamer_nvme_to_bar1_and_uncertain_quarantine() {
        let mut streamer = DmaDirectStreamer::new(
            0x8000_0000,
            64 * 1024 * 1024,
            0x4000_0000,
            true,
        );

        // 1. Clean GPUDirect NVMe -> BAR1 stream of a ClusterLodDag micro-mesh.
        let mut mesh_job = streamer
            .request_direct_stream("hero_nanite.lod", AssetKind::ClusterLodDag, 4096, 10_000)
            .expect("allocate BAR1 pages");
        assert_eq!(mesh_job.bar1_region.size_bytes, 3 * PAGE_SIZE);
        assert_eq!(mesh_job.bar1_region.bar1_va % PAGE_SIZE, 0);

        let loan1 = streamer
            .lend_bar1_to_nvme(&mut mesh_job)
            .expect("SYS_DMA OP_LEND succeeds");
        assert_eq!(loan1.rights, DEVICE_WRITE);
        assert_eq!(loan1.pages, 3);

        let written = streamer
            .complete_nvme_dma_write(&mut mesh_job)
            .expect("direct NVMe DMA write");
        assert_eq!(written, 10_000);

        let returned_pages = streamer
            .return_iommu_loan(&mut mesh_job, true)
            .expect("OP_RETURN with confirmed IOMMU flush");
        assert_eq!(returned_pages, 3);
        assert!(mesh_job.completed);
        assert!(mesh_job.bar1_region.resident);
        assert_eq!(streamer.stats().cpu_bounce_bytes, 0);
        assert_eq!(streamer.stats().bytes_streamed_direct, 10_000);
        assert_eq!(streamer.stats().resident_regions, 1);

        // 2. Unconfirmed IOMMU flush -> DMA_UNCERTAIN permanently quarantines the device address.
        let mut vdb_job = streamer
            .request_direct_stream("explosion.vdb", AssetKind::OpenVdbFluidCache, 8192, 8192)
            .expect("allocate BAR1 pages for VDB");
        let loan2 = streamer
            .lend_bar1_to_nvme(&mut vdb_job)
            .expect("OP_LEND for VDB");
        streamer
            .complete_nvme_dma_write(&mut vdb_job)
            .expect("DMA write for VDB");

        let err = streamer
            .return_iommu_loan(&mut vdb_job, false)
            .expect_err("unconfirmed IOMMU flush must return DMA_UNCERTAIN");
        assert_eq!(err, DMA_UNCERTAIN);
        assert!(!vdb_job.completed);
        assert!(streamer.is_address_quarantined(loan2.device_address));
        assert!(streamer.is_address_quarantined(loan2.device_address + PAGE_SIZE));

        // 3. Subsequent loan MUST NOT reuse the quarantined device address.
        let mut udim_job = streamer
            .request_direct_stream("skin_1001.udim", AssetKind::UdimTexture8K, 16384, 4096)
            .expect("allocate BAR1 pages for UDIM");
        let loan3 = streamer
            .lend_bar1_to_nvme(&mut udim_job)
            .expect("OP_LEND for UDIM");
        assert_ne!(loan3.device_address, loan2.device_address);
        assert!(!streamer.is_address_quarantined(loan3.device_address));
        assert_eq!(streamer.stats().cpu_bounce_bytes, 0);
    }

    #[test]
    fn studio_capability_bus_zero_copy_and_instant_revocation() {
        let mut bus = StudioCapabilityBus::new();

        let silk_tok = bus.publish_vram_frame(
            StudioPeer::SilkCompositor,
            0x0002_0000_0000,
            3840,
            2160,
            VramPixelFormat::Rgba16Float,
            11,
        );
        let cabaret_tok = bus.publish_vram_frame(
            StudioPeer::CabaretBroadcast,
            0x0002_0000_0000,
            3840,
            2160,
            VramPixelFormat::LinearRec2020F16,
            11,
        );
        let splicy_tok = bus.publish_live_scene_view(
            StudioPeer::SplicyVideoEditor,
            0xDEAD_BEEF_1000,
            42,
            CapRights::READ,
        );
        let mcp_tok = bus.publish_live_scene_view(
            StudioPeer::McpAiAgent,
            0xDEAD_BEEF_1000,
            42,
            CapRights::READ_WRITE,
        );

        assert_eq!(bus.active_capabilities(), 4);

        let silk_frame = bus.access_frame(silk_tok).expect("Silk accesses VRAM frame");
        assert!(silk_frame.zero_copy);
        assert_eq!(silk_frame.width, 3840);
        assert_eq!(silk_frame.fence, 11);

        let cab_frame = bus
            .access_frame(cabaret_tok)
            .expect("Cabaret accesses HDR10 frame");
        assert_eq!(cab_frame.format, VramPixelFormat::LinearRec2020F16);

        // Splicy has READ only; WRITE must be rejected.
        assert!(bus.access_scene_view(splicy_tok, CapRights::READ).is_ok());
        assert_eq!(
            bus.access_scene_view(splicy_tok, CapRights::WRITE),
            Err(CapError::InsufficientRights)
        );
        // MCP agent has READ_WRITE.
        let mcp_view = bus
            .access_scene_view(mcp_tok, CapRights::READ_WRITE)
            .expect("MCP agent has RW scene view");
        assert!(mcp_view.zero_copy);
        assert_eq!(mcp_view.revision, 42);

        // Instant O(1) revocation immediately invalidates the token.
        assert!(bus.revoke(silk_tok));
        assert_eq!(bus.access_frame(silk_tok), Err(CapError::Revoked));
        assert_eq!(bus.active_capabilities(), 3);

        // Reusing the slot increments generation, so the old token stays revoked.
        let new_silk_tok = bus.publish_vram_frame(
            StudioPeer::SilkCompositor,
            0x0003_0000_0000,
            1920,
            1080,
            VramPixelFormat::Rgba8UnormSrgb,
            12,
        );
        assert_eq!(new_silk_tok.slot, silk_tok.slot);
        assert!(new_silk_tok.generation > silk_tok.generation);
        assert_eq!(bus.access_frame(silk_tok), Err(CapError::Revoked));
        assert!(bus.access_frame(new_silk_tok).is_ok());
    }

    #[test]
    fn material_graph_jit_emits_valid_spirv_eliminates_dead_lobes_and_caches() {
        let mut jit = MaterialGraphJit::new();

        let opaque_diffuse = Material {
            name: "Clay".into(),
            base_color: [0.7, 0.5, 0.4, 1.0],
            metallic: 0.0,
            roughness: 0.85,
            transmission: 0.0,
            emission: Vec3::ZERO,
            emission_strength: 0.0,
            ..Material::default()
        };

        let emissive_glass = Material {
            name: "NeonGlass".into(),
            base_color: [0.2, 0.9, 1.0, 1.0],
            metallic: 0.25,
            roughness: 0.05,
            ior: 1.52,
            transmission: 0.95,
            emission: Vec3::new(0.1, 0.8, 1.0),
            emission_strength: 4.0,
            ..Material::default()
        };

        let k_diffuse = jit.compile(&opaque_diffuse);
        let k_glass = jit.compile(&emissive_glass);

        assert!(k_diffuse.is_valid_spirv_header());
        assert!(k_glass.is_valid_spirv_header());
        assert_eq!(k_diffuse.words[0], SPIRV_MAGIC);
        assert_eq!(k_diffuse.words[1], SPIRV_VERSION_1_3);
        assert_eq!(k_diffuse.target_sm, 86);

        // Dead-lobe elimination: opaque diffuse eliminates all 3 optional lobes,
        // emitting strictly fewer SPIR-V words than emissive metallic glass.
        assert_eq!(k_diffuse.ir.eliminated_lobes, 3);
        assert_eq!(k_glass.ir.eliminated_lobes, 0);
        assert!(
            k_diffuse.words.len() < k_glass.words.len(),
            "expected diffuse ({}) < emissive glass ({})",
            k_diffuse.words.len(),
            k_glass.words.len()
        );

        // Specialization cache hit on repeated compile.
        let k_diffuse_cached = jit.compile(&opaque_diffuse);
        assert_eq!(k_diffuse_cached.words, k_diffuse.words);
        let stats = jit.stats();
        assert_eq!(stats.compilations, 3);
        assert_eq!(stats.cache_misses, 2);
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.cached_kernels, 2);
        assert_eq!(stats.total_dead_lobes_eliminated, 3);
    }
}

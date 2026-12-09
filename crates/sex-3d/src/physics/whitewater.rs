// SPDX-License-Identifier: GPL-3.0-only
//! Narrow-band FLIP surface tracker and Blender-FLIP-Fluids / Ihmsen-style
//! secondary whitewater solver (Foam, Bubbles, Spray).
//!
//! Fluid particles are first classified by [`NarrowBandTracker`] into free-surface
//! particles, narrow-band particles, and deep interior core particles using a
//! 3D spatial hash. [`WhitewaterSim`] then evaluates wave-crest curvature,
//! trapped-air velocity convergence, and kinetic energy potentials to emit
//! `Spray`, `Foam`, and `Bubble` particles and advect them over time.

use crate::math::Vec3;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Deterministic PRNG

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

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

// ---------------------------------------------------------------------------
// Spatial Hash Helper

struct SpatialHash {
    inv_cell: f32,
    cells: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl SpatialHash {
    fn build(positions: &[Vec3], cell_size: f32) -> Self {
        let inv_cell = 1.0 / cell_size.max(1e-5);
        let mut cells: HashMap<(i64, i64, i64), Vec<usize>> =
            HashMap::with_capacity(positions.len());
        for (i, &p) in positions.iter().enumerate() {
            let key = Self::key_of(p, inv_cell);
            cells.entry(key).or_default().push(i);
        }
        Self { inv_cell, cells }
    }

    #[inline]
    fn key_of(p: Vec3, inv_cell: f32) -> (i64, i64, i64) {
        (
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        )
    }

    fn query_neighbors(&self, p: Vec3, radius: f32, mut f: impl FnMut(usize)) {
        let c = Self::key_of(p, self.inv_cell);
        let span = (radius * self.inv_cell).ceil().max(1.0) as i64;
        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    if let Some(bucket) = self.cells.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                        for &idx in bucket {
                            f(idx);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public Types

/// Secondary whitewater particle species.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WhitewaterKind {
    /// Buoyant surface foam floating on the air-liquid interface.
    Foam,
    /// Entrained underwater air bubbles rising toward the surface.
    Bubble,
    /// Ballistic airborne droplets ejected from energetic wave crests.
    Spray,
}

/// A single whitewater particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhitewaterParticle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub kind: WhitewaterKind,
    pub age: f32,
    pub max_age: f32,
    pub size: f32,
}

/// Configuration for [`WhitewaterSim`] emission and advection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhitewaterConfig {
    /// Minimum convex wave-crest curvature to trigger crest emission.
    pub crest_curvature_threshold: f32,
    /// Minimum neighbor velocity-difference divergence to trigger trapped-air bubbles.
    pub trapped_air_threshold: f32,
    /// Minimum kinetic energy `0.5 * |v|^2` required for whitewater emission.
    pub energy_threshold: f32,
    /// Emission rate multiplier for foam (particles per second per unit potential).
    pub foam_emission_rate: f32,
    /// Emission rate multiplier for bubbles (particles per second per unit potential).
    pub bubble_emission_rate: f32,
    /// Emission rate multiplier for spray (particles per second per unit potential).
    pub spray_emission_rate: f32,
    /// Upward buoyancy factor for bubbles (multiplies `-gravity`).
    pub bubble_buoyancy: f32,
    /// Air drag coefficient for ballistic spray (`1/s`).
    pub spray_drag: f32,
    /// Surface/water drag coefficient for foam and bubbles (`1/s`).
    pub foam_drag: f32,
    /// Minimum particle lifetime in seconds.
    pub min_lifetime: f32,
    /// Maximum particle lifetime in seconds.
    pub max_lifetime: f32,
    /// Thickness of the narrow-band surface layer in world units.
    pub narrow_band_thickness: f32,
    /// Neighbor search radius used for surface/curvature/trapped-air evaluation.
    pub neighbor_radius: f32,
    /// Base particle radius.
    pub particle_size: f32,
    /// Hard upper bound on active whitewater particles.
    pub max_particles: usize,
}

impl Default for WhitewaterConfig {
    fn default() -> Self {
        Self {
            crest_curvature_threshold: 0.35,
            trapped_air_threshold: 1.5,
            energy_threshold: 0.5,
            foam_emission_rate: 40.0,
            bubble_emission_rate: 30.0,
            spray_emission_rate: 25.0,
            bubble_buoyancy: 0.65,
            spray_drag: 0.4,
            foam_drag: 2.5,
            min_lifetime: 1.5,
            max_lifetime: 4.0,
            narrow_band_thickness: 0.35,
            neighbor_radius: 0.25,
            particle_size: 0.02,
            max_particles: 50_000,
        }
    }
}

/// Classification output from [`NarrowBandTracker::classify`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NarrowBandClassification {
    /// True if the particle lies directly on the free surface.
    pub is_surface: Vec<bool>,
    /// True if the particle is on the surface or within `band_thickness` of it.
    /// False indicates a deep interior core particle.
    pub is_narrow_band: Vec<bool>,
    /// Estimated outward unit surface normal per particle.
    pub normals: Vec<Vec3>,
    /// Estimated convex wave-crest curvature per particle (`>= 0`).
    pub curvatures: Vec<f32>,
    /// Neighbor count within `neighbor_radius` (excluding self).
    pub neighbor_counts: Vec<usize>,
}

impl NarrowBandClassification {
    pub fn narrow_band_count(&self) -> usize {
        self.is_narrow_band.iter().filter(|&&b| b).count()
    }

    pub fn interior_core_count(&self) -> usize {
        self.is_narrow_band.iter().filter(|&&b| !b).count()
    }
}

/// Classifies FLIP fluid particles into free-surface, narrow-band, and deep
/// interior core sets using spatial-hash neighbor density and surface curvature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NarrowBandTracker {
    /// Neighbor search radius in world units.
    pub neighbor_radius: f32,
    /// Particles with fewer neighbors than this are classified as free-surface.
    pub surface_neighbor_threshold: usize,
    /// Distance from any free-surface particle that remains in the narrow band.
    pub band_thickness: f32,
}

impl Default for NarrowBandTracker {
    fn default() -> Self {
        Self {
            neighbor_radius: 0.25,
            surface_neighbor_threshold: 14,
            band_thickness: 0.35,
        }
    }
}

impl NarrowBandTracker {
    pub fn new(neighbor_radius: f32, surface_neighbor_threshold: usize, band_thickness: f32) -> Self {
        Self {
            neighbor_radius: neighbor_radius.max(1e-4),
            surface_neighbor_threshold,
            band_thickness: band_thickness.max(0.0),
        }
    }

    /// Classify fluid particle positions into surface, narrow-band, and interior core,
    /// computing outward surface normals and convex crest curvatures.
    pub fn classify(&self, positions: &[Vec3]) -> NarrowBandClassification {
        let n = positions.len();
        if n == 0 {
            return NarrowBandClassification::default();
        }

        let r = self.neighbor_radius.max(1e-4);
        let r_sq = r * r;
        let hash = SpatialHash::build(positions, r);

        let mut is_surface = vec![false; n];
        let mut normals = vec![Vec3::ZERO; n];
        let mut neighbor_counts = vec![0usize; n];

        // Pass 1: neighbor count and outward normal estimate from center-of-mass asymmetry.
        for i in 0..n {
            let pi = positions[i];
            let mut count = 0usize;
            let mut offset_sum = Vec3::ZERO;
            hash.query_neighbors(pi, r, |j| {
                if j == i {
                    return;
                }
                let d = positions[j] - pi;
                let d2 = d.length_squared();
                if d2 <= r_sq && d2 > 1e-12 {
                    count += 1;
                    offset_sum += d;
                }
            });
            neighbor_counts[i] = count;
            if count == 0 {
                is_surface[i] = true;
                normals[i] = Vec3::Y;
            } else {
                let avg_offset = offset_sum / (count as f32);
                let asym = avg_offset.length();
                normals[i] = if asym > 1e-6 { -avg_offset / asym } else { Vec3::Y };
                is_surface[i] = count < self.surface_neighbor_threshold || asym > 0.28 * r;
            }
        }

        // Pass 2: Ihmsen-style convex surface curvature.
        let mut curvatures = vec![0.0f32; n];
        for i in 0..n {
            if !is_surface[i] {
                continue;
            }
            let pi = positions[i];
            let ni = normals[i];
            let mut curv = 0.0f32;
            let mut weight_sum = 0.0f32;
            hash.query_neighbors(pi, r, |j| {
                if j == i {
                    return;
                }
                let diff = positions[j] - pi;
                let d2 = diff.length_squared();
                if d2 <= r_sq && d2 > 1e-12 {
                    let dist = d2.sqrt();
                    let w = 1.0 - dist / r;
                    let x_ij = diff / dist;
                    // Convex crest: neighbor lies behind our outward normal plane.
                    if x_ij.dot(ni) <= 0.1 {
                        curv += (1.0 - ni.dot(normals[j])) * w;
                    }
                    weight_sum += w;
                }
            });
            if weight_sum > 1e-6 {
                curvatures[i] = (curv / weight_sum).max(0.0);
            } else {
                // Isolated droplet has high convex curvature.
                curvatures[i] = 1.0;
            }
        }

        // Pass 3: narrow-band classification (surface + particles within band_thickness of surface).
        let mut is_narrow_band = is_surface.clone();
        if self.band_thickness > 1e-6 {
            let bt = self.band_thickness;
            let bt_sq = bt * bt;
            for i in 0..n {
                if is_surface[i] {
                    continue;
                }
                let pi = positions[i];
                let mut near_surface = false;
                hash.query_neighbors(pi, bt, |j| {
                    if !near_surface && is_surface[j] && (positions[j] - pi).length_squared() <= bt_sq {
                        near_surface = true;
                    }
                });
                is_narrow_band[i] = near_surface;
            }
        }

        NarrowBandClassification {
            is_surface,
            is_narrow_band,
            normals,
            curvatures,
            neighbor_counts,
        }
    }
}

// ---------------------------------------------------------------------------
// Whitewater Solver

/// Secondary whitewater simulation (Foam, Bubbles, Spray) coupled to FLIP particles.
#[derive(Clone, Debug)]
pub struct WhitewaterSim {
    pub config: WhitewaterConfig,
    pub tracker: NarrowBandTracker,
    pub particles: Vec<WhitewaterParticle>,
    rng_state: u64,
}

impl WhitewaterSim {
    pub fn new(config: WhitewaterConfig) -> Self {
        let tracker = NarrowBandTracker::new(
            config.neighbor_radius,
            14,
            config.narrow_band_thickness,
        );
        Self {
            config,
            tracker,
            particles: Vec::new(),
            rng_state: 0x517C_C1B7_2722_0A95,
        }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng_state = seed;
        self
    }

    /// Count active particles of a specific [`WhitewaterKind`].
    pub fn count_by_kind(&self, kind: WhitewaterKind) -> usize {
        self.particles.iter().filter(|p| p.kind == kind).count()
    }

    /// Evaluate wave crests, trapped air, and kinetic energy on fluid particles
    /// to emit Spray, Foam, and Bubble whitewater particles.
    ///
    /// Returns the number of newly emitted whitewater particles.
    pub fn emit_from_fluid_particles(
        &mut self,
        fluid_pos: &[Vec3],
        fluid_vel: &[Vec3],
        dt: f32,
    ) -> usize {
        let n = fluid_pos.len().min(fluid_vel.len());
        if n == 0 || dt <= 0.0 || self.particles.len() >= self.config.max_particles {
            return 0;
        }

        let class = self.tracker.classify(&fluid_pos[..n]);
        let r = self.config.neighbor_radius.max(1e-4);
        let r_sq = r * r;
        let hash = SpatialHash::build(&fluid_pos[..n], r);
        let mut rng = Rng::new(self.rng_state);
        let mut emitted = 0usize;

        for i in 0..n {
            if self.particles.len() >= self.config.max_particles {
                break;
            }
            if !class.is_narrow_band[i] {
                continue;
            }

            let pi = fluid_pos[i];
            let vi = fluid_vel[i];
            let kinetic_energy = 0.5 * vi.length_squared();
            if kinetic_energy < self.config.energy_threshold {
                continue;
            }
            let energy_factor =
                ((kinetic_energy - self.config.energy_threshold) / self.config.energy_threshold.max(1e-4))
                    .clamp(0.0, 2.0);

            // Trapped-air potential from relative velocity convergence with neighbors.
            let mut trapped_air = 0.0f32;
            hash.query_neighbors(pi, r, |j| {
                if j == i {
                    return;
                }
                let x_ij = pi - fluid_pos[j];
                let d2 = x_ij.length_squared();
                if d2 <= r_sq && d2 > 1e-12 {
                    let dist = d2.sqrt();
                    let v_ij = vi - fluid_vel[j];
                    let v_mag = v_ij.length();
                    if v_mag > 1e-5 {
                        let w = 1.0 - dist / r;
                        let align = (v_ij / v_mag).dot(x_ij / dist);
                        trapped_air += v_mag * (1.0 - align) * 0.5 * w;
                    }
                }
            });

            let curv = class.curvatures[i];
            let normal = class.normals[i];

            // 1. Wave-crest Spray & Foam on free-surface particles.
            if class.is_surface[i] && curv >= self.config.crest_curvature_threshold {
                let crest_potential = ((curv - self.config.crest_curvature_threshold)
                    / self.config.crest_curvature_threshold.max(1e-4))
                    .clamp(0.0, 2.0)
                    + 0.25;

                // Spray emission
                let expected_spray =
                    self.config.spray_emission_rate * crest_potential * energy_factor * dt;
                let spray_n = stochastic_round(expected_spray, &mut rng);
                for _ in 0..spray_n {
                    if self.particles.len() >= self.config.max_particles {
                        break;
                    }
                    let jitter = Vec3::new(
                        rng.range(-0.5, 0.5),
                        rng.range(0.0, 0.5),
                        rng.range(-0.5, 0.5),
                    ) * (r * 0.25);
                    let launch = vi + normal * rng.range(0.2, 0.8);
                    self.particles.push(WhitewaterParticle {
                        pos: pi + jitter,
                        vel: launch,
                        kind: WhitewaterKind::Spray,
                        age: 0.0,
                        max_age: rng.range(self.config.min_lifetime, self.config.max_lifetime),
                        size: self.config.particle_size * rng.range(0.7, 1.3),
                    });
                    emitted += 1;
                }

                // Foam emission
                let expected_foam =
                    self.config.foam_emission_rate * crest_potential * energy_factor * dt;
                let foam_n = stochastic_round(expected_foam, &mut rng);
                for _ in 0..foam_n {
                    if self.particles.len() >= self.config.max_particles {
                        break;
                    }
                    let jitter = Vec3::new(
                        rng.range(-0.5, 0.5),
                        0.0,
                        rng.range(-0.5, 0.5),
                    ) * (r * 0.25);
                    self.particles.push(WhitewaterParticle {
                        pos: pi + jitter,
                        vel: vi,
                        kind: WhitewaterKind::Foam,
                        age: 0.0,
                        max_age: rng.range(self.config.min_lifetime, self.config.max_lifetime),
                        size: self.config.particle_size * rng.range(0.8, 1.4),
                    });
                    emitted += 1;
                }
            }

            // 2. Trapped-air Bubbles in turbulent regions.
            if trapped_air >= self.config.trapped_air_threshold {
                let ta_potential = ((trapped_air - self.config.trapped_air_threshold)
                    / self.config.trapped_air_threshold.max(1e-4))
                    .clamp(0.0, 2.0)
                    + 0.25;
                let expected_bubbles =
                    self.config.bubble_emission_rate * ta_potential * energy_factor * dt;
                let bubble_n = stochastic_round(expected_bubbles, &mut rng);
                for _ in 0..bubble_n {
                    if self.particles.len() >= self.config.max_particles {
                        break;
                    }
                    let jitter = Vec3::new(
                        rng.range(-0.5, 0.5),
                        rng.range(-0.5, 0.5),
                        rng.range(-0.5, 0.5),
                    ) * (r * 0.25);
                    self.particles.push(WhitewaterParticle {
                        pos: pi + jitter,
                        vel: vi * 0.5,
                        kind: WhitewaterKind::Bubble,
                        age: 0.0,
                        max_age: rng.range(self.config.min_lifetime, self.config.max_lifetime),
                        size: self.config.particle_size * rng.range(0.6, 1.2),
                    });
                    emitted += 1;
                }
            }
        }

        self.rng_state = rng.0;
        emitted
    }

    /// Advance all whitewater particles by `dt`:
    /// - `Spray`: ballistic gravity + air drag; converts to `Foam` upon landing on `surface_y`.
    /// - `Foam`: floats at `surface_y` with horizontal water drag.
    /// - `Bubble`: rises with buoyancy (`-gravity * bubble_buoyancy`) and converts to `Foam` upon reaching `surface_y`.
    /// - Expired particles (`age >= max_age`) are removed.
    pub fn step(&mut self, gravity: Vec3, surface_y: f32, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let spray_damp = (1.0 - self.config.spray_drag * dt).max(0.0);
        let water_damp = (1.0 - self.config.foam_drag * dt).max(0.0);
        let buoyancy_accel = -gravity * self.config.bubble_buoyancy;

        for p in &mut self.particles {
            p.age += dt;
            match p.kind {
                WhitewaterKind::Spray => {
                    p.vel += gravity * dt;
                    p.vel *= spray_damp;
                    p.pos += p.vel * dt;
                    if p.pos.y <= surface_y && p.vel.y < 0.0 {
                        p.pos.y = surface_y;
                        p.vel.y = 0.0;
                        p.kind = WhitewaterKind::Foam;
                    }
                }
                WhitewaterKind::Foam => {
                    p.vel.x *= water_damp;
                    p.vel.z *= water_damp;
                    p.vel.y = 0.0;
                    p.pos += p.vel * dt;
                    p.pos.y = surface_y;
                }
                WhitewaterKind::Bubble => {
                    p.vel += buoyancy_accel * dt;
                    p.vel *= water_damp;
                    p.pos += p.vel * dt;
                    if p.pos.y >= surface_y {
                        p.pos.y = surface_y;
                        p.vel.y = 0.0;
                        p.kind = WhitewaterKind::Foam;
                    }
                }
            }
        }

        self.particles.retain(|p| p.age < p.max_age);
    }
}

fn stochastic_round(expected: f32, rng: &mut Rng) -> usize {
    if expected <= 0.0 {
        return 0;
    }
    let base = expected.floor() as usize;
    let frac = expected - base as f32;
    if rng.next_f32() < frac {
        base + 1
    } else {
        base
    }
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_band_tracker_separates_surface_and_interior_core() {
        // 7x7x7 regular fluid block with spacing 0.1.
        let mut pts = Vec::new();
        for z in 0..7 {
            for y in 0..7 {
                for x in 0..7 {
                    pts.push(Vec3::new(x as f32 * 0.1, y as f32 * 0.1, z as f32 * 0.1));
                }
            }
        }
        let tracker = NarrowBandTracker::new(0.16, 15, 0.12);
        let class = tracker.classify(&pts);

        // Center particle (3,3,3) is deep interior core; corner (0,0,0) is free surface.
        let center_idx = (3 * 7 + 3) * 7 + 3;
        assert!(!class.is_surface[center_idx], "center should not be surface");
        assert!(!class.is_narrow_band[center_idx], "center should be interior core");
        assert!(class.is_surface[0], "corner (0,0,0) should be surface");
        assert!(class.is_narrow_band[0], "corner should be in narrow band");
        assert!(class.interior_core_count() > 0);
        assert!(class.narrow_band_count() > 0);
    }

    #[test]
    fn whitewater_emits_spray_foam_and_bubbles_from_turbulent_crest() {
        let mut cfg = WhitewaterConfig::default();
        cfg.neighbor_radius = 0.3;
        cfg.crest_curvature_threshold = 0.1;
        cfg.trapped_air_threshold = 0.5;
        cfg.energy_threshold = 0.2;
        cfg.spray_emission_rate = 100.0;
        cfg.foam_emission_rate = 100.0;
        cfg.bubble_emission_rate = 100.0;

        let mut sim = WhitewaterSim::new(cfg);

        // Build a small high-curvature turbulent wave crest with colliding velocities.
        let mut pos = Vec::new();
        let mut vel = Vec::new();
        for i in 0..20 {
            let t = i as f32 * 0.15;
            pos.push(Vec3::new(t, (t * 2.0).sin() * 0.2, 0.0));
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            vel.push(Vec3::new(sign * 3.0, 2.0, 0.0));
        }

        let emitted = sim.emit_from_fluid_particles(&pos, &vel, 0.1);
        assert!(emitted > 0, "expected whitewater emission");
        assert!(sim.count_by_kind(WhitewaterKind::Spray) > 0, "expected spray");
        assert!(sim.count_by_kind(WhitewaterKind::Foam) > 0, "expected foam");
        assert!(sim.count_by_kind(WhitewaterKind::Bubble) > 0, "expected bubbles");
    }

    #[test]
    fn whitewater_step_advects_spray_floats_foam_lifts_bubbles_and_expires() {
        let mut sim = WhitewaterSim::new(WhitewaterConfig::default());
        let surface_y = 0.0;
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        // 1. Spray starts above surface moving upward.
        sim.particles.push(WhitewaterParticle {
            pos: Vec3::new(0.0, 1.0, 0.0),
            vel: Vec3::new(1.0, 2.0, 0.0),
            kind: WhitewaterKind::Spray,
            age: 0.0,
            max_age: 5.0,
            size: 0.02,
        });
        // 2. Foam starts on surface moving horizontally.
        sim.particles.push(WhitewaterParticle {
            pos: Vec3::new(0.0, surface_y, 0.0),
            vel: Vec3::new(2.0, 0.5, 0.0),
            kind: WhitewaterKind::Foam,
            age: 0.0,
            max_age: 5.0,
            size: 0.02,
        });
        // 3. Bubble starts underwater and should rise and convert to Foam.
        sim.particles.push(WhitewaterParticle {
            pos: Vec3::new(0.0, -0.3, 0.0),
            vel: Vec3::ZERO,
            kind: WhitewaterKind::Bubble,
            age: 0.0,
            max_age: 5.0,
            size: 0.02,
        });
        // 4. Short-lived particle that should expire.
        sim.particles.push(WhitewaterParticle {
            pos: Vec3::new(0.0, surface_y, 0.0),
            vel: Vec3::ZERO,
            kind: WhitewaterKind::Foam,
            age: 0.0,
            max_age: 0.05,
            size: 0.02,
        });

        // Step once: short-lived expires, foam stays on surface, bubble rises.
        sim.step(gravity, surface_y, 0.06);
        assert_eq!(sim.particles.len(), 3, "expired particle should be removed");
        assert!(sim.particles[0].pos.y > 1.0, "spray should rise initially");
        assert!((sim.particles[1].pos.y - surface_y).abs() < 1e-6, "foam stays on surface");
        assert!(sim.particles[1].pos.x > 0.0, "foam advects horizontally");
        assert!(sim.particles[2].pos.y > -0.3, "bubble rises under buoyancy");

        // Step until bubble surfaces and spray lands.
        for _ in 0..40 {
            sim.step(gravity, surface_y, 0.05);
        }
        assert_eq!(sim.particles[2].kind, WhitewaterKind::Foam, "surfaced bubble converts to foam");
        assert!((sim.particles[2].pos.y - surface_y).abs() < 1e-6);
        assert_eq!(sim.particles[0].kind, WhitewaterKind::Foam, "landed spray converts to foam");
    }
}

// SPDX-License-Identifier: GPL-3.0-only
//! WGSL compute shaders for Polymour's GPU backend:
//! 1. `PATH_TRACE_WGSL` — iterative BVH path tracer (GGX metal/dielectric, glass transmission,
//!    emissives, NEE direct lights, smooth normals, G-buffer output).
//! 2. `ATROUS_DENOISE_WGSL` — edge-stopping 5x5 A-Trous wavelet denoiser guided by albedo & normal.
//! 3. `WHITEWATER_ADVECT_WGSL` — parallel FLIP Spray / Foam / Bubble advection kernel.

pub const PATH_TRACE_WGSL: &str = r#"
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

struct Camera {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sky_fov: vec4<f32>,
};

struct Params {
    width: u32,
    height: u32,
    sample_start: u32,
    sample_count: u32,
    max_bounces: u32,
    tri_count: u32,
    light_count: u32,
    seed: u32,
};

@group(0) @binding(0) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read> lights: array<Light>;
@group(0) @binding(4) var<uniform> cam: Camera;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gbuf_normal: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> gbuf_albedo: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const EPS: f32 = 1e-4;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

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

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    tri_idx: u32,
    hit: bool,
};

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, tmax_in: f32) -> Hit {
    var best: Hit;
    best.t = tmax_in;
    best.hit = false;
    if (params.tri_count == 0u) {
        return best;
    }

    let inv_d = 1.0 / select(rd, vec3<f32>(1e-12), abs(rd) < vec3<f32>(1e-12));
    var stack: array<u32, 32>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp -= 1;
        let idx = stack[sp];
        let node = bvh_nodes[idx];
        if (hit_aabb(ro, inv_d, node.min_b, node.max_b, best.t) >= best.t) {
            continue;
        }
        if (node.count > 0u) {
            for (var i: u32 = 0u; i < node.count; i += 1u) {
                let ti = node.first + i;
                let tri = tris[ti];
                let p = cross(rd, tri.e2);
                let det = dot(tri.e1, p);
                if (abs(det) < 1e-10) {
                    continue;
                }
                let inv_det = 1.0 / det;
                let s = ro - tri.v0;
                let u = dot(s, p) * inv_det;
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                let q = cross(s, tri.e1);
                let v = dot(rd, q) * inv_det;
                if (v < 0.0 || (u + v) > 1.0) {
                    continue;
                }
                let t = dot(tri.e2, q) * inv_det;
                if (t > EPS && t < best.t) {
                    best.t = t;
                    best.u = u;
                    best.v = v;
                    best.tri_idx = ti;
                    best.hit = true;
                }
            }
        } else {
            let l = node.first;
            let r = l + 1u;
            let dl = hit_aabb(ro, inv_d, bvh_nodes[l].min_b, bvh_nodes[l].max_b, best.t);
            let dr = hit_aabb(ro, inv_d, bvh_nodes[r].min_b, bvh_nodes[r].max_b, best.t);
            if (dl < dr) {
                if (dr < best.t && sp < 31) { stack[sp] = r; sp += 1; }
                if (dl < best.t && sp < 31) { stack[sp] = l; sp += 1; }
            } else {
                if (dl < best.t && sp < 31) { stack[sp] = l; sp += 1; }
                if (dr < best.t && sp < 31) { stack[sp] = r; sp += 1; }
            }
        }
    }
    return best;
}

fn occluded(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> bool {
    let h = trace_bvh(ro, rd, tmax);
    return h.hit;
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u1));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

fn schlick_fresnel(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pix = gid.y * params.width + gid.x;
    var rng = pcg_hash(pix ^ (params.seed * 1664525u + 1013904223u));

    let aspect = cam.origin.w;
    let tan_half_fov = cam.sky_fov.w;
    let inv_w = 1.0 / f32(params.width);
    let inv_h = 1.0 / f32(params.height);

    var sum_rad = vec3<f32>(0.0);
    var first_normal = vec3<f32>(0.0, 0.0, 1.0);
    var first_albedo = cam.sky_fov.xyz;

    for (var s: u32 = 0u; s < params.sample_count; s += 1u) {
        let jx = rand01(&rng);
        let jy = rand01(&rng);
        let ndc_x = ((f32(gid.x) + jx) * inv_w) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(gid.y) + jy) * inv_h) * 2.0;

        var ro = cam.origin.xyz;
        var rd = normalize(
            cam.forward.xyz
            + cam.right.xyz * (ndc_x * aspect * tan_half_fov)
            + cam.up.xyz * (ndc_y * tan_half_fov)
        );
        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);

        for (var bounce: u32 = 0u; bounce < params.max_bounces; bounce += 1u) {
            let h = trace_bvh(ro, rd, 1e20);
            if (!h.hit) {
                rad += throughput * cam.sky_fov.xyz;
                break;
            }
            let tri = tris[h.tri_idx];
            let mat = materials[tri.mat_id];
            let pos = ro + rd * h.t;
            let w0 = 1.0 - h.u - h.v;
            var n = normalize(tri.n0 * w0 + tri.n1 * h.u + tri.n2 * h.v);
            let front_face = dot(rd, n) < 0.0;
            if (!front_face) {
                n = -n;
            }

            let base_col = mat.base_color_metallic.xyz;
            let metallic = mat.base_color_metallic.w;
            let roughness = mat.rough_trans_ior_emstr.x;
            let transmission = mat.rough_trans_ior_emstr.y;
            let ior = mat.rough_trans_ior_emstr.z;
            let em_str = mat.rough_trans_ior_emstr.w;

            if (bounce == 0u && s == 0u) {
                first_normal = n;
                first_albedo = base_col;
            }

            // Emissive contribution
            if (em_str > 0.0) {
                rad += throughput * mat.emission.xyz * em_str;
            }

            // Direct lighting (Next-Event Estimation) for opaque/glossy surfaces
            if (transmission < 0.5) {
                for (var li: u32 = 0u; li < params.light_count; li += 1u) {
                    let light = lights[li];
                    var ldir: vec3<f32>;
                    var dist: f32;
                    var atten: f32;
                    if (light.pos_kind.w > 0.5) {
                        // Sun light
                        ldir = normalize(light.dir_spot.xyz);
                        dist = 1e19;
                        atten = 1.0;
                    } else {
                        // Point / spherical light with soft jitter
                        let r = light.color_radius.w;
                        let jitter = sample_cosine_hemisphere(n, rand01(&rng), rand01(&rng)) * (r * 0.35);
                        let to_l = (light.pos_kind.xyz + jitter) - pos;
                        let d2 = max(dot(to_l, to_l), 0.01);
                        dist = sqrt(d2);
                        ldir = to_l / dist;
                        atten = 1.0 / d2;
                    }
                    let ndotl = dot(n, ldir);
                    if (ndotl > 0.0 && !occluded(pos + n * EPS, ldir, dist - EPS * 2.0)) {
                        let vdir = -rd;
                        let hdir = normalize(ldir + vdir);
                        let ndoth = max(dot(n, hdir), 0.0);
                        let ndotv = max(dot(n, vdir), 0.001);
                        let f0 = mix(vec3<f32>(0.04), base_col, metallic);
                        let fres = schlick_fresnel(max(dot(hdir, vdir), 0.0), f0);
                        let a2 = max(roughness * roughness * roughness * roughness, 0.0004);
                        let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                        let spec = (a2 / (PI * denom * denom + 1e-6)) * fres / max(4.0 * ndotl * ndotv, 0.05);
                        let diff = (vec3<f32>(1.0) - fres) * (1.0 - metallic) * base_col * (1.0 / PI);
                        rad += throughput * (diff + min(spec, vec3<f32>(8.0))) * light.color_radius.xyz * atten * ndotl;
                    }
                }
            }

            // Scatter next ray
            let pick = rand01(&rng);
            if (transmission > 0.0 && pick < transmission) {
                let eta = select(ior, 1.0 / ior, front_face);
                let cos_i = min(dot(-rd, n), 1.0);
                let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
                let r0 = (1.0 - ior) / (1.0 + ior);
                let r0_sq = r0 * r0;
                let fres_s = r0_sq + (1.0 - r0_sq) * pow(1.0 - cos_i, 5.0);
                if (sin2_t > 1.0 || rand01(&rng) < fres_s) {
                    rd = normalize(reflect(rd, n));
                    ro = pos + n * EPS;
                } else {
                    rd = normalize(refract(rd, n, eta));
                    ro = pos - n * EPS * 2.0;
                    throughput *= mix(vec3<f32>(1.0), base_col, 0.25);
                }
            } else {
                let f0 = mix(vec3<f32>(0.04), base_col, metallic);
                let spec_prob = clamp(max(metallic, 0.08 + (1.0 - roughness) * 0.5), 0.05, 0.95);
                if (rand01(&rng) < spec_prob) {
                    let refl = reflect(rd, n);
                    let lobe = sample_cosine_hemisphere(n, rand01(&rng), rand01(&rng));
                    rd = normalize(mix(refl, lobe, roughness * roughness));
                    if (dot(rd, n) <= 0.0) {
                        rd = sample_cosine_hemisphere(n, rand01(&rng), rand01(&rng));
                    }
                    throughput *= mix(vec3<f32>(1.0), base_col, metallic) / spec_prob * 0.85;
                } else {
                    rd = sample_cosine_hemisphere(n, rand01(&rng), rand01(&rng));
                    throughput *= base_col * (1.0 - metallic) / (1.0 - spec_prob);
                }
                ro = pos + n * EPS;
            }

            // Russian roulette
            if (bounce >= 2u) {
                let p = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                if (rand01(&rng) > p) {
                    break;
                }
                throughput /= p;
            }
        }
        sum_rad += min(rad, vec3<f32>(20.0));
    }

    if (params.sample_start == 0u) {
        accum_color[pix] = vec4<f32>(sum_rad, f32(params.sample_count));
        gbuf_normal[pix] = vec4<f32>(first_normal, 1.0);
        gbuf_albedo[pix] = vec4<f32>(first_albedo, 1.0);
    } else {
        let prev = accum_color[pix];
        accum_color[pix] = vec4<f32>(prev.xyz + sum_rad, prev.w + f32(params.sample_count));
    }
}
"#;

pub const ATROUS_DENOISE_WGSL: &str = r#"
struct DenoiseParams {
    width: u32,
    height: u32,
    step_size: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dparams: DenoiseParams;
@group(0) @binding(1) var<storage, read> src_color: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf_normal: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_albedo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_color: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dparams.width || gid.y >= dparams.height) {
        return;
    }
    let w = i32(dparams.width);
    let h = i32(dparams.height);
    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let center_idx = gid.y * dparams.width + gid.x;

    let c0_raw = src_color[center_idx];
    let inv_s0 = 1.0 / max(c0_raw.w, 1.0);
    let c0 = c0_raw.xyz * inv_s0;
    let n0 = gbuf_normal[center_idx].xyz;
    let a0 = gbuf_albedo[center_idx].xyz;

    let kernel = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);
    let step = i32(dparams.step_size);

    var accum = vec3<f32>(0.0);
    var wsum = 0.0;

    for (var dy: i32 = -2; dy <= 2; dy += 1) {
        let ny = clamp(cy + dy * step, 0, h - 1);
        let ky = kernel[abs(dy)];
        for (var dx: i32 = -2; dx <= 2; dx += 1) {
            let nx = clamp(cx + dx * step, 0, w - 1);
            let idx = u32(ny * w + nx);
            let cr = src_color[idx];
            let c1 = cr.xyz / max(cr.w, 1.0);
            let n1 = gbuf_normal[idx].xyz;
            let a1 = gbuf_albedo[idx].xyz;

            let dc = c0 - c1;
            let wc = exp(-dot(dc, dc) / 0.35);
            let dn = n0 - n1;
            let wn = exp(-dot(dn, dn) / 0.12);
            let da = a0 - a1;
            let wa = exp(-dot(da, da) / 0.15);

            let wt = kernel[abs(dx)] * ky * wc * wn * wa;
            accum += c1 * wt;
            wsum += wt;
        }
    }

    let out_col = accum / max(wsum, 1e-6);
    dst_color[center_idx] = vec4<f32>(out_col, 1.0);
}
"#;

pub const WHITEWATER_ADVECT_WGSL: &str = r#"
struct WwParticle {
    pos_age: vec4<f32>,
    vel_max_age: vec4<f32>,
    props: vec4<f32>,
};

struct WwParams {
    gravity: vec3<f32>,
    surface_y: f32,
    dt: f32,
    count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> wp: WwParams;
@group(0) @binding(1) var<storage, read_write> particles: array<WwParticle>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= wp.count) {
        return;
    }
    var p = particles[i];
    var pos = p.pos_age.xyz;
    var age = p.pos_age.w + wp.dt;
    var vel = p.vel_max_age.xyz;
    var kind = i32(round(p.props.x));
    let buoyancy = p.props.z;
    let drag = p.props.w;

    if (kind == 2) {
        // Spray: ballistic gravity + air drag, converts to Foam on hitting surface_y
        vel += wp.gravity * wp.dt;
        vel *= max(0.0, 1.0 - drag * wp.dt);
        pos += vel * wp.dt;
        if (pos.y <= wp.surface_y) {
            pos.y = wp.surface_y;
            vel.y = 0.0;
            kind = 0;
        }
    } else if (kind == 1) {
        // Bubble: rises with buoyancy, converts to Foam on surfacing
        vel.y += buoyancy * wp.dt;
        vel *= max(0.0, 1.0 - drag * 2.0 * wp.dt);
        pos += vel * wp.dt;
        if (pos.y >= wp.surface_y) {
            pos.y = wp.surface_y;
            vel.y = 0.0;
            kind = 0;
        }
    } else {
        // Foam: glides along surface_y with surface damping
        vel.y = 0.0;
        vel *= max(0.0, 1.0 - drag * 1.5 * wp.dt);
        pos += vel * wp.dt;
        pos.y = wp.surface_y;
    }

    p.pos_age = vec4<f32>(pos, age);
    p.vel_max_age = vec4<f32>(vel, p.vel_max_age.w);
    p.props.x = f32(kind);
    particles[i] = p;
}
"#;

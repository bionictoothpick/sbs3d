// sbs3d effects. Every pass draws one full-screen triangle into a texture at
// the effect resolution. Passes that aren't needed are never run.
//
//   fs_tensor    edge direction (structure tensor) of the source
//   fs_blur      separable Gaussian (smooths the tensor)
//   fs_kuwahara  anisotropic Kuwahara: painted strokes that follow edges
//   fs_dog       two-scale Gaussian of brightness for ink lines (XDoG)
//   fs_combine   colour, bands, halftone, fill, ink lines, paper

struct E {
    size: vec2<f32>,        // effect resolution in pixels
    depth_size: vec2<f32>,
    dir: vec2<f32>,         // blur direction (1,0) or (0,1)
    sigma: f32,
    stage: f32,             // fs_dog: 0 = from colour, 1 = second direction
    brush: f32,
    bands: f32,
    lines: f32,
    colour: f32,
    fill: f32,
    halftone: f32,
    paper: f32,
    depth_lines: f32,
};

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var<uniform> U: E;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

fn a_at(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(tex_a, smp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

// ------------------------------------------------------------------ tensor
@fragment
fn fs_tensor(in: VsOut) -> @location(0) vec4<f32> {
    let d = 1.0 / U.size;
    let tl = a_at(in.uv + vec2<f32>(-d.x, -d.y)).rgb;
    let t  = a_at(in.uv + vec2<f32>(0.0, -d.y)).rgb;
    let tr = a_at(in.uv + vec2<f32>(d.x, -d.y)).rgb;
    let l  = a_at(in.uv + vec2<f32>(-d.x, 0.0)).rgb;
    let r  = a_at(in.uv + vec2<f32>(d.x, 0.0)).rgb;
    let bl = a_at(in.uv + vec2<f32>(-d.x, d.y)).rgb;
    let b  = a_at(in.uv + vec2<f32>(0.0, d.y)).rgb;
    let br = a_at(in.uv + vec2<f32>(d.x, d.y)).rgb;
    let gx = (tr + 2.0 * r + br - tl - 2.0 * l - bl) * 0.25;
    let gy = (bl + 2.0 * b + br - tl - 2.0 * t - tr) * 0.25;
    return vec4<f32>(dot(gx, gx), dot(gy, gy), dot(gx, gy), 1.0);
}

// ------------------------------------------------------------------ blur
@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let d = U.dir / U.size;
    let r = i32(ceil(U.sigma * 2.5));
    var acc = vec4<f32>(0.0);
    var ws = 0.0;
    for (var i: i32 = -r; i <= r; i = i + 1) {
        let w = exp(-f32(i * i) / (2.0 * U.sigma * U.sigma));
        acc = acc + a_at(in.uv + d * f32(i)) * w;
        ws = ws + w;
    }
    return acc / ws;
}

// ------------------------------------------------------------------ kuwahara
// Anisotropic Kuwahara (Kyprianidis et al.) with polynomial sector weights.
// tex_a = source colour, tex_b = smoothed structure tensor.
@fragment
fn fs_kuwahara(in: VsOut) -> @location(0) vec4<f32> {
    let t = textureSampleLevel(tex_b, smp, in.uv, 0.0);
    let e_ = t.x;
    let g_ = t.y;
    let f_ = t.z;
    let disc = sqrt((e_ - g_) * (e_ - g_) + 4.0 * f_ * f_);
    let l1 = 0.5 * (e_ + g_ + disc);
    let l2 = 0.5 * (e_ + g_ - disc);
    var v = vec2<f32>(l1 - e_, -f_);
    if (length(v) > 0.0) {
        v = normalize(v);
    } else {
        v = vec2<f32>(0.0, 1.0);
    }
    let phi = -atan2(v.y, v.x);
    var aniso = 0.0;
    if (l1 + l2 > 0.0) {
        aniso = (l1 - l2) / (l1 + l2);
    }

    let radius = max(U.brush, 1.0);
    let a = radius * clamp(1.0 + aniso, 0.1, 2.0);
    let b = radius * clamp(1.0 / (1.0 + aniso), 0.1, 2.0);
    let cp = cos(phi);
    let sp = sin(phi);
    let max_x = i32(ceil(sqrt(a * a * cp * cp + b * b * sp * sp)));
    let max_y = i32(ceil(sqrt(a * a * sp * sp + b * b * cp * cp)));

    let zeta = 2.0 / radius;
    let zero_cross = 0.58;
    let szc = sin(zero_cross);
    let eta = (zeta + cos(zero_cross)) / (szc * szc);

    var m: array<vec4<f32>, 8>;
    var s: array<vec3<f32>, 8>;
    for (var y: i32 = -max_y; y <= max_y; y = y + 1) {
        for (var x: i32 = -max_x; x <= max_x; x = x + 1) {
            let p = vec2<f32>(f32(x), f32(y));
            let v0 = vec2<f32>((cp * p.x - sp * p.y) * 0.5 / a, (sp * p.x + cp * p.y) * 0.5 / b);
            if (dot(v0, v0) > 0.25) {
                continue;
            }
            let c = clamp(a_at(in.uv + p / U.size).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            var w: array<f32, 8>;
            var vxx = zeta - eta * v0.x * v0.x;
            var vyy = zeta - eta * v0.y * v0.y;
            var z = max(0.0, v0.y + vxx);
            w[0] = z * z;
            z = max(0.0, -v0.x + vyy);
            w[2] = z * z;
            z = max(0.0, -v0.y + vxx);
            w[4] = z * z;
            z = max(0.0, v0.x + vyy);
            w[6] = z * z;
            let v2 = 0.70710678 * vec2<f32>(v0.x - v0.y, v0.x + v0.y);
            vxx = zeta - eta * v2.x * v2.x;
            vyy = zeta - eta * v2.y * v2.y;
            z = max(0.0, v2.y + vxx);
            w[1] = z * z;
            z = max(0.0, -v2.x + vyy);
            w[3] = z * z;
            z = max(0.0, -v2.y + vxx);
            w[5] = z * z;
            z = max(0.0, v2.x + vyy);
            w[7] = z * z;
            var sum = 0.0;
            for (var k: i32 = 0; k < 8; k = k + 1) {
                sum = sum + w[k];
            }
            let g = exp(-3.125 * dot(v0, v0)) / max(sum, 1e-6);
            for (var k: i32 = 0; k < 8; k = k + 1) {
                let wk = w[k] * g;
                m[k] = m[k] + vec4<f32>(c * wk, wk);
                s[k] = s[k] + c * c * wk;
            }
        }
    }

    let hardness = 8.0;
    let sharpness = 8.0;
    var outc = vec4<f32>(0.0);
    for (var k: i32 = 0; k < 8; k = k + 1) {
        if (m[k].w <= 0.0) {
            continue;
        }
        let mu = m[k].rgb / m[k].w;
        let sv = abs(s[k] / m[k].w - mu * mu);
        let sig2 = sv.r + sv.g + sv.b;
        let wk = 1.0 / (1.0 + pow(hardness * 1000.0 * sig2, 0.5 * sharpness));
        outc = outc + vec4<f32>(mu * wk, wk);
    }
    if (outc.w <= 0.0) {
        return vec4<f32>(a_at(in.uv).rgb, 1.0);
    }
    return vec4<f32>(clamp(outc.rgb / outc.w, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ------------------------------------------------------------------ DoG
// Two Gaussians of brightness (sigma and 1.6 sigma), one direction per pass.
@fragment
fn fs_dog(in: VsOut) -> @location(0) vec4<f32> {
    let d = U.dir / U.size;
    let s1 = U.sigma;
    let s2 = U.sigma * 1.6;
    let r = i32(ceil(s2 * 2.5));
    var a1 = 0.0;
    var w1 = 0.0;
    var a2 = 0.0;
    var w2 = 0.0;
    for (var i: i32 = -r; i <= r; i = i + 1) {
        let c = a_at(in.uv + d * f32(i));
        var v1 = luma(c.rgb);
        var v2 = v1;
        if (U.stage > 0.5) {
            v1 = c.r;
            v2 = c.g;
        }
        let fi = f32(i * i);
        let k1 = exp(-fi / (2.0 * s1 * s1));
        let k2 = exp(-fi / (2.0 * s2 * s2));
        a1 = a1 + v1 * k1;
        w1 = w1 + k1;
        a2 = a2 + v2 * k2;
        w2 = w2 + k2;
    }
    return vec4<f32>(a1 / w1, a2 / w2, 0.0, 1.0);
}

// ------------------------------------------------------------------ combine
fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash(i);
    let b = hash(i + vec2<f32>(1.0, 0.0));
    let c = hash(i + vec2<f32>(0.0, 1.0));
    let d = hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn depth_at(uv: vec2<f32>) -> f32 {
    let sz = U.depth_size;
    let f = clamp(uv * sz - 0.5, vec2<f32>(0.0), sz - 1.0);
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + vec2<i32>(1), vec2<i32>(sz) - 1);
    let t = f - floor(f);
    let a = textureLoad(depth_tex, vec2<i32>(i0.x, i0.y), 0).r;
    let b = textureLoad(depth_tex, vec2<i32>(i1.x, i0.y), 0).r;
    let c = textureLoad(depth_tex, vec2<i32>(i0.x, i1.y), 0).r;
    let d = textureLoad(depth_tex, vec2<i32>(i1.x, i1.y), 0).r;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

@fragment
fn fs_combine(in: VsOut) -> @location(0) vec4<f32> {
    var col = a_at(in.uv).rgb;
    let px = in.uv * U.size;

    // colour: 0 = black and white, 1 = unchanged, >1 = boosted
    col = clamp(mix(vec3<f32>(luma(col)), col, U.colour), vec3<f32>(0.0), vec3<f32>(1.0));

    // brightness bands that keep the hue
    if (U.bands >= 2.0) {
        let y = luma(col);
        let yq = (floor(y * U.bands) + 0.5) / U.bands;
        if (y < 0.001) {
            col = vec3<f32>(yq);
        } else {
            col = clamp(col * (yq / y), vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    // comic halftone dots in the darker areas
    if (U.halftone > 0.0) {
        let cell = 7.0;
        let rp = vec2<f32>(px.x - px.y, px.x + px.y) * 0.70710678 / cell;
        let f = fract(rp) - 0.5;
        let dark = 1.0 - luma(col);
        let radius = sqrt(dark) * 0.62;
        let dotm = 1.0 - smoothstep(radius - 0.08, radius + 0.08, length(f));
        col = mix(col, col * 0.45, dotm * U.halftone);
    }

    // fill: fade the colour towards white paper (0 = lines only)
    col = mix(vec3<f32>(1.0), col, U.fill);

    // ink lines from the difference of Gaussians
    var ink = 0.0;
    if (U.lines > 0.0) {
        let g = textureSampleLevel(tex_b, smp, in.uv, 0.0);
        let dd = g.r - 0.985 * g.g;
        let sharp = 60.0 + 40.0 * U.lines;
        var e = 1.0;
        if (dd < 0.0) {
            e = 1.0 + tanh(sharp * dd);
        }
        ink = clamp(1.0 - e, 0.0, 1.0) * min(U.lines, 1.0);
    }
    // outlines where objects separate in depth
    if (U.depth_lines > 0.5) {
        let od = max(vec2<f32>(1.5) / U.size, 1.0 / U.depth_size);
        let dx = depth_at(in.uv + vec2<f32>(od.x, 0.0)) - depth_at(in.uv - vec2<f32>(od.x, 0.0));
        let dy = depth_at(in.uv + vec2<f32>(0.0, od.y)) - depth_at(in.uv - vec2<f32>(0.0, od.y));
        ink = max(ink, smoothstep(0.05, 0.14, length(vec2<f32>(dx, dy))));
    }
    col = col * (1.0 - 0.92 * ink);

    // paper grain and a warm tint
    if (U.paper > 0.0) {
        let n = vnoise(px * 0.5) * 0.6 + vnoise(px * 0.13) * 0.4;
        let tint = vec3<f32>(1.0, 0.97, 0.9) * (0.9 + 0.1 * n);
        col = col * mix(vec3<f32>(1.0), tint, U.paper);
    }
    return vec4<f32>(col, 1.0);
}

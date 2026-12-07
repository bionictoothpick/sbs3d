//! GPU side-by-side renderer: a WGSL shader draws the stereo pair straight
//! into the output window from two textures (the source frame and the depth
//! map), so no SBS image is ever built on the CPU.

use crate::capture::Frame;
use crate::stereo::DepthMap;
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use std::sync::Arc;

const SHADER_BODY: &str = r#"
struct Params {
    strength: f32,      // total parallax as fraction of width
    convergence: f32,   // depth on the screen plane
    swap: f32,
    show_depth: f32,
    depth_size: vec2<f32>,
    anaglyph: f32,      // 0 = side-by-side, 1..3 = colour-filter glasses
    _pad: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var src_smp: sampler;
@group(0) @binding(3) var<uniform> P: Params;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    // one triangle covering the viewport
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

fn depth_at(uv: vec2<f32>) -> f32 {
    // manual bilinear (R32Float isn't filterable everywhere)
    let sz = P.depth_size;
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

fn eye(x: f32, y: f32, is_right: bool) -> vec3<f32> {
    let d = depth_at(vec2<f32>(x, y));
    let shift = (d - P.convergence) * P.strength * 0.5;
    let sx = select(x - shift, x + shift, is_right);
    return textureSampleLevel(src_tex, src_smp, vec2<f32>(clamp(sx, 0.0, 1.0), y), 0.0).rgb;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    if (P.anaglyph > 0.5 && P.show_depth < 0.5) {
        // one full-size image; each eye's view is filtered for its lens
        var l = eye(in.uv.x, in.uv.y, false);
        var r = eye(in.uv.x, in.uv.y, true);
        if (P.swap > 0.5) { let t = l; l = r; r = t; }
        let i = clamp(u32(P.anaglyph + 0.5), 1u, 3u) - 1u;
        let c = l * ANA_L[i] + r * ANA_R[i];
        return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    let right_half = in.uv.x >= 0.5;
    let x = fract(in.uv.x * 2.0);           // position inside this eye's image
    let uv = vec2<f32>(x, in.uv.y);
    let d = depth_at(uv);
    if (P.show_depth > 0.5) {
        return vec4<f32>(d, d, d, 1.0);
    }
    // near content shifts right in the left eye, left in the right eye
    var is_right = right_half;
    if (P.swap > 0.5) { is_right = !is_right; }
    let shift = (d - P.convergence) * P.strength * 0.5;
    let sx = select(x - shift, x + shift, is_right);
    let c = textureSampleLevel(src_tex, src_smp, vec2<f32>(clamp(sx, 0.0, 1.0), in.uv.y), 0.0);
    return vec4<f32>(c.rgb, 1.0);
}
"#;


/// Cartoon pass: runs once per new frame at source resolution and writes a
/// cartoon copy of the frame, which the stereo pass then uses as its source.
const CARTOON_SHADER: &str = r#"
struct C {
    bands: f32,
    outline: f32,      // line thickness in source pixels (0 = none)
    smooth_amt: f32,   // 0..1 flattening of colour areas
    sat: f32,          // colour boost
    src_size: vec2<f32>,
    depth_size: vec2<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var<uniform> P: C;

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

fn src(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(src_tex, smp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn depth_at(uv: vec2<f32>) -> f32 {
    let sz = P.depth_size;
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
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let px = 1.0 / P.src_size;
    let c0 = src(in.uv);

    // 1. flatten colour areas but keep edges (colour-weighted 5x5 blur)
    var col = c0;
    if (P.smooth_amt > 0.001) {
        let spread = 1.0 + P.smooth_amt * 2.0;
        let sigma = 0.03 + P.smooth_amt * 0.22;
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var j: i32 = -2; j <= 2; j = j + 1) {
            for (var i: i32 = -2; i <= 2; i = i + 1) {
                let c = src(in.uv + vec2<f32>(f32(i), f32(j)) * px * spread);
                let dc = c - c0;
                let w = exp(-dot(dc, dc) / (2.0 * sigma * sigma)) * exp(-f32(i * i + j * j) / 8.0);
                acc = acc + c * w;
                wsum = wsum + w;
            }
        }
        col = acc / wsum;
    }

    // 2. colour boost
    let y = luma(col);
    col = clamp(mix(vec3<f32>(y), col, P.sat), vec3<f32>(0.0), vec3<f32>(1.0));

    // 3. colour bands: step the brightness, keep the hue
    let y2 = luma(col);
    let yq = (floor(y2 * P.bands) + 0.5) / P.bands;
    col = clamp(col * (yq / max(y2, 0.001)), vec3<f32>(0.0), vec3<f32>(1.0));

    // 4. ink outlines from picture edges and from depth (object) edges
    if (P.outline > 0.01) {
        let o = px * P.outline;
        let tl = luma(src(in.uv + vec2<f32>(-o.x, -o.y)));
        let t  = luma(src(in.uv + vec2<f32>(0.0, -o.y)));
        let tr = luma(src(in.uv + vec2<f32>(o.x, -o.y)));
        let l  = luma(src(in.uv + vec2<f32>(-o.x, 0.0)));
        let r  = luma(src(in.uv + vec2<f32>(o.x, 0.0)));
        let bl = luma(src(in.uv + vec2<f32>(-o.x, o.y)));
        let b  = luma(src(in.uv + vec2<f32>(0.0, o.y)));
        let br = luma(src(in.uv + vec2<f32>(o.x, o.y)));
        let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
        let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
        let e_pic = length(vec2<f32>(gx, gy));

        let od = max(o, 1.0 / P.depth_size);
        let dx = depth_at(in.uv + vec2<f32>(od.x, 0.0)) - depth_at(in.uv - vec2<f32>(od.x, 0.0));
        let dy = depth_at(in.uv + vec2<f32>(0.0, od.y)) - depth_at(in.uv - vec2<f32>(0.0, od.y));
        let e_depth = length(vec2<f32>(dx, dy));

        let ink = max(smoothstep(0.3, 0.7, e_pic), smoothstep(0.05, 0.14, e_depth));
        col = col * (1.0 - 0.9 * ink);
    }
    return vec4<f32>(col, 1.0);
}
"#;

/// The shader with the Dubois matrices from `stereo.rs` filled in.
/// Matrices are written with each output row as a column, so `v * M` = R·v.
fn shader() -> String {
    let mat = |m: &[f32; 9]| {
        let v: Vec<String> = m.iter().map(|x| format!("{x:.4}")).collect();
        format!("mat3x3<f32>({})", v.join(", "))
    };
    let arr = |eye: usize| {
        let ms: Vec<String> = crate::stereo::DUBOIS.iter().map(|d| mat(&d[eye])).collect();
        format!("array<mat3x3<f32>, 3>({})", ms.join(", "))
    };
    format!("const ANA_L = {};\nconst ANA_R = {};\n{}", arr(0), arr(1), SHADER_BODY)
}

pub struct GpuStereo {
    pipeline: wgpu::RenderPipeline,
    cartoon_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    cartoon_uniform: wgpu::Buffer,
    src: Option<(wgpu::Texture, [u32; 2])>,
    depth: Option<(wgpu::Texture, [u32; 2])>,
    cartoon: Option<(wgpu::Texture, [u32; 2])>,
    cartoon_view: Option<wgpu::TextureView>,
    /// stereo pass reading the raw frame
    bind_src: Option<wgpu::BindGroup>,
    /// stereo pass reading the cartoon copy
    bind_cartoon: Option<wgpu::BindGroup>,
    /// cartoon pass reading the raw frame
    bind_cartoon_pass: Option<wgpu::BindGroup>,
    /// cartoon copy needs redrawing (new frame or new settings)
    last_cartoon: Option<[f32; 4]>,
    cartoon_stale: bool,
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: String,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sbs3d"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sbs3d"),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sbs3d"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Call once at start-up. Returns false if the wgpu renderer isn't active.
pub fn init(cc: &eframe::CreationContext<'_>) -> bool {
    let Some(rs) = cc.wgpu_render_state.as_ref() else { return false };
    let device = &rs.device;

    let tex_entry = |binding, filterable| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sbs3d"),
        entries: &[
            tex_entry(0, true),
            tex_entry(1, false),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let stereo = pipeline(device, &layout, shader(), rs.target_format);
    let cartoon = pipeline(device, &layout, CARTOON_SHADER.to_string(), wgpu::TextureFormat::Rgba8Unorm);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("sbs3d"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });
    let buffer = || {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sbs3d"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    rs.renderer.write().callback_resources.insert(GpuStereo {
        pipeline: stereo,
        cartoon_pipeline: cartoon,
        layout,
        sampler,
        uniform: buffer(),
        cartoon_uniform: buffer(),
        src: None,
        depth: None,
        cartoon: None,
        cartoon_view: None,
        bind_src: None,
        bind_cartoon: None,
        bind_cartoon_pass: None,
        last_cartoon: None,
        cartoon_stale: true,
    });
    true
}

#[derive(Clone, Copy)]
pub struct Params {
    pub strength: f32,
    pub convergence: f32,
    pub swap: bool,
    pub show_depth: bool,
    pub anaglyph: u8,
    /// (bands, outline px, smoothing, colour boost) when the cartoon look is on
    pub cartoon: Option<[f32; 4]>,
}

/// One draw of the stereo pair. `upload` carries a new frame when there is one.
pub struct StereoCallback {
    pub upload: Option<(Arc<Frame>, Arc<DepthMap>)>,
    pub params: Params,
}

fn ensure_texture(
    device: &wgpu::Device,
    slot: &mut Option<(wgpu::Texture, [u32; 2])>,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> bool {
    if slot.as_ref().is_some_and(|(_, s)| *s == size) {
        return false;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sbs3d"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    *slot = Some((tex, size));
    true
}

fn write(queue: &wgpu::Queue, tex: &wgpu::Texture, data: &[u8], size: [u32; 2], bpp: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * bpp), rows_per_image: Some(size[1]) },
        wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
    );
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

impl GpuStereo {
    fn bind(&self, device: &wgpu::Device, src: &wgpu::TextureView, uniform: &wgpu::Buffer) -> wgpu::BindGroup {
        let dv = self.depth.as_ref().unwrap().0.create_view(&Default::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sbs3d"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dv) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: uniform.as_entire_binding() },
            ],
        })
    }
}

impl egui_wgpu::CallbackTrait for StereoCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(g) = res.get_mut::<GpuStereo>() else { return Vec::new() };
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;

        if let Some((frame, depth)) = &self.upload {
            let ss = [frame.width as u32, frame.height as u32];
            let ds = [depth.width as u32, depth.height as u32];
            let mut changed = ensure_texture(device, &mut g.src, ss, wgpu::TextureFormat::Rgba8Unorm, sampled);
            changed |= ensure_texture(device, &mut g.depth, ds, wgpu::TextureFormat::R32Float, sampled);
            changed |= ensure_texture(
                device,
                &mut g.cartoon,
                ss,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            write(queue, &g.src.as_ref().unwrap().0, &frame.rgba, ss, 4);
            write(queue, &g.depth.as_ref().unwrap().0, &floats(&depth.data), ds, 4);
            if changed || g.bind_src.is_none() {
                let sv = g.src.as_ref().unwrap().0.create_view(&Default::default());
                let cv = g.cartoon.as_ref().unwrap().0.create_view(&Default::default());
                g.bind_src = Some(g.bind(device, &sv, &g.uniform));
                g.bind_cartoon = Some(g.bind(device, &cv, &g.uniform));
                g.bind_cartoon_pass = Some(g.bind(device, &sv, &g.cartoon_uniform));
                g.cartoon_view = Some(cv);
            }
            g.cartoon_stale = true;
        }

        // cartoon pass: only when there's a new frame or the sliders moved
        if let (Some(c), Some(view), Some(bg)) = (self.params.cartoon, &g.cartoon_view, &g.bind_cartoon_pass) {
            if g.cartoon_stale || g.last_cartoon != Some(c) {
                let ss = g.src.as_ref().map_or([1, 1], |s| s.1);
                let ds = g.depth.as_ref().map_or([1, 1], |d| d.1);
                queue.write_buffer(
                    &g.cartoon_uniform,
                    0,
                    &floats(&[c[0], c[1], c[2], c[3], ss[0] as f32, ss[1] as f32, ds[0] as f32, ds[1] as f32]),
                );
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sbs3d cartoon"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&g.cartoon_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
                drop(pass);
                g.cartoon_stale = false;
                g.last_cartoon = Some(c);
            }
        }

        let ds = g.depth.as_ref().map_or([1, 1], |d| d.1);
        let p = self.params;
        let u = [
            p.strength,
            p.convergence,
            p.swap as u8 as f32,
            p.show_depth as u8 as f32,
            ds[0] as f32,
            ds[1] as f32,
            p.anaglyph as f32,
            0.0,
        ];
        queue.write_buffer(&g.uniform, 0, &floats(&u));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let Some(g) = res.get::<GpuStereo>() else { return };
        let bg = if self.params.cartoon.is_some() { &g.bind_cartoon } else { &g.bind_src };
        let Some(bg) = bg else { return };
        pass.set_pipeline(&g.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    fn validate(src: &str) {
        let module = naga::front::wgsl::parse_str(src).expect("parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("validate");
    }

    #[test]
    fn shader_is_valid_wgsl() {
        validate(&super::shader());
    }

    #[test]
    fn cartoon_shader_is_valid_wgsl() {
        validate(super::CARTOON_SHADER);
    }
}

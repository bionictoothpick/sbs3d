//! GPU renderer. Optional effect passes (fx.wgsl) turn each new frame into
//! a stylised copy; the final shader then draws it into the output window as
//! a stereo pair (side-by-side or anaglyph) or, with 3D off, as-is.
//! Nothing is built on the CPU, and passes for unused effects never run.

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
    mono: f32,          // 1 = 3D off: just show the (effected) picture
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
    if (P.mono > 0.5) {
        return vec4<f32>(textureSampleLevel(src_tex, src_smp, in.uv, 0.0).rgb, 1.0);
    }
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


const FX_SHADER: &str = include_str!("fx.wgsl");

/// Effect settings as the GPU sees them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FxParams {
    pub brush: f32,
    pub bands: u32,
    pub lines: f32,
    pub colour: f32,
    pub fill: f32,
    pub halftone: f32,
    pub paper: f32,
    pub depth_lines: bool,
    pub half_res: bool,
}

#[derive(Clone, Copy)]
pub struct Params {
    pub strength: f32,
    pub convergence: f32,
    pub swap: bool,
    pub show_depth: bool,
    pub anaglyph: u8,
    /// 3D off
    pub mono: bool,
    pub fx: Option<FxParams>,
}

/// One draw of the output. `upload` carries a new frame when there is one.
pub struct StereoCallback {
    pub upload: Option<(Arc<Frame>, Arc<DepthMap>, bool)>,
    pub params: Params,
}

struct Tex {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    size: [u32; 2],
}

fn make_tex(device: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> Tex {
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
    let view = tex.create_view(&Default::default());
    Tex { tex, view, size }
}

const RGBA8: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const RGBA16F: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

fn upload_usage() -> wgpu::TextureUsages {
    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
}
fn target_usage() -> wgpu::TextureUsages {
    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT
}

/// Intermediate textures for the effect passes (all at effect resolution).
struct FxTargets {
    size: [u32; 2],
    tensor_a: Tex,
    tensor_b: Tex,
    paint: Tex,
    dog_a: Tex,
    dog_b: Tex,
    out: Tex,
}

struct FxBinds {
    tensor: wgpu::BindGroup,
    blur_h: wgpu::BindGroup,
    blur_v: wgpu::BindGroup,
    paint: wgpu::BindGroup,
    dog_h_src: wgpu::BindGroup,
    dog_h_paint: wgpu::BindGroup,
    dog_v: wgpu::BindGroup,
    combine_src: wgpu::BindGroup,
    combine_paint: wgpu::BindGroup,
}

struct FxPipes {
    tensor: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    paint: wgpu::RenderPipeline,
    dog: wgpu::RenderPipeline,
    combine: wgpu::RenderPipeline,
}

// uniform buffers for the effect passes
const U_MAIN: usize = 0;
const U_BLUR_H: usize = 1;
const U_BLUR_V: usize = 2;
const U_DOG_H: usize = 3;
const U_DOG_V: usize = 4;

pub struct GpuStereo {
    stereo_pipe: wgpu::RenderPipeline,
    stereo_layout: wgpu::BindGroupLayout,
    fx_pipes: FxPipes,
    fx_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    stereo_uniform: wgpu::Buffer,
    fx_uniforms: Vec<wgpu::Buffer>,
    dummy: Tex,
    src: Option<Tex>,
    depth: Option<Tex>,
    has_depth: bool,
    fx: Option<FxTargets>,
    bind_src: Option<wgpu::BindGroup>,
    bind_fx: Option<wgpu::BindGroup>,
    fx_binds: Option<FxBinds>,
    binds_dirty: bool,
    last_fx: Option<FxParams>,
    fx_stale: bool,
}

fn layout_entry_tex(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn layout_entry_sampler(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn layout_entry_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    fs: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sbs3d"),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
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

    let stereo_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sbs3d stereo"),
        entries: &[layout_entry_tex(0, true), layout_entry_tex(1, false), layout_entry_sampler(2), layout_entry_uniform(3)],
    });
    let fx_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sbs3d fx"),
        entries: &[
            layout_entry_tex(0, true),
            layout_entry_tex(1, true),
            layout_entry_tex(2, false),
            layout_entry_sampler(3),
            layout_entry_uniform(4),
        ],
    });

    let stereo_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sbs3d stereo"),
        source: wgpu::ShaderSource::Wgsl(shader().into()),
    });
    let fx_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sbs3d fx"),
        source: wgpu::ShaderSource::Wgsl(FX_SHADER.into()),
    });
    let stereo_pipe = make_pipeline(device, &stereo_layout, &stereo_module, "fs", rs.target_format);
    let fx_pipes = FxPipes {
        tensor: make_pipeline(device, &fx_layout, &fx_module, "fs_tensor", RGBA16F),
        blur: make_pipeline(device, &fx_layout, &fx_module, "fs_blur", RGBA16F),
        paint: make_pipeline(device, &fx_layout, &fx_module, "fs_kuwahara", RGBA8),
        dog: make_pipeline(device, &fx_layout, &fx_module, "fs_dog", RGBA16F),
        combine: make_pipeline(device, &fx_layout, &fx_module, "fs_combine", RGBA8),
    };
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("sbs3d"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });
    let buffer = |size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sbs3d"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let dummy = make_tex(device, [1, 1], RGBA8, upload_usage());
    rs.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &dummy.tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[255, 255, 255, 255],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    rs.renderer.write().callback_resources.insert(GpuStereo {
        stereo_pipe,
        stereo_layout,
        fx_pipes,
        fx_layout,
        sampler,
        stereo_uniform: buffer(32),
        fx_uniforms: (0..5).map(|_| buffer(64)).collect(),
        dummy,
        src: None,
        depth: None,
        has_depth: false,
        fx: None,
        bind_src: None,
        bind_fx: None,
        fx_binds: None,
        binds_dirty: true,
        last_fx: None,
        fx_stale: true,
    });
    true
}

fn write_tex(queue: &wgpu::Queue, t: &Tex, data: &[u8], bpp: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &t.tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(t.size[0] * bpp), rows_per_image: Some(t.size[1]) },
        wgpu::Extent3d { width: t.size[0], height: t.size[1], depth_or_array_layers: 1 },
    );
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

impl GpuStereo {
    fn stereo_bind(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sbs3d stereo"),
            layout: &self.stereo_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.depth.as_ref().unwrap().view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.stereo_uniform.as_entire_binding() },
            ],
        })
    }

    fn fx_bind(
        &self,
        device: &wgpu::Device,
        a: &wgpu::TextureView,
        b: &wgpu::TextureView,
        uniform: usize,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sbs3d fx"),
            layout: &self.fx_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.depth.as_ref().unwrap().view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: self.fx_uniforms[uniform].as_entire_binding() },
            ],
        })
    }

    fn rebuild_binds(&mut self, device: &wgpu::Device) {
        let (Some(src), Some(_)) = (&self.src, &self.depth) else { return };
        self.bind_src = Some(self.stereo_bind(device, &src.view));
        if let Some(fx) = &self.fx {
            let d = &self.dummy.view;
            let binds = FxBinds {
                tensor: self.fx_bind(device, &src.view, d, U_MAIN),
                blur_h: self.fx_bind(device, &fx.tensor_a.view, d, U_BLUR_H),
                blur_v: self.fx_bind(device, &fx.tensor_b.view, d, U_BLUR_V),
                paint: self.fx_bind(device, &src.view, &fx.tensor_a.view, U_MAIN),
                dog_h_src: self.fx_bind(device, &src.view, d, U_DOG_H),
                dog_h_paint: self.fx_bind(device, &fx.paint.view, d, U_DOG_H),
                dog_v: self.fx_bind(device, &fx.dog_a.view, d, U_DOG_V),
                combine_src: self.fx_bind(device, &src.view, &fx.dog_b.view, U_MAIN),
                combine_paint: self.fx_bind(device, &fx.paint.view, &fx.dog_b.view, U_MAIN),
            };
            self.bind_fx = Some(self.stereo_bind(device, &fx.out.view));
            self.fx_binds = Some(binds);
        } else {
            self.bind_fx = None;
            self.fx_binds = None;
        }
        self.binds_dirty = false;
    }

    /// Run the effect passes that are switched on.
    fn run_fx(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, p: &FxParams) {
        let (Some(fx), Some(b), Some(src), Some(depth)) = (&self.fx, &self.fx_binds, &self.src, &self.depth) else {
            return;
        };
        // sizes are given in effect pixels; at half resolution everything scales down
        let k = fx.size[0] as f32 / src.size[0] as f32;
        let brush = if p.brush > 0.0 { (p.brush * k).max(1.0) } else { 0.0 };
        let dog_sigma = ((0.6 + 0.6 * p.lines) * k).max(0.5);
        let uniform = |dir: [f32; 2], sigma: f32, stage: f32| {
            floats(&[
                fx.size[0] as f32,
                fx.size[1] as f32,
                depth.size[0] as f32,
                depth.size[1] as f32,
                dir[0],
                dir[1],
                sigma,
                stage,
                brush,
                p.bands as f32,
                p.lines,
                p.colour,
                p.fill,
                p.halftone,
                p.paper,
                (p.depth_lines && self.has_depth) as u8 as f32,
            ])
        };
        queue.write_buffer(&self.fx_uniforms[U_MAIN], 0, &uniform([0.0, 0.0], 0.0, 0.0));
        queue.write_buffer(&self.fx_uniforms[U_BLUR_H], 0, &uniform([1.0, 0.0], 2.0, 0.0));
        queue.write_buffer(&self.fx_uniforms[U_BLUR_V], 0, &uniform([0.0, 1.0], 2.0, 0.0));
        queue.write_buffer(&self.fx_uniforms[U_DOG_H], 0, &uniform([1.0, 0.0], dog_sigma, 0.0));
        queue.write_buffer(&self.fx_uniforms[U_DOG_V], 0, &uniform([0.0, 1.0], dog_sigma, 1.0));

        let pass = |encoder: &mut wgpu::CommandEncoder, pipe: &wgpu::RenderPipeline, bind: &wgpu::BindGroup, to: &Tex| {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sbs3d fx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &to.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bind, &[]);
            rp.draw(0..3, 0..1);
        };

        let painted = brush > 0.0;
        if painted {
            pass(encoder, &self.fx_pipes.tensor, &b.tensor, &fx.tensor_a);
            pass(encoder, &self.fx_pipes.blur, &b.blur_h, &fx.tensor_b);
            pass(encoder, &self.fx_pipes.blur, &b.blur_v, &fx.tensor_a);
            pass(encoder, &self.fx_pipes.paint, &b.paint, &fx.paint);
        }
        if p.lines > 0.0 {
            pass(encoder, &self.fx_pipes.dog, if painted { &b.dog_h_paint } else { &b.dog_h_src }, &fx.dog_a);
            pass(encoder, &self.fx_pipes.dog, &b.dog_v, &fx.dog_b);
        }
        pass(encoder, &self.fx_pipes.combine, if painted { &b.combine_paint } else { &b.combine_src }, &fx.out);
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

        if let Some((frame, depth, has_depth)) = &self.upload {
            let ss = [frame.width as u32, frame.height as u32];
            let ds = [depth.width as u32, depth.height as u32];
            if g.src.as_ref().map(|t| t.size) != Some(ss) {
                g.src = Some(make_tex(device, ss, RGBA8, upload_usage()));
                g.binds_dirty = true;
            }
            if g.depth.as_ref().map(|t| t.size) != Some(ds) {
                g.depth = Some(make_tex(device, ds, wgpu::TextureFormat::R32Float, upload_usage()));
                g.binds_dirty = true;
            }
            write_tex(queue, g.src.as_ref().unwrap(), &frame.rgba, 4);
            write_tex(queue, g.depth.as_ref().unwrap(), &floats(&depth.data), 4);
            g.has_depth = *has_depth;
            g.fx_stale = true;
        }
        let Some(src_size) = g.src.as_ref().map(|t| t.size) else { return Vec::new() };

        // effect targets exist only while effects are on
        match self.params.fx {
            Some(fx) => {
                let es = if fx.half_res { [(src_size[0] / 2).max(1), (src_size[1] / 2).max(1)] } else { src_size };
                if g.fx.as_ref().map(|t| t.size) != Some(es) {
                    g.fx = Some(FxTargets {
                        size: es,
                        tensor_a: make_tex(device, es, RGBA16F, target_usage()),
                        tensor_b: make_tex(device, es, RGBA16F, target_usage()),
                        paint: make_tex(device, es, RGBA8, target_usage()),
                        dog_a: make_tex(device, es, RGBA16F, target_usage()),
                        dog_b: make_tex(device, es, RGBA16F, target_usage()),
                        out: make_tex(device, es, RGBA8, target_usage()),
                    });
                    g.binds_dirty = true;
                    g.fx_stale = true;
                }
            }
            None => {
                if g.fx.is_some() {
                    g.fx = None; // free the memory
                    g.binds_dirty = true;
                }
            }
        }
        if g.binds_dirty {
            g.rebuild_binds(device);
        }
        if let Some(fx) = self.params.fx {
            if g.fx_stale || g.last_fx != Some(fx) {
                g.run_fx(queue, encoder, &fx);
                g.fx_stale = false;
                g.last_fx = Some(fx);
            }
        } else {
            g.last_fx = None;
        }

        let ds = g.depth.as_ref().map_or([1, 1], |d| d.size);
        let p = self.params;
        let u = [
            p.strength,
            p.convergence,
            p.swap as u8 as f32,
            p.show_depth as u8 as f32,
            ds[0] as f32,
            ds[1] as f32,
            p.anaglyph as f32,
            p.mono as u8 as f32,
        ];
        queue.write_buffer(&g.stereo_uniform, 0, &floats(&u));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let Some(g) = res.get::<GpuStereo>() else { return };
        let bind = if self.params.fx.is_some() { &g.bind_fx } else { &g.bind_src };
        let Some(bind) = bind else { return };
        pass.set_pipeline(&g.stereo_pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    fn validate(src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    }

    #[test]
    fn stereo_shader_is_valid_wgsl() {
        validate(&super::shader());
    }

    #[test]
    fn effects_shader_is_valid_wgsl() {
        validate(super::FX_SHADER);
    }
}

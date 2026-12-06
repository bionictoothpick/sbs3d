//! Depth Anything V2 through ONNX Runtime + DirectML (any DX12 GPU).

use crate::capture::Frame;
use crate::settings::app_dir;
use crate::stereo::DepthMap;
use anyhow::{anyhow, Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::OnceLock;

pub const MODEL_FILE: &str = "depth_anything_v2_small.onnx";
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

static ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> = OnceLock::new();

fn runtime_path() -> PathBuf {
    let name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    app_dir().join(name)
}

fn environment() -> Result<&'static ort::environment::Environment> {
    let r = ENV.get_or_init(|| {
        let path = runtime_path();
        if !path.exists() {
            return Err(format!("{} is missing - keep it next to sbs3d.exe", path.display()));
        }
        ort::init_from(&path)
            .map_err(|e| format!("Could not load ONNX Runtime: {e}"))?
            .with_name("sbs3d")
            .build()
            .map_err(|e| format!("Could not start ONNX Runtime: {e}"))
    });
    r.as_ref().map_err(|e| anyhow!(e.clone()))
}

pub struct DepthModel {
    session: Session,
    pub provider: String,
    input: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Device {
    /// let Windows pick the high-performance GPU (right choice on laptops / iGPU+dGPU PCs)
    BestGpu,
    /// adapter 0, for older drivers
    FirstGpu,
    Cpu,
}

fn build_session(env: &ort::environment::Environment, model: &PathBuf, dev: Device) -> ort::Result<Session> {
    let mut b = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        // DirectML needs these two off
        .with_memory_pattern(false)?
        .with_parallel_execution(false)?;
    use ort::ep::directml::{DeviceFilter, PerformancePreference};
    match dev {
        Device::BestGpu => {
            b = b.with_execution_providers([ort::ep::DirectML::default()
                .with_device_filter(DeviceFilter::Gpu)
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()
                .error_on_failure()])?;
        }
        Device::FirstGpu => {
            b = b.with_execution_providers([ort::ep::DirectML::default().with_device_id(0).build().error_on_failure()])?;
        }
        Device::Cpu => {}
    }
    b.commit_from_file(model)
}

impl DepthModel {
    pub fn load(use_gpu: bool) -> Result<Self> {
        let env = environment()?;
        let model = app_dir().join(MODEL_FILE);
        if !model.exists() {
            anyhow::bail!("{} is missing - keep it next to sbs3d.exe", model.display());
        }
        let mut provider = "CPU".to_string();
        if use_gpu {
            for dev in [Device::BestGpu, Device::FirstGpu] {
                match build_session(env, &model, dev) {
                    Ok(session) => return Ok(Self { session, provider: "GPU (DirectML)".into(), input: Vec::new() }),
                    Err(e) => provider = format!("CPU - GPU unavailable: {e}"),
                }
            }
        }
        let session = build_session(env, &model, Device::Cpu).map_err(|e| anyhow!("{e}")).context("loading depth model")?;
        Ok(Self { session, provider, input: Vec::new() })
    }

    /// Runs the model with the frame's long side scaled to `long_side`
    /// (rounded to the ViT patch size of 14). Returns raw relative disparity.
    pub fn run(&mut self, f: &Frame, long_side: u32) -> Result<DepthMap> {
        let long = long_side.clamp(140, 1022) as f32;
        let s = long / f.width.max(f.height) as f32;
        let mw = (((f.width as f32 * s) / 14.0).round() as usize).max(1) * 14;
        let mh = (((f.height as f32 * s) / 14.0).round() as usize).max(1) * 14;
        preprocess(f, mw, mh, &mut self.input);

        let tensor = Tensor::from_array(([1usize, 3, mh, mw], std::mem::take(&mut self.input)))
            .map_err(|e| anyhow!("{e}"))?;
        let outputs = self.session.run(ort::inputs![tensor]).map_err(|e| anyhow!("{e}"))?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let dims: &[i64] = shape;
        let (oh, ow) = match dims.len() {
            n if n >= 2 => (dims[n - 2] as usize, dims[n - 1] as usize),
            _ => anyhow::bail!("unexpected depth output shape {dims:?}"),
        };
        Ok(DepthMap { width: ow, height: oh, data: data[..ow * oh].to_vec() })
    }
}

/// Bilinear resize + ImageNet normalisation, written straight into NCHW.
fn preprocess(f: &Frame, mw: usize, mh: usize, out: &mut Vec<f32>) {
    let plane = mw * mh;
    out.clear();
    out.resize(plane * 3, 0.0);
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    let sx = f.width as f32 / mw as f32;
    let sy = f.height as f32 / mh as f32;
    let (w, h) = (f.width, f.height);
    let src = &f.rgba;

    r_plane
        .par_chunks_mut(mw)
        .zip(g_plane.par_chunks_mut(mw))
        .zip(b_plane.par_chunks_mut(mw))
        .enumerate()
        .for_each(|(y, ((rr, gr), br))| {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;
            for x in 0..mw {
                let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;
                let px = |xx: usize, yy: usize, c: usize| src[(yy * w + xx) * 4 + c] as f32;
                let mut v = [0f32; 3];
                for (c, vc) in v.iter_mut().enumerate() {
                    let top = px(x0, y0, c) * (1.0 - wx) + px(x1, y0, c) * wx;
                    let bot = px(x0, y1, c) * (1.0 - wx) + px(x1, y1, c) * wx;
                    *vc = ((top * (1.0 - wy) + bot * wy) / 255.0 - MEAN[c]) / STD[c];
                }
                rr[x] = v[0];
                gr[x] = v[1];
                br[x] = v[2];
            }
        });
}

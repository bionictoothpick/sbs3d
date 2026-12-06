//! Webcams and video files through Windows Media Foundation (built into
//! Windows, hardware video decoding, no extra DLLs).

use super::{Frame, FrameSlot, Source};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use windows::core::{GUID, HSTRING, PWSTR};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{CoInitializeEx, CoTaskMemFree, COINIT_MULTITHREADED};

fn mf_init() {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED); // may already be STA: fine
        let _ = MFStartup(MF_VERSION, MFSTARTUP_FULL);
    }
}

unsafe fn attributes(n: u32) -> windows::core::Result<IMFAttributes> {
    let mut a: Option<IMFAttributes> = None;
    MFCreateAttributes(&mut a, n)?;
    a.ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
}

unsafe fn enum_webcams() -> windows::core::Result<Vec<IMFActivate>> {
    let attrs = attributes(1)?;
    attrs.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
    let mut pp: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    MFEnumDeviceSources(&attrs, &mut pp, &mut count)?;
    let mut out = Vec::new();
    if !pp.is_null() {
        for i in 0..count as usize {
            // take ownership so each one is released when dropped
            if let Some(a) = std::ptr::read(pp.add(i)) {
                out.push(a);
            }
        }
        CoTaskMemFree(Some(pp as *const _));
    }
    Ok(out)
}

unsafe fn friendly_name(a: &IMFActivate) -> String {
    let mut p = PWSTR::null();
    let mut len = 0u32;
    if a.GetAllocatedString(&MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &mut p, &mut len).is_ok() && !p.is_null() {
        let s = p.to_string().unwrap_or_default();
        CoTaskMemFree(Some(p.0 as *const _));
        s
    } else {
        "Webcam".into()
    }
}

pub fn list_webcams() -> Vec<(String, String)> {
    mf_init();
    unsafe {
        enum_webcams()
            .map(|v| v.iter().enumerate().map(|(i, a)| (friendly_name(a), format!("camera:{i}"))).collect())
            .unwrap_or_default()
    }
}

enum Target {
    Webcam(usize),
    File(String),
}

struct MfSource {
    running: Arc<AtomicBool>,
    err: Arc<Mutex<Option<String>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Source for MfSource {
    fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
    fn error(&self) -> Option<String> {
        self.err.lock().clone()
    }
}

impl Drop for MfSource {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn open_webcam(index: usize, slot: Arc<FrameSlot>) -> anyhow::Result<Box<dyn Source>> {
    spawn(Target::Webcam(index), slot)
}

pub fn open_file(path: &str, slot: Arc<FrameSlot>) -> anyhow::Result<Box<dyn Source>> {
    if !std::path::Path::new(path).exists() {
        anyhow::bail!("Video file not found: {path}");
    }
    spawn(Target::File(path.to_string()), slot)
}

fn spawn(target: Target, slot: Arc<FrameSlot>) -> anyhow::Result<Box<dyn Source>> {
    let running = Arc::new(AtomicBool::new(true));
    let err = Arc::new(Mutex::new(None));
    let (tx, rx) = mpsc::channel::<Result<(), String>>();
    let (r, e) = (running.clone(), err.clone());
    let thread = std::thread::spawn(move || {
        mf_init();
        let result = unsafe { reader_loop(&target, &slot, &r, &tx) };
        if let Err(msg) = result {
            let _ = tx.send(Err(msg.clone()));
            *e.lock() = Some(msg);
        }
    });
    match rx.recv_timeout(Duration::from_secs(15)) {
        Ok(Ok(())) => Ok(Box::new(MfSource { running, err, thread: Some(thread) })),
        Ok(Err(msg)) => anyhow::bail!(msg),
        Err(_) => {
            running.store(false, Ordering::Relaxed);
            anyhow::bail!("Timed out opening the source")
        }
    }
}

struct Format {
    width: usize,
    height: usize,
    stride: i32,
}

unsafe fn current_format(reader: &IMFSourceReader, stream: u32) -> windows::core::Result<Format> {
    let t = reader.GetCurrentMediaType(stream)?;
    let fs = t.GetUINT64(&MF_MT_FRAME_SIZE)?;
    let (w, h) = ((fs >> 32) as usize, (fs & 0xffff_ffff) as usize);
    let stride = t.GetUINT32(&MF_MT_DEFAULT_STRIDE).map(|v| v as i32).unwrap_or((w * 4) as i32);
    Ok(Format { width: w, height: h, stride })
}

/// Pick the webcam's biggest mode up to 1920x1080 (then the highest frame rate).
unsafe fn pick_webcam_mode(reader: &IMFSourceReader, stream: u32) {
    let mut best: Option<(u64, IMFMediaType)> = None;
    let mut i = 0;
    while let Ok(t) = reader.GetNativeMediaType(stream, i) {
        i += 1;
        let fs = t.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0);
        let (w, h) = (fs >> 32, fs & 0xffff_ffff);
        let fr = t.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or(0);
        let fps = (fr >> 32) / (fr & 0xffff_ffff).max(1);
        if w == 0 || w > 1920 || h > 1080 {
            continue;
        }
        let score = w * h * 1000 + fps.min(999);
        if best.as_ref().map_or(true, |b| score > b.0) {
            best = Some((score, t));
        }
    }
    if let Some((_, t)) = best {
        let _ = reader.SetCurrentMediaType(stream, None, &t);
    }
}

/// Turns a Windows error into "what: message".
fn e(what: &'static str) -> impl Fn(windows::core::Error) -> String {
    move |err| format!("{what}: {}", err.message())
}

unsafe fn reader_loop(
    target: &Target,
    slot: &FrameSlot,
    running: &AtomicBool,
    ready: &mpsc::Sender<Result<(), String>>,
) -> Result<(), String> {
    let attrs = attributes(2).map_err(e("Media Foundation"))?;
    attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1).map_err(e("attributes"))?;
    attrs.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1).map_err(e("attributes"))?;

    let is_file = matches!(target, Target::File(_));
    let reader: IMFSourceReader = match target {
        Target::File(path) => {
            MFCreateSourceReaderFromURL(&HSTRING::from(path.as_str()), &attrs).map_err(e("Could not open video"))?
        }
        Target::Webcam(i) => {
            let cams = enum_webcams().map_err(e("Could not list webcams"))?;
            let cam = cams.get(*i).ok_or_else(|| format!("Webcam {i} not found"))?;
            let src: IMFMediaSource = cam.ActivateObject().map_err(e("Could not open webcam (in use by another app?)"))?;
            MFCreateSourceReaderFromMediaSource(&src, &attrs).map_err(e("Could not open webcam"))?
        }
    };

    let vs = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
    let _ = reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false);
    reader.SetStreamSelection(vs, true).map_err(e("No video stream"))?;
    if !is_file {
        pick_webcam_mode(&reader, vs);
    }
    let mt = MFCreateMediaType().map_err(e("media type"))?;
    mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(e("media type"))?;
    mt.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32).map_err(e("media type"))?;
    reader.SetCurrentMediaType(vs, None, &mt).map_err(e("Can't convert this video to RGB"))?;
    let mut fmt = current_format(&reader, vs).map_err(e("video format"))?;
    let _ = ready.send(Ok(()));

    let mut clock = Instant::now();
    let mut first_ts: Option<i64> = None;
    while running.load(Ordering::Relaxed) {
        let mut flags = 0u32;
        let mut ts = 0i64;
        let mut sample: Option<IMFSample> = None;
        reader
            .ReadSample(vs, 0, None, Some(&mut flags), Some(&mut ts), Some(&mut sample))
            .map_err(e("Reading video failed"))?;

        if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
            if is_file {
                // loop the video
                let start = PROPVARIANT::from(0i64);
                reader.SetCurrentPosition(&GUID::zeroed(), &start).map_err(e("Could not loop video"))?;
                first_ts = None;
                continue;
            }
            return Err("The webcam stopped sending video".into());
        }
        if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
            fmt = current_format(&reader, vs).map_err(e("video format"))?;
        }
        let Some(sample) = sample else { continue };

        // play files at their own speed
        if is_file {
            let base = *first_ts.get_or_insert_with(|| {
                clock = Instant::now();
                ts
            });
            let due = clock + Duration::from_nanos(((ts - base).max(0) as u64) * 100);
            let now = Instant::now();
            if due > now {
                std::thread::sleep(due - now);
            }
        }

        let buf = sample.ConvertToContiguousBuffer().map_err(e("frame buffer"))?;
        let mut p: *mut u8 = std::ptr::null_mut();
        let mut len = 0u32;
        if buf.Lock(&mut p, None, Some(&mut len)).is_err() || p.is_null() {
            continue;
        }
        let data = std::slice::from_raw_parts(p, len as usize);
        let frame = bgrx_to_rgba(data, &fmt);
        let _ = buf.Unlock();
        if let Some(f) = frame {
            slot.publish(f);
        }
    }
    Ok(())
}

/// MF's RGB32 is B,G,R,X; a negative stride means the rows are bottom-up.
fn bgrx_to_rgba(data: &[u8], f: &Format) -> Option<Frame> {
    let (w, h) = (f.width, f.height);
    let pitch = f.stride.unsigned_abs() as usize;
    if w == 0 || h == 0 || pitch < w * 4 || data.len() < pitch * (h - 1) + w * 4 {
        return None;
    }
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let sy = if f.stride < 0 { h - 1 - y } else { y };
        let src = &data[sy * pitch..sy * pitch + w * 4];
        let dst = &mut rgba[y * w * 4..(y + 1) * w * 4];
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
            d[3] = 255;
        }
    }
    Some(Frame { width: w, height: h, rgba })
}

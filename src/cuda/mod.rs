//! 무거운 기하 연산 커널을 NVIDIA GPU에서 실행하는 CUDA 백엔드입니다(`--features cuda`로 활성화).
//!
//! 각 공개 함수는 CPU 버전과 동일한 시그니처를 가지며, 필터 가중치 표·역매핑·전단 계획 같은
//! 준비 단계는 CPU Rust 코드를 그대로 재사용하고 픽셀 반복 연산만 NVRTC로 컴파일된 GPU 커널에 위임합니다.

use std::fmt::Display;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::distort::{
    DistortMethod, DistortPlan, InverseMap, RotatePlan, finish_shear_rotate, plan_affine_transform,
    plan_distort, plan_distort_resize, plan_shear_rotate,
};
use crate::error::{Error, Result};
use crate::geometry::AffineMatrix;
use crate::image::Image;
use crate::quantum::Quantum;
use crate::resize::{AxisContributions, FilterType, copy_source_coord, finish_resize, plan_resize};
use crate::virtual_pixel::VirtualPixelMethod;

const KERNELS: &str = include_str!("kernels.cu");
const MAX_CHANNELS: usize = 8;
const BLOCK: u32 = 16;

struct Device {
    name: String,
    stream: Arc<CudaStream>,
    resize_horizontal: CudaFunction,
    resize_vertical: CudaFunction,
    inverse_map: CudaFunction,
    x_shear: CudaFunction,
    y_shear: CudaFunction,
}

static DEVICE: OnceLock<std::result::Result<Device, String>> = OnceLock::new();

fn cuda_err(err: impl Display) -> Error {
    Error::Cuda(err.to_string())
}

fn init_device() -> std::result::Result<Device, String> {
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let name = ctx.name().map_err(|e| e.to_string())?;
    // fmad off keeps the arithmetic order identical to the Rust reference (no FMA contraction).
    let opts = CompileOptions {
        fmad: Some(false),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(|e| e.to_string())?;
    let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
    let load = |name: &str| module.load_function(name).map_err(|e| e.to_string());
    Ok(Device {
        name,
        stream: ctx.default_stream(),
        resize_horizontal: load("resize_horizontal")?,
        resize_vertical: load("resize_vertical")?,
        inverse_map: load("inverse_map_bilinear")?,
        x_shear: load("x_shear")?,
        y_shear: load("y_shear")?,
    })
}

fn device() -> Result<&'static Device> {
    DEVICE
        .get_or_init(init_device)
        .as_ref()
        .map_err(|e| Error::Cuda(e.clone()))
}

/// CUDA 지원 GPU가 감지되고 NVRTC 커널 컴파일에 성공하면 `true`를 반환합니다.
pub fn is_available() -> bool {
    device().is_ok()
}

/// 초기화된 CUDA GPU 장치 이름을 반환합니다.
pub fn device_name() -> Result<String> {
    Ok(device()?.name.clone())
}

fn grid_2d(width: usize, height: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            (width as u32).div_ceil(BLOCK),
            (height as u32).div_ceil(BLOCK),
            1,
        ),
        block_dim: (BLOCK, BLOCK, 1),
        shared_mem_bytes: 0,
    }
}

fn to_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::AllocationOverflow)
}

fn check_channels(image: &Image) -> Result<usize> {
    let ch = image.channels();
    if ch > MAX_CHANNELS {
        return Err(Error::UnsupportedOption(format!(
            "CUDA kernels support up to {MAX_CHANNELS} channels, got {ch}"
        )));
    }
    Ok(ch)
}

impl Device {
    fn upload<T: cudarc::driver::DeviceRepr>(&self, data: &[T]) -> Result<CudaSlice<T>> {
        self.stream.clone_htod(data).map_err(cuda_err)
    }

    fn download(&self, data: &CudaSlice<Quantum>) -> Result<Vec<Quantum>> {
        self.stream.clone_dtoh(data).map_err(cuda_err)
    }

    fn alloc(&self, len: usize) -> Result<CudaSlice<Quantum>> {
        self.stream.alloc_zeros(len).map_err(cuda_err)
    }
}

/// Filter contribution table flattened into device arrays (one entry per output index).
struct AxisTable {
    starts: CudaSlice<i32>,
    counts: CudaSlice<i32>,
    offsets: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    copy_idx: CudaSlice<i32>,
}

impl AxisTable {
    fn upload(dev: &Device, contribs: &[AxisContributions], src_n: usize) -> Result<Self> {
        let dst_n = contribs.len();
        let mut starts = Vec::with_capacity(dst_n);
        let mut counts = Vec::with_capacity(dst_n);
        let mut offsets = Vec::with_capacity(dst_n);
        let mut copy_idx = Vec::with_capacity(dst_n);
        let mut weights = Vec::new();
        for (i, contrib) in contribs.iter().enumerate() {
            starts.push(to_i32(contrib.start)?);
            counts.push(to_i32(contrib.weights.len())?);
            offsets.push(to_i32(weights.len())?);
            copy_idx.push(to_i32(copy_source_coord(i, dst_n, src_n))?);
            weights.extend(contrib.weights.iter().map(|&w| w as f32));
        }
        if weights.is_empty() {
            weights.push(0.0);
        }
        Ok(Self {
            starts: dev.upload(&starts)?,
            counts: dev.upload(&counts)?,
            offsets: dev.upload(&offsets)?,
            weights: dev.upload(&weights)?,
            copy_idx: dev.upload(&copy_idx)?,
        })
    }
}

struct ResizePass<'a> {
    func: &'a CudaFunction,
    table: &'a AxisTable,
    active_mask: u32,
    alpha_idx: i32,
    blend: i32,
}

impl ResizePass<'_> {
    /// Runs one separable pass over a `cols x rows` image whose resized axis becomes `out_n`.
    fn run(
        &self,
        dev: &Device,
        src: &CudaSlice<Quantum>,
        (cols, rows): (usize, usize),
        (out_w, out_h): (usize, usize),
        out_n: usize,
        ch: usize,
        clamp: bool,
    ) -> Result<CudaSlice<Quantum>> {
        let mut dst = dev.alloc(out_w * out_h * ch)?;
        let (cols, rows, ch_i, out_n) = (to_i32(cols)?, to_i32(rows)?, to_i32(ch)?, to_i32(out_n)?);
        let clamp = i32::from(clamp);
        let t = self.table;
        let mut launch = dev.stream.launch_builder(self.func);
        launch
            .arg(src)
            .arg(&mut dst)
            .arg(&cols)
            .arg(&rows)
            .arg(&out_n)
            .arg(&ch_i)
            .arg(&t.starts)
            .arg(&t.counts)
            .arg(&t.offsets)
            .arg(&t.weights)
            .arg(&t.copy_idx)
            .arg(&self.active_mask)
            .arg(&self.alpha_idx)
            .arg(&self.blend)
            .arg(&clamp);
        // SAFETY: argument order and types match the kernel signature in kernels.cu, and every
        // buffer was sized for the indices the kernel can touch.
        unsafe { launch.launch(grid_2d(out_w, out_h)) }.map_err(cuda_err)?;
        Ok(dst)
    }
}

pub fn resize_image(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
    blur: f64,
) -> Result<Image> {
    let Some(plan) = plan_resize(image, dst_w, dst_h, filter, blur)? else {
        return Ok(image.clone());
    };
    let ch = check_channels(image)?;
    let dev = device()?;
    let (src_w, src_h) = (image.width(), image.height());
    let h_table = AxisTable::upload(dev, &plan.h_contribs, src_w)?;
    let v_table = AxisTable::upload(dev, &plan.v_contribs, src_h)?;
    let active_mask =
        plan.active.iter().enumerate().fold(
            0u32,
            |mask, (c, &on)| if on { mask | (1 << c) } else { mask },
        );
    let alpha_idx = plan.alpha_idx.map_or(Ok(-1), to_i32)?;
    let blend = i32::from(plan.blend_alpha);
    let horizontal = ResizePass {
        func: &dev.resize_horizontal,
        table: &h_table,
        active_mask,
        alpha_idx,
        blend,
    };
    let vertical = ResizePass {
        func: &dev.resize_vertical,
        table: &v_table,
        ..horizontal
    };

    let src = dev.upload(image.pixels())?;
    let out = if plan.horizontal_first {
        let inter = horizontal.run(dev, &src, (src_w, src_h), (dst_w, src_h), dst_w, ch, false)?;
        vertical.run(dev, &inter, (dst_w, src_h), (dst_w, dst_h), dst_h, ch, true)?
    } else {
        let inter = vertical.run(dev, &src, (src_w, src_h), (src_w, dst_h), dst_h, ch, false)?;
        horizontal.run(dev, &inter, (src_w, dst_h), (dst_w, dst_h), dst_w, ch, true)?
    };
    finish_resize(image, dst_w, dst_h, dev.download(&out)?)
}

fn map_params(map: &InverseMap) -> (i32, Vec<f64>) {
    match *map {
        InverseMap::Affine { inv, off_x, off_y } => (
            0,
            vec![inv.sx, inv.rx, inv.ry, inv.sy, inv.tx, inv.ty, off_x, off_y],
        ),
        InverseMap::ProjectiveGuarded(m) => (1, m.to_vec()),
        InverseMap::Perspective(c) => (2, c.to_vec()),
        InverseMap::BilinearReverse { cx, cy } => (3, [cx, cy].concat()),
        InverseMap::BilinearForward { fx, fy } => (4, [fx, fy].concat()),
        InverseMap::Scale { sx, sy } => (5, vec![sx, sy]),
    }
}

fn virtual_pixel_code(method: VirtualPixelMethod) -> i32 {
    match method {
        VirtualPixelMethod::Edge => 0,
        VirtualPixelMethod::Background => 1,
        VirtualPixelMethod::Transparent => 2,
        VirtualPixelMethod::Black => 3,
        VirtualPixelMethod::White => 4,
        VirtualPixelMethod::Gray => 5,
        VirtualPixelMethod::Mirror => 6,
        VirtualPixelMethod::Tile => 7,
        VirtualPixelMethod::Dither => 8,
    }
}

fn render_inverse_map(image: &Image, plan: &DistortPlan) -> Result<Image> {
    let ch = check_channels(image)?;
    let dev = device()?;
    let (kind, params) = map_params(&plan.map);
    // For constant virtual-pixel methods every out-of-bounds lookup yields the same pixel.
    let mut constant = vec![0.0; ch];
    image
        .cache_view()
        .get_virtual_pixel(-1, -1, &mut constant)?;

    let src = dev.upload(image.pixels())?;
    let params = dev.upload(&params)?;
    let constant = dev.upload(&constant)?;
    let mut dst = dev.alloc(plan.dst_w * plan.dst_h * ch)?;
    let (src_w, src_h) = (to_i32(image.width())?, to_i32(image.height())?);
    let (dst_w, dst_h, ch_i) = (to_i32(plan.dst_w)?, to_i32(plan.dst_h)?, to_i32(ch)?);
    let vp = virtual_pixel_code(image.virtual_pixel_method());
    let mut launch = dev.stream.launch_builder(&dev.inverse_map);
    launch
        .arg(&src)
        .arg(&mut dst)
        .arg(&src_w)
        .arg(&src_h)
        .arg(&dst_w)
        .arg(&dst_h)
        .arg(&ch_i)
        .arg(&kind)
        .arg(&params)
        .arg(&vp)
        .arg(&constant);
    // SAFETY: argument order and types match `inverse_map_bilinear`; `params` holds every
    // coefficient read for `kind`, and `constant` has one value per channel.
    unsafe { launch.launch(grid_2d(plan.dst_w, plan.dst_h)) }.map_err(cuda_err)?;
    image.with_new_pixels(plan.dst_w, plan.dst_h, dev.download(&dst)?)
}

pub fn distort_image(
    image: &Image,
    method: DistortMethod,
    args: &[f64],
    best_fit: bool,
) -> Result<Image> {
    render_inverse_map(image, &plan_distort(image, method, args, best_fit)?)
}

pub fn affine_transform_image(image: &Image, affine: &AffineMatrix) -> Result<Image> {
    render_inverse_map(image, &plan_affine_transform(image, affine)?)
}

pub fn distort_resize_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    render_inverse_map(image, &plan_distort_resize(image, dst_w, dst_h)?)
}

struct ShearPass<'a> {
    func: &'a CudaFunction,
    bg: &'a CudaSlice<Quantum>,
    ch: usize,
}

impl ShearPass<'_> {
    fn run(
        &self,
        dev: &Device,
        src: &CudaSlice<Quantum>,
        (src_w, src_h): (usize, usize),
        (out_w, out_h): (usize, usize),
        shear: f64,
        offset: isize,
        out_n: usize,
    ) -> Result<CudaSlice<Quantum>> {
        let mut dst = dev.alloc(out_w * out_h * self.ch)?;
        let (src_w, src_h, ch) = (to_i32(src_w)?, to_i32(src_h)?, to_i32(self.ch)?);
        let offset = i32::try_from(offset).map_err(|_| Error::AllocationOverflow)?;
        let out_n = to_i32(out_n)?;
        let mut launch = dev.stream.launch_builder(self.func);
        launch
            .arg(src)
            .arg(&mut dst)
            .arg(&src_w)
            .arg(&src_h)
            .arg(&ch)
            .arg(self.bg)
            .arg(&shear)
            .arg(&offset)
            .arg(&out_n);
        // SAFETY: argument order and types match `x_shear` / `y_shear` in kernels.cu.
        unsafe { launch.launch(grid_2d(out_w, out_h)) }.map_err(cuda_err)?;
        Ok(dst)
    }
}

pub fn shear_rotate_image(image: &Image, degrees: f64) -> Result<Image> {
    let plan = match plan_shear_rotate(image, degrees, true)? {
        RotatePlan::Done(out) => return Ok(out),
        RotatePlan::Shear(plan) => plan,
    };
    let ch = check_channels(&plan.base)?;
    let dev = device()?;
    let (w0, h0) = (plan.base.width(), plan.base.height());
    let (w1, h2, dst_w) = (plan.w1, plan.h2, plan.dst_w);
    let bg = dev.upload(&plan.bg)?;
    let x_pass = ShearPass {
        func: &dev.x_shear,
        bg: &bg,
        ch,
    };
    let y_pass = ShearPass {
        func: &dev.y_shear,
        ..x_pass
    };

    let src = dev.upload(plan.base.pixels())?;
    let p1 = x_pass.run(
        dev,
        &src,
        (w0, h0),
        (w1, h0),
        plan.x_shear,
        plan.x_pad1 as isize,
        w1,
    )?;
    let p2 = y_pass.run(
        dev,
        &p1,
        (w1, h0),
        (w1, h2),
        plan.y_shear,
        plan.y_pad2 as isize,
        h2,
    )?;
    let p3 = x_pass.run(
        dev,
        &p2,
        (w1, h2),
        (dst_w, h2),
        plan.x_shear,
        plan.x_off3,
        dst_w,
    )?;
    finish_shear_rotate(&plan, &dev.download(&p3)?)
}

pub fn shear_image(image: &Image, x_shear_deg: f64, y_shear_deg: f64) -> Result<Image> {
    if !x_shear_deg.is_finite() || !y_shear_deg.is_finite() {
        return Err(Error::InvalidArgument("shear angles must be finite".into()));
    }
    let ch = check_channels(image)?;
    let dev = device()?;
    let sx = (-x_shear_deg.to_radians()).tan();
    let sy = y_shear_deg.to_radians().tan();
    let bg = dev.upload(&image.background_pixel())?;
    let x_pass = ShearPass {
        func: &dev.x_shear,
        bg: &bg,
        ch,
    };
    let y_pass = ShearPass {
        func: &dev.y_shear,
        ..x_pass
    };

    let (w0, h0) = (image.width(), image.height());
    let x_pad = (sx.abs() * (h0 as f64 - 1.0) * 0.5).ceil() as usize;
    let w1 = w0 + x_pad * 2;
    let y_pad = (sy.abs() * (w1 as f64 - 1.0) * 0.5).ceil() as usize;
    let h2 = h0 + y_pad * 2;

    let src = dev.upload(image.pixels())?;
    let p1 = x_pass.run(dev, &src, (w0, h0), (w1, h0), sx, x_pad as isize, w1)?;
    let p2 = y_pass.run(dev, &p1, (w1, h0), (w1, h2), sy, y_pad as isize, h2)?;
    image.with_new_pixels(w1, h2, dev.download(&p2)?)
}

pub fn rotate_image(image: &Image, degrees: f64) -> Result<Image> {
    shear_rotate_image(image, degrees)
}

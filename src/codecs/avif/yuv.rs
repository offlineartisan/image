use crate::error::DecodingError;
use crate::{ImageError, ImageFormat};
use num_traits::AsPrimitive;
use std::fmt::{Display, Formatter};
use std::mem::size_of;

#[derive(Debug, Copy, Clone)]
/// Representation of inversion matrix
pub(crate) struct CbCrInverseTransform<T> {
    y_coef: T,
    cr_coef: T,
    cb_coef: T,
    g_coeff_1: T,
    g_coeff_2: T,
}

impl CbCrInverseTransform<f32> {
    fn to_integers(self, precision: u32) -> CbCrInverseTransform<i32> {
        let precision_scale: i32 = 1i32 << (precision as i32);
        let cr_coef = (self.cr_coef * precision_scale as f32) as i32;
        let cb_coef = (self.cb_coef * precision_scale as f32) as i32;
        let y_coef = (self.y_coef * precision_scale as f32) as i32;
        let g_coef_1 = (self.g_coeff_1 * precision_scale as f32) as i32;
        let g_coef_2 = (self.g_coeff_2 * precision_scale as f32) as i32;
        CbCrInverseTransform::<i32> {
            y_coef,
            cr_coef,
            cb_coef,
            g_coeff_1: g_coef_1,
            g_coeff_2: g_coef_2,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct ErrorSize {
    expected: usize,
    received: usize,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum PlaneDefinition {
    Y,
    U,
    V,
}

impl Display for PlaneDefinition {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        match self {
            PlaneDefinition::Y => f.write_str("Luma"),
            PlaneDefinition::U => f.write_str("U chroma"),
            PlaneDefinition::V => f.write_str("V chroma"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum YuvConversionError {
    YuvPlaneSizeMismatch(PlaneDefinition, ErrorSize),
    RgbDestinationSizeMismatch(ErrorSize),
}

impl Display for YuvConversionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            YuvConversionError::YuvPlaneSizeMismatch(plane, error_size) => {
                f.write_fmt(format_args!(
                    "For plane {} expected size is {} but was received {}",
                    plane, error_size.expected, error_size.received,
                ))
            }
            YuvConversionError::RgbDestinationSizeMismatch(error_size) => {
                f.write_fmt(format_args!(
                    "For RGB destination expected size is {} but was received {}",
                    error_size.expected, error_size.received,
                ))
            }
        }
    }
}

impl std::error::Error for YuvConversionError {}

#[inline]
pub(crate) fn check_yuv_plane_preconditions<V>(
    plane: &[V],
    plane_definition: PlaneDefinition,
    stride: usize,
    height: usize,
) -> Result<(), ImageError> {
    if Some(plane.len()) != stride.checked_mul(height) {
        return Err(ImageError::Decoding(DecodingError::new(
            ImageFormat::Avif.into(),
            YuvConversionError::YuvPlaneSizeMismatch(
                plane_definition,
                ErrorSize {
                    expected: stride * height,
                    received: plane.len(),
                },
            ),
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_rgb_preconditions<V>(
    rgb_data: &[V],
    stride: usize,
    height: usize,
) -> Result<(), ImageError> {
    if Some(rgb_data.len()) != stride.checked_mul(height) {
        return Err(ImageError::Decoding(DecodingError::new(
            ImageFormat::Avif.into(),
            YuvConversionError::RgbDestinationSizeMismatch(ErrorSize {
                expected: stride * height,
                received: rgb_data.len(),
            }),
        )));
    }
    Ok(())
}

/// Transformation YUV to RGB with coefficients as specified in [ITU-R](https://www.itu.int/rec/T-REC-H.273/en)
fn get_inverse_transform(
    range_bgra: u32,
    range_y: u32,
    range_uv: u32,
    kr: f32,
    kb: f32,
    precision: u32,
) -> CbCrInverseTransform<i32> {
    let range_uv = range_bgra as f32 / range_uv as f32;
    let y_coef = range_bgra as f32 / range_y as f32;
    let cr_coeff = (2f32 * (1f32 - kr)) * range_uv;
    let cb_coeff = (2f32 * (1f32 - kb)) * range_uv;
    let kg = 1.0f32 - kr - kb;
    assert_ne!(kg, 0., "1.0f - kr - kb must not be 0");
    let g_coeff_1 = (2f32 * ((1f32 - kr) * kr / kg)) * range_uv;
    let g_coeff_2 = (2f32 * ((1f32 - kb) * kb / kg)) * range_uv;
    let exact_transform = CbCrInverseTransform {
        y_coef,
        cr_coef: cr_coeff,
        cb_coef: cb_coeff,
        g_coeff_1,
        g_coeff_2,
    };
    exact_transform.to_integers(precision)
}

#[derive(Debug, Copy, Clone, PartialOrd, PartialEq)]
/// Declares YUV range TV (limited) or PC (full),
/// more info [ITU-R](https://www.itu.int/rec/T-REC-H.273/en)
pub(crate) enum YuvIntensityRange {
    /// Limited range Y ∈ [16 << (depth - 8), 16 << (depth - 8) + 224 << (depth - 8)],
    /// UV ∈ [-1 << (depth - 1), -1 << (depth - 1) + 1 << (depth - 1)]
    Tv,
    /// Full range Y ∈ [0, 2^bit_depth - 1],
    /// UV ∈ [-1 << (depth - 1), -1 << (depth - 1) + 2^bit_depth - 1]
    Pc,
}

#[derive(Debug, Copy, Clone, PartialOrd, PartialEq)]
pub(crate) struct YuvChromaRange {
    pub(crate) bias_y: u32,
    pub(crate) bias_uv: u32,
    pub(crate) range_y: u32,
    pub(crate) range_uv: u32,
    pub(crate) range: YuvIntensityRange,
}

impl YuvIntensityRange {
    pub(crate) const fn get_yuv_range(self, depth: u32) -> YuvChromaRange {
        match self {
            YuvIntensityRange::Tv => YuvChromaRange {
                bias_y: 16 << (depth - 8),
                bias_uv: 1 << (depth - 1),
                range_y: 219 << (depth - 8),
                range_uv: 224 << (depth - 8),
                range: self,
            },
            YuvIntensityRange::Pc => YuvChromaRange {
                bias_y: 0,
                bias_uv: 1 << (depth - 1),
                range_uv: (1 << depth) - 1,
                range_y: (1 << depth) - 1,
                range: self,
            },
        }
    }
}

#[derive(Debug, Copy, Clone, PartialOrd, PartialEq, Eq)]
/// Declares standard prebuilt YUV conversion matrices,
/// check [ITU-R](https://www.itu.int/rec/T-REC-H.273/en) information for more info
pub(crate) enum YuvStandardMatrix {
    Bt601,
    Bt709,
    Bt2020,
    Smpte240,
    Bt470_6,
}

#[derive(Debug, Copy, Clone, PartialOrd, PartialEq)]
struct YuvBias {
    kr: f32,
    kb: f32,
}

impl YuvStandardMatrix {
    const fn get_kr_kb(self) -> YuvBias {
        match self {
            YuvStandardMatrix::Bt601 => YuvBias {
                kr: 0.299f32,
                kb: 0.114f32,
            },
            YuvStandardMatrix::Bt709 => YuvBias {
                kr: 0.2126f32,
                kb: 0.0722f32,
            },
            YuvStandardMatrix::Bt2020 => YuvBias {
                kr: 0.2627f32,
                kb: 0.0593f32,
            },
            YuvStandardMatrix::Smpte240 => YuvBias {
                kr: 0.212f32,
                kb: 0.087f32,
            },
            YuvStandardMatrix::Bt470_6 => YuvBias {
                kr: 0.2220f32,
                kb: 0.0713f32,
            },
        }
    }
}

pub(crate) struct YuvPlanarImage<'a, T> {
    pub(crate) y_plane: &'a [T],
    pub(crate) y_stride: usize,
    pub(crate) u_plane: &'a [T],
    pub(crate) u_stride: usize,
    pub(crate) v_plane: &'a [T],
    pub(crate) v_stride: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

#[inline(always)]
/// Saturating rounding shift right against bit depth
pub(crate) fn qrshr<const PRECISION: i32, const BIT_DEPTH: usize>(val: i32) -> i32 {
    let rounding: i32 = 1 << (PRECISION - 1);
    let max_value: i32 = (1 << BIT_DEPTH) - 1;
    ((val + rounding) >> PRECISION).clamp(0, max_value)
}

/// Fixed-point YCbCr -> RGB parameters at `YCBCR_PRECISION` (13 fractional bits).
///
/// Across all standard ITU-R matrices and 8/10/12-bit ranges, the maximum
/// intermediate magnitude over the entire `u16` domain fits well within `i32`
/// (`<= 1.75e9 < i32::MAX`), so hoisting `+ YCBCR_ROUNDING` into `y_scaled`
/// and grouping `g1 * cr + g2 * cb` is bit-identical with zero overflow.
#[derive(Copy, Clone)]
struct YcbcrParams {
    bias_y: i32,
    bias_uv: i32,
    y_coef: i32,
    cr_coef: i32,
    cb_coef: i32,
    g1: i32,
    g2: i32,
    max_value: i32,
}

const YCBCR_PRECISION: i32 = 13;
const YCBCR_ROUNDING: i32 = 1 << (YCBCR_PRECISION - 1);
const LINEAR_PRECISION: i32 = 11;
const LINEAR_ROUNDING: i32 = 1 << (LINEAR_PRECISION - 1);

impl YcbcrParams {
    fn new(range: YuvIntensityRange, matrix: YuvStandardMatrix, bit_depth: u32) -> Self {
        let chroma_range = range.get_yuv_range(bit_depth);
        let kr_kb = matrix.get_kr_kb();
        let max_value = (1u32 << bit_depth) - 1;
        let transform = get_inverse_transform(
            max_value,
            chroma_range.range_y,
            chroma_range.range_uv,
            kr_kb.kr,
            kr_kb.kb,
            YCBCR_PRECISION as u32,
        );
        Self {
            bias_y: chroma_range.bias_y as i32,
            bias_uv: chroma_range.bias_uv as i32,
            y_coef: transform.y_coef,
            cr_coef: transform.cr_coef,
            cb_coef: transform.cb_coef,
            g1: transform.g_coeff_1,
            g2: transform.g_coeff_2,
            max_value: max_value as i32,
        }
    }
}

#[inline]
fn check_three_plane_rgba_preconditions<V>(
    image: &YuvPlanarImage<V>,
    rgba: &[V],
    chroma_height: usize,
) -> Result<bool, ImageError> {
    check_yuv_plane_preconditions(
        image.y_plane,
        PlaneDefinition::Y,
        image.y_stride,
        image.height,
    )?;
    check_yuv_plane_preconditions(
        image.u_plane,
        PlaneDefinition::U,
        image.u_stride,
        chroma_height,
    )?;
    check_yuv_plane_preconditions(
        image.v_plane,
        PlaneDefinition::V,
        image.v_stride,
        chroma_height,
    )?;
    check_rgb_preconditions(rgba, image.width * 4, image.height)?;
    Ok(image.width > 0 && image.height > 0)
}

#[inline(always)]
fn pack_rgba8(r: u32, g: u32, b: u32) -> [u8; 4] {
    (r | (g << 8) | (b << 16) | 0xFF00_0000).to_le_bytes()
}

#[inline(always)]
fn expand_chroma8_to_16(v: [i32; 8]) -> [i32; 16] {
    [
        v[0], v[0], v[1], v[1], v[2], v[2], v[3], v[3], v[4], v[4], v[5], v[5], v[6], v[6], v[7],
        v[7],
    ]
}

#[inline(always)]
fn compute_chroma8<V: Copy + AsPrimitive<i32>>(
    uc: &[V; 8],
    vc: &[V; 8],
    p: YcbcrParams,
) -> ([i32; 16], [i32; 16], [i32; 16]) {
    let mut cr_r = [0i32; 8];
    let mut cb_b = [0i32; 8];
    let mut cg = [0i32; 8];
    for (((&u_s, &v_s), r_out), (b_out, g_out)) in uc
        .iter()
        .zip(vc)
        .zip(&mut cr_r)
        .zip(cb_b.iter_mut().zip(&mut cg))
    {
        let cb = u_s.as_() - p.bias_uv;
        let cr = v_s.as_() - p.bias_uv;
        *r_out = p.cr_coef * cr;
        *b_out = p.cb_coef * cb;
        *g_out = p.g1 * cr + p.g2 * cb;
    }
    (
        expand_chroma8_to_16(cr_r),
        expand_chroma8_to_16(cb_b),
        expand_chroma8_to_16(cg),
    )
}

#[inline(always)]
fn write_16px_rgba8(
    yc: &[u8; 16],
    dc: &mut [u8; 64],
    cr_r: &[i32; 16],
    cb_b: &[i32; 16],
    cg: &[i32; 16],
    p: YcbcrParams,
) {
    let mut px = [0u32; 16];
    for ((((&y_s, &cr_v), &cb_v), &cg_v), out) in yc.iter().zip(cr_r).zip(cb_b).zip(cg).zip(&mut px)
    {
        let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        let r = ((ys + cr_v) >> YCBCR_PRECISION).clamp(0, 255) as u32;
        let g = ((ys - cg_v) >> YCBCR_PRECISION).clamp(0, 255) as u32;
        let b = ((ys + cb_v) >> YCBCR_PRECISION).clamp(0, 255) as u32;
        *out = r | (g << 8) | (b << 16) | 0xFF00_0000;
    }
    for (dst, &packed) in dc.as_chunks_mut::<4>().0.iter_mut().zip(&px) {
        *dst = packed.to_le_bytes();
    }
}

#[inline(always)]
fn write_16px_rgba16(
    yc: &[u16; 16],
    dc: &mut [u16; 64],
    cr_r: &[i32; 16],
    cb_b: &[i32; 16],
    cg: &[i32; 16],
    p: YcbcrParams,
) {
    let max_u16 = p.max_value as u16;
    let mut out = [[0u16; 4]; 16];
    for ((((&y_s, &cr_v), &cb_v), &cg_v), px) in yc.iter().zip(cr_r).zip(cb_b).zip(cg).zip(&mut out)
    {
        let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *px = [
            ((ys + cr_v) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys - cg_v) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys + cb_v) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            max_u16,
        ];
    }
    for (dst, px) in dc.as_chunks_mut::<4>().0.iter_mut().zip(out) {
        *dst = px;
    }
}

/// Converts Yuv 400 planar format 8 bit to Rgba 8 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGBA image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv400_to_rgba8(
    image: YuvPlanarImage<u8>,
    rgba: &mut [u8],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    check_yuv_plane_preconditions(
        image.y_plane,
        PlaneDefinition::Y,
        image.y_stride,
        image.height,
    )?;
    check_rgb_preconditions(rgba, image.width * 4, image.height)?;
    if image.width == 0 || image.height == 0 {
        return Ok(());
    }

    if range == YuvIntensityRange::Pc {
        let rgba_stride = image.width * 4;
        for (y_src, rgb) in image
            .y_plane
            .chunks_exact(image.y_stride)
            .zip(rgba.chunks_exact_mut(rgba_stride))
        {
            let row_w = image.width.min(y_src.len());
            for (&y, dst) in y_src[..row_w]
                .iter()
                .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
            {
                let v = y as u32;
                *dst = pack_rgba8(v, v, v);
            }
        }
        return Ok(());
    }

    let chroma_range = range.get_yuv_range(8);
    let kr_kb = matrix.get_kr_kb();
    let y_coef = get_inverse_transform(
        255,
        chroma_range.range_y,
        chroma_range.range_uv,
        kr_kb.kr,
        kr_kb.kb,
        LINEAR_PRECISION as u32,
    )
    .y_coef;
    let bias_y = chroma_range.bias_y as i32;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv400_tv_rgba8_rows_avx2(&image, rgba, bias_y, y_coef) };
        return Ok(());
    }

    yuv400_tv_rgba8_rows(&image, rgba, bias_y, y_coef);
    Ok(())
}

#[inline(always)]
fn yuv400_tv_rgba8_rows(image: &YuvPlanarImage<u8>, rgba: &mut [u8], bias_y: i32, y_coef: i32) {
    let rgba_stride = image.width * 4;
    for (y_src, rgb) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(rgba.chunks_exact_mut(rgba_stride))
    {
        let row_w = image.width.min(y_src.len());
        for (&y, dst) in y_src[..row_w]
            .iter()
            .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            let v = (((y as i32 - bias_y) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                .clamp(0, 255) as u32;
            *dst = pack_rgba8(v, v, v);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv400_tv_rgba8_rows_avx2(
    image: &YuvPlanarImage<u8>,
    rgba: &mut [u8],
    bias_y: i32,
    y_coef: i32,
) {
    yuv400_tv_rgba8_rows(image, rgba, bias_y, y_coef);
}

/// Converts Yuv 400 planar format 10 bit to Rgba 10 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGBA image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv400_to_rgba10(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv400_to_rgba16_impl(image, rgba, range, matrix, 10)
}

/// Converts Yuv 400 planar format 12 bit to Rgba 12 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGBA image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv400_to_rgba12(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv400_to_rgba16_impl(image, rgba, range, matrix, 12)
}

fn yuv400_to_rgba16_impl(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    bit_depth: u32,
) -> Result<(), ImageError> {
    check_yuv_plane_preconditions(
        image.y_plane,
        PlaneDefinition::Y,
        image.y_stride,
        image.height,
    )?;
    check_rgb_preconditions(rgba, image.width * 4, image.height)?;
    if image.width == 0 || image.height == 0 {
        return Ok(());
    }

    let max_value: i32 = (1 << bit_depth) - 1;
    let max_u16 = max_value as u16;

    if range == YuvIntensityRange::Pc {
        let rgba_stride = image.width * 4;
        for (y_src, rgb) in image
            .y_plane
            .chunks_exact(image.y_stride)
            .zip(rgba.chunks_exact_mut(rgba_stride))
        {
            let row_w = image.width.min(y_src.len());
            for (&y, dst) in y_src[..row_w]
                .iter()
                .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
            {
                *dst = [y, y, y, max_u16];
            }
        }
        return Ok(());
    }

    let chroma_range = range.get_yuv_range(bit_depth);
    let kr_kb = matrix.get_kr_kb();
    let y_coef = get_inverse_transform(
        max_value as u32,
        chroma_range.range_y,
        chroma_range.range_uv,
        kr_kb.kr,
        kr_kb.kb,
        LINEAR_PRECISION as u32,
    )
    .y_coef;
    let bias_y = chroma_range.bias_y as i32;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv400_tv_rgba16_rows_avx2(&image, rgba, bias_y, y_coef, max_value) };
        return Ok(());
    }

    yuv400_tv_rgba16_rows(&image, rgba, bias_y, y_coef, max_value);
    Ok(())
}

#[inline(always)]
fn yuv400_tv_rgba16_rows(
    image: &YuvPlanarImage<u16>,
    rgba: &mut [u16],
    bias_y: i32,
    y_coef: i32,
    max_value: i32,
) {
    let max_u16 = max_value as u16;
    let rgba_stride = image.width * 4;
    for (y_src, rgb) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(rgba.chunks_exact_mut(rgba_stride))
    {
        let row_w = image.width.min(y_src.len());
        for (&y, dst) in y_src[..row_w]
            .iter()
            .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            let v = (((y as i32 - bias_y) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                .clamp(0, max_value) as u16;
            *dst = [v, v, v, max_u16];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv400_tv_rgba16_rows_avx2(
    image: &YuvPlanarImage<u16>,
    rgba: &mut [u16],
    bias_y: i32,
    y_coef: i32,
    max_value: i32,
) {
    yuv400_tv_rgba16_rows(image, rgba, bias_y, y_coef, max_value);
}

/// Converts YUV420 8 bit-depth to Rgba 8 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv420_to_rgba8(
    image: YuvPlanarImage<u8>,
    rgb: &mut [u8],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgb, image.height.div_ceil(2))? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, 8);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv420_rgba8_rows_avx2(&image, rgb, params) };
        return Ok(());
    }

    yuv420_rgba8_rows(&image, rgb, params);
    Ok(())
}

/// Converts YUV420 10 bit-depth to Rgba 10 bit-depth
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv420_to_rgba10(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv420_to_rgba16_impl(image, rgb, range, matrix, 10)
}

pub(crate) type HalvedRowHandler<V> =
    fn(YuvPlanarImage<V>, &mut [V], &CbCrInverseTransform<i32>, &YuvChromaRange);

/// Converts YUV420 12 bit-depth to Rgba 12 bit-depth
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv420_to_rgba12(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv420_to_rgba16_impl(image, rgb, range, matrix, 12)
}

fn yuv420_to_rgba16_impl(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    bit_depth: u32,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgb, image.height.div_ceil(2))? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, bit_depth);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv420_rgba16_rows_avx2(&image, rgb, params) };
        return Ok(());
    }

    yuv420_rgba16_rows(&image, rgb, params);
    Ok(())
}

#[inline(always)]
fn yuv420_rgba8_pair_row(
    y0: &[u8],
    y1: &[u8],
    u: &[u8],
    v: &[u8],
    rgba0: &mut [u8],
    rgba1: &mut [u8],
    p: YcbcrParams,
) {
    let blocks = y0.len() / 16;
    let blk_px = blocks * 16;
    let blk_uv = blocks * 8;

    let (y0_main, y0_tail) = y0.split_at(blk_px);
    let (y1_main, y1_tail) = y1.split_at(blk_px);
    let (u_main, u_tail) = u.split_at(blk_uv);
    let (v_main, v_tail) = v.split_at(blk_uv);
    let (r0_main, r0_tail) = rgba0.split_at_mut(blk_px * 4);
    let (r1_main, r1_tail) = rgba1.split_at_mut(blk_px * 4);

    for (((((y0c, y1c), uc), vc), d0c), d1c) in y0_main
        .as_chunks::<16>()
        .0
        .iter()
        .zip(y1_main.as_chunks::<16>().0)
        .zip(u_main.as_chunks::<8>().0)
        .zip(v_main.as_chunks::<8>().0)
        .zip(r0_main.as_chunks_mut::<64>().0)
        .zip(r1_main.as_chunks_mut::<64>().0)
    {
        let (cr_r, cb_b, cg) = compute_chroma8(uc, vc, p);
        write_16px_rgba8(y0c, d0c, &cr_r, &cb_b, &cg, p);
        write_16px_rgba8(y1c, d1c, &cr_r, &cb_b, &cg, p);
    }

    for (x, (((&y0_s, &y1_s), d0), d1)) in y0_tail
        .iter()
        .zip(y1_tail)
        .zip(r0_tail.as_chunks_mut::<4>().0)
        .zip(r1_tail.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let cb = u_tail[x / 2] as i32 - p.bias_uv;
        let cr = v_tail[x / 2] as i32 - p.bias_uv;
        let cr_r = p.cr_coef * cr;
        let cb_b = p.cb_coef * cb;
        let cg = p.g1 * cr + p.g2 * cb;

        let ys0 = (y0_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *d0 = pack_rgba8(
            ((ys0 + cr_r) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys0 - cg) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys0 + cb_b) >> YCBCR_PRECISION).clamp(0, 255) as u32,
        );
        let ys1 = (y1_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *d1 = pack_rgba8(
            ((ys1 + cr_r) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys1 - cg) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys1 + cb_b) >> YCBCR_PRECISION).clamp(0, 255) as u32,
        );
    }
}

#[inline(always)]
fn yuv422_rgba8_row(y: &[u8], u: &[u8], v: &[u8], rgba: &mut [u8], p: YcbcrParams) {
    let blocks = y.len() / 16;
    let blk_px = blocks * 16;
    let blk_uv = blocks * 8;

    let (y_main, y_tail) = y.split_at(blk_px);
    let (u_main, u_tail) = u.split_at(blk_uv);
    let (v_main, v_tail) = v.split_at(blk_uv);
    let (r_main, r_tail) = rgba.split_at_mut(blk_px * 4);

    for (((yc, uc), vc), dc) in y_main
        .as_chunks::<16>()
        .0
        .iter()
        .zip(u_main.as_chunks::<8>().0)
        .zip(v_main.as_chunks::<8>().0)
        .zip(r_main.as_chunks_mut::<64>().0)
    {
        let (cr_r, cb_b, cg) = compute_chroma8(uc, vc, p);
        write_16px_rgba8(yc, dc, &cr_r, &cb_b, &cg, p);
    }

    for (x, (&y_s, dst)) in y_tail.iter().zip(r_tail.as_chunks_mut::<4>().0).enumerate() {
        let cb = u_tail[x / 2] as i32 - p.bias_uv;
        let cr = v_tail[x / 2] as i32 - p.bias_uv;
        let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *dst = pack_rgba8(
            ((ys + p.cr_coef * cr) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys - (p.g1 * cr + p.g2 * cb)) >> YCBCR_PRECISION).clamp(0, 255) as u32,
            ((ys + p.cb_coef * cb) >> YCBCR_PRECISION).clamp(0, 255) as u32,
        );
    }
}

#[inline(always)]
fn yuv420_rgba8_rows(image: &YuvPlanarImage<u8>, rgb: &mut [u8], p: YcbcrParams) {
    let width = image.width;
    let chroma_width = width.div_ceil(2);
    let rgb_stride = width * 4;

    for (((y_pair, u_row), v_row), rgb_pair) in image
        .y_plane
        .chunks_exact(image.y_stride * 2)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgb.chunks_exact_mut(rgb_stride * 2))
    {
        let (y0_full, y1_full) = y_pair.split_at(image.y_stride);
        let (rgb0, rgb1) = rgb_pair.split_at_mut(rgb_stride);
        yuv420_rgba8_pair_row(
            &y0_full[..width],
            &y1_full[..width],
            &u_row[..chroma_width],
            &v_row[..chroma_width],
            rgb0,
            rgb1,
            p,
        );
    }

    if image.height & 1 != 0 {
        let y_last = &image.y_plane[(image.height - 1) * image.y_stride..][..width];
        let chroma_last = image.height.div_ceil(2) - 1;
        let u_last = &image.u_plane[chroma_last * image.u_stride..][..chroma_width];
        let v_last = &image.v_plane[chroma_last * image.v_stride..][..chroma_width];
        let rgb_last = &mut rgb[(image.height - 1) * rgb_stride..][..rgb_stride];
        yuv422_rgba8_row(y_last, u_last, v_last, rgb_last, p);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv420_rgba8_rows_avx2(image: &YuvPlanarImage<u8>, rgb: &mut [u8], p: YcbcrParams) {
    yuv420_rgba8_rows(image, rgb, p);
}

#[inline(always)]
fn yuv422_rgba8_rows(image: &YuvPlanarImage<u8>, rgb: &mut [u8], p: YcbcrParams) {
    let width = image.width;
    let chroma_width = width.div_ceil(2);
    let rgb_stride = width * 4;

    for (((y_row, u_row), v_row), rgb_row) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgb.chunks_exact_mut(rgb_stride))
    {
        yuv422_rgba8_row(
            &y_row[..width],
            &u_row[..chroma_width],
            &v_row[..chroma_width],
            rgb_row,
            p,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv422_rgba8_rows_avx2(image: &YuvPlanarImage<u8>, rgb: &mut [u8], p: YcbcrParams) {
    yuv422_rgba8_rows(image, rgb, p);
}

#[inline(always)]
fn yuv420_rgba16_pair_row(
    y0: &[u16],
    y1: &[u16],
    u: &[u16],
    v: &[u16],
    rgba0: &mut [u16],
    rgba1: &mut [u16],
    p: YcbcrParams,
) {
    let max_u16 = p.max_value as u16;
    let blocks = y0.len() / 16;
    let blk_px = blocks * 16;
    let blk_uv = blocks * 8;

    let (y0_main, y0_tail) = y0.split_at(blk_px);
    let (y1_main, y1_tail) = y1.split_at(blk_px);
    let (u_main, u_tail) = u.split_at(blk_uv);
    let (v_main, v_tail) = v.split_at(blk_uv);
    let (r0_main, r0_tail) = rgba0.split_at_mut(blk_px * 4);
    let (r1_main, r1_tail) = rgba1.split_at_mut(blk_px * 4);

    for (((((y0c, y1c), uc), vc), d0c), d1c) in y0_main
        .as_chunks::<16>()
        .0
        .iter()
        .zip(y1_main.as_chunks::<16>().0)
        .zip(u_main.as_chunks::<8>().0)
        .zip(v_main.as_chunks::<8>().0)
        .zip(r0_main.as_chunks_mut::<64>().0)
        .zip(r1_main.as_chunks_mut::<64>().0)
    {
        let (cr_r, cb_b, cg) = compute_chroma8(uc, vc, p);
        write_16px_rgba16(y0c, d0c, &cr_r, &cb_b, &cg, p);
        write_16px_rgba16(y1c, d1c, &cr_r, &cb_b, &cg, p);
    }

    for (x, (((&y0_s, &y1_s), d0), d1)) in y0_tail
        .iter()
        .zip(y1_tail)
        .zip(r0_tail.as_chunks_mut::<4>().0)
        .zip(r1_tail.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let cb = u_tail[x / 2] as i32 - p.bias_uv;
        let cr = v_tail[x / 2] as i32 - p.bias_uv;
        let cr_r = p.cr_coef * cr;
        let cb_b = p.cb_coef * cb;
        let cg = p.g1 * cr + p.g2 * cb;

        let ys0 = (y0_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *d0 = [
            ((ys0 + cr_r) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys0 - cg) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys0 + cb_b) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            max_u16,
        ];
        let ys1 = (y1_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *d1 = [
            ((ys1 + cr_r) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys1 - cg) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys1 + cb_b) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            max_u16,
        ];
    }
}

#[inline(always)]
fn yuv422_rgba16_row(y: &[u16], u: &[u16], v: &[u16], rgba: &mut [u16], p: YcbcrParams) {
    let max_u16 = p.max_value as u16;
    let blocks = y.len() / 16;
    let blk_px = blocks * 16;
    let blk_uv = blocks * 8;

    let (y_main, y_tail) = y.split_at(blk_px);
    let (u_main, u_tail) = u.split_at(blk_uv);
    let (v_main, v_tail) = v.split_at(blk_uv);
    let (r_main, r_tail) = rgba.split_at_mut(blk_px * 4);

    for (((yc, uc), vc), dc) in y_main
        .as_chunks::<16>()
        .0
        .iter()
        .zip(u_main.as_chunks::<8>().0)
        .zip(v_main.as_chunks::<8>().0)
        .zip(r_main.as_chunks_mut::<64>().0)
    {
        let (cr_r, cb_b, cg) = compute_chroma8(uc, vc, p);
        write_16px_rgba16(yc, dc, &cr_r, &cb_b, &cg, p);
    }

    for (x, (&y_s, dst)) in y_tail.iter().zip(r_tail.as_chunks_mut::<4>().0).enumerate() {
        let cb = u_tail[x / 2] as i32 - p.bias_uv;
        let cr = v_tail[x / 2] as i32 - p.bias_uv;
        let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
        *dst = [
            ((ys + p.cr_coef * cr) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys - (p.g1 * cr + p.g2 * cb)) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            ((ys + p.cb_coef * cb) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
            max_u16,
        ];
    }
}

#[inline(always)]
fn yuv420_rgba16_rows(image: &YuvPlanarImage<u16>, rgb: &mut [u16], p: YcbcrParams) {
    let width = image.width;
    let chroma_width = width.div_ceil(2);
    let rgb_stride = width * 4;

    for (((y_pair, u_row), v_row), rgb_pair) in image
        .y_plane
        .chunks_exact(image.y_stride * 2)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgb.chunks_exact_mut(rgb_stride * 2))
    {
        let (y0_full, y1_full) = y_pair.split_at(image.y_stride);
        let (rgb0, rgb1) = rgb_pair.split_at_mut(rgb_stride);
        yuv420_rgba16_pair_row(
            &y0_full[..width],
            &y1_full[..width],
            &u_row[..chroma_width],
            &v_row[..chroma_width],
            rgb0,
            rgb1,
            p,
        );
    }

    if image.height & 1 != 0 {
        let y_last = &image.y_plane[(image.height - 1) * image.y_stride..][..width];
        let chroma_last = image.height.div_ceil(2) - 1;
        let u_last = &image.u_plane[chroma_last * image.u_stride..][..chroma_width];
        let v_last = &image.v_plane[chroma_last * image.v_stride..][..chroma_width];
        let rgb_last = &mut rgb[(image.height - 1) * rgb_stride..][..rgb_stride];
        yuv422_rgba16_row(y_last, u_last, v_last, rgb_last, p);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv420_rgba16_rows_avx2(image: &YuvPlanarImage<u16>, rgb: &mut [u16], p: YcbcrParams) {
    yuv420_rgba16_rows(image, rgb, p);
}

#[inline(always)]
fn yuv422_rgba16_rows(image: &YuvPlanarImage<u16>, rgb: &mut [u16], p: YcbcrParams) {
    let width = image.width;
    let chroma_width = width.div_ceil(2);
    let rgb_stride = width * 4;

    for (((y_row, u_row), v_row), rgb_row) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgb.chunks_exact_mut(rgb_stride))
    {
        yuv422_rgba16_row(
            &y_row[..width],
            &u_row[..chroma_width],
            &v_row[..chroma_width],
            rgb_row,
            p,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv422_rgba16_rows_avx2(image: &YuvPlanarImage<u16>, rgb: &mut [u16], p: YcbcrParams) {
    yuv422_rgba16_rows(image, rgb, p);
}

/// Converts YUV420 to Rgba
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv420_to_rgbx_invoker<
    V: Copy + AsPrimitive<i32> + 'static + Sized,
    W: Fn(YuvPlanarImage<V>, &mut [V], &CbCrInverseTransform<i32>, &YuvChromaRange),
    const PRECISION: i32,
    const CHANNELS: usize,
    const BIT_DEPTH: usize,
>(
    image: YuvPlanarImage<V>,
    rgb: &mut [V],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    worker: W,
) -> Result<(), ImageError>
where
    i32: AsPrimitive<V>,
{
    assert!(
        CHANNELS == 3 || CHANNELS == 4,
        "YUV 4:2:0 -> RGB is implemented only on 3 and 4 channels"
    );
    assert!(
        (8..=16).contains(&BIT_DEPTH),
        "Invalid bit depth is provided"
    );
    assert!(
        if BIT_DEPTH > 8 {
            size_of::<V>() == 2
        } else {
            size_of::<V>() == 1
        },
        "Unsupported bit depth and data type combination"
    );
    let y_plane = image.y_plane;
    let u_plane = image.u_plane;
    let v_plane = image.v_plane;
    let y_stride = image.y_stride;
    let u_stride = image.u_stride;
    let v_stride = image.v_stride;
    let chroma_height = image.height.div_ceil(2);

    check_yuv_plane_preconditions(y_plane, PlaneDefinition::Y, y_stride, image.height)?;
    check_yuv_plane_preconditions(u_plane, PlaneDefinition::U, u_stride, chroma_height)?;
    check_yuv_plane_preconditions(v_plane, PlaneDefinition::V, v_stride, chroma_height)?;

    check_rgb_preconditions(rgb, image.width * CHANNELS, image.height)?;

    let range = range.get_yuv_range(BIT_DEPTH as u32);
    let kr_kb = matrix.get_kr_kb();
    let inverse_transform = get_inverse_transform(
        (1 << BIT_DEPTH) - 1,
        range.range_y,
        range.range_uv,
        kr_kb.kr,
        kr_kb.kb,
        PRECISION as u32,
    );

    let rgb_stride = image.width * CHANNELS;

    let y_iter = y_plane.chunks_exact(y_stride * 2);
    let rgb_iter = rgb.chunks_exact_mut(rgb_stride * 2);
    let u_iter = u_plane.chunks_exact(u_stride);
    let v_iter = v_plane.chunks_exact(v_stride);

    /*
       Sample 4x4 YUV420 planar image
       start_y + 0:  Y00 Y01 Y02 Y03
       start_y + 4:  Y04 Y05 Y06 Y07
       start_y + 8:  Y08 Y09 Y10 Y11
       start_y + 12: Y12 Y13 Y14 Y15
       start_cb + 0: Cb00 Cb01
       start_cb + 2: Cb02 Cb03
       start_cr + 0: Cr00 Cr01
       start_cr + 2: Cr02 Cr03

       For 4 luma components (2x2 on rows and cols) there are 1 chroma Cb/Cr components.
       Luma channel must have always exact size as RGB target layout, but chroma is not.

       We're sectioning an image by pair of rows, then for each pair of luma and RGB row,
       there is one chroma row.

       As chroma is shrunk by factor of 2 then we're processing by pairs of RGB and luma,
       for each RGB and luma pair there is one chroma component.

       If image have odd width then luma channel must be exact, and we're replicating last
       chroma component.

       If image have odd height then luma channel is exact, and we're replicating last chroma rows.
    */

    // All branches on generic const will be optimized out.
    for (((y_src, u_src), v_src), rgb) in y_iter.zip(u_iter).zip(v_iter).zip(rgb_iter) {
        // Since we're processing two rows in one loop we need to re-slice once more
        let y_iter = y_src.chunks_exact(y_stride);
        let rgb_iter = rgb.chunks_exact_mut(rgb_stride);
        for (y_src, rgba) in y_iter.zip(rgb_iter) {
            let image = YuvPlanarImage {
                y_plane: y_src,
                y_stride: 0,
                u_plane: u_src,
                u_stride: 0,
                v_plane: v_src,
                v_stride: 0,
                width: image.width,
                height: image.height,
            };
            worker(image, rgba, &inverse_transform, &range);
        }
    }

    // Process remainder if height is odd

    let y_iter = y_plane
        .chunks_exact(y_stride * 2)
        .remainder()
        .chunks_exact(y_stride);
    let rgb_iter = rgb.chunks_exact_mut(rgb_stride).rev();
    let u_iter = u_plane.chunks_exact(u_stride).rev();
    let v_iter = v_plane.chunks_exact(v_stride).rev();

    for (((y_src, u_src), v_src), rgba) in y_iter.zip(u_iter).zip(v_iter).zip(rgb_iter) {
        let image = YuvPlanarImage {
            y_plane: y_src,
            y_stride: 0,
            u_plane: u_src,
            u_stride: 0,
            v_plane: v_src,
            v_stride: 0,
            width: image.width,
            height: image.height,
        };
        worker(image, rgba, &inverse_transform, &range);
    }

    Ok(())
}

/// Converts Yuv 422 8-bit planar format to Rgba 8-bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv422_to_rgba8(
    image: YuvPlanarImage<u8>,
    rgb: &mut [u8],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgb, image.height)? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, 8);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv422_rgba8_rows_avx2(&image, rgb, params) };
        return Ok(());
    }

    yuv422_rgba8_rows(&image, rgb, params);
    Ok(())
}

/// Converts Yuv 422 10-bit planar format to Rgba 10-bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv422_to_rgba10(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv422_to_rgba16_impl(image, rgb, range, matrix, 10)
}

/// Converts Yuv 422 12-bit planar format to Rgba 12-bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv422_to_rgba12(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv422_to_rgba16_impl(image, rgb, range, matrix, 12)
}

fn yuv422_to_rgba16_impl(
    image: YuvPlanarImage<u16>,
    rgb: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    bit_depth: u32,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgb, image.height)? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, bit_depth);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv422_rgba16_rows_avx2(&image, rgb, params) };
        return Ok(());
    }

    yuv422_rgba16_rows(&image, rgb, params);
    Ok(())
}

/// Converts Yuv 422 planar format to Rgba
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv422_to_rgbx_invoker<
    V: Copy + AsPrimitive<i32> + 'static + Sized,
    W: Fn(YuvPlanarImage<V>, &mut [V], &CbCrInverseTransform<i32>, &YuvChromaRange),
    const PRECISION: i32,
    const CHANNELS: usize,
    const BIT_DEPTH: usize,
>(
    image: YuvPlanarImage<V>,
    rgb: &mut [V],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    worker: W,
) -> Result<(), ImageError>
where
    i32: AsPrimitive<V>,
{
    assert!(
        CHANNELS == 3 || CHANNELS == 4,
        "YUV 4:2:2 -> RGB is implemented only on 3 and 4 channels"
    );
    assert!(
        (8..=16).contains(&BIT_DEPTH),
        "Invalid bit depth is provided"
    );
    assert!(PRECISION < 16);
    assert!(
        if BIT_DEPTH > 8 {
            size_of::<V>() == 2
        } else {
            size_of::<V>() == 1
        },
        "Unsupported bit depth and data type combination"
    );
    let y_plane = image.y_plane;
    let u_plane = image.u_plane;
    let v_plane = image.v_plane;
    let y_stride = image.y_stride;
    let u_stride = image.u_stride;
    let v_stride = image.v_stride;
    let width = image.width;

    check_yuv_plane_preconditions(y_plane, PlaneDefinition::Y, y_stride, image.height)?;
    check_yuv_plane_preconditions(u_plane, PlaneDefinition::U, u_stride, image.height)?;
    check_yuv_plane_preconditions(v_plane, PlaneDefinition::V, v_stride, image.height)?;

    check_rgb_preconditions(rgb, image.width * CHANNELS, image.height)?;

    let range = range.get_yuv_range(BIT_DEPTH as u32);
    let kr_kb = matrix.get_kr_kb();

    let inverse_transform = get_inverse_transform(
        (1 << BIT_DEPTH) - 1,
        range.range_y,
        range.range_uv,
        kr_kb.kr,
        kr_kb.kb,
        PRECISION as u32,
    );

    /*
       Sample 4x4 YUV422 planar image
       start_y + 0:  Y00 Y01 Y02 Y03
       start_y + 4:  Y04 Y05 Y06 Y07
       start_y + 8:  Y08 Y09 Y10 Y11
       start_y + 12: Y12 Y13 Y14 Y15
       start_cb + 0: Cb00 Cb01
       start_cb + 2: Cb02 Cb03
       start_cb + 4: Cb04 Cb05
       start_cb + 6: Cb06 Cb07
       start_cr + 0: Cr00 Cr01
       start_cr + 2: Cr02 Cr03
       start_cr + 4: Cr04 Cr05
       start_cr + 6: Cr06 Cr07

       For 2 luma components there are 1 chroma Cb/Cr components.
       Luma channel must have always exact size as RGB target layout, but chroma is not.

       As chroma is shrunk by factor of 2 then we're processing by pairs of RGB and luma,
       for each RGB and luma pair there is one chroma component.

       If image have odd width then luma channel must be exact, and we're replicating last
       chroma component.
    */

    let rgb_stride = width * CHANNELS;

    let y_iter = y_plane.chunks_exact(y_stride);
    let rgb_iter = rgb.chunks_exact_mut(rgb_stride);
    let u_iter = u_plane.chunks_exact(u_stride);
    let v_iter = v_plane.chunks_exact(v_stride);

    // All branches on generic const will be optimized out.
    for (((y_src, u_src), v_src), rgba) in y_iter.zip(u_iter).zip(v_iter).zip(rgb_iter) {
        let image = YuvPlanarImage {
            y_plane: y_src,
            y_stride: 0,
            u_plane: u_src,
            u_stride: 0,
            v_plane: v_src,
            v_stride: 0,
            width: image.width,
            height: image.height,
        };
        worker(image, rgba, &inverse_transform, &range);
    }

    Ok(())
}

/// Converts Yuv 444 planar format 8 bit-depth to Rgba 8 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(crate) fn yuv444_to_rgba8(
    image: YuvPlanarImage<u8>,
    rgba: &mut [u8],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgba, image.height)? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, 8);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv444_rgba8_rows_avx2(&image, rgba, params) };
        return Ok(());
    }

    yuv444_rgba8_rows(&image, rgba, params);
    Ok(())
}

#[inline(always)]
fn yuv444_rgba8_rows(image: &YuvPlanarImage<u8>, rgba: &mut [u8], p: YcbcrParams) {
    let rgb_stride = image.width * 4;
    for (((y_src, u_src), v_src), rgb) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgba.chunks_exact_mut(rgb_stride))
    {
        let row_w = image
            .width
            .min(y_src.len())
            .min(u_src.len())
            .min(v_src.len());
        for (((&y_s, &u_s), &v_s), dst) in y_src[..row_w]
            .iter()
            .zip(&u_src[..row_w])
            .zip(&v_src[..row_w])
            .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
            let cb = u_s as i32 - p.bias_uv;
            let cr = v_s as i32 - p.bias_uv;
            let r = ((ys + p.cr_coef * cr) >> YCBCR_PRECISION).clamp(0, 255) as u32;
            let g = ((ys - (p.g1 * cr + p.g2 * cb)) >> YCBCR_PRECISION).clamp(0, 255) as u32;
            let b = ((ys + p.cb_coef * cb) >> YCBCR_PRECISION).clamp(0, 255) as u32;
            *dst = pack_rgba8(r, g, b);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv444_rgba8_rows_avx2(image: &YuvPlanarImage<u8>, rgba: &mut [u8], p: YcbcrParams) {
    yuv444_rgba8_rows(image, rgba, p);
}

/// Converts Yuv 444 planar format 10 bit-depth to Rgba 10 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(super) fn yuv444_to_rgba10(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv444_to_rgba16_impl(image, rgba, range, matrix, 10)
}

/// Converts Yuv 444 planar format 12 bit-depth to Rgba 12 bit
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGB image layout
/// * `range`: see [YuvIntensityRange]
/// * `matrix`: see [YuvStandardMatrix]
///
pub(super) fn yuv444_to_rgba12(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
) -> Result<(), ImageError> {
    yuv444_to_rgba16_impl(image, rgba, range, matrix, 12)
}

fn yuv444_to_rgba16_impl(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
    matrix: YuvStandardMatrix,
    bit_depth: u32,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgba, image.height)? {
        return Ok(());
    }
    let params = YcbcrParams::new(range, matrix, bit_depth);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { yuv444_rgba16_rows_avx2(&image, rgba, params) };
        return Ok(());
    }

    yuv444_rgba16_rows(&image, rgba, params);
    Ok(())
}

#[inline(always)]
fn yuv444_rgba16_rows(image: &YuvPlanarImage<u16>, rgba: &mut [u16], p: YcbcrParams) {
    let max_u16 = p.max_value as u16;
    let rgb_stride = image.width * 4;
    for (((y_src, u_src), v_src), rgb) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgba.chunks_exact_mut(rgb_stride))
    {
        let row_w = image
            .width
            .min(y_src.len())
            .min(u_src.len())
            .min(v_src.len());
        for (((&y_s, &u_s), &v_s), dst) in y_src[..row_w]
            .iter()
            .zip(&u_src[..row_w])
            .zip(&v_src[..row_w])
            .zip(rgb[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            let ys = (y_s as i32 - p.bias_y) * p.y_coef + YCBCR_ROUNDING;
            let cb = u_s as i32 - p.bias_uv;
            let cr = v_s as i32 - p.bias_uv;
            *dst = [
                ((ys + p.cr_coef * cr) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
                ((ys - (p.g1 * cr + p.g2 * cb)) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
                ((ys + p.cb_coef * cb) >> YCBCR_PRECISION).clamp(0, p.max_value) as u16,
                max_u16,
            ];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn yuv444_rgba16_rows_avx2(image: &YuvPlanarImage<u16>, rgba: &mut [u16], p: YcbcrParams) {
    yuv444_rgba16_rows(image, rgba, p);
}

/// Converts Gbr 8 bit planar format to Rgba 8 bit-depth
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgb`: RGB image layout
/// * `range`: see [YuvIntensityRange]
///
pub(crate) fn gbr_to_rgba8(
    image: YuvPlanarImage<u8>,
    rgb: &mut [u8],
    range: YuvIntensityRange,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgb, image.height)? {
        return Ok(());
    }

    match range {
        YuvIntensityRange::Tv => {
            // All channels on identity should use Y range
            let chroma_range = range.get_yuv_range(8);
            let y_coef =
                ((255.0f32 / chroma_range.range_y as f32) * (1 << LINEAR_PRECISION) as f32) as i32;
            let y_bias = chroma_range.bias_y as i32;

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
                unsafe { gbr_tv_rgba8_rows_avx2(&image, rgb, y_bias, y_coef) };
                return Ok(());
            }

            gbr_tv_rgba8_rows(&image, rgb, y_bias, y_coef);
        }
        YuvIntensityRange::Pc => {
            let rgb_stride = image.width * 4;
            for (((y_src, u_src), v_src), rgb_row) in image
                .y_plane
                .chunks_exact(image.y_stride)
                .zip(image.u_plane.chunks_exact(image.u_stride))
                .zip(image.v_plane.chunks_exact(image.v_stride))
                .zip(rgb.chunks_exact_mut(rgb_stride))
            {
                let row_w = image
                    .width
                    .min(y_src.len())
                    .min(u_src.len())
                    .min(v_src.len());
                for (((&g, &b), &r), dst) in y_src[..row_w]
                    .iter()
                    .zip(&u_src[..row_w])
                    .zip(&v_src[..row_w])
                    .zip(rgb_row[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
                {
                    *dst = pack_rgba8(r as u32, g as u32, b as u32);
                }
            }
        }
    }

    Ok(())
}

#[inline(always)]
fn gbr_tv_rgba8_rows(image: &YuvPlanarImage<u8>, rgb: &mut [u8], y_bias: i32, y_coef: i32) {
    let rgb_stride = image.width * 4;
    for (((y_src, u_src), v_src), rgb_row) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgb.chunks_exact_mut(rgb_stride))
    {
        let row_w = image
            .width
            .min(y_src.len())
            .min(u_src.len())
            .min(v_src.len());
        for (((&g, &b), &r), dst) in y_src[..row_w]
            .iter()
            .zip(&u_src[..row_w])
            .zip(&v_src[..row_w])
            .zip(rgb_row[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            let rv = (((r as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                .clamp(0, 255) as u32;
            let gv = (((g as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                .clamp(0, 255) as u32;
            let bv = (((b as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                .clamp(0, 255) as u32;
            *dst = pack_rgba8(rv, gv, bv);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn gbr_tv_rgba8_rows_avx2(image: &YuvPlanarImage<u8>, rgb: &mut [u8], y_bias: i32, y_coef: i32) {
    gbr_tv_rgba8_rows(image, rgb, y_bias, y_coef);
}

/// Converts Gbr 10 bit planar format to Rgba 10 bit-depth
///
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGBx image layout
/// * `range`: see [YuvIntensityRange]
///
pub(crate) fn gbr_to_rgba10(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
) -> Result<(), ImageError> {
    gbr_to_rgba16_impl(image, rgba, range, 10)
}

/// Converts Gbr 12 bit planar format to Rgba 12 bit-depth
///
/// # Arguments
///
/// * `image`: see [YuvPlanarImage]
/// * `rgba`: RGBx image layout
/// * `range`: see [YuvIntensityRange]
///
pub(crate) fn gbr_to_rgba12(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    range: YuvIntensityRange,
) -> Result<(), ImageError> {
    gbr_to_rgba16_impl(image, rgba, range, 12)
}

fn gbr_to_rgba16_impl(
    image: YuvPlanarImage<u16>,
    rgba: &mut [u16],
    yuv_range: YuvIntensityRange,
    bit_depth: u32,
) -> Result<(), ImageError> {
    if !check_three_plane_rgba_preconditions(&image, rgba, image.height)? {
        return Ok(());
    }

    let max_value: i32 = (1 << bit_depth) - 1;
    let max_u16 = max_value as u16;

    match yuv_range {
        YuvIntensityRange::Tv => {
            // All channels on identity should use Y range
            let range = yuv_range.get_yuv_range(bit_depth);
            let y_coef =
                ((max_value as f32 / range.range_y as f32) * (1 << LINEAR_PRECISION) as f32) as i32;
            let y_bias = range.bias_y as i32;

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
                unsafe { gbr_tv_rgba16_rows_avx2(&image, rgba, y_bias, y_coef, max_value) };
                return Ok(());
            }

            gbr_tv_rgba16_rows(&image, rgba, y_bias, y_coef, max_value);
        }
        YuvIntensityRange::Pc => {
            let rgb_stride = image.width * 4;
            for (((y_src, u_src), v_src), rgb_row) in image
                .y_plane
                .chunks_exact(image.y_stride)
                .zip(image.u_plane.chunks_exact(image.u_stride))
                .zip(image.v_plane.chunks_exact(image.v_stride))
                .zip(rgba.chunks_exact_mut(rgb_stride))
            {
                let row_w = image
                    .width
                    .min(y_src.len())
                    .min(u_src.len())
                    .min(v_src.len());
                for (((&g, &b), &r), dst) in y_src[..row_w]
                    .iter()
                    .zip(&u_src[..row_w])
                    .zip(&v_src[..row_w])
                    .zip(rgb_row[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
                {
                    *dst = [r, g, b, max_u16];
                }
            }
        }
    }

    Ok(())
}

#[inline(always)]
fn gbr_tv_rgba16_rows(
    image: &YuvPlanarImage<u16>,
    rgba: &mut [u16],
    y_bias: i32,
    y_coef: i32,
    max_value: i32,
) {
    let max_u16 = max_value as u16;
    let rgb_stride = image.width * 4;
    for (((y_src, u_src), v_src), rgb_row) in image
        .y_plane
        .chunks_exact(image.y_stride)
        .zip(image.u_plane.chunks_exact(image.u_stride))
        .zip(image.v_plane.chunks_exact(image.v_stride))
        .zip(rgba.chunks_exact_mut(rgb_stride))
    {
        let row_w = image
            .width
            .min(y_src.len())
            .min(u_src.len())
            .min(v_src.len());
        for (((&g, &b), &r), dst) in y_src[..row_w]
            .iter()
            .zip(&u_src[..row_w])
            .zip(&v_src[..row_w])
            .zip(rgb_row[..row_w * 4].as_chunks_mut::<4>().0.iter_mut())
        {
            *dst = [
                (((r as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                    .clamp(0, max_value) as u16,
                (((g as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                    .clamp(0, max_value) as u16,
                (((b as i32 - y_bias) * y_coef + LINEAR_ROUNDING) >> LINEAR_PRECISION)
                    .clamp(0, max_value) as u16,
                max_u16,
            ];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn gbr_tv_rgba16_rows_avx2(
    image: &YuvPlanarImage<u16>,
    rgba: &mut [u16],
    y_bias: i32,
    y_coef: i32,
    max_value: i32,
) {
    gbr_tv_rgba16_rows(image, rgba, y_bias, y_coef, max_value);
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATRICES: [YuvStandardMatrix; 5] = [
        YuvStandardMatrix::Bt601,
        YuvStandardMatrix::Bt709,
        YuvStandardMatrix::Bt2020,
        YuvStandardMatrix::Smpte240,
        YuvStandardMatrix::Bt470_6,
    ];
    const RANGES: [YuvIntensityRange; 2] = [YuvIntensityRange::Tv, YuvIntensityRange::Pc];

    fn qrshr_i64(val: i64, precision: i32, bit_depth: u32) -> i64 {
        let rounding = 1i64 << (precision - 1);
        let max_val = (1i64 << bit_depth) - 1;
        ((val + rounding) >> precision).clamp(0, max_val)
    }

    fn ref_ycbcr_px(y: i64, u: i64, v: i64, p: YcbcrParams, bit_depth: u32) -> [i64; 4] {
        let ys = (y - p.bias_y as i64) * p.y_coef as i64;
        let cb = u - p.bias_uv as i64;
        let cr = v - p.bias_uv as i64;
        [
            qrshr_i64(ys + p.cr_coef as i64 * cr, YCBCR_PRECISION, bit_depth),
            qrshr_i64(
                ys - p.g1 as i64 * cr - p.g2 as i64 * cb,
                YCBCR_PRECISION,
                bit_depth,
            ),
            qrshr_i64(ys + p.cb_coef as i64 * cb, YCBCR_PRECISION, bit_depth),
            (1i64 << bit_depth) - 1,
        ]
    }

    fn ref_ycbcr_image<V: Copy + AsPrimitive<i64>>(
        img: &YuvPlanarImage<V>,
        h_shift: usize,
        v_shift: usize,
        p: YcbcrParams,
        bit_depth: u32,
    ) -> Vec<i64> {
        let mut out = vec![0i64; img.width * img.height * 4];
        for r in 0..img.height {
            for c in 0..img.width {
                let px = ref_ycbcr_px(
                    img.y_plane[r * img.y_stride + c].as_(),
                    img.u_plane[(r >> v_shift) * img.u_stride + (c >> h_shift)].as_(),
                    img.v_plane[(r >> v_shift) * img.v_stride + (c >> h_shift)].as_(),
                    p,
                    bit_depth,
                );
                let o = (r * img.width + c) * 4;
                out[o..o + 4].copy_from_slice(&px);
            }
        }
        out
    }

    fn make_plane_u8(stride: usize, width: usize, height: usize, seed: u32) -> Vec<u8> {
        let extremes: [u8; 12] = [0, 1, 15, 16, 17, 127, 128, 129, 235, 240, 254, 255];
        let mut x = seed;
        let mut buf = vec![0xA5u8; stride * height];
        for r in 0..height {
            for c in 0..width {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let idx = r * width + c;
                buf[r * stride + c] = if idx < extremes.len() {
                    extremes[idx]
                } else {
                    (x >> 24) as u8
                };
            }
        }
        buf
    }

    fn make_plane_u16(
        stride: usize,
        width: usize,
        height: usize,
        mask: u16,
        seed: u32,
    ) -> Vec<u16> {
        let extremes: [u16; 12] = [
            0,
            1,
            63,
            64,
            255,
            256,
            512,
            1023,
            2048,
            4095,
            32768,
            u16::MAX,
        ];
        let mut x = seed;
        let mut buf = vec![0x5AA5u16; stride * height];
        for r in 0..height {
            for c in 0..width {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let idx = r * width + c;
                buf[r * stride + c] = if idx < extremes.len() {
                    extremes[idx]
                } else {
                    ((x >> 16) as u16) & mask
                };
            }
        }
        buf
    }

    #[test]
    fn yuv_u8_matches_i64_reference_all_matrices_dims_and_paths() {
        let dims: [(usize, usize); 13] = [
            (1, 1),
            (2, 2),
            (3, 3),
            (7, 5),
            (8, 2),
            (9, 3),
            (15, 2),
            (16, 4),
            (17, 5),
            (31, 3),
            (32, 2),
            (33, 5),
            (65, 3),
        ];

        for &(w, h) in &dims {
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let (ys, uvs_h, uvs_f) = (w + 7, cw + 5, w + 9);
            let y = make_plane_u8(ys, w, h, 0x1111_1111 ^ w as u32);
            let u420 = make_plane_u8(uvs_h, cw, ch, 0x2222_2222 ^ h as u32);
            let v420 = make_plane_u8(uvs_h, cw, ch, 0x3333_3333 ^ w as u32);
            let u422 = make_plane_u8(uvs_h, cw, h, 0x4444_4444 ^ h as u32);
            let v422 = make_plane_u8(uvs_h, cw, h, 0x5555_5555 ^ w as u32);
            let u444 = make_plane_u8(uvs_f, w, h, 0x6666_6666 ^ h as u32);
            let v444 = make_plane_u8(uvs_f, w, h, 0x7777_7777 ^ w as u32);

            for &range in &RANGES {
                for &matrix in &MATRICES {
                    let p = YcbcrParams::new(range, matrix, 8);
                    let mut got = vec![0u8; w * h * 4];
                    let mut port = vec![0u8; w * h * 4];

                    let img420 = YuvPlanarImage {
                        y_plane: &y,
                        y_stride: ys,
                        u_plane: &u420,
                        u_stride: uvs_h,
                        v_plane: &v420,
                        v_stride: uvs_h,
                        width: w,
                        height: h,
                    };
                    let expected: Vec<u8> = ref_ycbcr_image(&img420, 1, 1, p, 8)
                        .into_iter()
                        .map(|v| v as u8)
                        .collect();
                    yuv420_to_rgba8(YuvPlanarImage { ..img420 }, &mut got, range, matrix).unwrap();
                    yuv420_rgba8_rows(&img420, &mut port, p);
                    assert_eq!(got, expected, "420 u8 {w}x{h} {range:?} {matrix:?}");
                    assert_eq!(
                        port, expected,
                        "420 u8 portable {w}x{h} {range:?} {matrix:?}"
                    );

                    let img422 = YuvPlanarImage {
                        y_plane: &y,
                        y_stride: ys,
                        u_plane: &u422,
                        u_stride: uvs_h,
                        v_plane: &v422,
                        v_stride: uvs_h,
                        width: w,
                        height: h,
                    };
                    let expected: Vec<u8> = ref_ycbcr_image(&img422, 1, 0, p, 8)
                        .into_iter()
                        .map(|v| v as u8)
                        .collect();
                    yuv422_to_rgba8(YuvPlanarImage { ..img422 }, &mut got, range, matrix).unwrap();
                    yuv422_rgba8_rows(&img422, &mut port, p);
                    assert_eq!(got, expected, "422 u8 {w}x{h} {range:?} {matrix:?}");
                    assert_eq!(
                        port, expected,
                        "422 u8 portable {w}x{h} {range:?} {matrix:?}"
                    );

                    let img444 = YuvPlanarImage {
                        y_plane: &y,
                        y_stride: ys,
                        u_plane: &u444,
                        u_stride: uvs_f,
                        v_plane: &v444,
                        v_stride: uvs_f,
                        width: w,
                        height: h,
                    };
                    let expected: Vec<u8> = ref_ycbcr_image(&img444, 0, 0, p, 8)
                        .into_iter()
                        .map(|v| v as u8)
                        .collect();
                    yuv444_to_rgba8(YuvPlanarImage { ..img444 }, &mut got, range, matrix).unwrap();
                    yuv444_rgba8_rows(&img444, &mut port, p);
                    assert_eq!(got, expected, "444 u8 {w}x{h} {range:?} {matrix:?}");
                    assert_eq!(
                        port, expected,
                        "444 u8 portable {w}x{h} {range:?} {matrix:?}"
                    );
                }

                // 4:0:0 and GBR
                let cr = range.get_yuv_range(8);
                let y_coef =
                    ((255.0f32 / cr.range_y as f32) * (1 << LINEAR_PRECISION) as f32) as i32;
                let y_bias = cr.bias_y as i64;
                let map_ch = |v: u8| match range {
                    YuvIntensityRange::Pc => v,
                    YuvIntensityRange::Tv => {
                        qrshr_i64((v as i64 - y_bias) * y_coef as i64, LINEAR_PRECISION, 8) as u8
                    }
                };
                let mut exp400 = vec![0u8; w * h * 4];
                let mut exp_gbr = vec![0u8; w * h * 4];
                for r in 0..h {
                    for c in 0..w {
                        let o = (r * w + c) * 4;
                        let (yv, uv, vv) = (
                            map_ch(y[r * ys + c]),
                            map_ch(u444[r * uvs_f + c]),
                            map_ch(v444[r * uvs_f + c]),
                        );
                        exp400[o..o + 4].copy_from_slice(&[yv, yv, yv, 255]);
                        exp_gbr[o..o + 4].copy_from_slice(&[vv, yv, uv, 255]);
                    }
                }
                let mut got = vec![0u8; w * h * 4];
                let mut port = vec![0u8; w * h * 4];
                let img400 = YuvPlanarImage {
                    y_plane: &y,
                    y_stride: ys,
                    u_plane: &[],
                    u_stride: 0,
                    v_plane: &[],
                    v_stride: 0,
                    width: w,
                    height: h,
                };
                yuv400_to_rgba8(
                    YuvPlanarImage { ..img400 },
                    &mut got,
                    range,
                    YuvStandardMatrix::Bt709,
                )
                .unwrap();
                assert_eq!(got, exp400, "400 u8 {w}x{h} {range:?}");
                if range == YuvIntensityRange::Tv {
                    yuv400_tv_rgba8_rows(&img400, &mut port, y_bias as i32, y_coef);
                    assert_eq!(port, exp400, "400 u8 portable");
                }
                let img_gbr = YuvPlanarImage {
                    y_plane: &y,
                    y_stride: ys,
                    u_plane: &u444,
                    u_stride: uvs_f,
                    v_plane: &v444,
                    v_stride: uvs_f,
                    width: w,
                    height: h,
                };
                gbr_to_rgba8(YuvPlanarImage { ..img_gbr }, &mut got, range).unwrap();
                assert_eq!(got, exp_gbr, "gbr u8 {w}x{h} {range:?}");
                if range == YuvIntensityRange::Tv {
                    gbr_tv_rgba8_rows(&img_gbr, &mut port, y_bias as i32, y_coef);
                    assert_eq!(port, exp_gbr, "gbr u8 portable");
                }
            }
        }
    }

    #[test]
    fn yuv_u16_10_and_12_match_i64_reference_all_matrices_dims_and_paths() {
        let dims: [(usize, usize); 6] = [(1, 1), (3, 3), (15, 2), (16, 4), (17, 5), (33, 3)];
        for &(bit_depth, mask) in &[(10u32, 0x3FFu16), (12u32, 0xFFFu16)] {
            let max_i32 = (1i32 << bit_depth) - 1;
            let max_u16 = max_i32 as u16;
            for &(w, h) in &dims {
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                let (ys, uvs_h, uvs_f) = (w + 5, cw + 3, w + 7);
                let y = make_plane_u16(ys, w, h, mask, 0x1010 ^ w as u32);
                let u420 = make_plane_u16(uvs_h, cw, ch, mask, 0x2020 ^ h as u32);
                let v420 = make_plane_u16(uvs_h, cw, ch, mask, 0x3030 ^ w as u32);
                let u422 = make_plane_u16(uvs_h, cw, h, mask, 0x4040 ^ h as u32);
                let v422 = make_plane_u16(uvs_h, cw, h, mask, 0x5050 ^ w as u32);
                let u444 = make_plane_u16(uvs_f, w, h, mask, 0x6060 ^ h as u32);
                let v444 = make_plane_u16(uvs_f, w, h, mask, 0x7070 ^ w as u32);

                for &range in &RANGES {
                    for &matrix in &MATRICES {
                        let p = YcbcrParams::new(range, matrix, bit_depth);
                        let mut got = vec![0u16; w * h * 4];
                        let mut port = vec![0u16; w * h * 4];

                        let img420 = YuvPlanarImage {
                            y_plane: &y,
                            y_stride: ys,
                            u_plane: &u420,
                            u_stride: uvs_h,
                            v_plane: &v420,
                            v_stride: uvs_h,
                            width: w,
                            height: h,
                        };
                        let expected: Vec<u16> = ref_ycbcr_image(&img420, 1, 1, p, bit_depth)
                            .into_iter()
                            .map(|v| v as u16)
                            .collect();
                        if bit_depth == 10 {
                            yuv420_to_rgba10(YuvPlanarImage { ..img420 }, &mut got, range, matrix)
                                .unwrap();
                        } else {
                            yuv420_to_rgba12(YuvPlanarImage { ..img420 }, &mut got, range, matrix)
                                .unwrap();
                        }
                        yuv420_rgba16_rows(&img420, &mut port, p);
                        assert_eq!(
                            got, expected,
                            "420 {bit_depth}b {w}x{h} {range:?} {matrix:?}"
                        );
                        assert_eq!(port, expected, "420 {bit_depth}b portable");

                        let img422 = YuvPlanarImage {
                            y_plane: &y,
                            y_stride: ys,
                            u_plane: &u422,
                            u_stride: uvs_h,
                            v_plane: &v422,
                            v_stride: uvs_h,
                            width: w,
                            height: h,
                        };
                        let expected: Vec<u16> = ref_ycbcr_image(&img422, 1, 0, p, bit_depth)
                            .into_iter()
                            .map(|v| v as u16)
                            .collect();
                        if bit_depth == 10 {
                            yuv422_to_rgba10(YuvPlanarImage { ..img422 }, &mut got, range, matrix)
                                .unwrap();
                        } else {
                            yuv422_to_rgba12(YuvPlanarImage { ..img422 }, &mut got, range, matrix)
                                .unwrap();
                        }
                        yuv422_rgba16_rows(&img422, &mut port, p);
                        assert_eq!(
                            got, expected,
                            "422 {bit_depth}b {w}x{h} {range:?} {matrix:?}"
                        );
                        assert_eq!(port, expected, "422 {bit_depth}b portable");

                        let img444 = YuvPlanarImage {
                            y_plane: &y,
                            y_stride: ys,
                            u_plane: &u444,
                            u_stride: uvs_f,
                            v_plane: &v444,
                            v_stride: uvs_f,
                            width: w,
                            height: h,
                        };
                        let expected: Vec<u16> = ref_ycbcr_image(&img444, 0, 0, p, bit_depth)
                            .into_iter()
                            .map(|v| v as u16)
                            .collect();
                        if bit_depth == 10 {
                            yuv444_to_rgba10(YuvPlanarImage { ..img444 }, &mut got, range, matrix)
                                .unwrap();
                        } else {
                            yuv444_to_rgba12(YuvPlanarImage { ..img444 }, &mut got, range, matrix)
                                .unwrap();
                        }
                        yuv444_rgba16_rows(&img444, &mut port, p);
                        assert_eq!(
                            got, expected,
                            "444 {bit_depth}b {w}x{h} {range:?} {matrix:?}"
                        );
                        assert_eq!(port, expected, "444 {bit_depth}b portable");
                    }

                    let cr = range.get_yuv_range(bit_depth);
                    let y_coef = ((max_i32 as f32 / cr.range_y as f32)
                        * (1 << LINEAR_PRECISION) as f32) as i32;
                    let y_bias = cr.bias_y as i64;
                    let map_ch = |v: u16| match range {
                        YuvIntensityRange::Pc => v,
                        YuvIntensityRange::Tv => qrshr_i64(
                            (v as i64 - y_bias) * y_coef as i64,
                            LINEAR_PRECISION,
                            bit_depth,
                        ) as u16,
                    };
                    let mut exp400 = vec![0u16; w * h * 4];
                    let mut exp_gbr = vec![0u16; w * h * 4];
                    for r in 0..h {
                        for c in 0..w {
                            let o = (r * w + c) * 4;
                            let (yv, uv, vv) = (
                                map_ch(y[r * ys + c]),
                                map_ch(u444[r * uvs_f + c]),
                                map_ch(v444[r * uvs_f + c]),
                            );
                            exp400[o..o + 4].copy_from_slice(&[yv, yv, yv, max_u16]);
                            exp_gbr[o..o + 4].copy_from_slice(&[vv, yv, uv, max_u16]);
                        }
                    }
                    let mut got = vec![0u16; w * h * 4];
                    let mut port = vec![0u16; w * h * 4];
                    let img400 = YuvPlanarImage {
                        y_plane: &y,
                        y_stride: ys,
                        u_plane: &[],
                        u_stride: 0,
                        v_plane: &[],
                        v_stride: 0,
                        width: w,
                        height: h,
                    };
                    if bit_depth == 10 {
                        yuv400_to_rgba10(
                            YuvPlanarImage { ..img400 },
                            &mut got,
                            range,
                            YuvStandardMatrix::Bt709,
                        )
                        .unwrap();
                    } else {
                        yuv400_to_rgba12(
                            YuvPlanarImage { ..img400 },
                            &mut got,
                            range,
                            YuvStandardMatrix::Bt709,
                        )
                        .unwrap();
                    }
                    assert_eq!(got, exp400, "400 {bit_depth}b {w}x{h} {range:?}");
                    if range == YuvIntensityRange::Tv {
                        yuv400_tv_rgba16_rows(&img400, &mut port, y_bias as i32, y_coef, max_i32);
                        assert_eq!(port, exp400, "400 {bit_depth}b portable");
                    }
                    let img_gbr = YuvPlanarImage {
                        y_plane: &y,
                        y_stride: ys,
                        u_plane: &u444,
                        u_stride: uvs_f,
                        v_plane: &v444,
                        v_stride: uvs_f,
                        width: w,
                        height: h,
                    };
                    if bit_depth == 10 {
                        gbr_to_rgba10(YuvPlanarImage { ..img_gbr }, &mut got, range).unwrap();
                    } else {
                        gbr_to_rgba12(YuvPlanarImage { ..img_gbr }, &mut got, range).unwrap();
                    }
                    assert_eq!(got, exp_gbr, "gbr {bit_depth}b {w}x{h} {range:?}");
                    if range == YuvIntensityRange::Tv {
                        gbr_tv_rgba16_rows(&img_gbr, &mut port, y_bias as i32, y_coef, max_i32);
                        assert_eq!(port, exp_gbr, "gbr {bit_depth}b portable");
                    }
                }
            }
        }
    }

    #[test]
    fn yuv_preconditions_reject_mismatched_buffers() {
        let img = YuvPlanarImage {
            y_plane: &[0u8; 4],
            y_stride: 4,
            u_plane: &[0u8; 2],
            u_stride: 2,
            v_plane: &[0u8; 2],
            v_stride: 2,
            width: 4,
            height: 2,
        };
        let mut out = vec![0u8; 4 * 2 * 4];
        assert!(yuv420_to_rgba8(
            img,
            &mut out,
            YuvIntensityRange::Tv,
            YuvStandardMatrix::Bt709
        )
        .is_err());

        let img_ok = YuvPlanarImage {
            y_plane: &[0u8; 8],
            y_stride: 4,
            u_plane: &[0u8; 2],
            u_stride: 2,
            v_plane: &[0u8; 2],
            v_stride: 2,
            width: 4,
            height: 2,
        };
        let mut short_out = vec![0u8; 4];
        assert!(yuv420_to_rgba8(
            img_ok,
            &mut short_out,
            YuvIntensityRange::Tv,
            YuvStandardMatrix::Bt709
        )
        .is_err());
    }
}

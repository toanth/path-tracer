use crate::common::{Float, Interval, IntervalTrait, lerp};
use crate::rand::RandEngine;
use derive_more::{Add, AddAssign};
use image::EncodableLayout;
use nalgebra::{Matrix3, SVector, Vector3};
use rand::RngExt;
use std::fmt::{Display, Formatter};
use std::hash::Hash;
use std::ops::{Deref, Div, DivAssign, Mul, MulAssign};
use std::range::RangeInclusive;
use std::sync::LazyLock;

pub type WaveLenCnt = f32;
/// A color consists of 3 floats: R, G, B
pub type RGBColImpl = Vector3<WaveLenCnt>;

pub type SpectrumImpl<const N: usize> = SVector<WaveLenCnt, N>;

pub type Wavelength = Float;

#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct XYZColor(Vector3<WaveLenCnt>);

pub const LAMBDA_RANGE: RangeInclusive<Wavelength> = RangeInclusive {
    start: 400.,
    last: 700.,
};

const NUM_SAMPLES: usize = 3;

pub type Spectrum = SpectrumWith<NUM_SAMPLES>;

// TODO: Support spectral rendering?
#[derive(Debug, Copy, Clone, PartialEq, Add, AddAssign)]
pub struct SpectrumWith<const SAMPLES: usize>(pub SpectrumImpl<SAMPLES>);

impl<const N: usize> Hash for SpectrumWith<N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.as_slice().as_bytes().hash(state);
    }
}

impl<const N: usize> SpectrumWith<N> {
    pub fn repeat(x: WaveLenCnt) -> Self {
        Self(SpectrumImpl::repeat(x))
    }
    pub fn black() -> Self {
        Self::repeat(0.)
    }

    pub fn white() -> Self {
        Self::repeat(1.)
    }

    pub fn luminance(&self) -> Float {
        self.to_xzy().luminance()
    }

    pub fn from_rgb(r: WaveLenCnt, g: WaveLenCnt, b: WaveLenCnt) -> Self {
        assert_eq!(N, 3, "TODO: Implement actual conversion");
        Self(SpectrumImpl::from_column_slice(&[r, g, b]))
    }

    pub fn from_rgb_float(r: Float, g: Float, b: Float) -> Self {
        Self::from_rgb(r as WaveLenCnt, g as WaveLenCnt, b as WaveLenCnt)
    }

    pub fn from_rgb_arr([r, g, b]: [WaveLenCnt; 3]) -> Self {
        Self::from_rgb(r, g, b)
    }

    pub fn from_underlying(underlying: SpectrumImpl<N>) -> Self {
        Self(underlying)
    }

    pub fn new_from_samples(samples: &[WaveLenCnt], wavelengths: &[Wavelength]) -> Self {
        assert_eq!(samples.len(), wavelengths.len());
        assert!(!wavelengths.is_empty());
        assert!(wavelengths.is_sorted());
        let mut res = Self::black();
        for i in 0..N {
            let start = lerp(
                LAMBDA_RANGE.start as Float,
                LAMBDA_RANGE.last as Float,
                i as Float / N as Float,
            );
            let last = lerp(
                LAMBDA_RANGE.start as Float,
                LAMBDA_RANGE.last as Float,
                (i + 1) as Float / N as Float,
            );
            res.0[i] = average_samples(samples, wavelengths, Interval { start, last });
        }
        res
    }

    pub fn rand(rng: &mut RandEngine) -> Self {
        Self::from_rgb(rng.random(), rng.random(), rng.random())
    }

    pub fn has(&self, condition: impl Fn(WaveLenCnt) -> bool) -> bool {
        self.0.iter().copied().any(condition)
    }

    pub fn has_nan(&self) -> bool {
        self.has(WaveLenCnt::is_nan)
    }

    pub fn has_inf(&self) -> bool {
        self.has(WaveLenCnt::is_infinite)
    }

    pub fn has_negative(&self) -> bool {
        self.has(|c| c < -1e-5)
    }

    pub fn is_ok(&self) -> bool {
        !self.has_nan() && !self.has_negative() && !self.has_inf()
    }

    pub fn is_black(&self) -> bool {
        !self.has(|c| c != 0.)
    }

    pub fn lerp(&self, other: &Self, t: WaveLenCnt) -> Self {
        Self(self.0.lerp(&other.0, t))
    }

    pub fn clamp(mut self, min: WaveLenCnt, max: WaveLenCnt) -> Self {
        self.0.iter_mut().for_each(|x| *x = x.clamp(min, max));
        self
    }

    pub fn dbg_assert_ok(&self) {
        debug_assert!(self.is_ok(), "{self}")
    }

    // TODO: Probably incorrect; test
    pub fn to_xzy(&self) -> XYZColor {
        let cie = CIE_XYZ.deref();
        let mut res = XYZColor(Vector3::default());
        for (i, &val) in self.0.iter().enumerate() {
            res.0 += cie[i].0 * val;
        }
        let scale = LAMBDA_RANGE.size() * (CIE_Y_INTEGRAL * N as Float);
        res.0 *= scale as WaveLenCnt;
        res
    }

    pub fn to_rgb(&self) -> RGBCol {
        if N == 3 {
            RGBCol(RGBColImpl::from_column_slice(self.0.as_slice()))
        } else {
            self.to_xzy().to_rgb()
        }
    }
}

fn average_samples(
    samples: &[WaveLenCnt],
    wavelengths: &[Wavelength],
    lambdas: Interval,
) -> WaveLenCnt {
    if lambdas.start >= *wavelengths.last().unwrap() {
        return *samples.last().unwrap();
    } else if lambdas.last <= *wavelengths.first().unwrap() {
        return *samples.first().unwrap();
    } else if wavelengths.len() == 1 {
        return samples[0];
    };
    let mut sum = 0.;
    if lambdas.start < wavelengths[0] {
        sum += samples[0] as Float * (wavelengths[0] - lambdas.start);
    }
    if lambdas.last > *wavelengths.last().unwrap() {
        sum += *samples.last().unwrap() as Float * (lambdas.last - *wavelengths.last().unwrap());
    }
    let mut i = 0;
    while lambdas.start > wavelengths[i + 1] {
        i += 1;
    }
    let interp = |w: Float, i: usize| {
        lerp(
            samples[i] as Float,
            samples[i + 1] as Float,
            w - wavelengths[i] / (wavelengths[i + 1] - wavelengths[i]),
        )
    };
    while i + 1 < samples.len() && lambdas.last >= wavelengths[i] {
        let lambda_seg = Interval {
            start: wavelengths[i].max(lambdas.start),
            last: wavelengths[i].min(lambdas.last),
        };
        sum += 0.5 * (interp(lambda_seg.start, i) + interp(lambda_seg.last, i)) * lambda_seg.size();
        i += 1;
    }
    sum as WaveLenCnt
}

fn cie_xyz_approx(lambda: Wavelength) -> XYZColor {
    // see <https://en.wikipedia.org/wiki/CIE_1931_color_space#Analytical_approximation>
    fn g(x: WaveLenCnt, mu: WaveLenCnt, tau1: WaveLenCnt, tau2: WaveLenCnt) -> WaveLenCnt {
        if x < mu {
            (-tau1 * tau1 * (x - mu) * (x - mu) / 2.).exp()
        } else {
            (-tau2 * tau2 * (x - mu) * (x - mu) / 2.).exp()
        }
    }
    let lambda = lambda as WaveLenCnt;
    let x = 1.056 * g(lambda, 599.8, 0.0264, 0.0323) + 0.362 * g(lambda, 442., 0.0624, 0.0374)
        - 0.065 * g(lambda, 501.1, 0.049, 0.0382);
    let y = 0.821 * g(lambda, 568.8, 0.0213, 0.0247) + 0.286 * g(lambda, 530.9, 0.0613, 0.0322);
    let z = 1.217 * g(lambda, 437., 0.0845, 0.0278) + 0.681 * g(lambda, 459., 0.0385, 0.0725);
    XYZColor(Vector3::new(x, y, z))
}

const CIE_Y_INTEGRAL: Float = 106.856895;

static CIE_XYZ: LazyLock<SVector<XYZColor, NUM_SAMPLES>> = LazyLock::new(|| {
    let mut res: SVector<XYZColor, NUM_SAMPLES> = SVector::default();
    for i in 0..NUM_SAMPLES {
        let lambda = lerp(
            LAMBDA_RANGE.start,
            LAMBDA_RANGE.last,
            i as Float / NUM_SAMPLES as Float,
        );
        res[i] = cie_xyz_approx(lambda);
    }
    res
});

impl XYZColor {
    pub fn to_rgb(&self) -> RGBCol {
        #[rustfmt::skip]
        let matrix = Matrix3::new(
            3.240479, -1.537150, -0.498535,
            -0.969256, 1.875991, 0.041556,
            0.055648, - 0.204043, 1.057311,
        );
        RGBCol(matrix * self.0)
    }

    pub fn luminance(&self) -> Float {
        self.0.y as Float
    }
}

impl RGBCol {
    pub fn to_xyz(&self) -> XYZColor {
        #[rustfmt::skip]
        let matrix = Matrix3::new(
            0.412453, 0.357580, 0.180423,
            0.212671, 0.715160, 0.072169,
            0.019334, 0.119193, 0.950227,
        );
        XYZColor(matrix * self.0)
    }

    pub fn luminance(&self) -> Float {
        self.to_xyz().luminance()
    }

    pub fn r_f(&self) -> WaveLenCnt {
        self.x
    }

    pub fn g_f(&self) -> WaveLenCnt {
        self.y
    }

    pub fn b_f(&self) -> WaveLenCnt {
        self.z
    }

    fn value_to_byte(count: WaveLenCnt) -> u8 {
        (linear_to_gamma(count).clamp(0., 1.) * 255.) as u8
    }

    pub fn r_byte(&self) -> u8 {
        Self::value_to_byte(self.x)
    }

    pub fn g_byte(&self) -> u8 {
        Self::value_to_byte(self.y)
    }

    pub fn b_byte(&self) -> u8 {
        Self::value_to_byte(self.z)
    }

    pub fn to_u8s(&self) -> [u8; 3] {
        self.data.0[0].map(|v| Self::value_to_byte(v))
    }
}

fn linear_to_gamma(linear: WaveLenCnt) -> WaveLenCnt {
    if linear > 0. { linear.sqrt() } else { 0. }
}

impl<const N: usize> Mul for SpectrumWith<N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self(self.0.component_mul(&rhs.0))
    }
}

impl<const N: usize> Mul<f32> for SpectrumWith<N> {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * (rhs as WaveLenCnt))
    }
}

impl<const N: usize> Mul<f64> for SpectrumWith<N> {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self(self.0 * (rhs as WaveLenCnt))
    }
}

impl<const N: usize, R> MulAssign<R> for SpectrumWith<N>
where
    SpectrumWith<N>: Mul<R, Output = SpectrumWith<N>>,
{
    fn mul_assign(&mut self, rhs: R) {
        *self = *self * rhs;
    }
}

impl<const N: usize> Div<WaveLenCnt> for SpectrumWith<N> {
    type Output = Self;

    fn div(self, rhs: WaveLenCnt) -> Self::Output {
        Self(self.0 / rhs)
    }
}

impl<const N: usize> DivAssign<WaveLenCnt> for SpectrumWith<N> {
    fn div_assign(&mut self, rhs: WaveLenCnt) {
        self.0 /= rhs;
    }
}

impl<const N: usize> Display for SpectrumWith<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpectrumWith[{}]", self.0)
    }
}

#[derive(Debug, Copy, Clone)]
pub struct RGBCol(pub RGBColImpl);

impl Deref for RGBCol {
    type Target = RGBColImpl;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Display for RGBCol {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let [r, g, b] = (self.0 * 255.999).data.0[0].map(|x| x as u8);
        write!(f, "{r} {g} {b}")
    }
}

// TODO: RGB to spectrum

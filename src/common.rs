use crate::spectrum::Spectrum;
use nalgebra::Unit;
use std::range::RangeInclusive;

#[allow(unused)]
pub mod float32 {
    pub type Float = f32;
    pub const PI: Float = std::f32::consts::PI;
    pub const FRAC_1_PI: Float = std::f32::consts::FRAC_1_PI;
    pub const FRAC_PI_2: Float = std::f32::consts::FRAC_PI_2;
    pub const FRAC_PI_4: Float = std::f32::consts::FRAC_PI_4;
    pub const LOG2_E: Float = std::f32::consts::LOG2_E;
}

#[allow(unused)]
pub mod float64 {
    pub type Float = f64;
    pub const PI: Float = std::f64::consts::PI;
    pub const FRAC_1_PI: Float = std::f64::consts::FRAC_1_PI;
    pub const FRAC_PI_2: Float = std::f64::consts::FRAC_PI_2;
    pub const FRAC_PI_4: Float = std::f64::consts::FRAC_PI_4;
    pub const LOG2_E: Float = std::f64::consts::LOG2_E;
}

// #[cfg(not(feature = "float-f64"))]
// pub use float32::*;

// #[cfg(feature = "float-f64")]
pub use float64::*;

pub fn gamma(n: usize) -> Float {
    let n = n as Float;
    n * Float::EPSILON / (1. - n * Float::EPSILON)
}

pub fn difference_of_products(a: Float, b: Float, c: Float, d: Float) -> Float {
    let cd = c * d;
    let res = a.mul_add(b, -cd);
    let error = (-c).mul_add(d, cd);
    res + error
}

pub fn difference_of_products_vec3(a: Float, b: Vec3, c: Float, d: Vec3) -> Vec3 {
    let cd = c * d;
    let res = a * b - cd;
    let error = -c * d + cd;
    res + error
}

pub type Vec2 = nalgebra::Vector2<Float>;
pub type Vec3 = nalgebra::Vector3<Float>;

pub type Res<T> = anyhow::Result<T>;

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Degree(pub Float);

pub type Interval = RangeInclusive<Float>;

pub trait IntervalTrait {
    fn pad_to_min(self, min: Float) -> Self;

    fn expand(self, delta: Float) -> Self;

    fn surrounds(self, x: Float) -> bool;

    fn overlaps(self, other: Self) -> bool;

    fn includes(self, other: Self) -> bool;

    fn bounding(a: Self, b: Self) -> Self;

    fn intersect(a: Self, b: Self) -> Self;

    fn mid(&self) -> Float;

    fn size(&self) -> Float;

    fn rel_t(&self, p: Float) -> Float;
}

impl IntervalTrait for Interval {
    fn pad_to_min(mut self, min: Float) -> Self {
        if self.size() < min {
            self = self.expand(min);
        }
        self
    }

    fn expand(mut self, delta: Float) -> Self {
        let padding = delta / 2.;
        self.start -= padding;
        self.last += padding;
        self
    }

    fn surrounds(self, x: Float) -> bool {
        self.start < x && x < self.last
    }

    fn overlaps(self, other: Self) -> bool {
        let min = self.start.max(other.start);
        let max = self.last.min(other.last);
        min < max
    }

    fn includes(self, other: Self) -> bool {
        self.start <= other.start && self.last >= other.last
    }

    fn bounding(a: Self, b: Self) -> Self {
        let start = a.start.min(b.start);
        let last = a.last.max(b.last);
        Self { start, last }
    }

    fn intersect(a: Self, b: Self) -> Self {
        let start = a.start.max(b.start);
        let last = a.last.min(b.last);
        Self { start, last }
    }

    fn mid(&self) -> Float {
        self.start + (self.last - self.start) / 2.
    }

    fn size(&self) -> Float {
        self.last - self.start
    }

    fn rel_t(&self, p: Float) -> Float {
        (p - self.start) / self.size()
    }
}

pub fn degrees_to_radians(degrees: Float) -> Float {
    degrees * PI / 180.0
}

pub fn lerp(a: Float, b: Float, t: Float) -> Float {
    a + (b - a) * t
}

pub fn lerpi(a: usize, b: usize, t: Float) -> Float {
    lerp(a as Float, b as Float, t)
}

pub fn dir_to_rgb(dir: Unit<Vec3>) -> Spectrum {
    Spectrum::from_rgb_float(dir.x + 1., dir.y + 1., dir.z + 1.) * 0.5
}

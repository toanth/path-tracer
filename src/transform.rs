use crate::common::{Float, Vec2, Vec3};
use crate::geo::{RelDir, WorldVec};
use crate::rand::SquareSample;
use nalgebra::{Matrix4, Rotation3, Scale3, Translation3, Unit};
use std::f64::consts::{FRAC_1_PI, FRAC_PI_2, FRAC_PI_4};

pub fn cos_theta(w: RelDir) -> Float {
    // assert_float_eq!(w.abs(), 1.0, abs <= Float::EPSILON);
    return w.0.z;
}

pub fn square_to_circle(sample: SquareSample) -> Vec2 {
    let sample = sample.0 * 2.0;
    // code from https://psgraphics.blogspot.com/2011/01/improved-code-for-concentric-map.html
    let r: Float;
    let phi: Float;
    if sample.x * sample.x > sample.y * sample.y {
        r = sample.x;
        phi = FRAC_PI_4 * (sample.y / sample.x);
    } else {
        r = sample.y;
        phi = FRAC_PI_2 - FRAC_PI_4 * (sample.x / sample.y);
    }
    Vec2::new(r * phi.cos(), r * phi.sin())
}

pub fn square_to_cos_hemisphere(sample: SquareSample) -> RelDir {
    let p = square_to_circle(sample);
    let z = 1.0 - p.x * p.x - p.y * p.y;
    RelDir(Unit::<Vec3>::new_normalize(Vec3::new(p.x, p.y, z)))
}

pub fn pdf_square_to_cos_hemisphere(w: RelDir) -> Float {
    cos_theta(w) * FRAC_1_PI
}

struct LocalPos(pub Vec3);

pub struct AngleInRad(pub Float);

pub struct Transformation {
    transform: Matrix4<Float>,
    inv_transform: Matrix4<Float>,
}

impl Transformation {
    pub fn translate(v: WorldVec) -> Self {
        let t = Translation3::from(v.0).to_homogeneous();
        let inv_t = Translation3::from(v.0).inverse().to_homogeneous();
        Self {
            transform: t,
            inv_transform: inv_t,
        }
    }

    pub fn scale(v: Vec3) -> Self {
        let t = Scale3::from(v);
        let inv_t = t.try_inverse().unwrap();
        Self {
            transform: t.to_homogeneous(),
            inv_transform: inv_t.to_homogeneous(),
        }
    }

    pub fn scale_constant(alpha: Float) -> Self {
        Self::scale(Vec3::repeat(alpha))
    }

    pub fn rotate(axis: Unit<Vec3>, angle: AngleInRad) -> Self {
        let t = Rotation3::from_axis_angle(&axis, angle.0);
        let inv_t = t.inverse();
        Self {
            transform: t.to_homogeneous(),
            inv_transform: inv_t.to_homogeneous(),
        }
    }

    pub fn apply(&self, v: Vec3) -> Vec3 {
        todo!()
    }

    pub fn apply_inv(&self, v: Vec3) -> Vec3 {
        todo!()
    }
}

impl std::ops::Mul for Transformation {
    type Output = Transformation;

    fn mul(mut self, rhs: Self) -> Self::Output {
        self *= rhs;
        self
    }
}

impl std::ops::MulAssign for Transformation {
    fn mul_assign(&mut self, rhs: Self) {
        self.transform *= rhs.transform;
        self.inv_transform = rhs.inv_transform * self.transform;
    }
}

use crate::camera::BsdfDebugOpts;
use crate::common::{Float, Interval, IntervalTrait, Vec2, Vec3, gamma};
use crate::object::Object;
use crate::rand::RandEngine;
use crate::ray::Ray;
use crate::triangle::TriangleMesh;
use derive_more::Neg;
use nalgebra::{Matrix3, Point3, Unit};
use std::cmp::Ordering;
use std::fmt::Debug;
use std::marker::ConstParamTy;
use std::ops::{Add, Deref, Div, Index, IndexMut, Neg};
use std::range::RangeInclusive;
use std::sync::Arc;

pub type Pos = Point3<Float>;

pub const EMPTY: Interval = RangeInclusive {
    start: Float::INFINITY,
    last: -Float::INFINITY,
};

pub const UNIVERSE: Interval = RangeInclusive {
    start: -Float::INFINITY,
    last: Float::INFINITY,
};

pub const INF_RAY: Interval = RangeInclusive {
    start: 1e-5,
    last: Float::INFINITY,
};

/// Direction in world coordinates
#[derive(Debug, Copy, Clone)]
pub struct WorldVec(pub Vec3);

impl WorldVec {}

impl Deref for WorldVec {
    type Target = Vec3;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Div<Float> for WorldVec {
    type Output = Self;

    fn div(self, rhs: Float) -> Self {
        let inv = 1. / rhs;
        Self(self.0 * inv)
    }
}

/// Direction relative to a surface normal
#[derive(Debug, Copy, Clone)]
pub struct RelVec(pub Vec3);

/// Direction in world coordinates, with L2 norm 1
#[derive(Debug, Copy, Clone, Neg, PartialEq)]
pub struct WorldDir(pub Unit<Vec3>);

impl Deref for WorldDir {
    type Target = Vec3;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl WorldDir {
    pub fn normalize(x: Float, y: Float, z: Float) -> Self {
        Self::from_vec(Vec3::new(x, y, z))
    }

    pub fn from_vec(vec: Vec3) -> Self {
        debug_assert!(!vec.iter().any(|v| v.is_nan()));
        Self(Unit::new_normalize(vec))
    }

    pub fn unchecked(vec: Vec3) -> Self {
        vec.dbg_assert_normalized();
        Self(Unit::new_unchecked(vec))
    }

    pub fn up() -> Self {
        Self(Unit::new_unchecked(Vec3::new(0., 0., 1.)))
    }

    pub fn vec(&self) -> Vec3 {
        self.0.into_inner()
    }

    pub fn cross(&self, rhs: &WorldDir) -> Self {
        // TODO: Might have to make sure to convert to f64
        Self::from_vec(self.0.cross(&rhs.0))
    }
}

/// Direction relative to a surface normal, with L2 norm 1
#[derive(Copy, Clone)]
pub struct RelDir(pub Unit<Vec3>);

impl Deref for RelVec {
    type Target = Vec3;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Normal(pub Unit<Vec3>);

impl Deref for Normal {
    type Target = Vec3;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Neg for Normal {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl Normal {
    pub fn normalize(x: Float, y: Float, z: Float) -> Self {
        Self(Unit::new_normalize(Vec3::new(x, y, z)))
    }

    pub fn from_vec(vec: Vec3) -> Self {
        Normal(Unit::new_normalize(vec))
    }

    pub fn unchecked(vec: Vec3) -> Self {
        Normal(Unit::new_unchecked(vec))
    }

    pub fn face_forward(self, vec: &Vec3) -> Self {
        if self.dot(vec) < 0. { -self } else { self }
    }

    pub fn vec(&self) -> Vec3 {
        self.0.into_inner()
    }
}

/// Texture coordinates
pub type Uv = Vec2;

pub trait NormVecExtensions {
    fn reflect(&self, normal: Normal) -> Self;

    fn refract(self, normal: Normal, refraction_index: Float) -> Self;
}

impl NormVecExtensions for WorldDir {
    fn reflect(&self, normal: Normal) -> Self {
        let v = self.vec() - 2. * normal.dot(&self.vec()) * normal.vec();
        // debug_assert!(v.is_normalized(), "{v} {}", v.norm_squared());
        // Self(Unit::new_unchecked(v))
        Self(Unit::new_normalize(v))
    }

    fn refract(self, normal: Normal, refraction_index: Float) -> Self {
        let normal = normal.vec();
        normal.dbg_assert_normalized();
        let cos_theta = normal.dot(&-self);
        debug_assert!(cos_theta <= 1. + 1e-5);
        let cos_theta = cos_theta.clamp(0.0, 1.0);
        let r_out_perp = refraction_index * (self.vec() + cos_theta * normal);
        let r_out_parallel = -(1. - r_out_perp.norm_squared()).abs().sqrt() * normal;
        let v = r_out_perp + r_out_parallel;
        Self(Unit::new_normalize(v))
    }
}

pub trait VecExtensions {
    fn near_zero(&self) -> bool;

    fn is_normalized(&self) -> bool;

    fn dbg_assert_normalized(&self);
}

impl VecExtensions for Vec3 {
    fn near_zero(&self) -> bool {
        self.iter().all(|v| v.abs() < 1e-8)
    }

    fn is_normalized(&self) -> bool {
        (self.norm_squared() - 1.).abs() < 1e-6
    }

    fn dbg_assert_normalized(&self) {
        debug_assert!(self.is_normalized(), "{self} has norm {}", self.norm());
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, ConstParamTy)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl<T> Index<Axis> for [T; 3] {
    type Output = T;

    fn index(&self, index: Axis) -> &Self::Output {
        &self[index as usize]
    }
}

impl<T> IndexMut<Axis> for [T; 3] {
    fn index_mut(&mut self, index: Axis) -> &mut T {
        &mut self[index as usize]
    }
}

#[derive(Debug, Copy, Clone)]
pub struct AABB {
    intervals: [Interval; 3],
}

impl AABB {
    pub fn invalid() -> Self {
        Self {
            intervals: [EMPTY; 3],
        }
    }

    pub fn new(a: Pos, b: Pos) -> Self {
        let x = Interval::from(a.x.min(b.x)..=a.x.max(b.x)).pad_to_min(1e-4);
        let y = Interval::from(a.y.min(b.y)..=a.y.max(b.y)).pad_to_min(1e-4);
        let z = Interval::from(a.z.min(b.z)..=a.z.max(b.z)).pad_to_min(1e-4);
        Self {
            intervals: [x, y, z],
        }
    }

    pub fn bounding(a: &AABB, b: &AABB) -> Self {
        let x = Interval::bounding(a.x(), b.x());
        let y = Interval::bounding(a.y(), b.y());
        let z = Interval::bounding(a.z(), b.z());
        Self {
            intervals: [x, y, z],
        }
    }

    pub fn intersect(a: &AABB, b: &AABB) -> Self {
        let x = Interval::intersect(a.x(), b.x());
        let y = Interval::intersect(a.y(), b.y());
        let z = Interval::intersect(a.z(), b.z());
        Self {
            intervals: [x, y, z],
        }
    }

    pub fn overlaps(a: &AABB, b: &AABB) -> bool {
        a.x().overlaps(b.x()) && a.y().overlaps(b.y()) && a.z().overlaps(b.z())
    }

    pub fn for_all(objects: &[Arc<dyn Object>], m: &[TriangleMesh]) -> Self {
        objects
            .iter()
            .fold(Self::invalid(), |b, o| Self::bounding(&b, &o.bbox(m)))
    }

    pub fn everything() -> Self {
        let b = Pos::new(Float::INFINITY, Float::INFINITY, Float::INFINITY);
        let a = -b;
        Self::new(a, b)
    }

    pub fn grow_to(mut self, pos: Pos) -> Self {
        self.intervals[0].start = self.x().start.min(pos.x);
        self.intervals[0].last = self.x().last.max(pos.x);
        self.intervals[1].start = self.y().start.min(pos.y);
        self.intervals[1].last = self.y().last.max(pos.y);
        self.intervals[2].start = self.z().start.min(pos.z);
        self.intervals[2].last = self.z().last.max(pos.z);
        self
    }

    pub fn pad_to_min(mut self, min: Float) -> Self {
        self.intervals[0] = self.intervals[0].pad_to_min(min);
        self.intervals[1] = self.intervals[1].pad_to_min(min);
        self.intervals[2] = self.intervals[2].pad_to_min(min);
        self
    }

    pub fn x(&self) -> Interval {
        self.intervals[0]
    }

    pub fn y(&self) -> Interval {
        self.intervals[1]
    }

    pub fn z(&self) -> Interval {
        self.intervals[2]
    }

    pub fn min(&self) -> Pos {
        Pos::new(self.x().start, self.y().start, self.z().start)
    }

    pub fn max(&self) -> Pos {
        Pos::new(self.x().last, self.y().last, self.z().last)
    }

    pub fn center(&self) -> Pos {
        Pos::new(self.x().mid(), self.y().mid(), self.z().mid())
    }

    pub fn axis(&self, axis: Axis) -> Interval {
        self.intervals[axis as usize]
    }

    pub fn longest_axis(&self) -> Axis {
        let d = self.diagonal();
        if d.x > d.y && d.x > d.z {
            Axis::X
        } else if d.y > d.z {
            Axis::Y
        } else {
            Axis::Z
        }
    }

    pub fn includes(&self, other: &Self) -> bool {
        self.x().includes(other.x()) && self.y().includes(other.y()) && self.z().includes(other.z())
    }

    /// Returns true if `pos` is inside `self` or on its edge
    pub fn contains(&self, pos: Pos) -> bool {
        self.x().contains(&pos.x) && self.y().contains(&pos.y) && self.z().contains(&pos.z)
    }

    /// Returns true if `pos` is strictly inside `self`
    pub fn surrounds(&self, pos: Pos) -> bool {
        self.x().surrounds(pos.x) && self.y().surrounds(pos.y) && self.z().surrounds(pos.z)
    }

    pub fn expand(mut self, delta: Float) -> Self {
        self.intervals[0] = self.intervals[0].expand(delta);
        self.intervals[1] = self.intervals[1].expand(delta);
        self.intervals[2] = self.intervals[2].expand(delta);
        self
    }

    pub fn diagonal(&self) -> Vec3 {
        self.max() - self.min()
    }

    pub fn surface_area(&self) -> Float {
        let d = self.diagonal();
        2. * (d.x * d.y + d.x * d.z + d.y * d.z)
    }

    pub fn volume(&self) -> Float {
        let d = self.diagonal();
        d.x * d.y * d.z
    }

    // see <https://tavianator.com/2011/ray_box.html>
    #[inline(always)]
    fn hit_impl(&self, ray: &Ray) -> (Vec3, Vec3) {
        let t0 = (self.min() - ray.o).component_mul(&ray.inv_d);
        let t1 = (self.max() - ray.o).component_mul(&ray.inv_d);

        let t_min = Vec3::new(t0.x.min(t1.x), t0.y.min(t1.y), t0.z.min(t1.z));
        let t_max = Vec3::new(t0.x.max(t1.x), t0.y.max(t1.y), t0.z.max(t1.z));
        (t_min, t_max)
    }

    // see <https://tavianator.com/2011/ray_box.html>
    // TODO: Implement and test speedup for <https://tavianator.com/2022/ray_box_boundary.html>
    pub fn hit(&self, ray: &Ray, ray_t: Interval) -> bool {
        let (mut t_min, mut t_max) = self.hit_impl(ray);
        // see <https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error#ConservativeRayndashBoundsIntersections>
        t_max *= 1. + 2. * gamma(3);
        t_min *= 1. - 2. * gamma(3);
        let t_min = t_min.max().max(ray_t.start);
        let t_max = t_max.min().min(ray_t.last);
        t_min <= t_max
    }

    pub fn bb_edge(&self, ray: &Ray, _ray_t: Interval) -> bool {
        let (t_min, t_max) = self.hit_impl(ray);
        let f = |t1: Float, t2: Float, axis: usize| {
            (t1 - t2).abs() <= 1e-2 && (t_min[axis] - 1e-2..=t_max[axis] + 1e-2).contains(&t1)
        };
        [(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)]
            .into_iter()
            .any(|(axis1, axis2)| {
                let a = 3 - axis1 - axis2;
                f(t_min[axis1], t_min[axis2], a)
                    || f(t_min[axis1], t_max[axis2], a)
                    || f(t_max[axis1], t_max[axis2], a)
            })
    }
}

impl Add<Vec3> for AABB {
    type Output = Self;

    fn add(mut self, rhs: Vec3) -> Self::Output {
        for i in 0..3 {
            self.intervals[i].start += rhs[i];
            self.intervals[i].last += rhs[i];
        }
        self
    }
}

pub fn compare_mid(a: &AABB, b: &AABB, axis: Axis) -> Ordering {
    a.intervals[axis as usize]
        .start
        .total_cmp(&b.intervals[axis as usize].start)
}

#[derive(Debug, Copy, Clone)]
pub struct ONB(Matrix3<Float>);

impl ONB {
    pub fn new_from_basis_vecs(normal: Normal, tangent: Vec3, bitangent: Vec3) -> Self {
        normal.dbg_assert_normalized();
        let res = Matrix3::from_columns(&[tangent, bitangent, normal.vec()]);
        debug_assert!(res.is_orthogonal(1e-4));
        ONB(res)
    }

    pub fn new(normal: Normal) -> Self {
        normal.dbg_assert_normalized();
        let a = if normal.x.abs() > 0.9 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let u = normal.vec().cross(&a).normalize();
        let m = Matrix3::from_columns(&[normal.vec().cross(&u), u, normal.vec()]);
        debug_assert!(m.is_orthogonal(1e-4));
        Self(m)
    }

    // because this matrix is its own transposed inverse, we don't need to distinguish between directions and normals
    pub fn transform(&self, v: Vec3) -> Vec3 {
        self.0 * v
    }

    pub fn transform_inverse(&self, v: Vec3) -> Vec3 {
        self.0.tr_mul(&v)
    }

    // tangent
    pub fn u(&self) -> Vec3 {
        Vec3::from(self.0.column(0))
    }

    // bitangent
    pub fn v(&self) -> Vec3 {
        Vec3::from(self.0.column(1))
    }

    // the normal vector
    pub fn w(&self) -> Vec3 {
        Vec3::from(self.0.column(2))
    }
}

#[derive(Debug)]
pub struct IsectCtxt<'a> {
    pub rng: RandEngine,
    pub meshes: &'a [TriangleMesh],
    pub bsdf_opts: BsdfDebugOpts,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_aabb_test() {
        let aabb = AABB::new(Pos::new(1., 2., 3.), Pos::new(10., 20., 30.));

        let ray = Ray::new(Pos::new(2., 5., -1.), WorldDir::normalize(0., 0., 1.), 0.);
        let ray_t = INF_RAY;
        let res = aabb.hit(&ray, ray_t);
        assert!(res);

        let aabb = AABB::new(
            Pos::new(289.993, 79.993, 74.993),
            Pos::new(430.007, 220.007, 215.007),
        );
        let ray = Ray::new(
            Pos::new(400.9144323649423, 132.00151883109015, 91.12919250775091),
            WorldDir::normalize(-0.387546545843012, -0.3564766711721861, 0.8501364935792061),
            0.3925109190473373,
        );
        let ray_t = Interval {
            start: 1e-5,
            last: 110.47549534530745,
        };
        let res = aabb.hit(&ray, ray_t);
        let res2 = aabb.hit(&ray, INF_RAY);
        assert!(!res);
        assert!(res2);
        assert!(aabb.contains(ray.o));
    }
}

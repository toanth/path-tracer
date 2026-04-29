use crate::bsdf::Bsdf;
use crate::common::{Float, Interval, IntervalTrait, PI, Vec3};
use crate::geo::{
    AABB, INF_RAY, IsectCtxt, Normal, ONB, Pos, Uv, VecExtensions, WorldDir, WorldVec,
};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::rand::{rand_dir, random_to_sphere};
use crate::ray::{Ray, UnnormalizedRay};
use crate::triangle::TriangleMesh;
use nalgebra::Unit;
use std::mem::swap;

#[derive(Debug, Clone)]
pub struct Sphere {
    pub mid: UnnormalizedRay,
    pub radius: Float,
    pub bsdf: Bsdf,
}

impl Sphere {
    pub fn new(mid: Pos, radius: Float, bsdf: Bsdf) -> Self {
        debug_assert!(radius > 0.0);
        let mid = UnnormalizedRay {
            origin: mid,
            dir: WorldVec(Vec3::new(0., 0., 0.)),
        };
        Self { mid, radius, bsdf }
    }

    pub fn new_moving(mid1: Pos, mid2: Pos, radius: Float, bsdf: Bsdf) -> Self {
        debug_assert!(radius > 0.0);
        let mid = UnnormalizedRay {
            origin: mid1,
            dir: WorldVec(mid2 - mid1),
        };
        Self { mid, radius, bsdf }
    }

    pub fn get_bbox(&self) -> AABB {
        let rvec = Vec3::new(self.radius, self.radius, self.radius);
        let mid1 = self.mid.at(0.);
        let mid2 = self.mid.at(1.);
        let bbox1 = AABB::new(mid1 - rvec, mid1 + rvec);
        let bbox2 = AABB::new(mid2 - rvec, mid2 + rvec);
        AABB::bounding(&bbox1, &bbox2)
    }

    pub fn uv(&self, normal: WorldDir) -> Uv {
        normal.0.dbg_assert_normalized();
        let theta = (-normal.0.y).acos();
        let phi = (-normal.0.z).atan2(normal.0.x) + PI;
        Uv::new(phi / (2. * PI), theta / PI)
    }

    // see <https://github.com/mmp/pbrt-v4/blob/master/src/pbrt/shapes.h>,
    // <https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error#AccurateQuadraticDiscriminants>
    // and <https://pbr-book.org/4ed/Shapes/Spheres#eq:sphere-isect-coeffs>
    fn isect_impl(
        &self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &IsectCtxt,
    ) -> Option<Intersection<'_>> {
        ray.d.0.dbg_assert_normalized();
        let center = self.mid.at(ray.time);
        let dist = ray.o - center;
        let half_b = ray.d.0.dot(&dist);
        let c = dist.norm_squared() - self.radius * self.radius;
        let v = dist - ray.d.vec() * half_b;
        let len = v.norm();
        // b^2 - 4ac can be rearranged to 4 * this (a = 1 because ray.d is normalized); we skip the 4* because it cancels out later
        let discriminant = (self.radius + len) * (self.radius - len);
        if discriminant < 0.0 {
            return None;
        }
        let sqrt = discriminant.sqrt();

        let mut t0 = if half_b < 0. {
            sqrt - half_b
        } else {
            -sqrt - half_b
        };
        let mut t1 = c / t0;
        if t1 < t0 {
            swap(&mut t1, &mut t0);
        }
        let mut t = t0;
        if !valid_t.surrounds(t0) {
            t = t1;
            if !valid_t.surrounds(t) {
                return None;
            }
        }
        let point = ray.at(t);
        // correct rounding errors
        let point = center + (point - center) * self.radius / (point - center).norm();
        debug_assert!(
            self.get_bbox().contains(point),
            "{t} {point} {0:?}",
            self.get_bbox()
        );
        let normal = (point - center).normalize();
        // let normal = (point - center) / self.radius;
        let isect = Intersection::new(
            ray.clone(),
            t,
            point,
            Normal(Unit::new_unchecked(normal)),
            self.uv(WorldDir::unchecked(normal)),
            &self.bsdf,
            ctxt.bsdf_opts,
        );
        Some(isect)
    }
}

impl Object for Sphere {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.get_bbox()
    }

    // see <https://github.com/mmp/pbrt-v4/blob/master/src/pbrt/shapes.h>,
    // <https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error#AccurateQuadraticDiscriminants>
    // and <https://pbr-book.org/4ed/Shapes/Spheres#eq:sphere-isect-coeffs>
    fn intersect(
        &self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt,
    ) -> Option<Intersection<'_>> {
        self.isect_impl(ray, valid_t, ctxt)
    }

    fn pdf_value(&self, ray: &Ray, ctxt: &mut IsectCtxt<'_>) -> Float {
        if self.isect_impl(ray, INF_RAY, ctxt).is_none() {
            return 0.;
        }
        let dist_sq = (self.mid.at(ray.time) - ray.o).norm_squared();

        if dist_sq < self.radius * self.radius {
            return 1. / (4. * PI);
        }
        let cos_theta_max = (1. - self.radius * self.radius / dist_sq).sqrt();
        let solid_angle = 2. * PI * (1.0 - cos_theta_max);
        1. / solid_angle.max(1e-8)
    }

    fn sample_dir_from(&self, origin: &Pos, time: Float, ctxt: &mut IsectCtxt) -> WorldDir {
        let mid = self.mid.at(time);
        let dist = mid - origin;
        let dist_sq = dist.norm_squared();
        if dist_sq < self.radius * self.radius {
            return rand_dir(&mut ctxt.rng);
        }
        let from_mid = Normal::from_vec(mid - origin);
        let uvw = ONB::new(from_mid);
        WorldDir::unchecked(
            uvw.transform(random_to_sphere(&mut ctxt.rng, self.radius, dist_sq).vec()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsdf::Lambertian;
    use crate::common::Vec3;
    use crate::geo::{INF_RAY, UNIVERSE, WorldDir};
    use crate::rand::RandEngine;
    use crate::ray::Ray;
    use crate::spectrum::Spectrum;
    use crate::texture::TextureStore;
    use rand::SeedableRng;

    #[test]
    fn test_sphere_collision() {
        let mut store = TextureStore::default();
        let rng = RandEngine::seed_from_u64(42);
        let bsdf = Bsdf::Lambertian(Lambertian::new_with_color(Spectrum::black(), &mut store));

        let center = Pos::new(3.0, 4.0, 0.0);
        let sphere = Sphere::new(center, 3.0, bsdf.clone());
        let ray = Ray::new(
            Pos::origin(),
            WorldDir::from_vec(Vec3::new(1.5, 2.0, 0.0)),
            0.,
        );
        let mut ctxt = IsectCtxt {
            rng,
            meshes: &[],
            bsdf_opts: Default::default(),
        };
        let isect = sphere.intersect(&ray, UNIVERSE, &mut ctxt).unwrap();
        assert!(isect.front_face);
        assert_eq!(isect.point.coords.norm(), 2.0);
        assert!((isect.geo_normal.vec() + ray.d.vec()).norm_squared() <= 1e-6);

        let center = Pos::new(1.0, 2.0, 3.0);
        let sphere = Sphere::new(center, 2.0, bsdf.clone());
        let ray = Ray::new(
            Pos::origin(),
            WorldDir::from_vec(Vec3::new(1.0, 2.0, 3.0)),
            0.,
        );
        let isect = sphere.intersect(&ray, UNIVERSE, &mut ctxt).unwrap();
        assert!(isect.front_face);
        assert!(((center - Pos::origin()).norm() - 2. - isect.t).abs() <= 1e-4);
        assert!((isect.geo_normal.vec() + ray.d.vec()).norm() <= 1e-5);

        let ray = Ray::new(
            Pos::new(1., 2., 1.),
            WorldDir::from_vec(Vec3::new(0., 1., 0.)),
            0.,
        );
        let isect = sphere.intersect(&ray, UNIVERSE, &mut ctxt).unwrap();
        assert!(isect.front_face);
        assert_eq!(isect.geo_normal.dot(&ray.d), 0.);

        let ray = Ray::new(center, WorldDir::from_vec(Vec3::new(0., 2., 0.)), 0.);
        let isect = sphere.intersect(&ray, INF_RAY, &mut ctxt).unwrap();
        assert!(!isect.front_face);
        assert_eq!(ray.d.vec(), -isect.geo_normal.vec());
    }
}

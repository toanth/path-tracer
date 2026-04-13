use crate::bsdf::Bsdf;
use crate::common::{Float, Interval, IntervalTrait, Vec3};
use crate::geo::{AABB, INF_RAY, Normal, ONB, Pos, Uv, VecExtensions, WorldDir, WorldVec};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::rand::{RandEngine, random_to_sphere};
use crate::ray::{Ray, UnnormalizedRay};
use nalgebra::Unit;
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Sphere {
    pub mid: UnnormalizedRay,
    pub radius: f64,
    pub bsdf: Arc<dyn Bsdf>,
    bbox: AABB,
}

impl Sphere {
    pub fn new(mid: Pos, radius: f64, bsdf: Arc<dyn Bsdf>) -> Self {
        debug_assert!(radius > 0.0);
        let rvec = Vec3::new(radius, radius, radius);
        let bbox = AABB::new(mid - rvec, mid + rvec);
        let mid = UnnormalizedRay {
            origin: mid,
            dir: WorldVec(Vec3::new(1., 0., 0.)),
        };
        Self {
            mid,
            radius,
            bsdf,
            bbox,
        }
    }

    pub fn new_moving(mid1: Pos, mid2: Pos, radius: f64, bsdf: Arc<dyn Bsdf>) -> Self {
        debug_assert!(radius > 0.0);
        let rvec = Vec3::new(radius, radius, radius);
        let bbox1 = AABB::new(mid1 - rvec, mid1 + rvec);
        let bbox2 = AABB::new(mid2 - rvec, mid2 + rvec);
        let bbox = AABB::bounding(&bbox1, &bbox2);
        let mid = UnnormalizedRay {
            origin: mid1,
            dir: WorldVec(mid2 - mid1),
        };
        Self {
            mid,
            radius,
            bsdf,
            bbox,
        }
    }

    pub fn uv(&self, normal: WorldDir) -> Uv {
        normal.0.dbg_assert_normalized();
        let theta = (-normal.0.y).acos();
        let phi = (-normal.0.z).atan2(normal.0.x) + PI;
        Uv::new(phi / (2. * PI), theta / PI)
    }
}

impl Object for Sphere {
    fn bbox(&self) -> &AABB {
        &self.bbox
    }

    fn intersect(&self, ray: &Ray, valid_t: Interval) -> Option<Intersection<'_>> {
        let center = self.mid.at(ray.time);
        let dist = center - ray.o;
        let minus_half_b = ray.d.0.dot(&dist);
        let c = dist.norm_squared() - self.radius * self.radius;
        let discriminant = minus_half_b * minus_half_b - c;
        if discriminant < 0.0 {
            return None;
        }
        let sqrt = discriminant.sqrt();
        let mut t = minus_half_b - sqrt;
        if !valid_t.surrounds(t) {
            t = minus_half_b + sqrt;
            if !valid_t.surrounds(t) {
                return None;
            }
        }
        let point = ray.at(t);
        let normal = (point - center).normalize();
        // let normal = (point - center) / self.radius;
        debug_assert!(
            normal.is_normalized(),
            "{normal} with norm {} {point} {center}",
            normal.norm()
        );
        let isect = Intersection::new(
            ray.clone(),
            t,
            point,
            Normal(Unit::new_unchecked(normal)),
            self.uv(WorldDir::unchecked(normal)),
            self.bsdf(),
        );
        Some(isect)
    }

    fn bsdf(&self) -> &dyn Bsdf {
        self.bsdf.as_ref()
    }

    fn pdf_value(&self, ray: &Ray) -> Float {
        let Some(isect) = self.intersect(ray, INF_RAY) else {
            return 0.;
        };
        let dist_sq = isect.t * isect.t;
        let cos_theta_max = (1. - self.radius * self.radius / dist_sq).sqrt();
        let solid_angle = 2. * PI * (1.0 - cos_theta_max);
        1. / solid_angle + 1e-8
    }

    fn random(&self, origin: &Pos, time: Float, rng: &mut RandEngine) -> WorldDir {
        let mid = self.mid.at(time);
        let dist = mid - origin;
        let from_mid = Normal::from_vec(mid - origin);
        let uvw = ONB::new(from_mid);
        let dist_sq = dist.norm_squared();
        WorldDir::unchecked(uvw.transform(random_to_sphere(rng, self.radius, dist_sq).vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsdf::Lambertian;
    use crate::common::Vec3;
    use crate::geo::{INF_RAY, UNIVERSE, WorldDir};
    use crate::ray::Ray;
    use crate::spectrum::Spectrum;
    use crate::texture::TextureStore;

    #[test]
    fn test_sphere_collision() {
        let mut store = TextureStore::default();
        let bsdf = Arc::new(Lambertian::new_with_color(Spectrum::black(), &mut store));
        let center = Pos::new(1.0, 2.0, 3.0);
        let sphere = Sphere::new(center, 2.0, bsdf);
        let ray = Ray::new(
            Pos::origin(),
            WorldDir::from_vec(Vec3::new(1.0, 2.0, 3.0)),
            0.,
        );
        let isect = sphere.intersect(&ray, UNIVERSE).unwrap();
        assert!(isect.front_face);
        assert!(((center - Pos::origin()).norm() - 2. - isect.t).abs() <= 1e-9);
        assert_eq!(isect.normal.vec(), -ray.d.vec());

        let ray = Ray::new(
            Pos::new(1., 2., 1.),
            WorldDir::from_vec(Vec3::new(0., 1., 0.)),
            0.,
        );
        let isect = sphere.intersect(&ray, UNIVERSE).unwrap();
        assert!(isect.front_face);
        assert_eq!(isect.normal.dot(&ray.d), 0.);

        let ray = Ray::new(center, WorldDir::from_vec(Vec3::new(0., 2., 0.)), 0.);
        let isect = sphere.intersect(&ray, INF_RAY).unwrap();
        assert!(!isect.front_face);
        assert_eq!(ray.d.vec(), -isect.normal.vec());
    }
}

use crate::bsdf::{Bsdf, Isotropic};
use crate::common::{Float, Interval};
use crate::geo::{AABB, Normal, UNIVERSE, Uv, VecExtensions};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use crate::spectrum::Spectrum;
use crate::texture::{Texture, TextureStore};
use rand::random;
use std::f64::consts::LOG2_E;
use std::sync::Arc;

#[derive(Debug)]
pub struct ConvexConstantMedium {
    boundary: Arc<dyn Object>,
    phase_function: Arc<dyn Bsdf>,
    neg_inv_density: Float,
}

impl ConvexConstantMedium {
    pub fn new(
        boundary: Arc<dyn Object>,
        density: Float,
        phase_function: Arc<dyn Texture>,
    ) -> Self {
        let bsdf = Arc::new(Isotropic::new(phase_function));
        Self::new_with_bsdf(boundary, density, bsdf)
    }

    pub fn new_with_color(
        boundary: Arc<dyn Object>,
        density: Float,
        col: Spectrum,
        store: &mut TextureStore,
    ) -> Self {
        let phase_function = Arc::new(Isotropic::new_for_color(col, store));
        Self::new_with_bsdf(boundary, density, phase_function)
    }

    pub fn new_with_bsdf(
        boundary: Arc<dyn Object>,
        density: Float,
        phase_function: Arc<dyn Bsdf>,
    ) -> Self {
        let neg_inv_density = -1.0 / density;
        Self {
            boundary,
            phase_function,
            neg_inv_density,
        }
    }
}

impl Object for ConvexConstantMedium {
    fn bbox(&self) -> &AABB {
        &self.boundary.bbox()
    }

    fn intersect(&self, ray: &Ray, valid_t: Interval) -> Option<Intersection<'_>> {
        let mut isect1 = self.boundary.intersect(ray, UNIVERSE)?;
        let mut isect2 = self.boundary.intersect(
            ray,
            Interval {
                start: isect1.t + 1e-4,
                last: Float::INFINITY,
            },
        )?;
        isect1.t = isect1.t.max(valid_t.start);
        isect2.t = isect2.t.min(valid_t.last);
        if isect1.t >= isect2.t {
            return None;
        }
        if isect1.t < 0. {
            isect1.t = 0.;
        }
        ray.d.0.dbg_assert_normalized();
        let dist_inside_boundary = isect2.t - isect1.t;
        let hit_dist = self.neg_inv_density * random::<Float>().log2() / LOG2_E; // TODO: Pass rng
        if hit_dist > dist_inside_boundary {
            return None;
        }
        let t = isect1.t + hit_dist;
        let point = ray.at(t);
        let normal = Normal::normalize(1., 0., 0.); // arbitrary
        Some(Intersection::new(
            ray.clone(),
            t,
            point,
            normal,
            Uv::default(),
            self.bsdf(),
        ))
    }

    fn bsdf(&self) -> &dyn Bsdf {
        self.phase_function.as_ref()
    }
}

#[derive(Debug)]
pub struct ConvexMedium {
    boundary: Arc<dyn Object>,
    phase_function: Arc<dyn Bsdf>,
    density: Arc<dyn Texture>,
}

impl ConvexMedium {
    pub fn new(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        phase_function: Arc<dyn Texture>,
    ) -> Self {
        let bsdf = Arc::new(Isotropic::new(phase_function));
        Self::new_with_bsdf(boundary, density, bsdf)
    }

    pub fn new_with_color(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        col: Spectrum,
        store: &mut TextureStore,
    ) -> Self {
        let phase_function = Arc::new(Isotropic::new_for_color(col, store));
        Self::new_with_bsdf(boundary, density, phase_function)
    }

    pub fn new_with_bsdf(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        phase_function: Arc<dyn Bsdf>,
    ) -> Self {
        Self {
            boundary,
            phase_function,
            density,
        }
    }
}

impl Object for ConvexMedium {
    fn bbox(&self) -> &AABB {
        &self.boundary.bbox()
    }

    fn intersect(&self, ray: &Ray, valid_t: Interval) -> Option<Intersection<'_>> {
        let mut isect1 = self.boundary.intersect(ray, UNIVERSE)?;
        let mut isect2 = self.boundary.intersect(
            ray,
            Interval {
                start: isect1.t + 1e-4,
                last: Float::INFINITY,
            },
        )?;
        isect1.t = isect1.t.max(valid_t.start);
        isect2.t = isect2.t.min(valid_t.last);
        if isect1.t >= isect2.t {
            return None;
        }
        if isect1.t < 0. {
            isect1.t = 0.;
        }
        ray.d.0.dbg_assert_normalized();
        let dist_inside_boundary = isect2.t - isect1.t;
        let mut hit_dist = 0.;
        loop {
            let x = random::<Float>();
            hit_dist += -x.log2() / LOG2_E / 4.;
            if hit_dist > dist_inside_boundary {
                return None;
            }
            let y = random::<Float>();
            let pos = ray.at(isect1.t + hit_dist);
            let uv = isect1.uv + (isect2.uv - isect1.uv) * hit_dist;
            if self.density.value(uv, &pos).0.norm_squared() as Float / 4. > y {
                break;
            }
        }
        //todo: test
        let t = isect1.t + hit_dist;
        let point = ray.at(t);
        let normal = Normal::normalize(1., 0., 0.); // arbitrary

        Some(Intersection::new(
            ray.clone(),
            t,
            point,
            normal,
            Uv::default(),
            self.bsdf(),
        ))
    }

    fn bsdf(&self) -> &dyn Bsdf {
        self.phase_function.as_ref()
    }
}

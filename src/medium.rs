use crate::bsdf::{Bsdf, Isotropic};
use crate::common::{Float, Interval, LOG2_E};
use crate::geo::{AABB, IsectCtxt, Normal, UNIVERSE, Uv, VecExtensions};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use crate::spectrum::Spectrum;
use crate::texture::{Texture, TextureStore};
use crate::triangle::TriangleMesh;
use rand::RngExt;
use std::sync::Arc;

#[derive(Debug)]
pub struct ConvexConstantMedium {
    boundary: Arc<dyn Object>,
    phase_function: Bsdf,
    neg_inv_density: Float,
}

impl ConvexConstantMedium {
    pub fn new(
        boundary: Arc<dyn Object>,
        density: Float,
        phase_function: Arc<dyn Texture>,
    ) -> Self {
        let bsdf = Bsdf::Isotropic(Isotropic::new(phase_function));
        Self::new_with_bsdf(boundary, density, bsdf)
    }

    pub fn new_with_color(
        boundary: Arc<dyn Object>,
        density: Float,
        col: Spectrum,
        store: &mut TextureStore,
    ) -> Self {
        let phase_function = Bsdf::Isotropic(Isotropic::new_for_color(col, store));
        Self::new_with_bsdf(boundary, density, phase_function)
    }

    pub fn new_with_bsdf(boundary: Arc<dyn Object>, density: Float, phase_function: Bsdf) -> Self {
        let neg_inv_density = -1.0 / density;
        Self {
            boundary,
            phase_function,
            neg_inv_density,
        }
    }
}

impl Object for ConvexConstantMedium {
    fn bbox(&self, m: &[TriangleMesh]) -> AABB {
        self.boundary.bbox(m)
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mut isect1 = self.boundary.intersect(ray, UNIVERSE, ctxt)?;
        let mut isect2 = self.boundary.intersect(
            ray,
            Interval {
                start: isect1.t + 1e-4,
                last: Float::INFINITY,
            },
            ctxt,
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
        let hit_dist = self.neg_inv_density * ctxt.rng.random::<Float>().log2() / LOG2_E;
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
            &self.phase_function,
        ))
    }
}

#[derive(Debug)]
pub struct ConvexMedium {
    boundary: Arc<dyn Object>,
    phase_function: Bsdf,
    density: Arc<dyn Texture>,
}

impl ConvexMedium {
    pub fn new(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        phase_function: Arc<dyn Texture>,
    ) -> Self {
        let bsdf = Bsdf::Isotropic(Isotropic::new(phase_function));
        Self::new_with_bsdf(boundary, density, bsdf)
    }

    pub fn new_with_color(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        col: Spectrum,
        store: &mut TextureStore,
    ) -> Self {
        let phase_function = Bsdf::Isotropic(Isotropic::new_for_color(col, store));
        Self::new_with_bsdf(boundary, density, phase_function)
    }

    pub fn new_with_bsdf(
        boundary: Arc<dyn Object>,
        density: Arc<dyn Texture>,
        phase_function: Bsdf,
    ) -> Self {
        Self {
            boundary,
            phase_function,
            density,
        }
    }
}

impl Object for ConvexMedium {
    fn bbox(&self, m: &[TriangleMesh]) -> AABB {
        self.boundary.bbox(m)
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mut isect1 = self.boundary.intersect(ray, UNIVERSE, ctxt)?;
        let mut isect2 = self.boundary.intersect(
            ray,
            Interval {
                start: isect1.t + 1e-4,
                last: Float::INFINITY,
            },
            ctxt,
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
            let x = ctxt.rng.random::<Float>();
            hit_dist += -x.log2() / LOG2_E / 4.;
            if hit_dist > dist_inside_boundary {
                return None;
            }
            let y = ctxt.rng.random::<Float>();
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
            &self.phase_function,
        ))
    }
}

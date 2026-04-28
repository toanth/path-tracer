use crate::bsdf::Bsdf;
use crate::camera::BsdfDebugOpts;
use crate::common::Float;
use crate::geo::{Normal, Pos, Uv, WorldDir};
use crate::ray::Ray;
use crate::spectrum::WaveLenCnt;

#[derive(Debug, Clone)]
pub struct Intersection<'a> {
    pub ray: Ray,
    pub t: Float,
    pub point: Pos,
    pub geo_normal: Normal,
    pub shading_normal: Normal,
    pub front_face: bool,
    pub bsdf: &'a Bsdf,
    pub uv: Uv,
    pub debug_cnt: WaveLenCnt,
    pub bsdf_opts: BsdfDebugOpts,
}

impl<'a> Intersection<'a> {
    pub fn new(
        ray: Ray,
        t: Float,
        point: Pos,
        mut normal: Normal,
        uv: Uv,
        bsdf: &'a Bsdf,
        bsdf_opts: BsdfDebugOpts,
    ) -> Self {
        let front_face = ray.d.dot(&normal) <= 0.;
        if !front_face {
            normal = -normal;
        }
        Self {
            ray,
            t,
            point,
            geo_normal: normal,
            shading_normal: normal,
            front_face,
            bsdf,
            uv,
            debug_cnt: 0.,
            bsdf_opts,
        }
    }

    pub fn set_shading_normal(mut self, n: Normal) -> Self {
        self.shading_normal = if n.dot(&self.geo_normal) < 0. { -n } else { n };
        self
    }

    // TODO: Only use a single max_t parameter instead of an interval
    pub fn spawn_ray(&self, dir: WorldDir) -> Ray {
        let mut n = self.geo_normal.vec();
        if dir.dot(&n) < 0. {
            n = -n;
        };
        let o = self.point + n * 1e-4;
        Ray::new(o, dir, self.ray.time)
    }
}

use crate::bsdf::Bsdf;
use crate::common::Float;
use crate::geo::{Normal, Pos, Uv, WorldDir};
use crate::ray::Ray;
use crate::spectrum::WaveLenCnt;

#[derive(Debug, Clone)]
pub struct Intersection<'a> {
    pub ray: Ray,
    pub t: Float,
    pub point: Pos,
    pub normal: Normal,
    pub front_face: bool,
    pub bsdf: &'a Bsdf,
    pub uv: Uv,
    pub debug_cnt: WaveLenCnt,
}

impl<'a> Intersection<'a> {
    pub fn new(ray: Ray, t: Float, point: Pos, mut normal: Normal, uv: Uv, bsdf: &'a Bsdf) -> Self {
        let front_face = ray.d.dot(&normal) <= 0.;
        if !front_face {
            normal = -normal;
        }
        Self {
            ray,
            t,
            point,
            normal,
            front_face,
            bsdf,
            uv,
            debug_cnt: 0.,
        }
    }

    // TODO: Only use a single max_t parameter instead of an interval
    pub fn spawn_ray(&self, dir: WorldDir) -> Ray {
        let mut n = self.normal.vec();
        if dir.dot(&n) < 0. {
            n = -n;
        };
        let o = self.point + n * 1e-4;
        Ray::new(o, dir, self.ray.time)
    }
}

use crate::common::{FRAC_1_PI, Float, PI};
use crate::geo::{IsectCtxt, Normal, ONB, Pos, WorldDir};
use crate::object::{ObjList, Object};
use crate::rand::{rand_dir, random_cosine_direction, random_phong_direction};
use crate::ray::Ray;
use enum_dispatch::enum_dispatch;
use rand::RngExt;
use std::fmt::Debug;

#[enum_dispatch]
pub trait Pdf: Debug + Send + Sync {
    // takes an IsectCtxt because it might have to perform an intersection test
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float;
    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float);

    fn roughness(&self) -> Float;
}

// More performant than heap allocation
#[enum_dispatch(Pdf)]
#[derive(Debug, Clone)]
pub enum SurfacePdf {
    SpherePdf,
    CosinePdf,
    PhongPdf,
}

#[derive(Debug, Clone)]
pub struct SpherePdf;

impl Pdf for SpherePdf {
    fn value(&self, _dir: WorldDir, _rng: &mut IsectCtxt) -> Float {
        FRAC_1_PI / 4.
    }

    fn generate(&self, ctxt: &mut IsectCtxt) -> (WorldDir, Float) {
        (rand_dir(&mut ctxt.rng), FRAC_1_PI / 4.)
    }

    fn roughness(&self) -> Float {
        1.
    }
}

#[derive(Debug, Clone)]
pub struct CosinePdf {
    uvw: ONB,
}

impl CosinePdf {
    pub fn new(normal: Normal) -> Self {
        Self {
            uvw: ONB::new(normal),
        }
    }
}

impl Pdf for CosinePdf {
    fn value(&self, dir: WorldDir, _ctx: &mut IsectCtxt<'_>) -> Float {
        let cos_theta = dir.0.dot(&self.uvw.w());
        (cos_theta * FRAC_1_PI).max(1e-8)
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        let dir = WorldDir::unchecked(
            self.uvw
                .transform(random_cosine_direction(&mut ctxt.rng).vec()),
        );
        let value = self.value(dir, ctxt);
        (dir, value)
    }

    fn roughness(&self) -> Float {
        1.
    }
}

#[derive(Debug, Clone)]
pub struct PhongPdf {
    uvw: ONB,
    specular_p: Float,
    phong_exponent: Float,
    w_in: WorldDir,
}

impl PhongPdf {
    pub fn new(normal: Normal, specular_p: Float, phong_exponent: Float, w_in: WorldDir) -> Self {
        Self {
            uvw: ONB::new(normal),
            specular_p,
            phong_exponent,
            w_in,
        }
    }
}

impl Pdf for PhongPdf {
    fn value(&self, dir: WorldDir, _ctx: &mut IsectCtxt<'_>) -> Float {
        let cos_theta = dir.0.dot(&self.uvw.w());
        let diffuse = (cos_theta * FRAC_1_PI).max(1e-8);
        let specular = 0.5 / PI
            * (self.phong_exponent + 1.)
            * self.w_in.dot(&dir.0).max(0.).powf(self.phong_exponent);
        specular * self.specular_p + (1.0 - self.specular_p) * diffuse
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        let dir = if ctxt.rng.random_bool(self.specular_p) {
            random_phong_direction(&mut ctxt.rng, self.phong_exponent)
        } else {
            random_cosine_direction(&mut ctxt.rng)
        };
        let dir = WorldDir::unchecked(self.uvw.transform(dir.vec()));
        let value = self.value(dir, ctxt);
        (dir, value)
    }

    fn roughness(&self) -> Float {
        1. - self.specular_p
    }
}

#[derive(Debug, Clone)]
pub struct HittablePdf<'a> {
    origin: Pos,
    time: Float,
    obj: &'a ObjList,
}

impl<'a> HittablePdf<'a> {
    pub fn new(obj: &'a ObjList, origin: Pos, time: Float) -> Self {
        Self { origin, time, obj }
    }
}

impl Pdf for HittablePdf<'_> {
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float {
        let ray = Ray::new(self.origin, dir, self.time);
        self.obj.pdf_value(&ray, ctxt)
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        let dir = self.obj.sample_dir_from(&self.origin, self.time, ctxt);
        (dir, self.value(dir, ctxt))
    }

    fn roughness(&self) -> Float {
        unreachable!("HittablePdf does not come from a BSDF")
    }
}

#[derive(Debug, Clone)]
pub struct MixturePdf<'a> {
    bsdf: &'a SurfacePdf,
    lights: &'a HittablePdf<'a>,
}

impl<'a> MixturePdf<'a> {
    pub fn new(bsdf: &'a SurfacePdf, lights: &'a HittablePdf) -> MixturePdf<'a> {
        MixturePdf { bsdf, lights }
    }
}

impl Pdf for MixturePdf<'_> {
    // MIS using the balance heuristic, which is optimal in the one-sample model
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float {
        let bsdf_p = 0.7 - self.bsdf.roughness() / 5.;
        self.bsdf.value(dir, ctxt) * bsdf_p + self.lights.value(dir, ctxt) * (1. - bsdf_p)
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        // The more diffuse the surface is, the less important it is to sample from it
        let bsdf_sampling_p = 0.7 - self.bsdf.roughness() / 5.;
        let dir;
        let value_bsdf;
        let value_lights;
        if ctxt.rng.random_bool(bsdf_sampling_p) {
            (dir, value_bsdf) = self.bsdf.generate(ctxt);
            value_lights = self.lights.value(dir, ctxt);
        } else {
            (dir, value_lights) = self.lights.generate(ctxt);
            value_bsdf = self.bsdf.value(dir, ctxt);
        };
        let value = value_bsdf * bsdf_sampling_p + value_lights * (1. - bsdf_sampling_p);
        (dir, value)
    }

    fn roughness(&self) -> Float {
        unreachable!("MixturePdf does not come directly from a BSDF")
    }
}

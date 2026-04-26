use crate::common::{FRAC_1_PI, Float, PI};
use crate::geo::{IsectCtxt, Normal, ONB, Pos, WorldDir};
use crate::object::Object;
use crate::rand::{rand_dir, random_cosine_direction, random_phong_direction};
use crate::ray::Ray;
use rand::RngExt;
use std::fmt::Debug;
use std::mem;

pub trait Pdf: Debug + Send + Sync {
    // takes an IsectCtxt because it might have to perform an intersection test
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float;
    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float);
}

// More performant than heap allocation
#[derive(Debug, Clone)]
pub enum SurfacePdf {
    Sphere(SpherePdf),
    Cosine(CosinePdf),
    Phong(PhongPdf),
}

impl Pdf for SurfacePdf {
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float {
        match self {
            SurfacePdf::Sphere(pdf) => pdf.value(dir, ctxt),
            SurfacePdf::Cosine(pdf) => pdf.value(dir, ctxt),
            SurfacePdf::Phong(pdf) => pdf.value(dir, ctxt),
        }
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        match self {
            SurfacePdf::Sphere(pdf) => pdf.generate(ctxt),
            SurfacePdf::Cosine(pdf) => pdf.generate(ctxt),
            SurfacePdf::Phong(pdf) => pdf.generate(ctxt),
        }
    }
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
}

#[derive(Debug, Clone)]
pub struct HittablePdf<'a> {
    origin: Pos,
    time: Float,
    obj: &'a dyn Object,
}

impl<'a> HittablePdf<'a> {
    pub fn new(obj: &'a dyn Object, origin: Pos, time: Float) -> Self {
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
}

// todo: balance heuristic
#[derive(Debug, Clone)]
pub struct MixturePdf<'a> {
    a: &'a dyn Pdf,
    b: &'a dyn Pdf,
}

impl<'a> MixturePdf<'a> {
    pub fn new(a: &'a dyn Pdf, b: &'a dyn Pdf) -> MixturePdf<'a> {
        MixturePdf { a, b }
    }
}

impl Pdf for MixturePdf<'_> {
    // MIS using the balance heuristic, which is optimal in the one-sample model
    fn value(&self, dir: WorldDir, ctxt: &mut IsectCtxt<'_>) -> Float {
        // let a = self.a.value(dir, ctxt);
        // let b = self.b.value(dir, ctxt);
        // let weight = power_heuristic(a, b);
        (self.a.value(dir, ctxt) + self.b.value(dir, ctxt)) * 0.5 /*/ weight*/
    }

    fn generate(&self, ctxt: &mut IsectCtxt<'_>) -> (WorldDir, Float) {
        let mut a = &self.a;
        let mut b = &self.b;
        // TODO: Make this depend on the roughness of the material
        if ctxt.rng.random_bool(0.5) {
            mem::swap(&mut a, &mut b);
        }
        let (dir, value_a) = a.generate(ctxt);
        let value_b = b.value(dir, ctxt);
        let value = (value_a + value_b) * 0.5;
        (dir, value)
    }
}

fn power_heuristic(a_pdf: Float, b_pdf: Float) -> Float {
    a_pdf * a_pdf / (a_pdf * a_pdf + b_pdf * b_pdf)
}

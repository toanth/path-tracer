use crate::common::Float;
use crate::geo::{Normal, ONB, Pos, WorldDir};
use crate::object::Object;
use crate::rand::{RandEngine, rand_dir, random_cosine_direction};
use crate::ray::Ray;
use rand::RngExt;
use std::f64::consts::FRAC_1_PI;
use std::fmt::Debug;
use std::mem;

pub trait Pdf: Debug + Send + Sync {
    fn value(&self, dir: WorldDir) -> Float;
    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float);
}

// More performant than heap allocation
#[derive(Debug, Clone)]
pub enum SurfacePdf {
    Sphere(SpherePdf),
    Cosine(CosinePdf),
}

impl Pdf for SurfacePdf {
    fn value(&self, dir: WorldDir) -> Float {
        match self {
            SurfacePdf::Sphere(pdf) => pdf.value(dir),
            SurfacePdf::Cosine(pdf) => pdf.value(dir),
        }
    }

    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float) {
        match self {
            SurfacePdf::Sphere(pdf) => pdf.generate(rng),
            SurfacePdf::Cosine(pdf) => pdf.generate(rng),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpherePdf;

impl Pdf for SpherePdf {
    fn value(&self, _dir: WorldDir) -> Float {
        FRAC_1_PI / 4.
    }

    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float) {
        (rand_dir(rng), FRAC_1_PI / 4.)
    }
}

#[derive(Debug, Clone)]
pub struct CosinePdf {
    uvw: ONB,
}

impl CosinePdf {
    pub fn new(normal: Normal) -> CosinePdf {
        CosinePdf {
            uvw: ONB::new(normal),
        }
    }
}

impl Pdf for CosinePdf {
    fn value(&self, dir: WorldDir) -> Float {
        let cos_theta = dir.0.dot(&self.uvw.w());
        (cos_theta * FRAC_1_PI).max(1e-8)
    }

    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float) {
        let dir = WorldDir::unchecked(self.uvw.transform(random_cosine_direction(rng).vec()));
        let value = self.value(dir);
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
    fn value(&self, dir: WorldDir) -> Float {
        let ray = Ray::new(self.origin, dir, self.time);
        self.obj.pdf_value(&ray)
    }

    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float) {
        let dir = self.obj.random(&self.origin, self.time, rng);
        (dir, self.value(dir))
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
    fn value(&self, dir: WorldDir) -> Float {
        let a = self.a.value(dir);
        let b = self.b.value(dir);
        let weight = power_heuristic(a, b);
        (self.a.value(dir) * 0.5 + self.b.value(dir) * 0.5) / weight
    }

    fn generate(&self, rng: &mut RandEngine) -> (WorldDir, Float) {
        let mut a = &self.a;
        let mut b = &self.b;
        if rng.random_bool(0.5) {
            mem::swap(&mut a, &mut b);
        }
        let (dir, value_a) = a.generate(rng);
        let value_b = b.value(dir);
        let value = (value_a + value_b) / 2.0;
        (dir, value)
    }
}

fn power_heuristic(a_pdf: Float, b_pdf: Float) -> Float {
    a_pdf * a_pdf / (a_pdf * a_pdf + b_pdf * b_pdf)
}

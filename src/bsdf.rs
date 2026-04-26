use crate::common::{FRAC_1_PI, Float, PI};
use crate::geo::{NormVecExtensions, VecExtensions, WorldDir};
use crate::intersection::Intersection;
use crate::pdf::{CosinePdf, SpherePdf, SurfacePdf};
use crate::rand::{RandEngine, rand_dir};
use crate::ray::Ray;
use crate::spectrum::{Spectrum, WaveLenCnt};
use crate::texture::{SolidColor, Texture, TextureStore};
use rand::RngExt;
use std::fmt::Debug;
use std::sync::Arc;

// TODO: If we make the probability of picking the bsdf instead of light sources for MIS depend on the roughness,
// specular reflection simply becomes diffuse reflection with 0 roughness
pub enum ScatterType {
    Specular(Option<Ray>),
    Diffuse(SurfacePdf),
}

#[derive(Debug, Clone)]
pub enum Bsdf {
    Dielectric(Dielectric),
    DiffuseLight(DiffuseLight),
    Isotropic(Isotropic),
    Lambertian(Lambertian),
    Metal(Metal),
    Phong(Phong),
}

const _: () = assert!(size_of::<Bsdf>() <= 64);

impl Bsdf {
    /// depth is used to simulate the ambient component in the Phong model
    pub fn emission(&self, isect: &Intersection, depth: usize) -> Spectrum {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.emission(isect, depth),
            Bsdf::DiffuseLight(bsdf) => bsdf.emission(isect, depth),
            Bsdf::Isotropic(bsdf) => bsdf.emission(isect, depth),
            Bsdf::Lambertian(bsdf) => bsdf.emission(isect, depth),
            Bsdf::Metal(bsdf) => bsdf.emission(isect, depth),
            Bsdf::Phong(bsdf) => bsdf.emission(isect, depth),
        }
    }

    pub fn pdf(&self, r_in: &Ray, isect: &Intersection, r_out: &Ray) -> Float {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::DiffuseLight(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Isotropic(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Lambertian(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Metal(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Phong(bsdf) => bsdf.pdf(r_in, isect, r_out),
        }
    }

    pub fn eval(&self, isect: &Intersection, r_in: &Ray, r_out: &Ray) -> Spectrum {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
            Bsdf::DiffuseLight(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
            Bsdf::Isotropic(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
            Bsdf::Lambertian(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
            Bsdf::Metal(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
            Bsdf::Phong(bsdf) => bsdf.eval(isect, r_in.d, r_out.d),
        }
    }

    pub fn scatter_type(&self, isect: &Intersection, rng: &mut RandEngine) -> ScatterType {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.scatter_type(isect, rng),
            Bsdf::DiffuseLight(bsdf) => bsdf.scatter_type(isect, rng),
            Bsdf::Isotropic(bsdf) => bsdf.scatter_type(isect, rng),
            Bsdf::Lambertian(bsdf) => bsdf.scatter_type(isect, rng),
            Bsdf::Metal(bsdf) => bsdf.scatter_type(isect, rng),
            Bsdf::Phong(bsdf) => bsdf.scatter_type(isect, rng),
        }
    }
}
trait BsdfTrait: Debug + Send + Sync {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float;

    fn emission(&self, _isect: &Intersection, _depth: usize) -> Spectrum {
        Spectrum::black()
    }

    // TODO: redesign by removing the Pdf trait?
    // TODO: Remove

    fn scatter_type(&self, isect: &Intersection, _rng: &mut RandEngine) -> ScatterType;

    fn eval(&self, isect: &Intersection, w_in: WorldDir, w_out: WorldDir) -> Spectrum;
}

#[derive(Debug, Clone)]
pub struct Lambertian {
    texture: Arc<dyn Texture>,
}

impl Lambertian {
    pub fn new(texture: Arc<dyn Texture>) -> Self {
        Self { texture }
    }
    pub fn new_with_color(color: Spectrum, store: &mut TextureStore) -> Self {
        Self::new(SolidColor::new(color, store))
    }
}

impl BsdfTrait for Lambertian {
    fn pdf(&self, _r_in: &Ray, isect: &Intersection, r_out: &Ray) -> Float {
        let cos_theta = r_out.d.dot(&isect.geo_normal);
        if cos_theta < 0. { 0. } else { cos_theta / PI }
    }

    fn scatter_type(&self, isect: &Intersection, _rng: &mut RandEngine) -> ScatterType {
        ScatterType::Diffuse(SurfacePdf::Cosine(CosinePdf::new(isect.geo_normal)))
    }

    fn eval(&self, isect: &Intersection, _w_in: WorldDir, _w_out: WorldDir) -> Spectrum {
        self.texture.value(isect.uv, &isect.point)
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Metal {
    pub albedo: Spectrum,
    fuzz: Float,
}

impl Metal {
    pub fn new(albedo: Spectrum, fuzz: Float) -> Self {
        Self {
            albedo,
            fuzz: fuzz.clamp(0.0, 1.0),
        }
    }
}

impl BsdfTrait for Metal {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
        0. // not used
    }

    // TODO: This hard-codes that we're not sampling light sources for metal surfaces, which seems like a bad idea depending on fuzz.
    // instead, we should use some roughness factor
    fn scatter_type(&self, isect: &Intersection, rng: &mut RandEngine) -> ScatterType {
        let reflected = isect.ray.d.reflect(isect.geo_normal);
        let reflected = reflected.vec() + self.fuzz * rand_dir(rng).vec();
        if reflected.dot(&isect.geo_normal) <= 0. {
            return ScatterType::Specular(None);
        }
        let ray = Ray::new(isect.point, WorldDir::from_vec(reflected), isect.ray.time);
        ScatterType::Specular(Some(ray))
    }

    fn eval(&self, _isect: &Intersection, _w_in: WorldDir, _w_out: WorldDir) -> Spectrum {
        self.albedo
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Dielectric {
    pub refraction_index: Float,
    /// If present, rays inside the medium get absorbed depending on how long they traveled
    pub absorption: Option<Spectrum>,
}

impl Dielectric {
    pub fn new(refraction_index: Float) -> Self {
        Self {
            refraction_index,
            absorption: None,
        }
    }
    pub fn new_with_absorption(refraction_index: Float, color: Spectrum) -> Self {
        Self {
            refraction_index,
            absorption: Some(color),
        }
    }
}

impl BsdfTrait for Dielectric {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
        0. // not used
    }

    fn scatter_type(&self, isect: &Intersection, rng: &mut RandEngine) -> ScatterType {
        let ri = if isect.front_face {
            1. / self.refraction_index
        } else {
            self.refraction_index
        };
        let r_in = isect.ray.d;
        r_in.dbg_assert_normalized();
        let cos_theta = -r_in.dot(&isect.geo_normal);
        debug_assert!(cos_theta <= 1. + 1e-5, "{cos_theta}");
        let cos_theta = cos_theta.clamp(0.0, 1.0);
        let sin_theta = (1. - cos_theta * cos_theta).sqrt();
        let cant_refract = ri * sin_theta > 1.;
        let reflectance = Self::reflectance(cos_theta, ri);
        let dir = if cant_refract || reflectance > rng.random() {
            r_in.reflect(isect.geo_normal)
        } else {
            r_in.refract(isect.geo_normal, ri)
        };
        let ray = Ray::new(isect.point, dir, isect.ray.time);
        ScatterType::Specular(Some(ray))
    }

    fn eval(&self, isect: &Intersection, _w_in: WorldDir, _w_out: WorldDir) -> Spectrum {
        if !isect.front_face
            && let Some(attenuation) = self.absorption
        {
            let dist = (isect.point - isect.ray.o).norm() as WaveLenCnt;
            let res = attenuation.0.map(|w| (-dist * w).exp());
            Spectrum::from_underlying(res)
        } else {
            Spectrum::white()
        }
    }
}

impl Dielectric {
    fn reflectance(cosine: Float, refraction_idx: Float) -> Float {
        let r0 = (1. - refraction_idx) / (1. + refraction_idx);
        let r0 = r0 * r0;
        r0 + (1. - r0) * (1. - cosine).powi(5)
    }
}

#[derive(Debug, Clone)]
pub struct Isotropic {
    reflectance: Arc<dyn Texture>,
}

impl Isotropic {
    pub fn new(reflectance: Arc<dyn Texture>) -> Self {
        Self { reflectance }
    }

    pub fn new_for_color(albedo: Spectrum, store: &mut TextureStore) -> Self {
        let color = SolidColor::new(albedo, store);
        Self::new(color)
    }
}

impl BsdfTrait for Isotropic {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
        FRAC_1_PI / 4.
    }

    fn scatter_type(&self, _isect: &Intersection, _rng: &mut RandEngine) -> ScatterType {
        ScatterType::Diffuse(SurfacePdf::Sphere(SpherePdf))
    }

    fn eval(&self, isect: &Intersection, _w_in: WorldDir, _w_out: WorldDir) -> Spectrum {
        self.reflectance.value(isect.uv, &isect.point)
    }
}

#[derive(Debug, Clone)]
pub struct DiffuseLight {
    texture: Arc<dyn Texture>,
}

impl DiffuseLight {
    pub fn new(texture: Arc<dyn Texture>) -> Self {
        Self { texture }
    }

    pub fn new_with_color(emission: Spectrum, store: &mut TextureStore) -> Self {
        Self::new(SolidColor::new(emission, store))
    }
}

impl BsdfTrait for DiffuseLight {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
        0.
    }

    fn emission(&self, isect: &Intersection, _depth: usize) -> Spectrum {
        if !isect.front_face {
            Spectrum::black()
        } else {
            self.texture.value(isect.uv, &isect.point)
        }
    }

    fn scatter_type(&self, _isect: &Intersection, _rng: &mut RandEngine) -> ScatterType {
        ScatterType::Specular(None)
    }

    fn eval(&self, _isect: &Intersection, _w_in: WorldDir, _w_out: WorldDir) -> Spectrum {
        Spectrum::black()
    }
}

// Does not contain the ambient term because that doesn't make too much sense in a path tracer.
// Does not ensure that diffuse + specular <= 1., so might not conserve energy
#[derive(Debug, Clone)]
pub struct Phong {
    pub ambient: Arc<dyn Texture>,
    pub specular: Arc<dyn Texture>,
    pub diffuse: Arc<dyn Texture>,
    pub shininess: Float,
}

impl Phong {
    pub fn new_with_color(
        ambient: Spectrum,
        specular: Spectrum,
        diffuse: Spectrum,
        shininess: Float,
        store: &mut TextureStore,
    ) -> Self {
        let ambient = SolidColor::new(ambient, store);
        let specular = SolidColor::new(specular, store);
        let diffuse = SolidColor::new(diffuse, store);
        Self {
            ambient,
            specular,
            diffuse,
            shininess,
        }
    }
}

impl BsdfTrait for Phong {
    fn emission(&self, isect: &Intersection, depth: usize) -> Spectrum {
        if depth <= 2 {
            self.ambient.value(isect.uv, &isect.point)
        } else {
            Spectrum::black()
        }
    }

    fn pdf(&self, _r_in: &Ray, isect: &Intersection, r_out: &Ray) -> Float {
        let cos_theta = r_out.d.dot(&isect.geo_normal);
        if cos_theta < 0. { 0. } else { cos_theta / PI }
    }

    fn scatter_type(&self, isect: &Intersection, _rng: &mut RandEngine) -> ScatterType {
        ScatterType::Diffuse(SurfacePdf::Cosine(CosinePdf::new(isect.geo_normal)))
    }

    fn eval(&self, isect: &Intersection, w_in: WorldDir, w_out: WorldDir) -> Spectrum {
        let diffuse = self.diffuse.value(isect.uv, &isect.point);
        let specular = self.specular.value(isect.uv, &isect.point);
        let diffuse = diffuse / FRAC_1_PI as WaveLenCnt;
        let reflected = w_in.reflect(isect.geo_normal); // TODO: Use shading normal everywhere
        let cos = reflected.dot(&w_out).max(0.);
        let specular =
            specular * (self.shininess + 2.) / (PI as WaveLenCnt * 2.) * cos.powf(self.shininess);
        let attenuation = diffuse + specular;
        attenuation
    }
}

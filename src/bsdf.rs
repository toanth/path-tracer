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

pub enum ScatterType {
    Specular(Ray),
    Diffuse(SurfacePdf),
}

pub struct ScatterRes {
    pub attenuation: Spectrum,
    pub scatter: ScatterType,
}

#[derive(Debug, Clone)]
pub enum Bsdf {
    Dielectric(Dielectric),
    DiffuseLight(DiffuseLight),
    Isotropic(Isotropic),
    Lambertian(Lambertian),
    Metal(Metal),
}

const _: () = assert!(size_of::<Bsdf>() <= 32);

impl Bsdf {
    pub fn emission(&self, isect: &Intersection) -> Spectrum {
        match self {
            Bsdf::DiffuseLight(l) => l.emission(isect),
            _ => Spectrum::black(),
        }
    }

    pub fn pdf(&self, r_in: &Ray, isect: &Intersection, r_out: &Ray) -> Float {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::DiffuseLight(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Isotropic(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Lambertian(bsdf) => bsdf.pdf(r_in, isect, r_out),
            Bsdf::Metal(bsdf) => bsdf.pdf(r_in, isect, r_out),
        }
    }

    pub fn scatter(&self, isect: &Intersection, rng: &mut RandEngine) -> Option<ScatterRes> {
        match self {
            Bsdf::Dielectric(bsdf) => bsdf.scatter(isect, rng),
            Bsdf::DiffuseLight(bsdf) => bsdf.scatter(isect, rng),
            Bsdf::Isotropic(bsdf) => bsdf.scatter(isect, rng),
            Bsdf::Lambertian(bsdf) => bsdf.scatter(isect, rng),
            Bsdf::Metal(bsdf) => bsdf.scatter(isect, rng),
        }
    }
}
trait BsdfTrait: Debug + Send + Sync {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float;

    fn emission(&self, _isect: &Intersection) -> Spectrum {
        Spectrum::black()
    }

    // TODO: redesign by removing the Pdf trait?
    fn scatter(&self, isect: &Intersection, rng: &mut RandEngine) -> Option<ScatterRes>;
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

    fn scatter(&self, isect: &Intersection, _rng: &mut RandEngine) -> Option<ScatterRes> {
        let attenuation = self.texture.value(isect.uv, &isect.point);
        Some(ScatterRes {
            attenuation,
            scatter: ScatterType::Diffuse(SurfacePdf::Cosine(CosinePdf::new(isect.geo_normal))),
        })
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

    fn scatter(&self, isect: &Intersection, rng: &mut RandEngine) -> Option<ScatterRes> {
        let reflected = isect.ray.d.reflect(isect.geo_normal);
        let reflected = reflected.vec() + self.fuzz * rand_dir(rng).vec();
        if reflected.dot(&isect.geo_normal) <= 0. {
            return None;
        }
        let ray = Ray::new(isect.point, WorldDir::from_vec(reflected), isect.ray.time);
        Some(ScatterRes {
            attenuation: self.albedo,
            scatter: ScatterType::Specular(ray),
        })
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Dielectric {
    pub refraction_index: Float,
}

impl Dielectric {
    pub fn new(refraction_index: Float) -> Self {
        Self { refraction_index }
    }
}

impl BsdfTrait for Dielectric {
    fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
        0. // not used
    }

    fn scatter(&self, isect: &Intersection, rng: &mut RandEngine) -> Option<ScatterRes> {
        let attenuation = Spectrum::from_rgb(1., 1., 1.);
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
        Some(ScatterRes {
            attenuation,
            scatter: ScatterType::Specular(ray),
        })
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

    fn scatter(&self, isect: &Intersection, _rng: &mut RandEngine) -> Option<ScatterRes> {
        let attenuation = self.reflectance.value(isect.uv, &isect.point);
        // let pdf = FRAC_1_PI / 4.;
        let scatter = ScatterType::Diffuse(SurfacePdf::Sphere(SpherePdf));
        Some(ScatterRes {
            attenuation,
            scatter,
        })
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

    fn emission(&self, isect: &Intersection) -> Spectrum {
        if !isect.front_face {
            Spectrum::black()
        } else {
            self.texture.value(isect.uv, &isect.point)
        }
    }

    fn scatter(&self, _isect: &Intersection, _rng: &mut RandEngine) -> Option<ScatterRes> {
        None
    }
}

// // Not physically correct, but very well known and still interesting
// #[derive(Debug, Clone)]
// pub struct Phong {
//     pub specular: Arc<dyn Texture>,
//     pub diffuse: Arc<dyn Texture>,
//     pub ambient: Arc<dyn Texture>,
//     pub alpha: Float,
// }
//
// impl BsdfTrait for Phong {
//     fn pdf(&self, _r_in: &Ray, _isect: &Intersection, _r_out: &Ray) -> Float {
//         todo!()
//     }
//
//     fn scatter(&self, isect: &Intersection, rng: &mut RandEngine) -> Option<ScatterRes> {
//         // let u = rng.random();
//         // if u < self.alpha
//         let diffuse = self.diffuse.value(isect.uv, &isect.point);
//         let specular = self.specular.value(isect.uv, &isect.point);
//         let diffuse = diffuse / FRAC_1_PI as WaveLenCnt;
//         // let cos_r_v = isect.
//         toDO: scatter attenuation depends on outgoing direction; so don't return that here. Instead
//         let attenuation = diffuse + specular;
//
//         Some(ScatterRes {
//             attenuation,
//             scatter: ScatterType::Diffuse(SurfacePdf::Cosine(CosinePdf::new(isect.geo_normal))),
//         })
//     }
// }

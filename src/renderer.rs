use crate::bsdf::ScatterType;
use crate::camera::RenderOpts;
use crate::common::Float;
use crate::object::Object;
use crate::pdf::{HittablePdf, MixturePdf, Pdf};
use crate::rand::RandEngine;
use crate::ray::Ray;
use crate::scene::Scene;
use crate::spectrum::Spectrum;
use rand::RngExt;

#[derive(Debug)]
pub struct Renderer<'a> {
    scene: &'a Scene,
    min_rr_depth: usize,
    max_depth: usize,
}

impl<'a> Renderer<'a> {
    pub fn new(scene: &'a Scene, opts: RenderOpts) -> Self {
        let min_rr_depth = opts.min_rr_depth;
        let max_depth = opts.max_depth;
        Self {
            scene,
            min_rr_depth,
            max_depth,
        }
    }

    pub fn trace(&self, ray: &Ray, depth: usize, rr_p: Float, rng: &mut RandEngine) -> Spectrum {
        let isect = self.scene.intersect(ray).unwrap_or_else(|| {
            self.scene
                .env_map
                .intersect(ray, (0. ..=Float::INFINITY).into())
                .unwrap()
        });
        let emission = isect.bsdf.emission(&isect);
        if depth >= self.max_depth {
            return emission;
        }
        let factor = if depth < self.min_rr_depth {
            1.
        } else if rng.random_bool(rr_p) {
            1. / rr_p
        } else {
            // TODO: Could also return a "guess", as long as we subtract that from the non-terminated case
            // it's still unbiased
            return emission;
        };
        let Some(res) = isect.bsdf.scatter(&isect, rng) else {
            return emission;
        };

        let surface_pdf = match res.scatter {
            ScatterType::Specular(ray) => {
                return res.attenuation * self.trace(&ray, depth + 1, rr_p, rng) * factor;
            }
            ScatterType::Diffuse(pdf) => pdf,
        };
        let light_pdf = HittablePdf::new(&self.scene.lights, isect.point, ray.time);
        let mixture_pdf = MixturePdf::new(&light_pdf, &surface_pdf);
        let (dir, pdf_value) = mixture_pdf.generate(rng);
        let scattered = Ray::new(isect.point, dir, ray.time);
        // let pdf_value = mixture_pdf.value(dir);
        let scattering_pdf = isect.bsdf.pdf(ray, &isect, &scattered);
        let sample_color = self.trace(&scattered, depth + 1, rr_p, rng);
        let from_scatter =
            res.attenuation * (scattering_pdf * factor) * sample_color * (1. / pdf_value + 1e-8);
        emission + from_scatter
    }
}

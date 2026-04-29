use crate::bsdf::{BsdfTrait, ScatterType};
use crate::camera::{DebugInfo, RenderOpts};
use crate::common::{Float, dir_to_rgb};
use crate::geo::IsectCtxt;
use crate::object::Object;
use crate::pdf::{HittablePdf, MixturePdf, Pdf, SpherePdf, SurfacePdf};
use crate::ray::Ray;
use crate::scene::Scene;
use crate::spectrum::{Spectrum, WaveLenCnt};
use rand::RngExt;

#[derive(Debug)]
pub struct Renderer<'a> {
    scene: &'a Scene,
    min_rr_depth: usize,
    min_rr_prob: Float,
    max_depth: usize,
    sample_lights: bool,
    sample_bsdf: bool,
    debug_info: DebugInfo,
}

impl<'a> Renderer<'a> {
    pub fn new(scene: &'a Scene, opts: RenderOpts) -> Self {
        let min_rr_depth = opts.min_rr_depth;
        let max_depth = opts.max_depth;
        Self {
            scene,
            min_rr_depth,
            min_rr_prob: opts.min_rr_prob,
            max_depth,
            sample_lights: opts.sample_lights,
            sample_bsdf: opts.sample_bsdf,
            debug_info: opts.debug_info,
        }
    }

    // TODO: Path regularization?
    pub fn trace<'b>(&'a self, mut ray: Ray, ctxt: &'b mut IsectCtxt<'a>) -> Spectrum
    where
        'a: 'b,
    {
        let mut depth = 0;
        let mut beta = Spectrum::white();
        let mut res = Spectrum::black();
        let camera_ray = ray.clone();
        loop {
            if beta.is_black() {
                break;
            }
            let isect = self.scene.intersect(&ray, ctxt).unwrap_or_else(|| {
                self.scene
                    .env_map
                    .intersect(&ray, (0. ..=Float::INFINITY).into(), ctxt)
                    .unwrap()
            });
            let emission = isect.bsdf.emission(&isect, depth);
            match self.debug_info {
                DebugInfo::None | DebugInfo::ShowAABBs => res += emission * beta,
                DebugInfo::NumBounces => {}
                DebugInfo::NumAABBIntersections => res += Spectrum::repeat(isect.debug_cnt),
                DebugInfo::GeoNormals => {
                    res = dir_to_rgb(isect.geo_normal.0);
                    break;
                }
                DebugInfo::ShadingNormals => {
                    res = dir_to_rgb(isect.shading_normal.0);
                    break;
                }
                DebugInfo::DistanceToCam => {
                    res = Spectrum::repeat((isect.point - ray.o).norm() as WaveLenCnt);
                    break;
                }
            }
            if depth >= self.max_depth {
                break;
            }
            if depth >= self.min_rr_depth {
                // TODO: Different clamp bounds?
                let rr_p = (beta.0.max() as Float).clamp(self.min_rr_prob, 1.);
                if ctxt.rng.random_bool(rr_p as f64) {
                    beta *= 1. / rr_p;
                } else {
                    // TODO: Could also return a "guess", as long as we subtract that from the non-terminated case it's still unbiased
                    break;
                }
            }
            depth += 1;
            let scatter_type = isect.bsdf.scatter_type(&isect, &mut ctxt.rng);

            let mut surface_pdf = match scatter_type {
                ScatterType::Specular(new_ray) => {
                    let Some(new_ray) = new_ray else {
                        break;
                    };
                    beta *= isect.bsdf.eval(&isect, ray.d, new_ray.d);
                    ray = new_ray;
                    continue;
                }
                ScatterType::Diffuse(pdf) => pdf,
            };
            if !self.sample_bsdf {
                // surface_pdf = SurfacePdf::CosinePdf(CosinePdf::new(isect.shading_normal));
                surface_pdf = SurfacePdf::SpherePdf(SpherePdf);
            }
            let (dir, sampled_pdf) = if self.sample_lights {
                let light_pdf = HittablePdf::new(&self.scene.lights, isect.point, ray.time);
                let mixture_pdf = MixturePdf::new(&surface_pdf, &light_pdf);
                mixture_pdf.generate(ctxt)
            } else {
                surface_pdf.generate(ctxt)
            };
            let scattered = isect.spawn_ray(dir);
            // let scattering_pdf = isect.bsdf.pdf(&ray, &isect, &scattered);
            let bsdf_pdf = surface_pdf.value(scattered.d, ctxt);
            let eval = isect.bsdf.eval(&isect, ray.d, scattered.d);
            beta *= eval * (bsdf_pdf / (sampled_pdf + 1e-9));
            ray = scattered;
        }
        if self.debug_info == DebugInfo::NumBounces {
            res = Spectrum::repeat(depth as WaveLenCnt);
        } else if self.debug_info == DebugInfo::ShowAABBs {
            if self.scene.intersect_bb_edge(&camera_ray) {
                res += Spectrum::from_rgb(1., 0., 0.);
            }
        }
        res
    }
}

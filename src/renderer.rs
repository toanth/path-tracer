use crate::bsdf::ScatterType;
use crate::camera::{DebugInfo, RenderOpts};
use crate::common::Float;
use crate::geo::IsectCtxt;
use crate::object::Object;
use crate::pdf::{HittablePdf, MixturePdf, Pdf};
use crate::ray::Ray;
use crate::scene::Scene;
use crate::spectrum::{Spectrum, WaveLenCnt};
use rand::RngExt;

#[derive(Debug)]
pub struct Renderer<'a> {
    scene: &'a Scene,
    min_rr_depth: usize,
    max_depth: usize,
    debug_info: DebugInfo,
}

impl<'a> Renderer<'a> {
    pub fn new(scene: &'a Scene, opts: RenderOpts) -> Self {
        let min_rr_depth = opts.min_rr_depth;
        let max_depth = opts.max_depth;
        Self {
            scene,
            min_rr_depth,
            max_depth,
            debug_info: opts.debug_info,
        }
    }

    // TODO: Path regularization?
    pub fn trace(&self, mut ray: Ray, ctxt: &mut IsectCtxt) -> Spectrum {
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
            let emission = isect.bsdf.emission(&isect);
            match self.debug_info {
                DebugInfo::None | DebugInfo::ShowAABBs => res += emission * beta,
                DebugInfo::NumBounces => {}
                DebugInfo::NumAABBIntersections => res += Spectrum::repeat(isect.debug_cnt),
                DebugInfo::Normals => {
                    res = Spectrum::from_rgb_float(
                        isect.normal.x + 1.,
                        isect.normal.y + 1.,
                        isect.normal.z + 1.,
                    ) * 0.5;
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
                let rr_p = (beta.0.max() as Float).clamp(0.01, 1.);
                if ctxt.rng.random_bool(rr_p as f64) {
                    beta *= 1. / rr_p;
                } else {
                    // TODO: Could also return a "guess", as long as we subtract that from the non-terminated case it's still unbiased
                    break;
                }
            }
            depth += 1;
            let Some(res) = isect.bsdf.scatter(&isect, &mut ctxt.rng) else {
                break;
            };

            beta *= res.attenuation;
            let surface_pdf = match res.scatter {
                ScatterType::Specular(new_ray) => {
                    ray = new_ray;
                    continue;
                }
                ScatterType::Diffuse(pdf) => pdf,
            };
            let light_pdf = HittablePdf::new(&self.scene.lights, isect.point, ray.time);
            let mixture_pdf = MixturePdf::new(&light_pdf, &surface_pdf);
            let (dir, pdf_value) = mixture_pdf.generate(ctxt);
            // TODO: offset along the normal, adjusted by normal direction. Something like
            // `if dir.dot(&normal) < 0 { normal *= -1.; } let p = p + normal * SMALL_FACTOR; Can then remove min_t value
            let scattered = Ray::new(isect.point, dir, ray.time);
            // let pdf_value = mixture_pdf.value(dir);
            let scattering_pdf = isect.bsdf.pdf(&ray, &isect, &scattered);
            beta *= scattering_pdf / (pdf_value + 1e-9);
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

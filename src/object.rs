use crate::bsdf::{Bsdf, DiffuseLight};
use crate::common::{Degree, FRAC_1_PI, Float, Interval, Vec3, degrees_to_radians};
use crate::geo::{AABB, IsectCtxt, Normal, Pos, Uv, WorldDir, WorldVec};
use crate::intersection::Intersection;
use crate::rand::rand_dir;
use crate::ray::Ray;
use crate::spectrum::Spectrum;
use crate::texture::{SkyboxTexture, SolidColor, Texture, TextureStore};
use crate::triangle::TriangleMesh;
use rand::prelude::IndexedRandom;
use std::fmt::Debug;
use std::sync::Arc;

pub trait Object: Debug + Send + Sync {
    fn bbox(&self, _meshes: &[TriangleMesh]) -> AABB;

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        _ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>>;

    fn pdf_value(&self, _ray: &Ray, _ctxt: &mut IsectCtxt<'_>) -> Float {
        0.
    }

    fn sample_dir_from(&self, _origin: &Pos, _time: Float, _ctxt: &mut IsectCtxt) -> WorldDir {
        WorldDir::normalize(1., 0., 0.)
    }
}

#[derive(Debug, Clone)]
pub struct EnvMap {
    bsdf: Bsdf, // currently always diffuse light
    bbox: AABB,
}

impl EnvMap {
    pub fn new(texture: Texture) -> Self {
        let bsdf = Bsdf::DiffuseLight(DiffuseLight::new(texture));
        let bbox = AABB::everything();
        Self { bsdf, bbox }
    }
    pub fn uniform(color: Spectrum, store: &mut TextureStore) -> Self {
        Self::new(SolidColor::new(color, store))
    }
    pub fn skybox() -> Self {
        Self::new(Arc::new(SkyboxTexture))
    }
}
impl Object for EnvMap {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect(
        &self,
        ray: &Ray,
        _valid_t: Interval,
        ctxt: &mut IsectCtxt,
    ) -> Option<Intersection<'_>> {
        let t = Float::INFINITY;
        let p = Pos::from(ray.d.vec());
        let r = FRAC_1_PI * p.z.clamp(-1., 1.).acos() / (p.x * p.x + p.y * p.y + 1e-6).sqrt();
        let uv = Uv::new(p.x * r / 2. + 0.5, p.y * r / 2. + 0.5);
        debug_assert!(
            (0. ..=1.).contains(&uv[0]) && (0. ..=1.).contains(&uv[0]),
            "{uv} {r} {p}"
        );
        Some(Intersection::new(
            ray.clone(),
            t,
            p,
            Normal::from_vec(-p.coords),
            uv,
            &self.bsdf,
            ctxt.bsdf_opts,
        ))
    }

    fn pdf_value(&self, _ray: &Ray, _ctxt: &mut IsectCtxt) -> Float {
        1.
    }

    fn sample_dir_from(&self, _origin: &Pos, _time: Float, ctxt: &mut IsectCtxt) -> WorldDir {
        rand_dir(&mut ctxt.rng)
    }
}

#[derive(Debug)]
pub struct Translate {
    offset: WorldVec,
    bbox: AABB,
    object: Arc<dyn Object>,
}

impl Translate {
    pub fn new(offset: WorldVec, object: Arc<dyn Object>, m: &[TriangleMesh]) -> Self {
        let bbox = object.bbox(m) + offset.0;
        Self {
            offset,
            bbox,
            object,
        }
    }
}

impl Object for Translate {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let ray = Ray::new(ray.o - self.offset.0, ray.d, ray.time);
        let mut res = self.object.intersect(&ray, valid_t, ctxt);
        if let Some(isect) = &mut res {
            isect.point += self.offset.0;
        }
        res
    }
}

// TODO: Replace this and Translate with matrices
#[derive(Debug)]
pub struct Rotate /*<const AXIS: Axis>*/ {
    bbox: AABB,
    object: Arc<dyn Object>,
    cos_theta: Float,
    sin_theta: Float,
}

impl Rotate /*<AXIS>*/ {
    pub fn new(angle: Degree, object: Arc<dyn Object>, m: &[TriangleMesh]) -> Self {
        let radians = degrees_to_radians(angle.0);
        let sin_theta = radians.sin();
        let cos_theta = radians.cos();
        let bbox = object.bbox(m);

        let mut min = Vec3::new(Float::INFINITY, Float::INFINITY, Float::INFINITY);
        let mut max = Vec3::new(-Float::INFINITY, -Float::INFINITY, -Float::INFINITY);

        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let ii = i as Float;
                    let jj = j as Float;
                    let kk = k as Float;
                    let x = ii * bbox.x().last + (1. - ii) * bbox.x().start;
                    let y = jj * bbox.y().last + (1. - jj) * bbox.y().start;
                    let z = kk * bbox.z().last + (1. - kk) * bbox.z().start;

                    let new_x = cos_theta * x + sin_theta * z;
                    let new_z = -sin_theta * x + cos_theta * z;

                    let tester = Vec3::new(new_x, y, new_z);
                    for c in 0..3 {
                        min[c] = min[c].min(tester[c]);
                        max[c] = max[c].max(tester[c]);
                    }
                }
            }
        }
        let bbox = AABB::new(Pos::from(min), Pos::from(max));
        Self {
            bbox,
            object,
            cos_theta,
            sin_theta,
        }
    }

    fn transform(&self, vec: Vec3) -> Vec3 {
        Vec3::new(
            self.cos_theta * vec.x - self.sin_theta * vec.z,
            vec.y,
            self.sin_theta * vec.x + self.cos_theta * vec.z,
        )
    }
    fn transform_inv(&self, vec: Vec3) -> Vec3 {
        Vec3::new(
            self.cos_theta * vec.x + self.sin_theta * vec.z,
            vec.y,
            -self.sin_theta * vec.x + self.cos_theta * vec.z,
        )
    }
}

impl Object for Rotate /*<AXIS>*/ {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let origin = Pos::from(self.transform(ray.o.coords));
        let direction = self.transform(ray.d.vec());
        let ray = Ray::new(origin, WorldDir::unchecked(direction), ray.time);
        let mut res = self.object.intersect(&ray, valid_t, ctxt);
        if let Some(isect) = &mut res {
            isect.point = Pos::from(self.transform_inv(isect.point.coords));
            let normal = self.transform_inv(isect.geo_normal.vec());
            // normal.dbg_assert_normalized();
            // isect.normal = WorldDir::unchecked(normal);
            isect.geo_normal = Normal::from_vec(normal);
            isect.shading_normal = Normal::from_vec(self.transform_inv(isect.shading_normal.vec()));
        }
        res
    }
}

// Only meant to be used for a small number of objects
#[derive(Debug)]
pub struct ObjList {
    pub objects: Vec<Arc<dyn Object>>,
    pub bbox: AABB,
}

impl ObjList {
    pub fn new(objects: Vec<Arc<dyn Object>>, m: &[TriangleMesh]) -> Self {
        let bbox = AABB::for_all(&objects, m);
        Self { objects, bbox }
    }

    pub fn single(object: Arc<dyn Object>, m: &[TriangleMesh]) -> Self {
        Self::new(vec![object], m)
    }
}

impl Object for ObjList {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        mut valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mut res = None;
        for obj in &self.objects {
            if let Some(isect) = obj.intersect(ray, valid_t.clone(), ctxt) {
                debug_assert!(valid_t.last >= isect.t);
                valid_t.last = isect.t;
                res = Some(isect);
            }
        }
        res
    }

    fn pdf_value(&self, ray: &Ray, ctxt: &mut IsectCtxt<'_>) -> Float {
        let weight = 1. / self.objects.len() as Float;
        self.objects
            .iter()
            .map(|o| o.pdf_value(ray, ctxt))
            .sum::<Float>()
            * weight
    }

    fn sample_dir_from(&self, origin: &Pos, time: Float, ctxt: &mut IsectCtxt) -> WorldDir {
        self.objects
            .choose(&mut ctxt.rng)
            .unwrap()
            .sample_dir_from(origin, time, ctxt)
    }
}

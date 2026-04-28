use crate::bsdf::Bsdf;
use crate::common::{Float, Interval, Vec3};
use crate::geo::{AABB, INF_RAY, IsectCtxt, Normal, Pos, Uv, WorldDir, WorldVec};
use crate::instance::Instance;
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use crate::triangle::TriangleMesh;
use rand::RngExt;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Quad {
    q: Pos,
    u: WorldVec,
    v: WorldVec,
    normal: Normal,
    w: WorldVec,
    d: Float,
    bbox: AABB,
    area: Float,
    bsdf: Bsdf,
}

impl Quad {
    pub fn new(q: Pos, u: WorldVec, v: WorldVec, bsdf: Bsdf) -> Self {
        let n = u.cross(&v);
        let normal = Normal::from_vec(n);
        let d = q.coords.dot(&normal);
        let w = WorldVec(n / n.dot(&n));
        let diag1 = AABB::new(q, q + u.0 + v.0);
        let diag2 = AABB::new(q + u.0, q + v.0);
        let area = n.norm();
        let bbox = AABB::bounding(&diag1, &diag2).expand(1e-4);
        Self {
            q,
            u,
            v,
            normal,
            w,
            d,
            bbox,
            area,
            bsdf,
        }
    }

    fn interior_coords(&self, a: Float, b: Float) -> Option<Uv> {
        let unit_interval = Interval::from(0. ..=1.);
        if !unit_interval.contains(&a) || !unit_interval.contains(&b) {
            return None;
        }
        Some(Uv::new(a, b))
    }

    fn isect_impl(
        &self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &IsectCtxt,
    ) -> Option<Intersection<'_>> {
        let denom = self.normal.dot(&ray.d);
        if denom.abs() < 1e-8 {
            return None;
        }
        let t = (self.d - self.normal.dot(&ray.o.coords)) / denom;
        if !valid_t.contains(&t) {
            return None;
        }
        let point = ray.at(t);
        let vec = point - self.q;
        let alpha = self.w.dot(&vec.cross(&self.v.0));
        let beta = self.w.dot(&self.u.cross(&vec));
        let uv = self.interior_coords(alpha, beta)?;
        Some(Intersection::new(
            ray.clone(),
            t,
            point,
            self.normal,
            uv,
            &self.bsdf,
            ctxt.bsdf_opts,
        ))
    }
}

impl Object for Quad {
    fn bbox(&self, _m: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect(
        &self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt,
    ) -> Option<Intersection<'_>> {
        self.isect_impl(ray, valid_t, ctxt)
    }

    fn pdf_value(&self, ray: &Ray, ctxt: &mut IsectCtxt<'_>) -> Float {
        let Some(isect) = self.isect_impl(&ray, INF_RAY, ctxt) else {
            return 0.0;
        };
        let dist_sq = isect.t * isect.t;
        let cosine = ray.d.dot(&isect.geo_normal).abs();
        dist_sq / (cosine * self.area) + 1e-8
    }

    fn sample_dir_from(&self, origin: &Pos, _time: Float, ctxt: &mut IsectCtxt) -> WorldDir {
        let p =
            self.q + ctxt.rng.random::<Float>() * self.u.0 + ctxt.rng.random::<Float>() * self.v.0;
        WorldDir::from_vec(p - origin)
    }
}

pub fn make_box(a: Pos, b: Pos, bsdf: Bsdf) -> Instance {
    let mut sides: Vec<Arc<dyn Object>> = vec![];
    let bbox = AABB::new(a, b);
    let min = bbox.min();
    let max = bbox.max();
    let dx = Vec3::new(max.x - min.x, 0., 0.);
    let dy = Vec3::new(0., max.y - min.y, 0.);
    let dz = Vec3::new(0., 0., max.z - min.z);

    sides.push(Arc::new(Quad::new(
        Pos::new(min.x, min.y, max.z),
        WorldVec(dx),
        WorldVec(dy),
        bsdf.clone(),
    ))); // front
    sides.push(Arc::new(Quad::new(
        Pos::new(max.x, min.y, max.z),
        WorldVec(-dz),
        WorldVec(dy),
        bsdf.clone(),
    ))); // right
    sides.push(Arc::new(Quad::new(
        Pos::new(max.x, min.y, min.z),
        WorldVec(-dx),
        WorldVec(dy),
        bsdf.clone(),
    ))); // back
    sides.push(Arc::new(Quad::new(
        Pos::new(min.x, min.y, min.z),
        WorldVec(dz),
        WorldVec(dy),
        bsdf.clone(),
    ))); // left
    sides.push(Arc::new(Quad::new(
        Pos::new(min.x, max.y, max.z),
        WorldVec(dx),
        WorldVec(-dz),
        bsdf.clone(),
    ))); // top
    sides.push(Arc::new(Quad::new(
        Pos::new(min.x, min.y, min.z),
        WorldVec(dx),
        WorldVec(dz),
        bsdf.clone(),
    ))); // bottom
    Instance::new(sides, &[])
}

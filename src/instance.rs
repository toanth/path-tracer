use crate::bvh::BVH;
use crate::common::Interval;
use crate::geo::{AABB, IsectCtxt};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use crate::triangle::TriangleMesh;
use std::sync::Arc;

#[derive(Debug)]
pub struct Instance {
    bvh: BVH,
}

impl Instance {
    pub fn new(contained: Vec<Arc<dyn Object>>, m: &[TriangleMesh]) -> Self {
        Self {
            bvh: BVH::new(contained, m),
        }
    }
}

impl Object for Instance {
    fn bbox(&self, m: &[TriangleMesh]) -> AABB {
        self.bvh.bbox(m)
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        self.bvh.intersect(ray, valid_t, ctxt)
    }
}

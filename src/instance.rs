use crate::bvh::BVH;
use crate::common::Interval;
use crate::geo::{AABB, IsectCtxt};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use std::sync::Arc;

#[derive(Debug)]
pub struct Instance {
    bvh: BVH,
}

impl Instance {
    pub fn new(contained: Vec<Arc<dyn Object>>) -> Self {
        Self {
            bvh: BVH::new(contained),
        }
    }
}

impl Object for Instance {
    fn bbox(&self) -> &AABB {
        &self.bvh.bbox()
    }

    fn intersect(
        &self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt,
    ) -> Option<Intersection<'_>> {
        self.bvh.intersect(ray, valid_t, ctxt)
    }
}

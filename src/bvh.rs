use crate::bsdf::Bsdf;
use crate::bvh::BVHNodeImpl::{Inner, Leaf};
use crate::common::{Float, Interval};
use crate::geo::{AABB, Pos, compare_min};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use std::sync::Arc;

// TODO: Store nodes in Vec/Slotmap?
#[derive(Debug)]
struct BVHNodeInner {
    left: Box<BVHNode>,
    right: Box<BVHNode>,
}

#[derive(Debug)]
struct BVHNodeLeaf {
    start: u32,
    end: u32,
}

#[derive(Debug)]
enum BVHNodeImpl {
    Leaf(BVHNodeLeaf),
    Inner(BVHNodeInner),
}

#[derive(Debug)]
struct BVHNode {
    bbox: AABB,
    nested: BVHNodeImpl,
}

const _: () = assert!(size_of::<usize>() == size_of::<Box<BVHNode>>());
const _: () = assert!(size_of::<AABB>() == 6 * size_of::<Float>());
const _: () = assert!(size_of::<BVHNodeImpl>() == 2 * size_of::<usize>());
const _: () = assert!(size_of::<usize>() * 2 + size_of::<AABB>() == size_of::<BVHNode>());

const LEAF_SIZE: usize = 4;

impl BVHNode {
    pub fn new(objects: &mut [Arc<dyn Object>], offset: u32) -> Self {
        debug_assert!(!objects.is_empty());
        let bbox = AABB::for_all(objects);
        if objects.len() <= LEAF_SIZE {
            let leaf = BVHNodeLeaf {
                start: offset,
                end: objects.len() as u32 + offset,
            };
            BVHNode {
                bbox,
                nested: Leaf(leaf),
            }
        } else {
            let axis = bbox.longest_axis();
            objects.sort_by(&mut |a: &Arc<dyn Object>, b: &Arc<dyn Object>| {
                compare_min(&a.bbox(), &b.bbox(), axis)
            });
            let mid = objects.len() / 2;
            let left = Self::new(&mut objects[..mid], offset);
            let right = Self::new(&mut objects[mid..], offset + mid as u32);
            let bbox = AABB::bounding(&left.bbox, &right.bbox);
            let inner = BVHNodeInner {
                left: Box::new(left),
                right: Box::new(right),
            };
            BVHNode {
                bbox,
                nested: Inner(inner),
            }
        }
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        mut valid_t: Interval,
        objects: &'a [Arc<dyn Object>],
    ) -> Option<Intersection<'a>> {
        if !self.bbox.hit(ray, valid_t) {
            return None;
        }
        match &self.nested {
            Inner(inner) => {
                if let Some(res) = inner.left.intersect(ray, valid_t.clone(), objects) {
                    debug_assert!(res.t <= valid_t.last);
                    valid_t.last = res.t;
                    inner.right.intersect(ray, valid_t, objects).or(Some(res))
                } else {
                    inner.right.intersect(ray, valid_t, objects)
                }
            }
            Leaf(leaf) => {
                let mut res = None;
                for obj in &objects[leaf.start as usize..leaf.end as usize] {
                    if let Some(isect) = obj.intersect(ray, valid_t.clone()) {
                        debug_assert!(valid_t.last >= isect.t);
                        valid_t.last = isect.t;
                        res = Some(isect);
                    }
                }
                res
            }
        }
    }
}

#[derive(Debug)]
pub struct BVH {
    // Arc instead of Box to implement ObjList without unsafe
    objects: Vec<Arc<dyn Object>>,
    root: BVHNode,
}

impl BVH {
    pub fn new(mut objects: Vec<Arc<dyn Object>>) -> Self {
        let root = BVHNode::new(&mut objects, 0);
        for o in &objects {
            debug_assert!(root.bbox.includes(o.bbox()));
        }
        Self { objects, root }
    }

    pub fn empty() -> Self {
        Self {
            objects: Vec::new(),
            root: BVHNode {
                bbox: AABB::new(Pos::origin(), Pos::origin()),
                nested: Leaf(BVHNodeLeaf { start: 0, end: 0 }),
            },
        }
    }

    #[allow(unused)]
    pub fn dbg_intersect_slow(&self, ray: &Ray, valid_t: Interval) -> Option<Intersection<'_>> {
        let mut isect: Option<Intersection> = None;
        for o in &self.objects {
            if let Some(res) = o.intersect(ray, valid_t) {
                if isect.as_ref().is_none_or(|i| i.t > res.t) {
                    isect = Some(res);
                }
            }
        }
        isect
    }
}

impl Object for BVH {
    fn bbox(&self) -> &AABB {
        &self.root.bbox
    }

    fn intersect(&self, ray: &Ray, valid_t: Interval) -> Option<Intersection<'_>> {
        // return self.dbg_intersect_slow(ray, valid_t);
        self.root.intersect(ray, valid_t, &self.objects)
    }

    fn bsdf(&self) -> &dyn Bsdf {
        todo!()
    }
}

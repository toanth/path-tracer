use crate::bsdf::Bsdf;
use crate::bvh::BVHNodeImpl::{Inner, Leaf};
use crate::common::{Float, Interval, IntervalTrait};
use crate::geo::{AABB, Axis, Pos, compare_mid};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use itertools::Itertools;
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
        if objects.len() <= LEAF_SIZE {
            let bbox = AABB::for_all(objects);
            let leaf = BVHNodeLeaf {
                start: offset,
                end: objects.len() as u32 + offset,
            };
            BVHNode {
                bbox,
                nested: Leaf(leaf),
            }
        } else {
            let mid = Self::partition(objects);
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

    fn partition(objects: &mut [Arc<dyn Object>]) -> usize {
        let bbox = objects
            .iter()
            .fold(AABB::invalid(), |bbox, o| bbox.grow_to(o.bbox().center()));
        debug_assert!(objects.len() > LEAF_SIZE);
        let axis = bbox.longest_axis();
        objects.sort_by(|a, b| {
            a.bbox()
                .axis(axis)
                .mid()
                .total_cmp(&b.bbox().axis(axis).mid())
        });
        #[derive(Copy, Clone)]
        struct BucketInfo {
            count: usize,
            bbox: AABB,
            end_idx: usize,
        }
        const NUM_BUCKETS: usize = 12;
        let mut buckets = [BucketInfo {
            count: 0,
            bbox: AABB::invalid(),
            end_idx: 0,
        }; NUM_BUCKETS];

        for (i, o) in objects.iter().enumerate() {
            let b =
                (bbox.axis(axis).rel_t(o.bbox().axis(axis).mid()) * NUM_BUCKETS as Float) as usize;
            debug_assert!(b >= 0 && b <= NUM_BUCKETS, "{b}");
            let b = b.min(NUM_BUCKETS - 1);
            buckets[b].count += 1;
            buckets[b].bbox = AABB::bounding(&buckets[b].bbox, o.bbox());
            buckets[b].end_idx = buckets[b].end_idx.max(i);
        }
        // TODO: Prefix and suffix array for O(n) instead of O(n^2) runtime (where n is NUM_BUCKETS) and increase NUM_BUCKETS to smth like 64
        let f = |buckets: &[BucketInfo]| {
            buckets
                .iter()
                .copied()
                .reduce(|a, b| BucketInfo {
                    count: a.count + b.count,
                    bbox: AABB::bounding(&a.bbox, &b.bbox),
                    end_idx: a.end_idx,
                })
                .unwrap()
        };
        debug_assert!(
            buckets
                .iter()
                .map(|b| b.end_idx)
                .filter(|&i| i != 0)
                .is_sorted()
        );
        let mut min_cost = Float::INFINITY;
        let mut best_split = 0;
        for split_after in 0..NUM_BUCKETS - 1 {
            let left = f(&buckets[..=split_after]);
            let right = f(&buckets[split_after + 1..]);
            let cost = left.count as Float * left.bbox.surface_area()
                + right.count as Float * right.bbox.surface_area();
            if cost < min_cost {
                min_cost = cost;
                best_split = split_after;
            }
        }
        buckets[best_split].end_idx + 1
        // let axis = bbox.longest_axis();
        // objects.sort_by(&mut |a: &Arc<dyn Object>, b: &Arc<dyn Object>| {
        //     compare_mid(&a.bbox(), &b.bbox(), axis)
        // });
        // let mid = objects.len() / 2;
        // mid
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

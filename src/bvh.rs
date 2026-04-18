use crate::common::{Float, Interval, IntervalTrait};
use crate::geo::AABB;
use crate::intersection::Intersection;
use crate::object::Object;
use crate::rand::RandEngine;
use crate::ray::Ray;
use std::sync::Arc;

#[derive(Debug)]
struct BuildBVHNodeInner {
    left: Box<BuildBVHNode>,
    right: Box<BuildBVHNode>,
}

#[derive(Debug, Copy, Clone)]
struct BVHNodeLeaf {
    start: u32,
    end: u32,
}

#[derive(Debug)]
enum BuildBVHNodeImpl {
    Leaf(BVHNodeLeaf),
    Inner(BuildBVHNodeInner),
}

#[derive(Debug)]
struct BuildBVHNode {
    bbox: AABB,
    nested: BuildBVHNodeImpl,
}

#[derive(Debug)]
struct FlattenedBVHInner {
    right: u32,
}

#[derive(Debug)]
enum FlattenedBVHNodeImpl {
    Leaf(BVHNodeLeaf),
    Inner(FlattenedBVHInner),
}

#[derive(Debug)]
struct BVHNode {
    bbox: AABB,
    nested: FlattenedBVHNodeImpl,
}

const _: () = assert!(size_of::<AABB>() == 6 * size_of::<Float>());
const _: () = assert!(size_of::<FlattenedBVHNodeImpl>() == 3 * size_of::<u32>()); // TODO: Improve
const _: () =
    assert!(size_of::<usize>() + size_of::<Float>() + size_of::<AABB>() == size_of::<BVHNode>());

const LEAF_SIZE: usize = 4;

impl BuildBVHNode {
    fn new(objects: &mut [Arc<dyn Object>], offset: u32) -> Self {
        debug_assert!(!objects.is_empty());
        if objects.len() <= LEAF_SIZE {
            let bbox = AABB::for_all(objects);
            debug_assert!(bbox.volume() > 0., "{objects:?}");
            let leaf = BVHNodeLeaf {
                start: offset,
                end: offset + objects.len() as u32,
            };
            BuildBVHNode {
                bbox,
                nested: BuildBVHNodeImpl::Leaf(leaf),
            }
        } else {
            let mid = Self::partition(objects);
            let left = Self::new(&mut objects[..mid], offset);
            let right = Self::new(&mut objects[mid..], offset + mid as u32);
            let bbox = AABB::bounding(&left.bbox, &right.bbox);
            debug_assert!(objects.iter().all(|o| bbox.includes(o.bbox())));
            let inner = BuildBVHNodeInner {
                left: Box::new(left),
                right: Box::new(right),
            };
            BuildBVHNode {
                bbox,
                nested: BuildBVHNodeImpl::Inner(inner),
            }
        }
    }

    /// Partitions according to the surface area heuristic (SAH)
    // TODO: Doesn't seem to work too well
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

    fn flatten(&self, arr: &mut Vec<BVHNode>) {
        match &self.nested {
            &BuildBVHNodeImpl::Leaf(leaf) => arr.push(BVHNode {
                bbox: self.bbox,
                nested: FlattenedBVHNodeImpl::Leaf(leaf),
            }),
            BuildBVHNodeImpl::Inner(inner) => {
                let idx = arr.len();
                let node = BVHNode {
                    bbox: self.bbox,
                    nested: FlattenedBVHNodeImpl::Inner(FlattenedBVHInner { right: u32::MAX }),
                };
                arr.push(node);
                inner.left.flatten(arr);
                let right = arr.len() as u32;
                match &mut arr[idx].nested {
                    FlattenedBVHNodeImpl::Leaf(_) => unreachable!(),
                    FlattenedBVHNodeImpl::Inner(inner) => {
                        inner.right = right;
                    }
                }
                inner.right.flatten(arr);
            }
        }
    }
}

impl BVHNode {
    fn intersect<'a>(
        ray: &Ray,
        mut valid_t: Interval,
        objects: &'a [Arc<dyn Object>],
        nodes: &'a [BVHNode],
        idx: usize,
        rng: &mut RandEngine,
    ) -> Option<Intersection<'a>> {
        let this = &nodes[idx];
        if !this.bbox.hit(ray, valid_t) {
            return None;
        }
        match &this.nested {
            FlattenedBVHNodeImpl::Inner(right) => {
                let left = idx + 1;
                if let Some(res) = Self::intersect(ray, valid_t.clone(), objects, nodes, left, rng)
                {
                    debug_assert!(res.t <= valid_t.last);
                    valid_t.last = res.t;
                    Self::intersect(ray, valid_t, objects, nodes, right.right as usize, rng)
                        .or(Some(res))
                } else {
                    Self::intersect(ray, valid_t, objects, nodes, right.right as usize, rng)
                }
            }
            FlattenedBVHNodeImpl::Leaf(leaf) => {
                let mut res = None;
                for obj in &objects[leaf.start as usize..leaf.end as usize] {
                    if let Some(isect) = obj.intersect(ray, valid_t.clone(), rng) {
                        this.dbg_assert_leaf_hit(obj, ray, valid_t, &isect);
                        valid_t.last = isect.t;
                        res = Some(isect);
                    }
                }
                res
            }
        }
    }

    fn dbg_assert_leaf_hit(
        &self,
        obj: &Arc<dyn Object>,
        ray: &Ray,
        valid_t: Interval,
        isect: &Intersection,
    ) {
        if !cfg!(debug_assertions) {
            return;
        }
        let bbox = obj.bbox();
        let hit = bbox.hit(ray, valid_t);
        let leaf_bb_hit = self.bbox.hit(ray, valid_t);
        let interior_ray = bbox.includes(&AABB::new(ray.o, isect.point));
        debug_assert!(
            hit || interior_ray,
            "{hit} {leaf_bb_hit} {interior_ray}\nbbox: {bbox:?}; intersection: {0};\nobj: {obj:?}\nleaf bbox: {1:?}\ndist to center: {2}\n{ray:?}\n{valid_t:?}",
            isect.point,
            self.bbox,
            (bbox.center() - isect.point).norm(),
        );
        debug_assert!(valid_t.last >= isect.t);
    }
}

#[derive(Debug)]
pub struct BVH {
    // Arc instead of Box to implement ObjList without unsafe
    objects: Vec<Arc<dyn Object>>,
    nodes: Vec<BVHNode>,
    bbox: AABB,
}

impl BVH {
    pub fn new(mut objects: Vec<Arc<dyn Object>>) -> Self {
        assert!(objects.len() < u32::MAX as usize);
        let root = BuildBVHNode::new(&mut objects, 0);
        for o in &objects {
            debug_assert!(root.bbox.includes(o.bbox()));
        }
        let bbox = root.bbox;
        let mut nodes = vec![];
        root.flatten(&mut nodes);
        Self {
            objects,
            nodes,
            bbox,
        }
    }

    pub fn empty() -> Self {
        Self {
            objects: Vec::new(),
            nodes: vec![BVHNode {
                bbox: AABB::invalid(),
                nested: FlattenedBVHNodeImpl::Leaf(BVHNodeLeaf { start: 0, end: 0 }),
            }],
            bbox: AABB::invalid(),
        }
    }

    #[allow(unused)]
    pub fn dbg_intersect_slow(
        &self,
        ray: &Ray,
        valid_t: Interval,
        rng: &mut RandEngine,
    ) -> Option<Intersection<'_>> {
        let mut isect: Option<Intersection> = None;
        for o in &self.objects {
            if let Some(res) = o.intersect(ray, valid_t, rng) {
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
        &self.bbox
    }

    fn intersect(
        &self,
        ray: &Ray,
        valid_t: Interval,
        rng: &mut RandEngine,
    ) -> Option<Intersection<'_>> {
        // return self.dbg_intersect_slow(ray, valid_t);
        BVHNode::intersect(ray, valid_t, &self.objects, &self.nodes, 0, rng)
    }
}

use crate::common::{Float, Interval, IntervalTrait};
use crate::geo::{AABB, Axis, IsectCtxt};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;
use crate::spectrum::WaveLenCnt;
use crate::triangle::TriangleMesh;
use arrayvec::ArrayVec;
use std::sync::Arc;

#[derive(Debug, Copy, Clone)]
struct BVHNodeLeaf {
    start: u32,
    end: u32,
}

#[derive(Debug)]
struct FlattenedBVHInner {
    right: u32,
    axis: Axis,
}

#[derive(Debug)]
enum BVHNodeImpl {
    Leaf(BVHNodeLeaf),
    Inner(FlattenedBVHInner),
}

#[derive(Debug)]
struct BVHNode {
    bbox: AABB,
    nested: BVHNodeImpl,
}

const _: () = assert!(size_of::<AABB>() == 6 * size_of::<Float>());
const _: () = assert!(size_of::<BVHNodeImpl>() == 3 * size_of::<u32>()); // TODO: Improve
const _: () =
    assert!(size_of::<usize>() + size_of::<Float>() + size_of::<AABB>() == size_of::<BVHNode>());

const LEAF_SIZE: usize = 4;

/// Partitions according to the surface area heuristic (SAH)
// TODO: Doesn't seem to work too well
fn partition(objects: &mut [Arc<dyn Object>], m: &[TriangleMesh]) -> (usize, Axis) {
    let bbox = objects
        .iter()
        .fold(AABB::invalid(), |bbox, o| bbox.grow_to(o.bbox(m).center()));
    debug_assert!(objects.len() > LEAF_SIZE);
    let axis = bbox.longest_axis();
    objects.sort_by(|a, b| {
        a.bbox(m)
            .axis(axis)
            .mid()
            .total_cmp(&b.bbox(m).axis(axis).mid())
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
        let b = (bbox.axis(axis).rel_t(o.bbox(m).axis(axis).mid()) * NUM_BUCKETS as Float) as usize;
        let b = b.min(NUM_BUCKETS - 1);
        buckets[b].count += 1;
        buckets[b].bbox = AABB::bounding(&buckets[b].bbox, &o.bbox(m));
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
    (buckets[best_split].end_idx + 1, axis)
    // let axis = bbox.longest_axis();
    // objects.sort_by(&mut |a: &Arc<dyn Object>, b: &Arc<dyn Object>| {
    //     compare_mid(&a.bbox(), &b.bbox(), axis)
    // });
    // let mid = objects.len() / 2;
    // (mid, axis)
}

impl BVHNode {
    fn build(
        objects: &mut [Arc<dyn Object>],
        nodes: &mut Vec<Self>,
        offset: u32,
        m: &[TriangleMesh],
    ) {
        debug_assert!(!objects.is_empty());
        if objects.len() <= LEAF_SIZE {
            let bbox = AABB::for_all(objects, m);
            debug_assert!(bbox.volume() > 0., "{objects:?}");
            let leaf = BVHNodeLeaf {
                start: offset,
                end: offset + objects.len() as u32,
            };
            nodes.push(Self {
                bbox,
                nested: BVHNodeImpl::Leaf(leaf),
            });
        } else {
            let (mid, axis) = partition(objects, m);
            let i = nodes.len();
            let this = Self {
                bbox: AABB::invalid(),
                nested: BVHNodeImpl::Inner(FlattenedBVHInner {
                    right: u32::MAX,
                    axis,
                }),
            };
            nodes.push(this);
            Self::build(&mut objects[..mid], nodes, offset, m);
            let right = nodes.len();
            let BVHNodeImpl::Inner(inner) = &mut nodes[i].nested else {
                unreachable!()
            };
            inner.right = right as u32;
            Self::build(&mut objects[mid..], nodes, offset + mid as u32, m);
            nodes[i].bbox = AABB::bounding(&nodes[i + 1].bbox, &nodes[right].bbox);
            debug_assert!(objects.iter().all(|o| nodes[i].bbox.includes(&o.bbox(m))));
        }
    }

    fn intersect<'a>(
        ray: &Ray,
        negative: [bool; 3],
        mut valid_t: Interval,
        objects: &'a [Arc<dyn Object>],
        nodes: &'a [BVHNode],
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mut vec = ArrayVec::<u32, 128>::new();
        let mut res = None;
        let mut idx = 0;
        let mut num_hits = 0;
        loop {
            let this = &nodes[idx as usize];
            if !this.bbox.hit(ray, valid_t) {
                let Some(i) = vec.pop() else {
                    break;
                };
                idx = i;
                continue;
            }
            num_hits += 1;
            match &this.nested {
                BVHNodeImpl::Inner(right) => {
                    let [first, second] = if negative[right.axis as usize] {
                        [right.right, idx + 1]
                    } else {
                        [idx + 1, right.right]
                    };
                    vec.push(second);
                    idx = first;
                }
                BVHNodeImpl::Leaf(leaf) => {
                    for obj in &objects[leaf.start as usize..leaf.end as usize] {
                        if let Some(isect) = obj.intersect(ray, valid_t.clone(), ctxt) {
                            this.dbg_assert_leaf_hit(obj, ray, valid_t, &isect, ctxt.meshes);
                            valid_t.last = isect.t;
                            res = Some(isect);
                        }
                    }
                    let Some(i) = vec.pop() else {
                        break;
                    };
                    idx = i;
                }
            }
        }
        if let Some(res) = &mut res {
            res.debug_cnt = num_hits as WaveLenCnt;
        }
        res
    }

    fn dbg_assert_leaf_hit(
        &self,
        obj: &Arc<dyn Object>,
        ray: &Ray,
        valid_t: Interval,
        isect: &Intersection,
        m: &[TriangleMesh],
    ) {
        if !cfg!(debug_assertions) {
            return;
        }
        let bbox = obj.bbox(m);
        let hit = bbox.hit(ray, valid_t);
        let leaf_bb_hit = self.bbox.hit(ray, valid_t);
        let interior_ray = bbox.includes(&AABB::new(ray.o, isect.point));
        debug_assert!(
            hit || interior_ray,
            "hit object but not bbox of containing leaf\n
            {hit} {leaf_bb_hit} {interior_ray}\nbbox: {bbox:?}; intersection: {0};\nobj: {obj:?}\nleaf bbox: {1:?}\ndist to center: {2}\n{ray:?}\n{valid_t:?}",
            isect.point,
            self.bbox,
            (bbox.center() - isect.point).norm(),
        );
        debug_assert!(valid_t.last >= isect.t, "{0} {1}", valid_t.last, isect.t);
    }
}

#[derive(Debug)]
pub struct BVH {
    // Arc instead of Box to implement ObjList without unsafe
    // TODO: Store an enum of Triangle and Box<dyn Object>?
    pub objects: Vec<Arc<dyn Object>>,
    nodes: Vec<BVHNode>,
    bbox: AABB,
}

impl BVH {
    pub fn new(mut objects: Vec<Arc<dyn Object>>, m: &[TriangleMesh]) -> Self {
        assert!(objects.len() < u32::MAX as usize);
        // let root = BuildBVHNode::new(&mut objects, 0);
        // let bbox = root.bbox;
        let mut nodes = vec![];
        BVHNode::build(&mut objects, &mut nodes, 0, m);
        let bbox = nodes.get(0).map(|n| n.bbox).unwrap_or(AABB::invalid());
        for o in &objects {
            debug_assert!(bbox.includes(&o.bbox(m)));
        }
        // root.flatten(&mut nodes);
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
                nested: BVHNodeImpl::Leaf(BVHNodeLeaf { start: 0, end: 0 }),
            }],
            bbox: AABB::invalid(),
        }
    }

    #[allow(unused)]
    pub fn dbg_intersect_slow<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mut isect: Option<Intersection> = None;
        for o in &self.objects {
            if let Some(res) = o.intersect(ray, valid_t, ctxt) {
                if isect.as_ref().is_none_or(|i| i.t > res.t) {
                    isect = Some(res);
                }
            }
        }
        isect
    }

    pub fn dbg_intersect_bbox_edge(&self, ray: &Ray, valid_t: Interval) -> bool {
        self.nodes
            .iter()
            .any(|n| matches!(n.nested, BVHNodeImpl::Leaf(_)) && n.bbox.bb_edge(ray, valid_t))
    }
}

impl Object for BVH {
    fn bbox(&self, _meshes: &[TriangleMesh]) -> AABB {
        self.bbox
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let negative = ray.inv_d.map(|d| d < 0.);
        // return self.dbg_intersect_slow(ray, valid_t, ctxt);
        BVHNode::intersect(
            ray,
            negative.data.0[0],
            valid_t,
            &self.objects,
            &self.nodes,
            ctxt,
        )
    }
}

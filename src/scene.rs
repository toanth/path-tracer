use crate::bvh::BVH;
use crate::common::Float;
use crate::geo::AABB;
use crate::intersection::Intersection;
use crate::object::{EnvMap, ObjList, Object};
use crate::rand::RandEngine;
use crate::ray::Ray;
use crate::spectrum::Spectrum;
use crate::texture::TextureStore;
use std::mem;
use std::sync::Arc;

#[derive(Debug)]
pub struct Scene {
    // TODO: remove
    objects: Vec<Arc<dyn Object>>,
    bvh: BVH,
    pub env_map: Arc<EnvMap>,
    bbox: AABB,
    store: TextureStore,
    pub lights: ObjList,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new(EnvMap::skybox())
    }
}

impl Scene {
    pub fn new(env_map: EnvMap) -> Self {
        let env_map = Arc::new(env_map);
        let bbox = AABB::invalid();
        let light = ObjList::single(env_map.clone());
        Self {
            bvh: BVH::empty(),
            objects: Vec::new(),
            env_map,
            bbox,
            store: TextureStore::default(),
            lights: light,
        }
    }

    pub fn new_with_black_env() -> Self {
        let mut store = TextureStore::default();
        let env_map = EnvMap::uniform(Spectrum::black(), &mut store);
        let env_map = Arc::new(env_map);
        let light = ObjList::single(env_map.clone());
        let bbox = AABB::invalid();
        let scene = Self {
            objects: vec![],
            bvh: BVH::empty(),
            env_map,
            bbox,
            store,
            lights: light,
        };
        scene
    }

    pub fn texture_store(&mut self) -> &mut TextureStore {
        &mut self.store
    }

    pub fn add<O: Object + 'static>(&mut self, object: O) {
        self.add_arc(Arc::new(object))
    }

    pub fn add_arc(&mut self, object: Arc<dyn Object>) {
        if self.objects.is_empty() {
            self.bbox = *object.bbox()
        } else {
            self.bbox = AABB::bounding(&self.bbox, object.bbox());
        }
        self.objects.push(object);
    }

    // TODO: Remove
    pub fn finish(&mut self) {
        self.bvh = BVH::new(mem::take(&mut self.objects));
    }

    pub fn intersect(&self, ray: &Ray, rng: &mut RandEngine) -> Option<Intersection<'_>> {
        let valid_t = (1e-5..=Float::INFINITY).into();
        self.bvh.intersect(ray, valid_t, rng)
    }

    pub fn intersect_bb_edge(&self, ray: &Ray) -> bool {
        let valid_t = (1e-5..=Float::INFINITY).into();
        self.bvh.dbg_intersect_bbox_edge(ray, valid_t)
    }
}

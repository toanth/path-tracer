use crate::bvh::BVH;
use crate::common::Float;
use crate::geo::IsectCtxt;
use crate::intersection::Intersection;
use crate::object::{EnvMap, ObjList, Object};
use crate::ray::Ray;
use crate::spectrum::Spectrum;
use crate::texture::TextureStore;
use crate::triangle::{Triangle, TriangleMesh};
use std::mem;
use std::sync::Arc;

#[derive(Debug)]
pub struct Scene {
    pub meshes: Vec<TriangleMesh>,
    bvh: BVH,
    pub env_map: Arc<EnvMap>,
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
        let light = ObjList::single(env_map.clone(), &[]);
        Self {
            bvh: BVH::empty(),
            env_map,
            store: TextureStore::default(),
            lights: light,
            meshes: vec![],
        }
    }

    pub fn new_with_black_env() -> Self {
        let mut store = TextureStore::default();
        let env_map = EnvMap::uniform(Spectrum::black(), &mut store);
        let env_map = Arc::new(env_map);
        let light = ObjList::single(env_map.clone(), &[]);
        let scene = Self {
            meshes: vec![],
            bvh: BVH::empty(),
            env_map,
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
        self.bvh.objects.push(object);
    }

    // TODO: Remove
    pub fn finish(&mut self) {
        let mut num_triangles = 0;
        for (mesh_idx, mesh) in self.meshes.iter().enumerate() {
            num_triangles += mesh.vertices.len() / 3;
            let mesh_idx = mesh_idx as u32;
            for i in 0..mesh.v_indices.len() / 3 {
                let triangle = Triangle {
                    mesh_idx,
                    triangle_idx: i as u32,
                };
                self.bvh.objects.push(Arc::new(triangle));
            }
        }
        let vec = mem::take(&mut self.bvh.objects);
        self.bvh = BVH::new(vec, &self.meshes);
        eprintln!(
            "Finished loading scene with {num_triangles} triangles, {0} light(s)",
            self.lights.objects.len()
        );
    }

    pub fn intersect<'a>(
        &'a self,
        ray: &Ray,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let valid_t = (1e-5..=Float::INFINITY).into();
        self.bvh.intersect(ray, valid_t, ctxt)
    }

    pub fn intersect_bb_edge(&self, ray: &Ray) -> bool {
        let valid_t = (1e-5..=Float::INFINITY).into();
        self.bvh.dbg_intersect_bbox_edge(ray, valid_t)
    }
}

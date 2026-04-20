use crate::common::{Float, Interval, Vec3, difference_of_products};
use crate::geo::{AABB, Normal, Pos, Uv};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::rand::RandEngine;
use crate::ray::Ray;
use nalgebra::Translation;

#[derive(Debug)]
pub struct TriangleMesh {
    pub num_triangles: usize,
    pub vertices: Vec<Pos>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Uv>,
    pub reverse_orientation: bool,
}

impl TriangleMesh {
    pub fn new(indices: Vec<u32>, v: Vec<Pos>, normals: Vec<Normal>) -> Self {
        todo!()
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Triangle {
    mesh_idx: u32,
    triangle_idx: u32,
}

impl Triangle {
    pub fn vertices<'a>(&self, meshes: &'a [TriangleMesh]) -> &'a [Pos] {
        let mesh = &meshes[self.mesh_idx as usize];
        &mesh.vertices[3 * self.triangle_idx as usize..3 * (self.triangle_idx as usize + 1)]
    }
    pub fn area(&self, meshes: &[TriangleMesh]) -> Float {
        let v = self.vertices(meshes);
        (v[1] - v[0]).cross(&(v[2] - v[0])).norm() * 0.5
    }
    pub fn get_bbox(&self, meshes: &[TriangleMesh]) -> AABB {
        let v = self.vertices(meshes);
        AABB::new(v[0], v[1]).grow_to(v[2])
    }
}

impl Object for Triangle {
    fn bbox(&self) -> &AABB {
        todo!()
    }

    fn intersect(
        &self,
        ray: &Ray,
        valid_t: Interval,
        _rng: &mut RandEngine,
    ) -> Option<Intersection<'_>> {
        todo!()
    }
}

pub struct TriangleIsect {
    b: Vec3,
    t: Float,
}

// See <https://pbr-book.org/4ed/Shapes/Triangle_Meshes#RayndashTriangleIntersection>
pub fn triangle_intersect(ray: &Ray, valid_t: Interval, v: &[Pos]) -> Option<TriangleIsect> {
    debug_assert_eq!(v.len(), 3);

    if (v[1] - v[0]).cross(&(v[2] - v[0])).norm_squared() == 0. {
        return None;
    }

    let v0 = v[0] - ray.o;
    let v1 = v[1] - ray.o;
    let v2 = v[2] - ray.o;
    let kz = ray.d.iamax();
    let kx = (kz + 1) % 3;
    let ky = (kz + 2) % 3;
    let k = [kx, ky, kz];
    let d = permute(ray.d.vec(), [kx, ky, kz]);
    let mut v0 = permute(v0, k);
    let mut v1 = permute(v1, k);
    let mut v2 = permute(v2, k);
    // TODO: Precompute
    let s_x = -d.x / d.z;
    let s_y = -d.y / d.z;
    let s_z = 1. / d.z;
    v0.x += s_x * v0.z;
    v0.y += s_y * v0.z;
    v1.x += s_x * v1.z;
    v1.y += s_y * v1.z;
    v2.x += s_x * v2.z;
    v2.y += s_y * v2.z;
    let e0 = difference_of_products(v1.x, v2.y, v1.y, v2.x);
    let e1 = difference_of_products(v2.x, v0.y, v2.y, v0.x);
    let e2 = difference_of_products(v0.x, v1.y, v0.y, v1.x);
    if (e0 < 0. || e1 < 0. || e2 < 0.) && (e0 > 0. || e1 > 0. || e2 > 0.) {
        return None;
    }
    let det = e0 + e1 + e2;
    if det == 0. {
        return None;
    }
    v0.z *= s_z;
    v1.z *= s_z;
    v2.z *= s_z;
    let t_scaled = e0 * v0.z + e1 * v1.z + e2 * v2.z;
    if det < 0. && (t_scaled >= 0. || t_scaled < valid_t.last * det) {
        return None;
    } else if det > 0. && (t_scaled <= 0. || t_scaled > valid_t.last * det) {
        return None;
    }
    let inv_det = 1. / det;
    let e = Vec3::new(e0, e1, e2);
    let b = e * inv_det;
    let t = t_scaled * inv_det;
    Some(TriangleIsect { b, t })
    // TODO: Distance debug info
}
fn permute(mut vec: Vec3, idx: [usize; 3]) -> Vec3 {
    Vec3::new(vec[idx[0]], vec[idx[1]], vec[idx[2]])
}

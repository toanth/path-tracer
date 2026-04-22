use crate::bsdf::Bsdf;
use crate::common::{Float, Interval, Vec3, difference_of_products};
use crate::geo::{AABB, IsectCtxt, Normal, Pos, Uv};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::ray::Ray;

#[derive(Debug)]
pub struct TriangleMesh {
    pub vertices: Vec<Pos>,
    pub normals: Vec<Normal>,
    pub uvs: Vec<Uv>,
    pub reverse_orientation: bool,
    pub bsdf: Bsdf,
}

impl TriangleMesh {
    pub fn new(
        indices: Vec<u32>,
        v: Vec<Pos>,
        normals: Vec<Normal>,
        uvs: Vec<Uv>,
        bsdf: Bsdf,
    ) -> Self {
        assert!(indices.len().is_multiple_of(3));
        debug_assert_eq!(*indices.iter().max().unwrap() as usize + 1, v.len());
        Self {
            vertices: v,
            normals,
            uvs,
            reverse_orientation: false,
            bsdf,
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Triangle {
    pub mesh_idx: u32,
    pub triangle_idx: u32,
}

impl Triangle {
    pub fn vertices<'a>(&self, meshes: &'a [TriangleMesh]) -> &'a [Pos] {
        let mesh = &meshes[self.mesh_idx as usize];
        &mesh.vertices[3 * self.triangle_idx as usize..3 * (self.triangle_idx as usize + 1)]
    }

    pub fn uv<'a>(&'a self, meshes: &'a [TriangleMesh]) -> [Uv; 3] {
        let uvs = &meshes[self.mesh_idx as usize].uvs;
        // not all meshes have a texture that needs UV indexing
        if uvs.is_empty() {
            [Uv::new(0., 0.), Uv::new(1., 0.), Uv::new(1., 1.)]
        } else {
            let idx = 3 * self.triangle_idx as usize;
            [uvs[idx], uvs[idx + 1], uvs[idx + 2]]
        }
    }

    pub fn bsdf<'a>(&self, meshes: &'a [TriangleMesh]) -> &'a Bsdf {
        let mesh = &meshes[self.mesh_idx as usize];
        &mesh.bsdf
    }

    pub fn area(&self, meshes: &[TriangleMesh]) -> Float {
        let v = self.vertices(meshes);
        (v[1] - v[0]).cross(&(v[2] - v[0])).norm() * 0.5
    }
}

impl Object for Triangle {
    fn bbox(&self, m: &[TriangleMesh]) -> AABB {
        let v = self.vertices(m);
        AABB::new(v[0], v[1]).grow_to(v[2])
    }

    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let v = self.vertices(ctxt.meshes);
        let uv = self.uv(ctxt.meshes);
        let isect = triangle_intersect(ray, valid_t, v)?;
        let b = isect.b;
        let uv = b[0] * uv[0] + b[1] * uv[1] + b[2] * uv[2];
        // TODO: Interpolate vertex normals
        let normal = Normal::from_vec((v[1] - v[0]).cross(&(v[2] - v[0])));
        let bsdf = self.bsdf(ctxt.meshes);
        Some(Intersection::new(
            ray.clone(),
            isect.t,
            isect.point,
            normal,
            uv,
            bsdf,
        ))
    }
}

pub struct TriangleIsect {
    b: Vec3,
    t: Float,
    point: Pos,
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
    let point = Pos::from(b[0] * v0 + b[1] * v1 + b[2] * v2);
    Some(TriangleIsect { b, t, point })
}

fn permute(vec: Vec3, idx: [usize; 3]) -> Vec3 {
    Vec3::new(vec[idx[0]], vec[idx[1]], vec[idx[2]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsdf::Metal;
    use crate::geo::WorldDir;
    use crate::rand::RandEngine;
    use crate::spectrum::Spectrum;
    use rand::SeedableRng;

    #[test]
    fn test_intersect() {
        let triangle = [
            Pos::new(1., -1., 1.),
            Pos::new(1., 1., 1.),
            Pos::new(1., 0., -1.),
        ];
        let ray = Ray::new(Pos::origin(), WorldDir::normalize(1., 0., 0.), 0.);
        let valid_t = Interval {
            start: 0.,
            last: 10.,
        };
        let isect = triangle_intersect(&ray, valid_t, &triangle).unwrap();
        assert_eq!(isect.t, 1.0);
        let b = isect.b;
        assert_eq!(b[0], b[1]);
        assert_eq!(b.sum(), 1.);

        let bsdf = Bsdf::Metal(Metal::new(Spectrum::white(), 0.5));
        let mesh = TriangleMesh::new(vec![0, 1, 2], triangle.to_vec(), vec![], vec![], bsdf);
        let meshes = [mesh];
        let mut ctxt = IsectCtxt {
            rng: RandEngine::seed_from_u64(42),
            meshes: &meshes,
        };
        let triangle = Triangle {
            mesh_idx: 0,
            triangle_idx: 0,
        };
        let isect = triangle.intersect(&ray, valid_t, &mut ctxt).unwrap();
        assert_eq!(isect.normal.vec(), -ray.d.vec());
    }
}

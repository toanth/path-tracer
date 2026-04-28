use crate::bsdf::Bsdf;
use crate::bsdf::BsdfTrait;
use crate::common::{Float, Interval, Vec3, difference_of_products, difference_of_products_vec3};
use crate::geo::{AABB, INF_RAY, IsectCtxt, Normal, ONB, Pos, Uv, WorldDir};
use crate::intersection::Intersection;
use crate::object::Object;
use crate::rand::random_triangle;
use crate::ray::Ray;
use crate::texture::FloatTexture;
use rand::RngExt;
use std::sync::Arc;

#[derive(Debug)]
pub struct TriangleMesh {
    pub v_indices: Vec<u32>,
    pub vertices: Vec<Pos>,
    pub n_indices: Vec<u32>,
    pub normals: Vec<Normal>,
    pub uv_indices: Vec<u32>,
    pub uvs: Vec<Uv>,
    pub reverse_orientation: bool,
    pub bsdf: Bsdf,
    pub bump_map: Option<FloatTexture>,
}

impl TriangleMesh {
    pub fn new(
        v_indices: Vec<u32>,
        vertices: Vec<Pos>,
        n_indices: Vec<u32>,
        normals: Vec<Normal>,
        uv_indices: Vec<u32>,
        uvs: Vec<Uv>,
        bsdf: Bsdf,
        bump_map: Option<FloatTexture>,
    ) -> Self {
        assert!(v_indices.len().is_multiple_of(3));
        assert!(n_indices.len().is_multiple_of(3));
        debug_assert_eq!(
            *v_indices.iter().max().unwrap() as usize + 1,
            vertices.len()
        );
        if n_indices.is_empty() {
            assert!(normals.is_empty());
        } else {
            debug_assert_eq!(*n_indices.iter().max().unwrap() as usize + 1, normals.len());
        }
        Self {
            v_indices,
            vertices,
            n_indices,
            normals,
            uv_indices,
            uvs,
            reverse_orientation: false,
            bsdf,
            bump_map,
        }
    }

    // TODO: Don't use Arcs
    pub fn triangles(&self, mesh_idx: u32) -> Vec<Arc<dyn Object>> {
        let mut res: Vec<Arc<dyn Object>> = vec![];
        for i in 0..self.v_indices.len() / 3 {
            let triangle = Triangle {
                mesh_idx,
                triangle_idx: i as u32,
            };
            res.push(Arc::new(triangle));
        }
        res
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Triangle {
    pub mesh_idx: u32,
    pub triangle_idx: u32,
}

impl Triangle {
    pub fn mesh<'a>(&self, ctxt: &IsectCtxt<'a>) -> &'a TriangleMesh {
        &ctxt.meshes[self.mesh_idx as usize]
    }

    fn vertex_indices<'a>(&self, mesh: &'a TriangleMesh) -> &'a [u32] {
        &mesh.v_indices[3 * self.triangle_idx as usize..3 * (self.triangle_idx as usize + 1)]
    }

    pub fn vertices(&self, mesh: &TriangleMesh) -> [Pos; 3] {
        let indices = self.vertex_indices(mesh);
        [
            mesh.vertices[indices[0] as usize],
            mesh.vertices[indices[1] as usize],
            mesh.vertices[indices[2] as usize],
        ]
    }

    fn uv_indices<'a>(&self, mesh: &'a TriangleMesh) -> &'a [u32] {
        &mesh.uv_indices[3 * self.triangle_idx as usize..3 * (self.triangle_idx as usize + 1)]
    }

    pub fn uv(&self, mesh: &TriangleMesh) -> [Uv; 3] {
        let uvs = &mesh.uvs;
        // not all meshes have a texture that needs UV indexing
        if uvs.is_empty() {
            [Uv::new(0., 0.), Uv::new(1., 0.), Uv::new(1., 1.)]
        } else {
            let indices = self.uv_indices(mesh);
            [
                uvs[indices[0] as usize],
                uvs[indices[1] as usize],
                uvs[indices[2] as usize],
            ]
        }
    }

    fn normal_indices<'a>(&self, mesh: &'a TriangleMesh) -> &'a [u32] {
        &mesh.n_indices[3 * self.triangle_idx as usize..3 * (self.triangle_idx as usize + 1)]
    }

    fn normals(&self, mesh: &TriangleMesh) -> [Normal; 3] {
        debug_assert!(!mesh.normals.is_empty());
        let indices = self.normal_indices(mesh);
        let ns = &mesh.normals;
        [
            ns[indices[0] as usize],
            ns[indices[1] as usize],
            ns[indices[2] as usize],
        ]
    }

    pub fn area(&self, meshes: &[TriangleMesh]) -> Float {
        let mesh = &meshes[self.mesh_idx as usize];
        let v = self.vertices(mesh);
        (v[1] - v[0]).cross(&(v[2] - v[0])).norm() * 0.5
    }

    fn calc_dpdu_dpdv(p: &[Pos; 3], uv: &[Uv; 3]) -> (Vec3, Vec3) {
        let duv02 = uv[0] - uv[2];
        let duv12 = uv[1] - uv[2];
        let dp02 = p[0] - p[2];
        let dp12 = p[1] - p[2];
        let determinant = difference_of_products(duv02[0], duv12[1], duv02[1], duv12[0]);
        let degenerate_uv = determinant.abs() < 1e-9;
        if !degenerate_uv {
            let inv_det = 1. / determinant;
            let dpdu = difference_of_products_vec3(duv12[1], dp02, duv02[1], dp12) * inv_det;
            let dpdv = difference_of_products_vec3(duv02[0], dp12, duv12[0], dp02) * inv_det;
            if dpdu.cross(&dpdv).norm_squared() > 0. {
                return (dpdu, dpdv);
            }
        }
        let ng = (p[2] - p[0]).cross(&(p[1] - p[0]));
        let onb = ONB::new(Normal::from_vec(ng));
        (onb.u(), onb.v())
    }
}

impl Object for Triangle {
    fn bbox(&self, m: &[TriangleMesh]) -> AABB {
        let mesh = &m[self.mesh_idx as usize];
        let v = self.vertices(mesh);
        AABB::new(v[0], v[1]).grow_to(v[2]).expand(1e-4)
    }

    // see <https://pbr-book.org/4ed/Shapes/Triangle_Meshes>
    fn intersect<'a>(
        &'a self,
        ray: &Ray,
        valid_t: Interval,
        ctxt: &mut IsectCtxt<'a>,
    ) -> Option<Intersection<'a>> {
        let mesh = self.mesh(ctxt);
        let p = self.vertices(mesh);
        let uv_vals = self.uv(mesh);
        let isect = triangle_intersect(ray, valid_t, &p)?;
        let b = isect.b;
        let point = Pos::from(b[0] * p[0].coords + b[1] * p[1].coords + b[2] * p[2].coords);
        let uv = b[0] * uv_vals[0] + b[1] * uv_vals[1] + b[2] * uv_vals[2];
        let bsdf = &mesh.bsdf;
        let alpha = bsdf.opaqueness(uv, &point);
        if !ctxt.bsdf_opts.disable_dissolve && !ctxt.rng.random_bool(alpha) {
            return None;
        }
        let geo_normal = Normal::from_vec((p[1] - p[0]).cross(&(p[2] - p[0])));
        let mut shading_normal = if ctxt.bsdf_opts.disable_shading_normal || mesh.normals.is_empty()
        {
            geo_normal
        } else {
            let normals = self.normals(mesh);
            Normal::from_vec(
                b[0] * normals[0].vec() + b[1] * normals[1].vec() + b[2] * normals[2].vec(),
            )
        };
        if !ctxt.bsdf_opts.disable_bump_map
            && let Some(bump_map) = &mesh.bump_map
        {
            let (dpdu, dpdv) = Self::calc_dpdu_dpdv(&p, &uv_vals);
            let shift = 0.0005;
            let shift_uv = uv + Uv::new(shift, 0.);
            let shift_p = point + shift * dpdu;
            let tex_bump_u = bump_map.value(shift_uv, &shift_p) * 256.;
            let shift_uv = uv + Uv::new(0., shift);
            let shift_p = point + shift * dpdv;
            let tex_bump_v = bump_map.value(shift_uv, &shift_p) * 256.;
            let tex_bump = bump_map.value(uv, &point) * 256.;
            let dpdu = dpdu + (tex_bump_u - tex_bump) / shift * shading_normal.vec();
            let dpdv = dpdv + (tex_bump_v - tex_bump) / shift * shading_normal.vec();
            shading_normal = Normal::from_vec(dpdu.cross(&dpdv));
        }
        Some(
            Intersection::new(
                ray.clone(),
                isect.t,
                point,
                geo_normal,
                uv,
                bsdf,
                ctxt.bsdf_opts,
            )
            .set_shading_normal(shading_normal),
        )
    }

    fn pdf_value(&self, ray: &Ray, ctxt: &mut IsectCtxt<'_>) -> Float {
        let v = self.vertices(self.mesh(ctxt));
        let Some(isect) = triangle_intersect(ray, INF_RAY, &v) else {
            return 0.0;
        };
        let area = self.area(ctxt.meshes);
        let normal = Normal::from_vec((v[1] - v[0]).cross(&(v[2] - v[0])));
        let cos = normal.dot(&-ray.d);
        isect.t * isect.t / (cos * area)
    }

    fn sample_dir_from(&self, origin: &Pos, _time: Float, ctxt: &mut IsectCtxt) -> WorldDir {
        let barycentric = random_triangle(&mut ctxt.rng);
        let v = self.vertices(self.mesh(ctxt));
        let p = v[0].coords * barycentric[0]
            + v[1].coords * barycentric[1]
            + v[2].coords * barycentric[2];
        WorldDir::from_vec(p - origin.coords)
    }
}

pub struct TriangleIsect {
    b: Vec3,
    t: Float,
}

// See <https://pbr-book.org/4ed/Shapes/Triangle_Meshes#RayndashTriangleIntersection>
pub fn triangle_intersect(ray: &Ray, valid_t: Interval, v: &[Pos; 3]) -> Option<TriangleIsect> {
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
    let d = permute(ray.d.vec(), k);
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
    let inv_det = 1. / det;
    let t = t_scaled * inv_det;
    if t < valid_t.start || t > valid_t.last {
        return None;
    }
    let e = Vec3::new(e0, e1, e2);
    let b = e * inv_det;
    Some(TriangleIsect { b, t })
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
        let v = [
            Pos::new(1., -1., 1.),
            Pos::new(1., 1., 1.),
            Pos::new(1., 0., -1.),
        ];
        let ray = Ray::new(Pos::origin(), WorldDir::normalize(1., 0., 0.), 0.);
        let valid_t = Interval {
            start: 0.,
            last: 10.,
        };
        let isect = triangle_intersect(&ray, valid_t, &v).unwrap();
        assert_eq!(isect.t, 1.0);
        let b = isect.b;
        assert_eq!(b[0], b[1]);
        assert_eq!(b.sum(), 1.);

        let bsdf = Bsdf::Metal(Metal::new(Spectrum::white(), 0.5));
        let mesh = TriangleMesh::new(
            vec![0, 1, 2],
            v.to_vec(),
            vec![],
            vec![],
            vec![],
            vec![],
            bsdf,
            None,
        );
        let meshes = [mesh];
        let mut ctxt = IsectCtxt {
            rng: RandEngine::seed_from_u64(42),
            meshes: &meshes,
            bsdf_opts: Default::default(),
        };
        let triangle = Triangle {
            mesh_idx: 0,
            triangle_idx: 0,
        };
        let isect = triangle.intersect(&ray, valid_t, &mut ctxt).unwrap();
        assert_eq!(isect.geo_normal.vec(), -ray.d.vec());
        let ray = Ray {
            o: Pos::new(0., 0., -1.),
            ..ray
        };
        let isect = triangle_intersect(&ray, valid_t, &v).unwrap();
        assert_eq!(isect.t, 1.0);
        assert_eq!(isect.b, Vec3::new(0., 0., 1.));
        let isect = triangle.intersect(&ray, valid_t, &mut ctxt).unwrap();
        assert_eq!(isect.point, v[2]);
        assert_eq!(isect.uv, Uv::new(1., 1.));

        let ray = Ray {
            d: WorldDir::normalize(1., 1., 2.),
            ..ray
        };
        let isect = triangle.intersect(&ray, valid_t, &mut ctxt).unwrap();
        assert_eq!(isect.point, v[1]);
        assert_eq!(isect.uv, Uv::new(1., 0.));
        assert!(isect.t > 1.);
    }
}

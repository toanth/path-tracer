use crate::bsdf::{Bsdf, Lambertian, Metal, Phong};
use crate::common::{Float, Res};
use crate::geo::{Normal, Pos, Uv};
use crate::spectrum::Spectrum;
use crate::texture::TextureStore;
use crate::triangle::TriangleMesh;
use itertools::Itertools;
use std::mem;
use std::path::Path;
use tobj::{LoadError, LoadOptions, Material};

pub fn load_obj(path: &Path, store: &mut TextureStore) -> Res<Vec<TriangleMesh>> {
    let opts = LoadOptions {
        triangulate: true,
        ..tobj::OFFLINE_RENDERING_LOAD_OPTIONS
    };
    let (models, mat) = tobj::load_obj(path, &opts)?;
    let mat = mat?
        .iter()
        .map(|m| handle_materials(m, store))
        .collect_vec();
    let mut res = vec![];
    for mut m in models {
        let mesh = &mut m.mesh;
        let indices = mem::take(&mut mesh.indices);
        let normal_indices = mem::take(&mut mesh.normal_indices);
        let uv_indices = mem::take(&mut mesh.texcoord_indices);
        if indices.is_empty() {
            assert!(mesh.positions.is_empty());
            assert!(mesh.normals.is_empty());
            continue;
        }
        let vertices = mesh
            .positions
            .chunks_exact(3)
            .map(|p| Pos::new(p[0] as Float, p[1] as Float, p[2] as Float))
            .collect_vec();
        let normals = mesh
            .normals
            .chunks_exact(3)
            .map(|n| Normal::normalize(n[0] as Float, n[1] as Float, n[2] as Float))
            .collect_vec();
        let uvs = mesh
            .texcoords
            .chunks_exact(2)
            .map(|uv| Uv::new(uv[0] as Float, uv[1] as Float))
            .collect_vec();
        let max_idx = indices.iter().max().copied().unwrap() as usize;
        assert!(vertices.len() > max_idx);
        // TODO
        // let bsdf = Bsdf::Lambertian(Lambertian::new_with_color(
        //     Spectrum::from_rgb(0., 0.1, 0.5),
        //     store,
        // ));
        let bsdf = if let Some(m) = mesh.material_id {
            mat[m].clone()
        } else {
            Bsdf::Phong(Phong::new_with_color(
                Spectrum::from_rgb(0.1, 0.3, 0.2),
                Spectrum::from_rgb(0., 1., 1.),
                Spectrum::from_rgb(0., 0., 1.),
                0.5,
                store,
            ))
        };

        let mesh = TriangleMesh::new(
            indices,
            vertices,
            normal_indices,
            normals,
            uv_indices,
            uvs,
            bsdf,
        );
        res.push(mesh);
    }
    Ok(res)
}

fn handle_materials(mat: &Material, store: &mut TextureStore) -> Bsdf {
    let ambient = mat.ambient.unwrap_or([0.; 3]);
    let diffuse = mat.diffuse.unwrap_or([0.; 3]);
    let specular = mat.specular.unwrap_or([0.; 3]);
    let shininess = mat.shininess.unwrap_or(1.) as Float;
    let phong = Phong::new_with_color(
        Spectrum::from_rgb_arr(ambient),
        Spectrum::from_rgb_arr(specular),
        Spectrum::from_rgb_arr(diffuse),
        shininess,
        store,
    );
    Bsdf::Phong(phong)
}

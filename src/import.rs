use crate::RenderJob;
use crate::bsdf::{Bsdf, DiffuseLight, Phong};
use crate::camera::{Camera, CameraOpts, RenderOpts};
use crate::common::{Float, Res};
use crate::geo::{Normal, Pos, Uv};
use crate::object::ObjList;
use crate::scene::Scene;
use crate::spectrum::{Spectrum, WaveLenCnt};
use crate::sphere::Sphere;
use crate::texture::{ImageTexture, MulTexture, SolidColor, Texture, TextureStore};
use crate::triangle::TriangleMesh;
use anyhow::anyhow;
use itertools::Itertools;
use std::mem;
use std::path::Path;
use std::sync::Arc;
use tobj::{LoadOptions, Material};

pub fn load_obj(path: &Path, store: &mut TextureStore) -> Res<Vec<TriangleMesh>> {
    let opts = LoadOptions {
        triangulate: true,
        ..tobj::OFFLINE_RENDERING_LOAD_OPTIONS
    };
    let (models, mat) = tobj::load_obj(path, &opts)
        .map_err(|e| anyhow!("Failed loading textures from '{path:?}': {e}"))?;
    let mat = mat?
        .iter()
        .map(|m| handle_materials(path, m, store))
        .collect::<Res<Vec<Bsdf>>>()?;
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
        let bsdf = if let Some(m) = mesh.material_id {
            mat[m].clone()
        } else {
            eprintln!(
                "Warning: Missing texture for '{}' in file '{path:?}'",
                m.name
            );
            Bsdf::Phong(Phong::new_with_color(
                Spectrum::from_rgb(0.1, 0.5, 0.2),
                Spectrum::from_rgb(0.2, 1., 1.),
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

fn handle_materials(path: &Path, mat: &Material, store: &mut TextureStore) -> Res<Bsdf> {
    fn texture(
        path: &Path,
        tex: &Option<String>,
        mul: Option<[WaveLenCnt; 3]>,
        store: &mut TextureStore,
    ) -> Res<Arc<dyn Texture>> {
        Ok(if let Some(ambient_texture) = tex {
            let path = path
                .parent()
                .unwrap_or(path)
                .join(Path::new(ambient_texture));
            let texture = ImageTexture::new(path, store)?;
            if let Some(mul) = mul {
                MulTexture::new(texture, Spectrum::from_rgb_arr(mul), store)
            } else {
                texture
            }
        } else {
            let ambient = mul.unwrap_or([0.; 3]);
            SolidColor::new(Spectrum::from_rgb_arr(ambient), store)
        })
    }
    let ambient = texture(path, &mat.ambient_texture, mat.ambient, store)?;
    let specular = texture(path, &mat.specular_texture, mat.specular, store)?;
    let diffuse = texture(path, &mat.diffuse_texture, mat.diffuse, store)?;
    let shininess = mat.shininess.unwrap_or(1.) as Float;
    let phong = Phong {
        ambient,
        specular,
        diffuse,
        shininess,
    };
    for (k, v) in &mat.unknown_param {
        eprintln!("Unknown key '{k}' with value '{v}'");
    }
    Ok(Bsdf::Phong(phong))
}

pub fn import_scene_from_obj(file: &Path) -> Res<RenderJob> {
    let mut scene = Scene::default();
    let meshes = load_obj(file, scene.texture_store())?;
    scene.meshes = meshes;
    let opts = RenderOpts::new(100);
    let mut camera_opts = CameraOpts::default();
    camera_opts.look_from = Pos::new(0., 0., 2.);
    let sun = Sphere::new(
        Pos::new(0., 1e10, 0.),
        1e6,
        Bsdf::DiffuseLight(DiffuseLight::new_with_color(
            Spectrum::from_rgb(100., 100., 100.),
            scene.texture_store(),
        )),
    );
    scene.add(sun.clone());
    scene.lights = ObjList::single(Arc::new(sun), &scene.meshes);
    let camera = Camera::new(camera_opts);
    scene.finish();
    Ok(RenderJob::new(scene, camera, opts))
}

use crate::RenderJob;
use crate::bsdf::{Bsdf, DiffuseLight, Phong};
use crate::camera::{Camera, CameraOpts, RenderOpts};
use crate::common::{Float, Res};
use crate::geo::{Normal, Pos, Uv};
use crate::object::ObjList;
use crate::scene::Scene;
use crate::spectrum::{Spectrum, WaveLenCnt};
use crate::sphere::Sphere;
use crate::texture::{
    FloatTexture, ImageTexture, MulFloatTexture, MulTexture, SolidColor, SolidFloat, Texture,
    Texture1D, TextureStore,
};
use crate::triangle::TriangleMesh;
use anyhow::anyhow;
use itertools::Itertools;
use std::mem;
use std::path::Path;
use std::str::FromStr;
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
        .iter_mut()
        .map(|m| handle_materials(path, m, store))
        .collect::<Res<Vec<_>>>()?;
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
        let (bsdf, normal_tex) = if let Some(m) = mesh.material_id {
            mat[m].clone()
        } else {
            eprintln!(
                "Warning: Missing texture for '{}' in file '{path:?}'",
                m.name
            );
            let bsdf = Bsdf::Phong(Phong::new_with_color(
                Spectrum::from_rgb(0.1, 0.5, 0.2),
                Spectrum::from_rgb(0.2, 1., 1.),
                Spectrum::from_rgb(0., 0., 1.),
                Spectrum::from_rgb(0., 0., 0.),
                60.,
                1.,
                store,
            ));
            (bsdf, None)
        };

        let mesh = TriangleMesh::new(
            indices,
            vertices,
            normal_indices,
            normals,
            uv_indices,
            uvs,
            bsdf,
            normal_tex,
        );
        res.push(mesh);
    }
    Ok(res)
}

fn handle_materials(
    root: &Path,
    mat: &mut Material,
    store: &mut TextureStore,
) -> Res<(Bsdf, Option<FloatTexture>)> {
    let mut texture = |tex: &Option<String>, mul: Option<[WaveLenCnt; 3]>| -> Res<Texture> {
        Ok(if let Some(texture) = tex {
            let texture = ImageTexture::new(texture.clone(), root, store)?;
            if let Some(mul) = mul {
                if mul == [0.; 3] {
                    SolidColor::new(Spectrum::black(), store)
                } else {
                    MulTexture::new(texture, Spectrum::from_rgb_arr(mul), store)
                }
            } else {
                texture
            }
        } else {
            let ambient = mul.unwrap_or([0.; 3]);
            SolidColor::new(Spectrum::from_rgb_arr(ambient), store)
        })
    };
    let ambient = texture(
        &mat.ambient_texture,
        mat.ambient.map(|x| x.map(|x| x / 10.)),
    )?;
    // let ambient = texture(&mat.ambient_texture, mat.ambient)?;
    let specular = texture(&mat.specular_texture, mat.specular)?;
    let diffuse = texture(&mat.diffuse_texture, mat.diffuse)?;
    let emissive = mat
        .unknown_param
        .remove("emissive")
        .or(mat.unknown_param.remove("Ke"))
        .map(|s| parse_rgb(&s, "emissive component"))
        .transpose()?;
    let emissive_texture = mat
        .unknown_param
        .remove("map_emissive")
        .or(mat.unknown_param.remove("map_Ke"));
    let emissive = texture(&emissive_texture, emissive)?;
    let shininess = SolidFloat(mat.shininess.unwrap_or(60.) as Float);
    let shininess = if let Some(tex) = &mat.shininess_texture {
        let texture = Texture1D::new(tex.clone(), root, store)?;
        MulFloatTexture::new(texture, shininess.0)
    } else {
        Arc::new(shininess)
    };
    let dissolve = SolidFloat(mat.dissolve.unwrap_or(1.) as Float);
    let dissolve = if let Some(tex) = &mat.dissolve_texture {
        let texture = Texture1D::new(tex.into(), root, store)?;
        MulFloatTexture::new(texture, dissolve.0)
    } else {
        Arc::new(dissolve)
    };
    let phong = Phong {
        ambient,
        specular,
        diffuse,
        emissive,
        shininess,
        dissolve,
    };
    let bump_texture = mat
        .normal_texture
        .clone()
        .or(mat.unknown_param.remove("map_Disp"))
        .or(mat.unknown_param.remove("disp"));
    let bump_texture = if let Some(normals) = bump_texture {
        eprintln!("Using bump texture for {}", mat.name);
        // as bump mapping
        Some(Texture1D::new(normals.into(), root, store)?)
    } else {
        None
    };
    for (k, v) in &mat.unknown_param {
        eprintln!("Unknown key '{k}' with value '{v}'");
    }
    Ok((Bsdf::Phong(phong), bump_texture))
}

fn parse_rgb(rgb: &str, name: &str) -> Res<[WaveLenCnt; 3]> {
    let arr: [WaveLenCnt; 3] = rgb
        .split_ascii_whitespace()
        .take(3)
        .map(WaveLenCnt::from_str)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| anyhow!("Couldn't parse {name}: '{rgb}' is not an rgb value: {e}"))?
        .try_into()
        .unwrap();
    Ok(arr)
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

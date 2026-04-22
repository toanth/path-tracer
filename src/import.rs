use crate::bsdf::{Bsdf, Metal};
use crate::common::{Float, Res};
use crate::geo::{Normal, Pos};
use crate::spectrum::Spectrum;
use crate::triangle::TriangleMesh;
use itertools::Itertools;
use std::mem;
use std::path::Path;

pub fn load_obj(path: &Path) -> Res<Vec<TriangleMesh>> {
    let opts = tobj::OFFLINE_RENDERING_LOAD_OPTIONS;
    let (models, _mat) = tobj::load_obj(path, &opts)?;
    let mut res = vec![];
    for mut m in models {
        let mesh = &mut m.mesh;
        let indices = mem::take(&mut mesh.indices);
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
        let bsdf = Bsdf::Metal(Metal::new(Spectrum::white(), 0.5)); // TODO
        let mesh = TriangleMesh::new(indices, vertices, normals, vec![], bsdf);
        res.push(mesh);
    }
    Ok(res)
}

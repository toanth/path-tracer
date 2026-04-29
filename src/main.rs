#![feature(adt_const_params)]
extern crate core;

mod bsdf;
mod bvh;
mod camera;
mod common;
mod export;
mod film;
mod filter;
mod geo;
mod gui;
mod image;
mod import;
mod instance;
mod intersection;
mod medium;
mod noise;
mod object;
mod pdf;
mod quad;
mod rand;
mod ray;
mod renderer;
mod scene;
mod spectrum;
mod sphere;
mod texture;
mod transform;
mod triangle;

use crate::bsdf::{Bsdf, Dielectric, DiffuseLight, Lambertian, Metal};
use crate::camera::{BsdfDebugOpts, Camera, CameraOpts, DebugInfo, RenderOpts};
use crate::common::{Degree, Float, Res, Vec3};
use crate::export::write_ppm;
use crate::film::Film;
use crate::geo::{Normal, Pos, WorldDir, WorldVec};
use crate::gui::gui;
use crate::import::{import_scene_from_obj, load_obj};
use crate::instance::Instance;
use crate::medium::ConvexConstantMedium;
use crate::object::{EnvMap, ObjList, Object, Rotate, Translate};
use crate::quad::{Quad, make_box};
use crate::rand::RandEngine;
use crate::scene::Scene;
use crate::sphere::Sphere;
use crate::texture::{CheckerTexture, ImageTexture, NoiseTexture};
use crate::triangle::{Triangle, TriangleMesh};
use ::rand::{RngExt, SeedableRng};
use derive_more::Display;
use itertools::Itertools;
use spectrum::Spectrum;
use std::env::args;
use std::path::Path;
use std::sync::Arc;
use strum_macros::EnumIter;

#[derive(Debug, Clone)]
pub struct RenderJob {
    pub scene: Arc<Scene>,
    pub camera: Camera,
    pub render_opts: RenderOpts,
}

impl RenderJob {
    pub fn new(scene: Scene, camera: Camera, render_opts: RenderOpts) -> Self {
        Self {
            scene: Arc::new(scene),
            camera,
            render_opts,
        }
    }

    fn render(&self) -> Film {
        self.camera.render(&self.scene, self.render_opts)
    }

    fn render_interactive(&self) {
        let opts = self.render_opts.interactive();
        self.camera.do_render(&self.scene, opts);
    }
}

// based on the ray tracing in one weekend series
#[allow(unused)]
#[derive(Debug, Display, Copy, Clone, Eq, PartialEq, EnumIter)]
enum Scenes {
    SimpleSpheres,
    BouncingSpheres,
    CheckeredSpheres,
    Earth,
    PerlinSpheres,
    Quads,
    SimpleLight,
    CornellBox,
    CornellBunny,
    CornellSmoke,
    NextWeek,
    EnvMap,
    CornellMetal,
    CornellSphere,
    Triangle,
    BlenderMonkey,
    Sponza,
    Default,
}

fn simple_spheres() -> RenderJob {
    let mut scene = Scene::default();
    let ground_material = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.8, 0.8, 0.0),
        scene.texture_store(),
    ));
    let center_material = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.1, 0.2, 0.5),
        scene.texture_store(),
    ));
    let left_material = Bsdf::Dielectric(Dielectric::new(1.5));
    let right_material = Bsdf::Metal(Metal::new(Spectrum::from_rgb(0.8, 0.6, 0.2), 1.));
    let bubble_material = Bsdf::Dielectric(Dielectric::new(1. / 1.5));
    scene.add(Sphere::new(
        Pos::new(0., -100.5, -1.),
        100.,
        ground_material,
    ));
    scene.add(Sphere::new(Pos::new(0., 0., -1.2), 0.5, center_material));
    scene.add(Sphere::new(Pos::new(-1., 0., -1.), 0.5, left_material));
    scene.add(Sphere::new(Pos::new(1., 0., -1.), 0.5, right_material));
    scene.add(Sphere::new(Pos::new(-1., 0., -1.), 0.4, bubble_material));
    scene.finish();
    let mut opts = CameraOpts::default();
    opts.look_from = Pos::new(-2., 2., 1.);
    opts.look_at = Pos::new(0., 0., -1.);
    opts.vup = WorldDir::normalize(0., 1., 0.);
    opts.vfov = 20.;
    opts.defocus_angle = 4.;
    opts.focus_dist = 3.4;
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(100))
}

fn bouncing_spheres() -> RenderJob {
    let mut scene = Scene::default();
    let mut rng = RandEngine::seed_from_u64(123);

    let checker = CheckerTexture::new_for_colors(
        Spectrum::from_rgb(0.2, 0.3, 0.1),
        Spectrum::from_rgb(0.9, 0.9, 0.9),
        0.32,
        scene.texture_store(),
    );
    let ground_material = Bsdf::Lambertian(Lambertian::new(checker));
    scene.add(Sphere::new(
        Pos::new(0., -1000., 0.),
        1000.,
        ground_material,
    ));

    for a in -11..11 {
        for b in -11..11 {
            let choose_mat: Float = rng.random();
            let center = Pos::new(
                a as Float + 0.9 * rng.random::<Float>(),
                0.2,
                b as Float + 0.9 * rng.random::<Float>(),
            );

            if (center - Pos::new(4., 0.2, 0.)).norm() <= 0.9 {
                continue;
            }
            if choose_mat < 0.8 {
                let albedo = Spectrum::rand(&mut rng) * Spectrum::rand(&mut rng);
                let center2 = center + Vec3::new(0., rng.random::<Float>() / 2., 0.);
                let sphere_mat =
                    Bsdf::Lambertian(Lambertian::new_with_color(albedo, scene.texture_store()));
                scene.add(Sphere::new_moving(center, center2, 0.2, sphere_mat));
                // scene.add(Sphere::new(center, 0.2, sphere_mat));
            } else if choose_mat < 0.95 {
                let albedo = Spectrum::rand(&mut rng);
                let fuzz = rng.random_range(0.5..1.);
                let sphere_mat = Bsdf::Metal(Metal::new(albedo, fuzz));
                scene.add(Sphere::new(center, 0.2, sphere_mat));
            } else {
                let sphere_mat = Bsdf::Dielectric(Dielectric::new(1.5));
                scene.add(Sphere::new(center, 0.2, sphere_mat));
            };
        }
    }

    let material1 = Bsdf::Dielectric(Dielectric::new(1.5));
    scene.add(Sphere::new(Pos::new(0., 1., 0.), 1.0, material1));

    let material2 = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.4, 0.2, 0.1),
        scene.texture_store(),
    ));
    scene.add(Sphere::new(Pos::new(-4., 1., 0.), 1., material2));

    let material3 = Bsdf::Metal(Metal::new(Spectrum::from_rgb(0.7, 0.6, 0.5), 0.0));
    scene.add(Sphere::new(Pos::new(4., 1., 0.), 1., material3));

    scene.finish();

    let mut opts = CameraOpts::default();
    opts.vfov = 20.;
    opts.look_from = Pos::new(13., 2., 3.);
    opts.look_at = Pos::new(0., 0., 0.);
    opts.defocus_angle = 0.; //0.6;
    opts.focus_dist = 10.0;
    opts.shutter_open = 0.2; //0.5;
    let camera = Camera::new(opts);

    let opts = RenderOpts::new(500);
    RenderJob::new(scene, camera, opts)
}

fn checkered_spheres() -> RenderJob {
    let mut scene = Scene::default();
    let checker = Bsdf::Lambertian(Lambertian::new(CheckerTexture::new_for_colors(
        Spectrum::from_rgb(0.2, 0.3, 0.1),
        Spectrum::from_rgb(0.9, 0.9, 0.9),
        0.32,
        scene.texture_store(),
    )));
    scene.add(Sphere::new(Pos::new(0., -10., 0.), 10., checker.clone()));
    scene.add(Sphere::new(Pos::new(0., 10., 0.), 10., checker));
    scene.finish();
    let mut opts = CameraOpts::default();
    opts.vfov = 20.;
    opts.look_from = Pos::new(13., 2., 3.);
    opts.look_at = Pos::new(0., 0., 0.);
    opts.vup = WorldDir::normalize(0., 1., 0.);
    opts.defocus_angle = 0.;
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(100))
}

fn earth() -> Res<RenderJob> {
    let mut scene = Scene::default();
    let earth = ImageTexture::new_from_cwd("images/earthmap.jpg", scene.texture_store())?;
    let earth = Bsdf::Lambertian(Lambertian::new(earth));
    let globe = Sphere::new(Pos::origin(), 2., earth);
    scene.add(globe);
    scene.finish();
    let mut opts = CameraOpts::default();
    opts.vfov = 20.;
    opts.look_from = Pos::new(0., 0., 12.);
    opts.look_at = Pos::new(0., 0., 0.);
    let camera = Camera::new(opts);
    let mut opts = RenderOpts::new(100);
    opts.num_threads = Some(1);
    Ok(RenderJob::new(scene, camera, opts))
}

fn perlin_spheres() -> RenderJob {
    let mut scene = Scene::default();
    let mut rng = RandEngine::seed_from_u64(999);
    let perlin = Arc::new(NoiseTexture::new(4., &mut rng));
    let perlin = Bsdf::Lambertian(Lambertian::new(perlin));
    scene.add(Sphere::new(Pos::new(0., -1000., 0.), 1000., perlin.clone()));
    scene.add(Sphere::new(Pos::new(0., 2., 0.), 2., perlin));
    scene.finish();
    let mut opts = CameraOpts::default();
    opts.vfov = 20.;
    opts.look_from = Pos::new(13., 2., 3.);
    opts.look_at = Pos::new(0., 0., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(100))
}

fn quads() -> RenderJob {
    let mut scene = Scene::default();
    let left_red = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(1., 0.2, 0.2),
        scene.texture_store(),
    ));
    let back_green = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.2, 1., 0.2),
        scene.texture_store(),
    ));
    let right_blue = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.2, 0.2, 1.0),
        scene.texture_store(),
    ));
    let upper_orange = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(1., 0.5, 0.),
        scene.texture_store(),
    ));
    let lower_teal = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.2, 0.8, 0.8),
        scene.texture_store(),
    ));

    scene.add(Quad::new(
        Pos::new(-3., -2., 5.),
        WorldVec(Vec3::new(0., 0., -4.)),
        WorldVec(Vec3::new(0., 4., 0.)),
        left_red,
    ));
    scene.add(Quad::new(
        Pos::new(-2., -2., 0.),
        WorldVec(Vec3::new(4., 0., 0.)),
        WorldVec(Vec3::new(0., 4., 0.)),
        back_green,
    ));
    scene.add(Quad::new(
        Pos::new(3., -2., 1.),
        WorldVec(Vec3::new(0., 0., 4.)),
        WorldVec(Vec3::new(0., 4., 0.)),
        right_blue,
    ));
    scene.add(Quad::new(
        Pos::new(-2., 3., 1.),
        WorldVec(Vec3::new(4., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 4.)),
        upper_orange,
    ));
    scene.add(Quad::new(
        Pos::new(-2., -3., 5.),
        WorldVec(Vec3::new(4., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -4.)),
        lower_teal,
    ));
    scene.finish();
    let mut opts = CameraOpts::ratio(400, 1.);
    opts.vfov = 80.;
    opts.look_from = Pos::new(0., 0., 9.);
    opts.look_at = Pos::new(0., 0., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(100))
}

fn simple_light() -> RenderJob {
    let mut scene = Scene::default();
    let pertext = Arc::new(NoiseTexture::new(4., &mut RandEngine::seed_from_u64(0)));
    let pertext = Bsdf::Lambertian(Lambertian::new(pertext));
    scene.add(Sphere::new(
        Pos::new(0., -1000., 0.),
        1000.,
        pertext.clone(),
    ));
    scene.add(Sphere::new(Pos::new(0., 2., 0.), 2., pertext));

    let difflight = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(4., 4., 4.),
        scene.texture_store(),
    ));
    scene.add(Quad::new(
        Pos::new(3., 1., -2.),
        WorldVec(Vec3::new(2., 0., 0.)),
        WorldVec(Vec3::new(0., 2., 0.)),
        difflight.clone(),
    ));
    scene.add(Sphere::new(Pos::new(0., 7., 0.), 2., difflight));
    scene.env_map = Arc::new(EnvMap::uniform(Spectrum::black(), scene.texture_store()));
    scene.finish();
    let mut opts = CameraOpts::default();
    opts.vfov = 20.;
    opts.look_from = Pos::new(26., 3., 6.);
    opts.look_at = Pos::new(0., 2., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(100))
}

fn cornell_box_scene() -> Scene {
    let mut scene = Scene::default();

    let red = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.65, 0.05, 0.05),
        scene.texture_store(),
    ));
    let white = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.73, 0.73, 0.73),
        scene.texture_store(),
    ));
    let green = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.12, 0.45, 0.15),
        scene.texture_store(),
    ));
    let light = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(15., 15., 15.),
        scene.texture_store(),
    ));

    scene.add(Quad::new(
        Pos::new(555., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        green,
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        red,
    ));
    let light = Arc::new(Quad::new(
        Pos::new(343., 554., 332.),
        WorldVec(Vec3::new(-130., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -105.)),
        light,
    ));
    scene.add_arc(light.clone());
    scene.lights = ObjList::single(light, &[]);
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(555., 555., 555.),
        WorldVec(Vec3::new(-555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 555.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 555., 0.)),
        white.clone(),
    ));
    let box1 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 330., 165.),
        white.clone(),
    ));
    let box1 = Arc::new(Rotate::new(Degree(15.), box1, &[]));
    let box1 = Translate::new(WorldVec(Vec3::new(265., 0., 295.)), box1, &[]);
    scene.add(box1);
    let box2 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 165., 165.),
        white.clone(),
    ));
    let box2 = Arc::new(Rotate::new(Degree(-18.), box2, &[]));
    let box2 = Translate::new(WorldVec(Vec3::new(130., 0., 65.)), box2, &[]);
    scene.add(box2);
    scene.env_map = Arc::new(EnvMap::uniform(Spectrum::black(), scene.texture_store()));
    scene
}

fn cornell_box() -> RenderJob {
    let mut scene = cornell_box_scene();
    scene.finish();

    let mut opts = CameraOpts::ratio(600, 1.);
    // let mut opts = CameraOpts::ratio(1920, 16. / 9.);
    opts.vfov = 40.;
    opts.look_from = Pos::new(278., 278., -800.);
    opts.look_at = Pos::new(278., 278., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(1000))
}

fn cornell_box_bunny() -> Res<RenderJob> {
    let mut opts = CameraOpts::ratio(600, 1.);
    // let mut opts = CameraOpts::ratio(1920, 16. / 9.);
    opts.vfov = 40.;
    opts.look_from = Pos::new(278., 278., -800.);
    opts.look_at = Pos::new(278., 278., 0.);
    let camera = Camera::new(opts);
    let mut scene = cornell_box_scene();
    let meshes = load_obj(
        Path::new("images/stanford-bunny.obj"),
        scene.texture_store(),
    )?;
    assert_eq!(meshes.len(), 1);
    let triangles = meshes[0].triangles(0);
    scene.meshes = meshes;
    let t = camera.opts.look_from + (camera.opts.look_at - camera.opts.look_from).normalize() * 2.;
    let i = Instance::new(triangles, &scene.meshes);
    let t = Translate::new(WorldVec(t.coords), Arc::new(i), &scene.meshes);
    scene.add(t);
    scene.finish();
    Ok(RenderJob::new(scene, camera, RenderOpts::new(1000)))
}

fn cornell_smoke() -> RenderJob {
    let mut scene = Scene::default();

    let red = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.65, 0.05, 0.05),
        scene.texture_store(),
    ));
    let white = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.73, 0.73, 0.73),
        scene.texture_store(),
    ));
    let green = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.12, 0.45, 0.15),
        scene.texture_store(),
    ));
    let light = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(15., 15., 15.),
        scene.texture_store(),
    ));

    scene.add(Quad::new(
        Pos::new(555., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        green,
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        red,
    ));
    let light = Quad::new(
        Pos::new(343., 554., 332.),
        WorldVec(Vec3::new(-130., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -105.)),
        light,
    );
    scene.add(light.clone());
    scene.lights = ObjList::single(Arc::new(light), &[]);
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(555., 555., 555.),
        WorldVec(Vec3::new(-555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 555.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 555., 0.)),
        white.clone(),
    ));
    let box1 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 330., 165.),
        white.clone(),
    ));
    let box1 = Arc::new(Rotate::new(Degree(15.), box1, &[]));
    let box1 = Arc::new(Translate::new(
        WorldVec(Vec3::new(265., 0., 295.)),
        box1,
        &[],
    ));
    let box1 =
        ConvexConstantMedium::new_with_color(box1, 0.01, Spectrum::black(), scene.texture_store());
    scene.add(box1);
    let box2 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 165., 165.),
        white.clone(),
    ));
    let box2 = Arc::new(Rotate::new(Degree(-18.), box2, &[]));
    let box2 = Arc::new(Translate::new(
        WorldVec(Vec3::new(130., 0., 65.)),
        box2,
        &[],
    ));
    let box2 =
        ConvexConstantMedium::new_with_color(box2, 0.01, Spectrum::white(), scene.texture_store());
    scene.add(box2);
    scene.env_map = Arc::new(EnvMap::uniform(Spectrum::black(), scene.texture_store()));
    scene.finish();

    let mut opts = CameraOpts::ratio(600, 1.);
    opts.vfov = 40.;
    opts.look_from = Pos::new(278., 278., -800.);
    opts.look_at = Pos::new(278., 278., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(500))
}

fn final_scene(
    image_width: usize,
    render_opts: RenderOpts,
    rng: &mut RandEngine,
) -> Res<RenderJob> {
    let mut scene = Scene::new_with_black_env();
    let ground = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.48, 0.83, 0.53),
        scene.texture_store(),
    ));

    let mut boxes1: Vec<Arc<dyn Object>> = vec![];
    let boxes_per_side = 20;
    for i in 0..boxes_per_side {
        for j in 0..boxes_per_side {
            let w = 100.0;
            let x0 = -1000.0 + i as Float * w;
            let z0 = -1000.0 + j as Float * w;
            let y0 = 0.0;
            let x1 = x0 + w;
            let y1 = rng.random_range(1. ..=101.);
            let z1 = z0 + w;

            boxes1.push(Arc::new(make_box(
                Pos::new(x0, y0, z0),
                Pos::new(x1, y1, z1),
                ground.clone(),
            )));
        }
    }

    scene.add(Instance::new(boxes1, &[]));

    let light = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(7., 7., 7.),
        scene.texture_store(),
    ));
    let light_source = Arc::new(Quad::new(
        Pos::new(123., 554., 147.),
        WorldVec(Vec3::new(300., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 265.)),
        light.clone(),
    ));
    scene.add_arc(light_source.clone());
    scene.lights = ObjList::single(light_source, &[]);

    let center1 = Pos::new(400., 400., 200.);
    let center2 = center1 + Vec3::new(30., 0., 0.);
    let sphere_material = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.7, 0.3, 0.1),
        scene.texture_store(),
    ));
    scene.add(Sphere::new_moving(center1, center2, 50., sphere_material));

    scene.add(Sphere::new(
        Pos::new(260., 150., 45.),
        50.,
        Bsdf::Dielectric(Dielectric::new(1.5)),
    ));
    scene.add(Sphere::new(
        Pos::new(300., 400., 200.),
        42.,
        Bsdf::Dielectric(Dielectric::new_with_absorption(
            1.5,
            Spectrum::from_rgb(0.07, 0.03, 0.01),
        )),
    ));
    scene.add(Sphere::new(
        Pos::new(0., 150., 145.),
        50.,
        Bsdf::Metal(Metal::new(Spectrum::from_rgb(0.8, 0.8, 0.9), 1.0)),
    ));

    let boundary = Sphere::new(
        Pos::new(360., 150., 145.),
        70.,
        Bsdf::Dielectric(Dielectric::new(1.5)),
    );
    scene.add(boundary.clone());
    let fog_sphere = ConvexConstantMedium::new_with_color(
        Arc::new(boundary.clone()),
        0.2,
        Spectrum::from_rgb(0.2, 0.4, 0.9),
        scene.texture_store(),
    );
    scene.add(fog_sphere);
    let boundary = Arc::new(Sphere::new(
        Pos::origin(),
        5000.,
        Bsdf::Dielectric(Dielectric::new(1.5)),
    ));
    let global_fog = ConvexConstantMedium::new_with_color(
        boundary,
        0.0001,
        Spectrum::white(),
        scene.texture_store(),
    );
    scene.add(global_fog);

    let emat = Bsdf::Lambertian(Lambertian::new(ImageTexture::new_from_cwd(
        "images/earthmap.jpg",
        scene.texture_store(),
    )?));
    scene.add(Sphere::new(Pos::new(400., 200., 400.), 100., emat));
    let pertext = Arc::new(NoiseTexture::new(0.5, &mut RandEngine::seed_from_u64(100)));
    scene.add(Sphere::new(
        Pos::new(220., 280., 300.),
        80.,
        Bsdf::Lambertian(Lambertian::new(pertext)),
    ));

    let mut boxes2: Vec<Arc<dyn Object>> = vec![];
    let white = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.73, 0.73, 0.73),
        scene.texture_store(),
    ));
    let r = 0. ..=165.;
    let ns = 1000;
    for _ in 0..ns {
        let pos = Pos::new(
            rng.random_range(r.clone()),
            rng.random_range(r.clone()),
            rng.random_range(r.clone()),
        );
        boxes2.push(Arc::new(Sphere::new(pos, 10., white.clone())));
    }
    let boxes2 = Arc::new(Instance::new(boxes2, &[]));
    let boxes2 = Arc::new(Rotate::new(Degree(15.), boxes2, &[]));
    let boxes2 = Translate::new(WorldVec(Vec3::new(-100., 270., 395.)), boxes2, &[]);
    scene.add(boxes2);
    scene.finish();

    let mut opts = CameraOpts::ratio(image_width, 1.);

    opts.vfov = 40.;
    opts.look_from = Pos::new(478., 278., -600.);
    opts.look_at = Pos::new(278., 278., 0.);
    opts.shutter_open = 0.8;
    let camera = Camera::new(opts);
    Ok(RenderJob::new(scene, camera, render_opts))
}

pub fn env_map() -> Res<RenderJob> {
    let mut scene = Scene::default();
    let texture = ImageTexture::new_from_cwd("images/stpeters_probe.hdr", scene.texture_store())?;
    scene.env_map = Arc::new(EnvMap::new(texture));
    let bsdf = Bsdf::Metal(Metal::new(Spectrum::white(), 0.));
    let sphere = Sphere::new(Pos::new(0., 0., -2.), 1.0, bsdf);
    scene.add(sphere);
    scene.finish();
    let camera = Camera::new(CameraOpts::ratio(400, 1.));
    Ok(RenderJob::new(scene, camera, RenderOpts::new(100)))
}

fn cornell_metal() -> RenderJob {
    let mut scene = Scene::default();

    let red = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.65, 0.05, 0.05),
        scene.texture_store(),
    ));
    let white = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.73, 0.73, 0.73),
        scene.texture_store(),
    ));
    let green = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.12, 0.45, 0.15),
        scene.texture_store(),
    ));
    let light = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(15., 15., 15.),
        scene.texture_store(),
    ));

    scene.add(Quad::new(
        Pos::new(555., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        green,
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        red,
    ));
    let light = Quad::new(
        Pos::new(343., 554., 332.),
        WorldVec(Vec3::new(-130., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -105.)),
        light,
    );
    scene.add(light.clone());
    scene.lights = ObjList::single(Arc::new(light), &[]);

    let aluminium = Bsdf::Metal(Metal::new(Spectrum::from_rgb(0.8, 0.85, 0.88), 0.));

    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(555., 555., 555.),
        WorldVec(Vec3::new(-555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 555.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 555., 0.)),
        white.clone(),
    ));
    let box1 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 330., 165.),
        aluminium.clone(),
    ));
    let box1 = Arc::new(Rotate::new(Degree(15.), box1, &[]));
    let box1 = Translate::new(WorldVec(Vec3::new(265., 0., 295.)), box1, &[]);
    scene.add(box1);
    let box2 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 165., 165.),
        white.clone(),
    ));
    let box2 = Arc::new(Rotate::new(Degree(-18.), box2, &[]));
    let box2 = Translate::new(WorldVec(Vec3::new(130., 0., 65.)), box2, &[]);
    scene.add(box2);
    scene.env_map = Arc::new(EnvMap::uniform(Spectrum::black(), scene.texture_store()));
    scene.finish();

    let mut opts = CameraOpts::ratio(600, 1.);
    opts.vfov = 40.;
    opts.look_from = Pos::new(278., 278., -800.);
    opts.look_at = Pos::new(278., 278., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(1000))
}

fn cornell_sphere() -> RenderJob {
    let mut scene = Scene::default();

    let red = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.65, 0.05, 0.05),
        scene.texture_store(),
    ));
    let white = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.73, 0.73, 0.73),
        scene.texture_store(),
    ));
    let green = Bsdf::Lambertian(Lambertian::new_with_color(
        Spectrum::from_rgb(0.12, 0.45, 0.15),
        scene.texture_store(),
    ));
    let light = Bsdf::DiffuseLight(DiffuseLight::new_with_color(
        Spectrum::from_rgb(15., 15., 15.),
        scene.texture_store(),
    ));

    scene.add(Quad::new(
        Pos::new(555., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        green,
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(0., 555., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        red,
    ));
    let light = Quad::new(
        Pos::new(343., 554., 332.),
        WorldVec(Vec3::new(-130., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -105.)),
        light,
    );
    scene.add(light.clone());
    let empty_material = Bsdf::Metal(Metal::new(Spectrum::black(), 1.));
    let caustic = Arc::new(Quad::new(
        Pos::new(343., 554., 332.),
        WorldVec(Vec3::new(-130., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -105.)),
        empty_material,
    ));
    scene.lights = ObjList::new(vec![Arc::new(light), caustic], &[]);

    scene.add(Quad::new(
        Pos::new(0., 0., 0.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., 555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(555., 555., 555.),
        WorldVec(Vec3::new(-555., 0., 0.)),
        WorldVec(Vec3::new(0., 0., -555.)),
        white.clone(),
    ));
    scene.add(Quad::new(
        Pos::new(0., 0., 555.),
        WorldVec(Vec3::new(555., 0., 0.)),
        WorldVec(Vec3::new(0., 555., 0.)),
        white.clone(),
    ));
    let box1 = Arc::new(make_box(
        Pos::new(0., 0., 0.),
        Pos::new(165., 330., 165.),
        white.clone(),
    ));
    let box1 = Arc::new(Rotate::new(Degree(15.), box1, &[]));
    let box1 = Translate::new(WorldVec(Vec3::new(265., 0., 295.)), box1, &[]);
    scene.add(box1);

    let glass = Bsdf::Dielectric(Dielectric::new(1.5));
    let sphere = Sphere::new(Pos::new(190., 90., 190.), 90., glass);
    scene.add(sphere);

    scene.env_map = Arc::new(EnvMap::uniform(Spectrum::black(), scene.texture_store()));
    scene.finish();

    let mut opts = CameraOpts::ratio(600, 1.);
    opts.vfov = 40.;
    opts.look_from = Pos::new(278., 278., -800.);
    opts.look_at = Pos::new(278., 278., 0.);
    let camera = Camera::new(opts);
    RenderJob::new(scene, camera, RenderOpts::new(1000))
}

fn triangle() -> RenderJob {
    let mut scene = Scene::default();

    let vertices = vec![
        Pos::new(1., -1., 1.),
        Pos::new(1., 1., 1.),
        Pos::new(1., 0., -1.),
    ];
    let normals = vec![
        Normal::normalize(1., 0., 0.),
        Normal::normalize(0., 1., 0.),
        Normal::normalize(0., 0., 1.),
    ];
    let uvs = vec![];
    let bsdf = Bsdf::Metal(Metal::new(Spectrum::from_rgb(1., 0., 0.), 0.5));
    let indices = vec![0, 1, 2];
    let mesh = TriangleMesh::new(
        indices.clone(),
        vertices,
        indices.clone(),
        normals,
        indices.clone(),
        uvs,
        bsdf,
        None,
    );
    let meshes = vec![mesh];
    let triangle = Triangle {
        mesh_idx: 0,
        triangle_idx: 0,
    };
    scene.add(triangle);
    scene.meshes = meshes;
    scene.finish();
    let camera_opts = CameraOpts {
        look_from: Pos::new(-1., 0., 1.),
        look_at: Pos::origin(),
        ..CameraOpts::default()
    };
    let camera = Camera::new(camera_opts);
    let mut opts = RenderOpts::new(100);
    opts.debug_info = DebugInfo::ShadingNormals;
    RenderJob::new(scene, camera, opts)
}

fn blender_monkey() -> Res<RenderJob> {
    let mut scene = Scene::default();
    let file = Path::new("images/monkey.obj");
    let meshes = load_obj(file, scene.texture_store())?;
    scene.meshes = meshes;
    scene.finish();
    let opts = RenderOpts::new(100);
    let mut camera_opts = CameraOpts::default();
    camera_opts.look_from = Pos::new(0., 0., 2.);
    let camera = Camera::new(camera_opts);
    Ok(RenderJob::new(scene, camera, opts))
}

fn sponza() -> Res<RenderJob> {
    let file = Path::new("images/Sponza/models/sponza.obj");
    let mut job = import_scene_from_obj(file)?;
    let mut camera_opts = CameraOpts::default();
    camera_opts.look_from = Pos::new(800., 128., -50.);
    camera_opts.look_at = Pos::new(0., 128., -50.);
    let camera = Camera::new(camera_opts);
    job.camera = camera;
    job.render_opts.spp = 5_000;
    Ok(job)
}

fn select_scene(scene: Scenes) -> Res<RenderJob> {
    let mut rng = RandEngine::seed_from_u64(!1);
    Ok(match scene {
        Scenes::SimpleSpheres => simple_spheres(),
        Scenes::BouncingSpheres => bouncing_spheres(),
        Scenes::CheckeredSpheres => checkered_spheres(),
        Scenes::Earth => earth()?,
        Scenes::PerlinSpheres => perlin_spheres(),
        Scenes::Quads => quads(),
        Scenes::SimpleLight => simple_light(),
        Scenes::CornellBox => cornell_box(),
        Scenes::CornellBunny => cornell_box_bunny()?,
        Scenes::CornellSmoke => cornell_smoke(),
        Scenes::NextWeek => final_scene(
            800,
            RenderOpts {
                spp: 2_000,
                max_depth: 30,
                min_rr_depth: 1,
                min_rr_prob: 0.01,
                num_threads: None,
                firefly_threshold: 10.,
                interactive: false,
                sample_bsdf: true,
                sample_lights: true,
                debug_info: DebugInfo::default(),
                bsdf_opts: BsdfDebugOpts::default(),
            },
            &mut rng,
        )?,
        Scenes::EnvMap => env_map()?,
        Scenes::CornellMetal => cornell_metal(),
        Scenes::CornellSphere => cornell_sphere(),
        Scenes::Triangle => triangle(),
        Scenes::BlenderMonkey => blender_monkey()?,
        Scenes::Sponza => sponza()?,
        Scenes::Default => final_scene(
            400,
            RenderOpts {
                spp: 200,
                max_depth: 30,
                min_rr_depth: 1,
                min_rr_prob: 0.01,
                num_threads: None,
                firefly_threshold: 10.,
                interactive: false,
                sample_bsdf: true,
                sample_lights: true,
                debug_info: DebugInfo::default(),
                bsdf_opts: BsdfDebugOpts::default(),
            },
            &mut rng,
        )?,
    })
}

pub fn main() -> Res<()> {
    if args().contains("--cli") {
        let path = Path::new("output.ppm");
        let job = select_scene(Scenes::Default)?;
        let film = job.render();
        write_ppm(&film, path)?;
    } else {
        gui()?;
    }
    Ok(())
}

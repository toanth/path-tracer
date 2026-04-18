use crate::common::{Float, Vec2, Vec3, degrees_to_radians};
use crate::film::{Film, TILE_LEN};
use crate::filter::{Filter, GaussFilter};
use crate::geo::{Pos, WorldDir};
use crate::rand::{RandEngine, SquareSample, sample_disc};
use crate::ray::Ray;
use crate::renderer::Renderer;
use crate::scene::Scene;
use crate::spectrum::Spectrum;
use itertools::Itertools;
use rand::prelude::SliceRandom;
use rand::{RngExt, SeedableRng};
use rayon::iter::ParallelBridge;
use rayon::iter::ParallelIterator;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RenderOpts {
    /// The number of samples per pixel; samples are stratified across the pixel
    pub samples_per_pixel: usize,
    /// Hard limit, return black when reached
    pub max_depth: usize,
    /// Start doing russian roulette at this depth
    pub min_rr_depth: usize,
    /// Number of threads, or `None` to autodetect
    pub num_threads: Option<usize>,
    /// Random engine to use; allows rendering deterministically
    pub rng: RandEngine,
}

impl RenderOpts {
    pub fn new(samples_per_pixel: usize) -> Self {
        Self {
            samples_per_pixel,
            max_depth: 50,
            min_rr_depth: 1,
            num_threads: None,
            // Use a deterministic seed by default for reproducibility
            rng: RandEngine::seed_from_u64(42),
        }
    }
}

#[derive(Debug)]
pub struct CameraOpts {
    pub filter: Box<dyn Filter>,
    pub defocus_angle: Float,
    pub focus_dist: Float,
    pub vfov: Float,
    pub look_from: Pos,
    pub look_at: Pos,
    pub vup: WorldDir,
    pub shutter_open: Float,
    /// Downweight samples where the maximum component is above this threshold.
    /// Not physically correct because it loses energy (the image gets darker), but makes the image look better.
    /// Set to infinity to disable
    pub firefly_threshold: Float,
}

impl Default for CameraOpts {
    fn default() -> Self {
        Self {
            filter: Box::new(GaussFilter::new(1., 1.0)),
            defocus_angle: 0.,
            focus_dist: 10.,
            look_from: Pos::origin(),
            look_at: Pos::new(0., 0., -1.),
            vfov: 90.0,
            vup: WorldDir::normalize(0., 1., 0.),
            shutter_open: 0.0,
            firefly_threshold: 10.0,
        }
    }
}

#[derive(Debug)]
pub struct PixelCoords {
    pub x: usize,
    pub y: usize,
}

#[derive(Debug)]
pub struct Camera {
    opts: CameraOpts,
    film_size: PixelCoords,
    pixel00_loc: Pos,
    pixel_delta_u: Vec3,
    pixel_delta_v: Vec3,
    defocus_dist_u: Vec3,
    defocus_dist_v: Vec3,
    num_chunks_completed: AtomicUsize,
}

impl Camera {
    pub fn new(width: usize, ratio: f64, opts: CameraOpts) -> Self {
        let film = Film::new_with_ratio(width, ratio);
        let film_size = PixelCoords {
            x: width.max(1),
            y: (width as f64 / ratio).round().max(1.0) as usize,
        };
        let theta = degrees_to_radians(opts.vfov);
        let h = (theta / 2.).tan();
        let viewport_height = 2.0 * h * opts.focus_dist;
        let viewport_width = viewport_height * film.width as Float / film.height as Float;

        let w = WorldDir::from_vec(opts.look_from - opts.look_at);
        let u = opts.vup.cross(&w);
        let v = w.cross(&u);

        let viewport_u = viewport_width * u.vec();
        let viewport_v = viewport_height * -v.vec();

        let pixel_delta_u = viewport_u / film.width as Float;
        let pixel_delta_v = viewport_v / film.height as Float;

        let viewport_upper_left =
            opts.look_from - (opts.focus_dist * w.vec()) - viewport_u / 2. - viewport_v / 2.;
        let pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        let defocus_radius = opts.focus_dist * degrees_to_radians(opts.defocus_angle / 2.).tan();
        let defocus_dist_u = defocus_radius * u.vec();
        let defocus_dist_v = defocus_radius * v.vec();
        Self {
            opts,
            film_size,
            pixel00_loc,
            pixel_delta_u,
            pixel_delta_v,
            defocus_dist_u,
            defocus_dist_v,
            num_chunks_completed: AtomicUsize::default(),
        }
    }

    pub fn render(&self, scene: &Scene, opts: RenderOpts) -> Film {
        let start = Instant::now();
        self.num_chunks_completed.store(0, Relaxed);
        let film = Film::new(self.film_size.x, self.film_size.y);
        assert_eq!(film.pixels.len(), self.film_size.x * self.film_size.y);
        let radius = self.opts.filter.radius_usize();
        // have to sample up to radius pixels outside the image so that all pixels get the same number of samples
        let row_iter = (0..film.height + radius * 2).step_by(TILE_LEN);
        let file_iter = (0..film.width + radius * 2).step_by(TILE_LEN);
        let threads = opts.num_threads.unwrap_or(rayon::current_num_threads());
        let num_chunks = row_iter.len() * file_iter.len();
        println!(
            "Running with {threads} threads, {} samples per pixel. Splitting the image into {num_chunks} chunks",
            opts.samples_per_pixel
        );
        let film = Mutex::new(film);
        row_iter
            .cartesian_product(file_iter)
            .par_bridge()
            .for_each(|(row, file)| {
                self.render_chunk(
                    PixelCoords { x: file, y: row },
                    scene,
                    opts.clone(),
                    &film,
                    num_chunks,
                );
            });
        let elapsed = start.elapsed();
        println!("Finished in {elapsed:?}");
        film.into_inner().unwrap()
    }

    fn render_chunk(
        &self,
        start: PixelCoords,
        scene: &Scene,
        mut opts: RenderOpts,
        film: &Mutex<Film>,
        num_chunks: usize,
    ) {
        opts.rng
            .advance((start.x + start.y * self.film_size.x) as u128);
        let filter = self.opts.filter.as_ref();
        let radius = filter.radius() as isize;
        let len = filter.radius_usize() * 2 + TILE_LEN;
        let mut tile = vec![(Spectrum::black(), 0.); len * len];
        let renderer = Renderer::new(scene, opts.clone());
        for y in 0..len {
            let global_y = (start.y + y) as isize - radius;
            for x in 0..len {
                let global_x = (start.x + x) as isize - radius;
                let ray_position = Self::lhq_sample(opts.samples_per_pixel, &mut opts.rng);
                for offset in ray_position {
                    let x = x as Float + offset.0.x;
                    let y = y as Float + offset.0.y;
                    let global_x = global_x as Float + offset.0.x;
                    let global_y = global_y as Float + offset.0.y;
                    let pixel_start = self.pixel00_loc
                        + global_x * self.pixel_delta_u
                        + global_y * self.pixel_delta_v;
                    let dir = WorldDir::from_vec(pixel_start - self.opts.look_from);
                    let origin = self.sample_ray_origin(&mut opts.rng);
                    let time = opts.rng.random::<Float>() * self.opts.shutter_open;
                    debug_assert!((0. ..=self.opts.shutter_open).contains(&time));
                    let ray = Ray::new(origin, dir, time);
                    let sample = renderer.trace(ray, &mut opts.rng);
                    filter.insert(
                        sample,
                        x,
                        y,
                        tile.as_mut_slice(),
                        len,
                        self.opts.firefly_threshold,
                    );
                }
            }
        }
        let chunks_rendered = self.num_chunks_completed.fetch_add(1, Relaxed);
        if chunks_rendered % 100 == 0 {
            println!(
                "{}% finished",
                (chunks_rendered as Float * 100. / num_chunks as Float).round() as usize
            );
        }
        film.lock().unwrap().insert_tile(
            start.x as isize - radius,
            start.y as isize - radius,
            tile,
            len as isize,
        );
    }

    fn sample_ray_origin(&self, rng: &mut RandEngine) -> Pos {
        if self.opts.defocus_angle <= 0. {
            self.opts.look_from
        } else {
            let s = sample_disc(rng);
            self.opts.look_from + s[0] * self.defocus_dist_u + s[1] * self.defocus_dist_v
        }
    }

    // latin hypercube sampling, a version of stratified sampling
    fn lhq_sample(num_samples: usize, rng: &mut RandEngine) -> Vec<SquareSample> {
        let w = 1. / num_samples as Float;
        let mut x = Vec::with_capacity(num_samples);
        let mut y = Vec::with_capacity(num_samples);
        for i in 0..num_samples {
            x.push((i as Float + rng.random::<Float>()) * w);
            y.push((i as Float + rng.random::<Float>()) * w);
        }
        y.shuffle(rng);
        x.into_iter()
            .zip(y)
            .map(|(x, y)| SquareSample(Vec2::new(x, y)))
            .collect()
    }
}

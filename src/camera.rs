use crate::common::{Float, Vec2, Vec3, degrees_to_radians};
use crate::film::Film;
use crate::filter::{BoxFilter, Filter};
use crate::geo::{Pos, WorldDir};
use crate::rand::{RandEngine, SquareSample, sample_disc};
use crate::ray::Ray;
use crate::renderer::Renderer;
use crate::scene::Scene;
use crate::spectrum::{Spectrum, WaveLenCnt};
use rand::prelude::SliceRandom;
use rand::{RngExt, random, rng};
use rayon::iter::IndexedParallelIterator;
use rayon::iter::ParallelIterator;
use rayon::prelude::ParallelSliceMut;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

#[derive(Debug, Copy, Clone)]
pub struct RenderOpts {
    /// the number of samples per pixel; samples are stratified across the pixel
    pub samples_per_pixel: usize,
    /// hard limit, return black when reached
    pub max_depth: usize,
    /// start doing russian roulette at this depth
    pub min_rr_depth: usize,
    /// probability of surviving russian roulette
    pub rr_p: Float,
    /// number of threads, or `None` to autodetect
    pub num_threads: Option<usize>,
}

impl RenderOpts {
    pub fn new(samples_per_pixel: usize) -> Self {
        Self {
            samples_per_pixel: samples_per_pixel,
            max_depth: 50,
            min_rr_depth: 4,
            rr_p: 0.9,
            num_threads: None,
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
    pub debug: bool,
}

impl Default for CameraOpts {
    fn default() -> Self {
        Self {
            filter: Box::new(BoxFilter { radius: 1. }),
            defocus_angle: 0.,
            focus_dist: 10.,
            look_from: Pos::origin(),
            look_at: Pos::new(0., 0., -1.),
            vfov: 90.0,
            vup: WorldDir::normalize(0., 1., 0.),
            shutter_open: 0.0,
            debug: true,
        }
    }
}

#[derive(Debug)]
struct PixelCoords {
    x: usize,
    y: usize,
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
    num_pixels_completed: AtomicUsize,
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
            num_pixels_completed: AtomicUsize::default(),
        }
    }

    pub fn render(&self, scene: &Scene, opts: RenderOpts) -> Film {
        let start = Instant::now();
        self.num_pixels_completed.store(0, Relaxed);
        let threads = opts.num_threads.unwrap_or(rayon::current_num_threads());
        println!(
            "Running with {threads} threads, {} samples per pixel",
            opts.samples_per_pixel
        );
        let mut film = Film::new(self.film_size.x, self.film_size.y);
        assert_eq!(film.pixels.len(), self.film_size.x * self.film_size.y);
        let rows_per_chunk = film.height.div_ceil(threads * 8);
        let chunk_size = rows_per_chunk * film.width;
        film.pixels
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_num, chunk)| {
                self.render_chunk(chunk, chunk_num * chunk_size, scene, opts);
            });
        let elapsed = start.elapsed();
        println!("Finished in {elapsed:?}");
        film
    }

    fn render_chunk(
        &self,
        chunk: &mut [(Spectrum, WaveLenCnt)],
        start_idx: usize,
        scene: &Scene,
        opts: RenderOpts,
    ) {
        assert!(chunk.len().is_multiple_of(self.film_size.x));
        let incr = 1 << 15;
        let renderer = Renderer::new(scene, opts);
        for (i, (pixel, w)) in chunk.iter_mut().enumerate() {
            let global_i = start_idx + i;
            let x = global_i % self.film_size.x;
            let y = global_i / self.film_size.x;
            let ray_positions = Self::lhq_sample(opts.samples_per_pixel, &mut rng());
            for sample in 0..opts.samples_per_pixel {
                let ray = self.sample_ray(x, y, ray_positions[sample]);
                let color = renderer.trace(&ray, 0, opts.rr_p, &mut rng());
                *pixel += color;
                *w += 1.; // TODO: Use Filter
            }
            if self.opts.debug && i > 0 && i.is_multiple_of(incr) {
                let num_completed = self.num_pixels_completed.fetch_add(incr, Relaxed) + incr;
                println!(
                    "{0}% done",
                    num_completed * 100 / (self.film_size.x * self.film_size.y)
                );
            }
        }
        self.num_pixels_completed
            .fetch_add(chunk.len() % incr, Relaxed);
    }

    pub fn sample_ray(&self, x: usize, y: usize, offset: SquareSample) -> Ray {
        // let offset = sample_square(&mut rng());
        let pixel_center = self.pixel00_loc
            + ((x as Float + offset.0.x) * self.pixel_delta_u)
            + ((y as Float + offset.0.y) * self.pixel_delta_v);
        let dir = WorldDir::from_vec(pixel_center - self.opts.look_from);
        let origin = self.sample_ray_origin(&mut rng());
        let time = random::<Float>() * self.opts.shutter_open;
        debug_assert!((0. ..=self.opts.shutter_open).contains(&time));
        Ray::new(origin, dir, time)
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
        let mut f = |i: usize| (i as Float + rng.random::<Float>()) * w - 0.5;
        let mut x = Vec::with_capacity(num_samples);
        let mut y = Vec::with_capacity(num_samples);
        for i in 0..num_samples {
            x.push(f(i));
            y.push(f(i));
        }
        y.shuffle(rng);
        x.into_iter()
            .zip(y)
            .map(|(x, y)| SquareSample(Vec2::new(x, y)))
            .collect()
    }
}

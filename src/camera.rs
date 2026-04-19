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
use rayon::ThreadPoolBuilder;
use rayon::iter::ParallelBridge;
use rayon::iter::ParallelIterator;
use std::ops::DerefMut;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Copy, Clone)]
pub struct RenderOpts {
    /// The number of samples per pixel; samples are stratified across the pixel
    pub spp: usize,
    /// Hard limit, return black when reached
    pub max_depth: usize,
    /// Start doing russian roulette at this depth
    pub min_rr_depth: usize,
    /// Number of threads, or `None` to autodetect
    pub num_threads: Option<usize>,
    /// If true, the ray tracer will iterate repeatedly over the image, with smaller spp per iteration
    pub interactive: bool,
}

impl RenderOpts {
    pub fn new(samples_per_pixel: usize) -> Self {
        Self {
            spp: samples_per_pixel,
            max_depth: 50,
            min_rr_depth: 1,
            num_threads: None,
            interactive: false,
        }
    }

    pub fn interactive(mut self) -> Self {
        self.interactive = true;
        self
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

#[derive(Debug, Copy, Clone)]
pub struct PixelCoords {
    pub x: usize,
    pub y: usize,
}

#[derive(Debug)]
pub struct Camera {
    opts: CameraOpts,
    pub film: Arc<Mutex<Film>>,
    film_size: PixelCoords,
    pixel00_loc: Pos,
    pixel_delta_u: Vec3,
    pixel_delta_v: Vec3,
    defocus_dist_u: Vec3,
    defocus_dist_v: Vec3,
    pub samples_rendered: Arc<AtomicU64>,
}

impl Camera {
    pub fn new(width: usize, ratio: f64, opts: CameraOpts) -> Self {
        let film_size = PixelCoords {
            x: width.max(1),
            y: (width as f64 / ratio).round().max(1.0) as usize,
        };
        let theta = degrees_to_radians(opts.vfov);
        let h = (theta / 2.).tan();
        let viewport_height = 2.0 * h * opts.focus_dist;
        let viewport_width = viewport_height * film_size.x as Float / film_size.y as Float;

        let w = WorldDir::from_vec(opts.look_from - opts.look_at);
        let u = opts.vup.cross(&w);
        let v = w.cross(&u);

        let viewport_u = viewport_width * u.vec();
        let viewport_v = viewport_height * -v.vec();

        let pixel_delta_u = viewport_u / film_size.x as Float;
        let pixel_delta_v = viewport_v / film_size.y as Float;

        let viewport_upper_left =
            opts.look_from - (opts.focus_dist * w.vec()) - viewport_u / 2. - viewport_v / 2.;
        let pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        let defocus_radius = opts.focus_dist * degrees_to_radians(opts.defocus_angle / 2.).tan();
        let defocus_dist_u = defocus_radius * u.vec();
        let defocus_dist_v = defocus_radius * v.vec();
        let film = Arc::new(Mutex::new(Film::new(film_size.x, film_size.y)));
        Self {
            opts,
            film,
            film_size,
            pixel00_loc,
            pixel_delta_u,
            pixel_delta_v,
            defocus_dist_u,
            defocus_dist_v,
            samples_rendered: Arc::new(AtomicU64::default()),
        }
    }

    pub fn num_pixels(&self) -> usize {
        self.film_size.x * self.film_size.y
    }

    pub fn total_samples(&self, spp: usize) -> u64 {
        fn round_up(a: usize) -> u64 {
            (a.div_ceil(TILE_LEN) * TILE_LEN) as u64
        }
        (round_up(self.film_size.x + self.opts.filter.radius_usize() * 2)
            * round_up(self.film_size.y + self.opts.filter.radius_usize() * 2))
            * spp as u64
    }

    pub fn render(&self, scene: &Scene, opts: RenderOpts) -> Film {
        self.do_render(scene, opts);
        let mut film = self.film.lock().unwrap();
        let film = film.deref_mut();
        std::mem::replace(film, Film::new(self.film_size.x, self.film_size.y))
    }

    pub fn do_render(&self, scene: &Scene, opts: RenderOpts) {
        let start = Instant::now();
        self.samples_rendered.store(0, Relaxed);
        assert_eq!(self.film.lock().unwrap().pixels.len(), self.num_pixels());
        let radius = self.opts.filter.radius_usize();
        // have to sample up to radius pixels outside the image so that all pixels get the same number of samples
        let row_iter = (0..self.film_size.y + radius * 2).step_by(TILE_LEN);
        let file_iter = (0..self.film_size.x + radius * 2).step_by(TILE_LEN);
        let threads = opts.num_threads.unwrap_or(rayon::current_num_threads());
        let num_chunks = row_iter.len() * file_iter.len();
        println!(
            "Running with {threads} threads, {0} samples per pixel, {1} pixels. Splitting the image into {num_chunks} chunks",
            opts.spp,
            self.num_pixels()
        );
        if opts.interactive {
            let mut remaining = opts.spp;
            let mut spp = 4;
            while remaining > 0 {
                spp = spp.min(remaining);
                self.render_impl(scene, opts, spp);
                remaining -= spp;
                spp *= 2;
            }
        } else {
            self.render_impl(scene, opts, opts.spp);
        };
        let elapsed = start.elapsed();
        println!("Finished in {elapsed:?}");
    }

    fn render_impl(&self, scene: &Scene, opts: RenderOpts, spp: usize) {
        if let Some(t) = opts.num_threads {
            ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
                .install(|| self.render_loop(scene, opts, spp));
        } else {
            self.render_loop(scene, opts, spp);
        }
    }

    fn render_loop(&self, scene: &Scene, opts: RenderOpts, spp: usize) {
        let radius = self.opts.filter.radius_usize();
        // have to sample up to radius pixels outside the image so that all pixels get the same number of samples
        let row_iter = (0..self.film_size.y + radius * 2).step_by(TILE_LEN);
        let file_iter = (0..self.film_size.x + radius * 2).step_by(TILE_LEN);

        row_iter
            .cartesian_product(file_iter)
            .par_bridge()
            .for_each(|(row, file)| {
                self.render_chunk(PixelCoords { x: file, y: row }, scene, opts.clone(), spp);
            });
    }

    fn render_chunk(&self, start: PixelCoords, scene: &Scene, opts: RenderOpts, spp: usize) {
        let mut rng = RandEngine::seed_from_u64((start.x + start.y * self.film_size.x) as u64);
        let filter = self.opts.filter.as_ref();
        let radius = filter.radius() as isize;
        let len = filter.radius_usize() * 2 + TILE_LEN;
        let mut tile = vec![(Spectrum::black(), 0.); len * len];
        let renderer = Renderer::new(scene, opts.clone());
        for y in 0..len {
            let global_y = (start.y + y) as isize - radius;
            for x in 0..len {
                let global_x = (start.x + x) as isize - radius;
                let ray_position = Self::lhq_sample(spp, &mut rng);
                for offset in ray_position {
                    let x = x as Float + offset.0.x;
                    let y = y as Float + offset.0.y;
                    let global_x = global_x as Float + offset.0.x;
                    let global_y = global_y as Float + offset.0.y;
                    let pixel_start = self.pixel00_loc
                        + global_x * self.pixel_delta_u
                        + global_y * self.pixel_delta_v;
                    let dir = WorldDir::from_vec(pixel_start - self.opts.look_from);
                    let origin = self.sample_ray_origin(&mut rng);
                    let time = rng.random::<Float>() * self.opts.shutter_open;
                    debug_assert!((0. ..=self.opts.shutter_open).contains(&time));
                    let ray = Ray::new(origin, dir, time);
                    let sample = renderer.trace(ray, &mut rng);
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
        let new_samples = spp as u64 * (TILE_LEN * TILE_LEN) as u64;
        let samples_rendered = self.samples_rendered.fetch_add(new_samples, Relaxed);
        if samples_rendered % (1 << 24) < new_samples {
            let total_samples = self.total_samples(opts.spp);
            println!(
                "{}% finished",
                (samples_rendered as f64 * 100. / total_samples as f64).round() as usize
            );
        }
        self.film.lock().unwrap().insert_tile(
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

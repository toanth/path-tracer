use crate::camera::{Camera, CameraOpts, DebugInfo};
use crate::common::{Res, Vec3};
use crate::export::{write_greyscale_dbg, write_image, write_ppm};
use crate::import::import_scene_from_obj;
use crate::{RenderJob, Scenes, select_scene};
use eframe::{Frame, egui};
use egui::{
    Button, ColorImage, ComboBox, Image, Key, Panel, ProgressBar, ScrollArea, Slider, Ui, Widget,
};
use egui_file_dialog::{DialogMode, FileDialog};
use std::sync::atomic::Ordering::Relaxed;
use std::thread;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use strum::IntoEnumIterator;

struct Gui {
    request_close: bool,
    close: bool,
    error: Option<String>,
    scene: Scenes,
    last_scene: Scenes,
    job: RenderJob,
    original_camera: CameraOpts,
    texture: egui::TextureHandle,
    render_start: Instant,
    elapsed: Option<Duration>,
    file_dialog: FileDialog,
}

impl Gui {
    fn new(cc: &eframe::CreationContext, scene: Scenes) -> Res<Self> {
        let job = select_scene(scene)?;
        let job_copy = job.clone();
        thread::spawn(move || job_copy.render_interactive());
        let texture = cc.egui_ctx.load_texture(
            "result",
            ColorImage::example(),
            egui::TextureOptions::NEAREST,
        );
        let original_camera = job.camera.opts().clone();
        let file_dialog = FileDialog::default()
            .default_file_name("output.png")
            .add_save_extension("BMP", "bmp")
            .add_save_extension("EXR", "exr")
            .add_save_extension("GIF", "gif")
            .add_save_extension("HDR", "hdr")
            .add_save_extension("JPG", "jpg")
            .add_save_extension("JPEG", "jpeg")
            .add_save_extension("PNG", "png")
            .add_save_extension("PPM", "ppm")
            .add_save_extension("TGA", "tga")
            .add_save_extension("WebP", "webp");
        let res = Self {
            request_close: false,
            close: false,
            error: None,
            scene,
            last_scene: scene,
            job,
            original_camera,
            texture,
            render_start: Instant::now(),
            elapsed: None,
            file_dialog,
        };
        Ok(res)
    }

    fn start_render_scene(&mut self, scene: Scenes) -> Res<JoinHandle<()>> {
        self.job.camera.stop.store(true, Relaxed);
        let debug = self.job.render_opts.debug_info;
        self.job = select_scene(scene)?;
        self.job.render_opts.debug_info = debug;
        self.original_camera = self.cam_opts().clone();
        Ok(self.start_render())
    }

    fn start_render(&mut self) -> JoinHandle<()> {
        let job = self.job.clone();
        self.render_start = Instant::now();
        self.elapsed = None;
        thread::spawn(move || job.render_interactive())
    }

    fn cam_opts(&self) -> &CameraOpts {
        self.job.camera.opts()
    }

    fn text(&mut self, ui: &mut Ui) {
        ui.vertical(|ui| {
            let button = ui
                .button("Reset Camera")
                .on_hover_text("Resets the camera to scene default");
            if button.clicked() && *self.cam_opts() != self.original_camera {
                self.job.camera.stop.store(true, Relaxed);
                self.job.camera = Camera::new(self.original_camera.clone());
                self.start_render();
            }
            ui.label(format!(
                "Resolution: {0}x{1}",
                self.cam_opts().film_size.x,
                self.cam_opts().film_size.y
            ));
            ui.label(format!(
                "Camera: {}",
                self.cam_opts().look_from.map(|v| v.round())
            ));
            ui.label(format!(
                "Looking at: {}",
                self.cam_opts().look_at.map(|v| v.round())
            ));
            ui.label(format!("Field of View: {:.0}", self.cam_opts().vfov));
            ui.label(format!("Motion Blur: {:.1}", self.cam_opts().shutter_open));
            ui.label(format!("Focus Distance: {:.1}", self.cam_opts().focus_dist));
            ui.label(format!(
                "Defocus Angle: {:.1}",
                self.cam_opts().defocus_angle
            ));
            ui.label(format!("Filter: {}", self.cam_opts().filter.name()));

            ui.separator();

            let mut opts = self.job.render_opts;
            ui.checkbox(&mut opts.bsdf_opts.disable_bump_map, "Disable Bump Mapping").on_hover_text("Bump mapping changes surface normals according to a texture.");
            ui.checkbox(
                &mut opts.bsdf_opts.disable_shading_normal,
                "Disable Shading Normals",
            ).on_hover_text("If on, interpolate shading normals of each triangle (if present). If off, use geometric normals");
            ui.checkbox(
                &mut opts.bsdf_opts.disable_ambient,
                "Disable Ambient Phong Component",
            ).on_hover_text("The ambient term isn't physically accurate and can lead to very unrealistic looking images");
            ui.checkbox(
                &mut opts.bsdf_opts.disable_dissolve,
                "Disable Dissolve Phong Component",
            ).on_hover_text("The dissolve component approximates transparency by probabilistically not counting intersections");
            ui.separator();

            let mut num_threads = self
                .job
                .render_opts
                .num_threads
                .unwrap_or(rayon::current_num_threads());
            Slider::new(&mut opts.spp, 1..=100_000)
                .logarithmic(true)
                .update_while_editing(false)
                .text("Samples per Pixel")
                .ui(ui);
            let max_threads = rayon::current_num_threads() * 2;
            Slider::new(&mut num_threads, 1..=max_threads)
                .logarithmic(true)
                .update_while_editing(false)
                .text("# Threads")
                .ui(ui);
            Slider::new(&mut opts.max_depth, 1..=1000)
                .logarithmic(true)
                .update_while_editing(false)
                .text("Max Depth")
                .ui(ui);
            Slider::new(&mut opts.min_rr_depth, 1..=1000)
                .logarithmic(true)
                .update_while_editing(false)
                .text("Min RR Depth")
                .ui(ui);
            Slider::new(&mut opts.min_rr_prob, 0. ..=0.1)
                .update_while_editing(false)
                .text("Min RR Probability")
                .ui(ui);

            Slider::new(&mut opts.firefly_threshold, 1. ..=10000.)
                .logarithmic(true)
                .update_while_editing(false)
                .text("Firefly Threshold")
                .ui(ui);

            ui.checkbox(&mut opts.sample_bsdf, "Sample BSDF").on_hover_text("If off, an ideally diffuse cosine BSDF is sampled instead. Useful for debugging BSDF sampling issues");
            ui.checkbox(&mut opts.sample_lights, "Sample Lights").on_hover_text("If on, perform MIS between the BSDF and light sources.");

            ComboBox::from_label("Debug")
                .selected_text(opts.debug_info.to_string())
                .show_ui(ui, |ui| {
                    for opt in DebugInfo::iter() {
                        ui.selectable_value(&mut opts.debug_info, opt, opt.to_string());
                    }
                });
            opts.num_threads = Some(num_threads);
            if opts != self.job.render_opts {
                self.job.camera.stop.store(true, Relaxed);
                self.job.camera = Camera::new(*self.cam_opts());
                self.job.render_opts = opts;
                self.start_render();
                return;
            }

            ui.separator();

            if !self.job.camera.stop.load(Relaxed) {
                ui.label(format!(
                    "Started rendering {:.1}s ago",
                    self.render_start.elapsed().as_secs_f64()
                ));
                if ui.button("Stop").on_hover_text("Stop rendering").clicked() {
                    self.job.camera.stop.store(true, Relaxed);
                    self.elapsed = Some(self.render_start.elapsed());
                }
            } else {
                if self.elapsed.is_none() {
                    self.elapsed = Some(self.render_start.elapsed());
                }
                ui.label(format!(
                    "Rendering took {:.1}s",
                    self.elapsed.unwrap().as_secs_f64()
                ));
            }
        });
    }

    fn handle_close(&mut self, ui: &mut Ui) {
        if ui.input(|i| i.key_pressed(Key::Escape) || i.viewport().close_requested()) {
            self.request_close = true;
            if !self.close {
                ui.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
        }
        if self.request_close {
            egui::Window::new("Are you sure you want to quit?")
                .resizable(false)
                .collapsible(false)
                .show(ui.ctx(), |ui| {
                    ui.horizontal(|ui| {
                        ui.add_space(160.);
                        if ui.button("No").clicked() {
                            self.request_close = false;
                        }
                        ui.add_space(16.);
                        if ui.input(|i| i.key_pressed(Key::Enter)) || ui.button("Yes").clicked() {
                            self.close = true;
                            self.job.camera.stop.store(true, Relaxed);
                            ui.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    })
                });
        }
    }

    fn move_cam(dir: Vec3) -> Box<dyn Fn(&Camera) -> Camera> {
        let f = move |cam: &Camera| {
            let opts = cam.opts().move_rel(dir * 2.);
            Camera::new(opts)
        };
        Box::new(f)
    }

    fn rotate_cam(axis: Vec3) -> Box<dyn Fn(&Camera) -> Camera> {
        let f = move |cam: &Camera| {
            let opts = cam.opts().rotate_rel(axis);
            Camera::new(opts)
        };
        Box::new(f)
    }

    fn handle_camera(&mut self, ui: &mut Ui) {
        if ui.text_edit_focused() || ui.input(|i| i.modifiers.ctrl) {
            return;
        }
        let s = if ui.input(|i| i.modifiers.shift) {
            5.
        } else if ui.input(|i| i.modifiers.alt) {
            1. / 64.
        } else {
            0.25
        };
        let actions = [
            (Key::W, Self::move_cam(s * Vec3::new(0., 0., 1.))),
            (Key::ArrowUp, Self::move_cam(s * Vec3::new(0., 0., 1.))),
            (Key::S, Self::move_cam(s * Vec3::new(0., 0., -1.))),
            (Key::ArrowDown, Self::move_cam(s * Vec3::new(0., 0., -1.))),
            (Key::A, Self::move_cam(s * Vec3::new(-1., 0., 0.))),
            (Key::ArrowLeft, Self::move_cam(s * Vec3::new(-1., 0., 0.))),
            (Key::D, Self::move_cam(s * Vec3::new(1., 0., 0.))),
            (Key::ArrowRight, Self::move_cam(s * Vec3::new(1., 0., 0.))),
            (Key::Q, Self::move_cam(s * Vec3::new(0., 1., 0.))),
            (Key::PageUp, Self::move_cam(s * Vec3::new(0., 1., 0.))),
            (Key::E, Self::move_cam(s * Vec3::new(0., -1., 0.))),
            (Key::PageDown, Self::move_cam(s * Vec3::new(0., -1., 0.))),
            (Key::Z, Self::rotate_cam(s * -Vec3::y())),
            (Key::X, Self::rotate_cam(s * Vec3::y())),
            (Key::R, Self::rotate_cam(s * -Vec3::x())),
            (Key::F, Self::rotate_cam(s * Vec3::x())),
            (Key::C, Self::rotate_cam(s * Vec3::z())),
            (Key::V, Self::rotate_cam(s * -Vec3::z())),
        ];
        for (key, cmd) in &actions {
            if ui.input(|i| i.key_pressed(*key)) {
                self.job.camera.stop.store(true, Relaxed);
                self.job.camera = cmd(&self.job.camera);
                self.start_render();
            }
        }
    }
}

impl eframe::App for Gui {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut Frame) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            Panel::top("top bar").show_inside(ui, |ui| {
                egui::MenuBar::new().ui(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.add(Button::new("⤓ Import")).clicked() {
                            self.file_dialog.pick_file();
                        }
                        ui.separator();
                        if ui
                            .add_enabled(self.elapsed.is_some(), Button::new("🖫 Save"))
                            .clicked()
                        {
                            let film = self.job.camera.film.lock().unwrap();
                            let path = std::path::Path::new("output.ppm");
                            if let Err(e) = write_ppm(&*film, path) {
                                self.error = Some(e.to_string());
                            }
                        }
                        ui.separator();
                        if ui
                            .add_enabled(self.elapsed.is_some(), Button::new("🖫 Save As"))
                            .clicked()
                        {
                            self.file_dialog.save_file();
                        }
                        ui.separator();
                        if ui.add_enabled(self.elapsed.is_some(), Button::new("Save greyscale")).clicked() {
                            let film = self.job.camera.film.lock().unwrap();
                            let path = std::path::Path::new("output.ppm");
                            if let Err(e) = write_greyscale_dbg(&*film, path) {
                                self.error = Some(e.to_string());
                            }
                        }
                        ui.separator();
                        if ui.button("🗙 Quit").on_hover_text("Exit the program").clicked() {
                            self.request_close = true;
                        }
                    })
                });
            });
            if ui.input(|ui| ui.modifiers.ctrl && ui.key_pressed(Key::S)) {
                self.file_dialog.save_file();
            }

            self.file_dialog.update(ui);
            if let Some(path) = self.file_dialog.take_picked() {
                match self.file_dialog.mode() {
                    DialogMode::PickFile => {
                        match import_scene_from_obj(&path) {
                            Err(e) => {
                                self.error = Some(e.to_string());
                            }
                            Ok(job) => {
                                self.job = job;
                                self.start_render();
                            }
                        }
                    }
                    DialogMode::SaveFile => {

                let film = self.job.camera.film.lock().unwrap();
                if let Err(e) = write_image(&*film, &path) {
                    self.error = Some(e.to_string());
                }
                    }
                    _ => {}
                }
            }

            self.handle_camera(ui);

            ComboBox::from_label("Scene")
                .selected_text(self.scene.to_string())
                .show_ui(ui, |ui| {
                    for scene in Scenes::iter() {
                        ui.selectable_value(&mut self.scene, scene, scene.to_string());
                    }
                });
            if self.scene != self.last_scene {
                if let Err(err) = self.start_render_scene(self.scene) {
                    self.error = Some(format!("Couldn't load {0}: {err}", self.scene));
                }
                self.last_scene = self.scene;
            }
            if let Some(err) = self.error.clone() {
                egui::Window::new("Error")
                    .resizable(false)
                    .collapsible(false)
                    .show(ui.ctx(), |ui| {
                        ScrollArea::vertical().show(ui, |ui| {
                            ui.label(err);
                        });
                        if ui.button("Ok").clicked() || ui.input(|i| i.key_pressed(Key::Enter)) {
                            self.error = None;
                        }
                    });
            }

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    let image = self.job.camera.film.lock().unwrap();
                    let img = if self.job.render_opts.debug_info.greyscale(){
                        image.normalize_min_max().to_rgba_image()
                    } else {
                        image.to_rgba_image()
                    };
                    drop(image);
                    let img = ColorImage::from_rgba_unmultiplied(
                        [img.width() as _, img.height() as _],
                        &img,
                    );
                    let ratio = img.width() as f32 / img.height() as f32;
                    self.texture.set(img, egui::TextureOptions::LINEAR);
                    let img = Image::new(&self.texture);
                    let window_size = ui.content_rect();
                    let mut img_size = (egui::Vec2::new(window_size.width(), window_size.height()) - egui::Vec2::new(250., 100.)) * 0.9;
                    img_size.x = img_size.x.min(img_size.y * ratio);
                    let img = img.maintain_aspect_ratio(true).fit_to_exact_size(img_size);
                    ui.add(img);
                    if self.elapsed.is_none() {
                        ui.request_repaint_after(Duration::from_millis(200));
                    }
                    let total_samples = self.job.camera.total_samples(self.job.render_opts.spp);
                    ProgressBar::new(
                        (self.job.camera.samples_rendered.load(Relaxed) as f64
                            / total_samples as f64) as f32,
                    )
                    .show_percentage()
                    .desired_width(img_size.x)
                    .ui(ui);

                    if !self.request_close {
                        ui.label("WASDQE or arrow keys, page up/down to move\nZXCVFR to rotate\nShift / Alt to go faster / slower");
                    }
                });

                self.text(ui);
            });

            self.handle_close(ui);
        });
    }
}

pub fn gui() -> eframe::Result {
    let opts = eframe::NativeOptions::default();
    eframe::run_native(
        "ray tracer",
        opts,
        Box::new(|cc| Ok(Box::new(Gui::new(cc, Scenes::Default)?))),
    )
}

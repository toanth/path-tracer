use crate::camera::Camera;
use crate::common::{Res, Vec3};
use crate::{RenderJob, Scenes, select_scene};
use eframe::{Frame, egui};
use egui::{ColorImage, ComboBox, Image, Key, ProgressBar, ScrollArea, Ui, Widget};
use std::sync::atomic::Ordering::Relaxed;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use strum::IntoEnumIterator;

struct Gui {
    request_close: bool,
    close: bool,
    error: Option<String>,
    scene: Scenes,
    last_scene: Scenes,
    job: RenderJob,
    texture: egui::TextureHandle,
    total_samples: u64, // TODO: Remove
}

impl Gui {
    fn new(cc: &eframe::CreationContext, scene: Scenes) -> Res<Self> {
        let job = select_scene(scene)?;
        let camera = job.camera.clone();
        let total_samples = camera.total_samples(job.render_opts.spp);
        let job_copy = job.clone();
        thread::spawn(move || job_copy.render_interactive());
        let texture = cc.egui_ctx.load_texture(
            "result",
            ColorImage::example(),
            egui::TextureOptions::NEAREST,
        );
        let res = Self {
            request_close: false,
            close: false,
            error: None,
            scene,
            last_scene: scene,
            job,
            texture,
            total_samples,
        };
        Ok(res)
    }

    fn start_render_scene(&mut self, scene: Scenes) -> Res<JoinHandle<()>> {
        self.job.camera.stop.store(true, Relaxed);
        self.job = select_scene(scene)?;
        self.total_samples = self.job.camera.total_samples(self.job.render_opts.spp);
        self.start_render()
    }

    fn start_render(&mut self) -> Res<JoinHandle<()>> {
        let job = self.job.clone();
        Ok(thread::spawn(move || job.render_interactive()))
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
                        if ui.button("No").clicked() {
                            self.request_close = false;
                        }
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
        let actions = [
            (Key::W, Self::move_cam(Vec3::new(0., 0., 1.))),
            (Key::ArrowUp, Self::move_cam(Vec3::new(0., 0., 1.))),
            (Key::S, Self::move_cam(Vec3::new(0., 0., -1.))),
            (Key::ArrowDown, Self::move_cam(Vec3::new(0., 0., -1.))),
            (Key::A, Self::move_cam(Vec3::new(-1., 0., 0.))),
            (Key::ArrowLeft, Self::move_cam(Vec3::new(-1., 0., 0.))),
            (Key::D, Self::move_cam(Vec3::new(1., 0., 0.))),
            (Key::ArrowRight, Self::move_cam(Vec3::new(1., 0., 0.))),
            (Key::Q, Self::move_cam(Vec3::new(0., 1., 0.))),
            (Key::PageUp, Self::move_cam(Vec3::new(0., 1., 0.))),
            (Key::E, Self::move_cam(Vec3::new(0., -1., 0.))),
            (Key::PageDown, Self::move_cam(Vec3::new(0., -1., 0.))),
            (Key::Z, Self::rotate_cam(-Vec3::y())),
            (Key::X, Self::rotate_cam(Vec3::y())),
            (Key::R, Self::rotate_cam(-Vec3::x())),
            (Key::F, Self::rotate_cam(Vec3::x())),
            (Key::C, Self::rotate_cam(Vec3::z())),
            (Key::V, Self::rotate_cam(-Vec3::z())),
        ];
        for (key, cmd) in &actions {
            if ui.input(|i| i.key_pressed(*key)) {
                self.job.camera.stop.store(true, Relaxed);
                self.job.camera = cmd(&self.job.camera);
                self.start_render().unwrap();
            }
        }
    }
}

impl eframe::App for Gui {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut Frame) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Ray Tracer");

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
                    self.error = Some(err.to_string());
                }
                self.last_scene = self.scene;
            }
            if let Some(err) = self.error.clone() {
                egui::Window::new("Failed to open scene")
                    .resizable(false)
                    .collapsible(false)
                    .show(ui.ctx(), |ui| {
                        ScrollArea::vertical().show(ui, |ui| {
                            ui.label(format!("Couldn't load {0}: {err}", self.scene));
                        });
                        if ui.button("Ok").clicked() || ui.input(|i| i.key_pressed(Key::Enter)) {
                            self.error = None;
                        }
                    });
            }

            ScrollArea::vertical().show(ui, |ui| {
                let img = self.job.camera.film.lock().unwrap().to_rgba_image();
                let img =
                    ColorImage::from_rgba_unmultiplied([img.width() as _, img.height() as _], &img);
                self.texture.set(img, egui::TextureOptions::NEAREST);
                let img = Image::new(&self.texture);
                ui.add(img);
                ui.request_repaint_after(Duration::from_millis(200));

                ProgressBar::new(
                    (self.job.camera.samples_rendered.load(Relaxed) as f64
                        / self.total_samples as f64) as f32,
                )
                .show_percentage()
                .ui(ui);

                if !self.request_close {
                    ui.label("press escape to close");
                }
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

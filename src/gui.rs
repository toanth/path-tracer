use crate::common::Res;
use crate::film::Film;
use crate::{Scenes, select_scene};
use eframe::{Frame, egui};
use egui::{ColorImage, ComboBox, Image, Key, ScrollArea, Ui};
use std::sync::{Arc, Mutex};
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
    film: Arc<Mutex<Film>>,
    texture: egui::TextureHandle,
}

impl Gui {
    fn new(cc: &eframe::CreationContext, scene: Scenes) -> Res<Self> {
        let job = select_scene(scene)?;
        let film = job.camera.film.clone();
        thread::spawn(move || job.do_render());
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
            film,
            texture,
        };
        Ok(res)
    }

    fn start_render_scene(&mut self, scene: Scenes) -> Res<JoinHandle<()>> {
        let job = select_scene(scene)?;
        self.film = job.camera.film.clone();
        Ok(thread::spawn(move || job.do_render()))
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
                            ui.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    })
                });
        }
    }
}

impl eframe::App for Gui {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut Frame) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Ray Tracer");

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
                let img = self.film.lock().unwrap().to_rgba_image();
                let img =
                    ColorImage::from_rgba_unmultiplied([img.width() as _, img.height() as _], &img);
                self.texture.set(img, egui::TextureOptions::NEAREST);
                let img = Image::new(&self.texture);
                ui.add(img);
                ui.request_repaint_after(Duration::from_millis(200));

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

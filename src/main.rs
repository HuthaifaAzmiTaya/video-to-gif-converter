use eframe::egui;
use eframe::egui::{Color32, RichText, TextStyle, Vec2, Sense, Response, Context, Layout, Align, Ui};
use eframe::epaint::{text::LayoutJob, Stroke, Rect};
use ffmpeg_next::format::{input, Pixel};
use ffmpeg_next::media::Type;
use ffmpeg_next::frame::Video;
use ffmpeg_next::software::scaling::Context as ScalingContext;
use ffmpeg_next::Error as FfmpegError;
use std::sync::{Arc, Mutex};
use std::path::{Path, PathBuf};
use std::fs;
use std::time::{Duration, Instant};
use serde::{Deserialize, Serialize};
use chrono::{DateTime, Local};
use anyhow::{Result, anyhow};
use gif::{Frame, Encoder, SetParameter};
use image::RgbaImage;
use tokio::sync::mpsc;

// Application State
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AppState {
    video_path: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    selected_segments: Vec<VideoSegment>,
    custom_name: String,
    workspace_file: Option<PathBuf>,
    theme: ThemeSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VideoSegment {
    start_time: Duration,
    end_time: Duration,
    name: String,
    generated: bool,
    output_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ThemeSettings {
    primary_color: String,
    secondary_color: String,
    background_color: String,
    text_color: String,
    accent_color: String,
}

impl Default for ThemeSettings {
    fn default() -> Self {
        Self {
            primary_color: "#3b82f6".to_string(), // blue-500
            secondary_color: "#8b5cf6".to_string(), // violet-500
            background_color: "#ffffff".to_string(), // white
            text_color: "#1f2937".to_string(), // gray-800
            accent_color: "#10b981".to_string(), // emerald-500
        }
    }
}

impl ThemeSettings {
    fn to_egui_colors(&self) -> egui::Visuals {
        let primary = hex_to_color(&self.primary_color);
        let secondary = hex_to_color(&self.secondary_color);
        let background = hex_to_color(&self.background_color);
        let text = hex_to_color(&self.text_color);
        let accent = hex_to_color(&self.accent_color);

        egui::Visuals {
            window_rounding: egui::Rounding::same(12.0),
            button_frame: true,
            widgets: egui::Widgets {
                noninteractive: egui::style::WidgetVisuals {
                    bg_fill: background,
                    bg_stroke: Stroke::new(1.0, background),
                    fg_stroke: Stroke::new(1.0, text),
                    rounding: egui::Rounding::same(8.0),
                    expansion: 0.0,
                },
                inactive: egui::style::WidgetVisuals {
                    bg_fill: primary,
                    bg_stroke: Stroke::new(1.0, primary),
                    fg_stroke: Stroke::new(1.0, background),
                    rounding: egui::Rounding::same(8.0),
                    expansion: 0.0,
                },
                hovered: egui::style::WidgetVisuals {
                    bg_fill: secondary,
                    bg_stroke: Stroke::new(1.0, secondary),
                    fg_stroke: Stroke::new(1.0, background),
                    rounding: egui::Rounding::same(8.0),
                    expansion: 2.0,
                },
                active: egui::style::WidgetVisuals {
                    bg_fill: accent,
                    bg_stroke: Stroke::new(1.0, accent),
                    fg_stroke: Stroke::new(1.0, background),
                    rounding: egui::Rounding::same(8.0),
                    expansion: 1.0,
                },
                // ... other widget styles
            },
            ..Default::default()
        }
    }
}

// Video Processing
#[derive(Debug)]
struct VideoInfo {
    duration: Duration,
    width: u32,
    height: u32,
    frame_rate: f64,
    pixel_format: Pixel,
}

#[derive(Debug)]
struct VideoProcessor {
    video_info: Option<VideoInfo>,
    scaling_context: Option<ScalingContext>,
    frame_buffer: Arc<Mutex<Vec<RgbaImage>>>,
    processing: Arc<Mutex<bool>>,
    progress: Arc<Mutex<f64>>,
}

impl VideoProcessor {
    fn new() -> Self {
        Self {
            video_info: None,
            scaling_context: None,
            frame_buffer: Arc::new(Mutex::new(Vec::new())),
            processing: Arc::new(Mutex::new(false)),
            progress: Arc::new(Mutex::new(0.0)),
        }
    }

    async fn load_video(&mut self, path: &Path) -> Result<VideoInfo> {
        let mut ictx = input(&path)?;
        let mut video_stream = None;
        let mut video_decoder = None;

        for stream in ictx.streams() {
            if stream.parameters().type_() == Type::Video {
                video_stream = Some(stream);
                video_decoder = Some(stream.codec().decoder().video()?);
                break;
            }
        }

        let video_stream = video_stream.ok_or_else(|| anyhow!("No video stream found"))?;
        let mut video_decoder = video_decoder.ok_or_else(|| anyhow!("No video decoder found"))?;

        // Get video info
        let (width, height) = video_decoder.width().max(video_decoder.height());
        let frame_rate = video_decoder.frame_rate().unwrap_or(30.0);
        let duration = Duration::from_secs(ictx.duration() / 1000);

        // Create scaling context
        let scaling_context = ScalingContext::get(
            video_decoder.format(),
            video_decoder.width(),
            video_decoder.height(),
            Pixel::RGBA,
            width,
            height,
            ffmpeg_next::software::scaling::Flag::BILINEAR,
        )?;

        self.video_info = Some(VideoInfo {
            duration,
            width,
            height,
            frame_rate,
            pixel_format: Pixel::RGBA,
        });

        self.scaling_context = Some(scaling_context);

        Ok(self.video_info.as_ref().unwrap().clone())
    }

    async fn extract_frames(&self, path: &Path, segment: &VideoSegment) -> Result<Vec<RgbaImage>> {
        let mut ictx = input(&path)?;
        let mut video_stream = None;
        let mut video_decoder = None;

        for stream in ictx.streams() {
            if stream.parameters().type_() == Type::Video {
                video_stream = Some(stream);
                video_decoder = Some(stream.codec().decoder().video()?);
                break;
            }
        }

        let video_stream = video_stream.ok_or_else(|| anyhow!("No video stream found"))?;
        let mut video_decoder = video_decoder.ok_or_else(|| anyhow!("No video decoder found"))?;
        let mut video_index = video_stream.index();

        let mut frames = Vec::new();
        let mut scaling_context = self.scaling_context.as_ref().unwrap().clone();

        let start_pts = (segment.start_time.as_secs_f64() * self.video_info.as_ref().unwrap().frame_rate) as i64;
        let end_pts = (segment.end_time.as_secs_f64() * self.video_info.as_ref().unwrap().frame_rate) as i64;

        let mut frame_count = 0;
        let total_frames = (end_pts - start_pts) as usize;

        let (tx, mut rx) = mpsc::channel(100);

        // Processing thread
        let processing = self.processing.clone();
        let progress = self.progress.clone();
        let frame_buffer = self.frame_buffer.clone();

        tokio::spawn(async move {
            *processing.lock().unwrap() = true;
            *progress.lock().unwrap() = 0.0;

            let mut frame = Video::empty();
            let mut pts = 0;

            while ictx.read_frame(&mut frame).is_ok() {
                if frame.stream_index() != video_index as i32 {
                    continue;
                }

                pts = frame.pts().unwrap_or(0);

                if pts >= start_pts && pts <= end_pts {
                    let mut rgb_frame = Video::empty();
                    scaling_context.run(&frame, &mut rgb_frame).unwrap();

                    let width = rgb_frame.width() as u32;
                    let height = rgb_frame.height() as u32;
                    let mut rgba_image = RgbaImage::new(width, height);

                    for y in 0..height {
                        for x in 0..width {
                            let pixel_index = (y * width + x) as usize;
                            let rgb_pixel = rgb_frame.data()[pixel_index..pixel_index + 3].try_into().unwrap();
                            let rgba = [rgb_pixel[0], rgb_pixel[1], rgb_pixel[2], 255];
                            rgba_image.put_pixel(x, y, image::Rgba(rgba));
                        }
                    }

                    if let Ok(mut buffer) = frame_buffer.lock() {
                        buffer.push(rgba_image);
                    }

                    let current_progress = (frame_count as f64 / total_frames as f64) * 100.0;
                    *progress.lock().unwrap() = current_progress;
                }

                frame_count += 1;
            }

            *processing.lock().unwrap() = false;
            *progress.lock().unwrap() = 100.0;
        });

        // Wait for processing to complete
        while *processing.lock().unwrap() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        Ok(frame_buffer.lock().unwrap().clone())
    }

    async fn create_gif(&self, frames: &[RgbaImage], output_path: &Path, segment: &VideoSegment) -> Result<()> {
        let mut encoder = Encoder::new(File::create(output_path)?, frames[0].width(), frames[0].height(), &[])?;
        encoder.set(Repeat::Infinite)?;

        for (i, frame) in frames.iter().enumerate() {
            let mut gif_frame = Frame::from_rgb(frame.width() as u16, frame.height() as u16, &frame);
            gif_frame.delay = (1000.0 / self.video_info.as_ref().unwrap().frame_rate) as u16;
            encoder.write_frame(&gif_frame)?;
        }

        Ok(())
    }
}

// GUI Components
struct VideoToGifApp {
    state: AppState,
    processor: VideoProcessor,
    video_preview: Option<RgbaImage>,
    timeline_progress: f32,
    is_dragging: bool,
    drag_start: Option<Duration>,
    drag_end: Option<Duration>,
    processing_segments: Vec<String>,
    show_settings: bool,
    workspace_loaded: bool,
    error_message: Option<String>,
    success_message: Option<String>,
}

impl VideoToGifApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut state = AppState {
            video_path: None,
            output_dir: None,
            selected_segments: Vec::new(),
            custom_name: String::new(),
            workspace_file: None,
            theme: ThemeSettings::default(),
        };

        // Try to load workspace
        if let Some(workspace_path) = Self::get_default_workspace_path() {
            if let Ok(loaded_state) = Self::load_workspace(&workspace_path) {
                state = loaded_state;
                state.workspace_file = Some(workspace_path);
            }
        }

        // Apply theme
        if let Some(visuals) = state.theme.to_egui_colors() {
            cc.egui_ctx.set_visuals(visuals);
        }

        Self {
            state,
            processor: VideoProcessor::new(),
            video_preview: None,
            timeline_progress: 0.0,
            is_dragging: false,
            drag_start: None,
            drag_end: None,
            processing_segments: Vec::new(),
            show_settings: false,
            workspace_loaded: false,
            error_message: None,
            success_message: None,
        }
    }

    fn get_default_workspace_path() -> Option<PathBuf> {
        let mut path = dirs::config_dir()?;
        path.push("video-to-gif-converter");
        path.push("workspace.json");
        Some(path)
    }

    fn load_workspace(path: &Path) -> Result<AppState> {
        let content = fs::read_to_string(path)?;
        let state: AppState = serde_json::from_str(&content)?;
        Ok(state)
    }

    fn save_workspace(&self) -> Result<()> {
        if let Some(workspace_path) = &self.state.workspace_file {
            let content = serde_json::to_string_pretty(&self.state)?;
            fs::write(workspace_path, content)?;
        }
        Ok(())
    }

    fn format_duration(duration: Duration) -> String {
        let secs = duration.as_secs();
        let minutes = secs / 60;
        let seconds = secs % 60;
        format!("{:02}:{:02}", minutes, seconds)
    }

    fn hex_to_color(hex: &str) -> Color32 {
        let hex = hex.trim_start_matches('#');
        let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(0);
        let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(0);
        let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(0);
        Color32::from_rgb(r, g, b)
    }

    fn draw_header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.heading("🎬 Video to GIF Converter");
                ui.label("Beautiful video segment to GIF conversion tool");
            });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("⚙️").on_hover_text("Settings").clicked() {
                    self.show_settings = !self.show_settings;
                }

                if ui.button("💾").on_hover_text("Save Workspace").clicked() {
                    if let Err(e) = self.save_workspace() {
                        self.error_message = Some(format!("Failed to save workspace: {}", e));
                    } else {
                        self.success_message = Some("Workspace saved successfully!".to_string());
                    }
                }

                if ui.button("📂").on_hover_text("Load Workspace").clicked() {
                    if let Some(path) = dialog::FileDialog::new()
                        .add_filter("JSON", &["json"])
                        .show_open_single_file()
                        .unwrap()
                    {
                        if let Ok(loaded_state) = Self::load_workspace(&path.clone()) {
                            self.state = loaded_state;
                            self.state.workspace_file = Some(path);
                            self.workspace_loaded = true;
                            self.success_message = Some("Workspace loaded successfully!".to_string());
                        } else {
                            self.error_message = Some("Failed to load workspace".to_string());
                        }
                    }
                }
            });
        });
    }

    fn draw_file_selection(&mut self, ui: &mut Ui) {
        ui.group(|ui| {
            ui.label("📁 Video File Selection");
            
            let drop_rect = ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), 100.0),
                Layout::top_down(Align::Center),
                |ui| {
                    let response = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 80.0),
                        Sense::hover(),
                    );
                    
                    if response.hovered() {
                        ui.painter().rect_filled(
                            response.rect,
                            egui::Rounding::same(12.0),
                            egui::Color32::from_rgb(59, 130, 246).with_alpha(0.1),
                        );
                    }

                    ui.centered_and_justified(|ui| {
                        ui.label(RichText::new("Drag & drop video file here")
                            .size(16.0)
                            .color(VideoToGifApp::hex_to_color(&self.state.theme.primary_color)));
                        
                        ui.label("or");
                        
                        if ui.button("Browse Files").clicked() {
                            if let Some(path) = dialog::FileDialog::new()
                                .add_filter("Video", &["mp4", "avi", "mov", "mkv", "webm"])
                                .show_open_single_file()
                                .unwrap()
                            {
                                self.state.video_path = Some(path.clone());
                                self.load_video_info(&path);
                            }
                        }
                    });
                    
                    response
                },
            ).inner[0].response;

            // Handle drag and drop
            if let Some(file_path) = drop_rect.hovered_data_hover_pos() {
                if ui.input(|i| i.pointer.any_released()) {
                    if let Some(path) = drop_rect.hovered_data_hover_pos() {
                        if let Some(path) = drop_rect.hovered_data_hover_pos() {
                            // This is a simplified version - in reality you'd need to get the dropped file path
                        }
                    }
                }
            }

            if let Some(video_path) = &self.state.video_path {
                ui.label(format!("Selected: {}", video_path.file_name().unwrap().to_string_lossy()));
            }
        });
    }

    fn load_video_info(&mut self, path: &Path) {
        tokio::spawn({
            let processor = self.processor.clone();
            let path = path.to_path_buf();
            
            async move {
                match processor.load_video(&path).await {
                    Ok(video_info) => {
                        // Update UI with video info
                    }
                    Err(e) => {
                        // Update UI with error
                    }
                }
            }
        });
    }

    fn draw_timeline(&mut self, ui: &mut Ui) {
        if self.state.video_path.is_none() {
            return;
        }

        ui.group(|ui| {
            ui.label("🎬 Timeline Selection");
            
            let timeline_height = 60.0;
            let timeline_width = ui.available_width();
            
            // Timeline background
            let timeline_rect = ui.allocate_ui_with_layout(
                Vec2::new(timeline_width, timeline_height),
                Layout::top_down(Align::Center),
                |ui| {
                    ui.painter().rect_filled(
                        ui.ctx().available_rect_before_wrap().shrink2(egui::vec2(10.0, 5.0)),
                        egui::Rounding::same(6.0),
                        egui::Color32::from_rgb(243, 244, 246),
                    );
                    
                    ui.allocate_ui_at_rect(ui.ctx().available_rect_before_wrap().shrink2(egui::vec2(10.0, 5.0)), |ui| {
                        ui.horizontal(|ui| {
                            // Timeline scale
                            let duration = self.processor.video_info.as_ref().unwrap().duration;
                            let total_seconds = duration.as_secs_f32();
                            
                            // Draw timeline markers
                            for i in 0..=10 {
                                let x = (i as f32 / 10.0) * timeline_width;
                                let time = Duration::from_secs_f32((i as f32 / 10.0) * total_seconds);
                                
                                ui.painter().line_segment(
                                    [egui::pos2(x, 0.0), egui::pos2(x, timeline_height)],
                                    egui::Stroke::new(1.0, egui::Color32::from_rgb(156, 163, 175)),
                                );
                                
                                ui.painter().text(
                                    egui::pos2(x, timeline_height + 15.0),
                                    egui::AlignCenter,
                                    Self::format_duration(time),
                                    egui::FontId::proportional(12.0),
                                    egui::Color32::from_rgb(75, 85, 99),
                                );
                            }
                            
                            // Draw selected segments
                            for segment in &self.state.selected_segments {
                                let start_x = (segment.start_time.as_secs_f32() / total_seconds) * timeline_width;
                                let end_x = (segment.end_time.as_secs_f32() / total_seconds) * timeline_width;
                                let width = end_x - start_x;
                                
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(start_x, 10.0),
                                        egui::vec2(width, timeline_height - 20.0),
                                    ),
                                    egui::Rounding::same(4.0),
                                    egui::Color32::from_rgb(139, 92, 246).with_alpha(0.3),
                                );
                                
                                ui.painter().rect_stroke(
                                    egui::Rect::from_min_size(
                                        egui::pos2(start_x, 10.0),
                                        egui::vec2(width, timeline_height - 20.0),
                                    ),
                                    egui::Rounding::same(4.0),
                                    egui::Stroke::new(2.0, egui::Color32::from_rgb(139, 92, 246)),
                                );
                            }
                            
                            // Draw current selection
                            if let Some(start) = self.drag_start {
                                if let Some(end) = self.drag_end {
                                    let start_x = (start.as_secs_f32() / total_seconds) * timeline_width;
                                    let end_x = (end.as_secs_f32() / total_seconds) * timeline_width;
                                    let width = (end_x - start_x).abs();
                                    let x = start_x.min(end_x);
                                    
                                    ui.painter().rect_filled(
                                        egui::Rect::from_min_size(
                                            egui::pos2(x, 10.0),
                                            egui::vec2(width, timeline_height - 20.0),
                                        ),
                                        egui::Rounding::same(4.0),
                                        egui::Color32::from_rgb(16, 185, 129).with_alpha(0.5),
                                    );
                                }
                            }
                            
                            // Playhead
                            let current_time = Duration::from_secs_f32(self.timeline_progress * total_seconds);
                            let playhead_x = (current_time.as_secs_f32() / total_seconds) * timeline_width;
                            
                            ui.painter().line_segment(
                                [egui::pos2(playhead_x, 0.0), egui::pos2(playhead_x, timeline_height)],
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(239, 68, 68)),
                            );
                            
                            ui.painter().triangle_filled(
                                [
                                    egui::pos2(playhead_x - 6.0, timeline_height),
                                    egui::pos2(playhead_x + 6.0, timeline_height),
                                    egui::pos2(playhead_x, timeline_height + 12.0),
                                ],
                                egui::Color32::from_rgb(239, 68, 68),
                            );
                            
                            // Timeline interaction
                            let response = ui.allocate_response(egui::Vec2::new(timeline_width, timeline_height));
                            
                            if response.clicked() {
                                let relative_x = response.hover_pos().unwrap().x - response.rect.min.x;
                                let new_time = (relative_x / timeline_width) * total_seconds;
                                self.timeline_progress = new_time / total_seconds;
                            }
                            
                            response
                        });
                    });
                    
                    ui.ctx().available_rect_before_wrap()
                },
            ).inner[0].response;
        });
    }

    fn draw_segment_controls(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if ui.button("➕ Add Segment").clicked() {
                if let (Some(start), Some(end)) = (self.drag_start, self.drag_end) {
                    if start < end {
                        let segment = VideoSegment {
                            start_time: start,
                            end_time: end,
                            name: format!("Segment {}", self.state.selected_segments.len() + 1),
                            generated: false,
                            output_path: None,
                        };
                        self.state.selected_segments.push(segment);
                    }
                }
            }

            if ui.button("🗑️ Clear All").clicked() {
                self.state.selected_segments.clear();
            }

            if ui.button("🎯 Select All").clicked() {
                if let Some(video_info) = self.processor.video_info.as_ref() {
                    let segment = VideoSegment {
                        start_time: Duration::ZERO,
                        end_time: video_info.duration,
                        name: "Full Video".to_string(),
                        generated: false,
                        output_path: None,
                    };
                    self.state.selected_segments.clear();
                    self.state.selected_segments.push(segment);
                }
            }
        });

        // List selected segments
        for (i, segment) in self.state.selected_segments.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{}: {} - {}", i + 1, 
                    Self::format_duration(segment.start_time),
                    Self::format_duration(segment.end_time)));
                
                if ui.button("🗑️").small().clicked() {
                    self.state.selected_segments.remove(i);
                    return;
                }
            });
        }
    }

    fn draw_output_settings(&mut self, ui: &mut Ui) {
        ui.group(|ui| {
            ui.label("⚙️ Output Settings");
            
            ui.horizontal(|ui| {
                ui.label("Custom Name:");
                ui.text_edit_singleline(&mut self.state.custom_name);
                
                if ui.button("📁 Select Output Directory").clicked() {
                    if let Some(path) = dialog::FileDialog::new()
                        .show_open_single_dir()
                        .unwrap()
                    {
                        self.state.output_dir = Some(path);
                    }
                }
            });

            if let Some(output_dir) = &self.state.output_dir {
                ui.label(format!("Output Directory: {}", output_dir.display()));
            }
        });
    }

    fn draw_conversion_controls(&mut self, ui: &mut Ui) {
        ui.group(|ui| {
            ui.label("🚀 Conversion Controls");
            
            if self.state.selected_segments.is_empty() {
                ui.label("No segments selected. Please add segments first.");
                return;
            }

            if self.state.output_dir.is_none() {
                ui.label("Please select an output directory first.");
                return;
            }

            if ui.button("🎬 Convert to GIF").clicked() {
                self.convert_segments();
            }

            // Show progress for currently processing segments
            if !self.processing_segments.is_empty() {
                ui.label("Converting segments:");
                for segment_name in &self.processing_segments {
                    ui.label(format!("🔄 {}", segment_name));
                }
            }
        });
    }

    fn convert_segments(&mut self) {
        if self.state.video_path.is_none() || self.state.output_dir.is_none() {
            return;
        }

        let video_path = self.state.video_path.clone().unwrap();
        let output_dir = self.state.output_dir.clone().unwrap();
        let segments = self.state.selected_segments.clone();
        let custom_name = self.state.custom_name.clone();
        
        tokio::spawn(async move {
            for (i, segment) in segments.iter().enumerate() {
                let segment_name = if custom_name.is_empty() {
                    format!("{}_{}", video_path.file_name().unwrap().to_string_lossy(), i + 1)
                } else {
                    format!("{}_{}", custom_name, i + 1)
                };
                
                let output_path = output_dir.join(format!("{}.gif", segment_name));
                
                // Extract frames
                match processor.extract_frames(&video_path, segment).await {
                    Ok(frames) => {
                        // Create GIF
                        match processor.create_gif(&frames, &output_path, segment).await {
                            Ok(_) => {
                                // Update segment status
                                segment.generated = true;
                                segment.output_path = Some(output_path);
                            }
                            Err(e) => {
                                eprintln!("Failed to create GIF: {}", e);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("Failed to extract frames: {}", e);
                    }
                }
            }
        });
    }

    fn draw_settings_panel(&mut self, ui: &mut Ui) {
        ui.group(|ui| {
            ui.label("🎨 Theme Settings");
            
            ui.horizontal(|ui| {
                ui.label("Primary Color:");
                let mut primary_color = self.state.theme.primary_color.clone();
                ui.text_edit_singleline(&mut primary_color);
                if primary_color != self.state.theme.primary_color {
                    self.state.theme.primary_color = primary_color;
                    if let Some(visuals) = self.state.theme.to_egui_colors() {
                        ui.ctx().set_visuals(visuals);
                    }
                }
            });

            ui.horizontal(|ui| {
                ui.label("Secondary Color:");
                let mut secondary_color = self.state.theme.secondary_color.clone();
                ui.text_edit_singleline(&mut secondary_color);
                if secondary_color != self.state.theme.secondary_color {
                    self.state.theme.secondary_color = secondary_color;
                    if let Some(visuals) = self.state.theme.to_egui_colors() {
                        ui.ctx().set_visuals(visuals);
                    }
                }
            });

            ui.horizontal(|ui| {
                ui.label("Background Color:");
                let mut background_color = self.state.theme.background_color.clone();
                ui.text_edit_singleline(&mut background_color);
                if background_color != self.state.theme.background_color {
                    self.state.theme.background_color = background_color;
                    if let Some(visuals) = self.state.theme.to_egui_colors() {
                        ui.ctx().set_visuals(visuals);
                    }
                }
            });
        });
    }

    fn draw_messages(&mut self, ui: &mut Ui) {
        if let Some(error) = &self.error_message {
            ui.colored_label(egui::Color32::from_rgb(239, 68, 68), format!("❌ {}", error));
            if ui.button("✓").clicked() {
                self.error_message = None;
            }
        }

        if let Some(success) = &self.success_message {
            ui.colored_label(egui::Color32::from_rgb(16, 185, 129), format!("✅ {}", success));
            if ui.button("✓").clicked() {
                self.success_message = None;
            }
        }
    }
}

impl eframe::App for VideoToGifApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            // Header
            self.draw_header(ui);
            
            ui.separator();
            
            // File selection
            self.draw_file_selection(ui);
            
            ui.separator();
            
            // Timeline and segment selection
            if self.state.video_path.is_some() {
                self.draw_timeline(ui);
                ui.separator();
                self.draw_segment_controls(ui);
                ui.separator();
            }
            
            // Output settings
            self.draw_output_settings(ui);
            ui.separator();
            
            // Conversion controls
            self.draw_conversion_controls(ui);
            ui.separator();
            
            // Messages
            self.draw_messages(ui);
            
            // Settings panel (if shown)
            if self.show_settings {
                ui.separator();
                self.draw_settings_panel(ui);
            }
        });
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, self);
    }

    fn on_close_event(&mut self) -> bool {
        // Auto-save workspace on close
        if let Err(e) = self.save_workspace() {
            eprintln!("Failed to save workspace: {}", e);
        }
        true
    }
}

// Main entry point
fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        initial_window_size: Some(Vec2::new(1200.0, 800.0)),
        min_window_size: Some(Vec2::new(800.0, 600.0)),
        centered: true,
        vsync: true,
        hardware_acceleration: eframe::HardwareAcceleration::Preferred,
        ..Default::default()
    };

    eframe::run_native(
        "Video to GIF Converter",
        options,
        Box::new(|cc| Box::new(VideoToGifApp::new(cc))),
    )
}

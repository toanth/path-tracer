use crate::common::Res;
use crate::film::Film;
use image::ImageResult;
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::path::Path;

pub fn write_image(image: &Film, output_file: &Path) -> ImageResult<()> {
    // not all image formats support all buffers, but they don't really specify which they support?
    // so we just try all in turn, starting with the least lossy
    if let Err(e) = image.to_rgba_float_image().save(output_file) {
        if image.to_rgba_image().save(output_file).is_err() {
            if image.to_rgb_image().save(output_file).is_err() {
                return Err(e);
            }
        }
    }
    Ok(())
}

pub fn write_ppm(image: &Film, output_file: &Path) -> Res<()> {
    let file = File::create(output_file)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "P3")?;
    writeln!(writer, "{0} {1}\n255", image.width, image.height)?;
    for y in 0..image.height {
        for x in 0..image.width {
            let pixel = image.pixel_normalized(x, y).to_rgb();
            writeln!(
                writer,
                "{0} {1} {2}",
                pixel.r_byte(),
                pixel.g_byte(),
                pixel.b_byte()
            )?;
        }
    }
    Ok(())
}

pub fn write_greyscale_dbg(image: &Film, output_file: &Path) -> Res<()> {
    let image = image.normalize_min_max();
    write_ppm(&image, output_file)
}

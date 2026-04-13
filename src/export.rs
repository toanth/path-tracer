use crate::common::Res;
use crate::film::Film;
use image::ImageResult;
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::path::Path;

pub fn write_image(image: &Film, output_file: &Path) -> ImageResult<()> {
    image.to_rgba_float_image().save(output_file)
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

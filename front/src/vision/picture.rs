//! A picture as the encoder can read it: JPEG, PNG, BMP and GIF as they came, WebP and turned photos as an upright RGB PNG.
use image::codecs::jpeg::JpegDecoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::codecs::webp::WebPDecoder;
use image::metadata::Orientation;
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, RgbImage};
use std::borrow::Cow;
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// More is taken for a file made to fill the memory.
const MAX_PIXELS: u64 = 178_956_970;

/// `Err`: why the picture cannot be read.
pub fn normalize(data: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if [&b"\x89PNG\r\n\x1a\n"[..], b"BM", b"GIF87a", b"GIF89a"].iter().any(|start| data.starts_with(start)) {
        return Ok(Cow::Borrowed(data));
    }
    // the decoders are other people's code and the bytes can come from anyone
    let png = catch_unwind(AssertUnwindSafe(|| {
        if data.starts_with(b"\xff\xd8\xff") {
            return turned_jpeg(data);
        }
        if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
            return read_webp(data).map(Some);
        }
        const KNOWN: &str = "JPEG, PNG, WebP, GIF and BMP are";
        Err(match format_name(data) {
            Some(name) => format!("{name} is not supported; {KNOWN}"),
            None => format!("not a picture format this server knows; {KNOWN}"),
        })
    }));
    Ok(png.unwrap_or_else(|_| Err("its decoder failed".into()))?.map_or(Cow::Borrowed(data), Cow::Owned))
}

fn sized(d: &impl ImageDecoder) -> Result<(), String> {
    let (w, h) = d.dimensions();
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(format!("image size ({w} x {h}) exceeds the limit of {MAX_PIXELS} pixels"));
    }
    Ok(())
}

fn png(rgb: RgbImage, turn: Orientation) -> Result<Vec<u8>, String> {
    let mut im = DynamicImage::ImageRgb8(rgb);
    im.apply_orientation(turn);
    let mut png = vec![];
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive)
        .write_image(im.as_bytes(), im.width(), im.height(), ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(png)
}

/// A JPEG stored turned, as phones do for portrait photos: the encoder's decoder ignores the tag. None: it is upright, or
/// damaged in a way the encoder will tell.
fn turned_jpeg(data: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let Ok(mut d) = JpegDecoder::new(Cursor::new(data)) else { return Ok(None) };
    let turn = d.orientation().unwrap_or(Orientation::NoTransforms);
    if turn == Orientation::NoTransforms {
        return Ok(None);
    }
    sized(&d)?;
    // the decoder paints what is missing grey
    if !jpeg_ends(data) {
        return Err("the file is truncated".into());
    }
    let im = DynamicImage::from_decoder(d).map_err(|e| e.to_string())?;
    png(im.into_rgb8(), turn).map(Some)
}

/// Whether the picture's own scans end with an end-of-image marker. A preview lies inside its segment, and what a phone
/// appends (a film, a second picture) comes after the end.
fn jpeg_ends(data: &[u8]) -> bool {
    let mut at = 2;
    while let Some(ff) = data.get(at..).and_then(|d| memchr::memchr(0xff, d)).map(|i| at + i) {
        at = match data.get(ff + 1) {
            None => return false,
            Some(0xd9) => return true,
            Some(0xff) => ff + 1,
            Some(0..=0xbf | 0xd0..=0xd8) => ff + 2,
            Some(_) => ff + 2 + data.get(ff + 2..ff + 4).map_or(0, |s| u16::from_be_bytes([s[0], s[1]]) as usize),
        };
    }
    false
}

/// Whether every chunk is as long as it says: the decoder makes room for one before it reads it.
fn chunks_fit(d: &[u8]) -> bool {
    let mut rest = d;
    while let Some(head) = rest.get(..8) {
        let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let Some(chunk) = rest.get(8..8 + size) else { return false };
        if head.starts_with(b"ANMF") && !chunk.get(16..).is_some_and(chunks_fit) {
            return false;
        }
        rest = rest.get(8 + size + size % 2..).unwrap_or_default();
    }
    true
}

fn read_webp(data: &[u8]) -> Result<Vec<u8>, String> {
    let size = data.get(4..8).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize);
    if !data.get(12..8 + size).is_some_and(chunks_fit) {
        return Err("the file is truncated".into());
    }
    let mut d = WebPDecoder::new(Cursor::new(data)).map_err(|e| e.to_string())?;
    sized(&d)?;
    let turn = d.orientation().map_err(|e| e.to_string())?;
    let im = match DynamicImage::from_decoder(d).map_err(|e| e.to_string())? {
        DynamicImage::ImageRgba8(im) => {
            RgbImage::from_fn(im.width(), im.height(), |x, y| {
                let [r, g, b, a] = im.get_pixel(x, y).0;
                image::Rgb(on_white([r, g, b], a))
            })
        }
        im => im.into_rgb8(),
    };
    png(im, turn)
}

/// Transparent parts become white, not black.
fn on_white(rgb: [u8; 3], alpha: u8) -> [u8; 3] {
    let a = alpha as u32;
    rgb.map(|c| {
        let t = c as u32 * a + 255 * (255 - a) + 128;
        (((t >> 8) + t) >> 8) as u8
    })
}

/// The formats people send that are not read, by their first bytes.
fn format_name(d: &[u8]) -> Option<&'static str> {
    let brand = |b: &[u8]| d.get(4..8) == Some(b"ftyp") && d.get(8..12) == Some(b);
    Some(match d {
        _ if brand(b"avif") || brand(b"avis") => "AVIF",
        _ if d.get(4..8) == Some(b"ftyp") => "HEIC (or another ISO media file)",
        [0, 0, 1, 0, ..] => "ICO",
        [0, 0, 2, 0, ..] => "CUR",
        [b'P', b'1'..=b'7' | b'f' | b'F', b' ' | b'\n' | b'\r' | b'\t', ..] => "PPM (PNM)",
        _ if d.starts_with(b"\0\0\0\x0cjP  \r\n\x87\n") || d.starts_with(b"\xff\x4f\xff\x51") => "JPEG 2000",
        _ if d.starts_with(b"\xff\x0a") || d.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") => "JPEG XL",
        _ if d.starts_with(b"8BPS") => "PSD",
        _ if d.starts_with(b"qoif") => "QOI",
        _ if d.starts_with(b"DDS ") => "DDS",
        _ if d.starts_with(b"icns") => "ICNS",
        _ if d.starts_with(b"%!PS") || d.starts_with(b"\xc5\xd0\xd3\xc6") => "EPS",
        _ if d.starts_with(b"%PDF") => "PDF",
        _ if d.starts_with(b"SIMPLE  =") => "FITS",
        _ if d.starts_with(b"\x01\xda") => "SGI",
        _ if d.starts_with(b"\x59\xa6\x6a\x95") => "SUN raster",
        [b'I', b'I', b'*' | b'+', 0, ..] | [b'M', b'M', 0, b'*' | b'+', ..] => "TIFF",
        _ if d.starts_with(b"\x0a\x05\x01") => "PCX",
        _ if d.starts_with(b"<svg") || d.starts_with(b"<?xml") => "SVG",
        _ => return None,
    })
}

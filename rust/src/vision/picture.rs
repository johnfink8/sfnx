//! A picture as the encoder can read it: JPEG, PNG, BMP and GIF as they came, the rest as an upright RGB PNG.
use super::{ifd, tiff};
use image::codecs::jpeg::JpegDecoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::codecs::webp::WebPDecoder;
use image::metadata::Orientation;
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, RgbImage};
use std::borrow::Cow;
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// More is taken for a file made to fill the memory.
pub const MAX_PIXELS: u64 = 178_956_970;

pub fn too_large(w: u64, h: u64) -> String {
    format!("image size ({w} x {h}) exceeds the limit of {MAX_PIXELS} pixels")
}

/// `Err`: why the picture cannot be read.
pub fn normalize(data: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    let jpeg = data.starts_with(b"\xff\xd8\xff");
    let turned = if jpeg { jpeg_turned(data) } else { None };
    if jpeg && turned.is_none()
        || data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"BM")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
    {
        return Ok(Cow::Borrowed(data));
    }
    // the decoders are other people's code and the bytes can come from anyone
    catch_unwind(AssertUnwindSafe(|| convert(data, turned))).unwrap_or_else(|_| Err("its decoder failed".into())).map(Cow::Owned)
}

fn convert(data: &[u8], turned: Option<(Head, f64)>) -> Result<Vec<u8>, String> {
    let (rgb, turn) = if let Some((head, turn)) = turned {
        (read_jpeg(data, &head)?, Some(turn))
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        read_webp(data)?
    } else if ifd::Ifd::read(data).is_some() {
        tiff::read(data)?
    } else {
        const KNOWN: &str = "JPEG, PNG, WebP, GIF, BMP and TIFF are";
        return Err(match format_name(data) {
            Some(name) => format!("{name} is not supported; {KNOWN}"),
            None => format!("not a picture format this server knows; {KNOWN}"),
        });
    };
    let mut im = DynamicImage::ImageRgb8(rgb);
    if let Some(turn) = turn.filter(|t| (2.0..=8.0).contains(t) && t.fract() == 0.0) {
        im.apply_orientation(Orientation::from_exif(turn as u8).expect("2 to 8 are orientations"));
    }
    let mut png = vec![];
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive)
        .write_image(im.as_bytes(), im.width(), im.height(), ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(png)
}

/// What a JPEG's markers say before its first scan.
pub struct Head {
    pub width: u16,
    pub height: u16,
    pub layers: usize,
    /// The Adobe marker's colour transform.
    adobe: Option<u8>,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
    /// Where the first scan's data starts.
    scan: Option<usize>,
}

/// None: a file that is damaged before its first scan, or of a kind libjpeg does not read.
pub fn jpeg_head(data: &[u8]) -> Option<Head> {
    let mut head = Head { width: 0, height: 0, layers: 0, adobe: None, exif: None, xmp: None, scan: None };
    let mut at = 2;
    while let Some(ff) = memchr::memchr(0xff, data.get(at..)?).map(|i| at + i) {
        let Some(marker) = data.get(ff + 1) else { break };
        at = ff + 2;
        match marker {
            0xff => at = ff + 1,
            0 | 0xc8 | 0xd0..=0xd9 | 0xf0..=0xfd => {}
            0x01..=0xbf => return None,
            _ => {
                let size = u16::from_be_bytes([*data.get(at)?, *data.get(at + 1)?]) as usize;
                let s = data.get(at + 2..at + size.max(2))?;
                at += size.max(2);
                match marker {
                    0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf | 0xde => {
                        if s.len() < 6 || s.len() % 3 != 0 || s[0] != 8 || !matches!(s[5], 1 | 3 | 4) {
                            return None;
                        }
                        (head.height, head.width) = (u16::from_be_bytes([s[1], s[2]]), u16::from_be_bytes([s[3], s[4]]));
                        head.layers = s[5] as usize;
                    }
                    0xe0 if s.starts_with(b"JFIF") && s.len() < 7 => return None,
                    0xee if s.starts_with(b"Adobe") && s.len() < 7 => return None,
                    0xdb if !tables_fit(s) => return None,
                    0xe1 if s.starts_with(b"Exif\0\0") => match &mut head.exif {
                        Some(e) => e.extend(&s[6..]),
                        None => head.exif = Some(s.to_vec()),
                    },
                    0xe1 if s.starts_with(b"http://ns.adobe.com/xap/1.0/\0") => head.xmp = Some(s[29..].to_vec()),
                    0xee if s.starts_with(b"Adobe") && s.len() >= 12 => head.adobe = Some(s[11]),
                    0xda => {
                        head.scan = Some(at);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }
    (head.width > 0 && head.height > 0).then_some(head)
}

fn tables_fit(mut s: &[u8]) -> bool {
    while let Some(kind) = s.first() {
        match s.get(if kind >> 4 == 0 { 65 } else { 129 }..) {
            Some(rest) => s = rest,
            None => return false,
        }
    }
    true
}

/// The orientation of a JPEG stored turned (phones do this for portrait photos): the encoder's decoder ignores the tag.
/// None when the tag is missing, 0, 1 or unreadable.
fn jpeg_turned(data: &[u8]) -> Option<(Head, f64)> {
    let head = jpeg_head(data)?;
    if head.width as u64 * head.height as u64 > MAX_PIXELS {
        return None;
    }
    let turn = ifd::orientation(head.exif.as_deref(), head.xmp.as_deref()).ok()??;
    (turn != 0.0 && turn != 1.0).then_some((head, turn))
}

fn read_jpeg(data: &[u8], head: &Head) -> Result<RgbImage, String> {
    // the decoder paints what is missing grey
    if !head.scan.is_some_and(|at| jpeg_ends(data, at)) {
        return Err("the file is truncated".into());
    }
    let (w, h) = (head.width as usize, head.height as usize);
    if head.layers != 4 {
        let im = DynamicImage::from_decoder(JpegDecoder::new(Cursor::new(data)).map_err(|e| e.to_string())?);
        return Ok(im.map_err(|e| e.to_string())?.into_rgb8());
    }
    let mut px = tiff::jpeg_components(data, w, h, 4)?;
    let coded = head.adobe.is_some_and(|t| t != 0);
    for i in 0..w * h {
        let [a, b, c, k] = [px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]];
        // Adobe's four-colour files hold their inks inverted
        let ink = if coded { ycc(a, b, c) } else { [255 - a, 255 - b, 255 - c] };
        px[i * 3..i * 3 + 3].copy_from_slice(&cmyk([ink[0], ink[1], ink[2], 255 - k]));
    }
    px.truncate(w * h * 3);
    Ok(RgbImage::from_raw(w as u32, h as u32, px).expect("three bytes a pixel"))
}

/// Whether the scans end with an end-of-image marker.
fn jpeg_ends(data: &[u8], mut at: usize) -> bool {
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

fn read_webp(data: &[u8]) -> Result<(RgbImage, Option<f64>), String> {
    let size = data.get(4..8).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize);
    if !data.get(12..8 + size).is_some_and(chunks_fit) {
        return Err("the file is truncated".into());
    }
    let mut d = WebPDecoder::new(Cursor::new(data)).map_err(|e| e.to_string())?;
    let (w, h) = d.dimensions();
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(too_large(w as u64, h as u64));
    }
    let exif = d.exif_metadata().map_err(|e| e.to_string())?;
    let xmp = d.xmp_metadata().map_err(|e| e.to_string())?;
    let turn = ifd::orientation(exif.as_deref(), xmp.as_deref())?;
    let alpha = d.color_type().has_alpha();
    let mut px = vec![0; d.total_bytes() as usize];
    d.read_image(&mut px).map_err(|e| e.to_string())?;
    if alpha {
        for i in 0..px.len() / 4 {
            let rgb = on_white([px[i * 4], px[i * 4 + 1], px[i * 4 + 2]], px[i * 4 + 3]);
            px[i * 3..i * 3 + 3].copy_from_slice(&rgb);
        }
        px.truncate(px.len() / 4 * 3);
    }
    Ok((RgbImage::from_raw(w, h, px).expect("three bytes a pixel"), turn))
}

/// a * b / 255, rounded.
fn share(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    ((t >> 8) + t) >> 8
}

/// Transparent parts become white, not black.
pub fn on_white(rgb: [u8; 3], alpha: u8) -> [u8; 3] {
    let a = alpha as u32;
    rgb.map(|c| {
        let t = c as u32 * a + 255 * (255 - a) + 128;
        (((t >> 8) + t) >> 8) as u8
    })
}

pub fn cmyk([c, m, y, k]: [u8; 4]) -> [u8; 3] {
    let light = 255 - k as u32;
    [c, m, y].map(|ink| (light - share(ink as u32, light)) as u8)
}

/// JPEG's YCbCr, with libjpeg's rounding.
pub fn ycc(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
    let part = |v: i32| (y + ((v + 32768) >> 16)).clamp(0, 255) as u8;
    [part(91881 * cr), part(-22554 * cb - 46802 * cr), part(116130 * cb)]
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
        _ if d.starts_with(b"II\x2b\0") || d.starts_with(b"MM\0\x2b") => "BigTIFF",
        _ if d.starts_with(b"\x0a\x05\x01") => "PCX",
        _ if d.starts_with(b"<svg") || d.starts_with(b"<?xml") => "SVG",
        _ => return None,
    })
}

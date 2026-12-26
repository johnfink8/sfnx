//! TIFF pictures as 8-bit RGB. The `image` crate unpacks the compressed strips and tiles, each handed to it as a plain
//! grey picture of the same bytes; the layouts and their colours are read here, since it knows only a few of them.
use super::ifd::Ifd;
use super::picture::{MAX_PIXELS, cmyk, on_white, ycc};
use image::codecs::tiff::TiffDecoder;
use image::{ImageDecoder, Limits, RgbImage};
use std::borrow::Cow;
use std::io::Cursor;

/// One strip or tile unpacked: larger ones are refused.
const MAX_SEGMENT: usize = 512 << 20;

const RAW: u64 = 1;
const FAX4: u64 = 4;
const LZW: u64 = 5;
const JPEG: u64 = 7;
const DEFLATE: u64 = 8;
const PACKBITS: u64 = 32773;
const OLD_DEFLATE: u64 = 32946;

#[derive(Clone, Copy, PartialEq)]
enum Alpha {
    None,
    Straight,
    Premultiplied,
}

struct Layout {
    /// 0, 1: grey (0: from white), 2: RGB, 3: palette, 5: CMYK, 6: YCbCr
    photo: u64,
    /// 1: whole, 2: signed, 3: float
    format: u64,
    bits: usize,
    samples: usize,
    alpha: Alpha,
    palette: Vec<[u8; 3]>,
    big_endian: bool,
}

fn layout(t: &Ifd) -> Result<Layout, String> {
    let odd = |what: String| format!("a TIFF with {what} is not supported");
    let photo = t.first(262).unwrap_or(0);
    let base = match photo {
        0 | 1 | 3 => 1,
        2 | 6 => 3,
        5 => 4,
        _ => return Err(odd(format!("the colour space {photo}"))),
    };
    let samples = t.first(277).unwrap_or(1) as usize;
    let extra = t.uints(338).unwrap_or_default();
    let bits = t.uints(258).unwrap_or(vec![1]);
    let formats = t.uints(339).unwrap_or(vec![1]);
    if bits.iter().chain(&formats).any(|b| *b == 0) || bits.windows(2).any(|w| w[0] != w[1]) || formats.windows(2).any(|w| w[0] != w[1]) {
        return Err(odd("samples of different kinds".into()));
    }
    let (bits, format) = (bits[0] as usize, formats[0]);
    let alpha = match (photo, extra.first()) {
        (2, None) if samples == 4 => Alpha::Straight,
        (_, None | Some(0)) => Alpha::None,
        (0..=3, Some(2 | 999)) => Alpha::Straight,
        (2, Some(1)) => Alpha::Premultiplied,
        (_, Some(x)) => return Err(odd(format!("extra samples of kind {x} in the colour space {photo}"))),
    };
    if samples > 6 || samples != base + extra.len() && !(photo == 2 && samples == 4 && extra.is_empty()) {
        return Err(odd(format!("{samples} samples a pixel in the colour space {photo}")));
    }
    let known = match (photo, format, bits) {
        (0, 1, 1 | 2 | 4 | 8 | 16) | (0, 3, 32) => true,
        (1, 1, 1 | 2 | 4 | 8 | 12 | 16 | 32) | (1, 2, 8 | 16 | 32) | (1, 3, 32) => true,
        (3, 1, 1 | 2 | 4 | 8) => true,
        (2 | 5, 1, 8 | 16) | (6, 1, 8) => true,
        _ => false,
    };
    if !known || samples > 1 && !matches!(bits, 8 | 16) || photo < 2 && samples > 1 && bits != 8 {
        return Err(odd(format!("{bits}-bit samples of kind {format} in the colour space {photo}")));
    }
    let mut palette = vec![];
    if photo == 3 {
        let map = t.uints(320).ok_or("a TIFF with a palette but no colours")?;
        let n = map.len() / 3;
        palette = (0..256).map(|i| if i < n { [0, 1, 2].map(|c| (map[c * n + i] >> 8) as u8) } else { [0; 3] }).collect();
    }
    Ok(Layout { photo, format, bits, samples, alpha, palette, big_endian: t.big_endian })
}

impl Layout {
    /// One row's samples as bytes: grey clipped at 255, colours by their high byte, a palette's as they are.
    fn to_bytes(&self, row: &[u8], n: usize, out: &mut Vec<u8>) {
        out.clear();
        let word = |b: &[u8]| {
            let b = [b[0], b[1]];
            if self.big_endian { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }
        };
        let long = |b: &[u8]| {
            let b = [b[0], b[1], b[2], b[3]];
            if self.big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
        };
        match (self.bits, self.format) {
            (8, _) => out.extend_from_slice(&row[..n]),
            (16, 1) if self.photo >= 2 => out.extend(row.chunks_exact(2).take(n).map(|b| (word(b) >> 8) as u8)),
            (16, 1) => out.extend(row.chunks_exact(2).take(n).map(|b| word(b).min(255) as u8)),
            (16, _) => out.extend(row.chunks_exact(2).take(n).map(|b| (word(b) as i16).clamp(0, 255) as u8)),
            (32, 3) => out.extend(row.chunks_exact(4).take(n).map(|b| f32::from_bits(long(b)) as u8)),
            (32, _) => out.extend(row.chunks_exact(4).take(n).map(|b| (long(b) as i32).clamp(0, 255) as u8)),
            (12, _) => out.extend((0..n).map(|i| {
                let (a, b) = (row[i * 3 / 2] as u16, row[i * 3 / 2 + 1] as u16);
                (if i % 2 == 0 { a << 4 | b >> 4 } else { (a & 15) << 8 | b }).min(255) as u8
            })),
            (bits, _) => {
                let top = (1u8 << bits) - 1;
                let scale = if self.photo == 3 { 1 } else { 255 / top };
                out.extend((0..n).map(|i| (row[i * bits / 8] >> (8 - bits - i * bits % 8) & top) * scale));
            }
        }
        if self.photo == 0 && self.bits <= 8 {
            out.iter_mut().for_each(|v| *v = 255 - *v);
        }
    }

    fn colour(&self, s: &[u8], jpeg: bool) -> [u8; 3] {
        match self.photo {
            0 | 1 if self.alpha == Alpha::Straight => on_white([s[0]; 3], s[1]),
            0 | 1 => [s[0]; 3],
            3 => self.palette[s[0] as usize],
            5 => cmyk([s[0], s[1], s[2], s[3]]),
            6 if jpeg => ycc(s[0], s[1], s[2]),
            6 => ycc_table(s[0], s[1], s[2]),
            _ => {
                let rgb = [s[0], s[1], s[2]];
                match self.alpha {
                    Alpha::None => rgb,
                    Alpha::Straight => on_white(rgb, s[3]),
                    Alpha::Premultiplied if s[3] == 0 => [255; 3],
                    Alpha::Premultiplied => on_white(rgb.map(|c| (255 * c as u32 / s[3] as u32).min(255) as u8), s[3]),
                }
            }
        }
    }
}

/// YCbCr as Pillow converts it, in steps of 1/64; its tables are within one level of this.
fn ycc_table(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let part = |f: f64, v: u8| (f * 64.0 * (v as f64 - 128.0) + 0.5).floor() as i32;
    let sum = |d: i32| (y as i32 + (d >> 6)).clamp(0, 255) as u8;
    [sum(part(1.402, cr)), sum(part(-0.34414, cb) + part(-0.71414, cr)), sum(part(1.772, cb))]
}

pub fn read(data: &[u8]) -> Result<(RgbImage, Option<f64>), String> {
    let t = Ifd::read(data).ok_or("not a TIFF file")?;
    let (w, h) = (t.first(256).unwrap_or(0) as usize, t.first(257).unwrap_or(0) as usize);
    if w == 0 || h == 0 {
        return Err("a TIFF without a size".into());
    }
    if w.checked_mul(h).is_none_or(|n| n as u64 > MAX_PIXELS) {
        return Err(super::picture::too_large(w as u64, h as u64));
    }
    let how = t.first(259).unwrap_or(RAW);
    if !matches!(how, RAW | FAX4 | LZW | JPEG | DEFLATE | PACKBITS | OLD_DEFLATE) {
        let name = match how {
            2 | 3 => "CCITT group 3".to_owned(),
            6 => "old JPEG".to_owned(),
            34925 => "LZMA".to_owned(),
            50000 => "Zstandard".to_owned(),
            50001 => "WebP".to_owned(),
            n => format!("number {n}"),
        };
        return Err(format!("a TIFF with the compression {name} is not supported"));
    }
    let l = layout(&t)?;
    let subsampled = t.uints(530).is_none_or(|s| s != [1, 1]);
    if l.photo == 6 && how != JPEG && subsampled {
        return Err("a TIFF with subsampled colours is not supported".into());
    }
    if how == FAX4 && (l.bits, l.samples) != (1, 1) || how == JPEG && l.bits != 8 {
        return Err("a TIFF whose compression does not fit its samples".into());
    }
    let predictor = if matches!(how, LZW | DEFLATE | OLD_DEFLATE) { t.first(317).unwrap_or(1) } else { 1 };
    if predictor > 2 || predictor == 2 && !matches!(l.bits, 8 | 16 | 32) {
        return Err(format!("a TIFF with the predictor {predictor} for {}-bit samples is not supported", l.bits));
    }

    let tiled = t.bytes(273).is_none();
    let (offsets, counts) = if tiled { (t.uints(324), t.uints(325)) } else { (t.uints(273), t.uints(279)) };
    let offsets = offsets.ok_or("a TIFF without picture data")?;
    let (tw, th) = if tiled {
        (t.first(322).unwrap_or(0) as usize, t.first(323).unwrap_or(0) as usize)
    } else {
        (w, (t.first(278).unwrap_or(h as u64) as usize).min(h))
    };
    let planes = if t.first(284) == Some(2) { l.samples } else { 1 };
    let inside = l.samples / planes;
    let row_bytes = tw.checked_mul(l.bits * inside).ok_or("a TIFF with impossible tiles")?.div_ceil(8);
    if tw == 0 || th == 0 || row_bytes.checked_mul(th).is_none_or(|n| n > MAX_SEGMENT) && how != RAW {
        return Err("a TIFF with impossible strips or tiles".into());
    }
    let (across, down) = (w.div_ceil(tw), h.div_ceil(th));
    if offsets.len() / planes < across * down {
        return Err("a TIFF with too few strips or tiles".into());
    }

    let mut px = vec![0u8; w * h * 3];
    let mut left = data.len();
    let (mut bytes, mut mixed) = (vec![], vec![0u8; if planes > 1 { tw * planes } else { 0 }]);
    for at in 0..across * down {
        let (x, y) = (at % across * tw, at / across * th);
        let (cols, lines) = (tw.min(w - x), th.min(h - y));
        let rows = if tiled { th } else { lines };
        let need = row_bytes.checked_mul(rows).ok_or("a TIFF with impossible tiles")?;
        let mut parts = vec![];
        for p in 0..planes {
            let i = p * across * down + at;
            let stored = data.get(offsets[i] as usize..).ok_or("the file is truncated")?;
            let mut part = if how == RAW {
                Cow::Borrowed(stored)
            } else {
                let size = match counts.as_ref().and_then(|c| c.get(i)) {
                    Some(n) => (*n as usize).min(stored.len()),
                    None => stored.len(),
                };
                // strips that share their bytes would make a small file cost a great deal of work
                left = left.checked_sub(size).ok_or("a TIFF whose strips overlap")?;
                Cow::Owned(unpack(&t, how, &stored[..size], (tw, row_bytes, rows, th), inside)?)
            };
            if part.len() < need {
                return Err("the file is truncated".into());
            }
            if t.first(266) == Some(2) && how == RAW {
                part = Cow::Owned(part[..need].iter().map(|b| b.reverse_bits()).collect());
            }
            if predictor == 2 {
                part.to_mut().chunks_exact_mut(row_bytes).for_each(|r| undo_differences(r, l.bits / 8, inside, l.big_endian));
            }
            parts.push(part);
        }
        for line in 0..lines {
            let row = |p: usize| &parts[p][line * row_bytes..][..row_bytes];
            if planes == 1 {
                l.to_bytes(row(0), cols * inside, &mut bytes);
            } else {
                for p in 0..planes {
                    l.to_bytes(row(p), cols, &mut bytes);
                    bytes.iter().zip(mixed[p..].iter_mut().step_by(planes)).for_each(|(b, m)| *m = *b);
                }
                bytes.clear();
                bytes.extend_from_slice(&mixed[..cols * planes]);
            }
            let out = &mut px[((y + line) * w + x) * 3..][..cols * 3];
            for (s, o) in bytes.chunks_exact(l.samples).zip(out.chunks_exact_mut(3)) {
                o.copy_from_slice(&l.colour(s, how == JPEG));
            }
        }
    }
    let turned = t.orientation().or_else(|| t.xmp().and_then(super::ifd::from_xmp));
    Ok((RgbImage::from_raw(w as u32, h as u32, px).expect("three bytes a pixel"), turned))
}

/// One compressed strip or tile as its rows' bytes.
fn unpack(t: &Ifd, how: u64, stored: &[u8], (w, row_bytes, rows, full): (usize, usize, usize, usize), samples: usize) -> Result<Vec<u8>, String> {
    let stored = if t.first(266) == Some(2) && how != JPEG {
        Cow::Owned(stored.iter().map(|b| b.reverse_bits()).collect())
    } else {
        Cow::Borrowed(stored)
    };
    if how == FAX4 {
        let dots = as_grey(&stored, how, None, w, rows, 1)?;
        let pack = |b: &[u8]| b.iter().enumerate().fold(0, |n, (i, v)| n | (v & 0x80) >> i);
        return Ok(dots.chunks_exact(w).flat_map(|r| r.chunks(8).map(pack)).collect());
    }
    let tables = t.bytes(347).filter(|b| how == JPEG && b.len() > 4);
    if how == JPEG {
        let size = super::picture::jpeg_head(&stored).ok_or("a damaged JPEG inside the TIFF")?;
        let height = size.height as usize;
        if size.width as usize != w || !(rows..=full.max(rows)).contains(&height) || size.layers != samples {
            return Err("a JPEG inside the TIFF does not fit it".into());
        }
    }
    as_grey(&stored, how, tables, row_bytes, rows, 8)
}

/// Runs the decoder over a one-strip grey TIFF made of these bytes.
fn as_grey(stored: &[u8], how: u64, tables: Option<&[u8]>, w: usize, h: usize, bits: u32) -> Result<Vec<u8>, String> {
    let tables = tables.unwrap_or_default();
    let entries = 9 + !tables.is_empty() as u32;
    let body = 8 + 2 + entries * 12 + 4;
    let mut f = Vec::with_capacity(body as usize + tables.len() + stored.len());
    f.extend(b"II\x2a\0\x08\0\0\0");
    f.extend((entries as u16).to_le_bytes());
    let mut tag = |n: u16, kind: u16, count: u32, v: u32| {
        f.extend(n.to_le_bytes());
        f.extend(kind.to_le_bytes());
        f.extend(count.to_le_bytes());
        f.extend(v.to_le_bytes());
    };
    tag(256, 4, 1, w as u32);
    tag(257, 4, 1, h as u32);
    tag(258, 3, 1, bits);
    tag(259, 3, 1, how as u32);
    tag(262, 3, 1, 1);
    tag(273, 4, 1, body + tables.len() as u32);
    tag(277, 3, 1, 1);
    tag(278, 4, 1, h as u32);
    tag(279, 4, 1, stored.len() as u32);
    if !tables.is_empty() {
        tag(347, 7, tables.len() as u32, body);
    }
    f.extend([0; 4]);
    f.extend(tables);
    f.extend(stored);
    let mut d = TiffDecoder::new(Cursor::new(f)).map_err(|e| e.to_string())?;
    d.set_limits(Limits::no_limits()).map_err(|e| e.to_string())?;
    let mut out = vec![0; w * h];
    d.read_image(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Predictor 2: each sample was stored as its difference from the one to its left.
fn undo_differences(row: &mut [u8], size: usize, samples: usize, big_endian: bool) {
    let step = size * samples;
    for i in step..row.len() {
        // the carry runs from a sample's low byte to its high one
        if size == 1 {
            row[i] = row[i].wrapping_add(row[i - step]);
        } else if i % size == 0 && i + size <= row.len() {
            let mut carry = 0;
            for k in 0..size {
                let j = i + if big_endian { size - 1 - k } else { k };
                let sum = row[j] as u16 + row[j - step] as u16 + carry;
                row[j] = sum as u8;
                carry = sum >> 8;
            }
        }
    }
}

/// The raw components of a four-colour JPEG, which the JPEG decoder itself gives only as RGB.
pub fn jpeg_components(jpeg: &[u8], w: usize, h: usize, layers: usize) -> Result<Vec<u8>, String> {
    as_grey(jpeg, JPEG, None, w * layers, h, 8)
}

//! A TIFF directory (a TIFF file's first one, or a photo's EXIF block) and the orientation it gives.

/// Bytes of one value, by the field type's number; other types are skipped.
const UNIT: [usize; 17] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8];

const ORIENTATION: u16 = 274;
const XMP: u16 = 700;

pub struct Ifd<'a> {
    pub big_endian: bool,
    tags: Vec<(u16, u16, &'a [u8])>,
}

impl<'a> Ifd<'a> {
    /// The directory the header points to; what a damaged one still holds is kept. None: no TIFF header.
    pub fn read(data: &'a [u8]) -> Option<Ifd<'a>> {
        let head = data.get(..8)?;
        let big_endian = match &head[..4] {
            b"MM\0\x2a" | b"MM\x2a\0" => true,
            b"II\x2a\0" | b"II\0\x2a" => false,
            _ => return None,
        };
        let mut ifd = Ifd { big_endian, tags: vec![] };
        let _ = ifd.fill(data);
        Some(ifd)
    }

    /// None where the data ends too early.
    fn fill(&mut self, data: &'a [u8]) -> Option<()> {
        let at = self.uint(&data[4..8]) as usize;
        let count = self.uint(data.get(at..at + 2)?) as usize;
        let mut total = 0;
        for entry in 0..count {
            let e = data.get(at + 2 + 12 * entry..at + 14 + 12 * entry)?;
            let (tag, kind) = (self.uint(&e[..2]) as u16, self.uint(&e[2..4]) as u16);
            let unit = UNIT.get(kind as usize).copied().unwrap_or(0);
            if unit == 0 || self.tags.iter().any(|t| t.0 == tag) {
                continue;
            }
            let size = self.uint(&e[4..8]) as usize * unit;
            let value = if size > 4 {
                total += size;
                if total > data.len() {
                    continue;
                }
                let from = self.uint(&e[8..]) as usize;
                data.get(from..from + size)?
            } else {
                &e[8..8 + size]
            };
            if !value.is_empty() {
                self.tags.push((tag, kind, value));
            }
        }
        Some(())
    }

    /// Up to 8 bytes as one number.
    fn uint(&self, b: &[u8]) -> u64 {
        let step = |n: u64, x: &u8| n << 8 | *x as u64;
        if self.big_endian { b.iter().fold(0, step) } else { b.iter().rev().fold(0, step) }
    }

    pub fn bytes(&self, tag: u16) -> Option<&'a [u8]> {
        self.tags.iter().find(|t| t.0 == tag).map(|t| t.2)
    }

    /// A tag's whole numbers; None when it is missing or holds something else.
    pub fn uints(&self, tag: u16) -> Option<Vec<u64>> {
        let (_, kind, value) = self.tags.iter().find(|t| t.0 == tag)?;
        matches!(kind, 1 | 3 | 4 | 13 | 16).then(|| value.chunks_exact(UNIT[*kind as usize]).map(|b| self.uint(b)).collect())
    }

    pub fn first(&self, tag: u16) -> Option<u64> {
        self.uints(tag)?.first().copied()
    }

    /// The orientation tag as a number, of whatever type it has; NaN for text and raw bytes.
    pub fn orientation(&self) -> Option<f64> {
        let (_, kind, value) = self.tags.iter().find(|t| t.0 == ORIENTATION)?;
        let n = self.uint(&value[..UNIT[*kind as usize].min(value.len())]);
        Some(match kind {
            3 | 4 | 13 | 16 => n as f64,
            6 => n as u8 as i8 as f64,
            8 => n as u16 as i16 as f64,
            9 => n as u32 as i32 as f64,
            11 => f32::from_bits(n as u32) as f64,
            12 => f64::from_bits(n),
            5 => self.uint(&value[..4]) as f64 / self.uint(&value[4..8]) as f64,
            10 => self.uint(&value[..4]) as u32 as i32 as f64 / self.uint(&value[4..8]) as u32 as i32 as f64,
            _ => f64::NAN,
        })
    }

    pub fn xmp(&self) -> Option<&'a [u8]> {
        self.bytes(XMP)
    }
}

/// The orientation a photo's EXIF block gives, else its XMP packet. `Err`: an EXIF block that is not one.
pub fn orientation(exif: Option<&[u8]>, xmp: Option<&[u8]>) -> Result<Option<f64>, String> {
    const PREFIX: &[u8] = b"Exif\0\0";
    let mut block = exif.unwrap_or_default();
    for _ in 0..2 {
        block = block.strip_prefix(PREFIX).unwrap_or(block);
    }
    if !block.is_empty()
        && let Some(o) = Ifd::read(block).ok_or("its EXIF block is damaged")?.orientation()
    {
        return Ok(Some(o));
    }
    Ok(xmp.and_then(from_xmp))
}

/// `tiff:Orientation="6"` or `<tiff:Orientation>6<`.
pub fn from_xmp(xmp: &[u8]) -> Option<f64> {
    const NAME: &[u8] = b"tiff:Orientation";
    memchr::memmem::find_iter(xmp, NAME).find_map(|at| {
        let rest = &xmp[at + NAME.len()..];
        let digit = rest.strip_prefix(b"=\"").or_else(|| rest.strip_prefix(b">"))?.first()?;
        digit.is_ascii_digit().then(|| (digit - b'0') as f64)
    })
}

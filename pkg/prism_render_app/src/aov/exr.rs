//! A minimal OpenEXR writer and reader for [`AovSet`].
//!
//! The file emitted here is the smallest legal subset of the OpenEXR
//! specification: one part, scanline storage, `NO_COMPRESSION`, and one
//! `FLOAT` (32-bit) or `HALF` (16-bit) sample per channel element. Nothing else
//! is produced, and the reader accepts exactly that subset — it exists to prove
//! the writer's bytes are well formed and to bring a set back for tests, not to
//! be a general EXR decoder.
//!
//! The layout written is, in order:
//!
//! 1. magic `0x01312f76` and version `2` (single part, scanline, no flags),
//! 2. header attributes: `channels`, `compression`, `dataWindow`,
//!    `displayWindow`, `lineOrder`, `pixelAspectRatio`, `screenWindowCenter`,
//!    `screenWindowWidth`, then the `0x00` terminator,
//! 3. the scanline offset table (one little-endian `u64` file offset per row),
//! 4. one scanline block per row: `i32` y, `i32` data size, then the samples of
//!    that row — for each pixel in the row, each channel in `channels` order.
//!
//! Channel names are `<aov>.<component>`: `.R/.G/.B/.A` for the radiance
//! channels and `.V` for the scalar [`AovChannel::ShadowVisibility`] channel.
//! `channels` is sorted by name because the specification requires it.

use std::fmt;

use prism_render_architecture::particle::half_float_f16::{f16_bits_to_f32, f32_to_f16_bits};

use super::{AovChannel, AovSet};

/// File magic of the OpenEXR container.
const MAGIC: u32 = 0x0131_2f76;
/// The version field of a single-part, scanline image.
const VERSION_SINGLE_PART_SCANLINE: u32 = 2;
/// `NO_COMPRESSION`: scanline blocks are stored verbatim.
const COMPRESSION_NONE: u8 = 0;
/// `INCREASING_Y` scanline order.
const LINE_ORDER_INCREASING_Y: u8 = 0;
/// `pixelType` of a 16-bit float sample.
const PIXEL_TYPE_HALF: i32 = 1;
/// `pixelType` of a 32-bit float sample.
const PIXEL_TYPE_FLOAT: i32 = 2;
/// Version flag bit set by deep (non-image) files.
const VERSION_FLAG_DEEP: u32 = 0x800;
/// Version flag bit set by multi-part files.
const VERSION_FLAG_MULTIPART: u32 = 0x1000;

/// Sample precision of an exported file.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ExrPixelFormat {
    /// 16-bit half floats: half the file size at roughly 3 decimal digits.
    Half,
    /// 32-bit floats: bit-exact round-trip of the in-memory `f32` values.
    #[default]
    Float,
}

impl ExrPixelFormat {
    /// Bytes per sample in the file.
    const fn sample_bytes(self) -> i32 {
        match self {
            Self::Half => 2,
            Self::Float => 4,
        }
    }

    /// The OpenEXR `pixelType` value for this precision.
    const fn pixel_type(self) -> i32 {
        match self {
            Self::Half => PIXEL_TYPE_HALF,
            Self::Float => PIXEL_TYPE_FLOAT,
        }
    }
}

/// Why an AOV set could not be written or read back.
#[derive(Debug)]
pub enum AovError {
    /// The file could not be read or written.
    Io(std::io::Error),
    /// The file does not start with the OpenEXR magic.
    InvalidMagic(u32),
    /// The version field is not a single-part scanline image.
    UnsupportedVersion(u32),
    /// The header ended before all required attributes were found.
    Truncated {
        /// Byte offset at which the reader ran out of input.
        at: usize,
    },
    /// The file uses a feature this minimal reader does not implement.
    Unsupported(&'static str),
    /// A required header attribute is missing.
    MissingAttribute(&'static str),
    /// The channel list does not describe a full AOV set.
    ChannelSet(&'static str),
    /// The data window is empty or not anchored at the origin.
    InvalidDataWindow,
    /// A scanline block disagrees with the header.
    InvalidScanlineBlock {
        /// Scanline whose block disagrees with the header.
        row: u32,
    },
    /// A GPU capture could not be turned into a channel set.
    Capture(&'static str),
}

impl fmt::Display for AovError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "AOV EXR I/O failed: {error}"),
            Self::InvalidMagic(magic) => {
                write!(f, "AOV EXR magic 0x{magic:08x} is not 0x{MAGIC:08x}")
            }
            Self::UnsupportedVersion(version) => {
                write!(f, "AOV EXR version 0x{version:08x} is not a single-part scanline image")
            }
            Self::Truncated { at } => write!(f, "AOV EXR header truncated at byte {at}"),
            Self::Unsupported(what) => write!(f, "AOV EXR feature not supported: {what}"),
            Self::MissingAttribute(name) => write!(f, "AOV EXR header lacks the {name} attribute"),
            Self::ChannelSet(what) => write!(f, "AOV EXR channel set is not an AOV set: {what}"),
            Self::InvalidDataWindow => write!(f, "AOV EXR data window is empty or not at the origin"),
            Self::InvalidScanlineBlock { row } => {
                write!(f, "AOV EXR scanline block for row {row} disagrees with the header")
            }
            Self::Capture(reason) => write!(f, "AOV capture failed: {reason}"),
        }
    }
}

impl std::error::Error for AovError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

/// One channel element of the file, bound back to its AOV plane.
#[derive(Clone, Debug)]
struct ChannelSpec {
    /// The `<aov>.<component>` name written into the header.
    name: String,
    /// The plane the element belongs to.
    plane: AovChannel,
    /// The sample index inside the plane's `[f32; 4]`: `0..=2` for R/G/B, `3`
    /// for A, and `0` for a scalar channel's `V`.
    component: usize,
}

/// The channel elements of a full AOV set, sorted by name.
fn channel_specs() -> Vec<ChannelSpec> {
    let mut specs = Vec::with_capacity(AovChannel::COUNT * 4);
    for plane in AovChannel::ALL {
        if plane.is_scalar() {
            specs.push(ChannelSpec {
                name: format!("{}.V", plane.name()),
                plane,
                component: 0,
            });
            continue;
        }
        for (component, suffix) in ["R", "G", "B", "A"].into_iter().enumerate() {
            specs.push(ChannelSpec {
                name: format!("{}.{suffix}", plane.name()),
                plane,
                component,
            });
        }
    }
    specs.sort_by(|left, right| left.name.cmp(&right.name));
    specs
}

fn push_name(buffer: &mut Vec<u8>, name: &str) {
    buffer.extend_from_slice(name.as_bytes());
    buffer.push(0);
}

fn push_u8(buffer: &mut Vec<u8>, value: u8) {
    buffer.push(value);
}

fn push_i32(buffer: &mut Vec<u8>, value: i32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(buffer: &mut Vec<u8>, value: f32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_attribute(buffer: &mut Vec<u8>, name: &str, kind: &str, payload: &[u8]) {
    push_name(buffer, name);
    push_name(buffer, kind);
    push_i32(buffer, payload.len() as i32);
    buffer.extend_from_slice(payload);
}

/// Encodes `set` as a single-part, scanline, uncompressed OpenEXR image.
pub(super) fn encode(set: &AovSet, format: ExrPixelFormat) -> Result<Vec<u8>, AovError> {
    let specs = channel_specs();
    let width = set.width();
    let height = set.height();
    if width == 0 || height == 0 {
        return Err(AovError::InvalidDataWindow);
    }
    let sample_bytes = format.sample_bytes();
    let pixel_type = format.pixel_type();

    let mut header = Vec::with_capacity(1024);
    header.extend_from_slice(&MAGIC.to_le_bytes());
    header.extend_from_slice(&VERSION_SINGLE_PART_SCANLINE.to_le_bytes());

    let mut channels = Vec::with_capacity(specs.len() * 32);
    for spec in &specs {
        push_name(&mut channels, &spec.name);
        push_i32(&mut channels, pixel_type);
        push_u8(&mut channels, 1); // pLinear: the data is linear, not perceptually coded
        channels.extend_from_slice(&[0, 0, 0]); // reserved
        push_i32(&mut channels, 1); // xSampling
        push_i32(&mut channels, 1); // ySampling
    }
    channels.push(0); // end of the channel list
    push_attribute(&mut header, "channels", "chlist", &channels);

    push_attribute(&mut header, "compression", "compression", &[COMPRESSION_NONE]);

    let mut window = Vec::with_capacity(16);
    for value in [0_i32, 0, width as i32 - 1, height as i32 - 1] {
        push_i32(&mut window, value);
    }
    push_attribute(&mut header, "dataWindow", "box2i", &window);
    push_attribute(&mut header, "displayWindow", "box2i", &window);

    push_attribute(
        &mut header,
        "lineOrder",
        "lineOrder",
        &[LINE_ORDER_INCREASING_Y],
    );

    let mut aspect = Vec::with_capacity(4);
    push_f32(&mut aspect, 1.0);
    push_attribute(&mut header, "pixelAspectRatio", "float", &aspect);

    let mut screen_center = Vec::with_capacity(8);
    push_f32(&mut screen_center, 0.0);
    push_f32(&mut screen_center, 0.0);
    push_attribute(&mut header, "screenWindowCenter", "v2f", &screen_center);

    let mut screen_width = Vec::with_capacity(4);
    push_f32(&mut screen_width, 1.0);
    push_attribute(&mut header, "screenWindowWidth", "float", &screen_width);

    header.push(0); // end of the header

    let row_bytes = width as usize * specs.len() * sample_bytes as usize;
    let block_bytes = 8 + row_bytes;
    let offset_table_at = header.len();
    let blocks_at = offset_table_at + height as usize * 8;

    let mut bytes = Vec::with_capacity(blocks_at + block_bytes * height as usize);
    bytes.extend_from_slice(&header);
    for row in 0..height as usize {
        push_u64(&mut bytes, (blocks_at + row * block_bytes) as u64);
    }

    for row in 0..height {
        push_i32(&mut bytes, row as i32);
        push_i32(&mut bytes, row_bytes as i32);
        let row_start = row as usize * width as usize;
        for column in 0..width as usize {
            let index = row_start + column;
            for spec in &specs {
                let value = set.layer(spec.plane)[index][spec.component];
                match format {
                    ExrPixelFormat::Half => {
                        bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
                    }
                    ExrPixelFormat::Float => push_f32(&mut bytes, value),
                }
            }
        }
    }

    Ok(bytes)
}

/// A little-endian cursor over the encoded image.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], AovError> {
        let end = self
            .at
            .checked_add(count)
            .ok_or(AovError::Truncated { at: self.at })?;
        if end > self.bytes.len() {
            return Err(AovError::Truncated { at: self.at });
        }
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], AovError> {
        let slice = self.take(N)?;
        let mut out = [0_u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, AovError> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32, AovError> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }

    fn i32(&mut self) -> Result<i32, AovError> {
        Ok(i32::from_le_bytes(self.array::<4>()?))
    }

    fn u64(&mut self) -> Result<u64, AovError> {
        Ok(u64::from_le_bytes(self.array::<8>()?))
    }

    fn f32(&mut self) -> Result<f32, AovError> {
        Ok(f32::from_le_bytes(self.array::<4>()?))
    }

    fn f16(&mut self) -> Result<f32, AovError> {
        Ok(f16_bits_to_f32(u16::from_le_bytes(self.array::<2>()?)))
    }

    fn name(&mut self) -> Result<&'a str, AovError> {
        let start = self.at;
        let relative_end = self.bytes[start..]
            .iter()
            .position(|byte| *byte == 0)
            .ok_or(AovError::Truncated { at: start })?;
        let end = start + relative_end;
        let text = std::str::from_utf8(&self.bytes[start..end])
            .map_err(|_| AovError::Unsupported("non-UTF-8 attribute name"))?;
        self.at = end + 1;
        Ok(text)
    }
}

/// The header attributes this reader understands, with their raw payloads.
struct Header {
    channels: Vec<(String, i32)>,
    compression: Option<u8>,
    data_window: Option<[i32; 4]>,
    display_window: Option<[i32; 4]>,
    line_order: Option<u8>,
    header_len: usize,
}

fn parse_header(cursor: &mut Cursor<'_>) -> Result<Header, AovError> {
    let magic = cursor.u32()?;
    if magic != MAGIC {
        return Err(AovError::InvalidMagic(magic));
    }
    let version = cursor.u32()?;
    if version & (VERSION_FLAG_DEEP | VERSION_FLAG_MULTIPART) != 0
        || version & 0xFF != VERSION_SINGLE_PART_SCANLINE
    {
        return Err(AovError::UnsupportedVersion(version));
    }

    let mut header = Header {
        channels: Vec::new(),
        compression: None,
        data_window: None,
        display_window: None,
        line_order: None,
        header_len: 0,
    };

    loop {
        let name = cursor.name()?;
        if name.is_empty() {
            break;
        }
        let kind = cursor.name()?;
        let size = cursor.i32()?;
        if size < 0 {
            return Err(AovError::Truncated { at: cursor.at });
        }
        let payload = cursor.take(size as usize)?;
        match (name, kind) {
            ("channels", "chlist") => {
                let mut channels = Vec::new();
                let mut channel_cursor = Cursor::new(payload);
                loop {
                    let channel_name = channel_cursor.name()?;
                    if channel_name.is_empty() {
                        break;
                    }
                    let pixel_type = channel_cursor.i32()?;
                    let _p_linear = channel_cursor.u8()?;
                    let _reserved = channel_cursor.array::<3>()?;
                    let x_sampling = channel_cursor.i32()?;
                    let y_sampling = channel_cursor.i32()?;
                    if x_sampling != 1 || y_sampling != 1 {
                        return Err(AovError::Unsupported("subsampled AOV channels"));
                    }
                    if pixel_type != PIXEL_TYPE_HALF && pixel_type != PIXEL_TYPE_FLOAT {
                        return Err(AovError::Unsupported("unknown channel pixel type"));
                    }
                    channels.push((channel_name.to_owned(), pixel_type));
                }
                header.channels = channels;
            }
            ("compression", "compression") => {
                header.compression = Some(payload[0]);
            }
            ("dataWindow", "box2i") => {
                let mut box_cursor = Cursor::new(payload);
                let mut window = [0_i32; 4];
                for value in &mut window {
                    *value = box_cursor.i32()?;
                }
                header.data_window = Some(window);
            }
            ("displayWindow", "box2i") => {
                let mut box_cursor = Cursor::new(payload);
                let mut window = [0_i32; 4];
                for value in &mut window {
                    *value = box_cursor.i32()?;
                }
                header.display_window = Some(window);
            }
            ("lineOrder", "lineOrder") => {
                header.line_order = Some(payload[0]);
            }
            _ => {
                // Any other standard attribute (pixelAspectRatio, chromaticities,
                // screenWindow*, custom strings) is skipped: the writer emits
                // several of them and a reader only needs the ones it checks.
            }
        }
    }
    header.header_len = cursor.at;
    Ok(header)
}

/// Decodes a single-part, scanline, uncompressed OpenEXR image into a set.
pub(super) fn decode(bytes: &[u8]) -> Result<AovSet, AovError> {
    let mut cursor = Cursor::new(bytes);
    let header = parse_header(&mut cursor)?;

    if header.compression != Some(COMPRESSION_NONE) {
        return Err(AovError::Unsupported("compressed scanline blocks"));
    }
    if header.line_order != Some(LINE_ORDER_INCREASING_Y) {
        return Err(AovError::Unsupported("decreasing or random scanline order"));
    }
    let window = header.data_window.ok_or(AovError::MissingAttribute("dataWindow"))?;
    if window[0] != 0 || window[1] != 0 || window[2] < 0 || window[3] < 0 {
        return Err(AovError::InvalidDataWindow);
    }
    let display = header
        .display_window
        .ok_or(AovError::MissingAttribute("displayWindow"))?;
    if display != window {
        return Err(AovError::InvalidDataWindow);
    }
    let width = window[2] as u32 + 1;
    let height = window[3] as u32 + 1;

    let specs = channel_specs();
    if header.channels.len() != specs.len() {
        return Err(AovError::ChannelSet("channel count differs from the AOV set"));
    }
    // The file's channel order is the file's own business, but every element of
    // the AOV set must be present exactly once.
    let mut binding = Vec::with_capacity(specs.len());
    for (name, pixel_type) in &header.channels {
        let spec = specs
            .iter()
            .find(|spec| spec.name == *name)
            .ok_or(AovError::ChannelSet("unknown channel name"))?;
        binding.push((spec.plane, spec.component, *pixel_type));
    }

    // The offset table follows the header terminator.
    cursor.at = header.header_len;
    let mut offsets = Vec::with_capacity(height as usize);
    for _ in 0..height {
        offsets.push(cursor.u64()?);
    }

    let sample_bytes: usize = binding
        .iter()
        .map(|(_, _, pixel_type)| if *pixel_type == PIXEL_TYPE_HALF { 2 } else { 4 })
        .sum();
    let row_bytes = width as usize * sample_bytes;

    let mut set = AovSet::new(width, height);
    let stride = set.pixel_count();
    for (row_index, offset) in offsets.iter().enumerate() {
        let row = row_index as u32;
        let mut block = Cursor::new(bytes);
        block.at = *offset as usize;
        let block_row = block.i32()?;
        let block_size = block.i32()?;
        if block_row != row as i32 || block_size as usize != row_bytes {
            return Err(AovError::InvalidScanlineBlock { row });
        }
        let row_start = row_index * width as usize;
        for column in 0..width as usize {
            let index = row_start + column;
            for (plane, component, pixel_type) in &binding {
                let value = if *pixel_type == PIXEL_TYPE_HALF {
                    block.f16()?
                } else {
                    block.f32()?
                };
                let start = plane.layer_index() as usize * stride;
                if plane.is_scalar() {
                    // Mirrors `AovSet::set_sample`: the value lives in red and is
                    // replicated to green and blue, with alpha at coverage.
                    set.layers[start + index] = [value, value, value, 1.0];
                } else {
                    set.layers[start + index][*component] = value;
                }
            }
        }
    }

    Ok(set)
}

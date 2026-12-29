//! Optional real-device `BlockDeflate` backend.
//!
//! `BlockDeflate` stores independently addressable raw-DEFLATE streams. This
//! adapter owns only the format boundary: the GPU crate performs the complete
//! raw-DEFLATE decode, while the container keeps range, budget, and BLAKE3
//! validation authoritative.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;
use std::sync::OnceLock;

use prism_gdeflate_gpu::{
    DecodePath, DecoderError, DeflateBatchLimits, DeflateTile, GDeflateDecoder, GpuContext,
    GpuDeflate, ResidentDeflateTile,
};
use prism_render_architecture::compression::validate_deflate_bounded;

use crate::block::{
    BlockCodec, BlockDecodeBackend, BlockDecodePath, BlockDecodeReport, BlockDecodeRequest,
};
use crate::budget::zeroed;
use crate::format::{ChunkInfo, Codec, ContainerError, CHUNK_RECORD_SIZE, CHUNK_TABLE_RECORD_SIZE};
#[cfg(feature = "mmap")]
use crate::MmapRangeSource;
use crate::{ContainerReadBudget, ContainerReader, MemoryRangeSource};

enum ResidentBacking {
    Owned(Arc<[u8]>),
    #[cfg(feature = "mmap")]
    Mapped(Arc<MmapRangeSource>),
}

impl ResidentBacking {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            #[cfg(feature = "mmap")]
            Self::Mapped(source) => source.mapped_bytes(),
        }
    }
}

/// A reusable GPU-preferred decoder for `BlockDeflate` blocks.
pub struct GpuBlockDecodeBackend {
    context: Arc<GpuContext>,
    decoder: GDeflateDecoder,
    resident_decoder: OnceLock<Arc<GpuDeflate>>,
}

impl fmt::Debug for GpuBlockDecodeBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuBlockDecodeBackend")
            .field("adapter", &self.context.adapter_info().name)
            .finish_non_exhaustive()
    }
}

impl GpuBlockDecodeBackend {
    /// Compiles the GPU pipeline once and reuses it for all block reads.
    #[must_use]
    pub fn new(context: Arc<GpuContext>) -> Self {
        let decoder = GDeflateDecoder::new(&context);
        Self {
            context,
            decoder,
            resident_decoder: OnceLock::new(),
        }
    }

    /// Returns the shared GPU context.
    #[must_use]
    pub fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    /// Binds a validated `BlockDeflate` chunk using the reader's own immutable
    /// memory or mmap backing and shared budget.
    ///
    /// This deliberately does not accept caller-supplied bytes, chunk
    /// metadata, or a second budget: the same reader that authorized the
    /// container identity also supplies every retained capability. Ordinary
    /// range/remote readers return [`ContainerError::ResidentBackingUnsupported`]
    /// rather than copying the complete container. No decoded payload is
    /// produced here; resident reads use GPU-only batch decoding with no
    /// payload readback or CPU fallback.
    pub fn bind_validated_reader_chunk(
        &self,
        reader: &ContainerReader,
        chunk_id: u32,
    ) -> Result<GpuResidentBlockPayload, ContainerError> {
        let budget = reader.budget().clone();
        if let Some(bytes) = reader.validated_memory_bytes() {
            let source = MemoryRangeSource::new(bytes.clone());
            return self.bind_validated_source(
                reader,
                ResidentBacking::Owned(bytes),
                &source,
                chunk_id,
                budget,
            );
        }
        #[cfg(feature = "mmap")]
        if let Some(source) = reader.validated_mmap_source() {
            return self.bind_validated_source(
                reader,
                ResidentBacking::Mapped(source.clone()),
                source.as_ref(),
                chunk_id,
                budget,
            );
        }
        Err(ContainerError::ResidentBackingUnsupported)
    }

    fn bind_validated_source(
        &self,
        reader: &ContainerReader,
        backing: ResidentBacking,
        source: &dyn crate::RangeSource,
        chunk_id: u32,
        budget: ContainerReadBudget,
    ) -> Result<GpuResidentBlockPayload, ContainerError> {
        let info = reader.info();
        let limits = budget.limits();
        limits.check(
            "container bytes",
            info.total_len,
            limits.max_container_bytes,
        )?;
        let chunk = reader
            .chunk(chunk_id)
            .ok_or(ContainerError::InvalidDirectory)?;
        if chunk.codec != Codec::BlockDeflate {
            return Err(ContainerError::CodecNotSupportedForLayout(chunk.codec));
        }
        let metadata_bytes = u64::from(info.entry_count)
            .checked_mul(CHUNK_RECORD_SIZE as u64)
            .and_then(|size| {
                u64::from(info.chunk_count)
                    .checked_mul(CHUNK_TABLE_RECORD_SIZE as u64)
                    .and_then(|table| size.checked_add(table))
            })
            .ok_or(ContainerError::IntegerOverflow)?;
        limits.check(
            "entry count",
            u64::from(info.entry_count),
            u64::from(limits.max_records),
        )?;
        limits.check(
            "chunk count",
            u64::from(info.chunk_count),
            u64::from(limits.max_records),
        )?;
        let index = crate::block::parse_index(
            source,
            chunk.offset,
            chunk.stored_len,
            metadata_bytes,
            &budget,
        )?;
        if index.raw_len() != chunk.raw_len {
            return Err(ContainerError::InvalidDirectory);
        }
        limits.check(
            "resident block size",
            u64::from(index.block_size()),
            64 * 1024,
        )?;
        // Mount checks the outer chunk digest and each block digest. Explicitly
        // bind the inner whole-payload digest to that authoritative chunk hash.
        if index.raw_hash() != chunk.hash {
            return Err(ContainerError::HashMismatch);
        }
        let decoder = self
            .resident_decoder
            .get_or_init(|| Arc::new(GpuDeflate::new(&self.context)))
            .clone();
        Ok(GpuResidentBlockPayload {
            backing,
            chunk,
            index,
            budget,
            context: self.context.clone(),
            decoder,
        })
    }
}

/// A private validation capability bound to an immutable stored container.
///
/// Created only by [`GpuBlockDecodeBackend::bind_validated_reader_chunk`]. It retains
/// its context, decoder, bytes, and budgeted metadata independently of the
/// original reader/backend. Stored bytes are retained; decoded bytes are not.
pub struct GpuResidentBlockPayload {
    backing: ResidentBacking,
    chunk: ChunkInfo,
    index: crate::block::BlockIndex,
    budget: ContainerReadBudget,
    context: Arc<GpuContext>,
    decoder: Arc<GpuDeflate>,
}

/// One all-or-nothing resident range result, in increasing payload order.
#[derive(Debug)]
pub struct GpuResidentBlockRange {
    range: Range<u64>,
    slices: Vec<GpuResidentBlockSlice>,
}

impl GpuResidentBlockRange {
    /// Exact requested range, relative to the decoded chunk.
    #[must_use]
    pub fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// Owned block outputs with explicit offsets for the requested bytes.
    #[must_use]
    pub fn slices(&self) -> &[GpuResidentBlockSlice] {
        &self.slices
    }

    /// Transfers the independent outputs to downstream consumers.
    #[must_use]
    pub fn into_slices(self) -> Vec<GpuResidentBlockSlice> {
        self.slices
    }
}

/// An owned decoded block and the precise bytes selected from it.
///
/// Offsets need not be word aligned. Consumers must use byte addressing or
/// align GPU copies themselves; allocation padding is never logical output.
#[derive(Clone, Debug)]
pub struct GpuResidentBlockSlice {
    tile: Arc<ResidentDeflateTile>,
    block_index: u32,
    buffer_range: Range<u64>,
    output_offset: u64,
}

impl GpuResidentBlockSlice {
    /// Complete owned block output for binding or copying on the same device.
    #[must_use]
    pub fn tile(&self) -> &ResidentDeflateTile {
        &self.tile
    }

    /// Index in the original independent block table.
    #[must_use]
    pub fn block_index(&self) -> u32 {
        self.block_index
    }

    /// Exact requested byte interval within the block's GPU buffer.
    #[must_use]
    pub fn buffer_range(&self) -> Range<u64> {
        self.buffer_range.clone()
    }

    /// Byte offset within the complete requested output range.
    #[must_use]
    pub fn output_offset(&self) -> u64 {
        self.output_offset
    }

    /// Transfers shared block ownership, preserving its interval and offset.
    /// Overlapping/duplicate batch requests retain the same resident tile.
    #[must_use]
    pub fn into_parts(self) -> (Arc<ResidentDeflateTile>, Range<u64>, u64) {
        (self.tile, self.buffer_range, self.output_offset)
    }
}

impl GpuResidentBlockPayload {
    /// Validated chunk metadata from the reader that authorized this payload.
    #[must_use]
    pub fn chunk(&self) -> ChunkInfo {
        self.chunk
    }

    /// Device on which returned block buffers may be consumed.
    #[must_use]
    pub fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    pub(crate) fn budget(&self) -> &ContainerReadBudget {
        &self.budget
    }

    /// Decodes only independent blocks intersecting `offset..offset + len`.
    ///
    /// Admission includes complete touched blocks, lane padding, uniforms, and
    /// status staging. Host byte buffers use the shared container budget. All
    /// ranges and admission are checked before GPU submission; temporary host
    /// allocations are reserved against that budget before allocation. The
    /// CPU only validates compressed syntax/counts and transposes stored words;
    /// it neither inflates nor receives decoded payload bytes.
    ///
    /// Integrity relies on the authoritative mount-time block/chunk BLAKE3
    /// checks bound to these exact immutable encoded bytes. GPU statuses must
    /// additionally validate every block before any result is published.
    pub fn read_range_resident(
        &self,
        offset: u64,
        len: u64,
        admission: DeflateBatchLimits,
    ) -> Result<GpuResidentBlockRange, ContainerError> {
        let end = offset
            .checked_add(len)
            .ok_or(ContainerError::IntegerOverflow)?;
        self.read_ranges_resident(&[offset..end], admission)?
            .pop()
            .ok_or(ContainerError::InvalidDecodeReport)
    }

    /// Decodes the union of blocks touched by a complete batch, once per block.
    ///
    /// Results preserve request order, duplicates and empty ranges. Slices of
    /// the same block share one resident tile; their offsets are relative to
    /// their own request. Output bytes (including duplicates), unique tiles,
    /// device bytes and host descriptors are admitted for the entire batch
    /// before GPU submission. No decoded payload is read back or CPU-inflated.
    pub fn read_ranges_resident(
        &self,
        ranges: &[Range<u64>],
        admission: DeflateBatchLimits,
    ) -> Result<Vec<GpuResidentBlockRange>, ContainerError> {
        let limits = self.budget.limits();
        let block_size = u64::from(self.index.block_size());
        let mut output_bytes = 0u64;
        let mut slice_count = 0u64;
        // Validate even late/empty requests before any allocation or decode.
        for range in ranges {
            if range.start > range.end || range.end > self.chunk.raw_len {
                return Err(ContainerError::InvalidRange);
            }
            output_bytes = output_bytes
                .checked_add(range.end - range.start)
                .ok_or(ContainerError::IntegerOverflow)?;
            slice_count = slice_count
                .checked_add(resident_span(range, block_size)?.count())
                .ok_or(ContainerError::IntegerOverflow)?;
        }
        limits.check("output bytes", output_bytes, limits.max_output_bytes)?;
        let range_count =
            u64::try_from(ranges.len()).map_err(|_| ContainerError::IntegerOverflow)?;
        let plan_bytes = range_count
            .checked_mul(
                (size_of::<ResidentBlockSpan>() + size_of::<GpuResidentBlockRange>()) as u64,
            )
            .and_then(|size| {
                slice_count
                    .checked_mul(size_of::<GpuResidentBlockSlice>() as u64)
                    .and_then(|slices| size.checked_add(slices))
            })
            .ok_or(ContainerError::IntegerOverflow)?;
        // Empty requests still consume result descriptors and cannot bypass
        // the shared host budget. This reservation lives through submission.
        let _plan_reservation = self.budget.reserve(plan_bytes)?;
        let mut spans = Vec::new();
        spans
            .try_reserve_exact(ranges.len())
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        for range in ranges {
            let span = resident_span(range, block_size)?;
            if span.count() != 0 {
                spans.push(span);
            }
        }
        // Sorting intervals, not every repeated block hit, bounds planning
        // memory by request count even for many overlapping large requests.
        spans.sort_unstable_by_key(|span| span.first);
        let mut merged = 0usize;
        for index in 0..spans.len() {
            let span = spans[index];
            if merged != 0 && u64::from(span.first) <= u64::from(spans[merged - 1].last) + 1 {
                spans[merged - 1].last = spans[merged - 1].last.max(span.last);
            } else {
                spans[merged] = span;
                merged += 1;
            }
        }
        spans.truncate(merged);
        let count = spans.iter().try_fold(0u64, |count, span| {
            count
                .checked_add(span.count())
                .ok_or(ContainerError::IntegerOverflow)
        })?;
        limits.check(
            "resident tiles",
            count,
            u64::try_from(admission.max_tiles).map_err(|_| ContainerError::IntegerOverflow)?,
        )?;
        let mut device_bytes = 0u64;
        let mut padded_bytes = 0u64;
        // Separate admission from preparation: even the final unique block
        // rejects the whole batch before input preparation or submission.
        for number in spans.iter().flat_map(|span| span.first..=span.last) {
            let record = resident_record(self.backing.bytes(), &self.index, number)?;
            limits.unit(record.stored.len() as u64, record.raw_len)?;
            let padded = padded_len(record.stream_len()?)?;
            padded_bytes = padded_bytes
                .checked_add(padded)
                .ok_or(ContainerError::IntegerOverflow)?;
            let output_bytes = record
                .raw_len
                .div_ceil(4)
                .checked_mul(4)
                .ok_or(ContainerError::IntegerOverflow)?;
            device_bytes = device_bytes
                .checked_add(padded)
                .and_then(|size| size.checked_add(output_bytes))
                // 32 uniform + 8 status + 8 packed status bytes per tile.
                .and_then(|size| size.checked_add(48))
                .ok_or(ContainerError::IntegerOverflow)?;
        }
        limits.check(
            "resident device bytes",
            device_bytes,
            admission.max_device_bytes,
        )?;
        let count_usize = usize::try_from(count).map_err(|_| ContainerError::IntegerOverflow)?;
        let descriptor_size = size_of::<Vec<u8>>()
            + size_of::<DeflateTile<'_>>()
            + size_of::<ResidentBlockPlan>()
            + size_of::<Arc<ResidentDeflateTile>>()
            // Returned decoder vector plus the retained Arc allocation and
            // its strong/weak counters. Slice descriptors were reserved above.
            + 2 * size_of::<ResidentDeflateTile>()
            + 2 * size_of::<usize>()
            // Decoder preparation owns 32-byte parameters, a word-vector
            // descriptor and an output length. Its dispatch owns three GPU
            // handles; conservatively charge a whole retained tile per handle
            // (buffer plus instance/device ownership), not just an Arc pointer.
            + size_of::<([u32; 8], Vec<u32>, u64)>()
            + 3 * size_of::<ResidentDeflateTile>();
        let host_bytes = count
            .checked_mul(descriptor_size as u64 + 8)
            // Adapter lane bytes plus the batch transport's copied u32 words.
            .and_then(|size| {
                padded_bytes
                    .checked_mul(2)
                    .and_then(|b| size.checked_add(b))
            })
            .ok_or(ContainerError::IntegerOverflow)?;
        let _reservation = self.budget.reserve(host_bytes)?;
        let mut inputs = Vec::new();
        let mut requests = Vec::new();
        let mut blocks = Vec::new();
        let mut shared_tiles = Vec::new();
        let mut results = Vec::new();
        inputs
            .try_reserve_exact(count_usize)
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        requests
            .try_reserve_exact(count_usize)
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        blocks
            .try_reserve_exact(count_usize)
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        shared_tiles
            .try_reserve_exact(count_usize)
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        results
            .try_reserve_exact(ranges.len())
            .map_err(|_| ContainerError::BackendAllocationFailed)?;
        for range in ranges {
            let count = usize::try_from(resident_span(range, block_size)?.count())
                .map_err(|_| ContainerError::IntegerOverflow)?;
            let mut slices = Vec::new();
            slices
                .try_reserve_exact(count)
                .map_err(|_| ContainerError::BackendAllocationFailed)?;
            results.push(GpuResidentBlockRange {
                range: range.clone(),
                slices,
            });
        }
        if count == 0 {
            return Ok(results);
        }
        for number in spans.iter().flat_map(|span| span.first..=span.last) {
            let record = resident_record(self.backing.bytes(), &self.index, number)?;
            let raw_len =
                usize::try_from(record.raw_len).map_err(|_| ContainerError::IntegerOverflow)?;
            if !record.raw {
                let decoded_len = validate_deflate_bounded(record.stored, raw_len)
                    .map_err(|_| ContainerError::CompressionFailed)?;
                if decoded_len as u64 != record.raw_len {
                    return Err(ContainerError::LengthMismatch);
                }
            }
            inputs.push(interleave_record(&record)?);
            blocks.push(ResidentBlockPlan {
                number,
                raw_offset: record.raw_offset,
                raw_len: record.raw_len,
                stream_len: usize::try_from(record.stream_len()?)
                    .map_err(|_| ContainerError::IntegerOverflow)?,
            });
        }
        // Validate coverage and all slice arithmetic for every request before
        // submitting; reconstruction below only retains shared tile handles.
        for result in &results {
            let mut covered = 0u64;
            let span = resident_span(&result.range, block_size)?;
            if span.count() == 0 {
                continue;
            }
            let indices = span.indices(&blocks)?;
            for block in &blocks[indices] {
                let (selected, offset) = block.selection(&result.range)?;
                if offset != covered {
                    return Err(ContainerError::InvalidDirectory);
                }
                covered = covered
                    .checked_add(selected.end - selected.start)
                    .ok_or(ContainerError::IntegerOverflow)?;
            }
            if covered != result.range.end - result.range.start {
                return Err(ContainerError::InvalidDirectory);
            }
        }
        for (input, block) in inputs.iter().zip(&blocks) {
            requests.push(DeflateTile {
                interleaved: input,
                compressed_size: block.stream_len,
                expected_output_size: usize::try_from(block.raw_len)
                    .map_err(|_| ContainerError::IntegerOverflow)?,
            });
        }
        let tiles = self
            .decoder
            .decompress_batch_resident(&self.context, &requests, admission)
            .map_err(|error| ContainerError::BlockDecodeFailed(error.to_string()))?;
        if tiles.len() != count_usize {
            return Err(ContainerError::InvalidDecodeReport);
        }
        for (tile, block) in tiles.into_iter().zip(&blocks) {
            if tile.byte_len() != block.raw_len {
                return Err(ContainerError::InvalidDecodeReport);
            }
            shared_tiles.push(Arc::new(tile));
        }
        for result in &mut results {
            let span = resident_span(&result.range, block_size)?;
            if span.count() == 0 {
                continue;
            }
            for index in span.indices(&blocks)? {
                let block = &blocks[index];
                let (buffer_range, output_offset) = block.selection(&result.range)?;
                result.slices.push(GpuResidentBlockSlice {
                    tile: shared_tiles[index].clone(),
                    block_index: block.number,
                    buffer_range,
                    output_offset,
                });
            }
        }
        Ok(results)
    }
}

#[derive(Clone, Copy)]
struct ResidentBlockSpan {
    first: u32,
    last: u32,
}

impl ResidentBlockSpan {
    fn count(self) -> u64 {
        if self.first > self.last {
            0
        } else {
            u64::from(self.last) - u64::from(self.first) + 1
        }
    }

    fn indices(self, blocks: &[ResidentBlockPlan]) -> Result<Range<usize>, ContainerError> {
        if self.count() == 0 {
            return Ok(0..0);
        }
        let first = blocks
            .binary_search_by_key(&self.first, |block| block.number)
            .map_err(|_| ContainerError::InvalidDirectory)?;
        let count = usize::try_from(self.count()).map_err(|_| ContainerError::IntegerOverflow)?;
        let end = first
            .checked_add(count)
            .ok_or(ContainerError::IntegerOverflow)?;
        let selected = blocks
            .get(first..end)
            .ok_or(ContainerError::InvalidDirectory)?;
        if selected.last().map(|block| block.number) != Some(self.last) {
            return Err(ContainerError::InvalidDirectory);
        }
        Ok(first..end)
    }
}

fn resident_span(range: &Range<u64>, block_size: u64) -> Result<ResidentBlockSpan, ContainerError> {
    if range.is_empty() {
        return Ok(ResidentBlockSpan { first: 1, last: 0 });
    }
    Ok(ResidentBlockSpan {
        first: u32::try_from(range.start / block_size)
            .map_err(|_| ContainerError::IntegerOverflow)?,
        last: u32::try_from((range.end - 1) / block_size)
            .map_err(|_| ContainerError::IntegerOverflow)?,
    })
}

struct ResidentBlockPlan {
    number: u32,
    raw_offset: u64,
    raw_len: u64,
    stream_len: usize,
}

impl ResidentBlockPlan {
    fn selection(&self, range: &Range<u64>) -> Result<(Range<u64>, u64), ContainerError> {
        let end = self
            .raw_offset
            .checked_add(self.raw_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        let start = range.start.max(self.raw_offset);
        let stop = range.end.min(end);
        if start >= stop {
            return Err(ContainerError::InvalidDirectory);
        }
        Ok((
            start - self.raw_offset..stop - self.raw_offset,
            start - range.start,
        ))
    }
}

struct ResidentRecord<'a> {
    stored: &'a [u8],
    raw_offset: u64,
    raw_len: u64,
    raw: bool,
}

impl ResidentRecord<'_> {
    fn stream_len(&self) -> Result<u64, ContainerError> {
        let len = self.stored.len() as u64;
        if self.raw {
            // Stored DEFLATE framing lets raw and compressed container blocks
            // share one GPU batch without synthesizing decoded CPU payloads.
            len.checked_add(len.div_ceil(u64::from(u16::MAX)) * 5)
                .ok_or(ContainerError::IntegerOverflow)
        } else {
            Ok(len)
        }
    }
}

fn resident_record<'a>(
    bytes: &'a [u8],
    index: &crate::block::BlockIndex,
    number: u32,
) -> Result<ResidentRecord<'a>, ContainerError> {
    // The format module remains the sole owner of wire offsets and records.
    let record = index.encoded_block(bytes, number)?;
    Ok(ResidentRecord {
        stored: record.stored,
        raw_offset: record.raw_offset,
        raw_len: record.raw_len,
        raw: record.codec == BlockCodec::Raw,
    })
}

fn padded_len(len: u64) -> Result<u64, ContainerError> {
    len.checked_add(127)
        .map(|size| size / 128 * 128)
        .ok_or(ContainerError::IntegerOverflow)
}

fn interleave_record(record: &ResidentRecord<'_>) -> Result<Vec<u8>, ContainerError> {
    let mut output = zeroed(padded_len(record.stream_len()?)?)?;
    let rounds = output.len() / 128;
    let mut position = 0usize;
    let mut put = |byte| {
        let word = position / 4;
        let destination = (word % 32 * rounds + word / 32) * 4 + position % 4;
        output[destination] = byte;
        position += 1;
    };
    if record.raw {
        let count = record.stored.len().div_ceil(u16::MAX as usize);
        for (number, chunk) in record.stored.chunks(u16::MAX as usize).enumerate() {
            put(u8::from(number + 1 == count));
            let len = chunk.len() as u16;
            for byte in len.to_le_bytes().into_iter().chain((!len).to_le_bytes()) {
                put(byte);
            }
            for &byte in chunk {
                put(byte);
            }
        }
    } else {
        for &byte in record.stored {
            put(byte);
        }
    }
    Ok(output)
}

impl BlockDecodeBackend for GpuBlockDecodeBackend {
    fn decode_block(
        &self,
        request: BlockDecodeRequest<'_>,
        output: &mut [u8],
    ) -> Result<BlockDecodeReport, ContainerError> {
        if request.raw_len
            != u64::try_from(output.len()).map_err(|_| ContainerError::IntegerOverflow)?
        {
            return Err(ContainerError::LengthMismatch);
        }
        match request.codec {
            BlockCodec::Raw => {
                if request.stored.len() != output.len() {
                    return Err(ContainerError::InvalidDirectory);
                }
                output.copy_from_slice(request.stored);
                Ok(BlockDecodeReport {
                    path: BlockDecodePath::Raw,
                    gpu_attempted: false,
                    compressed_bytes: u64::try_from(request.stored.len())
                        .map_err(|_| ContainerError::IntegerOverflow)?,
                    uncompressed_bytes: u64::try_from(output.len())
                        .map_err(|_| ContainerError::IntegerOverflow)?,
                })
            }
            BlockCodec::Deflate => {
                let decoded = self
                    .decoder
                    .decode_raw_deflate_bounded(
                        &self.context,
                        request.stored,
                        output.len(),
                        output.len(),
                    )
                    .map_err(map_decoder_error)?;
                if decoded.bytes.len() != output.len() {
                    return Err(ContainerError::LengthMismatch);
                }
                output.copy_from_slice(&decoded.bytes);
                let path = match decoded.report.path {
                    DecodePath::Cpu => BlockDecodePath::CpuDeflate,
                    DecodePath::GpuDeflate => BlockDecodePath::GpuDeflate,
                    DecodePath::CpuFallback => BlockDecodePath::CpuFallback,
                };
                Ok(BlockDecodeReport {
                    path,
                    gpu_attempted: decoded.report.gpu_attempted,
                    compressed_bytes: u64::try_from(decoded.report.compressed_bytes)
                        .map_err(|_| ContainerError::IntegerOverflow)?,
                    uncompressed_bytes: u64::try_from(decoded.report.uncompressed_bytes)
                        .map_err(|_| ContainerError::IntegerOverflow)?,
                })
            }
        }
    }
}

fn map_decoder_error(error: DecoderError) -> ContainerError {
    match error {
        DecoderError::AllocationFailed => ContainerError::BackendAllocationFailed,
        DecoderError::Format(error) => ContainerError::BlockDecodeFailed(format!("{error:?}")),
    }
}

// Canonical ABI constants are substituted from Rust size_of!/offset_of!.
const HEADER_WORDS: u32 = $HEADER_WORDSu;
const HEADER_ACTIVE: u32 = $HEADER_ACTIVEu;
const HEADER_OFFSET: u32 = $HEADER_OFFSETu;
const HEADER_COUNT: u32 = $HEADER_COUNTu;
const HEADER_OPTICAL_OFFSET: u32 = $HEADER_OPTICAL_OFFSETu;
const HEADER_OPTICAL_SIZE: u32 = $HEADER_OPTICAL_SIZEu;
const HEADER_PARAMETER_OFFSET: u32 = $HEADER_PARAMETER_OFFSETu;
const HEADER_GENERATION: u32 = $HEADER_GENERATIONu;
const HEADER_REVISION: u32 = $HEADER_REVISIONu;
const OPTICAL_HEADER_WORDS: u32 = $OPTICAL_HEADER_WORDSu;
const OPTICAL_OWNER_WORD: u32 = $OPTICAL_OWNER_WORDu;
const OPTICAL_TEXTURE_COUNT_WORD: u32 = $OPTICAL_TEXTURE_COUNT_WORDu;
const OPTICAL_VERSION: u32 = $OPTICAL_VERSIONu;
const MATERIAL_ABI_VERSION: u32 = $MATERIAL_ABI_VERSIONu;
const ROW_WORDS: u32 = $ROW_WORDSu;
const ROW_ID: u32 = $ROW_IDu;
const ROW_WIDTH: u32 = $ROW_WIDTHu;
const ROW_HEIGHT: u32 = $ROW_HEIGHTu;
const ROW_PAGE_SIZE: u32 = $ROW_PAGE_SIZEu;
const ROW_SAMPLER_FLAGS: u32 = $ROW_SAMPLER_FLAGSu;
const ROW_SAMPLER_LOD_MIN: u32 = $ROW_SAMPLER_LOD_MINu;
const ROW_SAMPLER_LOD_MAX: u32 = $ROW_SAMPLER_LOD_MAXu;
const ROW_SAMPLER_ANISOTROPY: u32 = $ROW_SAMPLER_ANISOTROPYu;
const RECORDS_PER_LANE: u32 = $RECORDS_PER_LANEu;
const MASKED_SAMPLE_WORDS: u32 = $MASKED_SAMPLE_WORDSu;
const GI_HIT_WORDS: u32 = $GI_HIT_WORDSu;

struct Params {
    width: u32,
    height: u32,
    samples: u32,
    lanes: u32,
    output_offset: u32,
    slots: u32,
    row_phase: u32,
    sample_phase: u32,
    tap_budget: u32,
    input_mode: u32,
    raw_offset: u32,
    padding2: u32,
}
@group(0) @binding(0) var surface_id: texture_2d<u32>;
@group(0) @binding(1) var surface_data: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> headers: array<u32>;
@group(0) @binding(3) var<storage, read> rows: array<u32>;
@group(0) @binding(4) var<storage, read_write> requests: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read> parameters: array<u32>;
@group(0) @binding(7) var surface_gradients: texture_2d<f32>;
@group(0) @binding(8) var surface_certification: texture_2d<u32>;
@group(0) @binding(9) var<storage, read> masked_samples: array<u32>;

// Reduce before scaling to keep finite, very large UVs out of integer casts.
// Addressing still happens for each texel, including taps across wrap seams.
fn bounded_uv(uv: f32, mode: u32) -> f32 {
    if mode == 0u { return clamp(uv, 0.0, 1.0); }
    if mode == 1u { return uv - floor(uv); }
    if mode == 2u {
        let period = uv - 2.0 * floor(uv * 0.5);
        return 1.0 - abs(period - 1.0);
    }
    return clamp(uv, -1.0, 2.0);
}

// A border texel has no source page. Other modes resolve the individual tap
// rather than clamping the center page (which loses bilinear neighbor pages).
fn address_texel(texel: i32, extent: u32, mode: u32) -> u32 {
    let size = i32(extent);
    if mode == 3u && (texel < 0 || texel >= size) { return 0xffffffffu; }
    if mode == 0u || mode == 3u { return u32(clamp(texel, 0, size - 1)); }
    if mode == 1u { return u32(((texel % size) + size) % size); }
    let period = size * 2;
    let wrapped = ((texel % period) + period) % period;
    return u32(select(wrapped, period - 1 - wrapped, wrapped >= size));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let slot = invocation.x;
    if slot >= params.slots { return; }
    let output_index = params.output_offset + slot;
    if output_index >= arrayLength(&requests) { return; }
    requests[output_index] = vec4<u32>(0xffffffffu, 0u, 0u, 0u);
    if params.samples == 0u || params.lanes == 0u || params.width == 0u || params.height == 0u { return; }
    if params.tap_budget == 0u || params.tap_budget > 16u { return; }
    let records_per_lane = RECORDS_PER_LANE * params.tap_budget;
    let logical = slot / records_per_lane;
    let directional_tap = (slot % records_per_lane) / RECORDS_PER_LANE;
    let tap_slot = slot % RECORDS_PER_LANE;
    let sample_index = logical / params.lanes;
    let lane = logical % params.lanes;
    if sample_index >= params.samples { return; }
    let pixels = params.width * params.height;
    // Partition the entire image into nonempty strata, then rotate within
    // each stratum. Split products so even the u32 pixel limit cannot overflow.
    let quotient = pixels / params.samples;
    let remainder = pixels % params.samples;
    let start = sample_index * quotient + (sample_index * remainder) / params.samples;
    let end = (sample_index + 1u) * quotient + ((sample_index + 1u) * remainder) / params.samples;
    let span = end - start;
    let center = span / 2u;
    var phase = params.sample_phase % span;
    if phase >= span - center { phase -= span - center; }
    else { phase += center; }
    let pixel_index = start + phase;
    let pixel = vec2<i32>(i32(pixel_index % params.width), i32(pixel_index / params.width));
    var data: vec4<f32>;
    var gradients: vec4<f32>;
    var material: u32;
    var generation: u32 = 0u;
    var revision: u32 = 0u;
    if params.input_mode == 0u {
        data = textureLoad(surface_data, pixel, 0);
        // C authenticates A's derivative interpretation; legacy emissive/metallic
        // payloads must never be interpreted as UV derivatives.
        let certification = textureLoad(surface_certification, pixel, 0).x >> 24u;
        if (certification & ~31u) != 0u || (certification & 0x13u) != 0x13u { return; }
        gradients = textureLoad(surface_gradients, pixel, 0);
        material = textureLoad(surface_id, pixel, 0).x;
    } else if params.input_mode == 1u || params.input_mode == 2u {
        if params.height != 1u { return; }
        var base: u32;
        if params.input_mode == 1u {
            if params.width != 32u { return; }
            let capacity = arrayLength(&masked_samples) / MASKED_SAMPLE_WORDS;
            if params.raw_offset > capacity || pixel_index >= capacity - params.raw_offset { return; }
            base = (params.raw_offset + pixel_index) * MASKED_SAMPLE_WORDS;
        } else {
            // GI binds the FULL trace output, including canonical live hits.
            // raw_offset is a word offset, unlike masked mode's sample offset.
            // Division proves the entire selected range before multiplication,
            // so a corrupt offset/count cannot wrap into the hit records.
            let words = arrayLength(&masked_samples);
            // width is the full ray/sample count, not params.samples (the
            // bounded sampling quota). Prove the exact hit-tail boundary as
            // well as bounds: an in-bounds offset must not alias the hit prefix.
            if params.width > words / GI_HIT_WORDS { return; }
            if params.raw_offset != params.width * GI_HIT_WORDS { return; }
            if params.raw_offset > words { return; }
            if params.width > (words - params.raw_offset) / MASKED_SAMPLE_WORDS { return; }
            if pixel_index >= params.width { return; }
            base = params.raw_offset + pixel_index * MASKED_SAMPLE_WORDS;
        }
        if masked_samples[base] != 1u || masked_samples[base+7u] != 0u { return; }
        material = masked_samples[base+1u];
        generation = masked_samples[base+2u]; revision = masked_samples[base+3u];
        data = vec4<f32>(bitcast<f32>(masked_samples[base+4u]),
            bitcast<f32>(masked_samples[base+5u]), 0.0, bitcast<f32>(masked_samples[base+6u]));
        gradients = bitcast<vec4<f32>>(vec4<u32>(masked_samples[base+8u], masked_samples[base+9u],
            masked_samples[base+10u], masked_samples[base+11u]));
    } else { return; }
    // Surface encode admits only finite, strictly positive UV footprints.
    // Clears and discarded fragments have zero data, even when material 0
    // is live. They must not consume residency for that unrelated material.
    if !(all(data.xy >= vec2<f32>(-1.0e30)) && all(data.xy <= vec2<f32>(1.0e30))) { return; }
    if (bitcast<u32>(data.w) & 0x7f800000u) == 0x7f800000u
        || any((bitcast<vec4<u32>>(gradients) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u)) { return; }
    if params.input_mode == 2u {
        // A valid GI sample certifies a known footprint. An exact point query
        // has zero scalar and gradients and legitimately demands mip zero.
        let length_x = prism_texture_footprint_length(gradients.xy);
        let length_y = prism_texture_footprint_length(gradients.zw);
        if length_x < 0.0 || length_y < 0.0 || data.w != max(length_x, length_y) { return; }
        let zero_gradients = all((bitcast<vec4<u32>>(gradients) & vec4<u32>(0x7fffffffu)) == vec4<u32>(0u));
        if (data.w == 0.0) != zero_gradients { return; }
    } else {
        if !(data.w > 0.0 && data.w <= 1.0e30)
            || !(all(gradients >= vec4<f32>(-1.0e30)) && all(gradients <= vec4<f32>(1.0e30)))
            || all(gradients == vec4<f32>(0.0)) { return; }
    }
    if material >= arrayLength(&headers) / HEADER_WORDS { return; }
    let header = material * HEADER_WORDS;
    if headers[header + HEADER_ACTIVE] != 1u { return; }
    if params.input_mode != 0u && (headers[header+HEADER_GENERATION] != generation
        || headers[header+HEADER_REVISION] != revision) { return; }
    let offset = headers[header + HEADER_OFFSET];
    var count = headers[header + HEADER_COUNT];
    let optical_size = headers[header + HEADER_OPTICAL_SIZE];
    if optical_size != 0u {
        let base = headers[header + HEADER_OPTICAL_OFFSET];
        let length = arrayLength(&parameters);
        if base > length || optical_size > length-base || optical_size < OPTICAL_HEADER_WORDS { return; }
        if parameters[base] != OPTICAL_VERSION || parameters[base+3u] != optical_size
            || parameters[base+OPTICAL_OWNER_WORD] != headers[header+HEADER_PARAMETER_OFFSET]
            || parameters[base+OPTICAL_OWNER_WORD+1u] != headers[header+HEADER_GENERATION]
            || parameters[base+OPTICAL_OWNER_WORD+2u] != headers[header+HEADER_REVISION]
            || parameters[base+OPTICAL_OWNER_WORD+3u] != MATERIAL_ABI_VERSION
            || parameters[base+OPTICAL_TEXTURE_COUNT_WORD-1u] != count
            || parameters[base+OPTICAL_TEXTURE_COUNT_WORD+1u] != offset { return; }
        count = parameters[base+OPTICAL_TEXTURE_COUNT_WORD];
        if count < headers[header+HEADER_COUNT] { return; }
    }
    let row_capacity = arrayLength(&rows) / ROW_WORDS;
    if count == 0u || offset > row_capacity || count > row_capacity - offset || lane >= count { return; }
    // No material row cap: move the bounded window through a large material.
    let row_phase = params.row_phase % count;
    let relative = select(row_phase + lane, lane - (count - row_phase), lane >= count - row_phase);
    let row = (offset + relative) * ROW_WORDS;
    let texture = rows[row + ROW_ID];
    let width = rows[row + ROW_WIDTH];
    let height = rows[row + ROW_HEIGHT];
    let page_size = rows[row + ROW_PAGE_SIZE];
    if texture >= 0xfffffffeu || width == 0u || height == 0u || page_size == 0u
        || width > 0x00ffffffu || height > 0x00ffffffu { return; }
    let flags = rows[row + ROW_SAMPLER_FLAGS];
    let lod_min_bits = rows[row + ROW_SAMPLER_LOD_MIN];
    let lod_max_bits = rows[row + ROW_SAMPLER_LOD_MAX];
    let lod_min = bitcast<f32>(lod_min_bits);
    let lod_max = bitcast<f32>(lod_max_bits);
    let anisotropy = rows[row + ROW_SAMPLER_ANISOTROPY];
    // All reserved flag bits, border type 3, nonfinite/reversed/negative LOD
    // clamps and invalid anisotropy caps fail closed, before generating demand.
    if (flags & ~0x1ffu) != 0u || ((flags >> 7u) & 3u) == 3u
        || (lod_min_bits & 0x7f800000u) == 0x7f800000u
        || (lod_max_bits & 0x7f800000u) == 0x7f800000u
        || !(lod_min >= 0.0 && lod_max >= lod_min)
        || anisotropy < 1u || anisotropy > 16u || anisotropy > params.tap_budget
        || (anisotropy > 1u && (flags & 0x70u) != 0x70u) { return; }
    let axis = max(width, height);
    let max_mip = 31u - countLeadingZeros(axis);
    let footprint = prism_texture_footprint(vec2<u32>(width, height), anisotropy, data.w, gradients);
    if !footprint.valid || directional_tap >= footprint.tap_count { return; }
    let sampler_lod = clamp(footprint.lod, lod_min, lod_max);
    let lod = min(sampler_lod, f32(max_mip));
    let mip_lane = tap_slot / 4u;
    let texel_lane = tap_slot % 4u;
    let mip_linear = (flags & 0x40u) != 0u;
    if mip_lane != 0u && (!mip_linear || fract(lod) == 0.0) { return; }
    let mip = min(u32(select(floor(lod + 0.5), floor(lod) + f32(mip_lane), mip_linear)), max_mip);
    let linear = (flags & select(0x20u, 0x10u, sampler_lod <= 0.0)) != 0u;
    if !linear && texel_lane != 0u { return; }
    let extent = vec2<u32>(max(width >> mip, 1u), max(height >> mip, 1u));
    let pages = (extent - vec2<u32>(1u)) / page_size + vec2<u32>(1u);
    if any(pages > vec2<u32>(65536u)) { return; }
    let mode_u = flags & 3u;
    let mode_v = (flags >> 2u) & 3u;
    let tap_uv = prism_texture_footprint_uv(footprint, data.xy, directional_tap);
    if !(all(tap_uv >= vec2<f32>(-1.0e30)) && all(tap_uv <= vec2<f32>(1.0e30))) { return; }
    let uv = vec2<f32>(bounded_uv(tap_uv.x, mode_u), bounded_uv(tap_uv.y, mode_v));
    let base = vec2<i32>(floor(uv * vec2<f32>(extent) - vec2<f32>(select(0.0, 0.5, linear))));
    let tap = base + vec2<i32>(i32(texel_lane & 1u), i32(texel_lane >> 1u));
    let texel = vec2<u32>(address_texel(tap.x, extent.x, mode_u), address_texel(tap.y, extent.y, mode_v));
    if any(texel == vec2<u32>(0xffffffffu)) { return; }
    let page = texel / vec2<u32>(page_size);
    requests[output_index] = vec4<u32>(texture, mip, page.x, page.y);
}

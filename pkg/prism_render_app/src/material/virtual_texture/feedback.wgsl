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

struct Params {
    width: u32,
    height: u32,
    samples: u32,
    lanes: u32,
    output_offset: u32,
    slots: u32,
    row_phase: u32,
    padding: u32,
}
@group(0) @binding(0) var surface_id: texture_2d<u32>;
@group(0) @binding(1) var surface_data: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> headers: array<u32>;
@group(0) @binding(3) var<storage, read> rows: array<u32>;
@group(0) @binding(4) var<storage, read_write> requests: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read> parameters: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let slot = invocation.x;
    if slot >= params.slots { return; }
    let output_index = params.output_offset + slot;
    if output_index >= arrayLength(&requests) { return; }
    requests[output_index] = vec4<u32>(0xffffffffu, 0u, 0u, 0u);
    let sample_index = slot / params.lanes;
    let lane = slot % params.lanes;
    let pixels = params.width * params.height;
    // Center of each full-image stratum. Split the product to avoid u32
    // overflow even for a large target; samples and remainder are <= 4096.
    let pixel_index = sample_index * (pixels / params.samples)
        + (sample_index * (pixels % params.samples) + params.samples / 2u) / params.samples;
    let pixel = vec2<i32>(i32(pixel_index % params.width), i32(pixel_index / params.width));
    let material = textureLoad(surface_id, pixel, 0).x;
    if material >= arrayLength(&headers) / HEADER_WORDS { return; }
    let header = material * HEADER_WORDS;
    if headers[header + HEADER_ACTIVE] != 1u { return; }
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
    let relative = (params.row_phase % count + lane) % count;
    let row = (offset + relative) * ROW_WORDS;
    let texture = rows[row + ROW_ID];
    let width = rows[row + ROW_WIDTH];
    let height = rows[row + ROW_HEIGHT];
    let page_size = rows[row + ROW_PAGE_SIZE];
    if texture >= 0xfffffffeu || width == 0u || height == 0u || page_size == 0u { return; }
    let data = textureLoad(surface_data, pixel, 0);
    if !(all(data.xy >= vec2<f32>(-1.0e30)) && all(data.xy <= vec2<f32>(1.0e30)))
        || !(data.w >= 0.0 && data.w <= 1.0e30) { return; }
    let axis = max(width, height);
    let lod = floor(log2(max(data.w * f32(axis), 1.0)));
    let mip = min(u32(min(lod, 31.0)), u32(floor(log2(f32(axis)))));
    let extent = vec2<u32>(max(width >> mip, 1u), max(height >> mip, 1u));
    let pages = (extent - vec2<u32>(1u)) / page_size + vec2<u32>(1u);
    if any(pages > vec2<u32>(65536u)) { return; }
    // Same clamp/texel/page formula as material_vt_page_request, including UV=1.
    let texel = clamp(data.xy, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(extent);
    let page = min(vec2<u32>(floor(texel / f32(page_size))), pages - vec2<u32>(1u));
    requests[output_index] = vec4<u32>(texture, mip, page.x, page.y);
}

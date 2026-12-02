// Material virtual-texture page resolution and physical-atlas address math.
//
// The page-table binding is owned by this resolver module so lookup helpers can
// read the runtime array directly; passing storage pointers through helper
// calls is rejected by naga/Metal for runtime arrays. The consumer selects the
// production material group with MATERIAL_GROUP_2. The page-table entry ABI is
// the existing GpuPageTable contract:
//   word 0 = texture id
//   word 1 = (mip << 24) | (layer << 8)
//   word 2 = (page_x << 16) | page_y
//   word 3 = physical slot
// Entries are sorted by unsigned lexicographic order over words 0..2.
import prism_render_material::shaders::material::PrismMaterialTexture;
//
// AtlasGeometry defines slot -> array-layer/tile-origin and tile extent, but
// does not define a texel gutter or the uploaded tile's content footprint.
// Therefore gutter_px and page_size are explicit caller-provided configuration;
// this resolver assumes the atlas uploader places page_size content texels at
// [gutter_px, gutter_px + page_size] in each tile and has populated gutters.

const MATERIAL_VT_ENTRY_WORDS: u32 = 4u;
const MATERIAL_VT_MISS: u32 = 0xffffffffu;
const MATERIAL_VT_MAX_KEY_COORD: u32 = 65535u;
const MATERIAL_VT_MAX_KEY_LAYER: u32 = 65535u;
const MATERIAL_VT_NON_VIRTUAL_TEXTURE: u32 = 0xffffffffu;

// Material color rows store encoded sRGB RGB; alpha, normals and data remain
// linear. All filtering operates in linear light, with encoding only at the
// public texel boundary consumed by fold_material_texel.
fn material_texel_is_srgb(semantic: u32) -> bool {
    return semantic == 0u || semantic == 1u || semantic == 13u
        || semantic == 20u || semantic == 22u || semantic == 33u || semantic == 38u;
}

fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { return c / 12.92; }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_channel_to_linear(c.x), srgb_channel_to_linear(c.y), srgb_channel_to_linear(c.z));
}

fn linear_channel_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { return c * 12.92; }
    // Keep identity fallback/opaque-white endpoints exact.
    if c == 1.0 { return 1.0; }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn material_texel_to_linear(semantic: u32, texel: vec4<f32>) -> vec4<f32> {
    if !material_texel_is_srgb(semantic) { return texel; }
    return vec4<f32>(srgb_to_linear(texel.xyz), texel.w);
}

fn material_texel_from_linear(semantic: u32, texel: vec4<f32>) -> vec4<f32> {
    if !material_texel_is_srgb(semantic) { return texel; }
    return vec4<f32>(linear_channel_to_srgb(texel.x), linear_channel_to_srgb(texel.y),
        linear_channel_to_srgb(texel.z), texel.w);
}

// Stable material-VT config ABI. The production consumer binds this exact
// eight-word record as a 32-byte read-only storage record at group(1), binding(6). Binding(5)
// is the page-table word buffer, (7) the 2D-array atlas, (8) its filtering
// sampler, and (9) the bindless slot-generation table.
struct MaterialVirtualTextureConfig {
    enabled: u32,
    entry_count: u32,
    page_size: u32,
    tile_extent_px: u32,
    tiles_per_row: u32,
    atlas_layers: u32,
    gutter_px: u32,
    coarsest_mip: u32,
}

@if(MATERIAL_GROUP_2) {
    @group(2) @binding(5) var<storage, read> material_vt_page_table: array<u32>;
}
@if(!MATERIAL_GROUP_2) {
    @group(1) @binding(5) var<storage, read> material_vt_page_table: array<u32>;
}

// Request derived from a material row and the compute resolve's explicit LOD.
// Coordinates are in the virtual image's mip-space page grid.
struct MaterialVirtualTexturePageRequest {
    valid: bool,
    mip: u32,
    page_x: u32,
    page_y: u32,
    local_uv: vec2<f32>,
}

// `vt_enabled` means the input represented an enabled VT request;
// `hit` means an exact/coarser page was found and its address is usable.
// Disabled/non-VT and total-miss results both have hit=false, but are distinct
// through `vt_enabled`. `resolved_mip` and `slot` use MATERIAL_VT_MISS on failure.
struct MaterialVirtualTextureResolution {
    vt_enabled: bool,
    hit: bool,
    slot: u32,
    resolved_mip: u32,
    atlas_layer: u32,
    atlas_uv: vec2<f32>,
    page_local_uv: vec2<f32>,
}

fn material_vt_compare_words(
    e0: u32,
    e1: u32,
    e2: u32,
    t0: u32,
    t1: u32,
    t2: u32,
) -> i32 {
    if e0 < t0 { return -1; }
    if e0 > t0 { return 1; }
    if e1 < t1 { return -1; }
    if e1 > t1 { return 1; }
    if e2 < t2 { return -1; }
    if e2 > t2 { return 1; }
    return 0;
}

// Mirrors GpuPageTable::lookup and page_resolve.wgsl. `entry_count` is clipped
// to the actual runtime-array length so stale config cannot index past the
// supplied storage buffer.
fn material_vt_exact_slot(
    entry_count: u32,
    t0: u32,
    t1: u32,
    t2: u32,
) -> u32 {
    let available_entries = arrayLength(&material_vt_page_table) / MATERIAL_VT_ENTRY_WORDS;
    var lo = 0u;
    var hi = min(entry_count, available_entries);
    loop {
        if lo >= hi { break; }
        let mid = lo + (hi - lo) / 2u;
        let base = mid * MATERIAL_VT_ENTRY_WORDS;
        let order = material_vt_compare_words(
            material_vt_page_table[base],
            material_vt_page_table[base + 1u],
            material_vt_page_table[base + 2u],
            t0,
            t1,
            t2,
        );
        if order < 0 {
            lo = mid + 1u;
        } else if order > 0 {
            hi = mid;
        } else {
            return material_vt_page_table[base + 3u];
        }
    }
    return MATERIAL_VT_MISS;
}

fn material_vt_mip_extent(value: u32, mip: u32) -> u32 {
    if mip >= 32u { return 1u; }
    return max(value >> mip, 1u);
}

// Convert normalized material UV + analytic LOD into the exact page-table key
// requested at that mip. This is deliberately independent of texture/resource
// bindings so it can be shared by a caller with its own production layout.
fn material_vt_page_request(
    texture_id: u32,
    texture_width: u32,
    texture_height: u32,
    page_size: u32,
    uv: vec2<f32>,
    lod: f32,
) -> MaterialVirtualTexturePageRequest {
    var out: MaterialVirtualTexturePageRequest;
    out.valid = false;
    out.mip = 0u;
    out.page_x = 0u;
    out.page_y = 0u;
    out.local_uv = vec2<f32>(0.0);
    if texture_id == MATERIAL_VT_NON_VIRTUAL_TEXTURE
        || texture_width == 0u
        || texture_height == 0u
        || page_size == 0u
        || !(uv.x >= -1.0e30 && uv.x <= 1.0e30)
        || !(uv.y >= -1.0e30 && uv.y <= 1.0e30)
        || !(lod >= -1.0e30 && lod <= 1.0e30) {
        return out;
    }

    // Match VirtualTexture::page_at: minification beyond the complete source
    // pyramid addresses its real 1x1 tail, never a nonexistent higher mip.
    let max_mip = firstLeadingBit(max(texture_width, texture_height));
    let mip = min(u32(clamp(floor(lod), 0.0, 31.0)), max_mip);
    let mip_width = material_vt_mip_extent(texture_width, mip);
    let mip_height = material_vt_mip_extent(texture_height, mip);
    let pages_x = (mip_width - 1u) / page_size + 1u;
    let pages_y = (mip_height - 1u) / page_size + 1u;
    if pages_x == 0u || pages_y == 0u
        || pages_x - 1u > MATERIAL_VT_MAX_KEY_COORD
        || pages_y - 1u > MATERIAL_VT_MAX_KEY_COORD {
        return out;
    }

    let safe_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let texel = safe_uv * vec2<f32>(f32(mip_width), f32(mip_height));
    let page_position = texel / f32(page_size);
    let page_x = min(u32(floor(page_position.x)), pages_x - 1u);
    let page_y = min(u32(floor(page_position.y)), pages_y - 1u);
    // The final page can be partial. Preserve the real image boundary within
    // that tile instead of stretching it to page_size (including UV == 1).
    let local_uv = page_position - vec2<f32>(f32(page_x), f32(page_y));

    out.valid = true;
    out.mip = mip;
    out.page_x = page_x;
    out.page_y = page_y;
    out.local_uv = local_uv;
    return out;
}

// Map page-local [0,1] coordinates to the normalized full-atlas UV. Tile
// extent includes gutters; sampler filtering may use those populated gutters
// to cross a virtual-page seam without crossing into an unrelated atlas slot.
fn material_vt_atlas_uv(
    page_local_uv: vec2<f32>,
    slot: u32,
    tile_extent_px: u32,
    tiles_per_row: u32,
    page_size: u32,
    gutter_px: u32,
) -> vec2<f32> {
    let tiles = max(tiles_per_row, 1u);
    let tile = vec2<u32>(slot % tiles, (slot / tiles) % tiles);
    let atlas_extent = f32(tile_extent_px) * f32(tiles);
    let texel = vec2<f32>(tile) * f32(tile_extent_px)
        + vec2<f32>(f32(gutter_px))
        + clamp(page_local_uv, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(page_size);
    return texel / atlas_extent;
}

// Sample a resolved page from a physical 2D-array atlas. Resource handles are
// parameters rather than module bindings: the production caller must provide
// the matching page table/config/atlas/sampler in its own bind-group layout.
// Each physical tile contains one already-filtered virtual mip page, so the
// physical atlas is sampled at level zero.
fn material_vt_sample_resolved(
    atlas: texture_2d_array<f32>,
    atlas_sampler: sampler,
    resolution: MaterialVirtualTextureResolution,
) -> vec4<f32> {
    return textureSampleLevel(
        atlas,
        atlas_sampler,
        resolution.atlas_uv,
        i32(resolution.atlas_layer),
        0.0,
    );
}

fn material_vt_empty_resolution(vt_is_enabled: bool) -> MaterialVirtualTextureResolution {
    var out: MaterialVirtualTextureResolution;
    out.vt_enabled = vt_is_enabled;
    out.hit = false;
    out.slot = MATERIAL_VT_MISS;
    out.resolved_mip = MATERIAL_VT_MISS;
    out.atlas_layer = MATERIAL_VT_MISS;
    out.atlas_uv = vec2<f32>(0.0);
    out.page_local_uv = vec2<f32>(0.0);
    return out;
}

// Validate the geometry shared by source-backed atlas rows and page-table rows.
// Keep multiplication and subtraction bounded before atlas UV construction.
fn material_vt_geometry_is_valid(config: MaterialVirtualTextureConfig) -> bool {
    if config.page_size == 0u
        || config.tile_extent_px == 0u
        || config.tiles_per_row == 0u
        || config.atlas_layers == 0u
    {
        return false;
    }
    if config.tiles_per_row > 0xffffffffu / config.tiles_per_row
        || config.tile_extent_px > 0xffffffffu / config.tiles_per_row {
        return false;
    }
    if config.gutter_px > (config.tile_extent_px - 1u) / 2u {
        return false;
    }
    return config.page_size <= config.tile_extent_px - 2u * config.gutter_px;
}

fn material_vt_slot_is_valid(slot: u32, config: MaterialVirtualTextureConfig) -> bool {
    if config.tiles_per_row == 0u || config.atlas_layers == 0u {
        return false;
    }
    if config.tiles_per_row > 0xffffffffu / config.tiles_per_row {
        return false;
    }
    let slots_per_layer = config.tiles_per_row * config.tiles_per_row;
    if config.atlas_layers > 0xffffffffu / slots_per_layer {
        return false;
    }
    return slot < slots_per_layer * config.atlas_layers;
}

// Resolve a material page to an exact resident tile or the nearest available
// coarser covering tile. The page table is the production binding above; the
// original source geometry and UV remain explicit. NPOT mip sizes are not
// exactly half their parents: every candidate must reconstruct its own key and
// local UV, rather than shifting a fine page and scaling its local position.
// Non-VT and disabled requests return inactive;
// invalid config, key, atlas slot, or an exhausted fallback walk returns an
// enabled miss with hit=false.
fn material_vt_resolve(
    config: MaterialVirtualTextureConfig,
    texture_id: u32,
    texture_layer: u32,
    texture_width: u32,
    texture_height: u32,
    uv: vec2<f32>,
    lod: f32,
) -> MaterialVirtualTextureResolution {
    if config.enabled == 0u || texture_id == MATERIAL_VT_NON_VIRTUAL_TEXTURE {
        return material_vt_empty_resolution(false);
    }

    var miss = material_vt_empty_resolution(true);
    if texture_layer > MATERIAL_VT_MAX_KEY_LAYER
        || config.entry_count == 0u
        || !material_vt_geometry_is_valid(config)
    {
        return miss;
    }

    let first = material_vt_page_request(
        texture_id, texture_width, texture_height, config.page_size, uv, lod,
    );
    if !first.valid { return miss; }
    let per_layer = config.tiles_per_row * config.tiles_per_row;
    let max_mip = firstLeadingBit(max(texture_width, texture_height));
    let last_mip = min(max(config.coarsest_mip, first.mip), max_mip);
    var request = first;
    loop {
        let key1 = (request.mip << 24u) | (texture_layer << 8u);
        let key2 = (request.page_x << 16u) | request.page_y;
        let slot = material_vt_exact_slot(
            config.entry_count,
            texture_id,
            key1,
            key2,
        );
        if slot != MATERIAL_VT_MISS {
            if !material_vt_slot_is_valid(slot, config) {
                return miss;
            }
            let atlas_layer = slot / per_layer;
            var out: MaterialVirtualTextureResolution;
            out.vt_enabled = true;
            out.hit = true;
            out.slot = slot;
            out.resolved_mip = request.mip;
            out.atlas_layer = atlas_layer;
            out.page_local_uv = request.local_uv;
            out.atlas_uv = material_vt_atlas_uv(
                request.local_uv,
                slot,
                config.tile_extent_px,
                config.tiles_per_row,
                config.page_size,
                config.gutter_px,
            );
            return out;
        }
        if request.mip == last_mip { break; }
        request = material_vt_page_request(
            texture_id, texture_width, texture_height, config.page_size, uv, f32(request.mip + 1u),
        );
        if !request.valid { return miss; }
    }
    return miss;
}

// The policy travels in the same immutable row as texture generation and VT
// identity. This scalar-LOD entry is isotropic; directional footprints have a
// separate caller contract and cannot be recovered from an anisotropy cap.
struct MaterialVirtualTextureSample {
    valid: bool,
    value: vec4<f32>,
    resolved_mip: u32,
}

fn material_sampler_is_valid(row: PrismMaterialTexture) -> bool {
    let flags = row.sampler_flags;
    if (flags & ~511u) != 0u || ((flags >> 7u) & 3u) == 3u
        || (row.sampler_lod_min & 0x7f800000u) == 0x7f800000u
        || (row.sampler_lod_max & 0x7f800000u) == 0x7f800000u
        || row.sampler_anisotropy < 1u || row.sampler_anisotropy > 16u {
        return false;
    }
    let low = bitcast<f32>(row.sampler_lod_min);
    let high = bitcast<f32>(row.sampler_lod_max);
    return low >= 0.0 && high >= low
        && (row.sampler_anisotropy == 1u || (flags & 112u) == 112u);
}

fn material_sampler_border(flags: u32) -> vec4<f32> {
    let color = (flags >> 7u) & 3u;
    if color == 2u { return vec4<f32>(1.0); }
    if color == 1u { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    return vec4<f32>(0.0);
}

fn material_sampler_uv(value: f32, mode: u32) -> f32 {
    if mode == 0u { return clamp(value, 0.0, 1.0); }
    if mode == 1u { return fract(value); }
    if mode == 2u {
        let period = value - 2.0 * floor(value * 0.5);
        return 1.0 - abs(period - 1.0);
    }
    // Far border samples are pure border at every mip. Bounding coordinates
    // here avoids overflowing signed texel math for finite authored UVs.
    return clamp(value, -1.0, 2.0);
}

fn material_sampler_index(value: i32, size: i32, mode: u32) -> i32 {
    if mode == 0u { return clamp(value, 0, size - 1); }
    if mode == 3u {
        if value < 0 || value >= size { return -1; }
        return value;
    }
    if mode == 1u { return ((value % size) + size) % size; }
    let period = 2 * size;
    let mirrored = ((value % period) + period) % period;
    return select(period - mirrored - 1, mirrored, mirrored < size);
}

fn material_vt_record_resolution(
    config: MaterialVirtualTextureConfig,
    row: PrismMaterialTexture,
    uv: vec2<f32>,
    mip: u32,
) -> MaterialVirtualTextureResolution {
    if row.virtual_texture_id == 0xfffffffeu {
        var out = material_vt_empty_resolution(true);
        if row.virtual_texture_width > config.page_size
            || row.virtual_texture_height > config.page_size
            || !material_vt_slot_is_valid(row.index, config) { return out; }
        out.hit = true;
        out.slot = row.index;
        out.resolved_mip = 0u;
        out.atlas_layer = row.index / (config.tiles_per_row * config.tiles_per_row);
        out.page_local_uv = uv * vec2<f32>(f32(row.virtual_texture_width), f32(row.virtual_texture_height)) / f32(config.page_size);
        out.atlas_uv = material_vt_atlas_uv(out.page_local_uv, row.index, config.tile_extent_px,
            config.tiles_per_row, config.page_size, config.gutter_px);
        return out;
    }
    return material_vt_resolve(config, row.virtual_texture_id, 0u,
        row.virtual_texture_width, row.virtual_texture_height, uv, f32(mip));
}

fn material_vt_fetch_texel_linear(
    atlas: texture_2d_array<f32>,
    config: MaterialVirtualTextureConfig,
    row: PrismMaterialTexture,
    coordinate: vec2<i32>,
    extent: vec2<u32>,
    mip: u32,
) -> MaterialVirtualTextureSample {
    var out: MaterialVirtualTextureSample;
    let x = material_sampler_index(coordinate.x, i32(extent.x), row.sampler_flags & 3u);
    let y = material_sampler_index(coordinate.y, i32(extent.y), (row.sampler_flags >> 2u) & 3u);
    if x < 0 || y < 0 {
        out.valid = true;
        out.value = material_sampler_border(row.sampler_flags);
        out.resolved_mip = mip;
        return out;
    }
    let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(extent);
    let resolution = material_vt_record_resolution(config, row, uv, mip);
    if !resolution.hit { return out; }
    let physical_extent = textureDimensions(atlas);
    let address = vec2<i32>(floor(resolution.atlas_uv * vec2<f32>(physical_extent)));
    if any(address < vec2<i32>(0)) || any(address >= vec2<i32>(physical_extent))
        || resolution.atlas_layer >= textureNumLayers(atlas) { return out; }
    out.value = material_texel_to_linear(row.semantic, textureLoad(atlas, address, i32(resolution.atlas_layer), 0));
    out.valid = true;
    out.resolved_mip = resolution.resolved_mip;
    return out;
}

fn material_vt_sample_level_linear(
    atlas: texture_2d_array<f32>,
    atlas_sampler: sampler,
    config: MaterialVirtualTextureConfig,
    row: PrismMaterialTexture,
    uv: vec2<f32>,
    mip: u32,
    linear: bool,
) -> MaterialVirtualTextureSample {
    var out: MaterialVirtualTextureSample;
    let center = material_vt_record_resolution(config, row, uv, mip);
    if !center.hit { return out; }
    let extent = vec2<u32>(material_vt_mip_extent(row.virtual_texture_width, center.resolved_mip),
        material_vt_mip_extent(row.virtual_texture_height, center.resolved_mip));
    if !linear {
        return material_vt_fetch_texel_linear(atlas, config, row, vec2<i32>(floor(uv * vec2<f32>(extent))), extent, center.resolved_mip);
    }
    let position = uv * vec2<f32>(extent) - vec2<f32>(0.5);
    let low = vec2<i32>(floor(position));
    let high = low + vec2<i32>(1);
    // Hardware bilinear is exact for linear data inside one resident page.
    // The shared UNORM atlas cannot decode color rows before hardware mixing.
    // At page/source/wrap boundaries fetch and address individual texels;
    // gutters cannot encode another source's addressing policy or residency.
    if !material_texel_is_srgb(row.semantic)
        && all(low >= vec2<i32>(0)) && all(high < vec2<i32>(extent))
        && all(vec2<u32>(low) / config.page_size == vec2<u32>(high) / config.page_size) {
        out.value = material_vt_sample_resolved(atlas, atlas_sampler, center);
        out.valid = true;
        out.resolved_mip = center.resolved_mip;
        return out;
    }
    let a = material_vt_fetch_texel_linear(atlas, config, row, low, extent, center.resolved_mip);
    let b = material_vt_fetch_texel_linear(atlas, config, row, vec2<i32>(high.x, low.y), extent, center.resolved_mip);
    let c = material_vt_fetch_texel_linear(atlas, config, row, vec2<i32>(low.x, high.y), extent, center.resolved_mip);
    let d = material_vt_fetch_texel_linear(atlas, config, row, high, extent, center.resolved_mip);
    if !a.valid || !b.valid || !c.valid || !d.valid { return out; }
    let weight = fract(position);
    out.value = mix(mix(a.value, b.value, weight.x), mix(c.value, d.value, weight.x), weight.y);
    out.valid = true;
    out.resolved_mip = center.resolved_mip;
    return out;
}

fn material_vt_sample_texture_linear(
    atlas: texture_2d_array<f32>,
    atlas_sampler: sampler,
    config: MaterialVirtualTextureConfig,
    row: PrismMaterialTexture,
    original_uv: vec2<f32>,
    lod: f32,
) -> MaterialVirtualTextureSample {
    var out: MaterialVirtualTextureSample;
    if !material_sampler_is_valid(row) || config.enabled == 0u || !material_vt_geometry_is_valid(config)
        || row.virtual_texture_id == MATERIAL_VT_NON_VIRTUAL_TEXTURE
        || row.virtual_texture_width == 0u || row.virtual_texture_height == 0u
        || row.virtual_texture_width > 0x00ffffffu || row.virtual_texture_height > 0x00ffffffu
        || row.virtual_texture_page_size != config.page_size
        || any(textureDimensions(atlas) != vec2<u32>(config.tile_extent_px * config.tiles_per_row))
        || textureNumLayers(atlas) < config.atlas_layers
        || any(abs(original_uv) > vec2<f32>(1.0e30)) || !all(original_uv == original_uv)
        || (bitcast<u32>(lod) & 0x7f800000u) == 0x7f800000u { return out; }
    let uv = vec2<f32>(material_sampler_uv(original_uv.x, row.sampler_flags & 3u),
        material_sampler_uv(original_uv.y, (row.sampler_flags >> 2u) & 3u));
    let max_mip = select(firstLeadingBit(max(row.virtual_texture_width, row.virtual_texture_height)),
        0u, row.virtual_texture_id == 0xfffffffeu);
    let sampler_lod = clamp(lod, bitcast<f32>(row.sampler_lod_min), bitcast<f32>(row.sampler_lod_max));
    let clamped_lod = clamp(sampler_lod, 0.0, f32(max_mip));
    let linear = select((row.sampler_flags & 32u) != 0u, (row.sampler_flags & 16u) != 0u, sampler_lod <= 0.0);
    let mip_linear = (row.sampler_flags & 64u) != 0u;
    let first_mip = u32(select(floor(clamped_lod + 0.5), floor(clamped_lod), mip_linear));
    let first = material_vt_sample_level_linear(atlas, atlas_sampler, config, row, uv, first_mip, linear);
    if !first.valid { return out; }
    let fraction = fract(clamped_lod);
    if !mip_linear || fraction == 0.0 || first_mip >= max_mip || first.resolved_mip >= first_mip + 1u {
        return first;
    }
    let second = material_vt_sample_level_linear(atlas, atlas_sampler, config, row, uv, first_mip + 1u, linear);
    if !second.valid { return out; }
    out.value = mix(first.value, second.value, fraction);
    out.valid = true;
    out.resolved_mip = first.resolved_mip;
    return out;
}

// Preserve the encoded-texel contract for scalar callers; gradient callers use
// the linear entry to avoid encoding/decoding every directional tap.
fn material_vt_sample_texture(
    atlas: texture_2d_array<f32>,
    atlas_sampler: sampler,
    config: MaterialVirtualTextureConfig,
    row: PrismMaterialTexture,
    original_uv: vec2<f32>,
    lod: f32,
) -> MaterialVirtualTextureSample {
    var out = material_vt_sample_texture_linear(atlas, atlas_sampler, config, row, original_uv, lod);
    if out.valid { out.value = material_texel_from_linear(row.semantic, out.value); }
    return out;
}

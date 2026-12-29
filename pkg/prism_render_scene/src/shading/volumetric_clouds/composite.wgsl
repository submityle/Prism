// Consume the current solve's radiance/transmittance, never a synthetic cloud.
// A distinct output avoids sampling and storing scene_color in the same pass.
@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var cloud_output: texture_2d<f32>;
@group(0) @binding(2) var composite_output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cloud_scene_color_fold(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(composite_output);
    if (any(gid.xy >= size)) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let scene = textureLoad(scene_color, coord, 0);
    let cloud = textureLoad(cloud_output, coord, 0);
    textureStore(composite_output, coord, vec4<f32>(cloud.rgb + cloud.a * scene.rgb, scene.a));
}

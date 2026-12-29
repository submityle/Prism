struct Frame { extent: vec2<f32> }
struct Vertex { @location(0) position: vec2<f32>, @location(1) color: vec4<f32> }
struct Output { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> }
@group(0) @binding(0) var<uniform> frame: Frame;

@vertex
fn vs(input: Vertex) -> Output {
    var output: Output;
    let ndc = vec2<f32>(input.position.x / frame.extent.x * 2.0 - 1.0,
                        1.0 - input.position.y / frame.extent.y * 2.0);
    output.position = vec4<f32>(ndc, 0.0, 1.0);
    output.color = input.color;
    return output;
}

@fragment
fn fs(input: Output) -> @location(0) vec4<f32> { return input.color; }

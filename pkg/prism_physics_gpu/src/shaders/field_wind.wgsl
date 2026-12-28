// Batched M12 wind/flow-field sampling.
//
// One invocation evaluates one probe against the composed field: steady base,
// linear shear, discrete gusts, value-noise turbulence (same 4D integer hash
// lattice as the CPU twin), slipstream jets, downwash jets, and the ground
// effect plane. The arithmetic mirrors `prism_physics_core::aero::field`
// operation for operation so the host can compare against the CPU sampler
// within a stated tolerance.

struct Params {
    // probe_count, gust_count, slipstream_count, downwash_count
    counts: vec4<u32>,
    // time, turbulence cell size, turbulence temporal frequency, ground influence height
    scalars: vec4<f32>,
    // base velocity xyz, shear reference height
    base_velocity: vec4<f32>,
    // shear gradient xyz, unused
    shear: vec4<f32>,
    // turbulence amplitude xyz, unused
    turbulence: vec4<f32>,
    // seed, turbulence enabled, ground enabled, unused
    switches: vec4<u32>,
    // ground plane point xyz, unused
    ground_point: vec4<f32>,
    // ground plane normal xyz, unused
    ground_normal: vec4<f32>,
    // lift gain, drag gain, unused, unused
    ground_gains: vec4<f32>,
};

struct Gust {
    // center xyz, amplitude
    center: vec4<f32>,
    // direction xyz, radius
    direction: vec4<f32>,
    // start time, end time, ramp time, unused
    window: vec4<f32>,
    // frequency, phase, unused, unused
    oscillation: vec4<f32>,
};

struct Jet {
    // origin xyz, unused
    origin: vec4<f32>,
    // direction xyz, length
    axis: vec4<f32>,
    // radius, speed, edge exponent, unused
    shape: vec4<f32>,
};

struct Flow {
    // velocity xyz, unused
    velocity: vec4<f32>,
    // acceleration xyz, unused
    acceleration: vec4<f32>,
    // lift scale, drag scale, unused, unused
    ground: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gusts: array<Gust>;
@group(0) @binding(2) var<storage, read> slipstreams: array<Jet>;
@group(0) @binding(3) var<storage, read> downwash: array<Jet>;
@group(0) @binding(4) var<storage, read> probes: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> output: array<Flow>;

fn finite(value: f32) -> f32 {
    if (value == value && abs(value) <= 3.402823466e38) {
        return value;
    }
    return 0.0;
}

fn finite_vec3(value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(finite(value.x), finite(value.y), finite(value.z));
}

fn non_negative(value: f32) -> f32 {
    return max(finite(value), 0.0);
}

fn unit(value: f32) -> f32 {
    return clamp(finite(value), 0.0, 1.0);
}

fn smooth01(value: f32) -> f32 {
    let clamped = unit(value);
    return clamped * clamped * (3.0 - 2.0 * clamped);
}

fn normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let v = finite_vec3(value);
    let scale = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if (scale > 1.0e-6) {
        let scaled = v / scale;
        return scaled / length(scaled);
    }
    return fallback;
}

fn hash4(x: u32, y: u32, z: u32, t: u32, seed: u32) -> f32 {
    var value = seed ^ (x * 0x9E3779B9u) ^ (y * 0x85EBCA77u) ^ (z * 0xC2B2AE3Du) ^ (t * 0x27D4EB2Fu);
    value = value ^ (value >> 16u);
    value = value * 0x7FEB352Du;
    value = value ^ (value >> 15u);
    value = value * 0x846CA68Bu;
    value = value ^ (value >> 16u);
    return (f32(value) / 4294967295.0) * 2.0 - 1.0;
}

fn fade(value: f32) -> f32 {
    return value * value * (3.0 - 2.0 * value);
}

// The CPU twin reduces the lattice index modulo 2^32 before casting; for the
// authored bounds this device never sees coordinates that large, so a plain
// truncating cast is equivalent and stays deterministic.
fn base_index(value_in: f32) -> u32 {
    return bitcast<u32>(i32(floor(finite(value_in))));
}

fn cell_frac(value_in: f32) -> f32 {
    let value = finite(value_in);
    return fade(value - floor(value));
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn value_noise(position: vec3<f32>, time: f32, seed: u32) -> f32 {
    let bx = base_index(position.x);
    let by = base_index(position.y);
    let bz = base_index(position.z);
    let bt = base_index(time);
    let tx = cell_frac(position.x);
    let ty = cell_frac(position.y);
    let tz = cell_frac(position.z);
    let tt = cell_frac(time);
    var values: array<f32, 16>;
    var index = 0u;
    for (var dt = 0u; dt < 2u; dt = dt + 1u) {
        for (var dz = 0u; dz < 2u; dz = dz + 1u) {
            for (var dy = 0u; dy < 2u; dy = dy + 1u) {
                for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                    values[index] = hash4(bx + dx, by + dy, bz + dz, bt + dt, seed);
                    index = index + 1u;
                }
            }
        }
    }
    var temporal: array<f32, 8>;
    for (var i = 0u; i < 8u; i = i + 1u) {
        temporal[i] = lerp(values[i], values[i + 8u], tt);
    }
    var z_values: array<f32, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        z_values[i] = lerp(temporal[i * 2u], temporal[i * 2u + 1u], tx);
    }
    let y0 = lerp(z_values[0], z_values[1], ty);
    let y1 = lerp(z_values[2], z_values[3], ty);
    return lerp(y0, y1, tz);
}

struct TurbulenceSample {
    velocity: vec3<f32>,
    acceleration: vec3<f32>,
}

fn turbulence_sample(position: vec3<f32>) -> TurbulenceSample {
    let amplitude = finite_vec3(params.turbulence.xyz);
    if (all(amplitude == vec3<f32>(0.0, 0.0, 0.0))) {
        return TurbulenceSample(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let cell = max(non_negative(params.scalars.y), 1.0e-3);
    let frequency = finite(params.scalars.z);
    let t = finite(finite(params.scalars.x) * frequency);
    let scaled = finite_vec3(position) / cell;
    let seed = params.switches.x;
    let sx = seed ^ 0x11A23B45u;
    let sy = seed ^ 0x93D72F19u;
    let sz = seed ^ 0xD1B54A67u;
    let dt = 1.0e-3;
    let velocity = vec3<f32>(
        value_noise(scaled, t, sx),
        value_noise(scaled, t, sy),
        value_noise(scaled, t, sz),
    ) * amplitude;
    let before = vec3<f32>(
        value_noise(scaled, t - frequency * dt, sx),
        value_noise(scaled, t - frequency * dt, sy),
        value_noise(scaled, t - frequency * dt, sz),
    ) * amplitude;
    let after = vec3<f32>(
        value_noise(scaled, t + frequency * dt, sx),
        value_noise(scaled, t + frequency * dt, sy),
        value_noise(scaled, t + frequency * dt, sz),
    ) * amplitude;
    return TurbulenceSample(velocity, (after - before) / (2.0 * dt));
}

struct GustSample {
    velocity: vec3<f32>,
    acceleration: vec3<f32>,
}

fn gust_sample(position: vec3<f32>, gust: Gust) -> GustSample {
    let direction = normalize_or(gust.direction.xyz, vec3<f32>(0.0));
    let amplitude = finite(gust.center.w);
    let radius = non_negative(gust.direction.w);
    let radial_distance = length(finite_vec3(position) - finite_vec3(gust.center.xyz));
    var spatial = 0.0;
    if (radius > 1.0e-6) {
        spatial = smooth01((radius - radial_distance) / radius);
    } else if (radial_distance <= 1.0e-6) {
        spatial = 1.0;
    }
    if (spatial == 0.0 || all(direction == vec3<f32>(0.0))) {
        return GustSample(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let time = finite(params.scalars.x);
    let start = finite(gust.window.x);
    let end = gust.window.y;
    if (time < start || time > end) {
        return GustSample(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let ramp = non_negative(gust.window.z);
    let rise_t = (time - start) / ramp;
    let fall_t = (end - time) / ramp;
    var rise = 1.0;
    var fall = 1.0;
    if (ramp > 1.0e-6) {
        rise = smooth01(rise_t);
        if (end < 3.402823466e38) {
            fall = smooth01(fall_t);
        }
    }
    let envelope = rise * fall;
    var rise_rate = 0.0;
    var fall_rate = 0.0;
    if (ramp > 1.0e-6) {
        if (rise_t > 0.0 && rise_t < 1.0) {
            rise_rate = 6.0 * rise_t * (1.0 - rise_t) / ramp;
        }
        if (fall_t > 0.0 && fall_t < 1.0) {
            fall_rate = 6.0 * fall_t * (1.0 - fall_t) / ramp;
        }
    }
    let envelope_rate = rise_rate * fall - rise * fall_rate;
    let omega = finite(gust.oscillation.x) * 6.283185307179586;
    let phase = omega * time + finite(gust.oscillation.y);
    var oscillation = 1.0;
    var oscillation_rate = 0.0;
    if (abs(omega) > 0.0) {
        oscillation = sin(phase);
        oscillation_rate = omega * cos(phase);
    }
    let value = amplitude * spatial * envelope * oscillation;
    let acceleration = direction * (amplitude * spatial * (envelope_rate * oscillation + envelope * oscillation_rate));
    return GustSample(direction * value, acceleration);
}

fn jet_velocity(position: vec3<f32>, jet: Jet) -> vec3<f32> {
    let direction = normalize_or(jet.axis.xyz, vec3<f32>(0.0));
    let radius = non_negative(jet.shape.x);
    let jet_length = non_negative(jet.axis.w);
    if (all(direction == vec3<f32>(0.0)) || radius <= 1.0e-6 || jet_length <= 1.0e-6) {
        return vec3<f32>(0.0);
    }
    let offset = finite_vec3(position) - finite_vec3(jet.origin.xyz);
    let axial = dot(offset, direction);
    if (axial < 0.0 || axial > jet_length) {
        return vec3<f32>(0.0);
    }
    let radial = length(offset - direction * axial);
    if (radial >= radius) {
        return vec3<f32>(0.0);
    }
    let axial_falloff = 1.0 - axial / jet_length;
    let radial_falloff = 1.0 - radial / radius;
    let exponent = max(non_negative(jet.shape.z), 1.0e-3);
    return direction * finite(jet.shape.y) * axial_falloff * pow(radial_falloff, exponent);
}

fn ground_scale(position: vec3<f32>) -> vec2<f32> {
    let normal = normalize_or(params.ground_normal.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let influence = non_negative(params.scalars.w);
    if (influence <= 1.0e-6) {
        return vec2<f32>(1.0, 1.0);
    }
    let height = dot(finite_vec3(position) - finite_vec3(params.ground_point.xyz), normal);
    var proximity = 1.0;
    if (height > 0.0) {
        proximity = 1.0 - height / influence;
    }
    let weight = smooth01(proximity);
    let lift = 1.0 + non_negative(params.ground_gains.x) * weight;
    let drag = max(1.0 + max(finite(params.ground_gains.y), -1.0) * weight, 0.0);
    return vec2<f32>(lift, drag);
}

@compute @workgroup_size(64)
fn sample_wind(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.counts.x) {
        return;
    }
    let position = probes[index].xyz;
    var velocity = finite_vec3(params.base_velocity.xyz);
    var acceleration = vec3<f32>(0.0);

    // Steady linear shear: velocity only, no material acceleration.
    let shear = finite_vec3(params.shear.xyz) * (position.y - finite(params.base_velocity.w));
    velocity = velocity + shear;

    for (var i = 0u; i < params.counts.y; i = i + 1u) {
        let gust = gust_sample(position, gusts[i]);
        velocity = velocity + gust.velocity;
        acceleration = acceleration + gust.acceleration;
    }

    if (params.switches.y != 0u) {
        let turbulence = turbulence_sample(position);
        velocity = velocity + turbulence.velocity;
        acceleration = acceleration + turbulence.acceleration;
    }

    for (var i = 0u; i < params.counts.z; i = i + 1u) {
        velocity = velocity + jet_velocity(position, slipstreams[i]);
    }
    for (var i = 0u; i < params.counts.w; i = i + 1u) {
        velocity = velocity + jet_velocity(position, downwash[i]);
    }

    var ground = vec2<f32>(1.0, 1.0);
    if (params.switches.z != 0u) {
        ground = ground_scale(position);
    }

    var flow: Flow;
    flow.velocity = vec4<f32>(finite_vec3(velocity), 0.0);
    flow.acceleration = vec4<f32>(finite_vec3(acceleration), 0.0);
    flow.ground = vec4<f32>(ground.x, ground.y, 0.0, 0.0);
    output[index] = flow;
}

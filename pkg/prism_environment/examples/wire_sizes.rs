//! Prints the actual wire sizes and the measured bandwidth per scenario.
//!
//! Run with: `cargo run --release -p prism_environment --example wire_sizes`

#[expect(
    clippy::print_stdout,
    reason = "an example exists to print measurements"
)]
fn main() {
    use prism_environment::command::Command;
    use prism_environment::driver::Driver;
    use prism_environment::wire::{
        encode_judgment_key, encode_view_delta, encode_view_key, JudgmentSample, ViewSample,
        DELTA_MAX_BYTES, JUDGMENT_KEY_MAX_BYTES, VIEW_KEY_MAX_BYTES,
    };

    let mut d = Driver::new(0xA11CE);
    d.apply(Command::blend_to(2, 30_000, 1).expect("rain"))
        .expect("apply");
    let mut bundle = None;
    for _ in 0..600 {
        if let Some(b) = d.tick() {
            bundle = Some(b);
        }
    }
    let bundle = bundle.expect("frame");
    let view = ViewSample::from_frame(&bundle);
    let mut key = [0u8; VIEW_KEY_MAX_BYTES];
    let key_len = encode_view_key(&view, &mut key).expect("key");
    let mut delta = [0u8; DELTA_MAX_BYTES];
    let static_len = encode_view_delta(&view, &view, &mut delta).expect("delta");

    let judgment = JudgmentSample::from_state(d.state());
    let mut jbuf = [0u8; JUDGMENT_KEY_MAX_BYTES];
    let jlen = encode_judgment_key(&judgment, &mut jbuf).expect("judgment");

    println!("view keyframe      : {key_len} B");
    println!("view static delta  : {static_len} B");
    println!("judgment keyframe  : {jlen} B");

    // Every scenario, published at the driver's 10 Hz cadence, 10 000 ticks.
    let mut scenarios = Vec::new();
    for (name, build) in [
        ("clear", 0u8),
        ("rain→clear", 1),
        ("storm", 2),
        ("cold snap", 3),
        ("16× day", 4),
    ] {
        let mut d = Driver::new(0x5EED);
        match build {
            1 => {
                d.apply(Command::blend_to(2, 30_000, 1).expect("rain"))
                    .expect("apply");
            }
            2 => {
                d.apply(Command::blend_to(3, 20_000, 1).expect("storm"))
                    .expect("apply");
            }
            3 => {
                d.apply(Command::SetWeather {
                    coverage: 50_000,
                    precip: 30_000,
                })
                .expect("weather");
            }
            4 => {
                d.apply(Command::SetTimeOfDay {
                    day: 0,
                    tod_ms: 21_600_000,
                    scale_q8: 4096,
                })
                .expect("tod");
            }
            _ => {}
        }
        let mut prev: Option<ViewSample> = None;
        let mut total = 0usize;
        let mut worst = 0usize;
        let mut frames = 0usize;
        let mut buf = [0u8; DELTA_MAX_BYTES];
        for _ in 0..10_000 {
            let Some(b) = d.tick() else { continue };
            frames += 1;
            let cur = ViewSample::from_frame(&b);
            let n = match &prev {
                None => encode_view_key(&cur, &mut key).expect("key"),
                Some(p) => encode_view_delta(p, &cur, &mut buf).expect("delta"),
            };
            total += n;
            worst = worst.max(n);
            prev = Some(cur);
        }
        let seconds = 10_000.0 / 20.0;
        scenarios.push((
            name,
            frames,
            total as f64 / seconds,
            total as f64 / frames as f64,
            worst,
        ));
    }
    println!();
    println!("scenario      frames   avg B/s   avg B/frame   worst frame");
    for (name, frames, bps, bpf, worst) in scenarios {
        println!("{name:<12}  {frames:>6}   {bps:>7.1}   {bpf:>10.2}   {worst:>10} B");
    }
}

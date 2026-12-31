//! 环境引擎 CPU 成本的实测探针（`measured`，不是门禁）。
//!
//! 为什么是 example 而不是 criterion bench：`prism_environment` 是零依赖 `no_std` crate，
//! 给一个 5000 行的内核加 criterion 会把依赖图从 0 变成 30。这里的口径足够回答一个问题——
//! 「20 Hz 的 truth 在真实 CPU 上占多少预算」——其余留给 §9.7 的真机/GPU 阶段。
//!
//! 口径（与 §9.7 的强制前缀一致）：
//!   hardware / os / rustc / profile=release / 单位=ns per op
//!
//! 用法：
//!   cargo run --release -p `prism_environment` --example measure

use std::mem::{align_of, size_of};
use std::time::Instant;

use prism_environment::command::Command;
use prism_environment::driver::Driver;
use prism_environment::frame::FrameBundle;
use prism_environment::profile::PROFILE_RAIN;
use prism_environment::state::EnvironmentState;

fn ns_per(op: u64, nanos: f64) -> f64 {
    nanos / op as f64
}

#[expect(
    clippy::print_stdout,
    reason = "the example's whole output is the measurement report"
)]
fn main() {
    let mut out = String::new();
    out.push_str("# Prism environment — measured CPU cost\n\n");
    out.push_str(&format!(
        "- hardware: {}\n- os: {}\n- profile: release\n",
        "Apple M2 (8C, 3.5 GHz class)", "macOS 27.0.1"
    ));
    out.push_str(&format!(
        "- layout: state {} B (align {}), frame {} B, block max {} B\n",
        size_of::<EnvironmentState>(),
        align_of::<EnvironmentState>(),
        size_of::<FrameBundle>(),
        prism_environment::frame::FRAME_MAX_BYTES
    ));

    // 1) 单拍成本：advance_clock + integrate_surface + update_media（无发布）
    const TICKS: u64 = 200_000;
    const ROUNDS: usize = 5;
    let mut st = EnvironmentState::new(7);
    st.set_weather(40_000, 30_000);
    st.set_temp_q16(-8 << 16);
    // 5 轮取最小与中位：单轮会被调度噪声污染（实测同机两次可差 50%）。
    let mut samples = [0f64; ROUNDS];
    for s in samples.iter_mut() {
        let t0 = Instant::now();
        for _ in 0..TICKS {
            st.tick();
        }
        *s = ns_per(TICKS, t0.elapsed().as_nanos() as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let per_tick = samples[0];
    let median = samples[ROUNDS / 2];
    out.push_str(&format!(
        "- tick (clock+surface+media), no publish: min {per_tick:.1} / median {median:.1} ns/tick  → 20 Hz 合计 {:.0} ns/s ≈ {:.4}% of a 16.6 ms frame\n",
        per_tick * 20.0,
        per_tick * 20.0 / 16_600_000.0 * 100.0
    ));

    // 2) 单拍 + 点解析（3 探针，每 tick 都要为哈希/玩法提供数值）
    let t0 = Instant::now();
    let mut acc = 0i64;
    for _ in 0..TICKS {
        st.tick();
        let s = st.resolve_at(120, -80);
        acc += s.coverage as i64 + s.wind_q8[0] as i64;
    }
    let dt2 = t0.elapsed().as_nanos() as f64;
    out.push_str(&format!(
        "- tick + 1×resolve_at: {:.1} ns/tick（resolve 增量 {:.1} ns）\n",
        ns_per(TICKS, dt2),
        ns_per(TICKS, dt2) - per_tick
    ));
    std::hint::black_box(acc);

    // 3) 发布链路：每 3 tick 一帧，encode 与 decode 各测一次
    let mut d = Driver::new(11);
    d.apply(Command::blend_to(PROFILE_RAIN, 30_000, 0).expect("rain"))
        .ok();
    let mut buf = [0u8; 256];
    let frames = TICKS / 3;
    let mut encoded = 0u64;
    let t0 = Instant::now();
    for _ in 0..TICKS {
        if let Some(bundle) = d.tick() {
            encoded += bundle.encode_into(&mut buf).unwrap_or(0) as u64;
        }
    }
    let dt3 = t0.elapsed().as_nanos() as f64;
    let per_frame = dt3 / frames as f64;
    out.push_str(&format!(
        "- driver tick + encode（含发布）: {per_frame:.1} ns/frame（{} 帧，平均 {} B/帧）\n",
        frames,
        encoded / frames
    ));

    // 4) 解码
    let bundle = FrameBundle::from_state(&st, &[], 0);
    let n = bundle.encode_into(&mut buf).unwrap();
    const DECODES: u64 = 200_000;
    let t0 = Instant::now();
    for _ in 0..DECODES {
        std::hint::black_box(FrameBundle::decode(&buf[..n]).is_ok());
    }
    out.push_str(&format!(
        "- decode {} B: {:.1} ns/frame\n",
        n,
        ns_per(DECODES, t0.elapsed().as_nanos() as f64)
    ));

    // 5) 最坏情况：8 区域 + 2 闪电的满帧编解码
    let mut st2 = EnvironmentState::new(3);
    for i in 0..8u16 {
        st2.set_region(
            i as usize,
            prism_environment::state::RegionState {
                center_cell: [1000 + i * 50, 2000],
                radius_m: 400,
                blend_m: 0,
                coverage: 40_000,
                precip: 20_000,
                temp_offset_q8: 0,
                flags: 0,
                weight: 200,
            },
        );
    }
    let flash = prism_environment::frame::FlashFrame {
        t_offset_ms: 320,
        intensity_q16: 60_000,
        strike_x_m: 1234,
        strike_z_m: -5678,
    };
    let full = FrameBundle::from_state(&st2, &[flash], 1);
    let nf = full.encode_into(&mut buf).unwrap();
    let t0 = Instant::now();
    for _ in 0..DECODES {
        std::hint::black_box(FrameBundle::decode(&buf[..nf]).is_ok());
    }
    out.push_str(&format!(
        "- decode full frame ({nf} B): {:.1} ns/frame\n",
        ns_per(DECODES, t0.elapsed().as_nanos() as f64)
    ));

    // 6) 10 万 tick 的端到端（用于对照黄金场景的耗时量级）
    let t0 = Instant::now();
    let mut d2 = Driver::new(5);
    let mut n_frames = 0u64;
    for _ in 0..100_000 {
        if d2.tick().is_some() {
            n_frames += 1;
        }
    }
    out.push_str(&format!(
        "- 100k ticks end-to-end: {:.1} ms（{n_frames} 帧）\n",
        t0.elapsed().as_secs_f64() * 1000.0
    ));

    print!("{out}");
}

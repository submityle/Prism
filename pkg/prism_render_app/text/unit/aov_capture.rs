//! Production capture tests: target lifetime, the frame-path switch, and export.
//!
//! These are the device-level gates for the *production* helper
//! [`AovCapture::composite_pass`], not for the shader. They reuse the fixture the
//! channel acceptance tests build, so the pass under test is prepared exactly the
//! way a frame prepares it, and they then drive the capture the way a frame
//! drives it: begin the frame, composite, submit, read back, export.
//!
//! Without a hardware adapter the tests print a SKIP and return, matching the
//! sibling reflection and AOV acceptance tests.

use crate::aov::export::{AovCapture, AovStatus};
use crate::aov::gpu::aov_gpu_tests::{
    aov_fixture, composite_commands_for, AovFixture, CAMERA, HEIGHT, SUM_TOLERANCE, WIDTH,
};
use crate::aov::{AovChannel, AovSet};
use crate::target::RenderTarget;
use prism_render_driver::{CommandEncoder, Extent3d, RenderDevice, RenderQueue};
use prism_render_material::GpuSurfaceParameters;

/// A unique scratch directory so parallel test binaries cannot collide.
fn scratch(label: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    std::env::temp_dir().join(format!("prism-aov-{label}-{nonce}"))
}

/// Waits for the capture's readback and returns the file it wrote.
fn drive_capture(fixture: &AovFixture, capture: &mut AovCapture) -> std::path::PathBuf {
    let queue = fixture.runtime.queue();
    for _ in 0..64 {
        assert!(queue.wait_idle(), "the capture submission must retire");
        if let Some(path) = capture.poll() {
            return path.to_path_buf();
        }
    }
    panic!(
        "the capture never completed: status {:?}, skip {:?}",
        capture.status(),
        capture.last_skip()
    );
}

/// The fixture the channel gates use, with a half-grey environment so the
/// reflection plane is populated and the sum gate is meaningful.
fn capture_fixture(visibility: f32) -> Option<AovFixture> {
    let fixture = aov_fixture(
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            specular_roughness: 0.4,
            ..GpuSurfaceParameters::default()
        },
        0.4,
        visibility,
        Some(crate::aov::gpu::aov_gpu_tests::bake_environment(|_| {
            [0.5, 0.5, 0.5]
        })),
    );
    fixture
}

#[test]
fn a_capture_path_is_prepared_at_construction() {
    let root = scratch("capture-path");
    let output = root.join("nested").join("frame.aov.exr");
    let capture = AovCapture::new(&output).expect("capture state");
    assert!(root.join("nested").is_dir());
    assert_eq!(capture.output(), output.as_path());
    assert_eq!(capture.captures(), 0);
    assert!(!capture.is_pending());
    assert_eq!(capture.status(), &AovStatus::Idle);
    let _ = std::fs::remove_dir_all(&root);
}

/// One real composite frame, captured through the production helper and written
/// to an EXR file that re-reads to the planes the shader produced.
#[test]
fn physical_gpu_capture_exports_the_planes_the_composite_produced() {
    let Some(fixture) = capture_fixture(1.0) else {
        return;
    };
    let root = scratch("capture-export");
    let output = root.join("frame.aov.exr");
    let mut capture = AovCapture::new(&output).expect("capture state");

    // Exactly what `execute_frame` does for one frame.
    capture.begin_frame();
    let pass = AovCapture::composite_pass(
        &fixture.lighting,
        &fixture.plan,
        &fixture.target,
        &fixture.runtime,
        CAMERA,
        fixture.buffers,
        None,
        Some(&mut capture),
    )
    .expect("the capture composite pass must prepare");
    assert_ne!(
        pass.composite_pipeline, fixture.plain.composite_pipeline,
        "a capturing frame must dispatch the AOV composite pipeline"
    );
    let combined = fixture.dispatch_combined(pass);
    capture.after_submit(fixture.runtime.device(), fixture.runtime.queue());
    let written = drive_capture(&fixture, &mut capture);

    assert_eq!(
        written, output,
        "the capture must write its configured path"
    );
    assert_eq!(capture.captures(), 1);
    match capture.status() {
        AovStatus::Written { path, .. } => assert_eq!(path, &output),
        other => panic!("the capture must report a written file, got {other:?}"),
    }
    assert!(written.is_file(), "the EXR file must exist on disk");

    let exported = AovSet::read_exr(&written).expect("the exported file must read back");
    assert_eq!((exported.width(), exported.height()), (WIDTH, HEIGHT));

    // Ground truth: composite the same frame again, this time against the
    // fixture's own stack. The composite is deterministic, so the planes of the
    // two dispatches are the same texels, and the exported file must carry them
    // unchanged.
    let (second_combined, reference) = fixture.capture_channels();
    let mut compared = 0_usize;
    for channel in AovChannel::ALL {
        let components = if channel.is_scalar() { 3 } else { 4 };
        for (index, (file, device)) in exported
            .layer(channel)
            .iter()
            .zip(reference.layer(channel))
            .enumerate()
        {
            assert_eq!(
                &file[..components],
                &device[..components],
                "channel {} texel {index} must survive capture and export",
                channel.name()
            );
            compared += components;
        }
    }
    eprintln!("AOV capture gate: {compared} exported samples match the device planes");

    // The exported channels must still reconstruct the combined frame.
    let mut max_deviation = 0.0_f32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut sum = [0.0_f32; 3];
            for channel in AovChannel::RADIANCE {
                let value = exported.layer(channel)[(y * WIDTH + x) as usize];
                for (component, value) in value.iter().take(3).enumerate() {
                    assert!(
                        value.is_finite(),
                        "channel {} at ({x},{y}) is not finite: {value}",
                        channel.name()
                    );
                    sum[component] += value;
                }
            }
            let combined_pixel = second_combined[(y * WIDTH + x) as usize];
            for component in 0..3 {
                let deviation = (sum[component] - combined_pixel[component]).abs();
                max_deviation = max_deviation.max(deviation);
                assert!(
                    deviation <= SUM_TOLERANCE + 1e-2 * combined_pixel[component].abs(),
                    "exported planes at ({x},{y}) component {component}: {} != combined {}",
                    sum[component],
                    combined_pixel[component]
                );
            }
        }
    }
    eprintln!("AOV capture sum gate: max deviation {max_deviation:e} against the same frame");
    assert!(
        combined.iter().take(4).any(|sample| *sample != [0.0; 4]),
        "the captured frame must not be empty"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// A frame whose extent changes must capture through a rebuilt stack rather than
/// reusing the previous one.
#[test]
fn physical_gpu_capture_rebuilds_the_stack_on_resize() {
    let Some(fixture) = capture_fixture(1.0) else {
        return;
    };
    let root = scratch("capture-resize");
    let output = root.join("frame.aov.exr");
    let mut capture = AovCapture::new(&output).expect("capture state");

    let capture_at = |capture: &mut AovCapture,
                      target: &RenderTarget,
                      width: u32,
                      height: u32|
     -> std::path::PathBuf {
        capture.begin_frame();
        let pass = AovCapture::composite_pass(
            &fixture.lighting,
            &fixture.plan,
            target,
            &fixture.runtime,
            CAMERA,
            fixture.buffers,
            None,
            Some(capture),
        )
        .expect("the capture composite pass must prepare");
        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands_for(pass, width, height));
        fixture.runtime.queue().submit(&[encoder.finish()]);
        capture.after_submit(fixture.runtime.device(), fixture.runtime.queue());
        drive_capture(&fixture, capture)
    };

    let first = capture_at(&mut capture, &fixture.target, WIDTH, HEIGHT);
    let first_set = AovSet::read_exr(&first).expect("the first capture reads back");
    assert_eq!((first_set.width(), first_set.height()), (WIDTH, HEIGHT));

    // 32x16 keeps the row count valid for the seven row bands while changing
    // both the row stride and the plane size.
    let wide = Extent3d::new_2d(WIDTH * 2, HEIGHT);
    let wide_target = RenderTarget::new(fixture.runtime.device(), wide);
    let second = capture_at(&mut capture, &wide_target, WIDTH * 2, HEIGHT);
    let second_set = AovSet::read_exr(&second).expect("the second capture reads back");
    assert_eq!(
        (second_set.width(), second_set.height()),
        (WIDTH * 2, HEIGHT),
        "the resized capture must export the new extent"
    );
    assert_eq!(
        capture.captures(),
        2,
        "both captures must have been written"
    );
    assert!(
        !matches!(capture.status(), AovStatus::Unavailable { .. }),
        "a resize must not degrade capture: {:?}",
        capture.status()
    );

    // The wider frame authored no pixels, so its radiance planes must be cleared
    // rather than carry the previous extent's texels. Shadow visibility is the
    // documented exception: a pixel with no shadowing directional light resolves
    // to fully visible, which is 1.0 and not "cleared".
    for channel in AovChannel::RADIANCE {
        assert!(
            second_set
                .layer(channel)
                .iter()
                .all(|sample| sample.iter().all(|value| *value == 0.0)),
            "channel {} must be cleared after the stack was rebuilt",
            channel.name()
        );
    }
    // Every plane of the rebuilt stack is the new extent's, so the exported
    // texel count changed with it and no channel may be NaN. (The values are
    // not required to be zero: the fresh target still evaluates the fixture's
    // lights, so the planes legitimately carry that frame's radiance.)
    for channel in AovChannel::ALL {
        let layer = second_set.layer(channel);
        assert_eq!(layer.len(), (WIDTH * 2 * HEIGHT) as usize);
        assert!(
            layer
                .iter()
                .flat_map(|sample| sample.iter())
                .all(|value| value.is_finite()),
            "channel {} must be finite after the stack was rebuilt",
            channel.name()
        );
    }
    for sample in second_set.layer(AovChannel::ShadowVisibility) {
        assert!(
            (0.0..=1.0).contains(&sample[0]),
            "shadow visibility {} must stay inside the unit range",
            sample[0]
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// With capture disabled, the production helper must hand back exactly the pass
/// the historical `target_pass` call produced, and the frame must render bit for
/// bit the same.
#[test]
fn physical_gpu_switch_off_binds_and_renders_the_historical_pass() {
    let Some(fixture) = capture_fixture(1.0) else {
        return;
    };

    let off = AovCapture::composite_pass(
        &fixture.lighting,
        &fixture.plan,
        &fixture.target,
        &fixture.runtime,
        CAMERA,
        fixture.buffers,
        None,
        None,
    )
    .expect("the switched-off pass must prepare");
    assert_eq!(
        off.composite_pipeline, fixture.plain.composite_pipeline,
        "switched off, the helper must return the historical composite pipeline"
    );
    assert_eq!(
        off.composite_target_bind_group, fixture.plain.composite_target_bind_group,
        "switched off, the helper must bind the historical target group"
    );
    assert_eq!(
        off.composite_material_bind_group, fixture.plain.composite_material_bind_group,
        "switched off, the helper must bind the historical material group"
    );

    // And the pixels agree: one dispatch through the helper with capture off,
    // one through `target_pass` directly, compared bit for bit.
    let through_helper = fixture.dispatch_combined(off);
    let through_history = fixture.dispatch_combined(fixture.plain);
    let mut compared = 0_usize;
    for (index, (left, right)) in through_helper
        .iter()
        .zip(through_history.iter())
        .enumerate()
    {
        for component in 0..4 {
            assert_eq!(
                left[component].to_bits(),
                right[component].to_bits(),
                "pixel {index} component {component} moved when capture is off: \
                 {left:?} vs {right:?}"
            );
            compared += 1;
        }
    }
    eprintln!("AOV switch-off gate: {compared} combined samples bit-identical");
    assert_eq!(compared, (WIDTH * HEIGHT * 4) as usize);
}

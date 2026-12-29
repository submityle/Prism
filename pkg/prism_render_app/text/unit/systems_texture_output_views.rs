use super::*;

#[test]
fn one_view_position_is_the_texture_output_position() {
    let position = [3.25, -1.0, 7.5];
    assert_eq!(texture_output_view_position([position]), Ok(position));
}

/// Two cameras writing one registered texture used to composite from a NaN
/// sentinel (`[f32::NAN; 3]`), which `LightingGpuState::target_pass` rejected in
/// its finite check and surfaced only as "graph admission failed". The count is
/// what makes the rejection diagnosable, so the helper reports it.
#[test]
fn two_views_are_rejected_with_their_count() {
    let error = texture_output_view_position([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0; 3]]);
    assert_eq!(error, Err(3));
}

#[test]
fn no_views_are_rejected_rather_than_defaulted() {
    let empty: [[f32; 3]; 0] = [];
    assert_eq!(texture_output_view_position(empty), Err(0));
}

#[test]
fn the_admission_message_names_the_texture_and_the_view_count() {
    let message = texture_output_admission_message(2, 7);
    assert!(
        message.contains("registered texture 7"),
        "message must name the output: {message}"
    );
    assert!(
        message.contains("2 camera views"),
        "message must name how many views collided: {message}"
    );
    assert!(
        message.contains("exactly one view"),
        "message must state the supported shape: {message}"
    );
}

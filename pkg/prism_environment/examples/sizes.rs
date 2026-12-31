//! Print the exact layout the ABI constants must match.
use core::mem::{align_of, offset_of, size_of};
use prism_environment::state::{EnvironmentState, Transition};

#[expect(
    clippy::print_stdout,
    reason = "layout probe: printing is the whole point"
)]
fn main() {
    println!("Transition {}", size_of::<Transition>());
    println!(
        "EnvironmentState {} align {}",
        size_of::<EnvironmentState>(),
        align_of::<EnvironmentState>()
    );
    println!("clock {}", offset_of!(EnvironmentState, clock));
    println!("weather {}", offset_of!(EnvironmentState, weather));
    println!("transition {}", offset_of!(EnvironmentState, transition));
    println!("surface {}", offset_of!(EnvironmentState, surface));
    println!("media {}", offset_of!(EnvironmentState, media));
    println!("regions {}", offset_of!(EnvironmentState, regions));
    println!("claims {}", offset_of!(EnvironmentState, claims));
    println!("seed {}", offset_of!(EnvironmentState, seed));
    println!("step {}", offset_of!(EnvironmentState, step));
    println!("cmd_seq {}", offset_of!(EnvironmentState, cmd_seq));
}

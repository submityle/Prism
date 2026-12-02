//! Explicit fixed quality contract for the standalone material composite.
//!
//! The canonical BRDF consumes `lb_uploaded()` for expensive-lobe sampling.
//! This composite has no lobe-budget bind group in its existing ABI, so its
//! linked library uses the lowest legal, deterministic budget instead of
//! importing an unbindable resource.

struct LobeSampleBudget {
    sss_separable_taps: u32,
    sss_preintegration_steps: u32,
    translucency_profile_samples: u32,
    multiscatter_dir_samples: u32,
    multiscatter_march_samples: u32,
}

fn lb_uploaded() -> LobeSampleBudget {
    var budget: LobeSampleBudget;
    budget.sss_separable_taps = 3u;
    budget.sss_preintegration_steps = 16u;
    budget.translucency_profile_samples = 8u;
    budget.multiscatter_dir_samples = 4u;
    budget.multiscatter_march_samples = 8u;
    return budget;
}

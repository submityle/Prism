//! Import-only native harness: all shading algorithms come from shipping files.
//! There is no Bevy Rust dependency, source rewriting, or recorder emulation.

use std::borrow::Cow;
use wgpu::naga;

/// Match `bevy_shader::ShaderResolver`'s package canonicalization. WESL
/// qualifies dependency imports with their parent package (for example,
/// `probe/legacy_shaders`); the production catalogue keys the dependency's
/// own identity. Canonicalize paths, never rewrite shader source or imports.
struct ShaderResolver(wesl::VirtualResolver<'static>);

impl wesl::Resolver for ShaderResolver {
    fn resolve_source(
        &self,
        path: &wesl::syntax::ModulePath,
    ) -> Result<Cow<'_, str>, wesl::ResolveError> {
        self.0.resolve_source(&self.canonical_path(path))
    }

    fn canonical_path(&self, path: &wesl::syntax::ModulePath) -> wesl::syntax::ModulePath {
        let mut canonical = path.clone();
        if let wesl::syntax::PathOrigin::Package(package) = &mut canonical.origin
            && let Some((_, dependency)) = package.rsplit_once('/')
        {
            *package = dependency.to_owned();
        }
        canonical
    }
}

pub fn validate(module: &naga::Module) -> naga::valid::ModuleInfo {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(module)
    .expect("validate linked production shader IR")
}

pub fn parse_and_validate(wgsl: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|error| panic!("production WGSL: {}", error.emit_to_string(wgsl)));
    validate(&module);
    module
}

pub fn compile(source: &str, root: &str, bindless: bool) -> String {
    let mut resolver = wesl::VirtualResolver::new();
    // Namespace convention: the frozen oracle fixtures under
    // `prism_render_shading/tests/fixtures/legacy_shaders/` form one standalone
    // WESL module root, so every module they import is registered as
    // `legacy_shaders::<name>` and the fixtures import it the same way
    // (`import legacy_shaders::brdf::{...}`). This keeps them linkable without
    // the retired `prism_render_scene` crate.
    macro_rules! scene {
        ($($name:literal),+ $(,)?) => {
            $(resolver.add_module(
                concat!("legacy_shaders::", $name).parse().unwrap(),
                Cow::Borrowed(include_str!(concat!(
                    "../../../prism_render_shading/tests/fixtures/legacy_shaders/", $name, ".wesl"
                ))),
            );)+
        };
    }
    scene!(
        "tangent",
        "surface",
        "lighting",
        "brdf",
        "gpu_scene",
        "cloth",
        "subsurface",
        "hair",
        "water",
        "clearcoat",
        "shadow",
        "specular_aa",
        "thin_film",
        "glint",
        "dynamic",
        "lobe_sampling",
        "lobe_budget",
        "dynamic_mask",
        "measured_brdf",
        "measured_lobe",
    );
    for (name, source) in [
        (
            "material",
            prism_render_material::shaders::MATERIAL_SHADER_SOURCE,
        ),
        (
            "material_unpack",
            prism_render_material::shaders::MATERIAL_UNPACK_SHADER_SOURCE,
        ),
        (
            "material_sample",
            prism_render_material::shaders::MATERIAL_SAMPLE_SHADER_SOURCE,
        ),
        (
            "material_texture_footprint",
            prism_render_material::shaders::MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE,
        ),
        (
            "material_virtual_texture",
            prism_render_material::shaders::MATERIAL_VIRTUAL_TEXTURE_SHADER_SOURCE,
        ),
        (
            "material_coverage",
            prism_render_material::shaders::MATERIAL_COVERAGE_SHADER_SOURCE,
        ),
    ] {
        resolver.add_module(
            format!("prism_render_material::shaders::{name}")
                .parse()
                .unwrap(),
            Cow::Borrowed(source),
        );
    }
    // Resolve the legacy scene entry's maths import from its actual shader file,
    // not a stub. Reading this source does not pull Bevy into the Rust target or
    // turn the static scene-entry analysis into native resolve execution.
    resolver.add_module(
        "bevy_render::maths".parse().unwrap(),
        Cow::Borrowed(include_str!(
            "../../../../crates/bevy_render/src/maths.wesl"
        )),
    );
    let root: wesl::syntax::ModulePath = root.parse().expect("native test root module path");
    resolver.add_module(root.clone(), Cow::Owned(source.to_owned()));
    let resolver = ShaderResolver(resolver);
    // Match the production ShaderCache's WESL options and name mangler, without
    // depending on ShaderCache, Shader assets, a render world, or legacy-bevy.
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        ..Default::default()
    };
    options
        .features
        .flags
        .insert("MATERIAL_BINDLESS".into(), bindless.into());
    wesl::compile_sourcemap(&root, &resolver, &wesl::EscapeMangler, &options)
        .unwrap_or_else(|error| panic!("native WESL link: {}", error.diagnostic().render_plain()))
        .to_string()
}

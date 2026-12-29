//! Explicit provider contract for MaterialX shade-time inputs.

use std::collections::BTreeMap;

use crate::{AuthoringError, DiagnosticCode, Node, TypedValue};

/// Values supplied by the host when a graph is evaluated at shade time.
///
/// The provider is intentionally generic: renderers, offline bakers, and
/// editors can all supply the same MaterialX context without coupling this
/// crate to a scene or gameplay ECS. Missing values are errors, never implicit
/// zeroes or identity transforms.
pub trait ShadeTimeProvider {
    /// Return the requested texture-coordinate set.
    fn texcoord(&self, index: u32) -> Result<TypedValue, AuthoringError> {
        Err(missing(format!("texcoord set {index}")))
    }

    /// Return a geometric position in the graph's declared coordinate space.
    fn position(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("position"))
    }

    /// Return the interpolated surface normal.
    fn normal(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("normal"))
    }

    /// Return the interpolated tangent.
    fn tangent(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("tangent"))
    }

    /// Return the interpolated bitangent.
    fn bitangent(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("bitangent"))
    }

    /// Return the current continuous time.
    fn time(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("time"))
    }

    /// Return the current frame number.
    fn frame(&self) -> Result<TypedValue, AuthoringError> {
        Err(missing("frame"))
    }

    /// Resolve a named geometry property.
    fn geomprop(&self, name: &str) -> Result<TypedValue, AuthoringError> {
        Err(missing(format!("geometry property '{name}'")))
    }

    /// Sample an authored image node at normalized UV coordinates.
    fn image_sample(
        &self,
        _graph: &str,
        node: &Node,
        _uv: [f32; 2],
    ) -> Result<TypedValue, AuthoringError> {
        Err(missing(format!("image node '{}'", node.name)))
    }
}

/// A deterministic host context useful for tests, tools, and simple editor
/// previews. Production renderers can implement ShadeTimeProvider to perform
/// real interpolation, texture filtering, and geometry lookup.
#[derive(Clone, Debug, Default)]
pub struct StaticShadeTimeContext {
    /// Continuous time value.
    pub time: Option<f32>,
    /// Frame value.
    pub frame: Option<f32>,
    /// Texture-coordinate sets by index.
    pub texcoords: BTreeMap<u32, TypedValue>,
    /// Named geometry properties.
    pub geomprops: BTreeMap<String, TypedValue>,
    /// Constant image samples keyed by graph and node. This is deliberately a
    /// fixture provider; filtered sampling belongs to the render host.
    pub image_samples: BTreeMap<(String, String), TypedValue>,
    /// Surface attributes keyed by MaterialX semantic name.
    pub attributes: BTreeMap<String, TypedValue>,
}

impl StaticShadeTimeContext {
    /// Insert a numeric texture coordinate.
    pub fn set_texcoord(&mut self, index: u32, value: TypedValue) {
        self.texcoords.insert(index, value);
    }

    /// Insert a named geometry property.
    pub fn set_geomprop(&mut self, name: impl Into<String>, value: TypedValue) {
        self.geomprops.insert(name.into(), value);
    }

    /// Insert a deterministic image sample for an authored image node.
    pub fn set_image_sample(
        &mut self,
        graph: impl Into<String>,
        node: impl Into<String>,
        value: TypedValue,
    ) {
        self.image_samples
            .insert((graph.into(), node.into()), value);
    }

    /// Insert a named surface attribute for a custom provider-backed node.
    pub fn set_attribute(&mut self, name: impl Into<String>, value: TypedValue) {
        self.attributes.insert(name.into(), value);
    }
}

impl ShadeTimeProvider for StaticShadeTimeContext {
    fn texcoord(&self, index: u32) -> Result<TypedValue, AuthoringError> {
        self.texcoords
            .get(&index)
            .cloned()
            .ok_or_else(|| missing(format!("texcoord set {index}")))
    }

    fn time(&self) -> Result<TypedValue, AuthoringError> {
        scalar("time", self.time)
    }

    fn frame(&self) -> Result<TypedValue, AuthoringError> {
        scalar("frame", self.frame)
    }

    fn geomprop(&self, name: &str) -> Result<TypedValue, AuthoringError> {
        self.geomprops
            .get(name)
            .cloned()
            .ok_or_else(|| missing(format!("geometry property '{name}'")))
    }

    fn image_sample(
        &self,
        graph: &str,
        node: &Node,
        _uv: [f32; 2],
    ) -> Result<TypedValue, AuthoringError> {
        self.image_samples
            .get(&(graph.to_owned(), node.name.clone()))
            .cloned()
            .ok_or_else(|| missing(format!("image node '{}'", node.name)))
    }

    fn position(&self) -> Result<TypedValue, AuthoringError> {
        self.attributes
            .get("position")
            .cloned()
            .ok_or_else(|| missing("position"))
    }

    fn normal(&self) -> Result<TypedValue, AuthoringError> {
        self.attributes
            .get("normal")
            .cloned()
            .ok_or_else(|| missing("normal"))
    }

    fn tangent(&self) -> Result<TypedValue, AuthoringError> {
        self.attributes
            .get("tangent")
            .cloned()
            .ok_or_else(|| missing("tangent"))
    }

    fn bitangent(&self) -> Result<TypedValue, AuthoringError> {
        self.attributes
            .get("bitangent")
            .cloned()
            .ok_or_else(|| missing("bitangent"))
    }
}

fn scalar(name: &str, value: Option<f32>) -> Result<TypedValue, AuthoringError> {
    let value = value.ok_or_else(|| missing(name))?;
    if !value.is_finite() {
        return Err(AuthoringError::new(
            DiagnosticCode::InvalidValue,
            format!("{name} is non-finite"),
            None,
        ));
    }
    Ok(TypedValue {
        type_name: "float".to_owned(),
        value: value.to_string(),
    })
}

fn missing(what: impl Into<String>) -> AuthoringError {
    AuthoringError::new(
        DiagnosticCode::ShadeTimeUnavailable,
        format!("shade-time provider did not supply {}", what.into()),
        None,
    )
}

//! Deterministic binary codec for [`SceneTemplate`](crate::SceneTemplate).
//!
//! The codec is deliberately independent of any asset container. A container may
//! store these bytes under the template's stable GUID; decoding remains bounded,
//! deterministic, and validates the complete descriptor before publication.
//! The PRST wire version is independent of the template's content schema.
//!
//! Two decoding entry points share one validated grammar:
//!
//! - [`decode_template_view`] returns a [`TemplateView`](crate::TemplateView)
//!   that borrows every column payload out of the input buffer, so an
//!   mmap-backed template needs no per-column copy;
//! - [`decode_template`] returns the owned [`SceneTemplate`] and materializes it
//!   from that view, so both paths accept and reject exactly the same bytes.

pub use crate::template_view::{decode_template_view, TemplateView};

use alloc::vec::Vec;

use prism_asset::StableGuid;

use crate::plan_codec::{encode_plan, PlanCodecError, PlanDecodeLimits};
use crate::residency::ResidencyTier;
use crate::template::{SceneTemplate, TemplateError};

pub(crate) const MAGIC: &[u8; 4] = b"PRST";
pub(crate) const VERSION: u16 = 2;

/// Bounds applied while decoding an untrusted baked template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateDecodeLimits {
    /// Maximum complete template byte length.
    pub max_bytes: usize,
    /// Maximum embedded plan byte length.
    pub max_plan_bytes: usize,
    /// Maximum entries in the local name table.
    pub max_names: usize,
    /// Maximum UTF-8 bytes in one local name.
    pub max_name_bytes: usize,
    /// Maximum nested instance slots.
    pub max_nested: usize,
    /// Maximum explicit residency annotations.
    pub max_tiers: usize,
    /// Maximum dependency GUIDs.
    pub max_dependencies: usize,
    /// Limits forwarded to the embedded plan decoder.
    pub plan: PlanDecodeLimits,
}

impl Default for TemplateDecodeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024,
            max_plan_bytes: 256 * 1024 * 1024,
            max_names: 1_048_576,
            max_name_bytes: 16 * 1024,
            max_nested: 1_048_576,
            max_tiers: 16_777_216,
            max_dependencies: 1_048_576,
            plan: PlanDecodeLimits::default(),
        }
    }
}

/// A malformed or unsafe template wire representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateCodecError {
    /// The input does not contain the template magic.
    BadMagic,
    /// The encoded version is not supported.
    UnsupportedVersion(u16),
    /// The input ended before a complete value was available.
    Truncated,
    /// Bytes remained after the template was decoded.
    TrailingBytes,
    /// A count or byte length exceeded a configured limit.
    ResourceLimit(&'static str),
    /// The wire value is not structurally valid.
    InvalidValue(&'static str),
    /// The embedded plan failed decoding.
    InvalidPlan(PlanCodecError),
    /// The complete descriptor failed semantic validation.
    InvalidTemplate(TemplateError),
}

/// Encodes a validated template in the stable version-2 binary format.
pub fn encode_template(template: &SceneTemplate) -> Result<Vec<u8>, TemplateCodecError> {
    template
        .validate()
        .map_err(TemplateCodecError::InvalidTemplate)?;
    let plan = encode_plan(&template.plan).map_err(TemplateCodecError::InvalidPlan)?;
    let mut writer = Writer(Vec::new());
    writer.bytes(MAGIC);
    writer.u16(VERSION);
    writer.guid(template.guid);
    writer.u32(template.schema);
    writer.u32(checked_len(plan.len(), "plan bytes")?);
    writer.bytes(&plan);
    writer.u32(checked_len(template.names.len(), "names")?);
    for (name, local) in template.names.iter() {
        writer.string(name)?;
        writer.u32(local.index());
    }
    writer.u32(checked_len(template.nested.len(), "nested")?);
    for slot in template.nested.iter() {
        writer.u32(slot.root.index());
        writer.guid(slot.template);
    }
    writer.u32(checked_len(template.tiers.len(), "tiers")?);
    for (local, tier) in template.tiers.iter() {
        writer.u32(local.index());
        writer.u8(match tier {
            ResidencyTier::Interactive => 0,
            ResidencyTier::Streamed => 1,
            ResidencyTier::Proxy => 2,
        });
    }
    writer.u32(checked_len(template.deps.len(), "dependencies")?);
    for dependency in template.deps.iter().copied() {
        writer.guid(dependency);
    }
    Ok(writer.0)
}

/// Decodes and validates version-1 or version-2 template wire data.
///
/// This is the owned counterpart of [`decode_template_view`]: it decodes the
/// borrowed view (which performs every wire and semantic validation) and then
/// copies each column payload exactly once through
/// [`TemplateView::to_template`](crate::TemplateView::to_template).
///
/// # Errors
///
/// Returns [`TemplateCodecError`] for malformed, truncated, oversized or
/// semantically invalid input. No partially decoded template is returned.
pub fn decode_template(
    bytes: &[u8],
    limits: TemplateDecodeLimits,
) -> Result<SceneTemplate, TemplateCodecError> {
    decode_template_view(bytes, limits)?
        .to_template()
        .map_err(TemplateCodecError::InvalidTemplate)
}

fn checked_len(len: usize, kind: &'static str) -> Result<u32, TemplateCodecError> {
    u32::try_from(len).map_err(|_| TemplateCodecError::ResourceLimit(kind))
}

struct Writer(Vec<u8>);
impl Writer {
    fn bytes(&mut self, value: &[u8]) {
        self.0.extend_from_slice(value);
    }
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }
    fn u16(&mut self, value: u16) {
        self.bytes(&value.to_le_bytes());
    }
    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
    fn guid(&mut self, value: StableGuid) {
        self.bytes(&value.to_u128().to_le_bytes());
    }
    fn string(&mut self, value: &str) -> Result<(), TemplateCodecError> {
        let len = checked_len(value.len(), "name bytes")?;
        self.u32(len);
        self.bytes(value.as_bytes());
        Ok(())
    }
}

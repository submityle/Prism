//! Real HLOD proxy reader over published scene templates.
//!
//! [`HlodSceneTemplateReader`] is the adapter between the residency layer and
//! the runtime's existing container/scene-template bridge
//! ([`crate::with_scene_template_body`]): one HLOD asset identity maps to one
//! routed PRST template GUID, and a read returns either a decoded *summary* of
//! that template or its raw column bytes.
//!
//! # Why the residency layer owns bytes instead of borrowing them
//!
//! The template bridge can decode columns in place, borrowing the mapped
//! container window for the duration of the visit. A resident proxy handle
//! outlives that window — it lives until the last frame that displays the
//! level drops it — so a resident geometry cannot hold the borrow. The adapter
//! therefore does one of two honest things:
//!
//! * [`HlodSceneProxyMode::Summary`] decodes the template once and keeps only
//!   its identity, sizes and a content digest over the column payloads, so the
//!   resident charge is the real column byte count while nothing is copied into
//!   a second buffer,
//! * [`HlodSceneProxyMode::Payload`] additionally concatenates the column bytes
//!   into an owned payload, which is the mode a renderer upload path needs.
//!
//! Both modes go through the same routed, bounded, schema-checked load, and the
//! borrowed fast path is still observable through the `borrowed_hits` counter
//! of [`SceneTemplateLoadStats`] that the reader exposes.
//!
//! # Failures are classified, not flattened
//!
//! A load failure is reported as [`HlodProxyReadError::Source`] carrying a
//! stable numeric code, and the same code is kept per asset in
//! [`HlodSceneTemplateReader::failures`]. The rich `SceneTemplateLoadError`
//! stays where it is produced (the reader also keeps the last template-load
//! statistics), because the provider error type has to stay `Copy` and
//! allocation free.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_asset_container::{OverlaySet, RuntimeManifest};
use prism_scene::{SceneTemplate, SchemaMigrationRegistry};

use crate::hlod_provider::{
    HlodAssetKey, HlodProxyBytes, HlodProxyReadError, HlodProxyReader, HlodResidentGeometry,
};
use crate::scene_template_provider::{
    with_scene_template_body, SceneTemplateBody, SceneTemplateBodyError, SceneTemplateLoadError,
    SceneTemplateLoadStats, SceneTemplateRoute,
};

/// Stable classification code of a load that failed before a body was produced.
pub const HLOD_SCENE_PROXY_CODE_MANIFEST: u32 = 1;
/// Stable classification code of a route/payload schema mismatch.
pub const HLOD_SCENE_PROXY_CODE_SCHEMA: u32 = 2;
/// Stable classification code of a failed schema migration.
pub const HLOD_SCENE_PROXY_CODE_MIGRATION: u32 = 3;
/// Stable classification code of a payload whose schema disagrees with its route.
pub const HLOD_SCENE_PROXY_CODE_PAYLOAD_SCHEMA: u32 = 4;
/// Stable classification code of a route whose artifact kind is not a template.
pub const HLOD_SCENE_PROXY_CODE_KIND: u32 = 5;
/// Stable classification code of a payload above the route bound.
pub const HLOD_SCENE_PROXY_CODE_PAYLOAD_TOO_LARGE: u32 = 6;
/// Stable classification code of a payload length that overflows.
pub const HLOD_SCENE_PROXY_CODE_PAYLOAD_LENGTH_OVERFLOW: u32 = 7;
/// Stable classification code of a bounded decode failure.
pub const HLOD_SCENE_PROXY_CODE_TEMPLATE: u32 = 8;
/// Stable classification code of a template GUID mismatch.
pub const HLOD_SCENE_PROXY_CODE_GUID_MISMATCH: u32 = 9;
/// Stable classification code of a dependency mismatch.
pub const HLOD_SCENE_PROXY_CODE_DEPENDENCY_MISMATCH: u32 = 10;
/// Stable classification code of a semantically invalid template.
pub const HLOD_SCENE_PROXY_CODE_INVALID_TEMPLATE: u32 = 11;

/// What a read keeps from the decoded template.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodSceneProxyMode {
    /// Keep identity, sizes and a content digest; copy no column bytes.
    Summary,
    /// Keep the concatenated column bytes as an owned payload.
    Payload,
}

/// Decoded summary of one routed HLOD proxy template.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodSceneProxySummary {
    /// Template identity the route resolved to.
    pub guid: StableGuid,
    /// Content schema of the delivered template.
    pub schema: u32,
    /// Entities the template instantiates.
    pub entity_count: u32,
    /// Column payload bytes the template carries; this is the resident charge.
    pub column_bytes: u64,
    /// Content digest folded over every column payload.
    pub digest: u64,
}

/// Geometry produced by [`HlodSceneTemplateReader`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HlodSceneProxyGeometry {
    /// Summary of a template loaded in [`HlodSceneProxyMode::Summary`].
    Summary(HlodSceneProxySummary),
    /// Concatenated column payload loaded in [`HlodSceneProxyMode::Payload`].
    Payload(HlodProxyBytes),
}

impl HlodResidentGeometry for HlodSceneProxyGeometry {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Summary(summary) => summary.column_bytes,
            Self::Payload(payload) => payload.byte_len(),
        }
    }

    fn digest(&self) -> u64 {
        match self {
            Self::Summary(summary) => summary.digest,
            Self::Payload(payload) => payload.digest(),
        }
    }
}

/// One HLOD asset routed to one published scene template.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodSceneProxyRoute {
    /// Asset identity the route publishes.
    pub key: HlodAssetKey,
    /// Bounded template route resolved through the runtime manifest.
    pub template: SceneTemplateRoute,
    /// Upper bound of the payload the container holds for `template.guid`.
    ///
    /// The provider reserves exactly this many bytes before the read, so it
    /// must be at least the payload length. The committed charge is the
    /// template's real column byte count, not this bound.
    pub declared_bytes: u64,
}

impl HlodSceneProxyRoute {
    /// Routes one HLOD asset to one bounded template load.
    #[must_use]
    pub const fn new(key: HlodAssetKey, template: SceneTemplateRoute, declared_bytes: u64) -> Self {
        Self {
            key,
            template,
            declared_bytes,
        }
    }
}

/// HLOD proxy reader backed by the runtime manifest and mounted overlay.
pub struct HlodSceneTemplateReader {
    manifest: RuntimeManifest,
    overlays: OverlaySet,
    migrations: SchemaMigrationRegistry,
    routes: BTreeMap<HlodAssetKey, HlodSceneProxyRoute>,
    mode: HlodSceneProxyMode,
    stats: SceneTemplateLoadStats,
    failures: BTreeMap<HlodAssetKey, u32>,
}

impl HlodSceneTemplateReader {
    /// Creates a reader over a bound manifest and its mounted overlay.
    #[must_use]
    pub fn new(manifest: RuntimeManifest, overlays: OverlaySet) -> Self {
        Self {
            manifest,
            overlays,
            migrations: SchemaMigrationRegistry::default(),
            routes: BTreeMap::new(),
            mode: HlodSceneProxyMode::Summary,
            stats: SceneTemplateLoadStats::default(),
            failures: BTreeMap::new(),
        }
    }

    /// Installs an explicit schema migration registry.
    #[must_use]
    pub fn with_migrations(mut self, migrations: SchemaMigrationRegistry) -> Self {
        self.migrations = migrations;
        self
    }

    /// Selects what a read keeps from the decoded template.
    pub fn set_mode(&mut self, mode: HlodSceneProxyMode) {
        self.mode = mode;
    }

    /// Selected read mode.
    #[must_use]
    pub const fn mode(&self) -> HlodSceneProxyMode {
        self.mode
    }

    /// Publishes the route of one HLOD asset, replacing any previous route.
    pub fn route(&mut self, route: HlodSceneProxyRoute) {
        self.failures.remove(&route.key);
        self.routes.insert(route.key, route);
    }

    /// Removes one route, which makes the asset unreadable again.
    pub fn remove_route(&mut self, key: HlodAssetKey) -> Option<HlodSceneProxyRoute> {
        self.failures.remove(&key);
        self.routes.remove(&key)
    }

    /// Routes published by this reader, in ascending asset order.
    pub fn routes(&self) -> impl Iterator<Item = &HlodSceneProxyRoute> + '_ {
        self.routes.values()
    }

    /// Template-load statistics accumulated by every read of this reader.
    #[must_use]
    pub const fn stats(&self) -> &SceneTemplateLoadStats {
        &self.stats
    }

    /// Last classification code of every asset whose read failed.
    #[must_use]
    pub const fn failures(&self) -> &BTreeMap<HlodAssetKey, u32> {
        &self.failures
    }

    /// Classifies one template-load failure into its stable code.
    fn classify(error: &SceneTemplateLoadError) -> u32 {
        match error {
            SceneTemplateLoadError::Manifest(_) => HLOD_SCENE_PROXY_CODE_MANIFEST,
            SceneTemplateLoadError::Schema { .. } => HLOD_SCENE_PROXY_CODE_SCHEMA,
            SceneTemplateLoadError::Migration(_) => HLOD_SCENE_PROXY_CODE_MIGRATION,
            SceneTemplateLoadError::PayloadSchemaMismatch { .. } => {
                HLOD_SCENE_PROXY_CODE_PAYLOAD_SCHEMA
            }
            SceneTemplateLoadError::Kind { .. } => HLOD_SCENE_PROXY_CODE_KIND,
            SceneTemplateLoadError::PayloadTooLarge { .. } => {
                HLOD_SCENE_PROXY_CODE_PAYLOAD_TOO_LARGE
            }
            SceneTemplateLoadError::PayloadLengthOverflow(_) => {
                HLOD_SCENE_PROXY_CODE_PAYLOAD_LENGTH_OVERFLOW
            }
            SceneTemplateLoadError::Template(_) => HLOD_SCENE_PROXY_CODE_TEMPLATE,
            SceneTemplateLoadError::GuidMismatch { .. } => HLOD_SCENE_PROXY_CODE_GUID_MISMATCH,
            SceneTemplateLoadError::DependencyMismatch => HLOD_SCENE_PROXY_CODE_DEPENDENCY_MISMATCH,
            SceneTemplateLoadError::InvalidTemplate => HLOD_SCENE_PROXY_CODE_INVALID_TEMPLATE,
        }
    }

    /// Folds a body into the geometry the selected mode asks for.
    fn geometry(
        key: HlodAssetKey,
        mode: HlodSceneProxyMode,
        body: SceneTemplateBody<'_>,
    ) -> Result<HlodSceneProxyGeometry, HlodProxyReadError> {
        let guid = body.guid();
        let schema = body.schema();
        let entity_count = body.entity_count();
        let column_bytes = body.column_byte_len() as u64;
        let template = body.into_owned().map_err(|_| HlodProxyReadError::Source {
            key,
            code: HLOD_SCENE_PROXY_CODE_INVALID_TEMPLATE,
        })?;
        Ok(match mode {
            HlodSceneProxyMode::Summary => HlodSceneProxyGeometry::Summary(HlodSceneProxySummary {
                guid,
                schema,
                entity_count,
                column_bytes,
                digest: template_digest(&template),
            }),
            HlodSceneProxyMode::Payload => {
                HlodSceneProxyGeometry::Payload(HlodProxyBytes::new(template_columns(&template)))
            }
        })
    }
}

impl HlodProxyReader for HlodSceneTemplateReader {
    type Geometry = HlodSceneProxyGeometry;

    fn declared_bytes(&self, key: HlodAssetKey) -> Result<u64, HlodProxyReadError> {
        match self.routes.get(&key) {
            Some(route) => Ok(route.declared_bytes),
            None => Err(HlodProxyReadError::UnknownAsset { key }),
        }
    }

    fn read(
        &mut self,
        key: HlodAssetKey,
        limit: u64,
    ) -> Result<Self::Geometry, HlodProxyReadError> {
        let Some(route) = self.routes.get(&key).copied() else {
            return Err(HlodProxyReadError::UnknownAsset { key });
        };
        if route.declared_bytes > limit {
            return Err(HlodProxyReadError::DeclaredBytes {
                key,
                required: route.declared_bytes,
                limit,
            });
        }
        let mode = self.mode;
        let mut stats = core::mem::take(&mut self.stats);
        let outcome = with_scene_template_body(
            &self.manifest,
            &self.overlays,
            route.template,
            &self.migrations,
            &mut stats,
            |body| Self::geometry(key, mode, body),
        );
        self.stats = stats;
        match outcome {
            Ok(geometry) => {
                let actual = geometry.byte_len();
                if actual > limit {
                    self.failures
                        .insert(key, HLOD_SCENE_PROXY_CODE_PAYLOAD_TOO_LARGE);
                    return Err(HlodProxyReadError::PayloadTooLarge { key, actual, limit });
                }
                self.failures.remove(&key);
                Ok(geometry)
            }
            Err(SceneTemplateBodyError::Visit(error)) => {
                self.failures
                    .insert(key, HLOD_SCENE_PROXY_CODE_INVALID_TEMPLATE);
                Err(error)
            }
            Err(SceneTemplateBodyError::Load(error)) => {
                let code = Self::classify(&error);
                self.failures.insert(key, code);
                Err(HlodProxyReadError::Source { key, code })
            }
        }
    }
}

/// Folds every column payload of `template` into one digest.
fn template_digest(template: &SceneTemplate) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = fold(hash, &template.guid.to_u128().to_le_bytes());
    hash = fold(hash, &template.schema.to_le_bytes());
    hash = fold(hash, &template.plan.entity_count.to_le_bytes());
    for group in template.plan.groups.iter() {
        for column in group.columns.iter() {
            hash = fold(hash, &column.blob);
        }
    }
    hash
}

/// Concatenates every column payload of `template`.
fn template_columns(template: &SceneTemplate) -> Vec<u8> {
    let total: usize = template
        .plan
        .groups
        .iter()
        .flat_map(|group| group.columns.iter())
        .map(|column| column.blob.len())
        .sum();
    let mut bytes = Vec::with_capacity(total);
    for group in template.plan.groups.iter() {
        for column in group.columns.iter() {
            bytes.extend_from_slice(&column.blob);
        }
    }
    bytes
}

/// FNV-1a offset basis of this module's digest.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime of this module's digest.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Folds one byte slice into an FNV-1a digest.
fn fold(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

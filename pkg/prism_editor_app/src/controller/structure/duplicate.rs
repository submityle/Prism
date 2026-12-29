//! Schema-owned subtree duplication with complete, immutable identity maps.

use super::*;
use core::any::Any;
use prism_reflect::TypeData;

type DuplicateObject = dyn Fn(&SelectionItem, &dyn Reflect, &ControllerDuplicationMap) -> Result<Box<dyn Reflect>, String>
    + Send
    + Sync;

/// Complete remapping for one duplication, built before any schema callback.
/// A reference absent from this map is external and must retain its identity.
/// Maps describe document identities, not renderer handles or runtime entities.
pub struct ControllerDuplicationMap {
    objects: BTreeMap<SelectionItem, SelectionItem>,
    rows: BTreeMap<OutlinerId, OutlinerId>,
}

impl ControllerDuplicationMap {
    /// Returns the new identity of an object inside the copied subtree union.
    #[must_use]
    pub fn object(&self, source: &SelectionItem) -> Option<&SelectionItem> {
        self.objects.get(source)
    }

    /// Returns the new identity of a copied row, including non-object groups.
    #[must_use]
    pub fn row(&self, source: OutlinerId) -> Option<OutlinerId> {
        self.rows.get(&source).copied()
    }

    /// Exact object map; aliases share one new object, not one per row.
    #[must_use]
    pub fn objects(&self) -> &BTreeMap<SelectionItem, SelectionItem> {
        &self.objects
    }

    /// Exact row map; aliases and groups each have independent row identities.
    #[must_use]
    pub fn rows(&self) -> &BTreeMap<OutlinerId, OutlinerId> {
        &self.rows
    }
}

/// Explicit root schema policy for cloning and remapping object references.
///
/// Attach to the root TypeRegistration. The callback must be pure, bounded and
/// return an independent root of the same schema, preserving references outside
/// the map. It receives all mappings, including forward references and aliases.
/// The controller never interprets arbitrary numeric fields as references and
/// refuses schemas without this policy. Policies are host code, not file data.
#[derive(Clone)]
pub struct ControllerObjectDuplicator {
    duplicate: Arc<DuplicateObject>,
}

impl ControllerObjectDuplicator {
    /// Defines the schema's copy/reference semantics for typed or dynamic roots.
    pub fn new<F>(duplicate: F) -> Self
    where
        F: Fn(
                &SelectionItem,
                &dyn Reflect,
                &ControllerDuplicationMap,
            ) -> Result<Box<dyn Reflect>, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            duplicate: Arc::new(duplicate),
        }
    }
}

impl TypeData for ControllerObjectDuplicator {
    fn clone_type_data(&self) -> Box<dyn TypeData> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl EditorController {
    /// Queries this object's actual root registration for a duplication policy.
    /// Only the requested object and its registry are borrowed: no document
    /// scan, root clone, reflected field traversal or policy callback occurs.
    /// Typed and dynamic roots use the same schema-name lookup as duplication.
    ///
    /// This is a capability query, not command admission. Identity allocation,
    /// row/history limits and candidate validation remain command-time checks.
    ///
    /// # Errors
    /// Returns `ControllerError::MissingObject` if the identity is not loaded.
    pub fn object_supports_duplication(
        &self,
        item: &SelectionItem,
    ) -> Result<bool, ControllerError> {
        let editor = self.editor(item)?;
        Ok(editor
            .registry()
            .get_with_name(editor.root().type_name())
            .and_then(TypeRegistration::data::<ControllerObjectDuplicator>)
            .is_some())
    }

    /// Copies the union of explicit row subtrees as one undoable command.
    /// Overlapping ancestor/descendant requests copy each row/object once;
    /// repeated row IDs and missing rows reject atomically. Copies append as
    /// final siblings of their source roots. Root data is cloned once per object
    /// through its schema policy; objects outside the row union are not copied.
    ///
    /// This convenience allocator supports Entity identities. Asset/SubObject
    /// identity semantics belong to the host: use duplicate_rows_with_identities.
    pub fn duplicate_rows(
        &mut self,
        rows: &[OutlinerId],
    ) -> Result<ControllerOutcome, ControllerError> {
        self.ensure_idle()?;
        let scope = self.duplication_scope(rows)?;
        let mut identities = BTreeMap::new();
        let mut next = self.identity_high_water;
        for row in self.rows.iter().filter(|r| scope.contains(&r.id())) {
            if let Some(item) = row.selection()
                && !identities.contains_key(item)
            {
                if !matches!(item.kind(), SelectionKind::Entity(_)) {
                    return Err(ControllerError::ObjectValidation {
                        item: item.clone(),
                        reason: "non-entity duplication requires explicit host identities".into(),
                    });
                }
                next = next
                    .checked_add(1)
                    .ok_or(ControllerError::RevisionExhausted)?;
                identities.insert(item.clone(), SelectionItem::entity(next));
            }
        }
        self.duplicate_scope(scope, identities, next)
    }

    /// Copies rows with a complete host-owned object identity map. This supports
    /// assets/subobjects without guessing GUID allocation or ownership policy.
    /// The map must cover exactly the distinct objects in the subtree union;
    /// targets must be unique and absent from the live document. As with
    /// create_objects, lifetime uniqueness of caller-supplied IDs is host-owned.
    /// Row identities are always allocated above this session's high-water mark.
    pub fn duplicate_rows_with_identities(
        &mut self,
        rows: &[OutlinerId],
        identities: &BTreeMap<SelectionItem, SelectionItem>,
    ) -> Result<ControllerOutcome, ControllerError> {
        self.ensure_idle()?;
        ensure_bound(
            identities.len(),
            self.limits.max_objects,
            "duplicate identities",
        )?;
        let scope = self.duplication_scope(rows)?;
        self.duplicate_scope(scope, identities.clone(), self.identity_high_water)
    }

    fn duplication_scope(
        &self,
        rows: &[OutlinerId],
    ) -> Result<BTreeSet<OutlinerId>, ControllerError> {
        ensure_bound(rows.len(), self.limits.max_outliner_nodes, "duplicate rows")?;
        let mut requested = BTreeSet::new();
        for id in rows {
            if self.outliner.node(*id).is_none() {
                return Err(OutlinerError::MissingNode(*id).into());
            }
            if !requested.insert(*id) {
                return Err(ControllerError::EditConflict);
            }
        }
        let mut scope = requested.clone();
        let mut pending: VecDeque<_> = requested.into_iter().collect();
        while let Some(id) = pending.pop_front() {
            for child in self.outliner.node(id).expect("validated row").children() {
                if scope.insert(*child) {
                    pending.push_back(*child);
                }
            }
        }
        Ok(scope)
    }

    fn duplicate_scope(
        &mut self,
        scope: BTreeSet<OutlinerId>,
        identities: BTreeMap<SelectionItem, SelectionItem>,
        mut next: u128,
    ) -> Result<ControllerOutcome, ControllerError> {
        if scope.is_empty() {
            if !identities.is_empty() {
                return Err(ControllerError::EditConflict);
            }
            return Ok(self.outcome(false, false));
        }
        ensure_bound(
            scope.len(),
            self.limits
                .max_outliner_nodes
                .saturating_sub(self.rows.len()),
            "new Outliner nodes",
        )?;
        let sources: BTreeSet<_> = self
            .rows
            .iter()
            .filter(|r| scope.contains(&r.id()))
            .filter_map(OutlinerNode::selection)
            .cloned()
            .collect();
        if sources.len() != identities.len()
            || sources.iter().any(|item| !identities.contains_key(item))
        {
            return Err(ControllerError::EditConflict);
        }
        ensure_bound(
            sources.len(),
            self.limits.max_objects.saturating_sub(self.objects.len()),
            "new objects",
        )?;
        ensure_bound(sources.len(), self.limits.max_selection, "selection")?;
        let mut targets = BTreeSet::new();
        for (source, target) in &identities {
            if self.objects.contains_key(target) {
                return Err(ControllerError::DuplicateObject(target.clone()));
            }
            if !targets.insert(target.clone()) {
                return Err(ControllerError::EditConflict);
            }
            let editor = self.editor(source)?;
            if editor
                .registry()
                .get_with_name(editor.root().type_name())
                .and_then(TypeRegistration::data::<ControllerObjectDuplicator>)
                .is_none()
            {
                return Err(ControllerError::ObjectValidation {
                    item: source.clone(),
                    reason: "root schema has no explicit duplication policy".into(),
                });
            }
        }
        let mut map = ControllerDuplicationMap {
            objects: identities,
            rows: BTreeMap::new(),
        };
        for row in self.rows.iter().filter(|r| scope.contains(&r.id())) {
            next = next
                .checked_add(1)
                .ok_or(ControllerError::RevisionExhausted)?;
            map.rows.insert(row.id(), OutlinerId::from_raw(next));
        }
        let mut change = StoredStructure {
            objects: BTreeMap::new(),
            touched_objects: targets,
            remove_rows: BTreeSet::new(),
            insert_rows: Vec::with_capacity(scope.len()),
            selection: Selection::default(),
            anchor: None,
        };
        // Reject history/revision admission before allocating cloned payloads.
        self.ensure_revision(true)?;
        self.ensure_shape_revision()?;
        ensure_capacity(self.undo.len(), self.limits.max_history, "document history")?;
        self.check_structure_history_budget(&change)?;
        for (source, target) in &map.objects {
            let editor = self.editor(source)?;
            let policy = editor
                .registry()
                .get_with_name(editor.root().type_name())
                .and_then(TypeRegistration::data::<ControllerObjectDuplicator>)
                .expect("all policies checked before cloning");
            let root = (policy.duplicate)(source, editor.root(), &map).map_err(|reason| {
                ControllerError::ObjectValidation {
                    item: source.clone(),
                    reason,
                }
            })?;
            if root.type_name() != editor.root().type_name() {
                return Err(ControllerError::ObjectValidation {
                    item: source.clone(),
                    reason: "duplication changed the root schema".into(),
                });
            }
            check_model(&*root, self.limits)?;
            let report = validate(&*root, editor.registry());
            if !report.is_valid() {
                return Err(EditorError::Validation(report).into());
            }
            validate_object(target, &*root, editor.registry(), &[])?;
            let mut registry = TypeRegistry::new();
            for registration in editor.registry().iter() {
                if editor
                    .registry()
                    .get(registration.type_id())
                    .is_some_and(|r| r.type_name() == registration.type_name())
                {
                    registry.add_registration(registration.clone());
                } else {
                    registry.register_runtime(registration.clone());
                }
            }
            change.objects.insert(
                target.clone(),
                Some(ReflectEditorContext::new(root, registry)),
            );
        }
        for row in self.rows.iter().filter(|r| scope.contains(&r.id())) {
            let id = map.row(row.id()).expect("complete row map");
            let parent = row.parent().map(|p| map.row(p).unwrap_or(p));
            let mut copy = OutlinerNode::new(id, parent, row.label());
            copy.set_expanded(row.is_expanded());
            copy.set_visible(row.is_visible());
            if let Some(source) = row.selection() {
                let target = map.object(source).expect("complete object map");
                copy.set_selection(target.clone());
                change.selection.add(target.clone());
            }
            change.anchor = Some(id);
            change
                .insert_rows
                .push((self.rows.len() + change.insert_rows.len(), copy));
        }
        if let Some(primary) = self.selection.primary().and_then(|item| map.object(item)) {
            change.selection.add(primary.clone());
        }
        if let Some(anchor) = self.anchor.and_then(|id| map.row(id)) {
            change.anchor = Some(anchor);
        }
        self.commit_structure(change)
    }
}

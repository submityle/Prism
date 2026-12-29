//! Row-only topology transactions; reflected roots and resource costs stay put.

use super::*;

impl EditorController {
    /// Appends existing row subtrees to a parent (or to the root list).
    ///
    /// This changes only `Outliner` relationships and sibling order, never a
    /// schema transform or object identity. Aliases outside the moved subtrees
    /// stay in place. Overlapping requests collapse to their topmost roots,
    /// ordered by the original tree, not by request order. Hidden/collapsed
    /// descendants participate. Selection, primary and range anchor are kept.
    ///
    /// Duplicate/missing rows, cycles and excessive resulting depth reject the
    /// whole command. An empty request still validates the destination. An
    /// already-appended suffix is a no-op and keeps the redo branch intact.
    pub fn reparent_rows(
        &mut self,
        rows: &[OutlinerId],
        parent: Option<OutlinerId>,
    ) -> Result<ControllerOutcome, ControllerError> {
        self.ensure_idle()?;
        ensure_bound(rows.len(), self.limits.max_outliner_nodes, "reparent rows")?;
        if let Some(id) = parent {
            self.reparent_node(id)?;
        }
        let mut requested = BTreeSet::new();
        for id in rows {
            self.reparent_node(*id)?;
            if !requested.insert(*id) {
                return Err(ControllerError::EditConflict);
            }
        }
        if requested.is_empty() {
            return Ok(self.outcome(false, false));
        }
        let moved = self.reparent_subtrees(requested, &BTreeSet::new())?;
        if let Some(id) = parent.filter(|id| moved.contains(id)) {
            return Err(OutlinerError::ParentCycle(id).into());
        }

        // Persisted rows are only parent-before-child, not necessarily DFS.
        // Reconstruct actual tree order without visible-window filtering.
        let mut stack: Vec<_> = self
            .rows
            .iter()
            .rev()
            .filter(|row| row.parent().is_none())
            .map(OutlinerNode::id)
            .collect();
        let mut ordered = Vec::with_capacity(moved.len());
        let mut roots = Vec::new();
        while let Some(id) = stack.pop() {
            let node = self.reparent_node(id)?;
            if moved.contains(&id) {
                ordered.push(id);
                if node.parent().is_none_or(|id| !moved.contains(&id)) {
                    roots.push(id);
                }
            }
            stack.extend(node.children().iter().rev().copied());
        }
        let siblings: Vec<_> = match parent {
            Some(id) => self.reparent_node(id)?.children().to_vec(),
            None => self
                .rows
                .iter()
                .filter(|row| row.parent().is_none())
                .map(OutlinerNode::id)
                .collect(),
        };
        if roots.iter().all(|id| {
            // Every id was read from the validated tree traversal above.
            self.outliner
                .node(*id)
                .is_some_and(|row| row.parent() == parent)
        }) && siblings.ends_with(&roots)
        {
            return Ok(self.outcome(false, false));
        }

        let kept: Vec<_> = self
            .rows
            .iter()
            .filter(|row| !moved.contains(&row.id()))
            .collect();
        let insertion = match parent {
            None => kept.len(),
            Some(id) => {
                let destination = self.reparent_subtrees([id], &moved)?;
                kept.iter()
                    .rposition(|row| destination.contains(&row.id()))
                    .ok_or(OutlinerError::MissingNode(id))?
                    + 1
            }
        };
        let roots: BTreeSet<_> = roots.into_iter().collect();
        let mut touched_objects = BTreeSet::new();
        let mut insert_rows = Vec::with_capacity(ordered.len());
        for (offset, id) in ordered.into_iter().enumerate() {
            let node = self.reparent_node(id)?;
            if let Some(item) = node.selection() {
                touched_objects.insert(item.clone());
            }
            let destination = if roots.contains(&id) {
                if let Some(old_parent) = node.parent()
                    && let Some(item) = self.reparent_node(old_parent)?.selection()
                {
                    touched_objects.insert(item.clone());
                }
                parent
            } else {
                node.parent()
            };
            let mut row = OutlinerNode::new(id, destination, node.label());
            row.set_expanded(node.is_expanded());
            row.set_visible(node.is_visible());
            if let Some(item) = node.selection() {
                row.set_selection(item.clone());
            }
            insert_rows.push((insertion + offset, row));
        }
        if let Some(id) = parent
            && let Some(item) = self.reparent_node(id)?.selection()
        {
            touched_objects.insert(item.clone());
        }
        self.commit_structure(StoredStructure {
            objects: BTreeMap::new(),
            touched_objects,
            remove_rows: moved,
            insert_rows,
            selection: self.selection.clone(),
            anchor: self.anchor,
        })
    }

    fn reparent_node(&self, id: OutlinerId) -> Result<&OutlinerNode, ControllerError> {
        self.outliner
            .node(id)
            .ok_or_else(|| OutlinerError::MissingNode(id).into())
    }

    // Iterative, bounded by the existing row graph; never walks reflected data.
    fn reparent_subtrees(
        &self,
        roots: impl IntoIterator<Item = OutlinerId>,
        excluded: &BTreeSet<OutlinerId>,
    ) -> Result<BTreeSet<OutlinerId>, ControllerError> {
        let mut pending: Vec<_> = roots.into_iter().collect();
        let mut result = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if !excluded.contains(&id) && result.insert(id) {
                pending.extend(self.reparent_node(id)?.children());
            }
        }
        Ok(result)
    }
}

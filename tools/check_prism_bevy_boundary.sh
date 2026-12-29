#!/usr/bin/env bash
#
# Bevy boundary gate for the Prism workspace.
#
# Boundary definition (post `prism_render_scene` removal):
#
#   * Every directory listed in the root `Cargo.toml` `members` array is a
#     production workspace member.  `crates/` is excluded from the workspace and
#     never counts as production; `fixtures/`, `target/` and `.git/` trees are
#     excluded because they are historical or generated data, not live sources.
#   * A member violates the boundary when its manifest declares a
#     `bevy`-prefixed dependency, or when a `.rs`/`.wesl` source under it
#     contains a Bevy reference: `use bevy...`, `extern crate bevy`,
#     a path rooted at `bevy_*::`/`bevy::`, or `import bevy...` in WESL.
#     Prose mentions of Bevy inside doc comments are not references and do not
#     match the line-anchored patterns.
#   * Any hit fails `--strict` (the default); `--report` only prints.
#
# The legacy `pkg/prism_render_scene` crate is not a member, so it is no longer
# scanned or counted; only its frozen shading fixtures survive and those live
# under `fixtures/`.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="strict"

case "${1:-}" in
  "") ;;
  --report) MODE="report" ;;
  --strict) MODE="strict" ;;
  -h|--help)
    cat <<'USAGE'
Usage: tools/check_prism_bevy_boundary.sh [--report|--strict]

Scans every workspace member declared in the root Cargo.toml `members` array
for Bevy-prefixed dependencies and Bevy source references.  `crates/` and
`fixtures/` trees are excluded.

--report  Print the current source boundary and always succeed.
--strict  Enforce the post-migration boundary and fail on any violation.
USAGE
    exit 0
    ;;
  *)
    printf 'unknown argument: %s\n' "$1" >&2
    exit 2
    ;;
esac

for command in awk cut find grep paste sed sort; do
  command -v "$command" >/dev/null 2>&1 || {
    printf 'required command not found: %s\n' "$command" >&2
    exit 2
  }
done

manifest="$ROOT/Cargo.toml"
[[ -f "$manifest" ]] || {
  printf 'workspace manifest not found: %s\n' "$manifest" >&2
  exit 2
}

# Print the quoted entries of one TOML array assignment from the root manifest.
# Arrays may be single-line or span multiple lines; comments are stripped.
toml_array() {
  awk -v key="$1" '
    {
      raw = $0
      sub(/#.*/, "", raw)
      if (!inside) {
        if (raw ~ ("^[[:space:]]*" key "[[:space:]]*=[[:space:]]*\\[")) {
          line = raw
          sub(/^[^[]*\[/, "", line)
          while (match(line, /"[^"]*"/)) {
            print substr(line, RSTART + 1, RLENGTH - 2)
            line = substr(line, RSTART + RLENGTH)
          }
          if (raw ~ /\]/) inside = 0; else inside = 1
        }
      } else {
        line = raw
        while (match(line, /"[^"]*"/)) {
          print substr(line, RSTART + 1, RLENGTH - 2)
          line = substr(line, RSTART + RLENGTH)
        }
        if (raw ~ /\]/) inside = 0
      }
    }
  ' "$manifest"
}

package_name() {
  awk -F'"' '/^[[:space:]]*name[[:space:]]*=/ { print $2; exit }' "$1/Cargo.toml" 2>/dev/null || true
}

member_paths=()
while IFS= read -r member; do
  [[ -n "$member" ]] && member_paths+=("$member")
done < <(toml_array "members")

default_paths=()
while IFS= read -r member; do
  [[ -n "$member" ]] && default_paths+=("$member")
done < <(toml_array "default-members")

missing_members=0
members=()
for member in "${member_paths[@]}"; do
  case "$member" in
    crates|crates/*) continue ;;
    */fixtures|*/fixtures/*) continue ;;
  esac
  if [[ ! -d "$ROOT/$member" ]]; then
    printf 'missing workspace member directory: %s\n' "$member" >&2
    missing_members=$((missing_members + 1))
    continue
  fi
  members+=("$member")
done

if [[ "${#members[@]}" -eq 0 ]]; then
  printf 'no workspace members found in %s\n' "$manifest" >&2
  exit 2
fi

default_names=""
for default in "${default_paths[@]}"; do
  case "$default" in
    crates|crates/*) continue ;;
    */fixtures|*/fixtures/*) continue ;;
  esac
  name="$(package_name "$ROOT/$default")"
  if [[ -n "$name" ]]; then
    if [[ -n "$default_names" ]]; then
      default_names="$default_names, $name"
    else
      default_names="$name"
    fi
  fi
done

bevy_packages=0
member_dirs=()
for member in "${members[@]}"; do
  member_dirs+=("$ROOT/$member")
  name="$(package_name "$ROOT/$member")"
  case "$name" in
    bevy*) bevy_packages=$((bevy_packages + 1)) ;;
  esac
done

printf 'workspace_members=%s\n' "${#members[@]}"
printf 'workspace_default_members=%s\n' "${#default_paths[@]}"
printf 'workspace_default_member_names=%s\n' "$default_names"
printf 'bevy_workspace_packages=%s\n' "$bevy_packages"
if [[ "$missing_members" -gt 0 ]]; then
  printf 'missing_workspace_members=%s\n' "$missing_members"
fi

# ---------------------------------------------------------------------------
# Manifest boundary: member manifests must not declare bevy-prefixed deps.
# ---------------------------------------------------------------------------
printf '\n[direct Prism-package Bevy dependencies]\n'
direct_manifest_violations=0
for member in "${members[@]}"; do
  member_manifest="$ROOT/$member/Cargo.toml"
  [[ -f "$member_manifest" ]] || continue
  matches="$(grep -nE '^[[:space:]]*bevy[A-Za-z0-9_]*[[:space:]]*=' "$member_manifest" 2>/dev/null || true)"
  if [[ -n "$matches" ]]; then
    deps="$(printf '%s\n' "$matches" \
      | sed -E 's/^[0-9]+:[[:space:]]*//; s/[[:space:]]*=.*$//' \
      | sort -u | paste -sd ',' -)"
    name="$(package_name "$ROOT/$member")"
    printf '%s: %s\n' "${name:-$member}" "$deps"
    direct_manifest_violations=$((direct_manifest_violations + 1))
  fi
done
if [[ "$direct_manifest_violations" -eq 0 ]]; then
  printf 'ok: no workspace member manifest declares a bevy-prefixed dependency\n'
fi

# ---------------------------------------------------------------------------
# Source boundary: member sources must not reference Bevy.
# ---------------------------------------------------------------------------
rs_pattern='^[[:space:]]*(pub([[:space:]]*\([^)]*\))?[[:space:]]+)?use[[:space:]]+bevy|^[[:space:]]*extern[[:space:]]+crate[[:space:]]+bevy|^[[:space:]]*bevy_[A-Za-z0-9_]+::|^[[:space:]]*bevy::'
wesl_pattern='^[[:space:]]*import[[:space:]]+bevy|^[[:space:]]*bevy_[A-Za-z0-9_]+::|^[[:space:]]*bevy::'
prune_args=(-name fixtures -o -name target -o -name .git)

member_rs_files=0
if [[ "${#member_dirs[@]}" -gt 0 ]]; then
  member_rs_files="$(find "${member_dirs[@]}" \
    \( "${prune_args[@]}" \) -prune -o \
    -type f -name '*.rs' -print | wc -l | tr -d ' ')"
fi

printf '\n[production source references]\n'
source_import_violations=0
source_reference_files=0
source_reference_matches=0
if [[ "${#member_dirs[@]}" -gt 0 ]]; then
  rs_matches="$(grep -rnE --include='*.rs' \
    --exclude-dir=fixtures --exclude-dir=target --exclude-dir=.git \
    "$rs_pattern" "${member_dirs[@]}" 2>/dev/null || true)"
  wesl_matches="$(grep -rnE --include='*.wesl' \
    --exclude-dir=fixtures --exclude-dir=target --exclude-dir=.git \
    "$wesl_pattern" "${member_dirs[@]}" 2>/dev/null || true)"
  matches="$(printf '%s\n%s\n' "$rs_matches" "$wesl_matches" | sed '/^$/d' | sort -u)"
  if [[ -n "$matches" ]]; then
    source_reference_files="$(printf '%s\n' "$matches" | cut -d: -f1 | sort -u | wc -l | tr -d ' ')"
    source_reference_matches="$(printf '%s\n' "$matches" | wc -l | tr -d ' ')"
    printf '%s\n' "$matches"
    source_import_violations="$source_reference_files"
  fi
fi
if [[ "$source_import_violations" -eq 0 ]]; then
  printf 'ok: no workspace member source references Bevy\n'
fi

printf '\n[member source reference summary]\n'
printf 'rust_files=%s\n' "$member_rs_files"
printf 'files_with_bevy_tokens=%s\n' "$source_reference_files"
printf 'bevy_token_matches=%s\n' "$source_reference_matches"

# ---------------------------------------------------------------------------
# Default production boundary: the default member is not a Bevy package.
# ---------------------------------------------------------------------------
printf '\n[default production boundary]\n'
if [[ "$default_names" == *bevy* ]]; then
  printf 'violation: the workspace default member is a Bevy package (%s)\n' "$default_names"
  default_boundary_violation=1
else
  printf 'ok: no workspace default member name contains bevy\n'
  default_boundary_violation=0
fi

if [[ "$MODE" == "report" ]]; then
  exit 0
fi

violations=0
if [[ "$direct_manifest_violations" -gt 0 ]]; then
  printf '\nstrict failure: Prism production manifests still declare Bevy dependencies\n' >&2
  violations=$((violations + direct_manifest_violations))
fi
if [[ "$source_import_violations" -gt 0 ]]; then
  printf '\nstrict failure: the production source boundary still references Bevy\n' >&2
  violations=$((violations + source_import_violations))
fi
if [[ "$default_boundary_violation" -gt 0 ]]; then
  printf '\nstrict failure: the workspace default production member is still Bevy\n' >&2
  violations=$((violations + default_boundary_violation))
fi
if [[ "$missing_members" -gt 0 ]]; then
  printf '\nstrict failure: workspace members declared in Cargo.toml are missing on disk\n' >&2
  violations=$((violations + missing_members))
fi

if [[ "$violations" -gt 0 ]]; then
  exit 1
fi

printf '\nstrict result: Prism production boundary is free of direct Bevy dependencies/imports\n'

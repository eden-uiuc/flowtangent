#!/usr/bin/env python3
"""Audits registered FlowTangent Modules against FT's custom docstring specification."""

import dataclasses
import inspect
import re
import sys
from pathlib import Path
from types import ModuleType

import flowtangent as ft


def _populate_full_registry(pkg: ModuleType, visited: set[str] | None = None) -> None:
    """Recursively triggers all `_LAZY_EXPORTS` so `FLOWTANGENT_REGISTRY` is 100% populated."""
    if visited is None:
        visited = set()
    if pkg.__name__ in visited:
        return
    visited.add(pkg.__name__)

    lazy_map: dict[str, tuple[str, str | None]] = getattr(pkg, "_LAZY_EXPORTS", {})
    for export_name, (_, attr_name) in lazy_map.items():
        val = getattr(pkg, export_name)
        if attr_name is None and isinstance(val, ModuleType):
            _populate_full_registry(val, visited)


def _extract_documented_attributes(doc: str) -> set[str]:
    """Extracts field names documented under a Google-style `Attributes:` block."""
    match = re.search(r"(?:^|\n)Attributes:\s*\n((?:[ \t]+.+\n?)+)", doc)
    if not match:
        return set()
    block = match.group(1)
    # Matches indented `field_name:` or `field_name (type):` lines
    return set(re.findall(r"^[ \t]{2,8}([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?:", block, re.MULTILINE))

# Subtrees of ft.Module that implement mathematical models/algorithms requiring provenance
ALGORITHMIC_BASES = {"Surrogate", "Kernel", "Manifold"}

_REF_BLOCK_RE = re.compile(r"(?:^|\n)References:\s*\n((?:[ \t]+.+\n?)+)")
_CITATION_SIGNAL_RE = re.compile(r"(https?://|doi\.org|arxiv\.org|\((?:19|20)\d{2}[a-z]?\))", re.IGNORECASE)


def _requires_references(cls: type, doc: str) -> bool:
    """True if class documents governing equations or inherits from an algorithmic base class."""
    if "### Mathematical Formulation" in doc:
        return True
    mro_names = {c.__name__ for c in cls.__mro__}
    return bool(mro_names & ALGORITHMIC_BASES)

def audit_registry_docstrings(
    filter_files: set[Path] | None = None,
    require_examples: bool = True,
) -> list[str]:
    _populate_full_registry(ft)
    errors: list[str] = []

    for cls_name, cls in sorted(ft.utils.base.FLOWTANGENT_REGISTRY.items()):
        src_file = inspect.getsourcefile(cls)
        if src_file is None:
            continue
        filepath = Path(src_file).resolve()

        # If caller passed specific files (e.g. from `git diff`), check only classes in those files
        if filter_files is not None and filepath not in filter_files:
            continue

        rel_path = filepath.relative_to(Path.cwd()) if filepath.is_relative_to(Path.cwd()) else filepath
        _, lineno = inspect.getsourcelines(cls)

        # Use cls.__doc__ directly (not inspect.getdoc, which falls back to parent class docstrings!)
        raw_doc = cls.__dict__.get("__doc__")
        if not raw_doc or not raw_doc.strip():
            errors.append(f"{rel_path}:{lineno}: FT001 Registered Module `{cls_name}` is missing its own docstring.")
            continue

        doc = inspect.cleandoc(raw_doc)

        # 1. Check public Equinox / dataclass fields declared directly on `cls` (or inherited undocumented ones)
        own_annotations = cls.__dict__.get("__annotations__", {})
        pub_fields = [
            f.name
            for f in dataclasses.fields(cls)
            if f.name in own_annotations and not f.name.startswith("_")
        ]

        if pub_fields:
            if "Attributes:" not in doc:
                errors.append(
                    f"{rel_path}:{lineno}: FT002 `{cls_name}` defines fields {pub_fields} "
                    f"but has no `Attributes:` block (breaks MkDocs/Griffe field table)."
                )
            else:
                documented = _extract_documented_attributes(doc)
                missing = [f for f in pub_fields if f not in documented]
                if missing:
                    errors.append(
                        f"{rel_path}:{lineno}: FT003 `{cls_name}` is missing field(s) {missing} in `Attributes:`."
                    )

        # 2. Check `### Usage Example` on concrete (non-abstract) public Modules
        is_abstract = inspect.isabstract(cls) or bool(getattr(cls, "__abstractmethods__", False))
        if require_examples and not is_abstract and "### Usage Example" not in doc:
            errors.append(f"{rel_path}:{lineno}: FT004 Concrete Module `{cls_name}` is missing `### Usage Example`.")

        # 3. Catch unescaped LaTeX control chars (`\theta` -> TAB, `\frac` -> FormFeed, `\beta` -> Backspace)
        if ("$$" in doc or "$" in doc) and any(ch in raw_doc for ch in ("\t", "\f", "\b", "\x07")):
            errors.append(
                f"{rel_path}:{lineno}: FT005 `{cls_name}` has corrupted LaTeX escapes (\\t/\\f/\\b); use raw `r\"\"\"`!"
            )

        # 4. Require `References:` on mathematical / algorithmic concrete modules (no `None` boilerplate!)
        ref_match = _REF_BLOCK_RE.search(doc)
        if not is_abstract and _requires_references(cls, doc) and ref_match is None:
            errors.append(
                f"{rel_path}:{lineno}: FT006 Algorithmic/math Module `{cls_name}` "
                f"requires a `References:` section citing paper DOI/arXiv or upstream code."
            )

        # 5. Validate `References:` formatting whenever present (catch empty/TODO stubs or missing year/URL)
        if ref_match is not None:
            ref_body = ref_match.group(1).strip()
            if ref_body.lower() in {"none", "n/a", "todo", "tbd"} or not _CITATION_SIGNAL_RE.search(ref_body):
                errors.append(
                    f"{rel_path}:{lineno}: FT007 `{cls_name}` `References:` section must include "
                    f"a valid citation year `(YYYY)` or URL/DOI (avoid stubbing with 'None'/'TODO')."
                )

    return errors


if __name__ == "__main__":
    raw_args = sys.argv[1:]
    gh_format = "--github" in raw_args
    path_args = [a for a in raw_args if a != "--github"]

    cli_files = {Path(p).resolve() for p in path_args if Path(p).exists()} or None
    violations = audit_registry_docstrings(filter_files=cli_files)

    for v in violations:
        if gh_format:
            # v is formatted as "path/to/file.py:42: FT002 message..."
            loc_path, loc_line, msg = v.split(":", 2)
            print(f"::error file={loc_path},line={loc_line}::{msg.strip()}")
        else:
            print(v)

    print(
        f"\nFT Registry Docstring Audit: {len(violations)} issue(s) "
        f"across {len(ft.utils.base.FLOWTANGENT_REGISTRY)} registered Modules."
    )
    sys.exit(1 if violations else 0)

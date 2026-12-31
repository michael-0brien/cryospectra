"""Griffe extension for cryospectra's API pages.

- A link to the source of every documented object.
- No abstract classes in signatures: an annotation naming an abstract class (`Abstract...`)
  is shown as the union of its concrete subclasses in cryospectra, which is what a reader can
  actually pass. The code keeps the abstract type, for static typing.
- Parameter tables: docstrings written with `**Arguments:**` and `**Returns:**` sections
  (bullets like ``- `a`, `b`: ...``) are converted to Google-style sections, which
  mkdocstrings renders as tables with types from the signature.
- "Read with": each documented class lists the documented functions whose first parameter
  accepts it, found from annotations (overloads included), with links.

Source links are adapted from cryoJAX's API extension, itself adapted from hippogriffe
(https://github.com/patrick-kidger/hippogriffe, Apache-2.0). Links point at the commit
the documentation is built from, or at `ref` outside a git checkout.
"""

import os
import pathlib
import re
import subprocess
from typing import Any

import griffe


KEY = "cryospectra_docs"
_DIRECTIVE = re.compile(r"^[ \t]*:::[ \t]+(cryospectra\.\S+)", re.M)
_BULLET = re.compile(r"^- ((?:`[^`]+`(?:, )?)+)\s*:\s*(.*)$")


class CryospectraDocs(griffe.Extension):
    def __init__(self, repo_url: str, ref: str = "main", docs_dir: str = "docs"):
        self.repo_url = repo_url.rstrip("/")
        self.ref = ref
        self.docs_dir = pathlib.Path(docs_dir)

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        if pkg.name != "cryospectra" or not isinstance(pkg.filepath, pathlib.Path):
            return
        package_dir = pkg.filepath.parent
        toplevel, ref = _checkout(package_dir) or (package_dir.parent.parent, self.ref)
        objects = list(_walk(pkg))
        for obj in objects:
            url = _source_url(obj, toplevel, f"{self.repo_url}/blob/{ref}")
            if url is not None:
                obj.extra[KEY]["url"] = url
        concrete = _concrete_subclasses([o for o in objects if o.is_class])
        for obj in objects:
            if obj.is_function:
                _replace_abstract(obj, concrete)
            for target in (obj, *_overloads(obj)):
                if target.docstring is not None:
                    target.docstring.value = to_google(target.docstring.value)
        documented = _documented(self.docs_dir, pkg)
        _add_read_with(documented)


def _checkout(directory: pathlib.Path) -> tuple[pathlib.Path, str] | None:
    """The repository's top level and current commit, or None outside a git checkout."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(directory), *args]
        return subprocess.run(command, capture_output=True, check=True, text=True).stdout.strip()

    try:
        return pathlib.Path(git("rev-parse", "--show-toplevel")), git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_url(obj: griffe.Object, toplevel: pathlib.Path, blob_url: str) -> str | None:
    if obj.lineno is None or obj.endlineno is None or not isinstance(obj.filepath, pathlib.Path):
        return None
    try:
        path = obj.filepath.resolve().relative_to(toplevel.resolve())
    except ValueError:
        return None
    return f"{blob_url}/{path.as_posix()}#L{obj.lineno}-L{obj.endlineno}"


def _walk(obj: griffe.Object):
    for member in obj.members.values():
        if member.is_alias:
            continue
        yield member
        if member.is_module or member.is_class:
            yield from _walk(member)


def _concrete_subclasses(classes: list[griffe.Object]) -> dict[str, str]:
    """For each abstract class (named `Abstract...`), its concrete subclasses, as one union."""
    abstract = {c.path: c for c in classes if c.name.startswith("Abstract")}
    found: dict[str, list[str]] = {path: [] for path in abstract}
    for cls in classes:
        if cls.name.startswith("Abstract"):
            continue
        for base in getattr(cls, "bases", []):
            path = base.canonical_path if isinstance(base, griffe.Expr) else str(base)
            if path in found:
                found[path].append(cls.name)
    return {path: " | ".join(names) for path, names in found.items() if names}


def _replace_abstract(function: griffe.Object, concrete: dict[str, str]) -> None:
    def shown(annotation):
        if isinstance(annotation, griffe.Expr) and annotation.canonical_path in concrete:
            return concrete[annotation.canonical_path]
        return annotation

    for parameter in function.parameters:
        parameter.annotation = shown(parameter.annotation)
    function.returns = shown(function.returns)


def to_google(text: str) -> str:
    """Rewrite `**Arguments:**` bullet lists and `**Returns:**` paragraphs as Google-style
    `Args:` and `Returns:` sections; leave everything else as it is."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "**Arguments:**":
            items, i = _bullets(lines, i + 1)
            if items:
                out.append("Args:")
                for names, description in items:
                    for name in names:
                        out.append(f"    {name}: {description}")
                continue
        if line.startswith("**Returns:**"):
            paragraph = [line[len("**Returns:**") :].strip()]
            i += 1
            while i < len(lines) and lines[i].strip():
                paragraph.append(lines[i].strip())
                i += 1
            out += ["Returns:", "    " + " ".join(p for p in paragraph if p)]
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _bullets(lines: list[str], i: int) -> tuple[list[tuple[list[str], str]], int]:
    """Parse ``- `a`, `b`: text`` bullets (with indented continuations) from line `i`."""
    items: list[tuple[list[str], str]] = []
    while i < len(lines) and not lines[i].strip():
        i += 1
    while i < len(lines):
        match = _BULLET.match(lines[i])
        if match is None:
            break
        names = re.findall(r"`([^`]+)`", match.group(1))
        description = [match.group(2).strip()]
        i += 1
        while i < len(lines) and lines[i].startswith("  ") and lines[i].strip():
            description.append(lines[i].strip())
            i += 1
        items.append((names, " ".join(d for d in description if d)))
        # a blank line between two bullets continues the list
        while i + 1 < len(lines) and not lines[i].strip() and _BULLET.match(lines[i + 1]):
            i += 1
    return items, i


Documented = dict[str, tuple[str, str, griffe.Object]]


def _documented(docs_dir: pathlib.Path, pkg: griffe.Module) -> Documented:
    """Canonical path -> (identifier, page, object), for every `::: cryospectra...` in the docs."""
    found: Documented = {}
    for path in sorted(docs_dir.rglob("*.md")):
        page = path.relative_to(docs_dir).with_suffix("").as_posix()
        for identifier in _DIRECTIVE.findall(path.read_text()):
            obj = _resolve(pkg, identifier)
            if obj is not None:
                found.setdefault(obj.path, (identifier, page, obj))
    return found


def _resolve(pkg: griffe.Module, identifier: str) -> griffe.Object | None:
    obj = pkg
    for part in identifier.split(".")[1:]:
        try:
            obj = obj.members[part]
            obj = obj.final_target if obj.is_alias else obj
        except (KeyError, griffe.AliasResolutionError, griffe.CyclicAliasError):
            return None
    return obj


def _first_annotations(function: griffe.Object) -> list:
    """The annotation of the first parameter (after `self`), from the function and its overloads."""
    out = []
    for f in (function, *_overloads(function)):
        parameters = [p for p in f.parameters if p.name not in ("self", "cls")]
        if parameters and parameters[0].annotation is not None:
            out.append(parameters[0].annotation)
    return out


def _mentions(annotation, cls: griffe.Object) -> bool:
    if isinstance(annotation, str):
        return cls.name in re.findall(r"\w+", annotation)
    for part in annotation.iterate(flat=True):
        if isinstance(part, griffe.ExprName) and part.canonical_path == cls.path:
            return True
    return False


def _href(from_page: str, to_page: str, identifier: str) -> str:
    """A link from one page to an object on another, written as in Markdown: relative to
    the source file, which Zensical turns into the site's URL."""
    if from_page == to_page:
        return f"#{identifier}"
    relative = os.path.relpath(f"{to_page}.md", os.path.dirname(from_page) or ".")
    return f"{relative.replace(os.sep, '/')}#{identifier}"


def _add_read_with(documented: Documented) -> None:
    functions = [(i, p, o) for i, p, o in documented.values() if o.is_function]
    for _, class_page, cls in (v for v in documented.values() if v[2].is_class):
        links = [
            {"name": identifier.rsplit(".", 1)[-1], "href": _href(class_page, page, identifier)}
            for identifier, page, function in functions
            if any(_mentions(a, cls) for a in _first_annotations(function))
        ]
        if links:
            cls.extra[KEY]["read_with"] = links


def _overloads(obj: griffe.Object) -> list:
    """A function's typing overloads. (On a class, Griffe's `overloads` maps member names to
    theirs, so only functions are asked.)"""
    overloads = getattr(obj, "overloads", None) if obj.is_function else None
    return list(overloads) if isinstance(overloads, list) else []

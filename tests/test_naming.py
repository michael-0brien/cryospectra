"""The naming convention of the source.

A module-level name without a leading underscore is imported from its module elsewhere in the
package (by `cryospectra/__init__.py` for the public API, or by a sibling module); a name with
one is used only in its own module. Helpers shared between modules live in `_internal.py` and
`_engines/internal.py`, whose names need no importer. TypeVars are exempt.
"""

import ast
import pathlib


SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "cryospectra"


def _module_name(path: pathlib.Path) -> str:
    parts = list(path.relative_to(SRC.parent).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _definitions(tree: ast.Module) -> dict[str, int]:
    names = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names[node.name] = node.lineno
        elif isinstance(node, ast.Assign):
            call = node.value
            if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "TypeVar":
                continue
            names.update({t.id: node.lineno for t in node.targets if isinstance(t, ast.Name)})
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = node.lineno
    return names


def _imports(module: str, is_package: bool, tree: ast.Module, modules) -> set[tuple[str, str]]:
    """(module, name) for every name this module takes from another one."""
    found, aliases = set(), {}
    package = module if is_package else module.rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = ".".join(package.split(".")[: len(package.split(".")) - node.level + 1])
            target = base + ("." + node.module if node.module else "")
        else:
            target = node.module or ""
        for alias in node.names:
            if f"{target}.{alias.name}" in modules:  # `from . import module`
                aliases[alias.asname or alias.name] = f"{target}.{alias.name}"
            else:
                found.add((target, alias.name))
    for node in ast.walk(tree):  # `module.name`, after `from . import module`
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in aliases:
                found.add((aliases[node.value.id], node.attr))
    return found


def test_underscores_mark_names_used_only_in_their_module():
    paths = {_module_name(p): p for p in SRC.rglob("*.py")}
    trees = {m: ast.parse(p.read_text()) for m, p in paths.items()}
    imported = {
        (target, name, m)
        for m, tree in trees.items()
        for target, name in _imports(m, paths[m].name == "__init__.py", tree, paths)
    }
    problems = []
    for m, tree in trees.items():
        if paths[m].name == "__init__.py":
            continue
        shared = m.rsplit(".", 1)[-1] in ("internal", "_internal")
        package = m.rsplit(".", 1)[0]
        for name, line in _definitions(tree).items():
            users = {u for t, a, u in imported if a == name and u != m and t in (m, package)}
            where = f"{paths[m].relative_to(SRC.parent)}:{line} `{name}`"
            if name.startswith("_") and users:
                problems.append(f"{where} has an underscore but is imported by {sorted(users)}")
            if not name.startswith("_") and not users and not shared:
                problems.append(f"{where} is used only in its module: add an underscore")
    assert not problems, "\n".join(problems)

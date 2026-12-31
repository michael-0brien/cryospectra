"""Build the example pages: each Jupytext script in docs/examples (`name.py`, percent format) is
executed into a notebook (`name.ipynb`, offered for download) and converted to a Markdown page
(`name.md`) with its figures, for Zensical, which does not run notebooks itself.

A notebook is executed again only when it is missing or older than its script. Code cells are
collapsed behind "Show code", except those tagged `show-code` (`# %% tags=["show-code"]`): the
few lines a reader should see, such as the library calls an example is about.

    python scripts/convert_notebooks.py            # every example
    python scripts/convert_notebooks.py parity     # some of them
"""

import pathlib
import re
import sys
import textwrap

import jupytext
import nbformat
from nbclient import NotebookClient
from nbconvert import MarkdownExporter


EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "docs" / "examples"
SHOWN = "#@show-code\n"  # marks a cell to keep open, through the Markdown export


def execute(script: pathlib.Path) -> pathlib.Path:
    """The executed notebook of `script`, run again if missing or older than it."""
    notebook_path = script.with_suffix(".ipynb")
    if notebook_path.exists() and notebook_path.stat().st_mtime >= script.stat().st_mtime:
        return notebook_path
    notebook = jupytext.read(script)
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    NotebookClient(
        notebook, timeout=1800, resources={"metadata": {"path": str(EXAMPLES)}}
    ).execute()
    nbformat.write(notebook, notebook_path)
    print(f"{script.name}: executed")
    return notebook_path


def fence_outputs(body: str) -> str:
    """Printed output, which the exporter indents, as fenced text: indented, it would be read as
    part of the collapsed code block before it and hidden with it."""

    def fenced(match: re.Match) -> str:
        if not match.group(1).strip():  # blank lines, not output
            return "\n\n"
        return "\n\n```text\n" + textwrap.dedent(match.group(1)) + "```\n"

    return re.sub(r"\n\n((?:    .*\n)+)", fenced, body)


def collapse_code(body: str) -> str:
    """Put each code cell in a collapsed block, so a page reads as text and figures; the code
    is one click away (`pymdownx.details`). Cells marked to stay open are left as they are."""

    def collapsed(match: re.Match) -> str:
        if match.group(0).startswith("```python\n" + SHOWN):
            return match.group(0).replace(SHOWN, "", 1)
        block = textwrap.indent(match.group(0), "    ")
        return f'\n??? example "Show code"\n\n{block}\n'

    return re.sub(r"```python\n.*?\n```", collapsed, body, flags=re.S)


def download_link(body: str, name: str) -> str:
    """A link to the executed notebook, under the page's title."""
    link = f"[Download this example as a notebook]({name}.ipynb){{ .md-button }}"
    return re.sub(
        r"^(# .+\n)", lambda m: m.group(1) + "\n" + link + "\n", body, count=1, flags=re.M
    )


def convert(script: pathlib.Path) -> None:
    notebook = nbformat.read(execute(script), as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code" and "show-code" in cell.metadata.get("tags", []):
            cell.source = SHOWN + cell.source
    body, resources = MarkdownExporter().from_notebook_node(
        notebook, resources={"output_files_dir": f"{script.stem}_files"}
    )
    for name, data in resources.get("outputs", {}).items():
        target = EXAMPLES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    page = download_link(collapse_code(fence_outputs(body)), script.stem)
    (EXAMPLES / f"{script.stem}.md").write_text(page)
    print(f"{script.name} -> {script.stem}.md ({len(resources.get('outputs', {}))} figures)")


if __name__ == "__main__":
    names = sys.argv[1:]
    for script in sorted(EXAMPLES.glob("*.py")):
        if not names or script.stem in names:
            convert(script)

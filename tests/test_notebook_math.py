"""Notebook Markdown follows the dollar-delimited math convention used by VS Code."""
import json
from pathlib import Path


def test_notebooks_use_portable_math_delimiters():
    notebooks = Path(__file__).resolve().parents[1] / "notebooks"
    for path in notebooks.rglob("*.ipynb"):
        document = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(document["cells"]):
            if cell["cell_type"] != "markdown":
                continue
            source = "".join(cell["source"])
            # Only *standalone* \[ and \] are display-math delimiters;
            # do not confuse LaTeX aligned line-spacing commands \\[5pt].
            for line in source.splitlines():
                assert line.strip() not in (r"\[", r"\]"), (
                    f"{path.name}: Markdown cell {index} uses \\[...\\]; "
                    "use $$...$$ for displayed equations."
                )
            for delimiter in (r"\(", r"\)"):
                assert delimiter not in source, (
                    f"{path.name}: Markdown cell {index} uses {delimiter!r}; "
                    "use $...$ for inline equations."
                )

"""Code inlined in the docs must stay identical to the runnable files in examples/."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# (doc page, example file, section between `--8<-- [start:name]` and `[end:name]`, or None for the whole file)
INLINED = [
    ("docs/quickstart.md", "examples/quickstart.py", None),
    ("docs/benchmarks/extending.md", "examples/bench_plugin.py", "task"),
    ("docs/benchmarks/extending.md", "examples/bench_plugin.py", "scenario"),
]


def _section(path: Path, name):
    text = path.read_text().rstrip("\n")
    if name is None:
        return text
    match = re.search(rf"\[start:{name}\][^\n]*\n(.*?)\n[^\n]*\[end:{name}\]", text, re.S)
    assert match, f"{path} has no section {name!r}"
    return match.group(1)


@pytest.mark.parametrize("doc, example, name", INLINED)
def test_docs_code_matches_example(doc, example, name):
    blocks = re.findall(r"```python\n(.*?)\n```", (ROOT / doc).read_text(), re.S)
    assert _section(ROOT / example, name) in blocks, (
        f"{doc} no longer has the code of {example}{':' + name if name else ''}; copy it into the page again")

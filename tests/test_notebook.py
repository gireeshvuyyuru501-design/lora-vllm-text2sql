import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_and_serve_colab.ipynb"


def cells():
    return json.loads(NOTEBOOK.read_text())["cells"]


def test_notebook_has_no_outputs_or_secrets():
    for cell in cells():
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    text = NOTEBOOK.read_text().lower()
    assert "hf_" not in text and "api_key=" not in text.replace(" ", "")


@pytest.mark.skipif(importlib.util.find_spec("nbformat") is None, reason="nbformat not installed")
def test_notebook_is_valid_nbformat():
    import nbformat

    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))


def test_every_module_and_script_the_notebook_calls_exists():
    source = "\n".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")
    modules = set(re.findall(r"-m (lorasql\.\w+)", source))
    assert {"lorasql.data_gen", "lorasql.train_lora", "lorasql.eval_model", "lorasql.benchmark"} <= modules
    for module in modules:
        assert (ROOT / "src" / (module.replace(".", "/") + ".py")).exists(), module
    for script in re.findall(r"scripts/[\w.]+", source):
        assert (ROOT / script).exists(), script
    for requirements in re.findall(r"-r ([\w.-]+)", source):
        assert (ROOT / requirements).exists(), requirements


def test_cli_flags_used_in_the_notebook_exist_in_the_scripts():
    import subprocess
    import sys

    source = "\n".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")
    for module in ("lorasql.eval_model", "lorasql.benchmark", "lorasql.data_gen"):
        help_text = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True, cwd=ROOT,
                                   env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}).stdout
        for line in source.splitlines():
            if f"-m {module}" in line:
                for flag in re.findall(r"(--[a-z][a-z-]+)", line):
                    assert flag in help_text, f"{flag} is not an option of {module}"

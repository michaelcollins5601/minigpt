import ast
import subprocess
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path


def test_package_dependencies():
    root = Path(__file__).resolve().parents[2] / "src" / "minigpt"
    edges = TopologicalSorter()
    for path in root.rglob("*.py"):
        package = "minigpt." + ".".join(path.parent.relative_to(root).parts)
        owner = package.split(".")[1]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                targets = [resolve_name("." * node.level + (node.module or ""), package)]
            elif isinstance(node, ast.Import):
                targets = [item.name for item in node.names]
            else:
                continue
            for target in targets:
                assert target.split(".")[0] not in {"web", "fastapi", "azure"}
                if target.startswith("minigpt."):
                    dependency = target.split(".")[1]
                    if owner != dependency:
                        assert owner != "contracts" and dependency != "entrypoints"
                        if owner in ("data", "models", "adapters"):
                            assert dependency == "contracts"
                        if owner in ("engine", "inference"):
                            assert dependency in {"contracts", "models", "data"}
                        edges.add(owner, dependency)
    edges.prepare()  # Raises CycleError if a new import creates a cycle.


def test_imports_offline_and_without_optional_modules(tmp_path):
    code = """
import sys
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise RuntimeError(event)
sys.addaudithook(audit)
import minigpt.entrypoints.preflight
import minigpt.adapters.fakes
import minigpt.inference.bundle
assert not {'torch','tokenizers','azure','fastapi','web'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True, cwd=tmp_path)
    assert not list(tmp_path.iterdir())

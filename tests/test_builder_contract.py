"""Enforce the builder contract in AGENTS.md.

Run-time decisions (which object, which arm, which strategy) belong to the
model driving the station. These checks stop new code from baking them in.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Packages where new general code lives, one per layer (see AGENTS.md).
LAYER_PACKAGES = ("perception", "world", "skills", "motion", "safety", "memory", "eval", "harness")

# Distinctive names of physical objects that have been on the table. Add new
# ones as they appear. Common words such as "Build" or "Principles" would match
# ordinary code, so they stay out of this list.
KNOWN_OBJECT_TERMS = ("catch-22", "catch_22", "catch22")

SIDE_OR_OBJECT_MODULE = re.compile(r"(^|_)(left|right|book|catch|catch22)(_|$)")
SIDE_NAME = re.compile(r"(^|_)(left|right)(_|$)")

# The kit started clean: no module is grandfathered in. Do not add to this.
LEGACY_SPECIFIC_MODULES = frozenset()


def snake(name):
    """CamelCase and snake_case names in one lowercase form."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def specific_top_level_modules(root=ROOT):
    return {path.stem for path in root.glob("*.py") if SIDE_OR_OBJECT_MODULE.search(path.stem)}


def contract_violations(source, filename="<source>"):
    """Known object names anywhere in the source, and side-named functions or classes."""
    violations = []
    lowered = source.lower()
    for term in KNOWN_OBJECT_TERMS:
        if term in lowered:
            violations.append(f"{filename}: names the object '{term}'. Objects are chosen at run time.")
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and SIDE_NAME.search(snake(node.name)):
            violations.append(f"{filename}:{node.lineno}: '{node.name}' is named for one side. Take a hand parameter instead.")
    return violations


def layer_sources(root=ROOT, packages=LAYER_PACKAGES):
    for package in packages:
        folder = root / package
        if folder.is_dir():
            yield from sorted(folder.rglob("*.py"))


def top_level_imports(path):
    """Absolute top-level module names imported anywhere in a file."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def test_agents_contract_is_present():
    assert (ROOT / "AGENTS.md").is_file()


def test_no_new_side_or_object_top_level_modules():
    new = sorted(specific_top_level_modules() - LEGACY_SPECIFIC_MODULES)
    assert not new, (
        f"New top-level modules named for a side or an object: {new}. "
        "Put general code in a layer package and pass the hand or object as a parameter (AGENTS.md)."
    )


def test_layer_packages_follow_contract():
    violations = []
    for path in layer_sources():
        violations += contract_violations(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)))
    assert not violations, "\n".join(violations)


def test_only_eval_holds_scripted_task_sequences():
    """Scripted baselines live in eval/. No run-time layer may import them."""
    offenders = [str(path.relative_to(ROOT))
                 for path in layer_sources(packages=[p for p in LAYER_PACKAGES if p != "eval"])
                 if "eval" in top_level_imports(path)]
    assert not offenders, f"Layer packages importing eval/: {offenders}"



def test_checker_flags_object_names_and_side_named_code():
    source = "def grasp_catch22():\n    pass\n\ndef left_reach():\n    pass\n\nclass RightGripper:\n    pass\n"
    found = contract_violations(source)
    assert len(found) == 3
    assert any("catch22" in v for v in found)
    assert any("left_reach" in v for v in found)
    assert any("RightGripper" in v for v in found)


def test_checker_accepts_general_skills():
    source = (
        "def grasp(hand, target):\n"
        "    '''Close the given hand on the target.'''\n"
        "    return hand in ('left', 'right')\n\n"
        "def brightness_check(image):\n"
        "    return image.mean()\n\n"
        "class HandState:\n"
        "    pass\n"
    )
    assert contract_violations(source) == []

"""
Complexity Analyzer (tree-sitter-backed, single repo) - exact multi-module +
size/complexity metrics

Single-repo counterpart to complexity_analyzer_cldk_single_folder.py, backed
by tree-sitter instead of cldk: parses Java source directly with
tree-sitter-java rather than shelling out to cldk's Java/WALA analysis jar.
No JVM subprocess, no `pip install cldk` — just `pip install tree-sitter
tree-sitter-java`, both pure wheels.

Cyclomatic complexity is computed here from the grammar directly (McCabe:
1 + one per decision point — if/for/while/do/catch/case/ternary/&&/||),
rather than read off a field cldk's analyzer already populates. Multi-module
detection is unchanged from the cldk version: parses pom.xml /
settings.gradle directly, since neither cldk nor tree-sitter expose build
topology and XML/declared-includes parsing is already exact by construction.

Requires: `pip install tree-sitter tree-sitter-java`. If either is not
importable, this module raises RuntimeError rather than silently falling
back — use complexity_analyzer.py (the stdlib-only regex version) for a
guaranteed-degrade, zero-dependency path instead.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import xml.etree.ElementTree as ET
import re

try:
    import tree_sitter_java
    from tree_sitter import Language, Parser
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

logger = logging.getLogger(__name__)

_EXCLUDED_DIR_NAMES = {
    ".git", ".svn", ".hg",
    "target", "build", "out", "bin",
    "node_modules", ".gradle", ".mvn", ".idea", ".vscode",
    "__pycache__",
}

_TYPE_DECL_NODE_TYPES = {
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "annotation_type_declaration",
}
_METHOD_DECL_NODE_TYPES = {"method_declaration", "constructor_declaration"}

# McCabe cyclomatic complexity: start at 1 per method, +1 per decision point.
_DECISION_NODE_TYPES = {
    "if_statement",
    "for_statement",
    "while_statement",
    "do_statement",
    "catch_clause",
    "switch_label",       # one per `case`; `default` also matches but is
                           # excluded below since it isn't a branch choice
    "ternary_expression",
}
_SHORT_CIRCUIT_OPERATORS = {"&&", "||"}


def _is_excluded_dir(dirname: str) -> bool:
    return dirname in _EXCLUDED_DIR_NAMES or dirname.startswith(".")


def iter_java_files(repo_path: Path):
    """Yield every .java file under repo_path, skipping build/vcs dirs."""
    stack = [repo_path]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            continue
        for entry in entries:
            if entry.is_dir():
                if not _is_excluded_dir(entry.name):
                    stack.append(entry)
            elif entry.is_file() and entry.suffix == ".java":
                yield entry


def detect_maven_modules(repo_path: Path) -> List[str]:
    """Parse <modules><module>...</module></modules> from a root pom.xml."""
    pom_path = repo_path / "pom.xml"
    if not pom_path.exists():
        return []
    try:
        tree = ET.parse(pom_path)
        root = tree.getroot()
    except ET.ParseError as e:
        logger.warning(f"Failed to parse {pom_path}: {e}")
        return []

    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    modules_el = root.find(f"{ns}modules")
    if modules_el is None:
        return []
    return [m.text.strip() for m in modules_el.findall(f"{ns}module") if m.text and m.text.strip()]


def detect_gradle_modules(repo_path: Path) -> List[str]:
    """Parse `include(...)` statements from settings.gradle[.kts]."""
    settings_path = repo_path / "settings.gradle"
    if not settings_path.exists():
        settings_path = repo_path / "settings.gradle.kts"
    if not settings_path.exists():
        return []

    try:
        content = settings_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    is_kts = settings_path.name.endswith(".kts")
    modules = []
    if is_kts:
        for match in re.finditer(r"include\s*\(\s*['\"]([^'\"]+)['\"]\s*\)", content):
            modules.append(match.group(1))
    else:
        for match in re.finditer(r"include\s+((?:['\"][^'\"]+['\"]\s*,?\s*)+)", content):
            modules.extend(re.findall(r"['\"]([^'\"]+)['\"]", match.group(1)))

    seen = set()
    deduped = []
    for m in modules:
        if m not in seen:
            seen.add(m)
            deduped.append(m)
    return deduped


def _get_parser() -> "Parser":
    lang = Language(tree_sitter_java.language())
    return Parser(lang)


def _count_decision_points(node) -> int:
    """Sum of McCabe decision points inside a method body subtree."""
    count = 0
    stack = [node]
    while stack:
        current = stack.pop()
        node_type = current.type
        if node_type == "switch_label":
            # only `case X:` branches count, not `default:`
            if any(c.type == "case" for c in current.children):
                count += 1
        elif node_type in _DECISION_NODE_TYPES:
            count += 1
        elif node_type == "binary_expression":
            for child in current.children:
                if child.type in _SHORT_CIRCUIT_OPERATORS:
                    count += 1
                    break
        stack.extend(current.children)
    return count


def _find_body_node(method_node):
    for child in method_node.children:
        if child.type == "block":
            return child
    return None


def analyze_file(java_file: Path, parser: "Parser") -> Optional[Dict[str, Any]]:
    try:
        source = java_file.read_bytes()
    except OSError:
        return None

    tree = parser.parse(source)
    root = tree.root_node

    classes = 0
    methods = 0
    fields = 0
    cyclomatic_complexities = []

    stack = [root]
    while stack:
        node = stack.pop()
        node_type = node.type

        if node_type in _TYPE_DECL_NODE_TYPES:
            classes += 1
        elif node_type == "field_declaration":
            fields += sum(1 for c in node.children if c.type == "variable_declarator")
        elif node_type in _METHOD_DECL_NODE_TYPES:
            methods += 1
            body = _find_body_node(node)
            cc = 1 + (_count_decision_points(body) if body is not None else 0)
            cyclomatic_complexities.append(cc)

        stack.extend(node.children)

    return {
        "classes": classes,
        "methods": methods,
        "fields": fields,
        "lines": source.count(b"\n") + 1,
        "cyclomatic_complexities": cyclomatic_complexities,
    }


def analyze_repository_complexity_treesitter(repo_path: str) -> Dict[str, Any]:
    """
    Analyze a single repository for multi-module structure and size/
    complexity, using tree-sitter's Java grammar for exact class/method/
    field counts and grammar-derived (McCabe) per-method cyclomatic
    complexity.

    Args:
        repo_path: path to a checked-out repository on disk

    Returns:
        {
            "is_multi_module": bool,
            "build_system": "Maven" | "Gradle" | "Both" | None,
            "modules": [str, ...],
            "module_count": int,
            "total_java_files": int,
            "total_lines": int,
            "total_classes": int,
            "total_methods": int,
            "total_fields": int,
            "total_cyclomatic_complexity": int,
            "avg_methods_per_class": float,
            "avg_fields_per_class": float,
            "avg_cyclomatic_complexity": float,
            "max_cyclomatic_complexity": int,
        }

    Raises:
        RuntimeError: if tree-sitter / tree-sitter-java is not installed.
        FileNotFoundError: if repo_path does not exist.
    """
    if not TREE_SITTER_AVAILABLE:
        raise RuntimeError(
            "tree-sitter / tree-sitter-java is not installed. "
            "`pip install tree-sitter tree-sitter-java`, or use "
            "complexity_analyzer.analyze_repository_complexity() for a "
            "dependency-free (regex-based) approximation instead."
        )

    repo = Path(repo_path)
    if not repo.exists():
        raise FileNotFoundError(f"repo_path not found: {repo_path}")

    print('Parsing Java files...')

    parser = _get_parser()
    java_files = list(iter_java_files(repo))

    total_java_files = 0
    total_lines = 0
    total_classes = 0
    total_methods = 0
    total_fields = 0
    all_cc = []

    from tqdm import tqdm

    for java_file in tqdm(java_files):
        result = analyze_file(java_file, parser)
        if result is None:
            continue
        total_java_files += 1
        total_lines += result["lines"]
        total_classes += result["classes"]
        total_methods += result["methods"]
        total_fields += result["fields"]
        all_cc.extend(result["cyclomatic_complexities"])

    print('done')

    print('Detect maven and gradle modules...')
    maven_modules = detect_maven_modules(repo)
    gradle_modules = detect_gradle_modules(repo)

    if maven_modules and gradle_modules:
        build_system = "Both"
    elif maven_modules:
        build_system = "Maven"
    elif gradle_modules:
        build_system = "Gradle"
    else:
        build_system = None

    modules = maven_modules or gradle_modules
    is_multi_module = len(modules) > 0

    print('done')

    avg_methods_per_class = (total_methods / total_classes) if total_classes else 0.0
    avg_fields_per_class = (total_fields / total_classes) if total_classes else 0.0
    total_cc = sum(all_cc)
    avg_cc = (total_cc / len(all_cc)) if all_cc else 0.0
    max_cc = max(all_cc) if all_cc else 0

    return {
        "is_multi_module": is_multi_module,
        "build_system": build_system,
        "modules": modules,
        "module_count": len(modules),
        "total_java_files": total_java_files,
        "total_lines": total_lines,
        "total_classes": total_classes,
        "total_methods": total_methods,
        "total_fields": total_fields,
        "total_cyclomatic_complexity": total_cc,
        "avg_methods_per_class": round(avg_methods_per_class, 2),
        "avg_fields_per_class": round(avg_fields_per_class, 2),
        "avg_cyclomatic_complexity": round(avg_cc, 2),
        "max_cyclomatic_complexity": max_cc,
    }


def _write_json(output_path: str, results: Dict[str, Any]) -> None:
    """Write results atomically (tmp file + rename) so a killed run leaves a valid partial file."""
    import json

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    tmp.replace(out)


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Run tree-sitter-backed multi-module/size/complexity analysis "
            "over a single repository."
        )
    )
    parser.add_argument("input_dir", help="Path to a single checked-out repository")
    parser.add_argument("output_json", help="Path to write the result as JSON")

    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    args = _build_arg_parser().parse_args()

    results = analyze_repository_complexity_treesitter(args.input_dir)
    _write_json(args.output_json, results)

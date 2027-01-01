"""
Complexity Analyzer (cldk-backed) - exact multi-module + size/complexity metrics

Uses cldk (CodeLLM DevKit, https://github.com/codellm-devkit/python-sdk) for
AST-exact class/method/field counts and real per-method cyclomatic complexity
(cldk's `JCallable.cyclomatic_complexity`) instead of regex heuristics or a
made-up size-weighted score. Multi-module detection is still done by parsing
pom.xml / settings.gradle directly — cldk does not expose build-module
topology, and that parsing is already exact by construction (XML / declared
includes), so no cldk dependency is needed there.

Requires: `pip install cldk` (which pulls in its own Java/WALA-backed
analysis engine, see codeanalyzer-java/). If cldk is not importable or fails
to analyze the repo, this module raises RuntimeError rather than silently
falling back — use complexity_analyzer.py (the stdlib-only regex version) if
you want counts with no cldk dependency and a guaranteed-degrade fallback.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import xml.etree.ElementTree as ET
import re

try:
    from cldk import CLDK
    from cldk.analysis import AnalysisLevel
    CLDK_AVAILABLE = True
except ImportError:
    CLDK_AVAILABLE = False

logger = logging.getLogger(__name__)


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


def analyze_repository_complexity_cldk(
    repo_path: str,
    analysis_level: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Analyze a repository for multi-module structure and exact size/complexity
    metrics, using cldk's Java AST/symbol-table analysis for class/method/
    field counts.

    Args:
        repo_path: path to a checked-out repository on disk
        analysis_level: a cldk `AnalysisLevel` member. Defaults to
            `AnalysisLevel.symbol_table`, which is sufficient for counts and
            much faster than `call_graph` (no need to build the full graph
            just to count classes/methods/fields).

    Returns:
        {
            "is_multi_module": bool,
            "build_system": "Maven" | "Gradle" | "Both" | None,
            "modules": [str, ...],
            "module_count": int,
            "total_source_files": int,        # exact, one per compilation unit
            "total_classes": int,             # exact, AST type declarations
            "total_methods": int,             # exact, AST callable declarations
            "total_fields": int,              # exact, AST field declarations
            "total_cyclomatic_complexity": int,   # sum over all methods with a known CC
            "avg_methods_per_class": float,
            "avg_fields_per_class": float,
            "avg_cyclomatic_complexity": float,   # mean CC per method (of methods with a known CC)
            "max_cyclomatic_complexity": int,
        }

    Raises:
        RuntimeError: if cldk is not installed or fails to analyze repo_path.
        FileNotFoundError: if repo_path does not exist.
    """
    if not CLDK_AVAILABLE:
        raise RuntimeError(
            "cldk is not installed. `pip install cldk`, or use "
            "complexity_analyzer.analyze_repository_complexity() for a "
            "dependency-free (regex-based) approximation instead."
        )

    repo = Path(repo_path)
    if not repo.exists():
        raise FileNotFoundError(f"repo_path not found: {repo_path}")

    if analysis_level is None:
        analysis_level = AnalysisLevel.symbol_table


    print('Running Code Analyzer...')

    try:
        cldk = CLDK(language="java")
        analysis = cldk.analysis(project_path=str(repo), analysis_level=analysis_level)
        application = analysis.get_application_view()
    except Exception as e:
        raise RuntimeError(f"cldk failed to analyze {repo_path}: {e}") from e


    print('done')

    compilation_units = application.symbol_table.values()
    total_source_files = len(application.symbol_table)

    total_classes = 0
    total_methods = 0
    total_fields = 0
    cyclomatic_complexities = []


    from tqdm import tqdm

    for cu in tqdm(compilation_units):
        for jtype in cu.type_declarations.values():
            total_classes += 1
            total_fields += len(jtype.field_declarations)
            for callable_decl in jtype.callable_declarations.values():
                total_methods += 1
                if callable_decl.cyclomatic_complexity is not None:
                    cyclomatic_complexities.append(callable_decl.cyclomatic_complexity)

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
    total_cc = sum(cyclomatic_complexities)
    avg_cc = (total_cc / len(cyclomatic_complexities)) if cyclomatic_complexities else 0.0
    max_cc = max(cyclomatic_complexities) if cyclomatic_complexities else 0

    return {
        "is_multi_module": is_multi_module,
        "build_system": build_system,
        "modules": modules,
        "module_count": len(modules),
        "total_source_files": total_source_files,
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
            "Run cldk-backed multi-module/size/complexity analysis over every "
            "repo (immediate subdirectory) under a directory, optionally as "
            "one of N parallel shards."
        )
    )
    parser.add_argument("input_dir", help="Directory containing one subdirectory per repo")
    parser.add_argument("output_json", help="Path to write results as JSON ({repo_name: result})")
    
    return parser


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    args = _build_arg_parser().parse_args()

    results = analyze_repository_complexity_cldk(args.input_dir)
    _write_json(args.output_json, results)




    

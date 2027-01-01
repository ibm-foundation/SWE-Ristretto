"""
HTML report rendering for Java repository analysis results.

Takes the results dictionary produced by ``framework_detector.analyze_repository``
(tags, patterns, and optionally a complexity backend's output) and renders it
as a standalone styled HTML report.
"""
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

# Display names and colours for each dimension
_DIMENSION_META = {
    "platform": {
        "label": "Platform / Runtime",
        "icon": "&#9881;",      # ⚙
        "color": "#2563eb",     # blue
        "bg": "#eff6ff",
    },
    "architecture": {
        "label": "Architecture / Purpose",
        "icon": "&#9635;",      # ◳
        "color": "#7c3aed",     # violet
        "bg": "#f5f3ff",
    },
    "java-version": {
        "label": "Java Version",
        "icon": "&#9672;",      # ◈
        "color": "#0891b2",     # cyan
        "bg": "#ecfeff",
    },
    "build": {
        "label": "Build System",
        "icon": "&#9874;",      # ⚒
        "color": "#e25b45",     # salmon
        "bg": "#fff5f4",
    },
    "framework": {
        "label": "Framework / Toolkit",
        "icon": "&#9830;",      # ♦
        "color": "#2bb5a0",     # aquamarine
        "bg": "#eefbf8",
    },
}

# Pretty labels for framework sub-categories
_CATEGORY_LABELS = {
    "web-api": "Web & API",
    "data-persistence": "Data & Persistence",
    "messaging-streaming": "Messaging & Streaming",
    "batch-scheduling": "Batch & Scheduling",
    "integration-workflow": "Integration & Workflow",
    "security": "Security",
    "cloud-infrastructure": "Cloud & Infrastructure",
    "resilience": "Resilience & Fault Tolerance",
    "observability": "Observability",
    "testing": "Testing",
    "build": "Build",
    "desktop-mobile": "Desktop & Mobile",
    "utility": "Utility Libraries",
    "platform": "Platform",
    "architecture": "Architecture",
    "java-version": "Java Version",
}


def _escape(text: str) -> str:
    """Minimal HTML escaping."""
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


_COMPLEXITY_BACKEND_META = {
    "complexity_treesitter": {"label": "tree-sitter", "files_label": "Java Files"},
    "complexity_cldk": {"label": "cldk", "files_label": "Source Files"},
}


def _render_complexity_section(results: Dict[str, Any]) -> str:
    """
    Render the complexity-analysis section, if present.

    Looks for a ``complexity_treesitter`` or ``complexity_cldk`` key (as
    produced by analyze_repo.py merging in a complexity backend's output),
    or a ``complexity_error`` key if the backend failed. Renders nothing if
    none of these are present, matching the conditional-empty pattern used
    for ``patterns_html``.
    """
    color = "#e8590c"
    bg = "#fff7ed"

    backend_key = None
    for key in ("complexity_treesitter", "complexity_cldk"):
        if key in results:
            backend_key = key
            break

    error = results.get("complexity_error")

    if backend_key is None and not error:
        return ""

    if backend_key is not None:
        data = results[backend_key]
        meta = _COMPLEXITY_BACKEND_META[backend_key]
        backend_badge = f'<span class="dim-count">{_escape(meta["label"])}</span>'

        files_count = data.get("total_java_files", data.get("total_source_files", "N/A"))

        def _metric(label: str, value: Any) -> str:
            return (f'<div class="metric">'
                    f'<span class="metric-label">{_escape(label)}</span>'
                    f'<span class="metric-value">{_escape(str(value))}</span>'
                    f'</div>')

        metrics = [
            _metric("Build System", data.get("build_system") or "N/A"),
            _metric("Multi-Module", "Yes" if data.get("is_multi_module") else "No"),
            _metric("Module Count", data.get("module_count", 0)),
            _metric(meta["files_label"], files_count),
        ]
        if "total_lines" in data:
            metrics.append(_metric("Total Lines", data["total_lines"]))
        metrics.extend([
            _metric("Classes", data.get("total_classes", 0)),
            _metric("Methods", data.get("total_methods", 0)),
            _metric("Fields", data.get("total_fields", 0)),
            _metric("Total Cyclomatic Complexity", data.get("total_cyclomatic_complexity", 0)),
            _metric("Avg Cyclomatic Complexity", data.get("avg_cyclomatic_complexity", 0)),
            _metric("Max Cyclomatic Complexity", data.get("max_cyclomatic_complexity", 0)),
            _metric("Avg Methods / Class", data.get("avg_methods_per_class", 0)),
            _metric("Avg Fields / Class", data.get("avg_fields_per_class", 0)),
        ])
        metrics_html = f'<div class="metric-grid">{"".join(metrics)}</div>'

        modules = data.get("modules") or []
        modules_html = ""
        if modules:
            pills = " ".join(f'<span class="pill pill-dim">{_escape(m)}</span>' for m in modules)
            modules_html = (f'<div class="module-list">'
                            f'<h4 class="subcat-label">Modules</h4>'
                            f'<div class="pill-row">{pills}</div>'
                            f'</div>')

        body_html = metrics_html + modules_html
    else:
        backend_badge = ""
        body_html = f'<div class="error-notice">{_escape(str(error))}</div>'

    return f'''
    <section class="dim-card" style="--dim-color: {color}; --dim-bg: {bg};">
        <div class="dim-header">
            <span class="dim-icon">&#9636;</span>
            <h3 class="dim-title">Complexity</h3>
            {backend_badge}
        </div>
        <div class="dim-body">{body_html}</div>
    </section>'''


def generate_html_report(results: Dict[str, Any],
                         output_path: Optional[str] = None) -> str:
    """
    Generate a professional HTML report from analysis results.

    Args:
        results: Dictionary returned by ``analyze_repository``.
        output_path: If provided, write the HTML to this file path.

    Returns:
        The HTML string.
    """
    from pathlib import Path
    from .framework_detector import TAXONOMY

    repo_name = _escape(results.get('repo_name', 'Unknown'))
    repo_url = _escape(results.get('repo_url', ''))
    language = _escape(results.get('language', ''))
    build_system = _escape(results.get('build_system', 'N/A'))
    java_version = _escape(str(results.get('java_version', 'N/A') or 'N/A'))
    timestamp = _escape(results.get('analysis_timestamp', ''))
    status = results.get('status', 'unknown')

    tag_data: Dict[str, List[str]] = results.get('tags', {})
    frameworks: Dict[str, Dict] = results.get('frameworks', {})

    # ── Build tag cards HTML ──────────────────────────────────────────────

    def _render_tag_pill(tag: str, fw_info: Optional[Dict] = None,
                         is_detected: bool = True) -> str:
        version = ""
        confidence = ""
        if is_detected and fw_info:
            v = fw_info.get('version', '')
            if v and v != 'N/A':
                version = f'<span class="pill-version">{_escape(str(v))}</span>'
            c = fw_info.get('confidence', '')
            if c and c != 'N/A':
                confidence = f'<span class="pill-conf pill-conf-{_escape(c)}">{_escape(c)}</span>'
        state_cls = "pill-active" if is_detected else "pill-dim"
        return f'<span class="pill {state_cls}">{_escape(tag)}{version}{confidence}</span>'

    dimension_sections = []

    # Split build-category tags out of framework into a virtual "build" dimension
    raw_framework_tags = list(tag_data.get("framework", []))
    build_tags = set(t for t in raw_framework_tags
                     if frameworks.get(t, {}).get('category') == 'build')
    remaining_framework_tags = set(t for t in raw_framework_tags
                                   if frameworks.get(t, {}).get('category') != 'build')

    detected_sets: Dict[str, set] = {
        "platform": set(tag_data.get("platform", [])),
        "architecture": set(tag_data.get("architecture", [])),
        "java-version": set(tag_data.get("java-version", [])),
        "build": build_tags,
        "framework": remaining_framework_tags,
    }

    # Map each visual section to the taxonomy categories it should show
    # (dim_key -> list of (category_key, list_of_all_tags))
    taxonomy_for_section: Dict[str, List[tuple]] = {
        "platform": [("platform", TAXONOMY["platform"]["platform"])],
        "architecture": [("architecture", TAXONOMY["architecture"]["architecture"])],
        "java-version": [("java-version", TAXONOMY["java-version"]["java-version"])],
        "build": [("build", TAXONOMY["framework"]["build"])],
        "framework": [
            (cat_key, cat_tags)
            for cat_key, cat_tags in TAXONOMY["framework"].items()
            if cat_key != "build"
        ],
    }

    for dim_key in ("platform", "architecture", "java-version", "build", "framework"):
        section_cats = taxonomy_for_section.get(dim_key, [])
        detected = detected_sets.get(dim_key, set())

        # Count how many are detected out of all possible
        all_tags_in_section = [t for _, cat_tags in section_cats for t in cat_tags]
        detected_count = sum(1 for t in all_tags_in_section if t in detected)
        total_count = len(all_tags_in_section)

        meta = _DIMENSION_META.get(dim_key, {})
        label = meta.get("label", dim_key)
        icon = meta.get("icon", "")
        color = meta.get("color", "#333")
        bg = meta.get("bg", "#f9f9f9")

        # Render inner content
        if dim_key == "framework":
            # Sub-categorised: each category gets its own labelled group
            inner_html = ""
            for cat_key, cat_tags in section_cats:
                cat_label = _CATEGORY_LABELS.get(cat_key, cat_key.replace("-", " ").title())
                pills = " ".join(
                    _render_tag_pill(t, frameworks.get(t), is_detected=(t in detected))
                    for t in cat_tags
                )
                inner_html += f'''
                <div class="subcategory">
                    <h4 class="subcat-label">{_escape(cat_label)}</h4>
                    <div class="pill-row">{pills}</div>
                </div>'''
        else:
            # Flat list — single category
            all_tags = section_cats[0][1] if section_cats else []
            pills = " ".join(
                _render_tag_pill(t, frameworks.get(t), is_detected=(t in detected))
                for t in all_tags
            )
            inner_html = f'<div class="pill-row">{pills}</div>'

        # Count badge shows "detected / total"
        count_html = (
            f'<span class="dim-count">{detected_count}<span class="dim-total">/{total_count}</span></span>'
        )

        dimension_sections.append(f'''
        <section class="dim-card" style="--dim-color: {color}; --dim-bg: {bg};">
            <div class="dim-header">
                <span class="dim-icon">{icon}</span>
                <h3 class="dim-title">{_escape(label)}</h3>
                {count_html}
            </div>
            <div class="dim-body">{inner_html}</div>
        </section>''')

    dimensions_html = "\n".join(dimension_sections) if dimension_sections else '<p class="empty">No tags detected.</p>'

    # ── Patterns section ──────────────────────────────────────────────────

    patterns = results.get('patterns', {})
    detected_patterns = {k: v for k, v in patterns.items() if v.get('detected')}
    if detected_patterns:
        pattern_rows = ""
        for name, data in sorted(detected_patterns.items()):
            count = data.get('count', 0)
            pattern_rows += f'''
            <tr>
                <td class="pat-name">{_escape(name)}</td>
                <td class="pat-count">{count}</td>
            </tr>'''
        patterns_html = f'''
        <section class="patterns-section">
            <h3>Detected Patterns</h3>
            <table class="pat-table">
                <thead><tr><th>Pattern</th><th>Count</th></tr></thead>
                <tbody>{pattern_rows}</tbody>
            </table>
        </section>'''
    else:
        patterns_html = ""

    # ── Complexity section ──────────────────────────────────────────────

    complexity_html = _render_complexity_section(results)

    # ── Status badge ──────────────────────────────────────────────────────

    status_class = "badge-ok" if status == "success" else "badge-err"
    status_badge = f'<span class="badge {status_class}">{_escape(status)}</span>'

    # ── Full HTML ─────────────────────────────────────────────────────────

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Repo Analysis — {repo_name}</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
<style>
/* ── Reset & Base ─────────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html {{ font-size: 15px; -webkit-font-smoothing: antialiased; }}
body {{
    font-family: 'DM Sans', system-ui, sans-serif;
    color: #1e293b;
    background: #f8fafc;
    line-height: 1.6;
    padding: 0;
}}

/* ── Page container ───────────────────────────────────────────────── */
.page {{
    max-width: 920px;
    margin: 0 auto;
    padding: 3rem 2rem 4rem;
}}

/* ── Header ───────────────────────────────────────────────────────── */
.header {{
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 2rem;
    margin-bottom: 2.5rem;
}}
.header-top {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}}
.repo-name {{
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #0f172a;
}}
.repo-name a {{
    color: inherit;
    text-decoration: none;
    border-bottom: 2px solid #cbd5e1;
    transition: border-color 0.2s;
}}
.repo-name a:hover {{
    border-color: #2563eb;
}}
.badge {{
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.2em 0.7em;
    border-radius: 999px;
}}
.badge-ok  {{ background: #dcfce7; color: #166534; }}
.badge-err {{ background: #fee2e2; color: #991b1b; }}

.meta-row {{
    display: flex;
    gap: 2rem;
    margin-top: 1rem;
    font-size: 0.85rem;
    color: #64748b;
    flex-wrap: wrap;
}}
.meta-item {{ display: flex; align-items: center; gap: 0.35rem; }}
.meta-label {{ font-weight: 600; color: #475569; }}

/* ── Dimension cards ──────────────────────────────────────────────── */
.dim-card {{
    background: var(--dim-bg);
    border: 1px solid color-mix(in srgb, var(--dim-color) 18%, transparent);
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.5rem;
    transition: box-shadow 0.2s;
}}
.dim-card:hover {{
    box-shadow: 0 4px 24px rgba(0,0,0,0.06);
}}
.dim-header {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1rem;
}}
.dim-icon {{
    font-size: 1.25rem;
    color: var(--dim-color);
    line-height: 1;
}}
.dim-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--dim-color);
    flex: 1;
}}
.dim-count {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--dim-color);
    color: #fff;
    display: inline-flex;
    align-items: center;
    padding: 0.2em 0.6em;
    border-radius: 999px;
    line-height: 1;
}}
.dim-total {{
    font-weight: 400;
    opacity: 0.7;
    font-size: 0.65rem;
}}

/* ── Sub-categories ───────────────────────────────────────────────── */
.subcategory {{
    margin-bottom: 0.9rem;
}}
.subcategory:last-child {{
    margin-bottom: 0;
}}
.subcat-label {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b;
    margin-bottom: 0.4rem;
}}

/* ── Pills ────────────────────────────────────────────────────────── */
.pill-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}}
.pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    background: #fff;
    color: #334155;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 0.3em 0.7em;
    transition: transform 0.15s, box-shadow 0.15s;
}}
.pill:hover {{
    transform: translateY(-1px);
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}}
.pill.pill-active {{
    background: var(--dim-color);
    color: #fff;
    border-color: var(--dim-color);
    font-weight: 600;
}}
.pill.pill-active:hover {{
    box-shadow: 0 2px 12px color-mix(in srgb, var(--dim-color) 35%, transparent);
}}
.pill.pill-dim {{
    background: transparent;
    color: #c0c8d4;
    border: 1px dashed #dde3eb;
    font-weight: 400;
}}
.pill.pill-dim:hover {{
    transform: none;
    box-shadow: none;
    color: #94a3b8;
    border-color: #c0c8d4;
}}
.pill-version {{
    font-size: 0.68rem;
    color: #94a3b8;
    font-weight: 400;
}}
.pill-conf {{
    font-size: 0.58rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.1em 0.4em;
    border-radius: 3px;
    font-weight: 600;
}}
.pill-conf-high   {{ background: #dcfce7; color: #166534; }}
.pill-conf-medium {{ background: #fef9c3; color: #854d0e; }}
.pill-conf-low    {{ background: #fee2e2; color: #991b1b; }}

/* ── Patterns table ───────────────────────────────────────────────── */
.patterns-section {{
    margin-top: 2rem;
}}
.patterns-section h3 {{
    font-size: 1.05rem;
    font-weight: 600;
    color: #334155;
    margin-bottom: 0.75rem;
}}
.pat-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}}
.pat-table th {{
    text-align: left;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    padding: 0.5rem 0.75rem;
    border-bottom: 2px solid #e2e8f0;
}}
.pat-table td {{
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid #f1f5f9;
}}
.pat-name {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #334155;
}}
.pat-count {{
    font-family: 'JetBrains Mono', monospace;
    color: #64748b;
    text-align: right;
    width: 4rem;
}}

/* ── Complexity metrics ───────────────────────────────────────────── */
.metric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 0.9rem;
}}
.metric {{
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
}}
.metric-label {{
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
}}
.metric-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--dim-color);
}}
.module-list {{
    margin-top: 1rem;
}}
.error-notice {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #991b1b;
    background: #fee2e2;
    border-radius: 8px;
    padding: 0.75rem 1rem;
}}

/* ── Footer ───────────────────────────────────────────────────────── */
.footer {{
    margin-top: 3rem;
    padding-top: 1.5rem;
    border-top: 1px solid #e2e8f0;
    font-size: 0.75rem;
    color: #94a3b8;
    text-align: center;
}}

.empty {{
    color: #94a3b8;
    font-style: italic;
    padding: 1rem 0;
}}

/* ── Print ────────────────────────────────────────────────────────── */
@media print {{
    body {{ background: #fff; }}
    .dim-card:hover {{ box-shadow: none; }}
    .pill:hover {{ transform: none; box-shadow: none; }}
}}
</style>
</head>
<body>
<div class="page">

    <!-- Header -->
    <header class="header">
        <div class="header-top">
            <h1 class="repo-name">
                {"<a href='" + repo_url + "' target='_blank'>" + repo_name + "</a>" if repo_url else repo_name}
            </h1>
            {status_badge}
        </div>
        <div class="meta-row">
            <div class="meta-item"><span class="meta-label">Language</span> {language}</div>
            <div class="meta-item"><span class="meta-label">Build</span> {build_system}</div>
            <div class="meta-item"><span class="meta-label">Java</span> {java_version}</div>
            <div class="meta-item"><span class="meta-label">Analyzed</span> {timestamp}</div>
        </div>
    </header>

    <!-- Tag dimensions -->
    {dimensions_html}

    <!-- Patterns -->
    {patterns_html}

    <!-- Complexity -->
    {complexity_html}

    <footer class="footer">
        Generated by Java Repository Analyzer
    </footer>
</div>
</body>
</html>'''

    if output_path:
        Path(output_path).write_text(html, encoding='utf-8')
        logger.info(f"HTML report written to {output_path}")

    return html

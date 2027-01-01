"""
Serve a local webpage to browse the SWE-Ristretto instances.jsonl dataset.

Loads the dataset into memory once, then serves a small single-page app
(list + search + detail view) over Python's standard-library HTTP server —
no third-party dependencies required.

Usage:
    python3 view_dataset.py
    python3 view_dataset.py --dataset huggingface_release/data/instances.jsonl --port 8000
"""
import argparse
import json
import http.server
import socketserver
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlparse, parse_qs

DEFAULT_DATASET = "huggingface_release/data/instances.jsonl"

INSTANCES: list = []
INDEX_BY_ID: dict = {}


def load_dataset(path: str) -> None:
    global INSTANCES, INDEX_BY_ID
    instances = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                instances.append(json.loads(line))
    INSTANCES = instances
    INDEX_BY_ID = {inst.get("instance_id"): i for i, inst in enumerate(instances)}
    print(f"Loaded {len(INSTANCES)} instances from {path}")


def get_year(inst: dict) -> str:
    """Extract the 4-digit year from created_at, or '' if missing/unparseable."""
    created_at = inst.get("created_at")
    if created_at and len(created_at) >= 4 and created_at[:4].isdigit():
        return created_at[:4]
    return ""


def summary_row(inst: dict) -> dict:
    """Compact fields shown in the list view."""
    meta = inst.get("meta") or {}
    metadata = inst.get("metadata") or {}
    install_config = inst.get("install_config") or {}
    return {
        "instance_id": inst.get("instance_id"),
        "repo": inst.get("repo"),
        "pr_title": meta.get("pr_title"),
        "year": get_year(inst),
        "java_version": inst.get("java_version"),
        "license": inst.get("license"),
        "build_tool": install_config.get("build_tool"),
        "created_at": inst.get("created_at"),
        "llm_pr_categories": metadata.get("llm_pr_categories") or [],
        "num_modified_files": metadata.get("num_modified_files"),
        "fail_to_pass_count": len(inst.get("FAIL_TO_PASS") or []),
        "pass_to_pass_count": len(inst.get("PASS_TO_PASS") or []),
    }


def matches_query(inst: dict, q: str) -> bool:
    """Case-insensitive substring match over the fields a user would search by."""
    meta = inst.get("meta") or {}
    haystacks = [
        inst.get("instance_id"),
        inst.get("repo"),
        meta.get("pr_title"),
        inst.get("problem_statement"),
        inst.get("pr_description"),
    ]
    q = q.lower()
    return any(h and q in str(h).lower() for h in haystacks)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep stdout quiet; errors still raise

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body: str, status=200):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/":
            self._send_html(PAGE_HTML)
            return

        if parsed.path == "/api/instances":
            q = (qs.get("q") or [""])[0].strip()
            year = (qs.get("year") or [""])[0].strip()
            category = (qs.get("category") or [""])[0].strip()
            page = int((qs.get("page") or ["1"])[0])
            page_size = int((qs.get("page_size") or ["50"])[0])

            filtered = INSTANCES
            if year:
                filtered = [inst for inst in filtered if get_year(inst) == year]
            if category:
                filtered = [
                    inst for inst in filtered
                    if category in ((inst.get("metadata") or {}).get("llm_pr_categories") or [])
                ]
            if q:
                filtered = [inst for inst in filtered if matches_query(inst, q)]

            total = len(filtered)
            start = (page - 1) * page_size
            end = start + page_size
            rows = [summary_row(inst) for inst in filtered[start:end]]

            self._send_json({
                "total": total,
                "page": page,
                "page_size": page_size,
                "rows": rows,
            })
            return

        if parsed.path == "/api/instance":
            instance_id = (qs.get("id") or [""])[0]
            idx = INDEX_BY_ID.get(instance_id)
            if idx is None:
                self._send_json({"error": f"instance not found: {instance_id}"}, status=404)
                return
            self._send_json(INSTANCES[idx])
            return

        self._send_html("Not found", status=404)


PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWE-Ristretto Dataset Browser</title>
<style>
  :root {
    --bg: #f7f7f8;
    --panel: #ffffff;
    --border: #e2e2e6;
    --text: #1a1a1e;
    --muted: #6b6b74;
    --accent: #2563eb;
    --accent-bg: #eff6ff;
    --mono: "SF Mono", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    padding: 16px 24px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }
  header h1 {
    font-size: 16px;
    margin: 0;
    white-space: nowrap;
  }
  #search {
    flex: 1;
    max-width: 480px;
    padding: 8px 12px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 14px;
  }
  #year-filter, #category-filter {
    padding: 8px 12px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 14px;
    background: var(--panel);
    color: var(--text);
  }
  #count {
    color: var(--muted);
    font-size: 13px;
    white-space: nowrap;
  }
  main {
    display: flex;
    height: calc(100vh - 57px);
  }
  #list-pane {
    width: 44%;
    min-width: 340px;
    overflow-y: auto;
    border-right: 1px solid var(--border);
  }
  #detail-pane {
    flex: 1;
    overflow-y: auto;
    padding: 24px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  thead th {
    position: sticky; top: 0;
    background: var(--panel);
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    color: var(--muted);
    font-weight: 600;
  }
  tbody tr { cursor: pointer; border-bottom: 1px solid var(--border); }
  tbody tr:hover { background: var(--accent-bg); }
  tbody tr.selected { background: var(--accent-bg); }
  tbody td { padding: 8px 10px; vertical-align: top; }
  .mono { font-family: var(--mono); font-size: 12px; }
  .muted { color: var(--muted); }
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--accent-bg);
    color: var(--accent);
    font-size: 11px;
    margin-right: 4px;
    white-space: nowrap;
  }
  #pager {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px;
    border-top: 1px solid var(--border);
    font-size: 13px;
  }
  #pager button {
    padding: 4px 10px;
    border: 1px solid var(--border);
    background: var(--panel);
    border-radius: 6px;
    cursor: pointer;
  }
  #pager button:disabled { opacity: 0.4; cursor: default; }
  .empty-state { color: var(--muted); padding: 40px; text-align: center; }
  .detail h2 { font-size: 18px; margin: 0 0 4px; word-break: break-word; }
  .detail .repo-line { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .detail .repo-line a { color: var(--accent); text-decoration: none; }
  .section { margin-bottom: 20px; }
  .section h3 {
    font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--muted); margin: 0 0 8px;
  }
  .kv { display: grid; grid-template-columns: 160px 1fr; gap: 6px 12px; font-size: 13px; }
  .kv div.k { color: var(--muted); }
  pre {
    background: #0d1117;
    color: #c9d1d9;
    padding: 14px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .prose { white-space: pre-wrap; font-size: 13px; line-height: 1.6; }
  .prose-box {
    padding: 14px 16px;
    border-radius: 8px;
    border-left: 4px solid transparent;
  }
  .prose-box.problem-statement {
    background: #fff7ed;
    border-left-color: #e8590c;
  }
  .prose-box.pr-description {
    background: #eefbf8;
    border-left-color: #2bb5a0;
  }
  ul.test-list { margin: 0; padding-left: 18px; font-size: 12px; font-family: var(--mono); }
  ul.test-list li { margin-bottom: 2px; word-break: break-all; }
  details.raw-json summary {
    cursor: pointer;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 8px;
  }
</style>
</head>
<body>
<header>
  <h1>SWE-Ristretto Dataset</h1>
  <input id="search" type="text" placeholder="Search instance id, repo, PR title, problem statement&hellip;">
  <select id="year-filter">
    <option value="">All years</option>
    <option value="2024">2024</option>
    <option value="2025">2025</option>
    <option value="2026">2026</option>
  </select>
  <select id="category-filter">
    <option value="">All categories</option>
    <option value="Bug fix">Bug fix</option>
    <option value="Feature addition">Feature addition</option>
    <option value="Refactoring">Refactoring</option>
    <option value="Testing">Testing</option>
    <option value="Security">Security</option>
    <option value="Performance">Performance</option>
    <option value="Documentation">Documentation</option>
  </select>
  <span id="count"></span>
</header>
<main>
  <div id="list-pane">
    <table>
      <thead>
        <tr>
          <th>Year</th>
          <th>Instance</th>
          <th>Repo</th>
          <th>PR Title</th>
          <th>Tags</th>
        </tr>
      </thead>
      <tbody id="list-body"></tbody>
    </table>
    <div id="pager">
      <button id="prev-btn">&larr; Prev</button>
      <span id="page-label"></span>
      <button id="next-btn">Next &rarr;</button>
    </div>
  </div>
  <div id="detail-pane"><div class="empty-state">Select an instance to view details</div></div>
</main>
<script>
const PAGE_SIZE = 50;
let state = { q: "", year: "", category: "", page: 1, total: 0, selectedId: null };
let debounceTimer = null;

const listBody = document.getElementById("list-body");
const countEl = document.getElementById("count");
const pageLabel = document.getElementById("page-label");
const prevBtn = document.getElementById("prev-btn");
const nextBtn = document.getElementById("next-btn");
const searchInput = document.getElementById("search");
const yearFilter = document.getElementById("year-filter");
const categoryFilter = document.getElementById("category-filter");
const detailPane = document.getElementById("detail-pane");

function escapeHtml(s) {
  if (s === null || s === undefined) return "";
  return String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchList() {
  const params = new URLSearchParams({ q: state.q, year: state.year, category: state.category, page: state.page, page_size: PAGE_SIZE });
  const res = await fetch(`/api/instances?${params}`);
  const data = await res.json();
  state.total = data.total;
  renderList(data.rows);
  renderPager();
}

function renderList(rows) {
  if (rows.length === 0) {
    listBody.innerHTML = `<tr><td colspan="5" class="empty-state">No matching instances</td></tr>`;
    countEl.textContent = `0 results`;
    return;
  }
  countEl.textContent = `${state.total} result${state.total === 1 ? "" : "s"}`;
  listBody.innerHTML = rows.map(r => `
    <tr data-id="${escapeHtml(r.instance_id)}" class="${r.instance_id === state.selectedId ? "selected" : ""}">
      <td class="mono">${escapeHtml(r.year)}</td>
      <td class="mono">${escapeHtml(r.instance_id)}</td>
      <td>${escapeHtml(r.repo)}</td>
      <td>${escapeHtml(r.pr_title)}</td>
      <td>${(r.llm_pr_categories || []).map(c => `<span class="pill">${escapeHtml(c)}</span>`).join("")}</td>
    </tr>
  `).join("");

  listBody.querySelectorAll("tr[data-id]").forEach(tr => {
    tr.addEventListener("click", () => selectInstance(tr.dataset.id));
  });
}

function renderPager() {
  const maxPage = Math.max(1, Math.ceil(state.total / PAGE_SIZE));
  pageLabel.textContent = `Page ${state.page} / ${maxPage}`;
  prevBtn.disabled = state.page <= 1;
  nextBtn.disabled = state.page >= maxPage;
}

async function selectInstance(id) {
  state.selectedId = id;
  listBody.querySelectorAll("tr[data-id]").forEach(tr => {
    tr.classList.toggle("selected", tr.dataset.id === id);
  });
  detailPane.innerHTML = `<div class="empty-state">Loading&hellip;</div>`;
  const res = await fetch(`/api/instance?id=${encodeURIComponent(id)}`);
  const inst = await res.json();
  renderDetail(inst);
}

function renderDetail(inst) {
  if (inst.error) {
    detailPane.innerHTML = `<div class="empty-state">${escapeHtml(inst.error)}</div>`;
    return;
  }
  const meta = inst.meta || {};
  const metadata = inst.metadata || {};
  const installConfig = inst.install_config || {};
  const repoUrl = inst.repo ? `https://github.com/${inst.repo}` : "";

  const kv = (pairs) => `<div class="kv">${pairs
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div>${v}</div>`)
    .join("")}</div>`;

  const testList = (tests) => tests && tests.length
    ? `<ul class="test-list">${tests.map(t => `<li>${escapeHtml(t)}</li>`).join("")}</ul>`
    : `<span class="muted">none</span>`;

  detailPane.innerHTML = `
    <div class="detail">
      <h2>${escapeHtml(meta.pr_title || inst.instance_id)}</h2>
      <div class="repo-line">
        <a href="${repoUrl}" target="_blank" rel="noopener">${escapeHtml(inst.repo)}</a>
        &middot; <span class="mono">${escapeHtml(inst.instance_id)}</span>
      </div>

      <div class="section">
        <h3>Overview</h3>
        ${kv([
          ["Java version", installConfig.build_tool ? `${escapeHtml(inst.java_version)} &middot; ${escapeHtml(installConfig.build_tool)}` : escapeHtml(inst.java_version)],
          ["License", escapeHtml(inst.license)],
          ["Created", escapeHtml(inst.created_at)],
          ["Merged", escapeHtml(inst.merged_at)],
          ["Stars", escapeHtml(meta.stars)],
          ["Tags", (metadata.llm_pr_categories || []).map(c => `<span class="pill">${escapeHtml(c)}</span>`).join("") || null],
          ["Modified files", escapeHtml(metadata.num_modified_files)],
          ["Modified lines", escapeHtml(metadata.num_modified_lines)],
          ["Image", escapeHtml(inst.image_name)],
        ])}
      </div>

      <div class="section">
        <h3>Problem Statement</h3>
        <div class="prose prose-box problem-statement">${escapeHtml(inst.problem_statement) || '<span class="muted">none</span>'}</div>
      </div>

      <div class="section">
        <h3>PR Description</h3>
        <div class="prose prose-box pr-description">${escapeHtml(inst.pr_description) || '<span class="muted">none</span>'}</div>
      </div>

      <div class="section">
        <h3>Patch</h3>
        <pre>${escapeHtml(inst.patch) || "none"}</pre>
      </div>

      <div class="section">
        <h3>Test Patch</h3>
        <pre>${escapeHtml(inst.test_patch) || "none"}</pre>
      </div>

      <div class="section">
        <h3>FAIL_TO_PASS (${(inst.FAIL_TO_PASS || []).length})</h3>
        ${testList(inst.FAIL_TO_PASS)}
      </div>

      <div class="section">
        <h3>PASS_TO_PASS (${(inst.PASS_TO_PASS || []).length})</h3>
        ${testList(inst.PASS_TO_PASS)}
      </div>

      <div class="section">
        <h3>Install Config</h3>
        <pre>${escapeHtml(JSON.stringify(installConfig, null, 2))}</pre>
      </div>

      <div class="section">
        <details class="raw-json">
          <summary>Raw JSON (all fields)</summary>
          <pre>${escapeHtml(JSON.stringify(inst, null, 2))}</pre>
        </details>
      </div>
    </div>
  `;
}

searchInput.addEventListener("input", () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    state.q = searchInput.value.trim();
    state.page = 1;
    fetchList();
  }, 250);
});

yearFilter.addEventListener("change", () => {
  state.year = yearFilter.value;
  state.page = 1;
  fetchList();
});

categoryFilter.addEventListener("change", () => {
  state.category = categoryFilter.value;
  state.page = 1;
  fetchList();
});

prevBtn.addEventListener("click", () => {
  if (state.page > 1) { state.page -= 1; fetchList(); }
});
nextBtn.addEventListener("click", () => {
  state.page += 1; fetchList();
});

fetchList();
</script>
</body>
</html>
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Browse the SWE-Ristretto dataset in a webpage.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help=f"Path to the instances.jsonl file (default: {DEFAULT_DATASET})")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on (default: 8000)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Don't automatically open a browser tab")
    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    load_dataset(str(dataset_path))

    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Serving dataset browser at {url}")
        if not args.no_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")


if __name__ == "__main__":
    main()

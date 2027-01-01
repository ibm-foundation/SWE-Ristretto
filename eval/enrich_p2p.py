#!/usr/bin/env python3
"""Batch PASS_TO_PASS / FAIL_TO_PASS enrichment over 2026 empty-P2P instances.

For each instance (see p2p-enrichment-finding memory for the design):
  1. pull the GHCR gold image  ghcr.io/swe-glue/swe-ristretto-<lower(iid)>:v1
  2. run a compile-aware enrichment on the *union of touched test classes*,
     three phases: BEFORE (base+test_patch), AFTER (+gold), and — only if
     BEFORE fails to compile — BASE (clean, no patches).
       * BEFORE compiles  -> primary recipe (SWE-bench-faithful):
           F2P = fail_before & pass_after ;  P2P = pass_before & pass_after
       * BEFORE won't compile (test refs new prod API) -> fallback recipe:
           P2P = pass_base & pass_after ;  F2P = pass_after - P2P   (needs_review)
  3. try OFFLINE first (mvn -o / gradle --offline against the baked cache).
     If offline can't run the tests (missing test-runtime dep, like oshi's
     junit-platform-launcher), retry ONLINE; such instances get a cache-warmed
     :v2 image committed + pushed to GHCR (then removed locally to save disk).
  4. log every instance to P2P_ENRICHMENT_2026.md, append machine-readable
     rows to p2p_enrichment_2026.results.jsonl, and finally emit a proposed
     relabel diff + instances_2026_after_p2p_review.jsonl.

Reads GHRIO_TOKEN from repo-root .env for `podman login ghcr.io`.
Sequential + resumable (skips iids already in the results JSONL). Never prunes
podman with -a/system/builder; only targeted `rm`/`rmi` by id/tag.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "example_dataset"
DATASET = REPO_ROOT / "huggingface_release" / "data" / "instances.jsonl"
PARSER = OUT_DIR / "_parse_reports_rec.py"
RESULTS = OUT_DIR / "p2p_enrichment_2026.results.jsonl"
MD = OUT_DIR / "P2P_ENRICHMENT_2026.md"
RELABEL = OUT_DIR / "p2p_relabel_2026.diff"
NEW_JSONL = OUT_DIR / "instances_2026_after_p2p_review.jsonl"
GHCR = "ghcr.io/swe-glue/swe-ristretto-{}"
CONTAINER_REPO = "/workspace/repo"
BUILD_TIMEOUT = 2400  # per phase


def sh(cmd, timeout=None, check=False):
    """Run a command (list) and return CompletedProcess; never raises on non-zero unless check."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def redact(s):
    return re.sub(r"[A-Za-z0-9_-]{40,}", "<redacted>", s or "")


class Engine:
    def __init__(self, engine):
        self.e = engine

    def exec(self, cid, script, timeout=None):
        return sh([self.e, "exec", cid, "bash", "-lc", script], timeout=timeout)

    def cp(self, src, cid, dst):
        return sh([self.e, "cp", str(src), f"{cid}:{dst}"])

    def cp_out(self, cid, src, dst):
        return sh([self.e, "cp", f"{cid}:{src}", str(dst)])


# ----------------------------- helpers -----------------------------------

_TEST_ROOTS = ("src/test/java/", "src/test/kotlin/", "src/test/scala/", "src/test/groovy/")


def _test_fq_from_path(p):
    """Derive the FQ test class name from a source path, tolerating non-standard layouts.

    Handles the standard Maven/Gradle roots plus modules that put tests directly under
    a bare `test/` dir (e.g. immutables' `value-fixture/test/org/...`). Returns None if
    the path is not under any recognizable test source root.
    """
    for seg in _TEST_ROOTS:
        if seg in p:
            return p.split(seg)[-1].rsplit(".", 1)[0].replace("/", ".")
    # non-standard: <module>/test/<package>/...Class.java  (immutables-style)
    m = re.search(r"(?:^|/)test/((?:[A-Za-z_]\w*/)+[A-Za-z_]\w*\.(?:java|kt))$", p)
    if m:
        return m.group(1).rsplit(".", 1)[0].replace("/", ".")
    return None


def touched_test_classes(test_patch):
    """FQ class names of test source files the test_patch modifies (not resources)."""
    classes = []
    for b in re.split(r"(?=^diff --git )", test_patch, flags=re.M):
        if not b.strip():
            continue
        m = re.search(r"\+\+\+ b/(\S+\.(?:java|kt))", b)
        if not m:
            continue
        fq = _test_fq_from_path(m.group(1))
        if fq:
            classes.append(fq)
    return sorted(set(classes))


def module_from_cmd(test_cmd):
    m = re.search(r"-pl\s+(\S+)", test_cmd or "")
    if m:
        return m.group(1)
    m = re.search(r"(\S+):test\b", test_cmd or "")
    return m.group(1) if m else None


# Force every Gradle `Test` task to RE-EXECUTE (never up-to-date, never restored from
# the build cache) while leaving compile/other tasks cacheable. Baked into
# ~/.gradle/init.d for the --build-cache recipe (hibernate-orm): dropping --rerun-tasks
# lets the 10k-file testCompile restore from the git-clean-surviving
# ~/.gradle/caches/build-cache-1 (populated once during warm), but without this a
# cacheable `test` task would be served FROM-CACHE and write no fresh TEST-*.xml.
GRADLE_TEST_RERUN_INIT = (
    "allprojects { tasks.withType(Test).configureEach {\n"
    "  outputs.upToDateWhen { false }\n"
    "  outputs.cacheIf { false }\n"
    "} }\n"
)


def build_test_cmd(build_tool, classes, module, offline, whole_module=False, reactor=False,
                   build_cache=False):
    """Construct a test command that runs the FULL touched classes (system tool).

    whole_module=True omits the per-class test filter and runs the entire module.
    Needed for the sormuras junit-platform-maven-plugin, which silently ignores
    Surefire's -Dtest=<Class> property (reports BUILD SUCCESS having run 0 tests);
    the only reliable scoping there is the module, then post-filter by classname.

    reactor=True widens whole-module to the FULL reactor (drops -pl, adds -fae) so a
    P2P search isn't confined to a module that runs 0 tests at base (new/small module
    whose only test was the gold test); used as a fallback when the module base is empty.
    """
    if build_tool == "gradle":
        parts = ["./gradlew", "--no-daemon",
                 "-Porg.gradle.java.installations.auto-download=true"]
        if build_cache:
            # --build-cache recipe (hibernate-orm long-pole): keep the persistent
            # ~/.gradle/caches/build-cache-1 so the 10k-file testCompile restores
            # instead of recompiling cold every phase (git clean -fdqx wipes build/
            # but NOT the cache). GRADLE_TEST_RERUN_INIT (baked in init.d) forces the
            # Test task to re-execute, so we still get fresh TEST-*.xml without
            # --rerun-tasks forcing a full cold recompile.
            parts.append("--build-cache")
        else:
            # Force fresh test execution + no cache reuse. Repos that enable the
            # Gradle build cache (e.g. hibernate-orm) otherwise serve the `test`
            # task FROM-CACHE, so no fresh TEST-*.xml is written and the parser
            # sees 0 results. --rerun-tasks re-executes; --no-build-cache stops
            # cache restore. Deps are already warmed, so this stays offline-safe.
            parts += ["--rerun-tasks", "--no-build-cache"]
        if offline:
            parts.append("--offline")
        # Gradle project-path task target. `module` may arrive as a bare name
        # ("core"), a project path (":spring-restdocs-core", ":a:b"), or already
        # end in ":test" — normalize all three to a single "<path>:test" task so a
        # multi-module build doesn't apply the --tests filter to sibling modules
        # (which then fail with "No tests found for given includes").
        if module:
            if module.endswith(":test"):
                target = module
            else:
                target = module.rstrip(":") + ":test" if (":" in module or module.startswith(":")) \
                    else module + ":test"
        else:
            target = "test"
        parts.append("test" if reactor else target)
        if not whole_module:
            for c in classes:
                parts += ["--tests", c]
        return " ".join(parts)
    else:  # maven -> system mvn (avoid mvnw download)
        parts = ["mvn", "-B"]
        # Neutralize non-test build gates that can abort the build before tests run. We
        # score TEST outcomes (F2P/P2P JUnit methods), not style/policy. Some repos bind
        # checkstyle/enforcer/spotless to an early phase and fail the reactor (e.g.
        # spring-cloud-gateway: "2 errors reported by Checkstyle"), which would otherwise
        # zero out an instance whose tests are fine. No-ops where those plugins are absent.
        #
        # Two layers, because `.skip` is not always honored: parent POMs (e.g.
        # spring-cloud-build) hardcode <skip>false</skip> in the plugin execution, which a
        # CLI -Dcheckstyle.skip cannot override. The `failOnViolation`/`fail` parameters
        # ARE honored regardless, so the gate still runs those plugins but does not let a
        # style/policy violation fail the reactor.
        parts += ["-Dcheckstyle.skip=true", "-Dcheckstyle.failOnViolation=false",
                  "-Dcheckstyle.failsOnError=false",
                  # spring-cloud-build binds the checkstyle-validation execution's
                  # <skip> to ${disable.checks} (NOT ${checkstyle.skip}), so an
                  # execution-level <skip> wins over -Dcheckstyle.skip and the CLI
                  # flag is ignored — the build dies on style "errors" in TEST files
                  # (spring-cloud-gateway-4089: 2 JavadocVariable). -Ddisable.checks
                  # is the only lever that flips that <skip>; harmless no-op elsewhere.
                  "-Ddisable.checks=true", "-Ddisable.nohttp.checks=true",
                  "-Denforcer.skip=true", "-Denforcer.fail=false",
                  "-Dspotless.check.skip=true", "-Dspotless.apply.skip=true",
                  "-Dmaven.javadoc.skip=true"]
        if offline:
            parts.append("-o")
        if not whole_module:
            parts.append("-Dtest=" + ",".join(classes))
            parts.append("-Dsurefire.failIfNoSpecifiedTests=false")
        # reactor=True runs the FULL reactor (no -pl) with fail-at-end, so a module whose
        # test sources don't compile at base (e.g. a new module whose only test was the
        # gold test, now checked out) can't abort sibling modules that hold the real P2P
        # regression guards.
        if reactor:
            parts.append("-fae")
        elif module:
            parts += ["-pl", module, "-am"]
        parts.append("test")
        return " ".join(parts)


def classes_to_modules(E, cid, classes):
    """Map each FQ test class to the repo-relative module dir that contains its test
    source file (the dir immediately before `/src/test/`). Cross-module instances have
    F2P and P2P living in *different* Maven/Gradle modules, so a single `-pl <mod>` /
    `:<mod>:test` target can't run both — we need the real owner of each class.

    Returns {module_reldir: [fqcn, ...]}. A class whose source file can't be located
    (baked into base image only, or non-standard layout) is bucketed under "" (caller
    treats "" as "unknown / leave to reactor").
    """
    out = {}
    for fqcn in classes:
        # A JUnit5 @Nested label is `Outer$Nested` (e.g. jMetal-485's
        # RVEABuilderTest$BuildMethodValidationTests); its source lives in the OUTER
        # class file (`RVEABuilderTest.java`), so strip the `$...` suffix before locating
        # the file — otherwise the find misses, the class falls into the "" bucket, and a
        # cross-module `-pl`/`-Dtest` silently drops the whole owning module (the F2P
        # module never runs -> all F2P read `missing` -> false gate_fail).
        rel = fqcn.split("$")[0].replace(".", "/")
        # find the test source file for this class; tolerate java/kt/scala/groovy
        find = (
            "cd %s && find . \\( -path '*/src/test/*/%s.java' -o "
            "-path '*/src/test/*/%s.kt' -o -path '*/src/test/*/%s.scala' -o "
            "-path '*/src/test/*/%s.groovy' \\) 2>/dev/null | head -1"
            % (CONTAINER_REPO, rel, rel, rel, rel)
        )
        r = E.exec(cid, find)
        path = (r.stdout or "").strip().splitlines()
        path = path[0].strip() if path else ""
        if not path or "/src/test/" not in path:
            out.setdefault("", []).append(fqcn)
            continue
        mod = path.split("/src/test/")[0].lstrip("./").strip("/")
        out.setdefault(mod, []).append(fqcn)
    return out


def build_test_cmd_multi(build_tool, mod_to_classes, offline, build_cache=False):
    """Build a single test command scoped to *multiple* modules (cross-module labels).

    maven : `mvn -B <skips> [-o] -Dtest=<all classes> -Dsurefire.failIfNoSpecifiedTests=false
             -pl mod1,mod2 -am test`  — comma-listed reactor modules, single invocation.
    gradle: `./gradlew <opts> [--offline] :mod1:test :mod2:test --tests A --tests B ...`
             — per-module `test` tasks. `--tests` applies to ALL listed test tasks, so a
             module with no matching class would fail "No tests found for given includes";
             the caller must bake an init script that sets failOnNoMatchingTests=false on
             every Test task (see gradle_nomatch_init) so non-matching modules run 0 tests
             harmlessly instead of aborting the build.

    Falls back to the single-module builder when only one real module is present.
    """
    mods = [m for m in mod_to_classes if m]
    all_classes = [c for cs in mod_to_classes.values() for c in cs]
    if len(mods) <= 1:
        return build_test_cmd(build_tool, all_classes, mods[0] if mods else None, offline,
                              build_cache=build_cache)
    if build_tool == "gradle":
        parts = ["./gradlew", "--no-daemon",
                 "-Porg.gradle.java.installations.auto-download=true"]
        # see build_test_cmd: --build-cache recipe keeps the persistent compile cache
        # (relies on GRADLE_TEST_RERUN_INIT to force fresh Test execution).
        parts += (["--build-cache"] if build_cache else ["--rerun-tasks", "--no-build-cache"])
        if offline:
            parts.append("--offline")
        for m in mods:
            proj = ":" + m.replace("/", ":")
            parts.append(proj + ":test")
        for c in all_classes:
            parts += ["--tests", c]
        return " ".join(parts)
    # maven
    parts = ["mvn", "-B",
             "-Dcheckstyle.skip=true", "-Dcheckstyle.failOnViolation=false",
             "-Dcheckstyle.failsOnError=false",
             # see build_test_cmd: spring-cloud-build gates checkstyle on
             # ${disable.checks}, immune to -Dcheckstyle.skip; harmless elsewhere.
             "-Ddisable.checks=true", "-Ddisable.nohttp.checks=true",
             "-Denforcer.skip=true", "-Denforcer.fail=false",
             "-Dspotless.check.skip=true", "-Dspotless.apply.skip=true",
             "-Dmaven.javadoc.skip=true"]
    if offline:
        parts.append("-o")
    parts.append("-Dtest=" + ",".join(all_classes))
    parts.append("-Dsurefire.failIfNoSpecifiedTests=false")
    parts += ["-pl", ",".join(mods), "-am", "test"]
    return " ".join(parts)


# Gradle init script that disables failOnNoMatchingTests on every Test task, so a
# cross-module `:a:test :b:test --tests X --tests Y` invocation lets each module run only
# its matching subset instead of aborting on the classes it doesn't own. Written to
# ~/.gradle/init.d/ in both warm and gate for gradle cross-module instances.
GRADLE_NOMATCH_INIT = (
    "allprojects {\n"
    "  tasks.withType(Test).configureEach {\n"
    "    filter { setFailOnNoMatchingTests(false) }\n"
    "  }\n"
    "}\n"
)


CLEAR_REPORTS = (
    "find %s -type d \\( -name surefire-reports -o -name junit-platform \\) "
    "-exec rm -rf {} + 2>/dev/null; "
    "find %s -path '*/build/test-results' -type d -exec rm -rf {} + 2>/dev/null; "
    # gradle projects that override buildDir to `target` (hibernate-orm) write here
    "find %s -path '*/target/test-results' -type d -exec rm -rf {} + 2>/dev/null; true"
) % (CONTAINER_REPO, CONTAINER_REPO, CONTAINER_REPO)


def run_and_parse(E, cid, tag, test_cmd, timeout=None):
    """Clear reports, run test_cmd, parse recursively -> (dict, raw_exit, log_tail).

    timeout overrides the per-phase BUILD_TIMEOUT (used for heavyweight modules whose
    cold offline compile exceeds the default, e.g. hibernate-core)."""
    E.exec(cid, "cd %s && %s" % (CONTAINER_REPO, CLEAR_REPORTS))
    r = E.exec(cid, "cd %s && %s > /tmp/run.log 2>&1; echo EXIT=$?"
               % (CONTAINER_REPO, test_cmd), timeout=(timeout or BUILD_TIMEOUT))
    exit_code = None
    m = re.search(r"EXIT=(\d+)", r.stdout or "")
    if m:
        exit_code = int(m.group(1))
    E.exec(cid, "python3 /tmp/_parse.py %s /tmp/%s.json" % (CONTAINER_REPO, tag))
    E.cp_out(cid, "/tmp/%s.json" % tag, "/tmp/%s_%s.json" % (tag, cid[:8]))
    try:
        data = json.load(open("/tmp/%s_%s.json" % (tag, cid[:8])))
    except Exception:
        data = {"pass": [], "fail": []}
    tail = E.exec(cid, "tail -25 /tmp/run.log").stdout
    return data, exit_code, tail


def derive(before, after, base):
    bp, bf = set(before["pass"]), set(before["fail"])
    ap = set(after["pass"])
    before_count = len(bp) + len(bf)
    if before_count > 0:
        return {
            "recipe": "primary",
            "F2P": sorted(bf & ap),
            "P2P": sorted(bp & ap),
            "broke": sorted(bp & set(after["fail"])),
            "needs_review": False,
        }
    # fallback: BEFORE didn't compile
    b0 = set(base["pass"]) if base else set()
    p2p = sorted(b0 & ap)
    f2p = sorted(ap - b0)
    return {
        "recipe": "fallback",
        "F2P": f2p,
        "P2P": p2p,
        "broke": [],
        "needs_review": True,
    }


# -------------------- related-class P2P (F2P=0 fallback) ------------------

RELATED_CAP = 8  # max related test classes to run (bound compute/flakiness)


def production_classes_from_gold(gold_patch):
    """Simple class names of src/main .java/.kt files the gold patch modifies."""
    names = []
    for m in re.findall(r"\+\+\+ b/(\S+\.(?:java|kt))", gold_patch or ""):
        if re.search(r"/src/main/(java|kotlin)/", m):
            names.append(m.split("/")[-1].rsplit(".", 1)[0])
    return sorted(set(names))


def _fq_from_path(p):
    return _test_fq_from_path(p)


def _is_integration(fq):
    simple = fq.rsplit(".", 1)[-1]
    return simple.endswith(("IT", "IntegrationTest")) or ".it." in ("." + fq + ".").lower()


def related_test_classes(E, cid, gold_patch, touched, touched_paths):
    """Discover related test classes that exercise the gold-modified production code.

    Primary: test files referencing a gold-modified production class (grep name/import).
    Fallback (gold has no src/main file): same-package siblings of the touched classes.
    Excludes touched classes and integration tests; capped at RELATED_CAP.
    Returns (classes, dropped_count).
    """
    prod = production_classes_from_gold(gold_patch)
    found = set()
    if prod:
        # grep test tree for any production simple name as a word-boundary token
        pat = r"\b(" + "|".join(re.escape(n) for n in prod) + r")\b"
        r = E.exec(cid, "grep -rlE %s %s/*/src/test %s/src/test 2>/dev/null | "
                        "grep -E '\\.(java|kt)$' || true"
                   % (_q(pat), CONTAINER_REPO, CONTAINER_REPO))
        for line in (r.stdout or "").splitlines():
            fq = _fq_from_path(line.strip())
            if fq:
                found.add(fq)
    if not found:
        # fallback: same-package siblings of touched test classes
        for fq in touched:
            pkg = fq.rsplit(".", 1)[0].replace(".", "/")
            r = E.exec(cid, "find %s -path '*/src/test/*/%s/*' -name '*.java' -o "
                            "-path '*/src/test/*/%s/*' -name '*.kt' 2>/dev/null || true"
                       % (CONTAINER_REPO, pkg, pkg))
            for line in (r.stdout or "").splitlines():
                f = _fq_from_path(line.strip())
                if f:
                    found.add(f)
    # exclude touched + integration; sort for determinism; cap
    cand = sorted(c for c in found if c not in set(touched) and not _is_integration(c))
    dropped = max(0, len(cand) - RELATED_CAP)
    return cand[:RELATED_CAP], dropped


def _q(s):
    """Single-quote a string for bash."""
    return "'" + s.replace("'", "'\\''") + "'"


def related_p2p(E, iid, row, orig, keep_images, keep_f2p):
    """Find genuine P2P from related test classes, preserving a given FAIL_TO_PASS.

    Covers three empty-P2P groups (keep_f2p is what to preserve):
      - cause-(a) new-test-only  (orig=None, keep_f2p = labeled FAIL_TO_PASS)
      - F2P=0 fallback           (keep_f2p = original labeled FAIL_TO_PASS)
      - F2P>=1 enriched, P2P=0   (keep_f2p = the genuine derived FAIL_TO_PASS)
    Runs related classes (or the whole module for sormuras) BASE-clean vs AFTER-gold
    (offline-first, then host). P2P = pass_base & pass_after ; regressions = base-after.
    Never pushes/mutates :v2.
    """
    log = dict(orig) if orig else {"instance_id": iid, "ts": int(time.time())}
    log["related_pass_ran"] = False
    log.setdefault("labeled_F2P", row.get("FAIL_TO_PASS") or [])
    log.setdefault("labeled_P2P", row.get("PASS_TO_PASS") or [])
    keep_f2p = list(keep_f2p or [])
    tag_v1 = GHCR.format(iid.lower()) + ":v1"
    ic = row.get("install_config") or {}
    build_tool = ic.get("build_tool") or "maven"
    module = module_from_cmd(ic.get("test_cmd"))
    touched = touched_test_classes(row.get("test_patch") or "")
    gold = row.get("patch") or row.get("gold_patch") or ""

    p = sh([E.e, "pull", tag_v1], timeout=1800)
    if p.returncode != 0:
        log["related_status"] = "pull_error"
        return log
    cid = sh([E.e, "create", tag_v1, "bash", "-lc", "sleep infinity"]).stdout.strip()
    if not cid:
        log["related_status"] = "create_error"
        return log
    sh([E.e, "start", cid])
    try:
        E.cp(PARSER, cid, "/tmp/_parse.py")
        Path("/tmp/_tp.patch").write_text(row.get("test_patch") or "")
        Path("/tmp/_gp.patch").write_text(gold)
        E.cp("/tmp/_tp.patch", cid, "/tmp/test.patch")
        E.cp("/tmp/_gp.patch", cid, "/tmp/gold.patch")

        # sormuras: -Dtest is ignored -> whole module. Otherwise discover related classes;
        # if none are found we still fall back to a whole-module run (+top-N cap) so an
        # instance can't be stranded at P2P=0 just because no sibling test references the
        # touched prod code.
        wm = detect_sormuras(E, cid)
        log["sormuras_whole_module"] = wm
        if wm:
            related, dropped = [], 0
        else:
            related, dropped = related_test_classes(E, cid, gold, touched, None)
            log["related_dropped"] = dropped
        log["related_classes"] = related if related else (["<whole-module>"] if wm else [])

        def run(offline, whole, classes, reactor=False):
            cmd = build_test_cmd(build_tool, classes, module, offline,
                                 whole_module=whole, reactor=reactor)
            # AFTER first (base + test_patch + gold) — warms the test-runtime cache
            E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdqx 2>/dev/null; "
                        "git apply /tmp/test.patch 2>/dev/null; git apply /tmp/gold.patch" % CONTAINER_REPO)
            after, _, at = run_and_parse(E, cid, "rafter", cmd)
            # BASE (clean) — retry a 0-result base (transient) now that the cache is warm.
            # -x wipes .gitignore'd build output so a prior AFTER run's stale compiled test
            # classes can't poison a whole-module base launch (RED ALERT -> base reads 0).
            base = {"pass": [], "fail": []}
            for _ in range(3):
                E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdqx 2>/dev/null" % CONTAINER_REPO)
                base, _, _ = run_and_parse(E, cid, "rbase", cmd)
                if (len(base["pass"]) + len(base["fail"])) > 0:
                    break
            ran = (len(base["pass"]) + len(base["fail"]) + len(after["pass"]) + len(after["fail"])) > 0
            return base, after, ran, at

        # attempt 1: related classes (or whole module for sormuras)
        use_whole = wm or not related
        classes = [] if use_whole else related
        base, after, ran, tail = run(offline=True, whole=use_whole, classes=classes)
        network = "none"
        if not ran:
            base, after, ran, tail = run(offline=False, whole=use_whole, classes=classes)
            network = "host"
        # attempt 2: related classes ran nothing -> fall back to the whole module
        if not ran and not use_whole:
            use_whole = True
            base, after, ran, tail = run(offline=True, whole=True, classes=[])
            if not ran:
                base, after, ran, tail = run(offline=False, whole=True, classes=[])
                network = "host"
            log["related_fell_back_to_whole_module"] = True
        log["related_network"] = network
        log["related_after_tail"] = redact(tail)[-500:]
        if not ran:
            log["related_status"] = "related_no_tests"
            log["derived_F2P"] = keep_f2p
            log["derived_P2P"] = []
            log["needs_review"] = True
            return log

        bp, ap = set(base["pass"]), set(after["pass"])
        p2p = sorted(bp & ap)
        regr = sorted(bp - ap)
        # never let a P2P entry duplicate a kept F2P method (a preserved F2P can re-appear
        # as passing at BASE in a whole-module run).
        p2p = [m for m in p2p if m not in set(keep_f2p)]
        # attempt 3: the related classes RAN but yielded no P2P (their only passing methods
        # are the kept F2P) -> fall back to the whole module to find genuine guards elsewhere.
        if not use_whole and not p2p:
            b2, a2, ran2, tail2 = run(offline=True, whole=True, classes=[])
            if not ran2:
                b2, a2, ran2, tail2 = run(offline=False, whole=True, classes=[])
                network = "host"
            if ran2:
                use_whole = True
                base, after, tail = b2, a2, tail2
                bp, ap = set(base["pass"]), set(after["pass"])
                p2p = [m for m in sorted(bp & ap) if m not in set(keep_f2p)]
                regr = sorted(bp - ap)
                log["related_after_tail"] = redact(tail)[-500:]
                log["related_fell_back_to_whole_module"] = "p2p0"
        # reactor retry: whole-module ran but base produced NO passes -> the touched module
        # runs 0 tests at base (its only test was the gold test, now checked out). Widen to
        # the full reactor so sibling modules holding the real regression guards get tested.
        if use_whole and module and not bp:
            b3, a3, ran3, tail3 = run(offline=True, whole=True, classes=[], reactor=True)
            if not (b3["pass"]):
                b3, a3, ran3, tail3 = run(offline=False, whole=True, classes=[], reactor=True)
                network = "host"
            if b3["pass"]:
                base, after, tail = b3, a3, tail3
                bp, ap = set(base["pass"]), set(after["pass"])
                p2p = [m for m in sorted(bp & ap) if m not in set(keep_f2p)]
                regr = sorted(bp - ap)
                log["related_after_tail"] = redact(tail)[-500:]
                log["related_reactor_fallback"] = True
        # whole-module P2P must be CAPPED to a bounded related-class set (user decision):
        # touched U related classes; if that yields nothing but the module has stable
        # passes, keep up to RELATED_CAP classes (most-methods-first) so P2P stays >=1.
        if use_whole:
            n_before = len(p2p)
            scope = set(touched) | set(related)
            scoped = scope_p2p_to_classes(p2p, scope)
            if not scoped and p2p:
                by_cls = {}
                for m in p2p:
                    by_cls.setdefault(m.split("::", 1)[0], []).append(m)
                pick = sorted(by_cls, key=lambda c: (-len(by_cls[c]), c))[:RELATED_CAP]
                scoped = sorted(m for c in pick for m in by_cls[c])
                log["p2p_topN_classes"] = pick
                log["p2p_topN_fallback"] = True
            p2p = scoped
            log["p2p_module_wide_n"] = n_before
            log["p2p_scoped_to_related"] = True
        log["related_pass_ran"] = True
        log["related_status"] = "ok"
        log["status"] = "ok"                                 # enable NEW_JSONL emit (cause-a)
        log["derived_F2P"] = keep_f2p                        # preserved F2P (see docstring)
        log["derived_P2P"] = p2p                             # genuine related guards
        log["related_regressions"] = regr
        log["needs_review"] = True
        return log
    finally:
        sh([E.e, "rm", "-f", cid])
        if not keep_images:
            sh([E.e, "rmi", tag_v1])


# ----------------------------- per-instance -------------------------------

def detect_sormuras(E, cid):
    """True if the repo builds tests with de.sormuras.junit:junit-platform-maven-plugin,
    which ignores Surefire's -Dtest=<Class> filter (so we must run the whole module)."""
    r = E.exec(cid, "grep -rl 'junit-platform-maven-plugin' %s --include=pom.xml 2>/dev/null | head -1"
               % CONTAINER_REPO)
    return bool((r.stdout or "").strip())


def scope_f2p_to_touched(f2p, touched):
    """Keep only F2P methods whose classname (before ::) is a touched test class.

    Used after a whole-module run: the module-wide fail->pass set may include
    transitions in classes this PR never touched; F2P must be the PR's own targets.
    """
    tset = set(touched or [])
    if not tset:
        return f2p
    return [m for m in f2p if m.split("::", 1)[0] in tset]


def scope_p2p_to_classes(p2p, classes):
    """Cap a P2P set to methods whose classname (before ::) is in `classes`.

    User decision: whole-module (sormuras) P2P must be **capped to N related test
    classes** (touched U related classes referencing the gold-modified prod code),
    not left module-wide. Bounds eval cost while keeping genuine regression guards.
    Empty class set => leave unchanged (no scoping signal available).
    """
    cset = set(classes or [])
    if not cset:
        return p2p
    return [m for m in p2p if m.split("::", 1)[0] in cset]


def enrich_one(E, iid, row, do_push, keep_images):
    log = {"instance_id": iid, "ts": int(time.time())}
    tag_v1 = GHCR.format(iid.lower()) + ":v1"
    tag_v2 = GHCR.format(iid.lower()) + ":v2"
    ic = row.get("install_config") or {}
    build_tool = ic.get("build_tool") or "maven"
    module = module_from_cmd(ic.get("test_cmd"))
    classes = touched_test_classes(row.get("test_patch") or "")
    log.update(build_tool=build_tool, module=module, n_classes=len(classes),
               classes=classes,
               labeled_F2P=row.get("FAIL_TO_PASS") or [],
               labeled_P2P=row.get("PASS_TO_PASS") or [])
    if not classes:
        log["status"] = "skip_no_test_classes"
        return log

    # pull
    p = sh([E.e, "pull", tag_v1], timeout=1800)
    if p.returncode != 0:
        log["status"] = "pull_error"
        log["error"] = redact(p.stderr)[-400:]
        return log

    cid = sh([E.e, "create", tag_v1, "bash", "-lc", "sleep infinity"]).stdout.strip()
    if not cid:
        log["status"] = "create_error"
        return log
    sh([E.e, "start", cid])
    try:
        # locate repo + verify base_commit
        rr = E.exec(cid, "cd %s && git rev-parse HEAD" % CONTAINER_REPO)
        head = (rr.stdout or "").strip()
        log["head_matches_base"] = (head == row.get("base_commit"))
        # stage tools/patches
        E.cp(PARSER, cid, "/tmp/_parse.py")
        Path("/tmp/_tp.patch").write_text(row.get("test_patch") or "")
        Path("/tmp/_gp.patch").write_text(row.get("patch") or row.get("gold_patch") or "")
        E.cp("/tmp/_tp.patch", cid, "/tmp/test.patch")
        E.cp("/tmp/_gp.patch", cid, "/tmp/gold.patch")
        # patch applicability
        chk = E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdq 2>/dev/null; "
                          "git apply --check /tmp/test.patch && echo TP_OK; "
                          "git apply /tmp/test.patch 2>/dev/null && git apply --check /tmp/gold.patch && echo GP_OK; "
                          "git checkout -- . 2>/dev/null; git clean -fdq 2>/dev/null; true" % CONTAINER_REPO)
        log["test_patch_applies"] = "TP_OK" in chk.stdout
        log["gold_patch_applies"] = "GP_OK" in chk.stdout

        # sormuras junit-platform-maven-plugin ignores -Dtest scoping -> run whole module
        whole_module = detect_sormuras(E, cid)
        log["sormuras_whole_module"] = whole_module

        def phases(offline):
            # BEFORE = base + test_patch
            E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdq 2>/dev/null; "
                        "git apply /tmp/test.patch" % CONTAINER_REPO)
            cmd = build_test_cmd(build_tool, classes, module, offline, whole_module=whole_module)
            before, be, bt = run_and_parse(E, cid, "before", cmd)
            # AFTER = + gold
            E.exec(cid, "cd %s && git apply /tmp/gold.patch" % CONTAINER_REPO)
            after, ae, at = run_and_parse(E, cid, "after", cmd)
            base = None
            if (len(before["pass"]) + len(before["fail"])) == 0 and (len(after["pass"]) + len(after["fail"])) > 0:
                # fallback path. The base run is the FIRST network-heavy fetch and can eat
                # a Maven-Central 429 (0 tests) while AFTER — warm cache — succeeds; that
                # would wrongly collapse P2P to 0. Since AFTER proved the module runs,
                # a 0-result base is almost certainly a cold-fetch transient: retry it.
                # NOTE: use `git clean -fdqx` (the -x) — plain -fdq keeps .gitignore'd
                # build output (target/, build/). The AFTER run compiles the patched/new
                # test classes there; checkout removes the *source* but the stale .class
                # persists, and a whole-module launcher then loads that orphaned class ->
                # linkage failure -> module aborts -> base wrongly reads 0. -x wipes it.
                for _ in range(3):
                    E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdqx 2>/dev/null" % CONTAINER_REPO)
                    base, _, _ = run_and_parse(E, cid, "base", cmd)
                    if (len(base["pass"]) + len(base["fail"])) > 0:
                        break
            after_ran = (len(after["pass"]) + len(after["fail"])) > 0
            return before, after, base, after_ran, at

        # try offline, then online
        before, after, base, after_ran, tail = phases(offline=True)
        network = "none"
        if not after_ran:
            before, after, base, after_ran, tail = phases(offline=False)
            network = "host"
        log["network"] = network
        log["after_tail"] = redact(tail)[-600:]

        if not after_ran:
            log["status"] = "enrich_error"
            log["counts"] = {"before": len(before["pass"]) + len(before["fail"]),
                             "after": 0}
            return log

        d = derive(before, after, base)
        gold = row.get("patch") or row.get("gold_patch") or ""
        if whole_module:
            # whole-module runs observe transitions in ALL module classes.
            # F2P: scope module-wide fail->pass to the PR's own touched test classes.
            d["F2P"] = scope_f2p_to_touched(d["F2P"], classes)
            # P2P: cap the module-wide pass&pass set to a bounded related-class set
            # (touched U related classes referencing the gold-modified prod code),
            # per the "P2P capped to N related classes" decision.
            related, dropped = related_test_classes(E, cid, gold, classes, None)
            p2p_scope = set(classes) | set(related)
            module_p2p = list(d["P2P"])
            n_before = len(module_p2p)
            scoped = scope_p2p_to_classes(module_p2p, p2p_scope)
            log["related_classes"] = related
            log["related_dropped"] = dropped
            log["p2p_scoped_to_related"] = True
            log["p2p_module_wide_n"] = n_before
            # If touched U related classes yield NO stable P2P but the module does
            # (touched class is all-F2P and no related test references the prod code),
            # still keep the image bounded AND ready: pick up to RELATED_CAP classes
            # from the module-wide P2P (deterministic: most-methods first, then name).
            if not scoped and module_p2p:
                by_cls = {}
                for m in module_p2p:
                    by_cls.setdefault(m.split("::", 1)[0], []).append(m)
                pick = sorted(by_cls, key=lambda c: (-len(by_cls[c]), c))[:RELATED_CAP]
                scoped = sorted(m for c in pick for m in by_cls[c])
                log["p2p_topN_classes"] = pick
                log["p2p_topN_fallback"] = True
            d["P2P"] = scoped
            # F2P=0 whole-module (modified-in-place test: base-clean / before runs the
            # OLD body which already passes -> the fail->pass transition is unobservable).
            # Keep the original F2P label (never demote a real PR fix-target) and drop
            # those methods from P2P. Applies under both recipes.
            if not d["F2P"]:
                kept = list(row.get("FAIL_TO_PASS") or [])
                d["F2P"] = kept
                d["P2P"] = [m for m in d["P2P"] if m not in set(kept)]
                log["fallback_no_f2p"] = True
        log.update(recipe=d["recipe"], needs_review=d["needs_review"],
                   derived_F2P=d["F2P"], derived_P2P=d["P2P"], broke=d["broke"],
                   counts={"before_pass": len(before["pass"]), "before_fail": len(before["fail"]),
                           "after_pass": len(after["pass"]), "after_fail": len(after["fail"]),
                           "base_pass": (len(base["pass"]) if base else None)})
        # persist raw phase sets so the fallback audit is one-glance in the .md
        # (before is empty for fallback since it didn't compile; base is only run for fallback)
        log["phase_before_compiled"] = (len(before["pass"]) + len(before["fail"])) > 0
        log["phase_after_pass"] = sorted(after["pass"])
        log["phase_base_pass"] = sorted(base["pass"]) if base else None
        # gold-induced sibling regression: passed at BASE (clean) but fails after test+gold.
        # the fallback recipe drops these (broke=[]); surface them explicitly for review.
        if base is not None:
            log["gold_regressions"] = sorted(set(base["pass"]) - set(after["pass"]))
        # sanity: labeled F2P should be covered (method-level; class-level labels can't be checked)
        lab = set(row.get("FAIL_TO_PASS") or [])
        method_labels = {x for x in lab if "::" in x}
        log["labeled_f2p_not_in_derived"] = sorted(method_labels - set(d["F2P"]))
        # F2P=0 under fallback: BASE-clean runs the *unpatched* test, so the fail->pass
        # transition is unobservable; must NOT demote the original F2P to P2P. Flag it;
        # the --related-p2p pass fills genuine P2P from related classes.
        if d["recipe"] == "fallback" and not d["F2P"]:
            log["fallback_no_f2p"] = True
        log["status"] = "ok" if d["broke"] == [] else "ok_with_broke"

        # v2 push if we needed the network (infra like oshi)
        if network == "host" and do_push:
            v2 = push_v2(E, cid, tag_v2, build_tool, classes, module, whole_module)
            log.update(v2)
        elif network == "host":
            log["v2"] = "needed_but_push_disabled"
        return log
    finally:
        sh([E.e, "rm", "-f", cid])
        if not keep_images:
            sh([E.e, "rmi", tag_v1])
            sh([E.e, "rmi", tag_v2])  # no-op if absent


def push_v2(E, cid, tag_v2, build_tool, classes, module, whole_module=False):
    """Warm cache is already populated by the online run; verify offline, reset, commit, push."""
    out = {}
    # offline re-verify: prove the cache is complete without network flags
    E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdq 2>/dev/null; "
                "git apply /tmp/test.patch && git apply /tmp/gold.patch" % CONTAINER_REPO)
    cmd = build_test_cmd(build_tool, classes, module, offline=True, whole_module=whole_module)
    data, _, _ = run_and_parse(E, cid, "v2chk", cmd)
    out["v2_offline_after_pass"] = len(data["pass"])
    out["v2_offline_ok"] = (len(data["pass"]) + len(data["fail"])) > 0
    # gate: only push a :v2 whose cache is proven complete offline. If the offline
    # re-verify ran no tests, the cache is still incomplete -> do NOT push a bad image.
    if not out["v2_offline_ok"]:
        out["v2_status"] = "skipped_offline_fail"
        print("    !! v2 offline re-verify ran 0 tests -> NOT pushing (cache incomplete)")
        return out
    # reset to clean base_commit so the pushed image is pristine (warm cache kept, outside repo)
    E.exec(cid, "cd %s && git checkout -- . 2>/dev/null; git clean -fdq 2>/dev/null" % CONTAINER_REPO)
    c = sh([E.e, "commit", cid, tag_v2], timeout=600)
    if c.returncode != 0:
        out["v2_status"] = "commit_error"
        out["v2_error"] = redact(c.stderr)[-300:]
        return out
    pu = sh([E.e, "push", tag_v2], timeout=3600)
    out["v2_status"] = "pushed" if pu.returncode == 0 else "push_error"
    if pu.returncode != 0:
        out["v2_error"] = redact(pu.stderr)[-300:]
    else:
        out["v2_image"] = tag_v2
    return out


# ----------------------------- reporting ----------------------------------

def load_done():
    done = {}
    if RESULTS.exists():
        for line in RESULTS.open():
            try:
                r = json.loads(line)
                done[r["instance_id"]] = r
            except Exception:
                pass
    return done


def _fmt_methods(methods, cap=40):
    """Collapsible <details> list of method ids, capped for readability."""
    methods = list(methods)
    shown = methods[:cap]
    more = len(methods) - len(shown)
    body = "\n".join(f"  - `{m}`" for m in shown)
    if more > 0:
        body += f"\n  - _… +{more} more (full list in `p2p_enrichment_2026.results.jsonl`)_"
    return body


def _write_fallback_audit(f, r):
    """Dump BASE (clean) vs AFTER (base+test+gold) passing sets for a fallback instance.

    Uses persisted raw sets (phase_base_pass / phase_after_pass) when present. For
    rows written before raw-set persistence, reconstruct exactly:
    AFTER-pass = derived_F2P ∪ derived_P2P; (BASE ∩ AFTER) = derived_P2P.
    """
    df = set(r.get("derived_F2P") or [])
    dp = set(r.get("derived_P2P") or [])
    base_pass = r.get("phase_base_pass")
    after_pass = r.get("phase_after_pass")
    f.write("- <details><summary>fallback BASE/AFTER audit</summary>\n\n")
    if after_pass is None:
        # pre-persistence row: reconstruct
        after_pass = sorted(df | dp)
        f.write(f"  **AFTER (base+test+gold) passing — {len(after_pass)}** "
                f"_(reconstructed = derived F2P ∪ P2P)_\n{_fmt_methods(after_pass)}\n\n")
        f.write(f"  **also passing at BASE (clean) → P2P — {len(dp)}**\n{_fmt_methods(sorted(dp))}\n\n")
        f.write(f"  **NOT passing at BASE (new/failing before) → F2P — {len(df)}**\n{_fmt_methods(sorted(df))}\n\n")
        f.write("  ⚠️ _raw BASE-only set not captured for this row (pre-persistence); "
                "gold-induced sibling regressions can't be shown — re-run to detect._\n\n")
    else:
        base_pass = base_pass or []
        f.write(f"  **BASE (clean) passing — {len(base_pass)}**\n{_fmt_methods(sorted(base_pass))}\n\n")
        f.write(f"  **AFTER (base+test+gold) passing — {len(after_pass)}**\n{_fmt_methods(sorted(after_pass))}\n\n")
        reg = r.get("gold_regressions") or []
        if reg:
            f.write(f"  **⚠️ passed BASE but FAILS after gold (potential regression) — {len(reg)}**\n"
                    f"{_fmt_methods(sorted(reg))}\n\n")
        else:
            f.write("  ✅ no BASE-passing method regressed after gold\n\n")
    f.write("  </details>\n")


def write_md(results):
    order = {"ok": 0, "ok_with_broke": 1, "enrich_error": 2, "pull_error": 3,
             "skip_no_test_classes": 4, "create_error": 5}
    rows = sorted(results.values(), key=lambda r: (order.get(r.get("status"), 9), r["instance_id"]))
    n_ok = sum(1 for r in rows if r.get("status", "").startswith("ok"))
    n_relabel = sum(1 for r in rows if r.get("status", "").startswith("ok")
                    and (r.get("derived_P2P") or r.get("derived_F2P")))
    n_v2 = sum(1 for r in rows if r.get("v2_status") == "pushed")
    v2_skipped = [r["instance_id"] for r in rows if r.get("v2_status") == "skipped_offline_fail"]
    with MD.open("w") as f:
        f.write("# P2P / F2P enrichment — 2026 empty-P2P (cause-b) instances\n\n")
        f.write("Generated by `enrich_p2p.py`. For each instance we re-ran the **full touched "
                "test classes** at BEFORE (base+test_patch) / AFTER (+gold) — and BASE (clean) "
                "when BEFORE won't compile — then derived F2P/P2P compile-aware. Offline first "
                "(baked cache); instances that needed the network got a cache-warmed **:v2** pushed.\n\n")
        f.write("| metric | value |\n|---|---|\n")
        f.write(f"| instances processed | {len(rows)} |\n")
        f.write(f"| enriched ok | {n_ok} |\n")
        f.write(f"| with recoverable P2P/F2P change | {n_relabel} |\n")
        f.write(f"| :v2 images pushed (infra) | {n_v2} |\n")
        f.write(f"| :v2 skipped — offline re-verify ran 0 tests | {len(v2_skipped)} |\n\n")
        if v2_skipped:
            f.write("**:v2 NOT pushed (cache still incomplete offline)** — needed the network but "
                    "the offline (`-o`/`--offline`) re-verify ran no tests, so pushing would ship a "
                    "non-offline-complete image:\n")
            for iid in v2_skipped:
                f.write(f"- `{iid}`\n")
            f.write("\n")
        f.write("`recipe=primary` = BEFORE compiled (SWE-bench-faithful). "
                "`recipe=fallback` = BEFORE wouldn't compile (test refs new prod API); "
                "P2P from base-clean, **needs manual review**.\n\n")
        f.write("---\n\n## Per-instance\n\n")
        for r in rows:
            f.write(f"### `{r['instance_id']}` — {r.get('status','?')}\n\n")
            f.write(f"- build: **{r.get('build_tool')}**, module `{r.get('module')}`, "
                    f"{r.get('n_classes',0)} touched test class(es); network=`{r.get('network','-')}`; "
                    f"recipe=`{r.get('recipe','-')}`\n")
            lf, lp = r.get("labeled_F2P", []), r.get("labeled_P2P", [])
            df, dp = r.get("derived_F2P"), r.get("derived_P2P")
            f.write(f"- labeled: F2P={len(lf)}, P2P={len(lp)}\n")
            if r.get("fallback_no_f2p"):
                nrel = len(r.get("related_classes") or [])
                f.write(f"- **F2P=0 (unobservable transition) → original F2P kept "
                        f"({len(lf)} methods)**; P2P from {nrel} related class(es) "
                        f"→ {len(dp or [])} genuine guard(s)"
                        + (f" _(capped from {r['p2p_module_wide_n']} module-wide)_"
                           if r.get("p2p_module_wide_n") is not None else "")
                        + (" _(needs review)_" if r.get("needs_review") else "") + "\n")
                if r.get("related_classes"):
                    f.write(f"  - related classes: {', '.join(r['related_classes'])}"
                            + (f" _(+{r.get('related_dropped')} dropped by cap)_"
                               if r.get("related_dropped") else "") + "\n")
                if r.get("related_regressions"):
                    f.write(f"  - ⚠️ related P2P regressed by gold "
                            f"({len(r['related_regressions'])}): {r['related_regressions'][:5]}\n")
                if r.get("related_status") and r["related_status"] != "ok":
                    f.write(f"  - related status: `{r['related_status']}`\n")
            elif df is not None:
                f.write(f"- **derived: F2P={len(df)}, P2P={len(dp)}**"
                        + (f"  _(needs review)_" if r.get("needs_review") else "") + "\n")
            if r.get("broke"):
                f.write(f"- ⚠️ pass→fail after gold ({len(r['broke'])}): {r['broke'][:5]}\n")
            if r.get("labeled_f2p_not_in_derived"):
                f.write(f"- ⚠️ labeled F2P not passing after gold: {r['labeled_f2p_not_in_derived'][:5]}\n")
            # fallback audit: raw BASE (clean) vs AFTER (base+test+gold) passing sets
            if r.get("recipe") == "fallback":
                _write_fallback_audit(f, r)
            if r.get("v2_status"):
                f.write(f"- v2: **{r['v2_status']}**"
                        + (f" (`{r.get('v2_image')}`, offline-after={r.get('v2_offline_after_pass')})"
                           if r.get("v2_status") == "pushed" else "") + "\n")
            if r.get("error"):
                f.write(f"- error: `{r['error'][:200]}`\n")
            f.write("\n")


def write_relabel_and_jsonl(results, dataset_rows_2026):
    # relabel diff (human-readable)
    changed = []
    for r in results.values():
        if not r.get("status", "").startswith("ok"):
            continue
        if r.get("derived_F2P") is None:
            continue
        lf, lp = set(r.get("labeled_F2P", [])), set(r.get("labeled_P2P", []))
        df, dp = set(r.get("derived_F2P")), set(r.get("derived_P2P"))
        if df != lf or dp != lp:
            changed.append(r)
    with RELABEL.open("w") as f:
        f.write("# Proposed F2P/P2P relabel — 2026 (from enrich_p2p.py)\n")
        f.write(f"# {len(changed)} instances change. recipe=fallback => review manually.\n\n")
        for r in sorted(changed, key=lambda x: x["instance_id"]):
            f.write(f"## {r['instance_id']}  (recipe={r.get('recipe')}"
                    + (", F2P0_KEPT" if r.get("fallback_no_f2p") else "")
                    + (", NEEDS_REVIEW" if r.get("needs_review") else "") + ")\n")
            if r.get("fallback_no_f2p"):
                f.write(f"  FAIL_TO_PASS: kept ({len(r['derived_F2P'])}) — F2P=0 fallback, "
                        f"original label preserved\n")
            else:
                f.write(f"  FAIL_TO_PASS: {len(r.get('labeled_F2P',[]))} -> {len(r['derived_F2P'])}\n")
            for m in r["derived_F2P"]:
                mark = " " if m in set(r.get("labeled_F2P", [])) else "+"
                f.write(f"    {mark} {m}\n")
            f.write(f"  PASS_TO_PASS: {len(r.get('labeled_P2P',[]))} -> {len(r['derived_P2P'])}\n")
            for m in r["derived_P2P"][:40]:
                f.write(f"    + {m}\n")
            if len(r["derived_P2P"]) > 40:
                f.write(f"    ... (+{len(r['derived_P2P'])-40} more)\n")
            f.write("\n")

    # updated 2026 jsonl (all 2026 rows; enriched ones get new F2P/P2P)
    by_id = {r["instance_id"]: r for r in results.values()}
    with NEW_JSONL.open("w") as f:
        for row in dataset_rows_2026:
            iid = row.get("instance_id") or row.get("task_id")
            r = by_id.get(iid)
            if r and r.get("status", "").startswith("ok") and r.get("derived_F2P") is not None:
                row = dict(row)
                f2p = r["derived_F2P"]
                # F2P=0 fallback: never wipe the original label (unobservable transition)
                if r.get("fallback_no_f2p") and not f2p:
                    f2p = r.get("labeled_F2P") or row.get("FAIL_TO_PASS") or []
                row["FAIL_TO_PASS"] = f2p
                row["PASS_TO_PASS"] = r["derived_P2P"]
                meta = dict(row.get("metadata") or {})
                meta["p2p_enrichment"] = {"recipe": r.get("recipe"),
                                          "needs_review": r.get("needs_review", False),
                                          "network": r.get("network"),
                                          "fallback_no_f2p": bool(r.get("fallback_no_f2p")),
                                          "p2p_source": ("related_classes"
                                                         if r.get("related_pass_ran") else None)}
                row["metadata"] = meta
            f.write(json.dumps(row) + "\n")
    return len(changed)


def year_of(row):
    for k in ("merged_at", "created_at"):
        v = row.get(k) or (row.get("meta") or {}).get(k) or (row.get("metadata") or {}).get(k)
        if v:
            return str(v)[:4]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-file", default="/tmp/causeb_2026.json")
    ap.add_argument("--only", default=None, help="comma-separated iids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--push", action="store_true", help="commit+push :v2 for infra instances")
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="regenerate .md/diff/jsonl from results")
    ap.add_argument("--force", action="store_true",
                    help="re-run --only targets even if already done with a good status")
    ap.add_argument("--related-p2p", action="store_true",
                    help="second pass: for F2P=0 fallback instances, find genuine P2P from "
                         "related test classes (keeps original F2P; never pushes :v2)")
    args = ap.parse_args()

    E = Engine(args.engine)
    # dataset
    all_rows = [json.loads(l) for l in DATASET.open()]
    by_id = {(r.get("instance_id") or r.get("task_id")): r for r in all_rows}
    rows_2026 = [r for r in all_rows if year_of(r) == "2026"]

    if args.only:
        targets = args.only.split(",")
    else:
        targets = json.load(open(args.instances_file))
    if args.limit:
        targets = targets[:args.limit]

    results = load_done()

    def ghcr_login():
        tok = None
        for line in (REPO_ROOT / ".env").open():
            if line.startswith("GHRIO_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip('"').strip("'")
        if tok:
            subprocess.run([args.engine, "login", "ghcr.io", "--username", "mmerler",
                            "--password-stdin"], input=tok, text=True, capture_output=True)

    if args.related_p2p:
        # second pass over ALL empty-P2P groups: mine genuine P2P from related classes
        # while PRESERVING each instance's correct FAIL_TO_PASS.
        ghcr_login()

        def labeled_f2p(iid):
            return (by_id.get(iid, {}) or {}).get("FAIL_TO_PASS") or []

        master = {}
        MASTER = OUT_DIR / "master_2026_readiness.json"
        if MASTER.exists():
            master = json.load(open(MASTER))

        def cat_ids(cat):
            out = []
            for x in master.get(cat, []):
                out.append(x if isinstance(x, str) else (x.get("instance_id") or x.get("iid")))
            return out

        # build worklist of (iid, orig_row_or_None, keep_f2p)
        worklist, seen = [], set()
        # group 3: enriched with genuine F2P>=1 but P2P=0 -> keep derived F2P
        for iid, r in results.items():
            if r.get("related_pass_ran") or iid in seen:
                continue
            if (r.get("status") in ("ok", "ok_with_broke")
                    and (r.get("derived_F2P") or []) and not (r.get("derived_P2P") or [])):
                worklist.append((iid, r, list(r.get("derived_F2P")))); seen.add(iid)
        # group 2: F2P=0 fallback -> keep ORIGINAL labeled F2P (transition unobservable)
        for iid, r in results.items():
            if r.get("related_pass_ran") or iid in seen:
                continue
            if r.get("recipe") == "fallback" and not (r.get("derived_F2P") or []):
                worklist.append((iid, r, labeled_f2p(iid))); seen.add(iid)
        # group 1: cause-(a) new-test-only, not in batch -> keep labeled F2P
        for iid in cat_ids("need_p2p_notinbatch_causeA"):
            if iid in seen:
                continue
            worklist.append((iid, results.get(iid), labeled_f2p(iid))); seen.add(iid)

        if args.only:
            only = set(args.only.split(","))
            wl_ids = {w[0] for w in worklist}
            worklist = [w for w in worklist if w[0] in only]
            # allow forcing an iid not auto-selected (keep derived F2P if present, else labeled)
            for iid in only - wl_ids:
                r = results.get(iid)
                kf = (r.get("derived_F2P") if r and (r.get("derived_F2P") or []) else labeled_f2p(iid)) or []
                worklist.append((iid, r, list(kf)))

        print(f"[related-p2p] {len(worklist)} instance(s) to process "
              f"(groups: enriched-P2P0 / fallback-F2P0 / cause-a)", flush=True)
        for i, (iid, orig, keep_f2p) in enumerate(worklist):
            if iid not in by_id:
                print(f"[{i+1}/{len(worklist)}] {iid} NOT in dataset", flush=True)
                continue
            print(f"[{i+1}/{len(worklist)}] related-p2p {iid} (keep F2P={len(keep_f2p)}) ...", flush=True)
            t0 = time.time()
            try:
                res = related_p2p(E, iid, by_id[iid], orig, args.keep_images, keep_f2p)
            except subprocess.TimeoutExpired:
                res = dict(orig) if orig else {"instance_id": iid}
                res["related_status"] = "timeout"
            except Exception as ex:
                res = dict(orig) if orig else {"instance_id": iid}
                res["related_status"] = "exception"; res["related_error"] = str(ex)[:300]
            res["related_secs"] = round(time.time() - t0, 1)
            results[iid] = res
            with RESULTS.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"    -> related={res.get('related_status')} "
                  f"(kept F2P {len(res.get('derived_F2P') or [])}, "
                  f"related P2P {len(res.get('derived_P2P') or [])}, "
                  f"{len(res.get('related_classes') or [])} classes, {res['related_secs']}s)",
                  flush=True)
            write_md(results)
        write_md(results)
        n = write_relabel_and_jsonl(results, rows_2026)
        print(f"\nWrote {MD}, {RELABEL} ({n} relabels), {NEW_JSONL}")
        return

    if not args.report_only:
        ghcr_login()
        for i, iid in enumerate(targets):
            if (not args.force) and iid in results and results[iid].get("status") not in (None, "enrich_error", "pull_error"):
                print(f"[{i+1}/{len(targets)}] skip {iid} (done: {results[iid].get('status')})", flush=True)
                continue
            if iid not in by_id:
                print(f"[{i+1}/{len(targets)}] {iid} NOT in dataset", flush=True)
                continue
            print(f"[{i+1}/{len(targets)}] enrich {iid} ...", flush=True)
            t0 = time.time()
            try:
                res = enrich_one(E, iid, by_id[iid], args.push, args.keep_images)
            except subprocess.TimeoutExpired:
                res = {"instance_id": iid, "status": "timeout"}
            except Exception as ex:
                res = {"instance_id": iid, "status": "exception", "error": str(ex)[:300]}
            res["secs"] = round(time.time() - t0, 1)
            results[iid] = res
            with RESULTS.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"    -> {res.get('status')} (F2P {len(res.get('derived_F2P') or [])}, "
                  f"P2P {len(res.get('derived_P2P') or [])}, {res['secs']}s, v2={res.get('v2_status','-')})",
                  flush=True)
            write_md(results)  # keep md current

    write_md(results)
    n = write_relabel_and_jsonl(results, rows_2026)
    print(f"\nWrote {MD}, {RELABEL} ({n} relabels), {NEW_JSONL}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""#50 sweep: build + STRONG-offline-verify + push a :v2 gold image per 2026 instance.

For each instance in sweep_worklist.jsonl that lacks a :v2 tag:
  1. pull :v1, warm the test-runtime cache ONLINE (recipe-specific pre-hooks), then
     `git clean -fdqx` and `podman commit` a local :v2 (pristine base + warm cache).
  2. STRONG GATE — in a FRESH `--network=none` container from the committed :v2, prove
     readiness fully OFFLINE (explicit -o/--offline flags, not just network isolation):
        BEFORE-P2P : pristine base (NO test_patch), scoped to P2P classes -> ALL pass
        BEFORE-F2P : base + test_patch, scoped to F2P classes           -> NONE pass
        AFTER      : base + test_patch + gold, all label classes         -> ALL pass
     P2P is observed on the PRISTINE base so compile-coupled test_patches (the new test
     references gold-only symbols -> compileTestJava fails) don't suppress pre-existing
     sibling P2P. Mirrors enrich_p2p's fallback `base` run + the jbang-2439 proto.
  3. push :v2 to GHCR ONLY if the offline gate passes. Then rmi to bound disk.

Recipes (pre-warm hooks; the gate is identical for all):
  generic — warm online, no pin.
  b1/jbang — bake /root/.gradle/init.d/pin.gradle force <coord> (concrete version in the
             dynamic range -> no metadata HEAD -> no Central 429). jbang F2P is a single
             hermetic manifest test; its P2P (TestArguments) is pre-existing.
  b2      — maven build_test_cmd already uses system `mvn` (avoids ./mvnw 429); additionally
             pre-seed the boot-dependencies BOM POMs via mirror, delete _remote.repositories
             origin markers, and BAKE the resolver env var into the committed image so the
             offline gate (fresh container) inherits it. (memory: b2-initializr-offline-recipe)

Resumable: skips instances whose :v2 already exists on GHCR or that the ledger marks pushed.
Nothing is pushed unless its offline gate passes -> a mislabeled/under-warmed image is
recorded as a failure for follow-up, never shipped.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import enrich_p2p as EP
from enrich_p2p import (Engine, sh, build_test_cmd, module_from_cmd, redact,
                        run_and_parse, GHCR, CONTAINER_REPO, PARSER, detect_sormuras)
from evaluate import test_status as _test_status

HERE = Path(__file__).parent
LEDGER = HERE / "sweep_v2_ledger.jsonl"
LOGDIR = HERE / "sweep_v2_logs"
WARM_TIMEOUT = 2400
GATE_TIMEOUT = 1800

# B1 / jbang gradle pins: concrete version inside the dynamic range (memory: b1-jaxb-pin).
PIN = {
    "jbangdev__jbang-2461": "junit:junit-dep:4.11",
    "jbangdev__jbang-2439": "junit:junit-dep:4.11",
    "spring-projects__spring-boot-49591": "org.bouncycastle:bcprov-jdk18on:1.81",
    "spring-projects__spring-boot-50429": "org.glassfish.jaxb:jaxb-runtime:2.3.9",
    "spring-projects__spring-boot-50624": "org.glassfish.jaxb:jaxb-runtime:2.3.9",
}
# B2 boot-dependencies BOM versions the Initializr resolver pulls at test runtime.
B2_BOMS = {"spring-io__start.spring.io-2195": ["4.0.0", "3.5.0"]}
B2_ENV = "APPLICATION_MAVENVERSIONRESOLVER_CACHEDIRECTORY=/root/.m2/repository"

# gmirror recipe (hibernate-orm): configuring the build requires building the
# includeBuild `local-build-plugins`, which applies com.diffplug.spotless -> transitive
# deps (durian-core/io/collect, org.eclipse.jgit, spotless-lib/-extra) that are unwarmed
# and get IP-level 429 from repo.maven.apache.org on our egress. Route plugin+dependency
# resolution through Google's Maven Central mirror (identical artifacts, no throttling) so
# the ONLINE warm phase can populate ~/.gradle; the mirror is committed into :v2 but the
# offline gate runs --network=none so it never re-fetches. Keep gradlePluginPortal so the
# spotless PLUGIN MARKER (portal-only, not on Central) still resolves.
GMIRROR_INIT = """\
def MIRROR = 'https://maven-central.storage-download.googleapis.com/maven2/'
gradle.settingsEvaluated { settings ->
    settings.pluginManagement.repositories {
        gradlePluginPortal()
        maven { url MIRROR }
    }
    try { settings.dependencyResolutionManagement.repositories { maven { url MIRROR } } } catch (ignored) {}
}
gradle.beforeProject { p ->
    p.buildscript.repositories { maven { url MIRROR } }
    p.repositories { maven { url MIRROR } }
}
"""


def label_classes(ids):
    return sorted({t.split("::")[0] for t in ids if t.split("::")[0]})


def _methods(data):
    """Build a {classname::method: status} map from run_and_parse output so
    evaluate.test_status can resolve BOTH `class::method` labels and BARE-class
    labels (which match every `class::method` key of that class, incl. nested
    `Outer$Inner`). A handful of dataset entries label a whole class with no
    `::method` suffix; exact-membership against the pass set can never match one."""
    m = {t: "pass" for t in (data.get("pass") or [])}
    for t in (data.get("fail") or []):
        m.setdefault(t, "fail")
    return m


def _passes(label, data):
    """True iff `label` (class or class::method) resolves to pass in this run."""
    return _test_status(label, _methods(data)) == "pass"


def _new_test_classes(test_patch):
    """FQCNs of test classes CREATED (from /dev/null) by the test_patch."""
    news = set()
    lines = (test_patch or "").splitlines()
    for i, l in enumerate(lines):
        if l.startswith("--- ") and "/dev/null" in l:
            for j in range(i + 1, min(i + 3, len(lines))):
                if lines[j].startswith("+++ "):
                    p = lines[j][4:].strip()
                    if p.startswith("b/"):
                        p = p[2:]
                    m = re.search(r"src/test/(?:java|kotlin|scala)/(.+)\.(java|kt|scala)$", p)
                    if m:
                        news.add(m.group(1).replace("/", "."))
                    break
    return news


def _added_by_test_patch(label, test_patch):
    """True iff `label`'s test method is INTRODUCED by the test_patch, so it cannot
    exist on the PRISTINE base — either its test class is a new file (/dev/null), or
    the method itself is a +-added line. Such a method is not a valid pass-before
    regression guard on a compile-coupled instance (base+test_patch won't compile),
    so it is excluded from the pristine-fallback before-P2P check. The AFTER phase
    still requires it (and every other P2P) to pass, so nothing goes unverified."""
    cls = label.split("::")[0]
    if cls in _new_test_classes(test_patch):
        return True
    meth = label.split("::")[1].split("(")[0] if "::" in label else ""
    if not meth:
        return False
    # A +-added line declaring the method (e.g. "+    void testFoo(" / "+ public void testFoo()").
    pat = re.compile(r"^\+.*\b" + re.escape(meth) + r"\s*\(")
    return any(pat.search(l) for l in (test_patch or "").splitlines())


def v2_on_ghcr(iid, engine):
    tag = GHCR.format(iid.lower()) + ":v2"
    p = sh([engine, "manifest", "inspect", "docker://" + tag])
    # podman prints "manifest unknown" only when the tag genuinely doesn't exist;
    # for an existing single-image it returns the manifest blob then a benign
    # "not a manifest list" error (nonzero exit) -> treat presence of the blob as exists.
    out = (p.stdout or "") + (p.stderr or "")
    return "manifest unknown" not in out and ('"mediaType"' in out or '"layers"' in out or "schemaVersion" in out)


def load_pushed():
    done = set()
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "pushed":
                    done.add(r["instance_id"])
    return done


def apply_reset(E, cid, apply_test=False, apply_gold=False):
    # Reset to base, then apply patches INDEPENDENTLY. The test apply must not gate
    # the gold apply: some instances carry an EMPTY test_patch because the test change
    # lives in the gold patch itself (e.g. rocketmq-10155, where gold RENAMES the F2P
    # test class). `git apply` on an empty file exits 128, and under the old `&&` chain
    # that silently skipped the gold apply -> the renamed test never appeared -> the
    # AFTER phase scored 0 F2P and the instance was falsely gate_fail. Skip an empty
    # test patch and never let a test-apply failure block gold; a genuinely broken
    # non-empty test patch then surfaces as a missing F2P (gate fails correctly),
    # not as a phantom "gold not applied".
    script = f"cd {CONTAINER_REPO} && git checkout -- . 2>/dev/null; git clean -fdqx 2>/dev/null"
    if apply_test:
        script += " ; if [ -s /tmp/test.patch ]; then git apply /tmp/test.patch; fi"
    if apply_gold:
        script += " ; git apply /tmp/gold.patch"
    return E.exec(cid, script)


def bake_pin(E, cid, coord):
    E.exec(cid, "mkdir -p /root/.gradle/init.d && cat > /root/.gradle/init.d/pin.gradle <<'EOF'\n"
                "allprojects { configurations.all { resolutionStrategy {\n"
                f'  force "{coord}"\n'
                '  cacheDynamicVersionsFor 0, "seconds"\n'
                "} } }\nEOF\ntrue")


def bake_gmirror(E, cid):
    """Bake the Google Maven Central mirror init (gmirror recipe) into ~/.gradle/init.d so
    the online warm phase routes spotless plugin-classpath + transitive deps around the
    repo.maven.apache.org 429 throttle. Committed into :v2; harmless offline (--network=none
    never reaches it, and warmed artifacts resolve from the local cache)."""
    E.exec(cid, "mkdir -p /root/.gradle/init.d && cat > /root/.gradle/init.d/gmirror.gradle <<'EOF'\n"
                + GMIRROR_INIT + "EOF\ntrue")


def compute_cls2mod(E, cid, sormuras, classes):
    """{fqcn: module_reldir} for the given label classes, by locating each class's test
    source file in the container. Empty for sormuras (whole-module) or no classes. The
    container must have the label test files present (apply test+gold first) so F2P
    classes added by the test_patch / new-module classes created by the gold are found."""
    if sormuras or not classes:
        return {}
    m2c = EP.classes_to_modules(E, cid, classes)
    return {c: m for m, cs in m2c.items() for c in cs}


def maybe_bake_nomatch(E, cid, tool, sormuras, cls2mod, classes):
    """If the label classes span >1 gradle module (cross-module instance), bake an init
    script disabling failOnNoMatchingTests on every Test task, so a
    `:a:test :b:test --tests X --tests Y` run lets each module execute only its matching
    subset instead of aborting on classes it doesn't own. No-op for maven/sormuras/single."""
    if tool != "gradle" or sormuras:
        return False
    mods = {cls2mod.get(c, "") for c in classes} - {""}
    if len(mods) <= 1:
        return False
    E.exec(cid, "mkdir -p /root/.gradle/init.d && cat > /root/.gradle/init.d/nomatch.gradle <<'EOF'\n"
                + EP.GRADLE_NOMATCH_INIT + "EOF\ntrue")
    return True


def maybe_bake_test_rerun(E, cid, tool, build_cache):
    """Bake GRADLE_TEST_RERUN_INIT into ~/.gradle/init.d when the --build-cache recipe
    is active (gradle only), so every Test task re-executes (fresh TEST-*.xml) while
    compile tasks still restore from the persistent build cache. Committed into :v2 and
    inherited by the offline gate. No-op for maven or when build_cache is off."""
    if tool != "gradle" or not build_cache:
        return False
    E.exec(cid, "mkdir -p /root/.gradle/init.d && cat > /root/.gradle/init.d/testrerun.gradle <<'EOF'\n"
                + EP.GRADLE_TEST_RERUN_INIT + "EOF\ntrue")
    return True


def scoped_cmd(tool, classes, module, offline, sormuras, cls2mod, note=None, build_cache=False):
    """Test command scoped to the module(s) that actually own `classes`. Single-module
    (or sormuras / empty / unknown) -> the baked `module` path, byte-identical to today.
    Cross-module (label classes span >1 module) -> `build_test_cmd_multi` (maven
    `-pl m1,m2 -am`; gradle per-module `:m:test` tasks). Records the module set in `note`."""
    classes = list(classes)
    if not classes or sormuras:
        return build_test_cmd(tool, classes, module, offline=offline, whole_module=sormuras,
                              build_cache=build_cache)
    m2c = {}
    for c in classes:
        m2c.setdefault(cls2mod.get(c, ""), []).append(c)
    mods = [m for m in m2c if m]
    if len(mods) == 0:
        # discovery failed for every class -> fall back to the baked module (parity).
        return build_test_cmd(tool, classes, module, offline=offline, build_cache=build_cache)
    if len(mods) == 1:
        # single owning module: use the DISCOVERED module, which may differ from the
        # baked -pl module (e.g. dropwizard's P2P is in metrics-core but the baked module
        # is the F2P's metrics-jackson3). Normalize a gradle reldir to a project path so
        # `<path>:test` matches exactly what the baked ":mod" form would produce.
        m = mods[0]
        if tool == "gradle":
            m = ":" + m.replace("/", ":")
        return build_test_cmd(tool, classes, m, offline=offline, build_cache=build_cache)
    if note is not None:
        note["cross_module"] = sorted(mods)
    return EP.build_test_cmd_multi(tool, m2c, offline=offline, build_cache=build_cache)


def sweep_one(inst, wl, engine, args):
    iid = inst["instance_id"]
    recipe = wl["recipe"]
    tool = inst["install_config"].get("build_tool", "maven")
    module = module_from_cmd(inst["install_config"].get("test_cmd", ""))
    f2p = inst.get("FAIL_TO_PASS", [])
    p2p = inst.get("PASS_TO_PASS", [])
    # Per-phase build timeout override (heavyweight modules whose cold offline compile
    # exceeds enrich_p2p.BUILD_TIMEOUT=2400s, e.g. hibernate-core). None -> default.
    bt = getattr(args, "build_timeout", None)
    # --build-cache recipe (opt-in; hibernate-orm long-pole). Off by default so the
    # ~200 already-pushed gradle instances keep their exact --rerun-tasks --no-build-cache
    # command (no re-gate needed).
    build_cache = getattr(args, "build_cache", False)
    log = {"instance_id": iid, "recipe": recipe, "tool": tool, "ts": int(time.time())}
    if build_cache:
        log["build_cache"] = True
    sormuras = False
    tag_v1 = GHCR.format(iid.lower()) + ":v1"
    tag_v2 = GHCR.format(iid.lower()) + ":v2"
    LOGDIR.mkdir(exist_ok=True)

    def vlog(m):
        if args.verbose:
            print(f"[{iid}] {m}", flush=True)

    # jbang P2P is enumerated live from the warm run (pre-existing TestArguments methods).
    p2p_live_class = inst.get("_p2p_class_live")

    # ---- pull + warm container ----
    if sh([engine, "pull", tag_v1], timeout=1800).returncode != 0:
        log["status"] = "pull_error"
        return log
    # --pids-limit=-1 (unlimited): hibernate's forked test JVMs blow past podman's default
    # 2048 cgroup pids ceiling -> pthread_create EAGAIN -> "unable to create native thread"
    # -> the test task hangs until the build timeout. Host has 2M threads-max headroom and
    # the campaign is serial, so unlimited is safe.
    cid = sh([engine, "create", "--pids-limit=-1", tag_v1, "bash", "-lc", "sleep infinity"]).stdout.strip()
    if not cid:
        log["status"] = "create_error"
        sh([engine, "rmi", tag_v1])
        return log
    sh([engine, "start", cid])
    E = Engine(engine)
    try:
        E.cp(PARSER, cid, "/tmp/_parse.py")
        Path("/tmp/_tp.patch").write_text(inst.get("test_patch") or "")
        Path("/tmp/_gp.patch").write_text(inst.get("patch") or inst.get("gold_patch") or "")
        E.cp("/tmp/_tp.patch", cid, "/tmp/test.patch")
        E.cp("/tmp/_gp.patch", cid, "/tmp/gold.patch")
        head = (E.exec(cid, f"cd {CONTAINER_REPO} && git rev-parse HEAD").stdout or "").strip()
        log["head_matches_base"] = (head == inst.get("base_commit"))

        # sormuras modules ignore -Dtest -> must run whole-module (warm AND gate)
        sormuras = detect_sormuras(E, cid)
        log["sormuras"] = sormuras

        # recipe pre-hook (pin)
        if recipe in ("b1", "jbang"):
            bake_pin(E, cid, PIN[iid])
            log["pin"] = PIN[iid]
        # recipe pre-hook (gmirror): route around repo.maven.apache.org 429 (hibernate spotless)
        if recipe == "gmirror":
            bake_gmirror(E, cid)
            log["gmirror"] = True

        # selector classes for warm/gate come from the FINAL labels (not touched files),
        # so pre-existing enriched P2P classes are actually exercised.
        warm_classes = label_classes(f2p + p2p) or ([p2p_live_class] if p2p_live_class else [])
        if p2p_live_class and p2p_live_class not in warm_classes:
            warm_classes.append(p2p_live_class)

        # ---- WARM online ----
        # (a) after (base+test+gold) run -> caches F2P + P2P after-state runtime deps
        apply_reset(E, cid, apply_test=True, apply_gold=True)
        # With all label test files present (test+gold applied), map each class to its
        # module. Cross-module instances (F2P and P2P in different modules) then warm ALL
        # involved modules' deps + bake the gradle failOnNoMatchingTests init so the
        # committed :v2 (and the offline gate that inherits it) can run both.
        cls2mod = compute_cls2mod(E, cid, sormuras, label_classes(f2p + p2p))
        if maybe_bake_nomatch(E, cid, tool, sormuras, cls2mod, label_classes(f2p + p2p)):
            log["cross_module_gradle"] = True
        # --build-cache recipe: force fresh Test execution via a baked init (compile
        # tasks still restore from the persistent build cache). Committed into :v2.
        if maybe_bake_test_rerun(E, cid, tool, build_cache):
            log["test_rerun_init"] = True
        if recipe == "b2":
            # WARM-A + BOM pre-seed + origin-marker strip (memory: b2-initializr-offline-recipe)
            cmd = scoped_cmd(tool, warm_classes, module, False, sormuras, cls2mod, note=log,
                             build_cache=build_cache)
            run_and_parse(E, cid, "warmA", cmd, timeout=bt)
            for v in B2_BOMS.get(iid, []):
                E.exec(cid, f"cd {CONTAINER_REPO} && mvn -B -s /root/.m2/settings.xml "
                            "org.apache.maven.plugins:maven-dependency-plugin:3.6.1:get "
                            f"-Dartifact=org.springframework.boot:spring-boot-dependencies:{v}:pom",
                       timeout=1800)
            E.exec(cid, "find /root/.m2/repository -name _remote.repositories -delete; true")
        else:
            cmd = scoped_cmd(tool, warm_classes, module, False, sormuras, cls2mod, note=log,
                             build_cache=build_cache)
            wa, _, wtail = run_and_parse(E, cid, "warm_after", cmd, timeout=bt)
            (LOGDIR / f"{iid}.warm_after.log").write_text(redact(wtail))
        # (b) pristine-base run of P2P classes -> caches P2P base-state runtime deps
        p2p_classes = label_classes(p2p) or ([p2p_live_class] if p2p_live_class else [])
        if p2p_classes:
            apply_reset(E, cid)  # pristine
            run_and_parse(E, cid, "warm_base",
                          scoped_cmd(tool, p2p_classes, module, False, sormuras, cls2mod,
                                     build_cache=build_cache),
                          timeout=bt)

        # ---- commit pristine :v2 ----
        apply_reset(E, cid)  # pristine, no patches, no build output
        commit_cmd = [engine, "commit"]
        if recipe == "b2":
            commit_cmd += ["--change", "ENV " + B2_ENV]
        commit_cmd += [cid, tag_v2]
        if sh(commit_cmd, timeout=900).returncode != 0:
            log["status"] = "commit_error"
            return log
    finally:
        sh([engine, "rm", "-f", cid])

    # ---- STRONG OFFLINE GATE in a fresh --network=none container from :v2 ----
    try:
        gate = offline_gate(E, tag_v2, inst, tool, module, f2p, p2p, p2p_live_class, engine, args,
                            sormuras=sormuras, build_timeout=bt, build_cache=build_cache)
        log.update(gate)
        if not gate["ready"]:
            log["status"] = "gate_fail"
            return log
        # ---- push ----
        if args.no_push:
            log["status"] = "gated_ok_no_push"
            return log
        pu = sh([engine, "push", tag_v2], timeout=3600)
        if pu.returncode != 0:
            log["status"] = "push_error"
            log["error"] = redact(pu.stderr)[-300:]
            return log
        log["status"] = "pushed"
        log["v2_image"] = tag_v2
        return log
    finally:
        if not args.keep:
            sh([engine, "rmi", "-f", tag_v1])
            sh([engine, "rmi", "-f", tag_v2])


def offline_gate(E, tag_v2, inst, tool, module, f2p, p2p, p2p_live_class, engine, args,
                 sormuras=False, build_timeout=None, build_cache=False):
    """Fresh --network=none container from :v2; prove readiness fully offline.

    BEFORE-P2P uses standard SWE-bench semantics (base + test_patch): a canonical
    instance's P2P methods are frequently ADDED by the test_patch (they live in the
    same test file as the F2P), so they don't exist on the pristine base. If that run
    can't observe all P2P passing (compile-coupled test_patch: the new test references
    gold-only symbols -> compileTestJava fails -> the whole class, incl. pre-existing
    sibling P2P, can't run), fall back to the PRISTINE base — correct for enriched /
    jbang instances whose P2P is an independent pre-existing sibling class.

    Label matching goes through evaluate.test_status so BARE-class labels resolve
    (match every method of the class, incl. nested Outer$Inner). sormuras modules run
    whole-module (the junit-platform-maven-plugin ignores -Dtest) and are post-filtered
    by the label classes via test_status.
    """
    iid = inst["instance_id"]
    nid = sh([engine, "create", "--network=none", "--pids-limit=-1", tag_v2, "bash", "-lc", "sleep infinity"]).stdout.strip()
    if not nid:
        return {"ready": False, "gate_error": "create_netnone_failed"}
    sh([engine, "start", nid])
    out = {}
    cls2mod = {}  # populated below once patches are present; scoped_cmd reads it live

    def cmd(classes):
        return scoped_cmd(tool, classes, module, True, sormuras, cls2mod, note=out,
                          build_cache=build_cache)

    try:
        E.cp(PARSER, nid, "/tmp/_parse.py")
        E.cp("/tmp/_tp.patch", nid, "/tmp/test.patch")
        E.cp("/tmp/_gp.patch", nid, "/tmp/gold.patch")
        f2p_cls = label_classes(f2p)
        p2p_cls = label_classes(p2p) or ([p2p_live_class] if p2p_live_class else [])

        # cross-module scoping: with test+gold applied (all label test files present),
        # map each label class to its owning module. scoped_cmd then targets the right
        # module(s) per phase (P2P and F2P may live in different modules). No-op for
        # sormuras (whole-module) and single-module instances (baked `module` unchanged).
        all_label_cls = sorted(set(f2p_cls) | set(p2p_cls))
        if not sormuras and all_label_cls:
            apply_reset(E, nid, apply_test=True, apply_gold=True)
            cls2mod.update(compute_cls2mod(E, nid, sormuras, all_label_cls))
            maybe_bake_nomatch(E, nid, tool, sormuras, cls2mod, all_label_cls)

        # ---- BEFORE-P2P ----
        if p2p_live_class and not p2p:
            # jbang hermetic: P2P is a pre-existing independent sibling class; observe
            # on the PRISTINE base (its test_patch is compile-coupled to the gold).
            apply_reset(E, nid)
            bp, _, bpt = run_and_parse(E, nid, "gate_before_p2p", cmd(p2p_cls), timeout=build_timeout)
            (LOGDIR / f"{iid}.gate_before_p2p.log").write_text(redact(bpt))
            # match the live class AND its nested classes (JUnit reports nested tests
            # as `Outer$Nested`; start.spring.io-2170's SpringPulsar P2P live entirely
            # in $DockerComposeConfigurationTests/$PulsarDependencyConfigurationTests/
            # $ServiceConnectionConfigurationTests). Same convention as evaluate.test_status.
            p2p = sorted([t for t in bp["pass"]
                          if t.split("::")[0] == p2p_live_class
                          or t.split("::")[0].startswith(p2p_live_class + "$")])
            out["p2p_live_enumerated"] = p2p
            p2p_before_ok = bool(p2p)
            out["p2p_src"] = "pristine_jbang"
        else:
            # primary: standard SWE-bench base + test_patch
            apply_reset(E, nid, apply_test=True)
            bp, _, bpt = run_and_parse(E, nid, "gate_before_p2p", cmd(p2p_cls), timeout=build_timeout)
            (LOGDIR / f"{iid}.gate_before_p2p.log").write_text(redact(bpt))
            p2p_before_ok = bool(p2p) and all(_passes(t, bp) for t in p2p)
            out["p2p_src"] = "test_patch"
            if not p2p_before_ok:
                # fallback: pristine base (compile-coupled: base+test_patch won't compile,
                # e.g. an F2P test method references a gold-only symbol and breaks the whole
                # module's testCompile). At pristine base, P2P methods INTRODUCED by the
                # test_patch (new test file, or +-added method) don't exist and can never be
                # observed passing "before" -> they are not valid pass-before guards here.
                # Restrict the before-P2P check to the pre-existing sibling P2P; the AFTER
                # phase still requires ALL P2P (incl. the introduced ones) to pass, so
                # nothing goes unverified.
                apply_reset(E, nid)
                bp2, _, bpt2 = run_and_parse(E, nid, "gate_before_p2p_pristine", cmd(p2p_cls), timeout=build_timeout)
                (LOGDIR / f"{iid}.gate_before_p2p_pristine.log").write_text(redact(bpt2))
                tp = inst.get("test_patch", "")
                observable = [t for t in p2p if not _added_by_test_patch(t, tp)]
                dropped = sorted(set(p2p) - set(observable))
                if bool(p2p) and all(_passes(t, bp2) for t in p2p):
                    bp = bp2
                    p2p_before_ok = True
                    out["p2p_src"] = "pristine"
                elif observable and all(_passes(t, bp2) for t in observable):
                    # pre-existing sibling P2P all pass at pristine; the introduced P2P are
                    # unobservable-before by construction and are only required AFTER gold.
                    bp = bp2
                    p2p_before_ok = True
                    out["p2p_src"] = "pristine_observable"
                    out["p2p_before_dropped"] = dropped[:12]

        # ---- BEFORE-F2P: base + test_patch, F2P classes, offline (not-pass expected) ----
        apply_reset(E, nid, apply_test=True)
        bf, _, bft = run_and_parse(E, nid, "gate_before_f2p", cmd(f2p_cls), timeout=build_timeout)
        (LOGDIR / f"{iid}.gate_before_f2p.log").write_text(redact(bft))

        # ---- AFTER: base + test + gold, all label classes, offline ----
        apply_reset(E, nid, apply_test=True, apply_gold=True)
        all_cls = sorted(set(f2p_cls) | set(p2p_cls))
        af, _, aft = run_and_parse(E, nid, "gate_after", cmd(all_cls), timeout=build_timeout)
        (LOGDIR / f"{iid}.gate_after.log").write_text(redact(aft))

        f2p_before_notpass = bool(f2p) and all(not _passes(t, bf) for t in f2p)
        p2p_after_ok = bool(p2p) and all(_passes(t, af) for t in p2p)
        f2p_after_ok = bool(f2p) and all(_passes(t, af) for t in f2p)
        out.update({
            "n_f2p": len(f2p), "n_p2p": len(p2p),
            "before_p2p_all_pass": p2p_before_ok,
            "before_f2p_none_pass": f2p_before_notpass,
            "after_p2p_all_pass": p2p_after_ok,
            "after_f2p_all_pass": f2p_after_ok,
            "p2p_pass_base": sum(_passes(t, bp) for t in p2p),
            "f2p_pass_after": sum(_passes(t, af) for t in f2p),
            "p2p_missing_base": [t for t in p2p if not _passes(t, bp)][:8],
            "f2p_missing_after": [t for t in f2p if not _passes(t, af)][:8],
            "sormuras": sormuras,
            "ready": bool(p2p_before_ok and f2p_before_notpass and p2p_after_ok and f2p_after_ok),
        })
        return out
    finally:
        sh([engine, "rm", "-f", nid])


def main():
    ap = argparse.ArgumentParser(description="#50 build+offline-verify+push :v2 sweep")
    ap.add_argument("--worklist", default=str(HERE / "sweep_worklist.jsonl"))
    ap.add_argument("--build-timeout", type=int, default=None,
                    help="per-phase test/build timeout (s), overriding the default 2400 "
                         "for heavyweight modules whose cold offline compile is slower "
                         "(e.g. hibernate-core needs ~5400). Applies to warm + gate phases.")
    ap.add_argument("--dataset", default=str(HERE / "instances_v2.jsonl"))
    ap.add_argument("--only", nargs="*", help="only these instance_ids")
    ap.add_argument("--recipe", nargs="*", help="only these recipe classes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--no-push", action="store_true", help="build+gate but do NOT push")
    ap.add_argument("--force", action="store_true", help="rebuild even if :v2 exists")
    ap.add_argument("--build-cache", action="store_true",
                    help="gradle: keep the persistent build cache (drop --rerun-tasks "
                         "--no-build-cache) + bake a Test-rerun init so the 10k-file "
                         "testCompile restores instead of recompiling cold each phase. "
                         "OPT-IN (hibernate-orm long-pole); off by default so already-pushed "
                         "gradle instances keep their exact command.")
    ap.add_argument("--keep", action="store_true", help="don't rmi after (debug)")
    ap.add_argument("--skip-ghcr-check", action="store_true", help="trust worklist v2_exists, skip live check")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    ds = {}
    for line in Path(args.dataset).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            ds[r["instance_id"]] = r
    wl = [json.loads(l) for l in Path(args.worklist).read_text().splitlines() if l.strip()]

    if args.only:
        wl = [w for w in wl if w["instance_id"] in set(args.only)]
    if args.recipe:
        wl = [w for w in wl if w["recipe"] in set(args.recipe)]

    pushed = load_pushed()
    todo = []
    for w in wl:
        iid = w["instance_id"]
        if not args.force:
            if iid in pushed:
                continue
            if w.get("v2_exists"):
                continue
            if not args.skip_ghcr_check and v2_on_ghcr(iid, args.engine):
                continue
        if iid not in ds:
            print(f"[warn] {iid} not in dataset; skip")
            continue
        todo.append(w)
    if args.limit:
        todo = todo[: args.limit]

    print(f"sweep: {len(todo)} instance(s) to build+gate+push "
          f"(recipes: {[w['recipe'] for w in todo][:10]}{'...' if len(todo) > 10 else ''})")
    n_ok = n_fail = 0
    with open(LEDGER, "a") as led:
        for i, w in enumerate(todo, 1):
            iid = w["instance_id"]
            print(f"\n===== [{i}/{len(todo)}] {iid} ({w['recipe']}) =====", flush=True)
            t0 = time.time()
            try:
                res = sweep_one(ds[iid], w, args.engine, args)
            except Exception as e:
                res = {"instance_id": iid, "status": "exception", "error": repr(e)[:300]}
            res["secs"] = round(time.time() - t0, 1)
            led.write(json.dumps(res) + "\n")
            led.flush()
            status = res.get("status")
            ok = status in ("pushed", "gated_ok_no_push")
            n_ok += ok
            n_fail += (not ok)
            print(f"  -> {status}  ready={res.get('ready')} "
                  f"(P2P base {res.get('p2p_pass_base','?')}, F2P after {res.get('f2p_pass_after','?')}) "
                  f"{res['secs']}s", flush=True)
    print(f"\n=== done: {n_ok} ok, {n_fail} fail (ledger: {LEDGER.name}) ===")


if __name__ == "__main__":
    main()

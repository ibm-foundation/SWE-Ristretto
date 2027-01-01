#!/usr/bin/env python3
"""
Evaluate solution patches against the SWE-Rebench-EJ example dataset.

For each prediction, this:
  1. builds (or reuses) the instance's container image at `base_commit` with the
     correct JDK + build tool,
  2. applies the dataset's `test_patch` (the tests that gate the fix),
  3. applies the user's `model_patch` (the candidate solution),
  4. runs the instance's `test_cmd`, parses the JUnit XML, and
  5. marks the instance **resolved** iff every `FAIL_TO_PASS` test passes AND every
     `PASS_TO_PASS` test still passes (SWE-bench semantics).

Prediction format (JSONL, one object per line) — the SWE-bench-standard fields:
    {"instance_id": "...", "model_patch": "<unified diff>", "model_name_or_path": "..."}

Usage:
    python evaluate.py --predictions preds.jsonl --dataset instances.jsonl
    python evaluate.py --predictions preds.jsonl --evaluate-gold   # sanity: gold patch must resolve
    python evaluate.py --predictions preds.jsonl --instance-ids google__jimfs-435
    python evaluate.py --predictions preds.jsonl -v                # also stream full output to stdout

Outputs:
    report.json          summary: resolved / unresolved / errors + per-instance detail
    logs/<id>.log        full build+test output per instance (always written)
    stdout               with -v/--verbose, the full build+test output is also printed
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# image_builder.py lives in ../generation (shared with the agent runners
# there), not alongside this file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generation"))
from image_builder import checkout_block

HERE = Path(__file__).resolve().parent

# v6: local pre-seeded Maven-layout artifact cache for the Gradle
# buildSrc/plugin transitive-dependency 429 problem (see GRADLE_INIT_GRADLE).
# Populated by hand/scripts under gradle_local_mirror/maven2/<group>/<artifact>/
# <version>/<artifact>-<version>.{pom,jar}; empty dir if no cache built yet —
# COPY of an empty directory is a no-op, never a build error.
LOCAL_GRADLE_MIRROR_DIR = HERE / "gradle_local_mirror"

# Pin to -jammy (Ubuntu 22.04 LTS) explicitly. The untagged :{8,11,17,21}-jdk
# variants float to whatever the latest Ubuntu base is — currently Ubuntu 26.04
# (resolute), which has incomplete apt mirror coverage for ports.ubuntu.com.
# 22.04 jammy has stable mirrors and is what the codex_runner has been using.
JDK_IMAGE = {8: "eclipse-temurin:8-jdk-jammy", 11: "eclipse-temurin:11-jdk-jammy",
             17: "eclipse-temurin:17-jdk-jammy", 21: "eclipse-temurin:21-jdk-jammy"}

# Per-instance ceiling on `podman wait`. A wedged test suite (e.g. a runaway
# busy-loop thread) never exits on its own, so without this the whole eval
# run hangs on one instance indefinitely (see experiments/runs.md's 21h-wedge
# incident).
WAIT_TIMEOUT_S = 1800

# Offline gold images: the `:v2` images pushed by the image-building pipeline are
# pristine-base repos with a warm dependency cache baked in, PROVEN to build+run tests
# under `--network=none` (the strong offline gate).
# `--use-image` makes evaluate.py pull these and score against them offline instead of
# building a fresh (networked) image from dockerfile(inst).
V2_IMAGE_REPO = "ghcr.io/swe-glue/swe-ristretto-{}"
V2_IMAGE_TAG = "v2"


_V2_LEDGER = None


def v2_ledger() -> dict:
    """Per-instance {sormuras, build_cache, ...} the `:v2` images were PROVEN with,
    from sweep_v2.py's ledger (same dir). Optional: absent → offline mode falls back to
    live sormuras detection and build_cache=False. Latest row per instance_id wins."""
    global _V2_LEDGER
    if _V2_LEDGER is None:
        _V2_LEDGER = {}
        led = HERE / "sweep_v2_ledger.jsonl"
        if led.exists():
            for line in led.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("instance_id"):
                    _V2_LEDGER[d["instance_id"]] = d
    return _V2_LEDGER


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# Per-attempt ceiling on `podman build`. A single stuck connection to a Maven
# mirror can wedge the build indefinitely instead of failing outright (seen
# hanging 19h+ on spring-shell instances even with no concurrent build load) --
# without this, one bad build blocks an entire serial/sharded run.
BUILD_TIMEOUT_S = 3600
BUILD_MAX_ATTEMPTS = 4


def _container_ids(engine) -> set:
    try:
        out = sh([engine, "ps", "-a", "-q"], timeout=30)
    except subprocess.TimeoutExpired:
        print(f"[cleanup] {engine} ps timed out after 30s, skipping", file=sys.stderr)
        return set()
    return set(out.stdout.split())


def _kill_orphaned_containers(engine, before: set) -> None:
    """Defense-in-depth: force-remove any container that appeared during this
    attempt and is still around after the kill. Not sufficient on its own --
    on this host, containers aren't PID-namespace-isolated from the host, so
    a build's RUN-step process (e.g. mvn resolving deps) shows up as a plain
    host process and the container object itself can already be gone (exited/
    reaped) by the time we check, while its child process lives on. See
    _descendant_pids for the mechanism that actually catches that case.

    Best-effort: an unresponsive engine daemon must not raise out of here --
    this runs inside build_with_retry's timeout-recovery path, and one hung
    `rm -f` escaping as an unhandled TimeoutExpired previously crashed the
    entire ThreadPoolExecutor batch, losing every in-flight instance's result."""
    for cid in _container_ids(engine) - before:
        try:
            sh([engine, "rm", "-f", cid], timeout=60)
        except subprocess.TimeoutExpired:
            print(f"[cleanup] {engine} rm -f {cid} timed out after 60s, skipping", file=sys.stderr)


def _descendant_pids(pid: int) -> set:
    """All current descendants of `pid`, found by walking /proc. Must be
    captured *before* killing anything: a killed RUN-step process (e.g. mvn)
    gets reparented to init the instant its parent dies, so its /proc/*/stat
    ppid link -- the only thing tying it back to this build attempt -- is
    only valid to read right now, not after killpg."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    out = set()
    frontier = [pid]
    while frontier:
        for child in children.get(frontier.pop(), []):
            if child not in out:
                out.add(child)
                frontier.append(child)
    return out


def build_with_retry(engine, tag, ctx, timeout=BUILD_TIMEOUT_S, max_attempts=BUILD_MAX_ATTEMPTS):
    """Run `{engine} build -t tag ctx`, retrying immediately (same tag/context, so
    the engine's layer cache skips already-completed steps) if an attempt wedges
    past `timeout` instead of failing outright. Returns (CompletedProcess-like, attempts_used)."""
    result = None
    for attempt in range(1, max_attempts + 1):
        before = _container_ids(engine)
        proc = subprocess.Popen([engine, "build", "-t", tag, str(ctx)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(proc.args, proc.returncode, out, err), attempt
        except subprocess.TimeoutExpired:
            descendants = _descendant_pids(proc.pid)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            for dpid in descendants:
                try:
                    os.kill(dpid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            _kill_orphaned_containers(engine, before)
            result = subprocess.CompletedProcess(
                proc.args, -1, "",
                f"build timed out after {timeout}s (attempt {attempt}/{max_attempts})")
    return result, max_attempts


def load_jsonl(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Dataset file not found: {path}")
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["instance_id"]] = r
    return out


def dockerfile(inst: dict) -> str:
    """Image baked at base_commit with the JDK + build tool that validates the
    instance. The eval step applies test_patch + model_patch at run time.

    v5 harness change:
      - Stop forcing apt's ancient system Maven/Gradle (3.6.3 / 4.4.1 on
        jammy) on every instance. Instead, after cloning the repo, detect the
        version it actually needs (wrapper's pinned distributionUrl > pom.xml
        <prerequisites><maven> floor > maven-enforcer-plugin
        RequireMavenVersion floor > modern default) and install exactly that
        release. This is what was silently causing maven-enforcer-plugin
        `RequireMavenVersion` failures across a large fraction of
        `no_tests_ran`/`build_error` results (e.g. knowm/XChart,
        OpenAPITools/openapi-generator, oshi/oshi) — apt's 3.6.3 is below the
        floor a lot of real-world repos declare.
      - We still install the version ourselves (never invoke `./mvnw`'s own
        bootstrap download) to avoid reintroducing the v1 429-rate-limit
        storms against repo.maven.apache.org — see the `mvnw` aliasing note
        on INNER below.

    v4 harness changes (on top of v3 / jammy fix):
      - Inject Maven `settings.xml` with mirror = Google's Maven Central mirror
        (no 429s) + snapshot repos (Sonatype, Spring). This fixes the cluster
        of "Non-resolvable parent POM" failures we hit when:
          (a) the parent is on Maven Central but our IP was 429'd
              (org.apache:apache:18, oss-parent, spring-boot-starter-parent...)
          (b) the parent is a SNAPSHOT artifact (spring-cloud-build,
              jackson-base 2.21.x SNAPSHOT)
      - Same idea for Gradle via an `init.gradle` that rewrites repositories
        to the same mirror chain.

    v2/v3 changes still active:
      - Always install system Maven so `mvnw`-based test_cmds don't have to
        download Maven from repo.maven.apache.org at run time.
      - Base image pinned to -jammy (Ubuntu 22.04 LTS) — the untagged
        :{8,11,17,21}-jdk variants float to Ubuntu 26.04 (`resolute`) whose
        ports.ubuntu.com mirrors are unstable.
    """
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    image = JDK_IMAGE.get(java, JDK_IMAGE[17])
    tool = ic.get("build_tool")

    tool_install = ""
    if tool == "maven":
        tool_install = MAVEN_VERSION_INSTALL
    elif tool == "gradle":
        # Install unconditionally, including (especially) when the repo has
        # its own wrapper -- detect_gradle_version.py reads the wrapper's
        # pinned version either way, and test_cmd is aliased ./gradlew ->
        # gradle at run time (see Task #112), so the wrapper-only case is
        # exactly the case that needs the system binary installed.
        tool_install = GRADLE_VERSION_INSTALL

    # v4: install Maven settings.xml + Gradle init.gradle into well-known
    # paths. v5 adds the two version-detection scripts alongside them. All
    # four files are placed in the build context by evaluate_one() and
    # COPY'd in — deliberately as files rather than inlined in the Dockerfile
    # shell command, since a multi-line script embedded directly in a RUN
    # line doesn't survive Dockerfile line-continuation parsing (Docker only
    # joins lines ending in `\`; it doesn't track shell-quote state).
    #
    # Version detection needs the repo's own files (wrapper properties /
    # pom.xml), so its RUN step comes AFTER the clone — everything before
    # that is generic base-image setup that doesn't depend on repo content.
    return f"""FROM {image}
RUN n=0; until apt-get update && apt-get install -y git python3 curl unzip; do \\
        n=$((n+1)); \\
        if [ "$n" -ge 5 ]; then echo "apt-get failed after $n attempts" >&2; exit 1; fi; \\
        echo "apt-get attempt $n failed, retrying in $((n*5))s..." >&2; \\
        sleep $((n*5)); \\
    done \\
    && rm -rf /var/lib/apt/lists/*
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
COPY gradle.properties /root/.gradle/gradle.properties
COPY gradle_local_mirror /root/.gradle/local-mirror
COPY detect_maven_version.py detect_gradle_version.py /tmp/
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
{tool_install}
WORKDIR /workspace/repo
"""


# v5: detect the exact Maven/Gradle version a repo needs and install
# precisely that release, instead of whatever apt happens to ship (Maven
# 3.6.3 / Gradle 4.4.1 on jammy — too old for a lot of real repos'
# maven-enforcer-plugin floors or wrapper pins). Priority order (Maven):
#   1. .mvn/wrapper/maven-wrapper.properties  -> exact pinned release
#   2. pom.xml <prerequisites><maven>X.Y</maven></prerequisites>  -> floor
#   3. maven-enforcer-plugin RequireMavenVersion <version>  -> floor
#   4. DEFAULT_MAVEN_VERSION
# Same idea for Gradle against gradle-wrapper.properties, falling back to
# DEFAULT_GRADLE_VERSION (no-wrapper Gradle floor/prerequisites detection
# isn't implemented since 0 instances in the dataset lack a Gradle wrapper
# today). Only the root pom.xml is checked (enforcer rules/prerequisites are
# conventionally declared there, not in submodules) — same convention as
# docker_harness/detect_env.py's detect_java_version.
#
# We install the detected version ourselves rather than invoking `./mvnw` /
# `./gradlew` directly, to avoid reintroducing the v1 429-rate-limit storms
# against repo.maven.apache.org from wrapper bootstrap downloads (see the
# `mvnw` aliasing note on INNER below) — same end result (repo's own pinned
# version), without the wrapper's own network fetch.
DEFAULT_MAVEN_VERSION = "3.9.9"
DEFAULT_GRADLE_VERSION = "7.6"

DETECT_MAVEN_VERSION_PY = r"""import re

version = None
try:
    wrapper = open(".mvn/wrapper/maven-wrapper.properties").read()
    m = re.search(r"apache-maven-([0-9]+\.[0-9]+\.[0-9]+)", wrapper)
    if m:
        version = m.group(1)
except FileNotFoundError:
    pass
if not version:
    try:
        pom = open("pom.xml").read()
    except FileNotFoundError:
        pom = ""
    m = re.search(r"<prerequisites>\s*<maven>\s*([0-9]+(?:\.[0-9]+){0,2})", pom)
    if not m:
        m = re.search(
            r"RequireMavenVersion.{0,500}?<version>\s*[\[(]?\s*([0-9]+(?:\.[0-9]+){0,2})",
            pom, re.S | re.I,
        )
    if m:
        version = m.group(1)
if version:
    parts = version.split(".")
    while len(parts) < 3:
        parts.append("0")
    version = ".".join(parts[:3])
else:
    version = "%s"
open("/tmp/maven_version.txt", "w").write(version)
print("[detect] maven version:", version)
""" % DEFAULT_MAVEN_VERSION

DETECT_GRADLE_VERSION_PY = r"""import re

version = None
try:
    wrapper = open("gradle/wrapper/gradle-wrapper.properties").read()
    m = re.search(r"gradle-([0-9]+\.[0-9]+(?:\.[0-9]+)?)-", wrapper)
    if m:
        version = m.group(1)
except FileNotFoundError:
    pass
version = version or "%s"
open("/tmp/gradle_version.txt", "w").write(version)
print("[detect] gradle version:", version)
""" % DEFAULT_GRADLE_VERSION

MAVEN_VERSION_INSTALL = (
    "RUN cd repo && python3 /tmp/detect_maven_version.py \\\n"
    "    && V=$(cat /tmp/maven_version.txt) \\\n"
    "    && curl -fsSL https://archive.apache.org/dist/maven/maven-3/$V/binaries/apache-maven-$V-bin.tar.gz -o /tmp/mvn.tgz \\\n"
    "       || { echo \"[detect] maven $V not archived, falling back to %s\" >&2; V=%s; \\\n"
    "            curl -fsSL https://archive.apache.org/dist/maven/maven-3/$V/binaries/apache-maven-$V-bin.tar.gz -o /tmp/mvn.tgz; } \\\n"
    "    && tar -xzf /tmp/mvn.tgz -C /opt && rm /tmp/mvn.tgz \\\n"
    "    && ln -sf /opt/apache-maven-$V/bin/mvn /usr/local/bin/mvn"
) % (DEFAULT_MAVEN_VERSION, DEFAULT_MAVEN_VERSION)

GRADLE_VERSION_INSTALL = (
    "RUN cd repo && python3 /tmp/detect_gradle_version.py \\\n"
    "    && V=$(cat /tmp/gradle_version.txt) \\\n"
    "    && curl -fsSL https://services.gradle.org/distributions/gradle-$V-bin.zip -o /tmp/gradle.zip \\\n"
    "    && mkdir -p /opt/gradle && unzip -q /tmp/gradle.zip -d /opt/gradle && rm /tmp/gradle.zip \\\n"
    "    && ln -sf /opt/gradle/gradle-$V/bin/gradle /usr/local/bin/gradle"
)


# v4: Maven settings.xml — applied to every `mvn` invocation in the eval
# containers via /root/.m2/settings.xml.
#   - Mirror Maven Central via Google's bucket (no per-IP rate limits;
#     fixes the cluster of 429-driven "Non-resolvable parent POM" failures
#     for parents that ARE in Central, like org.apache:apache:18,
#     org.springframework.boot:spring-boot-starter-parent:3.4.5,
#     org.sonatype.oss:oss-parent:5, org.moditect:moditect-org-parent:1.4.0).
#   - Add Spring + Sonatype + Central snapshots so SNAPSHOT parent POMs
#     (org.springframework.cloud:spring-cloud-build:4.0.7-SNAPSHOT, ...)
#     can be resolved.
# The one parent we CAN'T fix this way is
# com.fasterxml.jackson:jackson-base:2.21.3-SNAPSHOT, which is genuinely
# unpublished — that instance is dataset-side bad.
MVN_SETTINGS_XML = r"""<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0">
  <mirrors>
    <mirror>
      <id>google-maven-central</id>
      <name>Google Maven Central mirror</name>
      <url>https://maven-central.storage-download.googleapis.com/maven2</url>
      <mirrorOf>central</mirrorOf>
    </mirror>
  </mirrors>
  <profiles>
    <profile>
      <id>snapshot-repos</id>
      <activation><activeByDefault>true</activeByDefault></activation>
      <repositories>
        <repository>
          <id>spring-snapshots</id>
          <url>https://repo.spring.io/snapshot</url>
          <releases><enabled>false</enabled></releases>
          <snapshots><enabled>true</enabled></snapshots>
        </repository>
        <repository>
          <id>sonatype-snapshots</id>
          <url>https://oss.sonatype.org/content/repositories/snapshots</url>
          <releases><enabled>false</enabled></releases>
          <snapshots><enabled>true</enabled></snapshots>
        </repository>
        <repository>
          <id>central-snapshots</id>
          <url>https://central.sonatype.com/repository/maven-snapshots</url>
          <releases><enabled>false</enabled></releases>
          <snapshots><enabled>true</enabled></snapshots>
        </repository>
      </repositories>
      <pluginRepositories>
        <pluginRepository>
          <id>spring-snapshots-plugins</id>
          <url>https://repo.spring.io/snapshot</url>
          <releases><enabled>false</enabled></releases>
          <snapshots><enabled>true</enabled></snapshots>
        </pluginRepository>
      </pluginRepositories>
    </profile>
  </profiles>
</settings>
"""

# v4: Gradle init script — prepends the same mirror chain to every Gradle
# build's repositories{} block. Applied via /root/.gradle/init.d/*.gradle.
#
# `beforeSettings` injects into Settings.dependencyResolutionManagement — the
# only injection point that works for repos opting into centralized
# dependency management with
# `repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)` (e.g.
# apereo/cas), where any project-level `repositories {}` block — including
# one added by an allprojects init script — is a hard build failure ("Build
# was configured to prefer settings repositories over project repositories
# but repository 'maven' was added by initialization script"). The
# `allprojects` block is kept for every other repo (settings-level repos are
# only a fallback when a project declares none of its own, and most repos
# declare mavenCentral() etc. directly) and wrapped in try/catch so it no-ops
# rather than fails the build on the FAIL_ON_PROJECT_REPOS repos already
# covered by beforeSettings.
#
# `gradlePluginPortal()` is listed ahead of the Google mirror (ahead of
# everything except the local cache below). Root cause: our Google Maven
# mirror 404s on Gradle plugin-marker POMs
# (`<pluginId>/<pluginId>.gradle.plugin/<version>/...`, and some full plugin
# implementation artifacts too — confirmed by curl for the ~20 distinct GAVs
# observed 429ing in practice: spotless, nohttp, sonarqube, grgit, asciidoctor,
# node-gradle, develocity, etc). When the mirror 404s, resolution fell through
# past it to `mavenCentral()` (real, rate-limited repo.maven.apache.org)
# *before* ever reaching `gradlePluginPortal()`, which was declared last. But
# `plugins.gradle.org/m2` (what `gradlePluginPortal()` resolves to) verifiably
# carries every one of those 20 GAVs and isn't subject to the same rate limit
# — so putting it first means plugin lookups resolve there and never touch
# the real host at all.
#
# v8: raise Gradle's own HTTP retry/backoff tolerance for transient repo
# errors (429s included) via GRADLE_USER_HOME/gradle.properties. Root cause
# this targets: v7's Google-mirror-before-Portal reorder only shields GAVs
# the Google mirror actually carries -- generic (non-Android) libraries like
# kotlinx-coroutines-core or jackson-dataformat-xml aren't in it, so they
# still fall through to the Portal, take a single 429, and permanently
# disable that repo for the rest of the build session; every later GAV that
# also needs the Portal then hard-fails immediately WITHOUT falling through
# to mavenCentral()/Sonatype declared after it (confirmed live: the disabled
# state short-circuits repo fallthrough, it doesn't just skip the one repo).
# Since mavenCentral() resolves to the exact same rate-limited host the
# Portal's /m2 endpoint proxies to (repo.maven.apache.org), listing it later
# in the chain doesn't help either -- the fix has to stop the 429 from ever
# reaching "disabled" in the first place, not add more fallback repos.
# Defaults are max.tentatives=3 / initial.backoff=500ms; raising both gives
# a transient rate-limit room to clear via retry before Gradle gives up on
# the repo for the whole build.
#
# Also sets org.gradle.configureondemand=true: every test_cmd here targets one
# specific module (e.g. `:spring-boot-project:spring-boot-actuator-autoconfigure:test`),
# but Gradle eagerly configures every subproject listed in settings.gradle by
# default -- so an unrelated smoke-test/sample module whose buildscript needs
# an artifact our local mirror doesn't have (a real gap, not a network issue)
# can block a build whose actual task graph never touches that module at all.
# Configure-on-demand defers each subproject's configuration until Gradle's
# task graph says it's actually needed, sidestepping irrelevant modules
# instead of requiring the local mirror to be exhaustive across the whole repo.
GRADLE_PROPERTIES = """systemProp.org.gradle.internal.repository.max.tentatives=10
systemProp.org.gradle.internal.repository.initial.backoff=2000
org.gradle.configureondemand=true
"""

# v6: a `file:///root/.gradle/local-mirror/maven2` repo is listed FIRST, ahead
# of even the Portal. Root cause of the residual 429s this closes: once a
# plugin is resolved *via the Portal*, Gradle resolves that plugin's own
# transitive dependencies (e.g. spotless's durian-core/io/collect,
# org.eclipse.jgit, spotless-lib*) through a resolution path that does not
# consult the rest of our declared repo list at all — confirmed live: our
# already-reordered Google-mirror entry (verified via curl to carry the exact
# GAVs Gradle wants) never appears in the failing resolve chain, which goes
# straight from `plugins.gradle.org` (404, correctly — Portal doesn't carry
# generic libraries) to `repo.maven.apache.org` (429). A locally pre-seeded
# `file://` cache is populated (see LOCAL_GRADLE_MIRROR_DIR /
# gradle_local_mirror/) with exactly the artifacts this bypass sends to the
# real host, so they resolve before Gradle ever tries a network repo.
GRADLE_INIT_GRADLE = r"""try {
    beforeSettings { settings ->
        settings.pluginManagement {
            repositories {
                maven { url 'file:///root/.gradle/local-mirror/maven2' }
                gradlePluginPortal()
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
            }
        }
        settings.dependencyResolutionManagement {
            repositories {
                maven { url 'file:///root/.gradle/local-mirror/maven2' }
                maven { url 'https://repo.spring.io/snapshot' }
                maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
                gradlePluginPortal { content { excludeGroup 'org.bouncycastle' } }
                mavenCentral { content { excludeGroup 'org.bouncycastle' } }
            }
        }
    }
} catch (Throwable ignored) {}

// v7: for *library* dependency resolution (dependencyResolutionManagement above,
// and buildscript/repositories below), the Google mirror is listed AHEAD of
// gradlePluginPortal() -- the reverse of pluginManagement's order. Root cause
// this closes: once any single artifact resolution against the Portal hits a
// 429 (Portal's /m2 endpoint transparently proxies whatever it doesn't host
// itself to repo.maven.apache.org), Gradle marks the Portal repository
// "disabled" for the rest of the build session -- and every *subsequent*
// dependency whose earlier repos (local mirror) don't have it hard-fails the
// moment it reaches the disabled Portal in the list, WITHOUT ever falling
// through to try the repos declared after it (confirmed live: pre-seeding the
// exact failing GAVs into the local mirror fixed only those GAVs, one at a
// time, while new ones kept surfacing behind them -- classic whack-a-mole).
// Since the Google mirror carries virtually all regular libraries (that's the
// whole reason it was added), putting it *before* the Portal means ordinary
// library GAVs resolve there directly and never reach the Portal at all, so
// they can't trip -- or be tripped up by -- the disabled-repo cascade. Actual
// plugin marker/implementation artifacts (which the Google mirror does 404 on
// -- see v5) still fall through to the Portal afterwards, exactly as before.
//
// v9: repo.spring.io/snapshot (and oss.sonatype.org's snapshot repo) moved to
// the front of the list, right after the local mirror -- ahead of the Google
// mirror/Portal/mavenCentral(). Root cause this closes: Spring Boot's own
// settings.gradle (via buildSrc/SpringRepositorySupport.groovy's
// `spring.mavenRepositories()`) already declares repo.spring.io/snapshot for
// resolving its own in-development *-SNAPSHOT BOMs (spring-security-bom,
// spring-batch-bom, spring-pulsar-bom, spring-ws-bom, etc) -- confirmed live
// via curl that repo.spring.io/snapshot genuinely serves the exact SNAPSHOT
// versions these builds need. But when it was declared *after* the Google
// mirror/Portal in our list, an earlier 429 against either of those (same
// disabled-repo cascade as v7/v8) short-circuited fallthrough before
// resolution ever reached spring.io -- so it fell all the way through to
// mavenCentral(), which never carries SNAPSHOTs, and 429s trying anyway.
// Putting the snapshot repos first means -SNAPSHOT GAVs resolve there
// directly and never risk tripping (or being tripped up by) that cascade.
// v10: gradlePluginPortal() AND mavenCentral() in the three *library*
// dependency blocks above (dependencyResolutionManagement,
// buildscript.repositories, repositories) now exclude org.bouncycastle via
// repository content filtering. Root cause this closes: bcutil-jdk18on/
// bcpkix-jdk18on's own POMs declare their bouncycastle deps as version
// RANGES (e.g. `[1.81,1.82)`), and Gradle's dynamic-version resolution
// queries every repo in the list to build a full candidate-version set --
// it does not stop at the first repo with a satisfying answer the way
// fixed-version resolution does. Confirmed live in two steps: (1) even with
// the Google mirror (listed ahead of the Portal, and verified via curl to
// carry 1.81) already able to satisfy the range, and even after pre-seeding
// the exact GAVs plus proper maven-metadata.xml into the local file://
// mirror (neither stops Gradle from still querying every later repo for the
// candidate list), Gradle queried gradlePluginPortal() for org.bouncycastle,
// which proxied through to the real repo.maven.apache.org and 429'd --
// excluding the group from the Portal's content fixed that hop (confirmed:
// the failing URL in the next round's error moved from
// plugins.gradle.org/m2/... to repo.maven.apache.org/maven2/... directly).
// (2) resolution then fell through to mavenCentral() (last in the list),
// which resolves to that *same* real rate-limited host directly -- so it
// 429'd identically, and per v7/v8, one hard error anywhere in the chain
// aborts the whole range resolution regardless of earlier repos' answers.
// org.bouncycastle is a genuine library group, never a plugin marker/impl
// artifact (the actual reason the Portal is in this list at all -- see v5),
// so excluding it from both the Portal's and mavenCentral()'s content here
// is safe: real plugin lookups (spotless, nohttp, sonarqube, grgit, etc) and
// every other group's mavenCentral() fallback are untouched, and
// bouncycastle range resolution now only ever sees the local mirror/Google
// mirror/spring.io/Sonatype snapshot repos, none of which can cascade-fail
// the build on a rate limit the way the two real-host-backed repos did.
allprojects {
    try {
        buildscript {
            repositories {
                maven { url 'file:///root/.gradle/local-mirror/maven2' }
                maven { url 'https://repo.spring.io/snapshot' }
                maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
                gradlePluginPortal { content { excludeGroup 'org.bouncycastle' } }
                mavenCentral { content { excludeGroup 'org.bouncycastle' } }
            }
        }
        repositories {
            maven { url 'file:///root/.gradle/local-mirror/maven2' }
            maven { url 'https://repo.spring.io/snapshot' }
            maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
            maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
            gradlePluginPortal { content { excludeGroup 'org.bouncycastle' } }
            mavenCentral { content { excludeGroup 'org.bouncycastle' } }
        }
    } catch (Throwable ignored) {
        // FAIL_ON_PROJECT_REPOS: mirrors already injected via
        // settings.dependencyResolutionManagement above.
    }
}

// v11: pin any org.bouncycastle dependency requested as a version RANGE
// (e.g. `[1.81,1.82)`) to a fixed version, via resolutionStrategy.eachDependency
// -- applied unconditionally in its own allprojects block, outside the
// try/catch above. Root cause this closes: v10's content-filter exclusions
// only apply to the mavenCentral()/gradlePluginPortal() *our* init script
// declares. Spring Boot's own buildSrc/SpringRepositorySupport.groovy (see
// v9) declares its own project-level repositories -- including its own
// unfiltered mavenCentral() -- and Gradle still consults those for dynamic-
// version candidate listing, so v10 alone did not stop the 429 (confirmed
// live: round 48 failed identically to round 47, same repo.maven.apache.org
// maven-metadata.xml 429, even with both v10 exclusions in place). Content
// filtering can only ever cover repos declared inside *our* init script, so
// it can't reach a project's own repo declarations. Forcing the version
// instead sidesteps the mechanism entirely: per v6's already-established
// finding, Gradle's FIXED-version resolution stops at the first repo with a
// satisfying answer, unlike dynamic/range resolution which queries every
// declared repo (ours and the project's own) to build a candidate list. `1.81`
// is confirmed present in both the local file:// mirror and the Google mirror
// (curl-verified, see v6/v9 history), so pinning to it lets resolution
// succeed at the first (local mirror) repo without ever reaching a repo
// backed by the real, rate-limited repo.maven.apache.org host.
allprojects {
    try {
        configurations.all {
            resolutionStrategy.eachDependency { details ->
                if (details.requested.group == 'org.bouncycastle' && details.requested.version.contains('[')) {
                    details.useVersion('1.81')
                }
            }
        }
    } catch (Throwable ignored) {}
}
"""


def parse_reports(repo: Path) -> dict:
    """{classname::name: pass|fail|skip} from Surefire + Gradle JUnit XML."""
    results = {}
    # Gradle 9.3.0 sometimes writes reports as `__TEST-<hash>.<classname>.xml`
    # (not the plain `TEST-<classname>.xml` Surefire/older Gradle use) — the
    # XML content itself is unaffected, only the filename prefix, so match
    # `*TEST-*.xml` rather than requiring the name to start with `TEST-`.
    # `**` between `surefire-reports`/`failsafe-reports` and the filename
    # (matching zero or more directories) covers repos that customize
    # <reportsDirectory> to a subdir (e.g. logstash-logback-encoder's
    # surefire-reports/${surefire.reportsSubDir}/, used to separate runs
    # against different dependency versions) — without it, those XML files
    # sit one level deeper than the glob expects and parse_reports()
    # silently returns {}, misreported as no_tests_ran despite BUILD SUCCESS.
    xmls = (list(repo.glob("**/surefire-reports/**/*TEST-*.xml"))
            + list(repo.glob("**/test-results/**/*TEST-*.xml"))
            + list(repo.glob("**/failsafe-reports/**/*TEST-*.xml")))
    for xml in xmls:
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        for tc in root.iter("testcase"):
            cls = tc.get("classname") or tc.get("class") or ""
            mid = f"{cls}::{tc.get('name','')}" if cls else tc.get("name", "")
            status = "pass"
            for child in tc:
                if child.tag.lower() in ("failure", "error"):
                    status = "fail"
                    break
                if child.tag.lower() == "skipped":
                    status = "skip"
            if results.get(mid) != "fail":
                results[mid] = status
    return results


def test_status(t: str, methods: dict):
    """Look up t's status in methods (keyed `classname::name`). A handful of
    dataset entries give just a bare class name (no `::method`) — meaning
    "every test in this class", including nested/inner test classes that
    Surefire/Gradle report separately under `Outer$Inner` (e.g.
    jMetal__jMetal-485's `RVEABuilderTest`, whose 6 actual @Test methods live
    in `RVEABuilderTest$BuildMethodValidationTests`, or
    webauthn4j__webauthn4j-1255's `HMACSecretAuthenticationExtensionAuthenticatorInputTest`,
    a flat class with no `::method` suffix at all). A bare class name never
    equals any `cls::name` key, so without this it can never resolve even
    when every one of its tests genuinely passed."""
    if t in methods:
        return methods[t]
    if "::" in t:
        return None
    matches = [v for k, v in methods.items()
               if k.split("::", 1)[0] == t or k.split("::", 1)[0].startswith(t + "$")]
    if not matches:
        return None
    if "fail" in matches:
        return "fail"
    return "skip" if "skip" in matches else "pass"


def parse_console_summary(log_text: str, tests: list) -> dict:
    """Fallback for repos whose test runner never writes Surefire/Gradle XML
    at all — e.g. oshi's `de.sormuras.junit:junit-platform-maven-plugin`,
    which replaces Surefire's `test` phase and only prints a JUnit Platform
    Console-style tree + summary to the Maven log. Resolves only the given
    `tests` (FAIL_TO_PASS/PASS_TO_PASS ids, `class` or `class::method`)
    against the LAST "N tests found / M tests failed" summary block plus the
    `MethodSource` lines the plugin prints for each failure.
    """
    blocks = list(re.finditer(
        r"\[\s*(\d+) tests found\s*\][\s\S]{0,600}?\[\s*(\d+) tests failed\s*\]",
        log_text))
    if not blocks:
        return {}
    total, failed = (int(g) for g in blocks[-1].groups())
    if total == 0:
        return {}
    failed_methods = {
        f"{m.group(1)}::{m.group(2)}"
        for m in re.finditer(
            r"MethodSource \[className = '([^']+)', methodName = '([^']+)'",
            log_text)
    }
    results = {}
    for t in tests:
        cls = t.split("::")[0]
        simple = cls.rsplit(".", 1)[-1]
        # Only trust "not in the failure list" as a pass if the class
        # actually appears in the console tree for this run — otherwise a
        # class that never ran (wrong scoping) would look like a pass.
        if not re.search(rf"[+'`]-- {re.escape(simple)} \[", log_text):
            continue
        is_failed = (t in failed_methods if "::" in t
                     else any(fm.startswith(cls + "::") for fm in failed_methods))
        results[t] = "fail" if is_failed else "pass"
    return results


def parse_surefire_console_summary(log_text: str, tests: list) -> dict:
    """Fallback for repos where a LATER Surefire execution bound to the same
    `test` phase overwrites an EARLIER execution's on-disk XML report for the
    same class with an empty one — e.g. swagger-api/swagger-parser's pom.xml
    binds both a `default-test` (JUnit4Provider) and a `test-testng`
    (TestNGProvider) execution to `test`; the TestNG execution legitimately
    finds 0 matching tests in a plain JUnit4 class and clobbers the earlier
    passing report at the same default surefire-reports filename. Scans
    EVERY "Tests run: N, Failures: F, Errors: E, Skipped: S ... - in <FQCN>"
    line across the whole console log (every execution), not just whatever
    XML happened to survive on disk, so an earlier passing run isn't lost to
    a later execution that ran 0 tests for that class.

    The per-class separator before the FQCN changed across Surefire versions:
    3.0.0-M4 and earlier print a single dash (" - in "), later versions print
    a double dash (" -- in "). Accept either — apache/shenyu@6378 builds with
    surefire 3.0.0-M4 and was silently lost as no_tests_ran (BUILD SUCCESS,
    3 passing tests) until this matched the single-dash form.
    """
    class_runs = {}
    for m in re.finditer(
            r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: \d+"
            r".*?-{1,2} in ([\w.$]+)", log_text):
        total, fails, errs, cls = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        class_runs.setdefault(cls, []).append((total, fails + errs))
    results = {}
    for t in tests:
        cls = t.split("::")[0]
        runs = class_runs.get(cls)
        if not runs:
            continue
        if any(bad for _, bad in runs):
            results[t] = "fail"
        elif any(total > 0 for total, _ in runs):
            results[t] = "pass"
    return results


# Shell script run INSIDE the container: apply patches, run the test, print a result.
#
# v2 harness change: patches are now read from FILES at /tmp/test.patch and
# /tmp/model.patch (placed by `podman cp` from the host before the run starts),
# NOT from environment variables.  v1 passed them through `-e KEY=base64(...)`,
# which made the entire patch contents part of execve()'s `argv+envp`. macOS
# enforces `ARG_MAX` (~1 MB) on argv+envp, so patches >256-512 KB raised
# `OSError: [Errno 7] Argument list too long: 'podman'` and crashed the shard.
#
# Side benefit: we no longer need to base64-encode anything, so the patches
# can also contain arbitrary byte sequences (including bare CRLF, NULs etc.)
# without having the shell parse them.
#
# `mvnw` aliasing: a non-trivial fraction of EJ instances use `./mvnw` as the
# test driver. `mvnw` bootstraps by *downloading* apache-maven-<v>-bin.zip
# from repo.maven.apache.org on first run, and our v1 evals were getting
# 429-rate-limited downloading the same zip across hundreds of containers.
# We now install system Maven in the image (see dockerfile()) and replace
# `./mvnw` invocations in the test_cmd with `mvn`.
INNER = r"""
set -e
cd /workspace/repo
apply() {{ git apply --3way "$1" 2>/dev/null || git apply --whitespace=fix "$1"; }}
# Patches: GUARANTEE a trailing newline — git apply reports "corrupt patch" if
# the final hunk line has no newline (common when a tool emits `git diff`
# output without the trailing \n). printf adds one harmlessly if already
# present.  Files at /tmp/test.patch and /tmp/model.patch are placed by the
# host orchestrator via `podman cp` before this script runs.
[ -f /tmp/test.patch ] && printf '\n' >> /tmp/test.patch
[ -f /tmp/model.patch ] && printf '\n' >> /tmp/model.patch
apply /tmp/test.patch && echo "APPLIED test_patch"
if [ -s /tmp/model.patch ]; then apply /tmp/model.patch && echo "APPLIED model_patch"; else echo "EMPTY model_patch"; fi
# GITHUB_ACTION: some repos (e.g. discord-jda) gate JUnit XML report
# generation on this env var being set, via System.getenv("GITHUB_ACTION").
# Without it, Gradle tests run and pass but write zero XML, producing a
# false no_tests_ran/coarse-fallback result. Harmless no-op otherwise.
GITHUB_ACTION=true {test_cmd} || true
"""


def evaluate_one(inst: dict, model_patch: str, engine: str, logdir: Path,
                 keep_image: bool, verbose: bool = False, run_tag: str = "",
                 wait_timeout: int = WAIT_TIMEOUT_S, registry_org: str = "",
                 prebuilt_tag: str = "", use_image: bool = False,
                 v2_repo: str = V2_IMAGE_REPO, v2_tag: str = V2_IMAGE_TAG,
                 v2_online: bool = False) -> dict:
    import base64
    iid = inst["instance_id"]
    slug = re.sub(r"[^a-z0-9_.-]+", "-", run_tag.lower()).strip("-") if run_tag else ""
    log = logdir / f"{iid}.log"

    def emit(text: str):
        """Always write to the per-instance log file; also echo to stdout if verbose."""
        if verbose:
            for line in text.splitlines():
                print(f"[{iid}] {line}")

    if use_image:
        # Evaluate against the instance's provided/pre-built image. Distinct enough
        # from the local-build path (fresh container, gate-derived label-class command)
        # to warrant its own function. Normally fully OFFLINE (--network=none); v2_online
        # opts a instance back onto live network egress for the rare case where the image's
        # baked .m2/.gradle cache is missing a dependency (e.g. a floating SNAPSHOT that
        # was never deterministically cacheable), which otherwise always no_tests_ran.
        return evaluate_one_v2(inst, model_patch, engine, logdir, keep_image, verbose,
                               wait_timeout, v2_repo, v2_tag, v2_online)
    if prebuilt_tag:
        # Evaluate against an already-built local image tag directly, skipping
        # both the build-via-dockerfile() and pull-via-registry_org branches —
        # used to smoke-test the exact recipe build_and_push_images.py will
        # push (image_builder.eval_dockerfile()) without a real registry round-trip.
        tag = prebuilt_tag
    elif registry_org:
        # Exercise the real pull path against a pre-built, pushed image
        # (build_and_push_images.py) instead of building locally — used by
        # verify_pushed_images.py to confirm what a puller actually gets.
        from image_builder import registry_image_ref
        tag = registry_image_ref(registry_org, iid)
        p = sh([engine, "pull", tag])
        if p.returncode != 0:
            log.write_text(p.stdout + p.stderr)
            emit(p.stdout + p.stderr)
            return {"instance_id": iid, "status": "pull_error"}
        emit(p.stdout + p.stderr)
    else:
        tag = f"swerebench-eval/{slug + '/' if slug else ''}{iid.lower()}"
        with tempfile.TemporaryDirectory() as ctx_s:
            ctx = Path(ctx_s)
            (ctx / "Dockerfile").write_text(dockerfile(inst))
            # v4: also place the Maven and Gradle mirror configs in the build
            # context so the Dockerfile's COPY steps can pick them up.
            (ctx / "settings.xml").write_text(MVN_SETTINGS_XML)
            (ctx / "init.gradle").write_text(GRADLE_INIT_GRADLE)
            (ctx / "gradle.properties").write_text(GRADLE_PROPERTIES)
            # v6: copy the pre-seeded local artifact cache in (or an empty
            # dir if none built yet) so the Dockerfile's COPY always finds
            # something.
            local_mirror_ctx = ctx / "gradle_local_mirror"
            if LOCAL_GRADLE_MIRROR_DIR.is_dir():
                shutil.copytree(LOCAL_GRADLE_MIRROR_DIR, local_mirror_ctx)
            else:
                local_mirror_ctx.mkdir()
            # v5: version-detection scripts, COPY'd in and run post-clone.
            (ctx / "detect_maven_version.py").write_text(DETECT_MAVEN_VERSION_PY)
            (ctx / "detect_gradle_version.py").write_text(DETECT_GRADLE_VERSION_PY)
            b, build_attempts = build_with_retry(engine, tag, ctx)
            if b.returncode != 0:
                log.write_text(b.stdout + b.stderr)
                emit(b.stdout + b.stderr)
                return {"instance_id": iid, "status": "build_error", "build_attempts": build_attempts}
            emit(b.stdout + b.stderr)

    test_cmd = inst["install_config"]["test_cmd"]
    # Replace `./mvnw` with system `mvn` so we don't depend on Maven Central
    # being reachable to bootstrap the wrapper (the cause of v1's 429 storms).
    # The system maven is installed in the image (see dockerfile()).
    test_cmd = test_cmd.replace("./mvnw", "mvn").replace("mvnw", "mvn")
    # Same idea for `./gradlew`: the wrapper's own GradleWrapperMain bootstrap
    # downloads gradle-<v>-bin.zip from services.gradle.org on first run and
    # times out under this network's throughput (see Task #112). System
    # gradle at the wrapper's pinned version is already installed in the
    # image (see dockerfile()/GRADLE_VERSION_INSTALL), so alias to it instead.
    test_cmd = test_cmd.replace("./gradlew", "gradle").replace("gradlew", "gradle")
    if inst["install_config"].get("build_tool") == "maven":
        # Strip `-q`: some repos' pom.xml bind two Surefire executions to the
        # `test` phase for the same class (e.g. swagger-api/swagger-parser's
        # JUnit4Provider `default-test` + TestNGProvider `test-testng`); the
        # second one clobbers the first's on-disk XML report, and `-q`
        # suppresses the "Tests run: ..." console lines that
        # parse_surefire_console_summary() needs to recover the earlier,
        # correct result. Losing `-q` only means a noisier console log.
        test_cmd = re.sub(r"(?<!\S)-q(?!\S)\s*", "", test_cmd)
    inner = INNER.format(test_cmd=test_cmd)

    # Write patches to host tempfiles. We deliberately do NOT pass them via
    # `-e KEY=value`: macOS ARG_MAX (~1 MB on argv+envp) crashed v1 on the 4
    # instances with multi-MB patches (apache__shenyu-5869,
    # fabric8io__kubernetes-client-{6328,6513}, swagger-api__swagger-parser-2258).
    test_patch_text = inst["test_patch"] or ""
    model_patch_text = model_patch or ""
    with tempfile.TemporaryDirectory() as patch_dir_s:
        patch_dir = Path(patch_dir_s)
        host_test = patch_dir / "test.patch"
        host_model = patch_dir / "model.patch"
        host_test.write_text(test_patch_text)
        host_model.write_text(model_patch_text)

        # Create the container (paused) so we can `cp` the patches in, then start it.
        # Optional opt-in warm Maven cache: if EVAL_M2_CACHE points at a host dir, bind
        # it over the container's /root/.m2/repository so previously-downloaded artifacts
        # are reused instead of re-fetched. This turns a multi-thousand-artifact resolve
        # (each small pom ~0.3s of latency, plus 2.4kB/s repo.spring.io snapshots) into a
        # near-instant offline build for repos that share deps (e.g. the 6 spring-shell
        # PRs). Mounts a *subdir* of /root/.m2, so the COPY'd settings.xml is untouched.
        # Default behavior (env unset) is unchanged. NOTE: a shared cache is only safe to
        # write concurrently at --workers 1; parallel Maven writers can corrupt it.
        create_cmd = [engine, "create"]
        m2_cache = os.environ.get("EVAL_M2_CACHE")
        if m2_cache:
            os.makedirs(m2_cache, exist_ok=True)
            create_cmd += ["-v", f"{os.path.abspath(m2_cache)}:/root/.m2/repository:z"]
        create_cmd += [tag, "bash", "-lc", inner]
        cid = sh(create_cmd).stdout.strip()
        if not cid:
            return {"instance_id": iid, "status": "run_error"}
        sh([engine, "cp", str(host_test), f"{cid}:/tmp/test.patch"])
        sh([engine, "cp", str(host_model), f"{cid}:/tmp/model.patch"])
        sh([engine, "start", cid])
    # The patch tempfiles can be deleted now — they've been copied into the
    # container at /tmp/test.patch and /tmp/model.patch.
    timed_out = False
    try:
        sh([engine, "wait", cid], timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        # A wedged test (e.g. a runaway busy-loop thread) can spin forever
        # since the test command runs as `{test_cmd} || true` — nothing
        # inside the container will ever make `podman wait` return on its
        # own. Force it so evaluation can move on to the next instance.
        timed_out = True
        sh([engine, "kill", cid])
        sh([engine, "wait", cid])
    run_log = sh([engine, "logs", cid]).stdout + sh([engine, "logs", cid]).stderr
    with tempfile.TemporaryDirectory() as out_s:
        out = Path(out_s)
        sh([engine, "cp", f"{cid}:/workspace/repo", str(out / "repo")])
        methods = parse_reports(out / "repo")
    sh([engine, "rm", "-f", cid])
    if not keep_image:
        sh([engine, "rmi", "-f", tag])
    log.write_text(run_log)
    emit(run_log)

    if timed_out:
        return {"instance_id": iid, "status": "timeout",
                "applied_model_patch": "APPLIED model_patch" in run_log}

    # Resolution: every F2P passes AND every P2P passes.
    f2p = inst.get("FAIL_TO_PASS", [])
    p2p = inst.get("PASS_TO_PASS", [])
    all_tests = f2p + p2p
    missing = [t for t in all_tests if test_status(t, methods) is None]
    if missing:
        # No Surefire/Gradle XML entry for these — either no XML at all
        # (e.g. oshi's junit-platform-maven-plugin, which only prints a
        # console summary) or a later Surefire execution overwrote the
        # on-disk report with an empty one. Recover from console log.
        methods.update(parse_console_summary(run_log, missing))
    missing = [t for t in all_tests if test_status(t, methods) is None]
    if missing:
        methods.update(parse_surefire_console_summary(run_log, missing))
    f2p_pass = [t for t in f2p if test_status(t, methods) == "pass"]
    p2p_pass = [t for t in p2p if test_status(t, methods) == "pass"]
    resolved = len(f2p_pass) == len(f2p) and len(p2p_pass) == len(p2p) and len(f2p) > 0
    if not methods:
        return {"instance_id": iid, "status": "no_tests_ran",
                "applied_model_patch": "APPLIED model_patch" in run_log}
    return {
        "instance_id": iid,
        "status": "resolved" if resolved else "unresolved",
        "resolved": resolved,
        "FAIL_TO_PASS": {"total": len(f2p), "passed": len(f2p_pass),
                         "failures": [t for t in f2p if test_status(t, methods) != "pass"]},
        "PASS_TO_PASS": {"total": len(p2p), "passed": len(p2p_pass),
                         "failures": [t for t in p2p if test_status(t, methods) != "pass"]},
        "applied_model_patch": "APPLIED model_patch" in run_log,
    }


# ===========================================================================
# --use-image support (formerly --v2-images)
#
# Everything below, up to evaluate_one_v2(), is ported from the standalone
# enrich_p2p.py / sweep_v2.py scripts (image-building/validation tooling that
# lives outside this repo) so evaluate_one_v2() has no external-file
# dependency. Only the pieces evaluate_one_v2() actually needs were ported —
# the batch-enrichment CLI (enrich_one/main/etc.) and the sweep/push CLI
# (sweep_one/push_v2/main/etc.) stayed behind; they're one-shot pipeline
# tools, not part of scoring.
# ===========================================================================

CONTAINER_REPO = "/workspace/repo"


def redact(s):
    return re.sub(r"[A-Za-z0-9_-]{40,}", "<redacted>", s or "")


class Engine:
    """Thin container-CLI wrapper (podman/docker) used by evaluate_one_v2()."""

    def __init__(self, engine):
        self.e = engine

    def exec(self, cid, script, timeout=None):
        return sh([self.e, "exec", cid, "bash", "-lc", script], timeout=timeout)

    def cp(self, src, cid, dst):
        return sh([self.e, "cp", str(src), f"{cid}:{dst}"])

    def cp_out(self, cid, src, dst):
        return sh([self.e, "cp", f"{cid}:{src}", str(dst)])


def module_from_cmd(test_cmd):
    m = re.search(r"-pl\s+(\S+)", test_cmd or "")
    if m:
        return m.group(1)
    m = re.search(r"(\S+):test\b", test_cmd or "")
    return m.group(1) if m else None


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
    treats "" as "unknown / leave to reactor")."""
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
             every Test task (see GRADLE_NOMATCH_INIT) so non-matching modules run 0 tests
             harmlessly instead of aborting the build.

    Falls back to the single-module builder when only one real module is present."""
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
# its matching subset instead of aborting on the classes it doesn't own.
GRADLE_NOMATCH_INIT = (
    "allprojects {\n"
    "  tasks.withType(Test).configureEach {\n"
    "    filter { setFailOnNoMatchingTests(false) }\n"
    "  }\n"
    "}\n"
)

# Forces every Gradle Test task to re-execute (never up-to-date, never restored from the
# build cache) while compile/other tasks stay cacheable — baked into ~/.gradle/init.d for
# the --build-cache recipe (hibernate-orm): dropping --rerun-tasks lets the 10k-file
# testCompile restore from the cache, but without this a cacheable `test` task would be
# served FROM-CACHE and write no fresh TEST-*.xml.
GRADLE_TEST_RERUN_INIT = (
    "allprojects { tasks.withType(Test).configureEach {\n"
    "  outputs.upToDateWhen { false }\n"
    "  outputs.cacheIf { false }\n"
    "} }\n"
)

CLEAR_REPORTS = (
    "find %s -type d \\( -name surefire-reports -o -name junit-platform \\) "
    "-exec rm -rf {} + 2>/dev/null; "
    "find %s -path '*/build/test-results' -type d -exec rm -rf {} + 2>/dev/null; "
    # gradle projects that override buildDir to `target` (hibernate-orm) write here
    "find %s -path '*/target/test-results' -type d -exec rm -rf {} + 2>/dev/null; true"
) % (CONTAINER_REPO, CONTAINER_REPO, CONTAINER_REPO)

BUILD_TIMEOUT = 2400  # per phase, in-container test-run timeout for run_and_parse

# In-container JUnit-XML parser, written to /tmp/_parse.py by run_and_parse() via a
# heredoc (no file needs to exist on the host — unlike the original enrich_p2p.py/
# sweep_v2.py, which COPY'd a standalone _parse_reports_rec.py script that never shipped
# with this repo). Faithfully ported from parse_reports() above: same glob patterns, same
# Surefire/Gradle XML shape, reshaped from {classname::name: status} into the
# {"pass": [...], "fail": [...]} list format run_and_parse()/`_passes()` expect.
_PARSE_SCRIPT_PY = r'''
import json, sys
from pathlib import Path
import xml.etree.ElementTree as ET

repo = Path(sys.argv[1])
out_path = sys.argv[2]
results = {}
xmls = (list(repo.glob("**/surefire-reports/**/*TEST-*.xml"))
        + list(repo.glob("**/test-results/**/*TEST-*.xml"))
        + list(repo.glob("**/failsafe-reports/**/*TEST-*.xml")))
for xml in xmls:
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError:
        continue
    for tc in root.iter("testcase"):
        cls = tc.get("classname") or tc.get("class") or ""
        mid = f"{cls}::{tc.get('name','')}" if cls else tc.get("name", "")
        status = "pass"
        for child in tc:
            if child.tag.lower() in ("failure", "error"):
                status = "fail"
                break
            if child.tag.lower() == "skipped":
                status = "skip"
        if results.get(mid) != "fail":
            results[mid] = status
pass_list = [k for k, v in results.items() if v == "pass"]
fail_list = [k for k, v in results.items() if v in ("fail", "skip")]
Path(out_path).write_text(json.dumps({"pass": pass_list, "fail": fail_list}))
'''


def run_and_parse(E, cid, tag, test_cmd, timeout=None):
    """Clear reports, run test_cmd, parse recursively -> (dict, raw_exit, log_tail).

    timeout overrides the per-phase BUILD_TIMEOUT (used for heavyweight modules whose
    cold offline compile exceeds the default, e.g. hibernate-core)."""
    E.exec(cid, "cat > /tmp/_parse.py <<'PARSE_EOF'\n" + _PARSE_SCRIPT_PY + "\nPARSE_EOF\ntrue")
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


def detect_sormuras(E, cid):
    """True if the repo builds tests with de.sormuras.junit:junit-platform-maven-plugin,
    which ignores Surefire's -Dtest=<Class> filter (so we must run the whole module)."""
    r = E.exec(cid, "grep -rl 'junit-platform-maven-plugin' %s --include=pom.xml 2>/dev/null | head -1"
               % CONTAINER_REPO)
    return bool((r.stdout or "").strip())


def label_classes(ids):
    return sorted({t.split("::")[0] for t in ids if t.split("::")[0]})


def _methods_v2(data):
    """Build a {classname::method: status} map from run_and_parse output so
    test_status can resolve BOTH `class::method` labels and BARE-class labels
    (which match every `class::method` key of that class, incl. nested `Outer$Inner`).
    A handful of dataset entries label a whole class with no `::method` suffix; exact-
    membership against the pass set can never match one."""
    m = {t: "pass" for t in (data.get("pass") or [])}
    for t in (data.get("fail") or []):
        m.setdefault(t, "fail")
    return m


def _passes(label, data):
    """True iff `label` (class or class::method) resolves to pass in this run."""
    return test_status(label, _methods_v2(data)) == "pass"


def apply_reset(E, cid, apply_test=False, apply_gold=False):
    # Reset to base, then apply patches INDEPENDENTLY. The test apply must not gate
    # the gold apply: some instances carry an EMPTY test_patch because the test change
    # lives in the gold patch itself (e.g. rocketmq-10155, where gold RENAMES the F2P
    # test class). `git apply` on an empty file exits 128, and under an `&&` chain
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


def compute_cls2mod(E, cid, sormuras, classes):
    """{fqcn: module_reldir} for the given label classes, by locating each class's test
    source file in the container. Empty for sormuras (whole-module) or no classes. The
    container must have the label test files present (apply test+gold first) so F2P
    classes added by the test_patch / new-module classes created by the gold are found."""
    if sormuras or not classes:
        return {}
    m2c = classes_to_modules(E, cid, classes)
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
                + GRADLE_NOMATCH_INIT + "EOF\ntrue")
    return True


def maybe_bake_test_rerun(E, cid, tool, build_cache):
    """Bake GRADLE_TEST_RERUN_INIT into ~/.gradle/init.d when the --build-cache recipe
    is active (gradle only), so every Test task re-executes (fresh TEST-*.xml) while
    compile tasks still restore from the persistent build cache. No-op for maven or
    when build_cache is off."""
    if tool != "gradle" or not build_cache:
        return False
    E.exec(cid, "mkdir -p /root/.gradle/init.d && cat > /root/.gradle/init.d/testrerun.gradle <<'EOF'\n"
                + GRADLE_TEST_RERUN_INIT + "EOF\ntrue")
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
    return build_test_cmd_multi(tool, m2c, offline=offline, build_cache=build_cache)


def evaluate_one_v2(inst: dict, model_patch: str, engine: str, logdir: Path,
                    keep_image: bool, verbose: bool = False,
                    wait_timeout: int = WAIT_TIMEOUT_S, v2_repo: str = V2_IMAGE_REPO,
                    v2_tag: str = V2_IMAGE_TAG, online: bool = False) -> dict:
    """Evaluate a prediction against the pushed `:v2` gold image.

    Mirrors sweep_v2.offline_gate's AFTER phase — apply `test_patch` + a candidate patch,
    run the label-class-scoped command, parse JUnit XML — but applies the MODEL
    prediction where the gate applies gold. It reuses the *exact* command derivation the
    image was proven with (sormuras whole-module, cross-module `-pl`/`:mod`, build-cache
    test-rerun), which matters: 97/282 instances carry FAIL_TO_PASS/PASS_TO_PASS label
    classes that fall OUTSIDE the baked `install_config.test_cmd` `-Dtest=`, so scoring
    off the baked command would mis-run them.

    By default the run is in a fresh `--network=none --pids-limit=-1` container: no Maven
    Central / Gradle egress, no 429s, byte-for-byte reproducible from the cache baked into
    the image. `online=True` keeps starting from the same `:v2` image but drops the
    network isolation and the `-o`/`--offline` build flag, for instances whose baked cache
    is missing a dependency the offline command can never resolve (e.g. a floating
    SNAPSHOT artifact that isn't deterministically cacheable) — these always come back
    `no_tests_ran` offline regardless of patch correctness.

    Result schema matches evaluate_one (instance_id / status / resolved / FAIL_TO_PASS /
    PASS_TO_PASS / applied_model_patch) so --report / write_report are unchanged.
    """
    iid = inst["instance_id"]
    log = logdir / f"{iid}.log"
    tag = v2_repo.format(iid.lower()) + ":" + v2_tag
    tool = inst["install_config"].get("build_tool", "maven")
    module = module_from_cmd(inst["install_config"].get("test_cmd", ""))
    f2p = inst.get("FAIL_TO_PASS", [])
    p2p = inst.get("PASS_TO_PASS", [])
    led = v2_ledger().get(iid, {})
    build_cache = bool(led.get("build_cache"))
    # build-cache instances (hibernate-orm) have a 10k-file cold offline compile that can
    # exceed the default wait; give them the sweep's 5400s budget (memory: hibernate-gmirror).
    run_timeout = max(wait_timeout, 5400) if build_cache else wait_timeout

    def emit(text: str):
        if verbose:
            for line in (text or "").splitlines():
                print(f"[{iid}] {line}")

    p = sh([engine, "pull", tag])
    if p.returncode != 0:
        log.write_text(p.stdout + p.stderr)
        emit(p.stdout + p.stderr)
        return {"instance_id": iid, "status": "pull_error"}

    E = Engine(engine)
    create_cmd = [engine, "create", "--pids-limit=-1"]
    if not online:
        create_cmd.append("--network=none")
    nid = sh(create_cmd + [tag, "bash", "-lc", "sleep infinity"]).stdout.strip()
    if not nid:
        if not keep_image:
            sh([engine, "rmi", "-f", tag])
        return {"instance_id": iid, "status": "run_error"}
    sh([engine, "start", nid])
    try:
        with tempfile.TemporaryDirectory() as pd_s:
            pd = Path(pd_s)
            (pd / "test.patch").write_text(inst.get("test_patch") or "")
            (pd / "gold.patch").write_text(inst.get("patch") or inst.get("gold_patch") or "")
            (pd / "model.patch").write_text(model_patch or "")
            E.cp(pd / "test.patch", nid, "/tmp/test.patch")
            E.cp(pd / "gold.patch", nid, "/tmp/gold.patch")
            E.cp(pd / "model.patch", nid, "/tmp/model.patch")

        # sormuras: prefer the ledger's proven value; fall back to live detection.
        sormuras = bool(led.get("sormuras")) if "sormuras" in led else detect_sormuras(E, nid)
        f2p_cls = label_classes(f2p)
        p2p_cls = label_classes(p2p) or (
            [inst["_p2p_class_live"]] if inst.get("_p2p_class_live") else [])
        all_cls = sorted(set(f2p_cls) | set(p2p_cls))

        note: dict = {}
        cls2mod: dict = {}
        if not sormuras and all_cls:
            # Locate each label test class's owning module (all label test files present
            # after test+gold) so cross-module runs target the right modules; then bake the
            # failOnNoMatchingTests init for gradle cross-module runs. Discarded state — the
            # real eval run below resets and re-applies test + model.
            apply_reset(E, nid, apply_test=True, apply_gold=True)
            cls2mod = compute_cls2mod(E, nid, sormuras, all_cls)
            maybe_bake_nomatch(E, nid, tool, sormuras, cls2mod, all_cls)
        maybe_bake_test_rerun(E, nid, tool, build_cache)
        cmd = scoped_cmd(tool, all_cls, module, not online, sormuras, cls2mod, note=note,
                         build_cache=build_cache)

        # Apply test_patch + the MODEL prediction, then run the scoped offline command.
        apply_reset(E, nid, apply_test=True)
        ap_res = E.exec(nid, "cd %s && (git apply --3way /tmp/model.patch || "
                             "git apply --whitespace=fix /tmp/model.patch) && echo APPLIED_MODEL"
                        % CONTAINER_REPO)
        applied_model = "APPLIED_MODEL" in (ap_res.stdout or "")
        try:
            data, _exit, tail = run_and_parse(E, nid, "eval_after", cmd, timeout=run_timeout)
        except subprocess.TimeoutExpired:
            log.write_text("TIMEOUT after %ds running: %s\n" % (run_timeout, cmd))
            return {"instance_id": iid, "status": "timeout",
                    "applied_model_patch": applied_model}
        log.write_text(redact(tail or ""))
        emit(tail or "")

        if not (data.get("pass") or data.get("fail")):
            return {"instance_id": iid, "status": "no_tests_ran",
                    "applied_model_patch": applied_model, "offline_v2": not online,
                    "online_v2": online}

        f2p_pass = [t for t in f2p if _passes(t, data)]
        p2p_pass = [t for t in p2p if _passes(t, data)]
        resolved = len(f2p_pass) == len(f2p) and len(p2p_pass) == len(p2p) and len(f2p) > 0
        return {
            "instance_id": iid,
            "status": "resolved" if resolved else "unresolved",
            "resolved": resolved,
            "FAIL_TO_PASS": {"total": len(f2p), "passed": len(f2p_pass),
                             "failures": [t for t in f2p if not _passes(t, data)]},
            "PASS_TO_PASS": {"total": len(p2p), "passed": len(p2p_pass),
                             "failures": [t for t in p2p if not _passes(t, data)]},
            "applied_model_patch": applied_model,
            "offline_v2": not online,
            "online_v2": online,
            "sormuras": sormuras,
            "cross_module": note.get("cross_module"),
        }
    finally:
        sh([engine, "rm", "-f", nid])
        if not keep_image:
            sh([engine, "rmi", "-f", tag])


# Statuses worth retrying if the resulting log shows mirror throttling -- a
# clean rebuild from scratch is the only way to know whether the underlying
# dependency resolution would actually succeed once the rate-limit window
# passes; re-checking the same log tells us nothing new.
RETRYABLE_STATUSES = {"no_tests_ran", "build_error", "timeout"}
RETRY_BACKOFF_S = (120, 300, 600, 900)  # 2, 5, 10, 15 min


_429_SIGNATURE_RE = re.compile(r"Too Many Requests|[Ss]tatus\s*[Cc]ode[:\s]*429\b|HTTP/?\d?\.?\d?\s*429\b")


def log_has_429(log_path: Path) -> bool:
    """Genuine mirror-throttling signature only -- a bare "429" substring
    also matches Maven's own download-speed annotations (e.g. "(429 kB at
    ...)"), which falsely flagged deterministic, non-infra failures (compile
    errors, etc.) as retryable and burned a full backoff cycle on them for
    nothing."""
    try:
        text = log_path.read_text()
    except OSError:
        return False
    return bool(_429_SIGNATURE_RE.search(text))


def run_with_429_backoff(attempt_fn, log_path: Path, iid: str, max_retries: int = len(RETRY_BACKOFF_S)) -> dict:
    """Call `attempt_fn()` (a full build+evaluate for one instance). If it
    comes back with a retryable status *and* the log shows the Maven-mirror
    429 signature, wait out an increasing backoff and retry from scratch --
    an immediate retry lands in the same rate-limit window and reproduces
    the same 429, which is exactly what made the still-429 backlog so
    persistent even under fully serial execution."""
    result = {}
    attempt = 0
    for attempt in range(max_retries + 1):
        result = attempt_fn()
        if result.get("status") not in RETRYABLE_STATUSES or not log_has_429(log_path):
            break
        if attempt < max_retries:
            delay = RETRY_BACKOFF_S[attempt]
            print(f"[429-backoff] {iid}: status={result.get('status')}, 429 in log, "
                  f"waiting {delay}s before retry {attempt + 2}/{max_retries + 1}")
            time.sleep(delay)
    result["retry_attempts"] = attempt + 1
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate solution patches for SWE-Rebench-EJ.")
    ap.add_argument("--predictions", help="JSONL of {instance_id, model_patch, model_name_or_path}")
    ap.add_argument("--dataset", default=str(HERE / "instances.jsonl"),
                    help="local path to an instances.jsonl file")
    ap.add_argument("--evaluate-gold", action="store_true",
                    help="ignore predictions; apply each instance's own gold patch (sanity check)")
    ap.add_argument("--instance-ids", nargs="*", default=None, help="evaluate only these")
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--keep-image", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="also print full build+test output to stdout (always written "
                         "to logs/<id>.log regardless)")
    ap.add_argument("--report", default=str(HERE / "report.json"))
    ap.add_argument("--run-tag", default="",
                    help="namespaces the eval image tag (swerebench-eval/<tag>/<id>) so "
                         "concurrent evaluate.py runs over the same instance_ids don't "
                         "collide on image tags")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel evaluate_one() workers (default 1 = sequential, "
                         "identical behavior/output to earlier versions). Each instance "
                         "already builds a uniquely-tagged image (instance_id is part of "
                         "the tag) and writes to its own logs/<id>.log, so raising this is "
                         "safe within one process; it's a plain thread pool since the work "
                         "is almost entirely blocked on subprocess (build/podman) I/O.")
    ap.add_argument("--wait-timeout", type=int, default=WAIT_TIMEOUT_S,
                    help=f"seconds to wait for the test container before killing it and "
                         f"marking the instance 'timeout' (default {WAIT_TIMEOUT_S}). Raise "
                         f"this for instances whose build is genuinely large/slow rather than "
                         f"wedged, e.g. large multi-module Gradle builds.")
    ap.add_argument("--use-image", action="store_true",
                    help="evaluate OFFLINE against each instance's provided/pre-built "
                         f"image ({V2_IMAGE_REPO.format('<id>')}:{V2_IMAGE_TAG} by default — "
                         "see --v2-repo/--v2-tag) instead of building a fresh (networked) "
                         "image per instance. Pulls the image, runs in a --network=none "
                         "container with the exact label-class-scoped offline command the "
                         "image was proven with (no Maven Central / Gradle egress, no 429s).")
    ap.add_argument("--v2-repo", default=V2_IMAGE_REPO,
                    help="GHCR name template for --use-image (default %(default)s).")
    ap.add_argument("--v2-tag", default=V2_IMAGE_TAG,
                    help="image tag for --use-image (default %(default)s).")
    ap.add_argument("--v2-online", action="store_true",
                    help="with --use-image: keep pulling the provided image, but drop "
                         "--network=none and the -o/--offline build flag. For instances "
                         "whose baked .m2/.gradle cache is missing a dependency the "
                         "offline command can never resolve (e.g. a floating SNAPSHOT), "
                         "which otherwise always come back no_tests_ran regardless of "
                         "patch correctness. Scope with --instance-ids to just those.")
    args = ap.parse_args()

    dataset = load_jsonl(Path(args.dataset))
    if args.evaluate_gold:
        preds = {iid: {"model_patch": r["patch"]} for iid, r in dataset.items()}
    else:
        if not args.predictions:
            ap.error("--predictions is required unless --evaluate-gold is set")
        preds = load_jsonl(Path(args.predictions))

    ids = args.instance_ids or list(preds)
    logdir = Path(args.report).parent / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    def run_one(iid):
        if iid not in dataset:
            print(f"[skip] {iid}: not in dataset")
            return None
        if iid not in preds:
            return {"instance_id": iid, "status": "no_prediction"}
        print(f"[eval] {iid} ...")
        res = run_with_429_backoff(
            lambda: evaluate_one(dataset[iid], preds[iid].get("model_patch", ""),
                                 args.engine, logdir, args.keep_image, verbose=args.verbose,
                                 run_tag=args.run_tag, wait_timeout=args.wait_timeout,
                                 use_image=args.use_image, v2_repo=args.v2_repo, v2_tag=args.v2_tag,
                                 v2_online=args.v2_online),
            logdir / f"{iid}.log", iid)
        print(f"       -> {iid} -> {res['status']} (attempts={res['retry_attempts']})")
        return res

    def write_report(results):
        resolved = [r["instance_id"] for r in results if r.get("resolved")]
        report = {
            "total": len(results),
            "resolved_count": len(resolved),
            "resolve_rate": round(len(resolved) / len(results), 3) if results else 0.0,
            "resolved_instances": resolved,
            "unresolved_instances": [r["instance_id"] for r in results if not r.get("resolved")],
            "results": results,
        }
        Path(args.report).write_text(json.dumps(report, indent=2))
        return report

    results = []
    if args.workers <= 1:
        for iid in ids:
            r = run_one(iid)
            if r is not None:
                results.append(r)
                write_report(results)  # incremental save — a multi-hour run shouldn't lose progress on interrupt
    else:
        # Executor.map yields results in input order (not completion order),
        # so the report is identical to a sequential run regardless of --workers.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(run_one, ids):
                if r is not None:
                    results.append(r)
                    write_report(results)

    report = write_report(results)
    print(f"\nResolved {report['resolved_count']}/{report['total']} "
          f"({report['resolve_rate']*100:.1f}%) — report: {args.report}")


if __name__ == "__main__":
    main()

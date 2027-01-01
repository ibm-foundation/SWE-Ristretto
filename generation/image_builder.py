#!/usr/bin/env python3
"""
Shared per-instance container-image build logic for SWE-Rebench-EJ.

evaluate.py and the three agent runners (codex_runner, claude_runner,
mini_runner) each need a container with the instance's repo checked out at
`base_commit` on the right JDK — but they diverge on everything past that:
evaluate.py's local-build path and this module's own `eval_dockerfile()`
(used to build the pre-built images pushed to GHCR) both pull a live
`eclipse-temurin` tag and detect+install the repo's own pinned Maven/Gradle
version; the agent runners pull the same live tag but apt-install a generic
maven/gradle + Node/Python + their CLI, since they need tooling evaluate.py
doesn't and don't run a single fixed test_cmd that benefits from exact
version detection.

Rather than force one `dockerfile()` shape on all four callers, this module
exports the pieces that ARE identical across all of them, for callers to
compose:
  - `jdk_image_live()` — the live eclipse-temurin JDK pull, shared by all
    callers (no pre-built base image; see `eval_dockerfile()`'s docstring
    for why the earlier `swerebench-base:{N}` approach was dropped)
  - Maven/Gradle version detection, in two flavors:
      * `DETECT_MAVEN_VERSION_PY`/`DETECT_GRADLE_VERSION_PY` +
        `MAVEN_VERSION_INSTALL`/`GRADLE_VERSION_INSTALL` — a Python-script
        detector, used by `eval_dockerfile()` only (needs `detect_maven_
        version.py`/`detect_gradle_version.py` COPY'd into the build
        context first; see its caller).
      * `AGENT_MAVEN_VERSION_INSTALL`/`AGENT_GRADLE_VERSION_INSTALL` (via
        `tool_version_install_block()`) — a self-contained bash/grep
        detector with no extra COPY'd files, used by the four agent
        runners (run_claude.py/run_codex.py/run_gemini.py/run_mini.py).
        Promoted from run_gemini.py's copy, which had two fixes
        (version-string sanity filter, archive-exists fallback) the other
        three runners' copies lacked before this module existed.
    Both detect the exact release a repo's wrapper/pom.xml pins instead of
    whatever a generic apt install ships; they differ only in mechanism
    (Python script vs. bash/grep), not in detection priority.
  - the Maven/Gradle mirror config (`MVN_SETTINGS_XML`, `GRADLE_INIT_GRADLE`)
  - the shallow-fetch-with-retry checkout block (`checkout_block()`)
  - `tool_install_block()` for the plain apt-get maven/gradle install (used
    by this module's own now-unused `agent_dockerfile()`/
    `agent_dockerfile_from_prebuilt()` helpers — superseded for the real
    agent runners by `tool_version_install_block()` above, which does exact-
    version detection instead of installing apt's stale default)
  - `java_version_check_block()` — cross-checks the dataset's `java_version`
    against what the repo's own pom.xml/build.gradle actually declares,
    logging a warning on mismatch (see its docstring for why this can only
    warn, not change which JDK image was already pulled)

This also fixes run_mini.py's drift: it was the only caller using a plain
`git clone` (full history, no retry) instead of the shallow-fetch-with-retry
loop run_claude.py/run_codex.py already used (run_gemini.py had the same
drift). Routing all four through `checkout_block()` closes that gap.
"""

import os

# GHCR (GitHub Container Registry, github.com — not GHES): pushed under a
# github.com org/user (GHRIO_TOKEN in .env, a github.com PAT with
# write:packages/read:packages scope — distinct from GITHUB_TOKEN, which is
# a public_repo/read:org PAT used for Stage-1 mining and lacks package
# scope). Unlike Docker Hub, GHCR has no implicit default registry, so the
# host must be prepended to every ref: {REGISTRY}/{org}/swe-ristretto-{iid}:v1.
IMAGE_TAG_VERSION = "v1"
IMAGE_NAME_PREFIX = "swe-ristretto"
REGISTRY = "ghcr.io"


def registry_image_ref(org: str, instance_id: str) -> str:
    """Tag scheme for pre-built, pushed eval images (see build_and_push_images.py):
    ghcr.io/{org}/swe-ristretto-{instance_id_lowercase}:v1.

    `org` is lowercased — OCI image refs must be all-lowercase even when the
    GitHub org itself has mixed case (e.g. "SWE-Glue" -> "swe-glue")."""
    return f"{REGISTRY}/{org.lower()}/{IMAGE_NAME_PREFIX}-{instance_id.lower()}:{IMAGE_TAG_VERSION}"

def jdk_image_live(java: int, jammy: bool = True) -> str:
    """Live eclipse-temurin pull for a given Java version (agent runners).

    Overridable via $JDK_REGISTRY because shared cluster IPs hit Docker Hub's
    anonymous pull rate limit (~100 pulls/6h). Public mirrors:
      docker.io/library/eclipse-temurin               # default; rate-limited anon
      public.ecr.aws/docker/library/eclipse-temurin   # AWS public ECR mirror
      mirror.gcr.io/library/eclipse-temurin            # Google's docker.io mirror
    `jammy=True` pins -jammy (Ubuntu 22.04 LTS): the untagged :{N}-jdk variants
    float to Ubuntu 26.04 (`resolute`) whose ports.ubuntu.com mirrors are
    unstable.
    """
    base = os.environ.get("JDK_REGISTRY", "docker.io/library/eclipse-temurin")
    suffix = "-jdk-jammy" if jammy else "-jdk"
    tag = {8: f"8{suffix}", 11: f"11{suffix}", 17: f"17{suffix}", 21: f"21{suffix}"}.get(
        java, f"17{suffix}")
    return f"{base}:{tag}"


# Maven settings.xml — mirror Maven Central via Google's bucket (no per-IP
# rate limits; fixes the cluster of 429-driven "Non-resolvable parent POM"
# failures for parents that ARE in Central, like org.apache:apache:18,
# org.springframework.boot:spring-boot-starter-parent:3.4.5,
# org.sonatype.oss:oss-parent:5, org.moditect:moditect-org-parent:1.4.0).
# Also add Spring + Sonatype + Central snapshots so SNAPSHOT parent POMs
# (org.springframework.cloud:spring-cloud-build:4.0.7-SNAPSHOT, ...) can be
# resolved. The one parent this can't fix is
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

# Gradle init script — prepends the same mirror chain to every Gradle build's
# repositories{} block. Applied via /root/.gradle/init.d/*.gradle.
#
# Two injection points, both needed:
#  1. `beforeSettings` adds the mirrors to Settings.dependencyResolutionManagement
#     (guarded by its own try/catch: `beforeSettings` itself doesn't exist pre-
#     Gradle-6.0, and dependencyResolutionManagement doesn't exist pre-6.8).
#     This is the ONLY injection point that works for repos that opt into
#     centralized dependency management with
#     `repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)` (e.g.
#     apereo/cas) — that mode makes any project-level `repositories {}` block
#     (including one added by an allprojects init script) a hard build
#     failure: "Build was configured to prefer settings repositories over
#     project repositories but repository 'maven' was added by
#     initialization script".
#  2. `allprojects { repositories {...} }` is kept for every other repo (the
#     majority, which don't use centralized management) since settings-level
#     repos are only consulted as a fallback when a project declares none of
#     its own — most repos declare mavenCentral() etc. directly in
#     build.gradle, so without this block the mirror would never actually be
#     used for them. Wrapped in try/catch so it no-ops (rather than failing
#     the build) on the FAIL_ON_PROJECT_REPOS repos already covered by (1).
GRADLE_INIT_GRADLE = r"""try {
    beforeSettings { settings ->
        settings.pluginManagement {
            repositories {
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
                gradlePluginPortal()
            }
        }
        settings.dependencyResolutionManagement {
            repositories {
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
                maven { url 'https://repo.spring.io/snapshot' }
                maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
                mavenCentral { content { excludeGroup 'org.bouncycastle' } }
            }
        }
    }
} catch (Throwable ignored) {}

// v10/v11 ported from evaluate.py's GRADLE_INIT_GRADLE (see its comments for
// the full root-cause writeup): bouncycastle's transitive deps are declared
// as version RANGES by its own POMs, and Gradle's dynamic-version resolution
// queries every declared repo -- ours and the target project's own -- to
// build the candidate list, so a single 429 against the real
// repo.maven.apache.org host (reached via either gradlePluginPortal()'s
// proxy or mavenCentral() directly) aborts the whole resolution. v10 excludes
// org.bouncycastle from this script's own mavenCentral()/gradlePluginPortal()
// content; v11 additionally pins any bouncycastle range request to a fixed
// version so resolution succeeds at the first satisfying repo (fixed-version
// resolution short-circuits, unlike ranges) even when a project's own
// unfiltered repos are also in play.
allprojects {
    try {
        buildscript {
            repositories {
                maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
                maven { url 'https://repo.spring.io/snapshot' }
                maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
                mavenCentral { content { excludeGroup 'org.bouncycastle' } }
                gradlePluginPortal { content { excludeGroup 'org.bouncycastle' } }
            }
        }
        repositories {
            maven { url 'https://maven-central.storage-download.googleapis.com/maven2' }
            maven { url 'https://repo.spring.io/snapshot' }
            maven { url 'https://oss.sonatype.org/content/repositories/snapshots' }
            mavenCentral { content { excludeGroup 'org.bouncycastle' } }
            gradlePluginPortal { content { excludeGroup 'org.bouncycastle' } }
        }
    } catch (Throwable ignored) {
        // FAIL_ON_PROJECT_REPOS: mirrors already injected via
        // settings.dependencyResolutionManagement above.
    }
}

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


def checkout_block(repo: str, base_commit: str) -> str:
    """RUN block that shallow-fetches `base_commit` (a few MB) instead of a
    full history clone (many hundreds of MB for repos like BaseXdb/basex).
    Retries 3x with 15s backoff to survive GitHub's transient HTTP/2
    sideband hangups under concurrent-clone load (multi-shard runs).

    Every caller must precede this with `WORKDIR /workspace` and follow it
    with `WORKDIR /workspace/repo`.
    """
    return f"""RUN mkdir repo && cd repo && git init -q \\
 && git remote add origin https://github.com/{repo}.git \\
 && for i in 1 2 3; do \\
      git fetch --depth 1 origin {base_commit} && break; \\
      echo "[retry] fetch attempt $i failed, sleeping 15s"; sleep 15; \\
    done \\
 && git -c advice.detachedHead=false checkout FETCH_HEAD"""


def tool_install_block(install_config: dict) -> str:
    """apt-get maven/gradle when the repo has no build-tool wrapper to
    bootstrap its own. Used by the agent runners (which pull a bare JDK
    image); evaluate.py doesn't need this since swerebench-base ships
    maven/gradle preinstalled."""
    build_tool = install_config.get("build_tool")
    if build_tool == "maven" and not install_config.get("uses_wrapper"):
        return "RUN apt-get update && apt-get install -y maven && rm -rf /var/lib/apt/lists/*"
    if build_tool == "gradle" and not install_config.get("uses_wrapper"):
        return "RUN apt-get update && apt-get install -y gradle && rm -rf /var/lib/apt/lists/*"
    return ""


# Detect the exact Maven/Gradle version a repo needs and install precisely
# that release, instead of whatever apt/a pre-baked base image happens to
# ship (too old for a lot of real repos' maven-enforcer-plugin floors or
# wrapper pins). Priority order (Maven):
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
# `./gradlew` directly, to avoid 429-rate-limit storms against
# repo.maven.apache.org from wrapper bootstrap downloads across many
# concurrent containers — same end result (repo's own pinned version),
# without the wrapper's own network fetch.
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


# ---------------------------------------------------------------------------
# Agent-runner Maven/Gradle version install (bash/grep detector)
# ---------------------------------------------------------------------------
# Self-contained bash/grep detection — no COPY'd .py script needed, unlike
# MAVEN_VERSION_INSTALL/GRADLE_VERSION_INSTALL above. Promoted from
# run_gemini.py's copy (the only one of the four agent runners whose version
# had both of these fixes before this module existed):
#   1. `grep -oE '^[0-9]+(\.[0-9]+)*$'` sanity-filters the RequireMavenVersion
#      match — without it, an unusual enforcer-plugin version expression can
#      leave $V holding something that isn't a clean dotted version number.
#   2. If the detected version's archive doesn't actually exist on
#      archive.apache.org (curl fails), fall back to DEFAULT_MAVEN_VERSION
#      instead of leaving the image build broken on an unarchived version.
# Detection runs AFTER the repo checkout (it reads the repo's own files), so
# callers must place this after checkout_block(), not before.
AGENT_MAVEN_VERSION_INSTALL = r"""RUN cd repo && \
    V=$(grep -oP 'distributionUrl=.*apache-maven-\K[0-9.]+' .mvn/wrapper/maven-wrapper.properties 2>/dev/null) ; \
    [ -z "$V" ] && V=$(grep -oP '<maven>\s*\K[0-9.]+' pom.xml 2>/dev/null | head -1) ; \
    [ -z "$V" ] && V=$(grep -zioP '(?s)RequireMavenVersion.{0,500}?<version>\s*[\[(]?\K[0-9.]+' pom.xml 2>/dev/null | tr '\0' '\n' | grep -oE '^[0-9]+(\.[0-9]+)*$' | head -1) ; \
    V=${V:-%s} ; \
    curl -fsSL https://archive.apache.org/dist/maven/maven-3/$V/binaries/apache-maven-$V-bin.tar.gz -o /tmp/maven.tar.gz \
      || { V=%s ; curl -fsSL https://archive.apache.org/dist/maven/maven-3/$V/binaries/apache-maven-$V-bin.tar.gz -o /tmp/maven.tar.gz ; } \
    && tar -xzf /tmp/maven.tar.gz -C /opt && rm /tmp/maven.tar.gz \
    && ln -sf /opt/apache-maven-$V/bin/mvn /usr/local/bin/mvn""" % (DEFAULT_MAVEN_VERSION, DEFAULT_MAVEN_VERSION)

AGENT_GRADLE_VERSION_INSTALL = r"""RUN cd repo && \
    V=$(grep -oP 'distributionUrl=.*gradle-\K[0-9.]+' gradle/wrapper/gradle-wrapper.properties 2>/dev/null) ; \
    V=${V:-%s} ; \
    curl -fsSL https://services.gradle.org/distributions/gradle-$V-bin.zip -o /tmp/gradle.zip \
    && mkdir -p /opt/gradle && unzip -q /tmp/gradle.zip -d /opt/gradle && rm /tmp/gradle.zip \
    && ln -sf /opt/gradle/gradle-$V/bin/gradle /usr/local/bin/gradle""" % DEFAULT_GRADLE_VERSION


def tool_version_install_block(install_config: dict) -> str:
    """Exact-version Maven/Gradle install for the agent runners — returns
    AGENT_MAVEN_VERSION_INSTALL/AGENT_GRADLE_VERSION_INSTALL when the repo
    has no wrapper to self-bootstrap, else "" (wrapper repos install nothing
    here; ./mvnw/./gradlew handle their own pinned version).

    Must be placed AFTER the repo checkout in the generated Dockerfile —
    detection reads the repo's own pom.xml/wrapper properties."""
    build_tool = install_config.get("build_tool")
    if build_tool == "maven" and not install_config.get("uses_wrapper"):
        return AGENT_MAVEN_VERSION_INSTALL
    if build_tool == "gradle" and not install_config.get("uses_wrapper"):
        return AGENT_GRADLE_VERSION_INSTALL
    return ""


# ---------------------------------------------------------------------------
# Java-version cross-check
# ---------------------------------------------------------------------------
# The dataset's `java_version` field picks which JDK base image gets pulled
# (jdk_image_live(), called before any RUN step exists — there's no
# container yet to detect the repo's own declared version from at that
# point). This block runs AFTER the checkout and is a pure detection/logging
# step: it greps the repo's own pom.xml/build.gradle[.kts] for a declared
# Java version and compares it to the dataset's value, but it CANNOT change
# which JDK image was already pulled for FROM — that would require a
# two-stage build (detect in a throwaway stage, then build the real image
# FROM the right JDK) or ARG-based FROM switching, both materially bigger
# than this dedup pass. On a mismatch it logs which version it considers
# authoritative (the repo's own declaration) so a human reviewing build logs
# can catch a dataset/repo java_version drift, even though the running
# container still has the dataset-selected JDK.
#
# Detection conventions (first match wins, in this order):
#   Maven (pom.xml):
#     <maven.compiler.release>N</maven.compiler.release>
#     <maven.compiler.source>N</maven.compiler.source>
#     <release>N</release> or <source>N</source> inside maven-compiler-plugin config
#   Gradle (build.gradle / build.gradle.kts):
#     sourceCompatibility = N  /  sourceCompatibility = JavaVersion.VERSION_N
#     languageVersion.set(JavaLanguageVersion.of(N))  (toolchain block)
JAVA_VERSION_CHECK = r"""RUN cd repo && \
    DECLARED=$(grep -oP '<maven\.compiler\.(?:release|source)>\s*\K1?\.?[0-9]+' pom.xml 2>/dev/null | head -1) ; \
    [ -z "$DECLARED" ] && DECLARED=$(grep -ozP '(?s)maven-compiler-plugin.{0,800}?<(?:release|source)>\s*\K1?\.?[0-9]+' pom.xml 2>/dev/null | tr '\0' '\n' | head -1) ; \
    [ -z "$DECLARED" ] && DECLARED=$(grep -rhoP 'sourceCompatibility\s*=\s*(?:JavaVersion\.VERSION_)?\K1?\.?[0-9]+' build.gradle build.gradle.kts 2>/dev/null | head -1) ; \
    [ -z "$DECLARED" ] && DECLARED=$(grep -rhoP 'languageVersion\.set\(JavaLanguageVersion\.of\(\K[0-9]+' build.gradle build.gradle.kts 2>/dev/null | head -1) ; \
    DECLARED=${DECLARED#1.} ; \
    if [ -n "$DECLARED" ] && [ "$DECLARED" != "%s" ]; then \
        echo "[java-version] dataset says %s, repo declares $DECLARED -- repo's own declaration is authoritative (note: this container was already built with JDK %s; a live JDK swap is out of scope for this check)" >&2 ; \
    else \
        echo "[java-version] dataset (%s) matches repo declaration (or none found); OK" ; \
    fi"""


def java_version_check_block(dataset_java_version: int) -> str:
    """RUN block that cross-checks `dataset_java_version` against the Java
    version the repo's own build file declares, logging a warning on
    mismatch. See JAVA_VERSION_CHECK's comment for why this can only warn,
    not change which JDK image the container was already built FROM.

    Must be placed AFTER the repo checkout — detection reads the repo's own
    pom.xml/build.gradle[.kts]."""
    v = str(dataset_java_version)
    return JAVA_VERSION_CHECK % (v, v, v, v)


def dependency_warm_block(install_config: dict) -> str:
    """RUN block that pre-fetches Maven/Gradle dependencies and compiles test
    sources at image-build time, so a puller's first `evaluate.py` run needs
    no network access to resolve dependencies (matches the swerebenchv2
    precedent: their pushed images run `mvn ... dependency:go-offline
    test-compile` / the Gradle equivalent, then prune build output).

    Derived from the instance's own `test_cmd` (module path + wrapper choice
    already correct for this repo) rather than guessing a module list —
    swap the terminal goal (`test` -> `test-compile`/`testClasses`) and drop
    the `-Dtest=...`/`--tests ...` filters, which are irrelevant for a
    compile-only warm. `|| true`: a partial/flaky network hiccup here must
    never fail the image build — evaluate.py re-resolves at run time if the
    warm didn't fully complete.
    """
    build_tool = install_config.get("build_tool")
    cmd = install_config.get("test_cmd", "")
    cmd = cmd.replace("./mvnw", "mvn").replace("mvnw", "mvn")
    # Same idea for `./gradlew`: its own wrapper bootstrap downloads
    # gradle-<v>-bin.zip from services.gradle.org on first run and can time
    # out under this network's throughput (see Task #112). System gradle at
    # the wrapper's pinned version is already installed in the image, so
    # alias to it instead.
    cmd = cmd.replace("./gradlew", "gradle").replace("gradlew", "gradle")
    if build_tool == "maven":
        import re
        cmd = re.sub(r"-Dtest=\S+", "", cmd)
        cmd = re.sub(r"-Dsurefire\.failIfNoSpecifiedTests=\S+", "", cmd)
        cmd = re.sub(r"\btest\b\s*$", "dependency:go-offline test-compile", cmd.strip())
        return (f"RUN ({cmd.strip()}); "
                f"find . -type d -name target -prune -exec rm -rf {{}} + ; true")
    if build_tool == "gradle":
        import re
        cmd = re.sub(r"--tests\s+\S+", "", cmd).strip()
        # Derive the exact target module's build/ dir from the Gradle task
        # token itself (e.g. `:spring-boot-project:spring-boot-autoconfigure:test`
        # -> spring-boot-project/spring-boot-autoconfigure/build) and prune
        # only that one path — never a recursive `find -name build`, which
        # is unsafe: it can delete an included/composite build's own output
        # dir (buildSrc/, or a differently-named convention-plugin module
        # like hibernate's local-build-plugins/) that a later real Gradle
        # invocation still needs via its ~/.gradle/caches transform cache.
        prune_path = None
        tokens = cmd.split()
        for i, tok in enumerate(tokens):
            m = re.match(r"^(:?(?:[\w.-]+:)*)test$", tok)
            if m:
                prefix = m.group(1)
                module = prefix.strip(":").replace(":", "/")
                prune_path = f"{module}/build" if module else "build"
                tokens[i] = f"{prefix}testClasses"
                break
        cmd = " ".join(tokens)
        prune = f"rm -rf {prune_path}" if prune_path else "true"
        return f"RUN ({cmd}); {prune} ; true"
    return ""


def eval_dockerfile(inst: dict) -> str:
    """The pre-built, pushed registry image: live JDK pull + per-repo
    Maven/Gradle version detection (matches evaluate.py's own local-build
    dockerfile()) + Maven/Gradle mirror config + repo checkout + pre-warmed
    dependencies/test compile. No agent CLI.

    v6: dropped the pre-built `swerebench-base:{N}` images (git/python3/
    maven/gradle baked in via a one-time manual `podman build`) in favor of
    a live eclipse-temurin pull + the same apt-install/version-detection
    steps evaluate.py already uses. Two reasons: (1) swerebench-base was a
    local-only image with no durable source (its Dockerfile lived in /tmp
    and didn't survive a host restart/disk-cleanup, silently breaking every
    registry-image build with "manifest unknown"); (2) even when present, it
    pinned apt's single ancient Maven/Gradle release for every repo, causing
    the same maven-enforcer-plugin RequireMavenVersion failures evaluate.py's
    v5 fix eliminated for the local-build path — pushing 283 images built
    this way would have reintroduced that bug for every repo whose enforcer
    floor exceeds apt's version.
    """
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    image = jdk_image_live(java)
    tool_install = ""
    if ic.get("build_tool") == "maven":
        tool_install = MAVEN_VERSION_INSTALL
    elif ic.get("build_tool") == "gradle":
        # Install unconditionally, including (especially) when the repo has
        # its own wrapper -- see the matching fix/comment in evaluate.py's
        # dockerfile() (Task #112).
        tool_install = GRADLE_VERSION_INSTALL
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
COPY detect_maven_version.py detect_gradle_version.py /tmp/
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
{tool_install}
WORKDIR /workspace/repo
{dependency_warm_block(ic)}
"""


def agent_dockerfile(inst: dict, cli_install_block: str, jammy: bool = True) -> str:
    """Shared shape for the three agent runners' images: live eclipse-temurin
    JDK pull + apt-get maven/gradle (if no wrapper) + `cli_install_block`
    (Node/Python + the agent CLI, caller-supplied since each runner installs
    a different CLI) + repo checkout at base_commit.

    The test_patch and gold patch are deliberately NOT present in this image
    — only the repo checkout, so the agent can't see the answer.
    """
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    image = jdk_image_live(java, jammy=jammy)
    tool_install = tool_install_block(ic)
    return f"""FROM {image}
{tool_install}
{cli_install_block}
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
WORKDIR /workspace/repo
"""


def agent_dockerfile_from_prebuilt(base_image: str, cli_install_block: str) -> str:
    """Agent image built FROM an already-pulled pre-built eval image
    (see registry_image_ref/build_and_push_images.py), which already has the
    JDK, Maven/Gradle mirror config, and repo checked out at base_commit.
    Skips the JDK pull, apt-get maven/gradle, and checkout_block() entirely —
    only the CLI layer is added.

    The test_patch and gold patch are deliberately NOT present in the base
    image — only the repo checkout, so the agent can't see the answer.
    """
    return f"""FROM {base_image}
{cli_install_block}
WORKDIR /workspace/repo
"""

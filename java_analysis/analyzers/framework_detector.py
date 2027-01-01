"""
Framework Detector - Detect Java frameworks, libraries, platforms, and architecture tags.

This module classifies Java repositories along four dimensions:
  1. Platform / Runtime Target
  2. Architecture / Purpose
  3. Java Version
  4. Framework / Toolkit (with sub-categories)

Detection is data-driven: most tags are defined as rules in DETECTION_RULES and
evaluated generically.  A handful of tags (Java SE, architecture inference) use
dedicated heuristics.
"""
import logging
import re
from typing import Dict, List, Optional, Any, Set, Callable, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

from .build_analyzer import MavenAnalyzer, GradleAnalyzer, detect_build_system
from .pattern_detector import PatternDetector
from .config import FRAMEWORK_CONFIDENCE_WEIGHTS
from .html_utility import generate_html_report

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RepoInfo:
    repo_name: str
    repo_url: str
    language: str
    instance_id: int


@dataclass
class TagResult:
    """Result of detecting a single tag."""
    tag: str
    dimension: str
    category: str
    detected: bool
    version: str = ""
    confidence: str = "medium"
    indicators: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Taxonomy & Detection Rules
# ---------------------------------------------------------------------------

# Canonical tag taxonomy --------------------------------------------------
TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "platform": {
        "platform": [
            "java-se", "java-ee", "spring-boot", "android",
            "graalvm", "kotlin-multiplatform",
        ],
    },
    "architecture": {
        "architecture": [
            "web-app", "web-api", "batch", "messaging",
            "integration", "workflow", "microservice", "desktop",
            "cli", "library", "plugin", "scheduler",
            "streaming", "gateway", "monolith",
        ],
    },
    "java-version": {
        "java-version": [
            "java-8", "java-11", "java-17", "java-21",
            "java-22", "java-25",
        ],
    },
    "framework": {
        "web-api": [
            "spring-mvc", "spring-webflux", "jax-rs", "jsf",
            "thymeleaf", "vaadin", "micronaut", "quarkus",
            "vert-x", "dropwizard", "jakarta-servlet",
            "grpc-java", "graphql-java",
        ],
        "data-persistence": [
            "jpa", "hibernate", "spring-data", "mybatis",
            "jdbc", "jooq", "flyway", "liquibase",
        ],
        "messaging-streaming": [
            "jms", "kafka", "rabbitmq", "activemq",
            "spring-cloud-stream", "kafka-streams",
            "apache-flink", "apache-spark",
        ],
        "batch-scheduling": [
            "spring-batch", "jakarta-batch", "quartz",
        ],
        "integration-workflow": [
            "apache-camel", "spring-integration",
            "camunda", "jbpm", "temporal",
        ],
        "security": [
            "spring-security", "keycloak", "oauth2", "jwt",
        ],
        "cloud-infrastructure": [
            "spring-cloud", "kubernetes", "docker",
            "eureka", "consul", "istio",
        ],
        "resilience": [
            "resilience4j",
        ],
        "observability": [
            "micrometer", "opentelemetry", "zipkin",
            "jaeger", "slf4j", "logback",
        ],
        "testing": [
            "junit-4", "junit-5", "testng", "mockito",
            "spock", "testcontainers", "arquillian", "cucumber",
        ],
        "build": [
            "maven", "gradle", "ant",
        ],
        "desktop-mobile": [
            "javafx", "swing", "android-sdk", "jetpack-compose",
        ],
        "utility": [
            "lombok", "guava", "apache-commons",
        ],
    },
}


def _dep_rule(group_contains=None, artifact_contains=None,
              group_starts=None, artifact_starts=None,
              group_equals=None, artifact_equals=None):
    """Build a dependency-matching predicate from keyword arguments."""
    def predicate(group_id: str, artifact_id: str, dep: dict) -> bool:
        if group_contains and group_contains.lower() in group_id:
            return True
        if artifact_contains and artifact_contains.lower() in artifact_id:
            return True
        if group_starts and group_id.startswith(group_starts.lower()):
            return True
        if artifact_starts and artifact_id.startswith(artifact_starts.lower()):
            return True
        if group_equals and group_id == group_equals.lower():
            return True
        if artifact_equals and artifact_id == artifact_equals.lower():
            return True
        return False
    return predicate


@dataclass
class DetectionRule:
    """Declarative rule for detecting a tag."""
    tag: str
    dimension: str
    category: str
    dep_predicates: List[Callable] = field(default_factory=list)
    import_prefixes: List[str] = field(default_factory=list)
    import_keywords: List[str] = field(default_factory=list)
    config_names: List[str] = field(default_factory=list)
    file_globs: List[str] = field(default_factory=list)


# fmt: off
DETECTION_RULES: List[DetectionRule] = [

    # ── Platform / Runtime Target ─────────────────────────────────────────
    DetectionRule(
        tag="spring-boot", dimension="platform", category="platform",
        dep_predicates=[_dep_rule(group_contains="springframework.boot")],
        config_names=["application.properties", "application.yml", "application.yaml"],
    ),
    DetectionRule(
        tag="java-ee", dimension="platform", category="platform",
        dep_predicates=[
            _dep_rule(group_starts="jakarta."),
            _dep_rule(group_starts="javax."),
            _dep_rule(group_starts="org.glassfish"),
            _dep_rule(group_starts="fish.payara"),
            _dep_rule(group_starts="org.wildfly"),
            _dep_rule(group_starts="org.jboss"),
            _dep_rule(group_starts="io.openliberty"),
            _dep_rule(group_starts="org.apache.tomee"),
        ],
        import_prefixes=["jakarta.", "javax."],
        config_names=["beans.xml", "web.xml", "glassfish-web.xml",
                       "payara-resources.xml", "microprofile-config.properties",
                       "persistence.xml"],
    ),
    DetectionRule(
        tag="android", dimension="platform", category="platform",
        dep_predicates=[
            _dep_rule(group_starts="com.android"),
            _dep_rule(group_starts="androidx."),
            _dep_rule(group_contains="android.tools.build"),
        ],
        import_prefixes=["android.", "androidx."],
        file_globs=["AndroidManifest.xml"],
    ),
    DetectionRule(
        tag="graalvm", dimension="platform", category="platform",
        dep_predicates=[
            _dep_rule(group_starts="org.graalvm"),
            _dep_rule(artifact_contains="native-image"),
        ],
        import_prefixes=["org.graalvm."],
    ),
    DetectionRule(
        tag="kotlin-multiplatform", dimension="platform", category="platform",
        dep_predicates=[
            _dep_rule(artifact_contains="kotlin-multiplatform"),
            _dep_rule(artifact_contains="kotlin-stdlib-common"),
        ],
        file_globs=["build.gradle.kts"],
        import_prefixes=["kotlin."],
    ),
    # java-se is handled as a fallback in the detector class

    # ── Framework / Toolkit: Web & API ────────────────────────────────────
    DetectionRule(
        tag="spring-mvc", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(artifact_contains="spring-webmvc"),
            _dep_rule(artifact_contains="spring-web"),
        ],
        import_prefixes=["org.springframework.web."],
    ),
    DetectionRule(
        tag="spring-webflux", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(artifact_contains="spring-webflux")],
        import_prefixes=["org.springframework.web.reactive."],
    ),
    DetectionRule(
        tag="jax-rs", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(group_starts="org.glassfish.jersey"),
            _dep_rule(group_starts="com.sun.jersey"),
            _dep_rule(artifact_contains="jaxrs"),
            _dep_rule(artifact_contains="javax.ws.rs"),
            _dep_rule(artifact_contains="jakarta.ws.rs"),
        ],
        import_prefixes=["javax.ws.rs.", "jakarta.ws.rs.",
                          "org.glassfish.jersey.", "com.sun.jersey."],
    ),
    DetectionRule(
        tag="jsf", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(artifact_contains="jsf"),
            _dep_rule(artifact_contains="jakarta.faces"),
            _dep_rule(artifact_contains="javax.faces"),
            _dep_rule(artifact_contains="myfaces"),
        ],
        import_prefixes=["javax.faces.", "jakarta.faces.",
                          "org.apache.myfaces."],
        file_globs=["faces-config.xml"],
    ),
    DetectionRule(
        tag="thymeleaf", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_contains="thymeleaf")],
        import_prefixes=["org.thymeleaf."],
    ),
    DetectionRule(
        tag="vaadin", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_starts="com.vaadin")],
        import_prefixes=["com.vaadin."],
    ),
    DetectionRule(
        tag="micronaut", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_contains="micronaut")],
        import_prefixes=["io.micronaut."],
    ),
    DetectionRule(
        tag="quarkus", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_contains="quarkus")],
        import_prefixes=["io.quarkus."],
    ),
    DetectionRule(
        tag="vert-x", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_starts="io.vertx")],
        import_prefixes=["io.vertx."],
    ),
    DetectionRule(
        tag="dropwizard", dimension="framework", category="web-api",
        dep_predicates=[_dep_rule(group_starts="io.dropwizard")],
        import_prefixes=["io.dropwizard."],
    ),
    DetectionRule(
        tag="jakarta-servlet", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(artifact_contains="jakarta.servlet"),
            _dep_rule(artifact_contains="javax.servlet"),
            _dep_rule(artifact_contains="servlet-api"),
        ],
        import_prefixes=["jakarta.servlet.", "javax.servlet."],
    ),
    DetectionRule(
        tag="grpc-java", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(group_starts="io.grpc"),
            _dep_rule(artifact_contains="grpc"),
        ],
        import_prefixes=["io.grpc."],
    ),
    DetectionRule(
        tag="graphql-java", dimension="framework", category="web-api",
        dep_predicates=[
            _dep_rule(group_contains="graphql"),
            _dep_rule(artifact_contains="graphql"),
        ],
        import_prefixes=["graphql."],
    ),

    # ── Framework / Toolkit: Data & Persistence ───────────────────────────
    DetectionRule(
        tag="jpa", dimension="framework", category="data-persistence",
        dep_predicates=[
            _dep_rule(artifact_contains="jakarta.persistence"),
            _dep_rule(artifact_contains="javax.persistence"),
            _dep_rule(artifact_contains="hibernate-jpa"),
        ],
        import_prefixes=["jakarta.persistence.", "javax.persistence."],
        config_names=["persistence.xml"],
    ),
    DetectionRule(
        tag="hibernate", dimension="framework", category="data-persistence",
        dep_predicates=[_dep_rule(group_contains="hibernate")],
        import_prefixes=["org.hibernate."],
        config_names=["hibernate.cfg.xml"],
    ),
    DetectionRule(
        tag="spring-data", dimension="framework", category="data-persistence",
        dep_predicates=[
            _dep_rule(artifact_contains="spring-data"),
            _dep_rule(artifact_contains="spring-boot-starter-data"),
        ],
        import_prefixes=["org.springframework.data."],
    ),
    DetectionRule(
        tag="mybatis", dimension="framework", category="data-persistence",
        dep_predicates=[_dep_rule(group_contains="mybatis")],
        import_prefixes=["org.apache.ibatis.", "org.mybatis."],
        config_names=["mybatis-config.xml"],
        file_globs=["*Mapper.xml"],
    ),
    DetectionRule(
        tag="jdbc", dimension="framework", category="data-persistence",
        dep_predicates=[
            _dep_rule(artifact_contains="spring-jdbc"),
            _dep_rule(artifact_contains="commons-dbcp"),
            _dep_rule(artifact_contains="hikaricp"),
            _dep_rule(artifact_contains="c3p0"),
        ],
        import_prefixes=["java.sql.", "javax.sql."],
    ),
    DetectionRule(
        tag="jooq", dimension="framework", category="data-persistence",
        dep_predicates=[_dep_rule(group_starts="org.jooq")],
        import_prefixes=["org.jooq."],
    ),
    DetectionRule(
        tag="flyway", dimension="framework", category="data-persistence",
        dep_predicates=[_dep_rule(group_contains="flyway")],
        import_prefixes=["org.flywaydb."],
        file_globs=["V*__*.sql"],
    ),
    DetectionRule(
        tag="liquibase", dimension="framework", category="data-persistence",
        dep_predicates=[_dep_rule(group_contains="liquibase")],
        import_prefixes=["liquibase."],
        config_names=["liquibase.properties"],
        file_globs=["db.changelog*.xml", "db.changelog*.yaml", "db.changelog*.yml"],
    ),

    # ── Framework / Toolkit: Messaging & Streaming ────────────────────────
    DetectionRule(
        tag="jms", dimension="framework", category="messaging-streaming",
        dep_predicates=[
            _dep_rule(artifact_contains="jakarta.jms"),
            _dep_rule(artifact_contains="javax.jms"),
            _dep_rule(artifact_contains="jms-api"),
        ],
        import_prefixes=["jakarta.jms.", "javax.jms."],
    ),
    DetectionRule(
        tag="kafka", dimension="framework", category="messaging-streaming",
        dep_predicates=[
            _dep_rule(group_contains="kafka"),
            _dep_rule(artifact_contains="kafka"),
        ],
        import_prefixes=["org.apache.kafka."],
    ),
    DetectionRule(
        tag="rabbitmq", dimension="framework", category="messaging-streaming",
        dep_predicates=[
            _dep_rule(group_contains="rabbitmq"),
            _dep_rule(artifact_contains="amqp-client"),
            _dep_rule(artifact_contains="spring-rabbit"),
        ],
        import_prefixes=["com.rabbitmq."],
    ),
    DetectionRule(
        tag="activemq", dimension="framework", category="messaging-streaming",
        dep_predicates=[_dep_rule(group_contains="activemq")],
        import_prefixes=["org.apache.activemq."],
    ),
    DetectionRule(
        tag="spring-cloud-stream", dimension="framework", category="messaging-streaming",
        dep_predicates=[_dep_rule(artifact_contains="spring-cloud-stream")],
        import_prefixes=["org.springframework.cloud.stream."],
    ),
    DetectionRule(
        tag="kafka-streams", dimension="framework", category="messaging-streaming",
        dep_predicates=[_dep_rule(artifact_contains="kafka-streams")],
        import_prefixes=["org.apache.kafka.streams."],
    ),
    DetectionRule(
        tag="apache-flink", dimension="framework", category="messaging-streaming",
        dep_predicates=[_dep_rule(group_starts="org.apache.flink")],
        import_prefixes=["org.apache.flink."],
    ),
    DetectionRule(
        tag="apache-spark", dimension="framework", category="messaging-streaming",
        dep_predicates=[_dep_rule(group_starts="org.apache.spark")],
        import_prefixes=["org.apache.spark."],
    ),

    # ── Framework / Toolkit: Batch & Scheduling ───────────────────────────
    DetectionRule(
        tag="spring-batch", dimension="framework", category="batch-scheduling",
        dep_predicates=[_dep_rule(artifact_contains="spring-batch")],
        import_prefixes=["org.springframework.batch."],
    ),
    DetectionRule(
        tag="jakarta-batch", dimension="framework", category="batch-scheduling",
        dep_predicates=[
            _dep_rule(artifact_contains="jakarta.batch"),
            _dep_rule(artifact_contains="javax.batch"),
            _dep_rule(artifact_contains="jbatch"),
        ],
        import_prefixes=["jakarta.batch.", "javax.batch."],
    ),
    DetectionRule(
        tag="quartz", dimension="framework", category="batch-scheduling",
        dep_predicates=[_dep_rule(group_contains="quartz")],
        import_prefixes=["org.quartz."],
    ),

    # ── Framework / Toolkit: Integration & Workflow ───────────────────────
    DetectionRule(
        tag="apache-camel", dimension="framework", category="integration-workflow",
        dep_predicates=[_dep_rule(group_starts="org.apache.camel")],
        import_prefixes=["org.apache.camel."],
    ),
    DetectionRule(
        tag="spring-integration", dimension="framework", category="integration-workflow",
        dep_predicates=[_dep_rule(artifact_contains="spring-integration")],
        import_prefixes=["org.springframework.integration."],
    ),
    DetectionRule(
        tag="camunda", dimension="framework", category="integration-workflow",
        dep_predicates=[_dep_rule(group_starts="org.camunda")],
        import_prefixes=["org.camunda."],
    ),
    DetectionRule(
        tag="jbpm", dimension="framework", category="integration-workflow",
        dep_predicates=[_dep_rule(group_contains="jbpm")],
        import_prefixes=["org.jbpm.", "org.kie."],
    ),
    DetectionRule(
        tag="temporal", dimension="framework", category="integration-workflow",
        dep_predicates=[_dep_rule(group_starts="io.temporal")],
        import_prefixes=["io.temporal."],
    ),

    # ── Framework / Toolkit: Security ─────────────────────────────────────
    DetectionRule(
        tag="spring-security", dimension="framework", category="security",
        dep_predicates=[_dep_rule(group_contains="springframework.security")],
        import_prefixes=["org.springframework.security."],
    ),
    DetectionRule(
        tag="keycloak", dimension="framework", category="security",
        dep_predicates=[_dep_rule(group_starts="org.keycloak")],
        import_prefixes=["org.keycloak."],
    ),
    DetectionRule(
        tag="oauth2", dimension="framework", category="security",
        dep_predicates=[
            _dep_rule(artifact_contains="oauth2"),
            _dep_rule(artifact_contains="spring-security-oauth"),
        ],
        import_keywords=["oauth2"],
    ),
    DetectionRule(
        tag="jwt", dimension="framework", category="security",
        dep_predicates=[
            _dep_rule(artifact_contains="jjwt"),
            _dep_rule(artifact_contains="java-jwt"),
            _dep_rule(artifact_contains="nimbus-jose-jwt"),
            _dep_rule(artifact_contains="jose4j"),
        ],
        import_keywords=["jwt", "jsonwebtoken"],
    ),

    # ── Framework / Toolkit: Cloud & Infrastructure ───────────────────────
    DetectionRule(
        tag="spring-cloud", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[_dep_rule(group_contains="springframework.cloud")],
        import_prefixes=["org.springframework.cloud."],
    ),
    DetectionRule(
        tag="kubernetes", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[
            _dep_rule(group_starts="io.kubernetes"),
            _dep_rule(group_starts="io.fabric8"),
        ],
        import_prefixes=["io.kubernetes.", "io.fabric8."],
        file_globs=["Dockerfile", "kubernetes.yml", "k8s/*.yaml"],
    ),
    DetectionRule(
        tag="docker", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[_dep_rule(group_contains="docker")],
        file_globs=["Dockerfile", "docker-compose.yml", "docker-compose.yaml",
                     ".dockerignore"],
    ),
    DetectionRule(
        tag="eureka", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[_dep_rule(artifact_contains="eureka")],
        import_keywords=["eureka"],
    ),
    DetectionRule(
        tag="consul", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[_dep_rule(artifact_contains="consul")],
        import_keywords=["consul"],
    ),
    DetectionRule(
        tag="istio", dimension="framework", category="cloud-infrastructure",
        dep_predicates=[_dep_rule(artifact_contains="istio")],
        file_globs=["istio*.yaml", "istio*.yml"],
    ),

    # ── Framework / Toolkit: Resilience ───────────────────────────────────
    DetectionRule(
        tag="resilience4j", dimension="framework", category="resilience",
        dep_predicates=[_dep_rule(group_starts="io.github.resilience4j")],
        import_prefixes=["io.github.resilience4j."],
    ),

    # ── Framework / Toolkit: Observability ────────────────────────────────
    DetectionRule(
        tag="micrometer", dimension="framework", category="observability",
        dep_predicates=[_dep_rule(group_starts="io.micrometer")],
        import_prefixes=["io.micrometer."],
    ),
    DetectionRule(
        tag="opentelemetry", dimension="framework", category="observability",
        dep_predicates=[_dep_rule(group_starts="io.opentelemetry")],
        import_prefixes=["io.opentelemetry."],
    ),
    DetectionRule(
        tag="zipkin", dimension="framework", category="observability",
        dep_predicates=[
            _dep_rule(group_starts="io.zipkin"),
            _dep_rule(artifact_contains="zipkin"),
        ],
        import_prefixes=["zipkin2.", "io.zipkin."],
    ),
    DetectionRule(
        tag="jaeger", dimension="framework", category="observability",
        dep_predicates=[
            _dep_rule(group_starts="io.jaegertracing"),
            _dep_rule(artifact_contains="jaeger"),
        ],
        import_prefixes=["io.jaegertracing."],
    ),
    DetectionRule(
        tag="slf4j", dimension="framework", category="observability",
        dep_predicates=[_dep_rule(group_starts="org.slf4j")],
        import_prefixes=["org.slf4j."],
    ),
    DetectionRule(
        tag="logback", dimension="framework", category="observability",
        dep_predicates=[_dep_rule(group_starts="ch.qos.logback")],
        import_prefixes=["ch.qos.logback."],
        config_names=["logback.xml", "logback-spring.xml"],
    ),

    # ── Framework / Toolkit: Testing ──────────────────────────────────────
    DetectionRule(
        tag="junit-5", dimension="framework", category="testing",
        dep_predicates=[
            _dep_rule(artifact_contains="junit-jupiter"),
            _dep_rule(group_starts="org.junit.jupiter"),
        ],
        import_prefixes=["org.junit.jupiter."],
    ),
    DetectionRule(
        tag="junit-4", dimension="framework", category="testing",
        dep_predicates=[
            _dep_rule(artifact_equals="junit"),
            _dep_rule(group_equals="junit"),
        ],
        import_prefixes=["org.junit."],
        # Exclude JUnit 5 imports to avoid false positives
        import_keywords=[],
    ),
    DetectionRule(
        tag="testng", dimension="framework", category="testing",
        dep_predicates=[_dep_rule(group_contains="testng")],
        import_prefixes=["org.testng."],
    ),
    DetectionRule(
        tag="mockito", dimension="framework", category="testing",
        dep_predicates=[
            _dep_rule(group_contains="mockito"),
            _dep_rule(artifact_contains="mockito"),
        ],
        import_prefixes=["org.mockito."],
    ),
    DetectionRule(
        tag="spock", dimension="framework", category="testing",
        dep_predicates=[_dep_rule(group_starts="org.spockframework")],
        import_prefixes=["spock.lang."],
        file_globs=["*Spec.groovy"],
    ),
    DetectionRule(
        tag="testcontainers", dimension="framework", category="testing",
        dep_predicates=[_dep_rule(group_contains="testcontainers")],
        import_prefixes=["org.testcontainers."],
    ),
    DetectionRule(
        tag="arquillian", dimension="framework", category="testing",
        dep_predicates=[_dep_rule(group_starts="org.jboss.arquillian")],
        import_prefixes=["org.jboss.arquillian."],
    ),
    DetectionRule(
        tag="cucumber", dimension="framework", category="testing",
        dep_predicates=[_dep_rule(group_contains="cucumber")],
        import_prefixes=["io.cucumber."],
        file_globs=["*.feature"],
    ),

    # ── Framework / Toolkit: Build ────────────────────────────────────────
    # Build tools are detected via file presence rather than dependencies,
    # but we include rules so they participate in the same pipeline.
    DetectionRule(
        tag="maven", dimension="framework", category="build",
        file_globs=["pom.xml"],
    ),
    DetectionRule(
        tag="gradle", dimension="framework", category="build",
        file_globs=["build.gradle", "build.gradle.kts", "settings.gradle",
                     "settings.gradle.kts"],
    ),
    DetectionRule(
        tag="ant", dimension="framework", category="build",
        file_globs=["build.xml"],
    ),

    # ── Framework / Toolkit: Desktop & Mobile ─────────────────────────────
    DetectionRule(
        tag="javafx", dimension="framework", category="desktop-mobile",
        dep_predicates=[
            _dep_rule(group_starts="org.openjfx"),
            _dep_rule(artifact_contains="javafx"),
        ],
        import_prefixes=["javafx."],
    ),
    DetectionRule(
        tag="swing", dimension="framework", category="desktop-mobile",
        import_prefixes=["javax.swing."],
    ),
    DetectionRule(
        tag="android-sdk", dimension="framework", category="desktop-mobile",
        dep_predicates=[
            _dep_rule(group_starts="com.android"),
            _dep_rule(group_starts="androidx."),
        ],
        import_prefixes=["android.", "androidx."],
        file_globs=["AndroidManifest.xml"],
    ),
    DetectionRule(
        tag="jetpack-compose", dimension="framework", category="desktop-mobile",
        dep_predicates=[_dep_rule(artifact_contains="compose")],
        import_prefixes=["androidx.compose."],
    ),

    # ── Framework / Toolkit: Utility ──────────────────────────────────────
    DetectionRule(
        tag="lombok", dimension="framework", category="utility",
        dep_predicates=[
            _dep_rule(group_contains="lombok"),
            _dep_rule(artifact_contains="lombok"),
        ],
        import_prefixes=["lombok."],
    ),
    DetectionRule(
        tag="guava", dimension="framework", category="utility",
        dep_predicates=[
            _dep_rule(group_contains="google.guava"),
            _dep_rule(artifact_equals="guava"),
        ],
        import_prefixes=["com.google.common."],
    ),
    DetectionRule(
        tag="apache-commons", dimension="framework", category="utility",
        dep_predicates=[_dep_rule(group_contains="apache.commons")],
        import_prefixes=["org.apache.commons."],
    ),
]
# fmt: on


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_version(dep: Any, strip_qualifier: bool = False) -> str:
    """Extract version from a dependency."""
    if hasattr(dep, 'version'):
        version = dep.version
    elif isinstance(dep, dict):
        version = dep.get('version', '')
    else:
        version = str(dep)
    if strip_qualifier and version:
        version = version.split('-')[0]
    return version


def compare_versions(v1: str, v2: str) -> int:
    """Compare two version strings: -1 if v1<v2, 0 if equal, 1 if v1>v2."""
    def parse_version(v):
        try:
            return [int(x) for x in v.split('.')]
        except Exception:
            return [0]
    parts1 = parse_version(v1)
    parts2 = parse_version(v2)
    max_len = max(len(parts1), len(parts2))
    parts1 += [0] * (max_len - len(parts1))
    parts2 += [0] * (max_len - len(parts2))
    for p1, p2 in zip(parts1, parts2):
        if p1 < p2:
            return -1
        elif p1 > p2:
            return 1
    return 0


# ---------------------------------------------------------------------------
# Java version mapping
# ---------------------------------------------------------------------------

_JAVA_VERSION_TAGS = {
    "8": "java-8", "1.8": "java-8",
    "11": "java-11",
    "17": "java-17",
    "21": "java-21",
    "22": "java-22",
    "23": "java-23",
}


def _normalize_java_version(raw: str) -> Optional[str]:
    """Map a raw Java version string (e.g. '1.8', '17', '21') to a tag."""
    if not raw:
        return None
    raw = raw.strip()
    # Strip leading '1.' for Java 8 style (1.8 -> 8)
    if raw.startswith("1.") and len(raw) > 2:
        short = raw[2:]
    else:
        short = raw.split('.')[0]
    return _JAVA_VERSION_TAGS.get(short) or _JAVA_VERSION_TAGS.get(raw)


# ---------------------------------------------------------------------------
# Architecture inference heuristics
# ---------------------------------------------------------------------------

# Maps framework tags to the architecture tags they imply
_ARCH_IMPLICATIONS: Dict[str, List[str]] = {
    # web-app indicators (server-rendered UI)
    "jsf": ["web-app"],
    "thymeleaf": ["web-app"],
    "vaadin": ["web-app"],
    # web-api indicators
    "spring-mvc": ["web-api"],
    "spring-webflux": ["web-api"],
    "jax-rs": ["web-api"],
    "grpc-java": ["web-api"],
    "graphql-java": ["web-api"],
    "dropwizard": ["web-api"],
    "micronaut": ["web-api"],
    "quarkus": ["web-api"],
    "vert-x": ["web-api"],
    # batch
    "spring-batch": ["batch"],
    "jakarta-batch": ["batch"],
    # messaging
    "kafka": ["messaging"],
    "rabbitmq": ["messaging"],
    "activemq": ["messaging"],
    "jms": ["messaging"],
    "spring-cloud-stream": ["messaging"],
    # streaming
    "kafka-streams": ["streaming"],
    "apache-flink": ["streaming"],
    "apache-spark": ["streaming"],
    # integration
    "apache-camel": ["integration"],
    "spring-integration": ["integration"],
    # workflow
    "camunda": ["workflow"],
    "jbpm": ["workflow"],
    "temporal": ["workflow"],
    # scheduler
    "quartz": ["scheduler"],
    # desktop
    "javafx": ["desktop"],
    "swing": ["desktop"],
    # mobile (android)
    "android-sdk": [],  # handled via platform
    "jetpack-compose": [],
    # gateway
    "eureka": ["microservice"],
    "consul": ["microservice"],
    "spring-cloud": ["microservice"],
}


# ---------------------------------------------------------------------------
# FrameworkDetector
# ---------------------------------------------------------------------------

class FrameworkDetector:
    """Detects frameworks, libraries, platforms and infers architecture tags."""

    def __init__(self, repo_or_analyzer):
        if isinstance(repo_or_analyzer, str):
            self.repo_path = Path(repo_or_analyzer)
            self.repo = None
        else:
            self.repo = repo_or_analyzer
            self.repo_path = (
                Path(repo_or_analyzer.repo_path)
                if hasattr(repo_or_analyzer, 'repo_path') else None
            )

        self.dependencies: List[Dict[str, Any]] = []
        self.annotations: List[str] = []
        self.config_files: List[str] = []
        self.import_statements: Set[str] = set()
        self.java_version_raw: str = ""
        self._load_data()

    # ── Data loading ──────────────────────────────────────────────────────

    def _load_data(self):
        if self.repo_path:
            build_system = detect_build_system(str(self.repo_path))
            if build_system in ("Maven", "Both"):
                pom_path = self.repo_path / "pom.xml"
                if pom_path.exists():
                    try:
                        maven = MavenAnalyzer(str(pom_path))
                        self.dependencies.extend(maven.get_dependencies())
                        self.java_version_raw = maven.get_java_version() or ""
                    except Exception as e:
                        logger.warning(f"Failed to load Maven dependencies: {e}")
            if build_system in ("Gradle", "Both"):
                for gf in ("build.gradle", "build.gradle.kts"):
                    gp = self.repo_path / gf
                    if gp.exists():
                        try:
                            gradle = GradleAnalyzer(str(gp))
                            self.dependencies.extend(gradle.get_dependencies())
                            if not self.java_version_raw:
                                self.java_version_raw = gradle.get_java_version() or ""
                        except Exception as e:
                            logger.warning(f"Failed to load Gradle dependencies: {e}")
            self.config_files = self._find_config_files()
            self.import_statements = self._collect_java_imports()
        elif self.repo:
            self.dependencies = self.repo.get_dependencies()

    def _find_config_files(self) -> List[str]:
        config_patterns = [
            "application.properties", "application.yml", "application.yaml",
            "persistence.xml", "hibernate.cfg.xml", "mybatis-config.xml",
            "beans.xml", "web.xml", "glassfish-web.xml",
            "payara-resources.xml", "microprofile-config.properties",
            "logback.xml", "logback-spring.xml", "log4j2.xml",
            "faces-config.xml", "liquibase.properties",
        ]
        found = []
        if self.repo_path:
            for pattern in config_patterns:
                for f in self.repo_path.rglob(pattern):
                    found.append(str(f.relative_to(self.repo_path)))
        return found

    def _collect_java_imports(self) -> Set[str]:
        imports: Set[str] = set()
        if not self.repo_path:
            return imports
        import_pattern = re.compile(
            r'^\s*import\s+(?:static\s+)?([\w.*]+)\s*;', re.MULTILINE
        )
        for java_file in self.repo_path.rglob('*.java'):
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                for m in import_pattern.finditer(content):
                    imports.add(m.group(1).strip())
            except Exception as e:
                logger.debug(f"Failed to read imports from {java_file}: {e}")
        return imports

    # ── Internal helpers ──────────────────────────────────────────────────

    def _find_import_matches(self, prefixes: List[str] = None,
                             keywords: List[str] = None) -> List[str]:
        prefixes = [p.lower() for p in (prefixes or [])]
        keywords = [k.lower() for k in (keywords or [])]
        matches = []
        for imp in sorted(self.import_statements):
            imp_lower = imp.lower()
            if (any(imp_lower.startswith(px) for px in prefixes) or
                    any(kw in imp_lower for kw in keywords)):
                matches.append(imp)
        return matches

    def _find_config_matches(self, names: List[str]) -> List[str]:
        needles = [n.lower() for n in names]
        return [c for c in self.config_files
                if any(needle in c.lower() for needle in needles)]

    def _find_file_matches(self, globs: List[str]) -> List[str]:
        """Find files matching glob patterns in the repository."""
        found = []
        if not self.repo_path:
            return found
        for pattern in globs:
            for f in self.repo_path.rglob(pattern):
                found.append(str(f.relative_to(self.repo_path)))
        return found

    def _get_packaging(self) -> Optional[str]:
        if not self.repo_path:
            return None
        pom_path = self.repo_path / 'pom.xml'
        if not pom_path.exists():
            return None
        try:
            maven = MavenAnalyzer(str(pom_path))
            parsed = maven.parse()
            pkg = parsed.get('packaging')
            return pkg.lower() if pkg else None
        except Exception as e:
            logger.warning(f"Failed to determine Maven packaging: {e}")
            return None

    def _match_dependencies(self, predicates: List[Callable]) -> List[Dict]:
        """Return dependencies matching any of the given predicates."""
        matches = []
        for dep in self.dependencies:
            gid = dep.get('groupId', '').lower()
            aid = dep.get('artifactId', '').lower()
            if any(pred(gid, aid, dep) for pred in predicates):
                matches.append(dep)
        return matches

    # ── Rule-based detection ──────────────────────────────────────────────

    def _evaluate_rule(self, rule: DetectionRule) -> TagResult:
        """Evaluate a single DetectionRule and return a TagResult."""
        dep_matches = self._match_dependencies(rule.dep_predicates) if rule.dep_predicates else []
        import_matches = self._find_import_matches(
            prefixes=rule.import_prefixes or [],
            keywords=rule.import_keywords or [],
        )
        config_matches = self._find_config_matches(rule.config_names) if rule.config_names else []
        file_matches = self._find_file_matches(rule.file_globs) if rule.file_globs else []

        detected = bool(dep_matches) or bool(import_matches) or bool(config_matches) or bool(file_matches)

        # Extract version from the first matching dependency
        version = ""
        if dep_matches:
            version = dep_matches[0].get('version', '') or ''

        # Confidence scoring
        score = 0.0
        if dep_matches:
            score += FRAMEWORK_CONFIDENCE_WEIGHTS.get('dependency', 0.5)
        if import_matches:
            score += FRAMEWORK_CONFIDENCE_WEIGHTS.get('import', 0.2)
        if config_matches:
            score += FRAMEWORK_CONFIDENCE_WEIGHTS.get('config_file', 0.2)
        if file_matches:
            score += FRAMEWORK_CONFIDENCE_WEIGHTS.get('file_glob', 0.1)

        confidence = 'high' if score >= 0.7 else 'medium' if score >= 0.4 else 'low'

        indicators = {}
        if dep_matches:
            indicators['dependencies'] = [
                f"{d.get('groupId', '')}:{d.get('artifactId', '')}" for d in dep_matches
            ]
        if import_matches:
            indicators['imports'] = import_matches[:30]
        if config_matches:
            indicators['config_files'] = config_matches
        if file_matches:
            indicators['files'] = file_matches[:20]

        return TagResult(
            tag=rule.tag,
            dimension=rule.dimension,
            category=rule.category,
            detected=detected,
            version=version,
            confidence=confidence,
            indicators=indicators,
        )

    # ── Special-case detections ───────────────────────────────────────────

    def _detect_java_se(self, detected_tags: Set[str]) -> TagResult:
        """Detect plain Java SE as a fallback when no higher-level platform is found."""
        higher_platforms = {"spring-boot", "java-ee", "android", "graalvm",
                           "micronaut", "quarkus", "vert-x", "dropwizard"}
        has_higher = bool(detected_tags & higher_platforms)
        detected = not has_higher
        return TagResult(
            tag="java-se",
            dimension="platform",
            category="platform",
            detected=detected,
            confidence="medium" if detected else "low",
            indicators={"reason": "fallback — no higher-level platform detected"} if detected else {},
        )

    def _detect_java_version(self) -> Optional[TagResult]:
        """Detect Java version from build config."""
        tag = _normalize_java_version(self.java_version_raw)
        if not tag:
            return None
        return TagResult(
            tag=tag,
            dimension="java-version",
            category="java-version",
            detected=True,
            version=self.java_version_raw,
            confidence="high",
            indicators={"raw_version": self.java_version_raw},
        )

    def _detect_junit4_dedup(self, results: List[TagResult]):
        """If both junit-4 and junit-5 were detected, disambiguate.

        JUnit 5 imports start with org.junit.jupiter, while JUnit 4 imports
        start with org.junit. but NOT org.junit.jupiter.  If we only have
        org.junit.jupiter imports, suppress the junit-4 result.
        """
        has_j5 = any(r.tag == "junit-5" and r.detected for r in results)
        if not has_j5:
            return
        # Check if there are genuine junit-4-only imports
        j4_only = [imp for imp in self.import_statements
                    if imp.startswith("org.junit.")
                    and not imp.startswith("org.junit.jupiter")]
        j4_only_deps = any(
            dep.get('artifactId', '').lower() == 'junit'
            and 'jupiter' not in dep.get('artifactId', '').lower()
            for dep in self.dependencies
        )
        if not j4_only and not j4_only_deps:
            for r in results:
                if r.tag == "junit-4":
                    r.detected = False

    def _infer_architecture(self, detected_tags: Set[str]) -> List[TagResult]:
        """Infer architecture tags from detected framework tags and project structure."""
        arch_tags: Set[str] = set()

        # Derive from framework implications
        for tag in detected_tags:
            for arch in _ARCH_IMPLICATIONS.get(tag, []):
                arch_tags.add(arch)

        # CLI detection heuristic: java-se with no web/desktop/mobile framework
        if "java-se" in detected_tags:
            web_or_ui = {"web-app", "web-api", "desktop"}
            if not arch_tags & web_or_ui:
                # Check for CLI library dependencies
                cli_deps = self._match_dependencies([
                    _dep_rule(group_contains="picocli"),
                    _dep_rule(artifact_contains="picocli"),
                    _dep_rule(artifact_contains="args4j"),
                    _dep_rule(artifact_contains="commons-cli"),
                    _dep_rule(artifact_contains="jcommander"),
                ])
                if cli_deps:
                    arch_tags.add("cli")

        # Library detection: jar packaging with no app indicators
        packaging = self._get_packaging()
        app_archs = {"web-app", "web-api", "batch", "messaging", "integration",
                     "workflow", "desktop", "cli", "streaming", "gateway"}
        if packaging == "jar" and not (arch_tags & app_archs):
            arch_tags.add("library")

        # Plugin detection
        if packaging == "maven-plugin":
            arch_tags.add("plugin")
        plugin_deps = self._match_dependencies([
            _dep_rule(artifact_contains="maven-plugin-api"),
            _dep_rule(artifact_contains="gradle-plugin"),
        ])
        if plugin_deps:
            arch_tags.add("plugin")

        # Gateway detection
        gateway_deps = self._match_dependencies([
            _dep_rule(artifact_contains="spring-cloud-gateway"),
            _dep_rule(artifact_contains="zuul"),
        ])
        if gateway_deps:
            arch_tags.add("gateway")

        # Monolith heuristic: war/ear packaging
        if packaging in ("war", "ear"):
            arch_tags.add("monolith")

        results = []
        for tag in sorted(arch_tags):
            results.append(TagResult(
                tag=tag,
                dimension="architecture",
                category="architecture",
                detected=True,
                confidence="medium",
                indicators={"inferred_from": "framework and project structure analysis"},
            ))
        return results

    # ── Public API ────────────────────────────────────────────────────────

    def detect_all_tags(self) -> Dict[str, List[TagResult]]:
        """
        Detect all tags across all four dimensions.

        Returns:
            Dictionary keyed by dimension name, each containing a list of
            TagResult objects for detected tags.
        """
        results: List[TagResult] = []

        # 1. Evaluate all declarative rules
        for rule in DETECTION_RULES:
            result = self._evaluate_rule(rule)
            results.append(result)

        # 2. JUnit 4/5 disambiguation
        self._detect_junit4_dedup(results)

        # 3. Collect detected tags so far
        detected_tags = {r.tag for r in results if r.detected}

        # 4. Java SE fallback
        java_se = self._detect_java_se(detected_tags)
        results.append(java_se)
        if java_se.detected:
            detected_tags.add("java-se")

        # 5. Java version
        jv = self._detect_java_version()
        if jv:
            results.append(jv)

        # 6. Architecture inference
        arch_results = self._infer_architecture(detected_tags)
        results.extend(arch_results)

        # Organize by dimension (detected only)
        by_dimension: Dict[str, List[TagResult]] = {
            "platform": [],
            "architecture": [],
            "java-version": [],
            "framework": [],
        }
        for r in results:
            if r.detected and r.dimension in by_dimension:
                by_dimension[r.dimension].append(r)

        return by_dimension

    def detect_all(self) -> Dict[str, Dict[str, Any]]:
        """
        Legacy API: detect all frameworks.

        Returns the same dict-of-dicts format as the original code for
        backward compatibility.  Internally delegates to detect_all_tags().
        """
        tag_results = self.detect_all_tags()
        frameworks: Dict[str, Dict[str, Any]] = {}
        for dim_results in tag_results.values():
            for tr in dim_results:
                frameworks[tr.tag] = {
                    'detected': tr.detected,
                    'version': tr.version,
                    'confidence': tr.confidence,
                    'dimension': tr.dimension,
                    'category': tr.category,
                    'indicators': tr.indicators,
                }
        return frameworks

    def get_tag_summary(self) -> Dict[str, List[str]]:
        """
        Return a compact summary: dimension -> list of detected tag strings.

        Example output::

            {
                "platform": ["spring-boot"],
                "architecture": ["web-api", "batch", "messaging"],
                "java-version": ["java-17"],
                "framework": ["spring-mvc", "kafka", "spring-batch", "junit-5", ...]
            }
        """
        by_dim = self.detect_all_tags()
        return {dim: [r.tag for r in results] for dim, results in by_dim.items()}


# ---------------------------------------------------------------------------
# Repository analysis entry point
# ---------------------------------------------------------------------------

def analyze_repository(repo_path: str, repo_info: Any,
                       html_output: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze a single repository.

    Args:
        repo_path: Path to the repository on disk.
        repo_info: Repository information object.
        html_output: If provided, write an HTML report to this file path.

    Returns:
        Analysis results dictionary with tags organized by dimension.
    """
    logger.info(f"Analyzing repository: {repo_info.repo_name}")

    results = {
        'repo_name': repo_info.repo_name,
        'repo_url': repo_info.repo_url,
        'language': repo_info.language,
        'instance_id': repo_info.instance_id,
        'analysis_timestamp': datetime.now().isoformat(),
    }

    try:
        # Build system
        build_system = detect_build_system(repo_path)
        results['build_system'] = build_system

        if build_system == 'Maven':
            pom_files = list(Path(repo_path).rglob("pom.xml"))
            if pom_files:
                maven = MavenAnalyzer(str(pom_files[0]))
                maven_data = maven.parse()
                results['java_version'] = maven.get_java_version()
                results['dependencies'] = [
                    {'groupId': d['groupId'], 'artifactId': d['artifactId'],
                     'version': d.get('version')}
                    for d in maven.get_dependencies()[:10]
                ]
        elif build_system == 'Gradle':
            gradle_files = list(Path(repo_path).rglob("build.gradle*"))
            if gradle_files:
                gradle = GradleAnalyzer(str(gradle_files[0]))
                gradle_data = gradle.parse()
                results['java_version'] = gradle.get_java_version()

        # Full tag detection
        detector = FrameworkDetector(repo_path)
        tag_summary = detector.get_tag_summary()
        results['tags'] = tag_summary

        # Detailed framework info (legacy format)
        all_tags = detector.detect_all()
        results['frameworks'] = {
            name: {
                'detected': data['detected'],
                'confidence': data.get('confidence', 'N/A'),
                'version': data.get('version', 'N/A'),
                'dimension': data.get('dimension', ''),
                'category': data.get('category', ''),
            }
            for name, data in all_tags.items()
        }

        # Pattern detection
        pattern_detector = PatternDetector(repo_path)
        patterns = pattern_detector.detect_all()
        results['patterns'] = {
            name: {
                'detected': data['detected'],
                'count': data.get('count', 0),
            }
            for name, data in patterns.items()
        }

        results['status'] = 'success'

    except Exception as e:
        logger.error(f"Error analyzing {repo_info.repo_name}: {e}")
        results['status'] = 'error'
        results['error'] = str(e)

    # Generate HTML report if requested
    if html_output:
        try:
            generate_html_report(results, output_path=html_output)
            results['html_report'] = html_output
        except Exception as e:
            logger.error(f"Failed to generate HTML report: {e}")

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    """Main function — supports ``--html <path>`` for HTML report output."""
    import argparse

    parser = argparse.ArgumentParser(description="Java Repository Analyzer")
    parser.add_argument("--repo-path", default=None, help="Path to the repository")
    parser.add_argument("--repo-name", default="Stirling-Tools/Stirling-PDF")
    parser.add_argument("--repo-url", default="https://github.com/Stirling-Tools/Stirling-PDF")
    parser.add_argument("--html", metavar="FILE", default=None,
                        help="Write an HTML report to FILE")
    args = parser.parse_args()

    repo_path = args.repo_path or (
        '/dccstor/unified-trans/mic/sweglue/Multi-SWE-Rebench/'
        'java_analysis/repos/nebius_swe-rebench-v2/Stirling-PDF'
    )

    repo_info = RepoInfo(
        repo_name=args.repo_name,
        repo_url=args.repo_url,
        language='Java',
        instance_id=5,
    )

    results = analyze_repository(repo_path, repo_info, html_output=args.html)

    # Pretty-print tag summary
    if 'tags' in results:
        print("\n=== TAG SUMMARY ===")
        for dim, tags in results['tags'].items():
            print(f"  {dim}: {', '.join(tags) if tags else '(none)'}")

    if args.html:
        print(f"\n=== HTML REPORT ===\n  Written to: {args.html}")
    else:
        print("\n=== FULL RESULTS ===")
        print(results)


if __name__ == "__main__":
    main()

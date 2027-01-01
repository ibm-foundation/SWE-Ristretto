"""
Build Analyzer - Maven and Gradle build file analysis

This module provides functionality to parse and analyze Maven (pom.xml) and
Gradle (build.gradle/build.gradle.kts) build files to extract dependencies,
plugins, Java versions, and other build configuration.
"""
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


def detect_build_system(repo_path: str) -> Optional[str]:
    """
    Detect the build system used in a repository
    
    Args:
        repo_path: Path to the repository
        
    Returns:
        "Maven", "Gradle", "Both", or None
    """
    repo = Path(repo_path)
    has_maven = (repo / "pom.xml").exists()
    has_gradle = (repo / "build.gradle").exists() or (repo / "build.gradle.kts").exists()
    
    if has_maven and has_gradle:
        return "Both"
    elif has_maven:
        return "Maven"
    elif has_gradle:
        return "Gradle"
    return None


class MavenAnalyzer:
    """Analyzer for Maven pom.xml files"""
    
    def __init__(self, pom_path: str):
        """
        Initialize Maven analyzer
        
        Args:
            pom_path: Path to pom.xml file
        """
        self.pom_path = Path(pom_path)
        if not self.pom_path.exists():
            raise FileNotFoundError(f"pom.xml not found: {pom_path}")
        
        self.tree = None
        self.root = None
        self.namespaces = {}
        self.properties = {}
        
    def parse(self) -> Dict[str, Any]:
        """
        Parse the pom.xml file
        
        Returns:
            Dictionary with parsed information
        """
        try:
            self.tree = ET.parse(self.pom_path)
            self.root = self.tree.getroot()
            
            # Extract namespace
            if self.root.tag.startswith('{'):
                self.namespaces = {'mvn': self.root.tag.split('}')[0].strip('{')}
            
            # Extract properties
            self.properties = self._extract_properties()
            
            return {
                'groupId': self._get_text('groupId'),
                'artifactId': self._get_text('artifactId'),
                'version': self._get_text('version'),
                'packaging': self._get_text('packaging', default='jar'),
                'properties': self.properties
            }
        except ET.ParseError as e:
            logger.error(f"Failed to parse pom.xml: {e}")
            raise
    
    def get_java_version(self) -> Optional[str]:
        """
        Extract Java version from pom.xml
        
        Returns:
            Java version string or None
        """
        if not self.properties:
            self.parse()
        
        # Check common property names
        version_keys = [
            'java.version',
            'maven.compiler.source',
            'maven.compiler.target',
            'maven.compiler.release'
        ]
        
        for key in version_keys:
            if key in self.properties:
                return self.properties[key]
        
        return None
    
    def get_dependencies(self) -> List[Dict[str, str]]:
        """
        Extract dependencies from pom.xml
        
        Returns:
            List of dependency dictionaries
        """
        if self.root is None:
            self.parse()
        
        dependencies = []
        deps_elem = self._find_element('dependencies')
        
        if deps_elem is not None:
            for dep in deps_elem.findall(self._tag('dependency')):
                dep_info = {
                    'groupId': self._get_child_text(dep, 'groupId'),
                    'artifactId': self._get_child_text(dep, 'artifactId'),
                    'version': self._get_child_text(dep, 'version'),
                    'scope': self._get_child_text(dep, 'scope', default='compile')
                }
                
                # Resolve property references in version
                if dep_info['version'] and '${' in dep_info['version']:
                    dep_info['version'] = self._resolve_property(dep_info['version'])
                
                dependencies.append(dep_info)
        
        return dependencies
    
    def get_plugins(self) -> List[Dict[str, str]]:
        """
        Extract Maven plugins from pom.xml
        
        Returns:
            List of plugin dictionaries
        """
        if self.root is None:
            self.parse()
        
        plugins = []
        build_elem = self._find_element('build')
        
        if build_elem is not None:
            plugins_elem = build_elem.find(self._tag('plugins'))
            if plugins_elem is not None:
                for plugin in plugins_elem.findall(self._tag('plugin')):
                    plugin_info = {
                        'groupId': self._get_child_text(plugin, 'groupId'),
                        'artifactId': self._get_child_text(plugin, 'artifactId'),
                        'version': self._get_child_text(plugin, 'version')
                    }
                    plugins.append(plugin_info)
        
        return plugins
    
    def detect_frameworks(self) -> Dict[str, Any]:
        """
        Detect frameworks based on dependencies
        
        Returns:
            Dictionary of detected frameworks
        """
        dependencies = self.get_dependencies()
        frameworks = {}
        
        for dep in dependencies:
            group_id = dep.get('groupId', '')
            artifact_id = dep.get('artifactId', '')
            version = dep.get('version', '')
            
            # Spring Boot
            if 'spring' in group_id.lower() and 'boot' in artifact_id.lower():
                if 'Spring Boot' not in frameworks:
                    frameworks['Spring Boot'] = {'version': version, 'artifacts': []}
                frameworks['Spring Boot']['artifacts'].append(artifact_id)
            
            # Hibernate
            elif 'hibernate' in group_id.lower():
                if 'Hibernate' not in frameworks:
                    frameworks['Hibernate'] = {'version': version, 'artifacts': []}
                frameworks['Hibernate']['artifacts'].append(artifact_id)
            
            # JUnit
            elif 'junit' in group_id.lower() or 'junit' in artifact_id.lower():
                junit_version = '5' if 'jupiter' in artifact_id.lower() else '4'
                if 'JUnit' not in frameworks:
                    frameworks['JUnit'] = {'version': version, 'major_version': junit_version}
        
        return frameworks
    
    # Helper methods
    
    def _extract_properties(self) -> Dict[str, str]:
        """Extract properties from pom.xml"""
        props = {}
        props_elem = self._find_element('properties')
        
        if props_elem is not None:
            for prop in props_elem:
                # Remove namespace from tag
                tag = prop.tag.split('}')[-1] if '}' in prop.tag else prop.tag
                props[tag] = prop.text or ''
        
        return props
    
    def _resolve_property(self, value: str) -> str:
        """Resolve property references like ${property.name}"""
        pattern = r'\$\{([^}]+)\}'
        matches = re.findall(pattern, value)
        
        for match in matches:
            if match in self.properties:
                value = value.replace(f'${{{match}}}', self.properties[match])
        
        return value
    
    def _tag(self, name: str) -> str:
        """Get tag with namespace"""
        if self.namespaces:
            return f"{{{self.namespaces['mvn']}}}{name}"
        return name
    
    def _find_element(self, name: str):
        """Find element by name"""
        if self.root is None:
            return None
        return self.root.find(self._tag(name))
    
    def _get_text(self, name: str, default: str = '') -> str:
        """Get text content of an element"""
        elem = self._find_element(name)
        return elem.text if elem is not None and elem.text else default
    
    def _get_child_text(self, parent, name: str, default: str = '') -> str:
        """Get text content of a child element"""
        child = parent.find(self._tag(name))
        return child.text if child is not None and child.text else default


class GradleAnalyzer:
    """Analyzer for Gradle build files"""
    
    def __init__(self, gradle_path: str):
        """
        Initialize Gradle analyzer
        
        Args:
            gradle_path: Path to build.gradle or build.gradle.kts file
        """
        self.gradle_path = Path(gradle_path)
        if not self.gradle_path.exists():
            raise FileNotFoundError(f"Gradle file not found: {gradle_path}")
        
        self.content = ""
        self.is_kotlin_dsl = self.gradle_path.name.endswith('.kts')
        
    def parse(self) -> Dict[str, Any]:
        """
        Parse the Gradle build file
        
        Returns:
            Dictionary with parsed information
        """
        try:
            with open(self.gradle_path, 'r', encoding='utf-8') as f:
                self.content = f.read()
            
            return {
                'group': self._extract_property('group'),
                'version': self._extract_property('version'),
                'is_kotlin_dsl': self.is_kotlin_dsl
            }
        except Exception as e:
            logger.error(f"Failed to parse Gradle file: {e}")
            raise
    
    def get_java_version(self) -> Optional[str]:
        """
        Extract Java version from Gradle file
        
        Returns:
            Java version string or None
        """
        if not self.content:
            self.parse()
        
        # Pattern for sourceCompatibility
        patterns = [
            r'sourceCompatibility\s*=\s*["\']?(\d+)["\']?',
            r'sourceCompatibility\s*=\s*JavaVersion\.VERSION_(\d+)',
            r'java\.sourceCompatibility\s*=\s*JavaVersion\.VERSION_(\d+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.content)
            if match:
                return match.group(1)
        
        return None
    
    def get_dependencies(self) -> List[Dict[str, str]]:
        """
        Extract dependencies from Gradle file
        
        Returns:
            List of dependency dictionaries
        """
        if not self.content:
            self.parse()
        
        dependencies = []
        
        # Patterns for different dependency declarations
        if self.is_kotlin_dsl:
            # Kotlin DSL: implementation("group:artifact:version")
            pattern = r'(implementation|testImplementation|compileOnly|runtimeOnly|annotationProcessor)\s*\(\s*"([^:]+):([^:]+):([^"]+)"\s*\)'
        else:
            # Groovy DSL: implementation 'group:artifact:version'
            pattern = r"(implementation|testImplementation|compileOnly|runtimeOnly|annotationProcessor)\s+['\"]([^:]+):([^:]+):([^'\"]+)['\"]"
        
        for match in re.finditer(pattern, self.content):
            configuration = match.group(1)
            group_id = match.group(2)
            artifact_id = match.group(3)
            version = match.group(4)
            
            dependencies.append({
                'name': f"{group_id}:{artifact_id}",
                'groupId': group_id,
                'artifactId': artifact_id,
                'version': version,
                'configuration': configuration
            })
        
        return dependencies
    
    def get_plugins(self) -> List[Dict[str, str]]:
        """
        Extract plugins from Gradle file
        
        Returns:
            List of plugin dictionaries
        """
        if not self.content:
            self.parse()
        
        plugins = []
        
        # Pattern for plugin declarations
        if self.is_kotlin_dsl:
            pattern = r'id\s*\(\s*"([^"]+)"\s*\)\s*version\s*"([^"]+)"'
        else:
            pattern = r"id\s+['\"]([^'\"]+)['\"]\s+version\s+['\"]([^'\"]+)['\"]"
        
        for match in re.finditer(pattern, self.content):
            plugins.append({
                'id': match.group(1),
                'version': match.group(2)
            })
        
        # Also check for plugins without version
        simple_pattern = r'id\s*\(\s*["\']([^"\']+)["\']\s*\)' if self.is_kotlin_dsl else r"id\s+['\"]([^'\"]+)['\"]"
        for match in re.finditer(simple_pattern, self.content):
            plugin_id = match.group(1)
            if not any(p['id'] == plugin_id for p in plugins):
                plugins.append({'id': plugin_id, 'version': None})
        
        return plugins
    
    def get_modules(self) -> List[str]:
        """
        Get submodules from settings.gradle
        
        Returns:
            List of module names
        """
        settings_path = self.gradle_path.parent / "settings.gradle"
        if not settings_path.exists():
            settings_path = self.gradle_path.parent / "settings.gradle.kts"
        
        if not settings_path.exists():
            return []
        
        modules = []
        try:
            with open(settings_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Pattern for include statements
            pattern = r"include\s*\(\s*['\"]([^'\"]+)['\"]\s*\)" if settings_path.name.endswith('.kts') else r"include\s+['\"]([^'\"]+)['\"]"
            
            for match in re.finditer(pattern, content):
                modules.append(match.group(1))
        except Exception as e:
            logger.warning(f"Failed to read settings.gradle: {e}")
        
        return modules
    
    def _extract_property(self, name: str) -> str:
        """Extract a property value from Gradle file"""
        if self.is_kotlin_dsl:
            pattern = f'{name}\\s*=\\s*"([^"]+)"'
        else:
            pattern = f"{name}\\s*=\\s*['\"]([^'\"]+)['\"]"
        
        match = re.search(pattern, self.content)
        return match.group(1) if match else ''


def classify_dependency(dep: Dict[str, str]) -> Dict[str, str]:
    """
    Classify a dependency by framework and category
    
    Args:
        dep: Dependency dictionary
        
    Returns:
        Classification dictionary
    """
    group_id = dep.get('groupId', '').lower()
    artifact_id = dep.get('artifactId', '').lower()
    
    classification = {
        'framework': 'Unknown',
        'category': 'other'
    }
    
    # Spring
    if 'spring' in group_id:
        classification['framework'] = 'Spring'
        if 'web' in artifact_id:
            classification['category'] = 'web'
        elif 'data' in artifact_id or 'jpa' in artifact_id:
            classification['category'] = 'persistence'
        elif 'security' in artifact_id:
            classification['category'] = 'security'
        elif 'test' in artifact_id:
            classification['category'] = 'testing'
    
    # Testing frameworks
    elif 'junit' in group_id or 'junit' in artifact_id:
        classification['framework'] = 'JUnit'
        classification['category'] = 'testing'
    elif 'mockito' in group_id or 'mockito' in artifact_id:
        classification['framework'] = 'Mockito'
        classification['category'] = 'testing'
    elif 'testcontainers' in group_id:
        classification['framework'] = 'TestContainers'
        classification['category'] = 'testing'
    
    # Persistence
    elif 'hibernate' in group_id:
        classification['framework'] = 'Hibernate'
        classification['category'] = 'persistence'
    elif 'mybatis' in group_id:
        classification['framework'] = 'MyBatis'
        classification['category'] = 'persistence'
    
    return classification



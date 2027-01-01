"""
Pattern Detector - Detect Java design patterns and coding patterns

This module provides functionality to detect design patterns, dependency injection,
AOP, reactive programming, and other coding patterns in Java projects.
"""
import re
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from collections import Counter

from .config import PATTERN_MIN_CONFIDENCE

logger = logging.getLogger(__name__)


def validate_singleton(indicators: Dict[str, bool]) -> bool:
    """Validate singleton pattern indicators"""
    required = ['private_constructor', 'static_instance', 'getInstance_method']
    return all(indicators.get(key, False) for key in required)


def validate_factory(indicators: Dict[str, bool]) -> bool:
    """Validate factory pattern indicators"""
    required = ['create_method', 'returns_interface']
    return all(indicators.get(key, False) for key in required)


def calculate_pattern_complexity(patterns: Dict[str, int]) -> float:
    """
    Calculate pattern complexity score
    
    Args:
        patterns: Dictionary of pattern names to counts
        
    Returns:
        Complexity score
    """
    # Weight different patterns
    weights = {
        'singleton_pattern': 1.0,
        'factory_pattern': 1.5,
        'builder_pattern': 1.5,
        'observer_pattern': 2.0,
        'dependency_injection': 2.5
    }
    
    score = 0.0
    for pattern, count in patterns.items():
        weight = weights.get(pattern, 1.0)
        score += count * weight
    
    return score


class PatternDetector:
    """
    Detector for Java design patterns and coding patterns
    """
    
    def __init__(self, repo_or_analyzer, min_confidence: float = PATTERN_MIN_CONFIDENCE):
        """
        Initialize pattern detector
        
        Args:
            repo_or_analyzer: Repository path or CodeLLMAnalyzer instance
            min_confidence: Minimum confidence threshold
        """
        if isinstance(repo_or_analyzer, str):
            self.repo_path = Path(repo_or_analyzer)
            self.repo = None
        else:
            self.repo = repo_or_analyzer
            self.repo_path = Path(repo_or_analyzer.repo_path) if hasattr(repo_or_analyzer, 'repo_path') else None
        
        self.min_confidence = min_confidence
        self.java_files = []
        self._load_java_files()
    
    def _load_java_files(self):
        """Load Java files from repository"""
        if self.repo_path and self.repo_path.exists():
            self.java_files = list(self.repo_path.rglob("*.java"))
        elif self.repo:
            # Get from CodeLLMAnalyzer
            file_list = self.repo.find_java_files()
            if self.repo_path:
                self.java_files = [self.repo_path / f for f in file_list]
    
    def detect_all(self) -> Dict[str, Any]:
        """
        Detect all patterns
        
        Returns:
            Dictionary of detected patterns
        """
        patterns = {}
        
        # Dependency Injection
        di = self.detect_dependency_injection()
        if di['detected']:
            patterns['dependency_injection'] = di
        
        # Creational patterns
        singleton = self.detect_singleton()
        if singleton['detected']:
            patterns['singleton_pattern'] = singleton
        
        factory = self.detect_factory()
        if factory['detected']:
            patterns['factory_pattern'] = factory
        
        builder = self.detect_builder()
        if builder['detected']:
            patterns['builder_pattern'] = builder
        
        # Reactive programming
        reactive = self.detect_reactive_programming()
        if reactive['detected']:
            patterns['reactive_programming'] = reactive
        
        # AOP
        aop = self.detect_aop()
        if aop['detected']:
            patterns['aop'] = aop
        
        return patterns
    
    def detect_dependency_injection(self) -> Dict[str, Any]:
        """Detect dependency injection patterns"""
        types = []
        annotation_count = 0
        examples = []
        
        # Search for DI annotations
        di_annotations = ['@Autowired', '@Inject', '@Resource']
        
        for java_file in self.java_files[:100]:  # Limit for performance
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Check for field injection
                for annotation in di_annotations:
                    if annotation in content:
                        annotation_count += 1
                        if 'field_injection' not in types:
                            types.append('field_injection')
                
                # Check for constructor injection
                if re.search(r'public\s+\w+\s*\([^)]*\w+\s+\w+[^)]*\)\s*{', content):
                    if 'constructor_injection' not in types:
                        types.append('constructor_injection')
                
                # Check for setter injection
                if re.search(r'@Autowired\s+public\s+void\s+set\w+', content):
                    if 'setter_injection' not in types:
                        types.append('setter_injection')
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': len(types) > 0,
            'types': types,
            'annotation_count': annotation_count
        }
    
    def detect_singleton(self) -> Dict[str, Any]:
        """Detect Singleton pattern"""
        count = 0
        examples = []
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Look for singleton indicators
                has_private_constructor = bool(re.search(r'private\s+\w+\s*\(', content))
                has_static_instance = bool(re.search(r'private\s+static\s+\w+\s+instance', content))
                has_get_instance = bool(re.search(r'public\s+static\s+\w+\s+getInstance', content))
                
                if has_private_constructor and has_static_instance and has_get_instance:
                    count += 1
                    examples.append(str(java_file.name))
                    
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count,
            'examples': examples[:5]
        }
    
    def detect_factory(self) -> Dict[str, Any]:
        """Detect Factory pattern"""
        types = []
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Look for factory methods
                if re.search(r'(create|build|make)\w*\s*\([^)]*\)\s*{', content, re.IGNORECASE):
                    if 'Factory' in java_file.name or 'factory' in content.lower():
                        count += 1
                        if 'factory_pattern' not in types:
                            types.append('factory_pattern')
                            
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': len(types) > 0,
            'types': types,
            'count': count
        }
    
    def detect_builder(self) -> Dict[str, Any]:
        """Detect Builder pattern"""
        lombok_builders = 0
        manual_builders = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Lombok @Builder
                if '@Builder' in content:
                    lombok_builders += 1
                
                # Manual builder pattern
                if 'Builder' in java_file.name or re.search(r'class\s+\w*Builder', content):
                    if re.search(r'public\s+\w+\s+build\s*\(', content):
                        manual_builders += 1
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': (lombok_builders + manual_builders) > 0,
            'lombok_builders': lombok_builders,
            'manual_builders': manual_builders
        }
    
    def detect_prototype(self) -> Dict[str, Any]:
        """Detect Prototype pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Look for clone method and Cloneable
                if 'implements Cloneable' in content and 'clone()' in content:
                    count += 1
                    
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_adapter(self) -> Dict[str, Any]:
        """Detect Adapter pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                if 'Adapter' in java_file.name:
                    count += 1
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_decorator(self) -> Dict[str, Any]:
        """Detect Decorator pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                if 'Decorator' in java_file.name or 'Wrapper' in java_file.name:
                    count += 1
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_proxy(self) -> Dict[str, Any]:
        """Detect Proxy pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                if 'Proxy' in java_file.name:
                    count += 1
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_observer(self) -> Dict[str, Any]:
        """Detect Observer pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Look for observer/listener patterns
                if re.search(r'(Observer|Listener)', content):
                    if re.search(r'(notify|update|fire)', content, re.IGNORECASE):
                        count += 1
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_strategy(self) -> Dict[str, Any]:
        """Detect Strategy pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                if 'Strategy' in java_file.name:
                    count += 1
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_template_method(self) -> Dict[str, Any]:
        """Detect Template Method pattern"""
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Look for abstract class with template method
                if 'abstract class' in content:
                    if re.search(r'protected\s+(abstract|void)\s+\w+', content):
                        count += 1
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': count > 0,
            'count': count
        }
    
    def detect_reactive_programming(self) -> Dict[str, Any]:
        """Detect reactive programming patterns"""
        libraries = []
        count = 0
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Project Reactor
                if 'Mono' in content or 'Flux' in content:
                    if 'Project Reactor' not in libraries:
                        libraries.append('Project Reactor')
                    count += 1
                
                # RxJava
                if 'Observable' in content or 'Single' in content:
                    if 'import io.reactivex' in content or 'import rx.' in content:
                        if 'RxJava' not in libraries:
                            libraries.append('RxJava')
                        count += 1
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': len(libraries) > 0,
            'libraries': libraries,
            'file_count': count
        }
    
    def detect_aop(self) -> Dict[str, Any]:
        """Detect Aspect-Oriented Programming"""
        aspect_count = 0
        annotations = []
        libraries = []
        
        for java_file in self.java_files[:100]:
            try:
                content = java_file.read_text(encoding='utf-8', errors='ignore')
                
                # Spring AOP
                if '@Aspect' in content:
                    aspect_count += 1
                    if 'Spring AOP' not in libraries:
                        libraries.append('Spring AOP')
                    
                    for ann in ['@Before', '@After', '@Around', '@AfterReturning', '@AfterThrowing']:
                        if ann in content and ann not in annotations:
                            annotations.append(ann)
                
                # AspectJ
                if java_file.suffix == '.aj':
                    if 'AspectJ' not in libraries:
                        libraries.append('AspectJ')
                        
            except Exception as e:
                logger.debug(f"Error reading {java_file}: {e}")
        
        return {
            'detected': aspect_count > 0 or len(libraries) > 0,
            'aspect_count': aspect_count,
            'annotations': annotations,
            'libraries': libraries
        }
    
    def get_pattern_statistics(self) -> Dict[str, Any]:
        """Get statistics about detected patterns"""
        all_patterns = self.detect_all()
        
        pattern_counts = {}
        for pattern_name, pattern_data in all_patterns.items():
            if isinstance(pattern_data, dict) and 'count' in pattern_data:
                pattern_counts[pattern_name] = pattern_data['count']
            else:
                pattern_counts[pattern_name] = 1
        
        return {
            'total_patterns': len(all_patterns),
            'unique_patterns': len(set(all_patterns.keys())),
            'pattern_counts': pattern_counts,
            'complexity_score': calculate_pattern_complexity(pattern_counts)
        }
    
    def get_pattern_distribution(self) -> Dict[str, Dict[str, Any]]:
        """Get pattern distribution across files"""
        all_patterns = self.detect_all()
        
        distribution = {}
        for pattern_name, pattern_data in all_patterns.items():
            count = pattern_data.get('count', 1) if isinstance(pattern_data, dict) else 1
            distribution[pattern_name] = {
                'count': count,
                'percentage': 0.0  # Would calculate based on total files
            }
        
        return distribution



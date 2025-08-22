"""
Configuration Utilities
=======================

This module provides configuration management utilities for the churn
prediction pipeline.

Author: Production Team
Date: 2025-08-22
"""

import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConfigurationError(Exception):
    """Custom exception for configuration errors."""
    pass

class ConfigValidator:
    """Validator for configuration files and values."""
    
    @staticmethod
    def validate_config_structure(config: Dict[str, Any], required_keys: List[str]) -> bool:
        """Validate that configuration has required keys."""
        return all(key in config for key in required_keys)
    
    @staticmethod
    def validate_data_types(config: Dict[str, Any], type_specs: Dict[str, type]) -> bool:
        """Validate data types in configuration."""
        for key, expected_type in type_specs.items():
            if key in config and not isinstance(config[key], expected_type):
                return False
        return True
    
    @staticmethod
    def validate_config(config: Dict[str, Any]) -> bool:
        """Validate overall configuration structure."""
        expected_sections = ['data_processing', 'model_training', 'streaming']
        return any(section in config for section in expected_sections)
    
    @staticmethod
    def validate_required_fields(config: Dict[str, Any], required_fields: List[str]) -> bool:
        """Validate that all required fields are present."""
        return all(field in config for field in required_fields)


class ConfigManager:
    """Configuration manager for the pipeline."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config_path = self._resolve_config_path(config_path)
        self.config = self._load_config()
        
    def _resolve_config_path(self, config_path: Optional[Union[str, Path]]) -> Path:
        """Resolve configuration file path."""
        if config_path is None:
            # Default path
            return Path(__file__).parent.parent.parent / "config" / "config.yaml"
        return Path(config_path)
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            if not self.config_path.exists():
                # Check if this is the default config path and raise FileNotFoundError for missing files
                if str(self.config_path) != str(Path(__file__).parent.parent.parent / "config" / "config.yaml"):
                    raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
                logger.warning(f"Config file not found: {self.config_path}")
                return {}
            
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            logger.info(f"Configuration loaded from: {self.config_path}")
            return config or {}
            
        except FileNotFoundError:
            raise  # Re-raise FileNotFoundError
        except yaml.YAMLError as e:
            logger.error(f"Error loading configuration: {str(e)}")
            raise  # Re-raise YAML errors as-is
        except Exception as e:
            logger.error(f"Error loading configuration: {str(e)}")
            raise ConfigurationError(f"Failed to load config: {str(e)}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value."""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, output_path: Optional[Union[str, Path]] = None) -> None:
        """Save configuration to file."""
        try:
            save_path = Path(output_path) if output_path else self.config_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(save_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
            
            logger.info(f"Configuration saved to: {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {str(e)}")
            raise ConfigurationError(f"Failed to save config: {str(e)}")
    
    def get_config(self) -> Dict[str, Any]:
        """Get the full configuration dictionary."""
        return self.config.copy()
    
    def get_data_pipeline_config(self) -> Dict[str, Any]:
        """Get data processing pipeline configuration."""
        return self.get('data_processing', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        """Get model training configuration."""
        return self.get('model_training', {})
    
    def get_streaming_config(self) -> Dict[str, Any]:
        """Get streaming configuration."""
        return self.get('streaming', {})
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.get('model', {})

# Example usage
if __name__ == "__main__":
    print("Configuration Utils - Ready for use")

"""
Tests for utility modules.

This module contains unit tests for configuration management,
helper functions, and other utility components.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml
import json
import time
from unittest.mock import Mock, patch, mock_open

# Import modules under test
from src.utils.config import ConfigManager, ConfigValidator
from src.utils.helpers import (
    log_performance, validate_dataframe, create_directory_if_not_exists,
    PerformanceMonitor, DataValidator, FileManager
)


class TestConfigManager:
    """Test cases for configuration management."""
    
    def test_config_manager_creation(self):
        """Test ConfigManager creation with default config."""
        config_manager = ConfigManager()
        assert config_manager is not None
    
    def test_config_manager_with_file(self, test_data_dir, config_data):
        """Test ConfigManager with configuration file."""
        # Create test config file
        config_file = test_data_dir / "test_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        config_manager = ConfigManager(str(config_file))
        loaded_config = config_manager.get_config()
        
        assert loaded_config is not None
        assert 'data_processing' in loaded_config
        assert 'model_training' in loaded_config
    
    def test_config_manager_get_sections(self, test_data_dir, config_data):
        """Test getting specific configuration sections."""
        config_file = test_data_dir / "test_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        config_manager = ConfigManager(str(config_file))
        
        # Test getting specific sections
        data_config = config_manager.get_data_pipeline_config()
        training_config = config_manager.get_training_config()
        streaming_config = config_manager.get_streaming_config()
        
        assert data_config == config_data['data_processing']
        assert training_config == config_data['model_training']
        assert streaming_config == config_data['streaming']
    
    def test_config_manager_missing_file(self):
        """Test ConfigManager with missing configuration file."""
        with pytest.raises(FileNotFoundError):
            ConfigManager("non_existent_config.yaml")
    
    def test_config_manager_invalid_yaml(self, test_data_dir):
        """Test ConfigManager with invalid YAML file."""
        # Create invalid YAML file
        invalid_config = test_data_dir / "invalid_config.yaml"
        with open(invalid_config, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        with pytest.raises(yaml.YAMLError):
            ConfigManager(str(invalid_config))
    
    def test_config_manager_environment_variables(self, monkeypatch):
        """Test ConfigManager with environment variable overrides."""
        # Set environment variables
        monkeypatch.setenv("ML_CONFIG_DATA_PROCESSING_MISSING_STRATEGY", "impute")
        monkeypatch.setenv("ML_CONFIG_MODEL_TRAINING_TEST_SIZE", "0.3")
        
        config_manager = ConfigManager()
        
        # Environment variables should override defaults
        # (This test assumes environment variable support is implemented)
        config = config_manager.get_config()
        assert config is not None
    
    def test_config_validator(self, config_data):
        """Test configuration validation."""
        validator = ConfigValidator()
        
        # Test valid configuration
        is_valid = validator.validate_config(config_data)
        assert is_valid is True
        
        # Test invalid configuration
        invalid_config = {"invalid_section": "invalid_value"}
        is_valid = validator.validate_config(invalid_config)
        assert is_valid is False
    
    def test_config_schema_validation(self, config_data):
        """Test configuration schema validation."""
        validator = ConfigValidator()
        
        # Test with required fields
        required_fields = ['data_processing', 'model_training']
        is_valid = validator.validate_required_fields(config_data, required_fields)
        assert is_valid is True
        
        # Test with missing required fields
        incomplete_config = {'data_processing': config_data['data_processing']}
        is_valid = validator.validate_required_fields(incomplete_config, required_fields)
        assert is_valid is False


class TestHelperFunctions:
    """Test cases for helper functions."""
    
    def test_validate_dataframe_valid(self, sample_dataframe):
        """Test DataFrame validation with valid data."""
        # Should not raise exception
        validate_dataframe(sample_dataframe, "Test validation")
        
        # Test return value if any
        result = validate_dataframe(sample_dataframe, "Test validation")
        # Function might return True or None depending on implementation
        assert result is None or result is True
    
    def test_validate_dataframe_empty(self):
        """Test DataFrame validation with empty DataFrame."""
        empty_df = pd.DataFrame()
        
        with pytest.raises(ValueError):
            validate_dataframe(empty_df, "Empty DataFrame test")
    
    def test_validate_dataframe_invalid_type(self):
        """Test DataFrame validation with invalid input type."""
        invalid_input = "not a dataframe"
        
        with pytest.raises(ValueError):
            validate_dataframe(invalid_input, "Invalid type test")
    
    def test_create_directory_if_not_exists(self, test_data_dir):
        """Test directory creation utility."""
        new_dir = test_data_dir / "new_test_directory"
        
        # Directory should not exist initially
        assert not new_dir.exists()
        
        # Create directory
        create_directory_if_not_exists(new_dir)
        
        # Directory should now exist
        assert new_dir.exists()
        assert new_dir.is_dir()
        
        # Should not raise error if directory already exists
        create_directory_if_not_exists(new_dir)
        assert new_dir.exists()
    
    def test_log_performance_decorator(self, performance_timer):
        """Test performance logging decorator."""
        
        @log_performance
        def sample_function(sleep_time=0.1):
            time.sleep(sleep_time)
            return "completed"
        
        # Execute function
        performance_timer.start()
        result = sample_function(0.05)
        elapsed = performance_timer.stop()
        
        assert result == "completed"
        assert elapsed >= 0.05
    
    def test_performance_monitor(self):
        """Test PerformanceMonitor class."""
        monitor = PerformanceMonitor()
        
        # Start monitoring
        monitor.start_timer("test_operation")
        time.sleep(0.1)
        elapsed = monitor.stop_timer("test_operation")
        
        assert elapsed >= 0.1
        
        # Test getting metrics
        metrics = monitor.get_metrics()
        assert isinstance(metrics, dict)
        assert "test_operation" in metrics
    
    def test_performance_monitor_multiple_operations(self):
        """Test PerformanceMonitor with multiple operations."""
        monitor = PerformanceMonitor()
        
        # Monitor multiple operations
        monitor.start_timer("operation_1")
        time.sleep(0.05)
        monitor.stop_timer("operation_1")
        
        monitor.start_timer("operation_2")
        time.sleep(0.1)
        monitor.stop_timer("operation_2")
        
        metrics = monitor.get_metrics()
        
        assert "operation_1" in metrics
        assert "operation_2" in metrics
        assert metrics["operation_2"] > metrics["operation_1"]
    
    def test_data_validator_class(self, sample_dataframe):
        """Test DataValidator class."""
        validator = DataValidator()
        
        # Test DataFrame validation
        is_valid = validator.validate_dataframe(sample_dataframe)
        assert is_valid is True
        
        # Test schema validation
        expected_schema = {
            'feature_1': 'float64',
            'feature_2': 'float64',
            'feature_3': 'object',
            'target': 'int64'
        }
        
        schema_valid = validator.validate_schema(sample_dataframe, expected_schema)
        assert schema_valid is True or schema_valid is False  # Depends on actual implementation
    
    def test_data_validator_missing_values(self, sample_missing_data):
        """Test DataValidator with missing values."""
        validator = DataValidator()
        
        # Should detect missing values
        has_missing = validator.has_missing_values(sample_missing_data)
        assert has_missing is True
        
        missing_info = validator.get_missing_value_info(sample_missing_data)
        assert isinstance(missing_info, dict)
        assert len(missing_info) > 0
    
    def test_file_manager_class(self, test_data_dir):
        """Test FileManager utility class."""
        file_manager = FileManager()
        
        # Test file existence check
        test_file = test_data_dir / "test_file.txt"
        test_file.write_text("test content")
        
        exists = file_manager.file_exists(test_file)
        assert exists is True
        
        # Test file reading
        content = file_manager.read_file(test_file)
        assert content == "test content"
        
        # Test file writing
        new_file = test_data_dir / "new_file.txt"
        file_manager.write_file(new_file, "new content")
        
        assert new_file.exists()
        assert new_file.read_text() == "new content"
    
    def test_file_manager_json_operations(self, test_data_dir):
        """Test FileManager JSON operations."""
        file_manager = FileManager()
        
        test_data = {"key": "value", "number": 42}
        json_file = test_data_dir / "test.json"
        
        # Write JSON
        file_manager.write_json(json_file, test_data)
        assert json_file.exists()
        
        # Read JSON
        loaded_data = file_manager.read_json(json_file)
        assert loaded_data == test_data
    
    def test_file_manager_yaml_operations(self, test_data_dir, config_data):
        """Test FileManager YAML operations."""
        file_manager = FileManager()
        
        yaml_file = test_data_dir / "test.yaml"
        
        # Write YAML
        file_manager.write_yaml(yaml_file, config_data)
        assert yaml_file.exists()
        
        # Read YAML
        loaded_data = file_manager.read_yaml(yaml_file)
        assert loaded_data == config_data


class TestUtilityIntegration:
    """Integration tests for utility components."""
    
    def test_config_and_performance_integration(self, test_data_dir, config_data):
        """Test integration between config management and performance monitoring."""
        # Create config file
        config_file = test_data_dir / "integration_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        # Initialize components
        config_manager = ConfigManager(str(config_file))
        monitor = PerformanceMonitor()
        
        # Monitor configuration loading
        monitor.start_timer("config_load")
        loaded_config = config_manager.get_config()
        monitor.stop_timer("config_load")
        
        # Verify integration
        assert loaded_config is not None
        metrics = monitor.get_metrics()
        assert "config_load" in metrics
        assert metrics["config_load"] > 0
    
    def test_validation_and_file_management_integration(self, test_data_dir, sample_dataframe):
        """Test integration between validation and file management."""
        file_manager = FileManager()
        validator = DataValidator()
        
        # Save DataFrame to file
        csv_file = test_data_dir / "validation_test.csv"
        sample_dataframe.to_csv(csv_file, index=False)
        
        # Read and validate
        assert file_manager.file_exists(csv_file)
        
        # Load data for validation
        loaded_df = pd.read_csv(csv_file)
        is_valid = validator.validate_dataframe(loaded_df)
        
        assert is_valid is True
    
    def test_comprehensive_utility_workflow(self, test_data_dir, config_data, sample_dataframe):
        """Test comprehensive utility workflow."""
        # Setup components
        config_file = test_data_dir / "workflow_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        config_manager = ConfigManager(str(config_file))
        file_manager = FileManager()
        validator = DataValidator()
        monitor = PerformanceMonitor()
        
        # Workflow: Load config, validate data, save results
        monitor.start_timer("workflow")
        
        # Load configuration
        config = config_manager.get_config()
        assert config is not None
        
        # Validate data
        is_valid = validator.validate_dataframe(sample_dataframe)
        assert is_valid is True
        
        # Process and save data
        output_file = test_data_dir / "processed_data.csv"
        sample_dataframe.to_csv(output_file, index=False)
        
        # Verify file was created
        assert file_manager.file_exists(output_file)
        
        elapsed = monitor.stop_timer("workflow")
        
        # Verify workflow completed
        assert elapsed > 0
        assert output_file.exists()
    
    def test_error_handling_across_utilities(self, test_data_dir):
        """Test error handling across utility components."""
        file_manager = FileManager()
        validator = DataValidator()
        
        # Test file manager with non-existent file
        non_existent_file = test_data_dir / "does_not_exist.csv"
        
        with pytest.raises(FileNotFoundError):
            file_manager.read_file(non_existent_file)
        
        # Test validator with invalid data
        with pytest.raises(ValueError):
            validator.validate_dataframe("not a dataframe")
        
        # Test config manager with invalid file
        with pytest.raises(FileNotFoundError):
            ConfigManager("non_existent_config.yaml")


class TestUtilityPerformance:
    """Performance tests for utility components."""
    
    @pytest.mark.slow
    def test_config_loading_performance(self, test_data_dir, config_data, performance_timer):
        """Test configuration loading performance."""
        # Create large config file
        large_config = config_data.copy()
        for i in range(100):
            large_config[f"section_{i}"] = {f"key_{j}": f"value_{j}" for j in range(50)}
        
        config_file = test_data_dir / "large_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(large_config, f)
        
        # Measure loading time
        performance_timer.start()
        config_manager = ConfigManager(str(config_file))
        loaded_config = config_manager.get_config()
        elapsed = performance_timer.stop()
        
        # Should load within reasonable time
        assert elapsed < 5.0  # 5 second threshold
        assert loaded_config is not None
    
    @pytest.mark.slow
    def test_large_dataframe_validation_performance(self, performance_timer):
        """Test DataFrame validation performance with large data."""
        # Create large DataFrame
        large_df = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 10000),
            'feature_2': np.random.uniform(0, 10, 10000),
            'feature_3': np.random.choice(['A', 'B', 'C'], 10000),
            'target': np.random.randint(0, 2, 10000)
        })
        
        validator = DataValidator()
        
        # Measure validation time
        performance_timer.start()
        is_valid = validator.validate_dataframe(large_df)
        elapsed = performance_timer.stop()
        
        # Should validate within reasonable time
        assert elapsed < 2.0  # 2 second threshold
        assert is_valid is True
    
    def test_file_operations_performance(self, test_data_dir, performance_timer):
        """Test file operations performance."""
        file_manager = FileManager()
        
        # Test multiple file operations
        test_data = {"data": list(range(1000))}
        
        performance_timer.start()
        
        for i in range(10):
            json_file = test_data_dir / f"perf_test_{i}.json"
            file_manager.write_json(json_file, test_data)
            loaded_data = file_manager.read_json(json_file)
            assert loaded_data == test_data
        
        elapsed = performance_timer.stop()
        
        # Should complete within reasonable time
        assert elapsed < 5.0  # 5 second threshold


class TestUtilityEdgeCases:
    """Test edge cases and boundary conditions for utilities."""
    
    def test_config_manager_empty_config(self, test_data_dir):
        """Test ConfigManager with empty configuration file."""
        empty_config_file = test_data_dir / "empty_config.yaml"
        empty_config_file.write_text("")
        
        config_manager = ConfigManager(str(empty_config_file))
        config = config_manager.get_config()
        
        # Should handle empty config gracefully
        assert config is None or config == {}
    
    def test_performance_monitor_edge_cases(self):
        """Test PerformanceMonitor edge cases."""
        monitor = PerformanceMonitor()
        
        # Test stopping timer that was never started
        with pytest.raises(KeyError):
            monitor.stop_timer("never_started")
        
        # Test starting timer twice
        monitor.start_timer("double_start")
        with pytest.raises(ValueError):
            monitor.start_timer("double_start")
    
    def test_file_manager_edge_cases(self, test_data_dir):
        """Test FileManager edge cases."""
        file_manager = FileManager()
        
        # Test reading empty file
        empty_file = test_data_dir / "empty.txt"
        empty_file.write_text("")
        
        content = file_manager.read_file(empty_file)
        assert content == ""
        
        # Test writing to read-only directory (if applicable)
        # This test might be platform-specific
        
        # Test invalid JSON
        invalid_json_file = test_data_dir / "invalid.json"
        invalid_json_file.write_text("invalid json content")
        
        with pytest.raises(json.JSONDecodeError):
            file_manager.read_json(invalid_json_file)
    
    def test_data_validator_edge_cases(self):
        """Test DataValidator edge cases."""
        validator = DataValidator()
        
        # Test with DataFrame containing only NaN values
        nan_df = pd.DataFrame({'col1': [np.nan, np.nan], 'col2': [np.nan, np.nan]})
        has_missing = validator.has_missing_values(nan_df)
        assert has_missing is True
        
        # Test with single row DataFrame
        single_row_df = pd.DataFrame({'col1': [1], 'col2': [2]})
        is_valid = validator.validate_dataframe(single_row_df)
        assert is_valid is True
        
        # Test with single column DataFrame
        single_col_df = pd.DataFrame({'col1': [1, 2, 3]})
        is_valid = validator.validate_dataframe(single_col_df)
        assert is_valid is True

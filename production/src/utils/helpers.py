"""
Helper Utilities
================

This module provides general helper utilities for the churn prediction pipeline.

Author: Production Team
Date: 2025-08-22
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Callable
import json
import pickle
import joblib
import yaml
from datetime import datetime
import time
import functools

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HelperError(Exception):
    """Custom exception for helper utility errors."""
    pass


def log_performance(func: Callable) -> Callable:
    """Decorator to log function performance."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"{func.__name__} executed in {execution_time:.4f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {execution_time:.4f} seconds: {str(e)}")
            raise
    return wrapper


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, operation_name: str = "Operation"):
        self.operation_name = operation_name
        self.start_time = None
        self.duration = None
    
    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"Starting {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.duration = time.time() - self.start_time
        if exc_type is None:
            logger.info(f"{self.operation_name} completed in {self.duration:.4f} seconds")
        else:
            logger.error(f"{self.operation_name} failed after {self.duration:.4f} seconds")
        return False


def create_directory_if_not_exists(directory: Union[str, Path]) -> Path:
    """Create directory if it doesn't exist."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    logger.info(f"Directory ensured: {directory}")
    return directory


class PerformanceMonitor:
    """Monitor and track performance metrics."""
    
    def __init__(self):
        self.metrics = {}
        self.start_times = {}
    
    def start_timer(self, operation_name: str) -> None:
        """Start timing an operation."""
        if operation_name in self.start_times:
            raise ValueError(f"Timer already started for operation: {operation_name}")
        self.start_times[operation_name] = time.time()
    
    def end_timer(self, operation_name: str) -> float:
        """End timing and record duration."""
        if operation_name not in self.start_times:
            raise KeyError(f"Timer not started for operation: {operation_name}")
        
        duration = time.time() - self.start_times[operation_name]
        self.metrics[operation_name] = duration
        del self.start_times[operation_name]
        return duration
    
    def stop_timer(self, operation_name: str) -> float:
        """Alias for end_timer for backward compatibility."""
        return self.end_timer(operation_name)
    
    def get_metrics(self) -> Dict[str, float]:
        """Get all recorded metrics."""
        return self.metrics.copy()
    
    def record_metric(self, metric_name: str, value: Any) -> None:
        """Record a custom metric."""
        self.metrics[metric_name] = value
        logger.debug(f"Recorded metric {metric_name}: {value}")


class DataValidator:
    """Validate data integrity and structure."""
    
    @staticmethod
    def validate_schema(df: pd.DataFrame, expected_schema: Dict[str, str]) -> bool:
        """Validate DataFrame schema."""
        try:
            for column, expected_type in expected_schema.items():
                if column not in df.columns:
                    logger.error(f"Missing column: {column}")
                    return False
                
                if expected_type == 'numeric':
                    if not pd.api.types.is_numeric_dtype(df[column]):
                        logger.error(f"Column {column} is not numeric")
                        return False
                elif expected_type == 'categorical':
                    if not pd.api.types.is_object_dtype(df[column]):
                        logger.error(f"Column {column} is not categorical")
                        return False
            
            return True
            
        except Exception as e:
            logger.error(f"Schema validation error: {str(e)}")
            return False
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> bool:
        """Validate DataFrame basic structure."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        if df.empty:
            raise ValueError("DataFrame cannot be empty")
        return True
    
    @staticmethod
    def check_missing_values(df: pd.DataFrame, threshold: float = 0.5) -> Dict[str, float]:
        """Check for missing values above threshold."""
        missing_ratios = df.isnull().sum() / len(df)
        return {col: ratio for col, ratio in missing_ratios.items() if ratio > threshold}
    
    @staticmethod
    def has_missing_values(df: pd.DataFrame) -> bool:
        """Check if DataFrame has any missing values."""
        return bool(df.isnull().any().any())
    
    @staticmethod
    def get_missing_value_info(df: pd.DataFrame) -> Dict[str, Any]:
        """Get detailed missing value information."""
        missing_counts = df.isnull().sum()
        total_rows = len(df)
        
        return {
            'missing_counts': missing_counts.to_dict(),
            'missing_ratios': (missing_counts / total_rows).to_dict(),
            'total_missing': int(missing_counts.sum()),
            'columns_with_missing': missing_counts[missing_counts > 0].index.tolist()
        }


class FileManager:
    """Manage file operations."""
    
    @staticmethod
    def backup_file(file_path: Union[str, Path], backup_dir: Optional[Union[str, Path]] = None) -> Path:
        """Create backup of a file."""
        file_path = Path(file_path)
        
        if backup_dir is None:
            backup_dir = file_path.parent / "backups"
        else:
            backup_dir = Path(backup_dir)
        
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{file_path.stem}_{timestamp}{file_path.suffix}"
        
        if file_path.exists():
            import shutil
            shutil.copy2(file_path, backup_path)
            logger.info(f"File backed up: {file_path} -> {backup_path}")
        
        return backup_path
    
    @staticmethod
    def clean_old_files(directory: Union[str, Path], pattern: str = "*", days_old: int = 30) -> List[Path]:
        """Clean files older than specified days."""
        directory = Path(directory)
        cutoff_time = time.time() - (days_old * 24 * 60 * 60)
        
        removed_files = []
        
        for file_path in directory.glob(pattern):
            if file_path.is_file() and file_path.stat().st_mtime < cutoff_time:
                file_path.unlink()
                removed_files.append(file_path)
                logger.info(f"Removed old file: {file_path}")
        
        return removed_files
    
    @staticmethod
    def file_exists(file_path: Union[str, Path]) -> bool:
        """Check if a file exists."""
        return Path(file_path).exists()
    
    @staticmethod
    def read_file(file_path: Union[str, Path]) -> str:
        """Read text content from a file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            raise
    
    @staticmethod
    def write_file(file_path: Union[str, Path], content: str) -> None:
        """Write text content to a file."""
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
        except Exception as e:
            logger.error(f"Error writing file {file_path}: {str(e)}")
            raise
    
    @staticmethod
    def write_json(file_path: Union[str, Path], data: Any) -> None:
        """Write data to a JSON file."""
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error writing JSON file {file_path}: {str(e)}")
            raise
    
    @staticmethod
    def read_json(file_path: Union[str, Path]) -> Any:
        """Read data from a JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading JSON file {file_path}: {str(e)}")
            raise
    
    @staticmethod
    def write_yaml(file_path: Union[str, Path], data: Any) -> None:
        """Write data to a YAML file."""
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            logger.error(f"Error writing YAML file {file_path}: {str(e)}")
            raise
    
    @staticmethod
    def read_yaml(file_path: Union[str, Path]) -> Any:
        """Read data from a YAML file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error reading YAML file {file_path}: {str(e)}")
            raise


def save_object(obj: Any, file_path: Union[str, Path], method: str = 'pickle') -> None:
    """Save Python object to file."""
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        if method == 'pickle':
            with open(file_path, 'wb') as f:
                pickle.dump(obj, f)
        elif method == 'joblib':
            joblib.dump(obj, file_path)
        else:
            raise HelperError(f"Unsupported save method: {method}")
        
        logger.info(f"Object saved to: {file_path}")
        
    except Exception as e:
        logger.error(f"Error saving object: {str(e)}")
        raise HelperError(f"Save failed: {str(e)}")

def load_object(file_path: Union[str, Path], method: str = 'auto') -> Any:
    """Load Python object from file."""
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise HelperError(f"File not found: {file_path}")
        
        if method == 'auto':
            method = 'joblib' if file_path.suffix == '.joblib' else 'pickle'
        
        if method == 'pickle':
            with open(file_path, 'rb') as f:
                obj = pickle.load(f)
        elif method == 'joblib':
            obj = joblib.load(file_path)
        else:
            raise HelperError(f"Unsupported load method: {method}")
        
        logger.info(f"Object loaded from: {file_path}")
        return obj
        
    except Exception as e:
        logger.error(f"Error loading object: {str(e)}")
        raise HelperError(f"Load failed: {str(e)}")

def create_timestamp() -> str:
    """Create timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_directory(directory: Union[str, Path]) -> Path:
    """Ensure directory exists, create if necessary."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory

def validate_dataframe(df: pd.DataFrame, message: Optional[str] = None, required_columns: Optional[List[str]] = None) -> bool:
    """Validate dataframe structure."""
    try:
        if not isinstance(df, pd.DataFrame):
            error_msg = f"Input is not a DataFrame: {message}" if message else "Input is not a DataFrame"
            raise ValueError(error_msg)
        
        if df.empty:
            error_msg = f"DataFrame is empty: {message}" if message else "DataFrame is empty"
            raise ValueError(error_msg)
        
        if required_columns:
            missing_columns = set(required_columns) - set(df.columns)
            if missing_columns:
                error_msg = f"Missing required columns {missing_columns}: {message}" if message else f"Missing required columns: {missing_columns}"
                raise ValueError(error_msg)
        
        return True
        
    except Exception as e:
        if message:
            logger.error(f"DataFrame validation failed ({message}): {str(e)}")
        else:
            logger.error(f"DataFrame validation failed: {str(e)}")
        raise

# Example usage
if __name__ == "__main__":
    print("Helper Utils - Ready for use")


# Global performance monitor instance
performance_monitor = PerformanceMonitor()

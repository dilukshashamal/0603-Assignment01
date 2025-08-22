"""
Pytest Configuration for Test Environment

This file provides fixtures and configuration for all tests in the ML pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
from unittest.mock import Mock, MagicMock
import sys
import os

# Add src directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def test_data_dir():
    """Create temporary directory for test data."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing."""
    np.random.seed(42)
    data = {
        'feature_1': np.random.normal(0, 1, 100),
        'feature_2': np.random.uniform(0, 10, 100),
        'feature_3': ['A', 'B', 'C'] * 33 + ['A'],
        'target': np.random.randint(0, 2, 100)
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_csv_file(test_data_dir, sample_dataframe):
    """Create sample CSV file for testing data ingestion."""
    csv_path = test_data_dir / "test_data.csv"
    sample_dataframe.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def sample_missing_data():
    """Create DataFrame with missing values for testing."""
    np.random.seed(42)
    data = {
        'feature_1': [1, 2, np.nan, 4, 5],
        'feature_2': [np.nan, 2, 3, 4, np.nan],
        'feature_3': ['A', 'B', None, 'C', 'A'],
        'target': [0, 1, 0, 1, 0]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_categorical_data():
    """Create DataFrame with categorical features for encoding tests."""
    data = {
        'category_1': ['A', 'B', 'A', 'C', 'B'],
        'category_2': ['X', 'Y', 'X', 'Z', 'Y'],
        'numeric_1': [1, 2, 3, 4, 5],
        'target': [0, 1, 0, 1, 0]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_model():
    """Create mock model for testing."""
    model = Mock()
    model.fit = Mock(return_value=model)
    model.predict = Mock(return_value=np.array([0, 1, 0, 1, 0]))
    model.predict_proba = Mock(return_value=np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]]))
    return model


@pytest.fixture
def sample_trained_model(sample_model, sample_dataframe):
    """Create mock trained model."""
    X = sample_dataframe.drop('target', axis=1)
    y = sample_dataframe['target']
    sample_model.fit(X, y)
    return sample_model


@pytest.fixture
def config_data():
    """Sample configuration data for testing."""
    return {
        'data_processing': {
            'missing_strategy': 'drop',
            'scaling_method': 'standard',
            'encoding_method': 'onehot'
        },
        'model_training': {
            'test_size': 0.2,
            'random_state': 42,
            'cv_folds': 5
        },
        'streaming': {
            'batch_size': 32,
            'timeout': 30.0,
            'max_workers': 4
        }
    }


@pytest.fixture
def mock_config_manager(config_data):
    """Mock ConfigManager for testing."""
    config_manager = Mock()
    config_manager.get_config.return_value = config_data
    config_manager.get_data_pipeline_config.return_value = config_data.get('data_processing', {})
    config_manager.get_training_config.return_value = config_data.get('model_training', {})
    config_manager.get_streaming_config.return_value = config_data.get('streaming', {})
    return config_manager


@pytest.fixture
def sample_predictions():
    """Sample prediction results for testing."""
    return {
        'predictions': np.array([0, 1, 0, 1, 0]),
        'probabilities': np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]]),
        'confidence': np.array([0.8, 0.7, 0.9, 0.6, 0.7])
    }


@pytest.fixture
def sample_evaluation_metrics():
    """Sample evaluation metrics for testing."""
    return {
        'accuracy': 0.85,
        'precision': 0.82,
        'recall': 0.88,
        'f1_score': 0.85,
        'roc_auc': 0.90,
        'confusion_matrix': np.array([[40, 10], [5, 45]])
    }


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.info = Mock()
    logger.warning = Mock()
    logger.error = Mock()
    logger.debug = Mock()
    return logger


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Setup test environment variables."""
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")


@pytest.fixture
def sample_outlier_data():
    """Create DataFrame with outliers for testing."""
    np.random.seed(42)
    normal_data = np.random.normal(0, 1, 95)
    outliers = np.array([10, -10, 15, -15, 20])  # Clear outliers
    feature_data = np.concatenate([normal_data, outliers])
    np.random.shuffle(feature_data)
    
    data = {
        'feature_1': feature_data,
        'feature_2': np.random.normal(0, 1, 100),
        'target': np.random.randint(0, 2, 100)
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_splits():
    """Sample data splits for testing."""
    np.random.seed(42)
    total_size = 100
    
    train_data = pd.DataFrame({
        'feature_1': np.random.normal(0, 1, 60),
        'feature_2': np.random.uniform(0, 10, 60),
        'target': np.random.randint(0, 2, 60)
    })
    
    val_data = pd.DataFrame({
        'feature_1': np.random.normal(0, 1, 20),
        'feature_2': np.random.uniform(0, 10, 20),
        'target': np.random.randint(0, 2, 20)
    })
    
    test_data = pd.DataFrame({
        'feature_1': np.random.normal(0, 1, 20),
        'feature_2': np.random.uniform(0, 10, 20),
        'target': np.random.randint(0, 2, 20)
    })
    
    return {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }


@pytest.fixture
def mock_model_factory():
    """Mock model factory for testing."""
    factory = Mock()
    factory.create_model = Mock(return_value=Mock())
    return factory


@pytest.fixture
def sample_streaming_data():
    """Generate sample streaming data for testing."""
    def generate_stream(n_items=10):
        for i in range(n_items):
            yield {
                'feature_1': np.random.normal(0, 1),
                'feature_2': np.random.uniform(0, 10),
                'feature_3': np.random.choice(['A', 'B', 'C']),
                'timestamp': f"2024-01-01T{i:02d}:00:00"
            }
    
    return generate_stream


# Test markers
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.slow = pytest.mark.slow
pytest.mark.requires_model = pytest.mark.requires_model


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "integration: mark test as an integration test")
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "requires_model: mark test as requiring a trained model")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on file location."""
    for item in items:
        # Add unit marker to all tests by default
        if not any(marker.name in ['integration', 'slow'] for marker in item.iter_markers()):
            item.add_marker(pytest.mark.unit)
        
        # Add integration marker to integration tests
        if "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)


# Performance testing utilities
@pytest.fixture
def performance_timer():
    """Timer fixture for performance testing."""
    import time
    
    class Timer:
        def __init__(self):
            self.start_time = None
            self.end_time = None
        
        def start(self):
            self.start_time = time.time()
        
        def stop(self):
            self.end_time = time.time()
            return self.elapsed
        
        @property
        def elapsed(self):
            if self.start_time and self.end_time:
                return self.end_time - self.start_time
            return None
    
    return Timer()


# Async testing support
@pytest.fixture
def event_loop():
    """Create event loop for async tests."""
    import asyncio
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

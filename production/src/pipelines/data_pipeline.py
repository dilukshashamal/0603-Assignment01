import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple, Generator, Union
from pathlib import Path
import pandas as pd
import numpy as np

from ..data_processing.handle_missing_values import DropMissingStrategy
from ..data_processing.feature_encoding import OneHotEncodingStrategy
from ..data_processing.feature_scaling import StandardScalingStrategy
from ..data_processing.feature_binning import QuantileBinningStrategy
from ..data_processing.data_splitter import RandomSplitStrategy
from ..data_processing.outlier_detection import StatisticalOutlierDetector
from ..utils.config import ConfigManager
from ..utils.helpers import log_performance, validate_dataframe


class DataPipelineInterface(ABC):
    
    @abstractmethod
    def run_pipeline(self, data_path: str, **kwargs) -> Union[Dict[str, Any], Generator[Dict[str, Any], None, None]]:
        """Execute the complete data processing pipeline."""
        pass
    
    @abstractmethod
    def validate_pipeline(self) -> bool:
        """Validate pipeline configuration and components."""
        pass


class DataPipelineOrchestrator(DataPipelineInterface):
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigManager(config_path)
        self.pipeline_config = self.config_manager.get_data_pipeline_config()
        
        # Initialize pipeline components
        self._initialize_components()
        
        # Pipeline execution state
        self.execution_state = {
            'raw_data': None,
            'processed_data': None,
            'splits': None,
            'pipeline_metadata': {}
        }
    
    def _initialize_components(self) -> None:
        """Initialize all pipeline components based on configuration."""
        try:
            # Data ingestion - use pandas directly for simplicity
            # self.data_ingester = None  # Will load data directly in pipeline
            
            # Missing value handling
            self.missing_handler = DropMissingStrategy()
            
            # Feature encoding
            self.feature_encoder = OneHotEncodingStrategy()
            
            # Feature scaling
            self.feature_scaler = StandardScalingStrategy()
            
            # Feature binning
            self.feature_binner = QuantileBinningStrategy(n_bins=5)
            
            # Data splitting
            self.data_splitter = RandomSplitStrategy()
            
            # Outlier detection
            self.outlier_detector = StatisticalOutlierDetector(
                method='iqr', threshold=1.5
            )
            
            self.logger.info("Pipeline components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize pipeline components: {str(e)}")
            raise
    
    @log_performance
    def run_pipeline(self, data_path: str, **kwargs) -> Dict[str, Any]:

        try:
            self.logger.info(f"Starting data pipeline execution for: {data_path}")
            
            # Step 1: Data Ingestion
            self.logger.info("Step 1: Data ingestion")
            raw_data = self.data_ingester.ingest_data(data_path)
            validate_dataframe(raw_data, "Raw data validation")
            self.execution_state['raw_data'] = raw_data
            
            # Step 2: Outlier Detection (before processing)
            self.logger.info("Step 2: Outlier detection")
            self.outlier_detector.fit(raw_data)
            outliers = self.outlier_detector.detect_outliers(raw_data)
            self.execution_state['pipeline_metadata']['outliers_detected'] = len(outliers)
            
            # Step 3: Missing Value Handling
            self.logger.info("Step 3: Missing value handling")
            data_no_missing = self.missing_handler.handle_missing_values(raw_data)
            validate_dataframe(data_no_missing, "Missing value handling validation")
            
            # Step 4: Feature Encoding
            self.logger.info("Step 4: Feature encoding")
            encoded_data = self.feature_encoder.fit_transform(data_no_missing)
            validate_dataframe(encoded_data, "Feature encoding validation")
            
            # Step 5: Feature Binning (if specified)
            binning_features = kwargs.get('binning_features', [])
            if binning_features:
                self.logger.info("Step 5: Feature binning")
                for feature in binning_features:
                    if feature in encoded_data.columns:
                        encoded_data[f"{feature}_binned"] = self.feature_binner.fit_transform(
                            encoded_data[[feature]]
                        )
            
            # Step 6: Feature Scaling
            self.logger.info("Step 6: Feature scaling")
            numeric_features = encoded_data.select_dtypes(include=[np.number]).columns.tolist()
            target_column = kwargs.get('target_column', 'target')
            
            if target_column in numeric_features:
                numeric_features.remove(target_column)
            
            scaled_data = encoded_data.copy()
            if numeric_features:
                scaled_features = self.feature_scaler.fit_transform(
                    encoded_data[numeric_features]
                )
                scaled_data[numeric_features] = scaled_features
            
            # Step 7: Data Splitting
            self.logger.info("Step 7: Data splitting")
            # Since we're using strategy directly, need to implement split logic
            from sklearn.model_selection import train_test_split
            
            # Prepare features and target
            if target_column in scaled_data.columns:
                X = scaled_data.drop(columns=[target_column])
                y = scaled_data[target_column]
                
                # Split data
                X_temp, X_test, y_temp, y_test = train_test_split(
                    X, y, test_size=kwargs.get('test_size', 0.2), random_state=42
                )
                
                X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp, test_size=kwargs.get('val_size', 0.25), random_state=42
                )
                
                splits = {
                    'X_train': X_train, 'y_train': y_train,
                    'X_val': X_val, 'y_val': y_val,
                    'X_test': X_test, 'y_test': y_test,
                    'train': pd.concat([X_train, y_train], axis=1),
                    'val': pd.concat([X_val, y_val], axis=1),
                    'test': pd.concat([X_test, y_test], axis=1)
                }
            else:
                self.logger.warning(f"Target column '{target_column}' not found. Using entire dataset.")
                splits = {'full_data': scaled_data}
            
            self.execution_state['processed_data'] = scaled_data
            self.execution_state['splits'] = splits
            
            # Generate pipeline metadata
            metadata = self._generate_pipeline_metadata(raw_data, scaled_data, splits)
            self.execution_state['pipeline_metadata'].update(metadata)
            
            self.logger.info("Data pipeline execution completed successfully")
            
            return {
                'processed_data': scaled_data,
                'data_splits': splits,
                'metadata': self.execution_state['pipeline_metadata'],
                'pipeline_state': self.execution_state
            }
            
        except Exception as e:
            self.logger.error(f"Data pipeline execution failed: {str(e)}")
            raise RuntimeError(f"Pipeline execution failed: {str(e)}")
    
    def _generate_pipeline_metadata(self, raw_data: pd.DataFrame, 
                                  processed_data: pd.DataFrame,
                                  splits: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Generate comprehensive pipeline execution metadata."""
        try:
            metadata = {
                'raw_data_shape': raw_data.shape,
                'processed_data_shape': processed_data.shape,
                'features_original': list(raw_data.columns),
                'features_processed': list(processed_data.columns),
                'missing_values_original': raw_data.isnull().sum().sum(),
                'missing_values_processed': processed_data.isnull().sum().sum(),
                'data_split_sizes': {
                    split_name: split_data.shape[0] 
                    for split_name, split_data in splits.items()
                },
                'pipeline_steps_executed': [
                    'data_ingestion', 'outlier_detection', 'missing_value_handling',
                    'feature_encoding', 'feature_scaling', 'data_splitting'
                ]
            }
            
            return metadata
            
        except Exception as e:
            self.logger.error(f"Failed to generate pipeline metadata: {str(e)}")
            return {}
    
    def validate_pipeline(self) -> bool:
        try:
            # Validate configuration
            if not self.pipeline_config:
                self.logger.error("Pipeline configuration is missing")
                return False
            
            # Validate components
            required_components = [
                'data_ingester', 'missing_handler', 'feature_encoder',
                'feature_scaler', 'feature_binner', 'data_splitter', 'outlier_detector'
            ]
            
            for component in required_components:
                if not hasattr(self, component):
                    self.logger.error(f"Required component {component} is missing")
                    return False
            
            self.logger.info("Pipeline validation successful")
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline validation failed: {str(e)}")
            return False
    
    def get_pipeline_state(self) -> Dict[str, Any]:
        """Get current pipeline execution state."""
        return self.execution_state.copy()
    
    def reset_pipeline(self) -> None:
        """Reset pipeline execution state."""
        self.execution_state = {
            'raw_data': None,
            'processed_data': None,
            'splits': None,
            'pipeline_metadata': {}
        }
        self.logger.info("Pipeline state reset")


class StreamingDataPipeline(DataPipelineInterface):
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize streaming data pipeline."""
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigManager(config_path)
        self.batch_orchestrator = DataPipelineOrchestrator(config_path)
        
        # Streaming specific attributes
        self.stream_buffer = []
        self.buffer_size = self.config_manager.get_config().get('streaming', {}).get('buffer_size', 1000)
    
    def run_pipeline(self, data_stream, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Execute the streaming data processing pipeline."""
        try:
            # Process stream in batches
            for batch in self._batch_generator(data_stream):
                # Process each batch using the main pipeline
                result = self.batch_orchestrator.run_pipeline(batch, **kwargs)
                yield result
                
        except Exception as e:
            self.logger.error(f"Streaming pipeline failed: {str(e)}")
            raise
    
    def _batch_generator(self, data_stream) -> Generator[pd.DataFrame, None, None]:
        """Generate batches from streaming data."""
        for data_point in data_stream:
            self.stream_buffer.append(data_point)
            
            if len(self.stream_buffer) >= self.buffer_size:
                yield pd.DataFrame(self.stream_buffer)
                self.stream_buffer = []
    
    def validate_pipeline(self) -> bool:
        """Validate streaming pipeline configuration."""
        return self.batch_orchestrator.validate_pipeline()


# Factory for creating data pipelines
class DataPipelineFactory:
    """Factory class for creating different types of data pipelines."""
    
    @staticmethod
    def create_pipeline(pipeline_type: str, config_path: Optional[str] = None) -> DataPipelineInterface:
        pipeline_types = {
            'batch': DataPipelineOrchestrator,
            'streaming': StreamingDataPipeline
        }
        
        if pipeline_type not in pipeline_types:
            raise ValueError(f"Unsupported pipeline type: {pipeline_type}")
        
        return pipeline_types[pipeline_type](config_path)


if __name__ == "__main__":
    # Example usage
    pipeline = DataPipelineFactory.create_pipeline('batch')
    
    if pipeline.validate_pipeline():
        print("Pipeline validation successful!")
    else:
        print("Pipeline validation failed!")

import logging
import asyncio
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union, AsyncGenerator, Callable
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor
import queue
import threading

from ..model_development.model_inference import ModelInference, BatchInference
from ..data_processing.feature_encoding import FeatureEncoder, OneHotEncodingStrategy
from ..data_processing.feature_scaling import FeatureScaler, StandardScalingStrategy
from ..utils.config import ConfigManager
from ..utils.helpers import log_performance, validate_dataframe


class StreamingInferenceInterface(ABC):
    """Abstract interface for streaming inference pipelines."""
    
    @abstractmethod
    async def process_stream(self, data_stream, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """Process streaming data for real-time inference."""
        pass
    
    @abstractmethod
    def validate_pipeline(self) -> bool:
        """Validate streaming inference pipeline configuration."""
        pass


class StreamingInferencePipeline(StreamingInferenceInterface):
    """
    Orchestrates real-time streaming inference pipeline.
    
    This class manages the end-to-end streaming inference workflow including:
    - Real-time data ingestion and preprocessing
    - Feature transformation and scaling
    - Model inference and prediction
    - Response formatting and delivery
    - Performance monitoring and logging
    - Error handling and recovery
    """
    
    def __init__(self, model_path: str, config_path: Optional[str] = None):
        """
        Initialize the streaming inference pipeline.
        
        Args:
            model_path: Path to the trained model file
            config_path: Optional path to configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigManager(config_path)
        self.streaming_config = self.config_manager.get_streaming_config()
        
        # Load model and components
        self.model_path = model_path
        self._load_model()
        self._initialize_components()
        
        # Streaming state
        self.pipeline_state = {
            'active_streams': 0,
            'total_predictions': 0,
            'error_count': 0,
            'average_latency': 0.0,
            'last_prediction_time': None
        }
        
        # Performance tracking
        self.latency_buffer = []
        self.max_latency_samples = 1000
        
        # Streaming configuration
        self.batch_size = self.streaming_config.get('batch_size', 32)
        self.max_queue_size = self.streaming_config.get('max_queue_size', 1000)
        self.processing_timeout = self.streaming_config.get('timeout', 30.0)
        
        # Async components
        self.prediction_queue = asyncio.Queue(maxsize=self.max_queue_size)
        self.result_cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    def _load_model(self) -> None:
        """Load the trained model from file."""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.model = joblib.load(self.model_path)
            self.logger.info(f"Model loaded successfully from: {self.model_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def _initialize_components(self) -> None:
        """Initialize streaming pipeline components."""
        try:
            # Model inference component
            self.model_inference = ModelInference(self.model)
            
            # Batch inference for efficiency
            self.batch_inference = BatchInference(self.model)
            
            # Feature processing components
            self.feature_encoder = FeatureEncoder(
                strategy=OneHotEncodingStrategy()
            )
            
            self.feature_scaler = FeatureScaler(
                strategy=StandardScalingStrategy()
            )
            
            # Thread pool for CPU-bound tasks
            self.executor = ThreadPoolExecutor(
                max_workers=self.streaming_config.get('max_workers', 4)
            )
            
            self.logger.info("Streaming pipeline components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize streaming components: {str(e)}")
            raise
    
    @log_performance
    async def process_stream(self, data_stream, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Process streaming data for real-time inference.
        
        Args:
            data_stream: Async data stream source
            **kwargs: Additional processing parameters
            
        Yields:
            Dictionary containing prediction results and metadata
            
        Raises:
            RuntimeError: If streaming processing encounters critical errors
        """
        try:
            self.logger.info("Starting streaming inference pipeline")
            self.pipeline_state['active_streams'] += 1
            
            # Start background tasks
            batch_processor_task = asyncio.create_task(
                self._batch_processor(**kwargs)
            )
            
            async for data_item in data_stream:
                try:
                    # Process individual data item
                    start_time = time.time()
                    
                    # Validate and preprocess data
                    processed_data = await self._preprocess_streaming_data(data_item, **kwargs)
                    
                    # Add to prediction queue
                    prediction_request = {
                        'data': processed_data,
                        'timestamp': datetime.now().isoformat(),
                        'request_id': self._generate_request_id()
                    }
                    
                    await self.prediction_queue.put(prediction_request)
                    
                    # Get prediction result
                    result = await self._get_prediction_result(
                        prediction_request['request_id'], **kwargs
                    )
                    
                    # Calculate latency
                    latency = time.time() - start_time
                    self._update_performance_metrics(latency)
                    
                    # Format response
                    response = self._format_response(result, prediction_request, latency)
                    
                    yield response
                    
                except Exception as e:
                    self.logger.error(f"Error processing stream item: {str(e)}")
                    self.pipeline_state['error_count'] += 1
                    
                    # Yield error response
                    yield self._format_error_response(str(e), data_item)
            
            # Cleanup
            batch_processor_task.cancel()
            self.pipeline_state['active_streams'] -= 1
            
            self.logger.info("Streaming inference pipeline completed")
            
        except Exception as e:
            self.logger.error(f"Streaming inference pipeline failed: {str(e)}")
            raise RuntimeError(f"Streaming processing failed: {str(e)}")
    
    async def _preprocess_streaming_data(self, data_item: Dict[str, Any], **kwargs) -> pd.DataFrame:
        """Preprocess individual streaming data item."""
        try:
            # Convert to DataFrame
            if isinstance(data_item, dict):
                df = pd.DataFrame([data_item])
            elif isinstance(data_item, pd.DataFrame):
                df = data_item.copy()
            else:
                raise ValueError(f"Unsupported data type: {type(data_item)}")
            
            # Validate data
            validate_dataframe(df, "Streaming data validation")
            
            # Apply feature transformations (if needed)
            # Note: In production, these transformers should be pre-fitted
            processed_df = df.copy()
            
            # Handle missing values
            processed_df = processed_df.fillna(0)
            
            # Feature encoding (if categorical features exist)
            categorical_columns = processed_df.select_dtypes(include=['object', 'category']).columns
            if len(categorical_columns) > 0:
                # In production, use pre-fitted encoder
                processed_df = pd.get_dummies(processed_df, columns=categorical_columns)
            
            return processed_df
            
        except Exception as e:
            self.logger.error(f"Data preprocessing failed: {str(e)}")
            raise
    
    async def _batch_processor(self, **kwargs) -> None:
        """Background task for batch processing predictions."""
        try:
            batch_buffer = []
            
            while True:
                try:
                    # Collect batch
                    while len(batch_buffer) < self.batch_size:
                        try:
                            request = await asyncio.wait_for(
                                self.prediction_queue.get(),
                                timeout=1.0
                            )
                            batch_buffer.append(request)
                        except asyncio.TimeoutError:
                            break
                    
                    if not batch_buffer:
                        continue
                    
                    # Process batch
                    await self._process_batch(batch_buffer, **kwargs)
                    batch_buffer = []
                    
                except Exception as e:
                    self.logger.error(f"Batch processing error: {str(e)}")
                    batch_buffer = []
                    
        except asyncio.CancelledError:
            self.logger.info("Batch processor task cancelled")
        except Exception as e:
            self.logger.error(f"Batch processor failed: {str(e)}")
    
    async def _process_batch(self, batch_requests: List[Dict[str, Any]], **kwargs) -> None:
        """Process a batch of prediction requests."""
        try:
            # Combine data
            batch_data = pd.concat([req['data'] for req in batch_requests], ignore_index=True)
            
            # Run batch prediction in thread pool
            loop = asyncio.get_event_loop()
            predictions = await loop.run_in_executor(
                self.executor,
                self.batch_inference.predict_batch,
                batch_data
            )
            
            # Cache results
            for i, request in enumerate(batch_requests):
                request_id = request['request_id']
                self.result_cache[request_id] = {
                    'prediction': predictions[i] if hasattr(predictions, '__getitem__') else predictions,
                    'timestamp': datetime.now().isoformat(),
                    'ttl': time.time() + self.cache_ttl
                }
            
            self.pipeline_state['total_predictions'] += len(batch_requests)
            
        except Exception as e:
            self.logger.error(f"Batch prediction failed: {str(e)}")
            # Mark requests as failed
            for request in batch_requests:
                request_id = request['request_id']
                self.result_cache[request_id] = {
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                }
    
    async def _get_prediction_result(self, request_id: str, **kwargs) -> Dict[str, Any]:
        """Get prediction result for a specific request."""
        timeout = kwargs.get('prediction_timeout', self.processing_timeout)
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if request_id in self.result_cache:
                result = self.result_cache.pop(request_id)
                return result
            
            await asyncio.sleep(0.01)  # Small delay to prevent busy waiting
        
        raise TimeoutError(f"Prediction timeout for request: {request_id}")
    
    def _generate_request_id(self) -> str:
        """Generate unique request ID."""
        return f"req_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    
    def _update_performance_metrics(self, latency: float) -> None:
        """Update performance tracking metrics."""
        self.latency_buffer.append(latency)
        
        # Keep buffer size manageable
        if len(self.latency_buffer) > self.max_latency_samples:
            self.latency_buffer = self.latency_buffer[-self.max_latency_samples:]
        
        # Update average latency
        self.pipeline_state['average_latency'] = np.mean(self.latency_buffer)
        self.pipeline_state['last_prediction_time'] = datetime.now().isoformat()
    
    def _format_response(self, result: Dict[str, Any], 
                        request: Dict[str, Any], latency: float) -> Dict[str, Any]:
        """Format prediction response."""
        response = {
            'request_id': request['request_id'],
            'timestamp': request['timestamp'],
            'prediction': result.get('prediction'),
            'confidence': result.get('confidence'),
            'processing_time_ms': round(latency * 1000, 2),
            'status': 'success' if 'error' not in result else 'error'
        }
        
        if 'error' in result:
            response['error'] = result['error']
        
        return response
    
    def _format_error_response(self, error_message: str, data_item: Any) -> Dict[str, Any]:
        """Format error response."""
        return {
            'request_id': self._generate_request_id(),
            'timestamp': datetime.now().isoformat(),
            'prediction': None,
            'error': error_message,
            'status': 'error',
            'processing_time_ms': 0.0
        }
    
    def validate_pipeline(self) -> bool:
        """
        Validate streaming inference pipeline configuration.
        
        Returns:
            Boolean indicating if pipeline is valid
        """
        try:
            # Validate model
            if self.model is None:
                self.logger.error("Model is not loaded")
                return False
            
            # Validate components
            required_components = [
                'model_inference', 'batch_inference', 'feature_encoder', 'feature_scaler'
            ]
            
            for component in required_components:
                if not hasattr(self, component):
                    self.logger.error(f"Required component {component} is missing")
                    return False
            
            # Validate configuration
            if not self.streaming_config:
                self.logger.error("Streaming configuration is missing")
                return False
            
            self.logger.info("Streaming pipeline validation successful")
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline validation failed: {str(e)}")
            return False
    
    def get_pipeline_metrics(self) -> Dict[str, Any]:
        """Get current pipeline performance metrics."""
        metrics = self.pipeline_state.copy()
        
        if self.latency_buffer:
            metrics.update({
                'min_latency': min(self.latency_buffer),
                'max_latency': max(self.latency_buffer),
                'p95_latency': np.percentile(self.latency_buffer, 95),
                'p99_latency': np.percentile(self.latency_buffer, 99)
            })
        
        return metrics
    
    def reset_metrics(self) -> None:
        """Reset pipeline performance metrics."""
        self.pipeline_state = {
            'active_streams': 0,
            'total_predictions': 0,
            'error_count': 0,
            'average_latency': 0.0,
            'last_prediction_time': None
        }
        self.latency_buffer = []
        self.logger.info("Pipeline metrics reset")
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform pipeline health check."""
        try:
            # Test model prediction
            test_data = pd.DataFrame({'test': [1]})
            test_prediction = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self.model_inference.predict,
                test_data
            )
            
            health_status = {
                'status': 'healthy',
                'model_loaded': self.model is not None,
                'queue_size': self.prediction_queue.qsize(),
                'cache_size': len(self.result_cache),
                'active_streams': self.pipeline_state['active_streams'],
                'total_predictions': self.pipeline_state['total_predictions'],
                'error_rate': (
                    self.pipeline_state['error_count'] / 
                    max(1, self.pipeline_state['total_predictions'])
                ),
                'average_latency_ms': round(self.pipeline_state['average_latency'] * 1000, 2),
                'test_prediction_successful': test_prediction is not None,
                'timestamp': datetime.now().isoformat()
            }
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the streaming pipeline."""
        try:
            self.logger.info("Shutting down streaming inference pipeline")
            
            # Wait for active streams to complete
            timeout = 10.0
            start_time = time.time()
            
            while self.pipeline_state['active_streams'] > 0 and time.time() - start_time < timeout:
                await asyncio.sleep(0.1)
            
            # Shutdown executor
            self.executor.shutdown(wait=True)
            
            # Clear cache
            self.result_cache.clear()
            
            self.logger.info("Streaming pipeline shutdown completed")
            
        except Exception as e:
            self.logger.error(f"Pipeline shutdown failed: {str(e)}")


class SinglePredictionPipeline(StreamingInferenceInterface):
    """
    Simplified pipeline for single prediction requests.
    
    This class provides a lightweight inference pipeline for
    individual prediction requests without streaming overhead.
    """
    
    def __init__(self, model_path: str, config_path: Optional[str] = None):
        """Initialize single prediction pipeline."""
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigManager(config_path)
        
        # Load model
        self.model = joblib.load(model_path)
        self.model_inference = ModelInference(self.model)
        
        # Performance tracking
        self.prediction_count = 0
        self.total_latency = 0.0
    
    async def process_stream(self, data_stream, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """Process individual predictions from data stream."""
        async for data_item in data_stream:
            try:
                start_time = time.time()
                
                # Convert to DataFrame
                if isinstance(data_item, dict):
                    df = pd.DataFrame([data_item])
                else:
                    df = data_item
                
                # Make prediction
                prediction = self.model_inference.predict(df)
                
                # Calculate latency
                latency = time.time() - start_time
                self._update_metrics(latency)
                
                yield {
                    'prediction': prediction,
                    'latency_ms': round(latency * 1000, 2),
                    'timestamp': datetime.now().isoformat(),
                    'status': 'success'
                }
                
            except Exception as e:
                yield {
                    'prediction': None,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat(),
                    'status': 'error'
                }
    
    def _update_metrics(self, latency: float) -> None:
        """Update prediction metrics."""
        self.prediction_count += 1
        self.total_latency += latency
    
    def validate_pipeline(self) -> bool:
        """Validate single prediction pipeline."""
        return self.model is not None and self.model_inference is not None
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get pipeline metrics."""
        avg_latency = self.total_latency / max(1, self.prediction_count)
        return {
            'prediction_count': self.prediction_count,
            'average_latency_ms': round(avg_latency * 1000, 2)
        }


# Factory for creating streaming inference pipelines
class StreamingPipelineFactory:
    """Factory class for creating different types of streaming inference pipelines."""
    
    @staticmethod
    def create_pipeline(pipeline_type: str, model_path: str, 
                       config_path: Optional[str] = None) -> StreamingInferenceInterface:
        """
        Create a streaming inference pipeline instance.
        
        Args:
            pipeline_type: Type of pipeline ('streaming' or 'single')
            model_path: Path to the trained model
            config_path: Optional configuration file path
            
        Returns:
            Streaming inference pipeline instance
            
        Raises:
            ValueError: If pipeline type is not supported
        """
        pipeline_types = {
            'streaming': StreamingInferencePipeline,
            'single': SinglePredictionPipeline
        }
        
        if pipeline_type not in pipeline_types:
            raise ValueError(f"Unsupported pipeline type: {pipeline_type}")
        
        return pipeline_types[pipeline_type](model_path, config_path)


if __name__ == "__main__":
    # Example usage
    async def main():
        # Create streaming pipeline
        pipeline = StreamingPipelineFactory.create_pipeline(
            'streaming',
            'models/production/best_model.joblib'
        )
        
        if pipeline.validate_pipeline():
            print("Streaming pipeline validation successful!")
            
            # Health check
            health = await pipeline.health_check()
            print(f"Health status: {health}")
        else:
            print("Streaming pipeline validation failed!")
    
    # Run example
    # asyncio.run(main())

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import json
from unittest.mock import Mock, patch
import asyncio

# Import pipeline components
from src.pipelines.data_pipeline import DataPipelineOrchestrator, DataPipelineFactory
from src.pipelines.training_pipeline import ModelTrainingOrchestrator, TrainingPipelineFactory
from src.pipelines.streaming_inference_pipeline import StreamingInferencePipeline, StreamingPipelineFactory

# Import core components
from src.data_processing.data_ingestion import DataIngestionStrategy, CSVIngestionStrategy
from src.model_development.model_building import ModelFactory
from src.utils.config import ConfigManager


class TestDataPipelineIntegration:
    """Integration tests for data processing pipeline."""
    
    def test_complete_data_pipeline_execution(self, sample_csv_file, mock_config_manager):
        """Test complete data pipeline from file to processed splits."""
        # Create pipeline
        pipeline = DataPipelineOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Execute pipeline
        results = pipeline.run_pipeline(
            str(sample_csv_file),
            target_column='target',
            test_size=0.2,
            val_size=0.2
        )
        
        # Verify results
        assert 'processed_data' in results
        assert 'data_splits' in results
        assert 'metadata' in results
        
        processed_data = results['processed_data']
        data_splits = results['data_splits']
        
        assert isinstance(processed_data, pd.DataFrame)
        assert not processed_data.empty
        assert 'train' in data_splits
        assert 'val' in data_splits
        assert 'test' in data_splits
        
        # Check data integrity
        total_split_size = sum(len(split) for split in data_splits.values())
        assert total_split_size == len(processed_data)
    
    def test_data_pipeline_with_missing_values(self, test_data_dir, mock_config_manager):
        """Test data pipeline handling missing values."""
        # Create data with missing values
        data_with_missing = pd.DataFrame({
            'feature_1': [1, 2, np.nan, 4, 5],
            'feature_2': [np.nan, 2, 3, 4, np.nan],
            'category': ['A', 'B', None, 'C', 'A'],
            'target': [0, 1, 0, 1, 0]
        })
        
        csv_path = test_data_dir / "data_with_missing.csv"
        data_with_missing.to_csv(csv_path, index=False)
        
        # Run pipeline
        pipeline = DataPipelineOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        results = pipeline.run_pipeline(
            str(csv_path),
            target_column='target'
        )
        
        processed_data = results['processed_data']
        
        # Should handle missing values
        assert not processed_data.isnull().any().any()
    
    def test_data_pipeline_validation(self, mock_config_manager):
        """Test data pipeline validation."""
        pipeline = DataPipelineOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Test validation
        is_valid = pipeline.validate_pipeline()
        assert is_valid is True
    
    def test_data_pipeline_factory(self):
        """Test data pipeline factory."""
        # Test batch pipeline creation
        batch_pipeline = DataPipelineFactory.create_pipeline('batch')
        assert batch_pipeline is not None
        assert hasattr(batch_pipeline, 'run_pipeline')
        
        # Test streaming pipeline creation
        streaming_pipeline = DataPipelineFactory.create_pipeline('streaming')
        assert streaming_pipeline is not None
        assert hasattr(streaming_pipeline, 'run_pipeline')
    
    def test_data_pipeline_error_handling(self, mock_config_manager):
        """Test data pipeline error handling."""
        pipeline = DataPipelineOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Test with non-existent file
        with pytest.raises(RuntimeError):
            pipeline.run_pipeline("non_existent_file.csv")


class TestTrainingPipelineIntegration:
    """Integration tests for model training pipeline."""
    
    def test_complete_training_pipeline_execution(self, sample_dataframe, mock_config_manager):
        """Test complete training pipeline execution."""
        # Create training pipeline
        pipeline = ModelTrainingOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Execute training pipeline
        results = pipeline.run_training_pipeline(
            sample_dataframe,
            target_column='target',
            model_types=['random_forest'],
            use_cross_validation=True,
            cv_folds=3
        )
        
        # Verify results
        assert 'trained_models' in results
        assert 'evaluation_results' in results
        assert 'best_model' in results
        assert 'training_report' in results
        
        trained_models = results['trained_models']
        evaluation_results = results['evaluation_results']
        best_model = results['best_model']
        
        assert len(trained_models) > 0
        assert len(evaluation_results) > 0
        assert best_model is not None
        
        # Check model quality
        for model_name, model_info in trained_models.items():
            assert 'model' in model_info
            assert 'config' in model_info
            assert model_info['model'] is not None
    
    def test_training_pipeline_multiple_models(self, sample_dataframe, mock_config_manager):
        """Test training pipeline with multiple model types."""
        pipeline = ModelTrainingOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Train multiple models
        results = pipeline.run_training_pipeline(
            sample_dataframe,
            target_column='target',
            model_types=['random_forest', 'gradient_boosting'],
            use_cross_validation=False
        )
        
        trained_models = results['trained_models']
        evaluation_results = results['evaluation_results']
        
        # Should have trained multiple models
        assert len(trained_models) >= 2
        assert len(evaluation_results) >= 2
        
        # Each model should have evaluation results
        for model_name in trained_models.keys():
            assert model_name in evaluation_results
            assert 'test_results' in evaluation_results[model_name]
    
    def test_training_pipeline_model_selection(self, sample_dataframe, mock_config_manager):
        """Test model selection in training pipeline."""
        pipeline = ModelTrainingOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        results = pipeline.run_training_pipeline(
            sample_dataframe,
            target_column='target',
            model_types=['random_forest', 'gradient_boosting'],
            selection_metric='accuracy'
        )
        
        best_model = results['best_model']
        evaluation_results = results['evaluation_results']
        
        # Best model should be selected
        assert best_model is not None
        assert best_model in evaluation_results
        
        # Best model should have the highest score for the selection metric
        best_score = evaluation_results[best_model]['test_results']['accuracy']
        for model_name, results_info in evaluation_results.items():
            model_score = results_info['test_results']['accuracy']
            assert best_score >= model_score
    
    def test_training_pipeline_validation(self, mock_config_manager):
        """Test training pipeline validation."""
        pipeline = ModelTrainingOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        is_valid = pipeline.validate_training_pipeline()
        assert is_valid is True
    
    def test_training_pipeline_factory(self):
        """Test training pipeline factory."""
        # Test standard pipeline
        standard_pipeline = TrainingPipelineFactory.create_pipeline('standard')
        assert standard_pipeline is not None
        assert hasattr(standard_pipeline, 'run_training_pipeline')
        
        # Test hyperparameter tuning pipeline
        tuning_pipeline = TrainingPipelineFactory.create_pipeline('hyperparameter_tuning')
        assert tuning_pipeline is not None
        assert hasattr(tuning_pipeline, 'run_training_pipeline')


class TestStreamingInferenceIntegration:
    """Integration tests for streaming inference pipeline."""
    
    @pytest.fixture
    def mock_model_file(self, test_data_dir, sample_trained_model):
        """Create a mock model file for testing."""
        import joblib
        model_path = test_data_dir / "test_model.joblib"
        joblib.dump(sample_trained_model, model_path)
        return str(model_path)
    
    def test_streaming_pipeline_creation(self, mock_model_file, mock_config_manager):
        """Test streaming inference pipeline creation."""
        pipeline = StreamingInferencePipeline(mock_model_file)
        pipeline.config_manager = mock_config_manager
        
        assert pipeline is not None
        assert pipeline.model is not None
        assert hasattr(pipeline, 'process_stream')
    
    def test_streaming_pipeline_validation(self, mock_model_file, mock_config_manager):
        """Test streaming pipeline validation."""
        pipeline = StreamingInferencePipeline(mock_model_file)
        pipeline.config_manager = mock_config_manager
        
        is_valid = pipeline.validate_pipeline()
        assert is_valid is True
    
    @pytest.mark.asyncio
    async def test_streaming_pipeline_health_check(self, mock_model_file, mock_config_manager):
        """Test streaming pipeline health check."""
        pipeline = StreamingInferencePipeline(mock_model_file)
        pipeline.config_manager = mock_config_manager
        
        health_status = await pipeline.health_check()
        
        assert isinstance(health_status, dict)
        assert 'status' in health_status
        assert 'model_loaded' in health_status
        assert health_status['model_loaded'] is True
    
    @pytest.mark.asyncio
    async def test_streaming_inference_process(self, mock_model_file, mock_config_manager, sample_streaming_data):
        """Test streaming inference processing."""
        pipeline = StreamingInferencePipeline(mock_model_file)
        pipeline.config_manager = mock_config_manager
        
        # Create async data stream
        async def async_data_stream():
            for data_item in sample_streaming_data(5):
                yield data_item
        
        # Process stream
        results = []
        async for result in pipeline.process_stream(async_data_stream()):
            results.append(result)
        
        # Verify results
        assert len(results) == 5
        for result in results:
            assert 'prediction' in result
            assert 'status' in result
            assert result['status'] in ['success', 'error']
    
    def test_streaming_pipeline_factory(self, mock_model_file):
        """Test streaming pipeline factory."""
        # Test streaming pipeline
        streaming_pipeline = StreamingPipelineFactory.create_pipeline('streaming', mock_model_file)
        assert streaming_pipeline is not None
        
        # Test single prediction pipeline
        single_pipeline = StreamingPipelineFactory.create_pipeline('single', mock_model_file)
        assert single_pipeline is not None


class TestEndToEndPipelineIntegration:
    """End-to-end integration tests for complete ML pipeline."""
    
    def test_complete_ml_pipeline_workflow(self, sample_csv_file, test_data_dir, mock_config_manager):
        """Test complete ML workflow from data to deployed model."""
        
        # Step 1: Data Pipeline
        data_pipeline = DataPipelineOrchestrator()
        data_pipeline.config_manager = mock_config_manager
        
        data_results = data_pipeline.run_pipeline(
            str(sample_csv_file),
            target_column='target',
            test_size=0.2
        )
        
        processed_data = data_results['processed_data']
        
        # Step 2: Training Pipeline
        training_pipeline = ModelTrainingOrchestrator()
        training_pipeline.config_manager = mock_config_manager
        
        training_results = training_pipeline.run_training_pipeline(
            processed_data,
            target_column='target',
            model_types=['random_forest']
        )
        
        best_model_name = training_results['best_model']
        trained_models = training_results['trained_models']
        best_model = trained_models[best_model_name]['model']
        
        # Step 3: Save model for inference
        import joblib
        model_path = test_data_dir / "deployed_model.joblib"
        joblib.dump(best_model, model_path)
        
        # Step 4: Inference Pipeline
        inference_pipeline = StreamingInferencePipeline(str(model_path))
        inference_pipeline.config_manager = mock_config_manager
        
        # Verify end-to-end workflow
        assert processed_data is not None
        assert best_model is not None
        assert inference_pipeline.validate_pipeline()
        
        # Test inference on sample data
        sample_input = processed_data.drop('target', axis=1).iloc[:1]
        test_prediction = inference_pipeline.model_inference.predict(sample_input)
        assert test_prediction is not None
    
    def test_pipeline_error_propagation(self, mock_config_manager):
        """Test error propagation through pipeline components."""
        # Test data pipeline with invalid input
        data_pipeline = DataPipelineOrchestrator()
        data_pipeline.config_manager = mock_config_manager
        
        with pytest.raises(RuntimeError):
            data_pipeline.run_pipeline("invalid_file.csv")
        
        # Test training pipeline with invalid data
        training_pipeline = ModelTrainingOrchestrator()
        training_pipeline.config_manager = mock_config_manager
        
        invalid_data = pd.DataFrame()  # Empty DataFrame
        
        with pytest.raises(RuntimeError):
            training_pipeline.run_training_pipeline(invalid_data, target_column='target')
    
    def test_pipeline_performance_monitoring(self, sample_dataframe, mock_config_manager, performance_timer):
        """Test performance monitoring across pipeline components."""
        # Time data processing
        performance_timer.start()
        
        data_pipeline = DataPipelineOrchestrator()
        data_pipeline.config_manager = mock_config_manager
        
        # Create temporary CSV for testing
        temp_csv = Path("temp_test.csv")
        sample_dataframe.to_csv(temp_csv, index=False)
        
        try:
            data_results = data_pipeline.run_pipeline(
                str(temp_csv),
                target_column='target'
            )
            
            data_processing_time = performance_timer.stop()
            
            # Time model training
            performance_timer.start()
            
            training_pipeline = ModelTrainingOrchestrator()
            training_pipeline.config_manager = mock_config_manager
            
            training_results = training_pipeline.run_training_pipeline(
                data_results['processed_data'],
                target_column='target',
                model_types=['random_forest']
            )
            
            training_time = performance_timer.stop()
            
            # Verify performance is reasonable
            assert data_processing_time < 10.0  # 10 seconds max
            assert training_time < 30.0  # 30 seconds max
            
        finally:
            # Cleanup
            if temp_csv.exists():
                temp_csv.unlink()
    
    @pytest.mark.integration
    def test_pipeline_state_management(self, sample_dataframe, mock_config_manager):
        """Test state management across pipeline components."""
        # Initialize pipelines
        data_pipeline = DataPipelineOrchestrator()
        data_pipeline.config_manager = mock_config_manager
        
        training_pipeline = ModelTrainingOrchestrator()
        training_pipeline.config_manager = mock_config_manager
        
        # Check initial states
        data_state = data_pipeline.get_pipeline_state()
        training_state = training_pipeline.get_training_state()
        
        assert isinstance(data_state, dict)
        assert isinstance(training_state, dict)
        
        # Execute pipelines and check state updates
        temp_csv = Path("temp_state_test.csv")
        sample_dataframe.to_csv(temp_csv, index=False)
        
        try:
            # Run data pipeline
            data_results = data_pipeline.run_pipeline(str(temp_csv), target_column='target')
            updated_data_state = data_pipeline.get_pipeline_state()
            
            # State should be updated
            assert updated_data_state != data_state
            assert updated_data_state['processed_data'] is not None
            
            # Run training pipeline
            training_results = training_pipeline.run_training_pipeline(
                data_results['processed_data'],
                target_column='target'
            )
            updated_training_state = training_pipeline.get_training_state()
            
            # Training state should be updated
            assert updated_training_state != training_state
            assert len(updated_training_state['models']) > 0
            
        finally:
            # Cleanup
            if temp_csv.exists():
                temp_csv.unlink()
    
    def test_pipeline_configuration_integration(self, sample_dataframe):
        """Test pipeline integration with configuration management."""
        # Create test configuration
        test_config = {
            'data_processing': {
                'missing_strategy': 'drop',
                'scaling_method': 'standard'
            },
            'model_training': {
                'default_models': ['random_forest'],
                'cv_folds': 3
            },
            'streaming': {
                'batch_size': 16,
                'timeout': 10.0
            }
        }
        
        # Mock config manager
        config_manager = Mock()
        config_manager.get_config.return_value = test_config
        config_manager.get_data_pipeline_config.return_value = test_config['data_processing']
        config_manager.get_training_config.return_value = test_config['model_training']
        config_manager.get_streaming_config.return_value = test_config['streaming']
        
        # Test pipelines with configuration
        data_pipeline = DataPipelineOrchestrator()
        data_pipeline.config_manager = config_manager
        
        training_pipeline = ModelTrainingOrchestrator()
        training_pipeline.config_manager = config_manager
        
        # Verify configuration is used
        assert data_pipeline.config_manager.get_data_pipeline_config() == test_config['data_processing']
        assert training_pipeline.config_manager.get_training_config() == test_config['model_training']


class TestPipelineResilience:
    """Test pipeline resilience and recovery capabilities."""
    
    def test_data_pipeline_partial_failure_recovery(self, sample_dataframe, mock_config_manager):
        """Test data pipeline recovery from partial failures."""
        # Simulate partial failure in data processing
        data_with_issues = sample_dataframe.copy()
        data_with_issues.loc[0, 'feature_1'] = 'invalid_value'  # Invalid data type
        
        pipeline = DataPipelineOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Create temporary file
        temp_csv = Path("temp_partial_failure.csv")
        data_with_issues.to_csv(temp_csv, index=False)
        
        try:
            # Pipeline should handle this gracefully
            results = pipeline.run_pipeline(str(temp_csv), target_column='target')
            
            # Should still produce some results
            assert 'processed_data' in results
            processed_data = results['processed_data']
            assert len(processed_data) > 0
            
        finally:
            if temp_csv.exists():
                temp_csv.unlink()
    
    def test_training_pipeline_model_failure_handling(self, sample_dataframe, mock_config_manager):
        """Test training pipeline handling of model failures."""
        pipeline = ModelTrainingOrchestrator()
        pipeline.config_manager = mock_config_manager
        
        # Try training with potentially problematic configuration
        try:
            results = pipeline.run_training_pipeline(
                sample_dataframe,
                target_column='target',
                model_types=['random_forest', 'gradient_boosting'],  # Multiple models
                use_cross_validation=True,
                cv_folds=3
            )
            
            # Should complete successfully or handle failures gracefully
            assert 'trained_models' in results
            trained_models = results['trained_models']
            
            # At least one model should succeed
            assert len(trained_models) > 0
            
        except Exception as e:
            # If there's an exception, it should be informative
            assert isinstance(e, (RuntimeError, ValueError))
    
    @pytest.mark.asyncio
    async def test_streaming_pipeline_connection_resilience(self, mock_model_file, mock_config_manager):
        """Test streaming pipeline resilience to connection issues."""
        pipeline = StreamingInferencePipeline(mock_model_file)
        pipeline.config_manager = mock_config_manager
        
        # Simulate problematic data stream
        async def problematic_stream():
            yield {'feature_1': 1.0, 'feature_2': 2.0}  # Good data
            yield {'invalid': 'data'}  # Bad data
            yield {'feature_1': 3.0, 'feature_2': 4.0}  # Good data again
        
        results = []
        async for result in pipeline.process_stream(problematic_stream()):
            results.append(result)
        
        # Should handle good and bad data
        assert len(results) == 3
        
        # Should have both success and error results
        statuses = [r['status'] for r in results]
        assert 'success' in statuses
        assert 'error' in statuses
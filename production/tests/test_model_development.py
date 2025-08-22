import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score

# Import modules under test
from src.model_development.model_building import (
    ModelFactory, ModelBuilderInterface, RandomForestBuilder,
    GradientBoostingBuilder, SVMBuilder
)
from src.model_development.model_training import (
    ModelTrainer, CrossValidationTrainer, HyperparameterTuner
)
from src.model_development.model_evaluation import (
    ModelEvaluator, ClassificationEvaluator, RegressionEvaluator
)
from src.model_development.model_inference import (
    ModelInference, BatchInference, RealTimeInference
)


class TestModelFactory:
    """Test cases for model factory and builders."""
    
    def test_model_factory_create_random_forest(self):
        """Test creating random forest model through factory."""
        factory = ModelFactory()
        model = factory.create_model(
            model_type='random_forest',
            n_estimators=50,
            random_state=42
        )
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_model_factory_create_gradient_boosting(self):
        """Test creating gradient boosting model through factory."""
        factory = ModelFactory()
        model = factory.create_model(
            model_type='gradient_boosting',
            n_estimators=100,
            learning_rate=0.1
        )
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_model_factory_create_svm(self):
        """Test creating SVM model through factory."""
        factory = ModelFactory()
        model = factory.create_model(
            model_type='svm',
            kernel='rbf',
            C=1.0
        )
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_model_factory_invalid_type(self):
        """Test factory with invalid model type."""
        factory = ModelFactory()
        
        with pytest.raises(ValueError):
            factory.create_model(model_type='invalid_model')
    
    def test_random_forest_builder(self):
        """Test RandomForestBuilder directly."""
        builder = RandomForestBuilder()
        model = builder.build_model(n_estimators=25, random_state=42)
        
        assert isinstance(model, RandomForestClassifier)
        assert model.n_estimators == 25
        assert model.random_state == 42
    
    def test_model_builder_interface(self):
        """Test that builders implement the interface correctly."""
        builder = RandomForestBuilder()
        assert hasattr(builder, 'build_model')
        assert callable(builder.build_model)
    
    def test_model_validation(self):
        """Test model validation functionality."""
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10)
        
        # Model should have required methods
        required_methods = ['fit', 'predict']
        for method in required_methods:
            assert hasattr(model, method)
            assert callable(getattr(model, method))


class TestModelTrainer:
    """Test cases for model training functionality."""
    
    def test_model_trainer_basic_training(self, sample_dataframe):
        """Test basic model training."""
        trainer = ModelTrainer()
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10, random_state=42)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        trained_model = trainer.train_model(model, X, y)
        
        assert trained_model is not None
        assert hasattr(trained_model, 'predict')
        
        # Test prediction
        predictions = trained_model.predict(X)
        assert len(predictions) == len(y)
    
    def test_cross_validation_trainer(self, sample_dataframe):
        """Test cross-validation training."""
        cv_trainer = CrossValidationTrainer()
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10, random_state=42)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        cv_results = cv_trainer.train_with_cv(model, X, y, cv_folds=3)
        
        assert 'cv_scores' in cv_results
        assert 'best_model' in cv_results
        assert 'mean_score' in cv_results
        assert 'std_score' in cv_results
        
        assert len(cv_results['cv_scores']) == 3
        assert cv_results['best_model'] is not None
    
    def test_hyperparameter_tuner_grid_search(self, sample_dataframe):
        """Test hyperparameter tuning with grid search."""
        tuner = HyperparameterTuner()
        factory = ModelFactory()
        base_model = factory.create_model('random_forest', random_state=42)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        param_grid = {
            'n_estimators': [5, 10],
            'max_depth': [3, 5]
        }
        
        tuning_results = tuner.tune_hyperparameters(
            base_model, X, y, param_grid, cv=3
        )
        
        assert 'best_model' in tuning_results
        assert 'best_params' in tuning_results
        assert 'best_score' in tuning_results
        assert 'cv_results' in tuning_results
        
        assert tuning_results['best_model'] is not None
        assert isinstance(tuning_results['best_params'], dict)
    
    def test_training_with_validation_split(self, sample_dataframe):
        """Test training with validation split."""
        trainer = ModelTrainer()
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10, random_state=42)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        # Split data manually
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        trained_model = trainer.train_model(model, X_train, y_train)
        
        # Validate on validation set
        val_predictions = trained_model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_predictions)
        
        assert 0 <= val_accuracy <= 1
    
    def test_training_error_handling(self):
        """Test error handling in training."""
        trainer = ModelTrainer()
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10)
        
        # Test with invalid data
        with pytest.raises(ValueError):
            trainer.train_model(model, [], [])
        
        # Test with mismatched X and y lengths
        X = np.array([[1, 2], [3, 4]])
        y = np.array([0])  # Wrong length
        
        with pytest.raises(ValueError):
            trainer.train_model(model, X, y)


class TestModelEvaluator:
    """Test cases for model evaluation functionality."""
    
    def test_classification_evaluator(self, sample_dataframe, sample_trained_model):
        """Test classification evaluation metrics."""
        evaluator = ClassificationEvaluator()
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y_true = sample_dataframe['target']
        
        # Mock predictions
        y_pred = sample_trained_model.predict(X)
        y_pred_proba = sample_trained_model.predict_proba(X)
        
        metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)
        
        assert isinstance(metrics, dict)
        expected_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        for metric in expected_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
            assert 0 <= metrics[metric] <= 1
    
    def test_model_evaluator_with_classification(self, sample_dataframe, sample_trained_model):
        """Test ModelEvaluator with classification evaluator."""
        evaluator = ModelEvaluator(evaluator=ClassificationEvaluator())
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y_true = sample_dataframe['target']
        
        results = evaluator.evaluate_model(sample_trained_model, X, y_true)
        
        assert isinstance(results, dict)
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
    
    def test_confusion_matrix_generation(self, sample_dataframe, sample_trained_model):
        """Test confusion matrix generation."""
        evaluator = ClassificationEvaluator()
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y_true = sample_dataframe['target']
        y_pred = sample_trained_model.predict(X)
        
        # Get confusion matrix
        metrics = evaluator.evaluate(y_true, y_pred)
        
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            assert isinstance(cm, np.ndarray)
            assert cm.shape[0] == cm.shape[1]  # Square matrix
    
    def test_regression_evaluator(self):
        """Test regression evaluation metrics."""
        evaluator = RegressionEvaluator()
        
        # Mock regression data
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
        
        metrics = evaluator.evaluate(y_true, y_pred)
        
        assert isinstance(metrics, dict)
        expected_metrics = ['mse', 'rmse', 'mae', 'r2_score']
        for metric in expected_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
    
    def test_evaluation_with_empty_predictions(self):
        """Test evaluation with empty predictions."""
        evaluator = ClassificationEvaluator()
        
        with pytest.raises(ValueError):
            evaluator.evaluate([], [])
    
    def test_evaluation_metrics_consistency(self, sample_dataframe, sample_trained_model):
        """Test that evaluation metrics are consistent."""
        evaluator = ClassificationEvaluator()
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y_true = sample_dataframe['target']
        y_pred = sample_trained_model.predict(X)
        
        # Run evaluation multiple times
        metrics1 = evaluator.evaluate(y_true, y_pred)
        metrics2 = evaluator.evaluate(y_true, y_pred)
        
        # Results should be identical
        for key in metrics1:
            if key in metrics2:
                assert metrics1[key] == metrics2[key]


class TestModelInference:
    """Test cases for model inference functionality."""
    
    def test_model_inference_predict(self, sample_dataframe, sample_trained_model):
        """Test basic model inference."""
        inference = ModelInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        
        predictions = inference.predict(X)
        
        assert predictions is not None
        assert len(predictions) == len(X)
        assert all(pred in [0, 1] for pred in predictions)  # Binary classification
    
    def test_model_inference_predict_proba(self, sample_dataframe, sample_trained_model):
        """Test probability prediction."""
        inference = ModelInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        
        probabilities = inference.predict_proba(X)
        
        assert probabilities is not None
        assert probabilities.shape[0] == len(X)
        assert probabilities.shape[1] == 2  # Binary classification
        
        # Probabilities should sum to 1
        prob_sums = np.sum(probabilities, axis=1)
        assert np.allclose(prob_sums, 1.0)
    
    def test_batch_inference(self, sample_dataframe, sample_trained_model):
        """Test batch inference functionality."""
        batch_inference = BatchInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        
        # Test batch prediction
        batch_predictions = batch_inference.predict_batch(X, batch_size=20)
        
        assert batch_predictions is not None
        assert len(batch_predictions) == len(X)
    
    def test_real_time_inference(self, sample_dataframe, sample_trained_model):
        """Test real-time inference for single samples."""
        rt_inference = RealTimeInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        single_sample = X.iloc[0:1]
        
        prediction = rt_inference.predict_single(single_sample)
        
        assert prediction is not None
        assert len(prediction) == 1
    
    def test_inference_performance_tracking(self, sample_dataframe, sample_trained_model, performance_timer):
        """Test inference performance tracking."""
        inference = ModelInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        
        performance_timer.start()
        predictions = inference.predict(X)
        elapsed_time = performance_timer.stop()
        
        assert predictions is not None
        # Inference should be fast
        assert elapsed_time < 1.0  # 1 second threshold
    
    def test_inference_with_preprocessed_data(self, sample_trained_model):
        """Test inference with preprocessed data."""
        inference = ModelInference(sample_trained_model)
        
        # Create preprocessed data (scaled, encoded, etc.)
        preprocessed_data = pd.DataFrame({
            'feature_1': [0.5, -0.3, 1.2],
            'feature_2': [0.0, 0.8, -0.5]
        })
        
        predictions = inference.predict(preprocessed_data)
        
        assert predictions is not None
        assert len(predictions) == 3
    
    def test_inference_error_handling(self, sample_trained_model):
        """Test error handling in inference."""
        inference = ModelInference(sample_trained_model)
        
        # Test with wrong feature count
        wrong_features = pd.DataFrame({'wrong_feature': [1, 2, 3]})
        
        with pytest.raises(ValueError):
            inference.predict(wrong_features)
        
        # Test with empty data
        with pytest.raises(ValueError):
            inference.predict(pd.DataFrame())
    
    def test_inference_confidence_scores(self, sample_dataframe, sample_trained_model):
        """Test confidence score calculation."""
        inference = ModelInference(sample_trained_model)
        
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        
        # Get predictions and confidence
        predictions = inference.predict(X)
        probabilities = inference.predict_proba(X)
        
        # Calculate confidence as max probability
        confidence_scores = np.max(probabilities, axis=1)
        
        assert len(confidence_scores) == len(predictions)
        assert all(0.5 <= conf <= 1.0 for conf in confidence_scores)  # Should be > 0.5 for binary


class TestModelPersistence:
    """Test cases for model saving and loading."""
    
    def test_model_saving_and_loading(self, sample_trained_model, test_data_dir):
        """Test saving and loading trained models."""
        model_path = test_data_dir / "test_model.joblib"
        
        # Save model
        joblib.dump(sample_trained_model, model_path)
        
        # Load model
        loaded_model = joblib.load(model_path)
        
        assert loaded_model is not None
        assert hasattr(loaded_model, 'predict')
        assert hasattr(loaded_model, 'predict_proba')
    
    def test_model_versioning(self, sample_trained_model, test_data_dir):
        """Test model versioning functionality."""
        # Save multiple versions
        for version in [1, 2, 3]:
            model_path = test_data_dir / f"model_v{version}.joblib"
            joblib.dump(sample_trained_model, model_path)
            
            assert model_path.exists()
    
    def test_model_metadata_saving(self, sample_trained_model, test_data_dir):
        """Test saving model metadata."""
        import json
        
        model_path = test_data_dir / "model_with_metadata.joblib"
        metadata_path = test_data_dir / "model_metadata.json"
        
        # Save model
        joblib.dump(sample_trained_model, model_path)
        
        # Save metadata
        metadata = {
            'model_type': 'RandomForest',
            'training_date': '2024-01-01',
            'features': ['feature_1', 'feature_2'],
            'performance': {'accuracy': 0.85}
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)
        
        # Load and verify
        with open(metadata_path, 'r') as f:
            loaded_metadata = json.load(f)
        
        assert loaded_metadata == metadata


class TestModelDevelopmentIntegration:
    """Integration tests for model development pipeline."""
    
    def test_end_to_end_model_development(self, sample_dataframe):
        """Test complete model development pipeline."""
        # 1. Prepare data
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        # 2. Build model
        factory = ModelFactory()
        model = factory.create_model('random_forest', n_estimators=10, random_state=42)
        
        # 3. Train model
        trainer = ModelTrainer()
        trained_model = trainer.train_model(model, X, y)
        
        # 4. Evaluate model
        evaluator = ModelEvaluator(evaluator=ClassificationEvaluator())
        evaluation_results = evaluator.evaluate_model(trained_model, X, y)
        
        # 5. Make inference
        inference = ModelInference(trained_model)
        predictions = inference.predict(X)
        
        # Verify pipeline results
        assert trained_model is not None
        assert isinstance(evaluation_results, dict)
        assert 'accuracy' in evaluation_results
        assert predictions is not None
        assert len(predictions) == len(y)
    
    def test_model_comparison_pipeline(self, sample_dataframe):
        """Test comparing multiple models."""
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        factory = ModelFactory()
        trainer = ModelTrainer()
        evaluator = ModelEvaluator(evaluator=ClassificationEvaluator())
        
        models_to_test = ['random_forest', 'gradient_boosting']
        results = {}
        
        for model_type in models_to_test:
            # Build and train model
            model = factory.create_model(model_type, random_state=42)
            trained_model = trainer.train_model(model, X, y)
            
            # Evaluate model
            evaluation = evaluator.evaluate_model(trained_model, X, y)
            results[model_type] = evaluation
        
        # Verify results
        assert len(results) == len(models_to_test)
        for model_type, metrics in results.items():
            assert 'accuracy' in metrics
            assert isinstance(metrics['accuracy'], (int, float))
    
    @pytest.mark.slow
    def test_hyperparameter_optimization_pipeline(self, sample_dataframe):
        """Test hyperparameter optimization pipeline."""
        X = sample_dataframe.drop('target', axis=1).select_dtypes(include=[np.number])
        y = sample_dataframe['target']
        
        factory = ModelFactory()
        tuner = HyperparameterTuner()
        
        # Create base model
        base_model = factory.create_model('random_forest', random_state=42)
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [5, 10],
            'max_depth': [3, None]
        }
        
        # Tune hyperparameters
        tuning_results = tuner.tune_hyperparameters(
            base_model, X, y, param_grid, cv=3
        )
        
        # Evaluate best model
        best_model = tuning_results['best_model']
        evaluator = ModelEvaluator(evaluator=ClassificationEvaluator())
        final_evaluation = evaluator.evaluate_model(best_model, X, y)
        
        assert best_model is not None
        assert isinstance(final_evaluation, dict)
        assert 'accuracy' in final_evaluation
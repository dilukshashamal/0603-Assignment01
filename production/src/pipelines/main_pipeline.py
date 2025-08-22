import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
import pickle
import joblib
from datetime import datetime
import warnings

from ..utils import Timer, performance_monitor
from ..data_processing import (
    DataIngestion, DataSplitter, FeatureScalingPipeline,
    MissingValueHandlingPipeline, OutlierDetectionPipeline
)
from ..model_development import (
    ModelBuildingPipeline, ModelTrainingPipeline, 
    ModelEvaluator, ModelInference
)


class MLPipeline:
    """Complete machine learning pipeline."""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Pipeline components
        self.data_ingestion = None
        self.data_splitter = None
        self.missing_value_handler = None
        self.outlier_detector = None
        self.feature_scaler = None
        self.model_builder = None
        self.model_trainer = None
        self.model_evaluator = None
        self.model_inference = None
        
        # Pipeline state
        self.pipeline_state = {}
        self.trained_models = {}
        self.evaluation_results = {}
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self) -> None:
        """Initialize pipeline components."""
        try:
            # Data processing components
            self.data_ingestion = DataIngestion(
                self.config.get('data_ingestion', {})
            )
            
            self.data_splitter = DataSplitter(
                self.config.get('data_splitting', {})
            )
            
            self.missing_value_handler = MissingValueHandlingPipeline(
                self.config.get('missing_values', {})
            )
            
            self.outlier_detector = OutlierDetectionPipeline(
                self.config.get('outlier_detection', {})
            )
            
            self.feature_scaler = FeatureScalingPipeline(
                self.config.get('feature_scaling', {})
            )
            
            # Model development components
            self.model_builder = ModelBuildingPipeline(
                self.config.get('model_building', {})
            )
            
            self.model_trainer = ModelTrainingPipeline(
                self.config.get('model_training', {})
            )
            
            self.model_evaluator = ModelEvaluator(
                self.config.get('model_evaluation', {})
            )
            
            self.logger.info("Pipeline components initialized successfully")
        
        except Exception as e:
            self.logger.error(f"Error initializing pipeline components: {e}")
            raise
    
    def load_data(self, data_path: str, **kwargs) -> pd.DataFrame:
        self.logger.info(f"Loading data from: {data_path}")
        
        with Timer("Data Loading"):
            data = self.data_ingestion.load_data(data_path, **kwargs)
            
            # Store in pipeline state
            self.pipeline_state['raw_data'] = data
            self.pipeline_state['data_shape'] = data.shape
            
            # Record metrics
            performance_monitor.record_metric('data_samples', len(data))
            performance_monitor.record_metric('data_features', len(data.columns))
        
        self.logger.info(f"Data loaded successfully: {data.shape}")
        return data
    
    def preprocess_data(self, data: pd.DataFrame, 
                       target_column: str,
                       test_size: float = 0.2,
                       handle_missing: bool = True,
                       detect_outliers: bool = True,
                       scale_features: bool = True) -> Dict[str, Any]:
        self.logger.info("Starting data preprocessing")
        
        with Timer("Data Preprocessing"):
            # Separate features and target
            if target_column not in data.columns:
                raise ValueError(f"Target column '{target_column}' not found in data")
            
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Split data
            self.logger.info("Splitting data into train/test sets")
            split_result = self.data_splitter.split_data(X, y, test_size=test_size)
            X_train, X_test, y_train, y_test = split_result
            
            # Handle missing values
            if handle_missing:
                self.logger.info("Handling missing values")
                X_train = self.missing_value_handler.fit_transform(X_train)
                X_test = self.missing_value_handler.transform(X_test)
            
            # Detect and handle outliers
            if detect_outliers:
                self.logger.info("Detecting and handling outliers")
                X_train = self.outlier_detector.fit_transform(X_train)
                # Note: Usually don't remove outliers from test set
                outlier_info = self.outlier_detector.get_outlier_summary()
                self.pipeline_state['outlier_info'] = outlier_info
            
            # Scale features
            if scale_features:
                self.logger.info("Scaling features")
                X_train = self.feature_scaler.fit_transform(X_train)
                X_test = self.feature_scaler.transform(X_test)
            
            # Store preprocessed data
            processed_data = {
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'feature_names': list(X_train.columns),
                'target_name': target_column
            }
            
            # Update pipeline state
            self.pipeline_state.update({
                'preprocessed_data': processed_data,
                'preprocessing_complete': True,
                'train_shape': X_train.shape,
                'test_shape': X_test.shape
            })
            
            # Record metrics
            performance_monitor.record_metric('train_samples', len(X_train))
            performance_monitor.record_metric('test_samples', len(X_test))
            performance_monitor.record_metric('features_after_preprocessing', len(X_train.columns))
        
        self.logger.info("Data preprocessing completed successfully")
        return processed_data
    
    def train_models(self, model_types: List[str], 
                    use_cross_validation: bool = True,
                    hyperparameter_tuning: bool = False) -> Dict[str, Any]:
        if not self.pipeline_state.get('preprocessing_complete', False):
            raise ValueError("Data preprocessing must be completed before training models")
        
        self.logger.info(f"Training models: {model_types}")
        
        # Get preprocessed data
        data = self.pipeline_state['preprocessed_data']
        X_train, y_train = data['X_train'], data['y_train']
        
        trained_models = {}
        
        with Timer("Model Training"):
            for model_type in model_types:
                try:
                    self.logger.info(f"Training {model_type} model")
                    
                    # Build model
                    model = self.model_builder.build_model(model_type)
                    
                    # Configure training
                    training_config = {
                        'use_cross_validation': use_cross_validation,
                        'cv_folds': self.config.get('cv_folds', 5),
                        'scoring': self.config.get('scoring', 'accuracy')
                    }
                    
                    # Hyperparameter tuning
                    if hyperparameter_tuning:
                        param_grid = self.model_builder.get_param_grid(model_type)
                        trained_model = self.model_trainer.train_with_hyperparameter_tuning(
                            model, X_train, y_train, param_grid, **training_config
                        )
                    else:
                        trained_model = self.model_trainer.train_model(
                            model, X_train, y_train, **training_config
                        )
                    
                    trained_models[model_type] = trained_model
                    self.logger.info(f"Successfully trained {model_type}")
                
                except Exception as e:
                    self.logger.error(f"Error training {model_type}: {e}")
                    continue
        
        # Store trained models
        self.trained_models.update(trained_models)
        self.pipeline_state['models_trained'] = list(trained_models.keys())
        
        self.logger.info(f"Training completed for {len(trained_models)} models")
        return trained_models
    
    def evaluate_models(self, models: Optional[Dict[str, Any]] = None) -> Dict[str, Dict]:
        models = models or self.trained_models
        
        if not models:
            raise ValueError("No models available for evaluation")
        
        if not self.pipeline_state.get('preprocessing_complete', False):
            raise ValueError("Data preprocessing must be completed before evaluation")
        
        self.logger.info(f"Evaluating {len(models)} models")
        
        # Get test data
        data = self.pipeline_state['preprocessed_data']
        X_test, y_test = data['X_test'], data['y_test']
        
        evaluation_results = {}
        
        with Timer("Model Evaluation"):
            for model_name, model in models.items():
                try:
                    self.logger.info(f"Evaluating {model_name}")
                    
                    # Determine task type
                    task_type = self._determine_task_type(y_test)
                    
                    # Generate evaluation report
                    report = self.model_evaluator.generate_evaluation_report(
                        model, X_test, y_test, model_name, task_type
                    )
                    
                    evaluation_results[model_name] = report
                    self.logger.info(f"Successfully evaluated {model_name}")
                
                except Exception as e:
                    self.logger.error(f"Error evaluating {model_name}: {e}")
                    continue
        
        # Store evaluation results
        self.evaluation_results.update(evaluation_results)
        self.pipeline_state['models_evaluated'] = list(evaluation_results.keys())
        
        # Compare models
        if len(evaluation_results) > 1:
            reports = list(evaluation_results.values())
            comparison = self.model_evaluator.compare_models(reports)
            self.pipeline_state['model_comparison'] = comparison
            
            self.logger.info("Model comparison:")
            self.logger.info(f"\n{comparison.to_string()}")
        
        self.logger.info(f"Evaluation completed for {len(evaluation_results)} models")
        return evaluation_results
    
    def select_best_model(self, metric: str = 'accuracy') -> Tuple[str, Any]:
        if not self.evaluation_results:
            raise ValueError("No evaluation results available")
        
        # Get model scores
        model_scores = {}
        for model_name, results in self.evaluation_results.items():
            metrics = results.get('metrics', {})
            if metric in metrics:
                model_scores[model_name] = metrics[metric]
        
        if not model_scores:
            raise ValueError(f"Metric '{metric}' not found in evaluation results")
        
        # Select best model (higher is better for most metrics)
        best_model_name = max(model_scores.items(), key=lambda x: x[1])[0]
        best_model = self.trained_models[best_model_name]
        best_score = model_scores[best_model_name]
        
        self.logger.info(f"Best model: {best_model_name} (Score: {best_score:.4f})")
        
        # Store best model info
        self.pipeline_state['best_model'] = {
            'name': best_model_name,
            'model': best_model,
            'score': best_score,
            'metric': metric
        }
        
        return best_model_name, best_model
    
    def create_inference_pipeline(self, model_name: Optional[str] = None) -> ModelInference:
        # Use best model if not specified
        if model_name is None:
            if 'best_model' not in self.pipeline_state:
                self.select_best_model()
            model = self.pipeline_state['best_model']['model']
            model_name = self.pipeline_state['best_model']['name']
        else:
            if model_name not in self.trained_models:
                raise ValueError(f"Model '{model_name}' not found in trained models")
            model = self.trained_models[model_name]
        
        # Create preprocessing pipeline
        from sklearn.pipeline import Pipeline
        preprocessing_steps = []
        
        if self.missing_value_handler and hasattr(self.missing_value_handler, 'get_fitted_pipeline'):
            preprocessing_steps.append(('missing_values', self.missing_value_handler.get_fitted_pipeline()))
        
        if self.feature_scaler and hasattr(self.feature_scaler, 'get_fitted_pipeline'):
            preprocessing_steps.append(('scaling', self.feature_scaler.get_fitted_pipeline()))
        
        preprocessor = Pipeline(preprocessing_steps) if preprocessing_steps else None
        
        # Create inference pipeline
        inference_config = self.config.get('inference', {})
        self.model_inference = ModelInference(
            model=model,
            preprocessor=preprocessor,
            config=inference_config
        )
        
        self.logger.info(f"Inference pipeline created with {model_name} model")
        return self.model_inference
    
    def save_pipeline(self, save_path: str, include_data: bool = False) -> None:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save trained models
        models_path = save_path / "models"
        models_path.mkdir(exist_ok=True)
        
        for model_name, model in self.trained_models.items():
            model_file = models_path / f"{model_name}.joblib"
            joblib.dump(model, model_file)
            self.logger.info(f"Saved {model_name} to {model_file}")
        
        # Save preprocessing components
        preprocessing_path = save_path / "preprocessing"
        preprocessing_path.mkdir(exist_ok=True)
        
        if self.missing_value_handler:
            joblib.dump(self.missing_value_handler, 
                       preprocessing_path / "missing_value_handler.joblib")
        
        if self.feature_scaler:
            joblib.dump(self.feature_scaler, 
                       preprocessing_path / "feature_scaler.joblib")
        
        if self.outlier_detector:
            joblib.dump(self.outlier_detector, 
                       preprocessing_path / "outlier_detector.joblib")
        
        # Save pipeline state and configuration
        state_to_save = self.pipeline_state.copy()
        if not include_data:
            # Remove data from state to reduce file size
            state_to_save.pop('raw_data', None)
            state_to_save.pop('preprocessed_data', None)
        
        import json
        with open(save_path / "pipeline_state.json", 'w') as f:
            json.dump(state_to_save, f, indent=2, default=str)
        
        with open(save_path / "config.json", 'w') as f:
            json.dump(self.config, f, indent=2, default=str)
        
        # Save evaluation results
        with open(save_path / "evaluation_results.json", 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        
        self.logger.info(f"Pipeline saved to {save_path}")
    
    def load_pipeline(self, load_path: str) -> None:
        load_path = Path(load_path)
        
        if not load_path.exists():
            raise FileNotFoundError(f"Pipeline path not found: {load_path}")
        
        # Load configuration
        config_file = load_path / "config.json"
        if config_file.exists():
            import json
            with open(config_file, 'r') as f:
                self.config = json.load(f)
        
        # Reinitialize components with loaded config
        self._initialize_components()
        
        # Load trained models
        models_path = load_path / "models"
        if models_path.exists():
            for model_file in models_path.glob("*.joblib"):
                model_name = model_file.stem
                model = joblib.load(model_file)
                self.trained_models[model_name] = model
                self.logger.info(f"Loaded {model_name} from {model_file}")
        
        # Load preprocessing components
        preprocessing_path = load_path / "preprocessing"
        if preprocessing_path.exists():
            missing_handler_file = preprocessing_path / "missing_value_handler.joblib"
            if missing_handler_file.exists():
                self.missing_value_handler = joblib.load(missing_handler_file)
            
            scaler_file = preprocessing_path / "feature_scaler.joblib"
            if scaler_file.exists():
                self.feature_scaler = joblib.load(scaler_file)
            
            outlier_file = preprocessing_path / "outlier_detector.joblib"
            if outlier_file.exists():
                self.outlier_detector = joblib.load(outlier_file)
        
        # Load pipeline state
        state_file = load_path / "pipeline_state.json"
        if state_file.exists():
            import json
            with open(state_file, 'r') as f:
                self.pipeline_state = json.load(f)
        
        # Load evaluation results
        eval_file = load_path / "evaluation_results.json"
        if eval_file.exists():
            import json
            with open(eval_file, 'r') as f:
                self.evaluation_results = json.load(f)
        
        self.logger.info(f"Pipeline loaded from {load_path}")
    
    def _determine_task_type(self, y: pd.Series) -> str:
        """Determine if task is classification or regression."""
        # Check if target is numeric and has many unique values
        if pd.api.types.is_numeric_dtype(y):
            unique_ratio = y.nunique() / len(y)
            if unique_ratio > 0.1:  # More than 10% unique values suggests regression
                return "regression"
        
        return "classification"
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get comprehensive pipeline summary."""
        summary = {
            'configuration': self.config,
            'pipeline_state': self.pipeline_state,
            'trained_models': list(self.trained_models.keys()),
            'evaluation_results': list(self.evaluation_results.keys()),
            'components': {
                'data_ingestion': self.data_ingestion is not None,
                'data_splitter': self.data_splitter is not None,
                'missing_value_handler': self.missing_value_handler is not None,
                'outlier_detector': self.outlier_detector is not None,
                'feature_scaler': self.feature_scaler is not None,
                'model_builder': self.model_builder is not None,
                'model_trainer': self.model_trainer is not None,
                'model_evaluator': self.model_evaluator is not None,
                'model_inference': self.model_inference is not None
            }
        }
        
        # Add best model info if available
        if 'best_model' in self.pipeline_state:
            summary['best_model'] = {
                'name': self.pipeline_state['best_model']['name'],
                'score': self.pipeline_state['best_model']['score'],
                'metric': self.pipeline_state['best_model']['metric']
            }
        
        return summary


class ChurnPredictionPipeline:
    
    def __init__(self, config_path: str):
        """Initialize with configuration file path."""
        import yaml
        from pathlib import Path
        
        if isinstance(config_path, str):
            config_file = Path(config_path)
            if config_file.exists():
                with open(config_file, 'r') as f:
                    config = yaml.safe_load(f)
            else:
                raise FileNotFoundError(f"Configuration file not found: {config_path}")
        else:
            config = config_path  # Assume it's already a dict
        
        self.pipeline = MLPipeline(config)
        self.config_path = config_path
    
    def fit(self, data_path: str, target_column: str = 'Churn'):
        """Train the pipeline on data."""
        # Load data
        data = self.pipeline.load_data(data_path)
        
        # Encode target column if it's categorical
        if data[target_column].dtype == 'object':
            # Map Yes/No to 1/0
            if set(data[target_column].unique()) == {'Yes', 'No'}:
                data[target_column] = data[target_column].map({'Yes': 1, 'No': 0})
            elif set(data[target_column].unique()) == {'True', 'False'}:
                data[target_column] = data[target_column].map({'True': 1, 'False': 0})
            else:
                # Use label encoding for other categorical targets
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                data[target_column] = le.fit_transform(data[target_column])
        
        # Preprocess data
        processed_data = self.pipeline.preprocess_data(
            data, 
            target_column=target_column,
            test_size=self.pipeline.config.get('data_processing', {}).get('test_size', 0.2),
            handle_missing=True,
            detect_outliers=True,
            scale_features=True
        )
        
        # Get enabled models from config
        enabled_models = self.pipeline.config.get('models', {}).get('enabled_models', ['random_forest'])
        
        # Train models
        trained_models = self.pipeline.train_models(
            model_types=enabled_models,
            use_cross_validation=True,
            hyperparameter_tuning=self.pipeline.config.get('training', {}).get('hyperparameter_tuning', {}).get('enabled', False)
        )
        
        # Evaluate models
        evaluation_results = self.pipeline.evaluate_models(trained_models)
        
        # Select best model
        scoring_metric = self.pipeline.config.get('training', {}).get('hyperparameter_tuning', {}).get('scoring', 'f1_score')
        self.pipeline.select_best_model(metric=scoring_metric)
        
        return self
    
    def predict(self, data_path: str):
        """Make predictions on new data."""
        # Load new data
        new_data = self.pipeline.load_data(data_path)
        
        # Create inference pipeline if not exists
        if not self.pipeline.model_inference:
            self.pipeline.create_inference_pipeline()
        
        # Make predictions
        predictions = self.pipeline.model_inference.predict(new_data)
        probabilities = self.pipeline.model_inference.predict_proba(new_data)
        
        return {
            'predictions': predictions,
            'probabilities': probabilities[:, 1] if len(probabilities.shape) > 1 else probabilities
        }
    
    def evaluate(self, data_path: str, target_column: str = 'Churn'):
        """Evaluate the pipeline on test data."""
        # Load test data
        test_data = self.pipeline.load_data(data_path)
        
        if target_column not in test_data.columns:
            raise ValueError(f"Target column '{target_column}' not found in test data")
        
        X_test = test_data.drop(columns=[target_column])
        y_test = test_data[target_column]
        
        # Get best model
        if 'best_model' not in self.pipeline.pipeline_state:
            raise ValueError("No trained model available. Please train the pipeline first.")
        
        best_model = self.pipeline.pipeline_state['best_model']['model']
        
        # Preprocess test data using fitted preprocessors
        if self.pipeline.missing_value_handler:
            X_test = self.pipeline.missing_value_handler.transform(X_test)
        if self.pipeline.feature_scaler:
            X_test = self.pipeline.feature_scaler.transform(X_test)
        
        # Evaluate
        task_type = self.pipeline._determine_task_type(y_test)
        report = self.pipeline.model_evaluator.generate_evaluation_report(
            best_model, X_test, y_test, 
            self.pipeline.pipeline_state['best_model']['name'], 
            task_type
        )
        
        return report.get('metrics', {})
    
    def save(self, save_path: str):
        """Save the trained pipeline."""
        import pickle
        from pathlib import Path
        
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save the entire pipeline
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, load_path: str):
        """Load a trained pipeline."""
        import pickle
        
        with open(load_path, 'rb') as f:
            pipeline = pickle.load(f)
        
        return pipeline


def create_ml_pipeline(config: Optional[Dict] = None) -> MLPipeline:
    return MLPipeline(config)
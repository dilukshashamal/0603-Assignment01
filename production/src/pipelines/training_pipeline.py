import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json

from ..model_development.model_building import ModelFactory, ModelBuilderInterface
from ..model_development.model_training import ModelTrainer, CrossValidationTrainer
from ..model_development.model_evaluation import ModelEvaluator, ClassificationEvaluator
from ..data_processing.data_splitter import DataSplitter, StratifiedSplitStrategy
from ..utils.config import ConfigManager
from ..utils.helpers import log_performance, validate_dataframe, create_directory_if_not_exists


class TrainingPipelineInterface(ABC):
    """Abstract interface for model training pipelines."""
    
    @abstractmethod
    def run_training_pipeline(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Execute the complete model training pipeline."""
        pass
    
    @abstractmethod
    def validate_training_pipeline(self) -> bool:
        """Validate training pipeline configuration and components."""
        pass


class ModelTrainingOrchestrator(TrainingPipelineInterface):
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigManager(config_path)
        self.training_config = self.config_manager.get_training_config()
        
        # Initialize pipeline components
        self._initialize_components()
        
        # Training execution state
        self.training_state = {
            'models': {},
            'evaluation_results': {},
            'best_model': None,
            'training_metadata': {},
            'model_versions': []
        }
        
        # Model storage paths
        self.model_dir = Path("models")
        self.logs_dir = Path("logs")
        self._setup_directories()
    
    def _initialize_components(self) -> None:
        """Initialize all training pipeline components based on configuration."""
        try:
            # Model factory
            self.model_factory = ModelFactory()
            
            # Model trainer
            self.model_trainer = ModelTrainer()
            
            # Cross-validation trainer
            self.cv_trainer = CrossValidationTrainer()
            
            # Model evaluator
            self.model_evaluator = ModelEvaluator(
                evaluator=ClassificationEvaluator()
            )
            
            # Data splitter for training
            self.data_splitter = DataSplitter(
                strategy=StratifiedSplitStrategy()
            )
            
            self.logger.info("Training pipeline components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize training pipeline components: {str(e)}")
            raise
    
    def _setup_directories(self) -> None:
        """Setup required directories for model storage and logging."""
        try:
            create_directory_if_not_exists(self.model_dir)
            create_directory_if_not_exists(self.logs_dir)
            create_directory_if_not_exists(self.model_dir / "experiments")
            create_directory_if_not_exists(self.model_dir / "production")
            
        except Exception as e:
            self.logger.error(f"Failed to setup directories: {str(e)}")
            raise
    
    @log_performance
    def run_training_pipeline(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        try:
            self.logger.info("Starting model training pipeline execution")
            
            # Validate input data
            validate_dataframe(data, "Training data validation")
            
            # Step 1: Data Preparation
            self.logger.info("Step 1: Data preparation")
            prepared_data = self._prepare_training_data(data, **kwargs)
            
            # Step 2: Model Configuration
            self.logger.info("Step 2: Model configuration")
            model_configs = self._configure_models(**kwargs)
            
            # Step 3: Model Training
            self.logger.info("Step 3: Model training")
            trained_models = self._train_models(prepared_data, model_configs, **kwargs)
            
            # Step 4: Model Evaluation
            self.logger.info("Step 4: Model evaluation")
            evaluation_results = self._evaluate_models(trained_models, prepared_data, **kwargs)
            
            # Step 5: Model Selection
            self.logger.info("Step 5: Model selection")
            best_model = self._select_best_model(evaluation_results, **kwargs)
            
            # Step 6: Model Persistence
            self.logger.info("Step 6: Model persistence")
            model_paths = self._persist_models(trained_models, best_model, **kwargs)
            
            # Step 7: Generate Training Report
            self.logger.info("Step 7: Generate training report")
            training_report = self._generate_training_report(
                trained_models, evaluation_results, best_model, **kwargs
            )
            
            # Update training state
            self.training_state.update({
                'models': trained_models,
                'evaluation_results': evaluation_results,
                'best_model': best_model,
                'model_paths': model_paths,
                'training_report': training_report
            })
            
            self.logger.info("Model training pipeline execution completed successfully")
            
            return {
                'trained_models': trained_models,
                'evaluation_results': evaluation_results,
                'best_model': best_model,
                'model_paths': model_paths,
                'training_report': training_report,
                'pipeline_state': self.training_state
            }
            
        except Exception as e:
            self.logger.error(f"Training pipeline execution failed: {str(e)}")
            raise RuntimeError(f"Training pipeline execution failed: {str(e)}")
    
    def _prepare_training_data(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Prepare data for model training."""
        try:
            target_column = kwargs.get('target_column', 'target')
            test_size = kwargs.get('test_size', 0.2)
            val_size = kwargs.get('val_size', 0.2)
            
            # Split data
            data_splits = self.data_splitter.split_data(
                data, 
                target_column=target_column,
                test_size=test_size,
                val_size=val_size
            )
            
            # Prepare feature and target arrays
            prepared_data = {}
            for split_name, split_data in data_splits.items():
                X = split_data.drop(columns=[target_column])
                y = split_data[target_column]
                prepared_data[f'X_{split_name}'] = X
                prepared_data[f'y_{split_name}'] = y
            
            prepared_data['feature_names'] = X.columns.tolist()
            prepared_data['target_name'] = target_column
            
            self.logger.info(f"Data prepared with {len(data_splits)} splits")
            return prepared_data
            
        except Exception as e:
            self.logger.error(f"Data preparation failed: {str(e)}")
            raise
    
    def _configure_models(self, **kwargs) -> List[Dict[str, Any]]:
        """Configure models for training based on parameters."""
        try:
            model_types = kwargs.get('model_types', ['random_forest', 'gradient_boosting', 'svm'])
            
            model_configs = []
            for model_type in model_types:
                config = {
                    'model_type': model_type,
                    'hyperparameters': self.training_config.get(
                        f'{model_type}_params', {}
                    ),
                    'name': f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                }
                model_configs.append(config)
            
            self.logger.info(f"Configured {len(model_configs)} models for training")
            return model_configs
            
        except Exception as e:
            self.logger.error(f"Model configuration failed: {str(e)}")
            raise
    
    def _train_models(self, prepared_data: Dict[str, Any], 
                     model_configs: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Train multiple models with different configurations."""
        try:
            trained_models = {}
            use_cross_validation = kwargs.get('use_cross_validation', True)
            
            X_train = prepared_data['X_train']
            y_train = prepared_data['y_train']
            
            for config in model_configs:
                model_name = config['name']
                model_type = config['model_type']
                hyperparameters = config['hyperparameters']
                
                self.logger.info(f"Training model: {model_name}")
                
                # Build model
                model = self.model_factory.create_model(
                    model_type=model_type,
                    **hyperparameters
                )
                
                # Train model
                if use_cross_validation:
                    # Cross-validation training
                    cv_results = self.cv_trainer.train_with_cv(
                        model, X_train, y_train,
                        cv_folds=kwargs.get('cv_folds', 5)
                    )
                    trained_model = cv_results['best_model']
                    cv_scores = cv_results['cv_scores']
                else:
                    # Simple training
                    trained_model = self.model_trainer.train_model(
                        model, X_train, y_train
                    )
                    cv_scores = None
                
                trained_models[model_name] = {
                    'model': trained_model,
                    'config': config,
                    'cv_scores': cv_scores,
                    'training_time': datetime.now().isoformat()
                }
            
            self.logger.info(f"Successfully trained {len(trained_models)} models")
            return trained_models
            
        except Exception as e:
            self.logger.error(f"Model training failed: {str(e)}")
            raise
    
    def _evaluate_models(self, trained_models: Dict[str, Any], 
                        prepared_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate all trained models."""
        try:
            evaluation_results = {}
            
            X_test = prepared_data['X_test']
            y_test = prepared_data['y_test']
            X_val = prepared_data.get('X_val')
            y_val = prepared_data.get('y_val')
            
            for model_name, model_info in trained_models.items():
                model = model_info['model']
                
                self.logger.info(f"Evaluating model: {model_name}")
                
                # Test set evaluation
                test_results = self.model_evaluator.evaluate_model(
                    model, X_test, y_test
                )
                
                # Validation set evaluation (if available)
                val_results = None
                if X_val is not None and y_val is not None:
                    val_results = self.model_evaluator.evaluate_model(
                        model, X_val, y_val
                    )
                
                evaluation_results[model_name] = {
                    'test_results': test_results,
                    'val_results': val_results,
                    'cv_scores': model_info.get('cv_scores'),
                    'evaluation_time': datetime.now().isoformat()
                }
            
            self.logger.info(f"Successfully evaluated {len(evaluation_results)} models")
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {str(e)}")
            raise
    
    def _select_best_model(self, evaluation_results: Dict[str, Any], **kwargs) -> str:
        """Select the best performing model based on evaluation metrics."""
        try:
            selection_metric = kwargs.get('selection_metric', 'f1_score')
            
            best_model_name = None
            best_score = -float('inf')
            
            for model_name, results in evaluation_results.items():
                test_results = results['test_results']
                
                if selection_metric in test_results:
                    score = test_results[selection_metric]
                    if score > best_score:
                        best_score = score
                        best_model_name = model_name
            
            if best_model_name is None:
                raise ValueError(f"No model found with metric: {selection_metric}")
            
            self.logger.info(f"Best model selected: {best_model_name} with {selection_metric}: {best_score}")
            return best_model_name
            
        except Exception as e:
            self.logger.error(f"Model selection failed: {str(e)}")
            raise
    
    def _persist_models(self, trained_models: Dict[str, Any], 
                       best_model_name: str, **kwargs) -> Dict[str, str]:
        """Persist trained models to disk."""
        try:
            model_paths = {}
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save all models
            for model_name, model_info in trained_models.items():
                model = model_info['model']
                
                # Save to experiments directory
                experiment_path = self.model_dir / "experiments" / f"{model_name}_{timestamp}.joblib"
                joblib.dump(model, experiment_path)
                model_paths[model_name] = str(experiment_path)
                
                # If this is the best model, also save to production directory
                if model_name == best_model_name:
                    production_path = self.model_dir / "production" / "best_model.joblib"
                    joblib.dump(model, production_path)
                    model_paths[f"{model_name}_production"] = str(production_path)
            
            # Save model metadata
            metadata_path = self.model_dir / "experiments" / f"training_metadata_{timestamp}.json"
            metadata = {
                'trained_models': list(trained_models.keys()),
                'best_model': best_model_name,
                'training_timestamp': timestamp,
                'model_paths': model_paths
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.logger.info(f"Models persisted successfully. Best model: {best_model_name}")
            return model_paths
            
        except Exception as e:
            self.logger.error(f"Model persistence failed: {str(e)}")
            raise
    
    def _generate_training_report(self, trained_models: Dict[str, Any],
                                 evaluation_results: Dict[str, Any],
                                 best_model_name: str, **kwargs) -> Dict[str, Any]:
        """Generate comprehensive training report."""
        try:
            report = {
                'training_summary': {
                    'total_models_trained': len(trained_models),
                    'best_model': best_model_name,
                    'training_timestamp': datetime.now().isoformat()
                },
                'model_performance': {},
                'best_model_details': {}
            }
            
            # Performance summary for all models
            for model_name, results in evaluation_results.items():
                test_results = results['test_results']
                report['model_performance'][model_name] = {
                    'accuracy': test_results.get('accuracy', 'N/A'),
                    'precision': test_results.get('precision', 'N/A'),
                    'recall': test_results.get('recall', 'N/A'),
                    'f1_score': test_results.get('f1_score', 'N/A')
                }
            
            # Best model details
            if best_model_name in evaluation_results:
                best_results = evaluation_results[best_model_name]
                report['best_model_details'] = {
                    'model_name': best_model_name,
                    'test_performance': best_results['test_results'],
                    'validation_performance': best_results.get('val_results'),
                    'cross_validation_scores': best_results.get('cv_scores')
                }
            
            # Save report
            report_path = self.logs_dir / f"training_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            
            self.logger.info(f"Training report generated: {report_path}")
            return report
            
        except Exception as e:
            self.logger.error(f"Training report generation failed: {str(e)}")
            return {}
    
    def validate_training_pipeline(self) -> bool:
        try:
            # Validate configuration
            if not self.training_config:
                self.logger.error("Training configuration is missing")
                return False
            
            # Validate components
            required_components = [
                'model_factory', 'model_trainer', 'cv_trainer',
                'model_evaluator', 'data_splitter'
            ]
            
            for component in required_components:
                if not hasattr(self, component):
                    self.logger.error(f"Required component {component} is missing")
                    return False
            
            # Validate directories
            if not self.model_dir.exists() or not self.logs_dir.exists():
                self.logger.error("Required directories are missing")
                return False
            
            self.logger.info("Training pipeline validation successful")
            return True
            
        except Exception as e:
            self.logger.error(f"Training pipeline validation failed: {str(e)}")
            return False
    
    def get_training_state(self) -> Dict[str, Any]:
        """Get current training pipeline state."""
        return self.training_state.copy()
    
    def reset_training_state(self) -> None:
        """Reset training pipeline state."""
        self.training_state = {
            'models': {},
            'evaluation_results': {},
            'best_model': None,
            'training_metadata': {},
            'model_versions': []
        }
        self.logger.info("Training pipeline state reset")


class HyperparameterTuningPipeline(TrainingPipelineInterface):
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize hyperparameter tuning pipeline."""
        self.logger = logging.getLogger(__name__)
        self.base_trainer = ModelTrainingOrchestrator(config_path)
        
        # Tuning specific attributes
        self.tuning_results = {}
        self.best_hyperparameters = {}
    
    def run_training_pipeline(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        try:
            # Add hyperparameter tuning logic here
            tuning_method = kwargs.get('tuning_method', 'grid_search')
            
            if tuning_method == 'grid_search':
                results = self._grid_search_tuning(data, **kwargs)
            elif tuning_method == 'random_search':
                results = self._random_search_tuning(data, **kwargs)
            else:
                # Fall back to base training
                results = self.base_trainer.run_training_pipeline(data, **kwargs)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Hyperparameter tuning pipeline failed: {str(e)}")
            raise
    
    def _grid_search_tuning(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Perform grid search hyperparameter tuning."""
        # Implementation for grid search tuning
        self.logger.info("Starting grid search hyperparameter tuning")
        
        # For now, delegate to base trainer
        # TODO: Implement actual grid search logic
        return self.base_trainer.run_training_pipeline(data, **kwargs)
    
    def _random_search_tuning(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Perform random search hyperparameter tuning."""
        # Implementation for random search tuning
        self.logger.info("Starting random search hyperparameter tuning")
        
        # For now, delegate to base trainer
        # TODO: Implement actual random search logic
        return self.base_trainer.run_training_pipeline(data, **kwargs)
    
    def validate_training_pipeline(self) -> bool:
        """Validate hyperparameter tuning pipeline."""
        return self.base_trainer.validate_training_pipeline()


# Factory for creating training pipelines
class TrainingPipelineFactory:
    """Factory class for creating different types of training pipelines."""
    
    @staticmethod
    def create_pipeline(pipeline_type: str, config_path: Optional[str] = None) -> TrainingPipelineInterface:
        pipeline_types = {
            'standard': ModelTrainingOrchestrator,
            'hyperparameter_tuning': HyperparameterTuningPipeline
        }
        
        if pipeline_type not in pipeline_types:
            raise ValueError(f"Unsupported pipeline type: {pipeline_type}")
        
        return pipeline_types[pipeline_type](config_path)


if __name__ == "__main__":
    # Example usage
    pipeline = TrainingPipelineFactory.create_pipeline('standard')
    
    if pipeline.validate_training_pipeline():
        print("Training pipeline validation successful!")
    else:
        print("Training pipeline validation failed!")

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any, Callable
from abc import ABC, abstractmethod
from sklearn.model_selection import (
    cross_val_score, GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, KFold, train_test_split
)
from sklearn.metrics import make_scorer, accuracy_score, f1_score, roc_auc_score

from ..utils import Timer, performance_monitor


class BaseModelTrainer(ABC):
    """Abstract base class for model trainers."""
    
    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> Any:
        """Train the model."""
        pass
    
    @abstractmethod
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict[str, Any]:
        """Perform cross-validation."""
        pass


class BasicModelTrainer(BaseModelTrainer):
    
    def __init__(self, model=None, config: Optional[Dict] = None):
        self.model = model
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.training_history_ = {}
        self.is_fitted_ = False
    
    def train(self, X: pd.DataFrame, y: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, 
              y_val: Optional[pd.Series] = None, **kwargs) -> Any:
        self.logger.info(f"Training {type(self.model).__name__}")
        
        with Timer("Model Training"):
            # Create validation split if not provided
            if X_val is None or y_val is None:
                test_size = self.config.get('validation_size', 0.2)
                random_state = self.config.get('random_state', 42)
                stratify = y if self.config.get('stratify', True) else None
                
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=test_size, random_state=random_state, 
                    stratify=stratify
                )
            else:
                X_train, y_train = X, y
            
            # Train the model
            self.model.fit(X_train, y_train)
            self.is_fitted_ = True
            
            # Store training information
            self.training_history_.update({
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'features': list(X_train.columns),
                'model_parameters': getattr(self.model, 'get_params', lambda: {})()
            })
            
            # Calculate training score
            if hasattr(self.model, 'score'):
                train_score = self.model.score(X_train, y_train)
                val_score = self.model.score(X_val, y_val)
                
                self.training_history_.update({
                    'train_score': train_score,
                    'validation_score': val_score
                })
                
                self.logger.info(f"Training score: {train_score:.4f}")
                self.logger.info(f"Validation score: {val_score:.4f}")
            
            # Record performance metrics
            performance_monitor.record_metric('model_type', type(self.model).__name__)
            performance_monitor.record_metric('training_samples', len(X_train))
            performance_monitor.record_metric('validation_samples', len(X_val))
        
        self.logger.info("Model training completed")
        return self.model
    
    def train_model(self, model, X: pd.DataFrame, y: pd.Series, **kwargs) -> Any:
        """Backward compatibility method - train a different model."""
        original_model = self.model
        self.model = model
        result = self.train(X, y, **kwargs)
        self.model = original_model  # Restore original
        return result
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                      cv: int = 5, scoring: str = 'accuracy', **kwargs) -> Dict[str, Any]:

        self.logger.info(f"Performing {cv}-fold cross-validation")
        
        with Timer("Cross-Validation"):
            # Setup cross-validation
            if self.config.get('stratify', True) and len(np.unique(y)) > 1:
                cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, 
                                            random_state=self.config.get('random_state', 42))
            else:
                cv_splitter = KFold(n_splits=cv, shuffle=True,
                                  random_state=self.config.get('random_state', 42))
            
            # Perform cross-validation
            scores = cross_val_score(self.model, X, y, cv=cv_splitter, 
                                   scoring=scoring, n_jobs=self.config.get('n_jobs', -1))
            
            cv_results = {
                'scores': scores,
                'mean_score': scores.mean(),
                'std_score': scores.std(),
                'scoring_metric': scoring,
                'cv_folds': cv
            }
            
            self.logger.info(f"Cross-validation {scoring}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return cv_results


class HyperparameterTuner(BaseModelTrainer):
    """Hyperparameter tuning using GridSearch or RandomSearch."""
    
    def __init__(self, model=None, param_grid: Dict[str, List] = None, 
                 config: Optional[Dict] = None):
        self.model = model
        self.param_grid = param_grid or {}
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.best_model_ = None
        self.best_params_ = None
        self.tuning_results_ = {}
    
    def train(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> Any:
        search_method = self.config.get('search_method', 'grid')
        cv = self.config.get('cv', 5)
        scoring = self.config.get('scoring', 'accuracy')
        n_jobs = self.config.get('n_jobs', -1)
        
        self.logger.info(f"Starting hyperparameter tuning using {search_method} search")
        
        with Timer("Hyperparameter Tuning"):
            # Setup cross-validation
            if self.config.get('stratify', True) and len(np.unique(y)) > 1:
                cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True,
                                            random_state=self.config.get('random_state', 42))
            else:
                cv_splitter = KFold(n_splits=cv, shuffle=True,
                                  random_state=self.config.get('random_state', 42))
            
            # Choose search method
            if search_method == 'grid':
                search = GridSearchCV(
                    estimator=self.model,
                    param_grid=self.param_grid,
                    cv=cv_splitter,
                    scoring=scoring,
                    n_jobs=n_jobs,
                    verbose=self.config.get('verbose', 0)
                )
            
            elif search_method == 'random':
                n_iter = self.config.get('n_iter', 100)
                search = RandomizedSearchCV(
                    estimator=self.model,
                    param_distributions=self.param_grid,
                    n_iter=n_iter,
                    cv=cv_splitter,
                    scoring=scoring,
                    n_jobs=n_jobs,
                    random_state=self.config.get('random_state', 42),
                    verbose=self.config.get('verbose', 0)
                )
            else:
                raise ValueError(f"Unknown search method: {search_method}")
            
            # Perform search
            search.fit(X, y)
            
            # Store results
            self.best_model_ = search.best_estimator_
            self.best_params_ = search.best_params_
            self.tuning_results_ = {
                'best_score': search.best_score_,
                'best_params': search.best_params_,
                'cv_results': search.cv_results_,
                'search_method': search_method,
                'scoring_metric': scoring
            }
            
            self.logger.info(f"Best {scoring}: {search.best_score_:.4f}")
            self.logger.info(f"Best parameters: {search.best_params_}")
            
            # Record performance metrics
            performance_monitor.record_metric('tuning_method', search_method)
            performance_monitor.record_metric('best_score', search.best_score_)
            performance_monitor.record_metric('best_params', search.best_params_)
        
        return self.best_model_
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict[str, Any]:
        """Cross-validate the best model."""
        if self.best_model_ is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        trainer = BasicModelTrainer(self.best_model_, self.config)
        return trainer.cross_validate(X, y, **kwargs)


class ModelTrainingPipeline:
    """Comprehensive model training pipeline."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize training pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.trained_models_ = {}
        self.training_results_ = {}
        self.best_model_ = None
        self.best_score_ = None
    
    def train_model(self, model, X: pd.DataFrame, y: pd.Series, **kwargs) -> Any:
        # Use basic trainer
        trainer = BasicModelTrainer(model, self.config)
        trained_model = trainer.train(X, y)
        
        # Store as best model if it's the first/best
        if self.best_model_ is None:
            self.best_model_ = trained_model
        
        return trained_model
    
    def train_with_hyperparameter_tuning(self, model, X: pd.DataFrame, y: pd.Series, 
                                       param_grid: Dict[str, List], **kwargs) -> Any:
        # Use hyperparameter tuner
        tuning_config = self.config.copy()
        tuning_config.update(kwargs)
        
        trainer = HyperparameterTuner(model, param_grid, tuning_config)
        trained_model = trainer.train(X, y)
        
        # Store as best model
        self.best_model_ = trained_model
        return trained_model
    
    def train_single_model(self, model, X: pd.DataFrame, y: pd.Series,
                          model_name: str, param_grid: Optional[Dict] = None) -> Dict[str, Any]:
        self.logger.info(f"Training model: {model_name}")
        
        # Determine training approach
        if param_grid and self.config.get('hyperparameter_tuning', True):
            # Use hyperparameter tuning
            trainer = HyperparameterTuner(model, param_grid, self.config)
        else:
            # Use basic training
            trainer = BasicModelTrainer(model, self.config)
        
        # Train the model
        trained_model = trainer.train(X, y)
        
        # Perform cross-validation
        cv_results = trainer.cross_validate(X, y, 
                                           cv=self.config.get('cv', 5),
                                           scoring=self.config.get('scoring', 'accuracy'))
        
        # Store results
        results = {
            'model': trained_model,
            'trainer': trainer,
            'cv_results': cv_results,
            'model_name': model_name
        }
        
        self.trained_models_[model_name] = trained_model
        self.training_results_[model_name] = results
        
        # Update best model
        mean_score = cv_results['mean_score']
        if self.best_score_ is None or mean_score > self.best_score_:
            self.best_model_ = trained_model
            self.best_score_ = mean_score
            self.logger.info(f"New best model: {model_name} (score: {mean_score:.4f})")
        
        return results
    
    def train_multiple_models(self, models_config: Dict[str, Dict]) -> Dict[str, Any]:
        self.logger.info(f"Training {len(models_config)} models")
        
        for model_name, config in models_config.items():
            try:
                model = config['model']
                param_grid = config.get('param_grid', None)
                
                # Note: X and y should be passed to this method
                # This is a simplified version - in practice, you'd pass X, y here
                self.logger.info(f"Model {model_name} configured for training")
                
            except Exception as e:
                self.logger.error(f"Failed to train model {model_name}: {e}")
                continue
        
        return self.training_results_
    
    def get_best_model(self) -> Tuple[Any, float]:
        if self.best_model_ is None:
            raise ValueError("No models have been trained yet")
        
        return self.best_model_, self.best_score_
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of all training results."""
        summary = {
            'models_trained': list(self.trained_models_.keys()),
            'best_model': None,
            'best_score': self.best_score_,
            'model_scores': {}
        }
        
        # Find best model name
        for name, results in self.training_results_.items():
            score = results['cv_results']['mean_score']
            summary['model_scores'][name] = score
            
            if score == self.best_score_:
                summary['best_model'] = name
        
        return summary


def create_model_trainer(training_type: str = 'basic', 
                        config: Optional[Dict] = None) -> ModelTrainingPipeline:
    if config is None:
        config = {}
    
    config['hyperparameter_tuning'] = training_type == 'tuned'
    return ModelTrainingPipeline(config)


# Aliases for backward compatibility
ModelTrainer = BasicModelTrainer
CrossValidationTrainer = BasicModelTrainer
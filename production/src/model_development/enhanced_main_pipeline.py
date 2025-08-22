#!/usr/bin/env python3
"""
Enhanced Main Pipeline with Advanced ML Techniques
Integrates all advanced features: imbalance handling, ensemble techniques, 
feature engineering, and pipeline optimization
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
import logging
import joblib
from pathlib import Path
import yaml
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Import our advanced modules
from .advanced_imbalance_handling import AdvancedImbalanceHandler
from .advanced_ensemble_techniques import (
    StackingEnsemble, AdvancedVotingClassifier, ModelBlender, 
    create_advanced_ensemble
)
from .advanced_feature_engineering import (
    TemporalFeatureExtractor, InteractionFeatureCreator, 
    DomainSpecificFeatureEngineer, AdvancedFeatureSelector,
    create_advanced_feature_pipeline
)
from .pipeline_optimization import (
    OptimizedPipeline, PerformanceProfiler, MemoryOptimizer,
    ParallelProcessor, CacheManager, create_optimized_pipeline
)


class EnhancedChurnPredictionPipeline:
    """
    Enhanced churn prediction pipeline with advanced ML techniques.
    """
    
    def __init__(self, config_path: str = None, config: Dict[str, Any] = None):
        """
        Initialize enhanced churn prediction pipeline.
        
        Args:
            config_path: Path to configuration file
            config: Configuration dictionary (overrides config_path)
        """
        self.config = self._load_config(config_path, config)
        self.logger = self._setup_logging()
        
        # Initialize components
        self.performance_profiler = PerformanceProfiler(
            enable_profiling=self.config.get('enable_profiling', True)
        )
        self.memory_optimizer = MemoryOptimizer(
            enable_optimization=self.config.get('enable_memory_optimization', True)
        )
        self.parallel_processor = ParallelProcessor(
            n_jobs=self.config.get('n_jobs', -1)
        )
        self.cache_manager = CacheManager(
            cache_dir=self.config.get('cache_dir', 'cache'),
            enable_cache=self.config.get('enable_cache', True)
        )
        
        # Pipeline components
        self.imbalance_handler = None
        self.feature_pipeline = None
        self.ensemble_models = None
        self.main_pipeline = None
        self.label_encoder = LabelEncoder()
        
        # Results tracking
        self.training_results = {}
        self.evaluation_results = {}
        
        self.logger.info("Enhanced churn prediction pipeline initialized")
    
    def _load_config(self, config_path: str = None, 
                    config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Load configuration from file or dictionary."""
        if config is not None:
            return config
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        
        # Default configuration
        return {
            'enable_profiling': True,
            'enable_memory_optimization': True,
            'enable_cache': True,
            'n_jobs': -1,
            'imbalance_handling': {
                'use_smote': True,
                'use_cost_sensitive': True,
                'use_ensemble_balancing': True
            },
            'feature_engineering': {
                'use_temporal_features': True,
                'use_domain_features': True,
                'use_interaction_features': True,
                'use_feature_selection': True,
                'max_interactions': 30,
                'k_features': 50
            },
            'ensemble': {
                'use_stacking': True,
                'use_voting': True,
                'use_blending': True,
                'cv_folds': 5
            },
            'model': {
                'test_size': 0.2,
                'random_state': 42,
                'cv_folds': 5
            }
        }
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    @property
    def profile_function(self):
        """Get profiling decorator."""
        return self.performance_profiler.profile_function
    
    def prepare_data(self, data: pd.DataFrame, 
                    target_column: str = 'Churn') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for training/prediction.
        
        Args:
            data: Input data
            target_column: Name of target column
            
        Returns:
            Features and target
        """
        @self.profile_function('data_preparation')
        def _prepare():
            self.logger.info("Starting data preparation")
            
            # Optimize memory usage
            data_optimized = self.memory_optimizer.optimize_dataframe(data)
            
            # Separate features and target
            if target_column in data_optimized.columns:
                X = data_optimized.drop(columns=[target_column])
                y = data_optimized[target_column]
                
                # Encode target if needed
                if y.dtype == 'object':
                    y = self.label_encoder.fit_transform(y)
                    y = pd.Series(y, index=X.index, name=target_column)
            else:
                X = data_optimized
                y = None
            
            # Handle missing values in features
            X = self._handle_missing_values(X)
            
            self.logger.info(f"Data preparation completed. Shape: {X.shape}")
            return X, y
        
        return _prepare()
    
    def _handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in features."""
        try:
            # Numeric columns: fill with median
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
            
            # Categorical columns: fill with mode
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns
            for col in categorical_cols:
                mode_value = X[col].mode()
                if len(mode_value) > 0:
                    X[col] = X[col].fillna(mode_value.iloc[0])
                else:
                    X[col] = X[col].fillna('Unknown')
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error handling missing values: {e}")
            return X.fillna(0)  # Fallback
    
    def build_pipeline(self, X: pd.DataFrame, y: pd.Series = None):
        """
        Build the complete ML pipeline with advanced features.
        
        Args:
            X: Feature matrix
            y: Target vector
        """
        @self.profile_function('pipeline_building')
        def _build():
            self.logger.info("Building advanced ML pipeline")
            
            # 1. Initialize imbalance handler
            if self.config.get('imbalance_handling', {}).get('use_smote', True) and y is not None:
                self.imbalance_handler = AdvancedImbalanceHandler(
                    sampling_strategies=self.config.get('imbalance_handling', {})
                )
                self.logger.info("Imbalance handler initialized")
            
            # 2. Create feature engineering pipeline
            feature_config = self.config.get('feature_engineering', {})
            
            # Identify feature types automatically
            numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            feature_config.update({
                'numerical_features': numeric_features,
                'categorical_features': categorical_features,
                'tenure_column': 'tenure' if 'tenure' in X.columns else None
            })
            
            feature_steps = create_advanced_feature_pipeline(feature_config)
            
            # 3. Create preprocessing pipeline
            preprocessor = self._create_preprocessor(numeric_features, categorical_features)
            
            # 4. Combine feature engineering and preprocessing
            pipeline_steps = feature_steps + [('preprocessor', preprocessor)]
            
            self.feature_pipeline = Pipeline(pipeline_steps)
            
            # 5. Create ensemble models
            ensemble_config = self.config.get('ensemble', {})
            self.ensemble_models = create_advanced_ensemble(ensemble_config)
            
            self.logger.info(f"Pipeline built with {len(pipeline_steps)} feature steps and "
                           f"{len(self.ensemble_models)} ensemble models")
        
        return _build()
    
    def _create_preprocessor(self, numeric_features: List[str], 
                           categorical_features: List[str]) -> ColumnTransformer:
        """Create preprocessing pipeline."""
        try:
            from sklearn.preprocessing import StandardScaler, OneHotEncoder
            
            transformers = []
            
            if numeric_features:
                transformers.append(
                    ('num', StandardScaler(), numeric_features)
                )
            
            if categorical_features:
                transformers.append(
                    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), 
                     categorical_features)
                )
            
            return ColumnTransformer(
                transformers=transformers,
                remainder='passthrough',
                sparse_threshold=0  # Return dense array
            )
            
        except Exception as e:
            self.logger.error(f"Error creating preprocessor: {e}")
            # Return a simple passthrough transformer
            return ColumnTransformer(
                transformers=[('passthrough', 'passthrough', slice(None))],
                remainder='drop'
            )
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train the enhanced pipeline.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Self for method chaining
        """
        try:
            self.logger.info("Starting enhanced pipeline training")
            
            # Prepare data
            X_prepared, y_prepared = self.prepare_data(
                pd.concat([X, y], axis=1), y.name
            )
            
            # Build pipeline
            self.build_pipeline(X_prepared, y_prepared)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_prepared, y_prepared,
                test_size=self.config.get('model', {}).get('test_size', 0.2),
                random_state=self.config.get('model', {}).get('random_state', 42),
                stratify=y_prepared
            )
            
            # Apply feature engineering
            X_train_features = self.feature_pipeline.fit_transform(X_train)
            X_test_features = self.feature_pipeline.transform(X_test)
            
            # Convert to DataFrame if needed
            if hasattr(X_train_features, 'toarray'):
                X_train_features = X_train_features.toarray()
            if hasattr(X_test_features, 'toarray'):
                X_test_features = X_test_features.toarray()
            
            # Get feature names
            feature_names = self._get_feature_names()
            X_train_df = pd.DataFrame(X_train_features, columns=feature_names)
            X_test_df = pd.DataFrame(X_test_features, columns=feature_names)
            
            # Handle class imbalance
            if self.imbalance_handler:
                X_train_balanced, y_train_balanced = self.imbalance_handler.fit_resample(
                    X_train_df, y_train
                )
            else:
                X_train_balanced, y_train_balanced = X_train_df, y_train
            
            # Train ensemble models
            self.training_results = {}
            
            for name, model in self.ensemble_models.items():
                self.logger.info(f"Training {name} ensemble")
                
                try:
                    model.fit(X_train_balanced, y_train_balanced)
                    
                    # Evaluate on test set
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test_df)[:, 1]
                        auc_score = roc_auc_score(y_test, y_pred_proba)
                    else:
                        y_pred = model.predict(X_test_df)
                        auc_score = roc_auc_score(y_test, y_pred)
                    
                    y_pred = model.predict(X_test_df)
                    accuracy = (y_pred == y_test).mean()
                    
                    self.training_results[name] = {
                        'accuracy': accuracy,
                        'auc': auc_score,
                        'model': model
                    }
                    
                    self.logger.info(f"{name} - Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Error training {name}: {e}")
                    continue
            
            # Select best model
            if self.training_results:
                best_model_name = max(self.training_results.keys(), 
                                    key=lambda k: self.training_results[k]['auc'])
                self.main_pipeline = self.training_results[best_model_name]['model']
                
                self.logger.info(f"Best model: {best_model_name} "
                               f"(AUC: {self.training_results[best_model_name]['auc']:.4f})")
            else:
                raise ValueError("No models were successfully trained")
            
            self.logger.info("Enhanced pipeline training completed")
            return self
            
        except Exception as e:
            self.logger.error(f"Error in enhanced pipeline training: {e}")
            raise
    
    def _get_feature_names(self) -> List[str]:
        """Get feature names after preprocessing."""
        try:
            # This is a simplified version - in practice, you'd need to track
            # feature names through the entire pipeline
            return [f'feature_{i}' for i in range(100)]  # Placeholder
            
        except Exception as e:
            self.logger.error(f"Error getting feature names: {e}")
            return [f'feature_{i}' for i in range(100)]
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained pipeline.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        @self.profile_function('prediction')
        def _predict():
            if self.main_pipeline is None:
                raise ValueError("Pipeline not trained. Call fit() first.")
            
            # Prepare data
            X_prepared, _ = self.prepare_data(X)
            
            # Apply feature engineering
            X_features = self.feature_pipeline.transform(X_prepared)
            
            # Convert to DataFrame if needed
            if hasattr(X_features, 'toarray'):
                X_features = X_features.toarray()
            
            feature_names = self._get_feature_names()
            X_df = pd.DataFrame(X_features, columns=feature_names[:X_features.shape[1]])
            
            # Make predictions
            predictions = self.main_pipeline.predict(X_df)
            
            # Decode if necessary
            if hasattr(self.label_encoder, 'classes_'):
                predictions = self.label_encoder.inverse_transform(predictions)
            
            return predictions
        
        return _predict()
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        @self.profile_function('prediction_proba')
        def _predict_proba():
            if self.main_pipeline is None:
                raise ValueError("Pipeline not trained. Call fit() first.")
            
            if not hasattr(self.main_pipeline, 'predict_proba'):
                raise ValueError("Selected model does not support probability prediction")
            
            # Prepare data
            X_prepared, _ = self.prepare_data(X)
            
            # Apply feature engineering
            X_features = self.feature_pipeline.transform(X_prepared)
            
            # Convert to DataFrame if needed
            if hasattr(X_features, 'toarray'):
                X_features = X_features.toarray()
            
            feature_names = self._get_feature_names()
            X_df = pd.DataFrame(X_features, columns=feature_names[:X_features.shape[1]])
            
            # Get probabilities
            probabilities = self.main_pipeline.predict_proba(X_df)
            
            return probabilities
        
        return _predict_proba()
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the pipeline on test data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Evaluation results
        """
        @self.profile_function('evaluation')
        def _evaluate():
            self.logger.info("Starting pipeline evaluation")
            
            predictions = self.predict(X)
            
            if hasattr(self.main_pipeline, 'predict_proba'):
                probabilities = self.predict_proba(X)
                auc_score = roc_auc_score(y, probabilities[:, 1])
            else:
                auc_score = None
            
            # Calculate metrics
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            results = {
                'accuracy': accuracy_score(y, predictions),
                'precision': precision_score(y, predictions, average='weighted'),
                'recall': recall_score(y, predictions, average='weighted'),
                'f1_score': f1_score(y, predictions, average='weighted'),
                'auc': auc_score,
                'confusion_matrix': confusion_matrix(y, predictions).tolist(),
                'classification_report': classification_report(y, predictions, output_dict=True)
            }
            
            self.evaluation_results = results
            
            self.logger.info(f"Evaluation completed - Accuracy: {results['accuracy']:.4f}, "
                           f"AUC: {results['auc']:.4f if results['auc'] else 'N/A'}")
            
            return results
        
        return _evaluate()
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report."""
        return {
            'profiling': self.performance_profiler.get_profile_summary(),
            'training_results': self.training_results,
            'evaluation_results': self.evaluation_results,
            'system_info': {
                'memory_mb': self.memory_optimizer.memory_monitor,
                'n_jobs': self.parallel_processor.n_jobs
            }
        }
    
    def save_pipeline(self, filepath: str):
        """
        Save the trained pipeline.
        
        Args:
            filepath: Path to save the pipeline
        """
        try:
            pipeline_data = {
                'feature_pipeline': self.feature_pipeline,
                'main_pipeline': self.main_pipeline,
                'label_encoder': self.label_encoder,
                'config': self.config,
                'training_results': self.training_results,
                'evaluation_results': self.evaluation_results
            }
            
            joblib.dump(pipeline_data, filepath)
            self.logger.info(f"Pipeline saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving pipeline: {e}")
            raise
    
    def load_pipeline(self, filepath: str):
        """
        Load a trained pipeline.
        
        Args:
            filepath: Path to load the pipeline from
        """
        try:
            pipeline_data = joblib.load(filepath)
            
            self.feature_pipeline = pipeline_data['feature_pipeline']
            self.main_pipeline = pipeline_data['main_pipeline']
            self.label_encoder = pipeline_data['label_encoder']
            self.training_results = pipeline_data.get('training_results', {})
            self.evaluation_results = pipeline_data.get('evaluation_results', {})
            
            self.logger.info(f"Pipeline loaded from {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error loading pipeline: {e}")
            raise
    
    def print_performance_report(self):
        """Print formatted performance report."""
        self.performance_profiler.print_profile_report()
        
        if self.training_results:
            print("\nTRAINING RESULTS")
            print("="*50)
            for name, results in self.training_results.items():
                print(f"{name}: Accuracy={results['accuracy']:.4f}, AUC={results['auc']:.4f}")
        
        if self.evaluation_results:
            print("\nEVALUATION RESULTS")
            print("="*50)
            for metric, value in self.evaluation_results.items():
                if metric not in ['confusion_matrix', 'classification_report']:
                    print(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}: {value}")
        
        print("="*50 + "\n")


def create_enhanced_pipeline(config_path: str = None, 
                           config: Dict[str, Any] = None) -> EnhancedChurnPredictionPipeline:
    """
    Factory function to create an enhanced churn prediction pipeline.
    
    Args:
        config_path: Path to configuration file
        config: Configuration dictionary
        
    Returns:
        Enhanced churn prediction pipeline
    """
    try:
        pipeline = EnhancedChurnPredictionPipeline(config_path, config)
        logging.info("Enhanced churn prediction pipeline created successfully")
        return pipeline
        
    except Exception as e:
        logging.error(f"Error creating enhanced pipeline: {e}")
        raise

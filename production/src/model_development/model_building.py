import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Type
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    ExtraTreesClassifier, AdaBoostClassifier, VotingClassifier,
    BaggingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelBuildingError(Exception):
    """Custom exception for model building errors."""
    pass

class ModelBuilder(ABC):
    """Abstract base class for model builders."""
    
    @abstractmethod
    def build_model(self, **kwargs) -> BaseEstimator:
        """Build and return a model instance."""
        pass
    
    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Get default parameters for the model."""
        pass
    
    @abstractmethod
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for hyperparameter tuning."""
        pass

class RandomForestBuilder(ModelBuilder):
    """Random Forest model builder."""
    
    def __init__(self):
        self.model_class = RandomForestClassifier
        
    def build_model(self, **kwargs) -> RandomForestClassifier:
        """Build Random Forest model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built Random Forest model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building Random Forest model: {str(e)}")
            raise ModelBuildingError(f"Failed to build Random Forest: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default Random Forest parameters."""
        return {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced'
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for Random Forest."""
        return {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }

class GradientBoostingBuilder(ModelBuilder):
    """Gradient Boosting model builder."""
    
    def __init__(self):
        self.model_class = GradientBoostingClassifier
        
    def build_model(self, **kwargs) -> GradientBoostingClassifier:
        """Build Gradient Boosting model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built Gradient Boosting model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building Gradient Boosting model: {str(e)}")
            raise ModelBuildingError(f"Failed to build Gradient Boosting: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default Gradient Boosting parameters."""
        return {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 3,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'subsample': 1.0,
            'random_state': 42
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for Gradient Boosting."""
        return {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5, 10],
            'subsample': [0.8, 0.9, 1.0]
        }

class XGBoostBuilder(ModelBuilder):
    """XGBoost model builder."""
    
    def __init__(self):
        self.model_class = xgb.XGBClassifier
        
    def build_model(self, **kwargs) -> xgb.XGBClassifier:
        """Build XGBoost model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built XGBoost model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building XGBoost model: {str(e)}")
            raise ModelBuildingError(f"Failed to build XGBoost: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default XGBoost parameters."""
        return {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 6,
            'min_child_weight': 1,
            'subsample': 1.0,
            'colsample_bytree': 1.0,
            'random_state': 42,
            'eval_metric': 'logloss',
            'use_label_encoder': False
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for XGBoost."""
        return {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 6, 9],
            'min_child_weight': [1, 3, 5],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }

class LightGBMBuilder(ModelBuilder):
    """LightGBM model builder."""
    
    def __init__(self):
        self.model_class = lgb.LGBMClassifier
        
    def build_model(self, **kwargs) -> lgb.LGBMClassifier:
        """Build LightGBM model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built LightGBM model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building LightGBM model: {str(e)}")
            raise ModelBuildingError(f"Failed to build LightGBM: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default LightGBM parameters."""
        return {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'num_leaves': 31,
            'max_depth': -1,
            'min_child_samples': 20,
            'subsample': 1.0,
            'colsample_bytree': 1.0,
            'random_state': 42,
            'class_weight': 'balanced',
            'verbose': -1
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for LightGBM."""
        return {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [15, 31, 63],
            'max_depth': [-1, 5, 10],
            'min_child_samples': [10, 20, 30],
            'subsample': [0.8, 0.9, 1.0]
        }

class CatBoostBuilder(ModelBuilder):
    """CatBoost model builder."""
    
    def __init__(self):
        self.model_class = CatBoostClassifier
        
    def build_model(self, **kwargs) -> CatBoostClassifier:
        """Build CatBoost model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built CatBoost model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building CatBoost model: {str(e)}")
            raise ModelBuildingError(f"Failed to build CatBoost: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default CatBoost parameters."""
        return {
            'iterations': 100,
            'learning_rate': 0.1,
            'depth': 6,
            'l2_leaf_reg': 3,
            'bootstrap_type': 'Bayesian',
            'random_seed': 42,
            'class_weights': [1, 1],
            'verbose': False
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for CatBoost."""
        return {
            'iterations': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'depth': [4, 6, 8],
            'l2_leaf_reg': [1, 3, 5],
            'bootstrap_type': ['Bayesian', 'Bernoulli']
        }

class LogisticRegressionBuilder(ModelBuilder):
    """Logistic Regression model builder."""
    
    def __init__(self):
        self.model_class = LogisticRegression
        
    def build_model(self, **kwargs) -> LogisticRegression:
        """Build Logistic Regression model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built Logistic Regression model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building Logistic Regression model: {str(e)}")
            raise ModelBuildingError(f"Failed to build Logistic Regression: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default Logistic Regression parameters."""
        return {
            'penalty': 'l2',
            'C': 1.0,
            'class_weight': 'balanced',
            'random_state': 42,
            'max_iter': 1000,
            'solver': 'liblinear'
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for Logistic Regression."""
        return {
            'penalty': ['l1', 'l2'],
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'solver': ['liblinear', 'saga']
        }


class SVMBuilder(ModelBuilder):
    """Support Vector Machine model builder."""
    
    def __init__(self):
        self.model_class = SVC
        
    def build_model(self, **kwargs) -> SVC:
        """Build SVM model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            
            model = self.model_class(**default_params)
            logger.info(f"Built SVM model with params: {default_params}")
            return model
            
        except Exception as e:
            logger.error(f"Error building SVM model: {str(e)}")
            raise ModelBuildingError(f"Failed to build SVM: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default SVM parameters."""
        return {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale',
            'class_weight': 'balanced',
            'random_state': 42,
            'probability': True
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for SVM."""
        return {
            'kernel': ['linear', 'rbf', 'poly'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
        }


class EnsembleModelBuilder(ModelBuilder):
    """Ensemble model builder for combining multiple models."""
    
    def __init__(self):
        self.model_class = VotingClassifier
        
    def build_model(self, base_models: List[Tuple[str, BaseEstimator]], **kwargs) -> VotingClassifier:
        """Build ensemble model."""
        try:
            default_params = self.get_default_params()
            default_params.update(kwargs)
            default_params['estimators'] = base_models
            
            model = self.model_class(**default_params)
            logger.info(f"Built Ensemble model with {len(base_models)} base models")
            return model
            
        except Exception as e:
            logger.error(f"Error building Ensemble model: {str(e)}")
            raise ModelBuildingError(f"Failed to build Ensemble: {str(e)}")
    
    def get_default_params(self) -> Dict[str, Any]:
        """Get default Ensemble parameters."""
        return {
            'voting': 'soft',
            'n_jobs': -1
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Get parameter grid for Ensemble."""
        return {
            'voting': ['hard', 'soft']
        }

class ModelFactory:
    """Factory class for creating different types of models."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config = self._load_config(config_path)
        self.builders = self._initialize_builders()
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('models', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {}
    
    def _initialize_builders(self) -> Dict[str, ModelBuilder]:
        """Initialize all model builders."""
        return {
            'random_forest': RandomForestBuilder(),
            'gradient_boosting': GradientBoostingBuilder(),
            'xgboost': XGBoostBuilder(),
            'lightgbm': LightGBMBuilder(),
            'catboost': CatBoostBuilder(),
            'logistic_regression': LogisticRegressionBuilder(),
            'svm': SVMBuilder(),
            'ensemble': EnsembleModelBuilder()
        }
    
    def create_model(self, model_type: str, **kwargs) -> BaseEstimator:
        """Create a model of specified type."""
        try:
            if model_type not in self.builders:
                raise ModelBuildingError(f"Unknown model type: {model_type}")
            
            builder = self.builders[model_type]
            
            # Get model-specific config
            model_config = self.config.get(model_type, {})
            model_config.update(kwargs)
            
            model = builder.build_model(**model_config)
            logger.info(f"Created {model_type} model successfully")
            return model
            
        except Exception as e:
            logger.error(f"Error creating {model_type} model: {str(e)}")
            raise ModelBuildingError(f"Model creation failed: {str(e)}")
    
    def create_ensemble(self, model_types: List[str], **kwargs) -> VotingClassifier:
        """Create ensemble model from multiple base models."""
        try:
            logger.info(f"Creating ensemble from models: {model_types}")
            
            base_models = []
            for model_type in model_types:
                if model_type == 'ensemble':
                    continue  # Skip ensemble in ensemble
                
                model = self.create_model(model_type)
                base_models.append((model_type, model))
            
            if len(base_models) < 2:
                raise ModelBuildingError("Ensemble requires at least 2 base models")
            
            ensemble_builder = self.builders['ensemble']
            ensemble_model = ensemble_builder.build_model(base_models=base_models, **kwargs)
            
            logger.info(f"Created ensemble with {len(base_models)} base models")
            return ensemble_model
            
        except Exception as e:
            logger.error(f"Error creating ensemble model: {str(e)}")
            raise ModelBuildingError(f"Ensemble creation failed: {str(e)}")
    
    def get_available_models(self) -> List[str]:
        """Get list of available model types."""
        return list(self.builders.keys())
    
    def get_model_params(self, model_type: str) -> Dict[str, Any]:
        """Get default parameters for a model type."""
        try:
            if model_type not in self.builders:
                raise ModelBuildingError(f"Unknown model type: {model_type}")
            
            builder = self.builders[model_type]
            return builder.get_default_params()
            
        except Exception as e:
            logger.error(f"Error getting params for {model_type}: {str(e)}")
            raise ModelBuildingError(f"Failed to get model params: {str(e)}")
    
    def get_param_grid(self, model_type: str) -> Dict[str, List[Any]]:
        """Get parameter grid for hyperparameter tuning."""
        try:
            if model_type not in self.builders:
                raise ModelBuildingError(f"Unknown model type: {model_type}")
            
            builder = self.builders[model_type]
            return builder.get_param_grid()
            
        except Exception as e:
            logger.error(f"Error getting param grid for {model_type}: {str(e)}")
            raise ModelBuildingError(f"Failed to get param grid: {str(e)}")

class ModelRecommender:
    """Recommend models based on data characteristics."""
    
    def __init__(self):
        self.recommendation_rules = {
            'small_dataset': ['logistic_regression', 'random_forest'],
            'medium_dataset': ['random_forest', 'xgboost', 'lightgbm'],
            'large_dataset': ['lightgbm', 'xgboost', 'catboost'],
            'high_cardinality': ['catboost', 'lightgbm'],
            'imbalanced': ['random_forest', 'xgboost', 'ensemble'],
            'interpretable': ['logistic_regression', 'random_forest'],
            'performance': ['xgboost', 'lightgbm', 'ensemble']
        }
    
    def recommend_models(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        requirements: List[str] = None
    ) -> List[str]:
        """Recommend models based on data characteristics and requirements."""
        try:
            logger.info("Analyzing data characteristics for model recommendation")
            
            recommendations = set()
            
            # Dataset size analysis
            n_samples, n_features = X.shape
            
            if n_samples < 1000:
                recommendations.update(self.recommendation_rules['small_dataset'])
            elif n_samples < 10000:
                recommendations.update(self.recommendation_rules['medium_dataset'])
            else:
                recommendations.update(self.recommendation_rules['large_dataset'])
            
            # Categorical features analysis
            categorical_features = X.select_dtypes(include=['object', 'category']).columns
            high_cardinality = any(X[col].nunique() > 50 for col in categorical_features)
            
            if high_cardinality:
                recommendations.update(self.recommendation_rules['high_cardinality'])
            
            # Class imbalance analysis
            class_distribution = y.value_counts(normalize=True)
            min_class_proportion = class_distribution.min()
            
            if min_class_proportion < 0.3:  # Imbalanced dataset
                recommendations.update(self.recommendation_rules['imbalanced'])
            
            # Requirements-based recommendations
            if requirements:
                for requirement in requirements:
                    if requirement in self.recommendation_rules:
                        recommendations.update(self.recommendation_rules[requirement])
            
            # Convert to list and ensure we have at least one recommendation
            recommended_models = list(recommendations)
            if not recommended_models:
                recommended_models = ['random_forest']  # Default fallback
            
            logger.info(f"Recommended models: {recommended_models}")
            return recommended_models
            
        except Exception as e:
            logger.error(f"Error recommending models: {str(e)}")
            return ['random_forest']  # Fallback

class AutoModelBuilder:
    """Automated model building with multiple algorithms and selection."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.factory = ModelFactory(config_path)
        self.recommender = ModelRecommender()
        self.built_models = {}
        
    def build_multiple_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_types: Optional[List[str]] = None,
        requirements: Optional[List[str]] = None
    ) -> Dict[str, BaseEstimator]:
        """Build multiple models automatically."""
        try:
            logger.info("Starting automated model building")
            
            # Get model recommendations if not specified
            if model_types is None:
                model_types = self.recommender.recommend_models(X, y, requirements)
            
            built_models = {}
            
            for model_type in model_types:
                try:
                    model = self.factory.create_model(model_type)
                    built_models[model_type] = model
                    logger.info(f"Successfully built {model_type} model")
                except Exception as e:
                    logger.warning(f"Failed to build {model_type} model: {str(e)}")
                    continue
            
            # Optionally create ensemble
            if len(built_models) >= 2 and 'ensemble' not in model_types:
                try:
                    ensemble_models = list(built_models.keys())
                    ensemble = self.factory.create_ensemble(ensemble_models)
                    built_models['ensemble'] = ensemble
                    logger.info("Added ensemble model")
                except Exception as e:
                    logger.warning(f"Failed to create ensemble: {str(e)}")
            
            self.built_models = built_models
            logger.info(f"Automated model building completed. Built {len(built_models)} models")
            
            return built_models
            
        except Exception as e:
            logger.error(f"Error in automated model building: {str(e)}")
            raise ModelBuildingError(f"Automated building failed: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about built models."""
        model_info = {}
        
        for model_name, model in self.built_models.items():
            info = {
                'model_type': type(model).__name__,
                'module': type(model).__module__,
                'parameters': model.get_params() if hasattr(model, 'get_params') else {}
            }
            model_info[model_name] = info
        
        return model_info

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for model building
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.uniform(0, 10, n_samples),
        'feature3': np.random.choice(['A', 'B', 'C'], n_samples),
        'target': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    })
    
    X = sample_data.drop('target', axis=1)
    y = sample_data['target']
    
    print("Sample data info:")
    print(f"Shape: {X.shape}")
    print(f"Target distribution: {y.value_counts(normalize=True)}")
    
    # Test model factory
    try:
        factory = ModelFactory()
        
        # Test individual model creation
        print(f"\nAvailable models: {factory.get_available_models()}")
        
        rf_model = factory.create_model('random_forest')
        print(f"Created Random Forest: {type(rf_model).__name__}")
        
        xgb_model = factory.create_model('xgboost')
        print(f"Created XGBoost: {type(xgb_model).__name__}")
        
        # Test ensemble creation
        ensemble = factory.create_ensemble(['random_forest', 'xgboost'])
        print(f"Created Ensemble: {type(ensemble).__name__}")
        
        # Test auto model builder
        auto_builder = AutoModelBuilder()
        models = auto_builder.build_multiple_models(X, y, requirements=['performance'])
        print(f"\nAuto-built models: {list(models.keys())}")
        
        # Get model info
        model_info = auto_builder.get_model_info()
        for name, info in model_info.items():
            print(f"{name}: {info['model_type']}")
        
    except Exception as e:
        print(f"Error in example: {str(e)}")


# Alias for backward compatibility with tests
ModelBuilderInterface = ModelBuilder

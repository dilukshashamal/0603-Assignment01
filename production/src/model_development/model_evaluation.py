import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve,
    confusion_matrix, classification_report, average_precision_score
)
from sklearn.base import BaseEstimator
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluationError(Exception):
    """Custom exception for model evaluation errors."""
    pass

class ModelEvaluator:
    """Comprehensive model evaluation for imbalanced datasets."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None, evaluator=None):
        self.config = self._load_config(config_path)
        self.evaluation_results = {}
        self.evaluator = evaluator  # For compatibility
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('evaluation', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {}
    
    def evaluate_model(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """Comprehensive model evaluation."""
        try:
            logger.info(f"Evaluating model: {model_name}")
            
            # Get predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Store results
            evaluation_result = {
                'model_name': model_name,
                'metrics': metrics,
                'predictions': {
                    'y_true': y_test.tolist(),
                    'y_pred': y_pred.tolist(),
                    'y_pred_proba': y_pred_proba.tolist() if y_pred_proba is not None else None
                }
            }
            
            self.evaluation_results[model_name] = evaluation_result
            
            logger.info(f"Model evaluation completed for {model_name}")
            return evaluation_result
            
        except Exception as e:
            logger.error(f"Error evaluating model {model_name}: {str(e)}")
            raise ModelEvaluationError(f"Model evaluation failed: {str(e)}")
    
    # Alias for backward compatibility
    def evaluate(self, model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.Series, **kwargs) -> Dict[str, Any]:
        """Alias for evaluate_model for backward compatibility."""
        return self.evaluate_model(model, X_test, y_test, **kwargs)
    
    def _calculate_metrics(
        self, 
        y_true: pd.Series, 
        y_pred: np.ndarray, 
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        try:
            metrics = {}
            
            # Basic classification metrics
            metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
            metrics['precision'] = float(precision_score(y_true, y_pred, average='binary'))
            metrics['recall'] = float(recall_score(y_true, y_pred, average='binary'))
            metrics['f1_score'] = float(f1_score(y_true, y_pred, average='binary'))
            
            # Probability-based metrics
            if y_pred_proba is not None:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_pred_proba))
                metrics['average_precision'] = float(average_precision_score(y_true, y_pred_proba))
            
            # Confusion matrix elements
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            metrics['true_positives'] = int(tp)
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            
            # Derived metrics
            metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            metrics['sensitivity'] = metrics['recall']  # Same as recall
            metrics['balanced_accuracy'] = float((metrics['sensitivity'] + metrics['specificity']) / 2)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            raise ModelEvaluationError(f"Metrics calculation failed: {str(e)}")
    
    def compare_models(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Compare multiple models side by side."""
        try:
            logger.info(f"Comparing {len(model_results)} models")
            
            comparison_data = []
            
            for model_name, result in model_results.items():
                metrics = result['metrics']
                row = {'model': model_name}
                row.update(metrics)
                comparison_data.append(row)
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df = comparison_df.set_index('model')
            
            logger.info("Model comparison completed")
            return comparison_df
            
        except Exception as e:
            logger.error(f"Error comparing models: {str(e)}")
            raise ModelEvaluationError(f"Model comparison failed: {str(e)}")

# Alias for backward compatibility
ClassificationEvaluator = ModelEvaluator
RegressionEvaluator = ModelEvaluator

# Example usage
if __name__ == "__main__":
    print("Model Evaluation Module - Ready for use")

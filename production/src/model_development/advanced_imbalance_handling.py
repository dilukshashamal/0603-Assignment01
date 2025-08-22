#!/usr/bin/env python3
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Any, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import logging

try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    from imblearn.ensemble import BalancedRandomForestClassifier
    IMBALANCE_AVAILABLE = True
except ImportError:
    IMBALANCE_AVAILABLE = False
    logging.warning("imbalanced-learn not available. Install with: pip install imbalanced-learn")

class AdvancedImbalanceHandler:
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.fitted_samplers = {}
        self.class_weights = {}
        self.balanced_models = []
        
    def apply_smote(self, X: pd.DataFrame, y: pd.Series, 
                   method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        if not IMBALANCE_AVAILABLE:
            self.logger.warning("SMOTE not available. Returning original data.")
            return X, y
            
        try:
            # Configure sampling strategy
            sampling_strategy = self.config.get('sampling_strategy', 'auto')
            random_state = self.config.get('random_state', 42)
            k_neighbors = self.config.get('k_neighbors', 5)
            
            # Select appropriate sampler
            if method.lower() == 'smote':
                sampler = SMOTE(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state,
                    k_neighbors=k_neighbors
                )
            elif method.lower() == 'adasyn':
                sampler = ADASYN(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state,
                    n_neighbors=k_neighbors
                )
            elif method.lower() == 'borderline':
                sampler = BorderlineSMOTE(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state,
                    k_neighbors=k_neighbors
                )
            else:
                raise ValueError(f"Unknown SMOTE method: {method}")
            
            # Apply resampling
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # Store fitted sampler
            self.fitted_samplers[method] = sampler
            
            self.logger.info(f"Applied {method.upper()}: {len(X)} -> {len(X_resampled)} samples")
            self.logger.info(f"Class distribution after {method}: {np.bincount(y_resampled)}")
            
            return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)
            
        except Exception as e:
            self.logger.error(f"Error applying {method}: {e}")
            return X, y
    
    def calculate_class_weights(self, y: pd.Series, method: str = 'balanced') -> Dict[int, float]:
        try:
            if method == 'balanced':
                # Use sklearn's balanced class weights
                classes = np.unique(y)
                weights = compute_class_weight('balanced', classes=classes, y=y)
                class_weights = dict(zip(classes, weights))
                
            elif method == 'inverse':
                # Inverse frequency weighting
                class_counts = np.bincount(y)
                total_samples = len(y)
                n_classes = len(class_counts)
                
                class_weights = {}
                for i, count in enumerate(class_counts):
                    if count > 0:
                        class_weights[i] = total_samples / (n_classes * count)
                    
            elif method == 'custom':
                # Custom business-driven weights
                # Higher weight for churn class due to business impact
                churn_weight = self.config.get('churn_class_weight', 3.0)
                no_churn_weight = self.config.get('no_churn_class_weight', 1.0)
                class_weights = {0: no_churn_weight, 1: churn_weight}
                
            else:
                raise ValueError(f"Unknown class weight method: {method}")
            
            self.class_weights[method] = class_weights
            self.logger.info(f"Calculated {method} class weights: {class_weights}")
            
            return class_weights
            
        except Exception as e:
            self.logger.error(f"Error calculating class weights: {e}")
            return {0: 1.0, 1: 1.0}  # Default equal weights
    
    def create_balanced_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                               n_models: int = 5) -> List[BaseEstimator]:
        try:
            models = []
            skf = StratifiedKFold(n_splits=n_models, shuffle=True, 
                                random_state=self.config.get('random_state', 42))
            
            for fold, (train_idx, _) in enumerate(skf.split(X, y)):
                # Get stratified subset
                X_fold = X.iloc[train_idx]
                y_fold = y.iloc[train_idx]
                
                # Apply SMOTE to this fold
                X_balanced, y_balanced = self.apply_smote(X_fold, y_fold, method='smote')
                
                # Train model on balanced data
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=self.config.get('random_state', 42) + fold,
                    n_jobs=-1
                )
                
                model.fit(X_balanced, y_balanced)
                models.append(model)
                
                self.logger.info(f"Trained balanced model {fold + 1}/{n_models}")
            
            self.balanced_models = models
            return models
            
        except Exception as e:
            self.logger.error(f"Error creating balanced ensemble: {e}")
            return []
    
    def predict_ensemble(self, X: pd.DataFrame, models: List[BaseEstimator], 
                        method: str = 'average') -> np.ndarray:
        try:
            if not models:
                raise ValueError("No models provided for ensemble prediction")
            
            # Collect predictions from all models
            predictions = []
            probabilities = []
            
            for model in models:
                pred = model.predict(X)
                prob = model.predict_proba(X)[:, 1]  # Probability of churn
                predictions.append(pred)
                probabilities.append(prob)
            
            predictions = np.array(predictions)
            probabilities = np.array(probabilities)
            
            if method == 'average':
                # Average probabilities and threshold at 0.5
                avg_probs = np.mean(probabilities, axis=0)
                final_predictions = (avg_probs >= 0.5).astype(int)
                
            elif method == 'weighted':
                # Weight by model performance (placeholder - could be AUC scores)
                weights = np.ones(len(models)) / len(models)  # Equal weights for now
                weighted_probs = np.average(probabilities, axis=0, weights=weights)
                final_predictions = (weighted_probs >= 0.5).astype(int)
                
            elif method == 'majority':
                # Majority voting
                final_predictions = np.apply_along_axis(
                    lambda x: np.bincount(x).argmax(), axis=0, arr=predictions
                )
                
            else:
                raise ValueError(f"Unknown ensemble method: {method}")
            
            self.logger.info(f"Generated ensemble predictions using {method} method")
            return final_predictions
            
        except Exception as e:
            self.logger.error(f"Error in ensemble prediction: {e}")
            return np.zeros(len(X))
    
    def evaluate_imbalance_techniques(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Dict[str, float]]:
        results = {}
        
        try:
            # Split data for evaluation
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42
            )
            
            techniques = {
                'baseline': None,
                'smote': 'smote',
                'adasyn': 'adasyn',
                'borderline_smote': 'borderline',
                'class_weights': 'weights',
                'balanced_ensemble': 'ensemble'
            }
            
            for name, technique in techniques.items():
                try:
                    if name == 'baseline':
                        # Train without any imbalance handling
                        model = RandomForestClassifier(random_state=42)
                        model.fit(X_train, y_train)
                        
                    elif technique in ['smote', 'adasyn', 'borderline']:
                        # Apply resampling technique
                        X_resampled, y_resampled = self.apply_smote(X_train, y_train, technique)
                        model = RandomForestClassifier(random_state=42)
                        model.fit(X_resampled, y_resampled)
                        
                    elif technique == 'weights':
                        # Use class weights
                        class_weights = self.calculate_class_weights(y_train, 'balanced')
                        model = RandomForestClassifier(class_weight=class_weights, random_state=42)
                        model.fit(X_train, y_train)
                        
                    elif technique == 'ensemble':
                        # Use balanced ensemble
                        models = self.create_balanced_ensemble(X_train, y_train, n_models=3)
                        y_pred = self.predict_ensemble(X_test, models)
                        y_prob = np.mean([m.predict_proba(X_test)[:, 1] for m in models], axis=0)
                        
                        # Calculate metrics
                        results[name] = {
                            'accuracy': np.mean(y_pred == y_test),
                            'auc': roc_auc_score(y_test, y_prob)
                        }
                        continue
                    
                    # Make predictions for non-ensemble methods
                    if name != 'balanced_ensemble':
                        y_pred = model.predict(X_test)
                        y_prob = model.predict_proba(X_test)[:, 1]
                        
                        # Calculate metrics
                        results[name] = {
                            'accuracy': accuracy_score(y_test, y_pred),
                            'auc': roc_auc_score(y_test, y_prob)
                        }
                    
                    self.logger.info(f"Evaluated {name}: AUC = {results[name]['auc']:.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Error evaluating {name}: {e}")
                    results[name] = {'accuracy': 0.0, 'auc': 0.0}
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in imbalance technique evaluation: {e}")
            return {}
    
    def get_best_technique(self, evaluation_results: Dict[str, Dict[str, float]], 
                          metric: str = 'auc') -> str:
        try:
            if not evaluation_results:
                return 'baseline'
            
            best_technique = max(evaluation_results.keys(), 
                               key=lambda x: evaluation_results[x].get(metric, 0))
            
            best_score = evaluation_results[best_technique][metric]
            self.logger.info(f"Best technique: {best_technique} ({metric}={best_score:.4f})")
            
            return best_technique
            
        except Exception as e:
            self.logger.error(f"Error determining best technique: {e}")
            return 'baseline'


class CostSensitiveLearner:
    
    def __init__(self, cost_matrix: Optional[np.ndarray] = None):
        """
        Initialize cost-sensitive learner.
        
        Args:
            cost_matrix: 2x2 cost matrix [TN, FP; FN, TP]
        """
        self.cost_matrix = cost_matrix or np.array([[0, 1], [5, 0]])  # Default: FN cost = 5
        self.logger = logging.getLogger(__name__)
    
    def fit_cost_sensitive_model(self, X: pd.DataFrame, y: pd.Series, 
                                algorithm: str = 'random_forest') -> BaseEstimator:
        """
        Train cost-sensitive model.
        
        Args:
            X: Feature matrix
            y: Target vector
            algorithm: Algorithm to use
            
        Returns:
            Trained cost-sensitive model
        """
        try:
            # Calculate cost-based class weights
            tn_cost, fp_cost = self.cost_matrix[0]
            fn_cost, tp_cost = self.cost_matrix[1]
            
            # Weight classes inversely to their costs
            class_weights = {
                0: fn_cost / (tn_cost + fn_cost),  # No churn class
                1: fp_cost / (fp_cost + tp_cost)   # Churn class
            }
            
            if algorithm == 'random_forest':
                model = RandomForestClassifier(
                    class_weight=class_weights,
                    n_estimators=200,
                    max_depth=15,
                    random_state=42,
                    n_jobs=-1
                )
            elif algorithm == 'logistic_regression':
                model = LogisticRegression(
                    class_weight=class_weights,
                    random_state=42,
                    max_iter=1000
                )
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
            
            model.fit(X, y)
            self.logger.info(f"Trained cost-sensitive {algorithm} with weights: {class_weights}")
            
            return model
            
        except Exception as e:
            self.logger.error(f"Error training cost-sensitive model: {e}")
            raise
    
    def calculate_business_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate total business cost of predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Total business cost
        """
        try:
            from sklearn.metrics import confusion_matrix
            
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            total_cost = (tn * self.cost_matrix[0, 0] + 
                         fp * self.cost_matrix[0, 1] + 
                         fn * self.cost_matrix[1, 0] + 
                         tp * self.cost_matrix[1, 1])
            
            self.logger.info(f"Business cost breakdown - TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
            self.logger.info(f"Total business cost: {total_cost}")
            
            return total_cost
            
        except Exception as e:
            self.logger.error(f"Error calculating business cost: {e}")
            return float('inf')

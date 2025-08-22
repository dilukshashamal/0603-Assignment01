#!/usr/bin/env python3
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import logging

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Install with: pip install xgboost")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logging.warning("CatBoost not available. Install with: pip install catboost")


class StackingEnsemble:
    """
    Implements stacking ensemble with meta-learner.
    """
    
    def __init__(self, base_models: List[BaseEstimator], 
                 meta_model: BaseEstimator = None,
                 cv_folds: int = 5,
                 use_probabilities: bool = True):
        """
        Initialize stacking ensemble.
        
        Args:
            base_models: List of base models
            meta_model: Meta-learner model
            cv_folds: Number of cross-validation folds
            use_probabilities: Whether to use probabilities for meta-features
        """
        self.base_models = base_models
        self.meta_model = meta_model or LogisticRegression(random_state=42)
        self.cv_folds = cv_folds
        self.use_probabilities = use_probabilities
        self.fitted_base_models = []
        self.fitted_meta_model = None
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'StackingEnsemble':
        """
        Fit the stacking ensemble.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Self for method chaining
        """
        try:
            self.logger.info(f"Training stacking ensemble with {len(self.base_models)} base models")
            
            # Generate meta-features using cross-validation
            meta_features = self._generate_meta_features(X, y)
            
            # Train base models on full dataset
            self.fitted_base_models = []
            for i, model in enumerate(self.base_models):
                fitted_model = clone(model)
                fitted_model.fit(X, y)
                self.fitted_base_models.append(fitted_model)
                self.logger.info(f"Trained base model {i + 1}/{len(self.base_models)}")
            
            # Train meta-model on meta-features
            self.fitted_meta_model = clone(self.meta_model)
            self.fitted_meta_model.fit(meta_features, y)
            
            self.logger.info("Stacking ensemble training completed")
            return self
            
        except Exception as e:
            self.logger.error(f"Error training stacking ensemble: {e}")
            raise
    
    def _generate_meta_features(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """
        Generate meta-features using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Meta-features array
        """
        try:
            meta_features = np.zeros((len(X), len(self.base_models)))
            
            for i, model in enumerate(self.base_models):
                if self.use_probabilities and hasattr(model, 'predict_proba'):
                    # Use probabilities as meta-features
                    cv_predictions = cross_val_predict(
                        model, X, y, cv=self.cv_folds, method='predict_proba'
                    )
                    meta_features[:, i] = cv_predictions[:, 1]  # Probability of positive class
                else:
                    # Use binary predictions as meta-features
                    cv_predictions = cross_val_predict(
                        model, X, y, cv=self.cv_folds, method='predict'
                    )
                    meta_features[:, i] = cv_predictions
                
                self.logger.info(f"Generated meta-features for base model {i + 1}")
            
            return meta_features
            
        except Exception as e:
            self.logger.error(f"Error generating meta-features: {e}")
            raise
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the stacking ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        try:
            if not self.fitted_base_models or not self.fitted_meta_model:
                raise ValueError("Ensemble not fitted. Call fit() first.")
            
            # Generate meta-features from base models
            meta_features = np.zeros((len(X), len(self.fitted_base_models)))
            
            for i, model in enumerate(self.fitted_base_models):
                if self.use_probabilities and hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(X)
                    meta_features[:, i] = proba[:, 1]
                else:
                    meta_features[:, i] = model.predict(X)
            
            # Make final prediction using meta-model
            predictions = self.fitted_meta_model.predict(meta_features)
            
            return predictions
            
        except Exception as e:
            self.logger.error(f"Error making predictions: {e}")
            raise
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        try:
            if not self.fitted_base_models or not self.fitted_meta_model:
                raise ValueError("Ensemble not fitted. Call fit() first.")
            
            # Generate meta-features from base models
            meta_features = np.zeros((len(X), len(self.fitted_base_models)))
            
            for i, model in enumerate(self.fitted_base_models):
                if self.use_probabilities and hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(X)
                    meta_features[:, i] = proba[:, 1]
                else:
                    meta_features[:, i] = model.predict(X)
            
            # Get probabilities from meta-model
            if hasattr(self.fitted_meta_model, 'predict_proba'):
                probabilities = self.fitted_meta_model.predict_proba(meta_features)
            else:
                # If meta-model doesn't support probabilities, use binary predictions
                predictions = self.fitted_meta_model.predict(meta_features)
                probabilities = np.column_stack([1 - predictions, predictions])
            
            return probabilities
            
        except Exception as e:
            self.logger.error(f"Error predicting probabilities: {e}")
            raise


class AdvancedVotingClassifier:
    """
    Advanced voting classifier with weighted and adaptive voting.
    """
    
    def __init__(self, estimators: List[Tuple[str, BaseEstimator]], 
                 voting: str = 'soft',
                 weights: Optional[List[float]] = None,
                 adaptive_weights: bool = True):
        """
        Initialize advanced voting classifier.
        
        Args:
            estimators: List of (name, estimator) tuples
            voting: Voting method ('hard', 'soft', 'adaptive')
            weights: Manual weights for estimators
            adaptive_weights: Whether to use performance-based weights
        """
        self.estimators = estimators
        self.voting = voting
        self.weights = weights
        self.adaptive_weights = adaptive_weights
        self.fitted_estimators = []
        self.performance_weights = None
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'AdvancedVotingClassifier':
        """
        Fit the voting classifier.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Self for method chaining
        """
        try:
            self.logger.info(f"Training voting classifier with {len(self.estimators)} estimators")
            
            # Train individual estimators
            self.fitted_estimators = []
            for name, estimator in self.estimators:
                fitted_estimator = clone(estimator)
                fitted_estimator.fit(X, y)
                self.fitted_estimators.append((name, fitted_estimator))
                self.logger.info(f"Trained estimator: {name}")
            
            # Calculate adaptive weights if enabled
            if self.adaptive_weights:
                self.performance_weights = self._calculate_performance_weights(X, y)
                self.logger.info(f"Calculated performance weights: {self.performance_weights}")
            
            return self
            
        except Exception as e:
            self.logger.error(f"Error training voting classifier: {e}")
            raise
    
    def _calculate_performance_weights(self, X: pd.DataFrame, y: pd.Series) -> List[float]:
        """
        Calculate performance-based weights using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Performance weights
        """
        try:
            weights = []
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            for name, estimator in self.estimators:
                # Calculate cross-validated AUC score
                cv_predictions = cross_val_predict(
                    estimator, X, y, cv=cv, method='predict_proba'
                )
                auc_score = roc_auc_score(y, cv_predictions[:, 1])
                weights.append(auc_score)
                self.logger.info(f"{name} CV AUC: {auc_score:.4f}")
            
            # Normalize weights to sum to 1
            weights = np.array(weights)
            weights = weights / np.sum(weights)
            
            return weights.tolist()
            
        except Exception as e:
            self.logger.error(f"Error calculating performance weights: {e}")
            return [1.0 / len(self.estimators)] * len(self.estimators)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using voting.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        try:
            if not self.fitted_estimators:
                raise ValueError("Classifier not fitted. Call fit() first.")
            
            if self.voting == 'hard':
                return self._hard_voting_predict(X)
            elif self.voting in ['soft', 'adaptive']:
                return self._soft_voting_predict(X)
            else:
                raise ValueError(f"Unknown voting method: {self.voting}")
                
        except Exception as e:
            self.logger.error(f"Error making predictions: {e}")
            raise
    
    def _hard_voting_predict(self, X: pd.DataFrame) -> np.ndarray:
        """Hard voting prediction."""
        predictions = np.array([
            estimator.predict(X) for _, estimator in self.fitted_estimators
        ]).T
        
        # Apply weights if provided
        if self.weights or self.performance_weights:
            weights = self.performance_weights or self.weights
            weighted_predictions = []
            
            for i in range(len(X)):
                votes = predictions[i]
                weighted_vote = np.average(votes, weights=weights)
                weighted_predictions.append(1 if weighted_vote >= 0.5 else 0)
            
            return np.array(weighted_predictions)
        else:
            # Simple majority voting
            return np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), axis=1, arr=predictions
            )
    
    def _soft_voting_predict(self, X: pd.DataFrame) -> np.ndarray:
        """Soft voting prediction."""
        probabilities = self.predict_proba(X)
        return (probabilities[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using soft voting.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        try:
            if not self.fitted_estimators:
                raise ValueError("Classifier not fitted. Call fit() first.")
            
            # Collect probabilities from all estimators
            all_probas = []
            for name, estimator in self.fitted_estimators:
                if hasattr(estimator, 'predict_proba'):
                    probas = estimator.predict_proba(X)
                else:
                    # Convert predictions to probabilities
                    predictions = estimator.predict(X)
                    probas = np.column_stack([1 - predictions, predictions])
                all_probas.append(probas)
            
            # Stack probabilities
            all_probas = np.array(all_probas)
            
            # Apply weights
            if self.performance_weights:
                weights = np.array(self.performance_weights)
            elif self.weights:
                weights = np.array(self.weights)
            else:
                weights = np.ones(len(self.fitted_estimators)) / len(self.fitted_estimators)
            
            # Weighted average of probabilities
            weighted_probas = np.average(all_probas, axis=0, weights=weights)
            
            return weighted_probas
            
        except Exception as e:
            self.logger.error(f"Error predicting probabilities: {e}")
            raise


class ModelBlender:
    """
    Advanced model blending with multiple blending strategies.
    """
    
    def __init__(self, models: List[Tuple[str, BaseEstimator]], 
                 blending_method: str = 'linear',
                 holdout_ratio: float = 0.2):
        """
        Initialize model blender.
        
        Args:
            models: List of (name, model) tuples
            blending_method: Blending method ('linear', 'nonlinear', 'rank')
            holdout_ratio: Ratio of data to use for blending weight optimization
        """
        self.models = models
        self.blending_method = blending_method
        self.holdout_ratio = holdout_ratio
        self.fitted_models = []
        self.blending_weights = None
        self.blender_model = None
        self.logger = logging.getLogger(__name__)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'ModelBlender':
        """
        Fit the model blender.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Self for method chaining
        """
        try:
            from sklearn.model_selection import train_test_split
            
            # Split data for blending
            X_train, X_holdout, y_train, y_holdout = train_test_split(
                X, y, test_size=self.holdout_ratio, stratify=y, random_state=42
            )
            
            self.logger.info(f"Training {len(self.models)} models for blending")
            
            # Train base models on training set
            self.fitted_models = []
            holdout_predictions = []
            
            for name, model in self.models:
                fitted_model = clone(model)
                fitted_model.fit(X_train, y_train)
                self.fitted_models.append((name, fitted_model))
                
                # Get predictions on holdout set
                if hasattr(fitted_model, 'predict_proba'):
                    pred = fitted_model.predict_proba(X_holdout)[:, 1]
                else:
                    pred = fitted_model.predict(X_holdout)
                holdout_predictions.append(pred)
                
                self.logger.info(f"Trained model: {name}")
            
            # Learn blending weights
            holdout_predictions = np.column_stack(holdout_predictions)
            self._learn_blending_weights(holdout_predictions, y_holdout)
            
            # Retrain models on full dataset
            for i, (name, model) in enumerate(self.models):
                fitted_model = clone(model)
                fitted_model.fit(X, y)
                self.fitted_models[i] = (name, fitted_model)
            
            self.logger.info("Model blending training completed")
            return self
            
        except Exception as e:
            self.logger.error(f"Error training model blender: {e}")
            raise
    
    def _learn_blending_weights(self, predictions: np.ndarray, y_true: pd.Series):
        """
        Learn optimal blending weights.
        
        Args:
            predictions: Holdout predictions from base models
            y_true: True labels for holdout set
        """
        try:
            if self.blending_method == 'linear':
                # Simple linear blending with non-negative weights
                from scipy.optimize import minimize
                
                def objective(weights):
                    weights = weights / np.sum(weights)  # Normalize
                    blended = np.dot(predictions, weights)
                    return -roc_auc_score(y_true, blended)
                
                # Optimize weights
                n_models = predictions.shape[1]
                initial_weights = np.ones(n_models) / n_models
                constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
                bounds = [(0, 1) for _ in range(n_models)]
                
                result = minimize(objective, initial_weights, 
                                bounds=bounds, constraints=constraints)
                
                self.blending_weights = result.x
                
            elif self.blending_method == 'nonlinear':
                # Use a simple neural network for blending
                from sklearn.neural_network import MLPRegressor
                
                self.blender_model = MLPRegressor(
                    hidden_layer_sizes=(50,), random_state=42, max_iter=1000
                )
                self.blender_model.fit(predictions, y_true)
                
            elif self.blending_method == 'rank':
                # Rank-based blending
                from scipy.stats import rankdata
                
                # Convert predictions to ranks
                ranked_predictions = np.column_stack([
                    rankdata(predictions[:, i]) for i in range(predictions.shape[1])
                ])
                
                # Simple average of ranks
                self.blending_weights = np.ones(predictions.shape[1]) / predictions.shape[1]
                
            else:
                raise ValueError(f"Unknown blending method: {self.blending_method}")
            
            self.logger.info(f"Learned blending weights using {self.blending_method} method")
            if self.blending_weights is not None:
                weight_dict = {name: weight for (name, _), weight in 
                             zip(self.models, self.blending_weights)}
                self.logger.info(f"Blending weights: {weight_dict}")
                
        except Exception as e:
            self.logger.error(f"Error learning blending weights: {e}")
            # Fallback to equal weights
            self.blending_weights = np.ones(predictions.shape[1]) / predictions.shape[1]
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities using model blending.
        
        Args:
            X: Feature matrix
            
        Returns:
            Blended probabilities
        """
        try:
            if not self.fitted_models:
                raise ValueError("Blender not fitted. Call fit() first.")
            
            # Get predictions from all models
            all_predictions = []
            for name, model in self.fitted_models:
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)[:, 1]
                else:
                    pred = model.predict(X)
                all_predictions.append(pred)
            
            all_predictions = np.column_stack(all_predictions)
            
            if self.blending_method == 'nonlinear' and self.blender_model:
                # Use trained blender model
                blended_proba = self.blender_model.predict(all_predictions)
                # Clip to [0, 1] range
                blended_proba = np.clip(blended_proba, 0, 1)
                return np.column_stack([1 - blended_proba, blended_proba])
                
            elif self.blending_method == 'rank':
                # Rank-based blending
                from scipy.stats import rankdata
                ranked_predictions = np.column_stack([
                    rankdata(all_predictions[:, i]) for i in range(all_predictions.shape[1])
                ])
                blended_proba = np.dot(ranked_predictions, self.blending_weights)
                # Normalize ranks to [0, 1]
                blended_proba = (blended_proba - blended_proba.min()) / (
                    blended_proba.max() - blended_proba.min())
                return np.column_stack([1 - blended_proba, blended_proba])
                
            else:
                # Linear blending
                blended_proba = np.dot(all_predictions, self.blending_weights)
                return np.column_stack([1 - blended_proba, blended_proba])
                
        except Exception as e:
            self.logger.error(f"Error making blended predictions: {e}")
            raise
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make binary predictions using model blending.
        
        Args:
            X: Feature matrix
            
        Returns:
            Binary predictions
        """
        probabilities = self.predict_proba(X)
        return (probabilities[:, 1] >= 0.5).astype(int)


def create_advanced_ensemble(config: Dict[str, Any]) -> Dict[str, BaseEstimator]:
    """
    Create various advanced ensemble models based on configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary of ensemble models
    """
    ensembles = {}
    
    try:
        # Define base models
        base_models = [
            RandomForestClassifier(n_estimators=100, random_state=42),
            LogisticRegression(random_state=42, max_iter=1000)
        ]
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            base_models.append(
                xgb.XGBClassifier(random_state=42, eval_metric='logloss')
            )
        
        # Add CatBoost if available
        if CATBOOST_AVAILABLE:
            base_models.append(
                cb.CatBoostClassifier(random_state=42, verbose=False)
            )
        
        # Create stacking ensemble
        if config.get('use_stacking', True):
            ensembles['stacking'] = StackingEnsemble(
                base_models=base_models,
                meta_model=LogisticRegression(random_state=42),
                cv_folds=config.get('cv_folds', 5)
            )
        
        # Create voting classifier
        if config.get('use_voting', True):
            estimators = [(f'model_{i}', model) for i, model in enumerate(base_models)]
            ensembles['voting'] = AdvancedVotingClassifier(
                estimators=estimators,
                voting='soft',
                adaptive_weights=True
            )
        
        # Create model blender
        if config.get('use_blending', True):
            model_list = [(f'model_{i}', model) for i, model in enumerate(base_models)]
            ensembles['blending'] = ModelBlender(
                models=model_list,
                blending_method=config.get('blending_method', 'linear')
            )
        
        logging.info(f"Created {len(ensembles)} advanced ensemble models")
        return ensembles
        
    except Exception as e:
        logging.error(f"Error creating advanced ensembles: {e}")
        return {}

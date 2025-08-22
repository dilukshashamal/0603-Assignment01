#!/usr/bin/env python3
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional, Union
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class TemporalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract temporal features from time-based data.
    """
    
    def __init__(self, date_columns: List[str] = None,
                 tenure_column: str = 'tenure',
                 reference_date: str = None):
        """
        Initialize temporal feature extractor.
        
        Args:
            date_columns: List of date column names
            tenure_column: Name of tenure column
            reference_date: Reference date for calculations
        """
        self.date_columns = date_columns or []
        self.tenure_column = tenure_column
        self.reference_date = reference_date
        self.logger = logging.getLogger(__name__)
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """Fit the transformer (no-op for this transformer)."""
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features by extracting temporal features.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features with temporal features
        """
        try:
            X_transformed = X.copy()
            
            # Extract tenure-based features
            if self.tenure_column in X_transformed.columns:
                X_transformed = self._extract_tenure_features(X_transformed)
            
            # Extract date-based features
            for date_col in self.date_columns:
                if date_col in X_transformed.columns:
                    X_transformed = self._extract_date_features(X_transformed, date_col)
            
            # Create temporal segments
            X_transformed = self._create_temporal_segments(X_transformed)
            
            self.logger.info(f"Created {X_transformed.shape[1] - X.shape[1]} temporal features")
            return X_transformed
            
        except Exception as e:
            self.logger.error(f"Error in temporal feature extraction: {e}")
            return X
    
    def _extract_tenure_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Extract features based on customer tenure."""
        try:
            tenure = X[self.tenure_column]
            
            # Basic tenure transformations
            X['tenure_log'] = np.log1p(tenure)
            X['tenure_sqrt'] = np.sqrt(tenure)
            X['tenure_squared'] = tenure ** 2
            
            # Tenure segments
            X['tenure_segment'] = pd.cut(tenure, 
                                       bins=[0, 12, 24, 48, float('inf')],
                                       labels=['new', 'short', 'medium', 'long'])
            
            # Tenure milestones
            X['tenure_milestone_1yr'] = (tenure >= 12).astype(int)
            X['tenure_milestone_2yr'] = (tenure >= 24).astype(int)
            X['tenure_milestone_4yr'] = (tenure >= 48).astype(int)
            
            # Customer lifecycle stage
            X['lifecycle_stage'] = 'retention'
            X.loc[tenure <= 6, 'lifecycle_stage'] = 'acquisition'
            X.loc[(tenure > 6) & (tenure <= 24), 'lifecycle_stage'] = 'growth'
            
            # Time-based patterns
            X['tenure_quartile'] = pd.qcut(tenure, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error extracting tenure features: {e}")
            return X
    
    def _extract_date_features(self, X: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """Extract features from date columns."""
        try:
            # Convert to datetime if not already
            dates = pd.to_datetime(X[date_col], errors='coerce')
            
            # Extract date components
            X[f'{date_col}_year'] = dates.dt.year
            X[f'{date_col}_month'] = dates.dt.month
            X[f'{date_col}_day'] = dates.dt.day
            X[f'{date_col}_quarter'] = dates.dt.quarter
            X[f'{date_col}_dayofweek'] = dates.dt.dayofweek
            X[f'{date_col}_dayofyear'] = dates.dt.dayofyear
            X[f'{date_col}_weekofyear'] = dates.dt.isocalendar().week
            
            # Seasonal features
            X[f'{date_col}_is_weekend'] = (dates.dt.dayofweek >= 5).astype(int)
            X[f'{date_col}_is_month_start'] = dates.dt.is_month_start.astype(int)
            X[f'{date_col}_is_month_end'] = dates.dt.is_month_end.astype(int)
            X[f'{date_col}_is_quarter_start'] = dates.dt.is_quarter_start.astype(int)
            X[f'{date_col}_is_quarter_end'] = dates.dt.is_quarter_end.astype(int)
            
            # Reference date calculations
            if self.reference_date:
                ref_date = pd.to_datetime(self.reference_date)
                X[f'{date_col}_days_since_ref'] = (ref_date - dates).dt.days
                X[f'{date_col}_months_since_ref'] = (ref_date - dates).dt.days / 30.44
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error extracting date features from {date_col}: {e}")
            return X
    
    def _create_temporal_segments(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create temporal customer segments."""
        try:
            if self.tenure_column not in X.columns:
                return X
            
            tenure = X[self.tenure_column]
            
            # RFM-style temporal segments (based on tenure)
            # Recency: How recent is the customer (inverse of tenure for churn context)
            X['recency_score'] = pd.qcut(tenure, q=5, labels=[5, 4, 3, 2, 1])
            
            # Customer maturity index
            X['customer_maturity'] = np.where(
                tenure <= 3, 'very_new',
                np.where(tenure <= 12, 'new',
                        np.where(tenure <= 36, 'established', 'mature'))
            )
            
            # Churn risk segments based on tenure patterns
            X['tenure_risk_segment'] = 'medium'
            X.loc[tenure <= 6, 'tenure_risk_segment'] = 'high'
            X.loc[tenure >= 48, 'tenure_risk_segment'] = 'low'
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating temporal segments: {e}")
            return X


class InteractionFeatureCreator(BaseEstimator, TransformerMixin):
    """
    Create interaction features between variables.
    """
    
    def __init__(self, numerical_features: List[str] = None,
                 categorical_features: List[str] = None,
                 max_interactions: int = 50,
                 interaction_types: List[str] = None):
        """
        Initialize interaction feature creator.
        
        Args:
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            max_interactions: Maximum number of interaction features to create
            interaction_types: Types of interactions to create
        """
        self.numerical_features = numerical_features or []
        self.categorical_features = categorical_features or []
        self.max_interactions = max_interactions
        self.interaction_types = interaction_types or ['multiply', 'divide', 'add', 'subtract']
        self.selected_interactions = []
        self.logger = logging.getLogger(__name__)
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """Fit the transformer to identify important interactions."""
        try:
            # Auto-detect feature types if not provided
            if not self.numerical_features:
                self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
            if not self.categorical_features:
                self.categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            # Generate potential interactions
            potential_interactions = self._generate_potential_interactions(X)
            
            # Select best interactions using mutual information if target is provided
            if y is not None:
                self.selected_interactions = self._select_best_interactions(X, y, potential_interactions)
            else:
                self.selected_interactions = potential_interactions[:self.max_interactions]
            
            self.logger.info(f"Selected {len(self.selected_interactions)} interaction features")
            return self
            
        except Exception as e:
            self.logger.error(f"Error fitting interaction feature creator: {e}")
            self.selected_interactions = []
            return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features by creating interaction features.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features with interaction features
        """
        try:
            X_transformed = X.copy()
            
            # Create selected interaction features
            for interaction in self.selected_interactions:
                feature_name = interaction['name']
                feature_func = interaction['func']
                
                try:
                    X_transformed[feature_name] = feature_func(X_transformed)
                except Exception as e:
                    self.logger.warning(f"Failed to create interaction {feature_name}: {e}")
                    continue
            
            self.logger.info(f"Created {len(self.selected_interactions)} interaction features")
            return X_transformed
            
        except Exception as e:
            self.logger.error(f"Error in interaction feature creation: {e}")
            return X
    
    def _generate_potential_interactions(self, X: pd.DataFrame) -> List[Dict]:
        """Generate potential interaction features."""
        interactions = []
        
        try:
            # Numerical × Numerical interactions
            for i, feat1 in enumerate(self.numerical_features):
                for feat2 in self.numerical_features[i+1:]:
                    if feat1 in X.columns and feat2 in X.columns:
                        
                        # Multiplication
                        if 'multiply' in self.interaction_types:
                            interactions.append({
                                'name': f'{feat1}_x_{feat2}',
                                'func': lambda df, f1=feat1, f2=feat2: df[f1] * df[f2],
                                'type': 'numerical_multiply'
                            })
                        
                        # Division (with safety check)
                        if 'divide' in self.interaction_types:
                            interactions.append({
                                'name': f'{feat1}_div_{feat2}',
                                'func': lambda df, f1=feat1, f2=feat2: np.where(
                                    df[f2] != 0, df[f1] / df[f2], 0),
                                'type': 'numerical_divide'
                            })
                        
                        # Addition
                        if 'add' in self.interaction_types:
                            interactions.append({
                                'name': f'{feat1}_plus_{feat2}',
                                'func': lambda df, f1=feat1, f2=feat2: df[f1] + df[f2],
                                'type': 'numerical_add'
                            })
                        
                        # Subtraction
                        if 'subtract' in self.interaction_types:
                            interactions.append({
                                'name': f'{feat1}_minus_{feat2}',
                                'func': lambda df, f1=feat1, f2=feat2: df[f1] - df[f2],
                                'type': 'numerical_subtract'
                            })
            
            # Categorical × Numerical interactions
            for cat_feat in self.categorical_features:
                for num_feat in self.numerical_features:
                    if cat_feat in X.columns and num_feat in X.columns:
                        # Group statistics
                        interactions.append({
                            'name': f'{num_feat}_mean_by_{cat_feat}',
                            'func': lambda df, cf=cat_feat, nf=num_feat: df.groupby(cf)[nf].transform('mean'),
                            'type': 'categorical_numerical'
                        })
                        
                        interactions.append({
                            'name': f'{num_feat}_std_by_{cat_feat}',
                            'func': lambda df, cf=cat_feat, nf=num_feat: df.groupby(cf)[nf].transform('std').fillna(0),
                            'type': 'categorical_numerical'
                        })
            
            # Categorical × Categorical interactions
            for i, feat1 in enumerate(self.categorical_features):
                for feat2 in self.categorical_features[i+1:]:
                    if feat1 in X.columns and feat2 in X.columns:
                        interactions.append({
                            'name': f'{feat1}_and_{feat2}',
                            'func': lambda df, f1=feat1, f2=feat2: df[f1].astype(str) + '_' + df[f2].astype(str),
                            'type': 'categorical_combine'
                        })
            
            return interactions[:self.max_interactions * 3]  # Generate more than needed for selection
            
        except Exception as e:
            self.logger.error(f"Error generating potential interactions: {e}")
            return []
    
    def _select_best_interactions(self, X: pd.DataFrame, y: pd.Series, 
                                interactions: List[Dict]) -> List[Dict]:
        """Select best interaction features using mutual information."""
        try:
            interaction_scores = []
            
            for interaction in interactions:
                try:
                    # Create the interaction feature
                    feature_values = interaction['func'](X)
                    
                    # Handle categorical features
                    if interaction['type'] in ['categorical_combine', 'categorical_numerical']:
                        # Convert to numeric codes for mutual info
                        if feature_values.dtype == 'object':
                            feature_values = pd.Categorical(feature_values).codes
                    
                    # Calculate mutual information score
                    feature_values = feature_values.fillna(0)
                    if len(np.unique(feature_values)) > 1:  # Must have variance
                        score = mutual_info_classif(
                            feature_values.values.reshape(-1, 1), y
                        )[0]
                        interaction_scores.append((interaction, score))
                
                except Exception as e:
                    self.logger.warning(f"Failed to score interaction {interaction['name']}: {e}")
                    continue
            
            # Sort by score and select top interactions
            interaction_scores.sort(key=lambda x: x[1], reverse=True)
            selected = [interaction for interaction, _ in interaction_scores[:self.max_interactions]]
            
            return selected
            
        except Exception as e:
            self.logger.error(f"Error selecting best interactions: {e}")
            return interactions[:self.max_interactions]


class DomainSpecificFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create domain-specific features for telecom churn prediction.
    """
    
    def __init__(self, business_rules: Dict[str, Any] = None):
        """
        Initialize domain-specific feature engineer.
        
        Args:
            business_rules: Business rules and thresholds
        """
        self.business_rules = business_rules or {}
        self.logger = logging.getLogger(__name__)
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """Fit the transformer (no-op for this transformer)."""
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features by creating domain-specific features.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features with domain-specific features
        """
        try:
            X_transformed = X.copy()
            
            # Create telecom-specific features
            X_transformed = self._create_usage_features(X_transformed)
            X_transformed = self._create_financial_features(X_transformed)
            X_transformed = self._create_service_features(X_transformed)
            X_transformed = self._create_behavioral_features(X_transformed)
            X_transformed = self._create_loyalty_features(X_transformed)
            
            self.logger.info(f"Created {X_transformed.shape[1] - X.shape[1]} domain-specific features")
            return X_transformed
            
        except Exception as e:
            self.logger.error(f"Error in domain-specific feature engineering: {e}")
            return X
    
    def _create_usage_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create usage-based features."""
        try:
            # Data usage efficiency
            if all(col in X.columns for col in ['TotalCharges', 'MonthlyCharges']):
                X['value_per_dollar'] = X['TotalCharges'] / (X['MonthlyCharges'] + 1)
                X['monthly_charge_ratio'] = X['MonthlyCharges'] / (X['TotalCharges'] + 1)
            
            # Service intensity
            service_cols = [col for col in X.columns if 'Service' in col or 'service' in col]
            if service_cols:
                X['total_services'] = X[service_cols].sum(axis=1)
                X['service_density'] = X['total_services'] / len(service_cols)
            
            # Contract and payment method combinations
            if all(col in X.columns for col in ['Contract', 'PaymentMethod']):
                X['contract_payment_combo'] = X['Contract'].astype(str) + '_' + X['PaymentMethod'].astype(str)
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating usage features: {e}")
            return X
    
    def _create_financial_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create financial behavior features."""
        try:
            # Spending patterns
            if all(col in X.columns for col in ['TotalCharges', 'MonthlyCharges', 'tenure']):
                X['average_monthly_spend'] = X['TotalCharges'] / (X['tenure'] + 1)
                X['spending_acceleration'] = X['MonthlyCharges'] / (X['average_monthly_spend'] + 1)
                X['total_value_score'] = X['TotalCharges'] * X['tenure']
            
            # Payment risk indicators
            if 'PaymentMethod' in X.columns:
                high_risk_payment = ['Electronic check', 'Mailed check']
                X['high_risk_payment'] = X['PaymentMethod'].isin(high_risk_payment).astype(int)
                X['auto_payment'] = (~X['PaymentMethod'].isin(high_risk_payment)).astype(int)
            
            # Financial segments
            if 'MonthlyCharges' in X.columns:
                X['spend_tier'] = pd.qcut(X['MonthlyCharges'], q=4, 
                                        labels=['low', 'medium', 'high', 'premium'])
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating financial features: {e}")
            return X
    
    def _create_service_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create service adoption features."""
        try:
            # Internet and phone service combinations
            if all(col in X.columns for col in ['InternetService', 'PhoneService']):
                X['service_type'] = 'None'
                X.loc[X['PhoneService'] == 'Yes', 'service_type'] = 'Phone'
                X.loc[X['InternetService'] != 'No', 'service_type'] = 'Internet'
                X.loc[(X['PhoneService'] == 'Yes') & (X['InternetService'] != 'No'), 'service_type'] = 'Both'
            
            # Premium service adoption
            premium_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                              'TechSupport', 'StreamingTV', 'StreamingMovies']
            available_premium = [col for col in premium_services if col in X.columns]
            
            if available_premium:
                X['premium_services_count'] = X[available_premium].apply(
                    lambda row: sum(row == 'Yes'), axis=1
                )
                X['premium_adoption_rate'] = X['premium_services_count'] / len(available_premium)
                X['has_premium_services'] = (X['premium_services_count'] > 0).astype(int)
            
            # Service bundling score
            if 'InternetService' in X.columns:
                X['fiber_customer'] = (X['InternetService'] == 'Fiber optic').astype(int)
                X['dsl_customer'] = (X['InternetService'] == 'DSL').astype(int)
                X['no_internet'] = (X['InternetService'] == 'No').astype(int)
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating service features: {e}")
            return X
    
    def _create_behavioral_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create behavioral pattern features."""
        try:
            # Contract commitment level
            if 'Contract' in X.columns:
                commitment_scores = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
                X['commitment_level'] = X['Contract'].map(commitment_scores).fillna(0)
                X['short_term_contract'] = (X['Contract'] == 'Month-to-month').astype(int)
                X['long_term_contract'] = (X['Contract'] == 'Two year').astype(int)
            
            # Customer profile complexity
            if all(col in X.columns for col in ['Partner', 'Dependents']):
                X['family_size'] = (X['Partner'] == 'Yes').astype(int) + (X['Dependents'] == 'Yes').astype(int)
                X['single_customer'] = ((X['Partner'] == 'No') & (X['Dependents'] == 'No')).astype(int)
                X['family_customer'] = (X['family_size'] > 0).astype(int)
            
            # Customer demographics
            if all(col in X.columns for col in ['gender', 'SeniorCitizen']):
                X['senior_male'] = ((X['gender'] == 'Male') & (X['SeniorCitizen'] == 1)).astype(int)
                X['senior_female'] = ((X['gender'] == 'Female') & (X['SeniorCitizen'] == 1)).astype(int)
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating behavioral features: {e}")
            return X
    
    def _create_loyalty_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create customer loyalty and risk features."""
        try:
            # Tenure-based loyalty scores
            if 'tenure' in X.columns:
                X['loyalty_score'] = np.log1p(X['tenure'])
                X['new_customer'] = (X['tenure'] <= 3).astype(int)
                X['established_customer'] = (X['tenure'] > 24).astype(int)
                X['vulnerable_period'] = ((X['tenure'] > 3) & (X['tenure'] <= 12)).astype(int)
            
            # Customer lifetime value proxy
            if all(col in X.columns for col in ['TotalCharges', 'tenure', 'MonthlyCharges']):
                X['clv_proxy'] = X['TotalCharges'] + (X['MonthlyCharges'] * 12)  # Current + 1 year projection
                X['revenue_per_month_tenure'] = X['TotalCharges'] / (X['tenure'] + 1)
            
            # Risk indicators
            if all(col in X.columns for col in ['Contract', 'PaymentMethod', 'tenure']):
                # Combine multiple risk factors
                risk_score = 0
                if 'Contract' in X.columns:
                    risk_score += (X['Contract'] == 'Month-to-month').astype(int) * 2
                if 'PaymentMethod' in X.columns:
                    risk_score += X['PaymentMethod'].isin(['Electronic check']).astype(int)
                if 'tenure' in X.columns:
                    risk_score += (X['tenure'] <= 6).astype(int)
                
                X['churn_risk_score'] = risk_score
                X['high_churn_risk'] = (risk_score >= 2).astype(int)
            
            return X
            
        except Exception as e:
            self.logger.error(f"Error creating loyalty features: {e}")
            return X


class AdvancedFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Advanced feature selection using multiple methods.
    """
    
    def __init__(self, selection_methods: List[str] = None,
                 k_features: int = 50,
                 variance_threshold: float = 0.01):
        """
        Initialize advanced feature selector.
        
        Args:
            selection_methods: Methods to use for feature selection
            k_features: Number of top features to select
            variance_threshold: Minimum variance threshold
        """
        self.selection_methods = selection_methods or ['variance', 'univariate', 'mutual_info']
        self.k_features = k_features
        self.variance_threshold = variance_threshold
        self.selected_features = []
        self.feature_scores = {}
        self.logger = logging.getLogger(__name__)
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """
        Fit the feature selector.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Self for method chaining
        """
        try:
            feature_importance_scores = {}
            
            # Variance-based selection
            if 'variance' in self.selection_methods:
                variance_scores = self._variance_selection(X)
                feature_importance_scores['variance'] = variance_scores
            
            # Univariate selection
            if 'univariate' in self.selection_methods and y is not None:
                univariate_scores = self._univariate_selection(X, y)
                feature_importance_scores['univariate'] = univariate_scores
            
            # Mutual information selection
            if 'mutual_info' in self.selection_methods and y is not None:
                mutual_info_scores = self._mutual_info_selection(X, y)
                feature_importance_scores['mutual_info'] = mutual_info_scores
            
            # Combine scores and select features
            self.feature_scores = feature_importance_scores
            self.selected_features = self._combine_selections(feature_importance_scores, X.columns)
            
            self.logger.info(f"Selected {len(self.selected_features)} features from {X.shape[1]} total features")
            return self
            
        except Exception as e:
            self.logger.error(f"Error fitting feature selector: {e}")
            self.selected_features = X.columns.tolist()[:self.k_features]
            return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform by selecting features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Selected features
        """
        try:
            if not self.selected_features:
                self.logger.warning("No features selected. Returning original features.")
                return X
            
            # Select only the features that exist in X
            available_features = [f for f in self.selected_features if f in X.columns]
            
            if not available_features:
                self.logger.warning("None of the selected features found in input. Returning original features.")
                return X
            
            return X[available_features]
            
        except Exception as e:
            self.logger.error(f"Error transforming features: {e}")
            return X
    
    def _variance_selection(self, X: pd.DataFrame) -> Dict[str, float]:
        """Select features based on variance."""
        try:
            numeric_features = X.select_dtypes(include=[np.number])
            variances = numeric_features.var()
            
            # Normalize variances to 0-1 scale
            if variances.max() > 0:
                normalized_variances = variances / variances.max()
            else:
                normalized_variances = variances
            
            return normalized_variances.to_dict()
            
        except Exception as e:
            self.logger.error(f"Error in variance selection: {e}")
            return {}
    
    def _univariate_selection(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Select features using univariate statistical tests."""
        try:
            numeric_features = X.select_dtypes(include=[np.number])
            
            if numeric_features.empty:
                return {}
            
            # Use f_classif for classification
            selector = SelectKBest(score_func=f_classif, k='all')
            selector.fit(numeric_features.fillna(0), y)
            
            scores = dict(zip(numeric_features.columns, selector.scores_))
            
            # Normalize scores
            max_score = max(scores.values()) if scores else 1
            normalized_scores = {k: v / max_score for k, v in scores.items()}
            
            return normalized_scores
            
        except Exception as e:
            self.logger.error(f"Error in univariate selection: {e}")
            return {}
    
    def _mutual_info_selection(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Select features using mutual information."""
        try:
            numeric_features = X.select_dtypes(include=[np.number])
            
            if numeric_features.empty:
                return {}
            
            # Calculate mutual information
            mi_scores = mutual_info_classif(numeric_features.fillna(0), y)
            scores = dict(zip(numeric_features.columns, mi_scores))
            
            # Normalize scores
            max_score = max(scores.values()) if scores else 1
            normalized_scores = {k: v / max_score for k, v in scores.items()}
            
            return normalized_scores
            
        except Exception as e:
            self.logger.error(f"Error in mutual info selection: {e}")
            return {}
    
    def _combine_selections(self, feature_scores: Dict[str, Dict[str, float]], 
                          all_features: List[str]) -> List[str]:
        """Combine multiple feature selection methods."""
        try:
            # Calculate combined scores
            combined_scores = {}
            
            for feature in all_features:
                total_score = 0
                method_count = 0
                
                for method, scores in feature_scores.items():
                    if feature in scores:
                        total_score += scores[feature]
                        method_count += 1
                
                if method_count > 0:
                    combined_scores[feature] = total_score / method_count
                else:
                    combined_scores[feature] = 0
            
            # Sort features by combined score and select top k
            sorted_features = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
            selected = [feature for feature, _ in sorted_features[:self.k_features]]
            
            return selected
            
        except Exception as e:
            self.logger.error(f"Error combining feature selections: {e}")
            return all_features[:self.k_features]


def create_advanced_feature_pipeline(config: Dict[str, Any]) -> List[BaseEstimator]:
    """
    Create a comprehensive feature engineering pipeline.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of feature engineering transformers
    """
    pipeline_steps = []
    
    try:
        # Temporal feature extraction
        if config.get('use_temporal_features', True):
            temporal_extractor = TemporalFeatureExtractor(
                date_columns=config.get('date_columns', []),
                tenure_column=config.get('tenure_column', 'tenure')
            )
            pipeline_steps.append(('temporal', temporal_extractor))
        
        # Domain-specific features
        if config.get('use_domain_features', True):
            domain_engineer = DomainSpecificFeatureEngineer(
                business_rules=config.get('business_rules', {})
            )
            pipeline_steps.append(('domain', domain_engineer))
        
        # Interaction features
        if config.get('use_interaction_features', True):
            interaction_creator = InteractionFeatureCreator(
                max_interactions=config.get('max_interactions', 30),
                interaction_types=config.get('interaction_types', ['multiply', 'divide'])
            )
            pipeline_steps.append(('interactions', interaction_creator))
        
        # Feature selection
        if config.get('use_feature_selection', True):
            feature_selector = AdvancedFeatureSelector(
                k_features=config.get('k_features', 50),
                selection_methods=config.get('selection_methods', ['variance', 'mutual_info'])
            )
            pipeline_steps.append(('selection', feature_selector))
        
        logging.info(f"Created feature engineering pipeline with {len(pipeline_steps)} steps")
        return pipeline_steps
        
    except Exception as e:
        logging.error(f"Error creating feature engineering pipeline: {e}")
        return []

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, OrdinalEncoder, 
    TargetEncoder, StandardScaler
)
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EncodingError(Exception):
    """Custom exception for encoding errors."""
    pass

class FeatureEncodingStrategy(ABC):
    """Abstract base class for feature encoding strategies."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureEncodingStrategy':
        """Fit the encoding strategy."""
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted strategy."""
        pass
    
    @abstractmethod
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        pass
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding."""
        pass
    
    def encode_features(self, X: pd.DataFrame, columns: Optional[List[str]] = None, **kwargs) -> pd.DataFrame:
        """Backward compatibility method for encoding features."""
        if columns is not None:
            self.columns = columns
        return self.fit_transform(X, **kwargs)

class LabelEncodingStrategy(FeatureEncodingStrategy, BaseEstimator, TransformerMixin):
    """Label encoding for categorical variables."""
    
    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns
        self.encoders_ = {}
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'LabelEncodingStrategy':
        """Fit label encoders."""
        try:
            logger.info("Fitting label encoders")
            
            # Auto-detect categorical columns if not specified
            if self.columns is None:
                self.columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            # Fit encoder for each categorical column
            for col in self.columns:
                if col in X.columns:
                    encoder = LabelEncoder()
                    # Handle missing values by creating a temporary category
                    temp_data = X[col].fillna('__MISSING__')
                    encoder.fit(temp_data)
                    self.encoders_[col] = encoder
                    self.fitted_columns_.append(col)
            
            logger.info(f"Label encoders fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting label encoders: {str(e)}")
            raise EncodingError(f"Failed to fit label encoders: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted label encoders."""
        try:
            if not self.encoders_:
                raise EncodingError("Label encoders not fitted. Call fit() first.")
            
            X_encoded = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_encoded.columns:
                    # Handle missing values
                    temp_data = X_encoded[col].fillna('__MISSING__')
                    
                    # Handle new categories not seen during fit
                    encoded_values = []
                    for val in temp_data:
                        try:
                            encoded_values.append(self.encoders_[col].transform([val])[0])
                        except ValueError:
                            # New category, use a default value (encoded missing)
                            encoded_values.append(self.encoders_[col].transform(['__MISSING__'])[0])
                    
                    X_encoded[col] = encoded_values
            
            logger.info("Label encoding transformation completed")
            return X_encoded
            
        except Exception as e:
            logger.error(f"Error in label encoding transform: {str(e)}")
            raise EncodingError(f"Label encoding transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding."""
        # Label encoding preserves column names
        return self.fitted_columns_

class OneHotEncodingStrategy(FeatureEncodingStrategy, BaseEstimator, TransformerMixin):
    """One-hot encoding for categorical variables."""
    
    def __init__(
        self, 
        columns: Optional[List[str]] = None,
        drop: str = 'first',
        handle_unknown: str = 'ignore',
        max_categories: int = 20
    ):
        self.columns = columns
        self.drop = drop
        self.handle_unknown = handle_unknown
        self.max_categories = max_categories
        self.encoder_ = None
        self.fitted_columns_ = []
        self.feature_names_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OneHotEncodingStrategy':
        """Fit one-hot encoder."""
        try:
            logger.info("Fitting one-hot encoder")
            
            # Check for empty DataFrame
            if X.empty:
                raise ValueError("Cannot fit encoder on empty DataFrame")
            
            # Auto-detect categorical columns if not specified
            if self.columns is None:
                categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
                # Filter by max categories
                self.columns = []
                for col in categorical_cols:
                    if X[col].nunique() <= self.max_categories:
                        self.columns.append(col)
                    else:
                        logger.warning(f"Column {col} has {X[col].nunique()} categories, exceeding max_categories={self.max_categories}")
            
            if not self.columns:
                logger.warning("No columns selected for one-hot encoding")
                return self
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            
            if self.fitted_columns_:
                # Prepare data (handle missing values)
                X_prep = X[self.fitted_columns_].fillna('__MISSING__')
                
                # Fit encoder
                self.encoder_ = OneHotEncoder(
                    drop=self.drop,
                    handle_unknown=self.handle_unknown,
                    sparse_output=False
                )
                self.encoder_.fit(X_prep)
                
                # Generate feature names
                self.feature_names_ = self.encoder_.get_feature_names_out(self.fitted_columns_)
            
            logger.info(f"One-hot encoder fitted for {len(self.fitted_columns_)} columns, generating {len(self.feature_names_)} features")
            return self
            
        except ValueError as e:
            # Re-raise ValueError as-is for better test compatibility
            raise e
        except Exception as e:
            logger.error(f"Error fitting one-hot encoder: {str(e)}")
            raise EncodingError(f"Failed to fit one-hot encoder: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted one-hot encoder."""
        try:
            if self.encoder_ is None and self.fitted_columns_:
                raise EncodingError("One-hot encoder not fitted. Call fit() first.")
            
            X_encoded = X.copy()
            
            if self.fitted_columns_ and self.encoder_ is not None:
                # Prepare data
                X_prep = X[self.fitted_columns_].fillna('__MISSING__')
                
                # Transform
                encoded_array = self.encoder_.transform(X_prep)
                
                # Create DataFrame with encoded features
                encoded_df = pd.DataFrame(
                    encoded_array,
                    columns=self.feature_names_,
                    index=X.index
                )
                
                # Drop original columns and add encoded columns
                X_encoded = X_encoded.drop(columns=self.fitted_columns_)
                X_encoded = pd.concat([X_encoded, encoded_df], axis=1)
            
            logger.info("One-hot encoding transformation completed")
            return X_encoded
            
        except Exception as e:
            logger.error(f"Error in one-hot encoding transform: {str(e)}")
            raise EncodingError(f"One-hot encoding transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding."""
        return list(self.feature_names_)

class OrdinalEncodingStrategy(FeatureEncodingStrategy, BaseEstimator, TransformerMixin):
    """Ordinal encoding for categorical variables with natural ordering."""
    
    def __init__(
        self, 
        columns: Optional[List[str]] = None,
        categories: Optional[Dict[str, List[str]]] = None
    ):
        self.columns = columns
        self.categories = categories or {}
        self.encoder_ = None
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OrdinalEncodingStrategy':
        """Fit ordinal encoder."""
        try:
            logger.info("Fitting ordinal encoder")
            
            # Auto-detect categorical columns if not specified
            if self.columns is None:
                self.columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            
            if not self.fitted_columns_:
                logger.warning("No columns selected for ordinal encoding")
                return self
            
            # Prepare categories for encoder
            categories_list = []
            for col in self.fitted_columns_:
                if col in self.categories:
                    # Use predefined ordering
                    categories_list.append(self.categories[col])
                else:
                    # Use natural ordering (sorted unique values)
                    unique_vals = sorted(X[col].dropna().unique())
                    categories_list.append(unique_vals)
            
            # Fit encoder
            self.encoder_ = OrdinalEncoder(
                categories=categories_list,
                handle_unknown='use_encoded_value',
                unknown_value=-1
            )
            
            # Prepare data (handle missing values)
            X_prep = X[self.fitted_columns_].fillna('__MISSING__')
            self.encoder_.fit(X_prep)
            
            logger.info(f"Ordinal encoder fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting ordinal encoder: {str(e)}")
            raise EncodingError(f"Failed to fit ordinal encoder: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted ordinal encoder."""
        try:
            if self.encoder_ is None and self.fitted_columns_:
                raise EncodingError("Ordinal encoder not fitted. Call fit() first.")
            
            X_encoded = X.copy()
            
            if self.fitted_columns_ and self.encoder_ is not None:
                # Prepare data
                X_prep = X[self.fitted_columns_].fillna('__MISSING__')
                
                # Transform
                encoded_array = self.encoder_.transform(X_prep)
                
                # Replace original columns with encoded values
                for i, col in enumerate(self.fitted_columns_):
                    X_encoded[col] = encoded_array[:, i]
            
            logger.info("Ordinal encoding transformation completed")
            return X_encoded
            
        except Exception as e:
            logger.error(f"Error in ordinal encoding transform: {str(e)}")
            raise EncodingError(f"Ordinal encoding transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding."""
        return self.fitted_columns_

class TargetEncodingStrategy(FeatureEncodingStrategy, BaseEstimator, TransformerMixin):
    """Target encoding for categorical variables using target statistics."""
    
    def __init__(
        self, 
        columns: Optional[List[str]] = None,
        smoothing: float = 1.0,
        min_samples_leaf: int = 1
    ):
        self.columns = columns
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.encoders_ = {}
        self.fitted_columns_ = []
        self.global_mean_ = 0.0
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'TargetEncodingStrategy':
        """Fit target encoder."""
        try:
            if y is None:
                raise EncodingError("Target encoding requires target variable (y)")
            
            logger.info("Fitting target encoder")
            
            # Auto-detect categorical columns if not specified
            if self.columns is None:
                self.columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            self.global_mean_ = y.mean()
            
            # Fit encoder for each categorical column
            for col in self.fitted_columns_:
                if col in X.columns:
                    # Calculate target statistics for each category
                    col_data = X[col].fillna('__MISSING__')
                    target_stats = pd.DataFrame({
                        col: col_data,
                        'target': y
                    }).groupby(col).agg({
                        'target': ['mean', 'count']
                    }).reset_index()
                    
                    # Flatten column names
                    target_stats.columns = [col, 'mean', 'count']
                    
                    # Apply smoothing
                    target_stats['encoded'] = (
                        (target_stats['count'] * target_stats['mean'] + self.smoothing * self.global_mean_) /
                        (target_stats['count'] + self.smoothing)
                    )
                    
                    # Store encoding mapping
                    encoding_map = dict(zip(target_stats[col], target_stats['encoded']))
                    self.encoders_[col] = encoding_map
            
            logger.info(f"Target encoder fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting target encoder: {str(e)}")
            raise EncodingError(f"Failed to fit target encoder: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted target encoder."""
        try:
            if not self.encoders_:
                raise EncodingError("Target encoder not fitted. Call fit() first.")
            
            X_encoded = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_encoded.columns:
                    # Handle missing values
                    col_data = X_encoded[col].fillna('__MISSING__')
                    
                    # Apply encoding
                    encoded_values = []
                    for val in col_data:
                        if val in self.encoders_[col]:
                            encoded_values.append(self.encoders_[col][val])
                        else:
                            # Unknown category, use global mean
                            encoded_values.append(self.global_mean_)
                    
                    X_encoded[col] = encoded_values
            
            logger.info("Target encoding transformation completed")
            return X_encoded
            
        except Exception as e:
            logger.error(f"Error in target encoding transform: {str(e)}")
            raise EncodingError(f"Target encoding transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding."""
        return self.fitted_columns_

class FeatureEncodingAnalyzer:
    """Analyze categorical features and recommend encoding strategies."""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_categorical_features(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Analyze categorical features and provide encoding recommendations."""
        try:
            logger.info("Analyzing categorical features")
            
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            analysis = {
                'total_categorical_columns': len(categorical_cols),
                'column_analysis': {},
                'encoding_recommendations': {}
            }
            
            for col in categorical_cols:
                col_analysis = self._analyze_column(X[col], y)
                analysis['column_analysis'][col] = col_analysis
                
                # Generate recommendation
                recommendation = self._recommend_encoding(col_analysis, y is not None)
                analysis['encoding_recommendations'][col] = recommendation
            
            self.analysis_results = analysis
            logger.info(f"Categorical feature analysis completed for {len(categorical_cols)} columns")
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing categorical features: {str(e)}")
            raise EncodingError(f"Feature analysis failed: {str(e)}")
    
    def _analyze_column(self, column: pd.Series, y: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Analyze individual categorical column."""
        unique_count = column.nunique()
        total_count = len(column)
        missing_count = column.isnull().sum()
        
        analysis = {
            'unique_count': unique_count,
            'missing_count': missing_count,
            'missing_percentage': (missing_count / total_count) * 100 if total_count > 0 else 0,
            'cardinality': 'high' if unique_count > 20 else 'medium' if unique_count > 5 else 'low',
            'top_categories': column.value_counts().head().to_dict()
        }
        
        # Target correlation if target is available
        if y is not None:
            try:
                target_correlation = self._calculate_target_correlation(column, y)
                analysis['target_correlation'] = target_correlation
            except Exception as e:
                logger.warning(f"Could not calculate target correlation: {str(e)}")
                analysis['target_correlation'] = None
        
        return analysis
    
    def _calculate_target_correlation(self, column: pd.Series, y: pd.Series) -> float:
        """Calculate correlation between categorical column and target."""
        # Use target mean by category as a simple correlation measure
        category_means = pd.DataFrame({
            'category': column,
            'target': y
        }).groupby('category')['target'].mean()
        
        # Calculate variance of category means as correlation measure
        return float(category_means.var())
    
    def _recommend_encoding(self, col_analysis: Dict[str, Any], has_target: bool) -> str:
        """Recommend encoding strategy based on column analysis."""
        unique_count = col_analysis['unique_count']
        cardinality = col_analysis['cardinality']
        
        if cardinality == 'low' and unique_count <= 5:
            return 'onehot'
        elif cardinality == 'medium' and unique_count <= 20:
            if has_target and col_analysis.get('target_correlation', 0) > 0.01:
                return 'target'
            else:
                return 'onehot'
        elif cardinality == 'high':
            if has_target:
                return 'target'
            else:
                return 'label'
        else:
            return 'label'

class FeatureEncoder:
    """Main class for comprehensive feature encoding."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None, strategy=None):
        self.config = self._load_config(config_path)
        self.analyzer = FeatureEncodingAnalyzer()
        self.fitted_encoders = {}
        self.encoding_metadata = {}
        self.strategy = strategy  # For backward compatibility
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('data_processing', {}).get('encoding', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {'default_strategy': 'auto'}
    
    def encode_features(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        strategy: str = 'auto',
        column_strategies: Optional[Dict[str, str]] = None,
        return_metadata: bool = False
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
        try:
            # Handle backward compatibility with strategy objects
            if self.strategy is not None:
                # If strategy object was passed to constructor, use it directly
                if hasattr(self.strategy, 'encode_features'):
                    result = self.strategy.encode_features(X, y)
                    return result if return_metadata else result
                
            logger.info(f"Starting feature encoding with strategy: {strategy}")
            
            # Analyze categorical features
            analysis = self.analyzer.analyze_categorical_features(X, y)
            
            # Determine encoding strategies
            if strategy == 'auto':
                strategies = analysis['encoding_recommendations']
            else:
                categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
                strategies = {col: strategy for col in categorical_cols}
            
            # Override with column-specific strategies
            if column_strategies:
                strategies.update(column_strategies)
            
            # Apply encoding
            X_encoded = X.copy()
            encoding_metadata = {
                'strategies_used': strategies,
                'encoders_fitted': {},
                'original_columns': list(X.columns),
                'categorical_columns_processed': [],
                'feature_count_change': 0
            }
            
            original_feature_count = len(X.columns)
            
            for col, col_strategy in strategies.items():
                if col not in X_encoded.columns:
                    continue
                
                # Initialize appropriate encoder
                if col_strategy == 'label':
                    encoder = LabelEncodingStrategy(columns=[col])
                elif col_strategy == 'onehot':
                    encoder = OneHotEncodingStrategy(
                        columns=[col],
                        max_categories=self.config.get('onehot_max_categories', 20)
                    )
                elif col_strategy == 'ordinal':
                    encoder = OrdinalEncodingStrategy(columns=[col])
                elif col_strategy == 'target':
                    if y is None:
                        logger.warning(f"Target encoding requested for {col} but no target provided, using label encoding")
                        encoder = LabelEncodingStrategy(columns=[col])
                    else:
                        encoder = TargetEncodingStrategy(
                            columns=[col],
                            smoothing=self.config.get('target_smoothing', 1.0)
                        )
                else:
                    logger.warning(f"Unknown strategy {col_strategy} for column {col}, using label encoding")
                    encoder = LabelEncodingStrategy(columns=[col])
                
                # Fit and transform
                X_encoded = encoder.fit_transform(X_encoded, y)
                
                # Store encoder and metadata
                self.fitted_encoders[col] = encoder
                encoding_metadata['encoders_fitted'][col] = type(encoder).__name__
                encoding_metadata['categorical_columns_processed'].append(col)
            
            # Calculate feature count change
            final_feature_count = len(X_encoded.columns)
            encoding_metadata['feature_count_change'] = final_feature_count - original_feature_count
            encoding_metadata['final_columns'] = list(X_encoded.columns)
            
            self.encoding_metadata = encoding_metadata
            
            logger.info(f"Feature encoding completed. Features changed from {original_feature_count} to {final_feature_count}")
            
            metadata = {
                'analysis': analysis,
                'encoding': encoding_metadata
            }
            
            return (X_encoded, metadata) if return_metadata else X_encoded
            
        except ValueError as e:
            # Re-raise ValueError as-is for better test compatibility
            raise e
        except Exception as e:
            logger.error(f"Error encoding features: {str(e)}")
            raise EncodingError(f"Feature encoding failed: {str(e)}")
    
    def transform_new_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted encoders."""
        try:
            if not self.fitted_encoders:
                raise EncodingError("No encoders fitted. Call encode_features() first.")
            
            X_encoded = X.copy()
            
            for col, encoder in self.fitted_encoders.items():
                if col in X_encoded.columns:
                    X_encoded = encoder.transform(X_encoded)
            
            logger.info("New data transformation completed")
            return X_encoded
            
        except Exception as e:
            logger.error(f"Error transforming new data: {str(e)}")
            raise EncodingError(f"Transform failed: {str(e)}")

# Example usage and testing
if __name__ == "__main__":
    # Create sample data with categorical features
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'numeric1': np.random.normal(0, 1, 1000),
        'low_cardinality': np.random.choice(['A', 'B', 'C'], 1000),
        'medium_cardinality': np.random.choice([f'Cat_{i}' for i in range(10)], 1000),
        'high_cardinality': np.random.choice([f'Item_{i}' for i in range(50)], 1000),
        'target': np.random.choice([0, 1], 1000)
    })
    
    print("Sample data info:")
    print(sample_data.dtypes)
    print("\nCategorical column cardinalities:")
    for col in ['low_cardinality', 'medium_cardinality', 'high_cardinality']:
        print(f"{col}: {sample_data[col].nunique()} unique values")
    
    # Test feature encoder
    encoder = FeatureEncoder()
    try:
        X = sample_data.drop('target', axis=1)
        y = sample_data['target']
        
        X_encoded, metadata = encoder.encode_features(X, y, strategy='auto')
        print(f"\nOriginal features: {len(X.columns)}")
        print(f"Encoded features: {len(X_encoded.columns)}")
        print(f"Feature count change: {metadata['encoding']['feature_count_change']}")
        print(f"Strategies used: {metadata['encoding']['strategies_used']}")
        
    except Exception as e:
        print(f"Error in example: {str(e)}")

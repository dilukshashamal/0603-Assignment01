import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import KBinsDiscretizer
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BinningError(Exception):
    """Custom exception for binning errors."""
    pass

class FeatureBinningStrategy(ABC):
    """Abstract base class for feature binning strategies."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureBinningStrategy':
        """Fit the binning strategy."""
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
    def get_bin_edges(self) -> Dict[str, np.ndarray]:
        """Get bin edges for each binned column."""
        pass
    
    def bin_feature(self, X, **kwargs):
        """Backward compatibility method for binning features."""
        # Handle both Series and DataFrame input
        if isinstance(X, pd.Series):
            # Convert Series to DataFrame
            df = pd.DataFrame({X.name or 'feature': X})
            result = self.fit_transform(df, **kwargs)
            # Return just the binned column as Series
            binned_col = [col for col in result.columns if col.endswith('_binned')]
            if binned_col:
                return result[binned_col[0]]
            return result.iloc[:, -1]  # Last column if no _binned suffix
        else:
            return self.fit_transform(X, **kwargs)

class UniformBinningStrategy(FeatureBinningStrategy, BaseEstimator, TransformerMixin):
    """Uniform width binning strategy."""
    
    def __init__(self, columns: Optional[List[str]] = None, n_bins: int = 5):
        self.columns = columns
        self.n_bins = n_bins
        self.bin_edges_ = {}
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'UniformBinningStrategy':
        """Fit uniform binning."""
        try:
            logger.info(f"Fitting uniform binning with {self.n_bins} bins")
            
            # Auto-detect numerical columns if not specified
            if self.columns is None:
                self.columns = X.select_dtypes(include=[np.number]).columns.tolist()
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            
            # Calculate bin edges for each column
            for col in self.fitted_columns_:
                if col in X.columns:
                    non_null_data = X[col].dropna()
                    if len(non_null_data) > 0:
                        min_val = non_null_data.min()
                        max_val = non_null_data.max()
                        # Create n_bins+1 edges for n_bins bins
                        edges = np.linspace(min_val, max_val, self.n_bins + 1)
                        # Adjust the last edge slightly to include max value
                        edges[-1] = edges[-1] + 1e-6
                        self.bin_edges_[col] = edges
            
            logger.info(f"Uniform binning fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting uniform binning: {str(e)}")
            raise BinningError(f"Failed to fit uniform binning: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted uniform binning."""
        try:
            if not self.bin_edges_:
                raise BinningError("Uniform binning not fitted. Call fit() first.")
            
            X_binned = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_binned.columns and col in self.bin_edges_:
                    # Apply binning
                    binned_values = pd.cut(
                        X_binned[col], 
                        bins=self.bin_edges_[col], 
                        labels=False, 
                        include_lowest=True
                    )
                    X_binned[f"{col}_binned"] = binned_values
            
            logger.info("Uniform binning transformation completed")
            return X_binned
            
        except Exception as e:
            logger.error(f"Error in uniform binning transform: {str(e)}")
            raise BinningError(f"Uniform binning transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_bin_edges(self) -> Dict[str, np.ndarray]:
        """Get bin edges for each binned column."""
        return self.bin_edges_.copy()

class QuantileBinningStrategy(FeatureBinningStrategy, BaseEstimator, TransformerMixin):
    """Quantile-based binning strategy."""
    
    def __init__(self, columns: Optional[List[str]] = None, n_bins: int = 5):
        self.columns = columns
        self.n_bins = n_bins
        self.bin_edges_ = {}
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'QuantileBinningStrategy':
        """Fit quantile binning."""
        try:
            logger.info(f"Fitting quantile binning with {self.n_bins} bins")
            
            if self.columns is None:
                self.columns = X.select_dtypes(include=[np.number]).columns.tolist()
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            
            # Calculate quantile-based bin edges for each column
            for col in self.fitted_columns_:
                if col in X.columns:
                    non_null_data = X[col].dropna()
                    if len(non_null_data) > 0:
                        # Calculate quantiles
                        quantiles = np.linspace(0, 1, self.n_bins + 1)
                        edges = non_null_data.quantile(quantiles).values
                        # Remove duplicates and ensure monotonicity
                        edges = np.unique(edges)
                        if len(edges) < 2:
                            # If all values are the same, create artificial bins
                            val = edges[0]
                            edges = np.array([val - 1e-6, val + 1e-6])
                        self.bin_edges_[col] = edges
            
            logger.info(f"Quantile binning fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting quantile binning: {str(e)}")
            raise BinningError(f"Failed to fit quantile binning: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted quantile binning."""
        try:
            if not self.bin_edges_:
                raise BinningError("Quantile binning not fitted. Call fit() first.")
            
            X_binned = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_binned.columns and col in self.bin_edges_:
                    # Apply binning
                    binned_values = pd.cut(
                        X_binned[col], 
                        bins=self.bin_edges_[col], 
                        labels=False, 
                        include_lowest=True,
                        duplicates='drop'
                    )
                    X_binned[f"{col}_binned"] = binned_values
            
            logger.info("Quantile binning transformation completed")
            return X_binned
            
        except Exception as e:
            logger.error(f"Error in quantile binning transform: {str(e)}")
            raise BinningError(f"Quantile binning transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_bin_edges(self) -> Dict[str, np.ndarray]:
        """Get bin edges for each binned column."""
        return self.bin_edges_.copy()

class CustomBinningStrategy(FeatureBinningStrategy, BaseEstimator, TransformerMixin):
    """Custom binning strategy with user-defined bin edges."""
    
    def __init__(self, bin_definitions: Dict[str, List[float]]):
        self.bin_definitions = bin_definitions
        self.bin_edges_ = {}
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'CustomBinningStrategy':
        """Fit custom binning."""
        try:
            logger.info("Fitting custom binning")
            
            self.fitted_columns_ = [col for col in self.bin_definitions.keys() if col in X.columns]
            
            # Validate and store bin edges
            for col in self.fitted_columns_:
                edges = np.array(self.bin_definitions[col])
                if len(edges) < 2:
                    raise BinningError(f"Column {col} must have at least 2 bin edges")
                if not np.all(edges[:-1] <= edges[1:]):
                    raise BinningError(f"Bin edges for column {col} must be in non-decreasing order")
                self.bin_edges_[col] = edges
            
            logger.info(f"Custom binning fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting custom binning: {str(e)}")
            raise BinningError(f"Failed to fit custom binning: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted custom binning."""
        try:
            if not self.bin_edges_:
                raise BinningError("Custom binning not fitted. Call fit() first.")
            
            X_binned = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_binned.columns and col in self.bin_edges_:
                    # Apply binning
                    binned_values = pd.cut(
                        X_binned[col], 
                        bins=self.bin_edges_[col], 
                        labels=False, 
                        include_lowest=True
                    )
                    X_binned[f"{col}_binned"] = binned_values
            
            logger.info("Custom binning transformation completed")
            return X_binned
            
        except Exception as e:
            logger.error(f"Error in custom binning transform: {str(e)}")
            raise BinningError(f"Custom binning transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_bin_edges(self) -> Dict[str, np.ndarray]:
        """Get bin edges for each binned column."""
        return self.bin_edges_.copy()

class OptimalBinningStrategy(FeatureBinningStrategy, BaseEstimator, TransformerMixin):
    """Optimal binning strategy using target-based optimization."""
    
    def __init__(self, columns: Optional[List[str]] = None, max_bins: int = 10, min_bin_size: float = 0.05):
        self.columns = columns
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size
        self.bin_edges_ = {}
        self.fitted_columns_ = []
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OptimalBinningStrategy':
        """Fit optimal binning."""
        try:
            if y is None:
                logger.warning("Optimal binning works best with target variable. Using quantile binning as fallback.")
                fallback = QuantileBinningStrategy(self.columns, self.max_bins)
                return fallback.fit(X, y)
            
            logger.info(f"Fitting optimal binning with max {self.max_bins} bins")
            
            if self.columns is None:
                self.columns = X.select_dtypes(include=[np.number]).columns.tolist()
            
            self.fitted_columns_ = [col for col in self.columns if col in X.columns]
            
            # Calculate optimal bin edges for each column
            for col in self.fitted_columns_:
                if col in X.columns:
                    edges = self._find_optimal_bins(X[col], y)
                    self.bin_edges_[col] = edges
            
            logger.info(f"Optimal binning fitted for {len(self.fitted_columns_)} columns")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting optimal binning: {str(e)}")
            raise BinningError(f"Failed to fit optimal binning: {str(e)}")
    
    def _find_optimal_bins(self, column: pd.Series, y: pd.Series) -> np.ndarray:
        """Find optimal bin edges using target-based analysis."""
        try:
            # Remove missing values
            mask = ~(column.isnull() | y.isnull())
            col_clean = column[mask]
            y_clean = y[mask]
            
            if len(col_clean) == 0:
                return np.array([0, 1])
            
            # Start with uniform bins and iteratively optimize
            min_val, max_val = col_clean.min(), col_clean.max()
            
            if min_val == max_val:
                return np.array([min_val - 1e-6, max_val + 1e-6])
            
            # Use decision tree-like approach to find optimal splits
            edges = [min_val]
            current_data = pd.DataFrame({'feature': col_clean, 'target': y_clean}).sort_values('feature')
            
            for _ in range(self.max_bins - 1):
                best_split = self._find_best_split(current_data, edges[-1], max_val)
                if best_split is None:
                    break
                edges.append(best_split)
            
            edges.append(max_val + 1e-6)
            return np.array(edges)
            
        except Exception as e:
            logger.warning(f"Error in optimal binning for column, using quantile fallback: {str(e)}")
            # Fallback to quantile binning
            quantiles = np.linspace(0, 1, self.max_bins + 1)
            return column.quantile(quantiles).values
    
    def _find_best_split(self, data: pd.DataFrame, min_val: float, max_val: float) -> Optional[float]:
        """Find the best split point for optimal binning."""
        try:
            # Only consider points that would create bins with minimum size
            min_samples = int(len(data) * self.min_bin_size)
            if len(data) < 2 * min_samples:
                return None
            
            # Calculate target rate for current data
            overall_rate = data['target'].mean()
            
            best_split = None
            best_score = -1
            
            # Try different split points
            unique_values = data['feature'].unique()
            candidate_splits = np.percentile(unique_values, np.linspace(10, 90, 9))
            
            for split_point in candidate_splits:
                if split_point <= min_val or split_point >= max_val:
                    continue
                
                left_data = data[data['feature'] <= split_point]
                right_data = data[data['feature'] > split_point]
                
                # Check minimum bin size
                if len(left_data) < min_samples or len(right_data) < min_samples:
                    continue
                
                # Calculate information gain or similar metric
                left_rate = left_data['target'].mean() if len(left_data) > 0 else overall_rate
                right_rate = right_data['target'].mean() if len(right_data) > 0 else overall_rate
                
                # Simple metric: difference in target rates
                score = abs(left_rate - right_rate)
                
                if score > best_score:
                    best_score = score
                    best_split = split_point
            
            return best_split if best_score > 0.01 else None  # Minimum improvement threshold
            
        except Exception as e:
            logger.warning(f"Error finding best split: {str(e)}")
            return None
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted optimal binning."""
        try:
            if not self.bin_edges_:
                raise BinningError("Optimal binning not fitted. Call fit() first.")
            
            X_binned = X.copy()
            
            for col in self.fitted_columns_:
                if col in X_binned.columns and col in self.bin_edges_:
                    # Apply binning
                    binned_values = pd.cut(
                        X_binned[col], 
                        bins=self.bin_edges_[col], 
                        labels=False, 
                        include_lowest=True
                    )
                    X_binned[f"{col}_binned"] = binned_values
            
            logger.info("Optimal binning transformation completed")
            return X_binned
            
        except Exception as e:
            logger.error(f"Error in optimal binning transform: {str(e)}")
            raise BinningError(f"Optimal binning transform failed: {str(e)}")
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def get_bin_edges(self) -> Dict[str, np.ndarray]:
        """Get bin edges for each binned column."""
        return self.bin_edges_.copy()

class FeatureBinningAnalyzer:
    """Analyze numerical features and recommend binning strategies."""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_for_binning(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Analyze features and provide binning recommendations."""
        try:
            logger.info("Analyzing features for binning")
            
            numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            
            analysis = {
                'total_numerical_columns': len(numerical_cols),
                'column_analysis': {},
                'binning_recommendations': {}
            }
            
            for col in numerical_cols:
                col_analysis = self._analyze_column_for_binning(X[col], y)
                analysis['column_analysis'][col] = col_analysis
                
                # Generate recommendation
                recommendation = self._recommend_binning(col_analysis, y is not None)
                analysis['binning_recommendations'][col] = recommendation
            
            self.analysis_results = analysis
            logger.info(f"Binning analysis completed for {len(numerical_cols)} columns")
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing features for binning: {str(e)}")
            raise BinningError(f"Binning analysis failed: {str(e)}")
    
    def _analyze_column_for_binning(self, column: pd.Series, y: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Analyze individual column for binning suitability."""
        non_null_data = column.dropna()
        
        if len(non_null_data) == 0:
            return {
                'unique_count': 0,
                'distribution_type': 'unknown',
                'target_correlation': 0,
                'binning_suitable': False
            }
        
        unique_count = non_null_data.nunique()
        total_count = len(non_null_data)
        
        # Distribution analysis
        if unique_count < 5:
            distribution_type = 'discrete'
        elif unique_count / total_count < 0.05:
            distribution_type = 'semi_discrete'
        else:
            distribution_type = 'continuous'
        
        # Target correlation if available
        target_correlation = 0
        if y is not None:
            try:
                # Calculate correlation between binned feature and target
                temp_bins = pd.qcut(column, q=5, duplicates='drop', labels=False)
                correlation_data = pd.DataFrame({'binned': temp_bins, 'target': y})
                bin_means = correlation_data.groupby('binned')['target'].mean()
                target_correlation = float(bin_means.var()) if len(bin_means) > 1 else 0
            except Exception:
                target_correlation = 0
        
        binning_suitable = (
            distribution_type == 'continuous' and 
            unique_count >= 10 and 
            (target_correlation > 0.001 if y is not None else True)
        )
        
        return {
            'unique_count': unique_count,
            'distribution_type': distribution_type,
            'target_correlation': target_correlation,
            'binning_suitable': binning_suitable
        }
    
    def _recommend_binning(self, col_analysis: Dict[str, Any], has_target: bool) -> str:
        """Recommend binning strategy based on analysis."""
        if not col_analysis['binning_suitable']:
            return 'none'
        
        distribution_type = col_analysis['distribution_type']
        target_correlation = col_analysis['target_correlation']
        
        if has_target and target_correlation > 0.01:
            return 'optimal'
        elif distribution_type == 'continuous':
            return 'quantile'
        else:
            return 'uniform'

class FeatureBinner:
    """Main class for comprehensive feature binning."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None, strategy=None):
        self.config = self._load_config(config_path)
        self.analyzer = FeatureBinningAnalyzer()
        self.fitted_binners = {}
        self.binning_metadata = {}
        self.strategy = strategy  # For backward compatibility
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('data_processing', {}).get('binning', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {'default_strategy': 'quantile', 'default_bins': 5}
    
    def bin_features(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        strategy: str = 'auto',
        column_strategies: Optional[Dict[str, str]] = None,
        n_bins: int = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        try:
            logger.info(f"Starting feature binning with strategy: {strategy}")
            
            if n_bins is None:
                n_bins = self.config.get('default_bins', 5)
            
            # Analyze features for binning
            analysis = self.analyzer.analyze_for_binning(X, y)
            
            # Determine binning strategies
            if strategy == 'auto':
                strategies = analysis['binning_recommendations']
            else:
                numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
                strategies = {col: strategy for col in numerical_cols if analysis['column_analysis'][col]['binning_suitable']}
            
            # Override with column-specific strategies
            if column_strategies:
                strategies.update(column_strategies)
            
            # Apply binning
            X_binned = X.copy()
            binning_metadata = {
                'strategies_used': strategies,
                'binners_fitted': {},
                'original_columns': list(X.columns),
                'binned_columns_created': [],
                'bin_edges': {}
            }
            
            for col, col_strategy in strategies.items():
                if col not in X_binned.columns or col_strategy == 'none':
                    continue
                
                # Initialize appropriate binner
                if col_strategy == 'uniform':
                    binner = UniformBinningStrategy(columns=[col], n_bins=n_bins)
                elif col_strategy == 'quantile':
                    binner = QuantileBinningStrategy(columns=[col], n_bins=n_bins)
                elif col_strategy == 'optimal':
                    max_bins = self.config.get('optimal_max_bins', n_bins)
                    min_bin_size = self.config.get('optimal_min_bin_size', 0.05)
                    binner = OptimalBinningStrategy(
                        columns=[col], 
                        max_bins=max_bins, 
                        min_bin_size=min_bin_size
                    )
                elif col_strategy == 'custom':
                    # Custom binning requires predefined edges
                    custom_edges = self.config.get('custom_bin_edges', {})
                    if col in custom_edges:
                        binner = CustomBinningStrategy({col: custom_edges[col]})
                    else:
                        logger.warning(f"No custom edges defined for {col}, using quantile binning")
                        binner = QuantileBinningStrategy(columns=[col], n_bins=n_bins)
                else:
                    logger.warning(f"Unknown strategy {col_strategy} for column {col}, using quantile binning")
                    binner = QuantileBinningStrategy(columns=[col], n_bins=n_bins)
                
                # Fit and transform
                X_binned = binner.fit_transform(X_binned, y)
                
                # Store binner and metadata
                self.fitted_binners[col] = binner
                binning_metadata['binners_fitted'][col] = type(binner).__name__
                binning_metadata['binned_columns_created'].append(f"{col}_binned")
                binning_metadata['bin_edges'][col] = binner.get_bin_edges()[col].tolist()
            
            self.binning_metadata = binning_metadata
            
            logger.info(f"Feature binning completed. Created {len(binning_metadata['binned_columns_created'])} binned columns")
            
            return X_binned, {
                'analysis': analysis,
                'binning': binning_metadata
            }
            
        except Exception as e:
            logger.error(f"Error binning features: {str(e)}")
            raise BinningError(f"Feature binning failed: {str(e)}")
    
    def transform_new_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted binners."""
        try:
            if not self.fitted_binners:
                raise BinningError("No binners fitted. Call bin_features() first.")
            
            X_binned = X.copy()
            
            for col, binner in self.fitted_binners.items():
                if col in X_binned.columns:
                    X_binned = binner.transform(X_binned)
            
            logger.info("New data binning transformation completed")
            return X_binned
            
        except Exception as e:
            logger.error(f"Error transforming new data: {str(e)}")
            raise BinningError(f"Transform failed: {str(e)}")
    
    def bin_feature(self, X, **kwargs):
        """Backward compatibility method for single feature binning."""
        # Handle backward compatibility with strategy objects
        if self.strategy is not None:
            # If strategy object was passed to constructor, use it directly
            if hasattr(self.strategy, 'bin_feature'):
                return self.strategy.bin_feature(X, **kwargs)
        
        # Handle both Series and DataFrame input
        if isinstance(X, pd.Series):
            # Convert Series to DataFrame
            df = pd.DataFrame({X.name or 'feature': X})
            result, _ = self.bin_features(df, **kwargs)
            return result.iloc[:, 0] if len(result.columns) == 1 else result
        else:
            result, _ = self.bin_features(X, **kwargs)
            return result

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for binning
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'continuous_var': np.random.normal(50, 15, 1000),
        'skewed_var': np.random.exponential(2, 1000),
        'uniform_var': np.random.uniform(0, 100, 1000),
        'target': np.random.choice([0, 1], 1000, p=[0.7, 0.3])
    })
    
    print("Sample data for binning:")
    print(sample_data.describe())
    
    # Test feature binner
    binner = FeatureBinner()
    try:
        X = sample_data.drop('target', axis=1)
        y = sample_data['target']
        
        X_binned, metadata = binner.bin_features(X, y, strategy='auto', n_bins=5)
        print(f"\nBinning strategies used: {metadata['binning']['strategies_used']}")
        print(f"Binned columns created: {metadata['binning']['binned_columns_created']}")
        print(f"\nBin edges example for 'continuous_var': {metadata['binning']['bin_edges'].get('continuous_var', [])}")
        
        # Show binned data sample
        print("\nSample of binned data:")
        binned_cols = [col for col in X_binned.columns if '_binned' in col]
        print(X_binned[binned_cols].head())
        
    except Exception as e:
        print(f"Error in example: {str(e)}")

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, List, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, 
    MaxAbsScaler, QuantileTransformer, PowerTransformer
)
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureScalingStrategy(ABC):
    """Abstract base class for feature scaling strategies."""
    
    @abstractmethod
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Scale the features in the dataset."""
        pass
    
    @abstractmethod
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the scaling strategy."""
        pass


class StandardScalingStrategy(FeatureScalingStrategy):
    """
    Strategy for standard scaling (z-score normalization).
    
    Transforms features to have mean=0 and standard deviation=1.
    Formula: (x - mean) / std
    """
    
    def __init__(self, with_mean: bool = True, with_std: bool = True):
        """
        Initialize standard scaling strategy.
        
        Args:
            with_mean: Whether to center the data at zero
            with_std: Whether to scale to unit variance
        """
        self.with_mean = with_mean
        self.with_std = with_std
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply standard scaling to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with standardized features
            
        Raises:
            ValueError: If input data is invalid
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Initialize scaler
            self.scaler = StandardScaler(
                with_mean=self.with_mean,
                with_std=self.with_std
            )
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Standard scaling applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in standard scaling: {str(e)}")
            raise
    
    def inverse_transform(self, scaled_data: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform scaled data back to original scale.
        
        Args:
            scaled_data: DataFrame with scaled features
            
        Returns:
            DataFrame with features in original scale
        """
        if self.scaler is None or self.fitted_columns is None:
            raise ValueError("Scaler not fitted. Call scale_features first.")
        
        try:
            # Extract scaled columns
            scaled_columns = [col for col in self.fitted_columns if col in scaled_data.columns]
            
            if not scaled_columns:
                return scaled_data.copy()
            
            # Inverse transform
            original_values = self.scaler.inverse_transform(scaled_data[scaled_columns])
            
            # Create result DataFrame
            result_df = scaled_data.copy()
            result_df[scaled_columns] = original_values
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in inverse transform: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the standard scaling strategy."""
        info = {
            'strategy_type': 'standard_scaling',
            'with_mean': self.with_mean,
            'with_std': self.with_std,
            'description': 'Standardizes features to have mean=0 and std=1'
        }
        
        if self.scaler is not None:
            info.update({
                'fitted': True,
                'fitted_columns': self.fitted_columns,
                'mean_': self.scaler.mean_.tolist() if hasattr(self.scaler, 'mean_') else None,
                'scale_': self.scaler.scale_.tolist() if hasattr(self.scaler, 'scale_') else None
            })
        
        return info


class MinMaxScalingStrategy(FeatureScalingStrategy):
    """
    Strategy for min-max scaling (normalization).
    
    Transforms features to a fixed range [0, 1] or [min, max].
    Formula: (x - min) / (max - min)
    """
    
    def __init__(self, feature_range: Tuple[float, float] = (0, 1)):
        """
        Initialize min-max scaling strategy.
        
        Args:
            feature_range: Desired range of transformed data
        """
        self.feature_range = feature_range
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply min-max scaling to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with min-max scaled features
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Initialize scaler
            self.scaler = MinMaxScaler(feature_range=self.feature_range)
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Min-max scaling applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in min-max scaling: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the min-max scaling strategy."""
        info = {
            'strategy_type': 'minmax_scaling',
            'feature_range': self.feature_range,
            'description': f'Scales features to range {self.feature_range}'
        }
        
        if self.scaler is not None:
            info.update({
                'fitted': True,
                'fitted_columns': self.fitted_columns,
                'data_min_': self.scaler.data_min_.tolist() if hasattr(self.scaler, 'data_min_') else None,
                'data_max_': self.scaler.data_max_.tolist() if hasattr(self.scaler, 'data_max_') else None
            })
        
        return info


class RobustScalingStrategy(FeatureScalingStrategy):
    """
    Strategy for robust scaling using median and IQR.
    
    Uses statistics that are robust to outliers.
    Formula: (x - median) / IQR
    """
    
    def __init__(self, quantile_range: Tuple[float, float] = (25.0, 75.0),
                 with_centering: bool = True, with_scaling: bool = True):
        """
        Initialize robust scaling strategy.
        
        Args:
            quantile_range: Quantile range used to calculate scale
            with_centering: Whether to center the data at the median
            with_scaling: Whether to scale the data to IQR
        """
        self.quantile_range = quantile_range
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply robust scaling to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with robust scaled features
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Initialize scaler
            self.scaler = RobustScaler(
                quantile_range=self.quantile_range,
                with_centering=self.with_centering,
                with_scaling=self.with_scaling
            )
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Robust scaling applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in robust scaling: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the robust scaling strategy."""
        info = {
            'strategy_type': 'robust_scaling',
            'quantile_range': self.quantile_range,
            'with_centering': self.with_centering,
            'with_scaling': self.with_scaling,
            'description': 'Scales features using median and IQR (robust to outliers)'
        }
        
        if self.scaler is not None:
            info.update({
                'fitted': True,
                'fitted_columns': self.fitted_columns,
                'center_': self.scaler.center_.tolist() if hasattr(self.scaler, 'center_') else None,
                'scale_': self.scaler.scale_.tolist() if hasattr(self.scaler, 'scale_') else None
            })
        
        return info


class MaxAbsScalingStrategy(FeatureScalingStrategy):
    """
    Strategy for max absolute scaling.
    
    Scales features by their maximum absolute value.
    Results in values between -1 and 1.
    """
    
    def __init__(self):
        """Initialize max absolute scaling strategy."""
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply max absolute scaling to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with max absolute scaled features
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Initialize scaler
            self.scaler = MaxAbsScaler()
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Max absolute scaling applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in max absolute scaling: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the max absolute scaling strategy."""
        info = {
            'strategy_type': 'maxabs_scaling',
            'description': 'Scales features by maximum absolute value'
        }
        
        if self.scaler is not None:
            info.update({
                'fitted': True,
                'fitted_columns': self.fitted_columns,
                'max_abs_': self.scaler.max_abs_.tolist() if hasattr(self.scaler, 'max_abs_') else None
            })
        
        return info


class QuantileTransformStrategy(FeatureScalingStrategy):
    """
    Strategy for quantile transformation.
    
    Maps features to a uniform or normal distribution using quantiles.
    """
    
    def __init__(self, output_distribution: str = 'uniform', n_quantiles: int = 1000,
                 subsample: int = 100000, random_state: Optional[int] = None):
        """
        Initialize quantile transform strategy.
        
        Args:
            output_distribution: 'uniform' or 'normal'
            n_quantiles: Number of quantiles to estimate
            subsample: Maximum number of samples for quantile estimation
            random_state: Random state for reproducibility
        """
        self.output_distribution = output_distribution
        self.n_quantiles = n_quantiles
        self.subsample = subsample
        self.random_state = random_state
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply quantile transformation to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with quantile transformed features
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Initialize scaler
            self.scaler = QuantileTransformer(
                output_distribution=self.output_distribution,
                n_quantiles=min(self.n_quantiles, len(numeric_data)),
                subsample=self.subsample,
                random_state=self.random_state
            )
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Quantile transformation applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in quantile transformation: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the quantile transform strategy."""
        return {
            'strategy_type': 'quantile_transform',
            'output_distribution': self.output_distribution,
            'n_quantiles': self.n_quantiles,
            'subsample': self.subsample,
            'random_state': self.random_state,
            'description': f'Transforms features to {self.output_distribution} distribution using quantiles'
        }


class PowerTransformStrategy(FeatureScalingStrategy):
    """
    Strategy for power transformation (Box-Cox, Yeo-Johnson).
    
    Applies power transformations to make data more Gaussian-like.
    """
    
    def __init__(self, method: str = 'yeo-johnson', standardize: bool = True):
        """
        Initialize power transform strategy.
        
        Args:
            method: 'box-cox' or 'yeo-johnson'
            standardize: Whether to zero-mean, unit-variance normalize
        """
        self.method = method
        self.standardize = standardize
        self.scaler = None
        self.fitted_columns = None
        self.logger = logging.getLogger(__name__)
    
    def scale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply power transformation to numerical features.
        
        Args:
            data: Input DataFrame with numerical features
            
        Returns:
            DataFrame with power transformed features
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Select only numerical columns
            numeric_data = data.select_dtypes(include=[np.number])
            
            if numeric_data.empty:
                self.logger.warning("No numerical columns found for scaling")
                return data.copy()
            
            # Check for non-positive values if using Box-Cox
            if self.method == 'box-cox':
                if (numeric_data <= 0).any().any():
                    self.logger.warning("Box-Cox requires positive values. Switching to Yeo-Johnson.")
                    self.method = 'yeo-johnson'
            
            # Initialize scaler
            self.scaler = PowerTransformer(
                method=self.method,
                standardize=self.standardize
            )
            
            # Fit and transform
            scaled_values = self.scaler.fit_transform(numeric_data)
            
            # Create result DataFrame
            scaled_df = pd.DataFrame(
                scaled_values,
                columns=numeric_data.columns,
                index=numeric_data.index
            )
            
            # Store fitted column information
            self.fitted_columns = numeric_data.columns.tolist()
            
            # Combine with non-numerical columns if any
            result_df = data.copy()
            result_df[numeric_data.columns] = scaled_df
            
            self.logger.info(f"Power transformation applied to {len(numeric_data.columns)} columns")
            
            return result_df
            
        except Exception as e:
            self.logger.error(f"Error in power transformation: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the power transform strategy."""
        info = {
            'strategy_type': 'power_transform',
            'method': self.method,
            'standardize': self.standardize,
            'description': f'Applies {self.method} transformation for normality'
        }
        
        if self.scaler is not None:
            info.update({
                'fitted': True,
                'fitted_columns': self.fitted_columns,
                'lambdas_': self.scaler.lambdas_.tolist() if hasattr(self.scaler, 'lambdas_') else None
            })
        
        return info


class FeatureScaler:
    """
    Main feature scaler using strategy pattern.
    
    This class orchestrates different feature scaling strategies
    and provides a unified interface for feature scaling operations.
    """
    
    def __init__(self, strategy: FeatureScalingStrategy):
        """
        Initialize feature scaler with a strategy.
        
        Args:
            strategy: The feature scaling strategy to use
        """
        self.strategy = strategy
        self.logger = logging.getLogger(__name__)
        self.scaling_stats = {}
    
    def scale_features(self, data: pd.DataFrame, 
                      columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Scale features using the configured strategy.
        
        Args:
            data: Input DataFrame with features to scale
            columns: Specific columns to scale (None for all numerical)
            
        Returns:
            DataFrame with scaled features
            
        Raises:
            ValueError: If input data is invalid
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        try:
            # Filter to specific columns if requested
            if columns is not None:
                # Validate columns exist
                missing_cols = [col for col in columns if col not in data.columns]
                if missing_cols:
                    raise ValueError(f"Columns not found in data: {missing_cols}")
                
                # Create subset for scaling
                subset_data = data[columns].copy()
                other_data = data.drop(columns=columns)
                
                self.logger.info(f"Scaling specific columns: {columns}")
            else:
                subset_data = data.copy()
                other_data = pd.DataFrame()
                self.logger.info("Scaling all numerical columns")
            
            # Record initial statistics
            initial_shape = subset_data.shape
            initial_stats = self._calculate_stats(subset_data)
            
            # Apply scaling strategy
            scaled_subset = self.strategy.scale_features(subset_data)
            
            # Combine with non-scaled columns if any
            if not other_data.empty:
                result_data = pd.concat([scaled_subset, other_data], axis=1)
                # Maintain original column order
                result_data = result_data[data.columns]
            else:
                result_data = scaled_subset
            
            # Record final statistics
            final_stats = self._calculate_stats(scaled_subset)
            
            # Store scaling statistics
            self.scaling_stats = {
                'initial_shape': initial_shape,
                'final_shape': result_data.shape,
                'initial_stats': initial_stats,
                'final_stats': final_stats,
                'strategy_info': self.strategy.get_strategy_info()
            }
            
            self.logger.info("Feature scaling completed successfully")
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Feature scaling failed: {str(e)}")
            raise
    
    def _calculate_stats(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistics for numerical columns."""
        numeric_data = data.select_dtypes(include=[np.number])
        
        if numeric_data.empty:
            return {}
        
        return {
            'mean': numeric_data.mean().to_dict(),
            'std': numeric_data.std().to_dict(),
            'min': numeric_data.min().to_dict(),
            'max': numeric_data.max().to_dict(),
            'median': numeric_data.median().to_dict()
        }
    
    def set_strategy(self, strategy: FeatureScalingStrategy) -> None:
        """
        Change the feature scaling strategy.
        
        Args:
            strategy: New strategy to use
        """
        self.strategy = strategy
        self.logger.info(f"Strategy changed to {type(strategy).__name__}")
    
    def get_scaling_stats(self) -> Dict[str, Any]:
        """Get statistics from the last scaling operation."""
        return self.scaling_stats.copy()
    
    def inverse_transform(self, scaled_data: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform scaled data if supported by strategy.
        
        Args:
            scaled_data: DataFrame with scaled features
            
        Returns:
            DataFrame with features in original scale
        """
        if hasattr(self.strategy, 'inverse_transform'):
            return self.strategy.inverse_transform(scaled_data)
        else:
            raise NotImplementedError(
                f"Inverse transform not supported by {type(self.strategy).__name__}"
            )


# Factory function for creating scaling strategies
def create_scaling_strategy(strategy_type: str, **kwargs) -> FeatureScalingStrategy:
    """
    Factory function for creating feature scaling strategies.
    
    Args:
        strategy_type: Type of strategy ('standard', 'minmax', 'robust', 'maxabs', 'quantile', 'power')
        **kwargs: Additional parameters for the strategy
        
    Returns:
        Feature scaling strategy instance
        
    Raises:
        ValueError: If strategy type is not supported
    """
    strategies = {
        'standard': StandardScalingStrategy,
        'minmax': MinMaxScalingStrategy,
        'robust': RobustScalingStrategy,
        'maxabs': MaxAbsScalingStrategy,
        'quantile': QuantileTransformStrategy,
        'power': PowerTransformStrategy
    }
    
    if strategy_type not in strategies:
        raise ValueError(f"Unsupported strategy type: {strategy_type}. "
                        f"Available: {list(strategies.keys())}")
    
    return strategies[strategy_type](**kwargs)


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    data = pd.DataFrame({
        'feature1': np.random.normal(100, 15, 1000),
        'feature2': np.random.exponential(2, 1000),
        'feature3': np.random.uniform(0, 100, 1000),
        'category': np.random.choice(['A', 'B', 'C'], 1000)
    })
    
    print("Original data statistics:")
    print(data.describe())
    
    # Test different scaling strategies
    strategies = [
        ('Standard Scaling', StandardScalingStrategy()),
        ('MinMax Scaling', MinMaxScalingStrategy()),
        ('Robust Scaling', RobustScalingStrategy()),
        ('Max Absolute Scaling', MaxAbsScalingStrategy())
    ]
    
    for name, strategy in strategies:
        print(f"\n{name}:")
        print("-" * 50)
        
        scaler = FeatureScaler(strategy)
        scaled_data = scaler.scale_features(data)
        
        # Show statistics for numerical columns
        numeric_cols = scaled_data.select_dtypes(include=[np.number]).columns
        print(scaled_data[numeric_cols].describe())
        
        # Show strategy info
        stats = scaler.get_scaling_stats()
        print(f"Strategy: {stats['strategy_info']['strategy_type']}")

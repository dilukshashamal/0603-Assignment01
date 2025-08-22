"""
Missing Value Handling Module

This module provides comprehensive strategies for handling missing values
in datasets, including different imputation methods and dropping strategies.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, List
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


class MissingValueStrategy(ABC):
    """Abstract base class for missing value handling strategies."""
    
    @abstractmethod
    def handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        pass
    
    @abstractmethod
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the strategy."""
        pass


class DropMissingStrategy(MissingValueStrategy):
    """
    Strategy for dropping rows/columns with missing values.
    
    This strategy removes data points with missing values based on
    specified thresholds and axis parameters.
    """
    
    def __init__(self, axis: int = 0, thresh: Optional[int] = None, 
                 subset: Optional[List[str]] = None):
        """
        Initialize drop missing strategy.
        
        Args:
            axis: 0 to drop rows, 1 to drop columns
            thresh: Minimum number of non-null values required
            subset: List of column names to consider for dropping
        """
        self.axis = axis
        self.thresh = thresh
        self.subset = subset
        self.logger = logging.getLogger(__name__)
    
    def handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Drop rows or columns with missing values.
        
        Args:
            data: Input DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values dropped
            
        Raises:
            ValueError: If input data is invalid
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            initial_shape = data.shape
            
            # Drop missing values based on parameters
            cleaned_data = data.dropna(
                axis=self.axis,
                thresh=self.thresh,
                subset=self.subset
            )
            
            final_shape = cleaned_data.shape
            
            self.logger.info(
                f"Dropped missing values: {initial_shape} -> {final_shape}"
            )
            
            return cleaned_data
            
        except Exception as e:
            self.logger.error(f"Error dropping missing values: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the drop strategy."""
        return {
            'strategy_type': 'drop_missing',
            'axis': self.axis,
            'thresh': self.thresh,
            'subset': self.subset,
            'description': 'Drops rows/columns with missing values'
        }


class ImputeMissingStrategy(MissingValueStrategy):
    """
    Strategy for imputing missing values using various methods.
    
    Supports multiple imputation strategies including mean, median,
    mode, constant values, and advanced methods like KNN and iterative.
    """
    
    def __init__(self, strategy: str = 'mean', fill_value: Any = None,
                 n_neighbors: int = 5, max_iter: int = 10):
        """
        Initialize impute missing strategy.
        
        Args:
            strategy: Imputation strategy ('mean', 'median', 'mode', 'constant', 'knn', 'iterative')
            fill_value: Value to use for 'constant' strategy
            n_neighbors: Number of neighbors for KNN imputation
            max_iter: Maximum iterations for iterative imputation
        """
        self.strategy = strategy
        self.fill_value = fill_value
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.imputers = {}
        self.logger = logging.getLogger(__name__)
        
        # Validate strategy
        valid_strategies = ['mean', 'median', 'mode', 'constant', 'knn', 'iterative']
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy: {strategy}. Must be one of {valid_strategies}")
    
    def handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using the specified strategy.
        
        Args:
            data: Input DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values imputed
            
        Raises:
            ValueError: If input data is invalid
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            # Check if there are any missing values
            if not data.isnull().any().any():
                self.logger.info("No missing values found in dataset")
                return data.copy()
            
            initial_missing = data.isnull().sum().sum()
            imputed_data = data.copy()
            
            # Separate numeric and categorical columns
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            categorical_cols = data.select_dtypes(include=['object', 'category']).columns
            
            # Handle numeric columns
            if len(numeric_cols) > 0 and data[numeric_cols].isnull().any().any():
                imputed_data[numeric_cols] = self._impute_numeric_columns(
                    data[numeric_cols]
                )
            
            # Handle categorical columns
            if len(categorical_cols) > 0 and data[categorical_cols].isnull().any().any():
                imputed_data[categorical_cols] = self._impute_categorical_columns(
                    data[categorical_cols]
                )
            
            final_missing = imputed_data.isnull().sum().sum()
            
            self.logger.info(
                f"Imputed missing values: {initial_missing} -> {final_missing}"
            )
            
            return imputed_data
            
        except Exception as e:
            self.logger.error(f"Error imputing missing values: {str(e)}")
            raise
    
    def _impute_numeric_columns(self, numeric_data: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values in numeric columns."""
        if self.strategy in ['mean', 'median']:
            imputer = SimpleImputer(strategy=self.strategy)
            
        elif self.strategy == 'constant':
            fill_val = self.fill_value if self.fill_value is not None else 0
            imputer = SimpleImputer(strategy='constant', fill_value=fill_val)
            
        elif self.strategy == 'knn':
            imputer = KNNImputer(n_neighbors=self.n_neighbors)
            
        elif self.strategy == 'iterative':
            imputer = IterativeImputer(max_iter=self.max_iter, random_state=42)
            
        else:
            # Default to mean for unsupported strategies on numeric data
            imputer = SimpleImputer(strategy='mean')
        
        # Store imputer for potential future use
        imputer_key = f"numeric_{self.strategy}"
        self.imputers[imputer_key] = imputer
        
        # Fit and transform
        imputed_values = imputer.fit_transform(numeric_data)
        
        return pd.DataFrame(imputed_values, columns=numeric_data.columns, 
                          index=numeric_data.index)
    
    def _impute_categorical_columns(self, categorical_data: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values in categorical columns."""
        imputed_data = categorical_data.copy()
        
        for col in categorical_data.columns:
            if categorical_data[col].isnull().any():
                if self.strategy == 'mode':
                    # Use most frequent value
                    mode_value = categorical_data[col].mode()
                    fill_value = mode_value[0] if len(mode_value) > 0 else 'Unknown'
                    
                elif self.strategy == 'constant':
                    fill_value = self.fill_value if self.fill_value is not None else 'Unknown'
                    
                else:
                    # Default to mode for categorical data
                    mode_value = categorical_data[col].mode()
                    fill_value = mode_value[0] if len(mode_value) > 0 else 'Unknown'
                
                imputed_data[col] = imputed_data[col].fillna(fill_value)
        
        return imputed_data
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the imputation strategy."""
        return {
            'strategy_type': 'impute_missing',
            'strategy': self.strategy,
            'fill_value': self.fill_value,
            'n_neighbors': self.n_neighbors,
            'max_iter': self.max_iter,
            'description': f'Imputes missing values using {self.strategy} strategy'
        }


class AdvancedImputeStrategy(MissingValueStrategy):
    """
    Advanced imputation strategy with multiple methods combined.
    
    This strategy applies different imputation methods based on
    column characteristics and missing value patterns.
    """
    
    def __init__(self, numeric_strategy: str = 'mean', 
                 categorical_strategy: str = 'mode',
                 threshold: float = 0.5):
        """
        Initialize advanced imputation strategy.
        
        Args:
            numeric_strategy: Strategy for numeric columns
            categorical_strategy: Strategy for categorical columns
            threshold: Threshold for switching between strategies
        """
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.threshold = threshold
        self.logger = logging.getLogger(__name__)
    
    def handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply advanced imputation based on column characteristics.
        
        Args:
            data: Input DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values imputed using advanced methods
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        if data.empty:
            raise ValueError("Input DataFrame is empty")
        
        try:
            imputed_data = data.copy()
            
            for col in data.columns:
                missing_ratio = data[col].isnull().sum() / len(data)
                
                if missing_ratio > self.threshold:
                    # High missing ratio - consider dropping or special handling
                    self.logger.warning(
                        f"Column {col} has {missing_ratio:.2%} missing values"
                    )
                
                if data[col].isnull().any():
                    if pd.api.types.is_numeric_dtype(data[col]):
                        # Numeric column
                        imputer = ImputeMissingStrategy(strategy=self.numeric_strategy)
                        col_data = data[[col]]
                        imputed_col = imputer.handle_missing_values(col_data)
                        imputed_data[col] = imputed_col[col]
                        
                    else:
                        # Categorical column
                        imputer = ImputeMissingStrategy(strategy=self.categorical_strategy)
                        col_data = data[[col]]
                        imputed_col = imputer.handle_missing_values(col_data)
                        imputed_data[col] = imputed_col[col]
            
            return imputed_data
            
        except Exception as e:
            self.logger.error(f"Error in advanced imputation: {str(e)}")
            raise
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about the advanced strategy."""
        return {
            'strategy_type': 'advanced_impute',
            'numeric_strategy': self.numeric_strategy,
            'categorical_strategy': self.categorical_strategy,
            'threshold': self.threshold,
            'description': 'Advanced imputation with different methods per column type'
        }


class MissingValueHandler:
    """
    Main handler for missing value processing using strategy pattern.
    
    This class orchestrates different missing value handling strategies
    and provides a unified interface for missing value treatment.
    """
    
    def __init__(self, strategy: MissingValueStrategy):
        """
        Initialize missing value handler with a strategy.
        
        Args:
            strategy: The missing value handling strategy to use
        """
        self.strategy = strategy
        self.logger = logging.getLogger(__name__)
        self.processing_stats = {}
    
    def handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using the configured strategy.
        
        Args:
            data: Input DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled according to strategy
            
        Raises:
            ValueError: If input data is invalid
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        try:
            # Record initial statistics
            initial_shape = data.shape
            initial_missing = data.isnull().sum().sum()
            
            self.logger.info(f"Processing missing values using {type(self.strategy).__name__}")
            self.logger.info(f"Initial data shape: {initial_shape}")
            self.logger.info(f"Initial missing values: {initial_missing}")
            
            # Apply strategy
            processed_data = self.strategy.handle_missing_values(data)
            
            # Record final statistics
            final_shape = processed_data.shape
            final_missing = processed_data.isnull().sum().sum()
            
            # Store processing statistics
            self.processing_stats = {
                'initial_shape': initial_shape,
                'final_shape': final_shape,
                'initial_missing': initial_missing,
                'final_missing': final_missing,
                'strategy_info': self.strategy.get_strategy_info()
            }
            
            self.logger.info(f"Final data shape: {final_shape}")
            self.logger.info(f"Final missing values: {final_missing}")
            self.logger.info("Missing value processing completed successfully")
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Missing value handling failed: {str(e)}")
            raise
    
    def set_strategy(self, strategy: MissingValueStrategy) -> None:
        """
        Change the missing value handling strategy.
        
        Args:
            strategy: New strategy to use
        """
        self.strategy = strategy
        self.logger.info(f"Strategy changed to {type(strategy).__name__}")
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get statistics from the last processing operation."""
        return self.processing_stats.copy()
    
    def analyze_missing_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze missing value patterns in the dataset.
        
        Args:
            data: Input DataFrame to analyze
            
        Returns:
            Dictionary containing missing value analysis
        """
        analysis = {
            'total_missing': data.isnull().sum().sum(),
            'missing_by_column': data.isnull().sum().to_dict(),
            'missing_percentage_by_column': (data.isnull().sum() / len(data) * 100).to_dict(),
            'rows_with_missing': data.isnull().any(axis=1).sum(),
            'completely_missing_rows': data.isnull().all(axis=1).sum(),
            'completely_missing_columns': data.isnull().all().sum()
        }
        
        # Missing value correlation matrix
        if data.isnull().sum().sum() > 0:
            missing_matrix = data.isnull().astype(int)
            analysis['missing_correlation'] = missing_matrix.corr().to_dict()
        
        return analysis


# Factory function for creating missing value strategies
def create_missing_value_strategy(strategy_type: str, **kwargs) -> MissingValueStrategy:
    """
    Factory function for creating missing value handling strategies.
    
    Args:
        strategy_type: Type of strategy ('drop', 'impute', 'advanced')
        **kwargs: Additional parameters for the strategy
        
    Returns:
        Missing value strategy instance
        
    Raises:
        ValueError: If strategy type is not supported
    """
    if strategy_type == 'drop':
        return DropMissingStrategy(**kwargs)
    elif strategy_type == 'impute':
        return ImputeMissingStrategy(**kwargs)
    elif strategy_type == 'advanced':
        return AdvancedImputeStrategy(**kwargs)
    else:
        raise ValueError(f"Unsupported strategy type: {strategy_type}")


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data with missing values
    data = pd.DataFrame({
        'A': [1, 2, np.nan, 4, 5],
        'B': [np.nan, 2, 3, 4, np.nan],
        'C': ['a', 'b', None, 'd', 'e'],
        'D': [1.1, 2.2, 3.3, np.nan, 5.5]
    })
    
    print("Original data:")
    print(data)
    print(f"\nMissing values:\n{data.isnull().sum()}")
    
    # Test drop strategy
    print("\n" + "="*50)
    print("Testing Drop Strategy:")
    drop_strategy = DropMissingStrategy()
    handler = MissingValueHandler(drop_strategy)
    
    try:
        cleaned_data = handler.handle_missing_values(data)
        print(f"Cleaned data shape: {cleaned_data.shape}")
        print(cleaned_data)
    except Exception as e:
        print(f"Error: {e}")
    
    # Test impute strategy
    print("\n" + "="*50)
    print("Testing Impute Strategy:")
    impute_strategy = ImputeMissingStrategy(strategy='mean')
    handler.set_strategy(impute_strategy)
    
    try:
        imputed_data = handler.handle_missing_values(data)
        print(f"Imputed data shape: {imputed_data.shape}")
        print(imputed_data)
        print(f"\nMissing values after imputation:\n{imputed_data.isnull().sum()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Analyze missing patterns
    print("\n" + "="*50)
    print("Missing Pattern Analysis:")
    analysis = handler.analyze_missing_patterns(data)
    for key, value in analysis.items():
        if key != 'missing_correlation':
            print(f"{key}: {value}")

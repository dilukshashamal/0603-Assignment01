import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.model_selection import (
    train_test_split, StratifiedShuffleSplit, TimeSeriesSplit,
    GroupShuffleSplit, StratifiedKFold, KFold
)
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataSplittingError(Exception):
    pass

class DataSplittingStrategy(ABC):
    
    @abstractmethod
    def split_data(
        self, 
        X: pd.DataFrame, 
        y: Optional[pd.Series] = None,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        pass

class RandomSplitStrategy(DataSplittingStrategy):
    
    def __init__(
        self,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        stratify: bool = True,
        random_state: int = 42
    ):
        # Validate proportions
        total_size = train_size + val_size + test_size
        if abs(total_size - 1.0) > 1e-6:
            raise DataSplittingError(f"Split sizes must sum to 1.0, got {total_size}")
        
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.stratify = stratify
        self.random_state = random_state
        
    def split_data(
        self, 
        X: pd.DataFrame, 
        y: Optional[pd.Series] = None,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Split data using random strategy."""
        try:
            # If no y provided, create a dummy target
            if y is None:
                y = pd.Series(range(len(X)), index=X.index)
            
            logger.info(f"Splitting data randomly: train={self.train_size}, val={self.val_size}, test={self.test_size}")
            
            # First split: separate test set
            stratify_y = y if self.stratify else None
            
            try:
                X_temp, X_test, y_temp, y_test = train_test_split(
                    X, y,
                    test_size=self.test_size,
                    stratify=stratify_y,
                    random_state=self.random_state
                )
            except ValueError as e:
                # If stratify fails due to insufficient samples, fall back to non-stratified
                if "least populated class" in str(e) and self.stratify:
                    logger.warning("Falling back to non-stratified split due to insufficient samples per class")
                    X_temp, X_test, y_temp, y_test = train_test_split(
                        X, y,
                        test_size=self.test_size,
                        stratify=None,
                        random_state=self.random_state
                    )
                    stratify_y = None  # Also disable for second split
                else:
                    raise e
            
            # Second split: separate train and validation from remaining data
            val_size_adjusted = self.val_size / (self.train_size + self.val_size)
            stratify_y_temp = y_temp if (self.stratify and stratify_y is not None) else None
            
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp,
                    test_size=val_size_adjusted,
                    stratify=stratify_y_temp,
                    random_state=self.random_state
                )
            except ValueError as e:
                # If stratify fails again, fall back to non-stratified
                if "least populated class" in str(e):
                    logger.warning("Falling back to non-stratified validation split")
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_temp, y_temp,
                        test_size=val_size_adjusted,
                        stratify=None,
                        random_state=self.random_state
                    )
                else:
                    raise e
            
            # Validate splits
            total_samples = len(X)
            splits_info = {
                'train': (len(X_train), len(X_train) / total_samples),
                'val': (len(X_val), len(X_val) / total_samples),
                'test': (len(X_test), len(X_test) / total_samples)
            }
            
            logger.info(f"Split completed: {splits_info}")
            
            return {
                'train': (X_train, y_train),
                'val': (X_val, y_val),
                'test': (X_test, y_test)
            }
            
        except Exception as e:
            logger.error(f"Error in random data splitting: {str(e)}")
            raise DataSplittingError(f"Random split failed: {str(e)}")


class StratifiedSplitStrategy(DataSplittingStrategy):
    """Stratified splitting strategy that maintains class distribution."""
    
    def __init__(
        self,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42
    ):
        total_size = train_size + val_size + test_size
        if abs(total_size - 1.0) > 1e-6:
            raise DataSplittingError(f"Split sizes must sum to 1.0, got {total_size}")
        
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        
    def split_data(
        self, 
        X: pd.DataFrame, 
        y: Optional[pd.Series] = None,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Split data using stratified strategy."""
        try:
            # If no y provided, create a dummy target
            if y is None:
                y = pd.Series(range(len(X)), index=X.index)
            
            logger.info("Splitting data with stratified approach")
            
            # First split: train vs (val + test)
            test_val_size = self.val_size + self.test_size
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y,
                test_size=test_val_size,
                random_state=self.random_state,
                stratify=y
            )
            
            # Second split: val vs test
            val_ratio = self.val_size / test_val_size
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp,
                test_size=(1 - val_ratio),
                random_state=self.random_state,
                stratify=y_temp
            )
            
            total_samples = len(X)
            splits_info = {
                'train': (len(X_train), len(X_train) / total_samples),
                'val': (len(X_val), len(X_val) / total_samples),
                'test': (len(X_test), len(X_test) / total_samples)
            }
            
            logger.info(f"Stratified split completed: {splits_info}")
            
            return {
                'train': (X_train, y_train),
                'val': (X_val, y_val),
                'test': (X_test, y_test)
            }
            
        except Exception as e:
            logger.error(f"Error in stratified data splitting: {str(e)}")
            raise DataSplittingError(f"Stratified split failed: {str(e)}")


class TimeBasedSplitStrategy(DataSplittingStrategy):
    """Time-based splitting strategy for temporal data."""
    
    def __init__(
        self,
        time_column: str,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15
    ):
        total_size = train_size + val_size + test_size
        if abs(total_size - 1.0) > 1e-6:
            raise DataSplittingError(f"Split sizes must sum to 1.0, got {total_size}")
        
        self.time_column = time_column
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        
    def split_data(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Split data using time-based strategy."""
        try:
            logger.info(f"Splitting data by time column: {self.time_column}")
            
            if self.time_column not in X.columns:
                raise DataSplittingError(f"Time column '{self.time_column}' not found in data")
            
            # Sort by time
            time_sorted_idx = X[self.time_column].sort_values().index
            X_sorted = X.loc[time_sorted_idx]
            y_sorted = y.loc[time_sorted_idx]
            
            total_samples = len(X_sorted)
            
            # Calculate split indices
            train_end = int(total_samples * self.train_size)
            val_end = int(total_samples * (self.train_size + self.val_size))
            
            # Split data
            X_train = X_sorted.iloc[:train_end]
            y_train = y_sorted.iloc[:train_end]
            
            X_val = X_sorted.iloc[train_end:val_end]
            y_val = y_sorted.iloc[train_end:val_end]
            
            X_test = X_sorted.iloc[val_end:]
            y_test = y_sorted.iloc[val_end:]
            
            # Log split information
            splits_info = {
                'train': (len(X_train), len(X_train) / total_samples),
                'val': (len(X_val), len(X_val) / total_samples),
                'test': (len(X_test), len(X_test) / total_samples)
            }
            
            logger.info(f"Time-based split completed: {splits_info}")
            
            return {
                'train': (X_train, y_train),
                'val': (X_val, y_val),
                'test': (X_test, y_test)
            }
            
        except Exception as e:
            logger.error(f"Error in time-based data splitting: {str(e)}")
            raise DataSplittingError(f"Time-based split failed: {str(e)}")

class GroupBasedSplitStrategy(DataSplittingStrategy):
    """Group-based splitting strategy to prevent data leakage."""
    
    def __init__(
        self,
        group_column: str,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42
    ):
        total_size = train_size + val_size + test_size
        if abs(total_size - 1.0) > 1e-6:
            raise DataSplittingError(f"Split sizes must sum to 1.0, got {total_size}")
        
        self.group_column = group_column
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        
    def split_data(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        **kwargs
    ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Split data using group-based strategy."""
        try:
            logger.info(f"Splitting data by group column: {self.group_column}")
            
            if self.group_column not in X.columns:
                raise DataSplittingError(f"Group column '{self.group_column}' not found in data")
            
            # Get unique groups
            unique_groups = X[self.group_column].unique()
            np.random.seed(self.random_state)
            np.random.shuffle(unique_groups)
            
            total_groups = len(unique_groups)
            
            # Calculate group split indices
            train_groups_end = int(total_groups * self.train_size)
            val_groups_end = int(total_groups * (self.train_size + self.val_size))
            
            # Split groups
            train_groups = unique_groups[:train_groups_end]
            val_groups = unique_groups[train_groups_end:val_groups_end]
            test_groups = unique_groups[val_groups_end:]
            
            # Split data based on groups
            train_mask = X[self.group_column].isin(train_groups)
            val_mask = X[self.group_column].isin(val_groups)
            test_mask = X[self.group_column].isin(test_groups)
            
            X_train, y_train = X[train_mask], y[train_mask]
            X_val, y_val = X[val_mask], y[val_mask]
            X_test, y_test = X[test_mask], y[test_mask]
            
            # Log split information
            total_samples = len(X)
            splits_info = {
                'train': (len(X_train), len(X_train) / total_samples, len(train_groups)),
                'val': (len(X_val), len(X_val) / total_samples, len(val_groups)),
                'test': (len(X_test), len(X_test) / total_samples, len(test_groups))
            }
            
            logger.info(f"Group-based split completed: {splits_info}")
            
            return {
                'train': (X_train, y_train),
                'val': (X_val, y_val),
                'test': (X_test, y_test)
            }
            
        except Exception as e:
            logger.error(f"Error in group-based data splitting: {str(e)}")
            raise DataSplittingError(f"Group-based split failed: {str(e)}")

class CrossValidationSplitter:
    """Cross-validation splitter for model evaluation."""
    
    def __init__(
        self,
        cv_strategy: str = 'stratified',
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42
    ):
        self.cv_strategy = cv_strategy
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        
    def generate_cv_splits(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        groups: Optional[pd.Series] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate cross-validation splits."""
        try:
            logger.info(f"Generating {self.cv_strategy} CV splits with {self.n_splits} folds")
            
            if self.cv_strategy == 'stratified':
                cv_splitter = StratifiedKFold(
                    n_splits=self.n_splits,
                    shuffle=self.shuffle,
                    random_state=self.random_state
                )
                splits = list(cv_splitter.split(X, y))
                
            elif self.cv_strategy == 'kfold':
                cv_splitter = KFold(
                    n_splits=self.n_splits,
                    shuffle=self.shuffle,
                    random_state=self.random_state
                )
                splits = list(cv_splitter.split(X, y))
                
            elif self.cv_strategy == 'timeseries':
                cv_splitter = TimeSeriesSplit(n_splits=self.n_splits)
                splits = list(cv_splitter.split(X, y))
                
            else:
                raise DataSplittingError(f"Unknown CV strategy: {self.cv_strategy}")
            
            logger.info(f"Generated {len(splits)} CV splits")
            return splits
            
        except Exception as e:
            logger.error(f"Error generating CV splits: {str(e)}")
            raise DataSplittingError(f"CV split generation failed: {str(e)}")

class DataSplitAnalyzer:
    """Analyze data splits for quality and balance."""
    
    def __init__(self):
        self.analysis_results = {}
        
    def analyze_splits(
        self, 
        splits: Dict[str, Tuple[pd.DataFrame, pd.Series]],
        target_column: str = 'target'
    ) -> Dict[str, Any]:
        """Analyze the quality of data splits."""
        try:
            logger.info("Analyzing data splits quality")
            
            analysis = {
                'split_sizes': {},
                'target_distribution': {},
                'feature_statistics': {},
                'balance_metrics': {}
            }
            
            total_samples = sum(len(y) for _, y in splits.values())
            
            for split_name, (X_split, y_split) in splits.items():
                # Size analysis
                analysis['split_sizes'][split_name] = {
                    'count': len(X_split),
                    'proportion': len(X_split) / total_samples
                }
                
                # Target distribution
                target_dist = y_split.value_counts(normalize=True).to_dict()
                analysis['target_distribution'][split_name] = target_dist
                
                # Feature statistics
                numerical_features = X_split.select_dtypes(include=[np.number])
                if not numerical_features.empty:
                    feature_stats = {
                        'mean': numerical_features.mean().to_dict(),
                        'std': numerical_features.std().to_dict()
                    }
                    analysis['feature_statistics'][split_name] = feature_stats
            
            # Balance metrics
            analysis['balance_metrics'] = self._calculate_balance_metrics(analysis)
            
            self.analysis_results = analysis
            logger.info("Data split analysis completed")
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing data splits: {str(e)}")
            raise DataSplittingError(f"Split analysis failed: {str(e)}")
    
    def _calculate_balance_metrics(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate balance metrics across splits."""
        balance_metrics = {}
        
        # Target distribution balance
        target_dists = analysis['target_distribution']
        if len(target_dists) > 1:
            # Calculate coefficient of variation for target distributions
            for target_class in target_dists[list(target_dists.keys())[0]].keys():
                class_proportions = [
                    target_dists[split].get(target_class, 0) 
                    for split in target_dists.keys()
                ]
                mean_prop = np.mean(class_proportions)
                std_prop = np.std(class_proportions)
                cv = std_prop / mean_prop if mean_prop > 0 else float('inf')
                balance_metrics[f'target_class_{target_class}_cv'] = cv
        
        # Feature statistics balance
        feature_stats = analysis['feature_statistics']
        if len(feature_stats) > 1:
            all_features = set()
            for split_stats in feature_stats.values():
                if 'mean' in split_stats:
                    all_features.update(split_stats['mean'].keys())
            
            feature_balance = {}
            for feature in all_features:
                means = [
                    split_stats.get('mean', {}).get(feature, 0)
                    for split_stats in feature_stats.values()
                ]
                if len(means) > 1 and any(m != 0 for m in means):
                    cv = np.std(means) / np.mean(means) if np.mean(means) != 0 else float('inf')
                    feature_balance[feature] = cv
            
            balance_metrics['feature_mean_cv'] = feature_balance
        
        return balance_metrics

class DataSplitter:
    """Main class for comprehensive data splitting."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None, strategy=None):
        self.config = self._load_config(config_path)
        self.analyzer = DataSplitAnalyzer()
        self.cv_splitter = None
        self.split_metadata = {}
        self.strategy = strategy  # For backward compatibility
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('data_processing', {}).get('splitting', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {
                'strategy': 'random',
                'train_size': 0.7,
                'val_size': 0.15,
                'test_size': 0.15,
                'stratify': True,
                'random_state': 42
            }
    
    def split_data(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        strategy: Optional[str] = None,
        **kwargs
    ) -> Tuple[Dict[str, Tuple[pd.DataFrame, pd.Series]], Dict[str, Any]]:
        try:
            # Use config strategy if not specified
            if strategy is None:
                strategy = self.config.get('strategy', 'random')
            
            logger.info(f"Splitting data using {strategy} strategy")
            
            # Merge config with kwargs
            split_params = self.config.copy()
            split_params.update(kwargs)
            
            # Handle size parameters intelligently
            if 'test_size' in kwargs and 'train_size' not in kwargs and 'val_size' not in kwargs:
                # If only test_size provided, adjust train and val proportionally
                test_size = kwargs['test_size']
                remaining = 1.0 - test_size
                split_params['train_size'] = remaining * 0.8  # 80% of remaining
                split_params['val_size'] = remaining * 0.2    # 20% of remaining
                split_params['test_size'] = test_size
            elif 'train_size' in kwargs and 'test_size' not in kwargs and 'val_size' not in kwargs:
                # If only train_size provided, split remainder between val and test
                train_size = kwargs['train_size']
                remaining = 1.0 - train_size
                split_params['train_size'] = train_size
                split_params['val_size'] = remaining * 0.5
                split_params['test_size'] = remaining * 0.5
            
            # Initialize appropriate splitter
            if strategy == 'random':
                splitter = RandomSplitStrategy(
                    train_size=split_params.get('train_size', 0.7),
                    val_size=split_params.get('val_size', 0.15),
                    test_size=split_params.get('test_size', 0.15),
                    stratify=split_params.get('stratify', True),
                    random_state=split_params.get('random_state', 42)
                )
            elif strategy == 'time':
                time_column = split_params.get('time_column')
                if not time_column:
                    raise DataSplittingError("Time-based splitting requires 'time_column' parameter")
                splitter = TimeBasedSplitStrategy(
                    time_column=time_column,
                    train_size=split_params.get('train_size', 0.7),
                    val_size=split_params.get('val_size', 0.15),
                    test_size=split_params.get('test_size', 0.15)
                )
            elif strategy == 'group':
                group_column = split_params.get('group_column')
                if not group_column:
                    raise DataSplittingError("Group-based splitting requires 'group_column' parameter")
                splitter = GroupBasedSplitStrategy(
                    group_column=group_column,
                    train_size=split_params.get('train_size', 0.7),
                    val_size=split_params.get('val_size', 0.15),
                    test_size=split_params.get('test_size', 0.15),
                    random_state=split_params.get('random_state', 42)
                )
            else:
                raise DataSplittingError(f"Unknown splitting strategy: {strategy}")
            
            # Perform split
            splits = splitter.split_data(X, y)
            
            # Analyze splits
            analysis = self.analyzer.analyze_splits(splits)
            
            # Store metadata
            self.split_metadata = {
                'strategy': strategy,
                'parameters': split_params,
                'timestamp': datetime.now().isoformat(),
                'total_samples': len(X),
                'total_features': len(X.columns)
            }
            
            logger.info(f"Data splitting completed with {strategy} strategy")
            
            # For backward compatibility: if target_column was used, return just splits
            if 'target_column' in kwargs:
                # Convert tuple values to DataFrame-only for backward compatibility
                simple_splits = {}
                for split_name, (X_split, y_split) in splits.items():
                    simple_splits[split_name] = X_split
                return simple_splits
            
            return splits, {
                'splits': self.split_metadata,
                'analysis': analysis
            }
            
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise DataSplittingError(f"Data splitting failed: {str(e)}")
    
    def setup_cross_validation(
        self,
        cv_strategy: str = 'stratified',
        n_splits: int = 5,
        **kwargs
    ) -> CrossValidationSplitter:
        """Set up cross-validation splitter."""
        try:
            cv_params = self.config.get('cross_validation', {})
            cv_params.update(kwargs)
            
            self.cv_splitter = CrossValidationSplitter(
                cv_strategy=cv_strategy,
                n_splits=n_splits,
                shuffle=cv_params.get('shuffle', True),
                random_state=cv_params.get('random_state', 42)
            )
            
            logger.info(f"Cross-validation setup completed: {cv_strategy} with {n_splits} folds")
            return self.cv_splitter
            
        except Exception as e:
            logger.error(f"Error setting up cross-validation: {str(e)}")
            raise DataSplittingError(f"CV setup failed: {str(e)}")
    
    def validate_splits(
        self, 
        splits: Dict[str, Tuple[pd.DataFrame, pd.Series]],
        quality_threshold: float = 0.1
    ) -> Dict[str, Any]:
        """Validate the quality of data splits."""
        try:
            logger.info("Validating data splits quality")
            
            analysis = self.analyzer.analyze_splits(splits)
            
            validation_results = {
                'is_valid': True,
                'warnings': [],
                'issues': []
            }
            
            # Check size balance
            sizes = analysis['split_sizes']
            size_proportions = [sizes[split]['proportion'] for split in sizes]
            size_cv = np.std(size_proportions) / np.mean(size_proportions)
            
            if size_cv > quality_threshold:
                validation_results['warnings'].append(
                    f"Unbalanced split sizes (CV: {size_cv:.3f})"
                )
            
            # Check target distribution balance
            balance_metrics = analysis['balance_metrics']
            for metric_name, metric_value in balance_metrics.items():
                if 'target_class' in metric_name and metric_value > quality_threshold:
                    validation_results['warnings'].append(
                        f"Unbalanced target distribution: {metric_name} (CV: {metric_value:.3f})"
                    )
            
            # Check for empty splits
            for split_name, (X_split, y_split) in splits.items():
                if len(X_split) == 0:
                    validation_results['issues'].append(f"Empty split: {split_name}")
                    validation_results['is_valid'] = False
            
            if validation_results['issues']:
                validation_results['is_valid'] = False
            
            logger.info(f"Split validation completed. Valid: {validation_results['is_valid']}")
            return validation_results
            
        except Exception as e:
            logger.error(f"Error validating splits: {str(e)}")
            raise DataSplittingError(f"Split validation failed: {str(e)}")

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for splitting
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.uniform(0, 10, n_samples),
        'group_id': np.random.choice(range(50), n_samples),  # 50 groups
        'time_stamp': pd.date_range('2023-01-01', periods=n_samples, freq='H'),
        'target': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    })
    
    print("Sample data info:")
    print(f"Shape: {sample_data.shape}")
    print(f"Target distribution: {sample_data['target'].value_counts(normalize=True)}")
    
    # Test data splitter
    splitter = DataSplitter()
    
    try:
        # Test random splitting
        X = sample_data.drop('target', axis=1)
        y = sample_data['target']
        
        splits, metadata = splitter.split_data(X, y, strategy='random')
        
        print(f"\nRandom split results:")
        for split_name, (X_split, y_split) in splits.items():
            print(f"{split_name}: {len(X_split)} samples ({len(X_split)/len(X)*100:.1f}%)")
            print(f"  Target distribution: {y_split.value_counts(normalize=True).to_dict()}")
        
        # Validate splits
        validation = splitter.validate_splits(splits)
        print(f"\nSplit validation: {validation}")
        
        # Test cross-validation setup
        cv_splitter = splitter.setup_cross_validation(cv_strategy='stratified', n_splits=5)
        cv_splits = cv_splitter.generate_cv_splits(X, y)
        print(f"\nGenerated {len(cv_splits)} CV folds")
        
    except Exception as e:
        print(f"Error in example: {str(e)}")

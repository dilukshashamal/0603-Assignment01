import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from abc import ABC, abstractmethod
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

from ..utils import Timer, performance_monitor


class BaseOutlierDetector(ABC):
    """Abstract base class for outlier detectors."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'BaseOutlierDetector':
        """Fit the outlier detector on the data."""
        pass
    
    @abstractmethod
    def detect(self, X: pd.DataFrame) -> np.ndarray:
        """Detect outliers in the data."""
        pass
    
    @abstractmethod
    def fit_detect(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit and detect outliers in one step."""
        pass


class StatisticalOutlierDetector(BaseOutlierDetector):
    """Statistical outlier detection using IQR and Z-score methods."""
    
    def __init__(self, method: str = 'iqr', threshold: float = 1.5, 
                 columns: Optional[List[str]] = None):
        self.method = method
        self.threshold = threshold
        self.columns = columns
        self.logger = logging.getLogger(__name__)
        self.outlier_bounds_ = {}
        self.fitted_columns_ = []
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'StatisticalOutlierDetector':
        self.logger.info(f"Fitting statistical outlier detector with method: {self.method}")
        
        if self.columns is None:
            numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numerical_columns = [col for col in self.columns if col in X.columns]
        
        self.fitted_columns_ = numerical_columns
        
        for col in numerical_columns:
            series = X[col].dropna()
            
            if self.method == 'iqr':
                bounds = self._calculate_iqr_bounds(series)
            elif self.method == 'zscore':
                bounds = self._calculate_zscore_bounds(series)
            elif self.method == 'modified_zscore':
                bounds = self._calculate_modified_zscore_bounds(series)
            else:
                raise ValueError(f"Unknown statistical method: {self.method}")
            
            self.outlier_bounds_[col] = bounds
            
            self.logger.debug(f"Calculated {self.method} bounds for {col}: {bounds}")
        
        self.logger.info(f"Fitted statistical outlier detector for {len(self.fitted_columns_)} columns")
        return self
    
    def _calculate_iqr_bounds(self, series: pd.Series) -> Dict[str, float]:
        """Calculate IQR-based outlier bounds."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - self.threshold * IQR
        upper_bound = Q3 + self.threshold * IQR
        
        return {'lower': lower_bound, 'upper': upper_bound}
    
    def _calculate_zscore_bounds(self, series: pd.Series) -> Dict[str, float]:
        """Calculate Z-score based outlier bounds."""
        mean = series.mean()
        std = series.std()
        
        lower_bound = mean - self.threshold * std
        upper_bound = mean + self.threshold * std
        
        return {'lower': lower_bound, 'upper': upper_bound}
    
    def _calculate_modified_zscore_bounds(self, series: pd.Series) -> Dict[str, float]:
        """Calculate modified Z-score based outlier bounds."""
        median = series.median()
        mad = np.median(np.abs(series - median))
        
        # Modified Z-score
        modified_z_scores = 0.6745 * (series - median) / mad
        
        lower_bound = series[modified_z_scores <= -self.threshold].min()
        upper_bound = series[modified_z_scores >= self.threshold].max()
        
        return {'lower': lower_bound, 'upper': upper_bound}
    
    def detect(self, X: pd.DataFrame) -> np.ndarray:
        if not self.outlier_bounds_:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        outlier_mask = np.zeros(len(X), dtype=bool)
        
        for col, bounds in self.outlier_bounds_.items():
            if col in X.columns:
                col_outliers = (X[col] < bounds['lower']) | (X[col] > bounds['upper'])
                outlier_mask |= col_outliers.fillna(False)
        
        outlier_count = outlier_mask.sum()
        self.logger.info(f"Detected {outlier_count} outliers using {self.method} method")
        
        return outlier_mask
    
    def fit_detect(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit and detect outliers in one step."""
        return self.fit(X, y).detect(X)
    
    def detect_outliers(self, X: pd.DataFrame) -> np.ndarray:
        """Backward compatibility method for detecting outliers."""
        # Auto-fit if not fitted
        if not self.outlier_bounds_:
            self.fit(X)
        result = self.detect(X)
        # Convert boolean mask to array of indices
        if isinstance(result, (pd.Series, np.ndarray)) and result.dtype == bool:
            return np.where(result)[0]
        return result


class IsolationForestDetector(BaseOutlierDetector):
    """Outlier detection using Isolation Forest algorithm."""
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100,
                 random_state: int = 42, columns: Optional[List[str]] = None):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.columns = columns
        self.logger = logging.getLogger(__name__)
        self.detector_ = None
        self.scaler_ = None
        self.fitted_columns_ = []
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'IsolationForestDetector':
        self.logger.info(f"Fitting Isolation Forest with contamination={self.contamination}")
        
        if self.columns is None:
            numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numerical_columns = [col for col in self.columns if col in X.columns]
        
        self.fitted_columns_ = numerical_columns
        
        if not numerical_columns:
            self.logger.warning("No numerical columns found for Isolation Forest")
            return self
        
        # Prepare data
        X_numerical = X[numerical_columns].fillna(X[numerical_columns].median())
        
        # Scale features
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_numerical)
        
        # Fit Isolation Forest
        self.detector_ = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.detector_.fit(X_scaled)
        
        self.logger.info(f"Fitted Isolation Forest for {len(numerical_columns)} columns")
        return self
    
    def detect(self, X: pd.DataFrame) -> np.ndarray:
        if self.detector_ is None:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        # Prepare data
        X_numerical = X[self.fitted_columns_].fillna(X[self.fitted_columns_].median())
        X_scaled = self.scaler_.transform(X_numerical)
        
        # Predict outliers (-1 = outlier, 1 = normal)
        predictions = self.detector_.predict(X_scaled)
        outlier_mask = predictions == -1
        
        outlier_count = outlier_mask.sum()
        self.logger.info(f"Detected {outlier_count} outliers using Isolation Forest")
        
        return outlier_mask
    
    def fit_detect(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit and detect outliers in one step."""
        return self.fit(X, y).detect(X)


class EllipticEnvelopeDetector(BaseOutlierDetector):
    """Outlier detection using Elliptic Envelope (Robust Covariance)."""
    
    def __init__(self, contamination: float = 0.1, support_fraction: Optional[float] = None,
                 random_state: int = 42, columns: Optional[List[str]] = None):
        self.contamination = contamination
        self.support_fraction = support_fraction
        self.random_state = random_state
        self.columns = columns
        self.logger = logging.getLogger(__name__)
        self.detector_ = None
        self.scaler_ = None
        self.fitted_columns_ = []
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'EllipticEnvelopeDetector':
        self.logger.info(f"Fitting Elliptic Envelope with contamination={self.contamination}")
        
        if self.columns is None:
            numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numerical_columns = [col for col in self.columns if col in X.columns]
        
        self.fitted_columns_ = numerical_columns
        
        if not numerical_columns:
            self.logger.warning("No numerical columns found for Elliptic Envelope")
            return self
        
        # Prepare data
        X_numerical = X[numerical_columns].fillna(X[numerical_columns].median())
        
        # Scale features
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_numerical)
        
        # Fit Elliptic Envelope
        self.detector_ = EllipticEnvelope(
            contamination=self.contamination,
            support_fraction=self.support_fraction,
            random_state=self.random_state
        )
        
        self.detector_.fit(X_scaled)
        
        self.logger.info(f"Fitted Elliptic Envelope for {len(numerical_columns)} columns")
        return self
    
    def detect(self, X: pd.DataFrame) -> np.ndarray:
        if self.detector_ is None:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        # Prepare data
        X_numerical = X[self.fitted_columns_].fillna(X[self.fitted_columns_].median())
        X_scaled = self.scaler_.transform(X_numerical)
        
        # Predict outliers (-1 = outlier, 1 = normal)
        predictions = self.detector_.predict(X_scaled)
        outlier_mask = predictions == -1
        
        outlier_count = outlier_mask.sum()
        self.logger.info(f"Detected {outlier_count} outliers using Elliptic Envelope")
        
        return outlier_mask
    
    def fit_detect(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit and detect outliers in one step."""
        return self.fit(X, y).detect(X)


class OutlierDetectionPipeline:
    """Comprehensive outlier detection pipeline using multiple methods."""
    
    def __init__(self, config: Optional[Dict] = None, strategy=None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.detectors_ = {}
        self.detection_results_ = {}
        self.outlier_info_ = {}
        self.strategy = strategy  # For backward compatibility
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OutlierDetectionPipeline':
        self.logger.info("Fitting outlier detection pipeline")
        
        with Timer("Fitting Outlier Detectors"):
            # Determine detection methods
            methods = self.config.get('methods', ['statistical', 'isolation_forest'])
            
            # Fit detectors
            self._fit_detectors(X, y, methods)
        
        self.logger.info(f"Outlier detection pipeline fitted with methods: {list(self.detectors_.keys())}")
        return self
    
    def _fit_detectors(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                      methods: List[str] = None) -> None:
        """Fit outlier detectors based on specified methods."""
        numerical_columns = self.config.get('columns', None)
        
        for method in methods:
            try:
                if method == 'statistical':
                    detector = StatisticalOutlierDetector(
                        method=self.config.get('statistical_method', 'iqr'),
                        threshold=self.config.get('statistical_threshold', 1.5),
                        columns=numerical_columns
                    )
                
                elif method == 'isolation_forest':
                    detector = IsolationForestDetector(
                        contamination=self.config.get('contamination', 0.1),
                        n_estimators=self.config.get('n_estimators', 100),
                        random_state=self.config.get('random_state', 42),
                        columns=numerical_columns
                    )
                
                elif method == 'elliptic_envelope':
                    detector = EllipticEnvelopeDetector(
                        contamination=self.config.get('contamination', 0.1),
                        support_fraction=self.config.get('support_fraction', None),
                        random_state=self.config.get('random_state', 42),
                        columns=numerical_columns
                    )
                
                else:
                    self.logger.warning(f"Unknown outlier detection method: {method}")
                    continue
                
                detector.fit(X, y)
                self.detectors_[method] = detector
                
                self.logger.info(f"Fitted {method} outlier detector")
                
            except Exception as e:
                self.logger.error(f"Failed to fit {method} detector: {e}")
                continue
    
    def detect(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        if not self.detectors_:
            self.logger.warning("No detectors fitted. Cannot detect outliers.")
            return {}
        
        detection_results = {}
        
        for method, detector in self.detectors_.items():
            try:
                outlier_mask = detector.detect(X)
                detection_results[method] = outlier_mask
                
                outlier_count = outlier_mask.sum()
                outlier_percentage = (outlier_count / len(X)) * 100
                
                self.logger.info(f"{method}: {outlier_count} outliers ({outlier_percentage:.2f}%)")
                
            except Exception as e:
                self.logger.error(f"Failed to detect outliers with {method}: {e}")
                continue
        
        self.detection_results_ = detection_results
        return detection_results
    
    def get_consensus_outliers(self, X: pd.DataFrame, min_methods: int = 2) -> np.ndarray:
        if not self.detection_results_:
            self.detect(X)
        
        if len(self.detection_results_) < min_methods:
            self.logger.warning(f"Only {len(self.detection_results_)} methods available, "
                              f"but {min_methods} required for consensus")
            min_methods = len(self.detection_results_)
        
        # Count how many methods detect each point as outlier
        outlier_counts = np.zeros(len(X), dtype=int)
        
        for method_results in self.detection_results_.values():
            outlier_counts += method_results.astype(int)
        
        # Consensus outliers are those detected by at least min_methods
        consensus_outliers = outlier_counts >= min_methods
        
        consensus_count = consensus_outliers.sum()
        self.logger.info(f"Consensus outliers (detected by ≥{min_methods} methods): {consensus_count}")
        
        return consensus_outliers
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.detectors_:
            self.logger.warning("No detectors fitted. Returning original data.")
            return X.copy()
        
        # Get handling action from config
        action = self.config.get('handle_outliers', 'clip')
        
        if action == 'remove':
            # For transform, we can't remove rows, so we'll clip instead
            action = 'clip'
            self.logger.info("Cannot remove rows in transform method, using clip instead")
        
        return self.handle_outliers(X, action)
    
    def get_outlier_summary(self) -> Dict[str, Any]:
        """Get summary of outlier detection results."""
        return self.get_outlier_info()
    
    def detect_outliers(self, X: pd.DataFrame, min_methods: int = 1) -> np.ndarray:
        """Backward compatibility method for detecting outliers."""
        # Handle backward compatibility with strategy objects
        if self.strategy is not None:
            # If strategy object was passed to constructor, use it directly
            if hasattr(self.strategy, 'detect_outliers'):
                result = self.strategy.detect_outliers(X)
                # Ensure we return a numpy array
                if isinstance(result, pd.Series):
                    return result.values
                return result
        
        # Ensure detector is fitted
        if not self.detectors_:
            self.fit(X)
        
        # Run detection
        self.detect(X)
        
        # Return consensus outliers
        return self.get_consensus_outliers(X, min_methods)

    def handle_outliers(self, X: pd.DataFrame, action: str = 'clip') -> pd.DataFrame:
        min_methods = self.config.get('min_consensus_methods', 2)
        consensus_outliers = self.get_consensus_outliers(X, min_methods)
        
        if action == 'remove':
            X_handled = X[~consensus_outliers].copy()
            removed_count = consensus_outliers.sum()
            self.logger.info(f"Removed {removed_count} outlier rows")
        
        elif action == 'clip' or action == 'cap':
            X_handled = self._cap_outliers(X, consensus_outliers)
        
        elif action == 'transform':
            X_handled = self._transform_outliers(X, consensus_outliers)
        
        else:
            self.logger.warning(f"Unknown outlier handling action: {action}")
            X_handled = X.copy()
        
        return X_handled
    
    def _cap_outliers(self, X: pd.DataFrame, outlier_mask: np.ndarray) -> pd.DataFrame:
        """Cap outliers to reasonable bounds."""
        X_capped = X.copy()
        
        numerical_columns = X.select_dtypes(include=[np.number]).columns
        
        for col in numerical_columns:
            series = X[col]
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers
            X_capped.loc[outlier_mask, col] = np.where(
                X_capped.loc[outlier_mask, col] < lower_bound,
                lower_bound,
                np.where(
                    X_capped.loc[outlier_mask, col] > upper_bound,
                    upper_bound,
                    X_capped.loc[outlier_mask, col]
                )
            )
        
        self.logger.info("Capped outliers to IQR bounds")
        return X_capped
    
    def _transform_outliers(self, X: pd.DataFrame, outlier_mask: np.ndarray) -> pd.DataFrame:
        """Transform outliers using log transformation."""
        X_transformed = X.copy()
        
        numerical_columns = X.select_dtypes(include=[np.number]).columns
        
        for col in numerical_columns:
            if (X[col] > 0).all():  # Can apply log transformation
                X_transformed.loc[outlier_mask, col] = np.log1p(X_transformed.loc[outlier_mask, col])
        
        self.logger.info("Applied log transformation to outliers")
        return X_transformed
    
    def get_outlier_info(self) -> Dict[str, Any]:
        """Get detailed information about detected outliers."""
        return {
            'detection_results': self.detection_results_,
            'detectors_fitted': list(self.detectors_.keys()),
            'outlier_statistics': self._calculate_outlier_statistics()
        }
    
    def _calculate_outlier_statistics(self) -> Dict[str, Any]:
        """Calculate statistics about detected outliers."""
        if not self.detection_results_:
            return {}
        
        stats = {}
        total_samples = len(next(iter(self.detection_results_.values())))
        
        for method, outliers in self.detection_results_.items():
            stats[method] = {
                'count': int(outliers.sum()),
                'percentage': float((outliers.sum() / total_samples) * 100)
            }
        
        # Overlap analysis
        if len(self.detection_results_) > 1:
            methods = list(self.detection_results_.keys())
            overlaps = {}
            
            for i, method1 in enumerate(methods):
                for method2 in methods[i+1:]:
                    overlap = (self.detection_results_[method1] & 
                             self.detection_results_[method2]).sum()
                    overlaps[f"{method1}_vs_{method2}"] = int(overlap)
            
            stats['overlaps'] = overlaps
        
        return stats


def create_outlier_detector(methods: List[str] = None, 
                          config: Optional[Dict] = None) -> OutlierDetectionPipeline:
    if config is None:
        config = {}
    
    if methods is not None:
        config['methods'] = methods
    
    return OutlierDetectionPipeline(config)


# Aliases for backward compatibility with tests
OutlierDetector = OutlierDetectionPipeline

class IQROutlierStrategy(StatisticalOutlierDetector):
    """IQR-based outlier detection strategy."""
    def __init__(self, **kwargs):
        super().__init__(method='iqr', **kwargs)

class ZScoreOutlierStrategy(StatisticalOutlierDetector):
    """Z-score-based outlier detection strategy."""
    def __init__(self, threshold=3.0, **kwargs):
        super().__init__(method='zscore', threshold=threshold, **kwargs)
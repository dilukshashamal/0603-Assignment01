#!/usr/bin/env python3
"""
Advanced Pipeline Optimization for Churn Prediction
Implements performance profiling, memory optimization, and parallel processing
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional, Union, Callable
import time
import logging
import psutil
import multiprocessing as mp
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
import warnings
warnings.filterwarnings('ignore')


class PerformanceProfiler:
    """
    Performance profiling utility for ML pipelines.
    """
    
    def __init__(self, enable_profiling: bool = True):
        """
        Initialize performance profiler.
        
        Args:
            enable_profiling: Whether to enable profiling
        """
        self.enable_profiling = enable_profiling
        self.profiles = {}
        self.logger = logging.getLogger(__name__)
        
    def profile_function(self, func_name: str = None):
        """
        Decorator to profile function execution.
        
        Args:
            func_name: Name of the function for profiling
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self.enable_profiling:
                    return func(*args, **kwargs)
                
                name = func_name or func.__name__
                start_time = time.time()
                start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
                
                try:
                    result = func(*args, **kwargs)
                    
                    end_time = time.time()
                    end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
                    
                    execution_time = end_time - start_time
                    memory_used = end_memory - start_memory
                    
                    self._record_profile(name, execution_time, memory_used, success=True)
                    
                    return result
                    
                except Exception as e:
                    end_time = time.time()
                    execution_time = end_time - start_time
                    self._record_profile(name, execution_time, 0, success=False, error=str(e))
                    raise
                    
            return wrapper
        return decorator
    
    def _record_profile(self, name: str, execution_time: float, 
                       memory_used: float, success: bool = True, error: str = None):
        """Record profiling information."""
        if name not in self.profiles:
            self.profiles[name] = {
                'total_time': 0,
                'total_memory': 0,
                'call_count': 0,
                'success_count': 0,
                'errors': []
            }
        
        profile = self.profiles[name]
        profile['total_time'] += execution_time
        profile['total_memory'] += memory_used
        profile['call_count'] += 1
        
        if success:
            profile['success_count'] += 1
        else:
            profile['errors'].append(error)
        
        self.logger.debug(f"Profiled {name}: {execution_time:.4f}s, {memory_used:.2f}MB")
    
    def get_profile_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get summary of all profiles."""
        summary = {}
        
        for name, profile in self.profiles.items():
            call_count = profile['call_count']
            success_rate = profile['success_count'] / call_count if call_count > 0 else 0
            
            summary[name] = {
                'avg_time': profile['total_time'] / call_count if call_count > 0 else 0,
                'total_time': profile['total_time'],
                'avg_memory': profile['total_memory'] / call_count if call_count > 0 else 0,
                'total_memory': profile['total_memory'],
                'call_count': call_count,
                'success_rate': success_rate,
                'error_count': len(profile['errors'])
            }
        
        return summary
    
    def print_profile_report(self):
        """Print a formatted profile report."""
        if not self.profiles:
            self.logger.info("No profiling data available.")
            return
        
        summary = self.get_profile_summary()
        
        print("\n" + "="*80)
        print("PERFORMANCE PROFILE REPORT")
        print("="*80)
        
        print(f"{'Function':<30} {'Calls':<8} {'Avg Time':<12} {'Total Time':<12} {'Avg Memory':<12} {'Success Rate':<12}")
        print("-"*80)
        
        for name, stats in summary.items():
            print(f"{name[:29]:<30} {stats['call_count']:<8} "
                  f"{stats['avg_time']:<12.4f} {stats['total_time']:<12.4f} "
                  f"{stats['avg_memory']:<12.2f} {stats['success_rate']:<12.2%}")
        
        print("="*80 + "\n")


class MemoryOptimizer:
    """
    Memory optimization utilities for ML pipelines.
    """
    
    def __init__(self, enable_optimization: bool = True):
        """
        Initialize memory optimizer.
        
        Args:
            enable_optimization: Whether to enable memory optimization
        """
        self.enable_optimization = enable_optimization
        self.logger = logging.getLogger(__name__)
        
    def optimize_dataframe(self, df: pd.DataFrame, 
                          aggressive: bool = False) -> pd.DataFrame:
        """
        Optimize DataFrame memory usage.
        
        Args:
            df: Input DataFrame
            aggressive: Whether to use aggressive optimization
            
        Returns:
            Memory-optimized DataFrame
        """
        if not self.enable_optimization:
            return df
        
        try:
            initial_memory = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
            df_optimized = df.copy()
            
            # Optimize numeric columns
            for col in df_optimized.select_dtypes(include=[np.number]).columns:
                col_data = df_optimized[col]
                
                # Skip if all NaN
                if col_data.isna().all():
                    continue
                
                # Check if integer
                if col_data.dtype in ['int64', 'int32']:
                    if col_data.min() >= 0:
                        if col_data.max() <= 255:
                            df_optimized[col] = col_data.astype('uint8')
                        elif col_data.max() <= 65535:
                            df_optimized[col] = col_data.astype('uint16')
                        elif col_data.max() <= 4294967295:
                            df_optimized[col] = col_data.astype('uint32')
                    else:
                        if col_data.min() >= -128 and col_data.max() <= 127:
                            df_optimized[col] = col_data.astype('int8')
                        elif col_data.min() >= -32768 and col_data.max() <= 32767:
                            df_optimized[col] = col_data.astype('int16')
                        elif col_data.min() >= -2147483648 and col_data.max() <= 2147483647:
                            df_optimized[col] = col_data.astype('int32')
                
                # Check if float can be downcast
                elif col_data.dtype in ['float64', 'float32']:
                    if aggressive:
                        # Check if can be converted to int
                        if (col_data == col_data.astype(int)).all():
                            df_optimized[col] = col_data.astype(int)
                        else:
                            df_optimized[col] = pd.to_numeric(col_data, downcast='float')
                    else:
                        df_optimized[col] = pd.to_numeric(col_data, downcast='float')
            
            # Optimize categorical columns
            for col in df_optimized.select_dtypes(include=['object']).columns:
                num_unique = df_optimized[col].nunique()
                num_total = len(df_optimized[col])
                
                # Convert to category if beneficial
                if num_unique / num_total < 0.5:  # Less than 50% unique values
                    df_optimized[col] = df_optimized[col].astype('category')
            
            final_memory = df_optimized.memory_usage(deep=True).sum() / 1024 / 1024  # MB
            memory_reduction = (initial_memory - final_memory) / initial_memory * 100
            
            self.logger.info(f"Memory optimization: {initial_memory:.2f}MB -> {final_memory:.2f}MB "
                           f"({memory_reduction:.1f}% reduction)")
            
            return df_optimized
            
        except Exception as e:
            self.logger.error(f"Error optimizing DataFrame memory: {e}")
            return df
    
    def memory_monitor(self, threshold_mb: float = 1000):
        """
        Decorator to monitor memory usage and warn if threshold is exceeded.
        
        Args:
            threshold_mb: Memory threshold in MB
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self.enable_optimization:
                    return func(*args, **kwargs)
                
                initial_memory = psutil.Process().memory_info().rss / 1024 / 1024
                result = func(*args, **kwargs)
                final_memory = psutil.Process().memory_info().rss / 1024 / 1024
                
                memory_increase = final_memory - initial_memory
                
                if memory_increase > threshold_mb:
                    self.logger.warning(f"Function {func.__name__} increased memory by "
                                      f"{memory_increase:.2f}MB (threshold: {threshold_mb}MB)")
                
                return result
            return wrapper
        return decorator
    
    def chunk_processor(self, data: pd.DataFrame, 
                       process_func: Callable,
                       chunk_size: int = 10000,
                       **kwargs) -> pd.DataFrame:
        """
        Process large DataFrame in chunks to manage memory.
        
        Args:
            data: Input DataFrame
            process_func: Function to apply to each chunk
            chunk_size: Size of each chunk
            **kwargs: Additional arguments for process_func
            
        Returns:
            Processed DataFrame
        """
        try:
            if len(data) <= chunk_size:
                return process_func(data, **kwargs)
            
            results = []
            n_chunks = (len(data) + chunk_size - 1) // chunk_size
            
            self.logger.info(f"Processing {len(data)} rows in {n_chunks} chunks of size {chunk_size}")
            
            for i in range(0, len(data), chunk_size):
                chunk = data.iloc[i:i + chunk_size]
                processed_chunk = process_func(chunk, **kwargs)
                results.append(processed_chunk)
                
                # Clear memory
                del chunk
                
                if (i // chunk_size + 1) % 10 == 0:
                    self.logger.debug(f"Processed chunk {i // chunk_size + 1}/{n_chunks}")
            
            final_result = pd.concat(results, ignore_index=True)
            
            # Clear intermediate results
            del results
            
            self.logger.info(f"Chunk processing completed. Result shape: {final_result.shape}")
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error in chunk processing: {e}")
            raise


class ParallelProcessor:
    """
    Parallel processing utilities for ML pipelines.
    """
    
    def __init__(self, n_jobs: int = -1, backend: str = 'threading'):
        """
        Initialize parallel processor.
        
        Args:
            n_jobs: Number of parallel jobs (-1 for all CPUs)
            backend: Backend for parallel processing ('threading', 'multiprocessing')
        """
        self.n_jobs = n_jobs if n_jobs != -1 else mp.cpu_count()
        self.backend = backend
        self.logger = logging.getLogger(__name__)
        
    def parallel_apply(self, data: pd.DataFrame, 
                      func: Callable,
                      split_by: str = 'rows',
                      **kwargs) -> pd.DataFrame:
        """
        Apply function to DataFrame in parallel.
        
        Args:
            data: Input DataFrame
            func: Function to apply
            split_by: How to split data ('rows', 'columns', 'groups')
            **kwargs: Additional arguments for func
            
        Returns:
            Processed DataFrame
        """
        try:
            if split_by == 'rows':
                return self._parallel_apply_rows(data, func, **kwargs)
            elif split_by == 'columns':
                return self._parallel_apply_columns(data, func, **kwargs)
            else:
                self.logger.warning(f"Unknown split_by method: {split_by}. Using sequential processing.")
                return func(data, **kwargs)
                
        except Exception as e:
            self.logger.error(f"Error in parallel processing: {e}")
            return func(data, **kwargs)
    
    def _parallel_apply_rows(self, data: pd.DataFrame, 
                           func: Callable, **kwargs) -> pd.DataFrame:
        """Apply function to DataFrame rows in parallel."""
        try:
            # Split data into chunks
            chunk_size = max(1, len(data) // self.n_jobs)
            chunks = [data.iloc[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
            
            self.logger.info(f"Processing {len(data)} rows in {len(chunks)} parallel chunks")
            
            if self.backend == 'threading':
                with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                    results = list(executor.map(lambda chunk: func(chunk, **kwargs), chunks))
            else:
                with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                    results = list(executor.map(lambda chunk: func(chunk, **kwargs), chunks))
            
            # Combine results
            final_result = pd.concat(results, ignore_index=True)
            self.logger.info(f"Parallel processing completed. Result shape: {final_result.shape}")
            
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error in parallel row processing: {e}")
            return func(data, **kwargs)
    
    def _parallel_apply_columns(self, data: pd.DataFrame, 
                              func: Callable, **kwargs) -> pd.DataFrame:
        """Apply function to DataFrame columns in parallel."""
        try:
            # Split columns into chunks
            columns = data.columns.tolist()
            chunk_size = max(1, len(columns) // self.n_jobs)
            column_chunks = [columns[i:i + chunk_size] for i in range(0, len(columns), chunk_size)]
            
            self.logger.info(f"Processing {len(columns)} columns in {len(column_chunks)} parallel chunks")
            
            def process_column_chunk(col_chunk):
                return func(data[col_chunk], **kwargs)
            
            if self.backend == 'threading':
                with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                    results = list(executor.map(process_column_chunk, column_chunks))
            else:
                with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                    results = list(executor.map(process_column_chunk, column_chunks))
            
            # Combine results
            final_result = pd.concat(results, axis=1)
            self.logger.info(f"Parallel column processing completed. Result shape: {final_result.shape}")
            
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error in parallel column processing: {e}")
            return func(data, **kwargs)
    
    def parallel_cross_validation(self, estimator: BaseEstimator,
                                X: pd.DataFrame, y: pd.Series,
                                cv: int = 5, scoring: str = 'accuracy') -> Dict[str, float]:
        """
        Perform parallel cross-validation.
        
        Args:
            estimator: ML estimator
            X: Feature matrix
            y: Target vector
            cv: Number of CV folds
            scoring: Scoring metric
            
        Returns:
            Cross-validation results
        """
        try:
            self.logger.info(f"Starting parallel cross-validation with {self.n_jobs} jobs")
            
            scores = cross_val_score(
                estimator, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs
            )
            
            results = {
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'scores': scores.tolist(),
                'cv_folds': cv
            }
            
            self.logger.info(f"Cross-validation completed. Mean score: {results['mean_score']:.4f} "
                           f"(±{results['std_score']:.4f})")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in parallel cross-validation: {e}")
            raise
    
    def parallel_hyperparameter_tuning(self, estimator: BaseEstimator,
                                     param_grid: Dict[str, List],
                                     X: pd.DataFrame, y: pd.Series,
                                     cv: int = 5,
                                     scoring: str = 'accuracy',
                                     search_type: str = 'grid') -> Dict[str, Any]:
        """
        Perform parallel hyperparameter tuning.
        
        Args:
            estimator: ML estimator
            param_grid: Parameter grid for search
            X: Feature matrix
            y: Target vector
            cv: Number of CV folds
            scoring: Scoring metric
            search_type: Type of search ('grid', 'random')
            
        Returns:
            Best parameters and scores
        """
        try:
            self.logger.info(f"Starting parallel hyperparameter tuning ({search_type}) with {self.n_jobs} jobs")
            
            if search_type == 'grid':
                search = GridSearchCV(
                    estimator, param_grid, cv=cv, scoring=scoring, 
                    n_jobs=self.n_jobs, verbose=1
                )
            elif search_type == 'random':
                search = RandomizedSearchCV(
                    estimator, param_grid, cv=cv, scoring=scoring,
                    n_jobs=self.n_jobs, verbose=1, n_iter=50
                )
            else:
                raise ValueError(f"Unknown search_type: {search_type}")
            
            search.fit(X, y)
            
            results = {
                'best_params': search.best_params_,
                'best_score': search.best_score_,
                'best_estimator': search.best_estimator_,
                'cv_results': search.cv_results_
            }
            
            self.logger.info(f"Hyperparameter tuning completed. Best score: {results['best_score']:.4f}")
            self.logger.info(f"Best parameters: {results['best_params']}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in parallel hyperparameter tuning: {e}")
            raise


class OptimizedPipeline(Pipeline):
    """
    Enhanced scikit-learn Pipeline with optimization features.
    """
    
    def __init__(self, steps: List[Tuple[str, BaseEstimator]],
                 enable_profiling: bool = True,
                 enable_memory_optimization: bool = True,
                 enable_parallel_processing: bool = True,
                 n_jobs: int = -1):
        """
        Initialize optimized pipeline.
        
        Args:
            steps: Pipeline steps
            enable_profiling: Enable performance profiling
            enable_memory_optimization: Enable memory optimization
            enable_parallel_processing: Enable parallel processing
            n_jobs: Number of parallel jobs
        """
        super().__init__(steps)
        
        self.profiler = PerformanceProfiler(enable_profiling)
        self.memory_optimizer = MemoryOptimizer(enable_memory_optimization)
        self.parallel_processor = ParallelProcessor(n_jobs)
        
        self.enable_profiling = enable_profiling
        self.enable_memory_optimization = enable_memory_optimization
        self.enable_parallel_processing = enable_parallel_processing
        
        self.logger = logging.getLogger(__name__)
    
    @property
    def profile_function(self):
        """Get profiling decorator."""
        return self.profiler.profile_function
    
    def fit(self, X: pd.DataFrame, y: pd.Series = None, **fit_params):
        """
        Fit the optimized pipeline.
        
        Args:
            X: Feature matrix
            y: Target vector
            **fit_params: Additional fit parameters
            
        Returns:
            Self for method chaining
        """
        @self.profiler.profile_function('pipeline_fit')
        def _fit():
            # Optimize input data memory
            if self.enable_memory_optimization:
                X_optimized = self.memory_optimizer.optimize_dataframe(X)
            else:
                X_optimized = X
            
            return super(OptimizedPipeline, self).fit(X_optimized, y, **fit_params)
        
        return _fit()
    
    def transform(self, X: pd.DataFrame):
        """
        Transform data using the optimized pipeline.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed data
        """
        @self.profiler.profile_function('pipeline_transform')
        def _transform():
            # Optimize input data memory
            if self.enable_memory_optimization:
                X_optimized = self.memory_optimizer.optimize_dataframe(X)
            else:
                X_optimized = X
            
            return super(OptimizedPipeline, self).transform(X_optimized)
        
        return _transform()
    
    def predict(self, X: pd.DataFrame):
        """
        Make predictions using the optimized pipeline.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        @self.profiler.profile_function('pipeline_predict')
        def _predict():
            # Optimize input data memory
            if self.enable_memory_optimization:
                X_optimized = self.memory_optimizer.optimize_dataframe(X)
            else:
                X_optimized = X
            
            return super(OptimizedPipeline, self).predict(X_optimized)
        
        return _predict()
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report."""
        return {
            'profiling_summary': self.profiler.get_profile_summary(),
            'memory_info': {
                'current_memory_mb': psutil.Process().memory_info().rss / 1024 / 1024,
                'memory_percent': psutil.virtual_memory().percent
            },
            'cpu_info': {
                'cpu_count': mp.cpu_count(),
                'cpu_percent': psutil.cpu_percent(interval=1)
            }
        }
    
    def print_performance_report(self):
        """Print formatted performance report."""
        self.profiler.print_profile_report()
        
        report = self.get_performance_report()
        
        print("SYSTEM RESOURCE USAGE")
        print("="*50)
        print(f"Current Memory Usage: {report['memory_info']['current_memory_mb']:.2f} MB")
        print(f"System Memory Usage: {report['memory_info']['memory_percent']:.1f}%")
        print(f"CPU Count: {report['cpu_info']['cpu_count']}")
        print(f"CPU Usage: {report['cpu_info']['cpu_percent']:.1f}%")
        print("="*50 + "\n")


class CacheManager:
    """
    Caching manager for expensive computations.
    """
    
    def __init__(self, cache_dir: str = 'cache', enable_cache: bool = True):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Directory for cache files
            enable_cache: Whether to enable caching
        """
        self.cache_dir = cache_dir
        self.enable_cache = enable_cache
        self.logger = logging.getLogger(__name__)
        
        if enable_cache:
            import os
            os.makedirs(cache_dir, exist_ok=True)
    
    def cached_computation(self, cache_key: str, 
                          expiry_hours: int = 24):
        """
        Decorator for caching expensive computations.
        
        Args:
            cache_key: Unique key for caching
            expiry_hours: Cache expiry time in hours
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self.enable_cache:
                    return func(*args, **kwargs)
                
                cache_file = f"{self.cache_dir}/{cache_key}.joblib"
                
                # Check if cache exists and is valid
                if self._is_cache_valid(cache_file, expiry_hours):
                    try:
                        result = joblib.load(cache_file)
                        self.logger.info(f"Loaded result from cache: {cache_key}")
                        return result
                    except Exception as e:
                        self.logger.warning(f"Failed to load cache {cache_key}: {e}")
                
                # Compute and cache result
                result = func(*args, **kwargs)
                
                try:
                    joblib.dump(result, cache_file)
                    self.logger.info(f"Cached result: {cache_key}")
                except Exception as e:
                    self.logger.warning(f"Failed to cache result {cache_key}: {e}")
                
                return result
            return wrapper
        return decorator
    
    def _is_cache_valid(self, cache_file: str, expiry_hours: int) -> bool:
        """Check if cache file exists and is not expired."""
        try:
            import os
            from datetime import datetime, timedelta
            
            if not os.path.exists(cache_file):
                return False
            
            file_time = datetime.fromtimestamp(os.path.getmtime(cache_file))
            expiry_time = datetime.now() - timedelta(hours=expiry_hours)
            
            return file_time > expiry_time
            
        except Exception as e:
            self.logger.error(f"Error checking cache validity: {e}")
            return False
    
    def clear_cache(self, pattern: str = None):
        """
        Clear cache files.
        
        Args:
            pattern: File pattern to match (None for all files)
        """
        try:
            import os
            import glob
            
            if pattern:
                pattern_path = f"{self.cache_dir}/{pattern}"
                files = glob.glob(pattern_path)
            else:
                files = glob.glob(f"{self.cache_dir}/*")
            
            for file in files:
                os.remove(file)
                self.logger.info(f"Removed cache file: {file}")
            
            self.logger.info(f"Cleared {len(files)} cache files")
            
        except Exception as e:
            self.logger.error(f"Error clearing cache: {e}")


def create_optimized_pipeline(steps: List[Tuple[str, BaseEstimator]],
                            optimization_config: Dict[str, Any] = None) -> OptimizedPipeline:
    """
    Create an optimized pipeline with performance enhancements.
    
    Args:
        steps: Pipeline steps
        optimization_config: Optimization configuration
        
    Returns:
        Optimized pipeline
    """
    config = optimization_config or {}
    
    try:
        pipeline = OptimizedPipeline(
            steps=steps,
            enable_profiling=config.get('enable_profiling', True),
            enable_memory_optimization=config.get('enable_memory_optimization', True),
            enable_parallel_processing=config.get('enable_parallel_processing', True),
            n_jobs=config.get('n_jobs', -1)
        )
        
        logging.info(f"Created optimized pipeline with {len(steps)} steps")
        return pipeline
        
    except Exception as e:
        logging.error(f"Error creating optimized pipeline: {e}")
        # Fallback to standard pipeline
        return Pipeline(steps)

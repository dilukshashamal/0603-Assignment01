"""
Model Development Module
Contains advanced ML techniques for churn prediction
"""

# Import key classes for easier access
try:
    from .enhanced_main_pipeline import EnhancedChurnPredictionPipeline
    from .advanced_imbalance_handling import AdvancedImbalanceHandler
    from .advanced_ensemble_techniques import StackingEnsemble, AdvancedVotingClassifier, ModelBlender
    from .advanced_feature_engineering import (
        TemporalFeatureExtractor, 
        InteractionFeatureCreator, 
        DomainSpecificFeatureEngineer,
        AdvancedFeatureSelector
    )
    from .pipeline_optimization import (
        PerformanceProfiler, 
        MemoryOptimizer, 
        ParallelProcessor,
        OptimizedPipeline
    )
except ImportError as e:
    # Handle import errors gracefully
    import logging
    logging.warning(f"Some advanced modules not available: {e}")

__all__ = [
    'EnhancedChurnPredictionPipeline',
    'AdvancedImbalanceHandler',
    'StackingEnsemble',
    'AdvancedVotingClassifier', 
    'ModelBlender',
    'TemporalFeatureExtractor',
    'InteractionFeatureCreator',
    'DomainSpecificFeatureEngineer',
    'AdvancedFeatureSelector',
    'PerformanceProfiler',
    'MemoryOptimizer',
    'ParallelProcessor',
    'OptimizedPipeline'
]

#!/usr/bin/env python3
import sys
import os
from pathlib import Path

# Add the src directory to Python path
current_dir = Path(__file__).parent
src_dir = current_dir / 'src'
sys.path.insert(0, str(src_dir))

# Import the enhanced pipeline with proper error handling
try:
    from src.model_development.enhanced_main_pipeline import EnhancedChurnPredictionPipeline
    ENHANCED_AVAILABLE = True
except ImportError:
    try:
        # Alternative import path
        sys.path.append(str(current_dir / 'src'))
        import model_development.enhanced_main_pipeline as emp
        EnhancedChurnPredictionPipeline = emp.EnhancedChurnPredictionPipeline
        ENHANCED_AVAILABLE = True
    except ImportError:
        ENHANCED_AVAILABLE = False
        EnhancedChurnPredictionPipeline = None

def get_pipeline_class():
    """Get the best available pipeline class."""
    if ENHANCED_AVAILABLE and EnhancedChurnPredictionPipeline:
        return EnhancedChurnPredictionPipeline
    else:
        # Return basic pipeline as fallback
        try:
            from fixed_pipeline import ChurnPredictionPipeline
            return ChurnPredictionPipeline
        except ImportError:
            raise ImportError("No pipeline classes available")

def is_enhanced_available():
    """Check if enhanced pipeline is available."""
    return ENHANCED_AVAILABLE

__all__ = ['EnhancedChurnPredictionPipeline', 'get_pipeline_class', 'is_enhanced_available']

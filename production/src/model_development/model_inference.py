import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator
import pickle
import joblib
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelInferenceError(Exception):
    """Custom exception for model inference errors."""
    pass

class ModelInference:
    """Model inference pipeline for predictions."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config = self._load_config(config_path)
        self.model = None
        self.preprocessors = {}
        self.model_metadata = {}
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('inference', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {}
    
    def load_model(self, model_path: Union[str, Path]) -> None:
        """Load trained model from file."""
        try:
            model_path = Path(model_path)
            if not model_path.exists():
                raise ModelInferenceError(f"Model file not found: {model_path}")
            
            logger.info(f"Loading model from: {model_path}")
            
            if model_path.suffix == '.pkl':
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)
            elif model_path.suffix == '.joblib':
                model_data = joblib.load(model_path)
            else:
                raise ModelInferenceError(f"Unsupported model file format: {model_path.suffix}")
            
            # Handle different model storage formats
            if isinstance(model_data, dict):
                self.model = model_data.get('model')
                self.preprocessors = model_data.get('preprocessors', {})
                self.model_metadata = model_data.get('metadata', {})
            else:
                self.model = model_data
            
            if self.model is None:
                raise ModelInferenceError("No model found in loaded data")
            
            logger.info(f"Model loaded successfully: {type(self.model).__name__}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise ModelInferenceError(f"Model loading failed: {str(e)}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on input data."""
        try:
            if self.model is None:
                raise ModelInferenceError("No model loaded. Call load_model() first.")
            
            logger.info(f"Making predictions on {len(X)} samples")
            
            # Apply preprocessing if available
            X_processed = self._preprocess_data(X)
            
            # Make predictions
            predictions = self.model.predict(X_processed)
            
            logger.info("Predictions completed successfully")
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            raise ModelInferenceError(f"Prediction failed: {str(e)}")
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Make probability predictions on input data."""
        try:
            if self.model is None:
                raise ModelInferenceError("No model loaded. Call load_model() first.")
            
            if not hasattr(self.model, 'predict_proba'):
                raise ModelInferenceError("Model does not support probability predictions")
            
            logger.info(f"Making probability predictions on {len(X)} samples")
            
            # Apply preprocessing if available
            X_processed = self._preprocess_data(X)
            
            # Make probability predictions
            probabilities = self.model.predict_proba(X_processed)
            
            logger.info("Probability predictions completed successfully")
            return probabilities
            
        except Exception as e:
            logger.error(f"Error making probability predictions: {str(e)}")
            raise ModelInferenceError(f"Probability prediction failed: {str(e)}")
    
    def _preprocess_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing steps to input data."""
        try:
            X_processed = X.copy()
            
            # Apply each preprocessor in order
            for step_name, preprocessor in self.preprocessors.items():
                if hasattr(preprocessor, 'transform'):
                    logger.debug(f"Applying preprocessing step: {step_name}")
                    X_processed = preprocessor.transform(X_processed)
            
            return X_processed
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            raise ModelInferenceError(f"Preprocessing failed: {str(e)}")
    
    def batch_predict(
        self, 
        data_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        batch_size: int = 1000
    ) -> pd.DataFrame:
        """Perform batch predictions on large datasets."""
        try:
            data_path = Path(data_path)
            logger.info(f"Starting batch prediction from: {data_path}")
            
            # Load data
            if data_path.suffix == '.csv':
                data = pd.read_csv(data_path)
            elif data_path.suffix in ['.xlsx', '.xls']:
                data = pd.read_excel(data_path)
            else:
                raise ModelInferenceError(f"Unsupported data format: {data_path.suffix}")
            
            # Process in batches
            predictions = []
            probabilities = []
            
            for i in range(0, len(data), batch_size):
                batch = data.iloc[i:i+batch_size]
                logger.info(f"Processing batch {i//batch_size + 1}/{(len(data)-1)//batch_size + 1}")
                
                batch_pred = self.predict(batch)
                predictions.extend(batch_pred)
                
                if hasattr(self.model, 'predict_proba'):
                    batch_proba = self.predict_proba(batch)
                    probabilities.extend(batch_proba[:, 1])  # Positive class probability
            
            # Create results dataframe
            results = data.copy()
            results['prediction'] = predictions
            if probabilities:
                results['probability'] = probabilities
            
            # Save results if output path provided
            if output_path:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                results.to_csv(output_path, index=False)
                logger.info(f"Batch predictions saved to: {output_path}")
            
            logger.info(f"Batch prediction completed for {len(data)} samples")
            return results
            
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise ModelInferenceError(f"Batch prediction failed: {str(e)}")
    
    def predict_batch(self, data: Union[pd.DataFrame, str, Path], **kwargs) -> pd.DataFrame:
        """Alias for batch_predict for backward compatibility."""
        return self.batch_predict(data, **kwargs)
    
    def predict_single(self, sample: Union[pd.Series, pd.DataFrame, Dict], **kwargs) -> Dict[str, Any]:
        """Make prediction for a single sample."""
        try:
            if self.model is None:
                raise ModelInferenceError("No model loaded. Call load_model() first.")
            
            # Convert input to DataFrame
            if isinstance(sample, dict):
                sample_df = pd.DataFrame([sample])
            elif isinstance(sample, pd.Series):
                sample_df = sample.to_frame().T
            elif isinstance(sample, pd.DataFrame):
                sample_df = sample.iloc[[0]] if len(sample) > 1 else sample
            else:
                raise ModelInferenceError(f"Unsupported input type: {type(sample)}")
            
            # Make prediction
            prediction = self.predict(sample_df)[0]
            result = {'prediction': prediction}
            
            # Add probability if available
            if hasattr(self.model, 'predict_proba'):
                proba = self.predict_proba(sample_df)[0]
                result['probability'] = proba[1]  # Positive class probability
                result['probabilities'] = proba.tolist()
            
            return result
            
        except Exception as e:
            logger.error(f"Error in single prediction: {str(e)}")
            raise ModelInferenceError(f"Single prediction failed: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        try:
            if self.model is None:
                return {"status": "No model loaded"}
            
            info = {
                "model_type": type(self.model).__name__,
                "model_module": type(self.model).__module__,
                "has_predict_proba": hasattr(self.model, 'predict_proba'),
                "preprocessors": list(self.preprocessors.keys()),
                "metadata": self.model_metadata
            }
            
            # Add model parameters if available
            if hasattr(self.model, 'get_params'):
                info["parameters"] = self.model.get_params()
            
            return info
            
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            return {"error": str(e)}


# Aliases for backward compatibility
BatchInference = ModelInference
RealTimeInference = ModelInference

# Example usage
if __name__ == "__main__":
    print("Model Inference Module - Ready for use")

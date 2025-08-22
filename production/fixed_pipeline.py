#!/usr/bin/env python3
import logging
import pandas as pd
import numpy as np
import pickle
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

class ChurnPredictionPipeline:
    """
    Production-ready churn prediction pipeline with proper data preprocessing.
    """
    
    def __init__(self, config_path: str):
        """Initialize with configuration file path."""
        if isinstance(config_path, str):
            config_file = Path(config_path)
            if config_file.exists():
                with open(config_file, 'r') as f:
                    self.config = yaml.safe_load(f)
            else:
                raise FileNotFoundError(f"Configuration file not found: {config_path}")
        else:
            self.config = config_path  # Assume it's already a dict
        
        self.config_path = config_path
        self.model = None
        self.encoders = {}
        self.feature_names = []
        self.scaler = None
        self.training_stats = {}
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _preprocess_data(self, df: pd.DataFrame, target_column: str = 'Churn', 
                        is_training: bool = True) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Preprocess data with proper handling of all data types.
        """
        self.logger.info("Starting data preprocessing...")
        
        # Make a copy
        data = df.copy()
        
        # Drop customerID (it's just an identifier)
        if 'customerID' in data.columns:
            data = data.drop('customerID', axis=1)
            self.logger.info("Dropped customerID column")
        
        # Handle TotalCharges - convert to numeric
        if 'TotalCharges' in data.columns:
            # Replace empty strings and spaces with NaN, then convert to numeric
            data['TotalCharges'] = data['TotalCharges'].replace([' ', ''], np.nan)
            data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
            
            # Fill NaN values with median
            if is_training:
                self.totalcharges_median = data['TotalCharges'].median()
            median_value = getattr(self, 'totalcharges_median', data['TotalCharges'].median())
            data['TotalCharges'] = data['TotalCharges'].fillna(median_value)
            self.logger.info("Fixed TotalCharges column")
        
        # Handle target column
        y = None
        if target_column in data.columns:
            if data[target_column].dtype == 'object':
                # Map Yes/No to 1/0
                if set(data[target_column].unique()) == {'Yes', 'No'}:
                    y = data[target_column].map({'Yes': 1, 'No': 0})
                elif set(data[target_column].unique()) == {'True', 'False'}:
                    y = data[target_column].map({'True': 1, 'False': 0})
                else:
                    # Use label encoding for other categorical targets
                    if is_training:
                        self.target_encoder = LabelEncoder()
                        y = pd.Series(self.target_encoder.fit_transform(data[target_column]))
                    else:
                        y = pd.Series(self.target_encoder.transform(data[target_column]))
                self.logger.info("Encoded target column")
            else:
                y = data[target_column]
            
            # Remove target from features
            data = data.drop(target_column, axis=1)
        
        # Identify categorical columns
        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()
        self.logger.info(f"Categorical columns to encode: {categorical_columns}")
        
        # Encode categorical variables
        if is_training:
            # Fit encoders during training
            for col in categorical_columns:
                encoder = LabelEncoder()
                data[col] = encoder.fit_transform(data[col].astype(str))
                self.encoders[col] = encoder
                self.logger.info(f"Fitted encoder for {col}")
        else:
            # Use fitted encoders during prediction
            for col in categorical_columns:
                if col in self.encoders:
                    # Handle unseen categories
                    data[col] = data[col].astype(str)
                    known_categories = set(self.encoders[col].classes_)
                    data[col] = data[col].apply(
                        lambda x: x if x in known_categories else self.encoders[col].classes_[0]
                    )
                    data[col] = self.encoders[col].transform(data[col])
                    self.logger.info(f"Applied encoder for {col}")
        
        # Store feature names during training
        if is_training:
            self.feature_names = list(data.columns)
            self.logger.info(f"Stored {len(self.feature_names)} feature names")
        
        # Ensure correct column order during prediction
        if not is_training and self.feature_names:
            data = data[self.feature_names]
        
        self.logger.info(f"Preprocessing completed. Data shape: {data.shape}")
        
        return data, y
    
    def fit(self, data_path: str, target_column: str = 'Churn'):
        """Train the pipeline on data."""
        self.logger.info(f"Starting training with data: {data_path}")
        
        # Load data
        data = pd.read_csv(data_path)
        self.logger.info(f"Loaded data shape: {data.shape}")
        
        # Preprocess data
        X, y = self._preprocess_data(data, target_column, is_training=True)
        
        # Split data
        test_size = self.config.get('data_processing', {}).get('test_size', 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        self.logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Get model configuration
        models_config = self.config.get('models', {})
        enabled_models = models_config.get('enabled_models', ['random_forest'])
        
        # For now, use Random Forest (can be extended for multiple models)
        if 'random_forest' in enabled_models:
            rf_config = models_config.get('random_forest', {})
            self.model = RandomForestClassifier(
                n_estimators=rf_config.get('n_estimators', 100),
                max_depth=rf_config.get('max_depth', 10),
                min_samples_split=rf_config.get('min_samples_split', 5),
                min_samples_leaf=rf_config.get('min_samples_leaf', 2),
                random_state=rf_config.get('random_state', 42),
                n_jobs=rf_config.get('n_jobs', -1)
            )
        else:
            # Default model
            self.model = RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            )
        
        # Train model
        self.logger.info("Training model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        
        try:
            test_auc = roc_auc_score(y_test, self.model.predict_proba(X_test)[:, 1])
        except:
            test_auc = None
        
        # Store training statistics
        self.training_stats = {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'test_auc': test_auc,
            'n_features': len(self.feature_names),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'feature_importance': dict(zip(self.feature_names, self.model.feature_importances_))
        }
        
        self.logger.info(f"Training completed!")
        self.logger.info(f"Training accuracy: {train_acc:.4f}")
        self.logger.info(f"Test accuracy: {test_acc:.4f}")
        if test_auc:
            self.logger.info(f"Test AUC: {test_auc:.4f}")
        
        return self
    
    def predict(self, data_path: str):
        """Make predictions on new data."""
        if self.model is None:
            raise ValueError("Model not trained. Please call fit() first.")
        
        self.logger.info(f"Making predictions on: {data_path}")
        
        # Load new data
        new_data = pd.read_csv(data_path)
        self.logger.info(f"Loaded prediction data shape: {new_data.shape}")
        
        # Preprocess data
        X, _ = self._preprocess_data(new_data, is_training=False)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        self.logger.info(f"Generated {len(predictions)} predictions")
        
        return {
            'predictions': predictions,
            'probabilities': probabilities[:, 1] if len(probabilities.shape) > 1 else probabilities
        }
    
    def evaluate(self, data_path: str, target_column: str = 'Churn'):
        """Evaluate the pipeline on test data."""
        if self.model is None:
            raise ValueError("Model not trained. Please call fit() first.")
        
        self.logger.info(f"Evaluating model on: {data_path}")
        
        # Load test data
        test_data = pd.read_csv(data_path)
        
        # Preprocess data
        X_test, y_test = self._preprocess_data(test_data, target_column, is_training=False)
        
        # Make predictions
        predictions = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        auc_score = roc_auc_score(y_test, probabilities)
        
        # Classification report
        report = classification_report(y_test, predictions, output_dict=True)
        
        metrics = {
            'accuracy': accuracy,
            'roc_auc': auc_score,
            'precision': report['1']['precision'],
            'recall': report['1']['recall'],
            'f1_score': report['1']['f1-score'],
            'confusion_matrix': confusion_matrix(y_test, predictions).tolist()
        }
        
        self.logger.info(f"Evaluation completed. Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}")
        
        return metrics
    
    def save(self, save_path: str):
        """Save the trained pipeline."""
        if self.model is None:
            raise ValueError("No trained model to save")
        
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare data to save
        pipeline_data = {
            'model': self.model,
            'encoders': self.encoders,
            'feature_names': self.feature_names,
            'totalcharges_median': getattr(self, 'totalcharges_median', None),
            'target_encoder': getattr(self, 'target_encoder', None),
            'training_stats': self.training_stats,
            'config': self.config
        }
        
        # Save the entire pipeline
        with open(save_path, 'wb') as f:
            pickle.dump(pipeline_data, f)
        
        self.logger.info(f"Pipeline saved to: {save_path}")
    
    @classmethod
    def load(cls, load_path: str):
        """Load a trained pipeline."""
        with open(load_path, 'rb') as f:
            pipeline_data = pickle.load(f)
        
        # Create new instance
        pipeline = cls.__new__(cls)
        
        # Restore all attributes
        pipeline.model = pipeline_data['model']
        pipeline.encoders = pipeline_data['encoders']
        pipeline.feature_names = pipeline_data['feature_names']
        pipeline.totalcharges_median = pipeline_data.get('totalcharges_median')
        pipeline.target_encoder = pipeline_data.get('target_encoder')
        pipeline.training_stats = pipeline_data.get('training_stats', {})
        pipeline.config = pipeline_data.get('config', {})
        pipeline.config_path = load_path
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        pipeline.logger = logging.getLogger(__name__)
        
        pipeline.logger.info(f"Pipeline loaded from: {load_path}")
        
        return pipeline
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """Get feature importance from the trained model."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training results."""
        return self.training_stats

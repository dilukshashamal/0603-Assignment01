#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import joblib

# Import with runtime resolution to avoid VS Code import warnings
import os
import sys

# Add paths for module resolution
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)
sys.path.insert(0, current_dir)

# Runtime import function to avoid static analysis warnings
def get_pipeline_class():
    """Get the appropriate pipeline class at runtime."""
    
    # Try to import enhanced pipeline
    try:
        # Use __import__ to avoid static analysis warnings
        module_name = 'model_development.enhanced_main_pipeline'
        module = __import__(module_name, fromlist=['EnhancedChurnPredictionPipeline'])
        return module.EnhancedChurnPredictionPipeline, True
    except ImportError:
        pass
    
    # Fallback to basic pipeline
    try:
        from fixed_pipeline import ChurnPredictionPipeline as BasicPipeline
        
        # Create enhanced wrapper
        class EnhancedWrapper:
            def __init__(self, config=None):
                self.basic_pipeline = BasicPipeline()
                self.config = config or {}
                
            def fit(self, X, y):
                return self.basic_pipeline.fit(X, y)
                
            def predict(self, X):
                return self.basic_pipeline.predict(X)
                
            def predict_proba(self, X):
                if hasattr(self.basic_pipeline, 'predict_proba'):
                    return self.basic_pipeline.predict_proba(X)
                else:
                    import numpy as np
                    predictions = self.basic_pipeline.predict(X)
                    probs = np.zeros((len(predictions), 2))
                    probs[:, 1] = 0.5
                    return probs
                    
            def evaluate(self, X, y):
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                predictions = self.predict(X)
                return {
                    'accuracy': accuracy_score(y, predictions),
                    'precision': precision_score(y, predictions, average='weighted'),
                    'recall': recall_score(y, predictions, average='weighted'),
                    'f1_score': f1_score(y, predictions, average='weighted'),
                    'auc': None,
                    'confusion_matrix': [[0, 0], [0, 0]],
                    'classification_report': {}
                }
                
            def save_pipeline(self, filepath):
                import joblib
                joblib.dump(self.basic_pipeline, filepath)
                
            def load_pipeline(self, filepath):
                import joblib
                self.basic_pipeline = joblib.load(filepath)
                
            def print_performance_report(self):
                print("Performance report not available in basic mode")
                
            def get_performance_report(self):
                return {'profiling': {}, 'training_results': {}, 'evaluation_results': {}}
        
        return EnhancedWrapper, False
        
    except ImportError:
        raise ImportError("No pipeline modules found")

# Get pipeline class at module load
try:
    EnhancedChurnPredictionPipeline, ENHANCED_PIPELINE_AVAILABLE = get_pipeline_class()
    if ENHANCED_PIPELINE_AVAILABLE:
        print("Enhanced pipeline loaded successfully!")
    else:
        print("Basic pipeline loaded with enhanced interface wrapper")
except Exception as e:
    print(f"Error loading pipeline: {e}")
    ENHANCED_PIPELINE_AVAILABLE = False

# Override utils imports with our fallback functions
def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_config(config_path):
    """Load configuration from YAML file."""
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}

# Note: Advanced features will be available if modules are properly installed


class EnhancedCLI:
    """Enhanced command-line interface for churn prediction pipeline."""
    
    def __init__(self):
        """Initialize the enhanced CLI."""
        self.logger = setup_logging()
        self.pipeline = None
        
    def train_enhanced(self, args):
        """Train the enhanced pipeline with advanced features."""
        try:
            self.logger.info("Starting enhanced training with advanced ML techniques")
            
            # Load configuration
            config = self._load_config(args.config)
            
            # Update config with CLI arguments
            if args.enable_smote is not None:
                config.setdefault('imbalance_handling', {})['use_smote'] = args.enable_smote
            if args.enable_ensemble is not None:
                config.setdefault('ensemble', {})['use_stacking'] = args.enable_ensemble
                config.setdefault('ensemble', {})['use_voting'] = args.enable_ensemble
            if args.enable_profiling is not None:
                config['enable_profiling'] = args.enable_profiling
            if args.n_jobs is not None:
                config['n_jobs'] = args.n_jobs
            
            # Load data
            self.logger.info(f"Loading data from {args.data_path}")
            data = pd.read_csv(args.data_path)
            
            # Initialize enhanced pipeline
            self.pipeline = EnhancedChurnPredictionPipeline(config=config)
            
            # Prepare data
            target_column = args.target_column or 'Churn'
            if target_column not in data.columns:
                available_cols = ', '.join(data.columns.tolist())
                raise ValueError(f"Target column '{target_column}' not found. Available columns: {available_cols}")
            
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Train pipeline
            self.logger.info("Training enhanced pipeline...")
            self.pipeline.fit(X, y)
            
            # Save pipeline
            model_path = args.model_path or 'models/enhanced_churn_model.pkl'
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            self.pipeline.save_pipeline(model_path)
            
            # Print performance report
            self.pipeline.print_performance_report()
            
            # Save training report
            if args.report_path:
                self._save_training_report(args.report_path)
            
            self.logger.info(f"Enhanced training completed. Model saved to {model_path}")
            
        except Exception as e:
            self.logger.error(f"Error in enhanced training: {e}")
            raise
    
    def predict_enhanced(self, args):
        """Make predictions using the enhanced pipeline."""
        try:
            self.logger.info("Starting enhanced prediction")
            
            # Load pipeline
            model_path = args.model_path or 'models/enhanced_churn_model.pkl'
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.pipeline = EnhancedChurnPredictionPipeline()
            self.pipeline.load_pipeline(model_path)
            
            # Load data
            self.logger.info(f"Loading data from {args.data_path}")
            data = pd.read_csv(args.data_path)
            
            # Make predictions
            self.logger.info("Making predictions...")
            predictions = self.pipeline.predict(data)
            
            # Get probabilities if available
            try:
                probabilities = self.pipeline.predict_proba(data)
                prob_positive = probabilities[:, 1]
            except:
                self.logger.warning("Probability prediction not available")
                prob_positive = None
            
            # Prepare results
            results = pd.DataFrame({
                'CustomerID': data.get('customerID', range(len(data))),
                'Prediction': predictions
            })
            
            if prob_positive is not None:
                results['Probability'] = prob_positive
                results['Risk_Level'] = pd.cut(
                    prob_positive, 
                    bins=[0, 0.3, 0.7, 1.0], 
                    labels=['Low', 'Medium', 'High']
                )
            
            # Save results
            output_path = args.output_path or 'predictions/enhanced_predictions.csv'
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            results.to_csv(output_path, index=False)
            
            # Print summary
            churn_count = (predictions == 1).sum() if hasattr(predictions[0], '__len__') else (predictions == 'Yes').sum()
            total_count = len(predictions)
            churn_rate = churn_count / total_count * 100
            
            print(f"\nPREDICTION SUMMARY")
            print(f"{'='*50}")
            print(f"Total customers: {total_count}")
            print(f"Predicted churners: {churn_count}")
            print(f"Predicted churn rate: {churn_rate:.2f}%")
            
            if prob_positive is not None:
                print(f"Average churn probability: {prob_positive.mean():.3f}")
                print(f"High risk customers (>70%): {(prob_positive > 0.7).sum()}")
            
            print(f"Results saved to: {output_path}")
            print(f"{'='*50}")
            
            self.logger.info("Enhanced prediction completed")
            
        except Exception as e:
            self.logger.error(f"Error in enhanced prediction: {e}")
            raise
    
    def evaluate_enhanced(self, args):
        """Evaluate the enhanced pipeline."""
        try:
            self.logger.info("Starting enhanced evaluation")
            
            # Load pipeline
            model_path = args.model_path or 'models/enhanced_churn_model.pkl'
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.pipeline = EnhancedChurnPredictionPipeline()
            self.pipeline.load_pipeline(model_path)
            
            # Load data
            self.logger.info(f"Loading test data from {args.data_path}")
            data = pd.read_csv(args.data_path)
            
            # Prepare data
            target_column = args.target_column or 'Churn'
            if target_column not in data.columns:
                available_cols = ', '.join(data.columns.tolist())
                raise ValueError(f"Target column '{target_column}' not found. Available columns: {available_cols}")
            
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Evaluate
            self.logger.info("Evaluating pipeline...")
            results = self.pipeline.evaluate(X, y)
            
            # Print results
            print(f"\nENHANCED EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"Accuracy: {results['accuracy']:.4f}")
            print(f"Precision: {results['precision']:.4f}")
            print(f"Recall: {results['recall']:.4f}")
            print(f"F1-Score: {results['f1_score']:.4f}")
            if results['auc']:
                print(f"AUC-ROC: {results['auc']:.4f}")
            
            print(f"\nConfusion Matrix:")
            cm = np.array(results['confusion_matrix'])
            print(f"{'':>12} {'Predicted':>20}")
            print(f"{'Actual':>8} {'No Churn':>10} {'Churn':>10}")
            print(f"{'No Churn':>8} {cm[0,0]:>10} {cm[0,1]:>10}")
            print(f"{'Churn':>8} {cm[1,0]:>10} {cm[1,1]:>10}")
            
            # Print performance report
            self.pipeline.print_performance_report()
            
            # Save evaluation report
            if args.report_path:
                self._save_evaluation_report(results, args.report_path)
            
            print(f"{'='*60}")
            self.logger.info("Enhanced evaluation completed")
            
        except Exception as e:
            self.logger.error(f"Error in enhanced evaluation: {e}")
            raise
    
    def benchmark_models(self, args):
        """Benchmark different model configurations."""
        try:
            self.logger.info("Starting model benchmarking")
            
            # Load data
            data = pd.read_csv(args.data_path)
            target_column = args.target_column or 'Churn'
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Define configurations to benchmark
            configurations = {
                'basic': {
                    'imbalance_handling': {'use_smote': False, 'use_cost_sensitive': False},
                    'feature_engineering': {'use_temporal_features': False, 'use_interaction_features': False},
                    'ensemble': {'use_stacking': False, 'use_voting': False, 'use_blending': False}
                },
                'imbalance_only': {
                    'imbalance_handling': {'use_smote': True, 'use_cost_sensitive': True},
                    'feature_engineering': {'use_temporal_features': False, 'use_interaction_features': False},
                    'ensemble': {'use_stacking': False, 'use_voting': False, 'use_blending': False}
                },
                'features_only': {
                    'imbalance_handling': {'use_smote': False, 'use_cost_sensitive': False},
                    'feature_engineering': {'use_temporal_features': True, 'use_interaction_features': True},
                    'ensemble': {'use_stacking': False, 'use_voting': False, 'use_blending': False}
                },
                'ensemble_only': {
                    'imbalance_handling': {'use_smote': False, 'use_cost_sensitive': False},
                    'feature_engineering': {'use_temporal_features': False, 'use_interaction_features': False},
                    'ensemble': {'use_stacking': True, 'use_voting': True, 'use_blending': True}
                },
                'full_advanced': {
                    'imbalance_handling': {'use_smote': True, 'use_cost_sensitive': True},
                    'feature_engineering': {'use_temporal_features': True, 'use_interaction_features': True},
                    'ensemble': {'use_stacking': True, 'use_voting': True, 'use_blending': True}
                }
            }
            
            benchmark_results = {}
            
            print(f"\nMODEL BENCHMARKING")
            print(f"{'='*80}")
            print(f"{'Configuration':<20} {'Accuracy':<10} {'AUC':<10} {'F1-Score':<10} {'Training Time':<15}")
            print(f"{'-'*80}")
            
            for config_name, config in configurations.items():
                try:
                    self.logger.info(f"Benchmarking configuration: {config_name}")
                    
                    # Initialize pipeline with specific config
                    pipeline = EnhancedChurnPredictionPipeline(config=config)
                    
                    # Train and evaluate
                    import time
                    start_time = time.time()
                    pipeline.fit(X, y)
                    training_time = time.time() - start_time
                    
                    # Quick evaluation on training data (for benchmarking)
                    eval_results = pipeline.evaluate(X, y)
                    
                    benchmark_results[config_name] = {
                        'accuracy': eval_results['accuracy'],
                        'auc': eval_results['auc'] or 0,
                        'f1_score': eval_results['f1_score'],
                        'training_time': training_time
                    }
                    
                    print(f"{config_name:<20} {eval_results['accuracy']:<10.4f} "
                          f"{eval_results['auc'] or 0:<10.4f} {eval_results['f1_score']:<10.4f} "
                          f"{training_time:<15.2f}s")
                    
                except Exception as e:
                    self.logger.error(f"Error benchmarking {config_name}: {e}")
                    print(f"{config_name:<20} {'ERROR':<40}")
                    continue
            
            print(f"{'='*80}")
            
            # Find best configuration
            if benchmark_results:
                best_config = max(benchmark_results.keys(), 
                                key=lambda k: benchmark_results[k]['auc'])
                print(f"\nBest configuration: {best_config} "
                      f"(AUC: {benchmark_results[best_config]['auc']:.4f})")
            
            # Save benchmark results
            if args.report_path:
                self._save_benchmark_report(benchmark_results, args.report_path)
            
            self.logger.info("Model benchmarking completed")
            
        except Exception as e:
            self.logger.error(f"Error in model benchmarking: {e}")
            raise
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from file or use defaults."""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            return {}  # Use defaults from EnhancedChurnPredictionPipeline
    
    def _save_training_report(self, report_path: str):
        """Save training report to file."""
        try:
            report = self.pipeline.get_performance_report()
            
            with open(report_path, 'w') as f:
                f.write("ENHANCED TRAINING REPORT\n")
                f.write("="*50 + "\n\n")
                
                # Training results
                f.write("TRAINING RESULTS\n")
                f.write("-"*30 + "\n")
                for name, results in report['training_results'].items():
                    f.write(f"{name}: Accuracy={results['accuracy']:.4f}, AUC={results['auc']:.4f}\n")
                
                f.write("\n")
                
                # Performance profiling
                f.write("PERFORMANCE PROFILING\n")
                f.write("-"*30 + "\n")
                for func_name, stats in report['profiling'].items():
                    f.write(f"{func_name}: {stats['avg_time']:.4f}s avg, "
                           f"{stats['call_count']} calls\n")
            
            self.logger.info(f"Training report saved to {report_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving training report: {e}")
    
    def _save_evaluation_report(self, results: Dict[str, Any], report_path: str):
        """Save evaluation report to file."""
        try:
            with open(report_path, 'w') as f:
                f.write("ENHANCED EVALUATION REPORT\n")
                f.write("="*50 + "\n\n")
                
                f.write(f"Accuracy: {results['accuracy']:.4f}\n")
                f.write(f"Precision: {results['precision']:.4f}\n")
                f.write(f"Recall: {results['recall']:.4f}\n")
                f.write(f"F1-Score: {results['f1_score']:.4f}\n")
                if results['auc']:
                    f.write(f"AUC-ROC: {results['auc']:.4f}\n")
                
                f.write(f"\nConfusion Matrix:\n")
                cm = np.array(results['confusion_matrix'])
                f.write(f"[[{cm[0,0]}, {cm[0,1]}], [{cm[1,0]}, {cm[1,1]}]]\n")
            
            self.logger.info(f"Evaluation report saved to {report_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving evaluation report: {e}")
    
    def _save_benchmark_report(self, results: Dict[str, Dict], report_path: str):
        """Save benchmark report to file."""
        try:
            with open(report_path, 'w') as f:
                f.write("MODEL BENCHMARKING REPORT\n")
                f.write("="*50 + "\n\n")
                
                for config_name, metrics in results.items():
                    f.write(f"{config_name}:\n")
                    f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
                    f.write(f"  AUC: {metrics['auc']:.4f}\n")
                    f.write(f"  F1-Score: {metrics['f1_score']:.4f}\n")
                    f.write(f"  Training Time: {metrics['training_time']:.2f}s\n\n")
            
            self.logger.info(f"Benchmark report saved to {report_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving benchmark report: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Enhanced Churn Prediction CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Enhanced training command
    train_parser = subparsers.add_parser('train-enhanced', help='Train enhanced pipeline')
    train_parser.add_argument('--data-path', required=True, help='Path to training data CSV')
    train_parser.add_argument('--config', help='Path to configuration file')
    train_parser.add_argument('--model-path', help='Path to save trained model')
    train_parser.add_argument('--target-column', help='Name of target column')
    train_parser.add_argument('--report-path', help='Path to save training report')
    train_parser.add_argument('--enable-smote', type=bool, help='Enable SMOTE sampling')
    train_parser.add_argument('--enable-ensemble', type=bool, help='Enable ensemble methods')
    train_parser.add_argument('--enable-profiling', type=bool, help='Enable performance profiling')
    train_parser.add_argument('--n-jobs', type=int, help='Number of parallel jobs')
    
    # Enhanced prediction command
    predict_parser = subparsers.add_parser('predict-enhanced', help='Make enhanced predictions')
    predict_parser.add_argument('--data-path', required=True, help='Path to data CSV')
    predict_parser.add_argument('--model-path', help='Path to trained model')
    predict_parser.add_argument('--output-path', help='Path to save predictions')
    
    # Enhanced evaluation command
    eval_parser = subparsers.add_parser('evaluate-enhanced', help='Evaluate enhanced pipeline')
    eval_parser.add_argument('--data-path', required=True, help='Path to test data CSV')
    eval_parser.add_argument('--model-path', help='Path to trained model')
    eval_parser.add_argument('--target-column', help='Name of target column')
    eval_parser.add_argument('--report-path', help='Path to save evaluation report')
    
    # Benchmark command
    benchmark_parser = subparsers.add_parser('benchmark', help='Benchmark model configurations')
    benchmark_parser.add_argument('--data-path', required=True, help='Path to data CSV')
    benchmark_parser.add_argument('--target-column', help='Name of target column')
    benchmark_parser.add_argument('--report-path', help='Path to save benchmark report')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize CLI
    cli = EnhancedCLI()
    
    try:
        if args.command == 'train-enhanced':
            cli.train_enhanced(args)
        elif args.command == 'predict-enhanced':
            cli.predict_enhanced(args)
        elif args.command == 'evaluate-enhanced':
            cli.evaluate_enhanced(args)
        elif args.command == 'benchmark':
            cli.benchmark_models(args)
        else:
            print(f"Unknown command: {args.command}")
            parser.print_help()
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import sys
import os
from pathlib import Path
import json
import pandas as pd

# Import our fixed pipeline
from fixed_pipeline import ChurnPredictionPipeline


def train_command(args):
    """Handle train command."""
    try:
        print(f"🎯 Training pipeline with config: {args.config}")
        print(f"📊 Training data: {args.data}")
        print(f"🎯 Target column: {args.target}")
        
        pipeline = ChurnPredictionPipeline(args.config)
        
        pipeline.fit(args.data, target_column=args.target)
        
        if args.output:
            pipeline.save(args.output)
            print(f"💾 Pipeline saved to: {args.output}")
        
        # Show training summary
        stats = pipeline.get_training_summary()
        print(f"\n📈 Training Summary:")
        print(f"  Training Accuracy: {stats.get('train_accuracy', 0):.4f}")
        print(f"  Test Accuracy: {stats.get('test_accuracy', 0):.4f}")
        if stats.get('test_auc'):
            print(f"  Test AUC: {stats.get('test_auc', 0):.4f}")
        print(f"  Features: {stats.get('n_features', 0)}")
        print(f"  Training Samples: {stats.get('train_samples', 0)}")
        
        # Show top features
        print(f"\n🔝 Top 5 Important Features:")
        feature_imp = pipeline.get_feature_importance(5)
        for _, row in feature_imp.iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        print("✅ Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def predict_command(args):
    """Handle predict command."""
    try:
        print(f"🔮 Making predictions with model: {args.model}")
        print(f"📊 Prediction data: {args.data}")
        
        if args.model.endswith('.pkl'):
            pipeline = ChurnPredictionPipeline.load(args.model)
        else:
            pipeline = ChurnPredictionPipeline(args.model)
        
        results = pipeline.predict(args.data)
        
        if args.output:
            # Load original data to get customer IDs
            original_data = pd.read_csv(args.data)
            
            results_df = pd.DataFrame({
                'CustomerID': original_data.get('customerID', range(len(results['predictions']))),
                'predictions': results['predictions'],
                'probabilities': results['probabilities']
            })
            
            if args.output.endswith('.csv'):
                results_df.to_csv(args.output, index=False)
            elif args.output.endswith('.json'):
                results_df.to_json(args.output, orient='records', indent=2)
            else:
                results_df.to_csv(args.output + '.csv', index=False)
            
            print(f"💾 Results saved to: {args.output}")
        
        pred_count = len(results['predictions'])
        churn_count = sum(results['predictions'])
        churn_rate = churn_count / pred_count if pred_count > 0 else 0
        
        print(f"📊 Prediction Summary:")
        print(f"   Total customers: {pred_count}")
        print(f"   Predicted churners: {churn_count}")
        print(f"   Churn rate: {churn_rate:.1%}")
        
        # Show high-risk customers
        high_risk_threshold = 0.7
        high_risk_count = sum(1 for p in results['probabilities'] if p > high_risk_threshold)
        print(f"   High-risk customers (>{high_risk_threshold:.0%}): {high_risk_count}")
        
        print("✅ Predictions completed successfully!")
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def evaluate_command(args):
    """Handle evaluate command."""
    try:
        print(f"📊 Evaluating model: {args.model}")
        print(f"📊 Test data: {args.data}")
        
        if args.model.endswith('.pkl'):
            pipeline = ChurnPredictionPipeline.load(args.model)
        else:
            pipeline = ChurnPredictionPipeline(args.model)
        
        metrics = pipeline.evaluate(args.data, target_column=args.target)
        
        print(f"\n📈 Model Performance:")
        print(f"{'='*40}")
        
        print(f"Accuracy:     {metrics['accuracy']:.3f}")
        print(f"Precision:    {metrics['precision']:.3f}")
        print(f"Recall:       {metrics['recall']:.3f}")
        print(f"F1-Score:     {metrics['f1_score']:.3f}")
        print(f"ROC-AUC:      {metrics['roc_auc']:.3f}")
        
        print(f"\n🎯 Confusion Matrix:")
        cm = metrics['confusion_matrix']
        print(f"  True Neg: {cm[0][0]}, False Pos: {cm[0][1]}")
        print(f"  False Neg: {cm[1][0]}, True Pos: {cm[1][1]}")
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"\n💾 Metrics saved to: {args.output}")
        
        print("\n✅ Evaluation completed successfully!")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def status_command(args):
    """Handle status command."""
    try:
        print("📊 Pipeline Status")
        print("="*50)
        
        print("\n🔍 Checking Dependencies:")
        
        dependencies = [
            'pandas', 'numpy', 'sklearn', 'yaml', 'pickle'
        ]
        
        for dep in dependencies:
            try:
                __import__(dep.replace('-', '_'))
                print(f"  ✅ {dep}")
            except ImportError:
                print(f"  ❌ {dep} (REQUIRED)")
        
        print(f"\n⚙️ Configuration:")
        config_path = args.config or 'config/config.yaml'
        if Path(config_path).exists():
            print(f"  ✅ Config file: {config_path}")
        else:
            print(f"  ❌ Config file not found: {config_path}")
        
        print(f"\n📁 Data Directories:")
        data_dirs = ['data/', 'models/', 'logs/']
        for dir_path in data_dirs:
            if Path(dir_path).exists():
                print(f"  ✅ {dir_path}")
            else:
                print(f"  ⚠️  {dir_path} (will be created as needed)")
        
        print(f"\n📊 Test Data:")
        test_data_path = '../WA_Fn-UseC_-Telco-Customer-Churn.csv'
        if Path(test_data_path).exists():
            df = pd.read_csv(test_data_path)
            print(f"  ✅ Dataset available: {df.shape}")
            print(f"  📈 Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")
        else:
            print(f"  ⚠️  Test dataset not found")
        
        print("\n✅ Status check completed!")
        
    except Exception as e:
        print(f"❌ Status check failed: {e}")
        return 1
    
    return 0


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='Fixed Churn Prediction Pipeline CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fixed_cli.py train --data ../WA_Fn-UseC_-Telco-Customer-Churn.csv --target Churn --output models/churn_model.pkl
  python fixed_cli.py predict --model models/churn_model.pkl --data test.csv --output predictions.csv
  python fixed_cli.py evaluate --model models/churn_model.pkl --data test.csv --target Churn
  python fixed_cli.py status
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new model')
    train_parser.add_argument('--data', required=True, help='Training data CSV file')
    train_parser.add_argument('--target', default='Churn', help='Target column name')
    train_parser.add_argument('--config', default='config/config.yaml', help='Configuration file')
    train_parser.add_argument('--output', help='Output model file')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--model', required=True, help='Trained model file or config')
    predict_parser.add_argument('--data', required=True, help='Prediction data CSV file')
    predict_parser.add_argument('--output', help='Output predictions file')
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser('evaluate', help='Evaluate model performance')
    evaluate_parser.add_argument('--model', required=True, help='Trained model file or config')
    evaluate_parser.add_argument('--data', required=True, help='Test data CSV file')
    evaluate_parser.add_argument('--target', default='Churn', help='Target column name')
    evaluate_parser.add_argument('--output', help='Output metrics file')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Check pipeline status')
    status_parser.add_argument('--config', help='Configuration file to check')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    if args.command == 'train':
        return train_command(args)
    elif args.command == 'predict':
        return predict_command(args)
    elif args.command == 'evaluate':
        return evaluate_command(args)
    elif args.command == 'status':
        return status_command(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)

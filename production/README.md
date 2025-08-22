# Churn Prediction Pipeline

A comprehensive, production-ready machine learning pipeline for customer churn prediction with business optimization and scalable architecture.

## 🎯 Overview

This pipeline transforms raw customer data into actionable churn predictions with business value optimization. Built with modularity, scalability, and production deployment in mind.

### Key Features

- **🔧 Modular Architecture**: Independently configurable components
- **📊 Business-Focused**: ROI optimization and cost-sensitive evaluation
- **⚡ Scalable**: Handles large datasets with memory optimization
- **🤖 Multi-Model Support**: Random Forest, XGBoost, CatBoost
- **📈 Advanced Analytics**: Customer lifetime value and retention cost analysis
- **🔍 Comprehensive CLI**: Command-line interface for all operations
- **🚀 Production Ready**: Batch and real-time inference engines

## 📁 Project Structure

```
production/
├── src/                         # Source code modules
│   ├── data_processing/         # Data preprocessing modules
│   │   ├── __init__.py
│   │   ├── data_ingestion.py    # Data loading and validation
│   │   ├── data_splitter.py     # Train/test/validation splitting
│   │   ├── feature_binning.py   # Feature binning
│   │   ├── feature_encoding.py  # Categorical encoding
│   │   ├── feature_scaling.py   # Feature scaling
│   │   ├── handle_missing_values.py # Missing value handling
│   │   └── outlier_detection.py # Outlier detection and treatment
│   ├── model_development/       # Model development modules
│   │   ├── model_building.py    # Model architecture definition
│   │   ├── model_evaluation.py  # Performance and business metrics
│   │   ├── model_inference.py   # Batch and real-time inference
│   │   └── model_training.py    # Training with optimization
│   ├── pipeline/                # Pipeline orchestration
│   │   └── main_pipeline.py     # Main pipeline orchestrator
│   ├── pipelines/               # Specialized pipelines
│   │   ├── data_pipeline.py     # Data processing pipeline
│   │   ├── main_pipeline.py     # Complete ML pipeline
│   │   ├── streaming_inference_pipeline.py # Real-time inference
│   │   └── training_pipeline.py # Training pipeline
│   └── utils/                   # Utility modules
│       ├── config.py            # Configuration utilities
│       └── helpers.py           # Helper functions
├── config/
│   └── config.yaml              # Comprehensive configuration file
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv # Training dataset
├── models/                      # Trained model storage
├── predictions/                 # Prediction output storage
├── logs/                        # Application logs
├── tests/                       # Comprehensive test suite
│   ├── __init__.py
│   ├── conftest.py             # Test configuration
│   ├── test_data_processing.py # Data processing tests
│   ├── test_integration.py     # Integration tests
│   ├── test_model_development.py # Model development tests
│   └── test_utils.py           # Test utilities
├── fixed_pipeline.py           # Core pipeline implementation
├── fixed_cli.py                # Command-line interface
├── simple_train.py             # Simple training script
├── simple_predict.py           # Simple prediction script
├── pyproject.toml              # Project configuration
└── requirements.txt            # Dependencies
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Activate virtual environment
venv\Scripts\activate

# Navigate to production directory
cd production

# Verify installation
pip install -r requirements.txt
```

### 2. Command Line Interface Usage

The pipeline provides a comprehensive CLI for all operations:

#### Check System Status

```bash
python fixed_cli.py status
```

#### Train a Model

```bash
python fixed_cli.py train \
  --config config/config.yaml \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --target Churn \
  --output models/churn_model.pkl
```

#### Make Predictions

```bash
python fixed_cli.py predict \
  --model models/churn_model.pkl \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --output predictions/results.csv
```

#### Evaluate Model Performance

```bash
python fixed_cli.py evaluate \
  --model models/churn_model.pkl \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --target Churn
```

### 3. Python API Usage

```python
from fixed_pipeline import ChurnPredictionPipeline

# Initialize pipeline with configuration
pipeline = ChurnPredictionPipeline('config/config.yaml')

# Train the model
pipeline.fit('data/WA_Fn-UseC_-Telco-Customer-Churn.csv', target_column='Churn')

# Make predictions
predictions = pipeline.predict('data/new_customers.csv')

# Save trained pipeline
pipeline.save('models/my_churn_model.pkl')

# Load existing pipeline
pipeline = ChurnPredictionPipeline.load('models/my_churn_model.pkl')
```

### 4. Configuration

The `config/config.yaml` file controls all pipeline behavior:

```yaml
# Data Processing Configuration
data_processing:
  random_state: 42
  test_size: 0.2
  missing_values:
    strategy: "auto"
    numerical_strategy: "median"
    categorical_strategy: "mode"

# Model Configuration
models:
  enabled_models:
    - "random_forest"
    - "xgboost"
    - "catboost"
  random_forest:
    n_estimators: 200
    max_depth: 20
    min_samples_split: 5

# Business Metrics
evaluation:
  business_metrics:
    customer_lifetime_value: 1900.8
    retention_campaign_cost: 50
    retention_success_rate: 0.3
```

## 📊 CLI Commands Reference

### Available Commands

| Command    | Description                            | Example                                                          |
| ---------- | -------------------------------------- | ---------------------------------------------------------------- |
| `status`   | Check pipeline status and dependencies | `python fixed_cli.py status`                                     |
| `train`    | Train a new model                      | `python fixed_cli.py train --data data.csv --target Churn`       |
| `predict`  | Make predictions on new data           | `python fixed_cli.py predict --model model.pkl --data test.csv`  |
| `evaluate` | Evaluate model performance             | `python fixed_cli.py evaluate --model model.pkl --data data.csv` |

### Command Arguments

#### Train Command

```bash
python fixed_cli.py train \
  --config config/config.yaml \     # Configuration file (required)
  --data path/to/data.csv \         # Training data (required)
  --target Churn \                  # Target column name (required)
  --output models/model.pkl         # Output model path (optional)
```

#### Predict Command

```bash
python fixed_cli.py predict \
  --model models/model.pkl \        # Trained model (required)
  --data path/to/new_data.csv \     # Data to predict (required)
  --output predictions/results.csv  # Output predictions (optional)
```

#### Evaluate Command

```bash
python fixed_cli.py evaluate \
  --model models/model.pkl \        # Trained model (required)
  --data path/to/test_data.csv \    # Test data (required)
  --target Churn                    # Target column name (required)
```

### Expected Output

#### Training Output

```
🎯 Training pipeline with config: config/config.yaml
📊 Training data: data/train.csv
🎯 Target column: Churn

📈 Training Summary:
  Training Accuracy: 0.9336
  Test Accuracy: 0.7991
  Test AUC: 0.8360
  Features: 19
  Training Samples: 5634

🔝 Top 5 Important Features:
  TotalCharges: 0.1720
  tenure: 0.1638
  MonthlyCharges: 0.1600
  Contract: 0.1018
  OnlineSecurity: 0.0645
```

#### Prediction Output

```
🔮 Making predictions with model: models/churn_model.pkl
📊 Prediction data: data/customers.csv

📊 Prediction Summary:
   Total customers: 7043
   Predicted churners: 1584
   Churn rate: 22.5%
   High-risk customers (>70%): 794
```

#### Evaluation Output

```
📈 Model Performance:
Accuracy:     0.907
Precision:    0.883
Recall:       0.748
F1-Score:     0.810
ROC-AUC:      0.961

🎯 Confusion Matrix:
  True Neg: 4988, False Pos: 186
  False Neg: 471, True Pos: 1398
```

## 📊 Data Requirements

### Required Columns

- **Customer identifiers**: Any unique customer ID (e.g., CustomerID)
- **Target variable**: Binary churn indicator (0/1, Yes/No, True/False)

### Supported Features

The pipeline automatically handles various data types:

- **Numerical**: tenure, MonthlyCharges, TotalCharges
- **Categorical**: gender, Contract, PaymentMethod, InternetService
- **Binary**: SeniorCitizen, Partner, Dependents, PhoneService

### Example Data Format (Telco Dataset)

```csv
CustomerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn
7590-VHVEG,Female,0,Yes,No,1,No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check,29.85,29.85,No
5575-GNVDE,Male,0,No,No,34,Yes,No,DSL,Yes,No,Yes,No,No,No,One year,No,Mailed check,56.95,1889.5,No
```

### Data Preprocessing Features

- **Automatic data type detection**
- **Missing value handling** (configurable strategies)
- **Categorical encoding** (Label encoding, One-hot encoding)
- **Feature scaling** (Standard, MinMax, Robust scaling)
- **Outlier detection and treatment**
- **Feature binning** for continuous variables

## 🎯 Business Metrics and ROI Analysis

The pipeline provides comprehensive business impact analysis:

### Key Business Metrics

- **Customer Lifetime Value (CLV)**: $1,900.8 (configurable)
- **Retention Campaign Cost**: $50 per customer (configurable)
- **Retention Success Rate**: 30% (configurable)
- **Customer Acquisition Cost**: $200 (configurable)

### Business Value Calculation

```
ROI = (Predicted Churners × Success Rate × CLV - Predicted Churners × Campaign Cost) / (Predicted Churners × Campaign Cost)

Example Results:
- Total Revenue at Risk: $3,010,867
- Campaign Investment: $39,700
- Expected Revenue Saved: $452,771
- Net Business Benefit: $413,071
- Campaign ROI: 1,040.5%
```

### Customer Risk Segmentation

| Risk Level      | Probability Range | Action Required                  |
| --------------- | ----------------- | -------------------------------- |
| 🔴 **CRITICAL** | ≥90%              | Immediate executive intervention |
| 🟠 **HIGH**     | 70-89%            | Account manager outreach         |
| 🟡 **MEDIUM**   | 40-69%            | Proactive customer success       |
| 🟢 **LOW**      | <40%              | Standard monitoring              |

## 🔧 Core Pipeline Components

### 1. ChurnPredictionPipeline Class

The main pipeline class that orchestrates all operations:

```python
from fixed_pipeline import ChurnPredictionPipeline

# Initialize with configuration
pipeline = ChurnPredictionPipeline('config/config.yaml')

# Core methods
pipeline.fit(data_path, target_column='Churn')           # Train model
predictions = pipeline.predict(data_path)                # Make predictions
metrics = pipeline.evaluate(data_path, target_column)    # Evaluate performance
pipeline.save(model_path)                               # Save trained model
pipeline = ChurnPredictionPipeline.load(model_path)     # Load saved model
```

### 2. Data Processing Pipeline

Automatic data preprocessing with configurable options:

- **Data Validation**: Schema validation and data quality checks
- **Missing Value Handling**: Multiple imputation strategies
- **Feature Encoding**: Automatic categorical variable encoding
- **Feature Scaling**: Standardization and normalization
- **Outlier Detection**: Statistical and ML-based methods

### 3. Model Training and Selection

Supports multiple algorithms with hyperparameter optimization:

```python
# Available models (configurable in config.yaml)
enabled_models = [
    "random_forest",    # Primary model with excellent performance
    "xgboost",         # Gradient boosting with high accuracy
    "catboost"         # Categorical boosting with built-in encoding
]
```

### 4. Business Optimization

Cost-sensitive learning and business impact analysis:

- **Threshold Optimization**: Maximize business value vs. accuracy
- **Cost Matrix Integration**: Custom loss functions
- **ROI Calculation**: Return on investment analysis
- **Customer Segmentation**: Risk-based prioritization

## 🧪 Testing and Quality Assurance

### Run All Tests

```bash
# Navigate to production directory
cd production

# Run comprehensive test suite
python -m pytest tests/ -v

# Run specific test modules
python -m pytest tests/test_data_processing.py -v
python -m pytest tests/test_model_development.py -v
python -m pytest tests/test_integration.py -v
```

### Test Coverage

The test suite covers:

- **Data Processing**: Input validation, transformation logic
- **Model Development**: Training, prediction, evaluation
- **Integration**: End-to-end pipeline workflows
- **Utilities**: Helper functions and configuration management

### Code Quality Checks

```bash
# Check dependencies and system status
python fixed_cli.py status

# Validate configuration
python -c "
import yaml
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
print('✅ Configuration is valid')
"
```

## 📈 Performance Optimization

### Pipeline Performance

Current benchmarks on Telco dataset (7,043 customers):

- **Training Time**: ~30 seconds
- **Prediction Time**: ~5 seconds
- **Model Size**: ~20 MB
- **Memory Usage**: ~500 MB peak

### Optimization Features

- **Efficient Data Types**: Categorical encoding optimization
- **Vectorized Operations**: NumPy and pandas optimizations
- **Memory Management**: Automatic garbage collection
- **Configurable Parameters**: Adjustable for performance vs. accuracy

### Scalability Considerations

```yaml
# Performance tuning in config.yaml
performance:
  memory_optimization:
    enabled: true
    chunk_processing: true
  parallel_processing:
    enabled: true
    max_workers: 4
```

## 🔄 Model Management and Deployment

### Model Persistence

Models are automatically saved with comprehensive metadata:

```python
# Save trained model
pipeline.save('models/churn_model_v1.pkl')

# Load existing model
pipeline = ChurnPredictionPipeline.load('models/churn_model_v1.pkl')

# Model includes:
# - Trained classifier
# - Feature encoders and scalers
# - Training statistics
# - Configuration parameters
```

### Model Versioning

```bash
# Models are saved with timestamps and metadata
models/
├── churn_model.pkl              # Latest trained model
├── churn_model_2025-08-22.pkl   # Date-versioned backup
└── model_metadata.json          # Training metadata
```

### Production Deployment Options

#### 1. Batch Processing

```bash
# Daily batch predictions
python fixed_cli.py predict \
  --model models/churn_model.pkl \
  --data data/daily_customers.csv \
  --output predictions/daily_predictions.csv
```

#### 2. API Integration

```python
# Load model once for multiple predictions
pipeline = ChurnPredictionPipeline.load('models/churn_model.pkl')

# Fast single customer prediction
def predict_customer_churn(customer_data):
    prediction = pipeline.predict_single(customer_data)
    return {
        'customer_id': customer_data['CustomerID'],
        'churn_probability': prediction['probability'],
        'risk_level': 'HIGH' if prediction['probability'] > 0.7 else 'LOW'
    }
```

#### 3. Scheduled Processing

```bash
# Windows Task Scheduler or Cron job
# Run daily at 2 AM
python fixed_cli.py predict \
  --model models/churn_model.pkl \
  --data data/current_customers.csv \
  --output predictions/$(date +%Y%m%d)_predictions.csv
```

## 📊 Output and Results

### Prediction Output Format

The pipeline generates CSV files with the following structure:

```csv
CustomerID,predictions,probabilities
7590-VHVEG,0,0.4153
5575-GNVDE,0,0.0200
3668-QPYBK,1,0.6853
```

Where:

- **CustomerID**: Original customer identifier
- **predictions**: Binary prediction (0=No Churn, 1=Churn)
- **probabilities**: Churn probability (0.0 to 1.0)

### Business Intelligence Reports

The CLI automatically generates business summaries:

```
📊 Prediction Summary:
   Total customers: 7,043
   Predicted churners: 1,584 (22.5%)
   High-risk customers (>70%): 794

💰 Business Impact:
   Revenue at Risk: $3,010,867
   Recommended Investment: $39,700
   Expected ROI: 1,040.5%
```

## 🔧 Configuration Reference

### Core Configuration Options

| Section             | Parameter                 | Options             | Description                |
| ------------------- | ------------------------- | ------------------- | -------------------------- |
| **data_processing** | `test_size`               | 0.1-0.4             | Train/test split ratio     |
|                     | `random_state`            | integer             | Reproducibility seed       |
|                     | `stratify`                | true/false          | Stratified sampling        |
| **missing_values**  | `strategy`                | auto, drop, impute  | Missing value handling     |
|                     | `numerical_strategy`      | mean, median, mode  | Numeric imputation         |
|                     | `categorical_strategy`    | mode, constant      | Categorical imputation     |
| **encoding**        | `categorical_strategy`    | auto, onehot, label | Encoding method            |
|                     | `max_categories`          | integer             | One-hot encoding limit     |
| **models**          | `enabled_models`          | list                | Active model types         |
| **random_forest**   | `n_estimators`            | 50-500              | Number of trees            |
|                     | `max_depth`               | 5-50                | Tree depth limit           |
| **evaluation**      | `customer_lifetime_value` | float               | CLV in currency            |
|                     | `retention_campaign_cost` | float               | Campaign cost per customer |

### Sample Configuration

```yaml
# Minimal configuration for quick start
data_processing:
  test_size: 0.2
  random_state: 42

models:
  enabled_models: ["random_forest"]
  random_forest:
    n_estimators: 100
    max_depth: 10

evaluation:
  business_metrics:
    customer_lifetime_value: 1900.8
    retention_campaign_cost: 50
    retention_success_rate: 0.3
```

## 📝 Complete Usage Examples

### Example 1: Quick Training and Prediction

```bash
# 1. Check system status
python fixed_cli.py status

# 2. Train model
python fixed_cli.py train \
  --config config/config.yaml \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --target Churn \
  --output models/my_model.pkl

# 3. Make predictions
python fixed_cli.py predict \
  --model models/my_model.pkl \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --output predictions/results.csv

# 4. Evaluate performance
python fixed_cli.py evaluate \
  --model models/my_model.pkl \
  --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --target Churn
```

### Example 2: Python API Integration

```python
from fixed_pipeline import ChurnPredictionPipeline
import pandas as pd

# Load and configure pipeline
config_path = 'config/config.yaml'
pipeline = ChurnPredictionPipeline(config_path)

# Train with business optimization
data_path = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'
pipeline.fit(data_path, target_column='Churn')

# Get training summary
stats = pipeline.get_training_summary()
print(f"Training Accuracy: {stats['train_accuracy']:.3f}")
print(f"Test AUC: {stats['test_auc']:.3f}")

# Feature importance analysis
importance = pipeline.get_feature_importance(top_n=10)
print("\nTop Features:")
print(importance)

# Make predictions on new data
predictions_df = pipeline.predict(data_path)

# Business impact analysis
high_risk_customers = predictions_df[predictions_df['probabilities'] >= 0.7]
print(f"\nHigh-risk customers: {len(high_risk_customers)}")

# Save for production use
pipeline.save('models/production_model.pkl')
```

### Example 3: Custom Configuration

```python
# Create custom configuration for specific business scenario
custom_config = {
    'data_processing': {
        'test_size': 0.25,
        'missing_values': {
            'strategy': 'impute',
            'numerical_strategy': 'median'
        }
    },
    'models': {
        'enabled_models': ['xgboost'],
        'xgboost': {
            'n_estimators': 200,
            'learning_rate': 0.1,
            'max_depth': 6
        }
    },
    'evaluation': {
        'business_metrics': {
            'customer_lifetime_value': 2500.0,
            'retention_campaign_cost': 75.0,
            'retention_success_rate': 0.35
        }
    }
}

# Use custom configuration
pipeline = ChurnPredictionPipeline(custom_config)
pipeline.fit('data/my_data.csv', target_column='Churn')
```

## 🤝 Contributing and Development

### Development Setup

```bash
# 1. Activate virtual environment
venv\Scripts\activate

# 2. Install development dependencies
pip install -r requirements.txt

# 3. Run tests to verify setup
python -m pytest tests/ -v

# 4. Check code quality
python fixed_cli.py status
```

### Code Structure Guidelines

- **Modular Design**: Each component has a single responsibility
- **Configuration-Driven**: All parameters controlled via YAML
- **Error Handling**: Comprehensive logging and error messages
- **Documentation**: Inline comments and docstrings

### Adding New Features

1. **Data Processing**: Add modules to `src/data_processing/`
2. **Models**: Extend model options in `src/model_development/`
3. **CLI Commands**: Modify `fixed_cli.py`
4. **Configuration**: Update `config/config.yaml` schema

## 📚 Dependencies and Requirements

### Core Dependencies

```
pandas>=1.5.0          # Data manipulation and analysis
numpy>=1.21.0           # Numerical computing
scikit-learn>=1.1.0     # Machine learning algorithms
PyYAML>=6.0             # Configuration file parsing
pickle                  # Model serialization (built-in)
```

### Optional Dependencies (Auto-installed)

```
xgboost>=1.6.0          # XGBoost models
catboost>=1.0.0         # CatBoost models
imbalanced-learn>=0.9.0 # SMOTE and imbalanced learning
```

### System Requirements

- **Python**: 3.8 or higher
- **Memory**: 1GB+ for typical datasets
- **Storage**: 100MB+ for models and cache
- **OS**: Windows, Linux, macOS

## 🔍 Troubleshooting

### Common Issues and Solutions

#### 1. Import Errors

```bash
# Problem: ModuleNotFoundError
# Solution: Install missing dependencies
pip install -r requirements.txt

# For optional models
pip install xgboost catboost
```

#### 2. Memory Issues

```bash
# Problem: MemoryError during training
# Solution: Reduce dataset size or model complexity
# Edit config.yaml:
models:
  random_forest:
    n_estimators: 50  # Reduce from 200
    max_depth: 10     # Reduce from 20
```

#### 3. Data Format Issues

```bash
# Problem: "Target column not found"
# Solution: Verify column names match exactly
python -c "
import pandas as pd
df = pd.read_csv('your_data.csv')
print('Columns:', df.columns.tolist())
print('Target should be one of:', df.columns.tolist())
"
```

#### 4. Configuration Errors

```bash
# Problem: YAML parsing error
# Solution: Validate configuration
python -c "
import yaml
try:
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    print('✅ Configuration is valid')
except Exception as e:
    print(f'❌ Configuration error: {e}')
"
```

### Performance Issues

| Issue             | Symptoms                     | Solution                           |
| ----------------- | ---------------------------- | ---------------------------------- |
| Slow training     | >5 minutes on small datasets | Reduce `n_estimators` in config    |
| High memory usage | System slowing down          | Reduce `max_depth` or dataset size |
| Prediction errors | Inconsistent results         | Check data preprocessing pipeline  |

### Error Code Reference

| Error Code          | Description                 | Action                   |
| ------------------- | --------------------------- | ------------------------ |
| `FileNotFoundError` | Data or config file missing | Check file paths         |
| `KeyError`          | Column not found in data    | Verify column names      |
| `ValueError`        | Invalid data types          | Check data preprocessing |
| `MemoryError`       | Insufficient RAM            | Reduce model complexity  |

## 📊 Performance Benchmarks

### Typical Performance (Telco Dataset - 7,043 customers)

| Operation          | Time          | Memory | Notes                      |
| ------------------ | ------------- | ------ | -------------------------- |
| **Data Loading**   | <1 second     | 50 MB  | CSV parsing and validation |
| **Preprocessing**  | 2-3 seconds   | 100 MB | Encoding and scaling       |
| **Model Training** | 15-30 seconds | 200 MB | Random Forest (200 trees)  |
| **Prediction**     | 1-2 seconds   | 150 MB | Batch prediction           |
| **Model Saving**   | 1-2 seconds   | 20 MB  | Pickle serialization       |

### Scalability Guidelines

| Dataset Size       | Expected Time | Memory Required | Recommendations                 |
| ------------------ | ------------- | --------------- | ------------------------------- |
| **1K customers**   | <30 seconds   | 200 MB          | Default settings                |
| **10K customers**  | 1-2 minutes   | 500 MB          | Default settings                |
| **100K customers** | 5-10 minutes  | 2 GB            | Reduce model complexity         |
| **1M+ customers**  | 30+ minutes   | 8+ GB           | Consider distributed processing |

---

## 📄 License and Credits

This project is designed for educational and commercial use. Built with production-grade machine learning practices for customer churn prediction.

### Technology Stack

- **Core ML**: scikit-learn, XGBoost, CatBoost
- **Data Processing**: pandas, NumPy
- **Configuration**: PyYAML
- **Testing**: pytest
- **Deployment**: CLI interface, Python API

---

**🎯 Built for scalable, business-focused churn prediction with measurable ROI**

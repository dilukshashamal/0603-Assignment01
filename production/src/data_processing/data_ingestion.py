import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
import yaml
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass

class DataSourceNotFoundError(Exception):
    """Custom exception for missing data sources."""
    pass

class DataIngestionStrategy:
    """Base class for data ingestion strategies."""
    
    def __init__(self, strategy=None):
        """Initialize with optional strategy for backward compatibility."""
        self.strategy = strategy
        if hasattr(strategy, 'load_data'):
            self._delegate = strategy
        else:
            self._delegate = None
    
    def load_data(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from source."""
        if self._delegate:
            return self._delegate.load_data(source, **kwargs)
        # Default implementation for CSV
        return CSVDataIngestion().load_data(source, **kwargs)
    
    def validate_schema(self, data: pd.DataFrame, expected_schema: Dict[str, Any]) -> bool:
        """Validate data schema."""
        if self._delegate:
            return self._delegate.validate_schema(data, expected_schema)
        # Default validation (always True)
        return True
    
    def ingest(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Alias for load_data method for backward compatibility."""
        return self.load_data(source, **kwargs)

class CSVDataIngestion(DataIngestionStrategy):
    """CSV data ingestion strategy."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.encoding = self.config.get('encoding', 'utf-8')
        self.separator = self.config.get('separator', ',')
        
    def load_data(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from CSV file."""
        try:
            source_path = Path(source)
            if not source_path.exists():
                raise DataSourceNotFoundError(f"CSV file not found: {source}")
            
            logger.info(f"Loading CSV data from: {source}")
            
            # Load with specified parameters
            data = pd.read_csv(
                source_path,
                encoding=self.encoding,
                sep=self.separator,
                **kwargs
            )
            
            logger.info(f"Successfully loaded {len(data)} rows and {len(data.columns)} columns")
            return data
            
        except Exception as e:
            logger.error(f"Error loading CSV data: {str(e)}")
            raise DataValidationError(f"Failed to load CSV: {str(e)}")
    
    def validate_schema(self, data: pd.DataFrame, expected_schema: Dict[str, Any]) -> bool:
        """Validate CSV data schema."""
        try:
            # Check required columns
            required_columns = expected_schema.get('required_columns', [])
            missing_columns = set(required_columns) - set(data.columns)
            
            if missing_columns:
                raise DataValidationError(f"Missing required columns: {missing_columns}")
            
            # Check data types
            expected_dtypes = expected_schema.get('dtypes', {})
            for col, expected_dtype in expected_dtypes.items():
                if col in data.columns:
                    actual_dtype = str(data[col].dtype)
                    if expected_dtype not in actual_dtype:
                        logger.warning(f"Column {col} has dtype {actual_dtype}, expected {expected_dtype}")
            
            return True
            
        except Exception as e:
            logger.error(f"Schema validation failed: {str(e)}")
            raise DataValidationError(f"Schema validation error: {str(e)}")
    
    def ingest(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Alias for load_data method for backward compatibility."""
        return self.load_data(source, **kwargs)

class DatabaseDataIngestion(DataIngestionStrategy):
    """Database data ingestion strategy (placeholder for future implementation)."""
    
    def load_data(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from database."""
        raise NotImplementedError("Database ingestion not yet implemented")
    
    def validate_schema(self, data: pd.DataFrame, expected_schema: Dict[str, Any]) -> bool:
        """Validate database data schema."""
        raise NotImplementedError("Database schema validation not yet implemented")
    
    def ingest(self, source: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Alias for load_data method for backward compatibility."""
        return self.load_data(source, **kwargs)

class DataQualityProfiler:
    """Data quality profiling and assessment."""
    
    def __init__(self):
        self.profile_results = {}
    
    def generate_profile(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive data quality profile."""
        try:
            profile = {
                'basic_info': self._get_basic_info(data),
                'missing_values': self._analyze_missing_values(data),
                'data_types': self._analyze_data_types(data),
                'statistical_summary': self._get_statistical_summary(data),
                'unique_values': self._analyze_unique_values(data),
                'timestamp': datetime.now().isoformat()
            }
            
            self.profile_results = profile
            logger.info("Data quality profile generated successfully")
            return profile
            
        except Exception as e:
            logger.error(f"Error generating data profile: {str(e)}")
            raise DataValidationError(f"Profiling failed: {str(e)}")
    
    def _get_basic_info(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get basic dataset information."""
        return {
            'rows': len(data),
            'columns': len(data.columns),
            'memory_usage_mb': data.memory_usage(deep=True).sum() / (1024 * 1024),
            'column_names': list(data.columns)
        }
    
    def _analyze_missing_values(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing values in the dataset."""
        missing_counts = data.isnull().sum()
        missing_percentages = (missing_counts / len(data)) * 100
        
        return {
            'total_missing': int(missing_counts.sum()),
            'columns_with_missing': missing_counts[missing_counts > 0].to_dict(),
            'missing_percentages': missing_percentages[missing_percentages > 0].to_dict()
        }
    
    def _analyze_data_types(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data types in the dataset."""
        dtype_counts = data.dtypes.value_counts().to_dict()
        return {
            'dtype_distribution': {str(k): v for k, v in dtype_counts.items()},
            'column_dtypes': {col: str(dtype) for col, dtype in data.dtypes.items()}
        }
    
    def _get_statistical_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get statistical summary for numerical columns."""
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            return data[numerical_cols].describe().to_dict()
        return {}
    
    def _analyze_unique_values(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze unique values in each column."""
        unique_analysis = {}
        for col in data.columns:
            unique_count = data[col].nunique()
            total_count = len(data[col])
            unique_analysis[col] = {
                'unique_count': unique_count,
                'unique_percentage': (unique_count / total_count) * 100 if total_count > 0 else 0
            }
        return unique_analysis

class DataIngestionPipeline:
    """Main data ingestion pipeline with validation and profiling."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config = self._load_config(config_path)
        self.ingestion_strategy = self._initialize_strategy()
        self.profiler = DataQualityProfiler()
        self.validation_results = {}
        
    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config.get('data_processing', {}).get('ingestion', {})
        except Exception as e:
            logger.warning(f"Could not load config: {str(e)}. Using defaults.")
            return {}
    
    def _initialize_strategy(self) -> DataIngestionStrategy:
        """Initialize the appropriate data ingestion strategy."""
        strategy_type = self.config.get('strategy', 'csv')
        
        if strategy_type == 'csv':
            return CSVDataIngestion(self.config.get('csv', {}))
        elif strategy_type == 'database':
            return DatabaseDataIngestion()
        else:
            logger.warning(f"Unknown strategy {strategy_type}, defaulting to CSV")
            return CSVDataIngestion()
    
    def ingest_data(
        self, 
        source: Union[str, Path], 
        validate_schema: bool = True,
        generate_profile: bool = True,
        expected_schema: Optional[Dict[str, Any]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        try:
            logger.info(f"Starting data ingestion from: {source}")
            
            # Load data
            data = self.ingestion_strategy.load_data(source)
            
            # Initialize metadata
            metadata = {
                'source': str(source),
                'ingestion_timestamp': datetime.now().isoformat(),
                'strategy': type(self.ingestion_strategy).__name__,
                'validation_passed': False,
                'profile': {}
            }
            
            # Schema validation
            if validate_schema and expected_schema:
                try:
                    validation_passed = self.ingestion_strategy.validate_schema(data, expected_schema)
                    metadata['validation_passed'] = validation_passed
                    logger.info("Schema validation passed")
                except DataValidationError as e:
                    logger.error(f"Schema validation failed: {str(e)}")
                    metadata['validation_error'] = str(e)
                    if self.config.get('strict_validation', False):
                        raise
            
            # Data profiling
            if generate_profile:
                try:
                    profile = self.profiler.generate_profile(data)
                    metadata['profile'] = profile
                    logger.info("Data profiling completed")
                except Exception as e:
                    logger.error(f"Data profiling failed: {str(e)}")
                    metadata['profile_error'] = str(e)
            
            # Data quality checks
            quality_issues = self._check_data_quality(data)
            metadata['quality_issues'] = quality_issues
            
            logger.info(f"Data ingestion completed successfully. Shape: {data.shape}")
            return data, metadata
            
        except Exception as e:
            logger.error(f"Data ingestion failed: {str(e)}")
            raise DataValidationError(f"Ingestion failed: {str(e)}")
    
    def _check_data_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform basic data quality checks."""
        issues = {
            'empty_dataset': len(data) == 0,
            'duplicate_rows': data.duplicated().sum(),
            'columns_with_all_nulls': [],
            'potential_issues': []
        }
        
        # Check for columns with all null values
        for col in data.columns:
            if data[col].isnull().all():
                issues['columns_with_all_nulls'].append(col)
        
        # Check for potential data issues
        if issues['duplicate_rows'] > 0:
            issues['potential_issues'].append(f"Found {issues['duplicate_rows']} duplicate rows")
        
        if len(issues['columns_with_all_nulls']) > 0:
            issues['potential_issues'].append(f"Columns with all nulls: {issues['columns_with_all_nulls']}")
        
        return issues
    
    def save_metadata(self, metadata: Dict[str, Any], output_path: Union[str, Path]) -> None:
        """Save ingestion metadata to file."""
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                yaml.dump(metadata, f, default_flow_style=False)
            
            logger.info(f"Metadata saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save metadata: {str(e)}")

# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    sample_schema = {
        'required_columns': ['customerID', 'Churn'],
        'dtypes': {
            'customerID': 'object',
            'Churn': 'object'
        }
    }
    
    # Initialize pipeline
    pipeline = DataIngestionPipeline()
    
    # Example data ingestion
    try:
        data_path = Path(__file__).parent.parent.parent.parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if data_path.exists():
            data, metadata = pipeline.ingest_data(
                source=data_path,
                validate_schema=True,
                generate_profile=True,
                expected_schema=sample_schema
            )
            print(f"Loaded data shape: {data.shape}")
            print(f"Validation passed: {metadata.get('validation_passed', False)}")
        else:
            print(f"Sample data file not found at: {data_path}")
            
    except Exception as e:
        print(f"Error in example usage: {str(e)}")


# Aliases for backward compatibility with tests
CSVIngestionStrategy = CSVDataIngestion
JSONIngestionStrategy = DatabaseDataIngestion  # Placeholder until proper JSON implementation

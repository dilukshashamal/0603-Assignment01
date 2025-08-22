import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json

# Import modules under test
from src.data_processing.data_ingestion import (
    DataIngestionStrategy, CSVIngestionStrategy, JSONIngestionStrategy
)
from src.data_processing.handle_missing_values import (
    MissingValueHandler, DropMissingStrategy, ImputeMissingStrategy
)
from src.data_processing.feature_encoding import (
    FeatureEncoder, OneHotEncodingStrategy, LabelEncodingStrategy
)
from src.data_processing.feature_scaling import (
    FeatureScaler, StandardScalingStrategy, MinMaxScalingStrategy
)
from src.data_processing.feature_binning import (
    FeatureBinner, QuantileBinningStrategy, UniformBinningStrategy
)
from src.data_processing.outlier_detection import (
    OutlierDetector, IQROutlierStrategy, ZScoreOutlierStrategy
)
from src.data_processing.data_splitter import (
    DataSplitter, StratifiedSplitStrategy, RandomSplitStrategy
)


class TestDataIngestion:
    """Test cases for data ingestion functionality."""
    
    def test_csv_ingestion_strategy_success(self, sample_csv_file):
        """Test successful CSV file ingestion."""
        strategy = CSVIngestionStrategy()
        result = strategy.ingest(str(sample_csv_file))
        
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert 'target' in result.columns
    
    def test_csv_ingestion_strategy_file_not_found(self):
        """Test CSV ingestion with non-existent file."""
        strategy = CSVIngestionStrategy()
        
        with pytest.raises(FileNotFoundError):
            strategy.ingest("non_existent_file.csv")
    
    def test_json_ingestion_strategy(self, test_data_dir, sample_dataframe):
        """Test JSON file ingestion."""
        json_file = test_data_dir / "test_data.json"
        sample_dataframe.to_json(json_file, orient='records')
        
        strategy = JSONIngestionStrategy()
        result = strategy.ingest(str(json_file))
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_dataframe)
    
    def test_data_ingestion_strategy_with_csv(self, sample_csv_file):
        """Test DataIngestionStrategy with CSV strategy."""
        csv_strategy = CSVIngestionStrategy()
        ingestion = DataIngestionStrategy(strategy=csv_strategy)
        
        result = ingestion.ingest(str(sample_csv_file))
        
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
    
    @pytest.mark.parametrize("file_extension,expected_strategy", [
        (".csv", CSVIngestionStrategy),
        (".json", JSONIngestionStrategy),
    ])
    def test_auto_strategy_selection(self, file_extension, expected_strategy):
        """Test automatic strategy selection based on file extension."""
        # This would be implemented in a factory method
        pass


class TestMissingValueHandling:
    """Test cases for missing value handling."""
    
    def test_drop_missing_strategy(self, sample_missing_data):
        """Test dropping rows with missing values."""
        strategy = DropMissingStrategy()
        result = strategy.handle_missing_values(sample_missing_data)
        
        assert isinstance(result, pd.DataFrame)
        assert not result.isnull().any().any()
        assert len(result) < len(sample_missing_data)
    
    def test_impute_missing_strategy_mean(self, sample_missing_data):
        """Test imputing missing values with mean."""
        strategy = ImputeMissingStrategy(strategy='mean')
        result = strategy.handle_missing_values(sample_missing_data)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_missing_data)
        # Numeric columns should have no missing values
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        assert not result[numeric_cols].isnull().any().any()
    
    def test_impute_missing_strategy_mode(self, sample_missing_data):
        """Test imputing missing values with mode."""
        strategy = ImputeMissingStrategy(strategy='mode')
        result = strategy.handle_missing_values(sample_missing_data)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_missing_data)
    
    def test_missing_value_handler_with_drop_strategy(self, sample_missing_data):
        """Test MissingValueHandler with drop strategy."""
        handler = MissingValueHandler(strategy=DropMissingStrategy())
        result = handler.handle_missing_values(sample_missing_data)
        
        assert not result.isnull().any().any()
    
    def test_missing_value_detection(self, sample_missing_data):
        """Test missing value detection and reporting."""
        handler = MissingValueHandler(strategy=DropMissingStrategy())
        
        # Should detect missing values
        assert sample_missing_data.isnull().sum().sum() > 0
        
        result = handler.handle_missing_values(sample_missing_data)
        assert result.isnull().sum().sum() == 0


class TestFeatureEncoding:
    """Test cases for feature encoding."""
    
    def test_one_hot_encoding_strategy(self, sample_categorical_data):
        """Test one-hot encoding of categorical features."""
        strategy = OneHotEncodingStrategy()
        categorical_cols = ['category_1', 'category_2']
        result = strategy.encode_features(sample_categorical_data, categorical_cols)
        
        assert isinstance(result, pd.DataFrame)
        # Should have more columns due to encoding
        assert len(result.columns) > len(sample_categorical_data.columns)
        # Original categorical columns should be removed
        assert not any(col in result.columns for col in categorical_cols)
    
    def test_label_encoding_strategy(self, sample_categorical_data):
        """Test label encoding of categorical features."""
        strategy = LabelEncodingStrategy()
        categorical_cols = ['category_1', 'category_2']
        result = strategy.encode_features(sample_categorical_data, categorical_cols)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == len(sample_categorical_data.columns)
        # Encoded columns should be numeric
        for col in categorical_cols:
            assert pd.api.types.is_numeric_dtype(result[col])
    
    def test_feature_encoder_with_one_hot(self, sample_categorical_data):
        """Test FeatureEncoder with one-hot encoding strategy."""
        encoder = FeatureEncoder(strategy=OneHotEncodingStrategy())
        result = encoder.encode_features(sample_categorical_data)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_categorical_data)
    
    def test_encoding_empty_dataframe(self):
        """Test encoding with empty DataFrame."""
        encoder = FeatureEncoder(strategy=OneHotEncodingStrategy())
        empty_df = pd.DataFrame()
        
        with pytest.raises(ValueError):
            encoder.encode_features(empty_df)


class TestFeatureScaling:
    """Test cases for feature scaling."""
    
    def test_standard_scaling_strategy(self, sample_dataframe):
        """Test standard scaling of numerical features."""
        strategy = StandardScalingStrategy()
        numeric_data = sample_dataframe.select_dtypes(include=[np.number])
        result = strategy.scale_features(numeric_data)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(numeric_data)
        # Check if data is approximately standardized (mean ~0, std ~1)
        assert abs(result.mean().mean()) < 0.1
        assert abs(result.std().mean() - 1.0) < 0.1
    
    def test_minmax_scaling_strategy(self, sample_dataframe):
        """Test min-max scaling of numerical features."""
        strategy = MinMaxScalingStrategy()
        numeric_data = sample_dataframe.select_dtypes(include=[np.number])
        result = strategy.scale_features(numeric_data)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(numeric_data)
        # Values should be between 0 and 1
        assert result.min().min() >= 0
        assert result.max().max() <= 1
    
    def test_feature_scaler_with_standard_scaling(self, sample_dataframe):
        """Test FeatureScaler with standard scaling strategy."""
        scaler = FeatureScaler(strategy=StandardScalingStrategy())
        numeric_data = sample_dataframe.select_dtypes(include=[np.number])
        result = scaler.scale_features(numeric_data)
        
        assert isinstance(result, pd.DataFrame)
        assert result.shape == numeric_data.shape
    
    def test_scaling_single_column(self, sample_dataframe):
        """Test scaling a single column."""
        scaler = FeatureScaler(strategy=StandardScalingStrategy())
        single_col = sample_dataframe[['feature_1']]
        result = scaler.scale_features(single_col)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 1


class TestFeatureBinning:
    """Test cases for feature binning."""
    
    def test_quantile_binning_strategy(self, sample_dataframe):
        """Test quantile-based binning."""
        strategy = QuantileBinningStrategy(n_bins=4)
        feature_data = sample_dataframe['feature_1']
        result = strategy.bin_feature(feature_data)
        
        assert isinstance(result, pd.Series)
        assert len(result) == len(feature_data)
        # Should have 4 unique bins (0, 1, 2, 3)
        assert len(result.unique()) <= 4
    
    def test_uniform_binning_strategy(self, sample_dataframe):
        """Test uniform binning."""
        strategy = UniformBinningStrategy(n_bins=5)
        feature_data = sample_dataframe['feature_2']
        result = strategy.bin_feature(feature_data)
        
        assert isinstance(result, pd.Series)
        assert len(result) == len(feature_data)
        assert len(result.unique()) <= 5
    
    def test_feature_binner_with_quantile_strategy(self, sample_dataframe):
        """Test FeatureBinner with quantile strategy."""
        binner = FeatureBinner(strategy=QuantileBinningStrategy(n_bins=3))
        feature_data = sample_dataframe['feature_1']
        result = binner.bin_feature(feature_data)
        
        assert isinstance(result, pd.Series)
        assert len(result.unique()) <= 3
    
    def test_binning_constant_values(self):
        """Test binning with constant values."""
        binner = FeatureBinner(strategy=QuantileBinningStrategy(n_bins=3))
        constant_data = pd.Series([5] * 10)
        result = binner.bin_feature(constant_data)
        
        assert isinstance(result, pd.Series)
        assert len(result.unique()) == 1  # All values should be in same bin


class TestOutlierDetection:
    """Test cases for outlier detection."""
    
    def test_iqr_outlier_strategy(self, sample_outlier_data):
        """Test IQR-based outlier detection."""
        strategy = IQROutlierStrategy()
        outliers = strategy.detect_outliers(sample_outlier_data)
        
        assert isinstance(outliers, np.ndarray)
        assert len(outliers) > 0  # Should detect some outliers
        assert all(isinstance(idx, (int, np.integer)) for idx in outliers)
    
    def test_zscore_outlier_strategy(self, sample_outlier_data):
        """Test Z-score based outlier detection."""
        strategy = ZScoreOutlierStrategy(threshold=2.0)
        outliers = strategy.detect_outliers(sample_outlier_data)
        
        assert isinstance(outliers, np.ndarray)
        # All outlier indices should be valid
        assert all(0 <= idx < len(sample_outlier_data) for idx in outliers)
    
    def test_outlier_detector_with_iqr(self, sample_outlier_data):
        """Test OutlierDetector with IQR strategy."""
        detector = OutlierDetector(strategy=IQROutlierStrategy())
        outliers = detector.detect_outliers(sample_outlier_data)
        
        assert isinstance(outliers, np.ndarray)
    
    def test_outlier_removal(self, sample_outlier_data):
        """Test outlier removal functionality."""
        detector = OutlierDetector(strategy=IQROutlierStrategy())
        outliers = detector.detect_outliers(sample_outlier_data)
        
        # Remove outliers
        clean_data = sample_outlier_data.drop(outliers)
        
        assert len(clean_data) < len(sample_outlier_data)
        assert len(clean_data) == len(sample_outlier_data) - len(outliers)
    
    def test_no_outliers_detected(self, sample_dataframe):
        """Test case where no outliers are detected."""
        # Use very high threshold
        detector = OutlierDetector(strategy=ZScoreOutlierStrategy(threshold=10.0))
        outliers = detector.detect_outliers(sample_dataframe)
        
        assert len(outliers) == 0


class TestDataSplitter:
    """Test cases for data splitting."""
    
    def test_stratified_split_strategy(self, sample_dataframe):
        """Test stratified data splitting."""
        strategy = StratifiedSplitStrategy()
        splits = strategy.split_data(
            sample_dataframe, 
            target_column='target',
            test_size=0.2,
            val_size=0.2
        )
        
        assert isinstance(splits, dict)
        assert 'train' in splits
        assert 'val' in splits
        assert 'test' in splits
        
        # Check proportions
        total_size = len(sample_dataframe)
        assert abs(len(splits['test']) - total_size * 0.2) <= 1
        assert abs(len(splits['val']) - total_size * 0.2) <= 1
        
        # Check stratification (target distribution should be similar)
        original_dist = sample_dataframe['target'].value_counts(normalize=True)
        for split_name, split_data in splits.items():
            split_dist = split_data['target'].value_counts(normalize=True)
            for class_val in original_dist.index:
                if class_val in split_dist.index:
                    assert abs(original_dist[class_val] - split_dist[class_val]) < 0.2
    
    def test_random_split_strategy(self, sample_dataframe):
        """Test random data splitting."""
        strategy = RandomSplitStrategy(random_state=42)
        splits = strategy.split_data(
            sample_dataframe,
            target_column='target',
            test_size=0.3
        )
        
        assert isinstance(splits, dict)
        assert 'train' in splits
        assert 'test' in splits
        
        # Check that all data is accounted for
        total_split_size = sum(len(split) for split in splits.values())
        assert total_split_size == len(sample_dataframe)
    
    def test_data_splitter_with_stratified_strategy(self, sample_dataframe):
        """Test DataSplitter with stratified strategy."""
        splitter = DataSplitter(strategy=StratifiedSplitStrategy())
        splits = splitter.split_data(
            sample_dataframe,
            target_column='target',
            test_size=0.25
        )
        
        assert len(splits) >= 2  # At least train and test
        assert all(isinstance(split, pd.DataFrame) for split in splits.values())
    
    def test_invalid_split_sizes(self, sample_dataframe):
        """Test data splitting with invalid size parameters."""
        splitter = DataSplitter(strategy=RandomSplitStrategy())
        
        # Test size > 1.0
        with pytest.raises(ValueError):
            splitter.split_data(sample_dataframe, target_column='target', test_size=1.5)
        
        # Test negative size
        with pytest.raises(ValueError):
            splitter.split_data(sample_dataframe, target_column='target', test_size=-0.1)
    
    def test_split_small_dataset(self):
        """Test splitting very small dataset."""
        small_df = pd.DataFrame({
            'feature': [1, 2, 3],
            'target': [0, 1, 0]
        })
        
        splitter = DataSplitter(strategy=RandomSplitStrategy())
        splits = splitter.split_data(small_df, target_column='target', test_size=0.33)
        
        # Should still work even with small dataset
        assert len(splits) >= 2
        total_size = sum(len(split) for split in splits.values())
        assert total_size == len(small_df)


class TestDataProcessingIntegration:
    """Integration tests for data processing pipeline."""
    
    def test_full_data_processing_pipeline(self, sample_dataframe):
        """Test complete data processing pipeline."""
        # 1. Add some missing values
        data_with_missing = sample_dataframe.copy()
        data_with_missing.loc[0:4, 'feature_1'] = np.nan
        
        # 2. Handle missing values
        missing_handler = MissingValueHandler(strategy=DropMissingStrategy())
        clean_data = missing_handler.handle_missing_values(data_with_missing)
        
        # 3. Encode categorical features
        encoder = FeatureEncoder(strategy=OneHotEncodingStrategy())
        encoded_data = encoder.encode_features(clean_data)
        
        # 4. Scale numerical features
        scaler = FeatureScaler(strategy=StandardScalingStrategy())
        numeric_cols = encoded_data.select_dtypes(include=[np.number]).columns
        target_col = 'target'
        feature_cols = [col for col in numeric_cols if col != target_col]
        
        if feature_cols:
            scaled_features = scaler.scale_features(encoded_data[feature_cols])
            final_data = encoded_data.copy()
            final_data[feature_cols] = scaled_features
        else:
            final_data = encoded_data
        
        # 5. Split data
        splitter = DataSplitter(strategy=StratifiedSplitStrategy())
        splits = splitter.split_data(final_data, target_column=target_col)
        
        # Verify pipeline results
        assert isinstance(final_data, pd.DataFrame)
        assert not final_data.isnull().any().any()
        assert len(splits) >= 2
        assert all(isinstance(split, pd.DataFrame) for split in splits.values())
    
    @pytest.mark.slow
    def test_pipeline_performance(self, sample_dataframe, performance_timer):
        """Test data processing pipeline performance."""
        # Create larger dataset for performance testing
        large_data = pd.concat([sample_dataframe] * 100, ignore_index=True)
        
        performance_timer.start()
        
        # Run quick processing pipeline
        encoder = FeatureEncoder(strategy=OneHotEncodingStrategy())
        encoded_data = encoder.encode_features(large_data)
        
        scaler = FeatureScaler(strategy=StandardScalingStrategy())
        numeric_data = encoded_data.select_dtypes(include=[np.number])
        if not numeric_data.empty:
            scaled_data = scaler.scale_features(numeric_data)
        
        elapsed_time = performance_timer.stop()
        
        # Should complete within reasonable time (adjust threshold as needed)
        assert elapsed_time < 10.0  # 10 seconds threshold
    
    def test_pipeline_error_handling(self):
        """Test error handling in data processing pipeline."""
        # Test with invalid data types
        invalid_data = "not a dataframe"
        
        encoder = FeatureEncoder(strategy=OneHotEncodingStrategy())
        with pytest.raises(ValueError):
            encoder.encode_features(invalid_data)
        
        # Test with empty DataFrame
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError):
            encoder.encode_features(empty_df)
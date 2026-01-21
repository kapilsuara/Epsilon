"""
Base transformer with common transformation operations.
Follows Single Responsibility and Open/Closed principles.
"""
from abc import abstractmethod
import json
from typing import Any, Callable, Dict, List

import pandas as pd
import numpy as np
from loguru import logger

from core.interfaces import (
    DataTransformer,
    SchemaInfo,
    TransformationResult,
    DataQualityReport,
    DataQualityLevel,
)


class BaseTransformer(DataTransformer):
    """
    Base transformer providing common transformation operations.
    Uses Strategy pattern for different transformation operations.
    """

    def __init__(self):
        """Initialize transformer with available operations."""
        # Registry of transformation operations (Strategy pattern)
        self._operations: Dict[str, Callable] = {
            "fill_null": self._fill_null,
            "convert_type": self._convert_type,
            "normalize": self._normalize,
            "remove_duplicates": self._remove_duplicates,
            "trim_whitespace": self._trim_whitespace,
            "lowercase": self._lowercase,
            "uppercase": self._uppercase,
            "extract_date_parts": self._extract_date_parts,
            "rename_column": self._rename_column,
            "drop_column": self._drop_column,
            "replace_values": self._replace_values,
            "filter_rows": self._filter_rows,
        }
        logger.info("BaseTransformer initialized with operations: " +
                    ", ".join(self._operations.keys()))

    def _flatten_complex_columns(self, data: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
        """Convert columns containing lists/dicts to JSON strings for database compatibility."""
        flattened_cols = []
        for col in data.columns:
            # Check if column contains list or dict values
            sample = data[col].dropna().iloc[0] if len(data[col].dropna()) > 0 else None
            if isinstance(sample, (list, dict)):
                data[col] = data[col].apply(
                    lambda x: json.dumps(x) if isinstance(x, (list, dict)) else x
                )
                flattened_cols.append(col)
                logger.debug(f"Flattened complex column: {col}")
        return data, flattened_cols

    def transform(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo,
        transformations: List[Dict[str, Any]]
    ) -> TransformationResult:
        """
        Apply a list of transformations to the data.
        Template method pattern - defines transformation algorithm.
        """
        result_data = data.copy()
        applied_transformations = []
        errors = []

        # Pre-process: flatten complex columns (lists/dicts) to JSON strings
        result_data, flattened = self._flatten_complex_columns(result_data)
        if flattened:
            applied_transformations.append(f"flatten_complex on {', '.join(flattened)}")

        logger.info(f"Applying {len(transformations)} transformations")

        for i, transform_spec in enumerate(transformations):
            operation = transform_spec.get("operation")
            column = transform_spec.get("column")
            params = transform_spec.get("parameters", {})

            if operation not in self._operations:
                error_msg = f"Unknown operation: {operation}"
                logger.warning(error_msg)
                errors.append(error_msg)
                continue

            try:
                logger.debug(f"Applying {operation} to {column or 'all'}")
                result_data = self._operations[operation](
                    result_data, column, params
                )
                applied_transformations.append(
                    f"{operation} on {column or 'all columns'}"
                )
            except Exception as e:
                error_msg = f"Error in {operation}: {str(e)}"
                logger.error(error_msg)
                errors.append(error_msg)

        # Validate transformed data
        quality_report = self.validate_data(result_data)

        return TransformationResult(
            data=result_data,
            transformations_applied=applied_transformations,
            quality_report=quality_report,
            errors=errors,
        )

    def validate_data(self, data: pd.DataFrame) -> DataQualityReport:
        """
        Validate data quality and return a report.
        """
        issues = []
        recommendations = []
        total_rows = len(data)

        if total_rows == 0:
            return DataQualityReport(
                quality_level=DataQualityLevel.CRITICAL,
                total_rows=0,
                issues=[{"type": "empty_data", "message": "DataFrame is empty"}],
                recommendations=["Check data source and extraction logic"],
            )

        # Check for null values
        null_counts = data.isna().sum()
        high_null_cols = null_counts[null_counts > total_rows * 0.5]
        if len(high_null_cols) > 0:
            for col, count in high_null_cols.items():
                issues.append({
                    "type": "high_null_ratio",
                    "column": col,
                    "null_count": int(count),
                    "null_ratio": count / total_rows,
                })
            recommendations.append("Consider filling or dropping columns with >50% nulls")

        # Check for duplicates (skip if data contains unhashable types like lists)
        try:
            duplicate_count = data.duplicated().sum()
            if duplicate_count > 0:
                issues.append({
                    "type": "duplicates",
                    "count": int(duplicate_count),
                    "ratio": duplicate_count / total_rows,
                })
                recommendations.append("Consider removing duplicate rows")
        except TypeError:
            # Data contains unhashable types (lists, dicts) - skip duplicate check
            pass

        # Check for mixed types in object columns
        for col in data.select_dtypes(include=["object"]).columns:
            try:
                # Skip columns containing unhashable types (lists, dicts)
                sample_val = data[col].dropna().iloc[0] if len(data[col].dropna()) > 0 else None
                if isinstance(sample_val, (list, dict)):
                    issues.append({
                        "type": "complex_type",
                        "column": col,
                        "value_type": type(sample_val).__name__,
                    })
                    recommendations.append(f"Flatten or serialize complex data in column '{col}'")
                    continue

                types = data[col].dropna().apply(type).unique()
                if len(types) > 1:
                    issues.append({
                        "type": "mixed_types",
                        "column": col,
                        "types": [t.__name__ for t in types],
                    })
                    recommendations.append(f"Standardize data types in column '{col}'")
            except (TypeError, IndexError):
                # Skip columns that can't be analyzed
                pass

        # Determine quality level
        issue_count = len(issues)
        if issue_count == 0:
            quality_level = DataQualityLevel.EXCELLENT
        elif issue_count <= 2:
            quality_level = DataQualityLevel.GOOD
        elif issue_count <= 5:
            quality_level = DataQualityLevel.FAIR
        elif any(i.get("type") == "empty_data" for i in issues):
            quality_level = DataQualityLevel.CRITICAL
        else:
            quality_level = DataQualityLevel.POOR

        return DataQualityReport(
            quality_level=quality_level,
            total_rows=total_rows,
            issues=issues,
            recommendations=recommendations,
        )

    @abstractmethod
    def infer_transformations(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo
    ) -> List[Dict[str, Any]]:
        """Infer required transformations. To be implemented by subclasses."""
        pass

    # ==================== Transformation Operations ====================

    def _fill_null(
        self,
        data: pd.DataFrame,
        column: str | None,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Fill null values in column(s)."""
        strategy = params.get("strategy", "constant")
        value = params.get("value", "")

        cols = [column] if column else data.columns.tolist()

        for col in cols:
            if col not in data.columns:
                continue

            if strategy == "mean" and pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].mean())
            elif strategy == "median" and pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].median())
            elif strategy == "mode":
                mode_val = data[col].mode()
                if len(mode_val) > 0:
                    data[col] = data[col].fillna(mode_val[0])
            elif strategy == "ffill":
                data[col] = data[col].ffill()
            elif strategy == "bfill":
                data[col] = data[col].bfill()
            else:
                data[col] = data[col].fillna(value)

        return data

    def _convert_type(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Convert column to specified type."""
        target_type = params.get("target_type", "str")

        if column not in data.columns:
            return data

        try:
            if target_type == "int":
                data[column] = pd.to_numeric(data[column], errors="coerce").astype("Int64")
            elif target_type == "float":
                data[column] = pd.to_numeric(data[column], errors="coerce")
            elif target_type == "str":
                data[column] = data[column].astype(str)
            elif target_type == "datetime":
                data[column] = pd.to_datetime(data[column], errors="coerce")
            elif target_type == "bool":
                data[column] = data[column].astype(bool)
            elif target_type == "category":
                data[column] = data[column].astype("category")
        except Exception as e:
            logger.warning(f"Type conversion failed for {column}: {e}")

        return data

    def _normalize(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Normalize numeric column."""
        method = params.get("method", "minmax")

        if column not in data.columns:
            return data

        if not pd.api.types.is_numeric_dtype(data[column]):
            return data

        if method == "minmax":
            min_val = data[column].min()
            max_val = data[column].max()
            if max_val != min_val:
                data[column] = (data[column] - min_val) / (max_val - min_val)
        elif method == "zscore":
            mean_val = data[column].mean()
            std_val = data[column].std()
            if std_val != 0:
                data[column] = (data[column] - mean_val) / std_val

        return data

    def _remove_duplicates(
        self,
        data: pd.DataFrame,
        column: str | None,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Remove duplicate rows."""
        subset = params.get("subset")
        keep = params.get("keep", "first")

        return data.drop_duplicates(subset=subset, keep=keep)

    def _trim_whitespace(
        self,
        data: pd.DataFrame,
        column: str | None,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Trim whitespace from string columns."""
        cols = [column] if column else data.select_dtypes(include=["object"]).columns

        for col in cols:
            if col in data.columns and data[col].dtype == "object":
                data[col] = data[col].str.strip()

        return data

    def _lowercase(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Convert string column to lowercase."""
        if column in data.columns and data[column].dtype == "object":
            data[column] = data[column].str.lower()
        return data

    def _uppercase(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Convert string column to uppercase."""
        if column in data.columns and data[column].dtype == "object":
            data[column] = data[column].str.upper()
        return data

    def _extract_date_parts(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Extract date parts from datetime column."""
        parts = params.get("parts", ["year", "month", "day"])

        if column not in data.columns:
            return data

        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(data[column]):
            data[column] = pd.to_datetime(data[column], errors="coerce")

        for part in parts:
            if part == "year":
                data[f"{column}_year"] = data[column].dt.year
            elif part == "month":
                data[f"{column}_month"] = data[column].dt.month
            elif part == "day":
                data[f"{column}_day"] = data[column].dt.day
            elif part == "hour":
                data[f"{column}_hour"] = data[column].dt.hour
            elif part == "dayofweek":
                data[f"{column}_dayofweek"] = data[column].dt.dayofweek

        return data

    def _rename_column(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Rename a column."""
        new_name = params.get("new_name")
        if column in data.columns and new_name:
            data = data.rename(columns={column: new_name})
        return data

    def _drop_column(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Drop a column."""
        if column in data.columns:
            data = data.drop(columns=[column])
        return data

    def _replace_values(
        self,
        data: pd.DataFrame,
        column: str,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Replace values in a column."""
        mapping = params.get("mapping", {})
        if column in data.columns and mapping:
            data[column] = data[column].replace(mapping)
        return data

    def _filter_rows(
        self,
        data: pd.DataFrame,
        column: str | None,
        params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Filter rows based on condition."""
        condition = params.get("condition")
        value = params.get("value")

        if not column or column not in data.columns:
            return data

        if condition == "equals":
            data = data[data[column] == value]
        elif condition == "not_equals":
            data = data[data[column] != value]
        elif condition == "greater_than":
            data = data[data[column] > value]
        elif condition == "less_than":
            data = data[data[column] < value]
        elif condition == "is_null":
            data = data[data[column].isna()]
        elif condition == "not_null":
            data = data[data[column].notna()]

        return data

"""
Base loader with common loading functionality.
Follows Single Responsibility and Open/Closed principles.
"""
from abc import abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger

from core.interfaces import DataLoader, SchemaInfo


class BaseLoader(DataLoader):
    """
    Base loader class providing common functionality.
    Concrete loaders inherit and implement target-specific logic.
    """

    def __init__(self, target_name: str):
        """Initialize base loader."""
        self.target_name = target_name
        logger.info(f"Initialized {self.__class__.__name__} for target: {target_name}")

    @abstractmethod
    def load(
        self,
        data: pd.DataFrame,
        table_name: str,
        if_exists: str = "replace"
    ) -> int:
        """Load data to target. To be implemented by subclasses."""
        pass

    @abstractmethod
    def create_table_from_schema(
        self,
        schema: SchemaInfo,
        table_name: str
    ) -> bool:
        """Create table from schema. To be implemented by subclasses."""
        pass

    @abstractmethod
    def validate_connection(self) -> bool:
        """Validate connection to target. To be implemented by subclasses."""
        pass

    @abstractmethod
    def table_exists(self, table_name: str) -> bool:
        """Check if table exists. To be implemented by subclasses."""
        pass

    def prepare_data_for_load(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo
    ) -> pd.DataFrame:
        """
        Prepare data for loading - common preprocessing steps.
        Can be overridden by subclasses for target-specific preparation.
        """
        prepared = data.copy()

        # Ensure column names are valid identifiers
        prepared.columns = [
            self._sanitize_column_name(col) for col in prepared.columns
        ]

        # Convert problematic types
        for col in prepared.columns:
            # Convert timedelta to string (PostgreSQL compatible)
            if pd.api.types.is_timedelta64_dtype(prepared[col]):
                prepared[col] = prepared[col].astype(str)

            # Ensure no infinity values in numeric columns
            if pd.api.types.is_numeric_dtype(prepared[col]):
                prepared[col] = prepared[col].replace([float("inf"), float("-inf")], None)

        logger.debug(f"Data prepared for loading: {len(prepared)} rows, {len(prepared.columns)} columns")
        return prepared

    def _sanitize_column_name(self, name: str) -> str:
        """
        Sanitize column name to be a valid SQL identifier.
        """
        import re

        # Convert to string and lowercase
        sanitized = str(name).lower()

        # Replace special characters with underscores
        sanitized = re.sub(r"[^a-z0-9_]", "_", sanitized)

        # Remove leading/trailing underscores
        sanitized = sanitized.strip("_")

        # Ensure doesn't start with a number
        if sanitized and sanitized[0].isdigit():
            sanitized = f"col_{sanitized}"

        # Handle empty string
        if not sanitized:
            sanitized = "unnamed_column"

        return sanitized

    def get_pandas_to_sql_dtype_mapping(self) -> Dict[str, str]:
        """
        Get mapping from pandas dtypes to SQL types.
        Can be overridden for database-specific mappings.
        """
        return {
            "int64": "BIGINT",
            "int32": "INTEGER",
            "int16": "SMALLINT",
            "Int64": "BIGINT",
            "Int32": "INTEGER",
            "Int16": "SMALLINT",
            "float64": "DOUBLE PRECISION",
            "float32": "REAL",
            "bool": "BOOLEAN",
            "datetime64[ns]": "TIMESTAMP",
            "datetime64[ns, UTC]": "TIMESTAMP WITH TIME ZONE",
            "object": "TEXT",
            "category": "TEXT",
            "string": "TEXT",
        }

    def infer_sql_type(self, dtype: str, sample_values: List[Any] = None) -> str:
        """
        Infer SQL type from pandas dtype and sample values.
        """
        mapping = self.get_pandas_to_sql_dtype_mapping()

        # Direct mapping
        if dtype in mapping:
            return mapping[dtype]

        # Handle datetime variations
        if "datetime" in dtype.lower():
            return "TIMESTAMP"

        # Handle timedelta
        if "timedelta" in dtype.lower():
            return "INTERVAL"

        # Check sample values for more specific inference
        if sample_values:
            # Check if all values are short strings (potential VARCHAR)
            if all(isinstance(v, str) and len(v) < 256 for v in sample_values if v is not None):
                max_len = max((len(v) for v in sample_values if v), default=255)
                return f"VARCHAR({min(max_len * 2, 255)})"

        # Default to TEXT
        return "TEXT"

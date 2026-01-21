"""
Base extractor with common functionality.
Follows Open/Closed Principle - base class is closed for modification,
open for extension through inheritance.
"""
from abc import abstractmethod
from typing import Any, Dict, List

import pandas as pd
from loguru import logger

from core.interfaces import (
    DataExtractor,
    DataSourceType,
    SchemaInfo,
    ColumnInfo,
)


class BaseExtractor(DataExtractor):
    """
    Base extractor class providing common functionality.
    Concrete extractors inherit and implement source-specific logic.
    """

    def __init__(self, source_name: str):
        """Initialize base extractor."""
        self.source_name = source_name
        self._cached_data: pd.DataFrame | None = None
        self._cached_schema: SchemaInfo | None = None
        logger.info(f"Initialized {self.__class__.__name__} for source: {source_name}")

    @property
    @abstractmethod
    def source_type(self) -> DataSourceType:
        """Return the type of data source."""
        pass

    @abstractmethod
    def _fetch_data(self) -> pd.DataFrame:
        """Fetch raw data from source. To be implemented by subclasses."""
        pass

    def extract(self) -> pd.DataFrame:
        """
        Extract data from source with caching.
        Template method pattern - defines algorithm structure.
        """
        if self._cached_data is not None:
            logger.debug("Returning cached data")
            return self._cached_data.copy()

        logger.info(f"Extracting data from {self.source_name}")

        if not self.validate_source():
            raise ValueError(f"Source validation failed for {self.source_name}")

        self._cached_data = self._fetch_data()
        logger.info(f"Extracted {len(self._cached_data)} rows from {self.source_name}")

        return self._cached_data.copy()

    def get_schema(self) -> SchemaInfo:
        """
        Analyze and return schema information.
        Uses extracted data or fetches if not available.
        """
        if self._cached_schema is not None:
            return self._cached_schema

        data = self.extract()
        columns = self._analyze_columns(data)

        self._cached_schema = SchemaInfo(
            source_name=self.source_name,
            source_type=self.source_type,
            columns=columns,
            row_count=len(data),
            raw_schema=self._get_raw_schema(data),
        )

        logger.info(f"Schema analyzed: {len(columns)} columns, {len(data)} rows")
        return self._cached_schema

    def _analyze_columns(self, data: pd.DataFrame) -> List[ColumnInfo]:
        """Analyze DataFrame columns and return column info."""
        columns = []

        for col_name in data.columns:
            col_data = data[col_name]

            # Get sample values (non-null) - convert complex types to strings for JSON serialization
            non_null = col_data.dropna()
            raw_samples = non_null.head(5).tolist() if len(non_null) > 0 else []
            sample_values = [
                str(v) if isinstance(v, (list, dict)) else v
                for v in raw_samples
            ]

            # Handle unique count - lists/dicts are unhashable so we need to handle them
            try:
                unique_count = int(col_data.nunique())
            except TypeError:
                # Column contains unhashable types (lists, dicts)
                unique_count = -1  # Indicate couldn't compute

            col_info = ColumnInfo(
                name=str(col_name),
                dtype=str(col_data.dtype),
                nullable=bool(col_data.isna().any()),  # Convert numpy.bool_ to Python bool
                unique_count=unique_count,
                null_count=int(col_data.isna().sum()),
                sample_values=sample_values,
            )
            columns.append(col_info)

        return columns

    def _get_raw_schema(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get raw schema information as dictionary."""
        return {
            "dtypes": {col: str(dtype) for col, dtype in data.dtypes.items()},
            "shape": data.shape,
            "memory_usage": int(data.memory_usage(deep=True).sum()),
            "index_type": str(type(data.index).__name__),
        }

    def clear_cache(self) -> None:
        """Clear cached data and schema."""
        self._cached_data = None
        self._cached_schema = None
        logger.debug(f"Cache cleared for {self.source_name}")

    def get_sample(self, n: int = 5) -> pd.DataFrame:
        """Get a sample of the data."""
        data = self.extract()
        return data.head(n)

    def get_statistics(self) -> Dict[str, Any]:
        """Get basic statistics about the extracted data."""
        data = self.extract()

        stats = {
            "row_count": len(data),
            "column_count": len(data.columns),
            "memory_mb": data.memory_usage(deep=True).sum() / (1024 * 1024),
            "null_counts": data.isna().sum().to_dict(),
            "numeric_stats": {},
        }

        # Add numeric column statistics
        numeric_cols = data.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            stats["numeric_stats"] = data[numeric_cols].describe().to_dict()

        return stats

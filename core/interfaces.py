"""
Abstract interfaces for ETL components.
Follows SOLID Principles:
- Interface Segregation: Separate interfaces for each ETL component
- Dependency Inversion: High-level modules depend on these abstractions
- Liskov Substitution: All implementations can be used interchangeably
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum

import pandas as pd


class DataSourceType(Enum):
    """Enumeration of supported data source types."""
    CSV = "csv"
    JSON = "json"
    API = "api"
    PUBLIC_DATASET = "public_dataset"


class DataQualityLevel(Enum):
    """Data quality assessment levels."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    CRITICAL = "critical"


@dataclass
class ColumnInfo:
    """Information about a single column."""
    name: str
    dtype: str
    nullable: bool = True
    unique_count: int = 0
    null_count: int = 0
    sample_values: List[Any] = field(default_factory=list)


@dataclass
class SchemaInfo:
    """Schema information extracted from data source."""
    source_name: str
    source_type: DataSourceType
    columns: List[ColumnInfo]
    row_count: int
    raw_schema: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert schema info to dictionary."""
        return {
            "source_name": self.source_name,
            "source_type": self.source_type.value,
            "row_count": self.row_count,
            "columns": [
                {
                    "name": col.name,
                    "dtype": col.dtype,
                    "nullable": col.nullable,
                    "unique_count": col.unique_count,
                    "null_count": col.null_count,
                    "sample_values": col.sample_values[:3],
                }
                for col in self.columns
            ],
        }


@dataclass
class DataQualityReport:
    """Report on data quality issues."""
    quality_level: DataQualityLevel
    total_rows: int
    issues: List[Dict[str, Any]] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    @property
    def has_critical_issues(self) -> bool:
        return self.quality_level == DataQualityLevel.CRITICAL


@dataclass
class TransformationResult:
    """Result of data transformation."""
    data: pd.DataFrame
    transformations_applied: List[str]
    quality_report: Optional[DataQualityReport] = None
    errors: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


@dataclass
class ETLResult:
    """Final result of ETL pipeline execution."""
    success: bool
    source_name: str
    source_type: DataSourceType
    rows_extracted: int
    rows_transformed: int
    rows_loaded: int
    target_table: str
    schema_info: Optional[SchemaInfo] = None
    quality_report: Optional[DataQualityReport] = None
    transformations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    agent_reasoning: List[str] = field(default_factory=list)


class DataExtractor(ABC):
    """
    Abstract base class for data extraction.
    Single Responsibility: Only handles data extraction from source.
    """

    @property
    @abstractmethod
    def source_type(self) -> DataSourceType:
        """Return the type of data source this extractor handles."""
        pass

    @abstractmethod
    def extract(self) -> pd.DataFrame:
        """Extract data from source and return as DataFrame."""
        pass

    @abstractmethod
    def get_schema(self) -> SchemaInfo:
        """Analyze and return schema information from the source."""
        pass

    @abstractmethod
    def validate_source(self) -> bool:
        """Validate that the data source is accessible and valid."""
        pass


class DataTransformer(ABC):
    """
    Abstract base class for data transformation.
    Single Responsibility: Only handles data transformation logic.
    """

    @abstractmethod
    def transform(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo,
        transformations: List[Dict[str, Any]]
    ) -> TransformationResult:
        """Apply transformations to the data."""
        pass

    @abstractmethod
    def validate_data(self, data: pd.DataFrame) -> DataQualityReport:
        """Validate data quality and return report."""
        pass

    @abstractmethod
    def infer_transformations(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo
    ) -> List[Dict[str, Any]]:
        """Infer required transformations based on data analysis."""
        pass


class DataLoader(ABC):
    """
    Abstract base class for data loading.
    Single Responsibility: Only handles loading data to target.
    """

    @abstractmethod
    def load(
        self,
        data: pd.DataFrame,
        table_name: str,
        if_exists: str = "replace"
    ) -> int:
        """Load data to target and return number of rows loaded."""
        pass

    @abstractmethod
    def create_table_from_schema(
        self,
        schema: SchemaInfo,
        table_name: str
    ) -> bool:
        """Create table in target based on schema."""
        pass

    @abstractmethod
    def validate_connection(self) -> bool:
        """Validate connection to the target."""
        pass

    @abstractmethod
    def table_exists(self, table_name: str) -> bool:
        """Check if table exists in target."""
        pass


class ETLPipeline(ABC):
    """
    Abstract base class for ETL pipeline orchestration.
    Open/Closed Principle: Open for extension (new pipeline types),
    closed for modification.
    """

    @abstractmethod
    def run(self) -> ETLResult:
        """Execute the complete ETL pipeline."""
        pass

    @abstractmethod
    def plan(self) -> List[str]:
        """Generate execution plan for the pipeline."""
        pass

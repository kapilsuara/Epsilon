"""
CSV Extractor implementation.
Single Responsibility: Only handles CSV file extraction.
"""
import os
from typing import Optional

import pandas as pd
from loguru import logger

from core.interfaces import DataSourceType
from .base import BaseExtractor


class CSVExtractor(BaseExtractor):
    """
    Extractor for CSV files.
    Supports various CSV configurations (delimiter, encoding, etc.)
    """

    def __init__(
        self,
        file_path: str,
        delimiter: str = ",",
        encoding: str = "utf-8",
        has_header: bool = True,
        source_name: Optional[str] = None
    ):
        """
        Initialize CSV extractor.

        Args:
            file_path: Path to the CSV file
            delimiter: Field delimiter (default: comma)
            encoding: File encoding (default: utf-8)
            has_header: Whether file has header row (default: True)
            source_name: Optional custom name for the source
        """
        self.file_path = file_path
        self.delimiter = delimiter
        self.encoding = encoding
        self.has_header = has_header

        # Use filename as source name if not provided
        name = source_name or os.path.basename(file_path)
        super().__init__(source_name=name)

    @property
    def source_type(self) -> DataSourceType:
        """Return CSV as source type."""
        return DataSourceType.CSV

    def validate_source(self) -> bool:
        """Validate that the CSV file exists and is readable."""
        if not os.path.exists(self.file_path):
            logger.error(f"CSV file not found: {self.file_path}")
            return False

        if not os.path.isfile(self.file_path):
            logger.error(f"Path is not a file: {self.file_path}")
            return False

        # Try to read first few bytes to validate encoding
        try:
            with open(self.file_path, "r", encoding=self.encoding) as f:
                f.read(1024)
            return True
        except UnicodeDecodeError:
            logger.error(f"Encoding error reading {self.file_path} with {self.encoding}")
            return False
        except PermissionError:
            logger.error(f"Permission denied reading {self.file_path}")
            return False

    def _fetch_data(self) -> pd.DataFrame:
        """Fetch data from CSV file."""
        logger.info(f"Reading CSV file: {self.file_path}")

        read_params = {
            "filepath_or_buffer": self.file_path,
            "delimiter": self.delimiter,
            "encoding": self.encoding,
        }

        if not self.has_header:
            read_params["header"] = None

        df = pd.read_csv(**read_params)

        logger.info(f"CSV loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    def detect_delimiter(self) -> str:
        """Auto-detect the delimiter used in the CSV file."""
        import csv

        with open(self.file_path, "r", encoding=self.encoding) as f:
            sample = f.read(8192)

        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(sample)
            detected = dialect.delimiter
            logger.info(f"Detected delimiter: '{detected}'")
            return detected
        except csv.Error:
            logger.warning("Could not detect delimiter, using default ','")
            return ","

    def detect_encoding(self) -> str:
        """Attempt to detect file encoding."""
        try:
            import chardet

            with open(self.file_path, "rb") as f:
                raw_data = f.read(10000)

            result = chardet.detect(raw_data)
            detected = result.get("encoding", "utf-8")
            confidence = result.get("confidence", 0)

            logger.info(f"Detected encoding: {detected} (confidence: {confidence:.2%})")
            return detected or "utf-8"
        except ImportError:
            logger.warning("chardet not installed, defaulting to utf-8")
            return "utf-8"

    def get_file_info(self) -> dict:
        """Get information about the CSV file."""
        stat = os.stat(self.file_path)

        return {
            "path": self.file_path,
            "size_bytes": stat.st_size,
            "size_mb": stat.st_size / (1024 * 1024),
            "delimiter": self.delimiter,
            "encoding": self.encoding,
            "has_header": self.has_header,
        }

"""
JSON Extractor implementation.
Single Responsibility: Only handles JSON file extraction.
"""
import os
import json
from typing import Optional, List

import pandas as pd
from loguru import logger

from core.interfaces import DataSourceType
from .base import BaseExtractor


class JSONExtractor(BaseExtractor):
    """
    Extractor for JSON files.
    Supports both JSON arrays and nested JSON structures.
    """

    def __init__(
        self,
        file_path: str,
        record_path: Optional[List[str]] = None,
        encoding: str = "utf-8",
        source_name: Optional[str] = None
    ):
        """
        Initialize JSON extractor.

        Args:
            file_path: Path to the JSON file
            record_path: Path to records in nested JSON (e.g., ["data", "items"])
            encoding: File encoding (default: utf-8)
            source_name: Optional custom name for the source
        """
        self.file_path = file_path
        self.record_path = record_path
        self.encoding = encoding

        name = source_name or os.path.basename(file_path)
        super().__init__(source_name=name)

    @property
    def source_type(self) -> DataSourceType:
        """Return JSON as source type."""
        return DataSourceType.JSON

    def validate_source(self) -> bool:
        """Validate that the JSON file exists and is valid JSON."""
        if not os.path.exists(self.file_path):
            logger.error(f"JSON file not found: {self.file_path}")
            return False

        try:
            with open(self.file_path, "r", encoding=self.encoding) as f:
                json.load(f)
            return True
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in {self.file_path}: {e}")
            return False
        except Exception as e:
            logger.error(f"Error reading {self.file_path}: {e}")
            return False

    def _fetch_data(self) -> pd.DataFrame:
        """Fetch data from JSON file."""
        logger.info(f"Reading JSON file: {self.file_path}")

        with open(self.file_path, "r", encoding=self.encoding) as f:
            data = json.load(f)

        # Navigate to nested records if path specified
        if self.record_path:
            for key in self.record_path:
                if isinstance(data, dict) and key in data:
                    data = data[key]
                else:
                    raise ValueError(f"Record path key '{key}' not found in JSON")

        # Handle different JSON structures
        if isinstance(data, list):
            df = pd.json_normalize(data)
        elif isinstance(data, dict):
            # Single record or nested structure
            if all(isinstance(v, (str, int, float, bool, type(None))) for v in data.values()):
                # Flat dictionary - single record
                df = pd.DataFrame([data])
            else:
                # Try to normalize nested structure
                df = pd.json_normalize(data)
        else:
            raise ValueError(f"Unexpected JSON structure: {type(data)}")

        logger.info(f"JSON loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    def get_json_structure(self) -> dict:
        """Analyze and return the JSON structure."""
        with open(self.file_path, "r", encoding=self.encoding) as f:
            data = json.load(f)

        def analyze_structure(obj, depth=0, max_depth=3):
            if depth >= max_depth:
                return "..."

            if isinstance(obj, dict):
                return {k: analyze_structure(v, depth + 1, max_depth) for k, v in list(obj.items())[:5]}
            elif isinstance(obj, list):
                if len(obj) > 0:
                    return [analyze_structure(obj[0], depth + 1, max_depth), f"... ({len(obj)} items)"]
                return []
            else:
                return type(obj).__name__

        return analyze_structure(data)

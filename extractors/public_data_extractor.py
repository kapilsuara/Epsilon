"""
Public Data Extractor implementation.
Single Responsibility: Handles extraction from public datasets and APIs.
"""
from typing import Any, Dict, Optional
from enum import Enum

import pandas as pd
import requests
from loguru import logger

from core.interfaces import DataSourceType
from .base import BaseExtractor


class PublicDataSource(Enum):
    """Supported public data sources."""
    OPEN_METEO_WEATHER = "open_meteo_weather"
    JSON_PLACEHOLDER = "json_placeholder"
    RANDOM_USER = "random_user"
    COVID_DATA = "covid_data"
    COUNTRIES = "countries"


class PublicDataExtractor(BaseExtractor):
    """
    Extractor for public datasets and APIs.
    Pre-configured connectors for common public data sources.
    """

    # Pre-configured public data sources
    DATA_SOURCES = {
        PublicDataSource.OPEN_METEO_WEATHER: {
            "url": "https://api.open-meteo.com/v1/forecast",
            "default_params": {
                "latitude": 40.7128,
                "longitude": -74.0060,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "timezone": "America/New_York",
                "past_days": 7,
                "forecast_days": 7,
            },
            "data_path": ["hourly"],
        },
        PublicDataSource.JSON_PLACEHOLDER: {
            "url": "https://jsonplaceholder.typicode.com/posts",
            "default_params": {},
            "data_path": None,
        },
        PublicDataSource.RANDOM_USER: {
            "url": "https://randomuser.me/api/",
            "default_params": {"results": 50},
            "data_path": ["results"],
        },
        PublicDataSource.COVID_DATA: {
            "url": "https://disease.sh/v3/covid-19/countries",
            "default_params": {},
            "data_path": None,
        },
        PublicDataSource.COUNTRIES: {
            "url": "https://restcountries.com/v3.1/all",
            "default_params": {},
            "data_path": None,
        },
    }

    def __init__(
        self,
        data_source: PublicDataSource,
        custom_params: Optional[Dict[str, Any]] = None,
        timeout: int = 30,
        source_name: Optional[str] = None
    ):
        """
        Initialize public data extractor.

        Args:
            data_source: The public data source to use
            custom_params: Custom parameters to override defaults
            timeout: Request timeout in seconds
            source_name: Optional custom name for the source
        """
        if data_source not in self.DATA_SOURCES:
            raise ValueError(f"Unsupported data source: {data_source}")

        self.data_source = data_source
        self.config = self.DATA_SOURCES[data_source]
        self.url = self.config["url"]
        self.params = {**self.config["default_params"], **(custom_params or {})}
        self.data_path = self.config["data_path"]
        self.timeout = timeout

        name = source_name or f"public_{data_source.value}"
        super().__init__(source_name=name)

    @property
    def source_type(self) -> DataSourceType:
        """Return PUBLIC_DATASET as source type."""
        return DataSourceType.PUBLIC_DATASET

    def validate_source(self) -> bool:
        """Validate that the public data source is accessible."""
        try:
            response = requests.head(self.url, timeout=10)
            # Some APIs don't support HEAD, try GET with minimal data
            if response.status_code == 405:
                response = requests.get(self.url, params=self.params, timeout=10)
            return response.status_code < 400
        except requests.RequestException as e:
            logger.error(f"Public data source validation failed: {e}")
            return False

    def _fetch_data(self) -> pd.DataFrame:
        """Fetch data from public data source."""
        logger.info(f"Fetching data from {self.data_source.value}: {self.url}")

        response = requests.get(self.url, params=self.params, timeout=self.timeout)
        response.raise_for_status()

        data = response.json()

        # Navigate to nested data if path specified
        if self.data_path:
            for key in self.data_path:
                if isinstance(data, dict) and key in data:
                    data = data[key]
                else:
                    logger.warning(f"Data path key '{key}' not found")
                    break

        # Handle different response structures
        if isinstance(data, list):
            df = pd.json_normalize(data)
        elif isinstance(data, dict):
            # For weather data that returns time series
            if "time" in data:
                df = pd.DataFrame(data)
            else:
                df = pd.json_normalize([data])
        else:
            df = pd.DataFrame({"value": [data]})

        logger.info(f"Public data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    @classmethod
    def list_available_sources(cls) -> Dict[str, str]:
        """List all available public data sources."""
        return {
            source.value: config["url"]
            for source, config in cls.DATA_SOURCES.items()
        }

    def get_source_info(self) -> Dict[str, Any]:
        """Get information about the current data source."""
        return {
            "source": self.data_source.value,
            "url": self.url,
            "params": self.params,
            "data_path": self.data_path,
        }


def create_weather_extractor(
    latitude: float = 40.7128,
    longitude: float = -74.0060,
    past_days: int = 7,
    forecast_days: int = 7
) -> PublicDataExtractor:
    """Factory function to create a weather data extractor."""
    return PublicDataExtractor(
        data_source=PublicDataSource.OPEN_METEO_WEATHER,
        custom_params={
            "latitude": latitude,
            "longitude": longitude,
            "past_days": past_days,
            "forecast_days": forecast_days,
        },
        source_name=f"weather_{latitude}_{longitude}"
    )


def create_posts_extractor() -> PublicDataExtractor:
    """Factory function to create a posts data extractor."""
    return PublicDataExtractor(
        data_source=PublicDataSource.JSON_PLACEHOLDER,
        source_name="sample_posts"
    )


def create_users_extractor(count: int = 50) -> PublicDataExtractor:
    """Factory function to create a random users data extractor."""
    return PublicDataExtractor(
        data_source=PublicDataSource.RANDOM_USER,
        custom_params={"results": count},
        source_name=f"random_users_{count}"
    )

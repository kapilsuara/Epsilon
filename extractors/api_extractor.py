"""
API Extractor implementation.
Single Responsibility: Only handles REST API data extraction.
"""
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from loguru import logger

from core.interfaces import DataSourceType
from .base import BaseExtractor


class APIExtractor(BaseExtractor):
    """
    Extractor for REST API endpoints.
    Supports pagination, authentication, and custom headers.
    """

    def __init__(
        self,
        base_url: str,
        endpoint: str = "",
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        auth: Optional[tuple] = None,
        data_path: Optional[List[str]] = None,
        pagination: Optional[Dict[str, Any]] = None,
        timeout: int = 30,
        source_name: Optional[str] = None
    ):
        """
        Initialize API extractor.

        Args:
            base_url: Base URL of the API
            endpoint: API endpoint path
            method: HTTP method (GET, POST, etc.)
            headers: Custom headers for requests
            params: Query parameters
            auth: Authentication tuple (username, password)
            data_path: Path to data in response JSON (e.g., ["data", "items"])
            pagination: Pagination config {"type": "page", "param": "page", "limit": 100}
            timeout: Request timeout in seconds
            source_name: Optional custom name for the source
        """
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint.lstrip("/") if endpoint else ""
        self.method = method.upper()
        self.headers = headers or {}
        self.params = params or {}
        self.auth = auth
        self.data_path = data_path
        self.pagination = pagination
        self.timeout = timeout

        name = source_name or f"api_{self.endpoint.replace('/', '_') or 'root'}"
        super().__init__(source_name=name)

    @property
    def source_type(self) -> DataSourceType:
        """Return API as source type."""
        return DataSourceType.API

    @property
    def full_url(self) -> str:
        """Get the full API URL."""
        if self.endpoint:
            return f"{self.base_url}/{self.endpoint}"
        return self.base_url

    def validate_source(self) -> bool:
        """Validate that the API endpoint is accessible."""
        try:
            response = self._make_request(params={"_limit": 1} if not self.params else self.params)
            return response.status_code < 400
        except requests.RequestException as e:
            logger.error(f"API validation failed: {e}")
            return False

    def _make_request(
        self,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None
    ) -> requests.Response:
        """Make an HTTP request to the API."""
        request_params = {**self.params, **(params or {})}

        logger.debug(f"Making {self.method} request to {self.full_url}")

        response = requests.request(
            method=self.method,
            url=self.full_url,
            headers=self.headers,
            params=request_params if self.method == "GET" else None,
            json=data if self.method in ("POST", "PUT", "PATCH") else None,
            auth=self.auth,
            timeout=self.timeout,
        )

        response.raise_for_status()
        return response

    def _extract_data_from_response(self, response_json: Any) -> List[Dict]:
        """Extract data from response using data_path."""
        data = response_json

        if self.data_path:
            for key in self.data_path:
                if isinstance(data, dict) and key in data:
                    data = data[key]
                else:
                    logger.warning(f"Data path key '{key}' not found, using root")
                    data = response_json
                    break

        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            return [data]
        else:
            return [{"value": data}]

    def _fetch_data(self) -> pd.DataFrame:
        """Fetch data from API with optional pagination."""
        logger.info(f"Fetching data from API: {self.full_url}")

        all_records = []

        if self.pagination:
            all_records = self._fetch_paginated()
        else:
            response = self._make_request()
            all_records = self._extract_data_from_response(response.json())

        if not all_records:
            logger.warning("No records returned from API")
            return pd.DataFrame()

        df = pd.json_normalize(all_records)
        logger.info(f"API data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        return df

    def _fetch_paginated(self) -> List[Dict]:
        """Fetch data with pagination support."""
        all_records = []
        page = 1
        limit = self.pagination.get("limit", 100)
        page_param = self.pagination.get("param", "page")
        max_pages = self.pagination.get("max_pages", 10)

        while page <= max_pages:
            params = {page_param: page, "_limit": limit}

            try:
                response = self._make_request(params=params)
                records = self._extract_data_from_response(response.json())

                if not records:
                    logger.info(f"No more records at page {page}, stopping pagination")
                    break

                all_records.extend(records)
                logger.debug(f"Page {page}: fetched {len(records)} records")

                # Check if we got fewer records than limit (last page)
                if len(records) < limit:
                    break

                page += 1

            except requests.RequestException as e:
                logger.error(f"Error fetching page {page}: {e}")
                break

        logger.info(f"Pagination complete: {len(all_records)} total records from {page} pages")
        return all_records

    def get_api_info(self) -> Dict[str, Any]:
        """Get information about the API configuration."""
        return {
            "base_url": self.base_url,
            "endpoint": self.endpoint,
            "full_url": self.full_url,
            "method": self.method,
            "has_auth": self.auth is not None,
            "pagination": self.pagination,
            "timeout": self.timeout,
        }

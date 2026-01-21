"""
LLM Client for Anthropic Claude integration.
Follows Single Responsibility Principle - only handles LLM communication.
"""
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from anthropic import Anthropic
from loguru import logger

from config.settings import get_settings


def _make_json_serializable(obj: Any) -> Any:
    """Convert numpy types and other non-serializable objects to JSON-friendly types."""
    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_make_json_serializable(v) for v in obj]
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif pd.isna(obj):
        return None
    return obj


class LLMClient:
    """
    Client for interacting with Anthropic's Claude API.
    Provides methods for schema analysis, transformation planning, and error handling.
    """

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the LLM client."""
        settings = get_settings()
        self.api_key = api_key or settings.anthropic.api_key
        self.model = settings.anthropic.model
        self.max_tokens = settings.anthropic.max_tokens
        self.temperature = settings.anthropic.temperature

        if not self.api_key:
            raise ValueError("Anthropic API key is required")

        self.client = Anthropic(api_key=self.api_key)
        logger.info(f"LLM Client initialized with model: {self.model}")

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None
    ) -> str:
        """Make an API call to Claude."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=temperature or self.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}]
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise

    def analyze_schema(self, schema_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze data schema and provide insights.
        Returns analysis including data types, potential issues, and recommendations.
        """
        system_prompt = """You are a data engineering expert analyzing data schemas.
Provide analysis in JSON format with the following structure:
{
    "summary": "Brief summary of the data",
    "column_analysis": [{"column": "name", "type": "inferred_type", "quality": "good/fair/poor", "issues": []}],
    "data_quality_score": 0-100,
    "potential_issues": ["list of issues"],
    "recommendations": ["list of recommendations"]
}
Only respond with valid JSON, no additional text."""

        user_prompt = f"""Analyze this data schema and provide insights:

Schema Information:
{json.dumps(_make_json_serializable(schema_info), indent=2)}

Provide your analysis in the specified JSON format."""

        response = self._call_api(system_prompt, user_prompt)

        try:
            # Extract JSON from response
            return json.loads(self._extract_json(response))
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM response as JSON, returning raw")
            return {"raw_analysis": response}

    def plan_transformations(
        self,
        schema_info: Dict[str, Any],
        target_requirements: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Plan data transformations based on schema analysis.
        Returns a list of transformation operations to apply.
        """
        system_prompt = """You are a data transformation expert.
Based on the schema, plan necessary transformations to clean and prepare the data.
Respond with a JSON array of transformation operations:
[
    {
        "operation": "operation_name",
        "column": "column_name or null for row operations",
        "parameters": {},
        "reason": "why this transformation is needed"
    }
]

Available operations:
- fill_null: Fill null values (parameters: strategy="mean"|"median"|"mode"|"constant", value=optional)
- convert_type: Convert data type (parameters: target_type="int"|"float"|"str"|"datetime"|"bool")
- normalize: Normalize numeric values (parameters: method="minmax"|"zscore")
- remove_duplicates: Remove duplicate rows (parameters: subset=["columns"] or null for all)
- trim_whitespace: Trim whitespace from string columns
- lowercase: Convert to lowercase
- uppercase: Convert to uppercase
- extract_date_parts: Extract year, month, day from datetime (parameters: parts=["year","month","day"])
- rename_column: Rename column (parameters: new_name="name")
- drop_column: Drop unnecessary column

Only respond with valid JSON array, no additional text."""

        target_info = ""
        if target_requirements:
            target_info = f"\n\nTarget Requirements:\n{json.dumps(_make_json_serializable(target_requirements), indent=2)}"

        user_prompt = f"""Plan transformations for this data:

Schema Information:
{json.dumps(_make_json_serializable(schema_info), indent=2)}
{target_info}

Return a JSON array of transformation operations needed to clean and prepare this data for loading."""

        response = self._call_api(system_prompt, user_prompt)

        try:
            return json.loads(self._extract_json(response))
        except json.JSONDecodeError:
            logger.warning("Failed to parse transformation plan, returning empty list")
            return []

    def generate_sql_schema(
        self,
        schema_info: Dict[str, Any],
        table_name: str
    ) -> str:
        """
        Generate PostgreSQL CREATE TABLE statement from schema.
        """
        system_prompt = """You are a PostgreSQL expert.
Generate a CREATE TABLE statement based on the schema information.
Use appropriate PostgreSQL data types.
Include constraints where appropriate (NOT NULL, PRIMARY KEY if identifiable).
Only respond with the SQL statement, no additional text."""

        user_prompt = f"""Generate a PostgreSQL CREATE TABLE statement for:

Table Name: {table_name}

Schema Information:
{json.dumps(schema_info, indent=2)}

Return only the CREATE TABLE SQL statement."""

        return self._call_api(system_prompt, user_prompt)

    def diagnose_error(
        self,
        error_message: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Diagnose an error and suggest fixes.
        """
        system_prompt = """You are a data engineering troubleshooter.
Analyze the error and context, then provide diagnosis in JSON format:
{
    "error_type": "type of error",
    "root_cause": "likely cause",
    "suggested_fixes": ["list of potential fixes"],
    "preventive_measures": ["how to prevent this in future"]
}
Only respond with valid JSON."""

        user_prompt = f"""Diagnose this error:

Error Message:
{error_message}

Context:
{json.dumps(_make_json_serializable(context), indent=2)}

Provide your diagnosis in the specified JSON format."""

        response = self._call_api(system_prompt, user_prompt)

        try:
            return json.loads(self._extract_json(response))
        except json.JSONDecodeError:
            return {"raw_diagnosis": response}

    def reason_about_pipeline(
        self,
        task_description: str,
        available_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Reason about how to execute an ETL pipeline.
        Returns a structured plan with reasoning.
        """
        system_prompt = """You are an intelligent ETL pipeline planner.
Given a task and available data, create an execution plan with reasoning.
Respond in JSON format:
{
    "understanding": "Your understanding of the task",
    "data_assessment": "Assessment of the input data",
    "steps": [
        {
            "step": 1,
            "action": "action description",
            "reasoning": "why this step is needed",
            "expected_outcome": "what this achieves"
        }
    ],
    "potential_challenges": ["challenges to watch for"],
    "success_criteria": ["how to measure success"]
}
Only respond with valid JSON."""

        user_prompt = f"""Plan this ETL task:

Task: {task_description}

Available Data:
{json.dumps(_make_json_serializable(available_data), indent=2)}

Create a detailed execution plan with your reasoning."""

        response = self._call_api(system_prompt, user_prompt)

        try:
            return json.loads(self._extract_json(response))
        except json.JSONDecodeError:
            return {"raw_plan": response}

    def _extract_json(self, text: str) -> str:
        """Extract JSON from text that might contain markdown code blocks."""
        # Try to find JSON in code blocks
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end > start:
                return text[start:end].strip()

        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                return text[start:end].strip()

        # Try to find JSON array or object directly
        text = text.strip()
        if text.startswith("[") or text.startswith("{"):
            return text

        # Return as-is if no JSON structure found
        return text

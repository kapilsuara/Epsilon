"""
GenAI-powered Transformer.
Uses Claude to intelligently infer required transformations.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from core.interfaces import SchemaInfo, TransformationResult
from core.llm_client import LLMClient
from .base import BaseTransformer


def _sanitize_for_json(obj: Any) -> Any:
    """Convert numpy types and complex objects to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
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


class GenAITransformer(BaseTransformer):
    """
    Transformer that uses GenAI to analyze data and recommend transformations.
    Extends BaseTransformer with LLM-powered decision making.
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialize GenAI transformer.

        Args:
            llm_client: Optional LLM client instance. Creates new one if not provided.
        """
        super().__init__()
        self.llm_client = llm_client or LLMClient()
        logger.info("GenAITransformer initialized with LLM support")

    def infer_transformations(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo
    ) -> List[Dict[str, Any]]:
        """
        Use GenAI to infer required transformations based on data analysis.
        This is where the LLM reasoning happens.
        """
        logger.info("Using GenAI to infer transformations")

        # Prepare schema info for LLM
        schema_dict = schema.to_dict()

        # Add data quality insights
        quality_report = self.validate_data(data)
        schema_dict["quality_issues"] = quality_report.issues
        schema_dict["quality_level"] = quality_report.quality_level.value

        # Add sample data for context (sanitized for JSON)
        schema_dict["sample_data"] = _sanitize_for_json(data.head(5).to_dict(orient="records"))

        # Sanitize entire schema dict for JSON serialization
        schema_dict = _sanitize_for_json(schema_dict)

        # Get transformations from LLM
        transformations = self.llm_client.plan_transformations(schema_dict)

        logger.info(f"GenAI recommended {len(transformations)} transformations")
        for t in transformations:
            logger.debug(f"  - {t.get('operation')} on {t.get('column')}: {t.get('reason')}")

        return transformations

    def transform_with_reasoning(
        self,
        data: pd.DataFrame,
        schema: SchemaInfo,
        custom_requirements: Optional[str] = None
    ) -> tuple[TransformationResult, Dict[str, Any]]:
        """
        Transform data with GenAI reasoning and explanation.

        Returns both the transformation result and the reasoning behind decisions.
        """
        logger.info("Starting transformation with GenAI reasoning")

        # Step 1: Analyze schema with GenAI
        schema_dict = schema.to_dict()
        schema_dict["sample_data"] = data.head(5).to_dict(orient="records")
        schema_dict = _sanitize_for_json(schema_dict)

        analysis = self.llm_client.analyze_schema(schema_dict)
        logger.info(f"Schema analysis complete: Quality score {analysis.get('data_quality_score', 'N/A')}")

        # Step 2: Plan transformations
        target_requirements = None
        if custom_requirements:
            target_requirements = {"custom_requirements": custom_requirements}

        transformations = self.llm_client.plan_transformations(
            schema_dict,
            target_requirements
        )

        # Step 3: Apply transformations
        result = self.transform(data, schema, transformations)

        # Step 4: Compile reasoning
        reasoning = {
            "schema_analysis": analysis,
            "planned_transformations": transformations,
            "applied_transformations": result.transformations_applied,
            "quality_before": schema_dict.get("quality_level", "unknown"),
            "quality_after": result.quality_report.quality_level.value if result.quality_report else "unknown",
            "errors_encountered": result.errors,
        }

        return result, reasoning

    def suggest_fixes_for_issues(
        self,
        data: pd.DataFrame,
        issues: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Ask GenAI to suggest fixes for specific data quality issues.
        """
        if not issues:
            return []

        prompt_context = {
            "issues": issues,
            "columns": list(data.columns),
            "sample_data": data.head(3).to_dict(orient="records"),
        }

        # Use LLM to diagnose and suggest fixes
        diagnosis = self.llm_client.diagnose_error(
            error_message=f"Data quality issues found: {len(issues)} problems",
            context=prompt_context
        )

        # Convert diagnosis to transformation operations
        suggested_fixes = []
        for fix in diagnosis.get("suggested_fixes", []):
            # Try to parse fix into transformation format
            suggested_fixes.append({
                "operation": "manual_review",
                "description": fix,
                "requires_human_decision": True,
            })

        return suggested_fixes

    def explain_transformation(
        self,
        transformation: Dict[str, Any],
        before_data: pd.DataFrame,
        after_data: pd.DataFrame
    ) -> str:
        """
        Generate a human-readable explanation of what a transformation did.
        """
        operation = transformation.get("operation", "unknown")
        column = transformation.get("column", "all")
        reason = transformation.get("reason", "")

        # Calculate impact
        rows_before = len(before_data)
        rows_after = len(after_data)
        cols_before = len(before_data.columns)
        cols_after = len(after_data.columns)

        explanation = f"""
Transformation: {operation}
Target: {column}
Reason: {reason}

Impact:
- Rows: {rows_before} → {rows_after} ({rows_after - rows_before:+d})
- Columns: {cols_before} → {cols_after} ({cols_after - cols_before:+d})
"""

        if column and column in before_data.columns and column in after_data.columns:
            null_before = before_data[column].isna().sum()
            null_after = after_data[column].isna().sum()
            explanation += f"- Nulls in '{column}': {null_before} → {null_after}\n"

        return explanation.strip()

    def create_transformation_report(
        self,
        result: TransformationResult,
        reasoning: Dict[str, Any]
    ) -> str:
        """
        Create a comprehensive report of the transformation process.
        """
        report = """
═══════════════════════════════════════════════════════════════
                    TRANSFORMATION REPORT
═══════════════════════════════════════════════════════════════

📊 SCHEMA ANALYSIS
"""
        analysis = reasoning.get("schema_analysis", {})
        report += f"Summary: {analysis.get('summary', 'N/A')}\n"
        report += f"Quality Score: {analysis.get('data_quality_score', 'N/A')}/100\n\n"

        report += "📋 PLANNED TRANSFORMATIONS\n"
        for i, t in enumerate(reasoning.get("planned_transformations", []), 1):
            report += f"  {i}. {t.get('operation')} on {t.get('column', 'all')}\n"
            report += f"     Reason: {t.get('reason', 'N/A')}\n"

        report += "\n✅ APPLIED TRANSFORMATIONS\n"
        for t in result.transformations_applied:
            report += f"  • {t}\n"

        if result.errors:
            report += "\n⚠️ ERRORS\n"
            for e in result.errors:
                report += f"  • {e}\n"

        report += f"\n📈 QUALITY ASSESSMENT\n"
        report += f"Before: {reasoning.get('quality_before', 'N/A')}\n"
        report += f"After: {reasoning.get('quality_after', 'N/A')}\n"

        if result.quality_report:
            report += f"Final row count: {result.quality_report.total_rows}\n"
            if result.quality_report.recommendations:
                report += "\nRecommendations:\n"
                for rec in result.quality_report.recommendations:
                    report += f"  • {rec}\n"

        report += "\n═══════════════════════════════════════════════════════════════\n"

        return report

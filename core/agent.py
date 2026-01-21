"""
GenAI ETL Agent - The intelligent orchestrator.
This is the core agent that reasons, plans, and orchestrates ETL operations.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from enum import Enum
import time

import pandas as pd
from loguru import logger

from .interfaces import (
    DataExtractor,
    DataSourceType,
    SchemaInfo,
    ETLResult,
    DataQualityLevel,
)
from .llm_client import LLMClient
from extractors import CSVExtractor, JSONExtractor, APIExtractor, PublicDataExtractor
from transformers import GenAITransformer
from loaders import PostgresLoader


class AgentState(Enum):
    """States of the ETL Agent."""
    IDLE = "idle"
    PLANNING = "planning"
    EXTRACTING = "extracting"
    ANALYZING = "analyzing"
    TRANSFORMING = "transforming"
    LOADING = "loading"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentThought:
    """Represents a single thought/reasoning step of the agent."""
    step: int
    state: AgentState
    action: str
    reasoning: str
    result: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class PipelineConfig:
    """Configuration for an ETL pipeline."""
    source_type: DataSourceType
    source_config: Dict[str, Any]
    target_table: str
    transformations: Optional[List[Dict[str, Any]]] = None
    custom_requirements: Optional[str] = None


class GenAIETLAgent:
    """
    Intelligent ETL Agent that uses GenAI for reasoning and decision-making.

    This agent can:
    - Understand data schemas automatically
    - Plan ETL operations based on data analysis
    - Execute transformations intelligently
    - Handle errors with GenAI-powered diagnostics
    - Provide reasoning for all decisions
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        loader: Optional[PostgresLoader] = None,
        verbose: bool = True
    ):
        """
        Initialize the GenAI ETL Agent.

        Args:
            llm_client: LLM client for AI operations
            loader: Data loader for target database
            verbose: Whether to log detailed reasoning
        """
        self.llm_client = llm_client or LLMClient()
        self.loader = loader or PostgresLoader()
        self.transformer = GenAITransformer(self.llm_client)
        self.verbose = verbose

        self.state = AgentState.IDLE
        self.thoughts: List[AgentThought] = []
        self.current_step = 0

        logger.info("GenAI ETL Agent initialized")

    def _add_thought(
        self,
        action: str,
        reasoning: str,
        result: Optional[str] = None
    ) -> None:
        """Record a reasoning step."""
        self.current_step += 1
        thought = AgentThought(
            step=self.current_step,
            state=self.state,
            action=action,
            reasoning=reasoning,
            result=result,
        )
        self.thoughts.append(thought)

        if self.verbose:
            logger.info(f"[Step {self.current_step}] {action}")
            logger.info(f"  Reasoning: {reasoning}")
            if result:
                logger.info(f"  Result: {result}")

    def plan_pipeline(
        self,
        task_description: str,
        source_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Use GenAI to plan the ETL pipeline.

        Args:
            task_description: Description of what needs to be done
            source_info: Information about the data source

        Returns:
            Execution plan with reasoning
        """
        self.state = AgentState.PLANNING
        self._add_thought(
            action="Starting pipeline planning",
            reasoning=f"User requested: {task_description}. Need to analyze source and create execution plan.",
        )

        # Use LLM to reason about the pipeline
        plan = self.llm_client.reason_about_pipeline(task_description, source_info)

        self._add_thought(
            action="Pipeline plan created",
            reasoning=plan.get("understanding", "Plan created based on task analysis"),
            result=f"{len(plan.get('steps', []))} steps identified",
        )

        return plan

    def create_extractor(self, config: PipelineConfig) -> DataExtractor:
        """
        Create appropriate extractor based on configuration.
        Uses Factory pattern for extractor creation.
        """
        self._add_thought(
            action=f"Creating extractor for {config.source_type.value}",
            reasoning="Selecting appropriate extractor based on source type",
        )

        source_config = config.source_config

        if config.source_type == DataSourceType.CSV:
            return CSVExtractor(
                file_path=source_config["file_path"],
                delimiter=source_config.get("delimiter", ","),
                encoding=source_config.get("encoding", "utf-8"),
            )
        elif config.source_type == DataSourceType.JSON:
            return JSONExtractor(
                file_path=source_config["file_path"],
                record_path=source_config.get("record_path"),
                encoding=source_config.get("encoding", "utf-8"),
            )
        elif config.source_type == DataSourceType.API:
            return APIExtractor(
                base_url=source_config["base_url"],
                endpoint=source_config.get("endpoint", ""),
                headers=source_config.get("headers"),
                params=source_config.get("params"),
                data_path=source_config.get("data_path"),
                pagination=source_config.get("pagination"),
            )
        elif config.source_type == DataSourceType.PUBLIC_DATASET:
            from extractors.public_data_extractor import PublicDataSource
            return PublicDataExtractor(
                data_source=PublicDataSource(source_config["source"]),
                custom_params=source_config.get("params"),
            )
        else:
            raise ValueError(f"Unsupported source type: {config.source_type}")

    def run_pipeline(self, config: PipelineConfig) -> ETLResult:
        """
        Execute a complete ETL pipeline with GenAI-powered decision making.

        Args:
            config: Pipeline configuration

        Returns:
            ETLResult with details of the execution
        """
        start_time = time.time()
        self.thoughts = []
        self.current_step = 0
        errors = []
        reasoning_log = []

        try:
            # ==================== EXTRACT ====================
            self.state = AgentState.EXTRACTING
            self._add_thought(
                action="Starting extraction phase",
                reasoning=f"Extracting data from {config.source_type.value} source",
            )

            extractor = self.create_extractor(config)

            if not extractor.validate_source():
                raise ValueError(f"Source validation failed for {config.source_type.value}")

            data = extractor.extract()
            rows_extracted = len(data)

            self._add_thought(
                action="Extraction complete",
                reasoning=f"Successfully extracted data from source",
                result=f"{rows_extracted} rows, {len(data.columns)} columns",
            )
            reasoning_log.append(f"Extracted {rows_extracted} rows from {config.source_type.value}")

            # ==================== ANALYZE ====================
            self.state = AgentState.ANALYZING
            self._add_thought(
                action="Analyzing schema",
                reasoning="Need to understand data structure before transformation",
            )

            schema = extractor.get_schema()

            # Use GenAI to analyze the schema
            schema_analysis = self.llm_client.analyze_schema(schema.to_dict())

            self._add_thought(
                action="Schema analysis complete",
                reasoning=f"GenAI analyzed the data structure",
                result=f"Quality score: {schema_analysis.get('data_quality_score', 'N/A')}/100",
            )
            reasoning_log.append(f"Schema analysis: {schema_analysis.get('summary', 'Completed')}")

            # ==================== TRANSFORM ====================
            self.state = AgentState.TRANSFORMING
            self._add_thought(
                action="Planning transformations",
                reasoning="Using GenAI to determine required data transformations",
            )

            # Get transformations - either from config or inferred by GenAI
            if config.transformations:
                transformations = config.transformations
                self._add_thought(
                    action="Using provided transformations",
                    reasoning="User specified transformations in config",
                    result=f"{len(transformations)} transformations specified",
                )
            else:
                transformations = self.transformer.infer_transformations(data, schema)
                self._add_thought(
                    action="GenAI inferred transformations",
                    reasoning="No transformations specified, using AI to determine needed operations",
                    result=f"{len(transformations)} transformations recommended",
                )

            # Apply transformations
            transform_result = self.transformer.transform(data, schema, transformations)

            if transform_result.errors:
                for error in transform_result.errors:
                    errors.append(f"Transform error: {error}")
                    self._add_thought(
                        action="Transformation error",
                        reasoning="Error occurred during transformation",
                        result=error,
                    )

            transformed_data = transform_result.data
            rows_transformed = len(transformed_data)

            self._add_thought(
                action="Transformation complete",
                reasoning="All transformations applied successfully",
                result=f"{rows_transformed} rows after transformation, {len(transform_result.transformations_applied)} operations applied",
            )
            reasoning_log.extend([f"Applied: {t}" for t in transform_result.transformations_applied])

            # ==================== LOAD ====================
            self.state = AgentState.LOADING
            self._add_thought(
                action="Starting load phase",
                reasoning=f"Loading transformed data to PostgreSQL table: {config.target_table}",
            )

            # Validate database connection
            if not self.loader.validate_connection():
                raise ConnectionError("Failed to connect to PostgreSQL database")

            # Load data
            rows_loaded = self.loader.load(
                data=transformed_data,
                table_name=config.target_table,
                if_exists="replace",
            )

            self._add_thought(
                action="Load complete",
                reasoning="Data successfully loaded to PostgreSQL",
                result=f"{rows_loaded} rows loaded to {config.target_table}",
            )
            reasoning_log.append(f"Loaded {rows_loaded} rows to {config.target_table}")

            # ==================== COMPLETE ====================
            self.state = AgentState.COMPLETED
            elapsed_time = time.time() - start_time

            self._add_thought(
                action="Pipeline completed successfully",
                reasoning=f"All ETL steps completed in {elapsed_time:.2f} seconds",
                result=f"E:{rows_extracted} → T:{rows_transformed} → L:{rows_loaded}",
            )

            return ETLResult(
                success=True,
                source_name=extractor.source_name,
                source_type=config.source_type,
                rows_extracted=rows_extracted,
                rows_transformed=rows_transformed,
                rows_loaded=rows_loaded,
                target_table=config.target_table,
                schema_info=schema,
                quality_report=transform_result.quality_report,
                transformations=transform_result.transformations_applied,
                errors=errors,
                agent_reasoning=reasoning_log,
            )

        except Exception as e:
            self.state = AgentState.FAILED
            error_msg = str(e)
            errors.append(error_msg)

            # Use GenAI to diagnose the error
            self._add_thought(
                action="Pipeline failed",
                reasoning="Attempting to diagnose error with GenAI",
                result=error_msg,
            )

            diagnosis = self.llm_client.diagnose_error(
                error_message=error_msg,
                context={"source_type": config.source_type.value, "target_table": config.target_table},
            )

            reasoning_log.append(f"Error: {error_msg}")
            reasoning_log.append(f"Diagnosis: {diagnosis.get('root_cause', 'Unknown')}")

            return ETLResult(
                success=False,
                source_name="unknown",
                source_type=config.source_type,
                rows_extracted=0,
                rows_transformed=0,
                rows_loaded=0,
                target_table=config.target_table,
                errors=errors,
                agent_reasoning=reasoning_log,
            )

    def run_multiple_pipelines(
        self,
        configs: List[PipelineConfig]
    ) -> List[ETLResult]:
        """
        Run multiple ETL pipelines sequentially.

        Args:
            configs: List of pipeline configurations

        Returns:
            List of ETL results
        """
        results = []

        logger.info(f"Running {len(configs)} pipelines")

        for i, config in enumerate(configs, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Pipeline {i}/{len(configs)}: {config.source_type.value} → {config.target_table}")
            logger.info(f"{'='*60}")

            result = self.run_pipeline(config)
            results.append(result)

            status = "✓" if result.success else "✗"
            logger.info(f"Pipeline {i} {status}: {result.rows_loaded} rows loaded")

        # Summary
        successful = sum(1 for r in results if r.success)
        total_rows = sum(r.rows_loaded for r in results)

        logger.info(f"\n{'='*60}")
        logger.info(f"SUMMARY: {successful}/{len(configs)} pipelines successful")
        logger.info(f"Total rows loaded: {total_rows}")
        logger.info(f"{'='*60}")

        return results

    def get_reasoning_report(self) -> str:
        """Generate a detailed report of agent's reasoning."""
        report = "\n" + "=" * 70 + "\n"
        report += "                    AGENT REASONING REPORT\n"
        report += "=" * 70 + "\n\n"

        for thought in self.thoughts:
            report += f"Step {thought.step} [{thought.state.value.upper()}]\n"
            report += f"  Action: {thought.action}\n"
            report += f"  Reasoning: {thought.reasoning}\n"
            if thought.result:
                report += f"  Result: {thought.result}\n"
            report += "\n"

        report += "=" * 70 + "\n"
        return report

    def explain_decision(self, decision_type: str) -> str:
        """
        Get explanation for a specific type of decision made by the agent.
        """
        relevant_thoughts = [
            t for t in self.thoughts
            if decision_type.lower() in t.action.lower()
        ]

        if not relevant_thoughts:
            return f"No decisions found related to '{decision_type}'"

        explanation = f"Decisions related to '{decision_type}':\n\n"
        for thought in relevant_thoughts:
            explanation += f"- {thought.action}\n"
            explanation += f"  Reasoning: {thought.reasoning}\n"
            if thought.result:
                explanation += f"  Outcome: {thought.result}\n"
            explanation += "\n"

        return explanation

#!/usr/bin/env python3
"""
GenAI ETL Agent - Main Entry Point

This script demonstrates the GenAI-powered ETL agent processing data from
three different sources and loading them into PostgreSQL.

Sources:
1. CSV file (sample_sales.csv) - Local sales data
2. JSON file (sample_employees.json) - Employee data with nested structure
3. Public API (JSONPlaceholder) - Posts data from public API

Target: PostgreSQL database
"""
import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from loguru import logger

from config.settings import get_settings
from core.agent import GenAIETLAgent, PipelineConfig
from core.interfaces import DataSourceType
from core.llm_client import LLMClient
from extractors.public_data_extractor import PublicDataSource
from loaders import PostgresLoader


def setup_logging():
    """Configure logging for the application."""
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
        level="INFO",
    )
    logger.add(
        "logs/etl_agent.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )


def create_pipeline_configs() -> list[PipelineConfig]:
    """
    Create pipeline configurations for all three data sources.
    """
    data_dir = project_root / "data"

    configs = [
        # Pipeline 1: CSV Sales Data
        PipelineConfig(
            source_type=DataSourceType.CSV,
            source_config={
                "file_path": str(data_dir / "sample_sales.csv"),
                "delimiter": ",",
                "encoding": "utf-8",
            },
            target_table="sales_data",
            custom_requirements="Clean the data, ensure email validation, standardize status values",
        ),

        # Pipeline 2: JSON Employee Data
        PipelineConfig(
            source_type=DataSourceType.JSON,
            source_config={
                "file_path": str(data_dir / "sample_employees.json"),
                "record_path": ["employees"],
                "encoding": "utf-8",
            },
            target_table="employee_data",
            custom_requirements="Flatten nested structures, convert salary to proper numeric type",
        ),

        # Pipeline 3: Public API Data (JSONPlaceholder Posts)
        PipelineConfig(
            source_type=DataSourceType.PUBLIC_DATASET,
            source_config={
                "source": "json_placeholder",
                "params": {},
            },
            target_table="api_posts_data",
            custom_requirements="Clean text fields, validate IDs are unique",
        ),
    ]

    return configs


def run_demo():
    """
    Run the complete demo showcasing all three pipelines.
    """
    print("\n" + "=" * 70)
    print("        GenAI ETL Agent - Interview Assignment Demo")
    print("=" * 70)
    print("\nThis demo will process data from THREE sources:")
    print("  1. CSV file (Sales Data)")
    print("  2. JSON file (Employee Data)")
    print("  3. Public API (JSONPlaceholder Posts)")
    print("\nTarget: PostgreSQL Database")
    print("=" * 70 + "\n")

    # Setup
    setup_logging()
    settings = get_settings()

    # Initialize components
    logger.info("Initializing GenAI ETL Agent...")

    try:
        llm_client = LLMClient()
        loader = PostgresLoader()

        # Validate database connection
        logger.info("Validating PostgreSQL connection...")
        if not loader.validate_connection():
            logger.error("Failed to connect to PostgreSQL. Please check your credentials.")
            logger.error(f"Connection details: {settings.postgres.host}:{settings.postgres.port}/{settings.postgres.database}")
            return

        logger.info("PostgreSQL connection successful!")

        # Create the agent
        agent = GenAIETLAgent(llm_client=llm_client, loader=loader, verbose=True)

        # Create pipeline configurations
        configs = create_pipeline_configs()

        # Run all pipelines
        logger.info(f"\nStarting ETL processing for {len(configs)} pipelines...\n")
        results = agent.run_multiple_pipelines(configs)

        # Print detailed results
        print("\n" + "=" * 70)
        print("                    EXECUTION RESULTS")
        print("=" * 70)

        for i, result in enumerate(results, 1):
            status = "✓ SUCCESS" if result.success else "✗ FAILED"
            print(f"\nPipeline {i}: {result.source_type.value} → {result.target_table}")
            print(f"  Status: {status}")
            print(f"  Rows: Extracted={result.rows_extracted}, Transformed={result.rows_transformed}, Loaded={result.rows_loaded}")

            if result.transformations:
                print(f"  Transformations applied: {len(result.transformations)}")
                for t in result.transformations[:3]:
                    print(f"    - {t}")
                if len(result.transformations) > 3:
                    print(f"    ... and {len(result.transformations) - 3} more")

            if result.errors:
                print(f"  Errors: {len(result.errors)}")
                for e in result.errors[:2]:
                    print(f"    - {e}")

            if result.agent_reasoning:
                print(f"  Agent reasoning steps: {len(result.agent_reasoning)}")

        # Print agent reasoning report
        print("\n" + agent.get_reasoning_report())

        # Show loaded tables
        print("\n" + "=" * 70)
        print("                    LOADED TABLES")
        print("=" * 70)

        tables = loader.list_tables()
        for table in tables:
            if table in ["sales_data", "employee_data", "api_posts_data"]:
                info = loader.get_table_info(table)
                print(f"\nTable: {table}")
                print(f"  Rows: {info.get('row_count', 'N/A')}")
                print(f"  Columns: {len(info.get('columns', []))}")

                # Show sample data
                sample = loader.get_sample_data(table, limit=3)
                if not sample.empty:
                    print(f"  Sample (first 3 rows):")
                    print(sample.to_string(index=False, max_cols=5))

        print("\n" + "=" * 70)
        print("                    DEMO COMPLETE")
        print("=" * 70)

        # Cleanup
        loader.close()

    except Exception as e:
        logger.error(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


def run_single_pipeline(pipeline_type: str):
    """
    Run a single pipeline by type (csv, json, or api).
    """
    setup_logging()
    settings = get_settings()

    llm_client = LLMClient()
    loader = PostgresLoader()

    if not loader.validate_connection():
        logger.error("Failed to connect to PostgreSQL")
        return

    agent = GenAIETLAgent(llm_client=llm_client, loader=loader, verbose=True)

    data_dir = project_root / "data"

    if pipeline_type == "csv":
        config = PipelineConfig(
            source_type=DataSourceType.CSV,
            source_config={
                "file_path": str(data_dir / "sample_sales.csv"),
            },
            target_table="sales_data",
        )
    elif pipeline_type == "json":
        config = PipelineConfig(
            source_type=DataSourceType.JSON,
            source_config={
                "file_path": str(data_dir / "sample_employees.json"),
                "record_path": ["employees"],
            },
            target_table="employee_data",
        )
    elif pipeline_type == "api":
        config = PipelineConfig(
            source_type=DataSourceType.PUBLIC_DATASET,
            source_config={
                "source": "json_placeholder",
            },
            target_table="api_posts_data",
        )
    else:
        logger.error(f"Unknown pipeline type: {pipeline_type}")
        return

    result = agent.run_pipeline(config)

    print("\n" + agent.get_reasoning_report())
    print(f"\nResult: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"Rows loaded: {result.rows_loaded}")

    loader.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GenAI ETL Agent Demo")
    parser.add_argument(
        "--pipeline",
        choices=["all", "csv", "json", "api"],
        default="all",
        help="Which pipeline to run (default: all)",
    )

    args = parser.parse_args()

    if args.pipeline == "all":
        run_demo()
    else:
        run_single_pipeline(args.pipeline)

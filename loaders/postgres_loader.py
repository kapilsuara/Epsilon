"""
PostgreSQL Loader implementation.
Single Responsibility: Only handles loading data to PostgreSQL.
"""
from typing import Any, Dict, List, Optional

import pandas as pd
import psycopg2
from psycopg2 import sql
from sqlalchemy import create_engine, text
from loguru import logger

from core.interfaces import SchemaInfo
from config.settings import get_settings, PostgresSettings
from .base import BaseLoader


class PostgresLoader(BaseLoader):
    """
    Loader for PostgreSQL database.
    Uses SQLAlchemy for DataFrame loading and psycopg2 for DDL operations.
    """

    def __init__(
        self,
        settings: Optional[PostgresSettings] = None,
        schema: str = "genai_etl"
    ):
        """
        Initialize PostgreSQL loader.

        Args:
            settings: PostgreSQL connection settings
            schema: Database schema to use (default: genai_etl)
        """
        self.settings = settings or get_settings().postgres
        self.schema = schema
        self._engine = None

        super().__init__(target_name=f"postgresql://{self.settings.host}/{self.settings.database}")

        # Create schema if it doesn't exist
        self._ensure_schema_exists()

    def _ensure_schema_exists(self) -> None:
        """Create the schema if it doesn't exist."""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                            sql.Identifier(self.schema)
                        )
                    )
                conn.commit()
                logger.info(f"Schema '{self.schema}' is ready")
        except Exception as e:
            logger.warning(f"Could not create schema '{self.schema}': {e}")

    @property
    def engine(self):
        """Lazy initialization of SQLAlchemy engine."""
        if self._engine is None:
            self._engine = create_engine(self.settings.connection_url)
            logger.debug(f"Created SQLAlchemy engine for {self.settings.host}")
        return self._engine

    def _get_connection(self):
        """Get a psycopg2 connection for DDL operations."""
        return psycopg2.connect(
            host=self.settings.host,
            port=self.settings.port,
            database=self.settings.database,
            user=self.settings.user,
            password=self.settings.password,
        )

    def validate_connection(self) -> bool:
        """Validate connection to PostgreSQL."""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    result = cur.fetchone()
                    if result and result[0] == 1:
                        logger.info(f"PostgreSQL connection validated: {self.settings.host}")
                        return True
            return False
        except Exception as e:
            logger.error(f"PostgreSQL connection failed: {e}")
            return False

    def table_exists(self, table_name: str) -> bool:
        """Check if table exists in the database."""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT EXISTS (
                            SELECT FROM information_schema.tables
                            WHERE table_schema = %s
                            AND table_name = %s
                        )
                    """, (self.schema, table_name))
                    result = cur.fetchone()
                    return result[0] if result else False
        except Exception as e:
            logger.error(f"Error checking table existence: {e}")
            return False

    def load(
        self,
        data: pd.DataFrame,
        table_name: str,
        if_exists: str = "replace"
    ) -> int:
        """
        Load DataFrame to PostgreSQL table.

        Args:
            data: DataFrame to load
            table_name: Target table name
            if_exists: How to handle existing table ('fail', 'replace', 'append')

        Returns:
            Number of rows loaded
        """
        if data.empty:
            logger.warning(f"Empty DataFrame, nothing to load to {table_name}")
            return 0

        # Prepare data for loading
        prepared_data = self.prepare_data_for_load(data, schema=None)

        # Sanitize table name
        safe_table_name = self._sanitize_column_name(table_name)

        logger.info(f"Loading {len(prepared_data)} rows to {self.schema}.{safe_table_name}")

        try:
            # Use SQLAlchemy to load data
            rows_loaded = prepared_data.to_sql(
                name=safe_table_name,
                con=self.engine,
                schema=self.schema,
                if_exists=if_exists,
                index=False,
                method="multi",
                chunksize=1000,
            )

            # to_sql returns None, get actual count
            actual_rows = len(prepared_data)
            logger.info(f"Successfully loaded {actual_rows} rows to {safe_table_name}")

            return actual_rows

        except Exception as e:
            logger.error(f"Error loading data to {safe_table_name}: {e}")
            raise

    def create_table_from_schema(
        self,
        schema: SchemaInfo,
        table_name: str
    ) -> bool:
        """
        Create table based on SchemaInfo.
        Uses inferred SQL types from the schema.
        """
        safe_table_name = self._sanitize_column_name(table_name)

        # Build column definitions
        columns = []
        for col_info in schema.columns:
            col_name = self._sanitize_column_name(col_info.name)
            sql_type = self.infer_sql_type(col_info.dtype, col_info.sample_values)
            nullable = "NULL" if col_info.nullable else "NOT NULL"
            columns.append(f'"{col_name}" {sql_type} {nullable}')

        # Build CREATE TABLE statement
        create_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.schema}."{safe_table_name}" (
                {', '.join(columns)}
            )
        """

        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(create_sql)
                conn.commit()

            logger.info(f"Created table {self.schema}.{safe_table_name}")
            return True

        except Exception as e:
            logger.error(f"Error creating table {safe_table_name}: {e}")
            return False

    def drop_table(self, table_name: str, cascade: bool = False) -> bool:
        """Drop a table from the database."""
        safe_table_name = self._sanitize_column_name(table_name)
        cascade_sql = "CASCADE" if cascade else ""

        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f'DROP TABLE IF EXISTS {self.schema}."{safe_table_name}" {cascade_sql}')
                conn.commit()

            logger.info(f"Dropped table {self.schema}.{safe_table_name}")
            return True

        except Exception as e:
            logger.error(f"Error dropping table {safe_table_name}: {e}")
            return False

    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """Get information about a table."""
        safe_table_name = self._sanitize_column_name(table_name)

        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    # Get column info
                    cur.execute("""
                        SELECT column_name, data_type, is_nullable, column_default
                        FROM information_schema.columns
                        WHERE table_schema = %s AND table_name = %s
                        ORDER BY ordinal_position
                    """, (self.schema, safe_table_name))
                    columns = cur.fetchall()

                    # Get row count
                    cur.execute(f'SELECT COUNT(*) FROM {self.schema}."{safe_table_name}"')
                    row_count = cur.fetchone()[0]

            return {
                "table_name": safe_table_name,
                "schema": self.schema,
                "columns": [
                    {
                        "name": col[0],
                        "type": col[1],
                        "nullable": col[2] == "YES",
                        "default": col[3],
                    }
                    for col in columns
                ],
                "row_count": row_count,
            }

        except Exception as e:
            logger.error(f"Error getting table info for {safe_table_name}: {e}")
            return {}

    def execute_query(self, query: str, params: tuple = None) -> List[Dict]:
        """Execute a SQL query and return results as list of dicts."""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, params)
                    if cur.description:
                        columns = [desc[0] for desc in cur.description]
                        rows = cur.fetchall()
                        return [dict(zip(columns, row)) for row in rows]
                    return []

        except Exception as e:
            logger.error(f"Error executing query: {e}")
            raise

    def get_sample_data(self, table_name: str, limit: int = 5) -> pd.DataFrame:
        """Get sample data from a table."""
        safe_table_name = self._sanitize_column_name(table_name)

        try:
            query = f'SELECT * FROM {self.schema}."{safe_table_name}" LIMIT {limit}'
            return pd.read_sql(query, self.engine)

        except Exception as e:
            logger.error(f"Error getting sample data from {safe_table_name}: {e}")
            return pd.DataFrame()

    def list_tables(self) -> List[str]:
        """List all tables in the schema."""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT table_name
                        FROM information_schema.tables
                        WHERE table_schema = %s
                        ORDER BY table_name
                    """, (self.schema,))
                    return [row[0] for row in cur.fetchall()]

        except Exception as e:
            logger.error(f"Error listing tables: {e}")
            return []

    def close(self):
        """Close database connections."""
        if self._engine:
            self._engine.dispose()
            self._engine = None
            logger.debug("PostgreSQL connections closed")

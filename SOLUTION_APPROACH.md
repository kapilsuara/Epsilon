# Solution Approach & Architecture
## GenAI Agent-Driven ETL Pipeline

---

## 1. Executive Summary

This document describes the design of an **intelligent ETL agent** that uses GenAI (Large Language Models) to plan, reason, and orchestrate data pipelines. Unlike traditional rule-based ETL systems, this agent can:

- Automatically understand new data schemas
- Intelligently decide required transformations
- Explain its reasoning at every step
- Adapt to changes without manual reconfiguration

---

## 2. Problem Analysis

### Traditional ETL Challenges
| Challenge | Traditional Approach | Limitation |
|-----------|---------------------|------------|
| Schema understanding | Manual config files | Breaks on schema changes |
| Transformation rules | Hardcoded logic | Requires developer for changes |
| Error handling | If-else chains | Can't handle novel errors |
| New data sources | Significant rework | Slow time-to-value |

### GenAI Opportunity
LLMs can **reason about data** the way a human data engineer would:
- "This column looks like an email, I should validate the format"
- "There are 15% nulls here - let me decide the best fill strategy"
- "This error suggests a connection issue, not a data problem"

---

## 3. Architecture Overview

### High-Level Design

```
                         ┌─────────────────────┐
                         │   User / Trigger    │
                         └──────────┬──────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────┐
│                        GenAI ETL Agent                            │
│                                                                   │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐   │
│  │   Planner   │───▶│  Reasoner   │───▶│    Orchestrator     │   │
│  │   (Claude)  │    │  (Claude)   │    │    (Python)         │   │
│  └─────────────┘    └─────────────┘    └─────────────────────┘   │
│         │                  │                      │               │
│         ▼                  ▼                      ▼               │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐   │
│  │   Schema    │    │   Quality   │    │   Tool Execution    │   │
│  │  Analysis   │    │ Assessment  │    │   (E → T → L)       │   │
│  └─────────────┘    └─────────────┘    └─────────────────────┘   │
└───────────────────────────────────────────────────────────────────┘
         │                    │                      │
         ▼                    ▼                      ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────────────┐
│ Data Source │      │  Transform  │      │       Target        │
│ CSV/JSON/API│      │   Rules     │      │     PostgreSQL      │
└─────────────┘      └─────────────┘      └─────────────────────┘
```

### Component Breakdown

| Component | Responsibility | Technology |
|-----------|---------------|------------|
| **GenAIETLAgent** | Orchestrates pipeline, maintains state | Python class |
| **LLMClient** | Interfaces with Claude API | Anthropic SDK |
| **Extractors** | Pull data from sources | Pandas, Requests |
| **GenAITransformer** | AI-powered data cleaning | Pandas + Claude |
| **PostgresLoader** | Load to database | SQLAlchemy |

---

## 4. Role of GenAI / LLMs

### 4.1 Schema Analysis
**Input**: Raw data sample + column statistics
**LLM Task**: Understand data structure, identify types, flag issues

```python
# Example LLM prompt
"Analyze this schema and provide insights:
- Column: 'order_date', dtype: object, nulls: 5%, sample: ['2024-01-15', '2024-02-20']
- Column: 'amount', dtype: float64, nulls: 0%, sample: [150.00, 299.99]

Provide: data types, quality issues, recommendations"
```

**Output**:
```json
{
  "summary": "Sales order data with dates and monetary values",
  "data_quality_score": 85,
  "recommendations": ["Convert order_date to datetime", "Validate amount > 0"]
}
```

### 4.2 Transformation Planning
**Input**: Schema analysis + quality issues
**LLM Task**: Decide which transformations to apply

```python
# LLM determines:
[
  {"operation": "convert_type", "column": "order_date", "parameters": {"target_type": "datetime"}},
  {"operation": "fill_null", "column": "email", "parameters": {"strategy": "constant", "value": "unknown"}},
  {"operation": "trim_whitespace", "column": "customer_name"}
]
```

### 4.3 Error Diagnosis
**Input**: Error message + pipeline context
**LLM Task**: Identify root cause, suggest fixes

```python
# When error occurs:
diagnosis = llm_client.diagnose_error(
    error_message="psycopg2.OperationalError: connection refused",
    context={"host": "localhost", "port": 5432}
)

# LLM returns:
{
  "root_cause": "PostgreSQL server not running or wrong port",
  "suggested_fixes": ["Start PostgreSQL service", "Check port 5432 is open"]
}
```

### 4.4 Pipeline Reasoning
The agent logs its "thoughts" at every step for transparency:

```
Step 1 [EXTRACTING]
  Action: Starting extraction phase
  Reasoning: User requested CSV data processing

Step 2 [ANALYZING]
  Action: Schema analysis complete
  Reasoning: GenAI identified 3 data quality issues
  Result: Quality score 78/100

Step 3 [TRANSFORMING]
  Action: Applying transformations
  Reasoning: LLM recommended 5 operations based on quality issues
```

---

## 5. ETL Flow

### Pipeline Execution

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│   IDLE   │──▶│ PLANNING │──▶│EXTRACTING│──▶│ANALYZING │──▶│TRANSFORM │
└──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
                                                                  │
                                                                  ▼
                                                           ┌──────────┐
                              ┌──────────┐                 │ LOADING  │
                              │  FAILED  │◀── on error ───└──────────┘
                              └──────────┘                       │
                                   │                             ▼
                                   │                      ┌──────────┐
                                   └── AI diagnoses ──▶   │COMPLETED │
                                                          └──────────┘
```

### Step-by-Step Flow

| Step | Action | GenAI Role |
|------|--------|------------|
| 1. Extract | Pull data from source (CSV/JSON/API) | None - deterministic |
| 2. Analyze | Examine schema, calculate statistics | **LLM analyzes structure** |
| 3. Plan | Determine required transformations | **LLM plans operations** |
| 4. Transform | Apply cleaning, type conversion, etc. | Execute LLM's plan |
| 5. Load | Insert into PostgreSQL | None - deterministic |
| 6. Report | Log reasoning, quality metrics | **LLM explains decisions** |

---

## 6. Assumptions

| Assumption | Rationale |
|------------|-----------|
| **PoC Scale** | Thousands of rows, not millions. LLM latency acceptable. |
| **Semi-structured data** | Data may have nulls, inconsistent types - that's the point |
| **Network access** | Anthropic API reachable, PostgreSQL accessible |
| **Single-tenant** | One pipeline runs at a time (no parallelism needed for PoC) |
| **English data** | LLM reasoning works best with English column names/values |

---

## 7. Trade-offs & Limitations

### Trade-offs

| Decision | Benefit | Cost |
|----------|---------|------|
| **LLM for decisions** | Adapts to new patterns without code changes | ~2-5s latency per call, API costs |
| **PostgreSQL target** | Production-ready, SQL queryable | Requires DB setup |
| **Modular architecture** | Easy to add extractors/loaders | More files to maintain |
| **Detailed logging** | Full transparency, debuggable | Verbose output |

### Limitations

| Limitation | Impact | Future Mitigation |
|------------|--------|-------------------|
| **Not big-data ready** | Can't process TB-scale | Integrate with Spark/Airflow |
| **LLM non-determinism** | Slightly different outputs each run | Use temperature=0, validate |
| **API dependency** | Fails if Anthropic is down | Add fallback rules |
| **Cost per run** | ~$0.01-0.10 per pipeline | Cache common patterns |

---

## 8. Adaptability (Bonus)

### Scenario 1: Schema Changes
```
Old schema: [id, name, email, created_at]
New schema: [id, name, email, phone, created_at, updated_at]

Agent behavior:
1. LLM detects new columns: phone, updated_at
2. Analyzes their types and quality
3. Adjusts transformation plan automatically
4. No code changes required
```

### Scenario 2: Data Quality Degradation
```
Previous run: 5% nulls in 'email' column
Current run: 45% nulls in 'email' column

Agent behavior:
1. Quality scoring detects degradation
2. LLM diagnoses: "Significant null increase suggests source issue"
3. Recommends: "Investigate source system, consider different fill strategy"
4. Logs warning for human review
```

### Scenario 3: New Data Source
```python
# Adding Parquet support - only 3 steps:

# 1. Create extractor
class ParquetExtractor(BaseExtractor):
    def _fetch_data(self) -> pd.DataFrame:
        return pd.read_parquet(self.file_path)

# 2. Add to DataSourceType enum
class DataSourceType(Enum):
    PARQUET = "parquet"

# 3. Register in agent factory
elif config.source_type == DataSourceType.PARQUET:
    return ParquetExtractor(file_path=source_config["file_path"])

# Done - LLM handles schema analysis automatically
```

---

## 9. Technology Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| **LLM** | Anthropic Claude 3 | Reasoning, planning, diagnosis |
| **Language** | Python 3.10+ | Core implementation |
| **Data Processing** | Pandas | DataFrame operations |
| **Database** | PostgreSQL + SQLAlchemy | Target storage |
| **HTTP** | Requests | API extraction |
| **Config** | Pydantic + python-dotenv | Settings management |
| **Logging** | Loguru | Structured logging |

---

## 10. Conclusion

This GenAI ETL Agent demonstrates how LLMs can transform traditional rule-based ETL into an **intelligent, adaptive system**. Key benefits:

1. **Reduced configuration** - Agent understands data without manual schemas
2. **Adaptive transformations** - LLM reasons about what cleaning is needed
3. **Transparent decisions** - Every choice is logged and explainable
4. **Easy extensibility** - SOLID architecture enables quick additions

### When to Use This Approach
- Diverse data sources with varying schemas
- Need for explainable ETL decisions
- Rapid prototyping of data pipelines
- Situations where schema changes frequently

### When NOT to Use This Approach
- Big data / streaming (latency-sensitive)
- Cost-constrained environments (API calls add up)
- Requires 100% deterministic output
- Air-gapped environments (no API access)

---

## Appendix: Running the Demo

```bash
# 1. Setup environment
python3 -m venv venv
source venv/bin/activate
pip3 install -r requirements.txt

# 2. Configure credentials (.env file)
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=etl_demo
ANTHROPIC_API_KEY=sk-ant-...

# 3. Run pipelines
python3 main.py                  # All 3 pipelines
python3 main.py --pipeline csv   # CSV only
python3 main.py --pipeline json  # JSON only
python3 main.py --pipeline api   # API only
```

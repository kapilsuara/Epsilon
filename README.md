# GenAI ETL Agent

An intelligent ETL (Extract-Transform-Load) pipeline powered by GenAI/LLM that can plan, reason, and orchestrate data processing operations.

## 🎯 Overview

This project demonstrates a GenAI-powered ETL agent that:
- **Understands** data schemas automatically using LLM analysis
- **Decides** what transformations are required based on data quality
- **Orchestrates** ETL steps using modular, SOLID-compliant architecture
- **Handles** errors with AI-powered diagnostics
- **Explains** its reasoning at every step

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      GenAI ETL Agent                            │
│  ┌───────────┐  ┌──────────────┐  ┌─────────────────────────┐  │
│  │  Planner  │→ │   Reasoner   │→ │   Tool Orchestrator     │  │
│  │  (LLM)    │  │   (LLM)      │  │   (Execute E-T-L)       │  │
│  └───────────┘  └──────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                │                     │
         ▼                ▼                     ▼
    ┌─────────┐    ┌───────────┐    ┌────────────────────┐
    │ Schema  │    │  Quality  │    │   ETL Execution    │
    │Analysis │    │Assessment │    │ Extract→Transform→ │
    │         │    │           │    │      Load          │
    └─────────┘    └───────────┘    └────────────────────┘
```

## 📁 Project Structure

```
genai_etl_agent/
├── config/                 # Configuration management
│   ├── __init__.py
│   └── settings.py         # Pydantic settings with env support
├── core/                   # Core components
│   ├── __init__.py
│   ├── interfaces.py       # Abstract interfaces (SOLID)
│   ├── llm_client.py       # Anthropic Claude integration
│   └── agent.py            # Main GenAI Agent
├── extractors/             # Data extraction modules
│   ├── __init__.py
│   ├── base.py             # Base extractor class
│   ├── csv_extractor.py    # CSV file extraction
│   ├── json_extractor.py   # JSON file extraction
│   ├── api_extractor.py    # REST API extraction
│   └── public_data_extractor.py  # Public datasets
├── transformers/           # Data transformation modules
│   ├── __init__.py
│   ├── base.py             # Base transformer with operations
│   └── genai_transformer.py # LLM-powered transformations
├── loaders/                # Data loading modules
│   ├── __init__.py
│   ├── base.py             # Base loader class
│   └── postgres_loader.py  # PostgreSQL loader
├── data/                   # Sample data files
│   ├── sample_sales.csv
│   └── sample_employees.json
├── logs/                   # Application logs
├── .env                    # Environment variables
├── requirements.txt        # Python dependencies
├── main.py                 # Entry point / demo
└── README.md               # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- PostgreSQL database
- Anthropic API key (Claude)

### Installation

1. **Clone and navigate to the project:**
   ```bash
   cd genai_etl_agent
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   Edit `.env` file with your credentials:
   ```env
   POSTGRES_USER=your_user
   POSTGRES_PASSWORD=your_password
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   POSTGRES_DB=your_database
   ANTHROPIC_API_KEY=your_api_key
   ```

### Running the Demo

**Run all three pipelines:**
```bash
python main.py
```

**Run a specific pipeline:**
```bash
python main.py --pipeline csv    # CSV data only
python main.py --pipeline json   # JSON data only
python main.py --pipeline api    # API data only
```

## 🧠 How GenAI is Used

### 1. Schema Analysis
The LLM analyzes incoming data to understand:
- Data types and structure
- Potential quality issues
- Recommendations for cleaning

### 2. Transformation Planning
GenAI determines required transformations:
- Fill missing values (strategy selection)
- Type conversions
- Data normalization
- Column operations

### 3. Error Diagnosis
When errors occur, the LLM:
- Analyzes the error context
- Identifies root causes
- Suggests fixes

### 4. Pipeline Reasoning
The agent logs its reasoning at every step, explaining:
- Why certain decisions were made
- What actions are being taken
- Expected outcomes

## 📊 Data Sources

| Source | Type | Description |
|--------|------|-------------|
| CSV | Local File | Sales order data with products, customers, and statuses |
| JSON | Local File | Employee data with nested structures (skills array) |
| API | Public API | JSONPlaceholder posts data |

## 🔧 SOLID Principles Applied

- **S**ingle Responsibility: Each class has one job (Extractor, Transformer, Loader)
- **O**pen/Closed: Base classes are extended, not modified
- **L**iskov Substitution: All extractors implement the same interface
- **I**nterface Segregation: Separate interfaces for E, T, L operations
- **D**ependency Inversion: High-level agent depends on abstractions

## 📈 Trade-offs and Limitations

### Trade-offs
| Aspect | Pro | Con |
|--------|-----|-----|
| LLM for decisions | Intelligent, adaptive | Latency, cost per call |
| Schema inference | No manual config needed | May misinterpret edge cases |
| Modular design | Easy to extend | More files to maintain |

### Limitations
- **Scale**: Designed for PoC-scale data (not big data)
- **Latency**: LLM calls add processing time
- **Determinism**: LLM outputs may vary slightly
- **Cost**: Each pipeline run incurs API costs

## 🔄 Adapting to Changes

### Schema Changes
The agent can:
1. Re-analyze new schema automatically
2. Detect new/removed columns
3. Suggest migration strategies

### Data Quality Degradation
The agent:
1. Detects quality issues in validation phase
2. Recommends cleaning transformations
3. Logs warnings for manual review

### New Data Sources
To add a new source:
1. Create new extractor extending `BaseExtractor`
2. Implement `_fetch_data()` and `validate_source()`
3. Register in the agent's factory method

## 📝 Example Output

```
══════════════════════════════════════════════════════════════════
                    AGENT REASONING REPORT
══════════════════════════════════════════════════════════════════

Step 1 [EXTRACTING]
  Action: Starting extraction phase
  Reasoning: Extracting data from csv source

Step 2 [EXTRACTING]
  Action: Extraction complete
  Reasoning: Successfully extracted data from source
  Result: 25 rows, 10 columns

Step 3 [ANALYZING]
  Action: Schema analysis complete
  Reasoning: GenAI analyzed the data structure
  Result: Quality score: 78/100

Step 4 [TRANSFORMING]
  Action: GenAI inferred transformations
  Reasoning: No transformations specified, using AI to determine needed operations
  Result: 5 transformations recommended

...
```

## 🛠️ Technologies Used

- **Python 3.10+** - Core language
- **Anthropic Claude** - LLM for GenAI capabilities
- **Pandas** - Data manipulation
- **SQLAlchemy** - Database ORM
- **Psycopg2** - PostgreSQL adapter
- **Pydantic** - Configuration validation
- **Loguru** - Logging

## 📄 License

This project is created for interview/demonstration purposes.

## 👤 Author

Created as part of the GenAI Agent ETL Pipeline Interview Assignment.

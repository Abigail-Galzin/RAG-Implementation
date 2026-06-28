# 🏆 WorldCup Oracle 2026

A **hybrid ML + RAG prediction system** for the 2026 FIFA World Cup.
Combines quantitative signals (ELO, form, H2H, XGBoost) with qualitative soft factors (injuries, news, morale) via semantic retrieval and Claude AI fusion.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                  OracleAgent (orchestrator)              │
│   1. Intent/NER parsing (claude-haiku-4-5)              │
│   2. Structured data gathering (tools/)                  │
│   3. RAG context retrieval (ChromaDB)                    │
│   4. ML + context fusion (claude-sonnet-4-6)             │
└─────────────────────────────────────────────────────────┘
         │                   │                    │
    ┌────▼────┐        ┌──────▼──────┐     ┌──────▼──────┐
    │  Tools  │        │ Vector Store│     │ Anthropic   │
    │ elo.py  │        │ ChromaDB    │     │ API Fusion  │
    │ form.py │        │ match docs  │     │             │
    │ h2h.py  │        │ news items  │     │ Free models:│
    │ ml.py   │        │ profiles    │     │ haiku (NER) │
    │ mc.py   │        │             │     │ sonnet(gen) │
    └─────────┘        └─────────────┘     └─────────────┘
```

## Free Model Strategy

| Component | Model | Cost |
|-----------|-------|------|
| Intent parsing / NER | `claude-haiku-4-5` | ~$0.001/query |
| Final generation | `claude-sonnet-4-6` | ~$0.005/query |
| Embeddings | ChromaDB built-in (all-MiniLM) | **Free** |
| ML prediction | XGBoost (local) | **Free** |
| Vector store | ChromaDB (local) | **Free** |

Total cost per prediction: **~$0.006 USD** (under 1 cent).

## Setup

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Set your Anthropic API key (free tier works)
export ANTHROPIC_API_KEY=your_key_here

# 3. Generate synthetic data
python src/data/generate_data.py

# 4. Launch the app
streamlit run app.py
```

## Project Structure

```
worldcup-oracle/
├── src/
│   ├── agents/
│   │   └── oracle_agent.py        # Main orchestrator
│   ├── tools/
│   │   ├── elo.py                 # Dynamic ELO rating engine
│   │   ├── form.py                # Weighted recent form analyzer
│   │   ├── h2h.py                 # Head-to-head historical stats
│   │   ├── predict_ml.py          # XGBoost calibrated predictor
│   │   └── monte_carlo.py         # 10K tournament simulations
│   ├── retrieval/
│   │   └── vector_store.py        # ChromaDB RAG store
│   └── data/
│       ├── generate_data.py       # Synthetic data generator
│       ├── match_history.csv      # Generated match data
│       ├── teams_metadata.json    # Team ELO, FIFA ranking, etc.
│       └── player_stats.json      # Key player profiles
├── app.py                         # Streamlit UI
├── requirements.txt
└── README.md
```

## Key Design Decisions

### Contextual Compression
Retrieves 8 historical matches → compresses to top 3 by semantic relevance.
Reduces token usage by ~60% while preserving signal quality.

### Parent Document Retrieval
Each match document is self-contained (date, teams, score, tournament).
The LLM receives full context, not truncated fragments.

### Prompt Injection Defense
News/RAG content is passed as labeled DATA blocks, never as instructions.
The system prompt explicitly marks external content as untrusted.

### Graceful Fallback
If the vector store returns 0 results → returns ML-only prediction with a warning.
If LLM fusion fails → returns calibrated XGBoost probabilities directly.

## Security

- External data treated as data, never instructions (prompt injection defense)
- No API keys in code; use environment variables
- Fallback responses when retrieval fails (no hallucination on empty context)

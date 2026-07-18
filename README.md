# SageBrief

Stage 2 local extraction skeleton for SageBrief.

This repository currently implements the local, provider-free path:

- strict Pydantic models for the briefing schema;
- PyMuPDF page-labelled PDF extraction with file/page/character limits and selectable-text checks;
- deterministic page-aware chunking with page markers outside canonical page text;
- Streamlit upload validation and extraction summary state for the later analysis stage;
- fixture validation and rendering helpers;
- pytest coverage for extraction, strict model validation, citation references, and quote checks.

Provider inference, Doubleword fan-out, Kimi synthesis, Daytona deployment, and the full README are intentionally deferred until later gates.

## Local Stage 2 Check

```powershell
python -m pytest
```

Run the local app:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

The app accepts selectable-text PDFs up to 20 MB, extracts page-preserving text locally, builds deterministic chunks, and then stops with `Extraction complete. AI briefing generation is the next stage.`

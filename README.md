# SageBrief

SageBrief MVP local app for extracting a selectable-text stablecoin PDF, mapping sections with Doubleword, and synthesizing a source-grounded briefing with ai&/Kimi.

This repository currently implements the local MVP path:

- strict Pydantic models for the briefing schema;
- PyMuPDF page-labelled PDF extraction with file/page/character limits and selectable-text checks;
- deterministic page-aware chunking with page markers outside canonical page text;
- Streamlit upload validation and extraction summary state for the later analysis stage;
- Doubleword section extraction with partial-failure diagnostics;
- Kimi source-grounded final synthesis from validated section data plus canonical page text;
- fixture validation and rendering helpers;
- pytest coverage for extraction, strict model validation, citation references, and quote checks.

Known limitation: Doubleword section extraction can return malformed or schema-invalid JSON and may require targeted retries. When section extraction is partial, SageBrief keeps that diagnostic visible and can use canonical page text as fallback context for Kimi synthesis.

## Local Stage 2 Check

```powershell
python -m pytest
```

Run the local app:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

The app accepts selectable-text PDFs up to 20 MB, extracts page-preserving text locally, builds deterministic chunks, runs section analysis, and can generate the final briefing with configured provider credentials.

## Architecture

- Streamlit UI in `app.py`
- Deterministic PDF extraction and chunking in `src/sagebrief/pdf.py` and `src/sagebrief/chunking.py`
- Doubleword real-time section extraction in `src/sagebrief/integrations/doubleword.py`
- Deterministic merge and validation in `src/sagebrief/merge.py` and `src/sagebrief/validation.py`
- Kimi final synthesis in `src/sagebrief/synthesis.py`

## Daytona

Deploy by creating a Daytona sandbox with provider credentials supplied as environment variables, installing `requirements.txt`, and running:

```powershell
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```

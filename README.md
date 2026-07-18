# SageBrief

Stage 1 deterministic skeleton for SageBrief.

This repository currently implements the local, provider-free path:

- strict Pydantic models for the briefing schema;
- PyMuPDF page-labelled PDF extraction with file/page/character limits;
- bounded chunking with page markers;
- fixture validation and rendering helpers;
- pytest coverage for extraction, strict model validation, citation references, and quote checks.

Provider inference, Doubleword fan-out, Kimi synthesis, Daytona deployment, and the full README are intentionally deferred until later gates.

## Local Stage 1 Check

```powershell
python -m pytest
```

# Paste this into Codex

Build a solo hackathon MVP named **SageBrief** using the attached `SAGEBRIEF_MVP_SPEC.md` and `briefing.schema.json` as the authoritative requirements.

SageBrief turns an uploaded stablecoin PDF into a source-grounded, interactive meeting briefing. It must work end to end with both test documents:

1. `WPRC SG -2026-JUL-14- - Stablecoins (1).pdf` — 4-page meetup brief and live demo document.
2. `wpiea2026074-source-pdf.pdf` — 31-page IMF working paper and long-document acceptance test.

The required runtime workflow is:

```text
PDF upload
  -> Daytona-hosted Streamlit application
  -> PyMuPDF page-labelled extraction and bounded chunking
  -> Kimi through ai& for stablecoin relevance, purpose and structure profiling
  -> concurrent section extraction requests routed through Doubleword
  -> deterministic merge and exact/near-exact deduplication
  -> Kimi through ai& for final full-document synthesis
  -> strict Pydantic validation, cross-reference checks and exact page-quote verification
  -> stablecoin briefing rendered and served from Daytona
```

Important architectural rules:

- SageBrief performs the concurrent fan-out; Doubleword is the inference routing/serving layer for the extraction requests.
- Kimi returns candidate JSON. Application code—not the model—validates it.
- Implement only the `stablecoin_system` specialization. Preserve the shared schema’s future extensibility, but do not build sustainability or generic crypto templates.
- Every important displayed statement must resolve to at least one evidence object with an exact quote and correct PDF page.
- A citation means “supported by the uploaded document,” not externally fact-checked.
- Never silently truncate document text, fabricate missing fields, substitute unconfirmed model IDs, fake an integration, or commit secrets.

Work in the specification’s stage order and do not start a later stage until the current gate passes:

1. Provider/model preflight.
2. Repository scaffold, strict models, PDF extraction, fixture rendering and tests.
3. Kimi profiling and Doubleword fan-out.
4. Deterministic merge, Kimi synthesis and strict validation.
5. Interactive Streamlit UI with actor map, mechanism flow and citation expanders.
6. Daytona upload, execution, health check and preview URL.
7. README, complete tests and two-document demo rehearsal.

Start by:

1. Inspecting the two specification files and the two PDFs.
2. Scaffolding the exact repository structure.
3. Creating `.env.example` and `.gitignore` before any credential is entered.
4. Implementing and testing the deterministic path with a valid JSON fixture before calling providers.
5. Running provider preflight to discover the exact Doubleword extraction model and the exact ai& identifier for Kimi K2.7 Code. Stop and report available model IDs if the requested model is unavailable; do not guess.

Use current official SDK documentation for Daytona, Doubleword and ai& call shapes. Prefer straightforward Python over frameworks or abstractions. Do not add FastAPI, React, LangChain, a database, OCR, authentication, RAG, chat, export, Oxylabs, Nosana or other features until the complete core flow works from the Daytona preview URL.

After each gate, run the relevant tests and report:

- what now works;
- the command used to verify it;
- any blocker requiring credentials or a model choice;
- the next stage.

Completion requires:

- both PDFs generate valid briefings;
- the live interface runs from a Daytona preview URL;
- at least five manually sampled citations per PDF match the stated page and support the displayed claim;
- exactly five discussion questions are generated;
- no secret or real `.env` file is tracked by Git;
- README contains local setup, Daytona deployment, architecture, sponsor responsibilities, limitations and the two-minute demo path.

Do not broaden the scope. Fix the core flow until it works.

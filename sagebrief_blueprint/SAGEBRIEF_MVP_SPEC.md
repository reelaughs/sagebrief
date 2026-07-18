# SageBrief MVP implementation specification

Status: locked for implementation  
Time budget: under four hours  
Primary demo: `WPRC SG -2026-JUL-14- - Stablecoins (1).pdf` (4 pages)  
Long-document acceptance test: `wpiea2026074-source-pdf.pdf` (31 pages)  
Implemented specialization: stablecoin documents only

## 1. Final MVP definition

SageBrief is a domain-adaptive document briefing agent. A user uploads one technical PDF and receives a source-grounded interactive briefing whose important claims link to verbatim excerpts and page numbers from that PDF.

The application must perform this exact sequence:

1. Accept and validate one PDF.
2. Extract page-labelled text with PyMuPDF inside the Daytona-hosted application.
3. Split the document into bounded page/section chunks while preserving page numbers.
4. Use Kimi through ai& for a small profiling call: confirm stablecoin relevance, document type, purpose, and broad structure.
5. Fan out section-level extraction requests concurrently through Doubleword.
6. Deterministically combine and deduplicate the section extracts without resolving substantive contradictions.
7. Send the merged extracts, profiling result, and relevant source text to Kimi through ai& for final synthesis.
8. Validate the returned candidate object with Pydantic and the strict JSON Schema.
9. Verify that every cited evidence quote occurs on its claimed PDF page.
10. Render the stablecoin interactive template with citation controls.
11. Run and serve the complete application from a Daytona sandbox via a preview URL.

The stablecoin briefing must contain: overview, actor map, mechanism flow, central claims, evidence, assumptions, risks/trade-offs, metrics/definitions, uncertainties, glossary, and exactly five discussion questions. It should identify issuers, custodians, market makers, users, reserve structure, mint/redemption flow, peg mechanism, liquidity risk, and depeg risk when supported by the document.

Only the stablecoin specialization is implemented. The shared schema remains sufficiently generic to support later templates such as sustainability, but no sustainability classifier, prompt, or interface is required for this MVP.

### Definition of “interactive” for the MVP

Interactive means a navigable, inspectable briefing—not a chat agent. The interface provides tabs/sections, expandable actor and risk cards, an actor relationship view, a mechanism flow, and clickable citation badges that reveal page number plus the exact supporting quote. Do not build conversational Q&A, accounts, persistence, multi-document comparison, OCR, or a database.

### Success statement

The MVP is complete when a judge can open the Daytona preview URL, upload either supplied stablecoin PDF, generate the briefing, click citations to inspect supporting quotations, and see visible evidence that SageBrief fanned extraction requests through Doubleword and used Kimi through ai& for profiling and synthesis. Both the 4-page meetup brief and the 31-page IMF working paper must pass before the demo is recorded.

## 2. Scope boundaries

### Supported

- One PDF per run.
- English, digitally generated PDFs with selectable text.
- 1–60 pages, at most 20 MB, and at most 120,000 extracted characters.
- Implemented domain: `stablecoin` only. Other documents receive a clear unsupported-domain result.
- Deterministic rejection of empty/scanned PDFs and oversized inputs.
- One repair attempt if the Kimi result fails JSON/Pydantic validation.

### Explicitly excluded until the core acceptance suite passes

- OCR and scanned PDFs.
- Web enrichment with Oxylabs.
- Nosana evaluation.
- Multi-document projects, export, authentication, persistence, RAG/vector databases, chat, and editable diagrams.

Nosana or Oxylabs may be added only after the core flow is recorded working. If hackathon rules confirm Nosana as mandatory, add the smallest real post-generation grounding job without changing the schema or blocking the core display. Never fake an integration.

## 3. Architecture and sponsor responsibilities

```mermaid
flowchart TD
    U["Upload PDF"] --> D["Daytona-hosted SageBrief"]
    D --> X["PyMuPDF page extraction"]
    X --> C["ai& / Kimi document profile"]
    C --> W["Fan-out through Doubleword"]
    W --> M["Deterministic merge"]
    M --> K["ai& / Kimi final synthesis"]
    K --> V["Pydantic and citation validation"]
    V --> T["Stablecoin template renderer"]
```

### Daytona

- Provides the isolated Python runtime.
- Receives uploaded PDF bytes through Streamlit.
- Runs extraction, orchestration, validation, and UI code.
- Serves Streamlit on `0.0.0.0:8501`.
- Produces the judge-facing preview URL with `sandbox.get_preview_link(8501)`.
- Must not receive the local `.env` file as a repository file. Deployment passes required secrets as environment variables.

### Doubleword

- Acts as the inference routing/serving layer for section-level extraction; it does not create the final briefing.
- SageBrief owns the fan-out and concurrency. Do not claim that Doubleword itself performs orchestration.
- Receives bounded chunks containing explicit page markers and one extraction task per chunk.
- Each task returns a compact `SectionExtract` JSON object: candidate actors, claims, processes, evidence quotes, assumptions, risks, metrics, uncertainties, and glossary terms.
- Calls run with a small concurrency limit (default 4) and retain source page numbers.
- If one chunk fails, retry it once. If it still fails, continue only when at least 80% of chunks succeeded and mark `doubleword_status="partial"`; otherwise stop with an actionable error.
- The exact base URL and model ID are configuration, not assumptions: `DOUBLEWORD_BASE_URL`, `DOUBLEWORD_API_KEY`, and `DOUBLEWORD_MODEL`.

### ai& / Kimi

- First performs a small document-profiling call that confirms stablecoin relevance and returns document type, purpose, and broad structure. Stop before fan-out when `supported=false`.
- Then receives the profile, all successful section extracts, stablecoin instructions, the final JSON schema, and only the cited/relevant page text needed for quote fidelity.
- Resolves semantic duplicates and contradictions and creates the final coherent briefing. Application code, not Kimi, decides whether the output is valid.
- Must return JSON only.
- Uses the OpenAI-compatible ai& endpoint configured by `AIAND_BASE_URL` and `AIAND_API_KEY`.
- The model is configured by `AIAND_MODEL`. Do not invent or silently substitute a model identifier. Run `GET /v1/models` during preflight and confirm the exact ai& identifier for “Kimi K2.7 Code.” If it is unavailable, stop and show the available Kimi model IDs.
- Temperature: 0.1. Maximum attempts: initial call plus one schema-repair call.

### Application code

- Owns file checks, page extraction, chunking, orchestration, retries, model parsing, ID/reference validation, quote verification, and rendering.
- Adds runtime-owned fields after synthesis: filename, page count, briefing ID, generation time, provider/model, and validation results.
- Never displays an invalid briefing as successful.

## 4. Stablecoin specialization

The profiling call returns `supported`, `domain`, `confidence`, `document_type`, `purpose`, and `structure_summary`. For this build, only `domain="stablecoin"` is accepted and the template is always `stablecoin_system`.

The extraction and synthesis prompts seek issuer, custodian, market maker, user, reserve/asset structure, issuance, minting, circulation, redemption, peg support, liquidity, run/depeg paths, policy interventions, evidence, assumptions, and trade-offs. They must omit concepts not supported by the uploaded document.

The 4-page meetup brief is descriptive and historical. The 31-page IMF paper is theoretical and policy-oriented. The template must therefore support both system flows and causal/policy mechanisms; it must not assume every stablecoin document describes a single product architecture.

## 5. Repository structure

```text
sagebrief/
├── app.py
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── schema/
│   └── briefing.schema.json
├── src/
│   └── sagebrief/
│       ├── __init__.py
│       ├── config.py
│       ├── models.py
│       ├── pdf.py
│       ├── chunking.py
│       ├── pipeline.py
│       ├── validation.py
│       ├── prompts.py
│       ├── integrations/
│       │   ├── __init__.py
│       │   ├── doubleword.py
│       │   └── aiand.py
│       └── ui/
│           ├── __init__.py
│           ├── render.py
│           └── diagrams.py
├── scripts/
│   ├── check_models.py
│   └── deploy_daytona.py
├── tests/
│   ├── test_models.py
│   ├── test_pdf.py
│   ├── test_validation.py
│   └── fixtures/
│       ├── minimal.pdf
│       ├── valid_briefing.json
│       └── invalid_briefing.json
└── .streamlit/
    └── config.toml
```

Do not add Docker, FastAPI, React, a database, Celery, LangChain, or an agent framework for this MVP.

## 6. Data contracts

The authoritative final contract is `schema/briefing.schema.json` supplied with this specification. Implement equivalent Pydantic v2 models with `extra="forbid"`.

### Internal `PageText`

```json
{
  "page": 1,
  "text": "extracted text",
  "char_count": 1432
}
```

### Internal `DocumentClassification`

```json
{
  "domain": "stablecoin",
  "document_type": "whitepaper",
  "purpose": "Explain the proposed stablecoin system and its backing model.",
  "structure_summary": "Problem, system design, reserves, operations, and risks.",
  "confidence": 0.94,
  "template_id": "stablecoin_system"
}
```

Profiling is a separate Kimi-through-ai& call and must complete before stablecoin extraction prompts are created.

### Internal `SectionExtract`

`SectionExtract` uses the same candidate field shapes as the final schema but all arrays may be empty. Every candidate item must include a page number and exact source quote. It is deliberately not rendered directly. Kimi must synthesize it into the final schema.

### Final schema invariants beyond JSON Schema

Pydantic model validators must enforce all of the following:

1. All IDs are unique within their type.
2. Every `citation_id` resolves to exactly one evidence object.
3. Every mechanism edge references existing node IDs and cannot self-loop.
4. Every evidence page is within `1..document.page_count`.
5. A normalized evidence quote occurs on the claimed extracted page. Normalize Unicode, whitespace, and soft hyphen only; do not use fuzzy matching for pass/fail.
6. The filename and page count equal application-derived values, not model claims.
7. The selected template matches the classified domain mapping.
8. There are exactly five discussion questions.
9. Every overview, actor, claim, mechanism edge, assumption, risk, metric, uncertainty, glossary definition, and discussion-question rationale has at least one citation.
10. `validation.schema_valid`, `citation_ids_valid`, and `quotes_verified` can be set to `true` only by application code after checks pass.

If exact-quote validation fails, provide the failed evidence IDs to the single Kimi repair call. If it fails again, stop and show the validation errors; do not render a partially grounded result as successful.

## 7. Prompt responsibilities

### Doubleword system instruction

- Extract; do not synthesize or add outside knowledge.
- Preserve exact page markers.
- Quote the smallest sufficient source passage verbatim.
- Distinguish explicit assumptions from inferred assumptions.
- Use `not_stated` for likelihood/impact instead of guessing.
- Return JSON only.

Each chunk receives one or more focused tasks. At minimum run parallel tasks for:

1. Actors and roles.
2. Claims, evidence, and metrics.
3. Processes/mechanisms.
4. Assumptions, uncertainties, risks, and trade-offs.

For short documents these four tasks may share the full page set. For longer documents, assign page chunks while keeping total concurrent requests at four.

### Kimi synthesis instruction

- Treat the uploaded PDF as the only factual source.
- Use candidate extracts as leads, not unquestioned truth.
- Do not add current facts or general domain knowledge.
- Merge duplicates, preserve meaningful disagreements, and expose uncertainty.
- Use exact evidence quotes and correct page numbers.
- Produce one object conforming exactly to the supplied schema; no Markdown fences or prose.
- Stablecoin template: foreground actor relationships, reserve structure, mint/redemption, peg support, liquidity, and depeg paths.

## 8. Interface specification

### Upload state

- SageBrief name and one-line value proposition.
- PDF uploader.
- Constraints note: English, selectable text, up to 60 pages/20 MB.
- “Generate briefing” button disabled until a PDF is present.
- No sponsor-logo wall on the main screen.

### Processing state

Show a five-stage progress indicator:

1. Extracting document in Daytona.
2. Classifying domain and structure.
3. Fanning out section extraction through Doubleword.
4. Synthesizing briefing with Kimi through ai&.
5. Verifying schema and citations.

### Result state

Header shows document title, domain badge, document type, page count, selected template, and validation badge.

Tabs or anchored sections:

1. **Overview** — purpose, one-sentence brief, executive summary, why it matters, central claims.
2. **Actors** — actor cards plus a simple role/relationship map derived from mechanism nodes and edges.
3. **Mechanism** — ordered flow visualization. Stablecoin labels emphasize mint → reserve/custody → circulation → redemption and peg feedback where supported. Sustainability labels emphasize inputs/intervention → production chain → measurement → outcome.
4. **Evidence & risks** — assumptions, risk/trade-off cards, metrics, and uncertainties.
5. **Glossary** — compact definition list.
6. **Discussion** — exactly five questions with grounded rationales.

Every citation badge such as `[p. 12]` opens an expander/popover containing the verbatim quote and section label. Citation access must not require scrolling to a separate bibliography.

Use native Streamlit components plus small CSS adjustments. Use Graphviz through `st.graphviz_chart` for actor/mechanism views if available; otherwise render a numbered vertical flow. Never generate Mermaid text for the end user.

### Error state

Show one concise primary error and a collapsed technical detail. Preserve no secrets in logs. Handle at least invalid file type, oversized PDF, no extractable text, provider authentication failure, provider timeout, insufficient Doubleword completion, invalid Kimi JSON, and failed citations.

## 9. Implementation order and hard gates

### Stage 0 — credentials and model preflight (10 minutes)

- Create `.env.example` with names only.
- Run provider model listing/check script.
- Confirm the exact Doubleword model and exact ai& Kimi K2.7 Code identifier.
- Stop if credentials or required model access are unavailable; do not code against guessed identifiers.

Gate: one minimal successful request to each inference provider.

### Stage 1 — local deterministic skeleton (25 minutes)

- Scaffold repository, models, schema, Streamlit uploader, PyMuPDF extraction, page labels, limits, and a hard-coded valid fixture.
- Render every result section from the fixture.

Gate: valid fixture renders; invalid fixture is rejected.

### Stage 2 — Kimi profile and Doubleword extraction (35 minutes)

- Implement the small Kimi profiling call, then bounded parallel extraction through Doubleword with retry/timeout.
- Save no raw provider responses to git.
- Display concise progress.

Gate: both supplied PDFs produce valid `DocumentClassification` objects and at least 80% successful section tasks with page-linked candidate evidence.

### Stage 3 — Kimi synthesis and strict validation (40 minutes)

- Implement ai& client, synthesis prompt, JSON parsing, Pydantic validation, cross-reference checks, exact quote checks, and one repair attempt.

Gate: the demo PDF produces a fully valid `Briefing`; at least five manually sampled citations match the PDF page and meaning.

### Stage 4 — UI polish (30 minutes)

- Domain badge, progress, six result sections, actor map, mechanism flow, citation expanders, risk styling, validation status.

Gate: a first-time viewer can understand purpose, actors, flow, and top risks in under 60 seconds.

### Stage 5 — Daytona execution and preview (30 minutes)

- Implement deployment script using the current Daytona Python SDK.
- Create a Python sandbox, upload source files excluding `.env`, `.git`, caches, tests if desired, and demo PDFs.
- Install requirements, pass provider keys as environment variables, run Streamlit asynchronously on port 8501, check health, and print preview URL.
- Leave the successful demo sandbox running; print sandbox ID and cleanup instructions.

Gate: upload and generation work from the Daytona preview URL, not merely localhost.

### Stage 6 — README, tests, demo rehearsal (20 minutes)

- Add architecture, setup, environment variable table, local run, Daytona deployment, limitations, validation design, and sponsor roles.
- Run tests and rehearse twice.

Gate: fresh-install instructions work and the demo completes within two minutes excluding model latency.

### Stage 7 — only with remaining time

- Confirm and add mandatory Nosana integration if required.
- Add Oxylabs live context only as a visibly separate “Current context” panel that cannot contaminate source-grounded document claims.
- Do not add Doubleword routing dashboards or other infrastructure unless already necessary for its extraction calls.

## 10. Environment variables and secret policy

`.env.example` contains:

```dotenv
DAYTONA_API_KEY=
AIAND_API_KEY=
AIAND_BASE_URL=https://api.aiand.com/v1
AIAND_MODEL=
DOUBLEWORD_API_KEY=
DOUBLEWORD_BASE_URL=
DOUBLEWORD_MODEL=
REQUEST_TIMEOUT_SECONDS=90
MAX_PARALLEL_EXTRACTIONS=4
```

`.gitignore` must include `.env`, `.env.*` except `.env.example`, Python caches, virtual environments, Streamlit secrets, uploaded PDFs, generated JSON, logs, and local provider responses.

Never print keys, place them in command strings that are logged, commit a real demo document without permission, or expose provider credentials to the browser. All provider calls originate server-side inside the Daytona application.

## 11. Acceptance tests

### Automated

1. A valid small text PDF extracts ordered page text.
2. A non-PDF is rejected.
3. A scanned/empty PDF is rejected with “no extractable text.”
4. A PDF over page/size/character limits is rejected.
5. Pydantic rejects unknown fields and missing required fields.
6. Pydantic rejects duplicate IDs and dangling citation IDs.
7. Validation rejects an edge with a missing node or a self-loop.
8. Quote verification passes normalized whitespace and fails a quote absent from the claimed page.
9. Exactly five discussion questions are required.
10. Stablecoin profiles map deterministically to `stablecoin_system`; an unsupported domain stops before extraction.
11. Doubleword partial completion below 80% stops synthesis.
12. Invalid Kimi JSON triggers exactly one repair attempt.
13. A second invalid result produces an error and no success UI.

### Manual end-to-end

1. Open the Daytona preview URL in a clean browser session.
2. Upload the 4-page meetup stablecoin brief.
3. Confirm all five progress stages complete.
4. Confirm the header says `stablecoin` and selects `stablecoin_system`.
5. Confirm actors include document-supported issuer/custodian/market-maker/user roles.
6. Confirm the mechanism shows document-supported minting, backing/custody, circulation, and redemption/peg relationships.
7. Sample at least five important claims across overview, mechanism, risk, and glossary; verify page and quote against the PDF.
8. Confirm risks include liquidity/depeg issues only if the paper supports them.
9. Confirm exactly five discussion questions.
10. Repeat with the 31-page IMF paper and confirm it completes without truncating or losing page provenance.
11. Confirm the interface visibly reports fan-out through Doubleword, ai&/Kimi profiling and synthesis, and successful application validation.

Release is blocked by any incorrect citation, secret exposure, provider mock presented as real, or failure from the Daytona URL.

## 12. Two-minute demo script

**0:00–0:15 — Problem**  
“Technical whitepapers are dense, and ordinary summaries hide the system structure and make claims difficult to verify. SageBrief turns one technical PDF into an inspectable briefing.”

**0:15–0:30 — Upload and architecture**  
Upload the 4-page meetup brief. “The application is running in an isolated Daytona sandbox. It extracts page-labelled text, profiles the document with Kimi through ai&, and fans focused extraction requests through Doubleword in parallel.”

**0:30–0:45 — Synthesis**  
As progress advances: “Kimi K2.7 Code through ai& then resolves those extracts into one strict, domain-adapted JSON object. SageBrief rejects malformed structures and checks every quoted citation against the claimed PDF page.”

**0:45–1:10 — Overview and actors**  
Show purpose and central claims. Open the actor map. “Because this is a stablecoin paper, SageBrief selected the stablecoin system template and foregrounded issuers, custodians, market makers, and users.” Click one citation.

**1:10–1:30 — Mechanism**  
Show minting/redemption and peg/reserve flow. “The mechanism is represented as validated nodes and edges rather than an ungrounded generated picture.” Click an edge citation.

**1:30–1:48 — Critical reading**  
Show assumptions, liquidity/depeg risks, metrics, and uncertainties. “The product does not merely simplify the paper; it exposes what the system assumes and where the paper leaves uncertainty.”

**1:48–2:00 — Close**  
Show glossary and five questions. “This MVP implements the stablecoin specialization and has also been tested on a 31-page IMF working paper. The shared schema can support later domains without separating conclusions from their sources.”

## 13. Codex build instruction

Give Codex this specification and `briefing.schema.json`, then instruct:

> Build the repository exactly to this specification. Work stage by stage and do not begin a later stage until its gate passes. Use current official provider documentation for SDK call shapes. Never guess model IDs or commit secrets. Start with the deterministic fixture and local rendering, then Doubleword extraction, ai&/Kimi synthesis, strict validation, UI, and finally Daytona deployment. Run tests and fix errors. Report each passed gate, any credential/model-access blocker, and the final local and Daytona run commands.

## 14. Inputs still required from the builder

Before Stage 0 can pass, the builder needs:

- The two supplied stablecoin PDFs copied into the Codex workspace for local testing; do not commit them unless their redistribution rights are confirmed.
- Valid Daytona, Doubleword, and ai& credentials.
- Exact available Doubleword extraction model ID.
- Confirmation from the ai& `/v1/models` response of the exact Kimi K2.7 Code identifier.
- Confirmation from official hackathon rules whether Nosana is mandatory for eligibility.

None of these block repository scaffolding or deterministic tests. They do block claiming the live integrations are complete.

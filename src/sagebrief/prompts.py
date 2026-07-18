STABLECOIN_SYSTEM_TEMPLATE_ID = "stablecoin_system"

DOUBLEWORD_EXTRACTION_SYSTEM = """Extract only source-grounded stablecoin briefing candidates.
Preserve page markers, quote the smallest sufficient source passage verbatim, and return JSON only."""

KIMI_SYNTHESIS_SYSTEM = """Treat the uploaded PDF as the only factual source.
Return one JSON object conforming exactly to the supplied SageBrief schema."""

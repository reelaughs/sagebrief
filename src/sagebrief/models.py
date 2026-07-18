from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator


STRICT_CONFIG = ConfigDict(extra="forbid")
CitationId = str


def normalize_for_quote_match(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).replace("\u00ad", "")
    return re.sub(r"\s+", " ", normalized).strip()


class SageBriefModel(BaseModel):
    model_config = STRICT_CONFIG


class PageText(SageBriefModel):
    page: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)

    @property
    def page_number(self) -> int:
        return self.page

    @property
    def character_count(self) -> int:
        return self.char_count

    @model_validator(mode="after")
    def char_count_matches_text(self) -> "PageText":
        if self.char_count != len(self.text):
            raise ValueError("char_count must equal len(text)")
        return self


class ExtractedDocument(SageBriefModel):
    filename: str = Field(min_length=1, max_length=180)
    page_count: int = Field(ge=1, le=60)
    total_chars: int = Field(ge=1, le=120_000)
    pages: list[PageText] = Field(min_length=1, max_length=60)

    @property
    def total_character_count(self) -> int:
        return self.total_chars

    @model_validator(mode="after")
    def page_metadata_is_consistent(self) -> "ExtractedDocument":
        if self.page_count != len(self.pages):
            raise ValueError("page_count must equal number of pages")
        if self.total_chars != sum(page.char_count for page in self.pages):
            raise ValueError("total_chars must equal the sum of page char counts")
        expected = list(range(1, self.page_count + 1))
        actual = [page.page for page in self.pages]
        if actual != expected:
            raise ValueError("pages must be ordered and numbered from 1")
        return self


class TextChunk(SageBriefModel):
    id: str = Field(pattern=r"^chunk_[0-9]{3}$")
    pages: list[int] = Field(min_length=1)
    text: str = Field(min_length=1)
    char_count: int = Field(ge=1)

    @property
    def chunk_id(self) -> str:
        return self.id

    @property
    def page_numbers(self) -> list[int]:
        return list(self.pages)

    @property
    def page_start(self) -> int:
        return min(self.pages)

    @property
    def page_end(self) -> int:
        return max(self.pages)

    @property
    def character_count(self) -> int:
        return self.char_count

    @model_validator(mode="after")
    def char_count_matches_text(self) -> "TextChunk":
        if self.char_count != len(self.text):
            raise ValueError("char_count must equal len(text)")
        if any(page < 1 for page in self.pages):
            raise ValueError("pages must be one-based")
        return self


class DocumentClassification(SageBriefModel):
    supported: bool = True
    domain: str = "stablecoin"
    document_type: str = Field(min_length=2, max_length=80)
    purpose: str = Field(min_length=20, max_length=600)
    structure_summary: str = Field(min_length=10, max_length=800)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    template_id: Literal["stablecoin_system"] = "stablecoin_system"

    @model_validator(mode="after")
    def stablecoin_template_mapping(self) -> "DocumentClassification":
        if self.domain != "stablecoin":
            raise ValueError("only stablecoin documents are supported in this MVP")
        if self.template_id != "stablecoin_system":
            raise ValueError("template_id must be 'stablecoin_system' for stablecoin documents")
        return self


class DocumentProfileCandidate(SageBriefModel):
    document_type: str = Field(min_length=2, max_length=80)
    purpose: str = Field(min_length=20, max_length=600)
    structure_summary: str = Field(min_length=10, max_length=800)
    page: int = Field(ge=1, le=60)
    quote: str = Field(min_length=12, max_length=700)


class SourceCandidate(SageBriefModel):
    page: int = Field(ge=1, le=60)
    quote: str = Field(min_length=12, max_length=700)


class CandidateActor(SourceCandidate):
    name: str = Field(min_length=1, max_length=120)
    actor_type: str = Field(min_length=2, max_length=80)
    role: str = Field(min_length=10, max_length=400)


class CandidateResource(SourceCandidate):
    name: str = Field(min_length=1, max_length=120)
    entity_type: str = Field(min_length=2, max_length=80)
    description: str = Field(min_length=5, max_length=400)


class CandidateClaim(SourceCandidate):
    statement: str = Field(min_length=15, max_length=600)
    claim_type: str = Field(min_length=2, max_length=80)


class CandidateMechanism(SourceCandidate):
    label: str = Field(min_length=2, max_length=120)
    relation: str = Field(min_length=2, max_length=80)


class CandidateAssumption(SourceCandidate):
    statement: str = Field(min_length=5, max_length=500)


class CandidateRisk(SourceCandidate):
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=5, max_length=500)
    trade_off: str | None = Field(default=None, min_length=5, max_length=500)


class CandidateMetric(SourceCandidate):
    name: str = Field(min_length=2, max_length=160)
    definition: str = Field(min_length=5, max_length=500)
    value: str | None = Field(default=None, min_length=1, max_length=160)
    unit: str | None = Field(default=None, min_length=1, max_length=80)


class CandidateUncertainty(SourceCandidate):
    issue: str = Field(min_length=3, max_length=240)
    why_uncertain: str = Field(min_length=5, max_length=500)


class CandidateGlossaryTerm(SourceCandidate):
    term: str = Field(min_length=1, max_length=120)
    definition: str = Field(min_length=5, max_length=500)


class CandidateRelationship(SourceCandidate):
    source: str = Field(min_length=1, max_length=160)
    target: str = Field(min_length=1, max_length=160)
    relationship: str = Field(min_length=2, max_length=160)


class SectionExtract(SageBriefModel):
    chunk_id: str = Field(pattern=r"^chunk_[0-9]{3}$")
    pages: list[int] = Field(min_length=1)
    document_profile: DocumentProfileCandidate | None = None
    actors: list[CandidateActor] = Field(default_factory=list)
    resources: list[CandidateResource] = Field(default_factory=list)
    actor_relationships: list[CandidateRelationship] = Field(default_factory=list)
    claims: list[CandidateClaim] = Field(default_factory=list)
    mechanisms: list[CandidateMechanism] = Field(default_factory=list)
    mechanism_relationships: list[CandidateRelationship] = Field(default_factory=list)
    evidence: list[SourceCandidate] = Field(default_factory=list)
    assumptions: list[CandidateAssumption] = Field(default_factory=list)
    risks: list[CandidateRisk] = Field(default_factory=list)
    metrics: list[CandidateMetric] = Field(default_factory=list)
    uncertainties: list[CandidateUncertainty] = Field(default_factory=list)
    glossary_terms: list[CandidateGlossaryTerm] = Field(default_factory=list)


class CitationRecord(SageBriefModel):
    id: str = Field(pattern=r"^cit_[0-9]{4}$")
    chunk_id: str = Field(pattern=r"^chunk_[0-9]{3}$")
    page: int = Field(ge=1, le=60)
    quote: str = Field(min_length=12, max_length=700)


class MergedDocumentProfileCandidate(SageBriefModel):
    id: str = Field(pattern=r"^profile_[0-9]{3}$")
    chunk_id: str = Field(pattern=r"^chunk_[0-9]{3}$")
    document_type: str
    purpose: str
    structure_summary: str
    citation_ids: list[str] = Field(min_length=1)


class MergedItem(SageBriefModel):
    id: str
    item_type: str
    title: str
    details: dict[str, Any] = Field(default_factory=dict)
    chunk_ids: list[str] = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)


class MergedSectionAnalysis(SageBriefModel):
    prompt_version: str
    model: str
    document_hash: str
    document_profiles: list[MergedDocumentProfileCandidate] = Field(default_factory=list)
    citations: list[CitationRecord] = Field(default_factory=list)
    actors: list[MergedItem] = Field(default_factory=list)
    resources: list[MergedItem] = Field(default_factory=list)
    actor_relationships: list[MergedItem] = Field(default_factory=list)
    claims: list[MergedItem] = Field(default_factory=list)
    mechanisms: list[MergedItem] = Field(default_factory=list)
    mechanism_relationships: list[MergedItem] = Field(default_factory=list)
    evidence: list[MergedItem] = Field(default_factory=list)
    assumptions: list[MergedItem] = Field(default_factory=list)
    risks: list[MergedItem] = Field(default_factory=list)
    metrics: list[MergedItem] = Field(default_factory=list)
    uncertainties: list[MergedItem] = Field(default_factory=list)
    glossary_terms: list[MergedItem] = Field(default_factory=list)
    failed_chunks: list[str] = Field(default_factory=list)


class CitationMixin(SageBriefModel):
    citation_ids: list[CitationId] = Field(min_length=1, max_length=5)

    @field_validator("citation_ids")
    @classmethod
    def citation_ids_are_unique_and_well_formed(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("citation_ids must be unique")
        bad = [item for item in value if not re.fullmatch(r"ev_[0-9]{3}", item)]
        if bad:
            raise ValueError(f"invalid citation IDs: {', '.join(bad)}")
        return value


class Document(SageBriefModel):
    filename: str = Field(min_length=1, max_length=180)
    title: str = Field(min_length=1, max_length=240)
    domain: Literal["stablecoin", "sustainability", "other_technical"]
    document_type: str = Field(min_length=2, max_length=80)
    purpose: str = Field(min_length=20, max_length=600)
    language: Literal["en"]
    page_count: int = Field(ge=1, le=60)


class Template(SageBriefModel):
    id: Literal["stablecoin_system", "sustainability_impact", "generic_technical"]
    label: str = Field(min_length=2, max_length=80)
    selection_reason: str = Field(min_length=10, max_length=300)


class Overview(CitationMixin):
    one_sentence: str = Field(min_length=20, max_length=280)
    executive_summary: str = Field(min_length=80, max_length=1200)
    why_it_matters: str = Field(min_length=20, max_length=500)


class Actor(CitationMixin):
    id: str = Field(pattern=r"^actor_[0-9]{2}$")
    name: str = Field(min_length=1, max_length=120)
    actor_type: Literal[
        "issuer",
        "custodian",
        "market_maker",
        "user",
        "regulator",
        "organisation",
        "supplier",
        "affected_stakeholder",
        "verifier",
        "other",
    ]
    role: str = Field(min_length=10, max_length=400)
    incentives: str = Field(min_length=5, max_length=350)


class Claim(CitationMixin):
    id: str = Field(pattern=r"^claim_[0-9]{2}$")
    statement: str = Field(min_length=15, max_length=600)
    claim_type: Literal["descriptive", "mechanistic", "normative", "forecast", "outcome"]
    importance: Literal["high", "medium", "low"]
    qualification: str | None = Field(default=None, min_length=5, max_length=350)


class MechanismNode(SageBriefModel):
    id: str = Field(pattern=r"^node_[0-9]{2}$")
    label: str = Field(min_length=1, max_length=80)
    node_type: Literal["actor", "input", "process", "control", "output", "outcome", "external_factor"]
    description: str = Field(min_length=5, max_length=250)


class MechanismEdge(CitationMixin):
    id: str = Field(pattern=r"^edge_[0-9]{2}$")
    from_id: str = Field(pattern=r"^node_[0-9]{2}$")
    to_id: str = Field(pattern=r"^node_[0-9]{2}$")
    relation: Literal[
        "transfers_to",
        "enables",
        "produces",
        "depends_on",
        "constrains",
        "mitigates",
        "exposes",
        "measures",
        "changes",
    ]
    label: str = Field(min_length=2, max_length=120)


class Mechanism(CitationMixin):
    title: str = Field(min_length=3, max_length=120)
    summary: str = Field(min_length=30, max_length=700)
    nodes: list[MechanismNode] = Field(min_length=3, max_length=12)
    edges: list[MechanismEdge] = Field(min_length=2, max_length=20)


class Evidence(SageBriefModel):
    id: str = Field(pattern=r"^ev_[0-9]{3}$")
    page: int = Field(ge=1, le=60)
    section: str | None = Field(default=None, max_length=160)
    quote: str = Field(min_length=12, max_length=700)


class Assumption(CitationMixin):
    id: str = Field(pattern=r"^assumption_[0-9]{2}$")
    statement: str = Field(min_length=15, max_length=500)
    status: Literal["explicit", "inferred"]
    implication: str = Field(min_length=10, max_length=450)


class Risk(CitationMixin):
    id: str = Field(pattern=r"^risk_[0-9]{2}$")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=15, max_length=500)
    category: Literal[
        "technical",
        "economic",
        "liquidity",
        "governance",
        "legal",
        "regulatory",
        "environmental",
        "social",
        "operational",
        "market",
        "security",
        "measurement",
        "implementation",
        "greenwashing",
        "other",
    ]
    likelihood: Literal["not_stated", "low", "medium", "high"]
    impact: Literal["not_stated", "low", "medium", "high"]
    trade_off: str | None = Field(default=None, min_length=5, max_length=350)
    mitigation: str | None = Field(default=None, min_length=5, max_length=350)


class Metric(CitationMixin):
    id: str = Field(pattern=r"^metric_[0-9]{2}$")
    name: str = Field(min_length=2, max_length=100)
    definition: str = Field(min_length=10, max_length=400)
    value: str | None = Field(default=None, max_length=100)
    unit: str | None = Field(default=None, max_length=60)
    methodology: str | None = Field(default=None, max_length=500)


class Uncertainty(CitationMixin):
    id: str = Field(pattern=r"^uncertainty_[0-9]{2}$")
    issue: str = Field(min_length=10, max_length=350)
    why_uncertain: str = Field(min_length=10, max_length=400)
    decision_relevance: str = Field(min_length=10, max_length=350)


class GlossaryEntry(CitationMixin):
    term: str = Field(min_length=1, max_length=100)
    definition: str = Field(min_length=10, max_length=400)


class DiscussionQuestion(CitationMixin):
    id: str = Field(pattern=r"^question_[0-9]{2}$")
    question: str = Field(min_length=15, max_length=300)
    rationale: str = Field(min_length=15, max_length=400)


class ValidationSummary(SageBriefModel):
    schema_valid: bool
    citation_ids_valid: bool
    quotes_verified: bool
    doubleword_status: Literal["passed", "partial", "failed", "not_run"]
    synthesis_provider: Literal["ai&"]
    synthesis_model: str = Field(min_length=1, max_length=120)
    warnings: list[str] = Field(default_factory=list, max_length=20)


class Briefing(SageBriefModel):
    schema_version: Literal["1.0.0"]
    briefing_id: str = Field(pattern=r"^brief_[a-z0-9]{12}$")
    generated_at: datetime
    document: Document
    template: Template
    overview: Overview
    actors: list[Actor] = Field(min_length=2, max_length=12)
    claims: list[Claim] = Field(min_length=3, max_length=12)
    mechanism: Mechanism
    evidence: list[Evidence] = Field(min_length=3, max_length=40)
    assumptions: list[Assumption] = Field(min_length=1, max_length=10)
    risks: list[Risk] = Field(min_length=2, max_length=12)
    metrics: list[Metric] = Field(min_length=0, max_length=12)
    uncertainties: list[Uncertainty] = Field(min_length=1, max_length=10)
    glossary: list[GlossaryEntry] = Field(min_length=4, max_length=20)
    discussion_questions: list[DiscussionQuestion] = Field(min_length=5, max_length=5)
    validation: ValidationSummary

    @model_validator(mode="after")
    def enforce_invariants(self, info: ValidationInfo) -> "Briefing":
        context = info.context or {}
        errors: list[str] = []

        _append_unique_id_errors(errors, "actors", self.actors)
        _append_unique_id_errors(errors, "claims", self.claims)
        _append_unique_id_errors(errors, "mechanism nodes", self.mechanism.nodes)
        _append_unique_id_errors(errors, "mechanism edges", self.mechanism.edges)
        _append_unique_id_errors(errors, "evidence", self.evidence)
        _append_unique_id_errors(errors, "assumptions", self.assumptions)
        _append_unique_id_errors(errors, "risks", self.risks)
        _append_unique_id_errors(errors, "metrics", self.metrics)
        _append_unique_id_errors(errors, "uncertainties", self.uncertainties)
        _append_unique_id_errors(errors, "discussion questions", self.discussion_questions)

        evidence_ids = [item.id for item in self.evidence]
        evidence_id_set = set(evidence_ids)
        for owner, citation_ids in self._citation_groups():
            missing = [citation_id for citation_id in citation_ids if citation_id not in evidence_id_set]
            if missing:
                errors.append(f"{owner} has unresolved citation IDs: {', '.join(missing)}")

        node_ids = {node.id for node in self.mechanism.nodes}
        for edge in self.mechanism.edges:
            if edge.from_id == edge.to_id:
                errors.append(f"{edge.id} cannot self-loop")
            if edge.from_id not in node_ids:
                errors.append(f"{edge.id} references missing from_id {edge.from_id}")
            if edge.to_id not in node_ids:
                errors.append(f"{edge.id} references missing to_id {edge.to_id}")

        for evidence in self.evidence:
            if evidence.page > self.document.page_count:
                errors.append(f"{evidence.id} page {evidence.page} exceeds document page_count")

        expected_template = template_for_domain(self.document.domain)
        if self.template.id != expected_template:
            errors.append(f"template.id must be {expected_template!r} for domain {self.document.domain!r}")

        expected_filename = context.get("expected_filename")
        if expected_filename is not None and self.document.filename != expected_filename:
            errors.append("document.filename does not match application-derived filename")

        expected_page_count = context.get("expected_page_count")
        if expected_page_count is not None and self.document.page_count != expected_page_count:
            errors.append("document.page_count does not match application-derived page count")

        expected_template_id = context.get("expected_template_id")
        if expected_template_id is not None and self.template.id != expected_template_id:
            errors.append("template.id does not match classification-derived template")

        any_app_flag = (
            self.validation.schema_valid
            or self.validation.citation_ids_valid
            or self.validation.quotes_verified
        )
        if any_app_flag and not context.get("application_validated", False):
            errors.append("validation true flags may only be set by application validation code")

        pages_by_number: dict[int, str] | None = context.get("pages_by_number")
        if self.validation.quotes_verified:
            if not pages_by_number:
                errors.append("quotes_verified=true requires extracted page text context")
            else:
                failed = [
                    evidence.id
                    for evidence in self.evidence
                    if normalize_for_quote_match(evidence.quote)
                    not in normalize_for_quote_match(pages_by_number.get(evidence.page, ""))
                ]
                if failed:
                    errors.append(f"evidence quotes not found on claimed pages: {', '.join(failed)}")

        if len(self.discussion_questions) != 5:
            errors.append("exactly five discussion questions are required")

        if errors:
            raise ValueError("; ".join(errors))
        return self

    def _citation_groups(self) -> list[tuple[str, list[str]]]:
        groups: list[tuple[str, list[str]]] = [
            ("overview", self.overview.citation_ids),
            ("mechanism", self.mechanism.citation_ids),
        ]
        groups.extend((item.id, item.citation_ids) for item in self.actors)
        groups.extend((item.id, item.citation_ids) for item in self.claims)
        groups.extend((item.id, item.citation_ids) for item in self.mechanism.edges)
        groups.extend((item.id, item.citation_ids) for item in self.assumptions)
        groups.extend((item.id, item.citation_ids) for item in self.risks)
        groups.extend((item.id, item.citation_ids) for item in self.metrics)
        groups.extend((item.id, item.citation_ids) for item in self.uncertainties)
        groups.extend((item.term, item.citation_ids) for item in self.glossary)
        groups.extend((item.id, item.citation_ids) for item in self.discussion_questions)
        return groups


def template_for_domain(domain: str) -> str:
    return {
        "stablecoin": "stablecoin_system",
        "sustainability": "sustainability_impact",
        "other_technical": "generic_technical",
    }.get(domain, "generic_technical")


def _append_unique_id_errors(errors: list[str], label: str, values: list[Any]) -> None:
    ids = [item.id for item in values]
    duplicates = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
    if duplicates:
        errors.append(f"duplicate {label} IDs: {', '.join(duplicates)}")

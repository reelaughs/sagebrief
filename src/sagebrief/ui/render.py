from __future__ import annotations

from ..models import Briefing
from .diagrams import mechanism_graphviz


SECTION_NAMES = ("Overview", "Actors", "Mechanism", "Evidence & Risks", "Glossary", "Discussion")


def briefing_sections(briefing: Briefing) -> dict[str, str]:
    return {
        "Overview": briefing.overview.executive_summary,
        "Actors": "\n".join(actor.name for actor in briefing.actors),
        "Mechanism": briefing.mechanism.summary,
        "Evidence & Risks": "\n".join(risk.title for risk in briefing.risks),
        "Glossary": "\n".join(entry.term for entry in briefing.glossary),
        "Discussion": "\n".join(question.question for question in briefing.discussion_questions),
    }


def render_briefing(briefing: Briefing) -> None:
    import streamlit as st

    st.header(briefing.document.title)
    st.caption(
        f"{briefing.document.domain} | {briefing.document.document_type} | "
        f"{briefing.document.page_count} pages | {briefing.template.id}"
    )

    evidence_by_id = {item.id: item for item in briefing.evidence}
    tabs = st.tabs(list(SECTION_NAMES))

    with tabs[0]:
        st.subheader("Overview")
        st.write(briefing.overview.one_sentence)
        st.write(briefing.overview.executive_summary)
        st.write(briefing.overview.why_it_matters)
        _render_citations(briefing.overview.citation_ids, evidence_by_id)
        st.subheader("Central Claims")
        for claim in briefing.claims:
            st.markdown(f"**{claim.statement}**")
            st.write(claim.qualification or "")
            _render_citations(claim.citation_ids, evidence_by_id)

    with tabs[1]:
        for actor in briefing.actors:
            st.markdown(f"**{actor.name}**")
            st.write(actor.role)
            st.caption(actor.incentives)
            _render_citations(actor.citation_ids, evidence_by_id)

    with tabs[2]:
        st.write(briefing.mechanism.summary)
        st.graphviz_chart(mechanism_graphviz(briefing.mechanism))
        for edge in briefing.mechanism.edges:
            st.markdown(f"**{edge.label}**")
            _render_citations(edge.citation_ids, evidence_by_id)

    with tabs[3]:
        st.subheader("Assumptions")
        for assumption in briefing.assumptions:
            st.markdown(f"**{assumption.statement}**")
            st.write(assumption.implication)
            _render_citations(assumption.citation_ids, evidence_by_id)
        st.subheader("Risks")
        for risk in briefing.risks:
            st.markdown(f"**{risk.title}**")
            st.write(risk.description)
            st.caption(f"{risk.category} | likelihood: {risk.likelihood} | impact: {risk.impact}")
            _render_citations(risk.citation_ids, evidence_by_id)
        st.subheader("Metrics")
        for metric in briefing.metrics:
            st.markdown(f"**{metric.name}**")
            st.write(metric.definition)
            _render_citations(metric.citation_ids, evidence_by_id)
        st.subheader("Uncertainties")
        for uncertainty in briefing.uncertainties:
            st.markdown(f"**{uncertainty.issue}**")
            st.write(uncertainty.why_uncertain)
            _render_citations(uncertainty.citation_ids, evidence_by_id)

    with tabs[4]:
        for entry in briefing.glossary:
            st.markdown(f"**{entry.term}**")
            st.write(entry.definition)
            _render_citations(entry.citation_ids, evidence_by_id)

    with tabs[5]:
        for question in briefing.discussion_questions:
            st.markdown(f"**{question.question}**")
            st.write(question.rationale)
            _render_citations(question.citation_ids, evidence_by_id)


def _render_citations(citation_ids: list[str], evidence_by_id: dict) -> None:
    import streamlit as st

    for citation_id in citation_ids:
        evidence = evidence_by_id[citation_id]
        with st.expander(f"p. {evidence.page}"):
            if evidence.section:
                st.caption(evidence.section)
            st.write(evidence.quote)

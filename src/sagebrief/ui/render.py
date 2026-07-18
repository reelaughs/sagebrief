from __future__ import annotations

from collections import defaultdict

from ..models import Briefing
from .diagrams import actor_graphviz, mechanism_graphviz


SECTION_NAMES = (
    "Overview",
    "Actors",
    "Mechanism",
    "Evidence",
    "Quick Analysis & Review",
    "Glossary",
    "Discussion",
)


def briefing_sections(briefing: Briefing) -> dict[str, str]:
    return {
        "Overview": briefing.overview.executive_summary,
        "Actors": "\n".join(actor.name for actor in briefing.actors),
        "Mechanism": briefing.mechanism.summary,
        "Evidence": "\n".join(evidence.quote for evidence in briefing.evidence),
        "Quick Analysis & Review": "\n".join(
            [
                *(assumption.statement for assumption in briefing.assumptions),
                *(risk.title for risk in briefing.risks),
                *(metric.name for metric in briefing.metrics),
                *(uncertainty.issue for uncertainty in briefing.uncertainties),
            ]
        ),
        "Glossary": "\n".join(entry.term for entry in briefing.glossary),
        "Discussion": "\n".join(question.question for question in briefing.discussion_questions),
    }


def render_briefing(briefing: Briefing, *, is_fixture: bool = True) -> None:
    import streamlit as st

    st.markdown(
        _badge_row(
            [
                ("Fixture", is_fixture),
                ("Source-grounded in this document", briefing.validation.quotes_verified),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.header(_display_title(briefing, is_fixture=is_fixture))
    st.markdown(
        (
            f'<div class="sage-meta">{_domain_label(briefing.document.domain)} | '
            f"{_document_type_label(briefing.document.document_type, is_fixture=is_fixture)} | "
            f"{briefing.document.page_count} pages | {_template_label(briefing)}</div>"
        ),
        unsafe_allow_html=True,
    )

    evidence_by_id = {item.id: item for item in briefing.evidence}
    tabs = st.tabs(list(SECTION_NAMES))

    with tabs[0]:
        st.subheader("Overview")
        _statement_with_citations(briefing.overview.one_sentence, briefing.overview.citation_ids, evidence_by_id)
        _statement_with_citations(briefing.overview.executive_summary, briefing.overview.citation_ids, evidence_by_id)
        _statement_with_citations(briefing.overview.why_it_matters, briefing.overview.citation_ids, evidence_by_id)
        st.subheader("Central Claims")
        for claim in briefing.claims:
            _statement_with_citations(f"**{claim.statement}**", claim.citation_ids, evidence_by_id)
            if claim.qualification:
                st.write(claim.qualification)
            _item_spacer()

    with tabs[1]:
        st.subheader("Actor Map")
        st.graphviz_chart(actor_graphviz(briefing.actors, briefing.mechanism, briefing.evidence))
        st.subheader("Actors")
        for actor in briefing.actors:
            _statement_with_citations(f"**{actor.name}**", actor.citation_ids, evidence_by_id)
            st.write(actor.role)
            if actor.incentives and actor.incentives.lower() not in actor.name.lower():
                st.write(actor.incentives)
            _item_spacer()

    with tabs[2]:
        st.markdown('<h3 class="sage-section-heading">Mechanism Flow</h3>', unsafe_allow_html=True)
        _statement_with_citations(briefing.mechanism.summary, briefing.mechanism.citation_ids, evidence_by_id)
        try:
            st.graphviz_chart(mechanism_graphviz(briefing.mechanism))
        except Exception:
            for node in briefing.mechanism.nodes:
                st.markdown(f"**{_mechanism_node_title(node.label)}**")
                st.write(node.description)
        st.subheader("Flow evidence")
        for index, node in enumerate(briefing.mechanism.nodes, start=1):
            citation_ids = _node_citation_ids(briefing, node.id)
            if not citation_ids:
                continue
            _statement_with_citations(
                f"{index}. **{_mechanism_node_title(node.label)}** - {node.description}",
                citation_ids,
                evidence_by_id,
            )

    with tabs[3]:
        st.subheader("Evidence")
        for page, page_items in _group_by_page(briefing.evidence).items():
            with st.expander(f"Page {page}", expanded=page == 1):
                for evidence in page_items:
                    st.markdown(f"**{evidence.section or 'Source excerpt'}**")
                    st.write(evidence.quote)
                    _item_spacer("small")

    with tabs[4]:
        st.subheader("Assumptions")
        for assumption in briefing.assumptions:
            _statement_with_citations(f"**{assumption.statement}**", assumption.citation_ids, evidence_by_id)
            st.caption(_assumption_status_label(assumption.status))
            st.write(assumption.implication)
            _item_spacer()
        st.subheader("Risks and Trade-offs")
        for risk in briefing.risks:
            _statement_with_citations(f"**{risk.title}**", risk.citation_ids, evidence_by_id)
            st.write(risk.description)
            context = _risk_context(risk)
            if context:
                st.caption(context)
            if risk.trade_off:
                st.write(risk.trade_off)
            if risk.mitigation:
                st.write(risk.mitigation)
            _item_spacer()
        st.subheader("Metrics")
        for metric in briefing.metrics:
            _statement_with_citations(f"**{metric.name}**", metric.citation_ids, evidence_by_id)
            st.write(metric.definition)
            if metric.methodology:
                st.write(metric.methodology)
            _item_spacer()
        st.subheader("Uncertainties")
        for uncertainty in briefing.uncertainties:
            _statement_with_citations(f"**{uncertainty.issue}**", uncertainty.citation_ids, evidence_by_id)
            st.write(uncertainty.why_uncertain)
            st.write(uncertainty.decision_relevance)
            _item_spacer()

    with tabs[5]:
        for entry in briefing.glossary:
            _statement_with_citations(f"**{entry.term}**", entry.citation_ids, evidence_by_id)
            st.write(entry.definition)
            _item_spacer()

    with tabs[6]:
        st.metric("Questions", len(briefing.discussion_questions))
        for question in briefing.discussion_questions:
            _statement_with_citations(f"**{question.question}**", question.citation_ids, evidence_by_id)
            st.write(question.rationale)
            _item_spacer()


def _render_citations(citation_ids: list[str], evidence_by_id: dict) -> None:
    evidence_items = _evidence_for_ids(citation_ids, evidence_by_id)
    if not evidence_items:
        return
    _combined_citation_popover(evidence_items)


def _statement_with_citations(statement: str, citation_ids: list[str], evidence_by_id: dict) -> None:
    import streamlit as st

    st.markdown(statement)
    _render_citations(citation_ids, evidence_by_id)


def _citation_popover(evidence) -> None:
    import streamlit as st

    with st.popover(f"[p. {evidence.page}]", use_container_width=False):
        st.caption(evidence.section or "Source excerpt")
        st.write(evidence.quote)


def _combined_citation_popover(evidence_items: list) -> None:
    import streamlit as st

    with st.popover(_combined_citation_label(evidence_items), use_container_width=False):
        for page, page_items in _group_by_page(evidence_items).items():
            st.markdown(f"**Page {page}**")
            for evidence in page_items:
                st.caption(evidence.section or "Source excerpt")
                st.write(evidence.quote)


def _combined_citation_label(evidence_items: list) -> str:
    pages = sorted({evidence.page for evidence in evidence_items})
    if len(pages) == 1:
        return f"[p. {pages[0]}]"
    if pages == list(range(pages[0], pages[-1] + 1)):
        dash = "\N{EN DASH}"
        return f"[pp. {pages[0]}{dash}{pages[-1]}]"
    return "[Sources: pp. " + ", ".join(str(page) for page in pages) + "]"


def _group_by_page(evidence_items: list) -> dict[int, list]:
    grouped: dict[int, list] = defaultdict(list)
    for evidence in evidence_items:
        grouped[evidence.page].append(evidence)
    return dict(sorted(grouped.items()))


def _evidence_for_ids(citation_ids: list[str], evidence_by_id: dict) -> list:
    seen: set[str] = set()
    evidence_items = []
    for citation_id in citation_ids:
        if citation_id in seen:
            continue
        seen.add(citation_id)
        evidence_items.append(evidence_by_id[citation_id])
    return evidence_items


def _node_citation_ids(briefing: Briefing, node_id: str) -> list[str]:
    citation_ids: list[str] = []
    for edge in briefing.mechanism.edges:
        if edge.from_id == node_id or edge.to_id == node_id:
            for citation_id in edge.citation_ids:
                if citation_id not in citation_ids:
                    citation_ids.append(citation_id)
    return citation_ids


def _mechanism_node_title(label: str) -> str:
    for separator in (" - ", " — ", " – "):
        if separator in label:
            actor, action = label.split(separator, 1)
            return f"{actor.strip()} - {action.strip()}"
    return label


def _badge_row(items: list[tuple[str, bool]]) -> str:
    badges = [f'<span class="sage-badge">{label}</span>' for label, show in items if show]
    return "".join(badges)


def _display_title(briefing: Briefing, *, is_fixture: bool) -> str:
    domain_titles = {
        "stablecoin": "SageBrief Stablecoin",
        "sustainability": "SageBrief Sustainability",
        "other_technical": "SageBrief Technical Brief",
    }
    return domain_titles.get(briefing.document.domain, briefing.document.title)


def _domain_label(domain: str) -> str:
    return {"stablecoin": "Stablecoin briefing"}.get(domain, domain.replace("_", " ").title())


def _document_type_label(document_type: str, *, is_fixture: bool) -> str:
    if is_fixture:
        return "Synthetic demo brief"
    return document_type.replace("_", " ").title()


def _template_label(briefing: Briefing) -> str:
    return briefing.template.label


def _actor_type_label(actor_type: str) -> str:
    return actor_type.replace("_", " ").title()


def _assumption_status_label(status: str) -> str:
    return {"explicit": "Stated in the document", "inferred": "Inferred from cited text"}.get(
        status, status.replace("_", " ").title()
    )


def _risk_context(risk) -> str:
    parts = [_enum_label(risk.category) + " risk"]
    if risk.likelihood == "not_stated" and risk.impact == "not_stated":
        parts.append("The paper does not estimate the likelihood or impact of this risk.")
    elif risk.likelihood == "not_stated":
        parts.append(f"The paper does not estimate likelihood. Potential impact: {_enum_label(risk.impact)}.")
    elif risk.impact == "not_stated":
        parts.append(f"Likelihood: {_enum_label(risk.likelihood)}. The paper does not estimate impact.")
    else:
        parts.append(f"Likelihood: {_enum_label(risk.likelihood)}. Potential impact: {_enum_label(risk.impact)}.")
    return " ".join(parts)


def _enum_label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def _item_spacer(size: str = "standard") -> None:
    import streamlit as st

    class_name = "sage-section-spacer" if size == "small" else "sage-item-spacer"
    st.markdown(f'<div class="{class_name}"></div>', unsafe_allow_html=True)

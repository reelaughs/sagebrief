from __future__ import annotations

from ..models import Actor, Evidence, Mechanism


def mechanism_graphviz(mechanism: Mechanism) -> str:
    control_ids = {node.id for node in mechanism.nodes if node.node_type == "control"}
    lines = [
        "digraph SageBriefMechanism {",
        "  graph [rankdir=LR, bgcolor=\"transparent\", splines=ortho, nodesep=0.45, ranksep=0.8];",
        "  node [shape=plain, margin=0, fontname=\"Arial\"];",
        (
            "  edge [color=\"#176caa\", fontcolor=\"#176caa\", fontname=\"Arial\", "
            "fontsize=9, arrowsize=0.75, penwidth=1.35];"
        ),
    ]
    for node in mechanism.nodes:
        lines.append(f'  "{_escape(node.id)}" [label=<{_node_table_label(node)}>];')
    support_edges = []
    for edge in mechanism.edges:
        if not edge.citation_ids:
            continue
        attrs = [f'label="{_escape(edge.label)}"']
        if edge.from_id in control_ids or edge.to_id in control_ids:
            attrs.extend(["style=dashed", "constraint=false", 'color="#5aaee8"', 'fontcolor="#176caa"'])
            support_edges.append(edge)
        lines.append(
            f'  "{_escape(edge.from_id)}" -> "{_escape(edge.to_id)}" [{", ".join(attrs)}];'
        )
    for edge in support_edges:
        lines.append(f'  {{ rank=same; "{_escape(edge.from_id)}"; "{_escape(edge.to_id)}"; }}')
    lines.append("}")
    return "\n".join(lines)


def actor_graphviz(actors: list[Actor], mechanism: Mechanism, evidence: list[Evidence]) -> str:
    actor_lookup = {actor.name.lower(): actor for actor in actors}
    evidence_text_by_id = {item.id: item.quote.lower() for item in evidence}
    lines = [
        "digraph SageBriefActors {",
        "  graph [rankdir=LR, bgcolor=\"transparent\", splines=true];",
        (
            "  node [shape=box, style=\"rounded,filled\", fillcolor=\"white\", "
            "color=\"#b9e1ff\", fontname=\"Arial\", fontcolor=\"#12344d\"];"
        ),
        "  edge [color=\"#176caa\", fontcolor=\"#176caa\", fontname=\"Arial\", fontsize=9];",
    ]
    for actor in actors:
        lines.append(f'  "{_escape(actor.id)}" [label="{_escape(actor.name)}"];')

    connector_nodes = _supported_connector_nodes(actors, evidence_text_by_id)
    lines.append(
        "  node [shape=ellipse, style=\"filled\", fillcolor=\"#eaf7ff\", "
        "color=\"#8bcfff\", fontname=\"Arial\", fontcolor=\"#176caa\"];"
    )
    for connector_id, label in connector_nodes.items():
        lines.append(f'  "{connector_id}" [label="{_escape(label)}"];')

    for relation in _supported_actor_relations(actors, evidence_text_by_id, connector_nodes):
        lines.append(
            f'  "{_escape(relation[0])}" -> "{_escape(relation[1])}" [label="{_escape(relation[2])}"];'
        )

    lines.append("}")
    return "\n".join(lines)


def _supported_connector_nodes(actors: list[Actor], evidence_text_by_id: dict[str, str]) -> dict[str, str]:
    text = " ".join(evidence_text_by_id.values())
    connectors: dict[str, str] = {}
    if "token" in text:
        connectors["connector_tokens"] = "Tokens"
    if "reserve" in text:
        connectors["connector_reserves"] = "Reserves"
    return connectors


def _supported_actor_relations(
    actors: list[Actor],
    evidence_text_by_id: dict[str, str],
    connector_nodes: dict[str, str],
) -> list[tuple[str, str, str]]:
    by_type = {actor.actor_type: actor for actor in actors}
    relations: list[tuple[str, str, str]] = []

    issuer = by_type.get("issuer")
    user = by_type.get("user")
    custodian = by_type.get("custodian")
    market_maker = by_type.get("market_maker")

    if (
        "connector_tokens" in connector_nodes
        and issuer
        and _actor_evidence_mentions(issuer, evidence_text_by_id, ("creates tokens", "mints tokens"))
    ):
        relations.append((issuer.id, "connector_tokens", "mints"))

    if (
        "connector_tokens" in connector_nodes
        and user
        and _actor_evidence_mentions(user, evidence_text_by_id, ("redeem tokens", "redeems tokens"))
    ):
        relations.append((user.id, "connector_tokens", "redeems"))

    if (
        "connector_reserves" in connector_nodes
        and custodian
        and _actor_evidence_mentions(custodian, evidence_text_by_id, ("reserve assets", "reserves"))
    ):
        relations.append((custodian.id, "connector_reserves", "holds"))
        if "connector_tokens" in connector_nodes:
            relations.append(("connector_reserves", "connector_tokens", "backs redemption"))

    if (
        "connector_tokens" in connector_nodes
        and market_maker
        and _actor_evidence_mentions(market_maker, evidence_text_by_id, ("token price", "keep the token"))
    ):
        relations.append((market_maker.id, "connector_tokens", "supports price"))

    return relations


def _actor_evidence_mentions(
    actor: Actor,
    evidence_text_by_id: dict[str, str],
    phrases: tuple[str, ...],
) -> bool:
    actor_text = " ".join(evidence_text_by_id.get(citation_id, "") for citation_id in actor.citation_ids)
    return any(phrase in actor_text for phrase in phrases)


def _match_actor(actor_lookup: dict[str, Actor], label: str) -> Actor | None:
    normalized = label.lower()
    for name, actor in actor_lookup.items():
        if normalized.startswith(name):
            return actor
    for name, actor in actor_lookup.items():
        if name in normalized or normalized in name:
            return actor
    return None


def _node_text(node) -> str:
    if node is None:
        return ""
    return f"{node.label} {node.description}"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _node_table_label(node) -> str:
    actor, action = _actor_action_label(node.label)
    border_color = "#8bcfff" if node.node_type == "control" else "#4eb3ff"
    actor_bg = "#dff3ff" if node.node_type == "control" else "#eaf7ff"
    action_bg = "#f7fcff" if node.node_type == "control" else "white"
    rows = []
    if actor:
        rows.append(
            (
                f'<TR><TD BGCOLOR="{actor_bg}" ALIGN="LEFT">'
                f'<FONT POINT-SIZE="10" COLOR="#176caa">{_html_escape(actor)}</FONT>'
                "</TD></TR>"
            )
        )
    rows.append(
        (
            f'<TR><TD BGCOLOR="{action_bg}" ALIGN="LEFT">'
            f'<FONT POINT-SIZE="11" COLOR="#12344d"><B>{_html_escape(action)}</B></FONT>'
            "</TD></TR>"
        )
    )
    return (
        f'<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="6" COLOR="{border_color}">'
        + "".join(rows)
        + "</TABLE>"
    )


def _actor_action_label(label: str) -> tuple[str, str]:
    for separator in (" - ", " — ", " – "):
        if separator in label:
            actor, action = label.split(separator, 1)
            return actor.strip(), action.strip()
    return "", label.strip()


def _html_escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

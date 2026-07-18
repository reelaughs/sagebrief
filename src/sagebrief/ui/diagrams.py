from __future__ import annotations

from ..models import Mechanism


def mechanism_graphviz(mechanism: Mechanism) -> str:
    lines = ["digraph SageBriefMechanism {", "  rankdir=LR;", "  node [shape=box];"]
    for node in mechanism.nodes:
        lines.append(f'  "{_escape(node.id)}" [label="{_escape(node.label)}"];')
    for edge in mechanism.edges:
        lines.append(
            f'  "{_escape(edge.from_id)}" -> "{_escape(edge.to_id)}" [label="{_escape(edge.label)}"];'
        )
    lines.append("}")
    return "\n".join(lines)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')

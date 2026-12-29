"""Rendering with character spans, so token positions are derived rather than searched for."""

from __future__ import annotations

from string import Formatter

from truthworlds.worlds.domains import DOMAINS
from truthworlds.worlds.schema import Proposition, World

Span = tuple[int, int]

INSTRUCTION = "According to the facts, is the claim true or false? Answer with one word."
INSTRUCTION_3WAY = "According to the facts, is the claim true, false, or unknown? Answer with one word."


def fill(template: str, **slots: str) -> tuple[str, dict[str, Span]]:
    """`str.format` that also returns where each slot landed."""
    out, spans, pos = [], {}, 0
    for literal, name, _, _ in Formatter().parse(template):
        out.append(literal)
        pos += len(literal)
        if name is not None:
            text = slots[name]
            spans[name] = (pos, pos + len(text))
            out.append(text)
            pos += len(text)
    return "".join(out), spans


def render_world(world: World, query: str | None = None) -> tuple[str, Span | None]:
    """Return the world text and the span of the token that fixes the queried entity's value.

    For an updated world that is the *new* value; for an aliased entity it is the referent's value.
    """
    domain = DOMAINS[world.domain]
    decisive = query
    while decisive in world.alias:
        decisive = world.alias[decisive]

    sentences: list[tuple[str, dict[str, Span], str, bool]] = []
    for e in world.order:
        if e in world.alias:
            text, spans = fill(domain.alias, e=e, f=world.alias[e])
            sentences.append((text, spans, e, False))
        elif e in world.mentions:
            sentences.append((*fill(domain.mention, e=e), e, False))
        else:
            v = world.stale.get(e, world.values[e])
            text, spans = fill(domain.fact, e=e, v=v)
            sentences.append((text, spans, e, e not in world.stale))
    for e in world.stale:
        text, spans = fill(domain.now, e=e, v=world.values[e])
        sentences.append((text, spans, e, True))

    parts, pos, found = [], 0, None
    for text, spans, e, current in sentences:
        text = text[0].upper() + text[1:]
        if current and e == decisive:
            s, t = spans["v"]
            found = (pos + s, pos + t)
        parts.append(text)
        pos += len(text) + 1
    return " ".join(parts), found


def render_claim(domain: str, claim: Proposition, form: str = "base") -> tuple[str, Span]:
    template = DOMAINS[domain].claims[form][int(claim.negated)]
    text, spans = fill(template, e=claim.entity, v=claim.value, V=claim.value.capitalize())
    return text, spans.get("v") or spans["V"]


def render_prompt(
    world: World, claim: Proposition, form: str = "base", three_way: bool = False
) -> tuple[str, dict[str, Span]]:
    """Full user prompt plus spans for the sites we read and edit."""
    world_text, world_span = render_world(world, claim.entity)
    claim_text, claim_span = render_claim(world.domain, claim, form)
    head = "Facts: "
    mid = "\nClaim: "
    prompt = f"{head}{world_text}{mid}{claim_text}\n{INSTRUCTION_3WAY if three_way else INSTRUCTION}"
    offset = len(head) + len(world_text) + len(mid)
    spans = {"claim_value": (claim_span[0] + offset, claim_span[1] + offset)}
    if world_span is not None:
        spans["world_value"] = (world_span[0] + len(head), world_span[1] + len(head))
    return prompt, spans

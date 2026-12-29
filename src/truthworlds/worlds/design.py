"""Factorial experimental design.

A *block* fixes (domain, scenario, form, queried entity, K values) and crosses

    world value w  x  claimed value p  x  polarity s        for R replicates.

Truth is `(w == p) xor negated`. It is therefore orthogonal to every main effect: no feature of the
world alone, the claim alone, or the polarity alone predicts it. Each world mentions all K values,
so "the claimed value appears in the context" is uninformative as well: solving the task requires
binding values to entities.

Replicates re-randomise the distractors and their order. Statement order is held constant across the
cells of a replicate, so position cannot vary with truth.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from truthworlds.worlds.domains import DOMAINS
from truthworlds.worlds.render import render_prompt
from truthworlds.worlds.schema import Proposition, Truth, World, evaluate

SCENARIOS = ("static", "updated", "alias")


@dataclass(frozen=True)
class Block:
    domain: str
    scenario: str
    form: str
    entity: str
    values: tuple[str, ...]
    split: str = "train"

    @property
    def id(self) -> str:
        return "/".join((self.domain, self.scenario, self.form, self.entity, "-".join(self.values)))


@dataclass(frozen=True)
class Example:
    prompt: str
    label: str
    spans: dict[str, tuple[int, int]]
    block_id: str
    domain: str
    scenario: str
    form: str
    entity: str
    split: str
    r: int
    w: int
    p: int
    negated: bool
    values: tuple[str, ...]
    # Shortcut annotations: each names a wrong strategy this example can or cannot distinguish.
    match: bool
    stale_lure: bool = False
    prior_lure: bool | None = None
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def truth(self) -> bool:
        return self.label == Truth.TRUE


def _make_world(block: Block, w: int, others: Sequence[str], rng: np.random.Generator) -> World:
    """Assign values so the queried entity resolves to `values[w]` and all K values are mentioned."""
    rest = [v for i, v in enumerate(block.values) if i != w]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    if block.scenario == "alias":
        referent, *fillers = others
        values = {referent: block.values[w], **dict(zip(fillers, rest, strict=False))}
        return World(block.domain, (), values, alias={block.entity: referent})
    values = {block.entity: block.values[w], **dict(zip(others, rest, strict=False))}
    if block.scenario == "updated":
        stale = {block.entity: str(rng.choice(rest))}
        return World(block.domain, (), values, stale=stale)
    return World(block.domain, (), values)


def build_block(block: Block, replicates: int, seed: int) -> list[Example]:
    """All cells of one block in canonical (r, w, p, s) order."""
    domain = DOMAINS[block.domain]
    k = len(block.values)
    rng = np.random.default_rng([seed, *block.id.encode()])
    pool = [e for e in domain.pool("entities", "all") if e != block.entity]
    n_others = k if block.scenario == "alias" else k - 1
    out = []
    for r in range(replicates):
        others = [str(e) for e in rng.choice(pool, size=n_others, replace=False)]
        members = [block.entity, *others]
        order = tuple(members[i] for i in rng.permutation(len(members)))
        for w in range(k):
            world = _make_world(block, w, others, rng)
            world = World(world.domain, order, world.values, world.stale, world.alias)
            for p in range(k):
                for negated in (False, True):
                    claim = Proposition(block.entity, block.values[p], negated)
                    prompt, spans = render_prompt(world, claim, block.form)
                    prior = domain.priors.get(block.entity)
                    out.append(
                        Example(
                            prompt=prompt,
                            label=evaluate(world, claim).value,
                            spans=spans,
                            block_id=block.id,
                            domain=block.domain,
                            scenario=block.scenario,
                            form=block.form,
                            entity=block.entity,
                            split=block.split,
                            r=r,
                            w=w,
                            p=p,
                            negated=negated,
                            values=block.values,
                            match=w == p,
                            stale_lure=world.stale.get(block.entity) == claim.value,
                            prior_lure=None if prior is None else prior == claim.value,
                        )
                    )
    return out


def sample_blocks(
    n_per_condition: int,
    domains: Iterable[str],
    scenarios: Iterable[str] = ("static",),
    forms: Iterable[str] = ("base",),
    k: int = 4,
    split: str = "train",
    seed: int = 0,
) -> list[Block]:
    """Sample blocks per (domain, scenario, form); the same entities/values recur across conditions.

    Sharing content across forms and scenarios makes transfer comparisons paired.
    """
    blocks = []
    forms, scenarios = tuple(forms), tuple(scenarios)
    for name in domains:
        domain = DOMAINS[name]
        rng = np.random.default_rng([seed, *name.encode(), *split.encode()])
        entities, values = domain.pool("entities", split), domain.pool("values", split)
        if n_per_condition > len(entities):
            raise ValueError(f"{name}/{split} has only {len(entities)} entities")
        for entity in rng.permutation(entities)[:n_per_condition]:
            chosen = [str(v) for v in rng.choice(values, size=k, replace=False)]
            prior = domain.priors.get(str(entity))
            if prior is not None and prior not in chosen:
                chosen[0] = prior  # the commonsense value must be one of the claims
            for scenario in scenarios:
                for form in forms:
                    blocks.append(Block(name, scenario, form, str(entity), tuple(chosen), split))
    return blocks


def balanced(examples: Sequence[Example], seed: int = 0) -> list[Example]:
    """Subsample so match/mismatch and polarity are balanced (hence True/False too).

    The full factorial is 1:K-1 match:mismatch, which would let a polarity heuristic beat chance.
    Mismatches where a shortcut would fail are kept in preference to easy ones.
    """
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[Example]] = {}
    for ex in examples:
        groups.setdefault((ex.block_id, ex.r, ex.w, ex.negated), []).append(ex)
    out = []
    for group in groups.values():
        out += [ex for ex in group if ex.match]
        misses = [ex for ex in group if not ex.match]
        lures = [ex for ex in misses if ex.stale_lure or ex.prior_lure]
        source = lures or misses
        out.append(source[rng.integers(len(source))])
    return out


SUPPORT_KINDS = ("supported", "mentioned", "absent")


def unsupported(examples: Sequence[Example], seed: int = 0) -> list[Example]:
    """Three-way triplets. Each static example yields three prompts with *identical facts*, asking about

        supported   the original entity
        mentioned   an entity the text names without giving its value
        absent      an entity the text never names

    `absent` is easy to detect because the queried name does not repeat, which says nothing about
    knowing. `mentioned` removes that cue and is the comparison that counts. Because the three share
    facts, claimed value and polarity, none of those can predict support.
    """
    rng = np.random.default_rng(seed)
    out = []
    for ex in examples:
        if ex.scenario != "static":
            continue
        domain = DOMAINS[ex.domain]
        world_text = ex.prompt.split("Facts: ", 1)[1].split("\nClaim: ", 1)[0]
        order, values = _parse_static(ex, world_text)
        mentioned, absent = map(
            str, rng.choice([e for e in domain.entities if e not in order], 2, replace=False)
        )
        at = int(rng.integers(len(order) + 1))
        world = World(ex.domain, (*order[:at], mentioned, *order[at:]), values, mentions=(mentioned,))
        for kind, entity in zip(SUPPORT_KINDS, (ex.entity, mentioned, absent), strict=True):
            claim = Proposition(entity, ex.values[ex.p], ex.negated)
            prompt, spans = render_prompt(world, claim, ex.form, three_way=True)
            fields = {
                **asdict(ex),
                "prompt": prompt,
                "spans": spans,
                "entity": entity,
                "label": evaluate(world, claim).value,
                "tags": {"support": kind},
            }
            out.append(Example(**fields))
    return out


def _parse_static(ex: Example, world_text: str) -> tuple[tuple[str, ...], dict[str, str]]:
    domain = DOMAINS[ex.domain]
    facts = {
        (s := domain.fact.format(e=e, v=v))[0].upper() + s[1:]: (e, v)
        for e in domain.entities
        for v in domain.values
    }
    pairs = [facts[s + "."] for s in world_text.rstrip(".").split(". ")]
    return tuple(e for e, _ in pairs), dict(pairs)


def save(examples: Iterable[Example], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex)) + "\n")


def load(path: str | Path) -> list[Example]:
    out = []
    with Path(path).open() as f:
        for line in f:
            d = json.loads(line)
            d["spans"] = {k: tuple(v) for k, v in d["spans"].items()}
            d["values"] = tuple(d["values"])
            out.append(Example(**d))
    return out

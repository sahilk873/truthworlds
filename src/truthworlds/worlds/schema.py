"""Symbolic worlds and propositions. Labels come from evaluation here, never from text or a model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Truth(StrEnum):
    TRUE = "True"
    FALSE = "False"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class World:
    """A complete state: `values` holds the *current* value of each explicitly described entity.

    `stale` records superseded values (stated first, later overwritten).
    `mentions` lists entities that are named without any value being stated.
    `alias` maps an entity to another that shares its value; its own value is never stated.
    """

    domain: str
    order: tuple[str, ...]
    values: dict[str, str]
    stale: dict[str, str] = field(default_factory=dict)
    alias: dict[str, str] = field(default_factory=dict)
    mentions: tuple[str, ...] = ()

    def value_of(self, entity: str) -> str | None:
        seen = set()
        while entity in self.alias:
            if entity in seen:
                raise ValueError(f"alias cycle through {entity!r}")
            seen.add(entity)
            entity = self.alias[entity]
        return self.values.get(entity)


@dataclass(frozen=True)
class Proposition:
    entity: str
    value: str
    negated: bool = False


def evaluate(world: World, claim: Proposition) -> Truth:
    actual = world.value_of(claim.entity)
    if actual is None:
        return Truth.UNKNOWN
    return Truth.TRUE if (actual == claim.value) != claim.negated else Truth.FALSE

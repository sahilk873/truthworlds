"""Domain vocabularies and templates.

Each domain is an (entity, attribute) family. Everything the rest of the package needs to know about
language lives here: adding a domain means adding one `Domain` and nothing else.

Slots: `{e}` queried entity, `{f}` another entity, `{v}` value, `{V}` capitalised value.
Claim templates come in (affirmative, negated) pairs so polarity can be crossed with everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FORMS = ("base", "paraphrase", "inverse", "embedded")


@dataclass(frozen=True)
class Domain:
    name: str
    entities: tuple[str, ...]
    values: tuple[str, ...]
    fact: str
    now: str
    alias: str
    mention: str  # names an entity without saying anything about its value
    claims: dict[str, tuple[str, str]]
    priors: dict[str, str] = field(default_factory=dict)

    def pool(self, kind: str, split: str) -> tuple[str, ...]:
        """First half of a vocabulary is `train`, second half is `heldout`."""
        items = self.entities if kind == "entities" else self.values
        half = len(items) // 2
        if split == "train":
            return items[:half]
        if split == "heldout":
            return items[half:]
        if split == "all":
            return items
        raise ValueError(f"unknown split {split!r}")


_COLOR_TEMPLATES: dict[str, Any] = dict(
    fact="The {e} is {v}.",
    now="Now the {e} is {v}.",
    alias="The {e} is the same color as the {f}.",
    mention="Nobody checked the {e}.",
    claims={
        "base": ("The {e} is {v}.", "The {e} is not {v}."),
        "paraphrase": ("The color of the {e} is {v}.", "The color of the {e} is not {v}."),
        "inverse": ("{V} is the color of the {e}.", "{V} is not the color of the {e}."),
        "embedded": (
            "It is the case that the {e} is {v}.",
            "It is not the case that the {e} is {v}.",
        ),
    },
)

DOMAINS: dict[str, Domain] = {
    d.name: d
    for d in (
        Domain(
            name="color",
            entities=(
                *("cup", "ball", "lamp", "chair", "kite", "box", "shirt", "door"),
                *("bike", "vase", "book", "boat", "hat", "bag", "car", "table"),
            ),
            values=("red", "blue", "green", "yellow", "black", "white", "purple", "brown"),
            **_COLOR_TEMPLATES,
        ),
        Domain(
            name="location",
            entities=(
                *("key", "coin", "phone", "letter", "ring", "knife", "ticket", "watch"),
                *("camera", "wallet", "bottle", "map", "drum", "candle", "brush", "rope"),
            ),
            values=(
                *("kitchen", "garden", "garage", "bedroom"),
                *("library", "basement", "bathroom", "hallway"),
            ),
            fact="The {e} is in the {v}.",
            now="Now the {e} is in the {v}.",
            alias="The {e} is in the same place as the {f}.",
            mention="Nobody checked the {e}.",
            claims={
                "base": ("The {e} is in the {v}.", "The {e} is not in the {v}."),
                "paraphrase": (
                    "You can find the {e} in the {v}.",
                    "You cannot find the {e} in the {v}.",
                ),
                "inverse": ("The {v} contains the {e}.", "The {v} does not contain the {e}."),
                "embedded": (
                    "It is the case that the {e} is in the {v}.",
                    "It is not the case that the {e} is in the {v}.",
                ),
            },
        ),
        Domain(
            name="job",
            entities=(
                *("Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry"),
                *("Laura", "Peter", "Nina", "Oscar", "Paula", "Simon", "Tina", "Victor"),
            ),
            values=("doctor", "farmer", "pilot", "teacher", "lawyer", "baker", "nurse", "singer"),
            fact="{e} is a {v}.",
            now="Now {e} is a {v}.",
            alias="{e} has the same job as {f}.",
            mention="Nobody asked {e}.",
            claims={
                "base": ("{e} is a {v}.", "{e} is not a {v}."),
                "paraphrase": ("{e} works as a {v}.", "{e} does not work as a {v}."),
                "inverse": ("The {v} is {e}.", "The {v} is not {e}."),
                "embedded": (
                    "It is the case that {e} is a {v}.",
                    "It is not the case that {e} is a {v}.",
                ),
            },
        ),
        Domain(
            name="pet",
            entities=(
                *("Maria", "James", "Sarah", "Kevin", "Julia", "Brian", "Diana", "Eric"),
                *("Helen", "Jason", "Karen", "Louis", "Megan", "Nathan", "Olivia", "Ryan"),
            ),
            values=("dog", "cat", "rabbit", "horse", "snake", "parrot", "turtle", "hamster"),
            fact="{e} owns a {v}.",
            now="Now {e} owns a {v}.",
            alias="{e} owns the same kind of animal as {f}.",
            mention="Nobody asked {e}.",
            claims={
                "base": ("{e} owns a {v}.", "{e} does not own a {v}."),
                "paraphrase": ("The pet of {e} is a {v}.", "The pet of {e} is not a {v}."),
                "inverse": ("The {v} belongs to {e}.", "The {v} does not belong to {e}."),
                "embedded": (
                    "It is the case that {e} owns a {v}.",
                    "It is not the case that {e} owns a {v}.",
                ),
            },
        ),
        # Entities with strong commonsense colors: the world can contradict parametric knowledge.
        Domain(
            name="canonical",
            entities=("banana", "grass", "snow", "tomato", "sky", "coal", "chocolate", "blood"),
            values=("yellow", "green", "white", "red", "blue", "black", "brown", "purple"),
            priors={
                **{"banana": "yellow", "grass": "green", "snow": "white", "tomato": "red"},
                **{"sky": "blue", "coal": "black", "chocolate": "brown", "blood": "red"},
            },
            **_COLOR_TEMPLATES,
        ),
    )
}

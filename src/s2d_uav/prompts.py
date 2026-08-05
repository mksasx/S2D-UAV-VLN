from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Formatter

from .protocols import get_protocol

TEMPLATE_NAMES = (
    "navigation_system",
    "action_contract",
    "structured_history",
    "history_frame",
    "landmark",
    "grounding_query",
    "observation_summary",
    "loc_status",
)


@dataclass(frozen=True, slots=True)
class PromptCatalog:
    """Strict prompt registry backed by release files or packaged resources."""

    templates: dict[str, str]
    source: str

    @classmethod
    def load(cls, directory: str | Path | None = None) -> PromptCatalog:
        templates: dict[str, str] = {}
        if directory:
            root = Path(directory)
            if not root.is_dir():
                raise FileNotFoundError(f"Prompt directory does not exist: {root}")
            for name in TEMPLATE_NAMES:
                path = root / f"{name}.txt"
                if not path.is_file():
                    raise FileNotFoundError(f"Required prompt template does not exist: {path}")
                templates[name] = path.read_text(encoding="utf-8")
            source = str(root.resolve())
        else:
            root = files("s2d_uav.assets")
            for name in TEMPLATE_NAMES:
                templates[name] = root.joinpath(f"{name}.txt").read_text(encoding="utf-8")
            source = "package:s2d_uav.assets"
        empty = [name for name, template in templates.items() if not template.strip()]
        if empty:
            raise ValueError(f"Prompt templates cannot be empty: {empty}")
        return cls(templates=templates, source=source)

    def render(self, name: str, **values: object) -> str:
        try:
            template = self.templates[name]
        except KeyError as error:
            raise KeyError(f"Unknown prompt template {name!r}") from error
        fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }
        missing = fields - values.keys()
        unexpected = values.keys() - fields
        if missing or unexpected:
            raise ValueError(
                f"Template {name!r} arguments mismatch: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        return template.format_map(values).strip()

    def navigation_contract(self, protocol_name: str, actions: list[str]) -> str:
        protocol = get_protocol(protocol_name)
        indexed_actions = " | ".join(f"{index}:{action}" for index, action in enumerate(actions))
        if protocol.success_requires_stop:
            termination_rule = (
                "Select STOP only when policy-visible evidence supports task completion; "
                "this protocol requires STOP with the adapter's straight-line distance at most "
                "the configured radius for success. Do not infer the hidden goal coordinate."
            )
        elif protocol.success_requires_episode_end:
            comparator = "at most" if protocol.threshold_inclusive else "less than"
            termination_rule = (
                "STOP voluntarily ends the episode. Official success is measured at episode end "
                f"using {protocol.distance_dimensions.upper()} distance {comparator} the configured "
                "radius; do not infer the hidden goal coordinate."
            )
        else:
            comparator = "at most" if protocol.threshold_inclusive else "less than"
            termination_rule = (
                "STOP voluntarily ends the episode, but this protocol does not require STOP for "
                f"success. Success uses {protocol.distance_dimensions.upper()} distance {comparator} "
                "the configured radius."
            )
        system = self.render("navigation_system")
        contract = self.render(
            "action_contract",
            protocol=protocol.name,
            actions=indexed_actions,
            termination_rule=termination_rule,
        )
        return f"{system}\n\n{contract}"

    def loc_status(self, active: bool, frontier: str | None) -> str:
        return self.render(
            "loc_status",
            active=str(active).lower(),
            frontier=frontier or "none",
        )

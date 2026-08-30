"""User-specified preferences that stack on top of learned profile affinities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class UserPreferences:
    preferred_styles: list[str] = field(default_factory=list)
    preferred_countries: list[str] = field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    boost_strength: float = 1.0
    vibe_profile_path: Path | None = None

    def is_empty(self) -> bool:
        return (
            not self.preferred_styles
            and not self.preferred_countries
            and self.year_from is None
            and self.year_to is None
        )

    @classmethod
    def from_config(cls, config) -> "UserPreferences":
        """Build preferences from the ``preferences:`` block in config YAML.

        This is the non-interactive counterpart to :func:`ui.wizard.run_wizard` —
        lets a user pin explicit styles/countries/years by editing the config
        file instead of answering prompts each run.
        """
        pc = config.preferences
        return cls(
            preferred_styles=list(pc.preferred_styles),
            preferred_countries=list(pc.preferred_countries),
            year_from=pc.year_from,
            year_to=pc.year_to,
            boost_strength=pc.boost_strength,
        )

# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Generation configuration for the Audio-Haystack pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).parent / "default_generation_config.yaml"


@dataclass
class AudioTaskGenConfig:
    enabled: bool = True
    task_specific: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "AudioTaskGenConfig":
        return cls(
            enabled=bool(raw.get("enabled", True)),
            task_specific={k: v for k, v in raw.items() if k != "enabled"},
        )


@dataclass
class AudioGenerationConfig:
    seed: int = 42
    n_qa_per_soundscape: int = 4
    output_dir: Path = field(
        default_factory=lambda: Path("data/audio_haystack/qa_tasks")
    )
    audio_output_root: Path = field(
        default_factory=lambda: Path("data/audio_haystack/output")
    )
    # Optional second pool — every soundscape contains exactly one OOV
    # anomaly. None disables anomaly_* tasks.
    anomaly_audio_output_root: Optional[Path] = None
    context_lengths_seconds: List[int] = field(
        default_factory=lambda: [100, 900, 1800, 3600]
    )
    splits: List[str] = field(
        default_factory=lambda: ["train", "val", "test"]
    )
    tasks: Dict[str, AudioTaskGenConfig] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> "AudioGenerationConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        g = raw.get("global", {}) or {}
        tasks = {
            name: AudioTaskGenConfig.from_dict(cfg or {})
            for name, cfg in (raw.get("tasks", {}) or {}).items()
        }
        anom_root_raw = g.get("anomaly_audio_output_root")
        return cls(
            seed=int(g.get("seed", 42)),
            n_qa_per_soundscape=int(g.get("n_qa_per_soundscape", 4)),
            output_dir=Path(
                g.get("output_dir", "data/audio_haystack/qa_tasks")
            ),
            audio_output_root=Path(
                g.get("audio_output_root", "data/audio_haystack/output")
            ),
            anomaly_audio_output_root=Path(anom_root_raw) if anom_root_raw else None,
            context_lengths_seconds=[
                int(x) for x in raw.get(
                    "context_lengths_seconds", [100, 900, 1800, 3600]
                )
            ],
            splits=[str(x) for x in raw.get("splits", ["train", "val", "test"])],
            tasks=tasks,
        )

    @classmethod
    def load_default(cls) -> "AudioGenerationConfig":
        return cls.from_yaml(DEFAULT_CONFIG_PATH)

    def get_enabled_tasks(self) -> List[str]:
        return [n for n, c in self.tasks.items() if c.enabled]

    def get_task_config(self, task_name: str) -> AudioTaskGenConfig:
        return self.tasks.get(task_name, AudioTaskGenConfig())


__all__ = [
    "AudioGenerationConfig",
    "AudioTaskGenConfig",
    "DEFAULT_CONFIG_PATH",
]

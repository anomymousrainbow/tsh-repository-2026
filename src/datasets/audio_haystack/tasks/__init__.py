# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Audio-Haystack task registry.

Ten active tasks:
  - existence, localization, counting, ordering, antecedent, comparison,
    multi_hop, state_query — over the normal pool (output/).
  - anomaly_detection, anomaly_localization — over a 50/50 mix of the
    normal pool and a dedicated anomaly pool (output_anomalies/) where
    every soundscape contains exactly one out-of-vocabulary event from
    ``glass_breaking`` or ``crying_baby`` (ESC-50).
"""

from typing import Dict, List, Type

from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator
from src.datasets.audio_haystack.tasks.task_anomaly_detection import (
    AudioAnomalyDetectionTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_anomaly_localization import (
    AudioAnomalyLocalizationTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_antecedent import (
    AudioAntecedentTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_comparison import (
    AudioComparisonTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_counting import (
    AudioCountingTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_existence import (
    AudioExistenceTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_localization import (
    AudioLocalizationTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_multi_hop import (
    AudioMultiHopTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_ordering import (
    AudioOrderingTaskGenerator,
)
from src.datasets.audio_haystack.tasks.task_state_query import (
    AudioStateQueryTaskGenerator,
)


TASK_REGISTRY: Dict[str, Type[AudioBaseTaskGenerator]] = {
    "existence": AudioExistenceTaskGenerator,
    "localization": AudioLocalizationTaskGenerator,
    "counting": AudioCountingTaskGenerator,
    "ordering": AudioOrderingTaskGenerator,
    "antecedent": AudioAntecedentTaskGenerator,
    "comparison": AudioComparisonTaskGenerator,
    "multi_hop": AudioMultiHopTaskGenerator,
    "state_query": AudioStateQueryTaskGenerator,
    "anomaly_detection": AudioAnomalyDetectionTaskGenerator,
    "anomaly_localization": AudioAnomalyLocalizationTaskGenerator,
}

ACTIVE_TASKS: List[str] = [
    "existence",
    "localization",
    "counting",
    "ordering",
    "antecedent",
    "comparison",
    "multi_hop",
    "state_query",
    "anomaly_detection",
    "anomaly_localization",
]


def get_task_generator(task_name: str) -> Type[AudioBaseTaskGenerator]:
    if task_name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise ValueError(f"Unknown task: {task_name}. Available: {available}")
    return TASK_REGISTRY[task_name]


def list_available_tasks() -> List[str]:
    return sorted(TASK_REGISTRY.keys())


__all__ = [
    "TASK_REGISTRY",
    "ACTIVE_TASKS",
    "AudioBaseTaskGenerator",
    "AudioExistenceTaskGenerator",
    "AudioLocalizationTaskGenerator",
    "AudioCountingTaskGenerator",
    "AudioOrderingTaskGenerator",
    "AudioAntecedentTaskGenerator",
    "AudioComparisonTaskGenerator",
    "AudioMultiHopTaskGenerator",
    "AudioStateQueryTaskGenerator",
    "AudioAnomalyDetectionTaskGenerator",
    "AudioAnomalyLocalizationTaskGenerator",
    "get_task_generator",
    "list_available_tasks",
]

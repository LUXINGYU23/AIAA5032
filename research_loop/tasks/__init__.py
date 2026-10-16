"""Task adapters expose validation, features, proposals and real evaluation."""
from .base import Task


def make_task(config: dict) -> Task:
    kind = config["kind"]
    if kind == "coloring":
        from .coloring import ColoringTask
        return ColoringTask(config)
    if kind == "sequence":
        from .sequence import SequenceTask
        return SequenceTask(config)
    if kind == "training":
        if config.get("backend") == "reference_cuda":
            from .training_reference import ReferenceTrainingTask
            return ReferenceTrainingTask(config)
        if config.get("backend", "cpu") != "cpu":
            raise ValueError("training backend must be cpu or reference_cuda")
        from .training import TrainingTask
        return TrainingTask(config)
    raise ValueError(f"unknown task: {kind}")

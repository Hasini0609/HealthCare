"""The persisted model artifact.

Kept in its own module (not ml/train.py) so that pickling records the stable
import path ``ml.bundle.ModelBundle`` instead of ``__main__.ModelBundle`` when
training is run as a script - otherwise the app could not unpickle it.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.base import ClassifierMixin
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass
class ModelBundle:
    """Everything needed at inference time, saved as one artifact."""

    model: ClassifierMixin
    encoder: MultiLabelBinarizer
    model_name: str
    version: str
    trained_at: str

    @property
    def classes(self) -> list[str]:
        return list(self.model.classes_)

    @property
    def symptoms(self) -> list[str]:
        return list(self.encoder.classes_)

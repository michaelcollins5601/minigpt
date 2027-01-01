from pathlib import Path

import pytest

from minigpt.models.config import resolve_model_config
from minigpt.models.registry import build_model

MODELS = Path(__file__).resolve().parents[2] / "configs/models"


@pytest.fixture
def tiny():
    return build_model(resolve_model_config(MODELS / "tiny-base.json", MODELS / "tiny.json"))

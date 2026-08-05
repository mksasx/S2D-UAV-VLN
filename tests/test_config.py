from __future__ import annotations

import pytest

from s2d_uav.config import load_config


def test_config_loads_and_applies_typed_overrides() -> None:
    config = load_config(
        "configs/smoke.yaml",
        [
            "model.history_size=6",
            "data.image_size=[24,24]",
            "prompts.navigation_max_tokens=200",
            "runtime.deterministic=false",
        ],
    )
    assert config.model.history_size == 6
    assert config.data.image_size == (24, 24)
    assert config.prompts.navigation_max_tokens == 200
    assert config.runtime.deterministic is False


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="Unknown ModelConfig keys"):
        load_config("configs/smoke.yaml", ["model.not_a_real_option=1"])


def test_config_rejects_truncated_navigation_contract() -> None:
    with pytest.raises(ValueError, match="would truncate"):
        load_config("configs/smoke.yaml", ["prompts.navigation_max_tokens=32"])

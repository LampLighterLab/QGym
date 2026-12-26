"""A missing VSim environment must not look like an invalid license."""

import pytest

from gym.envs.base.vsim_backend import VSimBackend


@pytest.mark.parametrize("key_path", [None, "missing/License.key"])
def test_missing_license_path_names_the_environment_file(monkeypatch, key_path):
    monkeypatch.delenv("VL_LICENSE_KEY_PATH", raising=False)
    if key_path is not None:  # A relative path from the wrong directory.
        monkeypatch.setenv("VL_LICENSE_KEY_PATH", key_path)

    with pytest.raises(RuntimeError, match="--env-file .env.vsim"):
        VSimBackend().setup(cfg=None, num_envs=1, device="cuda:0")

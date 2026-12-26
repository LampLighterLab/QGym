"""The VSim backend finds its license without help from the shell."""

import os

import pytest

from gym import GYM_ROOT_DIR
from gym.envs.base import vsim_backend


@pytest.fixture
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("VL_", "__NV_PRIME", "__GLX_VENDOR")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(vsim_backend.os, "environ", dict(os.environ))
    return vsim_backend.os.environ


def test_license_is_found_from_any_directory(clean_environment, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vsim_backend.os.path, "isfile", lambda path: True)

    vsim_backend.configure_engine_environment()

    engine_dir = os.path.join(GYM_ROOT_DIR, "thirdparty", "vlearn")
    assert clean_environment["VL_WORKING_DIRECTORY"] == engine_dir
    assert clean_environment["VL_LICENSE_KEY_PATH"] == f"{engine_dir}/License.key"


def test_explicit_license_path_wins_and_a_missing_key_is_named(clean_environment):
    clean_environment["VL_LICENSE_KEY_PATH"] = "elsewhere/License.key"

    with pytest.raises(RuntimeError, match="not found at elsewhere/License.key"):
        vsim_backend.configure_engine_environment()

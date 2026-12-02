"""Phase 0 milestone: the environment is complete and the project packages import."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    ["cv2", "mediapipe", "dex_retargeting", "mujoco", "numpy", "yaml"],
)
def test_dependency_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("package", ["tracking", "retargeting", "safety", "output"])
def test_project_packages_import(package):
    importlib.import_module(package)

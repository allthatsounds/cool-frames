"""What is written by hand about the version agrees with the changelog's newest release."""

import re
from pathlib import Path

import pytest

import cool_frames

ROOT = Path(__file__).parent.parent


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_the_version_is_the_same_everywhere():
    newest = re.search(r"^## (\d+\.\d+\.\d+) — (\d{4}-\d\d-\d\d)$", _read("CHANGELOG.md"), re.M)
    version, date = newest.groups()
    assert f"\nversion: {version}\n" in _read("CITATION.cff")
    assert f'date-released: "{date}"' in _read("CITATION.cff")
    assert f'set version = "{version}"' in _read("conda-recipe/meta.yaml")
    assert f'fallback_version = "{version}"' in _read("pyproject.toml")
    for page in ("README.md", "docs/installation.rst", "docs/tutorials/05_pytorch.rst"):
        assert set(re.findall(r"cool-frames\.git@v([\d.]+\d)", _read(page))) == {version}, page


def test_the_package_reports_the_installed_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("cool-frames")
    except PackageNotFoundError:
        pytest.skip("not installed")
    assert cool_frames.__version__ == installed

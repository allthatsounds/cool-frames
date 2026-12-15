"""
pytest-benchmark configuration for cool_frames.

Local runs are saved in benchmarks/.benchmarks/, which is git-ignored
(``--benchmark-storage`` in the ``addopts`` of pyproject.toml, together with
``--benchmark-min-rounds=3`` and ``--benchmark-disable-gc``). Saved runs are
comparable on one machine only. CI therefore times a pull request and its base
branch in the same job, see ``compare_runs.py``.

Usage
-----
Save a new baseline::

    pytest benchmarks/ --benchmark-autosave --benchmark-name=short

Compare against the most recent baseline::

    pytest benchmarks/ --benchmark-compare

Compare with strict regression threshold (5% slowdown = fail)::

    pytest benchmarks/ --benchmark-compare --benchmark-compare-fail=mean:5%
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "benchmark: mark a test as a performance benchmark",
    )

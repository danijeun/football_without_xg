import pytest

from football_without_xg.config import DATA_RAW, DATASETS

HAVE_DATA = all((DATA_RAW / f"{name}.csv").exists() for name in DATASETS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="raw data missing, run `make data`")

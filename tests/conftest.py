"""
conftest.py - shared setup for every test (Task 12).

pytest reads this file automatically before running any test. Think of it as
the "set the table" step: it makes sure the tests can find app.py and that
the models are loaded only once, not once per test.
"""

import logging
import sys
import warnings
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Streamlit prints "missing ScriptRunContext" notes when it is used outside a browser.
# They are harmless in tests, so we keep the output clean.
logging.getLogger("streamlit").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def recsys():
    """The app module, loaded once. recsys.A holds the talks, ratings and TF-IDF models."""
    import app as app_module
    return app_module


@pytest.fixture(scope="session")
def first_viewer(recsys):
    """A real viewer ID from the (simulated) interaction data."""
    return recsys.A["user_ids"][0]

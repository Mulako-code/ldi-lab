"""Smoke test for the Streamlit app: it renders, and the headline numbers match results.json."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw" / "nominal").exists(),
                                reason="needs the Bank of England data (python scripts/fetch_data.py)")


def test_app_renders_and_reproduces_the_replay():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Forced gilt sales"] == "£446m"          # 4x, 50bp, 5-day sale: the README base case
    assert m["Hedge left in place (min)"] == "37%"
    at.slider[1].set_value(100).run()                 # a 100bp buffer survives
    assert {x.label: x.value for x in at.metric}["Result"] == "Survived"

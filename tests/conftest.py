import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def bundle():
    import predict as P
    return P.load_models()[0]


@pytest.fixture
def typical():
    """A typical valid questionnaire response."""
    import predict as P
    return dict(age=45, sex="Female", residence="Rural", education="Secondary", wealth_index=3,
                height_cm=155, weight_kg=58, waist_cm=82, hip_cm=94, physical_activity="Moderate",
                sleep_hours=7, diet={k: "Weekly" for k in P.DIET_FIELDS})

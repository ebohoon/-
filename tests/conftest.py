import pytest

from autoedit.config import Config


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.root = tmp_path
    return c


def W(text, start, end, i=None):
    return {"i": i, "text": text, "start": start, "end": end, "prob": 0.9}


def words(*items):
    out = []
    for n, (t, s, e) in enumerate(items):
        out.append(W(t, s, e, n))
    return out

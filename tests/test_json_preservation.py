import tempfile
from pathlib import Path
from unittest import TestCase

from csbdeep.utils.utils import save_json


def test_preserve_json_on_error():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.json"
        path.write_text('{"version": 1}')
        with TestCase().assertRaises(TypeError):
            save_json({"value": object()}, str(path))
        assert path.read_text() == '{"version": 1}'

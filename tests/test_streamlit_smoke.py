"""Streamlit startup smoke test without a browser or a local workstation."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class TestStreamlitStartup(unittest.TestCase):
    def test_sidebar_lists_pretrained_servers(self):
        app = AppTest.from_file(
            str(ROOT / "src/app/app.py"), default_timeout=40
        ).run()
        self.assertEqual(len(app.exception), 0, list(app.exception))
        self.assertEqual(len(app.sidebar.selectbox), 1)
        self.assertEqual(len(app.sidebar.selectbox[0].options), 22)


if __name__ == "__main__":
    unittest.main()

"""pytest path setup for the agentic bench suite (the test files also bootstrap inline so
`python -m unittest discover` works without pytest)."""
import os
import sys

SUITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)
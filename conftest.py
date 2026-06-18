import sys
import os

# pytest auto-loads conftest.py before any test runs.
# Adding the project root to sys.path lets every test file use absolute imports:
#   from packages.schemas.deck import DeckAnalyzeRequest
#   from apps.api.main import app
# This works regardless of which directory you run pytest from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

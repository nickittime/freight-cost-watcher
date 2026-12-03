# tests/conftest.py
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "stub"  # tests are always offline, whatever the shell has set

# Ensure project root is always in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
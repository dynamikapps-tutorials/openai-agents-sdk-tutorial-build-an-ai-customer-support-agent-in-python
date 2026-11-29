import os
import sys

# Make main.py and app.py importable from the tests folder.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

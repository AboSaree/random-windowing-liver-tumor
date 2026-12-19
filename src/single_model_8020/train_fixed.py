#!/usr/bin/env python3
"""Entry point for the fixed windowing single-model experiment."""
import os, sys
from pathlib import Path
core = Path(__file__).with_name("train_single.py")
os.execv(sys.executable, [sys.executable, str(core), "--windowing", "fixed", *sys.argv[1:]])

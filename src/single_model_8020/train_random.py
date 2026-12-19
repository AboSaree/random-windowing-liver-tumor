#!/usr/bin/env python3
"""Entry point for the random windowing single-model experiment."""
import os, sys
from pathlib import Path
core = Path(__file__).with_name("train_single.py")
os.execv(sys.executable, [sys.executable, str(core), "--windowing", "random", *sys.argv[1:]])

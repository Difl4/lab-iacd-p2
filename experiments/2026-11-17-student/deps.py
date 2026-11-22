"""The other experiments' modules this one builds on, each loaded from its own folder under its own name: two of them
are called train.py (2026-11-10-root-cnn, 2026-11-10-whole-board-net), and a plain `import train` gives whichever was
imported first to everyone after. MCTS_STUDENT_DEPS: the folder holding those experiments (default: experiments/)."""
import importlib.util
import os
import sys
from pathlib import Path


def folder(name):
    return Path(os.environ.get("MCTS_STUDENT_DEPS", Path(__file__).resolve().parent.parent)) / name


def load(experiment, module="train"):
    key = f"{experiment.replace('-', '_')}_{module}"
    if key not in sys.modules:
        where = folder(experiment)
        sys.path.insert(0, str(where))                   # its own sibling imports
        spec = importlib.util.spec_from_file_location(key, where / f"{module}.py")
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


def root_cnn_train():
    return load("2026-11-10-root-cnn")


def whole_board_train():
    return load("2026-11-10-whole-board-net")

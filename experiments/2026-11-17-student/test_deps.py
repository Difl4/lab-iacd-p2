"""The two experiments' train.py (root CNN, whole-board net) imported in one process stay two modules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_the_root_cnn_and_the_whole_board_train_modules_do_not_shadow_each_other():
    import contexts
    import student
    assert contexts.T is not student.W
    assert hasattr(student.W, "Games") and hasattr(contexts.T, "__file__")
    assert "root-cnn" in contexts.T.__file__ and "whole-board-net" in student.W.__file__

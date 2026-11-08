"""
File:        tests/test_pick_free_gpu.py
Stage:       0 – Infrastructure
Purpose:     Check that the free-GPU rule never selects a GPU that is busy in any of the three ways.
Inputs:      Hand-written nvidia-smi CSV strings (no GPU needed).
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - A GPU with any process, >=500 MiB used, or >1% util is never returned.
How to verify:
  - pytest tests/test_pick_free_gpu.py
"""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "pick_free_gpu", pathlib.Path(__file__).parents[1] / "scripts" / "pick_free_gpu.py")
pfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pfg)

GPUS = """0, GPU-a, NVIDIA RTX A5000, 7186, 100
1, GPU-b, NVIDIA RTX A5000, 10, 0
2, GPU-c, NVIDIA RTX A5000, 300, 0
3, GPU-d, NVIDIA RTX A5000, 600, 0
4, GPU-e, NVIDIA RTX A5000, 20, 35
"""


def test_only_truly_free_gpu_selected():
    """
    What:     GPU 2 has low mem/util but a process; GPU 3 too much memory; GPU 4 busy util.
    Why:      The three conditions must each independently disqualify a GPU.
    Args:     none.  Returns: none.  Raises / side effects: assertion errors on failure.
    """
    gpus = pfg.parse_gpu_csv(GPUS)
    busy = pfg.parse_apps_csv("GPU-a, 1, 4000\nGPU-c, 2, 250\n")
    assert pfg.free_indices(gpus, busy) == [1]


def test_none_free():
    """
    What:     All GPUs have processes -> empty list.
    Why:      Caller must refuse to launch rather than fall back to a busy GPU.
    Args:     none.  Returns: none.  Raises / side effects: assertion errors on failure.
    """
    gpus = pfg.parse_gpu_csv(GPUS)
    busy = {f"GPU-{c}" for c in "abcde"}
    assert pfg.free_indices(gpus, busy) == []


def test_no_processes_message_parsed():
    """
    What:     nvidia-smi's "No running processes found" text yields no busy GPUs.
    Why:      Robust parsing of the empty case.
    Args:     none.  Returns: none.  Raises / side effects: assertion errors on failure.
    """
    assert pfg.parse_apps_csv("No running processes found\n") == set()
    assert pfg.parse_apps_csv("") == set()

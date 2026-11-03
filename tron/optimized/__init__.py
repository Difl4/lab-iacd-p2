"""Numba twins of `tron.standard`: the same functions, prefixed `nb_`, with the same arguments and
results, compiled. `batch` runs the per-game kernels over many games in parallel.

Importing this package requires Numba; without it, use `tron.standard` (play.py does so on its own).
"""

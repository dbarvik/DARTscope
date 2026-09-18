"""
range_fft.py

Thin compatibility wrapper: the Range FFT tab used to carry its own copy of
compute_range_fft_cube, which drifted from the implementation in
radar_processing.py used by RTI/Range-Doppler/AoA. Both call sites now share
the single implementation in radar_processing.py.
"""
from radar_processing import compute_range_fft_cube

__all__ = ["compute_range_fft_cube"]

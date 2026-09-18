"""
rti.py

Thin compatibility wrapper: the RTI tab used to carry its own copy of
compute_rti (calling its own duplicated compute_range_fft_cube), which could
drift from the implementation in radar_processing.py. Both now share the
single implementation in radar_processing.py.
"""
from radar_processing import compute_rti

__all__ = ["compute_rti"]

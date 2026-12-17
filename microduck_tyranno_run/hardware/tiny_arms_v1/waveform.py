"""Shoulder command timing shared by the XIAO firmware and MuJoCo."""

from math import cos, pi, sin


PERIOD_MS = 2000
WAVE_MS = 8000
LEAD_IN_MS = 2000
PWM_HZ = 50
MICROSECONDS_PER_DEGREE = 10.  # FS0307 nominal: 120 deg over 900–2100 us.


def wave_offset_us(elapsed_ms, amplitude_us, period_ms=PERIOD_MS):
    if not 0 < elapsed_ms < WAVE_MS:
        return 0.
    edge = min(elapsed_ms, WAVE_MS - elapsed_ms, 500) / 500
    envelope = .5 * (1. - cos(pi * edge))
    return amplitude_us * envelope * sin(2. * pi * elapsed_ms / period_ms)

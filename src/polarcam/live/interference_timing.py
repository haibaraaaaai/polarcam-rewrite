"""Nominal exposure/drive matching, independent of frame rate or amplitude.

These calculations use the camera's ExposureTime readback and an operator's
generator frequency. They neither measure the generator nor certify optical
cancellation. One complete mechanical cycle removes start-phase dependence
for a repeatable periodic signal, but its cycle average need not be zero.
"""

import math


def one_cycle_timing(exposure_us: float, drive_hz: float) -> dict[str, float]:
    """Compare one exposure with one drive period; errors are T - period."""
    exposure_us, drive_hz = float(exposure_us), float(drive_hz)
    if not math.isfinite(exposure_us) or exposure_us <= 0:
        raise ValueError("Camera exposure must be finite and positive.")
    if not math.isfinite(drive_hz) or drive_hz <= 0:
        raise ValueError("Enter a finite, positive generator frequency.")
    period_us = 1e6 / drive_hz
    cycles = drive_hz * (exposure_us / 1e6)
    result = {
        "exposure_us": exposure_us,
        "drive_hz": drive_hz,
        "target_hz": 1e6 / exposure_us,
        "period_us": period_us,
        "cycles_per_exposure": cycles,
        "cycle_error_percent": 100.0 * (cycles - 1.0),
        "duration_error_us": exposure_us - period_us,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Timing values are outside the supported numeric range.")
    return result


def timing_readout(exposure_us, drive_text: str) -> str:
    """Format a passive readout; never substitute the requested exposure."""
    try:
        exposure = float(exposure_us)
        nominal = one_cycle_timing(exposure, 1.0)
    except (TypeError, ValueError, OverflowError):
        return "Waiting for a valid camera exposure readback."
    lines = [
        f"Camera exposure: {exposure:.3f} us",
        f"One-cycle target: {nominal['target_hz']:.6f} Hz",
    ]
    if not drive_text.strip():
        lines.append("Enter generator Hz to compare.")
    else:
        try:
            values = one_cycle_timing(exposure, float(drive_text))
        except (ValueError, OverflowError):
            lines.append("Enter a finite, positive generator frequency.")
        else:
            lines += [
                f"Drive period: {values['period_us']:.3f} us",
                f"Cycles/exposure: {values['cycles_per_exposure']:.9f}",
                f"One-cycle error: {values['cycle_error_percent']:+.6f}%",
                f"Exposure minus period: {values['duration_error_us']:+.3f} us",
            ]
    return "\n".join(lines)

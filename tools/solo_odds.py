"""Conditional solo block odds at a NEB target and measured ticket rate."""

import math
import re


def decode_target(bits):
    """Decode the normalized 24-bit mantissa and bit shift of a work-service job."""
    if not isinstance(bits, str) or not re.fullmatch(r"[0-9a-fA-F]{8}", bits):
        return None
    compact = int(bits, 16)
    shift, mantissa = compact >> 24, compact & 0xFFFFFF
    if shift > 232 or mantissa < 0x800000:
        return None
    return mantissa << shift


def chance_of_block(target, tickets_per_second, seconds=86400):
    """Estimate at least one success over the projected number of tickets."""
    per_ticket = (target + 1) / (1 << 256)
    return -math.expm1((tickets_per_second * seconds) * math.log1p(-per_ticket))

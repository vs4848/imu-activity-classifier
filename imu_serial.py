"""Shared serial helpers for the seated activity classifier."""
import sys
import time

FIELDS = ["millis", "ax", "ay", "az", "gx", "gy", "gz"]
BAUD = 115200


def parse_line(line):
    """Parse one firmware CSV line into a dict, or None if malformed."""
    parts = line.strip().split(",")
    if len(parts) != len(FIELDS):
        return None
    try:
        return {
            "millis": int(parts[0]),
            "ax": float(parts[1]),
            "ay": float(parts[2]),
            "az": float(parts[3]),
            "gx": float(parts[4]),
            "gy": float(parts[5]),
            "gz": float(parts[6]),
        }
    except ValueError:
        return None

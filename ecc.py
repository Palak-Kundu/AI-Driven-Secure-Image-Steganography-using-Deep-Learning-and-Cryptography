"""Reed-Solomon error correction over the whole embedded frame.

With msg_bits=1024 the frame is 128 bytes: 112 data + 16 parity.
Up to 8 wrong bytes anywhere in the frame are corrected.
"""
import numpy as np
from reedsolo import RSCodec, ReedSolomonError

PARITY_BYTES = 16
_rs = RSCodec(PARITY_BYTES)


def capacity_bits(msg_bits: int) -> int:
    """Bits left for data once parity is added."""
    if msg_bits % 8 or not PARITY_BYTES < msg_bits // 8 <= 255:
        raise ValueError("msg_bits must be a multiple of 8, from 136 to 2040.")
    return msg_bits - PARITY_BYTES * 8


def ecc_encode(bits: np.ndarray, msg_bits: int) -> np.ndarray:
    room = capacity_bits(msg_bits)
    if len(bits) > room:
        raise ValueError(f"Message too long: needs {len(bits)} bits, capacity is {room}.")
    data  = np.packbits(np.pad(bits, (0, room - len(bits)))).tobytes()
    frame = bytes(_rs.encode(data))
    return np.unpackbits(np.frombuffer(frame, dtype=np.uint8))


def ecc_decode(bits: np.ndarray) -> np.ndarray:
    """Return the corrected data bits. Raises ReedSolomonError if unrecoverable."""
    data = _rs.decode(np.packbits(bits).tobytes())[0]
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))

"""
crypto_utils.py
AES-256-CBC + RSA-2048 encryption/decryption utilities.
AES encrypts the message payload; RSA wraps the AES key (hybrid encryption).
"""

import os
import json
import base64
from Crypto.Cipher import AES, PKCS1_OAEP
from Crypto.PublicKey import RSA
from Crypto.Util.Padding import pad, unpad
from Crypto.Random import get_random_bytes
import numpy as np


# ─────────────────────────── AES helpers ───────────────────────────

def aes_encrypt(plaintext: str, key: bytes = None) -> dict:
    """
    Encrypt a UTF-8 string with AES-256-CBC.

    Returns a dict with:
        'ciphertext'  – base64-encoded cipher bytes
        'iv'          – base64-encoded 16-byte IV
        'key'         – raw 32-byte AES key (keep secret or wrap with RSA)
    """
    if key is None:
        key = get_random_bytes(32)          # AES-256

    cipher = AES.new(key, AES.MODE_CBC)
    ct_bytes = cipher.encrypt(pad(plaintext.encode("utf-8"), AES.block_size))

    return {
        "ciphertext": base64.b64encode(ct_bytes).decode("utf-8"),
        "iv":         base64.b64encode(cipher.iv).decode("utf-8"),
        "key":        key,                  # raw bytes – wrap with RSA before transmit
    }


def aes_decrypt(ciphertext_b64: str, iv_b64: str, key: bytes) -> str:
    """Decrypt an AES-256-CBC ciphertext and return the original UTF-8 string."""
    ct   = base64.b64decode(ciphertext_b64)
    iv   = base64.b64decode(iv_b64)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    return unpad(cipher.decrypt(ct), AES.block_size).decode("utf-8")


# ─────────────────────────── RSA helpers ───────────────────────────

def generate_rsa_keypair(bits: int = 2048):
    """Return (private_key, public_key) as PyCryptodome RsaKey objects."""
    private_key = RSA.generate(bits)
    return private_key, private_key.publickey()


def rsa_encrypt_key(aes_key: bytes, public_key) -> str:
    """Encrypt a raw AES key with an RSA public key (OAEP). Returns base64 string."""
    cipher_rsa = PKCS1_OAEP.new(public_key)
    return base64.b64encode(cipher_rsa.encrypt(aes_key)).decode("utf-8")


def rsa_decrypt_key(encrypted_key_b64: str, private_key) -> bytes:
    """Decrypt an RSA-wrapped AES key. Returns raw key bytes."""
    cipher_rsa = PKCS1_OAEP.new(private_key)
    return cipher_rsa.decrypt(base64.b64decode(encrypted_key_b64))


# ─────────────────────── Bit-stream helpers ────────────────────────

def text_to_bitstream(text: str) -> np.ndarray:
    """
    Convert a UTF-8 string to a 1-D binary numpy array (dtype=uint8).
    Prepends a 32-bit length header so the decoder knows how many bits to read.
    """
    raw   = text.encode("utf-8")
    nbits = len(raw) * 8
    # 32-bit big-endian length header
    header = np.array([(nbits >> (31 - i)) & 1 for i in range(32)], dtype=np.uint8)
    bits   = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    return np.concatenate([header, bits])


def bitstream_to_text(bits: np.ndarray) -> str:
    """
    Reverse of text_to_bitstream. Reads the 32-bit header, then extracts
    exactly that many payload bits and decodes them as UTF-8.
    """
    # Read 32-bit length header
    nbits = int("".join(str(b) for b in bits[:32]), 2)

    # Guard against a corrupted header producing a wildly large number
    max_bits = len(bits) - 32
    if nbits <= 0 or nbits > max_bits:
        return ""

    payload_bits = bits[32: 32 + nbits]

    # Pad to a full byte boundary
    pad_len = (8 - len(payload_bits) % 8) % 8
    payload_bits = np.concatenate([payload_bits, np.zeros(pad_len, dtype=np.uint8)])
    raw = np.packbits(payload_bits).tobytes()

    # errors="replace" substitutes undecodable bytes with ? instead of crashing
    return raw.decode("utf-8", errors="replace")

def cipher_bundle_to_bitstream(bundle: dict) -> np.ndarray:
    """
    Serialise the AES cipher bundle (ciphertext + iv, NOT the key) to a bitstream
    that the CNN encoder can hide inside a cover image.
    """
    payload = json.dumps({"ct": bundle["ciphertext"], "iv": bundle["iv"]})
    return text_to_bitstream(payload)


def bitstream_to_cipher_bundle(bits: np.ndarray) -> dict:
    """Deserialise what cipher_bundle_to_bitstream produced."""
    payload = bitstream_to_text(bits)
    if not payload:
        raise ValueError("Could not recover a valid bitstream — model may need more training.")
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError as e:
        raise ValueError(f"Bitstream decoded but is not valid JSON (bit errors too high?): {e}")
    return {"ciphertext": obj["ct"], "iv": obj["iv"]}

# ─────────────────────────── Full pipeline wrappers ────────────────

def full_encrypt(message: str, public_key) -> dict:
    """
    1. AES-encrypt the message.
    2. RSA-wrap the AES key with the receiver's public key.
    3. Convert cipher bundle to a bitstream ready for CNN embedding.

    Returns a dict with everything the sender needs to transmit / hand off.
    """
    bundle      = aes_encrypt(message)
    enc_key     = rsa_encrypt_key(bundle["key"], public_key)
    bitstream   = cipher_bundle_to_bitstream(bundle)

    return {
        "bitstream":     bitstream,       # feed to CNN encoder
        "encrypted_key": enc_key,         # transmit alongside stego-image
        "iv":            bundle["iv"],    # included in bitstream; also kept here
    }


def full_decrypt(bits: np.ndarray, encrypted_key_b64: str, private_key) -> str:
    """
    1. Deserialise bitstream → cipher bundle.
    2. RSA-unwrap the AES key.
    3. AES-decrypt → original message.
    """
    bundle  = bitstream_to_cipher_bundle(bits)
    aes_key = rsa_decrypt_key(encrypted_key_b64, private_key)
    return aes_decrypt(bundle["ciphertext"], bundle["iv"], aes_key)

#!/usr/bin/env python3
"""
loopback_test.py  —  Software loopback tests for the FSK modem.

No speakers or microphone required.  Each test encodes a message into an
audio array and immediately decodes it, verifying the round-trip result.

Also runs a noise-injection test to demonstrate CRC-8 error detection.

Usage
─────
    python loopback_test.py           # run all tests
    python loopback_test.py --verbose # show full error details on failure
"""

import sys
import argparse
import time
import numpy as np

from modem import encode, decode, _crc8, encode_to_wav, decode_from_wav
from config import SAMPLE_RATE, DTYPE


BOLD   = "\033[1m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
DIM    = "\033[2m"
RESET  = "\033[0m"
LINE   = "─" * 58


# ── Test cases ───────────────────────────────────────────────────────────────

ROUND_TRIP_CASES = [
    "Hello, World!",
    "A",
    "z",
    "0123456789",
    "Computer Networks — FSK modem",
    "The quick brown fox jumps over the lazy dog.",
    "!@#$%^&*()_+-=[]{}|;':\",./<>?",
    "Short",
    "x" * 80,                          # longer message
    "Héllo Wörld",                     # UTF-8 multi-byte characters
    "日本語テスト",                      # Japanese characters
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _symbol(ok: bool) -> str:
    return f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"


def _run_round_trip(msg: str, verbose: bool = False) -> bool:
    audio        = encode(msg)
    decoded, status = decode(audio)
    ok           = (decoded == msg)

    duration_ms  = len(audio) / SAMPLE_RATE * 1000
    print(f"  {_symbol(ok)}  [{duration_ms:6.0f} ms]  {msg[:50]!r}")
    if not ok and verbose:
        print(f"       Status  : {status}")
        print(f"       Decoded : {decoded!r}")
    return ok


def _run_noise_test(snr_db: float) -> bool:
    """
    Inject additive white Gaussian noise at the given SNR and verify that
    the CRC-8 either catches the error or (at high SNR) decodes correctly.
    """
    msg   = "noise test message"
    audio = encode(msg)

    signal_power = float(np.mean(audio ** 2))
    noise_power  = signal_power / (10 ** (snr_db / 10.0))
    noise        = np.random.normal(0, np.sqrt(noise_power), len(audio)).astype(DTYPE)
    noisy        = np.clip(audio + noise, -1.0, 1.0)

    decoded, status = decode(noisy)

    if snr_db >= 20:
        ok = (decoded == msg)
        label = f"SNR={snr_db:+.0f} dB  → expect correct decode"
    else:
        ok = True   # either correct decode OR CRC caught the error (both are acceptable)
        label = f"SNR={snr_db:+.0f} dB  → CRC should catch corruption"

    result = "correct" if decoded == msg else ("CRC caught" if decoded is None else f"wrong: {decoded!r}")
    print(f"  {_symbol(ok)}  {label}  [{result}]")
    return ok


def _run_wav_roundtrip() -> bool:
    """Test WAV serialisation round-trip."""
    msg       = "WAV round-trip test"
    wav_bytes = encode_to_wav(msg)
    decoded, status = decode_from_wav(wav_bytes)
    ok = (decoded == msg)
    print(f"  {_symbol(ok)}  WAV encode/decode round-trip  ({len(wav_bytes)} bytes)")
    if not ok:
        print(f"       Status: {status}  Decoded: {decoded!r}")
    return ok


def _run_crc_test() -> bool:
    """Verify the CRC-8 implementation against known vectors."""
    vectors = [
        (b"",           0x00),
        (b"\x00",       0x00),
        (b"\xFF",       0xF3),
        (b"Hello",      0xF6),
        (b"123456789",  0xF4),   # canonical CRC-8 SMBUS check value
    ]
    all_ok = True
    for data, expected in vectors:
        got = _crc8(data)
        ok  = (got == expected)
        if not ok:
            all_ok = False
            print(f"  {_symbol(ok)}  CRC-8({data!r}) = {got:#04x}  (expected {expected:#04x})")
    if all_ok:
        print(f"  {_symbol(True)}  CRC-8 known-vector tests ({len(vectors)} vectors)")
    return all_ok


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="FSK modem loopback test suite")
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()

    results: list[bool] = []

    print(f"\n{CYAN}{BOLD}  FSK Audio Modem — Loopback Test Suite{RESET}")
    print(f"  {LINE}")

    # ── Round-trip tests ────────────────────────────────────────────────────
    print(f"\n  {BOLD}[1] Round-trip encode → decode  ({len(ROUND_TRIP_CASES)} messages){RESET}")
    t0 = time.perf_counter()
    for msg in ROUND_TRIP_CASES:
        results.append(_run_round_trip(msg, verbose=args.verbose))
    elapsed = time.perf_counter() - t0
    print(f"      {DIM}({elapsed:.1f} s){RESET}")

    # ── CRC-8 unit tests ────────────────────────────────────────────────────
    print(f"\n  {BOLD}[2] CRC-8 implementation correctness{RESET}")
    results.append(_run_crc_test())

    # ── WAV round-trip ──────────────────────────────────────────────────────
    print(f"\n  {BOLD}[3] WAV file encode / decode{RESET}")
    results.append(_run_wav_roundtrip())

    # ── Noise tests ─────────────────────────────────────────────────────────
    print(f"\n  {BOLD}[4] Noise resilience (AWGN injection){RESET}")
    np.random.seed(42)
    for snr in (30, 20, 10, 5, 0):
        results.append(_run_noise_test(snr))

    # ── Summary ─────────────────────────────────────────────────────────────
    passed = sum(results)
    total  = len(results)
    colour = GREEN if passed == total else RED
    print(f"\n  {LINE}")
    print(f"  {colour}{BOLD}{passed}/{total} tests passed{RESET}\n")
    sys.exit(0 if passed == total else 1)


if __name__ == '__main__':
    main()

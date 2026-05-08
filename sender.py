#!/usr/bin/env python3
"""
sender.py  —  Transmit a text message over audio using FSK modulation.

Usage
─────
    python sender.py "Hello, World!"      # transmit a quoted string
    python sender.py                      # interactive prompt
    python sender.py --save msg.wav       # save audio to file instead of playing
    python sender.py --save msg.wav "Hi"  # save and specify message

The sender encodes the message, prints a summary, then plays the audio
through the default output device.  The receiver must be listening at the
same time (or recording and decoding afterwards).
"""

import sys
import argparse
import time
import numpy as np

from modem import encode, encode_to_wav
from config import SAMPLE_RATE, BAUD_RATE, FREQ_ZERO, FREQ_ONE, FREQ_PREAMBLE, SAMPLES_PER_SYMBOL


# ── Formatting helpers ──────────────────────────────────────────────────────

BOLD   = "\033[1m"
GREEN  = "\033[32m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
RESET  = "\033[0m"
LINE   = "─" * 54


def _header() -> None:
    print(f"\n{CYAN}{BOLD}  ┌──────────────────────────────────────────┐")
    print(f"  │      FSK Audio Modem  —  SENDER          │")
    print(f"  └──────────────────────────────────────────┘{RESET}")


def _stats(text: str, audio: np.ndarray) -> None:
    raw          = text.encode('utf-8')
    n_data_bits  = len(raw) * 8
    overhead_bits = 16 + 16 + 8          # SYNC + LENGTH + CRC
    total_bits   = overhead_bits + n_data_bits
    total_secs   = len(audio) / SAMPLE_RATE

    print(f"\n  {LINE}")
    print(f"  Message  : {BOLD}{text!r}{RESET}")
    print(f"  Bytes    : {len(raw)}")
    print(f"  Bits     : {n_data_bits}  (+ {overhead_bits} overhead = {total_bits} total)")
    print(f"  Baud     : {BAUD_RATE} sym/s   "
          f"( {FREQ_ZERO:.0f} Hz = 0 ,  {FREQ_ONE:.0f} Hz = 1 )")
    print(f"  Preamble : {FREQ_PREAMBLE:.0f} Hz  ×  1.0 s")
    print(f"  Duration : {total_secs:.2f} s")
    print(f"  {LINE}\n")


# ── Transmission ────────────────────────────────────────────────────────────

def transmit(text: str, save_path: str | None = None) -> None:
    audio = encode(text)

    _header()
    _stats(text, audio)

    if save_path:
        wav_bytes = encode_to_wav(text)
        with open(save_path, 'wb') as fh:
            fh.write(wav_bytes)
        print(f"  {GREEN}Audio saved to {save_path!r}{RESET}\n")
        return

    try:
        import sounddevice as sd
    except ImportError:
        print("  sounddevice not installed.  Run:  pip install sounddevice\n")
        sys.exit(1)

    print(f"  {YELLOW}Transmitting …{RESET}", end='', flush=True)
    sd.play(audio, samplerate=SAMPLE_RATE, blocking=True)
    print(f"  {GREEN}done.{RESET}\n")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FSK audio modem sender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('message', nargs='*', help='Message to transmit')
    parser.add_argument('--save', metavar='FILE.wav',
                        help='Save audio to WAV file instead of playing')
    args = parser.parse_args()

    if args.message:
        text = ' '.join(args.message)
    else:
        try:
            text = input("  Enter message to transmit: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if not text:
            print("  No message entered.")
            sys.exit(1)

    transmit(text, save_path=args.save)


if __name__ == '__main__':
    main()

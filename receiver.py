#!/usr/bin/env python3
"""
receiver.py  —  Record audio from the microphone and decode an FSK transmission.

Usage
─────
    python receiver.py              # record for default duration (20 s)
    python receiver.py 10           # record for 10 seconds
    python receiver.py --file saved.wav    # decode a WAV file
    python receiver.py --file audio.npy   # decode a .npy float32 array

Tip: Start the receiver first, then run the sender.
     The receiver will automatically detect the preamble in the recording.
"""

import sys
import time
import argparse
import numpy as np

from modem import decode, decode_from_wav, preamble_diagnostics
from config import SAMPLE_RATE, CHANNELS, DTYPE, DEFAULT_RECORD_SECS


# ── Colours ─────────────────────────────────────────────────────────────────

BOLD   = "\033[1m"
GREEN  = "\033[32m"
RED    = "\033[31m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
RESET  = "\033[0m"
LINE   = "─" * 54


def _header() -> None:
    print(f"\n{CYAN}{BOLD}  ┌──────────────────────────────────────────┐")
    print(f"  │      FSK Audio Modem  —  RECEIVER        │")
    print(f"  └──────────────────────────────────────────┘{RESET}")


# ── Recording ───────────────────────────────────────────────────────────────

def record_audio(duration: float) -> np.ndarray:
    """Record *duration* seconds of mono audio from the default input device."""
    try:
        import sounddevice as sd
    except ImportError:
        print("  sounddevice not installed.  Run:  pip install sounddevice\n")
        sys.exit(1)

    print(f"\n  {YELLOW}Recording for {duration:.0f} s  "
          f"(Ctrl+C to stop early) …{RESET}")

    frames: list[np.ndarray] = []
    start = time.time()

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                            dtype=DTYPE) as stream:
            while time.time() - start < duration:
                chunk, _ = stream.read(1024)
                frames.append(chunk.flatten())
    except KeyboardInterrupt:
        print(f"\n  {YELLOW}(recording stopped by user){RESET}")

    audio = np.concatenate(frames) if frames else np.zeros(0, dtype=DTYPE)
    recorded = len(audio) / SAMPLE_RATE
    print(f"  Recorded {recorded:.2f} s of audio.")
    return audio


# ── Decoding ────────────────────────────────────────────────────────────────

def show_result(text: str | None, status: str,
                audio: np.ndarray | None = None, debug: bool = False) -> None:
    print(f"\n  {LINE}")
    if text is not None:
        print(f"  Status  : {GREEN}{BOLD}OK{RESET}")
        print(f"  Message : {BOLD}{text!r}{RESET}")
    else:
        print(f"  Status  : {RED}{BOLD}FAILED{RESET}")
        print(f"  Reason  : {status}")
        if debug and audio is not None:
            rms = float(np.sqrt(np.mean(audio ** 2)))
            print(f"\n  {YELLOW}── Preamble diagnostics ──────────────────────{RESET}")
            if rms < 1e-6:
                print(f"  {RED}Mic RMS ≈ 0  →  microphone recorded silence (all zeros).{RESET}")
                print(f"  {RED}macOS has likely denied microphone access to Terminal.{RESET}")
                print(f"\n  {YELLOW}Fix:{RESET}")
                print(f"    1. Open  System Settings → Privacy & Security → Microphone")
                print(f"    2. Enable the toggle for Terminal (or iTerm2 / your terminal app)")
                print(f"    3. Restart your terminal and try again")
            else:
                d = preamble_diagnostics(audio)
                if d:
                    snr_ok  = f"{GREEN}✓{RESET}" if d['passed_snr'] else f"{RED}✗{RESET}"
                    run_ok  = f"{GREEN}✓{RESET}" if d['passed_run'] else f"{RED}✗{RESET}"
                    print(f"  Mic RMS  : {rms:.5f}  (mic is working)")
                    print(f"  SNR  {snr_ok}  {d['snr_ratio']:.1f}×  (need ≥ {d['snr_required']:.1f}×)  "
                          f"{'→ signal too quiet — turn volume up' if not d['passed_snr'] else '→ signal strong enough'}")
                    print(f"  Run  {run_ok}  {d['max_run_windows']} windows  "
                          f"(need ≥ {d['min_run_required']})  "
                          f"{'→ no sustained preamble detected' if not d['passed_run'] else '→ duration OK'}")
                    if not d['passed_snr']:
                        print(f"\n  {YELLOW}Fix: turn Mac volume to MAX, then try again.{RESET}")
    print(f"  {LINE}\n")


def receive_from_array(audio: np.ndarray, debug: bool = False) -> None:
    print(f"  Decoding {len(audio) / SAMPLE_RATE:.2f} s of audio …")
    text, status = decode(audio)
    show_result(text, status, audio=audio, debug=debug)


def receive_from_wav(path: str, debug: bool = False) -> None:
    print(f"  Loading WAV: {path!r}")
    with open(path, 'rb') as fh:
        wav_bytes = fh.read()
    import io, wave
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, 'rb') as wf:
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    text, status = decode(audio)
    show_result(text, status, audio=audio, debug=debug)


def receive_from_npy(path: str, debug: bool = False) -> None:
    print(f"  Loading numpy array: {path!r}")
    audio = np.load(path).astype(DTYPE)
    receive_from_array(audio, debug=debug)


# ── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FSK audio modem receiver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('duration', nargs='?', type=float,
                        default=DEFAULT_RECORD_SECS,
                        help=f'Recording duration in seconds (default {DEFAULT_RECORD_SECS})')
    parser.add_argument('--file', metavar='PATH',
                        help='Decode a saved .wav or .npy file instead of recording')
    parser.add_argument('--debug', action='store_true',
                        help='Print signal-level diagnostics on failure')
    args = parser.parse_args()

    _header()

    if args.file:
        if args.file.endswith('.npy'):
            receive_from_npy(args.file, debug=args.debug)
        else:
            receive_from_wav(args.file, debug=args.debug)
    else:
        audio = record_audio(args.duration)
        receive_from_array(audio, debug=args.debug)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
two_way.py  —  Full-duplex text chat over audio using FSK modulation.

This demonstrates two-way communication with a simple Stop-and-Wait ARQ
(Automatic Repeat reQuest) Reliable Data Transfer protocol:

  • Every message is assigned a sequence number (0 or 1, alternating).
  • The sender waits up to ACK_TIMEOUT seconds for an ACK from the receiver.
  • If no ACK arrives, the message is retransmitted up to MAX_RETRIES times.
  • The receiver sends back a small ACK frame after each successful decode.
  • Duplicate frames (same seq #) are silently dropped and re-ACKed.

Usage
─────
    Run on TWO machines (or two terminals on the same machine with headphones):

        Machine A:   python two_way.py
        Machine B:   python two_way.py

    Type a message and press Enter to transmit.  Received messages appear
    automatically.  Press Ctrl+C to quit.

    Same-machine testing (loopback):
        python two_way.py --loopback

Hardware tip
────────────
    Use headphones on both machines so the microphone does not feed back into
    the speaker.  The listener is automatically muted while transmitting.
"""

import sys
import time
import queue
import threading
import argparse
import numpy as np

from modem import encode, decode
from config import (
    SAMPLE_RATE, CHANNELS, DTYPE, CHUNK_SIZE,
    ENERGY_THRESH_RMS, MAX_SILENCE_SECS, PREAMBLE_DURATION,
)

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except ImportError:
    _SD_AVAILABLE = False

# ── RDT (Stop-and-Wait ARQ) constants ───────────────────────────────────────

ACK_TIMEOUT  = 6.0    # seconds to wait for ACK before retransmitting
MAX_RETRIES  = 3      # maximum retransmissions before giving up
ACK_PREFIX   = "ACK:" # prefix used in ACK frames

# ── Colours ─────────────────────────────────────────────────────────────────

BOLD   = "\033[1m"
GREEN  = "\033[32m"
RED    = "\033[31m"
CYAN   = "\033[36m"
YELLOW = "\033[33m"
DIM    = "\033[2m"
RESET  = "\033[0m"


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _log_recv(msg: str) -> None:
    print(f"\n  [{_ts()}] {GREEN}{BOLD}RECEIVED:{RESET} {msg!r}\n> ", end='', flush=True)


def _log_ack(seq: int) -> None:
    print(f"  [{_ts()}] {CYAN}ACK received for seq={seq}{RESET}")


def _log_send(msg: str, seq: int, attempt: int) -> None:
    retry = f"  (retry {attempt})" if attempt > 0 else ""
    print(f"  [{_ts()}] {YELLOW}Sending seq={seq}{retry}:{RESET} {msg!r}")


def _log_timeout(seq: int) -> None:
    print(f"  [{_ts()}] {RED}Timeout waiting for ACK (seq={seq}){RESET}")


def _log_fail(msg: str, seq: int) -> None:
    print(f"  [{_ts()}] {RED}FAILED to deliver seq={seq} after {MAX_RETRIES} retries.{RESET}")
    print(f"  Message lost: {msg!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Listener thread
# ═══════════════════════════════════════════════════════════════════════════

class Listener(threading.Thread):
    """
    Monitors the microphone in the background.

    Captured audio segments are decoded and placed into *inbox*.
    The listener is silenced (does not capture) while *tx_active* is set.
    """

    def __init__(self, inbox: "queue.Queue[str]", tx_active: threading.Event,
                 loopback: bool = False) -> None:
        super().__init__(daemon=True)
        self.inbox     = inbox
        self.tx_active = tx_active
        self.loopback  = loopback
        self._stop     = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self.loopback:
            return  # loopback mode: no real microphone capture

        buf: list[np.ndarray] = []
        capturing  = False
        silence_s  = 0.0

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                            dtype=DTYPE, blocksize=CHUNK_SIZE) as stream:
            while not self._stop.is_set():
                chunk, _ = stream.read(CHUNK_SIZE)
                chunk    = chunk.flatten()

                # Ignore audio while we are transmitting (half-duplex guard)
                if self.tx_active.is_set():
                    buf.clear()
                    capturing = False
                    silence_s = 0.0
                    continue

                rms = float(np.sqrt(np.mean(chunk ** 2)))

                if rms > ENERGY_THRESH_RMS:
                    capturing = True
                    silence_s = 0.0

                if capturing:
                    buf.append(chunk)

                    if rms <= ENERGY_THRESH_RMS:
                        silence_s += CHUNK_SIZE / SAMPLE_RATE

                    if silence_s >= MAX_SILENCE_SECS:
                        audio = np.concatenate(buf)
                        text, _status = decode(audio)
                        if text is not None:
                            self.inbox.put(text)
                        buf.clear()
                        capturing = False
                        silence_s = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Transport helpers
# ═══════════════════════════════════════════════════════════════════════════

def _play(audio: np.ndarray) -> None:
    sd.play(audio, samplerate=SAMPLE_RATE, blocking=True)


def _transmit_raw(text: str, tx_active: threading.Event) -> None:
    """Encode and play *text*, marking tx_active during playback."""
    audio = encode(text)
    tx_active.set()
    try:
        _play(audio)
    finally:
        time.sleep(0.1)       # brief guard before un-muting the listener
        tx_active.clear()


def _ack_frame(seq: int) -> str:
    return f"{ACK_PREFIX}{seq}"


def _is_ack(frame: str, seq: int) -> bool:
    return frame == _ack_frame(seq)


def _is_data(frame: str) -> bool:
    return not frame.startswith(ACK_PREFIX)


# ═══════════════════════════════════════════════════════════════════════════
# Stop-and-Wait ARQ send
# ═══════════════════════════════════════════════════════════════════════════

def send_reliable(text: str, seq: int,
                  inbox: "queue.Queue[str]",
                  tx_active: threading.Event,
                  loopback_audio_cb=None) -> bool:
    """
    Transmit *text* with Stop-and-Wait ARQ.

    Returns True if an ACK was received within the retry budget, False otherwise.
    *loopback_audio_cb* is used in loopback mode: receives the encoded audio
    and immediately injects it into the decoder without a real speaker/mic.
    """
    frame = f"{seq}:{text}"          # prefix with sequence number

    for attempt in range(MAX_RETRIES + 1):
        _log_send(text, seq, attempt)

        if loopback_audio_cb:
            loopback_audio_cb(frame)
        else:
            _transmit_raw(frame, tx_active)

        # Wait for ACK
        deadline = time.time() + ACK_TIMEOUT
        while time.time() < deadline:
            try:
                incoming = inbox.get(timeout=0.2)
            except queue.Empty:
                continue

            if _is_ack(incoming, seq):
                _log_ack(seq)
                return True
            else:
                # Put non-ACK messages back for the main loop to handle
                inbox.put(incoming)
                break

        _log_timeout(seq)

    _log_fail(text, seq)
    return False


# ═══════════════════════════════════════════════════════════════════════════
# Loopback mode (no audio hardware required)
# ═══════════════════════════════════════════════════════════════════════════

def run_loopback(inbox: "queue.Queue[str]", tx_active: threading.Event) -> None:
    """
    Loopback mode: encoded audio is immediately decoded in software.
    Two threads exchange messages with ARQ to verify the full protocol.
    """
    loopback_q: "queue.Queue[str]" = queue.Queue()

    def inject(frame: str) -> None:
        """Encode frame → audio → decode → put decoded string in inbox."""
        audio = encode(frame)
        text, status = decode(audio)
        if text is not None:
            loopback_q.put(text)

    def peer_thread() -> None:
        """Simulates the remote peer: receives data, sends ACKs; sends data."""
        peer_seq = 0
        last_seen_seq = -1
        messages_to_send = [
            "Hello from peer!",
            "FSK loopback test",
            "Stop-and-Wait ARQ works!",
        ]
        sent_idx = 0

        while True:
            try:
                raw = loopback_q.get(timeout=ACK_TIMEOUT + 1)
            except queue.Empty:
                break

            # Parse sequence number
            if ':' not in raw:
                continue
            seq_s, payload = raw.split(':', 1)
            try:
                seq = int(seq_s)
            except ValueError:
                continue

            # Send ACK
            ack_frame = _ack_frame(seq)
            ack_audio  = encode(ack_frame)
            ack_text, _ = decode(ack_audio)
            if ack_text:
                inbox.put(ack_text)

            # Deliver payload (de-duplicate)
            if seq != last_seen_seq:
                last_seen_seq = seq
                inbox.put(f"[PEER] {payload}")

            # Peer sends its own messages
            if sent_idx < len(messages_to_send):
                msg    = messages_to_send[sent_idx]
                frame  = f"{peer_seq}:{msg}"
                inject(frame)
                sent_idx  += 1
                peer_seq   = 1 - peer_seq

    threading.Thread(target=peer_thread, daemon=True).start()

    seq = 0
    my_messages = [
        "Hello from host!",
        "Testing reliable delivery",
        "Goodbye!",
    ]
    for msg in my_messages:
        ok = send_reliable(msg, seq, inbox, tx_active,
                           loopback_audio_cb=inject)
        seq = 1 - seq
        time.sleep(0.5)

    time.sleep(2)


# ═══════════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="FSK two-way chat with ARQ")
    parser.add_argument('--loopback', action='store_true',
                        help='Run a loopback self-test (no audio hardware needed)')
    args = parser.parse_args()

    if not args.loopback and not _SD_AVAILABLE:
        print("sounddevice is required.  Install it with:  pip install sounddevice")
        sys.exit(1)

    inbox     : "queue.Queue[str]" = queue.Queue()
    tx_active  = threading.Event()

    print(f"\n{CYAN}{BOLD}  FSK Audio Modem — Two-Way Chat (Stop-and-Wait ARQ){RESET}")
    print(f"  {'─'*50}")

    if args.loopback:
        print(f"  {YELLOW}Loopback mode — no audio hardware used{RESET}\n")
        run_loopback(inbox, tx_active)

        # Drain and display received messages
        while not inbox.empty():
            msg = inbox.get_nowait()
            if not msg.startswith(ACK_PREFIX):
                _log_recv(msg)

        print(f"\n  {GREEN}Loopback test complete.{RESET}\n")
        return

    listener = Listener(inbox, tx_active)
    listener.start()

    print("  Type a message and press Enter to transmit.")
    print("  Ctrl+C to quit.\n")

    seq = 0
    try:
        while True:
            # Print any received messages first
            while not inbox.empty():
                raw = inbox.get_nowait()
                if raw.startswith(ACK_PREFIX):
                    continue  # ACKs handled inside send_reliable
                # Strip sequence prefix if present (data frames carry "seq:payload")
                if ':' in raw and raw[0].isdigit():
                    seq_s, payload = raw.split(':', 1)
                    rx_seq = int(seq_s)
                    _log_recv(payload)
                    # Send ACK back
                    ack = _ack_frame(rx_seq)
                    threading.Thread(
                        target=_transmit_raw,
                        args=(ack, tx_active),
                        daemon=True
                    ).start()
                else:
                    _log_recv(raw)

            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue

            ok  = send_reliable(line, seq, inbox, tx_active)
            seq = 1 - seq
            if not ok:
                print(f"  {RED}Message not acknowledged — check the connection.{RESET}")

    except KeyboardInterrupt:
        print(f"\n  {DIM}Shutting down …{RESET}")
    finally:
        listener.stop()
        print("  Goodbye.\n")


if __name__ == '__main__':
    main()

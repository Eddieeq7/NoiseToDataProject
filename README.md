# FSK Audio Modem

A software-defined modem that transmits and receives text messages entirely through sound — speaker on one end, microphone on the other.  Built for a Computer Networks class project to explore the **physical layer**.

---

## How It Works

### Modulation: Binary FSK (Frequency-Shift Keying)

Each bit is represented by a distinct audio tone:

| Bit | Frequency | Role |
|-----|-----------|------|
| `0` | **1200 Hz** | "space" tone |
| `1` | **2200 Hz** | "mark" tone |
| preamble | **800 Hz** | synchronisation carrier |

At **50 baud** (50 symbols per second), the modem achieves ~6 characters/second.  Each symbol lasts **882 samples** at a 44 100 Hz sample rate.

### Frame Format

Every transmission follows this structure over the wire (audio):

```
┌─────────────────────────────────────────────────────────────────┐
│  PREAMBLE        │ SYNC WORD  │ LENGTH │    DATA    │  CRC-8   │
│  1.0 s @ 800 Hz  │  16 bits   │ 16 bit │  n×8 bits  │  8 bits  │
└─────────────────────────────────────────────────────────────────┘
```

- **Preamble** — 800 Hz tone lets the receiver detect signal arrival.
- **Sync word** — `0xAA 0x7E` (HDLC-style flag).  Used to recover symbol-clock alignment with sub-symbol precision.
- **Length** — 16-bit big-endian byte count of the payload.
- **Data** — UTF-8 encoded message, MSB first per byte.
- **CRC-8** — Polynomial `0x07`; detects all single-bit errors and most burst errors.

### Reliable Data Transfer (Stop-and-Wait ARQ)

`two_way.py` adds a **Stop-and-Wait ARQ** layer on top of the physical FSK modem:

1. Each frame is prefixed with a 1-bit sequence number (`0:` or `1:`).
2. The sender waits up to **6 seconds** for an ACK before retransmitting.
3. After **3 failed retries** the message is marked undeliverable.
4. The receiver drops duplicate frames (same sequence number) and re-ACKs.

This mirrors the **rdt 3.0** protocol discussed in lecture.

---

## Project Structure

```
.
├── config.py          # All tunable constants (frequencies, baud rate, …)
├── modem.py           # Core FSK encode / decode logic
├── sender.py          # CLI: encode text and play through speaker
├── receiver.py        # CLI: record from microphone and decode
├── two_way.py         # Two-way chat with Stop-and-Wait ARQ
├── loopback_test.py   # Automated tests (no audio hardware required)
└── requirements.txt
```

---

## Setup

### 1. Install system dependency (macOS)

```bash
brew install portaudio
```

### 2. Create a Python virtual environment and install packages

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Run the loopback test first (no speakers/mic needed)

Verifies that encode → decode works correctly in software:

```bash
python loopback_test.py
```

Expected output:

```
  FSK Audio Modem — Loopback Test Suite
  ──────────────────────────────────────────────────────────
  [1] Round-trip encode → decode  (11 messages)
  ✓  [ 2100 ms]  'Hello, World!'
  ✓  [  260 ms]  'A'
  ...
  [4] Noise resilience (AWGN injection)
  ✓  SNR=+30 dB  → expect correct decode  [correct]
  ✓  SNR=+10 dB  → CRC should catch corruption  [CRC caught]
  ...
  17/17 tests passed
```

### Transmit a message

```bash
python sender.py "Hello from the physical layer!"
```

Optionally save to a WAV file (useful for cross-machine demos via USB/email):

```bash
python sender.py --save message.wav "Hello!"
```

### Receive a message

```bash
# Start receiver first, then run sender in another terminal
python receiver.py 15          # record for 15 seconds
```

Decode a saved WAV file:

```bash
python receiver.py --file message.wav
```

### Two-way chat with ARQ (run on two separate machines)

```bash
# On both machines:
python two_way.py
```

Type messages and press Enter.  Received messages appear automatically.

Self-test ARQ without audio hardware:

```bash
python two_way.py --loopback
```

---

## Design Notes

### Synchronisation

The receiver uses a two-stage synchronisation approach:

1. **Preamble detection** — Sliding-window FFT monitors energy at 800 Hz.  When energy drops below 25 % of peak, the preamble is considered over.
2. **Sync-word search with timing jitter correction** — The sync word (0xAA 0x7E) is searched across `SYNC_SEARCH_OFFSETS = 16` candidate starting positions, each offset by 1/16 of a symbol period.  This corrects for the ±1 symbol timing uncertainty left by the preamble detector.

### Error Detection

CRC-8 (polynomial 0x07) is computed over the raw UTF-8 payload bytes.  It detects:
- All single-bit errors.
- All burst errors of length ≤ 8.
- ~99.6 % of all longer error bursts.

If the CRC fails, the frame is discarded and (in `two_way.py`) a retransmit is requested.

### Frequency Choices

| Tone | Frequency | Reason |
|------|-----------|--------|
| Preamble | 800 Hz | Well separated from data tones; clearly audible |
| Bit-0 | 1200 Hz | Standard Bell 202 / V.23 "space" frequency |
| Bit-1 | 2200 Hz | Standard Bell 202 / V.23 "mark" frequency |

The 1000 Hz guard band between data tones and the wide FFT window (882 samples → 50 Hz/bin resolution) make false detections very unlikely.

---

## Tuning Parameters (`config.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `BAUD_RATE` | 50 | Lower = more reliable; higher = faster |
| `FREQ_ZERO / FREQ_ONE` | 1200 / 2200 Hz | Change the two data tones |
| `PREAMBLE_DURATION` | 1.0 s | Longer = easier to detect |
| `AMPLITUDE` | 0.7 | Output volume [0–1] |
| `ACK_TIMEOUT` | 6 s | Stop-and-Wait timeout in `two_way.py` |

---

## References

- Kurose & Ross, *Computer Networking: A Top-Down Approach* — Chapter 3 (rdt 3.0 Stop-and-Wait ARQ)
- Bell 202 modem standard (1200/2200 Hz FSK over telephone lines)
- HDLC framing (sync word 0x7E)
- ITU-T V.23 FSK specification

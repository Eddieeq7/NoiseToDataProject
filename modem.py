"""
modem.py  —  Core FSK audio modem: encoding and decoding.

Encoding pipeline
─────────────────
  text  →  UTF-8 bytes  →  bit stream
        →  frame: [SYNC_WORD | LENGTH(16) | DATA bits | CRC-8(8)]
        →  each bit mapped to a fixed-frequency tone (FSK)
        →  preceded by 1-second preamble tone at FREQ_PREAMBLE
        →  result: float32 numpy audio array

Decoding pipeline
─────────────────
  audio array
    →  locate preamble (sustained energy at FREQ_PREAMBLE)
    →  find preamble end (energy drop)
    →  extract one bit per symbol window using FFT energy comparison
    →  search for SYNC_WORD (with sub-symbol timing jitter correction)
    →  read LENGTH field  →  read DATA bits  →  verify CRC-8
    →  convert bits → bytes → UTF-8 text
"""

from __future__ import annotations
import numpy as np
from config import (
    SAMPLE_RATE, SAMPLES_PER_SYMBOL, DTYPE, AMPLITUDE,
    FREQ_ZERO, FREQ_ONE, FREQ_PREAMBLE, FREQ_BANDWIDTH,
    PREAMBLE_DURATION, TRAILING_SILENCE,
    PREAMBLE_THRESHOLD, PREAMBLE_MIN_SNR, PREAMBLE_MIN_RUN,
    SYNC_SEARCH_OFFSETS, SYNC_WORD,
)


# ═══════════════════════════════════════════════════════════════════════════
# Low-level signal helpers
# ═══════════════════════════════════════════════════════════════════════════

def _tone(freq: float, n_samples: int, amp: float = AMPLITUDE,
          phase_offset: float = 0.0) -> np.ndarray:
    """Return a float32 sine-wave array at *freq* Hz, *n_samples* long."""
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    return (amp * np.sin(2.0 * np.pi * freq * t + phase_offset)).astype(DTYPE)


def _freq_energy(chunk: np.ndarray, target_freq: float) -> float:
    """
    Return the spectral energy near *target_freq* in *chunk*.

    Uses FFT magnitude; sums FREQ_BANDWIDTH bins either side of the
    nearest bin for robustness against minor frequency drift.
    """
    fft_mag = np.abs(np.fft.rfft(chunk))
    freqs   = np.fft.rfftfreq(len(chunk), 1.0 / SAMPLE_RATE)
    centre  = int(np.argmin(np.abs(freqs - target_freq)))
    lo = max(0, centre - FREQ_BANDWIDTH)
    hi = min(len(fft_mag), centre + FREQ_BANDWIDTH + 1)
    return float(np.sum(fft_mag[lo:hi]))


def _decode_symbol(chunk: np.ndarray) -> int:
    """Return 0 or 1 by comparing FSK tone energy in *chunk*."""
    e0 = _freq_energy(chunk, FREQ_ZERO)
    e1 = _freq_energy(chunk, FREQ_ONE)
    return 1 if e1 > e0 else 0


# ═══════════════════════════════════════════════════════════════════════════
# Bit / byte conversion
# ═══════════════════════════════════════════════════════════════════════════

def _bytes_to_bits(data: bytes) -> list[int]:
    bits: list[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def _bits_to_bytes(bits: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        b = 0
        for j in range(8):
            b = (b << 1) | bits[i + j]
        out.append(b)
    return bytes(out)


# ═══════════════════════════════════════════════════════════════════════════
# CRC-8  (polynomial 0x07: x^8 + x^2 + x + 1)
# ═══════════════════════════════════════════════════════════════════════════

def _crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


# ═══════════════════════════════════════════════════════════════════════════
# Encoding
# ═══════════════════════════════════════════════════════════════════════════

def encode(text: str) -> np.ndarray:
    """
    Encode *text* into a float32 audio array using FSK modulation.

    Frame layout (bits)
    ───────────────────
    SYNC_WORD (16) | LENGTH (16, big-endian) | DATA (8 × len) | CRC-8 (8)
    """
    raw      = text.encode('utf-8')
    crc      = _crc8(raw)
    length   = len(raw)

    # Build the complete bit stream for this frame
    frame_bits: list[int] = list(SYNC_WORD)
    for shift in range(15, -1, -1):           # 2-byte big-endian length
        frame_bits.append((length >> shift) & 1)
    frame_bits += _bytes_to_bits(raw)
    for shift in range(7, -1, -1):            # 1-byte CRC
        frame_bits.append((crc >> shift) & 1)

    # Preamble
    n_preamble = int(SAMPLE_RATE * PREAMBLE_DURATION)
    segments: list[np.ndarray] = [_tone(FREQ_PREAMBLE, n_preamble)]

    # Data tones — phase-continuous within preamble and data sections
    phase = 0.0
    for bit in frame_bits:
        freq = FREQ_ONE if bit else FREQ_ZERO
        segments.append(_tone(freq, SAMPLES_PER_SYMBOL, phase_offset=phase))
        phase = (phase + 2.0 * np.pi * freq * SAMPLES_PER_SYMBOL / SAMPLE_RATE) % (2.0 * np.pi)

    # Trailing silence
    segments.append(np.zeros(int(SAMPLE_RATE * TRAILING_SILENCE), dtype=DTYPE))
    return np.concatenate(segments)


# ═══════════════════════════════════════════════════════════════════════════
# Decoding helpers
# ═══════════════════════════════════════════════════════════════════════════

def preamble_diagnostics(audio: np.ndarray) -> dict:
    """
    Return a dict of signal-level statistics useful for debugging mic/speaker issues.
    Call this when decode() returns 'No preamble detected'.
    """
    step = SAMPLES_PER_SYMBOL // 4
    win  = SAMPLES_PER_SYMBOL
    energies: list[float] = []
    for start in range(0, len(audio) - win, step):
        energies.append(_freq_energy(audio[start:start + win], FREQ_PREAMBLE))
    if not energies:
        return {}
    sorted_e    = sorted(energies)
    noise_floor = sorted_e[max(0, len(sorted_e) // 4)]
    peak        = sorted_e[-1]
    ratio       = (peak / noise_floor) if noise_floor > 0 else float('inf')
    threshold   = max(peak * PREAMBLE_THRESHOLD, noise_floor * PREAMBLE_MIN_SNR * 0.5)
    min_run     = max(4, int(PREAMBLE_DURATION * SAMPLE_RATE / step * PREAMBLE_MIN_RUN))
    run_count = 0
    max_run   = 0
    for e in energies:
        if e >= threshold:
            run_count += 1
            max_run    = max(max_run, run_count)
        else:
            run_count = 0
    return {
        'peak_energy':   peak,
        'noise_floor':   noise_floor,
        'snr_ratio':     ratio,
        'snr_required':  PREAMBLE_MIN_SNR,
        'max_run_windows': max_run,
        'min_run_required': min_run,
        'passed_snr':    ratio >= PREAMBLE_MIN_SNR,
        'passed_run':    max_run >= min_run,
    }


def _find_preamble_end(audio: np.ndarray) -> int:
    """
    Scan the audio for a *valid* preamble and return the sample index where
    it ends.

    A valid preamble must satisfy two conditions that filter out ambient noise:

    1. **SNR gate** — peak 800 Hz energy must exceed the noise floor
       (25th-percentile of all window energies) by at least PREAMBLE_MIN_SNR.
       Real speech/audio has orders-of-magnitude more 800 Hz energy than
       background room noise; random hum or hiss almost never passes this.

    2. **Duration gate** — the high-energy region must span at least
       PREAMBLE_MIN_RUN × PREAMBLE_DURATION seconds of consecutive windows.
       A genuine 1-second preamble tone sustains easily; brief noise spikes
       do not.

    Returns the sample position at the end of the strongest qualifying run,
    or -1 if no valid preamble is found.
    """
    step = SAMPLES_PER_SYMBOL // 4   # quarter-symbol steps  (~5 ms each)
    win  = SAMPLES_PER_SYMBOL

    positions: list[int]   = []
    energies:  list[float] = []

    for start in range(0, len(audio) - win, step):
        e = _freq_energy(audio[start:start + win], FREQ_PREAMBLE)
        positions.append(start + win)
        energies.append(e)

    if not energies:
        return -1

    peak = max(energies)
    if peak == 0.0:
        return -1

    # ── Noise floor: 25th-percentile of all window energies ────────────────
    sorted_e    = sorted(energies)
    noise_floor = sorted_e[max(0, len(sorted_e) // 4)]

    # ── SNR gate ────────────────────────────────────────────────────────────
    if noise_floor > 0 and peak < noise_floor * PREAMBLE_MIN_SNR:
        return -1   # no window is meaningfully above the noise floor

    # Dynamic threshold: must clear both the relative peak and noise floor
    threshold = max(peak * PREAMBLE_THRESHOLD,
                    noise_floor * PREAMBLE_MIN_SNR * 0.5)

    # ── Duration gate ───────────────────────────────────────────────────────
    # Minimum consecutive high-energy windows required for a valid preamble
    min_run = max(4, int(PREAMBLE_DURATION * SAMPLE_RATE / step * PREAMBLE_MIN_RUN))

    # Walk the energy profile; keep the strongest qualifying run
    best_end     = -1
    best_peak_e  = 0.0
    run_count    = 0
    run_peak_e   = 0.0
    run_end_pos  = -1

    for pos, e in zip(positions, energies):
        if e >= threshold:
            run_count  += 1
            run_peak_e  = max(run_peak_e, e)
            run_end_pos = pos
        else:
            if run_count >= min_run and run_peak_e > best_peak_e:
                best_peak_e = run_peak_e
                best_end    = run_end_pos
            run_count  = 0
            run_peak_e = 0.0

    # Handle the case where the recording ends while still in the preamble
    if run_count >= min_run and run_peak_e > best_peak_e:
        best_end = run_end_pos

    return best_end


def _extract_bits(audio: np.ndarray, start: int) -> list[int]:
    """
    Extract bits from *audio* starting at sample *start*,
    one bit per SAMPLES_PER_SYMBOL window.
    """
    bits: list[int] = []
    pos = start
    while pos + SAMPLES_PER_SYMBOL <= len(audio):
        bits.append(_decode_symbol(audio[pos:pos + SAMPLES_PER_SYMBOL]))
        pos += SAMPLES_PER_SYMBOL
    return bits


def _find_sync(bits: list[int]) -> int:
    """
    Search for SYNC_WORD in *bits*.
    Returns the index of the first bit *after* the sync word, or -1.
    """
    sw     = list(SYNC_WORD)
    sw_len = len(sw)
    for i in range(len(bits) - sw_len + 1):
        if bits[i:i + sw_len] == sw:
            return i + sw_len
    return -1


# ═══════════════════════════════════════════════════════════════════════════
# Decoding
# ═══════════════════════════════════════════════════════════════════════════

def decode(audio: np.ndarray) -> tuple[str | None, str]:
    """
    Decode audio produced by :func:`encode` back to text.

    Parameters
    ----------
    audio : float32 numpy array

    Returns
    -------
    (text, status)
        *text* is the decoded string on success, or ``None`` on failure.
        *status* is ``'OK'`` or a human-readable error description.
    """
    # ── Step 1: locate preamble ────────────────────────────────────────────
    preamble_end = _find_preamble_end(audio)
    if preamble_end < 0:
        return None, "No preamble detected"

    # ── Step 2: clock recovery via sub-symbol timing search ────────────────
    # _find_preamble_end is accurate to within ~one symbol period.  Search
    # over a window spanning 1 symbol BEFORE to 2 symbols AFTER the detected
    # preamble end, stepping by 1/SYNC_SEARCH_OFFSETS of a symbol period.
    # This corrects timing jitter without needing explicit clock recovery.
    step_size    = max(1, SAMPLES_PER_SYMBOL // SYNC_SEARCH_OFFSETS)
    search_start = max(0, preamble_end - SAMPLES_PER_SYMBOL)
    search_end   = preamble_end + 2 * SAMPLES_PER_SYMBOL
    num_steps    = (search_end - search_start) // step_size + 1

    data_start     = -1
    bits_best:  list[int] = []

    for step_i in range(num_steps):
        candidate_start = search_start + step_i * step_size
        bits_candidate  = _extract_bits(audio, candidate_start)
        bits_best       = bits_candidate   # always update for error messages
        ds = _find_sync(bits_candidate)
        if ds >= 0:
            data_start = ds
            bits_best  = bits_candidate
            break

    if data_start < 0:
        return None, (
            f"Sync word not found after preamble "
            f"(tried {num_steps} timing candidates over "
            f"{(search_end - search_start) / SAMPLE_RATE * 1000:.0f} ms window, "
            f"got {len(bits_best)} bits in last attempt)"
        )

    # ── Step 3: read LENGTH field (16 bits, big-endian) ────────────────────
    pos = data_start
    if pos + 16 > len(bits_best):
        return None, "Frame truncated: missing length field"

    length = 0
    for b in bits_best[pos:pos + 16]:
        length = (length << 1) | b
    pos += 16

    if length == 0 or length > 65535:
        return None, f"Implausible length field: {length}"

    # ── Step 4: read DATA bits ─────────────────────────────────────────────
    n_data_bits = length * 8
    if pos + n_data_bits + 8 > len(bits_best):
        return None, (
            f"Frame truncated: need {n_data_bits + 8} bits, "
            f"have {len(bits_best) - pos} (decoded length={length})"
        )

    data_bits = bits_best[pos:pos + n_data_bits]
    pos += n_data_bits

    # ── Step 5: read and verify CRC-8 ─────────────────────────────────────
    rx_crc = 0
    for b in bits_best[pos:pos + 8]:
        rx_crc = (rx_crc << 1) | b

    data_bytes = _bits_to_bytes(data_bits)
    exp_crc    = _crc8(data_bytes)

    if rx_crc != exp_crc:
        return None, (
            f"CRC-8 mismatch: received {rx_crc:#04x}, "
            f"expected {exp_crc:#04x} — data may be corrupted"
        )

    # ── Step 6: decode UTF-8 ──────────────────────────────────────────────
    try:
        return data_bytes.decode('utf-8'), "OK"
    except UnicodeDecodeError as exc:
        return None, f"UTF-8 decode error: {exc}"


# ═══════════════════════════════════════════════════════════════════════════
# Convenience: encode to WAV bytes (for saving / file transfer)
# ═══════════════════════════════════════════════════════════════════════════

def encode_to_wav(text: str) -> bytes:
    """Encode *text* and return a WAV-formatted byte string."""
    import io, wave, struct
    audio_f32 = encode(text)
    audio_i16 = (audio_f32 * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_i16.tobytes())
    return buf.getvalue()


def decode_from_wav(wav_bytes: bytes) -> tuple[str | None, str]:
    """Decode a WAV byte string produced by :func:`encode_to_wav`."""
    import io, wave
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, 'rb') as wf:
        raw = wf.readframes(wf.getnframes())
    audio_i16 = np.frombuffer(raw, dtype=np.int16)
    audio_f32 = audio_i16.astype(np.float32) / 32767.0
    return decode(audio_f32)

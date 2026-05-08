"""
config.py  —  Global constants for the FSK audio modem.

Modulation scheme: Binary FSK (Frequency-Shift Keying)
  bit '0'  →  FREQ_ZERO  (1200 Hz)
  bit '1'  →  FREQ_ONE   (2200 Hz)
  preamble →  FREQ_PREAMBLE (800 Hz)

Frame format transmitted over audio:
  [ PREAMBLE 1 s @ 800 Hz ][ SYNC_WORD 16 bits ][ LENGTH 16 bits ][ DATA n*8 bits ][ CRC8 8 bits ]
"""

# ── Audio device ────────────────────────────────────────────────────────────
SAMPLE_RATE         = 44100       # Hz
CHANNELS            = 1
DTYPE               = 'float32'
CHUNK_SIZE          = 2048        # frames per read block

# ── Modulation ──────────────────────────────────────────────────────────────
BAUD_RATE           = 50                          # symbols / second
SAMPLES_PER_SYMBOL  = SAMPLE_RATE // BAUD_RATE    # 882 samples

FREQ_ZERO           = 1200.0   # Hz  →  bit 0  (space)
FREQ_ONE            = 2200.0   # Hz  →  bit 1  (mark)
FREQ_PREAMBLE       = 800.0    # Hz  →  preamble carrier (not used for data)
FREQ_BANDWIDTH      = 3        # ± FFT bins to sum when measuring energy

AMPLITUDE           = 0.70     # peak amplitude  [0.0 – 1.0]

# ── Frame structure ─────────────────────────────────────────────────────────
PREAMBLE_DURATION   = 1.0      # seconds
TRAILING_SILENCE    = 0.3      # seconds of silence appended after last bit

# Sync word: 0xAA (10101010) followed by 0x7E (01111110) — classic HDLC flag
SYNC_WORD: list[int] = [
    0, 1, 0, 1, 0, 1, 0, 1,   # 0xAA
    0, 1, 1, 1, 1, 1, 1, 0,   # 0x7E
]

# ── Receiver ────────────────────────────────────────────────────────────────
PREAMBLE_THRESHOLD  = 0.25     # fraction of peak preamble energy; below = end
PREAMBLE_MIN_SNR    = 2.0      # preamble must be this many × the noise floor to be valid
PREAMBLE_MIN_RUN    = 0.35     # fraction of PREAMBLE_DURATION required as consecutive windows
SYNC_SEARCH_OFFSETS = 16       # sub-symbol timing candidates to try
DEFAULT_RECORD_SECS = 20       # seconds to record when no duration is given
ENERGY_THRESH_RMS   = 0.003    # minimum RMS to consider a chunk as non-silent
MAX_SILENCE_SECS    = 2.0      # silence duration that ends a capture session

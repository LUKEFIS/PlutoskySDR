import numpy as np
import matplotlib.pyplot as plt
import time
import adi

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Target subfolder inside base directory
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")


# --- 2. FILE ENUMERATION FUNCTION ---
def get_enumerated_filepath(
    folder_path=GRAPHS_DIR, base_name="pluto_dashboard", ext=".png"
):
    """Creates the target directory if missing, and auto-increments

    file numbers to prevent overwriting existing files.
    """
    os.makedirs(folder_path, exist_ok=True)

    counter = 1
    while True:
        filename = f"{base_name}{counter}{ext}"
        filepath = os.path.join(folder_path, filename)
        if not os.path.exists(filepath):
            return filepath
        counter += 1

# --- 1. SDR & RF CONFIGURATION ---
sdr = adi.Pluto(uri="ip:192.168.2.1")

# Use a stable, standard sampling rate within physical limits
sdr.sample_rate = int(20e6)


SPS = 8
ALPHA = 0.3
FILTERSYMBOLLENGTH = 8
QAMNUM = 4

# Calculate the precise occupied bandwidth
occupied_bw = int((sdr.sample_rate / SPS) * (1 + ALPHA)) 

print("Should OCCUPY: ", occupied_bw / 1e6, "MHz")
occupied_bw = 20e6

sdr.tx_rf_bandwidth = int(occupied_bw)
sdr.rx_rf_bandwidth = int(occupied_bw)

sdr.rx_output_type = "raw"

rxlo = 1e9
sdr.tx_lo = int(rxlo)
sdr.rx_lo = int(rxlo)

FULL_SCALE_REF = 2**14

sdr.tx_hardwaregain_chan0 = -15  # TX Attenuation in dB
sdr.tx_cyclic_buffer = True      # Hardware loop playback
sdr.rx_buffer_size = 10000000      # Complex samples per rx call
sdr.gain_control_mode_chan0 = 'slow_attack' # auto gain control


# --- 2. SIGNAL PROCESSING FUNCTIONS ---

def generateSymbolsFromBits(bits, qamN):
    bits = np.array(bits, dtype=np.uint8)
    bits_per_symbol = int(np.log2(qamN))
    if bits_per_symbol % 2 != 0:
        raise ValueError("qamN must be a square QAM constellation (4, 16, 64, 256...)")

    remainder = len(bits) % bits_per_symbol
    if remainder != 0:
        padding = bits_per_symbol - remainder
        bits = np.append(bits, np.zeros(padding, dtype=np.uint8))

    bit_groups = bits.reshape(-1, bits_per_symbol)
    powers_of_two = 2 ** np.arange(bits_per_symbol)[::-1]
    symbol_indices = np.sum(bit_groups * powers_of_two, axis=1)

    grid_size = int(np.sqrt(qamN))
    pam_values = np.arange(grid_size) * 2 - (grid_size - 1)

    i_grid, q_grid = np.meshgrid(pam_values, pam_values)
    constellation = i_grid.flatten() + 1j * q_grid.flatten()

    symbols = constellation[symbol_indices]
    max_magnitude = np.max(np.abs(constellation))
    return symbols / max_magnitude


def get_rrc_taps(sps, num_symbols, ALPHA):
    t = np.arange(-num_symbols / 2, num_symbols / 2 + 1/sps, 1/sps)
    taps = np.zeros(len(t))

    for i, ti in enumerate(t):
        if ALPHA == 0:
            # Pure sinc (Nyquist) filter -- no excess bandwidth, no singularities
            taps[i] = np.sinc(ti)
        elif ti == 0.0:
            taps[i] = 1.0 - ALPHA + (4 * ALPHA / np.pi)
        elif np.isclose(np.abs(ti), 1.0 / (4 * ALPHA)):
            taps[i] = (ALPHA / np.sqrt(2)) * (
                (1 + 2/np.pi) * np.sin(np.pi / (4 * ALPHA)) +
                (1 - 2/np.pi) * np.cos(np.pi / (4 * ALPHA))
            )
        else:
            numerator = (
                np.sin(np.pi * ti * (1 - ALPHA)) +
                4 * ALPHA * ti * np.cos(np.pi * ti * (1 + ALPHA))
            )
            denominator = np.pi * ti * (1.0 - (4 * ALPHA * ti) ** 2)
            taps[i] = numerator / denominator

    taps /= np.sqrt(np.sum(taps ** 2))
    return taps


def circular_convolve(x, taps):
    """
    Circularly convolves x with taps, producing an output the SAME LENGTH
    as x (not len(x)+len(taps)-1 like linear/'full' convolution).

    This is what makes the RRC filter's start and end blend into each
    other seamlessly, so that np.tile()-ing the result produces a
    perfectly periodic signal with NO amplitude dip/seam at the loop
    boundary (unlike np.convolve(mode='full'), whose ramp-up/ramp-down
    filter transients create a real zero-crossing every time the buffer
    wraps).

    NOTE: this shifts the effective timing/group-delay alignment of the
    output relative to plain np.convolve(mode='full') -- since the demod
    below uses fixed-phase downsampling (rx_cropped[::sps], no timing
    recovery), that alignment shift can degrade the recovered
    constellation even though the transmitted signal itself is cleaner
    (no seam). If you see a scattered/untight constellation after
    switching to this, that's very likely a timing-phase mismatch, not
    a real signal-quality problem -- consider adding a phase search on
    the RX side to compensate.
    """
    n = len(x)
    tap_len = len(taps)

    # Center the taps in a zero-padded buffer of length n, then roll so
    # tap index 0 (the "center" of the RRC) sits at array index 0. This
    # is the standard trick for turning a linear-phase FIR filter into
    # its circular equivalent for FFT-based circular convolution.
    taps_padded = np.zeros(n, dtype=complex)
    taps_padded[:tap_len] = taps
    center = tap_len // 2
    taps_padded = np.roll(taps_padded, -center)

    X = np.fft.fft(x)
    H = np.fft.fft(taps_padded)
    return np.fft.ifft(X * H)


def get_SDR_buffer(message, SPS):
    bits = np.unpackbits(np.frombuffer(message.encode('utf-8'), dtype=np.uint8))
    symbols = generateSymbolsFromBits(bits, QAMNUM)

    # Create upsampled spacing sequence [Sym, 0, 0, 0...]
    upsampled = np.zeros(len(symbols) * SPS, dtype=complex)
    upsampled[::SPS] = symbols

    rrc_taps = get_rrc_taps(sps=SPS, num_symbols=FILTERSYMBOLLENGTH, ALPHA=ALPHA)

    # Circular convolution instead of linear ('full') convolution -- makes
    # the tiled/looped buffer seamless (no zero-dip at the loop boundary).
    # See circular_convolve() docstring for the timing-alignment caveat.
    core_signal = circular_convolve(upsampled, rrc_taps)

    # Tile the (now genuinely periodic) burst to cleanly pack hardware
    # cyclic buffers.
    min_hardware_samples = 32768
    repeats = int(np.ceil(min_hardware_samples / len(core_signal)))
    packed_signal = np.tile(core_signal, repeats)

    # Scale output float magnitude to 16-bit integer hardware space.
    scaled_signal = packed_signal / np.max(np.abs(packed_signal)) * FULL_SCALE_REF
    return scaled_signal


def demodulate_rx_raw_slice(rx_samples, qamN=4, sps=8):
    """
    Crops down to 10,000 samples, downsamples, and dynamically thresholds
    the signal back into bits and text based on an arbitrary square QAM size N.
    """
    # 1. Calculate bits per symbol
    bits_per_symbol = int(np.log2(qamN))
    grid_size = int(np.sqrt(qamN))  # e.g., 4 for 16-QAM

    # 2. Crop and direct downsample
    rx_cropped = rx_samples[:70000]
    extracted_symbols = rx_cropped[::sps]

    # 3. Recreate the normalized decision boundaries used during generation
    pam_values = np.arange(grid_size) * 2 - (grid_size - 1)
    i_grid, q_grid = np.meshgrid(pam_values, pam_values)
    constellation = i_grid.flatten() + 1j * q_grid.flatten()
    max_magnitude = np.max(np.abs(constellation))
    normalized_constellation = constellation / max_magnitude

    # 4. Map each over-the-air symbol to the closest ideal constellation point
    recovered_bits = []
    for sym in extracted_symbols:
        # Find the index of the closest ideal QAM point (Minimum Euclidean Distance)
        distances = np.abs(normalized_constellation - sym)
        best_index = np.argmin(distances)

        # Convert that integer index back into its original binary bit sequence
        # e.g., index 5 -> [0, 1, 0, 1]
        bits = np.array([(best_index >> i) & 1 for i in range(bits_per_symbol)[::-1]], dtype=np.uint8)
        recovered_bits.extend(bits)

    recovered_bits = np.array(recovered_bits, dtype=np.uint8)

    # 5. Pack bits into bytes and decode to text
    packed_bytes = np.packbits(recovered_bits)
    decoded_text = packed_bytes.tobytes().decode('utf-8', errors='ignore')

    return decoded_text


def plot_sdr_dashboard(rx_samples, total_power_dbfs, qamN=4, sps=8, filename=None):
    """
    Combines the RF Spectrum, Time-Domain Waveform, and the IQ Constellation
    all into a single, clean visualization frame.


    """
    if filename is None:
        filename = get_enumerated_filepath()

    fft_samples = np.fft.fftshift(np.fft.fft(rx_samples)) / len(rx_samples)
    fft_dbfs = 20 * np.log10(np.abs(fft_samples) / FULL_SCALE_REF + 1e-12)
    freqs = (np.fft.fftshift(np.fft.fftfreq(len(rx_samples), 1.0 / sdr.sample_rate)) + rxlo) / 1e6
    # 1. Prepare data for the constellation subplot
    rx_cropped = rx_samples[:10000]
    extracted_symbols = rx_cropped[::sps]

    grid_size = int(np.sqrt(qamN))
    pam_values = np.arange(grid_size) * 2 - (grid_size - 1)
    i_grid, q_grid = np.meshgrid(pam_values, pam_values)
    constellation = i_grid.flatten() + 1j * q_grid.flatten()
    ideal_grid = constellation / np.max(np.abs(constellation))

    raw_scale = np.mean(np.abs(extracted_symbols))
    ideal_grid_scaled = ideal_grid * raw_scale

    # 2. Prepare data for the time domain subplot
    rx_slice = rx_samples[:200]
    sample_indices = np.arange(len(rx_slice))

    # 3. Initialize a large figure layout
    # Using gridspec to keep the constellation square while stretching the time/freq plots
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3) # 2 rows, 3 columns layout

    # --- SUBPLOT 1: FREQUENCY DOMAIN (Top Left, spans 2 columns) ---
    ax_spec = fig.add_subplot(gs[0, :2])
    ax_spec.plot(freqs, fft_dbfs, label="Spectrum Density", color='g')
    ax_spec.axhline(y=total_power_dbfs, color='r', linestyle='--',
                    label=f'Integrated Power ({total_power_dbfs:.1f} dBFS)')
    ax_spec.set_title("Received Spectrum & Power Measurement")
    ax_spec.set_xlabel("Frequency (MHz)")
    ax_spec.set_ylabel("Power (dBFS)")
    ax_spec.set_ylim([-120, 5])
    ax_spec.grid(True, linestyle=":", alpha=0.5)
    ax_spec.legend(loc="upper right")

    # --- SUBPLOT 2: TIME DOMAIN (Bottom Left, spans 2 columns) ---
    ax_time = fig.add_subplot(gs[1, :2])
    ax_time.plot(sample_indices, rx_slice.real, label="In-Phase (I / Real)", color="blue", linewidth=1.5)
    ax_time.plot(sample_indices, rx_slice.imag, label="Quadrature (Q / Imag)", color="orange", linewidth=1.5)
    ax_time.set_title("First 200 Samples of Raw RX Buffer (Time Domain)")
    ax_time.set_xlabel("Sample Index")
    ax_time.set_ylabel("Raw Amplitude")
    ax_time.grid(True, linestyle="--", alpha=0.6)
    ax_time.legend(loc="upper right")

    # --- SUBPLOT 3: CONSTELLATION DIAGRAM (Spans right column entirely) ---
    ax_const = fig.add_subplot(gs[:, 2]) # spans row 0 and 1 in the 3rd column
    ax_const.scatter(extracted_symbols.real, extracted_symbols.imag,
                     color='purple', alpha=0.4, edgecolors='none', s=15, label='Raw RX Points')


    ax_const.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax_const.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax_const.set_title(f"Raw RX Constellation ({qamN}-QAM)")
    ax_const.set_xlabel("In-Phase (I / Real)")
    ax_const.set_ylabel("Quadrature (Q / Imag)")
    ax_const.grid(True, linestyle=":", alpha=0.5)
    ax_const.set_aspect('equal', adjustable='box') # Force it to stay square!
    ax_const.legend(loc="upper right")

    # Save layout
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"SDR Analysis Dashboard saved to {filename}")


# --- 3. TRANSMIT & RECEIVE REAL OPERATION ---
tx_signal = get_SDR_buffer("hello reciever!", SPS)

print("Transmitting continuous signal...")
sdr.tx(tx_signal)
time.sleep(0.5)                  # Allow RF front-end to stabilize

print("Capturing complex IQ samples...")
rx_samples = sdr.rx()
sdr.tx_destroy_buffer()          # Stop background transmission safely
num_zeros = np.sum(np.abs(rx_samples) < 1e-6)          # exact/near-exact zeros
print(f"Zero (near-zero) samples: {num_zeros} / {len(rx_samples)} ({100*num_zeros/len(rx_samples):.2f}%)")


# --- 4. CLIPPING & POWER ANALYSIS ---
peak_val = np.max(np.abs(rx_samples))
time_peak_dbfs = 20 * np.log10(peak_val / FULL_SCALE_REF)

if time_peak_dbfs >= -0.1:
    print(f"WARNING: Receiver ADC is CLIPPING! Peak: {time_peak_dbfs:.2f} dBFS (Reduce RX Gain)")
else:
    print(f"Time-Domain Peak: {time_peak_dbfs:.2f} dBFS (Clean signal)")

total_power_linear = np.mean(np.abs(rx_samples)**2) / (FULL_SCALE_REF**2)
total_power_dbfs = 10 * np.log10(total_power_linear + 1e-12)
print(f"Total Band Power across Sample Rate Window: {total_power_dbfs:.2f} dBFS")

symbol_rate = sdr.sample_rate / SPS
bits_per_symbol = int(np.log2(4)) # 4-QAM
datarate_bps = symbol_rate * bits_per_symbol

print(f"--- Link Characteristics ---")
print(f"Symbol Rate : {symbol_rate / 1e6:.2f} MBaud")
print(f"Bit Rate    : {datarate_bps / 1e6:.2f} Mbps")


print("RECOVERED: ", demodulate_rx_raw_slice(rx_samples, QAMNUM, SPS))

plot_sdr_dashboard(rx_samples, total_power_dbfs, qamN=QAMNUM, sps=SPS)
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

sdr.tx_hardwaregain_chan0 = -20  # TX Attenuation in dB
sdr.tx_cyclic_buffer = True     # Hardware loop playback
sdr.rx_buffer_size = 100000      # Complex samples per rx call
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = 20  # dB, adjust as needed 
#sdr.gain_control_mode_chan0 = 'slow_attack' # auto gain control


def get_rrc_taps(sps, num_symbols, alpha):
    """Generates normalized Root-Raised Cosine (RRC) FIR filter taps."""
    # Create time vector centered at zero
    t = np.arange(-num_symbols / 2, num_symbols / 2 + 1 / sps, 1 / sps)
    taps = np.zeros(len(t))

    for i, ti in enumerate(t):
        if ti == 0.0:
            taps[i] = 1.0 - alpha + (4 * alpha / np.pi)
        elif alpha != 0 and np.isclose(np.abs(ti), 1.0 / (4 * alpha)):
            taps[i] = (alpha / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))
            )
        else:
            denom = np.pi * ti * (1.0 - (4 * alpha * ti) ** 2)
            numer = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(
                np.pi * ti * (1 + alpha)
            )
            taps[i] = numer / denom

    # Normalize energy to unity
    return taps / np.sqrt(np.sum(taps**2))


def get_SDR_buffer(SPS):
    symbolpre = np.array([1+1j,-1-1j,1-1j,-1+1j])
    symbols = np.tile((symbolpre), 1000)
    upsampled = np.zeros(len(symbols) * SPS, dtype=complex)
    upsampled[::SPS] = symbols
    
    taps = get_rrc_taps(sps=SPS, num_symbols=FILTERSYMBOLLENGTH, alpha=ALPHA)
    tx_buffer = np.convolve(upsampled, taps, mode="same")

    scale = np.max(np.abs(tx_buffer))
    tx_buffer = tx_buffer * (FULL_SCALE_REF / scale)

    return tx_buffer

def crop_between_first_two_dips(buffer, threshold=10):
    below = np.abs(buffer) < threshold
    starts = np.where(np.diff(below.astype(int)) == 1)[0] + 1

    if len(starts) < 2:
        raise ValueError("Found fewer than two dips.")

    return buffer[starts[0]:starts[1]]


# --- 3. TRANSMIT & RECEIVE REAL OPERATION ---

tx_signal = get_SDR_buffer(SPS)

print("Capturing packet...")
    # Stop background transmission safely
sdr.tx(tx_signal)
rx_samples = sdr.rx() 
sdr.tx_destroy_buffer()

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

#rx_buffer =  crop_between_first_two_dips(rx_samples)
rx_buffer = rx_samples[:10000]

#print("RECOVERED: ", demodulate_rx_raw_slice(rx_samples, QAMNUM, SPS))

NUM_SAMP = 500
START = 100
chopped_buffer = rx_buffer[START:START +NUM_SAMP] 
print(chopped_buffer)

I = chopped_buffer.real
Q = chopped_buffer.imag



taps = get_rrc_taps(sps=SPS, num_symbols=FILTERSYMBOLLENGTH, alpha=ALPHA)
rx_convolved = np.convolve(chopped_buffer, taps, mode="same")


fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 4))

I = rx_convolved.real
Q = rx_convolved.imag

# Magnitude plot
ax1.plot(np.abs(rx_buffer))
ax1.set_title("Buffer Magnitude")
ax1.set_xlabel("Sample Index")
ax1.set_ylabel("Magnitude")
ax1.grid(True)

# Constellation (first 10 samples)
ax2.scatter(rx_buffer[:NUM_SAMP].real, rx_buffer[:NUM_SAMP].imag, s=60)
ax2.set_title("First 10 Samples")
ax2.set_xlabel("In-Phase (I)")
ax2.set_ylabel("Quadrature (Q)")
ax2.grid(True)
ax2.set_aspect("equal", adjustable="box")

ax3.plot(I)
ax3.set_title("In Phase")
ax3.set_xlabel("Sample Index")
ax3.set_ylabel("Value")
ax3.grid(True)

ax4.plot(Q)
ax4.set_title("Quadrature")
ax4.set_xlabel("Sample Index")
ax4.set_ylabel("Value")
ax4.grid(True)

plt.tight_layout()
plt.savefig("test.png", dpi=150)

    

#plot_sdr_dashboard(rx_samples, total_power_dbfs, qamN=QAMNUM, sps=SPS)
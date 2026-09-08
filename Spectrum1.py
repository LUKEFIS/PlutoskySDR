import matplotlib
matplotlib.use('TkAgg')  #
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import adi

# ==========================================
# 1. PLUTOSDR CONFIGURATION
# ==========================================
#192.168.1.10 for ubuntu(ethernet)
sdr = adi.Pluto("ip:192.168.1.10")

# Radio Settings
sample_rate = int(20e6)         # 20 MHz sample rate
sdr.sample_rate = sample_rate

# --- RX Configuration ---
sdr.rx_lo = int(1.0e9)          # RX tuned to 1.0 GHz center
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = 30  # 30 dB manual gain
sdr.rx_buffer_size = 10000      # Buffer size set to 10000

# Tracking Filters
sdr.quadrature_tracking_en = True
sdr.rfdc_tracking_en = True
sdr.bbdc_tracking_en = True

# --- TX Configuration ---
sdr.tx_lo = int(1.01e9)          # TX tuned to 1.01 GHz (+10 MHz offset)
sdr.tx_hardwaregain_chan0 = -15  # -15 dB TX gain
sdr.tx_cyclic_buffer = True      # Loop buffer continuously in FPGA hardware

# ==========================================
# 2. START CONTINUOUS TRANSMISSION
# ==========================================
num_tx_samples = 1024
tx_signal = (np.ones(num_tx_samples) + 1j * np.ones(num_tx_samples)) * (2**14 - 1)
sdr.tx(tx_signal)

print("-> Continuous TX active at 1.01 GHz")
print("-> Streaming live frequency spectrum with raw linear y-axis (10000 buffer, 100 ms refresh)...")

# ==========================================
# 3. PRE-COMPUTE FREQUENCY AXIS
# ==========================================
n_fft = sdr.rx_buffer_size
fft_freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1/sample_rate))
absolute_freqs = (sdr.rx_lo + fft_freqs) / 1e9  # Scale to GHz

# ==========================================
# 4. LIVE PLOT SETUP
# ==========================================
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 5))

# Plot line for raw linear FFT magnitude
line, = ax.plot(absolute_freqs, np.zeros(n_fft), color='cyan', linewidth=1.2)

ax.set_title("Live PlutoSDR Frequency Spectrum (Raw Magnitude | 10,000 Buffer)")
ax.set_xlabel("Frequency (GHz)")
ax.set_ylabel("Raw Linear Magnitude")
ax.set_ylim(0, 3000)  # Dynamic scale starts at 0 up to expected peak height
ax.grid(True, linestyle='--', alpha=0.4)
ax.axvline(x=1.01, color='red', linestyle=':', label='TX Carrier (1.01 GHz)')
ax.legend(loc="upper right")
fig.tight_layout()

# ==========================================
# 5. ANIMATION UPDATE FUNCTION
# ==========================================
def update(frame):
    # Fetch new buffer of complex raw samples (10000 points)
    rx_samples = sdr.rx()
    
    # Compute FFT and take raw magnitude (NO log10 / dB conversion)
    fft_data = np.fft.fftshift(np.fft.fft(rx_samples) / n_fft)
    raw_magnitude = np.abs(fft_data)
    
    # Auto-scale Y-axis if peak exceeds current display threshold
    max_val = np.max(raw_magnitude)
    if max_val > ax.get_ylim()[1] * 0.9:
        ax.set_ylim(0, max_val * 1.25)

    # Update line data
    line.set_ydata(raw_magnitude)
    return line,

# Refresh interval set to 100ms (0.1 seconds)
ani = FuncAnimation(fig, update, interval=100, blit=False)

try:
    plt.show()
finally:
    # Cleanup buffer on window close
    print("Stopping TX...")
    sdr.tx_destroy_buffer()
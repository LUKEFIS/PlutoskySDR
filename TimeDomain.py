import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import adi

# ==========================================
# 1. PLUTOSDR CONFIGURATION
# ==========================================
sdr = adi.Pluto("ip:192.168.2.1")

# Radio Settings
sample_rate = int(20e6)         # 20 MHz sample rate
sdr.sample_rate = sample_rate

# --- RX Configuration ---
sdr.rx_lo = int(1.0e9)          # RX tuned to 1.0 GHz center
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = 30  # 30 dB manual gain
sdr.rx_buffer_size = 10000      # Buffer size set to 10000 samples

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
print("-> Streaming live raw time-domain samples (10000 buffer size, 100 ms refresh)...")

# ==========================================
# 3. PRE-COMPUTE TIME AXIS & PLOT SETUP
# ==========================================
time_axis = np.arange(10000)

plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 5))

# Plot lines for Real (I) and Imaginary (Q) time-domain samples
line_i, = ax.plot(time_axis, np.zeros(10000), color='cyan', linewidth=1.0, label='In-phase (I)')
line_q, = ax.plot(time_axis, np.zeros(10000), color='orange', linewidth=1.0, label='Quadrature (Q)')

ax.set_title("Live PlutoSDR Raw Time-Domain Samples (10,000 Buffer)")
ax.set_xlabel("Sample Index (0 to 9999)")
ax.set_ylabel("Raw Sample Value (12-bit ADC / 16-bit word)")
ax.set_ylim(-2048, 2048)  # Full range of the AD9363 12-bit ADC
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc="upper right")
fig.tight_layout()

# ==========================================
# 4. ANIMATION UPDATE FUNCTION
# ==========================================
def update(frame):
    # Fetch new buffer of complex raw time-domain samples
    rx_samples = sdr.rx()
    
    # Extract In-phase (I) and Quadrature (Q) components
    i_samples = np.real(rx_samples)
    q_samples = np.imag(rx_samples)
    
    # Update line data directly
    line_i.set_ydata(i_samples)
    line_q.set_ydata(q_samples)
    
    return line_i, line_q

# Refresh interval set to 100ms (0.1 seconds)
ani = FuncAnimation(fig, update, interval=100, blit=True)

try:
    plt.show()
finally:
    # Cleanup buffer on window close
    print("Stopping TX...")
    sdr.tx_destroy_buffer()
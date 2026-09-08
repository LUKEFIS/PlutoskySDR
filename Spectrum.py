import time
import matplotlib
matplotlib.use('TkAgg')  #
import numpy as np
import matplotlib.pyplot as plt
import adi

TX = False
IP3 = False

# 1. Connect to PlutoSDR
sdr = adi.ad9361(uri="ip:192.168.1.10")
plt.style.use('ggplot')

# 2. Configure RF parameters
sample_rate = 10e6      # 20 MHz sample rate
center_freq = 0.315e9       # 1.0 GHz LO frequency
rx_gain = 0         # Manual RX gain in dB

sdr.sample_rate = int(sample_rate)
sdr.rx_lo = int(center_freq)
sdr.rx_mode = "manual"
sdr.rx_hardwaregain_chan0 = rx_gain
sdr.rx_buffer_size = 2**14


if TX:
    sdr.tx_destroy_buffer()
    sdr.tx_enabled_channels = [0]
    sdr.tx_lo = int(4e9)          # TX tuned to 1.01 GHz (+10 MHz offset)
    sdr.tx_hardwaregain_chan0 = 0  # -15 dB TX gain
    sdr.tx_cyclic_buffer = True 
    num_tx_samples = 2**12
    tx_signal = (np.ones(num_tx_samples) + 1j * np.ones(num_tx_samples)) * (2**14 - 1)
    sdr.tx(tx_signal)  

if IP3:
    N = 65536  # Match sdr.rx_buffer_size
    F1 = int(2e6)
    F2 = int(3e6)
    sdr.tx_destroy_buffer()
    sdr.tx_enabled_channels = [0, 1]
    sdr.tx_rf_bandwidth = int(sdr.sample_rate)
    sdr.tx_lo = int(2e9)
    sdr.tx_cyclic_buffer = True
    sdr.tx_hardwaregain_chan0 = -10
    sdr.tx_hardwaregain_chan1 = -10
    sdr.tx_buffer_size = N
    
    fs = int(sdr.sample_rate)
    ts = 1 / float(fs)
    t = np.arange(0, N * ts, ts)

    tx_signal_0 = np.exp(2j * np.pi * F1 * t) * (2**14)
    tx_signal_1 = np.exp(2j * np.pi * F2 * t) * (2**14)
    sdr.tx([tx_signal_0, tx_signal_1])

# 3. Setup Interactive Plotting
# 3. Setup Interactive Plotting
# 3. Setup Interactive Plotting
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))

# Compute frequency axis (in MHz)
fft_size = sdr.rx_buffer_size
freq_axis_mhz = (
    np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate)) + center_freq
) / 1e6
window = np.hanning(fft_size)

# Create line object for dBFS
(line,) = ax.plot(
    freq_axis_mhz, np.zeros(fft_size), color="#007acc", linewidth=1
)

ax.set_title(
    f"PlutoSDR Spectrum | Center: {center_freq/1e9:.2f} GHz | BW:"
    f" {sample_rate/1e6:.0f} MHz"
)
ax.set_xlabel("Frequency (MHz)")
ax.set_ylabel("dBFS")
ax.set_xlim(freq_axis_mhz[0], freq_axis_mhz[-1])
ax.set_ylim(-100, 10)
ax.grid(True, alpha=0.5)

print("Starting live spectrum loop (Press Ctrl+C in terminal to stop)...")

loop_count = 0
scale_interval = 20
magnitude_average = []
num_averages = 15  # Number of FFT frames to average per visual update

try:
  while True:
    # Accumulate FFT power frames for averaging
    accumulated_dbfs = np.zeros(fft_size)
    
    for _ in range(num_averages):
      samples = sdr.rx()
      rx_data = (
          samples[0]
          if isinstance(samples, (list, tuple))
          else (samples[0] if samples.ndim > 1 else samples)
      )
      
      current_fft_size = len(rx_data)
      if current_fft_size != fft_size:
        fft_size = current_fft_size
        freq_axis_mhz = (
            np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate))
            + center_freq
        ) / 1e6
        window = np.hanning(fft_size)
        ax.set_xlim(freq_axis_mhz[0], freq_axis_mhz[-1])
        line.set_xdata(freq_axis_mhz)
        accumulated_dbfs = np.zeros(fft_size)

      # Compute FFT with window normalization
      windowed_samples = rx_data * window
      fft_data = np.fft.fftshift(np.fft.fft(windowed_samples))

      # Scale magnitude by window and convert to dBFS (12-bit ADC)
      s_mag = np.abs(fft_data) / (np.sum(window) / 2)
      s_dbfs = 20 * np.log10(s_mag / (2**12) + 1e-12)
      
      accumulated_dbfs += s_dbfs

    # Average the accumulated frames
    averaged_dbfs = accumulated_dbfs / num_averages

    magnitude_average.append(np.max(averaged_dbfs))

    # Update plot data line safely
    line.set_xdata(freq_axis_mhz)
    line.set_ydata(averaged_dbfs)

    # Conditionally update the y-axis limits to save overhead
    if loop_count % scale_interval == 0:
      avg_peak = np.average(magnitude_average)
      ax.set_ylim(max(avg_peak - 120, -120), 10)
      magnitude_average = []

    # Redraw figure canvas
    fig.canvas.draw_idle()
    fig.canvas.flush_events()

    loop_count += 1

except KeyboardInterrupt:
  print("\nStopping spectrum viewer...")
finally:
  del sdr
  plt.close("all")
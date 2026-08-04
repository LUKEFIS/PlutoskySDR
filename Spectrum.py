import time
import numpy as np
import matplotlib.pyplot as plt
import adi

# 1. Connect to PlutoSDR
sdr = adi.Pluto(uri="ip:192.168.2.1")

# 2. Configure RF parameters
sample_rate = 20e6      # 20 MHz sample rate
center_freq = 1e9       # 1.0 GHz LO frequency
rx_gain = 30            # Manual RX gain in dB

sdr.sample_rate = int(sample_rate)
sdr.rx_lo = int(center_freq)
sdr.rx_hardwaregain_chan0 = rx_gain
sdr.rx_buffer_size = 10000

# 3. Setup Interactive Plotting
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))

# Compute frequency axis (in MHz)
fft_size = sdr.rx_buffer_size
freq_axis_mhz = (np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate)) + center_freq) / 1e6
window = np.hanning(fft_size)

# Create line object for raw ADC amplitude
(line,) = ax.plot(freq_axis_mhz, np.zeros(fft_size), color='#007acc', linewidth=1)

ax.set_title(f"PlutoSDR Spectrum | Center: {center_freq/1e9:.2f} GHz | BW: {sample_rate/1e6:.0f} MHz")
ax.set_xlabel("Frequency (MHz)")
ax.set_ylabel("Linear ADC Magnitude (Count)")
ax.set_xlim(freq_axis_mhz[0], freq_axis_mhz[-1])
ax.grid(True, alpha=0.3)

print("Starting live spectrum loop (Press Ctrl+C in terminal to stop)...")

try:
    while True:
        # Capture raw IQ Data
        samples = sdr.rx()

        # Compute FFT
        windowed_samples = samples * window
        fft_data = np.fft.fftshift(np.fft.fft(windowed_samples))
        
        # Raw linear magnitude scale
        adc_magnitude = np.abs(fft_data) / fft_size

        # Update plot and adjust vertical scale dynamically above 0
        line.set_ydata(adc_magnitude)
        ax.set_ylim(0, max(np.max(adc_magnitude) * 1.15, 1.0))

        # Redraw figure canvas
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

        # Pause 5 seconds between captures
        plt.pause(0.1)

except KeyboardInterrupt:
    print("\nStopping spectrum viewer...")
finally:
    del sdr
    plt.close('all')
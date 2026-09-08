import time
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import adi
from datetime import datetime

# 1. Connect to PlutoSDR
sdr = adi.ad9361(uri="ip:192.168.1.10")
plt.style.use('ggplot')

# 2. Configure RF parameters for maximum weak-signal sensitivity
sample_rate = 4e6       # 4 MHz sample rate
center_freq = 0.315e9   # 315 MHz target frequency
rx_gain = 50            # Increased manual RX gain (up from 35) to pull in weaker distant signals

sdr.sample_rate = int(sample_rate)
sdr.rx_lo = int(center_freq)
sdr.rx_mode = "manual"
sdr.rx_hardwaregain_chan0 = rx_gain
sdr.rx_buffer_size = 2**18

# 3. Setup Interactive Plotting & Trigger State
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))

fft_size = sdr.rx_buffer_size
freq_axis_mhz = (
    np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate)) + center_freq
) / 1e6
window = np.hanning(fft_size)

(line,) = ax.plot(freq_axis_mhz, np.zeros(fft_size), color="#007acc", linewidth=1)
ax.set_title(f"315 MHz High-Sensitivity Trigger Monitor | Center: {center_freq/1e6:.1f} MHz")
ax.set_xlabel("Frequency (MHz)")
ax.set_ylabel("dBFS")
ax.set_xlim(freq_axis_mhz[0], freq_axis_mhz[-1])
ax.set_ylim(-100, 10)
ax.grid(True, alpha=0.5)

print("Monitoring 315 MHz with high sensitivity... (Press Ctrl+C to stop)")

power_history = []
trigger_threshold_db = 4.5  # Lowered from 10.0 dB to catch much fainter transmissions
cooldown = 0

try:
    while True:
        samples = sdr.rx()
        rx_data = samples[0] if isinstance(samples, (list, tuple)) else samples

        # Compute FFT and power spectrum
        windowed_samples = rx_data * window
        fft_data = np.fft.fftshift(np.fft.fft(windowed_samples))
        s_mag = np.abs(fft_data) / (np.sum(window) / 2)
        s_dbfs = 20 * np.log10(s_mag / (2**12) + 1e-12)

        current_max_power = np.max(s_dbfs)

        # Build rolling average of background noise floor
        if len(power_history) < 50:
            power_history.append(current_max_power)
        else:
            avg_background = np.mean(power_history)
            
            # Check if current buffer peak exceeds the stricter, more sensitive threshold
            if current_max_power > (avg_background + trigger_threshold_db) and cooldown == 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"key_fob_{timestamp}.txt"
                
                print(f"\n[+] Triggered! Peak power {current_max_power:.1f} dBFS exceeds background ({avg_background:.1f} dBFS).")
                print(f"    Saving raw buffer to {filename}...")
                
                # Write raw complex IQ samples to text file
                np.savetxt(filename, rx_data, delimiter=",", header="Real,Imag")
                cooldown = 40  # Prevent multiple triggers on the same transmission burst
            else:
                # Update background baseline strictly only when no signal is present
                if current_max_power < avg_background + 1.5:
                    power_history.pop(0)
                    power_history.append(current_max_power)

        if cooldown > 0:
            cooldown -= 1

        # Update live spectrum plot
        line.set_ydata(s_dbfs)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

except KeyboardInterrupt:
    print("\nStopping capture script...")
finally:
    del sdr
    plt.close("all")
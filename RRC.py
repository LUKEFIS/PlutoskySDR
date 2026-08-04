import numpy as np
import matplotlib.pyplot as plt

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
    return t, taps / np.sqrt(np.sum(taps**2))

# Parameters
sps = 4
num_symbols = 6
alpha = 0.35

# Generate taps using your function
t, taps = get_rrc_taps(sps, num_symbols, alpha)

# Frequency response via FFT
fft_size = 1024
H = np.fft.fftshift(np.fft.fft(taps, fft_size))
freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1/sps)) # Normalized frequency

# Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

# 1. Discrete Filter Taps (Time Domain)
ax1.stem(t, taps, basefmt="k-")
ax1.plot(t, taps, 'r--', alpha=0.4)
ax1.set_title(f"RRC Filter Taps (SPS={sps}, num_symbols={num_symbols}, alpha={alpha}) — {len(taps)} Taps")
ax1.set_xlabel("Time t (Symbol Periods T)")
ax1.set_ylabel("Tap Weight")
ax1.grid(True)

# 2. Magnitude Response (Frequency Domain)
ax2.plot(freqs, 20 * np.log10(np.abs(H) / np.max(np.abs(H)) + 1e-12), 'b')
ax2.set_title("Frequency Response |H(f)|")
ax2.set_xlabel("Normalized Frequency (f / F_symbol)")
ax2.set_ylabel("Magnitude (dB)")
ax2.set_ylim(-50, 5)
ax2.set_xlim(-sps/2, sps/2)
ax2.grid(True)

plt.tight_layout()
plt.tight_layout()
plt.savefig("test2.png", dpi=150)
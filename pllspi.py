#!/usr/bin/env python3
"""
LMX2595 SPI connectivity test for Orange Pi 5 Plus (spidev4.0)

This board has NO SDO/MISO broken out, so we can't do register readback.
This script instead:
  1. Confirms the SPI device opens and basic transactions don't throw errors
  2. Sends a real, safe LMX2595 register write (a no-op-ish read of R0 config
     with known bit pattern) and prints exactly what was sent, byte by byte
  3. Toggles CSB-adjacent register writes so you can watch on a scope/logic
     analyzer if you have one, with clear before/after prints
  4. Prints practical troubleshooting hints if something looks wrong

LMX2595 SPI protocol basics (from TI datasheet):
  - 24-bit words: 1 R/W bit + 7-bit address + 16-bit data
  - R/W bit must be 0 for writes (bit 23 = 0)
  - MSB first
  - SPI Mode 0 (CPOL=0, CPHA=0)
  - CSB must be held low for the full 24 bits, then brought high to latch
  - spidev handles CSB automatically as long as you use the hardware CS pin
"""

import sys
import time

try:
    import spidev
except ImportError:
    print("ERROR: spidev module not found.")
    print("Install it with: pip install spidev --break-system-packages")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Config - adjust if you used a different bus/device number
# ---------------------------------------------------------------------------
SPI_BUS = 4
SPI_DEVICE = 0
SPI_SPEED_HZ = 1_000_000   # Start slow (1 MHz) - LMX2595 supports much faster,
                            # but slower is safer for first-time wiring checks
SPI_MODE = 0                # LMX2595 requires Mode 0 (CPOL=0, CPHA=0)


def build_write_word(address, data16):
    """
    Build a 24-bit LMX2595 write word as 3 bytes.
    Format: [R/W=0][7-bit addr] [16-bit data, MSB first]
    """
    if not (0 <= address <= 0x7F):
        raise ValueError("Address must fit in 7 bits (0-127)")
    if not (0 <= data16 <= 0xFFFF):
        raise ValueError("Data must fit in 16 bits (0-65535)")

    byte0 = (0 << 7) | (address & 0x7F)      # R/W bit (0=write) + address
    byte1 = (data16 >> 8) & 0xFF              # data high byte
    byte2 = data16 & 0xFF                     # data low byte
    return [byte0, byte1, byte2]


def print_word(label, word_bytes):
    hex_str = " ".join(f"0x{b:02X}" for b in word_bytes)
    bin_str = " ".join(f"{b:08b}" for b in word_bytes)
    print(f"  {label}")
    print(f"    hex: {hex_str}")
    print(f"    bin: {bin_str}")


def main():
    print("=" * 60)
    print("LMX2595 SPI Connectivity Test")
    print("=" * 60)
    print(f"Opening /dev/spidev{SPI_BUS}.{SPI_DEVICE} ...")

    spi = spidev.SpiDev()
    try:
        spi.open(SPI_BUS, SPI_DEVICE)
    except FileNotFoundError:
        print(f"ERROR: /dev/spidev{SPI_BUS}.{SPI_DEVICE} not found.")
        print("Check that the overlay is loaded: ls /dev/spi*")
        sys.exit(1)
    except PermissionError:
        print(f"ERROR: Permission denied opening /dev/spidev{SPI_BUS}.{SPI_DEVICE}.")
        print("Try running with sudo, or add your user to the right group.")
        sys.exit(1)

    spi.max_speed_hz = SPI_SPEED_HZ
    spi.mode = SPI_MODE

    print(f"  -> opened OK")
    print(f"  -> speed: {spi.max_speed_hz} Hz")
    print(f"  -> mode:  {spi.mode}")
    print()

    # -------------------------------------------------------------------
    # Test 1: Harmless all-zero write (register 0, data 0x0000)
    # This should never brick or misconfigure the chip - just confirms
    # the transfer completes without a Python/kernel-level SPI error.
    # -------------------------------------------------------------------
    print("-" * 60)
    print("Test 1: Basic transfer (dummy write, addr=0x00 data=0x0000)")
    print("-" * 60)
    word = build_write_word(0x00, 0x0000)
    print_word("Sending:", word)
    try:
        resp = spi.xfer2(list(word))  # xfer2 sends and returns whatever comes back on MISO
        print_word("Received (meaningless - no MISO wired):", resp)
        print("  -> Transfer completed without error.")
    except Exception as e:
        print(f"  -> TRANSFER FAILED: {e}")
        spi.close()
        sys.exit(1)
    print()

    # -------------------------------------------------------------------
    # Test 2: A real, documented LMX2595 register write.
    # R0 typically holds RESET/MUXOUT/FCAL config bits. We'll write a
    # known-safe pattern: just set MUXOUT_SEL bit if present in your
    # register map, or otherwise a value from the datasheet default.
    # NOTE: replace this with real values from TICS Pro once you have them.
    # -------------------------------------------------------------------
    print("-" * 60)
    print("Test 2: Example register write (placeholder values)")
    print("-" * 60)
    print("  NOTE: These are placeholder register values for wiring")
    print("  verification only. Replace with real values exported from")
    print("  TI's TICS Pro software once you have a target frequency.")
    print()
    test_reg_addr = 0x00
    test_reg_data = 0x2412  # placeholder - not a verified frequency setting
    word2 = build_write_word(test_reg_addr, test_reg_data)
    print_word(f"Sending (addr=0x{test_reg_addr:02X}):", word2)
    try:
        resp2 = spi.xfer2(list(word2))
        print_word("Received (ignore - no MISO):", resp2)
        print("  -> Transfer completed without error.")
    except Exception as e:
        print(f"  -> TRANSFER FAILED: {e}")
        spi.close()
        sys.exit(1)
    print()

    # -------------------------------------------------------------------
    # Test 3: Rapid-fire writes to make CSB/CLK activity easy to spot
    # on a multimeter (avg voltage shift) or scope/logic analyzer.
    # -------------------------------------------------------------------
    print("-" * 60)
    print("Test 3: Sending 10 rapid writes (for scope/logic analyzer check)")
    print("-" * 60)
    print("  If you have a scope or logic analyzer on SCLK/SDI/CSB, watch")
    print("  now - you should see 10 bursts of clock/data activity.")
    for i in range(10):
        w = build_write_word(0x00, i)
        spi.xfer2(list(w))
        time.sleep(0.1)
    print("  -> Done. 10 writes sent at 100ms intervals.")
    print()

    spi.close()

    # -------------------------------------------------------------------
    # Summary / next steps
    # -------------------------------------------------------------------
    print("=" * 60)
    print("Test complete.")
    print("=" * 60)
    print()
    print("What this test DID confirm:")
    print("  - /dev/spidev4.0 opens and accepts transfers without error")
    print("  - Your wiring didn't cause a kernel/driver-level SPI failure")
    print()
    print("What this test did NOT confirm (no MISO on your board):")
    print("  - Whether the LMX2595 actually received/latched the data")
    print("  - Whether the chip is powered and enabled correctly")
    print()
    print("To verify actual chip response, check ONE of the following:")
    print("  1. MUXout pin (if wired to a GPIO) - configure it as lock")
    print("     detect and watch for a HIGH once real PLL registers are")
    print("     written with a valid reference clock connected.")
    print("  2. RF output on a spectrum analyzer or PlutoSDR RX, once")
    print("     real frequency registers are loaded.")
    print("  3. Logic analyzer on SCLK/SDI/CSB directly, to confirm the")
    print("     electrical waveform matches SPI Mode 0 timing.")
    print()
    print("If Test 1-3 above all failed with the same error, check:")
    print("  - CSB wired to physical pin 24 (SPI4 CS0)?")
    print("  - SCLK wired to physical pin 23?")
    print("  - SDI wired to physical pin 19?")
    print("  - Common GND between Orange Pi and LMX2595 +5V supply?")
    print("  - LMX2595 board actually powered (+5V present, CE tied high)?")


if __name__ == "__main__":
    main()
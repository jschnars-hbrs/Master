import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Parameters
fs = 1000  # Sampling frequency
T = 2      # Duration in seconds
t = np.linspace(0, T, int(fs * T), endpoint=False)
f0 = 5     # Fundamental frequency (Hz)

# Generate square wave and normalize to [0, 1] for intensity representation
square_wave = signal.square(2 * np.pi * f0 * t)
square_wave = (square_wave + 1) / 2  # Convert from [-1, 1] to [0, 1]

# Apply Hamming window to reduce spectral leakage
hamming_window = np.hamming(len(square_wave))
square_wave_windowed = square_wave * hamming_window

# Compute FFT of windowed square wave
fft_original = np.fft.fft(square_wave_windowed)
fft_freq = np.fft.fftfreq(len(t), 1/fs)

# Only use positive frequencies
pos_mask = fft_freq >= 0
freq_pos = fft_freq[pos_mask]
fft_pos = fft_original[pos_mask]

# Define different cutoff frequencies (None means no filtering - original signal)
cutoffs = [None, 50, 20, 8]
filtered_signals = []
fft_filtered_list = []

# Apply low-pass filters with different cutoffs
for cutoff in cutoffs:
    if cutoff is None:
        # No filtering - use original square wave
        filtered = square_wave.copy()
    else:
        order = 10  # Filter order (using SOS for stability)
        nyq = fs / 2
        normal_cutoff = cutoff / nyq
        # Use second-order sections (SOS) for numerical stability
        sos = signal.butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        filtered = signal.sosfiltfilt(sos, square_wave)
        
        # Normalize to [0, 1] range (map min to 0, max to 1)
        filtered = (filtered - filtered.min()) / (filtered.max() - filtered.min())
    
    filtered_signals.append(filtered)
    
    # Apply Hamming window before FFT
    filtered_windowed = filtered * hamming_window
    
    # Compute FFT of filtered signal
    fft_filtered = np.fft.fft(filtered_windowed)
    fft_filtered_list.append(fft_filtered[pos_mask])

# Set font sizes for better readability
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'lines.linewidth': 2.5
})

# Create figure with subplots (4 rows x 3 columns)
fig = plt.figure(figsize=(18, 12))

# For the gradient column, create a 2D pattern
x_2d = np.linspace(0, 1, 400)
y_2d = np.linspace(0, 1, 300)
X, Y = np.meshgrid(x_2d, y_2d)

for i, (cutoff, filtered) in enumerate(zip(cutoffs, filtered_signals)):
    # Column 1: 2D pattern visualization (defocused fringes)
    ax1 = plt.subplot(4, 3, i*3 + 1)
    
    # Create 2D fringe pattern by repeating the 1D signal
    # Interpolate the filtered signal to match the 2D grid
    t_interp = np.linspace(0, 1, 400)
    filtered_interp = np.interp(t_interp, t[:int(fs)], filtered[:int(fs)])
    
    # Create vertical fringes
    pattern_2d = np.tile(filtered_interp, (300, 1))
    
    im = ax1.imshow(pattern_2d, cmap='gray', aspect='auto', vmin=0, vmax=1, extent=[0, 1, 0, 1])
    
    if cutoff is None:
        title1 = 'Binary Fringe Pattern\n(Sharp Focus)'
    else:
        title1 = f'Defocused Pattern\n(Cutoff: {cutoff} cycles/m)'
    
    ax1.set_xlabel('X Position', fontweight='bold')
    ax1.set_ylabel('Y Position', fontweight='bold')
    ax1.set_title(title1, fontweight='bold')
    
    # Column 2: Spatial domain plots
    ax2 = plt.subplot(4, 3, i*3 + 2)
    ax2.plot(t, square_wave, 'b-', alpha=0.4, linewidth=2, label='Original')
    if cutoff is None:
        ax2.plot(t, filtered, 'r-', linewidth=3, label='Original (no filter)')
        title2 = 'Spatial Domain\nOriginal Square Wave'
    else:
        ax2.plot(t, filtered, 'r-', linewidth=3, label=f'Filtered ({cutoff} c/m)')
        title2 = f'Spatial Domain\nCutoff: {cutoff} cycles/m'
    ax2.set_xlabel('Position (normalized)', fontweight='bold')
    ax2.set_ylabel('Intensity (normalized)', fontweight='bold')
    ax2.set_title(title2, fontweight='bold')
    ax2.grid(True, alpha=0.3, linewidth=1.5)
    ax2.legend(loc='best')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.1, 1.1)
    
    # Column 3: Frequency domain plots
    ax3 = plt.subplot(4, 3, i*3 + 3)
    fft_filtered_current = fft_filtered_list[i]
    
    # Downsample frequency points for cleaner visualization
    step = 5
    freq_range = freq_pos[::step]
    fft_orig_range = np.abs(fft_pos[::step])
    fft_filt_range = np.abs(fft_filtered_current[::step])
    
    # Only plot up to 150 Hz
    mask = freq_range <= 150
    freq_range = freq_range[mask]
    fft_orig_range = fft_orig_range[mask]
    fft_filt_range = fft_filt_range[mask]
    
    # Plot original spectrum
    markerline, stemlines, baseline = ax3.stem(freq_range, fft_orig_range, 
                                               linefmt='b-', markerfmt='bo', 
                                               basefmt='b-', label='Original')
    markerline.set_alpha(0.4)
    stemlines.set_alpha(0.4)
    markerline.set_markersize(6)
    stemlines.set_linewidth(2)
    
    # Plot filtered spectrum
    ml, sl, bl = ax3.stem(freq_range, fft_filt_range, linefmt='r-', markerfmt='ro', 
            basefmt='r-', label='Filtered' if cutoff else 'Original')
    ml.set_markersize(6)
    sl.set_linewidth(2)
    
    # Show cutoff frequency
    if cutoff is not None:
        ax3.axvline(x=cutoff, color='g', linestyle='--', linewidth=3, label=f'Cutoff: {cutoff} c/m')
        title3 = f'Spatial Frequency Domain\nCutoff: {cutoff} cycles/m'
    else:
        title3 = 'Spatial Frequency Domain\nsinc(f) envelope'
    
    ax3.set_xlabel('Spatial Frequency (cycles/m)', fontweight='bold')
    ax3.set_ylabel('Magnitude', fontweight='bold')
    ax3.set_title(title3, fontweight='bold')
    ax3.grid(True, alpha=0.3, linewidth=1.5)
    ax3.legend(loc='best')
    ax3.set_xlim(0, 150)

plt.tight_layout()
plt.savefig('defocusingBinaryPattern.png', dpi=300, bbox_inches='tight')
#plt.show()

# Print explanation
print("\nExplanation:")
print("\nExplanation:")
print("=" * 60)
print("Fringe Projection in Structured Light:")
print("Intensity values must be in range [0, 1] (0=dark, 1=bright)")
print("\nA Hamming window is applied before FFT to reduce spectral leakage.")
print("\nA square wave contains the fundamental frequency and all odd harmonics.")
print(f"For a {f0} cycles/m square wave: {f0}, {3*f0}, {5*f0}, {7*f0} cycles/m, etc.")
print("The spatial frequency spectrum follows a sinc(f) envelope.")
print("\nAs we lower the cutoff frequency:")
print(f"• Original: Complete square wave - sharp binary fringes")
print(f"• {cutoffs[1]} cycles/m: Higher harmonics removed - slightly blurred edges")
print(f"• {cutoffs[2]} cycles/m: Only first few harmonics - smoother transitions")
print(f"• {cutoffs[3]} cycles/m: Only fundamental {f0} cycles/m - pure sinusoidal fringes!")
print("\nThe leftmost column shows how defocus affects projected binary patterns,")
print("transforming them into smooth sinusoidal fringes suitable for phase measurement.")
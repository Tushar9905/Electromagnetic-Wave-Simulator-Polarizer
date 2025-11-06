# animate_1d.py
# This script is based on the code you provided.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

print("Starting 1D video generation script...")

# --- 1. Define Constants ---
c = 299792458  # Speed of light in vacuum (m/s)
eta_0 = 376.73  # Intrinsic impedance of free space (Ohms)
EPS_0 = 8.854e-12
MU_0 = 4e-7 * np.pi

# --- 2. Define Wave Parameters (From your script) ---
f = 1e9       # Frequency (1 GHz)
E_0x = 1.0    # Amplitude of Ex (V/m)
E_0y = 0.5    # Amplitue of Ey (V/m)
phi_x = 0.0   # Phase of Ex (radians)
phi_y = np.pi/2 # Phase of Ey (radians)
z_boundary = 1.5  # Location of the dielectric boundary (m)
eps_r2 = 4.0    # Relative permittivity of Region 2
mu_r2 = 1.0     # Relative permeability of Region 2 (non-magnetic)

# --- 3. Define Simulation Grid ---
z_max = 3.0       # Max distance to plot (e.g., 3 meters)
num_points = 200  # Number of points to plot along z
T = 1 / f # Period

# --- 4. Create Arrays ---
z = np.linspace(0, z_max, num_points) # z-axis array
mask1 = (z <= z_boundary)
mask2 = (z > z_boundary)

# --- 5. Calculate Derived Parameters ---
omega = 2 * np.pi * f
eta1 = eta_0
k1 = omega * np.sqrt(EPS_0 * MU_0)
eta2 = eta_0 * np.sqrt(mu_r2 / eps_r2)
k2 = omega / (c / np.sqrt(eps_r2 * mu_r2))
Gamma = (eta2 - eta1) / (eta2 + eta1)
Tau = (2 * eta2) / (eta2 + eta1)

print(f"Reflection (Gamma) = {Gamma:.3f}")
print(f"Transmission (Tau) = {Tau:.3f}")

# --- 9. Animate with Reflection, Refraction, and Power ---

# --- MODIFICATION: Set figsize and high DPI for sharpness ---
fig, ax = plt.subplots(figsize=(10, 6), dpi=120) # 1200x720 pixels
fig.suptitle('EM Wave Reflection and Power Transmission', fontsize=16)

# --- Axis 1 (Left): E and H fields ---
ax.set_xlim(0, z_max)
ax.set_ylim(-1.5 * max(E_0x, E_0y), 1.5 * max(E_0x, E_0y))
ax.set_xlabel('Propagation Distance (z) in meters')
ax.set_ylabel('Amplitude (V/m)', color='blue')
ax.tick_params(axis='y', labelcolor='blue')
ax.grid(True)
ax.axvline(x=z_boundary, color='k', linestyle='--', label=f'Boundary (z={z_boundary}m)')

line_Ex, = ax.plot([], [], 'r-', label='Ex (Total)')
line_Ey, = ax.plot([], [], 'b-', label='Ey (Total)')
line_Hx, = ax.plot([], [], 'g--', label=r'Hx (Total) * $\eta_0$')
line_Hy, = ax.plot([], [], 'm--', label=r'Hy (Total) * $\eta_0$')
ax.legend(loc='upper left')

# --- Axis 2 (Right): Poynting Vector ---
ax2 = ax.twinx()
S_max = (E_0x**2 + E_0y**2) / eta1
ax2.set_ylim(-S_max * 0.2, S_max * 1.5) 
ax2.set_ylabel('Power Density $S_z$ (W/m$^2$)', color='black')
ax2.tick_params(axis='y', labelcolor='black')

# --- MODIFICATION: Set color to a visible grey ---
line_S, = ax2.plot([], [], color='#606060', linestyle='-', linewidth=2.0, label=r'$S_z$ (Total Power)', alpha=0.8)
ax2.legend(loc='upper right')

# --- Animation Function (From your script) ---
def update(frame):
    t = (frame / 50) * T 
    
    Ex_i = E_0x * np.cos(omega * t - k1 * z + phi_x)
    Ey_i = E_0y * np.cos(omega * t - k1 * z + phi_y)
    Hx_i = -(Ey_i / eta1)
    Hy_i = (Ex_i / eta1)
    
    phi_x_r = phi_x - 2 * k1 * z_boundary
    phi_y_r = phi_y - 2 * k1 * z_boundary
    Ex_r = Gamma * E_0x * np.cos(omega * t + k1 * z + phi_x_r)
    Ey_r = Gamma * E_0y * np.cos(omega * t + k1 * z + phi_y_r)
    Hx_r = (Ey_r / eta1)
    Hy_r = -(Ex_r / eta1)
    
    phi_x_t = phi_x + (k2 - k1) * z_boundary
    phi_y_t = phi_y + (k2 - k1) * z_boundary
    Ex_t = Tau * E_0x * np.cos(omega * t - k2 * z + phi_x_t)
    Ey_t = Tau * E_0y * np.cos(omega * t - k2 * z + phi_y_t)
    Hx_t = -(Ey_t / eta2)
    Hy_t = (Ex_t / eta2)

    Ex_total = np.zeros(num_points)
    Ey_total = np.zeros(num_points)
    Hx_total = np.zeros(num_points)
    Hy_total = np.zeros(num_points)
    
    Ex_total[mask1] = Ex_i[mask1] + Ex_r[mask1]
    Ey_total[mask1] = Ey_i[mask1] + Ey_r[mask1]
    Hx_total[mask1] = Hx_i[mask1] + Hx_r[mask1]
    Hy_total[mask1] = Hy_i[mask1] + Hy_r[mask1]
    
    Ex_total[mask2] = Ex_t[mask2]
    Ey_total[mask2] = Ey_t[mask2]
    Hx_total[mask2] = Hx_t[mask2]
    Hy_total[mask2] = Hy_t[mask2]
    
    Sz_total = Ex_total * Hy_total - Ey_total * Hx_total

    line_Ex.set_data(z, Ex_total)
    line_Ey.set_data(z, Ey_total)
    line_Hx.set_data(z, Hx_total * eta_0)
    line_Hy.set_data(z, Hy_total * eta_0)
    line_S.set_data(z, Sz_total)
    
    ax.set_title(f'Time = {t*1e9:.2f} ns')
    return line_Ex, line_Ey, line_Hx, line_Hy, line_S

# --- MODIFICATION: Save to HTML5 video (replaces plt.show()) ---
print("Creating animation frames... (this may take a moment)")
ani = FuncAnimation(fig, update, frames=200, blit=True, interval=30, repeat=True)

# Define a new filename
output_filename = "1D_EM_Wave_Animation_Video.html"

try:
    html_video = ani.to_html5_video(embed_limit=50e6) 
    html_video = html_video.replace('<video', '<video autoplay loop muted playsinline')
    html_video = html_video.replace('controls', '') 

    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(html_video)
        
    print(f"Successfully generated '{output_filename}' as an HTML5 video.")

except Exception as e:
    print(f"\n--- ANIMATION FAILED ---")
    print(f"Error: {e}")
    print("\nThis almost always means FFmpeg (the program) is not installed.")
    print("The 'pip install ffmpeg-python' package is NOT enough.")
    print("You must install the FFmpeg command-line tool from: https://ffmpeg.org/download.html")

plt.close(fig)
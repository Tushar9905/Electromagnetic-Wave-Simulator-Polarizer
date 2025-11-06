import numpy as np
import plotly.graph_objects as go
import time
import webbrowser

print("Starting 3D animation script...")

# --- Parameters ---
f = 1.0           # Frequency in GHz
eps_r = 4.0       # Relative Permittivity
prop_dir = '+z'   # Propagation Direction
pol = 'Circular (RHC)' # Polarization

# Animation settings
N_frames = 50           # Number of frames in the animation
duration_per_frame = 50 # Time (ms) between frames

# --- Constants ---
C = 299792458.0
ETA_0 = 376.73

# --- Calculations ---
omega = f * 1e9 * 2 * np.pi
T = 1.0 / (f * 1e9)

eps = eps_r * 8.854e-12
mu = 1.0 * 4e-7 * np.pi
eta = np.sqrt(mu / eps)
k = omega * np.sqrt(eps * mu)
lambda_ = C / (f * 1e9 * np.sqrt(eps_r)) # Wavelength in medium

# --- Create 3D Grid ---
N_grid_z = 30 # More points along propagation
N_grid_xy = 7 # Fewer points in transverse plane
grid_max_z = lambda_ * 2 # Plot 2 wavelengths
grid_max_xy = 1.0
x, y, z = np.mgrid[-grid_max_xy:grid_max_xy:N_grid_xy*1j, 
                   -grid_max_xy:grid_max_xy:N_grid_xy*1j, 
                   0:grid_max_z:N_grid_z*1j]

# --- Polarization Settings ---
E0x, E0y, phi_y = 1.0, 0.0, 0.0
if pol == "Circular (RHC)":
    E0x, E0y, phi_y = 1.0, 1.0, np.pi/2
elif pol == "Linear (Y-pol)":
    E0x, E0y, phi_y = 0.0, 1.0, 0.0

# --- Generate Frames ---
frames = []
t_values = np.linspace(0, T, N_frames)

print(f"Generating {N_frames} frames...")
for t in t_values:
    # Calculate fields for this time 't'
    if prop_dir == '+z':
        phase = omega * t - k * z
        Ex = E0x * np.cos(phase)
        Ey = E0y * np.cos(phase + phi_y)
        Ez = np.zeros(x.shape)
        
        Hx = -(Ey / eta)
        Hy = (Ex / eta)
        Hz = np.zeros(x.shape)
        
    # (Add other prop_dir logic if needed)

    frames.append(go.Frame(
        name=f"t={t*1e9:.1f} ns",
        data=[
            go.Cone(
                x=x.flatten(), y=y.flatten(), z=z.flatten(),
                u=Ex.flatten(), v=Ey.flatten(), w=Ez.flatten(),
                colorscale='Reds', sizemode="scaled", sizeref=0.5, showscale=False,
                name='E-Field'
            ),
            go.Cone(
                x=x.flatten(), y=y.flatten(), z=z.flatten(),
                u=Hx.flatten()*eta, v=Hy.flatten()*eta, w=Hz.flatten()*eta, # Scale H for visibility
                colorscale='Blues', sizemode="scaled", sizeref=0.5, showscale=False,
                name='H-Field'
            )
        ]
    ))

print("Frames generated.")

# --- Create Base Figure ---
fig = go.Figure(
    data=frames[0].data, # Initial frame
    layout=go.Layout(
        title=f"3D EM Wave Animation (f={f} GHz, εr={eps_r}, {pol})",
        scene=dict(
            xaxis=dict(title='X-axis', range=[-grid_max_xy, grid_max_xy]),
            yaxis=dict(title='Y-axis', range=[-grid_max_xy, grid_max_xy]),
            zaxis=dict(title='Z-axis (Propagation)', range=[0, grid_max_z]),
            aspectmode='data' # Use 'data' for true aspect ratio
        ),
        updatemenus=[dict(
            type="buttons",
            buttons=[dict(label="Play",
                          method="animate",
                          args=[None, dict(frame=dict(duration=duration_per_frame, redraw=True),  # <-- **** FIX 1 ****
                                            fromcurrent=True, mode="immediate")])],
            direction="left", pad={"r": 10, "t": 87}, showactive=False, x=0.1, xanchor="right", y=0, yanchor="top"
        )],
        sliders=[dict(
            active=0,
            steps=[dict(label=f.name, method="animate", 
                        args=[[f.name], dict(mode="immediate", frame=dict(duration=duration_per_frame, redraw=True))])  # <-- **** FIX 2 ****
                   for f in frames],
            transition=dict(duration=0),
            x=0.1, xanchor="left",
            y=0, yanchor="top",
            len=0.9, pad={"b": 10, "t": 50}
        )]
    ),
    frames=frames
)

# --- Save to HTML file ---
output_filename = "3D_EM_Wave_Animation.html"
fig.write_html(output_filename)
print(f"Animation saved as '{output_filename}'. Opening in browser...")

# Optional: Auto-open in browser
webbrowser.open(output_filename)
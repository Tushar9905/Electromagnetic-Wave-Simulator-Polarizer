# Patched app.py
import streamlit as st 
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit.components.v1 as components # For embedding HTML
import time # Needed for FDTD simulation pace

# --- Page Setup ---
st.set_page_config(layout="wide", page_title="EM Wave Simulator")
st.title("🎓 Interactive Electromagnetic Wave Simulator")
st.write("A visualizer for plane wave propagation, polarization, and boundary interactions.")

# --- Constants ---
C = 299792458.0
ETA_0 = 376.73
EPS_0 = 8.854e-12
MU_0 = 4e-7 * np.pi

# --- Create Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1D Normal Incidence", 
    "2D Oblique Incidence", 
    "3D Field Visualization", 
    "1D FDTD Simulation"
])

# =======================================================================
# --- 1D NORMAL INCIDENCE ---
# =======================================================================
with tab1:
    st.header("1D Wave Propagation & Normal Incidence")
    st.caption("This tab visualizes a 1D plane wave propagating along the z-axis and its reflection/transmission "
               "when hitting a dielectric boundary head-on (normal incidence). Control both Ex and Ey components.")

    with st.expander("📘 Theory Summary"):
        st.markdown(r"""
        This simulation solves the 1D wave equation derived from Maxwell's equations for a plane wave traveling in the +z direction and hitting a boundary normally.
        
        **Incident Wave:**
        $$ E_x^{(i)}(z,t) = E_{0x} \cos(\omega t - k_1 z + \phi_x) $$
        $$ E_y^{(i)}(z,t) = E_{0y} \cos(\omega t - k_1 z + \phi_y) $$
        
        **Reflection ($\Gamma$) & Transmission ($\tau$) Coefficients (Normal Incidence):**
        $$ \Gamma = \frac{\eta_2 - \eta_1}{\eta_2 + \eta_1}, \quad \tau = \frac{2\eta_2}{\eta_1 + \eta_2} = 1 + \Gamma $$
        
        **Power Reflection (R) & Transmission (T):**
        $$ R = |\Gamma|^2, \quad T = \frac{\eta_1}{\eta_2} |\tau|^2 = 1 - R \quad \text{(for lossless media)} $$
        """)

    # --- Level 1 Controls ---
    col1, col2 = st.columns([1, 3])

    def calc_params_L1(omega, eps_r2, mu_r2):
        """Calculates all derived parameters for L1."""
        # Region 1 (Free Space)
        eta1 = ETA_0
        k1 = omega * np.sqrt(EPS_0 * MU_0)
        
        # Region 2 (Dielectric)
        eps_2 = eps_r2 * EPS_0
        mu_2 = mu_r2 * MU_0
        eta2 = np.sqrt(mu_2 / eps_2)
        k2 = omega * np.sqrt(eps_2 * mu_2)
        
        # Coefficients
        Gamma = (eta2 - eta1) / (eta2 + eta1)
        Tau = (2 * eta2) / (eta2 + eta1)
        
        # Power Ratios
        R = np.abs(Gamma)**2
        T_val = (eta1 / eta2) * np.abs(Tau)**2 
        
        return eta1, k1, eta2, k2, Gamma, Tau, R, T_val

    with col1:
        st.subheader("Simulation Parameters")
        
        # --- Sliders for Ex ---
        st.markdown("**E-field x-component**")
        E_0x_L1 = st.slider("Amplitude (E_0x)", 0.0, 2.0, 1.0, 0.05, key="L1_e0x_slider")
        phi_x_deg_L1 = st.slider("Phase (phi_x) in degrees", -180.0, 180.0, 0.0, 5.0, key="L1_phix_slider")
        phi_x_L1 = np.deg2rad(phi_x_deg_L1)
        
        # --- Sliders for Ey ---
        st.markdown("**E-field y-component**")
        E_0y_L1 = st.slider("Amplitude (E_0y)", 0.0, 2.0, 0.5, 0.05, key="L1_e0y_slider")
        phi_y_deg_L1 = st.slider("Phase (phi_y) in degrees", -180.0, 180.0, 90.0, 5.0, key="L1_phiy_slider")
        phi_y_L1 = np.deg2rad(phi_y_deg_L1)

        st.subheader("Boundary & Material")
        f_L1 = st.slider("Frequency (GHz)", 0.01, 10.0, 1.0, 0.01, key="L1_freq")
        omega_L1 = 2 * np.pi * f_L1 * 1e9
        T_L1 = 1 / (f_L1 * 1e9)
        
        z_boundary_L1 = 1.5
        eps_r2_L1 = st.slider("Region 2 Relative Permittivity (ε_r2)", 1.0, 10.0, 4.0, 0.1, key="L1_eps_r2_slider")
        mu_r2_L1 = 1.0

        # --- Call calculation function ONCE ---
        (eta1_L1, k1_L1, eta2_L1, k2_L1, 
         Gamma_L1, Tau_L1, R_L1, T_val_L1) = calc_params_L1(omega_L1, eps_r2_L1, mu_r2_L1)

        st.write(f"**$\eta_1$:** {eta1_L1:.1f} $\Omega$")
        st.write(f"**$\eta_2$:** {eta2_L1:.1f} $\Omega$")
        st.metric(label="Reflection Coeff (Γ)", value=f"{Gamma_L1:.3f}")
        st.metric(label="Transmission Coeff (τ)", value=f"{Tau_L1:.3f}")
        st.metric(label="Power Reflection (R)", value=f"{R_L1:.3f}")
        st.metric(label="Power Transmission (T)", value=f"{T_val_L1:.3f}")
        
        # Polarization Ellipse
        st.subheader("Polarization at z=0")
        t_array_L1 = np.linspace(0, T_L1, 100)
        Ex_time_L1 = E_0x_L1 * np.cos(omega_L1 * t_array_L1 + phi_x_L1)
        Ey_time_L1 = E_0y_L1 * np.cos(omega_L1 * t_array_L1 + phi_y_L1)
        fig_ellipse, ax_ellipse = plt.subplots(figsize=(5, 5))
        ax_ellipse.plot(Ex_time_L1, Ey_time_L1, 'm-')
        ax_ellipse.set_title('Polarization Ellipse')
        ax_ellipse.set_xlabel('Ex (V/m)'); ax_ellipse.set_ylabel('Ey (V/m)')
        ax_ellipse.grid(True); ax_ellipse.axis('equal')
        max_ellipse_lim = max(abs(E_0x_L1), abs(E_0y_L1), 0.1) * 1.1
        ax_ellipse.set_xlim(-max_ellipse_lim, max_ellipse_lim)
        ax_ellipse.set_ylim(-max_ellipse_lim, max_ellipse_lim)
        st.pyplot(fig_ellipse)
        plt.close(fig_ellipse) # Close figure to save memory

    # --- Level 1 PLOT (Static + Time Slider) ---
    with col2:
        st.subheader("1D Waveform (E, H, and Power)")
        
        t_snapshot_L1 = st.slider("Time Snapshot (as fraction of T)", 0.0, 1.0, 0.0, 0.01, key="L1_t_slider")
        t_L1_val = t_snapshot_L1 * T_L1
        
        # --- Setup Plot ---
        z_max_L1 = 3.0
        num_points_L1 = 400
        z_L1 = np.linspace(0, z_max_L1, num_points_L1)
        
        fig_plot_L1, ax_plot_L1 = plt.subplots(figsize=(9, 5.5))
        ax_plot_L1.set_xlim(0, z_max_L1)
        
        max_Ex_standing = abs(E_0x_L1) * (1 + abs(Gamma_L1))
        max_Ey_standing = abs(E_0y_L1) * (1 + abs(Gamma_L1))
        ylim_max = 1.5 * max(max_Ex_standing, max_Ey_standing, 0.1) 
        ax_plot_L1.set_ylim(-ylim_max, ylim_max)
        
        ax_plot_L1.set_xlabel('Propagation Distance (z) in meters')
        ax_plot_L1.set_ylabel('Amplitude (V/m)', color='blue')
        ax_plot_L1.tick_params(axis='y', labelcolor='blue'); ax_plot_L1.grid(True)
        ax_plot_L1.axvline(x=z_boundary_L1, color='k', linestyle='--', label=f'Boundary (z={z_boundary_L1}m)')
        
        # --- Secondary Y-Axis for Power ---
        ax2_L1 = ax_plot_L1.twinx()
        S_inc_max = (E_0x_L1**2 + E_0y_L1**2) / eta1_L1
        ax2_L1.set_ylim(-S_inc_max * 0.5, S_inc_max * 1.5) 
        ax2_L1.set_ylabel('Power Density $S_z$ (W/m$^2$)', color='black')
        ax2_L1.tick_params(axis='y', labelcolor='black')

        # --- Calculate Fields at this specific time t_L1_val ---
        phi_x_r = phi_x_L1 - 2 * k1_L1 * z_boundary_L1
        phi_y_r = phi_y_L1 - 2 * k1_L1 * z_boundary_L1
        phi_x_t = phi_x_L1 + (k2_L1 - k1_L1) * z_boundary_L1
        phi_y_t = phi_y_L1 + (k2_L1 - k1_L1) * z_boundary_L1
        
        Ex_i = E_0x_L1 * np.cos(omega_L1 * t_L1_val - k1_L1 * z_L1 + phi_x_L1)
        Ey_i = E_0y_L1 * np.cos(omega_L1 * t_L1_val - k1_L1 * z_L1 + phi_y_L1)
        Hx_i = -(Ey_i / eta1_L1)
        Hy_i = (Ex_i / eta1_L1)
        
        Ex_r = Gamma_L1 * E_0x_L1 * np.cos(omega_L1 * t_L1_val + k1_L1 * z_L1 + phi_x_r)
        Ey_r = Gamma_L1 * E_0y_L1 * np.cos(omega_L1 * t_L1_val + k1_L1 * z_L1 + phi_y_r)
        Hx_r = (Ey_r / eta1_L1) 
        Hy_r = -(Ex_r / eta1_L1)
        
        Ex_t = Tau_L1 * E_0x_L1 * np.cos(omega_L1 * t_L1_val - k2_L1 * z_L1 + phi_x_t)
        Ey_t = Tau_L1 * E_0y_L1 * np.cos(omega_L1 * t_L1_val - k2_L1 * z_L1 + phi_y_t)
        Hx_t = -(Ey_t / eta2_L1)
        Hy_t = (Ex_t / eta2_L1)

        # Assemble Total Fields
        Ex_total = np.zeros(num_points_L1); Ey_total = np.zeros(num_points_L1)
        Hx_total = np.zeros(num_points_L1); Hy_total = np.zeros(num_points_L1)
        
        mask1 = (z_L1 <= z_boundary_L1)
        mask2 = (z_L1 > z_boundary_L1)
        
        Ex_total[mask1] = Ex_i[mask1] + Ex_r[mask1]; Ey_total[mask1] = Ey_i[mask1] + Ey_r[mask1]
        Hx_total[mask1] = Hx_i[mask1] + Hx_r[mask1]; Hy_total[mask1] = Hy_i[mask1] + Hy_r[mask1]
        
        Ex_total[mask2] = Ex_t[mask2]; Ey_total[mask2] = Ey_t[mask2]
        Hx_total[mask2] = Hx_t[mask2]; Hy_total[mask2] = Hy_t[mask2]
        
        Sz_total = Ex_total * Hy_total - Ey_total * Hx_total

        # --- Plot the final static lines ---
        ax_plot_L1.plot(z_L1, Ex_total, 'r-', label='Ex (Total)')
        ax_plot_L1.plot(z_L1, Ey_total, 'b-', label='Ey (Total)')
        ax_plot_L1.plot(z_L1, Hx_total * eta1_L1, 'g--', label=r'Hx (Total) * $\eta_1$')
        ax_plot_L1.plot(z_L1, Hy_total * eta1_L1, 'm--', label=r'Hy (Total) * $\eta_1$')
        
        # --- MODIFICATION: Set Sz to grey, like your screenshot ---
        ax2_L1.plot(z_L1, Sz_total, color='#606060', linestyle='-', linewidth=2.0, label=r'$S_z$ (Total Power)', alpha=0.8)
        
        # Add title and legends
        ax_plot_L1.set_title(f'Time = {t_L1_val*1e9:.2f} ns')
        ax_plot_L1.legend(loc='upper left')
        ax2_L1.legend(loc='upper right')
        
        # Display the static plot
        fig_plot_L1.tight_layout() # <-- ADD THIS LINE
        st.pyplot(fig_plot_L1)
        plt.close(fig_plot_L1) # Close figure to save memory

        # --- Embed Standalone 1D Animation (Video) ---
        st.divider()
        st.subheader("1D Wave Propagation Animation")
        st.caption("This is a pre-recorded, auto-playing video generated by the separate `animate_1d.py` script, "
                   "using the default elliptical polarization parameters.")
        
        output_filename = "1D_EM_Wave_Animation_Video.html"
        
        try:
            with open(output_filename, "r", encoding="utf-8") as f:
                html_content = f.read()
                # Set height to 865px to fit the 1440x840 video (840 + 25 padding)
                st.components.v1.html(html_content, height=745, scrolling=False)
        except FileNotFoundError:
            st.warning(f"`{output_filename}` not found. " 
                       "Please run the `animate_1d.py` script in the same folder first to generate it.")

# =======================================================================
# --- LEVEL 2: 2D OBLIQUE INCIDENCE ---
# =======================================================================
with tab2:
    st.header("2D Wave Propagation & Oblique Incidence")
    st.caption("This tab simulates a 2D wave hitting a boundary at an angle (oblique incidence). "
               "It calculates the correct reflection and transmission based on polarization (TE or TM) "
               "and visualizes the 2D wavefronts and Snell's Law.")

    with st.expander("📘 Theory Summary (Level 2)"):
        st.markdown(r"""
            **Snell's Law:**
            $$ n_1 \sin(\theta_i) = n_2 \sin(\theta_t) $$
            
            **Total Internal Reflection (TIR):**
            Occurs if $n_1 > n_2$ and $\theta_i > \theta_c$, where the critical angle $\theta_c = \arcsin(n_2 / n_1)$.
            
            **Fresnel Equations (TE & TM) and Brewster's Angle are implemented.**
            """)

    # --- Level 2 Controls ---
    col21, col22 = st.columns([1, 3])
    with col21:
        st.subheader("Simulation Parameters")
        
        # Shared parameters
        f_L2 = st.slider("Frequency (GHz)", 0.1, 5.0, 1.0, 0.1, key="f_L2")
        omega_L2 = f_L2 * 1e9 * 2 * np.pi
        
        pol_type_L2 = st.radio("Polarization Type", ["TE (Perpendicular)", "TM (Parallel)"],
                               help="TE: E-field is perpendicular to the plane of incidence (E_y). "
                               "TM: E-field is parallel to the plane of incidence (in x-z plane).")
        
        theta_i_deg_L2 = st.number_input("Angle of Incidence (θ_i)", 
                                         min_value=0.0, max_value=89.9, value=45.0, step=0.1, 
                                         key="theta_i_L2", format="%.2f")
        theta_i_rad_L2 = np.deg2rad(theta_i_deg_L2)

        st.subheader("Materials")
        eps_r1_L2 = st.slider("Region 1 Relative Permittivity (ε_r1)", 1.0, 10.0, 1.0, 0.1, key="eps_r1_L2")
        mu_r1_L2 = st.slider("Region 1 Relative Permeability (μ_r1)", 1.0, 10.0, 1.0, 0.1, key="mu_r1_L2")
        eps_r2_L2 = st.slider("Region 2 Relative Permittivity (ε_r2)", 1.0, 10.0, 4.0, 0.1, key="eps_r2_L2")
        mu_r2_L2 = st.slider("Region 2 Relative Permeability (μ_r2)", 1.0, 10.0, 1.0, 0.1, key="mu_r2_L2")
        
        # show Brewster only for TM
        show_brew = False
        if pol_type_L2 == "TM (Parallel)":
            show_brew = st.checkbox("Show theoretical θ_B on plot", value=True, help="Draw arrow showing theoretical Brewster incidence direction (TM).")

        # --- Derived quantities ---
        eta1_L2 = ETA_0 * np.sqrt(mu_r1_L2 / eps_r1_L2)
        n1 = np.sqrt(mu_r1_L2 * eps_r1_L2)
        k1_L2 = omega_L2 / C * n1
        
        eta2_L2 = ETA_0 * np.sqrt(mu_r2_L2 / eps_r2_L2)
        n2 = np.sqrt(mu_r2_L2 * eps_r2_L2)
        k2_L2 = omega_L2 / C * n2
        
        # Snell's Law
        theta_t_rad_L2 = 0.0
        is_tir = False
        
        try:
            snell_arg = (n1 / n2) * np.sin(theta_i_rad_L2)
            if snell_arg >= 1.0:
                is_tir = True
                theta_t_rad_L2 = np.pi / 2
                st.warning("Total Internal Reflection (TIR) Occurring!")
            else:
                theta_t_rad_L2 = np.arcsin(snell_arg)
        except Exception:
            is_tir = True
            theta_t_rad_L2 = np.pi / 2
            st.warning("Total Internal Reflection (TIR) Occurring!")

        theta_t_deg_L2 = np.rad2deg(theta_t_rad_L2) if not is_tir else 90.0
        
        # Fresnel Equations
        Gamma_L2 = 0.0
        Tau_L2 = 0.0
        cos_theta_i = np.cos(theta_i_rad_L2)

        # defensively ensure cos theta values non-zero for division
        if np.isclose(cos_theta_i, 0.0):
            cos_theta_i = 1e-12

        if is_tir:
            # evanescent transmitted component
            safe_snell_arg = max(snell_arg, 1.000001)
            cos_theta_t = 1j * np.sqrt(safe_snell_arg**2 - 1)
        else:
            cos_theta_t = np.cos(theta_t_rad_L2)
            if np.isclose(np.real(cos_theta_t), 0.0):
                cos_theta_t = 1e-12

        if pol_type_L2 == "TE (Perpendicular)":
            eta1_te = eta1_L2 / cos_theta_i
            eta2_te = eta2_L2 / cos_theta_t
            Gamma_L2 = (eta2_te - eta1_te) / (eta2_te + eta1_te)
            Tau_L2 = 1.0 + Gamma_L2
            st.info("Using TE (Perpendicular) Polarization")
        else: # TM
            eta1_tm = eta1_L2 * cos_theta_i
            eta2_tm = eta2_L2 * cos_theta_t
            # guard divisions
            denom = (eta2_tm + eta1_tm)
            if denom == 0:
                Gamma_L2 = 0.0
            else:
                Gamma_L2 = (eta2_tm - eta1_tm) / denom
            Tau_L2 = (1.0 + Gamma_L2) * (cos_theta_i / cos_theta_t) if not np.isclose(np.real(cos_theta_t), 0) else 0 
            st.info("Using TM (Parallel) Polarization")

        # Brewster calculation - use arctan(n2/n1) for general small-mu case
        try:
            theta_B_rad = np.arctan(n2 / n1)
            theta_B_deg = np.rad2deg(theta_B_rad)
        except Exception:
            theta_B_rad = None
            theta_B_deg = None

        brewster_tol_deg = 0.05
        if theta_B_deg is None or np.isnan(theta_B_deg):
            brewster_text = "Unavailable"
        else:
            brewster_text = f"{theta_B_deg:.2f}°"

        # Power calcs
        R_L2 = np.abs(Gamma_L2)**2
        if is_tir:
            T_L2 = 0.0
        else:
            T_calc = (np.real(eta1_L2 * np.cos(theta_t_rad_L2)) / np.real(eta2_L2 * np.cos(theta_i_rad_L2))) * np.abs(Tau_L2)**2
            T_L2 = float(np.clip(T_calc, 0.0, 1.0))
            if abs((R_L2 + T_L2) - 1.0) > 1e-6:
                st.warning(f"R + T = {R_L2 + T_L2:.4f}. (Should be 1.0 for lossless media)")

        st.subheader("Calculated Results")
        st.metric(label="Angle of Transmission (θ_t)", value=f"{theta_t_deg_L2:.2f}°")
        st.metric(label="Reflection Coeff (Γ)", value=f"{Gamma_L2.real:.3f} + {Gamma_L2.imag:.3f}j")
        st.metric(label="Power Reflection (R)", value=f"{R_L2:.5f}")
        st.metric(label="Power Transmission (T)", value=f"{T_L2:.5f}")
        if theta_B_deg is not None:
            st.metric(label="Theoretical Brewster θ_B", value=brewster_text)

    # --- Level 2 Visualization (2D Wavefronts) ---
    with col22:
        st.subheader("2D Wavefront Visualization (Snapshot at t=0)")
        
        # grid based on lambda
        lambda1 = C / (f_L2 * 1e9 * n1)
        grid_dim = lambda1 * 2
        z_L2 = np.linspace(-grid_dim, grid_dim, 150)
        x_L2 = np.linspace(-grid_dim, grid_dim, 150)
        X, Z = np.meshgrid(x_L2, z_L2)
        
        k_ix = k1_L2 * np.sin(theta_i_rad_L2)
        k_iz = k1_L2 * np.cos(theta_i_rad_L2)
        k_rx = k_ix
        k_rz = -k_iz
        k_tx = k2_L2 * np.sin(theta_t_rad_L2) if not is_tir else k2_L2 * np.sin(np.real(theta_t_rad_L2))
        k_tz = k2_L2 * np.cos(theta_t_rad_L2) if not is_tir else 1j * k2_L2 * np.sqrt(max((n1/n2*np.sin(theta_i_rad_L2))**2 - 1, 0))
        
        E_i = 1.0 * np.exp(-1j * (k_ix * X + k_iz * Z))
        E_r = Gamma_L2 * np.exp(-1j * (k_rx * X + k_rz * Z))
        
        if is_tir:
            alpha_t = k2_L2 * np.sqrt(max(((n1 / n2) * np.sin(theta_i_rad_L2))**2 - 1, 0))
            # evanescent in +z direction (decaying)
            E_t = Tau_L2 * np.exp(-1j * k_tx * X) * np.exp(-alpha_t * Z)
        else:
            E_t = Tau_L2 * np.exp(-1j * (k_tx * X + k_tz * Z))
        
        E_total = np.zeros(Z.shape, dtype=complex)
        mask_r1 = (Z < 0)
        mask_r2 = (Z >= 0)
        
        E_total[mask_r1] = E_i[mask_r1] + E_r[mask_r1]
        E_total[mask_r2] = E_t[mask_r2]
        
        fig_L2, ax_L2 = plt.subplots(figsize=(10, 8))
        
        plot_field = np.real(E_total)
        vmax = np.abs(plot_field).max()
        if vmax < 1e-9: vmax = 1.0
        
        c = ax_L2.pcolormesh(X, Z, plot_field, cmap='RdBu', vmin=-vmax, vmax=vmax, shading='gouraud')
        fig_L2.colorbar(c, ax=ax_L2, label=f"Field Amplitude ({'E_y' if pol_type_L2 == 'TE (Perpendicular)' else 'H_y'})")
        
        ax_L2.set_xlabel("x-axis (m)")
        ax_L2.set_ylabel("z-axis (m)")
        ax_L2.set_title("2D Wavefronts (TE/TM Polarization)")
        ax_L2.axhline(0, color='black', linestyle='--', linewidth=2)
        
        arrow_scale = grid_dim * 0.4
        
        # Incident arrow
        ax_L2.arrow(0, 0, np.sin(theta_i_rad_L2)*arrow_scale, np.cos(theta_i_rad_L2)*arrow_scale,
                    color='white', width=0.03*grid_dim, head_width=0.1*grid_dim, label='k_incident', alpha=1.0)
        
        # reflected arrow
        alpha_r = np.abs(Gamma_L2)
        ax_L2.arrow(0, 0, np.sin(theta_i_rad_L2)*arrow_scale, -np.cos(theta_i_rad_L2)*arrow_scale,
                    color='yellow', width=0.03*grid_dim, head_width=0.1*grid_dim, label='k_reflected',
                    alpha=alpha_r)
        
        if not is_tir:
            alpha_t = np.sqrt(T_L2) 
            real_theta_t = np.real(theta_t_rad_L2) 
            ax_L2.arrow(0, 0, np.sin(real_theta_t)*arrow_scale, np.cos(real_theta_t)*arrow_scale,
                        color='cyan', width=0.03*grid_dim, head_width=0.1*grid_dim, label='k_transmitted',
                        alpha=alpha_t)
        
        # Brewster annotation (if requested)
        if show_brew and theta_B_rad is not None and not np.isnan(theta_B_rad):
            arrow_scale_b = grid_dim * 0.5
            dx_B = np.sin(theta_B_rad) * arrow_scale_b
            dz_B = np.cos(theta_B_rad) * arrow_scale_b
            # dashed line + labeled arrow
            ax_L2.plot([0.0, dx_B * 2.0], [0.0, dz_B * 2.0], color='lime', linestyle='--', linewidth=1.5, alpha=0.9, zorder=4)
            ax_L2.annotate(f'θ_B = {theta_B_deg:.2f}°', xy=(dx_B, dz_B), xytext=(dx_B*1.15, dz_B*1.15),
                           color='lime', fontsize=10, arrowprops=dict(arrowstyle='->', color='lime', lw=1.0))
            # legend entry
            try:
                ax_L2.plot([], [], color='lime', linestyle='--', label=f'Theoretical θ_B ({theta_B_deg:.2f}°)')
                ax_L2.legend(loc='upper right')
            except Exception:
                pass

        ax_L2.legend(loc='upper right')
        ax_L2.set_aspect('equal')
        ax_L2.set_xlim(-grid_dim, grid_dim)
        ax_L2.set_ylim(-grid_dim, grid_dim)
        
        st.pyplot(fig_L2)
        plt.close(fig_L2)
        
# =======================================================================
# --- LEVEL 3: 3D VISUALIZATION ---
# =======================================================================
with tab3:
    st.header("Interactive 3D Field Visualization")
    st.caption("This tab uses Plotly to generate interactive 3D snapshots of the E and H vector fields. "
               "These are static snapshots that update when you change the parameters.")

    with st.expander("📘 Theory Summary (Level 3)"):
        st.markdown(r"""
        This visualization shows the instantaneous vector fields in 3D space for a uniform plane wave.
        """)

    col31, col32 = st.columns([1, 2])

    with col31:
        st.subheader("3D Simulation Parameters")
        
        f_L3 = st.slider("Frequency (GHz)", 0.1, 5.0, 1.0, 0.1, key="f_L3")
        eps_r_L3 = st.slider("Medium Relative Permittivity (ε_r)", 1.0, 10.0, 1.0, 0.1, key="eps_r_L3")
        mu_r_L3 = st.slider("Medium Relative Permeability (μ_r)", 1.0, 10.0, 1.0, 0.1, key="mu_r_L3")
        
        pol_L3 = st.selectbox("Polarization", 
                              ("Linear (X-pol)", "Linear (Y-pol)", "Circular (RHC)"), 
                              key="pol_L3")
        
        prop_dir_L3 = st.radio("Propagation Direction", ('+z', '+x', '+y'), key="prop_dir_L3")
        
        view_L3 = st.radio("Field to Visualize", ('E-Field', 'H-Field', 'Poynting Vector (E×H)'), 
                           key="view_L3")
        
        t_snapshot_L3 = st.slider("Time Snapshot (as fraction of T)", 0.0, 1.0, 0.0, 0.05, key="t_L3")

    with col32:
        st.subheader("Interactive 3D Field Plot")

        # --- Level 3 Calculations ---
        omega_L3 = f_L3 * 1e9 * 2 * np.pi
        T_L3 = 1.0 / (f_L3 * 1e9)
        t_L3 = t_snapshot_L3 * T_L3
        
        eps_L3 = eps_r_L3 * EPS_0
        mu_L3 = mu_r_L3 * MU_0
        eta_L3 = np.sqrt(mu_L3 / eps_L3)
        k_L3 = omega_L3 * np.sqrt(eps_L3 * mu_L3)
        lambda_L3 = C / (f_L3 * 1e9 * np.sqrt(eps_r_L3 * mu_r_L3))
        
        # Create 3D grid
        N_grid = 10
        grid_max_prop = lambda_L3 * 1.0 
        grid_max_trans = lambda_L3 * 0.5 
        
        if prop_dir_L3 == '+z':
            x_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            y_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            z_vals = np.linspace(0, grid_max_prop, N_grid)
            x, y, z = np.meshgrid(x_vals, y_vals, z_vals, indexing='ij')
        elif prop_dir_L3 == '+x':
            x_vals = np.linspace(0, grid_max_prop, N_grid)
            y_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            z_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            x, y, z = np.meshgrid(x_vals, y_vals, z_vals, indexing='ij')
        else: # '+y'
            x_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            y_vals = np.linspace(0, grid_max_prop, N_grid)
            z_vals = np.linspace(-grid_max_trans, grid_max_trans, N_grid)
            x, y, z = np.meshgrid(x_vals, y_vals, z_vals, indexing='ij')
            
        Ex = np.zeros(x.shape); Ey = np.zeros(x.shape); Ez = np.zeros(x.shape)
        Hx = np.zeros(x.shape); Hy = np.zeros(x.shape); Hz = np.zeros(x.shape)

        E0x, E0y, phi_y_L3 = 1.0, 0.0, 0.0
        if pol_L3 == "Linear (Y-pol)":
            E0x, E0y, phi_y_L3 = 0.0, 1.0, 0.0
        elif pol_L3 == "Circular (RHC)":
            E0x, E0y, phi_y_L3 = 1.0, 1.0, -np.pi/2

        # Calculate fields based on propagation direction (explicit zeros to avoid state leakage)
        if prop_dir_L3 == '+z':
            phase = omega_L3 * t_L3 - k_L3 * z
            Ex = E0x * np.cos(phase)
            Ey = E0y * np.cos(phase + phi_y_L3)
            Ez = np.zeros(x.shape)
            Hx = -(Ey / eta_L3)
            Hy = (Ex / eta_L3)
            Hz = np.zeros(x.shape)
        elif prop_dir_L3 == '+x':
            phase = omega_L3 * t_L3 - k_L3 * x
            Ex = np.zeros(x.shape)
            Ey = E0x * np.cos(phase)
            Ez = E0y * np.cos(phase + phi_y_L3)
            Hx = np.zeros(x.shape)
            Hy = -(Ez / eta_L3)
            Hz = (Ey / eta_L3)
        elif prop_dir_L3 == '+y':
            phase = omega_L3 * t_L3 - k_L3 * y
            Ex = E0y * np.cos(phase + phi_y_L3)
            Ey = np.zeros(x.shape)
            Ez = E0x * np.cos(phase)
            Hx = (Ez / eta_L3)
            Hy = np.zeros(x.shape)
            Hz = -(Ex / eta_L3)
            
        Ex = np.real(Ex); Ey = np.real(Ey); Ez = np.real(Ez)
        Hx = np.real(Hx); Hy = np.real(Hy); Hz = np.real(Hz)

        Sx = Ey * Hz - Ez * Hy
        Sy = Ez * Hx - Ex * Hz
        Sz = Ex * Hy - Ey * Hx

        if view_L3 == 'E-Field':
            u, v, w = Ex, Ey, Ez; colorscale = 'Reds'; plot_title = "E-Field (Red)"
        elif view_L3 == 'H-Field':
            u, v, w = Hx, Hy, Hz; colorscale = 'Blues'; plot_title = "H-Field (Blue)"
        else: # Poynting Vector
            u, v, w = Sx, Sy, Sz; colorscale = 'Greens'; plot_title = "Poynting Vector (Green)"

        # --- BEGIN PLOTTING FIX ---
        
        # 1. Get physical magnitude and statistics (This is the "source of truth")
        magnitude_physical = np.sqrt(u**2 + v**2 + w**2)
        S_mean = float(np.mean(magnitude_physical))
        S_min = float(np.min(magnitude_physical))
        S_max = float(np.max(magnitude_physical))
        S_std = float(np.std(magnitude_physical))

        # 2. Show numeric evidence in UI (based on PHYSICAL values)
        if view_L3 == 'Poynting Vector (E×H)':
            st.write(f"**Physical Poynting Stats (min / max / mean / std)**: "
                     f"`{S_min:.6e} / {S_max:.6e} / {S_mean:.6e} / {S_std:.6e}`")
            
            if S_mean > 1e-12: # Avoid division by zero
                rel_std = S_std / S_mean
                st.write(f"**Relative std**: `{rel_std:.3e}`")
                if rel_std > 1e-3:
                    st.warning("Poynting vector magnitude varies significantly (rel std > 1e-3).")
                else:
                    st.success("Physical magnitude is constant (as expected).")
            else:
                st.info("Mean Poynting vector is zero.")

        # 3. Create vectors for plotting (u_plot, v_plot, w_plot)
        u_plot, v_plot, w_plot = u, v, w
        colorbar_title = "Physical Magnitude"
        
        if view_L3 == 'Poynting Vector (E×H)' and S_max > 1e-12:
            # Scale up Poynting vectors to be visible
            # We'll scale them to be 15% of the grid size (lambda)
            scale_factor = (lambda_L3 * 0.15) / S_max 
            u_plot, v_plot, w_plot = u * scale_factor, v * scale_factor, w * scale_factor
            colorbar_title = "Scaled Magnitude" # Update title to be honest
            st.info(f"Poynting vectors are scaled up x{scale_factor:.1f} to be visible. "
                    "Color bar shows this scaled value. See stats above for physical values.")
        
        # 4. Prepare flattened real arrays for plotting
        x_plot = np.real(x).flatten()
        y_plot = np.real(y).flatten()
        z_plot = np.real(z).flatten()
        u_plot = np.real(u_plot).flatten()
        v_plot = np.real(v_plot).flatten()
        w_plot = np.real(w_plot).flatten()

        # The magnitude for color MUST be from the (potentially scaled) u_plot, v_plot, w_plot
        mag_plot = np.sqrt(u_plot**2 + v_plot**2 + w_plot**2)
        
        # Guard against non-finite values
        mask_finite = np.isfinite(mag_plot)
        if not np.all(mask_finite):
            u_plot = u_plot[mask_finite]; v_plot = v_plot[mask_finite]; w_plot = w_plot[mask_finite]
            x_plot = x_plot[mask_finite]; y_plot = y_plot[mask_finite]; z_plot = z_plot[mask_finite]
            mag_plot = mag_plot[mask_finite]

        # Set a default max magnitude if all are zero
        max_mag = float(np.max(mag_plot)) if mag_plot.size > 0 and np.max(mag_plot) > 1e-12 else 1.0
        cmin = 0.0
        cmax = max_mag

        fig_3D = go.Figure()

        # 5. Add the Cone trace (REMOVED invalid 'intensity' property)
        if mag_plot.size > 0:
            fig_3D.add_trace(go.Cone(
                x=x_plot, y=y_plot, z=z_plot,
                u=u_plot, v=v_plot, w=w_plot,
                colorscale=colorscale,
                cmin=cmin, 
                cmax=cmax,
                colorbar=dict(title=colorbar_title),
                sizemode="scaled",
                sizeref=0.3,  # Adjust this (0.1 to 1.0) if cones are too big/small
                anchor="tail",
                showscale=True
            ))
        else:
            st.warning("No finite vectors to display.")

        # 6. Update layout with padding
        pad = max(1e-6, np.max([np.ptp(x.flatten()), np.ptp(y.flatten()), np.ptp(z.flatten())])) * 0.2
        pad = max(pad, 0.1) # Ensure a minimum padding
        
        x_range = [float(x.min()-pad), float(x.max()+pad)]
        y_range = [float(y.min()-pad), float(y.max()+pad)]
        z_range = [float(z.min()-pad), float(z.max()+pad)]

        fig_3D.update_layout(
            title=plot_title,
            scene=dict(
                xaxis=dict(title='X-axis', range=x_range),
                yaxis=dict(title='Y-axis', range=y_range),
                zaxis=dict(title='Z-axis', range=z_range),
                aspectmode='cube' 
            ),
            margin=dict(l=0, r=0, b=0, t=40)
        )
        # --- END PLOTTING FIX ---

        st.plotly_chart(fig_3D, use_container_width=True)

        # --- Embed Standalone Animation ---
        st.divider()
        st.subheader("Standalone 3D Field Propagation Animation")
        st.caption("This is a pre-recorded animation generated by the separate `animate_3d.py` script. "
                   "Run that script first to create/update the `3D_EM_Wave_Animation.html` file.")
        try:
            with open("3D_EM_Wave_Animation.html", "r", encoding="utf-8") as f:
                html_content = f.read()
                st.components.v1.html(html_content, height=700, scrolling=False)
        except FileNotFoundError:
            st.warning("`3D_EM_Wave_Animation.html` not found. " 
                       "Please run the `animate_3d.py` script in the same folder first to generate it.")

# =======================================================================
# --- LEVEL 4: 1D FDTD ---
# =======================================================================
with tab4:
    st.header("1D Finite-Difference Time-Domain (FDTD) Simulator")
    with st.expander("📘 Theory Summary (Level 4 - FDTD)"):
        st.markdown(r"""
        The Finite-Difference Time-Domain (FDTD) method is a numerical technique to solve Maxwell's equations directly in the time domain.
        """)

    st.caption("This method allows simulation of arbitrary material structures and wave sources.")
    st.divider()

    col41, col42 = st.columns([1, 2])
    
    with col41:
        energy_plot_placeholder = st.empty()

        st.subheader("FDTD Parameters")
        grid_size = 400
        
        eps_r_slab_L4 = st.slider("Slab Relative Permittivity (ε_r)", 1.0, 10.0, 4.0, key="fdtd_eps")
        slab_start_L4 = st.slider("Slab Start Position", 0, grid_size, 200, key="fdtd_start")
        slab_end_L4 = st.slider("Slab End Position", 0, grid_size, 250, key="fdtd_end")
        
        total_time_steps = st.slider("Total Time Steps to Run", 100, 3000, 700, key="fdtd_steps")
        
        # safer default Courant number (Sc <= 1). Setting 1.0 is exact limit; use 0.99 as default.
        Sc = st.slider("Courant Number (Sc)", 0.5, 0.999, 0.99, 0.001, key="fdtd_sc")
        run_fdtd = st.button("🚀 Run 1D FDTD Simulation")

    with col42:
        st.subheader("FDTD Simulation Output (E_x Field)")
        plot_placeholder = st.empty()
        
        if run_fdtd:
            status_text = st.empty()
            progress_bar = st.progress(0)
            status_text.text("Simulation in progress...")

            # Initialize Grid
            KE = grid_size
            Ex = np.zeros(KE)
            Hy = np.zeros(KE)
            
            # Define Materials (as arrays)
            eps_r = np.ones(KE)
            mu_r = np.ones(KE)
            
            start = min(max(0, slab_start_L4), KE-1)
            end = min(max(0, slab_end_L4), KE-1)
            if start < end:
                 eps_r[start:end] = eps_r_slab_L4
            
            # Basic coefficients consistent with the code's update formulation:
            # keep Sc < 1 for stability
            Sc_local = float(Sc)
            # avoid Sc == 1 causing mur coef issues
            if np.isclose(Sc_local, 1.0):
                Sc_local = 0.9999

            # original code used Cb and Db arrays; keep that but ensure dtype float and no divide-by-zero
            Cb = (Sc_local * ETA_0) / eps_r
            Db = Sc_local / (ETA_0 * mu_r)

            # Source Parameters (Gaussian Pulse)
            source_pos = min(KE-10, 50)
            t0 = 40.0
            width = 12.0
            
            # Setup Plot
            fig_fdtd, ax_fdtd = plt.subplots(figsize=(10, 5))
            ax_fdtd.set_ylim(-1.5, 1.5)
            ax_fdtd.set_xlim(0, KE)
            ax_fdtd.set_xlabel("Grid Position (z / Δz)")
            ax_fdtd.set_ylabel("E_x Field")
            
            if start < end:
                ax_fdtd.axvspan(start, end, color='gray', alpha=0.3, label=f'Slab (ε_r={eps_r_slab_L4})')
            ax_fdtd.legend(loc='upper right')
            
            line_fdtd, = ax_fdtd.plot(np.arange(KE), Ex, 'r-')
            time_text = ax_fdtd.text(0.02, 0.95, '', transform=ax_fdtd.transAxes)

            # Mur ABC variables (safe initialization)
            Ex_old_left = 0.0
            Ex_old_right = 0.0
            
            energy_list = []
            
            start_time = time.time()
            for n in range(1, total_time_steps + 1):
                
                # Hy update (first K-1 points)
                Hy[:-1] = Hy[:-1] - Db[:-1] * (Ex[1:] - Ex[:-1])
                # Ex update (from 1 to end-1)
                Ex[1:] = Ex[1:] - Cb[1:] * (Hy[1:] - Hy[:-1])
                # source
                Ex[source_pos] += np.exp(-0.5 * ((n - t0) / width)**2)
                
                # Mur ABC (1st order) - use interior values
                left_interior = Ex[1]
                right_interior = Ex[-2]
                mur_coef = (Sc_local - 1.0) / (Sc_local + 1.0)
                Ex[0] = left_interior + mur_coef * (left_interior - Ex_old_left)
                Ex_old_left = left_interior

                Ex[-1] = right_interior + mur_coef * (right_interior - Ex_old_right)
                Ex_old_right = right_interior
                
                # energy diagnostic (sampled every 5 steps)
                if n % 5 == 0:
                    energy = 0.5 * (EPS_0 * eps_r * Ex**2 + MU_0 * mu_r * Hy**2)
                    total_energy = energy.sum()
                    energy_list.append(total_energy)
                
                if n % 5 == 0:
                    line_fdtd.set_ydata(Ex)
                    time_text.set_text(f'Time Step: {n}/{total_time_steps}')
                    plot_placeholder.pyplot(fig_fdtd)
                    # progress update
                    try:
                        progress_bar.progress(int(100 * n / total_time_steps))
                        status_text.text(f"Simulating... step {n}/{total_time_steps}")
                    except Exception:
                        pass

            end_time = time.time()
            st.success(f"FDTD simulation complete in {end_time - start_time:.2f} seconds!")
            plt.close(fig_fdtd)

            # cleanup UI
            status_text.empty()
            progress_bar.empty()
            
            # energy plot
            energy_plot_placeholder.subheader("Total Field Energy")
            energy_fig, ax_energy = plt.subplots(figsize=(10, 2))
            ax_energy.plot(energy_list)
            ax_energy.set_xlabel("Time (snapshot)")
            ax_energy.set_ylabel("Total Energy")
            ax_energy.grid(True)
            energy_plot_placeholder.pyplot(energy_fig)
            plt.close(energy_fig)
            
        else:
             plot_placeholder.info("Click the 'Run 1D FDTD Simulation' button to start.")
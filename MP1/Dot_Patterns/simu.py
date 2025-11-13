import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# ==============================
# Parameter
# ==============================

W = 600
H = 450

NX = 10
NY = 10

# Projektor & Kamera Parameter
f_p = 400.0     # Projektor-Brennweite (px)
f_c = 400.0     # Kamera-Brennweite (px)
cx_p, cy_p = W/2, H/2
cx_c, cy_c = W/2, H/2

BASELINE = 50.0  # mm (Seitlicher Abstand)

# Startabstand Z der Leinwand
Z_START = 100.0
Z_MIN = 50.0
Z_MAX = 400.0

# ==============================
# Lokale 10×10 Musterkoordinaten im Projektor-Bild
# ==============================

px = (np.arange(NX) + 0.5) * W / NX
py = (np.arange(NY) + 0.5) * H / NY
Px, Py = np.meshgrid(px, py)

# ==============================
# Funktionen
# ==============================

def projector_to_world(Z):
    """
    Rechnet die Punktkoordinaten des Projektors (Px,Py) in Weltkoordinaten,
    abhängig vom Abstand Z der Leinwand.
    """
    X = (Px - cx_p) * Z / f_p
    Y = (Py - cy_p) * Z / f_p
    Zs = np.full_like(X, Z)
    return X, Y, Zs


def world_to_camera(X, Y, Z):
    """
    Pinhole-Projektion Kamera.
    Kamera liegt BASELINE seitlich versetzt.
    """
    Xc = X - BASELINE
    Yc = Y
    Zc = Z

    u = f_c * Xc / Zc + cx_c
    v = f_c * Yc / Zc + cy_c
    return u, v


# ==============================
# Plots vorbereiten
# ==============================

plt.rcParams["figure.figsize"] = (10, 5)
fig, (ax_proj, ax_cam) = plt.subplots(1, 2)

# Projektor-Ansicht
ax_proj.set_title("Projektor-Sicht")
ax_proj.set_xlim(0, W)
ax_proj.set_ylim(H, 0)
ax_proj.set_aspect("equal")

proj_scatter = ax_proj.scatter(Px, Py, s=20)

# Kamera-Ansicht
ax_cam.set_title("Kamera-Sicht")
ax_cam.set_xlim(0, W)
ax_cam.set_ylim(H, 0)
ax_cam.set_aspect("equal")

# Startprojection
Xw, Yw, Zw = projector_to_world(Z_START)
u0, v0 = world_to_camera(Xw, Yw, Zw)
cam_scatter = ax_cam.scatter(u0, v0, s=20)

plt.subplots_adjust(bottom=0.25)

# ==============================
# Slider
# ==============================

ax_slider = plt.axes([0.15, 0.1, 0.7, 0.05])
z_slider = Slider(ax_slider, "Z [mm]", Z_MIN, Z_MAX, valinit=Z_START)

def update(val):
    Z = z_slider.val

    Xw, Yw, Zw = projector_to_world(Z)
    u, v = world_to_camera(Xw, Yw, Zw)

    cam_scatter.set_offsets(np.c_[u.ravel(), v.ravel()])
    ax_cam.set_title(f"Kamera-Sicht (Z = {Z:.1f} mm)")

    fig.canvas.draw_idle()

z_slider.on_changed(update)

plt.show()

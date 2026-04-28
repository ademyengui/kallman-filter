"""
TP 3 & 4 - Filtre de Kalman Etendu (FKE) pour la poursuite d'une source mobile
Part D : Simulations
RT3 - INSAT
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
# PARAMETRES DU PROBLEME
# ============================================================
np.random.seed(50)          # equivalent de randn('seed', 50)

Ts   = 1.0                  # periode d'echantillonnage (s)
N    = 500                  # horizon de simulation
c    = 3e8                  # celerite de la lumiere (m/s)
sig_b = 2.0                 # ecart-type acceleration (m/s^2)
sig_v = 1e-6                # ecart-type bruit capteurs

# Positions des 3 capteurs
p1 = np.array([-1500.0,  1500.0])
p2 = np.array([10000.0,  3000.0])
p3 = np.array([15000.0, -1000.0])
sensors = [p1, p2, p3]

# ============================================================
# MATRICES DU MODELE D'ETAT  (C.1 / C.3)
# z(n) = [x1, x2, s1, s2]^T   (4x1)
# ============================================================
I2 = np.eye(2)
Z2 = np.zeros((2, 2))

# Matrice de transition A (4x4)
A = np.block([[I2, Ts * I2],
              [Z2,      I2]])

# Covariance du bruit de process  Qu (4x4)
Qu = sig_b**2 * np.block([
    [(Ts**4 / 4) * I2, (Ts**3 / 2) * I2],
    [(Ts**3 / 2) * I2,       Ts**2  * I2]
])

# Covariance du bruit de mesure  Qv (3x3)
Qv = (sig_v**2) * np.eye(len(sensors))

# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def g(x_pos):
    """Fonction d'observation non lineaire : TOA pour chaque capteur."""
    return np.array([np.linalg.norm(x_pos - pi) / c for pi in sensors])


def H_jacobian(z_pred):
    """Jacobien de g par rapport a z, evalue en z_pred  (3x4)."""
    x_pos = z_pred[:2]
    rows = []
    for pi in sensors:
        diff = x_pos - pi
        dist = np.linalg.norm(diff)
        if dist < 1e-12:
            dist = 1e-12
        hi = np.concatenate([diff / (c * dist), [0.0, 0.0]])  # (4,)
        rows.append(hi)
    return np.array(rows)   # (3x4)


# ============================================================
# D.1 - GENERATION DE LA VRAIE TRAJECTOIRE
# ============================================================
z_true = np.zeros((4, N + 1))
z_true[:, 0] = [1000.0, 1000.0, 0.0, 0.0]

for n in range(1, N + 1):
    b = sig_b * np.random.randn(2)
    x_prev = z_true[:2, n - 1]
    s_prev = z_true[2:, n - 1]
    z_true[:2, n] = x_prev + Ts * s_prev + (Ts**2 / 2) * b
    z_true[2:, n] = s_prev + Ts * b

# ============================================================
# D.2 - GENERATION DES OBSERVATIONS
# ============================================================
Y = np.zeros((3, N + 1))
for n in range(N + 1):
    Y[:, n] = g(z_true[:2, n]) + sig_v * np.random.randn(3)


# ============================================================
# FONCTION FKE GENERIQUE
# ============================================================
def run_EKF(z_init, P_init, Y, A, Qu, Qv, sensors, c,
            use_nonlinear_pred=False):
    """
    Deroulement du Filtre de Kalman Etendu.
    use_nonlinear_pred : si True, utilise g(z_pred) pour l'obs predite (D.5)
                         sinon, utilise H(n) @ z_pred (linearise)
    Retourne : z_est (4xN+1), P_est list, ECM array, EQM array, Tr_P array
    """
    n_steps = Y.shape[1]
    z_est   = np.zeros((4, n_steps))
    z_est[:, 0] = z_init
    P       = P_init.copy()

    ECM_list = []
    EQM_list = []
    TrP_list = [np.trace(P)]
    cum_e = 0.0
    cum_e2 = 0.0

    for n in range(1, n_steps):
        # --- PREDICTION ---
        z_pred  = A @ z_est[:, n - 1]                         # Xpred
        P_pred  = A @ P @ A.T + Qu                            # Ppred

        H = H_jacobian(z_pred)                                # (3x4)

        if use_nonlinear_pred:
            obs_pred = g(z_pred[:2])                          # non lineaire
        else:
            obs_pred = H @ z_pred                             # lineaire

        F_pred  = H @ P_pred @ H.T + Qv                      # cov obs predite

        # --- FILTRAGE ---
        K       = P_pred @ H.T @ np.linalg.inv(F_pred)       # gain Kalman
        innov   = Y[:, n] - obs_pred
        z_upd   = z_pred + K @ innov                          # Xest
        P_upd   = P_pred - K @ H @ P_pred                    # Pest

        z_est[:, n] = z_upd
        P = P_upd

        TrP_list.append(np.trace(P))

        # Erreur de position
        e = np.linalg.norm(z_true[:2, n] - z_upd[:2])
        cum_e  += e
        cum_e2 += e**2
        ECM_list.append(cum_e  / n)
        EQM_list.append(cum_e2 / n)

    return z_est, np.array(TrP_list), np.array(ECM_list), np.array(EQM_list)


# ============================================================
# D.3 - DEROULEMENT DU FKE (initialisation standard)
# ============================================================
z0    = np.zeros(4)
P0    = np.eye(4)

z_est, TrP, ECM, EQM = run_EKF(z0, P0, Y, A, Qu, Qv, sensors, c)

# ============================================================
# FIGURE 1 : Trajectoires vraie vs estimee  (D.3)
# ============================================================
fig1, ax = plt.subplots(figsize=(9, 7))
ax.plot(z_true[0, :], z_true[1, :], 'o-b', markersize=2,
        linewidth=1.2, label='Vraie trajectoire')
ax.plot(z_est[0,  :], z_est[1,  :], '.-r', markersize=2,
        linewidth=1.0, label='Trajectoire estimee (FKE)')
for i, pi in enumerate(sensors):
    ax.plot(*pi, 'k^', markersize=9)
    ax.annotate(f'S{i+1}', pi, textcoords="offset points",
                xytext=(5, 5), fontsize=9)
ax.set_title('D.3 – Trajectoires vraie et estimee', fontsize=13)
ax.set_xlabel('x1 (m)'); ax.set_ylabel('x2 (m)')
ax.legend(); ax.grid(True, alpha=0.4)
fig1.tight_layout()
fig1.savefig('outputs/D3_trajectoires.png', dpi=150)
plt.close(fig1)

# ============================================================
# FIGURE 2 : ECM et Tr(P)  (D.4)
# ============================================================
iters = np.arange(1, N + 1)
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(iters, ECM, 'b', linewidth=1.5)
ax1.set_title('D.4 – Ecart Moyen Cumule ECM(n)', fontsize=12)
ax1.set_ylabel('ECM (m)'); ax1.grid(True, alpha=0.4)

ax2.plot(iters, TrP[1:], 'g', linewidth=1.5)
ax2.set_title('D.4 – Trace de P̂(n|n)', fontsize=12)
ax2.set_xlabel('Iteration n'); ax2.set_ylabel('Tr(P̂)')
ax2.grid(True, alpha=0.4)
fig2.tight_layout()
fig2.savefig('outputs/D4_ECM_TrP.png', dpi=150)
plt.close(fig2)

# ============================================================
# D.5 - Observation predite NON LINEAIRE  g(z_pred)
# ============================================================
z_est5, TrP5, ECM5, EQM5 = run_EKF(z0, P0, Y, A, Qu, Qv, sensors, c,
                                     use_nonlinear_pred=True)

fig5, ax = plt.subplots(figsize=(9, 7))
ax.plot(z_true[0, :], z_true[1, :], 'o-b', markersize=2, label='Vraie')
ax.plot(z_est[0,  :], z_est[1,  :], '.-r', markersize=2,
        label='FKE (obs lineaire)')
ax.plot(z_est5[0, :], z_est5[1, :], '.-m', markersize=2,
        label='FKE (obs non lineaire g(z_pred))')
ax.set_title('D.5 – Comparaison obs predite lineaire vs non lineaire',
             fontsize=12)
ax.set_xlabel('x1 (m)'); ax.set_ylabel('x2 (m)')
ax.legend(); ax.grid(True, alpha=0.4)
fig5.tight_layout()
fig5.savefig('outputs/D5_obs_nonlineaire.png', dpi=150)
plt.close(fig5)

# ============================================================
# D.6 - Initialisation LOIN de l'origine  (EQM)
# ============================================================
z0_far = np.array([8000.0, 8000.0, 5.0, 5.0])
P0_far = np.eye(4)

z_est6, TrP6, ECM6, EQM6 = run_EKF(z0_far, P0_far, Y, A, Qu, Qv,
                                     sensors, c)

fig6, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(z_true[0, :], z_true[1, :], 'o-b', markersize=2, label='Vraie')
axes[0].plot(z_est[0,  :], z_est[1,  :], '.-r', markersize=2,
             label='Init z0=[0,0,0,0]')
axes[0].plot(z_est6[0, :], z_est6[1, :], '.-g', markersize=2,
             label=f'Init z0={z0_far[:2]}')
axes[0].set_title('D.6 – Effet de l\'initialisation (trajectoires)')
axes[0].set_xlabel('x1 (m)'); axes[0].set_ylabel('x2 (m)')
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.4)

axes[1].plot(iters, EQM,  'r', linewidth=1.5, label='Init proche')
axes[1].plot(iters, EQM6, 'g', linewidth=1.5, label='Init lointaine')
axes[1].set_title('D.6 – EQM(n) selon l\'initialisation')
axes[1].set_xlabel('Iteration n'); axes[1].set_ylabel('EQM (m²)')
axes[1].legend(); axes[1].grid(True, alpha=0.4)
axes[1].set_yscale('log')
fig6.tight_layout()
fig6.savefig('outputs/D6_init_lointaine.png', dpi=150)
plt.close(fig6)

# ============================================================
# D.7 - Effet de P0  (meme z0_init, plusieurs P0)
# ============================================================
P0_list = [1e-2 * np.eye(4), np.eye(4), 1e4 * np.eye(4)]
labels  = ['P0 = 0.01·I', 'P0 = I', 'P0 = 10000·I']
colors  = ['purple', 'orange', 'cyan']

fig7, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(z_true[0, :], z_true[1, :], 'o-b', markersize=2,
         label='Vraie', zorder=5)
for P0i, lab, col in zip(P0_list, labels, colors):
    ze, _, ecm_i, _ = run_EKF(z0, P0i, Y, A, Qu, Qv, sensors, c)
    ax1.plot(ze[0, :], ze[1, :], '-', color=col, linewidth=1, label=lab)
    ax2.plot(iters, ecm_i, color=col, linewidth=1.5, label=lab)
ax1.set_title('D.7 – Effet de P̂(0|0) sur la trajectoire')
ax1.set_xlabel('x1 (m)'); ax1.set_ylabel('x2 (m)')
ax1.legend(fontsize=8); ax1.grid(True, alpha=0.4)
ax2.set_title('D.7 – ECM selon P̂(0|0)')
ax2.set_xlabel('Iteration n'); ax2.set_ylabel('ECM (m)')
ax2.legend(); ax2.grid(True, alpha=0.4)
fig7.tight_layout()
fig7.savefig('outputs/D7_effet_P0.png', dpi=150)
plt.close(fig7)

# ============================================================
# D.9 - Robustesse : mauvais parametres dans le FKE
# ============================================================
# Cas 1 : Ts errone
Ts_wrong = 0.5
A_wrong  = np.block([[I2, Ts_wrong * I2], [Z2, I2]])
Qu_wrong = sig_b**2 * np.block([
    [(Ts_wrong**4/4)*I2, (Ts_wrong**3/2)*I2],
    [(Ts_wrong**3/2)*I2,  Ts_wrong**2   *I2]
])
ze_Ts, _, ecm_Ts, _ = run_EKF(z0, P0, Y, A_wrong, Qu_wrong, Qv,
                                sensors, c)

# Cas 2 : sigma_b erronee
sig_b2 = 20.0
Qu_sb  = sig_b2**2 * np.block([
    [(Ts**4/4)*I2, (Ts**3/2)*I2],
    [(Ts**3/2)*I2,  Ts**2   *I2]
])
ze_sb, _, ecm_sb, _ = run_EKF(z0, P0, Y, A, Qu_sb, Qv, sensors, c)

# Cas 3 : sigma_v erronee
sig_v2  = 1e-4
Qv_sv   = (sig_v2**2) * np.eye(3)
ze_sv, _, ecm_sv, _ = run_EKF(z0, P0, Y, A, Qu, Qv_sv, sensors, c)

fig9, ax = plt.subplots(figsize=(10, 6))
ax.plot(iters, ECM,    'b',  linewidth=1.5, label='Paramètres corrects')
ax.plot(iters, ecm_Ts, 'r',  linewidth=1.2, label=f"T's={Ts_wrong} (≠{Ts})")
ax.plot(iters, ecm_sb, 'g',  linewidth=1.2, label=f"σ'b={sig_b2} (≠{sig_b})")
ax.plot(iters, ecm_sv, 'm',  linewidth=1.2, label=f"σ'v={sig_v2} (≠{sig_v})")
ax.set_title('D.9 – Robustesse : ECM avec paramètres erronés', fontsize=12)
ax.set_xlabel('Iteration n'); ax.set_ylabel('ECM (m)')
ax.legend(); ax.grid(True, alpha=0.4)
fig9.tight_layout()
fig9.savefig('outputs/D9_robustesse.png', dpi=150)
plt.close(fig9)

# ============================================================
# D.10 - Ajout de capteurs supplementaires
# ============================================================
def run_EKF_nsensors(sensor_list, Y_full, z_init, P_init):
    """FKE generique avec n capteurs quelconques."""
    ns   = len(sensor_list)
    Qv_n = (sig_v**2) * np.eye(ns)

    def g_n(xp):
        return np.array([np.linalg.norm(xp - pi) / c for pi in sensor_list])

    def H_n(z_pred):
        xp = z_pred[:2]
        rows = []
        for pi in sensor_list:
            d = np.linalg.norm(xp - pi)
            d = max(d, 1e-12)
            rows.append(np.concatenate([(xp - pi) / (c * d), [0., 0.]]))
        return np.array(rows)

    z_e = np.zeros((4, N + 1)); z_e[:, 0] = z_init
    P   = P_init.copy()
    ecm_list = []; cum_e = 0.
    for n in range(1, N + 1):
        zp   = A @ z_e[:, n - 1]
        Pp   = A @ P @ A.T + Qu
        Hn   = H_n(zp)
        op   = g_n(zp[:2])
        Fp   = Hn @ Pp @ Hn.T + Qv_n
        K    = Pp @ Hn.T @ np.linalg.inv(Fp)
        z_e[:, n] = zp + K @ (Y_full[:ns, n] - op)
        P    = Pp - K @ Hn @ Pp
        cum_e += np.linalg.norm(z_true[:2, n] - z_e[:2, n])
        ecm_list.append(cum_e / n)
    return z_e, np.array(ecm_list)

# Ajouter 2 capteurs supplementaires
p4 = np.array([5000.0, -2000.0])
p5 = np.array([0.0,    8000.0])

# Regener les observations pour 5 capteurs
sensors5 = sensors + [p4, p5]
Y5 = np.zeros((5, N + 1))
for n in range(N + 1):
    Y5[:, n] = np.array([np.linalg.norm(z_true[:2, n] - pi) / c
                         for pi in sensors5]) + sig_v * np.random.randn(5)

ze_3s, ecm_3s = run_EKF_nsensors(sensors,  Y5, z0, P0)
ze_5s, ecm_5s = run_EKF_nsensors(sensors5, Y5, z0, P0)

fig10, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(z_true[0, :], z_true[1, :], 'o-b', markersize=2, label='Vraie')
ax1.plot(ze_3s[0, :], ze_3s[1, :], '.-r', markersize=2, label='3 capteurs')
ax1.plot(ze_5s[0, :], ze_5s[1, :], '.-g', markersize=2, label='5 capteurs')
ax1.set_title('D.10 – Trajectoires (3 vs 5 capteurs)')
ax1.set_xlabel('x1 (m)'); ax1.set_ylabel('x2 (m)')
ax1.legend(fontsize=8); ax1.grid(True, alpha=0.4)

ax2.plot(iters, ecm_3s, 'r', linewidth=1.5, label='3 capteurs')
ax2.plot(iters, ecm_5s, 'g', linewidth=1.5, label='5 capteurs')
ax2.set_title('D.10 – ECM(n) : 3 vs 5 capteurs')
ax2.set_xlabel('Iteration n'); ax2.set_ylabel('ECM (m)')
ax2.legend(); ax2.grid(True, alpha=0.4)
fig10.tight_layout()
fig10.savefig('outputs/D10_capteurs_supplementaires.png',
              dpi=150)
plt.close(fig10)

print("✅ Toutes les simulations terminees.")
print("   Fichiers PNG generes dans outputs/")

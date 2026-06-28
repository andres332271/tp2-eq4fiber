"""Ejercicio 1, puntos 4-5: N_TAPS del BCDE y costo computacional TD vs FD.

Punto 4a — N_TAPS vs L:
  NTAPS = 1.1·fs·BR·(L·D)·λ²/c  ∝  L  →  crece LINEALMENTE con L.

Punto 4b — N_TAPS vs BR:
  fs = N·BR  →  NTAPS ∝ N·BR²·L·D·λ²/c  →  crece CUADRÁTICAMENTE con BR.

Punto 5 — Cruce TD vs FD:
  C_TD = 4·N²  vs  C_FD = 4·N·(3·log₂N + 5) + 1000
  Para N grande, log₂N crece lentamente → C_FD/C_TD → 0: FD siempre gana
  asintóticamente. El cruce se encuentra numéricamente.
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import ntaps_bcde, D, LAMBDA0, C

SCRIPT = 'ej1_ntaps'


def c_td(N): return 4 * N**2
def c_fd(N): return 4 * N * (3*np.log2(np.maximum(N, 2)) + 5) + 1000


def find_crossover(N_arr):
    diff = c_td(N_arr) - c_fd(N_arr)
    idx = np.where(np.diff(np.sign(diff)))[0]
    if not len(idx):
        return None
    i = idx[0]
    N0, N1, d0, d1 = N_arr[i], N_arr[i+1], diff[i], diff[i+1]
    return N0 - d0*(N1-N0)/(d1-d0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',     default=None)
    p.add_argument('--no-show', action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    N_os   = 4
    BR_ref = 120e9
    L_ref  = 120e3
    fs_ref = N_os * BR_ref

    # --- Punto 4a: N_TAPS vs L ---
    L_vals   = np.linspace(10e3, 300e3, 300)
    ntaps_L  = np.array([ntaps_bcde(L, BR_ref, fs_ref) for L in L_vals])

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(L_vals/1e3, ntaps_L)
    ax1.set_xlabel('Longitud de fibra L [km]')
    ax1.set_ylabel('N_TAPS')
    ax1.set_title(f'N_TAPS del BCDE vs L  (BR = {BR_ref/1e9:.0f} Gbaud, N = {N_os})')
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'ntaps_vs_L.png'), dpi=150)
    np.savetxt(os.path.join(out_dir, 'ntaps_vs_L.csv'),
               np.column_stack([L_vals/1e3, ntaps_L]),
               delimiter=',', header='L_km,NTAPS', comments='')

    # --- Punto 4b: N_TAPS vs BR ---
    BR_vals  = np.linspace(10e9, 400e9, 300)
    ntaps_BR = np.array([ntaps_bcde(L_ref, BR, N_os*BR) for BR in BR_vals])

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(BR_vals/1e9, ntaps_BR)
    ax2.set_xlabel('Baud Rate [Gbaud]')
    ax2.set_ylabel('N_TAPS')
    ax2.set_title(f'N_TAPS del BCDE vs BR  (L = {L_ref/1e3:.0f} km, N = {N_os})')
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'ntaps_vs_BR.png'), dpi=150)
    np.savetxt(os.path.join(out_dir, 'ntaps_vs_BR.csv'),
               np.column_stack([BR_vals/1e9, ntaps_BR]),
               delimiter=',', header='BR_Gbaud,NTAPS', comments='')

    # --- Punto 5: C_TD vs C_FD ---
    N_arr   = np.arange(1, 5001, dtype=float)
    ctd     = c_td(N_arr)
    cfd     = c_fd(N_arr)
    N_cross = find_crossover(N_arr)

    fig3, ax3 = plt.subplots(figsize=(9, 6))
    ax3.semilogy(N_arr, ctd, label=r'$C_{TD} = 4N^2$')
    ax3.semilogy(N_arr, cfd, label=r'$C_{FD} = 4N(3\log_2 N+5)+1000$')
    if N_cross is not None:
        ax3.axvline(N_cross, color='r', ls='--', label=f'Cruce ≈ {N_cross:.0f} taps')
        ax3.set_xlim([1, N_cross * 4])
        print(f'Punto de cruce TD/FD: N_TAPS ≈ {N_cross:.0f}')
    ax3.set_xlabel('N_TAPS')
    ax3.set_ylabel('Multiplicaciones')
    ax3.set_title('Costo computacional: TD vs FD')
    ax3.legend(); ax3.grid(True, which='both')
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, 'cost_TD_vs_FD.png'), dpi=150)
    np.savetxt(os.path.join(out_dir, 'cost_TD_vs_FD.csv'),
               np.column_stack([N_arr, ctd, cfd]),
               delimiter=',', header='NTAPS,C_TD,C_FD', comments='')

    # Umbrales de L y BR donde FD comienza a convenir
    summary = f'D={D} s/m2\nlambda0={LAMBDA0} m\nc={C} m/s\n'
    summary += f'N_os={N_os}\nBR_ref={BR_ref/1e9:.0f} Gbaud\nL_ref={L_ref/1e3:.0f} km\n'
    if N_cross is not None:
        L_break_arr = np.linspace(1e3, 500e3, 2000)
        nt_L_arr    = np.array([ntaps_bcde(L, BR_ref, fs_ref) for L in L_break_arr])
        idx_L       = np.searchsorted(nt_L_arr, N_cross)
        L_break     = L_break_arr[min(idx_L, len(L_break_arr)-1)]

        BR_break_arr = np.linspace(1e9, 500e9, 2000)
        nt_BR_arr    = np.array([ntaps_bcde(L_ref, BR, N_os*BR) for BR in BR_break_arr])
        idx_BR       = np.searchsorted(nt_BR_arr, N_cross)
        BR_break     = BR_break_arr[min(idx_BR, len(BR_break_arr)-1)]

        print(f'FD conviene para:')
        print(f'  L  > {L_break/1e3:.1f} km   (a BR = {BR_ref/1e9:.0f} Gbaud)')
        print(f'  BR > {BR_break/1e9:.1f} Gbaud  (a L = {L_ref/1e3:.0f} km)')

        summary += f'N_cross={N_cross:.1f} taps\n'
        summary += f'L_break={L_break/1e3:.1f} km\nBR_break={BR_break/1e9:.1f} Gbaud\n'

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(summary)

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

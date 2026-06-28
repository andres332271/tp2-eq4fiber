"""Ejercicio 1, puntos 1-2: fase de la respuesta en frecuencia del canal CD.

Punto 1 — Conclusión analítica:
  φ(f, L) = (β₂/2)·L·(2πf)²  →  la fase escala LINEALMENTE con L.
  Duplicar L duplica la curvatura de fase en todo el espectro.

Punto 2 — Conclusión analítica:
  La respuesta del canal no depende de BR (es propiedad de la fibra).
  Pero la señal ocupa [-BR/2, +BR/2]: a mayor BR, la señal abarca una
  región espectral más dispersiva. La fase en el borde de banda
  φ(BR/2) ∝ BR²  →  la distorsión acumulada crece cuadráticamente con BR.
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fftfreq, fftshift

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import beta2_from_D, cd_phase_response, D, LAMBDA0, C

SCRIPT = 'ej1_phase'


def save_csv(path, cols):
    """cols: dict {header: array}"""
    header = ','.join(cols.keys())
    data = np.column_stack(list(cols.values()))
    np.savetxt(path, data, delimiter=',', header=header, comments='')


def plot_sweep_L(beta2, L_vals, BR_ref, N, out_dir):
    fs = N * BR_ref
    f = fftshift(fftfreq(8192, d=1/fs))
    fig, ax = plt.subplots(figsize=(9, 5))
    cols = {'f_GHz': f/1e9}
    for L in L_vals:
        phi = cd_phase_response(f, beta2, L)
        lbl = f'L = {L/1e3:.0f} km'
        ax.plot(f/1e9, phi, label=lbl)
        cols[lbl.replace(' ', '_')] = phi
    ax.axvline( BR_ref/2/1e9, color='k', ls='--', lw=0.8, label='±BR/2')
    ax.axvline(-BR_ref/2/1e9, color='k', ls='--', lw=0.8)
    ax.set_xlabel('Frecuencia [GHz]')
    ax.set_ylabel('Fase [rad]')
    ax.set_title(f'Respuesta de fase de la CD — barrido de L  (BR = {BR_ref/1e9:.0f} Gbaud)')
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'phase_L_sweep.png'), dpi=150)
    save_csv(os.path.join(out_dir, 'phase_L_sweep.csv'), cols)
    return fig


def plot_sweep_BR(beta2, BR_vals, L_ref, N, out_dir):
    fs_max = N * max(BR_vals)
    f = fftshift(fftfreq(8192, d=1/fs_max))
    fig, ax = plt.subplots(figsize=(9, 5))
    cols = {'f_GHz': f/1e9}
    lws = np.linspace(3.5, 0.8, len(BR_vals))
    for BR, lw in zip(BR_vals, lws):
        phi = cd_phase_response(f, beta2, L_ref)
        mask = np.abs(f) <= BR/2
        lbl = f'BR = {BR/1e9:.0f} Gbaud'
        ax.plot(f/1e9, np.where(mask, phi, np.nan), lw=lw, label=lbl)
        cols[lbl.replace(' ', '_')] = phi  # sin máscara → sin NaN en CSV
    ax.set_xlabel('Frecuencia [GHz]')
    ax.set_ylabel('Fase [rad]')
    ax.set_title(f'Respuesta de fase de la CD — barrido de BR  (L = {L_ref/1e3:.0f} km)')
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'phase_BR_sweep.png'), dpi=150)
    save_csv(os.path.join(out_dir, 'phase_BR_sweep.csv'), cols)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', default=None)
    p.add_argument('--no-show', action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    beta2  = beta2_from_D()
    BR_ref = 120e9
    L_ref  = 120e3
    N      = 4

    L_vals  = [20e3, 60e3, 120e3, 200e3]
    BR_vals = [32e9, 64e9, 120e9, 200e9]

    plot_sweep_L(beta2, L_vals, BR_ref, N, out_dir)
    plot_sweep_BR(beta2, BR_vals, L_ref, N, out_dir)

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'D={D} s/m2\nlambda0={LAMBDA0} m\nc={C} m/s\nbeta2={beta2:.6e} s2/m\n')
        f.write(f'L_vals_km={[v/1e3 for v in L_vals]}\n')
        f.write(f'BR_vals_Gbaud={[v/1e9 for v in BR_vals]}\n')
        f.write(f'L_ref_km={L_ref/1e3}\nBR_ref_Gbaud={BR_ref/1e9}\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

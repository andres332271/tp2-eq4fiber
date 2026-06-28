"""Ejercicio 1, punto 3: BER vs Eb/N0 para distintos L con BCDE activo.

Resultado esperado:
  Con BCDE activo la dispersión cromática queda completamente compensada.
  Todas las curvas de BER (para distintos L) deben colapsar sobre la curva
  teórica sin fibra, demostrando que la CD es un fenómeno reversible:
  no introduce ruido, solo distorsión de fase que el BCDE invierte exactamente.
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import (beta2_from_D, cd_apply, qammod, root_raised_cosine,
                        slicer, ber_theoretical, symbol_align)

SCRIPT = 'ej1_ber'


def run_simulation(M, L_m, BR, N, EbNo_db, num_sym, rolloff=0.1, h_taps=203, rng=None, bcde=True):
    if rng is None:
        rng = np.random.default_rng()
    fs = N * BR
    beta2 = beta2_from_D()

    # TX
    x_aux = rng.integers(0, M, num_sym)
    ak = qammod(x_aux, M)
    xup = np.zeros(num_sym * N, dtype=complex)
    xup[::N] = ak
    xup *= N
    h_rrc = root_raised_cosine(BR/2, fs, rolloff, h_taps)
    yup = lfilter(h_rrc, 1, xup)

    # Canal CD
    y_ch = cd_apply(yup, beta2, L_m, fs) if L_m > 0 else yup

    # Ruido AWGN (potencia calculada sobre la señal sin CD)
    k = np.log2(M)
    SNR_ch = 10**(EbNo_db/10) * k / N
    Pn = np.var(yup) / SNR_ch
    noise = np.sqrt(Pn/2) * (rng.standard_normal(len(yup)) + 1j*rng.standard_normal(len(yup)))
    rx = y_ch + noise

    # BCDE
    if bcde and L_m > 0:
        rx = cd_apply(rx, beta2, -L_m, fs)

    # MF + downsample: probar las N fases, tomar la de menor BER
    h_mf = np.conj(h_rrc[::-1])
    ymf = lfilter(h_mf, 1, rx)
    start_frac = len(ak) // 5   # descartar primer 20% (transitorio)

    best_ber = 1.0
    for phase in range(N):
        rx_d = ymf[phase::N]
        tx_a, rx_a = symbol_align(ak, rx_d)
        if len(tx_a) <= start_frac + 10:
            continue
        ak_hat = slicer(rx_a[start_frac:], M)
        n_err = np.sum(ak_hat != tx_a[start_frac:])
        ber = n_err / (len(ak_hat) * k)
        if ber < best_ber:
            best_ber = ber
    return best_ber


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--L_km',      nargs='+', type=float, default=[0, 40, 80, 120])
    p.add_argument('--BR',        type=float, default=120e9)
    p.add_argument('--M',         type=int,   default=16)
    p.add_argument('--num_sym',   type=int,   default=20000)
    p.add_argument('--ebno_min',  type=float, default=4.0)
    p.add_argument('--ebno_max',  type=float, default=16.0)
    p.add_argument('--ebno_step', type=float, default=1.0)
    p.add_argument('--tag',       default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    N   = 4
    rng = np.random.default_rng(42)
    EbNo_range = np.arange(args.ebno_min, args.ebno_max + args.ebno_step/2, args.ebno_step)

    EbNo_fine = np.linspace(args.ebno_min, args.ebno_max, 300)
    ber_ref   = ber_theoretical(EbNo_fine, args.M)

    for bcde in [True, False]:
        suffix = 'bcde_on' if bcde else 'bcde_off'
        title_tag = 'BCDE activo' if bcde else 'sin BCDE'
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.semilogy(EbNo_fine, ber_ref, 'k--', lw=2, label='Teórica (sin fibra)')

        csv_cols = {'EbNo_dB': EbNo_range}
        for L_km in args.L_km:
            L_m = L_km * 1e3
            if bcde:
                lbl = 'Sin fibra (L=0)' if L_m == 0 else f'L = {L_km:.0f} km + BCDE'
            else:
                lbl = 'Sin fibra (L=0)' if L_m == 0 else f'L = {L_km:.0f} km (sin BCDE)'
            print(f'\nSimulando [{title_tag}] {lbl}...')
            bers = []
            for EbNo_db in EbNo_range:
                b = run_simulation(args.M, L_m, args.BR, N, EbNo_db, args.num_sym,
                                   rng=rng, bcde=bcde)
                bers.append(b)
                print(f'  Eb/N0 = {EbNo_db:.1f} dB  →  BER = {b:.2e}')
            bers_arr = np.array(bers, float)
            # BER=0 → NaN en el gráfico (escala log), pero se guarda el valor real en CSV
            ax.semilogy(EbNo_range, np.where(bers_arr > 0, bers_arr, np.nan),
                        'o-', ms=4, label=lbl)
            csv_cols[lbl.replace(' ', '_').replace('=', '').replace(',', '')] = bers

        ax.set_xlabel('Eb/N0 [dB]')
        ax.set_ylabel('BER')
        ax.set_title(f'BER vs Eb/N0 — {title_tag}  (QAM-{args.M}, BR = {args.BR/1e9:.0f} Gbaud)')
        ax.legend(); ax.grid(True, which='both')
        ax.set_ylim([1e-5, 1])
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'ber_vs_ebno_{suffix}.png'), dpi=150)

        max_len = max(len(v) for v in csv_cols.values())
        header  = ','.join(csv_cols.keys())
        padded  = [np.pad(np.array(v, float), (0, max_len - len(v)), constant_values=np.nan)
                   for v in csv_cols.values()]
        np.savetxt(os.path.join(out_dir, f'ber_vs_ebno_{suffix}.csv'),
                   np.column_stack(padded), delimiter=',', header=header, comments='')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'M={args.M}\nBR={args.BR/1e9:.0f} Gbaud\nN={N}\n')
        f.write(f'num_sym={args.num_sym}\nL_km={args.L_km}\n')
        f.write(f'EbNo=[{args.ebno_min},{args.ebno_max}] step={args.ebno_step} dB\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

"""ej3_mimo_sop_sweep.py — Penalidad de SNR @ BER=1e-3 vs. f_SOP para FSE MIMO 2x2 CMA→DD QAM-16.

Ejercicio 3: canal = rotación de SOP dependiente del tiempo entre polarizaciones
H y V (birrefringencia dinámica, sin CD ni PMD). El receptor es un FSE MIMO 2x2
que converge vía CMA y conmuta a DD en un instante configurable (misma
arquitectura que ej2_fse_sweep.py, extendida a 2 polarizaciones con 4 filtros
heq_00/01/10/11).

El ecualizador ciego (CMA) puede converger con las dos salidas físicas
permutadas (rama 0 <-> V en vez de H) y con una rotación de fase fija múltiplo
de 90° (ambigüedad de la constelación QAM cuadrada). Antes de medir BER se
resuelve esa ambigüedad correlacionando cada salida contra ambos TX y probando
las 4 rotaciones posibles (ver resolve_and_ber_mimo).

Uso:
  python src/ej3_mimo_sop_sweep.py --tag ej3 --no-show
"""
import argparse, os, sys, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, firwin
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import (qammod, root_raised_cosine, slicer, symbol_align,
                        ber_theoretical, compute_rcma, find_penalty, sop_rotate)

SCRIPT = 'ej3_mimo_sop_sweep'


# ── Señal ──────────────────────────────────────────────────────────────────────
def _front_end(rx1, Nch, N, agc_target):
    """Antialias + downsample Nch→N + AGC (idéntico a ej2_fse_sweep.gen_rx_signal)."""
    h_aa = firwin(14, 0.9 / Nch)
    rx_aa = lfilter(h_aa, 1, rx1)
    dec_factor = Nch // N
    rxch = rx_aa[4::dec_factor]
    rx_norm = rxch * (agc_target / np.std(rxch))
    return rx_norm[1:]


def gen_rx_signal_mimo(L, BR, Nch, N, M, EbNo, rolloff, rrc_span, agc_target,
                        f_sop, seed):
    """Genera las dos señales (H, V) después de AGC, listas para el FSE MIMO.

    Canal: rotación de SOP dependiente del tiempo (sop_rotate), sin CD ni PMD.
    Retorna: (ak_tx_h, ak_tx_v, i_eq_h, i_eq_v)
    """
    rng = np.random.default_rng(seed)
    fch = Nch * BR
    k = np.log2(M)

    decsymbs_h = rng.integers(0, M, L)
    decsymbs_v = rng.integers(0, M, L)
    ak_tx_h = qammod(decsymbs_h, M)
    ak_tx_v = qammod(decsymbs_v, M)

    xup_h = np.zeros(L * Nch, dtype=complex); xup_h[::Nch] = ak_tx_h
    xup_v = np.zeros(L * Nch, dtype=complex); xup_v[::Nch] = ak_tx_v

    rrc_taps = rrc_span * Nch + 1
    hrc = root_raised_cosine(BR/2, fch, rolloff, rrc_taps)
    yup_h = lfilter(hrc, 1, xup_h)
    yup_v = lfilter(hrc, 1, xup_v)

    # Canal: rotación de SOP
    ych_h, ych_v = sop_rotate(yup_h, yup_v, f_sop, fch)

    # AWGN independiente por rama (mismo criterio de SNR que ej2_fse_sweep)
    SNR_dB = EbNo - 10*np.log10(Nch) + 10*np.log10(k)
    Pn_h = np.var(ych_h) / 10**(SNR_dB / 10)
    Pn_v = np.var(ych_v) / 10**(SNR_dB / 10)
    rx_h = ych_h + np.sqrt(Pn_h/2) * (rng.standard_normal(len(ych_h))
                                       + 1j*rng.standard_normal(len(ych_h)))
    rx_v = ych_v + np.sqrt(Pn_v/2) * (rng.standard_normal(len(ych_v))
                                       + 1j*rng.standard_normal(len(ych_v)))

    i_eq_h = _front_end(rx_h, Nch, N, agc_target)
    i_eq_v = _front_end(rx_v, Nch, N, agc_target)
    return ak_tx_h, ak_tx_v, i_eq_h, i_eq_v


# ── Fase CMA ───────────────────────────────────────────────────────────────────
def run_cma_mimo(i_eq_h, i_eq_v, N, ntaps, step_cma, cma_frac, leak, rcma_val,
                  y_log_h=None, y_log_v=None):
    """Ejecuta la fase CMA MIMO 2x2 hasta cma_end.
    y_log_h, y_log_v: arrays opcionales donde se loguea yffe_h/yffe_v por muestra
                       (para diagramas de ojo/constelación). No afectan el resultado si son None.
    Retorna: (heq_00, heq_01, heq_10, heq_11, buf_h, buf_v, cma_end)
    """
    Lrx = min(len(i_eq_h), len(i_eq_v))
    cma_end = int(cma_frac * Lrx)
    center = ntaps // 2

    heq_00 = np.zeros(ntaps, dtype=complex); heq_00[center] = 2.0
    heq_01 = np.zeros(ntaps, dtype=complex)
    heq_10 = np.zeros(ntaps, dtype=complex)
    heq_11 = np.zeros(ntaps, dtype=complex); heq_11[center] = 2.0
    buf_h = np.zeros(ntaps, dtype=complex)
    buf_v = np.zeros(ntaps, dtype=complex)

    for m in range(cma_end):
        buf_h[1:] = buf_h[:-1]; buf_h[0] = i_eq_h[m]
        buf_v[1:] = buf_v[:-1]; buf_v[0] = i_eq_v[m]
        yffe_h = np.dot(heq_00, buf_h) + np.dot(heq_01, buf_v)
        yffe_v = np.dot(heq_10, buf_h) + np.dot(heq_11, buf_v)
        if y_log_h is not None:
            y_log_h[m] = yffe_h
        if y_log_v is not None:
            y_log_v[m] = yffe_v
        if (m + 1) % N == 0:
            ek_h = -yffe_h * (abs(yffe_h) - rcma_val)
            ek_v = -yffe_v * (abs(yffe_v) - rcma_val)
            heq_00 = heq_00*(1 - step_cma*leak) + step_cma*ek_h*np.conj(buf_h)
            heq_01 = heq_01*(1 - step_cma*leak) + step_cma*ek_h*np.conj(buf_v)
            heq_10 = heq_10*(1 - step_cma*leak) + step_cma*ek_v*np.conj(buf_h)
            heq_11 = heq_11*(1 - step_cma*leak) + step_cma*ek_v*np.conj(buf_v)

    return heq_00, heq_01, heq_10, heq_11, buf_h.copy(), buf_v.copy(), cma_end


# ── Fase DD ────────────────────────────────────────────────────────────────────
def run_dd_mimo(i_eq_h, i_eq_v, N, ntaps, weights0, buf_h0, buf_v0, start_m,
                 step_dd, leak, M, y_log_h=None, y_log_v=None):
    """Ejecuta la fase DD MIMO desde start_m usando los pesos y buffers del CMA.
    y_log_h, y_log_v: arrays opcionales (índices absolutos desde start_m) donde
                       se loguea yffe_h/yffe_v por muestra. No afectan el resultado si son None.
    Retorna: (ak_hat_h, ak_hat_v) — decisiones del slicer en ambas ramas físicas.
    """
    heq_00, heq_01, heq_10, heq_11 = (w.copy() for w in weights0)
    buf_h, buf_v = buf_h0.copy(), buf_v0.copy()
    Lrx = min(len(i_eq_h), len(i_eq_v))
    n_sym = (Lrx - start_m + N - 1) // N
    ak_hat_h = np.zeros(n_sym, dtype=complex)
    ak_hat_v = np.zeros(n_sym, dtype=complex)
    idx = 0

    for m in range(start_m, Lrx):
        buf_h[1:] = buf_h[:-1]; buf_h[0] = i_eq_h[m]
        buf_v[1:] = buf_v[:-1]; buf_v[0] = i_eq_v[m]
        yffe_h = np.dot(heq_00, buf_h) + np.dot(heq_01, buf_v)
        yffe_v = np.dot(heq_10, buf_h) + np.dot(heq_11, buf_v)
        if y_log_h is not None:
            y_log_h[m] = yffe_h
        if y_log_v is not None:
            y_log_v[m] = yffe_v
        if (m + 1) % N == 0 and idx < n_sym:
            dec_h = slicer(np.atleast_1d(yffe_h), M)[0]
            dec_v = slicer(np.atleast_1d(yffe_v), M)[0]
            error_h = dec_h - yffe_h
            error_v = dec_v - yffe_v
            heq_00 = heq_00*(1 - step_dd*leak) + step_dd*error_h*np.conj(buf_h)
            heq_01 = heq_01*(1 - step_dd*leak) + step_dd*error_h*np.conj(buf_v)
            heq_10 = heq_10*(1 - step_dd*leak) + step_dd*error_v*np.conj(buf_h)
            heq_11 = heq_11*(1 - step_dd*leak) + step_dd*error_v*np.conj(buf_v)
            ak_hat_h[idx] = dec_h
            ak_hat_v[idx] = dec_v
            idx += 1

    return ak_hat_h[:idx], ak_hat_v[:idx]


# ── Resolución de ambigüedad + BER ─────────────────────────────────────────────
def resolve_and_ber_mimo(ak_tx_h, ak_tx_v, ak_hat_0, ak_hat_1, k, use_frac=0.25):
    """Resuelve la permutación H/V y la rotación de fase (múltiplo de 90°) que
    deja el CMA ciego, y calcula el BER promedio de las dos ramas físicas.

    Para cada salida física se prueban las 2 referencias TX posibles x las 4
    rotaciones {1, j, -1, -j} (simetrías del reticulado QAM cuadrado) y se
    conserva la combinación de menor SER, descartando el tramo transitorio
    inicial (use_frac) de la fase DD.
    """
    bers = []
    for ak_hat in (ak_hat_0, ak_hat_1):
        if len(ak_hat) < 20:
            bers.append(0.25)
            continue
        best_ser = None
        for ak_tx in (ak_tx_h, ak_tx_v):
            tx_a, rx_a = symbol_align(ak_tx, ak_hat)
            n = min(len(tx_a), len(rx_a))
            if n < 20:
                continue
            start = int(use_frac * n)
            tx_seg, rx_seg = tx_a[start:n], rx_a[start:n]
            denom = max(n - start, 1)
            for phase in (1, 1j, -1, -1j):
                ser = np.sum((rx_seg*phase) != tx_seg) / denom
                if best_ser is None or ser < best_ser:
                    best_ser = ser
        bers.append((best_ser if best_ser is not None else 0.25))
    return float(np.mean(bers)) / k


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',        type=float, default=128e9)
    p.add_argument('--L',         type=int,   default=20000,  help='Símbolos TX por polarización')
    p.add_argument('--N',         type=int,   default=2,      help='Sobremuestreo FSE')
    p.add_argument('--Nch',       type=int,   default=4,      help='Sobremuestreo TX/canal')
    p.add_argument('--M',         type=int,   default=16)
    p.add_argument('--rolloff',   type=float, default=0.1)
    p.add_argument('--rrc_span',  type=int,   default=10)
    p.add_argument('--agc_target',type=float, default=0.3)
    p.add_argument('--ntaps',     type=int,   default=63, help='Taps del FSE MIMO (fijo, no se barre)')
    p.add_argument('--step_cma',  type=float, default=2**-9, help='Paso LMS CMA')
    p.add_argument('--leak',      type=float, default=1e-4)
    p.add_argument('--cma_frac',  type=float, default=1/3)
    p.add_argument('--fsop_list', type=float, nargs='+',
                   default=[0., 20e3, 50e3, 100e3, 150e3, 200e3], help='f_SOP [Hz]')
    p.add_argument('--mu_pow_min',type=int,   default=-13, help='Mínimo log₂(µ_DD)')
    p.add_argument('--mu_pow_max',type=int,   default=-4,  help='Máximo log₂(µ_DD)')
    p.add_argument('--ebno_grid', type=float, nargs='+', default=[10., 12., 14., 16.])
    p.add_argument('--ber_target',type=float, default=1e-3)
    p.add_argument('--seed',      type=int,   default=42)
    p.add_argument('--tag',       type=str,   default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    k = np.log2(args.M)
    mu_pows    = list(range(args.mu_pow_min, args.mu_pow_max + 1))
    mu_dd_list = [2.0**pw for pw in mu_pows]
    fsop_list  = args.fsop_list
    ebno_grid  = args.ebno_grid

    # EbN0 teórico para BER=ber_target
    ebno_teo = brentq(lambda x: ber_theoretical(x, args.M) - args.ber_target, 5, 30)

    # RCMA
    rng0 = np.random.default_rng(args.seed)
    rcma_val = compute_rcma(qammod(rng0.integers(0, args.M, 5000), args.M))

    print(f'EbN0 teórico @ BER={args.ber_target:.0e}: {ebno_teo:.3f} dB')
    print(f'RCMA QAM-{args.M}: {rcma_val:.4f}')
    print(f'Sweep: {len(fsop_list)} f_SOP × {len(mu_pows)} µ × {len(ebno_grid)} EbN0')
    print(f'Total inner: {len(fsop_list)*len(mu_pows)*len(ebno_grid)} runs (CMA compartido)\n')

    ber_grid     = np.full((len(fsop_list), len(mu_pows), len(ebno_grid)), np.nan)
    penalty_grid = np.full((len(fsop_list), len(mu_pows)), np.nan)

    t0 = time.time()
    done = 0
    total = len(fsop_list) * len(mu_pows) * len(ebno_grid)

    for i_f, f_sop in enumerate(fsop_list):
        for i_e, ebno in enumerate(ebno_grid):
            # Señal compartida para todos los µ con este (f_SOP, EbN0)
            ak_tx_h, ak_tx_v, i_eq_h, i_eq_v = gen_rx_signal_mimo(
                args.L, args.BR, args.Nch, args.N, args.M, ebno,
                args.rolloff, args.rrc_span, args.agc_target, f_sop, args.seed
            )

            # CMA compartido para todos los µ con este (f_SOP, EbN0)
            heq_00, heq_01, heq_10, heq_11, buf_h, buf_v, cma_end = run_cma_mimo(
                i_eq_h, i_eq_v, args.N, args.ntaps, args.step_cma,
                args.cma_frac, args.leak, rcma_val
            )

            for i_m, mu_dd in enumerate(mu_dd_list):
                ak_hat_h, ak_hat_v = run_dd_mimo(
                    i_eq_h, i_eq_v, args.N, args.ntaps,
                    (heq_00, heq_01, heq_10, heq_11), buf_h, buf_v, cma_end,
                    mu_dd, args.leak, args.M
                )
                ber = resolve_and_ber_mimo(ak_tx_h, ak_tx_v, ak_hat_h, ak_hat_v, k)
                ber_grid[i_f, i_m, i_e] = ber
                done += 1

        elapsed = time.time() - t0
        eta = elapsed / (i_f + 1) * (len(fsop_list) - i_f - 1)
        print(f'  f_SOP={f_sop/1e3:.0f} kHz completado  [{done}/{total}]  ETA: {eta:.0f}s')

    # Penalidad por interpolación
    for i_f in range(len(fsop_list)):
        for i_m in range(len(mu_pows)):
            penalty_grid[i_f, i_m] = find_penalty(
                ber_grid[i_f, i_m, :], ebno_grid, args.ber_target, ebno_teo
            )

    elapsed = time.time() - t0
    print(f'\nFinalizado en {elapsed:.1f}s')

    # ── Figura ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    fsop_arr = np.array(fsop_list) / 1e3  # kHz

    for i_m, mu_pow in enumerate(mu_pows):
        pen = penalty_grid[:, i_m]
        valid = np.isfinite(pen)
        if valid.sum() == 0:
            continue
        ax.plot(fsop_arr[valid], pen[valid], 'o-', color=f'C{i_m % 10}',
                label=fr'$\mu_{{DD}}=2^{{{mu_pow}}}$')

    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel(r'$f_{SOP}$ [kHz]')
    ax.set_ylabel(f'Penalidad SNR @ BER={args.ber_target:.0e} [dB]')
    ax.set_title(f'FSE MIMO 2x2 CMA→DD QAM-{args.M} — rotación de SOP (N_taps={args.ntaps})')
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True)

    finite_pen = penalty_grid[np.isfinite(penalty_grid)]
    if len(finite_pen) > 0:
        ymin = max(-3, np.nanmin(finite_pen) - 0.5)
        ymax = min(15, np.nanmax(finite_pen) + 1)
        ax.set_ylim([ymin, ymax])

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'penalty_vs_fsop.png'), dpi=150)

    # ── CSV ────────────────────────────────────────────────────────────────────
    rows = []
    for i_f, f_sop in enumerate(fsop_list):
        for i_m, mu_pow in enumerate(mu_pows):
            rows.append([f_sop, mu_pow, 2.0**mu_pow, penalty_grid[i_f, i_m]])
    np.savetxt(os.path.join(out_dir, 'penalty.csv'),
               np.array(rows), delimiter=',',
               header='fsop_hz,log2_mu,mu,penalty_dB', comments='')

    rows_ber = []
    for i_f, f_sop in enumerate(fsop_list):
        for i_m, mu_pow in enumerate(mu_pows):
            for i_e, ebno in enumerate(ebno_grid):
                rows_ber.append([f_sop, mu_pow, ebno, ber_grid[i_f, i_m, i_e]])
    np.savetxt(os.path.join(out_dir, 'ber_grid.csv'),
               np.array(rows_ber), delimiter=',',
               header='fsop_hz,log2_mu,ebno_dB,ber', comments='')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M}\nL={args.L}\n')
        f.write(f'N={args.N}\nNch={args.Nch}\nrolloff={args.rolloff}\nntaps={args.ntaps}\n')
        f.write(f'step_cma={args.step_cma:.2e}\nleak={args.leak}\ncma_frac={args.cma_frac}\n')
        f.write(f'fsop_list={fsop_list}\nmu_range=[2^{args.mu_pow_min}..2^{args.mu_pow_max}]\n')
        f.write(f'ebno_grid={ebno_grid}\nber_target={args.ber_target}\n')
        f.write(f'ebno_teo={ebno_teo:.3f} dB\nrcma={rcma_val:.4f}\nelapsed={elapsed:.1f}s\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

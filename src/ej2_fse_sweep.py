"""ej2_fse_sweep.py — Penalidad de SNR @ BER=1e-3 vs. paso µ DD para FSE CMA→DD QAM-16.

Ejercicio 2, puntos 1 y 2:
  1. Barrer µ_DD y N_taps, sin limitación de BW.
  2. Ídem con filtro LPF antes de AWGN (--bw_limit).

Optimización: la señal se genera una vez por EbN0 (compartida entre N_taps y µ).
El CMA se ejecuta una vez por (EbN0, N_taps) y los pesos convergen se reutilizan
para cada valor de µ_DD → mayor eficiencia en el sweep.

Uso:
  python src/ej2_fse_sweep.py --tag ej2a --no-show
  python src/ej2_fse_sweep.py --bw_limit --bw_frac 0.45 --tag ej2b --no-show
"""
import argparse, os, sys, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, firwin
from scipy.optimize import brentq
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import (qammod, root_raised_cosine, slicer, symbol_align,
                        ber_theoretical, compute_rcma)

SCRIPT = 'ej2_fse_sweep'


# ── Señal ──────────────────────────────────────────────────────────────────────
def gen_rx_signal(L, BR, Nch, N, M, EbNo, rolloff, rrc_span, agc_target,
                  with_bw, bw_frac, seed):
    """Genera señal después de AGC lista para el FSE.

    with_bw: si True, aplica LPF en fch antes del AWGN.
    bw_frac: BW de corte como fracción del BR (e.g. 0.45 → cutoff en 0.45*BR).
    Retorna: (ak_tx, i_eq)
    """
    rng = np.random.default_rng(seed)
    fch = Nch * BR
    k = np.log2(M)

    decsymbs = rng.integers(0, M, L)
    ak_tx = qammod(decsymbs, M)

    xup = np.zeros(L * Nch, dtype=complex)
    xup[::Nch] = ak_tx

    rrc_taps = rrc_span * Nch + 1
    hrc = root_raised_cosine(BR/2, fch, rolloff, rrc_taps)
    yup = lfilter(hrc, 1, xup)

    # Limitación de BW antes del AWGN
    if with_bw:
        # Normalizado a Nyquist = fch/2: wc = bw_frac*BR / (fch/2) = bw_frac*2/Nch
        wc = bw_frac * 2.0 / Nch
        h_bw = firwin(64, np.clip(wc, 1e-4, 0.9999))
        yup_ch = lfilter(h_bw, 1, yup)
    else:
        yup_ch = yup

    # AWGN
    SNR_dB = EbNo - 10*np.log10(Nch) + 10*np.log10(k)
    Pn = np.var(yup_ch) / 10**(SNR_dB / 10)
    sigma = np.sqrt(Pn / 2)
    rx1 = yup_ch + sigma * (rng.standard_normal(len(yup_ch))
                             + 1j*rng.standard_normal(len(yup_ch)))

    # Anti-alias + downsample Nch→N  (MATLAB: fir1(13, 0.9/Nch), rx(5:Nch/N:end))
    h_aa = firwin(14, 0.9 / Nch)
    rx_aa = lfilter(h_aa, 1, rx1)
    dec_factor = Nch // N
    rxch = rx_aa[4::dec_factor]

    # AGC
    rx_norm = rxch * (agc_target / np.std(rxch))

    # Descartar primera muestra (MATLAB: rx_norm(2:end))
    i_eq = rx_norm[1:]
    return ak_tx, i_eq


# ── Fase CMA ───────────────────────────────────────────────────────────────────
def run_cma(i_eq, N, ntaps, step_cma, cma_frac, leak, rcma_val):
    """Ejecuta la fase CMA hasta cma_end.
    Retorna: (W_cma, buf_cma, cma_end) — estado al final de CMA.
    """
    Lrx = len(i_eq)
    cma_end = int(cma_frac * Lrx)

    W = np.zeros(ntaps, dtype=complex); W[ntaps // 2] = 2.0
    buf = np.zeros(ntaps, dtype=complex)

    for m in range(cma_end):
        buf[1:] = buf[:-1]; buf[0] = i_eq[m]
        yfilt = np.dot(W, buf)
        if (m + 1) % N == 0:
            ek = -yfilt * (abs(yfilt) - rcma_val)
            W = W * (1 - step_cma*leak) + step_cma * ek * np.conj(buf)

    return W.copy(), buf.copy(), cma_end


# ── Fase DD ────────────────────────────────────────────────────────────────────
def run_dd(i_eq, N, ntaps, W0, buf0, start_m, step_dd, leak, M):
    """Ejecuta la fase DD desde start_m usando pesos W0.
    Retorna: ak_hat_dd (decisiones del slicer durante la fase DD).
    """
    Lrx = len(i_eq)
    W = W0.copy(); buf = buf0.copy()
    n_sym = (Lrx - start_m + N - 1) // N
    ak_hat = np.zeros(n_sym, dtype=complex)
    idx = 0

    for m in range(start_m, Lrx):
        buf[1:] = buf[:-1]; buf[0] = i_eq[m]
        yfilt = np.dot(W, buf)
        if (m + 1) % N == 0 and idx < n_sym:
            dec = slicer(np.atleast_1d(yfilt), M)[0]
            ek = dec - yfilt
            W = W * (1 - step_dd*leak) + step_dd * ek * np.conj(buf)
            ak_hat[idx] = dec
            idx += 1

    return ak_hat[:idx]


# ── BER ────────────────────────────────────────────────────────────────────────
def compute_ber(ak_tx, ak_hat_dd, k, use_frac=0.25):
    """Calcula BER alineando ak_tx con ak_hat_dd (solo fase DD).
    Descarta los primeros use_frac del segmento alineado (transitorio DD).
    """
    if len(ak_hat_dd) < 20:
        return 0.25
    tx_a, rx_a = symbol_align(ak_tx, ak_hat_dd)
    n = min(len(tx_a), len(rx_a))
    if n < 20:
        return 0.25
    start = int(use_frac * n)
    n_err = np.sum(rx_a[start:n] != tx_a[start:n])
    ser = n_err / max(n - start, 1)
    return ser / k


# ── Penalidad de SNR ───────────────────────────────────────────────────────────
def find_penalty(ber_arr, ebno_arr, ber_target, ebno_teo):
    """Interpola la curva BER(EbN0) para encontrar EbN0 @ ber_target.
    Retorna penalidad = EbN0_sim - EbN0_teo (dB).
    """
    eps = 1e-9
    ber_arr = np.asarray(ber_arr, dtype=float)
    ebno_arr = np.asarray(ebno_arr, dtype=float)

    valid = (ber_arr > eps) & (ber_arr < 0.4) & np.isfinite(ber_arr)
    if valid.sum() < 2:
        return np.nan

    log_ber = np.log10(ber_arr[valid])
    ebno_v = ebno_arr[valid]
    log_tgt = np.log10(ber_target)

    # Ordenar por log_ber descendente (BER decrece con EbN0)
    order = np.argsort(ebno_v)
    ebno_s = ebno_v[order]
    log_s = log_ber[order]

    # Interpolar (o extrapolar con ajuste lineal)
    f = interp1d(log_s, ebno_s, kind='linear', fill_value='extrapolate')
    ebno_at_tgt = float(f(log_tgt))

    # Limitar extrapolación razonable
    if ebno_at_tgt > ebno_arr.max() + 15 or ebno_at_tgt < ebno_arr.min() - 15:
        return np.nan
    return ebno_at_tgt - ebno_teo


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',        type=float, default=128e9)
    p.add_argument('--L',         type=int,   default=100000, help='Símbolos TX')
    p.add_argument('--N',         type=int,   default=2,      help='Sobremuestreo FSE')
    p.add_argument('--Nch',       type=int,   default=4,      help='Sobremuestreo TX/canal')
    p.add_argument('--M',         type=int,   default=16)
    p.add_argument('--rolloff',   type=float, default=0.1)
    p.add_argument('--rrc_span',  type=int,   default=10)
    p.add_argument('--agc_target',type=float, default=0.3)
    p.add_argument('--step_cma',  type=float, default=2**-9,  help='Paso LMS CMA')
    p.add_argument('--leak',      type=float, default=1e-4)
    p.add_argument('--cma_frac',  type=float, default=1/3)
    p.add_argument('--ntaps_list',type=int,   nargs='+', default=[31, 63, 127, 255])
    p.add_argument('--mu_pow_min',type=int,   default=-13, help='Mínimo log₂(µ_DD)')
    p.add_argument('--mu_pow_max',type=int,   default=-4,  help='Máximo log₂(µ_DD)')
    p.add_argument('--ebno_grid', type=float, nargs='+', default=[8., 10., 12., 14.])
    p.add_argument('--ber_target',type=float, default=1e-3)
    p.add_argument('--bw_limit',  action='store_true', help='Activar limitación de BW')
    p.add_argument('--bw_frac',   type=float, default=0.45,
                   help='Cutoff BW como fracción del BR (one-sided, e.g. 0.45→corte en 0.45*BR)')
    p.add_argument('--seed',      type=int,   default=42)
    p.add_argument('--tag',       type=str,   default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    suffix = f'{SCRIPT}_bw' if args.bw_limit else SCRIPT
    out_dir = os.path.join('results', f'{suffix}_{args.tag}' if args.tag else suffix)
    os.makedirs(out_dir, exist_ok=True)

    k = np.log2(args.M)
    mu_pows    = list(range(args.mu_pow_min, args.mu_pow_max + 1))
    mu_dd_list = [2.0**pw for pw in mu_pows]
    ntaps_list = args.ntaps_list
    ebno_grid  = args.ebno_grid

    # EbN0 teórico para BER=ber_target
    ebno_teo = brentq(lambda x: ber_theoretical(x, args.M) - args.ber_target, 5, 30)

    # RCMA
    rng0 = np.random.default_rng(args.seed)
    rcma_val = compute_rcma(qammod(rng0.integers(0, args.M, 5000), args.M))

    bw_str = f' BW={args.bw_frac}×BR' if args.bw_limit else ' sin BW limit'
    print(f'EbN0 teórico @ BER={args.ber_target:.0e}: {ebno_teo:.3f} dB')
    print(f'RCMA QAM-{args.M}: {rcma_val:.4f}')
    print(f'Sweep: {len(ntaps_list)} ntaps × {len(mu_pows)} µ × {len(ebno_grid)} EbN0 ={bw_str}')
    print(f'Total inner: {len(ntaps_list)*len(mu_pows)*len(ebno_grid)} runs (CMA compartido)\n')

    ber_grid     = np.full((len(ntaps_list), len(mu_pows), len(ebno_grid)), np.nan)
    penalty_grid = np.full((len(ntaps_list), len(mu_pows)), np.nan)

    t0 = time.time()
    done = 0
    total = len(ntaps_list) * len(mu_pows) * len(ebno_grid)

    for i_e, ebno in enumerate(ebno_grid):
        # Señal compartida para todos (ntaps, µ) con este EbN0
        ak_tx, i_eq = gen_rx_signal(
            args.L, args.BR, args.Nch, args.N, args.M, ebno,
            args.rolloff, args.rrc_span, args.agc_target,
            args.bw_limit, args.bw_frac, args.seed
        )

        for i_n, ntaps in enumerate(ntaps_list):
            # CMA compartido para todos los µ con este (EbN0, ntaps)
            W_cma, buf_cma, cma_end = run_cma(
                i_eq, args.N, ntaps, args.step_cma, args.cma_frac, args.leak, rcma_val
            )

            for i_m, (mu_pow, mu_dd) in enumerate(zip(mu_pows, mu_dd_list)):
                ak_hat_dd = run_dd(
                    i_eq, args.N, ntaps, W_cma, buf_cma, cma_end,
                    mu_dd, args.leak, args.M
                )
                ber = compute_ber(ak_tx, ak_hat_dd, k)
                ber_grid[i_n, i_m, i_e] = ber
                done += 1

        elapsed = time.time() - t0
        eta = elapsed / (i_e + 1) * (len(ebno_grid) - i_e - 1)
        print(f'  EbN0={ebno:.0f} dB completado  [{done}/{total}]  ETA: {eta:.0f}s')

    # Penalidad por interpolación
    for i_n in range(len(ntaps_list)):
        for i_m in range(len(mu_pows)):
            penalty_grid[i_n, i_m] = find_penalty(
                ber_grid[i_n, i_m, :], ebno_grid, args.ber_target, ebno_teo
            )

    elapsed = time.time() - t0
    print(f'\nFinalizado en {elapsed:.1f}s')

    # ── Figura ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['C0', 'C1', 'C2', 'C3']
    mu_arr = np.array(mu_pows)

    for i_n, ntaps in enumerate(ntaps_list):
        pen = penalty_grid[i_n, :]
        valid = np.isfinite(pen)
        if valid.sum() == 0:
            continue
        ax.plot(mu_arr[valid], pen[valid], 'o-', color=colors[i_n],
                label=f'$N_{{taps}}={ntaps}$')
        idx_min = int(np.nanargmin(pen[valid]))
        best_pow = mu_arr[valid][idx_min]
        best_pen = pen[valid][idx_min]
        ax.annotate(f'{best_pen:.1f} dB',
                    xy=(best_pow, best_pen),
                    xytext=(4, -10), textcoords='offset points',
                    fontsize=8, color=colors[i_n])

    ax.axhline(0, color='gray', ls=':', lw=0.8)
    bw_label = f' (BW limit = {args.bw_frac}×BR)' if args.bw_limit else ' (sin limitación de BW)'
    ax.set_xlabel(r'$\log_2(\mu_{DD})$')
    ax.set_ylabel(f'Penalidad SNR @ BER={args.ber_target:.0e} [dB]')
    ax.set_title(f'FSE CMA→DD QAM-{args.M}{bw_label}')
    ax.legend(loc='upper left')
    ax.grid(True)
    ax.set_xticks(mu_pows)

    finite_pen = penalty_grid[np.isfinite(penalty_grid)]
    if len(finite_pen) > 0:
        ymin = max(-3, np.nanmin(finite_pen) - 0.5)
        ymax = min(15, np.nanmax(finite_pen) + 1)
        ax.set_ylim([ymin, ymax])

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'penalty_vs_mu.png'), dpi=150)

    # ── CSV ────────────────────────────────────────────────────────────────────
    rows = []
    for i_n, ntaps in enumerate(ntaps_list):
        for i_m, mu_pow in enumerate(mu_pows):
            rows.append([ntaps, mu_pow, 2.0**mu_pow, penalty_grid[i_n, i_m]])
    np.savetxt(os.path.join(out_dir, 'penalty.csv'),
               np.array(rows), delimiter=',',
               header='ntaps,log2_mu,mu,penalty_dB', comments='')

    rows_ber = []
    for i_n, ntaps in enumerate(ntaps_list):
        for i_m, mu_pow in enumerate(mu_pows):
            for i_e, ebno in enumerate(ebno_grid):
                rows_ber.append([ntaps, mu_pow, ebno, ber_grid[i_n, i_m, i_e]])
    np.savetxt(os.path.join(out_dir, 'ber_grid.csv'),
               np.array(rows_ber), delimiter=',',
               header='ntaps,log2_mu,ebno_dB,ber', comments='')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M}\nL={args.L}\n')
        f.write(f'N={args.N}\nNch={args.Nch}\nrolloff={args.rolloff}\n')
        f.write(f'step_cma={args.step_cma:.2e}\nleak={args.leak}\ncma_frac={args.cma_frac}\n')
        f.write(f'ntaps_list={ntaps_list}\nmu_range=[2^{args.mu_pow_min}..2^{args.mu_pow_max}]\n')
        f.write(f'ebno_grid={ebno_grid}\nber_target={args.ber_target}\n')
        f.write(f'bw_limit={args.bw_limit}\nbw_frac={args.bw_frac}\n')
        f.write(f'ebno_teo={ebno_teo:.3f} dB\nrcma={rcma_val:.4f}\nelapsed={elapsed:.1f}s\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

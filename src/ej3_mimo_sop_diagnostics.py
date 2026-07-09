"""ej3_mimo_sop_diagnostics.py — Tracking de SOP: métrica de error y constelación H/V.

Corre UN escenario representativo (no un sweep) del FSE MIMO 2x2 de
ej3_mimo_sop_sweep.py con f_SOP exigente, comparando un µ_DD que trackea bien
la rotación contra uno insuficiente, logueando la salida del ecualizador
muestra a muestra (y_log_h, y_log_v) para mostrar visualmente el hallazgo del
barrido de penalidad: constelación bloqueada vs. "girando" según µ_DD.

Uso:
  python src/ej3_mimo_sop_diagnostics.py --tag ej3_diag --no-show
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import qammod, slicer, compute_rcma, fold_eye
from ej3_mimo_sop_sweep import gen_rx_signal_mimo, run_cma_mimo, run_dd_mimo

SCRIPT = 'ej3_mimo_sop_diagnostics'


def compute_error_metric_mimo(y_log_h, y_log_v, cma_end, N, rcma_val, M):
    """Igual que ej2_fse_diagnostics.compute_error_metric, para ambas ramas."""
    symbol_idx = np.arange(N - 1, len(y_log_h), N)
    is_cma = symbol_idx < cma_end

    def branch_error(y_log):
        y_sym = y_log[symbol_idx]
        error = np.empty(len(symbol_idx), dtype=complex)
        y_cma = y_sym[is_cma]
        error[is_cma] = -y_cma * (np.abs(y_cma) - rcma_val)
        y_dd = y_sym[~is_cma]
        error[~is_cma] = slicer(y_dd, M) - y_dd
        return 10*np.log10(np.abs(error)**2 + 1e-12)

    switch_sym = int(np.searchsorted(symbol_idx, cma_end))
    return branch_error(y_log_h), branch_error(y_log_v), switch_sym


def steady_state_const(y_log, N, M, tail):
    """Puntos de constelación en régimen estacionario (cola del run), corrigiendo
    la ambigüedad de fase (múltiplo de 90°) con una única rotación constante."""
    seg = y_log[-tail:]
    pts = seg[::N]
    best_phase, best_mse = 1, np.inf
    for ph in (1, 1j, -1, -1j):
        rot = pts * ph
        mse = np.mean(np.abs(rot - slicer(rot, M))**2)
        if mse < best_mse:
            best_mse, best_phase = mse, ph
    return pts * best_phase


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',        type=float, default=128e9)
    p.add_argument('--L',         type=int,   default=30000, help='Símbolos TX por polarización')
    p.add_argument('--N',         type=int,   default=2)
    p.add_argument('--Nch',       type=int,   default=4)
    p.add_argument('--M',         type=int,   default=16)
    p.add_argument('--rolloff',   type=float, default=0.1)
    p.add_argument('--rrc_span',  type=int,   default=10)
    p.add_argument('--agc_target',type=float, default=0.3)
    p.add_argument('--ntaps',     type=int,   default=63)
    p.add_argument('--step_cma',  type=float, default=2**-9)
    p.add_argument('--leak',      type=float, default=1e-4)
    p.add_argument('--cma_frac',  type=float, default=1/3)
    p.add_argument('--f_sop',     type=float, default=200e3, help='f_SOP [Hz] (caso exigente)')
    p.add_argument('--mu_good',   type=float, default=2**-8, help='µ_DD que trackea bien')
    p.add_argument('--mu_bad',    type=float, default=2**-11, help='µ_DD insuficiente')
    p.add_argument('--ebno',      type=float, default=14.0)
    p.add_argument('--tail',      type=int,   default=4000, help='Muestras de régimen estacionario')
    p.add_argument('--seed',      type=int,   default=42)
    p.add_argument('--tag',       type=str,   default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    rng0 = np.random.default_rng(args.seed)
    rcma_val = compute_rcma(qammod(rng0.integers(0, args.M, 5000), args.M))

    ak_tx_h, ak_tx_v, i_eq_h, i_eq_v = gen_rx_signal_mimo(
        args.L, args.BR, args.Nch, args.N, args.M, args.ebno,
        args.rolloff, args.rrc_span, args.agc_target, args.f_sop, args.seed
    )

    y_log_h_cma = np.zeros(len(i_eq_h), dtype=complex)
    y_log_v_cma = np.zeros(len(i_eq_v), dtype=complex)
    heq_00, heq_01, heq_10, heq_11, buf_h, buf_v, cma_end = run_cma_mimo(
        i_eq_h, i_eq_v, args.N, args.ntaps, args.step_cma, args.cma_frac,
        args.leak, rcma_val, y_log_h=y_log_h_cma, y_log_v=y_log_v_cma
    )

    # ── Figura 1: métrica de error (caso µ_DD bueno) ─────────────────────────
    y_log_h_good = y_log_h_cma.copy()
    y_log_v_good = y_log_v_cma.copy()
    run_dd_mimo(
        i_eq_h, i_eq_v, args.N, args.ntaps,
        (heq_00, heq_01, heq_10, heq_11), buf_h, buf_v, cma_end,
        args.mu_good, args.leak, args.M, y_log_h=y_log_h_good, y_log_v=y_log_v_good
    )
    err_h_db, err_v_db, switch_sym = compute_error_metric_mimo(
        y_log_h_good, y_log_v_good, cma_end, args.N, rcma_val, args.M
    )

    fig1, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(err_h_db, lw=0.5, alpha=0.8, label='H')
    ax1.plot(err_v_db, lw=0.5, alpha=0.8, label='V')
    ax1.axvline(switch_sym, color='r', ls='--', lw=1.2, label='Switch CMA→DD')
    ax1.set_xlabel('Símbolo')
    ax1.set_ylabel(r'$|e_k|^2$ [dB]')
    ax1.set_title(fr'Métrica de error CMA→DD MIMO ($f_{{SOP}}$={args.f_sop/1e3:.0f} kHz, '
                  fr'$\mu_{{DD}}=2^{{{np.log2(args.mu_good):.0f}}}$)')
    ax1.legend()
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'error_metric.png'), dpi=150)

    np.savetxt(os.path.join(out_dir, 'error_metric.csv'),
               np.column_stack([np.arange(len(err_h_db)), err_h_db, err_v_db]),
               delimiter=',', header='symbol,err_h_db,err_v_db', comments='')

    # ── Figura 2: constelación bloqueada vs. no bloqueada ────────────────────
    y_log_h_bad = y_log_h_cma.copy()
    y_log_v_bad = y_log_v_cma.copy()
    run_dd_mimo(
        i_eq_h, i_eq_v, args.N, args.ntaps,
        (heq_00, heq_01, heq_10, heq_11), buf_h, buf_v, cma_end,
        args.mu_bad, args.leak, args.M, y_log_h=y_log_h_bad, y_log_v=y_log_v_bad
    )

    cases = [
        ('good', fr'$\mu_{{DD}}=2^{{{np.log2(args.mu_good):.0f}}}$ (trackea)', y_log_h_good, y_log_v_good),
        ('bad',  fr'$\mu_{{DD}}=2^{{{np.log2(args.mu_bad):.0f}}}$ (insuficiente)', y_log_h_bad, y_log_v_bad),
    ]

    fig2, axes = plt.subplots(2, 2, figsize=(8, 8))
    rows = []
    for row_i, (case_id, case_label, ylog_h, ylog_v) in enumerate(cases):
        for col_i, (pol, ylog) in enumerate((('Salida 0', ylog_h), ('Salida 1', ylog_v))):
            pts = steady_state_const(ylog, args.N, args.M, args.tail)
            ax = axes[row_i, col_i]
            ax.plot(pts.real, pts.imag, '.', ms=3, alpha=0.4, color='C0')
            ax.set_title(f'{case_label}\n{pol}', fontsize=9)
            ax.set_aspect('equal')
            ax.grid(True)
            for pt in pts:
                rows.append([case_id, pol, pt.real, pt.imag])

    fig2.suptitle(fr'Constelación en régimen estacionario — $f_{{SOP}}$={args.f_sop/1e3:.0f} kHz')
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'constellation_tracking.png'), dpi=150)

    with open(os.path.join(out_dir, 'constellation_tracking.csv'), 'w') as f:
        f.write('mu_case,salida,real,imag\n')
        for row in rows:
            f.write(f'{row[0]},{row[1]},{row[2]:.6f},{row[3]:.6f}\n')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M}\nL={args.L}\n')
        f.write(f'N={args.N}\nNch={args.Nch}\nrolloff={args.rolloff}\nntaps={args.ntaps}\n')
        f.write(f'step_cma={args.step_cma:.2e}\nleak={args.leak}\ncma_frac={args.cma_frac}\n')
        f.write(f'f_sop={args.f_sop} Hz\nmu_good={args.mu_good:.2e} (2^{np.log2(args.mu_good):.0f})\n')
        f.write(f'mu_bad={args.mu_bad:.2e} (2^{np.log2(args.mu_bad):.0f})\nebno={args.ebno} dB\n')
        f.write(f'rcma={rcma_val:.4f}\ncma_end={cma_end}\nswitch_symbol={switch_sym}\ntail={args.tail}\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

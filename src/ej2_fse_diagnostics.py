"""ej2_fse_diagnostics.py — Convergencia CMA→DD: métrica de error, constelación y ojo.

Corre UNA combinación representativa (no un sweep) del FSE CMA→DD de
ej2_fse_sweep.py, logueando la salida del ecualizador muestra a muestra
(y_log), para mostrar visualmente lo que el barrido de penalidad no muestra:
cómo evoluciona la constelación y el diagrama de ojo al pasar de la etapa
ciega (CMA) a la etapa dirigida por decisión (DD), y cómo cae la métrica de
error en el proceso.

Uso:
  python src/ej2_fse_diagnostics.py --tag ej2_diag --no-show
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import qammod, slicer, compute_rcma, fold_eye
from ej2_fse_sweep import gen_rx_signal, run_cma, run_dd

SCRIPT = 'ej2_fse_diagnostics'


def compute_error_metric(y_log, cma_end, N, rcma_val, M):
    """Reconstruye la métrica de error |e_k|^2 por símbolo a partir de y_log,
    usando el criterio de cada fase (CMA: -(y)(|y|-Rcma); DD: dec - y)."""
    symbol_idx = np.arange(N - 1, len(y_log), N)
    y_sym = y_log[symbol_idx]
    is_cma = symbol_idx < cma_end

    error = np.empty(len(symbol_idx), dtype=complex)
    y_cma = y_sym[is_cma]
    error[is_cma] = -y_cma * (np.abs(y_cma) - rcma_val)
    y_dd = y_sym[~is_cma]
    dec_dd = slicer(y_dd, M)
    error[~is_cma] = dec_dd - y_dd

    switch_sym = int(np.searchsorted(symbol_idx, cma_end))
    err_db = 10*np.log10(np.abs(error)**2 + 1e-12)
    return err_db, switch_sym


def snapshot_window(y_log, center, win):
    lo = max(0, center - win // 2)
    hi = min(len(y_log), center + win // 2)
    return y_log[lo:hi]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',        type=float, default=128e9)
    p.add_argument('--L',         type=int,   default=30000, help='Símbolos TX')
    p.add_argument('--N',         type=int,   default=2,     help='Sobremuestreo FSE')
    p.add_argument('--Nch',       type=int,   default=4,     help='Sobremuestreo TX/canal')
    p.add_argument('--M',         type=int,   default=16)
    p.add_argument('--rolloff',   type=float, default=0.1)
    p.add_argument('--rrc_span',  type=int,   default=10)
    p.add_argument('--agc_target',type=float, default=0.3)
    p.add_argument('--ntaps',     type=int,   default=63)
    p.add_argument('--step_cma',  type=float, default=2**-9)
    p.add_argument('--leak',      type=float, default=1e-4)
    p.add_argument('--cma_frac',  type=float, default=1/3)
    p.add_argument('--mu_dd',     type=float, default=2**-8, help='Paso LMS de la fase DD')
    p.add_argument('--ebno',      type=float, default=14.0, help='Eb/N0 [dB]')
    p.add_argument('--eye_win',   type=int,   default=400, help='Muestras por ventana de snapshot')
    p.add_argument('--seed',      type=int,   default=42)
    p.add_argument('--tag',       type=str,   default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    rng0 = np.random.default_rng(args.seed)
    rcma_val = compute_rcma(qammod(rng0.integers(0, args.M, 5000), args.M))

    ak_tx, i_eq = gen_rx_signal(
        args.L, args.BR, args.Nch, args.N, args.M, args.ebno,
        args.rolloff, args.rrc_span, args.agc_target,
        False, 0.0, args.seed
    )

    y_log = np.zeros(len(i_eq), dtype=complex)
    W_cma, buf_cma, cma_end = run_cma(
        i_eq, args.N, args.ntaps, args.step_cma, args.cma_frac, args.leak,
        rcma_val, y_log=y_log
    )
    run_dd(
        i_eq, args.N, args.ntaps, W_cma, buf_cma, cma_end,
        args.mu_dd, args.leak, args.M, y_log=y_log
    )

    err_db, switch_sym = compute_error_metric(y_log, cma_end, args.N, rcma_val, args.M)

    # ── Figura 1: métrica de error ───────────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(err_db, lw=0.6)
    ax1.axvline(switch_sym, color='r', ls='--', lw=1.2, label='Switch CMA→DD')
    ax1.set_xlabel('Símbolo')
    ax1.set_ylabel(r'$|e_k|^2$ [dB]')
    ax1.set_title(f'Métrica de error CMA→DD (N_taps={args.ntaps}, '
                   fr'$\mu_{{DD}}=2^{{{np.log2(args.mu_dd):.0f}}}$, EbN0={args.ebno:.0f} dB)')
    ax1.legend()
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'error_metric.png'), dpi=150)

    np.savetxt(os.path.join(out_dir, 'error_metric.csv'),
               np.column_stack([np.arange(len(err_db)), err_db]),
               delimiter=',', header='symbol,err_db', comments='')

    # ── Figura 2: evolución (constelación / ojo I / ojo Q) ───────────────────
    Lrx = len(y_log)
    centers = [
        int(0.3 * cma_end),
        int(0.95 * cma_end),
        cma_end + int(0.05 * (Lrx - cma_end)),
        Lrx - int(0.02 * Lrx) - 1,
    ]
    labels = ['Inicio CMA', 'Fin CMA', 'Inicio DD', 'DD convergido']

    fig2, axes = plt.subplots(3, 4, figsize=(14, 9))
    const_rows, eye_rows = [], []

    for col, (c, label) in enumerate(zip(centers, labels)):
        seg = snapshot_window(y_log, c, args.eye_win)
        const_pts = seg[::args.N]
        for pt in const_pts:
            const_rows.append([label, pt.real, pt.imag])

        ax = axes[0, col]
        ax.plot(const_pts.real, const_pts.imag, '.', ms=3, alpha=0.5, color='C0')
        ax.set_title(label, fontsize=10)
        ax.set_aspect('equal')
        ax.grid(True)

        eye_segs = fold_eye(seg, args.N, span=2)
        axI, axQ = axes[1, col], axes[2, col]
        if eye_segs.size:
            t_eye = np.linspace(0, 2, eye_segs.shape[1])
            for row in eye_segs:
                axI.plot(t_eye, row.real, color='C0', alpha=0.08, lw=0.8)
                axQ.plot(t_eye, row.imag, color='C1', alpha=0.08, lw=0.8)
                for t, v in zip(t_eye, row):
                    eye_rows.append([label, 'I', t, v.real])
                    eye_rows.append([label, 'Q', t, v.imag])
        axI.grid(True); axQ.grid(True)
        axQ.set_xlabel('Símbolos')

    axes[0, 0].set_ylabel('Constelación')
    axes[1, 0].set_ylabel('Ojo I')
    axes[2, 0].set_ylabel('Ojo Q')
    fig2.suptitle('Evolución de constelación y diagrama de ojo — CMA → DD')
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'evolution.png'), dpi=150)

    with open(os.path.join(out_dir, 'constellation_snapshots.csv'), 'w') as f:
        f.write('snapshot,real,imag\n')
        for row in const_rows:
            f.write(f'{row[0]},{row[1]:.6f},{row[2]:.6f}\n')

    with open(os.path.join(out_dir, 'eye_snapshots.csv'), 'w') as f:
        f.write('snapshot,component,t_symbols,value\n')
        for row in eye_rows:
            f.write(f'{row[0]},{row[1]},{row[2]:.6f},{row[3]:.6f}\n')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M}\nL={args.L}\n')
        f.write(f'N={args.N}\nNch={args.Nch}\nrolloff={args.rolloff}\nntaps={args.ntaps}\n')
        f.write(f'step_cma={args.step_cma:.2e}\nleak={args.leak}\ncma_frac={args.cma_frac}\n')
        f.write(f'mu_dd={args.mu_dd:.2e} (2^{np.log2(args.mu_dd):.0f})\nebno={args.ebno} dB\n')
        f.write(f'rcma={rcma_val:.4f}\ncma_end={cma_end}\nswitch_symbol={switch_sym}\n')
        f.write(f'snapshot_labels={labels}\nsnapshot_centers={centers}\neye_win={args.eye_win}\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

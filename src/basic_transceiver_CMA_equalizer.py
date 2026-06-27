"""basic_transceiver_CMA_equalizer.py — FSE con entrenamiento CMA → DD para QAM-16.

Flujo de señal:
  QAM-16 TX → Upsample(Nch=4) → RRC(BR, fch) → AWGN →
  → Anti-alias LPF → Downsample(Nch/N=2) → AGC → FSE CMA→DD (LMS)

El ecualizador opera a tasa N=2 (fractionally spaced). Los primeros
`cma_frac` de la simulación usan CMA (ciego); el resto usa DD (slicer).

Uso:
  python src/basic_transceiver_CMA_equalizer.py --no-show
  python src/basic_transceiver_CMA_equalizer.py --L 50000 --tag test --EbNo 12
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, fftshift, fftfreq
from scipy.signal import lfilter, firwin

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import (qammod, root_raised_cosine, slicer, symbol_align,
                        ber_theoretical, compute_rcma)

SCRIPT = 'basic_transceiver_CMA_equalizer'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',       type=float, default=128e9,  help='Baud rate [Baud]')
    p.add_argument('--L',        type=int,   default=400000, help='Número de símbolos TX')
    p.add_argument('--N',        type=int,   default=2,      help='Sobremuestreo FSE (receptor)')
    p.add_argument('--Nch',      type=int,   default=4,      help='Sobremuestreo TX/canal')
    p.add_argument('--EbNo',     type=float, default=10.0,   help='Eb/N0 [dB]')
    p.add_argument('--M',        type=int,   default=16,     help='Orden QAM')
    p.add_argument('--ntaps',    type=int,   default=63,     help='Taps del FSE (impar)')
    p.add_argument('--step_cma', type=float, default=2**-11, help='Paso LMS fase CMA')
    p.add_argument('--step_dd',  type=float, default=2**-9,  help='Paso LMS fase DD')
    p.add_argument('--leak',     type=float, default=1e-4,   help='Leakage del LMS')
    p.add_argument('--cma_frac', type=float, default=1/3,    help='Fracción de sim. en CMA')
    p.add_argument('--agc_target', type=float, default=0.3,  help='VRMS objetivo del AGC')
    p.add_argument('--rolloff',  type=float, default=0.1,    help='Roll-off RRC')
    p.add_argument('--rrc_span', type=int,   default=10,     help='Span del RRC en períodos')
    p.add_argument('--tag',      type=str,   default=None)
    p.add_argument('--no-show',  action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    fch = args.Nch * args.BR   # frecuencia de muestreo TX/canal
    fs  = args.N   * args.BR   # frecuencia de muestreo del FSE
    k   = np.log2(args.M)
    rng = np.random.default_rng(42)

    # %% TX
    decsymbs = rng.integers(0, args.M, args.L)
    ak_tx    = qammod(decsymbs, args.M)

    rcma_val = compute_rcma(ak_tx[:1000])
    print(f'RCMA QAM-{args.M}: {rcma_val:.4f}')

    xup = np.zeros(args.L * args.Nch, dtype=complex)
    xup[::args.Nch] = ak_tx

    rrc_taps = args.rrc_span * args.Nch + 1   # impar
    hrc = root_raised_cosine(args.BR/2, fch, args.rolloff, rrc_taps)
    yup = lfilter(hrc, 1, xup)

    # %% Canal: AWGN (no ISI)
    SNR_dB = args.EbNo - 10*np.log10(args.Nch) + 10*np.log10(k)
    SNR    = 10**(SNR_dB / 10)
    Pn     = np.var(yup) / SNR
    sigma  = np.sqrt(Pn / 2)
    rx1    = yup + sigma * (rng.standard_normal(len(yup)) + 1j*rng.standard_normal(len(yup)))

    # %% Anti-alias + downsample Nch → N
    # fir1(13, 0.9/Nch) en MATLAB → firwin(14, 0.9/Nch) en Python
    h_aa  = firwin(14, 0.9 / args.Nch)
    rx_aa = lfilter(h_aa, 1, rx1)
    # MATLAB: rx(5:Nch/N:end) — índice 5 (1-based) = índice 4 (0-based), cada Nch/N muestras
    dec_factor = args.Nch // args.N
    rxch = rx_aa[4::dec_factor]

    # %% AGC
    agc_gain = args.agc_target / np.std(rxch)
    rx_norm  = rxch * agc_gain

    # %% FSE CMA → DD
    # MATLAB: i_equalizer = rx_norm(2:end) — descarta la primera muestra
    i_eq = rx_norm[1:]
    Lrx  = len(i_eq)

    ntaps = args.ntaps
    W   = np.zeros(ntaps, dtype=complex)
    W[ntaps // 2] = 2.0     # init en impulso centrado (valor 2.0 como en referencia)
    buf = np.zeros(ntaps, dtype=complex)

    n_sym  = Lrx // args.N
    yk     = np.zeros(n_sym, dtype=complex)
    ak_hat = np.zeros(n_sym, dtype=complex)
    errors = np.zeros(n_sym, dtype=complex)
    sym_idx = 0

    cma_end = int(args.cma_frac * Lrx)

    for m in range(Lrx):
        buf[1:] = buf[:-1]
        buf[0]  = i_eq[m]

        # Producto interno sin conjugar (W.'*buffer en MATLAB)
        yfilt = np.dot(W, buf)

        # A tasa símbolo: MATLAB mod(m,N)==0 con m 1-based ↔ (m+1)%N==0 en Python 0-based
        if (m + 1) % args.N == 0 and sym_idx < n_sym:
            enable_cma = (m < cma_end)
            dec = slicer(np.atleast_1d(yfilt), args.M)[0]

            if enable_cma:
                ek   = -yfilt * (abs(yfilt) - rcma_val)
                step = args.step_cma
            else:
                ek   = dec - yfilt
                step = args.step_dd

            W = W * (1 - step * args.leak) + step * ek * np.conj(buf)

            yk[sym_idx]     = yfilt
            ak_hat[sym_idx] = dec
            errors[sym_idx] = ek
            sym_idx += 1

        if m % 50000 == 0:
            print(f'  {100*m/Lrx:.0f}%...')

    yk     = yk[:sym_idx]
    ak_hat = ak_hat[:sym_idx]
    errors = errors[:sym_idx]

    # %% BER (último tercio post-convergencia)
    # Alinear sobre los arrays completos para que estimate_delay encuentre el lag correcto,
    # luego tomar el último tercio del segmento alineado.
    tx_a, rx_a   = symbol_align(ak_tx, ak_hat)
    n_aligned    = min(len(tx_a), len(rx_a))
    use_start    = int(2 * n_aligned / 3)
    n_err = np.sum(rx_a[use_start:n_aligned] != tx_a[use_start:n_aligned])
    ser   = n_err / max(n_aligned - use_start, 1)
    ber   = ser / k
    ber_teo = ber_theoretical(args.EbNo, args.M)
    print(f'BER simulada ≈ {ber:.3e}  |  BER teórica = {ber_teo:.3e}')

    # %% Plots
    NFFT   = 256
    f_fse  = fftshift(fftfreq(NFFT, d=1/fs))
    f_ch   = fftshift(fftfreq(NFFT, d=1/fch))

    W_mag = np.abs(fftshift(fft(W, NFFT)))
    W_db  = 20*np.log10(W_mag / (W_mag.max() + 1e-12) + 1e-12)
    hrc_db = 20*np.log10(np.abs(fftshift(fft(hrc/np.sum(hrc), NFFT))) + 1e-12)
    haa_db = 20*np.log10(np.abs(fftshift(fft(h_aa, NFFT))) + 1e-12)

    fig1, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(f_fse/1e9,  W_db,    label='Ecualizador W (norm.)')
    ax1.plot(f_ch/1e9,   hrc_db,  label='RRC (forma de pulso)', ls='--')
    ax1.plot(f_ch/1e9,   haa_db,  label='Anti-alias')
    ax1.axvline( args.BR/2/1e9, color='m', ls=':', lw=0.9, label='±BR/2')
    ax1.axvline(-args.BR/2/1e9, color='m', ls=':', lw=0.9)
    ax1.set_ylim([-30, 5])
    ax1.set_xlabel('Frecuencia [GHz]'); ax1.set_ylabel('Magnitud [dB]')
    ax1.set_title('Respuesta en frecuencia del FSE y filtros del sistema')
    ax1.legend(); ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'freq_response.png'), dpi=150)

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    pts = yk[use_start:]
    ax2.plot(np.real(pts), np.imag(pts), '.', ms=0.5, alpha=0.3)
    ax2.set_title(f'Constelación QAM-{args.M} (post-convergencia)')
    ax2.set_xlabel('I'); ax2.set_ylabel('Q')
    ax2.set_aspect('equal'); ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'scatter.png'), dpi=150)

    win = 1000
    mse = np.abs(errors)**2
    mse_smooth = np.convolve(mse, np.ones(win)/win, mode='valid')
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    ax3.plot(10*np.log10(mse_smooth + 1e-12))
    ax3.axvline(cma_end // args.N, color='r', ls='--', lw=0.8, label='CMA→DD')
    ax3.set_title('MSE (suavizado)'); ax3.set_xlabel('Símbolo'); ax3.set_ylabel('MSE [dB]')
    ax3.legend(); ax3.grid(True)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, 'mse.png'), dpi=150)

    fig4, axes4 = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes4[0].stem(np.real(W), markerfmt='C0o', linefmt='C0-', basefmt='k-')
    axes4[0].set_title('Taps del FSE — Parte Real'); axes4[0].grid(True)
    axes4[1].stem(np.imag(W), markerfmt='C1o', linefmt='C1-', basefmt='k-')
    axes4[1].set_title('Parte Imaginaria'); axes4[1].set_xlabel('Tap #'); axes4[1].grid(True)
    fig4.tight_layout()
    fig4.savefig(os.path.join(out_dir, 'taps.png'), dpi=150)

    # %% CSV
    np.savetxt(os.path.join(out_dir, 'freq_response.csv'),
               np.column_stack([f_fse/1e9, W_db]),
               delimiter=',', header='f_GHz,eq_dB', comments='')
    np.savetxt(os.path.join(out_dir, 'taps.csv'),
               np.column_stack([np.arange(ntaps), np.real(W), np.imag(W)]),
               delimiter=',', header='tap,real,imag', comments='')
    np.savetxt(os.path.join(out_dir, 'mse.csv'),
               np.column_stack([np.arange(len(mse_smooth)), 10*np.log10(mse_smooth + 1e-12)]),
               delimiter=',', header='sample,mse_dB', comments='')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M}\nL={args.L}\nN={args.N}\nNch={args.Nch}\n')
        f.write(f'EbNo={args.EbNo} dB\nntaps={ntaps}\n')
        f.write(f'step_cma={args.step_cma:.2e}\nstep_dd={args.step_dd:.2e}\nleak={args.leak:.1e}\n')
        f.write(f'cma_frac={args.cma_frac}\nrcma={rcma_val:.4f}\nagc_target={args.agc_target}\n')
        f.write(f'BER_sim={ber:.4e}\nSER_sim={ser:.4e}\nBER_teo={ber_teo:.4e}\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

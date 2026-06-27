"""basic_transceiver_DD_equalizer.py — FSE con modo DD (Decision Directed) y canal ISI.

Flujo de señal:
  QAM-M TX → Upsample(N) → RRC(BR, fs) → FIR ISI (TX) → AWGN →
  → AGC → FSE-DD (LMS con leakage) → RX

A diferencia del script CMA, aquí el ecualizador opera en DD desde el inicio.
Requiere que el paso µ sea suficientemente pequeño para converger sin fase CMA previa.

Uso:
  python src/basic_transceiver_DD_equalizer.py --no-show
  python src/basic_transceiver_DD_equalizer.py --L 50000 --tag test --EbNo 6
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, fftshift, fftfreq
from scipy.signal import lfilter, firwin

sys.path.insert(0, os.path.dirname(__file__))
from comm_tools import qammod, root_raised_cosine, slicer, symbol_align, ber_theoretical

SCRIPT = 'basic_transceiver_DD_equalizer'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--BR',        type=float, default=32e9,   help='Baud rate [Baud]')
    p.add_argument('--L',         type=int,   default=200000, help='Número de símbolos TX')
    p.add_argument('--N',         type=int,   default=2,      help='Factor de sobremuestreo')
    p.add_argument('--EbNo',      type=float, default=4.0,    help='Eb/N0 [dB]')
    p.add_argument('--M',         type=int,   default=4,      help='Orden QAM (4=QPSK)')
    p.add_argument('--ntaps',     type=int,   default=63,     help='Taps del FSE (impar)')
    p.add_argument('--step',      type=float, default=2e-3,   help='Paso LMS (µ)')
    p.add_argument('--leak',      type=float, default=1e-3,   help='Leakage del LMS')
    p.add_argument('--ch_order',  type=int,   default=3,      help='Orden del FIR de canal ISI TX')
    p.add_argument('--ch_cutoff', type=float, default=0.1,    help='Cutoff ISI TX (0–1, norm. Nyquist)')
    p.add_argument('--agc_target', type=float, default=0.1,   help='VRMS objetivo del AGC')
    p.add_argument('--rolloff',   type=float, default=0.1,    help='Roll-off RRC')
    p.add_argument('--rrc_span',  type=int,   default=10,     help='Span del RRC en períodos')
    p.add_argument('--tag',       type=str,   default=None)
    p.add_argument('--no-show',   action='store_true')
    args = p.parse_args()

    out_dir = os.path.join('results', f'{SCRIPT}_{args.tag}' if args.tag else SCRIPT)
    os.makedirs(out_dir, exist_ok=True)

    fs  = args.N * args.BR
    k   = np.log2(args.M)
    rng = np.random.default_rng(42)

    # %% TX
    decsymbs = rng.integers(0, args.M, args.L)
    ak_tx    = qammod(decsymbs, args.M)

    xup = np.zeros(args.L * args.N, dtype=complex)
    xup[::args.N] = ak_tx

    rrc_taps = args.rrc_span * args.N + 1
    hrc = root_raised_cosine(args.BR/2, fs, args.rolloff, rrc_taps)
    yup = lfilter(hrc, 1, xup)

    # %% Canal: ISI TX + AWGN
    # fir1(ch_order, ch_cutoff) en MATLAB → firwin(ch_order+1, ch_cutoff) en Python
    ch   = firwin(args.ch_order + 1, args.ch_cutoff)
    ych  = lfilter(ch, 1, yup)

    SNR_dB = args.EbNo - 10*np.log10(args.N) + 10*np.log10(k)
    Pn     = np.var(ych) / 10**(SNR_dB / 10)
    noise  = np.sqrt(Pn/2) * (rng.standard_normal(len(yup)) + 1j*rng.standard_normal(len(yup)))
    # No hay ISI en RX (h=1 en el MATLAB de referencia)
    rx = ych + noise

    # %% AGC
    agc_gain = args.agc_target / np.std(rx)
    rx_norm  = rx * agc_gain

    # %% FSE DD (LMS con leakage) — modo DD desde el inicio, sin fase CMA
    ntaps = args.ntaps
    W   = np.zeros(ntaps, dtype=complex)
    W[ntaps // 2] = 1.0     # inicialización en impulso centrado
    buf = np.zeros(ntaps, dtype=complex)

    Lrx    = len(rx_norm)
    n_sym  = Lrx // args.N
    yk     = np.zeros(n_sym, dtype=complex)
    ak_hat = np.zeros(n_sym, dtype=complex)
    errors = np.zeros(n_sym, dtype=complex)
    sym_idx = 0

    for m in range(Lrx):
        buf[1:] = buf[:-1]
        buf[0]  = rx_norm[m]

        # Producto interno sin conjugar (equivalente a W.'*buffer en MATLAB)
        yfilt = np.dot(W, buf)

        # A tasa símbolo: MATLAB mod(m,N)==0 con m 1-based ↔ (m+1)%N==0 en Python 0-based
        if (m + 1) % args.N == 0 and sym_idx < n_sym:
            dec = slicer(np.atleast_1d(yfilt), args.M)[0]
            ek  = dec - yfilt                                    # error DD
            W   = W * (1 - args.step * args.leak) + args.step * ek * np.conj(buf)
            yk[sym_idx]     = yfilt
            ak_hat[sym_idx] = dec
            errors[sym_idx] = ek
            sym_idx += 1

    yk     = yk[:sym_idx]
    ak_hat = ak_hat[:sym_idx]
    errors = errors[:sym_idx]

    # %% BER (segunda mitad del segmento alineado — T0 = L/2 en el MATLAB)
    tx_a, rx_a = symbol_align(ak_tx, ak_hat)
    n_aligned  = min(len(tx_a), len(rx_a))
    use_start  = n_aligned // 2
    n_err = np.sum(rx_a[use_start:n_aligned] != tx_a[use_start:n_aligned])
    ser   = n_err / max(n_aligned - use_start, 1)
    ber   = ser / k
    ber_teo = ber_theoretical(args.EbNo, args.M)
    print(f'BER simulada ≈ {ber:.3e}  |  BER teórica = {ber_teo:.3e}')

    # %% Plots
    NFFT   = 256
    f_axis = fftshift(fftfreq(NFFT, d=1/fs))

    hrc_db = 20*np.log10(np.abs(fftshift(fft(hrc/np.sum(hrc), NFFT))) + 1e-12)
    ch_db  = 20*np.log10(np.abs(fftshift(fft(ch/np.sum(ch),   NFFT))) + 1e-12)
    W_mag  = np.abs(fftshift(fft(W, NFFT)))
    W_db   = 20*np.log10(W_mag / (W_mag.max() + 1e-12) + 1e-12)

    fig1, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(f_axis/1e9, W_db,    label='Ecualizador W (norm.)')
    ax1.plot(f_axis/1e9, hrc_db,  label='RRC (forma de pulso)', ls='--')
    ax1.plot(f_axis/1e9, ch_db,   label='Canal ISI TX')
    ax1.axvline( args.BR/2/1e9, color='m', ls=':', lw=0.9, label='±BR/2')
    ax1.axvline(-args.BR/2/1e9, color='m', ls=':', lw=0.9)
    ax1.set_ylim([-30, 5])
    ax1.set_xlabel('Frecuencia [GHz]'); ax1.set_ylabel('Magnitud [dB]')
    ax1.set_title('Respuesta en frecuencia: FSE, RRC y canal ISI')
    ax1.legend(); ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'freq_response.png'), dpi=150)

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    pts = yk[use_start:]
    ax2.plot(np.real(pts), np.imag(pts), '.', ms=1, alpha=0.4)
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
    ax3.set_title('MSE (suavizado)'); ax3.set_xlabel('Símbolo'); ax3.set_ylabel('MSE [dB]')
    ax3.grid(True)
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
               np.column_stack([f_axis/1e9, W_db, hrc_db, ch_db]),
               delimiter=',', header='f_GHz,eq_dB,rrc_dB,ch_dB', comments='')
    np.savetxt(os.path.join(out_dir, 'taps.csv'),
               np.column_stack([np.arange(ntaps), np.real(W), np.imag(W)]),
               delimiter=',', header='tap,real,imag', comments='')
    np.savetxt(os.path.join(out_dir, 'mse.csv'),
               np.column_stack([np.arange(len(mse_smooth)), 10*np.log10(mse_smooth + 1e-12)]),
               delimiter=',', header='sample,mse_dB', comments='')

    with open(os.path.join(out_dir, 'params.txt'), 'w') as f:
        f.write(f'BR={args.BR/1e9:.0f} Gbaud\nM={args.M} (k={k:.0f})\nL={args.L}\nN={args.N}\n')
        f.write(f'EbNo={args.EbNo} dB\nntaps={ntaps}\nstep={args.step}\nleak={args.leak}\n')
        f.write(f'ch_order={args.ch_order}\nch_cutoff={args.ch_cutoff}\n')
        f.write(f'agc_target={args.agc_target}\nrolloff={args.rolloff}\n')
        f.write(f'BER_sim={ber:.4e}\nSER_sim={ser:.4e}\nBER_teo={ber_teo:.4e}\n')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()

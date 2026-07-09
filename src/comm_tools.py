import numpy as np
from numpy.fft import fft, ifft, fftfreq
from scipy.signal import lfilter
from scipy.special import erfc
from scipy.interpolate import interp1d

D       = 20e-6       # dispersión cromática [s/m²] (20 ps/nm/km convertido)
LAMBDA0 = 1550e-9     # longitud de onda central [m]
C       = 3e8         # velocidad de la luz [m/s]


def beta2_from_D(d=D, lam=LAMBDA0, c=C):
    return -(d * lam**2) / (2 * np.pi * c)


def round_odd(n):
    n = int(np.round(n))
    return n + 1 if n % 2 == 0 else n


def qammod(x, M):
    m = int(np.sqrt(M))
    return (2*(x % m) - m + 1) + 1j*(2*(x // m) - m + 1)


def root_raised_cosine(fc, fs, rolloff, n_taps):
    rolloff += 1e-4
    T, Ts = 1/fc, 1/fs
    n_taps = round_odd(n_taps)
    n = np.arange(-(n_taps-1)//2, (n_taps-1)//2 + 1)
    tn = n * Ts * 2 / T
    num = np.sin(np.pi*(1-rolloff)*tn) + 4*rolloff*tn*np.cos(np.pi*(1+rolloff)*tn)
    den = np.pi * tn * (1 - (4*rolloff*tn)**2)
    h = num / den
    h[(n_taps-1)//2] = 1 + rolloff*(4/np.pi - 1)
    return h / np.sum(h)


def cd_apply(x, beta2, L, fs):
    """Aplica CD multiplicando en frecuencia: H(f) = exp(j·β₂/2·L·ω²)."""
    w = 2*np.pi * fftfreq(len(x), d=1/fs)
    return ifft(fft(x) * np.exp(1j * beta2/2 * L * w**2))


def cd_phase_response(f, beta2, L):
    """Fase analítica de H_CD: φ(f) = (β₂/2)·L·(2πf)²"""
    return beta2/2 * L * (2*np.pi*f)**2


def slicer(rx, M):
    const = qammod(np.arange(M), M)
    return const[np.argmin(np.abs(rx[:, None] - const), axis=1)]


def ber_theoretical(EbNo_db, M):
    k = np.log2(M)
    EbNo = 10**(EbNo_db/10)
    return (4/k)*(1 - 1/np.sqrt(M))*0.5*erfc(np.sqrt(3*k*EbNo/(M-1))/np.sqrt(2))


def estimate_delay(tx, rx):
    Lc = min(len(tx), len(rx))
    corr = np.correlate(rx[:Lc], tx[:Lc], mode='full')
    return np.argmax(np.abs(corr)) - (Lc - 1)


def symbol_align(ak, rx_down):
    d = estimate_delay(ak, rx_down)
    if d > 0:
        tx, rx = ak[:len(rx_down)-d], rx_down[d:]
    elif d < 0:
        tx, rx = ak[-d:], rx_down[:len(ak)+d]
    else:
        tx, rx = ak[:len(rx_down)], rx_down
    n = min(len(tx), len(rx))
    return tx[:n], rx[:n]


def compute_rcma(ak):
    """RCMA = sqrt(E[|a|⁴] / E[|a|²]) — constante objetivo del algoritmo CMA."""
    a2 = np.abs(ak)**2
    return np.sqrt(np.mean(a2**2) / np.mean(a2))


def ntaps_bcde(L_m, BR, fs, d=D, lam=LAMBDA0, c=C):
    """N_TAPS del BCDE para compensar CD en el ancho de banda de la señal."""
    CD_MAX = L_m * d
    return max(1, round(1.1 * fs * BR * CD_MAX * lam**2 / c))


def sop_rotate(xh, xv, f_sop, fs):
    """Rotación de SOP dependiente del tiempo (birrefringencia dinámica).

    [yH]   [ cos(ws·t)  sin(ws·t)] [xH]
    [yV] = [-sin(ws·t)  cos(ws·t)] [xV]
    """
    theta = 2*np.pi*f_sop * np.arange(len(xh)) / fs
    c, s = np.cos(theta), np.sin(theta)
    return c*xh + s*xv, -s*xh + c*xv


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

    # Ordenar por EbN0 creciente (BER decrece con EbN0)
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


def fold_eye(y, N, span=2):
    """Pliega una señal fraccionariamente espaciada (N muestras/símbolo) en
    segmentos superpuestos de `span` períodos de símbolo, para el diagrama de ojo.

    Retorna un array 2D (n_segmentos, span*N + 1); cada fila es un segmento
    listo para graficar contra np.linspace(0, span, span*N + 1).
    """
    seg_len = span * N + 1
    n_segments = (len(y) - seg_len) // N + 1
    if n_segments <= 0:
        return np.empty((0, seg_len), dtype=y.dtype)
    return np.array([y[i*N : i*N + seg_len] for i in range(n_segments)])

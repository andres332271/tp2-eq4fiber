#!/bin/bash
# Ejercicio 2 — FSE CMA→DD con QAM-16
#
# Parámetros: BR=128 Gbaud, QAM-16, N=2 (FSE), Nch=4 (TX/canal)
#             µ_CMA = 2^-9, N_taps ∈ {31, 63, 127, 255}
#             µ_DD barre desde 2^-13 hasta 2^-4 (potencias de 2)
#
# Punto 1: analítico + simulación — penalidad vs. µ_DD sin limitación de BW.
#   Se espera una curva en forma de "bañera": penalidad alta para µ muy pequeño
#   (convergencia lenta, no llega al mínimo en L símbolos) y para µ muy grande
#   (ruido de desajuste / misadjustment noise). El óptimo desplaza a µ menores
#   al aumentar N_taps, ya que el aporte de ruido crece con el número de taps
#   (EMSE ≈ µ/2 × N_taps × σ²).
#
# Punto 2: misma figura con filtro LPF en BW = 0.5×BR (Nyquist exacto) antes del AWGN.
#   Genera ISI moderada: corta la región de rolloff del RRC (rolloff=0.1, señal
#   ocupa hasta 0.55×BR). Se espera:
#   - Penalidad residual de ~0.6-1 dB incluso en el µ óptimo (ISI residual)
#   - Óptimo de µ desplazado a valores más grandes (el canal ISI fija un piso de BER,
#     la adaptación rápida alcanza el piso en menos símbolos)
#   - N_taps=63 resulta el más robusto (mejor compensación ISI/ruido de desajuste)

set -e
cd "$(dirname "$0")"

echo "=== Punto 1: penalidad vs. µ DD — sin limitación de BW ==="
# Sweep: 4 ntaps × 10 µ × 4 EbN0 = 160 runs. Tiempo estimado: ~5 min.
python src/ej2_fse_sweep.py \
    --L 100000 \
    --ntaps_list 31 63 127 255 \
    --mu_pow_min -13 --mu_pow_max -4 \
    --ebno_grid 8 10 12 14 \
    --ber_target 1e-3 \
    --tag ej2a --no-show

echo ""
echo "=== Punto 2: penalidad vs. µ DD — con limitación de BW (0.5×BR) ==="
# BW limit: LPF con corte en 0.5×BR (= frecuencia de Nyquist del símbolo).
# Elimina la región de rolloff del RRC → ISI moderada que el FSE debe compensar.
# Grid de EbN0 desplazado hacia arriba para capturar la penalidad.
python src/ej2_fse_sweep.py \
    --L 100000 \
    --ntaps_list 31 63 127 255 \
    --mu_pow_min -13 --mu_pow_max -4 \
    --ebno_grid 10 12 14 16 \
    --ber_target 1e-3 \
    --bw_limit --bw_frac 0.50 \
    --tag ej2b --no-show

echo ""
echo "=== Diagnóstico: convergencia CMA→DD (constelación, ojo, métrica de error) ==="
# Corrida única representativa (no sweep): N_taps=63, µ_DD=2^-8, EbN0=14 dB.
python src/ej2_fse_diagnostics.py \
    --ntaps 63 --mu_dd 0.00390625 --ebno 14 \
    --tag ej2 --no-show

echo ""
echo "Listo. Resultados en results/ej2_fse_sweep_ej2a/, results/ej2_fse_sweep_bw_ej2b/ y results/ej2_fse_diagnostics_ej2/"

#!/bin/bash
# Ejercicio 1 — Dispersión Cromática (CD) y BCDE
#
# Punto 1: analítico + gráfico — la fase φ(f,L) ∝ L (lineal con L).
# Punto 2: analítico + gráfico — la fibra no cambia con BR, pero la señal
#          ocupa más espectro a mayor BR → φ(BR/2) ∝ BR² (cuadrático).
# Punto 3: simulación — con BCDE activo, todas las curvas BER colapsan
#          sobre la teórica, demostrando reversibilidad completa de la CD.
# Punto 4: analítico + gráfico — NTAPS ∝ L (lineal), NTAPS ∝ BR² (cuadrático).
# Punto 5: analítico + gráfico — FD conviene cuando NTAPS supera el cruce TD/FD.

set -e
cd "$(dirname "$0")"

echo "=== Puntos 1 y 2: respuesta de fase ==="
python src/ej1_phase.py --tag ej1 --no-show

echo ""
echo "=== Punto 3: BER vs Eb/N0 con BCDE ==="
python src/ej1_ber.py \
    --L_km 0 40 80 120 \
    --BR 120e9 --M 16 --num_sym 20000 \
    --ebno_min 4 --ebno_max 16 --ebno_step 1 \
    --tag ej1 --no-show

echo ""
echo "=== Puntos 4 y 5: N_TAPS y costo computacional ==="
python src/ej1_ntaps.py --tag ej1 --no-show

echo ""
echo "Listo. Resultados en results/"

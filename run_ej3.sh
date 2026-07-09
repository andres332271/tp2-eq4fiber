#!/bin/bash
# Ejercicio 3 — FSE MIMO 2x2 con rotación de SOP
#
# Parámetros: BR=128 Gbaud, QAM-16, N=2 (FSE), Nch=4 (TX/canal), N_taps=63 (fijo,
#             el más robusto según Ej2). µ_CMA = 2^-9, EbN0 barrido cerca del
#             teórico (10.5 dB) para poder interpolar la penalidad @ BER=1e-3.
#
# Único punto de la consigna: barrer f_SOP (0-200 kHz) x µ_DD, graficar
# penalidad de SNR @ BER=1e-3 vs. f_SOP, una curva por µ_DD.
#
# Comportamiento esperado (validado en smoke tests durante el desarrollo):
#   - Para f_SOP=0 el sistema se comporta como el FSE SISO del Ej2 (canal sin
#     mezcla), la penalidad depende solo de µ_DD como en Ej2.
#   - A medida que f_SOP crece, el DD necesita un µ_DD suficientemente grande
#     para trackear la rotación; µ_DD chico (~2^-9 o menor) no llega a converger
#     dentro de la ventana de símbolos y da penalidad muy alta o BER que no
#     baja de ~1e-3 en el rango de EbN0 barrido (penalidad → NaN, se recorta
#     de la figura).
#   - Se espera que el µ_DD óptimo NO sea el mismo para todo el rango de
#     f_SOP: valores de µ que son óptimos a f_SOP bajo (poco ruido de
#     desajuste) dejan de alcanzar a trackear la rotación cuando f_SOP crece,
#     por lo que el óptimo se desplaza a µ mayores a medida que aumenta f_SOP.
#   - Debería existir un f_SOP a partir del cual ningún µ_DD del barrido logra
#     mantener el lock (degradación abrupta, no gradual).

set -e
cd "$(dirname "$0")"

echo "=== Ejercicio 3: penalidad vs. f_SOP, curvas por µ_DD ==="
# Sweep: 6 f_SOP x 8 µ x 4 EbN0 = 192 runs internos (CMA compartido por f_SOP/EbN0).
# Tiempo estimado: ~12-15 min (el MIMO cuesta ~4x más por muestra que el SISO del Ej2).
python src/ej3_mimo_sop_sweep.py \
    --L 40000 \
    --ntaps 63 \
    --fsop_list 0 20e3 50e3 100e3 150e3 200e3 \
    --mu_pow_min -11 --mu_pow_max -4 \
    --ebno_grid 8 10 12 14 \
    --ber_target 1e-3 \
    --tag ej3 --no-show

echo ""
echo "=== Diagnóstico: tracking de SOP (constelación bloqueada vs. no bloqueada) ==="
# Caso más exigente del barrido (f_SOP=200 kHz): compara µ_DD=2^-8 (trackea)
# contra µ_DD=2^-11 (insuficiente), mismo CMA compartido.
python src/ej3_mimo_sop_diagnostics.py \
    --f_sop 200e3 --ntaps 63 --mu_good 0.00390625 --mu_bad 0.00048828125 --ebno 14 \
    --tag ej3 --no-show

echo ""
echo "Listo. Resultados en results/ej3_mimo_sop_sweep_ej3/ y results/ej3_mimo_sop_diagnostics_ej3/"

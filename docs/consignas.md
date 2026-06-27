# TP2 — Ecualización: Consignas

**Materia:** Fundamentos de Comunicaciones Digitales de Alta Velocidad

---

## Ejercicio 1 — Dispersión Cromática (CD) y BCDE

Se extiende el simulador del TP1 incorporando:
- Modelo de fibra con **Dispersión Cromática (CD)**: filtro de fase cuadrática pura (sin pérdidas de amplitud).
- **Bulk Chromatic Dispersion Equalizer (BCDE)** en el receptor: compensa la CD aplicando la fase inversa. Puede implementarse en dominio del tiempo (TD) o frecuencia (FD).

### Consignas

1. Barrer la longitud de fibra `L` con 4 valores representativos. Graficar la **fase de la respuesta en frecuencia** del modelo de fibra para cada caso. ¿Qué conclusión se obtiene sobre la dependencia de la fase con `L`?

2. Variar el **Baud Rate (BR)** con 4 valores distintos y repetir el gráfico anterior. ¿Qué efecto produce el BR sobre la respuesta del canal?

3. Demostrar que la CD es un **fenómeno completamente reversible** graficando curvas de **BER vs. Eb/N0** para distintos valores de `L`, con el BCDE activo. ¿Cómo se comparan con la curva de referencia sin fibra? (Usar un único M y BR.)

4. Usando la fórmula de `N_TAPS` vista en clases, graficar la cantidad de taps necesarios en el BCDE en función de:
   - (a) La longitud de fibra `L`.
   - (b) El Baud Rate `BR`.
   
   ¿Cómo crece `N_TAPS` con cada parámetro?

5. Comparar el costo computacional de TD vs. FD:
   - `C_TD = 4 · N_TAPS²` multiplicaciones
   - `C_FD = 4 · N_TAPS · (3·log2(N_TAPS) + 5) + 1000` multiplicaciones
   
   Determinar a partir de qué valores de `L` y `BR` conviene usar FD. Graficar `C_TD` y `C_FD` vs. `N_TAPS` e identificar el punto de cruce.

---

## Ejercicio 2 — FSE (Fractionally Spaced Equalizer) con QAM-16

Se reemplaza el Matched Filter (MF) del TP1 por un **FSE**, usando modulación **QAM-16**. El FSE no requiere selección manual de fase óptima de downsampling.

### Entrenamiento en dos etapas

1. **Etapa CMA** (*Constant Modulus Algorithm*): algoritmo ciego, sin conocimiento de símbolos transmitidos ni slicer. Permite convergencia inicial.
2. **Etapa DD** (*Decision Directed*): usa las decisiones del slicer como referencia. El instante de conmutación CMA→DD es configurable.

### Consignas

1. Barrer conjuntamente el **step size µ** (fase DD) y el **número de taps** del ecualizador. Generar una figura de **penalidad de SNR a BER = 10⁻³** vs. µ:
   - Eje horizontal en escala **log₂(µ)** (barrer µ en potencias de 2).
   - Superponer curvas para `N_taps ∈ {31, 63, 127, 255}`.
   
   ¿Existe un µ óptimo para cada tamaño? ¿Cómo afecta el tamaño del ecualizador a la penalidad y sensibilidad al paso?

2. Agregar una **limitación de ancho de banda (BW)** antes de la etapa de ruido y repetir el análisis anterior. Comparar con el caso sin limitación:
   - ¿Cómo impacta la restricción de BW en la penalidad?
   - ¿Qué tamaño de ecualizador resulta más robusto?

---

## Ejercicio 3 — FSE MIMO 2×2 con rotación de polarización (SOP)

Se extiende el simulador del Ejercicio 2 a un esquema **MIMO** con dos polarizaciones ortogonales H (horizontal) y V (vertical), cada una transportando una señal QAM-16 independiente.

### Modelo del canal: rotación del estado de polarización (SOP)

La birrefringencia en fibra produce una mezcla dinámica de polarizaciones modelada como:

```
[yH(t)]   [ cos(ωs·t)  sin(ωs·t)] [xH(t)]
[yV(t)] = [-sin(ωs·t)  cos(ωs·t)] [xV(t)]
```

donde `ωs = 2π·f_SOP`. La matriz es ortogonal y varía en el tiempo → canal **lineal variante en el tiempo**. `f_SOP` típicamente entre 0 y 200 kHz.

El receptor incorpora un **FSE MIMO 2×2** que converge vía CMA y luego conmuta a DD en instante configurable.

### Consignas

Barrer simultáneamente `f_SOP` y `µ_DD`. Generar figura de **penalidad de SNR a BER = 10⁻³** vs. `f_SOP`, con múltiples curvas por valor de `µ_DD`:

- ¿Existe un `µ_DD` óptimo para todo el rango de `f_SOP`, o el óptimo varía con la frecuencia de rotación?
- ¿A partir de qué valor de `f_SOP` se observa degradación significativa? ¿Depende del paso de adaptación?
- ¿Qué relación existe entre la velocidad de rotación del SOP y la capacidad de tracking del algoritmo DD?

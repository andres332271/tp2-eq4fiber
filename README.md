# TP2 — Ecualización en Comunicaciones Ópticas

**Materia:** Fundamentos de Comunicaciones Digitales de Alta Velocidad

## Objetivo

Extender el simulador de comunicaciones ópticas del TP1 incorporando modelos de canal
realistas (dispersión cromática y rotación de polarización) y técnicas de ecualización
adaptativa para compensarlos. El trabajo progresa desde ecualización lineal estática
hasta ecualizadores adaptativos MIMO en esquemas de doble polarización.

## Ejercicios

### Ejercicio 1 — Dispersión Cromática y BCDE
Modela la fibra óptica con dispersión cromática (CD), que ensancha los pulsos al hacer
viajar distintas frecuencias a distintas velocidades. Se implementa un **Bulk Chromatic
Dispersion Equalizer (BCDE)** que aplica la fase inversa para compensarla. El ejercicio
analiza cómo la fase del canal depende de la longitud de fibra y el baud rate, demuestra
que la CD es completamente reversible, y compara el costo computacional de implementar
el BCDE en el dominio del tiempo (TD) vs. la frecuencia (FD).

### Ejercicio 2 — FSE con QAM-16
Reemplaza el filtro apareado del TP1 por un **Fractionally Spaced Equalizer (FSE)**
adaptativo, entrenado primero de forma ciega con CMA y luego en modo Decision
Directed (DD). El ejercicio busca encontrar la combinación óptima de step size y número
de taps, y evalúa la robustez del ecualizador ante una limitación de ancho de banda en
el canal.

### Ejercicio 3 — FSE MIMO 2×2 con rotación de polarización
Extiende el sistema a **doble polarización (H y V)**, cada una transportando QAM-16
independiente. El canal introduce una rotación dinámica del estado de polarización (SOP)
que mezcla ambas polarizaciones. Un **FSE MIMO 2×2** debe rastrear y compensar esta
rotación. El ejercicio analiza el límite de tracking del algoritmo DD en función de la
velocidad de rotación del SOP y el paso de adaptación.

## Estructura

```
docs/   — Consignas y documentación del informe
src/    — Código fuente de las simulaciones
ref/    — Material de referencia (no versionado)
```

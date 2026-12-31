# Ficha de estudio — Conceptos clave del notebook y estudio de ablación

## 1. Qué es un estudio de ablación (idea general)

Un **estudio de ablación** es un experimento en el que se elimina deliberadamente una parte de un sistema (una variable de entrada, un componente de la arquitectura, un mecanismo del algoritmo) y se mide cómo cambia el rendimiento, manteniendo todo lo demás igual. La lógica es la de un experimento controlado: si solo cambia una cosa, cualquier diferencia de rendimiento se puede atribuir, con cierta confianza, a esa cosa concreta.

Es una técnica estándar en ML/RL para responder "¿esta parte realmente aporta, o el sistema funcionaría igual sin ella?" — por ejemplo, "¿hace falta la red objetivo en DQN?", "¿aporta algo la normalización de retornos en REINFORCE?". En esta PEC2 se aplica a una pregunta de **representación del estado**: ¿qué pasa si el agente deja de ver una variable del entorno?

## 2. El experimento de esta PEC2: quitar la velocidad vertical

- **Qué se elimina**: la componente de índice 10 de la observación — la velocidad vertical del pájaro (`vel_y`) — mediante `ReducedObservationWrapper` (usa `np.delete` sobre la observación y sobre los límites de `observation_space`). El estado pasa de 12 a 11 variables.
- **Qué se mantiene igual**, para que la comparación sea válida: mismo algoritmo (DQN del apartado 2), mismos hiperparámetros, misma semilla de entrenamiento (`SEEDS[0]=13`), mismas semillas y parámetros de evaluación (`FINAL_EVAL_EPISODES`, `FINAL_EVAL_SEED`), mismo presupuesto de episodios (8.000).
- **Por qué justo esta variable**: la velocidad vertical es información *dinámica* (de qué forma está cambiando el estado), no solo posicional — es la candidata natural para poner a prueba si el agente realmente la necesita.

## 3. Resultados reales y por qué son contraintuitivos

| | reward_mean | reward_std | length_mean | score_mean |
|---|---|---|---|---|
| DQN completa (12 variables) | 36.68 | 34.49 | 313.49 | 7.15 |
| DQN sin velocidad vertical (11 variables) | **168.22** | 163.72 | 1375.55 | **35.64** |

El resultado real es el opuesto de lo esperado: quitar información relevante no empeoró el rendimiento, lo mejoró notablemente en las cuatro métricas. Esto **no** se interpreta como "menos información es mejor" — las explicaciones más plausibles, en orden de peso:

1. **Una sola semilla no prueba nada en general** (el mismo punto que ya aparece en el Bloque 3 al comparar DQN vs Double DQN, y que la verificación de REINFORCE de esta misma conversación confirmó empíricamente: dos corridas "con la misma semilla" dieron resultados distintos). Haría falta repetir con varias semillas y comparar distribuciones, no un punto aislado.
2. **"Misma semilla" no significa "mismos números aleatorios consumidos"**: la red con 11 entradas tiene una capa de entrada de tamaño distinto a la de 12 entradas, así que `set_global_seed()` inicializa pesos distintos y el orden en que se consume el generador aleatorio (exploración, muestreo del Replay Buffer) diverge desde el primer paso entre ambas corridas, aunque la semilla numérica sea la misma.
3. **Redundancia de información**: en este entorno concreto, parte de lo que aporta la velocidad vertical puede estar ya implícito en las otras 11 variables (p. ej., las distancias a las tuberías cambian de forma predecible con la física del juego), así que perder esa única variable no es tan determinante como parecería a priori.

## 4. La conexión con la propiedad de Markov (la pregunta conceptual más importante de este bloque)

La propiedad de Markov exige que el estado contenga **toda** la información relevante para predecir la dinámica futura — la transición no debería depender de nada anterior al estado actual.

Al quitar `vel_y`, dos observaciones pueden quedar **idénticas** (misma posición, mismo hueco) y sin embargo corresponder a futuros completamente distintos: un pájaro en esa posición subiendo rápido y otro cayendo rápido necesitan acciones opuestas (aletear o no), pero el estado reducido ya no puede distinguirlos. El entorno deja de ser Markoviano respecto a esa observación reducida — pasa a comportarse como un **POMDP** (proceso de decisión de Markov parcialmente observable), donde el agente tendría que inferir la velocidad oculta a partir de observaciones pasadas (memoria, apilar frames) para recuperar una representación aproximadamente Markoviana.

Esta es la idea que conecta todo el bloque: si el rendimiento cambia al quitar una variable, la causa conceptual no es "menos información" en abstracto, sino específicamente **la pérdida de la propiedad de Markov** del estado.

## 5. Mapa de conceptos clave de todo el notebook (resumen — profundizar en la ficha de cada uno)

| Bloque | Concepto | Para profundizar |
|---|---|---|
| 1 — Entorno | Observación de 12 variables (3 tuberías × horizontal/techo/suelo + `pos_y`,`vel_y`,`rot`), normalización, wrappers (`Float32ObservationWrapper`, `FlappyRewardWrapper`) | [ESTUDIO_1_glosario_y_formulas.md](ESTUDIO_1_glosario_y_formulas.md) sección 2 |
| 2 — DQN | Target de Bellman con una sola red, Replay Buffer, red objetivo, $\epsilon$-greedy | [ESTUDIO_DQN.md](ESTUDIO_DQN.md) |
| 3 — Double DQN | Desacoplar selección (main) y evaluación (target) del target, sobreestimación de Q | [ESTUDIO_DoubleDQN.md](ESTUDIO_DoubleDQN.md) |
| 4 — REINFORCE | Gradiente de política, retorno Monte Carlo, log-derivative trick, normalización de retornos | [ESTUDIO_REINFORCE.md](ESTUDIO_REINFORCE.md) |
| 5 — Ablación | Quitar `vel_y` del estado, propiedad de Markov / POMDP | Esta ficha, secciones 2-4 |
| 6 — Comparación final | DQN (score 7.15) vs Double DQN (score 8.25) vs REINFORCE (score 3.10, 50.000 episodios) vs aleatorio (score 0.00); value-based vs policy-based, eficiencia de datos vs varianza | [ESTUDIO_2_banco_de_preguntas.md](ESTUDIO_2_banco_de_preguntas.md) |

**El hilo conductor de todo el notebook**: todos los bloques giran en torno a la misma pregunta de fondo — *¿qué información necesita el agente, y cómo la usa, para aproximar una buena política?* El Bloque 1 define esa información (el estado); los Bloques 2-4 son tres formas distintas de usarla para aprender (valor vs. política); el Bloque 5 pregunta qué pasa si se la recortamos; el Bloque 6 compara los resultados de usarla de las tres formas.

## 6. Preguntas trampa / errores comunes

- **"El resultado muestra que quitar velocidad vertical mejora el agente"** → no: es un resultado de una sola semilla, posiblemente dominado por el ruido de inicialización/exploración descrito en la sección 3, no evidencia de que ignorar esa variable sea mejor en general.
- **"Si la observación reducida funciona mejor, entonces el entorno seguía siendo Markoviano sin `vel_y`"** → no necesariamente: que a una semilla concreta le haya ido bien no prueba que la propiedad de Markov se preserve; conceptualmente sigue siendo un POMDP (sección 4), independientemente del resultado empírico puntual.
- **"Esto es lo mismo que Double DQN o que la normalización de retornos de REINFORCE"** → no: esos son cambios en *cómo se calcula el target o la pérdida*; el estudio de ablación cambia *qué información recibe el agente como entrada*. Son ejes distintos — algoritmo (cómo aprende) vs. representación del estado (qué ve).
- **"Un estudio de ablación siempre quita la variable menos importante"** → al revés: aquí se elige deliberadamente una variable que se *sospecha* relevante (información dinámica), precisamente para poner a prueba esa sospecha — no se ablaciona lo que ya se sabe que no importa.

# Borrador de declaración de fuentes — PEC2

Esto es un borrador para que lo revises, edites y personalices antes de pegarlo en las celdas correspondientes del notebook (celdas 37, 64, 77, 101 y 111: "Fuentes Apartado 1" a "5"). No es obligatorio copiarlo tal cual — la declaración final tiene que reflejar honestamente lo que vos hiciste y usaste.

Recordatorio de la regla de la PEC: hay que declarar fuentes externas SOLO si las hubo, pero hay que declarar el uso de IA generativa SIEMPRE que la hubo, nombrando el modelo. Si en algún apartado no usaste ninguna fuente externa, basta con decirlo ("no se han utilizado fuentes externas").

---

## Fuentes Apartado 1 (Exploración y adaptación del entorno)

No se han utilizado fuentes externas adicionales más allá del propio enunciado de la PEC y la documentación oficial de Gymnasium y del paquete `flappy-bird-gymnasium` para entender la estructura de la observación de 12 variables.

Se ha utilizado asistencia de IA generativa (Claude, modelo Claude Sonnet 5, a través de Claude Code) para optimizar bloques de código. El contenido fue revisado luego de cada iteración.

---

## Fuentes Apartado 2 (Deep Q-Network)

No se han utilizado fuentes externas adicionales más allá del propio enunciado de la PEC y la documentación oficial de PyTorch (`torch.nn`, `torch.optim`) para los componentes estándar de la red y el optimizador.

Se ha utilizado asistencia de IA generativa (Claude, modelo Claude Sonnet 5, a través de Claude Code) para completar y optimizar bloques de código y para revisar las respuestas de análisis. Además, se utilizó para revisar el entrenamiento de 8.000 episodios. El contenido fue revisado luego de cada iteración.

---

## Fuentes Apartado 3 (Double DQN)

No se han utilizado fuentes externas adicionales más allá del propio enunciado de la PEC.

Se ha utilizado asistencia de IA generativa (Claude, modelo Claude Sonnet 5, a través de Claude Code) para completar `ddqn_compute_targets()` y para revisar las respuestas de análisis y de comparación con DQN. Además, se utilizó para revisar el entrenamiento de 8.000 episodios. El contenido fue revisado luego de cada iteración.

---

## Fuentes Apartado 4 (REINFORCE con normalización de retornos)

No se han utilizado fuentes externas adicionales más allá del propio enunciado de la PEC y la documentación oficial de PyTorch (`torch.distributions.Categorical`) para el muestreo de acciones.

Se ha utilizado asistencia de IA generativa (Claude, modelo Claude Sonnet 5, a través de Claude Code) para completar  bloques de código y para revisar las respuestas de análisis. Además, se utilizó para revisar el entrenamiento de 50.000 episodios. El contenido fue revisado luego de cada iteración.

---

## Fuentes Apartado 5 (Estudio de ablación del estado)

No se han utilizado fuentes externas adicionales más allá del propio enunciado de la PEC.

Se ha utilizado asistencia de IA generativa (Claude, modelo Claude Sonnet 5, a través de Claude Code) para completar `ReducedObservationWrapper` y la evaluación de la DQN con observación reducida, para obtener las métricas reales reportadas, y para revisar las respuestas de análisis. El contenido fue revisado luego de cada iteración.

---

## Nota sobre el Bloque 6

No se identificó una celda de "Fuentes" separada para el Bloque 6 (Comparación final) en el notebook entregado por la cátedra; si considerás que corresponde declarar algo igualmente (mismo uso de IA que en los apartados anteriores, para completar `dqn_summary`/`ddqn_summary`/`reinforce_summary` y redactar el análisis final), podés agregarlo como texto libre antes o después de "Respuestas 6".

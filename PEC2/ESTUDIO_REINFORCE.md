# Ficha de estudio — REINFORCE

## 1. Idea central (intuición)

DQN y Double DQN aprenden "cuánto vale cada acción" ($Q(s,a)$) y la política sale indirectamente (tomar el máximo). REINFORCE pertenece a otra familia: **gradiente de política** (*policy gradient*). En vez de pasar por una estimación de valor, la red ES la política: $\pi_\theta(a\mid s)$, una distribución de probabilidad sobre acciones.

La idea de entrenamiento es muy simple de enunciar: jugá el episodio completo, mirá qué retorno total trajo cada acción tomada, y después **subí la probabilidad de las acciones que en promedio llevaron a buen retorno, y bajá la de las que llevaron a mal retorno**. No hace falta ninguna red objetivo ni Replay Buffer — es un método Monte Carlo puro: usa el episodio real completo, no una estimación de un paso.

## 2. Algoritmo (pseudocódigo)

```
Inicializar policy_network (pesos theta)

para cada episodio:
    generar la trayectoria completa (s_0,a_0,r_1, s_1,a_1,r_2, ..., s_T-1,a_T-1,r_T)
    muestreando a_t ~ Categorical(policy_network(s_t)) en cada paso, hasta terminar

    # retornos descontados, de atrás hacia adelante
    G_T = 0
    para t = T-1 .. 0:
        G_t = r_{t+1} + gamma * G_{t+1}

    # normalizar dentro del episodio (reduce varianza)
    G_hat_t = (G_t - media(G)) / (desv.estándar(G) + epsilon)

    # pérdida del gradiente de política
    loss = - media_t( log(pi_theta(a_t | s_t)) * G_hat_t )

    actualizar policy_network (Adam, clip de gradiente norma 10)

    cada N episodios: evaluar (muestreando o greedy) y guardar el mejor checkpoint
```

## 3. Matemática clave

Retorno descontado (recursivo, Monte Carlo):
$$G_t = r_{t+1} + \gamma\, G_{t+1}$$

Normalización de retornos (dentro de cada episodio):
$$\hat G_t = \frac{G_t - \bar G}{\sigma_G + \epsilon}$$

Pérdida (gradiente de política, Monte Carlo):
$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_t \hat G_t \,\log \pi_\theta(a_t\mid s_t)$$

Por qué el logaritmo: el teorema del gradiente de política dice que $\nabla_\theta J(\theta) \propto \mathbb{E}\big[G_t \,\nabla_\theta \log \pi_\theta(a_t\mid s_t)\big]$ — el log aparece porque sale de derivar $\nabla_\theta \pi_\theta$ usando el truco $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$ (log-derivative trick), y además es numéricamente más estable que multiplicar probabilidades pequeñas directamente.

## 4. Cómo se implementó en esta PEC2

- Red: `12 → 128 → ReLU → 64 → ReLU → 2`, salida con **Softmax** (a diferencia de `DQNNetwork`): tiene que ser una distribución válida (no negativa, suma 1) porque de ahí se muestrea la acción con `torch.distributions.Categorical`.
- $\gamma = 0.99$ (igual que DQN/Double DQN, para que la comparación sea justa en ese hiperparámetro).
- No usa Replay Buffer ni red objetivo — cada actualización usa el episodio recién jugado y se descarta después.
- Entrenado 50.000 episodios (≈73 min en CPU) — muchos más episodios que DQN/DDQN porque cada episodio se usa una sola vez (no hay reuso de experiencia).
- Mejor política restaurada en el episodio 49.750 según evaluación periódica.
- Ubicación en el notebook: Bloque 4 (celdas 78-101); entrenamiento en la celda 97, resultados en la celda 98.

## 5. Resultados reales obtenidos

| Métrica | Aleatorio | REINFORCE |
|---|---|---|
| Reward medio | -7.51 | **18.29** |
| Desv. estándar | 0.95 | 11.12 |
| Duración media (pasos) | 50.0 | 165.99 |
| Tuberías superadas (score medio) | 0.00 | **3.10** |
| Episodios de entrenamiento | — | 50.000 |
| Tiempo de entrenamiento | — | 73 min |

Mejoró claramente sobre el aleatorio, pero quedó por debajo de DQN (score 7.15) y Double DQN (score 8.25) — con 6 veces más episodios y más tiempo de entrenamiento.

## 6. Fortalezas y debilidades

**A favor:**
- Maneja de forma natural políticas estocásticas (útil en entornos donde la acción óptima no es siempre la misma, o donde conviene explorar sin un mecanismo externo como $\epsilon$-greedy).
- Se extiende directamente a espacios de acción continuos (cambiando `Categorical` por otra distribución, p. ej. Gaussiana) — algo que DQN no puede hacer sin modificaciones mayores.
- Conceptualmente más simple: no hay red objetivo, no hay buffer, no hay sincronización.

**En contra:**
- **Altísima varianza**: cada actualización depende de un único episodio completo; dos episodios con la misma política pueden dar gradientes muy distintos.
- **Ineficiente en datos**: cada experiencia se usa una sola vez y se tira — por eso necesitó 50.000 episodios contra los 8.000 de DQN/DDQN.
- Solo puede actualizarse al final del episodio (necesita $G_t$, que depende del futuro completo) — no puede aprender "sobre la marcha" como DQN.
- Más lento en converger a buen desempeño en este problema, al menos en esta comparación con los mismos hiperparámetros compartidos sin tuning específico.

## 7. Preguntas trampa / errores comunes

- **"Comparar 8.000 episodios de DQN con 50.000 de REINFORCE es comparar peras con peras"** → no: en DQN/DDQN cada transición se reutiliza muchas veces vía el Replay Buffer; en REINFORCE cada episodio se usa una sola vez. "Episodio" no es una unidad de esfuerzo comparable entre las dos familias.
- **"La normalización de retornos cambia qué política es óptima"** → no, solo reduce la varianza del gradiente; no cambia el objetivo que se está optimizando (es un *baseline*, no un sesgo).
- **"Usa logaritmo porque los valores son muy chicos y hay que evitar underflow, nada más"** → la razón principal es matemática (viene del teorema del gradiente de política), la estabilidad numérica es un beneficio adicional, no la motivación central.
- **"Si REINFORCE tuvo menor desviación estándar en la evaluación final, es más estable que DQN/DDQN en general"** → cuidado: esa desviación se mide sobre episodios más cortos y más homogéneos (la política converge a un comportamiento más uniforme); no es evidencia de que el *proceso de entrenamiento* en sí tenga menos varianza — de hecho se espera lo contrario (ver punto 6).

## 8. Ejemplos reales de aplicación

Este es el caso con el rastro de producción real más fuerte y concreto de los tres:

- **Sistema de recomendaciones de YouTube:** Chen et al. (2019, WSDM — "Top-K Off-Policy Correction for a REINFORCE Recommender System", Google/YouTube) escalaron REINFORCE a un espacio de acciones de millones de videos, entrenando *off-policy* a partir de datos de registro de políticas anteriores, y lo validaron con experimentos en vivo reales sobre YouTube, no solo simulación.
- **Búsqueda de arquitecturas neuronales (NAS):** Zoph & Le (2017, Google — "Neural Architecture Search with Reinforcement Learning") entrenaron un controlador (una RNN) con la regla de REINFORCE de Williams (1992): la recompensa es la precisión de validación de cada arquitectura hija muestreada. El propio paper señala que esa actualización es de alta varianza, por eso usan un *baseline* — la misma idea que la normalización de retornos de la sección 4.3. Trabajos posteriores de esta línea pasaron a usar PPO en vez de REINFORCE puro.
- **AlphaGo:** en Silver et al. (2016, *Nature* — "Mastering the game of Go with deep neural networks and tree search"), la red de política se entrena primero por aprendizaje supervisado sobre partidas humanas, y después se refina por *self-play* usando aprendizaje por gradiente de política contra versiones anteriores de sí misma. El paper lo llama "policy gradient reinforcement learning" en general; material docente secundario sí lo etiqueta explícitamente como la actualización de REINFORCE (recompensa +1/-1 al final de la partida) — tratar "REINFORCE" como el nombre de la familia, no como el término que usa el paper.

**Para contrastar:** DQN y REINFORCE tienen rastros de despliegue real bastante más ricos que Double DQN, cuya evidencia encontrada es casi enteramente de benchmark de investigación (ver sección 8 de su ficha).

Fuentes: [Top-K Off-Policy Correction for a REINFORCE Recommender System (Google Research)](https://research.google/pubs/top-k-off-policy-correction-for-a-reinforce-recommender-system/) · [arXiv 1812.02353](https://arxiv.org/abs/1812.02353) · [Neural Architecture Search with Reinforcement Learning (arXiv 1611.01578)](https://arxiv.org/pdf/1611.01578) · [Mastering the game of Go with deep neural networks and tree search (Google Research)](https://research.google/pubs/mastering-the-game-of-go-with-deep-neural-networks-and-tree-search/)

## 9. Nota sobre reproducibilidad (importante para la defensa oral)

Los resultados de la sección 5 (reward_mean=18.29, score_mean=3.10) vienen de una única ejecución con `SEEDS[0] = 13`. Como verificación, se repitió exactamente el mismo entrenamiento (mismo código, misma semilla, mismos 50.000 episodios) y se obtuvo un resultado distinto:

| Métrica | Ejecución original | Ejecución de verificación |
|---|---|---|
| Semilla | 13 | 13 (idéntica) |
| Reward medio | 18.29 | 13.79 |
| Score medio (tuberías) | 3.10 | 2.13 |
| Duración media (pasos) | 165.99 | 129.99 |
| Mejor checkpoint | episodio 49.750 | episodio 48.500 |
| Tiempo de entrenamiento | 73.1 min | 59.7 min |

**¿Por qué cambia el resultado con la misma semilla?** `set_global_seed` fija los generadores de números aleatorios de Python, NumPy y PyTorch, pero en PyTorch sobre CPU con varios hilos eso no basta para garantizar reproducibilidad bit a bit: operaciones como la acumulación de gradientes durante el backward pueden ejecutarse en distinto orden entre ejecuciones según cómo el runtime reparte el trabajo entre hilos, lo que introduce pequeñas diferencias numéricas que, en un proceso de entrenamiento largo y no lineal (50.000 pasos de actualización de una política), se amplifican hasta producir políticas finales distintas. Para eliminar esta fuente de variación haría falta forzar un modo determinista explícito (`torch.use_deterministic_algorithms(True)` y limitar el número de hilos), algo que no se activó en ninguna de las dos ejecuciones.

**Qué implica esto para la entrega:** la conclusión cualitativa (REINFORCE por debajo de DQN y Double DQN en este presupuesto de episodios) se sostuvo en ambas ejecuciones, pero la magnitud exacta no — un cambio de ~25% en `score_mean` solo por repetir el entrenamiento. Es un buen argumento concreto, con números propios, para el punto que ya señala la respuesta 6.5 del notebook: con una sola semilla por algoritmo, ninguna de las comparaciones de esta PEC2 debería leerse como una diferencia garantizada entre métodos, sino como una única muestra de un proceso con varianza propia. Si se pregunta en la defensa oral, esta tabla sirve como evidencia directa y medida, no solo como advertencia teórica.

# PEC2 — Glosario y formulario de repaso

Recurso de estudio generado a partir del trabajo real hecho en la PEC2 (Flappy Bird: DQN, Double DQN, REINFORCE, ablación). Pensado para repasar rápido antes del examen o de la defensa oral.

## 1. Glosario (de general a específico)

| Término | Definición corta |
|---|---|
| **Agente** | Quien decide qué acción tomar en cada paso (en esta PEC: DQN, Double DQN, REINFORCE, o la política aleatoria). |
| **Entorno** | El sistema con el que interactúa el agente (`FlappyBird-v0`). |
| **Estado / observación** ($s$) | Lo que el agente percibe en cada instante: vector de 12 números reales (o 11 en la ablación) — detalle exacto de cada componente en la sección 2. |
| **Acción** ($a$) | `NO_FLAP` (0) o `FLAP` (1). |
| **Recompensa** ($r$) | Señal numérica que el entorno devuelve tras cada acción. |
| **Episodio** | Una partida completa, desde `reset()` hasta `terminated` o `truncated`. |
| **Política** ($\pi$) | La regla (implícita o explícita) que usa el agente para elegir acciones. |
| **Retorno descontado** ($G_t$) | Suma de recompensas futuras desde $t$, ponderadas por $\gamma$: mide "cuánto vale" seguir desde ahí. |
| **Factor de descuento** ($\gamma$) | Entre 0 y 1; cuanto más bajo, menos importan las recompensas lejanas. Se usó $\gamma=0.99$. |
| **$Q(s,a)$** | Valor esperado de tomar la acción $a$ en el estado $s$ y actuar óptimamente después (DQN/Double DQN lo aproximan con una red). |
| **$\pi_\theta(a\mid s)$** | Probabilidad de elegir la acción $a$ en el estado $s$, según los parámetros $\theta$ de la red de política (REINFORCE). |
| **Política ε-greedy** | Con probabilidad $\epsilon$ actúa al azar (explora); si no, elige la acción de mayor $Q$ (explota). |
| **Exploración vs explotación** | Dilema central de RL: probar cosas nuevas vs. aprovechar lo ya aprendido. |
| **Experience Replay / Replay Buffer** | Memoria (`deque`) con las últimas transiciones $(s,a,r,s',done)$; se muestrean minibatches aleatorios de ahí para entrenar. |
| **Red principal (`main_network`)** | La red que se entrena en cada paso. |
| **Red objetivo (`target_network`)** | Copia congelada de la red principal, sincronizada cada `target_sync` pasos; estabiliza el cálculo del target. |
| **Burn-in** | Relleno inicial del Replay Buffer con transiciones aleatorias, antes de empezar a entrenar de verdad. |
| **Sobreestimación de Q** | Sesgo de DQN: usar el mismo `max` para elegir y valorar la acción tiende a inflar los valores Q. Double DQN lo corrige. |
| **Gradiente de política (Policy Gradient)** | Familia de métodos (REINFORCE) que aprenden $\pi_\theta$ directamente, sin pasar por $Q(s,a)$. |
| **Método Monte Carlo** | Usa el episodio completo para calcular el retorno real (REINFORCE), en vez de estimarlo con un paso (TD/Bellman, como DQN). |
| **Normalización de retornos** | Centrar y escalar $G_t$ dentro de cada episodio para reducir varianza del gradiente de política. |
| **Checkpoint / mejor modelo** | Copia de los pesos de la red guardada cuando una evaluación periódica mejora el mejor resultado visto hasta ese momento. |
| **Propiedad de Markov** | El estado debe contener toda la información relevante para predecir el futuro, sin depender del historial. Desarrollo completo en [ESTUDIO_4_conceptos_clave_y_ablacion.md](ESTUDIO_4_conceptos_clave_y_ablacion.md) sección 4. |
| **POMDP** | Proceso de decisión donde el estado observado no es Markoviano (información oculta) — es lo que se provoca al quitar la velocidad vertical en el Bloque 5. Ver [ESTUDIO_4_conceptos_clave_y_ablacion.md](ESTUDIO_4_conceptos_clave_y_ablacion.md) sección 4. |
| **Ablación** | Quitar deliberadamente una parte de la información (o del modelo) para medir su efecto en el rendimiento. Ficha dedicada: [ESTUDIO_4_conceptos_clave_y_ablacion.md](ESTUDIO_4_conceptos_clave_y_ablacion.md). |
| **`terminated` vs `truncated`** | `terminated`: fin natural del episodio (el pájaro chocó). `truncated`: corte externo (p. ej. límite de pasos), no usado de forma relevante en este entorno. |

## 2. El vector de observación en detalle (las 12 componentes exactas)

Fuente: código real de `flappy_bird_gymnasium` (`flappy_bird_env.py`, método `_get_observation_features`), no documentación aproximada. Con `use_lidar=False`, las tres tuberías visibles se ordenan por posición horizontal ascendente y cada una aporta 3 valores (horizontal, borde superior del hueco, borde inferior del hueco); el jugador aporta los 3 restantes:

| # | Componente | Qué mide |
|---|---|---|
| 1 | `pipes[0]` horizontal | Posición horizontal de la tubería más cercana |
| 2 | `pipes[0]` borde superior | Altura del borde inferior del tubo de arriba (techo del hueco) de esa tubería |
| 3 | `pipes[0]` borde inferior | Altura del tubo de abajo (piso del hueco) de esa tubería |
| 4 | `pipes[1]` horizontal | Posición horizontal de la siguiente tubería |
| 5 | `pipes[1]` borde superior | Techo del hueco de la siguiente tubería |
| 6 | `pipes[1]` borde inferior | Piso del hueco de la siguiente tubería |
| 7 | `pipes[2]` horizontal | Posición horizontal de la tercera tubería visible |
| 8 | `pipes[2]` borde superior | Techo del hueco de la tercera tubería |
| 9 | `pipes[2]` borde inferior | Piso del hueco de la tercera tubería |
| 10 | `pos_y` | Posición vertical del jugador |
| 11 | `vel_y` | **Velocidad vertical del jugador** — la componente que se elimina en la ablación del Bloque 5 |
| 12 | `rot` | Rotación/inclinación del sprite del jugador |

Con `normalize_obs=True` (el default en `FlappyBird-v0`), las 9 componentes de tuberías se dividen por ancho/alto de pantalla, `vel_y` se divide por la velocidad vertical máxima, y `rot` se divide por 90 — todas quedan en un rango acotado, lo cual es justo lo que vuelve seguro usar `float32` en el `Float32ObservationWrapper` del Bloque 1 (solo hacía falta ajustar el `dtype`, no reescalar nada).

Relación directa con el Bloque 5: las 9 componentes de tuberías describen la geometría del obstáculo; de las 3 del jugador, al sacar `vel_y` (componente 11) solo quedan posición y rotación — misma posición puede corresponder a estar subiendo o cayendo, y esas dos situaciones necesitan acciones opuestas. Eso es exactamente lo que rompe la propiedad de Markov en la ablación.

## 3. Formulario

**Retorno descontado** (Monte Carlo, usado en REINFORCE):
$$G_t = r_{t+1} + \gamma G_{t+1} \qquad\text{(recursivo, calculado de atrás hacia adelante)}$$

**Normalización de retornos** (dentro de cada episodio):
$$\hat G_t = \frac{G_t - \bar G}{\sigma_G + \epsilon}$$

**Target de Bellman en DQN:**
$$y = r + \gamma\,(1-\text{done})\,\max_{a'} Q_{\theta^-}(s',a')$$

**Target de Bellman en Double DQN** (selección y evaluación separadas):
$$a^* = \arg\max_{a'} Q_\theta(s',a') \qquad y = r + \gamma\,(1-\text{done})\, Q_{\theta^-}(s',a^*)$$

**Pérdida de DQN / Double DQN:**
$$\mathcal{L}(\theta) = \text{SmoothL1}\big(Q_\theta(s,a),\ y\big)$$

**Pérdida de REINFORCE** (gradiente de política, Monte Carlo):
$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_t \hat G_t \,\log \pi_\theta(a_t\mid s_t)$$

## 4. Arquitecturas usadas

Ambas redes: `12 (u 11) → 128 → ReLU → 64 → ReLU → 2`

- `DQNNetwork`: salida lineal, sin activación (los valores Q no son probabilidades).
- `PolicyNetwork`: salida con `Softmax(dim=-1)` (debe sumar 1 y ser no negativa, porque representa una distribución de probabilidad).

## 5. Hiperparámetros compartidos por DQN y Double DQN

| Hiperparámetro | Valor |
|---|---|
| Learning rate (Adam) | 5e-4 |
| $\gamma$ | 0.99 |
| $\epsilon$ inicial → mínimo | 1.0 → 0.01 (decaimiento ×0.998 por episodio) |
| Capacidad del Replay Buffer | 100.000 |
| Batch size | 64 |
| Burn-in | 5.000 transiciones |
| Sincronización de target network | cada 1.000 pasos |
| Clipping de gradiente | norma máx. 10.0 |

## 6. Tabla de resultados reales (para citar de memoria)

| Agente | Episodios | Reward medio | Desv. estándar | Tuberías medias | Tiempo entrenamiento |
|---|---|---|---|---|---|
| Aleatorio | — | -7.51 | 0.95 | 0.00 | — |
| DQN | 8.000 | 36.68 | 34.49 | 7.15 | 36 min |
| Double DQN | 8.000 | 41.84 | 46.20 | 8.25 | 53 min |
| REINFORCE | 50.000 | 18.29 | 11.12 | 3.10 | 73 min |
| DQN sin velocidad vertical (ablación) | 8.000 | 168.22 | 163.72 | 35.64 | 34 min |

**El dato de la ablación es el más fácil de olvidar y el más probable de preguntar**: quitar la velocidad vertical *mejoró* el resultado en esta ejecución, de forma contraintuitiva — y la explicación no es "menos información es mejor" sino variabilidad de una sola semilla + posible redundancia de esa variable con el resto de la observación. Ver `ESTUDIO_2_banco_de_preguntas.md`, pregunta de Bloque 5, y el desarrollo completo (principio de ablación + conexión con Markov) en [ESTUDIO_4_conceptos_clave_y_ablacion.md](ESTUDIO_4_conceptos_clave_y_ablacion.md).

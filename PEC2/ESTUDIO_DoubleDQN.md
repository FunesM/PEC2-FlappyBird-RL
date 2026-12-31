# Ficha de estudio — Double DQN

## 1. Idea central (intuición)

Double DQN no es un algoritmo distinto de DQN: es **el mismo DQN con un solo cambio quirúrgico** en cómo se calcula el target.

El problema que corrige: en DQN, una única red (la objetivo) hace dos trabajos a la vez — **elegir** cuál es la mejor acción siguiente (`argmax`) y **decir cuánto vale** esa elección. Cuando una red tiene ruido de estimación (y siempre lo tiene, sobre todo al principio del entrenamiento), usar el `max` sobre sus propias estimaciones ruidosas tiende a quedarse sistemáticamente con los valores sobreestimados — no es ruido simétrico, es un sesgo hacia arriba.

La solución: separar los dos roles en dos redes distintas. Es poco probable que ambas coincidan en sobreestimar exactamente la misma acción, así que ese sesgo se cancela parcialmente.

## 2. Algoritmo (pseudocódigo)

Idéntico a DQN, con una sola línea distinta marcada:

```
Inicializar main_network y target_network (copia de main_network)
Inicializar Replay Buffer D, epsilon = 1.0
Burn-in: 5.000 transiciones aleatorias

para cada episodio:
    s = env.reset()
    mientras no termine el episodio:
        a = epsilon-greedy sobre Q_main(s, ·)
        s', r, done = env.step(a)
        guardar (s, a, r, s', done) en D
        muestrear minibatch B de D
        para cada (s, a, r, s', done) en B:
            a* = arg max_a' Q_main(s', a')          # <- elige la MAIN network
            y  = r + gamma * (1 - done) * Q_target(s', a*)   # <- evalúa la TARGET network
        loss = SmoothL1( Q_main(s, a), y )
        actualizar main_network (igual que DQN)
        sincronizar target_network cada 1.000 pasos (igual que DQN)
        s = s'
    epsilon decae igual que en DQN
    evaluación periódica y mejor checkpoint, igual que en DQN
```

## 3. Matemática clave

Target de DQN (recordatorio, para contrastar):
$$y_{\text{DQN}} = r + \gamma\,(1-\text{done})\,\max_{a'} Q_{\theta^-}(s',a')$$

Target de Double DQN — selección y evaluación desacopladas:
$$a^* = \arg\max_{a'} Q_\theta(s',a') \qquad\qquad y_{\text{DDQN}} = r + \gamma\,(1-\text{done})\, Q_{\theta^-}(s',a^*)$$

$Q_\theta$ = main network (elige). $Q_{\theta^-}$ = target network (evalúa lo que la main eligió). La pérdida es exactamente la misma `SmoothL1` que en DQN — lo único que cambia es de dónde sale $y$.

## 4. Cómo se implementó en esta PEC2

- Misma arquitectura, mismo Replay Buffer, misma política $\epsilon$-greedy, mismos hiperparámetros que DQN (lr=5e-4, $\gamma=0.99$, batch 64, burn-in 5.000, sync cada 1.000 pasos, clip de gradiente 10).
- En el código: `DoubleDQNAgent(DQNAgent): pass` — hereda todo de DQN; lo único nuevo es `ddqn_compute_targets()`, que implementa la fórmula de arriba en vez de `dqn_compute_targets()`.
- Esto es posible porque Double DQN **no cambia nada de la representación del problema**: ni cómo se generan ni cómo se almacenan las experiencias, ni el dilema exploración/explotación. Solo cambia la fórmula de un número ($y$).
- Entrenado 8.000 episodios (≈53 min en CPU — más lento que DQN por el cómputo extra de `argmax` sobre la main network en cada actualización).
- Ubicación en el notebook: Bloque 3 (celdas 65-77); entrenamiento en la celda 70, comparación con DQN en la celda 74.

## 5. Resultados reales obtenidos

| Métrica | DQN | Double DQN |
|---|---|---|
| Reward medio | 36.68 | **41.84** |
| Desv. estándar | 34.49 | 46.20 |
| Duración media (pasos) | 313.49 | 355.12 |
| Tuberías superadas (score medio) | 7.15 | **8.25** |
| Tiempo de entrenamiento | 36 min | 53 min |

En esta ejecución, Double DQN superó a DQN en las dos métricas que importan (`reward_mean` y `score_mean`), aunque con mayor desviación estándar (más variable episodio a episodio) y más costo de cómputo.

## 6. Fortalezas y debilidades

**A favor:**
- Reduce la sobreestimación sistemática de $Q$ sin costo arquitectónico (ni una capa más, ni un parámetro más) — el único costo es un `argmax` extra por actualización.
- Hereda toda la eficiencia de datos de DQN (Replay Buffer).
- Cambio mínimo y fácil de verificar/auditar en el código.

**En contra:**
- No elimina la sobreestimación, solo la reduce (sigue habiendo correlación entre ambas redes porque la target es una copia retrasada de la main).
- Un resultado mejor en una sola ejecución **no prueba superioridad general** — ver la sección de limitaciones abajo.
- Comparte las limitaciones estructurales de DQN: solo acciones discretas, sensible a hiperparámetros.

## 7. Preguntas trampa / errores comunes

- **"Double DQN usa dos redes nuevas"** → no, usa las mismas dos redes que ya tenía DQN (main y target); el cambio es solo en la fórmula del target, no en la arquitectura.
- **"Si el reward medio es similar, los algoritmos son equivalentes"** → no necesariamente: hay que mirar también `reward_std` y `score_mean`; dos agentes pueden llegar a un promedio parecido por caminos de varianza muy distinta.
- **"Esta ejecución demuestra que Double DQN es mejor que DQN en general"** → no: es una sola semilla, un solo hardware, sin tuning de hiperparámetros específico para cada uno. Hace falta repetir con varias semillas y comparar distribuciones de resultados, no un punto único, para una afirmación así.
- **Confundir "quién elige" con "quién evalúa"** → en el examen oral, la pregunta más probable es justamente poder explicar, con las palabras exactas, que es la *main network* la que decide el `argmax` y la *target network* la que pone el valor numérico — no al revés.

## 8. Ejemplos reales de aplicación

Acá la búsqueda dio un resultado más chico de lo esperado, y es un hallazgo en sí mismo. **La evidencia sólida es básicamente el propio paper**: van Hasselt, Guez y Silver (2015, Google DeepMind — "Deep Reinforcement Learning with Double Q-learning"), que corrige la sobreestimación de Q mostrada por DQN y logra puntajes más altos en varios juegos de Atari.

No encontré ningún caso documentado de Double DQN desplegado de forma *standalone* en un sistema de producción fuera de benchmarks de juegos. En la práctica, esta corrección casi siempre aparece **embebida dentro de sistemas más grandes** (como Rainbow DQN, que combina Double DQN con otras mejoras) en vez de citarse como un despliegue propio con nombre y apellido.

**Vale la pena mencionar esto en la defensa oral como matiz**: la mejora de Double DQN está mucho mejor probada en benchmarks de investigación que en el mundo real — a diferencia de DQN y REINFORCE, que sí tienen casos de producción documentados fuera de juegos (ver sección 8 de sus respectivas fichas).

Fuente: [Deep Reinforcement Learning with Double Q-learning (van Hasselt et al., arXiv 1509.06461)](https://ar5iv.labs.arxiv.org/html/1509.06461)

# Ficha de estudio — DQN (Deep Q-Network)

## 1. Idea central (intuición)

$Q(s,a)$ pregunta "si estoy en el estado $s$ y tomo la acción $a$, y después actúo óptimamente, ¿cuánto retorno total espero?". Si conociera $Q$ perfectamente, la política óptima sería trivial: en cada estado, elegir $\arg\max_a Q(s,a)$.

El problema es que con una observación continua (12 números reales en este entorno) no se puede guardar $Q$ en una tabla. DQN aproxima $Q(s,a)$ con una red neuronal $Q_\theta(s,a)$, y la entrena para que sus predicciones sean consistentes con la ecuación de Bellman.

Dos trucos resuelven los problemas que aparecen al mezclar redes neuronales (que asumen datos ~i.i.d.) con RL (datos secuenciales y correlacionados, objetivo que se mueve):
- **Experience Replay**: guardar transiciones y entrenar con minibatches aleatorios, no con la secuencia tal cual ocurrió.
- **Red objetivo (target network)**: una copia congelada de la red, que define el "objetivo" de cada actualización y se sincroniza solo cada tanto — si no, la red persigue su propia cola.

## 2. Algoritmo (pseudocódigo)

```
Inicializar main_network (pesos aleatorios) y target_network (copia de main_network)
Inicializar Replay Buffer D (capacidad 100.000), epsilon = 1.0
Burn-in: ejecutar política aleatoria, guardar 5.000 transiciones en D

para cada episodio:
    s = env.reset()
    mientras no termine el episodio:
        a = acción aleatoria con prob. epsilon, si no arg max_a Q_main(s, a)
        s', r, done = env.step(a)
        guardar (s, a, r, s', done) en D
        muestrear minibatch B de D (64 transiciones)
        para cada (s, a, r, s', done) en B:
            y = r + gamma * (1 - done) * max_a' Q_target(s', a')
        loss = SmoothL1( Q_main(s, a), y )
        actualizar main_network (Adam, clip de gradiente norma 10)
        cada 1.000 pasos: target_network ← copia de main_network
        s = s'
    epsilon = max(0.01, epsilon * 0.998)
    cada N episodios: evaluar con epsilon=0 y guardar el mejor checkpoint
```

## 3. Matemática clave

Target de Bellman (una sola red hace todo: elige el máximo Y lo evalúa):
$$y = r + \gamma\,(1-\text{done})\,\max_{a'} Q_{\theta^-}(s',a')$$

Pérdida (Smooth L1 / Huber, menos sensible a outliers que MSE):
$$\mathcal{L}(\theta) = \text{SmoothL1}\big(Q_\theta(s,a),\ y\big)$$

$\theta$ = pesos de `main_network` (se entrenan). $\theta^-$ = pesos de `target_network` (congelados entre sincronizaciones).

## 4. Cómo se implementó en esta PEC2

- Red: `12 → 128 → ReLU → 64 → ReLU → 2`, salida **lineal** (sin Softmax — los Q no son probabilidades, pueden ser negativos o mayores que 1).
- Optimizador: Adam, lr = 5e-4. Clipping de gradiente a norma máxima 10.
- $\gamma = 0.99$. $\epsilon$: 1.0 → 0.01, decaimiento ×0.998 por episodio.
- Replay Buffer: `deque(maxlen=100000)`, batch size 64, burn-in 5.000 transiciones.
- Sincronización de `target_network`: cada 1.000 pasos de entrenamiento (no cada episodio).
- Entrenado 8.000 episodios (≈36 min en CPU). Mejor checkpoint restaurado al final según evaluación periódica (`score_mean`, desempate `reward_mean`).
- Ubicación en el notebook: Bloque 2 (celdas 38-64); entrenamiento en la celda 60, resultados discutidos en la celda 61.

## 5. Resultados reales obtenidos

| Métrica | Aleatorio | DQN |
|---|---|---|
| Reward medio | -7.51 | **36.68** |
| Desv. estándar | 0.95 | 34.49 |
| Duración media (pasos) | 50.0 | 313.49 |
| Tuberías superadas (score medio) | 0.00 | **7.15** |

Conclusión empírica: el agente sí aprendió — mejora clara y consistente sobre la línea base aleatoria en las dos métricas relevantes.

## 6. Fortalezas y debilidades

**A favor:**
- Reutiliza cada transición muchas veces (Replay Buffer) → más eficiente en datos que REINFORCE.
- Puede actualizarse en cada paso, no hace falta esperar a que termine el episodio.
- Converge con relativa estabilidad gracias a la red objetivo.

**En contra:**
- **Sobreestimación sistemática de Q**: usar `max` para elegir y evaluar la misma acción con la misma red tiende a inflar los valores (la causa que corrige Double DQN).
- Solo sirve para acciones discretas (el `argmax` sobre $Q(s,\cdot)$ no tiene un equivalente directo en espacios de acción continuos).
- Varios hiperparámetros sensibles (tamaño de buffer, frecuencia de sincronización, velocidad de decaimiento de $\epsilon$).

## 7. Preguntas trampa / errores comunes

- **"La pérdida bajó, entonces aprendió mejor"** → falso en general: el target se mueve (depende de la red objetivo y de la política), así que la pérdida puede tener picos; lo que importa es la tendencia y, sobre todo, la métrica de evaluación (`score_mean`), no la curva de loss.
- **"epsilon=0 en evaluación es un detalle menor"** → no: sin eso se estaría midiendo una mezcla de exploración y explotación, no la política aprendida.
- **"Los valores Q son probabilidades"** → no, son estimaciones de retorno esperado en escala libre; no suman 1 ni están acotados en [0,1]. Por eso no llevan Softmax (eso es REINFORCE).
- **Confundir `terminated` con `done` a secas** → el factor $(1-\text{done})$ en el target es lo que le dice a la red "acá no hay futuro", y es clave para que el valor de los estados terminales no se infle.

## 8. Ejemplos reales de aplicación

- **El caso de referencia:** los 49 juegos de Atari 2600 (Mnih et al., 2015, *Nature* — "Human-level control through deep reinforcement learning", DeepMind). Recibiendo solo píxeles crudos y el puntaje, DQN superó a los algoritmos previos en la mayoría de los juegos — es el paper que origina toda la familia usada en esta PEC2.
- **Fuera de juegos, con evidencia real pero parcial:** refrigeración de centros de datos. Google/DeepMind, junto con Trane Technologies, corrieron pruebas en vivo sobre instalaciones comerciales reales usando RL basado en redes de valor. No está confirmado que el algoritmo desplegado sea DQN "puro" tal cual el de Atari — la familia *value-based* que arrancó con DQN se usa ahí, pero el paper no lo especifica con ese detalle.
- **Lo que aparece citado pero no pude verificar:** control de brazos robóticos — solo en fuentes secundarias de baja calidad; no es citable sin más confirmación.
- **Para contrastar con Double DQN y REINFORCE (sección 8 de sus fichas):** DQN tiene un rastro de aplicación real más rico que Double DQN, cuya evidencia encontrada es casi enteramente de benchmark de investigación.

Fuentes: [Human-level control through deep reinforcement learning (Nature, Mnih et al. 2015)](https://www.doi.org/10.1038/NATURE14236) · [Controlling Commercial Cooling Systems Using Reinforcement Learning (arXiv 2211.07357)](https://arxiv.org/pdf/2211.07357) · [Towards Vision-Based Deep Reinforcement Learning for Robotic Motion Control (arXiv 1511.03791)](https://arxiv.org/pdf/1511.03791)

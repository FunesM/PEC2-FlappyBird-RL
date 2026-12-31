# Flappy Bird aprende solo: cómo funciona la PEC2, explicado en 4 niveles

Este reporte explica todo lo que se hizo en la PEC2 (Flappy Bird con DQN, Double DQN y REINFORCE) empezando por una explicación para un niño, y subiendo el nivel poco a poco hasta llegar al detalle técnico completo. Podés leer solo el Nivel 1 si querés la idea general, o seguir hasta el Nivel 4 si querés entender exactamente qué hace el código y por qué.

---

## Nivel 1 — Para explicarle a un niño de 6 años

Imaginate el juego de **Flappy Bird**: un pajarito vuela solo hacia adelante, y nosotros solo podemos hacer una cosa: darle un **salto hacia arriba** (o no hacer nada). Si no saltamos, el pajarito cae. Si saltamos demasiado, se va para arriba y choca contra el techo o contra una tubería. El objetivo es pasar entre los huecos de las tuberías sin chocar.

Ahora imaginate que, en lugar de jugar nosotros, le enseñamos a jugar a una **computadora**. Pero no le explicamos las reglas ni le decimos "saltá ahora" — eso sería hacer trampa. En cambio, dejamos que la computadora **juegue sola miles y miles de veces**, empezando sin saber nada (al principio literalmente aprieta el botón al azar, como un bebé apretando botones).

Cada vez que choca, pierde. Cada vez que pasa una tubería, gana un poquito de premio. Con el tiempo, de tanto intentar y fallar, la computadora empieza a notar un patrón: *"ah, cuando estoy muy abajo y cayendo, me conviene saltar"*. Nadie le dijo esa regla — la descubrió sola, jugando muchísimas veces y recordando qué le funcionó y qué no.

Eso es, en esencia, lo que hace esta práctica: enseñarle a una computadora a jugar Flappy Bird **por prueba y error**, sin darle ninguna estrategia de antemano. A esto se le llama **aprendizaje por refuerzo**.

Y no probamos solo una forma de aprender: probamos **tres maneras distintas** de que la computadora aprenda, para ver cuál le funciona mejor — como comparar tres métodos de estudio distintos para ver cuál te hace sacar mejor nota.

---

## Nivel 2 — Para un/a preadolescente (11-13 años)

Vamos a darle nombres a las piezas del juego, porque así es más fácil hablar de ellas:

- **El agente**: es "el jugador" — en este caso, la computadora que decide si salta o no.
- **El entorno**: es el juego mismo — las tuberías, la gravedad, el pajarito.
- **El estado** (u observación): es "lo que el agente puede ver en cada instante" — en este juego, son 12 números que describen dónde está el pájaro, qué tan rápido sube o baja, y dónde están las próximas tuberías. El agente NO ve una imagen como nosotros; ve estos 12 números, como una ficha de datos.
- **La acción**: lo único que puede hacer el agente — saltar o no saltar.
- **La recompensa**: el "premio" o "castigo" que recibe después de cada acción. En este juego, sobrevivir da un poquito de recompensa, y chocar termina el juego.
- **Un episodio**: una partida completa, desde que empieza hasta que el pájaro choca.

El agente empieza **sin ninguna idea** de qué hacer. Juega una partida, al azar, y anota qué pasó. Juega otra. Y otra. Miles de veces. Cada partida es una oportunidad de **aprender un poquito más** sobre qué acciones llevan a buenos resultados y cuáles llevan a chocar.

Hay un detalle importante: al principio el agente tiene que **explorar** (probar cosas al azar, incluso si parecen tontas) porque si no, nunca descubriría estrategias mejores que la primera que encontró. Con el tiempo, va **explotando** lo que aprendió (haciendo cada vez más lo que sabe que funciona, y cada vez menos cosas al azar). Esto se llama el balance entre **exploración y explotación**, y es uno de los problemas centrales de todo este campo.

En esta práctica, probamos **tres "maneras de aprender" distintas** (como si fueran tres alumnos distintos estudiando para el mismo examen, cada uno con su propio método):

1. **DQN**: aprende a "poner un puntaje" a cada acción posible en cada situación (*"saltar en esta situación vale 5 puntos, no saltar vale 2"*) y siempre elige la de mayor puntaje.
2. **Double DQN**: una versión mejorada de DQN que corrige un pequeño defecto por el cual DQN tiende a ser demasiado optimista con sus propios puntajes.
3. **REINFORCE**: en vez de poner puntajes, aprende directamente "qué tan probable es que convenga saltar" en cada situación, como una intuición en forma de porcentaje.

También hicimos un cuarto "jugador" de referencia: uno que **juega completamente al azar**, sin aprender nada. Sirve como punto de comparación: si los otros tres no son mucho mejores que jugar al azar, es señal de que algo anda mal.

---

## Nivel 3 — Para quien ya sabe programar y algo de probabilidad

### El marco formal: Proceso de Decisión de Markov (MDP)

Un problema de aprendizaje por refuerzo se modela como un **MDP**: en cada paso de tiempo $t$, el agente observa un estado $s_t$, elige una acción $a_t$, el entorno responde con una recompensa $r_{t+1}$ y un nuevo estado $s_{t+1}$. El objetivo del agente es aprender una **política** $\pi$ — una regla para elegir acciones — que maximice la suma de recompensas futuras, normalmente **descontadas** por un factor $\gamma \in (0,1)$ para darle más peso a las recompensas cercanas en el tiempo que a las lejanas:

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots$$

En este entorno concreto (`FlappyBird-v0`, de la librería `flappy-bird-gymnasium`):
- El **estado** es un vector de 12 números reales (posiciones y velocidad del pájaro, posición de las próximas tuberías), normalizados entre -1 y 1.
- Hay **2 acciones**: `NO_FLAP` (no hacer nada) y `FLAP` (impulsar hacia arriba).
- La recompensa principal viene de sobrevivir y de superar tuberías (el entorno además reporta cuántas tuberías superó cada partida, como métrica de "qué tan bien jugó" independiente de la recompensa).

### Por qué no se puede usar una tabla (y la necesidad de redes neuronales)

En la PEC anterior (PEC1) probablemente usaste una **tabla** que guardaba, para cada estado y cada acción, un valor $Q(s,a)$ ("qué tan bueno es hacer la acción $a$ en el estado $s$"). Eso funciona cuando hay pocos estados posibles.

Acá el estado es un vector de **números continuos** (reales, con infinitos valores posibles) — no hay forma de hacer una tabla con todas las combinaciones posibles. La solución es reemplazar la tabla por una **red neuronal**: una función que recibe el vector de 12 números y devuelve una estimación, sin necesidad de haber visto exactamente ese estado antes (la red **generaliza** entre estados parecidos).

### Las tres familias de algoritmos usadas

**1) DQN (Deep Q-Network).** La red neuronal aprende a aproximar $Q(s,a)$: "cuánto retorno futuro espero si hago la acción $a$ en el estado $s$, y después actúo óptimamente". El agente elige siempre la acción con mayor $Q$ estimado (salvo cuando está explorando al azar, según una probabilidad $\epsilon$ que decae con el entrenamiento — política **ε-greedy**).

Para que el entrenamiento sea estable, DQN usa dos trucos clave:
- **Experience Replay**: en vez de aprender solo de la última jugada, el agente guarda sus últimas ~100.000 transiciones $(s, a, r, s', \text{fin})$ en una memoria, y en cada paso entrena con un **minibatch aleatorio** de esa memoria. Esto evita que la red aprenda de experiencias muy correlacionadas (todas de la misma partida reciente).
- **Red objetivo (target network)**: una copia "congelada" de la red principal, que se actualiza solo cada cierto número de pasos. Se usa para calcular el valor objetivo de Bellman, evitando que la red "persiga su propia cola" (cambiar el objetivo al mismo tiempo que cambia la estimación).

**2) Double DQN.** Es casi idéntico a DQN, pero corrige un sesgo conocido: en DQN, la misma red que elige "cuál es la mejor acción" también la **evalúa**, y como siempre toma el máximo, tiende a sobreestimar sistemáticamente los valores Q. Double DQN separa esas dos tareas: la red principal elige la acción, y la red objetivo solo evalúa el valor de esa acción ya elegida.

**3) REINFORCE.** Es de una familia distinta: **gradientes de política**. En vez de aprender valores Q, la red aprende directamente una distribución de probabilidad $\pi_\theta(a \mid s)$ sobre las acciones. El agente **muestrea** una acción de esa distribución (en vez de elegir siempre la de mayor valor), y al final de cada episodio completo ajusta la red para aumentar la probabilidad de las acciones que llevaron a buenos retornos, y disminuir la de las que llevaron a malos retornos.

Una diferencia práctica importante: DQN y Double DQN pueden actualizarse **en cada paso** (usando el buffer de experiencias), mientras que REINFORCE necesita esperar a que **termine todo el episodio** para calcular los retornos y actualizar — por eso necesitó muchísimos más episodios de entrenamiento (50.000, contra 8.000 de los otros dos).

### Lo que se entrenó realmente

No nos quedamos en la teoría: las tres trainings se corrieron **completas**, en la computadora, en CPU (sin GPU). Esto fue en background porque Flappy Bird no tiene un límite fijo de pasos por episodio (un agente bueno puede jugar partidas mucho más largas que uno malo), así que la duración total no se podía predecir de antemano.

| Agente | Episodios | Tiempo real de entrenamiento |
|---|---|---|
| DQN | 8.000 | 36 minutos |
| Double DQN | 8.000 | 53 minutos |
| REINFORCE | 50.000 | 73 minutos |

### Resultados finales (evaluación sobre 100 partidas, con una semilla fija para que sea reproducible)

| Agente | Recompensa media | Tuberías superadas (media) |
|---|---|---|
| Aleatorio (sin aprender) | -7.51 | 0.00 |
| DQN | 36.68 | 7.15 |
| Double DQN | 41.84 | 8.25 |
| REINFORCE | 18.29 | 3.10 |

Los tres superan ampliamente al agente aleatorio — es decir, **los tres aprendieron algo real**. Double DQN fue el que mejor jugó en esta ejecución concreta, DQN quedó segundo, y REINFORCE quedó más atrás (coherente con que cada episodio de REINFORCE "aprovecha" mucho menos la experiencia, al no reutilizar transiciones pasadas como sí hacen DQN y Double DQN).

### El experimento extra: ¿qué pasa si le "tapamos un ojo" al agente?

Además, se hizo un experimento de **ablación**: se entrenó una cuarta DQN, idéntica a la primera, pero **sin darle la velocidad vertical del pájaro** en la observación (11 números en vez de 12). La intuición es que esa variable debería ser importante: dos situaciones con la misma altura, pero una subiendo y otra cayendo, necesitan reacciones opuestas.

El resultado real fue sorprendente: en esta ejecución concreta, la DQN sin esa variable **rindió mejor**, no peor (35.64 tuberías de media contra 7.15). Esto no significa que "menos información es mejor" — lo más probable es variabilidad propia de entrenar una sola vez con una sola semilla (la red con una entrada menos consume los números aleatorios de forma distinta desde el arranque, aunque se use la "misma" semilla). Es un buen recordatorio de que **un solo experimento nunca prueba una conclusión general** — haría falta repetirlo con varias semillas para confiar en el resultado.

---

## Nivel 4 — Nivel técnico (máster / implementación)

### Ecuaciones de Bellman usadas en cada algoritmo

**DQN**, para una transición $(s,a,r,s',\text{done})$ muestreada del replay buffer:
$$y = r + \gamma \cdot (1-\text{done}) \cdot \max_{a'} Q_{\theta^-}(s', a')$$
$$\mathcal{L}(\theta) = \text{SmoothL1}\big(Q_\theta(s,a),\ y\big)$$
donde $\theta$ son los parámetros de la red principal (*main_network*) y $\theta^-$ los de la red objetivo (*target_network*), sincronizada cada `target_sync=1000` pasos de entorno (`agent.target_network.load_state_dict(agent.main_network.state_dict())`).

**Double DQN** rompe el acoplamiento entre selección y evaluación:
$$a^* = \arg\max_{a'} Q_\theta(s', a') \qquad y = r + \gamma \cdot (1-\text{done}) \cdot Q_{\theta^-}(s', a^*)$$
Implementado exactamente así en `ddqn_compute_targets()`: `main_network(next_states).argmax(dim=1, keepdim=True)` seguido de `target_network(next_states).gather(1, next_actions)`.

**REINFORCE**, con retorno Monte Carlo $G_t = \sum_{k\geq t} \gamma^{k-t} r_{k+1}$ calculado hacia atrás (`G = reward + gamma*G`, recorriendo el episodio en reversa), normalizado dentro de cada episodio ($\hat G_t = (G_t - \bar G)/(\sigma_G + \epsilon)$) para reducir varianza sin llegar a ser una línea de base aprendida tipo $V(s)$ (eso sería Actor-Critic, fuera del alcance de esta PEC). La pérdida es el gradiente de política de Monte Carlo:
$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_t \hat G_t \log \pi_\theta(a_t \mid s_t)$$

### Arquitecturas

Ambas redes (`DQNNetwork` y `PolicyNetwork`) usan el mismo MLP: `12 → 128 → ReLU → 64 → ReLU → 2`, con la única diferencia de que `PolicyNetwork` añade `Softmax(dim=-1)` en la salida (porque sus salidas deben ser una distribución de probabilidad válida — no negativa y que suma 1 — mientras que los valores $Q$ de DQN no tienen esa restricción, pueden ser negativos o mayores que 1, y están en la escala de la recompensa, no en $[0,1]$).

### Hiperparámetros compartidos entre DQN y Double DQN

`lr=5e-4` (Adam), `gamma=0.99`, `epsilon` de `1.0` a `0.01` con decaimiento geométrico `0.998` por episodio, `buffer_capacity=100_000`, `batch_size=64`, `burn_in=5_000` transiciones aleatorias antes de empezar a entrenar, `target_sync=1_000` pasos, `clip_grad_norm_(max_norm=10.0)` para evitar explosiones de gradiente.

### Selección de checkpoint (no es solo "entrenar y listo")

Un detalle importante de la implementación: el rendimiento de DQN/Double DQN **no mejora monótonamente** — la política puede degradarse tras alcanzar un buen resultado, porque sigue actualizándose con experiencia nueva que puede ser poco representativa. Por eso `train_dqn()`/`train_ddqn()`/`train_reinforce()` evalúan la política cada 250 episodios (sobre 50 episodios cortos, con semilla distinta a la de evaluación final) y **conservan una copia de los pesos** cada vez que el `score_mean` de esa evaluación mejora (con el `reward_mean` como criterio de desempate). Al terminar el entrenamiento completo, se **restaura ese mejor checkpoint** antes de la evaluación final — no se usa el modelo del último episodio.

Esto se ve reflejado en los resultados reales: por ejemplo, DQN restauró el checkpoint del episodio 6.500 (de 8.000), con una evaluación intermedia de 9.28 tuberías — más que las 7.15 de la evaluación final de 100 episodios con otra semilla, lo cual es coherente con que ambas evaluaciones usan distinta cantidad de episodios y distinta semilla, no una contradicción.

### Resultados completos con las cuatro métricas de evaluación

Evaluación final: 100 episodios, semilla 1234, $\epsilon=0$ (DQN/DDQN) o política determinista (REINFORCE: acción de mayor probabilidad, sin muestrear).

| Agente | Episodios | Reward medio | Desv. estándar | Duración media (pasos) | Tuberías medias | Tiempo entrenamiento |
|---|---|---|---|---|---|---|
| Aleatorio | — | -7.51 | 0.95 | 50.00 | 0.00 | — |
| DQN | 8.000 | 36.68 | 34.49 | 313.49 | 7.15 | 36.2 min |
| Double DQN | 8.000 | 41.84 | 46.20 | 355.12 | 8.25 | 52.9 min |
| REINFORCE | 50.000 | 18.29 | 11.12 | 165.99 | 3.10 | 73.1 min |

**Lectura técnica de estos números:**

- **Double DQN > DQN** en reward y score medio, consistente con la motivación teórica de reducir sobreestimación de $Q$ — pero también con mayor `reward_std`, así que la mejora en media no implica mayor estabilidad; de hecho es la política menos consistente de las tres entrenadas en esta ejecución.
- **REINFORCE queda muy por debajo** de ambas DQN con el mismo "presupuesto" relativo: al no reutilizar transiciones (sin replay buffer), cada episodio aporta una sola actualización de gradiente de alta varianza, por lo que necesita muchos más episodios para una mejora comparable — y aun así, con 50.000 episodios (6.25x más que DQN), tardó más tiempo real (73 min vs 36-53 min) y rindió menos. Esto ilustra por qué **"número de episodios" no es una unidad de esfuerzo de aprendizaje comparable entre familias de algoritmos tan distintas**.
- La `reward_std` de REINFORCE (11.12) es menor que la de las DQN (34-46) en la evaluación *final* — pero esto mide la varianza de la política ya convergida sobre 100 episodios, no la varianza del **gradiente** durante el entrenamiento (que sí es estructuralmente mayor en REINFORCE, por ser Monte Carlo de episodio completo en vez de minibatches del buffer).

### El estudio de ablación y la propiedad de Markov

Se repitió el entrenamiento de DQN quitando la componente de índice 10 (velocidad vertical del pájaro) de la observación, vía un `gym.ObservationWrapper` (`ReducedObservationWrapper`, que aplica `np.delete(obs, 10)` y actualiza `observation_space` en consecuencia).

Desde la teoría, esto rompe la **propiedad de Markov** de la observación: la propiedad de Markov exige que el estado contenga toda la información necesaria para predecir la dinámica futura, sin depender del historial. Si dos observaciones son idénticas en posición pero corresponden a velocidades verticales distintas (una subiendo, otra cayendo), son indistinguibles para el agente pero requieren acciones óptimas distintas — el entorno deja de ser un MDP totalmente observable y pasa a comportarse como un **POMDP** (proceso de decisión parcialmente observable) desde el punto de vista del agente.

El resultado experimental real, sin embargo, fue **contraintuitivo**: la DQN sin velocidad vertical rindió mejor (score medio 35.64 vs 7.15). La explicación más plausible no es que "menos información ayude", sino una combinación de:
1. **Variabilidad de semilla única**: la red con una dimensión de entrada distinta consume la secuencia de números aleatorios de PyTorch de forma distinta desde la inicialización de pesos, aunque se fije la "misma" semilla global — por lo que ambos entrenamientos siguen trayectorias estocásticas distintas desde el primer paso, no solo por la variable eliminada.
2. **Redundancia parcial de la información eliminada**: en este entorno concreto, buena parte de la información de velocidad podría estar implícita en cómo cambian las distancias a las tuberías entre pasos, atenuando el impacto de perder esa única variable explícita.

Esto es exactamente el tipo de resultado que **una sola ejecución no puede explicar con certeza** — la extensión natural (sugerida también para el Bloque 3) sería repetir el experimento con las tres semillas de `SEEDS` y comparar la distribución de resultados, no un único punto.

### Limitaciones generales de todo el estudio

1. Cada algoritmo se entrenó **una única vez**, con una única semilla — ninguna de las comparaciones (DQN vs DDQN, con/sin velocidad vertical, comparación final de los cuatro agentes) es estadísticamente robusta; son válidas como ilustración de esta ejecución concreta, no como conclusión general. Esto se comprobó de forma concreta, no solo teórica: se repitió el entrenamiento completo de REINFORCE con el mismo código y la misma semilla (`SEEDS[0] = 13`), y la segunda ejecución dio reward medio 13.79 y score medio 2.13, en vez de 18.29 y 3.10 — una diferencia de magnitud apreciable (~25% en score) sin cambiar ninguna línea de código ni la semilla. La causa es que fijar la semilla no basta para una reproducibilidad bit a bit en PyTorch sobre CPU con varios hilos (ver ficha `ESTUDIO_REINFORCE.md`, sección 9, para el detalle completo).
2. Entrenamiento en **CPU**, sin búsqueda de hiperparámetros específica por algoritmo — se usaron los mismos valores razonables para los tres, lo que puede favorecer a unos más que a otros.
3. El entorno no tiene límite máximo de pasos por episodio, por lo que agentes con políticas muy distintas acumulan tiempo de cómputo de forma desigual durante el entrenamiento (un agente mejor genera episodios más largos, que cuestan más tiempo de simulación).

---

### Dónde está cada cosa en el notebook

- **Bloque 1** (exploración del entorno, política aleatoria, *reward shaping*, conversión a `float32`): celdas 9-37.
- **Bloque 2** (DQN completo: replay buffer, red, ε-greedy, entrenamiento, análisis): celdas 38-64.
- **Bloque 3** (Double DQN y comparación con DQN): celdas 65-77.
- **Bloque 4** (REINFORCE: red de política, retornos descontados, normalización, pérdida, entrenamiento): celdas 78-101.
- **Bloque 5** (ablación — observación sin velocidad vertical): celdas 102-111.
- **Bloque 6** (comparación final de los cuatro agentes): celdas 112-117.

Todos los resultados numéricos de este reporte son los **reales**, obtenidos entrenando los modelos de punta a punta (no estimaciones ni valores de ejemplo).

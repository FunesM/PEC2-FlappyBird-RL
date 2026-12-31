# PEC2 — Banco de preguntas de autoevaluación

Todas estas preguntas salen de los apartados "Análisis" que ya resolviste en el notebook. Están pensadas para practicar respuestas **cortas y orales** (la actividad de vídeo asociada pide responder 1-3 preguntas en máximo 3 minutos, valorando que interpretes el código, expliques los resultados y los relaciones con los conceptos de DRL — no que recites de memoria).

**Cómo usar esto:** tapá la sección de "Respuestas clave" (está al final) e intentá responder cada pregunta en voz alta, en 30-60 segundos, como si fuera la defensa oral. Después comparás.

---

## Bloque 1 — El entorno

1.1. ¿Por qué no sería apropiado usar una tabla $Q(s,a)$ en este entorno, aunque solo haya dos acciones?
1.2. ¿Qué diferencia hay entre `terminated` y `truncated`?
1.3. ¿Qué diferencia hay entre `observation_space` y una observación concreta?
1.4. ¿Qué utilidad tiene evaluar primero una política aleatoria?
1.5. ¿Por qué los resultados varían entre episodios aunque la política sea siempre aleatoria?
1.6. ¿Por qué interesa mirar recompensa acumulada Y tuberías superadas juntas, no solo una?
1.7. ¿Qué busca incentivar la penalización por `FLAP` del apartado 1.3? ¿Qué pasaría si fuese demasiado alta?
1.8. ¿Qué ventaja tiene usar un wrapper de Gymnasium en vez de modificar el entorno original?
1.9. ¿Por qué importa que el dtype declarado en `observation_space` coincida con el dtype real de las observaciones?

## Bloque 2 — DQN

2.1. ¿Por qué se entrena con minibatches aleatorios del Replay Buffer en vez de transiciones consecutivas?
2.2. ¿Qué pasa cuando el buffer alcanza su capacidad máxima?
2.3. ¿Qué representa cada neurona de salida de `DQNNetwork`? ¿Por qué no lleva Softmax?
2.4. Antes de entrenar, ¿tienen algún significado los valores Q que devuelve la red?
2.5. ¿Qué pasa con el comportamiento del agente cuando $\epsilon$ es muy alto? ¿Y cuando tiende a 0?
2.6. ¿Por qué en la evaluación se usa $\epsilon=0$?
2.7. ¿Para qué se usa la `target_network` y por qué no se actualiza en cada paso como la `main_network`?
2.8. ¿Qué función cumple el factor $(1-\text{done})$ en el cálculo del target?
2.9. ¿Por qué se hace un *burn-in* antes de empezar a entrenar?
2.10. ¿El agente DQN entrenado aprendió a resolver la tarea? ¿Cómo lo justificás con números?
2.11. ¿La función de pérdida de una DQN tiene que bajar siempre de forma monótona?
2.12. ¿Por qué conviene guardar el mejor checkpoint en vez de usar el modelo del último episodio?

## Bloque 3 — Double DQN

3.1. ¿Cuál es la diferencia exacta entre el cálculo del target en DQN y en Double DQN?
3.2. ¿Por qué separar "quién elige la acción" de "quién la evalúa" reduce la sobreestimación de Q?
3.3. ¿Por qué se puede reutilizar la misma arquitectura, buffer y política ε-greedy que en DQN?
3.4. En tu ejecución, ¿qué agente rindió mejor, DQN o Double DQN? ¿Con qué métrica lo decidís?
3.5. ¿Una recompensa media parecida entre dos agentes implica que son equivalentes?
3.6. ¿Por qué una sola ejecución de entrenamiento no alcanza para afirmar que un algoritmo es mejor que otro en general?

## Bloque 4 — REINFORCE

4.1. ¿Qué representa cada salida de `PolicyNetwork`? ¿En qué se diferencia conceptualmente de `DQNNetwork`?
4.2. ¿Por qué REINFORCE sí usa Softmax en la salida y DQN no?
4.3. ¿Por qué el cálculo de $G_t$ se hace recorriendo las recompensas de atrás hacia adelante?
4.4. ¿Qué efecto tiene $\gamma < 1$ sobre las recompensas lejanas?
4.5. ¿Qué problema de REINFORCE intenta reducir la normalización de retornos?
4.6. ¿Qué significa que, tras normalizar, algunos retornos sean positivos y otros negativos?
4.7. ¿Por qué se usa el logaritmo de la probabilidad de la acción en la pérdida, y no la probabilidad directamente?
4.8. ¿Qué efecto tiene un retorno normalizado positivo sobre la probabilidad de la acción que se tomó?
4.9. ¿REINFORCE mostró más variabilidad en el entrenamiento que DQN/Double DQN? ¿Por qué tendría sentido que así fuera?
4.10. ¿Por qué REINFORCE actualiza al final del episodio y DQN puede actualizar paso a paso?
4.11. ¿Cuál es la diferencia conceptual entre aprender $Q(s,a)$ y aprender directamente $\pi(a\mid s)$?

## Bloque 5 — Ablación (quitar la velocidad vertical)

5.1. ¿Qué le pasó al rendimiento cuando se entrenó la DQN sin la velocidad vertical? ¿Coincide con lo que esperarías en teoría?
5.2. Dos situaciones con la misma altura pero distinta velocidad vertical (subiendo vs. cayendo): ¿por qué pueden necesitar acciones opuestas?
5.3. ¿Qué relación tiene este experimento con la propiedad de Markov?
5.4. Si el resultado fue "mejor" al quitar información, ¿eso prueba que esa variable no servía? ¿Qué otra explicación hay?

## Bloque 6 — Comparación final

6.1. Según recompensa media y tuberías superadas, ¿qué agente ganó en esta ejecución?
6.2. ¿Qué agente fue más estable? ¿La desviación estándar de la evaluación final alcanza sola para responder eso?
6.3. ¿Es correcto comparar directamente "8.000 episodios de DQN" con "50.000 episodios de REINFORCE" como si fueran la misma unidad de esfuerzo?
6.4. Si tuvieras que elegir un solo agente para este problema, ¿cuál elegirías y por qué?
6.5. ¿Qué limitaciones tiene toda esta comparación? (pensá en semilla, hardware, hiperparámetros, duración de episodio)

---

## Respuestas clave (versión corta, para repasar — no para leer textual en la defensa)

**1.1.** El espacio de observación es continuo (12 reales); una tabla necesitaría enumerar infinitos estados o discretizar y explotar en tamaño, y no generaliza entre estados parecidos. Por eso se usa una red neuronal.
**1.2.** `terminated`: fin natural (chocó). `truncated`: corte externo (p. ej. límite de pasos), sin estado terminal real.
**1.3.** `observation_space` describe el espacio posible (forma/rango/tipo); una observación concreta es un punto específico dentro de ese espacio.
**1.4.** Da una línea base de "rendimiento sin aprender nada", para saber si los agentes entrenados realmente mejoran algo.
**1.5.** Porque la propia política elige acciones al azar en cada paso, y pequeñas diferencias tempranas cambian toda la trayectoria siguiente.
**1.6.** La recompensa puede estar "inflada" por sobrevivir muchos pasos sin lograr el objetivo real (superar tuberías); mirar ambas evita confundir supervivencia con desempeño.
**1.7.** Busca desincentivar aletear de más cuando no hace falta. Si fuera muy alta, el agente podría evitar aletear incluso cuando es necesario, empeorando la política real por minimizar el costo.
**1.8.** Modifica el comportamiento sin tocar el código del entorno original: es reversible, combinable con otros wrappers, y mantiene el entorno base intacto y comparable.
**1.9.** Porque herramientas como `contains()`, los buffers y las redes de PyTorch asumen que coinciden; si no, hay errores silenciosos de tipo/precisión difíciles de depurar.
**2.1.** Transiciones consecutivas están muy correlacionadas (violan el supuesto de muestras ~independientes de SGD); minibatches aleatorios del buffer rompen esa correlación y reutilizan experiencia pasada.
**2.2.** El `deque(maxlen=...)` descarta la más antigua (FIFO) — razonable porque viene de una política mucho menos entrenada, ya no representativa.
**2.3.** Cada salida es el $Q$ estimado de una acción concreta: una estimación de valor en escala libre (puede ser negativa o >1), no una probabilidad — por eso no lleva Softmax.
**2.4.** No: antes de entrenar son pesos aleatorios, ruido sin relación con el entorno real.
**2.5.** $\epsilon$ alto ≈ comportamiento aleatorio (explora). $\epsilon\to0$ ≈ siempre la acción de mayor Q (explota); si baja demasiado rápido, puede quedar atascado en una política subóptima por falta de exploración.
**2.6.** Para medir el rendimiento real de la política aprendida, sin que el ruido de la exploración distorsione la métrica.
**2.7.** Estabiliza el target: si la misma red predice y define el objetivo a la vez, el objetivo se mueve con cada actualización (perseguir la propia cola). Por eso se sincroniza solo cada 1.000 pasos.
**2.8.** Anula el valor futuro en transiciones terminales: si `done=1`, el target es solo la recompensa inmediata, porque no hay "después" real.
**2.9.** Para que el buffer tenga experiencias variadas antes de la primera actualización — si no, los primeros minibatches serían poco diversos y sesgarían el arranque del entrenamiento.
**2.10.** Sí: `score_mean=7.15` y `reward_mean=36.68` superan claramente al aleatorio (`0.00` / `-7.51`), y la curva de evaluación periódica mostró tendencia ascendente.
**2.11.** No. El target cambia con la política y la red objetivo, así que puede haber picos; importa la tendencia general y las métricas de evaluación, no solo la pérdida.
**2.12.** Porque el rendimiento puede degradarse después de un buen resultado (actualizaciones con experiencia poco representativa); el mejor checkpoint evita entregar por accidente algo peor que lo ya alcanzado.
**3.1.** DQN usa la misma red (target) para elegir el máximo Y evaluarlo. Double DQN usa la main network para elegir la acción y la target network solo para evaluarla.
**3.2.** Es poco probable que dos redes distintas sobreestimen exactamente la misma acción a la vez, así que se reduce el sesgo sistemático hacia arriba del operador `max`.
**3.3.** Double DQN solo cambia cómo se calcula el target; no toca la representación del problema, cómo se generan/guardan experiencias, ni el balance exploración/explotación.
**3.4.** Double DQN (score 8.25 vs 7.15, reward 41.84 vs 36.68) — criterio principal `score_mean`, secundario `reward_mean`.
**3.5.** No necesariamente: pueden llegar a un reward medio parecido con varianza, score o velocidad de convergencia muy distintos — hay que mirar también `reward_std` y `score_mean`.
**3.6.** El resultado depende de la semilla (pesos iniciales, orden de exploración); haría falta repetir con varias semillas y comparar distribuciones, no un punto único.
**4.1.** Cada salida es la probabilidad de esa acción bajo la política actual (suma 1). DQN estima "cuánto vale" cada acción; REINFORCE estima directamente "qué tan probable conviene" cada acción.
**4.2.** Porque la acción se obtiene muestreando una distribución de probabilidad válida (no negativa, suma 1), y Softmax garantiza eso manteniendo diferenciabilidad.
**4.3.** Porque $G_t$ se define recursivamente a partir de $G_{t+1}$; yendo de atrás hacia adelante se reutiliza el cálculo ya hecho en vez de sumar todo de nuevo para cada $t$.
**4.4.** Reduce el peso de recompensas lejanas (potencias crecientes de $\gamma$), priorizando lo inmediato y limitando la varianza de retornos en episodios largos.
**4.5.** La alta varianza de los retornos Monte Carlo, que hace muy ruidoso el gradiente de política.
**4.6.** Que, dentro de ese episodio, esa acción tuvo un retorno por encima o por debajo de la media propia del episodio — permite subir/bajar probabilidades relativas, no solo subir todo cuando todo es positivo.
**4.7.** El teorema del gradiente de política se expresa en términos de $\nabla_\theta \log \pi_\theta$; además, trabajar en log-espacio es numéricamente más estable (evita productos de números muy pequeños).
**4.8.** Aumenta la probabilidad de la acción tomada (y un retorno negativo la reduce).
**4.9.** Sí, se espera: cada actualización depende de un único episodio completo (alta varianza Monte Carlo), frente al promedio sobre minibatches de experiencias distintas en DQN.
**4.10.** $G_t$ depende de todas las recompensas futuras del episodio, que no se conocen hasta que termina. DQN usa Bellman con una sola transición, por lo que puede actualizarse con cualquier minibatch ya almacenado.
**4.11.** $Q(s,a)$: enfoque basado en valores, la política sale indirectamente (el máximo). $\pi(a\mid s)$: gradiente de política, la red ES la política (distribución explícita), sin pasar por una estimación de valor — permite políticas estocásticas naturales, a costa de más varianza.
**5.1.** En esta ejecución, mejoró (score 35.64 vs 7.15) — contrario a lo esperado en teoría. Ver 5.4.
**5.2.** Porque la posición futura inmediata es muy distinta según suba o caiga; aletear cuando ya sube rápido puede chocar contra el techo del hueco, y no aletear cuando cae rápido puede chocar contra el suelo del hueco — misma posición, acción óptima opuesta.
**5.3.** Al quitar la velocidad, dos observaciones iguales pueden corresponder a dinámicas futuras distintas: el estado deja de ser Markoviano, se vuelve un POMDP.
**5.4.** No prueba que sobraba: lo más probable es variabilidad de una sola semilla (la red con una entrada menos consume el RNG distinto desde la inicialización) y/o redundancia parcial de esa variable con el resto de la observación. Haría falta repetir con varias semillas para confiar en la conclusión.
**6.1.** Double DQN (reward 41.84, score 8.25), por delante de DQN y bien por delante de REINFORCE.
**6.2.** Depende de qué "estabilidad" se mida: por desviación de evaluación final, REINFORCE parece más estable, pero eso es porque sus episodios son más cortos/homogéneos (poco representativo de la varianza real del entrenamiento, que es mayor en REINFORCE).
**6.3.** No: DQN/DDQN reutilizan cada transición muchas veces vía el Replay Buffer; REINFORCE usa cada episodio una sola vez. "Episodio" no es una unidad de esfuerzo comparable entre familias de algoritmos.
**6.4.** Double DQN: mejor rendimiento, coste de entrenamiento razonable (similar a DQN), muy por debajo del coste/beneficio de REINFORCE.
**6.5.** Una sola semilla por algoritmo (no hay significancia estadística), CPU sin GPU ni paralelismo, mismos hiperparámetros para los tres sin tuning específico, y episodios de longitud variable sin tope de pasos.

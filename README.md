Motor de IA Neuro-Simbólica para Auditoría y Cruce Semántico de Facturación Médica.
Este repositorio contiene un motor de cruce de bases de datos avanzado diseñado para la auditoría de facturación de insumos médicos.

El sistema resuelve el problema clásico de la falta de estandarización ontológica en el sector salud, superando las limitaciones de los algoritmos de Machine Learning tradicional (como TF-IDF) mediante la integración de Modelos de Lenguaje (Deep Learning) y un Motor de Reglas Duras de Negocio (Regex) para mitigar el riesgo de glosa financiera.

El Problema de Negocio:
Una EPS requiere evaluar la viabilidad financiera de unificar su proveedor de insumos médicos en un solo operador logístico basándose en sus tarifas registradas.

El reto radica en que los proveedores no comparten códigos estandarizados y utilizan descripciones clínicas con variaciones léxicas severas, abreviaturas y diferentes formatos de medidas (ej. TORNILLO POLIAXIAL ILIACO 9.5 X 70MM vs TORNILLO POLIAXIAL SPEED 7.5X35).

Arquitectura de la Solución (IA Neuro-Simbólica):
Para garantizar un cruce preciso y auditable, se implementó una arquitectura en 3 fases (Late Fusion Pipeline):

Fase 1: Recuperación Semántica (Recall) - Bi-Encoder: Se utiliza paraphrase-multilingual-MiniLM-L12-v2 para convertir las descripciones de los insumos en vectores densos (Embeddings) y buscar los 5 mejores candidatos a través de similitud coseno. Esto permite agrupar insumos por su "significado" y no solo por coincidencia de caracteres.

Fase 2: Precisión y Re-Ranking - Cross-Encoder:
Los candidatos preseleccionados pasan por stsb-xlm-r-multilingual, una red neuronal que evalúa la pareja de textos simultáneamente, otorgando un score logit de similitud semántica de alta fidelidad.

Fase 3: Motor de Auditoría Dimensional (Filtro Anti-Glosa):
La IA es semántica, pero ciega a las magnitudes. Para evitar falsos positivos críticos (ej. homologar un tornillo de 15mm con uno de 50mm), se programó un Parser Dimensional con Expresiones Regulares (Regex). Este módulo extrae diámetros, longitudes y cantidad de orificios, aplicando lógica de subconjuntos. Cualquier asimetría clínica aplica una penalización destructiva al score de la IA, expulsando el registro del umbral de aprobación.

Impacto Financiero y Hallazgos:
El análisis de la salida de este modelo permitió estructurar un caso de negocio sólido:

Cobertura: Se logró cruzar exitosamente un catálogo de ~24,000 ítems, un 70% más de cobertura que métodos léxicos tradicionales.

Tasa de Falsos Positivos (FPR): Reducida en el estrato de alto riesgo tras la implementación del motor de auditoría dimensional.

Estrategia Recomendada: Los datos desmitificaron la hipótesis de unificar a un solo proveedor. El modelo demostró que implementar una estrategia de compra híbrida —asignando el 70% del volumen masivo al proveedor logístico y reteniendo al proveedor especialista para un nicho del 30%— maximiza la eficiencia, mitigando un sobrecosto proyectado de ~$7,500 millones COP.

Stack Tecnológico
Lenguaje: Python 3.12+

Procesamiento de Datos: Pandas, NumPy

Deep Learning / NLP: Sentence-Transformers (Hugging Face), PyTorch

Expresiones Regulares: re (Módulo nativo de Python)

Instrucciones de Ejecución y Notas Técnicas
Clonar el repositorio.

Instalar las dependencias listadas en requirements.txt.

Ejecutar el script principal: python main_matcher.py

Nota Técnica de Infraestructura: > Este script utiliza modelos NLP basados en arquitectura Transformer. Para realizar inferencia sobre bases de datos reales de EPS (+30,000 registros), Desarrollado para optimización de procesos de facturación, contratación y analítica avanzada en salud.
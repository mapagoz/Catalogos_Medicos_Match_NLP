
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"

# --- CONFIGURACIÓN ---
FILE_PATH = 'Bases.xlsx'
TOP_K = 5

# Penalizamos discrepancias técnicas severas
KEYWORDS_CRITICAS = [
    'ATM', 'VÁLVULA', 'VALVULA', 'PROTESIS', 'PRÓTESIS',
    'TITANIO', 'ACERO', 'RECONSTRUCCION', 'SISTEMA',
    'PLAQUETA', 'TORNILLO', 'CLAVO'
]

print("Iniciando proceso... Configurando modelos.")

# --- MOTOR DE AUDITORÍA DE DIMENSIONES (REGEX) ---
def extraer_especificaciones(texto):
    """
    Motor de extracción avanzado para insumos médicos y ortopedia.
    Separa orificios de medidas longitudinales/diametrales.
    """
    texto = str(texto).lower()
    texto = texto.replace(',', '.') # Normalizar decimales

    # 1. Normalizar separadores ortopédicos
    # Convertimos *, /, /L y combinaciones raras en una simple 'x'
    texto = re.sub(r'\s*(?:x|\*|/l|/)\s*', 'x', texto)

    # 2. Extraer Orificios (Holes)
    # Busca un número seguido de h, hole, holes, orif, etc.
    orificios = re.findall(r'\b(\d+)\s*(?:h|hole|holes|orif|orificios|orificio)\b', texto)
    set_orificios = set(orificios)

    # Quitamos los orificios del texto para no confundirlos con los milímetros
    texto = re.sub(r'\b\d+\s*(?:h|hole|holes|orif|orificios|orificio)\b', '', texto)

    # 3. Extraer Dimensiones (mm, cm, diámetros, longitudes)
    set_dims = set()

    # Busca números antes o después de una 'x' o pegados a 'mm', 'cm'
    # Esto captura tanto el "5.5" como el "35" en un "5.5x35"
    patron_dims = r'\b(\d+(?:\.\d+)?)\s*(?:mm|cm|x)\b|\bx(\d+(?:\.\d+)?)\b'
    for match in re.findall(patron_dims, texto):
        for val in match:
            if val: set_dims.add(val)

    # Busca diámetros explícitos con 'ø' o longitudes con 'lg' o 'l'
    patron_extras = r'(?:ø|lg|l)\s*(\d+(?:\.\d+)?)\b'
    for val in re.findall(patron_extras, texto):
        if val: set_dims.add(val)

    return set_dims, set_orificios

def calcular_penalizacion_medidas(txt_source, txt_target):
    dims_src, orif_src = extraer_especificaciones(txt_source)
    dims_tgt, orif_tgt = extraer_especificaciones(txt_target)

    # PENALIZACIÓN FATAL: 20 puntos aseguran que el score pase a ser negativo
    PENALTY_FATAL = 20.0

    # --- Regla 1: Conflicto de Orificios ---
    if orif_src and orif_tgt:
        if orif_src != orif_tgt:
            return PENALTY_FATAL

    # --- Regla 2: Conflicto de Dimensiones ---
    if dims_src and dims_tgt:
        # Si no tienen NINGÚN número en común (ej. 15mm vs 50mm)
        if not dims_src.intersection(dims_tgt):
            return PENALTY_FATAL

        # Lógica de Subconjuntos:
        # Si Proveedor_1="5.5x35" y Proveedor_2="6.5x35", la intersección es {35}.
        # Al no ser subconjuntos exactos, significa que difieren en el diámetro (5.5 vs 6.5). Glosa segura.
        if not (dims_src.issubset(dims_tgt) or dims_tgt.issubset(dims_src)):
            return PENALTY_FATAL

    return 0.0 # Si no hay conflictos matemáticos, la IA tiene vía libre

# --- CARGA DE MODELOS ---
print("Cargando Bi-Encoder (paraphrase-multilingual)...")
try:
    bi_encoder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
except Exception as e:
    print(f"Error de red cargando Bi-Encoder: {e}")
    exit()

print("Cargando Cross-Encoder...")
try:
    cross_encoder = CrossEncoder('cross-encoder/stsb-xlm-r-multilingual')
    print("Modelo principal cargado con éxito.")
except Exception as e:
    print("Intentando con modelo de respaldo (MS MARCO)...")
    try:
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    except Exception as e2:
        print(f"ERROR CRÍTICO DE RED: Verifique su internet. {e2}")
        exit()

# --- CARGA DE DATOS ---
print("Leyendo Excel...")
df_Proveedor_1 = pd.read_excel(FILE_PATH, sheet_name='Proveedor_1')
df_Proveedor_2 = pd.read_excel(FILE_PATH, sheet_name='Proveedor_2')

# Limpieza de textos
df_Proveedor_1['Nombre_Clean'] = df_Proveedor_1['Nombre'].astype(str).str.strip().str.lower()
df_Proveedor_2['PRODUCTO_Clean'] = df_Proveedor_2['PRODUCTO'].astype(str).str.strip().str.lower()

textos_Proveedor_1 = df_Proveedor_1['Nombre_Clean'].tolist()
textos_Proveedor_2 = df_Proveedor_2['PRODUCTO_Clean'].tolist()

print("Generando embeddings...")
embeddings_Proveedor_1 = bi_encoder.encode(textos_Proveedor_1, convert_to_tensor=True, show_progress_bar=True)
embeddings_Proveedor_2 = bi_encoder.encode(textos_Proveedor_2, convert_to_tensor=True, show_progress_bar=True)

# --- FUNCIÓN PARA 1-TO-1 ---
def realizar_cruce(source_names, target_names, source_embeddings, target_embeddings, df_source, df_target, direction_name):
    print(f"\nRealizando cruce: {direction_name}...")

    hits = util.semantic_search(source_embeddings, target_embeddings, top_k=TOP_K)
    cross_inp = []
    metadata_map = []

    for i, hit_list in enumerate(hits):
        for hit in hit_list:
            cross_inp.append([source_names[i], target_names[hit['corpus_id']]])
            metadata_map.append({
                'source_idx': i,
                'target_idx': hit['corpus_id'],
                'bi_encoder_score': hit['score']
            })

    print("Evaluando precisión con Cross-Encoder...")
    cross_scores = cross_encoder.predict(cross_inp, batch_size=32, show_progress_bar=True)

    raw_results = []
    for idx, score in enumerate(cross_scores):
        meta = metadata_map[idx]
        txt_source = cross_inp[idx][0].upper()
        txt_target = cross_inp[idx][1].upper()

        # 1. Penalización Técnica (Keywords)
        penalty_kw = 0.0
        for kw in KEYWORDS_CRITICAS:
            if (kw in txt_source and kw not in txt_target) or \
               (kw not in txt_source and kw in txt_target):
                penalty_kw = 10.0
                break

        # 2. Penalización Matemática/Dimensiones
        penalty_medidas = calcular_penalizacion_medidas(txt_source, txt_target)

        # 3. Score Final Auditado
        penalty_total = penalty_kw + penalty_medidas
        final_score = float(score) - penalty_total

        row_source = df_source.iloc[meta['source_idx']]
        row_target = df_target.iloc[meta['target_idx']]

        res = {
            'Origen_Index': meta['source_idx'],
            'Destino_Index': meta['target_idx'],
            'Similitud_Score': final_score,
            'Bi_Encoder_Score': float(meta['bi_encoder_score'])
        }

        if direction_name == "Proveedor_1_vs_Proveedor_2":
            res.update({
                'Proveedor_1_Codigo': row_source.get('Codigo'),
                'Proveedor_1_Nombre': row_source.get('Nombre'),
                'Proveedor_1_Precio': row_source.get('Total'),
                'Proveedor_2_Ref': row_target.get('REFERENCIA INTERNA'),
                'Proveedor_2_Producto': row_target.get('PRODUCTO'),
                'Proveedor_2_Precio': row_target.get('VALOR')
            })
        else:
            res.update({
                'Proveedor_2_Ref': row_source.get('REFERENCIA INTERNA'),
                'Proveedor_2_Producto': row_source.get('PRODUCTO'),
                'Proveedor_2_Precio': row_source.get('VALOR'),
                'Proveedor_1_Codigo': row_target.get('Codigo'),
                'Proveedor_1_Nombre': row_target.get('Nombre'),
                'Proveedor_1_Precio': row_target.get('Total')
            })

        raw_results.append(res)

    # --- SOLUCIÓN PROBLEMA DE DUPLICADOS ---
    df_temp = pd.DataFrame(raw_results)
    if df_temp.empty:
        return df_temp

    df_temp = df_temp.sort_values(by=['Origen_Index', 'Similitud_Score'], ascending=[True, False])
    df_final = df_temp.drop_duplicates(subset=['Origen_Index'], keep='first')

    return df_final

# --- EJECUCIÓN ---
df_Proveedor_1_vs_Proveedor_2 = realizar_cruce(
    textos_Proveedor_1, textos_Proveedor_2,
    embeddings_Proveedor_1, embeddings_Proveedor_2,
    df_Proveedor_1, df_Proveedor_2,
    "Proveedor_1_vs_Proveedor_2"
)

df_Proveedor_2_vs_Proveedor_1 = realizar_cruce(
    textos_Proveedor_2, textos_Proveedor_1,
    embeddings_Proveedor_2, embeddings_Proveedor_1,
    df_Proveedor_2, df_Proveedor_1,
    "Proveedor_2_vs_Proveedor_1"
)

print("\nGuardando resultados UNIFICADOS...")
with pd.ExcelWriter('Resultados_Cruce_IA_Unico.xlsx') as writer:
    df_Proveedor_1_vs_Proveedor_2.to_excel(writer, sheet_name='Proveedor_1_vs_Proveedor_2', index=False)
    df_Proveedor_2_vs_Proveedor_1.to_excel(writer, sheet_name='Proveedor_2_vs_Proveedor_1', index=False)

print("¡Proceso finalizado con éxito!")

"""## Financiera"""

# --- CONFIGURACIÓN DE ARCHIVOS ---
INPUT_FILE = 'Resultados_Cruce_IA_Unico.xlsx'
OUTPUT_FILE ='Analisis_Financiero_Final.xlsx'

def limpiar_precio(val):
    """
    Convierte textos como '$ 1.200,50' o '1,500' a números flotantes puros.
    Ajusta la lógica de reemplazo según el formato regional de Excel.
    """
    if pd.isna(val): return 0.0
    if isinstance(val, (int, float)): return float(val)

    # Limpieza estándar: quitar símbolo moneda y espacios
    val_str = str(val).replace('$', '').replace(' ', '').strip()

    try:
        # Intento 1: Formato directo
        return float(val_str)
    except ValueError:
        try:
            # Intento 2: Formato Colombia/Latam (Punto para miles, coma decimal) -> 1.000,00
            # Quitamos puntos y reemplazamos coma por punto
            clean_val = val_str.replace('.', '').replace(',', '.')
            return float(clean_val)
        except:
            # Intento 3: Formato USA (Coma para miles) -> 1,000.00
            try:
                clean_val = val_str.replace(',', '')
                return float(clean_val)
            except:
                return 0.0

def determinar_ganador(row):
    p_Proveedor_1 = row['Proveedor_1_Precio_Num']
    p_Proveedor_2 = row['Proveedor_2_Precio_Num']

    # Si falta algún precio, no se puede decidir
    if p_Proveedor_1 <= 0 or p_Proveedor_2 <= 0:
        return "Indeterminado (Precio 0)"

    if p_Proveedor_2 < p_Proveedor_1:
        return "Proveedor_2"
    elif p_Proveedor_1 < p_Proveedor_2:
        return "Proveedor_1"
    else:
        return "Empate"

def procesar_hoja(df):
    # 1. Limpieza de Precios (Crear columnas numéricas auxiliares)
    print("   > Normalizando precios...")
    df['Proveedor_1_Precio_Num'] = df['Proveedor_1_Precio'].apply(limpiar_precio)
    df['Proveedor_2_Precio_Num'] = df['Proveedor_2_Precio'].apply(limpiar_precio)

    # 2. Calcular Diferencia Monetaria (Proveedor_2 - Proveedor_1)
    # Negativo significa que Proveedor_2 es más barato (Ahorro)
    # Positivo significa que Proveedor_2 es más caro (Sobrecosto)
    df['Diferencia_Valor'] = df['Proveedor_2_Precio_Num'] - df['Proveedor_1_Precio_Num']

    # 3. Calcular Diferencia Porcentual (Base Proveedor_1)
    # ((Proveedor_2 - Proveedor_1) / Proveedor_1) * 100
    df['Variacion_Porcentual'] = df.apply(
        lambda x: ((x['Diferencia_Valor'] / x['Proveedor_1_Precio_Num']) * 100)
        if x['Proveedor_1_Precio_Num'] > 0 else 0.0, axis=1
    )

    # 4. Determinar Ganador
    df['Mejor_Opcion'] = df.apply(determinar_ganador, axis=1)

    # 5. Columna Visual de Ahorro Absoluto (Valor positivo siempre para facilitar lectura)
    df['Ahorro_Absoluto_Estimado'] = df['Diferencia_Valor'].abs()

    # Opcional: Reordenar columnas para dejar el análisis al inicio o final
    # (Aquí simplemente se agrega las columnas al final)

    return df

# --- EJECUCIÓN PRINCIPAL ---
print(f"Leyendo archivo: {INPUT_FILE}...")
try:
    xls = pd.ExcelFile(INPUT_FILE)
except FileNotFoundError:
    print("ERROR: No se encuentra el archivo. Asegúrate de que 'TarifasNLP.xlsx' esté en la carpeta.")
    exit()

writer = pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl')

for sheet_name in xls.sheet_names:
    print(f"Procesando hoja: {sheet_name}...")
    df_raw = pd.read_excel(xls, sheet_name=sheet_name)

    if df_raw.empty:
        print(f"   Advertencia: La hoja {sheet_name} está vacía.")
        continue

    df_procesado = procesar_hoja(df_raw)

    # Guardar en el nuevo Excel
    df_procesado.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"   > Hoja {sheet_name} guardada.")

writer.close()
print("-" * 30)
print(f"¡Proceso finalizado!: {OUTPUT_FILE}")

"""## Tabla"""

# --- CONFIGURACIÓN ---
INPUT_FILE = 'Analisis_Financiero_Final.xlsx'
OUTPUT_FILE = 'Tablas_Resumen_Ejecutivo.xlsx'

# Filtros Estadísticos
SCORE_MINIMO_90 = 2.19  # 90% Probabilidad
OUTLIER_MIN = -90.0
OUTLIER_MAX = 500.0

# Configuración visual de Pandas para la consola
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:,.2f}'.format)

def generar_resumenes(df, nombre_hoja):
    print(f"\n{'='*60}")
    print(f"PROCESANDO HOJA: {nombre_hoja.upper()}")
    print(f"{'='*60}")

    # 1. Aplicar Filtros
    df_filtrado = df[
        (df['Similitud_Score'] >= SCORE_MINIMO_90) &
        (df['Variacion_Porcentual'] >= OUTLIER_MIN) &
        (df['Variacion_Porcentual'] <= OUTLIER_MAX)
    ].copy()

    total_inicial = len(df)
    total_final = len(df_filtrado)
    descartados = total_inicial - total_final

    print(f"Items Originales: {total_inicial} | Items Válidos: {total_final} | Descartados: {descartados}")

    if total_final == 0:
        print("ADVERTENCIA: No hay datos que cumplan los filtros.")
        return None, None

    # --- TABLA 1: RESUMEN POR GANADOR ---
    tabla_ganadores = df_filtrado.groupby('Mejor_Opcion').agg(
        Items_Ganados=('Proveedor_1_Codigo', 'count'),
        Ahorro_Total_Estimado=('Ahorro_Absoluto_Estimado', 'sum'),
        Variacion_Promedio=('Variacion_Porcentual', 'mean'),
        Variacion_Mediana=('Variacion_Porcentual', 'median')
    ).reset_index()

    # % Participación
    tabla_ganadores['% Participación'] = (tabla_ganadores['Items_Ganados'] / total_final) * 100

    # --- AGREGAR FILA DE TOTALES (NUEVO) ---
    row_total = pd.DataFrame({
        'Mejor_Opcion': ['TOTAL GLOBAL'],
        'Items_Ganados': [tabla_ganadores['Items_Ganados'].sum()],
        'Ahorro_Total_Estimado': [tabla_ganadores['Ahorro_Total_Estimado'].sum()],
        # El promedio total no es la suma, es el promedio de toda la data filtrada
        'Variacion_Promedio': [df_filtrado['Variacion_Porcentual'].mean()],
        'Variacion_Mediana': [df_filtrado['Variacion_Porcentual'].median()],
        '% Participación': [100.0]
    })

    # Une la tabla con su total
    tabla_ganadores_print = pd.concat([tabla_ganadores, row_total], ignore_index=True)

    # --- TABLA 2: RESUMEN GLOBAL (KPIs) ---
    gasto_total_base_Proveedor_1 = df_filtrado['Proveedor_1_Precio_Num'].sum()
    gasto_total_si_migramos = df_filtrado['Proveedor_2_Precio_Num'].sum()
    ahorro_neto = gasto_total_base_Proveedor_1 - gasto_total_si_migramos
    porcentaje_global = (ahorro_neto / gasto_total_base_Proveedor_1) * 100 if gasto_total_base_Proveedor_1 > 0 else 0

    tabla_global = pd.DataFrame({
        'KPI': [
            'Total Productos Analizados',
            'Gasto Total Actual (Base Proveedor_1)',
            'Gasto Total Proyectado (Proveedor_2)',
            'IMPACTO NETO (Ahorro/Costo)',
            '% Variación Presupuestal'
        ],
        'Valor': [
            total_final,
            gasto_total_base_Proveedor_1,
            gasto_total_si_migramos,
            ahorro_neto,
            porcentaje_global
        ]
    })

    # --- IMPRIMIR EN CONSOLA ---
    print("\n--- TABLA 1: GANADORES Y TOTALES ---")
    # Formatea temporalmente para imprimir estético con signos $ y %
    print_t1 = tabla_ganadores_print.copy()
    print_t1['Ahorro_Total_Estimado'] = print_t1['Ahorro_Total_Estimado'].apply(lambda x: f"${x:,.0f}")
    print_t1['Variacion_Promedio'] = print_t1['Variacion_Promedio'].apply(lambda x: f"{x:+.2f}%")
    print_t1['% Participación'] = print_t1['% Participación'].apply(lambda x: f"{x:.1f}%")
    print(print_t1.to_string(index=False))

    print("\n--- TABLA 2: IMPACTO PRESUPUESTAL ---")
    print_t2 = tabla_global.copy()
    # Formato condicional simple para imprimir
    def format_kpi(val):
        if abs(val) < 1000: return f"{val:.2f}%" # Es el porcentaje
        return f"${val:,.0f}" # Es dinero

    print_t2['Valor'] = print_t2['Valor'].apply(format_kpi)
    print(print_t2.to_string(index=False))
    print("\n" + "-"*60)

    # Retorna las tablas originales (sin formateo de texto) para Excel
    return tabla_ganadores_print, tabla_global

# --- EJECUCIÓN ---
try:
    xls = pd.ExcelFile(INPUT_FILE)
except FileNotFoundError:
    print("Error: No se encuentra el archivo de entrada.")
    exit()

with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
    for sheet in xls.sheet_names:
        df_raw = pd.read_excel(xls, sheet_name=sheet)

        t_ganadores, t_global = generar_resumenes(df_raw, sheet)

        if t_ganadores is not None:
            t_ganadores.to_excel(writer, sheet_name=f'Ganadores_{sheet[:10]}', index=False)
            t_global.to_excel(writer, sheet_name=f'Global_{sheet[:10]}', index=False)

print(f"\n¡Proceso finalizado correctamente!: {OUTPUT_FILE}")

"""✅ Volumen: Proveedor_2 domina indiscutiblemente el 70-72% del inventario. Es el proveedor logístico ideal.

✅ Ahorro Bruto: los productos donde gana Proveedor_2, hay una oportunidad de ahorrar $11 mil millones -aprox. 30% en promedio-.

 Pero Si la empresa decide "irse 100% con Proveedor_2" y eliminar a Proveedor_1, no se va a ahorrar 11 mil millones netos,Porque perderían los precios bajos de Proveedor_1 en el otro 28% de productos.

El Dato Real: Tabla "IMPACTO NETO" el ahorro real de migrar todo a Proveedor_2 sería de 4.400 millones -Tabla 1- o 2.600 millones -Tabla 2-.

-----------------

**Datos Estratégico para la Gerencia **
Resumido en 3 puntos principales basados en las tablas:

**A. Proveedor_2 **-
-> Proveedor_2 es nuestro proveedor de volumen. Ganan en el 72% de los ítems analizados. Su propuesta de valor es clara, ofrecen un descuento mediano del 22.6% frente a Proveedor_1. Mover el inventario rotativo a ellos es la decisión lógica.

**B. Riesgo Financiero de Proveedor_1-**
-> Evaluar no prescindir de Proveedor_1. Aunque solo ganan en el 28% de los productos, su ventaja en precios en ese nicho es agresiva -descuentos del 32% al 42% mediana-. Si le compramos esos productos a Proveedor_2 en lugar de a Proveedor_1, estaríamos pagando un sobrecosto medio de ~$7.200 millones. Proveedor_1 es vital para ese nicho específico.

**C. Estrategia Recomendada**

-> La recomendación basada en datos no es elegir un solo proveedor, sino segmentar la compra:

Adjudicar a Proveedor_2 el ~70% del catálogo masivo -Ahorro: $11MM-.

Mantener a Proveedor_1 exclusivamente para su nicho del ~30% -Evitar sobrecosto: $6.7MM-.

Esta estrategia híbrida maximiza el beneficio económico total a ~$18 mil millones en eficiencia combinada -suma de ahorro + evitar sobrecosto-."

la decisión geerencial depende de la evaluación en la eficiencia logistica vs sobrecarga operativa de tener uno o dos proveedores.

## Gráficos
"""

# --- CONFIGURACIÓN ---
INPUT_FILE = 'Analisis_Financiero_Final.xlsx'
OUTPUT_IMG = 'Dashboard_Comparativo_Validacion.png'

# Filtros (Los mismos usados para las tablas)
SCORE_MIN = 2.197  # 90%
OUTLIER_LOW = -90.0
OUTLIER_HIGH = 500.0

# Colores Corporativos para consistencia
PALETA = {'Proveedor_2': '#2c7bb6', 'Proveedor_1': '#d7191c', 'Empate': 'gray'}

print("Cargando y consolidando datos de ambas hojas...")

# 1. CARGA Y CONSOLIDACIÓN DE DATOS
try:
    xls = pd.ExcelFile(INPUT_FILE)
except FileNotFoundError:
    print("Error: No se encuentra el archivo 'Analisis_Financiero_Final.xlsx'.")
    exit()

df_total = pd.DataFrame()

for sheet in xls.sheet_names:
    df_temp = pd.read_excel(xls, sheet_name=sheet)

    # Aplicar Filtros estrictos
    df_clean = df_temp[
        (df_temp['Similitud_Score'] >= SCORE_MIN) &
        (df_temp['Variacion_Porcentual'] >= OUTLIER_LOW) &
        (df_temp['Variacion_Porcentual'] <= OUTLIER_HIGH)
    ].copy()

    # Etiquetar el origen de los datos para la comparación
    # Simplificamos el nombre: 'Proveedor_1_vs_Proveedor_2' -> 'Dataset A', 'Proveedor_2_vs_Proveedor_1' -> 'Dataset B'
    df_clean['Origen_Datos'] = sheet

    df_total = pd.concat([df_total, df_clean])

print(f"Total registros consolidados para visualización: {len(df_total)}")

# --- CONFIGURACIÓN DEL DASHBOARD ---
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (18, 12)
fig, axs = plt.subplots(2, 2)
fig.suptitle('Validación Cruzada de Comportamiento: Proveedor_1 vs Proveedor_2\n(Comparación de patrones en ambos sentidos del cruce)',
             fontsize=18, fontweight='bold', y=0.95)

# ---------------------------------------------------------
# GRÁFICO 1: CONSISTENCIA EN VOLUMEN (Win Rate)
# # ---------------------------------------------------------
ax1 = axs[0, 0]
sns.countplot(data=df_total, x='Origen_Datos', hue='Mejor_Opcion', ax=ax1, palette=PALETA)

ax1.set_title('1. Consistencia del Dominio de Mercado (Volumen)', fontsize=14)
ax1.set_xlabel('')
ax1.set_ylabel('Cantidad de Productos')
ax1.legend(title='Ganador')

# Agregar etiquetas de valor
for container in ax1.containers:
    ax1.bar_label(container, fmt='%d', padding=3, fontweight='bold')


# ---------------------------------------------------------
# GRÁFICO 2: CONSISTENCIA FINANCIERA (Dinero en Juego)
## ---------------------------------------------------------
ax2 = axs[0, 1]
# Agrupar datos para sumar dinero
df_money = df_total.groupby(['Origen_Datos', 'Mejor_Opcion'])['Ahorro_Absoluto_Estimado'].sum().reset_index()

sns.barplot(data=df_money, x='Origen_Datos', y='Ahorro_Absoluto_Estimado', hue='Mejor_Opcion', ax=ax2, palette=PALETA)

ax2.set_title('2. Consistencia del Impacto Económico (Valor)', fontsize=14)
ax2.set_xlabel('')
ax2.set_ylabel('Monto Total ($)')
ax2.get_legend().remove() # La leyenda ya está en el gráfico 1

# Formato de Millones en Eje Y
def billions(x, pos):
    return f'${x*1e-9:.1f}B'
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(billions))

# Etiquetas encima de las barras (en Billones)
for container in ax2.containers:
    labels = [f'${v*1e-9:.1f}MM' for v in container.datavalues]
    ax2.bar_label(container, labels=labels, padding=3, fontweight='bold')


# ---------------------------------------------------------
# GRÁFICO 3: INTENSIDAD DEL DESCUENTO (Promedio)
# Prueba que Proveedor_1 gana por margen (descuentos más profundos)
# Usamos el valor absoluto para comparar "fuerza" del descuento
# ---------------------------------------------------------
ax3 = axs[1, 0]
# Calculamos la mediana del descuento absoluto para ver quién es más agresivo
df_total['Descuento_Absoluto'] = df_total['Variacion_Porcentual'].abs()
df_agg_discount = df_total.groupby(['Origen_Datos', 'Mejor_Opcion'])['Descuento_Absoluto'].median().reset_index()

sns.barplot(data=df_agg_discount, x='Origen_Datos', y='Descuento_Absoluto', hue='Mejor_Opcion', ax=ax3, palette=PALETA)

ax3.set_title('3. Agresividad del Descuento (Mediana %)', fontsize=14)
ax3.set_ylabel('% Descuento Típico (Absoluto)')
ax3.set_xlabel('Dataset Analizado')
ax3.get_legend().remove()

# Etiquetas
for container in ax3.containers:
    labels = [f'{v:.1f}%' for v in container.datavalues]
    ax3.bar_label(container, labels=labels, padding=3, fontweight='bold')


# ---------------------------------------------------------
# GRÁFICO 4: DISTRIBUCIÓN DE VARIACIONES (Boxplot)
# Muestra la dispersión y confirma que Proveedor_1 tiene una cola más larga (outliers positivos)
# ---------------------------------------------------------
ax4 = axs[1, 1]

# Filtramos un poco el rango visual para que el boxplot se vea bien (zoom en -100 a +100)
df_zoom = df_total[(df_total['Variacion_Porcentual'] > -100) & (df_total['Variacion_Porcentual'] < 150)]

sns.boxplot(data=df_zoom, x='Origen_Datos', y='Variacion_Porcentual', hue='Mejor_Opcion', ax=ax4, palette=PALETA, showfliers=False)

ax4.set_title('4. Estabilidad de la Distribución de Precios', fontsize=14)
ax4.set_ylabel('% Variación (Base Proveedor_1)')
ax4.set_xlabel('Dataset Analizado')
ax4.axhline(0, color='black', linestyle='--', linewidth=1) # Línea de referencia
ax4.legend(loc='upper right', title='Ganador')


# --- GUARDAR ---
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(OUTPUT_IMG, dpi=300)
print(f"Gráfico comparativo generado: {OUTPUT_IMG}")
plt.show()

# --- CONFIGURACIÓN ESTÉTICA ---
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

# --- CARGA DE DATOS ---
try:
    df = pd.read_excel('Analisis_Financiero_Final.xlsx', sheet_name='Proveedor_1_vs_Proveedor_2')
except FileNotFoundError:
    print("Error: No se encuentra el archivo 'Analisis_Financiero_Final.xlsx'. Ejecuta el script anterior primero.")
    exit()

# --- FILTRADO DE CALIDAD (MODIFICADO) ---

# Definimos límites lógicos para "limpiar" errores de unidades (Caja vs Unidad)
# Ejemplo: Descartar si un proveedor es 5 veces más caro (500%) o 10 veces más barato (-90%)
LIMITE_SUPERIOR = 500  # %
LIMITE_INFERIOR = -90  # %

df_clean = df[
    (df['Similitud_Score'] >= 2.1972) &
    (df['Proveedor_1_Precio_Num'] > 0) &
    (df['Proveedor_2_Precio_Num'] > 0) &
    # AGREGAMOS ESTA LÍNEA PARA DESCARTAR EXTREMOS GLOBALES
    (df['Variacion_Porcentual'].between(LIMITE_INFERIOR, LIMITE_SUPERIOR))
].copy()

print(f"Graficando sobre {len(df_clean)} registros limpios (sin errores de unidad)...")
print(f"Se descartaron registros con variaciones fuera del rango {LIMITE_INFERIOR}% a {LIMITE_SUPERIOR}%")

# ... (El resto del script sigue igual, ya puedes quitar el .between del histograma si quieres)


# Crear el lienzo del Dashboard (2 filas, 2 columnas)
fig, axs = plt.subplots(2, 2)
fig.suptitle('Análisis Comparativo de Proveedores: Proveedor_1 vs Proveedor_2', fontsize=16, fontweight='bold')

# --- GRÁFICO 1: ¿QUIÉN ES MÁS BARATO CON MÁS FRECUENCIA? (Bar Plot) ---
ax1 = axs[0, 0]
conteo = df_clean['Mejor_Opcion'].value_counts() # FIX: Changed 'Mejor_Proveedor' to 'Mejor_Opcion'
sns.barplot(x=conteo.index, y=conteo.values, ax=ax1, palette="viridis", hue=conteo.index, legend=False)
ax1.set_title('Frecuencia de Mejor Precio por Proveedor')
ax1.set_ylabel('Cantidad de Productos')
# Etiquetas de valor
for i, v in enumerate(conteo.values):
    ax1.text(i, v + (v*0.01), str(v), ha='center', fontweight='bold')

# --- GRÁFICO 2: DISTRIBUCIÓN DE DIFERENCIAS PORCENTUALES (Histograma) ---
# Filtramos outliers extremos (> 200%) para que el gráfico sea legible
# Esto ayuda a ver la tendencia central sin que los errores de unidad dañen la escala
ax2 = axs[0, 1]
data_hist = df_clean[df_clean['Variacion_Porcentual'].between(-100, 100)]
sns.histplot(data_hist['Variacion_Porcentual'], bins=30, kde=True, ax=ax2, color='teal')
ax2.axvline(0, color='red', linestyle='--') # Línea de igualdad
ax2.set_title('Histograma de Variación de Precios (-100% a +100%)')
ax2.set_xlabel('% Variación (Negativo = Proveedor_2 más barato)')
ax2.set_ylabel('Frecuencia')

# --- GRÁFICO 3: CORRELACIÓN DE PRECIOS (Scatter Plot Logarítmico) ---
# Usamos escala logarítmica porque en medicina hay insumos de $1.000 y de $5.000.000
ax3 = axs[1, 0]
sns.scatterplot(data=df_clean, x='Proveedor_1_Precio_Num', y='Proveedor_2_Precio_Num',
                hue='Mejor_Opcion', alpha=0.6, ax=ax3) # FIX: Changed 'Mejor_Proveedor' to 'Mejor_Opcion'
# Línea de identidad (y=x)
lims = [
    np.min([ax3.get_xlim(), ax3.get_ylim()]),  # min of both axes
    np.max([ax3.get_xlim(), ax3.get_ylim()]),  # max of both axes
]
ax3.plot(lims, lims, 'r--', alpha=0.75, zorder=0) # Línea roja diagonal
ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_title('Correlación de Precios (Escala Log)')
ax3.set_xlabel('Precio Proveedor_1 ($)')
ax3.set_ylabel('Precio Proveedor_2 ($)')

# --- GRÁFICO 4: TOP 10 OPORTUNIDADES DE AHORRO (Horizontal Bar) ---
# The existing code for 'GRÁFICO 4' below this line is commented out or redundant,
# as there's a 'CORREGIDO' version further down. Keeping only the corrected one.
# ax4 = axs[1, 1]
# # Buscamos dónde hay más dinero sobre la mesa (Ahorro Potencial)
# top_ahorros = df_clean.nlargest(10, 'Ahorro_Potencial')
# sns.barplot(data=top_ahorros, y='Proveedor_1_Nombre', x='Ahorro_Potencial', ax=ax4, palette='magma', hue='Proveedor_1_Nombre', legend=False)
# ax4.set_title('Top 10 Productos con Mayor Ahorro Potencial ($)')
# ax4.set_xlabel('Monto Ahorro Estimado')
# ax4.set_ylabel('') # Quitamos label del eje Y para que no estorbe
# # Ajustar etiquetas del eje Y para que no sean tan largas si los nombres son extensos
# labels = [item.get_text()[:30] + '...' if len(item.get_text()) > 30 else item.get_text() for item in ax4.get_yticklabels()]
# ax4.set_yticklabels(labels)


# --- GRÁFICO 4: TOP 10 OPORTUNIDADES DE AHORRO (CORREGIDO) ---
ax4 = axs[1, 1]

# 1. Obtenemos el Top 10
top_ahorros = df_clean.nlargest(10, 'Ahorro_Absoluto_Estimado') # FIX: Changed 'Ahorro_Potencial' to 'Ahorro_Absoluto_Estimado'

# 2. Definimos colores consistentes para identificar al ganador rápidamente
# Usaremos un diccionario para asegurar que Proveedor_1 siempre sea un color y Proveedor_2 otro
paleta_proveedores = {
    'Proveedor_2': '#2c7bb6', # Azul corporativo
    'Proveedor_1': '#d7191c',       # Rojo/Naranja para contraste
    'Empate': 'gray' # FIX: Changed 'Igual Precio' to 'Empate'
}

# 3. Creamos el Gráfico
# CAMBIO CLAVE: hue='Mejor_Proveedor' en lugar de 'Proveedor_1_Nombre'
sns.barplot(
    data=top_ahorros,
    y='Proveedor_1_Nombre',
    x='Ahorro_Absoluto_Estimado', # FIX: Changed 'Ahorro_Potencial' to 'Ahorro_Absoluto_Estimado'
    ax=ax4,
    hue='Mejor_Opcion',      # FIX: Changed 'Mejor_Proveedor' to 'Mejor_Opcion'
    palette=paleta_proveedores, # Usamos los colores definidos arriba
    dodge=False                 # Evita que las barras se hagan delgadas
)

ax4.set_title('Top 10 Productos con Mayor Ahorro Potencial ($)')
ax4.set_xlabel('Monto Ahorro Estimado')
ax4.set_ylabel('')

# 4. Ajuste de etiquetas del eje Y (truncar nombres largos)
labels = [item.get_text()[:30] + '...' if len(item.get_text()) > 30 else item.get_text() for item in ax4.get_yticklabels()]
ax4.set_yticklabels(labels)

# 5. Formato de moneda en el eje X (opcional, para que se lea mejor)
# Esto pone "1M", "2M", etc. en lugar de 1000000
import matplotlib.ticker as ticker
ax4.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: '${:,.0f}M'.format(x/1000000)))

# 6. Mover la leyenda para que no tape las barras
ax4.legend(title='Ganador del Precio', loc='lower right')


# --- GUARDAR Y MOSTRAR ---
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajuste para el título principal
plt.savefig('Dashboard_Comparativo_Precios.png', dpi=300)
print("Gráfico guardado como 'Dashboard_Comparativo_Precios.png'")
plt.show()

"""Histograma con curva de densidad:

1. La asimietría negativa Confirma el ahorro con Proveedor_2 no es un accidente o producto del azar. Su modelo de precios está matemáticamente sesgado para ser un 12% más barato en la mayoría del catálogo (moda absoluta entre el10% y -15%), con otro nicho específico de productos donde llegan a costar la mitad (-50%) respecto al Porveedor_1. La curva prueba que la estructura de costos de Proveedor_2 es sistemáticamente más ligera.

2. La Cola Derecha de la línea roja donde Proveedor_1 es más barato, la distribución es más baja y plana, pero se extiende a lo largo de todo el eje positivo.

Diagrama de dispersión:

1. La Línea Diagonal Roja -El "Punto de Equilibrio"-La línea punteada roja representa la igualdad perfecta -$y = x$-, donde el precio de Proveedor_1 es idéntico al de Proveedor_2.Lectura: Todo lo que esté por debajo de la línea roja significa que Proveedor_2 -Puntos Azules- es más barato. Todo lo que esté por encima, significa que Proveedor_1 -Puntos Naranjas- es más barato.

2. El proveedor_2 domina en cobertura y volumen, pero presenta vulnerabilidades sistemáticas en el rango medio-alto donde Proveedor_1 logra ventajas relativas significativas.

3. En el Proveedor_1 la nube naranja no representa todo el gasto menor. Representa un cluster muy específico de productos que cuestan entre 10x5 y 10x7 (en el eje X).

4. En esa franja de precios específicos, Proveedor_2 tiene una debilidad importante de precios, por eso los puntos naranjas volando por encima de la línea punteada. Proveedor_1 protege a la EPS de las fallas de precio que tiene Proveedor_2 en ese nicho específico (aproximadamente del 30% de ahorro).

Conclusión para la Gerencia Este gráfico demuestra que nuestros proveedores son complementarios, Proveedor_2 -Azul- nos da el ahorro en productos de alta rotación y algunos costosos significativos -Parte superior derecha-, mientras que Proveedor_1 -Naranja- gana en menos porcentaje de productos pero cuando lo hace en ese nicho presenta descuentos importantes (mediana) del 33% al 42%. La gráfica confirma visualmente que prescindir de los puntos naranjas puede ser un error financiero costoso.

## Validación del Modelo
"""

# --- CONFIGURACIÓN ---
# Usa la hoja donde tienes los matches que SÍ pasaron el filtro
INPUT_FILE = 'Analisis_Financiero_Final.xlsx'
OUTPUT_FILE = 'Muestra_Auditoria_FPR.xlsx'

# El umbral definido como "Aprobado" (Ej. 2.197 para 90%)
UMBRAL_APROBACION = 2.197
N_MUESTRA_POR_ESTRATO = 50 # 150 registros en total es un número sólido para defender en entrevista

print("Iniciando muestreo estratificado...")

# 1. Leer los datos
try:
    df = pd.read_excel(INPUT_FILE, sheet_name='Proveedor_1_vs_Proveedor_2')
except FileNotFoundError:
    print("Error: Archivo no encontrado. Verifica el nombre y la ruta.")
    exit()

# 2. Filtrar la población objetivo (Solo los que el modelo concluyó que eran parejas válidas)
df_validos = df[df['Similitud_Score'] >= UMBRAL_APROBACION].copy()

# 3. Definición de Estratos de Riesgo
# Estrato 1: La Frontera (Score 2.2 a 3.0) -> Aquí vive el 90% de los errores.
# Estrato 2: Confianza Media (Score 3.0 a 5.0) -> Zona segura pero con posibles sinónimos engañosos.
# Estrato 3: Confianza Alta (Score > 5.0) -> Prácticamente idénticos textualmente.
condiciones = [
    (df_validos['Similitud_Score'] >= UMBRAL_APROBACION) & (df_validos['Similitud_Score'] < 3.0),
    (df_validos['Similitud_Score'] >= 3.0) & (df_validos['Similitud_Score'] < 5.0),
    (df_validos['Similitud_Score'] >= 5.0)
 ]
etiquetas = [
    '1_Frontera (Riesgo Alto)',
    '2_Media (Riesgo Medio)',
    '3_Alta (Riesgo Bajo)'
]

df_validos['Estrato_Riesgo'] = np.select(condiciones, etiquetas, default='Desconocido')

# 4. Extracción de la Muestra Aleatoria
# USO DE RANDOM_STATE
def sample_with_stratum(x):
    muestra = x.sample(min(len(x), N_MUESTRA_POR_ESTRATO), random_state=42)
    muestra['Estrato_Riesgo'] = x.name  # Asegura que la columna esté bien asignada
    return muestra

muestra_estratificada = df_validos.groupby('Estrato_Riesgo', group_keys=False).apply(sample_with_stratum).reset_index(drop=True)

# 5. Preparar el formato de Auditoría Ciega
columnas_revision = [
    'Estrato_Riesgo', 'Similitud_Score',
    'Proveedor_1_Codigo', 'Proveedor_1_Nombre', 'Proveedor_1_Precio_Num',
    'Proveedor_2_Producto', 'Proveedor_2_Precio_Num'
 ]
df_auditoria = muestra_estratificada[columnas_revision].copy()

# --- AQUÍ TRABAJO MANUAL ---
# Se agregan las columnas en blanco para que sean auditadas
df_auditoria['Es_Falso_Positivo (1=Sí, 0=No)'] = ""
df_auditoria['Causa_Error (Unidad, Material, Lateralidad, N/A)'] = ""

# Ordenamiento para facilitar lectura
df_auditoria = df_auditoria.sort_values(by=['Estrato_Riesgo', 'Similitud_Score'])

# 6. Exportar
df_auditoria.to_excel(OUTPUT_FILE, index=False)

print(f"\n¡Muestra generada exitosamente en {OUTPUT_FILE}!")
print("-" * 40)
print("Distribución de la muestra a auditar:")
print(df_auditoria['Estrato_Riesgo'].value_counts().sort_index())
print("-" * 40)
print("Instrucciones: Abrir el Archivo, lee las parejas de Proveedor_1 y Proveedor_2.")
print("Si NO son el mismo producto, es un '1' en 'Es_Falso_Positivo'.")
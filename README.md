# Lenguaje-Gestual-Colombiano

Un proyecto de Machine Learning para la clasificación y reconocimiento del Lenguaje de Señas Colombiano utilizando [Menciona la técnica principal, ej: Redes Neuronales, Random Forest, etc.]

## Descripción

[...Describe brevemente qué hace el proyecto. ¿Cuál es el objetivo? ¿Qué problema resuelve? Ejemplo: "Este repositorio contiene los scripts para entrenar un modelo capaz de predecir la letra del alfabeto de señas colombiano a partir de los datos recolectados en la carpeta `data`"...]

---

## Cómo Empezar

Sigue estas instrucciones para tener una copia del proyecto corriendo en tu máquina local.

### Prerrequisitos

- Python 3.9+
- pip (El gestor de paquetes de Python)

### Instalación

1.  **Clona el repositorio:**
    ```bash
    git clone [https://github.com/juandsolina/Lenguaje-Gestual-Colombiano.git](https://github.com/juandsolina/Lenguaje-Gestual-Colombiano.git)
    cd Lenguaje-Gestual-Colombiano
    ```

2.  **Crea y activa un entorno virtual:**
    ```bash
    # En Windows
    python -m venv .venv
    .\.venv\Scripts\activate
    
    # En macOS/Linux
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Instala las dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

---

## Uso del Proyecto

Puedes usar este proyecto de dos maneras: ejecutando predicciones con un modelo ya entrenado o entrenando el modelo desde cero.

### Opción 1: Usar el Modelo Pre-entrenado (Recomendado)

1.  **Descargar el Modelo:**
    Descarga el archivo del modelo (`[NOMBRE_DE_TU_MODELO.pkl]`) desde nuestra página de [Releases de GitHub]([...Pega aquí el enlace a tu Release de GitHub después de subirlo...]).

2.  **Preparar el Proyecto:**
    Crea una carpeta llamada `models/` en la raíz del proyecto y coloca el archivo `[NOMBRE_DE_TU_MODELO.pkl]` dentro.

3.  **Ejecutar Predicciones:**
    Ejecuta el script de predicción:
    ```bash
    python src/predict.py
    ```

### Opción 2: Re-entrenar el Modelo (Para Desarrolladores)

1.  **Obtener los Datos:**
    El dataset original no se incluye en este repositorio por su tamaño. Debes descargarlo desde [AQUÍ TU ENLACE AL DATASET - Ej: Kaggle, Google Drive, etc.].

2.  **Preparar los Datos:**
    Descomprime y coloca todos los archivos `.csv` descargados dentro de la carpeta `data/` en la raíz del proyecto.

3.  **Ejecutar Entrenamiento:**
    Lanza el script de entrenamiento:
    ```bash
    python src/train_model.py
    ```
    Esto generará un nuevo archivo de modelo (ej. `sign_model.pkl`) en la carpeta `models/`.

## Scripts Principales

* `src/collect_data.py`: [..Breve descripción de qué hace este script..]
* `src/train_model.py`: Script principal que carga los datos de `data/`, los procesa y entrena el modelo.
* `src/predict.py`: Script que carga el modelo entrenado desde `models/` y realiza predicciones.

## Tecnologías Utilizadas

* Python
* Scikit-learn
* Pandas
* [...Otras librerías como TensorFlow, Keras, etc...]
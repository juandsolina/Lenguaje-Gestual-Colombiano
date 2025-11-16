import os
import glob
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_DIR = os.path.join(BASE, 'data')
MODEL_DIR = os.path.join(BASE, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Nombres de gestos para el reporte
GESTURE_NAMES = {
  0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "J",
    10: "K", 11: "L", 12: "M", 13: "N",14: "Ñ",
    15: "O", 16: "P", 17: "Q", 18: "R", 19: "S",
    20: "T", 21: "U", 22: "V", 23: "W", 24: "X",
    25: "Y", 26: "Z"
}


def normalize_landmarks(features):
    """
    Normaliza landmarks relativos a la muñeca (landmark 0)
    para ser invariante a la posición en la imagen
    """
    features = features.reshape(21, 3)  # 21 puntos, 3 coords (x, y, z)
    wrist = features[0]  # Punto de referencia: muñeca
    features = features - wrist  # Restar posición de muñeca
    
    # Normalizar por distancia máxima
    max_dist = np.max(np.linalg.norm(features, axis=1))
    if max_dist > 0:
        features = features / max_dist
    
    return features.flatten()


def load_data():
    """
    Carga todos los archivos CSV de la carpeta data/
    y aplica normalización basada en anclas
    """
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not files:
        raise FileNotFoundError("No hay archivos CSV en la carpeta data/. Corre collect_data.py primero.")
    
    X_list, y_list = [], []
    for f in files:
        print(f"Cargando: {os.path.basename(f)}")
        df = pd.read_csv(f, header=None)
        
        for _, row in df.iterrows():
            vals = row.values
            label = int(vals[0])
            
            # Detectar si hay 1 o 2 manos (63 o 126 features)
            num_features = len(vals) - 1
            if num_features >= 63:
                # Tomar solo primera mano para consistencia
                features = vals[1:64].astype(float)
                
                # Aplicar normalización basada en anclas
                try:
                    features_normalized = normalize_landmarks(features)
                    X_list.append(features_normalized)
                    y_list.append(label)
                except:
                    # Ignorar si hay error en normalización
                    continue
            else:
                continue  # Ignorar datos incompletos
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"\nTotal de muestras cargadas: {len(X)}")
    for label, name in GESTURE_NAMES.items():
        count = np.sum(y == label)
        if count > 0:
            print(f"  - {name}: {count} muestras")
    
    return X, y


def train_with_grid_search(X_train, y_train):
    """
    Entrena SVM con búsqueda de hiperparámetros óptimos
    """
    print("\n🔍 Buscando mejores hiperparámetros...")
    
    param_grid = {
        'svc__C': [0.1, 1, 10, 100],
        'svc__gamma': ['scale', 'auto', 0.001, 0.01],
        'svc__kernel': ['rbf', 'linear']
    }
    
    clf = make_pipeline(StandardScaler(), SVC(probability=True))
    grid_search = GridSearchCV(
        clf, 
        param_grid, 
        cv=5, 
        scoring='accuracy', 
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\n✅ Mejores parámetros: {grid_search.best_params_}")
    print(f"✅ Mejor accuracy (CV): {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def main():
    print("="*60)
    print("🚀 ENTRENAMIENTO DE MODELO - LENGUAJE DE SEÑAS COLOMBIANO")
    print("="*60)
    
    # 1. Cargar datos
    print("\n📂 Cargando datos...")
    try:
        X, y = load_data()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return
    
    if len(X) < 50:
        print("\n⚠️ ADVERTENCIA: Tienes pocas muestras. Se recomienda al menos 500-1000 por gesto.")
        print("   Ejecuta collect_data.py para grabar más datos.")
    
    # 2. Dividir en train/test
    print("\n📊 Dividiendo datos (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )
    print(f"   Train: {len(X_train)} muestras")
    print(f"   Test: {len(X_test)} muestras")
    
    # 3. Entrenar con búsqueda de hiperparámetros
    clf = train_with_grid_search(X_train, y_train)
    
    # 4. Evaluar en test set
    print("\n📈 Evaluando en test set...")
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, preds)
    confidence = probs.max(axis=1).mean()
    
    print(f"\n{'='*60}")
    print(f"🎯 RESULTADOS FINALES")
    print(f"{'='*60}")
    print(f"✅ Accuracy en test: {accuracy:.2%}")
    print(f"✅ Confianza promedio: {confidence:.2%}")
    
    # 5. Reporte detallado
    print(f"\n📋 Reporte de clasificación:")
    print("-"*60)
    # Obtener solo las etiquetas presentes en y_test
    unique_labels = sorted(np.unique(y_test))
    target_names = [GESTURE_NAMES[int(i)] for i in unique_labels]
    print(classification_report(y_test, preds, labels=unique_labels, target_names=target_names))
    
    # 6. Matriz de confusión
    print(f"\n🔢 Matriz de confusión:")
    print("-"*60)
    cm = confusion_matrix(y_test, preds, labels=unique_labels)
    print(f"{'':15s} " + " ".join([f"{name:12s}" for name in target_names]))
    for i, row in enumerate(cm):
        print(f"{target_names[i]:15s} " + " ".join([f"{val:12d}" for val in row]))
    
    # 7. Guardar modelo
    model_path = os.path.join(MODEL_DIR, "model.pkl")
    joblib.dump(clf, model_path)
    print(f"\n💾 Modelo guardado en: {model_path}")
    
    # 8. Interpretación de resultados
    print(f"\n{'='*60}")
    print("💡 INTERPRETACIÓN")
    print(f"{'='*60}")
    if accuracy >= 0.90:
        print("✅ ¡Excelente! Tu modelo tiene muy buena precisión.")
    elif accuracy >= 0.80:
        print("✅ Buen modelo. Funciona bien para detección básica.")
    elif accuracy >= 0.70:
        print("⚠️ Precisión aceptable pero mejorable.")
        print("   💡 Sugerencia: Graba más datos o verifica que las señas sean distintas.")
    else:
        print("❌ Precisión baja. Necesitas más datos o revisar la calidad.")
        print("   💡 Sugerencias:")
        print("      1. Graba al menos 10-15 repeticiones más por gesto")
        print("      2. Asegúrate de hacer las señas de forma consistente")
        print("      3. Verifica buena iluminación al grabar")
    
    print(f"\n{'='*60}")
    print("✅ Entrenamiento completado. Ahora puedes usar predict.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

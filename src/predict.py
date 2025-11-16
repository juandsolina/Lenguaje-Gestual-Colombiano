import cv2
import mediapipe as mp
import joblib
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from datetime import datetime

BASE = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH = os.path.join(BASE, 'models', 'model.pkl')

# Etiquetas - Abecedario LSC
LABELS = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "J",
    10: "K", 11: "L", 12: "M", 13: "N",14: "Ñ", 
    15: "O", 16: "P", 17: "Q", 18: "R", 19: "S",
    20: "T", 21: "U", 22: "V", 23: "W", 24: "X",
    25: "Y", 26: "Z"
}

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def normalize_landmarks(features):
    """
    Normaliza landmarks de la misma forma que en entrenamiento
    (relativo a la muñeca)
    """
    try:
        features = features.reshape(21, 3)
        wrist = features[0]
        features = features - wrist
        
        max_dist = np.max(np.linalg.norm(features, axis=1))
        if max_dist > 0:
            features = features / max_dist
        
        return features.flatten()
    except:
        return None


class PredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Predicción LSC - Sign Language (MVP)")
        self.root.geometry("400x220")

        # Título
        title = ttk.Label(root, text="🤟 Detección de Lenguaje de Señas Colombiano", 
                         font=("Arial", 11, "bold"))
        title.pack(pady=10)

        # Información del modelo
        self.model_info = ttk.Label(root, text="Estado: Modelo no cargado", 
                                    foreground="gray")
        self.model_info.pack(pady=5)

        # Frame de controles
        control_frame = ttk.Frame(root)
        control_frame.pack(pady=10)

        ttk.Button(control_frame, text="▶ Iniciar Predicción", 
                  command=self.start_thread, width=20).grid(row=0, column=0, padx=5, pady=5)
        ttk.Button(control_frame, text="📁 Abrir carpeta modelos", 
                  command=self.open_models_folder, width=20).grid(row=1, column=0, padx=5, pady=5)
        ttk.Button(control_frame, text="❌ Cerrar", 
                  command=root.quit, width=20).grid(row=2, column=0, padx=5, pady=5)

        # Instrucciones
        instructions = ttk.Label(root, text="Presiona ESC en la ventana de video para salir",
                               foreground="blue", font=("Arial", 8))
        instructions.pack(pady=5)

        self.running = False
        self.check_model()

    def check_model(self):
        """Verifica si el modelo existe"""
        if os.path.exists(MODEL_PATH):
            self.model_info.config(text="✅ Modelo encontrado y listo", foreground="green")
        else:
            self.model_info.config(text="❌ Modelo no encontrado. Entrena primero.", 
                                 foreground="red")

    def open_models_folder(self):
        path = os.path.abspath(os.path.join(BASE, 'models'))
        try:
            os.makedirs(path, exist_ok=True)
            if os.name == 'nt':
                os.startfile(path)
            elif os.name == 'posix':
                os.system(f'xdg-open "{path}"')
        except Exception as e:
            messagebox.showinfo("Info", f"No se pudo abrir la carpeta: {e}")

    def start_thread(self):
        if self.running:
            messagebox.showwarning("Advertencia", "La predicción ya está en ejecución")
            return
        t = threading.Thread(target=self.run_predict)
        t.daemon = True
        t.start()

    def run_predict(self):
        # Verificar modelo
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", 
                               "No se encontró el modelo.\n\nEntrena primero ejecutando train_model.py")
            return

        self.running = True
        
        try:
            # Cargar modelo
            print("="*70)
            print("🤟 INICIANDO DETECCIÓN DE LENGUAJE DE SEÑAS COLOMBIANO")
            print("="*70)
            print("Cargando modelo...")
            model = joblib.load(MODEL_PATH)
            print("✅ Modelo cargado exitosamente\n")
            
            # Iniciar cámara
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                messagebox.showerror("Error", "No se pudo acceder a la cámara")
                self.running = False
                return
            
            # Configurar ventana
            window_name = "Predicción LSC - Presiona ESC para salir"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            # Variables para suavizado
            prediction_buffer = []
            buffer_size = 5
            
            # Variables para formar palabras
            palabra_actual = []
            
            print("📹 Cámara activa - Mostrando detecciones en tiempo real:")
            print("-"*70)
            print("💡 INSTRUCCIONES MODO MANUAL:")
            print("   - Haz la letra y presiona 'A' para AGREGAR la letra detectada")
            print("   - Presiona ESPACIO para agregar un espacio")
            print("   - Presiona ENTER para mostrar la palabra completa")
            print("   - Presiona BACKSPACE para borrar la última letra")
            print("   - Presiona 'C' para limpiar todo")
            print("   - Presiona ESC para salir")
            print("-"*70)
            
            with mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6
            ) as hands:
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    # Voltear horizontalmente para efecto espejo
                    frame = cv2.flip(frame, 1)
                    h, w, _ = frame.shape
                    
                    # Procesar con MediaPipe
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = hands.process(frame_rgb)
                    
                    label_text = "Sin detección"
                    prob_text = ""
                    color = (0, 0, 255)  # Rojo por defecto
                    
                    if res.multi_hand_landmarks:
                        hand_landmarks = res.multi_hand_landmarks[0]
                        
                        # Extraer coordenadas
                        feat = []
                        for lm in hand_landmarks.landmark:
                            feat.extend([lm.x, lm.y, lm.z])
                        
                        if len(feat) >= 63:
                            # Normalizar
                            features_array = np.array(feat[:63])
                            features_normalized = normalize_landmarks(features_array)
                            
                            if features_normalized is not None:
                                X = features_normalized.reshape(1, -1)
                                
                                # Predecir
                                pred = model.predict(X)[0]
                                probs = model.predict_proba(X)[0]
                                confidence = probs[int(pred)]
                                
                                # Buffer para suavizar predicciones
                                prediction_buffer.append(int(pred))
                                if len(prediction_buffer) > buffer_size:
                                    prediction_buffer.pop(0)
                                
                                # Usar la predicción más común del buffer
                                most_common = max(set(prediction_buffer), 
                                                key=prediction_buffer.count)
                                
                                label_text = LABELS.get(most_common, str(most_common))
                                prob_text = f"{confidence*100:.1f}%"
                                
                                # Cambiar color según confianza
                                if confidence > 0.8:
                                    color = (0, 255, 0)  # Verde
                                elif confidence > 0.6:
                                    color = (0, 255, 255)  # Amarillo
                                else:
                                    color = (0, 165, 255)  # Naranja
                        
                        # Dibujar landmarks
                        mp_drawing.draw_landmarks(
                            frame, 
                            hand_landmarks, 
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3)
                        )
                    
                    # Dibujar interfaz
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (10, 10), (w-10, 200), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                    
                    # Texto de predicción actual
                    display_text = label_text.upper()
                    cv2.putText(frame, f"Letra detectada: {display_text}", (20, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                    
                    if prob_text:
                        cv2.putText(frame, f"Confianza: {prob_text}", (20, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Mostrar palabra formada
                    palabra_display = ''.join(palabra_actual) if palabra_actual else "[vacío]"
                    cv2.putText(frame, f"Palabra: {palabra_display}", (20, 140),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
                    
                    # Instrucciones principales
                    cv2.putText(frame, "Presiona 'A' para AGREGAR letra detectada", 
                               (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Instrucciones secundarias
                    cv2.putText(frame, "SPACE=espacio | ENTER=mostrar | BACK=borrar | C=limpiar | ESC=salir", 
                               (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Mostrar frame
                    cv2.imshow(window_name, frame)
                    
                    # Manejar teclas
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == 27:  # ESC - Salir
                        break
                    elif key == ord('a') or key == ord('A'):  # A - AGREGAR LETRA
                        if label_text != "Sin detección":
                            letra = label_text
                            palabra_actual.append(letra)
                            timestamp = datetime.now().strftime("%H:%M:%S")
                            print(f"[{timestamp}] ✅ Letra agregada: '{letra}' → Palabra: {''.join(palabra_actual)}")
                    elif key == 32:  # ESPACIO - Agregar espacio
                        palabra_actual.append(' ')
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] ➕ Espacio agregado → Palabra: {''.join(palabra_actual)}")
                    elif key == 13:  # ENTER - Mostrar palabra completa
                        palabra_final = ''.join(palabra_actual)
                        print("\n" + "="*70)
                        print(f"📝 PALABRA COMPLETA: '{palabra_final}'")
                        print("="*70 + "\n")
                    elif key == 8:  # BACKSPACE - Borrar última letra
                        if palabra_actual:
                            letra_borrada = palabra_actual.pop()
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] ⬅️ Letra borrada: '{letra_borrada}' → Palabra: {''.join(palabra_actual)}")
                    elif key == ord('c') or key == ord('C'):  # C - Limpiar todo
                        palabra_actual = []
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] 🗑️ Palabra limpiada")
            
            cap.release()
            cv2.destroyAllWindows()
            
            # Mostrar resumen final
            if palabra_actual:
                print("\n" + "="*70)
                print(f"📝 PALABRA FINAL: '{''.join(palabra_actual)}'")
                print("="*70 + "\n")
            
            print("\n" + "="*70)
            print("✅ Predicción finalizada")
            print("="*70 + "\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error durante la predicción:\n{str(e)}")
            print(f"❌ Error: {e}")
        
        finally:
            self.running = False


if __name__ == "__main__":
    print("="*70)
    print("🤟 PREDICTOR DE LENGUAJE DE SEÑAS COLOMBIANO")
    print("="*70)
    root = tk.Tk()
    app = PredictorApp(root)
    root.mainloop()

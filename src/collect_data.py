import cv2
import mediapipe as mp
import csv
import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox


# Config MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)


# Gestos (nombres que se usarán en archivos CSV)
GESTOS = {
    "A": 0, "B": 1, "C": 2, "D": 3, "E": 4,
    "F": 5, "G": 6, "H": 7, "I": 8, "J": 9,
    "K": 10, "L": 11, "M": 12, "N": 13,"Ñ": 14,
    "O": 15, "P": 16, "Q": 17, "R": 18, "S": 19,
    "T": 20, "U": 21, "V": 22, "W": 23, "X": 24,
    "Y": 25, "Z": 26
}


class CollectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Captura de Gestos - Sign Language LSC")
        self.root.geometry("450x250")


        # Widgets
        ttk.Label(root, text="Selecciona gesto:", font=("Arial", 10, "bold")).pack(pady=(10,0))
        self.gesto_var = tk.StringVar(value="hola")
        ttk.Combobox(root, textvariable=self.gesto_var, values=list(GESTOS.keys()), 
                     state="readonly", width=30).pack(pady=5)


        ttk.Label(root, text="Duración (segundos) por grabación:").pack(pady=(10,0))
        self.duracion_var = tk.IntVar(value=5)
        ttk.Entry(root, textvariable=self.duracion_var, width=10).pack()


        ttk.Label(root, text="Número de repeticiones:").pack(pady=(10,0))
        self.reps_var = tk.IntVar(value=15)
        ttk.Entry(root, textvariable=self.reps_var, width=10).pack()


        self.status_label = ttk.Label(root, text="Estado: listo", foreground="green")
        self.status_label.pack(pady=(10,0))


        btn_frame = ttk.Frame(root)
        btn_frame.pack(pady=10)
        ttk.Button(btn_frame, text="▶ Grabar", command=self.start_capture_thread).grid(row=0, column=0, padx=5)
        ttk.Button(btn_frame, text="📁 Abrir carpeta data", command=self.open_data_folder).grid(row=0, column=1, padx=5)
        ttk.Button(btn_frame, text="❌ Cerrar", command=root.quit).grid(row=0, column=2, padx=5)


        self.capturing = False


    def open_data_folder(self):
        path = os.path.abspath(DATA_DIR)
        try:
            os.makedirs(path, exist_ok=True)
            if os.name == 'nt':
                os.startfile(path)
            elif os.name == 'posix':
                os.system(f'xdg-open "{path}"')
        except Exception as e:
            messagebox.showinfo("Info", f"No se pudo abrir la carpeta: {e}")


    def start_capture_thread(self):
        if self.capturing:
            return
        t = threading.Thread(target=self.capture_sequence)
        t.daemon = True
        t.start()


    def capture_sequence(self):
        gesture = self.gesto_var.get()
        duration = max(1, int(self.duracion_var.get()))
        reps = max(1, int(self.reps_var.get()))
        self.capturing = True


        filename = os.path.join(DATA_DIR, f"{gesture}.csv")
        self.status_label.config(text=f"Estado: grabando {gesture} ({reps}x{duration}s)...")


        cap = cv2.VideoCapture(0)
        with mp_hands.Hands(static_image_mode=False,
                            max_num_hands=2,
                            min_detection_confidence=0.5,
                            min_tracking_confidence=0.5) as hands, \
             open(filename, 'a', newline='') as f:
            writer = csv.writer(f)


            for r in range(reps):
                start_time = time.time()
                self.status_label.config(text=f"Estado: grabando {gesture} rep {r+1}/{reps}")
                while True:
                    if (time.time() - start_time) > duration:
                        break
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    # Voltear frame para efecto espejo
                    frame = cv2.flip(frame, 1)
                    h, w, _ = frame.shape
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = hands.process(frame_rgb)


                    if res.multi_hand_landmarks:
                        # Para cada mano detectada, guardamos su 21 puntos * 3 (x,y,z)
                        for hand_landmarks in res.multi_hand_landmarks:
                            row = [GESTOS[gesture]]
                            for lm in hand_landmarks.landmark:
                                row += [lm.x, lm.y, lm.z]
                            writer.writerow(row)
                            
                            # ✅ DIBUJAR LANDMARKS EN LA CÁMARA
                            mp_drawing.draw_landmarks(
                                frame, 
                                hand_landmarks, 
                                mp_hands.HAND_CONNECTIONS,
                                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3)
                            )


                    # Tiempo restante
                    time_left = int(duration - (time.time() - start_time))
                    
                    # Fondo semi-transparente para el texto
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (10, 10), (min(550, w-10), 110), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                    
                    # Mostrar feedback al usuario
                    cv2.putText(frame, f"Grabando: {gesture.upper().replace('_', ' ')}", (20, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    cv2.putText(frame, f"Rep {r+1}/{reps} - Tiempo: {time_left}s", (20, 85),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.imshow("Capturando LSC - Presiona ESC para cancelar", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        self.status_label.config(text="Estado: cancelado por usuario")
                        cap.release()
                        cv2.destroyAllWindows()
                        self.capturing = False
                        return


            cap.release()
            cv2.destroyAllWindows()


        self.status_label.config(text="Estado: captura finalizada")
        self.capturing = False
        messagebox.showinfo("Info", f"Captura de '{gesture}' completada.\nArchivo: {filename}")


if __name__ == "__main__":
    print("="*70)
    print(">>> COLECTOR DE GESTOS LSC INICIANDO...")
    print("="*70)
    root = tk.Tk()
    app = CollectorApp(root)
    root.mainloop()

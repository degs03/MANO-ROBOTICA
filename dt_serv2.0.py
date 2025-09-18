import sys
import time
import cv2
import numpy as np
import mediapipe as mp

from PySide6.QtCore import Qt, QTimer, QPoint, QRect
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QLabel, QVBoxLayout,
    QHBoxLayout, QFrame, QStatusBar, QSizePolicy
)

# -------------------- MEDIAPIPE --------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# -------------------- MAPEOS / CONSTANTES --------------------
LETRAS_DEDOS = {
    "A": [1, 1, 1, 1, 1],
    "B": [0, 1, 1, 1, 1],
    "C": [1, 0, 1, 1, 1],
    "D": [1, 0, 1, 1, 0],
    "E": [1, 1, 1, 1, 0]
}

# Colores de referencia (BGR) → letra
COLORES_LETRAS_BGR = {
    (0, 0, 255): "A",     # Rojo
    (0, 255, 0): "B",     # Verde
    (255, 0, 0): "C",     # Azul
    (0, 255, 255): "D",   # Amarillo
    (255, 0, 255): "E"    # Magenta
}

# Tolerancias de "familia" de color en HSV
HUE_TOL_DEG = 18         # tolerancia de tono (± grados) para considerar "misma gama"
SAT_MIN = 60             # saturación mínima para considerar color (0-255)
VAL_MIN = 40             # valor mínimo para descartar zonas muy oscuras (0-255)

RADIO_CIRCULO = 80       # ROI central para detección de color (px)
DWELL_TIME = 0.6         # seg. de permanencia para “click” con dedo
CLICK_COOLDOWN = 0.7     # seg. entre clicks

FINGER_DOT_RADIUS = 8    # más pequeño
PROGRESS_RING_RADIUS = 18

# -------------------- UTILIDADES --------------------
def mapear_a_angulos(estados):
    pulgar = 0 if estados[0] == 0 else 120
    indice = 150 if estados[1] == 0 else 0
    medio  = 120 if estados[2] == 0 else 0
    anular = 0 if estados[3] == 0 else 120
    menique = 0 if estados[4] == 0 else 170
    return [pulgar, indice, medio, anular, menique]

def enviar_simulado(angulos):
    mensaje = ','.join(str(a) for a in angulos)
    print(f"[SIM->SERIAL] {mensaje}")

def estados_dedos_desde_landmarks(lm):
    # Heurística sencilla (mano en espejo)
    pulgar_cerrado = 0 if lm[4].x < lm[3].x else 1
    indice_cerrado = 0 if lm[8].y < lm[6].y else 1
    medio_cerrado  = 0 if lm[12].y < lm[10].y else 1
    anular_cerrado = 0 if lm[16].y < lm[14].y else 1
    menique_cerrado= 0 if lm[20].y < lm[18].y else 1
    return [pulgar_cerrado, indice_cerrado, medio_cerrado, anular_cerrado, menique_cerrado]

def blur_con_spotlight_circular(frame_bgr, cx, cy, r):
    """Borroso en toda la imagen excepto un círculo centrado en (cx, cy) de radio r."""
    k = max(15, (min(frame_bgr.shape[0], frame_bgr.shape[1]) // 60) * 2 + 1)  # impar, proporcional
    blurred = cv2.GaussianBlur(frame_bgr, (k, k), 0)

    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    feather = max(8, r // 6) * 2 + 1
    mask = cv2.GaussianBlur(mask, (feather, feather), 0)

    mask_f = (mask / 255.0)[:, :, None]
    comp = (frame_bgr * mask_f + blurred * (1 - mask_f)).astype(np.uint8)
    return comp

# --- Conversión de referencias a HSV (1 vez) ---
def bgr_to_hsv_pixel(bgr):
    arr = np.uint8([[bgr]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)[0,0]
    return hsv  # (H:0-179, S:0-255, V:0-255)

REFS_HSV = { tuple(k): bgr_to_hsv_pixel(np.array(k, dtype=np.uint8)) for k in COLORES_LETRAS_BGR.keys() }

def hue_circ_dist(h1, h2):
    """Distancia circular de tono en unidades OpenCV (0-179)."""
    d = abs(int(h1) - int(h2))
    return min(d, 180 - d)

def letra_por_color_con_familia(color_bgr):
    """
    Devuelve la letra del color más cercano SOLO si:
    - S y V superan mínimos (descarta grises/negros).
    - El tono está dentro de HUE_TOL_DEG respecto a algún color de referencia.
    Entre candidatos válidos, elige el de menor distancia euclídea en BGR.
    """
    hsv = bgr_to_hsv_pixel(color_bgr)
    H, S, V = int(hsv[0]), int(hsv[1]), int(hsv[2])

    if S < SAT_MIN or V < VAL_MIN:
        return None  # sin suficiente cromaticidad o muy oscuro

    # Convertimos tolerancia de grados a escala OpenCV (0-179 ≈ 0-360°/2)
    hue_tol_units = int(round(HUE_TOL_DEG / 2))

    candidatos = []
    for bgr_ref, letra in COLORES_LETRAS_BGR.items():
        h_ref = int(REFS_HSV[tuple(bgr_ref)][0])
        if hue_circ_dist(H, h_ref) <= hue_tol_units:
            # Misma gama → calcular distancia en BGR para decidir el más parecido
            dist = np.linalg.norm(np.array(color_bgr, dtype=float) - np.array(bgr_ref, dtype=float))
            candidatos.append((dist, letra))

    if not candidatos:
        return None

    candidatos.sort(key=lambda x: x[0])
    return candidatos[0][1]

# -------------------- UI PRINCIPAL --------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        # ---------- Ventana ----------
        self.setWindowTitle("Control de Mano Robótica — UI Pro (PC-side)")
        self.resize(1200, 740)

        # ---------- Estado ----------
        self.modo = "menu"  # "menu" | "color" | "tiempo_real"
        self.color_actual = (0, 0, 0)
        self.ultima_letra = "-"
        self.fps = 0.0
        self.fullscreen = False

        # Dwell-click
        self._hover_target = None
        self._hover_start = None
        self._last_click = 0.0

        # ---------- Cámara ----------
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("⚠️ No se pudo abrir la cámara")

        # ---------- Mediapipe ----------
        self.hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)

        # ---------- Widgets base ----------
        central = QWidget()
        self.setCentralWidget(central)

        # Lienzo de video (se adapta a la ventana entera disponible)
        self.video_label = QLabel()
        self.video_label.setObjectName("Video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setScaledContents(True)  # mapea dedo↔overlay 1:1
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Overlay: contenedor transparente sobre el video
        self.overlay = QWidget(self.video_label)
        self.overlay.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.overlay.setAttribute(Qt.WA_NoSystemBackground, True)
        self.overlay.setStyleSheet("background: transparent;")
        self.overlay.raise_()

        # Barra vertical de botones (siempre dentro del video)
        self.btn_menu = QPushButton("🏠 Menú", self.overlay);  self.btn_menu.setObjectName("BtnMenu")
        self.btn_color = QPushButton("🎨 Detectar Color", self.overlay); self.btn_color.setObjectName("BtnColor")
        self.btn_mov   = QPushButton("🖐️ Movimiento Real", self.overlay); self.btn_mov.setObjectName("BtnMov")
        self.btn_full  = QPushButton("⛶", self.overlay); self.btn_full.setObjectName("BtnFull")

        for b in (self.btn_menu, self.btn_color, self.btn_mov, self.btn_full):
            b.setCursor(Qt.PointingHandCursor)

        # HUD a la derecha
        self.hud_label = QLabel()
        self.hud_label.setObjectName("HUD")
        self.hud_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.hud_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        hud_frame = QFrame()
        hud_layout = QVBoxLayout(hud_frame)
        hud_layout.addWidget(self.hud_label)
        hud_frame.setObjectName("HudFrame")
        hud_frame.setFixedWidth(300)

        # Contenedor principal
        mid_layout = QHBoxLayout()
        mid_layout.addWidget(self.video_label, 1)
        mid_layout.addWidget(hud_frame, 0)

        main_layout = QVBoxLayout(central)
        main_layout.addLayout(mid_layout)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Listo. Botones siempre disponibles sobre la cámara.")

        # ---------- Estilos (gris claro en botones) ----------
        self.setStyleSheet("""
        QMainWindow { background-color: #121215; }
        #Video {
            background-color: #000;
            border: 1px solid #2a2a33;
            border-radius: 12px;
            min-height: 520px;
        }
        #HudFrame {
            background-color: rgba(26,26,32, 0.65);
            border: 1px solid #2a2a33;
            border-radius: 12px;
            padding: 14px;
            margin-left: 10px;
        }
        #HUD { color: #e9e9ef; font-family: "Segoe UI", Arial; font-size: 14px; line-height: 1.4; }

        QPushButton {
            background-color: #E5E7EB;  /* gris claro */
            color: #0f172a;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            padding: 10px 14px;
            font-size: 15px;
        }
        QPushButton:hover { background-color: #d1d5db; }
        QPushButton:pressed { background-color: #cbd5e1; }
        #BtnFull {
            min-width: 44px; min-height: 44px; max-width: 44px; max-height: 44px;
            padding: 0; font-size: 18px; font-weight: 700;
        }
        """)

        # ---------- Conexiones ----------
        self.btn_menu.clicked.connect(self.modo_menu)
        self.btn_color.clicked.connect(self.modo_color)
        self.btn_mov.clicked.connect(self.modo_movimiento)
        self.btn_full.clicked.connect(self.toggle_fullscreen)

        # ---------- Timer ----------
        self.timer = QTimer()
        self.timer.timeout.connect(self.actualizar_frame)
        self.timer.start(30)

        self._t0 = time.time()
        self._frames = 0
        self.modo_menu()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.overlay.resize(self.video_label.size())
        self._posicionar_botonera()

    def _posicionar_botonera(self):
        """Coloca los botones en un 'dock' vertical dentro del video, siempre accesibles."""
        vw, vh = self.overlay.width(), self.overlay.height()
        margin = 16
        bw, bh = 210, 44
        spacing = 12

        total_h = bh * 3 + spacing * 2
        x = margin
        y0 = max(margin, (vh - total_h) // 2)

        self.btn_menu.setGeometry(x, y0, bw, bh)
        self.btn_color.setGeometry(x, y0 + bh + spacing, bw, bh)
        self.btn_mov.setGeometry(x, y0 + 2 * (bh + spacing), bw, bh)

        # Fullscreen en esquina superior derecha
        self.btn_full.setGeometry(vw - (margin + 44), margin, 44, 44)

    # -------------------- Modos --------------------
    def modo_menu(self):
        self.modo = "menu"
        self.status.showMessage("Modo: Menú. Usa la botonera o el dedo índice (dwell).")
        self.hud_label.setText(self._hud_text())

    def modo_color(self):
        self.modo = "color"
        self.status.showMessage("🔴 Modo: Detectar Color (círculo central, resto borroso)")
        self.hud_label.setText(self._hud_text())

    def modo_movimiento(self):
        self.modo = "tiempo_real"
        self.status.showMessage("🟢 Modo: Movimiento Real")
        self.hud_label.setText(self._hud_text())

    # -------------------- Fullscreen --------------------
    def toggle_fullscreen(self):
        if self.fullscreen:
            self.showNormal()
        else:
            self.showFullScreen()
        self.fullscreen = not self.fullscreen
        self._posicionar_botonera()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_F, Qt.Key_F11):
            self.toggle_fullscreen()
        return super().keyPressEvent(e)

    # -------------------- Bucle principal --------------------
    def actualizar_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        frame_bgr_original = frame.copy()
        cx, cy = w // 2, h // 2
        mensaje_color = None

        if self.modo == "color":
            # Imagen borrosa salvo círculo central
            frame = blur_con_spotlight_circular(frame, cx, cy, RADIO_CIRCULO)

            # Muestreo de color en el frame original (no borroso)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (cx, cy), RADIO_CIRCULO, 255, -1)
            mean_val = cv2.mean(frame_bgr_original, mask=mask)
            color_bgr = (int(mean_val[0]), int(mean_val[1]), int(mean_val[2]))
            self.color_actual = color_bgr

            # Borde del círculo
            cv2.circle(frame, (cx, cy), RADIO_CIRCULO, (255, 255, 255), 2)

            # Clasificación por familia HSV + cercanía
            letra = letra_por_color_con_familia(color_bgr)
            if letra:
                self.ultima_letra = letra
                estados = LETRAS_DEDOS[letra]
                angulos = mapear_a_angulos(estados)
                enviar_simulado(angulos)
                txt = f"Letra: {self.ultima_letra}"
            else:
                self.ultima_letra = "-"
                txt = "No se ha detectado ningún color"

            cv2.putText(frame, txt, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 220, 140), 2)

        elif self.modo == "tiempo_real":
            if results and results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    lm = hand_landmarks.landmark
                    estados = estados_dedos_desde_landmarks(lm)
                    angulos = mapear_a_angulos(estados)
                    enviar_simulado(angulos)

                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    texto = ["Pulgar", "Índice", "Medio", "Anular", "Meñique"]
                    for i, t in enumerate(texto):
                        estado_texto = "Abierto" if estados[i] == 0 else "Cerrado"
                        cv2.putText(frame, f"{t}: {estado_texto}", (10, 30 + (i+1)*28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 140), 2)

        # --- Interacción con botones por dedo índice (dwell click) ---
        if results and results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            fx = int(hand_landmarks.landmark[8].x * w)
            fy = int(hand_landmarks.landmark[8].y * h)
            cv2.circle(frame, (fx, fy), FINGER_DOT_RADIUS, (0, 0, 255), -1)

            # Coordenadas locales al overlay (hijo del QLabel)
            lx = int(hand_landmarks.landmark[8].x * self.video_label.width())
            ly = int(hand_landmarks.landmark[8].y * self.video_label.height())
            finger_in_overlay = QPoint(lx, ly)

            now = time.time()
            target = self._boton_bajo_punto_overlay(finger_in_overlay)
            if target is not None:
                if self._hover_target is None or self._hover_target != target:
                    self._hover_target = target
                    self._hover_start = now
                else:
                    progreso = (now - self._hover_start) / DWELL_TIME
                    progreso = max(0.0, min(1.0, progreso))
                    cv2.circle(frame, (fx, fy), PROGRESS_RING_RADIUS, (255, 255, 255), 2)
                    cv2.putText(frame, f"{int(progreso*100)}%", (fx - 18, fy - 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    if progreso >= 1.0 and (now - self._last_click) > CLICK_COOLDOWN:
                        target.click()
                        self._last_click = now
                        self._hover_target = None
                        self._hover_start = None
            else:
                self._hover_target = None
                self._hover_start = None

        # --- FPS ---
        self._frames += 1
        dt = time.time() - self._t0
        if dt >= 1.0:
            self.fps = self._frames / dt
            self._frames = 0
            self._t0 = time.time()

        self.hud_label.setText(self._hud_text())

        # Mostrar video
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, frame.shape[1], frame.shape[0], rgb.strides[0], QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    # -------------------- Helpers UI --------------------
    def _boton_bajo_punto_overlay(self, p_overlay: QPoint):
        for btn in (self.btn_menu, self.btn_color, self.btn_mov, self.btn_full):
            if btn.geometry().contains(p_overlay):
                return btn
        return None

    def _hud_text(self):
        b, g, r = self.color_actual
        letra = self.ultima_letra
        letra_line = (f"• Letra detectada: <span style='color:#ffd479'>{letra}</span>"
                      if letra != "-" else "• No se ha detectado ningún color")
        return (
            f"<b>Estado</b><br>"
            f"• Modo actual: <span style='color:#98f5d0'>{self.modo}</span><br>"
            f"• FPS: {self.fps:.1f}<br><br>"
            f"<b>Color / Letra (modo color)</b><br>"
            f"• BGR: ({b}, {g}, {r})<br>"
            f"{letra_line}<br><br>"
            f"<b>Gestos</b><br>"
            f"• 0 = dedo abierto, 1 = dedo cerrado"
        )

    # -------------------- Cierre --------------------
    def closeEvent(self, event):
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
            if self.hands:
                self.hands.close()
        except Exception:
            pass
        return super().closeEvent(event)

# -------------------- Arranque --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    try:
        win = MainWindow()
        win.show()
        sys.exit(app.exec())
    except Exception as e:
        print(f"Error fatal: {e}")
        sys.exit(1)

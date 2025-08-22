import cv2
import mediapipe as mp
import serial
import numpy as np
import time

# -------------------- CONFIGURACIÓN ARDUINO --------------------
arduino = serial.Serial('COM3', 9600, timeout=1)
time.sleep(2)

# -------------------- MEDIAPIPE --------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# -------------------- VARIABLES --------------------
modo = "menu"  # menu, color, tiempo_real
botones = [("Detectar Color", (100,150,300,200)), ("Movimiento Real", (100,250,300,300))]
boton_atras = (20,20,120,60)
radio_circulo = 50
color_actual = (0,0,0)

# Letras con combinaciones de dedos cerrados
letras_dedos = {
    "A": [1,1,1,1,1],
    "B": [0,1,1,1,1],
    "C": [1,0,1,1,1],
    "D": [1,0,1,1,0],
    "E": [1,1,1,1,0]
}

# Colores asociados a letras (BGR)
colores_letras = {
    (0,0,255): "A",   # Rojo
    (0,255,0): "B",   # Verde
    (255,0,0): "C",   # Azul
    (0,255,255): "D", # Amarillo
    (255,0,255): "E"  # Magenta
}

# -------------------- FUNCIONES --------------------
def mapear_a_angulos(estados):
    pulgar = 0 if estados[0]==0 else 120
    indice = 150 if estados[1]==0 else 0
    medio = 120 if estados[2]==0 else 0
    anular = 0 if estados[3]==0 else 120
    menique = 0 if estados[4]==0 else 170
    return [pulgar, indice, medio, anular, menique]

def enviar_a_arduino(angulos):
    mensaje = ','.join(str(a) for a in angulos) + '\n'
    arduino.write(mensaje.encode())

def dibujar_botones(frame):
    for (texto, (x1,y1,x2,y2)) in botones:
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),-1)
        cv2.putText(frame,texto,(x1+5,y1+35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)
    cv2.rectangle(frame,(boton_atras[0],boton_atras[1]),(boton_atras[2],boton_atras[3]),(0,0,255),-1)
    cv2.putText(frame,"Atrás",(boton_atras[0]+5,boton_atras[1]+35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)
    return frame

def detectar_boton(x,y):
    for (texto, (x1,y1,x2,y2)) in botones:
        if x1<x<x2 and y1<y<y2:
            return texto
    if boton_atras[0]<x<boton_atras[2] and boton_atras[1]<y<boton_atras[3]:
        return "Atrás"
    return None

def detectar_color(frame):
    h,w,_ = frame.shape
    cx, cy = w-70, h-70
    cv2.circle(frame,(cx,cy),radio_circulo,(255,255,255),2)
    mask = np.zeros((h,w),dtype=np.uint8)
    cv2.circle(mask,(cx,cy),radio_circulo,255,-1)
    mean_val = cv2.mean(frame,mask=mask)
    bgr = (int(mean_val[0]),int(mean_val[1]),int(mean_val[2]))
    return bgr

def color_a_letra(color):
    min_dist = float('inf')
    letra = None
    for col, l in colores_letras.items():
        dist = np.sqrt((color[0]-col[0])**2 + (color[1]-col[1])**2 + (color[2]-col[2])**2)
        if dist < min_dist:
            min_dist = dist
            letra = l
    return letra

# -------------------- CÁMARA --------------------
cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame,1)
        h,w,_ = frame.shape
        frame_rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if modo=="menu":
            frame = dibujar_botones(frame)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    x = int(hand_landmarks.landmark[8].x*w)
                    y = int(hand_landmarks.landmark[8].y*h)
                    click = detectar_boton(x,y)
                    if click=="Detectar Color":
                        modo="color"
                    elif click=="Movimiento Real":
                        modo="tiempo_real"

        elif modo=="color":
            color_actual = detectar_color(frame)
            letra = color_a_letra(color_actual)
            if letra:
                estados = letras_dedos[letra]
                angulos = mapear_a_angulos(estados)
                enviar_a_arduino(angulos)
                cv2.putText(frame,f"Letra detectada: {letra}",(10,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.rectangle(frame,(20,20),(120,60),(0,0,255),-1)
            cv2.putText(frame,"Atrás",(25,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)

        elif modo=="tiempo_real":
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    lm = hand_landmarks.landmark
                    estados = [
                        0 if lm[4].x < lm[3].x else 1,
                        0 if lm[8].y < lm[6].y else 1,
                        0 if lm[12].y < lm[10].y else 1,
                        0 if lm[16].y < lm[14].y else 1,
                        0 if lm[20].y < lm[18].y else 1
                    ]
                    angulos = mapear_a_angulos(estados)
                    enviar_a_arduino(angulos)
                    mp_drawing.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)
                    texto = ["Pulgar","Indice","Medio","Anular","Menique"]
                    for i,t in enumerate(texto):
                        estado_texto = "Abierto" if estados[i]==0 else "Cerrado"
                        cv2.putText(frame,f"{t}: {estado_texto}",(10,30+i*30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

            cv2.rectangle(frame,(20,20),(120,60),(0,0,255),-1)
            cv2.putText(frame,"Atrás",(25,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)

        # Atrás en cualquier modo
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                x = int(hand_landmarks.landmark[8].x*w)
                y = int(hand_landmarks.landmark[8].y*h)
                click = detectar_boton(x,y)
                if click=="Atrás":
                    modo="menu"

        cv2.imshow("Mano",frame)
        if cv2.waitKey(1) & 0xFF==27:
            break

cap.release()
cv2.destroyAllWindows()
arduino.close()

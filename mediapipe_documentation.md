# 🤖 Documentation MediaPipe — Python (Tasks API)

> **MediaPipe** est la bibliothèque ML de Google pour la vision par ordinateur, la détection de corps, de mains, de visages, la reconnaissance de gestes, la segmentation et plus encore — en temps réel, sur CPU ou GPU.
>
> Cette documentation couvre la **Tasks API** (MediaPipe 0.10+), l'API moderne et recommandée.

---

## Table des matières

1. [Installation et imports](#1-installation-et-imports)
2. [Architecture — Tasks API](#2-architecture--tasks-api)
3. [mp.Image — la classe image universelle](#3-mpimage--la-classe-image-universelle)
4. [RunningMode — les 3 modes d'exécution](#4-runningmode--les-3-modes-dexécution)
5. [BaseOptions — modèle et accélérateur](#5-baseoptions--modèle-et-accélérateur)
6. [Vision — Hand Landmarker](#6-vision--hand-landmarker)
7. [Vision — Face Landmarker](#7-vision--face-landmarker)
8. [Vision — Pose Landmarker](#8-vision--pose-landmarker)
9. [Vision — Holistic Landmarker](#9-vision--holistic-landmarker)
10. [Vision — Face Detector](#10-vision--face-detector)
11. [Vision — Gesture Recognizer](#11-vision--gesture-recognizer)
12. [Vision — Object Detector](#12-vision--object-detector)
13. [Vision — Image Segmenter](#13-vision--image-segmenter)
14. [Vision — Image Classifier](#14-vision--image-classifier)
15. [Vision — Image Embedder](#15-vision--image-embedder)
16. [Audio — Audio Classifier](#16-audio--audio-classifier)
17. [Text — Text Classifier](#17-text--text-classifier)
18. [Text — Text Embedder](#18-text--text-embedder)
19. [Text — Language Detector](#19-text--language-detector)
20. [Drawing Utils — Affichage des landmarks](#20-drawing-utils--affichage-des-landmarks)
21. [Containers — Types de données](#21-containers--types-de-données)
22. [Patterns avancés](#22-patterns-avancés)
23. [Téléchargement des modèles](#23-téléchargement-des-modèles)
24. [Erreurs courantes](#24-erreurs-courantes)
25. [Référence rapide](#25-référence-rapide)

---

## 1. Installation et imports

```bash
pip install mediapipe                   # Version stable
pip install mediapipe --upgrade         # Mise à jour
```

```python
import mediapipe as mp
import cv2
import numpy as np

# Raccourcis pratiques
BaseOptions  = mp.tasks.BaseOptions
vision       = mp.tasks.vision
audio        = mp.tasks.audio
text         = mp.tasks.text
containers   = mp.tasks.components.containers

# Vision — tasks
HandLandmarker      = vision.HandLandmarker
HandLandmarkerOpts  = vision.HandLandmarkerOptions
FaceLandmarker      = vision.FaceLandmarker
FaceLandmarkerOpts  = vision.FaceLandmarkerOptions
PoseLandmarker      = vision.PoseLandmarker
PoseLandmarkerOpts  = vision.PoseLandmarkerOptions
GestureRecognizer   = vision.GestureRecognizer
GestureRecognizerOpts = vision.GestureRecognizerOptions
ObjectDetector      = vision.ObjectDetector
ObjectDetectorOpts  = vision.ObjectDetectorOptions
FaceDetector        = vision.FaceDetector
FaceDetectorOpts    = vision.FaceDetectorOptions
ImageSegmenter      = vision.ImageSegmenter
ImageSegmenterOpts  = vision.ImageSegmenterOptions
HolisticLandmarker  = vision.HolisticLandmarker
HolisticLandmarkerOpts = vision.HolisticLandmarkerOptions
RunningMode         = vision.RunningMode

print(mp.__version__)   # 0.10.x
```

---

## 2. Architecture — Tasks API

Tous les tasks MediaPipe suivent le **même pattern** :

```
BaseOptions(model_asset_path=...)
    ↓
XxxOptions(base_options=..., running_mode=..., ...)
    ↓
Xxx.create_from_options(options)
    ↓
detector.detect(mp_image)        # IMAGE mode
detector.detect_for_video(mp_image, timestamp_ms)  # VIDEO mode
detector.detect_async(mp_image, timestamp_ms)      # LIVE_STREAM mode
    ↓
XxxResult → landmarks / detections / classifications / ...
    ↓
detector.close()
```

### Structure des modules

```
mediapipe
├── Image                          # Classe image universelle
├── ImageFormat                    # Formats d'image (SRGB, GRAY8, ...)
└── tasks
    ├── BaseOptions                # Chemin du modèle + GPU/CPU
    ├── vision                     # Tout ce qui est visuel
    │   ├── RunningMode            # IMAGE / VIDEO / LIVE_STREAM
    │   ├── HandLandmarker
    │   ├── FaceLandmarker
    │   ├── PoseLandmarker
    │   ├── HolisticLandmarker
    │   ├── GestureRecognizer
    │   ├── FaceDetector
    │   ├── ObjectDetector
    │   ├── ImageSegmenter
    │   ├── ImageClassifier
    │   ├── ImageEmbedder
    │   ├── InteractiveSegmenter
    │   ├── drawing_utils          # Fonctions de dessin
    │   └── drawing_styles         # Styles prédéfinis
    ├── audio
    │   └── AudioClassifier
    ├── text
    │   ├── TextClassifier
    │   ├── TextEmbedder
    │   └── LanguageDetector
    └── components
        └── containers             # NormalizedLandmark, Detection, Category, ...
```

---

## 3. mp.Image — la classe image universelle

`mp.Image` est le format d'entrée attendu par **tous** les tasks MediaPipe.

### Créer une mp.Image

```python
import mediapipe as mp
import cv2

# Depuis un tableau NumPy (OpenCV BGR → RGB requis)
frame_bgr = cv2.imread("image.jpg")
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

# Depuis un fichier directement
mp_image = mp.Image.create_from_file("image.jpg")
```

### Propriétés

```python
mp_image.width          # int — largeur en pixels
mp_image.height         # int — hauteur en pixels
mp_image.channels       # int — nombre de canaux
mp_image.image_format   # mp.ImageFormat
mp_image.is_empty       # bool
mp_image.is_contiguous  # bool

# Récupérer le tableau NumPy
np_array = mp_image.numpy_view()   # shape: (H, W, C), dtype: uint8
```

### Formats d'image disponibles

| Constante | Description |
|---|---|
| `mp.ImageFormat.SRGB` | RGB 8 bits par canal (le plus courant) |
| `mp.ImageFormat.SRGBA` | RGBA 8 bits |
| `mp.ImageFormat.GRAY8` | Niveaux de gris 8 bits |
| `mp.ImageFormat.GRAY16` | Niveaux de gris 16 bits |
| `mp.ImageFormat.SRGB48` | RGB 16 bits |
| `mp.ImageFormat.VEC32F1` | Float 32 bits, 1 canal |
| `mp.ImageFormat.VEC32F4` | Float 32 bits, 4 canaux |

> ⚠️ OpenCV lit les images en **BGR**. Il faut toujours convertir en **RGB** avant de créer une `mp.Image`.

```python
# Pattern standard OpenCV → MediaPipe
def to_mp_image(cv2_bgr_frame):
    rgb = cv2.cvtColor(cv2_bgr_frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
```

---

## 4. RunningMode — les 3 modes d'exécution

```python
from mediapipe.tasks.vision import RunningMode
```

| Mode | Méthode à utiliser | Cas d'usage |
|---|---|---|
| `RunningMode.IMAGE` | `.detect(mp_image)` | Image statique, une seule fois |
| `RunningMode.VIDEO` | `.detect_for_video(mp_image, timestamp_ms)` | Vidéo enregistrée |
| `RunningMode.LIVE_STREAM` | `.detect_async(mp_image, timestamp_ms)` | Webcam en temps réel |

### IMAGE — Image statique

```python
options = HandLandmarkerOpts(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE,
)
with HandLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)
```

### VIDEO — Vidéo enregistrée

```python
options = HandLandmarkerOpts(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
)
cap = cv2.VideoCapture("video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)

with HandLandmarker.create_from_options(options) as landmarker:
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        timestamp_ms = int(frame_idx * (1000 / fps))
        mp_image = to_mp_image(frame)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        frame_idx += 1

cap.release()
```

### LIVE_STREAM — Webcam temps réel

```python
import threading

latest_result = None
result_lock = threading.Lock()

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    with result_lock:
        latest_result = result

options = HandLandmarkerOpts(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.LIVE_STREAM,
    result_callback=result_callback,
)

cap = cv2.VideoCapture(0)
start_time = None

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        mp_image = to_mp_image(frame)
        landmarker.detect_async(mp_image, timestamp_ms)
        
        with result_lock:
            result = latest_result
        
        # Afficher result...
        cv2.imshow("Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
```

> ⚠️ En mode `LIVE_STREAM`, le résultat arrive dans le **callback** de façon asynchrone — pas en retour de la méthode. Les timestamps doivent être **strictement croissants**.

---

## 5. BaseOptions — modèle et accélérateur

```python
from mediapipe.tasks import BaseOptions

# CPU (défaut)
base_opts = BaseOptions(model_asset_path="model.task")

# GPU
base_opts = BaseOptions(
    model_asset_path="model.task",
    delegate=BaseOptions.Delegate.GPU
)

# CPU explicite
base_opts = BaseOptions(
    model_asset_path="model.task",
    delegate=BaseOptions.Delegate.CPU
)

# Modèle en mémoire (bytes)
with open("model.task", "rb") as f:
    model_bytes = f.read()

base_opts = BaseOptions(model_asset_buffer=model_bytes)
```

| Paramètre | Type | Description |
|---|---|---|
| `model_asset_path` | `str` | Chemin vers le fichier `.task` |
| `model_asset_buffer` | `bytes` | Modèle chargé en mémoire |
| `delegate` | `Delegate.CPU` / `Delegate.GPU` | Accélérateur matériel |

---

## 6. Vision — Hand Landmarker

Détecte les **21 landmarks** de chaque main dans une image.

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### Options

```python
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    num_hands=2,                        # Nombre max de mains (défaut: 1)
    min_hand_detection_confidence=0.5,  # Confiance détection initiale
    min_hand_presence_confidence=0.5,   # Confiance présence main
    min_tracking_confidence=0.5,        # Confiance tracking (VIDEO/LIVE_STREAM)
    result_callback=None,               # Requis en LIVE_STREAM
)
```

### Utilisation complète

```python
import mediapipe as mp
import cv2

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
)

img = cv2.imread("hand.jpg")
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

with HandLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

# Accès aux résultats
for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
    handedness = result.handedness[hand_idx][0]
    print(f"Main {hand_idx}: {handedness.category_name} (score={handedness.score:.2f})")
    
    for lm_idx, lm in enumerate(hand_landmarks):
        print(f"  LM {lm_idx}: x={lm.x:.3f}, y={lm.y:.3f}, z={lm.z:.3f}")

# Landmarks 3D (en mètres, si disponibles)
for hand_world in result.hand_world_landmarks:
    for lm in hand_world:
        print(f"  3D: x={lm.x:.4f}m, y={lm.y:.4f}m, z={lm.z:.4f}m")
```

### Structure du résultat

```python
result: HandLandmarkerResult
├── hand_landmarks: List[List[NormalizedLandmark]]  # [main][landmark]
├── hand_world_landmarks: List[List[Landmark]]      # Coordonnées 3D métriques
└── handedness: List[List[Category]]                # "Left" ou "Right"
```

### Les 21 landmarks de la main

```
                 8   12  16  20
                 |   |   |   |
              7  |  11  15  19
              |  |   |   |   |
           6  | 10  14  18   |
           |  |  |   |   |   |
           5  9  13  17       4
            \ |   |   |     /
             \|   |   |    /
         3    \   |   |   /
         |     \  |   |  /
         2      4 |   | 3
         |       \|   |/
         1        2   2
                  |   |
                  1   1
                   \ /
                    0 (WRIST)
```

| Index | Nom | Description |
|---|---|---|
| 0 | `WRIST` | Poignet |
| 1 | `THUMB_CMC` | Base pouce |
| 2 | `THUMB_MCP` | 1ère phalange pouce |
| 3 | `THUMB_IP` | 2ème phalange pouce |
| 4 | `THUMB_TIP` | Bout du pouce |
| 5 | `INDEX_FINGER_MCP` | Base index |
| 6 | `INDEX_FINGER_PIP` | Milieu index |
| 7 | `INDEX_FINGER_DIP` | Avant-dernière phalange index |
| 8 | `INDEX_FINGER_TIP` | Bout de l'index |
| 9-12 | Majeur MCP→TIP | — |
| 13-16 | Annulaire MCP→TIP | — |
| 17-20 | Auriculaire MCP→TIP | — |

### Coordonnées des landmarks

```python
lm = result.hand_landmarks[0][8]  # Bout de l'index, main 0

lm.x           # float [0.0, 1.0] — position normalisée en largeur
lm.y           # float [0.0, 1.0] — position normalisée en hauteur
lm.z           # float — profondeur relative (négatif = plus proche caméra)
lm.visibility  # float [0.0, 1.0] — visible ou non (souvent None pour les mains)
lm.presence    # float [0.0, 1.0] — présence dans le champ

# Convertir en pixels
h, w = img.shape[:2]
px = int(lm.x * w)
py = int(lm.y * h)
```

### Connections disponibles

```python
HandLandmarksConnections = vision.HandLandmarksConnections
HandLandmarksConnections.HAND_CONNECTIONS               # Toutes
HandLandmarksConnections.HAND_PALM_CONNECTIONS          # Paume
HandLandmarksConnections.HAND_THUMB_CONNECTIONS         # Pouce
HandLandmarksConnections.HAND_INDEX_FINGER_CONNECTIONS  # Index
HandLandmarksConnections.HAND_MIDDLE_FINGER_CONNECTIONS # Majeur
HandLandmarksConnections.HAND_RING_FINGER_CONNECTIONS   # Annulaire
HandLandmarksConnections.HAND_PINKY_FINGER_CONNECTIONS  # Auriculaire
```

### Exemple — Détecter doigts levés

```python
def fingers_up(hand_landmarks):
    """Retourne une liste [pouce, index, majeur, annulaire, auriculaire]."""
    tips   = [4, 8, 12, 16, 20]
    bases  = [2, 6, 10, 14, 18]
    fingers = []
    
    # Pouce (compare X)
    fingers.append(hand_landmarks[4].x < hand_landmarks[3].x)
    
    # Autres doigts (compare Y)
    for tip, base in zip(tips[1:], bases[1:]):
        fingers.append(hand_landmarks[tip].y < hand_landmarks[base].y)
    
    return fingers

for hand_landmarks in result.hand_landmarks:
    up = fingers_up(hand_landmarks)
    print(f"Doigts levés: {sum(up)}/5")
    print(f"  Pouce:{up[0]} Index:{up[1]} Majeur:{up[2]} Annulaire:{up[3]} Auriculaire:{up[4]}")
```

---

## 7. Vision — Face Landmarker

Détecte **478 landmarks** du visage, avec iris et blendshapes optionnels.

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### Options

```python
options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    num_faces=1,                             # Nombre max de visages
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=True,            # 52 blendshapes (expressions)
    output_facial_transformation_matrixes=True,  # Matrices 4x4 de rotation/translation
    result_callback=None,
)
```

### Structure du résultat

```python
result: FaceLandmarkerResult
├── face_landmarks: List[List[NormalizedLandmark]]          # [visage][478 points]
├── face_blendshapes: List[List[Category]]                  # 52 expressions (si activé)
└── facial_transformation_matrixes: List[np.ndarray]       # Matrices 4x4 (si activé)
```

### Utilisation

```python
with FaceLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

for face_idx, face_landmarks in enumerate(result.face_landmarks):
    print(f"Visage {face_idx}: {len(face_landmarks)} landmarks")
    
    # Points clés
    nose_tip  = face_landmarks[4]
    left_eye  = face_landmarks[468]  # Centre iris gauche
    right_eye = face_landmarks[473]  # Centre iris droit
    
    h, w = img.shape[:2]
    cx = int(nose_tip.x * w)
    cy = int(nose_tip.y * h)
    cv2.circle(img, (cx, cy), 3, (0, 255, 0), -1)
```

### Blendshapes — 52 expressions faciales

```python
if result.face_blendshapes:
    blendshapes = result.face_blendshapes[0]  # Premier visage
    
    for bs in blendshapes:
        print(f"{bs.category_name}: {bs.score:.3f}")
```

**Blendshapes disponibles (sélection) :**

| Nom | Description |
|---|---|
| `_neutral` | Neutre |
| `eyeBlinkLeft` / `eyeBlinkRight` | Clignement |
| `eyeLookDownLeft` / `eyeLookUpLeft` | Direction du regard |
| `eyeSquintLeft` / `eyeWideLeft` | Plissement/élargissement |
| `jawOpen` | Ouverture de la mâchoire |
| `mouthSmileLeft` / `mouthSmileRight` | Sourire |
| `mouthFrownLeft` | Froncement |
| `browDownLeft` / `browInnerUp` | Sourcils |
| `cheekPuff` | Joues gonflées |
| `noseSneerLeft` | Reniflement |

### Connexions du visage

```python
FaceLandmarksConnections = vision.FaceLandmarksConnections
FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION      # Maillage complet
FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS         # Contours
FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL        # Ovale du visage
FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE         # Œil gauche
FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE        # Œil droit
FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW     # Sourcil gauche
FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW    # Sourcil droit
FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS        # Iris gauche
FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS       # Iris droit
FaceLandmarksConnections.FACE_LANDMARKS_LIPS             # Lèvres
FaceLandmarksConnections.FACE_LANDMARKS_NOSE             # Nez
```

### Matrice de transformation (tête pose)

```python
if result.facial_transformation_matrixes:
    matrix = result.facial_transformation_matrixes[0]  # np.ndarray (4, 4)
    
    # Décomposer rotation + translation
    rotation    = matrix[:3, :3]   # Matrice 3x3
    translation = matrix[:3, 3]    # Vecteur 3D
    
    # Vecteur d'Euler (approximation)
    import numpy as np
    sy = np.sqrt(rotation[0,0]**2 + rotation[1,0]**2)
    pitch = np.arctan2(-rotation[2,0], sy)
    yaw   = np.arctan2(rotation[1,0], rotation[0,0])
    roll  = np.arctan2(rotation[2,1], rotation[2,2])
    
    print(f"Pitch:{np.degrees(pitch):.1f}° Yaw:{np.degrees(yaw):.1f}° Roll:{np.degrees(roll):.1f}°")
```

---

## 8. Vision — Pose Landmarker

Détecte **33 landmarks** du corps humain.

### Téléchargement du modèle

```bash
# Lite
wget https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
# Full (recommandé)
wget https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
# Heavy (le plus précis)
wget https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
```

### Options

```python
options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pose_landmarker_full.task"),
    running_mode=RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_segmentation_masks=False,   # Masque de segmentation silhouette
    result_callback=None,
)
```

### Structure du résultat

```python
result: PoseLandmarkerResult
├── pose_landmarks: List[List[NormalizedLandmark]]     # [personne][33 points]
├── pose_world_landmarks: List[List[Landmark]]         # Coordonnées 3D métriques
└── segmentation_masks: List[mp.Image]                 # Masques (si activé)
```

### Les 33 landmarks du corps

| Index | Nom | Partie du corps |
|---|---|---|
| 0 | `NOSE` | Nez |
| 1 | `LEFT_EYE_INNER` | Coin intérieur œil gauche |
| 2 | `LEFT_EYE` | Centre œil gauche |
| 3 | `LEFT_EYE_OUTER` | Coin extérieur œil gauche |
| 4–6 | `RIGHT_EYE_INNER/EYE/EYE_OUTER` | Œil droit |
| 7 | `LEFT_EAR` | Oreille gauche |
| 8 | `RIGHT_EAR` | Oreille droite |
| 9 | `MOUTH_LEFT` | Coin gauche bouche |
| 10 | `MOUTH_RIGHT` | Coin droit bouche |
| 11 | `LEFT_SHOULDER` | Épaule gauche |
| 12 | `RIGHT_SHOULDER` | Épaule droite |
| 13 | `LEFT_ELBOW` | Coude gauche |
| 14 | `RIGHT_ELBOW` | Coude droit |
| 15 | `LEFT_WRIST` | Poignet gauche |
| 16 | `RIGHT_WRIST` | Poignet droit |
| 17 | `LEFT_PINKY` | Auriculaire gauche |
| 18 | `RIGHT_PINKY` | Auriculaire droit |
| 19 | `LEFT_INDEX` | Index gauche |
| 20 | `RIGHT_INDEX` | Index droit |
| 21 | `LEFT_THUMB` | Pouce gauche |
| 22 | `RIGHT_THUMB` | Pouce droit |
| 23 | `LEFT_HIP` | Hanche gauche |
| 24 | `RIGHT_HIP` | Hanche droite |
| 25 | `LEFT_KNEE` | Genou gauche |
| 26 | `RIGHT_KNEE` | Genou droit |
| 27 | `LEFT_ANKLE` | Cheville gauche |
| 28 | `RIGHT_ANKLE` | Cheville droite |
| 29 | `LEFT_HEEL` | Talon gauche |
| 30 | `RIGHT_HEEL` | Talon droit |
| 31 | `LEFT_FOOT_INDEX` | Pied gauche |
| 32 | `RIGHT_FOOT_INDEX` | Pied droit |

```python
# Accès par enum
PoseLandmark = vision.PoseLandmark

for pose in result.pose_landmarks:
    left_shoulder  = pose[PoseLandmark.LEFT_SHOULDER]
    right_shoulder = pose[PoseLandmark.RIGHT_SHOULDER]
    left_hip       = pose[PoseLandmark.LEFT_HIP]
    right_hip      = pose[PoseLandmark.RIGHT_HIP]
    
    print(f"Épaule gauche: x={left_shoulder.x:.3f}, y={left_shoulder.y:.3f}")
    print(f"Visibilité: {left_shoulder.visibility:.2f}")
```

### Exemple — Calcul d'angle articulaire

```python
import numpy as np

def calculate_angle(a, b, c):
    """Angle en degrés au point b, entre les segments a-b et b-c."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    
    ba = a - b
    bc = c - b
    
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))

# Angle du coude gauche
for pose in result.pose_landmarks:
    angle = calculate_angle(
        pose[PoseLandmark.LEFT_SHOULDER],
        pose[PoseLandmark.LEFT_ELBOW],
        pose[PoseLandmark.LEFT_WRIST]
    )
    print(f"Angle coude gauche: {angle:.1f}°")
```

### Masque de segmentation

```python
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pose_landmarker_full.task"),
    output_segmentation_masks=True,
)

with PoseLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

if result.segmentation_masks:
    mask = result.segmentation_masks[0].numpy_view()  # float32 [0, 1]
    mask_uint8 = (mask * 255).astype(np.uint8)
    _, binary_mask = cv2.threshold(mask_uint8, 128, 255, cv2.THRESH_BINARY)
    
    # Fond flou + corps net
    blurred_bg = cv2.GaussianBlur(img, (55, 55), 0)
    result_img = np.where(binary_mask[:,:,None] > 0, img, blurred_bg)
```

---

## 9. Vision — Holistic Landmarker

Détecte simultanément **pose + mains + visage** en un seul pass.

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task
```

### Options

```python
options = vision.HolisticLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="holistic_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    min_face_detection_confidence=0.5,
    min_face_suppression_threshold=0.3,
    min_face_landmarks_confidence=0.5,
    min_pose_detection_confidence=0.5,
    min_pose_suppression_threshold=0.3,
    min_pose_landmarks_confidence=0.5,
    min_hand_landmarks_confidence=0.5,
    output_face_blendshapes=False,
    output_segmentation_mask=False,
    result_callback=None,
)
```

### Structure du résultat

```python
result: HolisticLandmarkerResult
├── face_landmarks: List[NormalizedLandmark]          # 478 points visage
├── pose_landmarks: List[NormalizedLandmark]          # 33 points corps
├── pose_world_landmarks: List[Landmark]              # Coordonnées 3D métriques
├── left_hand_landmarks: List[NormalizedLandmark]     # 21 points main gauche
├── left_hand_world_landmarks: List[Landmark]
├── right_hand_landmarks: List[NormalizedLandmark]    # 21 points main droite
├── right_hand_world_landmarks: List[Landmark]
├── face_blendshapes: List[Category]                  # si activé
└── segmentation_mask: mp.Image                       # si activé
```

---

## 10. Vision — Face Detector

Détecte les visages et leurs **keypoints** (yeux, nez, bouche, oreilles).

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.task
```

### Options

```python
options = vision.FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path="blaze_face_short_range.task"),
    running_mode=RunningMode.IMAGE,
    min_detection_confidence=0.5,      # Score minimum pour valider
    min_suppression_threshold=0.3,     # Seuil NMS (Non-Maximum Suppression)
    result_callback=None,
)
```

### Résultat et accès aux données

```python
with FaceDetector.create_from_options(options) as detector:
    result = detector.detect(mp_image)

# result.detections : List[Detection]
for detection in result.detections:
    # Bounding box
    bbox = detection.bounding_box
    x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    # Score de confiance
    score = detection.categories[0].score
    label = detection.categories[0].category_name
    cv2.putText(img, f"{label} {score:.2f}", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    
    # Keypoints (6 points clés)
    for kp in detection.keypoints:
        px = int(kp.x * img_w)
        py = int(kp.y * img_h)
        cv2.circle(img, (px, py), 4, (255, 0, 0), -1)
```

**Les 6 keypoints du FaceDetector :**

| Index | Nom |
|---|---|
| 0 | Œil gauche |
| 1 | Œil droit |
| 2 | Bout du nez |
| 3 | Bouche |
| 4 | Tragus oreille gauche |
| 5 | Tragus oreille droite |

---

## 11. Vision — Gesture Recognizer

Reconnaît les gestes de la main parmi 7 catégories standard + gestures custom.

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
```

### Options

```python
options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=None,
)
```

### Résultat

```python
result: GestureRecognizerResult
├── gestures: List[List[Category]]          # [main][catégories classées]
├── hand_landmarks: List[List[NormalizedLandmark]]
├── hand_world_landmarks: List[List[Landmark]]
└── handedness: List[List[Category]]
```

### Utilisation

```python
with GestureRecognizer.create_from_options(options) as recognizer:
    result = recognizer.recognize(mp_image)

for hand_idx, gesture_list in enumerate(result.gestures):
    top_gesture = gesture_list[0]
    hand_side   = result.handedness[hand_idx][0].category_name
    
    print(f"Main {hand_side}: {top_gesture.category_name} ({top_gesture.score:.2f})")
```

**Gestes reconnus :**

| Catégorie | Description |
|---|---|
| `None` | Aucun geste reconnu |
| `Closed_Fist` | Poing fermé ✊ |
| `Open_Palm` | Paume ouverte 🖐 |
| `Pointing_Up` | Index pointé ☝️ |
| `Thumb_Down` | Pouce vers le bas 👎 |
| `Thumb_Up` | Pouce vers le haut 👍 |
| `Victory` | Signe de victoire ✌️ |
| `ILoveYou` | Signe "I love you" 🤟 |

---

## 12. Vision — Object Detector

Détecte des objets dans une image avec leurs **bounding boxes** et catégories.

### Téléchargement du modèle

```bash
# EfficientDet-Lite0 (rapide)
wget https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite
# EfficientDet-Lite2 (plus précis)
wget https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite
```

### Options

```python
options = vision.ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path="efficientdet_lite0.tflite"),
    running_mode=RunningMode.IMAGE,
    max_results=5,                          # Nombre max de détections
    score_threshold=0.3,                    # Score minimum (float)
    category_allowlist=["person", "car"],   # Filtrer certaines catégories
    category_denylist=["background"],       # Exclure certaines catégories
    display_names_locale="en",             # Langue des labels
    result_callback=None,
)
```

### Résultat

```python
result: ObjectDetectorResult
└── detections: List[Detection]
    ├── bounding_box: BoundingBox
    │   ├── origin_x, origin_y  # Coin haut-gauche en pixels
    │   ├── width, height        # Dimensions en pixels
    └── categories: List[Category]
        ├── score              # float [0, 1]
        ├── category_name      # str (ex: "person")
        ├── display_name       # str (localisé)
        └── index              # int
```

### Utilisation complète

```python
with ObjectDetector.create_from_options(options) as detector:
    result = detector.detect(mp_image)

for detection in result.detections:
    bbox = detection.bounding_box
    cat  = detection.categories[0]
    
    x1 = bbox.origin_x
    y1 = bbox.origin_y
    x2 = bbox.origin_x + bbox.width
    y2 = bbox.origin_y + bbox.height
    
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"{cat.category_name} {cat.score:.0%}",
                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
```

---

## 13. Vision — Image Segmenter

Segmente l'image en **catégories sémantiques** (personne, fond, ciel, etc.).

### Téléchargement du modèle

```bash
# DeepLab v3 (segmentation générale)
wget https://storage.googleapis.com/mediapipe-models/image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite
# SelfieSegmenter (personne vs fond)
wget https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite
# SelfieMultiClass (7 classes)
wget https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite
```

### Options

```python
options = vision.ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path="selfie_segmenter.tflite"),
    running_mode=RunningMode.IMAGE,
    output_category_mask=True,      # Masque catégorie (uint8)
    output_confidence_masks=True,   # Masques confiance par classe (float32)
    result_callback=None,
)
```

### Résultat et utilisation

```python
with ImageSegmenter.create_from_options(options) as segmenter:
    result = segmenter.segment(mp_image)

# Masque catégorie (un entier par pixel = index de classe)
if result.category_mask:
    category_mask = result.category_mask.numpy_view()  # uint8 (H, W)
    # 0 = fond, 1 = personne (pour selfie_segmenter)

# Masques de confiance (un masque float32 par classe)
if result.confidence_masks:
    person_mask = result.confidence_masks[1].numpy_view()  # float32 (H, W)
    
    # Application sur l'image
    fg_mask = (person_mask > 0.5).astype(np.uint8) * 255
    bg = np.zeros_like(img)
    fg = cv2.bitwise_and(img, img, mask=fg_mask)
    background_removed = fg
```

### Classes SelfieMultiClass (7 classes)

| Index | Classe |
|---|---|
| 0 | Background |
| 1 | Hair |
| 2 | Body skin |
| 3 | Face skin |
| 4 | Clothes |
| 5 | Accessories |
| 6 | Other |

### Labels du modèle

```python
with ImageSegmenter.create_from_options(options) as segmenter:
    print(segmenter.labels)  # Liste des labels disponibles
```

---

## 14. Vision — Image Classifier

Classifie le contenu d'une image selon des catégories prédéfinies.

### Téléchargement du modèle

```bash
# EfficientNet-Lite0 (ImageNet 1000 classes)
wget https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/float32/2/efficientnet_lite0.tflite
```

### Options

```python
options = vision.ImageClassifierOptions(
    base_options=BaseOptions(model_asset_path="efficientnet_lite0.tflite"),
    running_mode=RunningMode.IMAGE,
    max_results=5,
    score_threshold=0.0,
    category_allowlist=[],
    category_denylist=[],
    display_names_locale="en",
    result_callback=None,
)
```

### Résultat

```python
result: ImageClassifierResult
└── classifications: List[Classifications]
    └── categories: List[Category]
        ├── category_name  # Ex: "tabby cat"
        ├── display_name   # Ex: "Tabby"
        ├── score          # float [0, 1]
        └── index          # int

with vision.ImageClassifier.create_from_options(options) as classifier:
    result = classifier.classify(mp_image)

for cls in result.classifications[0].categories:
    print(f"{cls.category_name}: {cls.score:.3f}")
```

---

## 15. Vision — Image Embedder

Génère un **vecteur d'embedding** à partir d'une image pour la similarité.

### Options

```python
options = vision.ImageEmbedderOptions(
    base_options=BaseOptions(model_asset_path="mobilenet_v3_small.tflite"),
    running_mode=RunningMode.IMAGE,
    l2_normalize=True,     # Normaliser le vecteur (recommandé pour cosine)
    quantize=False,        # Quantifier en uint8 (plus compact, moins précis)
    result_callback=None,
)
```

### Calcul de similarité cosinus

```python
from mediapipe.tasks.vision import ImageEmbedder

with ImageEmbedder.create_from_options(options) as embedder:
    result1 = embedder.embed(mp_image1)
    result2 = embedder.embed(mp_image2)

similarity = ImageEmbedder.cosine_similarity(
    result1.embeddings[0],
    result2.embeddings[0]
)
print(f"Similarité: {similarity:.4f}")  # [-1, 1], 1 = identique
```

---

## 16. Audio — Audio Classifier

Classifie des sons selon des catégories (YAMNet : 521 classes).

### Téléchargement du modèle

```bash
wget https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite
```

### Options

```python
AudioClassifier = mp.tasks.audio.AudioClassifier
AudioClassifierOptions = mp.tasks.audio.AudioClassifierOptions
AudioRunningMode = mp.tasks.audio.RunningMode

options = AudioClassifierOptions(
    base_options=BaseOptions(model_asset_path="yamnet.tflite"),
    running_mode=AudioRunningMode.AUDIO_CLIPS,   # ou AUDIO_STREAM
    max_results=5,
    score_threshold=0.0,
    result_callback=None,                        # Requis pour AUDIO_STREAM
)
```

### Utilisation avec un fichier audio

```python
import soundfile as sf
import numpy as np

audio_data, sample_rate = sf.read("audio.wav", dtype="float32")

# Créer l'AudioData MediaPipe
AudioData = mp.tasks.components.containers.AudioData
AudioDataFormat = mp.tasks.components.containers.AudioDataFormat

audio_format = AudioDataFormat(num_channels=1, sample_rate=sample_rate)
mp_audio = AudioData.create_from_array(audio_data, audio_format)

with AudioClassifier.create_from_options(options) as classifier:
    result = classifier.classify(mp_audio)

for classification in result.classifications:
    for cat in classification.categories[:3]:
        print(f"{cat.category_name}: {cat.score:.3f}")
```

---

## 17. Text — Text Classifier

Classifie du texte (ex: analyse de sentiment).

### Téléchargement du modèle

```bash
# BERT pour analyse de sentiment (positif/négatif)
wget https://storage.googleapis.com/mediapipe-models/text_classifier/bert_classifier/float32/1/bert_classifier.tflite
```

### Options et utilisation

```python
TextClassifier = mp.tasks.text.TextClassifier
TextClassifierOptions = mp.tasks.text.TextClassifierOptions

options = TextClassifierOptions(
    base_options=BaseOptions(model_asset_path="bert_classifier.tflite"),
    max_results=5,
    score_threshold=0.0,
)

with TextClassifier.create_from_options(options) as classifier:
    result = classifier.classify("I love this product! It's amazing.")

for cls in result.classifications[0].categories:
    print(f"{cls.category_name}: {cls.score:.3f}")
# positive: 0.998
# negative: 0.002
```

---

## 18. Text — Text Embedder

Génère un **embedding textuel** pour la similarité sémantique.

### Utilisation

```python
TextEmbedder = mp.tasks.text.TextEmbedder
TextEmbedderOptions = mp.tasks.text.TextEmbedderOptions

options = TextEmbedderOptions(
    base_options=BaseOptions(model_asset_path="universal_sentence_encoder.tflite"),
    l2_normalize=True,
    quantize=False,
)

with TextEmbedder.create_from_options(options) as embedder:
    result1 = embedder.embed("I love machine learning")
    result2 = embedder.embed("Deep learning is great")
    result3 = embedder.embed("The weather is nice today")

sim_12 = TextEmbedder.cosine_similarity(result1.embeddings[0], result2.embeddings[0])
sim_13 = TextEmbedder.cosine_similarity(result1.embeddings[0], result3.embeddings[0])

print(f"ML/DL similarity: {sim_12:.3f}")   # ~0.85
print(f"ML/météo similarity: {sim_13:.3f}") # ~0.1
```

---

## 19. Text — Language Detector

Détecte la **langue** d'un texte parmi 110 langues.

### Utilisation

```python
LanguageDetector = mp.tasks.text.LanguageDetector
LanguageDetectorOptions = mp.tasks.text.LanguageDetectorOptions

options = LanguageDetectorOptions(
    base_options=BaseOptions(model_asset_path="language_detector.tflite"),
    max_results=3,
    score_threshold=0.0,
)

with LanguageDetector.create_from_options(options) as detector:
    result = detector.detect("Bonjour, comment ça va ?")

for lang in result.detections:
    print(f"{lang.language_code}: {lang.probability:.3f}")
# fr: 0.9982
# pt: 0.0010
```

---

## 20. Drawing Utils — Affichage des landmarks

### Dessiner des landmarks

```python
drawing_utils  = vision.drawing_utils
drawing_styles = vision.drawing_styles
```

### DrawingSpec — Style de dessin

```python
DrawingSpec = vision.drawing_utils.DrawingSpec

# Paramètres
spec = DrawingSpec(
    color=(0, 255, 0),   # Couleur BGR
    thickness=2,          # Épaisseur des lignes
    circle_radius=2,      # Rayon des cercles (landmarks)
)

# Couleurs prédéfinies
drawing_utils.BLACK_COLOR  # (0, 0, 0)
drawing_utils.WHITE_COLOR  # (255, 255, 255)
drawing_utils.RED_COLOR    # (0, 0, 255)
drawing_utils.GREEN_COLOR  # (0, 128, 0)
drawing_utils.BLUE_COLOR   # (255, 0, 0)
```

### draw_landmarks — Dessiner les connexions

```python
def draw_landmarks(
    image,                              # np.ndarray BGR
    landmark_list,                      # List[NormalizedLandmark]
    connections=None,                   # Set[Connection] ou None
    landmark_drawing_spec=DrawingSpec(),
    connection_drawing_spec=DrawingSpec(),
): ...
```

**Exemple complet avec les mains :**

```python
annotated = img.copy()

for hand_landmarks in result.hand_landmarks:
    drawing_utils.draw_landmarks(
        image=annotated,
        landmark_list=hand_landmarks,
        connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
        landmark_drawing_spec=DrawingSpec(color=(0,255,0), circle_radius=4),
        connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
    )

cv2.imshow("Result", annotated)
```

**Exemple avec le visage :**

```python
for face_landmarks in result.face_landmarks:
    # Maillage complet
    drawing_utils.draw_landmarks(
        image=annotated,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style(),
    )
    # Contours
    drawing_utils.draw_landmarks(
        image=annotated,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style(),
    )
    # Iris
    drawing_utils.draw_landmarks(
        image=annotated,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
        landmark_drawing_spec=None,
        connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style(),
    )
```

**Exemple avec la pose :**

```python
for pose_landmarks in result.pose_landmarks:
    drawing_utils.draw_landmarks(
        image=annotated,
        landmark_list=pose_landmarks,
        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
    )
```

### Styles prédéfinis

```python
drawing_styles.get_default_hand_landmarks_style()        # Dict[int, DrawingSpec]
drawing_styles.get_default_hand_connections_style()      # Dict[Connection, DrawingSpec]
drawing_styles.get_default_pose_landmarks_style()        # Dict[int, DrawingSpec]
drawing_styles.get_default_face_mesh_tesselation_style() # DrawingSpec
drawing_styles.get_default_face_mesh_contours_style()    # Dict[Connection, DrawingSpec]
drawing_styles.get_default_face_mesh_iris_connections_style()  # DrawingSpec
```

### draw_detection — Dessiner une détection

```python
drawing_utils.draw_detection(image=annotated, detection=detection)
```

### plot_landmarks — Visualisation 3D (matplotlib)

```python
drawing_utils.plot_landmarks(
    landmark_list=result.pose_world_landmarks[0],
    connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
    landmark_drawing_spec=DrawingSpec(),
    connection_drawing_spec=DrawingSpec(),
    elevation=10,
    azimuth=10,
)
```

---

## 21. Containers — Types de données

### NormalizedLandmark

Landmark avec coordonnées **normalisées** [0.0, 1.0].

```python
from mediapipe.tasks.components.containers import NormalizedLandmark

lm: NormalizedLandmark
lm.x           # float [0.0, 1.0] — position relative en largeur
lm.y           # float [0.0, 1.0] — position relative en hauteur
lm.z           # float — profondeur relative
lm.visibility  # float [0.0, 1.0] ou None
lm.presence    # float [0.0, 1.0] ou None
lm.name        # str ou None
```

### Landmark

Landmark avec coordonnées **absolues métriques** (mètres).

```python
from mediapipe.tasks.components.containers import Landmark

lm: Landmark
lm.x    # float — position en mètres
lm.y    # float — position en mètres
lm.z    # float — profondeur en mètres
lm.visibility
lm.presence
lm.name
```

### Category

Résultat d'une classification.

```python
from mediapipe.tasks.components.containers import Category

cat: Category
cat.score          # float [0.0, 1.0]
cat.index          # int — index de la catégorie
cat.category_name  # str — ex: "person", "Thumb_Up"
cat.display_name   # str — nom localisé
```

### Detection

```python
from mediapipe.tasks.components.containers import Detection, BoundingBox

det: Detection
det.bounding_box  # BoundingBox
det.categories    # List[Category]
det.keypoints     # List[NormalizedKeypoint] (points clés optionnels)

bbox: BoundingBox
bbox.origin_x   # int — coin gauche en pixels
bbox.origin_y   # int — coin haut en pixels
bbox.width      # int
bbox.height     # int
```

### Embedding

```python
from mediapipe.tasks.components.containers import Embedding, EmbeddingResult

emb: Embedding
emb.embedding           # np.ndarray — vecteur float32
emb.head_index          # int
emb.head_name           # str

result: EmbeddingResult
result.embeddings       # List[Embedding]
result.timestamp_ms     # int
```

### Classifications

```python
from mediapipe.tasks.components.containers import Classifications, ClassificationResult

cls: Classifications
cls.categories          # List[Category]
cls.head_index          # int
cls.head_name           # str

result: ClassificationResult
result.classifications  # List[Classifications]
result.timestamp_ms     # int
```

### Rect / NormalizedRect

```python
from mediapipe.tasks.components.containers import Rect, NormalizedRect

rect: Rect
rect.left, rect.top, rect.right, rect.bottom   # int (pixels)

nr: NormalizedRect
nr.x_center, nr.y_center   # float [0, 1]
nr.width, nr.height         # float [0, 1]
nr.rotation                 # float (radians)
```

---

## 22. Patterns avancés

### Context manager (`with`) vs manuel

```python
# Recommandé — fermeture automatique
with HandLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

# Manuel — nécessite .close()
landmarker = HandLandmarker.create_from_options(options)
result = landmarker.detect(mp_image)
landmarker.close()
```

### Création rapide depuis le chemin du modèle

```python
# Sans spécifier les options (valeurs par défaut)
landmarker = HandLandmarker.create_from_model_path("hand_landmarker.task")
result = landmarker.detect(mp_image)
landmarker.close()
```

### Pipeline multi-tâches

```python
class BodyAnalyzer:
    def __init__(self):
        base = BaseOptions(model_asset_path="holistic_landmarker.task")
        opts = HolisticLandmarkerOptions(
            base_options=base,
            running_mode=RunningMode.VIDEO,
        )
        self.landmarker = HolisticLandmarker.create_from_options(opts)
        self.timestamp = 0
    
    def process(self, frame):
        mp_image = to_mp_image(frame)
        result = self.landmarker.detect_for_video(mp_image, self.timestamp)
        self.timestamp += 33  # ~30fps
        return result
    
    def close(self):
        self.landmarker.close()

# Utilisation
analyzer = BodyAnalyzer()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    result = analyzer.process(frame)
    # ...

cap.release()
analyzer.close()
```

### Normalised → pixels

```python
def lm_to_pixel(landmark, image):
    h, w = image.shape[:2]
    return int(landmark.x * w), int(landmark.y * h)

# Exemple
for hand_lms in result.hand_landmarks:
    for lm in hand_lms:
        px, py = lm_to_pixel(lm, frame)
        cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
```

### Filtrer par visibilité

```python
VISIBILITY_THRESHOLD = 0.5

for pose in result.pose_landmarks:
    visible = [lm for lm in pose if (lm.visibility or 0) > VISIBILITY_THRESHOLD]
    print(f"{len(visible)}/33 landmarks visibles")
```

### Calcul de distance entre landmarks

```python
import math

def distance_normalized(lm1, lm2, img_w, img_h):
    """Distance euclidienne en pixels entre deux landmarks normalisés."""
    dx = (lm1.x - lm2.x) * img_w
    dy = (lm1.y - lm2.y) * img_h
    return math.sqrt(dx**2 + dy**2)

def distance_3d_world(lm1, lm2):
    """Distance 3D en mètres entre deux world landmarks."""
    return math.sqrt(
        (lm1.x - lm2.x)**2 +
        (lm1.y - lm2.y)**2 +
        (lm1.z - lm2.z)**2
    )
```

### Webcam complète avec Hand Landmarker

```python
import mediapipe as mp
import cv2
import threading

BaseOptions    = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandOpts       = mp.tasks.vision.HandLandmarkerOptions
RunningMode    = mp.tasks.vision.RunningMode
drawing_utils  = mp.tasks.vision.drawing_utils
drawing_styles = mp.tasks.vision.drawing_styles
HandConnections = mp.tasks.vision.HandLandmarksConnections

latest_result = None
lock = threading.Lock()

def callback(result, output_image, timestamp_ms):
    global latest_result
    with lock:
        latest_result = result

options = HandOpts(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=callback,
)

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        ts = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        landmarker.detect_async(mp_img, ts)
        
        with lock:
            result = latest_result
        
        annotated = frame.copy()
        if result:
            for hand_lms in result.hand_landmarks:
                drawing_utils.draw_landmarks(
                    image=annotated,
                    landmark_list=hand_lms,
                    connections=HandConnections.HAND_CONNECTIONS,
                    landmark_drawing_spec=drawing_utils.DrawingSpec(
                        color=(0, 255, 0), circle_radius=4),
                    connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
                )
        
        cv2.imshow("Hand Tracking", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
```

---

## 23. Téléchargement des modèles

Tous les modèles MediaPipe sont hébergés sur Google Storage.

### Commandes wget

```bash
# Hand Landmarker
wget -q https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

# Face Landmarker
wget -q https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# Pose Landmarker (Lite / Full / Heavy)
wget -q https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
wget -q https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
wget -q https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

# Holistic Landmarker
wget -q https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task

# Gesture Recognizer
wget -q https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task

# Face Detector (BlazeFace)
wget -q https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.task

# Object Detector
wget -q https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite
wget -q https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite

# Image Segmenter
wget -q https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite
wget -q https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite

# Image Classifier
wget -q https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/float32/2/efficientnet_lite0.tflite

# Audio Classifier (YAMNet)
wget -q https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite

# Text Classifier
wget -q https://storage.googleapis.com/mediapipe-models/text_classifier/bert_classifier/float32/1/bert_classifier.tflite

# Language Detector
wget -q https://storage.googleapis.com/mediapipe-models/language_detector/language_detector/float32/1/language_detector.tflite
```

### Download en Python

```python
import urllib.request
import os

def download_model(url, filename):
    if not os.path.exists(filename):
        print(f"Téléchargement de {filename}...")
        urllib.request.urlretrieve(url, filename)
        print("✓ Téléchargé")
    else:
        print(f"✓ {filename} déjà présent")

download_model(
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "hand_landmarker.task"
)
```

---

## 24. Erreurs courantes

| Erreur | Cause | Solution |
|---|---|---|
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | API legacy (< 0.10) absente | Utiliser `mp.tasks.vision` (Tasks API) |
| `ValueError: timestamp must be monotonically increasing` | Timestamps non croissants en LIVE_STREAM/VIDEO | Utiliser `cap.get(cv2.CAP_PROP_POS_MSEC)` |
| Image noire ou erreur shape | Oubli de conversion BGR→RGB | `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` |
| `result_callback is required` | LIVE_STREAM sans callback | Toujours fournir `result_callback=ma_fonction` |
| Résultat toujours `None` | Callback non synchronisé | Utiliser `threading.Lock()` pour accéder à la variable globale |
| `FileNotFoundError` pour le modèle | Mauvais chemin `.task` | Vérifier que le fichier est téléchargé au bon endroit |
| `RuntimeError: MediaPipe is not initialized` | Task déjà fermé | Utiliser `with` statement ou vérifier `.close()` |
| Landmarks en dehors des bornes | Coordonnées normalisées utilisées comme pixels | Multiplier par `width`/`height` |
| Mauvaise main (gauche/droite) | MediaPipe renvoie la main **miroir** | En cas de flip de la webcam, inverser left/right |
| Faible précision en temps réel | Mode IMAGE utilisé à la place de LIVE_STREAM | Utiliser le bon `RunningMode` pour le tracking |

---

## 25. Référence rapide

### Comparaison des tasks vision

| Task | Modèle | Landmarks | Temps réel | Cas d'usage |
|---|---|---|---|---|
| `HandLandmarker` | `hand_landmarker.task` | 21 / main | ✅ | Gestes, contrôle, ASL |
| `FaceLandmarker` | `face_landmarker.task` | 478 | ✅ | Expressions, iris, AR |
| `PoseLandmarker` | `pose_landmarker_*.task` | 33 | ✅ | Sport, fitness, danse |
| `HolisticLandmarker` | `holistic_landmarker.task` | 33+478+42 | ✅ | Analyse corpo complète |
| `FaceDetector` | `blaze_face_*.task` | 6 keypoints | ✅ | Détection rapide visage |
| `GestureRecognizer` | `gesture_recognizer.task` | 21 + geste | ✅ | 8 gestes prédéfinis |
| `ObjectDetector` | `efficientdet_lite*.tflite` | BBox | ✅ | 80+ objets COCO |
| `ImageSegmenter` | `selfie_segmenter.tflite` | Masque | ✅ | Fond virtuel, AR |
| `ImageClassifier` | `efficientnet_lite0.tflite` | Catégorie | ✅ | 1000 classes ImageNet |
| `ImageEmbedder` | — | Vecteur | ✅ | Recherche par similarité |

### RunningMode — résumé

| Mode | Méthode | Retour | Cas |
|---|---|---|---|
| `IMAGE` | `detect(mp_image)` | Résultat direct | Image statique |
| `VIDEO` | `detect_for_video(mp_image, ts_ms)` | Résultat direct | Fichier vidéo |
| `LIVE_STREAM` | `detect_async(mp_image, ts_ms)` | Via callback | Webcam |

### Imports minimaux pour démarrer

```python
import mediapipe as mp
import cv2

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

def to_mp_image(bgr_frame):
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
```

---

## Ressources

- [Documentation officielle MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide)
- [Modèles disponibles](https://ai.google.dev/edge/mediapipe/solutions/models)
- [GitHub MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [PyPI mediapipe](https://pypi.org/project/mediapipe/)
- [Colab Examples](https://github.com/google-ai-edge/mediapipe/tree/master/docs/solutions)

---

*Documentation générée pour MediaPipe 0.10.x · Python 3.x · Tasks API*

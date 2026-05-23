# 📷 Documentation OpenCV (cv2) — Python

> **OpenCV** (Open Source Computer Vision Library) est la bibliothèque de référence pour le traitement d'images et la vision par ordinateur en Python.

---

## Table des matières

1. [Installation](#1-installation)
2. [Lire, afficher et écrire des images](#2-lire-afficher-et-écrire-des-images)
3. [Lire et écrire des vidéos](#3-lire-et-écrire-des-vidéos)
4. [Espaces de couleurs](#4-espaces-de-couleurs)
5. [Opérations de base sur les pixels](#5-opérations-de-base-sur-les-pixels)
6. [Redimensionnement et transformations géométriques](#6-redimensionnement-et-transformations-géométriques)
7. [Dessin sur les images](#7-dessin-sur-les-images)
8. [Filtres et flous](#8-filtres-et-flous)
9. [Détection de contours](#9-détection-de-contours)
10. [Seuillage (Thresholding)](#10-seuillage-thresholding)
11. [Morphologie](#11-morphologie)
12. [Détection de formes et contours](#12-détection-de-formes-et-contours)
13. [Détection de visages (Haar Cascades)](#13-détection-de-visages-haar-cascades)
14. [Flux optique et tracking](#14-flux-optique-et-tracking)
15. [Histogrammes](#15-histogrammes)
16. [Correspondance de templates](#16-correspondance-de-templates)
17. [Opérations bitwise](#17-opérations-bitwise)
18. [Caméra et webcam](#18-caméra-et-webcam)
19. [Référence rapide des types](#19-référence-rapide-des-types)
20. [Erreurs courantes](#20-erreurs-courantes)

---

## 1. Installation

```bash
pip install opencv-python          # Version de base
pip install opencv-python-headless # Sans GUI (serveurs)
pip install opencv-contrib-python  # Avec modules contrib (SIFT, etc.)
```

```python
import cv2
print(cv2.__version__)  # Ex: 4.9.0
```

---

## 2. Lire, afficher et écrire des images

### Lire une image

```python
img = cv2.imread("image.jpg")           # BGR par défaut
img = cv2.imread("image.jpg", cv2.IMREAD_COLOR)      # Couleur (défaut)
img = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)  # Niveaux de gris
img = cv2.imread("image.jpg", cv2.IMREAD_UNCHANGED)  # Avec canal alpha
```

> ⚠️ Si le chemin est incorrect, `cv2.imread()` retourne `None` sans lever d'erreur.

```python
# Toujours vérifier :
if img is None:
    raise FileNotFoundError("Image introuvable")
```

### Afficher une image

```python
cv2.imshow("Titre de la fenêtre", img)
cv2.waitKey(0)       # Attend indéfiniment une touche
cv2.destroyAllWindows()
```

| `waitKey(n)` | Comportement |
|---|---|
| `waitKey(0)` | Attend une touche indéfiniment |
| `waitKey(1)` | Attend 1 ms (boucle vidéo) |
| `waitKey(500)` | Attend 500 ms |

### Écrire une image

```python
cv2.imwrite("output.jpg", img)
cv2.imwrite("output.png", img)                           # PNG sans perte
cv2.imwrite("output.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])  # Qualité JPEG
```

### Propriétés d'une image

```python
height, width, channels = img.shape   # (hauteur, largeur, canaux)
total_pixels = img.size               # hauteur × largeur × canaux
dtype = img.dtype                     # uint8 le plus souvent

# Image en niveaux de gris (2D)
h, w = gray.shape
```

---

## 3. Lire et écrire des vidéos

### Lire un fichier vidéo

```python
cap = cv2.VideoCapture("video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # Fin de la vidéo
    
    cv2.imshow("Vidéo", frame)
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Propriétés d'une capture vidéo

```python
fps    = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Se déplacer à une frame précise
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
```

### Écrire une vidéo

```python
fourcc = cv2.VideoWriter_fourcc(*'mp4v')   # Codec
out = cv2.VideoWriter("output.mp4", fourcc, 30.0, (width, height))

# Dans la boucle :
out.write(frame)

out.release()
```

| Codec | Extension | Usage |
|---|---|---|
| `mp4v` | `.mp4` | MP4 standard |
| `XVID` | `.avi` | AVI classique |
| `MJPG` | `.avi` | Motion JPEG |
| `avc1` | `.mp4` | H.264 |

---

## 4. Espaces de couleurs

### Conversion entre espaces

```python
gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
rgb   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
hls   = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
yuv   = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
```

> ⚠️ OpenCV utilise **BGR** (pas RGB) par défaut.

### Sélection par couleur (masque HSV)

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Plage pour la couleur verte
lower = np.array([35, 50, 50])
upper = np.array([85, 255, 255])

mask = cv2.inRange(hsv, lower, upper)
result = cv2.bitwise_and(img, img, mask=mask)
```

**Plages HSV courantes :**

| Couleur | Hue min | Hue max |
|---|---|---|
| Rouge | 0–10 et 160–180 | — |
| Vert | 35 | 85 |
| Bleu | 90 | 130 |
| Jaune | 20 | 35 |
| Orange | 10 | 20 |

---

## 5. Opérations de base sur les pixels

### Accès et modification

```python
import numpy as np

# Lire un pixel
pixel = img[100, 200]           # [B, G, R]
blue  = img[100, 200, 0]
green = img[100, 200, 1]
red   = img[100, 200, 2]

# Modifier un pixel
img[100, 200] = [255, 0, 0]     # Bleu pur

# Zone rectangulaire (ROI)
roi = img[50:150, 100:300]
img[50:150, 100:300] = [0, 255, 0]  # Remplacer par vert
```

### Opérations arithmétiques

```python
# Addition (sature à 255)
result = cv2.add(img1, img2)

# Soustraction
result = cv2.subtract(img1, img2)

# Fusion pondérée
result = cv2.addWeighted(img1, 0.7, img2, 0.3, 0)
# Formule : result = img1 * α + img2 * β + γ
```

### Séparer / fusionner les canaux

```python
b, g, r = cv2.split(img)                  # Séparer
img_merged = cv2.merge([b, g, r])         # Fusionner

# Plus efficace avec numpy :
b = img[:, :, 0]
g = img[:, :, 1]
r = img[:, :, 2]
```

---

## 6. Redimensionnement et transformations géométriques

### Redimensionner

```python
# Taille fixe
resized = cv2.resize(img, (640, 480))

# Par ratio
resized = cv2.resize(img, None, fx=0.5, fy=0.5)         # 50%
resized = cv2.resize(img, None, fx=2.0, fy=2.0)         # 200%

# Interpolation
resized = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
```

| Interpolation | Usage |
|---|---|
| `INTER_NEAREST` | Rapide, pixellisé |
| `INTER_LINEAR` | Défaut, bon compromis |
| `INTER_CUBIC` | Meilleure qualité (agrandissement) |
| `INTER_AREA` | Meilleure qualité (réduction) |
| `INTER_LANCZOS4` | Très haute qualité |

### Rogner (crop)

```python
cropped = img[y1:y2, x1:x2]
# Exemple :
cropped = img[50:200, 100:400]
```

### Rotation

```python
h, w = img.shape[:2]
center = (w // 2, h // 2)

# Matrice de rotation (angle en degrés, sens anti-horaire)
M = cv2.getRotationMatrix2D(center, angle=45, scale=1.0)
rotated = cv2.warpAffine(img, M, (w, h))
```

### Flip (miroir)

```python
flipped_h = cv2.flip(img, 1)    # Horizontal
flipped_v = cv2.flip(img, 0)    # Vertical
flipped_b = cv2.flip(img, -1)   # Les deux
```

### Transformation perspective

```python
pts1 = np.float32([[56,65],[368,52],[28,387],[389,390]])
pts2 = np.float32([[0,0],[300,0],[0,300],[300,300]])

M = cv2.getPerspectiveTransform(pts1, pts2)
warped = cv2.warpPerspective(img, M, (300, 300))
```

---

## 7. Dessin sur les images

> Toutes les fonctions de dessin **modifient l'image en place**.

```python
img = img.copy()  # Toujours copier avant de dessiner si besoin de l'original
```

### Ligne

```python
cv2.line(img, pt1=(0,0), pt2=(300,300), color=(0,255,0), thickness=2)
```

### Rectangle

```python
cv2.rectangle(img, pt1=(50,50), pt2=(200,200), color=(255,0,0), thickness=2)
cv2.rectangle(img, (50,50), (200,200), (255,0,0), -1)  # Rempli (thickness=-1)
```

### Cercle

```python
cv2.circle(img, center=(150,150), radius=50, color=(0,0,255), thickness=2)
cv2.circle(img, (150,150), 50, (0,0,255), -1)  # Rempli
```

### Ellipse

```python
cv2.ellipse(img, center=(200,200), axes=(100,50), angle=0,
            startAngle=0, endAngle=360, color=(0,255,255), thickness=2)
```

### Polygone

```python
pts = np.array([[100,50],[200,300],[50,300]], np.int32)
pts = pts.reshape((-1,1,2))
cv2.polylines(img, [pts], isClosed=True, color=(255,255,0), thickness=2)
cv2.fillPoly(img, [pts], color=(255,255,0))  # Rempli
```

### Texte

```python
cv2.putText(
    img,
    text="Hello OpenCV",
    org=(50, 100),                  # Coin bas-gauche du texte
    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
    fontScale=1.0,
    color=(255, 255, 255),
    thickness=2,
    lineType=cv2.LINE_AA            # Anti-aliasing
)
```

**Polices disponibles :**
- `FONT_HERSHEY_SIMPLEX` — la plus utilisée
- `FONT_HERSHEY_DUPLEX`
- `FONT_HERSHEY_COMPLEX`
- `FONT_HERSHEY_SCRIPT_SIMPLEX`
- `FONT_ITALIC` — combinable avec `|`

```python
# Taille du texte avant affichage
(w, h), baseline = cv2.getTextSize("Hello", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
```

---

## 8. Filtres et flous

### Flou gaussien

```python
blurred = cv2.GaussianBlur(img, ksize=(15, 15), sigmaX=0)
# ksize doit être impair et positif
```

### Flou médian (bon pour le bruit "sel et poivre")

```python
blurred = cv2.medianBlur(img, ksize=5)
```

### Flou moyen

```python
blurred = cv2.blur(img, ksize=(10, 10))
```

### Flou bilatéral (préserve les contours)

```python
blurred = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
```

### Filtre personnalisé (convolution)

```python
kernel = np.array([[-1,-1,-1],
                   [-1, 9,-1],
                   [-1,-1,-1]])   # Sharpening
sharpened = cv2.filter2D(img, ddepth=-1, kernel=kernel)
```

**Kernels courants :**

```python
# Flou (averaging)
kernel_blur = np.ones((5,5), np.float32) / 25

# Détection de contours (Laplacian)
kernel_edges = np.array([[0,1,0],[1,-4,1],[0,1,0]])

# Emboss
kernel_emboss = np.array([[-2,-1,0],[-1,1,1],[0,1,2]])
```

---

## 9. Détection de contours

### Canny (le plus utilisé)

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, threshold1=100, threshold2=200)
```

> **Règle empirique :** `threshold2 = 2 × threshold1` ou `3 × threshold1`

```python
# Avec flou avant (recommandé)
blurred = cv2.GaussianBlur(gray, (5,5), 0)
edges = cv2.Canny(blurred, 50, 150)
```

### Sobel

```python
sobelX = cv2.Sobel(gray, cv2.CV_64F, dx=1, dy=0, ksize=3)  # Gradients horizontaux
sobelY = cv2.Sobel(gray, cv2.CV_64F, dx=0, dy=1, ksize=3)  # Gradients verticaux
sobel  = cv2.magnitude(sobelX, sobelY)
```

### Laplacian

```python
lap = cv2.Laplacian(gray, cv2.CV_64F)
lap = np.uint8(np.absolute(lap))
```

---

## 10. Seuillage (Thresholding)

### Seuillage simple

```python
ret, thresh = cv2.threshold(gray, thresh=127, maxval=255, type=cv2.THRESH_BINARY)
```

| Type | Description |
|---|---|
| `THRESH_BINARY` | > seuil → 255, sinon 0 |
| `THRESH_BINARY_INV` | Inversé |
| `THRESH_TRUNC` | > seuil → seuil |
| `THRESH_TOZERO` | < seuil → 0 |
| `THRESH_TOZERO_INV` | Inversé |
| `THRESH_OTSU` | Seuil automatique (ajouter avec `\|`) |

```python
# Otsu (calcule le meilleur seuil automatiquement)
ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Seuil Otsu : {ret}")
```

### Seuillage adaptatif

```python
thresh = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,   # ou ADAPTIVE_THRESH_MEAN_C
    cv2.THRESH_BINARY,
    blockSize=11,   # Taille du voisinage (impair)
    C=2             # Constante soustraite
)
```

> Utile pour les images avec un éclairage non uniforme.

---

## 11. Morphologie

```python
kernel = np.ones((5,5), np.uint8)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))     # Rectangle
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))  # Ellipse
kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (5,5))    # Croix
```

### Opérations

```python
eroded   = cv2.erode(img, kernel, iterations=1)         # Érosion
dilated  = cv2.dilate(img, kernel, iterations=1)        # Dilatation
opened   = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)    # Érosion puis dilatation
closed   = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)   # Dilatation puis érosion
gradient = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel) # Contour morphologique
tophat   = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)   # Détails fins
blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
```

| Opération | Effet |
|---|---|
| Érosion | Réduit les régions blanches, supprime le bruit |
| Dilatation | Agrandit les régions blanches |
| Opening | Supprime le bruit (petits objets) |
| Closing | Comble les trous |
| Gradient | Contours des objets |

---

## 12. Détection de formes et contours

### Trouver les contours

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```

| Mode RETR | Description |
|---|---|
| `RETR_EXTERNAL` | Uniquement les contours extérieurs |
| `RETR_LIST` | Tous les contours, sans hiérarchie |
| `RETR_TREE` | Tous avec hiérarchie complète |

| Approximation | Description |
|---|---|
| `CHAIN_APPROX_NONE` | Tous les points |
| `CHAIN_APPROX_SIMPLE` | Compresse les segments |

### Dessiner les contours

```python
img_contours = img.copy()
cv2.drawContours(img_contours, contours, contourIdx=-1, color=(0,255,0), thickness=2)
# contourIdx=-1 dessine tous les contours
```

### Propriétés des contours

```python
for cnt in contours:
    area      = cv2.contourArea(cnt)           # Aire en pixels²
    perimeter = cv2.arcLength(cnt, closed=True)
    
    # Bounding box
    x, y, w, h = cv2.boundingRect(cnt)
    
    # Rectangle minimal orienté
    rect  = cv2.minAreaRect(cnt)
    box   = cv2.boxPoints(rect)
    box   = np.int0(box)
    
    # Cercle minimum englobant
    (cx, cy), radius = cv2.minEnclosingCircle(cnt)
    
    # Approximation polygonale
    epsilon = 0.02 * perimeter
    approx  = cv2.approxPolyDP(cnt, epsilon, closed=True)
    
    # Moments (centre de masse)
    M  = cv2.moments(cnt)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    
    # Convex Hull
    hull     = cv2.convexHull(cnt)
    is_convex = cv2.isContourConvex(cnt)
    
    # Facteur de forme
    circularity = 4 * np.pi * area / (perimeter ** 2)
```

---

## 13. Détection de visages (Haar Cascades)

```python
# Chargement du classificateur (inclus dans OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,   # Facteur de réduction à chaque étape
    minNeighbors=5,    # Détections minimales pour valider
    minSize=(30, 30)   # Taille minimale du visage
)

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
    roi_gray = gray[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(roi_gray)
    for (ex, ey, ew, eh) in eyes:
        cv2.circle(img, (x+ex+ew//2, y+ey+eh//2), ew//2, (0, 255, 0), 2)
```

**Fichiers cascade disponibles :**
- `haarcascade_frontalface_default.xml`
- `haarcascade_eye.xml`
- `haarcascade_smile.xml`
- `haarcascade_fullbody.xml`
- `haarcascade_car.xml`

---

## 14. Flux optique et tracking

### Flux optique de Lucas-Kanade

```python
# Points à suivre
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
p0 = cv2.goodFeaturesToTrack(gray_old, mask=None, **feature_params)

lk_params = dict(winSize=(15,15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

p1, st, err = cv2.calcOpticalFlowPyrLK(gray_old, gray_new, p0, None, **lk_params)

# Garder uniquement les bons points
good_new = p1[st == 1]
good_old = p0[st == 1]
```

### Background Subtraction

```python
# Modèle de fond adaptatif
backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50)
# ou
backSub = cv2.createBackgroundSubtractorKNN()

fgMask = backSub.apply(frame)
```

---

## 15. Histogrammes

### Calculer un histogramme

```python
# Image en niveaux de gris
hist = cv2.calcHist([gray], channels=[0], mask=None, histSize=[256], ranges=[0, 256])

# Image couleur
colors = ('b', 'g', 'r')
for i, col in enumerate(colors):
    hist = cv2.calcHist([img], [i], None, [256], [0, 256])
```

### Égalisation d'histogramme

```python
# Niveaux de gris
equalized = cv2.equalizeHist(gray)

# Couleur (via YUV)
yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
equalized = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

# CLAHE (Contrast Limited Adaptive Histogram Equalization)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl = clahe.apply(gray)
```

---

## 16. Correspondance de templates

```python
template = cv2.imread("template.jpg", cv2.IMREAD_GRAYSCALE)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

th, tw = template.shape[:2]

result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

# Pour TM_CCOEFF_NORMED et TM_CCORR_NORMED → max_loc
top_left = max_loc
bottom_right = (top_left[0] + tw, top_left[1] + th)
cv2.rectangle(img, top_left, bottom_right, (0, 255, 0), 2)
```

| Méthode | Meilleure correspondance |
|---|---|
| `TM_SQDIFF` | minimum |
| `TM_SQDIFF_NORMED` | minimum |
| `TM_CCORR_NORMED` | maximum |
| `TM_CCOEFF_NORMED` | maximum (recommandée) |

---

## 17. Opérations bitwise

```python
# Opérations logiques pixel par pixel
result = cv2.bitwise_and(img1, img2)          # ET
result = cv2.bitwise_or(img1, img2)           # OU
result = cv2.bitwise_xor(img1, img2)          # XOR
result = cv2.bitwise_not(img)                 # NON

# Avec masque
result = cv2.bitwise_and(img, img, mask=mask)
```

**Cas d'usage classique — appliquer un logo sur une image :**

```python
# Créer un masque depuis le logo
logo_gray = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(logo_gray, 10, 255, cv2.THRESH_BINARY)
mask_inv = cv2.bitwise_not(mask)

# Zone de l'image à modifier
roi = img[0:h, 0:w]

# Effacer la zone du logo dans le fond
bg = cv2.bitwise_and(roi, roi, mask=mask_inv)

# Garder le logo
fg = cv2.bitwise_and(logo, logo, mask=mask)

# Combiner
dst = cv2.add(bg, fg)
img[0:h, 0:w] = dst
```

---

## 18. Caméra et webcam

```python
cap = cv2.VideoCapture(0)       # 0 = première webcam
# cap = cv2.VideoCapture(1)     # Deuxième caméra

# Optionnel : configurer la résolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Traitement...
    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite("screenshot.jpg", frame)

cap.release()
cv2.destroyAllWindows()
```

---

## 19. Référence rapide des types

### Types de données NumPy pour OpenCV

| Type | Plage | Usage |
|---|---|---|
| `np.uint8` | 0–255 | Images standard |
| `np.int16` | -32768–32767 | Sobel, Laplacian |
| `np.float32` | — | Flot optique, DFT |
| `np.float64` | — | Calculs haute précision |

### Flags ddepth courants

| Flag | Description |
|---|---|
| `-1` | Même type que l'entrée |
| `cv2.CV_8U` | uint8 |
| `cv2.CV_16S` | int16 (Sobel) |
| `cv2.CV_32F` | float32 |
| `cv2.CV_64F` | float64 |

### Conversions utiles

```python
# float64 → uint8 après opération
result = np.uint8(np.absolute(result))

# Normaliser vers [0, 255]
result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# Depuis matplotlib (RGB) vers OpenCV (BGR)
img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

# Vers matplotlib
import matplotlib.pyplot as plt
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.show()
```

---

## 20. Erreurs courantes

| Erreur | Cause | Solution |
|---|---|---|
| `img is None` | Chemin incorrect | Vérifier le chemin, utiliser `/` ou `r"..."` |
| Image toute noire | Mauvaise conversion de type | Convertir en `uint8`, normaliser |
| `(-215) !empty()` | Image vide passée à une fonction | Vérifier que l'image est chargée |
| Couleurs inversées | Confusion BGR/RGB | `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` |
| `ksize` erreur | Kernel pair fourni | Toujours utiliser un kernel **impair** |
| Fenêtre qui freeze | `waitKey()` oublié | Toujours appeler `cv2.waitKey()` après `imshow()` |
| Erreur mémoire | Images non libérées | Appeler `.release()` sur les captures vidéo |

---

## Ressources

- [Documentation officielle OpenCV](https://docs.opencv.org/)
- [Tutoriels OpenCV Python](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [OpenCV GitHub](https://github.com/opencv/opencv)
- [PyPI opencv-python](https://pypi.org/project/opencv-python/)

---

*Documentation générée pour OpenCV 4.x · Python 3.x*

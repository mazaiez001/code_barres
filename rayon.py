import numpy as np
import matplotlib.pyplot as plt
import skimage.color, skimage.measure
from scipy.ndimage import map_coordinates

dossier = 'images/'
img = plt.imread(dossier + 'laitcodejpg.jpg')[:, :, :3]
gray = skimage.color.rgb2gray(img)

def w(k, h):
    x = 0
    y = 0
    for i in range(0, k + 1): # k inclus
        x += h[i]
    for j in range(0, 256):
        y += h[j]
    return x / y

def nu(k, h):
    x = 0
    y = 0
    for i in range(0, k + 1): # k inclus
        x += i * h[i]
    for j in range(0, 256):
        y += h[j]
    return x / y

fig, ax = plt.subplots()
ax.imshow(img)
ax.axis('off')
pts = plt.ginput(n=2)
plt.close(fig)

sig = skimage.measure.profile_line(gray, (pts[0][1], pts[0][0]), (pts[1][1], pts[1][0]), linewidth=5)

h, bords = np.histogram(sig, bins=256, range=(0, 1))
bords = bords * 255

crit = []
crit_max = 0 # pas "max" pour ne pas ecraser la fonction python
seuil = 0

for i in range(0, 256):
    index = w(i, h) * ((nu(255, h) - nu(i, h))**2) + (1 - w(i, h)) * (nu(i, h)**2)
    crit.append(index)
    if crit[i] > crit_max:
        crit_max = crit[i]
        seuil = i

bina = (sig > seuil / 255).astype(int) # sig reste intacte

# premier et dernier 0 = limites du code-barres dans la signature (etape 6)
indices = np.where(bina == 0)[0]
i1, i2 = indices[0], indices[-1]
sig_utile = bina[i1:i2 + 1]

# coordonnees des extremites utiles du rayon sur l'image (etape 7)
L = len(sig)
x1, y1 = pts[0]
x2, y2 = pts[1]

xa = x1 + (x2 - x1) * i1 / (L - 1)
ya = y1 + (y2 - y1) * i1 / (L - 1)
xb = x1 + (x2 - x1) * i2 / (L - 1)
yb = y1 + (y2 - y1) * i2 / (L - 1)

# 1 unite = barre la plus fine (95 unites dans un EAN-13) (etape 8)
dist = np.sqrt((xb - xa)**2 + (yb - ya)**2)
u = max(1, round(dist / 95)) # minimum 1

# 2e signature avec L' = 95*u points entre les bords utiles (etape 9)
L_prim = 95 * u
xs = np.linspace(xa, xb, L_prim) # L' points reguliers en x
ys = np.linspace(ya, yb, L_prim)
sig2 = map_coordinates(gray, [ys, xs], order=1) # lit l'image grise aux L' points du rayon, interpole entre les 4 pixels voisins si on tombe entre
bina2 = (sig2 > seuil / 255).astype(int)

# decoupage en gardes et chiffres (etape 10)
garde_g = bina2[0 : 3*u]
chiffres_g = [bina2[3*u + i*7*u : 3*u + (i+1)*7*u] for i in range(6)]
garde_c = bina2[45*u : 50*u]
chiffres_d = [bina2[50*u + i*7*u : 50*u + (i+1)*7*u] for i in range(6)]
garde_d = bina2[92*u : 95*u]

# --- affichage + sauvegarde ---

# signature brute (etape 2)
plt.figure()
plt.plot(sig)
plt.title('signature brute')
plt.xlabel('echantillon')
plt.ylabel('intensite')
plt.savefig('fig_signature_brute.png', dpi=150, bbox_inches='tight')

# histogramme de la signature avec seuil d'otsu (etape 3a)
plt.figure()
plt.bar(bords[:-1], h, width=bords[1] - bords[0])
#plt.axvline(seuil, color='r', linestyle='--', label='seuil = ' + str(seuil))
plt.title('histogramme de la signature')
plt.xlabel('niveau de gris (0-255)')
plt.ylabel('nombre de points')
#plt.legend()
plt.savefig('fig_histogramme.png', dpi=150, bbox_inches='tight')

# critere d'otsu, le max donne le seuil optimal (etape 3b)
plt.figure()
plt.plot(crit)
plt.axvline(seuil, color='r', linestyle='--', label='seuil = ' + str(seuil))
plt.title('critere d\'Otsu')
plt.xlabel('niveau k')
plt.ylabel('crit(k)')
plt.legend()
plt.savefig('fig_critere_otsu.png', dpi=150, bbox_inches='tight')

# binarisation avec le seuil d'otsu (etape 4)
plt.figure()
plt.plot(bina)
plt.title('signature binarisee')
plt.xlabel('echantillon')
plt.ylabel('0 = noir, 1 = blanc')
plt.savefig('fig_signature_binarisee.png', dpi=150, bbox_inches='tight')

# signature utile binarisee (etape 5-6)
plt.figure()
plt.plot(sig_utile)
plt.title('1ere signature binarisee utile (L = ' + str(len(sig_utile)) + ' points)')
plt.xlabel('echantillon')
plt.ylabel('0 = noir, 1 = blanc')
plt.savefig('fig_signature_utile.png', dpi=150, bbox_inches='tight')

# 2e signature brute (etape 9)
plt.figure()
plt.plot(sig2)
plt.title('2e signature brute (L\' = ' + str(L_prim) + ' points)')
plt.xlabel('echantillon')
plt.ylabel('niveau de gris')
plt.savefig('fig_signature2_brute.png', dpi=150, bbox_inches='tight')

# 2e signature binarisee (etape 9)
plt.figure()
plt.plot(bina2)
plt.title('2e signature binarisee (L\' = ' + str(L_prim) + ' points)')
plt.xlabel('echantillon')
plt.ylabel('0 = noir, 1 = blanc')
plt.savefig('fig_signature2_binarisee.png', dpi=150, bbox_inches='tight')

plt.show()
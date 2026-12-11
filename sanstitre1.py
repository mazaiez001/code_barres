import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from scipy.ndimage import convolve1d
from skimage import color, io, measure

# --- Tes fonctions (avec correction des types entiers) ---
def canny(sigma):
    ray = int(np.ceil(3 * sigma))
    X = np.arange(-ray, ray + 1)
    G = np.exp(-(X**2) / (2 * sigma**2))
    G = G / G.sum()
    dg = -(X / (sigma**2)) * G
    return G, dg

def gauss(sigma):
    ray = int(np.ceil(3 * sigma))
    x = np.arange(-ray, ray + 1)
    X, Y = np.meshgrid(x, x)
    G = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    return G / G.sum()

def flitrageCanny(img, sigma_G=1):
    g, dg = canny(sigma_G)
    Ix = convolve1d(convolve1d(img, dg, axis=1, mode='nearest'), g, axis=0, mode='nearest')
    Iy = convolve1d(convolve1d(img, g, axis=1, mode='nearest'), dg, axis=0, mode='nearest')
    return Ix, Iy

def decimation(img):
    return img[::2, ::2]

def calculer_coherence_et_regions(Ix, Iy, sigma_T, seuil_D=0.75, aire_min=15):
    eps = 1e-8
    norme = np.sqrt(Ix**2 + Iy**2) + eps
    Inx, Iny = Ix / norme, Iy / norme

    rayon = int(np.ceil(3 * sigma_T))
    x = np.arange(-rayon, rayon + 1)
    g_T = np.exp(-(x**2) / (2 * sigma_T**2))
    g_T /= np.sum(g_T)

    def lissage_1d(mat):
        return convolve1d(convolve1d(mat, g_T, axis=1, mode='nearest'), g_T, axis=0, mode='nearest')

    Txx = lissage_1d(Inx * Inx)
    Tyy = lissage_1d(Iny * Iny)
    Txy = lissage_1d(Inx * Iny)

    D = np.sqrt((Txx - Tyy)**2 + 4 * (Txy**2)) / (Txx + Tyy + eps)
    masque_candidats = D > seuil_D
    labels = measure.label(masque_candidats)
    proprietes = measure.regionprops(labels)

    regions = []
    for prop in proprietes:
        if prop.area >= aire_min:
            yc, xc = prop.centroid
            regions.append({
                'centre': (xc, yc),
                'bbox': prop.bbox,
                'masque': labels == prop.label
            })
    return D, masque_candidats, regions

# ==============================================================================
# CHARGEMENT ET CALCULS
# ==============================================================================
img = io.imread('images/laitcodejpg.jpg')
if img.ndim == 3:
    img = color.rgb2gray(img)

Gfiltre = gauss(1)
img_div2 = decimation(scipy.signal.convolve2d(img, Gfiltre, mode='same'))
img_div4 = decimation(scipy.signal.convolve2d(img_div2, Gfiltre, mode='same'))
img_div8 = decimation(scipy.signal.convolve2d(img_div4, Gfiltre, mode='same'))

Ix, Iy = flitrageCanny(img_div8, sigma_G=1)
D, masque_bin, regions = calculer_coherence_et_regions(Ix, Iy, sigma_T=2, seuil_D=0.75, aire_min=15)

# ==============================================================================
# FIGURE 1 : La Pyramide Gaussienne multi-échelle
# ==============================================================================
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
niveaux = [
    (img, f"Échelle 0 (Originale)\n{img.shape[1]}x{img.shape[0]} px"),
    (img_div2, f"Échelle 1 (Facteur 2)\n{img_div2.shape[1]}x{img_div2.shape[0]} px"),
    (img_div4, f"Échelle 2 (Facteur 4)\n{img_div4.shape[1]}x{img_div4.shape[0]} px"),
    (img_div8, f"Échelle 3 (Facteur 8)\n{img_div8.shape[1]}x{img_div8.shape[0]} px"),
]
for ax, (im, titre) in zip(axes, niveaux):
    ax.imshow(im, cmap='gray', vmin=0, vmax=1)
    ax.set_title(titre, fontsize=10)
    ax.axis('off')
plt.tight_layout()
plt.savefig('fig1_pyramide_gaussienne.png', dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# FIGURE 2 : Justification du filtrage anti-repliement (Zoom sur le code-barres)
# ==============================================================================
# Décimation brute SANS filtre passe-bas pour comparaison
img_brute_div4 = img[::4, ::4]

# Coordonnées approximatives du code-barres sur img_div4 (à ajuster selon ton image)
h4, w4 = img_div4.shape
y1, y2 = int(h4 * 0.65), int(h4 * 0.90)
x1, x2 = int(w4 * 0.05), int(w4 * 0.45)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(img_brute_div4[y1:y2, x1:x2], cmap='gray', vmin=0, vmax=1)
axes[0].set_title("Décimation directe (sans filtre)\nApparition d'aliasing / fusion de barres", fontsize=10)
axes[0].axis('off')

axes[1].imshow(img_div4[y1:y2, x1:x2], cmap='gray', vmin=0, vmax=1)
axes[1].set_title("Après filtre passe-bas gaussien ($\sigma=1$)\nTransition douce sans artefact", fontsize=10)
axes[1].axis('off')
plt.tight_layout()
plt.savefig('fig2_effet_anti_repliement.png', dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# FIGURE 3 : Gradients séparables de Canny 1D (Ix et Iy)
# ==============================================================================
# Échelle symétrique autour de 0 pour visualiser les transitions positives et négatives
vmax_grad = max(np.abs(Ix).max(), np.abs(Iy).max()) * 0.8

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
im0 = axes[0].imshow(Ix, cmap='RdBu_r', vmin=-vmax_grad, vmax=vmax_grad)
axes[0].set_title("Gradient horizontal $I_x$ (Canny 1D)\nForte réponse sur les barres verticales", fontsize=10)
axes[0].axis('off')
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

im1 = axes[1].imshow(Iy, cmap='RdBu_r', vmin=-vmax_grad, vmax=vmax_grad)
axes[1].set_title("Gradient vertical $I_y$ (Canny 1D)\nFaible réponse sur le code-barres", fontsize=10)
axes[1].axis('off')
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig('fig3_gradients_canny1d.png', dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# FIGURE 4 : Chaîne de segmentation par tenseur de structure (Annexe B)
# ==============================================================================
calque = np.zeros((*img_div8.shape, 4))
for reg in regions:
    calque[reg['masque']] = [1, 0, 0, 0.45] # Rouge semi-transparent

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

# 4a. Carte de cohérence D(x,y) avec colorbar [0, 1]
im_d = axes[0].imshow(D, cmap='inferno', vmin=0, vmax=1)
axes[0].set_title("a) Mesure de cohérence $D(x,y)$\n($\sigma_G=1, \sigma_T=2$)", fontsize=10)
axes[0].axis('off')
plt.colorbar(im_d, ax=axes[0], fraction=0.046, pad=0.04)

# 4b. Binarisation brute avant filtrage morphologique/aire
axes[1].imshow(masque_bin, cmap='gray')
axes[1].set_title("b) Binarisation ($D > 0.75$)\nPrésence de petits parasites", fontsize=10)
axes[1].axis('off')

# 4c. Surimpression finale après filtrage des parasites (aire >= 15 px)
axes[2].imshow(img_div8, cmap='gray')
axes[2].imshow(calque)
for reg in regions:
    minr, minc, maxr, maxc = reg['bbox']
    xc, yc = reg['centre']
    rect = mpatches.Rectangle((minc, minr), maxc - minc, maxr - minr,
                              fill=False, edgecolor='lime', linewidth=2)
    axes[2].add_patch(rect)
    axes[2].plot(xc, yc, 'yo', markersize=5)
axes[2].set_title(f"c) Régions retenues ({len(regions)})\nAprès filtrage par aire ($A \geq 15$ px)", fontsize=10)
axes[2].axis('off')

plt.tight_layout()
plt.savefig('fig4_segmentation_coherence.png', dpi=300, bbox_inches='tight')
plt.close()

print("Les 4 figures ont été générées avec succès !")
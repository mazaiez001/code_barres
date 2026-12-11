#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 08:43:34 2026

@author: aminfray
"""
import matplotlib.patches as mpatches
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve
from skimage import io, color, measure
import math
import scipy
from scipy.ndimage import convolve1d
from skimage.morphology import binary_dilation, disk
from skimage.transform import resize
from skimage import measure

def canny(sigma):
    ray = 3 * sigma
    X = np.arange(-ray, ray + 1)
    G = np.exp(-(X**2)/(2*sigma**2))
    G = G / G.sum()
    dg = -(X/(sigma**2)) * G
    return G, dg

def fonctionGauss(X, Y, sigma):
    G = np.exp(-(X**2 + Y**2)/(2*sigma**2))
    return G

def gauss(sigma):
    ray = 3 * sigma
    x = range(-ray, ray+1)
    X, Y = np.meshgrid(x, x)
    G = fonctionGauss(X, Y, sigma)
    G = G / G.sum()
    return G

def flitrageCanny(img, sigma_G=1):
  g, dg = canny(sigma_G)

  Ix = convolve1d(img, dg, axis=1)
  Ix = convolve1d(Ix, g, axis=0)

  Iy = convolve1d(img, g, axis=1)
  Iy = convolve1d(Iy, dg, axis=0)

  return Ix, Iy

def mettre_a_jour_masque(masque_actuel, zone_detectee, forme_cible, rayon_dilatation=5):
  # 1. On dilate la zone détectée et on la met à False (False = zone masquée)
  masque_actuel[binary_dilation(zone_detectee, disk(rayon_dilatation))] = False

  # 2. On redimensionne le masque à la taille de l'échelle suivante (ordre 0 = plus proche voisin)
  return resize(masque_actuel, forme_cible, order=0, preserve_range=True).astype(bool)
    
def detection(img_flitrer):
    return 1 

def decimation(img):
    return img[::2, ::2]

def extraire_zones_codebarres(Ix, Iy, sigma_T,seuil_D=0.75):
  eps = 1e-8
  aire_min =2000
  norme = np.sqrt(Ix**2 + Iy**2) + eps
  Inx = Ix / norme
  Iny = Iy / norme
  
  Ixx = Inx * Inx
  Iyy = Iny * Iny
  Ixy = Inx * Iny
  
  g , dg = canny(sigma_T)
  
  Ixx = convolve1d(Ixx, g, axis=0)
  Ixy = convolve1d(Ixy, g, axis=0)
  Iyy = convolve1d(Iyy, g, axis=0)
  
  Ixx = convolve1d(Ixx, g, axis=1)
  Ixy = convolve1d(Ixy, g, axis=1)
  Iyy = convolve1d(Iyy, g, axis=1)
  
  D = np.sqrt((Ixx - Iyy)**2 + 4*(Ixy)**2)/(Ixx + Iyy + eps)

  image_binaire = D > seuil_D
  
  img_etude = measure.label(image_binaire)
  
  n = np.max(img_etude)
  regions_trouvees = np.zeros(Ix.shape, dtype=bool)
  liste = []

  for i in range(1,n+1):
      y_ind, x_ind = np.where(img_etude == i)
      y_c = np.mean(y_ind)
      x_c = np.mean(x_ind)
      print(len(x_ind))
      print(len(y_ind))
      print(aire_min)
      if len(x_ind)  > aire_min:
          regions_trouvees += img_etude == i
          yc_int = int(round(y_c))
          xc_int = int(round(x_c))
          txx = Ixx[yc_int, xc_int]
          tyy = Iyy[yc_int, xc_int]
          txy = Ixy[yc_int, xc_int]
          theta = 0.5 * np.arctan2(2 * txy, txx - tyy)
          ux = np.cos(theta)
          uy = np.sin(theta)
          liste.append([x_c,y_c,ux,uy])
  D = np.array(liste)
  
  return regions_trouvees, D

def lancerayon(D):
    
    return a1 ,a2
    

img= io.imread('images/laitcodejpg.jpg')
if len(img.shape) == 3:
    img = color.rgb2gray(img)

pyramide = [img]
Gflitre = gauss(1)    
aire_totale = img.size
sigma_T = 25

while pyramide[-1].size > 8240:
    img_courante = pyramide[-1]
    img_flitrer = scipy.signal.convolve2d(img_courante, Gflitre, mode='same')
    img_reduite = decimation(img_flitrer)
    pyramide.append(img_reduite)
  
masque_actuel = np.ones(pyramide[-1].shape, dtype=bool)

for i in range(len(pyramide)):
    img_a_traiter = pyramide[-1-i] * masque_actuel
    
    Ix, Iy = flitrageCanny(img_a_traiter, sigma_G=1)
    regions, D = extraire_zones_codebarres(Ix, Iy, sigma_T)
    
    idx = len(pyramide) - 1 - i
    img_echelle = pyramide[idx]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
    f"Échelle {idx} (Facteur 2^{idx} — Résolution {img_echelle.shape[1]}x{img_echelle.shape[0]} px)",
    fontsize=13,
    fontweight='bold',
)

  # Panneau 1 : Image d'entrée après application du masque hérité
    axes[0].imshow(img_a_traiter, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("1. Image masquée à l'entrée")
    axes[0].axis('off')

  # Panneau 2 : Zones détectées à cette échelle
    axes[1].imshow(regions, cmap='gray')
    axes[1].set_title(f'2. Taches retenues ({len(D)})')
    axes[1].axis('off')

  # Panneau 3 : Image + taches en rouge + centre et droite de chaque tache
    axes[2].imshow(img_echelle, cmap='gray', vmin=0, vmax=1)

  # Calque rouge semi-transparent sur les taches détectées
    calque = np.zeros((*img_echelle.shape, 4))
    calque[regions] = [1, 0, 0, 0.35]
    axes[2].imshow(calque)

  # Tracé du centre (point jaune) et de la droite directrice (ligne verte)
    for x_c, y_c, ux, uy in D:
      x1, x2 = x_c - ux, x_c +  ux
      y1, y2 = y_c -  uy, y_c + uy

      axes[2].plot([x1, x2], [y1, y2], color='lime', linewidth=2.5)
      axes[2].plot(x_c, y_c, 'yo', markersize=6)

    axes[2].set_title('3. Centres et droites directrices')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()
  
    if i < len(pyramide) - 1:
        taille_suivante = pyramide[-i -2].shape
        masque_actuel = mettre_a_jour_masque(masque_actuel, regions, forme_cible=taille_suivante)
    
    





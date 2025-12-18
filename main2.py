"""
Script pour créer et visualiser MaSolution.vtk
Utilise les résultats des solveurs BiCGSTAB ou GMRES
"""

import numpy as np
from numpy import array, loadtxt
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

# ============================================================================
# FONCTIONS DE BASE (copiées du main)
# ============================================================================

def loadMat(nom_fichier):
    """Charge une matrice sparse depuis un fichier .dat"""
    A = loadtxt(nom_fichier)
    B = coo_matrix((A[:, 2], (array(A[:, 0] - 1, dtype='int64'),
                               array(A[:, 1] - 1, dtype='int64'))))
    return B.tocsr()


def bicgstab(A, b, x0=None, tol=1e-10, max_iter=1000):
    """Résout Ax = b avec BiCGSTAB"""
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    r = b - A.dot(x)
    r0 = r.copy()
    p = r.copy()
    k = 0
    norm_b = np.linalg.norm(b)
    rho = np.dot(r0, r)
    
    while np.linalg.norm(r) / norm_b > tol and k <= max_iter:
        v = A.dot(p)
        alpha = rho / np.dot(r0, v)
        s = r - alpha * v
        t = A.dot(s)
        omega = np.dot(t, s) / np.dot(t, t)
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho_old = rho
        rho = np.dot(r0, r)
        beta = (rho / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        k += 2
    
    return x


# ============================================================================
# CRÉATION DE LA SOLUTION
# ============================================================================

def create_solution(dt=0.01):
    """
    Crée la solution U1 en résolvant le système avec BiCGSTAB
    """
    print("="*70)
    print("CRÉATION DE LA SOLUTION")
    print("="*70)
    
    # Chargement des données
    print(f"\n1. Chargement des matrices et du vecteur initial...")
    Mh = loadMat('MhInit.dat')
    Kh = loadMat('KhInit.dat')
    U0 = loadtxt('U0_Init.dat')
    print(f"   ✓ Matrices chargées : taille {Mh.shape}")
    print(f"   ✓ Vecteur U0 chargé : taille {len(U0)}")
    
    # Construction du système
    print(f"\n2. Construction du système linéaire (dt = {dt})...")
    A = Mh + (dt / 2) * Kh
    b = (Mh - (dt / 2) * Kh).dot(U0)
    print(f"   ✓ Système construit")
    
    # Résolution
    print(f"\n3. Résolution avec BiCGSTAB...")
    U1 = bicgstab(A, b, tol=1e-8)
    print(f"   ✓ Solution calculée")
    
    return U1


def save_solution_vtk(U, output_file='MaSolution.vtk'):
    """
    Sauvegarde la solution au format VTK en utilisant save_vtk.py
    """
    print(f"\n4. Sauvegarde de la solution dans {output_file}...")
    
    try:
        # Essayer d'utiliser le fichier save_vtk.py fourni
        from save_vtk import save_vtk
        save_vtk("SolutionInit.vtk", "NumeroInit.dat", U, output_file)
        print(f"   ✓ Solution sauvegardée avec save_vtk.py")
        return True
    except (ImportError, FileNotFoundError) as e:
        print(f"   ⚠ Impossible d'utiliser save_vtk.py : {e}")
        print(f"   → Téléchargez les fichiers requis avec :")
        print(f"      wget https://www.math.u-bordeaux.fr/~durufle/SolutionInit.vtk")
        print(f"      wget https://www.math.u-bordeaux.fr/~durufle/NumeroInit.dat")
        print(f"      wget https://www.math.u-bordeaux.fr/~durufle/save_vtk.py")
        return False


# ============================================================================
# LECTURE ET VISUALISATION DU FICHIER VTK
# ============================================================================

def read_vtk_simple(filename):
    """
    Lit un fichier VTK simple (format ASCII)
    """
    print(f"\n📖 Lecture du fichier {filename}...")
    
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    points = []
    cells = []
    point_data = None
    data_name = None
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Lecture des points
        if line.startswith('POINTS'):
            n_points = int(line.split()[1])
            i += 1
            point_count = 0
            while point_count < n_points:
                coords = lines[i].strip().split()
                for j in range(0, len(coords), 3):
                    if point_count < n_points:
                        points.append([float(coords[j]), float(coords[j+1]), float(coords[j+2])])
                        point_count += 1
                i += 1
            continue
        
        # Lecture des cellules
        elif line.startswith('CELLS'):
            n_cells = int(line.split()[1])
            i += 1
            for _ in range(n_cells):
                cell_data = list(map(int, lines[i].strip().split()))
                cells.append(cell_data[1:cell_data[0]+1])
                i += 1
            continue
        
        # Lecture des données
        elif line.startswith('SCALARS'):
            data_name = line.split()[1]
            i += 2  # Sauter LOOKUP_TABLE
            values = []
            while len(values) < len(points) and i < len(lines):
                vals = lines[i].strip().split()
                values.extend([float(v) for v in vals])
                i += 1
            point_data = np.array(values[:len(points)])
            continue
        
        i += 1
    
    points = np.array(points)
    print(f"   ✓ {len(points)} points")
    print(f"   ✓ {len(cells)} cellules")
    print(f"   ✓ Données : {data_name}")
    
    return points, cells, point_data, data_name


def plot_vtk(filename, save_png=True):
    """
    Visualise un fichier VTK avec matplotlib
    """
    # Lire le fichier
    points, cells, values, data_name = read_vtk_simple(filename)
    
    # Extraire x, y
    x = points[:, 0]
    y = points[:, 1]
    
    # Créer les triangles
    triangles = []
    for cell in cells:
        if len(cell) == 3:
            triangles.append(cell)
        elif len(cell) == 4:
            triangles.append([cell[0], cell[1], cell[2]])
            triangles.append([cell[0], cell[2], cell[3]])
    
    triang = Triangulation(x, y, triangles)
    
    # Créer la figure
    plt.figure(figsize=(12, 10))
    
    # Contours remplis
    levels = 20
    tcf = plt.tricontourf(triang, values, levels=levels, cmap='jet')
    plt.tricontour(triang, values, levels=levels, colors='k', linewidths=0.5, alpha=0.3)
    
    # Barre de couleur
    cbar = plt.colorbar(tcf, label=data_name if data_name else 'Solution')
    cbar.ax.tick_params(labelsize=10)
    
    # Labels
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y', fontsize=14)
    plt.title(f'Solution : {data_name if data_name else filename}', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Sauvegarder
    if save_png:
        png_name = filename.replace('.vtk', '.png')
        plt.savefig(png_name, dpi=150, bbox_inches='tight')
        print(f"\n💾 Figure sauvegardée : {png_name}")
    
    plt.show()
    print("\n✅ Visualisation terminée")


# ============================================================================
# PROGRAMME PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CRÉATION ET VISUALISATION DE MaSolution.vtk")
    print("="*70)
    
    # Choix du pas de temps
    dt = 0.01  # Vous pouvez changer cette valeur
    
    # Créer la solution
    U1 = create_solution(dt=dt)
    
    # Sauvegarder au format VTK
    vtk_saved = save_solution_vtk(U1, 'MaSolution.vtk')
    
    # Visualiser si le fichier a été créé
    if vtk_saved:
        print("\n" + "="*70)
        print("VISUALISATION DE LA SOLUTION")
        print("="*70)
        plot_vtk('MaSolution.vtk')
    else:
        print("\n⚠ Le fichier VTK n'a pas pu être créé.")
        print("Assurez-vous d'avoir téléchargé tous les fichiers requis.")
    
    print("\n" + "="*70)
    print("FIN DU SCRIPT")
    print("="*70)
    
    # Instructions pour ParaView
    print("\n📌 Pour visualiser avec ParaView :")
    print("   paraview MaSolution.vtk")
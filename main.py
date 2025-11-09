import cv2
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

DATASET_PATH = "dataset"  
DESCRIPTORS_FILE = "descripteurs.json"  #descripteur des images
BINS = 16  # nombre de bins par canal pour l'histogramme

# couleurs du thème bleu pour l'interface
COLORS = {
    'primary': '#2C3E50',      # Bleu foncé
    'secondary': '#3498DB',    # Bleu principal
    'accent': '#2980B9',       # Bleu accent
    'light': '#ECF0F1',        # Gris très clair
    'dark': '#1A252F',         # Bleu très foncé
    'success': '#27AE60',      # Vert
    'warning': '#E67E22',      # Orange
    'danger': '#E74C3C'        # Rouge
}

# --------- fonction histobine -----------
def histobine(img, bins=BINS):
    """
    Calcule l'histogramme de couleur d'une image et le normalise
    
    Args:
        img: Image d'entrée (format OpenCV)
        bins: Nombre de bins par canal couleur
    
    Returns:
        list: Histogramme concaténé et normalisé [R, G, B]
    """
    # Calcul des histogrammes pour chaque canal
    hist_r = cv2.calcHist([img],[0],None,[bins],[0,256]).flatten()
    hist_g = cv2.calcHist([img],[1],None,[bins],[0,256]).flatten()
    hist_b = cv2.calcHist([img],[2],None,[bins],[0,256]).flatten()
    
    # Concaténation des trois canaux
    hist = np.concatenate([hist_r,hist_g,hist_b])
    hist = hist / np.sum(hist)   # Normalisation
    return hist.tolist()

# --------- mesures de similarité ---------
def swain_ballard(HQ, HI):
    """Mesure de similarité par intersection d'histogrammes"""
    return np.sum(np.minimum(HQ, HI))

def euclidean_distance(HQ, HI):
    """Distance euclidienne inversée (plus la valeur est haute, plus c'est similaire)"""
    return 1 / (1 + np.sqrt(np.sum((HQ - HI) ** 2)))

def chi_square_distance(HQ, HI):
    """Distance du chi-carré inversée"""
    return 1 / (1 + np.sum(((HQ - HI) ** 2) / (HQ + HI + 1e-10)))

def correlation_distance(HQ, HI):
    """Coefficient de corrélation normalisé entre 0 et 1"""
    corr = np.corrcoef(HQ, HI)[0, 1]
    return (corr + 1) / 2 if not np.isnan(corr) else 0.0

# --------- phase hors ligne : indexation ---------
def indexation():
    """
    Phase d'indexation : parcourt toutes les images du dataset et calcule leurs descripteurs
    Les résultats sont sauvegardés dans un fichier JSON
    """
    try:
        descriptors = {}
        total_images = 0
        
        # Parcours récursif du dossier dataset
        for root, dirs, files in os.walk(DATASET_PATH):
            for file in files:
                # Filtrage des fichiers image
                if file.lower().endswith((".jpg",".png",".jpeg",".bmp")):
                    img_path = os.path.join(root, file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Conversion en RGB et calcul du descripteur
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        desc = histobine(img, BINS)
                        # Clé : chemin relatif pour garder la structure
                        key_name = os.path.relpath(img_path, DATASET_PATH)
                        descriptors[key_name] = desc
                        total_images += 1
        
        # Sauvegarde des descripteurs dans un fichier JSON
        with open(DESCRIPTORS_FILE, "w") as f:
            json.dump(descriptors, f, indent=4)

        messagebox.showinfo("Succès", f"Indexation terminée !\n{total_images} images indexées dans descripteurs.json")
        return True
    except Exception as e:
        messagebox.showerror("Erreur", f"Erreur lors de l'indexation: {str(e)}")
        return False

# --------- SYSTEME CBIR AVEC INTERFACE MODERNE ---------
class CBIRApp:
    """
    Classe principale de l'application CBIR avec interface graphique
    """
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Système CBIR - Recherche Intelligente d'Images")
        self.root.geometry("1300x900")
        self.root.configure(bg=COLORS['light'])
        
        # Variables d'état de l'interface
        self.bins_var = tk.IntVar(value=16)
        self.color_space_var = tk.StringVar(value="RGB")
        self.distance_var = tk.StringVar(value="Swain_Ballard")
        self.query_image_path = None  # Chemin de l'image requête
        
        self.setup_ui()
        
    def setup_ui(self):
        """Initialise l'interface utilisateur"""
        # Frame principal
        main_frame = tk.Frame(self.root, bg=COLORS['light'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header avec titre
        header_frame = tk.Frame(main_frame, bg=COLORS['light'])
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(header_frame, 
                               text="🔍 SYSTÈME CBIR - RECHERCHE D'IMAGES PAR LE CONTENU",
                               font=('Arial', 18, 'bold'),
                               bg=COLORS['light'],
                               fg=COLORS['primary'])
        title_label.pack(pady=10)
        
        # Frame de contenu principal
        content_frame = tk.Frame(main_frame, bg=COLORS['light'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Panneau latéral pour les paramètres
        sidebar_frame = tk.LabelFrame(content_frame, text="⚙️ PARAMÈTRES DE RECHERCHE", 
                                      font=('Arial', 11, 'bold'),
                                      bg=COLORS['light'],
                                      fg=COLORS['primary'],
                                      padx=15, pady=15)
        sidebar_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))
        
        self.setup_sidebar(sidebar_frame)
        
        # Zone principale pour les résultats
        results_frame = tk.LabelFrame(content_frame, text="📊 RÉSULTATS DE LA RECHERCHE", 
                                      font=('Arial', 11, 'bold'),
                                      bg=COLORS['light'],
                                      fg=COLORS['primary'],
                                      padx=15, pady=15)
        results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.setup_results_area(results_frame)
        
    def setup_sidebar(self, parent):
        """Configure le panneau latéral avec les contrôles"""
        # Section configuration
        config_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        config_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Contrôle du nombre de bins
        tk.Label(config_frame, text="Nombre de bins:", 
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(10, 5))
        
        bins_combo = ttk.Combobox(config_frame, textvariable=self.bins_var, 
                                 values=[8, 16, 32], state="readonly", width=15)
        bins_combo.pack(fill=tk.X, pady=(0, 10), padx=10)
        
        # Contrôle de l'espace couleur
        tk.Label(config_frame, text="Espace couleur:", 
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(5, 5))
        
        color_combo = ttk.Combobox(config_frame, textvariable=self.color_space_var,
                                  values=["RGB", "HSV", "Lab"], state="readonly", width=15)
        color_combo.pack(fill=tk.X, pady=(0, 10), padx=10)
        
        # Contrôle de la mesure de distance
        tk.Label(config_frame, text="Mesure de distance:", 
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(5, 5))
        
        distance_combo = ttk.Combobox(config_frame, textvariable=self.distance_var,
                                     values=["Swain_Ballard", "Euclidienne", "Chi_carre", "Correlation"], 
                                     state="readonly", width=15)
        distance_combo.pack(fill=tk.X, pady=(0, 10), padx=10)
        
        # Séparateur
        separator = tk.Frame(parent, height=2, bg=COLORS['primary'])
        separator.pack(fill=tk.X, pady=15)
        
        # Section actions
        action_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        action_frame.pack(fill=tk.X)
        
        # Bouton Indexation
        index_btn = tk.Button(action_frame, text="📁 Indexation Base", 
                             command=self.run_indexation,
                             font=('Arial', 10, 'bold'),
                             bg=COLORS['secondary'],
                             fg='white',
                             relief='raised',
                             bd=1,
                             padx=10,
                             pady=8)
        index_btn.pack(fill=tk.X, pady=5, padx=5)
        # Effets de survol
        index_btn.bind("<Enter>", lambda e: index_btn.config(bg=COLORS['accent']))
        index_btn.bind("<Leave>", lambda e: index_btn.config(bg=COLORS['secondary']))
        
        # Bouton Charger Image
        load_btn = tk.Button(action_frame, text="🖼️ Charger Image Requête", 
                            command=self.load_query_image,
                            font=('Arial', 10, 'bold'),
                            bg=COLORS['secondary'],
                            fg='white',
                            relief='raised',
                            bd=1,
                            padx=10,
                            pady=8)
        load_btn.pack(fill=tk.X, pady=5, padx=5)
        load_btn.bind("<Enter>", lambda e: load_btn.config(bg=COLORS['accent']))
        load_btn.bind("<Leave>", lambda e: load_btn.config(bg=COLORS['secondary']))
        
        # Bouton Recherche
        search_btn = tk.Button(action_frame, text="🔍 Lancer la Recherche", 
                              command=self.start_search,
                              font=('Arial', 10, 'bold'),
                              bg=COLORS['secondary'],
                              fg='white',
                              relief='raised',
                              bd=1,
                              padx=10,
                              pady=8)
        search_btn.pack(fill=tk.X, pady=5, padx=5)
        search_btn.bind("<Enter>", lambda e: search_btn.config(bg=COLORS['accent']))
        search_btn.bind("<Leave>", lambda e: search_btn.config(bg=COLORS['secondary']))
        
        # Bouton Réinitialiser
        reset_btn = tk.Button(action_frame, text="🔄 Réinitialiser", 
                             command=self.reset,
                             font=('Arial', 9),
                             bg=COLORS['light'],
                             fg=COLORS['primary'],
                             relief='raised',
                             bd=1,
                             padx=10,
                             pady=6)
        reset_btn.pack(fill=tk.X, pady=5, padx=5)
        reset_btn.bind("<Enter>", lambda e: reset_btn.config(bg='#D5D8DC'))
        reset_btn.bind("<Leave>", lambda e: reset_btn.config(bg=COLORS['light']))
        
        # Section statut
        status_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        status_frame.pack(fill=tk.X, pady=(15, 0))
        
        self.status_label = tk.Label(status_frame, text="Prêt", 
                                    font=('Arial', 9), 
                                    bg='white',
                                    fg=COLORS['primary'])
        self.status_label.pack(pady=10)
        
    def setup_results_area(self, parent):
        """Configure la zone d'affichage des résultats avec défilement"""
        self.results_canvas = tk.Canvas(parent, bg='white', highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.results_canvas.yview)
        scrollable_frame = tk.Frame(self.results_canvas, bg='white')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all"))
        )
        
        self.results_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        self.results_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.results_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.results_container = scrollable_frame  # Conteneur pour les résultats
        
    def update_status(self, message, color=COLORS['primary']):
        """Met à jour le message de statut"""
        self.status_label.config(text=message, fg=color)
        self.root.update()
        
    def run_indexation(self):
        """Lance la procédure d'indexation"""
        self.update_status("Indexation en cours...", COLORS['warning'])
        success = indexation()
        if success:
            self.update_status("Indexation terminée", COLORS['success'])
        else:
            self.update_status("Erreur d'indexation", COLORS['danger'])
            
    def load_query_image(self):
        """Ouvre une boîte de dialogue pour sélectionner l'image requête"""
        file_path = filedialog.askopenfilename(
            title="Sélectionner l'image requête",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            self.query_image_path = file_path
            self.update_status(f"Image chargée: {os.path.basename(file_path)}", COLORS['success'])
            
    def start_search(self):
        """Lance la recherche d'images similaires"""
        if not self.query_image_path:
            messagebox.showerror("Erreur", "Veuillez d'abord charger une image requête")
            return
            
        if not os.path.exists(DESCRIPTORS_FILE):
            messagebox.showerror("Erreur", "Descripteurs non trouvés. Lancez d'abord l'indexation.")
            return
            
        try:
            self.update_status("Recherche en cours...", COLORS['warning'])
            
            # Récupération des paramètres utilisateur
            bins = self.bins_var.get()
            color_space = self.color_space_var.get()
            distance_metric = self.distance_var.get()
            
            # Lancement de la recherche
            results = self.perform_search(self.query_image_path, bins, color_space, distance_metric)
            
            # Affichage des résultats
            self.display_results(results)
            self.update_status("Recherche terminée", COLORS['success'])
            
        except Exception as e:
            self.update_status("Erreur de recherche", COLORS['danger'])
            messagebox.showerror("Erreur", f"Erreur lors de la recherche: {str(e)}")
    
    def perform_search(self, query_path, bins, color_space, distance_metric):
        """
        Exécute l'algorithme de recherche d'images similaires
        
        Args:
            query_path: Chemin de l'image requête
            bins: Nombre de bins pour l'histogramme
            color_space: Espace couleur à utiliser
            distance_metric: Métrique de similarité
        
        Returns:
            list: Liste triée des images similaires (chemin, score)
        """
        # Chargement de la base de descripteurs
        with open(DESCRIPTORS_FILE, "r") as f:
            base = json.load(f)

        # Chargement et prétraitement de l'image requête
        query = cv2.imread(query_path)
        if color_space == "HSV":
            query = cv2.cvtColor(query, cv2.COLOR_BGR2HSV)
        elif color_space == "Lab":
            query = cv2.cvtColor(query, cv2.COLOR_BGR2Lab)
        else:
            query = cv2.cvtColor(query, cv2.COLOR_BGR2RGB)

        # Calcul du descripteur de l'image requête
        HQ = np.array(histobine(query, bins))
        scores = []
        
        # Comparaison avec chaque image de la base
        for imgname, desc in base.items():
            HI = np.array(desc)
            
            # Application de la métrique de similarité choisie
            if distance_metric == "Swain_Ballard":
                s = swain_ballard(HQ, HI)
            elif distance_metric == "Euclidienne":
                s = euclidean_distance(HQ, HI)
            elif distance_metric == "Chi_carre":
                s = chi_square_distance(HQ, HI)
            elif distance_metric == "Correlation":
                s = correlation_distance(HQ, HI)
            else:
                s = swain_ballard(HQ, HI)  # Par défaut
                
            scores.append((imgname, s))

        # Retourne les 7 meilleurs résultats triés par score décroissant
        return sorted(scores, key=lambda x: x[1], reverse=True)[:7]
    
    def display_results(self, results):
        """Affiche les résultats de la recherche dans l'interface"""
        # Nettoyage des résultats précédents
        for widget in self.results_container.winfo_children():
            widget.destroy()
            
        if not results:
            no_results_label = tk.Label(self.results_container, text="Aucun résultat trouvé", 
                                       font=('Arial', 12), bg='white', fg=COLORS['primary'])
            no_results_label.pack(pady=50)
            return
            
        # Affichage de l'image requête
        query_frame = tk.LabelFrame(self.results_container, text="🖼️ IMAGE REQUÊTE", 
                                   font=('Arial', 11, 'bold'),
                                   bg='white', fg=COLORS['primary'])
        query_frame.pack(fill=tk.X, pady=(0, 20))
        
        try:
            # Chargement et redimensionnement de l'image requête
            query_img = Image.open(self.query_image_path)
            query_img.thumbnail((300, 300))
            query_photo = ImageTk.PhotoImage(query_img)
            
            query_label = tk.Label(query_frame, image=query_photo, bg='white')
            query_label.image = query_photo  # Garde une référence
            query_label.pack(pady=10)
            
            tk.Label(query_frame, text=f"Fichier: {os.path.basename(self.query_image_path)}",
                    font=('Arial', 9), bg='white', fg=COLORS['primary']).pack(pady=(0, 10))
                     
        except Exception as e:
            error_label = tk.Label(query_frame, text="Erreur de chargement de l'image", 
                                  font=('Arial', 10), bg='white', fg=COLORS['danger'])
            error_label.pack(pady=10)
        
        # Affichage des images similaires trouvées
        results_frame = tk.LabelFrame(self.results_container, text="📈 IMAGES SIMILAIRES TROUVÉES", 
                                     font=('Arial', 11, 'bold'),
                                     bg='white', fg=COLORS['primary'])
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Organisation des résultats en grille 3 colonnes
        row, col = 0, 0
        for i, (img_path, score) in enumerate(results):
            if i >= 7:  # Limite à 7 résultats
                break
                
            result_frame = tk.Frame(results_frame, bg='white', relief='raised', bd=1)
            result_frame.grid(row=row, column=col, padx=10, pady=10, sticky='nsew')
            
            try:
                full_path = os.path.join(DATASET_PATH, img_path)
                result_img = Image.open(full_path)
                result_img.thumbnail((200, 200))
                result_photo = ImageTk.PhotoImage(result_img)
                
                img_label = tk.Label(result_frame, image=result_photo, bg='white')
                img_label.image = result_photo  # Garde une référence
                img_label.pack(pady=5)
                
                # Affichage du score avec code couleur
                score_color = COLORS['success'] if score > 0.7 else COLORS['warning'] if score > 0.5 else COLORS['danger']
                score_label = tk.Label(result_frame, 
                                      text=f"Similarité: {score:.3f}",
                                      font=('Arial', 10, 'bold'),
                                      bg='white',
                                      fg=score_color)
                score_label.pack(pady=2)
                
                tk.Label(result_frame, 
                        text=f"{os.path.basename(img_path)}",
                        font=('Arial', 8),
                        bg='white',
                        fg=COLORS['primary']).pack(pady=2)
                         
            except Exception as e:
                error_label = tk.Label(result_frame, text="Image non trouvée", 
                                      font=('Arial', 9), bg='white', fg=COLORS['danger'])
                error_label.pack(pady=10)
            
            col += 1
            if col > 2:  # 3 colonnes maximum
                col = 0
                row += 1
        
        # Configuration de la grille pour un affichage responsive
        for i in range(row + 1):
            results_frame.grid_rowconfigure(i, weight=1)
        for j in range(3):
            results_frame.grid_columnconfigure(j, weight=1)
    
    def reset(self):
        """Réinitialise l'interface à son état initial"""
        self.query_image_path = None
        for widget in self.results_container.winfo_children():
            widget.destroy()
        self.update_status("Prêt")
        messagebox.showinfo("Réinitialisation", "Interface réinitialisée avec succès!")

# ---------------- POINT D'ENTRÉE PRINCIPAL ----------------
if __name__ == "__main__":  
    try:
        root = tk.Tk()
        app = CBIRApp(root)
        root.mainloop()
    except ImportError:
        print("❌ Tkinter n'est pas disponible. Utilisez les options 2 ou 3.") 
import cv2
import os
import json
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# ---------------- CONFIG ----------------
DATASET_PATH = "dataset"
DESCRIPTORS_FILE = "descripteurs.json"
DEFAULT_BINS = 16

# Couleurs thème
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#3498DB',
    'accent': '#2980B9',
    'light': '#ECF0F1',
    'dark': '#1A252F',
    'success': '#27AE60',
    'warning': '#E67E22',
    'danger': '#E74C3C'
}

# --------- fonction histobine (robuste) -----------
def histobine(img, bins=DEFAULT_BINS, color_space="RGB"):
    if img is None:
        raise ValueError("Image fournie à histobine est None")

    # On travaille avec des valeurs 0..255 entières
    # Si float entre 0..1 on rescale, sinon on convertit en uint8
    if img.dtype == np.float32 or img.dtype == np.float64:
        # supposer que l'image est 0..1 -> échelle 0..255
        img_proc = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_proc = img.astype(np.uint8)
    if img_proc.ndim != 3 or img_proc.shape[2] < 3:
        raise ValueError("L'image doit être couleur (au moins 3 canaux).")

    # On extrait canaux dans l'ordre (0,1,2)
    c0 = img_proc[:, :, 0].ravel().astype(np.int32)
    c1 = img_proc[:, :, 1].ravel().astype(np.int32)
    c2 = img_proc[:, :, 2].ravel().astype(np.int32)

    # Binning manuel -> s'assure que 0..255 mappe en bins
    # Map 0..255 -> 0..(bins-1) via floor(value * (bins-1)/255)
    scale = (bins - 1) / 255.0 if bins > 1 else 0.0
    s0 = np.floor(c0 * scale).astype(int).clip(0, bins - 1)
    s1 = np.floor(c1 * scale).astype(int).clip(0, bins - 1)
    s2 = np.floor(c2 * scale).astype(int).clip(0, bins - 1)

    hist0 = np.bincount(s0, minlength=bins).astype(np.float64)
    hist1 = np.bincount(s1, minlength=bins).astype(np.float64)
    hist2 = np.bincount(s2, minlength=bins).astype(np.float64)

    hist = np.concatenate([hist0, hist1, hist2])

    total = hist.sum()
    if total > 0:
        hist /= float(total)

    return hist

# --------- mesures de similarité ---------
def swain_ballard(HQ, HI):
    HQ = np.asarray(HQ, dtype=np.float64)
    HI = np.asarray(HI, dtype=np.float64)
    return float(np.sum(np.minimum(HQ, HI)))

def euclidean_distance(HQ, HI):
    HQ = np.asarray(HQ, dtype=np.float64)
    HI = np.asarray(HI, dtype=np.float64)
    return float(1.0 / (1.0 + np.sqrt(np.sum((HQ - HI) ** 2))))

def chi_square_distance(HQ, HI):
    HQ = np.asarray(HQ, dtype=np.float64)
    HI = np.asarray(HI, dtype=np.float64)
    # ajouter petit epsilon pour éviter division par 0
    denom = HQ + HI + 1e-10
    return float(1.0 / (1.0 + np.sum(((HQ - HI) ** 2) / denom)))

def correlation_distance(HQ, HI):
    HQ = np.asarray(HQ, dtype=np.float64)
    HI = np.asarray(HI, dtype=np.float64)
    # si vecteurs constants, corrcoef renvoie nan -> gérer
    if np.allclose(HQ, HQ[0]) or np.allclose(HI, HI[0]):
        return 0.0
    corr = np.corrcoef(HQ, HI)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float((corr + 1.0) / 2.0)

# --------- indexation (maintenant prend bins et color_space) ---------
def indexation(bins=DEFAULT_BINS, color_space="RGB"):
    """
    Indexe le dossier DATASET_PATH et écrit DESCRIPTORS_FILE
    Format JSON:
    {
        "__meta__": {"bins": bins, "color_space": color_space},
        "images": { "relative/path.jpg": [desc list], ... }
    }
    """
    try:
        descriptors = {}
        total_images = 0

        if not os.path.isdir(DATASET_PATH):
            raise FileNotFoundError(f" dossier dataset introuvable: {DATASET_PATH}")

        for root, _, files in os.walk(DATASET_PATH):
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    img_path = os.path.join(root, file)
                    img_bgr = cv2.imread(img_path)
                    if img_bgr is None:
                        continue

                    # Convertir en l'espace demandé avant extraction
                    if color_space == "HSV":
                        img_cs = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                    elif color_space == "Lab":
                        img_cs = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
                    else:
                        # On convertit en RGB pour être consistant (histobine attend l'ordre du color_space)
                        img_cs = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                    desc = histobine(img_cs, bins=bins, color_space=color_space)
                    key_name = os.path.relpath(img_path, DATASET_PATH)
                    descriptors[key_name] = desc.tolist()
                    total_images += 1

        # Préparer structure JSON
        out = {
            "__meta__": {"bins": int(bins), "color_space": str(color_space)},
            "images": descriptors
        }

        with open(DESCRIPTORS_FILE, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=4, ensure_ascii=False)

        return True, total_images
    except Exception as e:
        return False, str(e)

# --------- CLASS CBIRApp (interface) -----------
class CBIRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Système CBIR - Recherche d'images")
        self.root.geometry("1300x900")
        self.root.configure(bg=COLORS['light'])

        self.bins_var = tk.IntVar(value=DEFAULT_BINS)
        self.color_space_var = tk.StringVar(value="RGB")
        self.distance_var = tk.StringVar(value="Swain_Ballard")
        self.query_image_path = None

        self.setup_ui()

    def setup_ui(self):
        main_frame = tk.Frame(self.root, bg=COLORS['light'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        header_frame = tk.Frame(main_frame, bg=COLORS['light'])
        header_frame.pack(fill=tk.X, pady=(0, 20))

        title_label = tk.Label(header_frame,
                               text="🔍 SYSTÈME CBIR - RECHERCHE D'IMAGES PAR LE CONTENU",
                               font=('Arial', 18, 'bold'),
                               bg=COLORS['light'],
                               fg=COLORS['primary'])
        title_label.pack(pady=10)

        content_frame = tk.Frame(main_frame, bg=COLORS['light'])
        content_frame.pack(fill=tk.BOTH, expand=True)

        sidebar_frame = tk.LabelFrame(content_frame, text="⚙️ PARAMÈTRES DE RECHERCHE",
                                      font=('Arial', 11, 'bold'),
                                      bg=COLORS['light'],
                                      fg=COLORS['primary'],
                                      padx=15, pady=15)
        sidebar_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))

        self.setup_sidebar(sidebar_frame)

        results_frame = tk.LabelFrame(content_frame, text="📊 RÉSULTATS DE LA RECHERCHE",
                                      font=('Arial', 11, 'bold'),
                                      bg=COLORS['light'],
                                      fg=COLORS['primary'],
                                      padx=15, pady=15)
        results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.setup_results_area(results_frame)

    def setup_sidebar(self, parent):
        config_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        config_frame.pack(fill=tk.X, pady=(0, 15))

        tk.Label(config_frame, text="Nombre de bins:",
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(10, 5))

        bins_combo = ttk.Combobox(config_frame, textvariable=self.bins_var,
                                  values=[8, 16, 32], state="readonly", width=15)
        bins_combo.pack(fill=tk.X, pady=(0, 10), padx=10)

        tk.Label(config_frame, text="Espace couleur:",
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(5, 5))

        color_combo = ttk.Combobox(config_frame, textvariable=self.color_space_var,
                                   values=["RGB", "HSV", "Lab"], state="readonly", width=15)
        color_combo.pack(fill=tk.X, pady=(0, 10), padx=10)

        tk.Label(config_frame, text="Mesure de distance:",
                 font=('Arial', 10, 'bold'), bg='white', fg=COLORS['primary']).pack(anchor=tk.W, pady=(5, 5))

        distance_combo = ttk.Combobox(config_frame, textvariable=self.distance_var,
                                      values=["Swain_Ballard", "Euclidienne", "Chi_carre", "Correlation"],
                                      state="readonly", width=15)
        distance_combo.pack(fill=tk.X, pady=(0, 10), padx=10)

        separator = tk.Frame(parent, height=2, bg=COLORS['primary'])
        separator.pack(fill=tk.X, pady=15)

        action_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        action_frame.pack(fill=tk.X)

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
        index_btn.bind("<Enter>", lambda e: index_btn.config(bg=COLORS['accent']))
        index_btn.bind("<Leave>", lambda e: index_btn.config(bg=COLORS['secondary']))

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

        status_frame = tk.Frame(parent, bg='white', relief='raised', bd=1)
        status_frame.pack(fill=tk.X, pady=(15, 0))

        self.status_label = tk.Label(status_frame, text="Prêt",
                                     font=('Arial', 9),
                                     bg='white',
                                     fg=COLORS['primary'])
        self.status_label.pack(pady=10)

    def setup_results_area(self, parent):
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

        self.results_container = scrollable_frame

    def update_status(self, message, color=COLORS['primary']):
        self.status_label.config(text=message, fg=color)
        self.root.update_idletasks()

    def run_indexation(self):
        bins = int(self.bins_var.get())
        color_space = self.color_space_var.get()
        self.update_status("Indexation en cours...", COLORS['warning'])
        ok, info = indexation(bins=bins, color_space=color_space)
        if ok:
            self.update_status(f"Indexation terminée ({info} images)", COLORS['success'])
            messagebox.showinfo("Succès", f"Indexation terminée !\n{info} images indexées.")
        else:
            self.update_status("Erreur d'indexation", COLORS['danger'])
            messagebox.showerror("Erreur", f"Erreur lors de l'indexation: {info}")

    def load_query_image(self):
        file_path = filedialog.askopenfilename(
            title="Sélectionner l'image requête",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.query_image_path = file_path
            self.update_status(f"Image chargée: {os.path.basename(file_path)}", COLORS['success'])

    def start_search(self):
        if not self.query_image_path:
            messagebox.showerror("Erreur", "Veuillez d'abord charger une image requête")
            return
        if not os.path.exists(DESCRIPTORS_FILE):
            messagebox.showerror("Erreur", "Descripteurs non trouvés. Lancez d'abord l'indexation.")
            return
        self.update_status("Recherche en cours...", COLORS['warning'])
        bins = int(self.bins_var.get())
        color_space = self.color_space_var.get()
        distance_metric = self.distance_var.get()

        results = self.perform_search(self.query_image_path, bins, color_space, distance_metric)
        self.display_results(results)
        self.update_status("Recherche terminée", COLORS['success'])

    def perform_search(self, query_path, bins, color_space, distance_metric):
        # Chargement des descripteurs et métadonnées
        with open(DESCRIPTORS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data.get("__meta__", {})
        base_images = data.get("images", {})

        # Vérifier compatibilité bins / color_space
        meta_bins = int(meta.get("bins", -1))
        meta_cs = meta.get("color_space", None)
        if meta and (meta_bins != bins or meta_cs != color_space):
            messagebox.showerror(
                "Incompatibilité",
                f"Les descripteurs existants ont bins={meta_bins}, color_space={meta_cs}.\n"
                f"Veuillez ré-indexer avec bins={bins}, color_space={color_space} pour continuer."
            )
            return []

        # Chargement de l'image requête
        query_bgr = cv2.imread(query_path)
        if query_bgr is None:
            messagebox.showerror("Erreur", "Impossible de charger l'image requête.")
            return []

        # Convertir query_bgr vers l'espace demandé (et dans l'ordre attendu par histobine)
        if color_space == "HSV":
            query_cs = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2HSV)
        elif color_space == "Lab":
            query_cs = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2Lab)
        else:
            query_cs = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)

        HQ = histobine(query_cs, bins=bins, color_space=color_space)

        scores = []
        for imgname, desc_list in base_images.items():
            HI = np.asarray(desc_list, dtype=np.float64)
            if distance_metric == "Swain_Ballard":
                s = swain_ballard(HQ, HI)
            elif distance_metric == "Euclidienne":
                s = euclidean_distance(HQ, HI)
            elif distance_metric == "Chi_carre":
                s = chi_square_distance(HQ, HI)
            elif distance_metric == "Correlation":
                s = correlation_distance(HQ, HI)
            else:
                s = swain_ballard(HQ, HI)
            scores.append((imgname, s))

        return sorted(scores, key=lambda x: x[1], reverse=True)[:7]

    def display_results(self, results):
        # Nettoyage
        for widget in self.results_container.winfo_children():
            widget.destroy()

        if not results:
            no_results_label = tk.Label(self.results_container, text="Aucun résultat trouvé",
                                       font=('Arial', 12), bg='white', fg=COLORS['primary'])
            no_results_label.pack(pady=50)
            return

        # Affichage image requête
        query_frame = tk.LabelFrame(self.results_container, text="🖼️ IMAGE REQUÊTE",
                                   font=('Arial', 11, 'bold'),
                                   bg='white', fg=COLORS['primary'])
        query_frame.pack(fill=tk.X, pady=(0, 20))

        try:
            query_img = Image.open(self.query_image_path).convert("RGB")
            query_img.thumbnail((300, 300))
            query_photo = ImageTk.PhotoImage(query_img)

            query_label = tk.Label(query_frame, image=query_photo, bg='white')
            query_label.image = query_photo
            query_label.pack(pady=10)

            tk.Label(query_frame, text=f"Fichier: {os.path.basename(self.query_image_path)}",
                     font=('Arial', 9), bg='white', fg=COLORS['primary']).pack(pady=(0, 10))
        except Exception:
            error_label = tk.Label(query_frame, text="Erreur de chargement de l'image",
                                   font=('Arial', 10), bg='white', fg=COLORS['danger'])
            error_label.pack(pady=10)

        results_frame = tk.LabelFrame(self.results_container, text="📈 IMAGES SIMILAIRES TROUVÉES",
                                     font=('Arial', 11, 'bold'),
                                     bg='white', fg=COLORS['primary'])
        results_frame.pack(fill=tk.BOTH, expand=True)

        row, col = 0, 0
        for i, (img_path, score) in enumerate(results):
            if i >= 7:
                break
            result_frame = tk.Frame(results_frame, bg='white', relief='raised', bd=1)
            result_frame.grid(row=row, column=col, padx=10, pady=10, sticky='nsew')

            try:
                full_path = os.path.join(DATASET_PATH, img_path)
                if not os.path.exists(full_path):
                    raise FileNotFoundError(full_path)

                result_img = Image.open(full_path).convert("RGB")
                result_img.thumbnail((200, 200))
                result_photo = ImageTk.PhotoImage(result_img)

                img_label = tk.Label(result_frame, image=result_photo, bg='white')
                img_label.image = result_photo
                img_label.pack(pady=5)

                # couleur du score
                score_color = (COLORS['success'] if score > 0.7
                               else COLORS['warning'] if score > 0.5
                               else COLORS['danger'])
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
            except Exception:
                error_label = tk.Label(result_frame, text="Image non trouvée",
                                       font=('Arial', 9), bg='white', fg=COLORS['danger'])
                error_label.pack(pady=10)

            col += 1
            if col > 2:
                col = 0
                row += 1

        for i in range(row + 1):
            results_frame.grid_rowconfigure(i, weight=1)
        for j in range(3):
            results_frame.grid_columnconfigure(j, weight=1)

    def reset(self):
        self.query_image_path = None
        for widget in self.results_container.winfo_children():
            widget.destroy()
        self.update_status("Prêt")
        messagebox.showinfo("Réinitialisation", "Interface réinitialisée avec succès!")

# ---------------- POINT D'ENTRÉE ----------------
if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = CBIRApp(root)
        root.mainloop()
    except Exception as e:
        print("Erreur lors de l'exécution de l'interface :", e)

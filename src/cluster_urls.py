import json
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATA (UPDATE: Termasuk Noise)
# ==========================================
def load_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    urls = []
    titles = []
    sources = [] # Untuk melacak asal url (SearchQuery vs Organic)

    if isinstance(data, dict):
        data = [data]
        
    for entry in data:
        # 1. Ambil URL Noise (dari searchQuery)
        if 'searchQuery' in entry and 'url' in entry['searchQuery']:
            urls.append(entry['searchQuery']['url'])
            titles.append("Google Search Query")
            sources.append("noise_source")

        # 2. Ambil URL Hotel (dari organicResults)
        for result in entry.get('organicResults', []):
            if 'url' in result:
                urls.append(result['url'])
                titles.append(result.get('title', ''))
                sources.append("organic_result")
                
    return pd.DataFrame({'url': urls, 'title': titles, 'source': sources})

# ==========================================
# 2. PREPROCESSING (UPDATE: Masking Kota)
# ==========================================
def preprocess_url(url_string):
    # STEP A: Identifikasi Noise Ekstrim (Google)
    if "google.co" in url_string or "search?" in url_string:
        return "NOISE_PATTERN google search"

    # STEP B: Hapus Domain Traveloka agar fokus ke path
    path = url_string.replace('https://www.traveloka.com/id-id/hotel/indonesia/city/', '')
    
    # STEP C: MASKING KOTA (PENTING!)
    # Kita ubah "raja-ampat-regency-107217" menjadi "GENERIC_CITY"
    # Regex ini mencari pola apapun sebelum tanda slash '/' pertama atau akhir string
    path = re.sub(r'^[\w-]+(\d+)?', 'GENERIC_CITY', path)
    
    # STEP D: Bersihkan simbol sisa
    clean = re.sub(r'[\/\-\.]+', ' ', path)
    
    return clean.strip()

# ==========================================
# 3. CLUSTERING ENGINE
# ==========================================
def run_clustering(df, n_clusters=3):
    # Terapkan preprocessing
    df['clean_text'] = df['url'].apply(preprocess_url)
    
    # Debug: Lihat hasil masking (untuk memastikan kota sudah hilang)
    print("\n[DEBUG] Contoh hasil preprocessing (Masking):")
    print(df[['url', 'clean_text']].head(3))
    print("-" * 30)

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['clean_text'])
    
    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(X)
    
    df['cluster'] = kmeans.labels_
    return df, X, kmeans, vectorizer

# ==========================================
# 4. VISUALISASI
# ==========================================
def plot_clusters(X, labels, save_path):
    pca = PCA(n_components=2)
    scatter_plot_points = pca.fit_transform(X.toarray())
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        x=scatter_plot_points[:, 0], 
        y=scatter_plot_points[:, 1], 
        hue=labels, 
        palette='deep',
        s=100
    )
    plt.title('Clustering URL: Base vs Filter vs Noise')
    plt.legend(title='Cluster ID')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    print(f"[INFO] Plot tersimpan di: {save_path}")

# ==========================================
# 5. FUNGSI EVALUASI KUANTITATIF
# ==========================================
def evaluate_model(X, labels):
    """
    Menghitung seberapa bagus pemisahan cluster.
    """
    score = silhouette_score(X, labels)
    print("\n=== EVALUASI MODEL (SILHOUETTE SCORE) ===")
    print(f"Skor: {score:.4f}")
    
    # Interpretasi sederhana untuk user
    if score > 0.7:
        print("-> Status: SANGAT BAGUS. Pola URL terpisah dengan tegas.")
    elif score > 0.5:
        print("-> Status: BAGUS. Ada sedikit kemiripan tapi masih aman.")
    else:
        print("-> Status: BURUK. Algoritma bingung membedakan URL.")
        
    return score

# ==========================================
# MAIN EXECUTION (UPDATE)
# ==========================================
if __name__ == "__main__":
    input_file = 'data/raw/lokasi_traveloka.json' 
    
    print("[*] Memproses Data...")
    try:
        # 1. Load & Cluster
        df = load_data(input_file)
        df_result, matrix_X, model, vec = run_clustering(df, n_clusters=3)
        
        # 2. Tampilkan Hasil Manual
        print("\n=== HASIL CLUSTERING ===")
        for i in range(3):
            cluster_data = df_result[df_result['cluster'] == i]
            centroid = model.cluster_centers_[i]
            top_terms_idx = centroid.argsort()[::-1][:3]
            top_terms = [vec.get_feature_names_out()[ind] for ind in top_terms_idx]
            
            print(f"\nCLUSTER {i} (Total: {len(cluster_data)} URL)")
            print(f"Fitur Dominan: {top_terms}")
            print(f"Contoh: {cluster_data['url'].iloc[0][:60]}...")

        # 3. EVALUASI SKOR (PANGGIL FUNGSI BARU DI SINI)
        evaluate_model(matrix_X, df_result['cluster'])
        
        # 4. Simpan & Plot
        df_result.to_csv('data/output/hasil_clustering_final.csv', index=False)
        plot_clusters(matrix_X, df_result['cluster'], 'data/output/cluster_plot.png')
        
    except FileNotFoundError:
        print("[-] File tidak ditemukan.")
    except ValueError as e:
        print(f"[-] Error: {e}. (Mungkin data terlalu sedikit untuk evaluasi)")
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# =========================================================================
# BAGIAN 1: ANALISIS REGRESI (KODE PERTAMA)
# =========================================================================

# 1. Membaca dataset
try:
    df = pd.read_csv('ds_salaries.csv')
    print("Dataset berhasil dimuat!")
except FileNotFoundError:
    print("File 'ds_salaries.csv' tidak ditemukan. Pastikan file berada di folder yang sama.")
    exit()

# 2. Pembersihan & Pemilihan Kolom
kolom_pilihan = ['experience_level', 'remote_ratio', 'company_size', 'salary_in_usd']
df_regresi = df[kolom_pilihan].dropna()

# 3. Mengubah Variabel Kategori menjadi Angka (Dummy Encoding)
df_encoded = pd.get_dummies(df_regresi, columns=['experience_level', 'company_size'], drop_first=True)

# 4. Menentukan Variabel Dependen (Y) dan Independen (X)
Y = df_encoded['salary_in_usd']
X = df_encoded.drop(columns=['salary_in_usd'])
X = X.astype(float)
X = sm.add_constant(X)

# 5. Melatih Model Regresi
model = sm.OLS(Y, X).fit()

# 6. Menampilkan Hasil Output Ringkasan
print("\n" + "="*50)
print("          HASIL ANALISIS REGRESI LINEAR BERGANDA          ")
print("="*50)
print(model.summary())


# =========================================================================
# BAGIAN 2: VISUALISASI DATA (KODE KEDUA)
# =========================================================================

# Atur gaya visualisasi
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# Menghitung Nilai Prediksi Gaji (Y_pred)
Y_pred = model.predict(X)

# Buat tempat untuk 2 grafik berdampingan
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- GRAFIK 1: Aktual vs Hasil Prediksi ---
sample_idx = np.random.choice(df_encoded.index, size=500, replace=False)
Y_sample = Y.loc[sample_idx]
Y_pred_sample = Y_pred.loc[sample_idx]

sns.scatterplot(x=Y_sample, y=Y_pred_sample, alpha=0.6, ax=axes[0], color='teal')
axes[0].plot([Y.min(), Y.max()], [Y.min(), Y.max()], color='red', linestyle='--', linewidth=2, label='Prediksi Sempurna')

axes[0].set_title('Nilai Aktual vs Nilai Prediksi Gaji (Sampel 500 Data)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Gaji Aktual (USD)', fontsize=10)
axes[0].set_ylabel('Gaji Hasil Prediksi Model (USD)', fontsize=10)
axes[0].legend()

# --- GRAFIK 2: Pengaruh Koefisien Variabel ---
efek_variabel = model.params.drop('const').sort_values()
colors = ['crimson' if x < 0 else 'dodgerblue' for x in efek_variabel.values]

efek_variabel.plot(kind='barh', ax=axes[1], color=colors)
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=1)

axes[1].set_title('Besar & Arah Pengaruh Variabel Terhadap Gaji', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Nilai Koefisien (USD)', fontsize=10)
axes[1].set_ylabel('Variabel Parameter (X)', fontsize=10)

plt.tight_layout()
plt.show()
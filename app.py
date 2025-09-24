import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import streamlit as st

# 1. Load Data
print("1. Load Data".center(75, "-"))
data = pd.read_csv('Iris.csv')
print("Data Awal:")
print(data.head())
print("\nInfo Dataset:")
print(data.info())
print("\nDistribusi Target (Species):")
print(data['Species'].value_counts())

# 2. Preprocessing
print("\n2. Preprocessing".center(75, "-"))
X = data.drop(['Id', 'Species'], axis=1)
y = data['Species']
print("Fitur (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())

# 3. Split Train/Test
print("\n3. Split Train/Test".center(75, "-"))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Jumlah Data Train:", len(X_train))
print("Jumlah Data Test:", len(X_test))

# 4. Train Decision Tree
print("\n4. Train Decision Tree".center(75, "-"))
model = DecisionTreeClassifier(random_state=42, max_depth=5)
model.fit(X_train, y_train)
print("Model Decision Tree berhasil dibuat.")

# 5. Evaluasi
print("\n5. Evaluasi".center(75, "-"))
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Akurasi Model: {:.2f}%".format(accuracy * 100))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Visualisasi
print("\n6. Visualisasi".center(75, "-"))
plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree')
plt.savefig('decision_tree.png')
print("Gambar decision tree disimpan di: decision_tree.png")

# 7. Confusion Matrix
print("\n7. Confusion Matrix".center(75, "-"))
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
print("Gambar confusion matrix disimpan di: confusion_matrix.png")

# 8. Prediksi Manual
print("\n8. Prediksi Manual".center(75, "-"))
input_data = {
    'SepalLengthCm': 5.1,
    'SepalWidthCm': 3.5,
    'PetalLengthCm': 1.4,
    'PetalWidthCm': 0.2
}
input_df = pd.DataFrame([input_data])
prediksi = model.predict(input_df)[0]
print("Prediksi Manual: Species prediksi:", prediksi)

# 9-12. Streamlit App (UI/UX) - Enhanced with better styling and layout
print("\n9-12. Streamlit App".center(75, "-"))

# Custom CSS for better styling with proper font visibility
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #fff5f8 0%, #ffe0e6 50%, #fff5f8 100%) !important;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        color: #e91e63 !important;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(233, 30, 99, 0.2);
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.3rem;
        color: #666 !important;
        margin-bottom: 2rem;
        font-weight: 500;
        font-style: italic;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #e91e63 0%, #f06292 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 4px 15px rgba(233, 30, 99, 0.3);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .metric-card h3 {
        color: white !important;
        font-size: 1rem;
        margin-bottom: 0.5rem;
        font-weight: 500;
    }
    
    .metric-card h2 {
        color: white !important;
        font-size: 2.2rem;
        font-weight: bold;
        margin: 0;
    }
    
    .input-section-title {
        color: #e91e63 !important;
        font-size: 2rem !important;
        font-weight: bold !important;
        text-align: center;
        margin: 2rem 0 1.5rem 0 !important;
        text-shadow: 0 2px 4px rgba(233, 30, 99, 0.1);
    }
    
    .input-group {
        background: linear-gradient(135deg, #fce4ec 0%, #f8bbd9 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border: 2px solid #f48fb1;
        box-shadow: 0 4px 15px rgba(233, 30, 99, 0.1);
    }
    
    .input-group h3 {
        color: #ad1457 !important;
        font-size: 1.3rem !important;
        font-weight: bold !important;
        margin-bottom: 1rem !important;
        text-align: center;
    }
    
    .prediction-result {
        background: linear-gradient(135deg, #e91e63 0%, #ad1457 100%);
        padding: 1.5rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin: 1.5rem 0;
        box-shadow: 0 6px 25px rgba(233, 30, 99, 0.4);
        animation: pulse 2s infinite;
        max-width: 400px;
        margin-left: auto;
        margin-right: auto;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 6px 25px rgba(233, 30, 99, 0.4); }
        50% { box-shadow: 0 6px 25px rgba(233, 30, 99, 0.6); }
        100% { box-shadow: 0 6px 25px rgba(233, 30, 99, 0.4); }
    }
    
    .prediction-result h2 {
        color: white !important;
        font-size: 1.3rem !important;
        margin: 0.3rem 0;
    }
    
    .prediction-result h1 {
        color: white !important;
        font-size: 1.8rem !important;
        margin: 0.3rem 0;
    }
    
    .species-info {
        background: linear-gradient(135deg, #fff 0%, #fce4ec 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border: 2px solid #f8bbd9;
    }
    
    .species-info h4, .species-info p, .species-info li {
        color: #333 !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #e91e63 0%, #ad1457 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.8rem 2rem !important;
        border-radius: 50px !important;
        font-size: 1.1rem !important;
        font-weight: bold !important;
        width: 100 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 6px 20px rgba(233, 30, 99, 0.3) !important;
        white-space: nowrap !important;
        height: auto !important;
        min-height: 3rem !important;
        max-height: 3.5rem !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 8px 25px rgba(233, 30, 99, 0.5) !important;
    }
    
    .stMarkdown, .stText, p, span, div {
        color: #333 !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #e91e63 !important;
        font-weight: 600 !important;
    }
    
    .stNumberInput label {
        color: #ad1457 !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    
    .stNumberInput input {
        border: 2px solid #f48fb1 !important;
        border-radius: 10px !important;
        padding: 0.5rem !important;
        font-size: 1rem !important;
    }
    
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #e91e63 0%, #f06292 100%) !important;
        color: white !important;
        border-radius: 15px !important;
        font-weight: bold !important;
        padding: 1rem !important;
    }
    
    .streamlit-expanderContent {
        background: white !important;
        border-radius: 0 0 15px 15px !important;
        border: 2px solid #f8bbd9 !important;
        border-top: none !important;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #e3f2fd 0%, #fce4ec 100%) !important;
        border-left: 5px solid #e91e63 !important;
        border-radius: 10px !important;
        color: #333 !important;
    }
    
    .stInfo p {
        color: #333 !important;
        font-weight: 500 !important;
    }
    
    .footer-container {
        background: white;
        padding: 2rem;
        border-radius: 20px;
        margin-top: 3rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(233, 30, 99, 0.1);
        border: 2px solid #f8bbd9;
    }
    
    .footer-container p {
        color: #555 !important;
        font-weight: 500;
        margin: 0.5rem 0;
    }
    
    hr {
        border: none !important;
        height: 3px !important;
        background: linear-gradient(135deg, #f8bbd9 0%, #e91e63 50%, #f8bbd9 100%) !important;
        border-radius: 2px !important;
        margin: 2rem 0 !important;
    }
    
    .flower-decoration {
        text-align: center;
        font-size: 2rem;
        margin: 1rem 0;
        animation: float 3s ease-in-out infinite;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
</style>
""", unsafe_allow_html=True)

# Header Section
st.markdown('<h1 class="main-header">🌸 Iris Species Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Prediksi spesies bunga Iris berdasarkan ukuran sepal dan petal menggunakan Machine Learning</p>', unsafe_allow_html=True)

# Decorative flowers
st.markdown('<div class="flower-decoration">🌺 🌸 🌷 🌺 🌸</div>', unsafe_allow_html=True)

# Metrics Section - Direct columns without container
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f'<div class="metric-card"><h3>🎯 Akurasi Model</h3><h2>{accuracy*100:.1f}%</h2></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><h3>📚 Data Training</h3><h2>{len(X_train)}</h2></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><h3>🧪 Data Testing</h3><h2>{len(X_test)}</h2></div>', unsafe_allow_html=True)

st.markdown("---")

with st.expander("📖 Tentang Iris Dataset", expanded=False):
    st.markdown("""
    <div class="species-info">
    <h4>🌺 Spesies Iris yang Dapat Diprediksi:</h4>
    <ul>
        <li><strong>🌺 Iris-setosa</strong> - Memiliki petal yang lebih kecil dan sepal yang lebar</li>
        <li><strong>🌸 Iris-versicolor</strong> - Ukuran sedang dengan karakteristik seimbang</li>
        <li><strong>🌷 Iris-virginica</strong> - Memiliki petal yang paling besar dan panjang</li>
    </ul>
    <p><strong>📊 Fitur yang digunakan:</strong> Panjang Sepal, Lebar Sepal, Panjang Petal, Lebar Petal</p>
    <p><strong>🤖 Algoritma:</strong> Decision Tree Classifier dengan akurasi {:.1f}%</p>
    </div>
    """.format(accuracy*100), unsafe_allow_html=True)

# Input Section
st.markdown('<h2 class="input-section-title">📊 Masukkan Ukuran Bunga Iris</h2>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%); 
                padding: 1.5rem; border-radius: 15px; text-align: center; 
                border: 2px solid #81c784; margin-bottom: 1rem;">
        <h3 style="color: #2e7d32 !important; margin-bottom: 1rem;">🌿 Tentang Sepal</h3>
        <p style="color: #388e3c !important; font-size: 0.9rem; margin: 0;">
            Sepal adalah bagian kelopak bunga yang melindungi mahkota bunga. 
            Biasanya berwarna hijau dan terletak di bagian luar bunga.
        </p>
    </div>
    """, unsafe_allow_html=True)
    sepal_length = st.number_input(
        '📏 Panjang Sepal (cm)', 
        min_value=0.0, 
        max_value=10.0, 
        value=5.0, 
        step=0.1,
        help="Panjang kelopak bunga dalam sentimeter (biasanya 4.0-8.0 cm)"
    )
    sepal_width = st.number_input(
        '📐 Lebar Sepal (cm)', 
        min_value=0.0, 
        max_value=10.0, 
        value=3.0, 
        step=0.1,
        help="Lebar kelopak bunga dalam sentimeter (biasanya 2.0-4.5 cm)"
    )

with col2:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #fce4ec 0%, #f8bbd9 100%); 
                padding: 1.5rem; border-radius: 15px; text-align: center; 
                border: 2px solid #f48fb1; margin-bottom: 1rem;">
        <h3 style="color: #c2185b !important; margin-bottom: 1rem;">🌸 Tentang Petal</h3>
        <p style="color: #e91e63 !important; font-size: 0.9rem; margin: 0;">
            Petal adalah mahkota bunga yang berwarna-warni dan menarik. 
            Bagian ini yang membuat bunga terlihat indah dan menarik serangga.
        </p>
    </div>
    """, unsafe_allow_html=True)
    petal_length = st.number_input(
        '📏 Panjang Petal (cm)', 
        min_value=0.0, 
        max_value=10.0, 
        value=1.0, 
        step=0.1,
        help="Panjang mahkota bunga dalam sentimeter (biasanya 1.0-7.0 cm)"
    )
    petal_width = st.number_input(
        '📐 Lebar Petal (cm)', 
        min_value=0.0, 
        max_value=10.0, 
        value=0.2, 
        step=0.1,
        help="Lebar mahkota bunga dalam sentimeter (biasanya 0.1-2.5 cm)"
    )

st.markdown("---")
col1, col2, col3 = st.columns([2, 2, 2])
with col2:
    predict_button = st.button('🔮 Prediksi Spesies Iris')

if predict_button:
    input_dict = {
        'SepalLengthCm': sepal_length,
        'SepalWidthCm': sepal_width,
        'PetalLengthCm': petal_length,
        'PetalWidthCm': petal_width
    }
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[list(X.columns)]  # Ensure column order matches training
    prediction = model.predict(input_df)[0]
    
    species_emoji = {
        'Iris-setosa': '🌺',
        'Iris-versicolor': '🌸', 
        'Iris-virginica': '🌷'
    }
    
    st.markdown(f"""
    <div class="prediction-result">
        <h2>✨ Hasil Prediksi ✨</h2>
        <h1>{species_emoji.get(prediction, '🌸')} {prediction}</h1>
    </div>
    """, unsafe_allow_html=True)
    
    species_info = {
        'Iris-setosa': 'Spesies dengan petal terkecil, mudah dibedakan dari yang lain. Biasanya ditemukan di daerah beriklim dingin.',
        'Iris-versicolor': 'Spesies dengan ukuran sedang, memiliki karakteristik seimbang. Sering ditemukan di daerah beriklim sedang.',
        'Iris-virginica': 'Spesies dengan petal terbesar dan paling panjang. Umumnya tumbuh di daerah yang lebih hangat.'
    }
    
    st.info(f"ℹ️ **Informasi Spesies:** {species_info.get(prediction, 'Spesies Iris yang diprediksi.')}")
    st.balloons()

st.markdown("---")
st.markdown("""
<div class="footer-container">
    <p>🤖 <strong>Dibuat dengan Machine Learning menggunakan Decision Tree Algorithm</strong></p>
    <p>📊 Dataset: Iris Flower Classification | 🎯 Akurasi: {:.1f}% | 🌸 3 Spesies Iris</p>
    <p>💡 Masukkan ukuran sepal dan petal untuk mendapatkan prediksi spesies yang akurat!</p>
</div>
""".format(accuracy*100), unsafe_allow_html=True)

print("\nSelesai. Jalankan dengan 'python3 -m streamlit run app.py' untuk melihat UI.")
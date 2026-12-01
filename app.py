import streamlit as st
import numpy as np
import librosa
import librosa.display
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import io

# 1. Налаштування сторінки Streamlit
st.set_page_config(
    page_title="GenreLab — AI Music Classifier",
    page_icon="🎵",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. Кастомні UI/UX стилі (CSS)
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Загальні налаштування фону та шрифтів */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #e2e8f0;
}

.stApp {
    background: radial-gradient(circle at 50% -20%, #201335 0%, #0d0914 60%, #05040a 100%);
    background-attachment: fixed;
}

/* Приховуємо стандартні елементи Streamlit */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Героїчний заголовок */
.hero-container {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem 1rem;
    margin-bottom: 2rem;
}

.brand-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 6px 16px;
    border-radius: 100px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #ff758c;
    letter-spacing: 0.5px;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(10px);
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1.15;
    background: linear-gradient(135deg, #ffffff 30%, #ff758c 70%, #ff7eb3 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.8rem;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    font-size: 1.05rem;
    color: #94a3b8;
    max-width: 580px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Картки з ефектом матового скла (Glassmorphism) */
.glass-card {
    background: rgba(22, 17, 34, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 24px;
    padding: 1.8rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.glass-card:hover {
    border-color: rgba(255, 117, 140, 0.3);
    box-shadow: 0 24px 48px rgba(255, 117, 140, 0.08);
}

.card-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 1.2rem;
    font-size: 1.2rem;
    font-weight: 700;
    color: #f8fafc;
}

/* Картка результату */
.result-box {
    background: linear-gradient(135deg, rgba(255, 117, 140, 0.12) 0%, rgba(120, 75, 160, 0.12) 100%);
    border: 1px solid rgba(255, 117, 140, 0.3);
    border-radius: 20px;
    padding: 1.8rem;
    text-align: center;
    margin-top: 1rem;
    position: relative;
    overflow: hidden;
}

.result-genre {
    font-size: 2.5rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 2px;
    background: linear-gradient(135deg, #ff758c 0%, #ff7eb3 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0.4rem 0;
}

.result-confidence {
    font-size: 1.1rem;
    font-weight: 600;
    color: #cbd5e1;
}

.confidence-number {
    color: #ff758c;
    font-weight: 700;
}

/* Стилізація прогрес-барів */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #ff758c 0%, #ff7eb3 100%);
    border-radius: 10px;
}

.stProgress > div > div > div {
    background-color: rgba(255, 255, 255, 0.06);
    border-radius: 10px;
}

/* Стилізація файлового завантажувача */
[data-testid="stFileUploader"] {
    background: rgba(15, 11, 25, 0.5);
    border: 2px dashed rgba(255, 117, 140, 0.3);
    border-radius: 20px;
    padding: 1.5rem;
    transition: all 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #ff758c;
    background: rgba(255, 117, 140, 0.05);
}

/* Кастомний плеєр аудіо */
audio {
    width: 100%;
    border-radius: 12px;
    margin-top: 0.5rem;
}

.genre-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
    font-size: 0.95rem;
    font-weight: 600;
}

.genre-name {
    color: #e2e8f0;
}

.genre-val {
    color: #ff758c;
    font-weight: 700;
}

/* Плавна анімація поява */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.animated {
    animation: fadeIn 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# 3. Список жанрів
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

GENRE_EMOJIS = {
    'blues': '🎷 Блюз',
    'classical': '🎻 Класика',
    'country': '🤠 Кантрі',
    'disco': '🪩 Диско',
    'hiphop': '🎤 Хіп-хоп',
    'jazz': '🎺 Джаз',
    'metal': '🎸 Метал',
    'pop': '🎧 Поп',
    'reggae': '🌴 Реґі',
    'rock': '⚡ Рок'
}

# 4. Кешування завантаження навченої згорткової нейромережі
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model('cnn_music_model.h5')

model = None
try:
    model = load_trained_model()
except Exception as e:
    st.error(f"Помилка завантаження файлу моделі cnn_music_model.h5: {e}")

# 5. Героїчна секція (Hero Header)
st.markdown("""
<div class="hero-container animated">
    <div class="brand-badge"><span>⚡ GENRE LAB AI</span></div>
    <div class="hero-title">Який це жанр?<br>Нейромережа послухає.</div>
    <div class="hero-subtitle">
        Завантажте аудіофайл у форматі <b>.wav</b>. Система згенерує мел-спектрограму всієї композиції та виконає ансамблевий аналіз кожної секунди за допомогою згорткової нейромережі.
    </div>
</div>
""", unsafe_allow_html=True)

# 6. Віджет завантаження аудіофайлу
uploaded_file = st.file_uploader("Оберіть або перетягніть аудіофайл (.wav)", type=["wav"], label_visibility="collapsed")

if uploaded_file is not None and model is not None:
    # Блок з аудіоплеєром
    st.markdown('<div class="glass-card animated">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">🎧 Прослуховування треку</div>', unsafe_allow_html=True)
    st.audio(uploaded_file, format='audio/wav')
    st.markdown('</div>', unsafe_allow_html=True)
    
    with st.spinner('✨ Сканування та розрахунок мел-спектрограми по всьому хронометражу...'):
        try:
            # Завантажуємо увесь аудіозапис із частотою 22050 Гц
            y, sr = librosa.load(uploaded_file, sr=22050)
            total_duration = len(y) / sr
            
            # --- БЛОК 1: Побудова повної спектрограми всієї композиції ---
            S_full = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            S_dB_full = librosa.power_to_db(S_full, ref=np.max)
            
            plt.style.use('dark_background')
            fig, ax = plt.subplots(figsize=(10, 3.8))
            fig.patch.set_facecolor('#0f0b18')
            ax.set_facecolor('#0f0b18')
            
            img_spec = librosa.display.specshow(S_dB_full, sr=sr, x_axis='time', y_axis='mel', ax=ax, cmap='magma')
            cbar = fig.colorbar(img_spec, ax=ax, format='%+2.0f dB')
            cbar.ax.tick_params(labelsize=8, colors='#94a3b8')
            
            ax.set_title(f"Мел-спектрограма всієї композиції ({total_duration:.1f} сек)", fontsize=11, color='#f8fafc', pad=12, fontweight='bold')
            ax.set_xlabel("Час (секунди)", color='#94a3b8', fontsize=9)
            ax.set_ylabel("Частота (Мел)", color='#94a3b8', fontsize=9)
            ax.tick_params(colors='#94a3b8', labelsize=8)
            
            st.markdown('<div class="glass-card animated">', unsafe_allow_html=True)
            st.markdown('<div class="card-header">📊 Повна частотно-часова мел-спектрограма</div>', unsafe_allow_html=True)
            st.pyplot(fig)
            plt.close(fig)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # --- БЛОК 2: Ансамблевий віконний аналіз (Sliding Window) ---
            chunk_duration = 3.0
            chunk_samples = int(chunk_duration * sr)
            total_samples = len(y)
            
            chunk_predictions = []
            
            for start_idx in range(0, total_samples - chunk_samples + 1, chunk_samples):
                y_chunk = y[start_idx : start_idx + chunk_samples]
                
                S_chunk = librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_mels=128)
                S_dB_chunk = librosa.power_to_db(S_chunk, ref=np.max)
                
                buf = io.BytesIO()
                plt.imsave(buf, S_dB_chunk, cmap='magma', origin='lower', format='png')
                buf.seek(0)
                
                img = Image.open(buf).convert('RGB').resize((128, 128))
                img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
                
                preds = model.predict(img_array, verbose=0)
                chunk_predictions.append(preds[0])
            
            if len(chunk_predictions) > 0:
                avg_predictions = np.mean(chunk_predictions, axis=0)
                top_index = np.argmax(avg_predictions)
                top_genre = GENRES[top_index]
                top_confidence = avg_predictions[top_index] * 100
                display_title = GENRE_EMOJIS.get(top_genre, top_genre.upper())
                
                # --- БЛОК 3: Виведення результатів ---
                col1, col2 = st.columns([1, 1.1], gap="medium")
                
                with col1:
                    st.markdown(f"""
                    <div class="glass-card animated" style="height: 100%; display: flex; flex-direction: column; justify-content: center;">
                        <div style="font-size: 0.9rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px;">Головний вердикт</div>
                        <div class="result-genre">{display_title}</div>
                        <div class="result-confidence">Впевненість нейромережі: <span class="confidence-number">{top_confidence:.1f}%</span></div>
                        <div style="font-size: 0.8rem; color: #64748b; margin-top: 0.8rem;">Проаналізовано {len(chunk_predictions)} сегментів по 3 секунди</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col2:
                    st.markdown('<div class="glass-card animated">', unsafe_allow_html=True)
                    st.markdown('<div class="card-header" style="font-size: 1rem; margin-bottom: 0.8rem;">📈 Розподіл ймовірностей</div>', unsafe_allow_html=True)
                    
                    sorted_indices = np.argsort(avg_predictions)[::-1]
                    for idx in sorted_indices[:5]:  # Топ-5 жанрів
                        genre_raw = GENRES[idx]
                        genre_display = GENRE_EMOJIS.get(genre_raw, genre_raw.capitalize())
                        prob = avg_predictions[idx]
                        
                        st.markdown(f"""
                        <div class="genre-row">
                            <span class="genre-name">{genre_display}</span>
                            <span class="genre-val">{prob * 100:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)
                        st.progress(float(prob))
                        
                    st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.warning("Аудіофайл занадто короткий (менше 3 секунд).")
                
        except Exception as e:
            st.error(f"Помилка під час обробки аудіофайлу: {e}")
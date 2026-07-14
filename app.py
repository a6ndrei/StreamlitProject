import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import statsmodels.api as sm


st.set_page_config(page_title="Analiză Activitate Organizație", layout="wide")



@st.cache_data
def incarca_date():
    try:
        return pd.read_csv("produse.csv")
    except FileNotFoundError:
        data = [
            [18, "tricou Real Madrid", 350, 120, "Tricou", "Real Madrid", 15, 4.8],
            [23, "tricou Napoli", 290, 45, "Tricou", "Napoli", 20, 4.2],
            [32, "sort Barcelona", 180, 85, "Sort", "Barcelona", 10, np.nan],
            [45, "tricou PSG", 330, 110, "Tricou", "PSG", 5, 4.6],
            [57, "sort Real Madrid", 190, 95, "Sort", "Real Madrid", 30, 4.7],
            [67, "tricou Barcelona", 340, 130, "Tricou", "Barcelona", np.nan, 4.9],
            [76, "hanorac PSG", 450, 60, "Hanorac", "PSG", 12, 4.4],
            [85, "hanorac Manchester City", 460, 75, "Hanorac", "Manchester City", 8, 4.6],
            [89, "hanorac PSG", 450, 40, "Hanorac", "PSG", 15, 4.3],
            [98, "sort PSG", 175, 70, "Sort", "PSG", 25, 4.1],
            [110, "hanorac PSG", 450, 55, "Hanorac", "PSG", 9, 4.5],
            [122, "sort AC Milan", 160, 40, "Sort", "AC Milan", 18, 4.0],
            [132, "tricou Liverpool", 320, 105, "Tricou", "Liverpool", 14, 4.7],
            [134, "hanorac Liverpool", 440, 50, "Hanorac", "Liverpool", 7, 4.4],
            [139, "hanorac Barcelona", 470, 90, "Hanorac", "Barcelona", 11, 4.8],
            [144, "hanorac AC Milan", 420, 35, "Hanorac", "AC Milan", 22, 4.1],
        ]
        return pd.DataFrame(data, columns=['id', 'denumire', 'pret', 'cantitate_vanduta', 'categorie', 'echipa', 'stoc',
                                           'rating'])


df_raw = incarca_date()


df_cleaned = df_raw.copy()
df_cleaned['stoc'] = df_cleaned['stoc'].fillna(df_cleaned['stoc'].median())
df_cleaned['rating'] = df_cleaned['rating'].fillna(df_cleaned['rating'].mean())


st.sidebar.title("Navigare Proiect")
pagina = st.sidebar.radio("Mergi la pagina:", [
    "1. Home & Import Date",
    "2. Curățare & Pregătire Date",
    "3. Analiză Statistică & Agregări",
    "4. Vizualizări Grafice Dinamice",
    "5. Modelare Avansată (Machine Learning)"
])


if pagina == "1. Home & Import Date":
    st.title("📊 Aplicație Interactivă de Analiză a Activității Organizației")
    st.write("Proiect realizat pentru analiza stocurilor și a vânzărilor magazinului.")
    st.header("1. Încărcare și Previzualizare Date ")
    st.dataframe(df_raw)

    st.header("Metrici Cheie ale Organizației ")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Produse Unice", value=int(df_raw['id'].count()))
    with col2:
        st.metric(label="Total Vânzări (Unități)", value=int(df_raw['cantitate_vanduta'].sum()))
    with col3:
        st.metric(label="Valoare Estimata Stoc (Ron)",
                  value=f"{int((df_cleaned['pret'] * df_cleaned['stoc']).sum()):,}")


elif pagina == "2. Curățare & Pregătire Date":
    st.title("⚙️ Pregătirea Datelor pentru Analiză")
    st.header("A. Tratarea Valorilor Lipsă ")
    st.write("Identificare valori lipsă în setul inițial:")
    st.write(df_raw.isnull().sum())
    st.write("Soluție aplicată: Înlocuirea valorilor nule din stoc cu mediana și din rating cu media.")
    st.dataframe(df_cleaned)

    st.header("B. Codificarea și Scalarea Variabilelor ")
    le = LabelEncoder()
    df_encoded = df_cleaned.copy()
    df_encoded['categorie_codificata'] = le.fit_transform(df_encoded['categorie'])
    df_encoded['echipa_codificata'] = le.fit_transform(df_encoded['echipa'])
    st.dataframe(df_encoded[['id', 'denumire', 'categorie', 'categorie_codificata']])


elif pagina == "3. Analiză Statistică & Agregări":
    st.title("📈 Analize Statistice și Agregări în Pandas")
    st.header("A. Accesarea Datelor cu `.loc` și `.iloc`")
    st.write("Filtrare cu `.loc` (Preț > 300 RON):")
    st.dataframe(df_cleaned.loc[df_cleaned['pret'] > 300])

    st.header("B. Grupări și Agregări de Date ")
    agregare = df_cleaned.groupby('categorie').agg(
        Pret_Mediu=('pret', 'mean'),
        Total_Vandut=('cantitate_vanduta', 'sum')
    ).reset_index()
    st.dataframe(agregare)


elif pagina == "4. Vizualizări Grafice Dinamice":
    st.title("📊 Vizualizări Grafice Interactive")
    st.header("Filtrare Interactivă ")
    categorii_selectate = st.multiselect("Categorii:", options=df_cleaned['categorie'].unique(),
                                         default=df_cleaned['categorie'].unique())
    pret_maxim = st.slider("Preț maxim:", min_value=150, max_value=500, value=500)

    df_filtrat = df_cleaned[(df_cleaned['categorie'].isin(categorii_selectate)) & (df_cleaned['pret'] <= pret_maxim)]

    st.header("Grafice Dinamice ")
    fig_plotly = px.scatter(df_filtrat, x="pret", y="cantitate_vanduta", color="categorie", size="stoc",
                            hover_name="denumire")
    st.plotly_chart(fig_plotly, use_container_width=True)


elif pagina == "5. Modelare Avansată (Machine Learning)":
    st.title("🤖 Modelare Avansată și Regresii")
    st.header("A. Clusterizare cu K-Means ")


    X = df_cleaned[['pret', 'cantitate_vanduta']].copy()

    nr_clasteri = st.slider("Alege numărul de clustere:", 2, 4, 3)
    kmeans = KMeans(n_clusters=nr_clasteri, random_state=42, n_init=10)


    df_cleaned['cluster'] = kmeans.fit_predict(X)

    fig_cluster = px.scatter(df_cleaned, x='pret', y='cantitate_vanduta', color=df_cleaned['cluster'].astype(str),
                             title="Segmentarea Produselor pe Baza Prețului și a Vânzărilor",
                             labels={'color': 'Cluster'})
    st.plotly_chart(fig_cluster)

    st.header("B. Regresie Multiplă cu Statmodels ")
    X_reg = df_cleaned[['pret', 'stoc']]
    X_reg = sm.add_constant(X_reg)
    y_reg = df_cleaned['cantitate_vanduta']
    model = sm.OLS(y_reg, X_reg).fit()
    st.text(str(model.summary()))
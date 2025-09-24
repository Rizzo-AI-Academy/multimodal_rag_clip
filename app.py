import streamlit as st
from main import query_text
from qdrantquery import search_images

st.set_page_config(page_title="Image Search", layout="wide")

st.title("🔎 Image Search Engine")

query = st.text_input("Inserisci la tua query testuale:")

if query:
    st.write(f"Risultati per: **{query}**")
    results = query_text(query)

    if results:
        cols = st.columns(3)
        for i, img_path in enumerate(results):
            with cols[i % 3]:
                st.image(img_path, use_container_width=True)
    else:
        st.warning("Nessuna immagine trovata per questa query.")

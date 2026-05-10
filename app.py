import os
import streamlit as st
import uuid
from rag_engine import (
    DOCUMENTS_PATH,
    build_vector_database,
    reset_vector_database,
    vector_database_exists,
    generate_agentic_answer
)

st.set_page_config(
    page_title="Assistant RAG - IA Générative",
    page_icon="🤖",
    layout="wide"
)

# Création du dossier documents s'il n'existe pas
if not os.path.exists(DOCUMENTS_PATH):
    os.makedirs(DOCUMENTS_PATH)

# Initialisation des variables de session
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_file_names" not in st.session_state:
    st.session_state.uploaded_file_names = []

if "needs_indexing" not in st.session_state:
    st.session_state.needs_indexing = False

# CSS
st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #1f2937;
    margin-bottom: 8px;
}
.subtitle {
    font-size: 17px;
    color: #4b5563;
    margin-bottom: 25px;
}
.status-card {
    padding: 18px;
    border-radius: 14px;
    background-color: #f8fafc;
    border: 1px solid #e5e7eb;
    margin-bottom: 16px;
}
.small-text {
    font-size: 14px;
    color: #6b7280;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🤖 Assistant RAG - IA Générative</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Application professionnelle de question-réponse basée sur un corpus documentaire.</div>',
    unsafe_allow_html=True
)

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("⚙️ Configuration RAG")

    st.subheader("1. Chargement des documents")

    existing_pdfs = [
        file for file in os.listdir(DOCUMENTS_PATH)
        if file.lower().endswith(".pdf")
    ]

    if existing_pdfs:
        st.info("Document(s) actuellement utilisé(s) :")
        for file in existing_pdfs:
            st.write(f"📄 {file}")
    else:
        st.warning("Aucun document PDF chargé.")

    uploaded_files = st.file_uploader(
        "Importer un ou plusieurs fichiers PDF",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        current_file_names = [uploaded_file.name for uploaded_file in uploaded_files]

        # Important :
        # On traite l'upload seulement si le document est nouveau.
        # Cela évite de supprimer chroma_db à chaque interaction Streamlit.
        if current_file_names != st.session_state.uploaded_file_names:

            # Supprimer uniquement les anciens PDF
            # Ne pas supprimer chroma_db ici pour éviter WinError 32
            for file in os.listdir(DOCUMENTS_PATH):
                if file.lower().endswith(".pdf"):
                    os.remove(os.path.join(DOCUMENTS_PATH, file))

            # Enregistrer les nouveaux fichiers uploadés
            for uploaded_file in uploaded_files:
                file_path = os.path.join(DOCUMENTS_PATH, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

            st.session_state.uploaded_file_names = current_file_names
            st.session_state.messages = []
            st.session_state.needs_indexing = True

            st.success(
                f"{len(uploaded_files)} fichier(s) chargé(s) avec succès. "
                "Veuillez maintenant créer la base vectorielle."
            )
        else:
            st.info("Document déjà chargé.")

    st.subheader("2. Paramètres RAG")

    chunk_size = st.slider(
        "Taille des chunks",
        min_value=300,
        max_value=1500,
        value=800,
        step=100
    )

    chunk_overlap = st.slider(
        "Overlap entre chunks",
        min_value=0,
        max_value=400,
        value=150,
        step=50
    )

    top_k = st.slider(
        "Nombre de passages récupérés",
        min_value=1,
        max_value=8,
        value=4,
        step=1
    )

    st.subheader("3. Indexation vectorielle")

    if st.button("Créer / Mettre à jour la base vectorielle"):
        with st.spinner("Création des embeddings et indexation dans ChromaDB..."):

            # On supprime la base uniquement ici, au moment de reconstruire.
            try:
                reset_vector_database()
            except PermissionError:
                st.error(
                    "La base ChromaDB est encore utilisée par Windows. "
                    "Arrêtez Streamlit avec Ctrl + C, fermez le navigateur, "
                    "supprimez le dossier chroma_db, puis relancez l'application."
                    "Créer / Mettre à jour la base vectorielle."
                )
                st.stop()

            result = build_vector_database(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

        if result["success"]:
            st.session_state.needs_indexing = False
            st.success(result["message"])
            st.info(f"Pages chargées : {result['pages']}")
            st.info(f"Chunks créés : {result['chunks']}")
        else:
            st.error(result["message"])

    if st.button("Réinitialiser le projet"):
        # Ne pas supprimer chroma_db ici pour éviter WinError 32 sous Windows.
        # ChromaDB peut être encore utilisé après une question.

        if os.path.exists(DOCUMENTS_PATH):
            for file in os.listdir(DOCUMENTS_PATH):
                if file.lower().endswith(".pdf"):
                    os.remove(os.path.join(DOCUMENTS_PATH, file))

        st.session_state.messages = []
        st.session_state.uploaded_file_names = []
        st.session_state.needs_indexing = True

        st.warning(
            "Documents et conversation supprimés. "
            "Veuillez maintenant uploader un nouveau PDF puis recréer la base vectorielle."
        )
        st.rerun()
        st.subheader("4. État du système")

    if st.session_state.needs_indexing:
        st.warning("Nouveau document chargé : indexation nécessaire.")
    elif vector_database_exists():
        st.success("Base vectorielle prête")
    else:
        st.error("Base vectorielle non créée")

    st.markdown("---")
    st.caption("Python 3.11.8 | LangChain | ChromaDB | Groq | Streamlit")

# =========================
# MAIN LAYOUT
# =========================
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💬 Chat avec le corpus documentaire")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if st.session_state.get("needs_indexing", False):
        st.warning(
            "Un nouveau document a été chargé. Veuillez d'abord cliquer sur "
            "« Créer / Mettre à jour la base vectorielle » avant de poser une question."
        )

    question = st.chat_input(
        "Posez une question sur les documents chargés...",
        disabled=st.session_state.get("needs_indexing", False)
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Recherche des passages pertinents et génération de la réponse..."):
                response, docs, decision = generate_agentic_answer(
                    question=question,
                    history=st.session_state.messages,
                    top_k=top_k
                )

            st.info(f"Mode utilisé par l'agent : {decision}")
            st.write(response)

            if docs:
                with st.expander("📚 Voir les sources utilisées"):
                    for i, doc in enumerate(docs, start=1):
                        source = doc.metadata.get("source", "Source inconnue")
                        page = doc.metadata.get("page", "N/A")

                        st.markdown(f"#### Source {i}")
                        st.caption(f"Document : {source} | Page : {page}")
                        st.write(doc.page_content)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

with col2:
    st.markdown("### 📌 Pipeline RAG")

    st.markdown("""
    <div class="status-card">
    <b>1. Documents</b><br>
    <span class="small-text">Importation de fichiers PDF réels depuis l'interface.</span>
    </div>

    <div class="status-card">
    <b>2. Chunking</b><br>
    <span class="small-text">Découpage du contenu en segments exploitables.</span>
    </div>

    <div class="status-card">
    <b>3. Embeddings</b><br>
    <span class="small-text">Transformation des chunks en vecteurs sémantiques.</span>
    </div>

    <div class="status-card">
    <b>4. ChromaDB</b><br>
    <span class="small-text">Stockage des vecteurs dans une base vectorielle.</span>
    </div>

    <div class="status-card">
    <b>5. Retrieval</b><br>
    <span class="small-text">Recherche des passages les plus pertinents.</span>
    </div>

    <div class="status-card">
    <b>6. Génération</b><br>
    <span class="small-text">Réponse générée avec un LLM via Groq.</span>
    </div>

    <div class="status-card">
    <b>7. Agentic RAG</b><br>
    <span class="small-text">Choix dynamique entre réponse directe et recherche documentaire.</span>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()
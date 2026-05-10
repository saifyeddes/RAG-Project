import os
import shutil
from typing import List, Tuple

from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DOCUMENTS_PATH = "documents"
CHROMA_PATH = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "llama-3.1-8b-instant"


def get_embeddings():
    """
    Charge le modèle d'embeddings multilingue.
    Ce modèle transforme les chunks de texte en vecteurs sémantiques.
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def reset_vector_database(chroma_path: str = CHROMA_PATH):
    """
    Supprime une base vectorielle ChromaDB.

    Attention :
    Sous Windows, ChromaDB peut verrouiller certains fichiers.
    Pour éviter les erreurs WinError 32, l'application utilise maintenant
    des dossiers ChromaDB dynamiques dans app.py.
    """
    if os.path.exists(chroma_path):
        shutil.rmtree(chroma_path)


def vector_database_exists(chroma_path: str = CHROMA_PATH) -> bool:
    """
    Vérifie si une base vectorielle existe.
    """
    return os.path.exists(chroma_path)


def build_vector_database(
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    chroma_path: str = CHROMA_PATH
):
    """
    Construit la base vectorielle à partir des PDF présents dans le dossier documents.

    Étapes :
    1. Lecture des PDF avec PyMuPDFLoader
    2. Découpage en chunks
    3. Création des embeddings
    4. Stockage dans ChromaDB
    """
    if not os.path.exists(DOCUMENTS_PATH):
        os.makedirs(DOCUMENTS_PATH)

    pdf_files = [
        file for file in os.listdir(DOCUMENTS_PATH)
        if file.lower().endswith(".pdf")
    ]

    if len(pdf_files) == 0:
        return {
            "success": False,
            "message": "Aucun document PDF trouvé.",
            "pages": 0,
            "chunks": 0
        }

    documents = []

    for pdf_file in pdf_files:
        pdf_path = os.path.join(DOCUMENTS_PATH, pdf_file)

        try:
            loader = PyMuPDFLoader(pdf_path)
            documents.extend(loader.load())
        except Exception as e:
            return {
                "success": False,
                "message": f"Erreur lors de la lecture du fichier {pdf_file} : {e}",
                "pages": 0,
                "chunks": 0
            }

    if len(documents) == 0:
        return {
            "success": False,
            "message": "Les documents ont été chargés, mais aucun texte n'a pu être extrait.",
            "pages": 0,
            "chunks": 0
        }

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if len(chunks) == 0:
        return {
            "success": False,
            "message": "Aucun chunk n'a été créé à partir des documents.",
            "pages": len(documents),
            "chunks": 0
        }

    embeddings = get_embeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_path
    )

    return {
        "success": True,
        "message": "Base vectorielle créée avec succès.",
        "pages": len(documents),
        "chunks": len(chunks)
    }


def retrieve_documents(
    question: str,
    top_k: int = 4,
    chroma_path: str = CHROMA_PATH
):
    """
    Récupère les passages les plus pertinents depuis ChromaDB.
    Pour les questions sur l'identité ou le CV, la requête est enrichie
    afin d'améliorer la récupération des informations du haut du document.
    """
    embeddings = get_embeddings()

    vectorstore = Chroma(
        persist_directory=chroma_path,
        embedding_function=embeddings
    )

    question_lower = question.lower()

    identity_keywords = [
        "nom",
        "prénom",
        "personne",
        "identité",
        "profil",
        "cv",
        "candidat",
        "candidate",
        "qui est"
    ]

    cv_keywords = [
        "compétence",
        "compétences",
        "expérience",
        "expériences",
        "formation",
        "diplôme",
        "certification",
        "langue",
        "poste",
        "métier",
        "profil professionnel"
    ]

    report_keywords = [
        "rapport",
        "pfe",
        "problématique",
        "objectif",
        "architecture",
        "méthodologie",
        "implémentation",
        "résultat",
        "limite",
        "perspective",
        "conclusion",
        "technologie"
    ]

    if any(keyword in question_lower for keyword in identity_keywords):
        search_query = (
            question
            + " nom prénom identité candidat candidate profil curriculum vitae CV"
        )
        final_top_k = max(top_k, 8)

    elif any(keyword in question_lower for keyword in cv_keywords):
        search_query = (
            question
            + " compétences expériences formation profil poste diplôme certification langues"
        )
        final_top_k = max(top_k, 6)

    elif any(keyword in question_lower for keyword in report_keywords):
        search_query = (
            question
            + " rapport PFE objectif problématique architecture méthodologie implémentation résultats limites perspectives"
        )
        final_top_k = max(top_k, 6)

    else:
        search_query = question
        final_top_k = top_k

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": final_top_k}
    )

    docs = retriever.invoke(search_query)

    return docs


def agent_router(question: str) -> str:
    """
    Agent simple qui décide si la question nécessite :
    - une réponse directe
    - une recherche documentaire RAG
    """
    question_lower = question.lower().strip()

    direct_keywords = [
        "bonjour",
        "salut",
        "merci",
        "ça va",
        "comment tu vas",
        "qui es-tu",
        "aide-moi",
        "peux-tu m'aider"
    ]

    # Réponse directe uniquement pour les messages conversationnels courts
    for keyword in direct_keywords:
        if question_lower == keyword or question_lower.startswith(keyword):
            return "direct"

    # Tout le reste passe par le RAG pour rester fidèle aux documents
    return "rag"


def generate_direct_answer(question: str, history: List[dict] = None) -> str:
    """
    Génère une réponse directe sans recherche documentaire.
    Utilisée uniquement pour les salutations ou messages conversationnels simples.
    """
    history_text = ""

    if history:
        for message in history[-6:]:
            history_text += f"{message.get('role', '')}: {message.get('content', '')}\n"

    prompt = ChatPromptTemplate.from_template("""
Tu es un assistant professionnel intégré dans une application RAG.

Cette réponse est une réponse directe, sans recherche documentaire.
Réponds brièvement, clairement et en français.
Si l'utilisateur demande une information qui dépend d'un document, invite-le à poser une question sur le document chargé.

Historique récent :
{history}

Question :
{question}

Réponse :
""")

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0
    )

    chain = prompt | llm

    response = chain.invoke({
        "history": history_text,
        "question": question
    })

    return response.content


def generate_answer(
    question: str,
    history: List[dict] = None,
    top_k: int = 4,
    chroma_path: str = CHROMA_PATH
) -> Tuple[str, list]:
    """
    Génère une réponse RAG :
    1. Vérifie la base vectorielle
    2. Récupère les documents pertinents
    3. Construit le contexte
    4. Génère une réponse avec le LLM Groq
    """
    if not vector_database_exists(chroma_path):
        return (
            "La base vectorielle n'existe pas encore. Veuillez charger des documents puis créer la base vectorielle.",
            []
        )

    docs = retrieve_documents(
        question=question,
        top_k=top_k,
        chroma_path=chroma_path
    )

    if len(docs) == 0:
        return (
            "Je ne trouve pas cette information dans les documents fournis.",
            []
        )

    context = "\n\n".join([doc.page_content for doc in docs])

    history_text = ""
    if history:
        for message in history[-6:]:
            history_text += f"{message.get('role', '')}: {message.get('content', '')}\n"

    prompt = ChatPromptTemplate.from_template("""
Tu es un assistant intelligent de question-réponse documentaire.

Ta mission est de répondre aux questions de l'utilisateur uniquement à partir des documents chargés dans l'application.

Règles obligatoires :
1. Réponds uniquement à partir du contexte récupéré.
2. Si l'information n'est pas présente dans le contexte, réponds exactement :
   "Je ne trouve pas cette information dans les documents fournis."
3. Ne réponds pas à partir de connaissances générales si la question concerne le document.
4. Donne une réponse claire, structurée et professionnelle.
5. Si le document est un CV, identifie les informations disponibles comme :
   nom, profil, compétences, expériences, formations, certifications, langues et outils.
6. Si le document est un rapport PFE, identifie :
   sujet, problématique, objectifs, architecture, méthodologie, technologies, implémentation, résultats, limites et perspectives.
7. Si le document est un cours, identifie :
   définitions, concepts, objectifs pédagogiques, méthodes, exemples et conclusions.
8. Ne considère pas les lieux, clubs, postes, entreprises ou organisations comme des noms de personnes.
9. Ne donne jamais une information inventée.
10. Réponds en français.

Historique récent :
{history}

Contexte récupéré depuis les documents :
{context}

Question :
{question}

Réponse :
""")

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0
    )

    chain = prompt | llm

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": question
    })

    return response.content, docs


def generate_agentic_answer(
    question: str,
    history: List[dict] = None,
    top_k: int = 4,
    chroma_path: str = CHROMA_PATH
) -> Tuple[str, list, str]:
    """
    Fonction principale Agentic RAG.
    L'agent décide automatiquement entre :
    - réponse directe
    - réponse basée sur le corpus documentaire
    """
    decision = agent_router(question)

    if decision == "direct":
        response = generate_direct_answer(question, history)
        return response, [], "Réponse directe"

    response, docs = generate_answer(
        question=question,
        history=history,
        top_k=top_k,
        chroma_path=chroma_path
    )

    return response, docs, "Recherche documentaire RAG"
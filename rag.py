from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

CHROMA_PATH = "chroma_db"


def get_rag_response(question: str, history: list = None):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    history_text = ""
    if history:
        for message in history[-4:]:
            role = message["role"]
            content = message["content"]
            history_text += f"{role}: {content}\n"

    prompt = ChatPromptTemplate.from_template("""
Tu es un assistant pédagogique spécialisé en IA générative et en systèmes RAG.

Règles importantes :
1. Réponds uniquement à partir du contexte fourni.
2. Si l'information n'existe pas dans le contexte, dis clairement :
   "Je ne trouve pas cette information dans les documents fournis."
3. Donne une réponse claire, structurée et facile à comprendre.
4. Si la question concerne le projet, explique avec des étapes simples.
5. Ne donne pas d'informations inventées.

Historique récent de la conversation :
{history}

Contexte récupéré depuis les documents :
{context}

Question de l'utilisateur :
{question}

Réponse :
""")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    chain = prompt | llm

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": question
    })

    return response.content, docs
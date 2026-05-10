from rag import get_rag_response

question = "Quels sont les composants d'un pipeline RAG ?"

response, docs = get_rag_response(question)

print("\nQUESTION :")
print(question)

print("\nRÉPONSE :")
print(response)

print("\nSOURCES RÉCUPÉRÉES :")
for i, doc in enumerate(docs, start=1):
    print(f"\n--- Source {i} ---")
    print(doc.page_content[:500])
    print("Métadonnées :", doc.metadata)
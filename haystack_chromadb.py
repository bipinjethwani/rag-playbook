from haystack import Document, Pipeline
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)

from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

# 1. Create a Chroma-backed document store
doc_store = ChromaDocumentStore(
    collection_name="rag_playbook_demo",
    persist_path=".chroma_data",
    distance_function="cosine",
)

docs = [
    Document(content="Haystack is an open-source framework for building RAG pipelines."),
    Document(content="Python was created by Guido van Rossum in 1991."),
    Document(content="The Eiffel Tower is 330 metres tall and located in Paris."),
]

# 2. Embed & write documents
doc_embedder = SentenceTransformersDocumentEmbedder()
doc_embedder.warm_up()
embedded_docs = doc_embedder.run(docs)["documents"]
doc_store.write_documents(embedded_docs)

# 3. Build a retrieval pipeline
pipeline = Pipeline()
pipeline.add_component("embedder", SentenceTransformersTextEmbedder())
pipeline.add_component("retriever", ChromaEmbeddingRetriever(document_store=doc_store))
pipeline.connect("embedder.embedding", "retriever.query_embedding")

# 4. Ask a question
result = pipeline.run({"embedder": {"text": "What is Haystack?"}})

# Example output (for this demo corpus):
# [0.730] Haystack is an open-source framework for building RAG pipelines.
# [0.937] Python was created by Guido van Rossum in 1991.
# [0.999] The Eiffel Tower is 330 metres tall and located in Paris.
#
# Important score semantics:
# - Chroma score here is cosine distance, so lower is better (0 is most similar).
# - InMemoryEmbeddingRetriever commonly looks like similarity scoring, where higher is better.
# - Same ranking can appear with opposite-looking score direction across these backends.
for doc in result["retriever"]["documents"]:
    print(f"[{doc.score:.3f}] {doc.content}")

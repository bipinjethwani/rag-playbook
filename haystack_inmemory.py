from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever

# 1. Create a document store and add some docs
doc_store = InMemoryDocumentStore()

docs = [
    Document(content="Haystack is an open-source framework for building RAG pipelines."),
    Document(content="Python was created by Guido van Rossum in 1991."),
    Document(content="The Eiffel Tower is 330 metres tall and located in Paris."),
]

# 2. Embed & write documents
doc_embedder = SentenceTransformersDocumentEmbedder()
doc_embedder.warm_up()
doc_store.write_documents(doc_embedder.run(docs)["documents"])

# 3. Build a retrieval pipeline
pipeline = Pipeline()
pipeline.add_component("embedder", SentenceTransformersTextEmbedder())
pipeline.add_component("retriever", InMemoryEmbeddingRetriever(document_store=doc_store))
pipeline.connect("embedder", "retriever")

# 4. Ask a question
result = pipeline.run(
    {
        "embedder": {"text": "What is Haystack?"},
        "retriever": {"top_k": 1}
    }
)
print("--- Results for 'What is Haystack?': ---")
print(result["retriever"]["documents"][0].content)
print("---")

result = pipeline.run({"embedder": {"text": "What is Haystack?"}})
for doc in result["retriever"]["documents"]:
    print(f"[{doc.score:.3f}] {doc.content}")
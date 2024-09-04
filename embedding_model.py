from langchain_huggingface import HuggingFaceEmbeddings

EMBDDEDING_MODEL = 'thenlper/gte-large'
EMBDDEDING_MODEL = 'Lajavaness/bilingual-embedding-large'

EMBEDDINGS = HuggingFaceEmbeddings(
    model_name=EMBDDEDING_MODEL,
    model_kwargs={"device": "mps", "trust_remote_code":"true"},
    encode_kwargs={"normalize_embeddings": True},
)

DB_NAME = 'faiss_db_react'
# DB_NAME = 'faiss_db_golden'
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from transformers import pipeline

# Load PDF
paper = str(input("Enter file name: " ))
doc = fitz.open(paper)
print("Pages:", len(doc))

# Splitter for chunking text
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_text = []
chunks = []

for i in range(len(doc)):
    page = doc[i]
    text = page.get_text("text")
    all_text.append(text)

for page in all_text:
    chunks.extend(splitter.split_text(page))

print("Number of chunks:", len(chunks))

# Embeddings (Hugging Face)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Build vector index
vector_index = FAISS.from_texts(chunks, embedding=embeddings)

# Load a stronger Hugging Face model
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",
    device=0
)

# Ask a question
query = input("Ask a question about the paper: ")
docs = vector_index.similarity_search(query, k=3)

context = " ".join([d.page_content for d in docs])
prompt = f"Based on the following paper content, answer clearly:\n\n{context}\n\nQuestion: {query}\nAnswer:"

response = generator(prompt, max_length=200, truncation=True)[0]['generated_text']
print("Answer:", response)

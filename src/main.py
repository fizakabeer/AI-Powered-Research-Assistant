import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

doc = fitz.open("astro_paper.pdf")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
all_text = []
chunks = []

for i in range(len(doc)):
    page = doc[i]
    text = page.get_text("text")
    all_text.append(text)

for page in all_text:
    chunks.extend(splitter.split_text(page))

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_index = FAISS.from_texts(chunks, embedding=embeddings)

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=200,
    device=0
)

llm = HuggingFacePipeline(pipeline=generator)

retriever = vector_index.as_retriever(search_kwargs={"k":2})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

query = "What is the paper about"
results = qa_chain.invoke(query)

print("Answer:\n", results["result"])

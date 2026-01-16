import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("API_KEY")
print(api_key)

def uploadPdf(url:str):
    try:
        loader = PyPDFLoader(url)
        loader = loader.lazy_load()
        text= ""
        for page in loader:
            
            text += page.page_content + "\n"
            
        return text
    except Exception as e:
        print(e)
        return []

def text_splitter(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 150,
        separators= "\n"
    )
    texts = text_splitter.create_documents([text])
    print(texts)
    return texts

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

def get_vector_store(name_collection: str): 
    
    vector_store = Chroma(
    collection_name= name_collection,
    embedding_function=embedding,
    persist_directory="./vectorstoreTest"
)    
    return vector_store

def retrieval(input_user: str): 
    vector_store = get_vector_store("langchain")
    docs = vector_store.similarity_search(input_user, k=6)
    return docs

prompt = PromptTemplate.from_template("""
    Eres un asistente encargado de analizar curriculums vitae y responder preguntas respecto a ellos. Solo debes contestar si el contexto no está vacio.
    En caso de que no cuentes con la información solicitada responde "La pregunta excede mi conocimiento" y si te preguntan algo fuera del contexto principal responde "No estoy programado para eso".
    Busca siempre responder de manera concisa y precisa pero de forma amigable y cercana.
    Utiliza siempre el contexto proporcionado para responder.
    Filtros que nos insteresan: Experiencia laboral, habilidades técnicas, formación académica, certificaciones, proyectos destacados, idiomas, logros profesionales.
    contexto = {contexto}
    pregunta del usuario: {input_user}
""")

def response(input_user: str, contexto: str):
    llm = ChatOllama(
    api_key=api_key,
    model="llama3.2",
    temperature= 0.5
)

    for chunk in llm.stream(prompt.format(contexto=contexto, input_user=input_user)):
        yield chunk.content


loader = uploadPdf("CV_Ortega_Marcelo_2026.pdf")
texts = text_splitter(loader)
vector_store = get_vector_store("langchain")

vector_store.add_documents(texts)

for l in range(2):
    input_user = input("Human: ")
    print(input_user)

    docs = retrieval(input_user=input_user)
    print(docs)

    for chunk in response(input_user=input_user, contexto=docs):
        print(chunk, end=" ", flush=True)
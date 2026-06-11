import os
import json
from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq
from neo4j import GraphDatabase
import fitz  # PyMuPDF
from streamlit_agraph import agraph, Node, Edge, Config
import chromadb
from sentence_transformers import SentenceTransformer

# Load environment configuration keys
load_dotenv()

# Set up Streamlit Layout
st.set_page_config(page_title="Enterprise Hybrid GraphRAG", layout="wide")
st.title("💡 Production-Grade Hybrid Semantic GraphRAG System")
st.subheader("Combining Vector Embeddings & Neo4j Knowledge Graphs")

# 1. Initialize Cloud LLM (Swapped to 8B to bypass 70B free tier daily limit)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",  # <--- Update this line
    temperature=0.1
)


# 2. Use raw sentence-transformers to bypass all LangChain version conflicts
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embedding_model()

# Initialize Chroma Vector Database locally
chroma_client = chromadb.Client()
try:
    vector_db = chroma_client.create_collection(name="document_chunks")
except:
    vector_db = chroma_client.get_collection(name="document_chunks")

# --- MASTER DATABASE RESET CONTROL ---
def reset_system_databases():
    """Wipes both Vector and Graph databases for a true clean slate."""
    global vector_db, chroma_client
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                session.run("MATCH (n) DETACH DELETE n")
        try:
            chroma_client.delete_collection("document_chunks")
        except:
            pass
        vector_db = chroma_client.create_collection(name="document_chunks")
        return True
    except Exception as e:
        st.error(f"Failed to completely clear system: {e}")
        return False

# --- ADVANCED DUAL-INGESTION ENGINE ---
KG_PROMPT = """
You are an advanced data engineering AI. Analyze the document segment below and extract key entities and how they relate.
Format your output strictly as a JSON array of arrays, where each sub-array is exactly: [Entity1, Relationship, Entity2]
Example: [["Rakshit Awadhiya", "STUDENT_AT", "VIT Chennai"], ["Larsen & Toubro", "OFFERED_ROLE_TO", "Rakshit Awadhiya"]]
Keep entity names accurate to the text. Do not return markdown wrap syntax. Only return raw JSON.

Text Chunk: {text}
"""

def inject_facts_to_neo4j(relations, doc_name):
    """Pushes nodes safely into Neo4j Cloud with robust error filtering."""
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    
    cypher_query = """
    MERGE (a:Entity {name: $ent1})
    SET a.source_doc = $doc
    MERGE (b:Entity {name: $ent2})
    SET b.source_doc = $doc
    MERGE (a)-[r:CONNECTED_TO]->(b)
    SET r.action = $rel, r.source_doc = $doc
    """
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                for item in relations:
                    # 🛡️ SAFETY CHECK: Only unpack if the row has exactly 3 elements
                    if isinstance(item, list) and len(item) == 3:
                        ent1, rel, ent2 = item
                        session.run(
                            cypher_query, 
                            ent1=str(ent1).strip(), 
                            ent2=str(ent2).strip(), 
                            rel=str(rel).strip().upper(), 
                            doc=doc_name
                        )
                    else:
                        # Silently skip incomplete rows to prevent pipeline crashes
                        continue
        return True
    except Exception as e:
        st.error(f"Database injection error: {e}")
        return False



def process_pdf(file_bytes, doc_name):
    """Processes the ENTIRE PDF text into both vector and graph states without cutoffs."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = ""
    
    for page in doc:
        blocks = page.get_text("blocks")
        # Sort blocks to preserve natural layout-aware text flow
        blocks.sort(key=lambda b: (b[1], b[0]))
        for block in blocks:
            full_text += block[4] + "\n" 
        
    chunk_size = 1500  
    chunks = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # 🔓 UNLOCKED: Read every single chunk in the document from beginning to end
    total_chunks = len(chunks)
    
    for idx, chunk in enumerate(chunks):
        status_text.text(f"🧠 Indexing Segment {idx+1} of {total_chunks}...")
        
        # 1. Generate semantic embedding natively and store into ChromaDB
        chunk_embedding = embed_model.encode(chunk).tolist()
        vector_db.add(
            embeddings=[chunk_embedding],
            documents=[chunk],
            metadatas=[{"source_doc": doc_name}],
            ids=[f"{doc_name}_chunk_{idx}"]
        )
        
        # 2. Extract Graph Connections
        formatted_prompt = KG_PROMPT.format(text=chunk)
        try:
            response = llm.invoke(formatted_prompt).content.strip()
            if response.startswith("```json"):
                response = response.replace("```json", "").replace("```", "").strip()
            elif response.startswith("```"):
                response = response.replace("```", "").strip()
                
            relations = json.loads(response)
            inject_facts_to_neo4j(relations, doc_name)
        except Exception:
            continue
            
        progress_bar.progress((idx + 1) / total_chunks)
    status_text.text(f"🎉 Complete! Entire document successfully mapped into system memory.")
# --- HYBRID RETRIEVAL & QUERY ENGINE ---
def fetch_available_documents():
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    docs = ["Global / Shared Graph"]
    query = "MATCH (n:Entity) WHERE n.source_doc IS NOT NULL RETURN DISTINCT n.source_doc AS doc"
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                results = session.run(query)
                for record in results:
                    docs.append(record["doc"])
        return docs
    except Exception:
        return docs

def fetch_graph_data(selected_doc):
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    nodes, edges, seen_nodes = [], [], set()
    
    if selected_doc == "Global / Shared Graph":
        query = "MATCH (n:Entity)-[r]->(m:Entity) RETURN n.name AS source, m.name AS target, coalesce(r.action, type(r)) AS relation LIMIT 50"
    else:
        query = "MATCH (n:Entity {source_doc: $doc})-[r]->(m:Entity) WHERE m.source_doc = $doc RETURN n.name AS source, m.name AS target, coalesce(r.action, type(r)) AS relation LIMIT 50"
        
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                results = session.run(query, doc=selected_doc)
                for record in results:
                    src, tgt, rel = record["source"], record["target"], record["relation"]
                    if src not in seen_nodes:
                        nodes.append(Node(id=src, label=src, size=18, color="#00E5FF", font={'color': '#FFFFFF', 'size': 14}))
                        seen_nodes.add(src)
                    if tgt not in seen_nodes:
                        nodes.append(Node(id=tgt, label=tgt, size=18, color="#FF5252", font={'color': '#FFFFFF', 'size': 14}))
                        seen_nodes.add(tgt)
                    edges.append(Edge(source=src, target=tgt, label=str(rel), type="CURVED_SMOOTH", color="#4A5568"))
        return nodes, edges
    except Exception:
        return [], []

def query_hybrid_context(user_query, selected_doc):
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    
    # Generate query embedding
    query_embedding = embed_model.encode(user_query).tolist()
    
    # 🔍 OPTIMIZED SEARCH: Pull top 4 context blocks instead of 2 to catch deep context
    vector_results = vector_db.query(
        query_embeddings=[query_embedding],
        n_results=4,
        where={"source_doc": selected_doc} if selected_doc != "Global / Shared Graph" else None
    )
    semantic_chunks = vector_results.get("documents", [[]])
    
    graph_facts = []
    cypher_query = """
    MATCH (n:Entity)-[r]->(m:Entity)
    WHERE (toLower(n.name) CONTAINS toLower($entity) OR toLower(m.name) CONTAINS toLower($entity))
    RETURN n.name + ' relates to ' + m.name + ' via connection ' + coalesce(r.action, type(r)) AS fact LIMIT 15
    """
    words = [w.strip(",.?\"'") for w in user_query.split() if len(w) > 3]
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                for word in words:
                    res = session.run(cypher_query, entity=word)
                    for record in res:
                        graph_facts.append(record["fact"])
    except Exception:
        pass

    return {"verified_graph_connections": list(set(graph_facts))[:15], "raw_document_semantic_text": semantic_chunks}

# --- STREAMLIT USER INTERFACE LAYOUT ---
with st.sidebar:
    st.header("📂 Knowledge Source")
    uploaded_file = st.file_uploader("Upload Knowledge Base (PDF)", type=["pdf"])
    if uploaded_file is not None:
        if st.button("🚀 Index Document Structure"):
            with st.spinner("Running hybrid background semantic mapping..."):
                process_pdf(uploaded_file.read(), uploaded_file.name)
                st.rerun()
                
    st.markdown("---")
    st.header("🎯 Active Context")
    available_docs = fetch_available_documents()
    active_context = st.selectbox("Choose document context:", available_docs)
    
    st.markdown("---")
    st.header("⚠️ System Maintenance")
    if st.button("🗑️ Clear All Databases"):
        with st.spinner("Flushing vector indexes..."):
            if reset_system_databases():
                st.success("System completely reset!")
                st.rerun()

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"### 💬 Interrogate System ({active_context})")
    user_input = st.text_input("Enter your semantic question:")
    
    if user_input:
        with st.spinner("🕵️ Tracking facts using semantic hybrid routers..."):
            hybrid_context = query_hybrid_context(user_input, active_context)
            
        if hybrid_context["raw_document_semantic_text"] or hybrid_context["verified_graph_connections"]:
            st.info(f"📋 **Hybrid Context Package Loaded Successfully.**")
            
            with st.spinner("🤖 Synthesis Agent writing accurate response..."):
                synthesis_prompt = f"""
                You are an advanced enterprise search intelligence. Answer the user's question accurately using both the structural graph connections and raw semantic text context gathered from the document.
                
                CRITICAL INSTRUCTIONS:
                1. Speak naturally. Do NOT mention data plumbing like "nodes", "graph relationships", or "vector data".
                2. **ADAPTIVE LAYOUT RULE:** Match your response structure to the intent of the question. If the user asks for novelties, inventors, lists, or steps, format the output as a clear **bulleted list** with key points in **bold**. Otherwise, write in paragraphs.
                
                Retrieved Context Data:
                {str(hybrid_context)}
                
                User Question: {user_input}
                Detailed Answer:
                """
                ai_response = llm.invoke(synthesis_prompt).content
                st.markdown("### 💡 AI Generated Answer:")
                st.success(ai_response)
        else:
            st.warning("⚠️ No matching context found in this document for that question.")

with col2:
    st.markdown(f"### 📊 Visual Graph: {active_context}")
    vis_nodes, vis_edges = fetch_graph_data(active_context)
    if vis_nodes and vis_edges:
        config = Config(width=650, height=550, directed=True, physics=True, hierarchical=False)
        agraph(nodes=vis_nodes, edges=vis_edges, config=config)
    else:
        st.info("The canvas is currently empty.")

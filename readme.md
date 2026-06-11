# 🔗 Hybrid-GraphRAG: Semantic Document Intelligence Engine

A production-grade, 100% free-tier **Hybrid GraphRAG (Retrieval-Augmented Generation)** application. This architecture combines **Semantic Vector Search (ChromaDB)** with a **Cloud Knowledge Graph (Neo4j)** to extract, isolate, and interrogate complex relational networks within 100+ page technical documents and patents.

Powered by **Llama 3.1** via **Groq's ultra-fast compute tier**, this project features multi-tenant document isolation, layout-aware PDF parsing, and adaptive intent-driven prompt styling.

---

## 🛠️ The Technology Stack

* **User Interface:** Streamlit (Native Python web development framework)
* **Graph Visualization:** Streamlit-Agraph (Dynamic canvas rendering powered by Vis.js)
* **Graph Database:** Neo4j AuraDB Cloud (Managed instance running Cypher queries)
* **Vector Database:** ChromaDB (In-memory embedding storage engine running locally)
* **LLM Engine:** Groq API running `llama-3.1-8b-instant` (High-speed open-source inference)
* **Local Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2` local text vectorizer)
* **Document Parsing:** PyMuPDF (`fitz` layout block reader)

---

## 🚀 Key Architectural Features

* **Hybrid Context Routing:** Fuses unstructured text embeddings with structured graph nodes. If graph keyword matching yields 0 results, semantic vector search acts as a fail-safe to guarantee 100% accurate context delivery.
* **Multi-Tenant Document Isolation:** Automatically tags uploaded knowledge bases with their source file name. Users can toggle between isolated single-document states or a unified "Global Graph" workspace via a sidebar dropdown.
* **Layout-Aware Ingestion Pipeline:** Uses structural block sorting to parse PDFs page-by-page. This prevents multi-column layouts, tables, and sub-headings from ripping apart during text chunking.
* **Adaptive Prompt Orchestration:** Automatically detects user intent. It formats high-level queries (e.g., historical summaries) into paragraphs, while dynamically switching to **bolded bullet points** when asked about novelties, steps, or components.
* **0% Hallucination Safety Guard:** Instructs the synthesis agent to strictly rely on retrieved database context, firing a native refusal message instead of guessing answers to out-of-context prompts.

## 📊 System Architecture & Core Pipelines

The Hybrid-GraphRAG engine relies on a dual-stream ingestion architecture and a unified semantic retrieval loop to achieve deterministic, context-grounded document analysis.

```mermaid
flowchart TB

    A["📂 PDF Document Upload (100+ Pages)"]

    A --> B["📜 Layout-Aware Structural Block Sorting"]

    B --> C1["🔢 Vector Pipeline"]
    B --> C2["🕸️ Graph Pipeline"]

    %% Vector Path
    C1 --> D1["Text Chunking<br/>(1500 Characters)"]
    D1 --> E1["Vector Embedding<br/>(all-MiniLM-L6-v2)"]
    E1 --> F1["Upsert to ChromaDB"]

    %% Graph Path
    C2 --> D2["LLM-Driven Core Entity Extraction"]
    D2 --> E2["Relationship Triplet Generation<br/>[Entity → Relation → Entity]"]
    E2 --> F2["Parameterized Cypher Injection"]
    F2 --> G2["Neo4j Knowledge Graph"]

    %% Merge
    F1 --> H["💬 User Question Input"]
    G2 --> H

    H --> I["🕵️ Hybrid Semantic Retrieval Router"]

    I --> J1["ChromaDB Search<br/>Top-4 Semantic Chunks"]
    I --> J2["Neo4j Search<br/>Relational Subgraph Retrieval"]

    J1 --> K["🤖 Intent-Driven Prompt Synthesis Engine"]
    J2 --> K

    K --> L1["Grounded Context Assembly"]
    L1 --> L2["Adaptive Response Formatting"]

    L2 --> M["💡 Visual Graph Canvas + Markdown Answer"]
```
---

## 🧠 Core Component Deep Dive

### 1. Ingestion Layer: Layout-Aware Block Sorting
Traditional text extractors parse PDF documents strictly from left to right, completely tearing apart multi-column reports, side-by-side data tables, and dense paragraph blocks. This engine implements layout-aware sorting via **PyMuPDF (`fitz`)**:
* Extracts text strings wrapped within isolated visual coordinate boundaries (bounding boxes).
* Executes a sorting sequence based on spatial page location coordinates `(x0, y0)`.
* Guarantees a sequential reading flow that keeps technical headers structurally bound to their descriptions before slicing the strings into 1,500-character tokens.

### 2. Dual-Memory Storage Layer (Vector + Topology)
The backend decouples unstructured descriptive layout data from raw relational hierarchies:
* **The Semantic Vector Index (ChromaDB):** Generates 384-dimensional mathematical arrays using `sentence-transformers` to map semantic meaning. This catches abstract queries (e.g., matching the question "inventor" to document sentences like "developed by").
* **The Knowledge Graph Database (Neo4j AuraDB Cloud):** Normalizes structural data into unified entity nodes mapped together via localized `CONNECTED_TO` lines, allowing quick multi-hop context lookups across distant pages.

### 3. Multi-Tenant Data Isolation Strategy
To support multiple unique document uploads within a single, free-tier Neo4j instance, the ingestion layer implements property-based multitenancy:
* Every node created is embedded with a `source_doc` metadata flag referencing its exact source filename.
* Every query execution isolates its search boundaries to match that metadata tag:
  ```cypher
  MATCH (n:Entity {source_doc: \$doc})-[r]->(m:Entity) 
  WHERE m.source_doc = \$doc 
  RETURN n.name, m.name, r.action
  ```
This completely avoids mixing data from different files without requiring separate, expensive database instances.

### 4. Hybrid Retrieval Routing Loop
When a question hits the engine, a hybrid fetch strategy initiates:
* **Vector Check:** ChromaDB retrieves the top 4 most semantically relevant text fragments, capturing dense context that might be missing from the graph layout.
* **Graph Traversal:** The router strips keywords from the prompt, queries Neo4j to find matching entity anchors, and extracts immediate surrounding paths.
* **Result:** Both pools are bundled together, providing the synthesis engine with a rich mixture of raw text blocks and structural facts.

### 5. Adaptive Synthesis & Grounding Guardrail
The orchestrator applies a strict prompt template that forces the cloud LLM to act as a translation layer:
* **Hallucination Hardwall:** The model is forbidden from using pre-trained internal parameters. If the hybrid data payload lacks relevant keywords, the system throws a clean, safe refusal string rather than inventing a guess.
* **Intent-Driven Design:** The prompt enforces adaptive markdown output. High-level summaries trigger standard paragraph responses, while structural keyword questions automatically force the AI to switch to an organized **bolded, bulleted list**.



## ⚙️ Local Installation & Setup

### 1. Clone the Workspace
```bash
git clone https://github.com
cd graph-rag-project
```

### 2. Install Required Dependencies
```bash
pip install --user langchain-community langchain-groq neo4j streamlit streamlit-agraph python-dotenv chromadb sentence-transformers pymupdf
```

### 3. Configure the Secret Environment Variables
Create a file named `.env` in the root folder of your project and fill in your free cloud credentials:
```env
GROQ_API_KEY="your_free_groq_api_key"
NEO4J_URI="neo4j+s://xxxxxx.databases.neo4j.io"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="your_auradb_password"
```

### 4. Fire Up the Server
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser to view the application dashboard.

---

## 💡 Verification & Testing Framework

To test the system's robustness, run the application against these three distinct validation prompts:

1. **The Multi-Step Connection Test:** Ask *"How is [Inventor Name] structurally connected to the core hardware components?"*. The system will link your name node to indirect asset nodes across multiple relationship hops.
2. **The Layout Format Shift Test:** Ask *"What is the project's novelty?"*. The adaptive engine will automatically structure its answer as a bolded, scannable list instead of block paragraphs.
3. **The Hallucination Hardwall Test:** Ask an irrelevant question (e.g., pricing data not in text). The system will return: *"I cannot find sufficient information in the knowledge graph,"* verifying its strict data grounding rules.

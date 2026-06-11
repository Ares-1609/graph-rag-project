import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from neo4j import GraphDatabase

# Load environment variables from .env file
load_dotenv()

# 1. Initialize the free Llama 3.3 model on Groq
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",  # <--- Updated model name
    temperature=0
)


# 2. Define sample raw data to create your mind-map
sample_text = """
Elon Musk founded SpaceX in 2002 to reduce space transportation costs. 
SpaceX built the Falcon 9 rocket to achieve partial reusability. 
The Falcon 9 successfully launched the Crew Dragon spacecraft. 
The Crew Dragon carries NASA astronauts to the International Space Station. 
NASA partners heavily with SpaceX to replace legacy aerospace systems.
"""

# 3. System prompt to guarantee clean JSON extraction
KG_PROMPT = """
You are a data engineering AI. Extract core entities and relationships from the text.
Return the output strictly as a JSON array of arrays, where each sub-array is exactly: [Entity1, Relationship, Entity2]
Do not include any intro text, markdown code blocks, or extra words. Only return raw JSON.

Text: {text}
"""

def run_ingestion():
    print("🤖 Processing text with Llama 3 via Groq...")
    formatted_prompt = KG_PROMPT.format(text=sample_text)
    response = llm.invoke(formatted_prompt).content.strip()
    
    # Clean up markdown code blocks if the LLM accidentally added them
    if response.startswith("```json"):
        response = response.replace("```json", "").replace("```", "").strip()
    elif response.startswith("```"):
        response = response.replace("```", "").strip()

    try:
        relations = json.loads(response)
        print(f"📊 Extracted Connections: {relations}")
    except Exception as e:
        print("❌ AI output parsing failed. Raw response was:")
        print(response)
        return

    print("🔗 Connecting directly to Neo4j AuraDB via Native Driver...")
    uri = os.getenv("NEO4J_URI")
    auth = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    
    try:
        # Using native driver wrapper to explicitly sidestep routing database naming conflicts
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                print("🚀 Injecting facts into your Neo4j Cloud Mind Map...")
                
                for ent1, rel, ent2 in relations:
                    clean_rel = rel.strip().replace(" ", "_").upper()
                    
                    # Cypher execution query
                    cypher_query = f"""
                    MERGE (a:Entity {{name: $ent1}})
                    MERGE (b:Entity {{name: $ent2}})
                    WITH a, b
                    CALL apoc.create.relationship(a, $rel, {{}}, b) YIELD rel
                    RETURN rel
                    """
                    
                    # Fallback standard query if APOC plugin is strict on your instance tier
                    fallback_query = f"""
                    MERGE (a:Entity {{name: $ent1}})
                    MERGE (b:Entity {{name: $ent2}})
                    MERGE (a)-[r:{clean_rel}]->(b)
                    """
                    
                    try:
                        session.run(fallback_query, ent1=ent1.strip(), ent2=ent2.strip())
                    except Exception as run_err:
                        print(f"⚠️ Error with relation {ent1} -> {rel} -> {ent2}: {run_err}")
                        
        print("🎉 Success! Your cloud knowledge graph is populated.")
    except Exception as conn_err:
        print(f"❌ Connection failed! Check your .env credentials. Error details:\n{conn_err}")

if __name__ == "__main__":
    run_ingestion()

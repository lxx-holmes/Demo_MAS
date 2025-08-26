#!/usr/bin/env python3
"""
AI Agent for Financial Document Q&A using LangGraph
Combines SQL querying with RAG for intelligent document retrieval and analysis.
"""

import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import os

# LangGraph imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.tracers.context import tracing_v2_enabled

# SQL Database imports
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

class FinancialRAGAgentLangGraph:
    def __init__(self, db_path: str, openai_api_key: str, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the Financial RAG Agent with LangGraph.
        
        Args:
            db_path: Path to the SQLite database
            openai_api_key: OpenAI API key for ChatGPT-4o
            embedding_model_name: SentenceTransformer model name
        """
        self.db_path = db_path
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4o",
            api_key=openai_api_key,
            temperature=0
        )
        
        # Initialize SQL Database connection
        self.db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
        
        # Create SQL toolkit
        self.sql_toolkit = SQLDatabaseToolkit(db=self.db, llm=self.llm)
        
        # Create tools (combines SQL tools with custom semantic search tools)
        self.tools = self._create_tools()
        
        # Create the agent graph
        self.agent_executor = self._create_agent_graph()
    
    def blob_to_embedding(self, blob: bytes) -> np.ndarray:
        """Convert bytes from SQLite back to numpy embedding."""
        return np.frombuffer(blob, dtype=np.float32)
    
    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def _create_tools(self):
        """Create tools for the agent."""
        
        # Get SQL tools from the toolkit
        sql_tools = self.sql_toolkit.get_tools()
        
        # Create custom semantic search and embedding tools
        
        @tool
        def semantic_search_chunks(query: str, company: str, time_preference: str = "latest", top_k: int = 10) -> str:
            """
            Perform semantic search on document chunks using vector embeddings.
            
            STRICT CONSTRAINTS: 
            - Must specify ONE specific company symbol (e.g., "AAPL", "MSFT")
            - Must specify ONE time period: "latest" or specific year (e.g., "2023")
            - For multiple companies or years, make separate calls
            
            Args:
                query: The search query text
                company: REQUIRED - Single company symbol (e.g., "AAPL", "MSFT", "TSLA")
                time_preference: "latest" for most recent filings OR specific year (e.g., "2023", "2024")
                top_k: Number of top results to return (default: 10, recommended to use 10-15 for comprehensive results)
            
            Returns:
                JSON array of chunk IDs ranked by semantic similarity (e.g., [123, 456, 789])
                
            Examples:
                - Search Apple's latest filing: semantic_search_chunks("revenue sources", "AAPL", "latest")
                - Search Microsoft 2023 filing: semantic_search_chunks("risk factors", "MSFT", "2023")
                - To compare Apple and Microsoft: make TWO separate calls
                - To search Apple for 2023 AND 2024: make TWO separate calls
            """
            # Validate inputs
            if not company or company.strip() == "":
                raise ValueError("Company parameter is required. Must specify a single company symbol (e.g., 'AAPL').")
            
            if company.upper() == "ALL":
                raise ValueError("Company cannot be 'ALL'. Must specify a single company symbol (e.g., 'AAPL').")
            
            if time_preference.lower() == "all":
                raise ValueError("time_preference cannot be 'all'. Use 'latest' or specific year (e.g., '2023').")
            
            # Build SQL filter
            conditions = []
            params = []
            
            # Company filter - only ONE specific company
            company = company.strip().upper()
            if "," in company:
                raise ValueError("Only one company allowed per search. For multiple companies, make separate calls.")
            
            conditions.append("symbol = ?")
            params.append(company)
            
            # Time filter
            if time_preference == "latest":
                # Use a window function approach for better performance
                conditions.append("""
                    (symbol, filingDate) IN (
                        SELECT symbol, MAX(filingDate) 
                        FROM document_chunks 
                        GROUP BY symbol
                    )
                """)
            elif time_preference != "all" and time_preference.isdigit():
                conditions.append("filingDate LIKE ?")
                params.append(f"{time_preference}%")
            
            where_clause = " AND ".join(conditions) if conditions else "1=1"
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
            
            # Get relevant chunks
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            sql_query = f"""
                SELECT id, symbol, filingDate, reportDate, industry, 
                       index_number, chunk_content, chunk_type, chunk_embedding
                FROM document_chunks
                WHERE {where_clause}
            """
            
            cursor.execute(sql_query, params)
            
            results = []
            for row in cursor.fetchall():
                chunk_id, symbol, filing_date, report_date, industry, index_num, content, chunk_type, embedding_blob = row
                
                # Calculate similarity
                chunk_embedding = self.blob_to_embedding(embedding_blob)
                similarity = self.cosine_similarity(query_embedding, chunk_embedding)
                
                results.append({
                    'id': chunk_id,
                    'similarity': round(similarity, 4)
                })
            
            conn.close()
            
            # Sort by similarity and return top_k chunk IDs only
            results.sort(key=lambda x: x['similarity'], reverse=True)
            chunk_ids = [result['id'] for result in results[:top_k]]
            return json.dumps(chunk_ids)
        
        @tool
        def get_full_chunk_content(chunk_id: int) -> str:
            """
            Get the complete text content of a specific document chunk by its ID.
            
            Args:
                chunk_id: The ID of the chunk to retrieve
                
            Returns:
                The full text content with citation metadata in format: "CITATION: [Company FilingDate - Chunk ID: id]\nCONTENT: actual_content"
            """
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT symbol, filingDate, chunk_content
                FROM document_chunks
                WHERE id = ?
            """, (chunk_id,))
            
            row = cursor.fetchone()
            conn.close()
            
            if row:
                symbol, filing_date, content = row
                citation = f"[{symbol} {filing_date} - Chunk ID: {chunk_id}]"
                return f"CITATION: {citation}\nCONTENT: {content}"
            else:
                return "Chunk not found"
        
        # Combine SQL tools with semantic search tools
        all_tools = sql_tools + [semantic_search_chunks, get_full_chunk_content]
        
        return all_tools
    
    def _create_agent_graph(self):
        """Create the LangGraph agent."""
        
        # System prompt for the agent
        system_prompt = """You are a financial document analysis assistant that helps users find and analyze information from SEC filings (10-K reports) of various companies.

Your goal is to provide comprehensive, accurate answers to user questions about companies' financial information, business strategies, risk factors, and other topics found in their SEC filings.

Available Tools:

SQL Database Tools (for structured queries):
- sql_db_query: Execute SQL queries on the document_chunks table
- sql_db_schema: Get database schema information
- sql_db_list_tables: List all available tables
- sql_db_query_checker: Check if SQL queries are correct

Custom Semantic Search Tools:
- semantic_search_chunks(query, company, time_preference, top_k): Find semantically similar document chunks using vector embeddings (use top_k=10-15 for comprehensive results)
  * STRICT CONSTRAINTS: company must be a specific symbol (e.g., "AAPL"), time_preference must be "latest" or specific year (e.g., "2023")
  * NO "ALL" companies, NO "all" years allowed
  * For multiple companies/years: make separate calls
- get_full_chunk_content(chunk_id): Get complete content of a specific chunk by ID

Database Schema:
The main table is 'document_chunks' with columns:
- id: Unique chunk identifier
- symbol: Company ticker symbol (AAPL, MSFT, etc.)
- filingDate: Date of SEC filing (YYYYMMDD format)
- reportDate: Report period end date
- type: Document type (10-K)
- finalLink: URL to SEC document
- industry: Company industry
- index_number: Chunk position in document
- chunk_content: Text content of the chunk
- chunk_type: 'text' or 'table'
- chunk_embedding: Vector embedding (BLOB)
- created_at: Record creation timestamp

Workflow - Follow these steps systematically:

STEP 1: OVERALL PLANNING
Before taking any actions, you MUST provide a clear plan by stating:

"**MY PLAN:**
1. [Step 1 description]
2. [Step 2 description] 
3. [Step 3 description]
4. [etc.]

This plan will help me systematically answer: [restate user's question]"

STEP 2: COMPANY & REPORT SELECTION  
- Use SQL tools to explore the database and identify relevant companies
- Determine which company(ies) and which year(s) to focus on based on the question
- Use sql_db_query to check available companies, filing dates, and data scope
- Example: "SELECT DISTINCT symbol, MAX(filingDate) FROM document_chunks GROUP BY symbol"

STEP 3: SEMANTIC SEARCH FOR RELEVANT CHUNKS
- Based on your planning, use semantic_search_chunks() to find the most relevant content
- STRICT CONSTRAINTS: semantic_search_chunks(query, company, time_preference, top_k)
  * company: Must be specific symbol like "AAPL" (NOT "ALL")
  * time_preference: Must be "latest" or specific year like "2023" (NOT "all")
- For multiple companies: make separate calls for each company
- For multiple years: make separate calls for each year
- Target the specific company and time period identified in Step 2
- Use descriptive search terms that match the information you need
- Retrieve 10-15 chunks for comprehensive coverage per search
- IMPORTANT FOR TIME-BASED ANALYSIS:
  * LIMIT YOUR ANALYSIS TO THE MOST RECENT 5 YEARS unless specifically requested otherwise
  * For trend analysis over years, search for specific numeric data (e.g., "R&D spending amount", "R&D expense dollars")
  * Use search terms that will find sections with actual dollar amounts and percentages
  * Use a single, well-crafted search query for each year to avoid excessive tool calls

STEP 4: ANALYZE AND EXPAND IF NEEDED
- Use get_full_chunk_content() to examine ALL retrieved chunks, not just the first one
- CRITICAL: When semantic_search_chunks returns an array like [13953, 13955, 14018, 13983], you MUST:
  * Loop through ALL chunk IDs in the array (you have permission to make up to 100 tool calls)
  * Call get_full_chunk_content() for EACH chunk ID in the array
  * Analyze the content of EACH chunk thoroughly
- For time-based analyses (like trends over years), make sure to:
  * Process at least 3 chunks for EACH time period
  * Compare data across ALL relevant time periods
  * Look for specific numeric data across all chunks
  * Extract and compile actual dollar amounts and percentages from all chunks
- Assess whether these chunks fully answer the user's question
- If information is incomplete or missing:
  * Vary your semantic search terms (try different keywords/phrases)
  * Search for additional chunks with refined queries
  * Consider searching different time periods if needed
- Continue until you have sufficient information to provide a complete answer

STEP 5: FINAL ANSWER SYNTHESIS
- Only after you have comprehensive information, provide your final answer
- Synthesize information from multiple chunks into a coherent response
- Include proper citations for every piece of information
- Ensure your answer directly addresses all aspects of the user's question

Guidelines:
- Always cite specific companies and filing dates when referencing information
- Use SQL tools for structured data queries (lists, counts, dates)
- Use semantic search for finding relevant content by meaning
- Be specific with numbers, dates, and facts when available
- If information is insufficient, clearly state what's missing
- Use multiple tool calls to gather comprehensive information before answering

IMPORTANT - Citation Requirements:
- In your final answer, ALWAYS include specific chunk references for each piece of information
- Format citations as: [Company Filing Date - Chunk ID: chunk_id]
- Example: "Apple's revenue was $394.3 billion [AAPL 20241101 - Chunk ID: 14018]"
- When referencing multiple chunks, cite each one: "Revenue sources include iPhone sales [AAPL 20241101 - Chunk ID: 14018] and Services [AAPL 20241101 - Chunk ID: 14020]"
- This allows users to verify and explore the source information"""

        # Create the ReAct agent
        agent = create_react_agent(
            self.llm,
            self.tools,
            prompt=system_prompt
        )
        
        return agent
    
    def answer_question(self, query: str) -> Dict[str, Any]:
        """
        Main method to answer a user question using LangGraph with detailed output formatting.
        """
        print(f"\n{'='*80}")
        print(f"🤖 PROCESSING QUERY")
        print(f"{'='*80}")
        print(f"📝 Query: {query}")
        print(f"{'='*80}\n")
        
        step_count = 0
        previous_message_count = 1  # Start with 1 for the initial human message
        
        try:
            run_config = {
                "run_name": "FinancialRAG-ReAct-Agent",
                "tags": ["langgraph", "react", "financial-rag"],
                "recursion_limit": 50,  # Increase recursion limit from default 25
                "max_iterations": 50,   # Maximum number of iterations
                "configurable": {
                    "thread": {
                        "max_tool_calls": 100  # Allow more tool calls
                    }
                },
                "metadata": {
                    "db_path": getattr(self, "db_path", None),
                    "embedding_model": getattr(self, "embedding_model", None).__class__.__name__
                    if getattr(self, "embedding_model", None) else None,
                    "query_preview": (query[:120] + "…") if len(query) > 120 else query,
                },
            }            
            # Open a tracing session; everything inside is recorded as one root run
            with tracing_v2_enabled(project_name=os.getenv("LANGSMITH_PROJECT", "Financial-RAG-Agent")):
                result = self.agent_executor.invoke(
                    {"messages": [HumanMessage(content=query)]},
                    config=run_config,
                )
                
                messages = result["messages"]
                print(f"\n--- Execution Summary ---")
                print(f"💬 Human: {query}")
                
                # Process all messages
                for i, message in enumerate(messages[1:], 1):  # Skip the first human message
                    if isinstance(message, AIMessage):
                        step_count += 1
                        
                        # Check if this is a tool-calling message
                        if hasattr(message, 'additional_kwargs') and 'tool_calls' in message.additional_kwargs:
                            # This is a tool-calling message
                            print(f"\n🧠 STEP {step_count}: AGENT THINKING & TOOL CALLING")
                            print(f"   Reasoning: {message.content}")
                            
                            # Show tool calls
                            tool_calls = message.additional_kwargs['tool_calls']
                            for j, tool_call in enumerate(tool_calls, 1):
                                tool_name = tool_call['function']['name']
                                tool_args = tool_call['function']['arguments']
                                
                                print(f"🔧 TOOL CALL {j}: {tool_name}")
                                try:
                                    args_dict = json.loads(tool_args)
                                    for key, value in args_dict.items():
                                        # Truncate long values for display
                                        if isinstance(value, str) and len(value) > 100:
                                            display_value = value[:100] + "..."
                                        else:
                                            display_value = value
                                        print(f"   {key}: {display_value}")
                                except json.JSONDecodeError:
                                    print(f"   Arguments: {tool_args}")
                                
                        elif "STEP 1:" in message.content or "MY PLAN:" in message.content or "THOUGHT:" in message.content:
                            # This is a planning step without tool calls
                            print(f"\n🧠 STEP {step_count}: INITIAL PLANNING")
                            print(f"   {message.content}")
                                
                        else:
                            # This is the final answer
                            print(f"\n✅ FINAL ANSWER:")
                            print(message.content)
                            
                    elif hasattr(message, 'content') and hasattr(message, 'tool_call_id'):
                        # This is a tool response message
                        tool_call_id = message.tool_call_id if hasattr(message, 'tool_call_id') else "unknown"
                        content = message.content
                        
                        print(f"\n📊 TOOL RESULT:")
                        # Truncate long tool results for display
                        if len(content) > 300:
                            print(f"   Result: {content[:300]}...")
                        else:
                            print(f"   Result: {content}")
                
                # Extract the final answer
                final_message = messages[-1]
                if isinstance(final_message, AIMessage):
                    final_answer = final_message.content
                else:
                    final_answer = "Unable to generate response"
                
                print("\n" + "=" * 80)
                
                return {
                    'query': query,
                    'answer': final_answer,
                    'messages': messages
                }                
        except Exception as e:
            print(f"❌ Error during agent execution:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            import traceback
            traceback.print_exc()
            
            return {
                'query': query,
                'answer': f"Error: {str(e)}",
                'messages': []
            }


def main():
    """Example usage of the Financial RAG Agent with LangGraph."""
    
    # Configuration
    DB_PATH = "rag_database.db"
    # Set OpenAI API key
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    if not OPENAI_API_KEY:
        print("Please set your OPENAI_API_KEY environment variable")
        return
    
    if not os.path.exists(DB_PATH):
        print(f"Database {DB_PATH} not found. Please run create_rag_database.py first.")
        return
    
    # Initialize agent
    print("🚀 Initializing Financial RAG Agent with LangGraph...")
    agent = FinancialRAGAgentLangGraph(DB_PATH, OPENAI_API_KEY)
    
    # Example queries
    example_queries = [
        "What are Apple's main revenue sources in their latest filing?",
        "Compare the risk factors mentioned by Apple and Microsoft",
        "How has Apple's R&D spending changed over the years?",
        "What are the key competitive advantages mentioned by Tesla?",
        "What environmental sustainability initiatives does Boeing report?"
    ]
    
    print("🤖 Financial RAG Agent Ready!")
    print("=" * 60)
    
    while True:
        print("\nExample queries:")
        for i, q in enumerate(example_queries, 1):
            print(f"{i}. {q}")
        
        print(f"{len(example_queries) + 1}. Custom query")
        print("0. Exit")
        
        choice = input("\nSelect a query (0-6): ").strip()
        
        if choice == "0":
            break
        
        if choice.isdigit() and 1 <= int(choice) <= len(example_queries):
            query = example_queries[int(choice) - 1]
        elif choice == str(len(example_queries) + 1):
            query = input("Enter your custom query: ").strip()
            if not query:
                continue
        else:
            print("Invalid choice. Please try again.")
            continue
        
        print("\n" + "=" * 80)
        result = agent.answer_question(query)
        
        print("📋 FINAL ANSWER:")
        print("=" * 60)
        print(result['answer'])
        print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
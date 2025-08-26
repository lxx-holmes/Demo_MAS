#!/usr/bin/env python3
"""
Supervisor Agent that routes user queries to the appropriate specialized agent.
"""

import os
import sys
import re
import json
from typing import Dict, Any, List, Tuple
from dotenv import load_dotenv, find_dotenv

# Add the project root to the Python path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import LangChain components
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tracers.context import tracing_v2_enabled

# Import the specialized agents
from RAG_agent.RAG_agent import FinancialRAGAgentLangGraph
from SQL_agent.SQL_agent import FinancialSQLAgentLangGraph
from news_agent.news_agent import NewsAgentLangGraph

# Import constants
import constants

# Load environment variables
load_dotenv(find_dotenv())

class SupervisorAgent:
    def __init__(self):
        """Initialize the supervisor agent."""
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
        
        # Create the supervisor prompt
        self.supervisor_prompt = """You are a financial analysis supervisor that determines which specialized agent should handle a user query.

AVAILABLE AGENTS:
1. RAG Agent: Analyzes financial documents (10-K filings) and answers questions about company financials, business descriptions, risk factors, etc.
2. SQL Agent: Queries structured financial data from SQL database, including financial ratios, income statements, balance sheets, cash flows, and S&P 500 company information.
3. News Agent: Analyzes stock price movements and correlates them with news events for a specified time period.

Your job is to analyze the user's query and determine which agent is best suited to handle it.

RESPONSE FORMAT:
You must respond with ONLY a valid JSON object containing:
- "agent": The name of the agent to use (one of: "rag_agent", "sql_agent", "news_agent")
- "reason": A brief explanation of why you selected this agent
- "query": The user's original query

CRITICAL: Your entire response must be a valid JSON object. Do not include any text before or after the JSON.
Example of a correct response:
{"agent": "news_agent", "reason": "The query is about stock price movements and news", "query": "the user's query"}

IMPORTANT GUIDELINES:
- For questions about company descriptions, business models, risk factors, or specific sections of financial reports, use RAG_agent
- For questions about financial metrics, ratios, or comparing multiple companies' structured data, use SQL_agent
- For questions about stock price movements and correlating with news events, use news_agent
- If the query mentions a specific time period for stock analysis, use news_agent
- If the query is about historical stock price trends and news correlation, use news_agent
- If the query is ambiguous, choose the most appropriate agent based on the main intent

DO NOT include any text outside the JSON response.
"""
        
        # Initialize agent instances
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Initialize the specialized agents."""
        try:
            # Initialize RAG agent
            self.rag_agent = FinancialRAGAgentLangGraph(
                db_path="RAG_agent/rag_database.db",
                openai_api_key=os.getenv("OPENAI_API_KEY"),
                embedding_model_name="all-MiniLM-L6-v2"
            )
            
            # Initialize SQL agent
            self.sql_agent = FinancialSQLAgentLangGraph(
                mysql_host=constants.mysql_host,
                mysql_user=constants.mysql_user,
                mysql_password=constants.mysql_password,
                database=constants.database
            )
            
            # Initialize News agent
            self.news_agent = NewsAgentLangGraph()
            
        except Exception as e:
            print(f"❌ Error initializing agents: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def route_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze the user query and determine which agent should handle it.
        
        Args:
            query: The user's question or request
            
        Returns:
            Dict containing the selected agent and query
        """
        try:
            # Create messages with system prompt and user query
            messages = [
                SystemMessage(content=self.supervisor_prompt),
                HumanMessage(content=query)
            ]
            
            # Invoke the LLM
            response = self.llm.invoke(messages)
            
            # Parse the JSON response
            # Clean up response - remove markdown code blocks if present
            cleaned_content = re.sub(r'```json|```', '', response.content)
            
            # Extract JSON object
            json_match = re.search(r'\{.*\}', cleaned_content, re.DOTALL)
            if json_match:
                decision = json.loads(json_match.group(0))
                
                # Ensure required fields exist
                if "agent" not in decision:
                    raise ValueError("Missing 'agent' field in decision")
                if "query" not in decision:
                    decision["query"] = query
                if "reason" not in decision:
                    decision["reason"] = f"Routing to {decision['agent']}"
                
                return decision
            else:
                raise ValueError("No JSON object found in response")
                
        except Exception as e:
            print(f"⚠️ Error during routing: {str(e)}")
            
            # Default to SQL agent as it's the most versatile
            return {
                "agent": "sql_agent",
                "reason": "Default selection due to parsing error",
                "query": query
            }
    
    def execute_agent(self, decision: Dict[str, Any]) -> str:
        """
        Execute the selected agent with the provided parameters.
        
        Args:
            decision: Dict containing agent selection and query
            
        Returns:
            The agent's response
        """
        agent_type = decision["agent"]
        query = decision["query"]
        
        print(f"\n🔄 Routing to {agent_type.upper()}")
        print(f"📝 Reason: {decision['reason']}")
        print("=" * 50)
        
        if agent_type == "rag_agent":
            # Run the RAG agent
            return self.rag_agent.answer_question(query).get("answer")
            
        elif agent_type == "sql_agent":
            # Run the SQL agent
            return self.sql_agent.test_react_agent(query)
            
        elif agent_type == "news_agent":
            # Run the news agent with stock information
            
            # Default values
            default_stock = "AAPL"
            default_start = "2024-06-01"
            default_end = "2024-07-31"
            
            print("\n📈 Stock Price and News Analysis")
            print("Please provide the following information:")
            
            # Get stock code with validation
            while True:
                stock_code = input(f"Enter stock symbol (default: {default_stock}): ").strip().upper()
                if not stock_code:
                    stock_code = default_stock
                    break
                if self.news_agent.validate_stock_symbol(stock_code):
                    break
                print("❌ Invalid stock symbol. Please enter 1-5 uppercase letters.")
            
            # Get start date with validation
            while True:
                start_date = input(f"Enter start date (YYYY-MM-DD) (default: {default_start}): ").strip()
                if not start_date:
                    start_date = default_start
                    break
                if self.news_agent.validate_date_format(start_date):
                    break
                print("❌ Invalid date format. Please use YYYY-MM-DD format.")
            
            # Get end date with validation
            while True:
                end_date = input(f"Enter end date (YYYY-MM-DD) (default: {default_end}): ").strip()
                if not end_date:
                    end_date = default_end
                    break
                if self.news_agent.validate_date_format(end_date):
                    break
                print("❌ Invalid date format. Please use YYYY-MM-DD format.")
                
            print(f"\n✅ Analysis parameters:")
            print(f"   Stock: {stock_code}")
            print(f"   Period: {start_date} to {end_date}")
            print("-" * 50)
            
            # Run the analysis
            result = self.news_agent.analyze_stock(stock_code, start_date, end_date)
            
            # Extract the final answer
            final_output = ""
            for message in reversed(result["messages"]):
                if isinstance(message, AIMessage) and hasattr(message, 'content'):
                    content = message.content
                    
                    # Look for messages that contain comprehensive analysis indicators
                    if ("comprehensive analysis" in content.lower() or 
                        "conclusion" in content.lower() or 
                        "final report" in content.lower() or
                        "analysis report" in content.lower() or
                        (content.count("segment") > 1 and "analysis" in content.lower())):
                        
                        # This is likely the comprehensive analysis
                        final_output = content
                        break
            
            # If no comprehensive analysis found, use the last AI message
            if not final_output:
                for message in reversed(result["messages"]):
                    if isinstance(message, AIMessage) and hasattr(message, 'content'):
                        final_output = message.content
                        break
                        
            return final_output
        else:
            return f"❌ Unknown agent type: {agent_type}"

def main():
    """Main function to run the supervisor agent."""
    print("🤖 Financial Analysis Supervisor Agent")
    print("=" * 50)
    print("This agent will route your financial questions to specialized agents:")
    print("1. RAG Agent: For questions about financial documents (10-K filings)")
    print("2. SQL Agent: For queries about financial metrics and structured data")
    print("3. News Agent: For analysis of stock price movements and news correlation")
    print("=" * 50)
    
    supervisor = SupervisorAgent()
    
    while True:
        # Get user query
        query = input("\n💬 Enter your financial question (or 'exit' to quit): ")
        
        if query.lower() in ['exit', 'quit', 'q']:
            print("👋 Goodbye!")
            break
            
        if not query.strip():
            continue
            
        try:
            # Route the query to the appropriate agent
            decision = supervisor.route_query(query)
            
            # Ask for user confirmation
            print(f"\n🤖 I recommend using the {decision['agent'].upper()} for your query.")
            print(f"📝 Reason: {decision['reason']}")
            
            while True:
                confirmation = input("\n✅ Would you like me to proceed with this agent? (yes/no): ").strip().lower()
                if confirmation in ["yes", "y"]:
                    # Execute the selected agent
                    print("\n⏳ Executing the selected agent...")
                    response = supervisor.execute_agent(decision)
                    
                    # Display the response
                    print("\n📊 Analysis Result:")
                    print("=" * 50)
                    print(response)
                    break
                elif confirmation in ["no", "n"]:
                    print("👌 No problem. Please ask another question or type 'exit' to quit.")
                    break
                else:
                    print("❓ Please enter 'yes' or 'no'.")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please try rephrasing your query.")
            
if __name__ == "__main__":
    main()
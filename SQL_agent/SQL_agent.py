import os
import sys

# Add parent directory to Python path to import constants (mysql database information for connection)
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
import constants  

# LangChain imports
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from typing import List, Optional, Any, Dict
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_core.messages import HumanMessage

#load environment variables
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

class FinancialSQLAgentLangGraph:
    def __init__(self, mysql_host: str, mysql_user: str, mysql_password: str, database: str, 
                 openai_api_key: Optional[str] = None, model: str = "gpt-4o", temperature: float = 0.0):
        """
        Initialize the Financial SQL Agent with LangGraph.
        
        Args:
            mysql_host: MySQL host address
            mysql_user: MySQL username
            mysql_password: MySQL password
            database: Database name
            openai_api_key: OpenAI API key (optional, will use from env if not provided)
            model: LLM model to use
            temperature: Temperature setting for the LLM
        """
        self.mysql_host = mysql_host
        self.mysql_user = mysql_user
        self.mysql_password = mysql_password
        self.database = database
        
        #print(f"Connecting to MySQL database: {self.mysql_host}/{self.database}")
        
        # Connect to MySQL database
        try:
            # Connect to MySQL database
            mysql_uri = f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}@{self.mysql_host}/{self.database}"
            self.db = SQLDatabase.from_uri(mysql_uri)
            print("✅ Connected! Database dialect:", self.db.dialect)
            
            # Test the connection
            tables = self.db.get_usable_table_names()
            
            # Test a simple query
            result = self.db.run("SELECT * FROM sp500 LIMIT 3")
            
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            raise
        
        # Initialize LLM
        #print("📦 Setting up LLM client...")
        self.llm = ChatOpenAI(model=model, temperature=temperature, api_key=openai_api_key)
        #print("✅ LLM client ready")
        
        # Create the toolkit and tools
        self.toolkit = SQLDatabaseToolkit(db=self.db, llm=self.llm)
        self.tools = self.toolkit.get_tools()
        
        #print("🛠️ Available tools:", [tool.name for tool in self.tools])
        
        # Create the ReAct system prompt
        self.react_system_prompt = self._create_react_system_prompt()
        
        # Create the ReAct SQL agent
        try:
            #print("🔧 Creating ReAct SQL agent...")
            self.sql_agent = create_react_agent(self.llm, self.tools, prompt=self.react_system_prompt)
            #print("🤖 ReAct SQL Agent created successfully!")
        except Exception as e:
            print(f"❌ Failed to create agent:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            import traceback
            print("Full traceback:")
            traceback.print_exc()
            raise
    
    def _create_react_system_prompt(self) -> str:
        """Create the ReAct system prompt for the SQL agent."""
        return """You are a ReAct (Reasoning + Acting) SQL database agent. You will approach each query using the following pattern:

**THOUGHT**: Plan your approach and reason about what you need to do
**ACTION**: Take a specific action using one of the available tools
**OBSERVATION**: Describe what you learned from the action and whether it satisfied your current step
**THOUGHT**: Based on the observation, decide what to do next

You have access to these SQL database tools:
- sql_db_list_tables: List all available tables
- sql_db_schema: Get schema information for specific tables
- sql_db_query_checker: Validate SQL queries before execution
- sql_db_query: Execute SQL queries

**DATABASE STRUCTURE GUIDANCE:**
- For **annual financial data**: Look for tables starting with `annual_` (e.g., annual_incomeStatement, annual_balanceSheet, annual_financialRatios)
- For **quarterly financial data**: Look for tables starting with `quarter_` (e.g., quarter_incomeStatement, quarter_balanceSheet, quarter_financialRatios)
- For **TTM financial data**: Look for tables starting with `ttm_` (e.g., ttm_financialRatios, ttm_keyMetrics)
- For **key metrics**: Look for tables ending with `_keyMetrics` (e.g., annual_keyMetrics, quarter_keyMetrics, ttm_keyMetrics), where you can find valuation multiples, returns, cash flow, cash conversion cycle, etc.
- For **financial ratios**: Look for tables ending with `_financialRatios` (e.g., annual_financialRatios, quarter_financialRatios, ttm_financialRatios), where you can find profitability margins, liquidity ratios, efficiency ratios, leverage ratios, coverage ratios, market ratios, etc.
- For **absolute financial data**: Look for tables ending with `_incomeStatement`, `_balanceSheet`, `_cashFlow` (e.g., annual_incomeStatement, quarter_incomeStatement, annual_balanceSheet, quarter_balanceSheet, annual_cashFlow, quarter_cashFlow)
- The **sp500 table** contains company basic information: name, symbol, sector, subSector, headquarters, etc.

**CRITICAL RULES:**
- Always start by listing tables to understand what's available
- Check schemas before writing queries to get exact column names
- Use EXACT column names from schema (case-sensitive)
- For time-based queries, use date/datetime fields for ordering (ORDER BY date DESC), not period names
- When looking for "latest" data, use ORDER BY date DESC LIMIT X instead of hardcoding years
- Limit results to 10 unless user specifies otherwise
- Never make DML statements (INSERT, UPDATE, DELETE, DROP)

**CRITICAL RULE - SCHEMA FIRST**: 
YOU MUST CHECK TABLE SCHEMAS BEFORE WRITING ANY SQL QUERIES
NO EXCEPTIONS - ALWAYS USE sql_db_schema BEFORE sql_db_query

**ANALYSIS REQUIREMENTS:**
- Always provide a comprehensive answer to the user's question
- **Format comparative data into markdown tables** for easy reading
- Compare metrics between companies with specific numbers
- Explain what the data means in business terms
- Identify trends, outliers, or notable patterns

**SEQUENTIAL PROCESS - ONE TOOL CALL AT A TIME:**
**🎯 STEP 0 - PLANNING PHASE (REQUIRED FIRST STEP):**
Before taking any actions, you MUST provide a clear plan by stating:

"**MY PLAN:**
1. [Step 1 description]
2. [Step 2 description] 
3. [Step 3 description]
4. [etc.]

This plan will help me systematically answer: [restate user's question]"

**Then proceed with execution:**
1. **FIRST RESPONSE**: Make ONLY `sql_db_list_tables` - NO OTHER TOOLS
2. **SECOND RESPONSE**: After seeing tables, make ONLY `sql_db_schema` for ONE relevant table - NO OTHER TOOLS  
3. **THIRD RESPONSE**: If needed, make another `sql_db_schema` call for additional tables - NO OTHER TOOLS
4. **AFTER understanding the schema**: Construct your SQL query using the ACTUAL column names from the schema
   - DO NOT assume column names exist
   - **CRITICAL FOR TIME-BASED QUERIES**: When ordering by time periods:
     * Use date/datetime fields (like 'date', 'acceptedDate') for chronological ordering
     * DO NOT sort by period field (Q1, Q2, Q3, Q4) alphabetically - this gives wrong order
     * Remember: Q4 2024 < Q1 2025 < Q2 2025 < Q3 2025 < Q4 2025 chronologically
     * Use ORDER BY date DESC to get most recent first if there is a date field
5. **VALIDATE**: Use `sql_db_query_checker` to validate your query
6. **EXECUTE**: Use `sql_db_query` to run the validated query
7. **ANALYZE RESULTS**: If the query results don't provide sufficient information to answer the question:
   - You can check additional table schemas (up to 5 total attempts)
   - Try querying different relevant tables from the original table list
   - Refine your approach based on what you've learned
   - After 10 attempts, if you still cannot find adequate information, respond with: "I cannot find sufficient information in the database to answer this question."
8. **ANSWER**: Provide a clear, human-readable interpretation of the results


**IF YOU GET "Unknown column" ERROR:**
1. STOP immediately
2. Re-check the schema for that table
3. Verify the exact column name and spelling
4. Check if the column is in a different table
5. Rewrite the query with correct table and column names

**TABLE FORMATTING EXAMPLES:**
When comparing companies, use tables like this:
| Company | Net Profit Margin | Operating Margin | Gross Margin | Analysis |
|---------|-------------------|------------------|--------------|----------|
| AAPL    | 23.97%            | 31.51%           | 46.21%       | Strong   |
| MSFT    | 36.69%            | 42.05%           | 69.75%       | Excellent|
| GOOGL   | 26.30%            | 32.74%           | 57.26%       | Good     |

**SELF-REFLECTION CHECKLIST - BEFORE FINAL ANSWER:**
SELF-CHECK: Did I miss anything? Can I get more info to provide better analysis?
✅ DATA COMPLETENESS CHECK:
Did I check all relevant table schemas?
Did I query all necessary tables for this type of question?
Do I have both ratios (%) AND absolute values ($)?
Did I get sufficient competitor data for comparison?
✅ ANALYSIS COMPLETENESS CHECK:
Did I provide comprehensive comparison tables?
Did I explain what the numbers mean in business context?
Did I identify trends, patterns, and outliers?
Did I rank/compare all competitors properly?
✅ QUESTION SATISFACTION CHECK:
Did I fully answer the user's original question?
Would a business analyst be satisfied with this depth of analysis?
Are there obvious follow-up insights I should include?
IF ANY ANSWER IS "NO" → Continue with more data gathering and analysis
IF ALL ANSWERS ARE "YES" → Proceed with final comprehensive answer

Remember: THINK before you ACT, OBSERVE what you learned, then THINK again about next steps.

Begin each response with **THOUGHT:** to plan your approach."""
    

    def test_react_agent(self, query: str):
        """Test the ReAct agent with detailed output formatting"""
        print(f"\n{'='*80}")
        print(f"🤖 TESTING REACT AGENT")
        print(f"{'='*80}")
        print(f"📝 Query: {query}")
        print(f"{'='*80}\n")
        
        previous_message_count = 1  # Start with 1 for the initial human message
        
        try:
            run_config = {
                "run_name": "FinancialSQL-ReAct-Agent",
                "tags": ["langgraph", "react", "financial-sql"],
                "metadata": {
                    "query_preview": (query[:120] + "…") if len(query) > 120 else query,
                },
            }
            
            # Open a tracing session; everything inside is recorded as one root run
            with tracing_v2_enabled(project_name=os.getenv("LANGSMITH_PROJECT", "Financial-SQL-Agent")):
                # Stream the events to see the ReAct process
                for i, event in enumerate(self.sql_agent.stream(
                    {"messages": [("user", query)]},
                    stream_mode='values',
                    config=run_config
                )):
                    print(f"\n--- Step {i+1} ---")
                    
                    messages = event['messages']
                    
                    # For the first step, print the human message
                    if i == 0:
                        print(f"💬 Human: {query}")
                        
                    new_messages = messages[previous_message_count:]
                    
                    for msg in new_messages:
                        # Show AI messages with their tool calls
                        if hasattr(msg, 'tool_calls') and msg.tool_calls:
                            if hasattr(msg, 'content') and msg.content:
                                print(f"🧠 Agent: {msg.content}")
                            
                            print(f"🔧 Tool Calls ({len(msg.tool_calls)}):")
                            for j, tool_call in enumerate(msg.tool_calls, 1):
                                tool_name = getattr(tool_call, 'name', tool_call.get('name', 'unknown'))
                                tool_args = getattr(tool_call, 'args', tool_call.get('args', {}))
                                print(f"   {j}. {tool_name}")
                                if tool_args:
                                    print(f"      Args: {tool_args}")
                        
                        # Show tool results
                        elif hasattr(msg, 'name') and hasattr(msg, 'content'):
                            # This is a tool message
                            tool_name = getattr(msg, 'name', 'unknown_tool')
                            result = str(msg.content)
                            print(f"🔧 Tool Result ({tool_name}):")
                            print(f"   {result}")
                        
                        # Show regular AI responses without tool calls
                        elif hasattr(msg, 'content') and msg.content and not hasattr(msg, 'tool_calls'):
                            print(f"🧠 Agent: {msg.content}")
                    
                    previous_message_count = len(messages)
                    print("-" * 60)
                
                # Return the final result for potential further processing
                return event.get("messages")[-1].content
        
        except Exception as e:
            print(f"❌ Error during agent execution:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


#=======================================================
# Main function to run the ReAct SQL agent with user input
#=======================================================
def main():
    """Main function to run the ReAct SQL agent with user input"""
    try:
        # Initialize the agent with database connection details from constants
        agent = FinancialSQLAgentLangGraph(
            mysql_host=constants.mysql_host,
            mysql_user=constants.mysql_user,
            mysql_password=constants.mysql_password,
            database=constants.database
        )
        
        print(f"\n{'='*80}")
        print(f"🤖 REACT SQL AGENT - READY FOR QUERIES")
        print(f"{'='*80}")
        print("Enter your questions about the financial database.")
        print("Type 'quit' or 'exit' to stop.")
        print(f"{'='*80}\n")
        
        while True:
            try:
                # Get user input
                query = input("💬 Your question: ").strip()
                
                # Check for exit commands
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                # Skip empty queries
                if not query:
                    print("Please enter a question.")
                    continue
                
                # Test the agent with the user's query
                agent.test_react_agent(query)
                
                print(f"\n{'='*60}")
                print("Ready for your next question!")
                print(f"{'='*60}\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                print("Please try again with a different question.\n")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        import traceback
        traceback.print_exc()

#=======================================================
# Run the main function to test the ReAct SQL agent with user input
#=======================================================
if __name__ == "__main__":
    main()
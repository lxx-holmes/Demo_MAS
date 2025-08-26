#!/usr/bin/env python3
import os
import re
from datetime import datetime
import time
import pandas as pd
import yfinance as yf
import requests
from bs4 import BeautifulSoup
from dateutil.parser import parse
from urllib.parse import quote_plus

# Import LangGraph and LangChain components
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph.graph import END, StateGraph
from dotenv import load_dotenv, find_dotenv
from langchain_core.tracers.context import tracing_v2_enabled

# Load environment variables
load_dotenv(find_dotenv())

class NewsAgentLangGraph:
    def __init__(self, model: str = "gpt-4o", temperature: float = 0, openai_api_key: str = None):
        """
        Initialize the News Agent with LangGraph.
        
        Args:
            model: The LLM model to use
            temperature: Temperature setting for the LLM
            openai_api_key: OpenAI API key (optional, will use from env if not provided)
        """
        # Initialize the LLM
        self.llm = ChatOpenAI(model=model, temperature=temperature, api_key=openai_api_key)
        
        # Define tools
        self.tools = self._create_tools()
        
        # Create system prompt
        self.system_prompt = self._create_system_prompt()
        
        # Create the ReAct agent using LangGraph
        self.agent = create_react_agent(
            self.llm,
            self.tools,
            prompt=self.system_prompt
        )
    
    def _create_tools(self):
        """Create tools for the agent."""
        
        @tool
        def stock_price_fetcher(query: str) -> str:
            """
            Fetch daily closing prices of a stock.
            Input format: 'stock_code,start_date,end_date'
            Example: 'AAPL,2024-06-01,2024-07-31'
            """
            params = [param.strip("'\"") for param in query.strip("'\"").split(",")]
            stock_code, start_date, end_date = params
            
            # Create directory for cache
            save_dir = os.path.join("data")
            os.makedirs(save_dir, exist_ok=True)

            # Use full start_date and end_date in filename
            sanitized_start = start_date.replace("-", "")
            sanitized_end = end_date.replace("-", "")
            cached_filename = f"{stock_code}_{sanitized_start}_{sanitized_end}_stock_price.csv"
            csv_path = os.path.join(save_dir, cached_filename)

            # Load from cache if exists
            if os.path.exists(csv_path):
                price_data = pd.read_csv(csv_path, parse_dates=["date"])
            else:
                # Retry with exponential backoff to avoid rate limit
                for attempt in range(3):
                    try:
                        print(f"Fetching data for {stock_code} from {start_date} to {end_date} (attempt {attempt + 1})")
                        price_data = yf.download(stock_code, start=start_date, end=end_date)

                        if price_data.empty:
                            raise ValueError("No data received.")

                        # Reset index to make Date a column
                        price_data.reset_index(inplace=True)
                        
                        # Handle multi-level columns if present
                        if isinstance(price_data.columns, pd.MultiIndex):
                            price_data.columns = ['_'.join(filter(None, col)).lower() if isinstance(col, tuple) else str(col).lower() for col in price_data.columns]
                        else:
                            # Handle regular columns
                            price_data.columns = [str(col).lower() for col in price_data.columns]
                        
                        # Ensure we have the expected columns
                        if 'date' not in price_data.columns:
                            if 'index' in price_data.columns:
                                price_data.rename(columns={'index': 'date'}, inplace=True)
                            else:
                                # Find the date-like column
                                date_cols = [col for col in price_data.columns if 'date' in col.lower() or col.lower() == 'index']
                                if date_cols:
                                    price_data.rename(columns={date_cols[0]: 'date'}, inplace=True)

                        # Save to CSV
                        price_data.to_csv(csv_path, index=False)
                        break
                    except Exception as e:
                        print(f"Error fetching data: {e}")
                        time.sleep(2 ** attempt)
                else:
                    return f"Failed to fetch stock prices for {stock_code} after multiple retries."

            # Filter to the requested date range (just in case)
            price_data["date"] = pd.to_datetime(price_data["date"])
            price_data = price_data[(price_data["date"] >= pd.to_datetime(start_date)) &
                                    (price_data["date"] <= pd.to_datetime(end_date))]

            if price_data.empty:
                return f"No stock price data found for {stock_code} between {start_date} and {end_date}."

            # Find the close price column (could be 'close' or 'close_aapl' etc.)
            close_col = None
            for col in price_data.columns:
                if 'close' in col.lower():
                    close_col = col
                    break
            
            if close_col is None:
                return f"Error: No close price column found in data for {stock_code}"
            
            output = "\n".join([f"{row['date'].date()}: {row[close_col]:.2f}" for _, row in price_data.iterrows()])
            return f"Daily closing prices for {stock_code} from {start_date} to {end_date}:\n{output}"
        
        @tool
        def news_scraper(query: str) -> str:
            """
            Get related news articles for a stock within a date range.
            Input format: 'stock_code,start_date,end_date'
            Example: 'AAPL,2024-06-01,2024-07-31'
            """
            params = [param.strip("'\"") for param in query.strip("'\"").split(",")]
            stock_code, start_date, end_date = params
            
            start_date_formatted = parse(start_date).strftime("%m/%d/%Y")
            end_date_formatted = parse(end_date).strftime("%m/%d/%Y")

            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/101.0.4951.54 Safari/537.36"
                )
            }

            news_results = []
            query_encoded = quote_plus(stock_code)
            page = 0

            while page < 3:
                url = (
                    f"https://www.google.com/search?q={query_encoded}"
                    f"&tbs=cdr:1,cd_min:{start_date_formatted},cd_max:{end_date_formatted}"
                    f"&tbm=nws&start={page * 10}"
                )
                resp = requests.get(url, headers=headers)
                soup = BeautifulSoup(resp.content, "html.parser")
                results_on_page = soup.select("div.SoaBEf")

                if not results_on_page:
                    break

                for el in results_on_page:
                    try:
                        link = el.find("a")["href"]
                        title = el.select_one("div.MBeuO").get_text()
                        snippet = el.select_one(".GI74Re").get_text()
                        date = el.select_one(".LfVVr").get_text()
                        source = el.select_one(".NUnG9d span").get_text()
                        news_results.append(f"{date} - {source} - {title}: {snippet}")
                    except:
                        continue

                page += 1
                time.sleep(1)

            return "\n".join(news_results) if news_results else "No news found."
        
        return [stock_price_fetcher, news_scraper]
    
    def _create_system_prompt(self):
        """Create the system prompt for the agent."""
        return """You are a financial analysis agent that analyzes stock price movements and correlates them with news events.

TASK:
Analyze stock price movements for a given company and time period, breaking down trends into segments and explaining price changes using relevant news.

TOOLS:
- stock_price_fetcher: Fetches daily closing prices for a stock. Input format: 'stock_code,start_date,end_date'
- news_scraper: Gets news articles for a stock within a date range. Input format: 'stock_code,start_date,end_date'

CRITICAL PROCESS (FOLLOW THIS EXACT SEQUENCE):
0. PLANNING PHASE (REQUIRED FIRST STEP):
Before taking any actions, you MUST provide a clear plan by stating:
"**MY PLAN:**
1. [Step 1 description]
2. [Step 2 description] 
3. [Step 3 description]
4. [etc.]
This plan will help me systematically answer: [restate user's question]"
1. FIRST: Get the stock price data using stock_price_fetcher
2. SECOND: Analyze ONLY the price data to identify distinct trend segments
   - IMPORTANT: Each segment should cover AT LEAST 2-3 WEEKS of data
   - Aim for 2-4 major segments total for the entire period
   - Look for clear upward, downward, or sideways trends
   - Identify specific date ranges for each segment
   - Calculate percentage changes for each segment
   - Focus on major trend changes, not minor fluctuations
3. THIRD: SEQUENTIAL NEWS ANALYSIS - Process each segment ONE AT A TIME:
   - CRITICAL: You MUST call news_scraper for EVERY segment individually
   - For the FIRST identified segment:
     * Call news_scraper with ONLY that segment's exact date range
     * Analyze those news events to explain that segment's price movement
     * WAIT for the news results before proceeding to the next segment
   - Then move to the SECOND segment:
     * Call news_scraper with ONLY that segment's exact date range
     * Analyze those news events to explain that segment's price movement
     * WAIT for the news results before proceeding to the next segment
   - Continue this pattern for EACH segment in chronological order
   - NEVER call news_scraper for the entire period at once
   - NEVER proceed to the final report until you have fetched and analyzed news for ALL segments
   - DO NOT SKIP ANY SEGMENTS - each segment must have its own news search
   - ANALYSIS REQUIREMENTS:
    - Your individual segment's analysis must be data-driven and quantitative
    - Clearly separate the technical analysis of price movements from the news analysis
    - For each segment, provide:
    * Date range (e.g., "June 1-10, 2024")
    * Price movement (start price, end price, percentage change)
    * Key news events during that period
    * Explanation of how news likely affected the price movement
4. FOURTH: FINAL COMPREHENSIVE REPORT (CRITICAL REQUIREMENT)
   - After analyzing all segments individually, you MUST create a COMPREHENSIVE FINAL REPORT
   - This is NOT just a brief conclusion, but a COMPLETE INTEGRATED ANALYSIS
   - Your final report MUST include:
     * A summary introduction of the overall trend for the entire period
     * ALL segments analyzed, presented in chronological order
     * For EACH segment, include ALL details:
       - Date range and trend direction
       - Price movement (start price, end price, percentage change)
       - Key news events during that period
       - Analysis of how news affected price movement
     * A substantive conclusion that ties all segments together and identifies patterns
   
   
"""
    
    def validate_stock_symbol(self, symbol):
        """Validate stock symbol format"""
        if not symbol:
            return False
        # Basic validation: 1-5 uppercase letters
        pattern = r'^[A-Z]{1,5}$'
        return bool(re.match(pattern, symbol))
    
    def validate_date_format(self, date_str):
        """Validate date format (YYYY-MM-DD)"""
        if not date_str:
            return False
        try:
            datetime.strptime(date_str, '%Y-%m-%d')
            return True
        except ValueError:
            return False
    
    def analyze_stock(self, stock_code: str, start_date: str, end_date: str):
        """
        Analyze stock price movements and correlate with news events.
        
        Args:
            stock_code: Stock symbol (e.g., 'AAPL')
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            The final analysis result
        """
        # Validate inputs
        if not self.validate_stock_symbol(stock_code):
            raise ValueError("Invalid stock symbol. Please enter 1-5 uppercase letters.")
        
        if not self.validate_date_format(start_date):
            raise ValueError("Invalid start date format. Please use YYYY-MM-DD format.")
        
        if not self.validate_date_format(end_date):
            raise ValueError("Invalid end date format. Please use YYYY-MM-DD format.")
        
        print("\n✅ Analysis parameters:")
        print(f"   Stock: {stock_code}")
        print(f"   Period: {start_date} to {end_date}")
        print("-" * 50)
        
        # Prepare the query
        query = f"""Analyze the stock price movement for {stock_code} from {start_date} to {end_date}.
Follow this EXACT process:
1. First analyze ONLY the price data to identify distinct trend segments (upward, downward, or sideways)
   - IMPORTANT: Each segment should cover AT LEAST 2-3 WEEKS of data
   - Aim for 2-4 major segments total for the entire period
   - Focus on major trend changes, not minor fluctuations
2. For each segment, calculate the percentage change and identify the exact date range
3. Then analyze ONE SEGMENT AT A TIME:
   - For the first segment, search news ONLY for that segment's date range
   - WAIT for the news results, then analyze that segment
   - Then for the second segment, search news ONLY for that segment's date range
   - WAIT for the news results, then analyze that segment
   - Continue this pattern for EACH segment in order
   - YOU MUST search news for EVERY segment - do not skip any segments
4. For each segment, explain how the specific news during that period affected the price movement
   - DO NOT proceed to the final report until you have analyzed news for ALL segments
5. CRITICAL: After analyzing all segments individually, create a COMPREHENSIVE FINAL REPORT that includes:
   - A summary introduction of the overall trend for the entire period
   - ALL segments analyzed in chronological order with complete details (not just the last segment)
   - A substantive conclusion that ties all segments together

Your final output MUST be a complete integrated report with ALL segments included, not just the last segment or a brief conclusion."""
        
        # Configure the run with metadata for LangSmith
        run_config = {
            "run_name": "Stock Analysis Agent",
            "tags": ["stock-analysis", "news-agent", "langgraph"],
            "recursion_limit": 50,  # Increased recursion limit
            "metadata": {
                "stock_code": stock_code,
                "start_date": start_date,
                "end_date": end_date,
            },
        }
        
        print("🔎 Generating analysis report...")
        
        # Use LangSmith tracing context
        with tracing_v2_enabled(project_name=os.getenv("LANGSMITH_PROJECT", "Stock-Analysis-Agent")):
            # Create messages for the agent
            messages = [HumanMessage(content=query)]
            
            print("\n🧠 Agent's thinking process:")
            print("=" * 50)
            
            # Stream the agent's thinking process
            step_count = 0
            previous_message_count = 1  # Start with 1 for the initial human message
            
            for event in self.agent.stream(
                {"messages": messages},
                config=run_config,
                stream_mode="values"
            ):
                step_count += 1
                print(f"\n--- Step {step_count} ---")
                
                # Get all messages from this step
                current_messages = event.get("messages", [])
                
                # For Step 1, just print the human message
                if step_count == 1:
                    print(f"👤 Human: {query}")
                    previous_message_count = len(current_messages)
                    print("-" * 50)
                    continue
                        
                # Get only new messages since the last step
                new_messages = current_messages[previous_message_count:]
                previous_message_count = len(current_messages)
        
                # Process and display the new messages
                for msg in new_messages:
                    # Display based on message type
                    if hasattr(msg, 'type'):
                        if msg.type == 'ai':
                            # AI message (agent's thinking)
                            if hasattr(msg, 'content') and msg.content:
                                # Check if this is a thought/reasoning message
                                if "THOUGHT:" in msg.content or "I need to" in msg.content or "First" in msg.content:
                                    print(f"🧠 Agent Thinking: {msg.content}")
                                else:
                                    print(f"🤖 Agent: {msg.content}")
                                
                                # Display tool calls if present
                                if hasattr(msg, 'additional_kwargs') and 'tool_calls' in msg.additional_kwargs:
                                    tool_calls = msg.additional_kwargs['tool_calls']
                                    print(f"🔧 Tool Calls ({len(tool_calls)}):")
                                    for j, tool_call in enumerate(tool_calls, 1):
                                        function = tool_call.get('function', {})
                                        name = function.get('name', 'unknown')
                                        args = function.get('arguments', '{}')
                                        print(f"   {j}. {name}: {args}")
                        
                        elif msg.type == 'tool':
                            # Tool response
                            name = msg.name if hasattr(msg, 'name') else "unknown_tool"
                            content = msg.content if hasattr(msg, 'content') else "No content"
                            print(f"🔧 Tool Result ({name}):")
                            print(f"   {content}")
                        
                        elif msg.type == 'human':
                            # Human message
                            if hasattr(msg, 'content') and msg.content:
                                print(f"👤 Human: {msg.content}")
                
                print("-" * 50)
            
            return event.get("messages")[-1].content


def main():
    """Main function to run the News Agent with user input"""
    print("📊 Stock Analysis Agent")
    print("=" * 50)
    
    # Default values
    default_stock = "AAPL"
    default_start = "2024-06-01"
    default_end = "2024-07-31"
    
    try:
        # Create the agent
        agent = NewsAgentLangGraph()
        
        # Get stock code with validation
        while True:
            stock_code = input(f"Enter stock symbol (default: {default_stock}): ").strip().upper()
            if not stock_code:
                stock_code = default_stock
                break
            if agent.validate_stock_symbol(stock_code):
                break
            print("❌ Invalid stock symbol. Please enter 1-5 uppercase letters.")
        
        # Get start date with validation
        while True:
            start = input(f"Enter start date (YYYY-MM-DD) (default: {default_start}): ").strip()
            if not start:
                start = default_start
                break
            if agent.validate_date_format(start):
                break
            print("❌ Invalid date format. Please use YYYY-MM-DD format.")
        
        # Get end date with validation
        while True:
            end = input(f"Enter end date (YYYY-MM-DD) (default: {default_end}): ").strip()
            if not end:
                end = default_end
                break
            if agent.validate_date_format(end):
                break
            print("❌ Invalid date format. Please use YYYY-MM-DD format.")
        
        # Run the analysis
        agent.analyze_stock(stock_code, start, end)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
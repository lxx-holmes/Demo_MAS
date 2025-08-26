# Financial Multi-Agent System (MAS)

A sophisticated multi-agent system for comprehensive financial analysis, combining specialized AI agents for different types of financial data processing and analysis.

## 🚀 System Overview

This project implements a Multi-Agent System (MAS) architecture where a supervisor agent intelligently routes user queries to specialized agents based on the query's nature:

```
User Query → Supervisor Agent → Specialized Agent → Analysis Result
```

## 🤖 Agent Components

### 1. Supervisor Agent
- **Role**: Routes user queries to the appropriate specialized agent
- **Features**:
  - Intelligent query analysis and routing
  - Confirmation mechanism for agent selection
  - Comprehensive error handling

### 2. RAG Agent (Financial Document Analysis)
- **Role**: Analyzes SEC filings (10-K reports) using Retrieval Augmented Generation
- **Features**:
  - Semantic search on document chunks using vector embeddings
  - SQL database integration for structured document queries
  - Comprehensive citations for verification
  - Handles questions about company descriptions, business models, risk factors, etc.

### 3. SQL Agent (Financial Data Analysis)
- **Role**: Queries structured financial data from SQL database
- **Features**:
  - ReAct (Reasoning + Acting) pattern for systematic analysis
  - Access to financial ratios, income statements, balance sheets, cash flows
  - S&P 500 company information analysis
  - Handles questions about financial metrics, ratios, or comparing multiple companies

### 4. News Agent (Stock Price & News Analysis)
- **Role**: Analyzes stock price movements and correlates them with news events
- **Features**:
  - Stock price data retrieval via yfinance
  - News article fetching and analysis
  - Correlation between price movements and news events
  - Handles questions about stock price trends and news impact

## 📋 Installation & Setup

### Prerequisites
- Python 3.8+
- MySQL database access (for SQL Agent)
- OpenAI API key

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd demo_MAS_v3
```

2. **Set up environment variables**
```bash
# Create .env file with your OpenAI API key
echo "OPENAI_API_KEY=your-openai-api-key" > .env
```

3. **Install dependencies for each agent**
```bash
# For RAG Agent
pip install -r RAG_agent/requirements.txt

# For News Agent
pip install -r news_agent/requirements.txt

# For Supervisor and SQL Agent
pip install langchain langchain-openai langgraph python-dotenv pymysql
```

## 🔧 Usage

Run the supervisor agent to start the system:

```bash
python supervisor_agent.py
```

### Example Queries

#### For RAG Agent
- "What are Apple's main revenue sources in their latest filing?"
- "What risk factors does Tesla mention in their 10-K?"
- "Describe Microsoft's business model based on their financial reports."

#### For SQL Agent
- "Compare the profit margins of Apple, Microsoft, and Google."
- "What are the top 5 companies by market cap in the S&P 500?"
- "Show me the financial ratios for Tesla over the past 3 years."

#### For News Agent
- "Analyze Apple stock price movements and news from June 1 to July 31, 2024."
- "How did Tesla stock react to news events last month?"
- "What news events correlated with significant price changes for Amazon?"

## 🏗️ Project Structure

```
demo_MAS_v3/
├── constants.py                # Database connection constants
├── supervisor_agent.py         # Main supervisor agent
├── RAG_agent/                  # Financial document analysis agent
│   ├── RAG_agent.py            # RAG agent implementation
│   ├── rag_database.db         # SQLite database with document chunks
│   ├── README.md               # RAG agent documentation
│   └── requirements.txt        # RAG agent dependencies
├── SQL_agent/                  # Financial data query agent
│   └── SQL_agent.py            # SQL agent implementation
└── news_agent/                 # Stock price and news analysis agent
    ├── news_agent.py           # News agent implementation
    └── requirements.txt        # News agent dependencies
```

## 🔍 Technical Details

- **LangChain & LangGraph**: Framework for building agent workflows
- **OpenAI GPT-4o**: Primary LLM for all agents
- **Vector Embeddings**: SentenceTransformers for semantic search
- **SQLite & MySQL**: Databases for document storage and financial data
- **yfinance & BeautifulSoup**: Stock data and news retrieval

## 📊 Database Schema

### RAG Agent Database (SQLite)
- `document_chunks`: Contains SEC filing chunks with vector embeddings

### SQL Agent Database (MySQL)
- Financial data tables including:
  - Company information
  - Financial ratios
  - Income statements
  - Balance sheets
  - Cash flow statements

## 🛠️ Customization

- **Model Selection**: Change the LLM model in each agent's initialization
- **Database Connection**: Update constants.py with your database credentials
- **Agent Parameters**: Modify temperature and other parameters in agent initialization


## 🙏 Acknowledgments

- LangChain & LangGraph for the agent framework
- OpenAI for GPT-4o language model
- yfinance for stock data retrieval

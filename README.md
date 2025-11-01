# 🧠 AI-Powered Product Research & Recommendation System

### 🚀 Overview

This project aims to build a **generalized AI-driven product advisor** that helps users make smarter purchase decisions by automatically researching, analyzing, and comparing products across multiple sources.

Whether it’s an **air purifier, laptop, or washing machine**, the system evaluates each product based on technical requirements, user context (e.g., room size, location, budget), environmental factors, and both initial and operating expenses.

---

## 🏗️ System Architecture

### 🔹 Key Components

1. **Frontend / User Interface**

   * User-friendly interface built with **Streamlit**, **React**, or **Next.js**.
   * Supports both **text** and **voice** interactions.
   * Allows users to specify preferences such as:

     * Product type (e.g., Air Purifier)
     * Context parameters (e.g., room size, pollution level)
     * Budget constraints

2. **Controller Agent (Orchestrator)**

   * Central brain managing the flow between all specialized agents.
   * Parses user input, routes tasks to the right agents, and aggregates responses.
   * Built using **LangGraph** or **LangChain** for multi-agent coordination.

3. **Specialized Agents**

   * **Context Understanding Agent:** Interprets user intent and extracts key details.
   * **Data Fetcher Agent:** Collects data from APIs (Amazon, Flipkart, pollution APIs, etc.) and the web (via **Tavily** or **SerpAPI**).
   * **Product Filter Agent:** Removes irrelevant or duplicate products based on constraints.
   * **Technical Evaluator Agent:** Compares specs (e.g., airflow, coverage area, power usage).
   * **Cost & Efficiency Agent:** Estimates total cost of ownership (purchase + maintenance).
   * **Review Analysis Agent:** Summarizes pros and cons from user reviews.
   * **Context Awareness Agent:** Adjusts recommendations using local environmental or usage data.
   * **Recommendation Engine:** Ranks and scores products using a weighted algorithm based on multiple factors.

4. **Memory & Data Layer**

   * **Redis**, **MongoDB**, or **Pinecone** for saving states, preferences, and caching product data.
   * Stores conversation memory, ensuring personalized recommendations.

5. **Backend & Hosting**

   * Deployed via **Azure Functions**, **AWS Lambda**, or **GCP Cloud Run** for scalability.
   * Integrated with **Prometheus** or **OpenAI monitoring** for performance tracking.

---

## ⚙️ Technology Stack

| Layer             | Technologies                                                   |
| ----------------- | -------------------------------------------------------------- |
| **Frontend**      | Streamlit / React / Next.js                                    |
| **Orchestration** | LangGraph / LangChain                                          |
| **Data & APIs**   | Tavily, SerpAPI, Amazon API, Flipkart API, Pollution Data APIs |
| **Storage**       | Redis / MongoDB / Pinecone                                     |
| **Computation**   | Python (Pandas, NumPy, Scikit-learn)                           |
| **LLM Models**    | OpenAI GPT-4/5, Claude, Gemini                                 |
| **Deployment**    | Azure Functions / AWS Lambda                                   |
| **Monitoring**    | Prometheus, Grafana, OpenAI Usage Analytics                    |

---

## 🔄 Data Flow

1. **User Input →** Controller Agent interprets request.
2. **Context Agent →** Extracts environment & product parameters.
3. **Data Fetcher Agent →** Retrieves specs, prices, and pollution or performance data.
4. **Evaluator & Filter Agents →** Clean, filter, and analyze fetched data.
5. **Recommendation Engine →** Scores and ranks products.
6. **Response Generator →** Returns final summary & product suggestions to the user.

*(Refer to the architecture diagram for visual flow.)*

---

## 🧩 Example Use Case: Air Purifier for Greater Noida

**User Input:**

> "I want an air purifier for my 12×18×9 ft room in Greater Noida under ₹10,000."

**System Workflow:**

1. Detect location → Fetch pollution data (e.g., AQI).
2. Calculate required CADR (Clean Air Delivery Rate) based on room volume.
3. Search e-commerce APIs for air purifiers within the budget.
4. Filter based on CADR, energy efficiency, noise level, filter type.
5. Rank products considering performance, maintenance cost, and reviews.
6. Output top 3 recommendations with cost breakdown and rationale.

---

## 🔧 Setup & Installation

```bash
# Clone repository
git clone https://github.com/<your-username>/ai-product-researcher.git
cd ai-product-researcher

# Create environment
python -m venv venv
source venv/bin/activate  # (use venv\Scripts\activate on Windows)

# Install dependencies
pip install -r requirements.txt
```

---

## 🧠 Future Enhancements

* Add **voice assistant** support (Whisper + TTS)
* Integrate **price trend prediction**
* Introduce **auto-comparison charts** using Recharts/Plotly
* Add **personalized memory layer** per user
* Multi-platform integration (mobile app, browser extension)

---

## 📊 Example Output

**Top 3 Air Purifiers for Your Use Case**

| Rank | Product           | Price   | CADR      | Coverage  | Maintenance | Review Summary                           |
| ---- | ----------------- | ------- | --------- | --------- | ----------- | ---------------------------------------- |
| 1    | Philips AC1215/20 | ₹9,999  | 270 m³/hr | 333 sq ft | ₹1,200/year | Great balance of price & coverage        |
| 2    | Coway Sleek Pro   | ₹10,499 | 303 m³/hr | 355 sq ft | ₹1,800/year | Excellent reviews, slightly above budget |
| 3    | Mi Air Purifier 3 | ₹9,499  | 380 m³/hr | 400 sq ft | ₹1,500/year | Best airflow, good value                 |

---

export PYTHONPATH="src"
uv run langgraph dev  
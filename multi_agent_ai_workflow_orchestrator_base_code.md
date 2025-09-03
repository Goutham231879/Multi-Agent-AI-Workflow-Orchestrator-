# Multi-Agent AI Workflow Orchestrator — Base Code

This canvas contains a minimal, opinionated starter for a **Multi-Agent AI Workflow Orchestrator** that demonstrates how to wire together:

- **LangChain** (for chains and agent tools)
- **LlamaIndex** (for document indexing & retrieval)
- **AutoGen**-style agent patterns (simple multi-agent coordination)
- A tiny **MCP** ("Minimal Coordination Protocol") module that acts as a lightweight orchestrator/control plane for workflows

> This is base code to help you prototype multi-agent AI workflows. It’s intentionally simple and synchronous — production should add error handling, retries, authentication, background workers, and observability.

---

## Goals

- Demonstrate a pluggable `Agent` interface.
- Provide two example agents: `RetrievalAgent` (uses LlamaIndex) and `LLMAgent` (uses LangChain/LLM).
- Provide an `Orchestrator` (MCP) that schedules and routes messages between agents and aggregates results.
- Provide example workflows and a small CLI / FastAPI entrypoint.

---

## File tree

```
multi-agent-orch/
├─ backend/
│  ├─ app/
│  │  ├─ orchestrator.py      # MCP: coordination / workflow engine
│  │  ├─ agents/
│  │  │  ├─ __init__.py
│  │  │  ├─ base_agent.py     # Agent interface
│  │  │  ├─ llm_agent.py      # LLM agent (LangChain wrapper)
│  │  │  └─ retrieval_agent.py# Retrieval agent (LlamaIndex wrapper)
│  │  ├─ workflows.py        # Example workflows
│  │  └─ main.py             # FastAPI app + endpoints to run workflows
│  └─ requirements.txt
└─ README.md
```

---

## backend/requirements.txt

```
fastapi
uvicorn[standard]
openai
langchain
llama-index
pydantic
requests
python-dotenv
```

---

## backend/app/agents/base_agent.py

```python
from typing import Any, Dict

class BaseAgent:
    """Abstract agent interface for the orchestrator.
    Agents receive a `task` dict and return a `result` dict.
    Keep implementations small and idempotent.
    """

    def __init__(self, name: str):
        self.name = name

    async def run(self, task: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
```

---

## backend/app/agents/llm_agent.py

```python
import os
from typing import Dict, Any
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from .base_agent import BaseAgent

class LLMAgent(BaseAgent):
    def __init__(self, name: str = "llm-agent", model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        super().__init__(name)
        api_key = os.getenv("OPENAI_API_KEY")
        # ChatOpenAI client (LangChain) — configure model as needed
        self.client = ChatOpenAI(model_name=model_name, temperature=temperature, openai_api_key=api_key)

    async def run(self, task: Dict[str, Any]) -> Dict[str, Any]:
        prompt = task.get("prompt") or task.get("question") or ""
        # simple chat call via LangChain
        response = await self.client.agenerate([{
            "messages": [{"role":"user","content": prompt}]
        }])
        # agenerate returns generations structure; pick text
        text = response.generations[0][0].text if response.generations else ""
        return {"agent": self.name, "output": text}
```

---

## backend/app/agents/retrieval_agent.py

```python
from typing import Dict, Any
from .base_agent import BaseAgent

# lightweight LlamaIndex wrapper for retrieval
from llama_index import SimpleDirectoryReader, GPTVectorStoreIndex, ServiceContext
import os

class RetrievalAgent(BaseAgent):
    def __init__(self, name: str = "retrieval-agent", docs_path: str = "./data/docs"):
        super().__init__(name)
        self.docs_path = docs_path
        # build or load index on init (simple approach)
        try:
            documents = SimpleDirectoryReader(self.docs_path).load_data()
            self.index = GPTVectorStoreIndex.from_documents(documents)
        except Exception:
            self.index = None

    async def run(self, task: Dict[str, Any]) -> Dict[str, Any]:
        query = task.get("query") or task.get("prompt") or ""
        if not self.index:
            return {"agent": self.name, "output": "No index available"}
        # synchronous query; wrapper used in async context
        response = self.index.as_query_engine().query(query)
        return {"agent": self.name, "output": str(response)}
```

---

## backend/app/orchestrator.py

```python
from typing import List, Dict, Any
import asyncio

class Orchestrator:
    """
    MCP (Minimal Coordination Protocol) — a tiny orchestrator that routes tasks to agents,
    waits for responses, and optionally triggers follow-up tasks.

    This is intentionally minimal: it demonstrates core ideas you can extend.
    """

    def __init__(self):
        self.agents = {}

    def register(self, agent):
        self.agents[agent.name] = agent

    async def run_parallel(self, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run multiple tasks in parallel. Each task must include `agent` key identifying the agent to run."""
        coros = []
        for t in tasks:
            agent_name = t.get("agent")
            agent = self.agents.get(agent_name)
            if not agent:
                coros.append(self._noop(t, f"agent {agent_name} not found"))
            else:
                coros.append(agent.run(t.get("payload", {})))
        results = await asyncio.gather(*coros, return_exceptions=False)
        return results

    async def run_workflow(self, workflow: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Simple sequential workflow runner. Each step: {agent: name, payload: {...}}
        The output of each step is added to context under `step_outputs`.
        """
        context = {"step_outputs": []}
        for step in workflow:
            agent_name = step.get("agent")
            agent = self.agents.get(agent_name)
            payload = step.get("payload", {})
            # include context into payload so agents can access prior outputs
            payload["context"] = context
            if not agent:
                out = {"error": f"agent {agent_name} not found"}
            else:
                out = await agent.run(payload)
            context["step_outputs"].append({"agent": agent_name, "result": out})
        return context

    async def _noop(self, task, message):
        return {"agent": task.get("agent"), "output": message}
```

---

## backend/app/workflows.py

```python
# Example workflows that the orchestrator can run

def meeting_action_extraction_workflow(meeting_transcript: str):
    # Step 1: retrieval to find relevant docs/context
    # Step 2: llm to generate summary + actions using both transcript and retrieved context
    return [
        {"agent": "retrieval-agent", "payload": {"query": "meeting notes context for: " + meeting_transcript[:500]}},
        {"agent": "llm-agent", "payload": {"prompt": "You are an assistant. Using the transcript and retrieved context, summarize meeting and extract action items.\nTranscript:\n" + meeting_transcript}}
    ]
```

---

## backend/app/main.py

```python
from fastapi import FastAPI
import asyncio
import os
from .orchestrator import Orchestrator
from .agents.llm_agent import LLMAgent
from .agents.retrieval_agent import RetrievalAgent
from .workflows import meeting_action_extraction_workflow
from pydantic import BaseModel

app = FastAPI(title="Multi-Agent Orchestrator")

# create orchestrator and register agents
orch = Orchestrator()
orch.register(RetrievalAgent())
orch.register(LLMAgent())

class TranscriptPayload(BaseModel):
    transcript: str

@app.post('/api/run/meeting-extract')
async def run_meeting_extract(payload: TranscriptPayload):
    wf = meeting_action_extraction_workflow(payload.transcript)
    context = await orch.run_workflow(wf)
    # post-process: try to parse llm output or return raw context
    return {"workflow_context": context}

@app.get('/api/agents')
def get_agents():
    return {"agents": list(orch.agents.keys())}
```

---

## Usage (dev)

1. Create a Python venv
2. Install dependencies: `pip install -r backend/requirements.txt`
3. Set `OPENAI_API_KEY` and other env vars
4. Run: `uvicorn app.main:app --reload --port 8001`
5. POST meeting transcript to `/api/run/meeting-extract`

---

## Next steps & ideas

- Add **AutoGen** style orchestration where agents can call each other via message passing and have longer multi-turn conversations.
- Add a task queue (Celery/RQ) to run heavy retrieval / llm calls asynchronously.
- Add a visual workflow designer to compose and debug workflows.
- Add retries, rate-limiting, and observability (OpenTelemetry, logging).
- Add typed I/O schemas for agents (pydantic) so orchestrator can validate payloads.

---

If you want, I can:
- generate the full files for download,
- add an AutoGen-based multi-agent loop example,
- convert this to a Docker + Celery stack,
- or expand the RetrievalAgent to use a persistent vector DB (Chroma/Weaviate).

Pick one and I’ll add it into the project canvas.


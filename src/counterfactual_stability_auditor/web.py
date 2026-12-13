import asyncio
import json
import sqlite3
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# --- Data Models ---

@dataclass
class AuditResult:
    id: str
    timestamp: str
    model_id: str
    input_features: Dict[str, float]
    perturbation: Dict[str, float]
    stability_score: float
    is_stable: bool

# --- Database Layer ---

class AuditRepository:
    def __init__(self, db_path: str = "auditor.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audits (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    model_id TEXT,
                    input_features TEXT,
                    perturbation TEXT,
                    stability_score REAL,
                    is_stable INTEGER
                )
            """)

    def save(self, result: AuditResult):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO audits VALUES (?, ?, ?, ?, ?, ?, ?)",
                (result.id, result.timestamp, result.model_id, 
                 json.dumps(result.input_features), json.dumps(result.perturbation),
                 result.stability_score, int(result.is_stable))
            )

    def get_all(self) -> List[AuditResult]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM audits ORDER BY timestamp DESC").fetchall()
            return [
                AuditResult(
                    r['id'], r['timestamp'], r['model_id'],
                    json.loads(r['input_features']), json.loads(r['perturbation']),
                    r['stability_score'], bool(r['is_stable'])
                ) for r in rows
            ]

# --- Web Application ---

app = FastAPI(title="Counterfactual Stability Auditor")
repo = AuditRepository()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en" class="dark">
<head>
    <meta charset="UTF-8">
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { background-color: #09090B; color: #FAFAFA; font-family: 'Inter', sans-serif; }
        .card { background-color: #121214; border: 1px solid #27272A; }
        .mono { font-family: 'ui-monospace', 'SFMono-Regular', monospace; }
    </style>
</head>
<body class="p-8">
    <div class="max-w-5xl mx-auto">
        <header class="mb-10">
            <h1 class="text-2xl font-bold tracking-tight">Counterfactual Stability Auditor</h1>
            <p class="text-zinc-500 text-sm mt-1">Real-time model robustness verification engine.</p>
        </header>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-8">
            <div class="card p-6 rounded-xl">
                <form action="/audit" method="post" class="space-y-4">
                    <div>
                        <label class="block text-xs uppercase tracking-wider text-zinc-500 mb-2">Model ID</label>
                        <input name="model_id" type="text" required class="w-full bg-[#09090B] border border-zinc-800 rounded p-2 text-sm focus:outline-none focus:border-blue-500">
                    </div>
                    <div>
                        <label class="block text-xs uppercase tracking-wider text-zinc-500 mb-2">Input Vector (JSON)</label>
                        <textarea name="features" required class="w-full bg-[#09090B] border border-zinc-800 rounded p-2 text-sm h-24 mono">{"x": 0.5, "y": 0.2}</textarea>
                    </div>
                    <button type="submit" class="w-full bg-white text-black font-medium py-2 rounded text-sm hover:bg-zinc-200 transition">Run Audit</button>
                </form>
            </div>

            <div class="md:col-span-2 space-y-4">
                {% for audit in audits %}
                <div class="card p-4 rounded-xl flex items-center justify-between">
                    <div>
                        <div class="text-sm font-medium">{{ audit.model_id }}</div>
                        <div class="text-xs text-zinc-500 mono">{{ audit.timestamp }}</div>
                    </div>
                    <div class="text-right">
                        <div class="text-lg font-mono">{{ "%.4f"|format(audit.stability_score) }}</div>
                        <div class="text-[10px] uppercase {{ 'text-emerald-500' if audit.is_stable else 'text-rose-500' }}">
                            {{ 'Stable' if audit.is_stable else 'Unstable' }}
                        </div>
                    </div>
                </div>
                {% endfor %}
            </div>
        </div>
    </div>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    audits = repo.get_all()
    # Simple manual template rendering for zero-dependency constraint
    rendered = HTML_TEMPLATE.replace("{% for audit in audits %}", "")
    rendered = rendered.replace("{% endfor %}", "")
    
    rows = ""
    for a in audits:
        rows += f"""
        <div class="card p-4 rounded-xl flex items-center justify-between">
            <div><div class="text-sm font-medium">{a.model_id}</div><div class="text-xs text-zinc-500 mono">{a.timestamp}</div></div>
            <div class="text-right"><div class="text-lg font-mono">{a.stability_score:.4f}</div>
            <div class="text-[10px] uppercase {'text-emerald-500' if a.is_stable else 'text-rose-500'}">{'Stable' if a.is_stable else 'Unstable'}</div></div>
        </div>"""
    
    return HTML_TEMPLATE.replace("{% for audit in audits %}", rows).replace("{% endfor %}", "")

@app.post("/audit")
async def run_audit(model_id: str = Form(...), features: str = Form(...)):
    try:
        feat_dict = json.loads(features)
        # Mock stability logic: sum of features as a proxy for sensitivity
        score = sum(feat_dict.values()) / len(feat_dict)
        
        result = AuditResult(
            id=str(uuid.uuid4()),
            timestamp=datetime.now().isoformat(),
            model_id=model_id,
            input_features=feat_dict,
            perturbation={"delta": 0.01},
            stability_score=score,
            is_stable=score < 0.8
        )
        repo.save(result)
        return await index()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
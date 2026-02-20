"""
RAG + LLM Client v5.0 - Pure LLM Reasoning
No scoring, no ranking, no math — just facts and the LLM decides.
"""

import json
import requests
import os
import re
from typing import Dict, List, Optional


class GroqLLMClient:
    """
    Client pour Groq API avec RAG v5.0 - Pure LLM Reasoning

    Philosophy:
    - Pre-compute resource margins (so LLM never does division)
    - Present ALL facts neutrally — no scores, no rankings, no assessments
    - Let the LLM apply its own judgment on what matters most
    - Resources MUST be sufficient before anything else is considered
    """

    def __init__(self, api_key: str = None, retriever=None):
        import os
        API_KEY = os.getenv("GROQ_API_KEY")
        self.base_url = "https://api.groq.com/openai/v1"
        self.model = "llama-3.1-8b-instant"
        self.retriever = retriever
        self.available = True

        if self.retriever:
            print(f"✅ SemanticRetriever initialized (Hybrid search available)")
        print(f"✅ Groq LLM Client initialisé (Modèle: {self.model})")

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC ENTRY POINT
    # ─────────────────────────────────────────────────────────────────────────

    def decide_edge_for_task(
        self,
        task: Dict,
        edges_resources: Dict,
        assigned_tasks_per_edge: Dict = None
    ) -> Dict:
        """Main decision function — pure LLM reasoning."""

        if assigned_tasks_per_edge is None:
            assigned_tasks_per_edge = {}

        # STEP 1: Filter edges that physically meet resource requirements
        eligible_edges = self._filter_eligible_edges(task, edges_resources)
        print(f"  🔍 Edges eligibles (ressources): {list(eligible_edges.keys())}")

        total_assigned = sum(len(t) for t in assigned_tasks_per_edge.values())
        edges_busy = [e for e, t in assigned_tasks_per_edge.items() if len(t) > 0]
        edges_idle = [e for e in eligible_edges if e not in edges_busy]
        print(f"  📊 Distribution: {total_assigned} tâches | {len(edges_busy)} edges occupés | {len(edges_idle)} edges libres")

        if not eligible_edges:
            print(f"  ⚠️ Aucun edge eligible!")
            return self._fallback_no_eligible(edges_resources)

        # STEP 2: Semantic retrieval
        print(f"  🧠 Semantic Retrieval (Hybrid Search)...")
        retrieval_results = {}

        if self.retriever:
            try:
                filters = {
                    "min_cpu_available": task.get('cpu_required', 1),
                    "min_ram_available": task.get('ram_required', 1),
                    "max_cpu_load": 85,
                    "only_status": "active"
                }
                eligible_edge_ids = list(eligible_edges.keys())

                print(f"  🔍 Strategic Analysis Mode:")
                print(f"     • Analyzing: {len(eligible_edge_ids)} prefiltered edges")
                print(f"     • Task: {task.get('category')} ({task.get('priority', 'NORMAL')} priority)")

                semantic_results = self.retriever.hybrid_search(
                    task,
                    filters,
                    top_k=len(eligible_edge_ids),
                    eligible_edge_ids=eligible_edge_ids
                )

                print(f"     ✓ Semantic analysis complete: {len(semantic_results)} edges profiled")

                for result in semantic_results:
                    edge_id = result['edge_id']
                    retrieval_results[edge_id] = {
                        'relevance_score': result['relevance_score'],
                        'matched_chunks': result.get('matched_chunks', []),
                        'expertise_match': result.get('expertise_match', 'general')
                    }
                    print(f"       • {edge_id}: {result['relevance_score']:.0%} semantic match")

            except Exception as e:
                print(f"  ⚠️ Semantic retrieval error: {str(e)[:100]}")
        else:
            print(f"  ⚠️ No semantic retriever available")

        if not self.available:
            print(f"  ⚠️ Groq non disponible, utilise fallback")
            return self._manual_decision(task, eligible_edges, assigned_tasks_per_edge)

        # STEP 3: Load historical data
        print(f"  📚 Loading system-wide data...")
        edges_history = self._load_edges_history()

        # STEP 4: Build prompt with raw facts only
        prompt = self._prepare_prompt(
            task,
            eligible_edges,
            edges_resources,
            edges_history,
            assigned_tasks_per_edge,
            retrieval_results
        )

        DEBUG_PROMPT = os.environ.get('DEBUG_LLM_PROMPT', 'false').lower() == 'true'
        if DEBUG_PROMPT:
            print(f"\n{'='*70}\n📝 PROMPT:\n{'='*70}\n{prompt}\n{'='*70}\n")

        # STEP 5: Call LLM
        try:
            print(f"  🤖 LLM reasoning in progress...")

            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 600,
                },
                timeout=20
            )

            if response.status_code == 200:
                response_json = response.json()

                headers = response.headers
                queue_time = float(headers.get('x-groq-queue-time', 0))
                processing_time = float(headers.get('x-groq-processing-time', 0))
                llm_execution_time = processing_time

                if llm_execution_time == 0:
                    usage = response_json.get('usage', {})
                    if 'total_tokens' in usage:
                        tokens = usage['total_tokens']
                        llm_execution_time = (tokens / 900) * 1000

                print(f"  📊 LLM Stats: Queue={queue_time:.1f}ms | Processing={llm_execution_time:.1f}ms | Tokens={response_json.get('usage', {}).get('total_tokens', 'N/A')}")

                response_text = response_json["choices"][0]["message"]["content"]

                print(f"  💬 LLM Response:")
                print(f"{'─'*70}")
                print(response_text)
                print(f"{'─'*70}")

                decision = self._parse_decision_robust(response_text, eligible_edges)

                if decision and decision['edge_id']:
                    decision['llm_execution_time'] = round(llm_execution_time, 2)
                    decision['queue_time'] = round(queue_time, 2)
                    decision['retrieval_source'] = 'RAG v5.0 Pure LLM Reasoning'

                    chosen_edge = decision['edge_id']
                    if chosen_edge in retrieval_results:
                        decision['semantic_relevance_score'] = retrieval_results[chosen_edge]['relevance_score']

                    print(f"\n  ✅ DECISION VALIDATED:")
                    print(f"     🎯 Chosen Edge: {decision['edge_id']}")
                    print(f"     🧠 Reasoning: {decision['reasoning']}")
                    print(f"     📊 Confidence: {decision['confidence']:.0%}")
                    if 'semantic_relevance_score' in decision:
                        print(f"     ✨ Semantic Match: {decision['semantic_relevance_score']:.0%}")
                    print(f"     ⏱️ Analysis Time: {decision['llm_execution_time']}ms\n")

                    return decision
                else:
                    print(f"  ⚠️ Could not parse LLM decision")
                    print(f"  📝 Response preview: {response_text[:200]}")
            else:
                print(f"  ⚠️ Groq API error: {response.status_code}")

        except requests.exceptions.Timeout:
            print(f"  ⚠️ Timeout (LLM taking too long)")
        except Exception as e:
            print(f"  ⚠️ Error calling LLM: {str(e)[:80]}")

        # Fallback
        print(f"  ⚠️ Fallback activated")
        result = self._manual_decision(task, eligible_edges, assigned_tasks_per_edge)
        print(f"  📊 Fallback chose: {result['edge_id']}")
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # PROMPT BUILDER — raw facts, no scores, no rankings
    # ─────────────────────────────────────────────────────────────────────────

    def _prepare_prompt(
        self,
        task: Dict,
        eligible_edges: Dict,
        all_edges: Dict,
        edges_history: Dict,
        assigned_tasks_per_edge: Dict,
        retrieval_results: Dict
    ) -> str:
        """
        Present raw facts about each candidate edge.
        No composite scores, no rankings, no assessments.
        The LLM decides based on the facts alone.
        """

        task_category = task.get("category", "unknown")
        task_priority = task.get("priority", "NORMAL").upper()
        task_desc = task.get('description', 'N/A')

        # System overview
        total_edges = len(all_edges)
        total_capacity_cpu = sum(e.get('cpu_total', 0) for e in all_edges.values())
        total_used_cpu = sum(e.get('cpu_total', 0) - e.get('cpu_available', 0) for e in all_edges.values())
        system_load_pct = (total_used_cpu / total_capacity_cpu * 100) if total_capacity_cpu > 0 else 0
        num_idle = sum(1 for e in all_edges if len(assigned_tasks_per_edge.get(e, [])) == 0)
        num_busy = total_edges - num_idle

        # Pre-compute margins (so LLM never divides)
        edge_facts = self._collect_edge_facts(
            eligible_edges, edges_history, assigned_tasks_per_edge, retrieval_results, task
        )

        prompt = f"""You are an expert systems architect. A new task has arrived. Choose which edge server should handle it.

═══════════════════════════════════════════════════════════════
SYSTEM STATE
═══════════════════════════════════════════════════════════════

Total edge servers: {total_edges}
System-wide CPU load: {system_load_pct:.0f}% ({total_used_cpu:.0f}/{total_capacity_cpu:.0f} cores in use)
Servers idle: {num_idle} | Servers busy: {num_busy}

═══════════════════════════════════════════════════════════════
INCOMING TASK
═══════════════════════════════════════════════════════════════

Category   : {task_category}
Description: {task_desc}
Priority   : {task_priority}

Minimum requirements:
  CPU       : {task['cpu_required']} cores
  RAM       : {task['ram_required']} GB
  Bandwidth : {task['bandwidth_required']} Mbps

═══════════════════════════════════════════════════════════════
ELIGIBLE CANDIDATES  ({len(edge_facts)} servers meet minimum requirements)
═══════════════════════════════════════════════════════════════
"""

        for facts in edge_facts:
            prompt += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Server: {facts['edge_id']}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Current workload:
  Status    : {'IDLE' if facts['is_idle'] else f"BUSY — {facts['current_tasks']} task(s) running at {facts['cpu_load_pct']:.0f}% CPU"}

Available resources (after current workload):
  CPU       : {facts['cpu_available']} cores available  →  {facts['cpu_margin']:.2f}x the task requirement
  RAM       : {facts['ram_available']} GB available     →  {facts['ram_margin']:.2f}x the task requirement
  Bandwidth : {facts['bw_available']} Mbps available   →  {facts['bw_margin']:.2f}x the task requirement

Experience with '{task_category}' tasks:
  Specific tasks done : {facts['expertise_tasks']} task(s)
  Success rate        : {facts['success_rate_str']}
  Total tasks (all)   : {facts['total_attempts']} task(s) completed overall

Semantic relevance:
  Match with this task: {facts['semantic_pct']:.0f}%  ({facts['match_quality']})
"""

        prompt += f"""
═══════════════════════════════════════════════════════════════
DECISION RULES  (apply in this order, no exceptions)
═══════════════════════════════════════════════════════════════

1. RESOURCES FIRST
   A server must have a comfortable margin on CPU, RAM, and bandwidth.
   A tight margin (below ~1.3x) is dangerous — any spike will cause failure.
   Eliminate servers with insufficient headroom before considering anything else.

2. EXPERIENCE SECOND
   Once resource safety is confirmed, prefer servers that have successfully
   handled similar '{task_category}' tasks before.
   A server with zero experience in this category is a risk.

3. SEMANTIC MATCH AS TIE-BREAKER
   If two servers have similar resources and experience, the one with higher
   semantic relevance to this task is the better fit.

4. PRIORITY CONTEXT
   {
    "CRITICAL/HIGH tasks: safety is everything. Never sacrifice headroom for experience."
    if task_priority in ['CRITICAL', 'HIGH'] else
    "NORMAL/LOW tasks: a small margin trade-off for more experience is acceptable."
   }

═══════════════════════════════════════════════════════════════
YOUR DECISION
═══════════════════════════════════════════════════════════════

Respond with ONLY this JSON (no extra text):

{{
  "edge_id": "E3",
  "reasoning": "Chose E3 over E1 and E7. E1 eliminated: RAM margin only 1.1x — too tight for {task_priority} priority. E7 has comfortable margins (CPU 2.8x, RAM 2.1x) but zero experience with {task_category}. E3 has CPU 2.5x, RAM 2.0x margins (safe) AND 10 prior {task_category} tasks at 90% success — experience breaks the tie.",
  "confidence": 0.91
}}

Rules for reasoning:
  ✓ Mention every alternative you rejected and exactly why
  ✓ Use the actual numbers from the data above
  ✓ State which rule (resources / experience / semantics) drove your choice
  ✓ 250–450 characters

Available edges: {[f['edge_id'] for f in edge_facts]}
"""

        return prompt

    # ─────────────────────────────────────────────────────────────────────────
    # FACT COLLECTOR — pure data, no scoring
    # ─────────────────────────────────────────────────────────────────────────

    def _collect_edge_facts(
        self,
        eligible_edges: Dict,
        edges_history: Dict,
        assigned_tasks_per_edge: Dict,
        retrieval_results: Dict,
        task: Dict
    ) -> List[Dict]:
        """
        Collect raw facts for each eligible edge.
        Pre-compute margins (division) so the LLM gets ready-made numbers.
        No scores, no assessments, no ordering hints.
        """

        task_category = task.get('category', 'unknown')
        facts_list = []

        for edge_id, resources in eligible_edges.items():
            facts = {'edge_id': edge_id}

            # ── Workload ──────────────────────────────────────────────────────
            current_tasks = len(assigned_tasks_per_edge.get(edge_id, []))
            facts['current_tasks'] = current_tasks
            facts['is_idle'] = (current_tasks == 0)
            facts['cpu_load_pct'] = resources.get('charge', 0)

            # ── Available resources ───────────────────────────────────────────
            facts['cpu_available'] = resources['cpu_available']
            facts['ram_available'] = resources['ram_available']
            facts['bw_available']  = resources['bandwidth_available']

            # ── Pre-computed margins (LLM never does division) ────────────────
            facts['cpu_margin'] = round(resources['cpu_available'] / task['cpu_required'], 2) if task['cpu_required'] > 0 else 999
            facts['ram_margin'] = round(resources['ram_available'] / task['ram_required'], 2) if task['ram_required'] > 0 else 999
            facts['bw_margin']  = round(resources['bandwidth_available'] / task['bandwidth_required'], 2) if task['bandwidth_required'] > 0 else 999

            # ── Semantic match ────────────────────────────────────────────────
            sem_score = retrieval_results.get(edge_id, {}).get('relevance_score', 0)
            facts['semantic_pct'] = sem_score * 100

            if sem_score >= 0.6:
                facts['match_quality'] = 'excellent match'
            elif sem_score >= 0.45:
                facts['match_quality'] = 'good match'
            elif sem_score >= 0.35:
                facts['match_quality'] = 'moderate match'
            else:
                facts['match_quality'] = 'weak match'

            # ── Historical performance ────────────────────────────────────────
            success_rate = 0.0
            total_completed = 0
            total_failed = 0
            expertise_tasks = 0

            for edge_data in edges_history.get("edges", []):
                if edge_data.get("edge_id") == edge_id:
                    expertise = edge_data.get("expertise", {})
                    performance = edge_data.get("performance", {})
                    total_completed = performance.get("completed", 0)
                    total_failed = performance.get("failed", 0)

                    if task_category in expertise:
                        cat_data = expertise[task_category]
                        raw_rate = cat_data.get('success_rate', 0)
                        success_rate = raw_rate if raw_rate <= 100 else raw_rate / 100
                        expertise_tasks = cat_data.get('total_tasks', 0)
                    elif expertise:
                        rates = [
                            cat.get('success_rate', 0)
                            for cat in expertise.values()
                            if isinstance(cat, dict) and cat.get('success_rate', 0) <= 100
                        ]
                        success_rate = (sum(rates) / len(rates)) if rates else 0
                    break

            facts['expertise_tasks'] = expertise_tasks
            facts['total_attempts']  = total_completed + total_failed
            facts['success_rate']    = success_rate

            # Human-readable success rate
            if facts['total_attempts'] == 0:
                facts['success_rate_str'] = 'No history'
            elif expertise_tasks == 0:
                facts['success_rate_str'] = f'No {task_category}-specific history (general: {success_rate:.0f}% over {facts["total_attempts"]} tasks)'
            else:
                facts['success_rate_str'] = f'{success_rate:.0f}% over {expertise_tasks} {task_category} tasks'

            facts_list.append(facts)

        return facts_list

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _parse_decision_robust(self, response_text: str, eligible_edges: Dict) -> Optional[Dict]:
        """Robust JSON parser — tries regex first, then full json.loads."""
        try:
            edge_match      = re.search(r'"edge_id"\s*:\s*"([^"]+)"', response_text)
            conf_match      = re.search(r'"confidence"\s*:\s*([0-9.]+)', response_text)
            reasoning_match = re.search(r'"reasoning"\s*:\s*"([\s\S]*?)"?\s*,?\s*"confidence"', response_text)

            if edge_match:
                edge_id    = edge_match.group(1)
                confidence = float(conf_match.group(1)) if conf_match else 0.8
                reasoning  = reasoning_match.group(1).rstrip('"') if reasoning_match else "Strategic decision made"

                reasoning = reasoning.strip()
                reasoning = re.sub(r'[\n\r\\n]+', ' ', reasoning)
                reasoning = reasoning.replace('\\"', '"').replace('\\\\', '\\')
                reasoning = ' '.join(reasoning.split())

                if edge_id in eligible_edges:
                    print(f"  ✓ Decision extracted")
                    return {'edge_id': edge_id, 'reasoning': reasoning, 'confidence': confidence}
                else:
                    print(f"  ⚠️ Edge '{edge_id}' not eligible")

            # Fallback: full JSON parse
            json_start = response_text.find('{')
            json_end   = response_text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                try:
                    decision = json.loads(response_text[json_start:json_end])
                    edge_id  = decision.get('edge_id')
                    if edge_id in eligible_edges:
                        return {
                            'edge_id':    edge_id,
                            'reasoning':  decision.get('reasoning', 'Decision made').strip(),
                            'confidence': float(decision.get('confidence', 0.8))
                        }
                except json.JSONDecodeError:
                    pass

            return None

        except Exception as e:
            print(f"  ⚠️ Parser error: {str(e)[:80]}")
            return None

    def _filter_eligible_edges(self, task: Dict, edges_resources: Dict) -> Dict:
        """Return only edges that physically meet all resource requirements."""
        cpu_req = task.get('cpu_required', 0)
        ram_req = task.get('ram_required', 0)
        bw_req  = task.get('bandwidth_required', 0)

        return {
            edge_id: res
            for edge_id, res in edges_resources.items()
            if (res['cpu_available'] >= cpu_req and
                res['ram_available'] >= ram_req and
                res['bandwidth_available'] >= bw_req)
        }

    def _load_edges_history(self) -> Dict:
        """Load historical performance data from JSON file."""
        try:
            path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'data', 'edges_collected_data.json'
            )
            with open(path, 'r', encoding='utf-8-sig') as f:
                return json.load(f)
        except Exception as e:
            print(f"  ⚠️ Cannot load history: {e}")
            return {"edges": []}

    def _manual_decision(self, task: Dict, eligible_edges: Dict, assigned_tasks_per_edge: Dict = None) -> Dict:
        """Fallback: pick the least loaded eligible edge."""
        if assigned_tasks_per_edge is None:
            assigned_tasks_per_edge = {}

        best_edge = min(
            eligible_edges,
            key=lambda e: (
                len(assigned_tasks_per_edge.get(e, [])),
                eligible_edges[e].get('charge', 100)
            )
        )
        return {
            'edge_id':          best_edge,
            'reasoning':        'Fallback: least loaded edge',
            'confidence':       0.6,
            'retrieval_source': 'Fallback'
        }

    def _fallback_no_eligible(self, edges_resources: Dict) -> Dict:
        """Fallback when no edge meets requirements."""
        best_edge = min(edges_resources, key=lambda e: edges_resources[e].get('charge', 100))
        return {
            'edge_id':          best_edge,
            'reasoning':        'No eligible edge — chose least loaded',
            'confidence':       0.3,
            'retrieval_source': 'Fallback'
        }
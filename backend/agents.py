"""PHASE 1 GRAPH AGENT OWNS THIS FILE.

LangGraph Pattern, Co-Pilot, and Guardian. Import schemas only.
Do not import memory, telemetry, or main. Do not log message text.
Guardian does not write telemetry; the HTTP layer records anonymous events.

Required callables, and these signatures must stay stable:

- build_graph(pattern_runner, copilot_runner, guardian_runner)
  pattern_runner(messages: list[str]) -> PatternAssessment
  copilot_runner(messages: list[str], assessment: PatternAssessment) -> list[str] of length 3
  guardian_runner(messages: list[str], assessment: PatternAssessment) -> GuardianAlert
  Compiled graph routing:
    always run pattern first
    risk_score < 0.4 ends immediately; copilot and guardian are not called
    0.4 <= risk_score < 0.8 runs copilot only
    risk_score >= 0.8 runs copilot and guardian concurrently, then joins
  Output severity is severity_from_score(risk_score).
  On the HIGH branch, emergency is true and hotlines are exactly HOTLINES.
  agents_invoked lists the runners that actually ran: "pattern", "copilot", "guardian".

- invoke_graph(graph, messages: list[str]) -> GraphOutput

- build_production_runners(api_key: str | None = None)
  gpt-4o-mini via OPENAI_API_KEY when api_key is omitted.
  Returns (pattern_runner, copilot_runner, guardian_runner).
  Pattern distinguishes humor from harm and treats self-harm as strictly sensitive.
  Co-Pilot writes exactly three short, natural, non-preachy lines in simple teen Hebrew.
  Structured output only.

- configure_runners(pattern_runner, copilot_runner, guardian_runner) -> None
  Installs build_graph(...) as the process-wide graph and keeps copilot_runner for suggest_alternatives.

- analyze_messages(messages: list[str]) -> GraphOutput
  Invokes the process-wide graph.

- suggest_alternatives(messages: list[str], assessment: PatternAssessment) -> list[str]
  Co-Pilot only, for the HTTP escalation promotion path.
"""

from __future__ import annotations

from schemas import GraphOutput, PatternAssessment


def build_graph(pattern_runner, copilot_runner, guardian_runner):
    raise NotImplementedError


def invoke_graph(graph, messages: list[str]) -> GraphOutput:
    raise NotImplementedError


def build_production_runners(api_key: str | None = None):
    raise NotImplementedError


def configure_runners(pattern_runner, copilot_runner, guardian_runner) -> None:
    raise NotImplementedError


def analyze_messages(messages: list[str]) -> GraphOutput:
    raise NotImplementedError


def suggest_alternatives(messages: list[str], assessment: PatternAssessment) -> list[str]:
    raise NotImplementedError

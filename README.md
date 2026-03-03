# AI Hypothesis Checker

AI-assisted A/B test hypothesis validator that returns structured JSON output and renders deterministic UI results. Includes cost guardrails (max_tokens), friendly error handling, and token usage visibility.

## What it does
- Scores hypothesis quality (1–10)
- Flags falsifiability, primary metric definition, and confounder awareness
- Suggests an improved experiment-ready hypothesis
- Shows token usage per request (cost awareness)

## Run locally
1) Create `.env`:

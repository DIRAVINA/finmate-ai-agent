# FinMate AI — Agentic Personal-Finance Assistant

An AI agent that answers Indian personal-finance questions (loans, SIPs, FDs, income tax, currency) by
**planning and calling verified tools**, so every number it reports comes from tested code instead of LLM guesswork.

**Live demo:** https://finmate-ai-agent.onrender.com &nbsp;·&nbsp; *(first load may take ~50 s on the free tier)*

![CI](https://github.com/DIRAVINA/finmate-ai-agent/actions/workflows/ci.yml/badge.svg)

## Why it's different
LLMs are bad at arithmetic and outdated on tax rules. FinMate separates **reasoning** (LLM) from **computation** (Python):

```
User ──► FastAPI /api/chat ──► Agent loop (max 6 steps)
                                 │  1. LLM (Llama 3.3 70B via Groq) decides which tool(s) to call
                                 │  2. Tools execute deterministically & return JSON
                                 │  3. Results are fed back; LLM explains them
                                 ▼
               reply + full tool trace (shown in the UI for transparency)
```

## Tools
| Tool | What it does |
|---|---|
| `loan_emi` | Reducing-balance EMI, total interest |
| `sip_calculator` | SIP maturity with optional annual step-up |
| `lumpsum_calculator` | Compound interest / FD maturity (yearly, quarterly, monthly) |
| `income_tax_india` | FY 2025-26 & 2026-27, old vs new regime — standard deduction, rebate, marginal relief, surcharge (with marginal relief), 4% cess |
| `cagr`, `inflation_adjust` | Growth rate, inflation-adjusted values |
| `currency_convert` | Live ECB reference rates (Frankfurter API) |
| `calculator` | Safe AST-based arithmetic (no `eval`) |

## Engineering highlights
- Tool-calling agent loop with parallel tool calls, step budget, and retry on malformed tool calls
- Provider-agnostic: works with any OpenAI-compatible API (Groq, OpenRouter, Gemini, OpenAI) via env vars
- 24 unit tests (tax cases worked by hand from official slabs; agent loop tested with a mocked LLM), GitHub Actions CI
- Input validation (Pydantic), per-IP rate limiting, sanitized markdown rendering (DOMPurify)

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env        # macOS/Linux: cp .env.example .env  — then paste your Groq key
uvicorn app.main:app --reload
```
Open http://localhost:8000 · Run tests with `pytest -q`.

## Deploy (free) on Render
1. Push this repo to GitHub.
2. On [render.com](https://render.com) → **New → Blueprint** → select this repo (it reads `render.yaml`).
3. Enter `GROQ_API_KEY` when prompted → **Apply**. Your URL: `https://finmate-ai-agent.onrender.com`.

## Tech stack
Python · FastAPI · OpenAI SDK · Groq (Llama 3.3 70B) · HTML/CSS/JS · Pytest · GitHub Actions · Render

> Educational estimates only — not financial or tax advice.

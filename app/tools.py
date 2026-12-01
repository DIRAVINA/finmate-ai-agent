"""Deterministic finance tools used by the agent.

Every number the agent reports comes from one of these functions, never from
the LLM itself. Each function is pure (except currency_convert) and unit-tested.
"""
from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any, Callable

import httpx

INF = float("inf")


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


def _positive(name: str, value: float, allow_zero: bool = False) -> float:
    value = float(value)
    if math.isnan(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")
    return value


# ---------------------------------------------------------------- calculator
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "abs": abs, "round": round, "min": min, "max": max,
    "ceil": math.ceil, "floor": math.floor,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"Unsupported expression element: {ast.dump(node)[:60]}")


def calculator(expression: str) -> dict:
    """Safely evaluate an arithmetic expression (no eval())."""
    if len(expression) > 300:
        raise ValueError("Expression too long")
    tree = ast.parse(expression.replace("^", "**"), mode="eval")
    return {"expression": expression, "result": _r(_eval(tree), 6)}


# ---------------------------------------------------------------- loans
def loan_emi(principal: float, annual_rate_percent: float, tenure_months: int) -> dict:
    """Reducing-balance EMI: E = P*r*(1+r)^n / ((1+r)^n - 1)."""
    p = _positive("principal", principal)
    rate = _positive("annual_rate_percent", annual_rate_percent, allow_zero=True)
    n = int(_positive("tenure_months", tenure_months))
    r = rate / 12 / 100
    emi = p / n if r == 0 else p * r * (1 + r) ** n / ((1 + r) ** n - 1)
    total = emi * n
    return {
        "principal": _r(p), "annual_rate_percent": rate, "tenure_months": n,
        "monthly_emi": _r(emi), "total_interest": _r(total - p),
        "total_payment": _r(total),
    }


# ---------------------------------------------------------------- investing
def sip_calculator(monthly_investment: float, annual_return_percent: float,
                   years: float, annual_step_up_percent: float = 0) -> dict:
    """SIP future value, contributions at start of each month, monthly compounding.
    Matches FV = P * [((1+i)^n - 1) / i] * (1+i) when step-up is 0."""
    amt = _positive("monthly_investment", monthly_investment)
    rate = _positive("annual_return_percent", annual_return_percent, allow_zero=True)
    step = _positive("annual_step_up_percent", annual_step_up_percent, allow_zero=True)
    months = round(_positive("years", years) * 12)
    i = rate / 12 / 100
    value = invested = 0.0
    for m in range(months):
        if m and m % 12 == 0:
            amt *= 1 + step / 100
        value = (value + amt) * (1 + i)
        invested += amt
    return {
        "months": months, "total_invested": _r(invested),
        "estimated_returns": _r(value - invested), "maturity_value": _r(value),
        "final_monthly_installment": _r(amt),
    }


def lumpsum_calculator(principal: float, annual_rate_percent: float, years: float,
                       compounding_per_year: int = 1) -> dict:
    """Compound interest A = P(1 + r/k)^(k*t). Use k=4 for Indian bank FDs."""
    p = _positive("principal", principal)
    rate = _positive("annual_rate_percent", annual_rate_percent, allow_zero=True)
    t = _positive("years", years)
    k = int(_positive("compounding_per_year", compounding_per_year))
    amount = p * (1 + rate / 100 / k) ** (k * t)
    return {"principal": _r(p), "maturity_value": _r(amount), "interest_earned": _r(amount - p)}


def cagr(start_value: float, end_value: float, years: float) -> dict:
    s, e = _positive("start_value", start_value), _positive("end_value", end_value)
    t = _positive("years", years)
    return {"cagr_percent": _r(((e / s) ** (1 / t) - 1) * 100, 4),
            "absolute_return_percent": _r((e / s - 1) * 100, 4)}


def inflation_adjust(amount: float, annual_inflation_percent: float, years: float) -> dict:
    a = _positive("amount", amount)
    inf = _positive("annual_inflation_percent", annual_inflation_percent, allow_zero=True)
    t = _positive("years", years)
    f = (1 + inf / 100) ** t
    return {
        "future_cost_of_todays_amount": _r(a * f),
        "todays_value_of_future_amount": _r(a / f),
    }


# ---------------------------------------------------------------- India income tax
# FY 2025-26 and FY 2026-27 (Budget 2026 kept slabs unchanged).
_NEW_SLABS = [(400_000, 0), (800_000, 5), (1_200_000, 10), (1_600_000, 15),
              (2_000_000, 20), (2_400_000, 25), (INF, 30)]
_SUPPORTED_FY = {"2025-26", "2026-27"}


def _old_slabs(age: int):
    basic = 500_000 if age >= 80 else 300_000 if age >= 60 else 250_000
    return [(basic, 0), (500_000, 5), (1_000_000, 20), (INF, 30)]


def _slab_tax(income: float, slabs) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if income > lower:
            tax += (min(income, upper) - lower) * rate / 100
        lower = max(lower, upper)
    return tax


def _surcharge_bands(regime: str):
    bands = [(5_000_000, 10), (10_000_000, 15), (20_000_000, 25)]
    if regime == "old":
        bands.append((50_000_000, 37))
    return bands


def income_tax_india(gross_income: float, regime: str = "new", salaried: bool = True,
                     age: int = 30, deductions: float = 0,
                     financial_year: str = "2026-27") -> dict:
    """Tax for a resident individual on normal (slab-rate) income."""
    if financial_year not in _SUPPORTED_FY:
        raise ValueError(f"Supported financial years: {sorted(_SUPPORTED_FY)}")
    regime = regime.lower().strip()
    if regime not in {"new", "old"}:
        raise ValueError("regime must be 'new' or 'old'")
    gross = _positive("gross_income", gross_income, allow_zero=True)
    ded = _positive("deductions", deductions, allow_zero=True)
    notes = []

    if regime == "new":
        std = 75_000 if salaried else 0
        if ded:
            notes.append("Chapter VI-A deductions (80C, 80D, etc.) are not allowed in the new regime; ignored.")
        ded = 0
        slabs = _NEW_SLABS
        rebate_limit, max_rebate = 1_200_000, 60_000
    else:
        std = 50_000 if salaried else 0
        slabs = _old_slabs(int(age))
        rebate_limit, max_rebate = 500_000, 12_500

    taxable = max(0.0, gross - std - ded)
    slab_tax = _slab_tax(taxable, slabs)

    rebate = marginal_relief = 0.0
    if taxable <= rebate_limit:
        rebate = min(slab_tax, max_rebate)
    elif regime == "new" and slab_tax > taxable - rebate_limit:
        marginal_relief = slab_tax - (taxable - rebate_limit)
    tax = slab_tax - rebate - marginal_relief

    surcharge = 0.0
    prev_rate = 0
    for threshold, rate in _surcharge_bands(regime):
        if taxable > threshold:
            surcharge = tax * rate / 100
            cap = _slab_tax(threshold, slabs) * (1 + prev_rate / 100) + (taxable - threshold)
            if tax + surcharge > cap:  # marginal relief on surcharge
                surcharge = max(0.0, cap - tax)
            prev_rate = rate

    cess = (tax + surcharge) * 0.04
    total = tax + surcharge + cess
    notes.append("Assumes resident individual with only slab-rate income (no capital gains/special-rate income).")
    return {
        "financial_year": financial_year, "regime": regime, "gross_income": _r(gross),
        "standard_deduction": std, "other_deductions": _r(ded), "taxable_income": _r(taxable),
        "tax_on_slabs": _r(slab_tax), "rebate": _r(rebate), "marginal_relief": _r(marginal_relief),
        "surcharge": _r(surcharge), "health_education_cess": _r(cess),
        "total_tax": round(total), "effective_tax_rate_percent": _r(total / gross * 100 if gross else 0),
        "monthly_tax": _r(total / 12), "notes": notes,
    }


# ---------------------------------------------------------------- live FX
_FX_URLS = [
    "https://api.frankfurter.dev/v1/latest?base={src}&symbols={dst}",
    "https://api.frankfurter.app/latest?from={src}&to={dst}",
]


def currency_convert(amount: float, from_currency: str, to_currency: str) -> dict:
    """Live reference rates from the European Central Bank (via Frankfurter, no API key)."""
    amt = _positive("amount", amount, allow_zero=True)
    src, dst = from_currency.upper().strip(), to_currency.upper().strip()
    if src == dst:
        return {"amount": amt, "from": src, "to": dst, "rate": 1.0, "converted": _r(amt)}
    last_err: Exception | None = None
    for url in _FX_URLS:
        try:
            resp = httpx.get(url.format(src=src, dst=dst), timeout=8, follow_redirects=True)
            resp.raise_for_status()
            data = resp.json()
            rate = float(data["rates"][dst])
            return {"amount": amt, "from": src, "to": dst, "rate": rate,
                    "converted": _r(amt * rate), "rate_date": data.get("date"),
                    "source": "European Central Bank reference rate (Frankfurter API)"}
        except Exception as exc:  # try the next mirror
            last_err = exc
    raise RuntimeError(f"Could not fetch exchange rate {src}->{dst}: {last_err}")


# ---------------------------------------------------------------- registry
def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


_num = lambda d: {"type": "number", "description": d}  # noqa: E731

TOOL_SCHEMAS = [
    _fn("calculator", "Evaluate an arithmetic expression. Use for ANY arithmetic not covered by other tools. "
        "Supports + - * / ** % //, parentheses, sqrt, log, exp, round, min, max. No thousands separators.",
        {"expression": {"type": "string", "description": "e.g. (125000*0.3)/12"}}, ["expression"]),
    _fn("loan_emi", "Monthly EMI, total interest and total payment for a reducing-balance loan.",
        {"principal": _num("Loan amount"), "annual_rate_percent": _num("Annual interest rate, e.g. 8.5"),
         "tenure_months": {"type": "integer", "description": "Tenure in months (years*12)"}},
        ["principal", "annual_rate_percent", "tenure_months"]),
    _fn("sip_calculator", "Future value of a monthly SIP with optional yearly step-up.",
        {"monthly_investment": _num("Monthly amount"), "annual_return_percent": _num("Expected annual return %"),
         "years": _num("Duration in years"), "annual_step_up_percent": _num("Yearly increase in SIP %, default 0")},
        ["monthly_investment", "annual_return_percent", "years"]),
    _fn("lumpsum_calculator", "Compound-interest maturity of a one-time investment or fixed deposit.",
        {"principal": _num("Amount invested"), "annual_rate_percent": _num("Annual rate %"),
         "years": _num("Years"), "compounding_per_year": {"type": "integer",
                                                          "description": "1=yearly, 4=quarterly (Indian FDs), 12=monthly"}},
        ["principal", "annual_rate_percent", "years"]),
    _fn("cagr", "Compound annual growth rate between two values.",
        {"start_value": _num("Initial value"), "end_value": _num("Final value"), "years": _num("Years")},
        ["start_value", "end_value", "years"]),
    _fn("inflation_adjust", "Future cost of an amount after inflation, and today's value of a future amount.",
        {"amount": _num("Amount"), "annual_inflation_percent": _num("Inflation %"), "years": _num("Years")},
        ["amount", "annual_inflation_percent", "years"]),
    _fn("income_tax_india", "Indian income tax for a resident individual (FY 2025-26 / 2026-27), new or old regime, "
        "incl. standard deduction, rebate, marginal relief, surcharge and 4% cess. Call twice to compare regimes.",
        {"gross_income": _num("Annual gross income in INR"),
         "regime": {"type": "string", "enum": ["new", "old"]},
         "salaried": {"type": "boolean", "description": "True if salary/pension income (gets standard deduction)"},
         "age": {"type": "integer", "description": "Age in years (affects old-regime exemption)"},
         "deductions": _num("Old regime only: total of 80C, 80D, HRA exemption, etc."),
         "financial_year": {"type": "string", "enum": sorted(_SUPPORTED_FY)}},
        ["gross_income", "regime"]),
    _fn("currency_convert", "Convert money between currencies using today's live ECB reference rate.",
        {"amount": _num("Amount"), "from_currency": {"type": "string", "description": "ISO code, e.g. USD"},
         "to_currency": {"type": "string", "description": "ISO code, e.g. INR"}},
        ["amount", "from_currency", "to_currency"]),
]

TOOLS: dict[str, Callable[..., dict]] = {
    "calculator": calculator, "loan_emi": loan_emi, "sip_calculator": sip_calculator,
    "lumpsum_calculator": lumpsum_calculator, "cagr": cagr, "inflation_adjust": inflation_adjust,
    "income_tax_india": income_tax_india, "currency_convert": currency_convert,
}


def run_tool(name: str, arguments: str | dict) -> dict[str, Any]:
    """Execute a tool by name; errors are returned (not raised) so the LLM can recover."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'"}
    try:
        args = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments)
        return TOOLS[name](**args)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

import pytest

from app.tools import (cagr, calculator, income_tax_india, inflation_adjust, loan_emi,
                       lumpsum_calculator, run_tool, sip_calculator)


# ---- calculator
def test_calculator_basic():
    assert calculator("(125000*0.3)/12")["result"] == 3125.0
    assert calculator("2^10")["result"] == 1024


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "a.b", "[1,2]"])
def test_calculator_rejects_code(expr):
    assert "error" in run_tool("calculator", {"expression": expr})


# ---- loans
def test_emi_matches_formula():
    r = loan_emi(2_500_000, 8.5, 240)
    p, i, n = 2_500_000, 8.5 / 1200, 240
    assert r["monthly_emi"] == round(p * i * (1 + i) ** n / ((1 + i) ** n - 1), 2)
    assert r["monthly_emi"] == pytest.approx(21695.58, abs=0.01)
    assert r["total_payment"] == pytest.approx(r["monthly_emi"] * 240, abs=1)


def test_emi_zero_interest():
    assert loan_emi(120_000, 0, 12)["monthly_emi"] == 10_000


# ---- investing
def test_sip_matches_closed_form():
    r = sip_calculator(10_000, 12, 10)
    i, n = 0.01, 120
    expected = 10_000 * ((1 + i) ** n - 1) / i * (1 + i)
    assert r["maturity_value"] == pytest.approx(expected, abs=0.01)
    assert r["total_invested"] == 1_200_000


def test_sip_step_up_increases_installments():
    r = sip_calculator(10_000, 12, 3, annual_step_up_percent=10)
    assert r["total_invested"] == pytest.approx(12 * (10_000 + 11_000 + 12_100), abs=0.01)
    assert r["final_monthly_installment"] == pytest.approx(12_100, abs=0.01)


def test_fd_quarterly():
    r = lumpsum_calculator(500_000, 7.1, 3, 4)
    assert r["maturity_value"] == pytest.approx(500_000 * (1 + 0.071 / 4) ** 12, abs=0.01)


def test_cagr_and_inflation():
    assert cagr(200_000, 350_000, 4)["cagr_percent"] == pytest.approx(15.0163, abs=1e-3)
    assert inflation_adjust(100, 6, 1)["future_cost_of_todays_amount"] == 106.0


# ---- income tax (FY 2026-27, values worked by hand from the slab tables)
@pytest.mark.parametrize("gross, expected", [
    (1_275_000, 0),          # 12L taxable after 75k std deduction -> full rebate
    (1_300_000, 26_000),     # marginal relief: tax limited to 25,000 + 4% cess
    (1_800_000, 150_800),
    (2_000_000, 192_400),
])
def test_new_regime(gross, expected):
    assert income_tax_india(gross, "new")["total_tax"] == expected


def test_old_regime_with_deductions():
    # taxable 16L: 12,500 + 1,00,000 + 1,80,000 = 2,92,500 -> +4% cess
    assert income_tax_india(1_800_000, "old", deductions=150_000)["total_tax"] == 304_200


def test_old_regime_rebate_and_senior():
    assert income_tax_india(550_000, "old")["total_tax"] == 0
    # 70-year-old, 9.5L taxable: (5L-3L)*5% + (9.5L-5L)*20% = 10,000 + 90,000 -> +4%
    assert income_tax_india(1_000_000, "old", age=70)["total_tax"] == 104_000


def test_surcharge_marginal_relief():
    # taxable 50,10,000: slab tax 10,83,000; surcharge capped so tax+sur = 10,80,000 + 10,000
    r = income_tax_india(5_085_000, "new")
    assert r["surcharge"] == 7_000
    assert r["total_tax"] == round(1_090_000 * 1.04)


def test_new_regime_ignores_deductions():
    r = income_tax_india(1_800_000, "new", deductions=150_000)
    assert r["total_tax"] == 150_800 and r["other_deductions"] == 0


def test_invalid_inputs_return_errors():
    assert "error" in run_tool("loan_emi", {"principal": -5, "annual_rate_percent": 8, "tenure_months": 12})
    assert "error" in run_tool("income_tax_india", {"gross_income": 1e6, "regime": "old", "financial_year": "2019-20"})
    assert "error" in run_tool("nope", {})


def test_currency_convert_parses_api(monkeypatch):
    import httpx
    from app import tools

    def fake_get(url, **kw):
        return httpx.Response(200, json={"amount": 1.0, "base": "USD", "date": "2026-12-01", "rates": {"INR": 92.5}},
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(tools.httpx, "get", fake_get)
    r = tools.currency_convert(1200, "usd", "inr")
    assert r["converted"] == 111_000.0 and r["rate_date"] == "2026-12-01"

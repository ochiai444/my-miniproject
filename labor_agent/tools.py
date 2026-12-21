"""임금 계산 도구 (Agentic RAG의 외부 Tool).

입력이 잘못되면 예외 대신 안내 문장을 돌려준다: LLM이 읽고 사용자에게 다시 묻거나 스스로 고칠 수 있게.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, timedelta

from langchain_core.tools import tool

from .config import MINIMUM_WAGE

WEEKS_PER_MONTH = 365 / 7 / 12  # ≈ 4.345주
MAX_WEEKLY_HOURS = 168          # 1주 = 168시간 (그 이상은 입력 오류)


def _won(x: float) -> str:
    return f"{round(x):,}원"


def _parse_date(s: str) -> date:
    return datetime.strptime(s.strip(), "%Y-%m-%d").date()


def _minus_months(d: date, months: int) -> date:
    """d에서 months개월 전 같은 날 (그 달에 없는 날이면 말일)."""
    y, m = divmod(d.year * 12 + (d.month - 1) - months, 12)
    m += 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def _check_inputs(hourly_wage: float | None = None, weekly_hours: float | None = None) -> str | None:
    """잘못된 숫자 입력이면 안내문, 괜찮으면 None."""
    if hourly_wage is not None and hourly_wage <= 0:
        return f"시급은 0보다 커야 합니다 (입력: {hourly_wage})."
    if weekly_hours is not None and not 0 < weekly_hours <= MAX_WEEKLY_HOURS:
        return f"1주 소정근로시간은 0보다 크고 {MAX_WEEKLY_HOURS}시간 이하여야 합니다 (입력: {weekly_hours})."
    return None


def _holiday_hours(weekly_hours: float) -> float:
    """1주 주휴시간: 주 15시간 미만이면 0, 아니면 (min(주 소정근로시간, 40) ÷ 40) × 8."""
    return 0.0 if weekly_hours < 15 else min(weekly_hours, 40) / 40 * 8


@tool
def calc_weekly_holiday_pay(hourly_wage: float, weekly_hours: float) -> str:
    """주휴수당을 계산한다.
    hourly_wage: 시급(원).
    weekly_hours: 1주 소정근로시간. 주마다 다르면 4주 동안을 평균한 1주 소정근로시간을 넣는다."""
    if problem := _check_inputs(hourly_wage, weekly_hours):
        return problem
    if weekly_hours < 15:
        return (
            f"4주 평균 1주 소정근로시간 {weekly_hours}시간은 15시간 미만이라 주휴수당 지급 대상이 아닙니다 "
            "(근로기준법 제18조제3항: 4주 동안 평균하여 1주 15시간 미만인 근로자는 제55조 주휴일 적용 제외)."
        )
    paid_hours = _holiday_hours(weekly_hours)
    weekly = paid_hours * hourly_wage
    return (
        f"주휴시간 = min({weekly_hours}, 40) ÷ 40 × 8 = {paid_hours:.2f}시간 (주 5일 기준 1일 소정근로시간 비례)\n"
        f"주휴수당(1주) = {paid_hours:.2f}시간 × {_won(hourly_wage)} = {_won(weekly)}\n"
        f"월 환산(×{WEEKS_PER_MONTH:.3f}주, 추정치) ≈ {_won(weekly * WEEKS_PER_MONTH)}\n"
        "근거: 근로기준법 제55조(유급휴일), 시행령 제30조. 그 주의 소정근로일을 개근해야 발생합니다."
    )


@tool
def calc_monthly_wage(hourly_wage: float, weekly_hours: float) -> str:
    """시급과 1주 소정근로시간(4주 평균)으로 주휴수당을 포함한 월급(세전)을 계산한다."""
    if problem := _check_inputs(hourly_wage, weekly_hours):
        return problem
    holiday = _holiday_hours(weekly_hours)
    exact = (weekly_hours + holiday) * WEEKS_PER_MONTH
    # 실무에서는 월 유급시간을 반올림해 정수로 쓴다 (주 40시간 → 208.57 → 209시간)
    monthly_hours = round(exact)
    lines = [
        f"월 유급시간 = (소정 {weekly_hours}h + 주휴 {holiday:.2f}h) × {WEEKS_PER_MONTH:.3f}주 = {exact:.2f} → {monthly_hours}시간",
        f"월급(세전) = {monthly_hours}시간 × {_won(hourly_wage)} = {_won(monthly_hours * hourly_wage)}",
    ]
    if weekly_hours < 15:
        lines.append("주 15시간 미만이라 주휴수당은 포함하지 않았습니다 (근로기준법 제18조제3항).")
    if weekly_hours > 40:
        lines.append(
            "주 40시간을 넘는 시간은 연장근로라 상시 5명 이상 사업장이면 50% 가산수당이 붙습니다(근로기준법 제56조). "
            "이 계산에는 가산분이 빠져 있습니다."
        )
    lines.append("참고: 주 40시간이면 월 209시간이며, 최저임금 월 환산액도 이 기준(최저임금법 시행령 제5조)으로 고시됩니다.")
    return "\n".join(lines)


@tool
def check_minimum_wage(hourly_wage: float, year: int) -> str:
    """시급이 해당 연도 최저임금 이상인지 확인하고 월 환산액(209시간 기준)을 알려준다."""
    if problem := _check_inputs(hourly_wage):
        return problem
    if year not in MINIMUM_WAGE:
        known = ", ".join(f"{y}년 {w:,}원" for y, w in sorted(MINIMUM_WAGE.items()))
        return f"{year}년 최저임금은 내장 표에 없습니다(내장: {known}). 웹 검색이나 최저임금위원회 고시로 확인해야 합니다."
    mw = MINIMUM_WAGE[year]
    diff = hourly_wage - mw
    verdict = "최저임금 이상입니다." if diff >= 0 else f"최저임금보다 시간당 {_won(-diff)} 적어 최저임금법 위반 소지가 있습니다."
    return (
        f"{year}년 최저임금: 시급 {mw:,}원 (월 209시간 환산 {_won(mw * 209)})\n"
        f"입력 시급 {_won(hourly_wage)} → {verdict}\n"
        "근거: 최저임금법 제6조(최저임금의 효력). 1년 이상 근로계약을 맺은 수습 3개월 이내 근로자는 10% 감액 가능하나 "
        "단순노무직은 제외됩니다(최저임금법 제5조제2항, 시행령 제3조)."
    )


@tool
def calc_severance_pay(
    start_date: str,
    end_date: str,
    last_3_months_wages: float,
    annual_bonus: float = 0,
    annual_leave_allowance: float = 0,
    weekly_hours: float = 40,
    daily_ordinary_wage: float = 0,
) -> str:
    """퇴직금을 계산한다.
    start_date/end_date: 입사일·퇴사일(마지막 근무일 다음 날), 'YYYY-MM-DD'.
    last_3_months_wages: 퇴직 전 3개월 기본급·수당 총액(원, 세전). 상여금·연차수당은 빼고 넣는다.
    annual_bonus: 최근 1년 상여금 총액, annual_leave_allowance: 최근 1년 연차수당 총액(선택, 3개월 임금과 중복 금지).
    weekly_hours: 4주 평균 1주 소정근로시간(기본 40).
    daily_ordinary_wage: 1일 통상임금(선택). 평균임금보다 크면 이 값을 기준으로 한다."""
    try:
        start, end = _parse_date(start_date), _parse_date(end_date)
    except ValueError:
        return "날짜 형식은 YYYY-MM-DD 이어야 합니다."
    if end <= start:
        return "퇴사일은 입사일보다 뒤여야 합니다."
    if problem := _check_inputs(weekly_hours=weekly_hours):
        return problem
    if last_3_months_wages <= 0:
        return "퇴직 전 3개월 임금 총액은 0보다 커야 합니다."
    if min(annual_bonus, annual_leave_allowance, daily_ordinary_wage) < 0:
        return "상여금·연차수당·통상임금은 음수일 수 없습니다."
    if weekly_hours < 15:
        return (
            f"4주 평균 1주 소정근로시간 {weekly_hours}시간은 15시간 미만이라 퇴직금 지급 대상이 아닙니다 "
            "(근로자퇴직급여 보장법 제4조제1항 단서)."
        )
    # 계속근로기간 1년: 입사일의 1년 뒤 같은 날짜가 퇴사일(마지막 근무일 다음 날) 이전이어야 한다
    try:
        anniversary = start.replace(year=start.year + 1)
    except ValueError:  # 2월 29일 입사
        anniversary = date(start.year + 1, 3, 1)
    if end < anniversary:
        return (
            f"재직기간이 {start}~{end - timedelta(days=1)}로 1년 미만이라 퇴직금 지급 대상이 아닙니다 "
            f"(근로자퇴직급여 보장법 제4조제1항: 계속근로기간 1년 미만 제외, 퇴사일이 {anniversary} 이후여야 함)."
        )
    total_days = (end - start).days
    period_days = (end - _minus_months(end, 3)).days
    wage_sum = last_3_months_wages + annual_bonus * 3 / 12 + annual_leave_allowance * 3 / 12
    avg_daily = wage_sum / period_days
    base_daily, base_label = avg_daily, "평균임금"
    if daily_ordinary_wage > avg_daily:
        base_daily, base_label = daily_ordinary_wage, "통상임금(평균임금보다 커서 대체)"
    severance = base_daily * 30 * total_days / 365
    return (
        f"재직일수: {total_days}일\n"
        f"1일 평균임금 = (3개월 임금 {_won(last_3_months_wages)} + 상여 {_won(annual_bonus)}×3/12 "
        f"+ 연차수당 {_won(annual_leave_allowance)}×3/12) ÷ {period_days}일 = {_won(avg_daily)}\n"
        f"적용 1일 임금: {_won(base_daily)} ({base_label})\n"
        f"퇴직금 = {_won(base_daily)} × 30일 × {total_days}/365 = {_won(severance)}\n"
        "근거: 근로자퇴직급여 보장법 제8조, 근로기준법 제2조제1항제6호(평균임금)·제2조제2항(통상임금이 더 크면 통상임금). "
        "고용노동부 퇴직금 계산기(moel.go.kr)로 교차 확인을 권장합니다."
    )


CALC_TOOLS = [calc_weekly_holiday_pay, calc_monthly_wage, check_minimum_wage, calc_severance_pay]
CALC_TOOL_MAP = {t.name: t for t in CALC_TOOLS}

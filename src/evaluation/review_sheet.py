"""Excel sheet for a human to review the head-to-head generation comparison.

One row per question: the query, both models' answers, the LLM judge's choice
and rationale, then two empty columns for the human (choice and comment).
The human choice column has a drop-down (model A, model B, tie) so answers
stay comparable with the judge's verdicts.
"""

from __future__ import annotations

from pathlib import Path

HEADERS_FIXED = ("Case", "Query")
HUMAN_CHOICE = "Human choice"
HUMAN_COMMENT = "Human comment"
SHEET_NAME = "Pairwise review"
#: Excel refuses longer cell text.
MAX_CELL = 32_767


def review_rows(cases, pairwise: dict, arms: dict) -> tuple[list[str], list[list[str]]]:
    """Build the header and one row per case (pure, no Excel needed).

    Args:
        cases: Generation cases (``id``, ``query``), in dataset order.
        pairwise: ``compare_arms`` output (``arm_a``, ``arm_b``, ``case_results``).
        arms: Arm results by name, holding each case's saved answer.

    Returns:
        The header and the rows; the two human columns are empty.
    """
    arm_a, arm_b = pairwise["arm_a"], pairwise["arm_b"]
    answers = {
        name: {r["case_id"]: r for r in arms[name]["case_results"]}
        for name in (arm_a, arm_b)
    }
    verdicts = {row["case_id"]: row for row in pairwise["case_results"]}
    header = [
        *HEADERS_FIXED,
        f"Answer A ({arm_a})",
        f"Answer B ({arm_b})",
        "Judge winner",
        "Judge rationale",
        HUMAN_CHOICE,
        HUMAN_COMMENT,
    ]
    winner_names = {"A": arm_a, "B": arm_b, "tie": "tie"}
    rows = []
    for case in cases:
        verdict = verdicts.get(case.id, {})
        if "judge_error" in verdict:
            winner, rationale = "judge error", verdict["judge_error"]
        else:
            winner = winner_names.get(verdict.get("winner"), "")
            rationale = verdict.get("rationale", "")
        rows.append(
            [
                case.id,
                case.query,
                _answer_text(answers[arm_a].get(case.id)),
                _answer_text(answers[arm_b].get(case.id)),
                winner,
                rationale,
                "",
                "",
            ]
        )
    return header, rows


def _answer_text(result: dict | None) -> str:
    """The saved answer, or why there is none."""
    if not result:
        return "(no result)"
    if result.get("status") == "error":
        return f"(generation error: {result.get('error', 'unknown')})"
    return result.get("answer") or "(empty answer)"


def write_review_sheet(path: Path, cases, pairwise: dict, arms: dict) -> Path:
    """Write the review workbook and return its path.

    Raises:
        ModuleNotFoundError: When ``openpyxl`` is not installed.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    header, rows = review_rows(cases, pairwise, arms)
    book = Workbook()
    sheet = book.active
    sheet.title = SHEET_NAME
    sheet.append(header)
    for row in rows:
        sheet.append(
            [value[:MAX_CELL] if isinstance(value, str) else value for value in row]
        )

    bold = Font(bold=True)
    human_fill = PatternFill("solid", fgColor="FFF2CC")
    for cell in sheet[1]:
        cell.font = bold
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    widths = [10, 45, 70, 70, 22, 60, 18, 45]
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[sheet.cell(row=1, column=index).column_letter].width = (
            width
        )
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        row[-2].fill = human_fill
        row[-1].fill = human_fill
    sheet.freeze_panes = "C2"

    if rows:
        options = f'"{pairwise["arm_a"]},{pairwise["arm_b"]},tie"'
        # Excel limits a list validation to 255 characters; fall back to letters.
        if len(options) > 255:
            options = '"A,B,tie"'
        choice = DataValidation(type="list", formula1=options, allow_blank=True)
        column = sheet.cell(row=1, column=len(header) - 1).column_letter
        choice.add(f"{column}2:{column}{len(rows) + 1}")
        sheet.add_data_validation(choice)

    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path

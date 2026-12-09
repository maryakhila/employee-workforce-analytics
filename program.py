"""
Employee Productivity and Workforce Analytics
Main application: program.py

Permitted libraries used: pandas, numpy, matplotlib, datetime, os, csv.
The input CSV is never overwritten. Cleaning is performed on an in-memory copy.
"""
import os
import csv
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INSTRUCTION_FILE = "instruction.txt"
DATASET_FILE = "employee_workforce.csv"
LOG_FILE = "log.txt"

REQUIRED_COLUMNS = [
    "employee_id", "department", "role", "join_date", "review_date",
    "projects_completed", "tasks_completed", "hours_worked",
    "quality_score", "training_hours"
]

TASK_NAMES = {
    1: "Workforce data audit",
    2: "Productivity indicators",
    3: "Department comparison",
    4: "Training and quality profile",
    5: "Department dashboard"
}


def load_instructions():
    """Read and display the assigned set instructions."""
    try:
        with open(INSTRUCTION_FILE, "r", encoding="utf-8") as file:
            content = file.read()
        print("\n" + content)
    except FileNotFoundError:
        print("Warning: instruction.txt was not found. Continuing with built-in menu.")


def load_dataset(filename=DATASET_FILE):
    """Load CSV data and verify its required structure."""
    if not os.path.exists(filename):
        raise FileNotFoundError("Dataset file not found: " + filename)
    data = pd.read_csv(filename)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))
    return data


def clean_dataset(raw):
    """
    Clean a copy of the input data.
    Decisions:
    - Remove exact duplicate rows.
    - Strip text whitespace and standardize department/role capitalization.
    - Parse dates safely; invalid dates become NaT.
    - Convert numeric fields safely; invalid values become NaN.
    - Invalid negative counts/hours and quality outside 0-100 become NaN.
    - Exclude records with invalid employee IDs or impossible review-before-join dates
      from analytical calculations.
    - Impute numeric missing values with the median (robust to outliers);
      categorical missing values with the mode.
    """
    data = raw.copy()
    before = len(data)
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    for column in ["employee_id", "department", "role"]:
        data[column] = data[column].astype("string").str.strip()

    data["department"] = data["department"].str.title()
    data["role"] = data["role"].str.title()
    data["employee_id"] = data["employee_id"].replace({"": pd.NA, "Nan": pd.NA, "None": pd.NA})

    date_invalid = {}
    for column in ["join_date", "review_date"]:
        original_nonmissing = data[column].notna()
        data[column] = pd.to_datetime(data[column], errors="coerce")
        date_invalid[column] = int((original_nonmissing & data[column].isna()).sum())

    numeric_columns = [
        "projects_completed", "tasks_completed", "hours_worked",
        "quality_score", "training_hours"
    ]
    numeric_invalid = {}
    for column in numeric_columns:
        original_nonmissing = data[column].notna()
        data[column] = pd.to_numeric(data[column], errors="coerce")
        numeric_invalid[column] = int((original_nonmissing & data[column].isna()).sum())

    # Domain validation
    for column in ["projects_completed", "tasks_completed"]:
        data.loc[data[column] < 0, column] = np.nan
    data.loc[data["hours_worked"] <= 0, "hours_worked"] = np.nan
    data.loc[(data["quality_score"] < 0) | (data["quality_score"] > 100), "quality_score"] = np.nan
    data.loc[data["training_hours"] < 0, "training_hours"] = np.nan

    date_order_invalid = (
        data["join_date"].notna() & data["review_date"].notna() &
        (data["review_date"] < data["join_date"])
    )
    date_order_count = int(date_order_invalid.sum())

    # Records without usable identifiers or valid date order are excluded.
    data = data[data["employee_id"].notna()].copy()
    data = data[~date_order_invalid].copy()

    # Fill categorical missing values with mode; numeric fields with median.
    for column in ["department", "role"]:
        mode_values = data[column].mode(dropna=True)
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
        data[column] = data[column].fillna(fill_value)

    for column in numeric_columns:
        median_value = data[column].median()
        data[column] = data[column].fillna(median_value if pd.notna(median_value) else 0)

    report = {
        "records_before": before,
        "exact_duplicates_removed": duplicate_count,
        "records_after_duplicate_removal": before - duplicate_count,
        "invalid_join_dates": date_invalid["join_date"],
        "invalid_review_dates": date_invalid["review_date"],
        "review_before_join": date_order_count,
        "invalid_numeric_conversions": numeric_invalid,
        "records_after_cleaning": len(data),
        "missing_values_before": raw.isna().sum().to_dict()
    }
    return data, report


def print_cleaning_summary(report):
    """Display the common audit/cleaning summary."""
    print("\n--- DATA CLEANING SUMMARY ---")
    for key, value in report.items():
        print(f"{key}: {value}")


def task1_workforce_audit(raw, clean, report):
    """Task 1: inspect data quality, validate fields and report decisions."""
    print("\n=== TASK 1: WORKFORCE DATA AUDIT ===")
    print("Original dimensions:", raw.shape)
    print("Original columns:", list(raw.columns))
    print("\nOriginal data types:\n", raw.dtypes)
    print("\nMissing values by column:\n", raw.isna().sum())
    print_cleaning_summary(report)
    print("\nCleaning decisions:")
    print("- Exact duplicate rows removed.")
    print("- Text whitespace trimmed; department and role labels title-cased.")
    print("- Dates and numeric fields converted safely; invalid conversions flagged.")
    print("- Negative project/task counts, non-positive hours, out-of-range quality and negative training are treated as missing.")
    print("- Invalid date-order records and rows without employee IDs are excluded.")
    print("- Remaining missing categories use mode; remaining numeric missing values use median.")
    print("Cleaned dimensions:", clean.shape)
    return {
        "summary": f"Original records={report['records_before']}; duplicates removed={report['exact_duplicates_removed']}; cleaned records={report['records_after_cleaning']}"
    }


def add_productivity_columns(data):
    """Return a copy with safely calculated productivity indicators."""
    result = data.copy()
    valid_hours = result["hours_worked"] > 0
    result["tasks_per_hour"] = np.where(
        valid_hours, result["tasks_completed"] / result["hours_worked"], np.nan
    )
    result["projects_per_100_hours"] = np.where(
        valid_hours, result["projects_completed"] / result["hours_worked"] * 100, np.nan
    )
    return result


def task2_productivity(data):
    """Task 2: calculate productivity summaries and top five employees."""
    print("\n=== TASK 2: PRODUCTIVITY INDICATORS ===")
    result = add_productivity_columns(data)
    for metric in ["tasks_per_hour", "projects_per_100_hours"]:
        print(f"\n{metric}:")
        print("Mean:", round(result[metric].mean(), 4))
        print("Median:", round(result[metric].median(), 4))
    top_five = result.nlargest(5, "tasks_per_hour")[
        ["employee_id", "department", "role", "tasks_per_hour"]
    ]
    print("\nTop five employees by tasks per hour:\n", top_five.to_string(index=False))
    return {
        "mean_tasks_per_hour": round(float(result["tasks_per_hour"].mean()), 4),
        "median_tasks_per_hour": round(float(result["tasks_per_hour"].median()), 4),
        "top_five_ids": tuple(top_five["employee_id"].tolist())
    }


def task3_department_comparison(data):
    """Task 3: calculate and compare department-level performance."""
    print("\n=== TASK 3: DEPARTMENT COMPARISON ===")
    result = add_productivity_columns(data)
    summary = result.groupby("department").agg(
        employee_count=("employee_id", "nunique"),
        average_quality_score=("quality_score", "mean"),
        average_tasks_per_hour=("tasks_per_hour", "mean"),
        total_projects_completed=("projects_completed", "sum")
    ).sort_values("department" if False else "average_quality_score", ascending=False)
    print(summary.round(3).to_string())
    best_quality = summary["average_quality_score"].idxmax()
    best_productivity = summary["average_tasks_per_hour"].idxmax()
    print("\nHighest average quality:", best_quality,
          round(float(summary.loc[best_quality, "average_quality_score"]), 2))
    print("Highest average tasks/hour:", best_productivity,
          round(float(summary.loc[best_productivity, "average_tasks_per_hour"]), 4))
    # Dictionary is used meaningfully for a grouped summary.
    department_summary = summary.to_dict(orient="index")
    return {
        "department_summary": department_summary,
        "highest_quality_department": best_quality,
        "highest_productivity_department": best_productivity
    }


def task4_training_quality(data):
    """Task 4: compare quality across training exposure groups."""
    print("\n=== TASK 4: TRAINING AND QUALITY PROFILE ===")
    result = data.copy()
    conditions = [
        result["training_hours"] < 5,
        result["training_hours"].between(5, 14.99, inclusive="both"),
        result["training_hours"] >= 15
    ]
    result["training_group"] = np.select(
        conditions, ["Low", "Moderate", "High"], default="Unclassified"
    )
    summary = result.groupby("training_group").agg(
        employee_count=("employee_id", "count"),
        average_training_hours=("training_hours", "mean"),
        average_quality_score=("quality_score", "mean")
    ).reindex(["Low", "Moderate", "High"])
    print(summary.round(3).to_string())
    print("\nInterpretation:")
    print("The group averages describe an association, not proof of causation.")
    print("Employees may differ in role, experience, workload, manager support or prior performance.")
    print("Training participation may also be targeted at employees who need support.")
    print("A causal conclusion would require a stronger design, such as a controlled or longitudinal study.")
    return {"training_group_averages": summary.to_dict(orient="index")}


def task5_department_dashboard(data):
    """Task 5: create the three required charts and save PNG files."""
    print("\n=== TASK 5: DEPARTMENT DASHBOARD ===")
    result = add_productivity_columns(data)

    quality_by_department = result.groupby("department")["quality_score"].mean().sort_index()
    plt.figure(figsize=(10, 6))
    quality_by_department.plot(kind="bar")
    plt.title("Average Quality Score by Department")
    plt.xlabel("Department")
    plt.ylabel("Average quality score (0-100)")
    plt.tight_layout()
    plt.savefig("average_quality_by_department.png", dpi=150)
    plt.close()

    monthly = result.set_index("review_date").resample("MS")["projects_completed"].sum()
    plt.figure(figsize=(11, 6))
    monthly.plot(kind="line", marker="o")
    plt.title("Monthly Completed Projects")
    plt.xlabel("Review month")
    plt.ylabel("Total projects completed")
    plt.tight_layout()
    plt.savefig("monthly_completed_projects.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.scatter(result["training_hours"], result["quality_score"], alpha=0.6)
    plt.title("Training Hours versus Quality Score")
    plt.xlabel("Training hours")
    plt.ylabel("Quality score")
    plt.tight_layout()
    plt.savefig("training_hours_vs_quality_score.png", dpi=150)
    plt.close()

    print("Saved charts:")
    print("- average_quality_by_department.png")
    print("- monthly_completed_projects.png")
    print("- training_hours_vs_quality_score.png")
    highest_month = monthly.idxmax() if not monthly.empty else None
    highest_month_text = highest_month.strftime("%Y-%m") if highest_month is not None else "N/A"
    highest_month_value = int(monthly.max()) if not monthly.empty else 0
    print("Month with most completed projects:", highest_month_text, "-", highest_month_value)
    return {
        "charts": (
            "average_quality_by_department.png",
            "monthly_completed_projects.png",
            "training_hours_vs_quality_score.png"
        ),
        "highest_project_month": highest_month_text,
        "highest_month_projects": highest_month_value
    }


def append_log(task_number, user_inputs, output_summary):
    """Append a complete operation record; never overwrite existing log entries."""
    record = (
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Task Number: {task_number}\n"
        f"Task Name: {TASK_NAMES[task_number]}\n"
        f"Input: {user_inputs}\n"
        f"Dataset filename: {DATASET_FILE}\n"
        f"Output: {output_summary}\n"
        + ("-" * 60) + "\n"
    )
    with open(LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(record)
    print("Operation appended to", LOG_FILE)


def show_menu():
    """Display available tasks and exit option."""
    print("\n========== EXAMINATION MENU ==========")
    print("Assigned set: Employee Productivity and Workforce Analytics")
    for number, name in TASK_NAMES.items():
        print(f"{number}. {name}")
    print("6. Exit")


def get_valid_selection():
    """Validate menu input using a loop and conditional statements."""
    while True:
        selection = input("Select a task (1-6): ").strip()
        if not selection:
            print("Selection cannot be blank. Try again.")
            continue
        try:
            number = int(selection)
        except ValueError:
            print("Enter a numeric menu option.")
            continue
        if number < 1 or number > 6:
            print("Out-of-range selection. Choose 1 to 6.")
            continue
        return number


def main():
    """Control the menu, task execution, logging choice and repeat workflow."""
    load_instructions()
    try:
        raw_data = load_dataset()
        clean_data, cleaning_report = clean_dataset(raw_data)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print("Unable to start:", error)
        return

    task_functions = {
        1: lambda: task1_workforce_audit(raw_data, clean_data, cleaning_report),
        2: lambda: task2_productivity(clean_data),
        3: lambda: task3_department_comparison(clean_data),
        4: lambda: task4_training_quality(clean_data),
        5: lambda: task5_department_dashboard(clean_data)
    }

    while True:
        show_menu()
        selection = get_valid_selection()
        if selection == 6:
            print("Exiting program. Goodbye.")
            break

        try:
            result = task_functions[selection]()
            summary = str(result)
            log_choice = input("\nRecord this operation in log.txt? (yes/no): ").strip().lower()
            if log_choice in ("yes", "y"):
                extra_input = input("Enter any task-specific inputs/options (or press Enter): ").strip()
                append_log(selection, extra_input or "Default analysis; no additional options", summary)
            elif log_choice not in ("no", "n"):
                print("Unrecognized logging choice; operation was not logged.")
        except Exception as error:
            print("The selected task could not be completed safely:", error)

        repeat = input("\nWould you like to perform another task? (yes/no): ").strip().lower()
        if repeat not in ("yes", "y"):
            print("Program ended. Goodbye.")
            break


if __name__ == "__main__":
    main()

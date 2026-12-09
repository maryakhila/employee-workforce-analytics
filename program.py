
import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# --------------------------------------------------
# EMPLOYEE PRODUCTIVITY AND WORKFORCE ANALYTICS
# --------------------------------------------------

CSV_FILE = "employee_workforce.csv"
LOG_FILE = "audit_log.txt"
OUTPUT_DIR = "charts"

REQUIRED_COLUMNS = [
    "employee_id",
    "department",
    "role",
    "join_date",
    "review_date",
    "projects_completed",
    "tasks_completed",
    "hours_worked",
    "quality_score",
    "training_hours"
]


def log_message(message):
    """Save audit messages in a log file."""
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - "
            f"{message}\n"
        )


def load_data():
    """Load employee CSV data."""
    if not os.path.exists(CSV_FILE):
        print(f"Error: {CSV_FILE} not found.")
        return None

    try:
        df = pd.read_csv(CSV_FILE)
        df.columns = df.columns.str.strip().str.lower()

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            print("Missing columns:", missing_columns)
            return None

        print("\nData loaded successfully.")
        print("Original records:", len(df))
        return df

    except Exception as error:
        print("Error loading CSV:", error)
        return None


def clean_data(df):
    """Clean and validate employee data."""
    df = df.copy()

    original_count = len(df)
    log_message("Data cleaning started.")

    # Remove exact duplicate rows
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    print("\nExact duplicate rows removed:", duplicate_count)
    log_message(f"Exact duplicate rows removed: {duplicate_count}")

    # Clean text columns
    for col in ["department", "role"]:
        df[col] = df[col].astype("string").str.strip()

    # Standardize department names without changing IT to It
    department_mapping = {
        "it": "IT",
        "hr": "HR",
        "finance": "Finance",
        "marketing": "Marketing",
        "sales": "Sales",
        "operations": "Operations",
        "human resources": "HR",
        "information technology": "IT"
    }

    df["department"] = df["department"].str.lower().map(
        department_mapping
    ).fillna(df["department"])

    # Convert dates
    df["join_date"] = pd.to_datetime(
        df["join_date"], errors="coerce"
    )

    df["review_date"] = pd.to_datetime(
        df["review_date"], errors="coerce"
    )

    invalid_join_dates = int(df["join_date"].isna().sum())
    invalid_review_dates = int(df["review_date"].isna().sum())

    print("Missing or invalid join dates:", invalid_join_dates)
    print("Missing or invalid review dates:", invalid_review_dates)

    log_message(
        f"Missing or invalid join dates: {invalid_join_dates}"
    )
    log_message(
        f"Missing or invalid review dates: {invalid_review_dates}"
    )

    # Convert numeric columns
    numeric_columns = [
        "projects_completed",
        "tasks_completed",
        "hours_worked",
        "quality_score",
        "training_hours"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Identify invalid numeric values
    invalid_projects = int((df["projects_completed"] < 0).sum())
    invalid_tasks = int((df["tasks_completed"] < 0).sum())
    invalid_hours = int((df["hours_worked"] <= 0).sum())
    invalid_quality = int(
        (
            (df["quality_score"] < 0) |
            (df["quality_score"] > 100)
        ).sum()
    )
    invalid_training = int((df["training_hours"] < 0).sum())

    print("\nInvalid numeric values:")
    print("Negative projects:", invalid_projects)
    print("Negative tasks:", invalid_tasks)
    print("Zero or negative hours:", invalid_hours)
    print("Quality outside 0-100:", invalid_quality)
    print("Negative training hours:", invalid_training)

    # Replace invalid values with NaN
    df.loc[df["projects_completed"] < 0, "projects_completed"] = np.nan
    df.loc[df["tasks_completed"] < 0, "tasks_completed"] = np.nan
    df.loc[df["hours_worked"] <= 0, "hours_worked"] = np.nan

    df.loc[
        (df["quality_score"] < 0) |
        (df["quality_score"] > 100),
        "quality_score"
    ] = np.nan

    df.loc[df["training_hours"] < 0, "training_hours"] = np.nan

    # Remove records with impossible review dates
    invalid_date_order = (
        df["join_date"].notna() &
        df["review_date"].notna() &
        (df["review_date"] < df["join_date"])
    )

    date_order_count = int(invalid_date_order.sum())

    print("Review dates before join dates:", date_order_count)

    log_message(
        f"Review dates before join dates: {date_order_count}"
    )

    df = df.loc[~invalid_date_order].copy()

    # Fill missing numeric values using department median,
    # then overall median if a department has no valid median.
    for col in numeric_columns:
        department_medians = df.groupby("department")[col].transform(
            "median"
        )
        df[col] = df[col].fillna(department_medians)
        df[col] = df[col].fillna(df[col].median())

    # Missing category values
    df["department"] = df["department"].fillna("Unknown")
    df["role"] = df["role"].fillna("Unknown")

    # Missing dates are retained and reported, not invented.
    print("\nRecords before cleaning:", original_count)
    print("Records after cleaning:", len(df))
    print("Records removed:", original_count - len(df))

    log_message(
        f"Records before cleaning: {original_count}"
    )
    log_message(
        f"Records after cleaning: {len(df)}"
    )
    log_message("Data cleaning completed.")

    return df


def workforce_audit(df):
    """Task 1: Workforce audit."""
    print("\n========== WORKFORCE AUDIT ==========")

    print("\nDataset shape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nDepartment distribution:")
    print(df["department"].value_counts())

    print("\nRole distribution:")
    print(df["role"].value_counts())

    print("\nNumerical summary:")
    print(df.describe())

    log_message("Workforce audit completed.")


def productivity_indicators(df):
    """Task 2: Productivity indicators."""
    print("\n========== PRODUCTIVITY INDICATORS ==========")

    total_employees = len(df)

    total_projects = df["projects_completed"].sum()
    total_tasks = df["tasks_completed"].sum()
    total_hours = df["hours_worked"].sum()

    avg_quality = df["quality_score"].mean()
    avg_training = df["training_hours"].mean()

    productivity_per_hour = (
        total_tasks / total_hours if total_hours > 0 else 0
    )

    projects_per_employee = (
        total_projects / total_employees
        if total_employees > 0 else 0
    )

    print("Total employees:", total_employees)
    print("Total projects completed:", total_projects)
    print("Total tasks completed:", total_tasks)
    print("Total hours worked:", total_hours)
    print("Average quality score:", round(avg_quality, 2))
    print("Average training hours:", round(avg_training, 2))
    print(
        "Tasks completed per working hour:",
        round(productivity_per_hour, 2)
    )
    print(
        "Projects per employee:",
        round(projects_per_employee, 2)
    )

    log_message("Productivity indicators calculated.")


def department_comparison(df):
    """Task 3: Compare departments."""
    print("\n========== DEPARTMENT COMPARISON ==========")

    comparison = df.groupby("department").agg(
        employee_count=("employee_id", "count"),
        average_projects=("projects_completed", "mean"),
        average_tasks=("tasks_completed", "mean"),
        average_hours=("hours_worked", "mean"),
        average_quality=("quality_score", "mean"),
        average_training=("training_hours", "mean")
    ).round(2)

    print(comparison)

    print("\nDepartment with highest average tasks:")
    print(comparison["average_tasks"].idxmax())

    print("\nDepartment with highest average quality:")
    print(comparison["average_quality"].idxmax())

    print("\nDepartment with highest average projects:")
    print(comparison["average_projects"].idxmax())

    log_message("Department comparison completed.")


def training_quality_profile(df):
    """Task 4: Training and quality profile."""
    print("\n========== TRAINING AND QUALITY PROFILE ==========")

    df = df.copy()

    df["training_group"] = pd.cut(
        df["training_hours"],
        bins=[-np.inf, 5, 15, np.inf],
        labels=["Below 5 hours", "5 to below 15 hours", "15 hours or more"],
        right=False
    )

    profile = df.groupby(
        "training_group", observed=False
    ).agg(
        employee_count=("employee_id", "count"),
        average_training=("training_hours", "mean"),
        average_quality=("quality_score", "mean"),
        average_tasks=("tasks_completed", "mean")
    ).round(2)

    print(profile)

    correlation = df[
        ["training_hours", "quality_score"]
    ].corr().iloc[0, 1]

    print("\nCorrelation between training hours and quality:")
    print(round(correlation, 3))

    if pd.notna(correlation):
        if correlation > 0:
            print("Positive relationship observed.")
        elif correlation < 0:
            print("Negative relationship observed.")
        else:
            print("No linear relationship observed.")
    else:
        print("Correlation could not be calculated.")

    log_message("Training and quality profile completed.")


def create_dashboard(df):
    """Task 5: Create bar, line and scatter charts."""
    print("\n========== DASHBOARD ==========")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # BAR CHART: Average tasks by department
    department_tasks = df.groupby(
        "department"
    )["tasks_completed"].mean()

    plt.figure(figsize=(9, 5))
    department_tasks.plot(kind="bar")
    plt.title("Average Tasks Completed by Department")
    plt.xlabel("Department")
    plt.ylabel("Average Tasks")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bar_chart.png"))
    plt.close()

    # LINE CHART: Monthly employee review count
    monthly_reviews = (
        df.dropna(subset=["review_date"])
        .set_index("review_date")
        .resample("ME")["employee_id"]
        .count()
    )

    plt.figure(figsize=(9, 5))
    monthly_reviews.plot(kind="line", marker="o")
    plt.title("Monthly Employee Review Count")
    plt.xlabel("Review Month")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "line_chart.png"))
    plt.close()

    # SCATTER CHART: Training hours vs quality score
    plt.figure(figsize=(9, 5))
    plt.scatter(
        df["training_hours"],
        df["quality_score"],
        alpha=0.6
    )
    plt.title("Training Hours vs Quality Score")
    plt.xlabel("Training Hours")
    plt.ylabel("Quality Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "scatter_chart.png"))
    plt.close()

    print("\nDashboard charts created in:", OUTPUT_DIR)
    print("1. bar_chart.png")
    print("2. line_chart.png")
    print("3. scatter_chart.png")

    log_message("Dashboard charts created.")


def main():
    """Main menu."""
    df = load_data()

    if df is None:
        return

    cleaned_df = clean_data(df)

    while True:
        print("\n====================================")
        print(" EMPLOYEE PRODUCTIVITY AND WORKFORCE")
        print("              ANALYTICS")
        print("====================================")
        print("1. Workforce Audit")
        print("2. Productivity Indicators")
        print("3. Department Comparison")
        print("4. Training and Quality Profile")
        print("5. Create Dashboard")
        print("6. Exit")

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == "1":
            workforce_audit(cleaned_df)

        elif choice == "2":
            productivity_indicators(cleaned_df)

        elif choice == "3":
            department_comparison(cleaned_df)

        elif choice == "4":
            training_quality_profile(cleaned_df)

        elif choice == "5":
            create_dashboard(cleaned_df)

        elif choice == "6":
            print("\nThank you for using the analytics program.")
            log_message("Program exited.")
            break

        else:
            print("Invalid choice. Please enter a number from 1 to 6.")


if __name__ == "__main__":
    main()

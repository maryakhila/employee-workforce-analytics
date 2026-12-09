
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime

# --------------------------------------------------
# EMPLOYEE PRODUCTIVITY AND WORKFORCE ANALYTICS
# --------------------------------------------------

CSV_FILE = "dataset.csv"
LOG_FILE = "audit_log.txt"
OUTPUT_DIR = "charts"
PDF_FILE = "report.pdf"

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


# --------------------------------------------------
# AUDIT LOG
# --------------------------------------------------

def log_message(message):
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - "
            f"{message}\n"
        )


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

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
        log_message(f"CSV loading error: {error}")
        return None


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_data(df):

    df = df.copy()
    original_count = len(df)

    log_message("Data cleaning started.")

    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    print("\nExact duplicate rows removed:", duplicate_count)
    log_message(f"Duplicate rows removed: {duplicate_count}")

    # Clean text columns
    for col in ["department", "role"]:
        df[col] = df[col].astype("string").str.strip()

    # Standardize departments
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

    df["department"] = (
        df["department"].str.lower()
        .map(department_mapping)
        .fillna(df["department"])
    )

    # Convert dates
    df["join_date"] = pd.to_datetime(
        df["join_date"], errors="coerce"
    )

    df["review_date"] = pd.to_datetime(
        df["review_date"], errors="coerce"
    )

    invalid_join_dates = int(df["join_date"].isna().sum())
    invalid_review_dates = int(df["review_date"].isna().sum())

    print("Invalid join dates:", invalid_join_dates)
    print("Invalid review dates:", invalid_review_dates)

    log_message(f"Invalid join dates: {invalid_join_dates}")
    log_message(f"Invalid review dates: {invalid_review_dates}")

    # Numeric columns
    numeric_columns = [
        "projects_completed",
        "tasks_completed",
        "hours_worked",
        "quality_score",
        "training_hours"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Count invalid values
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
    print("Invalid quality scores:", invalid_quality)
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

    # Invalid date order
    invalid_date_order = (
        df["join_date"].notna() &
        df["review_date"].notna() &
        (df["review_date"] < df["join_date"])
    )

    date_order_count = int(invalid_date_order.sum())

    print("Review dates before join dates:", date_order_count)
    log_message(f"Review dates before join dates: {date_order_count}")

    df = df.loc[~invalid_date_order].copy()

    # Fill numeric missing values using department median,
    # then overall median.
    for col in numeric_columns:

        department_medians = df.groupby(
            "department"
        )[col].transform("median")

        df[col] = df[col].fillna(department_medians)
        df[col] = df[col].fillna(df[col].median())

    # Missing category values
    df["department"] = df["department"].fillna("Unknown")
    df["role"] = df["role"].fillna("Unknown")

    print("\nRecords before cleaning:", original_count)
    print("Records after cleaning:", len(df))
    print("Records removed:", original_count - len(df))

    log_message(f"Records before cleaning: {original_count}")
    log_message(f"Records after cleaning: {len(df)}")
    log_message("Data cleaning completed.")

    return df


# --------------------------------------------------
# TASK 1: WORKFORCE AUDIT
# --------------------------------------------------

def workforce_audit(df):

    print("\n========== WORKFORCE AUDIT ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDepartment distribution:")
    print(df["department"].value_counts())

    print("\nRole distribution:")
    print(df["role"].value_counts())

    print("\nNumerical summary:")
    print(df.describe())

    log_message("Workforce audit completed.")


# --------------------------------------------------
# TASK 2: PRODUCTIVITY INDICATORS
# --------------------------------------------------

def productivity_indicators(df):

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
    print("Total projects:", total_projects)
    print("Total tasks:", total_tasks)
    print("Total working hours:", total_hours)
    print("Average quality:", round(avg_quality, 2))
    print("Average training:", round(avg_training, 2))
    print("Tasks per hour:", round(productivity_per_hour, 2))
    print("Projects per employee:", round(projects_per_employee, 2))

    log_message("Productivity indicators calculated.")


# --------------------------------------------------
# TASK 3: DEPARTMENT COMPARISON
# --------------------------------------------------

def department_comparison(df):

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

    print("\nHighest average tasks:")
    print(comparison["average_tasks"].idxmax())

    print("\nHighest average quality:")
    print(comparison["average_quality"].idxmax())

    print("\nHighest average projects:")
    print(comparison["average_projects"].idxmax())

    log_message("Department comparison completed.")


# --------------------------------------------------
# TASK 4: TRAINING AND QUALITY PROFILE
# --------------------------------------------------

def training_quality_profile(df):

    print("\n========== TRAINING AND QUALITY PROFILE ==========")

    df = df.copy()

    df["training_group"] = pd.cut(
        df["training_hours"],
        bins=[-np.inf, 5, 15, np.inf],
        labels=[
            "Below 5 hours",
            "5 to below 15 hours",
            "15 hours or more"
        ],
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

    print("\nTraining and quality correlation:")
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


# --------------------------------------------------
# TASK 5: CREATE DASHBOARD
# --------------------------------------------------

def create_dashboard(df):

    print("\n========== DASHBOARD ==========")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Bar chart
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

    # Line chart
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

    # Scatter chart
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

    log_message("Dashboard charts created.")


# --------------------------------------------------
# AUTOMATIC PDF REPORT GENERATION
# --------------------------------------------------

def create_pdf_report(df):

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Image,
        PageBreak,
        Preformatted
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CodeStyle",
        fontName="Courier",
        fontSize=5.5,
        leading=7
    ))

    doc = SimpleDocTemplate(
        PDF_FILE,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    story = []

    def add_heading(text):
        story.append(Paragraph(text, styles["Heading1"]))
        story.append(Spacer(1, 10))

    def add_text(text):
        story.append(Paragraph(str(text), styles["BodyText"]))
        story.append(Spacer(1, 8))

    # Title page
    story.append(Spacer(1, 70))

    story.append(Paragraph(
        "EMPLOYEE PRODUCTIVITY AND WORKFORCE ANALYTICS",
        styles["Title"]
    ))

    story.append(Spacer(1, 25))

    add_text("Python Programming Mini Project")
    add_text("Student Name: MARY AKHILA")
    add_text("Register Number: 325816-85438")
    add_text("College: RIGA NORDIC UNIVERSITY")
    add_text("Date: 09-12-2026")
     add_text("Linkedln url: ")

    story.append(PageBreak())

    # Introduction
    add_heading("1. Introduction")

    add_text(
        "This project uses Python to analyse employee productivity "
        "and workforce performance. It examines employee activities, "
        "projects, tasks, working hours, training and quality scores."
    )

    # Objectives
    add_heading("2. Objectives")

    add_text(
        "The main objectives are to clean employee data, calculate "
        "productivity indicators, compare departments, study training "
        "and quality relationships, and generate visual reports."
    )

    # Dataset
    add_heading("3. Dataset Description")

    add_text(f"Total cleaned records: {len(df)}")

    add_text(
        "Dataset columns: " +
        ", ".join(df.columns.astype(str))
    )

    add_text(
        "Departments: " +
        ", ".join(df["department"].dropna().astype(str).unique())
    )

    # Cleaning
    add_heading("4. Data Cleaning")

    add_text(
        "The program removes exact duplicate records, converts date "
        "columns, validates numeric values, identifies invalid dates "
        "and handles missing numeric values using department and "
        "overall median values."
    )

    # Productivity
    add_heading("5. Productivity Analysis")

    add_text(
        f"Total employees: {len(df)}"
    )

    add_text(
        f"Total projects: {df['projects_completed'].sum():,.0f}"
    )

    add_text(
        f"Total tasks: {df['tasks_completed'].sum():,.0f}"
    )

    add_text(
        f"Total working hours: {df['hours_worked'].sum():,.2f}"
    )

    add_text(
        f"Average quality score: {df['quality_score'].mean():.2f}"
    )

    add_text(
        f"Average training hours: {df['training_hours'].mean():.2f}"
    )

    # Department comparison
    add_heading("6. Department Comparison")

    comparison = df.groupby("department").agg(
        employees=("employee_id", "count"),
        average_tasks=("tasks_completed", "mean"),
        average_projects=("projects_completed", "mean"),
        average_quality=("quality_score", "mean")
    ).round(2)

    for department, row in comparison.iterrows():

        add_text(
            f"{department}: Employees = {row['employees']}, "
            f"Average tasks = {row['average_tasks']}, "
            f"Average projects = {row['average_projects']}, "
            f"Average quality = {row['average_quality']}"
        )

    # Training
    add_heading("7. Training and Quality Analysis")

    correlation = df[
        ["training_hours", "quality_score"]
    ].corr().iloc[0, 1]

    add_text(
        f"Correlation between training hours and quality: "
        f"{correlation:.3f}"
    )

    # Charts
    add_heading("8. Data Visualisation")

    chart_files = [
        ("charts/bar_chart.png", "Figure 1: Average Tasks by Department"),
        ("charts/line_chart.png", "Figure 2: Monthly Employee Review Count"),
        ("charts/scatter_chart.png", "Figure 3: Training Hours vs Quality Score")
    ]

    for chart_file, caption in chart_files:

        if os.path.exists(chart_file):

            story.append(Paragraph(caption, styles["Heading3"]))

            story.append(Image(
                chart_file,
                width=6.0 * inch,
                height=3.5 * inch,
                kind="proportional"
            ))

            story.append(Spacer(1, 15))

    # Audit log
    add_heading("9. Data Cleaning Audit Log")

    if os.path.exists(LOG_FILE):

        with open(LOG_FILE, "r", encoding="utf-8") as file:
            log_content = file.read()

        if log_content:
            story.append(Preformatted(
                log_content,
                styles["CodeStyle"]
            ))
        else:
            add_text("Audit log is empty.")

    else:
        add_text("Audit log file was not found.")

    # Findings
    add_heading("10. Findings")

    add_text(
        "The analysis provides an overview of employee productivity, "
        "department performance, training hours and quality scores. "
        "The charts help identify differences across departments and "
        "visualise the relationship between training and quality."
    )

    # Conclusion
    add_heading("11. Conclusion")

    add_text(
        "This project demonstrates how Python can be used for data "
        "cleaning, workforce analysis, productivity measurement and "
        "data visualisation. It combines data analysis with practical "
        "programming concepts."
    )

    # Future enhancements
    add_heading("12. Future Enhancements")

    add_text(
        "Future improvements may include interactive dashboards, "
        "larger datasets, automated reporting and additional "
        "employee performance indicators."
    )

    # Source code appendix
    add_heading("13. Appendix - Complete Python Source Code")

    try:

        with open(__file__, "r", encoding="utf-8") as source:
            code_lines = source.read().splitlines()

        for start in range(0, len(code_lines), 55):

            code_part = "\n".join(code_lines[start:start + 55])

            story.append(Preformatted(
                code_part,
                styles["CodeStyle"]
            ))

            story.append(Spacer(1, 12))

    except Exception as error:
        add_text(f"Could not include source code: {error}")

    doc.build(story)

    print("\nPDF report created successfully:", PDF_FILE)

    log_message("PDF report created successfully.")


# --------------------------------------------------
# MAIN MENU
# --------------------------------------------------

def main():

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

            print("\nGenerating final report...")

            # Ensure charts exist before PDF creation
            chart_files = [
                "bar_chart.png",
                "line_chart.png",
                "scatter_chart.png"
            ]

            if not all(
                os.path.exists(os.path.join(OUTPUT_DIR, chart))
                for chart in chart_files
            ):
                create_dashboard(cleaned_df)

            create_pdf_report(cleaned_df)

            log_message("Program exited.")

            print("\nThank you for using the program.")

            break

        else:

            print("Invalid choice. Enter a number from 1 to 6.")


# --------------------------------------------------
# RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()

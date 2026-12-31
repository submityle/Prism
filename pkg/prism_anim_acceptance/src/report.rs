//! The report table: rows, verdicts and the aligned rendering.
//!
//! The table is deliberately dumb — a row is four strings — so the numbers and
//! their verdicts stay visible in one place instead of being formatted inside
//! the measurement code.

use core::fmt;

/// The verdict a row carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Measured and inside the budget.
    Pass,
    /// Measured and outside the budget.
    Fail,
    /// Measured, but the design states no budget for it.
    Info,
}

impl Verdict {
    /// The word printed in the verdict column.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Info => "info",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// One line of the acceptance table.
#[derive(Clone, Debug)]
pub struct Row {
    /// Metric name, matching the design's gate vocabulary.
    pub metric: String,
    /// Measured value, already formatted.
    pub value: String,
    /// Budget the value is checked against.
    pub budget: String,
    /// Outcome of that check.
    pub verdict: Verdict,
}

impl Row {
    /// A row whose measurement is inside its budget.
    #[must_use]
    pub fn pass(
        metric: impl Into<String>,
        value: impl Into<String>,
        budget: impl Into<String>,
    ) -> Self {
        Self {
            metric: metric.into(),
            value: value.into(),
            budget: budget.into(),
            verdict: Verdict::Pass,
        }
    }

    /// A row whose measurement is outside its budget.
    #[must_use]
    pub fn fail(
        metric: impl Into<String>,
        value: impl Into<String>,
        budget: impl Into<String>,
    ) -> Self {
        Self {
            metric: metric.into(),
            value: value.into(),
            budget: budget.into(),
            verdict: Verdict::Fail,
        }
    }

    /// A row with no design budget.
    #[must_use]
    pub fn info(
        metric: impl Into<String>,
        value: impl Into<String>,
        budget: impl Into<String>,
    ) -> Self {
        Self {
            metric: metric.into(),
            value: value.into(),
            budget: budget.into(),
            verdict: Verdict::Info,
        }
    }
}

/// Counts of passes, failures and informational rows.
#[must_use]
pub fn tally(rows: &[Row]) -> (usize, usize, usize) {
    let mut pass = 0;
    let mut fail = 0;
    let mut info = 0;
    for row in rows {
        match row.verdict {
            Verdict::Pass => pass += 1,
            Verdict::Fail => fail += 1,
            Verdict::Info => info += 1,
        }
    }
    (pass, fail, info)
}

/// Renders the rows as one left-aligned table.
///
/// The columns size themselves to their widest cell, so a long value never
/// pushes the verdict out of view.
#[must_use]
pub fn render(rows: &[Row]) -> String {
    fn line(table: &mut String, widths: (usize, usize, usize), columns: [&str; 4]) {
        use core::fmt::Write as _;
        let _ = writeln!(
            table,
            "{:<metric$}  {:<value$}  {:<budget$}  {}",
            columns[0],
            columns[1],
            columns[2],
            columns[3],
            metric = widths.0,
            value = widths.1,
            budget = widths.2,
        );
    }

    let mut metric_width = "metric".len();
    let mut value_width = "value".len();
    let mut budget_width = "budget".len();
    for row in rows {
        metric_width = metric_width.max(row.metric.chars().count());
        value_width = value_width.max(row.value.chars().count());
        budget_width = budget_width.max(row.budget.chars().count());
    }
    let widths = (metric_width, value_width, budget_width);

    let mut table = String::new();
    line(&mut table, widths, ["metric", "value", "budget", "verdict"]);
    let rules = [
        "-".repeat(metric_width),
        "-".repeat(value_width),
        "-".repeat(budget_width),
        "-------".to_owned(),
    ];
    line(
        &mut table,
        widths,
        [&rules[0], &rules[1], &rules[2], &rules[3]],
    );
    for row in rows {
        line(
            &mut table,
            widths,
            [
                row.metric.as_str(),
                row.value.as_str(),
                row.budget.as_str(),
                row.verdict.label(),
            ],
        );
    }
    table
}

/// Formats a duration in seconds as the coarsest readable unit.
#[must_use]
pub fn duration(seconds: f64) -> String {
    if !seconds.is_finite() {
        return "n/a".to_owned();
    }
    let magnitude = seconds.abs();
    if magnitude >= 1.0 {
        format!("{seconds:.2} s")
    } else if magnitude >= 1.0e-3 {
        format!("{:.2} ms", seconds * 1.0e3)
    } else if magnitude >= 1.0e-6 {
        format!("{:.2} µs", seconds * 1.0e6)
    } else {
        format!("{:.1} ns", seconds * 1.0e9)
    }
}

/// Formats a duration in seconds as microseconds.
#[must_use]
pub fn us(seconds: f64) -> String {
    if seconds.is_finite() {
        format!("{:.2} µs", seconds * 1.0e6)
    } else {
        "n/a".to_owned()
    }
}

/// Formats a duration in seconds as nanoseconds.
#[must_use]
pub fn ns(seconds: f64) -> String {
    if seconds.is_finite() {
        format!("{:.1} ns", seconds * 1.0e9)
    } else {
        "n/a".to_owned()
    }
}

/// Formats a byte rate as mebibytes per second.
#[must_use]
pub fn mib_per_second(bytes_per_second: f64) -> String {
    if bytes_per_second.is_finite() {
        format!("{:.1} MiB/s", bytes_per_second / (1024.0 * 1024.0))
    } else {
        "n/a".to_owned()
    }
}

/// Formats a dimensionless ratio with one decimal and an `x` suffix.
#[must_use]
pub fn ratio(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.1}x")
    } else {
        "n/a".to_owned()
    }
}

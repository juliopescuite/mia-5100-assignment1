# %% [markdown]
# # MIA 5100 Machine Learning — Assignment 1
# ## Part 1: Data Wrangling & Feature Engineering (30 marks)
#
# **Business problem.** A medical centre is losing money even though its schedule is full.
# A likely cause is patients who book an appointment and then do not show up: the slot
# is reserved (staff, rooms, equipment) but nobody is billed for it.
# The end goal is to predict the **appointment status** (`No-show`) so the centre can
# over-book, send reminders or reallocate resources.
#
# This part turns the raw `MedicalCentre.csv` file into a clean, fully numeric table
# ready for the machine learning models built later in the assignment.
#
# Every code line has a comment saying what is being done and why. Each section
# ends with a **Note / Conclusion** block that interprets the result.

# %% [markdown]
# ### 0. Setup: imports, paths and data loading

# %%
# `os` handles folders and files (used for the Colab upload fallback)
import os
# `Path` builds file paths that work on Windows, macOS, Linux and Colab
from pathlib import Path

# `numpy` provides fast numeric arrays and maths helpers (abs, triu, ...)
import numpy as np
# `pandas` is the main tabular data library: DataFrames, CSV I/O, date handling
import pandas as pd
# `matplotlib.pyplot` is the base plotting library
import matplotlib.pyplot as plt
# `seaborn` sits on top of matplotlib and makes statistical plots (boxplot, heatmap) easy
import seaborn as sns
# `MinMaxScaler` rescales a numeric feature into the [0, 1] range (min-max normalisation)
from sklearn.preprocessing import MinMaxScaler
# `LabelEncoder` turns string categories into integer codes 0..k-1
from sklearn.preprocessing import LabelEncoder

# Show every column when printing a DataFrame, so no column is hidden behind "..."
pd.set_option("display.max_columns", None)
# Widen the console output so wide tables do not wrap onto several lines
pd.set_option("display.width", 200)
# Use a clean seaborn style for every plot in the project
sns.set_theme(style="whitegrid")

# Use the script's folder as the project root, or the current folder in a notebook (no __file__ there)
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
# The dataset lives in the `data` folder of the project
DATA_PATH = BASE_DIR / "data" / "MedicalCentre.csv"
# Results (clean dataset and figures) go to an `output` folder
OUTPUT_DIR = BASE_DIR / "output"
# Figures go to a sub-folder so they can be pasted into a report
FIG_DIR = OUTPUT_DIR / "figures"
# Create both output folders if they do not exist yet (no error if they already exist)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Try to import the Colab-only module: this tells us if the code is running in Google Colab
try:
    # This import only succeeds inside Google Colab
    from google.colab import files  # type: ignore
    # Remember that we are in Colab
    IN_COLAB = True
# Any other environment (PyCharm, VS Code, Jupyter, terminal) raises ImportError
except ImportError:
    # Remember that we are running locally
    IN_COLAB = False

# In Colab the `data` folder does not exist by default, so ask the user to upload the CSV
if IN_COLAB and not DATA_PATH.exists():
    # Tell the user what to pick in the upload dialog
    print("Please upload MedicalCentre.csv")
    # Open the browser upload dialog; the file is saved into the current folder
    uploaded = files.upload()
    # Create the `data` folder so the path matches the local project layout
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Move the uploaded file (whatever its name) into data/MedicalCentre.csv
    os.replace(next(iter(uploaded)), DATA_PATH)

# Read the CSV into a DataFrame (one row = one appointment)
df = pd.read_csv(DATA_PATH)
# Print the number of rows and columns to know the dataset size
print("Raw shape (rows, columns):", df.shape)
# Show the first five rows to see what the data looks like
print(df.head())


# %%
# Small helper: save each figure to output/figures and also display it
def save_and_show(fig, name):
    # Remove extra white space around the plot
    fig.tight_layout()
    # Save the figure as a PNG at a resolution that prints well
    fig.savefig(FIG_DIR / f"{name}.png", dpi=120)
    # Display the figure (inline in a notebook, in a window/SciView when run as a script)
    plt.show()


# %% [markdown]
# ### 1.1 Prepare the data: data types, missing values, duplicates, irrelevant attributes

# %%
# Print each column's data type to spot columns that need converting (dates are read as text)
print(df.dtypes)

# %%
# Count missing values (NaN) in every column
missing = df.isna().sum()
# Print only the columns that actually have missing values
print("Missing values per column:\n", missing[missing > 0])
# Show the rows with a missing value so we can decide how to handle them
print(df[df.isna().any(axis=1)])

# %%
# Only 3 out of ~110k rows are missing Age (< 0.003 %), so dropping them loses nothing meaningful
df = df.dropna(subset=["Age"])
# Age is a whole number of years; it was read as float only because of the NaNs, so convert it back to int
df["Age"] = df["Age"].astype(int)
# Confirm that no missing values are left anywhere in the table
print("Missing values after cleaning:", int(df.isna().sum().sum()))

# %%
# Count rows that are exact copies of another row (every column identical)
print("Exact duplicate rows:", df.duplicated().sum())
# AppointmentID is unique per row, so it hides duplicates; check again ignoring that column
dup_cols = [c for c in df.columns if c != "AppointmentID"]
# Count rows where the same patient booked at the same second for the same day with identical attributes
print("Duplicates ignoring AppointmentID:", df.duplicated(subset=dup_cols).sum())

# %%
# These rows are the same booking entered twice (same patient, same timestamp, same outcome): keep the first copy
df = df.drop_duplicates(subset=dup_cols, keep="first")
# Print the new size after removing duplicate bookings
print("Shape after removing duplicates:", df.shape)

# %%
# PatientID and AppointmentID are just record identifiers: they carry no information about attendance
df = df.drop(columns=["PatientID", "AppointmentID"])
# Print the remaining columns to confirm the identifiers are gone
print("Remaining columns:", list(df.columns))

# %%
# Convert the scheduling timestamp text (e.g. 2016-04-29T18:38:08Z) to a real datetime
df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"])
# Convert the appointment date text to a real datetime (its time part is always 00:00:00)
df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"])
# Look at the target variable's class balance: "Yes" means the patient did NOT show up
print(df["No-show"].value_counts(normalize=True).round(3))

# %% [markdown]
# **Note / Conclusion — 1.1**
# * Only `Age` had missing values (3 rows). They were **dropped** because 3 rows out of
#   110k cannot change any pattern, and imputing a guessed age adds noise.
# * There were no exact duplicate rows, but **618 rows** became duplicates once the
#   synthetic `AppointmentID` was ignored: same patient, same booking time to the second,
#   same appointment day and same outcome. They are double entries and were removed so
#   those bookings are not counted twice.
# * `PatientID` and `AppointmentID` are identifiers, not predictors, so they were dropped.
# * Both date columns were converted from text to `datetime` so date arithmetic works.
# * The target is **imbalanced**: about 80 % show up and 20 % do not. Keep this in mind for
#   the modelling part (accuracy alone will be misleading, so look at sensitivity/F1).

# %% [markdown]
# ### 1.2 Detect and visualise outliers (box plots)

# %%
# Select the numeric columns (Age, the 0/1 flags and Handicap) for the outlier check
num_cols = df.select_dtypes(include="number").columns.tolist()
# Create one small subplot per numeric column, side by side
fig, axes = plt.subplots(1, len(num_cols), figsize=(2.2 * len(num_cols), 4))
# Loop over every numeric column together with its subplot
for ax, col in zip(axes, num_cols):
    # Draw a box plot: the box is the IQR, whiskers reach 1.5*IQR, dots beyond them are outliers
    sns.boxplot(y=df[col], ax=ax, color="#4C78A8")
    # Put the column name above each box plot
    ax.set_title(col, fontsize=9)
    # Remove the repeated y-axis label to keep the figure tidy
    ax.set_ylabel("")
# Add a title for the whole figure
fig.suptitle("Box plots of numeric features (outlier detection)")
# Save and display the figure
save_and_show(fig, "01_boxplots_numeric")

# %%
# Box plots are the right tool here because they flag outliers with the IQR rule; zoom in on Age, the only continuous feature
fig, ax = plt.subplots(figsize=(8, 2.8))
# Horizontal box plot of Age so the extreme values on both sides are easy to read
sns.boxplot(x=df["Age"], ax=ax, color="#4C78A8")
# Label the plot
ax.set_title("Age — box plot (dots are outliers by the 1.5×IQR rule)")
# Save and display the figure
save_and_show(fig, "02_boxplot_age")

# %%
# First quartile (25th percentile) of Age
q1 = df["Age"].quantile(0.25)
# Third quartile (75th percentile) of Age
q3 = df["Age"].quantile(0.75)
# Interquartile range: the spread of the middle 50 % of patients
iqr = q3 - q1
# Lower fence: values below this are statistical outliers
lower = q1 - 1.5 * iqr
# Upper fence: values above this are statistical outliers
upper = q3 + 1.5 * iqr
# Print the fences so the plot can be read numerically
print(f"Age Q1={q1}, Q3={q3}, IQR={iqr}, lower fence={lower}, upper fence={upper}")
# Show the outlying Age values and how often each one occurs
print(df.loc[(df["Age"] < lower) | (df["Age"] > upper), "Age"].value_counts().sort_index())
# Print the smallest and largest ages to spot impossible values
print("Min age:", df["Age"].min(), "| Max age:", df["Age"].max())

# %% [markdown]
# **Note / Conclusion — 1.2**
# * The box plots of the binary flags (`Scholarship`, `Hypertension`, ...) mark every `1`
#   as an outlier only because most values are `0`. That is class imbalance, not bad data,
#   so nothing is removed there. `Handicap` (0–4) behaves the same way.
# * `Age` is the only continuous feature. Q1 = 18, Q3 = 55 and IQR = 37 put the upper fence
#   at 110.5 years, so only **4 patients aged 115** are flagged. They are rare but
#   **possible**, and the assignment's last age bin explicitly goes up to 115, so they are
#   **kept**.
# * The lower whisker reaches just **below 0** (min = −1). The IQR rule does not flag it
#   (the lower fence is −37.5), but an age cannot be negative. This is why statistical
#   outlier rules must be combined with domain checks. It is handled in the next step.

# %% [markdown]
# ### 1.3 Count and remove negative Age observations

# %%
# Build a True/False mask that is True where Age is negative
neg_age_mask = df["Age"] < 0
# Count the negative ages (True counts as 1 when summed)
print("Number of negative Age observations:", int(neg_age_mask.sum()))
# Print those rows so we can see which values were wrong
print(df.loc[neg_age_mask])

# %%
# Keep only the rows where Age is zero or positive (age 0 = newborn/infant, which is valid)
df = df.loc[~neg_age_mask].copy()
# Check that no negative ages remain
print("Negative ages remaining:", int((df["Age"] < 0).sum()), "| Shape:", df.shape)

# %% [markdown]
# **Note / Conclusion — 1.3**
# Exactly **1** observation had a negative age (`-1`), which must be a data-entry error.
# It was removed. `Age = 0` was kept because it is a valid value for babies under one year.

# %% [markdown]
# ### 1.4 Create `AgeGroup` (age bins)

# %%
# Bin edges: pd.cut uses right-closed intervals (a, b], so -1 is the start that makes the first bin 0..1
age_bins = [-1, 1, 5, 10, 15, 25, 30, 35, 40, 50, 115]
# Labels requested by the assignment: {'0-1':1, '2-5':2, ..., '51-115':10}
age_labels = {"0-1": 1, "2-5": 2, "6-10": 3, "11-15": 4, "16-25": 5,
              "26-30": 6, "31-35": 7, "36-40": 8, "41-50": 9, "51-115": 10}
# Put each age into its bin and store the integer code (1..10) in a new AgeGroup column
df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=list(age_labels.values())).astype(int)
# Check that no age fell outside the bins (the result would be NaN in that case)
print("Rows without an AgeGroup:", int(df["AgeGroup"].isna().sum()))
# Count patients per age group, using the readable range names as labels
print(df["AgeGroup"].value_counts().sort_index().rename(index={v: k for k, v in age_labels.items()}))

# %%
# Plot the number of patients per age group to see how the bins are filled
fig, ax = plt.subplots(figsize=(9, 3.5))
# Count plot = bar chart of how many rows fall in each AgeGroup code
sns.countplot(x=df["AgeGroup"], ax=ax, color="#4C78A8")
# Replace the codes 1..10 on the x-axis with the readable ranges
ax.set_xticks(range(len(age_labels)), list(age_labels.keys()))
# Label the axes and the chart
ax.set(title="Patients per AgeGroup", xlabel="Age range (years)", ylabel="Appointments")
# Save and display the figure
save_and_show(fig, "03_agegroup_counts")

# %% [markdown]
# **Note / Conclusion — 1.4**
# * `AgeGroup` turns the continuous age into 10 ordered categories (1 = youngest,
#   10 = oldest), using exactly the ranges given in the assignment.
# * Every row received a group (no NaN), which confirms the bins cover ages 0–115.
# * The bins are not equal in width, so the last group (51–115) is by far the largest.
#   This keeps the detail on children and young adults, where attendance behaviour
#   changes quickly with age.

# %% [markdown]
# ### 1.5 Rescale Age (min-max normalisation) and drop the original column

# %%
# Create the min-max scaler: x_scaled = (x - min) / (max - min), so values end up in [0, 1]
scaler = MinMaxScaler()
# Fit the scaler on Age (learn min and max) and transform it; sklearn needs a 2-D input, hence [["Age"]]
df["AgeScaled"] = scaler.fit_transform(df[["Age"]]).ravel()
# Print the min and max the scaler learned, to document the transformation
print("Scaler learned min =", scaler.data_min_[0], "and max =", scaler.data_max_[0])
# Compare a few original and scaled values to show what the scaler did
print(df[["Age", "AgeScaled"]].drop_duplicates().sort_values("Age").iloc[[0, 1, 30, 60, -1]])

# %%
# The original Age column is no longer needed: its information lives in AgeScaled (and AgeGroup)
df = df.drop(columns=["Age"])
# Check the range of the new column; it must be exactly 0 to 1
print(df["AgeScaled"].describe()[["min", "max", "mean"]])

# %% [markdown]
# **Note / Conclusion — 1.5**
# * **Min-max normalisation** was chosen rather than z-score standardisation because Age
#   has a natural, bounded range (0–115) and is not normally distributed. Min-max keeps the
#   shape of the distribution and puts Age on the same 0–1 scale as the binary flags.
# * Scaling matters for distance-based and gradient-based models (k-NN, SVM, logistic
#   regression). Tree models and Naive Bayes are mostly unaffected, but scaling does no harm.
# * Caveat for Part 2: strictly, the scaler should be fitted on the training split only, to
#   avoid information leaking from the test set. With a bounded feature like Age the leak is
#   negligible, but the clean way is to put the scaler inside the model pipeline.

# %% [markdown]
# ### 1.6 Derive `AwaitingTime` and make negative values positive

# %%
# Days between booking and appointment. Both dates are cut to midnight first: AppointmentDay has
# no time, so a same-day booking at 10:00 would otherwise give -10 h and count as -1 day
df["AwaitingTime"] = (df["AppointmentDay"].dt.normalize() - df["ScheduledDay"].dt.normalize()).dt.days
# Count the negative waits: an appointment dated before it was booked is impossible
print("Negative AwaitingTime values:", int((df["AwaitingTime"] < 0).sum()))
# Show those negative values
print(df.loc[df["AwaitingTime"] < 0, ["ScheduledDay", "AppointmentDay", "AwaitingTime"]])

# %%
# As the assignment asks, turn negative waits into positive ones with the absolute value
df["AwaitingTime"] = df["AwaitingTime"].abs()
# Confirm that no negative values are left
print("Negative values after abs():", int((df["AwaitingTime"] < 0).sum()))

# %% [markdown]
# **Note / Conclusion — 1.6**
# * `AwaitingTime` is the number of calendar days between booking and appointment.
# * Comparing **dates** rather than full timestamps matters: without `normalize()` about
#   38,000 same-day bookings would come out as "-1 day" only because the appointment time is
#   stored as 00:00. With the dates normalised, just **5** rows are truly negative (the
#   appointment date is before the booking date), which are data-entry errors.
# * As the assignment asks, those 5 values were made positive with `abs()`. The alternative
#   would be to drop the 5 rows. Either way they are too few to affect the model.

# %% [markdown]
# ### 1.7 Check unique AwaitingTime values and bin them into `AwaitingTimeGroup`

# %%
# List every distinct waiting time, sorted, to choose sensible bin edges
print("Unique AwaitingTime values:", np.sort(df["AwaitingTime"].unique()))
# Count the distinct values and print the range
print("Number of unique values:", df["AwaitingTime"].nunique(),
      "| min:", df["AwaitingTime"].min(), "| max:", df["AwaitingTime"].max())

# %%
# Right-closed bin edges: (-1,1] = 0-1 days, (1,7] = 2-7, (7,30] = 8-30, (30,90] = 31-90, (90,180] = 91-180
wait_bins = [-1, 1, 7, 30, 90, 180]
# Labels requested by the assignment
wait_labels = {"0-1 days": 1, "1-7 days": 2, "8-30 days": 3, "31-90 days": 4, "91-180 days": 5}
# Assign each waiting time to its group and store the integer code 1..5
df["AwaitingTimeGroup"] = pd.cut(df["AwaitingTime"], bins=wait_bins, labels=list(wait_labels.values())).astype(int)
# Count appointments per waiting-time group, with readable labels
print(df["AwaitingTimeGroup"].value_counts().sort_index().rename(index={v: k for k, v in wait_labels.items()}))

# %%
# The no-show rate per group shows whether waiting longer relates to missing the appointment
noshow_by_wait = (df.assign(NoShowFlag=df["No-show"].eq("Yes"))
                    # Group appointments by waiting-time bin
                    .groupby("AwaitingTimeGroup")["NoShowFlag"]
                    # Mean of a True/False column = share of no-shows
                    .mean())
# Print the no-show rate per group as a percentage
print((noshow_by_wait * 100).round(1).rename(index={v: k for k, v in wait_labels.items()}))
# Draw the no-show rate per waiting-time group as a bar chart
fig, ax = plt.subplots(figsize=(7, 3.5))
# One bar per waiting-time group, height = no-show percentage
ax.bar(list(wait_labels.keys()), noshow_by_wait.values * 100, color="#4C78A8")
# Label the axes and the chart
ax.set(title="No-show rate by AwaitingTimeGroup", xlabel="Waiting time", ylabel="No-show rate (%)")
# Save and display the figure
save_and_show(fig, "04_noshow_by_awaiting_group")

# %%
# The raw AwaitingTime is now replaced by its grouped version, as requested
df = df.drop(columns=["AwaitingTime"])
# Show the columns that are left
print(list(df.columns))

# %% [markdown]
# **Note / Conclusion — 1.7**
# * Waiting times go from 0 to 179 days, so the 5 requested bins cover every row.
# * The largest group is **0–1 days** (mostly same-day appointments).
# * The no-show rate rises sharply with waiting time: same-day or next-day appointments are
#   rarely missed (**6.6 %**), compared with 24.7 % for 2–7 days, 31.6 % for 8–30 days and
#   33.1 % for 31–90 days (the 217 waits over 90 days miss 25.8 % of the time). **AwaitingTimeGroup is likely to be one of the strongest predictors** of
#   appointment status, and points to an operational fix: shorten lead times or send
#   reminders for appointments booked far in advance.

# %% [markdown]
# ### 1.8 Separate the remaining date features into date components

# %%
# Year the appointment was booked (the data covers late 2015 to mid 2016)
df["ScheduledYear"] = df["ScheduledDay"].dt.year
# Month the appointment was booked (1-12)
df["ScheduledMonth"] = df["ScheduledDay"].dt.month
# Day of the month the appointment was booked (1-31)
df["ScheduledDayOfMonth"] = df["ScheduledDay"].dt.day
# Weekday the appointment was booked (0 = Monday ... 6 = Sunday)
df["ScheduledWeekday"] = df["ScheduledDay"].dt.weekday
# Hour of the day the booking was made (only ScheduledDay has a real time component)
df["ScheduledHour"] = df["ScheduledDay"].dt.hour
# Year of the appointment itself
df["AppointmentYear"] = df["AppointmentDay"].dt.year
# Month of the appointment
df["AppointmentMonth"] = df["AppointmentDay"].dt.month
# Day of the month of the appointment
df["AppointmentDayOfMonth"] = df["AppointmentDay"].dt.day
# Weekday of the appointment (0 = Monday ... 6 = Sunday); attendance may differ by weekday
df["AppointmentWeekday"] = df["AppointmentDay"].dt.weekday
# The original datetime columns are now fully described by their components, so drop them
df = df.drop(columns=["ScheduledDay", "AppointmentDay"])
# Preview the new date component columns
print(df.filter(like="Scheduled").join(df.filter(like="Appointment")).head())

# %% [markdown]
# **Note / Conclusion — 1.8**
# * Most ML algorithms cannot use a `datetime` directly, so each date was split into
#   year, month, day-of-month and weekday (plus booking hour for `ScheduledDay`, the only
#   column with a real time of day).
# * These components let a model learn patterns such as "Monday appointments are missed
#   more often" or "bookings made late in the day behave differently".
# * Some components barely vary (for example every appointment is in 2016). The variability
#   check in step 1.10 handles those.

# %% [markdown]
# ### 1.9 Encode string categorical values as integer codes

# %%
# List the columns that still hold text, since those must be encoded
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
# Print them: expected Gender, Neighbourhood and the target No-show
print("Categorical (string) columns:", cat_cols)

# %%
# The target gets an explicit, meaningful mapping: 1 = patient did NOT show up (the event to predict)
df["NoShow"] = df["No-show"].map({"No": 0, "Yes": 1})
# Drop the original text target; the hyphen in "No-show" is also awkward to use in code
df = df.drop(columns=["No-show"])
# Encode the remaining text features with LabelEncoder (alphabetical order -> 0, 1, 2, ...)
encoders = {}
# Loop over every categorical feature except the target, which was already mapped
for col in [c for c in cat_cols if c != "No-show"]:
    # A new encoder per column, so each column keeps its own mapping
    le = LabelEncoder()
    # Learn the categories and replace the text with integer codes
    df[col] = le.fit_transform(df[col])
    # Keep the fitted encoder so codes can be turned back into names later
    encoders[col] = le
    # Print the first few category-to-code pairs for documentation
    print(col, "->", {k: int(v) for k, v in list(zip(le.classes_, le.transform(le.classes_)))[:5]},
          f"... ({len(le.classes_)} categories)")

# %%
# Confirm that every column is now numeric (required by scikit-learn)
print(df.dtypes.value_counts())
# Show the target's class counts after encoding
print("NoShow counts:\n", df["NoShow"].value_counts())

# %% [markdown]
# **Note / Conclusion — 1.9**
# * `Gender` became F → 0 and M → 1. `Neighbourhood` (81 areas) became the codes 0–80.
#   Some neighbourhood names show `�` because accented letters were already lost in the
#   source CSV. Each name is still unique, so the codes are unaffected.
# * The target `No-show` was renamed to **`NoShow`** and mapped explicitly to
#   **1 = did not attend**, 0 = attended, so that "positive class" means the costly event.
# * Label encoding is fine for tree-based models and Naive Bayes. For linear models,
#   one-hot encoding would be better for `Neighbourhood`, because its codes have no
#   real order.
# * Every column in the table is now numeric.

# %% [markdown]
# ### 1.10 Variability comparison and correlation matrix: drop correlated features

# %%
# Variance of each feature: a feature with (near) zero variance has the same value everywhere and teaches the model nothing
variances = df.drop(columns=["NoShow"]).var().sort_values()
# Print variances from smallest to largest
print("Feature variances:\n", variances.round(4))
# Number of distinct values per feature, which explains the variances above
print("Distinct values per feature:\n", df.nunique().sort_values())

# %%
# Constant features: only one distinct value in the whole dataset
constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
# Print which features are constant
print("Zero-variance (constant) features dropped:", constant_cols)
# Drop them: they cannot help predict anything and would make correlation NaN
df = df.drop(columns=constant_cols)

# %%
# Pearson correlation between every pair of columns (target included, so we can also see each feature's link to NoShow)
corr = df.corr()
# Mask the upper triangle so each pair appears only once on the heatmap
mask = np.triu(np.ones_like(corr, dtype=bool))
# Large figure so the labels are readable
fig, ax = plt.subplots(figsize=(13, 10))
# Heatmap: red = positive, blue = negative correlation, number in each cell = r
sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0,
            annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.5, ax=ax)
# Title of the chart
ax.set_title("Correlation matrix of features (lower triangle)")
# Save and display the figure
save_and_show(fig, "05_correlation_matrix")

# %%
# Threshold above which two features are considered redundant (|r| >= 0.7 is a common "strong" cut-off)
CORR_THRESHOLD = 0.7
# Absolute correlation among the features only (exclude the target)
feat_corr = df.drop(columns=["NoShow"]).corr().abs()
# Correlation of every feature with the target, used to decide which one of a pair to keep
target_corr = df.corr()["NoShow"].drop("NoShow").abs()
# Keep only the upper triangle (k=1 also removes the diagonal of 1s) so each pair is checked once
upper_tri = feat_corr.where(np.triu(np.ones(feat_corr.shape, dtype=bool), k=1))
# Collect the highly correlated pairs as (feature A, feature B, |r|)
pairs = [(a, b, upper_tri.loc[a, b]) for a in upper_tri.index for b in upper_tri.columns
         if pd.notna(upper_tri.loc[a, b]) and upper_tri.loc[a, b] >= CORR_THRESHOLD]
# Print every highly correlated pair, strongest first
for a, b, r in sorted(pairs, key=lambda p: -p[2]):
    # Show the pair, their correlation and how strongly each relates to the target
    print(f"{a} <-> {b}: |r| = {r:.3f}  (|r| with NoShow: {a}={target_corr[a]:.3f}, {b}={target_corr[b]:.3f})")

# %%
# For each correlated pair, drop the feature that is LESS correlated with the target (keep the more informative one)
to_drop = set()
# Go through the pairs from strongest to weakest correlation
for a, b, r in sorted(pairs, key=lambda p: -p[2]):
    # If one of the two was already dropped for another pair, the redundancy is gone, so skip
    if a in to_drop or b in to_drop:
        continue
    # Drop whichever of the two has the weaker relationship with NoShow
    to_drop.add(a if target_corr[a] < target_corr[b] else b)
# Print the features that will be removed
print("Correlated features dropped:", sorted(to_drop))
# Remove them from the dataset
df = df.drop(columns=sorted(to_drop))

# %%
# Recompute the correlation of the remaining features with the target, strongest first
print("Correlation of remaining features with NoShow:\n",
      df.corr()["NoShow"].drop("NoShow").sort_values(key=abs, ascending=False).round(3))

# %% [markdown]
# **Note / Conclusion — 1.10**
# * **Variability:** `AppointmentYear` is constant (every appointment is in 2016), so its
#   variance is 0 and it was dropped. `ScheduledYear` has very low variance (only a few dozen
#   bookings were made in 2015) but it is not constant, so it went through the correlation check.
# * **Correlation:** pairs with |r| ≥ 0.7 hold almost the same information. Keeping both adds
#   redundancy and breaks Naive Bayes' assumption that features are independent. From each
#   pair, the feature with the **weaker** link to `NoShow` was dropped.
#   * Only one pair crosses the threshold: `AgeGroup` vs `AgeScaled` (r = 0.947), which is the
#     same information at two resolutions. `AgeScaled` relates slightly more to the target
#     (|r| 0.061 vs 0.051), so **`AgeGroup` was dropped** and `AgeScaled` kept.
#   * The other date components (e.g. `ScheduledMonth` vs `AppointmentMonth`) are related
#     but stay below 0.7, so they were kept.
# * The strongest remaining predictors of no-show are `AwaitingTimeGroup` (+0.26),
#   `ScheduledMonth` (−0.16; bookings made earlier in the year are for longer waits) and
#   `SMS_received` (+0.13). `SMS_received` is positive because reminders go to appointments
#   booked far in advance, which are missed more often, not because SMS causes no-shows.
#   Older patients (`AgeScaled`, −0.06) and patients with `Hypertension` attend slightly
#   more often.
# * All the correlations with the target are weak (|r| < 0.3). No single feature predicts
#   attendance alone, so the model in Part 2 has to combine them.

# %% [markdown]
# ### 1.11 Final dataset and export

# %%
# Put the target as the last column for readability
df = df[[c for c in df.columns if c != "NoShow"] + ["NoShow"]]
# Reset the row index after all the row removals so it runs 0..n-1 again
df = df.reset_index(drop=True)
# Print the final size
print("Final shape:", df.shape)
# Print the final list of model-ready columns
print("Final columns:", list(df.columns))
# Show summary statistics of the cleaned data
print(df.describe().T.round(3))

# %%
# Save the clean dataset so Part 2 (Naive Bayes) and Part 3 (ensemble models) can load it directly
clean_path = OUTPUT_DIR / "medicalcentre_clean.csv"
# Write the CSV without the index column
df.to_csv(clean_path, index=False)
# Confirm where the file was written
print("Clean dataset saved to:", clean_path)

# %% [markdown]
# **Final summary — Part 1**
#
# | Step | Action | Rows affected |
# |---|---|---|
# | Missing values | Dropped rows with missing `Age` | 3 |
# | Duplicates | Dropped duplicate bookings (identical apart from `AppointmentID`) | 618 |
# | Irrelevant attributes | Dropped `PatientID`, `AppointmentID` | — |
# | Outliers | Box plots; very old ages kept (plausible), negative age flagged | — |
# | Negative Age | Counted and removed | 1 |
# | AgeGroup | 10 bins (0-1 … 51-115) | — |
# | Rescaling | Min-max `Age` → `AgeScaled`, dropped `Age` | — |
# | AwaitingTime | Date difference, `abs()` on 5 negative values, 5 bins → `AwaitingTimeGroup` | — |
# | Dates | Split into year / month / day / weekday / hour | — |
# | Encoding | `Gender`, `Neighbourhood` label-encoded; `No-show` → `NoShow` (1 = missed) | — |
# | Variability / correlation | Dropped constant `AppointmentYear`; dropped `AgeGroup` (r = 0.947 with `AgeScaled`) | — |
#
# The result is a fully numeric, de-duplicated dataset with no missing values, ready for
# Part 2 (Naive Bayes) and Part 3 (ensemble comparison). Given the roughly 80/20 class split,
# the later models should be judged on sensitivity, specificity, F1 and AUC, not accuracy alone.

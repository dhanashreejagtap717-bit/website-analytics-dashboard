from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression
import matplotlib.style as style

style.use("seaborn-v0_8")

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "uploads"
USER_FILE = "users.csv"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static/graphs", exist_ok=True)

REQUIRED_COLUMNS = [
    "date",
    "users",
    "session_duration",
    "bounce_rate",
    "traffic_source",
    "device_type"
]

# ================= CREATE USER FILE =================
if not os.path.exists(USER_FILE):
    pd.DataFrame(columns=["username", "password"]).to_csv(USER_FILE, index=False)

# ================= SIGNUP =================
@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = None
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()

        users = pd.read_csv(USER_FILE)

        if username in users["username"].astype(str).str.strip().values:
            error = "Username already exists!"
        else:
            users.loc[len(users)] = [username, password]
            users.to_csv(USER_FILE, index=False)
            return redirect(url_for("login"))

    return render_template("signup.html", error=error)

# ================= LOGIN =================
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()

        df = pd.read_csv(USER_FILE)
        df["username"] = df["username"].astype(str).str.strip()
        df["password"] = df["password"].astype(str).str.strip()

        user = df[(df["username"] == username) & (df["password"] == password)]

        if not user.empty:
            session["user"] = username
            return redirect(url_for("index"))
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error)

# ================= LOGOUT =================
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ================= DASHBOARD =================
@app.route("/", methods=["GET", "POST"])
def index():
    if "user" not in session:
        return redirect(url_for("login"))

    data = error = warning = preview = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            error = "No file uploaded"
            return render_template("index.html", error=error)

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        df = pd.read_csv(filepath)

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            error = f"Missing columns: {', '.join(missing)}"
            return render_template("index.html", error=error)

        # ================= DATA CLEAN =================
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
        df.dropna(subset=["date"], inplace=True)
        df.sort_values("date", inplace=True)

        preview = df.head(5).to_html(classes="table", index=False)

        # ================= METRICS =================
        total = int(df["users"].sum())
        avg_time = round(df["session_duration"].mean(), 2)
        bounce = round(df["bounce_rate"].mean(), 2)
        avg_users = round(df["users"].mean(), 2)

        peak = df.loc[df["users"].idxmax()]
        peak_day = peak["date"].strftime("%d-%m-%Y")
        peak_users = int(peak["users"])

        if bounce > 60:
            warning = "⚠️ High bounce rate detected!"

        traffic = df.groupby("traffic_source")["users"].sum()

        # ================= TOP TRAFFIC SOURCE =================
        top_source = traffic.idxmax()
        top_source_users = int(traffic.max())

        # ================= DAILY VISITS =================
        plt.figure(figsize=(8, 4))
        plt.plot(df["date"], df["users"], marker="o")
        plt.title("Daily Visitors")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("static/graphs/daily_visits.png", dpi=120)
        plt.close()

        # ================= TRAFFIC SOURCE =================
        plt.figure(figsize=(6, 4))
        traffic.plot(kind="bar", color="#667eea")
        plt.title("Traffic Source")
        plt.tight_layout()
        plt.savefig("static/graphs/traffic.png", dpi=120)
        plt.close()

        # ================= DEVICE TYPE =================
        plt.figure(figsize=(6, 4))
        df["device_type"].value_counts().plot(
            kind="pie",
            autopct="%1.1f%%",
            startangle=90
        )
        plt.title("Device Usage")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig("static/graphs/device.png", dpi=120)
        plt.close()

        # ================= FUTURE TRAFFIC PREDICTION =================
        df["date_ordinal"] = df["date"].map(pd.Timestamp.toordinal)

        X = df[["date_ordinal"]]
        y = df["users"]

        model = LinearRegression()
        model.fit(X, y)

        last_date = df["date"].max()
        future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, 8)]
        future_ordinals = [[d.toordinal()] for d in future_dates]

        future_users = model.predict(future_ordinals)
        future_users = [int(u) if u > 0 else 0 for u in future_users]

        prediction = list(zip(
            [d.strftime("%d-%m-%Y") for d in future_dates],
            future_users
        ))

        plt.figure(figsize=(10, 4))
        plt.plot(df["date"], df["users"], label="Actual", marker="o")
        plt.plot(
            future_dates,
            future_users,
            label="Predicted",
            linestyle="dashed",
            marker="o"
        )
        plt.title("Future Traffic Prediction")
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("static/graphs/future_prediction.png", dpi=120)
        plt.close()

        data = {
            "total_visitors": total,
            "avg_time": avg_time,
            "bounce_rate": bounce,
            "avg_users_per_day": avg_users,
            "peak_day": peak_day,
            "peak_users": peak_users,
            "top_source": top_source,
            "top_source_users": top_source_users,
            "prediction": prediction
        }

    return render_template(
        "index.html",
        data=data,
        error=error,
        warning=warning,
        preview=preview
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)


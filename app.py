import streamlit as st
import simpy
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Queue Simulator", page_icon="🧑‍💼", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }

      /* Light mode: abu (bukan putih) */
      .small { color: #4b5563; font-size: 0.9rem; }
      .card {
        padding: 1rem;
        border-radius: 16px;
        border: 1px solid #cbd5e1;
        background: #e2e8f0;
        color: #0f172a;
      }
      .pill {
        display:inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        background:#cbd5e1;
        margin-right:0.4rem;
        font-weight: 700;
        color:#0f172a;
      }

      /* Dark mode: card gelap */
      @media (prefers-color-scheme: dark) {
        .small { color: #9ca3af; }
        .card {
          border: 1px solid #334155;
          background: #0b1220;
          color: #e5e7eb;
        }
        .pill {
          background:#1f2937;
          color:#e5e7eb;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Simulasi Antrean Layanan (SimPy)")
st.markdown(
    "<div class='small'>Upload dataset -> mapping kolom -> parameter -> jalankan simulasi -> hasil & penjelasan.</div>",
    unsafe_allow_html=True,
)

def pick_by_name(cols, keywords):
    cols_l = [c.lower() for c in cols]
    for kw in keywords:
        for i, c in enumerate(cols_l):
            if kw in c:
                return cols[i]
    return None

def auto_map_columns(df_data: pd.DataFrame):
    cols = list(df_data.columns)

    col_wait = pick_by_name(cols, ["waiting_time", "waiting time", "waiting", "wait"])
    col_service = pick_by_name(cols, ["service_time", "service time", "service", "serve"])

    num_cols = df_data.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        return col_wait, col_service, num_cols

    temp = df_data[num_cols].apply(pd.to_numeric, errors="coerce")
    means = temp.mean(numeric_only=True).sort_values(ascending=False)

    if col_wait is None:
        col_wait = means.index[0]
    if col_service is None:
        for c in means.index:
            if c != col_wait:
                col_service = c
                break

    return col_wait, col_service, num_cols

def clean_standard_df(df_data: pd.DataFrame, wait_col: str, service_col: str):
    df = df_data.rename(columns={wait_col: "waiting_time", service_col: "service_time"}).copy()
    df["waiting_time"] = pd.to_numeric(df["waiting_time"], errors="coerce")
    df["service_time"] = pd.to_numeric(df["service_time"], errors="coerce")
    df = df.dropna(subset=["waiting_time", "service_time"])
    df = df[(df["waiting_time"] >= 0) & (df["service_time"] > 0)]
    return df

def run_simulation(sim_time: int, num_servers: int, min_interarrival: int, max_interarrival: int,
                   min_service: int, max_service: int, seed: int = 42) -> pd.DataFrame:
    records = []

    def customer_process(env, name, server):
        arrival = env.now
        with server.request() as req:
            yield req
            start = env.now
            waiting_time = start - arrival

            service_duration = random.randint(min_service, max_service)
            yield env.timeout(service_duration)

            finish = env.now
            system_time = finish - arrival

            records.append({
                "customer_id": name,
                "arrival_time": arrival,
                "start_service": start,
                "finish_time": finish,
                "waiting_time": waiting_time,
                "system_time": system_time,
                "service_duration": service_duration
            })

    def arrival_generator(env, server):
        i = 0
        while True:
            i += 1
            env.process(customer_process(env, f"Customer {i}", server))
            inter_arrival = random.randint(min_interarrival, max_interarrival)
            yield env.timeout(inter_arrival)

    random.seed(seed)
    env = simpy.Environment()
    server = simpy.Resource(env, capacity=num_servers)
    env.process(arrival_generator(env, server))
    env.run(until=sim_time)

    return pd.DataFrame(records)

def calc_metrics(df_sim: pd.DataFrame):
    if df_sim.empty:
        return {"throughput": 0, "avg_wait": np.nan, "p95_wait": np.nan, "max_wait": np.nan, "avg_system": np.nan}
    return {
        "throughput": int(len(df_sim)),
        "avg_wait": float(df_sim["waiting_time"].mean()),
        "p95_wait": float(df_sim["waiting_time"].quantile(0.95)),
        "max_wait": float(df_sim["waiting_time"].max()),
        "avg_system": float(df_sim["system_time"].mean()),
    }

def interpret_results(mA, mB=None):
    lines = []
    if mB is None:
        lines.append(f"- Throughput: {mA['throughput']} customer selesai selama simulasi.")
        lines.append(f"- Rata-rata waktu tunggu: {mA['avg_wait']:.2f} (p95: {mA['p95_wait']:.2f}, max: {mA['max_wait']:.2f}).")
        lines.append(f"- Rata-rata waktu di sistem: {mA['avg_system']:.2f}.")
        if np.isfinite(mA["avg_wait"]) and np.isfinite(mA["avg_system"]) and mA["avg_system"] > 0:
            if mA["avg_wait"] > 0.5 * mA["avg_system"]:
                lines.append("Interpretasi: waktu tunggu dominan -> bottleneck di server/counter.")
            elif mA["avg_wait"] > 0:
                lines.append("Interpretasi: ada antrean, tapi tidak ekstrem; tambah server jika SLA ketat.")
            else:
                lines.append("Interpretasi: antrean nyaris tidak ada; kapasitas cukup longgar.")
        return "\n".join(lines)

    dw = mA["avg_wait"] - mB["avg_wait"]
    dt = mB["throughput"] - mA["throughput"]
    red_wait_pct = (dw / mA["avg_wait"] * 100) if (np.isfinite(mA["avg_wait"]) and mA["avg_wait"] > 0) else np.nan

    lines.append(f"- Throughput: A={mA['throughput']} vs B={mB['throughput']} (delta {dt:+d}).")
    lines.append(f"- Rata-rata waktu tunggu: A={mA['avg_wait']:.2f} vs B={mB['avg_wait']:.2f} (delta {dw:+.2f}).")
    if np.isfinite(red_wait_pct):
        lines.append(f"  - Penurunan rata-rata tunggu sekitar {red_wait_pct:.1f}% setelah tambah server.")
    lines.append(f"- P95 waktu tunggu: A={mA['p95_wait']:.2f} vs B={mB['p95_wait']:.2f}.")
    lines.append(f"- Rata-rata waktu di sistem: A={mA['avg_system']:.2f} vs B={mB['avg_system']:.2f}.")

    return "\n".join(lines)

def plot_waiting(df_sim, title):
    fig = plt.figure(figsize=(10, 4))
    plt.plot(df_sim.index + 1, df_sim["waiting_time"], marker="o", markersize=3, linewidth=1)
    plt.title(title)
    plt.xlabel("Urutan Customer")
    plt.ylabel("Waiting time")
    plt.grid(True)
    st.pyplot(fig)
    plt.close(fig)

def plot_system_hist(df_sim, title):
    fig = plt.figure(figsize=(10, 4))
    plt.hist(df_sim["system_time"], bins=10, edgecolor="black")
    plt.title(title)
    plt.xlabel("System time")
    plt.ylabel("Frekuensi")
    plt.grid(axis="y")
    st.pyplot(fig)
    plt.close(fig)

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload queue_data.csv", type=["csv"])

    st.divider()
    st.header("Simulasi")
    seed = st.number_input("RANDOM_SEED", min_value=0, max_value=10_000_000, value=42, step=1)
    sim_time = st.slider("SIM_TIME", min_value=60, max_value=2000, value=300, step=10)
    compare_ab = st.checkbox("Bandingkan A (1 server) vs B (2 server)", value=True)

    st.divider()
    st.header("Parameter dari data")
    q_low = st.slider("Quantile bawah (MIN_SERVICE)", 0.0, 0.49, 0.05, 0.01)
    q_high = st.slider("Quantile atas (MAX_SERVICE)", 0.51, 1.0, 0.95, 0.01)
    interarrival_factor = st.slider("Interarrival factor (x mean service)", 0.3, 1.5, 0.7, 0.05)

if uploaded is not None:
    df_data = pd.read_csv(uploaded)
else:
    try:
        df_data = pd.read_csv("queue_data.csv")
    except Exception:
        st.error("Tidak bisa membaca queue_data.csv. Upload file CSV via sidebar.")
        st.stop()

top_left, top_right = st.columns([2, 1])

with top_left:
    st.subheader("Preview Dataset")
    st.write("Shape:", df_data.shape)
    st.dataframe(df_data.head(20), use_container_width=True)

with top_right:
    st.subheader("Kolom")
    st.write(list(df_data.columns))

st.subheader("1) Mapping Kolom")
auto_wait, auto_service, num_cols = auto_map_columns(df_data)
if len(num_cols) < 2:
    st.error("Dataset perlu minimal 2 kolom numerik untuk waiting_time & service_time.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    wait_col = st.selectbox(
        "Kolom untuk waiting_time",
        options=num_cols,
        index=num_cols.index(auto_wait) if auto_wait in num_cols else 0
    )
with c2:
    service_col = st.selectbox(
        "Kolom untuk service_time",
        options=num_cols,
        index=num_cols.index(auto_service) if auto_service in num_cols else (1 if len(num_cols) > 1 else 0)
    )

df_std = clean_standard_df(df_data, wait_col, service_col)

st.markdown(
    f"""
    <div class='card'>
      <div style="margin-bottom:0.35rem;">
        <span class='pill'>waiting_time</span> <b>{wait_col}</b>
      </div>
      <div style="margin-bottom:0.35rem;">
        <span class='pill'>service_time</span> <b>{service_col}</b>
      </div>
      <div class='small'><b>After cleaning:</b> {df_std.shape[0]} rows</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.dataframe(df_std[["waiting_time", "service_time"]].head(12), use_container_width=True)

st.subheader("2) Parameter Simulasi (diturunkan dari dataset)")
min_service = max(1, int(round(df_std["service_time"].quantile(q_low))))
max_service = max(min_service + 1, int(round(df_std["service_time"].quantile(q_high))))

mean_service = float(df_std["service_time"].mean())
mean_interarrival = max(1.0, interarrival_factor * mean_service)
min_interarrival = max(1, int(round(0.5 * mean_interarrival)))
max_interarrival = max(min_interarrival + 1, int(round(1.5 * mean_interarrival)))

m1, m2, m3, m4 = st.columns(4)
m1.metric("MIN_SERVICE", min_service)
m2.metric("MAX_SERVICE", max_service)
m3.metric("MIN_INTERARRIVAL", min_interarrival)
m4.metric("MAX_INTERARRIVAL", max_interarrival)

st.subheader("3) Jalankan Simulasi")
run_btn = st.button("Jalankan", type="primary")

if run_btn:
    st.subheader("4) Hasil dan Penjelasan")

    if compare_ab:
        df_A = run_simulation(sim_time, 1, min_interarrival, max_interarrival, min_service, max_service, seed=seed)
        df_B = run_simulation(sim_time, 2, min_interarrival, max_interarrival, min_service, max_service, seed=seed)

        mA = calc_metrics(df_A)
        mB = calc_metrics(df_B)

        met_df = pd.DataFrame([
            {"Scenario": "A", "NUM_SERVERS": 1, **mA},
            {"Scenario": "B", "NUM_SERVERS": 2, **mB},
        ])

        st.write("Ringkasan metrik:")
        st.dataframe(met_df, use_container_width=True)

        st.info(interpret_results(mA, mB))

        left, right = st.columns(2)
        with left:
            st.markdown("### Scenario A (1 server)")
            plot_waiting(df_A, "Waiting time per customer - Scenario A")
            plot_system_hist(df_A, "System time distribution - Scenario A")
            with st.expander("Event log (20 baris)"):
                st.dataframe(df_A.head(20), use_container_width=True)

        with right:
            st.markdown("### Scenario B (2 server)")
            plot_waiting(df_B, "Waiting time per customer - Scenario B")
            plot_system_hist(df_B, "System time distribution - Scenario B")
            with st.expander("Event log (20 baris)"):
                st.dataframe(df_B.head(20), use_container_width=True)

    else:
        num_servers = st.slider("NUM_SERVERS", 1, 5, 1, 1)
        df_sim = run_simulation(sim_time, num_servers, min_interarrival, max_interarrival, min_service, max_service, seed=seed)
        met = calc_metrics(df_sim)

        st.write("Ringkasan metrik:")
        st.write(met)

        st.info(interpret_results(met))

        plot_waiting(df_sim, f"Waiting time per customer - NUM_SERVERS={num_servers}")
        plot_system_hist(df_sim, f"System time distribution - NUM_SERVERS={num_servers}")
        with st.expander("Event log (30 baris)"):
            st.dataframe(df_sim.head(30), use_container_width=True)

st.divider()
st.caption("Catatan: Jika satuan waktu pada dataset bukan menit, interpretasikan hasil sesuai satuan dataset.")

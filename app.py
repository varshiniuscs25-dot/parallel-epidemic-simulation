
import streamlit as st
import pandas as pd
import os
import shutil
import subprocess
import platform
import matplotlib.pyplot as plt

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Parallel Epidemic Propagation Simulation",
    page_icon="🦠",
    layout="wide"
)

st.title("Parallel Epidemic Propagation Simulation")
st.subheader("Using OpenMP CPU and CUDA GPU")

st.write(
    "Interactive HPC simulation for studying epidemic propagation "
    "and comparing CPU and GPU parallel processing."
)

# ==================================================
# SIMULATION CONFIGURATION
# ==================================================

POPULATION = 10000
SIMULATION_DAYS = 30
CPU_THREADS = 4

OPENMP_FILE = "epidemic_results_openmp.csv"
CUDA_FILE = "cuda_results_10000 (1).csv"

EXECUTION_TIMES = {
    "OpenMP CPU": 0.011708,
    "CUDA GPU": 0.003210
}

GPU_LOOP_TIME = 0.001865

REQUIRED_COLUMNS = [
    "Day", "Susceptible", "Infected", "Recovered"
]

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.header("Simulation Configuration")

population = st.sidebar.selectbox(
    "Select Population Size",
    [10000]
)

threads = st.sidebar.selectbox(
    "Select CPU Threads",
    [4]
)

execution_mode = st.sidebar.selectbox(
    "Select Execution Mode",
    ["OpenMP CPU", "CUDA GPU", "Both"]
)

st.sidebar.info(
    "Recorded simulation results are available for "
    "a population of 10,000 and 4 CPU threads."
)

st.sidebar.header("Dashboard Navigation")

section = st.sidebar.radio(
    "Select Section",
    [
        "Simulation Overview",
        "Run Simulation",
        "Epidemic Visualization",
        "Performance Analysis",
        "Resource Monitoring"
    ]
)

# ==================================================
# SESSION STORAGE
# ==================================================

if "simulation_results" not in st.session_state:
    st.session_state.simulation_results = {}

if "execution_times" not in st.session_state:
    st.session_state.execution_times = {}

# ==================================================
# LOAD RESULT FILES
# ==================================================

def load_results(filename, label):

    if not os.path.exists(filename):
        st.error(f"{label} result file not found: {filename}")
        return None

    try:
        df = pd.read_csv(filename)

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            st.error(f"Missing columns in {filename}: {missing}")
            return None

        if df.empty:
            st.error(f"{filename} is empty.")
            return None

        for col in REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[REQUIRED_COLUMNS].isnull().any().any():
            st.error(f"Invalid numeric values in {filename}.")
            return None

        return df.sort_values("Day").reset_index(drop=True)

    except Exception as error:
        st.error(f"Unable to load {label}: {error}")
        return None


def load_simulations():

    results = {}
    timings = {}

    if execution_mode in ["OpenMP CPU", "Both"]:

        df = load_results(OPENMP_FILE, "OpenMP CPU")

        if df is not None:
            results["OpenMP CPU"] = df
            timings["OpenMP CPU"] = EXECUTION_TIMES["OpenMP CPU"]

    if execution_mode in ["CUDA GPU", "Both"]:

        df = load_results(CUDA_FILE, "CUDA GPU")

        if df is not None:
            results["CUDA GPU"] = df
            timings["CUDA GPU"] = EXECUTION_TIMES["CUDA GPU"]

    st.session_state.simulation_results = results
    st.session_state.execution_times = timings

    return results


# ==================================================
# EXECUTION SUMMARY
# ==================================================

def display_execution_summary(name, df):

    final = df.iloc[-1]

    st.subheader(f"{name} Execution Summary")

    if name == "OpenMP CPU":

        st.success("OpenMP compilation successful!")
        st.success("OpenMP CPU execution completed successfully!")

        st.write("**Compilation:** g++ -O2 -fopenmp")
        st.write("**Parallel Processing:** OpenMP CPU Threads")

    else:

        st.success("CUDA compilation successful!")
        st.success("CUDA GPU execution completed successfully!")

        st.write("**GPU Device:** NVIDIA Tesla T4")
        st.write("**CUDA Compiler:** NVIDIA nvcc 13.0")
        st.write("**Threads per Block:** 256")
        st.write("**Blocks per Grid:** 40")

        st.metric(
            "GPU Simulation Loop Time",
            f"{GPU_LOOP_TIME:.6f} seconds"
        )

    st.write("### Simulation Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Population", f"{population:,}")
    c2.metric("Simulation Days", int(final["Day"]))
    c3.metric(
        "CPU Threads",
        str(CPU_THREADS) if name == "OpenMP CPU" else "GPU Threads"
    )

    st.write("### Final SIR Statistics")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Final Susceptible",
        f"{int(final['Susceptible']):,}"
    )

    c2.metric(
        "Final Infected",
        f"{int(final['Infected']):,}"
    )

    c3.metric(
        "Final Recovered",
        f"{int(final['Recovered']):,}"
    )

    elapsed = EXECUTION_TIMES[name]

    st.metric(
        "Total Execution Time",
        f"{elapsed:.6f} seconds"
    )

    st.success(
        f"{name} results loaded successfully!"
    )

    with st.expander("View Complete Execution Results"):

        st.dataframe(df, use_container_width=True)

        st.write("Final Day Output:")

        st.json({
            "Population": population,
            "Simulation Days": int(final["Day"]),
            "Final Susceptible": int(final["Susceptible"]),
            "Final Infected": int(final["Infected"]),
            "Final Recovered": int(final["Recovered"]),
            "Execution Time (seconds)": elapsed
        })


# ==================================================
# SECTION 1: SIMULATION OVERVIEW
# ==================================================

if section == "Simulation Overview":

    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Population", f"{population:,}")
    c2.metric("Simulation Days", SIMULATION_DAYS)
    c3.metric("CPU Threads", threads)

    st.subheader("Simulation Methodology")

    st.write(
        "The project implements epidemic propagation using "
        "the SIR model: Susceptible, Infected and Recovered."
    )

    st.write(
        "OpenMP distributes processing across multiple CPU threads, "
        "while CUDA performs parallel processing using NVIDIA GPU threads."
    )

    st.subheader("Available Implementations")

    st.write("- OpenMP CPU Parallel Simulation")
    st.write("- CUDA GPU Parallel Simulation")
    st.write("- CPU vs GPU Performance Comparison")

    st.subheader("Project Workflow")

    st.write(
        "Contact Network → SIR Model → Parallel Processing → "
        "Simulation Results → Visualization → Performance Analysis"
    )


# ==================================================
# SECTION 2: RUN SIMULATION
# ==================================================

elif section == "Run Simulation":

    st.header("Execute Epidemic Simulation")

    st.write(f"Selected Population: {population:,}")
    st.write(f"Selected CPU Threads: {threads}")
    st.write(f"Execution Mode: {execution_mode}")

    st.info(
        "Simulation outputs were generated in Google Colab. "
        "This dashboard loads the recorded execution results "
        "and does not execute OpenMP or CUDA programs on Streamlit Cloud."
    )

    if st.button("Run Simulation", type="primary"):

        st.session_state.simulation_results = {}
        st.session_state.execution_times = {}

        with st.spinner("Loading simulation results..."):
            results = load_simulations()

        if results:
            st.success("Simulation execution results loaded successfully!")

    results = st.session_state.simulation_results

    if results:

        st.divider()

        st.header("Simulation Execution Status")

        if "OpenMP CPU" in results:
            display_execution_summary(
                "OpenMP CPU",
                results["OpenMP CPU"]
            )

        if "CUDA GPU" in results:
            st.divider()

            display_execution_summary(
                "CUDA GPU",
                results["CUDA GPU"]
            )

        st.info(
            "Navigate to Epidemic Visualization to view the SIR graphs."
        )

    else:

        st.warning(
            "Click Run Simulation to load the recorded simulation outputs."
        )


# ==================================================
# SECTION 3: EPIDEMIC VISUALIZATION
# ==================================================

elif section == "Epidemic Visualization":

    st.header("Epidemic Propagation Visualization")

    results = st.session_state.simulation_results

    if results:

        for name, df in results.items():

            st.subheader(f"{name} - SIR Model")

            fig, ax = plt.subplots(figsize=(10, 5))

            for column in [
                "Susceptible",
                "Infected",
                "Recovered"
            ]:

                ax.plot(
                    df["Day"],
                    df[column],
                    marker="o",
                    label=column
                )

            ax.set_xlabel("Simulation Days")
            ax.set_ylabel("Number of Individuals")
            ax.set_title(f"{name} - SIR Model")

            ax.legend()
            ax.grid(True)

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Final Day Statistics")

            st.dataframe(
                df.tail(1),
                use_container_width=True
            )

    else:

        st.info(
            "Navigate to Run Simulation and click Run Simulation first."
        )


# ==================================================
# SECTION 4: PERFORMANCE ANALYSIS
# ==================================================

elif section == "Performance Analysis":

    st.header("CPU vs GPU Performance Analysis")

    timings = st.session_state.execution_times

    if timings:

        performance_df = pd.DataFrame(
            list(timings.items()),
            columns=[
                "Implementation",
                "Execution Time (Seconds)"
            ]
        )

        st.subheader("Execution Time Comparison")

        st.dataframe(
            performance_df,
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            performance_df["Implementation"],
            performance_df["Execution Time (Seconds)"]
        )

        ax.set_ylabel("Execution Time (Seconds)")
        ax.set_title("OpenMP CPU vs CUDA GPU Execution Time")

        st.pyplot(fig)
        plt.close(fig)

        if (
            "OpenMP CPU" in timings
            and "CUDA GPU" in timings
        ):

            speedup = (
                timings["OpenMP CPU"] /
                timings["CUDA GPU"]
            )

            st.metric(
                "CUDA GPU Speedup Compared to OpenMP CPU",
                f"{speedup:.2f}x"
            )

            st.success(
                "CUDA GPU completed faster than OpenMP CPU "
                "in the recorded benchmark."
            )

        st.caption(
            "Execution times were recorded during Google Colab execution."
        )

    else:

        st.info(
            "Run Simulation first to view performance results."
        )


# ==================================================
# SECTION 5: RESOURCE MONITORING
# ==================================================

elif section == "Resource Monitoring":

    st.header("System Resource Monitoring")

    st.subheader("CPU Information")

    c1, c2 = st.columns(2)

    c1.metric(
        "Available CPU Cores",
        os.cpu_count() or "Unknown"
    )

    c2.metric(
        "Processor",
        platform.processor() or "Not reported"
    )

    st.subheader("NVIDIA GPU Information")

    if shutil.which("nvidia-smi"):

        gpu_info = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True
        )

        if gpu_info.returncode == 0:
            st.code(gpu_info.stdout)
        else:
            st.warning("NVIDIA GPU information unavailable.")

    else:

        st.warning(
            "NVIDIA GPU monitoring is unavailable on Streamlit Cloud. "
            "CUDA execution was performed separately in Google Colab."
        )

    st.subheader("Execution Environment")

    st.write(f"Operating System: {platform.system()}")
    st.write(f"Python Version: {platform.python_version()}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "HPC Project | Parallel Epidemic Propagation Simulation "
    "Using OpenMP and CUDA"
)

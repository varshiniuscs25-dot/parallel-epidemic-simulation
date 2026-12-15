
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

# ==================================================
# PROJECT HEADING
# ==================================================

st.title("Parallel Epidemic Propagation Simulation")
st.subheader("Using OpenMP CPU and CUDA GPU")

st.write(
    "Interactive HPC simulation for studying epidemic propagation "
    "and comparing CPU and GPU parallel processing."
)

# ==================================================
# RESULT FILES AND BENCHMARK DATA
# ==================================================

OPENMP_FILE = "epidemic_results_openmp.csv"
CUDA_FILE = "cuda_results_10000 (1).csv"

POPULATION = 10000
SIMULATION_DAYS = 30
CPU_THREADS = 4

# Execution times measured during Google Colab execution
EXECUTION_TIMES = {
    "OpenMP CPU": 0.011708,
    "CUDA GPU": 0.003210
}

REQUIRED_COLUMNS = [
    "Day",
    "Susceptible",
    "Infected",
    "Recovered"
]

# ==================================================
# SIDEBAR CONFIGURATION
# ==================================================

st.sidebar.header("Simulation Configuration")

population = st.sidebar.selectbox(
    "Select Population Size",
    [10000, 50000, 100000, 500000],
    index=0
)

threads = st.sidebar.selectbox(
    "Select CPU Threads",
    [1, 2, 4],
    index=2
)

execution_mode = st.sidebar.selectbox(
    "Select Execution Mode",
    ["OpenMP CPU", "CUDA GPU", "Both"]
)

st.sidebar.info(
    "Precomputed simulation results are currently available "
    "for a population of 10,000."
)

# ==================================================
# DASHBOARD NAVIGATION
# ==================================================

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
# LOAD SIMULATION RESULTS
# ==================================================

def load_results(filename, label):

    if not os.path.exists(filename):
        st.error(f"{label} result file not found: {filename}")
        return None

    try:
        df = pd.read_csv(filename)

        if df.empty:
            st.error(f"{label} result file is empty.")
            return None

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            st.error(
                f"Missing columns in {label}: {missing_columns}"
            )
            return None

        return df

    except Exception as error:
        st.error(f"Unable to load {label} results: {error}")
        return None


def load_simulations():

    if population != 10000:
        st.warning(
            "Currently, precomputed results are available "
            "only for population 10,000. "
            "Please select 10,000."
        )
        return

    results = {}

    if execution_mode in ["OpenMP CPU", "Both"]:

        openmp_df = load_results(
            OPENMP_FILE,
            "OpenMP CPU"
        )

        if openmp_df is not None:
            results["OpenMP CPU"] = openmp_df

    if execution_mode in ["CUDA GPU", "Both"]:

        cuda_df = load_results(
            CUDA_FILE,
            "CUDA GPU"
        )

        if cuda_df is not None:
            results["CUDA GPU"] = cuda_df

    st.session_state.simulation_results = results

    st.session_state.execution_times = {
        name: EXECUTION_TIMES[name]
        for name in results
    }

    if results:
        st.success("Simulation results loaded successfully!")

    else:
        st.warning("No simulation results could be loaded.")

# ==================================================
# SECTION 1: SIMULATION OVERVIEW
# ==================================================

if section == "Simulation Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Population", f"{population:,}")
    col2.metric("Simulation Days", SIMULATION_DAYS)
    col3.metric("CPU Threads", threads)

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

    st.info(
        "Simulation outputs were generated using Google Colab "
        "and are loaded from the committed CSV files."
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
        "This dashboard loads the precomputed OpenMP and CUDA "
        "simulation outputs generated in Google Colab. "
        "It does not compile or execute GPU programs on Streamlit Cloud."
    )

    if st.button("Load Simulation Results", type="primary"):

        load_simulations()

    results = st.session_state.simulation_results

    if results:

        st.subheader("Simulation Execution Status")

        for name in results:
            st.success(f"{name} results available and loaded.")

        st.write(
            "Navigate to Epidemic Visualization to view the SIR graphs."
        )

# ==================================================
# SECTION 3: EPIDEMIC VISUALIZATION
# ==================================================

elif section == "Epidemic Visualization":

    st.header("Epidemic Propagation Visualization")

    results = st.session_state.simulation_results

    if results:

        for name, df in results.items():

            st.subheader(name)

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
            "Navigate to Run Simulation and click "
            "'Load Simulation Results' first."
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
        ax.set_title(
            "OpenMP CPU vs CUDA GPU Execution Time"
        )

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

            st.write(
                "The CUDA GPU execution completed faster "
                "than the OpenMP CPU execution in the recorded benchmark."
            )

        st.caption(
            "Benchmark timings were recorded during Google Colab execution. "
            "They are not live measurements from the Streamlit hosting server."
        )

    else:

        st.info(
            "Load simulation results first to view performance analysis."
        )

# ==================================================
# SECTION 5: RESOURCE MONITORING
# ==================================================

elif section == "Resource Monitoring":

    st.header("System Resource Monitoring")

    st.subheader("CPU Information")

    col1, col2 = st.columns(2)

    col1.metric(
        "Available CPU Cores",
        os.cpu_count() or "Unknown"
    )

    col2.metric(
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
            st.warning(
                "NVIDIA GPU information is unavailable."
            )

    else:

        st.warning(
            "NVIDIA GPU monitoring is unavailable on the "
            "current Streamlit hosting server. "
            "The CUDA benchmark was executed separately in Google Colab."
        )

    st.subheader("Execution Environment")

    st.write(f"Operating System: {platform.system()}")
    st.write(f"Python Version: {platform.python_version()}")

# ==================================================
# DASHBOARD FOOTER
# ==================================================

st.divider()

st.caption(
    "HPC Project | Parallel Epidemic Propagation Simulation "
    "Using OpenMP and CUDA"
)

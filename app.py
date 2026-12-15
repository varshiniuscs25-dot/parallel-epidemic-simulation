
import streamlit as st
import pandas as pd
import subprocess
import os
import time
import shutil
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Parallel Epidemic Propagation Simulation",
    page_icon="🦠",
    layout="wide"
)

# --------------------------------------------------
# PROJECT HEADING
# --------------------------------------------------

st.title("Parallel Epidemic Propagation Simulation")
st.subheader("Using OpenMP CPU and CUDA GPU")

st.write(
    "Interactive HPC simulation for studying epidemic propagation "
    "and comparing CPU and GPU parallel processing."
)

# --------------------------------------------------
# SIDEBAR CONFIGURATION
# --------------------------------------------------

st.sidebar.header("Simulation Configuration")

population = st.sidebar.selectbox(
    "Select Population Size",
    [10000, 50000, 100000, 500000]
)

threads = st.sidebar.selectbox(
    "Select CPU Threads",
    [1, 2, 4]
)

execution_mode = st.sidebar.selectbox(
    "Select Execution Mode",
    ["OpenMP CPU", "CUDA GPU", "Both"]
)

# --------------------------------------------------
# DASHBOARD NAVIGATION
# --------------------------------------------------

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

# --------------------------------------------------
# SESSION STORAGE
# --------------------------------------------------

if "simulation_results" not in st.session_state:
    st.session_state.simulation_results = {}

if "execution_times" not in st.session_state:
    st.session_state.execution_times = {}


# --------------------------------------------------
# OPENMP COMPILATION
# --------------------------------------------------

def compile_openmp():

    source_file = "epidemic_openmp_scalable.cpp"
    executable = "epidemic_openmp_scalable"

    if not os.path.exists(source_file):
        st.error(f"OpenMP source file not found: {source_file}")
        return False

    compiler = shutil.which("g++")

    if compiler is None:
        st.error("G++ compiler is not available.")
        return False

    st.info("Compiling OpenMP C++ program...")

    try:

        result = subprocess.run(
            [
                compiler,
                "-O2",
                "-fopenmp",
                source_file,
                "-o",
                executable
            ],
            capture_output=True,
            text=True,
            timeout=180
        )

        if result.returncode != 0:

            st.error("OpenMP compilation failed.")
            st.code(result.stderr[-4000:])
            return False

        os.chmod(executable, 0o755)

        st.success("OpenMP compilation successful!")

        return True

    except Exception as error:

        st.error(f"OpenMP compilation error: {error}")
        return False


# --------------------------------------------------
# CUDA AVAILABILITY AND COMPILATION
# --------------------------------------------------

def compile_cuda():

    source_file = "epidemic_cuda_scalable.cu"
    executable = "epidemic_cuda_scalable"

    if not os.path.exists(source_file):
        st.error(f"CUDA source file not found: {source_file}")
        return False

    nvcc = shutil.which("nvcc")

    if nvcc is None:
        st.warning(
            "CUDA cannot run because NVIDIA CUDA compiler (nvcc) "
            "is unavailable in this hosting environment."
        )
        return False

    gpu = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True
    )

    if gpu.returncode != 0:
        st.warning(
            "No accessible NVIDIA GPU was detected. "
            "CUDA execution is unavailable on this server."
        )
        return False

    try:

        st.info("Compiling CUDA program...")

        result = subprocess.run(
            [
                nvcc,
                source_file,
                "-o",
                executable
            ],
            capture_output=True,
            text=True,
            timeout=180
        )

        if result.returncode != 0:

            st.error("CUDA compilation failed.")
            st.code(result.stderr[-4000:])
            return False

        os.chmod(executable, 0o755)

        st.success("CUDA compilation successful!")

        return True

    except Exception as error:

        st.error(f"CUDA compilation error: {error}")
        return False


# --------------------------------------------------
# SIMULATION EXECUTION FUNCTION
# --------------------------------------------------

def run_program(command, label):

    st.write(f"Executing {label}...")

    start_time = time.perf_counter()

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600
        )

        elapsed_time = time.perf_counter() - start_time

        if result.returncode != 0:

            st.error(f"{label} execution failed.")

            st.code(result.stderr[-4000:])

            return None

        st.success(f"{label} completed successfully!")

        if result.stdout:
            st.code(result.stdout[-3000:])

        return elapsed_time

    except subprocess.TimeoutExpired:

        st.error(f"{label} exceeded the execution time limit.")
        return None

    except Exception as error:

        st.error(f"{label} execution error: {error}")
        return None


# --------------------------------------------------
# LOAD SIMULATION OUTPUT
# --------------------------------------------------

def load_results(filename, label):

    if not os.path.exists(filename):

        st.error(f"Output file not found: {filename}")
        return None

    try:

        df = pd.read_csv(filename)

        if df.empty:
            st.error(f"{label} output file is empty.")
            return None

        st.success(f"{label} results loaded successfully!")

        return df

    except Exception as error:

        st.error(f"Unable to read {filename}: {error}")
        return None


# ==================================================
# SECTION 1: SIMULATION OVERVIEW
# ==================================================

if section == "Simulation Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Population", f"{population:,}")
    col2.metric("Simulation Days", "30")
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


# ==================================================
# SECTION 2: RUN SIMULATION
# ==================================================

elif section == "Run Simulation":

    st.header("Execute Epidemic Simulation")

    st.write(f"Selected Population: {population:,}")
    st.write(f"Selected CPU Threads: {threads}")
    st.write(f"Execution Mode: {execution_mode}")

    contact_file = f"contacts_{population}.csv"

    if not os.path.exists(contact_file):

        st.error(f"Contact network not found: {contact_file}")

    elif st.button("Run Simulation", type="primary"):

        results = {}
        timings = {}

        # ------------------------------------------
        # OPENMP CPU EXECUTION
        # ------------------------------------------

        if execution_mode in ["OpenMP CPU", "Both"]:

            st.subheader("OpenMP CPU Simulation")

            if compile_openmp():

                command = [
                    os.path.abspath("./epidemic_openmp_scalable"),
                    str(population),
                    str(threads)
                ]

                elapsed = run_program(
                    command,
                    "OpenMP CPU"
                )

                if elapsed is not None:

                    filename = f"openmp_results_{population}.csv"

                    df = load_results(filename, "OpenMP CPU")

                    if df is not None:

                        results["OpenMP CPU"] = df
                        timings["OpenMP CPU"] = elapsed

        # ------------------------------------------
        # CUDA GPU EXECUTION
        # ------------------------------------------

        if execution_mode in ["CUDA GPU", "Both"]:

            st.subheader("CUDA GPU Simulation")

            if compile_cuda():

                command = [
                    os.path.abspath("./epidemic_cuda_scalable"),
                    str(population)
                ]

                elapsed = run_program(
                    command,
                    "CUDA GPU"
                )

                if elapsed is not None:

                    filename = f"cuda_results_{population}.csv"

                    df = load_results(filename, "CUDA GPU")

                    if df is not None:

                        results["CUDA GPU"] = df
                        timings["CUDA GPU"] = elapsed

        # ------------------------------------------
        # STORE RESULTS
        # ------------------------------------------

        st.session_state.simulation_results = results
        st.session_state.execution_times = timings

        if results:

            st.success("Simulation execution completed!")

            st.info(
                "Navigate to Epidemic Visualization "
                "to view the simulation graphs."
            )

        else:

            st.warning(
                "No simulation results were generated. "
                "Check the compilation and execution messages above."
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

            required_columns = [
                "Day",
                "Susceptible",
                "Infected",
                "Recovered"
            ]

            if not all(
                column in df.columns
                for column in required_columns
            ):

                st.error(
                    f"Required SIR columns are missing in {name} results."
                )
                continue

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
            "Run a simulation first to display epidemic graphs."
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
            and timings["CUDA GPU"] > 0
        ):

            speedup = (
                timings["OpenMP CPU"] /
                timings["CUDA GPU"]
            )

            st.metric(
                "CPU Time / GPU Time",
                f"{speedup:.2f}x"
            )

        else:

            st.info(
                "Run both implementations on compatible hardware "
                "to calculate CPU vs GPU speedup."
            )

    else:

        st.info(
            "Run a simulation first to view performance results."
        )


# ==================================================
# SECTION 5: RESOURCE MONITORING
# ==================================================

elif section == "Resource Monitoring":

    st.header("System Resource Monitoring")

    st.subheader("CPU Information")

    st.metric(
        "Available CPU Cores",
        os.cpu_count() or "Unknown"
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
                "NVIDIA GPU is unavailable in this environment."
            )

    else:

        st.warning(
            "NVIDIA GPU monitoring is unavailable "
            "on the current hosting server."
        )


# ==================================================
# DASHBOARD FOOTER
# ==================================================

st.divider()

st.caption(
    "HPC Project | Parallel Epidemic Propagation Simulation "
    "Using OpenMP and CUDA"
)

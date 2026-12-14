
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import subprocess
import time

# Configure dashboard page
st.set_page_config(
    page_title="Epidemic Propagation Simulation",
    page_icon="🦠",
    layout="wide"
)

# Dashboard title
st.title("Parallel Epidemic Propagation Simulation")
st.subheader("Using OpenMP CPU and CUDA GPU")

st.markdown(
    "An interactive High Performance Computing simulation "
    "for studying epidemic propagation and comparing CPU "
    "and GPU parallel processing."
)

# Sidebar configuration
st.sidebar.header("Simulation Configuration")

# Select population size
population = st.sidebar.selectbox(
    "Select Population Size",
    [10000, 50000, 100000, 500000]
)

# Select CPU thread count
threads = st.sidebar.selectbox(
    "Select CPU Threads",
    [1, 2, 4]
)

# Select execution mode
execution_mode = st.sidebar.selectbox(
    "Select Execution Mode",
    ["OpenMP CPU", "CUDA GPU", "Both CPU and GPU"]
)

# Simulation duration
simulation_days = 30

# Main dashboard navigation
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

# Simulation overview
if section == "Simulation Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Population", f"{population:,}")
    col2.metric("Simulation Days", simulation_days)
    col3.metric("CPU Threads", threads)

    st.markdown("### Simulation Methodology")

    st.write(
        "The project implements epidemic propagation "
        "using the SIR model: Susceptible, Infected and Recovered."
    )

    st.write(
        "OpenMP distributes individual processing across "
        "multiple CPU threads, while CUDA performs parallel "
        "processing using NVIDIA GPU threads."
    )

    st.markdown("### Available Implementations")

    st.write("- OpenMP CPU Parallel Simulation")
    st.write("- CUDA GPU Parallel Simulation")
    st.write("- CPU vs GPU Performance Comparison")

# Run simulation section
elif section == "Run Simulation":

    st.header("Run Epidemic Simulation")

    st.write("Selected Population:", f"{population:,}")
    st.write("Selected CPU Threads:", threads)
    st.write("Execution Mode:", execution_mode)

    st.info(
        "Simulation execution will be connected after "
        "deploying the application in a compatible environment."
    )

# Epidemic visualization section
elif section == "Epidemic Visualization":

    st.header("Epidemic Propagation Visualization")

    result_file = f"openmp_results_{population}.csv"

    if os.path.exists(result_file):

        df = pd.read_csv(result_file)

        st.line_chart(
            df.set_index("Day")[
                ["Susceptible", "Infected", "Recovered"]
            ]
        )

        st.subheader("Daily Epidemic Statistics")
        st.dataframe(df, use_container_width=True)

    else:
        st.warning("Simulation results are not available.")

# Performance analysis section
elif section == "Performance Analysis":

    st.header("CPU vs GPU Performance Analysis")

    result_file = "population_scalability_benchmark.csv"

    if os.path.exists(result_file):

        df = pd.read_csv(result_file)

        df["GPU_Speedup"] = (
            df["OpenMP_Median_Seconds"]
            / df["CUDA_Median_Seconds"]
        )

        st.subheader("Execution Time Comparison")

        chart_df = df.set_index("Population")[
            ["OpenMP_Median_Seconds", "CUDA_Median_Seconds"]
        ]

        st.bar_chart(chart_df)

        st.subheader("Performance Results")

        st.dataframe(df, use_container_width=True)

    else:
        st.warning("Benchmark results are not available.")

# Resource monitoring section
elif section == "Resource Monitoring":

    st.header("CPU and GPU Resource Monitoring")

    cpu_file = "openmp_cpu_utilization.csv"
    gpu_file = "cuda_gpu_utilization.csv"

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("CPU Utilization")

        if os.path.exists(cpu_file):

            cpu_df = pd.read_csv(cpu_file)

            st.metric(
                "Average CPU Utilization",
                f"{cpu_df['CPU_Utilization_Percent'].mean():.2f}%"
            )

            st.line_chart(
                cpu_df["CPU_Utilization_Percent"]
            )

        else:
            st.warning("CPU monitoring data not found.")

    with col2:

        st.subheader("GPU Utilization")

        if os.path.exists(gpu_file):

            gpu_df = pd.read_csv(gpu_file)

            gpu0_df = gpu_df[gpu_df["GPU_ID"] == 0]

            st.metric(
                "Average GPU Utilization",
                f"{gpu0_df['GPU_Utilization_Percent'].mean():.2f}%"
            )

            st.line_chart(
                gpu0_df["GPU_Utilization_Percent"]
            )

        else:
            st.warning("GPU monitoring data not found.")

# Dashboard footer
st.divider()

st.caption(
    "HPC Project | Parallel Epidemic Propagation Simulation "
    "Using OpenMP and CUDA"
)
